# SPDX-License-Identifier: AGPL-3.0-or-later
"""Is the server behind a proxy the one that was asked for, and not one inside the
person's own network?

Through a proxy nobody but the proxy sees which address a name leads to. The server's
certificate takes the place of the address: ``check`` runs on a finished TLS handshake,
before anything of a request is sent.

- The verified chain ends at an authority of the public list (certifi): the server is who
  the name says.
- It ends at an authority only this computer trusts: either the proxy opens encrypted
  connections and signs for every server, or it is a server of the own network. The key
  that signed the certificate must be one the proxy uses for the fixed hosts of LocaLM.
"""

from __future__ import annotations

import functools
import hashlib
import ssl
import threading
import time
from typing import Any, Optional

from localm.debuglog import logger
from localm.wayout.routes import Way, own_address

#: Hosts LocaLM's own downloads use. Only they teach which keys a proxy signs with.
FIXED_HOSTS = ("github.com", "pypi.org", "files.pythonhosted.org")
#: How long the keys of a proxy are used again.
KEYS_KEPT_S = 600.0
_LEARN_TIMEOUT_S = 10.0
#: How long a fixed host that did not answer is not asked again.
_FAILED_KEPT_S = 20.0
_CONTEXT_KEPT_S = 600.0


class NotProven(Exception):
    """LocaLM cannot tell whether the server is one of the own network. *issuer* is the
    name of the authority that signed its certificate."""

    def __init__(self, host: str, issuer: str):
        super().__init__(f"LocaLM cannot tell whether {host} is a server in your network. "
                         f"It was not opened. (Its certificate comes from '{issuer}'.)")
        self.host, self.issuer = host, issuer


_lock = threading.Lock()
_context: list = [None, 0.0]
_keys: dict = {}


def tls_context() -> ssl.SSLContext:
    """The TLS settings for a checked request: the certificates of this computer and the
    public list together. One context is shared until it is ``_CONTEXT_KEPT_S`` old, so a
    certificate installed meanwhile is found."""
    import certifi

    from localm.wayout.certificates import add_trusted_here
    with _lock:
        context = _context[0]
        if context is None or time.monotonic() - _context[1] > _CONTEXT_KEPT_S:
            context = add_trusted_here(ssl.create_default_context())
            context.load_verify_locations(certifi.where())
            _context[:] = [context, time.monotonic()]
        return context


def forget() -> None:
    """Drop the shared context and the learnt keys."""
    with _lock:
        _context[:] = [None, 0.0]
        _keys.clear()


@functools.lru_cache(maxsize=1)
def _public_authorities() -> frozenset:
    import certifi
    with open(certifi.where(), encoding="ascii", errors="replace") as listed:
        text = listed.read()
    end = "-----END CERTIFICATE-----"
    found = set()
    for block in text.split(end)[:-1]:
        pem = block[block.index("-----BEGIN CERTIFICATE-----"):] + end + "\n"
        found.add(hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).digest())
    return frozenset(found)


def verified_chain(sock: Any) -> list:
    """The certificates OpenSSL verified for *sock*, the server's first and the authority
    last, each as DER bytes."""
    if hasattr(sock, "get_verified_chain"):                     # Python 3.13
        chain = sock.get_verified_chain()
    else:
        chain = sock._sslobj.get_verified_chain()
    import _ssl
    return [c if isinstance(c, bytes) else c.public_bytes(_ssl.ENCODING_DER) for c in chain or ()]


def _signer(chain: list) -> tuple:
    """``(digest of the key, name)`` of the direct issuer of the server's certificate."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    issuer = x509.load_der_x509_certificate(chain[1] if len(chain) > 1 else chain[0])
    key = issuer.public_key().public_bytes(serialization.Encoding.DER,
                                           serialization.PublicFormat.SubjectPublicKeyInfo)
    names = issuer.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)
    name = str(names[0].value) if names else issuer.subject.rfc4514_string()
    return hashlib.sha256(key).digest(), " ".join(name.split())[:80]


def is_public(chain: list) -> bool:
    """True when the authority at the end of the verified *chain* is on the public list."""
    return bool(chain) and hashlib.sha256(chain[-1]).digest() in _public_authorities()


def _signs_with(way: Way, wanted: bytes) -> bool:
    """True when *way* signs the certificates of LocaLM's fixed hosts with the key
    *wanted*. Asks them one after the other until one shows it."""
    from localm.wayout.tunnel import open_tunnel
    name = (own_address(), way.kind, way.host, way.port)
    with _lock:
        keys, asked, until = _keys.get(name, (frozenset(), {}, 0.0))
        if until < time.monotonic():
            keys, asked, until = frozenset(), {}, time.monotonic() + KEYS_KEPT_S
        asked = dict(asked)
    for host in FIXED_HOSTS:
        if wanted in keys:
            break
        if asked.get(host, 0.0) > time.monotonic():
            continue
        try:
            with open_tunnel(way, host, 443, _LEARN_TIMEOUT_S) as plain:
                with tls_context().wrap_socket(plain, server_hostname=host) as sock:
                    chain = verified_chain(sock)
            if chain and not is_public(chain):
                keys |= {_signer(chain)[0]}
            asked[host] = until
        except (OSError, ValueError) as exc:
            asked[host] = time.monotonic() + _FAILED_KEPT_S
            logger.debug("proof: %s through %s showed no certificate: %s", host, way.label, exc)
    with _lock:
        others, _, held = _keys.get(name, (frozenset(), {}, 0.0))
        _keys[name] = (keys | others if held > time.monotonic() else keys, asked, until)
    return wanted in keys


#: OpenSSL's number for a certificate that names another host.
_OTHER_NAME = 62


def certificate_fault(exc: BaseException) -> Optional[ssl.SSLCertVerificationError]:
    """The error of OpenSSL about a certificate that *exc* is or wraps, or None."""
    cause: Any = exc
    while cause is not None and not isinstance(cause, ssl.SSLCertVerificationError):
        cause = cause.__cause__ or (cause.args[0] if cause.args and isinstance(
            cause.args[0], BaseException) else None)
    return cause


def refused(way: Way, host: str, exc: BaseException) -> str:
    """The sentence for the person when the TLS handshake with *host* through the proxy
    *way* failed with *exc*, which may wrap the error of OpenSSL."""
    cause = certificate_fault(exc)
    if cause is None:
        return f"The connection to {host} through the proxy {way.label} broke off ({exc})."
    if cause.verify_code == _OTHER_NAME:
        return f"The server behind the proxy {way.label} is not {host}: its certificate is for another name."
    issuer = issuer_shown(way, host)
    if issuer:
        return (f"The connection to {host} through the proxy {way.label} is signed by '{issuer}', which "
                "this computer does not trust.")
    return (f"The server behind the proxy {way.label} has a certificate for {host} that is not valid "
            f"({cause.verify_message}).")


def issuer_shown(way: Way, host: str) -> str:
    """The name of the authority in the certificate *host* shows through *way*, "" when it
    cannot be read. Nothing is verified and nothing is sent."""
    from cryptography import x509

    from localm.wayout.tunnel import open_tunnel
    context = ssl.create_default_context()
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    try:
        with open_tunnel(way, host, 443, _LEARN_TIMEOUT_S) as plain:
            with context.wrap_socket(plain, server_hostname=host) as sock:
                shown = sock.getpeercert(binary_form=True)
        issuer = x509.load_der_x509_certificate(shown or b"").issuer
        names = issuer.get_attributes_for_oid(x509.NameOID.COMMON_NAME)
        return " ".join(str(names[0].value if names else issuer.rfc4514_string()).split())[:80]
    except (OSError, ValueError) as exc:
        logger.debug("proof: the certificate of %s could not be read: %s", host, exc)
        return ""


def check(sock: Any, way: Way, host: str) -> None:
    """Return when the server at the other end of *sock*, a TLS connection to *host* by
    *way*, is the one asked for; else raise NotProven. By the direct way only a certificate
    of the public list counts."""
    chain = verified_chain(sock)
    if is_public(chain):
        return
    if not chain:
        raise NotProven(host, "unknown")
    key, issuer = _signer(chain)
    if way.direct or not _signs_with(way, key):
        raise NotProven(host, issuer)
