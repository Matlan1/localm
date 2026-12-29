# SPDX-License-Identifier: AGPL-3.0-or-later
"""Built-in TLS for network binds.

localm serves HTTPS itself the moment it binds past loopback, so the API key and
all traffic are encrypted out of the box - no reverse proxy, no tailscale, no
manual certificate wrangling. It runs a tiny local certificate authority: a
long-lived CA whose certificate the user installs ONCE per device (one tap),
plus a short-lived leaf certificate that the server actually presents.

Installing the CA removes the browser's "not secure" warning and lets the PWA
install. Because the CA is REUSED when the leaf is regenerated, a device trusted
once stays trusted even if this machine's LAN IP later changes. That reuse is
not unconditional: ``_load_or_make_ca`` mints a NEW CA when the old one is
within its renewal window (the last 30 days) or past expiry, and every device
then has to trust the new one. A CA that is unreadable, damaged or half
missing is never replaced: ``ensure_cert`` raises ``CAUnusable``, whose message
says how to recover.

This is the same model as Caddy's ``tls internal`` and mkcert. The CA and leaf
private keys are stored as unencrypted PEM under ``<LOCALM_HOME>/tls/`` (uvicorn
loads them without a passphrase); the directory and key files are locked down
to the current user via ``config.restrict_file_perms`` (POSIX chmod, Windows
icacls; best-effort, defence in depth on top of the data dir's own scoping).
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import Iterable, Optional

from localm.debuglog import logger

# Validity windows. The CA outlives many leaf regenerations; the leaf stays
# under the 825-day ceiling iOS and Safari enforce.
_CA_DAYS = 3650          # ~10 years
_LEAF_DAYS = 730         # ~2 years (< 825)
# How far ahead of real expiry a leaf is regenerated.
_RENEW_MARGIN_DAYS = 30

# Tailscale hands out addresses in the 100.64.0.0/10 CGNAT range.
_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")

# Adapter-name markers for a VPN/tunnel virtual interface rather than a physical
# LAN NIC. Matched on word boundaries and case-insensitively, so a real NIC whose
# name merely contains these letters does not match. Best-effort, not exhaustive.
_VPN_ADAPTER_NAME_RE = re.compile(
    r"\b(?:tap|tun|utun|wintun|vpn|wireguard|nordlynx|openvpn|globalprotect"
    r"|anyconnect|zscaler)\d*\b",
    re.IGNORECASE,
)


def _is_vpn_adapter_name(name: str) -> bool:
    """True when an adapter NAME looks like a VPN/tunnel virtual interface."""
    return bool(_VPN_ADAPTER_NAME_RE.search(name or ""))


# ------------------------------------------------------------------ #
#  Paths                                                              #
# ------------------------------------------------------------------ #

def tls_dir(home: Path) -> Path:
    """Directory holding the CA + leaf material for this install."""
    return Path(home) / "tls"


def ca_cert_path(home: Path) -> Path:
    """The CA certificate users download and trust (``GET /localm-ca.crt``)."""
    return tls_dir(home) / "ca.crt"


def _ca_key_path(home: Path) -> Path:
    return tls_dir(home) / "ca.key"


def _leaf_cert_path(home: Path) -> Path:
    return tls_dir(home) / "server.crt"


def _leaf_key_path(home: Path) -> Path:
    return tls_dir(home) / "server.key"


def _meta_path(home: Path) -> Path:
    return tls_dir(home) / "meta.json"


# ------------------------------------------------------------------ #
#  SAN discovery                                                      #
# ------------------------------------------------------------------ #

def _vpn_adapter_ips() -> set[str]:
    """IPv4 addresses bound to an adapter whose NAME looks VPN/tunnel-like
    (best-effort, via psutil when the ``[monitor]`` extra is installed; empty
    otherwise, same degrade as ``_iface_ips``). A VPN's virtual adapter often
    carries an ordinary RFC1918 address indistinguishable from a real LAN
    address by IP range alone, so callers that need to tell them apart cross-
    reference against the owning adapter's name instead."""
    out: set[str] = set()
    try:
        import psutil
    except Exception:
        return out
    try:
        for name, addrs in psutil.net_if_addrs().items():
            if not _is_vpn_adapter_name(name):
                continue
            for a in addrs:
                if getattr(a, "family", None) == socket.AF_INET:
                    out.add(a.address)
    except Exception:
        # Best-effort: an enumeration failure means a VPN adapter cannot be told
        # apart from a real one this call.
        pass
    return out


def _primary_lan_ip() -> str:
    """Best-effort primary outbound LAN IPv4, or "" if undetermined. Opens a UDP
    socket toward a TEST-NET address to learn the outbound interface; no packets
    are actually sent.

    A VPN client can legitimately become the default route, in which case this
    trick reports the VPN's virtual tunnel address instead of the machine's
    real LAN address - reachable only through the VPN, not by another device on
    the physical LAN. When the discovered address maps to an adapter whose name
    looks VPN/tunnel-like, it is discarded (treated as undetermined) rather than
    reported as the LAN IP; callers that need a fallback (``companion_addresses``)
    still have other probes to try."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("192.0.2.1", 80))   # TEST-NET-1 (RFC 5737); no traffic
            ip = s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return ""
    if ip in _vpn_adapter_ips():
        return ""
    return ip


def _host_ips() -> list[str]:
    """All IPv4 addresses bound to this machine's hostname (best-effort). On
    Windows this usually includes the LAN address and any Tailscale address."""
    out: list[str] = []
    try:
        hostname = socket.gethostname()
    except OSError:
        return out
    try:
        _, _, addrs = socket.gethostbyname_ex(hostname)
        out.extend(addrs)
    except OSError:
        # Best-effort: a resolution failure just certifies fewer addresses.
        pass
    return out


def _norm_ip(value: str) -> Optional[str]:
    """Canonicalise an IP string (so ``::1`` and its long form compare equal), or
    None when it is not a valid IP address."""
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def san_targets(
    extra_hostnames: Optional[Iterable[str]] = None,
    extra_ips: Optional[Iterable[str]] = None,
) -> tuple[list[str], list[str]]:
    """Return ``(hostnames, ip_strings)`` the server cert should cover: loopback,
    this machine's hostname, the addresses the OS resolver returns for it (a
    Tailscale address only when the resolver returns it), its primary LAN IP, plus any
    caller-supplied extras. Best-effort and never raises; results are sorted and
    de-duplicated. IPs are canonicalised so equivalent forms do not duplicate."""
    hostnames: set[str] = {"localhost"}
    ips: set[str] = {"127.0.0.1", "::1"}

    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = ""
    if hostname:
        hostnames.add(hostname)

    for ip in _host_ips():
        norm = _norm_ip(ip)
        if norm:
            ips.add(norm)

    lan = _primary_lan_ip()
    if lan:
        norm = _norm_ip(lan)
        if norm:
            ips.add(norm)

    for h in extra_hostnames or ():
        h = (h or "").strip()
        # A bare IP passed as a hostname belongs in the IP SAN list, not the DNS
        # one. Both wildcards are dropped: neither is a connectable address.
        # ``::1`` is not a wildcard and is already in the default IP SAN set.
        if not h or h in ("0.0.0.0", "::"):
            continue
        norm = _norm_ip(h)
        if norm:
            ips.add(norm)
        else:
            hostnames.add(h)

    for ip in extra_ips or ():
        norm = _norm_ip(ip)
        if norm:
            ips.add(norm)

    return sorted(hostnames), sorted(ips, key=lambda s: (":" in s, s))


def is_tailscale_ip(value: str) -> bool:
    """True when *value* is a Tailscale (100.64.0.0/10 CGNAT) address."""
    try:
        return ipaddress.ip_address(value) in _TAILSCALE_NET
    except ValueError:
        return False


def _iface_ips() -> list[str]:
    """Every IPv4 bound to a local interface, via psutil when it is installed
    (the ``[monitor]`` extra). Catches a Tailscale address that hostname
    resolution misses - notably on Linux, where ``gethostbyname_ex`` often
    returns only loopback. Empty when psutil is absent; never raises."""
    out: list[str] = []
    try:
        import psutil
    except Exception:
        return out
    try:
        for addrs in psutil.net_if_addrs().values():
            for a in addrs:
                if getattr(a, "family", None) == socket.AF_INET:
                    out.append(a.address)
    except Exception:
        # Best-effort: without psutil the caller gets fewer addresses.
        pass
    return out


def companion_addresses() -> dict:
    """Best-effort ``{"lan": ip, "tailscale": ip}`` for the Companion-app card, so
    a phone is shown a REACHABLE address instead of the meaningless loopback one
    (``127.0.0.1`` on a phone is the phone itself).

    ``lan`` is this machine's primary private (RFC 1918) IPv4 - the interface a
    phone on the same Wi-Fi reaches; ``tailscale`` is a 100.64.0.0/10 (CGNAT)
    address when Tailscale is up, else "". Either may be "" when it cannot be
    determined. A VPN's virtual tunnel adapter is never picked for ``lan`` even
    if it offers an RFC 1918 address, since it is reachable only through the
    VPN. Purely informational - never raises."""
    lan = ""
    tailscale = ""
    primary = _norm_ip(_primary_lan_ip()) or ""
    vpn_ips = _vpn_adapter_ips()
    seen: set[str] = set()
    # Candidate IPv4s: the primary outbound interface first, then hostname and
    # per-interface addresses.
    for ip in (primary, *_host_ips(), *_iface_ips()):
        norm = _norm_ip(ip)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        try:
            addr = ipaddress.ip_address(norm)
        except ValueError:
            continue
        if addr.version != 4:
            continue
        # Checked before is_private: Python treats 100.64.0.0/10 as private, so
        # this ordering keeps a Tailscale IP out of the LAN slot.
        if is_tailscale_ip(norm):
            if not tailscale:
                tailscale = norm
            continue
        if addr.is_loopback or addr.is_link_local or not addr.is_private:
            continue
        if norm in vpn_ips:
            continue
        # The primary outbound interface wins the LAN slot; otherwise the first
        # private address seen.
        if norm == primary or not lan:
            lan = norm
    return {"lan": lan, "tailscale": tailscale}


def requests_verify(url: str):
    """The value to pass as ``requests``' ``verify=`` for an in-process call to
    *url*.

    Built-in TLS gives a network bind an HTTPS endpoint whose leaf is signed by
    this install's local CA, so an in-process loopback self-call (the coder
    agent, media-job model reloads, RAG self-embedding) must trust that CA.
    Returns the CA bundle path for a loopback HTTPS URL - or False when the CA
    file is somehow absent, which is safe because the connection never leaves
    127.0.0.1. Returns True (normal public verification) for plain HTTP, for
    any non-loopback HTTPS URL, e.g. the OpenAI / Anthropic APIs, and for a URL
    whose shape ``netpolicy.check_url_shape`` refuses (a backslash or control
    character the HTTP client may read as a different host) - so this never
    weakens verification of a real external endpoint."""
    low = (url or "").lower()
    if not low.startswith("https:"):
        return True
    from localm.bindhost import is_loopback_host
    from localm.netpolicy import NetworkPolicyError, check_url_shape
    try:
        host = check_url_shape(url)
    except NetworkPolicyError:
        return True
    if not is_loopback_host(host):
        return True
    from localm.config import home_dir
    ca = ca_cert_path(home_dir())
    return str(ca) if ca.is_file() else False


# ------------------------------------------------------------------ #
#  Filesystem helpers                                                 #
# ------------------------------------------------------------------ #

def _lock_down_dir(path: Path) -> None:
    """Restrict the tls dir to the owner where the OS supports it (best-effort)."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Best-effort: ensure_cert's own writes surface an unwritable location.
        return
    from localm.config import restrict_file_perms
    if not restrict_file_perms(path, mode=0o700):
        # This directory holds the CA private key, so a failure to restrict it is
        # reported at warning level rather than debug.
        logger.warning(
            "could not restrict %s to the current user; its contents "
            "(including the CA private key) rely on the data directory's own "
            "permissions instead", path)


def _write_private(path: Path, data: bytes) -> None:
    """Write key material at 0600 from the moment it exists, then run the
    Windows-aware lockdown every other credential file in this project uses.

    Creating via ``os.open`` with an explicit mode (rather than
    ``Path.write_bytes`` followed by a separate ``chmod``) means the file is
    never briefly readable at the umask-default mode between the write and the
    permission tightening."""
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    from localm.config import restrict_file_perms
    if not restrict_file_perms(path):
        # Key material, so a failure to restrict is reported at warning level.
        logger.warning(
            "could not restrict %s to the current user; the data "
            "directory's own permissions are this key's only remaining "
            "protection", path.name)


# ------------------------------------------------------------------ #
#  Certificate authority + leaf                                       #
# ------------------------------------------------------------------ #

def _now() -> datetime:
    return datetime.now(UTC)


def _new_ca_paths(home: Path) -> tuple[Path, Path]:
    d = tls_dir(home)
    return d / "ca.crt.new", d / "ca.key.new"


def _make_ca(home: Path):
    """Create and persist a fresh local CA (cert + private key). Returns
    ``(ca_cert, ca_key)``.

    Both files are written in full as ``ca.crt.new`` and ``ca.key.new`` first,
    then moved over ``ca.key`` and then ``ca.crt``. A failure while writing
    removes the ``.new`` files and leaves the CA on disk as it was; a stop
    between the two moves is finished by :func:`_finish_new_ca`."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "localm local CA"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "localm"),
    ])
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))   # tolerate clock skew
        .not_valid_after(now + timedelta(days=_CA_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False, content_commitment=False,
                key_encipherment=False, data_encipherment=False,
                key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )

    _lock_down_dir(tls_dir(home))
    new_cert, new_key = _new_ca_paths(home)
    try:
        new_cert.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        _write_private(new_key, key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        ))
    except BaseException:
        for p in (new_cert, new_key):
            try:
                p.unlink(missing_ok=True)
            except OSError as e:
                logger.warning("could not remove the unfinished %s: %s", p, e)
        raise
    os.replace(new_key, _ca_key_path(home))
    os.replace(new_cert, ca_cert_path(home))
    return cert, key


def _finish_new_ca(home: Path) -> None:
    """Settle a CA change :func:`_make_ca` did not finish. With ``ca.key.new``
    present nothing was moved yet: both ``.new`` files are removed and the CA on
    disk stays. With only ``ca.crt.new`` left it is moved over ``ca.crt`` when
    it belongs to ``ca.key`` (already the new key), removed when it is not a
    readable certificate or belongs to another key, and left in place when
    ``ca.key`` cannot be read. Raises OSError when a file cannot be moved or
    removed."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    new_cert, new_key = _new_ca_paths(home)
    if new_key.exists():
        new_key.unlink()
        new_cert.unlink(missing_ok=True)
        return
    if not new_cert.exists():
        return
    try:
        key = serialization.load_pem_private_key(_ca_key_path(home).read_bytes(),
                                                 password=None)
    except (OSError, ValueError, TypeError):
        return
    try:
        cert = x509.load_pem_x509_certificate(new_cert.read_bytes())
    except ValueError:
        cert = None
    if cert is not None and _same_public_key(cert, key):
        os.replace(new_cert, ca_cert_path(home))
        logger.warning("finished replacing the local CA in %s that an earlier start "
                       "left half done; every device must trust the new CA",
                       tls_dir(home))
        return
    new_cert.unlink()
    logger.info("removed %s, left by an unfinished CA change; it does not belong "
                "to ca.key", new_cert)


def _same_public_key(cert, key) -> bool:
    from cryptography.hazmat.primitives import serialization
    spki = serialization.PublicFormat.SubjectPublicKeyInfo
    der = serialization.Encoding.DER
    return key.public_key().public_bytes(der, spki) == cert.public_key().public_bytes(der, spki)

class CAUnusable(RuntimeError):
    """The persisted local CA exists but cannot be used: a file is unreadable,
    damaged or missing from the pair, or the key does not match the
    certificate. The message names the files and how to recover. Raised by
    :func:`ensure_cert`, which never replaces such a CA on its own."""


class CADamaged(CAUnusable):
    """The persisted local CA is damaged or half missing: its files can be read and do
    not make a CA."""


def _start_over_hint(d: Path) -> str:
    return ("To start over with a new CA instead, run `localm tls regenerate-ca` (it "
            f"keeps the old files in {d}): every device that trusted the old CA must "
            "then trust the new one (open https://<this computer>:<port>/localm-ca.crt "
            "on each device).")


def _damaged(d: Path, what: str) -> CADamaged:
    return CADamaged(
        f"the local CA in {d} is damaged ({what}). localm did not replace it: "
        "devices that trust this CA would stop connecting with no explanation. "
        "Restore ca.crt and ca.key from a backup and start localm again. "
        + _start_over_hint(d))


def _load_or_make_ca(home: Path):
    """Return ``(ca_cert, ca_key)``: the persisted CA when it is outside its
    renewal window (more than ``_RENEW_MARGIN_DAYS`` before its expiry), a new
    CA when neither file exists or the persisted one is inside that window.

    First settles a CA change an earlier start left unfinished
    (:func:`_finish_new_ca`). Raises :class:`CAUnusable`, and changes nothing
    more, when either file cannot be read, either is damaged, only one of the
    two exists, or the key does not belong to the certificate. Caller holds
    ``store_lock(ca_cert_path(home))``."""
    from cryptography import x509
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization

    cp, kp = ca_cert_path(home), _ca_key_path(home)
    d = tls_dir(home)
    try:
        _finish_new_ca(home)
        have_cert, have_key = cp.exists(), kp.exists()
    except OSError as e:
        raise CAUnusable(
            f"localm cannot read its local CA ({e.strerror or e}: {e.filename or d}). "
            f"Give this user account access to {d} and the files in it, then start "
            "localm again. " + _start_over_hint(d)) from e
    if not have_cert and not have_key:
        return _make_ca(home)
    if not (have_cert and have_key):
        missing = kp if have_cert else cp
        raise _damaged(d, f"{missing.name} is missing")
    try:
        cert_bytes = cp.read_bytes()
        key_bytes = kp.read_bytes()
    except OSError as e:
        where = e.filename or d
        raise CAUnusable(
            f"localm cannot read its local CA ({e.strerror or e}: {where}). "
            f"Give this user account access to {d} and the files in it (on Windows: "
            "the folder's Properties > Security; elsewhere: chown/chmod), then start "
            "localm again. " + _start_over_hint(d)) from e
    try:
        cert = x509.load_pem_x509_certificate(cert_bytes)
    except ValueError as e:
        raise _damaged(d, f"ca.crt is not a readable certificate: {e}") from e
    try:
        key = serialization.load_pem_private_key(key_bytes, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm) as e:
        raise _damaged(d, f"ca.key is not a readable private key: {e}") from e
    if not _same_public_key(cert, key):
        raise _damaged(d, "ca.key does not belong to ca.crt")
    if cert.not_valid_after_utc - timedelta(days=_RENEW_MARGIN_DAYS) > _now():
        return cert, key
    logger.warning(
        "the local CA in %s expires on %s, so localm made a new one; every device "
        "that trusted the old CA must trust the new one (open "
        "https://<this computer>:<port>/localm-ca.crt on each device)",
        d, cert.not_valid_after_utc.date().isoformat())
    return _make_ca(home)


def _make_leaf(home: Path, ca_cert, ca_key, hostnames: list[str], ips: list[str]):
    """Create + persist the leaf cert/key signed by *ca_cert*, covering the given
    SANs. Records a meta.json describing what it covers."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    san: list[x509.GeneralName] = [x509.DNSName(h) for h in hostnames]
    for ip in ips:
        try:
            san.append(x509.IPAddress(ipaddress.ip_address(ip)))
        except ValueError:
            continue

    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localm")]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(min(now + timedelta(days=_LEAF_DAYS), ca_cert.not_valid_after_utc))
        .add_extension(x509.SubjectAlternativeName(san), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False,
                key_encipherment=True, data_encipherment=False,
                key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_cert.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    _lock_down_dir(tls_dir(home))
    _leaf_cert_path(home).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    _write_private(_leaf_key_path(home), key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ))
    try:
        _meta_path(home).write_text(json.dumps({
            "hostnames": hostnames,
            "ips": ips,
            "not_after": cert.not_valid_after_utc.isoformat(),
        }, indent=2), encoding="utf-8")
    except OSError:
        # Best-effort: without the meta sidecar the leaf is regenerated next time.
        pass
    return cert


def _cert_sans(cert) -> tuple[set[str], set[str]]:
    """The DNS and (canonicalised) IP SANs present in *cert*."""
    from cryptography import x509
    hosts: set[str] = set()
    ips: set[str] = set()
    try:
        ext = cert.extensions.get_extension_for_class(
            x509.SubjectAlternativeName).value
        hosts.update(ext.get_values_for_type(x509.DNSName))
        ips.update(str(ip) for ip in ext.get_values_for_type(x509.IPAddress))
    except x509.ExtensionNotFound:
        # A cert with no SubjectAlternativeName has no SANs to report. Narrow
        # catch, so a malformed-cert error still surfaces.
        pass
    return hosts, ips


def _leaf_is_reusable(home: Path, hostnames: list[str], ips: list[str]) -> bool:
    """True when the persisted leaf is safe to reuse: it and the CA exist,
    neither is near its own expiry, the leaf's SIGNATURE actually verifies
    against the CA we currently serve for download, and the leaf already
    covers every required SAN. Anything else (missing, an expired leaf OR CA,
    a signature that does not verify, a missing SAN) forces a regenerate.

    The chain is checked by verifying the SIGNATURE, not by comparing
    ``cert.issuer`` to ``ca.subject``: every CA this module mints carries the
    identical constant subject (``CN=localm local CA, O=localm``), so a name
    comparison cannot tell a rotated CA keypair from the one on disk. This is
    the ONLY gate that reaches ensure_cert's early return, so it is also the
    only place that forces a CA regenerated in place to bring its leaf along,
    and the only place that notices the CA itself has reached expiry."""
    from cryptography import x509
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    cp, kp, cap = _leaf_cert_path(home), _leaf_key_path(home), ca_cert_path(home)
    if not (cp.exists() and kp.exists() and cap.exists()):
        return False
    try:
        cert = x509.load_pem_x509_certificate(cp.read_bytes())
        ca = x509.load_pem_x509_certificate(cap.read_bytes())
        key = serialization.load_pem_private_key(kp.read_bytes(), password=None)
        if not _same_public_key(cert, key):
            return False
    except Exception:
        return False

    # A CA inside its renewal window makes the leaf unreusable; ensure_cert then
    # replaces the CA (_load_or_make_ca) and issues a new leaf under it.
    if ca.not_valid_after_utc - timedelta(days=_RENEW_MARGIN_DAYS) <= _now():
        return False
    if cert.not_valid_after_utc - timedelta(days=_RENEW_MARGIN_DAYS) <= _now():
        return False

    # Verify the leaf chains to the CA now on disk, not merely that their
    # subject and issuer names match.
    try:
        ca.public_key().verify(
            cert.signature,
            cert.tbs_certificate_bytes,
            padding.PKCS1v15(),
            cert.signature_hash_algorithm,
        )
    except (InvalidSignature, ValueError, TypeError):
        return False

    have_hosts, have_ips = _cert_sans(cert)
    if not set(hostnames).issubset(have_hosts):
        return False
    if not set(ips).issubset(have_ips):
        return False
    return True


def regenerate_ca(home: Path) -> Optional[Path]:
    """Replace the local CA on the user's request: move ``ca.crt``, ``ca.key``
    and any unfinished ``ca.*.new`` files into a new ``old-ca-<stamp>`` folder
    inside ``<home>/tls``, remove the leaf (``server.crt``, ``server.key``,
    ``meta.json``) and mint a new CA. The next network bind issues a new leaf
    under it. Returns the folder holding the old files, or None when there
    were none. Raises OSError when a file cannot be moved or written."""
    from localm.storekit import store_lock
    home = Path(home)
    d = tls_dir(home)
    _lock_down_dir(d)
    with store_lock(ca_cert_path(home)):
        old = [p for p in (ca_cert_path(home), _ca_key_path(home), *_new_ca_paths(home))
               if p.exists()]
        kept = None
        if old:
            kept = d / f"old-ca-{_now().strftime('%Y%m%d-%H%M%S-%f')}"
            kept.mkdir()
            for p in old:
                os.replace(p, kept / p.name)
        for p in (_leaf_cert_path(home), _leaf_key_path(home), _meta_path(home)):
            p.unlink(missing_ok=True)
        _make_ca(home)
    logger.info("made a new local CA in %s on request%s; every device must trust it",
                   d, f" (the old files are in {kept})" if kept else "")
    return kept


def _ca_usable(home: Path) -> bool:
    """Whether ``ca.crt`` and ``ca.key`` can be read and belong to each other."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    try:
        cert = x509.load_pem_x509_certificate(ca_cert_path(home).read_bytes())
        key = serialization.load_pem_private_key(_ca_key_path(home).read_bytes(), password=None)
        return _same_public_key(cert, key)
    except Exception:
        return False


def set_aside(home: Path) -> Optional[Path]:
    """Move every certificate file of ``<home>/tls`` (CA, leaf, their keys and
    ``meta.json``) into a new ``old-<stamp>`` folder there and return it. The next
    :func:`ensure_cert` makes a new CA. Nothing is moved, and None returned, when the
    CA there can be used (another process has just made one). Raises OSError when a
    file cannot be moved."""
    from localm.storekit import store_lock
    home = Path(home)
    d = tls_dir(home)
    _lock_down_dir(d)
    with store_lock(ca_cert_path(home)):
        if _ca_usable(home):
            return None
        kept = d / f"old-{_now().strftime('%Y%m%d-%H%M%S-%f')}"
        kept.mkdir()
        for p in (ca_cert_path(home), _ca_key_path(home), *_new_ca_paths(home),
                  _leaf_cert_path(home), _leaf_key_path(home), _meta_path(home)):
            if p.exists():
                os.replace(p, kept / p.name)
    return kept


# ------------------------------------------------------------------ #
#  Public entry point                                                 #
# ------------------------------------------------------------------ #

def ensure_cert(
    home: Path,
    hostnames: Optional[Iterable[str]] = None,
    ips: Optional[Iterable[str]] = None,
) -> tuple[str, str]:
    """Ensure a usable server certificate + key exist under ``<home>/tls`` and
    return their paths as ``(cert_path, key_path)``.

    Generates a local CA once (persisted, reused across regenerations) and a
    leaf certificate covering the loopback, LAN, Tailscale, and hostname SANs
    (plus any *hostnames* / *ips* the caller supplies). Reuses an existing leaf
    when it still covers every required SAN, chains to the CA now on disk, and
    neither it nor that CA is near expiry; otherwise regenerates the leaf,
    normally reusing the CA so a device that trusted localm once stays trusted.

    The CA survives an ordinary leaf regeneration, but NOT unconditionally:
    ``_load_or_make_ca`` reuses it only outside its renewal window and mints a
    fresh one inside it. A new CA means every device repeats the one-time trust
    step.

    Raises :class:`CAUnusable` when the persisted CA cannot be read, is
    damaged, or is half missing; nothing in ``<home>/tls`` is replaced then.
    """
    home = Path(home)
    _lock_down_dir(tls_dir(home))

    want_hosts, want_ips = san_targets(hostnames, ips)

    if _leaf_is_reusable(home, want_hosts, want_ips):
        return str(_leaf_cert_path(home)), str(_leaf_key_path(home))

    from localm.storekit import store_lock
    with store_lock(ca_cert_path(home)):
        if not _leaf_is_reusable(home, want_hosts, want_ips):
            ca_cert, ca_key = _load_or_make_ca(home)
            _make_leaf(home, ca_cert, ca_key, want_hosts, want_ips)
    return str(_leaf_cert_path(home)), str(_leaf_key_path(home))
