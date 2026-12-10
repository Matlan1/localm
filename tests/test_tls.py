# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for built-in TLS: localm/tls.ensure_cert and SAN discovery.

Covers the happy path (valid CA + leaf, required SANs present), reuse stability
(no needless regeneration), and the regeneration triggers: missing / expired /
wrong-SAN leaf, and an IP-set change - with the CA reused across regenerations
so a device trusted once stays trusted.
"""

import ipaddress
import json
import socket
import sys
from pathlib import Path
from datetime import UTC, datetime, timedelta

import pytest

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding

from localm import tls


# ------------------------------------------------------------------ #
#  Helpers                                                            #
# ------------------------------------------------------------------ #

def _load(path):
    return x509.load_pem_x509_certificate(open(path, "rb").read())


def _sans(cert):
    return tls._cert_sans(cert)


# ------------------------------------------------------------------ #
#  san_targets                                                        #
# ------------------------------------------------------------------ #

def test_san_targets_always_includes_loopback():
    hosts, ips = tls.san_targets()
    assert "localhost" in hosts
    assert "127.0.0.1" in ips
    assert "::1" in ips


def test_san_targets_lists_ipv4_addresses_before_ipv6_each_sorted(monkeypatch):
    monkeypatch.setattr(tls, "_host_ips", lambda: [])
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "")
    _, ips = tls.san_targets(extra_ips=["fe80::1", "10.0.0.9", "9.9.9.9", "2001:db8::1"])
    assert ips == ["10.0.0.9", "127.0.0.1", "9.9.9.9", "2001:db8::1", "::1", "fe80::1"]


def test_san_targets_routes_extras_and_drops_wildcard():
    hosts, ips = tls.san_targets(
        extra_hostnames=["phone.local", "10.0.0.5", "0.0.0.0"],
        extra_ips=["192.168.1.50"],
    )
    assert "phone.local" in hosts          # a real hostname stays a DNS SAN
    assert "10.0.0.5" in ips               # a bare IP passed as hostname -> IP SAN
    assert "192.168.1.50" in ips
    assert "0.0.0.0" not in ips and "0.0.0.0" not in hosts   # all-interfaces, dropped


# ------------------------------------------------------------------ #
#  requests_verify (loopback self-call CA trust)                     #
# ------------------------------------------------------------------ #

def test_requests_verify_loopback_https_uses_local_ca():
    # LOCALM_HOME is the per-test throwaway home (autouse conftest fixture).
    from localm.config import home_dir
    tls.ensure_cert(home_dir())
    v = tls.requests_verify("https://127.0.0.1:9000/v1")
    assert v == str(tls.ca_cert_path(home_dir()))


def test_requests_verify_external_https_stays_public():
    # External HTTPS (OpenAI/Anthropic) must keep normal public verification.
    assert tls.requests_verify("https://api.openai.com/v1") is True


def test_requests_verify_plain_http_is_noop():
    assert tls.requests_verify("http://127.0.0.1:8642/v1") is True


# ------------------------------------------------------------------ #
#  ensure_cert - happy path                                          #
# ------------------------------------------------------------------ #

def test_ensure_cert_creates_ca_and_leaf(tmp_path):
    cert_path, key_path = tls.ensure_cert(tmp_path, ips=["192.168.1.50"])

    assert cert_path == str(tls._leaf_cert_path(tmp_path))
    assert key_path == str(tls._leaf_key_path(tmp_path))
    assert tls.ca_cert_path(tmp_path).exists()
    assert tls._ca_key_path(tmp_path).exists()

    leaf = _load(cert_path)
    ca = _load(tls.ca_cert_path(tmp_path))

    # The leaf is a non-CA server cert; the CA is a CA.
    leaf_bc = leaf.extensions.get_extension_for_class(x509.BasicConstraints).value
    ca_bc = ca.extensions.get_extension_for_class(x509.BasicConstraints).value
    assert leaf_bc.ca is False
    assert ca_bc.ca is True

    # serverAuth EKU + the required SANs.
    eku = leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert x509.oid.ExtendedKeyUsageOID.SERVER_AUTH in eku
    _, ips = _sans(leaf)
    assert {"127.0.0.1", "::1", "192.168.1.50"}.issubset(ips)


def test_ensure_cert_reusing_the_leaf_returns_the_same_paths(tmp_path):
    first = tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    again = tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    assert again == first
    assert again == (str(tls._leaf_cert_path(tmp_path)), str(tls._leaf_key_path(tmp_path)))


def test_the_ca_basic_constraints_extension_is_marked_critical(tmp_path):
    tls.ensure_cert(tmp_path)
    ca = _load(tls.ca_cert_path(tmp_path))
    ext = ca.extensions.get_extension_for_class(x509.BasicConstraints)
    assert ext.critical is True
    assert ext.value.path_length == 0


def test_ensure_cert_covers_a_hostname_and_an_ip_given_together(tmp_path):
    cert_path, _ = tls.ensure_cert(
        tmp_path, hostnames=["box.example.test"], ips=["192.168.1.50"])

    hosts, ips = _sans(_load(cert_path))
    assert "box.example.test" in hosts
    assert "192.168.1.50" in ips
    assert "192.168.1.50" not in hosts


def test_leaf_is_signed_by_ca(tmp_path):
    cert_path, _ = tls.ensure_cert(tmp_path)
    leaf = _load(cert_path)
    ca = _load(tls.ca_cert_path(tmp_path))

    assert leaf.issuer == ca.subject
    # Verifying the signature proves the chain (raises on mismatch).
    ca.public_key().verify(
        leaf.signature,
        leaf.tbs_certificate_bytes,
        padding.PKCS1v15(),
        leaf.signature_hash_algorithm,
    )


def test_leaf_validity_under_apple_825_day_cap(tmp_path):
    cert_path, _ = tls.ensure_cert(tmp_path)
    leaf = _load(cert_path)
    span = leaf.not_valid_after_utc - leaf.not_valid_before_utc
    assert span <= timedelta(days=825), "iOS/Safari reject server certs > 825 days"


def test_leaf_private_key_matches_cert(tmp_path):
    cert_path, key_path = tls.ensure_cert(tmp_path)
    leaf = _load(cert_path)
    key = serialization.load_pem_private_key(open(key_path, "rb").read(), password=None)
    assert (key.public_key().public_numbers()
            == leaf.public_key().public_numbers())


# ------------------------------------------------------------------ #
#  Reuse vs regeneration                                             #
# ------------------------------------------------------------------ #

def test_reuse_is_stable(tmp_path):
    cert_path, _ = tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    first = open(cert_path, "rb").read()
    # Same inputs -> no regeneration (identical bytes, same serial).
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    second = open(cert_path, "rb").read()
    assert first == second


def test_ip_change_regenerates_leaf_but_reuses_ca(tmp_path):
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    ca_before = tls.ca_cert_path(tmp_path).read_bytes()
    leaf_before = _load(tls._leaf_cert_path(tmp_path))

    # A different bind IP set is not covered by the old leaf -> regenerate.
    tls.ensure_cert(tmp_path, ips=["10.9.9.9"])
    ca_after = tls.ca_cert_path(tmp_path).read_bytes()
    leaf_after = _load(tls._leaf_cert_path(tmp_path))

    assert ca_before == ca_after, "CA must be reused so trusted devices stay trusted"
    assert leaf_before.serial_number != leaf_after.serial_number, "leaf regenerated"
    _, ips = _sans(leaf_after)
    assert "10.9.9.9" in ips


def test_missing_leaf_regenerates(tmp_path):
    tls.ensure_cert(tmp_path)
    tls._leaf_cert_path(tmp_path).unlink()
    # Regeneration recreates the leaf, reusing the existing CA.
    ca_before = tls.ca_cert_path(tmp_path).read_bytes()
    cert_path, _ = tls.ensure_cert(tmp_path)
    assert tls._leaf_cert_path(tmp_path).exists()
    assert tls.ca_cert_path(tmp_path).read_bytes() == ca_before


def test_expired_leaf_regenerates(tmp_path, monkeypatch):
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    old = _load(tls._leaf_cert_path(tmp_path))

    # Jump the clock past the leaf's renewal margin -> not reusable -> regen.
    real_now = tls._now()
    far_future = real_now + timedelta(days=tls._LEAF_DAYS + 5)
    monkeypatch.setattr(tls, "_now", lambda: far_future)

    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    new = _load(tls._leaf_cert_path(tmp_path))
    assert new.serial_number != old.serial_number


def test_wrong_san_leaf_regenerates(tmp_path):
    # First leaf does NOT cover 172.16.0.9.
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    before = _load(tls._leaf_cert_path(tmp_path)).serial_number
    # Asking for an IP the stored leaf lacks forces a regenerate.
    tls.ensure_cert(tmp_path, ips=["172.16.0.9"])
    after = _load(tls._leaf_cert_path(tmp_path))
    assert after.serial_number != before
    _, ips = _sans(after)
    assert "172.16.0.9" in ips


def _ca_files(home):
    return {p.name: p.read_bytes() for p in (tls.ca_cert_path(home), tls._ca_key_path(home))
            if p.exists()}


def _break_leaf(home):
    tls._leaf_cert_path(home).unlink()


@pytest.mark.parametrize("damage, words", [
    ("cert", "ca.crt is not a readable certificate"),
    ("key", "ca.key is not a readable private key"),
    ("no-key", "ca.key is missing"),
    ("no-cert", "ca.crt is missing"),
    ("other-key", "ca.key does not belong to ca.crt"),
])
def test_a_damaged_ca_is_refused_and_left_in_place(tmp_path, damage, words):
    """A damaged CA is never replaced on its own: ensure_cert raises with a
    message that names the damage and both ways to recover, and the files on
    disk stay exactly as they were."""
    tls.ensure_cert(tmp_path)
    _break_leaf(tmp_path)
    if damage == "cert":
        tls.ca_cert_path(tmp_path).write_text("not a certificate")
    elif damage == "key":
        tls._ca_key_path(tmp_path).write_text("not a key")
    elif damage == "no-key":
        tls._ca_key_path(tmp_path).unlink()
    elif damage == "no-cert":
        tls.ca_cert_path(tmp_path).unlink()
    else:
        other = tmp_path / "other"
        tls.ensure_cert(other)
        tls._ca_key_path(tmp_path).write_bytes(tls._ca_key_path(other).read_bytes())
    before = _ca_files(tmp_path)

    with pytest.raises(tls.CAUnusable) as info:
        tls.ensure_cert(tmp_path)

    msg = str(info.value)
    assert words in msg
    assert "did not replace it" in msg
    assert "Restore ca.crt and ca.key from a backup" in msg
    assert "localm tls regenerate-ca" in msg
    assert "localm-ca.crt" in msg
    assert _ca_files(tmp_path) == before
    assert not tls._leaf_cert_path(tmp_path).exists()


def test_an_unreadable_ca_is_refused_with_the_fix(tmp_path, monkeypatch):
    tls.ensure_cert(tmp_path)
    _break_leaf(tmp_path)
    before = _ca_files(tmp_path)
    key_path = tls._ca_key_path(tmp_path)
    real_read = Path.read_bytes

    def read_bytes(self):
        if self == key_path:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(tls.CAUnusable) as info:
        tls.ensure_cert(tmp_path)
    monkeypatch.undo()

    msg = str(info.value)
    assert "cannot read its local CA" in msg and "Permission denied" in msg
    assert str(key_path) in msg
    assert "Give this user account access to" in msg
    assert _ca_files(tmp_path) == before


def test_a_failed_ca_write_leaves_no_half_ca(tmp_path, monkeypatch):
    """A CA whose key cannot be written leaves nothing behind, so the next
    start makes a whole CA instead of refusing a half one."""
    real = tls._write_private

    def full_disk(path, data):
        if path.name.startswith("ca.key"):
            raise OSError(28, "No space left on device", str(path))
        return real(path, data)

    monkeypatch.setattr(tls, "_write_private", full_disk)
    with pytest.raises(OSError) as info:
        tls.ensure_cert(tmp_path)
    assert info.value.errno == 28
    monkeypatch.undo()
    assert sorted(p.name for p in tls.tls_dir(tmp_path).glob("ca.*")) == []

    cert_path, _ = tls.ensure_cert(tmp_path)
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(tmp_path)))


def test_a_ca_change_stopped_before_its_moves_keeps_the_old_ca(tmp_path):
    tls.ensure_cert(tmp_path)
    _break_leaf(tmp_path)
    before = _ca_files(tmp_path)
    other = tmp_path / "other"
    tls.ensure_cert(other)
    new_cert, new_key = tls._new_ca_paths(tmp_path)
    new_cert.write_bytes(tls.ca_cert_path(other).read_bytes())
    new_key.write_bytes(tls._ca_key_path(other).read_bytes())

    cert_path, _ = tls.ensure_cert(tmp_path)

    assert _ca_files(tmp_path) == before
    assert not new_cert.exists() and not new_key.exists()
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(tmp_path)))


def test_a_ca_change_stopped_between_its_moves_is_finished(tmp_path):
    """ca.key already holds the new key and ca.crt.new the new certificate:
    the next start moves the certificate in rather than refusing a mismatch."""
    tls.ensure_cert(tmp_path)
    _break_leaf(tmp_path)
    other = tmp_path / "other"
    tls.ensure_cert(other)
    new_cert, _ = tls._new_ca_paths(tmp_path)
    new_cert.write_bytes(tls.ca_cert_path(other).read_bytes())
    tls._ca_key_path(tmp_path).write_bytes(tls._ca_key_path(other).read_bytes())

    cert_path, _ = tls.ensure_cert(tmp_path)

    assert tls.ca_cert_path(tmp_path).read_bytes() == tls.ca_cert_path(other).read_bytes()
    assert not new_cert.exists()
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(other)))


@pytest.mark.parametrize("stale", ["half written", "other key"])
def test_a_stale_new_ca_certificate_is_removed_on_the_next_start(tmp_path, stale):
    """A ca.crt.new that is no whole certificate of ca.key is left over from a
    change that never moved anything: it goes, and the CA on disk stays."""
    tls.ensure_cert(tmp_path)
    _break_leaf(tmp_path)
    before = _ca_files(tmp_path)
    new_cert, _ = tls._new_ca_paths(tmp_path)
    if stale == "half written":
        new_cert.write_text("-----BEGIN CERTIFICATE-----\nMIIB")
    else:
        other = tmp_path / "other"
        tls.ensure_cert(other)
        new_cert.write_bytes(tls.ca_cert_path(other).read_bytes())

    cert_path, _ = tls.ensure_cert(tmp_path)

    assert not new_cert.exists()
    assert _ca_files(tmp_path) == before
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(tmp_path)))


def test_a_missing_ca_is_still_made(tmp_path):
    cert_path, _ = tls.ensure_cert(tmp_path)
    assert set(_ca_files(tmp_path)) == {"ca.crt", "ca.key"}
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(tmp_path)))


def test_a_ca_copied_into_a_new_home_is_used(tmp_path):
    """A CA copied or restored into a home's tls folder (the copies take the
    destination's inherited permissions) is readable after the lock-down and
    signs the new leaf, so devices that trust it keep working."""
    import shutil
    src = tmp_path / "old"
    tls.ensure_cert(src)
    new = tmp_path / "new"
    tls.tls_dir(new).mkdir(parents=True)
    for p in (tls.ca_cert_path(src), tls._ca_key_path(src)):
        shutil.copyfile(p, tls.tls_dir(new) / p.name)

    cert_path, _ = tls.ensure_cert(new)

    assert tls.ca_cert_path(new).read_bytes() == tls.ca_cert_path(src).read_bytes()
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(src)))
    if sys.platform == "win32":
        from tests._win_acl import aces, owner_only
        for p in (tls.ca_cert_path(new), tls._ca_key_path(new), tls.tls_dir(new)):
            assert owner_only(p), (p.name, aces(p))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ACLs")
def test_a_home_left_with_empty_acls_is_repaired_on_the_next_start(tmp_path):
    """A tls folder locked without an inheritable grant leaves a CA copied into
    it with an empty ACL. The TLS step of the next start (ensure_cert, what a
    network bind runs) gives the owner access back and uses that same CA."""
    import shutil
    import subprocess
    from localm.storekit import current_user_sid
    from tests._win_acl import OTHERS_ALLOWED, aces, owner_only
    src = tmp_path / "old"
    tls.ensure_cert(src)
    home = tmp_path / "home"
    d = tls.tls_dir(home)
    d.mkdir(parents=True)
    for p in (tls.ca_cert_path(src), tls._ca_key_path(src)):
        shutil.copyfile(p, d / p.name)
    subprocess.run(["icacls", str(d), "/inheritance:r", "/grant:r", f"*{current_user_sid()}:F"],
                   check=True, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    for p in (d, d / "ca.crt", d / "ca.key"):
        subprocess.run(["icacls", str(p), "/remove:g", *(f"*{s}" for s in OTHERS_ALLOWED)],
                       check=True, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
    with pytest.raises(PermissionError):
        (d / "ca.key").read_bytes()
    assert aces(d / "ca.key") == []

    cert_path, _ = tls.ensure_cert(home)

    assert tls.ca_cert_path(home).read_bytes() == tls.ca_cert_path(src).read_bytes()
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(src)))
    for p in (tls.ca_cert_path(home), tls._ca_key_path(home)):
        assert owner_only(p), (p.name, aces(p))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ACLs")
def test_dir_lock_down_keeps_contents_readable_by_the_owner(tmp_path):
    """restrict_file_perms on a folder leaves the user's own entry inherited by
    what is inside: files already there and files copied in later."""
    import shutil
    from localm.storekit import restrict_file_perms
    from tests._win_acl import aces, owner_only
    d = tmp_path / "locked"
    d.mkdir()
    (d / "sub").mkdir()
    (d / "before.txt").write_text("a", encoding="utf-8")
    (d / "sub" / "deep.txt").write_text("b", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("c", encoding="utf-8")

    assert restrict_file_perms(d, mode=0o700) is True
    shutil.copyfile(tmp_path / "outside.txt", d / "after.txt")

    assert (d / "before.txt").read_text(encoding="utf-8") == "a"
    assert (d / "sub" / "deep.txt").read_text(encoding="utf-8") == "b"
    assert (d / "after.txt").read_text(encoding="utf-8") == "c"
    for p in (d, d / "sub", d / "before.txt", d / "sub" / "deep.txt", d / "after.txt"):
        assert owner_only(p), (p.name, aces(p))


# ------------------------------------------------------------------ #
#  leaf-reuse verifies against the CA actually on disk,              #
#  not merely a constant subject name compared to itself             #
# ------------------------------------------------------------------ #

def _verify_chain(leaf, ca):
    """Raises (InvalidSignature or a key-mismatch error) unless *leaf* was
    actually signed by *ca* - the same check a TLS client performs."""
    ca.public_key().verify(
        leaf.signature,
        leaf.tbs_certificate_bytes,
        padding.PKCS1v15(),
        leaf.signature_hash_algorithm,
    )


def test_leaf_not_reused_after_out_of_band_ca_rotation(tmp_path):
    """Every CA this module mints shares the identical constant subject, so a
    leaf's ``issuer == ca.subject`` name comparison cannot distinguish a
    rotated CA keypair from the one the leaf was actually signed by. The
    scenario built here is an out-of-band rotation (restoring ``tls/`` from a
    partial backup, or copying a data dir between machines): mint a CA, mint a
    leaf against it, then re-mint the CA in place without touching the leaf."""
    cert_path, _ = tls.ensure_cert(tmp_path)
    old_leaf_serial = _load(cert_path).serial_number
    old_leaf = _load(tls._leaf_cert_path(tmp_path))
    hosts, ips = tls.san_targets()

    # Out-of-band rotation: a fresh CA overwrites ca.crt/ca.key; the leaf
    # signed by the OLD CA is left untouched on disk.
    new_ca_cert, _ = tls._make_ca(tmp_path)

    # The old leaf's issuer NAME still matches the new CA's subject (both are
    # the module's one constant name)...
    assert old_leaf.issuer == new_ca_cert.subject
    # ...but its signature does NOT verify against the CA now served for
    # download.
    with pytest.raises(InvalidSignature):
        _verify_chain(old_leaf, new_ca_cert)

    assert not tls._leaf_is_reusable(tmp_path, hosts, ips), (
        "a leaf signed by a since-rotated CA must never be judged reusable")

    # ensure_cert must regenerate the leaf so the served pair actually chains.
    cert_path, _ = tls.ensure_cert(tmp_path)
    leaf = _load(cert_path)
    ca = _load(tls.ca_cert_path(tmp_path))
    assert leaf.serial_number != old_leaf_serial
    _verify_chain(leaf, ca)   # raises on failure


def test_ca_past_expiry_forces_full_regeneration(tmp_path, monkeypatch):
    """An expired CA on disk forces ensure_cert to regenerate BOTH the CA and
    the leaf, even when the leaf itself - minted late in the CA's life - is
    nowhere near its own expiry. _leaf_is_reusable reads the CA's own
    not_valid_after, not only the leaf's, because the leaf's ~2-year validity
    window outlives an already-past CA."""
    t0 = tls._now()
    monkeypatch.setattr(tls, "_now", lambda: t0)
    ca_cert, ca_key = tls._make_ca(tmp_path)

    # Mint the leaf a day before the CA expires, then let the CA expire.
    hosts, ips = tls.san_targets()
    monkeypatch.setattr(tls, "_now", lambda: t0 + timedelta(days=tls._CA_DAYS - 1))
    tls._make_leaf(tmp_path, ca_cert, ca_key, hosts, ips)
    t1 = t0 + timedelta(days=tls._CA_DAYS + 5)
    monkeypatch.setattr(tls, "_now", lambda: t1)

    old_ca_bytes = tls.ca_cert_path(tmp_path).read_bytes()
    assert not tls._leaf_is_reusable(tmp_path, hosts, ips), (
        "an expired CA must force a regenerate even though the leaf minted "
        "against it is not itself near its own expiry")

    cert_path, _ = tls.ensure_cert(tmp_path)
    new_ca_bytes = tls.ca_cert_path(tmp_path).read_bytes()
    assert new_ca_bytes != old_ca_bytes, (
        "the expired CA must be replaced, not just the leaf")

    leaf = _load(cert_path)
    ca = _load(tls.ca_cert_path(tmp_path))
    assert ca.not_valid_after_utc > t1, "the new CA must not itself be expired"
    _verify_chain(leaf, ca)   # raises on failure


@pytest.mark.skipif(
    __import__("sys").platform == "win32",
    reason="POSIX file modes only",
)
def test_key_files_are_owner_only_on_posix(tmp_path):
    import stat
    _, key_path = tls.ensure_cert(tmp_path)
    mode = stat.S_IMODE(__import__("os").stat(key_path).st_mode)
    assert mode == 0o600


# ------------------------------------------------------------------ #
#  companion_addresses (the phone-reachable LAN / Tailscale address)  #
# ------------------------------------------------------------------ #

def test_is_tailscale_ip():
    assert tls.is_tailscale_ip("100.101.102.103") is True   # 100.64.0.0/10
    assert tls.is_tailscale_ip("100.63.255.255") is False   # just below CGNAT
    assert tls.is_tailscale_ip("192.168.1.50") is False
    assert tls.is_tailscale_ip("not-an-ip") is False


def test_companion_addresses_picks_lan_and_tailscale(monkeypatch):
    # Primary outbound is the LAN address; the candidate pool also offers a
    # Tailscale (CGNAT), loopback, and link-local address that must NOT leak in.
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "192.168.1.50")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["127.0.0.1", "169.254.3.4"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: ["100.101.102.103", "192.168.1.50"])
    addrs = tls.companion_addresses()
    assert addrs == {"lan": "192.168.1.50", "tailscale": "100.101.102.103"}


def test_companion_addresses_keeps_the_primary_when_other_private_addresses_follow(monkeypatch):
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "192.168.1.50")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["10.0.0.7"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: ["172.16.4.4", "10.0.0.9"])
    monkeypatch.setattr(tls, "_vpn_adapter_ips", lambda: set())
    assert tls.companion_addresses()["lan"] == "192.168.1.50"


def test_companion_addresses_tailscale_absent_is_empty(monkeypatch):
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "10.0.0.7")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["127.0.0.1"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: [])
    addrs = tls.companion_addresses()
    assert addrs["lan"] == "10.0.0.7"
    assert addrs["tailscale"] == ""


def test_companion_addresses_never_raises_and_has_both_keys(monkeypatch):
    # Even with nothing detectable (every probe empty) it returns the shape.
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "")
    monkeypatch.setattr(tls, "_host_ips", lambda: [])
    monkeypatch.setattr(tls, "_iface_ips", lambda: [])
    addrs = tls.companion_addresses()
    assert addrs == {"lan": "", "tailscale": ""}


def test_companion_addresses_skips_loopback_only_primary(monkeypatch):
    # A loopback "primary" (e.g. Linux gethostbyname returning 127.0.1.1) must
    # not be shown as a LAN address; a real private IP from another probe wins.
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "127.0.1.1")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["127.0.1.1"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: ["192.168.50.10"])
    addrs = tls.companion_addresses()
    assert addrs["lan"] == "192.168.50.10"
    assert addrs["tailscale"] == ""


# ------------------------------------------------------------------ #
#  VPN adapter exclusion (a VPN's virtual tunnel adapter can carry an        #
#  ordinary RFC1918 address and even win the default route, but is         #
#  reachable only through the VPN - never the physical LAN)                 #
# ------------------------------------------------------------------ #

class _FakeOutboundSocket:
    """Stands in for the UDP socket _primary_lan_ip() opens - returns a fixed
    address from getsockname() without touching the real network."""

    def __init__(self, ip):
        self._ip = ip

    def connect(self, addr):
        pass

    def getsockname(self):
        return (self._ip, 0)

    def close(self):
        pass


def _mock_outbound_ip(monkeypatch, ip):
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: _FakeOutboundSocket(ip))


def test_vpn_adapter_ips_matches_by_adapter_name(monkeypatch):
    psutil = pytest.importorskip("psutil")

    class _Addr:
        def __init__(self, address):
            self.address = address
            self.family = socket.AF_INET

    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
        "Ethernet": [_Addr("192.168.1.50")],
        "WireGuard Tunnel": [_Addr("10.66.0.7")],
    })
    assert tls._vpn_adapter_ips() == {"10.66.0.7"}


def test_vpn_adapter_ips_empty_without_psutil(monkeypatch):
    # psutil absent (the "[monitor]" extra not installed) degrades to an empty
    # set, same as _iface_ips - never raises. Setting sys.modules["psutil"] to
    # None makes the function's own `import psutil` raise ImportError.
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert tls._vpn_adapter_ips() == set()


def test_primary_lan_ip_excludes_vpn_adapter(monkeypatch):
    # The OS routing table sent the default-route probe out via a VPN's
    # virtual tunnel adapter - its address must not be reported as the LAN IP.
    _mock_outbound_ip(monkeypatch, "10.66.0.7")
    monkeypatch.setattr(tls, "_vpn_adapter_ips", lambda: {"10.66.0.7"})
    assert tls._primary_lan_ip() == ""


def test_primary_lan_ip_keeps_real_lan_ip(monkeypatch):
    # Same probe, but the address does not belong to a VPN-like adapter.
    _mock_outbound_ip(monkeypatch, "192.168.1.50")
    monkeypatch.setattr(tls, "_vpn_adapter_ips", lambda: set())
    assert tls._primary_lan_ip() == "192.168.1.50"


def test_companion_addresses_excludes_vpn_tunnel_as_primary(monkeypatch):
    # The default-route probe picked the VPN's tunnel adapter (RFC1918,
    # otherwise indistinguishable from a real LAN address). It does not win the
    # "lan" slot even though it is "primary"; the real LAN IP, also present via
    # the other probes, is picked instead.
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "10.66.0.7")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["192.168.1.50"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: ["192.168.1.50", "10.66.0.7"])
    monkeypatch.setattr(tls, "_vpn_adapter_ips", lambda: {"10.66.0.7"})
    addrs = tls.companion_addresses()
    assert addrs["lan"] == "192.168.1.50"


def test_companion_addresses_vpn_only_leaves_lan_empty(monkeypatch):
    # No real LAN candidate at all (only a VPN tunnel adapter is up): "lan" is
    # empty rather than the VPN's unreachable address.
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "10.66.0.7")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["10.66.0.7"])
    monkeypatch.setattr(tls, "_iface_ips", lambda: ["10.66.0.7"])
    monkeypatch.setattr(tls, "_vpn_adapter_ips", lambda: {"10.66.0.7"})
    addrs = tls.companion_addresses()
    assert addrs["lan"] == ""


def test_requests_verify_parser_differential_url_keeps_public_verification():
    # urlsplit reads the host as 127.0.0.1 while requests dials evil.example.
    from localm.config import home_dir
    assert not tls.ca_cert_path(home_dir()).is_file()
    assert tls.requests_verify("https://evil.example\\@127.0.0.1/") is True
    assert tls.requests_verify("https://127.0.0.1\\@evil.example/") is True
    assert tls.requests_verify("https://127.0.0.1/\x00") is True


def test_requests_verify_loopback_without_ca_is_false():
    from localm.config import home_dir
    assert not tls.ca_cert_path(home_dir()).is_file()
    assert tls.requests_verify("https://127.0.0.1:9000/v1") is False
    assert tls.requests_verify("https://localhost:9000/v1") is False
    assert tls.requests_verify("https://[::1]:9000/v1") is False


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ACLs")
def test_windows_tls_key_acl_matches_documented_principals(tmp_path):
    import subprocess
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    from tests._win_acl import token_user_name
    user = token_user_name().lower()
    allowed = {"nt authority\\system", "builtin\\administrators"}
    for name in ("ca.key", "server.key"):
        out = subprocess.run(
            ["icacls", str(tls.tls_dir(tmp_path) / name)], capture_output=True,
            text=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
        ).stdout
        aces = [ln.strip() for ln in out.splitlines() if "(" in ln and ":" in ln]
        names = set()
        for ln in aces:
            assert "(I)" not in ln, ln
            if ln.startswith(str(tls.tls_dir(tmp_path) / name)):
                ln = ln[len(str(tls.tls_dir(tmp_path) / name)):].strip()
            names.add(ln.rsplit(":", 1)[0].strip().lower())
        assert any(n.endswith("\\" + user) or n == user for n in names), names
        assert all(n in allowed or n.endswith("\\" + user) or n == user
                   for n in names), names


def test_ca_in_its_renewal_window_is_replaced_with_the_leaf_and_leaf_never_outlives_ca(
        tmp_path, monkeypatch):
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    old_ca = _load(tls.ca_cert_path(tmp_path))
    old_leaf = _load(tls._leaf_cert_path(tmp_path))
    near = old_ca.not_valid_after_utc - timedelta(days=tls._RENEW_MARGIN_DAYS - 1)
    monkeypatch.setattr(tls, "_now", lambda: near)
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    new_ca = _load(tls.ca_cert_path(tmp_path))
    new_leaf = _load(tls._leaf_cert_path(tmp_path))
    assert new_ca.serial_number != old_ca.serial_number
    assert new_leaf.serial_number != old_leaf.serial_number
    new_ca.public_key().verify(
        new_leaf.signature, new_leaf.tbs_certificate_bytes,
        padding.PKCS1v15(), new_leaf.signature_hash_algorithm)


def test_leaf_validity_is_capped_at_the_ca_expiry(tmp_path, monkeypatch):
    tls.ensure_cert(tmp_path, ips=["192.168.1.50"])
    ca = _load(tls.ca_cert_path(tmp_path))
    from cryptography.hazmat.primitives import serialization
    key = serialization.load_pem_private_key(
        tls._ca_key_path(tmp_path).read_bytes(), password=None)
    monkeypatch.setattr(
        tls, "_now", lambda: ca.not_valid_after_utc - timedelta(days=100))
    tls._make_leaf(tmp_path, ca, key, ["localhost"], ["127.0.0.1"])
    leaf = _load(tls._leaf_cert_path(tmp_path))
    assert leaf.not_valid_after_utc == ca.not_valid_after_utc


# ------------------------------------------------------------------ #
#  Exact shape of the issued leaf, the meta sidecar, SAN discovery,   #
#  and the CA renewal boundary                                        #
# ------------------------------------------------------------------ #

_FIXED_NOW = datetime(2031, 3, 4, 5, 6, 7, tzinfo=UTC)


def test_issued_leaf_has_exact_subject_key_validity_and_extensions(tmp_path, monkeypatch):
    monkeypatch.setattr(tls, "_now", lambda: _FIXED_NOW)
    ca_cert, ca_key = tls._make_ca(tmp_path)
    leaf = tls._make_leaf(tmp_path, ca_cert, ca_key, ["localhost"], ["127.0.0.1"])
    assert _load(tls._leaf_cert_path(tmp_path)) == leaf

    cn = leaf.subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
    assert [a.value for a in cn] == ["localm"]
    assert leaf.public_key().key_size == 2048
    key = serialization.load_pem_private_key(
        tls._leaf_key_path(tmp_path).read_bytes(), password=None)
    assert key.key_size == 2048
    assert leaf.not_valid_before_utc == _FIXED_NOW - timedelta(minutes=5)
    assert leaf.not_valid_after_utc == _FIXED_NOW + timedelta(days=tls._LEAF_DAYS)

    exts = leaf.extensions
    assert exts.get_extension_for_class(x509.SubjectAlternativeName).critical is False
    bc = exts.get_extension_for_class(x509.BasicConstraints)
    assert bc.critical is True
    assert bc.value.ca is False and bc.value.path_length is None

    ku = exts.get_extension_for_class(x509.KeyUsage)
    assert ku.critical is True
    assert ku.value.digital_signature is True
    assert ku.value.key_encipherment is True
    assert ku.value.content_commitment is False
    assert ku.value.data_encipherment is False
    assert ku.value.key_agreement is False
    assert ku.value.key_cert_sign is False
    assert ku.value.crl_sign is False

    eku = exts.get_extension_for_class(x509.ExtendedKeyUsage)
    assert eku.critical is False
    assert list(eku.value) == [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]


def test_leaf_meta_sidecar_records_the_covered_sans_and_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(tls, "_now", lambda: _FIXED_NOW)
    ca_cert, ca_key = tls._make_ca(tmp_path)
    hosts, ips = ["box.example.test", "localhost"], ["127.0.0.1", "192.168.1.50"]
    leaf = tls._make_leaf(tmp_path, ca_cert, ca_key, hosts, ips)
    expected = {
        "hostnames": hosts,
        "ips": ips,
        "not_after": leaf.not_valid_after_utc.isoformat(),
    }
    text = tls._meta_path(tmp_path).read_text(encoding="utf-8")
    assert json.loads(text) == expected
    assert text == json.dumps(expected, indent=2)


def test_san_targets_includes_hostname_resolved_and_primary_lan_addresses(monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "box-under-test")
    monkeypatch.setattr(tls, "_host_ips", lambda: ["10.1.2.3"])
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "192.168.77.5")
    hosts, ips = tls.san_targets()
    assert hosts == ["box-under-test", "localhost"]
    assert ips == ["10.1.2.3", "127.0.0.1", "192.168.77.5", "::1"]


def test_san_targets_skips_empty_extras_and_keeps_extras_after_a_wildcard(monkeypatch):
    monkeypatch.setattr(socket, "gethostname", lambda: "box-under-test")
    monkeypatch.setattr(tls, "_host_ips", lambda: [])
    monkeypatch.setattr(tls, "_primary_lan_ip", lambda: "")
    hosts, ips = tls.san_targets(
        extra_hostnames=["", "  ", "0.0.0.0", "after.local", "::", "10.0.0.5", "late.local"])
    assert hosts == ["after.local", "box-under-test", "late.local", "localhost"]
    assert ips == ["10.0.0.5", "127.0.0.1", "::1"]


def test_ca_is_replaced_exactly_at_the_start_of_its_renewal_window(tmp_path, monkeypatch):
    monkeypatch.setattr(tls, "_now", lambda: _FIXED_NOW)
    ca_cert, _ = tls._make_ca(tmp_path)
    boundary = ca_cert.not_valid_after_utc - timedelta(days=tls._RENEW_MARGIN_DAYS)

    monkeypatch.setattr(tls, "_now", lambda: boundary - timedelta(seconds=1))
    kept, _ = tls._load_or_make_ca(tmp_path)
    assert kept.serial_number == ca_cert.serial_number

    monkeypatch.setattr(tls, "_now", lambda: boundary)
    replaced, _ = tls._load_or_make_ca(tmp_path)
    assert replaced.serial_number != ca_cert.serial_number


def _write_leaf_outliving_ca(home, ca_cert, ca_key, not_after):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, "localm")]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(ca_cert.not_valid_before_utc)
        .not_valid_after(not_after)
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    tls._leaf_cert_path(home).write_bytes(leaf.public_bytes(serialization.Encoding.PEM))
    tls._leaf_key_path(home).write_bytes(key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ))


def test_leaf_valid_past_the_ca_is_not_reused_once_the_ca_enters_its_renewal_window(
        tmp_path, monkeypatch):
    monkeypatch.setattr(tls, "_now", lambda: _FIXED_NOW)
    ca_cert, ca_key = tls._make_ca(tmp_path)
    ca_end = ca_cert.not_valid_after_utc
    _write_leaf_outliving_ca(tmp_path, ca_cert, ca_key, ca_end + timedelta(days=400))

    monkeypatch.setattr(
        tls, "_now", lambda: ca_end - timedelta(days=tls._RENEW_MARGIN_DAYS + 1))
    assert tls._leaf_is_reusable(tmp_path, ["localhost"], ["127.0.0.1"]) is True

    monkeypatch.setattr(
        tls, "_now", lambda: ca_end - timedelta(days=tls._RENEW_MARGIN_DAYS - 1))
    assert tls._leaf_is_reusable(tmp_path, ["localhost"], ["127.0.0.1"]) is False


def test_regenerate_ca_replaces_a_damaged_ca_and_keeps_the_old_files(tmp_path):
    tls.ensure_cert(tmp_path)
    tls.ca_cert_path(tmp_path).write_text("not a certificate")
    old_key = tls._ca_key_path(tmp_path).read_bytes()

    kept = tls.regenerate_ca(tmp_path)

    assert kept is not None and kept.parent == tls.tls_dir(tmp_path)
    assert (kept / "ca.crt").read_text() == "not a certificate"
    assert (kept / "ca.key").read_bytes() == old_key
    assert not tls._leaf_cert_path(tmp_path).exists()
    cert_path, _ = tls.ensure_cert(tmp_path)
    _verify_chain(_load(cert_path), _load(tls.ca_cert_path(tmp_path)))
    assert tls._ca_key_path(tmp_path).read_bytes() != old_key


def test_regenerate_ca_in_an_empty_home_makes_one(tmp_path):
    assert tls.regenerate_ca(tmp_path) is None
    assert set(_ca_files(tmp_path)) == {"ca.crt", "ca.key"}
