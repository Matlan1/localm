"""Forward proxies for trials, on loopback only. One process, one kind:
  labproxy.py PORT LOG KIND [--ca DIR] [--name HOST=IP[:PORT] ...]
KIND: plain | basic (user/secret) | ntlm | negotiate (Windows sign-in, checked through SSPI) | mitm (opens TLS with the lab CA)
Every request line, the answer and the authentication scheme are written to LOG. Passwords are not."""
import argparse, base64, os, select, socket, ssl, sys, threading, datetime, pathlib

a = argparse.ArgumentParser(); a.add_argument("port", type=int); a.add_argument("log"); a.add_argument("kind")
a.add_argument("--ca"); a.add_argument("--inner"); a.add_argument("--name", action="append", default=[]); A = a.parse_args()
LOG = open(A.log, "a", buffering=1); NAMES = dict(n.split("=", 1) for n in A.name)
def log(*w): LOG.write(" ".join(str(x) for x in w) + "\n")

def dial(host, port):
    to = NAMES.get(host)
    if to:
        ip, _, p = to.partition(":"); host, port = ip, int(p or port)
        if A.inner: port = int(A.inner.split(",")[1 if port == 443 else 0])
    return socket.create_connection((host, port), 20)

def pipe(x, y):
    """One thread for both directions: a TLS connection must not be used by two at a time."""
    x.setblocking(False); y.setblocking(False); buf = {x: b"", y: b""}; end = None            # buf[s]: on the way to s
    waits = (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError)
    while True:
        moved = False
        for a, b in ((x, y), (y, x)):
            if not buf[b] and end is not a:
                try:
                    d = a.recv(65536)
                    if d: buf[b] = d; moved = True
                    else:
                        if end is not None: return
                        end = a; moved = True
                except waits: pass
            if buf[b]:
                try: n = b.send(buf[b]); buf[b] = buf[b][n:]; moved = True
                except waits: pass
        if end is not None and not buf[y if end is x else x]:
            for s in (x, y):
                try: s.setblocking(True); s.settimeout(2); s.unwrap() if isinstance(s, ssl.SSLSocket) else None
                except (OSError, ValueError): pass
            y.close(); return
        if not moved: select.select([s for s in (x, y) if not buf[y if s is x else x]], [s for s in (x, y) if buf[s]], [], 0.5)

def head_of(c, buf=b""):
    while b"\r\n\r\n" not in buf:
        d = c.recv(65536)
        if not d: return None, b""
        buf += d
    h, rest = buf.split(b"\r\n\r\n", 1)
    lines = h.decode("latin-1").split("\r\n")
    return (lines[0], {k.strip().lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:] if ":" in l)}, h), rest

_leaf = {}
def leaf(host):
    if host in _leaf: return _leaf[host]
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as s
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID
    d = pathlib.Path(A.ca); ca = x509.load_pem_x509_certificate((d/"ca.pem").read_bytes()); ck = s.load_pem_private_key((d/"ca.key").read_bytes(), None)
    k = ec.generate_private_key(ec.SECP256R1()); now = datetime.datetime.now(datetime.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host[:60])])).issuer_name(ca.subject)
         .public_key(k.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now-datetime.timedelta(days=1)).not_valid_after(now+datetime.timedelta(days=30))
         .add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), False).add_extension(x509.BasicConstraints(False, None), True)
         .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
         .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ck.public_key()), False)
         .add_extension(x509.SubjectKeyIdentifier.from_public_key(k.public_key()), False).sign(ck, hashes.SHA256()))
    f = pathlib.Path(A.log).with_suffix("." + host + ".pem")
    f.write_bytes(c.public_bytes(s.Encoding.PEM) + k.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(f); f.unlink(); _leaf[host] = ctx
    return ctx

def refuse(c, scheme): c.sendall(f"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: {scheme}\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n".encode())

def one(c):
    auth = None; ok = A.kind in ("plain", "mitm"); rest = b""
    try:
        while True:
            got, rest = head_of(c, rest)
            if not got: return
            line, h, raw = got
            m, target, _ = line.split(" ", 2); pa = h.get("proxy-authorization", "")
            if os.path.exists(os.environ.get("LAB_CLOSED") or "/nowhere/"): log(line, "=> 403 closed"); c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); return
            if not ok:
                if A.kind == "basic":
                    ok = pa in ["Basic " + base64.b64encode(os.environ.get("LAB_ACCOUNT", "user:secret").encode(e, "replace")).decode() for e in ("utf-8", "latin-1")]
                    if not ok: log(line, "=> 407", "wrong name or password" if pa else "nothing sent"); refuse(c, 'Basic realm="lab"'); continue
                else:
                    pkg = "NTLM" if A.kind == "ntlm" else "Negotiate"
                    if not pa.startswith(pkg + " "): log(line, "=> 407", (pa.split(" ")[0] or "nothing") + " sent"); auth = None; refuse(c, pkg); continue
                    import sspi
                    auth = auth or sspi.ServerAuth(pkg)
                    err, out = auth.authorize(base64.b64decode(pa.split(" ", 1)[1])); tok = base64.b64encode(out[0].Buffer).decode() if out[0].Buffer else ""
                    if err: log(line, "=> 407", pkg, "next step"); refuse(c, f"{pkg} {tok}"); continue
                    ok = True; log(line, "signed in through", pkg)
            if m == "CONNECT":
                host, port = target.rsplit(":", 1); host = host.strip("[]")
                try: u = dial(host, int(port))
                except OSError as e: log(line, "=> 502", e); c.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"); return
                log(line, "=> 200", A.kind); c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                if A.kind == "mitm":
                    u = ssl.create_default_context().wrap_socket(u, server_hostname=host); c = leaf(host).wrap_socket(c, server_side=True)
                pipe(c, u); return
            from urllib.parse import urlsplit
            p = urlsplit(target)
            if not p.hostname: log(line, "=> 400"); c.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n"); return
            try: u = dial(p.hostname, p.port or 80)
            except OSError as e: log(line, "=> 502", e); c.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n"); return
            log(line, "=> forwarded")
            lines = [l for l in raw.split(b"\r\n")[1:] if not l.lower().startswith((b"proxy-", b"connection"))]
            u.sendall(f"{m} {p.path or '/'}{'?' + p.query if p.query else ''} HTTP/1.1\r\n".encode() + b"\r\n".join(lines) + b"\r\nConnection: close\r\n\r\n" + rest); pipe(c, u); return
    except Exception as e: log("  ended:", type(e).__name__, e)
    finally:
        try: c.close()
        except OSError: pass

s = socket.socket(); s.bind(("127.0.0.1", A.port)); s.listen(100); print("ready", A.kind, A.port, flush=True)
while True: threading.Thread(target=one, args=(s.accept()[0],), daemon=True).start()
