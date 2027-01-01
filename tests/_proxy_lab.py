# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stand-in proxies, servers and certificate authorities on loopback for the tests of the
way out. A ``Net`` knows names that only its proxies can look up."""

import base64
import datetime
import socket
import ssl
import struct
import threading

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_NOW = datetime.datetime.now(datetime.UTC)


class Authority:
    def __init__(self, folder, name):
        self.folder, self.name, self.key = folder, name, ec.generate_private_key(ec.SECP256R1())
        self.subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
        self.cert = self._sign(self.subject, self.key.public_key(), True, None)
        self.pem = self.cert.public_bytes(serialization.Encoding.PEM).decode()

    def _sign(self, subject, public, is_ca, host):
        built = (x509.CertificateBuilder().subject_name(subject).issuer_name(self.subject)
                 .public_key(public).serial_number(x509.random_serial_number())
                 .not_valid_before(_NOW - datetime.timedelta(days=1))
                 .not_valid_after(_NOW + datetime.timedelta(days=30))
                 .add_extension(x509.BasicConstraints(is_ca, None), True))
        if host:
            built = built.add_extension(x509.SubjectAlternativeName([x509.DNSName(host)]), False)
        return built.sign(self.key, hashes.SHA256())

    def server(self, host):
        """A TLS server context with a certificate for *host*."""
        key = ec.generate_private_key(ec.SECP256R1())
        cert = self._sign(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host[:60])]),
                          key.public_key(), False, host)
        path = self.folder / f"{self.name}-{host}.pem".replace(" ", "-").replace("*", "x")
        path.write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(path)
        return context


def _listen(handle):
    listener = socket.create_server(("127.0.0.1", 0))

    def accept():
        while True:
            try:
                peer, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=_quietly, args=(handle, peer), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    return listener


def _quietly(handle, peer):
    try:
        handle(peer)
    except (OSError, ValueError):
        pass
    finally:
        peer.close()


def _head(peer):
    data = b""
    while b"\r\n\r\n" not in data:
        got = peer.recv(4096)
        if not got:
            raise ValueError("ended")
        data += got
    return data.decode("latin-1")


def _pass_on(a, b):
    def one(source, target):
        try:
            while data := source.recv(65536):
                target.sendall(data)
        except OSError:
            pass
        for end in (a, b):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    other = threading.Thread(target=one, args=(b, a), daemon=True)
    other.start()
    one(a, b)
    other.join()


class Net:
    """``serve`` puts a server behind a name; ``proxy`` starts a proxy that finds it."""

    def __init__(self):
        self.names, self.requests, self.asked, self._open = {}, [], [], []

    def close(self):
        for listener in self._open:
            listener.close()

    def serve(self, host, port, body="hello", tls=None, status="200 OK", headers="", cut=False):
        """*cut* ends the connection after the request, without an answer."""
        def handle(peer):
            if tls is not None:
                peer = tls.wrap_socket(peer, server_side=True)
            self.requests.append((host, _head(peer).split("\r\n")[0]))
            if cut:
                return
            peer.sendall(f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\nContent-Type: text/plain\r\n"
                         f"{headers}Connection: close\r\n\r\n{body}".encode())
        listener = _listen(handle)
        self._open.append(listener)
        self.names[host, port] = listener.getsockname()[1]

    def _reach(self, host, port):
        if (host, port) not in self.names:
            raise OSError("no such host")
        return socket.create_connection(("127.0.0.1", self.names[host, port]))

    def proxy(self, account="", tls=None, opens=None, answer=""):
        """The ``host:port`` of a CONNECT proxy. *account* is the ``name:password`` it wants,
        *tls* the context it speaks itself, *opens* the authority it signs with when it opens
        encrypted connections, *answer* a fixed answer to everything."""
        def handle(peer):
            if tls is not None:
                peer = tls.wrap_socket(peer, server_side=True)
            head = _head(peer)
            line = head.split("\r\n")[0]
            self.asked.append(line)
            if answer:
                peer.sendall(answer.encode())
                return
            wanted = "Proxy-Authorization: Basic " + base64.b64encode(account.encode()).decode()
            if account and wanted not in head:
                peer.sendall(b"HTTP/1.1 407 no\r\nProxy-Authenticate: Basic realm=\"x\"\r\n"
                             b"Proxy-Authenticate: NTLM\r\nContent-Length: 0\r\n\r\n")
                return
            host, port = line.split(" ")[1].rsplit(":", 1)
            try:
                there = self._reach(host, int(port))
            except OSError:
                peer.sendall(b"HTTP/1.1 502 no\r\nContent-Length: 0\r\n\r\n")
                return
            peer.sendall(b"HTTP/1.1 200 ok\r\n\r\n")
            if opens is not None:
                trusting = ssl.create_default_context()
                trusting.check_hostname, trusting.verify_mode = False, ssl.CERT_NONE
                there = trusting.wrap_socket(there, server_hostname=host)
                peer = opens.server(host).wrap_socket(peer, server_side=True)
            _pass_on(peer, there)
            there.close()
        listener = _listen(handle)
        self._open.append(listener)
        return f"127.0.0.1:{listener.getsockname()[1]}"

    def script(self, answer, text=None, path="p.pac"):
        """The address of a proxy script whose every answer is *answer*, or whose text is
        *text*; with None for *answer* the server takes the connection and never says
        anything."""
        def handle(peer):
            _head(peer)
            if answer is None:
                peer.recv(1)
                return
            body = text if text is not None else f'function FindProxyForURL(url, host) {{ return "{answer}"; }}'
            kind = "text/html" if body.startswith("<") else "application/x-ns-proxy-autoconfig"
            peer.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\n"
                         f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n{body}".encode())
        listener = _listen(handle)
        self._open.append(listener)
        return f"http://127.0.0.1:{listener.getsockname()[1]}/{path}"

    def socks(self, account=""):
        """The ``host:port`` of a SOCKS5 proxy that takes names."""
        def handle(peer):
            count = peer.recv(2)[1]
            offers = peer.recv(count)
            if account:
                if 2 not in offers:
                    peer.sendall(b"\x05\xff")
                    return
                peer.sendall(b"\x05\x02")
                peer.recv(1)
                user = peer.recv(peer.recv(1)[0]).decode()
                if f"{user}:{peer.recv(peer.recv(1)[0]).decode()}" != account:
                    peer.sendall(b"\x01\x01")
                    return
                peer.sendall(b"\x01\x00")
            else:
                peer.sendall(b"\x05\x00")
            kind = peer.recv(4)[3]
            assert kind == 3, "the name has to go to the proxy"
            host = peer.recv(peer.recv(1)[0]).decode()
            port = struct.unpack(">H", peer.recv(2))[0]
            self.asked.append(f"SOCKS {host}:{port}")
            try:
                there = self._reach(host, port)
            except OSError:
                peer.sendall(b"\x05\x04\x00\x01" + bytes(6))
                return
            peer.sendall(b"\x05\x00\x00\x01" + bytes(6))
            _pass_on(peer, there)
            there.close()
        listener = _listen(handle)
        self._open.append(listener)
        return f"127.0.0.1:{listener.getsockname()[1]}"
