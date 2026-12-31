#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Update a real install to this build, and back, as a person does it.

Installs the last release with its own setup, asks a small model one question, runs
``localm update`` to the build of ``--commit``, starts that and asks again, goes back with
``localm update --to``, starts and asks a last time. After each step the version, the
installed packages and PyTorch are read. Exits 1 at the first step that did not do its
work, with what the programs said; a download that does not work is named as that.

Then the way the page takes: the last release's running server is asked over its API to install the
build, with its port held while it restarts, so the build's server comes up on another one and the
update program has to find it there; and the build's server is asked to go back.

The update server is a stand-in on this machine with a certificate made for the run. The
last release is packed from its tag, the way the build is packed from its commit: the
published file is not fetched, because GitHub counts that as a download of a user. Both hold the
files a release holds, with its line ends (LEFT_OUT). Both are
signed with one key made for the run, and both are packed so that they trust it: a server that
runs already keeps the key it was started with.

Meant for a machine that is thrown away (the job real-update of ci.yml): it installs LocaLM into ``--work`` and starts it. Needs ``gh`` with GH_TOKEN,
openssl, and the packages cryptography, certifi and huggingface-hub.
"""

from __future__ import annotations

import argparse
import base64
import http.server
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
sys.path.insert(0, str(Path(__file__).resolve().parent))
from affected_tests import SHIPPED_SCRIPTS  # noqa: E402
from save_whole import save_text  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
PORT, UPDATES = 9107, 9443
MODEL = ("bartowski/SmolLM2-135M-Instruct-GGUF", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
#: What ``localm update`` exits with once the update program has taken over.
HANDED_OFF = 75
#: The API key of the server that is updated the way the page does it.
KEY = "real-update-throwaway-key-0123456789"


class Wrong(Exception):
    """A step did not do its work; ``str()`` says which and why."""


def fetch(what: str, get):
    """``get()``, tried again when it fails. Raises :class:`Wrong` naming *what*."""
    for wait in (5, 20, 60, None):
        try:
            return get()
        except Exception as e:
            tell(f"   {what}: {type(e).__name__}: {str(e)[:300]}")
            if wait is None:
                tell(f"::error::download failed: {what}")
                raise Wrong(f"download failed: {what}") from e
            time.sleep(wait)


def tell(text: str) -> None:
    print(text, flush=True)


def newer_than(version: str) -> str:
    """The version after *version* ("0.3.7" -> "0.3.8")."""
    first, _, last = version.rpartition(".")
    return f"{first}.{int(last) + 1}"


#: What the repository holds and a release does not.
LEFT_OUT = re.compile(r"(?:tests|tests-js|tests-e2e|tools|docker|\.github|\.clusterfuzzlite)/|\.git(?:ignore|attributes)$"
                      r"|(?:package|package-lock)\.json$|(?:eslint|playwright)\.config\.mjs$|mkdocs\.yml$"
                      r"|docs/(?:development|gui-design|llamacpp-binding)\.md$|docs/layering\.toml$")


def shipped(name: str) -> bool:
    """Whether a release holds the file *name* of the repository."""
    return name in SHIPPED_SCRIPTS if name.startswith("scripts/") else not LEFT_OUT.match(name)


def release_keys(commit: str) -> set[str]:
    """The keys whose signature the updater of *commit* accepts on a release."""
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:localm/updater.py"], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout
    found = re.search(r'"release": \{\s*"threshold": 1,\s*"keys": \[((?:\s*"[0-9a-f]{64}",?)+)', text)
    keys = set(re.findall(r"[0-9a-f]{64}", found[1])) if found else set()
    if not keys:
        raise Wrong(f"the release keys of {commit} were not found in localm/updater.py")
    return keys


def pack(commit: str, target: Path, version: str | None, public: str) -> str:
    """Pack *commit* as a release build in *target*, as *version* when given, that trusts releases
    signed with the key *public*. Returns its version."""
    sys.path.insert(0, str(REPO))
    from localm import update_package, updater_components
    subprocess.run(["git", "-C", str(REPO), "-c", "core.autocrlf=true", "archive", "--format=zip", "-o", str(target), commit], check=True)
    parts = {}
    with zipfile.ZipFile(target) as z:
        for item in z.infolist():
            if not item.is_dir() and shipped(item.filename):
                parts[item.filename] = (item, z.read(item))
    if version:
        parts["VERSION"] = (parts["VERSION"][0], f"{version}\n".encode())
    item, updater = parts["localm/updater.py"]
    parts["localm/updater.py"] = (item, trusting(updater.decode("utf-8"), public).encode("utf-8"))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for item, data in parts.values():
            z.writestr(item, data)
    with zipfile.ZipFile(target) as z:
        version = z.read("VERSION").decode("utf-8").strip()
    with zipfile.ZipFile(target, "a", zipfile.ZIP_DEFLATED) as z:
        z.writestr("localm/_build_version.py", f"VERSION = {version!r}\n")
    update_package.stamp_zip(target, updater_components.stated_components)
    return version


def new_key():
    """``(key, public)``: a new signing key and its public half in hex."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    return key, key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def sign(key, public: str, target: Path) -> None:
    """Sign *target* with *key*, whose public half is *public*."""
    save_text(Path(f"{target}.sig"), json.dumps({"format": "localm-update-sig/2", "signatures": [
        {"key": public, "sig": base64.b64encode(key.sign(target.read_bytes())).decode("ascii")}]}), encoding="utf-8")


def trusting(updater: str, public: str) -> str:
    """The text *updater* of localm/updater.py, trusting releases signed with *public*."""
    text, count = re.subn(r'("release": \{\s*"threshold": 1,\s*"keys": \[\s*")[0-9a-f]{64}', rf"\g<1>{public}",
                          updater, count=1)
    if count != 1:
        raise Wrong("the place of the release key was not found in localm/updater.py")
    return text


def hold(port: int) -> socket.socket:
    """Take *port* as soon as it is free and hold it until the returned socket is closed."""
    end = time.monotonic() + 600
    while True:
        held = socket.socket()
        if os.name != "nt":
            # Connections the old server closed do not keep this bind from the port.
            held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            held.bind(("127.0.0.1", port))
            held.listen(1)
            return held
        except OSError:
            held.close()
            if time.monotonic() > end:
                raise Wrong(f"port {port} was not let go") from None
            time.sleep(0.05)


class Updates(http.server.BaseHTTPRequestHandler):
    """The update server: one release, whatever is asked for."""

    version, build = "", Path()

    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/update/download":
            body, kind = self.build.read_bytes(), "application/zip"
        else:
            body, kind = json.dumps({
                "ok": True, "found": True, "version": f"v{self.version}", "name": f"v{self.version}", "notes": "",
                "published_at": "2026-01-01T00:00:00Z", "prerelease": False,
                "asset": {"id": 1, "name": self.build.name, "size": self.build.stat().st_size},
                "signature": Path(f"{self.build}.sig").read_text(encoding="utf-8").strip()}).encode(), "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(work: Path) -> Path:
    """Start :class:`Updates` over HTTPS. Returns the certificates a client has to trust."""
    import certifi

    def openssl(*args: str) -> None:
        subprocess.run(["openssl", *args], cwd=work, check=True, capture_output=True,
                       env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "2",
            "-subj", "/CN=stand-in", "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,keyCertSign")
    openssl("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key", "-out", "server.csr",
            "-subj", "/CN=localhost")
    (work / "names").write_text("subjectAltName=DNS:localhost\nauthorityKeyIdentifier=keyid\n"
                                "subjectKeyIdentifier=hash\n", encoding="ascii")
    openssl("x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial",
            "-out", "server.pem", "-days", "2", "-extfile", "names")
    trusted = work / "trusted.pem"
    trusted.write_bytes(Path(certifi.where()).read_bytes() + b"\n" + (work / "ca.pem").read_bytes())
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(work / "server.pem", work / "server.key")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", UPDATES), Updates)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return trusted


class Install:
    """The install in *root*, driven from outside."""

    def __init__(self, root: Path, trusted: Path) -> None:
        self.root, self.home = root, root / "home"
        tools = root / ".venv" / ("Scripts" if WINDOWS else "bin")
        ending = ".exe" if WINDOWS else ""
        self.localm, self.python, self.uv = (tools / f"{n}{ending}" for n in ("localm", "python", "uv"))
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("LOCALM_", "UV_")) and k.upper() not in (
                        "GH_TOKEN", "VIRTUAL_ENV", "PYTHONPATH", "NODEFAULTCURRENTDIRECTORYINEXEPATH")}
        self.env.update(SSL_CERT_FILE=str(trusted), NO_COLOR="1", PYTHONUTF8="1")

    def run(self, *argv, ok: bool = True, stdin=subprocess.DEVNULL, limit: float = 3600) -> str:
        # A file and not a pipe: a program that *argv* leaves running keeps a pipe open.
        with tempfile.TemporaryFile() as out:
            done = subprocess.run([str(a) for a in argv], cwd=self.root, env=self.env, stdin=stdin, timeout=limit,
                                  stdout=out, stderr=subprocess.STDOUT)
            out.seek(0)
            said = out.read().decode("utf-8", errors="replace").replace("\r\n", "\n")
        if ok and done.returncode != 0:
            raise Wrong(f"{Path(str(argv[0])).name} {' '.join(map(str, argv[1:4]))} exited with "
                        f"{done.returncode}:\n{said[-6000:]}")
        return said

    @property
    def version(self) -> str:
        return (self.root / "VERSION").read_text(encoding="utf-8").strip()

    def packages(self) -> dict:
        lines = self.run(self.uv, "pip", "freeze", "-p", self.python).splitlines()
        return dict(x.split("==", 1) for x in lines if "==" in x)

    def setup(self, model: Path) -> None:
        """Run the release's own setup as on a computer without a graphics card, take every
        answer it proposes, and register *model*."""
        answers = self.root.parent / "answers.txt"
        answers.write_text("\n" * 200, encoding="ascii")
        with open(answers, encoding="ascii") as enter:
            said = (self.run("cmd", "/c", self.root / "setup.bat", ok=False, stdin=enter) if WINDOWS
                    else self.run("env", f"PATH={self._no_card()}:{self.env['PATH']}", "bash", "setup.sh", "--yes",
                                  ok=False))
        if not self.localm.is_file() or not self.home.is_dir():
            raise Wrong(f"setup made no install:\n{said[-6000:]}")
        if "torch" in self.packages():
            raise Wrong(f"setup found a graphics card on this machine and installed PyTorch:\n{said[-6000:]}")
        config = self.home / "config.json"
        chosen = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        save_text(config, json.dumps({
            **chosen, "mode": "full", "keep_diagnostics": True, "update_url": f"https://localhost:{UPDATES}",
            "bugreport_upload_url": ""}), encoding="utf-8")
        self.run(self.localm, "add", model)

    def _no_card(self) -> Path:
        """A folder whose ``lspci`` lists no graphics card. On GitHub's machine the system's own
        one, which LocaLM asks first, is made not runnable."""
        if os.environ.get("GITHUB_ACTIONS") == "true":
            for own in {os.path.realpath(p) for p in ("/usr/bin/lspci", "/usr/sbin/lspci") if os.path.exists(p)}:
                subprocess.run(["sudo", "-n", "chmod", "a-x", own], check=True)
        folder = self.root.parent / "no-card"
        folder.mkdir()
        (folder / "lspci").write_text("#!/bin/sh\n", encoding="ascii")
        (folder / "lspci").chmod(0o755)
        return folder

    def update(self, *args: str) -> None:
        """``localm update`` *args*, until the update program has ended."""
        result = self.home / "updates" / "update-result.json"
        result.unlink(missing_ok=True)
        done = subprocess.run([str(self.localm), "update", *args, "--yes"], cwd=self.root, env=self.env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", timeout=3600)
        tell(done.stdout[-5000:])
        end = time.monotonic() + 1800
        while done.returncode in (0, HANDED_OFF) and not result.is_file() and time.monotonic() < end:
            time.sleep(2)
        if not result.is_file():
            raise Wrong(f"localm update exited with {done.returncode} and no update was made")
        state = json.loads(result.read_text(encoding="utf-8"))
        if state.get("state") != "new":
            raise Wrong(f"the update ended as {state}")
        time.sleep(5)

    def page(self, port: int, path: str, body: dict | None = None, limit: float = 300) -> dict:
        """What the server on *port* answers to *path*, asked with :data:`KEY`."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(request, timeout=limit) as reply:
            return json.load(reply)

    def start_page(self, model: Path) -> None:
        """Start the page's server with *model* and :data:`KEY`, and leave it running."""
        self.env["LOCALM_API_KEY"] = KEY
        with open(self.root.parent / "server.log", "w", encoding="utf-8") as out:
            subprocess.Popen([str(self.localm), "gui", model.stem, "--no-browser", "--port", str(PORT)],
                             cwd=self.root, env=self.env, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
        self.says(PORT, model)

    def says(self, port: int, model: Path) -> None:
        """Ask the model of the server on *port* something, waiting until it answers."""
        said, why = "", "it did not answer"
        end = time.monotonic() + 600
        while not said and time.monotonic() < end:
            try:
                said = self.page(port, "/v1/chat/completions", {
                    "model": model.stem, "max_tokens": 12,
                    "messages": [{"role": "user", "content": "Say hello."}]})["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                why = f"HTTP {e.code} {e.read()[:500]!r}"
            except OSError as e:
                why = str(e)
            if not said:
                time.sleep(3)
        if not said:
            raise Wrong(f"no answer from the model on port {port}: {why}")
        tell(f"   the model on port {port} says: {said!r}")

    def by_the_page(self, port: int, version: str, body: dict, *, port_held: bool) -> int:
        """Ask the server on *port* to install *version* as the page does, and wait for the update
        program. With *port_held* the port is taken as soon as the server lets it go. Returns the
        port the server of *version* wrote into its entry."""
        result = self.home / "updates" / "update-result.json"
        result.unlink(missing_ok=True)
        reply = self.page(port, "/api/update/apply", body, limit=1800)
        if not reply.get("applied"):
            raise Wrong(f"the server did not take the update: {reply}")
        held = hold(port) if port_held else None
        try:
            end = time.monotonic() + 1800
            while not result.is_file() and time.monotonic() < end:
                time.sleep(2)
        finally:
            if held is not None:
                held.close()
        if not result.is_file():
            raise Wrong("the update program wrote no result")
        state = json.loads(result.read_text(encoding="utf-8"))
        if state.get("state") != "new":
            raise Wrong(f"the update ended as {state}")
        found = self.entry_port(version)
        if port_held and found == port:
            raise Wrong(f"the new server is on port {port}, which was held")
        self.no_update_program()
        return found

    def entry_port(self, version: str) -> int:
        """The port in the entry of the running server of *version*."""
        for path in (self.home / "run").glob("*.json"):
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if entry.get("version") == version:
                return entry["port"]
        raise Wrong(f"no server of {version} wrote its entry")

    def no_update_program(self) -> None:
        """Wait until no update program of this install runs."""
        import psutil
        end = time.monotonic() + 120
        while True:
            left = [p.pid for p in psutil.process_iter(["cmdline"])
                    if "update_mechanism" in " ".join(p.info["cmdline"] or [])
                    and ".localm-update" in " ".join(p.info["cmdline"] or [])]
            if not left:
                return
            if time.monotonic() > end:
                raise Wrong(f"the update program still runs: {left}")
            time.sleep(2)

    def stop(self) -> None:
        self.run(self.localm, "stop", ok=False, limit=180)
        self._watchdog_ended()

    def answers(self, model: Path) -> None:
        """Start the page's server with *model*, ask it something, stop it."""
        log = self.root.parent / "server.log"
        with open(log, "w", encoding="utf-8") as out:
            server = subprocess.Popen([str(self.localm), "gui", model.stem, "--no-browser", "--port", str(PORT)],
                                      cwd=self.root, env=self.env, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
        ask = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions", headers={"Content-Type": "application/json"},
            data=json.dumps({"model": model.stem, "max_tokens": 12, "messages": [
                {"role": "user", "content": "Say hello."}]}).encode())
        said, why = "", "it did not answer"
        end = time.monotonic() + 600
        while not said and time.monotonic() < end and (server.poll() is None or time.monotonic() < end - 540):
            time.sleep(3)
            try:
                with urllib.request.urlopen(ask, timeout=300) as reply:
                    said = json.load(reply)["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                why = f"HTTP {e.code} {e.read()[:500]!r}"
            except OSError as e:
                why = str(e)
        self.run(self.localm, "stop", ok=False, limit=180)
        self._watchdog_ended()
        if not said:
            raise Wrong(f"no answer from the model: {why}\n{log.read_text(encoding='utf-8', errors='replace')[-6000:]}")
        tell(f"   the model says: {said!r}")

    def _watchdog_ended(self, limit: float = 60) -> None:
        """Wait until the crash watchdog has seen that its server is gone, which it looks for every
        few seconds: ``localm update --yes`` of localm 0.3.6 does not end it."""
        log, end = self.home / "logs" / "crash-watchdog.log", time.monotonic() + limit
        while log.is_file() and time.monotonic() < end:
            if " is gone" in log.read_text(encoding="utf-8", errors="replace").rstrip().rpartition("\n")[2]:
                time.sleep(1)
                return
            time.sleep(1)


def locked(root: Path) -> dict:
    """``{name: version}`` of the packages the lock of the install in *root* names once."""
    import tomllib
    found: dict = {}
    for entry in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]:
        found.setdefault(entry["name"], []).append(entry.get("version"))
    return {name: versions[0] for name, versions in found.items() if len(versions) == 1}


def look(install: Install, version: str, torch: str | None) -> None:
    """Check what the install is now."""
    have, lock = install.packages(), locked(install.root)
    tell(f"   LocaLM {install.version}, {len(have)} packages, PyTorch: {have.get('torch')}")
    if install.version != version:
        raise Wrong(f"this is LocaLM {install.version}, not {version}")
    if have.get("torch") != torch:
        raise Wrong(f"PyTorch was {torch} and is {have.get('torch')}")
    other = {n: (have.get(n), lock[n]) for n in ("fastapi", "uvicorn", "pydantic", "huggingface-hub", "opentelemetry-api")
             if have.get(n) != lock[n]}
    if other:
        raise Wrong("other packages than the release names: "
                    + ", ".join(f"{n} {a} (the lock has {b})" for n, (a, b) in other.items()))


def nothing_taken_for_the_persons(install: Install) -> None:
    """Nobody changed a file of the install, so an update keeps none as the person's own.
    Raises Wrong."""
    kept = [f.relative_to(folder).as_posix().split("/", 1)[1]
            for folder in (install.root / ".localm-update" / "kept", install.root / ".venv" / ".localm-kept")
            for f in folder.rglob("*") if f.is_file()]
    if kept:
        raise Wrong(f"the update took files for the person's own: {', '.join(sorted(kept))}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--work", type=Path, required=True, help="an empty folder, not kept")
    ap.add_argument("--commit", default="HEAD", help="the build to update to (default: HEAD)")
    args = ap.parse_args(argv)
    work = args.work.resolve()
    (work / "last").mkdir(parents=True)
    from huggingface_hub import hf_hub_download
    repo = os.environ.get("GITHUB_REPOSITORY", "Matlan1/localm")
    tag = json.loads(fetch("the last release", lambda: subprocess.run(
        ["gh", "api", f"repos/{repo}/releases/latest"], check=True, capture_output=True, text=True)).stdout)["tag_name"]
    last = tag.lstrip("v")
    old, new = work / "last" / f"localm-{last}.zip", work / "new.zip"
    # A depth in a checkout with its whole history would cut that history off.
    shallow = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-shallow-repository"], check=True,
                             capture_output=True, text=True).stdout.strip() == "true"
    fetch(f"the tag {tag}", lambda: subprocess.run(
        ["git", "-C", str(REPO), "fetch", *(["--depth", "1"] if shallow else []), f"https://github.com/{repo}",
         f"refs/tags/{tag}:refs/tags/{tag}"], check=True))
    if not release_keys(tag) & release_keys(args.commit):
        raise Wrong(f"this build accepts no signature {tag} was published with, so nobody could go back to it")
    key, public = new_key()
    if (packed := pack(tag, old, None, public)) != last:
        raise Wrong(f"the tag {tag} holds version {packed}")
    root = work / "LocaLM"
    with zipfile.ZipFile(old) as z:
        z.extractall(root)
    here = (REPO / "VERSION").read_text(encoding="utf-8").strip()
    version = pack(args.commit, new, newer_than(last) if here == last else None, public)
    for build in (old, new):
        sign(key, public, build)
    install = Install(root, serve(work))
    model = Path(fetch("/".join(MODEL), lambda: hf_hub_download(*MODEL, local_dir=work / "model")))
    step = "?"
    try:
        step = f"{last}, installed with its own setup"
        tell(f"== {step}")
        install.setup(model)
        torch = install.packages().get("torch")
        look(install, last, torch)
        install.answers(model)
        step = f"updated to {version}"
        tell(f"== {step}")
        Updates.version, Updates.build = version, new
        install.update()
        nothing_taken_for_the_persons(install)
        look(install, version, torch)
        install.answers(model)
        step = f"back to {last}"
        tell(f"== {step}")
        Updates.version, Updates.build = last, old
        install.update("--to", last)
        nothing_taken_for_the_persons(install)
        look(install, last, torch)
        install.answers(model)
        step = f"updated to {version} the way the page takes, its port held"
        tell(f"== {step}")
        began = time.monotonic()
        Updates.version, Updates.build = version, new
        install.start_page(model)
        port = install.by_the_page(PORT, version, {}, port_held=True)
        look(install, version, torch)
        install.says(port, model)
        step = f"back to {last} the way the page takes"
        tell(f"== {step}")
        Updates.version, Updates.build = last, old
        port = install.by_the_page(port, last, {"version": last}, port_held=False)
        look(install, last, torch)
        install.says(port, model)
        install.stop()
        tell(f"   both ways by the page: {time.monotonic() - began:.0f} s")
    except (Wrong, subprocess.SubprocessError, OSError) as e:
        print(f"::error::{step}: {str(e).splitlines()[0][:300]}")
        tell(f"NOT DONE: {step}\n{e}")
        for log in sorted(install.home.glob("logs/*.log")):
            tell(f"--- the end of {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-3000:]}")
        return 1
    tell("== up, started, answered, and back, by the command and by the page")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
