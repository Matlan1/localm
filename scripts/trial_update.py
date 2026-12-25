"""Update real releases to this build and back, on a machine that is thrown away, with pictures of the
update window. One case per run: python scripts/trial_update.py CASE --work DIR --pictures DIR"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_update as ru  # noqa: E402

WINDOWS = ru.WINDOWS
NEW = "0.3.8"
KEY = "trial-owner-key-0123456789"
TITLE = "LocaLM update"
SLOW = '''    for i in range(150):
        say(f"Fetching a large part, step {i} of 150 (stand-in for a slow line)...")
        __import__("time").sleep(2)
'''
REFUSE = '    raise PrepareFailed("there is not enough room on the disk (stand-in)")\n'
ANCHOR = "    tree = Path(__file__).resolve().parents[2]\n"


def tell(text: str) -> None:
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def pack(target: Path, patch: str = "") -> None:
    """Pack HEAD as version NEW, with *patch* put into the preparing when given."""
    sys.path.insert(0, str(ru.REPO))
    from localm import update_package, updater_components
    subprocess.run(["git", "-C", str(ru.REPO), "-c", "core.autocrlf=false", "archive", "--format=zip", "-o",
                    str(target), "HEAD"], check=True)
    parts = {}
    with zipfile.ZipFile(target) as z:
        for item in z.infolist():
            parts[item.filename] = (item, z.read(item))
    parts["VERSION"] = (parts["VERSION"][0], f"{NEW}\n".encode())
    # as in a release, the package declares the same version as the VERSION file
    for name, old, new in (("pyproject.toml", '(?m)^version = "[^"]+"', f'version = "{NEW}"'),
                           ("uv.lock", '(name = "localm"\r?\nversion = )"[^"]+"', rf'\g<1>"{NEW}"')):
        item, data = parts[name]
        text, count = re.subn(old, new, data.decode("utf-8"), count=1)
        assert count == 1, name
        parts[name] = (item, text.encode("utf-8"))
    if patch:
        item, data = parts["localm/cli/update_prepare.py"]
        text = data.decode("utf-8").replace("\r\n", "\n")
        assert text.count(ANCHOR) == 1
        parts["localm/cli/update_prepare.py"] = (item, text.replace(ANCHOR, patch + ANCHOR).encode("utf-8"))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for item, data in parts.values():
            z.writestr(item, data)
        z.writestr("localm/_build_version.py", f"VERSION = {NEW!r}\n")
    update_package.stamp_zip(target, updater_components.stated_components)


def signer():
    """``(public key, sign(path))`` with one key for every build of this run."""
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def sign(target: Path) -> None:
        Path(f"{target}.sig").write_text(json.dumps({"format": "localm-update-sig/2", "signatures": [
            {"key": public, "sig": base64.b64encode(key.sign(target.read_bytes())).decode("ascii")}]}),
            encoding="utf-8")
    return public, sign


class Pictures:
    """A picture of the update window whenever it looks different, while :attr:`label` is set."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.label, self.count, self._last = folder, "", 0, b""
        folder.mkdir(parents=True, exist_ok=True)
        if WINDOWS:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        import ctypes
        from ctypes import wintypes
        from PIL import ImageGrab
        while True:
            time.sleep(0.5)
            hwnd = window()
            if not (hwnd and self.label):
                continue
            box = wintypes.RECT()
            ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(box))
            try:
                image = ImageGrab.grab(bbox=(box.left, box.top, box.right, box.bottom))
            except OSError as e:
                tell(f"   no picture: {e}")
                continue
            small = image.resize((60, 40)).tobytes()
            if small != self._last and self.count < 60:
                self._last = small
                self.count += 1
                image.save(self.folder / f"{self.count:02d}-{self.label}.png")


def window():
    if not WINDOWS:
        return None
    import ctypes
    return ctypes.windll.user32.FindWindowW(None, TITLE) or None


def processes(*words: str) -> list:
    import psutil
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        line = " ".join(p.info["cmdline"] or ())
        if all(w in line for w in words):
            found.append(p)
    return found


def kill_tree(p) -> None:
    import psutil
    try:
        all_ = [p, *p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    for one in all_:
        try:
            one.kill()
        except psutil.NoSuchProcess:
            pass


def until(what: str, check, limit: float):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(1)
    raise ru.Wrong(f"not within {limit:.0f} s: {what}")


class Trial:
    def __init__(self, work: Path, pictures: Path, start: str) -> None:
        from huggingface_hub import hf_hub_download
        self.work, self.start = work, start
        (work / "releases").mkdir(parents=True)
        self.releases = {}
        root = work / "LocaLM"
        with zipfile.ZipFile(self.release(start)) as z:
            z.extractall(root)
        self.public, self.sign = signer()
        self.install = ru.Install(root, ru.serve(work))
        self.install.env["LOCALM_API_KEY"] = KEY
        self.install.uv = Path(shutil.which("uv"))   # releases before 0.3.3 put none in .venv
        self.model = Path(ru.fetch("model", lambda: hf_hub_download(*ru.MODEL, local_dir=work / "model")))
        self.pictures = Pictures(pictures)
        tell(f"== {start}, installed with its own setup")
        self.install.setup(self.model)
        if self.install.version != start:
            raise ru.Wrong(f"this is LocaLM {self.install.version}, not {start}")

    def release(self, version: str) -> Path:
        if version not in self.releases:
            repo = os.environ.get("GITHUB_REPOSITORY", "Matlan1/localm")
            target = self.work / "releases" / f"localm-{version}.zip"
            ru.fetch(target.name, lambda: subprocess.run(
                ["gh", "release", "download", f"v{version}", "-R", repo, "-D", str(target.parent), "--clobber",
                 "-p", target.name, "-p", f"{target.name}.sig"], check=True))
            self.releases[version] = target
        return self.releases[version]

    def offer_new(self, patch: str = "") -> None:
        """Serve this build, as version NEW, and let the installed version trust its key."""
        build = self.work / f"new-{time.monotonic_ns()}.zip"
        pack(build, patch)
        self.sign(build)
        trust = self.install.root / "localm" / "updater.py"
        text, count = re.subn(r'("release": \{\s*"threshold": 1,\s*"keys": \[\s*")[0-9a-f]{64}',
                              rf"\g<1>{self.public}", trust.read_text(encoding="utf-8"), count=1)
        if count != 1:
            raise ru.Wrong("the key of the installed release was not found")
        trust.write_text(text, encoding="utf-8")
        ru.Updates.version, ru.Updates.build = NEW, build

    def offer(self, version: str) -> None:
        ru.Updates.version, ru.Updates.build = version, self.release(version)

    # ---- the page

    def whoami(self) -> str:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{ru.PORT}/whoami", timeout=5) as r:
                return str(json.load(r).get("version") or "")
        except (OSError, ValueError):
            return ""

    def serve_page(self) -> None:
        log = open(self.work / "server.log", "a", encoding="utf-8")
        subprocess.Popen([str(self.install.localm), "gui", "--no-model", "--no-browser", "--port", str(ru.PORT)],
                         cwd=self.install.root, env=self.install.env, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=log)
        until("the server answers", self.whoami, 600)

    def post(self, body: dict) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{ru.PORT}/api/update/apply", method="POST", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(request, timeout=3600) as reply:
            return json.load(reply)

    def press(self, **body) -> None:
        """Press "Update" on the page, twice where it asks."""
        self.result.unlink(missing_ok=True)
        reply = self.post(body)
        if reply.get("needs_confirmation") == "processes":
            reply = self.post(body)
        tell(f"   the page is told: applied={reply.get('applied')} error={reply.get('error')}")
        if not reply.get("applied"):
            raise ru.Wrong(f"the page did not start the update: {reply}")

    @property
    def result(self) -> Path:
        return self.install.home / "updates" / "update-result.json"

    def outcome(self, state: str, version: str, saying: str = "", limit: float = 3600) -> dict:
        until("the update ends", self.result.is_file, limit)
        time.sleep(1)
        found = json.loads(self.result.read_text(encoding="utf-8"))
        tell(f"   outcome: {found['note']}")
        for line in found.get("notes") or ():
            tell(f"     note: {line}")
        if found["state"] != state or self.install.version != version or saying not in found["note"]:
            raise ru.Wrong(f"expected {state} {version} {saying!r}, got {found}")
        return found

    def runs(self, version: str) -> None:
        until(f"LocaLM {version} answers again", lambda: self.whoami() == version, 600)
        tell(f"   LocaLM {version} answers on the port again")

    def stop_server(self) -> None:
        self.install.run(self.install.localm, "stop", ok=False, limit=180)
        until("the server is gone", lambda: not self.whoami(), 180)

    def answers(self) -> None:
        self.install.env.pop("LOCALM_API_KEY")
        try:
            self.install.answers(self.model)
        finally:
            self.install.env["LOCALM_API_KEY"] = KEY

    def logs(self) -> None:
        for log in sorted(self.install.home.glob("logs/*.log")):
            tell(f"--- the end of {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-5000:]}")


# ------------------------------------------------------------------ the cases

def up_and_back(t: Trial) -> None:
    t.offer_new()
    t.serve_page()
    t.pictures.label = f"from-{t.start}-up"
    t.press()
    t.outcome("new", NEW)
    t.runs(NEW)
    time.sleep(8)
    t.pictures.label = ""
    t.stop_server()
    t.answers()
    ru.nothing_taken_for_the_persons(t.install)
    t.offer(t.start)
    t.serve_page()
    t.pictures.label = f"back-to-{t.start}"
    t.press(version=t.start)
    t.outcome("new", t.start)
    t.runs(t.start)
    time.sleep(8)
    t.pictures.label = ""
    t.stop_server()
    t.answers()


def waits(t: Trial) -> bool:
    log = t.install.home / "logs" / "update-applier.log"
    return log.is_file() and "stand-in for a slow line" in log.read_text(encoding="utf-8", errors="replace")


def forget_log(t: Trial) -> None:
    (t.install.home / "logs" / "update-applier.log").unlink(missing_ok=True)


def stops(t: Trial) -> None:
    before = t.install.packages()
    tell("== refused while it prepares")
    t.offer_new(REFUSE)
    t.serve_page()
    t.pictures.label = "refused"
    t.press()
    t.outcome("old", t.start, "not enough room", 900)
    t.runs(t.start)
    time.sleep(8)
    if WINDOWS:
        tell("== the window closed by hand while it prepares")
        import ctypes
        t.offer_new(SLOW)
        forget_log(t)
        t.pictures.label = "closed-by-hand"
        t.press()
        until("preparing runs", lambda: waits(t) and window(), 900)
        time.sleep(6)
        ctypes.windll.user32.PostMessageW(window(), 0x0010, 0, 0)
        t.outcome("old", t.start, "you stopped it", 300)
        t.runs(t.start)
        time.sleep(8)
        until("the window closed", lambda: not window(), 60)
    t.pictures.label = ""
    t.stop_server()
    if not WINDOWS:
        tell("== Ctrl+C in a terminal while it prepares")
        ctrl_c(t)
    until("no preparing is left running", lambda: not processes("_update-prepare"), 30)
    if t.install.packages() != before:
        raise ru.Wrong("a stopped update changed the packages")
    tell("== killed while it prepares, then a new start")
    t.offer_new(SLOW)
    forget_log(t)
    t.serve_page()
    t.pictures.label = "killed"
    t.press()
    until("preparing runs", lambda: waits(t), 900)
    time.sleep(4)
    for p in processes("update_mechanism", "apply"):
        kill_tree(p)
    t.pictures.label = ""
    time.sleep(10)
    for p in processes("localm", "gui"):
        kill_tree(p)
    t.serve_page()
    t.runs(t.start)
    tell("== and a whole update after it")
    t.offer_new()
    t.pictures.label = "after-a-kill"
    t.press()
    t.outcome("new", NEW)
    t.runs(NEW)
    t.pictures.label = ""
    t.stop_server()
    t.answers()


def ctrl_c(t: Trial) -> None:
    import pty
    import select
    import signal
    t.offer_new(SLOW)
    t.result.unlink(missing_ok=True)
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(t.install.root)
        os.execve("/bin/bash", ["bash", "-c", f"trap : INT; '{t.install.localm}' update --yes; sleep 1200"],
                  t.install.env)
    said, sent = "", False
    end = time.monotonic() + 1200
    while time.monotonic() < end and not (sent and t.result.is_file()):
        if select.select([fd], [], [], 1)[0]:
            try:
                said += os.read(fd, 4096).decode("utf-8", errors="replace")
            except OSError:
                break
        if not sent and "stand-in for a slow line" in said:
            time.sleep(4)
            os.write(fd, b"\x03")
            sent = True
            tell("   Ctrl+C sent")
    tell(said[-4000:])
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    if not sent:
        raise ru.Wrong("preparing never ran in the terminal")
    t.outcome("old", t.start, "you stopped it", 120)


def old_way(t: Trial) -> None:
    """0.3.2 and 0.3.3 copy the files with their own updater and call neither check nor apply."""
    t.install.env.pop("LOCALM_API_KEY")
    t.offer_new()
    tell(t.install.run(t.install.localm, "update", "--yes", ok=False)[-4000:])
    time.sleep(20)
    tell(f"   before the first start: LocaLM {t.install.version}")
    t.install.answers(t.model)
    if t.result.is_file():
        tell(f"   the first start says: {t.result.read_text(encoding='utf-8')[:3000]}")
    if t.install.version != NEW:
        raise ru.Wrong(f"this is LocaLM {t.install.version}, not {NEW}")


def cut_by_the_old_way(t: Trial) -> None:
    """An update to 0.3.7b3, which prepares inside check, is cut off; then this build."""
    t.offer("0.3.7b3")
    t.serve_page()
    threading.Thread(target=lambda: quietly(t.post, {"version": "0.3.7b3"}), daemon=True).start()
    check = until("check runs", lambda: processes("update_mechanism", "check"), 900)
    time.sleep(3)
    for p in [*check, *processes("localm", "gui")]:
        kill_tree(p)
    tell("== cut off; now this build")
    time.sleep(5)
    t.offer_new()
    t.serve_page()
    t.runs(t.start)
    t.press()
    t.outcome("new", NEW)
    t.runs(NEW)
    t.stop_server()
    t.answers()


def quietly(call, *args) -> None:
    try:
        call(*args)
    except OSError:
        pass


CASES = {"from-0.3.6": ("0.3.6", up_and_back), "from-0.3.7b3": ("0.3.7b3", up_and_back),
         "stops": ("0.3.7b3", stops), "from-0.3.3": ("0.3.3", old_way), "from-0.3.2": ("0.3.2", old_way),
         "cut": ("0.3.6", cut_by_the_old_way)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--pictures", type=Path, required=True)
    args = ap.parse_args()
    start, run = CASES[args.case]
    t = None
    try:
        t = Trial(args.work.resolve(), args.pictures.resolve(), start)
        run(t)
    except (ru.Wrong, subprocess.SubprocessError, OSError) as e:
        print(f"::error::{args.case}: {str(e).splitlines()[0][:300]}")
        tell(f"NOT DONE\n{e}")
        if t:
            t.logs()
        return 1
    if t and args.case in ("stops", "from-0.3.6"):
        t.logs()
    tell("== done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
