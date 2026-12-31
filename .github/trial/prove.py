"""Runs the tests of proofs.json, then each of its tests with a part of the code taken out."""
import json, os, re, signal, subprocess, sys, tempfile
from pathlib import Path

import psutil

SILENT_MINUTES = 10
RED = re.compile(r"(?:FAILED|ERROR) (\S.*?)(?: - .*)?$|\s*(?:not ok \d+ - |\u2716 )(?!failing tests:)(.+?)(?: \([\d.]+ms\))?(?: # .*)?$")
shard, count = int(sys.argv[1]), int(sys.argv[2])
plan = json.loads(Path(".github/trial/proofs.json").read_text(encoding="utf-8"))


def _names(said: str) -> str:
    """The name of every red test, in case the end of the output does not reach back to the first."""
    red = list(dict.fromkeys((m[1] or m[2])[:190] for m in map(RED.match, said.splitlines()) if m))
    return "".join(f"   red: {name}\n" for name in red[:80]) + "\n" if red else ""


def _used(p) -> dict:
    """The processor seconds of each process of *p* and what it started."""
    used = {}
    for one in [p, *p.children(recursive=True)]:
        try:
            used[one.pid] = sum(one.cpu_times()[:2])
        except psutil.Error:
            pass
    return used


def ended(cmd):
    """(exit code, output) of *cmd*. A certain hang, SILENT_MINUTES without output and under a second of processor time
    in each of them, is ended with what it started; the code is None then. Nothing else ends it."""
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        silent, size, used, code = 0, 0, {}, None
        while silent < SILENT_MINUTES:
            try:
                code = p.wait(60)
                break
            except subprocess.TimeoutExpired:
                pass
            before, was, size = used, size, os.fstat(out.fileno()).st_size
            try:
                used = _used(psutil.Process(p.pid))
            except psutil.Error:
                continue
            quiet = size == was and used.keys() == before.keys() and sum(used.values()) - sum(before.values()) < 1
            silent = silent + 1 if quiet else 0
        else:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        out.seek(0)
        return code, out.read().decode("utf-8", "replace").replace("\r\n", "\n")


def run(tests):
    """(green, failed as a test does, the end of the output); red is None when it hung and was ended"""
    green, red, said = True, False, ""
    for js in (False, True):
        mine = [t for t in tests if t.split("::")[0].endswith((".mjs", ".js")) == js]
        if not mine:
            continue
        cmd = ["node", "--test", *mine] if js else [
            sys.executable, "-m", "pytest", *mine, "-q", "-rf", "-o", "faulthandler_timeout=120", "-m", "not integration", "-p", "no:cacheprovider"]
        code, out = ended(cmd)
        if code is None:
            return False, None, out[-3000:]
        green &= code == 0
        red |= bool(re.search(r"^# fail [1-9]|^\S+ fail [1-9]", out, re.M)) if js else code == 1
        said += "".join(line[:300] + "\n" for line in out[:-1800].splitlines() if RED.match(line))
        said += out[-1800:]
    return green, red, said


bad = 0
everything = list(dict.fromkeys([*plan.get("tests", ()), *(t for p in plan.get("proofs", ()) for t in p["tests"])]))
files = list(dict.fromkeys(t.split("::")[0] for t in everything))
mine = [t for t in everything if files.index(t.split("::")[0]) % count == shard - 1]
if mine:
    green, red, said = run(mine)
    print(f"RESULT {'green' if green else 'RED'}: the tests on the code as it is{f' hung: {SILENT_MINUTES} minutes without output and processor time' * (red is None)}\n{_names(said)}{said[-4000:]}", flush=True)
    bad += not green
for n, proof in enumerate(plan.get("proofs", ())):
    if n % count != shard - 1:
        continue
    before, why = {}, ""
    try:
        for e in proof["edits"]:
            path = Path(e["file"])
            raw = path.read_bytes()
            before.setdefault(path, raw)
            text = raw.decode("utf-8").replace("\r\n", "\n")
            if text.count(e["old"]) != 1:
                why = f"'old' stands {text.count(e['old'])} times in {path}"
                break
            path.write_bytes(text.replace(e["old"], e["new"]).encode("utf-8"))
        if not why:
            green, red, said = run(proof["tests"])
            why = ("NOT CAUGHT, the tests stay green" if green else "" if red else
                   f"NOT CAUGHT, the tests hang, ended after {SILENT_MINUTES} minutes without output and processor time:\n{said}" if red is None else
                   "the broken code does not run at all:\n" + said)
    finally:
        for path, raw in before.items():
            path.write_bytes(raw)
    print(f"RESULT {'WRONG' if why else 'caught'}: {proof['name']}" + (f" - {why}" if why else ""), flush=True)
    bad += bool(why)
print(f"RESULT END shard {shard} of {count}: {bad} wrong", flush=True)
sys.exit(bool(bad))
