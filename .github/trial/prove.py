"""Runs the tests of proofs.json, then each of its tests with a part of the code taken out."""
import json, re, subprocess, sys
from pathlib import Path

shard, count = int(sys.argv[1]), int(sys.argv[2])
plan = json.loads(Path(".github/trial/proofs.json").read_text(encoding="utf-8"))


def run(tests):
    """(green, failed as a test does, the end of the output)"""
    green, red, said = True, False, ""
    for js in (False, True):
        mine = [t for t in tests if t.split("::")[0].endswith((".mjs", ".js")) == js]
        if not mine:
            continue
        cmd = ["node", "--test", *mine] if js else [
            sys.executable, "-m", "pytest", *mine, "-q", "-rf", "-m", "not integration", "-p", "no:cacheprovider"]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = p.stdout + p.stderr
        green &= p.returncode == 0
        red |= bool(re.search(r"^# fail [1-9]|^\S+ fail [1-9]", out, re.M)) if js else p.returncode == 1
        said += out[-1800:]
    return green, red, said


bad = 0
everything = list(dict.fromkeys([*plan.get("tests", ()), *(t for p in plan.get("proofs", ()) for t in p["tests"])]))
files = list(dict.fromkeys(t.split("::")[0] for t in everything))
mine = [t for t in everything if files.index(t.split("::")[0]) % count == shard - 1]
if mine:
    green, _, said = run(mine)
    print(f"RESULT {'green' if green else 'RED'}: the tests on the code as it is\n{said[-4000:]}", flush=True)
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
            why = "NOT CAUGHT, the tests stay green" if green else "" if red else "the broken code does not run at all:\n" + said
    finally:
        for path, raw in before.items():
            path.write_bytes(raw)
    print(f"RESULT {'WRONG' if why else 'caught'}: {proof['name']}" + (f" - {why}" if why else ""), flush=True)
    bad += bool(why)
print(f"RESULT END shard {shard} of {count}: {bad} wrong", flush=True)
sys.exit(bool(bad))
