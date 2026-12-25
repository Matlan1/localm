"""Temporary, at GitHub: a real 0.3.6, a real new set built beside it, the real switch, and back."""
import json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts")); import real_update as R
work, target, leg = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]; NT = os.name == "nt"; BAD = []
(work / "last").mkdir(parents=True); old, new = work / "last/localm-0.3.6.zip", work / "new.zip"
subprocess.run(["gh", "release", "download", "v0.3.6", "-R", "Matlan1/localm", "-D", str(old.parent), "-p", old.name, "-p", old.name + ".sig"], check=True)
root = work / "LocaLM"; zipfile.ZipFile(old).extractall(root); version = R.pack(target, new, None); I = R.Install(root, R.serve(work)); LOG = work / "whole.log"; LOG.write_text("")
MODELS = leg == "models"
if MODELS and not NT:                                                 # the install that cannot update today: setup sees an Intel card
    plain = I._no_card
    def card():
        f = plain(); (f / "lspci").write_text("#!/bin/sh\necho '03:00.0 VGA compatible controller: Intel Corporation DG2 [Arc A770] (rev 08)'\n"); return f
    I._no_card = card
if MODELS: all_packages = I.packages; I.packages = lambda: {}
from huggingface_hub import hf_hub_download
model = Path(hf_hub_download(*R.MODEL, local_dir=work / "model")); I.setup(model)
if MODELS: I.packages = all_packages
if MODELS and NT:                                                     # as setup does beside the CUDA runtime
    mark = next(root.glob("runtime/**/.localm-backend")); mark.write_text("cuda " + mark.read_text(encoding="utf-8").split()[-1], encoding="utf-8"); pins, coupled = ".venv/localm-torch-pins.txt", ".venv/localm-torch-coupled.txt"
    I.run(I.uv, "pip", "install", "-p", ".venv", *I.run(I.python, "-P", "-m", "localm.hwdetect", "torch-args", "cuda").split()); I.run(I.python, "-P", "-m", "localm.hwdetect", "torch-pins", "--out", pins); I.run(I.uv, "pip", "install", "-p", ".venv", "-e", ".[hf,audio]", "-c", pins)
    I.run(I.python, "-P", "-m", "localm.hwdetect", "torch-coupled", "--out", coupled); I.run(I.uv, "pip", "install", "-p", ".venv", "-r", coupled, "-c", pins)
if not MODELS: R.look(I, "0.3.6", None)
third = work / "third.zip"; R.pack(target, third, "0.3.8")
def offer(v, build):
    """The update server has *build*; the installed copy trusts the key it is signed with."""
    trust = root / "localm/updater.py"; text, count = re.subn(r'("release": \{\s*"threshold": 1,\s*"keys": \[\s*")[0-9a-f]{64}', rf"\g<1>{R.sign(build)}", trust.read_text(encoding="utf-8"), count=1); assert count == 1
    trust.write_text(text, encoding="utf-8"); R.Updates.version, R.Updates.build = v, build
offer(version, new); BASE = f"http://127.0.0.1:{R.PORT}"
I.run(I.uv, "pip", "install", "-p", I.python, "cowsay"); shown = [0]
def tell(*a): print(*a, flush=True)
def check(what, good, more=""):
    tell(f"   {'ok ' if good else 'BAD'} {what}{': ' + str(more)[:300] if more != '' else ''}"); BAD.append(what) if not good else None
def said():
    t = LOG.read_text(encoding="utf-8").splitlines(); new_lines = t[shown[0]:]; shown[0] = len(t)
    for x in new_lines: tell("      | " + x[:420])
    return "\n".join(new_lines)
def until(pattern, limit=1500, start=None):
    begin = len(LOG.read_text(encoding="utf-8")) if start is None else start; end = time.monotonic() + limit
    while time.monotonic() < end:
        m = re.search(pattern, LOG.read_text(encoding="utf-8")[begin:])
        if m: said(); return m.group(0)
        if "NOT DONE" in LOG.read_text(encoding="utf-8")[begin:]: said(); return ""
        time.sleep(1)
    said(); return ""
def get(path, data=None, token=None, t=30):
    q = urllib.request.Request(BASE + path, data=data, headers={**({"Authorization": f"Bearer {token}"} if token else {}), "Content-Type": "application/json", "Origin": BASE})
    try:
        with urllib.request.urlopen(q, timeout=t) as r: return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e: return e.code, e.read().decode("utf-8", "replace")
    except OSError as e: return 0, repr(e)
def up(want=None, limit=300):
    end = time.monotonic() + limit; b = ""
    while time.monotonic() < end:
        s, b = get("/whoami", t=5)
        if s == 200 and (want is None or json.loads(b)["version"] == want): return json.loads(b)["version"]
        time.sleep(1)
    return f"NO ANSWER ({b[:120]})"
def server():
    out = open(work / "server.log", "a", encoding="utf-8"); subprocess.Popen([str(I.localm), "gui", model.stem, "--no-browser", "--port", str(R.PORT)], cwd=root, env=I.env, stdin=subprocess.DEVNULL, stdout=out, stderr=out)
FAILED = []; BASE_ = {}
def chat(n=10):
    for _ in range(40):
        s, b = get("/v1/chat/completions", json.dumps({"model": model.stem, "max_tokens": n, "messages": [{"role": "user", "content": "Tell me a long story."}]}).encode(), t=600)
        if s == 200: return json.loads(b)["choices"][0]["message"]["content"]
        FAILED.append(f"{s} {b[:120]}"); time.sleep(3)
    return ""
def press(mode):
    (work / "mode.json").write_text(json.dumps({"mode": mode})); begin = len(LOG.read_text(encoding="utf-8"))
    s, page = get("/"); m = re.search(r'LOCALM_[A-Z_]*TOKEN\w*\s*=\s*"([^"]+)"|token\W{1,6}([\w-]{20,})', page); token = next((g for g in m.groups() if g), None) if m else None
    s, b = get("/api/update/apply", b"", token, 900)
    if '"needs_confirmation":' in b.replace(" ", ""): s, b = get("/api/update/apply", b"", token, 900)
    check("Update pressed", s == 200 and '"applied":true' in b.replace(" ", ""), b[:200]); return begin
def start(*args, fetching=True):
    """As a person does it, by the file in LocaLM's folder. Without *fetching* it only puts back what was cut."""
    argv = ["cmd", "/c", str(root / "localm.bat"), *args] if NT else ["bash", str(root / "localm.sh"), *args]
    r = subprocess.run(argv, cwd=root, env=I.env if fetching else {**I.env, "LOCALM_UPDATE_ID": "0" * 32}, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900); return r.returncode, (r.stdout + r.stderr).strip()
def folder():
    v = root / ".venv"; link = v.is_symlink() or (NT and os.path.isjunction(v)); return ("link to " + os.path.relpath(os.path.realpath(v), os.path.realpath(root)) if link else "real folder" if v.is_dir() else "NOTHING") + "; .venvs: " + str(sorted(p.name for p in (root / ".venvs").iterdir()) if (root / ".venvs").exists() else "none")
def whole(v, link):
    """LocaLM is completely version *v*."""
    f = folder(); check(f"it is {v}, packages in a {'link' if link else 'real folder'}", I.version == v and f.startswith("link" if link else "real"), f)
    built = subprocess.run([str(I.python), "-P", "-c", "from localm import setup_llama as s, updater_runtime as u; from localm.setup_llama import pins; lib = u.runtime_lib('.'); print(s._provisioned_build(lib), pins._PINNED_TAG)"], cwd=root, env=I.env, capture_output=True, text=True); pair = built.stdout.split()
    kept = MODELS and NT and "kept the cuda runtime" in ((root / "home/updates/update-result.json").read_text(encoding="utf-8") if (root / "home/updates/update-result.json").exists() else "")   # no card in this machine
    check("llama.cpp is the one of this version" + (", or kept and said so" if kept else ""), len(pair) == 2 and (pair[0] == pair[1] or kept), (built.stdout + built.stderr[-300:]).strip())
    have = I.packages(); tell("      ", {n: have.get(n) for n in ("torch", "torchvision", "transformers", "huggingface-hub", "tokenizers", "timm", "decord")}) if MODELS else None
    if MODELS:
        lock = R.locked(root); check("PyTorch is there", "torch" in have and "+" in have["torch"], have.get("torch"))
        if v != "0.3.6": check("transformers is the one of its list", have.get("transformers") == lock.get("transformers"), f"{have.get('transformers')}, list {lock.get('transformers')}")
        said_ = subprocess.run([str(I.python), "-c", "import torch; from transformers import AutoModelForCausalLM, LlamaConfig\nm = AutoModelForCausalLM.from_config(LlamaConfig(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, vocab_size=64))\nprint(tuple(m.generate(torch.tensor([[1, 2]]), max_new_tokens=3).shape))"], cwd=work, env=I.env, capture_output=True, text=True); check("a Hugging Face model answers", said_.returncode == 0 and "(1, 5)" in said_.stdout, (said_.stdout + said_.stderr)[-250:])
    try: R.look(I, v, have.get("torch") if MODELS else None); check("the packages are those of its list", True)
    except R.Wrong as e: check("the packages are those of its list", False, e)
    cow = root / ".venv" / ("Scripts/cowsay.exe" if NT else "bin/cowsay"); r = subprocess.run([str(cow), "-t", "moo"], capture_output=True, text=True) if cow.exists() else None
    check("the person's own package came along and its program runs", bool(r) and r.returncode == 0 and "moo" in r.stdout, r.stderr[-200:] if r else "not there")
    s = subprocess.run([str(I.uv), "pip", "check", "-p", str(I.python)], capture_output=True, text=True, env=I.env); now_ = sorted(x for x in (s.stdout + s.stderr).splitlines() if x.startswith("The package")); BASE_.setdefault("0.3.6", now_)
    check("uv pip check names nothing that the fresh 0.3.6 had not", set(now_) <= set(BASE_["0.3.6"]), now_)
    r = json.loads(p.read_text(encoding="utf-8")) if (p := root / "home/updates/update-result.json").exists() else {}; tell("      Settings shows:", str(r.get("note"))[:200], r.get("notes"))
def talks(v):
    check(f"{v} answers by itself", up(v) == v, up()); t = chat(); check("the model answers", bool(t), repr(t[:60]))
def back(cuts=()):
    tell("== back to 0.3.6"); R.Updates.version, R.Updates.build = "0.3.6", old; stays = I.version
    I.run(I.localm, "stop", ok=False); time.sleep(4); begin = len(LOG.read_text(encoding="utf-8"))
    if cuts: (work / "cut").write_text(cuts[0])
    r = subprocess.run([str(I.localm), "update", "--to", "0.3.6", "--yes"], cwd=root, env=I.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800); tell(f"      localm update --to: exit {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
    begin = chain(cuts, stays, begin, True); check("it went back", bool(until("SWITCHED to 0.3.6", 1500, begin))); whole("0.3.6", False); server(); talks("0.3.6"); I.run(I.localm, "stop", ok=False); time.sleep(3)
def chain(cuts, stays, begin, link):
    for n, c in enumerate(cuts):
        got = until(f"CUT at {c}|NOT DONE.*|did not work.*|SWITCHED", 1500, begin); check(f"the power went at '{c}'", got == f"CUT at {c}", got); tell("      now:", folder()); time.sleep(3)
        code, out = start("--version", fetching=False); check(f"the next start works and is {stays}", code == 0 and re.search(rf"^localm, version {re.escape(stays)}\s*$", out, re.M), f"{code} {out[-300:]}"); said(); whole(stays, link)
        begin = len(LOG.read_text(encoding="utf-8")); (work / "cut").write_text(cuts[n + 1]) if n + 1 < len(cuts) else None
        if n + 1 < len(cuts) and cuts[n + 1] == "answered": server(); check(f"{stays} answers", up(stays) == stays)
        else: start("--version")
    return begin
whole("0.3.6", False)
server(); check("0.3.6 answers", up("0.3.6") == "0.3.6"); check("the model answers", bool(chat()))
if leg == "window":
    tell("== press Update and wait, the new version does not start here"); (work / "break").write_text(""); b = press("window"); check("it was put back", until("put back: .*", 2400, b).startswith("put back: old []")); talks("0.3.6"); I.run(I.localm, "stop", ok=False); time.sleep(3); whole("0.3.6", False)
    server(); talks("0.3.6"); time.sleep(20); check("a start does not try it again", "fetching begins" not in said())
    tell("== press Update again and wait: it takes over by itself"); b = press("window"); check("it switched", bool(until(f"SWITCHED to {re.escape(version)}", 2400, b))); talks(version); I.run(I.localm, "stop", ok=False); time.sleep(3); whole(version, True); back()
if MODELS:
    tell("== the build fails while the person waits"); (work / "nobuild").write_text(""); b = press("window"); until("starts again|NOT DONE", 300, b); time.sleep(5); said(); talks("0.3.6"); I.run(I.localm, "stop", ok=False); time.sleep(3); (root / ".localm-update/next/stopped").write_text("{}"); server(); up("0.3.6")
    tell("== press Update and wait, with PyTorch and the Hugging Face packages"); b = press("window"); check("it switched", bool(until(f"SWITCHED to {re.escape(version)}", 5400, b))); talks(version); I.run(I.localm, "stop", ok=False); time.sleep(3); whole(version, True); back()
if leg == "meanwhile":
    tell("== press Update, go on using LocaLM"); b = press("meanwhile"); check("the new version took it over", bool(until("taken over.*", 120, b))); talks("0.3.6"); going, replies = [True], []; FAILED.clear()
    def use():
        while going[0]: replies.append(len(chat(400)))
    t = threading.Thread(target=use); t.start(); check("the new set gets complete while it answers", bool(until("new environment is complete", 2400, b))); check("it waits because LocaLM answers", bool(until("waits: answers with", 600, b))); time.sleep(40); check("no switch while it answers", "switch:" not in LOG.read_text(encoding="utf-8")[b:])
    tell("      a command beside it"); side = subprocess.Popen([str(I.localm), "run", model.stem], cwd=root, env=I.env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(15)
    going[0] = False; t.join(); check("it waits for a chat in a terminal", bool(until("waits: runs beside: run", 120, b)) and side.poll() is None); a = get("/api/ps")[1]; check("the person's model stays loaded while it waits", model.stem in a, a[:250]); time.sleep(20); check("no switch meanwhile", "switch:" not in LOG.read_text(encoding="utf-8")[b:]); side.stdin.close(); side.wait(60)
    check("no answer was cut", replies and all(replies) and not FAILED, f"{len(replies)} answers, shortest {min(replies)} characters, {len(FAILED)} failed: {FAILED[:3]}"); check("idle: it switched by itself", bool(until(f"SWITCHED to {re.escape(version)}", 900, b))); talks(version); I.run(I.localm, "stop", ok=False); time.sleep(3); whole(version, True)
    tell("== a second update, from a link to a link, with the terminal"); offer("0.3.8", third); b = len(LOG.read_text(encoding="utf-8")); r = subprocess.run([str(I.localm), "update", "--yes"], cwd=root, env=I.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800); tell(f"      localm update: exit {r.returncode}: {(r.stdout + r.stderr).strip()[-200:]}")
    check("it switched", bool(until("SWITCHED to 0.3.8", 2400, b))); whole("0.3.8", True); server(); talks("0.3.8"); I.run(I.localm, "stop", ok=False); time.sleep(3); back()
if leg == "cuts":
    cuts = ["half built", "record", "files", "env away", "env linked", "steps", "starting", "answered"]; tell("== press Update, the power goes at every step"); (work / "cut").write_text(cuts[0]); b = press("meanwhile"); check("the old version is back", up("0.3.6") == "0.3.6"); until("CUT at half built", 600, b); I.run(I.localm, "stop", ok=False); time.sleep(3)
    b = chain(cuts, "0.3.6", b, False); check("then it switched", bool(until(f"SWITCHED to {re.escape(version)}", 2400, b))); I.run(I.localm, "stop", ok=False); time.sleep(3); whole(version, True); server(); talks(version); back(["link away", "renamed", "files", "steps", "starting"])
tell("== uninstall"); r = subprocess.run(["cmd", "/c", str(root / "setup.bat"), "uninstall", "--yes"] if NT else ["bash", "setup.sh", "--uninstall", "--yes"], cwd=root, env=I.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
check("0.3.6 removes everything", r.returncode == 0 and not any((root / x).exists() for x in (".venv", ".venvs", ".python")) and (not (root / ".localm-update").exists() or [p.name for p in (root / ".localm-update").iterdir()] == ["kept"]), f"exit {r.returncode}; left: {[p.name for p in root.iterdir() if p.name.startswith('.')]}")
for f in sorted((root / "home/logs").glob("*applier*")) if BAD else (): tell(f"--- {f.name}\n" + f.read_text(encoding="utf-8", errors="replace")[-3500:])
if BAD: tell("--- the server's output\n" + (work / "server.log").read_text(encoding="utf-8", errors="replace")[-3000:])
tell(f"== {len(BAD)} not as wanted: {BAD}"); sys.exit(bool(BAD))
