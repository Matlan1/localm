# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporary, for a trial at GitHub: a new version takes the update over, builds its whole
Python environment beside the running old version, waits until that is idle, and switches."""
import base64, csv, hashlib, json, os, platform, re, shlex, shutil, ssl, subprocess, sys, time, urllib.error, urllib.request, uuid
from pathlib import Path
from . import applier, disk, job, mover, restoring, shared, steps, steps_data, steps_packages, steps_probe, steps_update, window  # noqa: F401

NT = os.name == "nt"
BIN, EXE = ("Scripts", ".exe") if NT else ("bin", "")
FLAGS = {"creationflags": 0x08000200} if NT else {"start_new_session": True}
HERE = Path(__file__).resolve().parent
GO = '''import json, os, sys
def server_line():
    a = list(getattr(sys, "orig_argv", ()) or ())
    for n, x in enumerate(a[1:], 1):
        if x == "-m" and a[n + 1:n + 2] == ["localm"]: return a[n + 2:]
        if os.path.basename(x).lower() in ("localm", "localm.exe"): return a[n + 1:]
    return a[1:] if a and os.path.basename(a[0]).lower() == "localm.exe" else None
def starts_localm():
    a = list(getattr(sys, "orig_argv", ()) or ()); name = lambda p: os.path.basename(p).lower()
    if a and name(a[0]) == "localm.exe": return True
    for n, x in enumerate(a[1:6], 1):
        if x == "-m": return a[n + 1:n + 2] == ["localm"]
        if x == "-c": return False
        if not x.startswith("-"): return name(x) in ("localm", "localm.exe", "launcher.pyw")
    return False
def go(root):
    here = os.path.join(root, ".localm-update", "next")
    if os.environ.get("LOCALM_UPDATE_ID") or not starts_localm() or not os.path.exists(os.path.join(here, "press.json")) or os.path.exists(os.path.join(here, "stopped")): return
    line = server_line()
    if line and line[0] in ("gui", "serve"):
        name = os.path.join(here, "line-%d.json" % os.getpid())
        with open(name + ".new", "w", encoding="utf-8") as f: json.dump(line, f)
        os.replace(name + ".new", name)
    f = open(os.path.join(root, ".localm-update", "next.lock"), "a+b")
    try:
        if os.name == "nt":
            import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN)
    except OSError: return
    finally: f.close()
    import subprocess
    flags = {"creationflags": 0x08000200} if os.name == "nt" else {"start_new_session": True}
    subprocess.Popen([getattr(sys, "_base_executable", "") or sys.executable, "-I", "-S", os.path.join(here, "applier", "update_mechanism"), "fetch", root, "again"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
go(ROOT)
'''


class No(Exception):
    """This step did not work; str() says why."""


def nxt(root): return Path(root) / ".localm-update" / "next"
def python_in(env): return Path(env) / BIN / f"python{EXE}"
def site_of(env): return next(Path(env).glob("Lib/site-packages" if NT else "lib/python*/site-packages"))
def is_link(p): st = disk.lstat(Path(p)); return st is not None and disk.is_link(st)
def there(p): return os.path.lexists(p)
def log(root, text):
    with open(Path(root).parent / "whole.log", "a", encoding="utf-8") as f: f.write(f"{os.getpid()} {text}\n")
def load(p):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError): return {}
def save(p, value):
    t = Path(f"{p}.new"); t.write_text(json.dumps(value), encoding="utf-8"); disk._flush(t); os.replace(t, p)
def base(): return getattr(sys, "_base_executable", "") or sys.executable
def patient(what, call, tries=240):
    for n in range(tries):
        try: return call()
        except OSError as e:
            if n == tries - 1: raise No(f"{what}: {e}") from None
            time.sleep(0.25)


def cut(root, name, kill=None):
    """The power goes here, when the trial asks for it."""
    f = Path(root).parent / "cut"
    try: said = f.read_text().strip()
    except OSError: return
    if said != name: return
    f.unlink(); log(root, f"CUT at {name}")
    if kill: kill()
    os._exit(9)


# ------------------------------------------------- the environment: which one is current
#
# <update>/env.json: "old": where the set in use stands or goes, "new": where the new one stands,
# "from_real" / "to_real": whether .venv is / becomes a folder of its own and not a link, "set": the new set's mark.

MARK = ".localm-set"


def link_works(root):
    """Whether this drive can hold the link."""
    probe, target = Path(root) / ".venv.probe", Path(root) / ".localm-update"
    try:
        _link(probe, target); good = os.path.isdir(probe / "next"); no_link(probe); return good
    except OSError:
        if there(probe): (no_link if is_link(probe) else os.rmdir)(probe)
        return False


def _link(link, target):
    if NT:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else: os.symlink(os.path.relpath(target, Path(link).parent), link)
def no_link(link): (os.rmdir if NT else os.unlink)(link)


def set_link(venv, target):
    """.venv points at *target*: made whole under another name, then renamed."""
    side = venv.with_name(".venv.link")
    if there(side): (no_link if is_link(side) else os.rmdir)(side)
    _link(side, target)
    if not python_in(side).exists(): no_link(side); raise No(f"the link to {target} leads nowhere")
    os.rename(side, venv)


def off(venv):
    """Take a link or an empty folder at .venv away. Returns whether nothing is there now."""
    if is_link(venv): patient("the link", lambda: no_link(venv))
    elif there(venv) and not os.listdir(venv): patient("an empty .venv", lambda: os.rmdir(venv))
    return not there(venv)


def env_forward(root, work, stop=lambda n: None):
    """Make the new set the current one."""
    root, e = Path(root), load(work / "env.json"); venv, old, new = root / ".venv", root / e["old"], root / e["new"]
    if (venv / MARK).is_file() and (venv / MARK).read_text(encoding="utf-8") == e["set"]: return
    if e["from_real"] and not is_link(venv) and there(venv) and not there(old):
        patient("the packages in use", lambda: os.rename(venv, old)); stop("env away")
    if off(venv): stop("link away") if not e["from_real"] else None
    if e["to_real"]: patient("the new packages", lambda: os.rename(new, venv)); stop("renamed")
    else: patient("the link", lambda: set_link(venv, new)); stop("env linked")
    if (venv / MARK).read_text(encoding="utf-8") != e["set"]: raise No("another set of packages stands at .venv")


def env_back(root, work):
    """Undo :func:`env_forward` wherever it stopped; safe to repeat."""
    root, e = Path(root), load(work / "env.json")
    if not e: return
    venv, old, new = root / ".venv", root / e["old"], root / e["new"]
    if there(work / "venvs") and not there(root / ".venvs"): patient("the sets", lambda: os.rename(work / "venvs", root / ".venvs"))
    never = not off(venv) and e["from_real"] and not there(old)       # .venv was never moved
    if not never and there(venv):
        if not e["to_real"] or there(new): raise No("a folder nobody expects stands at .venv")
        patient("the new packages", lambda: os.rename(venv, new))
    if never: pass
    elif e["from_real"]: patient("the packages before", lambda: os.rename(old, venv))
    else: patient("the link", lambda: set_link(venv, old))
    if "/next/" not in e["new"] and there(new) and not there(nxt(root) / "venv"):
        try: os.rename(new, nxt(root) / "venv")                       # an older version's uninstall knows that place
        except OSError as x: log(root, f"the new set stays at {new}: {x}")
    try: os.rmdir(root / ".venvs")
    except OSError: pass


_put_back = steps_update.put_back
def put_back(lock, **kw):
    """As the update program's own, with the environment before the files: only for an update that is not over."""
    record = job.current(lock.root)
    if record is not None and record.phase not in (job.DONE, job.ENDED): env_back(lock.root, mover.work_folder(lock.root, record.id))
    return _put_back(lock, **kw)
steps_update.put_back = put_back


# ------------------------------------------------- the whole environment, built beside

def run(root, what, argv, *, cwd, env, ok=True):
    r = subprocess.run([str(a) for a in argv], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace", **({"creationflags": 0x08000000} if NT else {}))
    if r.returncode != 0:
        log(root, f"{what}: exit {r.returncode}: {r.stdout.strip()[-1500:]}")
        if ok: raise No(f"{what}: exit {r.returncode}")
    return r.stdout


def names(site): return {steps.shared.updater_components._canon(d.name.split("-")[0]): d for d in site.glob("*.dist-info")}


def point_at(root, site, tree):
    """LocaLM's own packages name *tree*, which they were built from: write *root* there."""
    done = []
    forms = [(str(tree), str(root)), (str(tree).replace("\\", "\\\\"), str(root).replace("\\", "\\\\")), (Path(tree).as_uri(), Path(root).as_uri())]
    for f in [*site.glob("*.pth"), *site.glob("*.dist-info/direct_url.json"), *site.glob("__editable__*.py")]:
        text = f.read_text(encoding="utf-8"); now = text
        for a, b in forms: now = now.replace(a, b)
        if now == text: continue
        t = f.with_name(f.name + ".new"); t.write_bytes(now.encode()); os.replace(t, f); rel = f.relative_to(site).as_posix(); done.append(rel)
        for record in site.glob("*.dist-info/RECORD"):
            rows = list(csv.reader(record.read_text(encoding="utf-8").splitlines()))
            if any(r and r[0] == rel for r in rows):
                sha = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(now.encode()).digest()).rstrip(b"=").decode()
                rows = [[rel, sha, str(len(now.encode()))] if r and r[0] == rel else r for r in rows]
                t = record.with_name("RECORD.new")
                with open(t, "w", encoding="utf-8", newline="") as o: csv.writer(o, lineterminator="\n").writerows(rows)
                os.replace(t, record)
    return done


def own_packages(root, new_env):
    """Copy the packages the person added, as real files."""
    old_site, new_site = site_of(root / ".venv"), site_of(new_env); have, here = names(new_site), names(old_site)
    import tomllib
    lock = {steps.shared.updater_components._canon(p["name"]) for p in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]}
    ours, todo = set(), ["localm", "torch", "torchvision", "transformers", "timm", "open-clip-torch"]    # and all they ask for
    while todo:
        name = todo.pop()
        if name in ours or name not in here: continue
        ours.add(name)
        for x in (here[name] / "METADATA").read_text(encoding="utf-8", errors="replace").split("\n\n")[0].splitlines():
            if x.startswith("Requires-Dist:"): todo.append(shared.updater_components._canon(re.match(r"[A-Za-z0-9._-]+", x[14:].strip()).group(0)))
    mine = sorted(set(here) - set(have) - lock - ours - {"localm-llama-runtime"})
    log(root, f"not taken along, packages of the version before: {sorted((set(here) & ours) - set(have))}")
    for name in mine:
        for row in csv.reader((here[name] / "RECORD").read_text(encoding="utf-8").splitlines()):
            if not row or row[0].endswith(".pyc"): continue
            a, b = Path(os.path.normpath(old_site / row[0])), Path(os.path.normpath(new_site / row[0]))
            if a.is_file() and not b.exists(): b.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(a, b); shutil.copymode(a, b)
    return mine


def pytorch(root, tree, F, uv, benv, env, update_id):
    """PyTorch and what is around it, by the commands of the new version's setup."""
    marker = next(root.glob("runtime/**/.localm-backend"), None); backend = marker.read_text(encoding="utf-8").split()[0] if marker else "cpu"
    own = steps_update.child_env(env, tree, os.environ["LOCALM_HOME"], update_id); hw = [str(python_in(F)), "-P", "-m", "localm.hwdetect"]
    have = names(site_of(root / ".venv"))["torch"].name[len("torch-"):-len(".dist-info")]; label = have.partition("+")[2]
    family = next((b for mark, b in (("cu", "cuda"), ("xpu", "sycl"), ("rocm", "hip")) if label.startswith(mark)), "")
    for asked in dict.fromkeys((backend, family)):                     # no card shows now: the family that is there stays
        spec = run(root, "torch-args", [*hw, "torch-args", asked], cwd=tree, env=own).strip().splitlines()[-1:] if asked else []
        log(root, f"PyTorch {have}; for {asked or 'its family'}: {spec}")
        if spec: break
    else: spec = [f"torch=={have} torchvision"] if not label or label == "cpu" else []
    if not spec: raise No(f"the new version names no PyTorch for {backend} or {label}")
    pip = [uv, "pip", "install", "--no-config", "-p", F]; around = ["-r", "pyproject.toml", "--extra", "hf", "--extra", "audio"]; pins, coupled = F / "localm-torch-pins.txt", F / "localm-torch-coupled.txt"
    if spec[0] == "-e .[gpu]": run(root, "PyTorch", [*pip, "-r", "pyproject.toml", "--extra", "gpu", "--extra", "audio"], cwd=tree, env=benv); return
    run(root, "PyTorch", [*pip, *shlex.split(spec[0])], cwd=tree, env=benv)
    run(root, "torch-pins", [*hw, "torch-pins", "--out", pins], cwd=tree, env=own); run(root, "transformers", [*pip, *around, "-c", pins], cwd=tree, env=benv)
    run(root, "torch-coupled", [*hw, "torch-coupled", "--out", coupled], cwd=tree, env=own); run(root, "timm and open_clip", [*pip, "-r", coupled, "-c", pins], cwd=tree, env=benv)


def build(root, st, env, uv, update_id):
    n = nxt(root); tree, F = n / "new", n / "venv"
    if there(F): disk.remove_tree(F)
    inside = (root / ".python") in Path(base()).resolve().parents
    which = ["--python-preference", "only-managed", "--python", platform.python_version()] if inside else ["--python", base()]
    benv = {k: v for k, v in env.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT")}; benv.update(UV_PROJECT_ENVIRONMENT=str(F), LOCALM_UPDATE_ID=update_id)
    run(root, "uv venv", [uv, "venv", "--no-config", "--offline", "--no-python-downloads", *which, "--relocatable", F], cwd=n, env=benv)
    (F / ".localm-venv").write_text(""); st["set_id"] = uuid.uuid4().hex; (F / MARK).write_text(st["set_id"], encoding="utf-8"); cut(root, "half built")
    log(root, "home in pyvenv.cfg: " + next(x for x in (F / "pyvenv.cfg").read_text().splitlines() if x.startswith("home")))
    extras = steps_packages.used_extras(root, tree, uv, env=env); log(root, f"extras: {extras}")
    run(root, "uv sync", [*steps_packages.sync_argv(uv, extras), "--no-python-downloads"], cwd=tree, env=benv)
    if "torch" in names(site_of(root / ".venv")): pytorch(root, tree, F, uv, benv, env, update_id)
    log(root, f"points at the installation: {point_at(root, site_of(F), tree)}")
    log(root, f"the person's own packages: {own_packages(root, F)}")
    if NT: run(root, "make-launcher", shared.selfcmd.argv("make-launcher", "--force", "--quiet", python=str(python_in(F))), cwd=tree, env=steps_update.child_env(env, tree, os.environ.get("LOCALM_HOME", ""), update_id))
    skipped = 0; count = 0
    for d, _, fs in os.walk(F):
        for f in fs:
            count += 1
            try: disk._flush(Path(d) / f)
            except OSError: skipped += 1
    log(root, f"on disk: {count} files, {skipped} not opened"); st.update(complete=True); keep(n, st); log(root, "the new environment is complete")


def parts(root, st, env, uv, update_id):
    """The runtime, fetched by the new version's own command beside the installed one."""
    n = nxt(root); work = mover.work_folder(root, update_id)
    shutil.copytree(n / "new", work / "new"); shutil.copytree(n / "applier", work / "applier")
    tree = Path(disk.short_path(work / "new"))                         # PowerShell cannot work in a folder of the long form
    F = root / st["set"] if not there(n / "venv") else n / "venv"
    run(root, "_update-prepare", shared.selfcmd.argv("_update-prepare", "--root", str(root), "--id", update_id, "--uv", uv, python=str(python_in(F))), cwd=tree,
        env=steps_update.child_env(env, tree, os.environ["LOCALM_HOME"], update_id), ok=False)
    prepared = disk.read_json(work / steps_update.PREPARED, 4 << 20)
    if not isinstance(prepared, dict) or prepared.get("refused"): raise No(f"the parts: {prepared}")
    prepared["torch"] = []; disk.write_json(work / steps_update.STEPS_FILE, steps_update._check({"sync": None, **prepared}))
    log(root, f"parts: {[p['label'] for p in prepared['parts']]}, uv {prepared['uv']}, notes {prepared['notes']}")


# ------------------------------------------------- is LocaLM idle?

def servers(root, home):
    procs = applier._procs(); pids = {e.pid: e for e in procs.list(disk.short_path(disk.real_folder(root)))}
    return [(e, pids[e["pid"]]) for e in (load(f) for f in (Path(home) / "run").glob("*.json")) if e.get("pid") in pids and e.get("port")]


def ask(entry, home, method, path, body=None, t=60):
    key = os.environ.get("LOCALM_API_KEY", "").strip()
    try: key = key or (Path(home) / "auth.key").read_text(encoding="utf-8").strip()
    except OSError: pass
    host = entry.get("host") or "127.0.0.1"; host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    q = urllib.request.Request(f"{entry.get('scheme') or 'http'}://{host}:{entry['port']}{path}", method=method, data=body,
                               headers={"Authorization": f"Bearer {key or entry.get('token')}", "Content-Type": "application/json"})
    no_check = ssl.create_default_context(); no_check.check_hostname = False; no_check.verify_mode = ssl.CERT_NONE
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=no_check))
    try:
        with opener.open(q, timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, None
    except (OSError, ValueError) as e: return 0, repr(e)


def others(root, known):
    """What of LocaLM runs beside the servers that can be asked (*known*, pids): a chat, a download,
    a coder task in a terminal, a server with another data folder, an MCP server in the middle of a
    call (:func:`call_of`; an idle one is started again by its client)."""
    procs = applier._procs(); table = procs.list(disk.short_path(disk.real_folder(root))); above = {e.parent[0] for e in table if e.pid in known and e.parent}
    return [e for e in table if e.recorded and e.pid != os.getpid() and e.pid not in known and e.pid not in above
            and not (e.parent and e.parent[0] in known) and e.purpose in procs.COMMANDS | {"command"} and (e.purpose != "mcp" or call_of(root, e))]


def call_of(root, e):
    """What the MCP server *e* is doing, as far as it shows outside its process."""
    procs, home = applier._procs(), Path(os.environ["LOCALM_HOME"]); since = max(procs.started_at(e.pid) or 0, time.time() - 86400)   # one left by a crash is not work
    for folder in (home / "mcp-images", home / "gui_images", *(home / "run" / "private-media").glob(f"{e.pid}-*")):
        for f in folder.rglob("*") if folder.is_dir() else ():
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and (s := disk.lstat(f)) and s.st_size == 0 and s.st_mtime >= since: return "a picture"
    table = procs._table(); children = procs._children(table); todo = list(children.get(e.pid, ()))
    while todo:
        pid = todo.pop(); image = procs._win_image(pid) if NT else os.path.realpath(f"/proc/{pid}/exe")
        if image and not procs._within(image, str(root)) and os.path.basename(image).lower() not in procs._CONSOLE_HOSTS: return f"a program: {os.path.basename(image)}"
        todo += children.get(pid, ())
    for f in (home / "sessions").glob(f"*_{e.pid}_*.jsonl"):
        if any(h.get("pid") == e.pid for h in disk.holders_of(f)): return "a coder task"
    return ""


def busy(entry, home):
    """What the server is doing, "" when nothing that it names; looks only."""
    s, a = ask(entry, home, "GET", "/api/activity")
    if s != 200: return f"cannot tell (activity {s} {a})"
    going = [o["kind"] for o in a["operations"] if o.get("status") == "running"]
    if going: return f"works on {going}"
    s, a = ask(entry, home, "GET", "/api/coder/sessions")
    if s == 200 and any(x.get("busy") for x in a.get("sessions") or ()): return "a coder task runs"
    jobs = load(Path(home) / "jobs" / "jobs.json").get("jobs") or []
    if any(isinstance(j, dict) and isinstance(j.get("claim"), dict) and j["claim"].get("pid") == entry["pid"] for j in (jobs.values() if isinstance(jobs, dict) else jobs)): return "a scheduled job runs"
    return ""


def answering(entry, home):
    """The last question, asked once right before the switch: an idle model is freed by it, one
    that answers is not touched. "" when nothing answers."""
    s, a = ask(entry, home, "POST", "/v1/models/unload")
    if s != 200: return f"cannot tell (unload {s} {a})"
    return f"answers with {a['skipped_in_use']}" if a.get("skipped_in_use") else ""


# ------------------------------------------------- the fetching

def spawn(root, *more, env=None):
    subprocess.Popen([base(), "-I", "-S", str(nxt(root) / "applier" / "update_mechanism"), "fetch", str(root), *more], cwd=str(Path(root).parent), env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **FLAGS)


def start_again(root, st, env):
    """The person waits and LocaLM is closed: the version that is there starts, whatever went wrong."""
    st = state(nxt(root)) or st                                       # a press since then counts
    if st["mode"] != "window" or not st["relaunch"]: log(root, f"nobody waits ({st['mode']}): nothing is started"); return
    watch, end = st.get("watch") or {}, time.monotonic() + 60          # its address says it, no list of processes that can fail
    while watch.get("port"):
        code, said = ask(watch, st["home"], "GET", "/whoami", t=3)
        if code: log(root, "LocaLM runs already"); return
        if "refused" in said.lower() or time.monotonic() > end: break  # nobody there; one that hangs does not keep the person waiting
        time.sleep(0.5)
    st["ended"] = st["press"]; keep(nxt(root), st); log(root, "the version that is there starts again")
    subprocess.Popen(st["relaunch"], cwd=st.get("cwd") or str(root), env={**env, "LOCALM_HOME": st["home"]}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **FLAGS)


#: What the press on Update says. Only the press writes it (press.json), and only the program
#: that builds writes state.json: a press can come while that one works.
PRESS = ("press", "old", "new", "downgrade", "home", "relaunch", "watch", "mode", "cwd")


def state(n):
    """The newest press with what was built for it, {} without one. The person of a press waits until its first try ended."""
    said = load(n / "press.json")
    if not said: return {}
    st = {**load(n / "state.json"), **said}
    if st.get("ended") == st["press"]: st["mode"] = "meanwhile"
    if st.get("tried") != st["press"]: st["tries"] = 0
    return st


def keep(n, st):
    save(n / "state.json", {k: v for k, v in st.items() if k not in PRESS})


def fetch(root, again=False):
    if again == "later": time.sleep(60)
    root = Path(root); n = nxt(root); fd = open(root / ".localm-update/next.lock", "a+b")
    try:
        if NT:
            import msvcrt; fd.seek(0); msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl; fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: return 0
    st = state(n)
    if not st: return 0
    (n / "builder").write_text(str(os.getpid()))
    if again and st.get("begun") == st["press"]: st["ended"] = st["press"]      # the first try of this press ended
    st["begun"] = st["press"]; keep(n, st)
    os.environ["LOCALM_HOME"] = st["home"]; home = st["home"]; said = ""
    log(root, f"fetching begins: {st['old']} -> {st['new']}, {'complete' if st.get('complete') else 'not complete'}")
    while there(job.record_path(root)): time.sleep(0.3)      # a start puts something back
    env, uv, update_id = restoring.environment(root), restoring.find_uv(root), uuid.uuid4().hex
    try:
        with steps.Work(root, update_id) as mine:
            if there(root.parent / "nobuild"): (root.parent / "nobuild").unlink(); raise No("the build fails, on purpose")
            if not st.get("complete"): cut(root, "building"); build(root, st, env, uv, update_id)
            parts(root, st, env, uv, update_id)
            quiet = 0
            while True:
                st = state(n)
                if not st: return 0                                   # the installation or the update is gone
                if there(n / "stopped"): log(root, "stopped by the person"); return 0
                found = servers(root, home); beside = others(root, {e['pid'] for e, _ in found})
                now = next((b for b in (busy(e, home) for e, _ in found) if b), "") or (
                    "runs beside: " + ", ".join(f"{e.purpose} (pid {e.pid})" for e in beside) if beside else "")
                quiet = 0 if now else quiet + 1
                if quiet >= 2:
                    now = next((b for b in (answering(e, home) for e, _ in found) if b), "")
                    if not now: log(root, f"idle, {len(found)} server(s)"); break
                    quiet = -5
                if now != said: said = now; log(root, f"waits: {now}")
                time.sleep(2)
            code = switch(root, st, found, env, uv, update_id, mine)
        if code == 2: log(root, "tries again later"); fd.close(); spawn(root, "later")
        return code
    except (No, *steps.STEP_ERRORS, OSError, ValueError, KeyError) as e:
        log(root, f"NOT DONE: {type(e).__name__}: {e}")
        try: start_again(root, st, env)
        except Exception as x: log(root, f"start again: {type(x).__name__}: {x}"); raise
        return 1


def line_of(root, entry):
    """The command that starts this server again, on the port it has now."""
    line = load(nxt(root) / f"line-{entry['pid']}.json") or None
    if not line: return None
    if not any(a in ("-p", "--port") or a.startswith("--port=") for a in line): line = [*line, "-p", str(entry["port"])]
    return shared.selfcmd.argv(*line, python=str(python_in(root / ".venv")))


def switch(root, st, running, env, uv, update_id, mine):
    n, home, work = nxt(root), st["home"], mover.work_folder(root, update_id); procs = applier._procs(); down = st["downgrade"]
    # The new set gets its number before anything is ended.
    real, here = not is_link(root / ".venv"), root / ".venvs"; to_real = down or not link_works(root)
    top = max([0, *(int(x.name) for x in here.glob("*") if x.name.isdigit())]) if there(here) else 0
    old = f".venvs/{top + 1}" if real else os.path.relpath(os.path.realpath(root / ".venv"), os.path.realpath(root)).replace("\\", "/")
    if real or not to_real: here.mkdir(exist_ok=True)
    if there(n / "venv") and not to_real:
        st["set"] = f".venvs/{top + (2 if real else 1)}"; keep(n, st); patient("the new set", lambda: os.rename(n / "venv", root / st["set"]))
    e = {"old": old, "new": ".localm-update/next/venv" if there(n / "venv") else st["set"], "from_real": real, "to_real": to_real, "set": st["set_id"]}
    disk.write_json(work / "env.json", e); log(root, f"switch: {e}")
    lines = [(line_of(root, a) or st["relaunch"], a, p) for a, p in running]
    if lines: relaunch, watch, starter = lines[0][0], {"host": "127.0.0.1", "port": lines[0][1]["port"], "scheme": lines[0][1].get("scheme") or "http"}, f"{lines[0][2].pid}-{lines[0][2].start}"
    else: relaunch, watch, starter = (st["relaunch"] if st["mode"] == "window" else []), st.get("watch"), "0-0"
    known = [f"{x.pid}-{x.start}" for x in procs.list(disk.short_path(disk.real_folder(root))) if x.pid != os.getpid()]
    handoff = {"mode": "server", "starter": starter, "confirmed": known, "home": home, "old": st["old"], "new": st["new"], "watch": watch, "downgrade": down}
    with job.Lock(root) as lock:
        job.start(lock, update_id, old=st["old"], new=st["new"]); mine.recorded(); cut(root, "record")
        u = applier.Applier(root, update_id, handoff, relaunch); u.cwd = st.get("cwd") or ""; why, cannot_start = None, False
        try:
            for _, a, p in lines: log(root, f"asked to stop: {ask(a, home, 'POST', '/v1/server/shutdown')[0]}")
            end = time.monotonic() + 60
            while any(procs.alive(p) for _, _, p in lines) and time.monotonic() < end: time.sleep(0.2)
            u.server_ended = bool(relaunch)
            if lines: u._wait_for_starter()
            u._end_others()
            job.advance(lock, job.MOVING); steps_data.keep(root, update_id, Path(home))
            if down: env_forward(root, work, lambda x: cut(root, x))
            new, before = applier._statement(work / "new"), applier._statement(root)
            plan = mover.plan_files(root, update_id, new["files"], before["files"] if before else None, protect=applier._protect(root))
            mover.write_plan(root, update_id, plan); mover.forward(root, update_id, plan); cut(root, "files")
            job.advance(lock, job.STEPS)
            if not down: env_forward(root, work, lambda x: cut(root, x))
            carried = steps_update.run(lock, update_id, uv=uv, home=home, env=env, say=u.say); cut(root, "steps")
            job.advance(lock, job.STARTING)
            bad = root.parent / "break"
            if there(bad): bad.unlink(); shutil.rmtree(site_of(root / ".venv") / "fastapi"); log(root, "BROKEN on purpose: the new version cannot start")
            why = steps_probe.probe(python_in(root / ".venv"), root, version=st["new"], home=home, env=u.env, update_id=update_id, older=False)
            cut(root, "starting")
            if why is None and relaunch: why = u._start_new()
            if why: cannot_start = True; raise No(why)
            cut(root, "answered", u._end_new)
            if to_real and there(here):
                try: os.rename(here, work / "venvs")                   # goes with the update's folder, also after a cut
                except OSError as x: log(root, f"the sets before are held: {x}")
            done = job.finish(lock); over = True
        except (No, applier.Abandoned, *steps.STEP_ERRORS, steps.Failed, OSError, ValueError) as x:
            over = False; why = getattr(x, "reason", None) or str(x) or type(x).__name__; log(root, f"it did not work: {why[:600]}")
        if not over:
            state = "failed"
            try:
                if u.let_through: u._end_new()
                back = steps_update.put_back(lock, uv=uv, say=u.say, env=env, network=True); state = "failed" if back.errors else back.state; log(root, f"put back: {state} {back.errors}")
            except (No, *steps.STEP_ERRORS, steps.Failed, OSError, ValueError) as x: log(root, f"put back: failed {type(x).__name__}: {x}")
            st = state(n); st["tries"] = st.get("tries", 0) + 1; st["tried"] = st["press"]
            if there(n / "venv"): st.pop("set", None)
            if cannot_start: st["broken"] = True
            keep(n, st)
            if cannot_start or st["tries"] >= 3: (n / "stopped").write_text(json.dumps({"version": st["new"], "why": why}), encoding="utf-8")
            if state == "old":
                if u.server_ended: u._relaunch()
                for line, _, _ in lines[1:]: u.relaunch = line; u._relaunch()
            u._result("old" if state == "old" else "failed", f"The update to {st['new']} failed: {why}. " + (f"localm {st['old']} runs." if state == "old" else "The next start of localm goes on with it."))
            return 1 if there(n / "stopped") else 2
        for line, _, _ in lines[1:]: u.relaunch = line; u._relaunch()
        try: note = steps_update.record(root, old=st["old"], new=st["new"], kept=carried.kept, home=home, env=u.env, say=u.say)
        except Exception as x: note = repr(x)
        u._result("new", u._installed(), notes=[*carried.notes, *done.notes, *([note] if note else [])])
    if not NT and not down:
        run(root, "make-launcher", shared.selfcmd.argv("make-launcher", "--force", "--quiet", python=str(python_in(root / ".venv"))), cwd=root, env=steps_update.child_env(env, root, home, ""), ok=False)
    left = []
    for p in [n, *site_of(root / ".venv").glob("localm_fetch.pth"), *([here] if to_real else [])]:
        try:
            if p.is_dir(): disk.remove_tree(p)
            else: p.unlink(missing_ok=True)
        except (OSError, *steps.STEP_ERRORS) as x: log(root, f"{p.name}: {x}")
        if there(p): left.append(p.name)
    if not to_real:                                                    # the set before stays, older ones go
        for p in here.iterdir():
            if p.name.isdigit() and p.name not in (Path(old).name, Path(e["new"]).name): disk.remove_tree(p)
    log(root, f"SWITCHED to {st['new']}; stays behind: {left}"); return 0


# ------------------------------------------------- what the installed version calls

def end_builder(n):
    """End the program that builds the set of another version, with what it started."""
    try: pid = int((n / "builder").read_text())
    except (OSError, ValueError): return
    fd = disk.open_lock(n.parent / "next.lock")
    try: disk.lock_file(fd, disk.Wait(0)); return                      # nobody builds
    except (OSError, disk.Held): pass
    finally: os.close(fd)
    if NT: subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, creationflags=0x08000000)
    else:
        import signal
        try: os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError: pass
    time.sleep(1)


def main(argv):
    if argv[0] == "fetch": return fetch(argv[1], argv[2] if len(argv) > 2 else False)
    root = Path(argv[1])
    if argv[0] in ("restore", "setup-done"):
        if argv[0] == "restore":
            try: record = job.current(root); log(root, f"put back at the next start, phase {record.phase if record else 'none'}")
            except (*steps.STEP_ERRORS, ValueError) as x: log(root, f"put back at the next start: {x}")
        return (restoring.run if argv[0] == "restore" else restoring.end_setup)(argv[1])
    work = mover.work_folder(root, argv[2])
    if argv[0] == "check":
        disk.write_json(work / applier.CHECK, {"refused": None, "edited": [], "notes": []}); return 0
    handoff = applier.read_handoff(sys.stdin); mode = load(root.parent / "mode.json").get("mode", "window"); n = nxt(root)
    with job.Lock(root) as lock:
        job.start(lock, argv[2], old=handoff["old"], new=handoff["new"])
        print("ready", flush=True); sys.stdout.close(); sys.stdout = None
        u = applier.Applier(root, argv[2], handoff, argv[3:]); command = handoff["mode"] == applier.COMMAND
        if command: u.primary = u._wait_for_primary()
        else: u._wait_for_starter()
        try:
            st = state(n)
            if st.get("new") != handoff["new"] or st.get("broken"):
                end_builder(n)
                for p in ([root / st["set"]] if st.get("set") else []) + ([n] if there(n) else []): disk.remove_tree(p)
                n.mkdir(); shutil.copytree(work / "new", n / "new"); shutil.copytree(HERE.parent, n / "applier"); st = {}
            said = dict(press=uuid.uuid4().hex, old=handoff["old"], new=handoff["new"], downgrade=bool(handoff.get("downgrade")), home=str(u.home), relaunch=list(argv[3:]), watch=handoff["watch"], mode=mode, cwd=u.cwd)
            (n / "go.py").write_text(f"ROOT = {str(root)!r}\n" + GO, encoding="utf-8"); (n / "stopped").unlink(missing_ok=True); save(n / "press.json", said)
            p = str(n / "go.py"); line = f"try:\n p = {p!r}\n exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), {{}})\nexcept BaseException:\n pass"
            (site_of(root / ".venv") / "localm_fetch.pth").write_text(f"import sys; exec({line!r})\n", encoding="utf-8")
            waits = (root / ".localm-update" / f"waiting-{handoff['starter']}").exists()
            if mode == "window" and not command: u._end_restarted(); u._end_others()
            u._result("old", f"localm {handoff['new']} is being fetched. It takes over by itself.")
        except BaseException as x:
            log(root, f"the press failed: {type(x).__name__}: {x}"); (n / "stopped").write_text("{}") if n.is_dir() else None
            u._result("old", f"The update to {handoff['new']} was not started: {x}"); job.restore(lock); waits = (root / ".localm-update" / f"waiting-{handoff['starter']}").exists()
            if not command and not (waits and not NT): u._relaunch()
            raise
        env = dict(u.env)
        job.restore(lock)
    log(root, f"taken over ({handoff['mode']}, {mode}); the old server waits at the gate: {waits}")
    spawn(root, env=env)
    if mode != "window" and not command and not (waits and not NT): u._relaunch()
    return 1
