# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporary, for a trial at GitHub: a new version takes the update over, builds its whole
Python environment beside the running old version, waits until that is idle, and switches."""
import base64, csv, hashlib, json, os, platform, shutil, ssl, subprocess, sys, time, urllib.error, urllib.request, uuid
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
    if os.environ.get("LOCALM_UPDATE_ID") or not starts_localm() or not os.path.exists(os.path.join(here, "state.json")) or os.path.exists(os.path.join(here, "stopped")): return
    line = server_line()
    if line and line[0] in ("gui", "serve"):
        with open(os.path.join(here, "line.json.new"), "w", encoding="utf-8") as f: json.dump(line, f)
        os.replace(os.path.join(here, "line.json.new"), os.path.join(here, "line.json"))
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

def set_link(link, target):
    link, target = Path(link), Path(target)
    if NT:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else: os.symlink(os.path.relpath(target, link.parent), link)
def no_link(link): (os.rmdir if NT else os.unlink)(link)


def env_forward(root, work, stop=lambda n: None):
    """Make the new environment the current one, as ``<work>/env.json`` says."""
    root, e = Path(root), load(work / "env.json"); venv, old, new = root / ".venv", root / e["old"], root / e["new"]
    if e["kind"] == "real":        # the older version gets a real folder
        if is_link(venv): patient("the link", lambda: no_link(venv)); stop("link away")
        if not there(venv): patient("the older version's packages", lambda: os.rename(new, venv)); stop("renamed")
        return
    if e["kind"] == "first" and there(venv) and not is_link(venv):
        patient("the packages in use", lambda: os.rename(venv, old)); stop("env away")
    if is_link(venv): no_link(venv)
    patient("the link", lambda: set_link(venv, new)); stop("env linked")


def env_back(root, work):
    """Undo :func:`env_forward`, wherever it stopped."""
    root, e = Path(root), load(work / "env.json")
    if not e: return
    venv, old, new = root / ".venv", root / e["old"], root / e["new"]
    if e["kind"] == "real":
        if there(venv) and not is_link(venv): patient("the packages", lambda: os.rename(venv, new))
        if not there(venv): patient("the link", lambda: set_link(venv, old))
        return
    if e["kind"] == "first":
        if there(old):
            if is_link(venv): no_link(venv)
            if not there(venv): patient("the packages before", lambda: os.rename(old, venv))
        return
    if is_link(venv): no_link(venv)
    patient("the link", lambda: set_link(venv, old))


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
    mine = sorted(set(here) - set(have) - lock - {"localm", "localm_llama_runtime", "localm-llama-runtime"})
    for name in mine:
        for row in csv.reader((here[name] / "RECORD").read_text(encoding="utf-8").splitlines()):
            if not row or row[0].endswith(".pyc"): continue
            a, b = Path(os.path.normpath(old_site / row[0])), Path(os.path.normpath(new_site / row[0]))
            if a.is_file() and not b.exists(): b.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(a, b); shutil.copymode(a, b)
    return mine


def build(root, st, env, uv, update_id):
    n = nxt(root); tree, F = n / "new", n / "venv"
    if there(F): disk.remove_tree(F)
    inside = (root / ".python") in Path(base()).resolve().parents
    which = ["--python-preference", "only-managed", "--python", platform.python_version()] if inside else ["--python", base()]
    benv = {k: v for k, v in env.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT")}; benv.update(UV_PROJECT_ENVIRONMENT=str(F), LOCALM_UPDATE_ID=update_id)
    run(root, "uv venv", [uv, "venv", "--no-config", "--offline", "--no-python-downloads", *which, "--relocatable", F], cwd=n, env=benv)
    (F / ".localm-venv").write_text("")
    log(root, "home in pyvenv.cfg: " + next(x for x in (F / "pyvenv.cfg").read_text().splitlines() if x.startswith("home")))
    extras = steps_packages.used_extras(root, tree, uv, env=env); log(root, f"extras: {extras}")
    run(root, "uv sync", [*steps_packages.sync_argv(uv, extras), "--no-python-downloads"], cwd=tree, env=benv)
    if "torch" in names(site_of(root / ".venv")): log(root, "PyTorch is there: not part of this run")
    log(root, f"points at the installation: {point_at(root, site_of(F), tree)}")
    log(root, f"the person's own packages: {own_packages(root, F)}")
    if NT: run(root, "make-launcher", shared.selfcmd.argv("make-launcher", "--force", "--quiet", python=str(python_in(F))), cwd=tree, env=steps_update.child_env(env, tree, os.environ.get("LOCALM_HOME", ""), update_id))
    skipped = 0; count = 0
    for d, _, fs in os.walk(F):
        for f in fs:
            count += 1
            try: disk._flush(Path(d) / f)
            except OSError: skipped += 1
    log(root, f"on disk: {count} files, {skipped} not opened"); st.update(complete=True); save(n / "state.json", st); log(root, "the new environment is complete")


def parts(root, st, env, uv, update_id):
    """The runtime, fetched by the new version's own command beside the installed one."""
    n = nxt(root); work = mover.work_folder(root, update_id)
    shutil.copytree(n / "new", work / "new"); shutil.copytree(n / "applier", work / "applier")
    F = root / st["set"] if st.get("set") and there(root / st["set"]) else n / "venv"
    run(root, "_update-prepare", shared.selfcmd.argv("_update-prepare", "--root", str(root), "--id", update_id, "--uv", uv, python=str(python_in(F))), cwd=work / "new",
        env=steps_update.child_env(env, work / "new", os.environ["LOCALM_HOME"], update_id), ok=False)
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


def busy(entry, home):
    """What the server is doing, "" when nothing. Asking frees the model of an idle one."""
    s, a = ask(entry, home, "GET", "/api/activity")
    if s != 200: return f"cannot tell (activity {s} {a})"
    going = [o["kind"] for o in a["operations"] if o.get("status") == "running"]
    if going: return f"works on {going}"
    s, a = ask(entry, home, "GET", "/api/coder/sessions")
    if s == 200 and any(x.get("busy") for x in a.get("sessions") or ()): return "a coder task runs"
    s, a = ask(entry, home, "POST", "/v1/models/unload")
    if s != 200: return f"cannot tell (unload {s} {a})"
    return f"answers with {a['skipped_in_use']}" if a.get("skipped_in_use") else ""


# ------------------------------------------------- the fetching

def fetch(root, again=False):
    root = Path(root); n = nxt(root); fd = open(root / ".localm-update/next.lock", "a+b")
    try:
        if NT:
            import msvcrt; fd.seek(0); msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl; fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: return 0
    st = load(n / "state.json")
    if again and st["mode"] == "window": st["mode"] = "meanwhile"; save(n / "state.json", st)
    os.environ["LOCALM_HOME"] = st["home"]; home = st["home"]; said = ""
    log(root, f"fetching begins: {st['old']} -> {st['new']}, {'complete' if st.get('complete') else 'not complete'}")
    while there(job.record_path(root)): time.sleep(0.3)      # a start puts something back
    env, uv, update_id = restoring.environment(root), restoring.find_uv(root), uuid.uuid4().hex
    try:
        with steps.Work(root, update_id) as mine:
            if not st.get("complete"): cut(root, "building"); build(root, st, env, uv, update_id)
            parts(root, st, env, uv, update_id)
            quiet = 0
            while True:
                st = load(n / "state.json") or st; procs = applier._procs()
                if there(n / "stopped"): log(root, "stopped by the person"); return 0
                found = servers(root, home)
                if found:
                    now = busy(found[0][0], home)
                    if now != said: said = now; log(root, f"LocaLM {now or 'is idle'}")
                    quiet = 0 if now else quiet + 1
                    if quiet >= 2: break
                else:
                    others = [e for e in procs.list(disk.short_path(disk.real_folder(root))) if e.recorded and e.pid != os.getpid()]
                    now = "runs: " + ", ".join(e.purpose for e in others) if others else ""
                    if now != said: said = now; log(root, f"no server; {now or 'nothing runs'}")
                    quiet = 0 if others else quiet + 1
                    if quiet >= 2: break
                time.sleep(2)
            return switch(root, st, found[0] if found else None, env, uv, update_id, mine)
    except (No, *steps.STEP_ERRORS, OSError, ValueError, KeyError) as e:
        log(root, f"NOT DONE: {type(e).__name__}: {e}"); return 1


def switch(root, st, server, env, uv, update_id, mine):
    n, home, work = nxt(root), st["home"], mover.work_folder(root, update_id); procs = applier._procs(); down = st["downgrade"]
    if server:
        line = load(n / "line.json") or None; relaunch = shared.selfcmd.argv(*line, python=str(python_in(root / ".venv"))) if line else st["relaunch"]
        watch = {"host": "127.0.0.1", "port": server[0]["port"], "scheme": server[0].get("scheme") or "http"}; starter = f"{server[1].pid}-{server[1].start}"
        log(root, f"asked to stop: {ask(server[0], home, 'POST', '/v1/server/shutdown')[0]}")
        end = time.monotonic() + 60
        while procs.alive(server[1]) and time.monotonic() < end: time.sleep(0.2)
    else: relaunch, watch, starter = (st["relaunch"] if st["mode"] == "window" else []), st.get("watch"), "0-0"
    # The new set gets its number before anything is ended for good.
    (root / ".venvs").mkdir(exist_ok=True) if not down else None
    numbers = [int(p.name) for p in (root / ".venvs").glob("*") if p.name.isdigit()] if there(root / ".venvs") else []
    linked = is_link(root / ".venv"); current = os.path.relpath(os.path.realpath(root / ".venv"), os.path.realpath(root)).replace("\\", "/") if linked else ""
    if down: e = {"kind": "real", "old": current, "new": ".localm-update/next/venv"}
    else:
        top = max([0, *numbers]); new = st.get("set") if st.get("set") and there(root / st["set"]) else f".venvs/{top + (1 if linked else 2)}"
        e = {"kind": "link", "old": current, "new": new} if linked else {"kind": "first", "old": ".venvs/1", "new": new}
        if not there(root / new): st["set"] = new; save(n / "state.json", st); patient("the new set", lambda: os.rename(n / "venv", root / new))
    disk.write_json(work / "env.json", e); log(root, f"switch: {e}; starts again: {relaunch[-4:]}")
    known = [f"{x.pid}-{x.start}" for x in procs.list(disk.short_path(disk.real_folder(root))) if x.pid != os.getpid()]
    handoff = {"mode": "server", "starter": starter, "confirmed": known, "home": home, "old": st["old"], "new": st["new"], "watch": watch, "downgrade": down}
    with job.Lock(root) as lock:
        job.start(lock, update_id, old=st["old"], new=st["new"]); mine.recorded(); cut(root, "record")
        u = applier.Applier(root, update_id, handoff, relaunch); u.cwd = st.get("cwd") or ""; why = None
        try:
            if server: u._wait_for_starter()
            u._end_others(); u.server_ended = bool(relaunch)
            job.advance(lock, job.MOVING); steps_data.keep(root, update_id, Path(home))
            if down: env_forward(root, work, lambda x: cut(root, x))
            new, old = applier._statement(work / "new"), applier._statement(root)
            plan = mover.plan_files(root, update_id, new["files"], old["files"] if old else None, protect=applier._protect(root))
            mover.write_plan(root, update_id, plan); mover.forward(root, update_id, plan); cut(root, "files")
            job.advance(lock, job.STEPS)
            if not down: env_forward(root, work, lambda x: cut(root, x))
            carried = steps_update.run(lock, update_id, uv=uv, home=home, env=env, say=u.say); cut(root, "steps")
            job.advance(lock, job.STARTING)
            bad = root.parent / "break"
            if there(bad): bad.unlink(); shutil.move(str(site_of(root / ".venv") / "fastapi"), str(root.parent / "taken")); log(root, "BROKEN on purpose: the new version cannot start")
            why = steps_probe.probe(python_in(root / ".venv"), root, version=st["new"], home=home, env=u.env, update_id=update_id, older=False)
            cut(root, "starting")
            if why is None and relaunch: why = u._start_new()
            if why: raise No(why)
            cut(root, "answered", u._end_new)
            done = job.finish(lock)
        except (No, applier.Abandoned, *steps.STEP_ERRORS, steps.Failed, OSError, ValueError) as x:
            why = getattr(x, "reason", None) or str(x) or type(x).__name__; log(root, f"it did not work: {why[:600]}")
            if u.let_through: u._end_new()
            env_back(root, work)
            back = steps_update.put_back(lock, uv=uv, say=u.say, env=env, network=True)
            (n / "stopped").write_text(json.dumps({"version": st["new"], "why": why}), encoding="utf-8")
            if u.server_ended: u._relaunch()
            u._result("old", f"The update to {st['new']} failed and was undone: {why}. localm {st['old']} runs."); log(root, f"put back: {back.state} {back.errors}"); return 1
        try: note = steps_update.record(root, old=st["old"], new=st["new"], kept=carried.kept, home=home, env=u.env, say=u.say)
        except Exception as x: note = repr(x)
        u._result("new", u._installed(), notes=[*carried.notes, *done.notes, *([note] if note else [])])
    if not NT and not down:
        run(root, "make-launcher", shared.selfcmd.argv("make-launcher", "--force", "--quiet", python=str(python_in(root / ".venv"))), cwd=root, env=steps_update.child_env(env, root, home, ""), ok=False)
    left = [] if not down else [x for x in (root / ".venvs",) if there(x) and not disk.remove_tree(x)]
    for name in ("state.json", "go.py", "line.json", "new", "venv", "applier"):
        p = n / name; disk.remove_tree(p) if p.is_dir() else p.unlink(missing_ok=True)
    for p in site_of(root / ".venv").glob("localm_fetch.pth"): p.unlink()
    log(root, f"SWITCHED to {st['new']}; stays behind: {left}"); return 0


# ------------------------------------------------- what the installed version calls

def main(argv):
    if argv[0] == "fetch": return fetch(argv[1], len(argv) > 2)
    root = Path(argv[1])
    if argv[0] in ("restore", "setup-done"):
        try: record = job.read(root)
        except Exception: record = None
        if argv[0] == "restore" and record is not None:
            log(root, f"put back at the next start, phase {record.phase}")
            try:
                with job.Lock(root):
                    if record.phase != job.DONE: env_back(root, mover.work_folder(root, record.id))
            except job.Busy: pass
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
        st = load(n / "state.json")
        if st.get("new") != handoff["new"]:
            if there(n): disk.remove_tree(n)
            n.mkdir(); shutil.copytree(work / "new", n / "new"); shutil.copytree(HERE.parent, n / "applier"); st = {}
        st.update(old=handoff["old"], new=handoff["new"], downgrade=bool(handoff.get("downgrade")), home=str(u.home), relaunch=list(argv[3:]), watch=handoff["watch"], mode=mode, cwd=u.cwd)
        (n / "go.py").write_text(f"ROOT = {str(root)!r}\n" + GO, encoding="utf-8"); (n / "stopped").unlink(missing_ok=True); save(n / "state.json", st)
        p = str(n / "go.py"); line = f"try:\n p = {p!r}\n exec(compile(open(p, encoding='utf-8').read(), p, 'exec'), {{}})\nexcept BaseException:\n pass"
        (site_of(root / ".venv") / "localm_fetch.pth").write_text(f"import sys; exec({line!r})\n", encoding="utf-8")
        waits = (root / ".localm-update" / f"waiting-{handoff['starter']}").exists()
        if mode == "window" and not command: u._end_restarted(); u._end_others()
        u._result("old", f"localm {handoff['new']} is being fetched. It takes over by itself.")
        env = dict(u.env)
        job.restore(lock)
    log(root, f"taken over ({handoff['mode']}, {mode}); the old server waits at the gate: {waits}")
    subprocess.Popen([base(), "-I", "-S", str(n / "applier" / "update_mechanism"), "fetch", str(root)], cwd=str(root.parent), env=env,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **FLAGS)
    if mode != "window" and not command and not (waits and not NT): u._relaunch()
    return 1
