#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run scenario S1 end to end: the localm coder fixes a broken tic-tac-toe project until it runs.

    python scripts/scenarios/s1_run.py --source <project folder> --model-file <model.gguf>
        --work <new empty folder> [--profile game|repair] [--repeat 1] [--mode privacy|full]
        [--limit 5400] [--runs 50] [--file tic_tac_toe.py] [--goal-max-iters 5]
    python scripts/scenarios/s1_run.py --profile replay ...   (see replay.py)

Setup, inside --work: a throwaway LOCALM_HOME in `home/` with debug and diagnostics on and the
update and bug-report URLs empty; the coder plugin installed; --model-file registered in place
(`localm add`, no copy). Then --repeat independent attempts, each in `run-<k>/`: build the
fixture (`s1_fixture.py --profile`) in `app/`; run `localm coder --ci --yes --pin-model
--output-format jsonl` with the fixture's task and `--until` set to the headless game run
(profile game) or to `s1_check.py --profile repair` (profile repair); stop the server it
started (`localm stop --all`); judge the result with `s1_check.py`. Each attempt writes
`events.jsonl`, `console.txt` and `report.json`; --work gets `steps.log` and `summary.json`;
logs stay in `home/logs/` for reading. The coder runs with the interpreter that runs this
script (`python -m localm`).

The caller provides the GPU arrangement (a lease, nothing else loaded). --mode defaults to
`privacy`, the mode a fresh install runs in; the session record (`.localcoder/sessions/`) is
written only in `full`.

An attempt whose inference worker died (a line of WORKER_DEATH appended to `home/logs/` during
its coder run: a worker that died mid-reply, while loading the model or while serving another
request) is ERRORED: an infrastructure fault, not a coder result. Its result names the log
lines; it does not count toward --repeat, and a new attempt replaces it, at most --max-errored
times.

Before the attempts, the interpreter must import localm and psutil (summary.json records the
localm source it imports, so a run against another checkout's code through PYTHONPATH shows
it), run ruff (the judge's names check needs it) and load the model once (`localm run
--no-server`); else the run stops as a setup error.
A judge that fails (s1_check.py exit 2), like a fixture that does not build, ends the run as an
error (S1 ERROR, exit 2): the attempt is not counted as judged.

Exit 0 when --repeat attempts were judged and all passed, 1 when any judged attempt failed, 2
on a usage or setup error (a fixture that did not build counts as a setup error) or when the
errored attempts left fewer than --repeat judged ones.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _headless import kill_tree, refusal_source  # noqa: E402
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MODEL_NAME = "s1-model"
# The run's requirements in the interpreter that runs it: the localm it imports (printed) and psutil.
PREFLIGHT = "import localm, psutil; print(localm.__file__)"
WORKER_DEATH = ("WorkerDiedError", "Native inference fault", "model-loading process crashed",
                "The model process crashed (exit code")
DEVICE_ERROR = ("ROCm error", "CUDA error", "HIP error", "Fatal Python error")


def _log_marks(home: Path) -> dict[Path, int]:
    """The size of every log file in *home*/logs now."""
    return {f: f.stat().st_size for f in (home / "logs").glob("*.log")} if (home / "logs").is_dir() else {}


def _worker_deaths(home: Path, marks: dict[Path, int]) -> list[str]:
    """The worker-death and device-error lines written to *home*/logs after *marks* (empty when
    the inference worker did not die)."""
    found: list[str] = []
    for f, size in _log_marks(home).items():
        with open(f, "rb") as fh:
            fh.seek(marks.get(f, 0) if marks.get(f, 0) <= size else 0)
            text = fh.read().decode("utf-8", errors="replace")
        found += [ln.strip()[:300] for ln in text.splitlines() if any(m in ln for m in WORKER_DEATH + DEVICE_ERROR)]
    return found if any(m in ln for ln in found for m in WORKER_DEATH) else []


def _env(work: Path) -> dict:
    """The environment of every step. Its PYTHONPATH starts with work/headless, whose
    sitecustomize.py refuses tkinter windows in every Python process the run starts, the
    model's own commands included (a window ends that process with exit code 3)."""
    refuse = work / "headless"
    refuse.mkdir(parents=True, exist_ok=True)
    (refuse / "sitecustomize.py").write_text(refusal_source(), encoding="utf-8")
    env = dict(os.environ)
    env.update({
        "LOCALM_HOME": str(work / "home"), "TMP": str(work / "tmp"), "TEMP": str(work / "tmp"),
        "TMPDIR": str(work / "tmp"), "HF_HOME": str(work / "hf"), "LOCALM_DEBUG": "1",
        "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(p for p in (str(refuse), os.environ.get("PYTHONPATH", "")) if p),
    })
    return env


_kill_tree = kill_tree
# Seconds a timed-out step's output is still read after its tree was killed.
_DRAIN_S = 60


def _step(log, name: str, cmd: list[str], env: dict, cwd: Path, timeout: float,
          stdout=None, on_timeout=None) -> subprocess.CompletedProcess:
    """Run one step with a time limit and log it.

    On a timeout, ``on_timeout()`` (if given) runs first, then the step's whole process tree is
    killed, its output is read for at most ``_DRAIN_S`` seconds more, and the result has return code 124.
    """
    start = time.monotonic()
    log.write(f"== {name}: {subprocess.list2cmdline(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, env=env, cwd=str(cwd), creationflags=NO_WINDOW,
                            stdin=subprocess.DEVNULL, stdout=stdout or subprocess.PIPE,
                            stderr=subprocess.STDOUT if stdout is None else subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    try:
        out_text, err_text = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if on_timeout is not None:
            on_timeout()
        _kill_tree(proc.pid)
        try:
            out_text, err_text = proc.communicate(timeout=_DRAIN_S)
        except subprocess.TimeoutExpired:
            out_text, err_text = "", ""
            log.write(f"   {name}: its output stayed open {_DRAIN_S} s after the kill (a process outside its tree holds it)\n")
        log.write(f"   {name}: TIMEOUT after {timeout:.0f} s; its process tree was killed\n")
        log.flush()
        return subprocess.CompletedProcess(cmd, 124, out_text or "", err_text or "")
    r = subprocess.CompletedProcess(cmd, proc.returncode, out_text, err_text)
    out = r.stdout if stdout is None else ""
    log.write(f"   exit {r.returncode} in {time.monotonic() - start:.0f} s\n{(out or '')[-4000:]}\n")
    if r.stderr and stdout is not None:
        log.write(r.stderr[-4000:] + "\n")
    log.flush()
    return r


def _one_run(log, k: int, work: Path, args, env: dict, localm: list[str], py: str) -> dict:
    """One attempt in work/run-<k>: fixture, coder run, server stop, check. Returns its result."""
    run_dir = work / f"run-{k}"
    run_dir.mkdir()
    app, record_path = run_dir / "app", run_dir / "app.fixture.json"
    fixture = [py, str(HERE / "s1_fixture.py"), "--profile", args.profile, "--source", str(args.source),
               "--dest", str(app), "--record", str(record_path)]
    fixture += ["--file", args.file] if args.profile == "game" else []
    if _step(log, f"run {k} fixture", fixture, env, run_dir, 120).returncode != 0:
        return {"run": k, "pass": False, "error": "the fixture did not build or did not fail before the run"}
    task = json.loads(record_path.read_text(encoding="utf-8"))["task"]
    if args.profile == "game":
        until = subprocess.list2cmdline([py, str(HERE / "_headless.py"), args.file, "--cpu-vs-cpu"])
    else:
        until = subprocess.list2cmdline([py, str(HERE / "s1_check.py"), "--app", str(app), "--profile", "repair",
                                         "--fixture", str(record_path)])
    coder = localm + ["coder", "-c", str(app), "-m", MODEL_NAME, "--pin-model", "--ci", "--yes",
                      "--mode", args.mode, "--output-format", "jsonl", "--until", until,
                      "--goal-max-iters", str(args.goal_max_iters), task]
    def stop_servers():
        _step(log, f"run {k} stop before the kill", localm + ["stop", "--all"], env, run_dir, 120)

    marks = _log_marks(work / "home")
    try:
        with open(run_dir / "events.jsonl", "w", encoding="utf-8") as events:
            run = _step(log, f"run {k} coder", coder, env, run_dir, args.limit, stdout=events,
                        on_timeout=stop_servers)
        (run_dir / "console.txt").write_text(run.stderr or "", encoding="utf-8")
    finally:
        _step(log, f"run {k} stop", localm + ["stop", "--all"], env, run_dir, 120)
    check_cmd = [py, str(HERE / "s1_check.py"), "--app", str(app), "--profile", args.profile,
                 "--runs", str(args.runs), "--events", str(run_dir / "events.jsonl"),
                 "--fixture", str(record_path), "--json", str(run_dir / "report.json")]
    check_cmd += ["--file", args.file] if args.profile == "game" else []
    deaths = _worker_deaths(work / "home", marks)
    if deaths:
        log.write(f"   run {k} ERRORED: the inference worker died\n" + "\n".join(deaths[:12]) + "\n")
        print(f"run {k}: ERRORED (the inference worker died: {deaths[-1][:160]})")
        return {"run": k, "pass": False, "errored": "the inference worker died", "log_lines": deaths[:12],
                "coder_exit": run.returncode}
    check = _step(log, f"run {k} check", check_cmd, env, run_dir, 3600)
    if check.returncode not in (0, 1):
        return {"run": k, "pass": False, "error": f"the judge failed (exit {check.returncode}; see steps.log)",
                "coder_exit": run.returncode}
    report_path = run_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    report.update({"coder_exit": run.returncode, "mode": args.mode, "model_file": args.model_file.name})
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"run {k}: " + " | ".join(ln for ln in (check.stdout or "").strip().splitlines() if ln.startswith(("PASS", "FAIL", "S1"))))
    return {"run": k, "pass": check.returncode == 0 and run.returncode == 0, "coder_exit": run.returncode,
            "check_exit": check.returncode, "report": str(report_path)}


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    if pre.parse_known_args(argv)[0].profile == "replay":
        import replay
        return replay.main(argv)
    ap = argparse.ArgumentParser(description="Run scenario S1 end to end.")
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--model-file", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--profile", choices=("game", "repair"), default="game")
    ap.add_argument("--mode", choices=("privacy", "full"), default="privacy")
    ap.add_argument("--limit", type=float, default=5400.0, help="seconds for each coder run")
    ap.add_argument("--repeat", type=int, default=1, help="independent attempts; S1 passes only when all pass")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--file", default="tic_tac_toe.py")
    ap.add_argument("--goal-max-iters", type=int, default=5)
    ap.add_argument("--max-errored", type=int, default=3,
                    help="errored attempts (inference worker died) replaced by new ones before giving up")
    args = ap.parse_args(argv)
    work = args.work.resolve()
    if work.exists() and any(work.iterdir()):
        print(f"usage: {work} is not empty", file=sys.stderr)
        return 2
    if not args.model_file.is_file():
        print(f"usage: {args.model_file} is not a file", file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("usage: --repeat must be at least 1", file=sys.stderr)
        return 2
    if args.max_errored < 0:
        print("usage: --max-errored must be at least 0", file=sys.stderr)
        return 2
    args.source = args.source.resolve()
    for sub in ("home", "tmp", "hf"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    (work / "home" / "config.json").write_text(json.dumps({
        "mode": args.mode, "keep_diagnostics": True, "update_url": "", "bugreport_upload_url": "",
    }, indent=2) + "\n", encoding="utf-8")
    env = _env(work)
    py = sys.executable
    localm = [py, "-m", "localm"]
    results = []
    with open(work / "steps.log", "w", encoding="utf-8") as log:
        for name, cmd in (("plugin install", localm + ["plugin", "install", "coder"]),
                          ("add model", localm + ["add", str(args.model_file.resolve()), "--name", MODEL_NAME])):
            if _step(log, name, cmd, env, work, 900).returncode != 0:
                print(f"S1 setup failed at: {name} (see steps.log)", file=sys.stderr)
                return 2
        source = _step(log, "localm source", [py, "-c", PREFLIGHT], env, work, 120)
        ruff = _step(log, "ruff", [py, "-m", "ruff", "--version"], env, work, 120)
        load = _step(log, "model load", localm + ["run", MODEL_NAME, "--no-server", "-p", "Reply with OK.",
                                                  "-m", "4"], env, work, 900)
        if source.returncode != 0 or ruff.returncode != 0 or load.returncode != 0:
            print("S1 setup failed: the interpreter lacks a run requirement or the model did not load "
                  "(see steps.log)", file=sys.stderr)
            return 2
        sources = (source.stdout or "").strip().splitlines()
        k = 0
        while sum("errored" not in r for r in results) < args.repeat:
            if sum("errored" in r for r in results) > args.max_errored:
                break
            k += 1
            results.append(_one_run(log, k, work, args, env, localm, py))
            if "error" in results[-1]:
                break
    judged = [r for r in results if "errored" not in r and "error" not in r]
    errored = sum("errored" in r for r in results)
    failed = [r["error"] for r in results if "error" in r]
    passed = sum(r["pass"] for r in judged)
    summary = {"scenario": "S1", "profile": args.profile, "mode": args.mode, "model_file": args.model_file.name,
               "localm_source": sources[-1] if sources else "", "passed": passed, "of": len(judged),
               "errored": errored, "error": failed[0] if failed else None,
               "pass": len(judged) == args.repeat and passed == args.repeat, "runs": results}
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    verdict = ("ERROR (" + failed[0] + ")" if failed else "PASS" if summary["pass"]
               else "FAIL" if passed < len(judged) else "INCOMPLETE")
    print(f"S1 {verdict}: {passed} of {len(judged)} judged runs passed, {errored} errored "
          f"(infrastructure); summary {work / 'summary.json'}; logs {work / 'home' / 'logs'}")
    if failed:
        return 2
    if passed < len(judged):
        return 1
    return 0 if summary["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
