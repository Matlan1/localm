#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run scenario S1 end to end: the localm coder fixes a broken tic-tac-toe file until it runs.

    python scripts/scenarios/s1_run.py --source <project folder> --model-file <model.gguf>
        --work <new empty folder> [--mode privacy|full] [--limit 5400] [--runs 50]
        [--file tic_tac_toe.py] [--goal-max-iters 5]

Steps, all inside --work: build the fixture (`s1_fixture.py`) in `app/`; create a throwaway
LOCALM_HOME in `home/` with debug and diagnostics on and the update and bug-report URLs empty;
install the coder plugin; register --model-file in place (`localm add`, no copy); run
`localm coder --ci --yes --pin-model --output-format jsonl` with the fixture's task and
`--until` set to the headless game run; stop the server it started (`localm stop`); judge the
result with `s1_check.py`. The coder runs with the interpreter that runs this script
(`python -m localm`). Writes `events.jsonl`, `console.txt`, `steps.log` and `report.json` to
--work; logs stay in `home/logs/` for reading.

The caller provides the GPU arrangement (a lease, nothing else loaded). --mode defaults to
`privacy`, the mode a fresh install runs in; the session record (`.localcoder/sessions/`) is
written only in `full`.

Exit 0 when S1 passes, 1 when it fails, 2 on a usage or setup error.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MODEL_NAME = "s1-model"


def _env(work: Path) -> dict:
    env = dict(os.environ)
    env.update({
        "LOCALM_HOME": str(work / "home"), "TMP": str(work / "tmp"), "TEMP": str(work / "tmp"),
        "TMPDIR": str(work / "tmp"), "HF_HOME": str(work / "hf"), "LOCALM_DEBUG": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    return env


def _step(log, name: str, cmd: list[str], env: dict, cwd: Path, timeout: float,
          stdout=None) -> subprocess.CompletedProcess:
    start = time.monotonic()
    log.write(f"== {name}: {subprocess.list2cmdline(cmd)}\n")
    log.flush()
    try:
        r = subprocess.run(cmd, env=env, cwd=str(cwd), timeout=timeout, creationflags=NO_WINDOW,
                           stdin=subprocess.DEVNULL, stdout=stdout or subprocess.PIPE,
                           stderr=subprocess.STDOUT if stdout is None else subprocess.PIPE,
                           text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        log.write(f"   {name}: TIMEOUT after {timeout:.0f} s\n")
        return subprocess.CompletedProcess(cmd, 124, "", "")
    out = r.stdout if stdout is None else ""
    log.write(f"   exit {r.returncode} in {time.monotonic() - start:.0f} s\n{(out or '')[-4000:]}\n")
    if r.stderr and stdout is not None:
        log.write(r.stderr[-4000:] + "\n")
    log.flush()
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run scenario S1 end to end.")
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--model-file", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--mode", choices=("privacy", "full"), default="privacy")
    ap.add_argument("--limit", type=float, default=5400.0, help="seconds for the coder run")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--file", default="tic_tac_toe.py")
    ap.add_argument("--goal-max-iters", type=int, default=5)
    args = ap.parse_args(argv)
    work = args.work.resolve()
    if work.exists() and any(work.iterdir()):
        print(f"usage: {work} is not empty", file=sys.stderr)
        return 2
    if not args.model_file.is_file():
        print(f"usage: {args.model_file} is not a file", file=sys.stderr)
        return 2
    for sub in ("home", "tmp", "hf"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    (work / "home" / "config.json").write_text(json.dumps({
        "mode": args.mode, "keep_diagnostics": True, "update_url": "", "bugreport_upload_url": "",
    }, indent=2) + "\n", encoding="utf-8")
    env = _env(work)
    py = sys.executable
    localm = [py, "-m", "localm"]
    app = work / "app"
    record_path = work / "app.fixture.json"
    with open(work / "steps.log", "w", encoding="utf-8") as log:
        r = _step(log, "fixture", [py, str(HERE / "s1_fixture.py"), "--source", str(args.source),
                                   "--dest", str(app), "--file", args.file, "--record", str(record_path)],
                  env, work, 120)
        if r.returncode != 0:
            print("S1 setup failed: the fixture did not build or did not fail before the run", file=sys.stderr)
            return 2
        task = json.loads(record_path.read_text(encoding="utf-8"))["task"]
        for name, cmd in (("plugin install", localm + ["plugin", "install", "coder"]),
                          ("add model", localm + ["add", str(args.model_file.resolve()), "--name", MODEL_NAME])):
            if _step(log, name, cmd, env, work, 900).returncode != 0:
                print(f"S1 setup failed at: {name} (see steps.log)", file=sys.stderr)
                return 2
        until = subprocess.list2cmdline([py, str(HERE / "_headless.py"), args.file, "--cpu-vs-cpu"])
        coder = localm + ["coder", "-c", str(app), "-m", MODEL_NAME, "--pin-model", "--ci", "--yes",
                          "--mode", args.mode, "--output-format", "jsonl", "--until", until,
                          "--goal-max-iters", str(args.goal_max_iters), task]
        with open(work / "events.jsonl", "w", encoding="utf-8") as events:
            run = _step(log, "coder", coder, env, work, args.limit, stdout=events)
        (work / "console.txt").write_text(run.stderr or "", encoding="utf-8")
        _step(log, "stop", localm + ["stop", "--all"], env, work, 120)
        check = _step(log, "check", [py, str(HERE / "s1_check.py"), "--app", str(app), "--file", args.file,
                                     "--runs", str(args.runs), "--events", str(work / "events.jsonl"),
                                     "--fixture", str(record_path), "--json", str(work / "report.json")],
                      env, work, 3600)
    report = json.loads((work / "report.json").read_text(encoding="utf-8")) if (work / "report.json").is_file() else {}
    report.update({"coder_exit": run.returncode, "mode": args.mode, "model_file": args.model_file.name})
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print((check.stdout or "").strip())
    print(f"coder exit {run.returncode}; report {work / 'report.json'}; logs {work / 'home' / 'logs'}")
    return 0 if check.returncode == 0 and run.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
