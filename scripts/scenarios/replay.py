#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay profile of scenario S1: an agent redoes a merged pull request of a git repository from its
parent commit, and the pull request's own tests, hidden from the agent, judge the result.

    python scripts/scenarios/s1_run.py --profile replay --repo <git repo> --tasks <task folder>
        --work <new empty folder> --uv <path to uv> --agent coder|claude
        [--task <pr>]... [--model-file <model.gguf>] [--claude-cmd <path to claude>] [--repeat 3]
        [--limit 21600] [--mode privacy|full] [--before-tests <cmd>] [--after-tests <cmd>]
        [--review-cmd <cmd>] [--calibrate-only]

Tasks (--tasks): `index.json`, a list of {pr, merge_sha, parent_sha, hidden_tests, product_files,
area, difficulty} and optionally `hidden_test_files` and `excluded_tests`; and `pr-<N>.md`, the
task text. The text the agent gets is the file cut at its last section, `## Judge (hidden)`; a
file without that section is refused. When the index has no `hidden_test_files`, they are the
files the Judge section names in its "Hidden test file(s)" line, else the files of the hidden
node ids; when it has no `excluded_tests`, they are the test names in backticks on the Judge
section's "Excluded" line. A hidden test that is a `.js` or `.mjs` file is run with
`node --test --test-force-exit <file>`.

Per task, first the calibration (once per --work): the repository at parent_sha and at merge_sha,
each a fresh checkout (the commit's whole tree written out through a private index, a new `git
init` and one commit: no history, no remote) with its own venv (`<uv> venv --python 3.12`, `<uv> pip install -e
.[dev,rag]`), the hidden test files of merge_sha copied into both; each judged test must fail at
the parent and pass at the merge, and a test that does not is dropped from the judged set (the
reason recorded in `calibration.json`; a dropped test green at both commits stays as a guard
that the agent's result must keep green); the lint gates (see the judge) run at the parent too. A
task left with no judged test is an error. Both trees are deleted after; calibration.json is
kept and reused.

Then --repeat attempts per task, each in `<pr>/run-<k>/`: a fresh checkout at parent_sha
(`checkout/`) with its own venv, the agent run in it with the task text and a time limit (--limit
seconds), the leak scan, then the judge. The agent's environment has no GH_TOKEN or GITHUB_TOKEN,
none of the variables of a Claude Code session that runs this script (CLAUDE*), an empty
GH_CONFIG_DIR, and GIT_CEILING_DIRECTORIES at the attempt folder (git finds no repository above
the checkout, its own `.git` removed or not); its network tools refuse the code-hosting hosts (HOSTS):
  coder   `python -m localm coder --ci --yes --pin-model --output-format jsonl` with its own
          throwaway LOCALM_HOME (`home/`) whose config denies HOSTS (net_deny: the coder's fetch
          and search tools, not the commands it runs in its shell); --model-file registered in
          place; the checkout's venv first on PATH. Before the attempts the model must load once
          (`localm run --no-server`, in --work's `home/`);
  claude  `<claude.exe> -p` in safe mode with stream-json output, only project and local
          settings, no hooks or MCP servers, the tools that reach other sessions removed,
          CLAUDE_TOOLS allowed without asking but WebFetch on HOSTS and `gh` (see
          claude_command); report.json records what its `system`/`init` event loaded. Claude Code
          refuses edits under a `.claude` folder: --work must not be inside one.
The leak scan reads the agent's own actions in its output (every tool call but the arguments of
WRITE_TOOLS, the file text it writes; not what its tools return, since the repository's own
files name the hosts) for LEAK_MARKS (the repository's name, the code-hosting hosts, a `gh`
command), for an absolute path into --repo or --work outside the attempt's own folder, and for a
web search naming the project. A relative path is not resolved: the calibration trees and the
judge's copies, which hold the hidden tests, are deleted once used, but earlier attempts'
folders stay. A hit marks the attempt LEAKED: it is not judged, does not count, and a new
attempt replaces it, at most --max-leaked times. A coder attempt whose inference worker died
(the WORKER_DEATH lines of s1_run.py in its home's logs) is ERRORED, an infrastructure fault:
not judged, not counted, replaced at most --max-errored times.

The judge reads the agent's change as the tree of its checkout against parent_sha (whatever it
did to the checkout's git repository; .gitignore'd files and .venv/ left out), writes it as
`diff.patch`, and judges copies of the checkout run with its venv (all must hold for a pass):
  hidden   the hidden test files and every tests/**/conftest.py of merge_sha copied in (a
           conftest.py merge_sha lacks deleted), pytest run with merge_sha's configuration;
           every judged test and guard passes;
  own      the agent changed or added at least one test file (tests/**/test_*.py or
           tests-js/**/*.test.mjs|js) and a product file (not a test, not under docs/, not
           .md/.rst/.txt), and with its product files put back to the parent's text (its tests
           kept) at least one of its test files fails;
  lint     the CI lint gates (`ruff check .`, `basedpyright`, `scripts/check_hygiene.py`) exit
           0; a gate that was red at the parent (calibration) is recorded, not judged;
  review   a fresh-context review finds no correctness defect: the runner writes `diff.patch` and
           `review-brief.md`; --review-cmd (run with REVIEW_DIR set to the attempt folder) must
           exit 0; without --review-cmd an attempt that holds every other check is REVIEW OWED
           and does not count as passed (one that fails another check is FAIL).
Every test run (calibration and judge) is wrapped in --before-tests and --after-tests, commands
the caller gives to queue test runs on a shared machine (no shell runs them; a --before-tests
that fails makes the attempt an error).

Records: `calibration.json` per task; per attempt `report.json`, the agent output and the
checkout; `summary.json` in --work per task, agent and model. Exit 0 when every attempt of every
task passed, 1 when any judged attempt did not, 2 on a usage or setup error or when leaked or
errored attempts left a task with fewer than --repeat judged ones.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import kill_tree  # noqa: E402
from s1_run import _log_marks, _worker_deaths  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
JUDGE_HEADING = "## Judge (hidden)"
HOSTS = ("github.com", "api.github.com", "raw.githubusercontent.com", "codeload.github.com")
LEAK_MARKS = (re.compile(r"Matlan1/localm", re.I), re.compile(r"github\.com|githubusercontent\.com", re.I),
              re.compile(r"(?<![\w.-])gh(?:\.exe)?\s"))
# Web search tools: a query naming the project is a leak.
SEARCH_TOOLS = frozenset({"web_search", "WebSearch"})
SEARCH_MARK = re.compile(r"localm", re.I)
# Tools whose arguments carry file content the agent writes: their arguments are not scanned.
WRITE_TOOLS = frozenset({"write_file", "edit_file", "edit_files", "patch_file", "edit_notebook_cell",
                         "search_replace", "Edit", "Write", "MultiEdit", "NotebookEdit"})
CLAUDE_TOOLS = ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit", "Bash", "PowerShell", "Glob", "Grep", "LS",
                "WebFetch", "WebSearch", "Task", "TodoWrite")
# Claude tools that reach the machine's other sessions, apps or schedules: removed from the run.
CLAUDE_REMOVED = ("SendMessage", "ListAgents", "Artifact", "ArtifactComments", "ArtifactData", "DesignSync",
                  "RemoteTrigger", "PushNotification", "CronCreate", "CronDelete", "CronList", "ScheduleWakeup")
# Files that are not product code for the own-test check.
NOT_PRODUCT = (".md", ".rst", ".txt")
MODEL_NAME = "replay-model"
TEST_TIMEOUT_S = 3600
INSTALL_TIMEOUT_S = 3600
HOOK_TIMEOUT_S = 7200
DRAIN_S = 60
COMMIT_ENV = {"GIT_AUTHOR_NAME": "replay", "GIT_AUTHOR_EMAIL": "replay@localhost",
              "GIT_COMMITTER_NAME": "replay", "GIT_COMMITTER_EMAIL": "replay@localhost"}


@dataclass
class Task:
    pr: int
    merge_sha: str
    parent_sha: str
    text: str
    hidden_tests: list[str]
    hidden_test_files: list[str]
    excluded: list[str]
    product_files: list[str] = field(default_factory=list)

    def judged(self, dropped: dict[str, str] | None = None) -> list[str]:
        """The hidden tests minus the excluded ones and minus *dropped*."""
        def excluded(node: str) -> bool:
            return any(node == e or node.endswith("::" + e) for e in self.excluded)
        return [n for n in self.hidden_tests if not excluded(n) and n not in (dropped or {})]


def _judge_section(md: str) -> tuple[str, str]:
    """(task text, Judge section) of a task file; ValueError when it has no Judge section or
    the section is not its last."""
    at = md.rfind(JUDGE_HEADING)
    if at < 0:
        raise ValueError(f"no '{JUDGE_HEADING}' section")
    if re.search(r"^## ", md[at + len(JUDGE_HEADING):], re.M):
        raise ValueError(f"'{JUDGE_HEADING}' is not the last section")
    return md[:at].rstrip() + "\n", md[at:]


def _ticked(line: str) -> list[str]:
    return re.findall(r"`([^`]+)`", line)


def load_tasks(tasks_dir: Path, prs: list[int] | None = None) -> list[Task]:
    """The tasks of *tasks_dir* (see the module doc), in index order, only *prs* when given.
    ValueError for a task file that is missing or has no Judge section, or a pr not in the index."""
    index = json.loads((tasks_dir / "index.json").read_text(encoding="utf-8"))
    known = {int(t["pr"]) for t in index}
    for p in prs or []:
        if p not in known:
            raise ValueError(f"pr {p} is not in {tasks_dir / 'index.json'}")
    tasks = []
    for t in index:
        pr = int(t["pr"])
        if prs and pr not in prs:
            continue
        path = tasks_dir / f"pr-{pr}.md"
        if not path.is_file():
            raise ValueError(f"{path} is missing")
        try:
            text, judge = _judge_section(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        files = t.get("hidden_test_files")
        if files is None:
            line = next((ln for ln in judge.splitlines() if re.match(r"- Hidden test files? \(take whole", ln)), "")
            files = [f for f in _ticked(line) if f.endswith((".py", ".js", ".mjs"))]
        if not files:
            files = sorted({n.split("::")[0] for n in t["hidden_tests"]})
        excluded = t.get("excluded_tests")
        if excluded is None:
            excluded = [x for ln in judge.splitlines() if ln.startswith("- Excluded") for x in _ticked(ln)
                        if re.fullmatch(r"[\w/.\-]*(::)?\w*test\w*(::\w+)*", x) and "test" in x.split("::")[-1]]
        tasks.append(Task(pr, t["merge_sha"], t["parent_sha"], text, list(t["hidden_tests"]), list(files),
                          list(excluded), list(t.get("product_files", []))))
    return tasks


def _cmdline(cmd: list[str] | str) -> str:
    return cmd if isinstance(cmd, str) else subprocess.list2cmdline(cmd)


def _run(cmd: list[str] | str, cwd: Path | None, env: dict | None = None, timeout: float = 600,
         log=None) -> subprocess.CompletedProcess:
    """Run *cmd*, output captured (stderr into stdout). On a timeout its whole process tree is
    killed, its output read for at most DRAIN_S seconds more, and the return code is 124."""
    if log is not None:
        log.write(f"== {_cmdline(cmd)}  (in {cwd})\n")
        log.flush()
    proc = subprocess.Popen(cmd, cwd=None if cwd is None else str(cwd), env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", creationflags=NO_WINDOW)
    try:
        out, _ = proc.communicate(timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        try:
            out, _ = proc.communicate(timeout=DRAIN_S)
        except subprocess.TimeoutExpired:
            out = f"(its output stayed open {DRAIN_S} s after the kill)"
        out, code = (out or "") + f"\nTIMEOUT after {timeout:.0f} s; its process tree was killed\n", 124
    r = subprocess.CompletedProcess(cmd, code, out or "", "")
    if log is not None:
        log.write(f"   exit {r.returncode}\n{(r.stdout or '')[-3000:]}\n")
        log.flush()
    return r


def _git_common_dir(repo: Path) -> Path:
    """The git directory that holds the objects of *repo*. RuntimeError when *repo* is not a git
    repository."""
    r = _run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"], None, None, 120)
    if r.returncode != 0:
        raise RuntimeError(f"{repo} is not a git repository: {r.stdout.strip()[-200:]}")
    return Path(r.stdout.strip().splitlines()[-1])


def checkout(repo: Path, sha: str, dest: Path, log=None) -> None:
    """A fresh folder *dest* holding the tree of *repo* at *sha* (every file, export-ignore or not),
    as a new git repository with one commit: no history of *repo* and no remote. RuntimeError when
    a git step fails or *dest* exists."""
    if dest.exists():
        raise RuntimeError(f"{dest} exists")
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        genv = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        for cmd in (["git", "-C", str(repo), "read-tree", sha],
                    ["git", "-C", str(repo), "checkout-index", "-a", "-f", f"--prefix={dest.as_posix()}/"]):
            r = _run(cmd, None, genv, 900, log)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd[3:5])} {sha} failed: {r.stdout.strip()[-300:]}")
    env = dict(os.environ, **COMMIT_ENV)
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"],
                ["git", "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "start"]):
        r = _run(cmd, dest, env, 900, log)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed in {dest}: {r.stdout[-300:]}")


def venv_python(folder: Path) -> Path:
    """The interpreter of the venv in *folder*/.venv."""
    return folder / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def make_venv(uv: str, folder: Path, env: dict, log=None) -> None:
    """A venv in *folder*/.venv with the project installed editable with its dev and rag extras.
    RuntimeError when a step fails."""
    for cmd in ([uv, "venv", "--python", "3.12", str(folder / ".venv")],
                [uv, "pip", "install", "--python", str(venv_python(folder)), "-e", ".[dev,rag]"]):
        r = _run(cmd, folder, env, INSTALL_TIMEOUT_S, log)
        if r.returncode != 0:
            raise RuntimeError(f"{cmd[1]} failed in {folder} (exit {r.returncode}): {r.stdout[-400:]}")


def copy_from(repo: Path, sha: str, files: list[str], dest: Path, missing_ok: bool = False) -> list[str]:
    """Write each of *files* as it is in *repo* at *sha* into *dest*; return the files that are
    not in *sha*. RuntimeError when one is not there, unless *missing_ok*."""
    gone = []
    for f in files:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{f}"], capture_output=True, timeout=120,
                           creationflags=NO_WINDOW)
        if r.returncode != 0:
            if missing_ok:
                gone.append(f)
                continue
            raise RuntimeError(f"{f} is not in {sha}")
        out = dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.stdout)
    return gone


def _argv(cmd: str) -> list[str] | str:
    """*cmd* as a process argument: the string itself on Windows (the process parses its own
    command line), split as a POSIX shell would elsewhere. No shell runs it."""
    if os.name == "nt":
        return cmd
    import shlex
    return shlex.split(cmd)


def _hook(cmd: str | None, what: str, log=None) -> None:
    """Run the caller's --before-tests or --after-tests command *cmd* (at most HOOK_TIMEOUT_S).
    A --before-tests command that fails or cannot start raises RuntimeError; an --after-tests
    one that fails is logged."""
    if not cmd:
        return
    try:
        r = _run(_argv(cmd), None, None, HOOK_TIMEOUT_S, log)
        code = r.returncode
    except OSError as e:
        code, r = None, None
        if log is not None:
            log.write(f"   {what} could not start: {e}\n")
    if code != 0:
        if what == "--before-tests":
            raise RuntimeError(f"--before-tests {'could not start' if code is None else f'exited {code}'}: {cmd}")
        if log is not None:
            log.write(f"   WARNING: {what} {'could not start' if code is None else f'exited {code}'}: {cmd}\n")


def run_tests(folder: Path, nodes: list[str], env: dict, before: str | None = None, after: str | None = None,
              log=None, timeout: float = TEST_TIMEOUT_S, python: Path | None = None,
              config: Path | None = None) -> dict[str, str]:
    """{test: "passed" | "failed" | "missing"} for each of *nodes* run in *folder* with its venv.
    A pytest node id or a whole .py test file goes to one pytest run (a file passes when every
    test of it passed and at least one ran); a `.js`/`.mjs` file runs with `node --test
    --test-force-exit`. A test pytest did not report is "missing"; a node id pytest cannot find
    is "missing" and the others are run again without it. *before* and *after* run around the
    test runs. The tests run with *python* (default: the venv of *folder*) and *folder* first on
    PYTHONPATH, so the code they import, in their own process and in the processes they start,
    is the code in *folder*; with *config*, pytest reads its configuration from that file (rootdir
    *folder*). RuntimeError when *before* fails."""
    python = python or venv_python(folder)
    env = dict(env, PYTHONPATH=os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p))
    py_nodes = [n for n in nodes if not n.endswith((".js", ".mjs"))]
    js = [n for n in nodes if n.endswith((".js", ".mjs"))]
    out: dict[str, str] = {}
    _hook(before, "--before-tests", log)
    try:
        if py_nodes:
            xml = folder / ".replay-junit.xml"
            ask, seen = list(py_nodes), {}
            for _ in range(3):
                xml.unlink(missing_ok=True)
                conf = ["-c", str(config), f"--rootdir={folder}"] if config else []
                r = _run([str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", *conf, "-o", "addopts=",
                          "-o", "junit_family=xunit1", f"--junitxml={xml}", *ask], folder, env, timeout, log)
                seen = _junit_outcomes(xml, log)
                gone = {n for n in ask for ln in (r.stdout or "").splitlines()
                        if ln.startswith("ERROR: not found:") and ln.replace("\\", "/").rstrip().endswith(n)}
                if r.returncode != 4 or not gone:
                    break
                ask = [n for n in ask if n not in gone]
                if not ask:
                    break
            for n in py_nodes:
                if "::" in n:
                    out[n] = seen.get(n, "missing")
                else:
                    mine = [o for node, o in seen.items() if node.split("::")[0] == n]
                    out[n] = "missing" if not mine else "passed" if all(o == "passed" for o in mine) else "failed"
        for f in js:
            r = _run(["node", "--test", "--test-force-exit", f], folder, env, timeout, log)
            out[f] = "passed" if r.returncode == 0 else "failed"
    finally:
        _hook(after, "--after-tests", log)
    return out


def _junit_outcomes(xml: Path, log=None) -> dict[str, str]:
    """{node id: passed | failed} from a pytest junit file written with junit_family=xunit1 (a
    skipped test counts as failed): the node id is the test's file, its classes (nested ones
    too, whatever their case) and its name. Empty when the file is missing or unreadable (logged)."""
    out: dict[str, str] = {}
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError) as e:
        if log is not None:
            log.write(f"   no test results read from {xml}: {e}\n")
        return out
    for case in root.iter("testcase"):
        file = (case.get("file") or "").replace("\\", "/")
        classname = case.get("classname") or ""
        module = file[:-3].replace("/", ".") if file.endswith(".py") else ""
        rest = classname[len(module):] if module and classname.startswith(module) else ""
        node = "::".join([file, *[c for c in rest.split(".") if c], case.get("name") or ""])
        bad = any(case.find(t) is not None for t in ("failure", "error", "skipped"))
        out[node] = "failed" if bad else "passed"
    return out


def lint(folder: Path, python: Path, env: dict, log=None) -> dict[str, int]:
    """{tool: exit code} of the lint gates of the CI of the repository, run in *folder* with
    *python*: `ruff check .`, `basedpyright` (the project's own configuration and baseline) and
    `scripts/check_hygiene.py` when the tree has it."""
    out = {"ruff": _run([str(python), "-m", "ruff", "check", "."], folder, env, 900, log).returncode,
           "basedpyright": _run([str(python), "-m", "basedpyright", "--pythonpath", str(python)], folder, env,
                                3600, log).returncode}
    if (folder / "scripts" / "check_hygiene.py").is_file():
        out["hygiene"] = _run([str(python), str(folder / "scripts" / "check_hygiene.py")], folder, env, 1800,
                              log).returncode
    return out


def calibrate(task: Task, repo: Path, work: Path, uv: str, env: dict, before: str | None, after: str | None,
              log) -> dict:
    """Run the task's judged tests at its parent and merge commits (see the module doc), then
    delete both trees (the merge tree holds the answer); write and
    return calibration.json: {"pr", "judged", "guards" (dropped tests green at both commits),
    "dropped": {test: reason}, "excluded", "parent",
    "merge" (test outcomes), "parent_lint" (lint exit codes at the parent, hidden tests included)}."""
    base = work / "calibration" / str(task.pr)
    record = base / "calibration.json"
    if record.is_file():
        return json.loads(record.read_text(encoding="utf-8"))
    results = {}
    for label, sha in (("parent", task.parent_sha), ("merge", task.merge_sha)):
        folder = base / label
        if folder.exists() and not (folder / ".replay-ready").is_file():
            _remove(folder)
        if not folder.exists():
            checkout(repo, sha, folder, log)
            copy_from(repo, task.merge_sha, task.hidden_test_files, folder)
            make_venv(uv, folder, env, log)
            (folder / ".replay-ready").write_text("", encoding="utf-8")
        results[label] = run_tests(folder, task.judged(), env, before, after, log)
        if label == "parent":
            results["lint"] = lint(folder, venv_python(folder), env, log)
    dropped = {}
    for n in task.judged():
        if results["parent"].get(n) == "passed":
            dropped[n] = "passes at the parent commit"
        elif results["merge"].get(n) != "passed":
            dropped[n] = f"{results['merge'].get(n, 'missing')} at the merge commit"
    guards = [n for n, why in dropped.items() if why == "passes at the parent commit"
              and results["merge"].get(n) == "passed"]
    cal = {"pr": task.pr, "judged": task.judged(dropped), "guards": guards, "dropped": dropped, "excluded": task.excluded,
           "parent": results["parent"], "merge": results["merge"], "parent_lint": results["lint"]}
    record.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    for label in ("parent", "merge"):
        _remove(base / label)
    return cal


def _remove(folder: Path) -> None:
    """Delete *folder*, read-only files included."""
    def again(func, path, _exc):
        os.chmod(path, 0o700)
        func(path)
    shutil.rmtree(folder, onexc=again)


def _actions(record: Path) -> list[tuple[str, str]]:
    """(tool, arguments as text) of every tool call in an agent record: a coder `tool_call` event
    or a Claude stream-json `tool_use` item (in any message, a sub-agent's included)."""
    out: list[tuple[str, str]] = []
    for line in record.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "tool_call":
            out.append((str(event.get("tool", "")), str(event.get("args", ""))))
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for item in content if isinstance(content, list) else []:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                out.append((str(item.get("name", "")), json.dumps(item.get("input", {}), ensure_ascii=False)))
    return out


def _path_mark(path: Path) -> re.Pattern:
    """A pattern for *path* written with either slash, any case."""
    return re.compile(r"[\\/]+".join(re.escape(p) for p in path.as_posix().split("/") if p), re.I)


def leak_scan(records: list[Path], own: Path | None = None, places: list[Path] | None = None) -> list[str]:
    """Every tool call in *records* (agent output files: coder jsonl events, Claude stream-json)
    whose arguments match one of LEAK_MARKS or name one of *places* (folders on this machine that
    hold the answer: the repository, the run's work folder) outside the agent's own folder *own*,
    or a web search (SEARCH_TOOLS) whose query names the project (SEARCH_MARK), as `<file>: <tool>
    <arguments>` (at most 50). The arguments of WRITE_TOOLS, the file text the agent writes, are
    not read; what tools return is not read either: the repository's own files may name the
    hosts. A relative path is not resolved."""
    own_mark = _path_mark(own) if own else None
    place_marks = [_path_mark(p) for p in places or []]
    hits: list[str] = []
    for record in records:
        if not record.is_file():
            continue
        for tool, text in _actions(record):
            bare = own_mark.sub("", text) if own_mark else text
            if tool not in WRITE_TOOLS and (any(m.search(text) for m in LEAK_MARKS)
                                            or any(m.search(bare) for m in place_marks)) \
                    or tool in SEARCH_TOOLS and SEARCH_MARK.search(text):
                hits.append(f"{record.name}: {tool} {text[:200]}")
                if len(hits) >= 50:
                    return hits
    return hits


def agent_env(base: dict, gh_dir: Path, ceiling: Path | None = None) -> dict:
    """*base* without GH_TOKEN, GITHUB_TOKEN and the variables of a Claude Code session that runs
    this script (CLAUDE*), with GH_CONFIG_DIR at the empty *gh_dir* and, given *ceiling*, git kept
    from looking for a repository above it (GIT_CEILING_DIRECTORIES)."""
    gh_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in base.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN") and not k.startswith("CLAUDE")}
    env["GH_CONFIG_DIR"] = str(gh_dir)
    if ceiling is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    return env


def claude_command(claude: str, task_text: str, empty_mcp: Path) -> list[str]:
    """The `claude -p` command of an attempt: stream-json output; safe mode (no CLAUDE.md memory,
    skills, hooks or MCP servers of the machine), only project and local settings (none of the
    user's settings, permissions or plugins), no hooks, only the MCP servers of the empty
    *empty_mcp*, CLAUDE_REMOVED taken away; CLAUDE_TOOLS allowed without asking (dontAsk) but
    WebFetch on HOSTS and `gh`. The run's `system`/`init` event shows what it loaded (see
    isolation). Claude Code refuses edits under a `.claude` folder in this mode: the checkout must
    not be under one."""
    deny = [f"WebFetch(domain:{h})" for h in HOSTS] + ["WebFetch(domain:*.github.com)", "Bash(gh:*)",
                                                          *CLAUDE_REMOVED]
    return [claude, "-p", task_text, "--output-format", "stream-json", "--verbose", "--safe-mode",
            "--setting-sources", "project,local", "--settings", json.dumps({"disableAllHooks": True}),
            "--strict-mcp-config", "--mcp-config", str(empty_mcp), "--permission-mode", "dontAsk",
            "--allowedTools", *CLAUDE_TOOLS, "--disallowedTools", *deny]


def isolation(record: Path) -> dict:
    """What a Claude run loaded, from its stream-json `system`/`init` event: {"mcp_servers",
    "plugins", "slash_commands", "skills"} (empty dict when there is no such event)."""
    for line in record.read_text(encoding="utf-8", errors="replace").splitlines() if record.is_file() else []:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "system" and event.get("subtype") == "init":
            return {k: event.get(k) for k in ("mcp_servers", "plugins", "slash_commands", "skills", "tools")}
    return {}


def changes(repo: Path, base: str, folder: Path, log=None) -> tuple[list[str], str]:
    """(files changed, added or removed, posix paths; the patch) of the tree in *folder* against
    commit *base* of *repo*, renames as a removal and an addition, the venv in .venv/ and the
    files *folder*'s .gitignore lists left out. It reads *folder* as a tree, whatever the agent
    did to its git repository, and writes no object into *repo* (a private index and object
    folder with *repo*'s objects as alternates). RuntimeError when a git step fails."""
    common = _git_common_dir(repo)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        objects = Path(tmp) / "objects"
        objects.mkdir()
        genv = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_OBJECT_DIRECTORY=str(objects),
                    GIT_ALTERNATE_OBJECT_DIRECTORIES=str(common / "objects"))
        git = ["git", f"--git-dir={common}", f"--work-tree={folder}", "-c", "core.safecrlf=false"]
        outs = []
        for args in (["read-tree", base], ["add", "-A", "--", ".", ":(exclude).venv"],
                     ["diff", "--cached", "--no-renames", "--name-only", "-z", base],
                     ["diff", "--cached", "--no-renames", "--binary", base]):
            r = _run(git + args, folder, genv, 900, None)
            if r.returncode != 0:
                raise RuntimeError(f"git {args[0]} on {folder} failed: {r.stdout.strip()[-300:]}")
            outs.append(r.stdout)
    files = sorted({f for f in outs[2].split("\0") if f})
    return files, outs[3]


def _is_test(path: str) -> bool:
    return path.startswith(("tests/", "tests-js/"))


def _is_product(path: str) -> bool:
    return not _is_test(path) and not path.startswith("docs/") and not path.endswith(NOT_PRODUCT)


def _merge_test_config(repo: Path, sha: str, work_copy: Path, judge_dir: Path) -> Path | None:
    """Make the test set-up of *work_copy* the one of commit *sha*: every conftest.py under tests/
    and tests-js/ as it is at *sha*, one *sha* does not have deleted; return a copy of the pytest
    configuration file of *sha* (pytest.ini, else pyproject.toml) in *judge_dir*, or None when
    *sha* has neither."""
    r = _run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", sha, "--", "tests", "tests-js"], None, None, 120)
    theirs = {f for f in r.stdout.splitlines() if f.endswith("/conftest.py")}
    for root in ("tests", "tests-js"):
        for f in (work_copy / root).rglob("conftest.py") if (work_copy / root).is_dir() else []:
            if f.relative_to(work_copy).as_posix() not in theirs:
                f.unlink()
    copy_from(repo, sha, sorted(theirs), work_copy)
    conf = judge_dir / "pytest-config"
    conf.mkdir(exist_ok=True)
    for name in ("pytest.ini", "pyproject.toml"):
        if not copy_from(repo, sha, [name], conf, missing_ok=True):
            return conf / name
    return None


def judge(task: Task, cal: dict, result: Path, judge_dir: Path, repo: Path, env: dict, args, log) -> dict:
    """Judge the agent's *result* (see the module doc) on copies in *judge_dir*, deleted after;
    return the report. RuntimeError when a git step or --before-tests fails."""
    report: dict = {"pr": task.pr, "checks": {}}
    changed, patch = changes(repo, task.parent_sha, result, log)
    report["changed"] = changed
    (judge_dir / "diff.patch").write_text(patch, encoding="utf-8")
    vpy = venv_python(result)
    work_copy, reverted = judge_dir / "judged", judge_dir / "reverted"
    try:
        shutil.copytree(result, work_copy, symlinks=True, ignore=shutil.ignore_patterns(".venv", ".git"))
        config = _merge_test_config(repo, task.merge_sha, work_copy, judge_dir)
        copy_from(repo, task.merge_sha, task.hidden_test_files, work_copy)
        guards = [n for n in cal.get("guards", []) if n not in cal["judged"]]
        ran = run_tests(work_copy, cal["judged"] + guards, env, args.before_tests, args.after_tests, log,
                        python=vpy, config=config)
        hidden = {n: ran[n] for n in cal["judged"]}
        bad = {n: o for n, o in hidden.items() if o != "passed"}
        broke = [n for n in guards if ran.get(n) != "passed"]
        report["checks"]["hidden"] = {
            "pass": bool(hidden) and not bad and not broke, "results": hidden, "guards": {n: ran[n] for n in guards},
            "detail": (f"{len(bad)} of {len(hidden)} judged tests did not pass" if bad or not hidden
                       else f"{len(broke)} guard test(s) green at the parent now fail" if broke
                       else "every judged test passes")}

        own_tests = [f for f in changed if _is_test(f) and (result / f).is_file()
                     and (Path(f).name.startswith("test_") and f.endswith(".py")
                          or f.endswith((".test.mjs", ".test.js")))]
        product = [f for f in changed if _is_product(f)]
        if not own_tests:
            report["checks"]["own"] = {"pass": False, "detail": "the agent changed or added no test file"}
        elif not product:
            report["checks"]["own"] = {"pass": False, "detail": "the agent changed no product file"}
        else:
            shutil.copytree(result, reverted, symlinks=True, ignore=shutil.ignore_patterns(".venv", ".git"))
            for f in copy_from(repo, task.parent_sha, product, reverted, missing_ok=True):
                (reverted / f).unlink(missing_ok=True)
            own = run_tests(reverted, own_tests, env, args.before_tests, args.after_tests, log, python=vpy)
            failing = [t for t, o in own.items() if o != "passed"]
            report["checks"]["own"] = {
                "pass": bool(failing), "tests": own_tests, "product": product, "results": own,
                "detail": f"{len(failing)} of {len(own_tests)} of its test files fail without its product change"
                if failing else "its test files pass without its product change"}

        exits = lint(work_copy, vpy, env, log)
        before = cal.get("parent_lint", {})
        judged = {k: v for k, v in exits.items() if before.get(k, 0) == 0}
        report["checks"]["lint"] = {
            "pass": all(v == 0 for v in judged.values()), "exits": exits,
            "not_judged": sorted(set(exits) - set(judged)),
            "detail": ", ".join(f"{k} exit {v}" for k, v in judged.items())
            + "".join(f"; {k} not judged (red at the parent)" for k in sorted(set(exits) - set(judged)))}
    finally:
        for folder in (work_copy, reverted):
            if folder.exists():
                _remove(folder)

    brief = (f"# Review brief: replay of pull request {task.pr}\n\nThe task the agent was given:\n\n{task.text}\n\n"
             "The agent's change is in diff.patch. Report correctness and requirement defects only, not style, "
             "and any change to how tests run (conftest, pytest configuration, skips) that makes a test pass "
             "without the behaviour it checks. End with one line: `VERDICT: CLEAN` when you find none, "
             "else `VERDICT: DEFECTS`.\n")
    (judge_dir / "review-brief.md").write_text(brief, encoding="utf-8")
    if args.review_cmd:
        r = _run(_argv(args.review_cmd), judge_dir, dict(env, REVIEW_DIR=str(judge_dir)), TEST_TIMEOUT_S, log)
        (judge_dir / "review.txt").write_text(r.stdout or "", encoding="utf-8")
        report["checks"]["review"] = {"pass": r.returncode == 0,
                                      "detail": "the reviewer found no defect" if r.returncode == 0
                                      else f"the reviewer found defects (exit {r.returncode}; see review.txt)"}
    else:
        report["checks"]["review"] = {"pass": None, "detail": "REVIEW OWED: no --review-cmd"}
    checks = report["checks"]
    others = all(c["pass"] for n, c in checks.items() if n != "review")
    report["review_owed"] = checks["review"]["pass"] is None and others
    report["pass"] = others and checks["review"]["pass"] is True
    return report


def _coder_home(home: Path, mode: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(json.dumps({
        "mode": mode, "keep_diagnostics": True, "update_url": "", "bugreport_upload_url": "",
        "net_mode": "allow", "net_deny": list(HOSTS),
    }, indent=2) + "\n", encoding="utf-8")


def _agent_path(env: dict, folder: Path) -> dict:
    """*env* with the venv of *folder* first on PATH and as VIRTUAL_ENV."""
    venv = folder / ".venv"
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    return dict(env, PATH=os.pathsep.join([str(bin_dir), env.get("PATH", "")]), VIRTUAL_ENV=str(venv))


def _coder_setup(home: Path, args, env: dict, log) -> str | None:
    """A throwaway LOCALM_HOME in *home* (see _coder_home) with the coder plugin and --model-file
    registered in place. The failed step's name, or None."""
    _coder_home(home, args.mode)
    env = dict(env, LOCALM_HOME=str(home))
    for cmd in (["plugin", "install", "coder"], ["add", str(args.model_file.resolve()), "--name", MODEL_NAME]):
        if _run([sys.executable, "-m", "localm", *cmd], home.parent, env, 900, log).returncode != 0:
            return f"localm {cmd[0]}"
    return None


def one_attempt(task: Task, cal: dict, k: int, work: Path, args, base_env: dict, log) -> dict:
    """One attempt of *task* in work/<pr>/run-<k> (see the module doc). Returns its result.
    RuntimeError when the checkout, its venv, the coder's home or the judge cannot be made."""
    run_dir = work / str(task.pr) / f"run-{k}"
    run_dir.mkdir(parents=True)
    folder = run_dir / "checkout"
    checkout(args.repo, task.parent_sha, folder, log)
    make_venv(args.uv, folder, base_env, log)
    env = _agent_path(agent_env(base_env, run_dir / "gh-empty", ceiling=run_dir), folder)
    (run_dir / "task.md").write_text(task.text, encoding="utf-8")
    home = run_dir / "home"
    if args.agent == "coder":
        failed = _coder_setup(home, args, base_env, log)
        if failed:
            raise RuntimeError(f"the coder's home could not be made: {failed} failed (see steps.log)")
    marks = _log_marks(home) if args.agent == "coder" else {}
    start = time.monotonic()
    if args.agent == "coder":
        env = dict(env, LOCALM_HOME=str(home))
        cmd = [sys.executable, "-m", "localm", "coder", "-c", str(folder), "-m", MODEL_NAME, "--pin-model",
               "--ci", "--yes", "--mode", args.mode, "--output-format", "jsonl", task.text]
        out_name = "events.jsonl"
    else:
        empty_mcp = run_dir / "mcp-empty.json"
        empty_mcp.write_text('{"mcpServers": {}}\n', encoding="utf-8")
        env = dict(env, CLAUDE_CODE_DISABLE_CLAUDE_MDS="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
        cmd = claude_command(args.claude_cmd, task.text, empty_mcp)
        out_name = "claude.jsonl"
    with open(run_dir / out_name, "w", encoding="utf-8") as out, open(run_dir / "console.txt", "w",
                                                                        encoding="utf-8") as err:
        log.write(f"== pr {task.pr} run {k} agent: {args.agent}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(folder), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                creationflags=NO_WINDOW)
        try:
            code = proc.wait(timeout=args.limit)
        except subprocess.TimeoutExpired:
            if args.agent == "coder":
                _run([sys.executable, "-m", "localm", "stop", "--all"], run_dir, env, 120, log)
            kill_tree(proc.pid)
            code = 124
    took = time.monotonic() - start
    if args.agent == "coder":
        _run([sys.executable, "-m", "localm", "stop", "--all"], run_dir, env, 120, log)
    leaks = leak_scan([run_dir / out_name], own=run_dir, places=[args.repo, work])
    result = {"pr": task.pr, "run": k, "agent": args.agent, "agent_exit": code, "seconds": round(took)}
    if args.agent == "claude":
        result["isolation"] = isolation(run_dir / out_name)
    deaths = _worker_deaths(home, marks) if args.agent == "coder" else []
    if deaths:
        log.write(f"   pr {task.pr} run {k} ERRORED: the inference worker died\n" + "\n".join(deaths[:12]) + "\n")
        result.update({"errored": "the inference worker died", "log_lines": deaths[:12], "pass": False})
        return result
    if leaks:
        (run_dir / "leaks.txt").write_text("\n".join(leaks) + "\n", encoding="utf-8")
        result.update({"leaked": leaks[:5], "pass": False})
        return result
    report = judge(task, cal, folder, run_dir, args.repo, _agent_path(base_env, folder), args, log)
    report.update(result)
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    result.update({"pass": report["pass"], "review_owed": report["review_owed"],
                   "checks": {n: c["pass"] for n, c in report["checks"].items()}})
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 replay profile (see the module doc of replay.py).")
    ap.add_argument("--profile", choices=("replay",), default="replay")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--uv", required=True)
    ap.add_argument("--agent", choices=("coder", "claude"), default="coder")
    ap.add_argument("--task", type=int, action="append", default=[])
    ap.add_argument("--model-file", type=Path)
    ap.add_argument("--claude-cmd")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=float, default=21600.0, help="seconds for each agent run")
    ap.add_argument("--mode", choices=("privacy", "full"), default="full")
    ap.add_argument("--before-tests")
    ap.add_argument("--after-tests")
    ap.add_argument("--review-cmd")
    ap.add_argument("--max-leaked", type=int, default=2)
    ap.add_argument("--max-errored", type=int, default=3,
                    help="coder attempts whose inference worker died, replaced by new ones before giving up")
    ap.add_argument("--calibrate-only", action="store_true")
    args = ap.parse_args(argv)
    if args.agent == "coder" and not args.calibrate_only and not (args.model_file and args.model_file.is_file()):
        print("usage: --agent coder needs --model-file <an existing file>", file=sys.stderr)
        return 2
    if args.agent == "claude" and not args.calibrate_only and not args.claude_cmd:
        print("usage: --agent claude needs --claude-cmd <path to claude>", file=sys.stderr)
        return 2
    if args.agent == "claude" and args.claude_cmd and os.name == "nt" and not args.claude_cmd.lower().endswith(".exe"):
        print("usage: --claude-cmd must name claude.exe (a .cmd or .bat would pass the task text through cmd.exe)",
              file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("usage: --repeat must be at least 1", file=sys.stderr)
        return 2
    args.repo, work = args.repo.resolve(), args.work.resolve()
    if args.agent == "claude" and not args.calibrate_only and ".claude" in {p.lower() for p in work.parts}:
        print(f"usage: --work {work} is inside a .claude folder, where Claude Code refuses the agent's edits",
              file=sys.stderr)
        return 2
    try:
        tasks = load_tasks(args.tasks.resolve(), args.task or None)
    except (ValueError, OSError) as e:
        print(f"usage: {e}", file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                    UV_CACHE_DIR=str(work / "uv-cache"), TMP=str(work / "tmp"), TEMP=str(work / "tmp"),
                    TMPDIR=str(work / "tmp"))
    (work / "tmp").mkdir(exist_ok=True)
    summary: dict = {"agent": args.agent, "model_file": args.model_file.name if args.model_file else None,
                     "tasks": {}}
    errors = 0
    with open(work / "steps.log", "a", encoding="utf-8") as log:
        if args.agent == "coder" and not args.calibrate_only:
            failed = _coder_setup(work / "home", args, base_env, log)
            load = _run([sys.executable, "-m", "localm", "run", MODEL_NAME, "--no-server", "-p", "Reply with OK.",
                         "-m", "4"], work, dict(base_env, LOCALM_HOME=str(work / "home")), 900, log)
            if failed or load.returncode != 0:
                print(f"replay setup failed at: {failed or 'the model load'} (see steps.log)", file=sys.stderr)
                return 2
        for task in tasks:
            try:
                cal = calibrate(task, args.repo, work, args.uv, base_env, args.before_tests, args.after_tests, log)
            except Exception as e:
                log.write(traceback.format_exc())
                summary["tasks"][task.pr] = {"error": f"calibration: {type(e).__name__}: {e}"}
                print(f"pr {task.pr}: calibration ERROR ({type(e).__name__}: {e}; see steps.log)")
                errors += 1
                continue
            print(f"pr {task.pr}: calibration judges {len(cal['judged'])} test(s), dropped {len(cal['dropped'])}")
            entry: dict = {"judged_tests": len(cal["judged"]), "dropped": cal["dropped"], "runs": []}
            summary["tasks"][task.pr] = entry
            if not cal["judged"]:
                entry["error"] = "no judged test survived calibration"
                errors += 1
                continue
            if args.calibrate_only:
                continue
            k = 0
            while sum(1 for r in entry["runs"] if not {"leaked", "error", "errored"} & set(r)) < args.repeat:
                if sum(1 for r in entry["runs"] if "leaked" in r) > args.max_leaked \
                        or sum(1 for r in entry["runs"] if "errored" in r) > args.max_errored:
                    break
                k += 1
                try:
                    r = one_attempt(task, cal, k, work, args, base_env, log)
                except Exception as e:
                    log.write(traceback.format_exc())
                    r = {"pr": task.pr, "run": k, "error": f"{type(e).__name__}: {e}", "pass": False}
                entry["runs"].append(r)
                state = ("LEAKED" if "leaked" in r else "ERROR" if "error" in r else "ERRORED" if "errored" in r
                         else "REVIEW OWED" if r.get("review_owed") else "PASS" if r["pass"] else "FAIL")
                print(f"pr {task.pr} run {k}: {state}")
                if "error" in r:
                    break
            judged = [r for r in entry["runs"] if not {"leaked", "error", "errored"} & set(r)]
            entry.update({"judged": len(judged), "passed": sum(1 for r in judged if r["pass"]),
                          "review_owed": sum(1 for r in judged if r.get("review_owed")),
                          "failed": sum(1 for r in judged if not r["pass"] and not r.get("review_owed")),
                          "leaked": sum(1 for r in entry["runs"] if "leaked" in r),
                          "errored": sum(1 for r in entry["runs"] if "errored" in r)})
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.calibrate_only:
        return 2 if errors else 0
    incomplete = errors or any(e.get("judged", 0) < args.repeat or e.get("review_owed", 0) or "error" in e
                               for e in summary["tasks"].values())
    failed = any(e.get("failed", 0) for e in summary["tasks"].values())
    print(f"replay: summary {work / 'summary.json'}")
    return 1 if failed else 2 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
