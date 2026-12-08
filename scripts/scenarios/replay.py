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
each a fresh checkout (`git archive` into a new folder, a new `git init` and one commit: no
history, no remote) with its own venv (`<uv> venv --python 3.12`, `<uv> pip install -e
.[dev,rag]`), the hidden test files of merge_sha copied into both; each judged test must fail at
the parent and pass at the merge, and a test that does not is dropped from the judged set (the
reason recorded in `calibration.json`; a dropped test green at both commits stays as a guard
that the agent's result must keep green); the lint gates (see the judge) run at the parent too. A
task left with no judged test is skipped.

Then --repeat attempts per task, each in `<pr>/run-<k>/`: a fresh checkout at parent_sha
(`checkout/`) with its own venv, the agent run in it with the task text and a time limit (--limit
seconds), the leak scan, then the judge. The agent's environment has no GH_TOKEN or GITHUB_TOKEN
and an empty GH_CONFIG_DIR, and its network tools refuse the code-hosting hosts (HOSTS):
  coder   `python -m localm coder --ci --yes --pin-model --output-format jsonl` with a throwaway
          LOCALM_HOME whose config denies HOSTS (net_deny: the coder's fetch and search tools,
          not the commands it runs in its shell); --model-file registered in place; the
          checkout's venv first on PATH;
  claude  `<claude> -p` in safe mode with stream-json output, no CLAUDE.md memory, hooks or MCP
          servers of the machine, CLAUDE_TOOLS allowed without asking but WebFetch on HOSTS and
          `gh` (see claude_command); report.json records what its `system`/`init` event loaded.
The leak scan reads the agent's own actions in its output (every tool call but the arguments of
WRITE_TOOLS, the file text it writes; not what its tools return, since the repository's own
files name the hosts) for LEAK_MARKS: the repository's name, the code-hosting hosts and a `gh`
command, and a web search naming the project. A hit marks the attempt LEAKED: it is not judged, does not count, and a new attempt
replaces it, at most --max-leaked times.

The judge, on copies of the agent's result run with its venv (all must hold for a pass):
  hidden   the hidden test files of merge_sha copied in whole; every judged test and guard passes;
  own      the agent changed or added at least one test file (tests/**/test_*.py or
           tests-js/**/*.test.mjs|js) and a product file, and with its product changes put back
           to the parent's text (its tests kept) at least one of its test files fails;
  lint     the CI lint gates (`ruff check .`, `basedpyright`, `scripts/check_hygiene.py`) exit
           0; a gate that was red at the parent (calibration) is recorded, not judged;
  review   a fresh-context review finds no correctness defect: the runner writes `diff.patch` and
           `review-brief.md`; --review-cmd (run with REVIEW_DIR set to the attempt folder) must
           exit 0; without --review-cmd the attempt is REVIEW OWED and does not count as passed.
Every test run (calibration and judge) is wrapped in --before-tests and --after-tests, commands
the caller gives to queue test runs on a shared machine.

Records: `calibration.json` per task; per attempt `report.json`, the agent output and the
checkout; `summary.json` in --work per task, agent and model. Exit 0 when every attempt of every
task passed, 1 when any judged attempt did not, 2 on a usage or setup error or when leaked or
errored attempts left a task with fewer than --repeat judged ones.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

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
CLAUDE_TOOLS = ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit", "Bash", "Glob", "Grep", "LS", "WebFetch",
                "WebSearch", "Task", "TodoWrite")
MODEL_NAME = "replay-model"
TEST_TIMEOUT_S = 3600
INSTALL_TIMEOUT_S = 3600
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


def _run(cmd: list[str], cwd: Path, env: dict | None = None, timeout: float = 600,
         log=None) -> subprocess.CompletedProcess:
    """Run *cmd*, output captured (stderr into stdout); a timeout gives return code 124."""
    if log is not None:
        log.write(f"== {subprocess.list2cmdline(cmd)}  (in {cwd})\n")
        log.flush()
    try:
        r = subprocess.run(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired as e:
        raw = e.stdout
        out = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw or "")
        r = subprocess.CompletedProcess(cmd, 124, out + f"\nTIMEOUT after {timeout:.0f} s\n", "")
    if log is not None:
        log.write(f"   exit {r.returncode}\n{(r.stdout or '')[-3000:]}\n")
        log.flush()
    return r


def checkout(repo: Path, sha: str, dest: Path, log=None) -> None:
    """A fresh folder *dest* holding the tree of *repo* at *sha*, as a new git repository with one
    commit: no history of *repo* and no remote. RuntimeError when a git step fails."""
    if dest.exists():
        raise RuntimeError(f"{dest} exists")
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", sha], capture_output=True,
                             timeout=600, creationflags=NO_WINDOW)
    if archive.returncode != 0:
        raise RuntimeError(f"git archive {sha} failed: {archive.stderr.decode('utf-8', 'replace')[-300:]}")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(dest, filter="data")
    env = dict(os.environ, **COMMIT_ENV)
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"],
                ["git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "start"]):
        r = _run(cmd, dest, env, 600, log)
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


def copy_from(repo: Path, sha: str, files: list[str], dest: Path) -> None:
    """Write each of *files* as it is in *repo* at *sha* into *dest*. RuntimeError when one is not
    there."""
    for f in files:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{f}"], capture_output=True, timeout=120,
                           creationflags=NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError(f"{f} is not in {sha}")
        out = dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.stdout)


def _argv(cmd: str) -> list[str]:
    """*cmd* split into arguments as the platform's shell would (no shell runs it)."""
    import shlex
    return [a.strip('"') for a in shlex.split(cmd, posix=os.name != "nt")]


def _shell(cmd: str | None, log=None) -> None:
    if cmd:
        r = subprocess.run(_argv(cmd), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           creationflags=NO_WINDOW)
        if log is not None:
            log.write(f"== {cmd}\n   exit {r.returncode}\n")
            log.flush()


def run_tests(folder: Path, nodes: list[str], env: dict, before: str | None = None, after: str | None = None,
              log=None, timeout: float = TEST_TIMEOUT_S, python: Path | None = None) -> dict[str, str]:
    """{test: "passed" | "failed" | "missing"} for each of *nodes* run in *folder* with its venv.
    A pytest node id or a whole .py test file goes to one pytest run (a file passes when every
    test of it passed and at least one ran); a `.js`/`.mjs` file runs with `node --test
    --test-force-exit`. A test pytest did not report is "missing"; a node id pytest cannot find
    is "missing" and the others are run again without it. *before* and *after* run around the
    test runs. The tests run with *python* (default: the venv of *folder*) and *folder* first on
    PYTHONPATH, so the code they import, in their own process and in the processes they start,
    is the code in *folder*."""
    python = python or venv_python(folder)
    env = dict(env, PYTHONPATH=os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p))
    py_nodes = [n for n in nodes if not n.endswith((".js", ".mjs"))]
    js = [n for n in nodes if n.endswith((".js", ".mjs"))]
    out: dict[str, str] = {}
    _shell(before, log)
    try:
        if py_nodes:
            xml = folder / ".replay-junit.xml"
            ask, seen = list(py_nodes), {}
            for _ in range(3):
                xml.unlink(missing_ok=True)
                r = _run([str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
                          "-o", "junit_family=xunit1", f"--junitxml={xml}", *ask], folder, env, timeout, log)
                seen = _junit_outcomes(xml) if xml.is_file() else {}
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
        _shell(after, log)
    return out


def _junit_outcomes(xml: Path) -> dict[str, str]:
    """{node id: passed | failed} from a pytest junit file written with junit_family=xunit1 (a
    skipped test counts as failed)."""
    out: dict[str, str] = {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        file = (case.get("file") or "").replace("\\", "/")
        cls = (case.get("classname") or "").split(".")[-1]
        node = f"{file}::" + (f"{cls}::" if cls[:1].isupper() else "") + (case.get("name") or "")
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
    """Run the task's judged tests at its parent and merge commits (see the module doc); write and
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
        if not folder.exists():
            checkout(repo, sha, folder, log)
            copy_from(repo, task.merge_sha, task.hidden_test_files, folder)
            make_venv(uv, folder, env, log)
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
    return cal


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


def leak_scan(records: list[Path]) -> list[str]:
    """Every tool call in *records* (agent output files: coder jsonl events, Claude stream-json)
    whose arguments match one of LEAK_MARKS, or a web search (SEARCH_TOOLS) whose query names the
    project (SEARCH_MARK), as `<file>: <tool> <arguments>` (at most 50). The
    arguments of WRITE_TOOLS, the file text the agent writes, are not read; what tools return is
    not read either: the repository's own files may name the hosts."""
    hits: list[str] = []
    for record in records:
        if not record.is_file():
            continue
        for tool, text in _actions(record):
            if tool not in WRITE_TOOLS and any(m.search(text) for m in LEAK_MARKS) \
                    or tool in SEARCH_TOOLS and SEARCH_MARK.search(text):
                hits.append(f"{record.name}: {tool} {text[:200]}")
                if len(hits) >= 50:
                    return hits
    return hits


def agent_env(base: dict, gh_dir: Path) -> dict:
    """*base* without GH_TOKEN and GITHUB_TOKEN and with GH_CONFIG_DIR at the empty *gh_dir*."""
    gh_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in base.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN")}
    env["GH_CONFIG_DIR"] = str(gh_dir)
    return env


def claude_command(claude: str, task_text: str, empty_mcp: Path) -> list[str]:
    """The `claude -p` command of an attempt: stream-json output; safe mode (no CLAUDE.md memory,
    skills, plugins, hooks or MCP servers of the machine) with no hooks and only the MCP servers
    of the empty *empty_mcp*; CLAUDE_TOOLS allowed without asking (dontAsk) but WebFetch on HOSTS
    and `gh`. The run's `system/init` event shows what it loaded (see isolation)."""
    deny = [f"WebFetch(domain:{h})" for h in HOSTS] + ["WebFetch(domain:*.github.com)", "Bash(gh:*)"]
    return [claude, "-p", task_text, "--output-format", "stream-json", "--verbose", "--safe-mode",
            "--settings", json.dumps({"disableAllHooks": True}), "--strict-mcp-config", "--mcp-config",
            str(empty_mcp), "--permission-mode", "dontAsk", "--allowedTools", *CLAUDE_TOOLS,
            "--disallowedTools", *deny]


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


def changed_files(folder: Path) -> list[str]:
    """The files changed, added or removed in *folder* since its one commit (posix paths), the
    venv in .venv/ left out."""
    r = subprocess.run(["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=all", "-z"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                       creationflags=NO_WINDOW)
    out = []
    for entry in (r.stdout or "").split("\0"):
        path = entry[3:].replace(os.sep, "/")
        if len(entry) > 3 and not path.startswith(".venv/"):
            out.append(path)
    return sorted(set(out))


def _is_test(path: str) -> bool:
    return path.startswith(("tests/", "tests-js/"))


def judge(task: Task, cal: dict, result: Path, judge_dir: Path, repo: Path, env: dict, args, log) -> dict:
    """Judge the agent's *result* (see the module doc) on a copy in *judge_dir*; return the report."""
    report: dict = {"pr": task.pr, "checks": {}}
    changed = changed_files(result)
    report["changed"] = changed
    (judge_dir / "diff.patch").write_text(
        subprocess.run(["git", "-C", str(result), "diff", "HEAD"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", creationflags=NO_WINDOW).stdout or "", encoding="utf-8")
    work_copy = judge_dir / "judged"
    vpy = venv_python(result)
    shutil.copytree(result, work_copy, symlinks=True, ignore=shutil.ignore_patterns(".venv"))
    copy_from(repo, task.merge_sha, task.hidden_test_files, work_copy)
    guards = [n for n in cal.get("guards", []) if n not in cal["judged"]]
    ran = run_tests(work_copy, cal["judged"] + guards, env, args.before_tests, args.after_tests, log, python=vpy)
    hidden = {n: ran[n] for n in cal["judged"]}
    bad = {n: o for n, o in hidden.items() if o != "passed"}
    broke = [n for n in guards if ran.get(n) != "passed"]
    report["checks"]["hidden"] = {"pass": bool(hidden) and not bad and not broke, "results": hidden,
                                  "guards": {n: ran[n] for n in guards},
                                  "detail": (f"{len(bad)} of {len(hidden)} judged tests did not pass" if bad or not hidden
                                             else f"{len(broke)} guard test(s) green at the parent now fail" if broke
                                             else "every judged test passes")}

    own_tests = [f for f in changed if _is_test(f) and (result / f).is_file()
                 and (Path(f).name.startswith("test_") and f.endswith(".py") or f.endswith((".test.mjs", ".test.js")))]
    product = [f for f in changed if not _is_test(f)]
    if not own_tests:
        report["checks"]["own"] = {"pass": False, "detail": "the agent changed or added no test file"}
    elif not product:
        report["checks"]["own"] = {"pass": False, "detail": "the agent changed no product file"}
    else:
        reverted = judge_dir / "reverted"
        shutil.copytree(result, reverted, symlinks=True, ignore=shutil.ignore_patterns(".venv"))
        for f in product:
            r = subprocess.run(["git", "-C", str(reverted), "cat-file", "-e", f"HEAD:{f}"], capture_output=True,
                               creationflags=NO_WINDOW)
            if r.returncode == 0:
                _run(["git", "checkout", "HEAD", "--", f], reverted, env, 120, log)
            else:
                (reverted / f).unlink(missing_ok=True)
        own = run_tests(reverted, own_tests, env, args.before_tests, args.after_tests, log, python=vpy)
        failing = [t for t, o in own.items() if o != "passed"]
        report["checks"]["own"] = {"pass": bool(failing), "tests": own_tests, "results": own,
                                   "detail": f"{len(failing)} of {len(own_tests)} of its test files fail without its "
                                             "product change" if failing else
                                             "its test files pass without its product change"}

    exits = lint(work_copy, vpy, env, log)
    before = cal.get("parent_lint", {})
    judged = {k: v for k, v in exits.items() if before.get(k, 0) == 0}
    report["checks"]["lint"] = {"pass": all(v == 0 for v in judged.values()), "exits": exits,
                                "not_judged": sorted(set(exits) - set(judged)),
                                "detail": ", ".join(f"{k} exit {v}" for k, v in judged.items())
                                + "".join(f"; {k} not judged (red at the parent)" for k in sorted(set(exits) - set(judged)))}

    brief = (f"# Review brief: replay of pull request {task.pr}\n\nThe task the agent was given:\n\n{task.text}\n\n"
             "The agent's change is in diff.patch. Report correctness and requirement defects only, not style. "
             "End with one line: `VERDICT: CLEAN` when you find none, else `VERDICT: DEFECTS`.\n")
    (judge_dir / "review-brief.md").write_text(brief, encoding="utf-8")
    if args.review_cmd:
        r = subprocess.run(_argv(args.review_cmd), cwd=str(judge_dir), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(env, REVIEW_DIR=str(judge_dir)), creationflags=NO_WINDOW)
        (judge_dir / "review.txt").write_text((r.stdout or "") + (r.stderr or ""), encoding="utf-8")
        report["checks"]["review"] = {"pass": r.returncode == 0,
                                      "detail": "the reviewer found no defect" if r.returncode == 0
                                      else f"the reviewer found defects (exit {r.returncode}; see review.txt)"}
    else:
        report["checks"]["review"] = {"pass": None, "detail": "REVIEW OWED: no --review-cmd"}
    checks = report["checks"]
    report["review_owed"] = checks["review"]["pass"] is None
    report["pass"] = all(c["pass"] for c in checks.values() if c["pass"] is not None) and not report["review_owed"]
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


def one_attempt(task: Task, cal: dict, k: int, work: Path, args, base_env: dict, log) -> dict:
    """One attempt of *task* in work/<pr>/run-<k> (see the module doc). Returns its result."""
    run_dir = work / str(task.pr) / f"run-{k}"
    run_dir.mkdir(parents=True)
    folder = run_dir / "checkout"
    checkout(args.repo, task.parent_sha, folder, log)
    make_venv(args.uv, folder, base_env, log)
    env = _agent_path(agent_env(base_env, run_dir / "gh-empty"), folder)
    (run_dir / "task.md").write_text(task.text, encoding="utf-8")
    start = time.monotonic()
    if args.agent == "coder":
        env = dict(env, LOCALM_HOME=str(work / "home"))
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
            _kill(proc.pid)
            code = 124
    took = time.monotonic() - start
    if args.agent == "coder":
        _run([sys.executable, "-m", "localm", "stop", "--all"], run_dir, env, 120, log)
    leaks = leak_scan([run_dir / out_name])
    result = {"pr": task.pr, "run": k, "agent": args.agent, "agent_exit": code, "seconds": round(took)}
    if args.agent == "claude":
        result["isolation"] = isolation(run_dir / out_name)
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


def _kill(pid: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _headless import kill_tree
    kill_tree(pid)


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
    ap.add_argument("--calibrate-only", action="store_true")
    args = ap.parse_args(argv)
    if args.agent == "coder" and not args.calibrate_only and not (args.model_file and args.model_file.is_file()):
        print("usage: --agent coder needs --model-file <an existing file>", file=sys.stderr)
        return 2
    if args.agent == "claude" and not args.calibrate_only and not args.claude_cmd:
        print("usage: --agent claude needs --claude-cmd <path to claude>", file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("usage: --repeat must be at least 1", file=sys.stderr)
        return 2
    args.repo, work = args.repo.resolve(), args.work.resolve()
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
            _coder_home(work / "home", args.mode)
            env = dict(base_env, LOCALM_HOME=str(work / "home"))
            for cmd in (["plugin", "install", "coder"], ["add", str(args.model_file.resolve()), "--name", MODEL_NAME]):
                if _run([sys.executable, "-m", "localm", *cmd], work, env, 900, log).returncode != 0:
                    print(f"replay setup failed at: localm {cmd[0]} (see steps.log)", file=sys.stderr)
                    return 2
        for task in tasks:
            try:
                cal = calibrate(task, args.repo, work, args.uv, base_env, args.before_tests, args.after_tests, log)
            except (RuntimeError, OSError) as e:
                summary["tasks"][task.pr] = {"error": f"calibration: {e}"}
                errors += 1
                continue
            print(f"pr {task.pr}: calibration judges {len(cal['judged'])} test(s), dropped {len(cal['dropped'])}")
            entry: dict = {"judged_tests": len(cal["judged"]), "dropped": cal["dropped"], "runs": []}
            summary["tasks"][task.pr] = entry
            if args.calibrate_only:
                continue
            if not cal["judged"]:
                entry["error"] = "no judged test survived calibration"
                errors += 1
                continue
            k = 0
            while sum(1 for r in entry["runs"] if "leaked" not in r and "error" not in r) < args.repeat:
                if sum(1 for r in entry["runs"] if "leaked" in r) > args.max_leaked:
                    break
                k += 1
                try:
                    r = one_attempt(task, cal, k, work, args, base_env, log)
                except (RuntimeError, OSError) as e:
                    r = {"pr": task.pr, "run": k, "error": str(e), "pass": False}
                entry["runs"].append(r)
                state = ("LEAKED" if "leaked" in r else "ERROR" if "error" in r
                         else "REVIEW OWED" if r.get("review_owed") else "PASS" if r["pass"] else "FAIL")
                print(f"pr {task.pr} run {k}: {state}")
                if "error" in r:
                    break
            judged = [r for r in entry["runs"] if "leaked" not in r and "error" not in r]
            entry.update({"judged": len(judged), "passed": sum(1 for r in judged if r["pass"]),
                          "review_owed": sum(1 for r in judged if r.get("review_owed")),
                          "failed": sum(1 for r in judged if not r["pass"] and not r.get("review_owed")),
                          "leaked": sum(1 for r in entry["runs"] if "leaked" in r)})
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.calibrate_only:
        return 2 if errors else 0
    incomplete = errors or any(e.get("judged", 0) < args.repeat or e.get("review_owed", 0)
                               for e in summary["tasks"].values())
    failed = any(e.get("failed", 0) for e in summary["tasks"].values())
    print(f"replay: summary {work / 'summary.json'}")
    return 1 if failed else 2 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
