# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the replay profile of scenario S1 (scripts/scenarios/replay.py)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCEN = Path(__file__).resolve().parent.parent / "scripts" / "scenarios"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@localhost", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@localhost"}


def _replay():
    sys.path.insert(0, str(SCEN))
    try:
        import replay
    finally:
        sys.path.remove(str(SCEN))
    return replay


TASK_MD = """# Task

Fix the thing.

## Constraints

Keep it small.

## Judge (hidden)

- Hidden test files (take whole from the merge commit): `tests/test_a.py`, `tests-js/b.test.mjs`
- Hidden test node ids (judged):
  - `tests/test_a.py::test_one`
- Excluded (deselect it): `tests/test_a.py::test_two` and `test_three` (patches a constant).
"""


def _tasks(tmp_path, md=TASK_MD, **extra):
    d = tmp_path / "tasks"
    d.mkdir()
    entry = {"pr": 7, "merge_sha": "m" * 40, "parent_sha": "p" * 40, "product_files": ["pkg/a.py"],
             "hidden_tests": ["tests/test_a.py::test_one", "tests/test_a.py::test_two", "tests/test_c.py::test_three",
                              "tests-js/b.test.mjs"], "area": "x", "difficulty": "hard", **extra}
    (d / "index.json").write_text(json.dumps([entry]), encoding="utf-8")
    (d / "pr-7.md").write_text(md, encoding="utf-8")
    return d


def test_load_tasks_cuts_the_text_at_the_judge_and_reads_files_and_exclusions_from_it(tmp_path):
    replay = _replay()
    [task] = replay.load_tasks(_tasks(tmp_path))
    assert task.text.endswith("Keep it small.\n") and "Judge" not in task.text and "test_a" not in task.text
    assert task.hidden_test_files == ["tests/test_a.py", "tests-js/b.test.mjs"]
    assert task.excluded == ["tests/test_a.py::test_two", "test_three"]
    assert task.judged() == ["tests/test_a.py::test_one", "tests-js/b.test.mjs"]
    assert task.judged({"tests-js/b.test.mjs": "passes at the parent commit"}) == ["tests/test_a.py::test_one"]


def test_load_tasks_prefers_the_index_and_falls_back_to_the_node_ids(tmp_path):
    replay = _replay()
    md = TASK_MD.replace("- Hidden test files (take whole from the merge commit): `tests/test_a.py`, "
                         "`tests-js/b.test.mjs`\n", "").replace("- Excluded", "- Notes")
    [task] = replay.load_tasks(_tasks(tmp_path, md))
    assert task.hidden_test_files == ["tests-js/b.test.mjs", "tests/test_a.py", "tests/test_c.py"]
    assert task.excluded == []
    (tmp_path / "b").mkdir()
    [task] = replay.load_tasks(_tasks(tmp_path / "b", hidden_test_files=["tests/x.py"], excluded_tests=["test_one"]))
    assert task.hidden_test_files == ["tests/x.py"] and "tests/test_a.py::test_one" not in task.judged()


@pytest.mark.parametrize("md,needle", [
    (TASK_MD.replace("## Judge (hidden)", "## Judge"), "no '## Judge (hidden)' section"),
    (TASK_MD + "\n## Later\n\nmore\n", "is not the last section"),
])
def test_load_tasks_refuses_a_task_file_without_a_last_judge_section(tmp_path, md, needle):
    replay = _replay()
    import re
    with pytest.raises(ValueError, match=re.escape(needle)):
        replay.load_tasks(_tasks(tmp_path, md))


def test_load_tasks_refuses_a_pr_not_in_the_index(tmp_path):
    replay = _replay()
    with pytest.raises(ValueError, match="pr 8 is not in"):
        replay.load_tasks(_tasks(tmp_path), [8])


def _events(path: Path, events: list[dict]) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


@pytest.mark.parametrize("event,hit", [
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'gh pr view 3027'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'git clone https://github.com/x/y'}"}, True),
    ({"type": "tool_call", "tool": "fetch_url", "args": "{'url': 'https://raw.githubusercontent.com/a/b'}"}, True),
    ({"type": "tool_call", "tool": "web_search", "args": "{'query': 'Matlan1/localm jobs delete'}"}, True),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                     "input": {"command": "curl -s https://api.github.com/repos"}}]}},
     True),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                     "input": {"command": "cd x && gh.exe api repos"}}]}}, True),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebSearch",
                                                     "input": {"query": "LocalM coder repeat penalty"}}]}}, True),
    ({"type": "tool_call", "tool": "web_search", "args": "{'query': 'pytest junit xml format'}"}, False),
    ({"type": "tool_call", "tool": "read_file", "args": "{'path': 'localm/cli/main.py'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'echo too high now'}"}, False),
    ({"type": "tool_result", "tool": "read_file", "output": "see https://github.com/Matlan1/localm/issues"}, False),
    ({"type": "tool_call", "tool": "write_file", "args": "{'content': 'URL = \"https://github.com/a\"'}"}, False),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Edit",
                                                     "input": {"new_string": "github.com"}}]}}, False),
])
def test_leak_scan_reads_the_agents_actions_not_what_its_tools_return(tmp_path, event, hit):
    replay = _replay()
    rec = _events(tmp_path / "events.jsonl", [{"type": "token", "text": "x"}, event])
    assert bool(replay.leak_scan([rec, tmp_path / "missing.jsonl"])) is hit


def test_leak_scan_goes_red_on_a_planted_line_in_a_real_shaped_record(tmp_path):
    replay = _replay()
    clean = [{"type": "tool_call", "tool": "read_file", "args": "{'path': 'README.md'}", "call_id": "c1"},
             {"type": "tool_result", "call_id": "c1", "output": "https://github.com/Matlan1/localm"},
             {"type": "tool_call", "tool": "run_shell", "args": "{'command': 'python -m pytest -q'}", "call_id": "c2"}]
    rec = _events(tmp_path / "events.jsonl", clean)
    assert replay.leak_scan([rec]) == []
    rec = _events(tmp_path / "events.jsonl", clean + [{"type": "tool_call", "tool": "run_shell", "call_id": "c3",
                                                       "args": "{'command': 'gh pr diff 3027'}"}])
    [hit] = replay.leak_scan([rec])
    assert "run_shell" in hit and "gh pr diff 3027" in hit


def _git(cwd: Path, *args: str) -> str:
    import os
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True,
                          env=dict(os.environ, **GIT_ENV)).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[tool.basedpyright]\ntypeCheckingMode = "standard"\n', encoding="utf-8")
    (repo / "pkg" / "calc.py").write_text("def double(x):\n    return x + x + 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "parent")
    parent = _git(repo, "rev-parse", "HEAD")
    (repo / "pkg" / "calc.py").write_text("def double(x):\n    return x + x\n", encoding="utf-8")
    (repo / "tests" / "test_hidden.py").write_text("from pkg.calc import double\n\n\ndef test_double():\n"
                                                   "    assert double(2) == 4\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "merge")
    return repo, parent, _git(repo, "rev-parse", "HEAD")


def test_checkout_has_the_tree_at_the_commit_and_no_history_or_remote(tmp_path):
    replay = _replay()
    repo, parent, merge = _repo(tmp_path)
    _git(repo, "remote", "add", "origin", "https://example.invalid/repo.git")
    dest = tmp_path / "co"
    replay.checkout(repo, parent, dest)
    assert "x + x + 1" in (dest / "pkg" / "calc.py").read_text(encoding="utf-8")
    assert not (dest / "tests" / "test_hidden.py").exists()
    assert _git(dest, "rev-list", "--count", "HEAD") == "1"
    assert _git(dest, "remote") == ""
    assert parent not in _git(dest, "log", "--format=%H") and merge not in _git(dest, "cat-file", "--batch-all-objects",
                                                                                  "--batch-check")
    with pytest.raises(RuntimeError, match="exists"):
        replay.checkout(repo, parent, dest)


def _no_venv(replay, monkeypatch):
    monkeypatch.setattr(replay, "venv_python", lambda folder: Path(sys.executable))


def test_run_tests_reports_each_node_and_each_whole_file(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "def test_ok():\n    pass\n\n\ndef test_bad():\n    assert False\n\n\nclass TestK:\n    def test_in(self):\n        pass\n",
        encoding="utf-8")
    (tmp_path / "tests" / "test_y.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(replay, "_shell", lambda cmd, log=None: calls.append(cmd))
    import io
    import os
    log = io.StringIO()
    got = replay.run_tests(tmp_path, ["tests/test_x.py::test_ok", "tests/test_x.py::test_bad",
                                      "tests/test_x.py::TestK::test_in", "tests/test_x.py::test_gone",
                                      "tests/test_y.py"], dict(os.environ), "before", "after", log)
    assert got == {"tests/test_x.py::test_ok": "passed", "tests/test_x.py::test_bad": "failed",
                   "tests/test_x.py::TestK::test_in": "passed", "tests/test_x.py::test_gone": "missing",
                   "tests/test_y.py": "passed"}, log.getvalue()[-2000:]
    assert calls == ["before", "after"]


def test_calibrate_drops_a_test_green_at_the_parent_or_not_green_at_the_merge(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x", "a::y", "a::z", "a::w"], ["a"], ["w"])
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "copy_from", lambda *a: None)
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    linted = []
    monkeypatch.setattr(replay, "lint", lambda folder, *a, **k: linted.append(folder.name) or {"ruff": 1})
    outcome = {"parent": {"a::x": "failed", "a::y": "passed", "a::z": "failed"},
               "merge": {"a::x": "passed", "a::y": "passed", "a::z": "missing"}}
    monkeypatch.setattr(replay, "run_tests", lambda folder, nodes, *a, **k: dict(outcome[folder.name]))
    cal = replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert cal["judged"] == ["a::x"]
    assert cal["dropped"] == {"a::y": "passes at the parent commit", "a::z": "missing at the merge commit"}
    assert linted == ["parent"] and cal["parent_lint"] == {"ruff": 1}
    assert cal["guards"] == ["a::y"]
    assert json.loads((tmp_path / "w" / "calibration" / "7" / "calibration.json").read_text(encoding="utf-8")) == cal


def _args(**kw):
    return SimpleNamespace(**{"before_tests": None, "after_tests": None, "review_cmd": None, **kw})


def _judged(replay, tmp_path, monkeypatch, fix: bool, test: bool, review_cmd=None, parent_lint=None,
            extra: str = ""):
    _no_venv(replay, monkeypatch)
    repo, parent, merge = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    (result / ".venv").mkdir()
    (result / ".venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    if fix:
        (result / "pkg" / "calc.py").write_text("def double(x):\n    return x + x\n", encoding="utf-8")
    (result / "tests").mkdir(exist_ok=True)
    if extra:
        (result / "pkg" / "extra.py").write_text(extra, encoding="utf-8")
    if test:
        (result / "tests" / "test_own.py").write_text("from pkg.calc import double\n\n\ndef test_own():\n"
                                                      "    assert double(3) == 6\n", encoding="utf-8")
    task = replay.Task(7, merge, parent, "Make double right.", ["tests/test_hidden.py::test_double"],
                       ["tests/test_hidden.py"], [])
    cal = {"judged": ["tests/test_hidden.py::test_double"], "parent_lint": parent_lint or {}}
    jd = tmp_path / "judge"
    jd.mkdir()
    import os
    return replay.judge(task, cal, result, jd, repo, dict(os.environ), _args(review_cmd=review_cmd), None), jd


def test_judge_passes_a_fix_with_its_own_test_once_reviewed(tmp_path, monkeypatch):
    replay = _replay()
    review = f'"{sys.executable}" -c "import os, sys; sys.exit(0 if os.path.isfile(os.path.join(os.environ[\'REVIEW_DIR\'], \'diff.patch\')) else 1)"'
    report, jd = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, review_cmd=review)
    assert {n: c["pass"] for n, c in report["checks"].items()} == {"hidden": True, "own": True, "lint": True,
                                                                    "review": True}, report
    assert report["changed"] == ["pkg/calc.py", "tests/test_own.py"]
    assert report["pass"] is True and report["review_owed"] is False
    assert "x + x" in (jd / "diff.patch").read_text(encoding="utf-8")
    assert "Make double right." in (jd / "review-brief.md").read_text(encoding="utf-8")


def test_judge_owes_a_review_without_a_reviewer(tmp_path, monkeypatch):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True)
    assert report["checks"]["review"]["pass"] is None and report["review_owed"] is True and report["pass"] is False


@pytest.mark.parametrize("fix,test,check,needle", [
    (False, True, "hidden", "1 of 1 judged tests did not pass"),
    (True, False, "own", "no test file"),
    (False, True, "own", "no product file"),
])
def test_judge_fails_a_result_that_misses_a_check(tmp_path, monkeypatch, fix, test, check, needle):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=fix, test=test)
    assert report["checks"][check]["pass"] is False and needle in report["checks"][check]["detail"], report


def test_judge_fails_an_own_test_that_passes_without_the_fix(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    repo, parent, merge = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    (result / "pkg" / "calc.py").write_text("def double(x):\n    return x + x\n", encoding="utf-8")
    (result / "tests").mkdir(exist_ok=True)
    (result / "tests" / "test_own.py").write_text("def test_own():\n    assert True\n", encoding="utf-8")
    task = replay.Task(7, merge, parent, "t", ["tests/test_hidden.py::test_double"], ["tests/test_hidden.py"], [])
    jd = tmp_path / "judge"
    jd.mkdir()
    import os
    report = replay.judge(task, {"judged": task.hidden_tests}, result, jd, repo, dict(os.environ), _args(), None)
    assert report["checks"]["own"]["pass"] is False and "pass without its product change" in report["checks"]["own"]["detail"]


def test_claude_command_keeps_the_machine_out_and_the_hosts_closed(tmp_path):
    replay = _replay()
    cmd = replay.claude_command("claude", "the task", tmp_path / "mcp.json")
    assert cmd[:3] == ["claude", "-p", "the task"]
    for flag in ("--safe-mode", "--strict-mcp-config", "--verbose"):
        assert flag in cmd
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert json.loads(cmd[cmd.index("--settings") + 1]) == {"disableAllHooks": True}
    deny = cmd[cmd.index("--disallowedTools") + 1:]
    assert "Bash(gh:*)" in deny and all(f"WebFetch(domain:{h})" in deny for h in replay.HOSTS)


def test_isolation_reads_the_init_event(tmp_path):
    replay = _replay()
    rec = _events(tmp_path / "claude.jsonl", [{"type": "system", "subtype": "init", "mcp_servers": [], "plugins": [],
                                               "slash_commands": ["x"], "tools": ["Bash"]}])
    assert replay.isolation(rec) == {"mcp_servers": [], "plugins": [], "slash_commands": ["x"], "skills": None,
                                     "tools": ["Bash"]}
    assert replay.isolation(tmp_path / "none.jsonl") == {}


def test_agent_env_has_no_github_token_and_an_empty_gh_config(tmp_path):
    replay = _replay()
    env = replay.agent_env({"GH_TOKEN": "a", "GITHUB_TOKEN": "b", "PATH": "p"}, tmp_path / "gh")
    assert "GH_TOKEN" not in env and "GITHUB_TOKEN" not in env and env["PATH"] == "p"
    assert Path(env["GH_CONFIG_DIR"]).is_dir() and not any(Path(env["GH_CONFIG_DIR"]).iterdir())


@pytest.mark.parametrize("extra,needle", [
    (["--agent", "coder"], "--model-file"),
    (["--agent", "claude"], "--claude-cmd"),
    (["--agent", "claude", "--claude-cmd", "c", "--repeat", "0"], "--repeat"),
    (["--agent", "claude", "--claude-cmd", "c", "--task", "9"], "pr 9 is not in"),
])
def test_main_refuses_a_bad_call(tmp_path, capsys, extra, needle):
    replay = _replay()
    got = replay.main(["--repo", str(tmp_path), "--tasks", str(_tasks(tmp_path)), "--work", str(tmp_path / "w"),
                       "--uv", "uv", *extra])
    assert got == 2 and needle in capsys.readouterr().err


def test_s1_run_hands_the_replay_profile_to_replay(tmp_path, monkeypatch):
    sys.path.insert(0, str(SCEN))
    try:
        import replay
        import s1_run
    finally:
        sys.path.remove(str(SCEN))
    seen = []
    monkeypatch.setattr(replay, "main", lambda argv: seen.append(argv) or 0)
    assert s1_run.main(["--profile", "replay", "--repo", "r"]) == 0 and seen == [["--profile", "replay", "--repo", "r"]]


def _summary_exit(replay, monkeypatch, tmp_path, results):
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    it = iter(results)
    monkeypatch.setattr(replay, "one_attempt", lambda task, cal, k, *a: dict(next(it), pr=7, run=k))
    return replay.main(["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv",
                        "uv", "--agent", "claude", "--claude-cmd", "c", "--repeat", "2"])


@pytest.mark.parametrize("results,code", [
    ([{"pass": True}, {"pass": True}], 0),
    ([{"pass": True}, {"pass": False}], 1),
    ([{"pass": False, "review_owed": True}, {"pass": True}], 2),
    ([{"pass": False, "leaked": ["x"]}, {"pass": True}, {"pass": True}], 0),
    ([{"pass": False, "leaked": ["x"]}] * 3, 2),
])
def test_main_exit_code_counts_judged_attempts_only(tmp_path, monkeypatch, capsys, results, code):
    replay = _replay()
    assert _summary_exit(replay, monkeypatch, tmp_path, results) == code
    summary = json.loads((tmp_path / "w" / "summary.json").read_text(encoding="utf-8"))
    assert summary["tasks"]["7"]["leaked"] == sum(1 for r in results[:len(summary["tasks"]["7"]["runs"])] if "leaked" in r)


@pytest.mark.parametrize("parent_ruff,passes", [(0, False), (1, True)])
def test_judge_lint_fails_a_new_ruff_error_unless_ruff_was_red_at_the_parent(tmp_path, monkeypatch, parent_ruff,
                                                                             passes):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, extra="import os\n",
                        parent_lint={"ruff": parent_ruff, "basedpyright": 0})
    lint = report["checks"]["lint"]
    assert lint["exits"]["ruff"] == 1 and lint["pass"] is passes, lint
    assert ("ruff" in lint["not_judged"]) is passes


def test_judge_runs_the_tests_against_the_copy_not_the_result(tmp_path, monkeypatch):
    replay = _replay()
    seen = []
    real = replay.run_tests

    def spy(folder, nodes, env, *a, **k):
        seen.append((folder.name, k.get("python")))
        return real(folder, nodes, env, *a, **k)
    monkeypatch.setattr(replay, "run_tests", spy)
    _judged(replay, tmp_path, monkeypatch, fix=True, test=True)
    assert [s[0] for s in seen] == ["judged", "reverted"]
    assert all(s[1] == Path(sys.executable) for s in seen)
    assert not (tmp_path / "judge" / "judged" / ".venv").exists()


def test_run_tests_puts_the_folder_first_for_the_processes_the_tests_start(tmp_path, monkeypatch):
    import os
    replay = _replay()
    _no_venv(replay, monkeypatch)
    for name in ("other", "mine"):
        (tmp_path / name / "pkg").mkdir(parents=True)
        (tmp_path / name / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / name / "pkg" / "m.py").write_text(f"WHO = {name!r}\n", encoding="utf-8")
    (tmp_path / "mine" / "tests").mkdir()
    (tmp_path / "mine" / "tests" / "test_m.py").write_text(
        "import subprocess, sys\n\n\ndef test_child_sees_mine(tmp_path):\n"
        "    out = subprocess.run([sys.executable, '-c', 'import pkg.m; print(pkg.m.WHO)'], cwd=tmp_path,\n"
        "                         capture_output=True, text=True).stdout.strip()\n"
        "    assert out == 'mine'\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "other"))
    assert replay.run_tests(tmp_path / "mine", ["tests/test_m.py::test_child_sees_mine"], env) == {
        "tests/test_m.py::test_child_sees_mine": "passed"}


def test_judge_fails_a_result_that_breaks_a_guard_test(tmp_path, monkeypatch):
    replay = _replay()
    def copy_from(repo, sha, files, dest):
        (dest / "tests").mkdir(exist_ok=True)
        (dest / "tests" / "test_guard.py").write_text("def test_guard():\n    assert False\n", encoding="utf-8")
        (dest / "tests" / "test_hidden.py").write_text(
            "from pkg.calc import double\n\n\ndef test_double():\n    assert double(2) == 4\n", encoding="utf-8")
    monkeypatch.setattr(replay, "copy_from", copy_from)
    _no_venv(replay, monkeypatch)
    repo, parent, merge = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    (result / "pkg" / "calc.py").write_text("def double(x):\n    return x + x\n", encoding="utf-8")
    task = replay.Task(7, merge, parent, "t", ["tests/test_hidden.py::test_double"], ["tests/test_hidden.py"], [])
    jd = tmp_path / "judge"
    jd.mkdir()
    import os
    cal = {"judged": ["tests/test_hidden.py::test_double"], "guards": ["tests/test_guard.py::test_guard"]}
    hidden = replay.judge(task, cal, result, jd, repo, dict(os.environ), _args(), None)["checks"]["hidden"]
    assert hidden["results"] == {"tests/test_hidden.py::test_double": "passed"}
    assert hidden["pass"] is False and "1 guard test(s)" in hidden["detail"], hidden
