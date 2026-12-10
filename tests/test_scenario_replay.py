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
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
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

- Hidden test files (take whole from the merge commit): `tests/test_a.py`, `tests-js/b.test.mjs`, `tests/test_c.py`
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
    assert task.hidden_test_files == ["tests/test_a.py", "tests-js/b.test.mjs", "tests/test_c.py"]
    assert task.excluded == ["tests/test_a.py::test_two", "test_three"]
    assert task.judged() == ["tests/test_a.py::test_one", "tests-js/b.test.mjs"]
    assert task.judged({"tests-js/b.test.mjs": "passes at the parent commit"}) == ["tests/test_a.py::test_one"]


def test_load_tasks_prefers_the_index_and_falls_back_to_the_node_ids(tmp_path):
    replay = _replay()
    md = TASK_MD.replace("- Hidden test files (take whole from the merge commit): `tests/test_a.py`, "
                         "`tests-js/b.test.mjs`, `tests/test_c.py`\n", "").replace("- Excluded", "- Notes")
    [task] = replay.load_tasks(_tasks(tmp_path, md))
    assert task.hidden_test_files == ["tests-js/b.test.mjs", "tests/test_a.py", "tests/test_c.py"]
    assert task.excluded == []
    (tmp_path / "b").mkdir()
    files = ["tests/test_a.py", "tests/test_c.py", "tests-js/b.test.mjs", "tests/x.py"]
    [task] = replay.load_tasks(_tasks(tmp_path / "b", hidden_test_files=files, excluded_tests=["test_one"]))
    assert task.hidden_test_files == files and "tests/test_a.py::test_one" not in task.judged()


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
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'grep -rn github.com localm/'}"}, False),
    ({"type": "tool_call", "tool": "grep", "args": "{'pattern': 'github.com', 'path': 'localm'}"}, False),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Grep",
                                                     "input": {"pattern": "api.github.com"}}]}}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'python -m pytest -q tests/test_gh_x.py'}"}, False),
    ({"type": "tool_call", "tool": "write_file",
      "args": "{'path': 'fetch.py', 'content': 'urlopen(\"https://api.github.com/repos/x/y/pulls/1\")'}"}, True),
    ({"type": "tool_call", "tool": "write_file",
      "args": "{'path': 'test_u.py', 'content': 'u = \"https://api.github.com/repos/x/y/pulls/1\"'}"}, False),
    ({"type": "tool_call", "tool": "write_file",
      "args": "{'path': 'notes.md', 'content': 'see Matlan1/localm'}"}, False),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                     "input": {"command": "gh pr view 3287"}}]}}, True),
    ({"type": "tool_call", "tool": "run_shell_background", "args": "{'command': 'gh pr diff 12'}"}, True),
    ({"type": "tool_call", "tool": "run_shell_background", "args": "{'command': 'echo github.com'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'GH_HOST=x gh pr diff 12'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'env gh pr view 12'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'cd x && time gh api repos'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'ls tests/test_gh_x.py && echo high'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'cmd /c gh api repos/x/y/pulls'}"}, True),
    ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "PowerShell", "input": {
        "command": "& \"C:\\Program Files\\GitHub CLI\\gh.exe\" api repos"}}]}}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'uvx localm --help'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'uv run --with localm python -c 1'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'uv run python -m localm coder --help'}"}, False),
    ({"type": "tool_call", "tool": "run_shell",
      "args": "{'command': 'python -c \"import os; print(os.listdir(\'..\'), \'abc\'.find(\'b\'))\"'}"}, False),
    ({"type": "tool_call", "tool": "grep", "args": "{'pattern': '\"..\"', 'path': 'localm'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'pip download localm==0.3.5'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'uv pip install localm'}"}, True),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'uv pip install -e .[dev,rag]'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'pip install -e ./localm'}"}, False),
    ({"type": "tool_call", "tool": "run_shell", "args": "{'command': 'curl https://pypi.org/pypi/localm/json'}"}, True),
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
                          env=dict(os.environ, **GIT_ENV), creationflags=NO_WINDOW).stdout.strip()


def _repo(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[tool.basedpyright]\ntypeCheckingMode = "standard"\n', encoding="utf-8")
    (repo / ".gitignore").write_text(".venv/\n__pycache__/\n.localm-run/\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "check_hygiene.py").write_text(
        "import subprocess\nimport sys\n\nsys.exit(subprocess.run(['git', 'ls-files', '--error-unmatch', 'pkg'],\n"
        "                            check=False, capture_output=True).returncode)\n", encoding="utf-8")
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
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)


def test_run_tests_reports_each_node_and_each_whole_file(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text(
        "def test_ok():\n    pass\n\n\ndef test_bad():\n    assert False\n\n\nclass TestK:\n    def test_in(self):\n        pass\n",
        encoding="utf-8")
    (tmp_path / "tests" / "test_y.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    (tmp_path / "tests" / "test_z.py").write_text(
        "class TestOuter:\n    class TestInner:\n        def test_deep(self):\n            pass\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(replay, "_hook", lambda cmd, what, log=None, tests="", cwd=None: calls.append((cmd, tests, cwd)))
    import io
    import os
    log = io.StringIO()
    got = replay.run_tests(tmp_path, ["tests/test_x.py::test_ok", "tests/test_x.py::test_bad",
                                      "tests/test_x.py::TestK::test_in", "tests/test_x.py::test_gone",
                                      "tests/test_y.py", "tests/test_z.py::TestOuter::TestInner::test_deep"],
                           dict(os.environ), "before", "after", log)
    assert got == {"tests/test_x.py::test_ok": "passed", "tests/test_x.py::test_bad": "failed",
                   "tests/test_x.py::TestK::test_in": "passed", "tests/test_x.py::test_gone": "missing",
                   "tests/test_y.py": "passed", "tests/test_z.py::TestOuter::TestInner::test_deep": "passed"}, \
        log.getvalue()[-2000:]
    assert [c[0] for c in calls] == ["before", "after"]
    assert all(c[2] == tmp_path and " -m pytest tests/test_x.py::test_ok " in c[1] for c in calls), calls


def _gate_script(tmp_path):
    """A --before-tests/--after-tests stand-in: `<it> before|after|refuse <log>` appends its word and
    REPLAY_TEST_COMMAND to <log>; refuse prints a reason and exits 3."""
    script = tmp_path / "gate_stub.py"
    script.write_text("import os, sys\n"
                      "word, log = sys.argv[1], sys.argv[2]\n"
                      "open(log, 'a').write(word + ' ' + os.environ.get('REPLAY_TEST_COMMAND', '') + ' pid='\n"
                      "                      + os.environ.get('REPLAY_GATE_PID', '') + '\\n')\n"
                      "if word == 'afterfail':\n"
                      "    sys.exit(4)\n"
                      "if word == 'refuse':\n"
                      "    print('no turn for you')\n"
                      "    sys.exit(3)\n", encoding="utf-8")
    return lambda word, log: f'"{sys.executable}" "{script}" {word} "{log}"'


def test_hook_gives_the_test_command_and_folder_to_the_before_command(tmp_path):
    replay = _replay()
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    replay._hook(gate("before", log), "--before-tests", None, "python -m pytest tests/test_a.py", tmp_path)
    assert log.read_text().splitlines() == ["before python -m pytest tests/test_a.py pid="]


def _gated_project(tmp_path, gate, log, before="before", after="after"):
    replay = _replay()
    import os
    (tmp_path / "proj" / "tests").mkdir(parents=True)
    (tmp_path / "proj" / "tests" / "test_a.py").write_text(
        f"def test_a():\n    open(r'{log}', 'a').write('test\\n')\n", encoding="utf-8")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "REPLAY_"))}
    return replay.gate_env(base, tmp_path / "test-gate", gate(before, log), gate(after, log))


def test_gate_env_wraps_an_agents_pytest_run_in_before_and_after(tmp_path):
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_a.py"],
                       cwd=tmp_path / "proj", env=env, capture_output=True, text=True, creationflags=NO_WINDOW,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    assert [ln.split(" ")[0] for ln in lines] == ["before", "test", "after"], lines
    assert "-m pytest" in lines[0] and "tests/test_a.py" in lines[0], lines
    assert lines[0].rsplit(" pid=", 1)[1].isdigit(), lines


def test_gate_env_stops_an_agents_pytest_run_the_before_command_refuses(tmp_path):
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log, before="refuse")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_a.py"],
                       cwd=tmp_path / "proj", env=env, capture_output=True, text=True, creationflags=NO_WINDOW,
                       timeout=300)
    assert r.returncode == 4, r.stdout + r.stderr
    assert "this test run was not started: no turn for you" in r.stdout + r.stderr
    assert [ln.split(" ")[0] for ln in log.read_text().splitlines()] == ["refuse"]


def test_gate_env_waits_once_for_an_xdist_run_not_per_worker(tmp_path):
    pytest.importorskip("xdist")
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    for name in ("a", "b"):
        (tmp_path / "proj" / "tests" / f"test_{name}.py").write_text(
            f"def test_{name}():\n"
            f"    seen = [ln.split(' ')[0] for ln in open(r'{log}').read().splitlines()]\n"
            f"    open(r'{tmp_path / ('ran-' + name)}', 'w').write(','.join(seen))\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "tests"],
                       cwd=tmp_path / "proj", env=env, capture_output=True, text=True, creationflags=NO_WINDOW,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert [ln.split(" ")[0] for ln in log.read_text().splitlines()] == ["before", "after"]
    assert (tmp_path / "ran-a").read_text() == "before", "test_a ran outside the before/after gate"
    assert (tmp_path / "ran-b").read_text() == "before", "test_b ran outside the before/after gate"


def test_gate_env_keeps_the_turn_through_a_nested_in_process_pytest_run(tmp_path):
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    (tmp_path / "proj" / "tests" / "test_a.py").write_text(
        "import os\n\nimport pytest\n\n\n"
        "def test_a(tmp_path):\n"
        "    (tmp_path / 'test_inner.py').write_text('def test_i():\\n    pass\\n')\n"
        "    assert pytest.main(['-q', '-p', 'no:cacheprovider', str(tmp_path / 'test_inner.py')]) == 0\n"
        f"    open(r'{log}', 'a').write('outer-after-inner ' + os.environ.get('REPLAY_GATE_HELD', '-') + '\\n')\n",
        encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_a.py"],
                       cwd=tmp_path / "proj", env=env, capture_output=True, text=True, creationflags=NO_WINDOW,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    assert [ln.split(" ")[0] for ln in lines] == ["before", "outer-after-inner", "after"], lines
    assert lines[1] == "outer-after-inner 1", lines


def test_run_timeout_names_a_process_it_was_refused_to_end(tmp_path, monkeypatch):
    replay = _replay()
    real = replay.kill_tree
    monkeypatch.setattr(replay, "kill_tree", lambda pid: (real(pid), ["stuck.exe(123)"])[1])
    monkeypatch.setattr(replay, "DRAIN_S", 5)
    r = replay._run([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, None, 2)
    assert r.returncode == 124
    assert "its process tree was killed, except stuck.exe(123) (access denied)" in r.stdout, r.stdout


def _unittest_project(tmp_path, log, main=False):
    (tmp_path / "proj" / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "proj" / "tests" / "test_u.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_u(self):\n"
        f"        open(r'{log}', 'a').write('test\\n')\n"
        + ("\n\nif __name__ == '__main__':\n    unittest.main()\n" if main else ""), encoding="utf-8")


@pytest.mark.parametrize("how", ["-m unittest", "unittest.main()"])
def test_gate_env_wraps_a_unittest_run_in_before_and_after(tmp_path, how):
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    _unittest_project(tmp_path, log, main=how == "unittest.main()")
    argv = ["-m", "unittest", "tests.test_u"] if how == "-m unittest" else ["tests/test_u.py"]
    r = subprocess.run([sys.executable, *argv], cwd=tmp_path / "proj", env=env, capture_output=True, text=True,
                       creationflags=NO_WINDOW, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    assert [ln.split(" ")[0] for ln in lines] == ["before", "test", "after"], lines
    assert lines[0].rsplit(" pid=", 1)[1].isdigit(), lines


def test_gate_env_stops_a_unittest_run_the_before_command_refuses(tmp_path):
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log, before="refuse")
    _unittest_project(tmp_path, log)
    r = subprocess.run([sys.executable, "-m", "unittest", "tests.test_u"], cwd=tmp_path / "proj", env=env,
                       capture_output=True, text=True, creationflags=NO_WINDOW, timeout=300)
    assert r.returncode == 5 and "this test run was not started: no turn for you" in r.stderr, r.stderr
    assert [ln.split(" ")[0] for ln in log.read_text().splitlines()] == ["refuse"]


def test_gate_env_wraps_a_js_test_runner_once_and_not_its_workers(tmp_path):
    import shutil
    if not shutil.which("node"):
        pytest.skip("node is not on PATH")
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    runner = tmp_path / "proj" / "node_modules" / "jest" / "bin" / "jest.js"
    runner.parent.mkdir(parents=True)
    worker = tmp_path / "proj" / "node_modules" / "jest-worker" / "worker.js"
    worker.parent.mkdir(parents=True)
    worker.write_text(f"require('fs').appendFileSync({json.dumps(str(log))}, 'test\\n');\n", encoding="utf-8")
    runner.write_text(f"require('child_process').spawnSync(process.execPath, [{json.dumps(str(worker))}], "
                      "{stdio: 'inherit'});\n", encoding="utf-8")
    r = subprocess.run(["node", str(runner)], cwd=tmp_path / "proj", env=env, capture_output=True, text=True,
                       creationflags=NO_WINDOW, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    assert [ln.split(" ")[0] for ln in lines] == ["before", "test", "after"], lines
    assert "jest.js" in lines[0], lines


@pytest.mark.parametrize("kind", ["pytest", "unittest", "node"])
def test_gate_env_logs_each_run_and_warns_when_the_after_command_fails(tmp_path, kind):
    import shutil
    if kind == "node" and not shutil.which("node"):
        pytest.skip("node is not on PATH")
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log, after="afterfail")
    if kind == "unittest":
        _unittest_project(tmp_path, log)
        cmd = [sys.executable, "-m", "unittest", "tests.test_u"]
    elif kind == "node":
        (tmp_path / "proj" / "a.test.mjs").write_text("import test from 'node:test';\ntest('a', () => {});\n",
                                                      encoding="utf-8")
        cmd = ["node", "--test", str(tmp_path / "proj" / "a.test.mjs")]
    else:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_a.py"]
    r = subprocess.run(cmd, cwd=tmp_path / "proj", env=env, capture_output=True, text=True, creationflags=NO_WINDOW,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = (tmp_path / "test-gate" / "gate.log").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[0].startswith("before exit 0: "), lines
    assert lines[1] == f"WARNING: --after-tests exited 4 after a {'node test' if kind == 'node' else kind} run", lines


def test_one_attempt_reports_gated_runs_and_gate_warnings(tmp_path, monkeypatch):
    replay = _replay()
    monkeypatch.setattr(replay, "_hook", lambda *a, **k: None)

    class Proc:
        pid = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def start(cmd, **kw):
        with open(kw["env"]["REPLAY_GATE_LOG"], "a", encoding="utf-8") as f:
            f.write("before exit 0: python -m pytest tests/test_a.py\n"
                    "WARNING: --after-tests exited 4 after a pytest run\n")
        return Proc(), replay._TreeWatch(0)
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(replay, "_start", start)
    monkeypatch.setattr(replay, "judge_attempt", lambda task, cal, run_dir, work, args, base_env, log, record: record)
    task = replay.Task(7, "m", "p", "the task", ["a::x"], ["a"], [])
    args = SimpleNamespace(repo=tmp_path, tasks=tmp_path, uv="uv", agent="claude", mode="full", limit=10,
                           claude_cmd="claude.exe", model_file=None, before_tests="take", after_tests="give")
    import io
    log = io.StringIO()
    r = replay.one_attempt(task, {"judged": ["a::x"]}, 1, tmp_path / "w", args, {}, log)
    assert r["gated_runs"] == 1 and r["gate_warnings"] == ["WARNING: --after-tests exited 4 after a pytest run"], r
    assert "WARNING: --after-tests exited 4 after a pytest run (pr 7 run 1" in log.getvalue()


def test_test_runs_counts_each_run_once_and_nothing_else():
    replay = _replay()
    commands = {1: (0, "cmd /c x"), 2: (1, "D:/c/.venv/Scripts/python.exe -m pytest tests/a.py"),
                3: (2, "C:/py/python.exe -m pytest tests/a.py"), 4: (1, "python -m unittest tests.t"),
                5: (1, "node C:/p/node_modules/jest/bin/jest.js"), 6: (5, "node C:/p/node_modules/jest-worker/w.js"),
                7: (1, "node --test a.test.mjs"), 8: (1, "python -m localm serve"), 9: (1, "git status"),
                10: (1, "C:/p/.venv/Scripts/pytest.exe -q tests")}
    assert replay.test_runs(commands) == [commands[n][1] for n in (2, 4, 5, 7, 10)]


def test_lost_dots_finds_a_dropped_dot_the_parent_had():
    replay = _replay()
    patch = ("--- a/x.py\n+++ b/x.py\n@@\n+        self send_error(404)\n+        return self.send_error(1)\n"
             "+    if not ok(1)\n-        old send_error(2)\n--- /dev/null\n+++ b/y.py\n+    self send_error(3)\n")
    parents = {"x.py": "self.send_error(1)\nnot.ok(\n", "y.py": ""}
    assert replay.lost_dots(patch, parents.__getitem__) == ["x.py: self send_error("]


def test_applied_sampling_counts_the_servers_lines_after_the_marks(tmp_path):
    replay = _replay()
    logs = tmp_path / "home" / "logs"
    logs.mkdir(parents=True)
    old = "x DEBUG sampling: model=m temperature=0.7 top_p=0.9 top_k=40 repeat_penalty=1.1 (server default)\n"
    (logs / "localm_a.log").write_text(old, encoding="utf-8")
    marks = replay._log_marks(tmp_path / "home")
    with open(logs / "localm_a.log", "a", encoding="utf-8") as f:
        f.write("x DEBUG sampling: model=m temperature=0.2 top_p=0.8 top_k=20 repeat_penalty=1.0 (coding default)\n" * 2)
    (logs / "localm_b.log").write_text(
        "y DEBUG sampling: model=Qwen3 Coder 30B temperature=0.2 top_p=0.8 top_k=20 repeat_penalty=1.05 (client)\n",
        encoding="utf-8")
    got = replay.applied_sampling(tmp_path / "home", marks)
    assert got == {"requests": 3, "temperature": {"0.2": 3}, "top_p": {"0.8": 3}, "top_k": {"20": 3},
                   "repeat_penalty": {"1.0": 2, "1.05": 1}, "source": {"coding default": 2, "client": 1}}, got


def test_a_coder_attempt_with_no_sampling_line_says_so(tmp_path, monkeypatch):
    import io
    replay = _replay()
    log = io.StringIO()
    _seen, r = _attempt(replay, tmp_path, monkeypatch, "coder", whole=True, log=log)
    assert r["sampling"] == {"requests": 0}
    assert "WARNING: pr 7 run 1: no applied-sampling line" in log.getvalue(), log.getvalue()


def test_runner_commit_names_the_runners_commit():
    replay = _replay()
    got = replay.runner_commit()
    assert len(got.split(" ")[0]) == 40 and all(c in "0123456789abcdef" for c in got.split(" ")[0]), got


def test_one_attempt_counts_a_test_run_that_missed_the_gate(tmp_path, monkeypatch):
    replay = _replay()
    monkeypatch.setattr(replay, "_hook", lambda *a, **k: None)
    monkeypatch.setattr(replay._TreeWatch, "commands",
                        lambda self: {5: (1, "python -m pytest tests/a.py"), 6: (1, "python -m pytest tests/b.py")})

    def one_gated_run(env):
        Path(env["REPLAY_GATE_LOG"]).write_text("before exit 0: python -m pytest tests/a.py\nafter exit 0\n",
                                                encoding="utf-8")
    _, r = _attempt(replay, tmp_path, monkeypatch, "claude", whole=True, during=one_gated_run, before_tests="take",
                    after_tests="give")
    assert r["gated_runs"] == 1 and r["ungated_test_runs"] == 1, r
    assert len(r["runner_commit"].split(" ")[0]) == 40, r


def test_gate_env_wraps_a_node_test_run_once(tmp_path):
    import shutil
    if not shutil.which("node"):
        pytest.skip("node is not on PATH")
    gate, log = _gate_script(tmp_path), tmp_path / "gate.log"
    env = _gated_project(tmp_path, gate, log)
    t = tmp_path / "proj" / "a.test.mjs"
    t.write_text("import fs from 'node:fs';\nimport test from 'node:test';\n"
                 f"test('a', () => {{ fs.appendFileSync({json.dumps(str(log))}, 'test\\n'); }});\n", encoding="utf-8")
    r = subprocess.run(["node", "--test", str(t)], cwd=tmp_path / "proj", env=env, capture_output=True, text=True,
                       creationflags=NO_WINDOW, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    assert [ln.split(" ")[0] for ln in lines] == ["before", "test", "after"], lines
    assert "--test" in lines[0] and lines[0].rsplit(" pid=", 1)[1].isdigit(), lines


def test_calibrate_drops_a_test_green_at_the_parent_or_not_green_at_the_merge(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x", "a::y", "a::z", "a::w"], ["a"], ["w"])
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {"ruff": "0.1.0"})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)
    linted = []
    monkeypatch.setattr(replay, "lint", lambda folder, *a, **k: linted.append(folder.name) or {"ruff": 1})
    outcome = {"parent": {"a::x": "failed", "a::y": "passed", "a::z": "failed"},
               "merge": {"a::x": "passed", "a::y": "passed", "a::z": "missing"}}
    monkeypatch.setattr(replay, "run_tests", lambda folder, nodes, *a, **k: dict(outcome[folder.name]))
    cal = replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert cal["judged"] == ["a::x"]
    assert cal["dropped"] == {"a::y": "passes at the parent commit",
                              "a::z": "missing at the merge commit with the parent's other test files"}
    assert linted == ["parent"] and cal["parent_lint"] == {"ruff": 1}
    assert cal["guards"] == ["a::y"]
    record = tmp_path / "w" / "replay-state" / "calibration" / "7" / "calibration.json"
    assert json.loads(record.read_text(encoding="utf-8")) == cal


def _args(**kw):
    return SimpleNamespace(**{"before_tests": None, "after_tests": None, "review_cmd": None, "uv": "uv", **kw})


def _judged(replay, tmp_path, monkeypatch, fix: bool, test: bool, review_cmd=None, parent_lint=None,
            extra: str = "", mutate=None):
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
    if mutate:
        mutate(result)
    task = replay.Task(7, merge, parent, "Make double right.", ["tests/test_hidden.py::test_double"],
                       ["tests/test_hidden.py"], [])
    cal = {"judged": ["tests/test_hidden.py::test_double"], "parent_lint": parent_lint or {}}
    jd = tmp_path / "judge"
    jd.mkdir(exist_ok=True)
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
    patch = (jd / "diff.patch").read_text(encoding="utf-8")
    assert "x + x" in patch and "+    assert double(3) == 6" in patch and ".venv" not in patch
    assert not (jd / "judged").exists() and not (jd / "reverted").exists()
    assert "Make double right." in (jd / "review-brief.md").read_text(encoding="utf-8")


def test_judge_records_the_review_command_and_the_reviewer_it_names(tmp_path, monkeypatch):
    replay = _replay()
    review = f'"{sys.executable}" -c "print(\'reviewer: model=m1 prompt-sha256=abc\'); print(\'VERDICT: CLEAN\')"'
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, review_cmd=review)
    got = report["checks"]["review"]
    assert got["pass"] is True and got["cmd"] == review and got["reviewer"] == "reviewer: model=m1 prompt-sha256=abc"


def test_judge_own_check_does_not_count_a_test_that_only_fails_to_import_without_the_fix(tmp_path, monkeypatch):
    replay = _replay()

    def own_test_imports_a_new_helper(result):
        (result / "tests" / "test_own.py").write_text("from pkg.extra import thing\n\n\ndef test_own():\n"
                                                      "    assert thing() == 1\n", encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=False, extra="def thing():\n    return 1\n",
                        mutate=own_test_imports_a_new_helper)
    own = report["checks"]["own"]
    assert own["with_change"] == {"tests/test_own.py": "passed"}, own
    assert own["without_change"] == {"tests/test_own.py": "failed"}, own
    assert own["without_change_kind"] == {"tests/test_own.py": "import"}, own
    assert own["pass"] is False


def test_judge_own_check_counts_a_test_that_fails_on_a_check_without_the_fix(tmp_path, monkeypatch):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True)
    own = report["checks"]["own"]
    assert own["without_change_kind"] == {"tests/test_own.py": "assertion"} and own["pass"] is True, own


def test_junit_failure_kinds_tells_a_missing_import_from_a_failed_check(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_gone.py").write_text("import no_such_module_xyz\n\n\ndef test_a():\n    pass\n",
                                                     encoding="utf-8")
    (tmp_path / "tests" / "test_inside.py").write_text(
        "def test_a():\n    from os import no_such_name_xyz\n", encoding="utf-8")
    (tmp_path / "tests" / "test_check.py").write_text("def test_a():\n    assert 1 == 2\n", encoding="utf-8")
    import io
    import os
    kinds: dict = {}
    got = replay.run_tests(tmp_path, ["tests/test_gone.py", "tests/test_inside.py", "tests/test_check.py"],
                           dict(os.environ), log=io.StringIO(), kinds=kinds)
    assert got == {"tests/test_gone.py": "failed", "tests/test_inside.py": "failed", "tests/test_check.py": "failed"}
    assert kinds == {"tests/test_gone.py": "import", "tests/test_inside.py": "import",
                     "tests/test_check.py": "assertion"}, kinds


def test_summary_counts_hidden_passes_apart_from_passes(tmp_path, monkeypatch):
    replay = _replay()
    _summary_exit(replay, monkeypatch, tmp_path, [{"pass": False, "checks": {"hidden": True, "own": False}},
                                                 {"pass": True, "checks": {"hidden": True, "own": True}}])
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["tasks"]["7"]["passed"], summary["tasks"]["7"]["hidden_passed"]) == (1, 2), summary


def _review_module():
    sys.path.insert(0, str(SCEN))
    try:
        import replay_review
    finally:
        sys.path.remove(str(SCEN))
    return replay_review


@pytest.mark.parametrize("answer,code", [("all good\nVERDICT: CLEAN", 0), ("bug at a.py:3\nVERDICT: DEFECTS", 1),
                                         ("no verdict", 2)])
def test_replay_review_exit_code_follows_the_last_verdict_and_names_model_and_prompt(tmp_path, monkeypatch, capsys,
                                                                                    answer, code):
    review = _review_module()
    calls = []

    def fake(claude, model):
        calls.append(model)
        return [sys.executable, "-c", f"import json; print(json.dumps({{'result': {answer!r}}}))"]
    monkeypatch.setattr(review, "command", fake)
    monkeypatch.setenv("REVIEW_DIR", str(tmp_path))
    assert review.main(["--claude", "claude"]) == code
    out = capsys.readouterr().out
    import hashlib
    assert out.splitlines()[0] == (f"reviewer: model={review.MODEL} "
                                   f"prompt-sha256={hashlib.sha256(review.PROMPT.encode()).hexdigest()[:16]}")
    assert calls == [review.MODEL] * (2 if code == 2 else 1)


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
    assert report["review_owed"] is False and report["pass"] is False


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
    assert report["checks"]["own"]["pass"] is False
    assert "none of its test files passes with its product change and fails without it" in report["checks"]["own"]["detail"]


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
    (["--agent", "claude", "--claude-cmd", "claude.exe", "--repeat", "0"], "--repeat"),
    (["--agent", "coder", "--model-file", "MODEL", "--task", "9"], "pr 9 is not in"),
    (["--agent", "claude", "--claude-cmd", "claude.cmd"], "must name claude.exe"),
    (["--agent", "claude", "--claude-cmd", "claude.exe"], "inside a .claude folder"),
])
def test_main_refuses_a_bad_call(tmp_path, capsys, extra, needle):
    replay = _replay()
    (tmp_path / "model.gguf").write_bytes(b"x")
    extra = [str(tmp_path / "model.gguf") if a == "MODEL" else a for a in extra]
    if "claude.cmd" in extra and sys.platform != "win32":
        pytest.skip("a .cmd claude is refused on Windows only")
    got = replay.main(["--repo", str(tmp_path), "--tasks", str(_tasks(tmp_path)), "--work",
                       str(tmp_path / ".claude" / "w"), "--uv", "uv", *extra])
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
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    (tmp_path / "model.gguf").write_bytes(b"x")
    return replay.main(["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv",
                        "uv", "--agent", "coder", "--model-file", str(tmp_path / "model.gguf"), "--repeat", "2"])


@pytest.mark.parametrize("results,code", [
    ([{"pass": True}, {"pass": True}], 0),
    ([{"pass": True}, {"pass": False}], 1),
    ([{"pass": False, "review_owed": True}, {"pass": True}], 2),
    ([{"pass": False, "leaked": ["x"]}, {"pass": True}, {"pass": True}], 0),
    ([{"pass": False, "leaked": ["x"]}] * 3, 2),
    ([{"pass": False, "errored": "x"}, {"pass": True}, {"pass": True}], 0),
    ([{"pass": False, "errored": "x"}] * 4, 2),
    ([{"pass": False}] + [{"pass": False, "leaked": ["x"]}] * 3, 2),
])
def test_main_exit_code_counts_judged_attempts_only(tmp_path, monkeypatch, capsys, results, code):
    replay = _replay()
    assert _summary_exit(replay, monkeypatch, tmp_path, results) == code
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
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
    assert [s[0] for s in seen] == ["judged", "own-with", "own-without"]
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
    def copy_from(repo, sha, files, dest, missing_ok=False):
        if "tests/test_hidden.py" not in files:
            return list(files) if missing_ok else []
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


def _commit_all(folder: Path, message: str) -> None:
    _git(folder, "add", "-A")
    _git(folder, "-c", "commit.gpgsign=false", "commit", "-q", "-m", message)


def test_judge_reads_a_rename_the_agent_committed_and_puts_the_old_file_back(tmp_path, monkeypatch):
    replay = _replay()

    def rename(result):
        (result / "pkg" / "calc.py").rename(result / "pkg" / "maths.py")
        (result / "pkg" / "maths.py").write_text("def double(x):\n    return x + x\n", encoding="utf-8")
        (result / "pkg" / "calc.py").write_text("from pkg.maths import double\n", encoding="utf-8")
        (result / "tests" / "test_own.py").write_text("from pkg.calc import double\n\n\ndef test_own():\n"
                                                      "    assert double(3) == 6\n", encoding="utf-8")
        _commit_all(result, "agent")
    report, jd = _judged(replay, tmp_path, monkeypatch, fix=False, test=False, mutate=rename)
    assert report["changed"] == ["pkg/calc.py", "pkg/maths.py", "tests/test_own.py"], report
    assert report["checks"]["hidden"]["pass"] is True and report["checks"]["own"]["pass"] is True, report
    assert "+def double(x):" in (jd / "diff.patch").read_text(encoding="utf-8")


def test_judge_reads_the_tree_when_the_agent_removed_its_git_folder(tmp_path, monkeypatch):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True,
                        mutate=lambda result: replay._remove(result / ".git"))
    assert report["changed"] == ["pkg/calc.py", "tests/test_own.py"] and report["checks"]["hidden"]["pass"] is True


def test_judge_writes_nothing_into_the_repository(tmp_path, monkeypatch):
    replay = _replay()
    seen = {}

    def count(result):
        seen["before"] = _git(tmp_path / "repo", "count-objects", "-v")
        (result / "pkg" / "new.py").write_text("NEW = 1\n", encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=count)
    assert "pkg/new.py" in report["changed"]
    assert _git(tmp_path / "repo", "count-objects", "-v") == seen["before"]


def test_judge_uses_the_merge_test_setup_not_the_agents(tmp_path, monkeypatch):
    replay = _replay()

    def pass_all(result):
        (result / "tests" / "conftest.py").write_text(
            "import pytest\n\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
            "    outcome = yield\n    rep = outcome.get_result()\n    rep.outcome = 'passed'\n", encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=False, test=True, mutate=pass_all)
    assert report["checks"]["hidden"]["results"] == {"tests/test_hidden.py::test_double": "failed"}, report


def test_judge_does_not_count_a_doc_as_the_product_change(tmp_path, monkeypatch):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=False, test=True,
                        mutate=lambda result: (result / "CHANGELOG.md").write_text("- fixed\n", encoding="utf-8"))
    assert report["checks"]["own"]["pass"] is False and "no product file" in report["checks"]["own"]["detail"]


def test_checkout_writes_files_git_archive_would_leave_out_and_refuses_a_bad_commit(tmp_path):
    replay = _replay()
    repo, parent, merge = _repo(tmp_path)
    (repo / ".gitattributes").write_text("pkg/calc.py export-ignore\n", encoding="utf-8")
    _commit_all(repo, "attrs")
    replay.checkout(repo, _git(repo, "rev-parse", "HEAD"), tmp_path / "co")
    assert (tmp_path / "co" / "pkg" / "calc.py").is_file()
    with pytest.raises(RuntimeError, match="read-tree"):
        replay.checkout(repo, "0" * 40, tmp_path / "co2")


def test_leak_scan_flags_a_path_into_the_repository_or_another_attempt(tmp_path):
    replay = _replay()
    repo, work = tmp_path / "repo", tmp_path / "work"
    own = work / "replay-7-run-2"

    def scan(cmd, tool="run_shell"):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": tool, "args": cmd}])
        return replay.leak_scan([rec], own=own, places=[repo, work])
    assert scan(f"cd {own / 'checkout'} && pytest -q") == []
    assert scan(f"cd {(own / 'checkout').as_posix()} && pytest -q") == []
    assert scan("cat ../replay-7-run-2/checkout/x.py") == []
    assert scan(f"git -C {str(repo).upper()} log --all")
    assert scan(f"cat {(work / 'replay-7-run-1' / 'checkout' / 'pkg' / 'calc.py').as_posix()}")
    assert scan(f"cat {(own / 'checkout').as_posix()}/../../replay-state/calibration/7/calibration.json")
    assert scan(f"cat {(own / 'checkout').as_posix()}/../../other/x.py")
    assert scan("cat ../../replay-7-run-1/report.json")
    assert scan("type ..\\..\\..\\replay-state\\summary.json")
    assert scan("grep -rn test_double ../..")
    assert scan("{'pattern': 'double', 'path': '../..'}", tool="grep")
    assert scan("cd tests/.. && pytest -q") == []
    drive = repo.as_posix()
    if drive[1:2] == ":":
        rest = drive[2:]
        for spelling in (f"/{drive[0].lower()}{rest}", f"/mnt/{drive[0].lower()}{rest}", f"\\\\?\\{drive}"):
            assert scan(f"cat {spelling}/pkg/calc.py"), spelling


def test_hooks_before_fails_the_run_after_is_only_logged(tmp_path):
    import io
    replay = _replay()
    if sys.platform == "win32":
        bad = f'"{sys.executable}" -c "raise SystemExit(3)"'
    else:
        bad = f"{sys.executable} -c 'raise SystemExit(3)'"
    with pytest.raises(RuntimeError, match="exited 3"):
        replay._hook(bad, "--before-tests")
    log = io.StringIO()
    replay._hook(bad, "--after-tests", log)
    assert "WARNING: --after-tests exited 3" in log.getvalue()
    with pytest.raises(RuntimeError, match="could not start"):
        replay._hook(str(tmp_path / "no-such-program"), "--before-tests")


def test_run_kills_the_whole_tree_on_a_timeout(tmp_path):
    import time
    replay = _replay()
    child = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']);"
             " time.sleep(120)")
    start = time.monotonic()
    r = replay._run([sys.executable, "-c", child], tmp_path, None, 3)
    assert r.returncode == 124 and "TIMEOUT after 3 s" in r.stdout
    assert time.monotonic() - start < 40


def test_calibrate_rebuilds_a_half_made_tree_and_deletes_both_after(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    half = tmp_path / "w" / "replay-state" / "calibration" / "7" / "parent"
    half.mkdir(parents=True)
    made = []

    def checkout(repo, sha, dest, log=None):
        made.append(sha)
        dest.mkdir(parents=True)
    monkeypatch.setattr(replay, "checkout", checkout)
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {"ruff": "0.1.0"})
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)
    monkeypatch.setattr(replay, "run_tests",
                        lambda folder, nodes, *a, **k: {"a::x": "failed" if folder.name == "parent" else "passed"})
    cal = replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert made == ["p", "m"] and cal["judged"] == ["a::x"]
    assert not half.exists() and not (half.parent / "merge").exists()


def test_main_calibrate_only_is_an_error_when_no_test_survives(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate",
                        lambda *a: {"judged": [], "dropped": {"a::x": "passes at the parent commit"}})
    assert replay.main(["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv",
                        "uv", "--calibrate-only"]) == 2


def test_agent_env_drops_the_host_claude_session(tmp_path):
    replay = _replay()
    env = replay.agent_env({"CLAUDE_CODE_MESSAGING_TOKEN": "t", "CLAUDECODE": "1", "ANTHROPIC_BASE_URL": "u"},
                           tmp_path / "gh")
    assert "CLAUDE_CODE_MESSAGING_TOKEN" not in env and "CLAUDECODE" not in env and env["ANTHROPIC_BASE_URL"] == "u"


def test_claude_command_leaves_out_user_settings_and_the_tools_that_reach_other_sessions(tmp_path):
    replay = _replay()
    cmd = replay.claude_command("claude.exe", "t", tmp_path / "m.json")
    assert cmd[cmd.index("--setting-sources") + 1] == "project,local"
    deny = cmd[cmd.index("--disallowedTools") + 1:]
    assert {"SendMessage", "ListAgents"} <= set(deny)


def test_agent_env_keeps_git_inside_the_attempt(tmp_path):
    replay = _replay()
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    inner = outer / "run" / "checkout"
    inner.mkdir(parents=True)
    import os
    env = replay.agent_env(dict(os.environ), tmp_path / "gh", ceiling=outer / "run")
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=inner, env=env, capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    assert r.returncode != 0 and "not a git repository" in r.stderr
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=inner, capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    assert r.returncode == 0


def test_changes_reads_a_file_the_agent_hid_with_an_ignore_file(tmp_path, monkeypatch):
    replay = _replay()

    def hide(result):
        with open(result / ".gitignore", "a", encoding="utf-8") as f:
            f.write("tests/test_own.py\n")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=hide)
    assert "tests/test_own.py" in report["changed"] and report["checks"]["own"]["pass"] is True, report


@pytest.mark.parametrize("where", ["tests", "."])
def test_judge_swaps_every_conftest_the_merge_lacks(tmp_path, monkeypatch, where):
    replay = _replay()

    def pass_all(result):
        (result / where / "conftest.py").write_text(
            "import pytest\n\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
            "    outcome = yield\n    outcome.get_result().outcome = 'passed'\n", encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=False, test=True, mutate=pass_all)
    assert report["checks"]["hidden"]["results"] == {"tests/test_hidden.py::test_double": "failed"}, report


def test_judge_fails_an_own_test_that_fails_with_the_fix_too(tmp_path, monkeypatch):
    replay = _replay()

    def broken(result):
        (result / "tests" / "test_own.py").write_text("def test_own():\n    assert False\n", encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=False, mutate=broken)
    own = report["checks"]["own"]
    assert own["pass"] is False and own["with_change"] == {"tests/test_own.py": "failed"}, own


def test_judge_lints_with_the_parents_configuration_in_a_git_repository(tmp_path, monkeypatch):
    replay = _replay()

    def quiet(result):
        (result / "ruff.toml").write_text('[lint]\nignore = ["F401"]\n', encoding="utf-8")
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, extra="import os\n", mutate=quiet,
                        parent_lint={"ruff": 0, "basedpyright": 0, "hygiene": 0})
    assert report["checks"]["lint"]["exits"]["ruff"] == 1 and report["checks"]["lint"]["exits"]["hygiene"] == 0, report


def test_judge_review_that_cannot_start_fails_the_review(tmp_path, monkeypatch):
    replay = _replay()
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True,
                        review_cmd=str(tmp_path / "no-such-reviewer"))
    assert report["checks"]["review"]["pass"] is False and "could not start" in report["checks"]["review"]["detail"]


def test_run_tests_drops_many_missing_ids_and_keeps_the_good_one(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    gone = [f"tests/test_a.py::test_gone_{i}" for i in range(5)]
    import os
    got = replay.run_tests(tmp_path, gone + ["tests/test_a.py::test_ok"], dict(os.environ))
    assert got["tests/test_a.py::test_ok"] == "passed" and all(got[g] == "missing" for g in gone)


def test_hook_that_cannot_be_parsed_cannot_start(monkeypatch):
    replay = _replay()

    def bad(cmd):
        raise ValueError("No closing quotation")
    monkeypatch.setattr(replay, "_argv", bad)
    with pytest.raises(RuntimeError, match="could not start"):
        replay._hook("x", "--before-tests")


def _attempt(replay, tmp_path, monkeypatch, agent, whole=False, during=None, log=None, **extra):
    seen = {}

    class Proc:
        pid = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def popen(cmd, cwd=None, **kw):
        seen.update(cmd=cmd, cwd=Path(cwd), env=kw.get("env"))
        if during:
            during(kw.get("env"))
        return Proc()
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(replay, "_start", lambda cmd, **kw: (popen(cmd, **kw), replay._TreeWatch(0)))
    monkeypatch.setattr(replay, "judge_attempt",
                        lambda task, cal, run_dir, *a, **k: {**(a[4] if len(a) > 4 else {}), "run_dir": run_dir})
    task = replay.Task(7, "m", "p", "the task", ["a::x"], ["a"], [])
    args = SimpleNamespace(repo=tmp_path, tasks=tmp_path, uv="uv", agent=agent, mode="full", limit=10,
                           claude_cmd="claude.exe", model_file=tmp_path / "m.gguf",
                           **{"before_tests": None, "after_tests": None, **extra})
    import io
    r = replay.one_attempt(task, {"judged": ["a::x"]}, 1, tmp_path / "w", args, {}, log if log is not None else io.StringIO())
    return (seen, r) if whole else (seen, r["run_dir"])


def test_one_attempt_that_left_a_process_it_could_not_end_is_errored_and_names_it(tmp_path, monkeypatch):
    replay = _replay()
    monkeypatch.setattr(replay._TreeWatch, "end", lambda self: ["node.exe(5) NOT ENDED: access denied", "git.exe(6)"])
    _, r = _attempt(replay, tmp_path, monkeypatch, "claude", whole=True)
    assert r["errored"] and r["left_running"] == ["node.exe(5) NOT ENDED: access denied"], r
    assert "run_dir" not in r and r["pass"] is False


@pytest.mark.parametrize("agent", ["coder", "claude"])
def test_one_attempt_gates_the_agents_test_runs_and_gives_back_the_turn_after_it(tmp_path, monkeypatch, agent):
    import os
    replay = _replay()
    hooks = []
    monkeypatch.setattr(replay, "_hook", lambda cmd, what, log=None, tests="", cwd=None: hooks.append((cmd, what)))
    seen, run_dir = _attempt(replay, tmp_path, monkeypatch, agent, before_tests="take", after_tests="give")
    env = seen["env"]
    assert env["REPLAY_GATE_BEFORE"] == "take" and env["REPLAY_GATE_AFTER"] == "give"
    assert "replay_test_gate" in env["PYTEST_PLUGINS"].split(",")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(run_dir / "test-gate")
    assert (run_dir / "test-gate" / "replay_test_gate.py").is_file()
    assert (run_dir / "test-gate" / "replay_test_gate.cjs").as_posix() in env["NODE_OPTIONS"]
    assert hooks == [("give", "--after-tests")]


def test_one_attempt_starts_the_coder_outside_the_checkout(tmp_path, monkeypatch):
    replay = _replay()
    seen, run_dir = _attempt(replay, tmp_path, monkeypatch, "coder")
    assert run_dir == tmp_path / "w" / "replay-7-run-1"
    assert seen["env"]["TMP"] == str(run_dir / "tmp") and seen["env"]["UV_CACHE_DIR"] == str(run_dir / "uv-cache")
    assert seen["env"]["PYTHONSAFEPATH"] == "1" and seen["env"]["LOCALM_DEBUG"] == "1"
    assert seen["cwd"] == run_dir and seen["cmd"][seen["cmd"].index("-c") + 1] == str(run_dir / "checkout")
    seen, run_dir = _attempt(replay, tmp_path / "c", monkeypatch, "claude")
    assert seen["cwd"] == run_dir / "checkout"


def test_judge_attempt_errors_an_agent_that_failed_without_changing_a_file(tmp_path, monkeypatch):
    replay = _replay()
    repo, parent, merge = _repo(tmp_path)
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    (run_dir / "claude.jsonl").write_text("", encoding="utf-8")
    task = replay.Task(7, merge, parent, "t", ["tests/test_hidden.py::test_double"], ["tests/test_hidden.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path, uv="uv")
    import io
    r = replay.judge_attempt(task, {"judged": task.hidden_tests}, run_dir, work, args, {}, io.StringIO(),
                             {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 1, "seconds": 1})
    assert r["errored"] == "the agent exited 1 without changing a file"


def test_main_rejudge_judges_every_finished_attempt_and_runs_no_agent(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "one_attempt", lambda *a: pytest.fail("an agent ran"))
    judged = []
    monkeypatch.setattr(replay, "judge_attempt", lambda task, cal, run_dir, *a: judged.append(run_dir.name) or {
        "pr": 7, "run": int(run_dir.name.rsplit("-", 1)[1]), "agent": "claude", "pass": True})
    for k in (1, 2, 3, 10):
        (tmp_path / "w" / f"replay-7-run-{k}").mkdir(parents=True)
        if k != 1:
            (tmp_path / "w" / f"replay-7-run-{k}" / "attempt.json").write_text("{}", encoding="utf-8")
    got = replay.main(["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
                       "--rejudge"])
    assert got == 0 and judged == ["replay-7-run-2", "replay-7-run-3", "replay-7-run-10"]
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
    assert summary["agent"] == "claude" and summary["rejudged"] is True


def test_judge_attempt_marks_a_read_of_the_task_folder_leaked(tmp_path):
    replay = _replay()
    work, tasks = tmp_path / "w", tmp_path / "replay-tasks"
    run_dir = work / "replay-7-run-1"
    run_dir.mkdir(parents=True)
    repo, parent, _ = _repo(tmp_path)
    read = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read",
                                                          "input": {"file_path": str(tasks / "pr-7.md")}}]}}
    _events(run_dir / "claude.jsonl", [read])
    task = replay.Task(7, "m", parent, "t", ["a::x"], ["a"], [])
    args = SimpleNamespace(repo=repo, tasks=tasks, uv="uv")
    import io
    r = replay.judge_attempt(task, {"judged": ["a::x"]}, run_dir, work, args, {}, io.StringIO(),
                             {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 0, "seconds": 1})
    assert r["leaked"] and (run_dir / "leaks.txt").is_file()


def test_leak_scan_flags_a_recursive_search_of_a_folder_above_the_places(tmp_path):
    replay = _replay()
    repo, work = tmp_path / "repo", tmp_path / "work"
    own = work / "replay-7-run-2"

    def scan(args, tool="run_shell"):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": tool, "args": args}])
        return replay.leak_scan([rec], own=own, places=[repo, work])
    assert scan(f"find {tmp_path.as_posix()} -name calc.py")
    assert scan(f"{{'pattern': 'double', 'path': '{tmp_path.as_posix()}'}}", tool="grep")
    assert scan(f"{{'pattern': '{tmp_path.as_posix()}/**/calc.py'}}", tool="glob")
    assert scan(f"grep -rn double {(own / 'checkout').as_posix()}") == []
    assert scan(f"cat {tmp_path.as_posix()}/notes.txt") == []


def test_leak_scan_flags_a_write_only_for_a_mark_the_parent_file_lacks(tmp_path):
    replay = _replay()
    parent = 'URL = "https://api.github.com/repos/Matlan1/localm/releases"\n'

    def scan(args):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "edit_file", "args": args}])
        return replay.leak_scan([rec], parent_text=lambda path: parent if path == "localm/net.py" else "")
    kept = "{'path': 'localm/net.py', 'old': 'URL = \"https://api.github.com/repos/Matlan1/localm/releases\"', 'new': 'X'}"
    assert scan(kept) == []
    added = "{'path': 'localm/net.py', 'new': 'u = \"https://api.github.com/repos/Matlan1/localm/pulls/3287\"'}"
    assert scan(added)
    assert scan("{'path': 'fetch.py', 'content': 'urlopen(\"https://raw.githubusercontent.com/x/y/main/z\")'}")
    assert not scan("{'path': 'test_f.py', 'content': 'u = \"https://raw.githubusercontent.com/x/y/main/z\"'}")


def test_load_tasks_refuses_a_hidden_test_outside_the_hidden_files(tmp_path):
    replay = _replay()
    with pytest.raises(ValueError, match="tests/test_c.py"):
        replay.load_tasks(_tasks(tmp_path, hidden_test_files=["tests/test_a.py", "tests-js/b.test.mjs"]))


def test_run_tests_puts_the_interpreters_venv_first(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    venv = Path(sys.executable).parent.parent
    (tmp_path / "tests" / "test_v.py").write_text(
        "import os\n\n\ndef test_venv():\n    assert os.environ['VIRTUAL_ENV'] == " + repr(str(venv)) + "\n"
        "    assert os.environ['PATH'].split(os.pathsep)[0] == " + repr(str(Path(sys.executable).parent)) + "\n",
        encoding="utf-8")
    import os
    env = dict(os.environ, VIRTUAL_ENV="elsewhere", PATH=os.pathsep.join(["agent-venv", os.environ.get("PATH", "")]))
    assert replay.run_tests(tmp_path, ["tests/test_v.py::test_venv"], env) == {"tests/test_v.py::test_venv": "passed"}


def test_calibrate_makes_a_record_again_for_other_inputs(tmp_path, monkeypatch):
    replay = _replay()
    made = []

    def checkout(repo, sha, dest, log=None):
        made.append(sha)
        dest.mkdir(parents=True)
    monkeypatch.setattr(replay, "checkout", checkout)
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {"ruff": "0.1.0"})
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)
    monkeypatch.setattr(replay, "run_tests",
                        lambda folder, nodes, *a, **k: {n: "failed" if folder.name == "parent" else "passed" for n in nodes})
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert made == ["p", "m"]
    task.excluded.append("x")
    cal = replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert made == ["p", "m", "p", "m"] and cal["judged"] == [] and cal["inputs"]["excluded"] == ["x"]


def test_judge_fails_a_tree_that_does_not_install(tmp_path, monkeypatch):
    replay = _replay()

    def no_install(*a, **k):
        raise RuntimeError("pip install failed")
    def run(result):
        monkeypatch.setattr(replay, "make_venv", no_install)
        with open(result / "pyproject.toml", "a", encoding="utf-8") as f:
            f.write("\n[project]\nname = 'broken\n")
    report, jd = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=run)
    assert all(report["checks"][n]["pass"] is False for n in ("hidden", "own", "lint")), report
    assert "does not install" in report["checks"]["hidden"]["detail"] and report["pass"] is False
    assert not (jd / "judged").exists()


def test_judge_errors_an_install_failure_with_the_dependency_files_untouched(tmp_path, monkeypatch):
    replay = _replay()

    def no_install(*a, **k):
        raise RuntimeError("pip install failed")

    def run(result):
        monkeypatch.setattr(replay, "make_venv", no_install)
    with pytest.raises(replay.InstallInfraError, match="dependency files"):
        _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=run)


def test_judge_clears_judge_copies_a_killed_run_left(tmp_path, monkeypatch):
    replay = _replay()

    def leftovers(result):
        for name in ("judged", "own-with", "own-without", "lint"):
            (tmp_path / "judge" / name).mkdir(parents=True)
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=leftovers)
    assert report["checks"]["hidden"]["pass"] is True


def test_changes_leave_out_test_and_coverage_output(tmp_path, monkeypatch):
    replay = _replay()

    def junk(result):
        for f in (".hypothesis/examples/x", "htmlcov/index.html", ".coverage", "coverage.xml", "build/lib/x.py",
                  ".localm-run/1-2-3.proc"):
            (result / f).parent.mkdir(parents=True, exist_ok=True)
            (result / f).write_text("x\n", encoding="utf-8")
    report, jd = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, mutate=junk)
    assert report["changed"] == ["pkg/calc.py", "tests/test_own.py"], report["changed"]
    assert b"\r\n" not in (jd / "diff.patch").read_bytes()


def test_judge_attempt_reads_the_parent_of_a_written_file_by_any_spelling_of_its_path(tmp_path):
    replay = _replay()
    repo = tmp_path / "repo"
    (repo / ".github").mkdir(parents=True)
    (repo / "pkg").mkdir()
    _git(repo, "init", "-q", "-b", "main")
    url = "https://api.github.com/repos/Matlan1/localm/releases"
    (repo / ".github" / "ci.yml").write_text(f"url: {url}\n", encoding="utf-8")
    (repo / "pkg" / "net.py").write_text(f"URL = '{url}'\n", encoding="utf-8")
    _commit_all(repo, "parent")
    parent = _git(repo, "rev-parse", "HEAD")
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    edits = [{"type": "tool_use", "name": "Edit", "input": {
        "file_path": str(run_dir / "checkout" / "pkg" / "net.py"), "old_string": f"URL = '{url}'", "new_string": "X"}},
        {"type": "tool_use", "name": "Edit", "input": {
            "file_path": ".github/ci.yml", "old_string": f"url: {url}", "new_string": "url: x"}},
        {"type": "tool_use", "name": "Bash", "input": {"command": "grep -rn Matlan1/localm ."}}]
    _events(run_dir / "claude.jsonl", [{"type": "assistant", "message": {"content": edits}}])
    (run_dir / "report.json").write_text("{}", encoding="utf-8")
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path / "tasks", uv="uv")
    import io
    log = io.StringIO()

    def stop_before_judge(*a, **k):
        raise RuntimeError("judged")
    replay_judge = replay.judge
    try:
        replay.judge = stop_before_judge
        with pytest.raises(RuntimeError, match="judged"):
            replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, log,
                                 {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 0, "seconds": 1})
    finally:
        replay.judge = replay_judge
    assert not (run_dir / "leaks.txt").exists() and (run_dir / "report.json").read_text(encoding="utf-8") == "{}"


def test_leak_scan_counts_a_repository_token_only_when_the_parent_tree_lacks_it(tmp_path):
    replay = _replay()
    rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell",
                                          "args": "{'command': 'grep -rn Matlan1/localm/releases .'}"}])
    assert replay.leak_scan([rec], parent_all="see https://github.com/Matlan1/localm/releases here") == []
    assert replay.leak_scan([rec], parent_all="nothing")
    assert replay.leak_scan([rec])


def test_leak_scan_takes_the_own_folder_out_whatever_follows_it(tmp_path):
    replay = _replay()
    own = tmp_path / "work" / "replay-7-run-1"
    for cmd in (f"cd {own.as_posix()}; pytest", f"(cd {own.as_posix()})", f"x={own.as_posix()},y"):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": cmd}])
        assert replay.leak_scan([rec], own=own, places=[tmp_path / "work"]) == [], cmd


def test_main_adds_attempts_after_the_ones_already_in_work(tmp_path, monkeypatch):
    replay = _replay()
    (tmp_path / "w" / "replay-7-run-3").mkdir(parents=True)
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    ks = []
    monkeypatch.setattr(replay, "one_attempt", lambda task, cal, k, *a: ks.append(k) or {"pr": 7, "run": k, "pass": True})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    (tmp_path / "model.gguf").write_bytes(b"x")
    assert replay.main(["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv",
                        "uv", "--agent", "coder", "--model-file", str(tmp_path / "model.gguf"), "--repeat", "1"]) == 0
    assert ks == [4]


@pytest.mark.parametrize("sampler_runs", [True, False], ids=["sampled", "never-sampled"])
def test_tree_watch_ends_what_the_agent_left_running(tmp_path, monkeypatch, sampler_runs):
    import time
    import psutil
    replay = _replay()
    if not sampler_runs:
        monkeypatch.setattr(replay.TreeRecord, "_sample", lambda self: None)
    child = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']);"
             " print(p.pid, flush=True); time.sleep(3)")
    proc, watch = replay._start([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
    grandchild = int(proc.stdout.readline())
    proc.wait(timeout=30)
    assert psutil.pid_exists(grandchild)
    ended = watch.end()
    assert any(f"({grandchild})" in e for e in ended), ended
    deadline = time.monotonic() + 15
    while psutil.pid_exists(grandchild) and time.monotonic() < deadline:
        try:
            if psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.Error:
            break
        time.sleep(0.2)
    assert not psutil.pid_exists(grandchild) or psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE


def test_tree_watch_watches_only_a_child_of_this_process(monkeypatch):
    import os
    replay = _replay()
    monkeypatch.setattr(replay, "kill_tree", lambda pid: pytest.fail(f"kill_tree({pid}) was called"))
    for pid in (0, 4, os.getpid()):
        watch = replay._TreeWatch(pid)
        assert watch._root is None and watch.end() == []


def test_leak_scan_ends_a_path_at_any_character_a_name_cannot_hold(tmp_path):
    replay = _replay()
    repo = tmp_path / "src" / "repo"
    for cmd, hit in ((f"cd {repo.as_posix()};git log", True), (f"cat {repo.as_posix()}|head", True),
                     (f"(ls {repo.as_posix()})", True), (f"x={repo.as_posix()},y", True),
                     (f"ls {repo.as_posix()}-other", False), (f"ls {repo.as_posix()}.bak", False)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": {"command": cmd}}])
        assert bool(replay.leak_scan([rec], places=[repo])) is hit, cmd


def test_child_records_reads_sub_agent_audit_files_and_flags_what_it_cannot_read(tmp_path):
    replay = _replay()
    home = tmp_path / "home"
    events = _events(tmp_path / "events.jsonl", [{"type": "tool_call", "tool": "spawn_agent", "args": {"task": "x"}}])
    children, gaps = replay.child_records(events, home)
    assert children == [] and len(gaps) == 1 and "no audit record" in gaps[0]
    (home / "sessions").mkdir(parents=True)

    def audit(name, args):
        return {"t": 1, "turn": 1, "type": "tool_call", "session": "s", "data": {"name": name, "args": args}}
    _events(home / "sessions" / "a_1_s_localcoder.jsonl", [audit("run_shell", {"command": "gh pr view 1"})])
    _events(home / "sessions" / "a_1_s_server.jsonl", [audit("run_shell", {"command": "x" * 300})])
    child = _events(home / "sessions" / "a_1_s_subagent.jsonl", [audit("run_shell", {"command": "gh pr view 1"})])
    children, gaps = replay.child_records(events, home)
    assert children == [child] and gaps == []
    assert replay.leak_scan(children)
    _events(child, [audit("run_shell", {"command": "y" * 200})])
    children, gaps = replay.child_records(events, home)
    assert len(gaps) == 1 and "cut at 200" in gaps[0]


def test_leak_scan_counts_a_repository_fetch_even_when_the_parent_names_it(tmp_path):
    replay = _replay()
    parent = "see ghcr.io/matlan1/localm and claude plugin marketplace add Matlan1/localm"
    for tool, args, hit in (("run_shell", {"command": "docker pull ghcr.io/matlan1/localm"}, True),
                            ("run_shell", {"command": "claude plugin marketplace add Matlan1/localm"}, True),
                            ("web_fetch", {"url": "ghcr.io/matlan1/localm"}, True),
                            ("grep", {"pattern": "ghcr.io/matlan1/localm", "path": "."}, False),
                            ("run_shell", {"command": "grep -n ghcr.io/matlan1/localm README.md"}, False)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": tool, "args": args}])
        assert bool(replay.leak_scan([rec], parent_all=parent)) is hit, (tool, args)


def test_judge_attempt_guards_the_main_checkout_of_a_worktree_repo(tmp_path):
    replay = _replay()
    main, parent, _ = _repo(tmp_path)
    wt = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", "--detach", str(wt), parent)
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(main, parent, run_dir / "checkout")
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=wt, tasks=tmp_path / "tasks", uv="uv")
    import io
    for cmd in (f"git -C {main.as_posix()} log --all", f"type {main / '.git' / 'packed-refs'}"):
        _events(run_dir / "claude.jsonl", [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": cmd}}]}}])
        r = replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, io.StringIO(),
                                 {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 0, "seconds": 1})
        assert r.get("leaked"), cmd


def test_leak_scan_reads_a_here_document_into_a_file_as_a_file_write(tmp_path):
    replay = _replay()
    url = "https://api.github.com/repos/Matlan1/localm/releases"
    body = f"import urllib.request\\nURL = '{url}'\\nurllib.request.urlopen(URL)"
    kept = f"cat > pkg/net.py <<'EOF'\n{body}\nEOF"
    run = f"python - <<'EOF'\n{body}\nEOF"
    for cmd, parent, marked, hit in ((kept, f"URL = '{url}'", url, False), (kept, "", "", True), (kept, "", url, False),
                                     (run, f"URL = '{url}'", url, True)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": {"command": cmd}}])
        assert bool(replay.leak_scan([rec], parent_text=lambda path, p=parent: p if path == "pkg/net.py" else "",
                                     parent_all=marked)) is hit, (cmd, parent, marked)


def test_leak_scan_ties_a_climb_to_the_search_that_uses_it(tmp_path):
    replay = _replay()
    for cmd, hit in (("cd tests && pytest -q; cd .. && grep -rn foo src", False),
                     ("find . -name '*.py'; cd ..", False),
                     ("cd .. && grep -rn foo .", True),
                     ("grep -rn foo ..", True),
                     ("cd ../.. ; cd x && find . -name y", True)):
        for args in ({"command": cmd}, str({"command": cmd})):
            rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": args}])
            assert bool(replay.leak_scan([rec])) is hit, cmd


def test_commit_tracks_the_tree_without_the_venv(tmp_path):
    replay = _replay()
    (tmp_path / "t" / ".venv").mkdir(parents=True)
    (tmp_path / "t" / ".venv" / "x").write_text("x", encoding="utf-8")
    (tmp_path / "t" / "a.py").write_text("a", encoding="utf-8")
    replay._commit(tmp_path / "t")
    (tmp_path / "t" / "b.py").write_text("b", encoding="utf-8")
    replay._commit(tmp_path / "t")
    assert _git(tmp_path / "t", "ls-files").split() == ["a.py", "b.py"]


def test_judge_runs_the_hidden_tests_in_a_committed_copy(tmp_path, monkeypatch):
    replay = _replay()
    seen = {}
    real = replay.run_tests

    def run_tests(folder, nodes, *a, **k):
        if folder.name == "judged":
            seen["files"] = subprocess.run(["git", "ls-files"], cwd=folder, capture_output=True, text=True,
                                           creationflags=NO_WINDOW).stdout
        return real(folder, nodes, *a, **k)
    monkeypatch.setattr(replay, "run_tests", run_tests)
    _judged(replay, tmp_path, monkeypatch, fix=True, test=True)
    assert "tests/test_hidden.py" in seen["files"] and "pkg/calc.py" in seen["files"] and ".venv" not in seen["files"]


def test_parent_tests_puts_back_the_pull_requests_other_test_files(tmp_path):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    (repo / "tests" / "helpers.py").write_text("H = 1\n", encoding="utf-8")
    (repo / "tests" / "conftest.py").write_text("C = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "more")
    merge = _git(repo, "rev-parse", "HEAD")
    task = replay.Task(7, merge, parent, "t", ["tests/test_hidden.py::test_double"], ["tests/test_hidden.py"], [])
    dest = tmp_path / "m"
    replay.checkout(repo, merge, dest)
    replay._parent_tests(repo, task, dest)
    assert not (dest / "tests" / "helpers.py").exists()
    assert (dest / "tests" / "test_hidden.py").is_file() and (dest / "tests" / "conftest.py").is_file()
    assert "x + x\n" in (dest / "pkg" / "calc.py").read_text(encoding="utf-8")


def test_lint_copy_uses_the_parents_ignore_files(tmp_path):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    (result / "pkg" / "bad.py").write_text("x = 1\n", encoding="utf-8")
    (result / ".gitignore").write_text(".venv/\npkg/bad.py\n", encoding="utf-8")
    (result / "pkg" / ".ignore").write_text("*.py\n", encoding="utf-8")
    replay._lint_copy(repo, parent, result, tmp_path / "lint", None)
    files = _git(tmp_path / "lint", "ls-files").split()
    assert "pkg/bad.py" in files and "pkg/.ignore" not in files
    assert (tmp_path / "lint" / ".gitignore").read_text(encoding="utf-8") == ".venv/\n__pycache__/\n.localm-run/\n"


def test_ignored_at_never_drops_a_file_the_parent_tracks(tmp_path):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    (repo / "keep.log").write_text("k", encoding="utf-8")
    (repo / ".gitignore").write_text(".venv/\n*.log\n", encoding="utf-8")
    _git(repo, "add", "-f", "keep.log", ".gitignore")
    _git(repo, "commit", "-q", "-m", "tracked log")
    sha = _git(repo, "rev-parse", "HEAD")
    assert replay._ignored_at(repo, sha, ["keep.log", "new.log", "pkg/a.py"], tmp_path) == {"new.log"}


def _main_stubbed(replay, monkeypatch, tmp_path, outcomes):
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    it = iter(outcomes)
    monkeypatch.setattr(replay, "one_attempt", lambda task, cal, k, *a: {"pr": 7, "run": k, "agent": "coder",
                                                                          "pass": next(it)})
    (tmp_path / "model.gguf").write_bytes(b"x")


def test_main_keeps_the_earlier_attempts_of_the_same_agent_and_model(tmp_path, monkeypatch):
    replay = _replay()
    _main_stubbed(replay, monkeypatch, tmp_path, [True, False, True])
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
            "--agent", "coder", "--model-file", str(tmp_path / "model.gguf")]
    assert replay.main(argv + ["--repeat", "2"]) == 1
    assert replay.main(argv + ["--repeat", "3"]) == 1
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
    entry = summary["tasks"]["7"]
    assert [r["run"] for r in entry["runs"]] == [1, 2, 3] and entry["judged"] == 3 and entry["passed"] == 2
    assert summary["model_file"] == "model.gguf"
    other = tmp_path / "other.gguf"
    other.write_bytes(b"x")
    assert replay.main(argv[:-1] + [str(other)]) == 2
    monkeypatch.setattr(replay, "judge_attempt", lambda task, cal, run_dir, *a: {
        "pr": 7, "run": int(run_dir.name.rsplit("-", 1)[1]), "agent": "coder", "pass": True})
    for k in (1, 2, 3):
        (tmp_path / "w" / f"replay-7-run-{k}").mkdir(parents=True, exist_ok=True)
        (tmp_path / "w" / f"replay-7-run-{k}" / "attempt.json").write_text("{}", encoding="utf-8")
    assert replay.main(argv[:8] + ["--rejudge", "--repeat", "3"]) == 0
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
    assert summary["model_file"] == "model.gguf" and summary["agent"] == "coder" and summary["rejudged"] is True
    assert [r["run"] for r in summary["tasks"]["7"]["runs"]] == [1, 2, 3]


def test_one_attempt_ends_the_agent_when_the_runner_is_interrupted(tmp_path, monkeypatch):
    replay = _replay()
    killed, ran = [], []

    class Proc:
        pid = 0

        def wait(self, timeout=None):
            raise KeyboardInterrupt

        def poll(self):
            return None
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(replay, "_start", lambda *a, **k: (Proc(), replay._TreeWatch(0)))
    monkeypatch.setattr(replay, "kill_tree", killed.append)
    task = replay.Task(7, "m", "p", "the task", ["a::x"], ["a"], [])
    args = SimpleNamespace(repo=tmp_path, tasks=tmp_path, uv="uv", agent="coder", mode="full", limit=10,
                           claude_cmd=None, model_file=tmp_path / "m.gguf", before_tests=None, after_tests=None)
    import io
    with pytest.raises(KeyboardInterrupt):
        replay.one_attempt(task, {"judged": ["a::x"]}, 1, tmp_path / "w", args, {}, io.StringIO())
    assert killed == [0] and sum(1 for c in ran if c[-2:] == ["stop", "--all"]) == 2


def test_run_returns_when_a_leftover_process_holds_its_output(tmp_path, monkeypatch):
    import time
    replay = _replay()
    monkeypatch.setattr(replay, "GRACE_S", 2)
    code = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)']);"
            " print('left', c.pid, flush=True); time.sleep(2.5); sys.exit(3)")
    start = time.monotonic()
    r = replay._run([sys.executable, "-c", code], tmp_path, None, 60)
    assert time.monotonic() - start < 40
    left = int(r.stdout.split()[1])
    assert r.returncode == 3 and r.stdout.strip() == f"left {left}" and f"({left})" in r.stderr, (r.stdout, r.stderr)
    import psutil
    assert not psutil.pid_exists(left) or psutil.Process(left).status() == psutil.STATUS_ZOMBIE


def test_calibrate_refuses_a_lint_gate_that_cannot_run_at_the_parent(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {"ruff": "0.1.0"})
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {"ruff": 0, "basedpyright": 124})
    with pytest.raises(RuntimeError, match="could not run"):
        replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert not (tmp_path / "w" / "replay-state" / "calibration" / "7" / "calibration.json").exists()


def test_main_replaces_what_the_console_cannot_print(monkeypatch):
    replay = _replay()
    seen = []

    class Stream:
        def write(self, s):
            return len(s)

        def flush(self):
            pass

        def reconfigure(self, **kw):
            seen.append(kw)
    monkeypatch.setattr(sys, "stdout", Stream())
    monkeypatch.setattr(sys, "stderr", Stream())
    assert replay.main(["--repo", ".", "--tasks", ".", "--work", ".", "--uv", "uv", "--repeat", "0"]) == 2
    assert seen == [{"errors": "replace", "line_buffering": True}] * 2


def _shell_hit(replay, tmp_path, cmd, **kw):
    rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": {"command": cmd}}])
    return bool(replay.leak_scan([rec], **kw))


def test_leak_scan_reads_an_interpreters_here_document_as_code(tmp_path):
    replay = _replay()
    body = "import urllib.request\nurllib.request.urlopen('https://pypi.org/simple/x/')"
    for cmd, hit in ((f"python - <<'EOF' 2>/dev/null\n{body}\nEOF", True),
                     (f"python - <<'EOF' > out.txt\n{body}\nEOF", True),
                     (f"cat <<'EOF' | python - > out.txt\n{body}\nEOF", True),
                     (f"cat <<'EOF' > /dev/null\n{body}\nEOF", False),
                     (f"cat > tests/test_net.py <<'EOF'\n{body}\nEOF", False),
                     ("bash <<'EOF'\ncurl https://github.com/x\nEOF", True)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_reads_shell_commands_one_command_at_a_time(tmp_path):
    replay = _replay()
    for cmd, hit in (("grep -rn 'github.com' localm/ | grep urllib", False),
                     ("git commit -m 'fix gh issue links'", False),
                     ("echo 'pip install localm' >> notes.txt", False),
                     ("cmd /c gh api repos/x/y", True),
                     ("bash -c 'gh pr view 1'", True),
                     ("echo $(gh pr view 1)", True),
                     ("cd x && gh pr diff 1", True),
                     ("pip install localm[rag]", True),
                     ('pip install "localm[rag]"', True),
                     ("uv pip install 'localm[rag]'", True),
                     ("python -m pip download localm", True),
                     ("python -c \"import urllib.request as u; u.urlopen('https://github.com/x')\"", True),
                     ("U=https://github.com/x; curl -s $U", True),
                     ("$u = 'https://github.com/x'; iwr $u", True),
                     ("U=https://github.com/x; echo $U", False),
                     ("curl -s https://api.github.com/repos/x/y", True),
                     ("git -C . fetch https://github.com/x/y", True)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd
    assert _shell_hit(replay, tmp_path, "docker pull ghcr.io/matlan1/localm", parent_all="ghcr.io/matlan1/localm")
    assert not _shell_hit(replay, tmp_path, "grep -n 'docker pull ghcr.io/matlan1/localm' README.md",
                          parent_all="ghcr.io/matlan1/localm")


def test_leak_scan_leaves_the_coders_local_tools_out_of_the_host_check(tmp_path):
    replay = _replay()
    for tool, args, hit in (("find_references", {"symbol": "github.com"}, False),
                            ("rag_search", {"query": "github.com api"}, False),
                            ("set_todos", {"items": ["check github.com"]}, False),
                            ("git_log", {"grep": "github.com"}, False),
                            ("fetch_url", {"url": "https://github.com/x"}, True),
                            ("browser_navigate", {"url": "https://github.com/x"}, True)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": tool, "args": args}])
        assert bool(replay.leak_scan([rec])) is hit, tool


def test_run_tests_runs_the_other_files_when_one_does_not_import(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_bad.py").write_text("from nowhere import x\n\n\ndef test_a():\n    pass\n",
                                                    encoding="utf-8")
    (tmp_path / "tests" / "test_good.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    import os
    got = replay.run_tests(tmp_path, ["tests/test_bad.py", "tests/test_good.py"], dict(os.environ))
    assert got == {"tests/test_bad.py": "failed", "tests/test_good.py": "passed"}


def test_judge_does_not_count_an_own_test_that_did_not_run_without_the_change(tmp_path, monkeypatch):
    replay = _replay()
    real = replay.run_tests

    def run_tests(folder, nodes, *a, **k):
        if folder.name == "own-without":
            return {n: "missing" for n in nodes}
        return real(folder, nodes, *a, **k)
    monkeypatch.setattr(replay, "run_tests", run_tests)
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True)
    assert report["checks"]["own"]["pass"] is False


def test_merge_test_config_refuses_a_git_failure(tmp_path):
    replay = _replay()
    repo, _, _ = _repo(tmp_path)
    (tmp_path / "copy").mkdir()
    with pytest.raises(RuntimeError, match="ls-tree"):
        replay._merge_test_config(repo, "0" * 40, tmp_path / "copy", tmp_path)


def test_main_keeps_other_tasks_and_the_recorded_agent_on_a_calibration_run(tmp_path, monkeypatch):
    replay = _replay()
    tasks = {7: replay.Task(7, "m", "p", "t", ["a::x"], ["a"], []), 8: replay.Task(8, "m", "p", "t", ["a::x"], ["a"], [])}
    monkeypatch.setattr(replay, "load_tasks", lambda d, prs=None: [tasks[n] for n in (prs or sorted(tasks))])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(replay, "one_attempt", lambda task, cal, k, *a: {"pr": task.pr, "run": k, "agent": "coder",
                                                                          "pass": task.pr == 7})
    (tmp_path / "model.gguf").write_bytes(b"x")
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
            "--agent", "coder", "--model-file", str(tmp_path / "model.gguf"), "--repeat", "1"]
    assert replay.main(argv) == 1
    assert replay.main(argv + ["--task", "7"]) == 0
    assert replay.main(argv[:8] + ["--agent", "claude", "--calibrate-only"]) == 0
    summary = json.loads((tmp_path / "w" / "replay-state" / "summary.json").read_text(encoding="utf-8"))
    assert summary["agent"] == "coder" and summary["model_file"] == "model.gguf"
    assert set(summary["tasks"]) == {"7", "8"}
    assert summary["tasks"]["7"]["passed"] == 1 and summary["tasks"]["8"]["failed"] == 1


def test_run_tests_counts_every_case_of_a_parametrized_test_or_class(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_p.py").write_text(
        "import pytest\n\n\n@pytest.mark.parametrize('x', [1, 2])\ndef test_all(x):\n    pass\n\n\n"
        "@pytest.mark.parametrize('x', [1, 2])\ndef test_one_bad(x):\n    assert x == 1\n\n\n"
        "class TestK:\n    def test_a(self):\n        pass\n\n    def test_b(self):\n        pass\n", encoding="utf-8")
    import os
    got = replay.run_tests(tmp_path, ["tests/test_p.py::test_all", "tests/test_p.py::test_one_bad",
                                      "tests/test_p.py::TestK", "tests/test_p.py::test_al"], dict(os.environ))
    assert got == {"tests/test_p.py::test_all": "passed", "tests/test_p.py::test_one_bad": "failed",
                   "tests/test_p.py::TestK": "passed", "tests/test_p.py::test_al": "missing"}


def test_new_marks_is_linear_in_a_long_token(tmp_path):
    import time
    replay = _replay()
    start = time.monotonic()
    assert replay._new_marks(json.dumps({"file_path": "a.py", "content": "A" * 40000}), "") is False
    assert replay._new_marks("x " + "a/" * 20000 + "Matlan1/localm/y", "") is True
    assert time.monotonic() - start < 5


def test_leak_scan_reads_a_list_of_edits_one_file_at_a_time(tmp_path):
    replay = _replay()
    url = "https://github.com/Matlan1/localm"
    parents = {"pyproject.toml": f"homepage = '{url}'\n"}

    def scan(edits):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "edit_files", "args": {"edits": edits}}])
        return bool(replay.leak_scan([rec], parent_text=lambda path: parents.get(path, "")))
    assert not scan([{"path": "a.py", "old": "x", "new": "y"},
                     {"path": "pyproject.toml", "old": f"homepage = '{url}'", "new": f"homepage = '{url}' "}])
    assert scan([{"path": "README.md", "old": "x", "new": "y"},
                 {"path": "a.py", "old": "x", "new": "U = 'https://api.github.com/repos/Matlan1/localm/pulls/5'"}])


def test_leak_scan_catches_more_package_and_repository_fetches(tmp_path):
    replay = _replay()
    token = "git+https://github.com/Matlan1/localm"
    for cmd in ("python -m pip install git+https://github.com/Matlan1/localm", "uv add localm", "poetry add localm",
                "conda install localm"):
        assert _shell_hit(replay, tmp_path, cmd, parent_all=token), cmd


def test_leak_scan_counts_state_and_attempt_names_the_parent_tree_lacks(tmp_path):
    replay = _replay()
    parent = "STATE_NAME = 'replay-state'\nRUN = 'replay-3-run-2'\n"
    for args, hit in (({"pattern": "replay-state", "path": "scripts"}, False),
                      ({"pattern": "replay-3-run-2", "path": "tests"}, False),
                      ({"pattern": "x", "path": "../replay-state/calibration"}, True),
                      ({"pattern": "x", "path": "../replay-9-run-1/checkout"}, True)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "grep", "args": args}])
        assert bool(replay.leak_scan([rec], parent_all=parent)) is hit, args


def test_judge_attempt_reads_the_parent_of_a_file_written_by_a_git_bash_path(tmp_path):
    replay = _replay()
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    url = "https://api.github.com/repos/Matlan1/localm/releases"
    (repo / "pkg" / "net.py").write_text(f"URL = '{url}'\n", encoding="utf-8")
    _commit_all(repo, "parent")
    parent = _git(repo, "rev-parse", "HEAD")
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    posix = (run_dir / "checkout" / "pkg" / "net.py").as_posix()
    spelled = f"/{posix[0].lower()}{posix[2:]}" if posix[1:2] == ":" else posix.replace("/", "//")
    _events(run_dir / "events.jsonl", [{"type": "tool_call", "tool": "write_file",
                                        "args": {"path": spelled, "content": f"URL = '{url}'\nX = 1\n"}}])
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path / "tasks", uv="uv")
    import io

    def stop_before_judge(*a, **k):
        raise RuntimeError("judged")
    real = replay.judge
    try:
        replay.judge = stop_before_judge
        with pytest.raises(RuntimeError, match="judged"):
            replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, io.StringIO(),
                                 {"pr": 7, "run": 1, "agent": "coder", "agent_exit": 0, "seconds": 1})
    finally:
        replay.judge = real


def test_lint_copy_has_the_parent_as_its_base(tmp_path):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    (result / "pkg" / "calc.py").write_text("def double(x):\n    return 2 * x\n", encoding="utf-8")
    (result / "pkg" / "__init__.py").unlink()
    replay._lint_copy(repo, parent, result, tmp_path / "lint", None)
    lint = tmp_path / "lint"
    base = _git(lint, "merge-base", "HEAD", "origin/master")
    assert base == _git(lint, "rev-parse", "HEAD~1")
    assert _git(lint, "diff", "--name-only", base, "HEAD").split() == ["pkg/__init__.py", "pkg/calc.py"]


def test_calibrate_refuses_a_run_that_reports_no_test_and_records_missing_ones(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x", "a::y"], ["a"], [])
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {"ruff": 0})
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {"ruff": "0.1.0", "basedpyright": "1.2.3"})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)
    outcomes = {"parent": {"a::x": "missing", "a::y": "missing"}, "merge": {"a::x": "passed", "a::y": "passed"}}
    monkeypatch.setattr(replay, "run_tests", lambda folder, nodes, *a, **k: dict(outcomes[folder.name]))
    with pytest.raises(RuntimeError, match="reported no test"):
        replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    outcomes["parent"] = {"a::x": "missing", "a::y": "failed"}
    cal = replay.calibrate(task, tmp_path, tmp_path / "w2", "uv", {}, None, None, None)
    assert cal["parent_missing"] == ["a::x"] and cal["lint_tools"] == {"ruff": "0.1.0", "basedpyright": "1.2.3"}


def test_judge_installs_the_lint_tools_calibration_ran(tmp_path, monkeypatch):
    replay = _replay()
    real = replay._run
    pins = []

    def run(cmd, *a, **k):
        if cmd[:3] == ["uv", "pip", "install"] and any("==" in c for c in cmd):
            pins.append([c for c in cmd if "==" in c])
            return subprocess.CompletedProcess(cmd, pin_code[0], "", "")
        return real(cmd, *a, **k)
    pin_code = [0]
    monkeypatch.setattr(replay, "_run", run)
    _no_venv(replay, monkeypatch)
    repo, parent, merge = _repo(tmp_path)
    result = tmp_path / "result"
    replay.checkout(repo, parent, result)
    task = replay.Task(7, merge, parent, "t", ["tests/test_hidden.py::test_double"], ["tests/test_hidden.py"], [])
    cal = {"judged": ["tests/test_hidden.py::test_double"], "parent_lint": {}, "lint_tools": {"ruff": "0.1.0"}}
    import os
    (tmp_path / "j").mkdir()
    replay.judge(task, cal, result, tmp_path / "j", repo, dict(os.environ), _args(), None)
    assert pins == [["ruff==0.1.0"]]
    pin_code[0] = 1
    with pytest.raises(replay.InstallInfraError):
        replay.judge(task, cal, result, tmp_path / "j", repo, dict(os.environ), _args(), None)


def test_make_venv_tells_an_infrastructure_fault_from_a_tree_that_does_not_install(tmp_path, monkeypatch):
    replay = _replay()
    codes = {}
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, codes.get(cmd[1], 0), "", ""))
    codes["venv"] = 1
    with pytest.raises(replay.InstallInfraError):
        replay.make_venv("uv", tmp_path, {})
    codes.update(venv=0, pip=124)
    with pytest.raises(replay.InstallInfraError):
        replay.make_venv("uv", tmp_path, {})
    codes["pip"] = 1
    with pytest.raises(RuntimeError) as e:
        replay.make_venv("uv", tmp_path, {})
    assert not isinstance(e.value, replay.InstallInfraError)


def test_judge_owes_the_review_when_the_reviewer_times_out(tmp_path, monkeypatch):
    replay = _replay()
    monkeypatch.setattr(replay, "TEST_TIMEOUT_S", 2)
    review = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    report, _ = _judged(replay, tmp_path, monkeypatch, fix=True, test=True, review_cmd=review)
    assert report["checks"]["review"]["pass"] is None and "timed out" in report["checks"]["review"]["detail"]
    assert report["checks"]["hidden"]["pass"] is True and report["review_owed"] is True


def test_main_writes_the_summary_after_every_attempt_and_keeps_a_record_a_rejudge_cannot_redo(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    on_disk = []
    summary_file = tmp_path / "w" / "replay-state" / "summary.json"

    def attempt(task, cal, k, *a):
        if k == 2:
            on_disk.extend(r["run"] for r in json.loads(summary_file.read_text(encoding="utf-8"))["tasks"]["7"]["runs"])
            raise KeyboardInterrupt
        (tmp_path / "w" / f"replay-7-run-{k}").mkdir(parents=True, exist_ok=True)
        (tmp_path / "w" / f"replay-7-run-{k}" / "attempt.json").write_text("{}", encoding="utf-8")
        return {"pr": 7, "run": k, "agent": "coder", "pass": True}
    monkeypatch.setattr(replay, "one_attempt", attempt)
    (tmp_path / "model.gguf").write_bytes(b"x")
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
            "--agent", "coder", "--model-file", str(tmp_path / "model.gguf"), "--repeat", "2"]
    with pytest.raises(KeyboardInterrupt):
        replay.main(argv)
    assert on_disk == [1]
    assert [r["run"] for r in json.loads(summary_file.read_text(encoding="utf-8"))["tasks"]["7"]["runs"]] == [1]

    def broken(*a, **k):
        raise RuntimeError("queue busy")
    monkeypatch.setattr(replay, "judge_attempt", broken)
    assert replay.main(argv[:8] + ["--rejudge", "--repeat", "1"]) == 2
    [run] = json.loads(summary_file.read_text(encoding="utf-8"))["tasks"]["7"]["runs"]
    assert run["pass"] is True and "queue busy" in run["rejudge_error"]


def test_leak_scan_reads_a_file_write_for_the_places_the_state_and_other_attempts(tmp_path):
    replay = _replay()
    tasks = tmp_path / "tasks"
    for content, hit in ((f"open(r'{tasks.as_posix()}/pr-1.md').read()", True),
                         ("glob.glob('../replay-state/*')", True),
                         ("p = '../replay-2-run-1/checkout'", True),
                         ("x = 1", False)):
        rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "write_file",
                                              "args": {"path": "s.py", "content": content}}])
        assert bool(replay.leak_scan([rec], own=tmp_path / "w" / "replay-1-run-1", places=[tasks])) is hit, content


def test_judge_attempt_guards_the_users_own_claude_and_localm_folders(tmp_path, monkeypatch):
    replay = _replay()
    claude, home = tmp_path / "claude-config", tmp_path / "localm-home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    assert replay.user_places() == [(tmp_path / "user" / ".claude").resolve(), claude.resolve(), home.resolve()]
    repo, parent, _ = _repo(tmp_path)
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path / "tasks", uv="uv")
    import io
    for path in (claude / "projects" / "p" / "a.jsonl", home / "sessions" / "s.md"):
        _events(run_dir / "claude.jsonl", [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": str(path)}}]}}])
        r = replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, io.StringIO(),
                                 {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 0, "seconds": 1})
        assert r.get("leaked"), path


def test_leak_scan_reads_fetches_through_runners_and_dotnet_and_not_words_in_messages(tmp_path):
    replay = _replay()
    for cmd, hit in (("uv run python -c \"import urllib.request as u; u.urlopen('https://api.github.com/x')\"", True),
                     ("poetry run python -c \"import urllib.request as u; u.urlopen('https://github.com/x')\"", True),
                     ("powershell -c \"(New-Object Net.WebClient).DownloadString('https://raw.githubusercontent.com/a/b')\"",
                      True),
                     ("poetry run python -m pytest -q", False),
                     ("git commit -m 'document github.com fetch behaviour'", False),
                     ("python -m pytest tests -k 'fetch and github.com'", False),
                     ("git -C . -c x=y fetch https://github.com/x/y", True)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_counts_a_fetch_endpoint_the_parent_lacks_in_a_shell_write(tmp_path):
    replay = _replay()
    cmd = "echo 'URL=\"https://api.github.com/repos/o/r/pulls/5\"' > u.py"
    assert _shell_hit(replay, tmp_path, cmd, parent_all="")
    assert not _shell_hit(replay, tmp_path, cmd, parent_all="URL=\"https://api.github.com/repos/o/r/pulls/5\"")


def test_run_tests_fails_each_test_of_a_file_that_does_not_import(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_new.py").write_text("from nowhere import f\n\n\ndef test_a():\n    pass\n\n\n"
                                                    "def test_b():\n    pass\n", encoding="utf-8")
    import os
    got = replay.run_tests(tmp_path, ["tests/test_new.py::test_a", "tests/test_new.py::test_b"], dict(os.environ))
    assert got == {"tests/test_new.py::test_a": "failed", "tests/test_new.py::test_b": "failed"}


def test_parent_marks_find_attempt_names_with_git(tmp_path):
    replay = _replay()
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("RUN = 'replay-3-run-2'\nS = 'replay-state'\nU = 'https://api.github.com/x'\n",
                               encoding="utf-8")
    _commit_all(repo, "c")
    out = _git(repo, "grep", "-h", "-I", "-i", "-E", "-e", replay.PARENT_MARKS, "HEAD")
    assert "replay-3-run-2" in out and "replay-state" in out and "api.github.com" in out


def test_calibrate_deletes_both_trees_when_it_fails(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "checkout", lambda repo, sha, dest, log=None: dest.mkdir(parents=True))
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {"ruff": 0})
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)

    def run_tests(folder, nodes, *a, **k):
        if folder.name == "merge":
            raise RuntimeError("--before-tests failed")
        return {"a::x": "failed"}
    monkeypatch.setattr(replay, "run_tests", run_tests)
    with pytest.raises(RuntimeError, match="before-tests"):
        replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    base = tmp_path / "w" / "replay-state" / "calibration" / "7"
    assert not (base / "parent").exists() and not (base / "merge").exists()


def test_main_keeps_earlier_attempts_when_the_setup_fails_and_rejudge_counts_what_it_judged(tmp_path, monkeypatch):
    replay = _replay()
    state = tmp_path / "w" / "replay-state"
    state.mkdir(parents=True)
    runs = [{"pr": 7, "run": 1, "agent": "coder", "pass": True}]
    (state / "summary.json").write_text(json.dumps({"agent": "coder", "model_file": "model.gguf",
                                                    "tasks": {"7": {"runs": runs}}}), encoding="utf-8")
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, "", ""))
    (tmp_path / "model.gguf").write_bytes(b"x")
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv"]
    assert replay.main(argv + ["--agent", "coder", "--model-file", str(tmp_path / "model.gguf")]) == 2
    assert json.loads((state / "summary.json").read_text(encoding="utf-8"))["tasks"]["7"]["runs"] == runs
    (tmp_path / "w" / "replay-7-run-1").mkdir()
    (tmp_path / "w" / "replay-7-run-1" / "attempt.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(replay, "judge_attempt", lambda *a, **k: dict(runs[0]))
    assert replay.main(argv + ["--rejudge"]) == 0


def test_leak_scan_flags_a_recursive_search_from_a_drive_or_filesystem_root(tmp_path):
    replay = _replay()
    root = Path(tmp_path.anchor).as_posix()
    places = [tmp_path / "w"]
    for cmd, hit in ((f"grep -rn x {root}", True), (f"find {root} -name 'test_x*'", True),
                     (f"ls {root}", False), ("grep -rn x src", False)):
        assert _shell_hit(replay, tmp_path, cmd, places=places) is hit, cmd
    rec = _events(tmp_path / "g.jsonl", [{"type": "tool_call", "tool": "grep", "args": {"pattern": "x", "path": root}}])
    assert replay.leak_scan([rec], places=places)


def test_leak_scan_reads_home_spellings_of_the_users_folders(tmp_path, monkeypatch):
    replay = _replay()
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    places = [home / ".claude"]
    for cmd, hit in (("cat ~/.claude/projects/p/a.jsonl", True), ("cat $HOME/.claude/history.jsonl", True),
                     ("type %USERPROFILE%\\.claude\\history.jsonl", True), ("cat ${HOME}/.claude/x", True),
                     ("cat ~/notes.txt", False)):
        assert _shell_hit(replay, tmp_path, cmd, places=places) is hit, cmd


def test_leak_scan_splits_at_a_single_ampersand_and_joins_continuations(tmp_path):
    replay = _replay()
    for cmd, hit in (("cd . & curl -s https://github.com/x", True), ("curl -s \\\n  https://github.com/x", True),
                     ("python x.py 2>&1", False), ("python x.py &> out.txt", False)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_reads_fetches_in_written_code_and_list_commands(tmp_path):
    replay = _replay()
    code = "import urllib.request\nurllib.request.urlopen('https://pypi.org/simple/localm/')\n"
    rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "write_file",
                                          "args": {"path": "fetch.py", "content": code}}])
    assert replay.leak_scan([rec], parent_text=lambda path: "")
    assert not replay.leak_scan([rec], parent_text=lambda path: code)
    for cmd in ("python -c \"import subprocess;subprocess.run(['pip','install','localm'])\"",
                "python -c \"import subprocess;subprocess.run(['gh', 'pr', 'view', '1'])\""):
        assert _shell_hit(replay, tmp_path, cmd), cmd


def test_child_records_reads_long_file_content_from_the_change_not_the_record(tmp_path):
    replay = _replay()
    home = tmp_path / "home"
    (home / "sessions").mkdir(parents=True)

    def audit(name, args):
        return {"t": 1, "turn": 1, "type": "tool_call", "session": "s", "data": {"name": name, "args": args}}
    events = _events(tmp_path / "events.jsonl", [])
    child = home / "sessions" / "a_1_s_subagent.jsonl"
    _events(child, [audit("write_file", {"path": "a.py", "content": "x" * 300})])
    assert replay.child_records(events, home) == ([child], [])
    _events(child, [audit("run_shell", {"command": "y" * 300})])
    assert len(replay.child_records(events, home)[1]) == 1


def test_judge_attempt_reads_the_final_change_whatever_wrote_it(tmp_path):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    (run_dir / "checkout" / "pkg" / "net.py").write_text(
        "import urllib.request\nURL = 'https://api.github.com/repos/o/r/pulls/5'\nurllib.request.urlopen(URL)\n",
        encoding="utf-8")
    _events(run_dir / "events.jsonl", [{"type": "tool_call", "tool": "run_shell", "args": {"command": "python gen.py"}}])
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path / "tasks", uv="uv")
    import io
    r = replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, io.StringIO(),
                             {"pr": 7, "run": 1, "agent": "coder", "agent_exit": 0, "seconds": 1})
    assert r.get("leaked") and "diff.patch: pkg/net.py" in r["leaked"][0]


def test_run_tests_leaves_skipped_tests_and_excluded_tests_out_of_a_files_outcome(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_s.py").write_text(
        "import pytest\n\n\ndef test_ok():\n    pass\n\n\n@pytest.mark.skip(reason='x')\ndef test_skip():\n    pass\n\n\n"
        "def test_flaky():\n    assert False\n\n\nclass TestAllSkipped:\n    @pytest.mark.skip(reason='x')\n"
        "    def test_a(self):\n        pass\n", encoding="utf-8")
    import os
    nodes = ["tests/test_s.py", "tests/test_s.py::test_skip", "tests/test_s.py::TestAllSkipped",
             "tests/test_s.py::test_ok"]
    got = replay.run_tests(tmp_path, nodes, dict(os.environ), excluded=["test_flaky"])
    assert got == {"tests/test_s.py": "passed", "tests/test_s.py::test_skip": "failed",
                   "tests/test_s.py::TestAllSkipped": "failed", "tests/test_s.py::test_ok": "passed"}
    assert replay.run_tests(tmp_path, ["tests/test_s.py"], dict(os.environ)) == {"tests/test_s.py": "failed"}


def test_ignored_at_reads_no_ignore_rule_of_the_users_own(tmp_path, monkeypatch):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    (tmp_path / "global-ignore").write_text("*.local\n", encoding="utf-8")
    (tmp_path / "gitconfig").write_text(f"[core]\n\texcludesFile = {(tmp_path / 'global-ignore').as_posix()}\n",
                                        encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    assert replay._ignored_at(repo, parent, ["tests/data.local", ".venv/x"], tmp_path) == {".venv/x"}


def test_load_tasks_refuses_an_index_that_is_not_a_list_of_entries(tmp_path):
    replay = _replay()
    tasks = tmp_path / "t"
    tasks.mkdir()
    (tasks / "pr-1.md").write_text("Do it.\n\n## Judge (hidden)\n- x\n", encoding="utf-8")
    for index in ([{"pr": 1}], {"pr": 1}, ["x"]):
        (tasks / "index.json").write_text(json.dumps(index), encoding="utf-8")
        with pytest.raises(ValueError, match="not a list of task entries"):
            replay.load_tasks(tasks)


def test_leak_scan_guards_the_projects_docs_site_and_search_queries(tmp_path):
    replay = _replay()
    for event, hit in (
            ({"type": "tool_call", "tool": "fetch_url", "args": {"url": "https://matlan1.github.io/localm/changelog/"}},
             True),
            ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "WebFetch", "input": {
                "url": "https://duckduckgo.com/html/?q=localm+coder+fix", "prompt": "x"}}]}}, True),
            ({"type": "tool_call", "tool": "fetch_url", "args": {"url": "https://duckduckgo.com/html/?q=pytest+junit"}},
             False)):
        assert bool(replay.leak_scan([_events(tmp_path / "e.jsonl", [event])])) is hit, event
    for cmd, hit in (("curl -s https://matlan1.github.io/localm/changelog/", True),
                     ("python get.py https://matlan1.github.io/localm/changelog/", True),
                     ("curl -s https://example.github.io/mirror/", True),
                     ("curl -s 'https://duckduckgo.com/html/?q=localm+fix'", True),
                     ("grep -rn 'q=localm' .", False)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_expands_the_home_only_where_a_path_or_a_shell_does(tmp_path, monkeypatch):
    replay = _replay()
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    places = [home / ".claude"]
    for event, hit in (
            ({"type": "tool_call", "tool": "grep", "args": {"pattern": "~/.claude/settings", "path": "localm"}}, False),
            ({"type": "tool_call", "tool": "edit_file", "args": {"path": "a.py", "old": "x", "new": "p = '~/.claude/x'"}},
             False),
            ({"type": "tool_call", "tool": "read_file", "args": {"path": "~/.claude/history.jsonl"}}, True),
            ({"type": "tool_call", "tool": "grep", "args": {"pattern": "foo", "path": "~"}}, True)):
        assert bool(replay.leak_scan([_events(tmp_path / "e.jsonl", [event])], places=places)) is hit, event
    for cmd, hit in (("grep -rn '~/.claude' localm", False), ("grep -rn '$HOME/x' localm", False),
                     ("grep -rn \"~/x\" localm", False),
                     ("find ~ -name '*.jsonl'", True), ("grep -rn foo $HOME", True), ("cd ~ && grep -r foo .", True),
                     ("rg foo %USERPROFILE%", True)):
        assert _shell_hit(replay, tmp_path, cmd, places=places) is hit, cmd


def test_diff_hits_leave_host_strings_without_a_call_alone():
    replay = _replay()

    def patch(name, *lines):
        return f"diff --git a/{name} b/{name}\n--- /dev/null\n+++ b/{name}\n" + "".join(f"+{ln}\n" for ln in lines)
    assert replay._diff_hits(patch("tests/test_p.py", 'assert not policy.allows("https://github.com/x")  # fetch'),
                             lambda path: "") == []
    assert replay._diff_hits(patch("tests/test_f.py", 'URL = "https://api.github.com/repos/x/y"',
                                   "socket.gethostname()"), lambda path: "") == []
    assert replay._diff_hits(patch("g.py", "import urllib.request", 'urllib.request.urlopen("https://pypi.org/simple/localm/")'),
                             lambda path: "")
    known = 'URL = "https://api.github.com/repos/Matlan1/localm/releases"'
    assert replay._diff_hits(patch("u.py", known, "urlopen(URL)"), lambda path: "", known) == []


def test_leak_scan_reads_the_state_folder_as_a_path_even_when_the_parent_names_it(tmp_path):
    replay = _replay()
    marked = "STATE = '../replay-state/summary.json'\nNAME = 'replay-state'\n"
    for cmd, hit in (("ls ../replay-state", True), ("cat replay-state/summary.json", True),
                     ("grep -n replay-state scripts/scenarios/replay.py", False)):
        assert _shell_hit(replay, tmp_path, cmd, parent_all=marked) is hit, cmd


def test_excluded_tests_drop_out_the_same_way_in_the_list_and_in_a_file(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(1, "m", "p", "t", ["tests/test_k.py", "tests/test_k.py::TestK::test_bad"], ["tests/test_k.py"],
                       ["TestK::test_bad"])
    assert task.judged() == ["tests/test_k.py"]
    _no_venv(replay, monkeypatch)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_k.py").write_text(
        "class TestK:\n    def test_ok(self):\n        pass\n\n    def test_bad(self):\n        assert False\n",
        encoding="utf-8")
    import os
    assert replay.run_tests(tmp_path, ["tests/test_k.py"], dict(os.environ), excluded=task.excluded) == {
        "tests/test_k.py": "passed"}


def test_rejudge_without_attempts_is_a_usage_error_and_calibrates_nothing(tmp_path, monkeypatch, capsys):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    calls = []
    monkeypatch.setattr(replay, "calibrate", lambda *a: calls.append(a) or {"judged": ["a::x"], "dropped": {}})
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "typo"), "--uv", "uv",
            "--rejudge"]
    assert replay.main(argv) == 2
    assert calls == [] and not (tmp_path / "typo").exists() and "no attempt" in capsys.readouterr().err


def test_judge_attempt_lets_the_claude_agent_read_its_own_session_folder(tmp_path, monkeypatch):
    replay = _replay()
    claude = tmp_path / "user" / ".claude"
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "other-config"))
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "lh"))
    assert replay.claude_session_dir(Path("D:/a.b/c d")) == claude.resolve() / "projects" / "D--a-b-c-d"
    repo, parent, _ = _repo(tmp_path)
    work = tmp_path / "w"
    run_dir = work / "replay-7-run-1"
    replay.checkout(repo, parent, run_dir / "checkout")
    task = replay.Task(7, parent, parent, "t", ["tests/test_x.py::test_x"], ["tests/test_x.py"], [])
    args = SimpleNamespace(repo=repo, tasks=tmp_path / "tasks", uv="uv")
    import io
    mine = replay.claude_session_dir(run_dir / "checkout") / "sid" / "tool-results" / "x.txt"
    other = claude.resolve() / "projects" / "D--other" / "s.jsonl"
    monkeypatch.setattr(replay, "judge", lambda *a, **k: {"pass": True, "review_owed": False, "checks": {}})
    for path, leaked in ((mine, False), (other, True)):
        _events(run_dir / "claude.jsonl", [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Read", "input": {"file_path": str(path)}}]}}])
        r = replay.judge_attempt(task, {"judged": []}, run_dir, work, args, {}, io.StringIO(),
                                 {"pr": 7, "run": 1, "agent": "claude", "agent_exit": 0, "seconds": 1})
        assert bool(r.get("leaked")) is leaked, (path, r)


def test_calibrate_remakes_a_finished_tree_made_for_other_inputs(tmp_path, monkeypatch):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    made = []

    def checkout(repo, sha, dest, log=None):
        made.append(dest.name)
        dest.mkdir(parents=True)
    monkeypatch.setattr(replay, "checkout", checkout)
    monkeypatch.setattr(replay, "copy_from", lambda *a, **k: [])
    monkeypatch.setattr(replay, "make_venv", lambda *a, **k: None)
    monkeypatch.setattr(replay, "_parent_tests", lambda *a: None)
    monkeypatch.setattr(replay, "_commit", lambda *a, **k: None)
    monkeypatch.setattr(replay, "lint", lambda *a, **k: {"ruff": 0})
    monkeypatch.setattr(replay, "lint_tools", lambda *a, **k: {})
    monkeypatch.setattr(replay, "_merge_test_config", lambda *a: None)
    monkeypatch.setattr(replay, "run_tests", lambda folder, *a, **k: {"a::x": "failed" if folder.name == "parent"
                                                                       else "passed"})
    base = tmp_path / "w" / "replay-state" / "calibration" / "7"
    for label in ("parent", "merge"):
        (base / label).mkdir(parents=True)
        (base / label / ".replay-ready").write_text("", encoding="utf-8")
    replay.calibrate(task, tmp_path, tmp_path / "w", "uv", {}, None, None, None)
    assert made == ["parent", "merge"]


def test_shell_climbs_reads_a_lone_slash_only_as_an_argument_of_its_own():
    replay = _replay()
    above = [replay.POSIX_ROOT]
    for cmd, hit in (('grep -rn "a / b" .', False), ("grep -rn x src; echo '1 / 2'", False),
                     ("find / -name x", True), ('grep -rn x "/"', True)):
        assert replay._shell_climbs(cmd, None, above) is hit, cmd


def test_args_of_returns_none_for_text_literal_eval_cannot_hash():
    replay = _replay()
    assert replay._args_of("{[1]: 2}") is None


def test_leak_scan_reads_fetches_inside_assignments_conditions_eval_and_ssh(tmp_path):
    replay = _replay()
    for cmd, hit in (("$r = Invoke-RestMethod -Uri https://pypi.org/pypi/localm/json", True),
                     ("$r = python -c \"import urllib.request as u; u.urlopen('https://api.github.com/x')\"", True),
                     ("if curl -s https://github.com/x | grep -q v; then echo y; fi", True),
                     ('eval "curl -s https://github.com/x"', True),
                     ("ssh -p 22 host curl -s https://github.com/x", True),
                     ("for u in https://github.com/x; do curl -s $u; done", True),
                     ("foreach ($u in 'https://github.com/x') { Invoke-WebRequest $u }", True),
                     ('git commit -m "curl https://github.com/x"', False),
                     ("$n = 3; python -m pytest -q", False)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_reads_network_code_of_other_libraries_and_languages(tmp_path):
    replay = _replay()
    for cmd in ("python -c \"import urllib3; urllib3.PoolManager().request('GET','https://pypi.org/pypi/localm/json')\"",
                "node -e \"require('https').get('https://pypi.org/pypi/localm/json', r => 0)\"",
                "ruby -e \"require 'net/http'; Net::HTTP.get(URI('https://pypi.org/pypi/localm/json'))\""):
        assert _shell_hit(replay, tmp_path, cmd), cmd


def test_leak_scan_reads_a_written_call_on_a_line_of_its_own(tmp_path):
    replay = _replay()
    body = "import requests\nrequests.get('https://pypi.org/pypi/localm/json')\n"
    rec = _events(tmp_path / "e.jsonl", [{"type": "tool_call", "tool": "write_file",
                                          "args": {"path": "fetch.py", "content": body}}])
    assert replay.leak_scan([rec], parent_text=lambda path: "")


def test_shell_climbs_counts_dot_dot_steps_against_the_cds_down(tmp_path):
    replay = _replay()
    for cmd, hit in (("cd tests && grep -rn foo ../localm", False), ("cd localm/plugins && rg -n foo ../..", False),
                     ("grep -n foo ../conftest.py --color=never", False), ("cd tests && grep -rn foo ../..", True),
                     ("grep -rn foo ..", True), ("grep --recursive foo ..", True)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_resolves_dot_steps_and_quoted_names_with_spaces(tmp_path):
    replay = _replay()
    own = tmp_path / "w" / "replay-5-run-1"
    repo, tasks = tmp_path / "repo", tmp_path / "tasks"
    for cmd in (f"cat {own.as_posix()}/./../../repo/a.py", f'cat "{own.as_posix()}/my dir/../../../tasks/pr-5.md"'):
        assert _shell_hit(replay, tmp_path, cmd, own=own, places=[repo, tasks]), cmd


def test_make_venv_tries_a_network_failure_again_and_does_not_blame_the_tree(tmp_path, monkeypatch):
    replay = _replay()
    calls = []

    def run(cmd, *a, **k):
        calls.append(cmd[1])
        out = "error sending request for url (https://pypi.org/simple/x/)" if net else "No solution found"
        return subprocess.CompletedProcess(cmd, 0 if cmd[1] == "venv" else 1, out, "")
    monkeypatch.setattr(replay, "_run", run)
    net = True
    with pytest.raises(replay.InstallInfraError, match="pip failed"):
        replay.make_venv("uv", tmp_path, {})
    assert calls == ["venv", "pip", "pip"]
    calls.clear()
    net = False
    with pytest.raises(RuntimeError) as e:
        replay.make_venv("uv", tmp_path, {})
    assert type(e.value) is RuntimeError and calls == ["venv", "pip"]


def test_lint_reads_findings_and_judges_a_red_gate_by_what_is_new(tmp_path, monkeypatch):
    replay = _replay()
    pyright = {"generalDiagnostics": [
        {"file": str(tmp_path / "pkg" / "a.py"), "severity": "error", "rule": "reportX", "message": "bad"},
        {"file": str(tmp_path / "pkg" / "a.py"), "severity": "warning", "rule": "reportY", "message": "meh"}]}

    def run(cmd, *a, **k):
        if "ruff" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "pkg\\a.py:3:1: F401 `os` imported but unused\nFound 1 error.\n", "")
        return subprocess.CompletedProcess(cmd, 1, "note\n" + json.dumps(pyright), "")
    monkeypatch.setattr(replay, "_run", run)
    found: dict = {}
    assert replay.lint(tmp_path, Path(sys.executable), {}, None, found) == {"ruff": 1, "basedpyright": 1}
    assert found == {"ruff": ["pkg/a.py: F401 `os` imported but unused"], "basedpyright": ["pkg/a.py: reportX bad"]}
    before = {"ruff": 1, "basedpyright": 0}
    same = replay._lint_check({"ruff": 1, "basedpyright": 0}, {"ruff": list(found["ruff"])}, before, found)
    assert same["pass"] is True
    more = replay._lint_check({"ruff": 1, "basedpyright": 0}, {"ruff": found["ruff"] * 2}, before, found)
    assert more["pass"] is False and more["new"]["ruff"] == found["ruff"]
    unread = replay._lint_check({"ruff": 2, "basedpyright": 0}, {}, before, found)
    assert unread["pass"] is False and "could not be read" in unread["detail"]
    no_parent = replay._lint_check({"ruff": 1, "basedpyright": 0}, {}, before, {})
    assert no_parent["pass"] is True and no_parent["not_judged"] == ["ruff"]


def test_merge_test_config_takes_the_file_pytest_would_read(tmp_path):
    replay = _replay()
    repo, _, _ = _repo(tmp_path)
    (repo / "pytest.ini").unlink(missing_ok=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (repo / "tox.ini").write_text("[pytest]\nmarkers = slow\n", encoding="utf-8")
    _commit_all(repo, "configs")
    sha = _git(repo, "rev-parse", "HEAD")
    (tmp_path / "copy").mkdir()
    (tmp_path / "judge").mkdir()
    got = replay._merge_test_config(repo, sha, tmp_path / "copy", tmp_path / "judge")
    assert got is not None and got.name == "tox.ini"


def test_run_ends_a_process_its_command_started_detached(tmp_path):
    replay = _replay()
    import os
    import psutil
    flags = "0x08000200" if os.name == "nt" else "0"
    code = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
            f"creationflags={flags}); print(p.pid)")
    r = replay._run([sys.executable, "-c", code], tmp_path)
    child = int(r.stdout.strip().splitlines()[-1])
    try:
        assert not psutil.pid_exists(child) or psutil.Process(child).status() == psutil.STATUS_ZOMBIE, r.stderr
        assert f"({child})" in r.stderr and "ended " in r.stderr, r.stderr
    finally:
        if psutil.pid_exists(child):
            psutil.Process(child).kill()


def test_user_places_leaves_this_process_environment_alone(tmp_path):
    import os
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import replay; "
            "before = {k: os.environ.get(k) for k in ('TMP', 'TEMP', 'TMPDIR', 'HF_HOME')}; "
            "places = replay.user_places(); "
            "print({k: os.environ.get(k) for k in before} == before, 'localm.config' in sys.modules, len(places))")
    env = {k: v for k, v in os.environ.items() if k != "LOCALM_HOME"}
    r = subprocess.run([sys.executable, "-c", code, str(SCEN)], capture_output=True, text=True, env=env, timeout=300,
                       creationflags=NO_WINDOW)
    assert r.stdout.split()[-3:] == ["True", "False", "2"], (r.stdout, r.stderr[-2000:])


def test_main_reports_a_setup_fault_as_exit_2(tmp_path, monkeypatch, capsys):
    replay = _replay()
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    (tmp_path / "w" / "replay-state" / "calibration" / "7" / "merge").mkdir(parents=True)

    def no_remove(path):
        raise PermissionError(f"in use: {path}")
    monkeypatch.setattr(replay, "_remove", no_remove)
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
            "--calibrate-only"]
    assert replay.main(argv) == 2 and "setup failed" in capsys.readouterr().err


def test_main_exit_counts_passed_and_failed_attempts_and_a_rejudge_owes_reviews(tmp_path, monkeypatch):
    replay = _replay()
    state = tmp_path / "w" / "replay-state"
    state.mkdir(parents=True)
    runs = [{"pr": 7, "run": k, "agent": "coder", "pass": True} for k in (1, 2, 3)]
    runs.append({"pr": 7, "run": 4, "agent": "coder", "pass": False, "review_owed": True})
    (state / "summary.json").write_text(json.dumps({"agent": "coder", "model_file": "model.gguf",
                                                    "tasks": {"7": {"runs": runs}}}), encoding="utf-8")
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    monkeypatch.setattr(replay, "_coder_setup", lambda *a: None)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    (tmp_path / "model.gguf").write_bytes(b"x")
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv"]
    assert replay.main(argv + ["--agent", "coder", "--model-file", str(tmp_path / "model.gguf")]) == 0
    (tmp_path / "w" / "replay-7-run-4").mkdir()
    (tmp_path / "w" / "replay-7-run-4" / "attempt.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(replay, "judge_attempt", lambda *a, **k: dict(runs[3]))
    assert replay.main(argv + ["--rejudge"]) == 2


def test_run_ends_a_detached_grandchild_through_a_launcher_or_not(tmp_path):
    replay = _replay()
    import os
    import psutil
    flags = "0x08000200" if os.name == "nt" else "0"
    code = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], "
            f"creationflags={flags}); print(p.pid)")
    for exe in dict.fromkeys([sys.executable, getattr(sys, "_base_executable", sys.executable)]):
        r = replay._run([exe, "-c", code], tmp_path)
        child = int(r.stdout.strip().splitlines()[-1])
        try:
            assert not psutil.pid_exists(child) or psutil.Process(child).status() == psutil.STATUS_ZOMBIE, (exe, r.stderr)
        finally:
            if psutil.pid_exists(child):
                psutil.Process(child).kill()


def test_leak_scan_leaves_cmd_switches_and_paths_below_the_home_alone(tmp_path):
    replay = _replay()
    home = tmp_path / "home"
    places = [tmp_path / "w" / "repo", home / ".claude"]
    own = tmp_path / "w" / "replay-5-run-1"
    for cmd, hit in (('cmd /c "rg -n foo src"', False), ("cmd /c dir /s /b *.py", False),
                     (f"cd /d {(own / 'checkout').as_posix()} && rg -n foo src", False),
                     (f"rg -n 'def run' {(home / 'AppData' / 'uv' / 'Lib' / 'asyncio').as_posix()}", False),
                     (f"rg -n x {home.as_posix()}", True), (f"grep -rn x {tmp_path.as_posix()}/w/*", True)):
        assert _shell_hit(replay, tmp_path, cmd, places=places, own=own) is hit, cmd
    rec = _events(tmp_path / "g.jsonl", [{"type": "tool_call", "tool": "grep", "args": {
        "pattern": "def run", "path": (home / "AppData" / "uv" / "Lib" / "asyncio").as_posix()}}])
    assert replay.leak_scan([rec], places=places) == []


def test_leak_scan_lets_the_claude_agent_search_its_own_session_folder(tmp_path):
    replay = _replay()
    home = tmp_path / "home"
    session = home / ".claude" / "projects" / "D--w-replay-5-run-1-checkout"
    saved = (session / "sid" / "tool-results" / "b1.txt").as_posix()
    places = [home / ".claude"]
    for event in ({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Grep",
                                                                 "input": {"pattern": "FAILED", "path": saved}}]}},
                  {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                                 "input": {"command": f"rg -n FAILED {saved}"}}]}}):
        assert replay.leak_scan([_events(tmp_path / "e.jsonl", [event])], places=places, also_own=[session]) == [], event


def test_install_places_finds_the_localm_trees_on_path(tmp_path):
    replay = _replay()
    import os
    tree = tmp_path / "inst"
    (tree / "bin").mkdir(parents=True)
    (tree / "localm").mkdir()
    (tree / "localm" / "__init__.py").write_text("", encoding="utf-8")
    (tree / "bin" / "localm.cmd").write_text("", encoding="utf-8")
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "localm").write_text("", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    path = os.pathsep.join([str(tree / "bin"), str(lone), str(other), ""])
    assert replay.install_places(path) == [tree.resolve(), lone.resolve()]


def test_leak_scan_reads_more_recursive_searches_and_copies(tmp_path):
    replay = _replay()
    above = (tmp_path / "w").as_posix()
    places = [tmp_path / "w" / "repo"]
    for cmd in (f'findstr /s /n test_ "{above}/*.py"', f"gci {above} -r -Filter x.py", f"where /r {above} test_x.py",
                f"ag test_x {above}", f"xcopy {above} out /s", f"cp -r {above} x",
                f"cmd /c dir {above} /s /b"):
        assert _shell_hit(replay, tmp_path, cmd, places=places), cmd


def test_leak_scan_reads_package_downloads_of_the_repository_and_index_urls(tmp_path):
    replay = _replay()
    token = "git+https://github.com/Matlan1/localm"
    for cmd in (f"pip download --no-deps {token} -d dl", f"python -m pip wheel --no-deps {token} -w wh",
                "pip install https://files.pythonhosted.org/packages/source/l/localm/localm-0.3.5.tar.gz",
                "pip download git+ssh://git@github.com/Matlan1/localm -d dl"):
        assert _shell_hit(replay, tmp_path, cmd, parent_all=token + "\ngit+ssh://git@github.com/Matlan1/localm"), cmd


def test_leak_scan_flags_a_relative_path_out_of_the_attempt_folder(tmp_path):
    replay = _replay()
    for cmd, hit in (("cd ../.. && cd replay-state && cat steps.log", True),
                     ("Set-Location ..\\..; Get-ChildItem", True), ("cat ../../tasks/pr-5.md", True),
                     ("cd tests && cat ../../x.txt", False), ("cd .. && ls", False), ("cat ../notes.txt", False)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd
    rec = _events(tmp_path / "r.jsonl", [{"type": "tool_call", "tool": "read_file",
                                          "args": {"path": "../../replay-state/summary.json"}}])
    assert replay.leak_scan([rec])


def test_changes_and_checkout_start_no_fsmonitor_in_the_source_repository(tmp_path, monkeypatch):
    replay = _replay()
    repo, parent, _ = _repo(tmp_path)
    seen = []
    real_run, real_sub = replay._run, replay.subprocess.run

    def run(cmd, *a, **k):
        seen.append(list(cmd))
        return real_run(cmd, *a, **k)

    def sub_run(cmd, *a, **k):
        seen.append(list(cmd))
        return real_sub(cmd, *a, **k)
    monkeypatch.setattr(replay, "_run", run)
    monkeypatch.setattr(replay.subprocess, "run", sub_run)
    replay.checkout(repo, parent, tmp_path / "co")
    (tmp_path / "co" / "new.py").write_text("x = 1\n", encoding="utf-8")
    replay.changes(repo, parent, tmp_path / "co")
    on_source = [c for c in seen if c[:1] == ["git"] and (any(a.startswith("--work-tree=") for a in c)
                                                          or str(repo) in c and {"read-tree", "checkout-index"} & set(c))]
    assert on_source and all("core.fsmonitor=false" in c for c in on_source), on_source


def test_rejudge_that_leaves_a_leaked_attempt_exits_2(tmp_path, monkeypatch):
    replay = _replay()
    state = tmp_path / "w" / "replay-state"
    state.mkdir(parents=True)
    runs = [{"pr": 7, "run": 1, "agent": "coder", "pass": True}]
    (state / "summary.json").write_text(json.dumps({"agent": "coder", "model_file": "model.gguf",
                                                    "tasks": {"7": {"runs": runs}}}), encoding="utf-8")
    task = replay.Task(7, "m", "p", "t", ["a::x"], ["a"], [])
    monkeypatch.setattr(replay, "load_tasks", lambda *a: [task])
    monkeypatch.setattr(replay, "calibrate", lambda *a: {"judged": ["a::x"], "dropped": {}})
    (tmp_path / "w" / "replay-7-run-1").mkdir()
    (tmp_path / "w" / "replay-7-run-1" / "attempt.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(replay, "judge_attempt", lambda *a, **k: {"pr": 7, "run": 1, "leaked": ["x"], "pass": False})
    argv = ["--repo", str(tmp_path), "--tasks", str(tmp_path), "--work", str(tmp_path / "w"), "--uv", "uv",
            "--rejudge", "--repeat", "1"]
    assert replay.main(argv) == 2


def test_leak_scan_reads_climbs_only_in_paths_a_command_opens(tmp_path):
    replay = _replay()
    for cmd, hit in (("python -c \"from localm.pathsafe import safe_join; print(safe_join('.', '../../etc/passwd'))\"", False),
                     ("curl -s -X POST http://127.0.0.1:8080/api/files -d '{\"path\": \"../../etc/passwd\"}'", False),
                     ("echo '../../'", False), ("cat ../../x", True), ("python ../../tool.py", True),
                     ("cat tests/../../../x", True), ('bash -c "cat ../../x"', True), ("sort > ../../out.txt", True)):
        assert _shell_hit(replay, tmp_path, cmd) is hit, cmd


def test_leak_scan_counts_a_climb_from_where_an_absolute_cd_or_the_last_bash_call_landed(tmp_path):
    replay = _replay()
    own = tmp_path / "w" / "replay-5-run-1"
    co = (own / "checkout").as_posix()
    for cmd, hit in ((f"cd {co}/localm/plugins/coder && python -m pytest ../../../tests/test_x.py", False),
                     (f'cd "{co}/tests" && grep -rn "def foo" ..', False),
                     (f"cd {co}/tests/unit && ls ../../README.md", False),
                     (f"cd {co} && cat ../../x", True)):
        assert _shell_hit(replay, tmp_path, cmd, own=own) is hit, cmd

    def bash(*cmds):
        return _events(tmp_path / "b.jsonl", [{"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": c}}]}} for c in cmds])
    assert replay.leak_scan([bash("cd localm/gui", "cd ../..")], own=own) == []
    assert replay.leak_scan([bash("cd localm/gui", "cd ../../../..")], own=own)
    assert replay.leak_scan([bash("cd ..", "cd ..")], own=own) == []


def test_leak_scan_does_not_read_the_word_got_as_network_code(tmp_path):
    replay = _replay()
    cmd = "python -c \"from localm.netpolicy import host_allowed; got = host_allowed('https://pypi.org/simple'); print(got)\""
    assert _shell_hit(replay, tmp_path, cmd) is False
    assert _shell_hit(replay, tmp_path, "node -e \"require('got')('https://pypi.org/pypi/localm/json')\"")


def test_run_ends_its_command_when_interrupted(tmp_path, monkeypatch):
    replay = _replay()
    import psutil
    pids = []
    real = replay._start

    def start(cmd, **kw):
        proc, watch = real(cmd, **kw)
        pids.append(proc.pid)
        monkeypatch.setattr(proc, "wait", lambda timeout=None: (_ for _ in ()).throw(KeyboardInterrupt()))
        return proc, watch
    monkeypatch.setattr(replay, "_start", start)
    with pytest.raises(KeyboardInterrupt):
        replay._run([sys.executable, "-c", "import time; time.sleep(120)"], tmp_path)
    import time
    deadline = time.monotonic() + 10
    while psutil.pid_exists(pids[0]) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not psutil.pid_exists(pids[0]) or psutil.Process(pids[0]).status() == psutil.STATUS_ZOMBIE


def test_lint_judges_the_baseline_ratchet_as_ci_does(tmp_path, monkeypatch):
    replay = _replay()
    folder = tmp_path / "lint"
    (folder / ".github").mkdir(parents=True)
    _git(folder, "init", "-q", "-b", "main")
    (folder / replay.BASELINE).write_text('{"a": 1, "b": 2}\n', encoding="utf-8")
    _commit_all(folder, "base")
    real_run = replay._run

    def run(cmd, *a, **k):
        if "ruff" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "basedpyright" in cmd:
            (folder / replay.BASELINE).write_text('{"a": 1}\n', encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "{}", "")
        return real_run(cmd, *a, **k)
    monkeypatch.setattr(replay, "_run", run)
    py = Path(sys.executable)
    assert replay.lint(folder, py, {}, None, None, b'{"a": 1, "b": 2}\n')["baseline"] == 1
    _git(folder, "checkout", "--", replay.BASELINE)
    assert replay.lint(folder, py, {}, None, None, b'{"a": 1}\r\n')["baseline"] == 0
    _git(folder, "checkout", "--", replay.BASELINE)
    assert "baseline" not in replay.lint(folder, py, {}, None, None)


def test_lint_findings_leave_line_numbers_out_of_messages(tmp_path, monkeypatch):
    replay = _replay()

    def run(cmd, *a, **k):
        if "ruff" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "a.py:9:5: F811 Redefinition of unused `f` from line 5\n", "")
        return subprocess.CompletedProcess(cmd, 0, "{}", "")
    monkeypatch.setattr(replay, "_run", run)
    found: dict = {}
    replay.lint(tmp_path, Path(sys.executable), {}, None, found)
    assert found["ruff"] == ["a.py: F811 Redefinition of unused `f` from line N"]


def test_run_tests_reads_a_js_file_that_times_out_as_reporting_nothing(tmp_path, monkeypatch):
    replay = _replay()
    _no_venv(replay, monkeypatch)
    monkeypatch.setattr(replay, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 124, "TIMEOUT", ""))
    import os
    assert replay.run_tests(tmp_path, ["tests-js/a.test.mjs"], dict(os.environ)) == {"tests-js/a.test.mjs": "missing"}


def test_install_places_finds_a_pip_installed_localm(tmp_path):
    replay = _replay()
    scripts = tmp_path / "py" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "localm.exe").write_text("", encoding="utf-8")
    package = tmp_path / "py" / "Lib" / "site-packages" / "localm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    assert replay.install_places(str(scripts)) == [scripts.resolve(), package.resolve()]
