# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/write_missed_tests_summary.py: a night's failed test files the changes did not select."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_GIT = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


@pytest.fixture
def script(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "write_missed_tests_summary", REPO_ROOT / "scripts" / "write_missed_tests_summary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.affected_tests, "REPO", tmp_path / "repo")
    for name, value in {"GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "9", "GITHUB_REF_NAME": "master",
                        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}.items():
        monkeypatch.setenv(name, value)
    return mod


@pytest.fixture
def night(script, tmp_path):
    """main() on a checkout where localm/a.py changed since the last night; *failed* tests."""
    repo, out = tmp_path / "repo", tmp_path / "shard-out"

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                              env={**os.environ, **_GIT}).stdout.strip()
    for rel, text in {"localm/__init__.py": "", "localm/a.py": "", "tests/test_a.py": "import localm.a\n",
                      "tests/test_borrows.py": "from tests.test_a import x\n", "tests/test_far.py": ""}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "last night")
    base = git("rev-parse", "HEAD")
    (repo / "localm" / "a.py").write_text("X = 1\n", encoding="utf-8")
    git("commit", "-qam", "a change")

    def run(failed, runs=None):
        out.mkdir()
        lines = [["tests/test_ok.py::test_a", "passed"], *([f"{t}::test_x", "failed"] for t in failed),
                 {"exit": 1 if failed else 0}]
        (out / "results-1.jsonl").write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
        listed = [{"id": number, "display_title": "nightly daily", "status": "completed", "conclusion": ended,
                   "head_sha": sha, "created_at": f"2026-12-24T0{number}:00:00Z"}
                  for number, ended, sha in ((8, "cancelled", "0" * 40), (7, "success", "0" * 40),
                                             (6, "failure", base))] if runs is None else runs
        assert script.main([str(out)], lambda path: {"workflow_runs": listed if "event=schedule" in path else []}) == 0
        summary = tmp_path / "summary.md"
        return summary.read_text(encoding="utf-8") if summary.exists() else None
    return run


def test_the_failures_no_change_selected_are_counted_and_the_borrowers_named(night):
    text = night(["tests/test_a.py", "tests/test_borrows.py", "tests/test_far.py"])
    assert "Failed test files: 3." in text and ": 2. Of these, importing a selected test file: 1." in text
    assert text.splitlines()[-2:] == ["- `tests/test_borrows.py` imports `tests/test_a.py`", "- `tests/test_far.py`"]


def test_a_night_without_a_failure_says_so(night):
    assert "No test file failed." in night([])


def test_without_an_earlier_night_nothing_is_counted(night):
    assert "no earlier nightly run" in night(["tests/test_a.py"], runs=[])


def test_an_unreadable_answer_is_a_warning_and_no_figure(night, capsys):
    assert night(["tests/test_a.py"], runs=[{"id": 7}]) is None
    assert "::warning::" in capsys.readouterr().out


def test_the_night_writes_the_results_the_count_reads():
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    tests = next(s["run"] for s in jobs["test-shard"]["steps"] if s.get("name") == "Tests (this shard)")
    assert "--shard-results-out shard-out/results-${{ matrix.shard }}.jsonl" in tests
    step = next(s for s in jobs["test"]["steps"] if "write_missed_tests_summary.py" in s.get("run", ""))
    assert step["continue-on-error"] is True and "always()" in step["if"] and "inputs.nightly" in step["if"]
    assert jobs["test"]["permissions"] == {"actions": "read", "contents": "read"}
