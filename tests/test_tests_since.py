# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/tests_since.py: a pull request that names a commit with a finished
test matrix is tested from there on, plus what failed there; any other line
is refused."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SHA = "a" * 40


def _load(name):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(REPO / "scripts"))
    return mod


ts = _load("tests_since")
rat = _load("run_affected_tests")


def _event(line):
    return {"pull_request": {"body": f"What changed\n\n{line}\r\n\nmore"}}


def _api(conclusions, logs=None, sha=SHA):
    jobs = [{"id": n, "name": name, "conclusion": c} for n, (name, c) in enumerate(conclusions.items())]

    def api(path, text=False):
        if path.endswith("/logs"):
            return (logs or {})[jobs[int(path.split("/")[-2])]["name"]]
        if "/jobs?" in path:
            return {"jobs": jobs}
        return {"workflow_runs": [{"id": 7, "head_sha": sha}]}
    return api


def _matrix(**changed):
    out = {f"tests ({os}, shard {i}/2)": "success" for os in ts.OSES for i in (1, 2)}
    out["Lint (ruff)"] = "failure"
    for key, value in changed.items():
        os, i = key.split("_")
        out[f"tests ({os}-latest, shard {i}/2)"] = value
    return out


def _resolve(event, api, ancestor=True):
    return ts.resolve(event, "o/r", api, lambda sha: ancestor)


def test_without_the_line_the_selection_starts_at_master():
    def api(*a, **k):
        raise AssertionError("the API was asked")
    assert _resolve({"pull_request": {"body": None}}, api) == {"base": "origin/master", "also": []}


def test_a_finished_matrix_gives_the_base_and_the_files_that_failed_there():
    log = ("2026-12-16T11:40:00.1Z tests\\test_version.py:12: AssertionError\n"
           "2026-12-16T11:40:00.1Z \x1b[1mtests/test_gui.py\x1b[0m:173: \n"
           "2026-12-16T11:40:00.1Z localm/config.py:5: ValueError\n"
           "2026-12-16T11:40:00.1Z tests/test_gone_since.py:1: AssertionError\n")
    api = _api(_matrix(windows_2="failure"), {"tests (windows-latest, shard 2/2)": log})
    assert _resolve(_event(f"Tests already run at: {SHA}"), api) == {
        "base": SHA, "also": ["tests/test_gui.py", "tests/test_version.py"]}


@pytest.mark.parametrize("changed", [{"windows_1": "cancelled"}, {"ubuntu_2": "skipped"},
                                     {"ubuntu_1": None}])
def test_an_unfinished_matrix_is_refused(changed):
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        _resolve(_event(f"Tests already run at: {SHA}"), _api(_matrix(**changed)))


def test_a_matrix_with_a_missing_shard_or_system_is_refused():
    full = _matrix()
    for gone in (["tests (windows-latest, shard 1/2)"],
                 ["tests (ubuntu-latest, shard 1/2)", "tests (ubuntu-latest, shard 2/2)"]):
        with pytest.raises(ts.Refused, match="no finished test matrix"):
            _resolve(_event(f"Tests already run at: {SHA}"),
                     _api({k: v for k, v in full.items() if k not in gone}))


def _chain(gate=None, named="b" * 40, plan="success", base=None):
    """The API of two runs: *SHA* ran the gate from commit bbb, which ran the matrix."""
    gate_jobs = {f"Python PR gate, tests ({os}, shard 1/1)": "success" for os in ts.OSES}
    gate_jobs.update(gate or {})
    gate_jobs["Python PR gate, plan (lock, hygiene, ruff, selection)"] = plan
    runs = {SHA: gate_jobs, "b" * 40: _matrix() if base is None else base}
    names = [(sha, n, c) for sha, js in runs.items() for n, c in js.items()]

    def api(path, text=False):
        if path.endswith("/logs"):
            name = names[int(path.split("/")[-2])][1]
            return (f"2026-12-16T11:40:00.1Z tests are selected from {named}, plus x\n" if "plan" in name
                    else "2026-12-16T11:40:00.1Z tests/test_gui.py:3: AssertionError\n")
        if "/jobs?" in path:
            run = SHA if "/runs/1/" in path else "b" * 40
            return {"jobs": [{"id": i, "name": n, "conclusion": c}
                             for i, (sha, n, c) in enumerate(names) if sha == run]}
        sha = path.split("head_sha=")[1].split("&")[0]
        return {"workflow_runs": [{"id": 1 if sha == SHA else 2, "head_sha": sha}] if sha in runs else []}
    return api


def test_a_run_that_continues_a_finished_matrix_counts_like_one():
    line = _event(f"Tests already run at: {SHA}")
    assert _resolve(line, _chain()) == {"base": SHA, "also": []}
    red = {"Python PR gate, tests (windows-latest, shard 1/1)": "failure"}
    assert _resolve(line, _chain(red)) == {"base": SHA, "also": ["tests/test_gui.py"]}


@pytest.mark.parametrize("api", [
    _chain({"Python PR gate, tests (windows-latest, shard 1/1)": "cancelled"}),
    _chain(named="c" * 40), _chain(named=SHA), _chain(plan="failure"),
    _chain(base={"tests (ubuntu-latest, shard 1/1)": "success"}),
], ids=["gate cancelled", "unknown start", "itself", "plan failed", "half a matrix"])
def test_a_run_that_leads_back_to_no_finished_matrix_is_refused(api):
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        _resolve(_event(f"Tests already run at: {SHA}"), api)


def test_a_run_of_another_commit_does_not_count():
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        _resolve(_event(f"Tests already run at: {SHA}"), _api(_matrix(), sha="b" * 40))


def test_a_failed_shard_that_names_no_test_file_is_refused():
    api = _api(_matrix(ubuntu_1="failure"), {"tests (ubuntu-latest, shard 1/2)": "worker crashed"})
    with pytest.raises(ts.Refused, match="names no test file"):
        _resolve(_event(f"Tests already run at: {SHA}"), api)


def test_a_commit_outside_the_pull_request_a_short_one_and_two_are_refused():
    with pytest.raises(ts.Refused, match="not part of this pull request"):
        _resolve(_event(f"Tests already run at: {SHA}"), _api(_matrix()), ancestor=False)
    with pytest.raises(ts.Refused, match="not a full commit id"):
        _resolve(_event("Tests already run at: abc123"), _api(_matrix()))
    with pytest.raises(ts.Refused, match="more than one"):
        _resolve(_event(f"Tests already run at: {SHA}\nTests already run at: {SHA}"), _api(_matrix()))


def test_a_refused_line_fails_the_step_and_writes_nothing(tmp_path, monkeypatch, capsys):
    event = tmp_path / "event.json"
    event.write_text(json.dumps(_event("Tests already run at: abc123")), encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    assert ts.main(["--out", str(tmp_path / "o.json")]) == 1
    assert "::error::" in capsys.readouterr().out
    assert not (tmp_path / "o.json").exists()


def test_the_plan_runs_the_files_that_failed_beside_the_selection(tmp_path, monkeypatch):
    since = tmp_path / "since.json"
    since.write_text(json.dumps({"base": SHA, "also": ["tests/test_gui.py"]}), encoding="utf-8")
    asked = []

    def select(depth, base, files):
        asked.append(base)
        return rat.Selection("nothing")
    monkeypatch.setattr(rat, "select", select)
    assert rat.main(["--plan-out", str(tmp_path / "plan.json"), "--since", str(since)]) == 0
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert asked == [SHA]
    assert (plan["mode"], plan["paths"]) == ("selected", ["tests/test_gui.py"])


def test_added_files_never_turn_a_refused_selection_into_a_run():
    for mode in ("wide", "failed"):
        assert rat.with_also(rat.Selection(mode), ["tests/test_gui.py"]).mode == mode
    assert rat.with_also(rat.Selection("nothing"), ["tests/test_none_such.py"]).mode == "failed"
