# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/tests_since.py: a pull request that names a commit with a finished
test matrix is tested from there on, plus what failed there; one that names a
per pull request run is narrowed to what the pull request changed since; any
other line is refused. A per pull request run is never the whole suite."""

import importlib.util
import json
import subprocess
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


HEAD, BASE = "d" * 40, "e" * 40
MASTER_RUN = "origin/master"


def _event(line):
    return {"pull_request": {"body": f"What changed\n\n{line}\r\n\nmore", "head": {"sha": HEAD}}}


def _narrowed(also):
    """What a named commit with a per pull request run behind it gives."""
    return {"base": BASE, "also": also, "only": ["localm/a.py"], "since": SHA}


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


def _resolve(event, api, ancestor=True, release=False):
    def narrow(sha, head):
        assert (sha, head) == (SHA, HEAD)
        return BASE, ["localm/a.py"]
    return ts.resolve(event, "o/r", api, lambda sha: ancestor, narrow, lambda head: release)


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


def _chain(gate=None, named="b" * 40, plan="success", base=None, said="selected from"):
    """The API of two runs: *SHA* ran the gate from commit bbb, which ran the matrix."""
    gate_jobs = {f"Python PR gate, tests ({os}, shard 1/1)": "success" for os in ts.OSES}
    gate_jobs.update(gate or {})
    gate_jobs["Python PR gate, plan (lock, hygiene, ruff, selection)"] = plan
    runs = {SHA: gate_jobs, "b" * 40: _matrix() if base is None else base}
    names = [(sha, n, c) for sha, js in runs.items() for n, c in js.items()]

    def api(path, text=False):
        if path.endswith("/logs"):
            name = names[int(path.split("/")[-2])][1]
            return (f"2026-12-16T11:40:00.1Z tests are {said} {named}, plus x\n" if "plan" in name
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


_RED = {"Python PR gate, tests (windows-latest, shard 1/1)": "failure"}
_NARROWED = "narrowed to the changes since"


@pytest.mark.parametrize("api", [
    _chain(_RED, named=MASTER_RUN, base={}),
    _chain(_RED, said=_NARROWED),
], ids=["a run from master", "a narrowed run of a matrix commit"])
def test_a_per_pull_request_run_narrows_and_runs_what_failed_there(api):
    assert _resolve(_event(f"Tests already run at: {SHA}"), api) == _narrowed(["tests/test_gui.py"])


@pytest.mark.parametrize("api", [
    _chain(named=MASTER_RUN, base={}),
    _chain(said=_NARROWED),
    _chain(named=MASTER_RUN, base={}, said="selected from"),
], ids=["from master", "narrowed from a matrix commit", "two per pull request runs"])
def test_a_per_pull_request_run_is_never_the_whole_suite(api):
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        ts.failed_at(SHA, "o/r", api)


@pytest.mark.parametrize("result,code", [
    ({"base": SHA, "also": []}, 0),
    (_narrowed([]), 1),
], ids=["a matrix commit", "narrowed"])
def test_a_narrowed_selection_is_no_release_matrix(tmp_path, monkeypatch, result, code):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    policy = _load("merge_policy")
    since = tmp_path / "since.json"
    since.write_text(json.dumps(result), encoding="utf-8")
    jobs = [arg for name in policy.JOBS for arg in ("--result", f"{name}=success")]
    assert policy.main(["--full-ci", "false", *jobs, "--mutation-modules", "[]",
                        "--since", str(since), "--files", "VERSION"]) == code


@pytest.mark.skipif(not (REPO / "scripts" / "make_release.py").is_file(), reason="the release script is local only")
@pytest.mark.parametrize("said,named", [(_NARROWED, "b" * 40), ("selected from", MASTER_RUN)],
                         ids=["a narrowed run", "a run from master"])
def test_the_release_gate_takes_no_per_pull_request_run_for_the_suite(said, named):
    release = _load("make_release")
    jobs = [{"name": name, "conclusion": "success", "databaseId": 1} for name in
            (*release._GATE_JOBS, "Python PR gate, plan (lock, hygiene, ruff, selection)")]
    log = f"tests are {said} {named}, plus x\n"

    def runner(args):
        return subprocess.CompletedProcess(args, 0, log, "")
    assert release._matrix_in_parts(7, jobs, runner=runner) == ""


@pytest.mark.parametrize("api", [
    _chain({"Python PR gate, tests (windows-latest, shard 1/1)": "cancelled"}, named=MASTER_RUN, base={}),
    _chain(plan="failure", named=MASTER_RUN, base={}),
    _chain(said=_NARROWED, base={}),
    _chain(named=SHA, said=_NARROWED),
], ids=["gate cancelled", "plan failed", "narrowed to a commit without a run", "narrowed to itself"])
def test_a_per_pull_request_run_that_does_not_count_is_refused(api):
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        _resolve(_event(f"Tests already run at: {SHA}"), api)


def _runs(*runs):
    """The API of several runs of *SHA*: each ``(conclusion, jobs, failed file)``."""
    def api(path, text=False):
        if path.endswith("/logs"):
            run, index = divmod(int(path.split("/")[-2]), 100)
            name = list(runs[run][1])[index]
            return (f"tests are selected from {MASTER_RUN}\n" if "plan" in name
                    else f"FAILED {runs[run][2]}::test_x - AssertionError\n")
        if "/jobs?" in path:
            run = int(path.split("/runs/")[1].split("/")[0])
            return {"jobs": [{"id": run * 100 + i, "name": n, "conclusion": c}
                             for i, (n, c) in enumerate(runs[run][1].items())]}
        return {"workflow_runs": [{"id": i, "head_sha": SHA, "conclusion": run[0]} for i, run in enumerate(runs)]}
    return api


def _gate(**changed):
    jobs = {f"Python PR gate, tests ({os}, shard 1/1)": "success" for os in ts.OSES}
    jobs["Python PR gate, plan (lock, hygiene, ruff, selection)"] = "success"
    for key, value in changed.items():
        jobs[f"Python PR gate, tests ({key}-latest, shard 1/1)"] = value
    return jobs


def test_what_failed_in_any_run_of_the_commit_runs_again():
    api = _runs(("success", _gate(), ""),
                ("failure", _gate(windows="failure"), "tests/test_gui.py"),
                ("failure", _matrix(ubuntu_1="failure"), "tests/test_version.py"))
    assert ts.failed_at(SHA, "o/r", api, per_pr=True) == ["tests/test_gui.py", "tests/test_version.py"]


def test_a_cancelled_run_does_not_count():
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        ts.failed_at(SHA, "o/r", _runs(("cancelled", _gate(), "")), per_pr=True)


def test_summary_and_crashed_worker_lines_name_the_failed_files():
    log = ("2026-12-16T11:40:00.1Z FAILED tests/test_a.py::test_one[x y] - boom\n"
           "2026-12-16T11:40:00.1Z ERROR tests\\test_b.py - ImportError\n"
           "[gw3] node down: worker crashed while running 'tests/sub/test_c.py::test_two'\n"
           "ERROR    localm:engine.py:12 load failed for tests/test_d.py\n")
    assert ts.failed_files(log) == {"tests/test_a.py", "tests/test_b.py", "tests/sub/test_c.py"}
    with pytest.raises(ts.Refused, match="no test file"):
        ts.failed_files("ERROR tests/conftest.py - SyntaxError\n")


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


def test_the_plan_takes_the_narrowed_paths_to_the_selector(tmp_path, monkeypatch):
    since = tmp_path / "since.json"
    since.write_text(json.dumps({"base": "HEAD", "also": [], "only": ["localm/config.py"]}), encoding="utf-8")
    asked = []

    def proc(cmd, **kwargs):
        if str(rat.SELECTOR) in cmd:
            asked.append(cmd[cmd.index("--only") + 1:] if "--only" in cmd else None)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(rat.subprocess, "run", proc)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    rat.main(["--plan-out", str(tmp_path / "plan.json"), "--since", str(since)])
    assert asked and all(paths and paths[0] == "localm/config.py" for paths in asked)


at = _load("affected_tests")


def test_only_takes_exactly_those_paths_and_compares_them_with_the_base(monkeypatch):
    seen = []
    monkeypatch.setattr(at, "changed_files", lambda base: (["localm/other.py"], "MERGE-BASE"))

    def select(changed, graph, depth=0, base_ref="HEAD", **kwargs):
        seen.append((changed, base_ref))
        return {}
    monkeypatch.setattr(at, "select", select)
    at.main(["--base", "BASE", "--only", "localm\\taken_back.py", "tests/test_gone.py"])
    assert seen == [(["localm/taken_back.py", "tests/test_gone.py"], "BASE")]


def _importers(module):
    graph = at.Graph()
    return {t for t, names in graph.test_imports.items() if module in names}, set(graph.test_files)


@pytest.mark.parametrize("path,expected", [
    ("localm/config.py", "importers of localm.config"),
    ("tests/conftest.py", "every test file"),
    ("uv.lock", "every test file"),
])
def test_a_path_equal_to_the_base_still_selects_its_tests(path, expected, capsys):
    importers, every = _importers("localm.config")
    assert importers
    assert at.main(["--base", "HEAD", "--list-wide", "--only", path]) in (0, 3)
    selected = {line for line in capsys.readouterr().out.split() if line.startswith("tests/")}
    assert selected >= (every if expected == "every test file" else importers), expected


@pytest.mark.parametrize("failed", [["tests/test_tests_since.py"], []], ids=["a failed file", "none failed"])
def test_no_change_of_its_own_runs_only_what_failed_and_ends_green(tmp_path, monkeypatch, failed):
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    since.write_text(json.dumps({"base": "HEAD", "also": failed, "only": []}), encoding="utf-8")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--depth", "1", "--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert (written["mode"], written["paths"]) == (("selected", failed) if failed else ("nothing", []))
    if not failed:
        (tmp_path / "shards").mkdir()
        assert rat.main(["--collect", str(tmp_path / "shards"), "--plan", str(plan),
                         "--plan-result", "success"]) == 0


_LINES = "".join(f"line {n}\n" for n in range(40))
_TWINS = "def a():\n    start()\n    one()\n    two()\n    three()\n    end()\n\n\ndef b():\n    start()\n    one()\n    two()\n    three()\n    end()\n"


def _repo(tmp_path, monkeypatch):
    """A repository with master and a pull request branch at the named commit."""
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t",
                               "-c", "core.autocrlf=false", *args],
                              check=check, capture_output=True, text=True).stdout.strip()

    def commit(**files):
        for name, text in files.items():
            (tmp_path / f"{name}.py").write_bytes(text.encode())
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "master")
    git("config", "core.autocrlf", "false")
    commit(kept=_LINES, hub=_LINES, both=_LINES, base=_LINES, twins=_TWINS)
    git("checkout", "-q", "-b", "pr")
    named = commit(kept=_LINES + "pr\n", both=_LINES.replace("line 3\n", "pr 3\n"),
                   twins=_TWINS.replace("    two()\n", "    two()\n    check()\n", 1))
    monkeypatch.setattr(ts, "REPO", tmp_path)
    return git, commit, named


def test_what_only_came_in_with_master_does_not_count(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    git("checkout", "-q", "master")
    commit(hub=_LINES + "master\n", both=_LINES.replace("line 30\n", "master 30\n"))
    git("checkout", "-q", "pr")
    git("merge", "-q", "--no-edit", "master")
    head = commit(added="new\n")
    base, paths = ts.narrowed(named, head, "master")
    assert paths == ["added.py"]
    compared = git("show", f"{base}:both.py")
    assert "pr 3" in compared and "master 30" in compared


@pytest.mark.parametrize("files,expected", [
    ({"kept": _LINES + "pr\nagain\n"}, ["kept.py"]),
    ({"kept": _LINES}, ["kept.py"]),
    ({"kept": _LINES + "pr\r\n"}, ["kept.py"]),
    ({"twins": _TWINS.replace("    two()\n", "    two()\n    check()\n").replace("    check()\n", "", 1)},
     ["twins.py"]),
    ({}, []),
], ids=["a later change", "a change taken back", "line endings", "a line moved between equal blocks", "nothing"])
def test_what_the_pull_request_changed_since_counts(tmp_path, monkeypatch, files, expected):
    git, commit, named = _repo(tmp_path, monkeypatch)
    head = commit(**files) if files else named
    assert ts.narrowed(named, head, "master")[1] == expected


def test_a_deleted_file_and_both_names_of_a_rename_count(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    git("mv", "base.py", "moved.py")
    (tmp_path / "hub.py").unlink()
    head = commit()
    assert ts.narrowed(named, head, "master")[1] == ["base.py", "hub.py", "moved.py"]


def test_a_merge_of_master_that_conflicts_cannot_be_narrowed(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    git("checkout", "-q", "master")
    commit(both=_LINES.replace("line 3\n", "master 3\n"))
    git("checkout", "-q", "pr")
    git("merge", "-q", "master", check=False)
    head = commit(both=_LINES.replace("line 3\n", "solved by hand\n"))
    with pytest.raises(ts.Unclear, match="does not merge cleanly"):
        ts.narrowed(named, head, "master")


def test_a_line_that_cannot_be_narrowed_runs_the_normal_selection():
    def narrow(sha, head):
        raise ts.Unclear("master does not merge cleanly into the named commit")
    result = ts.resolve(_event(f"Tests already run at: {SHA}"), "o/r", _chain(named=MASTER_RUN, base={}),
                        lambda sha: True, narrow, lambda head: False)
    assert result == {"base": MASTER_RUN, "also": [],
                      "why": "master does not merge cleanly into the named commit"}


@pytest.mark.parametrize("result,said", [
    (_narrowed([]), f"tests are narrowed to the changes since {SHA}"),
    ({"base": SHA, "also": []}, f"tests are selected from {SHA}"),
    ({"base": MASTER_RUN, "also": [], "why": "no tool"}, "tests are selected from origin/master: no tool"),
], ids=["narrowed", "from a matrix commit", "not narrowed"])
def test_the_step_says_what_it_did(tmp_path, monkeypatch, capsys, result, said):
    event = tmp_path / "event.json"
    event.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(ts, "resolve", lambda *a: result)
    assert ts.main(["--out", str(tmp_path / "o.json")]) == 0
    assert capsys.readouterr().out.strip() == said


def test_a_release_is_never_narrowed():
    api = _chain(named=MASTER_RUN, base={})
    assert _resolve(_event(f"Tests already run at: {SHA}"), api, release=True) == {
        "base": MASTER_RUN, "also": [], "why": "a release is never narrowed"}
    assert _resolve(_event(f"Tests already run at: {SHA}"), _chain(), release=True) == {"base": SHA, "also": []}


def test_a_run_that_selected_nothing_counts_for_narrowing_only():
    jobs = {name: "success" for name in ts._VERDICTS}
    jobs["Python PR gate, plan (lock, hygiene, ruff, selection)"] = "success"
    jobs["Python PR gate, tests (${{ matrix.os }}, shard ${{ matrix.shard }})"] = "skipped"
    api = _runs(("success", jobs, ""))
    assert ts.failed_at(SHA, "o/r", api, per_pr=True) == []
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        ts.failed_at(SHA, "o/r", api)


def test_master_the_head_has_not_merged_is_in_the_compared_text(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    head = commit(added="new\n")
    git("checkout", "-q", "master")
    commit(hub=_LINES + "master\n")
    git("checkout", "-q", "pr")
    git("checkout", "-q", "--detach")
    git("merge", "-q", "--no-edit", "master")
    base, paths = ts.narrowed(named, head, "master")
    assert paths == ["added.py"]
    assert git("show", f"{base}:hub.py").endswith("master")


def test_a_version_change_is_a_release(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    monkeypatch.setattr(ts, "MASTER", "master")
    assert not ts._is_release(named)
    (tmp_path / "VERSION").write_text("9\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "v")
    assert ts._is_release(git("rev-parse", "HEAD"))


def test_a_file_master_renamed_is_selected_under_its_new_name(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    head = commit(kept=_LINES + "pr\nagain\n")
    git("checkout", "-q", "master")
    git("mv", "kept.py", "renamed.py")
    git("commit", "-q", "-m", "rename")
    git("checkout", "-q", "pr")
    git("checkout", "-q", "--detach")
    git("merge", "-q", "--no-edit", "master")
    assert "renamed.py" in ts.narrowed(named, head, "master")[1]


def test_a_commit_that_does_not_count_is_followed_once_however_many_runs_name_it():
    asked = []

    def api(path, text=False):
        asked.append(path)
        if path.endswith("/logs"):
            return f"tests are narrowed to the changes since {int(path.split('/')[-2]) // 10 + 1:040d}\n"
        if "/jobs?" in path:
            commit = int(path.split("/runs/")[1].split("/")[0]) // 2
            return {"jobs": [{"id": commit * 10 + i, "name": n, "conclusion": "success"}
                             for i, n in enumerate(_gate())]}
        commit = int(path.split("head_sha=")[1].split("&")[0])
        ids = [commit * 2, commit * 2 + 1] if commit < 12 else []
        return {"workflow_runs": [{"id": i, "head_sha": f"{commit:040d}", "conclusion": "success"} for i in ids]}

    with pytest.raises(ts.Refused):
        ts.failed_at(f"{0:040d}", "o/r", api, 25, per_pr=True)
    assert len([p for p in asked if "head_sha=" in p]) <= 13
