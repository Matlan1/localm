# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/tests_since.py: a later push runs what changed since the newest commit
with a finished shard, what failed there and what has not passed there; a line
naming a commit with a finished test matrix is tested from there on. A per pull
request run is never the whole suite."""

import importlib.util
import io
import json
import subprocess
import sys
import types
import zipfile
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


def _event(line=""):
    return {"pull_request": {"body": f"What changed\n\n{line}\r\n\nmore", "head": {"sha": HEAD, "ref": "pr"}}}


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


def _resolve(event, api, ancestor=True, release=False, commits=(HEAD, SHA)):
    def narrow(sha, head):
        assert head == HEAD
        return ["localm/a.py"]

    def asked(path, **kwargs):
        try:
            return api(path, **kwargs)
        except IndexError:  # a fake of runs and jobs only has no artifacts
            return {"artifacts": []}
    return ts.resolve(event, "o/r", asked, lambda sha: ancestor, narrow, lambda head: release, lambda head: commits)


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


MASTER_RUN = "origin/master"
_OS = ("ubuntu-latest", "windows-latest")
_SUMMARY_LINE = "2026-12-16T11:40:00.1Z ===== 1 failed, 1 passed in 3.20s ====="


def _zip(member, data, texts=None):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(member, json.dumps(data))
        for name, text in (texts or {}).items():
            archive.writestr(name, text)
    return out.getvalue()


def _gate_runs(commits, plan_paths, done=None, whole_files=False):
    """The API of one per pull request run for each commit of *commits*,
    ``{sha: {(os, shard): (conclusion, node ids or None, log)}}``. With
    *whole_files* a shard's ids name its own tests and test files only."""
    order = list(commits)
    jobs, artifacts, logs, zips = {}, {}, {}, {}
    for n, sha in enumerate(order, 1):
        jobs[n], artifacts[n] = [], [{"name": "pr-gate-plan", "id": n * 1000}]
        plan = {"mode": "selected", "paths": plan_paths, **({"done": done} if done else {})}
        zips[n * 1000] = _zip("plan.json", plan)
        for i, ((os_, shard), (conclusion, ids, log, *results)) in enumerate(commits[sha].items(), 1):
            job = n * 100 + i
            jobs[n].append({"id": job, "conclusion": conclusion,
                            "name": f"Python PR gate, tests ({os_}, shard {shard}/2)"})
            logs[job] = log
            if ids is not None:
                artifacts[n].append({"name": f"pr-gate-shard-{os_}-{shard}", "id": job})
                total = len({i for (o, _), spec in commits[sha].items() if o == os_ for i in spec[1] or []})
                if any(spec[1] is None for (o, _), spec in commits[sha].items() if o == os_):
                    total += 1
                content = {"selected": ids, "all_total": total}
                if whole_files:
                    content |= {"all_total": len(ids), "files": sorted({i.split("::")[0] for i in ids})}
                texts = {f"results-{shard}.jsonl": results[0]} if results else None
                zips[job] = _zip(f"ids-{shard}.json", content, texts)

    def api(path, text=False, raw=False):
        if path.endswith("/zip"):
            return zips[int(path.split("/")[-2])]
        if path.endswith("/logs"):
            return logs[int(path.split("/")[-2])]
        if "/artifacts?" in path:
            return {"artifacts": artifacts[int(path.split("/runs/")[1].split("/")[0])]}
        if "/jobs?" in path:
            return {"jobs": jobs[int(path.split("/runs/")[1].split("/")[0])]}
        return {"workflow_runs": [{"id": n, "head_sha": sha, "created_at": "2026-12-23T10:00:00Z",
                                   "event": "pull_request", "head_branch": "pr",
                                   "head_repository": {"full_name": "o/r"}} for n, sha in enumerate(order, 1)]}
    return api


A1, A2, B1 = "tests/test_a.py::one", "tests/test_a.py::two", "tests/test_b.py::three"
_PLAN = ["tests/test_a.py", "tests/test_b.py"]


def _passed(commit, plan=_PLAN, done=None, whole_files=False):
    return ts.passed_at(SHA, [{"id": 1, "created_at": "2026-12-23T10:00:00Z"}], "o/r",
                        _gate_runs({SHA: commit}, plan, done, whole_files))


def _both(first, second):
    return {(os_, shard): spec for os_ in _OS for shard, spec in ((1, first), (2, second))}


def test_when_every_shard_passed_nothing_is_left():
    left = _passed(_both(("success", [A1, B1], ""), ("success", [A2], "")))
    assert (left["carried"], left["failed"]) == (set(), set())


def test_a_cancelled_shard_leaves_its_tests_and_names_what_passed():
    left = _passed(_both(("success", [A1, B1], ""), ("cancelled", [A2], "")))
    assert left["carried"] == {"tests/test_a.py"}
    assert left["done"] == {os_: [A1] for os_ in _OS}


def test_shards_of_whole_files_that_all_passed_leave_nothing():
    left = _passed(_both(("success", [A1, A2], ""), ("success", [B1], "")), whole_files=True)
    assert (left["carried"], left["failed"]) == (set(), set())


def test_a_shard_of_whole_files_that_never_listed_its_tests_leaves_every_file_of_the_plan():
    """One test of the missing shard's file passed in an earlier run; the other has not run yet."""
    left = _passed(_both(("success", [A1, A2], ""), ("cancelled", None, "")), whole_files=True,
                   done={os_: [B1] for os_ in _OS})
    assert left["carried"] == set(_PLAN)
    assert left["done"] == {os_: sorted([A1, A2, B1]) for os_ in _OS}


def test_a_file_a_system_does_not_run_is_not_missed_there():
    """The plan deals tests/test_b.py to Linux only; the Windows shards never load it."""
    commit = {("ubuntu-latest", 1): ("success", [A1, A2, B1], ""), ("windows-latest", 1): ("success", [A1, A2], "")}
    api = _gate_runs({SHA: commit}, _PLAN, whole_files=True)

    def dealt(path, **kwargs):
        if path.endswith("/1000/zip"):
            return _zip("plan.json", {"mode": "selected", "paths": _PLAN,
                                      "parts": {"linux": [_PLAN], "win32": [["tests/test_a.py"]]}})
        return api(path, **kwargs)
    left = ts.passed_at(SHA, [{"id": 1}], "o/r", dealt)
    assert (left["carried"], left["failed"]) == (set(), set())


def test_a_shard_without_its_ids_leaves_every_file_of_the_plan():
    left = _passed(_both(("success", [A1, B1], ""), ("cancelled", None, "")))
    assert left["carried"] == set(_PLAN)
    assert left["done"] == {os_: [A1, B1] for os_ in _OS}


def test_a_failed_shard_that_ran_all_its_tests_counts_except_the_failed_file():
    log = f"2026-12-16T11:40:00.1Z FAILED tests/test_b.py::three - boom\n{_SUMMARY_LINE}\n"
    left = _passed(_both(("failure", [A1, B1], log), ("success", [A2], "")))
    assert left["failed"] == {"tests/test_b.py"}
    assert left["carried"] == {"tests/test_b.py"}
    assert left["done"] == {os_: [] for os_ in _OS}


@pytest.mark.parametrize("log", [
    "2026-12-16T11:40:00.1Z FAILED tests/test_b.py::three - boom\n",
    "2026-12-16T11:40:00.1Z FAILED tests/test_b.py::three - boom\n== 1 failed in 3.20s ==\n",
    "Interrupted: 1 error during collection\nERROR tests/test_b.py\n== 2 errors in 1.0s ==\n",
    "2026-12-16T11:40:00.1Z FAILED tests/test_b.py::three - boom\n== 1 failed, 1 error in 3.20s ==\n",
    "2026-12-16T11:40:00.1Z ERROR tests/conftest.py - boom\n== 2 passed in 3.20s ==\n",
], ids=["no closing line", "stopped early", "collection error", "an error is no run", "no test file named"])
def test_a_failed_shard_that_did_not_run_all_its_tests_does_not_count(log):
    left = _passed(_both(("failure", [A1, B1], log), ("success", [A2], "")))
    assert A1 not in left["done"]["ubuntu-latest"]
    assert left["carried"] == set(_PLAN)


def test_no_finished_shard_gives_nothing():
    assert _passed(_both(("cancelled", [A1], ""), ("cancelled", [A2], ""))) is None


def test_what_a_plan_inherited_stays_passed():
    done = {os_: [B1] for os_ in _OS}
    left = _passed(_both(("success", [A1], ""), ("cancelled", [A2], "")), done=done)
    assert left["done"]["windows-latest"] == [A1]
    assert left["carried"] == {"tests/test_a.py"}


def test_the_newest_commit_with_a_finished_shard_is_taken(monkeypatch):
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    cancelled, passed = ("cancelled", [A1], ""), ("success", [A1], "")
    api = _gate_runs({HEAD: _both(cancelled, cancelled), SHA: _both(passed, ("cancelled", [A2], ""))},
                     ["tests/test_version.py"])
    result = _resolve(_event(), api)
    assert (result["since"], result["base"], result["only"]) == (SHA, SHA, ["localm/a.py"])
    assert result["also"] == ["tests/test_version.py"]


def test_this_run_and_a_release_are_left_alone(monkeypatch):
    passed = ("success", [A1], "")
    api = _gate_runs({HEAD: _both(passed, passed)}, _PLAN)
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    assert _resolve(_event(), api) == {"base": MASTER_RUN, "also": []}
    monkeypatch.delenv("GITHUB_RUN_ID")
    assert _resolve(_event(), api, release=True) == {
        "base": MASTER_RUN, "also": [], "why": "a release is never narrowed"}


def test_without_a_line_a_failing_api_runs_the_normal_selection():
    def api(path, **kwargs):
        raise OSError("rate limited")
    assert _resolve(_event(), api) == {"base": MASTER_RUN, "also": [], "why": "rate limited"}


def test_a_line_naming_a_commit_without_a_finished_shard_fails():
    cancelled = ("cancelled", [A1], "")
    with pytest.raises(ts.Refused, match="no finished test shard"):
        _resolve(_event(f"Tests already run at: {SHA}"), _gate_runs({SHA: _both(cancelled, cancelled)}, _PLAN))


def test_a_per_pull_request_run_is_never_the_whole_suite():
    passed = ("success", [A1], "")
    with pytest.raises(ts.Refused, match="no finished test matrix"):
        ts.failed_at(SHA, "o/r", _gate_runs({SHA: _both(passed, passed)}, _PLAN))



def test_summary_and_crashed_worker_lines_name_the_failed_files():
    log = ("2026-12-16T11:40:00.1Z FAILED tests/test_a.py::test_one[x y] - boom\n"
           "2026-12-16T11:40:00.1Z ERROR tests\\test_b.py - ImportError\n"
           "[gw3] node down: worker crashed while running 'tests/sub/test_c.py::test_two'\n"
           "ERROR    localm:engine.py:12 load failed for tests/test_d.py\n")
    assert ts.failed_files(log) == {"tests/test_a.py", "tests/test_b.py", "tests/sub/test_c.py"}
    with pytest.raises(ts.Refused, match="no test file"):
        ts.failed_files("ERROR tests/conftest.py - SyntaxError\n")


@pytest.mark.parametrize("result,code", [
    ({"base": SHA, "also": []}, 0),
    ({"base": BASE, "also": [], "only": [], "since": SHA, "done": {}}, 1),
], ids=["a matrix commit", "narrowed"])
def test_a_narrowed_selection_is_no_release_matrix(tmp_path, monkeypatch, result, code):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    policy = _load("merge_policy")
    since = tmp_path / "since.json"
    since.write_text(json.dumps(result), encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"mode": "nothing", "paths": [], "count": 1, "reason": "no test"}), encoding="utf-8")
    jobs = [arg for name in policy.JOBS for arg in ("--result", f"{name}=success")]
    scope = json.dumps({job: {"ubuntu-latest": "run"} for job in policy.SCOPED})
    assert policy.main(["--full-ci", "false", *jobs, "--scope", scope, "--mutation-modules", "[]",
                        "--plan", str(plan), "--shards", str(tmp_path / "shards"),
                        "--since", str(since), "--version", "1.2.3", "--files", "VERSION"]) == code


rat = _load("run_affected_tests")


def test_the_plan_takes_the_paths_and_leaves_out_passed_tests_of_unchanged_files(tmp_path, monkeypatch):
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    since.write_text(json.dumps({"base": "HEAD", "also": ["tests/test_version.py"], "only": ["x"], "done": {
        "ubuntu-latest": ["tests/test_version.py::a", "tests/test_tests_since.py::b"]}}), encoding="utf-8")
    monkeypatch.setattr(rat, "select", lambda depth, base, files, only=None: rat.Selection(
        "selected", depth=depth, paths=["tests/test_tests_since.py"] if only == ["x"]
        else ["tests/test_tests_since.py", "tests/test_version.py"]))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert written["done"] == {"ubuntu-latest": ["tests/test_version.py::a"]}
    assert written["paths"] == ["tests/test_tests_since.py", "tests/test_version.py"]


@pytest.mark.parametrize("platform,left_out", [("linux", ["tests/test_version.py::a"]), ("win32", None)])
def test_a_shard_leaves_out_what_passed_on_its_system(tmp_path, monkeypatch, platform, left_out):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"mode": "selected", "depth": 1, "paths": ["tests/test_version.py"], "count": 1,
                                "parts": dict.fromkeys(("linux", "win32"), [["tests/test_version.py"]]),
                                "done": {"ubuntu-latest": ["tests/test_version.py::a"]}}), encoding="utf-8")
    ran = []
    monkeypatch.setattr(rat.sys, "platform", platform)
    monkeypatch.setattr(rat, "_run_pytest", lambda given, args: ran.append(args) or 0)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert rat.run_shard(plan, 1, tmp_path / "out", []) == 0
    skip = ran[0][ran[0].index("--shard-skip") + 1] if "--shard-skip" in ran[0] else None
    assert (None if skip is None else json.loads(Path(skip).read_text(encoding="utf-8"))) == left_out


def test_the_shard_plugin_deselects_passed_tests_before_the_split(tmp_path):
    shard = importlib.import_module("tests._shard")
    skip, ids = tmp_path / "skip.json", tmp_path / "ids.json"
    skip.write_text(json.dumps([A1]), encoding="utf-8")
    options = {"--shard": "1/1", "--shard-durations": None, "--shard-skip": str(skip), "--shard-ids-out": str(ids)}
    deselected = []
    config = types.SimpleNamespace(getoption=options.get, hook=types.SimpleNamespace(
        pytest_deselected=lambda items: deselected.extend(items)))
    items = [types.SimpleNamespace(nodeid=n) for n in (A1, A2, B1)]
    shard.pytest_collection_modifyitems(config, items)
    assert [i.nodeid for i in items] == [A2, B1] and [i.nodeid for i in deselected] == [A1]
    assert json.loads(ids.read_text(encoding="utf-8"))["all_total"] == 2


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
    real = rat.select
    monkeypatch.setattr(rat, "select", lambda depth, base, files, only=None: real(depth, base, files, only)
                        if only is not None else rat.Selection("selected", depth=depth, paths=list(failed)))
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    since.write_text(json.dumps({"base": "HEAD", "also": failed, "only": []}), encoding="utf-8")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--depth", "1", "--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert (written["mode"], written["paths"]) == (("selected", failed) if failed else ("nothing", []))
    if not failed:
        (tmp_path / "shards").mkdir()
        assert "nothing changed since" in written["reason"]
        assert rat.collect(tmp_path / "shards", plan, "ubuntu-latest") == ([], [f"no test file is selected: {written['reason']}"])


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


def test_master_counts_when_the_branch_merged_it_and_not_before(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    git("checkout", "-q", "master")
    commit(hub=_LINES + "master\n")
    git("checkout", "-q", "pr")
    head = commit(added="new\n")
    git("checkout", "-q", "--detach")
    git("merge", "-q", "--no-edit", "master")
    assert ts.narrowed(named, head, "master") == ["added.py"]
    git("checkout", "-q", "pr")
    git("merge", "-q", "--no-edit", "master")
    assert ts.narrowed(named, git("rev-parse", "HEAD"), "master") == ["added.py", "hub.py"]


def test_a_file_master_renamed_is_selected_under_its_new_name(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    head = commit(kept=_LINES + "pr\nagain\n")
    git("checkout", "-q", "master")
    git("mv", "kept.py", "renamed.py")
    git("commit", "-q", "-m", "rename")
    git("checkout", "-q", "pr")
    git("checkout", "-q", "--detach")
    git("merge", "-q", "--no-edit", "master")
    assert "renamed.py" in ts.narrowed(named, head, "master")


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
    assert ts.narrowed(named, head, "master") == expected


def test_a_deleted_file_and_both_names_of_a_rename_count(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    git("mv", "base.py", "moved.py")
    (tmp_path / "hub.py").unlink()
    head = commit()
    assert ts.narrowed(named, head, "master") == ["base.py", "hub.py", "moved.py"]


def test_a_version_change_is_a_release(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    monkeypatch.setattr(ts, "MASTER", "master")
    assert not ts._is_release(named)
    (tmp_path / "VERSION").write_text("9\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "v")
    assert ts._is_release(git("rev-parse", "HEAD"))


def test_the_commits_of_a_pull_request_come_newest_first(tmp_path, monkeypatch):
    git, commit, named = _repo(tmp_path, monkeypatch)
    head = commit(added="new\n")
    monkeypatch.setattr(ts, "MASTER", "master")
    assert ts._commits(head) == [head, named]


@pytest.mark.parametrize("result,said", [
    ({"base": BASE, "also": ["tests/test_a.py"], "only": [], "since": SHA, "done": {}},
     f"tests are narrowed to the changes since {SHA}, plus 1 test file(s) that failed there or did not finish"),
    ({"base": SHA, "also": []}, f"tests are selected from {SHA}"),
    ({"base": "origin/master", "also": [], "why": "no tool"}, "tests are selected from origin/master: no tool"),
], ids=["narrowed", "from a matrix commit", "not narrowed"])
def test_the_step_says_what_it_did(tmp_path, monkeypatch, capsys, result, said):
    event = tmp_path / "event.json"
    event.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(ts, "resolve", lambda *a: result)
    assert ts.main(["--out", str(tmp_path / "o.json")]) == 0
    assert capsys.readouterr().out.strip() == said


def test_a_run_of_another_repository_or_branch_is_left_alone(monkeypatch):
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    api = _gate_runs({HEAD: _both(("success", [A1], ""), ("success", [A2], ""))}, _PLAN)

    def foreign(path, **kwargs):
        reply = api(path, **kwargs)
        for run in reply.get("workflow_runs", []) if isinstance(reply, dict) else []:
            run["head_repository"] = {"full_name": "someone/fork"}
        return reply
    assert _resolve(_event(), foreign) == {"base": MASTER_RUN, "also": []}


def test_an_artifact_that_cannot_be_had_leaves_its_tests_to_run():
    api = _gate_runs({SHA: _both(("success", [A1, B1], ""), ("success", [A2], ""))}, _PLAN)

    def gone(path, **kwargs):
        if path.endswith("/102/zip"):
            raise OSError("410 Gone")
        return api(path, **kwargs)
    left = ts.passed_at(SHA, [{"id": 1, "created_at": "2026-12-23T10:00:00Z"}], "o/r", gone)
    assert left["carried"] == set(_PLAN) and A2 not in left["done"]["ubuntu-latest"]


def test_the_verdict_says_what_passed_earlier_and_now(tmp_path, capsys):
    shard = importlib.import_module("tests._shard")
    ids = {"index": 1, "count": 1, "all_total": 2, "all_sha256": shard.digest([A2, B1]),
           "selected": [A2, B1], "passed_before": 1, "passed_sha256": shard.digest([A1])}
    (tmp_path / "ids-1.json").write_text(json.dumps(ids), encoding="utf-8")
    (tmp_path / "status-1.txt").write_text("success", encoding="utf-8")
    assert shard.main(["verify", str(tmp_path), "--count", "1"]) == 0
    assert "1 passed earlier + 2 now = 3 selected" in capsys.readouterr().out


def test_a_file_missing_from_a_cancelled_shards_list_is_not_dropped():
    commit = {("ubuntu-latest", 1): ("success", [A1, B1], ""), ("ubuntu-latest", 2): ("success", [A2], ""),
              ("windows-latest", 1): ("success", [A1], ""), ("windows-latest", 2): ("cancelled", [A2], "")}
    assert "tests/test_b.py" in _passed(commit)["carried"]


def test_a_narrowing_that_would_run_everything_runs_the_normal_selection(tmp_path, monkeypatch):
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    since.write_text(json.dumps({"base": SHA, "also": ["tests/test_version.py"], "only": ["x"], "done": {
        "ubuntu-latest": ["tests/test_version.py::a"]}}), encoding="utf-8")
    monkeypatch.setattr(rat, "select", lambda depth, base, files, only=None:
                        rat.Selection("wide") if only else rat.Selection(
                            "selected", depth=depth, paths=["tests/test_tests_since.py"]))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert written["paths"] == ["tests/test_tests_since.py", "tests/test_version.py"] and "done" not in written


def test_master_merged_in_with_foreign_changes_runs_only_the_pull_requests_part(tmp_path, monkeypatch):
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    since.write_text(json.dumps({"base": SHA, "also": ["tests/test_version.py", "tests/test_merge_policy.py"],
                                 "only": ["x"], "done": {"ubuntu-latest": ["tests/test_merge_policy.py::a"]}}),
                     encoding="utf-8")
    own, foreign = "tests/test_tests_since.py", "tests/test_shard.py"
    monkeypatch.setattr(rat, "select", lambda depth, base, files, only=None: rat.Selection(
        "selected", depth=depth, paths=[own, foreign] if only else [own, "tests/test_version.py"]))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert written["paths"] == [own, "tests/test_version.py"]
    assert not any(written.get("done", {}).values())


def test_a_failed_file_outside_the_normal_selection_still_runs(tmp_path, monkeypatch):
    since, plan = tmp_path / "since.json", tmp_path / "plan.json"
    red, carried, own = "tests/test_version.py", "tests/test_merge_policy.py", "tests/test_tests_since.py"
    since.write_text(json.dumps({"base": SHA, "also": [red, carried], "failed": [red], "only": ["x"]}),
                     encoding="utf-8")
    since.write_text(json.dumps(json.loads(since.read_text(encoding="utf-8")) | {"red": [f"{red}::x"]}),
                     encoding="utf-8")
    monkeypatch.setattr(rat, "select", lambda depth, base, files, only=None:
                        rat.Selection("selected", depth=depth, paths=[own]))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert rat.main(["--plan-out", str(plan), "--since", str(since)]) == 0
    written = json.loads(plan.read_text(encoding="utf-8"))
    assert (written["paths"], written["failed"], written["red"]) == ([own, red], [red], [f"{red}::x"])


@pytest.mark.parametrize("second,still", [("cancelled", True), ("success", False)],
                         ids=["not rerun yet", "passed since"])
def test_an_inherited_failure_stays_one_until_its_file_has_passed(second, still):
    api = _gate_runs({SHA: _both(("success", [A1], ""), (second, [A2], ""))}, ["tests/test_a.py"])

    def inherited(path, **kwargs):
        if path.endswith("/1000/zip"):
            return _zip("plan.json", {"mode": "selected", "paths": ["tests/test_a.py"],
                                      "failed": ["tests/test_a.py"]})
        return api(path, **kwargs)
    left = ts.passed_at(SHA, [{"id": 1}], "o/r", inherited)
    assert left["failed"] == ({"tests/test_a.py"} if still else set())


def _line(node_id, outcome="passed"):
    return json.dumps([node_id, outcome]) + "\n"


@pytest.mark.parametrize("last,counts", [
    ('{"exit": 0}', True), ('{"exit": 2}', True), ("", True),
    ('{"exit": 1}', False), ('{"exit": 3}', False), ('{"exit": 4}', False),
], ids=["ended", "interrupted", "killed", "failed with no failed test", "internal error", "wrong call"])
def test_what_counts_from_a_shards_results(last, counts):
    assert ts.outcomes(_line(A1) + last) == ({A1} if counts else set(), set())


def test_a_torn_line_is_no_result():
    text = _line(A1) + _line(A2, "failed") + '["tests/test_b.py::three", "pas\n{"exit": 1}'
    assert ts.outcomes(text) == ({A1}, {A2})


def test_a_cancelled_shard_counts_every_test_that_has_a_result():
    cancelled = ("cancelled", [A1, A2], "", _line(A1) + '{"exit": 2}')
    left = _passed(_both(cancelled, ("cancelled", [B1], "")))
    assert left["carried"] == set(_PLAN)
    assert left["done"] == {os_: [A1] for os_ in _OS}


def test_a_failed_file_runs_only_what_failed_or_has_no_result():
    results = _line(A1) + _line(A2, "failed") + '{"exit": 1}'
    failed = ("failure", [A1, A2], "FAILED tests/test_a.py::two - boom\n", results)
    left = _passed(_both(failed, ("success", [B1], "")))
    assert (left["carried"], left["failed"], left["red"]) == ({"tests/test_a.py"}, {"tests/test_a.py"}, {A2})
    assert left["done"] == {os_: [A1] for os_ in _OS}


@pytest.mark.parametrize("rerun,red", [(_line(A1), {A2}), (_line(A1) + _line(A2), set())],
                         ids=["not run again yet", "passes now"])
def test_an_inherited_failed_test_stays_failed_until_it_passes(rerun, red):
    api = _gate_runs({SHA: _both(("cancelled", [A1, A2], "", rerun), ("success", [B1], ""))}, _PLAN)

    def inherited(path, **kwargs):
        if path.endswith("/1000/zip"):
            return _zip("plan.json", {"mode": "selected", "paths": _PLAN, "red": [A2]})
        return api(path, **kwargs)
    assert ts.passed_at(SHA, [{"id": 1}], "o/r", inherited)["red"] == red


def test_the_verdict_names_what_failed_before_and_passes_now(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text("{}", encoding="utf-8")
    (tmp_path / "results-1.jsonl").write_text(_line(A2) + '{"exit": 0}', encoding="utf-8")
    monkeypatch.setattr(rat, "load_plan", lambda path: (
        {"mode": "selected", "paths": ["tests/test_a.py"], "count": 1, "red": [A2, B1], "parts": {}}, ""))
    monkeypatch.setattr(rat, "_verify_shards", lambda directory, count: (0, "all ran"))
    assert rat.collect(tmp_path, plan, "ubuntu-latest") == ([], ["all ran", f"failed before, pass now: {A2}"])


def test_an_inherited_failed_test_that_is_gone_is_forgotten():
    api = _gate_runs({SHA: _both(("success", [A1], ""), ("success", [B1], ""))}, _PLAN)

    def inherited(path, **kwargs):
        if path.endswith("/1000/zip"):
            return _zip("plan.json", {"mode": "selected", "paths": _PLAN,
                                      "red": ["tests/test_a.py::renamed_since", "tests/test_gone.py::x"]})
        return api(path, **kwargs)
    left = ts.passed_at(SHA, [{"id": 1}], "o/r", inherited)
    assert (left["red"], left["failed"]) == (set(), set())


def test_a_shard_that_ran_everything_does_not_finish_another_shard():
    ran_all = ("failure", [B1], "FAILED tests/test_b.py::three - boom\n== 1 failed in 1.0s ==\n")
    commit = {("ubuntu-latest", 1): ("cancelled", [B1], ""), ("ubuntu-latest", 2): ran_all,
              ("windows-latest", 1): ("success", [A1, B1], ""), ("windows-latest", 2): ("success", [A2], "")}
    assert "tests/test_a.py" in _passed(commit)["carried"]


def test_a_test_that_failed_on_one_system_stays_passed_on_the_other():
    ok = _line(A1) + _line(A2) + '{"exit": 0}'
    red = _line(A1) + _line(A2, "failed") + '{"exit": 1}'
    commit = {("ubuntu-latest", 1): ("success", [A1, A2], "", ok), ("ubuntu-latest", 2): ("success", [B1], ""),
              ("windows-latest", 1): ("failure", [A1, A2], "FAILED tests/test_a.py::two - x\n", red),
              ("windows-latest", 2): ("success", [B1], "")}
    assert _passed(commit)["done"] == {"ubuntu-latest": [A1, A2], "windows-latest": [A1]}
