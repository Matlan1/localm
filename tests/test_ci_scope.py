# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/ci_scope.py: which jobs a pull request needs, and which earlier greens still hold."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "ci_scope.py"
WINDOWS, LINUX = "windows-latest", "ubuntu-latest"
# A Linux job of a branch of this repository runs on the runner the repository variable names, else at GitHub.
OWN_LINUX = ("${{ (github.event.pull_request.head.repo.full_name == github.repository || inputs.own_linux) && vars.LINUX_RUNNER"
             " || 'ubuntu-latest' }}")
GUI = "localm/plugins/gui/static/app/chat.js"
GGUF = "localm/inference/backends/gguf.py"
REAL_UPDATE = {("real-update", WINDOWS), ("real-update", LINUX)}
LINT = ("lint", LINUX)
WINDOW = ("window-tests", LINUX)
EVENT = {"pull_request": {"head": {"sha": "h" * 40, "ref": "topic"}, "labels": []}}


@pytest.fixture
def cs():
    spec = importlib.util.spec_from_file_location("ci_scope_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _never(wanted):
    raise AssertionError(f"earlier runs asked for {wanted}")


def _systems(decisions, answer="run"):
    """The jobs of ci_scope.JOBS with *answer*; the Python gate has tests of its own."""
    return {(key, system) for key, systems in decisions.items() for system, a in systems.items()
            if a == answer and key != "python-pr-gate-plan"}


@pytest.mark.parametrize("changed,expected", [
    ([GUI], {("gui-tests", LINUX)}), (["tests-js/chat.test.mjs"], {("gui-tests", LINUX)}),
    (["localm/plugins/builtin/jobs/plugin.toml"], {("gui-tests", LINUX)}), (["scripts/page_tests.py"], set()),
    (["CHANGELOG.md"], {("gui-tests", LINUX)}), (["CHANGELOG.md", "localm/audit.py"], {("gui-tests", LINUX), LINT}),
    (["package.json"], {("gui-tests", WINDOWS), ("gui-tests", LINUX)}),
    (["localm/config.py"], {LINT, WINDOW}), (["localm/audit.py"], {LINT}), (["docs/jobs.md"], set()), ([".github/images/chat.png"], set()), ([], set()),
    ([".github/dependabot.yml"], set()), ([".github/workflows/docs.yml"], set()), (["tests/_real_gguf.py"], {("native-decode", WINDOWS), ("native-decode", LINUX)}),
    ([".github/basedpyright-baseline.json"], {LINT}), (["localm/appface.py"], {LINT, WINDOW}), (["localm/debuglog.py"], {LINT, WINDOW}), (["tests/test_gui_ctrl_c_window.py"], {WINDOW}),
    (["x/package.json"], set()),
    ([GGUF], {("native-decode", WINDOWS), ("native-decode", LINUX), LINT}),
    (["tests/test_abort_callback_real_gguf.py"], {("native-decode", WINDOWS), ("native-decode", LINUX)}),
    (["localm/voice.py"], {("voice-stack", LINUX), LINT}), (["localm/plugins/builtin/voice/a.py"], {("voice-stack", LINUX), LINT}),
    ([".github/requirements/torch-cpu.txt"], {("optional-stacks", LINUX), LINT}),
    (["localm/bugreport/assembly.py"], {("proxy-tests", LINUX), LINT}), (["scripts/report_issue.ps1"], {("proxy-tests", LINUX)}),
    (["tests/fixtures/bugreport_contract/a.json"], {("proxy-tests", LINUX)}),
    (["uv.lock"], {("native-decode", WINDOWS), ("native-decode", LINUX), ("voice-stack", LINUX),
                   ("optional-stacks", LINUX), LINT, WINDOW, *REAL_UPDATE}),
    (["localm/update_mechanism/packages.py"], {LINT, *REAL_UPDATE}), (["localm/updater_components.py"], {LINT, *REAL_UPDATE}),
    (["localm/setup_llama/pins.py"], {LINT}), (["localm/setup_llama/__init__.py"], {LINT, *REAL_UPDATE}),
    (["localm/cli/update_prepare.py"], {LINT, *REAL_UPDATE}), (["scripts/real_update.py"], REAL_UPDATE), (["setup.bat"], set()),
])
def test_a_job_is_needed_for_the_files_it_looks_at(cs, changed, expected):
    decisions = cs.decide(changed, False, lambda wanted: {})
    assert _systems(decisions) == expected
    assert _systems(decisions, "not needed") == {(key, system) for key, job in cs.JOBS.items() for system in job.systems} - expected


@pytest.mark.parametrize("path", [".github/workflows/ci.yml", "scripts/ci_scope.py"])
def test_the_workflow_and_this_script_need_every_job_and_end_every_green(cs, path):
    decisions = cs.decide([path], False, lambda wanted: {})
    assert _systems(decisions, "not needed") == set()
    assert all(job.ends_a_green(path, system) for job in cs.JOBS.values() for system in job.systems)


def test_the_label_needs_its_jobs_and_counts_no_earlier_green(cs):
    decisions = cs.decide(["localm/config.py"], True, _never)
    assert _systems(decisions) == {("gui-tests", WINDOWS), ("gui-tests", LINUX), ("optional-stacks", LINUX), ("lint", LINUX), WINDOW,
                                   *REAL_UPDATE}


@pytest.mark.parametrize("path", [".github/images/chat.png", ".github/images/new/a.webp", ".github/images/b.jpg"])
def test_a_picture_starts_no_job_at_all_unless_git_tracks_it_as_a_program(cs, path):
    assert cs.decide([path], False, lambda wanted: {}, frozenset({path}))[cs.PLAN] == {LINUX: "run"}
    assert cs.decide([path], False, _never, frozenset({"setup.sh"}))[cs.PLAN] == {LINUX: "not needed"}
    decisions = cs.decide([path], False, _never)
    assert {a for systems in decisions.values() for a in systems.values()} == {"not needed"}
    assert set(cs.outputs(decisions, [path])[:-1]) == {
        *(f"{key.replace('-', '_')}=[]" for key in (*cs.JOBS, cs.PLAN)), *(f"{step}=false" for step in cs.STEPS)}


@pytest.mark.parametrize("changed", [
    ["README.md"], ["docs/jobs.md"], ["a/file/nobody/knows.bin"], [".github/images.md"], [".github/dependabot.yml"],
    [".github/images/logo.svg"], [".github/ISSUE_TEMPLATE/bug_report.yml"], [".github/CONTRIBUTING.md"], ["docs/a.png"],
    ["x/.github/images/chat.png"], [".github/images/chat.png", "localm/config.py"]])
def test_any_other_file_starts_the_python_gate(cs, changed):
    assert cs.decide(changed, False, lambda wanted: {})[cs.PLAN] == {LINUX: "run"}


def test_the_hygiene_check_reads_what_nothing_else_does():
    """It finds a home folder or a token in the bytes of a picture (tests/test_check_hygiene_push.py)."""
    steps = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]["mutation-scope"]["steps"]
    jobs = next(i for i, s in enumerate(steps) if s.get("id") == "jobs")
    assert steps[jobs + 1] == {"name": "Hygiene of a change nothing else reads",
                               "if": "steps.jobs.outputs.python_pr_gate_plan == '[]'",
                               "run": "python scripts/check_hygiene.py"}


def test_no_test_and_no_script_names_a_file_nothing_reads(cs):
    """A file somebody starts to read has to leave NOTHING_READS."""
    tracked = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", ".github"], capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout.splitlines()
    unread = [path for path in tracked if cs.NOTHING_READS.match(path)]
    assert len(unread) >= 3
    readers = [REPO_ROOT / f for f in subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "*.py", "*.mjs", "*.toml", "mkdocs.yml", ".github/workflows"],
        capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()]
    texts = {f.relative_to(REPO_ROOT).as_posix(): f.read_text(encoding="utf-8", errors="replace") for f in readers
             if f.is_file() and f.name not in ("test_ci_scope.py", "ci_scope.py")}
    assert {path: [f for f, text in texts.items() if path in text] for path in unread} == {path: [] for path in unread}
    spec = importlib.util.spec_from_file_location("hygiene_for_scope", REPO_ROOT / "scripts" / "check_hygiene.py")
    hygiene = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = hygiene
    spec.loader.exec_module(hygiene)
    assert [path for path in unread if Path(path).suffix.lower() not in hygiene._BINARY_EXTS] == []


@pytest.mark.parametrize("changed,true", [
    (["localm/a.py"], {"ruff"}), (["tests/x.pyw"], {"ruff"}), (["uv.lock"], {"ruff", "lock"}), (["docs/a.md"], set()),
    (["pyproject.toml"], {"ruff", "lock"}), ([".github/workflows/docs.yml"], {"workflows"}), (["a.pyc"], set())])
def test_a_step_of_the_python_gate_runs_for_the_files_it_reads(cs, changed, true):
    lines = dict(line.split("=", 1) for line in cs.outputs({}, changed))
    assert {step for step in cs.STEPS if lines[step] == "true"} == true
    assert all(lines[step] in ("true", "false") for step in cs.STEPS)


def _job(name, step, conclusion="success", step_conclusion="success"):
    return {"name": name, "conclusion": conclusion, "steps": [{"name": step, "conclusion": step_conclusion}]}


_GUI_LINUX = _job("GUI tests (jsdom, ubuntu-latest)", "GUI tests (jsdom)")
_GUI_WINDOWS = _job("GUI tests (jsdom, windows-latest)", "GUI tests (jsdom)")
_LINT = _job("Lint (ruff)", "Type check (basedpyright, baseline ratchet)")


def _green(cs, runs, changed_since, changed=("package.json", "localm/audit.py")):
    """decide() over *runs*, ``{commit: [the jobs of each run, the newest run first]}``, the newest
    commit first; *changed_since* maps a commit to the files that differ to the head."""
    listed = {"workflow_runs": [
        {"id": f"{sha}-{i}", "head_sha": sha * 40, "head_branch": "topic", "event": "pull_request",
         "head_repository": {"full_name": "o/r"}, "run_number": 1000 * (len(runs) - at) - i}
        for at, (sha, found) in enumerate(runs.items()) for i in range(len(found))]}
    listed["workflow_runs"].reverse()
    asked = []

    def api(path):
        if "/jobs" not in path:
            return listed
        asked.append(path)
        sha, i = re.search(r"/runs/(\w)-(\d+)/", path).groups()
        return {"jobs": runs[sha][int(i)]}

    def earlier(wanted):
        return cs.still_green(wanted, EVENT, "o/r", api, commits=lambda head: [sha * 40 for sha in runs],
                              differ=lambda sha, head: changed_since[sha[0]])
    return cs.decide(list(changed), False, earlier), asked


def test_a_green_holds_until_a_file_the_job_looks_at_changes(cs):
    runs = {"b": [[_GUI_LINUX, _GUI_WINDOWS, _LINT]]}
    held, _ = _green(cs, runs, {"b": ["tests/test_a.py"]})
    assert _systems(held) == set()
    assert held["gui-tests"] == dict.fromkeys((WINDOWS, LINUX), "green at " + "b" * 40)
    assert held["lint"] == {LINUX: "green at " + "b" * 40}
    assert _systems(_green(cs, runs, {"b": [GUI]})[0]) == {("gui-tests", WINDOWS), ("gui-tests", LINUX)}
    assert _systems(_green(cs, runs, {"b": ["CHANGELOG.md"]})[0]) == {("gui-tests", LINUX)}
    assert _systems(_green(cs, runs, {"b": ["localm/audit.py"]})[0]) == {("lint", LINUX)}


@pytest.mark.parametrize("jobs", [
    [], [{**_LINT, "conclusion": "cancelled"}], [{**_LINT, "conclusion": None}],
    [{**_LINT, "conclusion": "skipped", "steps": []}], [{**_LINT, "steps": []}], [{**_LINT, "steps": None}],
    [_job("Lint (ruff)", "Type check (basedpyright, baseline ratchet)", step_conclusion="skipped")],
    [_job("Lint", "Type check (basedpyright, baseline ratchet)")],
])
def test_only_a_job_that_did_its_work_and_ended_green_counts(cs, jobs):
    decisions, _ = _green(cs, {"b": [jobs]}, {"b": []}, changed=["localm/b.py"])
    assert _systems(decisions) == {("lint", LINUX)}


def test_an_older_green_holds_when_the_newer_runs_skipped_the_job(cs):
    """The change is taken from the commit of the green, not from the newest one."""
    runs = {"c": [[{**_LINT, "conclusion": "skipped", "steps": []}]], "b": [[], [_LINT]]}
    assert _green(cs, runs, {"c": [], "b": ["tests/test_a.py"]}, ["localm/b.py"])[0]["lint"] == {LINUX: "green at " + "b" * 40}
    assert _systems(_green(cs, runs, {"c": [], "b": ["localm/a.py"]}, ["localm/b.py"])[0]) == {("lint", LINUX)}


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "startup_failure"])
@pytest.mark.parametrize("runs,since", [
    ({"b": [["red"], ["green"]]}, {"b": []}), ({"h": [["red"], ["green"]]}, {}),
    ({"c": [["red"]], "b": [["green"]]}, {"c": ["docs/a.md"], "b": ["docs/a.md"]}),
    ({"c": [["red"]], "b": [[], ["green"]], "a": [["green"]]}, {"c": [], "b": [], "a": []})])
def test_a_later_red_of_the_same_files_outweighs_every_earlier_green(cs, runs, since, conclusion):
    jobs = {"green": _LINT, "red": {**_LINT, "conclusion": conclusion}}
    runs = {sha: [[jobs[j] for j in found] for found in all_] for sha, all_ in runs.items()}
    assert _systems(_green(cs, runs, since, ["localm/b.py"])[0]) == {("lint", LINUX)}


def test_a_green_after_a_red_counts_and_so_does_one_whose_files_are_back(cs):
    red = {**_LINT, "conclusion": "failure"}
    assert _systems(_green(cs, {"b": [[_LINT], [red]]}, {"b": []}, ["localm/b.py"])[0]) == set()
    back = _green(cs, {"c": [[red]], "b": [[_LINT]]}, {"c": ["localm/a.py"], "b": []}, ["localm/b.py"])[0]
    assert back["lint"] == {LINUX: "green at " + "b" * 40}


def test_one_system_red_does_not_cost_the_other_its_green(cs):
    runs = {"b": [[{**_GUI_WINDOWS, "conclusion": "failure"}, _GUI_LINUX, _LINT]]}
    assert _systems(_green(cs, runs, {"b": []})[0]) == {("gui-tests", WINDOWS)}


@pytest.mark.parametrize("path", [
    "localm/a.py", ".github/basedpyright-baseline.json",
    ".github/requirements/torch-cpu.txt", ".github/workflows/ci.yml", "pyproject.toml", "uv.lock"])
def test_what_the_lint_job_reads_ends_its_green(cs, path):
    assert cs.JOBS["lint"].ends_a_green(path, LINUX)


def _steps(key):
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    return "\n".join(str(step.get("run", "")) for step in jobs[key]["steps"])


def test_every_test_file_a_job_names_ends_its_green(cs):
    named = {key: re.findall(r"(?:tests|tests-js|tools)/[\w./-]+\.(?:py|mjs)", _steps(key)) for key in cs.JOBS}
    assert len(named["window-tests"]) == 2 and len(named["proxy-tests"]) == 5 and len(named["voice-stack"]) == 4
    # The optional stacks run whatever test file needs a package; they are needed for the packages alone.
    missed = [(key, path) for key, paths in named.items() for path in paths
              if not cs.JOBS[key].ends_a_green(path, LINUX)]
    assert missed == []


def test_what_npm_test_runs_ends_the_green_of_the_gui_tests(cs):
    script = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))["scripts"]["test"]
    folders = set(re.findall(r"([\w./-]+/)[\w*.-]*\.mjs", script))
    assert "tools/bugreport-proxy/" in folders
    assert all(cs.JOBS["gui-tests"].ends_a_green(f"{folder}x.test.mjs", WINDOWS) for folder in folders)
    assert not cs.JOBS["gui-tests"].looks_at("tools/bugreport-proxy/worker.js", WINDOWS)


def test_the_head_itself_counts_and_the_search_ends_when_every_job_is_found(cs):
    decisions, asked = _green(cs, {"h": [[_LINT]], "b": [[_LINT]]}, {"b": []}, ["localm/b.py"])
    assert decisions["lint"] == {LINUX: "green at " + "h" * 40} and len(asked) == 1


def test_no_more_than_a_dozen_runs_are_read(cs):
    decisions, asked = _green(cs, {"b": [[]] * 40}, {"b": []}, ["localm/b.py"])
    assert len(asked) == cs._RUNS and _systems(decisions) == {("lint", LINUX)}


def _main(cs, monkeypatch, tmp_path, event=EVENT, changed="localm/a.py\0", api=None, tracked=""):
    event_file, out = tmp_path / "event.json", tmp_path / "out"
    event_file.write_text(json.dumps(event), encoding="utf-8")
    for name, value in {"GITHUB_EVENT_PATH": event_file, "GITHUB_OUTPUT": out, "GITHUB_REPOSITORY": "o/r"}.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    def git(*args):
        if isinstance(changed, Exception):
            raise changed
        if args == ("ls-files", "-s", "-z"):
            return tracked
        assert args == ("diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD")
        return changed
    monkeypatch.setattr(cs.tests_since, "_git", git)
    monkeypatch.setattr(cs, "still_green", api or (lambda *a: {}))
    status = cs.main(["--github-output"])
    return status, dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines()) if out.exists() else {}


def test_a_picture_git_tracks_as_a_program_starts_the_python_gate(cs, monkeypatch, tmp_path):
    picture = ".github/images/a.png"
    for mode, plan in (("100644", []), ("100755", [LINUX])):
        (tmp_path / "out").unlink(missing_ok=True)
        status, out = _main(cs, monkeypatch, tmp_path, changed=f"{picture}\0",
                            tracked=f"100755 {'a' * 40} 0\tsetup.sh\0{mode} {'b' * 40} 0\t{picture}\0")
        assert status == 0 and json.loads(out["python_pr_gate_plan"]) == plan


def test_the_outputs_name_the_systems_of_every_job_and_the_decisions(cs, monkeypatch, tmp_path):
    status, out = _main(cs, monkeypatch, tmp_path, changed=f"{GUI}\0docs/a.md\0")
    assert status == 0
    decisions = json.loads(out.pop("decisions"))
    assert {step: out.pop(step) for step in cs.STEPS} == dict.fromkeys(cs.STEPS, "false")
    assert {k: json.loads(v) for k, v in out.items()} == {
        "gui_tests": [LINUX], "lint": [], "native_decode": [], "optional_stacks": [],
        "proxy_tests": [], "real_update": [], "voice_stack": [], "window_tests": [], "python_pr_gate_plan": [LINUX]}
    assert decisions["gui-tests"] == {WINDOWS: "not needed", LINUX: "run"} and decisions["voice-stack"] == {LINUX: "not needed"}


@pytest.mark.parametrize("error", [urllib.error.URLError("down"), OSError("x"), ValueError("no json"), KeyError("head"),
                                   subprocess.CalledProcessError(128, "git")])
def test_when_the_earlier_runs_cannot_be_read_every_needed_job_runs(cs, monkeypatch, tmp_path, capsys, error):
    def api(*args):
        raise error
    status, out = _main(cs, monkeypatch, tmp_path, api=api)
    assert status == 0 and out["lint"] == '["ubuntu-latest"]'
    assert "::warning::the earlier runs cannot be read" in capsys.readouterr().out


@pytest.mark.parametrize("event,changed", [({}, ""), (EVENT, subprocess.CalledProcessError(128, "git"))])
def test_a_change_that_cannot_be_read_fails_the_job(cs, monkeypatch, tmp_path, event, changed):
    assert _main(cs, monkeypatch, tmp_path, event=event, changed=changed) == (1, {})


def test_the_label_is_read_from_the_pull_request(cs, monkeypatch, tmp_path):
    event = {"pull_request": {**EVENT["pull_request"], "labels": [{"name": "codeql"}, {"name": "full-ci"}]}}
    assert _main(cs, monkeypatch, tmp_path, event=event)[1]["gui_tests"] == json.dumps([WINDOWS, LINUX])
    event["pull_request"]["labels"].pop()
    assert _main(cs, monkeypatch, tmp_path, event=event)[1]["gui_tests"] == "[]"


def test_every_job_in_the_table_is_the_one_in_the_workflow(cs):
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    scope = jobs["mutation-scope"]
    step = next(s for s in scope["steps"] if s.get("id") == "jobs")
    assert step["run"] == "python scripts/ci_scope.py --github-output" and step["if"] == "github.event_name == 'pull_request'"
    assert scope["permissions"] == {"contents": "read", "actions": "read"}
    assert scope["steps"][0]["with"]["fetch-depth"] == 0
    assert scope["outputs"]["decisions"] == "${{ steps.jobs.outputs.decisions }}"
    behind = {name for name, job in jobs.items() if "mutation-scope" in job.get("needs", [])}
    assert behind == set(cs.JOBS) | {"mutation-run", "mutation-test", "merge-policy", cs.PLAN}
    assert {name: scope["outputs"][name] for name in ("python_pr_gate_plan", *cs.STEPS)} == {
        name: f"${{{{ steps.jobs.outputs.{name} }}}}" for name in ("python_pr_gate_plan", *cs.STEPS)}
    for key, entry in cs.JOBS.items():
        job, output = jobs[key], key.replace("-", "_")
        assert job["name"] == entry.name.replace("{os}", "${{ matrix.os }}")
        assert [s.get("name") for s in job["steps"]].count(entry.step) == 1
        assert scope["outputs"][output] == f"${{{{ steps.jobs.outputs.{output} }}}}"
        assert job["needs"] == ["changes", "mutation-scope"]
        assert " ".join(job["if"].split()).endswith(
            "(github.event_name != 'pull_request' || (needs.mutation-scope.result == 'success' && "
            f"needs.mutation-scope.outputs.{output} != '[]'))")
        if len(entry.systems) > 1:
            assert job["strategy"]["matrix"]["os"] == (
                f"${{{{ fromJSON(github.event_name == 'pull_request' && needs.mutation-scope.outputs.{output} || "
                f"'{json.dumps(list(entry.systems))}') }}}}")
        else:
            assert job["runs-on"] in (LINUX, OWN_LINUX)
        assert not any("scope" in str(s.get("if", "")) for s in job["steps"])


def test_the_full_check_uses_our_runner_only_when_asked_and_the_night_never_asks():
    flow = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    asked = flow[True]["workflow_dispatch"]["inputs"]["own_linux"]      # yaml reads the key "on" as True
    assert (asked["type"], asked["default"]) == ("boolean", False)
    for key in ("test-shard", "test", "native-decode", "real-update"):
        assert flow["jobs"][key]["runs-on"] == (
            "${{ matrix.os == 'ubuntu-latest' && inputs.own_linux && vars.LINUX_RUNNER || matrix.os }}")
    assert "own_linux" not in (REPO_ROOT / "scripts" / "night_plan.py").read_text(encoding="utf-8")
