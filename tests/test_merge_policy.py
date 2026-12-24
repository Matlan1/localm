# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/merge_policy.py, the decision behind the `merge-policy` job in
ci.yml, and the shape of that job.

The policy's contract: lint and mutation-scope must succeed on every pull
request; without the `full-ci` label python-pr-gate must succeed and the
change must not be a final release (a beta may be); with the label the matrix and gui-tests must
succeed; mutation-test must succeed when mutation-scope selected a mutation
shard, and otherwise blocks when it ran and failed and is neutral when it
was skipped; a release
PR of a final version without the label fails with the label named, every other PR merges
without the matrix; a skipped, failed, cancelled or missing needed job never
passes.
The last section binds the script to the real tree and pins the ci.yml job so
it cannot be quietly skipped, narrowed or made non-blocking.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "merge_policy.py"
_CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"

GREEN_UNLABELLED = {"python-pr-gate": "success", "python-pr-gate-windows": "success",
                    "lint": "success",
                    "gui-tests": "skipped", "test": "skipped", "proxy-tests": "skipped",
                    "voice-stack": "skipped", "optional-stacks": "skipped",
                    "mutation-scope": "success", "mutation-test": "skipped"}
GREEN_LABELLED = {"python-pr-gate": "skipped", "python-pr-gate-windows": "skipped",
                  "lint": "success",
                  "gui-tests": "success", "test": "success", "proxy-tests": "skipped",
                  "voice-stack": "skipped", "optional-stacks": "success",
                  "mutation-scope": "success", "mutation-test": "skipped"}
#: What mutation-scope decided about a change that needs lint alone.
SCOPE = {"lint": {"ubuntu-latest": "run"},
         "gui-tests": {"windows-latest": "not needed", "ubuntu-latest": "green at " + "a" * 40},
         "proxy-tests": {"ubuntu-latest": "not needed"}, "voice-stack": {"ubuntu-latest": "not needed"},
         "optional-stacks": {"ubuntu-latest": "not needed"}, "native-decode": {"windows-latest": "run"}}


def _load(path=_SCRIPT, name="merge_policy"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mp():
    return _load()


def _decide(mp, *args, scope=SCOPE, **kwargs):
    return mp.decide(*args, scope=scope, **kwargs)


# --- classifying the change -------------------------------------------------

@pytest.mark.parametrize("path, category", [
    ("VERSION", "release"),
    ("localm/auth.py", "trust boundary"),
    ("localm/scopes.py", "trust boundary"),
    ("localm/tls.py", "trust boundary"),
    ("localm/bindhost.py", "trust boundary"),
    ("localm/netlisten.py", "trust boundary"),
    ("localm/portmux.py", "trust boundary"),
    ("localm/netpolicy.py", "trust boundary"),
    ("localm/netpin.py", "trust boundary"),
    ("localm/pathsafe.py", "trust boundary"),
    ("localm/config.py", "trust boundary"),
    ("localm/plugins/engine.py", "plugin engine"),
    ("localm/plugins/contract.py", "plugin engine"),
    ("localm/plugins/loader.py", "plugin engine"),
    ("localm/inference/engine.py", "inference"),
    ("localm/inference/http_server.py", "inference"),
    ("localm/inference/backends/llamacpp/_worker.py", "inference"),
    ("localm/inference/_embedder_runner.py", "inference"),
    ("localm/_mp_spawn.py", "inference"),
    ("localm/setup_llama/cli.py", "inference"),
    ("runtime/localm_llama_runtime/__init__.py", "inference"),
    ("pyproject.toml", "packaging"),
    ("uv.lock", "packaging"),
    ("setup.sh", "packaging"),
    ("setup.bat", "packaging"),
    ("install.sh", "packaging"),
    ("installer/gui.py", "packaging"),
    ("launcher.pyw", "packaging"),
    ("localm/updater.py", "packaging"),
    ("localm/_apply_update.py", "packaging"),
    (".github/workflows/ci.yml", "CI workflows"),
    (".github/workflows/publish-pypi.yml", "CI workflows"),
    ("scripts/affected_tests.py", "CI workflows"),
    ("scripts/run_affected_tests.py", "CI workflows"),
    ("scripts/merge_policy.py", "CI workflows"),
    ("scripts/check_coverage_floors.py", "CI workflows"),
])
def test_each_matrix_category_matches_its_files(mp, path, category):
    found = mp.classify([path])
    assert len(found) == 1, found
    (name, files), = found.items()
    assert name.startswith(category)
    assert files == [path]


@pytest.mark.parametrize("path", [
    "docs/architecture.md",
    "README.md",
    "CHANGELOG.md",
    "tests/test_auth.py",
    "tests/conftest.py",
    "localm/inference/routes/admin.py",
    "localm/inference/routes/__init__.py",
    "localm/plugins/gui/static/app/init.js",
    "localm/plugins/coder/plug.py",
    "localm/plugins/builtin/chat/plug.py",
    "localm/plugins/mcpserver/server.py",
    "localm/bugreport/__init__.py",
    "localm/discover.py",
    "scripts/check_hygiene.py",
    "scripts/write_coverage_summary.py",
    ".github/dependabot.yml",
    ".github/workflows-parked/build-llama-cuda-linux.yml",
    "package.json",
    "localm/authx.py",
    "VERSIONS",
])
def test_files_outside_every_category_need_no_matrix(mp, path):
    assert mp.classify([path]) == {}


def test_a_route_change_is_excluded_from_the_inference_category_by_the_bang_pattern(mp):
    patterns = mp.CATEGORIES["inference, workers and the native binding"]
    assert "!localm/inference/routes/**" in patterns
    assert mp.matches("localm/inference/routes/admin.py", patterns) is False
    assert mp.matches("localm/inference/engine.py", patterns) is True


def test_star_stays_within_one_segment_and_double_star_crosses(mp):
    assert mp.matches("localm/plugins/engine.py", ("localm/plugins/*.py",))
    assert not mp.matches("localm/plugins/gui/plug.py", ("localm/plugins/*.py",))
    assert mp.matches("localm/plugins/gui/plug.py", ("localm/plugins/**",))
    assert not mp.matches("localm/plugins_engine.py", ("localm/plugins/*.py",))
    assert mp.matches("a/b.py", ("a/?.py",))
    assert not mp.matches("a/bc.py", ("a/?.py",))


def test_backslash_paths_are_matched_and_reported_with_forward_slashes(mp):
    found = mp.classify(["localm\\auth.py", ".github\\workflows\\ci.yml"])
    assert [f for files in found.values() for f in files] == [
        "localm/auth.py", ".github/workflows/ci.yml"]


def test_classify_keeps_category_order_and_sorts_files_within_one(mp):
    found = mp.classify(["setup.sh", "VERSION", "localm/tls.py", "install.sh", "localm/auth.py"])
    assert list(found) == [
        "release",
        "trust boundary (auth, scopes, TLS, bind handling, network policy, path safety, config)",
        "packaging and installers"]
    assert found["packaging and installers"] == ["install.sh", "setup.sh"]


def test_every_pattern_names_something_that_exists_in_the_tree(mp):
    """A category pattern that matches no tracked path is a typo the policy
    would never notice."""
    tracked = []
    for extra in ((), ("--others", "--exclude-standard")):
        tracked += subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", *extra],
                                  capture_output=True, text=True, encoding="utf-8",
                                  check=True).stdout.splitlines()
    for name, patterns in mp.CATEGORIES.items():
        for pattern in patterns:
            bare = pattern.lstrip("!")
            hits = [p for p in tracked if mp.matches(p, (bare,))]
            assert hits, f"{name}: pattern {pattern!r} matches no tracked file"


# --- the decision -------------------------------------------------------------

def test_a_docs_only_unlabelled_pr_passes_on_the_cheap_jobs(mp):
    v = _decide(mp, False, GREEN_UNLABELLED, {})
    assert v.ok and v.reasons == []
    assert v.is_release is False


@pytest.mark.parametrize("path", [
    "localm/auth.py", "localm/inference/engine.py", "pyproject.toml", "setup.sh",
    ".github/workflows/ci.yml", "localm/plugins/engine.py", "scripts/merge_policy.py"])
def test_a_matrix_category_alone_never_blocks_an_unlabelled_pr(mp, path):
    """The two-platform matrix runs at release, not on an ordinary PR."""
    categories = mp.classify([path])
    assert categories and mp.RELEASE not in categories
    v = _decide(mp, False, GREEN_UNLABELLED, categories)
    assert v.ok, v.reasons
    assert v.categories == categories


def test_a_release_without_the_label_fails_naming_version_and_the_label(mp):
    v = _decide(mp, False, GREEN_UNLABELLED, mp.classify(["VERSION", "CHANGELOG.md"]))
    assert not v.ok
    assert len(v.reasons) == 1
    assert "release" in v.reasons[0] and "VERSION" in v.reasons[0]
    assert "full-ci" in v.reasons[0]
    assert v.is_release is True


def test_a_release_tested_from_a_finished_matrix_needs_no_label(mp):
    changed = mp.classify(["VERSION", "CHANGELOG.md"])
    assert _decide(mp, False, GREEN_UNLABELLED, changed, matrix_at="a" * 40).ok
    for job in ("python-pr-gate", "python-pr-gate-windows"):
        assert not _decide(mp, False, {**GREEN_UNLABELLED, job: "failure"}, changed, matrix_at="a" * 40).ok


@pytest.mark.parametrize("base, code", [("a" * 40, 0), ("origin/master", 1)])
def test_only_a_named_commit_lifts_the_label_for_a_release(mp, tmp_path, base, code):
    since = tmp_path / "since.json"
    since.write_text(json.dumps({"base": base, "also": []}), encoding="utf-8")
    results = [a for job, res in GREEN_UNLABELLED.items() for a in ("--result", f"{job}={res}")]
    assert mp.main(["--full-ci", "false", "--mutation-modules", "[]", "--files", "VERSION",
                    "--version", "1.2.3", "--since", str(since), "--scope", json.dumps(SCOPE),
                    *results]) == code


@pytest.mark.parametrize("version, code", [
    ("1.2.3b1", 0), ("1.2.3b12\n", 0), ("1.2.3", 1), ("1.2.3rc1", 1), ("1.2.3b", 1),
    ("1.2.3b1.dev0", 1), ("", 1)])
def test_only_a_beta_needs_no_label(mp, version, code):
    results = [a for job, res in GREEN_UNLABELLED.items() for a in ("--result", f"{job}={res}")]
    assert mp.main(["--full-ci", "false", "--mutation-modules", "[]", "--files", "VERSION",
                    "--version", version, "--scope", json.dumps(SCOPE), *results]) == code


@pytest.mark.parametrize("version, ok", [("1.2.3b1\n", True), ("1.2.3\n", False)])
def test_the_version_is_read_from_the_version_file(mp, monkeypatch, tmp_path, version, ok):
    (tmp_path / "VERSION").write_text(version, encoding="utf-8")
    monkeypatch.setattr(mp, "REPO", tmp_path)
    assert mp.evaluate(False, GREEN_UNLABELLED, "origin/master", ["VERSION"], scope=SCOPE).ok is ok


@pytest.mark.parametrize("job", ["python-pr-gate", "python-pr-gate-windows", "lint"])
def test_a_beta_still_needs_every_other_job(mp, job):
    changed = mp.classify(["VERSION", "CHANGELOG.md"])
    assert _decide(mp, False, GREEN_UNLABELLED, changed, beta=True).ok
    for result in ("failure", "skipped"):
        assert not _decide(mp, False, {**GREEN_UNLABELLED, job: result}, changed, beta=True).ok


def test_a_release_with_the_label_and_a_green_matrix_passes(mp):
    v = _decide(mp, True, GREEN_LABELLED, mp.classify(["VERSION", "CHANGELOG.md"]))
    assert v.ok, v.reasons


def test_a_trust_boundary_change_with_the_label_and_a_green_matrix_passes(mp):
    v = _decide(mp, True, GREEN_LABELLED, mp.classify(["localm/auth.py"]))
    assert v.ok, v.reasons


def test_the_labelled_arm_fails_when_the_matrix_was_skipped_rather_than_passing_silently(mp):
    v = _decide(mp, True, {**GREEN_LABELLED, "test": "skipped"}, {})
    assert not v.ok
    assert v.reasons == ["test: skipped (must be success on a labelled PR)"]


def test_the_labelled_arm_fails_on_a_red_matrix(mp):
    v = _decide(mp, True, {**GREEN_LABELLED, "test": "failure"}, {})
    assert not v.ok
    assert v.reasons == ["test: failure"]


def test_the_labelled_arm_fails_when_gui_tests_was_skipped_rather_than_passing_silently(mp):
    v = _decide(mp, True, {**GREEN_LABELLED, "gui-tests": "skipped"}, {})
    assert not v.ok
    assert v.reasons == ["gui-tests: skipped (must be success on a labelled PR)"]


def test_the_labelled_arm_fails_on_red_gui_tests(mp):
    v = _decide(mp, True, {**GREEN_LABELLED, "gui-tests": "failure"}, {})
    assert not v.ok
    assert v.reasons == ["gui-tests: failure"]


@pytest.mark.parametrize("gui", ["skipped", "success"])
def test_an_unlabelled_pr_passes_with_gui_tests_skipped_or_green(mp, gui):
    v = _decide(mp, False, {**GREEN_UNLABELLED, "gui-tests": gui},
                  mp.classify(["localm/plugins/gui/static/app/chat.js"]))
    assert v.ok, v.reasons


SCOPED = ("lint", "gui-tests", "proxy-tests", "voice-stack", "optional-stacks")


@pytest.mark.parametrize("job", SCOPED)
@pytest.mark.parametrize("answers,passes", [
    ({"ubuntu-latest": "not needed"}, True), ({"ubuntu-latest": "green at " + "b" * 40}, True),
    ({"windows-latest": "green at " + "b" * 40, "ubuntu-latest": "not needed"}, True),
    ({"ubuntu-latest": "run"}, False), ({"windows-latest": "run", "ubuntu-latest": "not needed"}, False),
    ({"ubuntu-latest": ""}, False), ({"ubuntu-latest": None}, False), ({"ubuntu-latest": "maybe"}, False),
])
def test_a_skipped_job_passes_only_when_it_was_not_needed_or_is_still_green(mp, job, answers, passes):
    v = _decide(mp, False, {**GREEN_UNLABELLED, job: "skipped"}, {}, scope={**SCOPE, job: answers})
    assert v.ok is passes, v.reasons
    assert passes or v.reasons == [f"{job}: skipped (this pull request needs it)"]


@pytest.mark.parametrize("job", SCOPED)
@pytest.mark.parametrize("result", ["failure", "cancelled", "missing"])
def test_a_red_job_blocks_whatever_was_decided_about_it(mp, job, result):
    v = _decide(mp, False, {**GREEN_UNLABELLED, job: result}, {}, scope={**SCOPE, job: {"ubuntu-latest": "not needed"}})
    assert v.reasons == [f"{job}: {result}"]


@pytest.mark.parametrize("scope", [None, {}, {"lint": {}}, {"lint": "run"}, {k: v for k, v in SCOPE.items() if k != "lint"}])
def test_a_job_nothing_was_decided_about_blocks(mp, scope):
    v = _decide(mp, False, GREEN_UNLABELLED, {}, scope=scope)
    assert "lint: mutation-scope decided nothing about it" in v.reasons


def test_the_scoped_jobs_are_those_of_the_deciding_script(mp):
    assert set(mp.SCOPED) == set(SCOPED) == set(mp.ci_scope.JOBS) - {"native-decode"}


def test_an_unlabelled_pr_fails_when_its_gui_tests_failed(mp):
    v = _decide(mp, False, {**GREEN_UNLABELLED, "gui-tests": "failure"}, {})
    assert not v.ok
    assert v.reasons == ["gui-tests: failure"]


@pytest.mark.parametrize("gate", ["python-pr-gate", "python-pr-gate-windows"])
def test_the_unlabelled_arm_fails_when_the_gate_was_skipped_rather_than_passing_silently(mp, gate):
    v = _decide(mp, False, {**GREEN_UNLABELLED, gate: "skipped"}, {})
    assert not v.ok
    assert v.reasons == [f"{gate}: skipped (must be success on an unlabelled PR)"]


@pytest.mark.parametrize("gate", ["python-pr-gate", "python-pr-gate-windows"])
def test_the_unlabelled_arm_fails_on_a_red_gate(mp, gate):
    v = _decide(mp, False, {**GREEN_UNLABELLED, gate: "failure"}, {})
    assert not v.ok
    assert v.reasons == [f"{gate}: failure"]


@pytest.mark.parametrize("job", ["mutation-scope", "lint"])
@pytest.mark.parametrize("full_ci, results", [(False, GREEN_UNLABELLED), (True, GREEN_LABELLED)])
@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped"])
def test_the_jobs_every_pr_runs_must_succeed_on_both_arms(mp, job, full_ci, results, result):
    v = _decide(mp, full_ci, {**results, job: result}, {})
    assert not v.ok
    assert len(v.reasons) == 1 and v.reasons[0].startswith(f"{job}: {result}")


@pytest.mark.parametrize("full_ci, results", [(False, GREEN_UNLABELLED), (True, GREEN_LABELLED)])
def test_a_red_mutation_scope_fails_an_otherwise_green_pr(mp, full_ci, results):
    """NEGATIVE: mutation-scope exits 1 when it cannot tell whether the change
    touches the mutation-tested trust boundary; that unknown never merges."""
    v = _decide(mp, full_ci, {**results, "mutation-scope": "failure"},
                  mp.classify(["localm/auth.py"]))
    assert not v.ok
    assert v.reasons == ["mutation-scope: failure"]


@pytest.mark.parametrize("job", ["python-pr-gate", "python-pr-gate-windows", "test", "gui-tests"])
@pytest.mark.parametrize("result", ["failure", "cancelled"])
def test_a_job_skipped_by_design_on_one_arm_still_fails_that_arm_when_it_ran_red(mp, job, result):
    v = _decide(mp, job.startswith("python-pr-gate"), {**GREEN_LABELLED, **GREEN_UNLABELLED,
                                           "test": "success", job: result}, {})
    assert not v.ok
    assert f"{job}: {result}" in v.reasons


@pytest.mark.parametrize("full_ci, results", [(False, GREEN_UNLABELLED), (True, GREEN_LABELLED)])
def test_mutation_test_blocks_when_it_ran_red_and_is_neutral_when_skipped(mp, full_ci, results):
    assert _decide(mp, full_ci, {**results, "mutation-test": "skipped"}, {}).ok
    assert _decide(mp, full_ci, {**results, "mutation-test": "success"}, {}).ok
    for result in ("failure", "cancelled"):
        v = _decide(mp, full_ci, {**results, "mutation-test": result}, {})
        assert not v.ok
        assert v.reasons == [f"mutation-test: {result}"]


@pytest.mark.parametrize("full_ci, results", [(False, GREEN_UNLABELLED), (True, GREEN_LABELLED)])
def test_a_change_needing_mutation_shards_merges_only_on_their_green_gate(mp, full_ci, results):
    """NEGATIVE: a change that touches a mutation-tested module never merges
    on a skipped, failed or cancelled mutation-test."""
    green = {**results, "mutation-test": "success"}
    assert _decide(mp, full_ci, green, {}, ["auth", "config"]).ok
    for result in ("skipped", "failure", "cancelled", "missing"):
        v = _decide(mp, full_ci, {**results, "mutation-test": result}, {}, ["auth", "config"])
        assert not v.ok, result
        assert ("mutation-test: " + result + " (must be success: this change needs the "
                "mutation shards of auth, config)") in v.reasons


def test_no_selected_shard_keeps_a_skipped_mutation_test_neutral(mp):
    assert _decide(mp, False, GREEN_UNLABELLED, {}, []).ok
    assert _decide(mp, False, GREEN_UNLABELLED, {}, None).ok


@pytest.mark.parametrize("job", ["python-pr-gate", "lint", "gui-tests", "test",
                                 "mutation-scope", "mutation-test"])
def test_a_missing_result_never_passes(mp, job):
    for full_ci, results in ((False, GREEN_UNLABELLED), (True, GREEN_LABELLED)):
        results = {k: v for k, v in results.items() if k != job}
        v = _decide(mp, full_ci, results, {})
        assert not v.ok, (full_ci, job)
        assert f"{job}: missing" in v.reasons


def test_an_unknown_result_string_never_passes(mp):
    v = _decide(mp, False, {**GREEN_UNLABELLED, "lint": "SUCCESS "}, {})
    assert not v.ok
    assert v.reasons[0].startswith("lint: SUCCESS ")


# --- the summary and the command line ---------------------------------------

def test_the_summary_carries_the_verdict_the_results_and_the_reasons(mp):
    v = _decide(mp, False, GREEN_UNLABELLED, mp.classify(["VERSION", "localm/auth.py"]))
    text = mp.render_summary(v)
    assert "**FAIL**" in text and "**PASS**" not in text
    assert "- this is a release (VERSION changed)" in text
    assert "`full-ci` label: no" in text
    assert "| python-pr-gate | success |" in text and "| test | skipped |" in text
    assert "| mutation-scope | success |" in text
    assert "- release: `VERSION`" in text
    assert "`localm/auth.py`" in text
    ok = mp.render_summary(_decide(mp, True, GREEN_LABELLED, {}))
    assert "**PASS**" in ok and "No changed file is in a matrix category." in ok


def _run(args, env_extra=None):
    return subprocess.run([sys.executable, str(_SCRIPT), *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "GITHUB_STEP_SUMMARY": "", **(env_extra or {})})


_SCOPE_ARGS = ["--result", "proxy-tests=skipped", "--result", "voice-stack=skipped",
               "--result", "optional-stacks=skipped", "--scope", json.dumps(SCOPE)]
_GREEN_UNLABELLED_ARGS = ["--full-ci", "false", "--result", "python-pr-gate=success",
                          "--result", "python-pr-gate-windows=success",
                          "--result", "lint=success", "--result", "gui-tests=success",
                          "--result", "test=skipped", "--result", "mutation-scope=success",
                          "--result", "mutation-test=skipped", *_SCOPE_ARGS, "--mutation-modules", "[]"]
_GREEN_LABELLED_ARGS = ["--full-ci", "true", "--result", "python-pr-gate=skipped",
                        "--result", "python-pr-gate-windows=skipped",
                        "--result", "lint=success", "--result", "gui-tests=success",
                        "--result", "test=success", "--result", "mutation-scope=success",
                        "--result", "mutation-test=skipped", *_SCOPE_ARGS, "--mutation-modules", "[]"]


def test_main_passes_a_docs_only_change():
    proc = _run([*_GREEN_UNLABELLED_ARGS, "--files", "docs/architecture.md"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "**PASS**" in proc.stdout
    assert "No changed file is in a matrix category." in proc.stdout


def test_main_passes_an_unlabelled_trust_boundary_change_and_lists_the_category():
    proc = _run([*_GREEN_UNLABELLED_ARGS, "--files", "localm/auth.py"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "**PASS**" in proc.stdout
    assert "- trust boundary" in proc.stdout and "`localm/auth.py`" in proc.stdout


def test_main_fails_an_unlabelled_release():
    proc = _run([*_GREEN_UNLABELLED_ARGS, "--version", "1.2.3", "--files", "VERSION", "CHANGELOG.md"])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "**FAIL**" in proc.stdout
    assert "this is a release (VERSION changed)" in proc.stdout
    assert "labelled `full-ci`" in proc.stdout


def test_main_passes_a_labelled_release_with_a_green_matrix():
    proc = _run([*_GREEN_LABELLED_ARGS, "--files", "VERSION", "CHANGELOG.md"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "**PASS**" in proc.stdout


def test_main_fails_a_labelled_pr_whose_matrix_did_not_run():
    args = [a if a != "test=success" else "test=skipped" for a in _GREEN_LABELLED_ARGS]
    proc = _run([*args, "--files", "docs/architecture.md"])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "test: skipped (must be success on a labelled PR)" in proc.stdout


def test_main_fails_a_pr_whose_mutation_scope_failed():
    args = [a if a != "mutation-scope=success" else "mutation-scope=failure"
            for a in _GREEN_UNLABELLED_ARGS]
    proc = _run([*args, "--files", "localm/auth.py"])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "**FAIL**" in proc.stdout
    assert "- mutation-scope: failure" in proc.stdout
    assert "| mutation-scope | failure |" in proc.stdout


def test_main_fails_a_change_whose_mutation_shards_did_not_run():
    args = [a if a != "[]" else '["auth"]' for a in _GREEN_UNLABELLED_ARGS]
    proc = _run([*args, "--files", "localm/auth.py"])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "mutation-test: skipped (must be success" in proc.stdout
    assert "Mutation shards this change needs: `auth`" in proc.stdout
    green = [a if a != "mutation-test=skipped" else "mutation-test=success" for a in args]
    assert _run([*green, "--files", "localm/auth.py"]).returncode == 0


@pytest.mark.parametrize("value", ["", "auth", '{"auth": 1}', "[1]", '[""]'])
def test_main_refuses_a_malformed_mutation_modules_value(value):
    args = [a if a != "[]" else value for a in _GREEN_UNLABELLED_ARGS]
    proc = _run([*args, "--files", "localm/auth.py"])
    assert proc.returncode == 2, proc.stdout + proc.stderr


def test_main_requires_the_mutation_modules_value():
    """NEGATIVE: a workflow that stops passing the selection fails closed."""
    args = _GREEN_UNLABELLED_ARGS[:-2]
    proc = _run([*args, "--files", "localm/auth.py"])
    assert proc.returncode == 2
    assert "--mutation-modules is required" in proc.stderr


@pytest.mark.parametrize("value,status,needle", [
    ("", 1, "lint: mutation-scope decided nothing about it"), ("{}", 1, "lint: mutation-scope decided nothing about it"),
    ("[]", 2, "expected a JSON object"), ("{", 2, "not JSON"), (None, 2, "--scope")])
def test_main_never_passes_without_the_decisions(value, status, needle):
    i = _GREEN_UNLABELLED_ARGS.index("--scope")
    args = _GREEN_UNLABELLED_ARGS[:i] + ([] if value is None else ["--scope", value]) + _GREEN_UNLABELLED_ARGS[i + 2:]
    proc = _run([*args, "--files", "docs/architecture.md"])
    assert proc.returncode == status and needle in proc.stdout + proc.stderr


def test_main_writes_the_summary_to_the_step_summary_file(tmp_path):
    summary = tmp_path / "summary.md"
    proc = _run([*_GREEN_UNLABELLED_ARGS, "--files", "docs/architecture.md"],
                {"GITHUB_STEP_SUMMARY": str(summary)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert summary.read_text(encoding="utf-8").startswith("### Merge policy")


def test_main_refuses_a_result_for_a_job_the_policy_does_not_know():
    proc = _run(["--full-ci", "false", "--result", "abi-check=success"])
    assert proc.returncode == 2
    assert ("python-pr-gate, python-pr-gate-windows, lint, gui-tests, proxy-tests, voice-stack, "
            "optional-stacks, test, mutation-scope, mutation-test") in proc.stderr


def test_evaluate_reads_the_change_from_git_when_no_files_are_given(mp, monkeypatch):
    seen = {}
    monkeypatch.setattr(mp.affected_tests, "changed_files",
                        lambda base: (seen.setdefault("base", base) and ["VERSION"],
                                      "deadbeef"))
    v = mp.evaluate(False, GREEN_UNLABELLED, "origin/master", None, version="1.2.3", scope=SCOPE)
    assert seen["base"] == "origin/master"
    assert not v.ok and "VERSION" in v.reasons[0]


def test_a_change_to_the_policy_itself_selects_this_file(mp):
    assert "CI workflows and gates" in mp.classify(["scripts/merge_policy.py"])
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "affected_tests.py"), "--why",
         "--files", "scripts/merge_policy.py"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "tests/test_merge_policy.py" in proc.stdout


# --- the ci.yml job ----------------------------------------------------------

def _load_workflow(path):
    wf = yaml.safe_load(path.read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))
    return wf


def _norm(expr):
    return " ".join(str(expr).split())


def _merge_policy_names(name):
    """The (pull_request, other event) check names a `${{ cond && 'a' || 'b' }}` job name resolves to."""
    m = re.fullmatch(r"\$\{\{ github\.event_name == 'pull_request' && '([^']+)' \|\| '([^']+)' \}\}", _norm(name))
    assert m, f"the merge-policy job name must be the pull_request conditional, got {name!r}"
    return m.group(1), m.group(2)


def test_the_merge_policy_check_name_exists_only_on_pull_request_runs():
    ci = _load_workflow(_CI)
    on_pull_request, elsewhere = _merge_policy_names(ci["jobs"]["merge-policy"]["name"])
    assert on_pull_request == "merge-policy"
    assert elsewhere != "merge-policy"
    assert "pull_request" in ci["on"], "the check only ever reports on pull_request"
    assert "push" in ci["on"], "the push trigger is why a second, skipped run of this job exists"


def test_the_master_ruleset_requires_exactly_the_checks_the_workflows_report():
    rules = json.loads((REPO_ROOT / ".github" / "rulesets" / "master.json").read_text(encoding="utf-8"))["rules"]
    required = next(r for r in rules if r["type"] == "required_status_checks")["parameters"]["required_status_checks"]
    assert {c["context"] for c in required} == {"merge-policy"}
    assert {c["integration_id"] for c in required} == {15368}, "GitHub Actions app: no other app may satisfy a required check"
    pr_rule = next(r for r in rules if r["type"] == "pull_request")["parameters"]
    assert pr_rule["required_approving_review_count"] == 0 and pr_rule["require_code_owner_review"] is False
    assert {"deletion", "non_fast_forward"} <= {r["type"] for r in rules}


def test_the_merge_policy_job_cannot_be_skipped_green():
    ci = _load_workflow(_CI)
    job = ci["jobs"]["merge-policy"]
    assert _merge_policy_names(job["name"]) == ("merge-policy", "merge-policy (pull_request runs only)")
    assert sorted(job["needs"]) == ["gui-tests", "lint", "mutation-scope", "mutation-test", "optional-stacks",
                                    "proxy-tests", "python-pr-gate", "python-pr-gate-windows", "test", "voice-stack"]
    cond = _norm(job["if"])
    assert "!cancelled()" in cond or "always()" in cond, (
        "without a status function success() is implied and a failed or skipped needed job "
        "skips this one, which reads as a pass")
    assert "github.event_name == 'pull_request'" in cond
    assert isinstance(job.get("timeout-minutes"), int)
    assert "strategy" not in job
    for step in job["steps"]:
        assert not step.get("continue-on-error"), f"{step.get('name')} must be able to fail the job"
        assert step.get("if") is None, f"{step.get('name')} must run unconditionally"


def test_the_merge_policy_job_feeds_the_script_every_needed_result_and_the_label(mp):
    ci = _load_workflow(_CI)
    job = ci["jobs"]["merge-policy"]
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    run_steps = [s for s in job["steps"] if "merge_policy.py" in s.get("run", "")]
    assert len(run_steps) == 1
    step = run_steps[0]
    cmd = _norm(step["run"])
    env = step["env"]
    assert env["FULL_CI"] == "${{ contains(github.event.pull_request.labels.*.name, 'full-ci') }}"
    assert sorted(job["needs"]) == sorted(mp.JOBS), "the job needs exactly the jobs the script reads"
    for needed in mp.JOBS:
        var = "RESULT_" + needed.upper().replace("-", "_")
        assert env[var] == "${{ needs.%s.result }}" % needed
        assert f'--result "{needed}=${var}"' in cmd
    assert '--full-ci "$FULL_CI"' in cmd
    assert env["MUTATION_MODULES"] == "${{ needs.mutation-scope.outputs.modules }}"
    assert '--mutation-modules "$MUTATION_MODULES"' in cmd
    assert env["SCOPE"] == "${{ needs.mutation-scope.outputs.decisions }}" and '--scope "$SCOPE"' in cmd
    assert "--files" not in cmd, "CI reads the change from git"
    assert "${{" not in step["run"], "expressions reach the shell through env, not inline"


def test_the_jobs_the_policy_needs_still_exist_with_their_gating():
    ci = _load_workflow(_CI)
    assert "full-ci" in ci["jobs"]["test"]["if"]
    assert "full-ci" in ci["jobs"]["python-pr-gate"]["if"]
    assert "full-ci" in ci["jobs"]["python-pr-gate-windows"]["if"]
    gated = "!cancelled() && needs.changes.outputs.run != 'false' && "
    for name in ("lint", "gui-tests"):
        assert _norm(ci["jobs"][name]["if"]).startswith(
            gated + "github.event_name != 'push' && (github.event_name != 'pull_request' || (needs.mutation-scope.")
    assert _norm(ci["jobs"]["test"]["if"]) == _norm(ci["jobs"]["test-shard"]["if"])
    assert _norm(ci["jobs"]["test-shard"]["if"]).startswith(gated)
    # merge-policy requires mutation-scope on both arms: it runs on every pull_request.
    assert "github.event_name == 'pull_request'" in _norm(ci["jobs"]["mutation-scope"]["if"])
    assert ci["jobs"]["mutation-scope"]["needs"] == "changes"
    assert _norm(ci["jobs"]["mutation-scope"]["if"]).startswith(gated)
    assert "labeled" in ci["on"]["pull_request"]["types"]
    assert ci["jobs"]["mutation-scope"]["outputs"]["modules"] == "${{ steps.scope.outputs.modules }}"
    assert ci["jobs"]["mutation-run"]["needs"] == ["mutation-scope"]


def test_codeql_runs_on_a_pull_request_only_with_its_label_and_nightly_on_master():
    wf = _load_workflow(REPO_ROOT / ".github" / "workflows" / "codeql.yml")
    on = wf["on"]
    assert "push" not in on
    assert on["pull_request"]["types"] == ["opened", "synchronize", "reopened", "labeled"]
    assert "workflow_dispatch" in on
    assert [entry["cron"] for entry in on["schedule"]] == ["13 0 * * 1-6", "13 0 * * 0"]
    cond = _norm(wf["jobs"]["analyze"]["if"])
    assert "github.event_name != 'pull_request'" in cond
    assert "contains(github.event.pull_request.labels.*.name, 'codeql')" in cond
    assert "contains(github.event.pull_request.labels.*.name, 'full-ci')" in cond
    assert wf["concurrency"]["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"
