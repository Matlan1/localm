# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI llama.cpp runtime-update routes (localm/plugins/gui/routes/runtime.py):

  GET  /api/runtime/check   - read-only, reflects setup_llama.check_runtime_update()
  POST /api/runtime/update  - dispatches a JOB to the EXISTING `setup-llama` CLI
                              entry point, never blocking the request and never
                              re-implementing provisioning here.

The heavy CLI is stubbed, so these assert only the DISPATCH contract (job id
returned, correct argv, correct 400s and 409s). A real run is never made:
setup-llama provisions into the venv's localm_llama_runtime wheel, so an actual
dispatch here would replace this machine's runtime.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import setup_llama as sl
from localm import jobmanager as gui_jobs
from localm.plugins.gui.web import attach_gui


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


@pytest.fixture
def runtime_dir(tmp_path, monkeypatch):
    """Redirect setup_llama's notion of "the runtime lib dir" to a throwaway
    tmp dir, so the routes' own installed_backend()/check_runtime_update()
    calls never touch this box's real provisioned runtime."""
    d = tmp_path / "rt"
    d.mkdir()
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: d)
    return d


@pytest.fixture
def app(home, runtime_dir):
    a = FastAPI()
    attach_gui(a, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: {"status": "loaded", "model": name},
               active_model=lambda: "model-a")
    return a


class _FakeJob:
    def __init__(self, jid: str) -> None:
        self.id = jid


@pytest.fixture
def no_subprocess(monkeypatch):
    """Stub JobManager.start_cli so the update route dispatches a job without
    spawning a real setup-llama subprocess. Records calls for assertion."""
    calls = []

    def _fake_start_cli(self, kind, cli_args, **kw):
        calls.append({"kind": kind, "args": list(cli_args), "kw": kw})
        return _FakeJob("job123")

    monkeypatch.setattr(gui_jobs.JobManager, "start_cli", _fake_start_cli)
    return calls


# --------------------------------------------------------------------------- #
#  GET /api/runtime/check                                                     #
# --------------------------------------------------------------------------- #

def test_check_reports_not_installed(app):
    with TestClient(app) as client:
        r = client.get("/api/runtime/check")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["installed"] is False
    assert body["newer"] is False
    assert body["previous"] is None


def test_check_reports_a_newer_build_available(app, runtime_dir, monkeypatch):
    """The card offers the build setup-llama would install - which is the
    CONFIRMED pin, not upstream's newest. If the two disagreed the GUI would
    advertise an update that pressing the button does not deliver, and would go
    on advertising it after every re-provision.

    The _latest_tag stand-in FAILS if reached: this route runs on every card
    render, so a release lookup creeping back here is a network call per poll as
    well as the wrong answer."""
    monkeypatch.setattr(
        sl, "_latest_tag",
        lambda: pytest.fail("the runtime card must not query upstream by default"))
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")

    with TestClient(app) as client:
        r = client.get("/api/runtime/check")

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["installed"] is True
    assert body["backend"] == "vulkan"
    assert body["current"] == "b10300"
    assert body["target"] == sl.machine_release_tag()
    assert body["newer"] is True


def test_check_reports_up_to_date(app, runtime_dir, monkeypatch):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build=sl.machine_release_tag())

    with TestClient(app) as client:
        r = client.get("/api/runtime/check")

    assert r.json()["newer"] is False


def test_check_reports_a_previous_build_when_one_is_on_record(app, runtime_dir):
    """`previous` is --rollback's own target (setup_llama.previous_tag), folded
    into the same read-only check so the runtime card can decide whether a
    rollback affordance has anything to offer without a second round trip."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")
    sl._record_runtime_history("vulkan", "b10300")
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10361")
    sl._record_runtime_history("vulkan", "b10361")

    with TestClient(app) as client:
        r = client.get("/api/runtime/check")

    assert r.json()["previous"] == "b10300"


def test_check_reports_no_previous_with_only_one_build_on_record(app, runtime_dir):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")
    sl._record_runtime_history("vulkan", "b10300")

    with TestClient(app) as client:
        r = client.get("/api/runtime/check")

    assert r.json()["previous"] is None


# --------------------------------------------------------------------------- #
#  POST /api/runtime/update                                                   #
# --------------------------------------------------------------------------- #

def test_update_dispatches_job_with_force_and_yes(app, runtime_dir, no_subprocess):
    """Without --force, setup-llama's own already-provisioned guard makes this a
    no-op; --yes keeps the unattended job from hanging on a prompt."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update")

    assert r.status_code == 200, r.text
    assert r.json().get("job_id") == "job123"
    assert len(no_subprocess) == 1, no_subprocess
    args = no_subprocess[0]["args"]
    assert args[:3] == ["setup-llama", "--backend", "vulkan"], args
    assert "--force" in args
    assert "--yes" in args


def test_update_with_nothing_installed_provisions_with_auto_detect(app, no_subprocess):
    """With no backend named and none installed, this must dispatch the same
    auto-detect a bare `localm setup-llama` performs. A 409 ("nothing to update -
    run setup first") makes INITIAL PROVISIONING unreachable for a GUI-only user,
    and leaves a box whose runtime failed to provision with no route back."""
    with TestClient(app) as client:
        r = client.post("/api/runtime/update")

    assert r.status_code == 200, r.text
    assert len(no_subprocess) == 1, no_subprocess
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "auto", "--force", "--yes", "--ask", "--keep-choice"]


def test_update_switches_backend_when_one_is_named(app, runtime_dir, no_subprocess):
    """--backend, the switch a GUI user could not reach. The NAMED backend
    wins over the installed one; that is the whole point of the option."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "cuda"})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "cuda", "--force", "--yes", "--ask", "--only"]


def test_auto_with_a_runtime_installed_tries_no_other_backend(app, runtime_dir, no_subprocess):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")
    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "auto"})
    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "auto", "--force", "--yes", "--ask", "--only"]


def test_update_refuses_a_user_supplied_build_with_no_backend_named(
        app, runtime_dir, no_subprocess):
    """A runtime from `setup-llama --from` / `--url` records the marker
    backend "custom", which --backend does not accept. With no backend named
    the route must refuse with a 400 that says why and names the way out,
    instead of starting a job that dies on a click usage error."""
    sl._record_provisioned_backend(runtime_dir, "custom")
    assert "custom" not in sl.BACKENDS

    with TestClient(app) as client:
        r = client.post("/api/runtime/update")

    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert "build you supplied yourself" in detail
    assert "--from" in detail
    assert no_subprocess == []


def test_update_replaces_a_user_supplied_build_when_a_backend_is_named(
        app, runtime_dir, no_subprocess):
    """Naming a backend is the explicit way to replace a custom build with a
    downloaded one, so it is dispatched as asked."""
    sl._record_provisioned_backend(runtime_dir, "custom")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "vulkan"})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--force", "--yes", "--ask", "--only"]


@pytest.mark.parametrize("body", [{"rollback": True},
                                  {"rollback": True, "backend": "auto"},
                                  {"tag": "b10355"}])
def test_rollback_or_tag_refuses_a_user_supplied_build(
        app, runtime_dir, no_subprocess, body):
    """Rollback and a tag with no real backend named resolve to the installed
    "custom" marker too, and get the same refusal."""
    sl._record_provisioned_backend(runtime_dir, "custom")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json=body)

    assert r.status_code == 400, r.text
    assert "build you supplied yourself" in r.json()["detail"]
    assert no_subprocess == []


def test_update_forwards_a_tag(app, runtime_dir, no_subprocess):
    """--tag installs AND PINS one exact build. Forwarded verbatim so the pin
    is written by the same code path a terminal run uses."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"tag": "b10355"})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--tag", "b10355",
        "--force", "--yes", "--ask", "--only", "--keep-choice"]


def test_update_accepts_backend_and_tag_together(app, no_subprocess):
    with TestClient(app) as client:
        r = client.post("/api/runtime/update",
                        json={"backend": "CPU", "tag": " latest "})

    assert r.status_code == 200, r.text
    # Cased/padded input is normalised the way the CLI normalises it.
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "cpu", "--tag", "latest",
        "--force", "--yes", "--ask"]


def test_update_treats_blank_fields_as_absent(app, runtime_dir, no_subprocess):
    """An untouched select and an empty text box are the GUI's normal state,
    so they must mean "no request", not a request for the empty string."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "", "tag": "  "})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--force", "--yes", "--ask", "--only", "--keep-choice"]


def test_update_refuses_an_unknown_backend_before_dispatching(app, no_subprocess):
    """400, not a job that starts and fails: the caller gets the reason now,
    and the value set is setup_llama.BACKENDS - the same tuple the CLI's own
    click.Choice is built from, so the two surfaces cannot disagree."""
    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "rocm"})

    assert r.status_code == 400, r.text
    assert "vulkan" in r.json()["detail"]
    assert no_subprocess == []


def test_update_refuses_a_tag_the_cli_would_refuse(app, no_subprocess):
    """The route validates with setup_llama.is_safe_tag, the SAME predicate
    _validated_tag uses, so a tag is judged once. A leading '-' matters beyond
    tidiness: it is the shape that would otherwise reach click as an option."""
    with TestClient(app) as client:
        for bad in ("--force", "b1/../x", "a b"):
            r = client.post("/api/runtime/update", json={"tag": bad})
            assert r.status_code == 400, (bad, r.text)

    assert no_subprocess == []


def test_update_refuses_when_already_running_whatever_was_asked_for(
        app, runtime_dir, no_subprocess, monkeypatch):
    """ONE job kind covers install, switch and update, so a switch cannot be
    started on top of an update already rewriting the same directory."""
    monkeypatch.setattr(gui_jobs.JobManager, "has_running", lambda self, kind: True)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "cuda"})

    assert r.status_code == 409, r.text
    assert no_subprocess == []


def test_update_refuses_when_already_running(app, runtime_dir, monkeypatch):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")
    monkeypatch.setattr(gui_jobs.JobManager, "has_running", lambda self, kind: True)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update")

    assert r.status_code == 409, r.text


# --------------------------------------------------------------------------- #
#  POST /api/runtime/update  --  rollback (the GUI form of --rollback)        #
# --------------------------------------------------------------------------- #

def _seed_two_builds(runtime_dir, backend="vulkan"):
    """Two successive provisions, so there is exactly one build to roll back
    to: the marker (installed_build()) lands on the newer one and history
    holds both, matching what a real setup-llama run leaves behind."""
    sl._record_provisioned_backend(runtime_dir, backend, build="b10300")
    sl._record_runtime_history(backend, "b10300")
    sl._record_provisioned_backend(runtime_dir, backend, build="b10361")
    sl._record_runtime_history(backend, "b10361")


def test_rollback_dispatches_with_the_rollback_flag_not_a_tag(app, runtime_dir, no_subprocess):
    _seed_two_builds(runtime_dir)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"rollback": True})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--rollback", "--force", "--yes", "--ask",
        "--only", "--keep-choice"]
    assert "--tag" not in no_subprocess[0]["args"]


def test_rollback_honors_an_explicit_backend(app, runtime_dir, no_subprocess):
    """The installed backend is cuda, but a build is on record for vulkan (e.g.
    from before a switch) - an explicit backend must look up ITS history, the
    same as `setup-llama --backend vulkan --rollback` would."""
    _seed_two_builds(runtime_dir, backend="vulkan")
    sl._record_provisioned_backend(runtime_dir, "cuda", build="b10361")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update",
                        json={"backend": "vulkan", "rollback": True})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--rollback", "--force", "--yes", "--ask", "--only"]


def test_rollback_refuses_tag_and_rollback_together(app, runtime_dir, no_subprocess):
    _seed_two_builds(runtime_dir)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update",
                        json={"tag": "b10355", "rollback": True})

    assert r.status_code == 400, r.text
    assert no_subprocess == []


def test_rollback_refuses_when_nothing_is_recorded_to_roll_back_to(app, runtime_dir, no_subprocess):
    """Only ONE build recorded (the one installed now) - previous_tag has
    nothing that is not the current build, so this must 400 before dispatch
    rather than start a job the CLI would refuse anyway."""
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b10300")
    sl._record_runtime_history("vulkan", "b10300")

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"rollback": True})

    assert r.status_code == 400, r.text
    assert "nothing to roll back to" in r.json()["detail"]
    assert no_subprocess == []


def test_rollback_treats_an_explicit_auto_backend_as_unnamed(app, runtime_dir, no_subprocess):
    """setup_llama._apply_version_request treats `--backend auto --rollback`
    as "no backend named" (falls back to installed_backend()), because 'auto'
    is the CLI's hardware-detect default, not a real provisioned backend that
    could ever have history. This route must resolve the SAME way, or a
    caller sending {"backend": "auto", "rollback": true} would get a
    confusing "nothing recorded for the auto backend" 400 instead of rolling
    back the real installed one."""
    _seed_two_builds(runtime_dir)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update",
                        json={"backend": "auto", "rollback": True})

    assert r.status_code == 200, r.text
    assert no_subprocess[0]["args"] == [
        "setup-llama", "--backend", "vulkan", "--rollback", "--force", "--yes", "--ask", "--only"]


def test_rollback_refuses_when_nothing_is_installed(app, no_subprocess):
    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"rollback": True})

    assert r.status_code == 400, r.text
    assert no_subprocess == []


def test_rollback_refuses_amd_rocm(app, runtime_dir, no_subprocess):
    """amd-rocm's build is fixed by the localm release, not chosen from
    upstream releases, so there is nothing for --rollback to move - same
    refusal setup_llama's own _apply_version_request gives on the CLI."""
    sl._record_provisioned_backend(runtime_dir, "amd-rocm", build=sl._ROCM_TAG)
    sl._record_runtime_history("amd-rocm", sl._ROCM_TAG)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"rollback": True})

    assert r.status_code == 400, r.text
    assert "amd-rocm" in r.json()["detail"]
    assert no_subprocess == []


def test_rollback_refuses_when_already_running(app, runtime_dir, monkeypatch):
    _seed_two_builds(runtime_dir)
    monkeypatch.setattr(gui_jobs.JobManager, "has_running", lambda self, kind: True)

    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"rollback": True})

    assert r.status_code == 409, r.text


# --------------------------------------------------------------------------- #
#  The recorded backend choice                                                #
# --------------------------------------------------------------------------- #

def test_check_reports_a_recorded_choice_that_is_not_installed(app, runtime_dir):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build=sl.machine_release_tag())
    sl._record_backend_choice(runtime_dir, "cuda", "the cuda build could not be used here")
    with TestClient(app) as client:
        body = client.get("/api/runtime/check").json()
    assert body["backend"] == "vulkan"
    assert body["requested"] == "cuda"
    assert body["requested_reason"] == "the cuda build could not be used here"


def test_check_reports_no_choice_when_the_choice_is_installed(app, runtime_dir):
    sl._record_provisioned_backend(runtime_dir, "cuda", build=sl.machine_release_tag())
    sl._record_backend_choice(runtime_dir, "cuda", "stale")
    with TestClient(app) as client:
        body = client.get("/api/runtime/check").json()
    assert body["requested"] is None
    assert body["requested_reason"] is None


def test_keep_drops_the_recorded_choice_and_touches_nothing_else(app, runtime_dir):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build="b1")
    (runtime_dir / sl._lib_name()).write_bytes(b"lib")
    sl._record_backend_choice(runtime_dir, "cuda", "why")
    with TestClient(app) as client:
        r = client.post("/api/runtime/keep")
    assert r.status_code == 200, r.text
    assert r.json() == {"backend": "vulkan", "dropped": "cuda"}
    assert not (runtime_dir / sl._CHOICE_MARKER).exists()
    assert sl._provisioned_backend(runtime_dir) == "vulkan"
    assert (runtime_dir / sl._lib_name()).read_bytes() == b"lib"


def test_keep_with_nothing_installed_is_a_409(app, runtime_dir):
    with TestClient(app) as client:
        r = client.post("/api/runtime/keep")
    assert r.status_code == 409


def test_keep_refuses_while_a_provision_holds_the_lock(app, runtime_dir):
    sl._record_provisioned_backend(runtime_dir, "vulkan")
    sl._record_backend_choice(runtime_dir, "cuda", "why")
    with sl._provisioning_lock(runtime_dir):
        with TestClient(app) as client:
            r = client.post("/api/runtime/keep")
    assert r.status_code == 409
    assert sl._read_backend_choice(runtime_dir) is not None


def test_keep_needs_config_write(app, runtime_dir):
    from localm import auth
    from localm import scopes as S
    sl._record_provisioned_backend(runtime_dir, "vulkan")
    sl._record_backend_choice(runtime_dir, "cuda", "why")
    read_key = auth.create_key("r", [S.CONFIG_READ])["key"]
    write_key = auth.create_key("w", [S.CONFIG_WRITE], allow_privileged=True)["key"]
    with TestClient(app) as client:
        denied = client.post("/api/runtime/keep",
                             headers={"Authorization": f"Bearer {read_key}"})
        assert denied.status_code == 403, denied.text
        assert sl._read_backend_choice(runtime_dir) is not None
        allowed = client.post("/api/runtime/keep",
                              headers={"Authorization": f"Bearer {write_key}"})
    assert allowed.status_code == 200, allowed.text
    assert sl._read_backend_choice(runtime_dir) is None


def test_update_naming_a_backend_does_not_keep_an_earlier_choice(app, runtime_dir, no_subprocess):
    sl._record_provisioned_backend(runtime_dir, "vulkan")
    with TestClient(app) as client:
        client.post("/api/runtime/update", json={"backend": "vulkan"})
    assert "--keep-choice" not in no_subprocess[0]["args"]


def test_keep_reports_a_failed_removal_instead_of_success(app, runtime_dir, monkeypatch):
    sl._record_provisioned_backend(runtime_dir, "vulkan")
    sl._record_backend_choice(runtime_dir, "cuda", "why")
    monkeypatch.setattr(sl, "_record_backend_choice", lambda target, requested, reason=None: False)
    with TestClient(app) as client:
        r = client.post("/api/runtime/keep")
    assert r.status_code == 500
    assert sl._read_backend_choice(runtime_dir) is not None


def test_check_reports_the_runtime_localm_loads(app, runtime_dir, monkeypatch):
    sl._record_provisioned_backend(runtime_dir, "vulkan", build=sl.machine_release_tag())
    monkeypatch.setattr(sl, "runtime_in_use",
                        lambda: {"dir": "x", "source": "binary_dir", "backend": "hip"})
    with TestClient(app) as client:
        body = client.get("/api/runtime/check").json()
    assert body["in_use"] == "hip" and body["in_use_source"] == "binary_dir"


_PLATFORMS = (("win32", "x64"), ("win32", "arm64"), ("linux", "x64"),
              ("linux", "arm64"), ("darwin", "arm64"), ("darwin", "x64"))


def _on(monkeypatch, plat, arch):
    monkeypatch.setattr(sl, "_platform_key", lambda: plat)
    monkeypatch.setattr(sl, "_machine_arch", lambda: arch)


@pytest.mark.parametrize("plat,arch,offered", [
    ("win32", "x64", {"auto", "vulkan", "cuda", "sycl", "hip", "cpu", "amd-rocm"}),
    ("linux", "x64", {"auto", "vulkan", "cuda", "sycl", "hip", "cpu"}),
    ("darwin", "arm64", {"auto", "cpu", "metal"}),
])
def test_check_lists_only_the_backends_this_platform_installs(
        app, monkeypatch, plat, arch, offered):
    _on(monkeypatch, plat, arch)
    with TestClient(app) as client:
        body = client.get("/api/runtime/check").json()
    assert body["backends"] == [b for b in sl.BACKENDS if b in offered]


@pytest.mark.parametrize("plat,arch", _PLATFORMS)
def test_update_accepts_exactly_the_backends_check_lists(app, monkeypatch, no_subprocess,
                                                        plat, arch):
    _on(monkeypatch, plat, arch)
    with TestClient(app) as client:
        listed = client.get("/api/runtime/check").json()["backends"]
        assert "auto" in listed
        for backend in sl.BACKENDS:
            r = client.post("/api/runtime/update", json={"backend": backend})
            if backend in listed:
                assert r.status_code == 200, (plat, arch, backend, r.text)
            else:
                assert r.status_code == 400, (plat, arch, backend, r.text)
                assert f"'{backend}'" in r.json()["detail"], r.text
    assert [c["args"][2] for c in no_subprocess] == listed


def test_update_refuses_amd_rocm_off_windows_before_dispatching(app, monkeypatch, no_subprocess):
    _on(monkeypatch, "linux", "x64")
    with TestClient(app) as client:
        r = client.post("/api/runtime/update", json={"backend": "amd-rocm"})
    assert r.status_code == 400, r.text
    assert "Windows-only" in r.json()["detail"]
    assert no_subprocess == []
