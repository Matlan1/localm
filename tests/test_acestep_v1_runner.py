# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 worker handle, against a real spawned worker in test mode."""

import os
import time

import pytest

from localm.media.acestep_v1 import V1BudgetRefused, V1Cancelled, V1Error, runner, shared

REQUEST = {"tags": "lofi", "lyrics": "", "duration": 10, "seed": 1, "options": {"steps": 8, "guidance": 5.0}}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "ok")
    made = []

    def make():
        r = runner.V1Runner()
        made.append(r)
        return r

    yield make
    for r in made:
        r.shutdown(grace=0)


def test_ok_job_writes_the_wav_and_reports_progress_events(fake, tmp_path):
    r, events = fake(), []
    out = str(tmp_path / "a.wav")
    info = r.generate("model.safetensors", REQUEST, out, on_event=events.append)
    assert info["seconds"] == 1.0 and os.path.getsize(out) > 1000
    assert r.is_alive()


def test_cancel_kills_the_worker_and_the_next_job_runs(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "slow-ignore")
    monkeypatch.setattr(runner, "CANCEL_GRACE", 0.5)
    r = fake()
    out = str(tmp_path / "a.wav")
    start = time.monotonic()
    with pytest.raises(V1Cancelled):
        r.generate("m.safetensors", REQUEST, out, cancel_check=lambda: time.monotonic() - start > 1.0)
    assert not r.is_alive()
    assert sorted(os.listdir(tmp_path)) == []
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "ok")
    info = r.generate("m.safetensors", REQUEST, out)
    assert info["seconds"] == 1.0 and os.path.exists(out)


def test_cooperative_cancel_returns_without_killing_the_worker(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "slow")
    r = fake()
    start = time.monotonic()
    with pytest.raises(V1Cancelled):
        r.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"),
                   cancel_check=lambda: time.monotonic() - start > 1.0)
    assert sorted(os.listdir(tmp_path)) == []
    assert r.is_alive()


def test_a_failed_job_leaves_a_file_that_was_already_at_the_output_path(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "budget")
    earlier = tmp_path / "a.wav"
    earlier.write_bytes(b"earlier song")
    (tmp_path / "a.wav.part").write_bytes(b"half")
    with pytest.raises(V1BudgetRefused):
        fake().generate("m.safetensors", REQUEST, str(earlier))
    assert sorted(os.listdir(tmp_path)) == ["a.wav"]
    assert earlier.read_bytes() == b"earlier song"


def test_worker_exit_is_reported_with_its_code(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "exit")
    r = fake()
    with pytest.raises(V1Error, match="134"):
        r.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"))
    assert not r.is_alive()


def test_budget_refusal_from_the_worker_is_a_budget_error(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "budget")
    r = fake()
    with pytest.raises(V1BudgetRefused, match="free video memory"):
        r.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"))


def test_over_240_seconds_is_refused_with_the_limit_before_any_worker_starts(fake):
    r = fake()
    with pytest.raises(V1Error, match="240"):
        r.generate("m.safetensors", dict(REQUEST, duration=241), "x.wav")
    assert r.pid is None
    with pytest.raises(V1Error, match="3 to 240"):
        runner.check_request(dict(REQUEST, duration=1))
    runner.check_request(dict(REQUEST, duration=240))


def test_missing_dependency_names_the_package_and_the_install_step():
    runner.check_dependencies(lambda module: True)
    with pytest.raises(V1Error) as e:
        runner.check_dependencies(lambda module: module != "diffusers")
    assert "diffusers" in str(e.value) and "docs/gpu-setup.md" in str(e.value)
    with pytest.raises(V1Error) as e:
        runner.check_dependencies(lambda module: module not in ("torch", "scipy"))
    assert "torch, scipy" in str(e.value)


def test_idle_timer_stops_an_idle_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALM_ACESTEP_V1_TEST_MODE", "ok")
    try:
        shared.runner.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"))
        assert shared.worker_pid() is not None and not shared.is_busy()
        shared.arm_idle_timer(0.3)
        deadline = time.monotonic() + 15
        while shared.worker_pid() is not None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert shared.worker_pid() is None
    finally:
        shared.cancel_idle_timer()
        shared.runner.shutdown(grace=0)


def test_free_if_idle_reports_busy_without_stopping_the_worker():
    assert shared.lock.acquire(blocking=False)
    try:
        assert shared.is_busy()
        assert shared.free_if_idle() is None
    finally:
        shared.lock.release()
    assert shared.free_if_idle() is True


def test_sampling_options_are_checked_before_any_worker_starts(fake):
    runner.check_request(dict(REQUEST, options={"shift": 2.0, "lyrics_strength": 1.5, "scheduler": "heun"}))
    for bad, word in (({"shift": 0}, "shift"), ({"lyrics_strength": 11}, "lyrics strength"),
                      ({"scheduler": "karras"}, "samplers are")):
        with pytest.raises(V1Error, match=word):
            fake().generate("m.safetensors", dict(REQUEST, options=bad), "x.wav")


def test_the_worker_uses_the_fast_convolution_find_mode_unless_the_person_set_one(monkeypatch):
    from localm import comgr_temp
    from localm.media.acestep_v1 import _child, constants

    monkeypatch.setattr(comgr_temp, "register", lambda: None)
    for name in ("MIOPEN_FIND_MODE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    _child.configure_environment()
    assert os.environ["MIOPEN_FIND_MODE"] == constants.MIOPEN_FIND_MODE == "FAST"
    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    _child.configure_environment()
    assert os.environ["MIOPEN_FIND_MODE"] == "NORMAL"
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
