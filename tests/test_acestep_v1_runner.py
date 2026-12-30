# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 worker handle, against a real spawned worker in test mode."""

import functools
import os
import time

import pytest

from localm.media.acestep_v1 import V1BudgetRefused, V1Cancelled, V1Error, runner, shared
from tests._acestep_v1_fake_job import fake_job

pytest.importorskip("numpy")


def job(mode):
    return functools.partial(fake_job, mode)


@pytest.fixture
def out_dir(tmp_path):
    """A folder that holds only what a job writes; the test's data dir is beside it."""
    made = tmp_path / "out"
    made.mkdir()
    return made

REQUEST = {"tags": "lofi", "lyrics": "", "duration": 10, "seed": 1, "options": {"steps": 8, "guidance": 5.0}}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(runner, "check_dependencies", lambda *a, **k: None)
    made = []

    def make(mode="ok"):
        r = runner.V1Runner(worker_job=job(mode))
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


def test_cancel_kills_the_worker_and_the_next_job_runs(fake, out_dir, monkeypatch):
    monkeypatch.setattr(runner, "CANCEL_GRACE", 0.5)
    r = fake("slow-ignore")
    out = str(out_dir / "a.wav")
    start = time.monotonic()
    with pytest.raises(V1Cancelled):
        r.generate("m.safetensors", REQUEST, out, cancel_check=lambda: time.monotonic() - start > 1.0)
    assert not r.is_alive()
    assert sorted(os.listdir(out_dir)) == []
    r.worker_job = job("ok")
    info = r.generate("m.safetensors", REQUEST, out)
    assert info["seconds"] == 1.0 and os.path.exists(out)


def test_cooperative_cancel_returns_without_killing_the_worker(fake, out_dir):
    r = fake("slow")
    start = time.monotonic()
    with pytest.raises(V1Cancelled):
        r.generate("m.safetensors", REQUEST, str(out_dir / "a.wav"),
                   cancel_check=lambda: time.monotonic() - start > 1.0)
    assert sorted(os.listdir(out_dir)) == []
    assert r.is_alive()


def test_a_failed_job_leaves_a_file_that_was_already_at_the_output_path(fake, out_dir):
    earlier = out_dir / "a.wav"
    earlier.write_bytes(b"earlier song")
    (out_dir / "a.wav.part").write_bytes(b"half")
    with pytest.raises(V1BudgetRefused):
        fake("budget").generate("m.safetensors", REQUEST, str(earlier))
    assert sorted(os.listdir(out_dir)) == ["a.wav"]
    assert earlier.read_bytes() == b"earlier song"


def test_worker_exit_is_reported_with_its_code(fake, tmp_path):
    r = fake("exit")
    with pytest.raises(V1Error, match="134"):
        r.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"))
    assert not r.is_alive()


def test_budget_refusal_from_the_worker_is_a_budget_error(fake, tmp_path):
    r = fake("budget")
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


def test_every_package_the_engine_imports_is_checked_before_a_job():
    import ast
    import sys
    from pathlib import Path

    from localm.media.acestep_v1 import runner as runner_mod
    root = Path(runner_mod.__file__).parent
    imported = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    third_party = {m for m in imported if m not in sys.stdlib_module_names and m != "localm"}
    checked = {m.split(".")[0] for m in runner_mod.REQUIRED_MODULES} | {"py3langid", "pypinyin"}
    assert third_party <= checked, sorted(third_party - checked)
    assert {"py3langid", "pypinyin"} <= third_party
    assert "google.protobuf" in runner_mod.REQUIRED_MODULES


def test_a_missing_protobuf_is_named_by_its_package_name_even_for_an_instrumental_song():
    with pytest.raises(V1Error) as e:
        runner.check_dependencies(lambda module: module != "google.protobuf")
    assert "protobuf" in str(e.value) and "google" not in str(e.value) and "docs/gpu-setup.md" in str(e.value)


def test_lyrics_with_words_need_py3langid_and_tags_or_no_lyrics_do_not():
    has = lambda module: module != "py3langid"  # noqa: E731
    runner.check_dependencies(has)
    runner.check_dependencies(has, lyrics="")
    runner.check_dependencies(has, lyrics="[verse]\n[chorus]")
    with pytest.raises(V1Error) as e:
        runner.check_dependencies(has, lyrics="[verse]\nneon lights over the bay")
    assert "py3langid" in str(e.value) and "docs/gpu-setup.md" in str(e.value)


def test_chinese_characters_need_pypinyin_unless_the_lyrics_are_japanese(monkeypatch):
    from localm.media.acestep_v1 import text
    has = lambda module: module != "pypinyin"  # noqa: E731
    for language, needs in (("zh", True), ("ja", False), ("en", True)):
        monkeypatch.setattr(text, "language_of", lambda lyrics, _l=language: _l)
        lyrics = "[verse]\n夜晚的灯光"
        if needs:
            with pytest.raises(V1Error, match="pypinyin"):
                runner.check_dependencies(has, lyrics=lyrics)
        else:
            runner.check_dependencies(has, lyrics=lyrics)
    monkeypatch.setattr(text, "language_of", lambda lyrics: "en")
    runner.check_dependencies(has, lyrics="neon lights")


def test_a_job_that_keeps_reporting_progress_is_not_stopped_by_the_no_progress_limit(fake, tmp_path):
    info = fake("chatty").generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"), timeout=1.0)
    assert info["seconds"] == 1.0


def test_a_silent_worker_is_stopped_with_the_last_progress_in_the_message(fake, tmp_path):
    r = fake("silent")
    with pytest.raises(V1Error, match="no progress for .* minutes .*before the first progress report"):
        r.generate("m.safetensors", REQUEST, str(tmp_path / "a.wav"), timeout=1.0)
    assert not r.is_alive()


def test_idle_timer_stops_an_idle_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "check_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(shared.runner, "worker_job", job("ok"))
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


def test_the_probe_asks_a_real_worker_whether_pytorch_sees_a_gpu():
    torch = pytest.importorskip("torch")
    r = runner.V1Runner()
    try:
        reason = r.probe()
        assert (reason is None) == torch.cuda.is_available()
    finally:
        r.shutdown()


def test_the_first_probe_answer_is_kept_and_a_failed_probe_is_not(monkeypatch):
    from localm.media.acestep_v1 import shared
    answers = [runner.V1Error("no worker"), "PyTorch cannot see a GPU"]
    asked = []

    def probe(choose_card=None):
        asked.append(1)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(shared, "_probed", {})
    monkeypatch.setattr(shared.runner, "probe", probe)
    assert shared.runtime_cpu_reason() is None
    assert shared.runtime_cpu_reason() == "PyTorch cannot see a GPU"
    assert shared.runtime_cpu_reason() == "PyTorch cannot see a GPU" and len(asked) == 2
    assert not shared.lock.locked()
