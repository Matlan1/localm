# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load that failed or was refused is kept for the GUI, whichever path started it."""

from __future__ import annotations

import builtins
import contextlib
import json
import threading
from pathlib import Path

import pytest

from localm.inference import load_notices
from localm.inference.backends import hf as hf_backend
from localm.inference.backends.base import CustomCodeRefusedError, ModelLoadCancelled, ModelRefusedError
from localm.inference.engine import Engine
from tests.test_gguf_architecture_roles import _gguf


@pytest.fixture(autouse=True)
def _clean():
    load_notices.reset()
    yield
    load_notices.reset()


class _FakeBackend:
    def __init__(self, error=None):
        self.error = error
        self.loaded = False
        self.model_path = "m.gguf"

    def load(self):
        if self.error is not None:
            raise self.error
        self.loaded = True

    def set_load_cancel(self, event):
        pass

    def unload(self):
        self.loaded = False


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(Engine, "_load_guard", lambda self, **kw: contextlib.nullcontext())
    monkeypatch.setattr(Engine, "_load_locked", lambda self: self._backend.load())
    eng = Engine(str(_gguf(tmp_path / "m.gguf", "llama")), display_name="m")
    eng._backend = _FakeBackend()
    return eng


def _models(fingerprint_of=lambda m: "same"):
    return [n.model for n in load_notices.snapshot(fingerprint_of)]


def test_a_failed_load_is_recorded_and_a_successful_one_clears_it(engine):
    engine._backend.error = RuntimeError("no memory for it")
    with pytest.raises(RuntimeError):
        engine.load()
    [notice] = load_notices.snapshot(lambda m: load_notices._NOTICES[m].fingerprint)
    assert (notice.model, notice.code, notice.reason) == ("m", "load_failed", "no memory for it")
    engine._backend.error = None
    engine.load()
    assert load_notices._NOTICES == {}


def test_a_load_that_rewrites_the_model_file_and_is_refused_keeps_its_notice(engine, monkeypatch):
    from localm.inference import routing_latch
    state = {"model": ["m.gguf", 10, 1], "mode": "on"}
    monkeypatch.setattr(routing_latch, "load_fingerprint_parts",
                        lambda name: {"config": {"mode": state["mode"]}, "model": list(state["model"])})

    def repair_then_refuse():
        state["model"] = ["m.gguf", 12, 2]
        raise ModelRefusedError("still needs reconversion")

    engine._backend.load = repair_then_refuse
    with pytest.raises(ModelRefusedError):
        engine.load()
    assert _models(lambda m: routing_latch.load_fingerprint(m)) == ["m"]


def test_a_load_that_fails_while_the_load_settings_change_is_recorded_under_the_old_ones(engine, monkeypatch):
    from localm.inference import routing_latch
    state = {"model": ["m.gguf", 10, 1], "mode": "on"}
    monkeypatch.setattr(routing_latch, "load_fingerprint_parts",
                        lambda name: {"config": {"mode": state["mode"]}, "model": list(state["model"])})

    def fail_after_setting_change():
        state["mode"] = "off"
        raise RuntimeError("no memory for it")

    engine._backend.load = fail_after_setting_change
    with pytest.raises(RuntimeError):
        engine.load()
    assert _models(lambda m: routing_latch.load_fingerprint(m)) == []


def test_a_cancelled_load_records_nothing(engine):
    engine._backend.error = ModelLoadCancelled("superseded")
    with pytest.raises(ModelLoadCancelled):
        engine.load()
    assert load_notices._NOTICES == {}


def test_a_capability_routed_load_records_nothing(engine):
    engine._backend.error = RuntimeError("no memory for it")
    with load_notices.routed_scope(True), pytest.raises(RuntimeError):
        engine.load()
    assert load_notices._NOTICES == {}


def test_a_routed_scope_covers_only_the_thread_that_entered_it(engine):
    inside, release, outcome = threading.Event(), threading.Event(), []

    def routed_load():
        with load_notices.routed_scope(True):
            inside.set()
            release.wait(5)
            outcome.append(load_notices.routed_now())

    t = threading.Thread(target=routed_load)
    t.start()
    try:
        assert inside.wait(5)
        assert load_notices.routed_now() is False
        engine._backend.error = RuntimeError("no memory for it")
        with pytest.raises(RuntimeError):
            engine.load()
        assert "m" in load_notices._NOTICES
    finally:
        release.set()
        t.join(5)
    assert outcome == [True]
    assert load_notices.routed_now() is False


def test_a_notice_that_depends_on_the_moment_is_forgotten_when_any_model_loads(engine):
    load_notices.record_now("tight", RuntimeError("only 1 GiB of VRAM free"))
    load_notices.record_now("custom", ModelRefusedError("needs custom code"))
    assert load_notices._NOTICES["tight"].momentary is True
    assert load_notices._NOTICES["custom"].momentary is False
    engine.load()
    assert sorted(load_notices._NOTICES) == ["custom"]


def _bare_engine(backend):
    engine = object.__new__(Engine)
    engine.model_path = "/fake/model.gguf"
    engine.display_name = "m"
    engine._backend = backend
    engine._load_guard = lambda **kw: contextlib.nullcontext()
    engine._attach_registered_adapters = lambda *a, **k: None
    return engine


class _ReloadingBackend(_FakeBackend):
    can_embed = True

    def embed(self, texts):
        return [[0.0] for _ in texts]

    def chat_stream(self, *a, **k):
        yield "ok"


def test_an_embed_that_has_to_reload_the_model_keeps_and_clears_its_notice():
    backend = _ReloadingBackend(RuntimeError("no memory for it"))
    engine = _bare_engine(backend)
    with pytest.raises(RuntimeError):
        engine.embed(["x"])
    assert load_notices._NOTICES["m"].reason == "no memory for it"
    backend.error = None
    assert engine.embed(["x"]) == [[0.0]]
    assert load_notices._NOTICES == {}


def test_a_chat_that_has_to_reload_the_model_keeps_and_clears_its_notice(monkeypatch):
    monkeypatch.setattr("localm.inference.engine.load_config", lambda: {
        "max_tokens": 512, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1})
    backend = _ReloadingBackend(RuntimeError("no memory for it"))
    engine = _bare_engine(backend)
    with pytest.raises(RuntimeError):
        list(engine.chat_stream([{"role": "user", "content": "hi"}]))
    assert load_notices._NOTICES["m"].reason == "no memory for it"
    backend.error = None
    assert list(engine.chat_stream([{"role": "user", "content": "hi"}])) == ["ok"]
    assert load_notices._NOTICES == {}


class _MappedRetryBackend(_FakeBackend):
    """A backend whose ``load`` runs the real read-then-memory-mapped retry of
    ``GgufBackend._spawn_and_load`` over runners the test supplies."""

    def __init__(self, first, second):
        super().__init__()
        from unittest.mock import MagicMock
        from localm.inference.backends.gguf import GgufBackend
        self.real = GgufBackend("m.gguf", use_mmap="auto")
        self.real._runner = MagicMock()
        self.real._runner.spawn_and_load.side_effect = first
        self.second = second

    def load(self):
        from unittest.mock import patch
        from localm.inference.backends.llamacpp._sizing import MmapDecision
        gib = 1024 ** 3
        decision = MmapDecision(False, "fits_commit", 18 * gib, 32 * gib, 12 * gib, None,
                                40 * gib, 17 * gib)
        with patch("localm.inference.backends.llamacpp._runner.ModelRunner",
                   return_value=self.second), \
                patch("localm.inference.backends.gguf.console"):
            self.real._spawn_and_load({"use_mmap": False}, decision, 60.0)
        self.loaded = True


def _runner(result):
    from unittest.mock import MagicMock
    runner = MagicMock()
    if isinstance(result, BaseException):
        runner.spawn_and_load.side_effect = result
    else:
        runner.spawn_and_load.return_value = result
    return runner


def test_a_load_rescued_by_the_memory_mapped_retry_leaves_no_notice(engine):
    seen = []

    def second_load(params, **kwargs):
        seen.append(dict(load_notices._NOTICES))
        return {"n_layers": 8}

    from unittest.mock import MagicMock
    second = MagicMock()
    second.spawn_and_load.side_effect = second_load
    engine._backend = _MappedRetryBackend(RuntimeError("unable to allocate CPU buffer"), second)
    engine.load()
    assert seen == [{}]
    assert load_notices._NOTICES == {}


def test_a_load_that_fails_both_times_leaves_one_notice_with_the_mapped_failure(engine):
    engine._backend = _MappedRetryBackend(
        RuntimeError("unable to allocate CPU buffer"),
        _runner(RuntimeError("the mapped load ran out of address space")))
    with pytest.raises(RuntimeError, match="address space"):
        engine.load()
    assert list(load_notices._NOTICES) == ["m"]
    assert load_notices._NOTICES["m"].reason == "the mapped load ran out of address space"


def test_a_model_refusal_has_its_own_code(engine):
    engine._backend.error = ModelRefusedError("not a chat model")
    with pytest.raises(ModelRefusedError):
        engine.load()
    assert load_notices._NOTICES["m"].code == "refused"


def test_a_preflight_refusal_is_recorded_with_the_setting_that_allows_it(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_backend, "_trust_remote_code_enabled", lambda: False)
    folder = tmp_path / "ouro"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "no_such_type", "auto_map": {"AutoModelForCausalLM": "m.X"}}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"")
    eng = Engine(str(folder), display_name="ouro")
    with pytest.raises(CustomCodeRefusedError):
        eng.preflight()
    notice = load_notices._NOTICES["ouro"]
    assert notice.code == "custom_code"
    assert notice.fix == {"kind": "setting", "key": "hf_trust_remote_code"}
    assert "requires custom code" in notice.reason


def test_a_notice_without_a_fix_stops_applying_when_the_load_settings_change(engine):
    engine._backend.error = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        engine.load()
    recorded = load_notices._NOTICES["m"].fingerprint
    assert _models(lambda m: recorded) == ["m"]
    assert _models(lambda m: recorded + "-changed") == []
    assert load_notices._NOTICES == {}


def test_a_notice_with_a_fix_is_kept_as_stale_when_the_load_settings_change():
    exc = CustomCodeRefusedError("needs custom code")
    load_notices.record("ouro", exc, fingerprint="before")
    [fresh] = load_notices.snapshot(lambda m: "before")
    [stale] = load_notices.snapshot(lambda m: "after")
    assert (fresh.stale, stale.stale, stale.model) == (False, True, "ouro")
    assert stale.as_dict()["stale"] is True
    assert "ouro" in load_notices._NOTICES
    load_notices.clear("ouro")
    assert load_notices.snapshot(lambda m: "after") == []


def test_a_failed_launcher_preload_is_recorded(engine):
    from localm.plugins.gui.cli import _start_preload

    class _Console:
        def print(self, *a, **k):
            pass

    engine._backend.error = RuntimeError("the preload failed")
    _start_preload(_Console(), engine)
    for t in threading.enumerate():
        if t.name == "preload":
            t.join(10)
    assert load_notices._NOTICES["m"].reason == "the preload failed"


def test_the_notice_key_is_the_registry_name_the_sidebar_lists(tmp_path, monkeypatch):
    from localm.inference import http_server as hs
    path = _gguf(tmp_path / "m.gguf", "llama")
    monkeypatch.setattr("localm.config.load_registry", lambda: {"my-alias": {"path": str(path)}})
    monkeypatch.setattr("localm.model_manager.get_model_info", lambda n: (str(path), "m.gguf-hint"))
    monkeypatch.setattr("localm.model_manager.get_model_mmproj", lambda n: None)
    assert hs._default_engine_factory("my-alias").display_name == "my-alias"


def test_recording_writes_nothing_to_disk(monkeypatch):
    real_open = builtins.open

    def guarded(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            pytest.fail(f"a notice wrote to {file}")
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(Path, "write_text", lambda *a, **k: pytest.fail("write_text"))
    monkeypatch.setattr(Path, "write_bytes", lambda *a, **k: pytest.fail("write_bytes"))
    load_notices.record("m", RuntimeError("boom"), fingerprint="f")
    load_notices.snapshot(lambda m: "f")
    load_notices.clear("m")


def test_a_loaded_engine_that_would_now_be_refused_records_no_notice(engine):
    engine._backend.loaded = True
    engine._backend.preflight = lambda: (_ for _ in ()).throw(RuntimeError("requires custom code"))
    with pytest.raises(RuntimeError):
        engine.preflight()
    assert load_notices._NOTICES == {}


def test_a_startup_model_whose_engine_cannot_be_built_leaves_a_notice():
    from localm.plugins.gui.cli import _build_startup_engine

    class _Console:
        def print(self, *a, **k):
            pass

    def boom(model, info, mmproj):
        raise ModelRefusedError("this backend cannot load the folder")

    engine, model_less = _build_startup_engine(_Console(), boom, "Ouro-2.6B", None, mmproj=None, api_mode=False)
    assert engine is None and model_less is True
    assert "cannot load the folder" in load_notices._NOTICES["Ouro-2.6B"].reason

def test_recording_and_clearing_a_notice_wake_the_live_feed(monkeypatch):
    from localm import livefeed
    woken = []
    monkeypatch.setattr(livefeed, "kick", lambda why="": woken.append(why))
    load_notices.record("m", RuntimeError("no memory"), fingerprint="f")
    assert woken == ["load notice"]
    assert load_notices.clear("m") is True
    assert woken == ["load notice", "load notice cleared"]
    assert load_notices.clear("m") is False
    assert len(woken) == 2
