# SPDX-License-Identifier: AGPL-3.0-or-later
"""When something takes graphics memory while a model is loading and the load fails for it, LocaLM plans it
again with what is free then, once, and says so. The cards and the model process are made up."""

import contextlib
import sys
import threading
from types import SimpleNamespace

import pytest

from localm import discover, vram
from localm.inference import embedder, load_notices, reranker, speech
from localm.inference import engine as engines
from localm.inference.backends.base import ModelLoadCancelled, NotEnoughMemoryError
from localm.inference.backends.gguf import GgufBackend, load_again_text
from localm.inference.backends.llamacpp import _disturbed
from localm.inference.engine import Engine
from tests.test_gguf_architecture_roles import _gguf
from tests.test_reading_opens_no_card import MIB, computer  # noqa: F401

CONTEXT = "Failed to create llama context"


@pytest.fixture
def load(computer, tmp_path, monkeypatch):  # noqa: F811
    """``load(free, *what, ...)``: loads a model on cards with *free* MiB, where the made-up model process does each of
    *what* in turn: a text it fails with, or what to do first and such a text (None: it loads)."""
    monkeypatch.setattr(_disturbed, "STILL_S", 0)
    monkeypatch.setattr(engines, "_ENGINES", set())
    monkeypatch.setitem(sys.modules, "localm.media.comfy_client", SimpleNamespace(_spawned_procs={}))
    monkeypatch.setattr(vram, "_direct_jobs", 0)
    for module, held in ((embedder, "_EMBEDDER"), (reranker, "_RERANKER"), (speech, "_ENGINE")):
        monkeypatch.setattr(module, held, None)

    def run(free, *what, cfg=None, cancel=None, typed=None, **box):
        pc = computer(free, cfg=cfg, **box)
        if pc.kind == "vulkan":
            monkeypatch.setattr(discover, "nvidia_smi_memory_by_bus", pc.look)
            monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(lambda: (None, None)))
        monkeypatch.setattr(pc, "sent", [], raising=False)
        monkeypatch.setattr(pc, "said", [], raising=False)
        pc.hints = pc.plans = 0
        backend = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")), n_gpu_layers=99, n_ctx=512)
        turns = iter(what)

        def free_now():
            both = backend._split_free_total_bytes()[0]
            return (both if both is not None else backend._free_vram_bytes()) // MIB

        def layers():
            pc.plans += 1
            return typed if typed is not None else min(32, free_now() // 250)

        def ceiling(**_):
            backend.ctx_auto, backend.ctx_vram_window = True, 600 + free_now()
            return backend.ctx_vram_window

        def start(params, decision, timeout):
            pc.sent.append(params)
            turn = next(turns)
            first, text = turn if isinstance(turn, tuple) else (None, turn)
            if first:
                first(pc)
            if text:
                raise RuntimeError(text)
            return {"n_layers": 32, "kv_bytes_per_token": 0, "supports_images": False}, decision

        def hint():
            pc.hints += 1
            return ""
        monkeypatch.setattr(backend, "_effective_gpu_layers", layers)
        monkeypatch.setattr(backend, "_check_vram", lambda: None)
        monkeypatch.setattr(backend, "_effective_ctx_max", ceiling)
        monkeypatch.setattr(backend, "_spawn_and_load", start)
        monkeypatch.setattr(backend, "_load_failure_vram_hint", hint)
        monkeypatch.setattr(backend, "_report_vram_after_load", lambda *a: None)
        backend.on_load_again = lambda: pc.said.append("page")
        backend.set_load_cancel(cancel)
        pc.backend = backend
        try:
            backend.load()
        except Exception as exc:
            pc.failure = exc
        else:
            pc.failure = None
        return pc
    return run


def take(mib, card=0):
    """Another program takes *mib* of *card*."""
    def by(pc):
        pc.cards[card]["own"] -= mib * MIB
    return by


@pytest.mark.parametrize("text", [CONTEXT, "Failed to load model: m.gguf\nunable to allocate CUDA0 buffer", "CUDA error: out of memory"])
@pytest.mark.parametrize("box", [dict(), dict(kind="hip"), dict(platform="win32"), dict(kind="hip", platform="win32")])
def test_a_load_another_program_disturbs_is_planned_again_with_what_is_free_then(load, capsys, text, box):
    pc = load([8000], (take(3000), text), None, **box)

    assert pc.failure is None and pc.backend._loaded and pc.plans == 2
    assert [p["n_gpu_layers"] for p in pc.sent] == [32, 20], "8000 and 5000 MiB in steps of 250"
    assert pc.said == ["page"] and pc.hints == 0
    assert "Another program took graphics memory while m.gguf was loading" in " ".join(capsys.readouterr().out.split())


def test_the_first_load_of_a_process_knows_what_was_free_with_a_vulkan_engine_too(load):
    """That engine is asked for its own free memory, so nothing has read the cards before the load."""
    pc = load([8000], (take(3000), CONTEXT), None, kind="vulkan")
    assert pc.plans == 2 and not isinstance(pc.failure, AssertionError)


def test_the_second_load_stays_on_the_chosen_cards_with_their_shares(load):
    cfg = {"gpu_split_indices": [1, 2], "gpu_split_ratios": [3, 1]}
    pc = load([9000, 6000, 6000], (take(5000, card=1), CONTEXT), None, cfg=cfg)

    assert pc.failure is None and len(pc.sent) == 2
    assert pc.sent[0]["cards"] == pc.sent[1]["cards"] and pc.sent[0]["cards"]["CUDA_VISIBLE_DEVICES"] == "1,2"
    assert [d["units"] for d in pc.sent[0]["gpu_devices"]] == [d["units"] for d in pc.sent[1]["gpu_devices"]]
    assert pc.sent[0]["n_gpu_layers"] > pc.sent[1]["n_gpu_layers"]


@pytest.mark.parametrize("what", [
    pytest.param((None, CONTEXT), id="nobody took any"),
    pytest.param((take(200), CONTEXT), id="a little less, as a desktop does"),
    pytest.param((take(3000), "Failed to load model: m.gguf\nunable to allocate CPU buffer"), id="the memory of the computer"),
    pytest.param((take(3000), "Failed to load model: m.gguf\nkey not found"), id="another fault"),
])
def test_a_load_that_fails_for_something_else_is_not_made_again(load, what):
    pc = load([8000], what)
    assert len(pc.sent) == 1 and pc.failure is not None and pc.hints == 1 and pc.said == []


def test_a_card_the_model_does_not_use_does_not_count(load):
    pc = load([8000, 8000], (take(5000, card=0), CONTEXT), cfg={"gpu_split_indices": [1]})
    assert len(pc.sent) == pc.plans == 1 and isinstance(pc.failure, NotEnoughMemoryError)


def test_a_plan_that_stays_the_same_is_not_loaded_again(load):
    """How far the context may grow later follows the free memory, and puts nothing on the card now."""
    pc = load([8000], (take(3000), CONTEXT), typed=12)
    assert pc.sent[0]["n_ctx_max"] == pc.sent[0]["ctx_vram_window"] == 8600 and pc.backend.ctx_vram_window == 5600
    assert len(pc.sent) == 1 and pc.said == [] and pc.hints == 1
    assert isinstance(pc.failure, NotEnoughMemoryError) and CONTEXT in str(pc.failure)


def test_a_load_is_made_again_once_only_and_the_last_failure_is_told(load):
    pc = load([8000], (take(3000), CONTEXT), (take(3000), CONTEXT))
    assert len(pc.sent) == 2 and pc.said == ["page"] and pc.hints == 1
    assert isinstance(pc.failure, NotEnoughMemoryError)
    assert pc.backend._failed_load is None and pc.backend._last_params is None


def test_a_load_superseded_while_the_memory_settles_is_not_made_again(load):
    cancel = threading.Event()

    def both(pc):
        take(3000)(pc)
        cancel.set()
    pc = load([8000], (both, CONTEXT), cancel=cancel)
    assert isinstance(pc.failure, ModelLoadCancelled) and len(pc.sent) == pc.plans == 1 and pc.said == []


@pytest.mark.parametrize("when", ["while the memory settles", "while the second load is planned"])
def test_a_model_unloaded_meanwhile_is_not_loaded_again(load, monkeypatch, when):
    looks = []

    def unloading(pc):
        take(3000)(pc)
        real = _disturbed.own_beside if when.startswith("while the second") else _disturbed.time.monotonic

        def and_unload(*a):
            looks.append(1)
            if len(looks) == 2:
                pc.backend.unload()
            return real(*a)
        if when.startswith("while the second"):
            monkeypatch.setattr(_disturbed, "own_beside", and_unload)
        else:
            monkeypatch.setattr(_disturbed, "time", SimpleNamespace(monotonic=and_unload, sleep=lambda s: None))
    pc = load([8000], (unloading, CONTEXT), None)
    assert isinstance(pc.failure, ModelLoadCancelled) and len(pc.sent) == 1 and pc.said == [] and not pc.backend._loaded


def test_what_localm_loaded_itself_is_not_called_another_program(load, monkeypatch, caplog):
    def own(pc):
        take(3000)(pc)
        monkeypatch.setattr(embedder, "_EMBEDDER", SimpleNamespace(model_path="b.gguf"))
    pc = load([8000], (own, CONTEXT), None)
    assert pc.failure is None and [p["n_gpu_layers"] for p in pc.sent] == [32, 20]
    assert pc.said == [] and "since the load began: the embedding model" in caplog.text


class _Chat:
    def __init__(self, loaded):
        self.loaded, self._backend = loaded, object()


@pytest.mark.parametrize("beside, said", [
    pytest.param(lambda m: m.setattr(embedder, "_EMBEDDER", SimpleNamespace(model_path="b.gguf")), ["page"], id="a search model, which keeps its size"),
    pytest.param(lambda m: m.setattr(reranker, "_RERANKER", SimpleNamespace(model_path="r.GGUF")), ["page"], id="a rerank model, which does too"),
    pytest.param(lambda m: m.setattr(reranker, "_RERANKER", SimpleNamespace(model_path="folder")), [], id="a rerank model of PyTorch"),
    pytest.param(lambda m: engines._ENGINES.add(_Chat(False)), ["page"], id="a chat model that is not loaded"),
    pytest.param(lambda m: engines._ENGINES.add(_Chat(True)), [], id="a chat model of any engine"),
    pytest.param(lambda m: m.setattr(speech, "_ENGINE", object()), [], id="a speech model"),
    pytest.param(lambda m: m.setattr(vram, "_direct_jobs", 1), [], id="a picture job"),
    pytest.param(lambda m: m.setattr(vram, "loaded_native_media_runtimes", lambda **k: ["image generator"]), [], id="a picture engine"),
    pytest.param(lambda m: sys.modules["localm.media.comfy_client"]._spawned_procs.update(url=1), [], id="its ComfyUI")])
def test_nobody_is_blamed_beside_what_of_localm_can_have_grown(load, monkeypatch, beside, said):
    """All of it lay there before the load began and is still there."""
    beside(monkeypatch)
    pc = load([8000], (take(3000), CONTEXT), None)
    assert pc.failure is None and len(pc.sent) == 2 and pc.said == said


def test_the_model_that_loads_is_not_another_chat_model(engine):
    engine._backend._loaded = True
    engine._backend._runner = SimpleNamespace(is_alive=lambda: True, shutdown=lambda **k: None)
    assert engine.loaded and not engines.others_loaded(engine._backend) and engines.others_loaded(None)


# --- when the memory stands still ---------------------------------------------------------------------------


@pytest.mark.parametrize("seen, found", [
    ([1000, 1000], 1000), ([1000, 3000, 5000, 5010], 5010), ([5000, 5063], 5063), ([5000, 5065, 5065], 5065)])
def test_the_memory_is_taken_as_it_is_once_it_stands_still(monkeypatch, seen, found):
    monkeypatch.setattr(_disturbed, "STILL_S", 0)
    turns = iter(seen)
    assert _disturbed.at_rest(lambda: {0: next(turns) * MIB}) == {0: found * MIB}
    assert next(turns, None) is None


def test_memory_that_never_stands_still_is_taken_as_it_is_in_the_end(monkeypatch):
    clock = iter(range(100))
    monkeypatch.setattr(_disturbed, "STILL_S", 0)
    monkeypatch.setattr(_disturbed.time, "monotonic", lambda: next(clock))
    turns = iter(range(100, 0, -1))
    assert _disturbed.at_rest(lambda: {0: next(turns) * 1000 * MIB}) == {0: 91_000 * MIB}


def test_a_load_given_up_in_the_last_wait_is_not_judged(monkeypatch):
    given_up = threading.Event()
    monkeypatch.setattr(_disturbed, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda s: given_up.set()))
    with pytest.raises(ModelLoadCancelled):
        _disturbed.at_rest(lambda: {0: 1000 * MIB}, given_up.is_set)


def test_cards_that_do_not_answer_are_not_waited_for():
    assert _disturbed.at_rest(dict) == {} and _disturbed.taken({0: 5}, {}) == {}


# --- what the page is told -----------------------------------------------------------------------------------


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(engines, "_ENGINES", set())
    monkeypatch.setattr(Engine, "_load_guard", lambda self, **kw: contextlib.nullcontext())
    load_notices.reset()
    yield Engine(str(_gguf(tmp_path / "m.gguf", "llama")), display_name="Big")
    load_notices.reset()


@pytest.mark.parametrize("end, left", [
    (None, []), (RuntimeError("no memory for it"), ["load_failed"]), (ModelLoadCancelled("superseded"), [])])
def test_the_page_is_told_until_the_second_load_ends(engine, monkeypatch, end, left):
    seen = []

    def body():
        engine._backend.on_load_again()
        seen.extend((n.model, n.code, n.reason, n.momentary) for n in load_notices.snapshot(lambda m: engine._notice_fingerprint()))
        if end:
            raise end
        engine._backend._loaded = True
    monkeypatch.setattr(engine._backend, "load", body)
    if end:
        with pytest.raises(type(end)):
            engine.load()
    else:
        engine.load()
    assert seen == [("Big", "again", load_again_text("Big"), True)]
    assert [n.code for n in load_notices._NOTICES.values()] == left


def test_a_model_capability_routing_chose_is_not_announced(engine):
    engine._backend.on_load_again = engine._note_load_again
    with load_notices.routed_scope(True):
        engine._backend.on_load_again()
    assert load_notices._NOTICES == {}


@pytest.mark.parametrize("again", [0, 1, 2])
def test_a_cancelled_load_keeps_the_notice_of_an_earlier_failure(engine, again):
    load_notices.record("Big", RuntimeError("no memory for it"), fingerprint="")
    for _ in range(again):
        engine._note_load_again()
        assert [n.code for n in load_notices._NOTICES.values()] == ["again"]
    load_notices.loading_again_ended("Big")
    assert [n.code for n in load_notices._NOTICES.values()] == ["load_failed"] and load_notices._SET_ASIDE == {}


def test_an_earlier_failure_whose_cause_is_gone_does_not_come_back(engine):
    """The settings changed during the second load, so the page dropped the notice that stood in its place."""
    for text in ("old", "new"):
        if text == "old":
            load_notices.record("Big", RuntimeError(text), fingerprint="")
        engine._note_load_again()
        assert load_notices.snapshot(lambda m: "other settings") == []
        assert load_notices._SET_ASIDE.keys() == ({"Big"} if text == "old" else set())
    load_notices.loading_again_ended("Big")
    assert load_notices._NOTICES == {} and load_notices._SET_ASIDE == {}


@pytest.mark.parametrize("end", [
    lambda: load_notices.loaded("Big"), lambda: load_notices.clear("Big"), load_notices.reset,
    lambda: load_notices.record("Big", RuntimeError("again no memory"), fingerprint="")])
def test_an_earlier_failure_does_not_come_back_once_the_load_has_ended(engine, end):
    load_notices.record("Big", RuntimeError("no memory for it"), fingerprint="")
    engine._note_load_again()
    end()
    assert load_notices._SET_ASIDE == {}
    load_notices.loading_again_ended("Big")
    assert "no memory for it" not in [n.reason for n in load_notices._NOTICES.values()]
