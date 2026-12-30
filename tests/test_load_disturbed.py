# SPDX-License-Identifier: AGPL-3.0-or-later
"""When something takes graphics memory while a model is loading and the load fails for it, LocaLM plans it
again with what is free then, once, and says so. The cards and the model process are made up."""

import contextlib
import threading
from types import SimpleNamespace

import pytest

from localm.inference import embedder, load_notices, reranker, speech
from localm.inference.backends.base import ModelLoadCancelled, NotEnoughMemoryError
from localm.inference.backends.gguf import GgufBackend, load_again_text
from localm.inference.backends.llamacpp import _disturbed, _runner
from localm.inference.engine import Engine
from tests.test_gguf_architecture_roles import _gguf
from tests.test_reading_opens_no_card import MIB, computer  # noqa: F401

CONTEXT = "Failed to create llama context"


@pytest.fixture
def load(computer, tmp_path, monkeypatch):  # noqa: F811
    """``load(free, *what, ...)``: loads a model on cards with *free* MiB, where the made-up model process does each of
    *what* in turn: a text it fails with, or what to do first and such a text (None: it loads)."""
    monkeypatch.setattr(_disturbed, "STILL_S", 0)
    monkeypatch.setattr(_runner, "_RUNNERS", set())
    for module, held in ((embedder, "_EMBEDDER"), (reranker, "_RERANKER"), (speech, "_ENGINE")):
        monkeypatch.setattr(module, held, None)

    def run(free, *what, cfg=None, cancel=None, typed=None, **box):
        pc = computer(free, cfg=cfg, **box)
        monkeypatch.setattr(pc, "sent", [], raising=False)
        monkeypatch.setattr(pc, "said", [], raising=False)
        monkeypatch.setattr(pc, "hints", 0, raising=False)
        backend = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")), n_gpu_layers=99, n_ctx=512)
        turns = iter(what)

        def layers():
            if typed is not None:
                return typed
            both = backend._split_free_total_bytes()[0]
            return min(32, (both if both is not None else backend._free_vram_bytes()) // (250 * MIB))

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
        monkeypatch.setattr(backend, "_effective_ctx_max", lambda **k: 512)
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

    assert pc.failure is None and pc.backend.loaded
    assert [p["n_gpu_layers"] for p in pc.sent] == [32, 20], "8000 and 5000 MiB in steps of 250"
    assert pc.said == ["page"] and pc.hints == 0
    assert "Another program took graphics memory while m.gguf was loading" in " ".join(capsys.readouterr().out.split())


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
    assert len(pc.sent) == 1 and isinstance(pc.failure, NotEnoughMemoryError)


def test_a_plan_that_stays_the_same_is_not_loaded_again(load):
    pc = load([8000], (take(3000), CONTEXT), typed=12)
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
    assert isinstance(pc.failure, ModelLoadCancelled) and len(pc.sent) == 1 and pc.said == []


def test_what_localm_loaded_itself_is_not_called_another_program(load, monkeypatch, caplog):
    def own(pc):
        take(3000)(pc)
        monkeypatch.setattr(embedder, "_EMBEDDER", SimpleNamespace())
    pc = load([8000], (own, CONTEXT), None)
    assert pc.failure is None and [p["n_gpu_layers"] for p in pc.sent] == [32, 20]
    assert pc.said == [] and "loaded meanwhile by LocaLM: the embedding model" in caplog.text


@pytest.mark.parametrize("alive, said", [(True, []), (False, ["page"])])
def test_beside_another_chat_model_nobody_is_blamed(load, monkeypatch, alive, said):
    def beside(pc):
        take(3000)(pc)
        _runner._RUNNERS.add(_Other(alive))
    assert load([8000], (beside, CONTEXT), None).said == said


class _Other:
    def __init__(self, alive):
        self.is_alive = lambda: alive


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


def test_cards_that_do_not_answer_are_not_waited_for():
    assert _disturbed.at_rest(dict) == {} and _disturbed.taken({0: 5}, {}) == {}


# --- what the page is told -----------------------------------------------------------------------------------


@pytest.fixture
def engine(tmp_path, monkeypatch):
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


def test_a_cancelled_load_keeps_the_notice_of_an_earlier_failure(engine):
    load_notices.record("Big", RuntimeError("no memory for it"), fingerprint="")
    load_notices.loading_again_ended("Big")
    assert [n.code for n in load_notices._NOTICES.values()] == ["load_failed"]
