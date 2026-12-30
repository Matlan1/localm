# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loaded engine is used on the cards chosen now: its next use loads it there once other cards were
chosen, and a request that runs on it is not cut."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from localm import card_use, config, discover, vram
from localm.inference import embedder, load_lease, reranker, speech
from localm.inference import http_server as hs
from localm.inference.backends.base import ChosenCardMissingError
from localm.inference.engine import Engine
from localm.media import comfy_client
from tests.test_gpu_load_placement_reporting import _FakeEngine
from tests.test_switch_engine_transition_matrix import (  # noqa: F401
    GB, _fresh_switch_state, _install, _seat)


@pytest.fixture
def choose(tmp_path, monkeypatch):
    """``choose(main_gpu_index=1)`` saves the person's choice."""
    monkeypatch.setattr(config, "HOME_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(discover, "settle_gpu_choice", lambda: None)
    monkeypatch.setattr(discover, "missing_cards", lambda: [])
    choose = lambda **settings: config.update_config(lambda cfg: cfg.update(settings))  # noqa: E731
    choose(main_gpu_index=0)
    return choose


@pytest.mark.parametrize("settings, same", [
    (dict(main_gpu_index=1), False), (dict(main_gpu_index=None), False),
    (dict(gpu_split_indices=[0, 1]), False), (dict(gpu_split_indices=[0]), False),
    (dict(temperature=0.5), True)])
def test_another_choice_is_seen(choose, settings, same):
    since = card_use.choice()
    choose(**settings)
    assert card_use.moved(since) is not same
    assert not card_use.moved(None) and not card_use.moved(MagicMock())


def test_other_shares_are_another_choice_and_the_main_card_does_not_count_beside_ticked_ones(choose):
    choose(gpu_split_indices=[0, 1], gpu_split_ratios=[1, 1])
    since = card_use.choice()
    choose(main_gpu_index=1)
    assert not card_use.moved(since)
    choose(gpu_split_ratios=[3, 1])
    assert card_use.moved(since)


KEPT = [{"1": "GPU-b", "2": "GPU-c"}, {"1": "pci:0b", "2": "pci:0c"}, {}]


@pytest.mark.parametrize("now", KEPT)
@pytest.mark.parametrize("then", KEPT)
def test_a_reading_that_leaves_the_ids_out_changes_no_card(choose, then, now):
    keep = lambda ids: {"names": {}, "news": [], "ids": ids}  # noqa: E731
    for settings in (dict(main_gpu_index=1), dict(gpu_split_indices=[1, 2])):
        choose(**settings, gpu_choice=keep(then))
        since = card_use.choice()
        choose(gpu_choice=keep(now))
        assert not card_use.moved(since) and not card_use.apart(since)
    choose(gpu_split_indices=[2, 1])
    assert card_use.moved(since) and not card_use.apart(since)
    choose(gpu_split_indices=[1])
    assert card_use.moved(since) and not card_use.apart(since), "one card less"
    choose(gpu_split_indices=[0, 3])
    assert card_use.moved(since) and card_use.apart(since)
    if then and now is then:
        choose(gpu_split_indices=[1, 2], gpu_choice=keep({n: i[:-1] + "x" for n, i in now.items()}))
        assert card_use.moved(since) and card_use.apart(since), "other cards under the same numbers"


def test_a_card_with_a_new_number_is_the_same_choice(choose):
    choose(gpu_choice={"names": {}, "news": [], "ids": {"0": "GPU-a"}})
    since = card_use.choice()
    choose(main_gpu_index=1, gpu_choice={"names": {}, "news": [], "ids": {"1": "GPU-a"}})
    assert not card_use.moved(since)
    choose(gpu_choice={"names": {}, "news": [], "ids": {"1": "GPU-b"}})
    assert card_use.moved(since)


# --- chat ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("args, moves", [
    ({}, True), ({"device": "auto"}, True), ({"n_gpu_layers": 0}, False), ({"device": "cpu"}, False),
    ({"device": "cuda:1"}, False), ({"setting": 0}, False)])
def test_a_loaded_model_knows_the_cards_it_was_loaded_for(choose, args, moves):
    engine = Engine.__new__(Engine)
    layers = args.pop("setting", args.get("n_gpu_layers", 99))
    engine._backend, engine._backend_args = SimpleNamespace(loaded=True, n_gpu_layers=layers), args
    engine.display_name, engine.active_requests = "m", 0
    engine._kept_load(lambda: None)
    assert engine.cards_moved() is False
    choose(main_gpu_index=1)
    assert engine.cards_moved() is moves
    engine.active_requests = 1
    assert engine.cards_moved() is False and engine.cards_moved(own=1) is moves


class _Moving(_FakeEngine):
    """A model whose load takes the choice as Engine does, and says what was done with it."""
    def __init__(self, name):
        super().__init__(name)
        self.done, self.active_requests, self.loaded_choice, self.refused = [], 0, card_use.choice(), False

    cards_moved, move_refused, _unload_for_the_move = Engine.cards_moved, None, Engine._unload_for_the_move

    def may_move(self):
        if self.refused:
            self.move_refused = card_use.choice()
        return not self.refused

    def require_card(self):
        self.done.append("card")

    def preflight(self):
        if self.refused:
            raise RuntimeError("requires custom code")

    def load(self):
        self.done.append(("load", card_use.choice()))
        self.loaded_choice = card_use.choice()
        super().load()

    def unload(self):
        self.done.append("unload")
        super().unload()


@pytest.mark.parametrize("ask", [
    lambda env: hs.switch_engine("m", env.factory), lambda env: hs.get_engine("m")])
def test_the_next_use_of_a_chat_model_loads_it_on_the_cards_chosen_now(choose, monkeypatch, ask):
    engine = _Moving("m")
    env = _install(monkeypatch, {"m": engine})
    monkeypatch.setattr(hs, "_engine_factory", env.factory)
    _seat("m", engine, active=True)
    asyncio.run(ask(env))
    assert engine.done == []
    choose(main_gpu_index=1)
    engine.active_requests = 1
    asyncio.run(ask(env))
    assert engine.done == [], "a running answer is not cut"
    engine.active_requests = 0
    asyncio.run(ask(env))
    assert [x for x in engine.done if x != "card"] == ["unload", ("load", ("main", 1))]
    assert engine.done[0] == "card", "whether the card is there is asked before anything is given up"
    engine.done = []
    assert hs._engines["m"] is engine and engine.loaded and hs._active_model_name == "m"
    asyncio.run(ask(env))
    assert engine.done == []


def _asked_after_another_choice(choose, monkeypatch, engine):
    env = _install(monkeypatch, {"m": engine})
    monkeypatch.setattr(hs, "_engine_factory", env.factory)
    _seat("m", engine, active=True)
    choose(main_gpu_index=1)
    return lambda: asyncio.run(hs.get_engine("m"))


def test_a_missing_card_gives_up_no_loaded_model(choose, monkeypatch):
    engine = _Moving("m")

    def missing():
        raise ChosenCardMissingError("Your chosen graphics card is missing: GPU 1.")
    engine.require_card = missing
    with pytest.raises(HTTPException) as refused:
        _asked_after_another_choice(choose, monkeypatch, engine)()
    assert refused.value.status_code == 409 and engine.done == [] and hs._engines["m"] is engine


@pytest.mark.parametrize("why", ["files", "preflight"])
def test_a_model_that_cannot_be_loaded_anew_is_used_as_it_is(choose, monkeypatch, why):
    engine = _Moving("m")
    ask = _asked_after_another_choice(choose, monkeypatch, engine)
    engine.refused = why == "preflight"
    if why == "files":
        def gone(name):
            raise HTTPException(404, "Model files not found: m")
        monkeypatch.setattr(hs, "_switch_load_budget", gone)
    ask()
    asked = len(engine.done)
    assert set(engine.done) == {"card"} and hs._engines["m"] is engine and engine.loaded
    ask()
    assert len(engine.done) == asked, "tried once for each choice"
    choose(main_gpu_index=2)
    ask()
    assert len(engine.done) > asked and set(engine.done) == {"card"}
    assert card_use.moved(engine.loaded_choice), "it still counts as lying on its old cards"
    asked = len(engine.done)
    choose(main_gpu_index=0)
    ask()
    assert len(engine.done) == asked, "it lies there"


def test_only_a_model_on_a_card_the_new_one_needs_is_unloaded(choose, monkeypatch):
    choose(gpu_split_indices=[0, 1])
    elsewhere, here, new = _Moving("elsewhere"), _Moving("here"), _Moving("new")
    here.loaded_choice = ("split", (2, 3), ())
    env = _install(monkeypatch, {"elsewhere": elsewhere, "here": here, "new": new},
                   reading=lambda: {"total": 10 * GB, "free": 1 * GB if here.loaded else 10 * GB})
    _seat("elsewhere", elsewhere)
    _seat("here", here, active=True)
    choose(gpu_split_indices=[3, 2])
    asyncio.run(hs.switch_engine("new", env.factory, force=True))
    assert (elsewhere.done, here.done, new.loaded) == ([], ["unload"], True)


def test_the_mcp_server_unloads_no_model_on_other_cards(choose, monkeypatch):
    from localm.plugins.mcpserver.server import EngineCache
    choose(gpu_split_indices=[0, 1])
    models = {n: _Moving(n) for n in ("elsewhere", "here", "new")}
    cache = EngineCache(None, engine_factory=models.__getitem__)
    monkeypatch.setattr(cache, "resolve_model", lambda name: name)
    monkeypatch.setattr(cache, "_fits_alongside", lambda name, need: True)
    for name in ("elsewhere", "here"):
        cache.get(name)
        models[name]._loaded = True
    models["here"].loaded_choice = ("split", (2, 3), ())
    choose(gpu_split_indices=[2, 3])
    monkeypatch.setattr(cache, "_fits_alongside", lambda name, need: not models["here"].loaded)
    cache.get("new")
    assert models["elsewhere"].done == [] and models["here"].done == ["unload"]


@pytest.mark.parametrize("since, now, apart", [
    (("split", (0, 1), ()), [2, 3], True), (("split", (0, 1), ()), [1, 2], False),
    (("main", 0), [2, 3], True), (("main", 2), [2, 3], False), ((), [2, 3], False), (None, [2, 3], False), (("split", (0,), ()), None, False)])
def test_cards_that_have_none_in_common(choose, since, now, apart):
    choose(gpu_split_indices=now)
    assert card_use.apart(since) is apart


def test_a_model_on_other_cards_still_goes_for_the_number_of_models(choose):
    from localm.inference import switch_admission as sa
    engines = {"elsewhere": _Moving("elsewhere")}
    engines["elsewhere"]._loaded = True
    for free, cap, said in ((100, 1, sa.EVICT_IDLE), (1, None, sa.EXHAUSTED)):
        budget = sa.LoadBudget(name="new", vram_required=50, headroom=0, resident_cap=cap, pinned=frozenset(),
                               check_split_fit=False, elsewhere=frozenset({"elsewhere"}))
        probe = sa.VramProbe(free=free, probe_ok=True, process_scoped=False, shortfall=(), shares_adaptive=False)
        assert sa.decide_admission(probe, budget, ["elsewhere"], engines).action == said


@pytest.mark.parametrize("cap, free, order, said", [
    (1, 1, ["elsewhere"], "elsewhere"),                 # too many models, and no VRAM either
    (2, 1, ["elsewhere", "here"], "here"),              # one that gives both goes first
    (None, 1, ["elsewhere", "here"], "here"), (2, 100, ["elsewhere", "here"], "elsewhere")])
def test_the_number_of_models_and_the_vram_together(choose, cap, free, order, said):
    from localm.inference import switch_admission as sa
    engines = {n: _Moving(n) for n in order}
    for engine in engines.values():
        engine._loaded = True
    budget = sa.LoadBudget(name="new", vram_required=50, headroom=0, resident_cap=cap, pinned=frozenset(),
                           check_split_fit=False, elsewhere=frozenset({"elsewhere"}))
    probe = sa.VramProbe(free=free, probe_ok=True, process_scoped=False, shortfall=(), shares_adaptive=False)
    decision = sa.decide_admission(probe, budget, order, engines)
    assert (decision.action, decision.victim) == (sa.EVICT_IDLE, said)


def test_a_model_whose_cards_are_not_known_makes_room(choose):
    from localm.inference import residency
    choose(gpu_split_indices=[0, 1])
    engine = Engine.__new__(Engine)
    engine._backend, engine._backend_args = SimpleNamespace(loaded=True, n_gpu_layers=99), {}
    engine.display_name = "m"
    engine._kept_load(lambda: None)
    choose(gpu_split_indices=[2, 3])
    assert residency.on_other_cards({"m": engine}) == {"m"}
    choose(gpu_split_indices=[0, 1])
    engine._backend._gpu_placement_unmatched = True
    engine._kept_load(lambda: None)
    choose(gpu_split_indices=[2, 3])
    assert residency.on_other_cards({"m": engine}) == frozenset()


def test_the_search_model_unloads_only_what_lies_on_its_cards(choose, monkeypatch):
    from localm.plugins.mcpserver.server import EngineCache
    engines = {n: _Moving(n) for n in ("elsewhere", "here")}
    choose(gpu_split_indices=[2, 3])
    for name, engine in engines.items():
        engine._loaded, engine.loaded_choice = True, ("split", (0, 1) if name == "elsewhere" else (2, 3), ())
    cache = EngineCache("here", engine_factory=engines.get)
    cache._engines, cache._lru = dict(engines), list(engines)
    monkeypatch.setattr(vram, "wait_for_vram_release", lambda *a, **k: (True, 1))
    assert cache.evict_for_embedder(5) == "unloaded" and list(cache._engines) == ["elsewhere"]
    assert cache.evict_for_embedder(5) == "already_unloaded" and engines["elsewhere"].loaded

    _install(monkeypatch, dict(engines))
    engines["here"]._loaded, engines["here"].unloading = True, False
    for name, engine in engines.items():
        _seat(name, engine, active=name == "elsewhere")
    from localm.inference import residency
    result = asyncio.run(hs.unload_all_models(keep=residency.on_other_cards(engines)))
    assert result["unloaded_models"] == ["here"] and "skipped_in_use" not in result
    assert engines["elsewhere"].loaded and hs._active_model_name == "elsewhere"


@pytest.fixture
def lease(monkeypatch):
    """The GPU load lease: ``.busy`` while another process loads, ``.held`` what this one holds."""
    from localm.inference import load_lease
    out = SimpleNamespace(busy=False, held=[])

    def acquire(keys, *, timeout=None, **kw):
        if out.busy:
            assert timeout == 0, "it waits for the other load"
            raise load_lease.LoadBusyError("another model is being loaded")
        out.held.append(keys)
        return keys
    monkeypatch.setattr(load_lease, "acquire", acquire)
    monkeypatch.setattr(load_lease, "release", out.held.remove)
    return out


def test_a_model_of_the_terminal_moves_once_the_gpu_is_free(choose, lease):
    engine = _Moving("m")
    engine.display_name, engine._lease_keys, engine._loaded = "m", lambda: ("all",), True
    Engine.follow_choice(engine)
    choose(main_gpu_index=1)
    lease.busy = True
    Engine.follow_choice(engine)
    assert set(engine.done) <= {"card"} and engine.loaded
    lease.busy, engine.done = False, []
    Engine.follow_choice(engine)
    assert engine.done == ["card", "unload", ("load", ("main", 1))] and lease.held == []
    engine.refused, engine.done = True, []
    choose(main_gpu_index=2)
    Engine.follow_choice(engine)
    Engine.follow_choice(engine)
    assert engine.done == ["card"] and engine.loaded, "asked once for each choice"


def test_a_model_whose_file_is_gone_stays_until_another_choice(choose, tmp_path):
    engine = Engine.__new__(Engine)
    engine._backend, engine._backend_args = SimpleNamespace(loaded=True, n_gpu_layers=99), {}
    engine.display_name, engine.active_requests, engine.model_path = "m", 0, str(tmp_path / "m.gguf")
    engine._kept_load(lambda: None)
    choose(main_gpu_index=1)
    assert engine.cards_moved() is True and engine.may_move() is False and engine.cards_moved() is False
    (tmp_path / "m.gguf").write_bytes(b"")
    engine.preflight = lambda: None
    choose(main_gpu_index=0)
    assert engine.cards_moved() is False
    choose(main_gpu_index=1)
    assert engine.cards_moved() is True and engine.may_move() is True, "tried again after the old cards were chosen"


def test_the_terminal_lets_the_model_follow_before_it_answers():
    import inspect

    from localm.cli import chat
    source = inspect.getsource(chat)
    assert source.index("follow()") < source.index("in router.chat_stream(engine, messages, **interactive_opts)")


def test_a_model_of_the_mcp_server_moves_too(choose, lease):
    from localm.plugins.mcpserver.server import EngineCache
    engine = _Moving("m")
    cache = EngineCache("m", engine_factory=lambda name: engine)
    cache.get("m")
    engine._loaded, engine.loaded_choice = True, card_use.choice()
    assert cache.get("m") is engine and engine.done == []
    choose(main_gpu_index=1)
    lease.busy = True
    assert cache.get("m") is engine and engine.done == ["card"] and engine.loaded and engine.unloading is False
    lease.busy, engine.done = False, []
    assert cache.get("m") is engine and engine.done == ["card", "unload"] and engine.unloading is False
    engine._loaded, engine.refused, engine.done = True, True, []
    choose(main_gpu_index=2)
    assert cache.get("m") is engine and engine.done == ["card"] and engine.loaded and lease.held == []


# --- search, reranker, speech -------------------------------------------------------------------

class _Worker:
    """What the embedder, the reranker and speech load."""
    made: list = []

    def __init__(self, *args, **kw):
        self.model_path, self.dim, self.active_requests, self.alive, self.closed = args[0], 3, 0, True, False
        self.cls_labels, self.sample_rate, self.projector_on_gpu, self.effective_pooling = [], 1, True, None
        self.gone = threading.Event()
        _Worker.made.append(card_use.choice())

    def close(self, *a, **kw):
        self.closed = True
        self.gone.set()

    def claim(self):
        self.active_requests += 1


@pytest.fixture
def workers(choose, monkeypatch, tmp_path):
    """``{kind: function that uses the model}``; ``_Worker.made`` has the choice of each load."""
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF")
    choose(embedding_model=str(path))
    for name, value in {"IsolatedEmbedder": _Worker, "_embedder_file_refusal": lambda p: None,
                        "_maybe_swap_for_embedder": lambda p, n: None,
                        "_choose_embedder_gpu_layers": lambda p, c: (99, None),
                        "resolve_embedding_model_path": lambda **kw: str(path)}.items():
        monkeypatch.setattr(embedder, name, value)
    monkeypatch.setattr(reranker, "_noted_head_refusal", lambda check, p: None)
    monkeypatch.setattr(speech, "SpeechEngine", _Worker)
    monkeypatch.setattr(speech, "_choose_gpu_layers", lambda model, n_ctx: (99, None))
    voice = speech.SpeechModel("m", str(path), str(path))

    def reset():
        embedder.reset_embedder()
        reranker.reset_reranker()
        speech.reset_speech()
        _Worker.made = []
    reset()
    yield {"embedder": embedder.get_embedder, "reranker": lambda: reranker.get_reranker(str(path)),
           "speech": lambda: speech.get_engine(voice)}
    reset()


@pytest.mark.parametrize("kind", ["embedder", "reranker", "speech"])
def test_search_reranker_and_speech_move_with_their_next_use(workers, choose, kind):
    use = workers[kind]
    first = use()
    assert use() is first
    choose(main_gpu_index=1)
    first.active_requests = 1
    assert use() is first and not first.closed
    first.active_requests = 0
    second = use()
    assert second is not first and use() is second
    assert first.gone.wait(10), "the old one is given back"
    assert _Worker.made == [("main", 0), ("main", 1)]


@pytest.mark.parametrize("kind", ["embedder", "reranker", "speech"])
def test_while_another_model_loads_the_loaded_one_answers(workers, choose, monkeypatch, kind):
    first = workers[kind]()
    choose(main_gpu_index=1)

    def busy(keys, *, purpose, timeout=None):
        assert timeout == 0, "it does not wait for the other load"
        raise load_lease.LoadBusyError("Busy: a model is loading.")
    with monkeypatch.context() as m:
        m.setattr(load_lease, "acquire", busy)
        assert workers[kind]() is first and not first.closed
    assert workers[kind]() is not first


def test_a_search_that_runs_is_not_cut_and_later_calls_go_to_the_new_model():
    old = embedder.IsolatedEmbedder.__new__(embedder.IsolatedEmbedder)
    closed = threading.Event()
    old.close, old.active_requests = closed.set, 1
    new = SimpleNamespace(_call_worker=lambda call, wait=None: ("new", call, wait))
    embedder._move_on(old, new)
    assert old._call_worker("a batch") == ("new", "a batch", None)
    assert not closed.wait(0.3) and old._stopped is False
    old.active_requests = 0
    assert closed.wait(10) and old._stopped is True
    assert old._call_worker("the next batch") == ("new", "the next batch", None)


def test_a_failed_load_is_tried_again_for_another_choice(workers, choose, monkeypatch):
    first = workers["embedder"]()
    choose(main_gpu_index=1)

    def broken(*args, **kw):
        raise RuntimeError("out of memory")
    with monkeypatch.context() as m:
        m.setattr(embedder, "IsolatedEmbedder", broken)
        assert workers["embedder"]() is first
    assert workers["embedder"]() is first, "not tried again for the same choice"
    choose(main_gpu_index=2)
    assert workers["embedder"]() is not first and _Worker.made[-1] == ("main", 2)


@pytest.mark.parametrize("kind, setting", [
    ("embedder", "embedding_gpu_layers"), ("reranker", "embedding_gpu_layers"), ("speech", "n_gpu_layers")])
def test_a_model_on_the_processor_stays(workers, choose, kind, setting):
    choose(**{setting: 0})
    first = workers[kind]()
    choose(main_gpu_index=1)
    assert workers[kind]() is first


# --- ComfyUI ------------------------------------------------------------------------------------

@pytest.fixture
def comfy(choose, monkeypatch):
    """The ComfyUI LocaLM launched for card 0: ``.lists`` is its queue, ``.jobs`` the media jobs."""
    url = "http://127.0.0.1:8188"
    out = SimpleNamespace(url=url, lists=(False, False), jobs=0, done=[], said=[])
    monkeypatch.setattr(comfy_client, "_launched_choice", {url: card_use.choice()})
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u: 7)
    monkeypatch.setattr(comfy_client, "comfy_device_error", lambda u: None)
    monkeypatch.setattr(comfy_client, "_comfy_queue_lists", lambda u: out.lists)
    monkeypatch.setattr(vram, "other_media_jobs", lambda: out.jobs)
    monkeypatch.setattr(discover, "missing_cards_refusal", lambda: None)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda u: True)
    monkeypatch.setattr(comfy_client, "_running_note", lambda u: "running")
    monkeypatch.setattr(comfy_client, "_stop_own_comfy_for_relaunch", lambda u: (out.done.append("stop"), (True, ""))[1])
    monkeypatch.setattr(comfy_client, "_launch_and_wait", lambda *a, **k: (out.done.append("start"), (True, "up"))[1])
    out.ensure = lambda: comfy_client.ensure_comfy(url, on_progress=out.said.append)
    return out


def test_an_idle_comfyui_starts_again_on_the_cards_chosen_now(comfy, choose):
    assert comfy.ensure() == (True, "running") and comfy.done == []
    choose(main_gpu_index=1)
    assert comfy.ensure() == (True, "up") and comfy.done == ["stop", "start"]
    assert comfy.said == ["Other graphics cards were chosen, so ComfyUI starts again on them."]


@pytest.mark.parametrize("state", [
    dict(lists=(True, False)), dict(lists=(False, True)), dict(lists=None), dict(jobs=1)])
def test_a_comfyui_at_work_is_left_running(comfy, choose, state):
    choose(main_gpu_index=1)
    vars(comfy).update(state)
    assert comfy.ensure()[0] is True and comfy.done == []


@pytest.mark.parametrize("alive, state, moves", [(False, "match", True), (True, "match", False), (False, "mismatch", False)])
def test_a_comfyui_of_a_localm_that_has_ended_moves_too(comfy, choose, monkeypatch, alive, state, moves):
    from localm.media import comfy_launch_record as rec
    held = {}
    monkeypatch.setattr(comfy_client, "_launched_choice", {})
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u: held.get(u))
    monkeypatch.setattr(comfy_client, "_remember_spawned", lambda u, proc: held.update({u: proc}))
    record = {"api_url": comfy.url, "pid": 7, "cards": card_use.choice(), "names": ["GPU 0 (A4000)"]}
    monkeypatch.setattr(comfy_client, "_launched_names", {comfy.url: ["GPU 5 (of an earlier one)"]})
    monkeypatch.setattr(rec, "read_record", lambda u: record)
    monkeypatch.setattr(rec, "owner_alive", lambda r: alive)
    monkeypatch.setattr(rec, "adopt", lambda r: (state, 7 if state == rec.MATCH else None))
    comfy.ensure()
    assert comfy.done == []
    choose(main_gpu_index=1)
    comfy.ensure()
    assert comfy.done == (["stop", "start"] if moves else [])
    assert not moves or comfy_client.shown_card_names(comfy.url) == ["GPU 0 (A4000)"]


@pytest.mark.parametrize("cards", [("split", (0, 2), (3, 1)), ("main", (1, "GPU-a")), ("split", ((0, "GPU-a"), 2), ()), (), None])
def test_the_launch_record_keeps_the_choice(choose, cards):
    import os

    from localm.media import comfy_launch_record as rec
    assert rec.write_record("http://127.0.0.1:8188", os.getpid(), cards) == (True, "")
    assert rec.read_record("http://127.0.0.1:8188").get("cards") == cards


def test_a_comfyui_is_not_stopped_for_a_card_that_is_missing(comfy, choose, monkeypatch):
    choose(main_gpu_index=1)
    monkeypatch.setattr(discover, "missing_cards_refusal", lambda: "Your chosen graphics card is missing: GPU 1.")
    assert comfy.ensure() == (False, "Your chosen graphics card is missing: GPU 1.") and comfy.done == []


def test_only_the_job_of_another_thread_counts():
    seen = []
    job = SimpleNamespace(push=lambda line: None, cancel_requested=False)
    vram.media_handover_job(lambda j: seen.append(vram.other_media_jobs()))(job)

    def beside(j):
        t = threading.Thread(target=lambda: seen.append(vram.other_media_jobs()))
        t.start()
        t.join()
    vram.media_handover_job(beside)(job)
    assert seen == [0, 1] and vram.other_media_jobs() == 0


def test_a_picture_made_without_a_page_counts_as_a_job(tmp_path):
    from localm.plugins import media_config
    seen = []

    def look(*a, **k):
        seen.append(vram.other_media_jobs())
        t = threading.Thread(target=lambda: seen.append(vram.other_media_jobs()))
        t.start()
        t.join()
        return True, "ok"
    backend = SimpleNamespace(_impl=lambda s: SimpleNamespace(), ensure_available=look, generate=look,
                              free_vram=lambda s: None)
    assert media_config.generate_media(backend, {}, "a fox", tmp_path / "f.png")[0] is True
    assert seen == [0, 1, 0, 1] and vram.other_media_jobs() == 0
    job = SimpleNamespace(push=lambda line: None, cancel_requested=False)
    vram.media_handover_job(lambda j: media_config.generate_media(backend, {}, "a fox", tmp_path / "f.png"))(job)
    assert seen[4:] == [0, 1, 0, 1] and vram.other_media_jobs() == 0


@pytest.mark.parametrize("command, script, names", [
    ("python main.py", "", False), ("python main.py --cuda-device 1", "", True),
    ("start.sh --listen", "python main.py", False), ("start.sh", "python main.py --default-device 1", True),
    ("start.bat", "set CUDA_VISIBLE_DEVICES=1", True), ("missing.sh", None, False),
    ("start.bat", "REM set CUDA_VISIBLE_DEVICES=1\r\n:: --cuda-device 1\r\npython main.py", False),
    ("start.sh", "# --cuda-device 1\npython main.py", False)])
def test_a_card_named_in_the_start_script_is_seen(tmp_path, command, script, names):
    if script is not None:
        (tmp_path / command.split()[0]).write_text(script, encoding="utf-8", newline="")
    assert comfy_client._names_a_card(command, str(tmp_path)) is names
    assert comfy_client._names_a_card(f"shell /c {command}", str(tmp_path)) is names


@pytest.mark.parametrize("queue, lists", [
    ({"queue_running": [], "queue_pending": []}, (False, False)),
    ({"queue_running": [[0, "a", {}]], "queue_pending": []}, (True, False)),
    ({"queue_running": [], "queue_pending": [[1, "b", {}]]}, (False, True))])
def test_any_job_in_the_queue_is_seen(monkeypatch, queue, lists):
    import io
    import json
    monkeypatch.setattr(comfy_client, "_comfy_urlopen", lambda *a, **k: io.BytesIO(json.dumps(queue).encode()))
    assert comfy_client._comfy_queue_lists("http://127.0.0.1:8188") == lists
