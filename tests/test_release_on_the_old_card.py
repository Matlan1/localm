# SPDX-License-Identifier: AGPL-3.0-or-later
"""After an unload LocaLM waits for the memory of the cards the model lay on, which are not always those chosen
now. The computer has three cards; what a model held comes back only where it lay."""

import asyncio
from types import SimpleNamespace

import pytest

from localm import card_use, discover, vram
from localm.inference import embedder, reranker, speech, switch_admission
from localm.inference import http_server as hs
from localm.inference.engine import Engine
from localm.plugins.mcpserver.server import EngineCache

GB = 1024 ** 3


class Computer:
    """Three cards with *free* GB each; *chosen*: the number of the card the next load goes on. ``models`` lie on
    their cards with 6 GB; ``readings`` are the cards each free figure was read of. ``later``: a card's memory comes back
    only after so many seconds of waiting."""

    def __init__(self, free=(2, 15, 15), chosen=2, cards=3, scope=discover.FREE_SCOPE_DEVICE):
        self.free, self.chosen, self.scope, self.readings, self.waited = [f * GB for f in free][:cards], chosen, scope, [], 0.0
        self.later: dict = {}

    def gpus(self):
        return [{"index": i, "name": "A100", "total": 80 * GB, "free": f, "free_scope": self.scope, "pci_bus_id": i + 1,
                 "integrated": False} for i, f in enumerate(self.free)]

    def model(self, name, *cards, comes_back=True, **about):
        """A loaded chat model on *cards*; *about* is what it says about them."""
        def unload():
            engine.loaded = False
            for card in cards if comes_back else ():
                if card not in self.later:
                    self.free[card] += 6 * GB
        engine = SimpleNamespace(display_name=name, loaded=True, active_requests=0, model_path=None, cpu_only_load=False,
                                 unload=unload, unloading=False, **about)
        return engine


@pytest.fixture
def computer(monkeypatch):
    def put(**kw):
        pc = Computer(**kw)

        def of_the_choice(*a, **k):
            pc.readings.append("choice")
            info = {"free": pc.free[pc.chosen], "total": 80 * GB, "free_scope": pc.scope}
            return (info, discover.GPU_PROBE_OK) if k.get("return_status") else info

        def listed(*a, **k):
            pc.readings.append("cards")
            return pc.gpus(), discover.GPU_PROBE_OK

        def slept(seconds):
            pc.waited += seconds
            for card in [c for c, when in pc.later.items() if when <= pc.waited]:
                pc.free[card] += 6 * GB
                del pc.later[card]
        monkeypatch.setattr(discover, "last_known_gpus", pc.gpus)
        monkeypatch.setattr(discover, "_list_gpus_reading", listed)
        monkeypatch.setattr(discover, "vram_capacity", of_the_choice)
        monkeypatch.setattr(discover, "vram_capacity_joined", lambda **k: (of_the_choice(), discover.GPU_PROBE_OK))
        monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
        monkeypatch.setattr(hs, "_load_gpu_indices", lambda *a: {pc.chosen})
        monkeypatch.setattr(hs, "_victim_vram_estimate", lambda engine: 6 * GB)
        real = vram.wait_for_vram_release
        monkeypatch.setattr(vram, "wait_for_vram_release", lambda read, *, before_bytes, timeout_s=5.0, **k: real(
            read, before_bytes=before_bytes, timeout_s=timeout_s, sleep=slept, monotonic=lambda: pc.waited))
        for module, held in ((embedder, "_EMBEDDER"), (reranker, "_RERANKER"), (speech, "_ENGINE")):
            monkeypatch.setattr(module, held, None)
        for name, start in (("_engines", {}), ("_engines_lru", []), ("_inference_sems", {}), ("_active_model_name", None),
                            ("_last_active_model_name", None), ("_engine", None), ("_inference_sem", None)):
            monkeypatch.setattr(hs, name, start)
        return pc
    return put


def _on(card):
    return SimpleNamespace(load_gpu_index=card, applied_gpu_split=None)


# --- which cards a model lies on -----------------------------------------------------------------------


@pytest.mark.parametrize("about, cards", [
    (dict(_backend=_on(0)), {0}),
    (dict(_backend=SimpleNamespace(load_gpu_index=None, applied_gpu_split={"devices": [{"index": 0}, {"index": 2}]})), {0, 2}),
    (dict(_backend=_on(0), loaded_choice=("main", 1)), {0}),
    (dict(loaded_choice=("main", 1)), {1}),
    (dict(loaded_choice=("main", (1, "uuid:x"))), {1}),
    (dict(loaded_choice=("split", (0, (2, "uuid:x")), (3, 1))), {0, 2}),
    (dict(loaded_choice=("main", 1), placed_by_choice=False), {0, 1, 2}),
    (dict(loaded_choice=()), {0, 1, 2}),
    (dict(loaded_choice=None), {0, 1, 2}),
    (dict(loaded_choice=("main", 7)), {0, 1, 2}),
    ({}, {0, 1, 2}),
])
def test_the_cards_a_loaded_model_lies_on(computer, about, cards):
    computer()
    assert vram.cards_of(SimpleNamespace(**about)) == cards


def test_the_cards_of_several_models_are_put_together(computer):
    computer()
    one, two = SimpleNamespace(_backend=_on(0)), SimpleNamespace(loaded_choice=("main", 1))
    assert vram.cards_of(one, two) == {0, 1}
    assert vram.cards_of(one, SimpleNamespace()) == vram.cards_of() == {0, 1, 2}


@pytest.mark.parametrize("change", ["one card", "beside graphics in the processor", "the runtime's own numbers", "the driver's own numbers"])
def test_the_chosen_cards_are_read_where_the_numbers_do_not_tell(computer, monkeypatch, change):
    pc = computer(cards=1 if change == "one card" else 3, chosen=0)
    if change.startswith("beside"):
        monkeypatch.setattr(discover, "last_known_gpus", lambda: [pc.gpus()[0], *({**g, "integrated": True} for g in pc.gpus()[1:])])
    elif change.startswith("the runtime"):
        monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: True)
    elif change.startswith("the driver"):
        monkeypatch.setattr(discover, "last_known_gpus", lambda: [{**g, "numbering": discover.GPU_NUMBERING_DRIVER} for g in pc.gpus()])
    assert vram.cards_of(SimpleNamespace(_backend=_on(0))) is None
    assert vram.free_on(None)[0] == pc.free[0] and pc.readings == ["choice"]
    assert vram.live_free_on(None) is vram._live_free_vram_bytes


def test_of_several_cards_only_those_of_the_next_load_count_where_the_model_says_its_own(computer):
    computer()
    split = SimpleNamespace(loaded_choice=("split", (0, 1), ()))
    assert vram.cards_of(split, among={1, 2}) == {1}
    assert vram.cards_of(split, among={2}) == vram.cards_of(split, among=()) == {0, 1}
    assert vram.cards_of(split, SimpleNamespace(), among={1}) == vram.cards_of(SimpleNamespace(), among={1}) == {0, 1, 2}


def test_the_free_memory_of_several_cards_is_added_up(computer, monkeypatch):
    pc = computer()
    assert tuple(vram.free_on(frozenset({0, 1}))) == (17 * GB, True, discover.FREE_SCOPE_DEVICE)
    assert vram.free_on(frozenset({0, 7}))[0] is None
    monkeypatch.setattr(discover, "_list_gpus_reading", lambda **k: (pc.gpus(), discover.GPU_PROBE_TIMEOUT))
    assert vram.free_on(frozenset({0}))[1] is False and vram.live_free_on(frozenset({0}))() is None


# --- moving a model to another card -------------------------------------------------------------------


def _probe(pc):
    return switch_admission.VramProbe(free=pc.free[pc.chosen], probe_ok=True, process_scoped=pc.scope != discover.FREE_SCOPE_DEVICE,
                                      shortfall=[], shares_adaptive=False, implicit_split=False)


def _freed(pc, engine, **kw):
    async def run():
        return await hs._switch_free_victim(asyncio.get_running_loop(), "m", engine, _probe(pc), **kw)
    return asyncio.run(run())


@pytest.mark.parametrize("about", [dict(_backend=_on(0)), dict(loaded_choice=("main", 0)), dict(loaded_choice=())])
def test_a_model_that_lay_on_another_card_is_seen_to_be_gone_at_once(computer, about):
    pc = computer()
    release = _freed(pc, pc.model("m", 0, **about), needed=50 * GB)
    assert release.released is True and pc.waited == 0
    assert release.after - release.before == 6 * GB


@pytest.mark.parametrize("seconds", [1, 12])
def test_a_card_the_next_load_needs_is_waited_for_although_another_one_is_free_already(computer, seconds):
    pc = computer(free=(2, 2, 15), chosen=1)
    pc.later = {1: seconds}
    release = _freed(pc, pc.model("m", 0, 1, loaded_choice=("split", (0, 1), ())), needed=7 * GB)
    assert release.released is True and release.after == pc.free[1] == 8 * GB
    assert pc.waited == pytest.approx(seconds, abs=0.2) and release.extended is (seconds > 5)


def test_memory_that_does_not_come_back_on_the_old_card_is_said(computer):
    pc = computer()
    release = _freed(pc, pc.model("m", 0, comes_back=False, _backend=_on(0)), needed=50 * GB)
    assert release.released is False and release.before == 2 * GB
    assert not release.extended and pc.waited == pytest.approx(5, abs=0.2), "the next load is not on that card"


@pytest.mark.parametrize("needed, extended", [(50 * GB, True), (1 * GB, False)])
def test_the_long_wait_is_for_a_load_on_the_same_card_that_lacks_room(computer, needed, extended):
    pc = computer(chosen=0)
    release = _freed(pc, pc.model("m", 0, comes_back=False, _backend=_on(0)), needed=needed)
    assert release.released is False and release.extended is extended


def test_a_reading_of_this_process_alone_does_not_claim_that_nothing_came_back(computer):
    pc = computer(scope=discover.FREE_SCOPE_PROCESS)
    assert _freed(pc, pc.model("m", 0, comes_back=False, _backend=_on(0))).released is None


def test_one_card_is_read_as_before(computer):
    pc = computer(cards=1, chosen=0)
    release = _freed(pc, pc.model("m", 0, _backend=_on(0)), needed=50 * GB)
    assert release.released is True and set(pc.readings) == {"choice"}


def test_the_search_model_that_makes_room_is_watched_on_its_card(computer, monkeypatch):
    pc = computer()
    search = pc.model("search", 0, loaded_choice=("main", 0))
    monkeypatch.setattr(embedder, "_EMBEDDER", search)
    monkeypatch.setattr(reranker, "is_loaded", lambda: False)
    monkeypatch.setattr(speech, "is_loaded", lambda: False)
    fake = SimpleNamespace(loaded_dim=lambda: 384, reset_embedder=lambda force: search.unload() or True)

    async def run():
        return await hs._switch_evict_embedder(asyncio.get_running_loop(), _probe(pc), SimpleNamespace(embedder_attempted=False), fake)
    assert asyncio.run(run()) is True
    assert pc.waited == 0 and set(pc.readings) == {"cards"}


# --- unloading by hand, and the other programs' servers -------------------------------------------------


def test_unloading_one_model_reports_the_card_it_lay_on(computer):
    pc = computer()
    hs._engines["m"] = pc.model("m", 0, _backend=_on(0))
    result = asyncio.run(hs.unload_one_model("m"))
    assert result["vram_freed"] is True and pc.waited == 0
    assert (result["vram_before_bytes"], result["vram_after_bytes"]) == (2 * GB, 8 * GB)


@pytest.mark.parametrize("media, before", [(False, 2 * GB), (True, 32 * GB)])
def test_unloading_everything_watches_every_card_something_lay_on(computer, monkeypatch, media, before):
    pc = computer()
    hs._engines["m"] = pc.model("m", 0, _backend=_on(0))
    hs._engines["kept"] = pc.model("kept", 1, _backend=_on(1))
    for module, asked, nothing in ((embedder, "loaded_dim", None), (reranker, "is_loaded", False), (speech, "is_loaded", False)):
        monkeypatch.setattr(module, asked, lambda nothing=nothing: nothing)
    monkeypatch.setattr(vram, "stop_idle_native_media", lambda **k: {})
    monkeypatch.setattr(vram, "loaded_native_media_runtimes", lambda **k: [])
    result = asyncio.run(hs.unload_all_models(keep=frozenset({"kept"}), media=media))
    assert result["unloaded_models"] == ["m"] and result["vram_freed"] is True and pc.waited == 0
    assert result["vram_before_bytes"] == before


@pytest.mark.parametrize("module, held, unload, about", [
    (embedder, "_EMBEDDER", hs._unload_embedder_if_matches, dict(loaded_path="x.gguf", reset_embedder=None)),
    (reranker, "_RERANKER", hs._unload_reranker_if_matches, dict(reranker_info={"path": "x.gguf"}, reset_reranker=None)),
    (speech, "_ENGINE", hs._unload_speech_if_matches, dict(speech_info={"path": "x.gguf"}, reset_speech=None))])
def test_unloading_a_search_or_speech_model_watches_its_card(computer, monkeypatch, module, held, unload, about):
    pc = computer()
    model = pc.model("s", 0, loaded_choice=("main", 0))
    monkeypatch.setattr(module, held, model)
    monkeypatch.setattr(module, "active_requests", lambda: 0)
    for name, answer in about.items():
        monkeypatch.setattr(module, name, (lambda force: model.unload() or True) if name.startswith("reset") else (lambda a=answer: a))
    monkeypatch.setattr("localm.model_manager._entry_path", lambda entry: "x.gguf")

    async def run():
        return await unload("s", asyncio.get_running_loop())
    result = asyncio.run(run())
    assert result["vram_freed"] is True and pc.waited == 0 and result["vram_before_bytes"] == 2 * GB


def test_a_restart_waits_for_the_cards_everything_loaded_lies_on(computer, monkeypatch):
    pc = computer()
    monkeypatch.setattr(speech, "_ENGINE", pc.model("speech", 1, loaded_choice=("main", 1)))
    hs._engines["m"], hs._engines["idle"] = pc.model("m", 0, _backend=_on(0)), pc.model("idle", 2)
    hs._engines["idle"].loaded = False
    read = hs._release_reader_of_all()
    assert read() == 17 * GB and pc.readings == ["cards"]
    hs._engines["m"].unload()
    assert read() == 23 * GB


def test_a_restart_on_one_card_reads_it_as_before(computer):
    pc = computer(cards=1, chosen=0)
    hs._engines["m"] = pc.model("m", 0, _backend=_on(0))
    assert hs._release_reader_of_all()() == pc.free[0] and pc.readings == ["choice"]


def test_the_cards_are_looked_up_once_nothing_can_move_the_model_any_more(computer, monkeypatch):
    pc = computer()
    engine = hs._engines["m"] = pc.model("m", 2, _backend=_on(0))
    entered = hs.exclusively

    def moved_first(gate):
        engine._backend = _on(2)
        return entered(gate)
    monkeypatch.setattr(hs, "exclusively", moved_first)
    assert asyncio.run(hs.unload_one_model("m"))["vram_freed"] is True and pc.waited == 0


def test_a_model_the_mcp_server_makes_room_with_is_watched_on_its_card(computer, monkeypatch):
    pc = computer()
    said = []
    monkeypatch.setattr("localm.plugins.mcpserver.server._log", said.append)
    cache = EngineCache.__new__(EngineCache)
    cache._engines, cache._lru, cache._routing_loaded = {"m": pc.model("m", 0, _backend=_on(0))}, ["m"], set()
    assert cache._evict("m", loading="other") is True
    assert pc.waited == 0 and not [t for t in said if "warning" in t]


# --- the terminal, where a model follows the choice itself -------------------------------------------------


@pytest.mark.parametrize("since, now, reads", [
    (("main", 0), ("main", 2), False), (("split", (0, 1), ()), ("main", 1), True), ((), ("main", 1), True), (("main", 0), (), True)])
def test_a_model_that_follows_the_choice_waits_only_for_a_card_it_goes_on_again(computer, monkeypatch, since, now, reads):
    pc = computer()
    monkeypatch.setattr(card_use, "choice", lambda: now)
    engine = pc.model("m", 0, loaded_choice=since)
    Engine._unload_for_the_move(engine)
    assert not engine.loaded and pc.waited == 0 and bool(pc.readings) is reads


def test_the_card_a_model_goes_on_again_is_waited_for_although_another_one_is_free_already(computer, monkeypatch):
    pc = computer()
    pc.later = {1: 1}
    monkeypatch.setattr(card_use, "choice", lambda: ("main", 1))
    split = SimpleNamespace(load_gpu_index=None, applied_gpu_split={"devices": [{"index": 0}, {"index": 1}]})
    Engine._unload_for_the_move(pc.model("m", 0, 1, _backend=split, loaded_choice=("split", (0, 1), ())))
    assert pc.waited == pytest.approx(1, abs=0.2)


def test_a_model_on_the_processor_moves_without_a_reading(computer, monkeypatch):
    pc = computer()
    monkeypatch.setattr(card_use, "choice", lambda: ("main", 1))
    engine = pc.model("m", loaded_choice=())
    engine.cpu_only_load = True
    Engine._unload_for_the_move(engine)
    assert not engine.loaded and pc.readings == []


def test_a_model_that_stays_on_a_card_is_waited_for_before_it_loads_again(computer, monkeypatch):
    pc = computer()
    monkeypatch.setattr(card_use, "choice", lambda: ("main", 0))
    engine = pc.model("m", 0, comes_back=False, loaded_choice=("split", (0, 1), ()))
    Engine._unload_for_the_move(engine)
    assert not engine.loaded and pc.waited == pytest.approx(5, abs=0.2)


def test_a_reading_of_this_process_alone_is_not_waited_for_in_the_terminal(computer, monkeypatch):
    pc = computer(scope=discover.FREE_SCOPE_PROCESS)
    monkeypatch.setattr(card_use, "choice", lambda: ("main", 0))
    engine = pc.model("m", 0, comes_back=False, loaded_choice=("split", (0, 1), ()))
    Engine._unload_for_the_move(engine)
    assert not engine.loaded and pc.waited == 0
