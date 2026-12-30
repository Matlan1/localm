# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loaded engine is used on the cards chosen now: its next use loads it there once other cards were
chosen, and a request that runs on it is not cut."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm import card_use, config, discover, vram
from localm.inference import embedder, reranker, speech
from localm.inference import http_server as hs
from localm.inference.engine import Engine
from localm.media import comfy_client
from tests.test_gpu_load_placement_reporting import _FakeEngine
from tests.test_switch_engine_transition_matrix import (  # noqa: F401
    _fresh_switch_state, _install, _seat)


@pytest.fixture
def choose(tmp_path, monkeypatch):
    """``choose(main_gpu_index=1)`` saves the person's choice."""
    monkeypatch.setattr(config, "HOME_DIR", tmp_path)
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(discover, "settle_gpu_choice", lambda: None)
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
    ({"device": "cuda:1"}, False)])
def test_a_loaded_model_knows_the_cards_it_was_loaded_for(choose, args, moves):
    engine = Engine.__new__(Engine)
    engine._backend, engine._backend_args = SimpleNamespace(loaded=True), args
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
        self.done, self.active_requests, self.loaded_choice = [], 0, card_use.choice()

    cards_moved = Engine.cards_moved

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
    assert engine.done == ["unload", ("load", ("main", 1))]
    assert hs._engines["m"] is engine and engine.loaded and hs._active_model_name == "m"
    asyncio.run(ask(env))
    assert len(engine.done) == 2


def test_a_model_of_the_mcp_server_moves_too(choose):
    from localm.plugins.mcpserver.server import EngineCache
    engine = _Moving("m")
    cache = EngineCache("m", engine_factory=lambda name: engine)
    cache.get("m")
    engine._loaded, engine.loaded_choice = True, card_use.choice()
    assert cache.get("m") is engine and engine.done == []
    choose(main_gpu_index=1)
    assert cache.get("m") is engine and engine.done == ["unload"]


# --- search, reranker, speech -------------------------------------------------------------------

class _Worker:
    """What the embedder, the reranker and speech load."""
    made: list = []

    def __init__(self, *args, **kw):
        self.model_path, self.dim, self.active_requests, self.alive, self.closed = args[0], 3, 0, True, False
        self.cls_labels, self.sample_rate, self.projector_on_gpu, self.effective_pooling = [], 1, True, None
        _Worker.made.append(card_use.choice())

    def close(self, *a, **kw):
        self.closed = True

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
    assert second is not first and first.closed and use() is second
    assert _Worker.made == [("main", 0), ("main", 1)]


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
    out = SimpleNamespace(url=url, lists=(False, False), jobs=1, done=[], said=[])
    monkeypatch.setattr(comfy_client, "_launched_choice", {url: card_use.choice()})
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u: 7)
    monkeypatch.setattr(comfy_client, "comfy_device_error", lambda u: None)
    monkeypatch.setattr(comfy_client, "_comfy_queue_lists", lambda u: out.lists)
    monkeypatch.setattr(vram, "media_jobs_in_flight", lambda: out.jobs)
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
    dict(lists=(True, False)), dict(lists=(False, True)), dict(lists=None), dict(jobs=2)])
def test_a_comfyui_at_work_is_left_running(comfy, choose, state):
    choose(main_gpu_index=1)
    vars(comfy).update(state)
    assert comfy.ensure()[0] is True and comfy.done == []


@pytest.mark.parametrize("queue, lists", [
    ({"queue_running": [], "queue_pending": []}, (False, False)),
    ({"queue_running": [[0, "a", {}]], "queue_pending": []}, (True, False)),
    ({"queue_running": [], "queue_pending": [[1, "b", {}]]}, (False, True))])
def test_any_job_in_the_queue_is_seen(monkeypatch, queue, lists):
    import io
    import json
    monkeypatch.setattr(comfy_client, "_comfy_urlopen", lambda *a, **k: io.BytesIO(json.dumps(queue).encode()))
    assert comfy_client._comfy_queue_lists("http://127.0.0.1:8188") == lists
