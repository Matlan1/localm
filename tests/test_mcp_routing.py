# SPDX-License-Identifier: AGPL-3.0-or-later
"""The MCP server's chat and coder tools: a call that names no model and needs
something the default model does not provide is answered by an installed model
that has it, a named model is always used, and with --share-loaded-models a
model another localm instance on this machine already has loaded is used
through that instance instead of being loaded a second time.

Capability answers come from the real registry readers over a real registry
shape (a recorded projector on disk for the vision model)."""

from __future__ import annotations

import http.server
import json
import os
import threading
from unittest.mock import patch

import pytest

from localm import gpu_registry
from localm.inference import capability_routing as cr
from localm.plugins.mcpserver.server import EngineCache, MCPStdioServer, build_tools
from tests import _routing_fit as _rf

@pytest.fixture(autouse=True)
def _every_candidate_fits(monkeypatch):
    """Routing fit is not this file's subject: every candidate fits the GPU."""
    _rf.make_every_candidate_fit(monkeypatch)


_REAL_CONFIGURED_MODE = cr.configured_mode


@pytest.fixture(autouse=True)
def _autoswitch_auto(monkeypatch):
    """These tests exercise routing on tool and context needs, which only the
    ``auto`` family acts on."""
    monkeypatch.setattr(cr, "configured_mode", lambda: "auto")


class _Engine:
    def __init__(self, name, images=False):
        self.display_name = name
        self.loaded = True
        self.supports_images = images
        self.active_requests = 0
        self.unloading = False
        self.answered = 0

    def chat_stream(self, messages, **kw):
        from localm.inference.backends.base import (UnsupportedInputError,
                                                    messages_contain_image)
        if messages_contain_image(messages) and not self.supports_images:
            raise UnsupportedInputError("cannot accept image input")
        self.answered += 1
        yield f"reply-from-{self.display_name}"

    def unload(self):
        self.loaded = False


class _LazyEngine(_Engine):
    """Built unloaded, as a real Engine is: load() brings the model up, or
    raises when it cannot, and chat_stream loads it first when it is not
    loaded. Takes a grammar, as a GGUF engine does."""

    supports_grammar = True

    def __init__(self, name, images=False, fails_to_load=False):
        super().__init__(name, images=images)
        self.loaded = False
        self.fails_to_load = fails_to_load
        self.released = False

    def validate_grammar(self, grammar, lazy=False):
        pass

    def load(self):
        if self.fails_to_load:
            raise RuntimeError(f"{self.display_name} could not be loaded")
        self.loaded = True

    def chat_stream(self, messages, **kw):
        if not self.loaded:
            self.load()
        return super().chat_stream(messages, **kw)

    def context_capacity(self):
        return 32768 if self.loaded else None

    def unload(self):
        self.released = True
        self.loaded = False


@pytest.fixture
def reg(tmp_path, monkeypatch):
    for n in ("plain", "seer", "tooly"):
        (tmp_path / n).mkdir()
        (tmp_path / n / f"{n}.gguf").write_bytes(b"GGUF" + n.encode() * 8)
    proj = tmp_path / "seer" / "seer-mmproj.gguf"
    proj.write_bytes(b"GGUF")
    registry = {
        "plain": {"path": str(tmp_path / "plain" / "plain.gguf"), "source": "local",
                  "model_type": "llm", "tool_use": False},
        "seer": {"path": str(tmp_path / "seer" / "seer.gguf"), "source": "local",
                 "model_type": "llm", "mmproj": str(proj)},
        "tooly": {"path": str(tmp_path / "tooly" / "tooly.gguf"), "source": "local",
                  "model_type": "llm", "tool_use": True},
    }
    monkeypatch.setattr("localm.config.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
    img = tmp_path / "cat.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    return registry, img, tmp_path


def _add_seer2(reg, **extra):
    """A second vision model, seer2, with its own recorded projector."""
    registry, _, tmp_path = reg
    (tmp_path / "seer2").mkdir()
    (tmp_path / "seer2" / "seer2.gguf").write_bytes(b"GGUF" + b"seer2" * 8)
    proj = tmp_path / "seer2" / "seer2-mmproj.gguf"
    proj.write_bytes(b"GGUF")
    registry["seer2"] = {"path": str(tmp_path / "seer2" / "seer2.gguf"),
                         "source": "local", "model_type": "llm", "mmproj": str(proj),
                         **extra}


def _cache(lazy=False, **kw):
    made = {}
    kind = _LazyEngine if lazy else _Engine

    def factory(name):
        return made.setdefault(name, kind(name, images=(name == "seer")))

    cache = EngineCache("plain", engine_factory=factory, **kw)
    cache.made = made
    return cache


def _call(engines, tool, args):
    # build_tools probes a custom factory's engine for embedding support, which
    # would load the default model before the call under test.
    with patch("localm.plugins.mcpserver.server._backend_can_embed", return_value=True):
        server = MCPStdioServer(build_tools(engines, enable_images=False,
                                            enable_coder=False, enable_memory=False))
    with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
        resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                              "params": {"name": tool, "arguments": args}})
    return resp["result"]


class TestChatRouting:
    def test_an_image_without_a_named_model_is_read_by_the_vision_model(self, reg):
        _, img, _ = reg
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "what is this?", "images": [str(img)]})
        assert res["isError"] is False
        assert res["content"][0]["text"] == "reply-from-seer"
        assert "answered by seer" in res["content"][1]["text"]
        assert "reading images" in res["content"][1]["text"]

    def test_a_named_model_is_always_used(self, reg):
        _, img, _ = reg
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "what is this?", "images": [str(img)],
                                      "model": "plain"})
        assert "seer" not in engines.made
        assert res["isError"] is True

    def test_a_text_prompt_is_answered_by_the_default_model(self, reg):
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "hi"})
        assert res["content"] == [{"type": "text", "text": "reply-from-plain"}]

    @pytest.mark.parametrize("ref,why", [
        ("\\\\server\\share\\x.png", "UNC"),
        ("does-not-exist.png", "not found"),
        ("data:text/plain;base64,aGk=", "data:image"),
    ])
    def test_bad_images_are_refused_before_anything_loads(self, reg, ref, why):
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "x", "images": [ref]})
        assert res["isError"] is True
        assert why in res["content"][0]["text"]
        assert engines.made == {}

    def test_a_non_image_file_is_refused(self, reg):
        _, _, tmp = reg
        f = tmp / "notes.txt"
        f.write_text("hi")
        res = _call(_cache(), "chat", {"prompt": "x", "images": [str(f)]})
        assert res["isError"] is True

    def test_a_candidate_that_fails_to_load_is_not_kept_as_resident(self, reg):
        _, img, _ = reg
        _add_seer2(reg)
        loads = []

        class Counted(_LazyEngine):
            def load(self):
                loads.append(self.display_name)
                super().load()

        made = {}

        def factory(name):
            return made.setdefault(name, Counted(
                name, images=name.startswith("seer"), fails_to_load=(name == "seer")))
        engines = EngineCache("plain", engine_factory=factory)
        for _ in range(3):
            res = _call(engines, "chat", {"prompt": "what is this?", "images": [str(img)]})
            assert res["content"][0]["text"] == "reply-from-seer2"
        assert engines.resident == ["seer2"], "a model that failed to load is listed as resident"
        assert loads == ["seer", "seer2"], "the model that failed to load was loaded again"


class TestCoderRouting:
    def test_without_a_named_model_the_coder_gets_a_tool_capable_one(self, reg):
        engines = _cache()
        d = engines.route(None, [], required=("tool_use",), pinned=False)
        assert d.resolved == "tooly"

    def test_a_named_model_is_kept(self, reg):
        engines = _cache()
        d = engines.route("plain", [], required=("tool_use",), pinned=True)
        assert d.resolved == "plain"

    @staticmethod
    def _add_tooly2(reg):
        registry, _, tmp_path = reg
        (tmp_path / "tooly2").mkdir(exist_ok=True)
        (tmp_path / "tooly2" / "tooly2.gguf").write_bytes(b"GGUF" + b"tooly2" * 8)
        registry["tooly2"] = {"path": str(tmp_path / "tooly2" / "tooly2.gguf"),
                              "source": "local", "model_type": "llm", "tool_use": True}

    @staticmethod
    def _two_tool_models(reg, failing, exc):
        TestCoderRouting._add_tooly2(reg)
        made = {}

        def factory(name):
            if name in failing:
                raise exc(f"{name} is unavailable")
            return made.setdefault(name, _Engine(name))
        cache = EngineCache("plain", engine_factory=factory)
        cache.made = made
        return cache

    @staticmethod
    def _lazy_tool_models(reg, fails_to_load):
        """A cache over plain, tooly and tooly2 whose engines build unloaded;
        the ones named in *fails_to_load* build fine and fail on load()."""
        TestCoderRouting._add_tooly2(reg)
        made = {}

        def factory(name):
            return made.setdefault(
                name, _LazyEngine(name, fails_to_load=name in fails_to_load))
        cache = EngineCache("plain", engine_factory=factory)
        cache.made = made
        return cache

    @pytest.mark.parametrize("exc", [RuntimeError, ValueError])
    def test_a_candidate_that_fails_gives_way_to_the_next_one(self, reg, exc):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        d = TestCoderRouting._two_tool_models(reg, set(), exc)
        decision = d.route(None, [], required=("tool_use",), pinned=False)
        first, second = decision.candidates
        engines = TestCoderRouting._two_tool_models(reg, {first}, exc)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engine, name, got = coder_engine(engines, decision)
        assert name == second and engine is engines.made[second]
        assert got.routed and got.resolved == second, \
            "the decision names the candidate that is used, so the reply says so"

    @pytest.mark.parametrize("exc", [RuntimeError, ValueError])
    def test_when_every_candidate_fails_the_default_is_used(self, reg, exc):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = TestCoderRouting._two_tool_models(reg, {"tooly", "tooly2"}, exc)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engine, name, got = coder_engine(engines, decision)
        assert name == "plain" and not got.routed
        assert len(got.load_errors) == 2

    def test_a_candidate_that_fails_to_load_gives_way_to_the_next_one(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = TestCoderRouting._lazy_tool_models(reg, {"tooly"})
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        assert decision.candidates == ("tooly", "tooly2")
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engine, name, got = coder_engine(engines, decision)
        assert name == "tooly2" and engine is engines.made["tooly2"]
        assert engine.loaded, "the engine is loaded before the task gets it"
        assert got.routed and got.resolved == "tooly2"
        assert engines.resident == ["tooly2"], "a model that failed to load is not resident"
        assert engines.made["tooly"].released

    def test_when_every_candidate_fails_to_load_the_default_is_used(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = TestCoderRouting._lazy_tool_models(reg, {"tooly", "tooly2"})
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engine, name, got = coder_engine(engines, decision)
        assert name == "plain" and engine.loaded and not got.routed
        assert [e.split(":")[0] for e in got.load_errors] == ["tooly", "tooly2"]
        assert "could not be loaded" in got.load_errors[0]
        assert engines.resident == ["plain"]

    def test_a_fallback_names_what_the_candidate_that_answers_lacks(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        _add_seer2(reg, tool_use=True)
        made = {}

        def factory(name):
            return made.setdefault(name, _LazyEngine(
                name, images=name.startswith("seer"), fails_to_load=(name == "seer2")))
        engines = EngineCache("plain", engine_factory=factory)
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        messages = [{"role": "user", "content": [image, {"type": "text", "text": "hi"}]}]
        decision = engines.route(None, messages, required=("tool_use", "reasoning"))
        assert decision.candidates == ("seer2", "seer")
        assert decision.unmet == ("reasoning",)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engine, name, got = coder_engine(engines, decision)
        assert name == "seer" and got.resolved == "seer"
        assert got.unmet == ("reasoning", "tool_use"), \
            "unmet names what the model that answers lacks, not what the first candidate lacked"

    def test_the_default_failing_to_load_fails_the_call(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = TestCoderRouting._lazy_tool_models(reg, {"plain"})
        decision = engines.route("plain", [], required=("tool_use",), pinned=True)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None), \
                pytest.raises(RuntimeError, match="plain could not be loaded"):
            coder_engine(engines, decision)
        assert engines.resident == []


class TestUnderTheDefaultAutoswitch:
    """With model_autoswitch unset the setting reads as its default, ``image``:
    the MCP tools honour it like every other surface, so a tool or context need
    does not move an unnamed request and an image the default cannot read still
    does."""

    @pytest.fixture(autouse=True)
    def _real_default(self, monkeypatch, coder_project):
        monkeypatch.setattr(cr, "configured_mode", _REAL_CONFIGURED_MODE)
        assert cr.configured_mode() == "image"

    def test_a_coder_task_needing_tool_calls_stays_on_the_default_model(self, reg):
        engines = _cache()
        d = engines.route(None, [], required=("tool_use",), pinned=False)
        assert d.resolved == "plain" and not d.routed and d.policy == "image"

    def test_a_long_coder_task_stays_on_the_default_model(self, reg, coder_project):
        TestCoderTaskRuns._small_default(reg)
        engines = _cache(lazy=True)
        task = "Review the parser as this log shows. " + "trace line " * 2400
        res = _run_coder_task(engines, coder_project, task=task)
        text = res["content"][0]["text"]
        assert list(engines.made) == ["plain"]
        assert res["isError"] is False, text
        assert "reply-from-plain" in text and "answered by" not in text

    def test_an_image_the_default_cannot_read_still_moves_the_request(self, reg):
        _, img, _ = reg
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "what is this?", "images": [str(img)]})
        assert res["content"][0]["text"] == "reply-from-seer"
        assert "answered by seer" in res["content"][1]["text"]


class TestAFailedLoadIsNotRetriedByRouting:
    """A routing candidate whose load failed is left out of later routes,
    whichever tool routes; a model asked for by name is still loaded."""

    @staticmethod
    def _crashing(reg, fails_to_load):
        TestCoderRouting._add_tooly2(reg)
        loads = []

        class Counted(_LazyEngine):
            def load(self):
                loads.append(self.display_name)
                super().load()

        made = {}

        def factory(name):
            return made.setdefault(name, Counted(
                name, fails_to_load=name in fails_to_load))
        cache = EngineCache("plain", engine_factory=factory)
        cache.made = made
        cache.loads = loads
        return cache

    @staticmethod
    def _coder(engines):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            return coder_engine(engines, decision)

    def test_the_next_route_leaves_out_the_model_that_failed_to_load(self, reg):
        engines = self._crashing(reg, {"tooly"})
        first = engines.route(None, [], required=("tool_use",), pinned=False)
        assert first.candidates == ("tooly", "tooly2")
        self._coder(engines)
        again = engines.route(None, [], required=("tool_use",), pinned=False)
        assert again.candidates == ("tooly2",)
        assert [s.model for s in again.skipped] == ["tooly"]
        assert "tooly was skipped because its last load failed" in again.describe()

    def test_a_task_after_a_failed_load_does_not_attempt_it_again(self, reg):
        engines = self._crashing(reg, {"tooly"})
        self._coder(engines)
        self._coder(engines)
        assert engines.loads.count("tooly") == 1, engines.loads

    def test_when_every_capable_model_failed_the_note_says_why_none_answered(self, reg):
        from localm.plugins.mcpserver.tools.chat import routing_note
        engines = self._crashing(reg, {"tooly", "tooly2"})
        self._coder(engines)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        assert decision.candidates == () and decision.routed is False
        note = routing_note(decision)
        assert note is not None
        assert "tooly was skipped because its last load failed" in note
        assert "tooly2 was skipped because its last load failed" in note

    def test_a_model_asked_for_by_name_is_still_loaded(self, reg):
        engines = self._crashing(reg, {"tooly"})
        self._coder(engines)
        assert engines.loads.count("tooly") == 1
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None), \
                pytest.raises(RuntimeError, match="tooly could not be loaded"):
            engines.get_loaded("tooly")
        assert engines.loads.count("tooly") == 2

    def test_a_successful_load_of_that_model_puts_it_back_in_the_routes(self, reg):
        engines = self._crashing(reg, {"tooly"})
        self._coder(engines)
        engines.made["tooly"].fails_to_load = False
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            engines.get_loaded("tooly")
        again = engines.route(None, [], required=("tool_use",), pinned=False)
        assert "tooly" in again.candidates and again.skipped == ()

    def test_a_pinned_route_ignores_the_latch(self, reg):
        engines = self._crashing(reg, {"tooly"})
        self._coder(engines)
        pinned = engines.route("tooly", [], required=("tool_use",), pinned=True)
        assert pinned.resolved == "tooly" and pinned.skipped == ()

    def test_a_copy_another_instance_serves_is_not_left_out(self, reg):
        from localm.plugins.mcpserver.tools.chat import answer_with
        engines = self._crashing(reg, {"tooly"})
        self._coder(engines)
        assert engines.routing_latch().failure("tooly") is not None
        peer_copy = _Engine("tooly")
        engines.share_loaded = True
        engines._peers["tooly"] = peer_copy
        with patch.object(EngineCache, "_peer_still_answers", lambda self, name: True), \
                patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            decision = engines.route(None, [], required=("tool_use",), pinned=False)
            assert decision.resolved == "tooly" and decision.skipped == ()
            result, answered = answer_with(
                engines, decision, lambda engine, name: (name, engine))
        assert result == ("tooly", peer_copy), "the peer's copy did not answer"
        assert answered.resolved == "tooly"
        assert engines.loads.count("tooly") == 1, "the model was loaded here again"

    def test_a_candidate_that_fails_to_answer_is_not_said_to_have_failed_to_load(
            self, reg):
        from localm.plugins.mcpserver.tools.chat import answer_with, routing_note
        engines = self._crashing(reg, set())
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        assert decision.routed and decision.candidates

        def run(engine, name):
            if name != decision.current:
                raise RuntimeError("generation exploded")
            return "plain answered"

        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            result, answered = answer_with(engines, decision, run)
        assert result == "plain answered"
        note = routing_note(answered)
        assert note is not None and "generation exploded" in note
        assert "could be loaded" not in note


class TestAFailureRecordedAfterTheRouteIsSeenBeforeTheLoad:
    """A routing candidate whose load failure is recorded between route() and
    its load (by another request) is not loaded or made room for; the model
    the request would otherwise use, and a copy already loaded, still are."""

    @staticmethod
    def _engines(reg):
        engines = TestAFailedLoadIsNotRetriedByRouting._crashing(reg, set())
        engines.made_room = []
        return engines

    @staticmethod
    def _fail_later(engines, *names):
        latch = engines.routing_latch()
        for name in names:
            latch.record_failure(name, f"{name} crashed in another request")

    @staticmethod
    def _room(engines):
        return patch.object(EngineCache, "_make_room_for",
                            lambda self, name: engines.made_room.append(name))

    def test_the_coder_moves_on_without_loading_or_evicting_for_it(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = self._engines(reg)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        assert decision.candidates == ("tooly", "tooly2")
        self._fail_later(engines, "tooly")
        with self._room(engines):
            engine, name, answered = coder_engine(engines, decision)
        assert name == "tooly2" and engine is engines.made["tooly2"]
        assert "tooly" not in engines.loads, engines.loads
        assert "tooly" not in engines.made_room, (
            "room was made for a model the latch refused")
        assert [s.model for s in answered.skipped] == ["tooly"]
        assert "tooly was skipped because its last load failed" in answered.describe()

    def test_the_coder_says_why_when_it_falls_back_to_the_default(self, reg):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = self._engines(reg)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        self._fail_later(engines, "tooly", "tooly2")
        with self._room(engines):
            engine, name, answered = coder_engine(engines, decision)
        assert name == decision.current
        assert sorted(s.model for s in answered.skipped) == ["tooly", "tooly2"]
        assert engines.loads == [decision.current]

    def test_chat_moves_on_without_loading_it(self, reg):
        from localm.plugins.mcpserver.tools.chat import answer_with, routing_note
        engines = self._engines(reg)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        self._fail_later(engines, "tooly")
        with self._room(engines):
            result, answered = answer_with(
                engines, decision, lambda engine, name: name)
        assert result == "tooly2"
        assert "tooly" not in engines.loads and "tooly" not in engines.made_room
        note = routing_note(answered)
        assert note is not None and "tooly was skipped because its last load failed" in note

    def test_the_model_the_request_would_otherwise_use_is_still_loaded(self, reg):
        from localm.plugins.mcpserver.tools.chat import answer_with
        engines = self._engines(reg)
        decision = engines.route(None, [], required=("tool_use",), pinned=False)
        self._fail_later(engines, "tooly", "tooly2", decision.current)
        with self._room(engines):
            result, _ = answer_with(engines, decision, lambda engine, name: name)
        assert result == decision.current
        assert engines.loads == [decision.current]

    def test_a_copy_already_loaded_here_is_used(self, reg):
        engines = self._engines(reg)
        with self._room(engines):
            loaded = engines.get_loaded("tooly")
        self._fail_later(engines, "tooly")
        with self._room(engines):
            again = engines.get_loaded_chat("tooly", skip_if_latched=True)
        assert again is loaded and engines.loads == ["tooly"]

    def test_the_refusal_names_the_latched_failure(self, reg):
        from localm.plugins.mcpserver.server import ModelLoadSkipped
        engines = self._engines(reg)
        self._fail_later(engines, "tooly")
        with self._room(engines), pytest.raises(ModelLoadSkipped) as caught:
            engines.get_loaded_chat("tooly", skip_if_latched=True)
        assert caught.value.skipped.model == "tooly"
        assert "tooly was skipped because its last load failed" in str(caught.value)
        assert engines.loads == [] and engines.made_room == []

    def test_without_the_flag_a_latched_model_is_loaded(self, reg):
        engines = self._engines(reg)
        self._fail_later(engines, "tooly")
        with self._room(engines):
            engines.get_loaded_chat("tooly")
        assert engines.loads == ["tooly"]


class TestPullModel:
    def test_a_pulled_model_that_fails_to_load_is_not_kept_as_resident(self, reg):
        made = {}
        engines = EngineCache("plain", engine_factory=lambda n: made.setdefault(
            n, _LazyEngine(n, fails_to_load=True)))
        with patch("localm.model_manager.pull.pull_model", return_value=True), \
             patch("localm.model_manager.model_scan.load_check", return_value=(None, None)):
            res = _call(engines, "pull_model",
                        {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "tooly"})
        assert engines.resident == [], "a model that failed to load is listed as resident"
        assert made["tooly"].released
        assert res["isError"] is True
        assert "loading it failed: tooly could not be loaded" in res["content"][0]["text"]

    def test_a_pulled_model_is_loaded(self, reg):
        engines = _cache(lazy=True)
        with patch("localm.model_manager.pull.pull_model", return_value=True), \
             patch("localm.model_manager.model_scan.load_check", return_value=(None, None)):
            res = _call(engines, "pull_model",
                        {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "tooly"})
        assert engines.made["tooly"].loaded and engines.resident == ["tooly"]
        assert res["isError"] is False
        assert "loaded 'tooly' - ready to use" in res["content"][0]["text"]


@pytest.fixture
def coder_project(tmp_path, monkeypatch):
    """A project directory for run_coder_task, with the coder plugin active and
    an isolated data dir."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr("localm.plugins.engine.PluginManager.is_active",
                        lambda self, name: True)
    project = tmp_path / "proj"
    project.mkdir()
    (project / "a.py").write_text("x = 1\n", encoding="utf-8")
    return project


def _run_coder_task(engines, project, **args):
    """The run_coder_task tool's result for *args* in *project*."""
    with patch("localm.plugins.mcpserver.server._backend_can_embed", return_value=True):
        server = MCPStdioServer(build_tools(engines, enable_images=False,
                                            enable_memory=False))
    call = {"task": "do the thing", "cwd": str(project), **args}
    with patch.object(EngineCache, "_make_room_for", lambda self, name: None), \
            patch("localm.plugins.coder.agent.ProjectMap") as project_map, \
            patch("localm.plugins.coder.agent.make_audit_log"), \
            patch("localm.plugins.coder.agent.load_memory", return_value=""):
        project_map.build.return_value.file_count.return_value = 0
        resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                              "params": {"name": "run_coder_task", "arguments": call}})
    return resp["result"]


class TestCoderTaskRuns:
    def test_an_engine_evicted_before_the_run_pins_it_refuses_to_start(
            self, reg, coder_project, monkeypatch):
        """The embedder's evictor unloads the chosen engine between
        coder_engine() and the run's pin: the task refuses to start, nothing
        stays pinned and the evicted engine never answers."""
        import localm.plugins.mcpserver.tools.media_coder as mc
        monkeypatch.setattr("localm.vram._vram_free_reading",
                            lambda: (None, False, None))
        engines = _cache()
        real = mc.coder_engine
        chosen = []

        def _evicted_after_choice(cache, decision):
            got = real(cache, decision)
            chosen.append(got[0])
            assert cache.evict_for_embedder(5.0) == "unloaded"
            return got

        monkeypatch.setattr(mc, "coder_engine", _evicted_after_choice)
        res = _run_coder_task(engines, coder_project)
        text = res["content"][0]["text"]
        assert res["isError"] is True, text
        assert "coder task failed to start" in text and "unloaded to free VRAM" in text
        (engine,) = chosen
        assert engine.unloading is True and engine.active_requests == 0
        assert engine.answered == 0

    def test_a_candidate_that_fails_to_load_is_skipped_for_the_run(
            self, reg, coder_project):
        engines = TestCoderRouting._lazy_tool_models(reg, {"tooly"})
        res = _run_coder_task(engines, coder_project)
        text = res["content"][0]["text"]
        assert res["isError"] is False, text
        assert "reply-from-tooly2" in text
        assert "[answered by tooly2: plain lacks structured tool calls]" in text

    @staticmethod
    def _small_default(reg):
        """plain emits tool calls but was trained on 4096 tokens; tooly was
        trained on 131072."""
        registry, _, _ = reg
        registry["plain"].update(tool_use=True, context_length=4096)
        registry["tooly"]["context_length"] = 131072

    def test_a_task_longer_than_the_default_models_window_goes_to_a_roomier_one(
            self, reg, coder_project):
        TestCoderTaskRuns._small_default(reg)
        engines = _cache(lazy=True)
        task = "Review the parser as this log shows. " + "trace line " * 2400
        res = _run_coder_task(engines, coder_project, task=task)
        text = res["content"][0]["text"]
        assert "tooly" in engines.made and "plain" not in engines.made, \
            "the task was run on the model whose window is too small for it"
        assert res["isError"] is False, text
        assert "reply-from-tooly" in text
        assert "[answered by tooly: plain lacks a longer conversation]" in text

    def test_a_task_moved_to_a_model_without_tool_calls_says_so(self, reg, coder_project):
        registry, _, tmp_path = reg
        TestCoderTaskRuns._small_default(reg)
        del registry["tooly"]["context_length"]
        (tmp_path / "roomy").mkdir()
        (tmp_path / "roomy" / "roomy.gguf").write_bytes(b"GGUF" + b"roomy" * 8)
        registry["roomy"] = {"path": str(tmp_path / "roomy" / "roomy.gguf"),
                             "source": "local", "model_type": "llm",
                             "context_length": 131072}
        engines = _cache(lazy=True)
        task = "Refactor the parser as this log shows. " + "trace line " * 2400
        res = _run_coder_task(engines, coder_project, task=task)
        text = res["content"][0]["text"]
        assert list(engines.made) == ["roomy"]
        assert ("[answered by roomy: plain lacks a longer conversation; "
                "roomy lacks structured tool calls]") in text

    def test_a_load_that_outlasts_the_budget_ends_the_call_once_it_finishes(
            self, reg, coder_project):
        import time

        class Slow(_LazyEngine):
            def load(self):
                time.sleep(0.8)
                super().load()
        made = {}
        engines = EngineCache("plain", engine_factory=lambda n: made.setdefault(n, Slow(n)))
        res = _run_coder_task(engines, coder_project, model="plain", timeout_seconds=0.5)
        assert made["plain"].loaded and engines.resident == ["plain"], \
            "the call returned while the load was still running"
        assert made["plain"].active_requests == 0
        assert res["isError"] is True
        assert "timed out after 0.5s before it could start" in res["content"][0]["text"]
        again = _run_coder_task(engines, coder_project, model="plain")
        assert again["isError"] is False, again["content"][0]["text"]

    def test_a_short_task_stays_on_the_default_model(self, reg, coder_project):
        TestCoderTaskRuns._small_default(reg)
        engines = _cache(lazy=True)
        res = _run_coder_task(engines, coder_project)
        text = res["content"][0]["text"]
        assert list(engines.made) == ["plain"]
        assert res["isError"] is False, text
        assert "reply-from-plain" in text and "answered by" not in text


# --------------------------------------------------------------------------- #
#  --share-loaded-models                                                       #
# --------------------------------------------------------------------------- #

class _Peer:
    """A real HTTP server standing in for another localm instance with a
    model loaded: GET /v1/models, GET /api/session (in privacy mode) and POST
    /v1/chat/completions, streamed or not, with no API key (open mode),
    listening on *host*. *replies* are its
    answers in order, the last one repeating. Every POST after the first
    *answers* fails as *then*: "drop" closes the connection without a
    response, a number answers with that HTTP status."""

    def __init__(self, replies=("reply-from-peer",), answers=None, then="drop",
                 host="127.0.0.1", port=0):
        outer = self
        self.bodies = []
        self.auth = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, content_type, data):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer.auth.append(self.headers.get("Authorization"))
                self._send(200, "application/json",
                           b'{"object": "list", "data": [], '
                           b'"session_mode": "privacy"}')

            def do_POST(self):
                outer.auth.append(self.headers.get("Authorization"))
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n))
                outer.bodies.append(body)
                if answers is not None and len(outer.bodies) > answers:
                    if then == "drop":
                        self.close_connection = True
                        return
                    self._send(then, "application/json",
                               json.dumps({"detail": f"peer failure {then}"}).encode())
                    return
                reply = replies[min(len(outer.bodies), len(replies)) - 1]
                if body.get("stream"):
                    chunk = {"model": body["model"],
                             "choices": [{"delta": {"content": reply}}]}
                    data = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                    self._send(200, "text/event-stream", data)
                else:
                    message = {"role": "assistant", "content": reply}
                    data = json.dumps({"model": body["model"],
                                       "choices": [{"message": message}]}).encode()
                    self._send(200, "application/json", data)

        self.srv = http.server.ThreadingHTTPServer((host, port), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def _live_peer(instance_id, port, host, plain):
    """A running instance as ``gpu_registry.list_gpu_peers`` reports it, with
    plain's model file loaded."""
    return {"instance_id": instance_id, "pid": os.getpid() + 1, "port": port,
            "host": host, "scheme": "http", "model": "their-plain",
            "vram_estimate_bytes": None, "gpu_index": 0,
            "models": [{"name": "their-plain", "path": plain,
                        "size": os.path.getsize(plain), "sha256": None}]}


def _advertise(reg, tmp_path, monkeypatch, p, *, instance_id="other", host="127.0.0.1"):
    """A running instance *instance_id* at *host* and *p*'s port, with plain's
    model file loaded."""
    registry, _, _ = reg
    plain = os.path.realpath(registry["plain"]["path"])
    peers = [_live_peer(instance_id, p.port, host, plain)]
    monkeypatch.setattr(gpu_registry, "list_gpu_peers", lambda **kw: list(peers))


@pytest.fixture
def peer(reg, tmp_path, monkeypatch):
    p = _Peer()
    _advertise(reg, tmp_path, monkeypatch, p)
    return p


class TestShareLoadedModels:
    def test_the_peers_copy_answers_and_nothing_loads_here(self, peer):
        engines = _cache(share_loaded=True)
        res = _call(engines, "chat", {"prompt": "hi"})
        assert res["content"][0]["text"] == "reply-from-peer"
        assert engines.made == {}, "no second copy loaded"
        assert peer.bodies[-1]["model"] == "their-plain"

    def test_without_the_flag_it_loads_here(self, peer):
        engines = _cache()
        res = _call(engines, "chat", {"prompt": "hi"})
        assert res["content"][0]["text"] == "reply-from-plain"
        assert peer.bodies == []

    def test_a_peer_that_stops_answering_is_replaced_by_a_local_load(self, peer):
        engines = _cache(share_loaded=True)
        _call(engines, "chat", {"prompt": "hi"})
        peer.srv.shutdown()
        peer.srv.server_close()
        res = _call(engines, "chat", {"prompt": "again"})
        assert res["content"][0]["text"] == "reply-from-plain"
        assert "plain" in engines.made

    def test_a_peer_that_fails_the_request_itself_is_replaced_by_a_local_load(
            self, reg, tmp_path, monkeypatch):
        p = _Peer(answers=0, then="drop")
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        res = _call(engines, "chat", {"prompt": "hi"})
        assert len(p.bodies) == 1, "the request went to the peer first"
        assert res["content"][0]["text"] == "reply-from-plain"
        assert engines.made["plain"].loaded and engines.resident == ["plain"]
        assert engines.get_chat("plain") is engines.made["plain"]

    def test_a_local_load_that_fails_after_the_peer_failed_leaves_nothing_resident(
            self, reg, tmp_path, monkeypatch):
        p = _Peer(answers=0, then="drop")
        _advertise(reg, tmp_path, monkeypatch, p)
        made = {}
        engines = EngineCache("plain", share_loaded=True, engine_factory=lambda n: made.setdefault(
            n, _LazyEngine(n, fails_to_load=True)))
        res = _call(engines, "chat", {"prompt": "hi"})
        assert engines.resident == [], "a model that failed to load is listed as resident"
        assert res["isError"] is True
        assert "plain could not be loaded" in res["content"][0]["text"]

    def test_a_copy_loaded_here_in_place_of_a_peer_is_loaded_and_pinned(self, peer):
        engines = _cache(lazy=True, share_loaded=True)
        peer_engine = engines.get_chat("plain")
        assert engines.is_peer(peer_engine)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            local = engines.load_here_instead_of("plain", peer_engine)
        assert local.loaded and local.active_requests == 1
        assert not engines.is_peer(peer_engine) and engines.resident == ["plain"]


def _tool_call(name, **args):
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


class TestCoderTaskOnAPeer:
    def test_a_peer_that_stopped_answering_is_not_handed_to_the_next_task(self, peer):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = _cache(lazy=True, share_loaded=True)
        decision = engines.route("plain", [], required=("tool_use",), pinned=True)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            first, _, _ = coder_engine(engines, decision)
            assert engines.is_peer(first)
            peer.srv.shutdown()
            peer.srv.server_close()
            second, name, _ = coder_engine(engines, decision)
        assert not engines.is_peer(second), "the instance that stopped answering was used again"
        assert name == "plain" and second is engines.made["plain"] and second.loaded
        assert not engines.is_peer(first)

    def test_a_peer_that_still_answers_is_kept(self, peer):
        from localm.plugins.mcpserver.tools.media_coder import coder_engine
        engines = _cache(lazy=True, share_loaded=True)
        decision = engines.route("plain", [], required=("tool_use",), pinned=True)
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            first, _, _ = coder_engine(engines, decision)
            second, _, _ = coder_engine(engines, decision)
        assert second is first and engines.is_peer(second)
        assert engines.made == {}

    @pytest.mark.parametrize("then", ["drop", 401])
    def test_a_task_moves_to_a_copy_loaded_here_when_the_peer_fails_mid_run(
            self, reg, tmp_path, monkeypatch, coder_project, then):
        p = _Peer(replies=[_tool_call("read_file", path="a.py")], answers=1, then=then)
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        res = _run_coder_task(engines, coder_project, model="plain")
        text = res["content"][0]["text"]
        assert res["isError"] is False, text
        assert "reply-from-plain" in text
        assert len(p.bodies) == 2, "one answer from the peer, then the call that failed there"
        local = engines.made["plain"]
        assert local.answered >= 1
        assert local.active_requests == 0, "the copy loaded here is unpinned when the run ends"
        assert engines.resident == ["plain"]

    def test_an_error_the_peer_answers_with_does_not_load_a_copy_here(
            self, reg, tmp_path, monkeypatch, coder_project):
        p = _Peer(answers=0, then=503)
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        res = _run_coder_task(engines, coder_project, model="plain")
        assert engines.made == {}, "an answer from a live peer is not a reason to load here"
        assert res["isError"] is True
        assert "peer failure 503" in res["content"][0]["text"]

    @pytest.mark.parametrize("stop", ["cancel", "release"])
    def test_nothing_is_loaded_here_once_the_run_is_over(
            self, reg, tmp_path, monkeypatch, stop):
        import requests

        from localm.plugins.coder.backends.http import HTTPBackend
        from localm.plugins.mcpserver.tools.media_coder import PeerCoderBackend
        p = _Peer(answers=0, then="drop")
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        peer_engine = engines.get_chat("plain")
        assert engines.is_peer(peer_engine)
        backend = PeerCoderBackend(engines, "plain", peer_engine, HTTPBackend(
            peer_engine._base, model="their-plain", localm_server=True))
        getattr(backend, stop)()
        with pytest.raises(requests.ConnectionError):
            backend.chat([{"role": "user", "content": "hi"}])
        assert engines.made == {} and backend.local_engine is None

    def test_a_sub_agent_cannot_point_this_installs_key_at_the_peer(
            self, reg, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from localm.plugins.coder.backends.http import HTTPBackend
        from localm.plugins.coder.tools import agents
        from localm.plugins.mcpserver.tools.media_coder import PeerCoderBackend
        p = _Peer()
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        peer_engine = engines.get_chat("plain")
        backend = PeerCoderBackend(engines, "plain", peer_engine, HTTPBackend(
            peer_engine._base, model="their-plain", localm_server=True))
        built = []

        def make_localm_backend(model, port=8642, **kw):
            built.append((model, port))
            raise RuntimeError("no backend is built in this test")
        monkeypatch.setattr("localm.plugins.coder.backends.http.make_localm_backend",
                            make_localm_backend)
        try:
            child, result = agents._prepare_child(
                tmp_path, "task", "child", None, "other-model", 5, None,
                SimpleNamespace(backend=backend), confirm_handler=None, tool="spawn_agent")
        except Exception as e:
            child, result = None, e
        assert built == [], "a backend carrying this install's key was aimed at the peer's port"
        assert child is None and "not available" in result.output

    def test_a_stream_that_cannot_reach_the_peer_is_answered_here(
            self, reg, tmp_path, monkeypatch):
        from localm.plugins.coder.backends.http import HTTPBackend
        from localm.plugins.mcpserver.tools.media_coder import PeerCoderBackend
        p = _Peer(answers=0, then="drop")
        _advertise(reg, tmp_path, monkeypatch, p)
        engines = _cache(lazy=True, share_loaded=True)
        peer_engine = engines.get_chat("plain")
        backend = PeerCoderBackend(engines, "plain", peer_engine, HTTPBackend(
            peer_engine._base, model="their-plain", localm_server=True))
        with patch.object(EngineCache, "_make_room_for", lambda self, name: None):
            pieces = list(backend.chat_stream([{"role": "user", "content": "hi"}]))
        assert pieces == ["reply-from-plain"]
        assert backend.local_engine is engines.made["plain"]
        assert backend.local_engine.active_requests == 1
        backend.release()
        assert backend.local_engine.active_requests == 0
        assert not engines.is_peer(peer_engine)


def _claimed_as_this_install(reg, tmp_path, monkeypatch, advertised_port, served_port,
                             advertised_host="127.0.0.1"):
    """A running-instance lookup naming this install's instance "mine" at
    *advertised_host*:*advertised_port* while this install's own instance file
    says it serves 127.0.0.1:*served_port*. The owner key is OWNER-KEY."""
    registry, _, _ = reg
    plain = os.path.realpath(registry["plain"]["path"])
    peers = [_live_peer("mine", advertised_port, advertised_host, plain)]
    monkeypatch.setattr(gpu_registry, "list_gpu_peers", lambda **kw: list(peers))
    monkeypatch.setattr("localm.instances.list_entries", lambda home: [
        {"instance_id": "mine", "port": served_port, "host": "127.0.0.1",
         "scheme": "http", "token": "instance-token"}])
    monkeypatch.setattr("localm.auth.get_api_key", lambda: "OWNER-KEY")


class TestThisInstallsCredential:
    def test_it_never_reaches_a_port_this_install_does_not_serve(
            self, reg, tmp_path, monkeypatch):
        genuine, forged = _Peer(), _Peer()
        _claimed_as_this_install(reg, tmp_path, monkeypatch,
                                 advertised_port=forged.port, served_port=genuine.port)
        engines = _cache(share_loaded=True)
        res = _call(engines, "chat", {"prompt": "hi"})
        assert forged.auth == [], "nothing, credential or not, is sent to the claimed port"
        assert genuine.auth == []
        assert res["content"][0]["text"] == "reply-from-plain"
        assert "plain" in engines.made

    def test_this_installs_own_instance_is_used_with_its_credential(
            self, reg, tmp_path, monkeypatch):
        genuine = _Peer()
        _claimed_as_this_install(reg, tmp_path, monkeypatch,
                                 advertised_port=genuine.port, served_port=genuine.port)
        engines = _cache(share_loaded=True)
        res = _call(engines, "chat", {"prompt": "hi"})
        assert res["content"][0]["text"] == "reply-from-peer"
        assert genuine.auth and set(genuine.auth) == {"Bearer OWNER-KEY"}
        assert engines.made == {}

    def test_it_never_reaches_another_loopback_host_at_this_installs_port(
            self, reg, tmp_path, monkeypatch):
        genuine = _Peer()
        try:
            forged = _Peer(host="127.0.0.2", port=genuine.port)
        except OSError as e:
            pytest.skip(f"cannot listen on 127.0.0.2 on this machine: {e}")
        _claimed_as_this_install(reg, tmp_path, monkeypatch,
                                 advertised_port=genuine.port, served_port=genuine.port,
                                 advertised_host="127.0.0.2")
        engines = _cache(share_loaded=True)
        res = _call(engines, "chat", {"prompt": "hi"})
        assert forged.auth == [], \
            "a request went to the host the machine-wide entry claimed, not the instance file's"
        assert genuine.auth and set(genuine.auth) == {"Bearer OWNER-KEY"}
        assert res["content"][0]["text"] == "reply-from-peer"
        assert engines.made == {}

