# SPDX-License-Identifier: AGPL-3.0-or-later
"""Autonomous model-capability routing, and the one rule it must never break.

THE BINDING CONSTRAINT: a model the user named EXPLICITLY is never swapped for
another. Everything else here is a convenience; that is a correctness property,
so its tests assert on the model that ACTUALLY ANSWERED rather than on a status
code. A 200 says the request worked, not that it worked on the right model, and
a test that only checked the code would pass while the server quietly answered
from somewhere else.

Routing runs against the REAL detectors reading a REAL registry shape, not a
mocked capability oracle: the capability values here are the same keys
registration writes.
"""

import asyncio
import json
import unittest

import pytest
from fastapi.testclient import TestClient

import localm.inference.http_server as hs
from localm.inference import capability_routing as cr
from tests import _routing_fit as _rf

@pytest.fixture(autouse=True)
def _every_candidate_fits(monkeypatch):
    """Routing fit is not this file's subject: every candidate fits the GPU."""
    _rf.make_every_candidate_fit(monkeypatch)



_REAL_CONFIGURED_MODE = cr.configured_mode


@pytest.fixture(autouse=True)
def _autoswitch_auto(monkeypatch):
    """These tests exercise routing on tool and context needs, which only the
    ``auto`` family acts on; the shipped default (``image``) is covered by the
    tests that name it."""
    monkeypatch.setattr(cr, "configured_mode", lambda: "auto")


def _reg(**entries):
    """A registry in the shape registration actually writes.

    ``tool_use``/``context_length`` present = confirmed at registration; absent =
    nobody has looked. Both states appear below on purpose: a fixture that could
    only produce confirmed values could not catch an unknown being treated as a
    confirmed no."""
    out = {}
    for name, spec in entries.items():
        entry = {"path": f"Z:/models/{name}.gguf", "source": "local",
                 "model_type": "llm"}
        entry.update(spec)
        out[name] = entry
    return out


TOOLS_ONLY = _reg(
    plain={"tool_use": False, "context_length": 8192},
    tooly={"tool_use": True, "context_length": 32768},
)


# --------------------------------------------------------------------------- #
#  plan_route: the decision itself                                             #
# --------------------------------------------------------------------------- #

class TestPlanRoute:
    def test_routes_an_unpinned_request_to_a_capable_model(self):
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=TOOLS_ONLY)
        assert d.resolved == "tooly"
        assert d.routed is True
        assert d.gaps == {"tool_use": False}

    def test_NEVER_moves_an_explicitly_pinned_model(self):
        """The binding constraint, at the planner. A capable alternative exists
        and is deliberately NOT chosen."""
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=True, reg=TOOLS_ONLY)
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.gaps == {"tool_use": False}      # still REPORTED, never acted on

    def test_no_gap_leaves_the_model_alone(self):
        d = _rf.plan_route("tooly", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=TOOLS_ONLY)
        assert d.resolved == "tooly"
        assert d.routed is False
        assert d.has_gap is False

    def test_no_needs_does_nothing(self):
        d = _rf.plan_route("plain", cr.CapabilityNeeds(), pinned=False,
                          reg=TOOLS_ONLY)
        assert d.resolved == "plain"
        assert d.has_gap is False

    def test_unmet_when_no_installed_model_qualifies(self):
        """The honest fallback: routing that found nowhere better says so."""
        reg = _reg(a={"tool_use": False}, b={"tool_use": False})
        d = _rf.plan_route("a", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.resolved == "a"
        assert d.routed is False
        assert d.unmet == ("tool_use",)

    def test_an_unknown_model_is_not_a_routing_target(self):
        """Positive membership only: a model nobody has inspected must not
        receive a request on the strength of an absent key."""
        reg = _reg(current={"tool_use": False}, unmeasured={})
        d = _rf.plan_route("current",
                          cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.resolved == "current"
        assert d.unmet == ("tool_use",)

    def test_an_unknown_capability_never_moves_an_unpinned_request(self):
        """An unmeasured current model is not a gap: only a confirmed absence
        routes. A confirmed-capable model is installed and resident, so every
        incentive to swap is present."""
        reg = _reg(unmeasured={}, tooly={"tool_use": True})
        d = _rf.plan_route("unmeasured",
                          cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, resident=["tooly"], reg=reg)
        assert d.resolved == "unmeasured"
        assert d.routed is False
        assert d.has_gap is False
        assert d.describe() == "no capability gap"

    def test_a_pinned_request_still_reports_an_unknown_as_none(self):
        """A pinned model keeps the suggestion surface: the unknown is recorded
        as None, never False - it is not a model known to lack tools."""
        reg = _reg(unmeasured={}, tooly={"tool_use": True})
        d = _rf.plan_route("unmeasured",
                          cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=True, reg=reg)
        assert d.resolved == "unmeasured"
        assert d.routed is False
        assert d.gaps == {"tool_use": None}
        assert d.gaps["tool_use"] is not False
        assert "unknown" in d.describe()

    def test_an_unknown_vision_capability_still_routes(self, monkeypatch):
        """Vision is needed to answer at all, so an unconfirmed model does not
        keep an image request. "unmeasured" sits on an unreachable path (vision
        unknown); "seer" resolves a projector (vision confirmed)."""
        monkeypatch.setattr("localm.model_manager.registry.get_model_mmproj",
                            lambda name, **kw: "Z:/models/proj.gguf"
                            if name == "seer" else None)
        reg = _reg(unmeasured={}, seer={"mmproj": "Z:/models/proj.gguf"})
        d = _rf.plan_route("unmeasured", cr.CapabilityNeeds(capabilities=("vision",)),
                          pinned=False, reg=reg)
        assert d.resolved == "seer"
        assert d.gaps == {"vision": None}

    def test_an_unknown_tool_use_does_not_hide_a_confirmed_context_shortfall(self):
        reg = _reg(unmeasured={"context_length": 4096},
                   tooly={"tool_use": True, "context_length": 131072})
        d = _rf.plan_route(
            "unmeasured", cr.CapabilityNeeds(capabilities=("tool_use",),
                                             min_context=100000),
            pinned=False, reg=reg)
        assert d.resolved == "tooly"
        assert d.gaps == {"context_length": False}

    def test_unknown_context_is_not_a_shortfall(self):
        """Context gaps only on a CONFIRMED shortfall. Treating an unmeasured
        window as too small would re-route almost every request on a registry
        that predates the field."""
        reg = _reg(unmeasured={}, big={"context_length": 131072})
        d = _rf.plan_route("unmeasured", cr.CapabilityNeeds(min_context=100000),
                          pinned=False, reg=reg)
        assert d.has_gap is False
        assert d.resolved == "unmeasured"

    def test_confirmed_too_small_context_routes(self):
        reg = _reg(small={"context_length": 4096}, big={"context_length": 131072})
        d = _rf.plan_route("small", cr.CapabilityNeeds(min_context=100000),
                          pinned=False, reg=reg)
        assert d.resolved == "big"
        assert d.gaps == {"context_length": False}

    def test_prefers_a_resident_model_over_an_equally_capable_one(self):
        reg = _reg(plain={"tool_use": False},
                   coldbig={"tool_use": True, "context_length": 131072},
                   warm={"tool_use": True, "context_length": 8192})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, resident=["warm"], reg=reg)
        assert d.resolved == "warm"

    def test_prefers_the_roomier_model_when_neither_is_resident(self):
        reg = _reg(plain={"tool_use": False},
                   big={"tool_use": True, "context_length": 131072},
                   small={"tool_use": True, "context_length": 8192})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.resolved == "big"

    def test_a_conversation_too_long_for_every_tool_model_goes_to_the_roomy_one(self):
        """Nothing has both, and the current model cannot hold the conversation
        at all: the roomy model answers and the reply says what it lacks."""
        reg = _reg(plain={"tool_use": False, "context_length": 4096},
                   toolsmall={"tool_use": True, "context_length": 4096},
                   roomy={"tool_use": False, "context_length": 131072})
        d = _rf.plan_route(
            "plain", cr.CapabilityNeeds(capabilities=("tool_use",),
                                        min_context=100000),
            pinned=False, reg=reg)
        assert d.resolved == "roomy"
        assert d.unmet == ("tool_use",)
        assert "no installed model also provides tool_use" in d.describe()

    def test_a_missing_tool_capability_alone_never_picks_a_partial_model(self):
        """The current model can take the request, so a model that lacks the
        requested capability too is no better and nothing moves."""
        reg = _reg(plain={"tool_use": False, "context_length": 131072},
                   other={"tool_use": False, "context_length": 131072})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",),
                                                      min_context=100000),
                          pinned=False, reg=reg)
        assert d.resolved == "plain"
        assert d.unmet == ("tool_use",)

    def test_multiple_needs_must_all_be_met_by_one_model(self):
        reg = _reg(plain={"tool_use": False, "context_length": 4096},
                   toolsonly={"tool_use": True, "context_length": 4096},
                   both={"tool_use": True, "context_length": 131072})
        d = _rf.plan_route(
            "plain", cr.CapabilityNeeds(capabilities=("tool_use",),
                                        min_context=100000),
            pinned=False, reg=reg)
        assert d.resolved == "both"


class TestContextNeed:
    def test_short_prompts_ask_no_context_question(self):
        assert cr.context_need([{"role": "user", "content": "hi"}]) is None

    def test_a_long_prompt_asks_for_headroom_above_its_own_size(self):
        msgs = [{"role": "user", "content": "x" * 40000}]      # ~10000 tokens
        need = cr.context_need(msgs)
        assert need is not None
        assert need > cr.estimate_prompt_tokens(msgs)

    def test_structured_content_text_parts_are_counted(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "y" * 40000}]}]
        assert cr.context_need(msgs) is not None


class TestDescribe:
    def test_names_the_capability_that_drove_the_choice(self):
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=TOOLS_ONLY)
        text = d.describe()
        assert "tool_use" in text and "plain" in text and "tooly" in text

    def test_says_nothing_happened_when_nothing_did(self):
        d = _rf.plan_route("tooly", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=TOOLS_ONLY)
        assert d.describe() == "no capability gap"


# --------------------------------------------------------------------------- #
#  End to end over HTTP: which model actually answered                         #
# --------------------------------------------------------------------------- #

class FakeEngine:
    def __init__(self, name):
        self.display_name = name
        self.loaded = False
        self.supports_images = False
        self.can_be_multimodal = False
        self.last_finish_reason = "stop"
        self.unloading = False
        self.answered = 0

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def chat_stream(self, messages, **kw):
        self.answered += 1
        yield f"answered-by-{self.display_name}"

    def count_tokens(self, text):
        return 3

    def count_messages_tokens(self, messages):
        return 5

    exact_tokens = 5

    def count_messages_tokens_exact(self, messages):
        return self.exact_tokens

    def context_capacity(self):
        return 8192


def _serve(monkeypatch, registry):
    """A running server over *registry*, with "plain" loaded as the startup
    model. Yields ``(client, engines)``."""
    engines: dict[str, FakeEngine] = {}

    def factory(name):
        return engines.setdefault(name, FakeEngine(name))

    monkeypatch.setattr("localm.config.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda name: (f"Z:/models/{name}.gguf", "hint"))
    monkeypatch.setattr("localm.model_manager.get_model_mmproj", lambda name: None)
    monkeypatch.setattr(hs, "_engine_factory", factory)

    hs._engines.clear()
    hs._engines_lru.clear()
    hs._inference_sems.clear()
    hs._last_activity_per_model.clear()
    _rf.reset_routing_state()
    hs._active_model_name = None
    hs._engine = None
    hs._inference_sem = None

    startup = factory("plain")
    startup.load()
    with TestClient(hs.create_app(startup)) as client:
        yield client, engines


@pytest.fixture
def server(monkeypatch):
    """Two REGISTERED models: the loaded one has no tool-call template, a
    second one does."""
    yield from _serve(monkeypatch, _reg(
        plain={"tool_use": False, "context_length": 8192},
        tooly={"tool_use": True, "context_length": 32768},
    ))


@pytest.fixture
def server_unmeasured(monkeypatch):
    """Two REGISTERED models: the loaded one has never been inspected for tool
    use, a second one is confirmed to have it."""
    yield from _serve(monkeypatch, _reg(
        plain={"context_length": 8192},
        tooly={"tool_use": True, "context_length": 32768},
    ))


def _ask(client, **body):
    body.setdefault("messages", [{"role": "user", "content": "hi"}])
    body.setdefault("stream", False)
    return client.post("/v1/chat/completions", json=body)


def _stream_headers(r):
    """A streamed reply's response headers, merged with the ``localm_headers``
    chunk a stream that opened before its preparation finished carries. Looked
    up case-insensitively, like HTTP headers."""
    import httpx
    merged = httpx.Headers(r.headers)
    for line in r.text.splitlines():
        if line.startswith("data: {"):
            meta = json.loads(line[len("data: "):]).get("localm_headers")
            if meta:
                merged.update(meta)
    return merged


def _answering_model(engines):
    """The model that actually produced the reply, read from the engines
    themselves rather than from anything the response claims."""
    return [n for n, e in engines.items() if e.answered]


class TestRoutingOverHTTP:
    def test_unpinned_request_needing_tools_is_answered_by_the_capable_model(
            self, server):
        client, engines = server
        r = _ask(client, required_capabilities=["tool_use"])
        assert r.status_code == 200
        assert _answering_model(engines) == ["tooly"]
        assert engines["plain"].answered == 0

    def test_unpinned_request_on_an_unmeasured_model_is_not_rerouted(
            self, server_unmeasured):
        """The GUI sends tool_use on every turn with web tools on. A model
        nobody has inspected keeps a plain text turn: the reply comes from the
        engine that was loaded, the other model is never even constructed, and
        no routing header is written."""
        client, engines = server_unmeasured
        r = _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert "answered-by-plain" in r.text
        assert "tooly" not in engines
        assert "X-Localm-Model-Routing" not in r.headers
        assert r.status_code == 200

    def test_a_pinned_unmeasured_model_still_reports_the_unknown(
            self, server_unmeasured):
        client, engines = server_unmeasured
        r = _ask(client, model="plain", required_capabilities=["tool_use"])
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert _answering_model(engines) == ["plain"]
        assert blob["pinned"] is True
        assert blob["routed"] is False
        assert blob["gaps"] == {"tool_use": "unknown"}

    def test_explicit_pin_is_NEVER_overridden(self, server):
        """THE binding constraint, end to end.

        "plain" provably lacks the capability and a capable model is installed,
        so every incentive to swap is present. The assertion is on the engine
        that generated the reply, not on the status code: a 200 would be
        satisfied by either model answering."""
        client, engines = server
        r = _ask(client, model="plain", required_capabilities=["tool_use"])
        assert r.status_code == 200
        assert _answering_model(engines) == ["plain"]
        assert "answered-by-plain" in r.text
        # Stronger than "tooly did not answer": the engine factory is lazy, so a
        # capable model that was never even CONSTRUCTED proves the pinned path
        # never so much as resolved an alternative.
        assert engines.get("tooly") is None or engines["tooly"].answered == 0

    def test_a_pinned_request_still_reports_the_gap(self, server):
        """Not silently ignored either: the user is told what the pinned model
        lacks, which is the suggestion half of the never-swap rule."""
        client, engines = server
        r = _ask(client, model="plain", required_capabilities=["tool_use"])
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["pinned"] is True
        assert blob["routed"] is False
        assert blob["resolved"] == "plain"
        assert blob["gaps"] == {"tool_use": "absent"}

    def test_a_routed_request_is_auditable(self, server):
        client, engines = server
        r = _ask(client, required_capabilities=["tool_use"])
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["routed"] is True
        assert blob["requested"] == "plain"
        assert blob["resolved"] == "tooly"
        assert blob["gaps"] == {"tool_use": "absent"}

    def test_an_ordinary_request_routes_nowhere_and_adds_no_header(self, server):
        client, engines = server
        r = _ask(client)
        assert r.status_code == 200
        assert _answering_model(engines) == ["plain"]
        assert "X-Localm-Model-Routing" not in r.headers

    def test_the_localm_sentinel_counts_as_unpinned(self, server):
        """"localm" is truthy but means "no preference", the same idiom
        get_engine and peer routing already use."""
        client, engines = server
        r = _ask(client, model="localm", required_capabilities=["tool_use"])
        assert r.status_code == 200
        assert _answering_model(engines) == ["tooly"]

    def test_an_unknown_capability_name_is_rejected(self, server):
        """A typo must not be silently ignored, which would look exactly like
        "no model qualifies"."""
        client, _ = server
        r = _ask(client, required_capabilities=["tool-use"])
        assert r.status_code == 422

    @pytest.mark.parametrize("grace_s", [0.0, 30.0], ids=["early-stream", "fast-path"])
    def test_streaming_carries_the_same_audit_header(self, server, monkeypatch, grace_s):
        monkeypatch.setattr(hs, "PREP_STATUS_GRACE_S", grace_s)
        client, engines = server
        r = _ask(client, required_capabilities=["tool_use"], stream=True)
        assert r.status_code == 200
        routing = _stream_headers(r)["X-Localm-Model-Routing"]
        assert json.loads(routing)["resolved"] == "tooly"

    @pytest.mark.parametrize("stream", [False, True])
    def test_a_routed_model_running_partly_on_the_cpu_says_so(
            self, server, stream, caplog):
        client, engines = server
        engines["tooly"] = FakeEngine("tooly")
        engines["tooly"].gpu_placement = {"gpu_layers_offloaded": 12,
                                          "gpu_layers_total": 32, "degraded": True}
        with caplog.at_level("WARNING", logger="localm"):
            r = _ask(client, required_capabilities=["tool_use"], stream=stream)
        assert _answering_model(engines) == ["tooly"]
        blob = json.loads(_stream_headers(r)["X-Localm-Model-Routing"])
        assert blob["placement"] == {"gpu_layers": 12, "total_layers": 32}
        assert ("capability routing: tooly answers with 12/32 layers on the GPU, the "
                "rest on the CPU (slower)") in [rec.getMessage() for rec in caplog.records]
        assert r.status_code == 200

    def test_a_routed_model_fully_on_the_gpu_adds_no_placement(self, server, caplog):
        client, engines = server
        engines["tooly"] = FakeEngine("tooly")
        engines["tooly"].gpu_placement = {"gpu_layers_offloaded": 32,
                                          "gpu_layers_total": 32, "degraded": False}
        with caplog.at_level("WARNING", logger="localm"):
            r = _ask(client, required_capabilities=["tool_use"])
        assert "placement" not in json.loads(r.headers["X-Localm-Model-Routing"])
        assert not [rec for rec in caplog.records if "answers with" in rec.getMessage()]

    @pytest.mark.parametrize("routed", [True, False])
    def test_a_wait_inside_model_resolution_reaches_the_stream_as_a_status(
            self, server, monkeypatch, routed):
        import asyncio
        from localm.inference.protocol import WAITING_FOR_MODEL_STATUS
        client, engines = server
        real_get_engine = hs.get_engine
        real_stream_after_prep = hs.stream_after_prep
        status_sent = asyncio.Event()

        async def waiting_get_engine(*args, **kwargs):
            kwargs["on_status"](WAITING_FOR_MODEL_STATUS)
            try:
                await asyncio.wait_for(status_sent.wait(), timeout=10)
            except TimeoutError:  # the assertion below reports a status that never arrived
                pass
            return await real_get_engine(*args, **kwargs)

        async def stream_that_reports_the_status(*args, **kwargs):
            async for line in real_stream_after_prep(*args, **kwargs):
                yield line
                if WAITING_FOR_MODEL_STATUS in line:
                    status_sent.set()

        monkeypatch.setattr(hs, "PREP_STATUS_GRACE_S", 0.05)
        monkeypatch.setattr(hs, "get_engine", waiting_get_engine)
        monkeypatch.setattr(hs, "stream_after_prep", stream_that_reports_the_status)
        body = {"required_capabilities": ["tool_use"]} if routed else {}
        r = _ask(client, stream=True, **body)
        assert WAITING_FOR_MODEL_STATUS in r.text
        assert _answering_model(engines) == (["tooly"] if routed else ["plain"])

    def test_a_degraded_model_that_was_not_routed_adds_no_placement(self, server):
        client, engines = server
        engines["plain"].gpu_placement = {"gpu_layers_offloaded": 4,
                                          "gpu_layers_total": 32, "degraded": True}
        r = _ask(client, required_capabilities=["tool_use"], pin_model=True)
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["routed"] is False and "placement" not in blob


class TestPinnedDiscriminator(unittest.TestCase):
    """The single test that decides whether routing may act at all."""

    def test_named_models_are_pinned(self):
        for name in ("plain", "Qwen2.5", "  spaced  "):
            self.assertTrue(hs._model_is_pinned(name), name)

    def test_absent_empty_and_the_sentinel_are_not_pinned(self):
        for name in (None, "", "   ", "localm"):
            self.assertFalse(hs._model_is_pinned(name), repr(name))


# --------------------------------------------------------------------------- #
#  Reconciliation with the shipped vision-mismatch 400                         #
# --------------------------------------------------------------------------- #

_IMAGE_MSG = [{
    "role": "user",
    "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url",
         "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ],
}]


@pytest.fixture
def vision_server(tmp_path, monkeypatch):
    """A text-only model loaded, and a genuinely vision-capable one registered.

    The vision capability is REAL, not patched: a regular model file plus a
    recorded projector that exists on disk is exactly what
    model_vision_capability reads, so the routing decision here runs the shipped
    probe rather than a stand-in for it."""
    # SEPARATE directories on purpose: find_sibling_mmproj auto-detects a
    # projector sitting NEXT TO a model file, so a shared folder would make the
    # text-only model vision-capable too and leave nothing to route away from.
    (tmp_path / "plain").mkdir()
    (tmp_path / "seer").mkdir()
    plain_path = tmp_path / "plain" / "plain.gguf"
    plain_path.write_bytes(b"GGUF")
    seer_path = tmp_path / "seer" / "seer.gguf"
    seer_path.write_bytes(b"GGUF")
    proj_path = tmp_path / "seer" / "seer-mmproj.gguf"
    proj_path.write_bytes(b"GGUF")

    registry = {
        "plain": {"path": str(plain_path), "source": "local",
                  "model_type": "llm"},
        "seer": {"path": str(seer_path), "source": "local", "model_type": "llm",
                 "mmproj": str(proj_path)},
    }
    engines: dict[str, FakeEngine] = {}

    def factory(name):
        e = engines.setdefault(name, FakeEngine(name))
        e.supports_images = (name == "seer")
        return e

    monkeypatch.setattr("localm.config.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda name: (str(tmp_path / name / f"{name}.gguf"), "hint"))
    monkeypatch.setattr("localm.model_manager.get_model_mmproj",
                        lambda name, **kw: str(proj_path) if name == "seer" else None)
    monkeypatch.setattr(hs, "_engine_factory", factory)

    hs._engines.clear()
    hs._engines_lru.clear()
    hs._inference_sems.clear()
    hs._last_activity_per_model.clear()
    _rf.reset_routing_state()
    hs._active_model_name = None
    hs._engine = None
    hs._inference_sem = None

    startup = factory("plain")
    startup.load()
    with TestClient(hs.create_app(startup)) as client:
        yield client, engines, registry


class TestVisionMismatchReconciliation:
    def test_the_shipped_probe_really_sees_the_fixture(self, vision_server):
        """Guards the fixture itself: if this stopped being True the routing
        tests below would pass for the wrong reason (nothing to route to)."""
        _, _, registry = vision_server
        from localm.model_manager import registry as R
        assert R.model_vision_capability("seer", reg=registry) is True
        assert R.model_vision_capability("plain", reg=registry) is False

    def test_unpinned_image_request_now_ROUTES_instead_of_400(self, vision_server):
        """The behaviour change the ADR asked for. This request used to be a 400
        naming the text-only model; it is now answered by a model that can
        actually see the picture."""
        client, engines, _ = vision_server
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False})
        assert r.status_code == 200
        assert _answering_model(engines) == ["seer"]

    def test_pinned_image_request_still_gets_the_shipped_400(self, vision_server):
        """Unchanged for an explicit pin: dropping the picture silently is worse
        than refusing, and swapping the model the user is looking at is out."""
        client, engines, _ = vision_server
        r = client.post("/v1/chat/completions",
                        json={"model": "plain", "messages": _IMAGE_MSG,
                              "stream": False})
        assert r.status_code == 400
        assert "cannot accept image" in r.json()["detail"]
        assert _answering_model(engines) == []

    def test_an_image_with_web_access_on_is_read_by_the_vision_model(
            self, vision_server):
        """The GUI with Web access on asks for tool calls on every message. No
        installed model has both, so the one that can read the image answers,
        and the routing header names tool calls as what it lacks."""
        client, engines, _ = vision_server
        r = client.post("/v1/chat/completions",
                        json={"model": "plain", "pin_model": False,
                              "required_capabilities": ["tool_use"],
                              "messages": _IMAGE_MSG, "stream": False})
        assert _answering_model(engines) == ["seer"]
        assert r.status_code == 200
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["routed"] is True and blob["resolved"] == "seer"
        assert blob["unmet"] == ["tool_use"]

    def test_the_request_can_override_an_autoswitch_setting_of_off(
            self, vision_server, monkeypatch):
        """The chat autoswitch setting is a chat preference; a request that
        carries its own mode is routed under that one."""
        client, engines, _ = vision_server
        monkeypatch.setattr(cr, "configured_mode", lambda: "off")
        refused = client.post("/v1/chat/completions",
                              json={"messages": _IMAGE_MSG, "stream": False})
        assert refused.status_code == 400
        assert _answering_model(engines) == []
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False,
                              "model_autoswitch": "image"})
        assert r.status_code == 200
        assert _answering_model(engines) == ["seer"]

    def test_an_override_never_moves_a_pinned_model(self, vision_server):
        client, engines, _ = vision_server
        r = client.post("/v1/chat/completions",
                        json={"model": "plain", "messages": _IMAGE_MSG,
                              "stream": False, "model_autoswitch": "eager"})
        assert r.status_code == 400
        assert _answering_model(engines) == []

    def test_an_unknown_override_is_rejected(self, vision_server):
        client, _, _ = vision_server
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False,
                              "model_autoswitch": "sometimes"})
        assert r.status_code == 422
        assert "model_autoswitch" in r.text

    def test_unpinned_image_request_with_no_capable_model_still_400s(
            self, vision_server, monkeypatch):
        """The honest fallback: with nowhere to route, the shipped refusal
        stands rather than the picture being dropped."""
        client, engines, registry = vision_server
        registry.pop("seer")
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False})
        assert r.status_code == 400
        assert _answering_model(engines) == []


# --------------------------------------------------------------------------- #
#  The coder's suggestion (a note, never a switch)                             #
# --------------------------------------------------------------------------- #

class TestCoderToolCapabilityNote:
    """The coder pins the active model and a per-session switch changes the one
    shared engine for every other caller, so its capability integration is a
    SUGGESTION. These pin the conditions under which it stays silent."""

    def _note(self, monkeypatch, registry, model):
        from localm.plugins.builtin.coder import plug
        monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
        return plug._tool_capability_note(model)

    def test_suggests_a_capable_model_when_the_active_one_confirmedly_lacks_it(
            self, monkeypatch):
        note = self._note(monkeypatch, TOOLS_ONLY, "plain")
        assert "tooly" in note
        assert "Tool calls still work" in note      # a fitness note, not a block

    def test_silent_when_the_active_model_is_capable(self, monkeypatch):
        assert self._note(monkeypatch, TOOLS_ONLY, "tooly") == ""

    def test_silent_when_the_active_model_is_UNKNOWN(self, monkeypatch):
        """The tri-state case. An unmeasured model is not a model known to lack
        tool support, and advising a switch away from one on no evidence is
        exactly the wrong advice."""
        reg = _reg(unmeasured={}, tooly={"tool_use": True})
        assert self._note(monkeypatch, reg, "unmeasured") == ""

    def test_silent_when_nothing_better_is_installed(self, monkeypatch):
        reg = _reg(plain={"tool_use": False})
        assert self._note(monkeypatch, reg, "plain") == ""

    def test_silent_without_a_model_name(self, monkeypatch):
        assert self._note(monkeypatch, TOOLS_ONLY, "") == ""


class TestNoCurrentModel:
    def test_routed_agrees_with_resolved_when_nothing_is_loaded(self):
        """With no model resolved at all, a decision that names one must also
        report itself as a route. Disagreeing would put a model in the audit
        header that never answers the request."""
        d = _rf.plan_route(None, cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=TOOLS_ONLY)
        assert d.resolved == "tooly"
        assert d.routed is True

    def test_a_decision_that_changes_nothing_is_not_a_route(self):
        d = _rf.plan_route(None, cr.CapabilityNeeds(), pinned=False,
                          reg=TOOLS_ONLY)
        assert d.resolved is None
        assert d.routed is False


# --------------------------------------------------------------------------- #
#  Only loadable chat models are routing targets                               #
# --------------------------------------------------------------------------- #

class TestOnlyChatModelsAreTargets:
    def test_an_embedding_model_is_never_a_target_however_roomy(self):
        reg = _reg(
            small={"tool_use": True, "context_length": 4096},
            embedder={"tool_use": True, "context_length": 131072,
                      "model_type": "embedding"},
        )
        d = _rf.plan_route("small", cr.CapabilityNeeds(min_context=20000),
                          pinned=False, reg=reg)
        assert d.routed is False
        assert d.unmet == ("context_length",)

    def test_component_types_are_never_targets(self):
        reg = _reg(plain={"tool_use": False})
        for mtype in ("mmproj", "diffusion-unet", "text-encoder", "vae", "lora",
                      "unknown"):
            reg[f"x-{mtype}"] = {"path": f"Z:/m/{mtype}.gguf", "source": "local",
                                 "model_type": mtype, "tool_use": True}
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.routed is False

    def test_a_model_whose_file_is_missing_is_never_a_target(self):
        reg = _reg(plain={"tool_use": False},
                   gone={"tool_use": True, "missing": True},
                   here={"tool_use": True})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.resolved == "here"
        assert d.candidates == ("here",)

    def test_a_legacy_entry_with_no_type_is_a_chat_model(self):
        reg = _reg(plain={"tool_use": False}, legacy={"tool_use": True})
        del reg["legacy"]["model_type"]
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("tool_use",)),
                          pinned=False, reg=reg)
        assert d.resolved == "legacy"

    def test_a_live_capability_the_registry_does_not_record_is_no_gap(self):
        reg = _reg(plain={}, seer={})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("vision",)),
                          pinned=False, reg=reg, current_known={"vision": True})
        assert d.has_gap is False
        assert d.resolved == "plain"


# --------------------------------------------------------------------------- #
#  pin_model / min_context, and what a routed request leaves behind            #
# --------------------------------------------------------------------------- #

class TestPreferredModelIsNotAPin:
    def test_a_named_model_with_pin_model_false_is_routed(self, server):
        client, engines = server
        r = _ask(client, model="plain", pin_model=False,
                 required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["tooly"]
        assert r.status_code == 200
        assert r.json()["model"] == "tooly"

    def test_pin_model_true_keeps_an_unnamed_request_where_it_is(self, server):
        client, engines = server
        r = _ask(client, pin_model=True, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert r.status_code == 200
        assert json.loads(r.headers["X-Localm-Model-Routing"])["pinned"] is True

    def test_a_named_pin_is_still_honored_by_default(self, server):
        client, engines = server
        r = _ask(client, model="plain", required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert r.json()["model"] == "plain"

    def test_min_context_routes_to_a_roomier_model(self, server):
        client, engines = server
        r = _ask(client, min_context=20000)
        assert _answering_model(engines) == ["tooly"]
        assert r.status_code == 200
        assert json.loads(r.headers["X-Localm-Model-Routing"])["gaps"] == {
            "context_length": "absent"}

    def test_a_long_conversation_routes_on_its_own(self, server):
        client, engines = server
        long_text = "word " * 9000
        r = _ask(client, messages=[{"role": "user", "content": long_text}])
        assert _answering_model(engines) == ["tooly"]
        assert r.status_code == 200


class TestRoutingDoesNotChangeTheLoadedModel:
    def test_the_next_unnamed_request_is_answered_by_the_loaded_model(self, server):
        client, engines = server
        routed = _ask(client, required_capabilities=["tool_use"])
        assert routed.json()["model"] == "tooly"
        assert hs._resolve_unnamed_model_name() == "plain"
        engines["tooly"].answered = 0
        plain = _ask(client)
        assert engines["plain"].answered == 1
        assert engines["tooly"].answered == 0
        assert plain.json()["model"] == "plain"

    def test_the_routed_model_stays_resident_for_the_next_routed_request(self, server):
        client, engines = server
        _ask(client, required_capabilities=["tool_use"])
        assert engines["tooly"].loaded is True
        _ask(client, required_capabilities=["tool_use"])
        assert engines["tooly"].answered == 2


class TestTheRegistryEntryShowsARoutedModel:
    """The machine-wide coordination entry names a model and its VRAM while a
    model is loaded here, including one loaded for a routed request that is
    not the active model, so a sibling that needs the VRAM asks this instance."""

    def _written(self, monkeypatch, engines, active, sizes):
        written = {}
        monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me", "port": 1})
        monkeypatch.setattr(hs, "_engines", engines)
        monkeypatch.setattr(hs, "_active_model_name", active)
        monkeypatch.setattr(hs, "_model_file_size", lambda n: sizes.get(n))
        monkeypatch.setattr(hs, "_loaded_model_identities", lambda: [])
        monkeypatch.setattr(hs, "_current_gpu_index", lambda: 0)
        written.update(hs._gpu_status() or {})
        return written

    def test_a_routed_model_with_no_active_model_is_advertised(self, monkeypatch):
        w = self._written(monkeypatch, {"routed": _Loaded()}, None, {"routed": 1000})
        assert w["model"] == "routed"
        assert w["vram_estimate_bytes"] == 1200

    def test_every_loaded_model_counts_toward_the_estimate(self, monkeypatch):
        w = self._written(monkeypatch, {"main": _Loaded(), "routed": _Loaded()},
                          "main", {"main": 1000, "routed": 500})
        assert w["model"] == "main"
        assert w["vram_estimate_bytes"] == 1800

    def test_nothing_loaded_is_nothing_advertised(self, monkeypatch):
        w = self._written(monkeypatch, {"gone": _Loaded(False)}, None, {"gone": 1000})
        assert w["model"] is None and w["vram_estimate_bytes"] is None


class _Loaded:
    def __init__(self, loaded=True):
        self.loaded = loaded


class TestAFailedRoutedLoadFallsBack:
    @pytest.fixture
    def flaky(self, monkeypatch):
        registry = _reg(
            plain={"tool_use": False, "context_length": 8192},
            broken={"tool_use": True, "context_length": 65536},
            tooly={"tool_use": True, "context_length": 32768},
        )
        engines: dict = {}

        class Broken(FakeEngine):
            def load(self):
                raise RuntimeError("out of VRAM")

        def factory(name):
            if name not in engines:
                engines[name] = (Broken if name == "broken" else FakeEngine)(name)
            return engines[name]

        monkeypatch.setattr("localm.config.load_registry", lambda: registry)
        monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
        monkeypatch.setattr("localm.model_manager.get_model_info",
                            lambda name: (f"Z:/models/{name}.gguf", "hint"))
        monkeypatch.setattr("localm.model_manager.get_model_mmproj", lambda name: None)
        monkeypatch.setattr(hs, "_engine_factory", factory)
        hs._engines.clear()
        hs._engines_lru.clear()
        hs._inference_sems.clear()
        hs._last_activity_per_model.clear()
        hs._active_model_name = None
        hs._engine = None
        hs._inference_sem = None
        startup = factory("plain")
        startup.load()
        with TestClient(hs.create_app(startup)) as client:
            yield client, engines, registry

    def test_the_next_capable_model_answers(self, flaky):
        client, engines, _ = flaky
        r = _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["tooly"]
        assert r.status_code == 200
        assert json.loads(r.headers["X-Localm-Model-Routing"])["resolved"] == "tooly"

    def test_a_fallback_reports_what_the_model_that_answered_lacks(self, flaky):
        """No model has every need; the roomier models are chosen for the
        context. The first fails to load, the second answers, and `unmet` names
        what the second lacks, not what the first lacked."""
        client, engines, registry = flaky
        registry["roomy"] = {"path": "Z:/models/roomy.gguf", "source": "local",
                             "model_type": "llm", "tool_use": False,
                             "context_length": 65536}
        r = _ask(client, required_capabilities=["tool_use", "reasoning"],
                 min_context=60000)
        assert _answering_model(engines) == ["roomy"]
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["resolved"] == "roomy"
        assert blob["unmet"] == ["reasoning", "tool_use"]

    def test_with_no_loadable_candidate_the_loaded_model_answers_and_says_why(
            self, flaky):
        client, engines, registry = flaky
        registry.pop("tooly")
        r = _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert r.status_code == 200
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["routed"] is False
        assert blob["unmet"] == ["tool_use"]
        assert "out of VRAM" in blob["load_errors"][0]


class TestAPeerRoutedModelIsARoutingTarget:
    def test_an_unnamed_request_needing_it_is_forwarded(self, server, monkeypatch):
        from localm import peer_routing
        client, engines = server
        sent = []

        class Resp:
            status_code = 200
            headers = {"content-type": "application/json"}

            def iter_content(self, chunk_size=None):
                return iter([b'{"model": "tooly", "choices": []}'])

        def fake_post(url, data=None, headers=None, stream=None, timeout=None,
                      verify=None, allow_redirects=None, proxies=None):
            sent.append(json.loads(data))
            return Resp()

        monkeypatch.setattr("requests.post", fake_post)
        # Full session mode: forwarding asks the peer nothing first.
        monkeypatch.setenv("LOCALM_MODE", "full")
        # fake_post stands in for the peer's port, so that port counts as ours.
        monkeypatch.setattr(peer_routing, "peer_listener_is_ours", lambda host, port: True)
        peer_routing.set_route(peer_routing.PeerRoute(
            model="tooly", instance_id="p", host="127.0.0.1", port=1,
            scheme="http", api_key=""))
        try:
            r = _ask(client, required_capabilities=["tool_use"])
        finally:
            peer_routing._ROUTES.clear()
        assert sent and sent[0]["model"] == "tooly"
        assert r.status_code == 200
        assert _answering_model(engines) == []
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["routed"] is True and blob["resolved"] == "tooly"


class TestARequestThatLoadsNothing:
    """``load_model: false``: only a loaded model answers, or another LocaLM's."""

    def test_a_model_that_is_not_loaded_is_refused_and_stays_so(self, server):
        client, engines = server
        r = _ask(client, model="tooly", load_model=False)
        assert r.status_code == 409, r.text
        assert "Nothing was loaded" in r.json()["detail"] and "'tooly'" in r.json()["detail"]
        assert "tooly" not in engines and _answering_model(engines) == []

    ROUTES = {
        "completions": ("/v1/completions", {"prompt": "x"}),
        "messages": ("/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}),
        "responses": ("/v1/responses", {"input": "x"}),
        "ollama chat": ("/api/chat", {"messages": [{"role": "user", "content": "x"}], "stream": False}),
        "ollama generate": ("/api/generate", {"prompt": "x", "stream": False}),
        "ollama raw": ("/api/generate", {"prompt": "x", "raw": True, "stream": False}),
        "ollama load": ("/api/chat", {}),
    }

    @pytest.mark.parametrize("name", sorted(ROUTES))
    def test_every_route_that_answers_with_a_chat_model_obeys_it(self, server, name):
        client, engines = server
        path, body = self.ROUTES[name]
        r = client.post(path, json={**body, "model": "tooly", "load_model": False})
        assert r.status_code == 409 and "Nothing was loaded" in r.text, r.text
        assert "tooly" not in engines
        client.post(path, json={**body, "model": "tooly"})
        assert "tooly" in engines, "without the field this route loads the model"

    def test_a_loaded_model_answers(self, server):
        client, engines = server
        assert _ask(client, model="plain", load_model=False).status_code == 200
        assert _answering_model(engines) == ["plain"]

    def test_a_loaded_model_is_not_placed_anew_for_it(self, server, monkeypatch):
        client, engines = server
        placed = []

        async def switch(name, *a, **kw):
            placed.append(name)
            return {"status": "loaded"}
        monkeypatch.setattr(hs, "_cards_moved", lambda *a, **kw: True)
        monkeypatch.setattr(hs, "switch_engine", switch)
        assert _ask(client, model="plain", load_model=False).status_code == 200
        assert placed == []
        _ask(client, model="plain")
        assert placed == ["plain"]

    def test_an_unknown_name_is_still_a_404_and_localm_the_loaded_model(self, server):
        client, engines = server
        assert _ask(client, model="nobody", load_model=False).status_code == 404
        assert _ask(client, model="localm", load_model=False).status_code == 200
        r = client.post("/api/chat", json={"model": "localm", "load_model": False})
        assert r.status_code == 200, r.text
        assert _answering_model(engines) == ["plain"] and "tooly" not in engines

    @pytest.mark.parametrize("more", [{}, {"route_without_asking": True}])
    def test_a_gap_moves_it_to_no_model_that_would_be_loaded(self, server, more):
        client, engines = server
        r = _ask(client, model="plain", pin_model=False, load_model=False,
                 required_capabilities=["tool_use"], **more)
        assert r.status_code == 200, r.text
        assert _answering_model(engines) == ["plain"] and "tooly" not in engines

    def test_counting_tokens_loads_nothing_either(self, server):
        client, engines = server
        body = {"messages": [{"role": "user", "content": "hi"}], "load_model": False}
        r = client.post("/v1/messages/count_tokens", json={**body, "model": "tooly"})
        assert r.status_code == 409, r.text
        assert "tooly" not in engines
        assert client.post("/v1/messages/count_tokens",
                           json={**body, "model": "plain"}).json()["input_tokens"] == 5


class TestARequestThatFollowsTheModelInUse:
    """A request with ``FOLLOW_MODEL_HEADER`` is answered by the model in use and never
    changes which one that is, whatever model it names."""

    ASK = {"model": "plain", "messages": [{"role": "user", "content": "hi"}], "stream": False}
    PATHS = ["/v1/chat/completions", "/v1/messages/count_tokens"]

    def _follow(self, client, path):
        from localm.audit import FOLLOW_MODEL_HEADER
        return client.post(path, json=self.ASK, headers={FOLLOW_MODEL_HEADER: "1"})

    @pytest.mark.parametrize("path", PATHS)
    def test_a_resident_model_it_names_stays_not_in_use(self, server, path):
        client, engines = server
        assert _ask(client, model="tooly").status_code == 200
        engines["plain"].load()
        engines["tooly"].answered = engines["plain"].answered = 0
        assert hs._active_model_name == "tooly"
        r = self._follow(client, path)
        assert r.status_code == 200, r.text
        assert hs._active_model_name == "tooly"
        if path == self.PATHS[0]:
            assert r.json()["model"] == "tooly" and _answering_model(engines) == ["tooly"]

    def test_a_switch_right_before_the_engine_is_taken_holds(self, server, monkeypatch):
        client, engines = server
        assert _ask(client, model="tooly").status_code == 200
        assert _ask(client, model="plain").status_code == 200
        engines["tooly"].answered = engines["plain"].answered = 0
        real = hs._refuse_non_chat_model

        async def switched_meanwhile(name, *args, **kw):
            await real(name, *args, **kw)
            hs._active_model_name = "tooly"
        monkeypatch.setattr(hs, "_refuse_non_chat_model", switched_meanwhile)
        assert self._follow(client, self.PATHS[0]).status_code == 200
        assert hs._active_model_name == "tooly" and _answering_model(engines) == ["tooly"]

    def test_while_another_is_loading_the_one_it_names_is_not_loaded_again(self, server, monkeypatch):
        client, engines = server
        engines["plain"].unload()
        monkeypatch.setattr(hs, "_active_model_name", None)
        monkeypatch.setattr(hs, "_last_active_model_name", "plain")
        monkeypatch.setitem(hs._switches_in_flight, "tooly", 1)
        r = self._follow(client, self.PATHS[0])
        assert r.status_code == 200, r.text
        assert r.json()["model"] == "tooly" and not engines["plain"].loaded

    def test_without_the_header_the_named_model_is_used(self, server):
        client, engines = server
        assert _ask(client, model="tooly").status_code == 200
        assert _ask(client, model="plain").json()["model"] == "plain"
        assert hs._active_model_name == "plain"


class TestCoderRoutingNote:
    """An unpinned coder session is told which model answers its requests."""

    def test_an_unpinned_session_is_told_which_model_answers(self, server):
        from localm.plugins.builtin.coder import plug
        note = plug._tool_capability_note("plain", pinned=False)
        assert "tooly" in note
        assert "answered by" in note

    def test_silent_when_its_model_has_tool_calls(self, server):
        from localm.plugins.builtin.coder import plug
        assert plug._tool_capability_note("tooly", pinned=False) == ""


class TestServerCompactionHeader:
    """A reply whose history the server had to compact to fit the answering
    model says so, so a client that deferred its own compaction stops
    deferring."""

    LONG = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"}
            for i in range(7)]

    def _force_compaction(self, monkeypatch, changed):
        import localm.inference.compact as compact
        monkeypatch.setattr(FakeEngine, "count_messages_tokens",
                            lambda self, ms: 7000 if len(ms) > 3 else 100)
        monkeypatch.setattr(compact, "compact_messages",
                            lambda ms, gen, **kw: (ms[-2:], True) if changed else (ms, False))

    def test_a_compacted_reply_carries_the_header(self, server, monkeypatch):
        client, _engines = server
        self._force_compaction(monkeypatch, changed=True)
        r = _ask(client, messages=self.LONG)
        assert r.status_code == 200
        assert r.headers.get("X-Localm-Context-Compacted") == "1"

    @pytest.mark.parametrize("grace_s", [0.0, 30.0], ids=["early-stream", "fast-path"])
    def test_a_compacted_stream_carries_the_header(self, server, monkeypatch, grace_s):
        monkeypatch.setattr(hs, "PREP_STATUS_GRACE_S", grace_s)
        client, _engines = server
        self._force_compaction(monkeypatch, changed=True)
        r = _ask(client, messages=self.LONG, stream=True)
        assert r.status_code == 200
        assert _stream_headers(r).get("X-Localm-Context-Compacted") == "1"
        assert ("X-Localm-Context-Compacted" in r.headers) is (grace_s > 0)

    def test_an_uncompacted_reply_has_no_header(self, server, monkeypatch):
        client, _engines = server
        self._force_compaction(monkeypatch, changed=False)
        r = _ask(client, messages=self.LONG)
        assert r.status_code == 200
        assert "X-Localm-Context-Compacted" not in r.headers


# --------------------------------------------------------------------------- #
#  The model_autoswitch setting                                                #
# --------------------------------------------------------------------------- #

TOOLS = cr.CapabilityNeeds(capabilities=("tool_use",))
UNMEASURED = _reg(unmeasured={}, tooly={"tool_use": True, "context_length": 32768})


class TestAutoswitchModes:
    def test_off_never_moves_a_request_with_a_confirmed_gap(self):
        d = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY,
                          resident=["tooly"], mode="off")
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.suggested is None
        assert d.gaps == {"tool_use": False}
        assert d.describe() == "kept plain (tool_use=absent); model autoswitch is off"

    def test_ask_keeps_the_model_and_names_the_one_it_would_use(self):
        d = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY, mode="ask")
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.suggested == "tooly"
        assert d.candidates == ()
        assert "tooly would answer if you switch" in d.describe()

    def test_accepting_a_suggestion_answers_with_it_and_keeps_the_reason(self):
        evicts = lambda names: {n: cr.Fit(cr.FIT_GPU, evicts_user=("plain",))  # noqa: E731
                                for n in names}
        asked = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY,
                               mode="auto", fit=evicts)
        assert (asked.resolved, asked.suggested) == ("plain", "tooly")
        d = asked.accept_suggestion()
        assert (d.resolved, d.routed, d.accepted, d.candidates, d.suggested) == (
            "tooly", True, True, ("tooly",), None)
        assert d.ask_reason == "loading it unloads plain"
        assert d.describe() == ("routed plain -> tooly (tool_use=absent); used "
                                "without asking: loading it unloads plain")

    def test_accepting_changes_nothing_without_a_suggestion_or_when_pinned(self):
        plain = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY, mode="auto")
        assert plain.accept_suggestion() is plain
        pinned = _rf.plan_route("plain", TOOLS, pinned=True, reg=TOOLS_ONLY, mode="ask")
        assert pinned.accept_suggestion() is pinned

    def test_a_suggestion_that_reads_weights_from_disk_is_never_accepted(self):
        disk = lambda names: {n: cr.Fit(cr.FIT_DISK, disk_read_bytes=8 * 1024 ** 3)  # noqa: E731
                              for n in names}
        asked = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY,
                               mode="auto", fit=disk)
        assert asked.suggested == "tooly"
        assert asked.accept_suggestion() is asked

    def test_a_suggestion_that_runs_on_the_cpu_only_is_accepted(self):
        cpu = lambda names: {n: cr.Fit(cr.FIT_CPU_ONLY) for n in names}  # noqa: E731
        asked = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY,
                               mode="auto", fit=cpu)
        d = asked.accept_suggestion()
        assert (d.resolved, d.accepted) == ("tooly", True)
        assert "CPU only" in d.ask_reason

    def test_ask_has_no_suggestion_when_nothing_qualifies(self):
        reg = _reg(a={"tool_use": False}, b={"tool_use": False})
        d = _rf.plan_route("a", TOOLS, pinned=False, reg=reg, mode="ask")
        assert d.suggested is None
        assert d.unmet == ("tool_use",)

    def test_ask_has_no_suggestion_without_a_confirmed_gap(self):
        d = _rf.plan_route("unmeasured", TOOLS, pinned=False, reg=UNMEASURED,
                          mode="ask")
        assert d.has_gap is False
        assert d.suggested is None

    def test_loaded_routes_only_to_a_resident_model(self):
        reg = _reg(plain={"tool_use": False},
                   cold={"tool_use": True, "context_length": 131072},
                   warm={"tool_use": True, "context_length": 8192})
        d = _rf.plan_route("plain", TOOLS, pinned=False, resident=["warm"], reg=reg,
                          mode="loaded")
        assert d.resolved == "warm"
        assert d.candidates == ("warm",)

    def test_loaded_stays_when_the_capable_model_is_not_loaded(self):
        d = _rf.plan_route("plain", TOOLS, pinned=False, resident=[],
                          reg=TOOLS_ONLY, mode="loaded")
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.unmet == ("tool_use",)
        assert "no loaded model provides tool_use" in d.describe()

    def test_auto_moves_on_a_confirmed_gap_only(self):
        assert _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY,
                             mode="auto").resolved == "tooly"
        assert _rf.plan_route("unmeasured", TOOLS, pinned=False, reg=UNMEASURED,
                             mode="auto").resolved == "unmeasured"

    def test_eager_also_moves_on_an_unknown_capability(self):
        d = _rf.plan_route("unmeasured", TOOLS, pinned=False, reg=UNMEASURED,
                          mode="eager")
        assert d.resolved == "tooly"
        assert d.gaps == {"tool_use": None}

    @pytest.mark.parametrize("mode", cr.AUTOSWITCH_MODES)
    def test_a_pinned_request_is_never_moved_in_any_mode(self, mode):
        d = _rf.plan_route("plain", TOOLS, pinned=True, reg=TOOLS_ONLY,
                          resident=["tooly"], mode=mode)
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.suggested is None

    def test_image_ignores_every_need_but_vision(self):
        needs = cr.CapabilityNeeds(capabilities=("tool_use",), min_context=20000)
        d = _rf.plan_route("plain", needs, pinned=False, reg=TOOLS_ONLY,
                          resident=["tooly"], mode="image")
        assert d.resolved == "plain"
        assert d.routed is False
        assert d.has_gap is False
        assert d.policy == "image"

    def test_image_moves_an_image_request_to_a_model_that_reads_images(self, tmp_path):
        (tmp_path / "seer").mkdir()
        (tmp_path / "plain").mkdir()
        proj = tmp_path / "seer" / "seer-mmproj.gguf"
        proj.write_bytes(b"GGUF")
        for name in ("plain", "seer"):
            (tmp_path / name / f"{name}.gguf").write_bytes(b"GGUF")
        reg = _reg(plain={"path": str(tmp_path / "plain" / "plain.gguf")},
                   seer={"path": str(tmp_path / "seer" / "seer.gguf"),
                         "mmproj": str(proj)})
        needs = cr.CapabilityNeeds(capabilities=("vision", "tool_use"),
                                   min_context=20000)
        d = _rf.plan_route("plain", needs, pinned=False, reg=reg, mode="image")
        assert d.resolved == "seer"
        assert d.routed is True
        assert d.gaps == {"vision": False}

    def test_image_still_reports_a_pinned_models_other_gaps(self):
        d = _rf.plan_route("plain", TOOLS, pinned=True, reg=TOOLS_ONLY, mode="image")
        assert d.resolved == "plain"
        assert d.gaps == {"tool_use": False}

    @pytest.mark.parametrize("mode", ["off", "ask"])
    def test_an_image_request_keeps_the_model_under_off_and_ask(self, mode):
        reg = _reg(plain={}, seer={"mmproj": "Z:/models/proj.gguf"})
        d = _rf.plan_route("plain", cr.CapabilityNeeds(capabilities=("vision",)),
                          pinned=False, reg=reg, mode=mode)
        assert d.resolved == "plain"
        assert d.routed is False

    def test_an_unrecognised_mode_reads_as_auto(self):
        d = _rf.plan_route("plain", TOOLS, pinned=False, reg=TOOLS_ONLY, mode="bogus")
        assert d.resolved == "tooly"
        assert d.policy == "auto"


class TestConfiguredMode:
    @pytest.mark.parametrize("raw,expected", [
        ("off", "off"), ("ASK", "ask"), (" loaded ", "loaded"),
        ("eager", "eager"), ("auto", "auto"), ("Image", "image")])
    def test_reads_the_setting(self, monkeypatch, raw, expected):
        monkeypatch.setattr("localm.config.load_config",
                            lambda: {"model_autoswitch": raw})
        assert _REAL_CONFIGURED_MODE() == expected

    @pytest.mark.parametrize("raw", [None, "", "sometimes", 3, True])
    def test_an_unreadable_value_reads_as_image(self, monkeypatch, raw):
        monkeypatch.setattr("localm.config.load_config",
                            lambda: {"model_autoswitch": raw})
        assert _REAL_CONFIGURED_MODE() == "image"

    def test_the_shipped_default_is_image_and_the_schema_offers_every_mode(self):
        from localm import config, settings_schema
        field = next(f for f in settings_schema.CORE_FIELDS
                     if f.key == "model_autoswitch")
        assert config.DEFAULT_CONFIG["model_autoswitch"] == "image"
        assert tuple(field.options) == cr.AUTOSWITCH_MODES


@pytest.fixture
def mode_server(server, monkeypatch):
    def set_mode(mode):
        monkeypatch.setattr(cr, "configured_mode", lambda: mode)
    return server, set_mode


class TestAutoswitchOverHTTP:
    def test_off_answers_with_the_loaded_model_though_a_capable_one_exists(
            self, mode_server):
        (client, engines), set_mode = mode_server
        set_mode("off")
        r = _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert "tooly" not in engines
        assert r.status_code == 200

    def test_ask_answers_with_the_loaded_model_and_header_names_the_suggestion(
            self, mode_server):
        (client, engines), set_mode = mode_server
        set_mode("ask")
        r = _ask(client, required_capabilities=["tool_use"])
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert _answering_model(engines) == ["plain"]
        assert not getattr(engines.get("tooly"), "loaded", False)
        assert blob["routed"] is False
        assert blob["pinned"] is False
        assert blob["resolved"] == "plain"
        assert blob["suggested"] == "tooly"
        assert r.status_code == 200

    def test_loaded_does_not_load_a_model_that_is_not_resident(self, mode_server):
        (client, engines), set_mode = mode_server
        set_mode("loaded")
        r = _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["plain"]
        assert "tooly" not in engines
        assert r.status_code == 200

    def test_image_keeps_the_loaded_model_for_tool_and_context_needs(
            self, mode_server):
        (client, engines), set_mode = mode_server
        set_mode("image")
        r = _ask(client, required_capabilities=["tool_use"], min_context=20000)
        assert _answering_model(engines) == ["plain"]
        assert "tooly" not in engines
        assert r.status_code == 200

    def test_image_still_answers_an_image_with_a_model_that_reads_it(
            self, vision_server, monkeypatch):
        client, engines, _ = vision_server
        monkeypatch.setattr(cr, "configured_mode", lambda: "image")
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False})
        assert r.status_code == 200
        assert _answering_model(engines) == ["seer"]

    def test_auto_still_routes_to_the_capable_model(self, mode_server):
        (client, engines), set_mode = mode_server
        set_mode("auto")
        _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["tooly"]

    def test_eager_routes_off_an_unmeasured_model(self, server_unmeasured,
                                                  monkeypatch):
        client, engines = server_unmeasured
        monkeypatch.setattr(cr, "configured_mode", lambda: "eager")
        _ask(client, required_capabilities=["tool_use"])
        assert _answering_model(engines) == ["tooly"]


class TestAskOffersTheModelThatCanReadTheAttachment:
    def test_an_image_refusal_under_ask_names_the_model_that_can_read_it(
            self, vision_server, monkeypatch):
        client, engines, _ = vision_server
        monkeypatch.setattr(cr, "configured_mode", lambda: "ask")
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False})
        assert r.status_code == 400
        assert r.headers["X-Localm-Refusal"] == "image"
        blob = json.loads(r.headers["X-Localm-Model-Routing"])
        assert blob["suggested"] == "seer"
        assert blob["routed"] is False
        assert blob["resolved"] == "plain"
        assert _answering_model(engines) == []
        assert not getattr(engines.get("seer"), "loaded", False)

    def test_a_streamed_image_refusal_under_ask_carries_the_suggestion(
            self, vision_server, monkeypatch):
        client, engines, _ = vision_server
        monkeypatch.setattr(cr, "configured_mode", lambda: "ask")
        real = hs.get_engine

        async def slow(*args, **kwargs):
            await asyncio.sleep(0.3)
            return await real(*args, **kwargs)

        monkeypatch.setattr(hs, "PREP_STATUS_GRACE_S", 0.05)
        monkeypatch.setattr(hs, "get_engine", slow)
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": True})
        assert r.status_code == 200
        errors = [json.loads(line[len("data: "):]).get("localm_error")
                  for line in r.text.splitlines() if line.startswith("data: {")]
        errors = [e for e in errors if e]
        assert errors, r.text
        assert {e["refusal"] for e in errors} == {"image"}
        assert {e["routing"]["suggested"] for e in errors} == {"seer"}
        assert _answering_model(engines) == []

    def test_an_image_refusal_under_off_suggests_nothing(
            self, vision_server, monkeypatch):
        client, _, _ = vision_server
        monkeypatch.setattr(cr, "configured_mode", lambda: "off")
        r = client.post("/v1/chat/completions",
                        json={"messages": _IMAGE_MSG, "stream": False})
        assert r.status_code == 400
        blob = json.loads(r.headers.get("X-Localm-Model-Routing", "{}"))
        assert "suggested" not in blob

    def test_prep_error_lines_carry_the_routing_object(self):
        routing = json.dumps({"resolved": "plain", "suggested": "seer"})
        lines = hs._prep_error_lines("no", 400, "plain", "id", 1,
                                     refusal="image", routing=routing)
        chunks = [json.loads(line[len("data: "):]) for line in lines
                  if line.startswith("data: {")]
        assert [c["localm_error"]["routing"]["suggested"] for c in chunks] == [
            "seer", "seer"]

    def test_prep_error_lines_omit_an_unparseable_routing_value(self):
        lines = hs._prep_error_lines("no", 400, "plain", "id", 1,
                                     refusal="image", routing="{not json")
        chunks = [json.loads(line[len("data: "):]) for line in lines
                  if line.startswith("data: {")]
        assert all("routing" not in c["localm_error"] for c in chunks)
