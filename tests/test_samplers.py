# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers (DRY, XTC, typical, top-n-sigma, adaptive-p, mirostat,
dynamic temperature) from a request down to the native chain: every field gets
there from every way in, nothing changes when none is set, and one that has no
effect or cannot run is named. ``test_samplers_native.py`` runs the real library."""

from __future__ import annotations

import ctypes
import json
from unittest.mock import MagicMock, patch

import pytest

from localm.inference import samplers as S
from localm.inference.backends.base import UnsupportedInputError
from localm.inference.backends.llamacpp import _abi, _api
from localm.inference.backends.llamacpp import llama as L
from tests._bare_llama import make_bare_llama
from tests.test_openai_chat_conformance import Served, home, sse  # noqa: F401
from tests.test_sampling_options import _capture, _llm

# One value per field that switches its family on or belongs to one that is on.
ON = {
    "dry_multiplier": 0.8, "dry_base": 1.5, "dry_allowed_length": 3,
    "dry_penalty_last_n": 256, "dry_sequence_breakers": ["\n", "§"],
    "top_n_sigma": 1.5, "typical_p": 0.9, "xtc_probability": 0.5, "xtc_threshold": 0.2,
    "dynatemp_range": 0.4, "dynatemp_exponent": 1.2, "adaptive_target": 0.55,
    "adaptive_decay": 0.8, "mirostat": 2, "mirostat_tau": 4.0, "mirostat_eta": 0.2,
}
SWITCH = {name: {S.FAMILIES[S.family_of(name)]: ON[S.FAMILIES[S.family_of(name)]]}
          for name in S.NAMES}
ALL_OFF = {**S.OFF, "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 64,
           "dry_sequence_breakers": [], "xtc_threshold": 0.1, "dynatemp_exponent": 1.0,
           "adaptive_decay": 0.9, "mirostat_tau": 5.0, "mirostat_eta": 0.1}


# The fields Ollama's own options have.
OLLAMA_HAS = {"typical_p", "mirostat", "mirostat_tau", "mirostat_eta"}


# ------------------------------------------------------------------ the table


def test_every_value_is_covered_here():
    assert set(ON) == set(ALL_OFF) == set(S.VALUES)


@pytest.mark.parametrize("family", S.FAMILIES)
def test_a_switched_on_family_comes_with_all_its_values(family):
    switch = S.FAMILIES[family]
    found = S.resolve({switch: ON[switch]}, temperature=1.0)
    assert found.used == (family,) and not found.skipped
    assert found.values == {
        **{n: v.default for n, v in S.VALUES.items() if v.family == family},
        switch: ON[switch]}


def test_off_values_and_none_switch_nothing_on():
    assert S.resolve(ALL_OFF, temperature=1.0) == S.Resolution()
    assert S.resolve(dict.fromkeys(S.NAMES), temperature=1.0) == S.Resolution()
    assert S.Resolution().header() == {}


@pytest.mark.parametrize("fields", [
    {"dry_multiplier": 0.8, "dry_penalty_last_n": 0},
    {"xtc_probability": 1.0, "xtc_threshold": 0.6},
    {"dry_base": 1.5}, {"mirostat_tau": 3.0}, {"top_n_sigma": 0.0}])
def test_a_family_llama_cpp_treats_as_off_is_off(fields):
    assert S.resolve(fields, temperature=1.0) == S.Resolution()


def test_a_dry_base_below_1_counts_as_the_usual_one():
    assert S.resolve({"dry_multiplier": 1.0, "dry_base": 0.5},
                     temperature=1.0).values["dry_base"] == 1.75


def test_at_temperature_0_only_dry_is_used_and_the_rest_named():
    found = S.resolve({"dry_multiplier": 0.8, "xtc_probability": 0.5, "typical_p": 0.9},
                      temperature=0.0)
    assert found.used == ("dry",)
    assert found.skipped == {"xtc": "temperature", "typical": "temperature"}
    assert set(found.values) == {n for n in S.NAMES if n.startswith("dry_")}
    assert json.loads(found.header()["X-Localm-Samplers"]) == {
        "used": ["dry"], "skipped": {"typical": "temperature", "xtc": "temperature"}}


def test_mirostat_names_the_cuts_it_leaves_out():
    found = S.resolve({"mirostat": 2, "dry_multiplier": 0.8}, temperature=1.0,
                      truncation={"top_k": 40, "top_p": 0.9, "min_p": None})
    assert found.used == ("dry", "mirostat")
    assert found.skipped == {"top_k": "mirostat", "top_p": "mirostat"}
    neutral = S.resolve({"mirostat": 1}, temperature=1.0,
                        truncation={"top_k": 0, "top_p": 1.0, "min_p": 0.0})
    assert neutral.skipped == {}


@pytest.mark.parametrize("name", ["typical_p", "xtc_probability", "top_n_sigma",
                                  "dynatemp_range", "adaptive_target"])
def test_mirostat_with_a_sampler_it_replaces_is_refused_by_name(name):
    with pytest.raises(S.SamplerConflictError) as exc:
        S.resolve({"mirostat": 2, name: ON[name]}, temperature=1.0)
    assert "mirostat: 0" in str(exc.value) and f"{name}: {S.OFF[name]:g}" in str(exc.value)


@pytest.mark.parametrize("bad", [[""], ["a\0b"], ["x" * 41], ["\ud800"], "text",
                                 [str(i) for i in range(65)]])
def test_unusable_breakers_are_named(bad):
    assert S.breakers_problem(bad)


def test_usable_breakers_pass():
    assert S.breakers_problem([]) is None
    assert S.breakers_problem(["\n"] * 100 + ["x" * 40]) is None


# ------------------------------------------------------------------ the DRY argument list


class _Lib:
    def __init__(self, path):
        self._name = str(path)


@pytest.fixture
def dry_runtime(tmp_path, monkeypatch):
    """``make(version, marker)``: a runtime of that ggml version in a folder with
    that marker (None for no marker), as the one loaded."""
    def make(version, marker="cpu b13361"):
        if marker is not None:
            (tmp_path / ".localm-backend").write_text(marker + "\n", encoding="utf-8")
        monkeypatch.setattr(_abi, "_ggml_version", lambda lib: version)
        monkeypatch.setattr(_abi, "_detected_dry_arity", None)
        return _Lib(tmp_path / "llama.dll")
    return make


@pytest.mark.parametrize("version, marker, expected", [
    ((0, 18, 0), "vulkan b10250", 8), ((0, 10, 1), "cpu b9000", 8),
    ((0, 18, 2), "cpu b10320", 7), ((0, 19, 0), "cpu b10318", 7),
    ((1, 3, 0), "amd-rocm b1415-cpu-b13614", 7),
    ((0, 18, 1), "cpu b10273", 0), (None, "cpu b13361", 0),
    ((1, 3, 0), "custom", 0), ((1, 3, 0), None, 0)])
def test_the_argument_list_is_known_only_for_a_certain_runtime(
        dry_runtime, version, marker, expected):
    assert _abi.dry_arity(dry_runtime(version, marker)) == expected


def _native_dry(monkeypatch, arity):
    fn = MagicMock(return_value=77)
    lib = MagicMock(llama_sampler_init_dry=fn)
    monkeypatch.setattr(_api, "load_lib", lambda: lib)
    monkeypatch.setattr(_abi, "_detected_dry_arity", arity)
    return fn, lambda: _api.llama_sampler_init_dry(5, 0.8, 1.75, 2, 64, ["\n", ":"], 4096)


@pytest.mark.parametrize("arity, lead", [(7, [5]), (8, [5, 4096])])
def test_the_call_matches_the_argument_list(monkeypatch, arity, lead):
    fn, call = _native_dry(monkeypatch, arity)
    assert call() == 77
    args = fn.call_args.args
    assert list(args[:len(lead)]) == lead and len(args) == len(fn.argtypes) == arity
    assert args[len(lead):len(lead) + 4] == (0.8, 1.75, 2, 64)
    assert list(args[-2]) == [b"\n", b":"] and args[-1] == 2
    assert fn.argtypes[-6:-2] == [ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int32]


def test_an_unknown_argument_list_is_never_called(monkeypatch):
    fn, call = _native_dry(monkeypatch, 0)
    with pytest.raises(RuntimeError, match="not known"):
        call()
    fn.assert_not_called()
    assert "dry" not in _api.supported_samplers()


def test_a_missing_function_is_a_missing_family(monkeypatch):
    lib = MagicMock(spec=["llama_sampler_init_xtc", "llama_sampler_init_mirostat"])
    monkeypatch.setattr(_api, "load_lib", lambda: lib)
    assert _api.supported_samplers() == ("xtc",)


# ------------------------------------------------------------------ the chain


def _chain(samplers=None, supported=tuple(S.FAMILIES), api=None, **kw):
    """The stages ``_build_sampler`` adds, each as ``(function, arguments)``."""
    api = api or MagicMock()
    made = {}

    def recorder(name):
        def make(*args, **kwargs):
            handle = f"{name}#{len(made)}"
            made[handle] = (name.removeprefix("llama_sampler_init_"), args, kwargs)
            return handle
        return make
    for name in dir(_api):
        if name.startswith("llama_sampler_init_"):
            getattr(api, name).side_effect = recorder(name)
    api.has_rejection_sampling.return_value = True
    api.has_penalties_sampler.return_value = True
    api.supported_samplers.return_value = supported
    api.llama_vocab_n_tokens.return_value = 32000
    with patch.object(L, "api", api):
        args = {"vocab": 1, "temperature": 0.7, "seed": 9, "window": 4096, **kw}
        built = L._build_sampler(samplers=samplers, **args)
    stages = [made[c.args[1]] for c in api.llama_sampler_chain_add.call_args_list]
    return [(name, args) for name, args, _ in stages], api, built


def _values(**fields):
    return S.resolve(fields, temperature=0.7).values


@pytest.mark.parametrize("temperature", [0.7, 0.0])
@pytest.mark.parametrize("nothing", [None, {}])
def test_nothing_set_builds_the_chain_as_before(temperature, nothing):
    stages, api, _ = _chain(nothing, temperature=temperature, repeat_penalty=1.1,
                            history=[1, 2, 3])
    head = [("penalties", (64, 1.1, 0.0, 0.0))]
    assert stages == head + ([("greedy", ())] if temperature == 0 else [
        ("top_k", (40,)), ("top_p", (0.95, 1)), ("min_p", (0.05, 1)), ("temp", (0.7,)),
        ("dist", (9,))])
    api.llama_sampler_accept.assert_not_called()
    api.supported_samplers.assert_not_called()


def test_the_stages_stand_in_llama_cpps_order():
    stages, _, _ = _chain(_values(**{k: v for k, v in ON.items()
                                     if not k.startswith("mirostat")}), repeat_penalty=1.1)
    assert [name for name, _ in stages] == [
        "penalties", "dry", "top_n_sigma", "top_k", "min_p", "typical", "top_p", "min_p",
        "xtc", "temp_ext", "adaptive_p"]
    assert stages[4] == ("min_p", (1e-30, 1))
    by_name = dict(stages)
    assert by_name["dry"] == (1, 0.8, 1.5, 3, 256, ["\n", "§"], 4096)
    assert by_name["top_n_sigma"] == (1.5,) and by_name["typical"] == (0.9, 1)
    assert by_name["xtc"] == (0.5, 0.2, 1, 9)
    assert by_name["temp_ext"] == (0.7, 0.4, 1.2)
    assert by_name["adaptive_p"] == (0.55, 0.8, 9)


@pytest.mark.parametrize("version, last", [
    (1, ("mirostat", (32000, 9, 4.0, 0.2))), (2, ("mirostat_v2", (9, 4.0, 0.2)))])
def test_mirostat_keeps_dry_and_the_penalties(version, last):
    stages, _, _ = _chain(_values(mirostat=version, mirostat_tau=4.0, mirostat_eta=0.2,
                                  dry_multiplier=0.8), repeat_penalty=1.1)
    assert [name for name, _ in stages[:2]] == ["penalties", "dry"]
    assert stages[2:] == [("min_p", (1e-30, 1)), ("temp", (0.7,)), last]


@pytest.mark.parametrize("asked, window, used", [
    (64, 4096, 64), (-1, 4096, 4096), (2_000_000_000, 4096, 4096)])
def test_dry_looks_back_no_further_than_the_window(asked, window, used):
    stages, api, _ = _chain(_values(dry_multiplier=0.8, dry_penalty_last_n=asked),
                            window=window, history=list(range(5000)))
    assert dict(stages)["dry"][4] == used
    told = [c.args[1] for c in api.llama_sampler_accept.call_args_list]
    assert told == list(range(5000 - used, 5000))


def test_dry_is_not_told_the_prompt_under_a_grammar():
    _, api, _ = _chain(_values(dry_multiplier=0.8), grammar='root ::= "x"', history=[1, 2])
    api.llama_sampler_accept.assert_not_called()


def test_adaptive_p_takes_the_grammar_into_the_chain():
    stages, _, built = _chain(_values(adaptive_target=0.5), grammar='root ::= "x"')
    assert stages[0][0] == "grammar" and not isinstance(built, L._GrammarSampler)
    stages, _, built = _chain(_values(xtc_probability=0.5), grammar='root ::= "x"')
    assert stages[0][0] != "grammar" and isinstance(built, L._GrammarSampler)


def test_a_sampler_the_runtime_lacks_stops_the_reply_and_frees_the_chain():
    for grammar, freed in ((None, 1), ('root ::= "x"', 2)):
        api = MagicMock()
        with pytest.raises(UnsupportedInputError, match="dry_multiplier.*setup-llama --force"):
            _chain(_values(dry_multiplier=0.8), supported=("xtc",), api=api, grammar=grammar)
        api.llama_sampler_init_dry.assert_not_called()
        gone = [c.args[0] for c in api.llama_sampler_free.call_args_list]
        assert api.llama_sampler_chain_init.return_value in gone and len(gone) == freed


def test_an_encoder_decoder_model_does_not_count_its_prompt(monkeypatch):
    built = {}

    def build(**kw):
        built.update(kw)
        raise ZeroDivisionError
    api = MagicMock()
    api.llama_encode.return_value = 0
    monkeypatch.setattr(L, "api", api)
    monkeypatch.setattr(L, "_build_sampler", build)
    llm = make_bare_llama(_model_ptr=1, _ctx_ptr=1, is_encoder_decoder=True,
                          encoder_input_limit=512)
    monkeypatch.setattr(llm, "encoder_tokens", lambda messages: [4, 5, 6])
    monkeypatch.setattr(llm, "_decoder_start_token", lambda: 0)
    values = _values(dry_multiplier=0.8)
    with pytest.raises(ZeroDivisionError):
        list(llm._generate_encoder_decoder([{"role": "user", "content": "x"}], 8, 0.7, 40,
                                           0.9, 1.0, sampling={"samplers": values}))
    assert built["samplers"] == values and built["window"] == 4096
    assert "history" not in built


@pytest.mark.parametrize("path, message", [
    ("_generate", "hi"), ("_generate_encoder_decoder", "hi"), ("_generate_image", None)])
def test_every_generation_path_gets_the_samplers(monkeypatch, path, message):
    llm = _llm(monkeypatch, is_encoder_decoder=path == "_generate_encoder_decoder")
    if message is None:
        llm._mtmd = object()
        message = [{"type": "text", "text": "what"}, {
            "type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    seen = _capture(llm, monkeypatch, path)
    values = _values(xtc_probability=0.5)
    llm.create_chat_completion([{"role": "user", "content": message}], samplers=values)
    assert seen["sampling"] == {"samplers": values}


def test_the_slot_path_hands_over_prompt_and_window(monkeypatch):
    class _Built(Exception):
        pass
    built = {}

    def build(**kw):
        built.update(kw)
        raise _Built()
    monkeypatch.setattr(L, "_build_sampler", build)
    llm = make_bare_llama(_model_ptr=1, _slots=MagicMock(), _n_ctx_max=8192)
    values = _values(dry_multiplier=0.8)
    with pytest.raises(_Built):
        list(llm._generate([4, 5, 6], 8, 0.7, 40, 0.9, 1.0, sampling={"samplers": values}))
    assert built["history"] == [4, 5, 6] and built["window"] == 8192
    assert built["samplers"] == values


def test_a_diffusion_model_refuses_them(monkeypatch):
    llm = _llm(monkeypatch, is_diffusion=True)
    with pytest.raises(UnsupportedInputError, match="diffusion"):
        llm.create_chat_completion([{"role": "user", "content": "hi"}],
                                   samplers=_values(xtc_probability=0.5))


# ------------------------------------------------------------------ backends


def _gguf(families, diffusion=False):
    from localm.inference.backends.gguf import GgufBackend

    class _Backend(GgufBackend):
        is_diffusion = diffusion
    backend = _Backend.__new__(_Backend)
    backend._samplers = families
    return backend


def test_a_gguf_model_refuses_what_its_runtime_reported_missing():
    values = _values(dry_multiplier=0.8, xtc_probability=0.5)
    assert _gguf(frozenset(S.FAMILIES)).unsupported_sampling(values) == []
    assert _gguf(None).unsupported_sampling(values) == []
    backend = _gguf(frozenset({"xtc"}))
    refused = backend.unsupported_sampling(values)
    assert refused and all(n.startswith("dry_") for n in refused)
    assert "localm setup-llama --force" in backend.sampler_refusal(refused)
    diffusion = _gguf(frozenset(S.FAMILIES), diffusion=True)
    assert diffusion.unsupported_sampling(values) == list(values)
    assert diffusion.sampler_refusal(refused) is None


def test_hugging_face_takes_typical_only_and_exllama_none():
    from localm.inference.backends.hf import HFBackend
    from localm.plugins.builtin.exllama.backend import ExllamaBackend
    values = {**_values(typical_p=0.9, xtc_probability=0.5), "min_p": 0.1}
    assert HFBackend.unsupported_sampling(MagicMock(), values) == [
        "xtc_probability", "xtc_threshold"]
    assert ExllamaBackend.unsupported_sampling(MagicMock(), values) == [
        "typical_p", "xtc_probability", "xtc_threshold"]


@pytest.mark.parametrize("asked", [0.0, 0.5])
def test_hugging_face_gets_a_typical_p_transformers_takes(asked):
    from localm.inference.backends.hf import HFBackend
    backend = HFBackend.__new__(HFBackend)
    backend._runner = MagicMock(last_done={})
    backend._runner.chat_stream.return_value = iter(())
    with patch.object(HFBackend, "loaded", property(lambda self: True)):
        list(backend.chat_stream([{"role": "user", "content": "hi"}],
                                 samplers={"typical_p": asked}))
    sent = backend._runner.chat_stream.call_args.kwargs["typical_p"]
    assert sent == max(asked, 1e-6)
    process = pytest.importorskip("transformers").generation.logits_process
    process.TypicalLogitsWarper(mass=sent)


def test_the_gguf_worker_passes_them_on():
    from localm.inference.backends.llamacpp._worker import GgufWorker
    worker = GgufWorker("m.gguf", None, 512, 0, None, 512)
    worker._llm = MagicMock()
    worker._llm.create_chat_completion.return_value = iter(())
    list(worker.chat_stream([{"role": "user", "content": "hi"}], samplers={"typical_p": 0.9}))
    assert worker._llm.create_chat_completion.call_args.kwargs["samplers"] == {"typical_p": 0.9}


def test_a_speech_model_uses_its_own_values():
    from localm.inference.backends.llamacpp import mtmd_gen as G
    keys = {G._META_XTC_PROBABILITY: "0.5", G._META_XTC_THRESHOLD: "0.2",
            G._META_MIROSTAT: "2", G._META_MIROSTAT_TAU: "3.5"}
    found = G.sampling_params_from_meta(keys.get)
    assert (found.xtc_probability, found.xtc_threshold) == (0.5, 0.2)
    assert (found.mirostat, found.mirostat_tau, found.mirostat_eta) == (2, 3.5, 0.1)
    assert G._META_UNAPPLIED == ("general.sampling.sequence",)


# ------------------------------------------------------------------ the ways in


def _served(refused=(), **kw):
    served = Served(refused=refused, **kw)
    served.engine.sampler_refusal.return_value = None
    return served


def _sent(served):
    return served.kwargs.get("samplers")


@pytest.mark.parametrize("name", S.NAMES)
def test_every_field_reaches_the_model_from_every_way_in(home, name):  # noqa: F811
    served = _served()
    fields = {**SWITCH[name], name: ON[name], "temperature": 1.0}
    expected = S.resolve(fields, temperature=1.0).values
    assert expected[name] == ON[name]
    assert served.chat(**fields).status_code == 200
    assert _sent(served) == expected
    assert served.complete(**fields).status_code == 200
    assert _sent(served) == expected
    r = served.client.post("/v1/responses", json={"model": "conf-model", "input": "hi", **fields})
    assert r.status_code == 200, r.text
    assert _sent(served) == expected
    r = served.client.post("/v1/messages", json={
        "model": "conf-model", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}],
        **fields})
    assert r.status_code == 200, r.text
    assert _sent(served) == expected
    if name in OLLAMA_HAS:
        for path, body in (("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/api/generate", {"prompt": "hi", "raw": True})):
            r = served.client.post(path, json={
                "model": "conf-model", "stream": False, "options": fields, **body})
            assert r.status_code == 200, r.text
            assert _sent(served) == expected
            assert S.report_from_header(r.headers["X-Localm-Samplers"])["used"]


def test_the_ollama_options_that_exist_there_are_taken():
    from localm.inference.ollama_protocol import options_to_fields
    options = {"mirostat": 2, "mirostat_tau": 4.0, "mirostat_eta": 0.2, "typical_p": 0.9,
               "min_p": 0.1}
    assert options_to_fields(options) == (options, [], [])


@pytest.mark.parametrize("refused", [(), S.NAMES])
def test_off_values_are_never_refused_and_change_nothing(home, refused):  # noqa: F811
    served = _served(refused)
    for call in (served.chat, served.complete):
        r = call(**ALL_OFF)
        assert r.status_code == 200, r.text
        assert "samplers" not in served.kwargs
        assert "X-Localm-Samplers" not in r.headers


def test_the_reply_says_what_was_used_and_what_was_not(home):  # noqa: F811
    served = _served()
    fields = {"dry_multiplier": 0.8, "xtc_probability": 0.5, "temperature": 0}
    expected = {"used": ["dry"], "skipped": {"xtc": "temperature"}}
    for call in (served.chat, served.complete):
        for stream in (False, True):
            r = call(stream=stream, **fields)
            assert S.report_from_header(r.headers["X-Localm-Samplers"]) == expected
            if stream:
                sse(r)
            assert set(_sent(served)) == {n for n in S.NAMES if n.startswith("dry_")}


@pytest.mark.parametrize("kind, header, expected", [
    ("application/json", None, {"used": [], "skipped": {"dry": "peer"}}),
    ("application/json", '{"used":["dry"],"skipped":{}}', {"used": ["dry"], "skipped": {}}),
    ("text/event-stream", None, None)])
def test_a_reply_of_another_localm_that_does_not_know_them(
        home, monkeypatch, kind, header, expected):  # noqa: F811
    from fastapi import Response

    from localm import peer_routing
    route = peer_routing.PeerRoute(model="conf-model", instance_id="p", host="127.0.0.1",
                                   port=8123, scheme="http", api_key="stand-in-key")
    monkeypatch.setattr(peer_routing, "get_route", lambda name: route)

    async def forward(*args, **kwargs):
        return Response("{}", media_type=kind,
                        headers={"X-Localm-Samplers": header} if header else None)
    monkeypatch.setattr(peer_routing, "forward", forward)
    served = _served()
    for call in (served.chat, served.complete):
        r = call(dry_multiplier=0.8)
        assert S.report_from_header(r.headers.get("X-Localm-Samplers")) == expected
        assert header or "X-Localm-Samplers" not in call().headers
    assert served.calls == []


def test_the_temperature_from_settings_decides_when_the_request_names_none(home):  # noqa: F811
    from localm.config import update_config
    served = _served()
    update_config(lambda cfg: cfg.update(temperature=0.0))
    r = served.chat(xtc_probability=0.5)
    assert S.report_from_header(r.headers["X-Localm-Samplers"])["skipped"] == {
        "xtc": "temperature"}


def test_a_model_that_cannot_refuses_by_name(home):  # noqa: F811
    served = _served(refused=[n for n in S.NAMES if n != "typical_p"])
    for call in (served.chat, served.complete):
        r = call(dry_multiplier=0.8, xtc_probability=0.5, temperature=1)
        assert r.status_code == 400
        assert ("cannot use dry_multiplier and xtc_probability. Leave them out"
                in r.json()["detail"])
    assert served.calls == []
    served.engine.sampler_refusal.return_value = S.runtime_refusal(["dry_multiplier"])
    r = served.chat(dry_multiplier=0.8, temperature=1)
    assert r.status_code == 400 and "localm setup-llama --force" in r.json()["detail"]


def test_two_that_cannot_run_together_are_a_400(home):  # noqa: F811
    r = _served().chat(mirostat=2, xtc_probability=0.5, temperature=1)
    assert r.status_code == 400 and "mirostat: 0" in r.json()["detail"]


@pytest.mark.parametrize("name", [n for n, v in S.VALUES.items()
                                  if v.low is not None or v.high is not None])
def test_a_value_outside_the_table_limits_is_a_422_that_names_it(home, name):  # noqa: F811
    served, value = _served(), S.VALUES[name]
    for limit, step in ((value.low, -1), (value.high, 1)):
        if limit is None:
            continue
        r = served.chat(**{name: limit + step})
        assert r.status_code == 422 and name in r.text
        assert served.chat(**{name: limit}).status_code == 200


def test_unusable_breakers_are_a_422(home):  # noqa: F811
    r = _served().chat(dry_sequence_breakers=[""])
    assert r.status_code == 422 and "dry_sequence_breakers" in r.text


# ------------------------------------------------------------------ an attached terminal


def _attached(monkeypatch, headers=None, first=None):
    from localm.inference.http_engine import HttpEngine
    import requests
    sent = {}
    lines = ([json.dumps(first)] if first else []) + [
        json.dumps({"choices": [{"delta": {"content": "ok"}}]})]

    class _Resp:
        status_code = 200

        def __init__(self):
            self.headers = headers or {}

        def iter_lines(self, decode_unicode=True):
            return iter([f"data: {line}" for line in lines])

    def post(url, json=None, **kw):
        sent.update(json)
        return _Resp()
    monkeypatch.setattr(requests, "post", post)
    engine = HttpEngine("http://127.0.0.1:1/v1", model="m")
    text = "".join(engine.chat_stream([{"role": "user", "content": "hi"}], samplers=ON))
    assert text == "ok"
    return engine, sent


def test_the_attached_engine_sends_every_field_and_reads_the_report(monkeypatch):
    report = {"used": ["dry"], "skipped": {"xtc": "temperature"}}
    engine, sent = _attached(monkeypatch, {"X-Localm-Samplers": json.dumps(report)})
    assert {k: sent[k] for k in ON} == ON
    assert engine.sampler_report == report
    engine, _ = _attached(monkeypatch, first={
        "choices": [{"delta": {}}], "localm_headers": {"X-Localm-Samplers": json.dumps(report)}})
    assert engine.sampler_report == report
    engine, _ = _attached(monkeypatch)
    assert engine.sampler_report is None


def test_a_reply_from_another_localm_keeps_the_report(monkeypatch):
    import asyncio

    from localm import peer_routing
    from tests.test_peer_routing import _FakePeerResponse, _FakeRequest
    answer = _FakePeerResponse()
    answer.headers["X-Localm-Samplers"] = '{"used":["dry"],"skipped":{}}'
    monkeypatch.setattr("requests.post", lambda *a, **k: answer)
    assert S.HEADER in peer_routing._PEER_REPLY_HEADERS
    route = peer_routing.PeerRoute(model="m", instance_id="p", host="127.0.0.1",
                                   port=8123, scheme="http", api_key="stand-in-key")

    def headers():
        return asyncio.run(peer_routing.forward(
            route, _FakeRequest(b"{}"), "/v1/chat/completions", headers={"X-Own": "1"})).headers
    assert headers()["X-Localm-Samplers"] == '{"used":["dry"],"skipped":{}}'
    assert headers()["X-Own"] == "1"
    del answer.headers["X-Localm-Samplers"]
    assert "X-Localm-Samplers" not in headers()
