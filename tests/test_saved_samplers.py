# SPDX-License-Identifier: AGPL-3.0-or-later
"""The sampler values saved in Settings: they reach localm's own chat (the page,
``localm run``, chat jobs) and nothing else, a request's own samplers come first, and
what is not used is named."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import localm.config as cfg
from localm.cli import samplers as C
from localm.inference import samplers as S
from localm.inference.http_engine import HttpEngine
from localm.inference.saved_samplers import (
    SamplerUnsupportedError, choose, own_chat, saved_values,
)
from localm.sampler_values import SAVED_DEFAULTS
from localm.settings_schema import CORE_FIELDS, Widget, validate_update
from tests.test_openai_chat_conformance import home, sse  # noqa: F401
from tests.test_samplers import _sent, _served

DRY = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2,
       "dry_penalty_last_n": 1024, "dry_sequence_breakers": ["\n", ":", '"', "*"]}
XTC = {"xtc_probability": 0.5, "xtc_threshold": 0.1}
ASK = {"sampler_options": {"use_saved": True}}
HI = [{"role": "user", "content": "hi"}]


def _save(**values):
    cfg.update_config(lambda c: c.update(validate_update(values)))


def _saved(**values):
    return {**S.SAVED_DEFAULTS, **values}


def _engine(refused=(), name="some-model", refusal=None):
    engine = MagicMock(spec=["unsupported_sampling", "sampler_refusal", "display_name",
                             "model_path", "chat_stream", "supports_grammar"])
    engine.display_name, engine.model_path, engine.supports_grammar = name, "", False
    engine.unsupported_sampling.side_effect = lambda o: [n for n in o if n in refused]
    engine.sampler_refusal.side_effect = refusal or (lambda names: None)
    engine.chat_stream.side_effect = lambda messages, **kw: iter(["ok"])
    return engine


# ------------------------------------------------------------------ the settings


def test_every_value_is_a_setting_that_is_off(home):  # noqa: F811
    assert set(S.SAVED_DEFAULTS) == set(S.NAMES) | {"min_p"} == set(S.START)
    assert {n: cfg.DEFAULT_CONFIG[n] for n in S.SAVED_DEFAULTS} == S.SAVED_DEFAULTS
    fields = {f.key: f for f in CORE_FIELDS}
    assert all(fields[n].widget == Widget.HIDDEN for n in S.SAVED_DEFAULTS)
    assert S.resolve({}, temperature=1.0, saved=saved_values()) == S.Resolution()


@pytest.mark.parametrize("family", S.FAMILIES)
def test_the_main_value_alone_switches_a_family_on(family):
    switch = S.FAMILIES[family]
    found = S.resolve({}, temperature=1.0, saved=_saved(**{switch: S.START[switch]}))
    assert found.used == (family,) and not found.skipped
    assert found.values == {n: S.START[n] for n, v in S.VALUES.items() if v.family == family}


@pytest.mark.parametrize("name, given, stored", [
    ("dry_multiplier", "0.8", 0.8), ("dry_penalty_last_n", "-1", -1), ("mirostat", "2", 2),
    ("dry_sequence_breakers", '["\\n", "a", "a"]', ["\n", "a"]), ("typical_p", 0.9, 0.9),
    ("min_p", "0", 0.0), ("min_p", "", None), ("min_p", None, None)])
def test_a_usable_value_is_stored_in_its_type(name, given, stored):
    got = validate_update({name: given})[name]
    assert got == stored and type(got) is type(stored)


@pytest.mark.parametrize("name, given, words", [
    ("mirostat", "3", "must be 2 or less"), ("mirostat", "1.5", "whole number"),
    ("xtc_probability", "-1", "must be 0 or more"), ("dry_base", "nan", "must be a number"),
    ("dry_multiplier", None, "must be a number"), ("min_p", "2", "must be 1 or less"),
    ("dry_sequence_breakers", "a,b", "JSON list"), ("dry_sequence_breakers", '[""]', "empty")])
def test_an_unusable_value_is_refused_by_name(name, given, words):
    with pytest.raises(ValueError, match=f"^{name}: .*{words}"):
        validate_update({name: given})


@pytest.mark.parametrize("name", SAVED_DEFAULTS)
def test_the_default_setting_is_the_samplers_own_value(name):
    assert repr(cfg.DEFAULT_CONFIG.get(name, "missing")) == repr(SAVED_DEFAULTS[name])


def test_a_broken_value_in_the_file_is_left_out_with_a_warning(caplog):
    with caplog.at_level("WARNING", logger="localm"):
        found = saved_values({"dry_multiplier": "strong", "xtc_probability": 0.5})
    assert found == _saved(xtc_probability=0.5)
    assert "dry_multiplier in config.json" in caplog.text


def test_a_whole_number_written_with_a_point_is_stored_as_a_whole_number():
    found = saved_values({"dry_multiplier": 0.8, "dry_allowed_length": 2.0,
                          "dry_penalty_last_n": 1024.0})
    for name, value in (("dry_allowed_length", 2), ("dry_penalty_last_n", 1024)):
        assert found[name] == value and type(found[name]) is int


# ------------------------------------------------------------------ what they come to


def test_one_value_in_the_request_owns_its_whole_family():
    saved = _saved(**{**DRY, "dry_base": 3.0}, **XTC)
    found = S.resolve({"dry_multiplier": 0.4}, temperature=1.0, saved=saved)
    assert found.used == ("dry", "xtc")
    assert found.values["dry_base"] == 1.75 and found.values["dry_penalty_last_n"] == 64
    off = S.resolve({"dry_multiplier": 0}, temperature=1.0, saved=saved)
    assert off.used == ("xtc",) and not off.skipped


@pytest.mark.parametrize("asked, saved, used, skipped", [
    ({}, {"mirostat": 2, **XTC, **DRY}, ("dry", "mirostat"), {"xtc": "mirostat"}),
    ({"mirostat": 1}, {**XTC}, ("mirostat",), {"xtc": "mirostat"}),
    ({"xtc_probability": 0.3}, {"mirostat": 2, "typical_p": 0.9}, ("typical", "xtc"),
     {"mirostat": "xtc"}),
    ({}, {"dry_multiplier": 0.8, "dry_penalty_last_n": 0}, (), {"dry": "dry_penalty_last_n"}),
    ({}, {"min_p": 0.1}, ("min_p",), {}),
    ({}, {"min_p": 0.1, "mirostat": 2}, ("mirostat",), {"min_p": "mirostat"})])
def test_saved_ones_that_cannot_run_together_are_named(asked, saved, used, skipped):
    found = S.resolve(asked, temperature=1.0, saved=_saved(**saved))
    assert found.used == used and found.skipped == skipped


def test_at_temperature_0_a_saved_dry_still_works():
    found = S.resolve({}, temperature=0, saved=_saved(**DRY, **XTC, min_p=0.1))
    assert found.used == ("dry",)
    assert found.skipped == {"xtc": "temperature", "min_p": "temperature"}


def test_the_requests_min_p_counts_before_the_saved_one():
    for asked, expected in ((0.0, 0.0), (0.3, 0.3), (None, 0.1)):
        found = S.resolve({}, temperature=1.0, truncation={"min_p": asked},
                          saved=_saved(min_p=0.1))
        assert found.min_p == expected and found.used == ("min_p",)


def test_what_the_model_cannot_run(home):  # noqa: F811
    _save(**XTC, min_p=0.1)
    engine = _engine(refused=("xtc_probability", "xtc_threshold", "dry_multiplier", "min_p"))
    found = choose(engine, {"typical_p": 0.9}, temperature=1.0, use_saved=True)
    assert found.used == ("typical",) and found.min_p is None
    assert found.skipped == {"xtc": "model", "min_p": "model"}
    with pytest.raises(SamplerUnsupportedError, match="'some-model' cannot use dry_multiplier"):
        choose(engine, {"dry_multiplier": 0.8}, temperature=1.0, use_saved=True)
    found = choose(engine, {"dry_multiplier": 0.8}, temperature=1.0, skip_unsupported=True)
    assert found.values == {} and found.skipped == {"dry": "model"}
    engine = _engine(refused=("dry_multiplier",), refusal=S.runtime_refusal)
    found = choose(engine, {"dry_multiplier": 0.8}, temperature=1.0, skip_unsupported=True)
    assert found.skipped == {"dry": "runtime"}


def test_a_mirostat_the_model_cannot_run_keeps_nothing_else_out(home):  # noqa: F811
    _save(mirostat=2, typical_p=0.9, min_p=0.1)
    engine = _engine(refused=("mirostat", "mirostat_tau", "mirostat_eta"))
    found = choose(engine, {}, temperature=1.0, truncation={"top_k": 5}, use_saved=True)
    assert found.used == ("typical", "min_p") and found.skipped == {"mirostat": "model"}
    assert found.options() == {"samplers": {"typical_p": 0.9}, "min_p": 0.1}


@pytest.mark.parametrize("saved, temperature", [({}, 0), ({"mirostat": 2}, 1.0)])
def test_a_text_diffusion_model_never_gets_a_saved_min_p(home, saved, temperature):  # noqa: F811
    from localm.inference.backends.gguf import GgufBackend
    _save(min_p=0.05, **saved)
    engine = GgufBackend.__new__(GgufBackend)
    engine.display_name = "d"
    with patch.object(GgufBackend, "is_diffusion", property(lambda self: True)):
        found = own_chat(engine, temperature=temperature)
    assert found.options() == {} and found.skipped["min_p"] == "model"


def test_a_companion_value_alone_owns_its_family_too(home):  # noqa: F811
    _save(**XTC)
    served = _served()
    r = served.chat(temperature=1.0, xtc_threshold=0.3, **ASK)
    assert _sent(served) is None
    assert json.loads(r.headers["X-Localm-Samplers"]) == {
        "used": [], "skipped": {"xtc": "xtc_probability"}}
    assert served.chat(temperature=1.0, xtc_threshold=7, **ASK).status_code == 422
    assert served.chat(temperature=1.0, xtc_threshold=7).status_code == 200


# ------------------------------------------------------------------ who gets them


def test_only_a_chat_request_that_asks_gets_them(home):  # noqa: F811
    _save(**DRY, **XTC, min_p=0.1)
    served = _served()
    r = served.chat(temperature=1.0, **ASK)
    assert _sent(served) == {**DRY, **XTC} and served.kwargs["min_p"] == 0.1
    assert json.loads(r.headers["X-Localm-Samplers"]) == {
        "used": ["dry", "min_p", "xtc"], "skipped": {}}
    post = served.client.post
    for reply in (
            lambda: served.chat(), lambda: served.complete(), lambda: served.complete(**ASK),
            lambda: served.chat(sampler_options={}),
            lambda: post("/v1/messages", json={"model": "conf-model", "max_tokens": 9,
                                               "messages": HI, **ASK}),
            lambda: post("/v1/responses", json={"model": "conf-model", "input": "hi", **ASK}),
            lambda: post("/api/chat", json={"model": "conf-model", "messages": HI, **ASK})):
        before = len(served.calls)
        r = reply()
        assert r.status_code == 200, r.text
        assert len(served.calls) == before + 1
        assert _sent(served) is None and "min_p" not in served.kwargs
        assert "X-Localm-Samplers" not in r.headers


def test_a_request_with_a_sampler_of_its_own_gets_only_that_one(home):  # noqa: F811
    _save(**DRY, min_p=0.1)
    served = _served()
    for call in (served.chat, served.complete):
        assert call(temperature=1.0, typical_p=0.9).status_code == 200
        assert _sent(served) == {"typical_p": 0.9} and "min_p" not in served.kwargs


@pytest.fixture
def slow_settings(home, monkeypatch):  # noqa: F811
    """config.json takes longer to read than the event loop waits, from the moment a
    request has its engine."""
    import time

    import localm.inference.http_server as hs
    monkeypatch.setattr(cfg, "LOOP_KEPT_MAX_AGE_S", 0.0)
    monkeypatch.setattr(cfg, "LOOP_READ_WAIT_S", 0.05)
    monkeypatch.setattr(cfg, "LOOP_FRESH_READ_WAIT_S", 0.05)
    read, get_engine, slow = cfg._read_json_checked, hs.get_engine, []

    def reading(path, *args, **kw):
        if slow and Path(path).name == "config.json":
            time.sleep(0.4)
        return read(path, *args, **kw)

    async def getting(*args, **kw):
        engine = await get_engine(*args, **kw)
        slow.append(True)
        return engine
    monkeypatch.setattr(cfg, "_read_json_checked", reading)
    monkeypatch.setattr(hs, "get_engine", getting)
    cfg._loop_reads_invalidate()
    yield slow
    slow.clear()
    cfg._loop_reads_invalidate()


@pytest.mark.parametrize("saved, sent", [({}, None), (DRY, DRY)])
def test_a_slow_settings_read_is_waited_for(slow_settings, saved, sent):
    _save(temperature=0.9, **saved)
    served = _served()
    ask = {"sampler_options": {"use_saved": True, "skip_unsupported": True}}
    r = served.chat(**ask)
    assert slow_settings and r.status_code == 200, r.text
    assert _sent(served) == sent
    slow_settings.clear()
    r = served.complete(min_p=0.1)
    assert slow_settings and r.status_code == 200, r.text
    assert served.kwargs["min_p"] == 0.1


TOOL = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


@pytest.mark.parametrize("extra, reason", [
    ({"tools": TOOL}, "coding"), ({"grammar": 'root ::= "Hi"'}, "format"),
    ({"response_format": {"type": "json_object"}}, "format")])
def test_not_for_code_or_a_bound_format(home, extra, reason):  # noqa: F811
    _save(**DRY, min_p=0.1)
    served = _served(tokens=('{"a": 1}',))
    r = served.chat(temperature=1.0, **ASK, **extra)
    assert r.status_code == 200, r.text
    assert _sent(served) is None and "min_p" not in served.kwargs
    assert json.loads(r.headers["X-Localm-Samplers"]) == {
        "used": [], "skipped": {"dry": reason, "min_p": reason}}
    r = served.chat(temperature=1.0, xtc_probability=0.5, **ASK, **extra)
    assert _sent(served) == XTC


def test_a_tool_that_may_not_be_called_and_a_lazy_grammar_keep_them(home):  # noqa: F811
    _save(**DRY)
    served = _served()
    for extra in ({"tools": TOOL, "tool_choice": "none"},
                  {"grammar": 'root ::= "Hi"', "grammar_lazy": True, "grammar_triggers": ["x"]}):
        r = served.chat(temperature=1.0, **ASK, **extra)
        assert r.status_code == 200, r.text
        assert _sent(served) == DRY


def test_not_for_a_code_model(home):  # noqa: F811
    _save(**DRY)
    assert own_chat(_engine(name="qwen2.5-coder-7b")).skipped == {"dry": "coding"}
    assert own_chat(_engine()).values == DRY


def test_skip_unsupported_covers_the_drawer_values_too(home):  # noqa: F811
    served = _served(refused=("xtc_probability", "min_p"))
    ask = {"xtc_probability": 0.5, "min_p": 0.1, "temperature": 1.0}
    assert served.chat(**ask).status_code == 400
    r = served.chat(**ask, sampler_options={"skip_unsupported": True})
    assert r.status_code == 200, r.text
    assert _sent(served) is None and "min_p" not in served.kwargs
    assert json.loads(r.headers["X-Localm-Samplers"])["skipped"] == {
        "xtc": "model", "min_p": "model"}


def test_a_chat_job_gets_them_and_memory_does_not(home):  # noqa: F811
    from localm.inference.background_generation import background_complete
    from localm.plugins.builtin.jobs import webtool
    _save(**DRY, min_p=0.1, temperature=1.0)
    engine = _engine()
    with patch.object(webtool, "web_enabled", lambda: False):
        assert webtool.run_chat_with_web(engine, "hi") == "ok"
    assert engine.chat_stream.call_args.kwargs == {"samplers": DRY, "min_p": 0.1}
    background_complete(engine, "remember this")
    assert not {"samplers", "min_p"} & set(engine.chat_stream.call_args.kwargs)


def test_a_chat_job_with_web_tools_keeps_them(home):  # noqa: F811
    from localm.plugins.builtin.jobs import webtool
    _save(**DRY, min_p=0.1)
    engine = _engine()
    engine.validate_grammar = lambda *a, **k: None
    assert webtool._complete(engine, HI, grammar_pair=('root ::= "x"', ["<tool_call>"])) == "ok"
    sent = engine.chat_stream.call_args.kwargs
    assert sent["samplers"] == DRY and sent["min_p"] == 0.1
    assert sent["grammar_lazy"] is True and sent["grammar"] == 'root ::= "x"'


def _posted(run) -> dict:
    """The body *run* posts through an ``HttpEngine`` it is called with."""
    sent: dict = {}

    def post(url, json=None, **kw):
        sent.update(json)
        return MagicMock(status_code=200, headers={}, iter_lines=lambda **k: iter(()))
    with patch("requests.post", post):
        run(HttpEngine("http://127.0.0.1:1", model="m", display_name="m"))
    return sent


def test_a_chat_job_another_localm_answers_leaves_them_to_it(home):  # noqa: F811
    from localm.plugins.builtin.jobs import webtool
    _save(**DRY, min_p=0.1)
    body = _posted(lambda engine: webtool._complete(engine, HI))
    assert body["sampler_options"] == {"use_saved": True, "skip_unsupported": True}
    assert not {"dry_multiplier", "min_p"} & set(body)


def test_a_summary_of_the_chat_gets_none(home):  # noqa: F811
    from localm.cli.chat import _collect_summary
    _save(**DRY, min_p=0.1)
    engine = _engine()
    assert _collect_summary(engine, HI, 9) == "ok"
    names = {"samplers", "sampler_options", "min_p"}
    assert not names & set(engine.chat_stream.call_args.kwargs)
    body = _posted(lambda attached: _collect_summary(attached, HI, 9))
    assert body["messages"] == HI and not {*names, "dry_multiplier"} & set(body)


def test_the_page_asks_for_them():
    source = (Path(cfg.__file__).parent / "plugins/gui/static/app/settings-perf.js").read_text(
        encoding="utf-8")
    assert "body.sampler_options = { use_saved: true, skip_unsupported: true };" in source


# ------------------------------------------------------------------ localm run


def test_a_run_in_this_process(home):  # noqa: F811
    _save(**DRY, **XTC)
    options, report = C.turn_options(
        {"temperature": 0.7, "top_k": 40, "samplers": {"xtc_probability": 0.0, "min_p": 0.2}},
        _engine())
    assert options == {"temperature": 0.7, "top_k": 40, "samplers": DRY, "min_p": 0.2}
    assert report == {"used": ["dry", "min_p"], "skipped": {}}
    options, report = C.turn_options({"temperature": 0, "samplers": {}}, _engine())
    assert options["samplers"] == DRY and report["skipped"] == {"xtc": "temperature"}


def test_an_attached_run_leaves_them_to_the_server(home):  # noqa: F811
    _save(**DRY)
    engine = HttpEngine("http://127.0.0.1:1", model="m", display_name="m")
    options, report = C.turn_options({"samplers": {**XTC, "min_p": 0.2}}, engine)
    sent = _posted(lambda attached: list(attached.chat_stream(HI, **options)))
    assert {k: sent.get(k) for k in (*XTC, "min_p")} == {**XTC, "min_p": 0.2}
    assert sent["sampler_options"] == {"use_saved": True, "skip_unsupported": True}
    assert "dry_multiplier" not in sent
    assert C.reported(engine, report, XTC)["skipped"] == {"xtc": "peer"}
    engine.sampler_report = {"used": ["xtc"], "skipped": {}}
    assert C.reported(engine, report, XTC) == engine.sampler_report


def test_switching_in_the_terminal():
    saved = _saved(dry_base=3.0)
    on = C.change({}, "dry", saved)
    assert on == {**DRY, "dry_base": 3.0}
    assert C.change(on, "dry_multiplier = 1.2", saved)["dry_multiplier"] == 1.2
    assert C.change(on, "dry off", saved) == {"dry_multiplier": 0.0}
    assert C.change({}, "XTC 0.3", saved) == {**XTC, "xtc_probability": 0.3}
    assert C.change({}, "dry_base=2", saved)["dry_multiplier"] == 0.8
    assert C.change({}, 'dry_sequence_breakers=["a b"]', saved)["dry_sequence_breakers"] == ["a b"]
    assert C.change({}, "min-p", saved) == {"min_p": 0.05}
    assert C.change({}, "min_p off", saved) == {"min_p": 0.0}
    for spec, words in (("foo", "no sampler called 'foo'"), ("dry_base=x", "dry_base must be"),
                        ("mirostat", "Mirostat cannot run together with DRY|XTC")):
        with pytest.raises(ValueError, match=words):
            C.change(C.change({}, "xtc", saved), spec, saved)


def test_a_sampler_comes_back_with_its_saved_values():
    saved = _saved(dry_multiplier=1.5, typical_p=0.8, min_p=0.2)
    for name, field, value in (("dry", "dry_multiplier", 1.5), ("typical", "typical_p", 0.8)):
        off = C.change({}, f"{name} off", saved)
        assert C.change(off, name, saved)[field] == value
    assert C.change({}, "min_p", saved) == {"min_p": 0.2}
    assert C.change({"min_p": 0.0}, "min_p on", _saved()) == {"min_p": 0.05}


def test_a_value_that_switches_its_sampler_off_is_explained():
    saved = _saved(dry_multiplier=0.8, dry_penalty_last_n=0)
    assert "DRY (Settings): off, dry_penalty_last_n=0 switches that off; " \
           "/sampler dry_penalty_last_n=1024" in C.listing({}, None, saved)
    assert C.change({}, "dry", saved)["dry_penalty_last_n"] == 1024
    given = C.change({}, "dry_penalty_last_n=0", saved)
    assert given["dry_penalty_last_n"] == 0
    assert any("DRY (this chat): off" in line for line in C.listing(given, None, saved))
    assert C.change({}, "dry_multiplier=0", saved) == {"dry_multiplier": 0.0}
    with pytest.raises(ValueError, match="dry_base needs a value.*dry=off"):
        C.change({}, "dry_base=off", saved)


def test_the_lines_say_what_is_on_and_why_not():
    lines = "\n".join(C.listing({**XTC, "min_p": 0.0}, {"skipped": {"xtc": "temperature"}},
                                _saved(**DRY, min_p=0.3)))
    assert "XTC (this chat): xtc_probability=0.5, xtc_threshold=0.1; not used in the last " \
           "reply: the temperature is 0" in lines
    assert "Min-p (this chat): min_p=0.0 (no cut)" in lines and "0.3" not in lines
    assert 'DRY (Settings): dry_multiplier=0.8' in lines and '["\\n", ":"' in lines
    assert "mirostat" in lines and "  dry " not in lines
    assert C.listing({}, None, _saved())[0] == "No optional sampler is on."
    assert C.unused_line({"skipped": {"xtc": "mirostat", "top_k": "mirostat"}}) == (
        "not used: XTC (not possible together with Mirostat)")
    assert C.unused_line({"skipped": {"xtc": "model", "min_p": "model", "dry": "peer"}}) == (
        "not used: XTC, Min-p (not possible with this model); "
        "DRY (the localm that answered is too old)")
    assert C.unused_line({"used": ["dry"], "skipped": {}}) is None
    for reason in ("temperature", "coding", "format", "model", "runtime", "peer"):
        assert "switched off by" not in C.why(reason)


def test_the_chat_command_changes_the_next_reply(home, capsys):  # noqa: F811
    from localm.cli.chat import _handle_command
    opts = {"samplers": {}}
    assert _handle_command("/sampler dry", [], opts) is False
    assert opts["samplers"] == DRY
    _handle_command("/sampler foo", [], opts)
    assert opts["samplers"] == DRY and "no sampler called" in capsys.readouterr().out


def test_the_run_option_reaches_the_reply_and_names_what_was_not_used(home, capsys):  # noqa: F811
    from localm.cli.chat import _stream_once
    engine = _engine(refused=("dry_multiplier",))
    engine.count_tokens = lambda text: 1
    _stream_once(engine, HI, temperature=1.0, samplers={**DRY, **XTC})
    assert engine.chat_stream.call_args.kwargs["samplers"] == XTC
    assert "not used: DRY (not possible with this model)" in capsys.readouterr().out


class _Loaded:
    """A model ``localm run`` loads in this process; ``sent`` holds the options of
    each reply."""
    sent: list = []
    loaded = supports_images = supports_audio = False
    supports_grammar = True

    def __init__(self, path, display_name=None, **kw):
        self.model_path, self.display_name = path, display_name or "m"

    def __enter__(self):
        self.loaded = True
        return self

    def __exit__(self, *exc):
        self.loaded = False

    def load(self):
        self.loaded = True

    def unsupported_sampling(self, options):
        return [n for n in options if n.startswith("mirostat")]

    def sampler_refusal(self, names):
        return None

    def chat_stream(self, messages, **options):
        type(self).sent.append(options)
        yield "hello"

    def count_tokens(self, text):
        return 1

    def context_capacity(self):
        return 4096


def test_the_run_option_goes_all_the_way(home, tmp_path, monkeypatch):  # noqa: F811
    from localm.cli import main
    monkeypatch.setattr("localm.inference.engine.Engine", _Loaded)
    monkeypatch.setattr(_Loaded, "sent", [])
    _save(**DRY)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    r = CliRunner().invoke(main, ["run", str(model), "--no-server", "-p", "hi",
                                  "--sampler", "xtc", "--sampler", "min_p=0.2"])
    assert r.exit_code == 0, r.output
    assert _Loaded.sent[-1]["samplers"] == {**DRY, **XTC} and _Loaded.sent[-1]["min_p"] == 0.2


def test_the_chat_uses_what_the_command_switched_on(home, monkeypatch, capsys):  # noqa: F811
    from localm.cli import chat as chat_mod
    monkeypatch.setattr(_Loaded, "sent", [])
    _save(**DRY)
    typed = iter(["/sampler xtc", "hi", "/sampler xtc off", "/sampler mirostat", "hi", "hi"])

    def ask(_prompt):
        try:
            return next(typed)
        except StopIteration:
            raise EOFError from None
    monkeypatch.setattr(chat_mod.console, "input", ask)
    engine = _Loaded("m.gguf")
    engine.load()
    chat_mod._interactive(engine, None, {"temperature": 0.8, "samplers": {}})
    assert [o["samplers"] for o in _Loaded.sent] == [{**DRY, **XTC}, DRY, DRY]
    assert capsys.readouterr().out.count("not used: Mirostat (not possible with this model)") == 1


def test_a_wrong_run_option_is_refused_before_anything_loads(home):  # noqa: F811
    from localm.cli import main
    r = CliRunner().invoke(main, ["run", "nothing-here", "--sampler", "foo"])
    assert r.exit_code == 2 and "no sampler called 'foo'" in r.output


def test_the_config_command_says_what_is_still_off(home):  # noqa: F811
    from localm.cli import main

    def config(*args):
        r = CliRunner().invoke(main, ["config", *args])
        assert r.exit_code == 0, r.output
        return " ".join(r.output.split())
    assert "Switch it on with: localm config dry_multiplier 0.8" in config("dry_base", "2")
    assert "not used" not in config("xtc_probability", "0.5")
    assert "not used: XTC (not possible together with Mirostat)" in config("mirostat", "2")
    assert saved_values()["mirostat"] == 2
    config("mirostat", "0")
    assert "not used: DRY (switched off by dry_penalty_last_n)" in (
        config("dry_multiplier", "0.8") + config("dry_penalty_last_n", "0"))
    for name in ("adaptive_target", "top_n_sigma", "dry_penalty_last_n"):
        assert f"{name} = -1" in config(name, "-1")
