# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "Thinking" setting: it counts in localm's own chats when the request says
nothing, and "on" and "off" reach the prompt of every kind of model."""
import contextlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import localm.config as cfg
from localm.inference.backends.base import reply_opener_of, thinking_prompt
from localm.inference.backends.llamacpp._chat_formats import format_gemma4
from localm.inference.engine import Engine
from localm.inference.saved_samplers import saved_thinking
from localm.settings_schema import validate_update
from localm.textnorm import split_think
from tests.test_compaction_summariser import _llama_with_template
from tests.test_exllama_plugin import EXL3_QUANT, _model_dir, _worker, fakes  # noqa: F401
from tests.test_openai_chat_conformance import home  # noqa: F401
from tests.test_saved_samplers import ASK, HI, _engine, _posted
from tests.test_samplers import _served

CHATML = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
OPEN, CLOSED = "<think>\n", "<think>\n\n</think>\n\n"
# How the templates of Qwen3.5-0.8B (thinks only when asked), Qwen3.5-9B (unless told not
# to) and Qwen3 (never opens the block itself) end a prompt.
ASKED = ("{% if enable_thinking is defined and enable_thinking is true %}{{ '<think>\\n' }}"
         "{% else %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}")
UNLESS = ("{% if enable_thinking is defined and enable_thinking is false %}"
          "{{ '<think>\\n\\n</think>\\n\\n' }}{% else %}{{ '<think>\\n' }}{% endif %}")
SELF = ("{% if enable_thinking is defined and enable_thinking is false %}"
        "{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}")
STRIPS = "{{ content.split('</think>')[-1] if '<think>' in content }}"


def _jinja(**options):
    return pytest.importorskip("jinja2.sandbox").ImmutableSandboxedEnvironment(**options)


def _set(value):
    cfg.update_config(lambda c: c.update(validate_update({"thinking": value})))


# ------------------------------------------------------------------ where it counts


def test_the_setting_is_auto_until_somebody_chooses(home, caplog):  # noqa: F811
    assert saved_thinking() is None
    for value, means in (("on", True), ("off", False), ("auto", None)):
        _set(value)
        assert saved_thinking() is means
    with pytest.raises(ValueError, match="thinking"):
        validate_update({"thinking": "maybe"})
    with caplog.at_level("WARNING", logger="localm"):
        assert saved_thinking({"thinking": "maybe"}) is None
    assert "thinking in config.json" in caplog.text


@pytest.mark.parametrize("value, means", [("on", True), ("off", False), ("auto", None)])
def test_only_localms_own_chat_gets_it(home, value, means):  # noqa: F811
    _set(value)
    served = _served()
    assert served.chat(**ASK).status_code == 200
    assert served.kwargs.get("thinking") is means
    post = served.client.post
    for reply in (
            lambda: served.chat(), lambda: served.chat(sampler_options={}),
            lambda: post("/v1/responses", json={"model": "conf-model", "input": "hi", **ASK}),
            lambda: post("/api/chat", json={"model": "conf-model", "messages": HI, **ASK})):
        r = reply()
        assert r.status_code == 200, r.text
        assert served.kwargs.get("thinking") is None
    r = post("/v1/messages", json={"model": "conf-model", "max_tokens": 9, "messages": HI, **ASK})
    assert r.status_code == 200, r.text
    assert served.kwargs.get("thinking") is False, "the Anthropic route always says it itself"


def test_what_the_request_says_comes_first(home):  # noqa: F811
    served = _served()
    for setting, asked in (("on", False), ("off", True)):
        _set(setting)
        served.chat(**ASK, chat_template_kwargs={"enable_thinking": asked})
        assert served.kwargs["thinking"] is asked
    served.chat(**ASK, reasoning_effort="high")
    assert served.kwargs.get("thinking") is None
    _set("on")
    served.chat(**ASK, reasoning_effort="none")
    assert served.kwargs["thinking"] is False


@pytest.mark.parametrize("setting", ["on", "off", "auto"])
def test_a_chat_can_leave_it_to_the_model(home, setting):  # noqa: F811
    _set(setting)
    served = _served()
    options = {"sampler_options": {**ASK["sampler_options"], "saved_thinking": False}}
    assert served.chat(**options).status_code == 200
    assert served.kwargs.get("thinking") is None
    served.chat(**options, chat_template_kwargs={"enable_thinking": True})
    assert served.kwargs["thinking"] is True


@pytest.mark.parametrize("setting", ["on", "off", "auto"])
@pytest.mark.parametrize("chosen, means", [("on", True), ("off", False), ("auto", None)])
def test_a_choice_in_the_terminal_comes_before_the_setting(home, setting, chosen, means):  # noqa: F811
    from localm.cli import samplers as C
    _set(setting)
    given = {"samplers": {}, "thinking": chosen}
    assert C.turn_options(given, _engine())[0].get("thinking") is means
    body = _posted(lambda attached: list(attached.chat_stream(HI, **C.turn_options(given, attached)[0])))
    assert body.get("chat_template_kwargs") == (None if means is None else {"enable_thinking": means})
    assert body["sampler_options"].get("saved_thinking", True) is (chosen != "auto")


def test_the_terminal_says_what_is_in_force(home, capsys):  # noqa: F811
    from localm.cli.chat import _handle_command
    _set("on")
    opts: dict = {"samplers": {}, "thinking": None}
    for typed, chosen, words in (
            ("/thinking", None, "thinking: as in Settings (on)"), ("/thinking OFF", "off", "thinking: off"),
            ("/thinking maybe", "off", "Usage: /thinking on, off or auto"),
            ("/thinking auto", "auto", "thinking: as the model does by itself")):
        assert _handle_command(typed, [], opts) is False
        assert opts["thinking"] == chosen
        assert words in capsys.readouterr().out


# The page follows the same table (tests-js/chat-thinking.test.mjs).
LINES = json.loads((Path(__file__).parents[1] / "tests-js/fixtures/thinking-lines.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", LINES)
def test_the_line_under_a_reply_in_the_terminal(case):
    from localm.cli.thinking import note
    told: dict = {}
    for n, step in enumerate(LINES[case]):
        reply = (f"<think>{step['think']}</think>" if step["think"] else "") + step["text"]
        line = {"without": f"Thinking was on; {step['model']} answered without it.",
                "anyway": f"Thinking was off; {step['model']} thought anyway.", None: None}[step["line"]]
        assert note(told, step["asked"], reply, step["model"], finished=step["finished"]) == line, n


@pytest.mark.parametrize("setting, chosen, told", [
    ("on", {}, "on"), ("off", {}, "off"), ("auto", {}, "auto"),
    ("on", {"chat_template_kwargs": {"enable_thinking": False}}, "off"),
    ("off", {"chat_template_kwargs": {"enable_thinking": True}}, "on"),
    ("on", {"sampler_options": {"use_saved": True, "saved_thinking": False}}, "auto")])
def test_the_server_says_what_was_in_force(home, setting, chosen, told):  # noqa: F811
    _set(setting)
    served = _served()
    for stream in (False, True):
        assert served.chat(**{**ASK, **chosen, "stream": stream}).headers["X-Localm-Thinking"] == told
    chosen.pop("sampler_options", None)
    assert "X-Localm-Thinking" not in served.chat(**chosen).headers, "only for localm's own chat"


def test_a_server_says_why_a_reply_ended():
    from localm.inference.http_engine import HttpEngine
    engine = HttpEngine("http://127.0.0.1:1", model="m", display_name="m")
    lines = ['data: {"choices": [{"delta": {"content": "a"}}]}', 'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}']
    reply = MagicMock(status_code=200, headers={}, iter_lines=lambda **k: iter(lines))
    with patch("requests.post", lambda *a, **k: reply):
        assert list(engine.chat_stream(HI)) == ["a"]
    assert engine.last_finish_reason == "length"


def test_the_terminal_believes_the_server_that_answered(home):  # noqa: F811
    from localm.cli.thinking import in_force
    from localm.inference.http_engine import HttpEngine
    _set("on")
    assert (in_force(_engine(), None), in_force(_engine(), "off")) == ("on", "off")
    early = b'data: {"localm_headers": {"X-Localm-Thinking": "auto"}, "choices": [{"delta": {}}]}'
    for headers, lines, told in (({"X-Localm-Thinking": "off"}, (), "off"), ({}, (early.decode(),), "auto"), ({}, (), None)):
        engine = HttpEngine("http://127.0.0.1:1", model="m", display_name="m")
        reply = MagicMock(status_code=200, headers=headers, iter_lines=lambda lines=lines, **k: iter(lines))
        with patch("requests.post", lambda *a, reply=reply, **k: reply):
            list(engine.chat_stream(HI))
            assert engine.last_finish_reason == "stop"
        assert (in_force(engine, None), in_force(engine, "on")) == (told, "on")


@pytest.mark.parametrize("typed, sent, line", [
    (["--thinking", "on"], (True, None), "Thinking was on; m answered without it."),
    (["--thinking", "off"], (False, None), None), (["--thinking", "auto"], (None, False), None),
    ([], (None, None), None)])
def test_localm_run_takes_the_option(home, monkeypatch, typed, sent, line):  # noqa: F811
    from click.testing import CliRunner

    from localm.cli.chat import run
    _set("on")
    engine = MagicMock(answered_model="m", sampler_report={"used": [], "skipped": {}}, thinking_in_force="off")
    engine.chat_stream.side_effect = lambda *a, **k: iter(["hi there"])
    monkeypatch.setattr("localm.instances.attach_target",
                        lambda *a, **k: {"base_url": "http://127.0.0.1:8642/v1", "token": "tok"})
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr("localm.peer_routing.peer_listener_is_ours", lambda host, port: True)
    monkeypatch.setattr("localm.inference.http_engine.HttpEngine", lambda *a, **k: engine)
    monkeypatch.setattr("localm.inference.http_engine.remote_model_status", lambda *a, **k: ("loaded", "m"))
    engine.last_finish_reason = "length"
    assert "Thinking was" not in CliRunner().invoke(run, ["m", "-p", "hi", *typed]).output
    engine.last_finish_reason = "stop"
    done = CliRunner().invoke(run, ["m", "-p", "hi", *typed])
    assert done.exit_code == 0, done.output
    asked = engine.chat_stream.call_args.kwargs
    assert (asked.get("thinking"), asked["sampler_options"].get("saved_thinking")) == sent
    assert ("Thinking was" in done.output) is bool(line) and (line or "") in done.output


def test_a_conversation_in_the_terminal_says_it_once(home, monkeypatch, capsys):  # noqa: F811
    from localm.cli import chat
    engine = MagicMock(answered_model="m", display_name="m", thinking_in_force="on",
                       sampler_report={"used": [], "skipped": {}})
    engine.count_tokens.return_value = engine.count_messages_tokens.return_value = 3
    engine.context_capacity.return_value = 4096
    without, anyway = "Thinking was on; m answered without it.", "Thinking was off; m thought anyway."
    turns = [("cut", "hi", "length", None), ("first", "hi", "stop", without), ("second", "hi", "stop", None),
             ("/thinking off", None, None, None), ("third", "<think>a</think>b", "stop", anyway),
             ("fourth", "<think>a</think>b", "stop", None)]
    left = iter(turns)

    def typed(*a, **k):
        text, reply, engine.last_finish_reason, _ = next(left, ("/exit", None, None, None))
        engine.chat_stream.side_effect = lambda *a, **k: iter([reply])
        print("@@")
        return text
    monkeypatch.setattr(chat.console, "input", typed)
    chat._interactive(engine, None, {"samplers": {}, "thinking": None})
    said = capsys.readouterr().out.split("@@")[1:]
    assert [next((x for x in (without, anyway) if x in out), None) for out in said[:len(turns)]] == [t[3] for t in turns]


def test_on_gives_way_to_a_fixed_answer_format(home):  # noqa: F811
    _set("on")
    served = _served(tokens=('{"a": 1}',))
    r = served.chat(**ASK, response_format={"type": "json_object"})
    assert r.status_code == 200, r.text
    assert served.kwargs["thinking"] is False


@pytest.mark.parametrize("lazy, reaches", [(False, None), (True, True)])
def test_no_model_is_asked_to_think_under_a_grammar_from_the_first_token(lazy, reaches):
    engine = Engine.__new__(Engine)
    engine.display_name, engine._backend = "m", MagicMock()
    engine._backend.loaded = True
    engine._backend.chat_stream.side_effect = lambda messages, **kw: iter(["ok"])
    with patch.object(Engine, "_ensure_loaded", lambda self, *a, **k: None, create=True):
        list(engine.chat_stream(HI, thinking=True, grammar='root ::= "ok"', grammar_lazy=lazy,
                                grammar_triggers=["x"] if lazy else None))
    assert engine._backend.chat_stream.call_args.kwargs.get("thinking") is reaches


@pytest.mark.parametrize("value, means", [("on", True), ("off", False), ("auto", None)])
def test_a_run_in_the_terminal_and_a_chat_job_get_it(home, value, means):  # noqa: F811
    from localm.cli import samplers as C
    from localm.plugins.builtin.jobs import webtool
    _set(value)
    options, _ = C.turn_options({"samplers": {}}, _engine())
    assert options.get("thinking") is means
    engine = _engine()
    webtool._complete(engine, HI)
    assert engine.chat_stream.call_args.kwargs.get("thinking") is means
    body = _posted(lambda attached: webtool._complete(attached, HI))
    assert "chat_template_kwargs" not in body and body["sampler_options"]["use_saved"] is True


def test_on_does_not_reach_the_small_requests_localm_sends_itself(home):  # noqa: F811
    from localm.cli.chat import _collect_summary
    from localm.inference.background_generation import background_complete
    _set("on")
    for ask in (lambda e: _collect_summary(e, HI, 9), lambda e: background_complete(e, "hi")):
        engine = _engine()
        ask(engine)
        assert engine.chat_stream.call_args.kwargs["thinking"] is False
    # The page's own ones (titles, summaries) say so in the request.
    app = Path(cfg.__file__).parent / "plugins/gui/static/app"
    assert "chat_template_kwargs: { enable_thinking: false }" in (app / "chat.js").read_text(encoding="utf-8")
    served = _served()
    served.chat(**ASK, chat_template_kwargs={"enable_thinking": False})
    assert served.kwargs["thinking"] is False


def test_off_takes_back_the_line_that_asks_for_thinking():
    from localm.plugins.builtin.chat.plug import _thinking_inlet
    from tests.test_chat_pipeline import _think_ctx
    for thinking, adds in ((False, False), (True, True), (None, True)):
        ctx = _think_ctx("qwen3-8b")
        ctx.state["thinking"] = thinking
        assert (_thinking_inlet([dict(HI[0])], ctx) is not None) is adds


# ------------------------------------------------------------------ what the prompt says


@pytest.mark.parametrize("template, prompt, on, off", [
    (ASKED, CHATML, CHATML + OPEN, CHATML + CLOSED),
    (SELF, CHATML, CHATML + OPEN, CHATML + CLOSED),
    (UNLESS, CHATML + OPEN, CHATML + OPEN, CHATML + CLOSED),
    (ASKED, CHATML + CLOSED, CHATML + CLOSED, CHATML + CLOSED),
    (STRIPS, CHATML, CHATML, CHATML + CLOSED),
    ("no switch", CHATML, CHATML, CHATML), (None, CHATML, CHATML, CHATML)])
def test_a_think_block_is_opened_only_where_the_template_can_switch_it(template, prompt, on, off):
    assert thinking_prompt(prompt, template, None) == prompt
    assert thinking_prompt(prompt, template, True) == on
    assert thinking_prompt(prompt, template, False) == off


def test_gemma4_prompts_equal_the_official_templates_with_thinking_on_and_off():
    folder = Path(__file__).parent / "fixtures" / "gemma4_chat_templates"
    golden = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    env = _jinja(trim_blocks=True, lstrip_blocks=True)
    for name in golden["expected"]:
        source = (folder / name).read_text(encoding="utf-8")
        for case, messages in golden["cases"].items():
            for thinking in (True, False):
                official = env.from_string(source).render(
                    messages=[{"role": r, "content": c} for r, c in messages],
                    add_generation_prompt=True, bos_token="<bos>", enable_thinking=thinking)
                assert format_gemma4([tuple(m) for m in messages], source, thinking) == official, (name, case)


# ------------------------------------------------------------------ the backends


def _cut_off(text):
    """A reply that ends inside the block is reasoning without an answer."""
    answer, reasoning = split_think(text)
    return answer.strip() == "" and "17 times" in reasoning


@pytest.mark.parametrize("picture, held", [
    (False, {}), (True, {}), (True, {"grammar": 'root ::= "x"', "grammar_lazy": False}),
    (True, {"grammar": "root ::= [^!]*", "grammar_lazy": False}),
    (True, {"grammar": 'root ::= "x"', "grammar_lazy": True})])
@pytest.mark.parametrize("thinking, end", [(True, OPEN), (False, CLOSED), (None, "")])
def test_gguf_text_and_picture(monkeypatch, picture, held, thinking, end):
    llm, encoded = _llama_with_template(monkeypatch, CHATML, ASKED)
    if not picture:
        llm.create_chat_completion(HI, stream=True, thinking=thinking)
        assert encoded == [CHATML + end]
        return

    class Seen(Exception):
        pass

    class Media:
        marker = "<media>"

        def tokenize(self, prompt, images, add_special):
            encoded.append(prompt)
            raise Seen
    llm._mtmd, llm._verbose, llm._ctx_ptr, llm._slots = Media(), True, 1, None
    llm._stop, llm._mtp_ctx_ptr = MagicMock(is_set=lambda: False), None
    llm._gen_lock = llm._inference_lock = contextlib.nullcontext()
    llm._loaded_tokenizer = llm._draft_source = MagicMock()
    llm._prefill_progress_to = lambda on_status: contextlib.nullcontext()
    llm._messages_with_markers = lambda messages, *a, **k: (messages, ["picture"])
    llm._grammar_takes = lambda grammar, text: grammar == "root ::= [^!]*" and text == "</think>"
    box: list = []
    with pytest.raises(Seen):
        list(llm._generate_image(HI, max_new_tokens=9, temperature=0.0, top_k=1, top_p=1.0,
                                 repeat_penalty=1.0, thinking=thinking, opener_box=box, **held))
    assert encoded == [CHATML + end]
    fixed = held == {"grammar": 'root ::= "x"', "grammar_lazy": False}
    assert box == ["" if fixed else reply_opener_of(CHATML + end)]


def test_a_gguf_reply_cut_off_in_the_block_is_thinking(monkeypatch):
    llm, _ = _llama_with_template(monkeypatch, CHATML, ASKED)
    llm._decode_stream = lambda gen, opener="", sink=None: iter([opener, "So 17 times"])
    text = "".join(c["choices"][0]["delta"].get("content", "")
                   for c in llm.create_chat_completion(HI, stream=True, thinking=True))
    assert _cut_off(text)


@pytest.mark.parametrize("held, answer", [
    ({}, ""), ({"grammar": 'root ::= "x"'}, "x"), ({"grammar": "root ::= [^!]*"}, ""),
    ({"grammar": 'root ::= "x"', "grammar_lazy": True, "grammar_triggers": ["(y)"]}, "")])
def test_a_gguf_reply_a_grammar_holds_is_no_thinking(monkeypatch, held, answer):
    """The prompt opens the block by itself; only a grammar from the first token that does
    not let the reply close it keeps the reply out of it."""
    llm, encoded = _llama_with_template(monkeypatch, CHATML + OPEN, UNLESS)
    llm._tokenizer.token_to_piece_bytes = lambda token: b"x"
    llm._generate = lambda tokens, **kw: iter([7])
    llm._grammar_takes = lambda grammar, text: grammar == "root ::= [^!]*" and text == "</think>"
    text = llm.create_chat_completion(HI, **held)["choices"][0]["message"]["content"]
    assert encoded == [CHATML + OPEN]
    assert split_think(text) == ((answer, "") if answer else ("", "x"))


def _hf(monkeypatch, template, pieces, thinking, **more):
    pytest.importorskip("transformers", exc_type=ImportError)
    from tests.test_hf_worker_generate_thread_exception import (
        _drain_with_timeout, _fake_model_and_tokenizer, _make_worker)
    model, tokenizer = _fake_model_and_tokenizer()
    env = _jinja()
    seen = {}

    def render(messages, tokenize=False, add_generation_prompt=True, processor_kwargs=None, **kw):
        seen.update(kw)
        return CHATML + env.from_string(template).render(**kw)
    tokenizer.chat_template = template
    tokenizer.apply_chat_template.side_effect = render
    monkeypatch.setattr("localm.inference.backends._hf_worker._tokenize_prompt",
                        lambda tok, m, text, device, template_kwargs=None, prompt=None: (
                            seen.update(prompt=prompt)
                            or {"input_ids": MagicMock(shape=(1, 3)), "attention_mask": None}))

    def generate(**kw):
        inner = kw["streamer"]
        while hasattr(inner, "_inner"):
            inner = inner._inner
        for piece in pieces:
            inner.on_finalized_text(piece)
        inner.on_finalized_text("", stream_end=True)
    model.generate.side_effect = generate
    worker = _make_worker(model, tokenizer)
    done, chunks, errors = _drain_with_timeout(worker.chat_stream(HI, thinking=thinking, **more), 20.0)
    assert done and not errors, errors
    return seen, "".join(chunks)


@pytest.mark.parametrize("template, thinking, end", [
    (ASKED, True, OPEN), (ASKED, None, CLOSED), (ASKED, False, CLOSED),
    (UNLESS, None, OPEN), (UNLESS, True, OPEN), (UNLESS, False, CLOSED)])
def test_hugging_face_takes_it_from_the_template(monkeypatch, template, thinking, end):
    seen, text = _hf(monkeypatch, template, ["So 17 times", " 23"], thinking)
    assert seen.get("enable_thinking") is thinking and seen["prompt"] == CHATML + end
    assert text == ("<think>" if end == OPEN else "") + "So 17 times 23"
    if end == OPEN:
        assert _cut_off(text)


@pytest.mark.parametrize("closes", [False, True])
def test_a_hugging_face_reply_a_grammar_holds_is_no_thinking(monkeypatch, closes):
    monkeypatch.setattr("localm.inference.backends._hf_worker._grammar_processor", lambda *a: None)
    monkeypatch.setattr("localm.inference.backends._hf_worker._grammar_takes",
                        lambda processors, text: closes and text == "</think>")
    seen, text = _hf(monkeypatch, UNLESS, ['{"a": 1}'], None, grammar='root ::= "x"')
    assert seen["prompt"].endswith(OPEN) and text == ("<think>" if closes else "") + '{"a": 1}'


STARTS = [('root ::= "yes" | "no"', False), ("root ::= [^!]*", True), ('root ::= "</t" [a-z]* ">"', True),
          ('root ::= "<think>" [^<]* "</think>" "yes"', False)]


@pytest.mark.parametrize("grammar, starts", STARTS)
def test_xgrammar_says_whether_a_reply_may_start_with_the_closing_tag(grammar, starts):
    xgr = pytest.importorskip("xgrammar")
    from localm.inference.backends._hf_worker import (
        _grammar_takes, _SafeGrammarProcessor, _XgrammarProcessor)
    compiled = xgr.GrammarCompiler(xgr.TokenizerInfo(["a", "</think>", "<eos>"])).compile_grammar(grammar)
    held = _SafeGrammarProcessor(_XgrammarProcessor(compiled))
    assert _grammar_takes([held], "</think>") is starts


@pytest.mark.parametrize("parses, allowed, takes", [
    (True, [1, 2], True), (True, [1], False), (True, [], False), (False, [1, 2], False)])
def test_llama_cpp_says_whether_a_reply_may_start_with_a_text(monkeypatch, parses, allowed, takes):
    from localm.inference.backends.llamacpp import llama as L
    accepted, freed = [], []

    def apply(sampler, arr):
        one = arr._obj.data[0]
        if one.id not in allowed:
            arr._obj.data[0].logit = float("-inf")
    monkeypatch.setattr(L.api, "llama_sampler_init_grammar", lambda *a: "held" if parses else None)
    monkeypatch.setattr(L.api, "llama_sampler_apply", apply)
    monkeypatch.setattr(L.api, "llama_sampler_accept", lambda sampler, token: accepted.append(token))
    monkeypatch.setattr(L.api, "llama_sampler_free", freed.append)
    llm = object.__new__(L.LlamaCpp)
    tokenizer = MagicMock()
    tokenizer.encode = lambda text, add_bos: [1, 2]
    llm._loaded_tokenizer = lambda: tokenizer
    assert llm._grammar_takes("root ::= x", "</think>") is takes
    assert accepted == allowed[:2] * parses and freed == ["held"] * parses


def test_hugging_face_with_a_picture():
    from localm.inference.backends._hf_worker import _render_processor_prompt

    class Processor:
        def __init__(self, template):
            self.chat_template, self.seen = template, {}

        def apply_chat_template(self, messages, **kw):
            self.seen = kw
            return CHATML + _jinja().from_string(self.chat_template).render(**kw)

    for thinking, end in ((True, OPEN), (False, CLOSED), (None, CLOSED)):
        processor = Processor(ASKED)
        assert _render_processor_prompt(processor, HI, thinking=thinking) == CHATML + end
        assert processor.seen.get("enable_thinking") is thinking
    plain = Processor("")
    assert _render_processor_prompt(plain, HI, thinking=True) == CHATML
    assert "enable_thinking" not in plain.seen, "a template without the switch is not handed one"


def test_think_tags_that_are_special_tokens_stay_in_a_hugging_face_reply():
    from localm.inference.backends._hf_worker import _decode_drops
    ids = {"<think>": 7, "</think>": 8, "<|im_end|>": 9}
    tokenizer = MagicMock(all_special_ids=list(ids.values()), added_tokens_decoder={})
    tokenizer.encode.side_effect = lambda text, add_special_tokens=False: [ids[text]] if text in ids else [1, 2]
    assert _decode_drops(tokenizer) == {9}


@pytest.mark.parametrize("thinking, end", [(True, OPEN), (False, CLOSED), (None, "")])
def test_exllama_takes_it_too(tmp_path, fakes, thinking, end):  # noqa: F811
    worker = _worker(_model_dir(tmp_path / "m", EXL3_QUANT))
    env, seen = _jinja(), {}

    def render(messages, tokenize=False, add_generation_prompt=True, **kw):
        seen.update(kw)
        return CHATML + env.from_string(SELF).render(**kw)
    worker._tokenizer.chat_template = SELF
    worker._tokenizer.apply_chat_template = render
    assert worker._render(HI, thinking)[1] == CHATML + end
    assert seen.get("enable_thinking") is thinking
    text = "".join(worker.chat_stream(HI, max_tokens=1, thinking=thinking))
    assert text == ("<think>" if end == OPEN else "") + "Hello"
    if end == OPEN:
        assert split_think(text)[0].strip() == "", "cut off in the block it is no answer"
