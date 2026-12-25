# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Ollama wire translation (localm.inference.ollama_protocol), no server."""

from __future__ import annotations

import asyncio
import json
import re
import time

import pytest

from localm.inference import ollama_protocol as P
from localm.inference.gbnf import check_grammar_structure
from tests._gbnf_matcher import Grammar


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ paths

def test_origin_exempt_sets_are_exact_paths_never_prefixes():
    assert "/api/embed" in P.CROSS_ORIGIN_OK_PATHS
    assert "/api/embedding/warmup" not in P.CROSS_ORIGIN_OK_PATHS
    for path in P.CROSS_ORIGIN_OK_PATHS | P.OPEN_MODE_GET_PATHS:
        assert not path.endswith("/")
    for mutating in ("/api/pull", "/api/push", "/api/create", "/api/delete",
                     P.COPY_PATH):
        assert mutating not in P.CROSS_ORIGIN_OK_PATHS
        assert mutating not in P.OPEN_MODE_GET_PATHS


# ------------------------------------------------------------------ requests

def test_stream_defaults_to_true_and_false_is_honoured():
    on = P.plan_chat(P.OllamaChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]), "m")
    off = P.plan_chat(P.OllamaChatRequest(
        model="m", stream=False, messages=[{"role": "user", "content": "hi"}]), "m")
    assert on.stream is True and on.body["stream"] is True
    assert off.stream is False and off.body["stream"] is False


def test_options_map_to_chat_fields():
    fields, stop, ignored = P.options_to_fields({
        "temperature": 0.2, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1,
        "seed": 7, "num_predict": 64, "stop": ["</s>", ""],
        "num_ctx": 8192, "mirostat": 2, "num_thread": 4, "presence_penalty": None})
    assert fields == {"temperature": 0.2, "top_p": 0.9, "top_k": 40,
                      "repeat_penalty": 1.1, "seed": 7, "max_tokens": 64, "mirostat": 2}
    assert stop == ["</s>"]
    assert ignored == ["num_ctx", "num_thread"]


@pytest.mark.parametrize("num_predict", [-1, -2, 0, None])
def test_num_predict_without_a_cap_sets_no_max_tokens(num_predict):
    fields, _stop, _ignored = P.options_to_fields({"num_predict": num_predict})
    assert "max_tokens" not in fields
    assert fields.get("no_reply_limit", False) is (num_predict in (-1, -2))


def test_stop_option_is_sent_as_the_request_stop():
    plan = P.plan_chat(P.OllamaChatRequest(
        model="m", options={"stop": ["</s>", "END"]},
        messages=[{"role": "user", "content": "hi"}]), "m")
    assert plan.body["stop"] == ["</s>", "END"]
    plan = P.plan_chat(P.OllamaChatRequest(
        model="m", messages=[{"role": "user", "content": "hi"}]), "m")
    assert "stop" not in plan.body


def test_stop_may_be_one_string_and_must_be_strings():
    assert P.options_to_fields({"stop": "END"})[1] == ["END"]
    with pytest.raises(P.OllamaError) as exc:
        P.options_to_fields({"stop": [1, 2]})
    assert exc.value.status == 400


def test_format_json_yields_a_grammar_localm_accepts():
    grammar = P.format_to_grammar("json")
    assert grammar and grammar.startswith("root")
    check_grammar_structure(grammar)


def test_format_none_and_empty_mean_no_grammar():
    assert P.format_to_grammar(None) is None
    assert P.format_to_grammar("") is None


def test_format_schema_becomes_a_grammar_for_that_schema():
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    grammar = Grammar(P.format_to_grammar(schema))
    assert grammar.accepts('{"name": "Ann"}')
    assert not grammar.accepts('{"name": 5}')
    assert not grammar.accepts("{}")


def test_format_schema_the_grammar_cannot_enforce_is_a_400_naming_the_keyword():
    with pytest.raises(P.OllamaError) as exc:
        P.format_to_grammar({"type": "string", "pattern": "^a"})
    assert exc.value.status == 400 and "pattern" in exc.value.message


def test_unknown_format_strings_are_refused():
    with pytest.raises(P.OllamaError) as other:
        P.format_to_grammar("xml")
    assert other.value.status == 400


@pytest.mark.parametrize("think,expected", [
    (None, None), (True, True), (False, False), ("high", True), ("low", True),
    ("false", False), ("", False)])
def test_thinking_requested(think, expected):
    assert P.thinking_requested(think) is expected


def test_think_flows_into_chat_template_kwargs():
    plan = P.plan_chat(P.OllamaChatRequest(
        model="m", think=False,
        messages=[{"role": "user", "content": "hi"}]), "m")
    assert plan.body["chat_template_kwargs"] == {"enable_thinking": False}
    assert plan.want_thinking is False
    plan = P.plan_chat(P.OllamaChatRequest(
        model="m", think=True,
        messages=[{"role": "user", "content": "hi"}]), "m")
    assert plan.body["chat_template_kwargs"] == {"enable_thinking": True}
    assert plan.want_thinking is True


def test_tools_are_forwarded_and_tool_calls_are_translated():
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    plan = P.plan_chat(P.OllamaChatRequest(
        model="m", tools=[tool], messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "f", "arguments": {"a": 1}}}]},
            {"role": "tool", "tool_name": "f", "content": "result"}]), "m")
    assert plan.body["tools"] == [tool]
    call = plan.body["messages"][1]["tool_calls"][0]
    assert call["function"] == {"name": "f", "arguments": '{"a": 1}'}
    assert plan.body["messages"][2] == {"role": "tool", "content": "result"}


def test_a_tool_call_without_a_function_name_is_refused():
    with pytest.raises(P.OllamaError) as calls:
        P.plan_chat(P.OllamaChatRequest(model="m", messages=[
            {"role": "assistant", "content": "", "tool_calls": [{"function": {}}]}]), "m")
    assert calls.value.status == 400


def test_unknown_role_is_refused():
    with pytest.raises(P.OllamaError):
        P.message_to_openai(P.OllamaMessage(role="narrator", content="x"))


def test_images_become_data_url_parts_with_a_sniffed_mime():
    import base64
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 20).decode()
    jpeg = base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 20).decode()
    msg = P.message_to_openai(P.OllamaMessage(
        role="user", content="what is this", images=[png, jpeg]))
    assert msg["content"][0] == {"type": "text", "text": "what is this"}
    assert msg["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert msg["content"][2]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_image_data_url_passes_through_and_garbage_is_refused():
    url = "data:image/webp;base64,AAAA"
    assert P.image_data_url(url) == url
    with pytest.raises(P.OllamaError):
        P.image_data_url("!!!not base64!!!")


def test_generate_builds_system_then_user_message():
    plan = P.plan_generate(P.OllamaGenerateRequest(
        model="m", prompt="Why?", system="Be brief."), "m")
    assert plan.body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Why?"}]


@pytest.mark.parametrize("field,value", [
    ("suffix", "tail"), ("template", "{{ .Prompt }}"), ("context", [1, 2, 3])])
def test_generate_refuses_what_it_cannot_honour(field, value):
    req = P.OllamaGenerateRequest(model="m", prompt="p", **{field: value})
    with pytest.raises(P.OllamaError) as exc:
        P.plan_generate(req, "m")
    assert exc.value.status == 400


def test_raw_generate_plans_a_text_completion():
    plan = P.plan_generate(P.OllamaGenerateRequest(
        model="m", prompt="Once upon a time", raw=True, system="s", template="t",
        think=True, options={"num_predict": 5, "stop": ["\n"]}), "m")
    assert plan.raw is True and plan.want_thinking is False
    assert plan.body["prompt"] == "Once upon a time"
    assert "messages" not in plan.body and "chat_template_kwargs" not in plan.body
    assert plan.body["max_tokens"] == 5 and plan.body["stop"] == ["\n"]
    assert {"system", "template", "think"} <= set(plan.ignored_options)


def test_raw_generate_refuses_images():
    with pytest.raises(P.OllamaError) as exc:
        P.plan_generate(P.OllamaGenerateRequest(
            model="m", prompt="p", raw=True, images=["iVBORw0KGgo="]), "m")
    assert exc.value.status == 400


def test_completion_replies_translate_from_the_choice_text():
    reply = P.completion_to_reply("generate", {
        "choices": [{"text": " world", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1}},
        "m", want_thinking=False, total_ns=1)
    assert reply["response"] == " world" and reply["done"] is True


def test_generate_accepts_the_empty_forms_of_those_fields():
    P.plan_generate(P.OllamaGenerateRequest(
        model="m", prompt="p", raw=False, suffix="", template="", context=[]), "m")


def test_unknown_request_keys_are_reported():
    req = P.OllamaChatRequest(model="m", messages=[], mystery=1, other=2)
    assert P.unknown_fields(req) == ["mystery", "other"]


@pytest.mark.parametrize("value,expected", [
    (0, True), (0.0, True), ("0", True), ("0s", True), ("0m", True), (" 0 ", True),
    (-1, False), (300, False), ("5m", False), ("10s", False), (None, False),
    (False, False), ("", False)])
def test_keep_alive_is_zero(value, expected):
    assert P.keep_alive_is_zero(value) is expected


def test_request_model_name():
    assert P.request_model_name(P.OllamaShowRequest(model=" m ")) == "m"
    assert P.request_model_name(P.OllamaShowRequest(name="legacy")) == "legacy"
    with pytest.raises(P.OllamaError) as exc:
        P.request_model_name(P.OllamaShowRequest())
    assert exc.value.status == 400


def test_resolve_model_name():
    assert P.resolve_model_name("qwen", ["qwen"]) == "qwen"
    assert P.resolve_model_name("qwen:latest", ["qwen"]) == "qwen"
    assert P.resolve_model_name("qwen:latest", ["qwen:latest"]) == "qwen:latest"
    assert P.resolve_model_name("qwen:7b", ["qwen"]) == "qwen:7b"
    assert P.resolve_model_name("nope", ["qwen"]) == "nope"


# ------------------------------------------------------------------ responses

def test_usage_stats_reports_only_what_was_measured():
    stats = P.usage_stats({"prompt_tokens": 12, "completion_tokens": 30,
                           "ttft_ms": 250.0, "tokens_per_sec": 60.0}, 2_000_000_000)
    assert stats == {"total_duration": 2_000_000_000, "prompt_eval_count": 12,
                     "eval_count": 30, "prompt_eval_duration": 250_000_000,
                     "eval_duration": 500_000_000}
    assert P.usage_stats(None, 5) == {"total_duration": 5}
    assert "eval_duration" not in P.usage_stats(
        {"prompt_tokens": 1, "completion_tokens": 2, "tokens_per_sec": 0}, 1)


def test_reply_object_shapes():
    chat = P.reply_object("chat", "m", content="hi")
    assert chat["message"] == {"role": "assistant", "content": "hi"}
    assert chat["done"] is False and "done_reason" not in chat
    gen = P.reply_object("generate", "m", content="hi", thinking="hmm")
    assert gen["response"] == "hi" and gen["thinking"] == "hmm"
    final = P.reply_object("chat", "m", done=True, reason="length",
                           stats={"eval_count": 3})
    assert final["done"] is True and final["done_reason"] == "length"
    assert final["eval_count"] == 3 and final["message"]["content"] == ""
    assert final["created_at"].endswith("Z")


def test_encode_line_is_one_compact_newline_terminated_json_line():
    line = P.encode_line({"a": "é", "b": [1, 2]})
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert json.loads(line) == {"a": "é", "b": [1, 2]}
    assert b" " not in line


def test_encode_line_survives_splitlines_on_unicode_line_breaks():
    text = "a\u2028b\u2029c\x85d\x0be\x1cf"
    line = P.encode_line({"m": text})
    assert len(line.decode("utf-8").splitlines()) == 1
    assert json.loads(line) == {"m": text}


def _completion(content="Hello world", reasoning=None, finish="stop", usage=None):
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 3, "completion_tokens": 2}}


def test_completion_to_reply_plain():
    out = P.completion_to_reply("chat", _completion(), "m", want_thinking=False,
                                total_ns=10)
    assert out["message"]["content"] == "Hello world"
    assert out["done"] is True and out["done_reason"] == "stop"
    assert out["prompt_eval_count"] == 3 and out["eval_count"] == 2


def test_completion_to_reply_length():
    out = P.completion_to_reply("generate", _completion(finish="length"), "m",
                                want_thinking=False, total_ns=1)
    assert out["done_reason"] == "length" and out["response"] == "Hello world"


def test_completion_to_reply_thinking_only_when_asked():
    data = _completion(reasoning="because")
    off = P.completion_to_reply("chat", data, "m", want_thinking=False, total_ns=1)
    on = P.completion_to_reply("chat", data, "m", want_thinking=True, total_ns=1)
    assert "thinking" not in off["message"]
    assert on["message"]["thinking"] == "because"


def test_completion_to_reply_error_finish_is_a_500():
    data = _completion(content="\n[inference error: out of memory]", finish="error")
    with pytest.raises(P.OllamaError) as exc:
        P.completion_to_reply("chat", data, "m", want_thinking=False, total_ns=1)
    assert exc.value.status == 500
    assert exc.value.message == "[inference error: out of memory]"


# ------------------------------------------------------------------ streaming

class _Upstream:
    """An async iterator of SSE strings that records whether it was closed and
    how many items it handed out."""

    def __init__(self, items):
        self._items = list(items)
        self.closed = False
        self.handed = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        self.handed += 1
        return self._items.pop(0)

    async def aclose(self):
        self.closed = True


def _sse(delta=None, finish=None, usage=None, extra=None):
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage:
        chunk["usage"] = usage
    if extra:
        chunk.update(extra)
    return "data: " + json.dumps(chunk) + "\n\n"


def _translate(items, *, kind="chat", want_thinking=False):
    upstream = _Upstream(items)

    async def go():
        out = []
        async for line in P.ndjson_stream(
                P.iter_sse_json(upstream), kind=kind, model="m",
                want_thinking=want_thinking,
                started=time.perf_counter()):
            out.append(line)
        return out

    lines = _run(go())
    return [json.loads(line) for line in lines], lines, upstream


def test_stream_translation_chat():
    objs, raw, upstream = _translate([
        _sse({"role": "assistant"}),
        _sse({"status": "Processing prompt...", "status_code": "processing"}),
        ": keepalive\n\n",
        _sse({"content": "Hello"}),
        _sse({"content": " world"}),
        _sse(finish="stop", usage={"prompt_tokens": 3, "completion_tokens": 2,
                                   "ttft_ms": 10.0, "tokens_per_sec": 5.0}),
        "data: [DONE]\n\n"])
    assert [o["message"]["content"] for o in objs] == ["Hello", " world", ""]
    assert [o["done"] for o in objs] == [False, False, True]
    final = objs[-1]
    assert final["done_reason"] == "stop"
    assert final["prompt_eval_count"] == 3 and final["eval_count"] == 2
    assert all(line.endswith(b"\n") and b"\n" not in line[:-1] for line in raw)
    assert all(line.strip() for line in raw)
    assert upstream.closed is True


def test_stream_translation_generate_uses_the_response_field():
    objs, _raw, _up = _translate([_sse({"content": "hi"}), _sse(finish="length")],
                                 kind="generate")
    assert objs[0]["response"] == "hi" and "message" not in objs[0]
    assert objs[-1]["done_reason"] == "length"


def test_stream_thinking_lines_only_when_requested():
    items = [_sse({"reasoning_content": "step"}), _sse({"content": "ans"}),
             _sse(finish="stop")]
    off, _r, _u = _translate(items, want_thinking=False)
    assert all("thinking" not in o["message"] for o in off)
    on, _r, _u = _translate(items, want_thinking=True)
    assert on[0]["message"]["thinking"] == "step" and on[0]["message"]["content"] == ""
    assert on[1]["message"]["content"] == "ans"


def test_stream_error_finish_is_one_error_line_without_the_error_text_as_content():
    objs, _raw, upstream = _translate([
        _sse({"content": "partial"}),
        _sse({"content": "\n[inference error: out of memory]"}),
        _sse(finish="error"),
        "data: [DONE]\n\n"])
    assert objs[0]["message"]["content"] == "partial"
    assert objs[-1] == {"error": "[inference error: out of memory]"}
    assert not any("out of memory" in o.get("message", {}).get("content", "")
                   for o in objs)
    assert upstream.closed is True


def test_stream_a_text_that_only_looks_like_an_error_is_still_content():
    objs, _raw, _up = _translate([
        _sse({"content": "[inference error handling is covered below]"}),
        _sse({"content": " ok"}), _sse(finish="stop")])
    text = "".join(o["message"]["content"] for o in objs)
    assert text == "[inference error handling is covered below] ok"


def test_stream_localm_error_chunk_becomes_the_error_line():
    objs, _raw, _up = _translate([
        _sse({"content": "Model failed to load"},
             extra={"localm_error": {"status": 503, "detail": "Model failed to load"}}),
        _sse(finish="error", extra={"localm_error": {"status": 503,
                                                     "detail": "Model failed to load"}})])
    assert objs == [{"error": "Model failed to load"}]


def test_iter_sse_json_handles_arbitrary_byte_chunking_and_utf8():
    payload = ("data: " + json.dumps({"x": "héllo"}, ensure_ascii=False) + "\n\n"
               + "data: " + json.dumps({"y": 2}) + "\n\n").encode("utf-8")

    async def chunks():
        for i in range(0, len(payload), 3):
            yield payload[i:i + 3]

    async def go():
        return [o async for o in P.iter_sse_json(chunks())]

    assert _run(go()) == [{"x": "héllo"}, {"y": 2}]


def test_iter_sse_json_skips_comments_done_and_garbage():
    upstream = _Upstream([": keepalive\n\n", "data: [DONE]\n\n", "data: {not json}\n\n",
                          "event: ping\n\n", "data: [1,2]\n\n", 'data: {"ok":1}\n\n'])

    async def go():
        return [o async for o in P.iter_sse_json(upstream)]

    assert _run(go()) == [{"ok": 1}]
    assert upstream.closed is True


# ------------------------------------------------------------------ listings

SHA = "ab" * 32


def test_digest_of_strips_the_prefix_of_a_recorded_sha256():
    assert P.digest_of({"sha256": "sha256:" + SHA}) == SHA
    assert P.digest_of({"sha256": SHA.upper()}) == SHA


def test_digest_of_is_never_empty_and_always_sha256_shaped():
    for entry, name in (({}, "m"), ({"sha256": None}, "m"), ({"sha256": "abc"}, "m"),
                        ({"sha256": ""}, ""), ({"id": "r1"}, "m"), ({}, "")):
        d = P.digest_of(entry, name)
        assert re.fullmatch(r"[0-9a-f]{64}", d), (entry, name, d)


def test_digest_of_follows_the_registry_id_not_the_name():
    assert P.digest_of({"id": "r1"}, "old-name") == P.digest_of({"id": "r1"}, "new-name")
    assert P.digest_of({"id": "r1"}, "m") != P.digest_of({"id": "r2"}, "m")
    assert P.digest_of({}, "a") != P.digest_of({}, "b")


def test_model_details_shape():
    d = P.model_details(fmt="gguf", family="llama")
    assert d["format"] == "gguf" and d["family"] == "llama"
    assert d["families"] == ["llama"] and d["parent_model"] == ""
    assert P.model_details(fmt="gguf")["families"] is None
