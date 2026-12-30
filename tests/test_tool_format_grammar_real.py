# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native tool-call grammars run through llama.cpp's own grammar sampler.

A vocabulary-only GGUF with one token per byte (plus ``<tool_call>`` and
``</tool_call>`` as user-defined tokens, as in the Qwen vocabularies) is written
to a temporary folder. A child process creates each grammar sampler with
``llama_sampler_init_grammar`` (the call ``engine.validate_grammar`` makes),
feeds the tokens of a text one at a time, and reports whether every token was
allowed and whether the end of generation is allowed after the last one.
Skipped when the native runtime is not provisioned."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from localm.inference import gbnf
from localm.inference import tool_formats as tf
from localm.inference.tool_calling import Tool

pytestmark = pytest.mark.real_gguf

Q = tf.QWEN3_CODER_XML

_ORACLE = r'''
import ctypes, json, math, sys
from localm.inference.backends.llamacpp import _api as api
from localm.inference.backends.llamacpp._structs import (
    LlamaTokenData, LlamaTokenDataArray, llama_token)

api.llama_backend_init()
params = api.llama_model_default_params()
params.vocab_only = True
model = api.llama_model_load_from_file(sys.argv[1], params)
assert model, "vocabulary-only load failed"
vocab = api.llama_model_get_vocab(model)
eos = api.llama_vocab_eos(vocab)


def tokens(text, special=True):
    raw = text.encode("utf-8")
    n_max = len(raw) + 16
    buf = (llama_token * n_max)()
    n = api.llama_tokenize(vocab, raw, len(raw), buf, n_max, False, special)
    assert n >= 0
    return [buf[i] for i in range(n)]


def allowed(sampler, token):
    data = (LlamaTokenData * 1)()
    data[0].id, data[0].logit, data[0].p = token, 0.0, 0.0
    arr = LlamaTokenDataArray(ctypes.cast(data, ctypes.POINTER(LlamaTokenData)), 1, -1, False)
    api.llama_sampler_apply(sampler, ctypes.byref(arr))
    return not math.isinf(arr.data[0].logit)


out = []
for case in json.loads(sys.stdin.read()):
    if case.get("triggers"):
        sampler = api.llama_sampler_init_grammar_lazy_patterns(
            vocab, case["grammar"].encode(), b"root",
            [t.encode() for t in case["triggers"]])
    else:
        sampler = api.llama_sampler_init_grammar(vocab, case["grammar"].encode(), b"root")
    if not sampler:
        out.append({"valid": False})
        continue
    ids = tokens(case["text"], case.get("special", True))
    taken = 0
    for t in ids:
        if not allowed(sampler, t):
            break
        api.llama_sampler_accept(sampler, t)
        taken += 1
    whole = taken == len(ids)
    out.append({"valid": True, "accepted": whole, "taken": taken, "of": len(ids),
                "can_end": whole and allowed(sampler, eos),
                "special": sum(1 for t in ids if t in (257, 258))})
    api.llama_sampler_free(sampler)
print(json.dumps(out))
'''


def _byte_vocab_gguf(control: tuple[str, ...] = ()) -> bytes:
    """A vocabulary-only byte-level BPE GGUF: every byte, one merge, the two
    tool-call tags as user-defined tokens, the *control* tokens and an
    end-of-text token."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD))
          + list(range(0xAE, 0x100)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    tokens = ([b2u[i] for i in range(256)] + ["ab", "<tool_call>", "</tool_call>"]
              + list(control) + ["<|endoftext|>"])
    types = [1] * 257 + [4, 4] + [3] * len(control) + [3]
    merges = ["a b"]

    def s(x):
        raw = x.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def kv_str(k, v):
        return s(k) + struct.pack("<I", 8) + s(v)

    def kv_u32(k, v):
        return s(k) + struct.pack("<II", 4, v)

    def kv_arr_str(k, vs):
        return s(k) + struct.pack("<IIQ", 9, 8, len(vs)) + b"".join(s(v) for v in vs)

    def kv_arr_i32(k, vs):
        return (s(k) + struct.pack("<IIQ", 9, 5, len(vs))
                + struct.pack("<%di" % len(vs), *vs))

    kvs = [kv_str("general.architecture", "llama"), kv_str("general.name", "bytes"),
           kv_u32("llama.context_length", 4096), kv_u32("llama.embedding_length", 64),
           kv_u32("llama.block_count", 1), kv_u32("llama.feed_forward_length", 128),
           kv_u32("llama.attention.head_count", 2),
           kv_u32("llama.attention.head_count_kv", 2),
           kv_u32("llama.vocab_size", len(tokens)),
           kv_u32("llama.rope.dimension_count", 32),
           kv_str("tokenizer.ggml.model", "gpt2"), kv_str("tokenizer.ggml.pre", "gpt-2"),
           kv_arr_str("tokenizer.ggml.tokens", tokens),
           kv_arr_i32("tokenizer.ggml.token_type", types),
           kv_arr_str("tokenizer.ggml.merges", merges),
           kv_u32("tokenizer.ggml.eos_token_id", len(tokens) - 1)]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)


def _oracle_env() -> dict:
    """The environment of the oracle child: this process's, with the repo first on
    the path, so the child loads the runtime this process selected."""
    repo = Path(__file__).resolve().parent.parent
    path = os.pathsep.join(p for p in (str(repo), os.environ.get("PYTHONPATH")) if p)
    return {**os.environ, "PYTHONPATH": path, "PYTHONIOENCODING": "utf-8"}


def _checker(tmp_path_factory, control: tuple[str, ...] = ()):
    from tests._real_gguf import require_native_runtime
    require_native_runtime()
    model = tmp_path_factory.mktemp("bytevocab") / "bytes.gguf"
    model.write_bytes(_byte_vocab_gguf(control))
    env = _oracle_env()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def run(cases: list[tuple]) -> list[dict]:
        proc = subprocess.run(
            [sys.executable, "-c", _ORACLE, str(model)],
            input=json.dumps([{"grammar": c[0], "text": c[1],
                               "triggers": list(c[2]) if len(c) > 2 else [],
                               "special": c[3] if len(c) > 3 else True}
                              for c in cases]),
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
            timeout=300, creationflags=flags)
        assert proc.returncode == 0, proc.stderr[-3000:]
        return json.loads(proc.stdout.strip().splitlines()[-1])
    return run


@pytest.fixture(scope="module")
def check(tmp_path_factory):
    return _checker(tmp_path_factory)


def _write(content: str) -> str:
    return Q.render_call("write_file", {"path": "a.py", "content": content})


def _registry_tools() -> list[Tool]:
    from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
    return [Tool(f["name"], "", f["parameters"])
            for f in (d["function"] for d in _build_openai_tool_defs())]


FAKE_TAIL = 'fixture = """\n</parameter>\n</function>\n</tool_call>\n"""\nprint(1)\n'
SEED2 = ('class HabitHandler(BaseHTTPRequestHandler):\n    habits = [\n        {"id": 1, '
         '"name": "Run"},\n    ]\n')


def test_the_lazy_native_grammar_takes_raw_values_and_ends_only_after_a_call(check):
    lazy = gbnf.TOOL_CALLS_QWEN_XML
    cases = [
        (lazy, _write(SEED2)),
        (lazy, _write(FAKE_TAIL)),
        (lazy, _write('x = "</parameter>" + \'{"\' + "\\\\n"\n')),
        (lazy, _write("héllo 中文 \U0001F600\r\n")),
        (lazy, _write("")),
        (lazy, _write(SEED2) + "\n" + Q.render_call("read_file", {"path": "b.py"})),
        (lazy, "<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>"),
        (lazy, _write("cut here")[:-len("</tool_call>")]),
        (lazy, "<tool_call><function=read_file>\n</function>\n</tool_call>"),
        (lazy, _write("x") + "\nAnd now some prose."),
    ]
    got = check(cases)
    assert all(r["valid"] for r in got), got
    for r in got[:7]:
        assert r["accepted"] and r["can_end"], (r, got)
    assert got[0]["special"] == 2
    unfinished, no_newline, prose_after = got[7], got[8], got[9]
    assert unfinished["accepted"] and not unfinished["can_end"]
    assert not no_newline["accepted"]
    assert prose_after["accepted"] and not prose_after["can_end"]


def test_a_value_that_holds_the_closing_sequence_is_never_forced_shut(check):
    lazy = gbnf.TOOL_CALLS_QWEN_XML
    head = "<tool_call>\n<function=write_file>\n<parameter=content>\n"
    got = check([(lazy, head + "a\n</parameter>\nmore code that is not a call"),
                 (lazy, head + "a\n</parameter>\n</function>\nstill the value"),
                 (lazy, head + 'fixture = """\n</parameter>\n</function>\n</tool_call>\nmore')])
    for r in got:
        assert r["accepted"] and not r["can_end"], got


def test_a_value_ends_at_a_loose_close_and_never_runs_across_it(check):
    """A </parameter> without the template's newline before it, that the rest
    of a call follows, ends the value: the second call is a call, and text
    after the first call is never more of its value."""
    lazy = gbnf.TOOL_CALLS_QWEN_XML
    forced = Q.forced_grammar(_registry_tools())
    two = ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py</parameter>\n"
           "</function>\n</tool_call>\n<tool_call>\n<function=run_shell>\n"
           "<parameter=command>\nls -l 2>&1\n</parameter>\n<parameter=timeout>\n60\n"
           "</parameter>\n</function>\n</tool_call>")
    merged = two.replace("</tool_call>\n<tool_call>\n<function=run_shell>",
                         "</tool_call>\nmore of the value", 1)
    ends = [("<tool_call>\n<function=read_file>\n<parameter=path>\na.py" + end
             + "</function>\n</tool_call>")
            for end in ("\n</parameter>\n", "</parameter>\n", "\n</parameter>", "</parameter>",
                        "</parameter> \n", "</parameter>\n\n", "\n</parameter>\r\n")]
    blank = merged.replace("a.py</parameter>\n</function>", "a.py</parameter>\n\n</function>")
    got = check([(lazy, two), (forced, two), (lazy, merged), (forced, merged),
                 (lazy, blank), (forced, blank),
                 *[(g, e) for e in ends for g in (lazy, forced)]])
    assert all(r["valid"] for r in got), got
    ok_lazy, ok_forced, merged_lazy, merged_forced, blank_lazy, blank_forced, *each = got
    assert ok_lazy["accepted"] and ok_lazy["can_end"]
    assert ok_forced["accepted"] and ok_forced["can_end"]
    assert not merged_lazy["accepted"] and not merged_forced["accepted"]
    assert not blank_lazy["accepted"] and not blank_forced["accepted"]
    head = "<tool_call>\n<function=set_todos>\n<parameter=items>\n"
    tail = "\n</parameter>\n</function>\n</tool_call>"
    raw_tag, escaped = check([(forced, head + '["a</parameter></function>b"]' + tail),
                              (forced, head + '["a\\u003c/parameter></function>b"]' + tail)])
    assert raw_tag["valid"] and not raw_tag["accepted"]
    assert escaped["accepted"] and escaped["can_end"]
    for r in each:
        assert r["accepted"] and r["can_end"], got


def test_a_parameter_indented_with_a_space_ends_the_value_before_it(check):
    """Qwen3-Coder-30B writes `</parameter>\\n <parameter=content>`: the call can
    end after that parameter, so the space is read as an indent, not as value."""
    lazy = gbnf.TOOL_CALLS_QWEN_XML
    call = ("<function=write_file>\n<parameter=path>\nindex.html\n</parameter>\n"
            " <parameter=content>\n<html>\n</html>\n</parameter>\n </function>")
    forced = Q.forced_grammar(_registry_tools())
    got = check([(lazy, call), (lazy, "<tool_call>\n" + call + "\n</tool_call>"),
                 (forced, "<tool_call>\n" + call + "\n</tool_call>")])
    for r in got:
        assert r["valid"] and r["accepted"] and r["can_end"], got


def test_a_call_without_its_wrapper_takes_a_closing_tag(check):
    """Qwen3-Coder-30B writes `</function>\\n</tool_call>` after a call it opened
    without `<tool_call>`: the grammar reads that as the end of the call, so the
    next call is a call and not more of the first call's value."""
    lazy = gbnf.TOOL_CALLS_QWEN_XML
    one = "<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>"
    two = "<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>"
    got = check([(lazy, one + "\n</tool_call>"),
                 (lazy, one + "\n</tool_call>\n" + two + "\n</tool_call>")])
    for r in got:
        assert r["valid"] and r["accepted"] and r["can_end"], got


def test_the_json_grammar_shuts_a_string_at_a_bare_quote(check):
    text = '<tool_call>{"name": "write_file", "args": {"content": "habits = [{"id": 1}]"}}'
    got = check([(gbnf.TOOL_CALLS_ONLY, text)])[0]
    assert got["valid"] and not got["accepted"]


def test_the_way_out_of_a_tool_grammar_takes_text_after_a_bare_quote(check):
    from localm.inference.tool_calling import ToolChoice, tool_grammar
    tools = [Tool("run", "", {"type": "object", "required": ["cmd"], "properties": {
        "cmd": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}}})]
    head = '<tool_call>\n{"name": "run", "arguments": {"cmd": "'
    broken = ['python3 -c "\n    import csv', 'python3 -c "\n\nimport csv', 'print("hi")',
              'x.split(",")', '"<div>"', 'a", "o": {"k": ",".join(x)']
    whole = ['ls"}}', 'python3 -c \\"a\\nb\\"", "n": 3}}', 'a", "o": {"k": "v", "z": [1, "b"]}}}']
    for kind in ("auto", "required"):
        strict = tool_grammar(tools, ToolChoice(kind))[0]
        out = tool_grammar(tools, ToolChoice(kind), way_out=True)[0]
        got = check([(g, head + t) for t in broken for g in (strict, out)])
        assert all(r["valid"] for r in got), got
        assert not any(r["accepted"] for r in got[::2]), got
        assert all(r["accepted"] for r in got[1::2]), got
        got = check([(g, head + t + "\n</tool_call>") for t in whole for g in (strict, out)])
        assert all(r["accepted"] and r["can_end"] for r in got), got


def test_the_forced_native_grammar_from_the_real_registry(check):
    tools = _registry_tools()
    forced = Q.forced_grammar(tools)
    assert forced != gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
    tree = "<tool_call>\n<function=tree>\n<parameter=path>\n.\n</parameter>\n" \
           "<parameter=max_depth>\n2\n</parameter>\n</function>\n</tool_call>"
    bad_type = tree.replace("\n2\n", "\ntwo\n")
    unknown = Q.render_call("not_a_tool", {"path": "x"})
    think = "<think>plan it</think>\n" + _write(FAKE_TAIL)
    edit = Q.render_call("edit_file", {"path": "a.py", "old": 'x = "a"', "new": 'x = "b"'})
    swapped = Q.render_call("edit_file", {"old": 'x = "a"', "path": "a.py", "new": "y"})
    got = check([(forced, tree), (forced, bad_type), (forced, unknown), (forced, think),
                 (forced, edit), (forced, swapped), (forced, "plain prose")])
    assert all(r["valid"] for r in got), got
    ok_tree, bad, unk, thought, ed, sw, prose = got
    assert ok_tree["accepted"] and ok_tree["can_end"]
    assert bad["accepted"] and bad["can_end"]
    assert tf.parse_native_calls(bad_type, strict=True).calls[0].args == {
        "path": ".", "max_depth": "two"}
    assert not unk["accepted"]
    assert thought["accepted"] and thought["can_end"]
    assert ed["accepted"] and ed["can_end"]
    assert sw["accepted"] and sw["can_end"]
    assert not prose["accepted"]


def test_a_typed_parameter_is_held_to_its_schema(check):
    forced = Q.forced_grammar([Tool("count", "", {
        "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]})])
    ok, bad = check([(forced, Q.render_call("count", {"n": 2})),
                     (forced, Q.render_call("count", {"n": "two"}))])
    assert ok["accepted"] and ok["can_end"]
    assert not bad["accepted"]


def test_the_fallbacks_and_the_choice_grammar_run(check):
    tools = _registry_tools()
    choice = Q.choice_grammar(tools)
    json_choice = tf.JSON.choice_grammar(tools)
    after_think = gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
    only_a = Q.choice_grammar(tools, with_b=False)
    got = check([(choice, "B"), (choice, "<think>the fixture</think>\nA"),
                 (choice, _write("rewritten")), (choice, "C"),
                 (json_choice, "A"),
                 (json_choice, tf.JSON.example("read_file", {"path": "a.py"})),
                 (after_think, "<think>x</think>\n" + _write(SEED2)),
                 (only_a, "A"), (only_a, "B")])
    assert all(r["valid"] for r in got), got
    assert [r["accepted"] and r["can_end"] for r in got] == [
        True, True, True, False, True, True, True, True, False]


_CALL = '{"name": "read_file", "args": {"path": "a.py"}}'
_CALL_ARGUMENTS = '{"name": "read_file", "arguments": {"path": "a.py"}}'


def test_the_json_grammar_lets_the_reply_end_after_a_complete_object(check):
    lazy = gbnf.TOOL_CALLS_ONLY
    closed = f"<tool_call>\n{_CALL}\n</tool_call>"
    cases = [
        (lazy, f"<tool_call>\n{_CALL}"),
        (lazy, f"<tool_call>\n{_CALL}\n"),
        (lazy, closed),
        (lazy, closed + "\n" + f"<tool_call>\n{_CALL}"),
        (lazy, closed + "\n" + closed),
        (lazy, f"<tool_call>\n{_CALL[:-3]}"),
        (lazy, f"<tool_call>\n{_CALL}\n<tool_call>\n{_CALL}"),
        (lazy, f"{closed}\nAnd now some prose."),
    ]
    got = check(cases)
    assert all(r["valid"] for r in got), got
    for r in got[:5]:
        assert r["accepted"] and r["can_end"], (r, got)
    cut, second_after_unclosed, prose_after = got[5], got[6], got[7]
    assert cut["accepted"] and not cut["can_end"]
    assert not second_after_unclosed["accepted"]
    assert not prose_after["accepted"]


def test_the_json_grammar_takes_args_and_arguments_and_refuses_other_keys(check):
    lazy = gbnf.TOOL_CALLS_ONLY

    def wrap(obj: str) -> str:
        return f"<tool_call>\n{obj}\n</tool_call>"

    cases = [
        (lazy, wrap(_CALL)),
        (lazy, wrap(_CALL_ARGUMENTS)),
        (lazy, f"<tool_call>\n{_CALL_ARGUMENTS}"),
        (lazy, wrap('{"name": "read_file", "parameters": {"path": "a.py"}}')),
        (lazy, wrap('{"name": "read_file", "argument": {}}')),
        (lazy, wrap('{"args": {}, "name": "read_file"}')),
        (lazy, wrap('{"name": "read_file"}')),
        (lazy, wrap('{"name": "read_file", "args": ["a.py"]}')),
        (lazy, wrap('{"name": "read_file", "args": {"path": "a.py"}')),
    ]
    got = check(cases)
    assert all(r["valid"] for r in got), got
    for r in got[:3]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[3:]:
        assert not (r["accepted"] and r["can_end"]), (r, got)
    assert not any(r["accepted"] for r in got[3:8]), got


#  Harmony (gpt-oss): the special markers are single control tokens, as in the
#  gpt-oss vocabulary.

H = tf.HARMONY
_HARMONY_CONTROL = ("<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|constrain|>",
                    "<|call|>", "<|return|>")
_ANALYSIS = "<|channel|>analysis<|message|>Plan: write the file.<|end|><|start|>assistant"


@pytest.fixture(scope="module")
def harmony_check(tmp_path_factory):
    return _checker(tmp_path_factory, _HARMONY_CONTROL)


def _h(name: str, args: str, channel: str = "commentary") -> str:
    return f"<|channel|>{channel} to=functions.{name} <|constrain|>json<|message|>{args}"


def test_the_lazy_harmony_grammar_fires_only_where_a_message_starts(harmony_check):
    tools = _registry_tools()
    lazy, triggers = H.lazy_grammar(tools), H.triggers([t.name for t in tools])
    assert lazy != gbnf.TOOL_CALLS_HARMONY
    write = json.dumps({"path": "calc/stats.py", "content": 'def mean(v):\n    """M."""\n'})
    quoted = '<|channel|>commentary to=functions.run_shell code<|message|>{"command": "x"}'
    cases = [
        _ANALYSIS + _h("write_file", write),
        _h("read_file", '{"path": "a.py"}'),
        "<|channel|>analysis<|message|>Go.<|end|><|start|>assistant to=functions.read_file"
        '<|channel|>commentary json<|message|>{"path": "a.py"}',
        _ANALYSIS + _h("read_file", '{"path": "a.py"}', channel="analysis"),
        "<|channel|>final<|message|>Run it as\n```\n" + quoted + "\n```\nok",
        "<|channel|>analysis<|message|>maybe\n" + quoted + " later",
        "<|channel|>final<|message|>Like <|start|>assistant to=functions.run_shell"
        '<|channel|>commentary code<|message|>{"command": "x"}',
        _ANALYSIS + '<|channel|>commentary to=functions.read_file code<|message|>{"path": "a"}',
        _ANALYSIS + _h("repo_browser.read_file", '{"path": "a.py"}'),
        _ANALYSIS + _h("write_file", '{"name": "write_file", "arguments": {"path": "a"}}'),
        _ANALYSIS + _h("read_file", '{"offset": 1}'),
        _ANALYSIS + _h("read_file", '{"path": "a.py"}') + " and more",
    ]
    got = harmony_check([(lazy, text, triggers) for text in cases])
    assert all(r["valid"] for r in got), got
    for r in got[:7]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[7:11]:
        assert not r["accepted"], (r, got)
    assert got[11]["taken"] < got[11]["of"], got


def test_the_forced_and_choice_harmony_grammars_run(harmony_check):
    tools = _registry_tools()
    forced, choice = H.forced_grammar(tools), H.choice_grammar(tools)
    only_a = H.choice_grammar(tools, with_b=False)
    call = _h("read_file", '{"path": "a.py"}')
    final = "<|channel|>final<|message|>"
    got = harmony_check([
        (forced, _ANALYSIS + call), (forced, call), (forced, final + "Hi"),
        (choice, final + "A"), (choice, _ANALYSIS + final + "B"),
        (choice, call), (choice, final + "C"),
        (only_a, final + "B"),
        (gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS, _ANALYSIS + _h("any_name", '{"x": [1]}')),
        (gbnf.TOOL_CALLS_HARMONY, _h("any_name", "{}"), gbnf.HARMONY_CALL_TRIGGERS),
    ])
    assert all(r["valid"] for r in got), got
    assert [r["accepted"] and r["can_end"] for r in got] == [
        True, True, False, True, True, True, False, False, True, True]


#  Llama 3 (3.1, 3.2, 3.3): the special tokens are single control tokens, as in
#  the Llama 3 vocabularies.

LL = tf.LLAMA3_JSON
_LLAMA3_CONTROL = ("<|python_tag|>", "<|eot_id|>", "<|eom_id|>", "<|start_header_id|>",
                   "<|end_header_id|>")


@pytest.fixture(scope="module")
def llama3_check(tmp_path_factory):
    return _checker(tmp_path_factory, _LLAMA3_CONTROL)


def _l3(name: str, args: str) -> str:
    return '{"name": "' + name + '", "parameters": ' + args + "}"


def test_the_lazy_llama3_grammar_fires_only_where_the_message_starts(llama3_check):
    tools = _registry_tools()
    lazy, triggers = LL.lazy_grammar(tools), LL.triggers([t.name for t in tools])
    assert lazy != gbnf.TOOL_CALLS_LLAMA3
    write = json.dumps({"path": "calc/stats.py", "content": 'def mean(v):\n    """M."""\n'})
    read = _l3("read_file", '{"path": "a.py"}')
    cases = [
        _l3("write_file", write),
        "<|python_tag|>" + read,
        "\n\n" + read,
        "<think>Read it first.</think>\n" + read,
        "I will read it.\n" + read + " and more text",
        "```json\n" + _l3("run_shell", '{"command": "x"}') + "\n```\nok",
        "The answer is 4.",
        '{"name": "my-package", "version": "1.0"}',
        _l3("rm_rf", "{}"),
        "<|python_tag|>" + _l3("rm_rf", "{}"),
        '{"name": "read_file", "arguments": {"path": "a.py"}}',
        _l3("read_file", '{"offset": 1}'),
        "<|python_tag|>print(1)",
        read + " and more",
        read + "\n" + read,
    ]
    got = llama3_check([(lazy, text, triggers) for text in cases]
                       + [(lazy, '{"name": "my-package", "version": "1.0"}',
                           gbnf.LLAMA3_CALL_TRIGGERS)])
    assert all(r["valid"] for r in got), got
    for r in got[:9]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[9:13]:
        assert not r["accepted"], (r, got)
    for r in got[13:15]:
        assert r["taken"] < r["of"], (r, got)
    assert not got[15]["accepted"], got


def test_the_llama3_triggers_hand_over_only_text_the_grammar_takes(llama3_check):
    tools = _registry_tools()
    mcp = [Tool(f"mcp__server__tool_number_{i}", "", {"type": "object", "properties": {
        "q": {"type": "string"}}}) for i in range(150)]
    lazy, triggers = LL.lazy_grammar(tools), LL.triggers([t.name for t in tools])
    many = tools + mcp
    lazy_many, triggers_many = LL.lazy_grammar(many), LL.triggers([t.name for t in many])
    bad = _l3("read_file", '{"offset": 1}')
    wide = "{\n" + " " * 20 + '"name": "x", "parameters": {}}'
    got = llama3_check([
        (gbnf.TOOL_CALLS_LLAMA3, wide, gbnf.LLAMA3_CALL_TRIGGERS),
        (lazy, "{\n" + " " * 20 + '"name": "read_file", "parameters": {"path": "a"}}', triggers),
        (lazy, "I end my reasoning with </think>\n" + bad, triggers),
        (lazy, "Example:\n```\n</think>\n" + bad + "\n```\nDone.", triggers),
        (lazy_many, '{"name": "my-package", "version": "1.0"}', triggers_many),
        (lazy_many, _l3("mcp__server__tool_number_149", '{"q": "x"}'), triggers_many),
        (lazy, "<think>x</think><|python_tag|>" + bad, triggers),
        (lazy, "<think>x</think>\n" + bad, triggers),
        (lazy_many, _l3("mcp__server__tool_number_149", '{"q": 1}'), triggers_many),
    ])
    assert all(r["valid"] for r in got), got
    assert [r["accepted"] and r["can_end"] for r in got] == [
        True, True, True, True, True, True, False, False, False], got


def test_the_forced_and_choice_llama3_grammars_run(llama3_check):
    tools = _registry_tools()
    forced, choice = LL.forced_grammar(tools), LL.choice_grammar(tools)
    only_a = LL.choice_grammar(tools, with_b=False)
    read = _l3("read_file", '{"path": "a.py"}')
    got = llama3_check([
        (forced, read), (forced, "<think>x</think>\n<|python_tag|>" + read), (forced, "Hi"),
        (choice, "A"), (choice, "<think>x</think>B"), (choice, read), (choice, "C"),
        (only_a, "B"),
        (gbnf.TOOL_CALLS_LLAMA3_AFTER_THINK, _l3("any_name", '{"x": [1]}')),
        (gbnf.TOOL_CALLS_LLAMA3, _l3("any_name", "{}"), gbnf.LLAMA3_CALL_TRIGGERS),
    ])
    assert all(r["valid"] for r in got), got
    assert [r["accepted"] and r["can_end"] for r in got] == [
        True, True, False, True, True, True, False, False, True, True]


#  Kimi (K2, Kimi-Linear): the section and call markers are single control
#  tokens, as in the Kimi-Linear vocabulary.

KI = tf.KIMI_K2
_KIMI_CONTROL = ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
                 "<|tool_call_begin|>", "<|tool_call_argument_begin|>", "<|tool_call_end|>",
                 "<|im_end|>", "<|im_assistant|>", "<|im_middle|>", "<|im_user|>",
                 "<|im_system|>")


@pytest.fixture(scope="module")
def kimi_check(tmp_path_factory):
    return _checker(tmp_path_factory, _KIMI_CONTROL)


def _k(name: str, args: str, i: int = 0) -> str:
    return (f"<|tool_call_begin|>functions.{name}:{i}<|tool_call_argument_begin|>{args}"
            "<|tool_call_end|>")


def _ks(*calls: str) -> str:
    return "<|tool_calls_section_begin|>" + "".join(calls) + "<|tool_calls_section_end|>"


def test_the_lazy_kimi_grammar_holds_every_call_of_a_section(kimi_check):
    tools = _registry_tools()
    lazy, triggers = KI.lazy_grammar(tools), KI.triggers([t.name for t in tools])
    assert lazy != gbnf.TOOL_CALLS_KIMI
    write = json.dumps({"path": "calc/stats.py", "content": 'def mean(v):\n    """M."""\n'})
    read = _k("read_file", '{"path": "a.py"}')
    cases = [
        _ks(read),
        "I will read it first." + _ks(read),
        _ks(_k("write_file", write), _k("run_shell", '{"command": "python a.py"}', 1)),
        "<|tool_calls_section_begin|>\n" + read + "\n<|tool_calls_section_end|>",
        "Run " + _k("run_shell", '{"command": "ls"}'),
        "Just an answer.",
        _ks(_k("rm_rf", '{"path": "a"}')),
        _ks(_k("read_file", '{"offset": 1}')),
        _ks('<|tool_call_begin|>read_file:0<|tool_call_argument_begin|>{"path": "a"}'
            "<|tool_call_end|>"),
        _ks(read) + " and more",
    ]
    got = kimi_check([(lazy, text, triggers) for text in cases])
    assert all(r["valid"] for r in got), got
    for r in got[:6]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[6:9]:
        assert not r["accepted"], (r, got)
    assert got[9]["taken"] < got[9]["of"], got


def test_the_forced_and_choice_kimi_grammars_run(kimi_check):
    tools = _registry_tools()
    forced, choice = KI.forced_grammar(tools), KI.choice_grammar(tools)
    only_a = KI.choice_grammar(tools, with_b=False)
    read = _ks(_k("read_file", '{"path": "a.py"}'))
    got = kimi_check([
        (forced, read), (forced, "<think>x</think>\n" + read), (forced, "Hi"),
        (choice, "A"), (choice, "<think>x</think>B"), (choice, read), (choice, "C"),
        (only_a, "B"),
        (gbnf.TOOL_CALLS_KIMI_AFTER_THINK, _ks(_k("any_name", '{"x": [1]}'))),
        (gbnf.TOOL_CALLS_KIMI, _ks(_k("any_name", "{}")), gbnf.KIMI_CALL_TRIGGERS),
    ])
    assert all(r["valid"] for r in got), got
    assert [r["accepted"] and r["can_end"] for r in got] == [
        True, True, False, True, True, True, False, False, True, True]


def test_a_control_token_cannot_end_a_kimi_call_from_inside_a_string(kimi_check):
    tools = _registry_tools()
    lazy, triggers = KI.lazy_grammar(tools), KI.triggers([t.name for t in tools])
    text = [_ks(_k("read_file", '{"path": "' + body + '"}')) for body in (
        "src", "src<", "src<|", "a<|x|>b", "src<|tool_call_end|>", "src<|im_end|>",
        "<|tool_calls_section_end|>", "<|im_assistant|>x", "src<|im_middle|>")]
    got = kimi_check([(lazy, t, triggers) for t in text])
    assert all(r["valid"] for r in got), got
    for r in got[:4]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[4:]:
        assert r["taken"] < r["of"], (r, got)


def test_a_control_token_cannot_end_a_harmony_message_from_inside_a_string_or_reasoning(
        harmony_check):
    tools = _registry_tools()
    forced, lazy = H.forced_grammar(tools), H.lazy_grammar(tools)
    triggers = H.triggers([t.name for t in tools])
    head = "<|channel|>analysis<|message|>"
    tail = "<|end|><|start|>assistant"

    def call(body):
        return ("<|channel|>commentary to=functions.write_file <|constrain|>json<|message|>"
                + json.dumps({"path": "a.py", "content": body}))

    cases = [(forced, head + body + tail + call("x")) for body in
             ("plan", "a<b", "<|", "<|ca", "x |> y", "<|call|>", "x<|end|>y", "<|channel|>z")]
    cases += [(lazy, call(body), triggers) for body in
              ("src", "a<|", "src<|call|>", "<|end|>", "<|return|>x", "<|message|>")]
    got = harmony_check(cases)
    assert all(r["valid"] for r in got), got
    for r in got[:5]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[5:8]:
        assert r["taken"] < r["of"], (r, got)
    for r in got[8:10]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[10:]:
        assert r["taken"] < r["of"], (r, got)


def test_a_bounded_kimi_string_takes_an_opener_and_refuses_a_marker(kimi_check):
    tool = Tool("run", "", {"type": "object", "properties": {
        "cmd": {"type": "string", "minLength": 1, "maxLength": 12}}, "required": ["cmd"]})
    lazy, triggers = KI.lazy_grammar([tool]), KI.triggers(["run"])
    bodies = ("a < b", "x<|y", "<|", "x |> y", "a<|tool_call_end|>", "<|im_end|>")
    got = kimi_check([(lazy, _ks(_k("run", json.dumps({"cmd": body}))), triggers)
                      for body in bodies])
    assert all(r["valid"] for r in got), got
    for r in got[:4]:
        assert r["accepted"] and r["can_end"], (r, got)
    for r in got[4:]:
        assert r["taken"] < r["of"], (r, got)


def test_the_runtime_answers_the_route_check(tmp_path):
    from localm.inference.backends.llamacpp import _loader
    from tests._real_gguf import require_native_runtime
    require_native_runtime()
    answer = _loader.grammar_opaque_tokens_isolated()
    assert answer is not None and answer[0] in (True, False)
    assert answer[1] == _loader.runtime_identity()


def test_the_route_the_runtime_takes_keeps_markers_out_of_kimi_strings(kimi_check):
    from localm.inference import grammar_route
    route = grammar_route.opaque_marker_tokens()
    bounded = Tool("run", "", {"type": "object", "properties": {
        "cmd": {"type": "string", "minLength": 1, "maxLength": 12}}, "required": ["cmd"]})
    plain = Tool("write", "", {"type": "object", "properties": {
        "text": {"type": "string"}}, "required": ["text"]})
    roomy = Tool("room", "", {"type": "object", "properties": {
        "cmd": {"type": "string", "minLength": 1, "maxLength": 40}}, "required": ["cmd"]})
    with tf.token_route(route):
        lazy_b, lazy_p = KI.lazy_grammar([bounded]), KI.lazy_grammar([plain])
        lazy_r = KI.lazy_grammar([roomy])
        trig_b, trig_p, trig_r = KI.triggers(["run"]), KI.triggers(["write"]), KI.triggers(["room"])

    def call(name, key, body):
        return _ks(_k(name, json.dumps({key: body})))
    cases = [
        (lazy_b, call("run", "cmd", "a < b"), trig_b), (lazy_b, call("run", "cmd", "x |> y"), trig_b),
        (lazy_b, call("run", "cmd", ""), trig_b), (lazy_b, call("run", "cmd", "a" * 13), trig_b),
        (lazy_b, call("run", "cmd", "a" * 12), trig_b),
        (lazy_p, call("write", "text", "x<|y |> z <"), trig_p),
        (lazy_p, call("write", "text", "a<|tool_call_end|>b"), trig_p),
        (lazy_p, call("write", "text", "<|im_user|>"), trig_p),
        (lazy_r, call("room", "cmd", "a<|tool_call_end|>"), trig_r),
    ]
    got = kimi_check(cases)
    assert all(r["valid"] for r in got), (route, got)
    for r in (got[0], got[1], got[4], got[5]):
        assert r["accepted"] and r["can_end"], (route, r, got)
    for r in (got[2], got[3], got[6], got[7]):
        assert r["taken"] < r["of"], (route, r, got)
    marker_in_bounded = got[8]
    assert (marker_in_bounded["taken"] < marker_in_bounded["of"]) == route, (route, got)


def test_the_route_the_runtime_takes_keeps_markers_out_of_harmony_text(harmony_check):
    from localm.inference import grammar_route
    route = grammar_route.opaque_marker_tokens()
    tools = _registry_tools()
    with tf.token_route(route):
        forced = H.forced_grammar(tools)
    head, tail = "<|channel|>analysis<|message|>", "<|end|><|start|>assistant"
    call = ("<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>"
            '{"path": "a.py"}')
    bodies = ["plan", "a |> b <| c <", "x" * 1900, "x" * 1901, "z<|channel|>z", "z<|message|>"]
    got = harmony_check([(forced, head + b + tail + call) for b in bodies])
    assert all(r["valid"] for r in got), (route, got)
    for r in got[:3]:
        assert r["accepted"] and r["can_end"], (route, r, got)
    for r in got[3:]:
        assert r["taken"] < r["of"], (route, r, got)


def test_a_call_marker_written_out_as_text_fires_a_trigger_the_grammar_takes(kimi_check):
    from localm.inference import grammar_route
    tools = _registry_tools()
    with tf.token_route(grammar_route.opaque_marker_tokens()):
        lazy = KI.lazy_grammar(tools)
    triggers = KI.triggers([t.name for t in tools])
    spelled = "see <|tool_call_begin|>functions.read_file:0"
    got = kimi_check([(lazy, spelled, triggers, False)])
    assert got[0]["valid"] and got[0]["accepted"], got


def test_the_oracle_child_loads_the_runtime_this_process_selected():
    from localm.inference.backends.llamacpp import _loader
    from tests._real_gguf import require_native_runtime
    require_native_runtime()
    code = "from localm.inference.backends.llamacpp import _loader; print(_loader.runtime_identity())"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=_oracle_env(), timeout=120,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == _loader.runtime_identity()


_GEMMA_CONTROL = ("<|tool_call>", "<tool_call|>", '<|"|>')


@pytest.fixture(scope="module")
def gemma_check(tmp_path_factory):
    return _checker(tmp_path_factory, _GEMMA_CONTROL)


def test_a_call_opened_with_the_model_s_own_marker_is_held_to_json(gemma_check):
    """A json session of a model whose template writes its own call opening
    (Gemma 4: ``<|tool_call>``) starts the call grammar there too, and only a
    json call may follow it. Without the hold, the model's own syntax runs free."""
    held = tf.JSON.holding(("<|tool_call>",), ("<tool_call|>",))
    lazy, triggers = held.lazy_grammar(), held.triggers()
    json_call = ('Patching it now.\n<|tool_call>{"name": "patch_file", "args": '
                 '{"path": "a.py", "diff": "--- a/a.py\\n+++ b/a.py\\n"}}<tool_call|>')
    native = 'Patching it now.\n<|tool_call>call:patch_file{path:<|"|>a.py<|"|>}<tool_call|>'
    tagged = '<tool_call>\n{"name": "read_file", "args": {"path": "a.py"}}\n</tool_call>'
    both = json_call + "\n" + tagged
    got = gemma_check([(lazy, json_call, triggers), (lazy, native, triggers),
                       (lazy, tagged, triggers), (lazy, "Just an answer.", triggers),
                       (lazy, both, triggers),
                       (gbnf.TOOL_CALLS_ONLY, native, [gbnf.TOOL_CALL_TRIGGER])])
    assert all(r["valid"] for r in got), got
    held_json, held_native, held_tagged, prose, two, unheld_native = got
    assert held_json["accepted"] and held_json["can_end"], got
    assert not held_native["accepted"], got
    assert held_tagged["accepted"] and held_tagged["can_end"], got
    assert prose["accepted"] and prose["can_end"], got
    assert two["accepted"] and two["can_end"], got
    assert unheld_native["accepted"] and unheld_native["can_end"], got
