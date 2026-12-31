# SPDX-License-Identifier: AGPL-3.0-or-later
"""A word like ``<think>`` in a file, a command's output or a web page reaches the
model as ordinary text, which it can read and write again, and never as the one token
its chat template uses."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from localm.plugins.coder.tools.base import ToolResult
from localm.textguard import (
    as_text, compose, cut_marks, untrusted_span, untrusted_spans_of, whole_marks, written_out)
from tests.test_llamacpp_untrusted_spans import _LLAMA_API, FakeNative, _tokenizer

THINK = 2000
WHOLE = {"<think>": THINK, "</think>": 2001, "<tool_call>": 2002, "<|user|>": 2003, "<b>": 2004}
LINES = "# leaks raw <think> tags\nx = '</think>' + \"<tool_call>\"  # <|user|> <b>bold</b>\n"


def _encode(text: str) -> list[int]:
    """One id a character, one for each word of WHOLE: what llama.cpp gives for
    user-defined tokens with or without special-token parsing."""
    ids, i = [], 0
    while i < len(text):
        word = next((w for w in WHOLE if text.startswith(w, i)), "")
        ids.append(WHOLE[word] if word else ord(text[i]))
        i += len(word) or 1
    return ids


def _decode(ids) -> str:
    back = {number: word for word, number in WHOLE.items()}
    return "".join(back.get(i) or chr(i) for i in ids)


def test_only_marks_the_template_uses_are_cut():
    marks = whole_marks("{% if x %}<|user|>{{ m }}{% endif %}", _encode, _decode)
    assert set(marks) == {"<think>", "</think>", "<tool_call>", "<|user|>"}
    ids = [i for piece in cut_marks(LINES, marks) for i in _encode(piece)]
    assert _decode(ids) == LINES
    assert set(ids) & set(WHOLE.values()) == {WHOLE["<b>"]}


def test_a_tokenizer_that_would_add_a_space_at_the_cut_is_left_alone():
    assert whole_marks("", lambda t: _encode(t if t in WHOLE else " " + t), _decode) == ()


@pytest.mark.parametrize("text", ["", "<", "<think>", "a<think><think>b", "<<think>>", "x </think"])
def test_the_pieces_join_to_the_text(text):
    assert "".join(cut_marks(text, ["<think>"])) == text
    assert "".join(cut_marks(text, [])) == text


def test_a_word_is_cut_before_its_name():
    assert cut_marks("a <think>b</think>", ["<think>", "</think>"]) == ["a <", "think>b</", "think>"]


def test_a_tool_result_marks_the_file_and_not_its_own_frame():
    block = ToolResult.success(LINES).to_xml("read_file")
    assert str(block) == f'<tool_result name="read_file" status="ok">\n{LINES}\n</tool_result>'
    [(start, end)] = untrusted_spans_of(block)
    assert str(block)[start:end] == LINES


def test_a_tool_result_without_such_a_word_is_a_plain_string():
    assert type(ToolResult.success("a < b and c > d").to_xml("grep")) is str
    for plain in ("a < b", "<div>hi</div>", "Vec<String> x", "[ERROR] boom", "tool <file>", "x <|> y"):
        assert type(as_text(plain)) is str, plain
    for mark in ("</think>", "<tool_call>", "<|im_end|>", "<|turn>", "<turn|>", "<\uff5cUser\uff5c>", "[INST]", "</s>"):
        assert untrusted_spans_of(as_text(f"a {mark} b")) == ((0, len(mark) + 4),), mark


def test_a_file_with_a_name_in_an_old_encoding_keeps_its_words():
    text = written_out(as_text("<|im_start|> caf\udce9.py"))
    assert str(text) == "<|im_start|> caf\\xe9.py" and untrusted_spans_of(text)


class _Whole(FakeNative):
    """Keeps the words of WHOLE one token whatever *parse_special* says."""

    def tokenize(self, vocab, raw, n_raw, buf, n_max, add_special=True, parse_special=True):
        self.calls.append((raw.decode(), parse_special))
        ids = _encode(raw.decode())
        for i, number in enumerate(ids):
            buf[i] = number
        return len(ids)


@pytest.mark.parametrize("untrusted", [as_text, lambda text: compose(untrusted_span(text))])
def test_llama_cpp_reads_a_mark_in_a_file_as_text(untrusted):
    native, tok = _Whole(), _tokenizer()
    with patch(_LLAMA_API + ".llama_tokenize", side_effect=native.tokenize), \
            patch(_LLAMA_API + ".llama_model_chat_template", return_value="...<think>\n"), \
            patch.object(type(tok), "token_to_piece_bytes", lambda self, token: _decode([token]).encode()):
        tok._marks = tok._read_marks(object())
        prompt = compose("<think>", untrusted("see <think> here"), "<think>")
        ids = tok.encode(str(prompt), add_bos=False, untrusted_ranges=untrusted_spans_of(prompt))
    assert _decode(ids) == str(prompt)
    assert [i for i, number in enumerate(ids) if number == THINK] == [0, len(ids) - 1]


def test_a_model_whose_marks_cannot_be_read_still_loads():
    tok = _tokenizer()
    with patch(_LLAMA_API + ".llama_model_chat_template", side_effect=RuntimeError("no")):
        assert tok._read_marks(object()) == ()


def test_transformers_reads_a_mark_in_a_file_as_text():
    pytest.importorskip("transformers", exc_type=ImportError)
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import AddedToken, PreTrainedTokenizerFast

    from localm.inference.backends._hf_worker import _tokenize_prompt
    letters = pre_tokenizers.ByteLevel.alphabet()
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(letters))}, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=core)
    tok.add_tokens([AddedToken("<think>", special=False)])
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}<think>"
    messages = [{"role": "user", "content": as_text("see <think> here")}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = [int(i) for i in _tokenize_prompt(tok, messages, text, "cpu")["input_ids"][0]]
    assert ids.count(tok.convert_tokens_to_ids("<think>")) == 1 and ids[-1] == tok.convert_tokens_to_ids("<think>")
    assert tok.decode(ids, clean_up_tokenization_spaces=False) == "see <think> here\n<think>"
