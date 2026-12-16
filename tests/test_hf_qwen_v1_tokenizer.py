"""localm's own Qwen v1 tokenizer encodes and decodes as tiktoken does over a
``qwen.tiktoken`` file with the Qwen split pattern and special tokens."""
from __future__ import annotations

import base64
import itertools
import json
from pathlib import Path

import pytest

pytest.importorskip("transformers")
tiktoken = pytest.importorskip("tiktoken")

from localm.inference.backends import _hf_qwen_v1  # noqa: E402

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL_START = 151643
WORDS = [b"he", b"ll", b"llo", b"hello", b" w", b"or", b"ld", b" world", b"Hel", b"th", b"the",
         b" the", b"ing", b"\xe6\x97", b"\xe6\x97\xa5", b"\xe6\x9c\xac", b"\xc3\xa9", b"\n\n"]
SAMPLES = ["Hello, world! 12345", "the thing is hello world", "naive cafe 日本語",
           "  two  spaces\n\nnew line", "it's I'm we'll", "<|im_start|>user\nhi<|im_end|>",
           "<|extra_204|> and <|endoftext|>", "", "é é"]


def _ranks() -> dict:
    ranks = {bytes([i]): i for i in range(256)}
    for word in WORDS:
        ranks.setdefault(word, len(ranks))
    for width in (2, 3):
        for parts in itertools.product(range(256), repeat=width):
            if len(ranks) >= SPECIAL_START:
                return ranks
            ranks.setdefault(bytes(parts), len(ranks))
    raise AssertionError("vocabulary could not be filled")


def _write(path, ranks):
    path.write_text("".join(f"{base64.b64encode(t).decode()} {r}\n" for t, r in ranks.items()))
    return path


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
    ranks = _ranks()
    assert len(ranks) == SPECIAL_START
    return _write(tmp_path_factory.mktemp("qwen-vocab") / "qwen.tiktoken", ranks), ranks


@pytest.fixture(scope="module")
def tokenizer(vocab):
    return _hf_qwen_v1.QWenTokenizer(str(vocab[0]))


@pytest.fixture(scope="module")
def reference(vocab):
    specials = {t: SPECIAL_START + i for i, t in enumerate(
        ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] + [f"<|extra_{i}|>" for i in range(205)])}
    return tiktoken.Encoding("Qwen", pat_str=PATTERN, mergeable_ranks=vocab[1],
                             special_tokens=specials)


@pytest.mark.parametrize("text", SAMPLES)
def test_ids_are_those_of_tiktoken_with_the_qwen_pattern(tokenizer, reference, text):
    import unicodedata
    want = reference.encode(unicodedata.normalize("NFC", text), allowed_special="all",
                            disallowed_special=())
    assert tokenizer(text)["input_ids"] == want


def test_the_pattern_is_the_one_in_the_module():
    assert _hf_qwen_v1.PAT_STR == PATTERN


def test_special_tokens_in_text_take_ids_from_151643(tokenizer):
    ids = tokenizer("<|im_start|>user\nhi<|im_end|>")["input_ids"]
    assert ids[0] == SPECIAL_START + 1 and ids[-1] == SPECIAL_START + 2
    assert tokenizer.eod_id == SPECIAL_START
    assert (tokenizer.im_start_id, tokenizer.im_end_id) == (SPECIAL_START + 1, SPECIAL_START + 2)
    assert len(tokenizer) == tokenizer.vocab_size == SPECIAL_START + 208
    assert tokenizer.convert_tokens_to_ids("<|extra_204|>") == SPECIAL_START + 207


def test_decode_round_trips_and_can_skip_special_tokens(tokenizer):
    text = "Hello, world! 日本語 café\n\nnext"
    assert tokenizer.decode(tokenizer(text)["input_ids"]) == text
    ids = tokenizer("<|im_start|>hi<|im_end|>")["input_ids"]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "hi"
    assert tokenizer.decode(ids) == "<|im_start|>hi<|im_end|>"


def test_text_is_normalised_to_nfc(tokenizer):
    assert tokenizer("é")["input_ids"] == tokenizer("é")["input_ids"]


def test_regular_tokens_cannot_be_added(tokenizer):
    with pytest.raises(ValueError, match="regular tokens"):
        tokenizer._add_tokens(["hello"], special_tokens=False)
    with pytest.raises(ValueError, match="unknown special"):
        tokenizer._add_tokens(["<|nope|>"], special_tokens=True)


def test_a_vocabulary_with_a_gap_is_refused(tmp_path, vocab):
    ranks = dict(vocab[1])
    ranks.pop(b"\n\n")
    path = _write(tmp_path / "qwen.tiktoken", ranks)
    with pytest.raises(ValueError, match="without gaps"):
        _hf_qwen_v1.QWenTokenizer(str(path))


def test_two_tokens_with_one_rank_are_refused(tmp_path, vocab):
    ranks = dict(vocab[1])
    ranks[b"hello"] = ranks[b"he"]
    path = _write(tmp_path / "qwen.tiktoken", ranks)
    with pytest.raises(ValueError, match="one rank"):
        _hf_qwen_v1.QWenTokenizer(str(path))


def test_auto_tokenizer_loads_the_folder_without_trust_and_chat_uses_chatml(tmp_path, vocab):
    from transformers import AutoTokenizer
    (tmp_path / "qwen.tiktoken").write_bytes(vocab[0].read_bytes())
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "model_max_length": 8192, "tokenizer_class": "QWenTokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_qwen.QWenTokenizer", None]}}))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen", "seq_length": 16, "hidden_size": 32, "kv_channels": 16,
        "num_attention_heads": 2, "num_hidden_layers": 1}))
    assert _hf_qwen_v1.register() in (True, False)
    loaded = AutoTokenizer.from_pretrained(str(tmp_path), trust_remote_code=False)
    assert type(loaded).__name__ == "QWenTokenizer"
    text = loaded.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                      add_generation_prompt=True)
    assert text == ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")


def test_a_processor_lookup_of_the_tokenizer_finds_the_tokenizer_itself(tokenizer):
    assert getattr(tokenizer, "tokenizer", tokenizer) is tokenizer


def test_the_vocabulary_is_saved_under_the_prefix_it_was_asked_for(tmp_path, tokenizer):
    plain = tokenizer.save_vocabulary(str(tmp_path))
    named = tokenizer.save_vocabulary(str(tmp_path), filename_prefix="copy")
    assert [Path(p).name for p in (*plain, *named)] == ["qwen.tiktoken", "copy-qwen.tiktoken"]
    assert Path(named[0]).read_bytes() == Path(plain[0]).read_bytes()
