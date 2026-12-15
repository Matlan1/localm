# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conditioning inputs of ACE-Step v1."""

import builtins

import pytest

from localm.media.acestep_v1 import V1Error, constants, text

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _english(monkeypatch):
    monkeypatch.setattr(text, "_identify", lambda words: "en")


class _Tok:
    """Stand-in lyric tokenizer: one id per character plus a recorded call log."""

    def __init__(self):
        self.seen = []

    def encode(self, value):
        self.seen.append(value)
        return type("E", (), {"ids": [100 + (ord(c) % 50) for c in value]})()


def test_blank_lyrics_give_one_pad_id():
    assert text.lyric_ids(_Tok(), "") == [0]
    assert text.lyric_ids(_Tok(), "   \n ") == [0]


def test_marker_lines_are_english_and_each_line_ends_with_two():
    tok = _Tok()
    ids = text.lyric_ids(tok, "[verse]\nhello there")
    assert ids[0] == 261 and ids[-1] == 2 and ids.count(2) == 2
    assert tok.seen[0].startswith("[en][verse]")
    assert tok.seen[1].startswith("[en]hello")


def test_spaces_become_space_tokens_and_text_is_lowercased():
    tok = _Tok()
    text.lyric_ids(tok, 'Hello   "World"')
    assert tok.seen == ["[en]hello[SPACE]world"]


def test_chinese_without_pypinyin_names_it(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pypinyin":
            raise ImportError("no pypinyin")
        return real(name, *a, **k)

    pytest.importorskip("pypinyin")
    monkeypatch.setattr(text, "_identify", lambda words: "zh")
    control = text.lyric_ids(_Tok(), "你好 世界")
    assert control[0] == 261
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(V1Error, match="pypinyin"):
        text.lyric_ids(_Tok(), "你好 世界")


def test_english_and_japanese_need_no_pypinyin(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pypinyin":
            raise ImportError("no pypinyin")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert text.lyric_ids(_Tok(), "hello world")[0] == 261
    monkeypatch.setattr(text, "_identify", lambda words: "ja")
    tok = _Tok()
    assert text.lyric_ids(tok, "[verse]\nきらきら ひかる")[0] == 261
    assert tok.seen[1].startswith("[ja]")


def test_over_the_token_limit_is_refused():
    big = "word " * (constants.MAX_LYRIC_TOKENS + 10)
    with pytest.raises(V1Error, match="4096"):
        text.lyric_ids(_Tok(), big)


def test_weak_query_hooks_scale_only_the_second_branch_and_are_removed():
    lin = torch.nn.Linear(3, 3, bias=False)
    torch.nn.init.constant_(lin.weight, 1.0)
    x = torch.ones(2, 3)
    with text.weak_queries([lin]):
        inside = lin(x)
        assert len(lin._forward_hooks) == 1
    assert len(lin._forward_hooks) == 0
    assert inside[0].tolist() == [3.0, 3.0, 3.0]
    assert inside[1].tolist() == pytest.approx([0.03, 0.03, 0.03])


def test_trailing_whitespace_is_stripped_before_tokenising():
    seen = []

    class Tok:
        def encode(self, value):
            seen.append(value)
            return type("E", (), {"ids": [5, 1]})()

    class Comps:
        tokenizer = Tok()
        umt5 = None

    with pytest.raises(AttributeError):
        text.encode_tags("lofi piano  \n", Comps(), "cpu")
    assert seen == ["lofi piano"]


def test_language_is_zxx_without_words_outside_section_tags_and_identified_otherwise(monkeypatch):
    seen = []
    monkeypatch.setattr(text, "_identify", lambda words: seen.append(words) or "fr")
    assert text.language_of("[verse] \n [chorus]") == "zxx"
    assert text.language_of("[verse]\nbonjour le monde") == "fr"
    assert seen == ["bonjour le monde"]


def test_language_identification_names_the_package_when_it_is_missing(monkeypatch):
    monkeypatch.undo()
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("py3langid"):
            raise ImportError("no py3langid")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(V1Error, match="py3langid"):
        text.language_of("hello world")


def test_lyrics_strength_scales_only_the_lyric_part_of_the_conditioning(monkeypatch):
    torch = pytest.importorskip("torch")
    tags = torch.ones(2, 3, 4)

    class Encoder:
        encoders = [type("L", (), {"self_attn": type("A", (), {"linear_q": torch.nn.Identity()})()})()
                    for _ in range(6)]

    class Dit:
        lyric_encoder = Encoder()

        @staticmethod
        def encode(hidden, attention, speaker, ids, mask):
            return torch.ones(2, 1 + 3 + ids.shape[1], 4), torch.ones(2, 1 + 3 + ids.shape[1])

    comps = type("C", (), {"dit": Dit(), "lyric_tokenizer": object()})()
    monkeypatch.setattr(text, "encode_tags", lambda t, c, d: (tags, torch.ones(2, 3)))
    monkeypatch.setattr(text, "lyric_ids", lambda tok, lyrics: [5, 6])
    base, _ = text.condition(comps, "t", "la", "cpu")
    scaled, _ = text.condition(comps, "t", "la", "cpu", lyrics_strength=0.5)
    assert torch.equal(base, torch.ones(2, 6, 4))
    assert torch.equal(scaled[:, :4], torch.ones(2, 4, 4)) and torch.equal(scaled[:, 4:], torch.full((2, 2, 4), 0.5))
