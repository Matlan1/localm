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


def test_traditional_men_keeps_the_neutral_tone(monkeypatch):
    pytest.importorskip("pypinyin")
    monkeypatch.setattr(text, "_identify", lambda words: "zh")
    tok = _Tok()
    text.lyric_ids(tok, "我們的愛")
    assert tok.seen == ["[zh-cn]wo3men5de5ai4"]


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


class _Recorder:
    """A fake transformer and encoder pair that records how each branch was encoded."""

    def __init__(self):
        self.calls = []
        queries = [torch.nn.Identity() for _ in range(6)]
        self.queries = queries
        self.lyric_encoder = type("E", (), {"encoders": [
            type("L", (), {"self_attn": type("A", (), {"linear_q": q})()})() for q in queries]})()

    def encode(self, hidden, attention, speaker, ids, mask):
        weak = [len(self.queries[i]._forward_hooks) for i in (4, 5)]
        self.calls.append({"text_zero": bool(hidden.abs().sum() == 0), "lyric_zero": bool(ids.abs().sum() == 0),
                           "speaker_zero": bool(speaker.abs().sum() == 0), "weak_lyric": weak == [1, 1],
                           "text_len": hidden.shape[1]})
        return torch.ones(1, 1 + hidden.shape[1] + ids.shape[1], 4), mask


def _components(monkeypatch, recorder):
    comps = type("C", (), {"dit": recorder, "lyric_tokenizer": object()})()
    weak_calls = []

    def fake_tags(tags, components, device, weak=False):
        weak_calls.append(weak)
        return torch.full((1, 3, 4), 0.5 if weak else 1.0), torch.ones(1, 3, dtype=torch.long)

    monkeypatch.setattr(text, "encode_tags", fake_tags)
    monkeypatch.setattr(text, "lyric_ids", lambda tok, lyrics: [5, 6])
    return comps, weak_calls


def _options(**kw):
    from localm.media.acestep_v1.options import SamplerOptions
    return SamplerOptions(**kw)


def test_default_conditioning_has_a_cond_and_a_weakened_null_branch(monkeypatch):
    rec = _Recorder()
    comps, weak_calls = _components(monkeypatch, rec)
    out = text.condition(comps, "t", "la", "cpu", _options())
    assert set(out) == {"cond", "null"}
    assert weak_calls == [False, True]
    assert rec.calls[0]["weak_lyric"] is False and rec.calls[0]["lyric_zero"] is False
    assert rec.calls[1]["weak_lyric"] is True and rec.calls[1]["lyric_zero"] is False
    assert rec.calls[1]["text_zero"] is False and rec.calls[1]["speaker_zero"] is True


def test_without_the_lyric_and_tag_weakening_the_null_branch_is_all_zero(monkeypatch):
    rec = _Recorder()
    comps, weak_calls = _components(monkeypatch, rec)
    text.condition(comps, "t", "la", "cpu", _options(erg_lyric=False))
    assert weak_calls == [False]
    assert rec.calls[1] == dict(rec.calls[1], text_zero=True, lyric_zero=True, weak_lyric=False)


def test_tag_weakening_off_zeroes_the_null_text_but_keeps_the_weak_lyrics(monkeypatch):
    rec = _Recorder()
    comps, weak_calls = _components(monkeypatch, rec)
    text.condition(comps, "t", "la", "cpu", _options(erg_tag=False))
    assert weak_calls == [False]
    assert rec.calls[1]["text_zero"] is True and rec.calls[1]["weak_lyric"] is True


def test_double_condition_adds_a_text_only_branch(monkeypatch):
    rec = _Recorder()
    comps, _ = _components(monkeypatch, rec)
    out = text.condition(comps, "t", "la", "cpu", _options(text_guidance=2.0, lyric_guidance=3.0))
    assert set(out) == {"cond", "null", "text_only"}
    assert rec.calls[2]["text_zero"] is False and rec.calls[2]["weak_lyric"] is True
    rec2 = _Recorder()
    comps2, _ = _components(monkeypatch, rec2)
    text.condition(comps2, "t", "la", "cpu", _options(text_guidance=2.0, lyric_guidance=3.0, erg_lyric=False))
    assert rec2.calls[2]["lyric_zero"] is True and rec2.calls[2]["weak_lyric"] is False


def test_lyrics_strength_scales_only_the_lyric_part_of_every_branch(monkeypatch):
    rec = _Recorder()
    comps, _ = _components(monkeypatch, rec)
    out = text.condition(comps, "t", "la", "cpu", _options(lyrics_strength=0.5))
    for name in ("cond", "null"):
        hidden = out[name][0]
        assert torch.equal(hidden[:, :4], torch.ones(1, 4, 4))
        assert torch.equal(hidden[:, 4:], torch.full((1, 2, 4), 0.5))


@pytest.mark.parametrize("blank", ["", "  \n "])
def test_a_song_without_lyrics_asks_for_an_instrumental_with_the_structure_tag(monkeypatch, blank):
    rec = _Recorder()
    comps, _ = _components(monkeypatch, rec)
    sent, masks = [], []
    monkeypatch.setattr(text, "lyric_ids", lambda tok, lyrics: sent.append(lyrics) or [5, 6])
    real = rec.encode
    rec.encode = lambda hidden, attention, speaker, ids, mask: masks.append(mask.tolist()) or \
        real(hidden, attention, speaker, ids, mask)
    out = text.condition(comps, "t", blank, "cpu", _options(lyrics_strength=3.0))
    assert sent == ["[inst]"] and masks == [[[1, 1]], [[1, 1]]]
    assert torch.equal(out["cond"][0], torch.ones_like(out["cond"][0]))


def test_the_instrumental_tag_is_one_marker_line_in_the_lyric_vocabulary():
    from tokenizers import Tokenizer

    from localm.media.acestep_v1.weights import VENDOR
    tokenizer = Tokenizer.from_file(str(VENDOR / "vocab.json"))
    ids = text.lyric_ids(tokenizer, text.INSTRUMENTAL_LYRICS)
    assert ids == [261, tokenizer.token_to_id("[en]"), tokenizer.token_to_id("[inst]"), 2]
