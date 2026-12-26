"""A very long word or the same mark again and again cannot make the server stand still, and a normal text gives what it gave.

The comparisons keep the earlier patterns as the measure and try both on random mixtures, letters of other alphabets included."""
from __future__ import annotations

import random
import re

import pytest

from localm import textlang, voice_formats
from localm.inference import tool_formats
from localm.memory import clauses
from localm.model_manager import missing_packages
from localm.plugins.builtin.rag import plug
from tests.test_coder_reads_marks_once import LONG, many, quick

LETTERS = ["\u00fc", "\u00c9", "\u540d", "a\u0301", "\u00df"]


def _words(lyrics: str) -> str:
    from localm.media.acestep_v1 import text
    return text._words(lyrics)


@pytest.mark.parametrize("read, part, end", [
    (lambda text: textlang.as_one(["a"], text), "a", ""), (lambda text: textlang.as_one(["a"], text), "\u00e4", ""), (lambda text: textlang.as_one(["a"], text), "a-", ""),
    (voice_formats._one_line, " ", "x"), (_words, "[", ""), (tool_formats.read_choice, "<think>", ""),
    (missing_packages.strip_pip_instructions, " ", "x"), (missing_packages.strip_pip_instructions, "Run ", ""),
    (lambda text: plug._joined([f"{text} ", "a", "b"]), "a", ""),
    (clauses.split_foreign, "translate ", ""), (clauses.split_foreign, "translate a:b ", ""), (clauses.split_foreign, "\u00ab", ""), (clauses.split_foreign, "\u201c", ""),
    (clauses.split_foreign, "a: x\n", ""), (clauses.split_foreign, "this\nmail reddit ", ""), (clauses.split_foreign, "write a translate story ", ""),
], ids=["word", "umlaut", "hyphens", "blanks", "tags", "thought", "pip", "run", "answer", "translate", "colon", "angles", "quotes", "speakers", "two_lines", "one_in_another"])
def test_a_prepared_text_is_read_in_a_moment(read, part, end):
    for length, most in ((1_500, 0.3), (20_000, 0.5), (LONG, 1)):
        quick(lambda length=length: read(many(part)[:length] + end), most)


def _mixtures(parts: list[str], count: int = 6000):
    chance = random.Random("".join(parts))
    for _ in range(count):
        yield "".join(chance.choices(parts + LETTERS, k=chance.randint(1, 14)))


BEFORE = {
    "words": (textlang._JOINED_RE.findall, re.compile(r"\w+(?:['\u2019\u2010\u2011-]\w+)+").findall, ["a", "-", "'", "\u2019", " ", "x-y", "1", "\n"]),
    "line": (voice_formats._one_line, lambda text: re.sub(r"\s*[\r\n]+\s*", " ", text).strip(), [" ", "\n", "\r\n", "a", "  ", "\t", "\u2028"]),
    "lyrics": (_words, lambda text: re.sub(r"\[[^\]]*\]", " ", text).strip(), ["[", "]", "[verse]", "a", "\n", " ", "la la"]),
    "choice": (tool_formats.read_choice, lambda text: {"A": "A", "B": "B"}.get(re.sub(r"(?s)<think>.*?</think>", "", text).rpartition("</think>")[2].strip()),
               ["<think>", "</think>", "A", "B", " ", "x", "\n"]),
}


@pytest.mark.parametrize("name", list(BEFORE))
def test_a_text_gives_what_it_gave(name):
    now, before, parts = BEFORE[name]
    seen = 0
    for text in _mixtures(parts):
        assert now(text) == before(text), repr(text)
        seen += bool(before(text))
    assert seen > 50


def test_pieces_of_an_answer_are_joined_as_before():
    assert plug._joined(["one two", "two three", "four"]) == "one two three four"
    assert plug._joined(["the \u00dcber", "\u00dcberschrift is", " here"]) == "the \u00dcberschrift is here"
    assert plug._joined(["a b\n", "b c"]) == "a b c"


@pytest.mark.parametrize("text, left", [
    ("It needs foo. Run `pip install foo`. Then go on.", "It needs foo. Then go on."), ("Please run pip install foo-b\u00e4r\nand wait", "and wait"),
    ("a   pip install b", "a"), ("Try running `pip install a`  Run `pip install b` end", "end"), ("no such words", "no such words")])
def test_pip_instructions_are_taken_out(text, left):
    assert missing_packages.strip_pip_instructions(text) == left


@pytest.mark.parametrize("turn, own, foreign", [
    ("Translate this mail: I live in K\u00f6ln", "Translate this mail:", " I live in K\u00f6ln"),
    ("I like tea.\ntranslate a:b\nThanks", "I like tea.\ntranslate a:b\nThanks", ""),
    ("He said \u00abI live in Rome\u00bb and \u00ab left", 'He said  ""  and \u00ab left', "\u00abI live in Rome\u00bb"),
    ("Er sagte \u201eich wohne in K\u00f6ln\u201c heute", 'Er sagte  ""  heute', "\u201eich wohne in K\u00f6ln\u201c"),
    ("A \u201cmy cat\u201d and \u201c my dog", 'A  ""  and \u201c my dog', "\u201cmy cat\u201d"),
    ("How can I improve this\nReddit post: I am a nurse and I hate my job", "How can I improve this\nReddit post:", " I am a nurse and I hate my job"),
    ("Wie k\u00fcrze ich diesen\nText: Ich wohne in K\u00f6ln", "Wie k\u00fcrze ich diesen\nText: Ich wohne in K\u00f6ln", ""),
    ("Can you check this grammar\nparagraph I has two dogs", "Can you check this grammar\n", "paragraph I has two dogs"),
    ("I like green tea", "I like green tea", "")])
def test_what_is_quoted_or_handed_over_is_told_apart(turn, own, foreign):
    assert clauses.split_foreign(turn) == (own, foreign)


def test_requests_about_a_text_are_found_as_before():
    seen = 0
    for text in ("cet reddit\narticle", "this\ntranslate\nmail", "this\nreddit post: a", "this grammar\nparagraph a"):
        before = [one.span() for one in clauses._HANDED_OVER.finditer(text)]
        assert before and [one.span() for one in clauses._handed_over(text)] == before, repr(text)
    for text in _mixtures(["translate ", "this", "\n", " ", "reddit post", "mail", ":", ": ", "a:b", "write a ", "story", "diesen text", "grammar ", "cet ", "article", "\n", ' ""', "answer ", "? "], 20_000):
        before = [one.span() for one in clauses._HANDED_OVER.finditer(text)]
        assert [one.span() for one in clauses._handed_over(text)] == before, repr(text)
        seen += len(before)
    assert seen > 1000


def test_a_mark_that_nothing_ends_quotes_nothing():
    before = re.compile("```.*?(?:```|\\Z)|^>.*$|\u201c[^\u201d\n]*\u201d|\u201e[^\u201c-\u201e\"]*[\u201c\u201d\"]|\u00ab[^\u00bb]*\u00bb|(?<!\\d)\"[^\"]*\"", re.DOTALL | re.MULTILINE)
    for turn in _mixtures(["\u00ab", "\u00bb", "\u201c", "\u201d", "\u201e", '"', "```", "\n", "> ", "my", " ", "1"], 20_000):
        said: list[str] = []
        assert clauses._without_quotes(turn, lambda one, said=said: said.append(one) or "#") == before.sub("#", turn), repr(turn)
        assert said == [one[0] for one in before.finditer(turn)], repr(turn)


def test_long_lyrics_are_refused_before_all_of_them_are_read(monkeypatch):
    from localm.media.acestep_v1 import V1Error, text
    read = []
    monkeypatch.setattr(text, "language_of", lambda lyrics: "en")

    class Tokenizer:
        def encode(self, line):
            read.append(line)
            return type("Encoded", (), {"ids": [1] * 10})

    with pytest.raises(V1Error, match=r"too long .*\(more than 4096 tokens\)"):
        text.lyric_ids(Tokenizer(), "la la\n" * 50_000)
    assert len(read) < 500
    with pytest.raises(V1Error, match=r"too long .*\(33002 tokens, at most 4096\)"):
        text.lyric_ids(Tokenizer(), "la la\n" * 3_000)
    assert len(text.lyric_ids(Tokenizer(), "la la\n" * 100)) == 1 + 100 * 11 + 1
    assert len(text.lyric_ids(Tokenizer(), "la " * 10_000)) == 1 + 11
