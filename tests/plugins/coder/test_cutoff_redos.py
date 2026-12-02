# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cut-off scanners stay linear on hostile text, and the helpers that
replaced their regexes match exactly what those regexes matched."""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import pytest

from localm.plugins.coder.tools import cutoff

_OLD_DQ = re.compile(r'"(?:\\.|[^"\\\n])*"', re.DOTALL)
_OLD_SQ = re.compile(r"'(?:\\.|[^'\\\n])*'", re.DOTALL)
_OLD_BLOCK_SCALAR = re.compile(r"[|>][+\-0-9]*[ \t]*(?:#.*)?$", re.MULTILINE)
_OLD_IDENT = re.compile(r"[A-Za-z_$][\w$]*$")
_OLD_SUBSET = re.compile(r"<!DOCTYPE[^>]*\[")

_BUDGET_SECONDS = 2.0


def _time(name: str, text: str) -> float:
    started = time.perf_counter()
    cutoff.unclosed_end(Path(name), text)
    return time.perf_counter() - started


def test_many_doctype_openers_do_not_go_quadratic() -> None:
    assert _time("x.xml", "<!DOCTYPE" * 30_000) < _BUDGET_SECONDS


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("x.js", '"' + '\\"' * 150_000),
        ("x.js", "'" + "\\'" * 150_000),
        ("x.yaml", "a: >#" * 150_000),
        ("x.yaml", ">#" * 150_000),
        ("x.yaml", "a:" + " " * 150_000 + "x"),
        ("x.js", "$" * 150_000 + "/"),
        ("x.html", "<script>" + "<" * 150_000),
    ],
)
def test_hostile_text_stays_fast(name: str, text: str) -> None:
    assert _time(name, text) < _BUDGET_SECONDS


def _rand(rng: random.Random, alphabet: str, limit: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, limit)))


def test_skip_quoted_matches_the_old_string_regexes() -> None:
    rng = random.Random(4711)
    for _ in range(4000):
        body = _rand(rng, "ab\\\"'\n ", 12)
        for quote, old in (('"', _OLD_DQ), ("'", _OLD_SQ)):
            text = _rand(rng, "x ", 3) + quote + body
            j = text.index(quote)
            m = old.match(text, j)
            assert cutoff._skip_quoted(text, j) == (m.end() if m else -1), text


def test_block_scalar_header_matches_the_old_regex() -> None:
    rng = random.Random(4712)
    for _ in range(4000):
        text = _rand(rng, "x ", 2) + rng.choice("|>x") + _rand(rng, "+-09 \t#a\r\n", 10)
        i = rng.randint(0, len(text) - 1)
        m = _OLD_BLOCK_SCALAR.match(text, i)
        assert cutoff._block_scalar_header_end(text, i) == (m.end() if m else -1), (text, i)


def test_trailing_identifier_matches_the_old_regex() -> None:
    rng = random.Random(4713)
    for _ in range(4000):
        text = _rand(rng, "aZ_$09 .(", 40) + rng.choice("aZ_$")
        k = len(text) - 1
        m = _OLD_IDENT.search(text[max(0, k - 16):k + 1])
        assert cutoff._trailing_identifier(text, k) == (m.group(0) if m else ""), text


def test_internal_subset_matches_the_old_regex() -> None:
    rng = random.Random(4714)
    pieces = ["<!DOCTYPE", "[", ">", " x", "\n", "<a>"]
    for _ in range(4000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 9)))
        assert cutoff._has_internal_subset(text) == bool(_OLD_SUBSET.search(text)), text


def test_raw_text_elements_still_end_at_their_closing_tag() -> None:
    assert cutoff.unclosed_end(Path("a.html"), "<script>if (a < b) {}</SCRIPT><p>x</p>") is None
    assert cutoff.unclosed_end(Path("a.html"), "<style>a { }") == "a <style> element opened on line 1"
    assert cutoff.unclosed_end(Path("a.xml"), '<!DOCTYPE a [<!ENTITY e "x">]><a>') is None
