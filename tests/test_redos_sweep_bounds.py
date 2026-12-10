# SPDX-License-Identifier: AGPL-3.0-or-later
"""Superlinear-backtracking bounds for the sites found by the repo-wide sweep.

The sibling bounds file covers the statically-flagged patterns. This file covers
what the sweep found after those closed, and the extras are not a long tail of
the same thing:

  * jobs/webtool.py carries a SECOND COPY of two patterns the coder's parser was
    already fixed for, and nothing flags the copy.
  * _top_level_objects is NOT A REGEX. It is a hand-rolled brace scanner with the
    identical many-start-positions defect, so no regex-shaped query could find
    it.
  * rag/extract.py had already been hardened for this class in its CONTENT group
    and left the ATTRIBUTE group with the same shape. It is reached by a crafted
    .docx, not by model output.

Same two assertions per site as the alert file: a wall-clock bound on the witness
(the defect), and a semantic check that real input still parses (the regression
risk). Budgets sit orders of magnitude clear of both sides.
"""

from __future__ import annotations

import gc
import re
import time

import pytest

from localm._log_digest import _LOG_LINE_RE
from localm.plugins.builtin.jobs.webtool import (
    _strip_think, _top_level_objects, parse_web_call, parse_web_calls)
from localm.plugins.coder.tools.files import (
    _WS_FALLBACK_MAX_TEXT, _WS_FALLBACK_MAX_TOKENS, _resolve_edit)

BUDGET = 0.5

# A linear parser takes about 4x as long on 4x the input, a quadratic one about
# 16x, a cubic one about 64x. The bound sits between linear and quadratic.
GROWTH_FACTOR = 4
MAX_GROWTH_RATIO = 9.0
# Below this a run is fast enough that its timing is noise, whatever the ratio.
FAST_ENOUGH = 0.05
# A parser that has become uniformly slow keeps its ratio, so the largest
# witness must also finish under this many seconds.
CEILING_S = 2.0
_REPEATS = 3


def _timed_cpu(fn, *a, **kw):
    """``(fn(*a, **kw), seconds)``, the seconds being the CPU time of the calling
    thread (time.thread_time), not wall-clock and not the whole process.

    Wall-clock elapsed time includes time this process spent DESCHEDULED while
    an unrelated process on the same box used the CPU, so a sibling process
    hogging a core inflates it. The CPU time of the process counts every thread
    in it, so a thread another test left running in the same worker inflates it.
    The calling thread's CPU time counts only the cycles spent executing *fn*."""
    start = time.thread_time()
    result = fn(*a, **kw)
    return result, time.thread_time() - start


def _best_seconds(fn, text):
    """Fastest of a few runs of ``fn(text)`` in wall-clock seconds, with the
    garbage collector off so a collection of objects other tests left behind
    cannot land inside the measurement. The minimum discards runs a busy runner
    descheduled."""
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        best = None
        for _ in range(_REPEATS):
            start = time.perf_counter()
            fn(text)
            elapsed = time.perf_counter() - start
            best = elapsed if best is None else min(best, elapsed)
        return best
    finally:
        if was_enabled:
            gc.enable()


def _assert_scales_linearly(fn, make_witness, size, label):
    """``fn`` on ``make_witness(size)`` must cost at most MAX_GROWTH_RATIO times
    what it costs on a witness GROWTH_FACTOR times smaller.

    The bound compares the parser with itself on the same machine in the same
    moment, so it holds on a slow or loaded runner and still fails when the cost
    grows faster than the input. A run under FAST_ENOUGH seconds passes whatever
    the ratio; a run over CEILING_S seconds fails whatever the ratio."""
    small = _best_seconds(fn, make_witness(size // GROWTH_FACTOR))
    big = _best_seconds(fn, make_witness(size))
    assert big < CEILING_S, f"{label}: the largest input took {big:.3f}s"
    assert big <= max(MAX_GROWTH_RATIO * small, FAST_ENOUGH), (
        f"{label}: {GROWTH_FACTOR}x the input took {big:.3f}s against "
        f"{small:.3f}s, {big / small:.1f}x (linear is about {GROWTH_FACTOR}x)")


# ---------------------------------------------------------------------------
#  jobs/webtool.py - the second copy of the coder's tool-call patterns
# ---------------------------------------------------------------------------

# The witnesses are built by a FACTORY and the params are named. Parametrizing
# over the literal 50,000-character strings puts them in the pytest node id,
# which pytest exports as PYTEST_CURRENT_TEST, and Windows refuses an
# environment variable over 32,767 characters, so every case would ERROR in
# teardown with its assertions never evaluated.
_HOSTILE_WITNESSES = [
    # _THINK_RE: openers that never close.
    ("think_openers", lambda n: "<r >" * n, 8_000),
    # _WRAP_RE: the adjacent-quantifier cubic.
    ("wrap_spaces", lambda n: "<tool_call>" + " " * n, 4_000),
    # _top_level_objects: unmatched braces, one full scan each.
    ("unmatched_braces", lambda n: "{" * n, 16_000),
    # _FENCE_RE: the two adjacent [ \t]* quantifiers.
    ("fence_tabs", lambda n: "```" + "\t" * n, 50_000),
    # Wrapper markers with no closer anywhere.
    ("wrap_openers", lambda n: "<|tool_call>" * n, 5_000),
]


# The witnesses are built by a FACTORY and the params are named. Parametrizing
# over the literal 50,000-character strings puts them in the pytest node id,
# which pytest exports as PYTEST_CURRENT_TEST, and Windows refuses an
# environment variable over 32,767 characters, so every case would ERROR in
# teardown with its assertions never evaluated.
@pytest.mark.parametrize("name, make_witness, size", _HOSTILE_WITNESSES)
def test_parse_web_call_is_bounded_on_hostile_model_output(
        name, make_witness, size):
    """This runs on RAW MODEL OUTPUT in the jobs plugin, so every quantifier is
    reachable by whatever a poisoned page persuaded the model to emit."""
    _assert_scales_linearly(parse_web_call, make_witness, size, name)


@pytest.mark.parametrize("name, make_witness, size", _HOSTILE_WITNESSES + [
    # 2,000 well-formed but unparseable wrapped bodies AFTER the real call.
    # limit=1 never looks at them; limit=2 runs _lenient_json (4 regex passes)
    # over every one, so the cost is linear in n.
    ("junk_bodies_after_a_real_call",
     lambda n: ("<tool_call>" + "'a" * 200 + "</tool_call>") * n, 2_000),
])
def test_parse_web_calls_is_bounded_when_a_real_call_precedes_the_hostile_tail(
        name, make_witness, size):
    """``parse_web_call`` stops at the FIRST call, so on input that contains one
    the scan ends before any hostile tail is examined - the limit=1 bound above
    cannot speak for what follows a valid call.

    ``run_chat_with_web`` now asks for ``limit=2``: it runs the first call and
    needs to know whether ANY further call followed, which deliberately keeps
    scanning past the first hit. That is a new input shape reaching the same
    quantifiers, on raw model output, so it gets the same bound.

    HONEST SCOPE: the first five witnesses are enumerated into ``candidates``
    before any parsing in BOTH limits, so they cost the same either way and are
    breadth, not the new risk. Only the last one isolates the cost limit=2
    actually adds.
    """
    valid = '<tool_call>{"name": "web_search", "args": {"query": "x"}}</tool_call>'
    _assert_scales_linearly(
        lambda text: parse_web_calls(text, 2),
        lambda n: valid + make_witness(n), size, name)
    calls = parse_web_calls(valid + make_witness(size), 2)
    assert calls and calls[0]["name"] == "web_search", \
        "the bound must not have cost us the real call that precedes the junk"


@pytest.mark.parametrize("text, expected", [
    ("a<think>hidden</think>b", "ab"),
    ("x<reasoning>why</reasoning>y", "xy"),
    ("p<r>short</r>q", "pq"),
    ("<THINK>upper</THINK>kept", "kept"),          # IGNORECASE preserved
    ("<think a='1'>attrs</think>z", "z"),          # attributes preserved
    ("a<think>never closed", "a<think>never closed"),   # unterminated: left alone
    ("no markup at all", "no markup at all"),
])
def test_strip_think_still_strips_what_it_used_to(text, expected):
    assert _strip_think(text) == expected


@pytest.mark.parametrize("text, expected_name", [
    ('<|tool_call>call:web_search{"query": "x"}<tool_call|>', "web_search"),
    ('<|tool_call>{"name": "web_search", "args": {"query": "x"}}<|tool_call>', "web_search"),
    ('```json\n{"name": "fetch_url", "args": {"url": "http://x"}}\n```', "fetch_url"),
    ('{"name": "fetch_url", "args": {"url": "http://x"}}', "fetch_url"),
    ('<think>reasoning</think>{"name": "web_search", "args": {"query": "q"}}', "web_search"),
])
def test_real_web_calls_still_parse(text, expected_name):
    call = parse_web_call(text)
    assert call is not None, f"lost the call in {text!r}"
    assert call["name"] == expected_name


def test_top_level_objects_still_finds_real_objects():
    """The brace scanner's bound must not cost it a real object. It stops when no
    closing brace remains AHEAD, which cannot discard one that is still to come."""
    text = 'prose {"a": 1} more {"b": {"c": 2}} tail'
    assert list(_top_level_objects(text)) == ['{"a": 1}', '{"b": {"c": 2}}']
    # A trailing unmatched opener must not suppress the objects before it.
    assert list(_top_level_objects('{"a": 1} then {')) == ['{"a": 1}']


def test_top_level_objects_stays_linear_when_many_opens_never_balance():
    """The gap ``unmatched_braces`` above does NOT cover.

    ``"{" * 16_000`` (the existing witness) has NO closing brace anywhere, so
    the fast path (``if i > last_close: return``) fires on the very first
    unmatched opener and nothing after it is ever scanned - O(1) per
    remaining character. That never exercises the OTHER failure path: a scan
    from ``i`` that runs all the way through ``last_close`` and never
    balances, even though a closing brace exists somewhere ahead.

    ``"{" * n + "}"`` forces exactly that: n opens, one stray close far away.
    ``last_close`` sits at the very end, so every one of the n opens passes
    the ``i > last_close`` guard and pays a real scan through last_close that
    fails; a recovery that retries the SAME scan from the very next character
    is O(n) per position, O(n^2) overall. Bounded, this is near-instant, so
    2.0s leaves a wide margin while still catching a multi-second regression.

    Asserted on CPU time (_timed_cpu), not wall-clock: this test can run
    concurrently with other work on this box, and a wall-clock bound would be
    flaky under that shared load."""
    hostile = ("{" * 8_000) + "}"
    result, cpu_elapsed = _timed_cpu(parse_web_call, hostile)
    assert cpu_elapsed < 2.0, (
        f"parse_web_call used {cpu_elapsed:.2f}s of CPU time on 8,000 "
        "unbalanced opens plus one stray closing brace - the per-position "
        "balance rescan is quadratic again")
    assert result is None


# ---------------------------------------------------------------------------
#  rag/extract.py - reached by a crafted .docx, not by model output
# ---------------------------------------------------------------------------

_DOCX_ATTR_SUB = re.compile(r"<w:(?:tab|br|cr)\b[^<>]*/?>")
_DOCX_RUN_FIND = re.compile(r"<w:t\b[^<>]*>([^<]*)</w:t>")


@pytest.mark.parametrize("label, pattern, make_witness", [
    ("attr_sub_unclosed_br", _DOCX_ATTR_SUB, lambda n: "<w:br" * n),
    ("run_find_unclosed_t", _DOCX_RUN_FIND, lambda n: "<w:t" * n),
])
def test_docx_tag_scans_are_bounded(label, pattern, make_witness):
    """The attribute class ``[^>]*`` is bounded only by ``>``, so a document with
    no ``>`` after an opener runs to end-of-text and backtracks once per opener.
    Excluding ``<`` as well stops each attempt at the next tag, which XML
    guarantees is where an attribute value ends."""
    _assert_scales_linearly(pattern.findall, make_witness, 20_000, label)


def test_well_formed_docx_xml_is_parsed_identically():
    """The bound must not narrow what a real document matches - attribute values
    with namespaces and spaces are ordinary in .docx."""
    xml = ('<w:p><w:r><w:t xml:space="preserve">Hello </w:t></w:r>'
           '<w:r><w:tab/><w:t>World</w:t></w:r></w:p>')
    assert _DOCX_ATTR_SUB.sub("\t", xml) == (
        '<w:p><w:r><w:t xml:space="preserve">Hello </w:t></w:r>'
        '<w:r>\t<w:t>World</w:t></w:r></w:p>')
    assert _DOCX_RUN_FIND.findall(xml) == ["Hello ", "World"]


# ---------------------------------------------------------------------------
#  _log_digest.py - bug-report and diagnostics parsing
# ---------------------------------------------------------------------------

def test_log_line_pattern_is_bounded_on_a_long_space_run():
    """``\\s+([^:]+)`` lets both quantifiers claim the same run, because whitespace
    is a SUBSET of ``[^:]``."""
    _assert_scales_linearly(
        _LOG_LINE_RE.match,
        lambda n: "2026-01-01 00:00:00,000 X" + " " * n + "y" * n,
        8_000, "log-line match")


@pytest.mark.parametrize("line, groups", [
    ("2026-07-29 06:12:03,123 INFO localm.server: started on 127.0.0.1",
     ("INFO", "localm.server", "started on 127.0.0.1")),
    # A message containing further colons must still be captured whole.
    ("2026-07-29 06:12:03,123 ERROR localm.rag.store: failed: nested: colons",
     ("ERROR", "localm.rag.store", "failed: nested: colons")),
    # A logger name containing a space is unusual but accepted.
    ("2026-07-29 06:12:03,123 WARNING my logger: message",
     ("WARNING", "my logger", "message")),
])
def test_real_log_lines_still_parse(line, groups):
    match = _LOG_LINE_RE.match(line)
    assert match is not None, f"lost a real log line: {line!r}"
    assert match.groups() == groups


# ---------------------------------------------------------------------------
#  files.py - the whitespace-tolerant edit fallback
# ---------------------------------------------------------------------------

def test_edit_fallback_caps_are_generous_enough_to_be_invisible():
    """A bound that excludes ordinary work is a broken feature, not a fix. 400
    tokens is roughly a 40-line snippet and 512 KB is far past a single edit."""
    assert _WS_FALLBACK_MAX_TOKENS >= 200
    assert _WS_FALLBACK_MAX_TEXT >= 256 * 1024


def test_exact_edit_match_is_unaffected_by_the_cap():
    """The cap guards only the tolerant FALLBACK. The exact path is a linear
    str.find and must keep working at any size, or the bound has cost a
    capability rather than a convenience."""
    text = "x" * (_WS_FALLBACK_MAX_TEXT + 10_000) + "\nNEEDLE\n"
    result = _resolve_edit(text, "NEEDLE")
    assert result is not None, "the exact-match path must not be capped"
    start, end, count, tolerant = result
    assert text[start:end] == "NEEDLE"
    assert tolerant is False


def test_tolerant_edit_fallback_still_lands_below_the_cap():
    """The behaviour the cap must not break: a snippet the model reconstructed
    with different whitespace still matches, and is reported as tolerant."""
    text = "def f():\n    return    1\n"
    result = _resolve_edit(text, "return 1")
    assert result is not None, "the tolerant fallback stopped working"
    start, end, count, tolerant = result
    assert text[start:end] == "return    1"
    assert tolerant is True


def test_tolerant_edit_fallback_declines_a_pathological_input_quickly():
    """The defect: O(len(text) x len(pattern)) with BOTH sides model-supplied,
    which squares with file size.

    Asserting the DECLINE, not just the speed - a bound that happened to be fast
    for some other reason would pass a timing-only check. `old` here is over the
    token cap, so the fallback must refuse and return None rather than grind."""
    text = "a " * 100_000                      # 200 KB
    old = "a " * (_WS_FALLBACK_MAX_TOKENS + 50) + "b"   # over the token cap, no match
    result, elapsed = _timed_cpu(_resolve_edit, text, old)
    assert result is None, "an over-cap tolerant search must be declined"
    assert elapsed < BUDGET, f"declining still took {elapsed:.2f}s"
