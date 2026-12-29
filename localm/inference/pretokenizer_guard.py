# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refuse tokenizer input that would crash or stall llama.cpp's pre-tokenizer.

A GGUF's ``tokenizer.ggml.pre`` metadata selects one of llama.cpp's hardcoded
pre-tokenizer regex lists, which ``unicode_regex_split`` then runs over the
text. Some of those regexes contain a nested quantifier over a character class;
on a long run of characters drawn from that class, MSVC's ``std::regex`` throws
``std::regex_error``, ``unicode.cpp`` rethrows it as ``std::runtime_error``, and
nothing between there and Python catches it - the worker process dies with an
uncaught native fault rather than returning an error.

``check_text`` scans text in Python BEFORE any of it reaches
``llama_tokenize`` and raises :class:`PretokenizerUnsafeInputError` when the
text would reach one of those regexes with a run long enough to matter. It is a
no-op for every ``tokenizer.ggml.pre`` value not in :data:`UNSAFE_PRE_TYPES`,
which is all but a handful of them, and for every value on a runtime in
:data:`CLEAN_BUILDS`.

``load_refusal`` answers the question one level up, at model LOAD: a policy
marked ``unusable`` is one whose run bound falls inside ordinary prose, so a
model declaring that pre-tokenizer could never hold a conversation. Both load
paths (the parent's pre-load header read and the worker's own metadata read)
raise :class:`PretokenizerUnusableModelError` with its message instead of
loading such a model.

Two of the bounds prevent a CRASH and two prevent unbounded COST; they are not
the same claim and the refusal messages say which:

* ``max_run`` over ``char_class``, ``newline_run`` line breaks in one whitespace run
  and ``digit_run`` over digits sit below a length measured to THROW. A run past any
  of them kills the worker.
* ``cost_budget``, and ``jais-2``'s whitespace ``max_run``, bound how long
  ``unicode_regex_split`` RUNS. Neither pre-tokenizer has been observed to throw
  on those inputs; they go quadratic, not fatal.

INVARIANT the scan depends on: a run must be measured over a class at least as
wide as the pattern's own, and the limit must sit below the length at which that
pattern throws or becomes slow. Widening a class or lowering a limit stays safe;
narrowing a class or raising a limit can let a crashing or pathological input
through.

INVARIANT ``cost_budget`` depends on: cost grows as
``len(text) * longest run of characters with no ASCII whitespace in it``, so the
product of those two is what must stay under the budget. Bounding either alone
does not bound the cost, and bounding a run of characters OUTSIDE the pattern's
own class does not bound it at all.

Both are pinned by ``tests/test_pretokenizer_guard.py::TestCalibration``.

The scan's own patterns are a single bounded character-class quantifier, which
backtracks linearly and cannot itself blow up on hostile input.
"""

from __future__ import annotations

import bisect
import functools
import sys
from typing import Iterator, NamedTuple, Optional

import regex

from localm.inference.backends.base import (
    PretokenizerUnsafeInputError, PretokenizerUnusableModelError)

__all__ = [
    "PRE_TYPE_KEY",
    "Policy",
    "PretokenizerUnsafeInputError",
    "PretokenizerUnusableModelError",
    "UNSAFE_PRE_TYPES",
    "check_text",
    "hazard_note",
    "BLOCK",
    "CLEAN_BUILDS",
    "RUN_ADVICE",
    "RefusedRun",
    "can_split",
    "load_refusal",
    "policy_for",
    "read_pre_type",
    "refused_runs",
]

# Widest-first: each value is a `regex` character class covering at least the
# characters its pre-tokenizer pattern can carry in one unbroken run.
_CLASS_LETTER = r"[\p{L}\p{M}]"
_CLASS_LETTER_SPACE = r"[\p{L}\p{M} ]"
_CLASS_DIGIT = r"[\p{N}]"
_CLASS_NEWLINE = r"[\r\n]"
_CLASS_WHITESPACE = r"[\s]"
# The run cost_budget measures. Deliberately the complement of ASCII whitespace
# rather than \S, even though non-ASCII whitespace also ends a block in
# llama.cpp: counting fewer characters as whitespace yields a run at least as
# long as the real one, and over-measuring the run is the safe direction here.
# Matching Python's idea of \s to llama.cpp's would have to be exact, and any
# character Python called whitespace that llama.cpp did not would under-measure.
_CLASS_UNBROKEN = r"[^ \t\n\r\f\v]"

# Runs over these classes bound COST, not a crash, so their refusal says so.
_COST_ONLY_CLASSES = frozenset({_CLASS_WHITESPACE})

_RUN_KIND = {
    _CLASS_LETTER: "letters",
    _CLASS_LETTER_SPACE: "letters and spaces",
    _CLASS_DIGIT: "digits",
    _CLASS_WHITESPACE: "whitespace characters",
    _CLASS_NEWLINE: "line breaks",
}

_KIND_CLASS = {kind: char_class for char_class, kind in _RUN_KIND.items()}
_LINE_BREAKS = _RUN_KIND[_CLASS_NEWLINE]

# The kind of run a "block" refusal is about, beside the names in _RUN_KIND.
BLOCK = "block"

# What ends a run of each kind.
RUN_ADVICE = {
    "letters": "Break the run with punctuation or a line break",
    "letters and spaces": "Break the run with punctuation or a line break",
    "digits": "Break the run with a space, punctuation or a line break",
    "whitespace characters": "Remove some of the whitespace",
    "line breaks": "Remove blank lines",
    BLOCK: "Break it with a space or a line break",
}

# GGUF metadata key naming the pre-tokenizer.
PRE_TYPE_KEY = "tokenizer.ggml.pre"


class Policy(NamedTuple):
    """Limits for one pre-tokenizer.

    ``char_class``   a ``regex`` character class for the run that must be
                     bounded, or ``None`` when this pre-tokenizer has no run
                     bound.
    ``max_run``      longest permitted unbroken run of that class, in characters.
    ``max_chars``    longest permitted total text, or ``None`` for no total limit.
    ``label``        the pre-tokenizer name used in the refusal message.
    ``newline_run``  most ``\r``/``\n`` permitted in one whitespace run, or
                     ``None`` when a newline run does not throw for this
                     pre-tokenizer. Other whitespace between line breaks does
                     not end the run, since the pattern carries on over it.
    ``digit_run``    longest permitted unbroken run of digits when they are
                     bounded beside another ``char_class``, or ``None``.
    ``cost_budget``  cap on ``len(text)`` multiplied by the longest run carrying
                     no ASCII whitespace, or ``None`` when unbounded.
    ``cuts``         where a text longer than ``max_chars`` may be cut so the two
                     halves tokenize to the same tokens as the whole: ``"words"``
                     (at spaces and after line breaks; right when the pattern
                     list assigns every character to a match), ``"digits"`` (at
                     the edges of a number: the list splits only there) or
                     ``"newlines"`` (after a line break: the list gives each
                     one its own match and leaves other text in unmatched runs).
    ``unusable``     ``True`` when ``max_run`` over ``char_class`` falls inside
                     ordinary prose, so a model declaring this pre-tokenizer
                     cannot hold a conversation; ``load_refusal`` then refuses
                     to load it. Requires ``char_class`` and ``max_run``.
    """

    char_class: Optional[str]
    max_run: Optional[int]
    max_chars: Optional[int]
    label: str
    newline_run: Optional[int] = None
    cost_budget: Optional[int] = None
    unusable: bool = False
    cuts: str = "words"
    digit_run: Optional[int] = None


_LETTER_RUN_LIMIT = 64
_DIGIT_RUN_LIMIT = 96
# Bounding runs alone is not enough: for several of these pre-tokenizers the
# cost also grows with total length however short the individual runs are kept.
_TOTAL_LIMIT = 65536
# Most CR/LF allowed in one whitespace run. Every pre-tokenizer that runs a
# `\s*[\r\n]+` branch through std::regex throws on a run far longer than this;
# the limit sits well under that length rather than just below it, because the
# cost of runs SHORTER than the one that throws still accumulates over the whole
# text. The length that throws is pinned as TestCalibration.MEASURED_NEWLINE_CRASH.
_NEWLINE_RUN_LIMIT = 256
_WHITESPACE_RUN_LIMIT = 1024
_COST_BUDGET = 512 * _TOTAL_LIMIT


def _letters(label: str) -> Policy:
    return Policy(_CLASS_LETTER, _LETTER_RUN_LIMIT, _TOTAL_LIMIT, label,
                  newline_run=_NEWLINE_RUN_LIMIT)


def _newlines(label: str) -> Policy:
    return Policy(None, None, None, label, newline_run=_NEWLINE_RUN_LIMIT)


# Keyed by the literal `tokenizer.ggml.pre` string a GGUF declares, NOT by
# llama.cpp's LLAMA_VOCAB_PRE_TYPE_* enum name: several distinct strings share
# one enum value and therefore one pattern. Every string upstream maps to a
# pattern list that a name here uses is listed: scripts/check_pretokenizer_redos.py
# compares the two at each pin move.
UNSAFE_PRE_TYPES: dict[str, Policy] = {
    # LLAMA_VOCAB_PRE_TYPE_EXAONE_MOE. Its run alternates letters with single
    # spaces, so a space does not end a run here as it does for the others,
    # and the run bound falls inside an ordinary sentence: the model is
    # refused at load. See TestUnusablePolicies.
    "exaone-moe": Policy(
        _CLASS_LETTER_SPACE, _LETTER_RUN_LIMIT, _TOTAL_LIMIT, "exaone-moe",
        unusable=True),
    # LLAMA_VOCAB_PRE_TYPE_GPT4O.
    "gpt-4o": _letters("gpt-4o"),
    "llama4": _letters("llama4"),
    "kanana2": _letters("kanana2"),
    "talkie": _letters("talkie"),
    "inkling2": _letters("inkling2"),
    # LLAMA_VOCAB_PRE_TYPE_MINIMAX_M2.
    "minimax-m2": _letters("minimax-m2"),
    # LLAMA_VOCAB_PRE_TYPE_TEKKEN.
    "tekken": _letters("tekken"),
    "pixtral": _letters("pixtral"),
    # LLAMA_VOCAB_PRE_TYPE_NEMOTRON_3_5_EMBD. The same list as tekken.
    "nemotron-3.5-embed": _letters("nemotron-3.5-embed"),
    # LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3. As tekken for letters, and its digit-group
    # lookahead also throws on a digit run.
    "tekken-num3": _letters("tekken-num3")._replace(digit_run=_DIGIT_RUN_LIMIT),
    # LLAMA_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI.
    "granite-embed-multi-97m": _letters("granite-embed-multi-97m"),
    # LLAMA_VOCAB_PRE_TYPE_SUPERBPE. Digits, not letters.
    "superbpe": Policy(_CLASS_DIGIT, _DIGIT_RUN_LIMIT, _TOTAL_LIMIT, "superbpe",
                       cuts="digits"),
    # LLAMA_VOCAB_PRE_TYPE_TINY_AYA, _YOUTU and _FLINT.
    "tiny_aya": _letters("tiny_aya"),
    "cohere2moe": _letters("cohere2moe"),
    "youtu": _letters("youtu"),
    "flint": _letters("flint"),
    # LLAMA_VOCAB_PRE_TYPE_JAIS2. Its whitespace run bounds COST, not a crash;
    # its newline run bounds a crash, and is the stricter of the two.
    "jais-2": Policy(_CLASS_WHITESPACE, _WHITESPACE_RUN_LIMIT, _TOTAL_LIMIT,
                     "jais-2", newline_run=_NEWLINE_RUN_LIMIT),
    # LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM. No run bound and no newline bound: a
    # newline run neither throws nor is slow here, and bounding a run of
    # characters outside its patterns' classes was measured not to bound the
    # cost at all. The budget is the whole guard for this one.
    "deepseek-llm": Policy(None, None, _TOTAL_LIMIT, "deepseek-llm",
                           cost_budget=_COST_BUDGET, cuts="newlines"),
    # Line breaks only: no other run throws, and neither did any text of 300000
    # characters within this bound, so nothing else is bounded.
    # LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM, _HUNYUAN_DENSE, _JOYAI_LLM and _HY_V4.
    "deepseek-v3": _newlines("deepseek-v3"),
    "hunyuan-dense": _newlines("hunyuan-dense"),
    "joyai-llm": _newlines("joyai-llm"),
    "hy_v4": _newlines("hy_v4"),
    # LLAMA_VOCAB_PRE_TYPE_AFMOE, _MINICPM5, _SEED_CODER and _UFAKZEKA.
    "afmoe": _newlines("afmoe"),
    "minicpm5": _newlines("minicpm5"),
    "seed-coder": _newlines("seed-coder"),
    "ufakzeka": _newlines("ufakzeka"),
}


# Places a text can be cut so that tokenizing the two halves separately gives
# the same tokens as tokenizing the whole, by Policy.cuts. Pinned against the
# real tokenizer, with a vocabulary that merges across every kind of boundary,
# by tests/test_pretokenizer_chunking.py.
#
# "words": positions where every pattern list that gives each character a match
# ends a match whatever follows:
#   * right before an ASCII space whose previous character is not whitespace:
#     no pattern lets a match carry a space out of a non-space (a space only
#     opens a match, as the optional lead of a word or punctuation run, or
#     starts a whitespace run);
#   * right after the last line break of a whitespace run that is followed by a
#     visible character other than "/": the `\s*[\r\n]+` branch consumes the
#     run up to its last line break, and the `[\r\n/]*` tail of the
#     punctuation branch cannot reach past it unless a "/" follows.
# "digits": the edges of a run of numbers, the only place the pattern list
# splits; the text between two runs is one match, spaces included.
# "newlines": after a line break, which the first pattern makes a match of its
# own; later patterns run inside the pieces on either side.
# Characters outside Python's idea of visible are never used as the neighbour,
# which can only remove cuts.
_CUT_AT = {
    "words": "a space or line break",
    "digits": "a number",
    "newlines": "a line break",
}
_CUT_STYLES = {
    "words": regex.compile(
        r"(?<=[^\s\p{Z}\p{C}]) (?!\Z)"
        r"|(?<=[\r\n])(?=[ \t]*[^\s\p{Z}\p{C}/])"),
    "digits": regex.compile(r"(?<=[^\p{N}])(?=[0-9])|(?<=[0-9])(?=[^\p{N}])"),
    "newlines": regex.compile(r"(?<=[\r\n])(?!\Z)"),
}


# On Linux (libstdc++) none of these pre-tokenizers throws on a run of letters,
# line breaks or whitespace of any length tried up to 32768 characters, and one
# unbroken run of 65536 aborts the worker with a segmentation fault (measured
# between 40000 and 45000 for the gpt-4o pattern). The table's limits are the
# ones measured on Windows (MSVC std::regex); on Linux a run may be this long
# instead, a quarter below the length that was measured clean. Digit runs
# (superbpe goes quadratic: seconds at 4096) and the cost-bounded entries keep
# the table's limits. Pinned by tests/test_pretokenizer_guard.py::TestLinuxLimits.
_LINUX = sys.platform.startswith("linux")
_LINUX_RUN_LIMIT = 16384


def _linux_policy(policy: Policy) -> Policy:
    """*policy* with the run and line-break limits of a Linux runtime."""
    changes = {}
    if policy.char_class in (_CLASS_LETTER, _CLASS_WHITESPACE):
        changes["max_run"] = _LINUX_RUN_LIMIT
    if policy.newline_run is not None:
        changes["newline_run"] = _LINUX_RUN_LIMIT
    return policy._replace(**changes) if changes else policy


def _platform_policy(policy: Policy) -> Policy:
    return _linux_policy(policy) if _LINUX else policy


def _validate_table() -> None:
    """Reject a policy whose limits cannot be compiled into a scanner.

    A missing scanner would surface as a KeyError from ``check_text`` instead of
    :class:`PretokenizerUnsafeInputError`, and the worker reads an untyped error
    as a native fault: it would evict the loaded model and report a permanently
    refused input as a temporary failure. Failing here makes that
    unrepresentable.
    """
    for name, p in UNSAFE_PRE_TYPES.items():
        if p.char_class is not None and p.max_run is None:
            raise ValueError(f"{name}: char_class without max_run")
        if p.cost_budget is not None and not p.max_chars:
            raise ValueError(f"{name}: cost_budget without max_chars")
        # _RUN_KIND names the class in the refusal and in hazard_note, and
        # hazard_note runs at model LOAD, so an unmapped class would fail the
        # load rather than one request.
        if p.char_class is not None and p.char_class not in _RUN_KIND:
            raise ValueError(f"{name}: char_class missing from _RUN_KIND")
        if p.cuts not in _CUT_STYLES:
            raise ValueError(f"{name}: unknown cuts style {p.cuts!r}")
        # load_refusal names the class and the limit in its message.
        if p.unusable and (p.char_class is None or p.max_run is None):
            raise ValueError(f"{name}: unusable without char_class and max_run")


_validate_table()


def _run_scanner_keys():
    for table_policy in UNSAFE_PRE_TYPES.values():
        for p in (table_policy, _linux_policy(table_policy)):
            if p.char_class is not None and p.max_run is not None:
                yield (p.char_class, p.max_run)
            if p.newline_run is not None:
                yield (_CLASS_WHITESPACE, p.newline_run)
            if p.digit_run is not None:
                yield (_CLASS_DIGIT, p.digit_run)
            if p.cost_budget is not None and p.max_chars:
                yield (_CLASS_UNBROKEN, _BLOCK_FLOOR)


# No text within max_chars can breach the cost budget with a run this short, so
# one scanner for longer runs serves every text length.
_BLOCK_FLOOR = _COST_BUDGET // _TOTAL_LIMIT


def _compile_scanner(char_class: str, limit: int) -> regex.Pattern[str]:
    return regex.compile(char_class + "{" + str(limit + 1) + ",}")


# One compiled scanner per distinct (class, limit) pair, built once at import.
# Keyed by the pair itself rather than by the two values concatenated, so no two
# policies can ever share a key.
_SCANNERS: dict[tuple, regex.Pattern[str]] = {
    key: _compile_scanner(*key) for key in _run_scanner_keys()
}
_other_scanner = functools.lru_cache(maxsize=64)(_compile_scanner)


class RefusedRun(NamedTuple):
    """One run of a text past a limit: ``text[start:end]``, and its ``size`` as
    the limit counts it (line breaks for a run of line breaks, else
    characters)."""

    start: int
    end: int
    size: int


def refused_runs(kind: str, limit: int, text: str) -> Iterator[RefusedRun]:
    """Every run of *text* past *limit*, in order. *kind* is the name a refusal
    gives the run (``Refusal.run_kind``) or :data:`BLOCK`.

    The one definition of a run: :func:`check_text` refuses what this yields,
    and a caller that has to shorten a refused text cuts what this yields. A run
    of line breaks is a whitespace run that holds more than *limit* of them."""
    if kind == BLOCK:
        char_class, floor = _CLASS_UNBROKEN, min(limit, _BLOCK_FLOOR)
    elif kind == _LINE_BREAKS:
        char_class, floor = _CLASS_WHITESPACE, limit
    else:
        char_class, floor = _KIND_CLASS[kind], limit
    scanner = _SCANNERS.get((char_class, floor)) or _other_scanner(char_class, floor)
    for hit in scanner.finditer(text):
        start, end = hit.span()
        size = end - start
        if kind == _LINE_BREAKS:
            size = text.count("\n", start, end) + text.count("\r", start, end)
        if size > limit:
            yield RefusedRun(start, end, size)


#: Per ``sys.platform`` and ``hwdetect.machine_arch()``, the llama.cpp builds on which no name
#: of :data:`UNSAFE_PRE_TYPES` threw or took longer than seconds, with runs of every kind of
#: 65536 and of 1000000 characters.
CLEAN_BUILDS: dict[tuple[str, str], frozenset] = {
    ("win32", "x64"): frozenset({"b13576", "b13683", "b13800", "b1415", "b1415-cpu-b13614",
                                 "b1422", "b1422-cpu-b13800"}),
    ("win32", "arm64"): frozenset({"b13683", "b13800"}),
    ("darwin", "arm64"): frozenset({"b13683", "b13800"}),
    ("linux", "x64"): frozenset({"b13683", "b13800"}),
    ("linux", "arm64"): frozenset({"b13683", "b13800"}),
}


def _clean_runtime() -> bool:
    """Whether the runtime this process has loaded, or would load, is one of
    :data:`CLEAN_BUILDS`; False for one without a recorded build."""
    from localm import hwdetect
    from localm.inference.backends.llamacpp._loader import build_in_use
    try:
        return build_in_use() in CLEAN_BUILDS.get((sys.platform, hwdetect.machine_arch()), ())
    except Exception:  # noqa: BLE001 - a build that cannot be read is guarded
        return False


def policy_for(pre_type: Optional[str]) -> Optional[Policy]:
    """The :class:`Policy` for a ``tokenizer.ggml.pre`` value, or ``None`` when
    that pre-tokenizer is not one of the affected ones (including when
    *pre_type* is ``None``, i.e. the model declares no pre-tokenizer) and when
    the installed runtime handles every one of them (:data:`CLEAN_BUILDS`)."""
    if not pre_type:
        return None
    policy = UNSAFE_PRE_TYPES.get(pre_type)
    return None if policy is None or _clean_runtime() else _platform_policy(policy)


def hazard_note(pre_type: Optional[str]) -> Optional[str]:
    """One clause naming why this pre-tokenizer's input is bounded, for the
    load-time warning, or ``None`` when it is unaffected.

    Says the process ABORTS only for the bounds measured to throw. The
    cost-bounded pre-tokenizers have never been observed to throw, and telling
    an operator their model crashes would overstate the measurement.
    """
    policy = policy_for(pre_type)
    if policy is None:
        return None
    crashes, slows = [], []
    if policy.char_class is not None:
        where = slows if policy.char_class in _COST_ONLY_CLASSES else crashes
        where.append(f"an unbroken run of more than {policy.max_run} "
                     + _RUN_KIND[policy.char_class])
    if policy.newline_run is not None:
        crashes.append(f"more than {policy.newline_run} line breaks with nothing but "
                       "whitespace between them")
    if policy.digit_run is not None:
        crashes.append(f"an unbroken run of more than {policy.digit_run} digits")
    if policy.cost_budget is not None:
        slows.append("a long block of text carrying no spaces or line breaks")
    parts = []
    if crashes:
        parts.append("aborts the process on " + " or ".join(crashes))
    if slows:
        parts.append("becomes extremely slow on " + " or ".join(slows))
    return ", and ".join(parts)


def can_split(pre_type: Optional[str]) -> bool:
    """True when :func:`plan_chunks` may cut a text for *pre_type*. False for a
    pre-tokenizer bounded by runs alone: a cut never shortens a run."""
    policy = policy_for(pre_type)
    return policy is not None and bool(policy.max_chars) and not policy.unusable


def load_refusal(pre_type: Optional[str]) -> Optional[str]:
    """The message refusing to load a model that declares *pre_type*, or
    ``None`` when a model declaring it may be loaded (including when
    *pre_type* is ``None`` or unknown to the table).

    Refuses exactly the policies marked ``unusable``. The message names the
    pre-tokenizer, the run class and the limit, states that no setting lifts
    it, and quotes nothing else.
    """
    policy = policy_for(pre_type)
    if policy is None or not policy.unusable:
        return None
    return (
        f"This model declares the {policy.label} pre-tokenizer, which the "
        f"bundled llama.cpp runtime aborts on for a long unbroken run of "
        f"{_RUN_KIND[policy.char_class]}. The longest run localm can safely "
        f"allow it is {policy.max_run} characters, shorter than an ordinary "
        f"sentence, so the model cannot hold a conversation under this "
        f"runtime. localm refuses to load it rather than present it as "
        f"working. No setting changes this; it needs a fix in the llama.cpp "
        f"runtime."
    )


# llama_token_attr bits (llama.h) of the tokens llama.cpp splits text at before
# the pre-tokenizer runs.
TOKEN_ATTR_UNKNOWN = 1 << 0
TOKEN_ATTR_CONTROL = 1 << 3
TOKEN_ATTR_USER_DEFINED = 1 << 4


def read_separators(vocab, api) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(with_special, without_special)``: the texts of the tokens llama.cpp's
    tokenizer cuts a text at before running the pre-tokenizer on each piece,
    when the text is tokenized with ``parse_special`` true (control, user-defined
    and unknown tokens) and false (user-defined tokens that are neither control
    nor unknown).

    Both are empty when the runtime cannot report token attributes, which leaves
    :func:`check_parts` checking the whole text. Never raises."""
    from localm.debuglog import logger
    try:
        if not api.has_vocab_attr_api():
            return (), ()
        special: list[str] = []
        user_defined: list[str] = []
        mask = TOKEN_ATTR_CONTROL | TOKEN_ATTR_USER_DEFINED | TOKEN_ATTR_UNKNOWN
        for tok in range(int(api.llama_vocab_n_tokens(vocab))):
            attr = int(api.llama_vocab_get_attr(vocab, tok))
            if not attr & mask:
                continue
            text = api.llama_vocab_get_text(vocab, tok).decode("utf-8", "replace")
            if not text:
                continue
            special.append(text)
            if attr & TOKEN_ATTR_USER_DEFINED and not attr & (
                    TOKEN_ATTR_CONTROL | TOKEN_ATTR_UNKNOWN):
                user_defined.append(text)
        return tuple(dict.fromkeys(special)), tuple(dict.fromkeys(user_defined))
    except Exception as exc:
        logger.warning(
            "pretokenizer guard: could not read the special tokens (%s: %s); "
            "input will be checked as one piece", type(exc).__name__, exc)
        return (), ()


def split_at_separators(text: str, separators) -> list[str]:
    """*text* cut at every occurrence of a separator that overlaps no other
    separator occurrence, with the separators removed; the non-empty pieces of
    :func:`piece_spans`."""
    return [text[s:e] for s, e in piece_spans(text, separators) if e > s]


def piece_spans(text: str, separators) -> list[tuple[int, int]]:
    """``(start, end)`` of each piece of *text* between the separator
    occurrences it is cut at (see :func:`split_at_separators`), in order.

    llama.cpp cuts at every occurrence it finds, in its own order, so every cut
    made here is one it also makes; an occurrence that overlaps another is left
    uncut. The pieces are therefore never shorter than the ones llama.cpp hands
    its pre-tokenizer. See test_pieces_are_never_shorter_than_llama_cpp_cuts."""
    spans: list[tuple[int, int]] = []
    for sep in separators:
        # A separator that starts or ends with whitespace is never cut at: a
        # neighbouring token's lstrip/rstrip can eat that whitespace first.
        if not sep or sep != sep.strip() or sep not in text:
            continue
        pos = text.find(sep)
        while pos != -1:
            spans.append((pos, pos + len(sep)))
            pos = text.find(sep, pos + 1)
    if not spans:
        return [(0, len(text))]
    spans = sorted(set(spans))
    clean: list[tuple[int, int]] = []
    prev_end = -1
    for i, (s, e) in enumerate(spans):
        next_start = spans[i + 1][0] if i + 1 < len(spans) else len(text) + 1
        if prev_end <= s and next_start >= e:
            clean.append((s, e))
        prev_end = max(prev_end, e)
    pieces, pos = [], 0
    for s, e in clean:
        pieces.append((pos, s))
        pos = e
    pieces.append((pos, len(text)))
    return pieces


def check_parts(pre_type: Optional[str], text: str, separators=()) -> None:
    """:func:`check_text` over each piece llama.cpp's tokenizer hands the
    pre-tokenizer separately: *text* cut at *separators* (see
    :func:`split_at_separators`). The whole text is checked first, so a text
    that passes as one piece costs one scan."""
    policy = policy_for(pre_type)
    if policy is None:
        return
    try:
        check_text(pre_type, text)
        return
    except PretokenizerUnsafeInputError:
        pieces = split_at_separators(text, separators) if separators else [text]
        if len(pieces) <= 1:
            raise
    for piece in pieces:
        check_text(pre_type, piece, part=True)


_BLANK_RUN = regex.compile(r"[\s\p{Z}\p{C}]+")


def chunk_cuts(text: str, separators=(), style: str = "words") -> list[int]:
    """Offsets in *text* at which it can be cut into chunks that tokenize to
    the same tokens as the whole (see ``_CUT_STYLES``), ascending.

    No cut lies inside an occurrence of any of *separators* (the special
    tokens llama.cpp recognises in the text), and none lies in, or next to, a
    run of blank characters that reaches one: a special token can strip the
    whitespace on either side of it, and parsing the token depends on the
    characters around it. *style* is a :attr:`Policy.cuts` value."""
    cuts = [m.start() for m in _CUT_STYLES[style].finditer(text)]
    if not cuts or not separators:
        return cuts
    blocked: list[tuple[int, int]] = []
    for sep in separators:
        if not sep or sep not in text:
            continue
        pos = text.find(sep)
        while pos != -1:
            blocked.append((pos, pos + len(sep)))
            pos = text.find(sep, pos + 1)
    if not blocked:
        return cuts
    blocked.sort()
    merged: list[list[int]] = []
    for s, e in blocked:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    starts = [m[0] for m in merged]
    edges = sorted({edge for m in merged for edge in m})
    out = []
    # Cuts ascend, so one pass over the blank runs serves them all.
    runs = _BLANK_RUN.finditer(text)
    run = next(runs, None)
    for c in cuts:
        i = bisect.bisect_right(starts, c) - 1
        if i >= 0 and c <= merged[i][1]:
            continue
        while run is not None and run.end() < c:
            run = next(runs, None)
        lo, hi = run.span() if run is not None and run.start() <= c else (c, c)
        n = bisect.bisect_left(edges, lo)
        if n < len(edges) and edges[n] <= hi:
            continue
        out.append(c)
    return out


def split_text(text: str, max_chars: int, separators=(), style: str = "words") -> list[str]:
    """*text* as consecutive chunks of at most *max_chars* characters, cut only
    at :func:`chunk_cuts` offsets. A stretch with no cut inside the limit
    becomes a chunk longer than *max_chars* (cut at the next offset, or not at
    all); the caller checks every chunk. A text that fits is one chunk."""
    if len(text) <= max_chars:
        return [text]
    cuts = chunk_cuts(text, separators, style)
    chunks: list[str] = []
    start = 0
    while len(text) - start > max_chars:
        i = bisect.bisect_right(cuts, start + max_chars) - 1
        if i >= 0 and cuts[i] > start:
            end = cuts[i]
        else:
            j = bisect.bisect_right(cuts, start + max_chars)
            if j >= len(cuts):
                break
            end = cuts[j]
        chunks.append(text[start:end])
        start = end
    chunks.append(text[start:])
    return chunks


def plan_chunks(pre_type: Optional[str], text: str, separators=(), *,
                chunkable: bool = True) -> list[str]:
    """The strings to hand the tokenizer one by one, concatenating their tokens,
    for *text*: ``[text]`` when it passes :func:`check_parts`, else *text* cut
    at :func:`chunk_cuts` when every chunk then passes.

    Raises :class:`PretokenizerUnsafeInputError` when a chunk still carries a
    run past a limit, or a stretch longer than the length limit with nothing to
    cut at. *chunkable* False (a vocabulary whose tokens depend on the whole
    text, or one that adds an end token) disables the cutting, which leaves
    :func:`check_parts`."""
    policy = policy_for(pre_type)
    if policy is None:
        return [text]
    try:
        check_parts(pre_type, text, separators)
        return [text]
    except PretokenizerUnsafeInputError:
        if not chunkable or policy.max_chars is None or not can_split(pre_type):
            raise
        target = policy.max_chars // (8 if policy.cost_budget is not None else 1)
        chunks = split_text(text, target, separators, policy.cuts)
        if len(chunks) <= 1 and len(text) <= policy.max_chars:
            raise
    for chunk in chunks:
        _check_chunk(pre_type, chunk, separators)
    return chunks


def _check_chunk(pre_type: Optional[str], chunk: str, separators) -> None:
    """:func:`check_parts` for one chunk, naming a too-long stretch as one."""
    pieces = split_at_separators(chunk, separators) if separators else [chunk]
    for piece in pieces:
        check_text(pre_type, piece, stretch=True)


def check_text(pre_type: Optional[str], text: str, *, part: bool = False,
               stretch: bool = False) -> None:
    """Raise :class:`PretokenizerUnsafeInputError` if *text* must not be handed
    to the pre-tokenizer named by *pre_type*; return ``None`` otherwise. With
    *part*, *text* is one piece of a larger input and the total-length refusal
    says so.

    Returns without scanning for any *pre_type* outside :data:`UNSAFE_PRE_TYPES`,
    so the ordinary case costs one dict lookup.

    INVARIANT: the message quotes NO part of *text*, and carries no offset into
    it. Callers surface it as an HTTP detail, which ``_log_http_exception``
    writes to the debug log gated on ``debug_enabled()`` rather than
    ``debug_content_enabled()`` because a detail is server-authored operational
    text. Echoing any of the caller's text here would put chat content in the
    debug log, including under privacy mode. Pinned by
    ``TestTheRefusalQuotesNoCallerText``.
    """
    policy = policy_for(pre_type)
    if policy is None:
        return
    if policy.max_chars is not None and len(text) > policy.max_chars:
        if stretch:
            cut_at = _CUT_AT[policy.cuts]
            raise PretokenizerUnsafeInputError(
                f"This model's pre-tokenizer ({policy.label}) cannot safely handle "
                f"more than {policy.max_chars} characters in a row without {cut_at}; "
                f"this input has {len(text)} in a row. Put {cut_at} in it, or send "
                f"less text per request."
            )
        if part:
            raise PretokenizerUnsafeInputError(
                f"This model's pre-tokenizer ({policy.label}) cannot safely handle "
                f"more than {policy.max_chars} characters in one message; one "
                f"message in this input is {len(text)}. Send that text in smaller "
                f"parts."
            )
        raise PretokenizerUnsafeInputError(
            f"This model's pre-tokenizer ({policy.label}) cannot safely handle "
            f"more than {policy.max_chars} characters at once; this input is "
            f"{len(text)}. Send less text per request."
        )
    if policy.newline_run is not None:
        _refuse_run(policy, _LINE_BREAKS, policy.newline_run, text)
    if policy.digit_run is not None:
        _refuse_run(policy, _RUN_KIND[_CLASS_DIGIT], policy.digit_run, text)
    if policy.cost_budget is not None and text:
        allowed = policy.cost_budget // len(text)
        block = next(refused_runs(BLOCK, allowed, text), None)
        if block is not None:
            raise PretokenizerUnsafeInputError(
                f"This model's pre-tokenizer ({policy.label}) becomes "
                f"extremely slow on a long block of text carrying no spaces "
                f"or line breaks; at {len(text)} characters the longest such "
                f"block may be {allowed} and this input has a block of "
                f"{block.size}. {RUN_ADVICE[BLOCK]}, or send less text per request."
            )
    if policy.char_class is not None and policy.max_run is not None:
        _refuse_run(policy, _RUN_KIND[policy.char_class], policy.max_run, text)


def _refuse_run(policy: Policy, kind: str, limit: int, text: str) -> None:
    """Raise if *text* carries a run of *kind* past *limit*."""
    run = next(refused_runs(kind, limit, text), None)
    if run is None:
        return
    verb = ("becomes extremely slow on" if _KIND_CLASS[kind] in _COST_ONLY_CLASSES
            else "crashes on")
    what = (f"more than {limit} {kind} with nothing but whitespace between them"
            if kind == _LINE_BREAKS else f"an unbroken run of more than {limit} {kind}")
    raise PretokenizerUnsafeInputError(
        f"This model's pre-tokenizer ({policy.label}) {verb} {what}; this input "
        f"has a run of {run.size}. {RUN_ADVICE[kind]}, or use a model with a "
        f"different tokenizer."
    )


class Refusal(NamedTuple):
    """What a refusal message from this module says was too long.

    ``kind``   ``"chars"`` (a whole input or one message over the length
               limit), ``"run"`` (an unbroken run of one character class) or
               ``"block"`` (a block with no spaces or line breaks, cost bound).
    ``limit``  the largest size allowed, in characters.
    ``size``   the size the refused input had.
    ``run_kind`` for ``"run"``, the class as the message names it
               (``"letters"``, ``"digits"``, ``"line breaks"``, ...); else None.
    ``part``   True when one message of the input was over the limit rather
               than the input as a whole.
    """

    kind: str
    limit: int
    size: int
    run_kind: Optional[str] = None
    part: bool = False


_RE_REFUSAL_CHARS = regex.compile(
    r"pre-tokenizer \([^)]*\) cannot safely handle more than (\d+) characters "
    r"(at once; this input|in one message; one message in this input) is (\d+)")
_RE_REFUSAL_STRETCH = regex.compile(
    r"pre-tokenizer \([^)]*\) cannot safely handle more than (\d+) characters in a "
    r"row without [^;]+; this input has (\d+) in a row")
_RE_REFUSAL_RUN = regex.compile(
    r"pre-tokenizer \([^)]*\) (?:crashes on|becomes extremely slow on) "
    r"(?:an unbroken run of )?more than (\d+) ("
    + "|".join(sorted(_KIND_CLASS, key=len, reverse=True))
    + r")(?: with nothing but whitespace between them)?; this input has a run of (\d+)")
_RE_REFUSAL_BLOCK = regex.compile(
    r"pre-tokenizer \([^)]*\) becomes extremely slow on a long block of text "
    r"carrying no spaces or line breaks; at \d+ characters the longest such "
    r"block may be (\d+) and this input has a block of (\d+)")


def parse_refusal(message: str) -> Optional[Refusal]:
    """The :class:`Refusal` a :class:`PretokenizerUnsafeInputError` message
    from :func:`check_text` describes, found anywhere in *message* (a client
    sees it inside an HTTP error), or None when *message* holds none."""
    text = message or ""
    m = _RE_REFUSAL_CHARS.search(text)
    if m is not None:
        return Refusal("chars", int(m.group(1)), int(m.group(3)),
                       part=m.group(2).startswith("in one message"))
    m = _RE_REFUSAL_STRETCH.search(text)
    if m is not None:
        return Refusal("chars", int(m.group(1)), int(m.group(2)), part=True)
    m = _RE_REFUSAL_RUN.search(text)
    if m is not None:
        return Refusal("run", int(m.group(1)), int(m.group(3)), run_kind=m.group(2))
    m = _RE_REFUSAL_BLOCK.search(text)
    if m is not None:
        return Refusal("block", int(m.group(1)), int(m.group(2)))
    return None


def count_tokens_or_estimate(count_tokens, text: str, what: str) -> int:
    """``count_tokens(text)``, falling back to the chars/4 estimate when the
    tokenizer REFUSES *text*, and logging that it did.

    For counts that REPORT ON WORK ALREADY DONE - a usage block for a reply that
    was streamed, or for embeddings that were computed. Raising there fails an
    operation that already succeeded, and on a streamed response it ends the
    body with no terminal chunk and no ``[DONE]``. A model can emit a run the
    pre-tokenizer refuses just as a caller can send one.

    NOT for a count that GATES the work: a pre-generation count must refuse, so
    those callers let the error propagate and map it to a 400 instead.

    Every other exception propagates: only this refusal is answerable with an
    estimate.
    """
    try:
        return count_tokens(text)
    except PretokenizerUnsafeInputError:
        from localm.debuglog import logger
        logger.warning(
            "usage: %s carries a run this model's pre-tokenizer refuses, so the "
            "reported token count is an estimate", what)
        return max(1, len(text) // 4)


def read_pre_type(model_ptr, api) -> Optional[str]:
    """The model's declared ``tokenizer.ggml.pre``, or ``None`` when it declares
    none or the runtime has no metadata API.

    Never raises: a model whose pre-tokenizer cannot be read is treated as
    unaffected, which is what every model was before this guard existed. A read
    that FAILS leaves the guard off for that model, so it is logged at WARNING
    rather than passed over silently; a runtime with no metadata API at all is
    the ordinary older-build case and is logged at DEBUG.
    """
    from localm.debuglog import logger
    try:
        if not api.has_model_meta_api():
            logger.debug("pretokenizer guard: runtime exposes no model metadata "
                         "API, so tokenizer.ggml.pre cannot be read")
            return None
        return api.llama_model_meta_val_str(model_ptr, PRE_TYPE_KEY)
    except Exception as exc:
        logger.warning(
            "pretokenizer guard: could not read tokenizer.ggml.pre (%s: %s); "
            "this model's input will NOT be checked against the pre-tokenizers "
            "known to abort the process", type(exc).__name__, exc)
        return None
