# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agentic loop: the public run/chat entry points, the turn loop itself, and
parallel tool dispatch. Mixed into Agent (see core.py)."""

from __future__ import annotations

import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Sequence

import localm.plugins.coder.agent as _agent
from ..data_guard import near_path
from ..display import (
    ActivitySpinner, console, print_assistant_response, print_info,
    print_success, print_task_footer, print_tool_call, print_tool_error,
    print_tool_result, print_turn_divider, safe_markup,
)
from ..parser import (
    ToolCall,
    call_head_fragment, call_head_fragment_start, ends_in_call_opener, invented_result_at,
    invented_result_without_call, looks_like_tool_attempt,
    names_a_tool_as_command, split_response, strip_orphan_closers, strip_tool_calls, unfinished_call,
)
from ..tools import ToolResult
from ..tools.base import DECLINED, FAILED, NOT_RUN, because
from ..backends.http import CoderServerError, CoderServerLostError
from localm.inference.backends.base import ContextCapacityExceededError
from localm.pathsafe import with_disk_names
from localm.textguard import written_out
from localm.textnorm import first_round, has_thinking, strip_think
from ..audit import SessionMode
from ..providers import in_payers_environment
from .persistence import drop_created_and_deleted
from . import cut_writes
from .execution import _test_key, denied_test, open_step, step_of
from .. import project_checks
from .. import run_baseline as _run_baseline
from ..hooks import Objections
from ..said import STEERING
from ..said_paths import told
from ..session_tests import is_code
from ..left_behind import MAY, NAMES, LeftBehind
from localm import textfile
from ..left_open import Place, Source, in_short, open_places, question
from ..run_end import FINISHED, Facts, RunEnd, Said, broken_answer, changed_after_failing, decide, no_run_order, order_after, reason
from ..run_end import Order
from ..run_end import NONE_FAILED, NOT_FINISHED, TESTS_FAIL, named_order
from .constants import (
    _EXACT_LINES_CHARS, _EXACT_LINES_MAX_LINES,
    _ACTION_VERBS, _IMPERATIVE_LEADS, _IMPERATIVE_ONLY_VERBS, _MAX_NOCALL_ESCALATIONS, _MAX_TOOL_REPAIRS,
    _NON_FILE_SUFFIXES, _PATCH_MODE_ELIGIBLE_TOOLS, _STATEMENT_LINKS, _STATEMENT_PARTICIPLES, _STATEMENT_PREDICATES,
    _REPEAT_HISTORY_MAX, _REPEAT_RESPONSE_ABORT, _REPEAT_SIMILARITY,
    _BROWSER_TOOLS, _SKILL_STATE_TOOLS, confirm_forced,
    _AMOUNT_WORDS, _EXPLAINING_VERBS, _OUTCOME_WORDS, _SUBJECT_LINKS, _SUBJECT_WORDS,
)
from .planmode import INTERACTION_TOOLS
from .rights import NO_RIGHT
from localm.textguard import compose, compose_join, strip_provenance_tags, untrusted_span


def _str_attr(obj, name: str) -> str:
    """*obj*'s attribute *name* when it is a str, else ""."""
    value = getattr(obj, name, "")
    return value if isinstance(value, str) else ""


# The tools that send off a sub-agent.
_SPAWN_TOOLS = frozenset({"spawn_agent", "spawn_agent_background", "dispatch_parallel"})

# How to write a long file in parts, in the notes to the model.
# A failed test run that took longer than this many seconds is not repeated.
_REPEAT_MAX_S = 120

_SPLIT_ADVICE = ("To change an existing file, use edit_file on the parts that change. "
                 "For a new long file, write the first part with write_file, then add "
                 "each next part with edit_file.")
_SHORTER_ANSWER = ("Give a shorter answer. An answer in words stays here in the reply; only code, or a "
                   "text the user wants as a file, goes into a file. For such a file: " + _SPLIT_ADVICE)

# The look-behind keeps a long row of dots linear. See test_reading_a_long_request_stays_fast.
_RE_CLAUSE_SPLIT = re.compile(r"[,!?:;\n]+|(?<!\.)\.+(?=\s|$)")
_RE_WORD = re.compile(r"[a-z']+")
# One written word with all its signs, and what makes it a name.
_RE_NAME_PART = re.compile(r"[^\s\"()]+")
_RE_IN_NAME = re.compile(r"_|\\|\w\.\w")
# What stands before a tool's name or a single quoted verb that is an order ("" for the start of a clause).
_ORDER_LEADS = frozenset({"", "use", "using", "call", "with", "run", "please", "now", "then", "just"})
# A sentence that begins right behind the full stop of the one before: that one ends in a file or in a word such as "it",
# or the new one goes on with "the" or "a".
_RE_NO_BLANK = re.compile(r"(\w\.[a-z]{1,4}|\b(?:it|them|too|first))\.(?=[A-Z][a-z]+\s)|(?<=\w)\.(?=[A-Z][a-z]+\s+(?:the|an?)\b)")
_RE_POLITE_VERB = re.compile(
    r"\b(?:(?:can|could|would|will)\s+you(?:\s+mind)?"
    r"|please|pls|kindly|let'?s|go\s+ahead\s+and|go\s+and|try\s+to|be\s+sure\s+to"
    r"|don'?t\s+forget\s+to|feel\s+free\s+to"
    r"|(?:i|we)(?:'d|\s+would|\s+will)?\s+(?:like|want|need)(?:\s+you)?\s+to"
    r"|you\s+(?:need|have|should|must)\s+to|(?:i\s+)?(?:need|want)\s+to)"
    r"(?:\s+(?:also|just|please|kindly|now|then|quickly|first|simply))*"
    r"\s+(?=([a-z]+)\b)", re.IGNORECASE)
_RE_NO_TOOL_NEEDED = re.compile(r"\s*\[no tool needed\][ \t]*", re.IGNORECASE)
_RE_NO_TOOL_NEEDED_LINE = re.compile(r"^[ \t]*\[no tool needed\][ \t]*\n?", re.IGNORECASE | re.MULTILINE)
_RUN_WORDS = frozenset({"run", "rerun", "execute"})
# "[not needed]" at the start of a line or a sentence or behind "[no tool needed]", outside a code block.
_RE_NOT_NEEDED = re.compile(r"(?:^[ \t>]*|(?<=[.!?]) |(?<=\[no tool needed\])[ \t]*)[*_]*\[(?:file )?not needed\][*_]*[ \t]*",
                            re.IGNORECASE | re.MULTILINE)
_RE_REASONING = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)
_RUNNING_WORDS = frozenset({"running", "rerunning", "executing"})
_RUNNING_LEADS = frozenset({"by", "from", "start", "try"})
_RE_RERUN = re.compile(r"\bre-(?=run)")
_RE_ORDER_WORD = re.compile(r"[a-z][a-z_]*")
_RE_ORDER_SPLIT = re.compile(r"[,!?:;\n]|\.(?=\s|$)|\b(?:and|then)\b")
_RE_BETWEEN = re.compile(r"\bbetween (?:the )?[`'\"]?([a-z][a-z_]*)[`'\"]? and (?=(?:the )?[`'\"]?([a-z][a-z_]*))")
_RE_DO_IT = re.compile(r"(?<!to )(?<!you )(?<!i )\b(?:go ahead|do (?:it|so|that|this))\b")
# An order to run a named thing as the last words of a request, and the two openings
# it may stand behind although the request does not open with its verb.
_RUN_ORDER = (r"(?:please\s+)?(?:run|rerun|execute)\s+"
              r"(?:(?:it|them|this|that)|(?:the|my|our|all|these|this|that)(?:\s+[\w./-]+){1,3}"
              r"|`?[\w./-]*\w\.\w+`?|`?(?:pytest|tests)`?)"
              r"(?:\s+(?:now|too|also|afterwards|again|please|yourself|for\s+me))*\s*[.!]*")
_RE_RUN_AFTER_EXPLAIN = re.compile(
    r"(?:please\s+)?(?:explain|tell\s+me|clarify)\b(?P<asked>[^\n:?`\"'\u201c\u201d]*?)"
    r"(?:[,;]|\.\s|\b(?:and|then)\b)\s*(?:(?:and|then|also|after\s+that|afterwards)\b,?\s*)*" + _RUN_ORDER,
    re.IGNORECASE)
_RE_DO_RUN = re.compile(
    r"(?:(?:when|once|after)\s+(?:you(?:'re|\s+are|\s+have)\s+)?(?:done|finished|ready)\s*,?\s*(?:then\s+)?"
    r"|(?:please\s+)?do\s+)" + _RUN_ORDER, re.IGNORECASE)
# What makes the part before the order speak about a run, a rule or a condition, or
# makes the order the last item of a list ("the steps, build and run it").
_RE_SPOKEN_ABOUT = re.compile(
    r"[,;]|\b(?:and|then|how|whether|if|when|before|after|without|so|that|which|who|should|would|could|must|can|will|may|might"
    r"|never|not|says?|means?|meant|wants?|between|to\s+(?!me\b))\b|n't\b", re.IGNORECASE)
_MAX_RUN_REQUEST = 400
# A tag this harness puts at the start of its own re-prompts.
_RE_HARNESS_TAG = re.compile(
    r"\s*\[(?:no tool call|nothing written|code not written|tool-call format"
    r"|unfinished|not scheduled|self-verification|unverified code|plan not submitted"
    r"|not verified|code review)\]", re.IGNORECASE)


def without_not_needed(text: str) -> tuple[str, bool]:
    """*text* without its ``[not needed]`` marker, and whether it had one. A
    marker in the model's reasoning, after the first code fence or in the middle of
    a sentence is none."""
    start = found.end() if (found := _RE_REASONING.match(text)) else 0
    fence = text.find("```", start)
    marker = _RE_NOT_NEEDED.search(text, start, fence if fence >= 0 else len(text))
    if marker is None:
        return text, False
    return (text[:marker.start()] + text[marker.end():]).strip(), True


def _echoes_harness_prompt(text: str) -> bool:
    """True when *text* opens with one of the harness's own re-prompt tags: the
    model has repeated what it was told, which is not an answer."""
    return _RE_HARNESS_TAG.match(text) is not None


def describe_test_run(run: dict) -> str:
    """One short phrase for a recorded test run."""
    detail = f" ({run['detail']})" if run.get("detail") else ""
    if run["state"] == "failed":
        return "FAILED" + detail
    return run["state"] + detail


_QUESTION_OPENERS = frozenset({
    "why", "what", "whats", "what's", "how", "when", "where", "who", "which",
    "is", "are", "was", "were", "does", "do", "did", "has", "have", "had",
    "should", "shall", "isn't", "aren't", "doesn't", "didn't",
    "explain", "tell", "clarify",
})
_RE_PATH_TOKEN_SPLIT = re.compile(r"[\s`'\"()\[\]{}<>,;*|]+")
_RE_FILE_NAME = re.compile(r"[\w.-]*[\w-]\.([A-Za-z0-9]{1,8})")
_RE_SEPARATED_PATH = re.compile(r"(?:~|\.{1,2})?[/\\][\w.-]+|[\w.-]+[/\\][\w.-]+")
_RE_WORKSPACE_NOUN = re.compile(
    r"\b(?:file|files|folder|directory|dir|repo|repository|project|codebase"
    r"|workspace|script|module|package|test|tests|suite|branch|commit"
    r"|readme|config|source|sources)\b", re.IGNORECASE)


def _names_a_path(text: str) -> bool:
    """True when *text* contains a token that is a file name with an extension
    or a path with a separator. A domain name (``github.com``), a version number
    (``3.12``), an abbreviation (``e.g``, ``a.m``) and a bare ellipsis are not paths."""
    for token in _RE_PATH_TOKEN_SPLIT.split(text):
        token = token.rstrip(".,:;!?")
        if not token or "://" in token:
            continue
        m = _RE_FILE_NAME.fullmatch(token)
        if m is not None:
            ext = m.group(1)
            if (any(c.isalpha() for c in ext)
                    and ext.lower() not in _NON_FILE_SUFFIXES
                    and token.lower() not in ("e.g", "i.e", "a.m", "p.m")):
                return True
        if _RE_SEPARATED_PATH.fullmatch(token):
            return True
    return False


def _file_names(text: str) -> set[str]:
    """The names of the files with an extension that *text* names, in lower case and
    without their folder."""
    names = (re.split(r"[/\\]", token.rstrip(".,:;!?"))[-1].lower()
             for token in _RE_PATH_TOKEN_SPLIT.split(text or ""))
    return {name for name in names if _names_a_path(name)}


def _is_question(text: str) -> bool:
    """True when *text* ends with a question mark or opens with an interrogative
    word."""
    stripped = (text or "").strip()
    if stripped.endswith("?"):
        return True
    words = _RE_WORD.findall(stripped.lower()[:40])
    return bool(words) and words[0] in _QUESTION_OPENERS


def _orders_a_run_at_the_end(text: str) -> bool:
    """True for a request of at most ``_MAX_RUN_REQUEST`` characters that is, as a
    whole, "do run ...", "when done run ..." or "explain ... and run ...", with what is
    to be run as its last words. False when a quote, code, a colon or a second line
    stands before the order, or something of ``_RE_SPOKEN_ABOUT``."""
    text = text.strip()
    if len(text) > _MAX_RUN_REQUEST:
        return False
    if _RE_DO_RUN.fullmatch(text):
        return True
    found = _RE_RUN_AFTER_EXPLAIN.fullmatch(text)
    return found is not None and not _RE_SPOKEN_ABOUT.search(found["asked"])


def _is_action_verb(word: str) -> bool:
    return word in _ACTION_VERBS or word in _IMPERATIVE_ONLY_VERBS


def _is_statement_subject(rest: list[str]) -> bool:
    """True when *rest*, the words after a clause-initial action word, make that
    word the subject of a statement: an auxiliary or a failure verb ("Build is
    red", "Search fails"), or a participle that ends the clause or is followed
    by a linking word ("Build failed.", "Test failed on CI")."""
    if not rest:
        return False
    if rest[0] in _STATEMENT_PREDICATES:
        return True
    return rest[0] in _STATEMENT_PARTICIPLES and (
        len(rest) == 1 or rest[1] in _STATEMENT_LINKS)


def demands_action(text: str) -> bool:
    """True when *text* tells the agent to DO something.

    An action verb counts when it is used as an imperative: it starts a clause
    (clauses split on commas, sentence ends, colons and line breaks; a leading
    "now", "yes" or "quickly" is skipped), or it follows a request prefix such as
    "please", "can you", "I'd like you to", "try to". A clause that opens with
    an action word as the subject of a statement ("Build failed.", "Search
    fails with a 500") is not an imperative. A text that is a question
    (ends with a question mark or opens with an interrogative) demands an action
    only through such a request prefix, so "search fails with a 500, why?" does
    not, or when it ends in an order to run something ("explain it and run it",
    :func:`_orders_a_run_at_the_end`).

    Pure and module-level, so it can be tested directly on request strings."""
    lowered = (text or "").lower()
    if not lowered.strip():
        return False
    for m in _RE_POLITE_VERB.finditer(lowered):
        word = m.group(1)
        if _is_action_verb(word) or (
                word.endswith("ing") and (_is_action_verb(word[:-3])
                                          or _is_action_verb(word[:-3] + "e"))):
            return True
    if _orders_a_run_at_the_end(text):
        return True
    if _is_question(text):
        return False
    for clause in _RE_CLAUSE_SPLIT.split(lowered):
        words = _RE_WORD.findall(clause)
        for i, word in enumerate(words):
            if word in _IMPERATIVE_LEADS:
                continue
            if _is_action_verb(word) and not _is_statement_subject(words[i + 1:]):
                return True
            break
    return False


def orders_a_tool(text: str, names) -> bool:
    """True when *text* tells the agent to run something or to use one of the
    tools *names*: "run", "execute" or a tool's name stands in it, or "running" after
    "by", "try", "start" or "from".

    Every mention is looked at and one that orders is enough. A mention that is only
    spoken about does not order (see :func:`_only_speaks_of`), unless the text also
    says "do it" or "go ahead". *text* is read in parts, split at punctuation, "and"
    and "then"; of "between grep and tree" only the second name is read."""
    tools = _RUN_WORDS.union(names)
    lowered = _RE_BETWEEN.sub(
        lambda m: "between " if m[1] in tools and m[2] in tools else m[0],
        _RE_RERUN.sub("re", (text or "").lower()))
    spoken = False
    for part in _RE_ORDER_SPLIT.split(lowered):
        words = _RE_ORDER_WORD.findall(part)
        named = [i for i, w in enumerate(words) if w in tools
                 or w in _RUNNING_WORDS and i and words[i - 1] in _RUNNING_LEADS]
        if named and not (_asks_for_words(part, words)
                          and all(_only_speaks_of(part, words, i) for i in named)):
            return True
        spoken = spoken or bool(named)
    return spoken and _RE_DO_IT.search(lowered) is not None


def _asks_for_words(part: str, words: list[str]) -> bool:
    """True when *part* of a request, with its *words*, opens with an explaining verb
    and asks for no outcome ("the output of", "what you see when", "how many")."""
    asked = _RE_POLITE_VERB.search(part)
    opens = asked.group(1) if asked else next(
        (w for w in words if w not in _IMPERATIVE_LEADS), "")
    amount = "how" in words and _AMOUNT_WORDS.intersection(words[words.index("how") + 1:][:1])
    return (opens in _EXPLAINING_VERBS and not amount
            and not _OUTCOME_WORDS.intersection(words))


def _only_speaks_of(part: str, words: list[str], at: int) -> bool:
    """True when the command or tool at ``words[at]`` of *part* is only spoken about:
    "how to run", "how I run", "how grep works", "what grep does" at the end of the
    part, "an example of a run", or a quoted word to translate or define. False for
    every other mention."""
    if words[0] in ("translate", "define"):
        return any(q + words[at] + q in part for q in "\"'`")
    after, before = words[at + 1:at + 3], words[max(0, at - 3):at]
    if before[-1:] == ["what"]:
        return after in (["does"], ["is"], ["means"])
    if before[-1:] == ["how"]:
        return after[:1] in (["works"], ["handles"])
    if "how" in before and before[-1] in ("to", "i", "we", "you"):
        return True
    while at > 0 and words[at - 1] in ("a", "an", "the"):
        at -= 1
    return at > 1 and words[at - 1] in _SUBJECT_LINKS and words[at - 2] in _SUBJECT_WORDS


def _is_change_verb(word: str) -> bool:
    return word in _CHANGE_VERBS


def _change_base(word: str) -> str:
    """The change verb *word* is, or is an -ing, -ed or -ied form of; "" when
    it is neither."""
    if word in _CHANGE_VERBS:
        return word
    for suffix, repl in (("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"),
                         ("ied", "y")):
        if word.endswith(suffix) and word[:-len(suffix)] + repl in _CHANGE_VERBS:
            return word[:-len(suffix)] + repl
    return ""


def _is_inflected_change_verb(word: str) -> bool:
    """True for an -ing, -ed or -ied form of a change verb."""
    return word not in _CHANGE_VERBS and bool(_change_base(word))


def _is_negated_change(words: list[str], k: int, carry: bool) -> bool:
    """True when the change word at ``words[k]`` is negated.

    It is negated when a negation ("not", "never", "don't", "without", ...)
    comes before it in the clause with only conjunctions, adverbs, other change
    words or a "need/want/try ... to" or "should be" span in between ("do not
    edit or change", "don't even try to modify", "should not be changed"), or
    when "no" or "nothing" follows it ("make no changes", "change nothing").
    With *carry*, a run of such words that reaches the start of the clause
    continues a negation that ended the previous clause ("do not edit, modify
    or rewrite anything")."""
    if k + 1 < len(words) and words[k + 1] in _NEGATED_OBJECTS:
        return True
    for j in range(k - 1, -1, -1):
        w = words[j]
        if w in _CHANGE_NEGATIONS:
            return True
        if not (w in _NEGATION_SPAN or _change_base(w)):
            return False
    return carry


def _has_file_target(rest: str) -> bool:
    """True when *rest*, the text after a piece of prose a request asks for,
    sends it to a file: a path, or a file or workspace noun ("file", "the
    README", "a docstring"), after "to", "into" or "as", or after "in" or
    "inside" that does not follow "is", "are", "was" or "were" ("what is in
    config.py" names where the content is, not where the text goes)."""
    parts = rest.split()
    for i, part in enumerate(parts):
        if part not in _PROSE_TARGET_PREPS:
            continue
        if part in ("in", "inside") and i and parts[i - 1] in ("is", "are", "was", "were"):
            continue
        targets = parts[i + 1:i + 3]
        if targets and targets[0] in _PROSE_TARGET_DETERMINERS:
            targets = targets[1:]
        if not targets:
            continue
        target = targets[0].rstrip(".,:;!?")
        if (_names_a_path(target) or _RE_WORKSPACE_NOUN.fullmatch(target)
                or target in _PROSE_TARGET_NOUNS):
            return True
    return False


def _is_prose_output(clause: str, tokens: list[re.Match], k: int) -> bool:
    """True when the change verb at ``tokens[k]`` asks for text in the reply,
    not for a change to the project.

    That is a "write", "make", "create" or "generate" (or an -ing or -ed form)
    whose object, within the next four words, is a summary, an explanation, a
    description, an answer, a report or similar prose, with no code or
    workspace noun before it, not used as a modifier of a code noun ("a
    summary function"), not part of a file name ("summary.md"), and with no
    file target after it (see :func:`_has_file_target`)."""
    words = [t.group() for t in tokens]
    if _change_base(words[k]) not in _PROSE_VERBS:
        return False
    for j in range(k + 1, min(len(words), k + 5)):
        w = words[j]
        if w in _PROSE_NOUNS:
            start, end = tokens[j].start(), tokens[j].end()
            if (start and clause[start - 1] in "./\\_-") or (
                    end < len(clause) and clause[end] in "./\\_-"
                    and clause[end + 1:end + 2].strip()):
                return False
            if j + 1 < len(words) and (words[j + 1] in _CODE_NOUNS
                                        or _RE_WORKSPACE_NOUN.fullmatch(words[j + 1])):
                return False
            return not _has_file_target(clause[end:])
        if w in _CODE_NOUNS or _RE_WORKSPACE_NOUN.fullmatch(w):
            return False
    return False


def _words_in_names(clause: str) -> set[int]:
    """Where the words begin that are part of a name in *clause*: a file, a path, an identifier with an underscore, a
    called function or a single word in backticks. A single word in backticks or the name of a tool that writes is none
    behind one of ``_ORDER_LEADS``."""
    found: set[int] = set()
    before = ""
    for part in _RE_NAME_PART.finditer(clause):
        name = part.group()
        bare, called = name.strip("`."), clause.startswith("()", part.end())
        if ((called or _RE_IN_NAME.search(name) or name[:1] == name[-1:] == "`")
                and not (before in _ORDER_LEADS and (bare in _PATCH_MODE_ELIGIBLE_TOOLS or bare.isalpha() and not called))):
            found.update(word.start() for word in _RE_WORD.finditer(clause, part.start(), part.end()))
        before = name
    return found


def asks_for_change(text: str) -> bool:
    """True when *text* tells the agent to change the project: a change verb
    (``implement``, ``write``, ``add``, ``fix``, ...) that is not used as a noun
    or in a description, or an -ing or -ed form of one after "start", "try",
    "by" or an obligation ("needs", "should", "must").

    A change word after a determiner, a possessive, an auxiliary or a question
    word ("the code that loads the config", "where the file is created", "what
    was added") asks to read, and so does a participle with none of those
    leads. A change verb after any other word does not: "Open utils.py and in
    the retry function add a backoff" asks for a change. A noun-like change
    word ("code") counts only when it opens a clause. A word inside a name
    ("apply_diff", "build.py", see :func:`_words_in_names`) is no verb.

    A negated change word never counts ("do not edit anything", "don't change
    it", "make no changes", see :func:`_is_negated_change`), and neither does a
    request for prose in the reply ("write a short summary", see
    :func:`_is_prose_output`). Any other change verb in the text still makes it
    a change request: "read a.py, then fix b.py; do not touch c.py" is one.

    Pure and module-level, so it can be tested directly on request strings."""
    lowered = _RE_NO_BLANK.sub(r"\1. ", text or "").lower()
    if not lowered.strip():
        return False
    for m in _RE_POLITE_VERB.finditer(lowered):
        word = m.group(1)
        if _is_change_verb(word) or _is_inflected_change_verb(word):
            tail = _RE_CLAUSE_SPLIT.split(lowered[m.start(1):], maxsplit=1)[0]
            tail_tokens = list(_RE_WORD.finditer(tail))
            head = _RE_WORD.findall(_RE_CLAUSE_SPLIT.split(lowered[:m.start(1)])[-1])
            if _is_negated_change(head + [t.group() for t in tail_tokens], len(head), False):
                continue
            if not _is_prose_output(tail, tail_tokens, 0):
                return True
    carry = False
    for clause in _RE_CLAUSE_SPLIT.split(lowered):
        tokens = list(_RE_WORD.finditer(clause))
        words = [t.group() for t in tokens]
        first = next((k for k, w in enumerate(words) if w not in _IMPERATIVE_LEADS),
                     len(words))
        negated_last = False
        in_names = _words_in_names(clause)
        for k, word in enumerate(words):
            prev = words[k - 1] if k else ""
            if tokens[k].start() in in_names:
                continue
            if _is_change_verb(word):
                if _is_negated_change(words, k, carry):
                    negated_last = k == len(words) - 1
                    continue
                if prev in _CHANGE_NOUN_CONTEXT:
                    continue
                if word in _CHANGE_AT_START and k != first and not (
                        word != "code" and prev in ("and", "then") and not _ASKING.intersection(words[:k])
                        and (words[first] not in _LOOKING or words[k + 1:k + 2] and words[k + 1] in _THINGS)):
                    continue
                if k == first and _is_statement_subject(words[k + 1:]):
                    continue
                if _is_prose_output(clause, tokens, k):
                    continue
                return True
            if _is_inflected_change_verb(word) and k > 0 and (
                    prev in _CHANGE_FORM_LEADS
                    or any(w in _CHANGE_OBLIGATIONS for w in words[max(0, k - 6):k])):
                if _is_negated_change(words, k, carry) or _is_prose_output(clause, tokens, k):
                    continue
                return True
        carry = negated_last
    return False


def _asks_a_question(response: str) -> bool:
    """True when *response* is a short plain-text question: its last line ends
    with a question mark and it holds no code block."""
    body = (response or "").strip()
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    return bool(lines) and lines[-1].endswith("?") and len(body) <= 600 and "```" not in body


def implies_action(text: str) -> bool:
    """True when *text* asks for something that needs a TOOL, not an
    explanation - the precondition for escalating a turn that produced no tool
    call.

    True for an imperative (:func:`demands_action`), for a named file or path
    (``main.py``, ``src/app``), and, for a text that is not a question, for an
    action word anywhere in it or a workspace noun ("the repo", "the tests"). A
    question without a file or an imperative ("why does web search sometimes
    fail?") is not an action request. Read verbs count: "show me what is in
    config.py" needs read_file exactly as much as "write config.py" needs
    write_file.

    Pure and module-level, so it can be tested directly on request strings
    without constructing an Agent."""
    if not text:
        return False
    if demands_action(text) or _names_a_path(text):
        return True
    if _is_question(text):
        return False
    if any(w in _ACTION_VERBS for w in _RE_WORD.findall(text.lower())):
        return True
    return bool(_RE_WORKSPACE_NOUN.search(text))


# A fenced code block's body.
_RE_FENCE_BLOCK = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
# A name a code block DEFINES (Python, JS/TS, Go, Rust), not one it only uses.
_RE_CODE_DEF = re.compile(
    r"^[ \t]*(?:export[ \t]+)?(?:pub[ \t]+)?(?:async[ \t]+)?"
    r"(?:def|class|function|func|fn)[ \t]+([A-Za-z_$][\w$]*)", re.MULTILINE)
# Prose is split into tokens on these before a token is tested as a path, so the
# path pattern is only ever matched against one short token.
_RE_TOKEN_SPLIT = re.compile(r"[\s`'\"()\[\]{}<>,;*|]+")
_RE_PATH_TOKEN = re.compile(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}")
_UNFOUNDED_MAX_BYTES = 2_000_000


def _cited_path(segment: str) -> str | None:
    """The last path-looking token (``dir/name.ext``) in *segment*, or None."""
    cited = None
    for token in _RE_TOKEN_SPLIT.split(segment):
        token = re.sub(r":\d+(?::\d+)?$", "", token.rstrip(".,:;!?"))
        if token and _RE_PATH_TOKEN.fullmatch(token):
            cited = token
    return cited


def unfounded_code(text: str, cwd, read_target=None) -> list[tuple[str, list[str]]]:
    """``[(path, names), ...]`` for each workspace file *text* shows code for
    whose code defines names that file does not contain.

    A fenced code block is attributed to the path named last in the prose
    right before it. When that path is an existing file inside *cwd*, every
    name the block defines (``def``/``class``/``function``/``func``/``fn``) is
    looked up in the file on disk; a name that occurs nowhere in it means the
    block is not the file's content. A block with no path before it, a path
    that is not an existing workspace file, or a file too large to check is
    skipped. Only the file on disk is consulted, never the reply's account of
    what it read. *read_target*, when given, maps a cited path to the file to
    read, or None to skip it. Testable without an Agent."""
    from ..tools.base import _confine
    root = near_path(cwd)
    found: dict[str, list[str]] = {}
    contents: dict[Path, str | None] = {}
    prev_end = 0
    for block in _RE_FENCE_BLOCK.finditer(text or ""):
        cited = _cited_path(text[prev_end:block.start()])
        prev_end = block.end()
        names = list(dict.fromkeys(_RE_CODE_DEF.findall(block.group(1))))
        if not cited or not names:
            continue
        try:
            path = _confine(root, cited.replace("\\", "/"))
        except (PermissionError, OSError, ValueError):
            continue
        if read_target is not None and read_target(cited.replace("\\", "/")) is None:
            continue
        if path not in contents:
            try:
                ok = path.is_file() and path.stat().st_size <= _UNFOUNDED_MAX_BYTES
                contents[path] = (textfile.read_text(path)
                                  if ok else None)
            except OSError:
                contents[path] = None
        body = contents[path]
        if body is None:
            continue
        missing = [n for n in names
                   if not re.search(r"(?<![\w$])" + re.escape(n) + r"(?![\w$])", body)]
        if missing:
            try:
                rel = path.relative_to(root.resolve()).as_posix()
            except ValueError:
                rel = cited.replace("\\", "/")
            found.setdefault(rel, [])
            found[rel].extend(n for n in missing if n not in found[rel])
    return list(found.items())


# A fenced block's language tag and body.
_RE_FENCE_WITH_LANG = re.compile(r"```[ \t]*+([\w+.-]*+)[^\n`]*\n(.*?)```", re.DOTALL)
_SHELL_FENCE_LANGS = frozenset({
    "sh", "bash", "zsh", "shell", "console", "terminal", "powershell", "ps1",
    "pwsh", "cmd", "bat", "batch", "text", "txt", "plaintext", "output", "log",
})
_FILE_CODE_MIN_LINES = 4
# Verbs of a step a tool would carry out.
_STEP_VERBS = (
    "run|rerun|re-run|execute|test|check|verify|create|write|rewrite|add|update|"
    "modify|edit|change|fix|implement|read|open|inspect|search|grep|install|apply|"
    "build|refactor|remove|delete|rename|move|commit|launch|compile|configure|"
    "generate|replace|patch|insert|call")
# A last line that announces a step instead of reporting one.
_RE_ANNOUNCED_STEP = re.compile(
    r"^(?:(?:now|next|then|ok|okay|great|alright|first|finally)[,.!]?\s+)*"
    r"(?:let\s+me|let'?s|let\s+us|i'?ll|i\s+will|i'?m\s+going\s+to"
    r"|i\s+am\s+going\s+to|we'?ll|we\s+will)\s+"
    r"(?:(?:now|also|quickly|just|first|then|go\s+ahead\s+and)\s+)*"
    r"(?:" + _STEP_VERBS + r")\b",
    re.IGNORECASE)
# Verbs that, used as an imperative, ask for the project to change.
_CHANGE_VERBS = frozenset({
    "implement", "write", "create", "add", "build", "make", "fix", "change",
    "update", "modify", "edit", "refactor", "rewrite", "generate", "code",
    "develop", "extend", "replace", "insert", "apply", "port", "convert",
    "finish", "complete", "rename", "delete", "remove", "drop", "bump",
})
# Those that tell to change something only where a clause starts, or, but for "code", after "and"
# or "then" ("read a.py and remove the flag"), in a clause that asks nothing (_ASKING). In one
# that starts with a word of _LOOKING a word that points at a thing has to follow (_THINGS).
_CHANGE_AT_START = frozenset({"code", "delete", "remove", "drop", "bump"})
_ASKING = frozenset({"how", "what", "where", "which", "who", "why", "when", "whether", "if"})
_LOOKING = frozenset({"list", "explain", "show", "describe", "compare", "tell", "check", "find", "review", "look", "search", "summarize", "summarise"})
_THINGS = frozenset({"the", "a", "an", "this", "that", "these", "those", "it", "them", "all", "any", "every", "its", "my", "our", "unused"})
# Words right before a change word that make it a noun, a participle of a
# description or part of a question ("the update", "was added", "where users
# create").
_CHANGE_NOUN_CONTEXT = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "its",
    "their", "our", "his", "her", "of", "me", "us", "new", "existing", "some",
    "any", "all", "each", "every", "source", "same", "whole", "full", "last",
    "latest", "recent", "what", "which", "where", "when", "how", "whether",
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "no", "one", "another", "other", "will", "would", "can", "could", "may",
    "might", "does", "do", "did", "doesn't", "don't",
})
# Words that make a following -ing or -ed form of a change verb a request.
_CHANGE_FORM_LEADS = frozenset({
    "start", "begin", "continue", "keep", "proceed", "try", "by"})
_CHANGE_OBLIGATIONS = frozenset({"needs", "need", "should", "must"})
# Words that negate a change word after them.
_CHANGE_NEGATIONS = frozenset({
    "not", "never", "don't", "dont", "doesn't", "doesnt", "won't", "wont",
    "shouldn't", "shouldnt", "mustn't", "mustnt", "can't", "cant", "cannot",
    "nor", "without", "nothing"})
# Words that may stand between a negation and the change word it negates.
_NEGATION_SPAN = frozenset({
    "or", "and", "nor", "even", "ever", "actually", "yet", "also", "really",
    "need", "needs", "want", "you", "to", "try", "attempt", "bother", "should",
    "must", "be", "been", "being", "get"})
# Objects that negate the change word before them ("make no changes").
_NEGATED_OBJECTS = frozenset({"no", "nothing"})
# Change verbs that can ask for prose in the reply ("write a summary").
_PROSE_VERBS = frozenset({"write", "make", "create", "generate"})
# Pieces of prose an answer can be.
_PROSE_NOUNS = frozenset({
    "summary", "summaries", "explanation", "explanations", "description",
    "descriptions", "answer", "answers", "report", "overview", "recap",
    "analysis", "breakdown", "outline", "walkthrough", "review", "critique",
    "assessment", "evaluation", "synopsis", "rundown", "comparison",
    "paragraph", "paragraphs", "sentence", "sentences", "response", "reply",
    "plan"})
# Nouns that make a piece of prose part of the code ("a summary function").
_CODE_NOUNS = frozenset({
    "function", "functions", "method", "methods", "class", "classes", "script",
    "scripts", "module", "modules", "test", "tests", "file", "files", "page",
    "endpoint", "command", "field", "section", "table", "view", "component",
    "helper", "tool", "feature", "generator", "route", "screen", "widget",
    "option", "flag", "doc", "docs", "document", "docstring", "docstrings",
    "comment", "comments", "line", "lines", "column", "template", "struct",
    "type", "api", "job", "hook", "handler", "parser", "cli", "button",
    "dialog", "tab", "panel", "schema", "query", "variable", "constant", "log",
    "logger", "step", "task", "card", "row", "header", "footer", "message"})
# Words before a file target of a piece of prose ("to SUMMARY.md").
_PROSE_TARGET_PREPS = frozenset({"to", "into", "as", "in", "inside"})
_PROSE_TARGET_DETERMINERS = frozenset({
    "the", "a", "an", "new", "my", "our", "your", "this", "that", "its"})
# File nouns a piece of prose can be sent to, besides the workspace nouns.
_PROSE_TARGET_NOUNS = frozenset({
    "comment", "comments", "docstring", "docstrings", "docs", "documentation",
    "changelog", "notes", "wiki", "doc", "document"})


# Folders a test run or this tool leaves behind, not a change a command made.
_CACHE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".localcoder",
                         ".mypy_cache", ".ruff_cache", "node_modules"})
_MAX_RECORD_PATHS = 10
# A shell command that runs a project's tests.
# Tools that do something no changed file has to show (a dry run, a captured patch).
_DOES = frozenset({"git_commit", "git_push", "git_create_branch", "schedule_job",
                   "browser_click", "browser_fill", "write_file", "edit_file", "edit_files",
                   "patch_file", "edit_notebook_cell"})


def _may_write_files(call, cwd) -> bool:
    """True for a call that can change files without the write tracker seeing
    it: search_replace, generate_image, a sub-agent that can write, an MCP or
    plugin tool, or a shell command that is neither read-only nor a test run."""
    name = call.name
    if name in ("search_replace", "generate_image") or name.startswith(("mcp_", "plugin_")):
        return True
    if name in ("spawn_agent", "spawn_agent_background", "dispatch_parallel"):
        return _delegated_work_may_write(call)
    if name not in ("run_shell", "run_shell_background"):
        return False
    command = call.args.get("command") if isinstance(call.args, dict) else None
    if not isinstance(command, str):
        return True
    from ..testcalls import is_test_command
    if is_test_command(command):
        return False
    from ..shell_guard import is_read_only
    from ..tools.shell import executed_forms
    try:
        return not all(is_read_only(form, cwd) for form in executed_forms(command))
    except Exception:
        return True


def _delegated_work_may_write(call) -> bool:
    """True unless *call* hands work to a sub-agent whose named role has no
    tool that writes a file."""
    role = call.args.get("role") if isinstance(call.args, dict) else None
    if call.name == "dispatch_parallel" or not role:
        return True
    from ..roles import resolve_role
    try:
        preset = resolve_role(role)
    except ValueError:
        return False
    return preset is None or bool(
        preset.allowed_tools & {"write_file", "edit_file", "patch_file", "search_replace"})


def _has_file_code_block(text: str) -> bool:
    """True when *text* holds a fenced block of at least four non-blank lines
    whose language is not a shell, console or plain-text one."""
    for m in _RE_FENCE_WITH_LANG.finditer(text or ""):
        if m.group(1).lower() in _SHELL_FENCE_LANGS:
            continue
        if sum(1 for ln in m.group(2).splitlines() if ln.strip()) >= _FILE_CODE_MIN_LINES:
            return True
    return False


def _announced_step(text: str) -> str:
    """The last non-blank line of *text* when it announces a next step ("Let me
    run the tests.", "Now I'll update main.py:") rather than asking a question;
    ``""`` otherwise. Text inside a code block is not considered."""
    prose = _RE_FENCE_WITH_LANG.sub("", text or "")
    lines = [ln.strip().strip("*_>#- ").strip() for ln in prose.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    last = lines[-1]
    if last.endswith("?") or len(last) > 200:
        return ""
    return last if _RE_ANNOUNCED_STEP.match(last) else ""


def _mark_last_call_stopped(calls: list) -> None:
    """Mark the last native call of *calls* ``stopped``: the reply was stopped
    after it, so its last value may go on over everything after it, the calls
    in another format included."""
    native = [c for c in calls if getattr(c, "native", None) is not None]
    if native:
        native[-1].native.stopped = True


def _dedupe_calls(calls: list, *, settled: bool = False) -> tuple[list, int]:
    """``(calls, dropped)``: *calls* with one of every set of calls that have the
    same name and arguments, in order, and how many were removed. Kept is the one
    written in the call format, else one that stands outside the reply's
    reasoning, else the first. Until the native calls are *settled* (the
    model chose how to read them), a native call that may be read another way
    or that exists only under another call's earliest reading is kept as it
    is and stands for no other call."""
    import json

    def rank(call) -> tuple:
        return (getattr(call, "lenient", False) is True,
                getattr(call, "in_reasoning", False) is True)

    def held(call) -> bool:
        nc = getattr(call, "native", None)
        return (not settled and nc is not None
                and (nc.open_reading or nc.contingent_on is not None))

    best: dict = {}
    keys: list = []
    for i, call in enumerate(calls):
        try:
            key = ("held", i) if held(call) else (
                call.name, json.dumps(call.args, sort_keys=True, default=str))
        except (TypeError, ValueError):
            key = i
        keys.append(key)
        if key not in best or rank(call) < rank(calls[best[key]]):
            best[key] = i
    kept = [call for i, call in enumerate(calls) if best[keys[i]] == i]
    return kept, len(calls) - len(kept)


def _inline_example(fmt) -> str:
    """A call skeleton of *fmt* for a sentence (``ToolFormat.inline_example``)."""
    return fmt.inline_example()


def _likely_fault(fmt) -> str:
    """What most likely broke an unreadable call written in *fmt*
    (``ToolFormat.likely_fault``)."""
    return fmt.likely_fault()


def _args_phrase(fmt) -> str:
    """How the arguments of a call in *fmt* are written, for a sentence
    (``ToolFormat.args_phrase``)."""
    return fmt.args_phrase()


def _without_head_fragments(segments: list) -> list:
    """*segments* (``split_response``) with a call head that has not reached
    the tool's name cut off the end of each text part."""
    shown = []
    for seg in segments:
        at = call_head_fragment_start(seg) if isinstance(seg, str) else -1
        shown.append(seg if at < 0 else seg[:at])
    return shown


def _call_rule(fmt) -> str:
    """How a call in *fmt* is written so that it runs without the check a call
    written as plain JSON gets (``ToolFormat.call_rule``)."""
    return fmt.call_rule()


def _with_notices(response: str, *notices: str) -> tuple[str, str]:
    """``(text, ours)``: *response* as it is kept in the conversation, with the harness's own
    notices about how the run ended in front of it (the saved transcript cuts a
    long message at its end), and those notices alone."""
    ours = "\n\n".join(n.strip() for n in notices if n.strip())
    return (f"{ours}\n\n{response}" if ours else response), ours


def _other_method(tool: str) -> str:
    """Another way to get done what failing calls of *tool* were for, for a
    breaker's nudge."""
    if tool in ("edit_file", "edit_files", "patch_file", "search_replace"):
        return ("read the lines you want to change again with read_file (offset and "
                "limit) and copy their exact text into `old`, make one smaller edit, "
                "or write the whole file again with write_file")
    if tool == "write_file":
        return ("change an existing file with edit_file, one part at a time; write a "
                "new file in smaller parts: the first part with write_file, then each "
                "next part with edit_file")
    if tool in ("run_tests", "run_shell", "run_shell_background"):
        return ("change the code the failure points at before you run it again, or run "
                "a different command that shows why it fails")
    if tool in ("read_file", "list_dir", "tree"):
        return ("paths are relative to the project root: list the root with list_dir and "
                'path ".", then use a path it shows, or find the file with search_files')
    if tool in ("grep", "search_files"):
        return 'search from the project root (path ".") with a simpler pattern'
    return "use a different tool, or other arguments that the errors above point to"


def _invented_result_note(calls: int) -> str:
    """The note after the results of *calls* calls whose reply went on with a
    <tool_result> the model wrote itself, which was cut off: it names the
    results above as the real ones and asks for nothing."""
    if calls == 1:
        return ("[invented result] The <tool_result> above is the real result of your "
                "call. The one you wrote yourself after it was dropped.")
    return ("[invented result] The <tool_result> blocks above are the real results of "
            "your calls. The one you wrote yourself after them was dropped.")


def _repeat_nudge(times: int, calls: list, problems: Sequence[str] = ()) -> str:
    """The nudge of the repeated-response breaker after *times* near-identical
    replies whose calls are *calls*. *problems* are the syntax problems localm
    finds in the files those calls read (``_ExecutionMixin._file_problem``,
    each naming its file); a nudge for read_file calls names an error only
    when *problems* has one."""
    names = sorted({c.name for c in calls})
    what = f" (the same {', '.join(names)} call)" if names else ""
    if names == ["read_file"] and problems:
        hint = ("The file has not changed since you read it. " + " ".join(problems)
                + " Fix that with edit_file.")
    elif names == ["read_file"]:
        hint = ("The file has not changed since you read it: act on what it shows, "
                "for example make the change you need with edit_file.")
    else:
        hint = "Use what the earlier results already told you and take another step."
    return (f"[loop] Your last {times} replies were essentially the same{what}, and "
            "nothing changed between them, so the same reply again will not get a "
            f"different result. {hint} If you cannot go on, give your final answer "
            "and say what blocks you. One more such reply stops the task.")


def response_similarity(a: str, b: str) -> float:
    """difflib ratio of two responses, whitespace-normalised. 1.0 is identical."""
    import difflib
    return difflib.SequenceMatcher(None, " ".join(a.split()),
                                   " ".join(b.split())).ratio()


class _LoopMixin:

    _only_tests: bool = False      # see run_tests_now
    _every_test: bool = False      # see run_all_tests_now
    _all_stopped: bool = False     # the person stopped the last run_all_tests_now
    # True when the reply just read may end inside a call's value: the token
    # limit cut it, or the runaway guard stopped it.
    _reply_cut: bool = False
    # True when the reply just read was ended because it only repeated itself.
    _repeating: bool = False
    # True when the reply just read had thinking in it.
    _reply_thought: bool = False
    # Tokens of the last reply (``_record_prompt_usage``).
    _usage_completion: int = 0
    # True while the next reply is to be made without thinking.
    _quiet_once: bool = False

    if TYPE_CHECKING:
        _own_texts: list[str]
        _patch_overlay: Any
        # Set by Agent (core.py) through _PlanModeMixin.
        @property
        def plan_mode(self) -> bool: ...

        def _add_user_with_plan_note(self, content, *said: str) -> None: ...

        # Set by Agent (core.py) through _SessionMixin.
        def follow_loaded_model(self) -> bool: ...

        # Set by Agent (core.py) through _ContextMixin.
        def _begin_provider_batch(self, calls: list) -> list: ...
        def _answer_provider_batch(self, asked: list, combined: str, blocks: list) -> None: ...
        def _after_provider_call(self) -> None: ...
        def _end_plan_autorun(self) -> None: ...

        # Set by Agent (core.py) through _ExecutionMixin.
        def _file_problem(self, path: Path) -> str: ...
        def _unasked_read_target(self, path: str) -> Optional[Path]: ...
        def _newest_run(self) -> tuple: ...
        def _scope_filter(self) -> Any: ...
        def _note_only_checks(self, command: str, before: tuple) -> None: ...
        def _note_test_run(self, call: ToolCall, result: ToolResult, took: float = 0.0, began: Optional[dict] = None) -> None: ...

        # Set by Agent (core.py).
        parent: Any
        gen_kwargs: dict
        on_event: Any
        name: str
        turn_budget: Optional[int]
        turn_limit_asker: Any
        turn_limit_reader: str
        _task_turn_cap: Optional[int]
        _turn_limit_answer: Any
        _messages: list
        job_owner: Any
        _abort_write_loop: tuple | None
        _breakers_nudged: set
        _reads_seen: dict
        _recent_finals: list[tuple]
        _write_window: Any
        _changed_files: dict
        _changed_by_checks: list[tuple[str, bool, tuple[str, ...]]]
        _checks_counted_from: int
        language_context: Any
        _step_ended: Any

        def _accumulate_usage(self) -> None: ...

        def changed_files(self) -> list[dict]: ...
        def created_and_deleted_files(self) -> list[str]: ...
        def _created_files(self) -> list[str]: ...
        def _in_this_folder(self) -> list: ...
        def _bytes_of_own_files(self) -> dict[str, bytes]: ...
        def _keep_apart(self, check: str, build: bool, files: list[str], held: dict[str, bytes]) -> None: ...
        schedules: Any

        def _call_llm(self, messages: list[dict], interactive: bool) -> str: ...
        def _is_context_overflow(self, error: Exception) -> bool: ...
        def _prompt_tokens_estimate(self) -> int: ...
        def _prompt_tokens_now(self) -> int: ...
        def _known_ctx_window(self) -> int | None: ...
        def _reply_fits_window(self) -> bool: ...
        def _compact_to(self, target_tokens: int, window: int, *,
                        summarise: bool = True) -> bool: ...

        _loose_answers: dict
        _checks_declined: dict[str, str]
        _loose_unasked: dict
        _loose_refused: set
        _refused_quotations: list
        _answered_with_example: set
        _typed_now: str
        def _keep_answers(self) -> None: ...
        _read_outside: bool
        _force_not: frozenset

        def _ask_if_request_open(self, refused: str = "") -> bool | None: ...

        def _note_foreign_text(self, text) -> None: ...
        _consecutive_errors: dict[str, int]

        def _loose_calls_to_check(self, calls: list) -> list: ...

        def _ask_if_calls_meant(self, calls: list, response: str = "",
                                parsed=()) -> dict: ...

        def _build_messages(self) -> list[dict]: ...

        @property
        def tool_format(self) -> Any: ...

        def _refresh_tool_format(self) -> bool: ...

        def _parse_options(self) -> dict: ...

        def _call_schemas(self) -> dict: ...

        def _llama3_session(self) -> bool: ...

        def _settle_native_calls(self, calls: list, reply: str) -> tuple[list, list[str]]: ...

        _reply_limit: int | None
        _kept_stalled: str
        mode: SessionMode
        _cut_raised_limit: bool
        _reply_limit_before: int | None
        _reply_limit_hit: int
        _reply_ceiling: str
        _reply_usage: dict
        backend: Any
        _writing_commands: int
        _files_read: set
        _shell_baseline_captured: bool
        confirm_handler: Any
        always_confirm: Any

        _git_baseline: frozenset | None

        def _git_status_map(self) -> dict[str, str] | None: ...
        def _look_at_files(self, ran: bool = False) -> bool: ...
        _unrecorded: list[str]
        _by_commands: dict[str, object]
        _files_seen: dict[str, object] | None

        @property
        def stop_pending(self) -> bool: ...

        def start_deferred_mcp(self) -> list: ...

        def finish_checkpoint(self) -> None: ...

        def save_checkpoint(self) -> bool: ...

        def _checkpoint_writable(self) -> bool: ...

        # Set by Agent (core.py) through _ExecutionMixin.
        def _hooks_may_ask(self, calls) -> bool: ...

        def _may_ask_at_terminal(self, calls, interactive: bool) -> bool: ...

        def asking_user(self) -> bool: ...

        def _verify_refusal(self, label: str, interactive: bool,
                            check: str = "verify") -> str | None: ...

        def _drain_queued(self) -> list: ...

        def _execute_tool(self, call: ToolCall, interactive: bool) -> ToolResult: ...
        def _told_line(self, text: str, call: ToolCall, ok: bool = False) -> str: ...

        def _root_agent(self) -> Any: ...
        def _look_at_list(self, begin: bool = False) -> None: ...
        _gone_asks: frozenset
        kept_asks: frozenset

        checks_asker: Any

        # Set by Agent (core.py) through _ContextMixin.
        def _note_typed_request(self, text) -> None: ...

        def report_deferred_mcp(self, interactive: bool) -> None: ...

        def apply_project_trust(self, interactive: bool = False) -> bool: ...

        def _start_run(self) -> None: ...

        def can_force_tool_calls(self) -> bool: ...

        @property
        def disabled_tools(self) -> frozenset: ...

        @property
        def hidden_tools(self) -> frozenset: ...

        def barred(self, request: str, changed: list, written: list, denied: bool = False) -> tuple[str, ...]: ...

        def make_nothing_up(self) -> str: ...

        def _refused_rights(self) -> list: ...

        def _orders_what_it_may_not(self, request: str) -> bool: ...

        @property
        def run_nothing(self) -> bool: ...

        def says_no(self) -> str: ...

        max_turns: int
        _task_start_turns: int
        patch_mode: bool
        dry_run: bool
        _user_declines: int
        _reject_run: int
        _stop_reason: str
        _lenient_denials: int
        _denied_lock: Any
        cwd: Path
        _unverified_writes: set
        verify_cmd: Any
        _verify_unproven: str
        _checked_untested: set
        verify_off: bool
        verify_max_retries: int
        restricted: bool
        _session_tests: Any
        _audit: Any

        def _cancel_check(self) -> bool: ...

        def _add_user(self, content, *said: str) -> None: ...

        def _add_assistant(self, content, ours="") -> None: ...

        def _add_reply(self, content: str, calls=()) -> None: ...

        def _shortened(self, text: str) -> str: ...

        def _add_gate_feedback(self, response: str, text: str) -> None: ...

        def _without_lone_reasoning(self, text: str) -> str: ...

        def _emit(self, event_type: str, **data) -> None: ...

        def _record_typed_request(self, text: str) -> None: ...

    goal_running: Any = None              # the goal command that runs after this answer

    def run_task(self, task: str, attachments: str = "", *,
                 record_request: bool = True, interactive: bool = False,
                 typed: Optional[Sequence[str]] = None) -> str:
        """
        Run a single task to completion (non-interactive unless *interactive*).

        *attachments* is appended to what the model receives only, as in
        :meth:`chat`. *interactive* runs the loop as a terminal session does:
        tool calls and results are printed, and a call that needs confirmation
        is asked at the terminal. *typed* are the texts the person typed of *task*,
        all of it when None; nothing of a sub-agent's task is typed.

        Returns the agent's final text response.
        Used by spawn_agent and the CLI `run` command.
        """
        self._start_run()
        if self._episodic and not self._episode_task:
            self._episode_task = task
        self._request_text = task          # what the pre-done requirement checks read
        if not self._review_task:
            self._review_task = task   # remembered for the pre-done diff review
        if not self._session_title:
            self._session_title = task   # resume-listing display title
        # The raw request, before _with_episodes can prepend a lessons preamble.
        self._last_user_request = task
        parent = getattr(self, "parent", None)
        self._no_run_order = no_run_order(task) if parent is None else parent._no_run_order
        if getattr(self, "parent", None) is None:
            self._untrusted_in_context = False
        if record_request and getattr(self, "parent", None) is None:
            self._note_typed_request(task)
            self._record_typed_request(task)
        message = self._with_episodes(task)
        if attachments:
            message = compose(message, attachments)
        if getattr(self, "parent", None) is None:
            self._typed_now = task
        note = "" if interactive else self._unconfirmable_note()
        said = () if getattr(self, "parent", None) is not None else (task,) if typed is None else typed
        self._add_user_with_plan_note(compose(message, note) if note else message, *said)
        self.__dict__.pop("_kept_writes", None)
        return self._with_kept_report(self._loop(interactive=interactive))

    def _always_denied(self) -> list[str]:
        """The tools this run can only deny: they need a confirmation even under
        auto_approve and nobody can give one."""
        if (self.confirm_handler is not None or getattr(self, "_interactive", False)
                or not self.always_confirm):
            return []
        disabled = self.disabled_tools
        return sorted(
            name for name, td in _agent.TOOL_REGISTRY.items()
            if name not in disabled and confirm_forced(self.always_confirm, name, td))

    def _unconfirmable_note(self) -> str:
        """Tells the model which tools this run can only deny, or ""."""
        names = self._always_denied()
        if not names:
            return ""
        return ("\n\n[this run] Nobody can confirm a call in this run, so these "
                f"tools are always denied: {', '.join(names)}. Do not call them. Do "
                "the rest of the task, and say in your final answer what is missing "
                "because of it.")

    def continue_task(self, message: str, *, interactive: bool = False) -> str:
        """
        Continue the current session with another non-interactive instruction,
        preserving history.

        Unlike :meth:`run_task` it does not re-inject episodic recall (already
        injected on the first task). Used by the CLI goal loop to feed a
        verification failure back to the agent for another fix attempt.
        *interactive* is as for :meth:`run_task`.
        """
        self._start_run()
        self._last_user_request = message
        self._add_user_with_plan_note(message)
        self._same_task = True             # see _start_run_record
        return self._with_kept_report(self._loop(interactive=interactive))

    def may_keep_fixing(self) -> bool:
        """Whether the last run left tests that fail or did not finish and
        :meth:`keep_fixing` can go on with it."""
        end = self._run_end
        return bool(end is not None and self.parent is None and (end.facts.red or end.facts.cut)
                    and (end.end == TESTS_FAIL or end.end == NOT_FINISHED and self._broke_off == "the turn limit was reached")
                    and not (self.plan_mode or self.run_nothing or self.restricted or self.dry_run or self.patch_mode))

    def keep_fixing(self, *, interactive: bool = False) -> str:
        """Go on with the task of the last run until its tests pass: its record, its
        changed files and what the person refused stay, the turn limit and the fix
        rounds are new. *interactive* is as for :meth:`run_task`. A run that raises
        leaves the end of the last one as it was."""
        self._start_run()
        self._no_run_order, last = named_order(self._no_run_order), (self._run_end, self._broke_off)
        try:
            return self._with_kept_report(self._loop(interactive=interactive, again=True))
        except Exception:
            self._run_end, self._broke_off = last
            raise

    def may_run_tests(self) -> bool:
        """Whether the last run finished, changed code and ran no test because its request said
        so, so that :meth:`run_tests_now` can make up for it."""
        end, tests = self._run_end, self._session_tests
        return bool(end is not None and self.parent is None and end.end == FINISHED
                    and getattr(end.facts.not_tested, "group", "") == "order"
                    and tests.start is not None and tests.needs_run()
                    and self._predone_checks_apply() and not self.run_nothing)

    def run_tests_now(self, *, interactive: bool = False) -> str:
        """Run the tests the last run left out because its request said so, without a turn of
        the model. The person asked for it, so that order holds no more. A run that raises
        leaves the order and the end of the last one as they were."""
        if not self.cwd.is_dir():
            raise FileNotFoundError(f"The project folder is no longer there: {self.cwd}")
        self._start_run()
        order, last = self._no_run_order, (self._run_end, self._broke_off)
        self._no_run_order, self._only_tests, self._checks_refused = Order(), True, False
        self._checks_declined = {}
        try:
            return self._with_kept_report(self._loop(interactive=interactive, again=True))
        except Exception:
            self._no_run_order, (self._run_end, self._broke_off) = order, last
            raise
        finally:
            self._only_tests = False

    def may_run_all_tests(self) -> bool:
        """Whether the last run finished with the tests of the changed files alone, or with none by the person's choice or
        because no test was found for the change, so that :meth:`run_all_tests_now` can run all of them."""
        end = self._run_end
        if end is None or self.parent is not None or not self._predone_checks_apply() or self.run_nothing:
            return False
        if end.end != FINISHED:
            return self._all_stopped
        left = getattr(end.facts.not_tested, "group", "") in ("off", "uncovered", "changed", "late")
        return bool(end.facts.of_change or left and self._session_tests._own_tests())

    def run_all_tests_now(self, *, interactive: bool = False) -> str:
        """Run all tests of the project once, without a turn of the model, whatever the choice for the end of a task is."""
        self._every_test = True
        try:
            return self.run_tests_now(interactive=interactive)
        finally:
            self._every_test, self._all_stopped = False, self._user_stopped

    def _run_tests_left_out(self, interactive: bool, st, ran=None) -> None:
        """Run all tests of each language and part of the project that no run took in yet, one after another, without those of
        *ran*, the ``TestRun`` that just ended. For one that runs no test the reason is said."""
        from ..tools.shell import _run_tests
        from .execution import no_test_ran, read_test_run
        tests = self._session_tests
        left = [file for file in tests.not_run()[0] if not (ran and not ran.part and ran.reaches((self.cwd / file).resolve()))]
        todo, cannot = tests.runs_for(left)
        for name, why in cannot:
            self._say_no_test_ran(name, why, interactive)
        if not todo:
            return
        names = ", ".join(runner for runner, _ in todo)
        if (refusal := self._verify_refusal(f"tests: {names}", interactive, "tests")) is not None:
            self._report_not_checked(st, refusal, f"the tests with {names} were not run: they run code the project controls and {refusal}")
            todo = []
        for runner, path in todo:
            if self.run_nothing or self.stop_pending:
                break
            name = runner + (f" ({path}/)" if path != "." else "")
            said = f"running the tests with {name}"
            self._emit("info", text=said, code="tests_with", name=name)
            if interactive:
                print_info(f"({said})")
            began, start = tests.look(), time.monotonic()
            result = _run_tests(self.cwd, runner, path, "", self._cancel_check, may_start=lambda: not self.run_nothing)
            if not (self.stop_pending or self.run_nothing or read_test_run("run_tests", "", result, self.cwd)):
                self._say_no_test_ran(name, no_test_ran(result), interactive)
            self._note_test_run(ToolCall("run_tests", {"runner": runner, "path": path}, "", 0, 0), result, time.monotonic() - start, began)
        if self.stop_pending:
            self._stop_requested = False
            self._break_off("stopped by the user")
            self._user_stopped = True

    def _say_no_test_ran(self, name: str, why: str, interactive: bool) -> None:
        said = f"the tests did not run ({name}): {why}"
        self._emit("info", text=said, code="tests_not_run", name=name, why=why)
        if interactive:
            _agent.print_warning(f"({said})")

    def _go_on_from_last_run(self, st, again: bool) -> None:
        """Keep *st*, what the running task has done so far; with *again* it starts with
        what the last run did."""
        for name in ("writes_at_start", "files_text_at_start", "possible_write", "tool_calls_made") if again else ():
            setattr(st, name, getattr(self._run_state, name))
        self._run_state = st

    def _start_fixing(self, interactive: bool, st, again: bool = True) -> Optional[str]:
        """The first step of :meth:`keep_fixing`, none without *again*: the failing tests
        run again and the model is told what fails. For :meth:`run_tests_now` the only one. Returns the answer of a run that ends
        here (stopped, or nothing fails any more), else None."""
        if not again:
            return None
        if self._only_tests:
            st.verify_checked_at = -1
            told = self._run_verify_gate("", interactive, st)
            if told is None and self._every_test and not self._user_stopped:
                self._run_tests_left_out(interactive, st)
            if told is None and not self._user_stopped:
                told = self._run_session_tests_gate("", interactive, st)
            return told[1] if told and told[0] else self._finish_answer("", interactive, st)[1]
        from ..failure_report import failing_ids
        from ..session_tests import SessionRun, cut_short, keep_fixing_request, tests_feedback, unfinished_feedback
        tests, told = self._session_tests, None
        tests.fixing, last, self._typed_now = True, tests.last_run, self._last_user_request or ""
        self._add_user(keep_fixing_request(self._last_user_request or ""))
        if not cut_short(last):
            tests.cut = None
        before = tests.reds()
        for red in before:
            red.why, red.ended = "", None
        self._feedback_joined = True
        try:
            if before:
                st.verify_checked_at = -1
                told = self._run_verify_gate("", interactive, st)
                if not self._user_stopped:
                    asked, st.asked_at = getattr(st, "asked_at", None), None
                    told = self._run_session_tests_gate("", interactive, st) or told
                    st.asked_at = st.asked_at or asked
            checked = [] if told is None else [id(red) for red in tests.reds() if red.ended is not None]
            cut_again = bool(told and tests.last_run is not last and cut_short(tests.last_run))
            for red in tests.reds():
                if red.ended is None and red.tool and not (red.why or cut_again or self._user_stopped):
                    self._repeat_test_run(red, interactive)
            if self._user_stopped:
                return told[1] if told and told[0] else self._finish_answer("", interactive, st)[1]
            if told is None and not tests.cut and not tests.reds():
                self._emit("info", text="nothing fails any more")
                self._own_texts.append("Nothing fails any more.")
                return self._finish_answer(self._own_texts[-1], interactive, st)[1]
            left = [red for red in tests.reds() if id(red) not in checked]
            if left:
                runs = [([red.command()], red.detail.removeprefix("exit "), red.text) for red in left]
                self._add_gate_feedback("", tests_feedback(SessionRun(
                    "failed", [red.command() for red in left], failed_runs=runs)) + tests.old_failures_note())
            if tests.cut and not cut_again:
                self._add_gate_feedback("", unfinished_feedback(SessionRun(
                    "unfinished", [tests.cut.command()], output=tests.cut.text)))
            tests.cut_told = bool(tests.cut)
            if told is None:
                self._fix_rounds(st, "session_tests_rounds").ask_again(
                    frozenset().union(*(failing_ids(red.text) for red in left)))
                st.asked_at, st.fix_attempts = self._work_done(), 1
        finally:
            self._feedback_joined = False
        return None

    def chat(self, user_input: str, attachments: str = "", *,
             record_request: bool = True) -> str:
        """
        Send one user message in an ongoing interactive session.

        *attachments* (the REPL's @file blocks) is appended to the message the
        model receives but is not part of the request text the session title,
        action classification, episode recall and reviewer read.
        See test_attachment_text_does_not_turn_a_question_into_an_action.

        History is preserved between calls.
        Returns the agent's final text response for this turn.
        """
        self._start_run()
        if not self._session_title:
            # The raw input, before _with_episodes can prepend a lessons preamble.
            self._session_title = user_input
        # Recall relevant past lessons on the first turn of a session (the turn
        # that sets the session's task); later turns keep the same context.
        self._last_user_request = user_input   # raw, see run_task
        self._no_run_order = no_run_order(user_input)
        typed = user_input
        self._untrusted_in_context = False
        if record_request:
            self._note_typed_request(user_input)
            self._record_typed_request(user_input)
        if self._episodic and not self._episode_task:
            self._episode_task = user_input
            user_input = self._with_episodes(user_input)
        self._request_text = user_input
        if not self._review_task:
            self._review_task = user_input
        self._typed_now = typed
        self._add_user_with_plan_note(compose(user_input, attachments) if attachments else user_input,
                                      *([typed] if record_request else []))
        return self._with_kept_report(self._loop(interactive=True))

    def _with_episodes(self, task: str) -> str:
        """Prepend relevant past lessons (episodic memory) to *task*, if any.
        Best-effort: a retrieval failure just returns the task unchanged.

        Also RECORDS which lessons were injected (id + text), on the agent, on the
        event stream, and in the audit trail, so a lesson that steered a run badly
        is identifiable afterwards and can be forgotten by id."""
        if not self._episodic or self._episode_store is None:
            return task
        try:
            from ..episodes import render_for_prompt
            episodes = self._episode_store.search(task)
            block = render_for_prompt(episodes)
        except Exception as e:
            # A failed recall is recorded rather than silently ignored; the task
            # still runs.
            self._record_episodes_used([], reason="recall failed: %s" % e)
            return task
        if not block:
            self._record_episodes_used([], reason="no relevant past lesson")
            return task
        self._record_episodes_used(episodes)
        return compose(block, "\n\n## Task\n", task)

    def _record_episodes_used(self, episodes: list, reason: str = "") -> None:
        """Stash + surface the recalled lessons for this run.

        Mirrors the chat plugin's ``_stash_memory_used``: metadata plus the lesson
        text that was ALREADY injected into the prompt, so this adds no disclosure
        beyond what the prompt itself carries (and the audit log already records
        the prompt). Best-effort and side-effect free - a surfacing failure must
        never break the run."""
        try:
            used = [{"id": e.id, "outcome": e.outcome,
                     "lesson": (e.lesson or e.summary or "")[:200]}
                    for e in episodes]
            self._episodes_used = used
            self._episodes_degrade_reason = reason
            from localm.debuglog import logger
            logger.debug("episodic recall: injected %d lesson(s)%s", len(used),
                         (" (%s)" % reason) if reason else "")
            if used:
                self._audit.episodes_recalled(used)
                self._emit("episodes_recalled", episodes=used)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("episodic recall surfacing skipped: %s", e)

    def _take_steering_notes(self, interactive: bool) -> None:
        """Give the model the messages the person queued while the run works."""
        for queued, typed in self._drain_queued():
            self._note_typed_request(queued)
            self._record_typed_request(queued)
            self._typed_now = queued
            if self.schedules:
                self.schedules.said_more = True
            self._no_run_order = order_after(queued, self._no_run_order)
            self._add_user(
                f"{STEERING} - read this before continuing, it "
                f"overrides earlier instructions where they conflict]\n{queued}", typed
            )
            self._emit("info", text="steering note delivered to the agent")
            if interactive:
                print_info("(steering note delivered)")

    def _private(self) -> bool:
        """Whether this session runs in privacy mode."""
        return self.mode == SessionMode.PRIVACY

    def _start_run_record(self, again: bool = False) -> None:
        """Start the record of a new run: how it ends, its test runs and what the
        files were like before it. With *again* only how it ends: the run goes on
        with the task of the last one."""
        self._broke_off = ""               # see _break_off
        self._run_end = None               # see _settle_end
        self._last_test_run = None         # no test run seen yet
        self._tests_not_begun = ""
        if again:
            return
        if self.parent is None:
            self._look_at_list(begin=True)
        self._checks_refused = self._hooks_left_out = False
        self._checks_declined = {}
        self._files_at_task_start = {f["path"]: f["writes"]
                                     for f in self._written_files(keep_gone=True)}
        self._refused_tests = {}
        self._cut_in_run = set()           # see _never_written
        same = self.__dict__.pop("_same_task", False)
        if not same:
            self._checks_counted_from = len(self._changed_by_checks)
            self._lint_seen = _run_baseline.snapshot(self.cwd, dict(self._changed_files)), {}  # the texts before the task, and what its linters saw in lines it did not change
        if not same or "_questions" not in self.__dict__:
            self._refused_edits = {}       # see left_open.refused_edits
            self._names_left = LeftBehind()
            self._questions = []           # the places of each question, see _note_not_needed
            self._not_needed = set()
        self._review_partial = ""          # what the newest review did not read
        self._hook_objections = Objections(self.cwd)
        self._session_tests.reset(same)

    @in_payers_environment
    def _loop(self, interactive: bool, again: bool = False) -> str:
        """
        Agentic loop: call LLM → parse tool calls → execute → repeat.
        Returns the final response text. *again*: see :meth:`keep_fixing`.
        """
        # Record whether this session owns a terminal it can prompt on. A spawned
        # child always runs _loop(interactive=False).
        self._interactive = interactive
        # Project MCP servers held back as untrusted start here once trusted
        # (the GUI or another session may have trusted them since); while they
        # stay untrusted the session says so once.
        if self.parent is None:
            self.apply_project_trust(interactive)
            self.start_deferred_mcp()
            self.report_deferred_mcp(interactive)
        # Live attribute lookup, so a patched agent.confirm / print_warning /
        # TOOL_REGISTRY is honoured (agent.parse_tool_calls: _read_reply_calls).
        print_warning = _agent.print_warning
        TOOL_REGISTRY = _agent.TOOL_REGISTRY
        final_response = ""
        self.__dict__["_run_finished"] = False   # per-run: set by finish_checkpoint
        self._stop_reason = ""
        self._own_texts = []               # per-run: see _add_assistant
        self._reject_run = 0
        self._all_stopped = False
        self._user_stopped = False         # per-run: an earlier run's stop does not
                                           # mute this run's failure lesson
        self._last_run_ok = True           # per-run: an earlier run's failure does not
                                           # label this run failed. _had_any_failure is
                                           # the session-wide flag, set in the finally.
        self._start_run_record(again)
        self._verify_unproven = ""
        self._last_verify_state = None     # per-run: this run is unverified until
                                           # its own gate says otherwise
        self._plan_refusals = {}           # per-run: plan-mode refusals per tool
        self._abort_plan_refused = None
        self._write_window = None          # per-run: see _note_write_call
        self._abort_write_loop = None
        self._breakers_nudged = set()      # per-run: see _breaker_trip
        self._reads_seen = {}              # per-run: see _unchanged_read
        self._asked_again = set()          # per-run: calls made again after their answer was gone
        self._refused_quotations = []
        self._denied_unconfirmed = []      # per-run: see Agent.denied_unconfirmed
        self._reply_limit = None           # per-run: see _raise_reply_limit
        self._reply_limit_before = None
        self._reply_ceiling = ""
        self._reply_usage = {}
        self._quiet_once = False           # thinking is off for the next reply alone
        self._disarm_forced_call()
        self._files_read = set()           # per-run
        start_turns = self._turns          # turns used by *this* task only
        self._task_start_turns = start_turns
        self._task_turn_cap = self.max_turns or None
        self._turn_limit_answer = None
        asker = self._turn_limit_asker_for(interactive)
        self.checks_unanswered = False
        budget_escalated = False           # uncertainty escalation fires at most once per task
        if getattr(self, "schedules", None) is not None:
            self.schedules.new_task(getattr(self, "_last_user_request", ""), self._created_files())
        # Per-task one-shot flags for the no-tool-calls handler: self-verification
        # and pre-done review fire once each, repair re-prompts are capped. Held on
        # a namespace so the helper can persist them across turns. The verify_*
        # fields drive the exit-code oracle gate (_run_verify_gate);
        # verify_checked_at is the write count the check last passed at, so the
        # gate fires only once this task has written something since.
        st = SimpleNamespace(verify_nudged=False, review_done=False, repair_count=0,
                             verify_retries=0, verify_settled=False,
                             verify_checked_at=self._write_total(),
                             partial_notice_count=0, partial_notice_cap_announced=False,
                             nocall_escalation=0, nocall_declined=False, tool_calls_made=0,
                             nocall_response="", job_asked=False, code_nudged=False, code_forced=False, code_reminded=0,
                             announce_nudged=False, verify_answer="",
                             possible_write=False, announced_step="", acted=False, spoke=False,
                             faults={},   # what is wrong with each reply without a call, by its text
                             jobs_at_start=len(self._jobs_set_up()),
                             writes_at_start=self._write_total(),
                             files_at_start=self._files_at_task_start,
                             files_text_at_start=_run_baseline.snapshot(
                                 self.cwd, dict(self._changed_files)),
                             start_turns=start_turns,
                             budget_reminded=0, invented_count=0,
                             question_answered=False, example_replies=0,
                             example_open=None, quoted_replies=0,
                             quotations_in_a_row=0, refused_calls="",
                             cut_off_count=0, cut_answer_count=0, repeating=0,
                             unfounded_checked=False,
                             plan_submitted=False, plan_nudges=0,
                             declines_at_start=self._user_declines)
        self._go_on_from_last_run(st, again)

        try:
            ended = self._start_fixing(interactive, st, again)
            while self._goes_on(ended, asker):
                if self.stop_pending:
                    self._stop_requested = False
                    final_response = self._stopped_text()
                    self._break_off("stopped by the user")
                    self._user_stopped = True
                    break

                # Mid-task steering: deliver queued user messages before the
                # next LLM call so the agent reads them this turn.
                self._take_steering_notes(interactive)

                # Absorb background sub-agents that finished since the last turn,
                # on this thread only, at the same point as steering notes so the
                # model reads the result before its next call.
                for note in self._drain_background_agents():
                    self._add_user(compose("[background sub-agent result]\n", note))
                    self._emit("info", text="background sub-agent result absorbed")
                    if interactive:
                        print_info("(background sub-agent finished)")

                # At the session's first turn: the background jobs other runs
                # left running in this folder.
                if self.parent is None and not getattr(self, "_folder_jobs_noted", False):
                    self._folder_jobs_noted = True
                    from ..jobs_run import folder_jobs_note
                    note = folder_jobs_note(self)
                    if note:
                        self._add_user(compose("[background job]\n", note))
                        self._emit("info", text="background jobs already running "
                                                "in this folder noted")

                # The ports this run's background shell jobs opened, and whether
                # the user kept them, at the same point.
                if self.parent is None and self._has_shell_jobs():
                    from ..jobs_run import port_notes
                    for note in port_notes(self):
                        self._add_user(compose("[background job]\n", note))
                        self._emit("info", text="background job note delivered")

                self.follow_loaded_model()
                if self.stop_pending:
                    continue
                self._turns += 1
                prev_turn_tokens = self._last_turn_tokens
                self._last_turn_tokens = 0   # reset counter for this turn

                ctx_ratio = self._fill_ratio()
                if interactive:
                    print_turn_divider(self._turns, self._total_tokens,
                                       prev_turn_tokens, ctx_ratio=ctx_ratio)
                self._emit("turn", turn=self._turns,
                           total_tokens=self._total_tokens,
                           ctx_ratio=round(min(ctx_ratio, 1.0), 3))

                self._audit.set_turn(self._turns)

                # ---- uncertainty escalation ------------------------------
                # Past the turn budget the model is told to surface blockers.
                # The user is asked only at the turn limit (_more_turns); a run
                # with nobody to ask there also tells the model how many turns
                # are left.
                task_turns = self._turns - start_turns
                if (self.turn_budget is not None and not budget_escalated
                        and task_turns > self.turn_budget):
                    budget_escalated = True
                    self._escalate_budget(task_turns, interactive)
                elif budget_escalated and asker is None:
                    self._remind_of_budget(task_turns, st)

                # ---- context-budget check --------------------------------
                self._maybe_compact(interactive=interactive)

                # ---- call LLM -------------------------------------------
                self._refresh_tool_format()
                messages = self._build_messages()
                self._runaway_reason = ""
                self._call_flood_reason = ""
                self._invented_stop = False
                self._reply_finish = ""
                self._repeating = False
                self._reply_usage = {}
                try:
                    response = self._call_llm(messages, interactive=interactive)
                    self._quiet_once = False
                    self._after_provider_call()
                    if self._repeating:
                        response = first_round(response)
                        # The kept text is sized by itself, not by the reply as the backend counted it.
                        self._usage_completion = 0
                    self._shown_messages = [*messages,
                                            {"role": "assistant", "content": response}]
                except (CoderServerError, ContextCapacityExceededError) as e:
                    if (not isinstance(e, CoderServerLostError)
                            and self._reply_limit_refused(e)):
                        self._add_user(self._reply_limit_step_back(e, interactive))
                        continue
                    if (isinstance(e, CoderServerLostError)
                            or not self._is_context_overflow(e)):
                        raise
                    final_response = self._context_overflow_end(e, interactive)
                    self._break_off("the context window is full")
                    break
                self._reply_usage = self._backend_usage()
                # One-shot: the forcing grammar applies only to the turn the
                # ladder armed it for. Cleared here, next to the single call that
                # consumes it, so no later path inherits a constrained sampler.
                self._disarm_forced_call()

                if self.stop_pending:
                    # Stopped mid-generation: keep the partial text, run nothing
                    self._stop_requested = False
                    self._add_assistant(response)
                    final_response = response or self._stopped_text()
                    self._break_off("stopped by the user")
                    self._user_stopped = True
                    break

                # ---- parse tool calls ------------------------------------
                # Pass the known tool names so the name-gated formats (bare JSON
                # and json / bare fences) are recognised.
                tool_names = set(TOOL_REGISTRY) - self.hidden_tools
                response, parsed_calls, invented = self._read_reply_calls(
                    response, tool_names)
                calls, duplicate_calls = _dedupe_calls(parsed_calls)

                stuck = self._repeating_reply(response, calls, tool_names, interactive, st)
                if stuck is not None:
                    final_response = stuck
                    if stuck:
                        break
                    continue

                self._count_repeat(response, calls)
                stops, repeat_nudge = self._repeat_breaker(response, calls)
                if stops:
                    final_response = repeat_nudge
                    break

                if not calls:
                    should_break, fr = self._handle_no_tool_calls(
                        response, interactive, st, nudge=repeat_nudge)
                    if should_break:
                        final_response = fr
                        break
                    continue

                # ---- there are tool calls --------------------------------
                repeated = self._notes_after_repeating(interactive)
                # A loosely written call is run, or offered for approval, only
                # once the model was asked whether it meant this call.
                self._add_reply(response, parsed_calls)
                self._loose_unasked.clear()
                self._loose_refused.clear()
                self._answered_with_example.clear()
                loose = self._loose_calls_to_check(calls)
                self._loose_answers = self._ask_if_calls_meant(
                    loose, response, parsed_calls) if loose else {}
                shown = (bool(loose) and all(
                    self._loose_answers.get(id(c)) is False for c in loose)
                    and all(c.lenient for c in calls))
                if shown:
                    st.example_replies += 1
                turns_left = self._task_turns_left()
                if (shown and st.example_replies == 1 and turns_left
                        and len(loose) == len(calls)):
                    self._loose_answers = {}
                    self._show_examples(response, parsed_calls, interactive)
                    self._send_example_back(interactive, repeat_nudge, *repeated)
                    continue
                if shown and (st.example_replies > 1 or not turns_left):
                    # Shown again after the model was told that nothing ran, or
                    # on the last turn: the reply is the answer, judged and
                    # recorded like any other final reply.
                    self._loose_answers = {}
                    self._show_examples(response, parsed_calls, interactive)
                    st.refused_calls = ""
                    st.example_open = self._ask_if_request_open()
                    self._messages.pop()
                    should_break, fr = self._handle_no_tool_calls(
                        response, interactive, st, examples=True, nudge=repeat_nudge)
                    if should_break:
                        final_response = fr
                        break
                    continue

                # Show the non-tool-call text parts when not already streamed
                segments = split_response(response, parsed_calls)
                self._show_prose_segments(segments, interactive)

                # A native call that can be read two ways waits for the model's
                # choice; several native edit_file calls become one change.
                calls, native_notes = self._settle_native_calls(calls, response)
                calls, settled_duplicates = _dedupe_calls(calls, settled=True)
                duplicate_calls += settled_duplicates

                # Execute tools - run non-destructive batches in parallel
                writes_before = self._write_total()
                asked = self._begin_provider_batch(calls)
                try:
                    result_blocks = self._run_calls(calls, interactive)
                finally:
                    self._loose_answers = {}
                result_blocks.extend(native_notes)
                if getattr(self, "_call_flood_reason", ""):
                    result_blocks.append(
                        "[stopped] Your reply was stopped after "
                        f"{self._call_flood_reason}: only the calls up to there were "
                        "read, and a call repeated with the same arguments ran once. "
                        "Read the results above before you write the next call.")
                result_blocks.extend(repeated)
                # A call refused for its format or as an example is no evidence
                # that the model used a tool, and changed nothing.
                used = [c for c in calls if id(c) not in self._loose_refused]
                st.tool_calls_made += len(used)
                self._note_work(st, used, segments)
                st.plan_submitted = st.plan_submitted or any(
                    c.name == "exit_plan_mode" for c in calls)
                request = getattr(self, "_last_user_request", "") or ""
                result_blocks.extend(self._unknown_tool_notes(calls, request, st))
                from .execution import _FOREIGN, _call_key
                quoted = bool(calls) and all(id(c) in self._loose_refused
                             and self._loose_unasked.get(id(c)) in _FOREIGN for c in calls)
                st.quotations_in_a_row = st.quotations_in_a_row + 1 if quoted else 0
                if (st.quotations_in_a_row > 1 and self._used_tools_this_task(st)
                        and not self._change_still_owed(request, st)
                        and self._messages[-1].get("role") == "assistant"):
                    # A reply that goes on quoting, refused calls and nothing
                    # else, is the answer and is judged like any final reply.
                    st.refused_calls = "; ".join(
                        f"{c.name} {_call_key(c)[:200]}" for c in calls)
                    st.example_open = self._ask_if_request_open(st.refused_calls)
                    self._audit.notice("quoting_answer", "the reply again only quotes "
                                       "calls that were refused; it is taken as the answer")
                    self._show_examples(response, parsed_calls, interactive,
                                        "a quotation: nothing was run")
                    self._messages.pop()
                    should_break, fr = self._handle_no_tool_calls(
                        response, interactive, st, examples=True, nudge=repeat_nudge)
                    if should_break:
                        final_response = fr
                        break
                    continue
                if getattr(self, "_format_reminder_due", False):
                    self._format_reminder_due = False
                    result_blocks.append(
                        "[tool-call format] " + _call_rule(self.tool_format))
                if invented:
                    result_blocks.append(_invented_result_note(len(calls)))

                # parse_tool_calls silently drops a tool-call-shaped block whose
                # body could not be recovered, and the only downstream check
                # (_handle_no_tool_calls) fires solely when NO call parsed.
                # `segments` has the successfully-parsed call spans excised, so
                # anything tool-call-shaped left in it is what failed to parse:
                # tell the model that part was NOT run.
                #
                # Capped at _MAX_TOOL_REPAIRS: the notice's own example text is
                # itself tool-call-shaped, so a model echoing it back would
                # re-trigger the notice every turn.
                prose = "".join(seg for seg in segments if isinstance(seg, str))
                leftover = strip_orphan_closers(prose)
                cut_off = self._unfinished_call(prose, tool_names)
                request = getattr(self, "_last_user_request", "") or ""
                as_command = (demands_action(request)
                              and names_a_tool_as_command(leftover, tool_names))
                stalled_end = ""
                if cut_off and st.partial_notice_count < _MAX_TOOL_REPAIRS:
                    self._kept_stalled = ""
                    result_blocks.append(self._cut_off_note(cut_off, interactive, leftover))
                    # A cut that grew the limit within a known window does not count toward the cap.
                    if self._kept_stalled:
                        self._kept_stalled = ""
                        self._break_off("a file was cut off and is not written")
                        stalled_end = result_blocks[-1].replace(
                            "[tool-call format] Your ", "The model's ", 1)
                        st.partial_notice_count = _MAX_TOOL_REPAIRS
                    elif not self._cut_raised_limit:
                        st.partial_notice_count += 1
                elif as_command or looks_like_tool_attempt(leftover, tool_names):
                    if st.partial_notice_count < _MAX_TOOL_REPAIRS:
                        st.partial_notice_count += 1
                        if interactive:
                            _agent.print_warning(
                                "  Part of the reply looked like a tool call but "
                                "could not be read, so it was not run. The model "
                                "was told.")
                        fmt = self.tool_format
                        result_blocks.append(
                            "[tool-call format] Part of this response looked "
                            "like another tool call, but it could not be "
                            f"parsed ({_likely_fault(fmt)}) - "
                            "it was NOT run, unlike the call(s) above. If you "
                            "still need it, re-emit just that one call in "
                            f"the exact {fmt.placeholder()} format."
                        )
                    elif not st.partial_notice_cap_announced:
                        # The cap bounds repetition, not visibility: one final
                        # notice naming the change, then a debug trace for every
                        # further occurrence.
                        st.partial_notice_cap_announced = True
                        result_blocks.append(
                            "[tool-call format] Another part of this response "
                            "looked like an unparseable tool call, same as "
                            "the earlier notice(s) this task - further "
                            "occurrences will not be reported individually "
                            "from here on, but each one is still a call that "
                            "did NOT run."
                        )
                        from localm.debuglog import logger
                        logger.debug(
                            "partial tool-call parse failures capped at %d "
                            "notices this task; further drops logged only",
                            _MAX_TOOL_REPAIRS)
                    else:
                        from localm.debuglog import logger
                        logger.debug(
                            "tool-call parse likely dropped a call (leftover "
                            "text still looks like an attempt); notice cap "
                            "already reached, not reported to the model "
                            "this turn")

                tests_fail = (self._consecutive_errors.get("run_tests", 0) > 0
                              and self._write_total() == writes_before
                              and demands_action(request) and asks_for_change(request))
                if (st.code_reminded < 3 and _has_file_code_block(leftover)
                        and (tests_fail or self._change_still_owed(request, st))):
                    st.code_reminded += 1
                    note = (
                        "[nothing written] The code block in your reply changed no "
                        "file: only a tool call does. If it belongs in the project, "
                        "write it now with write_file or edit_file.")
                    if st.code_reminded > 1 and self._arm_forced_call(
                            c.name for c in calls):
                        note += (
                            " Your next reply is constrained: it must be a tool call, "
                            "and not " + ", ".join(sorted(self._force_not)) + " again.")
                    result_blocks.append(note)

                if (any(id(c) in self._loose_refused and self._loose_unasked.get(id(c))
                        for c in calls) and self._change_still_owed(request, st)):
                    # A quotation that was refused is not the change.
                    st.quoted_replies += 1
                    note = (
                        "[nothing written] The user's request asks for a change, and "
                        "nothing has been written yet. Do not show that call again: "
                        "make the change with write_file or edit_file now.")
                    if st.quoted_replies > 1 and self._arm_forced_call(
                            c.name for c in calls):
                        note += (
                            " Your next reply is constrained: it must be a tool call, "
                            "and not " + ", ".join(sorted(self._force_not)) + " again.")
                    result_blocks.append(note)

                if duplicate_calls:
                    result_blocks.append(
                        f"[duplicate calls] {duplicate_calls} call(s) in this "
                        "response repeated an earlier call in it with the same "
                        "arguments; each distinct call was run once.")

                # A breaker that trips for the first time nudges: its note goes
                # in with the results and the run goes on.
                breaker_msg = self._check_post_batch_breakers() or stalled_end or None
                result_blocks.extend(self._take_breaker_nudges(repeat_nudge))

                # Feed all results back as a user message, compressing large
                # outputs when the context is filling up
                result_blocks = self._compress_results(result_blocks)
                combined = compose_join("\n\n", result_blocks)
                self._answer_provider_batch(asked, combined, result_blocks)
                self._add_user(combined)
                if (response or "").strip():
                    self._recent_finals[-1] = (*self._recent_finals[-1][:2], combined)

                if breaker_msg is not None:
                    final_response = (self._checks_at_refusals(breaker_msg, interactive, st)
                                      if self._broke_off == "the user rejected the last actions" else breaker_msg)
                    break

            else:
                final_response = self._end_at_turn_limit(interactive, st, ended)

        except KeyboardInterrupt:
            self._keep_answers()
            if interactive and self._messages:
                if self._private():
                    if os.path.isfile(self._checkpoint_path):
                        print_info(
                            "(interrupted - privacy mode, this turn was not saved; "
                            "/resume returns to the last saved point.)"
                        )
                    else:
                        print_info(
                            "(interrupted - privacy mode, no checkpoint saved; "
                            "/resume is unavailable.)"
                        )
                elif self.save_checkpoint():
                    print_info(
                        "(interrupted - progress saved. "
                        "Type /resume to continue or start a new task.)"
                    )
                else:
                    print_warning(
                        "(interrupted - progress could not be saved; "
                        "/resume will not return to this point.)"
                    )
            raise

        except Exception:
            self._keep_answers()
            self._save_checkpoint_after_error()
            raise

        else:
            said = self._settle_end("", st)
            final_response += said
            if said and interactive and self.on_event is None:
                _agent.print_warning(said.strip())
            if not self._last_run_ok:
                final_response = self._close_unanswered_end(final_response, interactive)
            if not self._last_run_ok and not self._user_stopped:
                self._record_unanswered_end(final_response, getattr(st, "summary", ""))
            self.finish_checkpoint()

        finally:
            self._root_agent()._look_at_list()
            # Auto-run from an approved plan lasts for this run only.
            self._end_plan_autorun()
            self._disarm_forced_call()
            # Fold this run's outcome into the session-level flag before the next
            # run re-arms the per-run one, so every failure path (max_turns,
            # either circuit breaker) is captured in one place. A user stop is
            # excluded: _last_run_ok and _user_stopped are per-run and re-armed
            # above, while _had_any_failure is session-level and cleared only by
            # reset().
            if not self._last_run_ok and not self._user_stopped:
                self._had_any_failure = True

        return strip_provenance_tags(self._without_lone_reasoning(final_response))

    def _arm_forced_call(self, but_not=()) -> bool:
        """Hold the next turn of this task to a tool call, to none of *but_not*.
        Returns False, and changes nothing, when no turn is left or the backend
        cannot enforce it."""
        if not self._task_turns_left() or not self.can_force_tool_calls():
            return False
        self._force_tool_grammar = True
        self._force_not = frozenset(but_not)
        return True

    def _disarm_forced_call(self) -> None:
        self._force_tool_grammar = False
        self._force_not = frozenset()

    def _show_examples(self, response: str, calls: list, interactive: bool,
                       note: str = "an example, as the model said: nothing was run",
                       ) -> None:
        """Show a reply whose calls are all examples whole: the live display
        hides a call."""
        if self.on_event is not None:
            self._emit("assistant_text", text=strip_provenance_tags(response))
        elif interactive:
            if getattr(self, "_streamed_to_terminal", False):
                parts = [response[c.start:c.end].strip() for c in calls]
            else:
                parts = [response.strip()]
            for part in parts:
                console.print(safe_markup(strip_provenance_tags(part)))
            print_info(f"({note})")

    def _send_example_back(self, interactive: bool, *nudges: str) -> None:
        """Tell the model, once per task, that the calls it called examples did
        not run, and leave it to make them or to answer; *nudges* for the same
        reply, a breaker's for one, go with it."""
        self._add_user(
            "[nothing ran] You said the tool call in your reply was an example, so "
            "nothing ran and nothing changed. If any part of the user's request "
            "asks for something to be done, do it now with a call, exactly as\n"
            + self.tool_format.placeholder(filled=True)
            + "\nIf the request only asks to be shown or told something, "
            "give your answer again." + "".join(f"\n\n{nudge}" for nudge in nudges if nudge))
        note = "the model called its tool call an example, so nothing ran - asking once more"
        if interactive:
            print_info(f"({note})")
        self._emit("info", text=note)

    def _escalate_budget(self, task_turns: int, interactive: bool) -> None:
        """Past the turn budget: warn on the terminal of an interactive run,
        emit the info event and tell the model to surface blockers. Each names
        the budget and the turn limit (``_budget_text``)."""
        budget_text = self._budget_text()
        if interactive:
            _agent.print_warning(
                f"This task has used {task_turns} turns ({budget_text}).")
        self._emit(
            "info",
            text=f"Turn budget exceeded ({task_turns} turns; {budget_text}) - "
                 "asking the agent to surface blockers instead of guessing.",
        )
        self._add_user(
            f"[turn budget] You have used {task_turns} turns on this "
            f"task ({budget_text}). If you are stuck or "
            "uncertain, STOP guessing: summarise what you tried, state "
            "exactly what is blocking you, and ask for guidance instead "
            "of continuing to experiment. If you are genuinely close to "
            "done, finish with the minimal remaining steps."
        )

    def _budget_text(self) -> str:
        """The soft turn budget, with the turn limit when the task has one:
        ``"soft budget: 5 of the 8-turn limit"``, or ``"soft budget: 5"``."""
        cap = self._task_turn_cap
        if cap is None:
            return f"soft budget: {self.turn_budget}"
        return f"soft budget: {self.turn_budget} of the {cap}-turn limit"

    def _remind_of_budget(self, task_turns: int, st) -> None:
        """Past the turn budget, tell the model how many turns are left: once
        when half of the turns after the budget are used, and once when three
        are left."""
        cap = self._task_turn_cap
        if cap is None or self.turn_budget is None:
            return
        left = cap - task_turns
        over = max(1, (cap - self.turn_budget) // 2)
        due = (2 if left <= 3 else 1 if left <= over else 0)
        if due <= st.budget_reminded or left < 0:
            return
        st.budget_reminded = due
        self._emit("info", text=f"{left} turn(s) left of {cap}")
        self._add_user(
            f"[turn budget] {left} more turn(s) after this one, then this run "
            "ends. Stop collecting. Write what you have so far with your tools "
            "now, then give your final answer: what is done, what is not done, "
            "and what you did not check.")

    def _save_checkpoint_after_error(self) -> None:
        """Keep the conversation as an interrupted checkpoint when a run ends on
        an exception, so ``--resume`` continues it. Writes under the same gate as
        ``finish_checkpoint`` (not in privacy mode, not a restricted session, not
        a sub-agent, only with messages); a failed save is logged and never
        replaces the error being raised."""
        try:
            if self._checkpoint_writable() and self._messages:
                self.save_checkpoint()
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("checkpoint after a failed run not saved: %r", e)

    def _closing_summary(self, interactive: bool, st) -> str:
        """The model's own account of a run that used up its turns, or "".

        One more reply after the last turn, asked for in plain text; any tool
        call in it is dropped and nothing in it runs. Not asked for when the
        run made no tool call or was stopped."""
        if not st.tool_calls_made or self.stop_pending:
            return ""
        self._disarm_forced_call()
        self._add_user(
            f"[run ending] All {self._task_turn_cap} turns of this run are used. No "
            "tool call will run any more. In plain text and in a few sentences: "
            "what you did, what is not done, and what you did not check.")
        try:
            reply = self._call_llm(self._build_messages(), interactive=interactive)
            if self._repeating:
                reply = first_round(reply)
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("closing summary of a run that used its turns failed: %r", e)
            reply = ""
        reply = self._without_lone_reasoning(reply) if isinstance(reply, str) else ""
        tool_names = set(_agent.TOOL_REGISTRY) - self.hidden_tools
        _calls, text, _malformed = strip_tool_calls(reply, tool_names=tool_names,
                                                    schemas=self._call_schemas())
        text = self._shortened(text.strip()) if self._repeating else text.strip()
        if not text or looks_like_tool_attempt(text, tool_names):
            if str(self._messages[-1].get("content", "")).startswith("[run ending]"):
                self._messages.pop()
            return ""
        return strip_provenance_tags(text)

    def _close_unanswered_end(self, final_response: str, interactive: bool) -> str:
        """Give a run that ended without an answer the session record and the
        sensitive-files notice an answer carries, each only when the text does
        not hold it already. The console shows the notice at once and notes it
        as shown, so the close step does not print it again. Never raises; a
        failure leaves *final_response* as it was."""
        try:
            text = final_response
            if "[session record:" not in text:
                text += self._grounding_footer()
            message = self._sensitive_changes_message()
            if message and message not in text:
                self._emit("info", text=message)
                text += "\n\n" + message
                if interactive and self.on_event is None:
                    _agent.print_warning(message.strip())
                    self._note_sensitive_printed(message)
            return text
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("record of an unanswered end not added: %r", e)
            return final_response

    def _context_overflow_end(self, error: Exception, interactive: bool) -> str:
        """The text that ends a run whose prompt no longer fits the window and
        could not be made to fit: the window, the tokens the prompt needs and
        what can be done. The numbers come from the server's message, else from
        what this session knows."""
        text = str(error)
        needed = window = None
        m = re.search(r"\((\d[\d,]*) tokens?\)", text)
        if m:
            needed = int(m.group(1).replace(",", ""))
        m = re.search(r"(?<![\d,(])(\d[\d,]*)[- ]tokens?\b", text)
        if m:
            window = int(m.group(1).replace(",", ""))
        if needed is None:
            needed = self._prompt_tokens_estimate() or None
        if window is None:
            window = self._known_ctx_window()
        facts = (f"the model's context window is {window:,} tokens" if window
                 else "the model's context window is too small")
        if needed:
            facts += f" and the conversation needs about {needed:,}"
        msg = (f"[not finished: {facts}, and compacting the conversation did not "
               "make it fit. Raise the context window (the n_ctx_max setting), "
               "use a model with a larger window, free memory so the window "
               "can grow, or continue with a shorter task. The conversation is "
               "intact.]")
        _agent.print_warning(msg)
        self._emit("info", text=msg)
        return msg

    def _record_unanswered_end(self, final_response: str, summary: str = "") -> None:
        """Put the end of a failed run into the conversation when the model's
        last reply is not there as its end: a circuit breaker or the turn limit
        after tool results, or a closing summary. The saved transcript and a
        resumed session then end with how the run ended. The model wrote
        *summary* of it, which it starts with."""
        if self._messages and self._messages[-1].get("role") == "user":
            self._add_assistant(final_response, final_response.removeprefix(summary))

    def _read_reply_calls(self, response: str, tool_names: set) -> tuple[str, list, bool]:
        """``(response, calls, invented)`` of the reply just made.

        The calls are read with the reply's parse options and ``cut`` when the
        token limit cut the reply or the runaway guard stopped it
        (``_reply_cut``, which may end inside a call's value). What follows a
        result the model invented is dropped, calls included: judged on the
        whole reply, so a call in it is as trusted or as lenient as it was
        written, and *invented* says it happened. When the harness stopped the
        reply after its calls (the call flood guard, the stream stop at an
        invented result, or a reply that only repeated itself), the last native call is ``stopped``: what the model
        would have written next is unknown, so its last value may go on."""
        self._reply_cut = (getattr(self, "_reply_finish", "") == "length"
                           or bool(getattr(self, "_runaway_reason", "")))
        options = self._parse_options()
        parsed_calls = _agent.parse_tool_calls(response, tool_names=tool_names,
                                               cut=self._reply_cut, **options)
        cut_at = invented_result_at(
            response, tool_names, strict=options["strict"],
            bare_trigger=options["bare_trigger"], schemas=options["schemas"],
            llama3=options["llama3"]) if isinstance(response, str) else -1
        invented = cut_at >= 0
        if invented:
            response = response[:cut_at]
            parsed_calls = [c for c in parsed_calls if c.end <= cut_at]
            self._audit.notice("invented_result", "the reply went on with a "
                               "tool result it wrote itself; cut off there")
        if getattr(self, "_call_flood_reason", "") or self._repeating or (
                invented and getattr(self, "_invented_stop", False)):
            _mark_last_call_stopped(parsed_calls)
        return response, parsed_calls, invented

    def _show_prose_segments(self, segments: list, interactive: bool) -> None:
        """Show the text parts of a reply that held calls, a call head that has
        not reached the tool's name left off.

        The event-sink (GUI) surface streamed the RAW response live, before
        parse_tool_calls could know which spans were real calls, and its live
        hider (context.py) only recognises the <tool_call>/<|tool_call>
        wrappers. `segments` is the source of truth for what was consumed as a
        call, so the real leftover text is re-sent and the GUI replaces what it
        streamed, for every call shape. A no-op when nothing leaked. A line that
        starts with "[no tool needed]" is shown without it."""
        shown = _without_head_fragments(segments)
        if interactive and not getattr(self, "_streamed_to_terminal", False):
            for seg in shown:
                text = _RE_NO_TOOL_NEEDED_LINE.sub("", seg).strip() if isinstance(seg, str) else ""
                if text:
                    console.print(safe_markup(strip_provenance_tags(text)))
        self._emit("assistant_text", text=strip_provenance_tags(_RE_NO_TOOL_NEEDED_LINE.sub(
            "", "".join(seg for seg in shown if isinstance(seg, str)))))

    def _unfinished_call(self, text: str, tool_names: set) -> str:
        """The tool whose call *text*, the reply just read, ends in the middle
        of, or "" (``parser.unfinished_call`` with the reply's ``cut`` and the
        session's format). A reply that ends in a call head that has not
        reached the tool's name is a call to "tool"."""
        return (unfinished_call(text, tool_names, cut=self._reply_cut,
                                llama3=self._llama3_session(),
                                schemas=self._call_schemas())
                or ("tool" if call_head_fragment(text) else ""))

    def _backend_usage(self) -> dict:
        """A copy of the token counts the backend reported for its last call
        (``backend.last_usage``), {} when it reported none."""
        usage = getattr(self.backend, "last_usage", None)
        return dict(usage) if isinstance(usage, dict) else {}

    def _reply_count(self, key: str) -> int:
        """The positive token count *key* the backend reported for the reply
        the loop read last (``_reply_usage``, taken right after that call, so
        a later side call does not change it), 0 when it reported none."""
        usage = getattr(self, "_reply_usage", None)
        n = usage.get(key) if isinstance(usage, dict) else None
        return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0

    def _reply_limit_refused(self, error: Exception) -> bool:
        """True when *error* is the model server refusing a request whose
        reply limit this run raised (a max_tokens over the model's output
        limit, or a prompt plus reply over its context window), until a
        refusal has set ``_reply_ceiling``. A localm refusal of the prompt
        alone (``ContextCapacityExceededError``, "has outgrown the model's")
        is not one: a localm engine fits the reply limit to the window."""
        if not isinstance(self._reply_limit, int) or self._reply_ceiling:
            return False
        if isinstance(error, ContextCapacityExceededError):
            return False
        text = str(error).lower()
        if "has outgrown the model's" in text:
            return False
        return (self._is_context_overflow(error) or "max_tokens" in text
                or "max_completion_tokens" in text or "output tokens" in text)

    def _reply_limit_step_back(self, error: Exception, interactive: bool) -> str:
        """Put the reply limit back to what it was before the last raise,
        keep it there for the rest of the run (``_reply_ceiling``), and
        return the note that tells the model to split the work."""
        refused = self._reply_limit
        self._reply_limit = self._reply_limit_before
        before = self._reply_limit_hit
        self._reply_ceiling = (f"the model server refused a reply limit of {refused} "
                               "tokens")
        self._audit.notice("reply_limit_refused",
                           f"the server refused a reply limit of {refused} tokens: {error}")
        self._emit("info", text=(f"the model server refused a reply limit of {refused} "
                                 f"tokens; it stays at {before or 'its default'}"))
        if interactive:
            _agent.print_warning(
                f"  The model server refused a reply limit of {refused} tokens, so "
                "the model was told to write in smaller steps.")
        limit = f" One reply can be at most {before} tokens long." if before else ""
        return ("[tool-call format] The model server refused a reply as long as "
                f"{refused} tokens, so the reply limit is back where it was.{limit} "
                "Do not send the same long call again: do it in smaller steps, each "
                "one a complete call. " + _SPLIT_ADVICE)

    def _reply_limit_in_force(self) -> int:
        """The reply limit the reply just read was made under: this run's
        raised limit, else the run's own max_tokens, else the length the
        backend reported for that reply, else the server's default
        (``max_tokens`` in the localm config); 0 when none is known."""
        if isinstance(self._reply_limit, int):
            return self._reply_limit
        current = self.gen_kwargs.get("max_tokens")
        if isinstance(current, int) and not isinstance(current, bool) and current > 0:
            return current
        used = self._reply_count("completion_tokens")
        if used:
            return used
        try:
            from localm.config import load_config
            default = load_config().get("max_tokens")
        except Exception as exc:
            from localm.debuglog import logger
            logger.warning("coder: the default reply limit could not be read: %r", exc)
            return 0
        if isinstance(default, int) and not isinstance(default, bool) and default > 0:
            return default
        return 0

    def _raise_reply_limit(self) -> tuple[int, str, bool]:
        """Raise this run's reply limit after a reply the limit cut in the
        middle of a call: on a server that fits a reply limit to its window
        (``_reply_fits_window``) no fixed limit is kept, every request asks
        for the whole window (``_llm_kwargs``), and the room the window leaves
        now is returned; elsewhere to double the limit, up to that room.
        When the window leaves too little room for double, the history is first
        compacted to make it (``_compact_to``). The window is the backend's
        reported one (``_known_ctx_window``), else the one a reply that
        stopped short of its limit met (its prompt plus its length).

        Returns ``(limit, ceiling, measured)``. *limit* is the new limit, 0
        when it did not grow; *ceiling* then names the window that leaves no
        more room, "" when the limit is one the caller set (a max_tokens in
        ``gen_kwargs``) or no limit is known.
        *measured* is True when the new limit was checked against a known
        window and prompt length, False when the backend reported neither."""
        before = self._reply_limit_in_force()
        current = self.gen_kwargs.get("max_tokens")
        if not before or current is not None:
            return 0, "", False
        if self._reply_ceiling:
            return 0, self._reply_ceiling, True
        want = before * 2
        prompt = self._reply_count("prompt_tokens")
        used = self._reply_count("completion_tokens")
        window = self._known_ctx_window()
        if window is None and prompt and used and used < before:
            window = prompt + used
        if window is not None and not prompt:
            prompt = self._prompt_tokens_estimate()
        fits = False
        if window is not None and prompt:
            if prompt + want > window:
                if self._compact_to(max(1, window - want), window):
                    prompt = min(prompt, self._prompt_tokens_now())
            room = window - prompt
            fits = self._reply_fits_window()
            want = room if fits else min(want, room)
            if want <= before:
                return 0, (f"this model's {window}-token context window holds "
                           f"{prompt} tokens of conversation, which leaves no "
                           "room for a longer reply"), True
        self._reply_limit_before = self._reply_limit
        self._reply_limit_hit = before
        if not fits:
            self._reply_limit = want
        return want, "", window is not None and bool(prompt)

    def _after_repeating(self, interactive: bool) -> str:
        """What the model is told after a reply that was ended because it only repeated
        itself. The next reply is made without thinking when this one had thinking in it
        and the model's server can be asked for that. Says it to the person too."""
        self._quiet_once = (self._reply_thought
                            and getattr(self.backend, "is_localm", False) is True)
        said = "The reply only repeated itself and was stopped. " + (
            "The model answers again without thinking." if self._quiet_once else "The model was told.")
        self._emit("info", code="repeating_quiet" if self._quiet_once else "repeating_told", text=said)
        if interactive:
            _agent.print_warning(f"  {said}")
        return ("[repetition] Your last reply repeated the same text again and again, so it was "
                "stopped there. Do not write that text again: take the next step, or give "
                "your final answer.")

    def _notes_after_repeating(self, interactive: bool) -> list[str]:
        """The note of ``_after_repeating`` when the reply just read, one with whole calls, was
        ended because it only repeated itself outside of a call, else nothing."""
        return ([self._after_repeating(interactive)]
                if self._repeating and not self._runaway_reason else [])

    def _repeating_reply(self, response: str, calls: list, tool_names: set, interactive: bool,
                         st) -> Optional[str]:
        """Handle a reply that only repeated itself before its *calls* are looked at. None to go
        on with it: it repeated nothing, holds whole calls, or did so inside a call that is not
        complete (then ``_runaway_reason`` says so). Else what ``_repeating_turn`` returns."""
        if not self._repeating or calls:
            st.repeating = 0
        if self._repeating and self._unfinished_call(response, tool_names):
            self._runaway_reason = "the same text again and again"
        elif self._repeating and not calls:
            return self._repeating_turn(response, interactive, st)
        return None

    def _repeating_turn(self, response: str, interactive: bool, st) -> str:
        """Answer a reply without a call that only repeated itself, *response* being its text
        up to the end of the first round: the model is asked once more
        (``_after_repeating``). When the next reply does the same, the
        run ends: returns its final text then, else ""."""
        st.repeating += 1
        kept = response if response.strip() and has_thinking(response) is not None else ""
        if st.repeating < 2:
            note = self._after_repeating(interactive)
            if kept:
                self._add_reply(kept)
            if kept or not self._quiet_once:
                self._add_user(note)
            return ""
        said = ("[stopped: the next reply only repeated itself too, so the task ends here. "
                "It is not finished.]")
        self._emit("info", code="repeating_end", text=said)
        if interactive:
            _agent.print_warning(said)
        elif self.on_event is None:
            print_assistant_response(said, name=self.name)
        if kept:
            self._add_reply(kept)
        self._break_off("the model only repeated itself")
        return said

    def _cut_by_window(self) -> bool:
        """True when the backend reported that the last reply ended because the
        context window could not grow to hold it (``last_window_short``)."""
        return getattr(self.backend, "last_window_short", False) is True

    def _cut_answer_turn(self, response: str, interactive: bool, st) -> tuple[bool, str]:
        """Answer a reply with no call that the length limit cut: the limit
        grows (``_raise_reply_limit``) and the model is asked to send the reply
        again, whole; when it cannot grow, to answer shorter (``_SHORTER_ANSWER``).
        A reply cut because the context window could not grow (``_cut_by_window``)
        leaves the limit as it is and asks for a shorter answer too. Counts toward
        ``_MAX_TOOL_REPAIRS`` unless the limit grew within a known window. Returns
        ``(False, "")``."""
        if self._cut_by_window():
            st.cut_answer_count += 1
            self._add_assistant(response)
            self._audit.notice("answer_cut_off",
                               "the context window could not grow to hold the reply")
            self._emit("info", text=(
                "the reply was cut off: the context window could not grow to hold it"))
            if interactive:
                _agent.print_warning(
                    "  The reply was cut off: the context window could not grow to "
                    "hold it. The model was told.")
            self._add_user(
                "[reply length] Your reply was cut off: the context window could not "
                "grow to hold it, there is no more memory for it. " + _SHORTER_ANSWER)
            return (False, "")
        before = self._reply_limit_in_force()
        now, ceiling, measured = self._raise_reply_limit()
        if not (now and measured):
            st.cut_answer_count += 1
        self._add_assistant(response)
        self._audit.notice("answer_cut_off", "the reply reached the reply length limit")
        head = "[reply length] Your reply reached the reply length limit and was cut off."
        was = f" One reply could be at most {before} tokens long;" if before else ""
        if now:
            self._audit.notice("reply_limit_raised",
                               f"the reply limit grew from {before} to {now} tokens")
            self._emit("info", text=(
                "the reply was cut off by the reply length limit; the limit grew to "
                f"{now} tokens and the model sends it again"))
            if interactive:
                _agent.print_warning(
                    "  The reply was cut off by the reply length limit. The limit "
                    f"is now {now} tokens and the model was told to send it again.")
            self._add_user(
                f"{head}{was} the limit is {now} tokens from here on. Send the reply "
                "again, whole. Code or other file content goes into a file with "
                "write_file, not into the reply.")
            return (False, "")
        self._emit("info", text="the reply was cut off by the reply length limit")
        if interactive:
            _agent.print_warning(
                "  The reply was cut off by the reply length limit. The model was told.")
        why = (f" ({ceiling})" if ceiling else
               " (the limit this run was given)" if before else "")
        limit = f" One reply can be at most {before} tokens long{why}." if before else ""
        self._add_user(f"{head}{limit} {_SHORTER_ANSWER}")
        return (False, "")

    def _cut_target_state(self, path: str):
        """``cut_writes.file_state`` of the file a cut ``write_file`` names, or
        None when it is outside the working folder, which is not looked at."""
        from ..tools.base import _confine
        try:
            target = _confine(self.cwd, path)
        except PermissionError:
            return None
        return cut_writes.file_state(target)

    def _file_over_limit(self, text: str, limit: int) -> str:
        """For the unfinished ``write_file`` call at the end of *text*: what to
        do instead of sending it again when the file it would replace already
        takes *limit* tokens or more; else ""."""
        try:
            path = self.tool_format.progress_target(text)
            target = self._unasked_read_target(path) if path else None
            if target is None or not target.is_file():
                return ""
            body = textfile.read_text(target)
        except (OSError, ValueError) as e:
            from localm.debuglog import logger
            logger.debug("coder: the size of a cut call's file was not read: %r", e)
            return ""
        from localm.inference.compact import token_meter
        size = token_meter()(body)
        if size < limit:
            return ""
        return (f"{path} already takes about {size} tokens, more than one reply "
                "can hold, so do not send the whole file again: change it with "
                "edit_file, one part at a time.")

    def _cut_off_note(self, name: str, interactive: bool, text: str = "") -> str:
        """Tell the model, and the person, that the reply ended in the middle of
        a call to *name*. A reply stopped because the call kept repeating
        (the guard's recorded reason) gets its own note and keeps the limit:
        more room would only let the same loop run longer. The reason is the
        one the stream guard recorded for the reply just read.

        A reply the length limit cut raises the limit (``_raise_reply_limit``)
        and asks for the same call again; only when it cannot grow is the
        model told to split the work. Sets ``_cut_raised_limit`` to whether
        the limit grew within a known window. *text* is the cut reply; for a
        ``write_file`` of a file larger than the new limit the note asks for
        edits, not for the same call again."""
        self._cut_raised_limit = False
        ran_away = getattr(self, "_runaway_reason", "")
        if ran_away:
            self._audit.notice("call_runaway",
                               f"a {name} call kept repeating and was stopped: {ran_away}")
            self._emit("info", text=(
                f"a {name} call kept repeating, so it was stopped and not run"))
            if interactive:
                _agent.print_warning(
                    f"  A {name} call kept repeating, so it was stopped and "
                    "not run. The model was told.")
            return ("[tool-call format] Your " + name + " call kept repeating "
                    f"itself ({ran_away}), so it was stopped and was NOT run. "
                    "The reply limit is unchanged. Do not send that call "
                    "again: write a shorter call that ends, with only the text "
                    "that is really needed. " + _SPLIT_ADVICE)
        if getattr(self, "_reply_finish", "") not in ("", "length"):
            self._audit.notice("call_ended_early",
                               f"the reply stopped by itself in the middle of a {name} call")
            self._emit("info", text=(
                f"the reply stopped in the middle of a {name} call, so it was not run"))
            if interactive:
                _agent.print_warning(
                    f"  The reply stopped in the middle of a {name} call, so it "
                    "was not run. The model was told.")
            return ("[tool-call format] Your reply stopped by itself in the middle "
                    f"of the {name} call, before it was complete (a turn marker or "
                    "an end-of-turn token came inside it, not the length limit), so "
                    "that call was NOT run. The reply limit is unchanged. Write the "
                    "call whole, with no turn marker or role name inside it, and "
                    "end the reply right after it.")
        kept = self._keep_cut_write(text) if name == "write_file" else ""
        if kept:
            if not self._cut_by_window():
                self._raise_reply_limit()
            self._cut_raised_limit = True
            self._audit.notice("call_cut_off_kept",
                               "the reply ended in the middle of a write_file call; "
                               "its finished lines are kept")
            self._emit("info", text=(
                "the reply ended in the middle of a write_file call; its finished "
                "lines are kept and the model continues after them"))
            if interactive:
                _agent.print_warning(
                    "  The reply ended in the middle of a write_file call. Its "
                    "finished lines are kept and the model continues after them.")
            return kept
        if self._cut_by_window():
            self._audit.notice("call_cut_off",
                               f"the context window could not grow to hold a {name} call")
            self._emit("info", text=(
                f"the reply ended in the middle of a {name} call, so it was not run: "
                "the context window could not grow to hold it"))
            if interactive:
                _agent.print_warning(
                    f"  The reply ended in the middle of a {name} call, so it was "
                    "not run: the context window could not grow to hold it. The "
                    "model was told.")
            return ("[tool-call format] Your reply ended in the middle of the "
                    f"{name} call, before it was complete, so that call was NOT run: "
                    "the context window could not grow to hold it, there is no more "
                    "memory for it. Do not send the same long call again, and do not "
                    "shorten what you meant to write to make it fit: do it in smaller "
                    "steps, each one a complete call. " + _SPLIT_ADVICE)
        before = self._reply_limit_in_force()
        now, ceiling, measured = self._raise_reply_limit()
        self._cut_raised_limit = bool(now) and measured
        self._audit.notice("call_cut_off",
                           f"the reply ended in the middle of a {name} call")
        head = ("[tool-call format] Your reply ended in the middle of the "
                f"{name} call, before it was complete, so that call was NOT run.")
        if now:
            self._audit.notice("reply_limit_raised",
                               f"the reply limit grew from {before} to {now} tokens")
            self._emit("info", text=(
                f"the reply ended in the middle of a {name} call, so it was not "
                f"run; the reply limit grew to {now} tokens and the model sends "
                "it again"))
            if interactive:
                _agent.print_warning(
                    f"  The reply ended in the middle of a {name} call, so it was "
                    f"not run. The reply limit is now {now} tokens and the model "
                    "was told to send it again.")
            grew = (f"{head} One reply could be at most {before} tokens long; the "
                    f"limit is {now} tokens from here on.")
            instead = (self._file_over_limit(text, now)
                       if name == "write_file" else "")
            if instead:
                return f"{grew} {instead}"
            return (f"{grew} Send the same {name} call again, whole, as one complete "
                    "call, with all of its content: do not shorten, summarise or "
                    "leave anything out to make it fit.")
        self._emit("info", text=(
            f"the reply ended in the middle of a {name} call, so it was not run"))
        if interactive:
            _agent.print_warning(
                f"  The reply ended in the middle of a {name} call, so it was "
                "not run. The model was told.")
        why = (f": {ceiling}" if ceiling else
               " (the limit this run was given)" if before else "")
        limit = f" One reply can be at most {before} tokens long{why}." if before else ""
        return (f"{head}{limit} Do not send the same long call again, and do not "
                "shorten what you meant to write to make it fit: do it in smaller "
                "steps, each one a complete call. " + _SPLIT_ADVICE)

    def _keep_cut_write(self, text: str) -> str:
        """Keep the complete lines of the ``write_file`` call *text* ends in the
        middle of, joined to what an earlier cut of the same path kept
        (``cut_writes.keep_more``), in ``_kept_writes`` and, outside privacy
        mode, in a file of this session's folder in localm's data dir
        (:meth:`_kept_folder`); replace that call in the last assistant message
        of the history with a stand-in (:meth:`_shorten_cut_call`). Returns the
        note for the model: what is kept, the next line number, and that only
        the rest is to be sent; once ``cut_writes.MAX_STALLS`` cuts in a row
        added no line, the note that the call is not asked for again, and
        ``_kept_stalled`` names the path. "" when the call names no complete
        path or nothing is kept."""
        fmt = self.tool_format
        path, done = fmt.progress_value(text, "path")
        if not path or not done:
            return ""
        content, _complete = fmt.progress_value(text, "content")
        kept_writes = self.__dict__.setdefault("_kept_writes", {})
        own = with_disk_names(self.cwd, path)
        key = cut_writes.path_key(own)
        before = kept_writes.get(key) or cut_writes.Kept(
            target=self._cut_target_state(own))
        start = cut_writes.progress_start_line(text) if before.text else None
        kept = cut_writes.keep_more(before, content or "", start)
        if not kept.text:
            return ""
        folder = self._kept_folder()
        if folder is not None:
            kept.stored = cut_writes.store(folder, path, kept.text)
            if kept.stored is None:
                from localm.debuglog import logger
                logger.warning("coder: the kept lines of %s could not be written to %s; "
                               "they are kept in memory only", path, folder)
        kept_writes[key] = kept
        self.__dict__.setdefault("_cut_in_run", set()).add(key)
        count = kept.lines
        tail = cut_writes.tail_lines(kept.text)
        self._shorten_cut_call(path, count, tail)
        if kept.stalls >= cut_writes.MAX_STALLS:
            self._kept_stalled = path
            where = f" They are saved in {kept.stored}." if kept.stored else ""
            if self.restricted:
                where = told(where, self.cwd)
            return (f"[tool-call format] Your write_file call for {path} was cut off "
                    f"again without one new complete line, {kept.stalls} times in a "
                    f"row, so it is not asked for again. Its first {count} line(s) are "
                    f"kept and {path} is NOT written.{where}")
        cut = (f" Line {count + 1} was cut after {kept.fragment!r}; send it whole."
               if kept.fragment.strip() else "")
        return (f"[tool-call format] Your reply ended in the middle of the write_file "
                f"call for {path}, so the file is NOT written yet. Its first {count} "
                "line(s) are kept; the last of them are:\n"
                f"{tail}\n"
                f"Send {cut_writes.options(path, count)}, as one complete call with "
                f"start_line written before the content.{cut}")

    def _kept_folder(self):
        """The folder of this session's kept lines in localm's data dir
        (``coder/kept/<session id>``), or None when the coder may not write on
        its own (``audit.automatic_write_allowed``: privacy mode) or the data
        dir cannot be named. The first call of a session deletes the kept lines
        of every session older than ``cut_writes.MAX_AGE_S``
        (``cut_writes.prune``)."""
        from localm.audit import automatic_write_allowed
        if self._private() or not automatic_write_allowed("coder", cwd=self.cwd):
            return None
        try:
            from localm.config import home_dir
            root = home_dir() / "coder" / "kept"
            if not self.__dict__.get("_kept_pruned"):
                self._kept_pruned = True
                cut_writes.prune(root)
            return root / str(getattr(self, "_checkpoint_id", "") or "run")
        except Exception as exc:
            from localm.debuglog import logger
            logger.warning("coder: kept lines stay in memory only: %r", exc)
            return None

    def _shorten_cut_call(self, path: str, count: int, tail: str) -> None:
        """Replace the cut call at the end of the last assistant message in the
        history with a stand-in naming *path*, the *count* lines kept of it and
        their last lines *tail*, so the cut text does not stay in the context.
        Nothing when the start of that call is not found
        (``cut_writes.call_start``)."""
        msgs = getattr(self, "_messages", None)
        if not isinstance(msgs, list):
            return
        for msg in reversed(msgs):
            if msg.get("role") != "assistant" or not isinstance(msg.get("content"), str):
                continue
            body = msg["content"]
            start = cut_writes.call_start(body, self.tool_format.openers, path)
            if start is not None:
                msg["content"] = (body[:start] + f"[a write_file call for {path} was cut "
                                  f"off here; its first {count} line(s) are kept, ending "
                                  f"with:\n{tail}\nIt goes on with "
                                  f"{cut_writes.options(path, count)}]")
            return

    def _join_kept_write(self, call):
        """*call* with the lines kept of an earlier cut ``write_file`` of its path
        put in front of its content (``cut_writes.join``, its ``start_line``
        consumed, an int or a string of digits) and that kept part dropped. An
        empty content uses the content held from a call that was asked for its
        ``start_line`` (``Kept.held``), and that answer's start_line is taken as
        written. When the join asks (no start_line and not the whole file again,
        repeated kept lines at the line after them, or no line number), *call*
        gets ``refused`` with the question and its content is held. A kept part whose target file changed since it was kept
        (another tool wrote it) is dropped and *call* runs as sent. A joined
        *call* names its kept part in ``kept_key``; that part is dropped only
        once the call ran without an error. *call* unchanged for any other call
        or a path with nothing kept."""
        if getattr(call, "name", "") != "write_file":
            return call
        args = getattr(call, "args", None)
        if not isinstance(args, dict) or not isinstance(args.get("path"), str):
            return call
        args = {**args, "path": with_disk_names(self.cwd, args["path"])}
        kept_writes = self.__dict__.get("_kept_writes") or {}
        key = cut_writes.path_key(args["path"])
        kept = kept_writes.get(key)
        content = args.get("content")
        if kept is None:
            return call
        if kept.target is not None and self._cut_target_state(
                args["path"]) != kept.target:
            from localm.debuglog import logger
            logger.info("coder: %s changed since its write_file was cut; its %d kept "
                        "line(s) are dropped", args["path"], kept.lines)
            self._drop_kept(key)
            return call
        held = not content and kept.held is not None
        if held:
            content = kept.held
        if not isinstance(content, str):
            return call
        start, ok = cut_writes.line_number(args.get("start_line"))
        joined, why = (cut_writes.join(kept, content, start, confirmed=held) if ok
                       else (None, f"start_line {args.get('start_line')!r} is no line "
                                   f"number. {cut_writes.question(kept.lines)}"))
        if joined is None:
            if content:
                kept.held = content
            call.refused = (
                f"write_file for {args['path']} was not run: {kept.lines} line(s) of it "
                f"are kept from the cut call, and {why} Answer with write_file for "
                f"{args['path']} naming only path and start_line, the content left empty: "
                "the content you sent is held and used.")
            return call
        call.args = {k: v for k, v in args.items() if k != "start_line"}
        call.args["content"] = joined
        call.kept_key = key
        return call

    def _drop_kept(self, key: str) -> None:
        """Forget the kept part of path *key* and delete its file, if any."""
        kept = (self.__dict__.get("_kept_writes") or {}).pop(key, None)
        if kept is not None and kept.stored is not None:
            try:
                kept.stored.unlink(missing_ok=True)
            except OSError as exc:
                from localm.debuglog import logger
                logger.warning("coder: the kept lines file %s was not deleted: %r",
                               kept.stored, exc)

    def _with_kept_report(self, answer: str) -> str:
        """*answer* followed by a line for every ``write_file`` still cut off at
        the end of the run, saying what is on disk now (``cut_writes.standing``)
        and where the lines kept are (the file, or this session's memory in
        privacy mode); *answer* unchanged when none. A file that was written
        whole another way has no line, and its kept part is dropped."""
        kept_writes = self.__dict__.get("_kept_writes") or {}
        if not kept_writes:
            return written_out(answer)
        notes = []
        for key, kept in list(kept_writes.items()):
            said = cut_writes.standing(
                key, kept, None if kept.target is None else self.cwd / key)
            if not said:
                self._drop_kept(key)
                continue
            where = (f"saved in {kept.stored}" if kept.stored is not None
                     else "kept in this session's memory only")
            if self.restricted:
                where = told(where, self.cwd)
            notes.append(f"{said}; the first {kept.lines} line(s) are {where}.")
        if not notes:
            return written_out(answer)
        text = " ".join(notes)
        self._emit("info", text=text)
        return written_out(f"{answer}\n\n{text}" if answer else text)

    def _task_turns_left(self) -> bool:
        """True while the running task has used fewer turns than its turn
        limit (``_task_turn_cap``), and always when it has none.

        Counts from ``_task_start_turns``, the session turn count when the task
        started, so turns earlier tasks in the session used do not count. Never in
        :meth:`run_tests_now` and :meth:`_checks_at_refusals`, which give the model none."""
        if self._only_tests:
            return False
        cap = self._task_turn_cap
        return cap is None or self._turns - self._task_start_turns < cap

    def _turn_limit_asker_for(self, interactive: bool):
        """Who is asked for more turns when this run reaches its turn limit:
        the terminal of an interactive run, else ``turn_limit_asker``. None for
        a sub-agent, which ends at its limit and reports to its parent."""
        if self.parent is not None:
            return None
        if interactive:
            from ..turn_limit import ask_on_terminal
            return ask_on_terminal
        return self.turn_limit_asker

    def _goes_on(self, ended: Optional[str], asker) -> bool:
        """Whether the run takes another turn: it has not *ended* and has turns left."""
        return ended is None and (self._task_turns_left() or self._more_turns(asker))

    def _more_turns(self, asker) -> bool:
        """At the turn limit: ask *asker* for more turns. True when the user
        gave the task more turns (the limit is raised, or lifted by an answer
        of 0). False when there is nobody to ask, a stop is pending, the user
        stopped the task, or nobody answered; ``_turn_limit_answer`` then holds
        the answer (``turn_limit.STOP`` or None). A failing asker is logged and
        counts as no answer."""
        from ..turn_limit import STOP
        self._turn_limit_answer = None
        if asker is None or self.stop_pending:
            return False
        used = self._turns - self._task_start_turns
        limit = self._task_turn_cap or used
        try:
            answer = asker(used, limit, self.max_turns or limit)
        except Exception as e:                                  # noqa: BLE001
            from localm.debuglog import logger
            logger.warning("coder: the turn-limit question failed: %r", e)
            answer = None
        if isinstance(answer, bool) or not isinstance(answer, int) or answer < 0:
            self._turn_limit_answer = STOP if answer == STOP else None
            return False
        if self.stop_pending:
            return False
        self._task_turn_cap = None if answer == 0 else limit + answer
        note = ("no turn limit for the rest of this task" if answer == 0
                else f"{answer} more turn(s): the limit is now {limit + answer}")
        self._emit("info", text=f"turn limit raised by the user - {note}")
        if self.on_event is None:
            print_info(f"({note})")
        return True

    def _end_at_turn_limit(self, interactive: bool, st, ended: Optional[str] = None) -> str:
        """*ended* when the run has ended already, else the
        final response of a task that stopped at its turn limit: the
        model's closing account (``_closing_summary``), then a user stop when
        the user stopped it there, a stop already pending, or else the
        ``[max_turns=N reached]`` failure with how to raise the limit."""
        from ..turn_limit import FOR_PARENT, STOP, raise_hint
        if ended is not None:
            return ended
        print_warning = _agent.print_warning
        limit = self._task_turn_cap or 0
        self._break_off("the turn limit was reached")
        if self.stop_pending:
            self._stop_requested = False
            self._user_stopped = True
            return self._stopped_text()
        stopped = self._turn_limit_answer == STOP
        if stopped:
            self._user_stopped = True
            msg = f"[stopped by user at the turn limit ({limit} turns)]"
            print_warning(msg)
        else:
            msg = f"[max_turns={limit} reached]"
            hint = raise_hint(limit, FOR_PARENT if self.parent is not None
                              else self.turn_limit_reader)
            print_warning(f"{msg} {hint}")
            msg = f"[turn limit: {hint}]\n\n{msg}"
        st.summary = summary = self._closing_summary(interactive, st)
        final_response = (f"{summary}\n\n{msg}{self._grounding_footer()}"
                          if summary else msg)
        if summary and not interactive and self.on_event is None:
            print_assistant_response(final_response, name=self.name)
        return final_response

    def _checks_at_refusals(self, stop: str, interactive: bool, st) -> str:
        """*stop*, the text of a run that ends because the person refused one call after another, and behind it how the
        run ended: the project's checks they said yes to run first, and no turn of the model follows."""
        self._only_tests = True
        self._own_texts.append(stop)
        try:
            for check, gate in (("lint", self._run_lint_gate), ("verify", self._run_verify_gate), ("tests", self._run_session_tests_gate)):
                if (not self._user_stopped and project_checks.stand(self, check, self.check_at_end())[0] == "yes"
                        and (told := gate(stop, interactive, st))):
                    return told[1]
            return self._finish_answer(stop, interactive, st)[1]
        finally:
            self._only_tests = False

    def _handle_no_tool_calls(self, response, interactive, st,
                              examples: bool = False, nudge: str = "") -> tuple[bool, str]:
        """Handle a turn that produced no tool calls (split out of _loop).

        Runs, in order: the harness-run exit-code oracle (when a verify command is
        configured), the one-shot self-verification nudge, the tool-call repair
        re-prompt (capped), the give-up surface for an unparseable attempt, the
        one-shot pre-done reviewer pass, and finally accepting the response as the
        final answer. ``st`` carries the per-task one-shot flags (verify_nudged,
        repair_count, review_done, verify_retries/verify_settled) so they persist
        across turns. With *examples* every call in the response is an example, so
        none of it is read as a broken attempt at a call. A *nudge* from a
        breaker (``_repeat_breaker``) is the answer to the reply, before any of
        them.

        Returns ``(should_break, final_response)``: ``(False, "")`` to continue the
        loop, ``(True, text)`` to end it with that final response."""
        # Live attribute lookup, so a patched agent.TOOL_REGISTRY is honoured;
        # disabled_tools can differ per agent.
        tool_names = set(_agent.TOOL_REGISTRY) - self.hidden_tools
        response = self._without_lone_reasoning(response)
        if st.verify_answer and (not response.strip()
                                 or _RE_NO_TOOL_NEEDED.fullmatch(response.strip())):
            response = st.verify_answer
        else:
            said = "" if _RE_NO_TOOL_NEEDED.fullmatch(response.strip()) else response
            st.faults[response.strip()] = broken_answer(said, getattr(self, "_reply_finish", ""))
            st.spoke = st.spoke or not st.faults[response.strip()]
        if nudge:
            self._add_reply(response)
            self._add_user(nudge)
            return (False, "")
        if (getattr(self, "_reply_finish", "") == "length" and not examples
                and not getattr(self, "_runaway_reason", "")
                and not looks_like_tool_attempt(response, tool_names)):
            if st.cut_answer_count < _MAX_TOOL_REPAIRS and self._task_turns_left():
                return self._cut_answer_turn(response, interactive, st)
            self._own_texts.append(
                "[cut off: the context window could not grow to hold this answer, "
                "it ends here]" if self._cut_by_window() else
                "[cut off: this answer reached the reply length limit and ends here]")
            response = f"{response.rstrip()}\n\n{self._own_texts[-1]}"
            st.faults[response.strip()] = "cut"

        # The exit-code oracle runs FIRST among the finish gates, before the
        # self-graded nudge and the reviewer, so a failing check goes straight
        # back as a fix request. Skipped for a response that only looks like a
        # broken tool call - the repair turn below handles that.
        attempt = not examples and looks_like_tool_attempt(response, tool_names)
        if not attempt:
            gated = self._refuse_weakened_tests(response, interactive, st)
            if gated is None:
                gated, response = self._run_left_open_gate(response, interactive, st)
            if gated is None:
                gated = self._run_scratch_gate(response, interactive, st)
            tests_asked = False
            if gated is None:
                gated = self._run_verify_gate(response, interactive, st)
                tests_asked = gated == (False, "")
            if gated is None:
                gated = self._run_session_tests_gate(response, interactive, st)
                tests_asked = gated == (False, "")
            if gated is None or tests_asked:
                gated = self._run_late_gates(response, interactive, st, gated)
            if gated is not None:
                return gated

        request = getattr(self, "_last_user_request", "") or ""
        invented = (-1 if examples or not demands_action(request)
                    else invented_result_without_call(response))
        if invented >= 0 and st.invented_count < 2 and self._task_turns_left():
            return self._invented_result_nudge(response[:invented], interactive, st)

        # Self-verification: nudge the agent to check its work while code changes
        # sit unverified. Fires at most once per task.
        if (
            self.self_verify
            and not attempt
            and not st.verify_nudged
            and self._unverified_writes
            and not self.plan_mode
            and self._task_turns_left()
            and not self.says_no()
            and not self.wants_no_tests()
            and not self._session_tests.passes()
        ):
            st.verify_nudged = True
            st.verify_answer = response
            files, command = ", ".join(sorted(self._unverified_writes)), self.check_at_end()
            self._add_assistant(response)
            # Name the project's real check when one is known, so the nudge asks
            # for a command run rather than a re-read.
            if (project_checks.verify_declined(self) or self._root_agent()._refused_tests
                    or ("tests" if command is None else "verify") in self._checks_declined):
                how = "re-read the changed files to check for mistakes"
            elif command is not None:
                from ..verify import command_text
                how = (f"run `{command_text(command)}` (via run_shell, "
                       "or run_tests if it is the project's test command)")
            elif self.restricted or "run_tests" in self._always_denied():
                how = "re-read the changed files to check for mistakes"
            else:
                how = ("run run_tests if this project has a test suite, otherwise "
                       "run the program, or a short check of it, with run_shell")
            self._add_user(
                f"[self-verification] You changed code files ({files}) "
                "but have not verified them. Before giving your final "
                f"answer: {how}. Then give your final answer."
                + "".join(f" The project's own check ({check}) did not run because {why}."
                          for check, why in self._checks_declined.items() if ": " in why)
            )
            if interactive:
                print_info(
                    "(self-verification: asking agent to verify "
                    f"changes to {files})"
                )
            return (False, "")

        # Repair turn: the response looks like a tool call that failed to parse
        # (a marker/fence, or a name+args object the lenient parser could not
        # recover). Re-prompt once with the exact format.
        # A call the reply ends in the middle of has its own count: it needs
        # smaller steps, not another format.
        cut_off = self._unfinished_call(response, tool_names) if attempt else ""
        if cut_off and st.cut_off_count < _MAX_TOOL_REPAIRS and self._task_turns_left():
            self._add_reply(response)
            self._kept_stalled = ""
            note = self._cut_off_note(cut_off, interactive, response)
            if self._kept_stalled:
                self._kept_stalled = ""
                self._break_off("a file was cut off and is not written")
                return (True, note.replace("[tool-call format] Your ", "The model's ", 1))
            self._add_user(note)
            # A cut that grew the limit within a known window does not count toward the cap.
            if not self._cut_raised_limit:
                st.cut_off_count += 1
            return (False, "")
        if (
            not cut_off
            and st.repair_count < _MAX_TOOL_REPAIRS
            and self._task_turns_left()
            and (attempt
                 or (not examples and invented < 0
                     and self._tool_as_command(response, request, st, tool_names)))
        ):
            st.repair_count += 1
            self._add_assistant(response)
            forced = False
            if (self._change_still_owed(request, st)
                    or self._tool_demanded(request, st)
                    or (attempt and demands_action(request))):
                forced = self._arm_forced_call()
            self._add_user(
                "[tool-call format] That looked like a tool call, "
                "but I could not parse it. Re-emit it in EXACTLY "
                "this format and nothing else:\n"
                + self.tool_format.placeholder(filled=True) + "\n"
                + self.tool_format.value_rule()
                + " Use one of the available "
                "tools by its exact name. "
                + ("This turn is constrained: the only output accepted is a "
                   "tool call." if forced else
                   "If you did NOT mean to call a tool, ignore this and give "
                   "your final answer as plain text.")
            )
            if interactive:
                print_info(
                    "(re-prompting: tool call could not be parsed)"
                )
            return (False, "")

        # Still looks like an unparseable tool call after the repair attempts:
        # the run ends with a statement of that and of the files it left
        # changed. The attempt stays in the conversation, not in the answer.
        if attempt:
            tries = st.repair_count + st.cut_off_count + 1
            task_files = self._files_changed_this_task(st)
            if task_files:
                names = ", ".join(sorted(f["path"] for f in task_files))
                left = f" Files changed in this task: {names}."
            else:
                left = " No file was changed in this task."
            self._emit("info", text=(
                f"the model's tool call could not be used after {tries} "
                "attempts - nothing was run for it"))
            self._audit.notice(
                "tool_call_unusable",
                f"the run ended on a tool call that could not be used after "
                f"{tries} attempts")
            by_limit = ""
            if (cut_off and getattr(self, "_reply_finish", "") == "length"
                    and self._cut_by_window()):
                by_limit = ": the context window could not grow to hold it"
            elif cut_off and getattr(self, "_reply_finish", "") == "length":
                in_force = self._reply_limit_in_force()
                by_limit = (f": each reply reached the reply length limit of {in_force} "
                            "tokens" if in_force else
                            ": each reply reached the reply length limit")
            notice = (
                f"[Stopped: my {cut_off} call kept repeating itself and was "
                "stopped, so it was not run."
                if cut_off and getattr(self, "_runaway_reason", "") else
                f"[Stopped: my {cut_off} call kept ending before the call was "
                f"complete{by_limit}, so it was not run."
                if cut_off else
                "[Stopped: my last tool call could not be parsed after "
                f"{tries} attempts, so it was not run."
            ) + left + " The task is not finished.]"
            if not interactive and self.on_event is None:
                print_assistant_response(notice, name=self.name)
            self._add_reply(response)
            self._break_off("the last tool call could not be used")
            return (True, notice)

        # Zero-attempt escalation: the model produced nothing tool-shaped on a
        # request that needs a tool.
        if self._plan_owed(request, response, st):
            return self._plan_not_submitted(response, interactive, st)
        offered = st.nocall_escalation >= 1 or st.code_nudged or st.job_asked
        marker = _RE_NO_TOOL_NEEDED.match(response)
        if marker is not None and (self._change_still_owed(request, st)
                                   or self._tool_demanded(request, st)):
            # The escape does not answer a request to change the project while
            # nothing was written, nor one that names a tool or says to run
            # something while no tool ran: the marker is dropped and the reply
            # is judged as written. See
            # test_the_escape_does_not_answer_a_change_request.
            response = response[marker.end():] or st.nocall_response
            marker = None
        declined = marker if offered else None
        if declined is not None and (not response[declined.end():].strip()
                                     or _echoes_harness_prompt(response[declined.end():])):
            # The marker with no answer after it: an imperative request keeps
            # climbing the ladder, anything else is answered by the reply the
            # nudge was sent for.
            if demands_action(request) and not (st.code_nudged or st.job_asked):
                declined = None
            else:
                st.nocall_declined = True
                response = st.nocall_response
        elif declined is not None:
            # A reply that writes schedule_job out as text wants the job it did not set up.
            st.nocall_declined = not (st.job_asked and "schedule_job" in response)
            response = response[declined.end():]
        if declined is None and invented < 0 and not examples:
            escalated = self._escalate_no_tool_attempt(response, interactive, st)
            if escalated is not None:
                return escalated

        unfinished = ""
        if invented >= 0:
            unfinished = ("\n\n[not finished: this reply shows a tool result the "
                          "model wrote itself. No tool produced it, so do not rely "
                          "on it.]")
        elif not st.nocall_declined:
            gated = self._unfinished_work_gate(response, request, interactive, st)
            if isinstance(gated, tuple):
                return gated
            unfinished = gated or ""
            if examples and not unfinished and st.example_open is not False:
                what = ("were refused" if st.refused_calls else
                        "were called examples by the model")
                unfinished = (f"\n\n[not finished: the tool calls in this answer {what}, "
                              "so they were not run, and the model did not say that "
                              "the request needs nothing done]")

        # Code shown for a workspace file that defines names the file does not
        # contain is invented file content, whatever the reply says it read.
        # Checked against the file on disk, once per task, while turns remain.
        unfounded = unfounded_code(response, self.cwd, self._unasked_read_target)
        where = "; ".join(f"{', '.join(names)} not found in {path}"
                          for path, names in unfounded)
        if unfounded and not st.unfounded_checked and self._task_turns_left():
            st.unfounded_checked = True
            self._audit.notice("unfounded_code", where)
            self._add_assistant(response)
            self._add_user(
                "[unverified code] The code in your reply does not match the "
                f"files it names: {where}. It is not those files' content. Read "
                "the part you need first (read_file with offset and limit, or "
                "grep for a name) and answer from what the file actually "
                "contains. If the code is new code you are proposing, say so "
                "plainly instead of presenting it as the file's content."
            )
            if interactive:
                print_info("(unverified code: asking the agent to read the file)")
            self._emit("info", text=(
                f"the reply showed code that is not in the file it names ({where}) "
                "- asking the agent to read the file"))
            return (False, "")

        # Pre-done review: a reviewer model checks the cumulative diff and any
        # blocking issues go back for one more fix pass. Fires at most once per
        # loop, only when there is a real diff and turns remain. Fail-open: a
        # reviewer error never blocks the answer.
        if (
            self._reviewer is not None
            and not st.review_done
            and not self.plan_mode
            and self._task_turns_left()
        ):
            st.review_done = True
            diff = self.session_diff()
            if diff.strip():
                feedback = self._run_pre_done_review(diff)
                if feedback:
                    self._add_assistant(response)
                    self._add_user(feedback)
                    self._emit("info", text=(
                        "self-review: the reviewer flagged issues - "
                        "asking the agent to address them"))
                    if interactive:
                        print_info(
                            "(self-review: reviewer flagged issues - "
                            "feeding them back)")
                    return (False, "")

        # No tool calls, so this is the final answer; _grounding_footer grounds it
        # in what the session actually recorded.
        # Rung 3, and only here: the ladder ran and the model still never produced
        # a call. Reached when the rungs are exhausted, when forcing is
        # unavailable, or when turns ran out mid-ladder.
        enforcement = ""
        if (st.nocall_escalation and not st.nocall_declined
                and not self._used_tools_this_task(st)
                and demands_action(getattr(self, "_last_user_request", "") or "")):
            why = ("" if self.can_force_tool_calls() else
                   " Constrained sampling, which would have forced one, is not "
                   "available here (this backend cannot enforce a grammar, or "
                   "coder_tool_grammar is off in config).")
            enforcement = (
                "\n\n[tool use not achieved: this model was asked "
                f"{st.nocall_escalation} more time(s) to call a tool and did not, "
                f"so nothing was run or written.{why}]")
            if self._tool_demanded(getattr(self, "_last_user_request", "") or "", st):
                self._break_off("no tool was used")
            self._audit.notice(
                "no_tool_call",
                f"escalation exhausted after {st.nocall_escalation} attempt(s); "
                "no tool call was produced")
            self._emit("info", text=(
                "the model did not call any tool despite being asked again "
                "- nothing was run or written"))

        return self._finish_answer(response, interactive, st, enforcement, unfinished,
                                   refused=st.refused_calls if examples else "", where=where)

    def _finish_answer(self, response, interactive, st, enforcement="", unfinished="",
                       refused="", where="") -> tuple[bool, str]:
        """End the run with the answer *response*: the notes about it, how the run
        ended (``_settle_end``) and the session record go behind it. *where* names
        shown code that is not in the file it names, *refused* the calls of the
        answer that were not run."""
        st.answer = getattr(st, "faults", {}).get(response.strip(), "")
        unverified = ""
        if where:
            unverified = f"\n\n[unverified code: {where}]"
            self._emit("info", text=(
                f"unverified code: {where} - the code in this answer is not "
                "the content of the file it names"))
        not_run = f"\n\n[refused, not run: {refused}]" if refused else ""
        from ..predone_checks import untouched_left
        for said in (left := untouched_left(self.cwd, self.__dict__.get("_lint_seen", ({}, {}))[1])):
            self._emit("info", text=said.strip(), **vars(said))
        closing = "".join([*left, *getattr(st, "closing_notices", ())])
        if unfinished:
            self._break_off("the work is left open")
        st.quoted_calls = bool(refused)
        if reds := self._session_tests.reds():
            self._session_tests.look()
        for red in reds:
            if (red.tool and not red.why and (self._session_tests.moved(red.ended) or self._session_tests.passed_again(red))
                    and (self._predone_checks_apply() and self.tests_at_end().value != "none" or self._session_tests.fixing)
                    and not self._user_stopped):
                self._repeat_test_run(red, interactive)
        ended = self._settle_end("", st)
        not_run += closing + ended
        footer = self._grounding_footer()
        sensitive = self._sensitive_changes_notice()
        response = strip_provenance_tags(response)
        final_text = (response + enforcement + unfinished + not_run + unverified
                      + (footer or "") + sensitive)
        if interactive and self.on_event is None:
            print_warning = _agent.print_warning
            if enforcement.strip():
                print_warning(enforcement.strip())
            if unfinished.strip():
                print_warning(unfinished.strip())
            if not_run:
                print_warning(not_run.strip())
            if unverified.strip():
                print_warning(unverified.strip())
            task_files = self._files_changed_this_task(st)
            task_sensitive = self._sensitive_changes_notice(task_files) if task_files else ""
            if task_sensitive.strip():
                print_warning(task_sensitive.strip())
                self._note_sensitive_printed(task_sensitive)
            if st.tool_calls_made > 0:
                print_task_footer(
                    turns_used=max(1, self._turns - getattr(st, "start_turns", self._turns - 1)),
                    files_changed=[c["path"] for c in task_files],
                    verify_status=self._last_verify_state,
                    ctx_ratio=self._fill_ratio(),
                    last_test_run=self._last_run_said() or None,
                )
        elif not interactive and self.on_event is None:
            print_assistant_response(final_text, name=self.name)
            if sensitive.strip():
                self._note_sensitive_printed(sensitive)
        self._add_assistant(*_with_notices(response, enforcement, unfinished, ended, unverified))
        return (True, final_text)

    def _invented_result_nudge(self, kept, interactive, st) -> tuple[bool, str]:
        """Answer a reply that shows the result of a command nothing ran. Only
        *kept*, the part before that result, stays in the conversation. The
        second time the next turn is held to a tool call where the backend can."""
        st.invented_count += 1
        forced = st.invented_count > 1 and self._arm_forced_call()
        self._audit.notice("invented_result", "the reply showed a result of a "
                           "command that no tool ran; cut off there")
        self._add_assistant(kept.strip() or "(a made-up tool result, dropped)")
        self._add_user(
            "[invented result] Nothing ran: the <tool_result> in your reply was "
            "written by you, so it is not real and was dropped. A code block runs "
            "nothing. Run what you showed with a tool call now, stop, and read its "
            "real result."
            + (" This turn is constrained: the only output accepted is a tool call."
               if forced else ""))
        note = "the reply showed a tool result nothing produced - asking for a real call"
        if interactive:
            print_info(f"({note})")
        self._emit("info", text=note)
        return (False, "")

    def _unfinished_work_gate(self, response, request, interactive, st):
        """Hold back a final answer that leaves the requested work undone.

        Four cases:

        * the request asks for something regular and no job was set up (:meth:`_job_hint`):
          the agent is told once which tool does it;
        * in a run nobody answers, a short question while a change is still owed:
          the agent is told once to find out for itself, and a second question
          stands as the answer;
        * a change the request asked for is still owed (see
          :meth:`_change_still_owed`) and the reply is not a short clarifying
          question: the agent is told so once (worded for a
          reply that shows code when it does), unless the no-tool-call ladder
          already ran this task;
        * the reply's last line announces a next step ("Let me run the tests.")
          after tools were used this task: nudged once, and ending on an
          announcement again ends the run as not finished.

        Returns ``(False, "")`` after a nudge (the loop continues), a note for
        the final answer when the run ends with the case still open (it is then
        reported as not finished), or ``""``."""
        turns_left = self._task_turns_left() and not self.plan_mode
        hint = self._job_hint(response, st) if turns_left else ""
        if hint:
            self._add_assistant(response)
            self._add_user(hint)
            self._emit("info", text="LocaLM schedules jobs itself - asking the agent to set one up")
            return (False, "")
        if (self._change_still_owed(request, st) and _asks_a_question(response)
                and turns_left and not interactive and self.confirm_handler is None
                and not st.question_answered):
            st.question_answered = True
            self._audit.notice("question_unattended",
                               "the reply asked the user something in a run "
                               "nobody answers")
            self._add_assistant(response)
            self._add_user(
                "[unattended run] Nobody can answer in this run. Find out what you "
                "can with your tools (list_dir, grep, read_file, run_tests), decide "
                "the rest yourself, and do the task. If it cannot be done without an "
                "answer, say in your final answer exactly what is missing.")
            self._emit("info", text=(
                "the model asked a question in a run nobody answers - asking it to "
                "find out for itself"))
            return (False, "")
        if self._change_still_owed(request, st) and not _asks_a_question(response):
            escalated = st.nocall_escalation and not self._used_tools_this_task(st)
            if (st.code_nudged and not st.code_forced and turns_left
                    and (not self.run_nothing or _has_file_code_block(response))
                    and "```" in response and self._arm_forced_call()):
                # It shows the change again instead of making it.
                st.code_forced = True
                self._audit.notice("change_forced",
                                   "the change was shown again instead of made - "
                                   "the next turn is constrained to a tool call")
                self._add_assistant(response)
                self._add_user(
                    "[nothing written] Still nothing on disk changed. This turn is "
                    "constrained: the only output accepted is a tool call. Make the "
                    "change you showed.")
                if interactive:
                    print_info("(nothing written: forcing a tool call via constrained sampling)")
                self._emit("info", text=(
                    "the change was shown again instead of made - forcing a tool "
                    "call via constrained sampling"))
                return (False, "")
            if st.code_nudged or escalated or not turns_left:
                st.change_owed = True
                return ""
            st.code_nudged = True
            st.nocall_response = response
            if _has_file_code_block(response):
                self._audit.notice("code_not_written",
                                   "reply carried code but nothing was written")
                prompt = ("[code not written] Your reply contains code, but no file "
                          "was written or edited in this task, so nothing on disk "
                          "changed. If the code belongs in the project, write it now "
                          "with a tool call: write_file for a new file or a complete "
                          "rewrite, edit_file to change part of a file." + self.make_nothing_up())
                info = "the reply showed code but wrote no file - asking the agent to write it"
            else:
                self._audit.notice("change_not_made",
                                   "change request answered with nothing written")
                prompt = ("[nothing written] This request asks for a change to the "
                          "project, but nothing has been written in this task, so "
                          "nothing on disk changed. Make the change now with a tool "
                          "call: write_file for a new file or a complete rewrite, "
                          "edit_file to change part of a file." + self.make_nothing_up())
                info = "the request asked for a change and nothing was written - asking the agent to make it"
            self._add_assistant(response)
            self._add_user(prompt)
            if interactive:
                print_info("(nothing written: asking the agent to make the change)")
            self._emit("info", text=info)
            return (False, "")
        announced = _announced_step(response)
        if st.announce_nudged and not announced and (
                not response.strip() or _RE_NO_TOOL_NEEDED.fullmatch(response.strip())):
            # A reply with nothing in it after the nudge leaves the announced
            # step untaken.
            announced = st.announced_step
        if announced and self._used_tools_this_task(st):
            if not st.announce_nudged and turns_left:
                st.announce_nudged = True
                st.announced_step = announced
                st.nocall_response = response
                why = (f'Your reply ends with "{announced}", but it made no tool '
                       "call, so that step did not happen.")
                self._audit.notice("announced_step_not_taken", why)
                self._add_assistant(response)
                self._add_user(
                    f"[unfinished] {why} Do it now with a tool call. If the task "
                    "is already complete, give your final summary without "
                    "announcing further steps.")
                if interactive:
                    print_info("(unfinished: asking the agent to take the step it announced)")
                self._emit("info", text=(
                    "the reply announced a next step without taking it - asking "
                    "the agent to take it"))
                return (False, "")
            if st.announce_nudged:
                return (f'\n\n[not finished: the run ended on "{announced}" and '
                        "that step was never taken]")
        return ""

    def _job_hint(self, response: str, st) -> str:
        """What the agent is told once when it answers with *response* although the regular work asked
        for has no job (``schedules.after_answer``), or ""."""
        schedules = getattr(self, "schedules", None)
        hint = schedules.after_answer(response, _asks_a_question(response)) if schedules is not None else ""
        if hint:
            st.job_asked = True
            if not _RE_NO_TOOL_NEEDED.fullmatch(response.strip()):
                st.nocall_response = response
            self._audit.notice("not_scheduled", "regular work was asked for and no job is set up")
        return hint or ""

    def _change_still_owed(self, request: str, st) -> bool:
        """True when *request* tells the agent to change the project (an
        imperative with a change verb), the session can write files and is not
        in plan mode, and nothing that can write has run this task: no write
        the tracker saw, no unverified changed file, no patch-mode capture, no
        call :func:`_may_write_files` counts as a possible write, no dry-run
        session (its writes are shown, never made), nothing the run needed and may not do
        (rights.py), no call the user refused
        at an approval prompt (their answer stands) and no scheduled job set up
        whose task names every file the request names (it does the work at its times)."""
        if self.plan_mode:
            return False
        if not {"write_file", "edit_file", "patch_file"} - self.disabled_tools:
            return False
        if not (demands_action(request) and asks_for_change(request)):
            return False
        return not (self._write_total() > st.writes_at_start or self.patch_mode
                    or self.dry_run or st.possible_write
                    or bool(self._unverified_writes)
                    or self._user_declines > st.declines_at_start
                    or bool(self._refused_rights())
                    or self.restricted is True and self._orders_what_it_may_not(request)
                    or self._scheduled_instead(request, st))

    def _jobs_set_up(self) -> list:
        """The tasks of the scheduled jobs this session set up."""
        schedules = getattr(self, "schedules", None)
        return schedules.set_up if schedules is not None else []

    def _scheduled_instead(self, request: str, st) -> bool:
        """True when a scheduled job set up in this task covers *request*."""
        tasks = self._jobs_set_up()[getattr(st, "jobs_at_start", 0):]
        return bool(tasks) and _file_names(request) <= _file_names(" ".join(tasks))

    def _tool_demanded(self, request: str, st) -> bool:
        """True when *request* names an available tool or tells the agent to
        run something, and no tool has run this task: only a tool call answers
        it, so the ``[no tool needed]`` escape does not."""
        if self._used_tools_this_task(st) or not demands_action(request):
            return False
        return orders_a_tool(request, set(_agent.TOOL_REGISTRY) - self.hidden_tools)

    def _tool_as_command(self, text: str, request: str, st, tool_names: set) -> bool:
        """True, for a reply with no call, when *request* asks for an action and
        *text* ends where a JSON or tool-call block opens
        (``ends_in_call_opener``), or writes a tool as a command in a code
        block (``names_a_tool_as_command``) while what the request asks for is
        still owed: a change nothing has written yet (``_change_still_owed``),
        or a tool run while no tool has run (``_tool_demanded``). Once that work
        is done, such a block is a call shown to the user, as an answer that
        tells them how to check or stop a job does, and not an attempt to call."""
        if not demands_action(request):
            return False
        if ends_in_call_opener(text):
            return True
        return (names_a_tool_as_command(text, tool_names)
                and (self._change_still_owed(request, st)
                     or self._tool_demanded(request, st)))

    def _plan_owed(self, request: str, response: str, st) -> bool:
        """True in plan mode when the request asks for a change, the plan was
        never submitted with exit_plan_mode, and the reply is not a question."""
        return (self.plan_mode and "exit_plan_mode" not in self.disabled_tools
                and not st.plan_submitted
                and demands_action(request) and asks_for_change(request)
                and not _asks_a_question(response))

    def _plan_not_submitted(self, response, interactive, st):
        """A reply with no tool call in plan mode is not a plan the user can
        approve: ask for exit_plan_mode twice (the second turn constrained to a
        tool call where the backend can), then end the run as not finished."""
        if st.plan_nudges < 2 and self._task_turns_left():
            st.plan_nudges += 1
            self._audit.notice("plan_not_submitted",
                               "plan mode reply without exit_plan_mode")
            self._add_assistant(response)
            self._add_user(
                "[plan not submitted] You are in plan mode and this request asks "
                "for a change. A plan written as a reply never reaches the user's "
                "approval prompt, so nothing can go ahead. Call exit_plan_mode "
                "now with the whole plan as markdown in its plan argument "
                "(read-only tools first if you still need to look). If you need "
                "an answer from the user first, ask one short question instead.")
            if st.plan_nudges == 2:
                self._arm_forced_call()
            if interactive:
                print_info("(plan mode: asking the agent to submit the plan)")
            self._emit("info", text=(
                "plan mode: the reply was not submitted with exit_plan_mode - "
                "asking the agent to submit it"))
            return (False, "")
        self._break_off("the plan was never submitted")
        self._emit("info", text="plan mode: the plan was never submitted")
        notice = ("\n\n[not finished: plan mode needs the plan submitted with "
                  "exit_plan_mode, and it never was, so you were not asked to approve "
                  "it]")
        self._add_assistant(*_with_notices(response, notice))
        return (True, response + notice + self._grounding_footer())

    def _used_tools_this_task(self, st) -> bool:
        """Has the model demonstrated, THIS TASK, that it can drive a tool?

        Three independent pieces of evidence, any one of which settles it. Only
        the first is about parsing; the other two are about what the harness
        actually recorded happening, which is the same grounding rule
        _grounding_footer follows - never the model's own account of itself.

        Both artifact checks are needed, and neither subsumes the other: a
        write is recorded in _unverified_writes the moment it lands, while
        _write_total() is the cumulative counter, snapshotted at task start so
        an EARLIER task's writes in a long REPL session cannot be mistaken for
        this one's. A task that has written something is self-evidently not a
        task in which the model refuses to act, and escalating at it would
        nag a model that is working."""
        return bool(st.tool_calls_made
                    or self._unverified_writes
                    or self._write_total() > st.writes_at_start)

    def _escalate_no_tool_attempt(self, response, interactive, st):
        """Escalate a turn that produced NO tool call and no attempt at one, on a
        request that needs a tool.

        Returns None to fall through to the remaining gates, or the same
        ``(should_break, final_response)`` pair the caller propagates.

        THE POINT IS TO MAKE THE CALL HAPPEN, NOT TO REPORT THAT IT DID NOT.
        Reporting already existed (_grounding_footer's "no files changed") and
        it left the user with a model that never touched a tool across six
        turns. The rungs, in order:

          1. Re-prompt with the exact format block - the same treatment the
             MALFORMED case has always had, triggered by ABSENCE instead. Some
             models simply never saw the wrapper in a prompt this long and
             produce a correct call the moment it is shown to them again.
          2. Re-run the turn with the tool-call grammar bound from the FIRST
             token (see context.can_force_tool_calls). At this point the
             sampler cannot emit anything except an optional reasoning block
             and a structurally valid call, so the model's willingness stops
             being the deciding factor.
          3. Only once forcing has actually been tried and still failed - or is
             genuinely unavailable on this backend - tell the user. That
             message is a report of FAILED ENFORCEMENT, never a suggestion to
             pick a different model: which model to run is the user's choice
             and this code's job is to make their choice work.

        Rung 1 offers an explicit way out: a reply that begins with
        "[no tool needed]" is accepted as the answer (handled by the caller,
        which strips the marker). Only an imperative request
        (:func:`demands_action`) climbs past rung 1 or is reported as failed
        enforcement. A short plain-text question from the model stands as the
        answer.

        Deliberately NOT gated on the response's wording. Every phrasing-based
        check inherits the unreliability of the self-report it is reading (see
        _grounding_footer); "did the harness parse a call" is an observable
        fact about this turn and "does the request need one" is a fact about
        the user's own text, so neither can be talked past."""
        if self._used_tools_this_task(st):
            return None                      # this model calls tools fine
        request = getattr(self, "_last_user_request", "") or ""
        if not implies_action(request):
            return None                      # a question, not an action
        demanded = demands_action(request)
        if _asks_a_question(response):
            return None                      # a clarifying question is the answer
        if not self._task_turns_left():
            return None                      # no turns left to escalate into
        if st.nocall_escalation >= _MAX_NOCALL_ESCALATIONS:
            return None                      # ladder exhausted; caller reports below
        if st.nocall_escalation >= 1 and not demanded:
            return None                      # rung 1 allowed a prose answer; accept it

        st.nocall_escalation += 1
        rung = st.nocall_escalation

        if rung == 1:
            self._audit.notice(
                "no_tool_call",
                "model produced no tool call and no attempt on an action request "
                "- re-prompting with the tool-call format")
            st.nocall_response = response
            self._add_assistant(response)
            self._add_user(
                "[no tool call] That request needs you to USE a tool - I run the "
                "tools on this machine for you, and nothing was run or written, "
                "so the task is not done. Do not describe the steps, do not hand "
                "back a script for me to run: emit the call itself, in EXACTLY "
                "this format:\n"
                + self.tool_format.placeholder(filled=True) + "\n"
                "Use one of the available tools by its exact name, with "
                + _args_phrase(self.tool_format)
                + ". Emit one call now and I will run it and give you the "
                "result."
                + ("" if (self._change_still_owed(request, st)
                            or self._tool_demanded(request, st)) else
                   ' If this genuinely needs no tool at all, begin your reply '
                   'with "[no tool needed]" and answer in plain text, and I will '
                   "accept that as your answer.")
                + self.make_nothing_up()
            )
            if interactive:
                print_info("(no tool call: re-prompting with the tool-call format)")
            self._emit("info", text=(
                "the model answered without using a tool - asking it again "
                "with the tool-call format"))
            return (False, "")

        # Rung 2: force it at the sampler.
        if not self.can_force_tool_calls():
            self._audit.notice(
                "no_tool_call",
                "re-prompt did not produce a tool call and grammar forcing is "
                "unavailable on this backend/config")
            return None                      # caller's own branch reports it
        self._arm_forced_call()
        self._audit.notice(
            "no_tool_call",
            "re-prompt did not produce a tool call - re-running the turn with "
            "the tool-call grammar bound from the first token")
        self._add_assistant(response)
        self._add_user(
            "[no tool call] Still nothing was run. This turn is constrained: "
            "the only output accepted is a tool call. Think first if you need "
            "to, then emit the call."
        )
        if interactive:
            print_info("(no tool call: forcing a tool call via constrained sampling)")
        self._emit("info", text=(
            "the model still did not use a tool - forcing a tool call via "
            "constrained sampling"))
        return (False, "")

    def _note_work(self, st, used: list, segments: list) -> None:
        """Note in *st* what a reply with the calls *used* did: whether one may have changed
        files or did something else, and whether words beside them said more than the
        next step. *segments* are the texts and calls of the reply."""
        st.possible_write = st.possible_write or any(_may_write_files(c, self.cwd) for c in used)
        st.acted = st.acted or st.possible_write or any(c.name in _DOES for c in used)
        prose = strip_think(self._without_lone_reasoning("".join(p for p in segments if isinstance(p, str))))
        st.spoke = st.spoke or bool(prose.replace(_announced_step(prose), "").strip(" \n*_>#-"))

    def _break_off(self, reason: str) -> None:
        """The run stops before its end for *reason*; the first reason stays."""
        self._broke_off = self._broke_off or reason
        self._last_run_ok = False

    def _settle_end(self, text: str, st) -> str:
        """Decide how the run ended (``run_end.decide``), once, and return *text*
        with the notes that say so and what is still open. A second call returns *text* as it is."""
        if self._run_end is None:
            self._run_end = decide(self._run_facts(st))
            self._last_run_ok = self._run_end.ok
            notes = self._run_end.notes()
            # What changed while a check ran was said when it happened.
            rest = replace(self._run_end, facts=replace(self._run_end.facts, by_check=())).notes()
            if rest and not self._run_end.ok:
                self._emit("info", text=rest.strip(), **({} if self.parent else {"code": "run_end"}))
                self._audit.notice("run_end", notes.strip())
            left = [self._review_partial, *self._hook_objections.still_open()]
            if self.parent is None:
                self._look_at_list()
                if gone := self._gone_asks & self.kept_asks:
                    from ..demands import kept_note
                    left.append(kept_note(gone))
                    if not self.restricted:
                        self._emit("info", code="asks_kept", text=left[-1], names=sorted(self.kept_asks))
            text += notes + "".join(f"\n\n[{line}]" for line in left if line)
        return text

    def goal_met(self, response: str, command: str) -> str:
        """The *command* that decides this run (``--until``) ended well: the run is
        finished, whatever else the record holds. Returns *response* with the notes of that
        end, without the failures that *command* had and has no more."""
        old = self._run_end or RunEnd(FINISHED, Facts())
        facts = old.facts
        if self._session_tests.ended_well(command):
            still = tuple(red.label() for red in self._session_tests.open_reds())
            facts = replace(facts, red=tuple(red for red in facts.red if red.startswith(still)), not_tested="")
        self._run_end = RunEnd(FINISHED, facts)
        if old.notes():
            response = response.replace(old.notes(), self._run_end.notes())
        self._last_run_ok = True
        return response

    def goal_failed(self, command, outcome) -> None:
        """Take the run of the *command* that decides this run (``--until``), which failed, into its tests before the next round."""
        self._note_check_run(command, outcome, self._session_tests.now or self._session_tests.look())

    def goal_missed(self, response: str, said: str, tests: bool) -> str:
        """The command that decides this run (``--until``) did not end well: *said*
        names it and how it ended, *tests* says whether it ran tests and they failed.
        Returns *response* with the notes about the end replaced by that. A stopped
        run stays stopped and its *response* as it is."""
        old = self._run_end or RunEnd(FINISHED, Facts())
        if self._user_stopped:
            return response
        red = Said(said, tests=[said], old=False, stale=False)
        kept = {"left": old.facts.left, "by_check": old.facts.by_check}
        self._run_end = decide(Facts(red=old.facts.red or (red,), **kept) if tests else Facts(broke_off=said, **kept))
        self._last_run_ok = self._run_end.ok
        if old.notes():
            response = response.replace(old.notes(), "")
        notes = self._run_end.notes()
        if said in notes or tests:
            return response + notes
        return response + (notes.replace("not finished: ", f"not finished: {said}; ", 1) if "[not finished: " in notes
                           else f"\n\n[not finished: {said}]{notes}")

    def _run_facts(self, st) -> Facts:
        """What the run recorded, for ``run_end.decide``."""
        from ..change_tests import of_the_change
        from ..session_tests import cut_short
        tests = self._session_tests
        if tests.start is not None or tests.runs:
            tests.look()
        changed, red = tests.changed(), []
        denied = dict.fromkeys(
            name for name, key, reason in self._denied_unconfirmed
            if reason != NO_RIGHT and not (reason == "lenient" and getattr(st, "quoted_calls", False))
            and not (denied_test(name, key, self.cwd) and (changed or st.possible_write)))
        for run in tests.open_reds():
            said, tested = run.label(), run.names or run.failing
            old = bool(tested and tested <= tests.failed_before and any(map(tests.is_code, changed)))
            stale = bool(tests.moved(run.ended))
            if old:
                said += " (was already failing before this task)"
            if stale:
                said += (", last seen failing in an earlier run" if run.ended is None
                         else ", last seen failing before the last change")
                said += f"; not run again: {run.why}" if run.why else ""
            elif attempts := getattr(st, "fix_attempts", 0):
                said += f", after {attempts} attempt{'s' if attempts != 1 else ''} to fix it"
            red.append(Said(said, tests=sorted(run.names) or [run.label()], old=old, stale=stale))
        passed, cut = tests.passes(), cut_short(tests.last_run)
        chosen = of_the_change(tests) if passed else None
        left_out, unsure = tests.not_run() if chosen or passed and self._every_test else ([], [])
        # Whether a command of the person's own, which is no known test run, ran the others too is not known.
        others = 0 if self._last_verify_state == "passed" and self._own_words_check() else len(left_out)
        if tests.fixing and tests.cut and not cut:
            what = ", ".join(sorted(tests.cut.files)) or tests.cut.command()
            cut = f"{what}, {cut_short((tests.cut.state, tests.cut.text))}"
        # A new file that no write tool wrote may be left behind by a build.
        by_check, taken = tuple(self._changed_by_checks[self._checks_counted_from:]), [f for f in tests.taken() if f not in tests.deleted()]
        of_checks = {file for *_, files in by_check for file in files}
        delivered = bool(self._files_changed_this_task(st) or any(f in (tests.start or {}) and f not in of_checks for f in changed))
        answer, request = getattr(st, "answer", ""), self._last_user_request or ""
        asks = _is_question(request.rstrip(" ?!\n")) and not demands_action(request)
        acted = bool(answer and ((st.acted or st.plan_submitted or tests.last_run) and not asks
                                 or answer == "empty" and st.spoke))
        left = [p for p in self._open_edits() if p.sure and p.key not in self._not_needed]
        later = tests.moved(st.checked_at, code=True) if (not_built := getattr(st, "not_built", "")) else []
        written = [f["path"] for f in self._files_changed_this_task(st)]
        return Facts(self._broke_off, self._user_stopped, ", ".join(denied),
                     tuple(dict.fromkeys(red)),
                     tuple(sorted(tests.deleted() - set(self.created_and_deleted_files()) - tests.thrown_away())),
                     cut,
                     getattr(st, "change_owed", False) and self._change_still_owed(
                         self._last_user_request or "", st),
                     passed, "" if passed else self._why_not_tested(changed),
                     tuple(f for f in tests.weakened() if (self.cwd / f).is_file() and f not in taken), tuple(taken),
                     tuple(f for f in self._never_written() if Place(f).key not in self._not_needed),
                     answer, delivered, acted,
                     in_short(left), any(map(self._was_asked, left)), unnamed=tests.unnamed,
                     of_change=chosen.files if chosen and left_out else (), others=others,
                     every=len(tests._own_tests()) if self._every_test and passed and not (left_out or unsure) else 0,
                     halted=self._every_test and self._user_stopped, touched=tests.touched(),
                     named=in_short([p for p in self._old_names(NAMES).places if p.key not in self._not_needed]),
                     no_job=self.schedules.missing() if getattr(st, "job_asked", False) and not st.nocall_declined else "",
                     by_check=by_check, barred=self.barred(request, changed, written, bool(denied)),
                     unneeded=tuple(self.schedules.leftovers(self)) if self.schedules else (),
                     not_built="" if later else not_built, not_checked=(*getattr(st, "not_checked", ()), *(
                         [f"{' and '.join(st.built_by)} did not check the last changes in {', '.join(later[:3])}, and before them the code did not compile"] if later else ())))

    def _why_not_tested(self, changed: list[str]) -> str:
        """Why the tests are not known to pass, "" when none of the *changed* files
        is code or the session's check passed and is no test run."""
        tests = self._session_tests
        if again := tests.not_again():
            return again
        if not tests.needs_run():
            known = self._verify_unproven or self.says_no() or (reason("checks") if self._checks_refused else "")
            return known if self._last_verify_state == "inconclusive" else ""
        if no := self.says_no():
            return no
        last = tests.last_run[0] if tests.last_run else ""
        if not last and self._last_verify_state == "passed" and not self._verify_unproven:
            return ""
        if not last and (self._root_agent()._refused_tests or any(
                denied_test(name, key, self.cwd) for name, key, _r in self._denied_unconfirmed)):
            return reason("denied")
        if not last and self._checks_refused:
            return reason("checks")
        if last and not tests.whole:
            return reason("large")
        later = tests.moved(tests.last_began, code=True) if last == "passed" else []
        if self.wants_no_tests() and not last:
            return reason("off")
        if later == ["?"]:
            return reason("unknown change")
        unclear = [reason(why, command[:60]) for command, why in tests.unclear.items()]
        own = [f"{file} ({why})" for file, why in ((tests.result or {}).get("why") or {}).items()]
        return (self._verify_unproven or (unclear[-1] if unclear else self._tests_not_begun)
                or (reason("missing", *gone) if last == "passed" and tests.unproven and (gone := (tests.result or {}).get("missing")) else "")
                or (reason("unread") if last == "unknown" else "")
                or (reason("changed", *later) if later else "")
                or (reason("uncovered", *tests.uncovered) if tests.uncovered else "")
                or (reason("own run", *own) if own else "")
                or (reason("partial", *tests.unproven) if last else "") or reason("late"))

    def _repeat_test_run(self, run, interactive: bool) -> None:
        """Run the test run *run* again as the tool call it was, through the gate of
        every call of the model (``_execute_tool``). It is not run when it is more
        than a test run, took longer than ``_REPEAT_MAX_S`` seconds or was refused in
        this task; ``run.why`` then says so. A call nobody could allow is no denied
        call of the model."""
        from ..testcalls import only_tests
        everything = {"tests": "all"} if run.tool == "run_tests" and not run.args.get("tests") else {}
        tests, call = self._session_tests, ToolCall(run.tool, {**run.args, **everything}, "", 0, 0)
        refused = self._root_agent()._refused_tests
        if run.took > _REPEAT_MAX_S:
            run.why = f"it takes {round(run.took / 60)} minutes"
        elif run.tool != "run_tests" and not only_tests(str(run.args.get("command")), self.cwd):
            run.why = "its command does more than run tests"
        elif self.says_no() or project_checks.declined(self):
            run.why = "you said no to running it"
        else:
            run.why = refused.get(_test_key(call), "") or refused.get(_test_key(ToolCall(run.tool, dict(run.args), "", 0, 0)), "")
        if run.why:
            return
        said = f"running the {'failed ' if run.state == 'failed' else ''}tests again: {run.command()}"
        self._emit("info", text=said, code="tests_again", command=run.command())
        if interactive:
            print_info(f"({said})")
        denied = len(self._denied_unconfirmed)
        self._execute_tool(call, interactive)
        if len(self._denied_unconfirmed) > denied:
            run.why = "nobody could allow it"
            del self._denied_unconfirmed[denied:]
        elif _test_key(call) in refused:
            run.why = refused[_test_key(call)]
        elif tests.runs.get(run.key) is run and not self.stop_pending:
            run.why = "it gave no result that could be read"
        if tests.last_run and tests.last_run[0] == "passed":
            self._writes_were_tested()
        if self.stop_pending:
            self._stop_requested = False
            self._break_off("stopped by the user")
            self._user_stopped = True

    def _grounding_footer(self) -> str:
        """A factual line grounding the final answer in the session's own
        record, appended UNCONDITIONALLY - never gated on what the response
        text itself claims.

        Built from the facts loop.py already tracks for the self-verify nudge
        and the exit-code oracle (changed_files(), _last_verify_state), never
        from the response text, so it cannot be gamed by phrasing: it reports
        only what the harness recorded.
        """
        changed = self._written_files()
        if changed:
            names = ", ".join(sorted(f["path"] for f in changed))
            parts = [f"{len(changed)} file(s) changed: {names}"]
        else:
            parts = []
        by_commands = self._changed_by_commands({f["path"] for f in self._written_files(keep_gone=True)})
        if by_commands:
            shown = ", ".join(by_commands[:_MAX_RECORD_PATHS])
            more = len(by_commands) - _MAX_RECORD_PATHS
            parts.append(f"{len(by_commands)} file(s) changed while commands ran: {shown}"
                         + (f" and {more} more" if more > 0 else ""))
        if self._unrecorded:
            parts.append(f"{len(self._unrecorded)} command(s) ran whose file "
                         "changes are not recorded")
        if not parts:
            parts = ["no files changed"]
        captured = sorted(f["path"] for f in self._written_files(captured=True))
        if captured:
            parts.append(f"{len(captured)} file(s) captured as a diff, not written: "
                         f"{', '.join(captured)}")
        if self._files_read:
            parts.append(f"{len(self._files_read)} file(s) read")
        created = sorted(f["path"] for f in changed if f["created"])
        if created:
            parts.append(f"{len(created)} file(s) created: {', '.join(created)}")
        gone = self.created_and_deleted_files()
        if gone:
            parts.append(f"created and deleted again: {', '.join(gone)}")
        if unneeded := self.schedules.leftovers(self) if self.schedules else []:
            parts.append(f"not needed by the job: {', '.join(unneeded)}")
        if self._last_test_run or self._session_tests.unclear:
            parts.append(f"last test run: {self._last_run_said()}")
        parts += self._session_tests_record()
        verify_reported = self.verify_cmd is not None and self._last_verify_state
        untested = self.untested_files()
        if untested:
            parts.append("not tested since they were last changed: "
                         + ", ".join(untested[:_MAX_RECORD_PATHS])
                         + (f" and {len(untested) - _MAX_RECORD_PATHS} more"
                            if len(untested) > _MAX_RECORD_PATHS else ""))
        if verify_reported:
            parts.append(f"verify: {self._last_verify_state}")
        jobs = self._running_job_labels()
        if jobs:
            parts.append(f"{len(jobs)} background job(s) still running: "
                         f"{', '.join(jobs)}")
        return "\n\n[session record: " + "; ".join(parts) + "]"

    def _last_run_said(self) -> str:
        """The newest test run in one short phrase, "" when there was none."""
        unclear = list(self._session_tests.unclear)
        said = f"unknown (`{unclear[-1][:60]}`)" if unclear else describe_test_run(self._last_test_run) if self._last_test_run else ""
        return NONE_FAILED if said == "passed" and self._session_tests.newest_unnamed() else said

    def _session_tests_record(self) -> list[str]:
        """The session-record entries for the run's own tests: the result of the
        pre-done run and the assertions a failing test lost."""
        tests = self._session_tests
        parts = []
        result = tests.result
        if result is not None:
            names = ", ".join(result["files"])
            if result["state"] == "passed":
                parts.append(f"session tests ran and none failed: {names}" if result.get("unnamed") else f"session tests passed: {names}")
            elif result["state"] == "failed":
                parts.append(f"session tests FAILED: {names}")
            elif result["state"] == "unfinished":
                parts.append(f"session tests did not finish (stopped by the tool, "
                             f"no verdict): {names}")
            elif not result["unrun"]:
                parts.append(f"session tests not run: {names}")
            if result["unrun"]:
                why = result.get("why", {})
                parts.append("not known to pass: " + ", ".join(
                    f"{file} ({why[file]})" if why.get(file) else file for file in result["unrun"]))
        if tests.uncovered:
            parts.append("no test found for: " + ", ".join(tests.uncovered))
        own = tests.thrown_away()
        for rel, removed in tests.weakened().items():
            there, n = (self.cwd / rel).is_file(), tests.failures.get(rel, 0)
            count = f" ({n} test{'s'[:n != 1]})" if n else ""
            if there or rel in tests.deleted():
                parts.append(f"{rel} was made in this task, failed{count} and is no longer there" if rel in own else
                             f"{changed_after_failing([rel]) if there else rel + ' failed'}{count}{'' if there else ' and is no longer there'}: {'; '.join(removed[:3])}")
        return parts

    def untested_files(self) -> list[str]:
        """The code files changed since the last test run that still exist,
        sorted; empty once the project's verify command has reported a state
        for them."""
        if (self.verify_cmd is not None and self._last_verify_state
                and not self._verify_unproven):
            return []
        return sorted(p for p in self._unverified_writes | self._checked_untested
                      if (self.cwd / p).exists())

    def _changed_by_commands(self, known: set) -> list[str]:
        """Paths that changed while a shell command of this session ran (``_look_at_files``),
        without the *known* ones the write tools recorded and without caches. Where the last look
        told nothing, with those that are new in ``git status`` since the first command."""
        if self._shell_baseline_captured and self._files_seen is not None:
            self._look_at_files()
        names = {*self._by_commands}
        if self._files_seen is None and self._shell_baseline_captured and self._git_baseline is not None:
            names |= set(self._git_status_map() or ()) - self._git_baseline
        found = []
        for path in sorted(names):
            if path not in self._by_commands and any(part in _CACHE_DIRS for part in path.split("/")):
                continue
            if path in known or (path.endswith("/")
                                 and any(k.startswith(path) for k in known)):
                continue
            found.append(path)
        return found

    def _has_shell_jobs(self) -> bool:
        """Whether this run started a background shell job, here or on the
        localm server that holds its jobs."""
        try:
            from ..background import get_registry
            if any(st.get("kind") == "shell"
                   for st in get_registry().list_status(owner=self.job_owner)):
                return True
        except Exception:
            return False
        holds = getattr(getattr(self, "job_host", None), "holds", None)
        return bool(callable(holds) and holds(self.job_owner))

    def _running_job_labels(self) -> list[str]:
        """``id (label)`` of each background sub-agent of this agent that is
        still running, and ``id (command, url, lifetime)`` of each running
        shell job (jobs_run.record_entries). Empty when nothing can be read."""
        out = []
        try:
            from ..background import get_registry
            out = [f"{st['id']} ({str(st.get('label') or '')[:60]})"
                   for st in get_registry().list_status(kind="agent",
                                                        owner=self.job_owner)
                   if st.get("state") == "running"]
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("running background sub-agents not listed: %r", e)   # The record then omits them; nothing else depends on it.
        if self._has_shell_jobs():
            from ..jobs_run import record_entries
            out += record_entries(self)
        return out

    def _written_files(self, captured: bool = False,
                       keep_gone: bool = False) -> list[dict]:
        """changed_files() entries this session wrote, or with *captured* the
        ones patch mode only captured a diff for. Files created and deleted
        again are left out unless *keep_gone*."""
        found = [f for f in self.changed_files() if bool(f.get("captured")) == captured]
        return found if keep_gone else drop_created_and_deleted(found)

    def _files_changed_this_task(self, st, keep_gone: bool = False) -> list[dict]:
        """changed_files() entries written since this task started."""
        before = getattr(st, "files_at_start", None) or {}
        return [f for f in self._written_files(keep_gone=keep_gone)
                if f.get("writes", 0) > before.get(f.get("path"), 0)]

    def _note_sensitive_printed(self, message: str) -> None:
        """Remember a sensitive-files notice the console showed, so the close
        step does not print the same text again."""
        self.__dict__.setdefault("_sensitive_shown", set()).add(message.strip())

    def _sensitive_changes_notice(self, files: list[dict] | None = None) -> str:
        """A footer noting files a passing check cannot vouch for on its own
        (a rewritten test, a loosened CI/lint gate), or ``""`` when none.

        This used to be console-only (runner.py's ``warn_sensitive_changes``,
        reached only via ``finish_agent``), so a GUI session - whose
        ``CoderSession.close()`` never calls ``finish_agent`` at all - and an
        MCP ``run_coder_task`` call - whose caller sees only the returned
        response text, with every console print swallowed - never saw it.
        Folding it into the final answer itself, the same way
        ``_grounding_footer`` does, reaches every surface by construction
        instead of by remembering to wire up each one separately.
        """
        message = self._sensitive_changes_message(files)
        if not message:
            return ""
        self._emit("info", text=message)
        return "\n\n" + message

    def _sensitive_changes_message(self, files: list[dict] | None = None) -> str:
        """The sensitive-files warning text for *files* (this session's written
        files by default), or ``""`` when none or when it cannot be built."""
        try:
            from ..review_guard import classify_sensitive_changes, render_warning
            return render_warning(classify_sensitive_changes(
                self._written_files() if files is None else files))
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("sensitive-changes notice skipped: %r", e)   # See test_classify_sensitive_changes_tolerates_malformed_entries.
            return ""

    def _run_pre_done_review(self, diff: str) -> str:
        """Run the pre-done review over *diff* and return the feedback to feed
        back (``""`` when the answer stands).

        Fail-OPEN: a reviewer that crashes or emits garbage never blocks the
        agent. It is not silent either - ``ReviewResult.ok=False`` is surfaced as
        a warning plus an audit entry, distinct from an approval, so the user
        knows the diff went out unchecked. Visibility only; control flow is the
        same in both cases.

        A diff over the reviewer's size cap is truncated before it is sent -
        the reviewer then only ever saw part of the change, so its verdict
        (approved OR blocking) is surfaced with that caveat too, the same way
        as a failed review: printed, emitted, and recorded in the audit trail.
        """
        print_warning = _agent.print_warning  # live: honour a patched agent.print_warning
        sensitive_note = ""
        try:
            from ..review_guard import classify_sensitive_changes, render_reviewer_note
            sensitive_note = render_reviewer_note(
                classify_sensitive_changes(self._written_files()))
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("sensitive-changes reviewer note skipped: %r", e)   # See test_classify_sensitive_changes_tolerates_malformed_entries.
        if getattr(self, "_interactive", False):
            with ActivitySpinner("Running pre-done code review..."):
                result = self._reviewer.review(diff, self._review_task, sensitive_note=sensitive_note)
        else:
            result = self._reviewer.review(diff, self._review_task, sensitive_note=sensitive_note)
        warning = self._reviewer.failure_warning(result)
        if warning:
            print_warning(warning)
            self._emit("info", text=warning)
            self._audit.notice("review_failed", warning)
        partial = self._reviewer.partial_warning(result)
        self._review_partial = partial
        if partial:
            print_warning(partial)
            self._emit("info", text=partial)
            self._audit.notice("review_partial", partial)
        return self._reviewer.feedback_for(result)

    def _write_total(self) -> int:
        """Total file writes recorded this session. Compared against a per-task
        snapshot so the verify gate can tell "this task changed something" from
        "an earlier turn in this REPL session did"."""
        return sum(int(f.get("writes", 0)) for f in self._changed_files.values())

    def tests_at_end(self):
        """The choice for the tests at the end of a task (``which_tests.Choice``)."""
        from .. import which_tests
        return which_tests.Choice(which_tests.ALL, True) if self._every_test else which_tests.choice(self._root_agent().cwd, which_tests.AT_END)

    def _of_the_change(self):
        """``change_tests.of_the_change`` for the files as they are now, looked at again after each write and command."""
        from ..change_tests import of_the_change
        tests, done = self._session_tests, (self._work_done(), id(self._session_tests.start))
        if tests.start is None:
            return None
        if self.__dict__.get("_change_seen", (None,))[0] != done:
            tests.look()
            self._change_seen = done, of_the_change(tests)
        return self._change_seen[1]

    def wants_no_tests(self) -> bool:
        """Whether the person chose that no tests run at the end of a task and set no command of their own."""
        return self.tests_at_end().value == "none" and self.check_at_end() is None

    def _own_words_check(self) -> bool:
        """Whether the session's check is a command of the person's own that is no known test run."""
        from ..testcalls import runner_call
        from ..verify import command_text
        return self.verify_cmd is not None and not self.check_was_found() and runner_call(command_text(self.verify_cmd)) is None

    def check_was_found(self) -> bool:
        """Whether LocaLM found the session's check command itself: nobody typed it or set it in a config."""
        from ..verify import FoundCommand
        command = self.verify_cmd
        return not project_checks.set_by_person(self, command) and (not isinstance(command, str) or isinstance(command, FoundCommand))

    def check_at_end(self):
        """The command LocaLM runs before a task ends, None when it runs none or the tests of the changed files in its place.
        One the person typed or set always runs. For one LocaLM found the choice of the person holds (``tests_at_end``); with
        "all" it is looked for in a single task too."""
        from .. import which_tests
        from ..verify import detect_verify_command
        command = self.verify_cmd
        if command is not None and not self.check_was_found():
            return command
        value = self.tests_at_end().value
        if value == which_tests.ALL and command is None and not (
                self.verify_off or self.restricted or self.goal_running is not None):
            now = self.cwd, self._work_done()
            if self.__dict__.get("_found_for_all", (None, None))[0] != now:
                self._found_for_all = now, detect_verify_command(self.cwd, self.language_context)
            return self._found_for_all[1]
        if command is None or value == which_tests.NONE:
            return None
        return command if value == which_tests.ALL or self._of_the_change() is None else None

    def _check_next(self, st) -> str:
        """What ``_run_verify_gate`` does when the answer ends now: "due" the project's check is
        owed, "failed" or "unchanged" nothing was written since it failed, or since it passed or
        the task began, "" it does not run in this task any more."""
        if st is None or st.verify_settled or self.plan_mode or self.check_at_end() is None:
            return ""
        if self._write_total() <= st.verify_checked_at:
            return "" if self.patch_mode else "unchanged"
        return "failed" if getattr(st, "asked_at", None) == self._work_done() else "due"

    def _own_check_next(self, brief: bool) -> str:
        """What is certain about the command LocaLM runs or asks about itself after this answer:
        the goal's, else the project's check as ``_check_next`` and ``project_checks.stand`` tell
        the gate too. "" when nothing is. *brief* names only a command that runs."""
        from ..verify import command_text
        command, due, state = self.goal_running, "due", "yes"
        if command is None:
            command = self.check_at_end()
            due = "" if self.says_no() else self._check_next(getattr(self, "_run_state", None))
            state = project_checks.stand(self, "verify", command)[0] if due else ""
        if command is None:
            return ""
        then = "" if due == "due" else ", if you change a file first"
        if state == "yes":
            return f"LocaLM runs `{command_text(command)}` itself " + (
                f"at the end{then}." if brief else f"when you end your answer{then}.")
        if not brief and (state == "each" or state == "open" and self.parent is None and not self.checks_unanswered):
            return f"LocaLM asks the person about `{command_text(command)}` itself{then}."
        return ""

    def _run_verify_gate(self, response, interactive, st):
        """The harness-run exit-code oracle at the pre-done boundary.

        This is the same un-gameable check goal mode runs (``cli/goal.py``'s
        ``--until``), reaching the interactive REPL and the GUI, where the only
        finish gates were otherwise self-graded (the verify nudge) or advisory
        (the reviewer's diff opinion). The HARNESS runs the command and reads its
        exit code; the model's own claim of success is not consulted, so it
        cannot declare a premature one.

        Returns None to fall through to the remaining gates, or the
        ``(should_break, final_response)`` pair ``_handle_no_tool_calls`` returns.

        ``verify_cmd`` is set by the CLI's outer ``--until`` loop, an
        interactive/GUI session, or (tools/agents.py's ``_isolated_verify_cmd``)
        a worktree-isolated child - never more than one of these for the same
        Agent instance's own run, so the command is never executed twice per
        iteration. A parent that dispatches an isolated child and ALSO has its
        own verify_cmd runs two independent gates on two independent trees,
        which is by design, not a double-count of one."""
        due = self._check_next(st)
        if due == "failed":
            return self._end_failed_check(response, interactive, st)
        if due != "due":
            return None

        from .. import own_run, verify as _verify
        cmd = self.check_at_end()
        if cmd is None:
            return None
        label = _verify.command_text(cmd)
        refusal = self._verify_refusal(label, interactive)
        if refusal is not None:
            st.verify_settled = True
            self._last_verify_state = "inconclusive"
            self._report_not_checked(st, refusal, (
                f"verification not run: `{label}` runs code the project "
                f"controls and {refusal} - nothing was actually verified"))
            return None
        self._emit("info", text=f"verification: running `{label}`", code="check_running", command=label)
        began = self._session_tests.look()
        new = own_run.fetch_anew(self.cwd, [f["path"] for f in self._files_changed_this_task(st)], lambda rel: self._start_text_of(st, rel))
        if interactive:
            print_info(f"(verification: running `{label}`)")
            with ActivitySpinner(f"Verifying with `{label}`..."):
                outcome = _verify.run_verify(cmd, self.cwd, cancel=self._cancel_check, fetching=new)
        else:
            outcome = _verify.run_verify(cmd, self.cwd, cancel=self._cancel_check, fetching=new)
        if _verify.cancelled(outcome):
            self._stop_requested = False
            self._break_off("stopped by the user")
            self._user_stopped = True
            self._last_verify_state = "inconclusive"
            return self._finish_answer(response, interactive, st)
        code, output = outcome
        self._verify_unproven = ""
        # Whether the command STARTED is carried on the outcome, never inferred
        # from the exit code.
        did_not_start = _verify.launch_failed(outcome)
        inconclusive = _verify.is_inconclusive(cmd, code, did_not_start)
        tests = not inconclusive and self._note_check_run(cmd, outcome, began)

        if code == 0:
            # Passing is not terminal: anything written after this point is
            # checked again. Only the inconclusive and exhausted cases settle.
            st.verify_checked_at = self._write_total()
            # A real check just passed, so the self-verification nudge has
            # nothing left to ask for and its writes count as verified.
            st.verify_nudged = True
            state, why = _verify.unproven(cmd, code, output, self.cwd)
            if state:
                self._report_unproven(label, state, why)
                return None
            self._writes_were_tested()
            self._last_verify_state = "passed"
            self._emit("info", text=f"verification passed: `{label}` exited 0", code="check_passed", command=label)
            if interactive:
                print_success(f"Verification passed: `{label}` exited 0.")
            return None

        if inconclusive:
            missing = getattr(outcome, "why", "")
            self._verify_unproven = reason("own run", f"`{label}` ({missing})") if missing else reason(
                "command" if did_not_start else "none")
            # Not a pass and not a fixable failure: the check either could not
            # start or collected nothing, so settle instead of retrying, state
            # that nothing was verified, and record the third state.
            st.verify_settled = True
            self._last_verify_state = "inconclusive"
            msg = (f"verification inconclusive: `{label}` "
                   f"{missing or _verify.inconclusive_reason(cmd, code, did_not_start)} "
                   f"(exit {code}) - nothing was actually verified")
            self._emit("info", text=msg, code="check_nothing", command=label)
            _agent.print_warning(msg)
            return None

        if _verify.stopped(outcome):
            return self._check_without_answer(cmd, output, tests, response, interactive, st)

        from ..failure_report import failing_ids
        st.check_label, st.check_code = label, code
        st.check_silent = False
        st.check_failed = "" if tests else (
            f"\n\n[not finished: your check \"{label}\" fails (exit {code})]")
        if self._task_turns_left() and self._fix_rounds(st, "verify_rounds").ask_again(
                failing_ids(output)):
            st.verify_retries += 1
            st.asked_at, st.fix_attempts = self._work_done(), st.verify_retries
            self._add_gate_feedback(response, _verify.verify_feedback(cmd, code, output)
                                    + self._session_tests.old_failures_note())
            msg = (f"verification failed (exit {code}); asking for a fix "
                   f"(round {st.verify_retries})")
            self._emit("info", text=msg, code="check_failed", command=label, round=st.verify_retries)
            if interactive:
                _agent.print_warning(f"({msg})")
            return (False, "")

        return self._end_failed_check(response, interactive, st)

    def _check_without_answer(self, cmd, output, tests, response, interactive, st):
        """The session's check was stopped before it ended, which says nothing about
        the change: the model is told so once, and the check runs again when it then
        changes something. The second time, or with nothing changed, the run ends
        with that said."""
        from .. import verify as _verify
        label = _verify.command_text(cmd)
        why = f"did not finish: {_verify.STOPPED}"
        st.check_label, st.check_silent = label, True
        st.check_failed = "" if tests else f'\n\n[not finished: your check "{label}" {why}]'
        if getattr(st, "check_silence_told", False) or not self._task_turns_left():
            return self._end_failed_check(response, interactive, st)
        st.check_silence_told, st.asked_at = True, self._work_done()
        self._add_gate_feedback(response, _verify.stopped_feedback(cmd, output))
        msg = f"verification: `{label}` {why}; telling the agent that this is no failure"
        self._emit("info", text=msg, code="check_silent", command=label)
        if interactive:
            _agent.print_warning(f"({msg})")
        return (False, "")

    def _end_failed_check(self, response, interactive, st) -> tuple[bool, str]:
        """End the run with the answer *response*: the session's check still fails, or
        gave no answer. With all tests asked for, those of the other languages run first."""
        if self._every_test and not self._user_stopped:
            tests = self._session_tests
            ran = None if st.check_failed else tests.cut if st.check_silent else next(reversed(tests.runs.values()), None)
            newest = tests.last_run, tests.last_began
            self._run_tests_left_out(interactive, st, ran)
            if ran is not None and tests.cut is ran:      # the run that was stopped stays the newest
                tests.last_run, tests.last_began = newest
        st.verify_settled = True
        if getattr(st, "check_silent", False):
            self._last_verify_state = "inconclusive"
            self._emit("info", text=(f"verification inconclusive: `{st.check_label}` did not "
                                     "finish - nothing was actually verified"),
                       code="check_nothing", command=st.check_label)
            return self._finish_answer(response, interactive, st, unfinished=st.check_failed)
        self._last_verify_state = "failed"
        self._emit("info", text=(
            f"verification FAILED: `{st.check_label}` still exits {st.check_code} after "
            f"{st.verify_retries} fix attempt(s)"), code="check_still", command=st.check_label, count=st.verify_retries)
        return self._finish_answer(response, interactive, st, unfinished=st.check_failed)

    def _note_check_run(self, cmd, outcome, began: dict) -> bool:
        """Take the run of the session's check *cmd* with its *outcome*, *began* being
        the files before it, into the run's own tests when it runs tests, also when only
        its output shows failed ones. Returns whether it does."""
        import shlex
        from ..testcalls import RED, runner_call, shows_failure, unknown_run
        from ..testresults import NONE
        from ..verify import FoundCommand, stopped, unproven
        code, output = outcome
        command = cmd if isinstance(cmd, str) else shlex.join(cmd)
        call = runner_call(command)
        if call is None and code == 0 and not shows_failure(output) and self._session_tests.ended_well(command):
            self._last_test_run, self._last_test_run_at = {"state": "unknown", "detail": ""}, time.time()
        if code == 125 or call is None and (stopped(outcome) or unknown_run(command, str(code), output) != RED):
            return call is not None
        none = unproven(cmd, code, output, self.cwd)[0] == NONE
        state = "did not finish" if stopped(outcome) else "failed" if code else (
            "unknown" if unproven(cmd, code, output, self.cwd)[0] else "passed")
        before = self._newest_run()
        self._last_test_run, self._last_test_run_at = {"state": state, "detail": f"exit {code}" if code else ""}, time.time()
        self._session_tests.record(
            "run_shell", {"command": command}, {"state": state, "detail": "no test ran" if none else f"exit {code}"},
            output, runner=call.runner if call else "", began=began, found=not isinstance(cmd, str) or isinstance(cmd, FoundCommand))
        if state == "passed":
            self._note_only_checks(command, before)
        return True

    def _work_done(self) -> tuple:
        """Counts that grow when a tool writes a file or a command ran that may
        have changed one."""
        return self._write_total(), self._writing_commands

    def _report_unproven(self, label: str, state: str, why: str) -> None:
        """Record that the check *label* ended well and proved nothing (*state*
        and *why* from ``verify.unproven``): the changed files count as looked
        at and not tested, and the answer says so unless a later check of this
        run proves something. The verify state is ``inconclusive``, or
        ``passed`` for a command the person set."""
        from ..project_checks import set_by_person
        from ..testresults import FAILED as TESTS_FAILED, SAID
        self._last_verify_state = ("passed" if set_by_person(self, self.verify_cmd)
                                   else "inconclusive")
        said = f"{SAID[state]}: {why}"
        if state == TESTS_FAILED:
            self._last_test_run = {"state": "failed", "detail": why}
            self._last_test_run_at = time.time()
            self._session_tests.record("run_shell", {"command": label}, self._last_test_run, "")
        self._verify_unproven = why if isinstance(why, Said) else reason("proved nothing", f"`{label}` exited 0, but {said}")
        self._checked_untested |= self._unverified_writes
        self._unverified_writes.clear()
        self._emit("info", text=f"verification: {self._verify_unproven}", code="check_nothing", command=label)
        _agent.print_warning(self._verify_unproven)

    def _writes_were_tested(self) -> None:
        """Forget the changed code files: a test run covered them."""
        self._unverified_writes.clear()
        self._checked_untested.clear()

    def _fix_rounds(self, st, name: str, cap: int | None = None):
        """The ``FixRounds`` kept on *st* under *name*, made on first use with
        ``verify_max_retries`` as its stall limit and *cap* as its most rounds
        (the default cap when None)."""
        rounds = getattr(st, name, None)
        if rounds is None:
            from ..failure_report import MAX_FIX_ROUNDS, FixRounds
            if getattr(st, "fix_started", None) is None:
                st.fix_started = time.monotonic()
            rounds = FixRounds(stall_limit=self.verify_max_retries,
                               cap=cap or MAX_FIX_ROUNDS, started=st.fix_started)
            setattr(st, name, rounds)
        return rounds

    def _refuse_weakened_tests(self, response, interactive, st):
        """The refusal of a test that was weakened after it failed (assertions
        removed, or the test switched off): once per task, the model is asked to
        fix the code or say why the assertion was wrong. Applies whether or not
        the session has a project check (``verify_cmd``).

        Returns None to go on, or the ``(should_break, final_response)`` pair
        ``_handle_no_tool_calls`` returns. Not applied in plan mode, dry-run or
        patch mode, in a restricted session, or when verification is off."""
        if (self.verify_off or self.plan_mode or self.restricted or self.dry_run
                or self.patch_mode or getattr(st, "weakened_refused", False)
                or not self._task_turns_left()):
            return None
        if self._session_tests.baseline:
            self._session_tests.look()
        own = self._session_tests.thrown_away()
        weakened = {rel: lost for rel, lost in self._session_tests.weakened().items() if rel not in own}
        if not weakened or weakened == self._session_tests.asked:
            return None
        st.weakened_refused, self._session_tests.asked = True, weakened
        from ..session_tests import weakened_feedback
        self._add_assistant(response)
        self._add_user(weakened_feedback(weakened))
        msg = ("a test that failed lost assertions: asking the agent to fix "
               "the code or say why the assertion was wrong")
        self._emit("info", text=msg)
        self._audit.notice("test_weakened", ", ".join(sorted(weakened)))
        if interactive:
            _agent.print_warning(f"({msg})")
        return (False, "")

    def _run_session_tests_gate(self, response, interactive, st):
        """The pre-done check of a run that has no project check (``verify_cmd``), with
        one only for the test files whose last run was localm's own and failed, and those of which
        the check, which passed, does not show that they ran:
        the test files this run wrote, those that cover the files it changed and
        those whose last run failed run again with the language's own runner,
        when this task changed code or a test. A red result is fed back while the
        failing tests change or fall in number (``FixRounds``) and until a round
        changes nothing, then ends the answer.

        Returns None to go on, or the ``(should_break, final_response)`` pair
        ``_handle_no_tool_calls`` returns. Not run in plan mode, dry-run or patch
        mode, in a restricted session, or when verification is off, unless the
        person asked to keep fixing."""
        from ..session_tests import (SessionRun, others_feedback, run_session_tests, test_file_kind, tests_feedback,
                                     unfinished_feedback)
        from ..which_tests import NONE
        tests, check = self._session_tests, self.check_at_end()
        if self.tests_at_end().value == NONE and not (tests.fixing or self._only_tests):
            return None
        own = {f for red in tests.open_reds() if not red.tool for f in red.failing}
        once: list[str] = []
        if check is not None and self._last_verify_state == "passed" and not tests.passes():
            once = [f for f in tests.unproven if (self.cwd / f).is_file() and test_file_kind(f, self.cwd)]
        if (check is not None and not own and not once or self.verify_off and not tests.fixing or self.plan_mode
                or self.restricted or self.dry_run or self.patch_mode):
            return None
        if getattr(st, "session_tests_settled", False):
            return None
        if tests.start is None:
            return None
        tests.look()
        if not tests.needs_run():
            return None
        if getattr(st, "asked_at", None) == self._work_done():
            st.session_tests_settled = True
            return self._finish_answer(response, interactive, st)
        again, _files = tests.to_rerun()
        for run in again:
            if not self._user_stopped:
                self._repeat_test_run(run, interactive)
        if self._user_stopped:
            return self._finish_answer(response, interactive, st)
        files = [f for f in tests.to_rerun()[1] if check is None or f in own]
        files += [f for f in once if f not in files]
        typed = bool(files) and set(files) <= set(once) and project_checks.set_by_person(self, check)
        repeated = {run.key for run in again}
        reds = [red for red in tests.open_reds() if red.tool and not tests.moved(red.ended)
                and (red.failing or red.key in repeated)]
        if not files and not reds:
            return None
        outcome = SessionRun("passed")
        refusal = self._verify_refusal("tests: " + ", ".join(files), interactive, "tests") if files else None
        if refusal is not None:
            st.session_tests_settled = not reds
            if typed and not reds and refusal == project_checks.DECLINED:     # the check the person chose ran, and nothing beside it may
                return None
            tests.settle(SessionRun("inconclusive", files, unrun=list(files)))
            self._report_not_checked(st, refusal, (
                f"the tests of this run were not run: they run code the project "
                f"controls and {refusal} - nothing was actually verified"))
            for red in tests.open_reds():
                red.why = red.why if red.tool else "it was not allowed"
            if not reds:
                return None
        elif files:
            self._emit("info", text=f"running the tests of this run: {', '.join(files)}", code="tests_running", files=", ".join(files))
            began = tests.look()
            if interactive:
                print_info(f"(running the tests of this run: {', '.join(files)})")
                with ActivitySpinner("Running the tests of this run..."):
                    outcome = run_session_tests(self.cwd, files, cancel=self._cancel_check, changed=tests.changed(),
                                                may_start=lambda: not self.run_nothing)
            else:
                outcome = run_session_tests(self.cwd, files, cancel=self._cancel_check, changed=tests.changed(),
                                            may_start=lambda: not self.run_nothing)
            if self.stop_pending:
                self._stop_requested = False
                self._break_off("stopped by the user")
                self._user_stopped = True
                return self._finish_answer(response, interactive, st)
            red_alone = sorted({f for members, *_ in outcome.failed_runs for f in members})
            if red_alone and set(red_alone) <= set(once):
                outcome.leave(red_alone, "the check passed, but run alone it fails")
                outcome.state, outcome.failed_runs = "passed" if set(files) - set(outcome.unrun) else "inconclusive", []
            tests.settle(outcome, began)
            if tests.last_run and tests.last_run[2] is None:
                self._tests_not_begun = ""
        if outcome.state == "passed" and not tests.open_reds():
            self._last_test_run = {"state": "passed", "detail": ""}
            self._last_test_run_at = time.time()
            self._writes_were_tested()
        if reds:
            outcome.state = "failed"
            outcome.files = [*(red.command() for red in reds), *outcome.files]
            outcome.failed_runs += [([red.command()], red.detail.removeprefix("exit "), red.text)
                                    for red in reds]
        if outcome.state == "unfinished":
            st.session_tests_settled = True
            if not getattr(st, "session_tests_cut_told", False) and self._task_turns_left():
                st.session_tests_cut_told = True
                self._add_gate_feedback(response, unfinished_feedback(outcome))
                msg = ("the tests of this run were stopped by the tool before they "
                       "finished: telling the agent it is a tool limit, not a failure")
                self._emit("info", text=msg, code="tests_cut")
                if interactive:
                    _agent.print_warning(f"({msg})")
                return (False, "")
            return None
        if outcome.state != "failed":
            if outcome.others and not getattr(st, "other_failures_told", False) and self._task_turns_left():
                st.other_failures_told, st.asked_at = True, self._work_done()
                self._add_gate_feedback(response, others_feedback(outcome))
                self._emit("info", text="tests of other files fail: telling the agent that they may have failed before",
                           code="tests_others")
                return (False, "")
            if outcome.state == "inconclusive":
                st.session_tests_settled = True
                _agent.print_warning(
                    "the tests of this run could not be run or collected nothing: "
                    + (outcome.output or ", ".join(outcome.unrun or files)))
            return None
        from ..failure_report import failing_ids
        failing = frozenset()
        for _, _, text in outcome.failed_runs:
            failing |= failing_ids(text)
        if not outcome.failed_runs:
            failing = failing_ids(outcome.output)
        rounds = self._fix_rounds(st, "session_tests_rounds")
        if self._task_turns_left() and rounds.ask_again(failing):
            st.session_tests_retries = rounds.asked
            st.asked_at, st.fix_attempts = self._work_done(), rounds.asked
            self._add_gate_feedback(response, tests_feedback(outcome) + tests.old_failures_note())
            msg = (f"the tests of this run failed; asking for a fix "
                   f"(round {rounds.asked}, {len(failing)} failing)")
            self._emit("info", text=msg, code="tests_failed", round=rounds.asked, count=len(failing))
            if interactive:
                _agent.print_warning(f"({msg})")
            return (False, "")
        st.session_tests_settled = True
        self._emit("info", text=f"the tests of this run still fail: {', '.join(outcome.files)}", code="tests_still",
                   files=", ".join(outcome.files))
        return self._finish_answer(response, interactive, st)

    def _predone_checks_apply(self) -> bool:
        """True when the pre-done checks that are not the project's own check may
        run: not in plan mode, dry-run or patch mode, not in a restricted session,
        not with verification off."""
        return not (self.verify_off or self.plan_mode or self.restricted
                    or self.dry_run or self.patch_mode)

    def _run_calls(self, calls, interactive) -> list:
        """``_execute_tools``, with the question about the project's checks asked
        before a sub-agent is sent off and after files were written."""
        before = self._write_total()
        project_checks.ask_early(self, any(c.name in _SPAWN_TOOLS for c in calls))
        blocks = self._execute_tools(calls, interactive=interactive)
        project_checks.ask_early(self, self._write_total() > before)
        return blocks

    def _report_not_checked(self, st, refusal: str, message: str) -> None:
        """Say that a project check did not run: a project_checks.Refusal says
        its own line, once per task, which also ends the answer where nobody
        watches; any other says *message*."""
        self._checks_refused = True
        if isinstance(refusal, project_checks.NoRunOrder):
            return
        if not isinstance(refusal, project_checks.Refusal):
            self._emit("info", text=message)
            _agent.print_warning(message)
            return
        if getattr(st, "checks_reported", False):
            return
        st.checks_reported = True
        if self.parent is not None or self.checks_asker is None:
            self._closing_notice(st, "\n\n" + refusal)
        else:
            self._emit("info", text=str(refusal), code=(
                "checks_declined" if refusal == project_checks.DECLINED else ""))
        _agent.print_warning(str(refusal))

    def _closing_notice(self, st, text: str) -> None:
        """Add *text* to the notes the final answer of this task ends with."""
        notes = getattr(st, "closing_notices", None)
        if notes is None:
            notes = []
            st.closing_notices = notes
        notes += [text] if text not in notes else []
        self._emit("info", text=text.strip(), **(vars(text) if isinstance(text, Said) else {}))

    def _run_late_gates(self, response, interactive, st, gated):
        """The lint and requirements gates after the test gates. With *gated*
        None the first of them to ask for a fix ends the round. With *gated* the
        ``(False, "")`` of a test gate that asked for a fix, both run and their
        findings join that feedback, so one round carries the failing tests and
        every other finding. Returns the pair ``_handle_no_tool_calls`` returns,
        or None."""
        joined = gated is not None
        self._feedback_joined = joined
        try:
            for gate in (self._run_lint_gate, self._run_requirements_gate):
                if self._last_run_ok is False:
                    break
                result = gate(response, interactive, st)
                if result is not None and not joined:
                    return result
        finally:
            self._feedback_joined = False
        return gated

    def _never_written(self) -> list[str]:
        """The files whose ``write_file`` was cut off in this run, was never completed,
        and that are not there. None where the agent could not write them: plan mode, or
        no write tool."""
        if self.plan_mode or self.dry_run or self.patch_mode or "write_file" in self.disabled_tools:
            return []
        return [key for key, kept in (self.__dict__.get("_kept_writes") or {}).items()
                if key in self.__dict__.get("_cut_in_run", ()) and kept.target is not None
                and not (self.cwd / key).exists()]

    def _open_edits(self) -> list[Place]:
        """Where edits of a refused ``edit_files`` call are still not made. None where nothing
        is written: plan mode, dry run, patch mode."""
        if self.plan_mode or self.dry_run or self.patch_mode:
            return []
        return open_places(self.cwd, self.__dict__.get("_refused_edits") or {})

    def _left_open(self) -> list[Source]:
        """What this run has begun and not made, one source for each kind, with its places
        as they are now and without those the model called not needed."""
        edits = self._open_edits() if self._predone_checks_apply() else []
        kinds = (Source("For these files your write_file was cut off and the file does not exist. Write the rest:",
                        [Place(path) for path in self._never_written()]),
                 Source("These edits were refused together with others and never made. The places still have their old text:",
                        [p for p in edits if p.sure]),
                 Source("These belong to refused edits too and may be done in another way. Look whether each is done, and "
                        "leave the same text alone where it belongs to something else:", [p for p in edits if not p.sure]),
                 self._old_names(NAMES, "You took {} away, and these places still use the old name. Change them, but none that the task "
                                        "tells you to leave alone:"),
                 self._old_names(MAY, "These may mean {}, which you took away, or something else with that name. Look at each, and "
                                      "change only those that mean what you took away and that the task lets you change:"))
        left = [Source(says, [p for p in places if p.key not in self._not_needed]) for says, places in kinds]
        return [source for source in left if source.places]

    def _old_names(self, means: str, says: str = "") -> Source:
        """Where a name an edit of this task took away still stands, as *means* says; *says* with those names in it."""
        kept = self.__dict__.get("_names_left") if self._predone_checks_apply() else None
        places = [Place(*spot[:3], of=spot.name) for spot in kept.places(self.cwd, means, self._scope_filter())] if kept else []
        names = list(dict.fromkeys(f"`{place.of}`" for place in places))
        return Source(says.format(", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")), places)

    def _was_asked(self, place: Place) -> bool:
        """True when a question of this task named *place*."""
        return any(place.key in asked for asked in self._questions)

    def _note_not_needed(self, reply) -> None:
        """Remember that *reply* calls what stood in the last question not needed."""
        if self.__dict__.get("_questions") and without_not_needed(str(reply))[1]:
            self._not_needed |= self._questions[-1]

    def _run_left_open_gate(self, response, interactive, st):
        """Asks about everything of :meth:`_left_open` in one message, once per run
        however much there is, and about no place twice in a task. A missing job
        (:meth:`_job_hint`) stands in the same message. ``[not needed]`` in a reply after that settles it
        (:func:`without_not_needed`); the marker is taken off, and a final answer that
        was nothing else becomes the answer the question was sent for.

        Returns ``(gated, response)``: *gated* as from the other gates, and the reply
        without the marker."""
        left = self._left_open()
        if getattr(st, "left_open_asked", False):
            self._note_not_needed(response)
            text, marked = without_not_needed(response)
            return None, text or st.answer_before if left or marked else response
        left = [Source(says, new) for says, places in left
                if (new := [p for p in places if not self._was_asked(p)])]
        if not left or not self._task_turns_left():
            return None, response
        self._questions.append({p.key for source in left for p in source.places})
        st.left_open_asked, st.answer_before = True, response
        self._add_assistant(response)
        job = self._job_hint(st.answer_before, st)
        self._add_user(question(left) + (f"\n\n{job}" if job else ""))
        msg = f"left open: {', '.join(name for source in left for name in in_short(source.places))}; asking the agent for the rest"
        self._emit("info", text=msg, code="left_open", places=", ".join(name for source in left for name in in_short(source.places)))
        if interactive:
            _agent.print_warning(f"({msg})")
        return (False, ""), response

    def _run_scratch_gate(self, response, interactive, st):
        """Once per task, before the tests run: asks about the new untracked files
        this run wrote that nothing it changed refers to (a debug script, a
        throwaway test), so they are deleted or named as part of the change.

        Returns None to go on, or the ``(should_break, final_response)`` pair
        ``_handle_no_tool_calls`` returns."""
        if (not self._predone_checks_apply() or getattr(st, "scratch_asked", False)
                or not self._task_turns_left()):
            return None
        written = [f["path"] for f in self._files_changed_this_task(st)]
        if not written:
            return None
        st.scratch_asked = True
        from ..predone_checks import scratch_candidates, scratch_feedback
        files = scratch_candidates(self.cwd, written, task=self._request_task())
        if not files:
            return None
        self._add_assistant(response)
        self._add_user(scratch_feedback(files))
        msg = f"the run left new untracked files nothing refers to: {', '.join(files)}"
        self._emit("info", text=msg, code="new_files", files=", ".join(files))
        if interactive:
            _agent.print_warning(f"({msg})")
        return (False, "")

    def _run_lint_gate(self, response, interactive, st):
        """The pre-done lint check: the project's configured linters run over the
        files this run wrote, and their findings go back while they change or fall
        in number (``FixRounds``). Findings left at the end are named in the
        answer, which does not make the run fail. Those in lines the task did not change go back once.

        Returns None to go on, or the ``(should_break, final_response)`` pair
        ``_handle_no_tool_calls`` returns."""
        broke = getattr(st, "not_built", "") and self._session_tests.look() and self._session_tests.moved(st.checked_at, code=True)
        if (not self._predone_checks_apply() or getattr(st, "lint_settled", False) and not broke
                or not (self._only_tests or self._task_turns_left())):
            return None
        written = [f["path"] for f in self._files_changed_this_task(st, keep_gone=True)]
        from ..predone_checks import Watch, check_places, lint_feedback, run_checks
        from ..languages import LINTERS
        from ..run_end import changed_by_check
        from ..toolchains import using_context
        if not written or not check_places(self.cwd, written):
            return None
        label = "lint: " + ", ".join(sorted(written))
        refusal = self._verify_refusal(label, interactive, "lint")
        if refusal is not None:
            st.lint_settled = True
            self._report_not_checked(st, refusal, (
                f"the linter of this project was not run: it runs code the project "
                f"controls and {refusal}"))
            return None
        self._emit("info", text=f"running the project's linters over: {', '.join(written)}", code="lint_run", files=", ".join(written))
        held = self._bytes_of_own_files()

        def wrote(name: str, files: list[str]) -> None:
            build = any(linter.builds for linter in LINTERS if linter.name == name)
            self._keep_apart(name, build, files, held)
            said = changed_by_check(name, build, files)
            self._emit("info", code="changed_by_build" if build else "changed_by_check", text=said, name=name,
                       file=", ".join(files[:5]) + (f" (+{len(files) - 5})" if len(files) > 5 else ""))
            if interactive:
                _agent.print_warning(f"({said})")
        self._session_tests.look()
        code = [*filter(is_code, written)]
        compiled = bool(code) and all(map(self._session_tests._in_full, code))       # a green run of everything built it
        st.checked_at = self._session_tests.now
        with using_context(self.language_context):
            run = run_checks(self.cwd, written, compiled=compiled, cancel=self._cancel_check, wrote=wrote, may_start=lambda: not self.run_nothing,
                           watch=self._in_this_folder()[-1].__dict__.setdefault("_lint_watch", Watch()),
                           task=(lambda rel: _run_baseline.start_text(self._lint_seen[0], self._changed_files, rel), self._lint_seen[1]),
                           before=lambda rel: self._start_text_of(st, rel),
                           download=lambda sdks: project_checks.download_refusal(self, sdks), started=(
                lambda name, files: print_info(
                    f"(running the project's linter: {name} over {', '.join(files)})"))
                if interactive else None)
        st.not_checked = tuple(note for note in dict.fromkeys(run.notes) if " did not check " in note or " was not started" in note)
        st.not_built, st.built_by = "; ".join(sorted(run.broken)[:3]), [one.name for one in LINTERS if one.compiles == "build" and one.name in run.tools]
        for note in run.notes:
            self._emit("info", text=f"lint: {note}", **(vars(note) if isinstance(note, Said) else {}))
            if interactive:
                print_info(f"(lint: {note})")
        if run.state != "failed" and not (run.once and self.verify_max_retries > 0 and self._task_turns_left()):
            if run.state == "unfinished" or run.state == "unavailable" and not compiled:
                st.lint_settled = True
            return None
        rounds = self._fix_rounds(st, "lint_rounds") if run.findings else None
        if rounds is None or self._task_turns_left() and rounds.ask_again(run.findings):
            self._add_gate_feedback(response, lint_feedback(run))
            msg = (f"the project's linter ({', '.join(run.tools)}) reports "
                   f"{len(run.findings)} problem(s); asking for a fix (round {rounds.asked})" if rounds else
                   "the project's linter names problems in lines this task did not change; telling the agent once")
            self._emit("info", text=msg, code="lint_broken" if run.broken else "lint_fix" if rounds else "lint_once", name=", ".join(run.tools if rounds else run.once),
                       count=len(run.findings), round=rounds.asked if rounds else 0)
            if interactive:
                _agent.print_warning(f"({msg})")
            return (False, "")
        st.lint_settled = True
        self._closing_notice(st, Said(code="lint_still", name=", ".join(run.tools), count=len(run.findings), attempts=rounds.asked, sentence=(
            f"\n\n[lint] {', '.join(run.tools)} still reports {len(run.findings)} problem(s) "
            f"after {rounds.asked} fix attempt(s): " + (left := "; ".join(sorted(run.findings)[:5]))), problems=left))
        return None

    def _request_task(self) -> str:
        """The text of the request the current run answers: the latest request of a
        session, else the task it started with."""
        return (self._request_text or self._review_task or "").strip()

    def _start_text_of(self, st, rel: str) -> Optional[str]:
        """The text of *rel* when this run began (``""`` when the run created it,
        None when not known)."""
        return _run_baseline.start_text(
            getattr(st, "files_text_at_start", None) or {}, self._changed_files, rel)

    def _run_requirements_gate(self, response, interactive, st):
        """The pre-done requirements check against the current request. A fact about
        a file (a file the task says to create, a dash in a line the run added) goes
        back for up to four rounds while it changes; one still unmet at the end is
        named in the answer and fails the run. Everything else is advice: a reading
        of a sentence's wording, and a model's review of the changed hunks (asked once
        per request). Advice goes back once, with the next feedback, and is never
        named in the answer or held against the run.

        Returns None to go on, or the ``(should_break, final_response)`` pair
        ``_handle_no_tool_calls`` returns."""
        if (not self._predone_checks_apply() or not self._task_turns_left()
                or getattr(st, "requirements_settled", False)):
            return None
        task = self._request_task()
        written = [f["path"] for f in self._files_changed_this_task(st)]
        if not task or not written:
            return None
        diffs = _run_baseline.run_diff(
            self.cwd, getattr(st, "files_text_at_start", None) or {}, self._changed_files, written)
        digest = hash(tuple(sorted(diffs.items())))
        if getattr(st, "requirements_digest", None) == digest:
            self._settle_requirements(st, getattr(st, "requirements_last", []))
            return None
        st.requirements_digest = digest
        from ..requirements import (explicit_findings, extract_requirements,
                                    model_findings, requirements_feedback)
        explicit = explicit_findings(
            self.cwd, task, written, start_text=lambda rel: self._start_text_of(st, rel))
        checked = [f for f in explicit if f.by == "checked"]
        listed = extract_requirements(task)
        if listed and diffs and not getattr(st, "requirements_model_done", False):
            st.requirements_model_done = True

            def chat(messages, **kw):
                reply = self.backend.chat(messages, thinking=False, **kw)
                self._accumulate_usage()
                return reply
            asked = model_findings(chat, listed, diffs)
            if asked is None:
                msg = ("the task's requirements could not be reviewed against the "
                       "diff: the model gave no usable answer")
                self._emit("info", text=msg, code="needs_unread")
                _agent.print_warning(msg)
            else:
                st.requirements_model_advice = asked
        st.requirements_last = checked
        told = st.__dict__.setdefault("requirements_told", set())
        advice = [f for f in (explicit + list(getattr(st, "requirements_model_advice", None) or []))
                  if f.by != "checked" and (f.requirement, f.evidence) not in told]
        if checked:
            rounds = self._fix_rounds(st, "requirement_rounds", cap=4)
            if rounds.ask_again(frozenset(f.requirement for f in checked)):
                self._add_gate_feedback(response, requirements_feedback(checked + advice))
                told.update((f.requirement, f.evidence) for f in advice)
                msg = (f"{len(checked)} requirement(s) of the task are not met; "
                       f"asking for a fix (round {rounds.asked})")
                self._emit("info", text=msg, code="needs_failed", count=len(checked), round=rounds.asked, doubts=[f"{f.requirement} -> {f.evidence}" for f in advice])
                if interactive:
                    _agent.print_warning(f"({msg})")
                return (False, "")
            self._settle_requirements(st, checked)
            return None
        if advice:
            told.update((f.requirement, f.evidence) for f in advice)
            self._add_gate_feedback(response, requirements_feedback(advice))
            msg = (f"{len(advice)} requirement(s) of the task may not be met; "
                   "the model was told once")
            self._emit("info", text=msg, code="needs_told", count=len(advice), doubts=[f"{f.requirement} -> {f.evidence}" for f in advice])
            if interactive:
                _agent.print_warning(f"({msg})")
            return (False, "")
        return None

    def _settle_requirements(self, st, findings) -> None:
        """End the requirements check of this request with *findings* still unmet:
        they are named in the final answer and fail the run."""
        checked = [f for f in findings if f.by == "checked"]
        if getattr(st, "requirements_settled", False) or not checked:
            return
        st.requirements_settled = True
        self._break_off("requirements of the task are not met")
        self._closing_notice(st, "\n\n[requirements not met] " + " | ".join(
            f"{f.requirement[:160]} -> {f.evidence[:200]}" for f in checked[:5]))

    def _breaker_trip(self, kind: str, nudge: str, stop: str) -> tuple[bool, str]:
        """``(stops, text)`` for the circuit breaker *kind* that just tripped.

        A breaker guards against two things: turns and tokens burnt on a loop that
        makes no progress, and a user who wants control back from such a loop. A
        model in a loop is often out of it once it is told, so the first trip of
        *kind* in a run gives it *nudge* (naming the loop and another method) and
        the run goes on: ``(False, nudge)``. A later trip of *kind* stops the run
        with *stop*, which says that the nudge was given: ``(True, stop)``; the run
        is then marked not ok and the user is told. The user's own stop, a run
        of their rejections and the turn limit stop at once, as always."""
        nudged = self._breakers_nudged
        if kind not in nudged:
            nudged.add(kind)
            first = nudge.split("\n", 1)[0]
            self._audit.notice("breaker_nudge", first[:300])
            self._emit("info", text=f"loop noticed, the model was asked to change its "
                       f"approach: {first[:300]}")
            if getattr(self, "_interactive", False):
                print_info(f"(loop noticed - asking the model to change its approach: "
                           f"{first[:200]})")
            return False, nudge
        self._audit.notice("breaker_stop", stop[:300])
        _agent.print_warning(stop)
        self._emit("info", text=stop)
        self._break_off("a circuit breaker stopped it")
        return True, stop

    def _take_breaker_nudges(self, first: str = "") -> list[str]:
        """*first* (when given) and the nudges ``_check_post_batch_breakers``
        gave, which are removed."""
        nudges = [first] if first else []
        nudges += self.__dict__.get("_breaker_nudges", ())
        self.__dict__["_breaker_nudges"] = []
        return nudges

    def _count_repeat(self, response: str, calls: list) -> None:
        """Count the reply *response* with *calls* in ``_repeat_response_count`` when it repeats one of the newest replies
        (``_REPEAT_HISTORY_MAX``), else set the count back to 0: its words are SIMILAR (not identical) and its calls the
        same, which also catches an A-B-A-B alternation. Calls whose answer has left the conversation may be made again
        once in a run without counting."""
        fp = (response or "").strip()
        if not fp:
            return
        sig = " | ".join(f"{c.name}({sorted((c.args or {}).items())!r})" for c in calls)
        history = self._recent_finals
        match = max((response_similarity(fp, prev_fp) for prev_fp, prev_sig, _ in history if prev_sig == sig), default=0.0)
        in_view = [m.get("content") for m in self._messages if m.get("role") == "user"]
        if (match >= _REPEAT_SIMILARITY and sig not in self._asked_again
                and not any(prev_sig == sig and (answer is None or answer in in_view)
                            for _, prev_sig, answer in history)):
            self._asked_again.add(sig)
            match = 0.0
        self._repeat_response_count = self._repeat_response_count + 1 if match >= _REPEAT_SIMILARITY else 0
        history.append((fp, sig, None))
        del history[:-_REPEAT_HISTORY_MAX]
        self._last_response_fp = fp

    def _repeat_breaker(self, response: str, calls: list) -> tuple[bool, str]:
        """``(stops, text)`` of the repeated-response breaker for the reply
        *response* with *calls*: ``(False, "")`` while the replies are not
        repeating, else ``_breaker_trip``'s answer. A stop keeps the reply in
        the conversation with the stop in front of it."""
        if self._repeat_response_count < _REPEAT_RESPONSE_ABORT - 1:
            return False, ""
        times = self._repeat_response_count + 1
        problems = []
        for path in dict.fromkeys(str(c.args.get("path", "")) for c in calls
                                  if c.name == "read_file" and isinstance(c.args, dict)):
            try:
                target = self._unasked_read_target(path) if path else None
                problem = self._file_problem(target) if target else ""
            except (OSError, ValueError) as e:
                from localm.debuglog import logger
                logger.debug("coder: repeat nudge: no syntax check of %r: %s", path, e)
                problem = ""
            if problem:
                problems.append(f"{path}: {problem}")
        stops, text = self._breaker_trip(
            "repeat", nudge=_repeat_nudge(times, calls, problems),
            stop=("[circuit breaker: the model repeated essentially the "
                  f"same response {times} times with no progress, also "
                  "after a note that asked it to change its approach - "
                  "stopping so you can adjust the approach instead of "
                  "burning more turns. The conversation is intact.]"))
        if stops:
            self._add_assistant(*_with_notices(self._without_lone_reasoning(response), text))
        return stops, text

    def _unknown_tool_notes(self, calls: list, request: str, st) -> list[str]:
        """The notes for a batch whose *calls* name a tool that does not exist
        (execution answered each as an unknown tool): when *request* asks for
        something to be done, the next turn is held to a tool call; otherwise
        the model is told it may answer in plain text. [] when every call names
        a tool."""
        unknown = sorted({c.name for c in calls if c.name not in _agent.TOOL_REGISTRY})
        if not unknown:
            return []
        self._audit.notice("unknown_tool", "the reply called a tool that does not exist: "
                           f"{', '.join(unknown)[:200]}")
        if ((self._change_still_owed(request, st) or self._tool_demanded(request, st)
             or demands_action(request)) and self._arm_forced_call()):
            return ["[tool-call format] Your next reply is constrained: it must be a call "
                    "of one of the available tools, written as\n"
                    + self.tool_format.placeholder(filled=True)]
        return ["[tool-call format] If you did NOT mean to call a tool, give your final "
                "answer as plain text."]

    def _check_post_batch_breakers(self) -> str | None:
        """After a tool batch, return a circuit-breaker message (and mark the run
        not-ok + emit it) if a breaker stops the run, else None. A breaker that
        trips for the first time this run nudges instead (``_breaker_trip``);
        its nudge is kept for ``_take_breaker_nudges``. Split out of _loop."""
        print_warning = _agent.print_warning  # live: honour a patched agent.print_warning
        nudges = self.__dict__.setdefault("_breaker_nudges", [])
        # Plan mode refused one tool PLAN_REFUSAL_LIMIT times (planmode.py).
        if self._abort_plan_refused:
            tool = self._abort_plan_refused
            self._abort_plan_refused = None
            from .planmode import plan_refusal_stop_message
            final_response = plan_refusal_stop_message(tool, self._plan_refusals.get(tool, 0))
            self._audit.notice("breaker_stop", final_response[:300])
            print_warning(final_response)
            self._emit("info", text=final_response)
            self._break_off("plan mode refused the same tool again and again")
            return final_response

        # Circuit breaker: a tool that keeps failing identically wastes
        # the whole turn budget - stop and hand control back instead.
        if self._abort_streak_tool:
            tool = self._abort_streak_tool
            self._abort_streak_tool = None
            streak = self._consecutive_errors.get(tool, 0)
            stops, text = self._breaker_trip(
                f"streak:{tool}",
                nudge=compose(f"[loop] {tool} has now failed {streak} times in a row, so the "
                              f"same call will fail again. Change the method: "
                              f"{_other_method(tool)}. If you cannot go on, give your final "
                              f"answer and say what blocks you. One more {tool} failure in a "
                              "row stops the task.",
                              self._exact_lines(*self.__dict__.get("_failed_write", {}).get(tool, (("", ""), 0))[0])),
                stop=(f"[circuit breaker: {tool} failed {streak} times in a row, also "
                      "after a note that asked for a different method - stopping so "
                      "you can take a look instead of burning more turns. The "
                      "conversation is intact; adjust the approach and continue.]"))
            if stops:
                return text
            nudges.append(text)

        # Write-loop breaker: one failing change retried with successes between.
        if self._abort_write_loop:
            path, anchor, count, size = self._abort_write_loop
            self._abort_write_loop = None
            near = f" (the change at `{anchor[:80]}`)" if anchor else ""
            stops, text = self._breaker_trip(
                f"write_loop:{path}",
                nudge=(f"[loop] {count} of your last {size} write calls on {path}{near} "
                       f"failed, and {path} is still as it was, so the same change "
                       "will fail again. Change the method: read "
                       f"{path}{self._lines_around(path, anchor)} again with read_file "
                       "and copy its exact current text into `old`, make a smaller "
                       "edit, or write the whole file again with write_file. Another "
                       "failure like these, of the same tool, stops the task; a "
                       "different tool or a different failure gets a few more tries."),
                stop=(f"[circuit breaker: {count} of the last {size} write calls on "
                      f"{path}{near} failed and the file stayed as it was, also after "
                      "a note that asked for a different method - stopping so you can "
                      "take a look instead of burning more turns. The conversation is "
                      "intact; adjust the approach and continue.]"))
            if stops:
                return text
            nudges.append(text)

        # No-progress breaker: many tool calls failed in a row across ANY tools.
        if self._abort_no_progress:
            self._abort_no_progress = False
            rejected = self._reject_run
            all_rejected = rejected > 0 and rejected >= self._global_error_streak
            if all_rejected:
                # The user said no each time: control goes back to them at once.
                self._global_error_streak = 0
                self._reject_run = 0
                final_response = (
                    f"[circuit breaker: you rejected the last {rejected} "
                    "actions - stopping so you can say what you want instead "
                    "of the agent trying more. The conversation is intact; "
                    "tell it what to do and continue.]"
                )
                self._audit.notice("breaker_stop", final_response[:300])
                print_warning(final_response)
                self._emit("info", text=final_response)
                self._break_off("the user rejected the last actions")
                return final_response
            failed = self._global_error_streak
            stops, text = self._breaker_trip(
                "no_progress",
                nudge=(f"[loop] The last {failed} tool calls all failed. Stop and change "
                       "the approach: read the errors above, check the paths and "
                       "arguments, or take a smaller step. If you cannot go on, give "
                       "your final answer and say what blocks you. One more failure in "
                       "a row stops the task."),
                stop=("[circuit breaker: many tool calls failed in a row with no "
                      "progress, also after a note that asked for a different "
                      "approach - stopping so you can take a look instead of burning "
                      "more turns. The conversation is intact; adjust and continue.]"))
            if stops:
                self._global_error_streak = 0
                self._reject_run = 0
                return text
            nudges.append(text)

        return None

    def _exact_lines(self, path: str, old: str):
        """The lines of *path* at the place that has the most lines of *old*, as they stand in
        the file, with a sentence in front. "" when places far apart have as many, when no line is
        there or alike, and when the file is longer than ``_EXACT_LINES_MAX_LINES`` lines or
        cannot be read without asking. At most ``_EXACT_LINES_CHARS`` characters of the file."""
        wanted = [(n, line.strip()) for n, line in enumerate(old.split("\n")[:200]) if line.strip()]
        target = self._unasked_read_target(path) if wanted else None
        if target is None:
            return ""
        try:
            overlaid = self._patch_overlay.current(target) if self.patch_mode else None
            lines = textfile.line_feeds(overlaid if overlaid is not None else textfile.read_text(target)).split("\n")
        except OSError:
            return ""
        if len(lines) > _EXACT_LINES_MAX_LINES:
            return ""
        places: dict[str, list[int]] = {}
        for i, line in enumerate(lines):
            places.setdefault(line.strip(), []).append(i)
        votes = Counter(i - n for n, line in wanted for i in places.get(line, ()))
        if not votes:
            from difflib import get_close_matches
            n, line = max(wanted, key=lambda one: len(one[1]))
            votes = Counter(i - n for near in get_close_matches(line[:400], list(places), n=1, cutoff=0.6)
                            for i in places[near])
        most = max(votes.values(), default=0)
        best = [i for i, count in votes.items() if count == most]
        if not best or max(best) - min(best) > 20:
            return ""
        at = min(max(0, min(best)), len(lines) - 1)
        first, last = max(0, at - 10), min(len(lines), at + 30)
        while last - first > 1 and len("\n".join(lines[first:last])) > _EXACT_LINES_CHARS:
            first, last = (first + 1, last) if at - first >= last - 1 - at else (first, last - 1)
        text = "\n".join(lines[first:last])
        if len(text) > _EXACT_LINES_CHARS:
            return ""
        return compose(f"\nLines {first + 1} to {last} of {path} exactly as they are now:\n", untrusted_span(text))

    def _lines_around(self, path: str, anchor: str) -> str:
        """`` (lines A-B)`` around the first line of *path* that holds *anchor*,
        or "" when there is none."""
        target = self._unasked_read_target(path) if anchor else None
        if target is None:
            return ""
        try:
            lines = textfile.read_text(target).split("\n")
        except OSError:
            return ""
        for number, line in enumerate(lines, 1):
            if anchor in line:
                return f" (lines {max(1, number - 5)}-{min(len(lines), number + 15)})"
        return ""

    def _result_block(self, call, result) -> str:
        """The <tool_result> XML for a finished tool call, provenance-tagged.

        A result that :func:`provenance.taints_session` names sets
        ``_untrusted_in_context`` on this agent and every agent above it, which
        re-arms confirmation until each one's next user message. The answer to a call of a
        tool this run may not use (``refused_tools``) is LocaLM's own text and does neither.

        Results from untrusted (network / MCP) tools are re-framed as
        data-not-instructions with a hardened boundary (provenance.py); trusted
        tools keep the plain frame. The outer <tool_result> tag is preserved
        either way so the rest of the agent (audit / transcript skips) is
        unaffected. When the feature is off, every result uses the plain frame.
        """
        TOOL_REGISTRY = _agent.TOOL_REGISTRY  # live: honour a patched agent.TOOL_REGISTRY
        from ..provenance import build_result_block, is_untrusted_tool, reads_network, taints_session
        if id(call) not in self._answered_with_example:
            self._note_foreign_text(result.output)
        refused = call.name in getattr(self, "refused_tools", ())
        taints = not refused and taints_session(call.name, TOOL_REGISTRY.get(call.name), result)
        if taints or (not refused and result.outcome not in (NOT_RUN, DECLINED) and reads_network(call.name, call.args)):
            agent = self
            while agent is not None:
                agent._untrusted_in_context = taints or agent._untrusted_in_context
                agent._read_outside = True
                agent = getattr(agent, "parent", None)
        if not getattr(self, "_untrusted_provenance", True):
            block = result.to_xml(call.name)
        else:
            untrusted = not refused and is_untrusted_tool(call.name, TOOL_REGISTRY.get(call.name), result)
            block = build_result_block(call.name, result, untrusted)
        record = self.__dict__.get("_provider_rec")
        if record is not None:
            record.finished(call.name, call.args, str(block))
        return block

    def _stopped_text(self) -> str:
        """The final response of a run that stopped before finishing."""
        if self.cancelled:
            return f"[stopped: {self.cancel_reason}]"
        reason, self._stop_reason = self._stop_reason, ""
        if reason:
            return f"[stopped: {reason}]"
        return "[stopped by user]"

    def _execute_tools(self, calls: list, interactive: bool) -> list[str]:
        """
        Execute a list of tool calls and return their XML result blocks.

        Groups consecutive non-destructive calls and runs each group in parallel
        with a ``ThreadPoolExecutor``.  Destructive calls are always run alone,
        in order, to avoid unintended interactions (file corruption, overlapping
        shell commands, etc.).  A group runs one call at a time, with
        *interactive* passed on, when a project hook may ask before it runs for
        one of its calls (``_hooks_may_ask``).

        The grouping strategy preserves the original ordering of destructive
        calls relative to non-destructive ones: given [read, read, write, read],
        the two leading reads run in parallel, then the write runs alone, then
        the final read runs alone.  This is conservative but safe.

        A call that ARMS a dispatch-time restriction runs alone too, whatever its
        destructive flag says.  See the segmentation below for why.
        """
        TOOL_REGISTRY = _agent.TOOL_REGISTRY  # live: honour a patched agent.TOOL_REGISTRY
        result_blocks: list[str] = []
        calls = [self._join_kept_write(c) for c in calls]

        # Split into segments: each segment is (is_destructive, [calls]).
        #
        # A call that ARMS this session's active-skill restriction (use_skill,
        # _SKILL_STATE_TOOLS) is a segment boundary on BOTH sides, so it runs
        # alone despite being non-destructive.
        #
        # Ordering invariant any regrouping must preserve: everything emitted
        # BEFORE the arming call finishes before it runs, and nothing emitted
        # AFTER it starts until the restriction is armed. Narrowing therefore
        # applies FORWARD ONLY.
        #
        # A singleton segment runs serially and so has no batch deadline.
        segments: list[tuple[bool, list]] = []
        extendable = False              # may the last segment take another call?
        for call in calls:
            td = TOOL_REGISTRY.get(call.name)
            destructive = td.destructive if td else True
            solo = (call.name in _SKILL_STATE_TOOLS or call.name in INTERACTION_TOOLS
                    or call.name in _BROWSER_TOOLS)
            if (extendable and not solo
                    and segments and segments[-1][0] == destructive):
                segments[-1][1].append(call)
            else:
                segments.append((destructive, [call]))
            extendable = not solo

        # Non-destructive peers abandoned at a batch deadline, as (future, tool
        # name). The timeout path cancels (a no-op on a running future) and shuts
        # the pool down without joining, so an abandoned thread can still be
        # executing when the next segment starts.
        #
        # Stored on the agent, not in this frame, so it outlives the turn. Ones
        # that have since finished are dropped so the list cannot grow.
        self._abandoned_peers = [(f, n) for f, n in self._abandoned_peers
                                 if not f.done()]
        abandoned = self._abandoned_peers

        after_plan_verdict = False
        for destructive, group in segments:
            if after_plan_verdict:
                # Calls emitted after exit_plan_mode in the same reply wait for
                # the model to read the user's verdict.
                for call in group:
                    result = ToolResult.error(
                        f"{call.name} was not run: it was in the same reply as "
                        "exit_plan_mode. Read the user's verdict on the plan, "
                        "then call it again if it still applies.",
                        why=because("after_plan"))
                    self._step_refused(call, result)
                    if interactive:
                        print_tool_error(call.name, result.output)
                    result_blocks.append(self._result_block(call, result))
                continue
            still_live: list[tuple] = []
            if destructive and abandoned:
                abandoned = self._await_abandoned_peers(abandoned)
                self._abandoned_peers = abandoned
                still_live = abandoned
            if (destructive or len(group) == 1 or self._hooks_may_ask(group)
                    or self._may_ask_at_terminal(group, interactive)):
                # Serial execution
                for call in group:
                    if still_live:
                        # Refuse rather than run alongside it. The model can call
                        # it again next turn.
                        peers = ", ".join(sorted({n for _f, n in still_live}))
                        result = ToolResult.error(
                            f"{call.name} was not run: it is a destructive tool, so "
                            f"it runs alone, and {peers} is still running after an "
                            f"extra {self._ABANDONED_PEER_GRACE_S}s. Running them "
                            "together would stack more concurrency than this "
                            f"machine can serve. WAIT for {peers} to finish - "
                            "retrying immediately, this turn or the next, is "
                            "refused again for the same reason.",
                            why=because("peer_running"),
                        )
                        self._step_refused(call, result)
                        if interactive:
                            print_tool_error(call.name, result.output)
                    elif _str_attr(call, "refused"):
                        result = ToolResult.error(_str_attr(call, "refused"))
                        self._step_refused(call, result)
                        if interactive:
                            print_tool_error(call.name, result.output)
                    else:
                        result = self._execute_tool(call, interactive=interactive)
                        if _str_attr(call, "kept_key") and result.ok:
                            self._drop_kept(_str_attr(call, "kept_key"))
                    result_blocks.append(self._result_block(call, result))
                    if call.name == "exit_plan_mode":
                        after_plan_verdict = True
            else:
                # Parallel execution for a non-destructive batch. The pool is
                # shut down without waiting, so one hung tool cannot block the
                # batch past the deadline; the stuck thread is abandoned and
                # reported as a timeout.
                ordered: dict[int, str] = {}
                for call in group:
                    call.step = open_step()
                pool = ThreadPoolExecutor(max_workers=min(len(group), 8))
                futures = {
                    pool.submit(self._execute_tool, call, False): (i, call)
                    for i, call in enumerate(group)
                }
                batch_spinner = ActivitySpinner(
                    f"Running {len(group)} tools in parallel..."
                )
                if interactive:
                    batch_spinner.start()
                try:
                    for fut in self._completed_within_batch_deadline(futures):
                        i, call = futures[fut]
                        try:
                            result = fut.result()
                        except Exception as exc:
                            result = ToolResult.error(
                                self._told_line(f"Parallel execution error: {exc}", call))
                        ordered[i] = self._result_block(call, result)
                        if interactive:
                            batch_spinner.stop()
                            print_tool_call(call.name, call.args)
                            print_tool_result(
                                call.name, result, verbose=self.verbose, args=call.args
                            )
                            rem = len(group) - len(ordered)
                            if rem > 0:
                                batch_spinner.start(f"Running {rem} remaining tool(s)...")
                except TimeoutError:
                    if interactive:
                        batch_spinner.stop()
                    for fut, (i, call) in futures.items():
                        if i not in ordered:
                            begun = not fut.cancel()
                            if not fut.done():
                                # cancel() cannot stop a RUNNING future, so this
                                # one is still executing. Remember it: a later
                                # destructive segment must not start alongside it.
                                abandoned.append((fut, call.name))
                            result = ToolResult.error(
                                f"{call.name} did not finish within "
                                f"{self._PARALLEL_BATCH_TIMEOUT_S}s (parallel "
                                "batch timeout) - try a narrower target.",
                                why=because("time_limit"),
                            )
                            with step_of(call):
                                self._step_ended(call, FAILED if begun else NOT_RUN,
                                                 result.summary, result.why)
                            ordered[i] = self._result_block(call, result)
                            if interactive:
                                print_tool_error(call.name, result.output)
                finally:
                    if interactive:
                        batch_spinner.stop()
                    pool.shutdown(wait=False)
                for i in range(len(group)):
                    result_blocks.append(ordered[i])

        return result_blocks

    def _step_refused(self, call, result: ToolResult) -> None:
        """Tell the page of a *call* that is answered with *result* instead of
        being executed."""
        with step_of(call):
            self._step_ended(call, NOT_RUN, result.summary, result.why)

    def _await_abandoned_peers(self, abandoned: list) -> list:
        """Wait a bounded grace for abandoned non-destructive peers to end.

        Returns the ones STILL running, so the caller can refuse to start a
        destructive tool beside them. The wait is bounded: an unbounded join here
        would defeat the batch deadline.
        """
        deadline = time.monotonic() + self._ABANDONED_PEER_GRACE_S
        for fut, _name in abandoned:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                fut.result(timeout=remaining)
            except Exception:
                # Only THAT it ended matters. Its outcome was already turned into
                # a result block in the segment that abandoned it.
                pass
        return [(f, n) for f, n in abandoned if not f.done()]

    # Wall-clock deadline for one parallel batch of non-destructive tools,
    # not counting the time an approval question of this agent is open.
    _PARALLEL_BATCH_TIMEOUT_S = 120

    # Seconds between two checks of a parallel batch's deadline.
    _BATCH_POLL_S = 0.25

    def _completed_within_batch_deadline(self, futures):
        """Yield each of *futures* as it completes. Raises ``TimeoutError``
        once ``_PARALLEL_BATCH_TIMEOUT_S`` seconds have passed with no approval
        question of this agent open: the time a call waits for the user's
        answer does not count against the batch."""
        from concurrent.futures import FIRST_COMPLETED, wait
        pending = set(futures)
        spent = 0.0
        last = time.monotonic()
        while pending:
            done, pending = wait(pending, timeout=self._BATCH_POLL_S,
                                 return_when=FIRST_COMPLETED)
            now = time.monotonic()
            if not self.asking_user():
                spent += now - last
            last = now
            yield from done
            if pending and spent >= self._PARALLEL_BATCH_TIMEOUT_S:
                raise TimeoutError

    # Extra grace a destructive tool gives an abandoned non-destructive peer from
    # the same batch to finish before it refuses to run beside it.
    _ABANDONED_PEER_GRACE_S = 30
