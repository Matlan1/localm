# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a coder run ended, from what the run recorded.

:func:`decide` turns the :class:`Facts` of a run into one :class:`RunEnd`. The
words of the model's answer are no fact. :func:`no_run_order` reads the one thing
taken from the person's request: an order to run nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FINISHED = "finished"
NOT_FINISHED = "not finished"
STOPPED = "stopped"
TESTS_FAIL = "tests fail"
NO_CHANGE = "no file changed"


@dataclass(frozen=True)
class Facts:
    """What a run recorded. *broke_off* says why it stopped before its end, ""
    when it did not, and *denied* names the calls nobody could allow. *red* holds a phrase for every test run that failed and was
    not green since, *deleted* the test files that failed and are gone. *cut* says how the last test run was stopped before its end.
    *change_owed* is True when the task asks for a change and nothing that can
    make one ran. *tests_pass* and *not_tested* (a reason) describe the state of
    the changed code."""
    broke_off: str = ""
    stopped: bool = False
    denied: str = ""
    red: tuple[str, ...] = ()
    deleted: str = ""
    cut: str = ""
    change_owed: bool = False
    tests_pass: bool = False
    not_tested: str = ""


@dataclass(frozen=True)
class RunEnd:
    """The end of a run: *end* is one of the names above, *facts* what it was
    decided from."""
    end: str
    facts: Facts

    @property
    def ok(self) -> bool:
        return self.end == FINISHED

    def notes(self) -> str:
        """The lines the answer ends with, each in square brackets after an
        empty line. Failing tests are named whatever the end is."""
        facts, said = self.facts, []
        if facts.denied and self.end == NOT_FINISHED:
            said.append(f"not finished: {facts.denied} needed a yes and nobody could give it")
        if facts.red:
            said.append(f"tests fail: {'; '.join(facts.red)}")
        if facts.cut:
            said.append(f"the tests did not finish: {facts.cut}")
        if facts.deleted:
            said.append(f"failed and then deleted: {facts.deleted}")
        if self.end == NO_CHANGE:
            said.append("no file changed, although the task asks for a change")
        if self.end == FINISHED and not said:
            if facts.tests_pass:
                said.append("tests pass")
            elif facts.not_tested:
                said.append(f"not tested: {facts.not_tested}")
        return "".join(f"\n\n[{line}]" for line in said)


def decide(facts: Facts) -> RunEnd:
    """The end of a run with *facts*. The first that holds wins: stopped by the
    person, broken off, a red or unfinished test run, a change that is owed; any
    other run is finished."""
    if facts.stopped:
        end = STOPPED
    elif facts.broke_off or facts.denied:
        end = NOT_FINISHED
    elif facts.red or facts.cut:
        end = TESTS_FAIL
    elif facts.change_owed:
        end = NO_CHANGE
    else:
        end = FINISHED
    return RunEnd(end, facts)


_QUOTE_MAX = 80
_TESTS = (r"(?:(?:any|all|some)\s+(?:of\s+)?)?(?:(?:the|your|my|our|these|those)\s+)?(?:unit\s+)?"
          r"(?:tests?|test\s+suite|suite)|pytest|jest|vitest|unittest|(?:npm|cargo|go)\s+test")
_EVERYTHING = (r"anything|(?:any|all)\s+(?:code|commands?|programs?|scripts?)|(?:the\s+)?code|commands"
               r"|" + _TESTS)
_ENDS = (r"(?=\s*(?:$|[.!?;:,)-]|\b(?:and|or|else|yet|now|again|until\s+I|here|at\s+all|because|as|since"
         r"|for\s+(?:now|me)|before\s+I)\b))")
_ORDER = re.compile(
    r"(?:^|[,;:(-]\s?|\b(?:please|and|but|also|just|then|so|now)\s)"
    r"(?P<order>(?:do\s?not|don't|never|no\sneed\sto)\s"
    r"(?:(?:ever|actually|also|even|try\sto|attempt\sto|start\sor)\s)?(?:run|execute|test)\b"
    r"(?:\s(?:" + _EVERYTHING + r"|(?P<them>them|it)))?" + _ENDS + ")", re.IGNORECASE)
_WITHOUT = re.compile(r"\bwithout\s(?:running|executing|testing)(?:\s(?:" + _EVERYTHING + r"))?" + _ENDS,
                      re.IGNORECASE)
# A sentence that starts so states or asks something or sets a condition.
_NO_ORDER = re.compile(r"(?:if|when|whenever|while|unless|once|why|how|what|where|who|does|is|are)\b",
                       re.IGNORECASE)
# Before "without ...": the sentence tells the agent what to do, and nothing in it
# describes what a program or a user does.
_DESCRIBES = re.compile(
    r"\b(?:that|which|who|so|if|when|where|can|could|should|will|would|may|to|lets?|allows?|supports?"
    r"|option|flag|switch|mode|button|way|able|possible|passes|works|runs|shows|exits)\b", re.IGNORECASE)
_LOG_LINE = re.compile(r"(?:[>|#$]|\d{4}-\d\d|\[|(?:\w+\s)?(?:ERR!|error|warning|warn|info|debug)\b)",
                       re.IGNORECASE)
_LIFTS = re.compile(
    r"(?:^|[,.;:!]\s?|\b(?:now|please|and|then|ok|okay|can)\s)(?:re-?)?run\s"
    r"(?:(?:all|of|the|my|your|our|these|unit|full|whole)\s){0,4}"
    r"(?:tests?|suite|pytest|it|them|everything)\b", re.IGNORECASE)


def _own_sentences(request: str) -> list[str]:
    """The sentences of *request* without code blocks, quoted text and log lines,
    each with single spaces."""
    text = re.sub(r"```.*?(?:```|\Z)", "\n", str(request or ""), flags=re.DOTALL)
    found = []
    for line in text.replace("\u2019", "'").splitlines():
        line = " ".join(line.split())
        if line and not _LOG_LINE.match(line):
            line = re.sub(r'"[^"]*"', '""', line).replace("`", "")
            found += re.split(r"(?<=[.!?]) ", line)
    return found


def no_run_order(request: str) -> str:
    """The words with which *request* says to run nothing or no tests, up to the
    end of their sentence and at most 80 characters, else "". An order about one
    named thing ("do not run the migrations"), a condition, a description ("shows
    the plan without executing commands") and a statement ("the tests don't run on
    Windows") are none."""
    from .agent.constants import _ACTION_VERBS
    for sentence in _own_sentences(request):
        if _NO_ORDER.match(sentence):
            continue
        found = _ORDER.search(sentence)
        if found and found["them"] and not re.search(
                r"\b(?:tests?|suite)\b", sentence[:found.end()], re.IGNORECASE):
            found = None
        if found and re.search(r"\bonly\b.*test", sentence[found.end():], re.IGNORECASE):
            continue
        start = found.start("order") if found else -1
        if found is None and (found := _WITHOUT.search(sentence)):
            lead = sentence[:found.start()]
            told = {w.strip(",:").lower() for w in lead.split()[:3]} & _ACTION_VERBS
            start = found.start() if told and not _DESCRIBES.search(lead) else -1
        if start >= 0:
            words = sentence[start:].lstrip("- ")
            return words if len(words) <= _QUOTE_MAX else words[:_QUOTE_MAX - 3].rstrip() + "..."
    return ""


def order_after(message: str, order: str) -> str:
    """The order to run nothing that holds after the person's further *message*:
    its own, none when it asks to run the tests, else *order*."""
    own = no_run_order(message)
    if own or not any(_LIFTS.search(sentence) for sentence in _own_sentences(message)):
        return own or order
    return ""
