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
# An order starts its clause; "without running" may stand anywhere. What must not
# run is everything: nothing named, or tests, code, commands in general.
_NO_RUN_ORDER = re.compile(
    r"(?:(?:^|[.!?;:,(\n-])\s*|\b(?:please|and|but|also|just|then|so|you)\s+)"
    r"(?P<order>(?:do\s+not|don'?t|never|no\s+need\s+to)\s+"
    r"(?:(?:ever|actually|also|even|try\s+to|attempt\s+to)\s+)?(?:run|execute|test)\b%s)"
    r"|(?P<without>\bwithout\s+(?:running|executing|testing)\b%s)" % ((
        r"(?=\s*(?:$|[.!?;:,)\n])"
        r"|\s+(?:it|this|that|anything|(?:(?:any|the|your|my|our|all)\s+)?(?:unit\s+)?"
        r"(?:tests?|test\s+suite|suite|code|commands?|programs?|scripts?))"
        r"(?=\s*(?:$|[.!?;:,)\n]|\b(?:and|or|else|yet|now|again|for|until|before|here)\b)))",) * 2),
    re.IGNORECASE)


def no_run_order(request: str) -> str:
    """The words with which *request* says to run nothing, up to the end of their
    sentence and at most 80 characters, else "". An order about one named thing
    ("do not run the migrations") and a statement ("the tests don't run on
    Windows") are none."""
    text = str(request or "")
    found = _NO_RUN_ORDER.search(text)
    if found is None:
        return ""
    start = max(found.start("order"), found.start("without"))
    words = " ".join(re.split(r"(?<=[.!?])\s|\n", text[start:], maxsplit=1)[0].split())
    return words if len(words) <= _QUOTE_MAX else words[:_QUOTE_MAX - 3].rstrip() + "..."
