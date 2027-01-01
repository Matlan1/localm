# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a coder run ended, from what the run recorded.

:func:`decide` turns the :class:`Facts` of a run into one :class:`RunEnd`. The
words of the model's answer are no fact. :func:`no_run_order` reads the one thing
taken from the person's request: an order to run nothing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .orders import lifts, orders as orders_in

FINISHED = "finished"
NOT_FINISHED = "not finished"
STOPPED = "stopped"
TESTS_FAIL = "tests fail"
NO_CHANGE = "no file changed"
NONE_FAILED = "the tests ran and none failed"

# Why a run broke off whose reply only repeated itself, twice in a row.
REPEATING = "the model only repeated itself"


class Said(str):
    """A sentence with the *parts* it was made from, for a page that says it in its own words."""

    def __new__(cls, sentence: str, **parts):
        self = super().__new__(cls, sentence)
        self.__dict__.update(parts)
        return self


# Every reason: its group and its sentence, which names at most three names.
REASONS = {
    "order": ("order", 'your task says "{}"'),
    "nothing": ("nothing", '"run nothing" is on'),
    "denied": ("denied", "running tests was not allowed"),
    "checks": ("denied", "running the project's checks was not allowed"),
    "missing": ("missing", "{} is not installed"),
    "script": ("broken", "the project has no {}"),
    "command": ("broken", "the test command could not run as written"),
    "skipped": ("skipped", "every test was skipped"),
    "none": ("none", "no test was found"),
    "proved nothing": ("none", "{}"),
    "uncovered": ("uncovered", "no test found for {}"),
    "changed": ("changed", "{} changed after the last test run began"),
    "off": ("off", "no tests ran"),
    "late": ("late", "no test ran after the last change"),
    "partial": ("unsure", "the last test run is not known to cover {}"),
    "own run": ("unsure", "nothing is known of {}"),
    "unread": ("unsure", "the result of the last test run could not be read"),
    "not again": ("again", "{} failed before and did not run again"),
    "gone": ("gone", "{} failed before and could not be found again"),
    "unsure again": ("counted", "not known whether {} ran again (tests are skipped or missing)"),
    "passed again": ("alone", "{} failed, then passed alone; the whole test run was not repeated"),
    "only checks": ("checks", "{} only checks the code and runs no tests"),
    "not known": ("unsure", "`{}` ended with an error or showed a failure; whether tests failed is not known"),
    "cut off": ("unsure", "`{}` was stopped before its end; whether tests failed is not known"),
    "unknown change": ("unsure", "it is not known whether a file changed since the last test run began"),
    "large": ("unsure", "the folder is too large to see whether a file changed since the last test run"),
}


def changed_after_failing(files) -> str:
    """The sentence about the test *files* that failed and lost an assertion since."""
    shown = ", ".join([*files[:3], *([f"{len(files) - 3} more"] if len(files) > 3 else [])]).rsplit(", ", 1)
    return f"{' and '.join(shown)} {'was changed after it' if len(files) == 1 else 'were changed after they'} failed"


def checks_taken(files) -> str:
    """The sentence about the test *files* that have fewer checks than before the task, or a test switched off."""
    return f"checks were removed or switched off in {', '.join(files[:3])}" + (f" and {len(files) - 3} more" if len(files) > 3 else "")


def changed_by_check(name: str, build: bool, files) -> str:
    """The sentences about the *files* that changed while the check *name* ran, which goes through the *build* of the
    project or not."""
    shown = ", ".join([*files[:5], *([f"{len(files) - 5} more"] if len(files) > 5 else [])])
    return (f"While {name} ran, files changed: {shown}. This can come from the project's own {'build' if build else 'settings'}, "
            "or from somebody who saved them meanwhile.")


def reason(kind: str, *names: str) -> Said:
    """The reason *kind* of :data:`REASONS` about *names*, with its parts *group* and *names*."""
    group, sentence = REASONS[kind]
    more = f" and {len(names) - 3} more" if len(names) > 3 and group in ("again", "gone", "counted", "alone") else ""
    return Said(sentence.format(", ".join(names[:3]) + more), group=group, names=names)


@dataclass(frozen=True)
class Facts:
    """What a run recorded. *broke_off* says why it stopped before its end, ""
    when it did not, and *denied* names the calls nobody could allow. *red* holds a phrase for every test run that failed and was
    not green since (parts: the *tests* by name, *old* when they failed before the task, *stale* when a file changed
    since), *deleted* the test files that failed and are gone, *weaker* those that lost an assertion since, *taken* the test files with fewer checks than before the task, and
    *touched* the places changed since in test files that failed.
    *cut* says how the last test run was stopped before its end.
    *change_owed* is True when the task asks for a change and nothing that can
    make one ran. *tests_pass* and *not_tested* (a reason) describe the state of
    the changed code, *unnamed* is True when the tests ran without a word which of them passed, *of_change* names the test files of the
    change when only these ran, and *others* says how many did not. *every* is
    the number of test files after the person let all tests run and all of them passed, and *halted* is True when they let all tests run
    and stopped that. *never_written* names the files whose writing was cut off and
    that are not there. *answer* is what is wrong with the final answer
    (:func:`broken_answer`), *delivered* is True when the run changed a file, and *acted*
    when it did something else for a request that is no question, or said something
    before it ended without a word. *left* names the places of refused edits that nobody
    made or called not needed, *left_asked* is True when the model was asked about one of them.
    *named* is where a name that was taken away still stands, which keeps no run from finishing.
    *by_check* holds, for each check during which files changed, its name, whether it goes through the build, and these files.
    *not_built* holds the problems a compile check named that keep the code from compiling, and *not_checked* what the
    checks of the project did not look at, each with why.
    *no_job* is not "" when regular work was asked for and nothing is set up: "other" when the
    model turned to the system's scheduler, else "none". *unneeded* names the scripts of the task
    that the job it set up does not need. *barred* says what the task needed and the run may not do."""
    broke_off: str = ""
    stopped: bool = False
    denied: str = ""
    red: tuple[Said, ...] = ()
    deleted: tuple[str, ...] = ()
    cut: str = ""
    change_owed: bool = False
    tests_pass: bool = False
    not_tested: str = ""
    weaker: tuple[str, ...] = ()
    taken: tuple[str, ...] = ()
    never_written: tuple[str, ...] = ()
    answer: str = ""
    delivered: bool = False
    acted: bool = False
    left: tuple[str, ...] = ()
    left_asked: bool = False
    named: tuple[str, ...] = ()
    no_job: str = ""
    unnamed: bool = False
    of_change: tuple[str, ...] = ()
    others: int = 0
    every: int = 0
    halted: bool = False
    touched: tuple[str, ...] = ()
    unneeded: tuple[str, ...] = ()
    by_check: tuple[tuple[str, bool, tuple[str, ...]], ...] = ()
    not_built: str = ""
    not_checked: tuple[str, ...] = ()
    barred: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunEnd:
    """The end of a run: *end* is one of the names above, *facts* what it was
    decided from."""
    end: str
    facts: Facts

    @property
    def ok(self) -> bool:
        return self.end == FINISHED

    @property
    def answer(self) -> str:
        """What to say is wrong with the final answer, a key of ``_ANSWER``, else "".
        A run that stopped before its answer says so itself, and one that changed a
        file needs no closing text."""
        facts = self.facts
        quiet = facts.stopped or facts.broke_off or facts.answer == "empty" and facts.delivered
        return "" if quiet else facts.answer

    def notes(self) -> str:
        """The lines the answer ends with, each in square brackets after an
        empty line. What kept the run from finishing stands in one line, and at the end when
        the run counts as finished all the same (a goal that is met). Failing tests are named
        whatever the end is."""
        facts, said, kept = self.facts, [], []
        if facts.denied:
            kept.append(f"{facts.denied} needed a yes and nobody could give it")
        kept += facts.barred
        if facts.never_written:
            one = len(facts.never_written) == 1
            kept.append(', '.join(facts.never_written)
                        + (" was cut off while it was written and does not exist" if one
                           else " were cut off while they were written and do not exist"))
        missing = [_NO_JOB] if facts.no_job else []
        if facts.left:
            missing.insert(0, "refused edits were never made, still with the old text: " + "; ".join(facts.left[:10])
                           + (f" and {len(facts.left) - 10} more" if len(facts.left) > 10 else ""))
        kept += missing
        if facts.not_built:
            kept.append(f"the code does not compile: {facts.not_built}")
        if self.answer:
            kept.append(_ANSWER[self.answer])
        if kept and self.end == NOT_FINISHED:
            said.append("not finished: " + "; ".join(kept))
        if facts.red:
            said.append(f"tests fail: {'; '.join(facts.red)}")
        if facts.cut:
            said.append(f"the tests did not finish: {facts.cut}")
        if facts.halted:
            said.append("stopped before all tests had run")
        if facts.deleted:
            said.append(f"failed and is no longer there: {', '.join(facts.deleted)}")
        if self.end == FINISHED and not said:
            if facts.tests_pass:
                said.append(_tests_said(facts))
            elif facts.not_tested:
                said.append(str(facts.not_tested) if getattr(facts.not_tested, "group", "") == "off" else f"not tested: {facts.not_tested}")
        if self.end == FINISHED and facts.taken and not said:
            said.append(checks_taken(facts.taken))
        elif self.end == FINISHED and said and (facts.weaker or facts.taken):
            said[-1] += ", but " + ", and ".join([*([checks_taken(facts.taken)] if facts.taken else []), *(
                [changed_after_failing(facts.weaker)] if facts.weaker else [])]) + (
                f": check that the changes in {', '.join(facts.touched)} are what you asked for" if facts.touched else "")
        elif self.end == FINISHED and said and facts.touched:
            said[-1] += f", with changes in {', '.join(facts.touched)} after a failed test run: check that they are what you asked for"
        if self.end == FINISHED:
            said += kept
        elif self.end != NOT_FINISHED:
            said += missing
            said += [_ANSWER[self.answer]] if self.answer else []
        if self.end == NO_CHANGE:
            said.append("no file changed, although the task asks for a change")
        if facts.named:
            said.append(f"a name that was taken away still stands at: {'; '.join(facts.named[:10])}"
                        + (f" and {len(facts.named) - 10} more" if len(facts.named) > 10 else ""))
        said += dict.fromkeys(changed_by_check(*one) for one in facts.by_check)
        if facts.not_checked:
            said.append(f"not checked: {'; '.join(facts.not_checked)}")
        return "".join(f"\n\n[{line}]" for line in said)

    def tests(self) -> dict:
        """What the run knows about its tests, for a page: *red* (the parts of each), *cut*, *gone*
        *weaker* and *taken* (files), *passed*, *touched* (places), *unnamed* (it is not known which passed), and *why* it is not tested (its parts and its *text*);
        *repeating* is True when it broke off because the model only repeated itself,
        *answer* is what is wrong with the final answer, *left* where refused edits are missing, *by_check* the files that changed while a check ran."""
        facts, why = self.facts, self.facts.not_tested
        short = [name.split("::", 1)[-1] for red in facts.red for name in vars(red)["tests"]]
        red = [{**vars(red), "tests": [tail if short.count(tail := name.split("::", 1)[-1]) == 1 else name
                                       for name in vars(red)["tests"]]} for red in facts.red]
        return {"red": red, "cut": bool(facts.cut),
                "gone": list(facts.deleted), "weaker": list(facts.weaker), "taken": list(facts.taken), "touched": list(facts.touched), "passed": facts.tests_pass, "unnamed": facts.tests_pass and facts.unnamed,
                "of_change": list(facts.of_change), "others": facts.others, "every": facts.every, "halted": facts.halted,
                "repeating": facts.broke_off == REPEATING, "answer": self.answer, "left": list(facts.left), "named": list(facts.named), "no_job": bool(facts.no_job), "not_built": bool(facts.not_built),
                "not_checked": list(dict.fromkeys(re.split(" did not check | was not started", said)[0] for said in facts.not_checked)),
                "unneeded": list(facts.unneeded), "by_check": list(dict.fromkeys(file for *_, files in facts.by_check for file in files)),
                "why": {"text": str(why), **getattr(why, "__dict__", {})} if why else None}


def end_of(agent) -> str:
    """How the last run of *agent* ended, in the word every surface gives a program:
    ``finished``, ``tests fail``, ``not finished`` or ``stopped``. A run that changed
    no file although it had to is ``not finished``."""
    end = getattr(getattr(agent, "_run_end", None), "end", None)
    if not isinstance(end, str):
        return FINISHED if getattr(agent, "last_run_ok", True) else NOT_FINISHED
    return NOT_FINISHED if end == NO_CHANGE else end


def end_in(result: dict, child=None) -> str:
    """:func:`end_of` for a background sub-agent's recorded *result*; one that names
    no end goes by its ``ok``, then by the *child* itself. A child that raised did
    not finish."""
    if result.get("error"):
        return NOT_FINISHED
    return result.get("end") or (
        end_of(child) if result.get("ok") is None
        else FINISHED if result["ok"] else NOT_FINISHED)


def verdict(end: str) -> str:
    """What the model that sent off a sub-agent reads about its *end*, followed by
    the turns it took."""
    return {FINISHED: "finished in", STOPPED: "was stopped after",
            TESTS_FAIL: "finished its work, but tests fail, in"}.get(
                end, "DID NOT COMPLETE its task, stopping after")


def _tests_said(facts: Facts) -> str:
    """The words for tests that passed: all of them, or those of the changed files."""
    if facts.every and not facts.unnamed:
        return f"all tests pass ({facts.every} test file{'s' if facts.every != 1 else ''})"
    if not facts.of_change:
        return NONE_FAILED if facts.unnamed else "tests pass"
    from .change_tests import names
    files = names(facts.of_change)
    left = f"; {facts.others} other test file{'s' if facts.others != 1 else ''} did not run" if facts.others else ""
    return (f"the tests of the changed files ran and none failed: {files}" if facts.unnamed
            else f"tests of the changed files pass: {files}") + left


_NO_JOB = "no scheduled job was set up"
_ANSWER = {"cut": "the answer is cut off", "held": "the answer was held back by a content filter",
           "error": "the answer broke off with an error of the server", "empty": "there is no final answer"}
_BROKEN = {"length": "cut", "model_context_window_exceeded": "cut", "content_filter": "held",
           "refusal": "held", "error": "error"}


def broken_answer(text: str, finish: str) -> str:
    """What is wrong with the final answer *text* of a reply that ended for the reason
    *finish*: a key of ``_ANSWER``, "" for a whole answer."""
    return _BROKEN.get(finish) or ("" if text.strip() else "empty")


def decide(facts: Facts) -> RunEnd:
    """The end of a run with *facts*. The first that holds wins: stopped by the
    person, broken off, a red or unfinished test run, an edit the model was asked about and
    never made or a job that is missing, a change that is owed, a broken answer when nothing
    else came of the run; any other run is finished."""
    if facts.stopped:
        end = STOPPED
    elif facts.broke_off or facts.denied or facts.barred or facts.never_written:
        end = NOT_FINISHED
    elif facts.red or facts.cut:
        end = TESTS_FAIL
    elif facts.left_asked or facts.no_job == "other" or facts.not_built:
        end = NOT_FINISHED
    elif facts.change_owed:
        end = NO_CHANGE
    elif facts.answer and not (facts.delivered or facts.acted):
        end = NOT_FINISHED
    else:
        end = FINISHED
    return RunEnd(end, facts)


_QUOTE_MAX = 80
_TESTS = (r"(?:(?:any|all|some)\s+(?:of\s+)?)?(?:(?:the|your|my|our|these|those)\s+)?(?:unit\s+)?"
          r"(?:tests?|test\s+suite|suite)")
_EVERYTHING = (r"anything|(?:any|all)\s+(?:code|commands?|programs?|scripts?)|(?:the\s+)?code|commands"
               r"|" + _TESTS)
_ENDS = (r"(?=\s*(?:$|[.!?;:,)-]|\b(?:and|or|else|yet|now|again|until\s+I|here|at\s+all|because|as(?!\s+(?:an?\s+(?:\w+\s+)?)?(?:root|admin\w*|sudo|user)\b)|since"
         r"|for\s+(?:now|me)|before\s+I|while\s+doing\s+(?:it|that))\b))")
_ORDER = re.compile(
    r"^(?:(?:please|ok|so),?\s)?(?P<nothing>run\snothing)(?=(?:\sat\sall)?(?:[.!]*$|,\s(?:just|only)\s(?:edit|change|fix|write|read|look)\b))|(?:^|[,;:(-]\s?|\b(?:please|and|but|also|just|then|so|now)\s)"
    r"(?P<order>(?:do\s?not|don'?t|never|no\sneed\sto|^you\smust(?:\snot|n'?t)|^I\s(?:do\snot|don'?t)\swant\syou\sto)\s"
    r"(?:(?:ever|actually|also|even|try\sto|attempt\sto|start\sor)\s)?(?:run|execute|test|(?:start|launch)(?=\s(?:any|the\s(?:unit\s)?test)))\b"
    r"(?:\s(?:" + _EVERYTHING + r"|(?P<them>them|it)|(?P<tool>[\w:-]+(?:\s+[\w:-]+)??)(?:\s+run)?(?!\s+--test)))?" + _ENDS + ")", re.IGNORECASE)
# A sentence that starts so states or asks something or sets a condition.
_NO_ORDER = re.compile(r"(?:if|when|whenever|while|unless|once|why|how|what|where|who|does|is|are)\b",
                       re.IGNORECASE)
# What a sentence is about that describes a feature, not what the agent does.
_FEATURE = re.compile(r"\b(?:dry[- ]?run|flag|option|mode|switch|button|command[- ]line)\b", re.IGNORECASE)
_TESTS_NAMED = re.compile(r"\b(?:tests?|suite)\b", re.IGNORECASE)
_TEST_IN, _ONLY = re.compile("test", re.IGNORECASE), re.compile(r"\bonly\b", re.IGNORECASE)
_LOG_LINE = re.compile(r"(?:[>|#$]|\d{4}-\d\d|\[|(?:\w+\s)?(?:ERR!|error|warning|warn|info|debug)\b)",
                       re.IGNORECASE)
# Quoted text, each pair of marks in one style.
_QUOTED = re.compile('"[^"]*"|\u201e[^\u201e\u201c\u201d"]*[\u201c\u201d"]|\u201c[^\u201c\u201d]*\u201d|\u00bb[^\u00ab\u00bb]*\u00ab|\u00ab[^\u00ab\u00bb]*\u00bb')


def _own_sentences(request: str) -> list[str]:
    """The sentences of *request* without code blocks, quoted text and log lines,
    each with single spaces."""
    text = re.sub(r"```.*?(?:```|\Z)", "\n", unicodedata.normalize("NFC", str(request or "")), flags=re.DOTALL)
    found = []
    for line in text.replace("\u2019", "'").splitlines():
        line = " ".join(line.split())
        if line and not _LOG_LINE.match(line):
            line = _QUOTED.sub('""', line).replace("`", "")
            found += re.split(r"(?<=[.!?]) ", line)
    return found


def _is_test_tool(words: str) -> bool:
    """Whether *words* are the name of a test tool or the command that starts it, and
    nothing more."""
    from .testcalls import runner_call
    words = re.sub(r"\bnextest\b", "test", " ".join(words.lower().split()).rstrip(":-"))
    whole, shorter = [any(runner_call(lead + said) for lead in ("", "python -m "))
                      for said in (words, words.rpartition(" ")[0])]
    return whole and not shorter


@dataclass(frozen=True)
class Order:
    """An order to run nothing in its *words*, false when there is none. *tests* is True
    when it is about tests only, *named* are the words of an order that holds with it and
    names a test program."""
    words: str = ""
    tests: bool = False
    named: str = ""

    def __bool__(self) -> bool:
        return bool(self.words)


def no_run_order(request: str) -> Order:
    """The words with which *request* says to run nothing or no tests, up to the
    end of their sentence and at most 80 characters, else "". An order about one
    named thing ("do not run the migrations"), a condition, "without ..." and a
    statement ("the tests don't run on Windows") are none. One about everything goes
    before one about tests only. English is read here, German, Spanish and French in
    orders.py."""
    orders, named = [], ""

    def add(sentence: str, start: int, tests: bool, tool: str) -> None:
        nonlocal named
        words = sentence[start:start + _QUOTE_MAX + 1]
        words = words if len(words) <= _QUOTE_MAX else words[:_QUOTE_MAX - 3].rstrip() + "..."
        orders.append((tests, words))
        named = named or (words if tool else "")

    for sentence in _own_sentences(request):
        about, feature = _TESTS_NAMED.search(sentence), _FEATURE.search(sentence)
        last = max((m.start() for m in _TEST_IN.finditer(sentence)), default=-1)
        only = max((m.start() for m in _ONLY.finditer(sentence) if m.end() <= last), default=-1)     # "only ... test"
        for found in () if _NO_ORDER.match(sentence) else _ORDER.finditer(sentence):
            if found["them"] and not (about and about.end() <= found.end()):
                continue
            if found["tool"] and not _is_test_tool(found["tool"]):
                continue
            tests = bool(found["tool"] or re.search(r"test|suite", found["order"] or "", re.IGNORECASE))
            if feature and feature.end() <= found.start() and not tests or only >= found.end():
                continue
            add(sentence, found.start("order" if found["order"] else "nothing"), tests, found["tool"])
        for said in orders_in(sentence):
            if not said.tool or _is_test_tool(said.tool):
                add(sentence, *said)
    tests, words = min(orders, key=lambda order: order[0], default=(False, ""))
    return Order(words, tests, named)


def named_order(order: Order) -> Order:
    """What is left of *order* when the person asks to keep fixing: the part that names a
    test program."""
    return Order(order.named, True, order.named)


def order_after(message: str, order: Order) -> Order:
    """The order to run nothing that holds after the person's further *message*:
    its own, and *order* with it unless the message asks to run the tests."""
    own = no_run_order(message)
    if lifts(unicodedata.normalize("NFC", message)):
        return own
    first = order if order and (not own or own.tests and not order.tests) else own
    return Order(first.words, first.tests, own.named or order.named)
