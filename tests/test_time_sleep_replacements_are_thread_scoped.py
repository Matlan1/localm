# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test that replaces ``time.sleep`` for the whole process must not let other
threads reach the replacement.

``monkeypatch.setattr(time, "sleep", recorder)`` swaps the sleep of every thread.
A daemon thread another test left running (the comgr temp watcher polls with
``time.sleep``) then calls the recorder, and the test asserts on a sleep its own
code never made. A replacement that records, counts, advances a clock or raises
is wrapped in ``tests._thread_sleep.own_thread_only``; a replacement that does
nothing at all (``lambda *a, **k: None``) records nothing and needs no wrapper.

The scan reads every test file and finds the replacement in the spellings used
here: ``setattr(time, "sleep", x)``, ``setattr(mod.time, "sleep", x)``,
``setattr("time.sleep", x)``, ``patch("time.sleep", x)``,
``patch.object(time, "sleep", x)`` and ``time.sleep = x``.
"""

from __future__ import annotations

import ast
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_WRAPPER = "own_thread_only"


def _is_time_module(node: ast.AST) -> bool:
    """``time`` or ``something.time``."""
    return ((isinstance(node, ast.Name) and node.id == "time")
            or (isinstance(node, ast.Attribute) and node.attr == "time"))


def _is_str(node: ast.AST, value: str) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def _is_time_sleep_target(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "sleep"
            and _is_time_module(node.value))


def _replacement_of_call(call: ast.Call) -> tuple[bool, ast.AST | None]:
    """(replaces time.sleep, the replacement or None when none is given)."""
    args = call.args
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    if args and _is_str(args[0], "time.sleep"):
        new = args[1] if len(args) > 1 else kw.get("new", kw.get("value"))
        return True, new
    if len(args) >= 2 and _is_time_module(args[0]) and _is_str(args[1], "sleep"):
        new = args[2] if len(args) > 2 else kw.get("new", kw.get("value"))
        return True, new
    return False, None


def _does_nothing(node: ast.AST | None) -> bool:
    return (isinstance(node, ast.Lambda)
            and isinstance(node.body, ast.Constant) and node.body.value is None)


def _wrapped(node: ast.AST | None) -> bool:
    return (isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Name) and node.func.id == _WRAPPER)
                 or (isinstance(node.func, ast.Attribute) and node.func.attr == _WRAPPER)))


def unwrapped_sleep_replacements(source: str) -> list[tuple[int, str]]:
    """(line, why) of every replacement of time.sleep that is neither a no-op nor
    wrapped in own_thread_only."""
    found: list[tuple[int, str]] = []
    tree = ast.parse(source)
    unobserved = {id(item.context_expr) for node in ast.walk(tree)
                  if isinstance(node, (ast.With, ast.AsyncWith))
                  for item in node.items if item.optional_vars is None}
    for node in ast.walk(tree):
        replacement: ast.AST | None
        if isinstance(node, ast.Call):
            hit, replacement = _replacement_of_call(node)
            if not hit:
                continue
        elif isinstance(node, ast.Assign) and any(_is_time_sleep_target(t) for t in node.targets):
            replacement = node.value
        else:
            continue
        if _wrapped(replacement) or _does_nothing(replacement):
            continue
        if replacement is None and id(node) in unobserved:
            continue  # ``with patch.object(x.time, "sleep"):`` keeps no handle to read the calls from
        what = "no replacement given (a mock records every call)" if replacement is None \
            else ast.unparse(replacement)
        found.append((node.lineno, what))
    return sorted(found)


def _test_files() -> list[Path]:
    return sorted(p for p in _TESTS.rglob("*.py") if p.name != Path(__file__).name)


def test_every_time_sleep_replacement_is_thread_scoped_or_does_nothing():
    offenders = {}
    for path in _test_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if "sleep" not in text:
            continue
        try:
            hits = unwrapped_sleep_replacements(text)
        except SyntaxError:
            continue
        if hits:
            offenders[path.relative_to(_TESTS.parent).as_posix()] = hits
    assert offenders == {}, (
        "these tests replace time.sleep for every thread with something that is not a no-op "
        "lambda; wrap it in tests._thread_sleep.own_thread_only so a daemon thread another "
        f"test left running cannot reach it: {offenders}")


def test_the_scan_sees_each_spelling_and_the_wrapper():
    bad = """
import time
from unittest import mock
def t(monkeypatch, cp):
    monkeypatch.setattr(time, "sleep", lambda s: rec.append(s))
    monkeypatch.setattr(cp.time, "sleep", rec.append)
    monkeypatch.setattr("time.sleep", sleeper)
    mock.patch("time.sleep")
    mock.patch.object(time, "sleep", fake)
    time.sleep = fake
    with mock.patch.object(time, "sleep") as slept:
        pass
"""
    assert [line for line, _ in unwrapped_sleep_replacements(bad)] == [5, 6, 7, 8, 9, 10, 11]
    good = """
import time
def t(monkeypatch, cp):
    monkeypatch.setattr(time, "sleep", own_thread_only(lambda s: rec.append(s)))
    monkeypatch.setattr("time.sleep", _ts.own_thread_only(fake))
    monkeypatch.setattr(cp.time, "sleep", lambda s: None)
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    monkeypatch.setattr(mod, "sleep", rec.append)
    with mock.patch.object(time, "sleep"):
        pass
"""
    assert unwrapped_sleep_replacements(good) == []
