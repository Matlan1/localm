# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-tokenizer guard is off on the llama.cpp builds that handle every guarded kind of
text, and on for every other build."""

from __future__ import annotations

import pytest

from localm.inference import pretokenizer_guard as guard
from localm.inference.backends.llamacpp import _sizing
from localm.setup_llama import pins

REAL = guard.CLEAN_BUILDS


@pytest.fixture
def runtime(monkeypatch):
    def make(system, build):
        monkeypatch.setattr(guard, "CLEAN_BUILDS", REAL)
        monkeypatch.setattr(guard.sys, "platform", system)
        if isinstance(build, Exception):
            def fails():
                raise build
            monkeypatch.setattr(_sizing, "loaded_runtime_build", fails)
        else:
            monkeypatch.setattr(_sizing, "loaded_runtime_build", lambda: build)
    return make


@pytest.mark.parametrize("system, build", [("win32", "b13683"), ("win32", "b13576"), ("linux", "b13683")])
@pytest.mark.parametrize("name", sorted(guard.UNSAFE_PRE_TYPES))
def test_on_a_build_that_was_shown_clean_nothing_is_refused(runtime, system, build, name):
    runtime(system, build)
    assert guard.load_refusal(name) is None and guard.hazard_note(name) is None
    guard.check_text(name, "a" * 200_000 + "7" * 5_000 + "\n" * 5_000)
    assert guard.can_split(name) is False


@pytest.mark.parametrize("system, build", [
    ("win32", "b13361"), ("linux", "b13361"), ("linux", "b13576"), ("darwin", "b13683"), ("win32", None),
    ("win32", "b99999"), ("win32", OSError("no marker"))])
def test_every_other_build_keeps_the_guard(runtime, system, build):
    runtime(system, build)
    assert "exaone-moe" in guard.load_refusal("exaone-moe")
    with pytest.raises(guard.PretokenizerUnsafeInputError):
        guard.check_text("tekken", "a" * 200_000)


def test_the_pinned_build_is_one_that_was_shown_clean():
    """After the pin moves: run every guarded name with long runs on it, then enter it."""
    for system in ("win32", "linux"):
        assert pins._PINNED_TAG in REAL[system]
