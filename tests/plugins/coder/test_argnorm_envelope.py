# SPDX-License-Identifier: AGPL-3.0-or-later
"""A call object nested one level too deep (an ``args`` object written among
the arguments) gives its keys to the arguments, and never loses or overwrites
one: a key written both inside and beside it is reported, not guessed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from localm.plugins.coder.argnorm import bad_args_message, normalize_args
from localm.plugins.coder.parser import parse_tool_calls
from localm.plugins.coder.tools import TOOL_REGISTRY

PATCH = TOOL_REGISTRY["patch_file"]


@pytest.mark.parametrize("envelope", ["args", "arguments", "parameters"])
def test_a_nested_call_object_gives_its_keys_to_the_arguments(envelope):
    args, _ = normalize_args(PATCH, {envelope: {"diff": "d"}, "path": "a.py"})
    assert args == {"diff": "d", "path": "a.py"}
    assert bad_args_message("patch_file", PATCH, args) is None


def test_gemma_s_nested_call_runs_with_every_key():
    (call,) = parse_tool_calls(
        '<|tool_call>call:patch_file{args:{diff:"--- a/t.py"}, path:"t.py"}<tool_call|>',
        {"patch_file"})
    args, _ = normalize_args(PATCH, call.args, call.beside)
    assert args == {"diff": "--- a/t.py", "path": "t.py"}


def test_a_key_written_inside_and_beside_is_reported_not_guessed():
    sent = {"args": {"path": "in.py", "diff": "d"}, "path": "out.py"}
    args, _ = normalize_args(PATCH, sent)
    assert args == sent
    message = bad_args_message("patch_file", PATCH, args)
    assert message is not None and "Unknown: args" in message


def test_an_envelope_the_tool_declares_is_its_own_argument():
    tool = SimpleNamespace(params={"args": {"type": "object"}, "cmd": {"type": "string"}})
    args, _ = normalize_args(tool, {"args": {"x": 1}, "cmd": "run"})
    assert args == {"args": {"x": 1}, "cmd": "run"}


def test_a_non_object_envelope_is_left_as_sent():
    args, _ = normalize_args(PATCH, {"args": "diff text", "path": "a.py"})
    assert args == {"args": "diff text", "path": "a.py"}
