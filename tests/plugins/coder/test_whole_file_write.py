# SPDX-License-Identifier: AGPL-3.0-or-later
"""A write_file that would lose text of an existing file does not run: lines
that are not in the model's context are never dropped by it, and a file is only
replaced by a much shorter one when the call says so with ``allow_shrink``."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml

_OLD = "".join(f"value_number_{i:03d} = compute_value({i})\n" for i in range(80))


def _lines(a: int, b: int) -> str:
    return "".join(_OLD.splitlines(keepends=True)[a:b])


def _run(tmp_path: Path, replies: list, *, old: str = _OLD, **kwargs):
    target = tmp_path / "mod.py"
    target.write_bytes(old.encode("utf-8"))
    backend = _Backend([*replies, "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None, **kwargs)
    agent.run_task("change mod.py")
    return target, agent


def _read(**args) -> str:
    return _xml("read_file", path="mod.py", **args)


def _write(content: str, **args) -> str:
    return _xml("write_file", path="mod.py", content=content, **args)


def _results(agent) -> str:
    return "\n".join(_texts(agent, "user"))


def test_a_rewrite_without_reading_the_file_changes_nothing(tmp_path):
    target, agent = _run(tmp_path, [_write("replaced = True\n" + _lines(0, 40))])
    assert target.read_text() == _OLD
    assert "not in your context" in _results(agent)


def test_a_rewrite_of_a_partly_read_file_changes_nothing(tmp_path):
    new = _lines(0, 20) + "added = 1\n" + _lines(20, 40)
    target, agent = _run(tmp_path, [_read(limit=40), _write(new, allow_shrink=True)])
    assert target.read_text() == _OLD
    assert "not in your context" in _results(agent)


def test_a_read_in_the_same_reply_as_the_write_does_not_count(tmp_path):
    target, _agent_ = _run(tmp_path, [_read() + "\n" + _write("replaced = True\n")])
    assert target.read_text() == _OLD


def test_a_read_dropped_from_the_context_no_longer_counts(tmp_path):
    target = tmp_path / "mod.py"
    target.write_bytes(_OLD.encode("utf-8"))
    backend = _Backend([_read(), "Read it.", _write(_lines(0, 70)), "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("look at mod.py")
    agent._messages[:] = [
        {**m, "content": "[Output dropped]"} if "value_number_079" in str(m["content"])
        else m for m in agent._messages]
    agent.run_task("change mod.py")
    assert target.read_text() == _OLD


def test_a_rewrite_of_a_file_read_whole_is_written_whole(tmp_path):
    new = _OLD.replace("compute_value(7)", "compute_value(700)") + "added = 1\n"
    target, _agent_ = _run(tmp_path, [_read(), _write(new)])
    assert target.read_text() == new


def test_a_file_read_in_slices_is_read_whole(tmp_path):
    new = _OLD + "added = 1\n"
    target, _agent_ = _run(
        tmp_path, [_read(limit=40), _read(offset=41, limit=40), _write(new)])
    assert target.read_text() == new


def test_a_much_shorter_rewrite_is_refused_without_allow_shrink(tmp_path):
    target, agent = _run(tmp_path, [_read(), _write(_lines(0, 50))])
    assert target.read_text() == _OLD
    text = _results(agent)
    assert "much shorter" in text and "allow_shrink" in text


@pytest.mark.parametrize("flag", [True, "true"])
def test_allow_shrink_applies_a_much_shorter_rewrite(tmp_path, flag):
    target, _agent_ = _run(tmp_path, [_read(), _write(_lines(0, 50), allow_shrink=flag)])
    assert target.read_text() == _lines(0, 50)


@pytest.mark.parametrize("flag", [False, "false", "", None])
def test_a_false_allow_shrink_does_not_apply_it(tmp_path, flag):
    target, _agent_ = _run(tmp_path, [_read(), _write(_lines(0, 50), allow_shrink=flag)])
    assert target.read_text() == _OLD


def test_the_model_can_rewrite_a_file_it_wrote_itself(tmp_path):
    first = "".join(f"first_value_{i} = {i}\n" for i in range(30))
    second = first.replace("first_value_3 = 3\n", "first_value_3 = 33\n")
    backend = _Backend([_xml("write_file", path="new.py", content=first),
                        _xml("write_file", path="new.py", content=second), "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write new.py")
    assert (tmp_path / "new.py").read_text() == second


def test_a_small_change_of_a_short_file_needs_no_flag(tmp_path):
    old = "a = 1\nb = 2\nc = 3\n"
    target, _agent_ = _run(tmp_path, [_read(), _write("a = 1\n")], old=old)
    assert target.read_text() == "a = 1\n"


def test_patch_mode_refuses_the_same_rewrite(tmp_path):
    target, agent = _run(tmp_path, [_write("replaced = True\n")], patch_mode=True)
    assert target.read_text() == _OLD
    assert not agent._patch_overlay.has_changes()


def test_a_file_the_model_wrote_earlier_in_the_same_reply_may_be_rewritten(tmp_path):
    first = "".join(f"first_value_{i} = {i}\n" for i in range(40))
    second = "".join(f"first_value_{i} = {i}\n" for i in range(20))
    backend = _Backend([_xml("write_file", path="n.py", content=first) + "\n"
                        + _xml("write_file", path="n.py", content=second, allow_shrink=True),
                        "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write n.py twice")
    assert (tmp_path / "n.py").read_text() == second
