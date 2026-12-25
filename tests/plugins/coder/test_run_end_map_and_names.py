# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a run ends after Stop during its own tests and with a file it began and never
wrote, new files in the map of a large project, and file names that are not valid
Unicode. The real Agent runs; only the model's replies are written here."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from unittest.mock import patch

import pytest

from localm.audit import SessionMode
from localm.plugins.coder import indexer, session_tests
from localm.plugins.coder.indexer import ProjectMap
from localm.plugins.coder.tools.base import ToolResult
from localm.plugins.coder.tools.files import tool_read_file, tool_write_file
from localm.plugins.coder.tools.shell import tool_run_shell
from localm.textguard import compose, untrusted_span, untrusted_spans_of, written_out


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def make(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")

    def _make(mode=SessionMode.PRIVACY, **kwargs):
        from localm.plugins.coder.agent import Agent
        project = tmp_path / "project"
        project.mkdir()
        (project / "calc.py").write_text("x = 1\n", encoding="utf-8")
        agent = Agent(_StubBackend(), cwd=project, mode=mode, auto_approve=True,
                      self_verify=False, **kwargs)
        agent.can_force_tool_calls = lambda: False
        agent.events = []
        agent.on_event = agent.events.append
        return agent
    return _make


def _call(name: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "args": args}) + "\n</tool_call>\n"


def _cut(path: str) -> tuple[str, str]:
    """A write_file of *path* that ends in the middle of its third line."""
    return ('<tool_call>\n{"name": "write_file", "args": {"path": "' + path
            + '", "content": "x = 1\\ny = 2\\nz = ', "length")


def _replier(agent, replies, last="Done."):
    left = iter(replies)

    def _reply(*_args, **_kwargs):
        reply = next(left, last)
        text, agent._reply_finish = reply if isinstance(reply, tuple) else (reply, "stop")
        return text
    return _reply


def _run(agent, task: str, replies, last="Done.") -> str:
    with patch.object(agent, "_call_llm", side_effect=_replier(agent, replies, last)):
        return agent.run_task(task)


def _asked(agent) -> list[str]:
    return [m["content"] for m in agent._messages if m["role"] == "user"
            and "your write_file was cut off and the file does not exist" in str(m["content"])]


# ---------------------------------------------------------------------------
#  Stop during the tests of the run
# ---------------------------------------------------------------------------

def test_stop_during_the_own_tests_ends_the_run_as_stopped(make, monkeypatch):
    agent = make()
    (agent.cwd / "test_calc.py").write_text(
        "import time\nimport calc\n\n\ndef test_x():\n    time.sleep(60)\n    assert calc.x == 2\n",
        encoding="utf-8")
    real, stopped_at = session_tests.run_session_tests, []

    def _stop():
        stopped_at.append(time.monotonic())
        agent.request_stop()

    def _then_stop(*args, **kwargs):
        threading.Timer(1.0, _stop).start()
        return real(*args, **kwargs)
    monkeypatch.setattr(session_tests, "run_session_tests", _then_stop)
    answer = _run(agent, "Set x to 2 in calc.py", [
        _call("read_file", path="calc.py"),
        _call("edit_file", path="calc.py", old="x = 1", new="x = 2"), "Done."])
    assert stopped_at and time.monotonic() - stopped_at[0] < 20
    assert agent._run_end.end == "stopped" and agent.last_run_ok is False
    assert "no runner for" not in answer


# ---------------------------------------------------------------------------
#  A file that was cut off and never written
# ---------------------------------------------------------------------------

OTHER = _call("write_file", path="other.txt", content="a\n")
REST = _call("write_file", path="big.txt", start_line=3, content="z = 3\n")


@pytest.mark.parametrize("replies, last, ok", [
    ([_cut("big.txt"), OTHER, "Done."], "Done.", False),
    ([_cut("big.txt"), OTHER, "Done.", REST], "Done.", True),
    ([_cut("big.txt"), OTHER, "Done."], "[file not needed] It is all in other.txt.", True),
    ([_cut("big.txt"), OTHER, "Done."], "<think>\nDone without it.\n</think>\n\n**[file not needed]**\nAll done.", True),
    ([_cut("big.txt"), OTHER, "Done."], "Understood. [file not needed] It is all in other.txt.", True),
    ([_cut("big.txt"), OTHER, "Done."], "[not needed] It is all in other.txt.", True),
    ([_cut("big.txt"), OTHER, "Done.", "[file not needed]\n" + _call("read_file", path="other.txt")], "Done.", True),
    ([_cut("big.txt"), OTHER, "Done."], "It is needed, I cannot say [file not needed].", False),
    ([_cut("big.txt"), OTHER, "Done."], "An example:\n```\n[file not needed]\n```\n", False),
], ids=["ignored", "written", "not needed", "after reasoning", "after a sentence", "the short marker", "with a call",
        "marker inside a sentence", "marker inside code"])
def test_a_file_begun_and_never_written_is_asked_about_and_decides_the_end(make, replies, last, ok):
    agent = make()
    answer = _run(agent, "Write big.txt", replies, last=last)
    assert len(_asked(agent)) == 1
    assert agent.last_run_ok is ok, answer
    assert ("[not finished: big.txt was cut off while it was written and does not exist]" in answer) is not ok
    assert ok is False or "not needed]" not in answer


def test_the_marker_counts_when_the_conversation_was_shortened_since(make):
    agent = make()
    replies = _replier(agent, [_cut("big.txt"), OTHER, "Done.",
                               "[file not needed]\n" + _call("read_file", path="other.txt")])

    def _shortened_before_the_last(*args, **kwargs):
        if any("[file not needed]\n" in str(m["content"]) for m in agent._messages if m["role"] == "assistant"):
            agent._messages[:] = [{"role": "user", "content": "[summary] other.txt was written."}]
        return replies(*args, **kwargs)
    with patch.object(agent, "_call_llm", side_effect=_shortened_before_the_last):
        answer = agent.run_task("Write big.txt")
    assert len(agent._messages) < 5 and agent.last_run_ok is True, answer


def test_a_reply_that_is_only_the_marker_gives_the_answer_from_before_the_question(make):
    answer = _run(make(), "Write big.txt", [_cut("big.txt"), OTHER, "It is all in other.txt."],
                  last="[file not needed]")
    assert answer.startswith("It is all in other.txt.")


def test_a_dropped_file_belongs_to_its_own_task_of_a_session(make):
    agent = make()
    with patch.object(agent, "_call_llm", side_effect=_replier(
            agent, [_cut("big.txt"), OTHER, "Done.", "[file not needed] It is in other.txt."])):
        agent.chat("Write big.txt")
        assert agent.last_run_ok is True and len(_asked(agent)) == 1
        for later in ("What does calc.py do?", "Thanks, that is all"):
            agent.chat(later)
            assert agent.last_run_ok is True and len(_asked(agent)) == 1


def test_a_task_with_five_dropped_files_is_asked_once_for_all_of_them(make):
    agent = make()
    names = [f"part{i}.txt" for i in range(5)]
    replies = [step for i, name in enumerate(names) for step in (
        _cut(name), _call("write_file", path=f"other{i}.txt", content=f"{i}\n"))]
    answer = _run(agent, "Write five files", replies)
    assert len(_asked(agent)) == 1 and all(name in _asked(agent)[0] for name in names)
    assert agent.last_run_ok is False
    assert f"[not finished: {', '.join(names)} were cut off while they were written and do not exist]" in answer


def test_a_file_dropped_after_the_question_is_not_asked_about_again(make):
    agent = make()
    _run(agent, "Write them", [_cut("one.txt"), OTHER, "Done.", _cut("two.txt"), OTHER, "Done."])
    assert len(_asked(agent)) == 1 and agent.last_run_ok is False


def test_a_file_written_at_once_after_the_cut_is_not_asked_about(make):
    agent = make()
    _run(agent, "Write big.txt", [_cut("big.txt"), REST])
    assert not _asked(agent) and agent.last_run_ok is True


def test_plan_mode_is_not_asked_to_write(make):
    agent = make()
    agent.set_plan_mode(True)
    _run(agent, "Say how you would write big.txt", [_cut("big.txt"), "Done."])
    assert not _asked(agent)


# ---------------------------------------------------------------------------
#  New files in the map of a large project
# ---------------------------------------------------------------------------

@pytest.fixture
def large(tmp_path):
    root = tmp_path / "large"
    for i in range(6):
        folder = root / f"d{i % 3}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"m{i}.py").write_text("x = 1\n", encoding="utf-8")
    return root


def _start(root, cache, **kwargs):
    pm = ProjectMap.build(root, max_files=2, cache_path=cache, **kwargs)
    pm.file_count()
    return pm


def test_a_new_file_beside_recorded_ones_is_seen_at_the_next_start(large, tmp_path):
    cache = tmp_path / "map.json"
    assert _start(large, cache).files_capped
    (large / "d2" / "new.py").write_text("y = 1\n", encoding="utf-8")
    pm = _start(large, cache)
    assert pm.from_cache and "d2/new.py" in pm.unindexed_paths and pm.file_count() == 2


def test_a_walk_that_was_cut_short_calls_no_file_new(large, tmp_path):
    pm = ProjectMap.build(large, max_files=2)
    pm.walk_capped = True
    (large / "d2" / "new.py").write_text("y = 1\n", encoding="utf-8")
    pm.mark_dirty()
    pm.file_count()
    assert "d2/new.py" not in pm.unindexed_paths


def test_a_map_that_is_loaded_every_day_is_built_again_after_a_week(large, tmp_path, monkeypatch):
    cache, now, day = tmp_path / "map.json", [time.time()], 24 * 3600
    monkeypatch.setattr(indexer.time, "time", lambda: now[0])
    _start(large, cache)
    (large / "fresh").mkdir()
    (large / "fresh" / "n.py").write_text("y = 1\n", encoding="utf-8")
    loaded = []
    for _ in range(10):
        now[0] += day
        pm = _start(large, cache)
        loaded.append(pm.from_cache)
    assert loaded == [True] * 7 + [False] + [True] * 2
    assert "fresh/n.py" in pm.unindexed_paths | {f.path.as_posix() for f in pm.files}


@pytest.mark.parametrize("saved", ["later", "NaN", "Infinity", "1" + "0" * 400])
def test_a_saved_map_with_an_impossible_time_is_built_again(large, tmp_path, saved):
    cache = tmp_path / "map.json"
    _start(large, cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["cached_at"] = "TIME"
    text = json.dumps(data).replace('"TIME"', str(time.time() + 9e6) if saved == "later" else saved)
    cache.write_text(text, encoding="utf-8")
    assert not _start(large, cache).from_cache


# ---------------------------------------------------------------------------
#  File names that are not valid Unicode
# ---------------------------------------------------------------------------

def test_a_name_that_is_not_unicode_is_written_out_and_untrusted_ranges_stay():
    assert written_out("caf\udce9.py") == "caf\\xe9.py"
    assert written_out("a\ud800b") == "a\\ud800b"
    plain = "caf\u00e9.py"
    assert written_out(plain) is plain
    assert written_out({"p": ["\udce9", 1], "t": ("\udce9",)}) == {"p": ["\\xe9", 1], "t": ("\\xe9",)}
    text = compose("from: ", untrusted_span("x\udce9y"), " end")
    result = ToolResult.success(text, "s\udce9")
    start, end = untrusted_spans_of(result.output)[0]
    assert result.output[start:end] == "x\\xe9y" and result.output.endswith(" end")
    assert result.summary == "s\\xe9"


def test_a_session_whose_request_holds_such_a_name_is_saved_and_read_again(make):
    agent = make(mode=SessionMode.LOG)
    _run(agent, "What is in caf\udce9.py?", ["Nothing."])
    assert agent.save_checkpoint() is True
    saved = json.loads(agent._checkpoint_path.read_text(encoding="utf-8"))
    assert any("caf\udce9.py" in str(m["content"]) for m in saved["messages"])


def _surrogate(value) -> bool:
    return written_out(value) != value


any_bytes = pytest.mark.skipif(sys.platform in ("win32", "darwin"),
                               reason="needs a file system that takes any bytes as a name")


def _write(folder, name: bytes, text: str = "y = 1\n") -> None:
    with open(os.path.join(os.fsencode(folder), name), "w", encoding="utf-8") as handle:
        handle.write(text)


def _rename_command(refused) -> str:
    assert not refused.ok and "is not valid Unicode" in refused.output
    return next(line for line in refused.output.splitlines() if line.startswith("old="))


@any_bytes
def test_a_name_in_an_old_encoding_is_listed_and_the_session_is_saved(make):
    agent = make(mode=SessionMode.LOG)
    _write(agent.cwd, b"caf\xe9.py")
    answer = _run(agent, "Look around", [
        _call("list_dir", path="."), _call("tree", path="."), _call("grep", pattern="y ="),
        _call("search_files", pattern="*.py"), _call("read_file", path="caf\\xe9.py"), "Done."])
    told = [str(m["content"]) for m in agent._messages]
    assert sum("caf\\xe9.py" in text for text in told) >= 5
    assert not _surrogate([answer, told, agent.events])
    assert agent.save_checkpoint() is True
    assert not _surrogate(agent._checkpoint_path.read_text(encoding="utf-8"))
    log = [json.loads(line)["type"] for line in agent._audit.path.read_text(encoding="utf-8").splitlines()]
    assert log.count("tool_call") == log.count("tool_result") == 5


@any_bytes
@pytest.mark.parametrize("name, shown, new", [
    (b"caf\xe9.py", "caf\\xe9.py", "caf_.py"),
    (b"my caf\xe9 50%'$HOME.py", "my caf\\xe9 50%'$HOME.py", "my caf_ 50%'$HOME.py"),
    (b"-\xe9\xff", "-\\xe9\\xff", "-__"),
], ids=["plain", "space, quote, percent, dollar", "dash, no ending"])
def test_the_command_in_the_refusal_renames_the_file(tmp_path, name, shown, new):
    _write(tmp_path, name)
    command = _rename_command(tool_read_file(path=shown, cwd=tmp_path))
    result = tool_run_shell(command=command, cwd=tmp_path)
    assert result.ok, result.output
    assert os.listdir(tmp_path) == [new] and "y = 1" in tool_read_file(path=new, cwd=tmp_path).output


@any_bytes
def test_the_command_in_the_refusal_overwrites_nothing(tmp_path):
    _write(tmp_path, b"caf\xe9.py")
    _write(tmp_path, b"caf_.py", "keep\n")
    command = _rename_command(tool_read_file(path="caf\\xe9.py", cwd=tmp_path))
    assert command.endswith(" caf_2.py")
    _write(tmp_path, b"caf_2.py", "came later\n")
    tool_run_shell(command=command, cwd=tmp_path)
    kept = {os.fsencode(p.name): p.read_text(encoding="utf-8") for p in tmp_path.iterdir()}
    assert kept == {b"caf\xe9.py": "y = 1\n", b"caf_.py": "keep\n", b"caf_2.py": "came later\n"}


@any_bytes
def test_a_new_file_in_a_folder_with_such_a_name_makes_no_second_folder(tmp_path):
    os.mkdir(os.path.join(os.fsencode(tmp_path), b"d\xe9"))
    _rename_command(tool_write_file(path="d\\xe9/new.py", content="x\n", cwd=tmp_path))
    assert os.listdir(os.fsencode(tmp_path)) == [b"d\xe9"]


@any_bytes
def test_a_name_that_really_holds_a_backslash_is_opened(tmp_path):
    (tmp_path / "caf\\xe9.py").write_text("y = 1\n", encoding="utf-8")
    assert "y = 1" in tool_read_file(path="caf\\xe9.py", cwd=tmp_path).output
