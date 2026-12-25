# SPDX-License-Identifier: AGPL-3.0-or-later
"""The change shown before anybody approves it is the one the tool makes: a
patch is headed with the file it changes, whatever its own header says, a
sub-agent's change is worked out in the folder it works in, and a file that
cannot be read is not shown as a new one."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder.confirm import invoke_confirm
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools.files import tool_patch_file
from tests.plugins.coder.test_edit_files_agent_integration import _make_agent
from tests.plugins.coder.test_gui_session_matrix_fixes import (  # noqa: F401
    _close_sessions, _Scripted, _session)
from tests.test_coder_session_controls import _owner


pytestmark = pytest.mark.usefixtures("close_coder_sessions")

OTHER_HEADER = "--- a/README.md\n+++ b/README.md\n@@ -1,2 +1,2 @@\n-one\n+ONE\n two\n"
HEAD = "--- a/release.sh\n+++ b/release.sh\n"


def _call(name, **args):
    return ToolCall(name=name, raw="", start=0, end=0, args=args)


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A real session in a project with two equal files."""
    app, proj, owner = _owner(tmp_path, monkeypatch)
    for name in ("release.sh", "README.md"):
        (proj / name).write_text("one\ntwo\nthree\n", encoding="utf-8")
    with TestClient(app) as client:
        yield _session(app, client, owner, proj), proj


def _asked(s, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in list(s.history):
            if event["type"] == "confirm_request":
                return event
        time.sleep(0.01)
    raise AssertionError("nothing was asked")


def test_the_question_for_a_patch_names_the_file_that_is_changed(live):
    s, proj = live
    call = {"name": "patch_file", "args": {"path": "release.sh", "diff": OTHER_HEADER}}
    s.agent.backend = _Scripted(["<tool_call>" + json.dumps(call) + "</tool_call>"])
    t = threading.Thread(target=s.agent.run_task, args=("patch it",), daemon=True)
    t.start()
    event = _asked(s)
    assert event["diff"].startswith(HEAD) and "README" not in event["diff"]
    row = next(e for e in s.history if e["type"] == "tool_call")
    assert row["diff"] == event["diff"]
    assert s.answer_confirm(event["confirm_id"], True)
    t.join(10)
    assert (proj / "release.sh").read_text(encoding="utf-8") == "ONE\ntwo\nthree\n"
    assert (proj / "README.md").read_text(encoding="utf-8") == "one\ntwo\nthree\n"


@pytest.mark.parametrize("diff", [
    OTHER_HEADER,
    "@@ -1,2 +1,2 @@\n-one\n+ONE\n two\n",
    HEAD + "@@ -9,2 +9,2 @@\n-one\n+ONE\n two\n",
], ids=["other header", "no header", "wrong line numbers"])
@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_the_preview_is_what_the_tool_writes(live, diff, eol):
    s, proj = live
    (proj / "release.sh").write_bytes(eol.join(["one", "two", "three", ""]).encode())
    shown = s._diff_preview(_call("patch_file", path="release.sh", diff=diff))
    assert shown == HEAD + "@@ -1,3 +1,3 @@\n-one\n+ONE\n two\n three\n"
    assert tool_patch_file(proj, "release.sh", diff).ok
    assert (proj / "release.sh").read_bytes() == eol.join(["ONE", "two", "three", ""]).encode()


def test_a_patch_that_does_not_apply_is_shown_on_its_row_only(live):
    s, _ = live
    hunk = "@@ -1 +1 @@\n-gone\n+x\n"
    args = {"path": "release.sh", "diff": "--- a/README.md\n+++ b/README.md\n" + hunk}
    assert s._diff_preview(_call("patch_file", **args)) is None
    s._on_agent_event({"type": "tool_call", "tool": "patch_file", "args": args})
    assert s.history[-1]["diff"] == HEAD + hunk


def test_patch_mode_starts_from_the_captured_text(live):
    s, _ = live
    s.agent.patch_mode = True
    s.agent._patch_overlay.record("release.sh", "captured\ntwo\n")
    s.agent._patch_overlay.record("new.sh", "fresh\n")
    shown = s._diff_preview(_call("patch_file", path="release.sh",
                                  diff="@@ -1 +1 @@\n-captured\n+again\n"))
    assert "-captured\n+again\n" in shown
    shown = s._diff_preview(_call("patch_file", path="new.sh", diff="@@ -1 +1 @@\n-fresh\n+x\n"))
    assert shown.startswith("--- a/new.sh\n") and "-fresh\n+x\n" in shown


def test_a_patch_shows_no_text_the_agent_may_not_read(live):
    s, _ = live
    args = {"path": "release.sh", "diff": OTHER_HEADER}
    s.agent.restricted = True
    assert s._diff_preview(_call("patch_file", **args)), "control: a readable file has its preview"
    s.agent.disabled_tools = set(s.agent.disabled_tools) | {"read_file"}
    assert s._diff_preview(_call("patch_file", **args)) is None


def test_a_patch_of_a_network_path_opens_nothing(live, monkeypatch):
    s, _ = live
    opened = []
    monkeypatch.setattr("localm.plugins.coder.sessions.read_old_content_checked",
                        lambda *a: opened.append(a) or ("", True))
    assert s._diff_preview(_call("patch_file", path="//host/share/a", diff=OTHER_HEADER)) is None
    assert opened == []


def test_a_file_that_cannot_be_read_is_not_shown_as_new(live, monkeypatch):
    s, _ = live
    call = _call("write_file", path="release.sh", content="x\n")
    assert "-one\n" in s._diff_preview(call)
    real = Path.read_bytes

    def locked(self, *a, **k):
        if self.name == "release.sh":
            raise PermissionError("locked")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_bytes", locked)
    assert s._diff_preview(call) is None


CHILD_CALLS = [
    _call("write_file", path="release.sh", content="new\n"),
    _call("edit_file", path="release.sh", old="child", new="new"),
    _call("edit_files", edits=[{"path": "release.sh", "old": "child", "new": "new"}]),
    _call("patch_file", path="release.sh", diff="@@ -1 +1 @@\n-child\n+new\n"),
    _call("search_replace", pattern="child", replacement="new", glob="*.sh"),
]


@pytest.mark.parametrize("call", CHILD_CALLS, ids=lambda c: c.name)
def test_a_sub_agents_question_shows_its_own_file(live, tmp_path, call):
    s, _ = live
    own = tmp_path / "child"
    own.mkdir()
    (own / "release.sh").write_text("child\n", encoding="utf-8")
    asker = SimpleNamespace(cwd=own, stop_pending=False, _scope_filter=lambda: None)
    t = threading.Thread(target=invoke_confirm, args=(s._confirm, call),
                         kwargs={"agent": "fixer", "asker": asker}, daemon=True)
    t.start()
    event = _asked(s)
    assert "-child\n+new\n" in event["diff"] and "one" not in event["diff"]
    s.answer_confirm(event["confirm_id"], False)
    t.join(5)


@pytest.mark.parametrize("call", CHILD_CALLS[:4], ids=lambda c: c.name)
def test_the_terminal_shows_a_sub_agents_own_file(tmp_path, call):
    project, own = tmp_path / "project", tmp_path / "child"
    for folder, text in ((project, "one\n"), (own, "child\n")):
        folder.mkdir()
        (folder / "release.sh").write_text(text, encoding="utf-8")
    agent = _make_agent(project)
    shown = []
    with patch("localm.plugins.coder.agent.confirm_diff", lambda label: shown.append(label) or False), \
         patch("localm.plugins.coder.agent.print_diff_preview",
               lambda old, new, path_label="": shown.append(f"-{old}+{new}")), \
         patch("localm.plugins.coder.display.console") as console:
        invoke_confirm(agent._confirm_tool, call, asker=SimpleNamespace(cwd=own))
    shown += [a.code for c in console.print.call_args_list for a in c.args if hasattr(a, "code")]
    assert "release.sh" in shown
    assert any("-child\n+new\n" in text for text in shown), shown


def test_the_terminals_question_for_a_patch_is_headed_with_the_changed_file(tmp_path):
    (tmp_path / "release.sh").write_text("one\ntwo\nthree\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    with patch("localm.plugins.coder.agent.confirm_diff", lambda label: False), \
         patch("localm.plugins.coder.display.console") as console:
        agent._confirm_tool(_call("patch_file", path="release.sh", diff=OTHER_HEADER))
    shown = [a.code for c in console.print.call_args_list for a in c.args if hasattr(a, "code")]
    assert len(shown) == 1 and shown[0].startswith(HEAD) and "README" not in shown[0]
