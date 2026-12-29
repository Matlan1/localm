# SPDX-License-Identifier: AGPL-3.0-or-later
"""A change by the coder leaves every byte outside the changed place as it was,
in any encoding, and what cannot be written that way is refused."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import localm.plugins.coder.agent as agent_pkg
from localm.audit import SessionMode
from localm.plugins.coder import textfile
from localm.plugins.coder.agent.execution import _CaptureRefused
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.patch_overlay import PatchOverlay
from localm.plugins.coder.tools import (
    tool_edit_file, tool_edit_files, tool_edit_notebook_cell, tool_grep, tool_patch_file,
    tool_read_file, tool_search_replace, tool_write_file,
)
from localm.plugins.coder.tools import files

TEXT = "// caf\u00e9 \u00fcber stra\u00dfe\nint a = 1;\n// ma\u00f1ana\nint b = 2;\n"
CRLF = TEXT.replace("\n", "\r\n")
MIXED = "// caf\u00e9\r\nint a = 1;\n// ma\u00f1ana\r\nint b = 2;\n"
FILES = {
    "utf8": TEXT.encode(),
    "utf8-bom": b"\xef\xbb\xbf" + TEXT.encode(),
    "utf16le": b"\xff\xfe" + CRLF.encode("utf-16-le"),
    "utf16be": b"\xfe\xff" + CRLF.encode("utf-16-be"),
    "cp1252": CRLF.replace("caf", "\u20ac caf").encode("cp1252"),
    "latin-1": TEXT.encode("cp1252").replace(b"ma", b"m\x81a"),
    "stray-byte": TEXT.encode() + b"// x\xe9y\n",
    "mixed-eol": MIXED.encode(),
    "mixed-eol-1252": MIXED.encode("cp1252"),
    "cr": TEXT.replace("\n", "\r").encode("cp1252"),
}


@pytest.fixture(autouse=True)
def _western_system(monkeypatch):
    monkeypatch.setattr(textfile, "_system_codec", lambda: "cp1252")


def _ascii(kind: str, text: str) -> bytes:
    return text.encode({"utf16le": "utf-16-le", "utf16be": "utf-16-be"}.get(kind, "ascii"))


def _seen(cwd) -> str:
    return tool_read_file(cwd, "t.c").shown


TOOLS = {
    "edit_file": lambda cwd: tool_edit_file(cwd, "t.c", "int a = 1;", "int a = 9;"),
    "edit_files": lambda cwd: tool_edit_files(cwd, [{"path": "t.c", "old": "int a = 1;", "new": "int a = 9;"}]),
    "patch_file": lambda cwd: tool_patch_file(cwd, "t.c", "@@ -2,1 +2,1 @@\n-int a = 1;\n+int a = 9;\n"),
    "search_replace": lambda cwd: tool_search_replace(cwd, "int a = 1;", "int a = 9;"),
    "write_file": lambda cwd: tool_write_file(cwd, "t.c", _seen(cwd).replace("int a = 1;", "int a = 9;")),
}


@pytest.mark.parametrize("tool", sorted(TOOLS))
@pytest.mark.parametrize("kind", sorted(FILES))
def test_a_change_leaves_every_other_byte(tmp_path, kind, tool):
    (tmp_path / "t.c").write_bytes(FILES[kind])
    result = TOOLS[tool](tmp_path)
    assert result.ok, result.output
    assert (tmp_path / "t.c").read_bytes() == FILES[kind].replace(
        _ascii(kind, "int a = 1;"), _ascii(kind, "int a = 9;"))


@pytest.mark.parametrize("kind", ["utf8-bom", "utf16le", "utf16be", "cp1252", "latin-1"])
def test_the_real_characters_are_read_and_searched(tmp_path, kind):
    (tmp_path / "t.c").write_bytes(FILES[kind])
    assert "caf\u00e9 \u00fcber stra\u00dfe" in _seen(tmp_path)
    assert "stra\u00dfe" in tool_grep(tmp_path, "stra\u00dfe").output


@pytest.mark.parametrize("kind", ["cp1252", "utf16le"])
def test_new_characters_are_written_in_the_files_encoding(tmp_path, kind):
    (tmp_path / "t.c").write_bytes(FILES[kind])
    result = tool_edit_file(tmp_path, "t.c", "int a = 1;", "int a = 1; // \u00d6l")
    assert result.ok, result.output
    codec = {"cp1252": "cp1252", "utf16le": "utf-16-le"}[kind]
    assert (tmp_path / "t.c").read_bytes() == FILES[kind].replace(
        "int a = 1;".encode(codec), "int a = 1; // \u00d6l".encode(codec))


def test_the_systems_code_page_is_used_before_1252(tmp_path, monkeypatch):
    monkeypatch.setattr(textfile, "_system_codec", lambda: "cp1251")
    data = "// \u043f\u0440\u0438\u0432\u0435\u0442\nint a = 1;\n".encode("cp1251")
    (tmp_path / "t.c").write_bytes(data)
    assert "\u043f\u0440\u0438\u0432\u0435\u0442" in _seen(tmp_path)
    assert tool_edit_file(tmp_path, "t.c", "int a = 1;", "int a = 1; // \u0434\u0430").ok
    assert (tmp_path / "t.c").read_bytes() == data.replace(b"int a = 1;", "int a = 1; // \u0434\u0430".encode("cp1251"))


ARROW = "int a = 1; // a \u2192 b"
UNFIT = {
    "edit_file": (lambda cwd: tool_edit_file(cwd, "t.c", "int a = 1;", ARROW),
                  lambda cwd: files.edit_call_refusal(cwd, "edit_file", {"path": "t.c", "old": "int a = 1;", "new": ARROW})),
    "edit_files": (lambda cwd: tool_edit_files(cwd, [{"path": "t.c", "old": "int a = 1;", "new": ARROW}]),
                   lambda cwd: files.edit_call_refusal(cwd, "edit_files", {"edits": [{"path": "t.c", "old": "int a = 1;", "new": ARROW}]})),
    "patch_file": (lambda cwd: tool_patch_file(cwd, "t.c", f"@@ -2,1 +2,1 @@\n-int a = 1;\n+{ARROW}\n"),
                   lambda cwd: files.patch_call_refusal(cwd, {"path": "t.c", "diff": f"@@ -2,1 +2,1 @@\n-int a = 1;\n+{ARROW}\n"})),
    "search_replace": (lambda cwd: tool_search_replace(cwd, "int a = 1;", ARROW),
                       lambda cwd: files.search_replace_preview(cwd, {"pattern": "int a = 1;", "replacement": ARROW}).output),
    "write_file": (lambda cwd: tool_write_file(cwd, "t.c", _seen(cwd).replace("int a = 1;", ARROW)),
                   lambda cwd: files.write_call_refusal(cwd, {"path": "t.c", "content": _seen(cwd).replace("int a = 1;", ARROW)})),
}


@pytest.mark.parametrize("tool", sorted(UNFIT))
def test_a_character_the_encoding_cannot_hold_is_refused(tmp_path, tool):
    (tmp_path / "t.c").write_bytes(FILES["cp1252"])
    run, check = UNFIT[tool]
    said = check(tmp_path)
    result = run(tmp_path)
    assert not result.ok
    for text in (said, result.output):
        assert "Windows-1252" in text and "U+2192" in text and "on line 2" in text, text
    assert (tmp_path / "t.c").read_bytes() == FILES["cp1252"]


BINARY = b"MZ\x00\x00int a = 1;\r\n\xff\x00"
CHANGES_OF_BINARY = dict(TOOLS, write_file=lambda cwd: tool_write_file(cwd, "t.c", "int a = 9;\n"))


@pytest.mark.parametrize("tool", sorted(CHANGES_OF_BINARY))
def test_a_file_that_is_no_text_is_not_changed(tmp_path, tool):
    (tmp_path / "t.c").write_bytes(BINARY)
    result = CHANGES_OF_BINARY[tool](tmp_path)
    assert not result.ok and "text file" in result.output, result.output
    assert (tmp_path / "t.c").read_bytes() == BINARY


def test_search_replace_names_the_binary_file_it_skips(tmp_path):
    (tmp_path / "t.c").write_bytes(b"int a = 1;\n")
    (tmp_path / "t.bin").write_bytes(BINARY)
    result = tool_search_replace(tmp_path, "int a = 1;", "int a = 9;")
    assert result.ok and "t.bin" in result.output, result.output
    assert (tmp_path / "t.bin").read_bytes() == BINARY
    assert (tmp_path / "t.c").read_bytes() == b"int a = 9;\n"


def test_write_file_keeps_an_existing_files_line_endings(tmp_path):
    (tmp_path / "t.c").write_bytes(b"one\r\ntwo\r\n")
    assert tool_write_file(tmp_path, "t.c", "one\ntwo\nthree\n").ok
    assert (tmp_path / "t.c").read_bytes() == b"one\r\ntwo\r\nthree\r\n"
    again = tool_write_file(tmp_path, "t.c", "one\ntwo\nthree\n")
    assert not again.ok and "nothing changed" in again.output


def test_a_replaced_line_keeps_its_own_ending(tmp_path):
    (tmp_path / "t.c").write_bytes(b"a\nb\nc\r\nd\n")
    assert tool_edit_file(tmp_path, "t.c", "c", "C").ok
    assert (tmp_path / "t.c").read_bytes() == b"a\nb\nC\r\nd\n"


def _notebook(encoding: str) -> bytes:
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "source": ["x = 1  # caf\u00e9\n", "y = 2"],
                     "outputs": [], "execution_count": None}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    return (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode(encoding)


@pytest.mark.parametrize("encoding, ending", [("utf-8", b"\n"), ("utf-8", b"\r\n"), ("cp1252", b"\r\n")])
def test_a_notebook_cell_change_leaves_every_other_byte(tmp_path, encoding, ending):
    data = _notebook(encoding).replace(b"\n", ending)
    (tmp_path / "n.ipynb").write_bytes(data)
    result = tool_edit_notebook_cell(tmp_path, "n.ipynb", 0, "x = 1  # caf\u00e9\ny = 3")
    assert result.ok, result.output
    assert (tmp_path / "n.ipynb").read_bytes() == data.replace(b'"y = 2"', b'"y = 3"')


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _agent(cwd, **kw):
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        return agent_pkg.Agent(_Stub(), cwd=cwd, self_verify=False, mode=SessionMode.LOG, **kw)


def _call(name, **args):
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


CALLS = {
    "edit_file": ("t.c", _call("edit_file", path="t.c", old="int a = 1;", new="int a = 9;")),
    "edit_files": ("t.c", _call("edit_files", edits=[{"path": "t.c", "old": "int a = 1;", "new": "int a = 9;"}])),
    "patch_file": ("t.c", _call("patch_file", path="t.c", diff="@@ -2,1 +2,1 @@\n-int a = 1;\n+int a = 9;\n")),
    "search_replace": ("t.c", _call("search_replace", pattern="int a = 1;", replacement="int a = 9;")),
    "write_file": ("t.c", _call("write_file", path="t.c", content=TEXT.replace("int a = 1;", "int a = 9;"))),
}


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_undo_gives_back_the_file_byte_for_byte_and_the_diff_shows_its_characters(tmp_path, tool):
    name, call = CALLS[tool]
    data = TEXT.encode("cp1252")
    (tmp_path / name).write_bytes(data)
    agent = _agent(tmp_path, auto_approve=True)
    agent._shown_messages = [{"role": "user", "content": TEXT}]
    agent._execute_tools([call], interactive=False)
    assert (tmp_path / name).read_bytes() == data.replace(b"int a = 1;", b"int a = 9;")
    assert "// ma\u00f1ana" in agent.session_diff() and "\ufffd" not in agent.session_diff()
    assert agent.undo() is not None
    assert (tmp_path / name).read_bytes() == data


@pytest.mark.parametrize("call", [
    _call("edit_file", path="t.c", old="int a = 1;", new=ARROW),
    _call("search_replace", pattern="int a = 1;", replacement=ARROW),
], ids=["edit_file", "search_replace"])
def test_nobody_is_asked_about_a_change_that_cannot_be_written(tmp_path, call):
    (tmp_path / "t.c").write_bytes(FILES["cp1252"])
    asked = []
    agent = _agent(tmp_path, auto_approve=False, confirm_handler=lambda c: asked.append(c) or True)
    agent._execute_tools([call], interactive=False)
    assert asked == []
    assert (tmp_path / "t.c").read_bytes() == FILES["cp1252"]


@pytest.mark.parametrize("kind", ["cp1252", "utf16le", "utf8-bom"])
def test_patch_mode_takes_utf8_files_only_and_its_patch_applies(tmp_path, kind):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "t.c").write_bytes(FILES[kind])
    agent = _agent(repo, auto_approve=True, patch_mode=True)
    agent._execute_tools([CALLS["edit_file"][1] if kind != "utf8-bom" else
                          _call("edit_file", path="t.c", old="// caf\u00e9", new="// the caf\u00e9")],
                         interactive=False)
    assert (repo / "t.c").read_bytes() == FILES[kind]
    patch_text = agent.current_patch()
    if kind != "utf8-bom":
        assert patch_text == ""
        return
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (tmp_path / "p.patch").write_bytes(patch_text.encode())
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(tmp_path / "p.patch")], cwd=repo, check=True)
    assert (repo / "t.c").read_bytes() == FILES[kind].replace("// caf\u00e9".encode(), "// the caf\u00e9".encode())


def test_a_patch_overlay_keeps_the_mark_in_its_diff(tmp_path):
    (tmp_path / "t.c").write_bytes(FILES["utf8-bom"])
    overlay = PatchOverlay(tmp_path)
    overlay.record("t.c", overlay.read("t.c").replace("int a = 1;", "int a = 9;"))
    assert " \ufeff// caf\u00e9" in overlay.diff()


COMPACT = b'{"cells": [{"cell_type": "raw", "source": ["a\\u00e9"], "metadata": {"v": 1.50, "p": "a\\/b"}}], "nbformat": 4}'


@pytest.mark.parametrize("cell_type, expected", [
    (None, COMPACT.replace(b'["a\\u00e9"]', b'["b"]')),
    ("code", COMPACT.replace(b'"raw"', b'"code"').replace(b'["a\\u00e9"]', b'["b"]')
     .replace(b'{"v": 1.50, "p": "a\\/b"}}', b'{"v": 1.50, "p": "a\\/b"}, "outputs": [], "execution_count": null}')),
])
def test_only_the_cell_changes_in_a_notebook_however_it_is_written(tmp_path, cell_type, expected):
    (tmp_path / "n.ipynb").write_bytes(COMPACT)
    result = tool_edit_notebook_cell(tmp_path, "n.ipynb", 0, "b", cell_type)
    assert result.ok, result.output
    assert (tmp_path / "n.ipynb").read_bytes() == expected


def test_a_notebook_that_is_a_list_is_an_error_and_not_a_crash(tmp_path):
    (tmp_path / "n.ipynb").write_bytes(b"[]")
    agent = _agent(tmp_path, auto_approve=False, confirm_handler=lambda call: True)
    agent._execute_tools([_call("edit_notebook_cell", path="n.ipynb", cell_index=0, source="b")], interactive=False)
    assert (tmp_path / "n.ipynb").read_bytes() == b"[]"


def test_new_text_that_starts_with_the_mark_does_not_double_it_in_a_patch(tmp_path):
    (tmp_path / "t.c").write_bytes(b"\xef\xbb\xbfa\n")
    overlay = PatchOverlay(tmp_path)
    overlay.record("t.c", "\ufeffb\n")
    assert "+\ufeffb" in overlay.diff() and "\ufeff\ufeff" not in overlay.diff()


def test_patch_mode_refuses_a_file_it_cannot_read(tmp_path, monkeypatch):
    (tmp_path / "t.c").write_bytes(b"int a = 1;\n")
    agent = _agent(tmp_path, auto_approve=True, patch_mode=True)

    def locked(self):
        raise OSError("locked")

    monkeypatch.setattr(Path, "read_bytes", locked)
    with pytest.raises(_CaptureRefused, match="could not be read"):
        agent._capture_changes([("t.c", "int a = 9;\n")])
    assert agent.current_patch() == ""
