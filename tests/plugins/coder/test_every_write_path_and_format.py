# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every way the coder writes a project file leaves all of the intended content
or the file as it was, and every tool-call format the coder reads gives the call
exactly as written or no call."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.agent import persistence as persistence_module
from localm.plugins.coder.parser import parse_tool_calls
from localm.plugins.coder.tools import files as files_module
from localm.plugins.coder.tools.files import (
    tool_edit_file,
    tool_edit_files,
    tool_edit_notebook_cell,
    tool_patch_file,
    tool_search_replace,
    tool_write_file,
)
from localm.textnorm import scrub_stream, scrub_text, split_think

#  Every write tool: all of the content, or the file as it was


def _notebook() -> str:
    return json.dumps({
        "cells": [{"cell_type": "code", "metadata": {}, "outputs": [],
                   "execution_count": None, "source": ["a = 1\n"]}],
        "metadata": {}, "nbformat": 4, "nbformat_minor": 5}, indent=1)


_OLD = "alpha = 1\nbeta = 2\ngamma = 3\n"
_NEW_TEXT = "alpha = 1\nbeta = 22\ngamma = 3\n"
_DIFF = ("--- a/f.py\n+++ b/f.py\n@@ -1,3 +1,3 @@\n alpha = 1\n-beta = 2\n+beta = 22\n"
         " gamma = 3\n")


class _Case:
    def __init__(self, name, files, call, expect, bad):
        self.name, self.files, self.call, self.expect, self.bad = name, files, call, expect, bad

    def __repr__(self) -> str:
        return self.name


def _cases() -> list[_Case]:
    return [
        _Case("write_file over a file", {"f.py": _OLD},
              lambda cwd, text=_NEW_TEXT: tool_write_file(
                  cwd, "f.py", text, allow_shrink=True),
              {"f.py": _NEW_TEXT}, "f.py"),
        _Case("write_file new file", {},
              lambda cwd, text=_NEW_TEXT: tool_write_file(cwd, "n.py", text),
              {"n.py": _NEW_TEXT}, "n.py"),
        _Case("edit_file", {"f.py": _OLD},
              lambda cwd, text="beta = 22": tool_edit_file(cwd, "f.py", "beta = 2", text),
              {"f.py": _NEW_TEXT}, "f.py"),
        _Case("edit_files", {"f.py": _OLD, "g.py": _OLD},
              lambda cwd, text="beta = 22": tool_edit_files(cwd, [
                  {"path": "f.py", "old": "beta = 2", "new": text},
                  {"path": "g.py", "old": "beta = 2", "new": text}]),
              {"f.py": _NEW_TEXT, "g.py": _NEW_TEXT}, "g.py"),
        _Case("patch_file", {"f.py": _OLD},
              lambda cwd, text=_DIFF: tool_patch_file(cwd, "f.py", text),
              {"f.py": _NEW_TEXT}, "f.py"),
        _Case("search_replace", {"f.py": _OLD, "g.py": _OLD},
              lambda cwd, text="beta = 22": tool_search_replace(
                  cwd, "beta = 2", text, "*.py"),
              {"f.py": _NEW_TEXT, "g.py": _NEW_TEXT}, "g.py"),
        _Case("edit_notebook_cell", {"nb.ipynb": _notebook()},
              lambda cwd, text="b = 2\n": tool_edit_notebook_cell(cwd, "nb.ipynb", 0, text),
              None, "nb.ipynb"),
    ]


_CASES = _cases()


def _project(tmp_path: Path, case: _Case) -> dict[str, bytes]:
    for name, text in case.files.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="")
    return {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


def _tmp_names(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.rglob("*") if p.is_file() and ".tmp" in p.name)


@pytest.mark.parametrize("case", _CASES, ids=repr)
def test_the_whole_intended_content_lands(tmp_path, case):
    _project(tmp_path, case)
    result = case.call(tmp_path)
    assert result.ok, result.output
    if case.expect is not None:
        for name, text in case.expect.items():
            assert (tmp_path / name).read_bytes().replace(b"\r\n", b"\n") == \
                text.encode("utf-8"), name
    else:
        cell = json.loads((tmp_path / "nb.ipynb").read_text(encoding="utf-8"))["cells"][0]
        assert "".join(cell["source"]) == "b = 2"
    assert _tmp_names(tmp_path) == []


@pytest.mark.parametrize("case", _CASES, ids=repr)
def test_a_write_that_fails_leaves_every_file_as_it_was(tmp_path, case):
    before = _project(tmp_path, case)
    real = files_module.replace_file
    calls: list[str] = []

    def fail_on_the_bad_file(path, data):
        if Path(path).name == case.bad:
            calls.append(Path(path).name)
            raise OSError(28, "No space left on device")
        return real(path, data)

    with patch.object(files_module, "replace_file", fail_on_the_bad_file):
        result = case.call(tmp_path)
    assert calls, "the write of the last file was never tried"
    assert not result.ok, result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before
    assert _tmp_names(tmp_path) == []


@pytest.mark.parametrize("case", _CASES, ids=repr)
def test_text_that_cannot_be_encoded_leaves_every_file_as_it_was(tmp_path, case):
    before = _project(tmp_path, case)
    if case.name == "patch_file":
        bad = _DIFF.replace("beta = 22", "beta = \ud83d")
    elif case.name.startswith("write_file"):
        bad = "x = '\ud83d'\n"
    else:
        bad = "beta = \ud83d"
    result = case.call(tmp_path, bad)
    assert not result.ok, result.output
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_the_undo_of_a_write_puts_the_earlier_bytes_back_or_reports_it_could_not(tmp_path):
    target = tmp_path / "f.py"
    target.write_bytes(b"old\r\ncontent\n")
    target.write_bytes(b"new\n")
    entry = {"path": target, "old_content": b"old\r\ncontent\n"}
    mixin = persistence_module._PersistenceMixin
    with patch.object(persistence_module, "replace_file", side_effect=OSError("denied")):
        message, ok = mixin._undo_one(None, entry)
    assert not ok and "FAILED to restore" in message
    assert target.read_bytes() == b"new\n"
    message, ok = mixin._undo_one(None, entry)
    assert ok and target.read_bytes() == b"old\r\ncontent\n"
    assert _tmp_names(tmp_path) == []


def test_the_only_callers_of_the_write_tools_are_the_registry_and_the_search_replace_paths():
    root = Path(files_module.__file__).parents[3]
    names = re.compile(r"\btool_(write_file|edit_file|edit_files|patch_file|search_replace"
                       r"|edit_notebook_cell)\b")
    allowed = {"plugins/coder/tools/files.py", "plugins/coder/tools/registry.py",
               "plugins/coder/tools/__init__.py", "plugins/coder/agent/execution.py",
               "plugins/coder/diffutil.py"}
    found = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
             if names.search(p.read_text(encoding="utf-8"))}
    assert found == allowed


#  Every tool-call format: the call as written, or no call

_NAMES = {"write_file", "edit_file", "read_file", "run_shell"}
_BIG = "".join(f"def f{i}(x):\n    return {{'k': \"v{i}\", 'p': 'C:\\\\tmp\\\\n{i}'}}"
               f"  # <think> {i}\n\n" for i in range(60))
_CONTENTS = {
    "plain": "x = 1\n",
    "large": _BIG,
    "quotes": 'a = "q" + \'r\' + """s"""\n',
    "braces": "{ [ ( } ] )\n",
    "backslashes": "p = 'C:\\\\new\\\\table' + '\\n'\n",
    "tags": "<message>Hello</message><thought>t</thought><parameter=x>y</parameter>\n",
    "closing tags": "</function>\n</tool_call>\nend\n",
    "markers": '["<|message|>","[TOOL_CALLS]","<unused1>","<|channel|>final"]\n',
    "unicode": "h\u00e9llo \u2713 \U0001F600 \u65e5\u672c\u8a9e\n",
    "think tags": "a <think> b </think> c\n",
    "empty": "",
}
_FORMATS = {
    "json": (tf.JSON, {}),
    "qwen3_coder_xml": (tf.QWEN3_CODER_XML, {}),
    "harmony": (tf.HARMONY, {}),
    "llama3_json": (tf.LLAMA3_JSON, {"llama3": True}),
    "kimi_k2": (tf.KIMI_K2, {"kimi": True}),
    "gemma4": (tf.GEMMA4, {}),
}


def _read(raw: str, piece: int) -> str:
    if piece:
        scrubbed = "".join(scrub_stream(iter([raw[i:i + piece]
                                              for i in range(0, len(raw), piece)])))
    else:
        scrubbed = scrub_text(raw)
    return split_think(scrubbed)[0]


@pytest.mark.parametrize("piece", [0, 1, 7, 64])
@pytest.mark.parametrize("content", sorted(_CONTENTS))
@pytest.mark.parametrize("fmt", sorted(_FORMATS))
def test_every_format_gives_the_write_call_exactly_as_written(fmt, content, piece):
    format_, options = _FORMATS[fmt]
    args = {"path": "a.py", "content": _CONTENTS[content]}
    text = _read(format_.render_call("write_file", args), piece)
    calls = parse_tool_calls(text, _NAMES, **options)
    assert [(c.name, c.args) for c in calls] == [("write_file", args)]


@pytest.mark.parametrize("content", [k for k in sorted(_CONTENTS) if k != "empty"])
@pytest.mark.parametrize("fmt", sorted(_FORMATS))
def test_a_write_call_cut_anywhere_never_gives_a_shorter_file(fmt, content):
    format_, options = _FORMATS[fmt]
    args = {"path": "a.py", "content": _CONTENTS[content]}
    raw = format_.render_call("write_file", args)
    for cut_at in range(1, len(raw), 1 if len(raw) < 400 else 7):
        for piece in (0, 5):
            for cut in (True, False):
                text = _read(raw[:cut_at], piece)
                for call in parse_tool_calls(text, _NAMES, cut=cut, **options):
                    assert call.name != "write_file" or call.args == args, (
                        fmt, cut_at, piece, cut, call.args)


def test_a_screenshot_that_cannot_be_saved_leaves_the_file_as_it_was(tmp_path):
    from localm.plugins.coder.tools import browser as browser_module

    class _Page:
        def screenshot(self, full_page=False):
            return b"\x89PNG new"

    class _Session:
        browser_enabled = True
        job_owner = "write-path-test"

    (tmp_path / "shot.png").write_bytes(b"\x89PNG old")
    with patch.object(browser_module, "_existing", lambda session: _Page()):
        ok = browser_module.tool_browser_screenshot(
            tmp_path, "shot.png", _session=_Session())
        assert ok.ok, ok.output
        assert (tmp_path / "shot.png").read_bytes() == b"\x89PNG new"
        (tmp_path / "shot.png").write_bytes(b"\x89PNG old")
        with patch.object(browser_module, "replace_file", side_effect=OSError("disk full")):
            failed = browser_module.tool_browser_screenshot(
                tmp_path, "shot.png", _session=_Session())
    assert not failed.ok and "not saved" in failed.output
    assert (tmp_path / "shot.png").read_bytes() == b"\x89PNG old"
