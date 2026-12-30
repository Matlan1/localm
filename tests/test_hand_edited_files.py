# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files a person edits by hand are read in whichever encoding their editor saved them, never as
strict UTF-8 alone.

The check knows only the files listed in HAND_EDITED."""
from __future__ import annotations

import ast
import codecs
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# "file function" for each place that reads a file a person edits.
HAND_EDITED = (
    "localm/cli/media.py _lyrics_text",
    "localm/plugins/coder/tools/git.py _ignore_file_bytes",
    "localm/plugins/builtin/memory/plug.py _read_memory",
    "localm/plugins/coder/memory.py _notes_file_text",
)

_WRONG_FORMAT = {"ValueError", "UnicodeError", "UnicodeDecodeError", "Exception"}

SAY = ("reads a file a person edits as strict UTF-8: saved as ANSI or UTF-16 it ends in an error. Read "
       "it with localm.textfile.load (bytes in, text and encoding out, None when it is no text), or "
       "catch ValueError there and say what is wrong. A new file a person edits goes into HAND_EDITED "
       "in this test.")


def _strict_reads(function: ast.AST) -> list:
    """The lines of the reads in *function* that raise on another encoding with nothing
    around them to catch it."""
    caught = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Try) and any(
                handler.type is None or _WRONG_FORMAT & {n.id for n in ast.walk(handler.type)
                                                         if isinstance(n, ast.Name)}
                for handler in node.handlers):
            for statement in node.body:
                caught.update(id(n) for n in ast.walk(statement))
    found = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or id(node) in caught or not isinstance(node.func, (ast.Name, ast.Attribute)):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        keywords = {k.arg: k.value for k in node.keywords}
        mode = keywords.get("mode") or next((a for a in node.args if isinstance(a, ast.Constant)), None)
        binary = isinstance(mode, ast.Constant) and "b" in str(mode.value)
        if "errors" in keywords:
            continue
        if name == "read_text" or name == "open" and not binary or name == "decode":
            found.append(node.lineno)
    return found


def _function(where: str) -> ast.AST:
    path, name = where.split(" ")
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
    assert len(found) == 1, f"{where}: the place listed in HAND_EDITED is not there"
    return found[0]


@pytest.mark.parametrize("where", HAND_EDITED)
def test_a_hand_edited_file_is_not_read_as_strict_utf8(where):
    assert not _strict_reads(_function(where)), f"{where}\n    {SAY}"


@pytest.mark.parametrize("source, count", [
    ('def f(p):\n    return p.read_text(encoding="utf-8")\n', 1),
    ('def f(p):\n    return p.read_text("utf-8") + p.read_text()\n', 2),
    ('def f(p):\n    try:\n        return p.read_text(encoding="utf-8")\n    except OSError:\n        return ""\n', 1),
    ('def f(p):\n    try:\n        return p.read_text(encoding="utf-8")\n    except (OSError, ValueError):\n        return ""\n', 0),
    ('def f(p):\n    with open(p, encoding="utf-8") as h:\n        return h.read()\n', 1),
    ('def f(p):\n    return p.read_bytes().decode("utf-8")\n', 1),
    ('def f(p):\n    return p.read_bytes().decode("utf-8", errors="replace")\n', 0),
    ('def f(p):\n    with open(p, "rb") as h:\n        return textfile.load(h.read())\n', 0),
])
def test_the_search_finds_strict_reads(source, count):
    assert len(_strict_reads(ast.parse(source))) == count


# What Notepad writes: UTF-8 (with or without a mark), ANSI and UTF-16.
WORDS = "Z\u00fcrich caf\u00e9"
SAVED = {
    "utf-8": WORDS.encode("utf-8"),
    "utf-8 with a mark": codecs.BOM_UTF8 + WORDS.encode("utf-8"),
    "ansi": WORDS.encode("cp1252"),
    "utf-16": codecs.BOM_UTF16_LE + WORDS.encode("utf-16-le"),
}


@pytest.mark.parametrize("saved", SAVED)
def test_lyrics_are_read(tmp_path, saved):
    from localm.cli import media
    path = tmp_path / "song.txt"
    path.write_bytes(SAVED[saved])
    assert media._lyrics_text(str(path)).startswith(WORDS)


@pytest.mark.parametrize("saved", ["ansi", "utf-16"])
def test_localm_music_takes_the_lyrics_of_such_a_file(tmp_path, monkeypatch, saved):
    from types import SimpleNamespace

    from click.testing import CliRunner

    from localm.cli import main, media
    got = {}
    backend = SimpleNamespace(settings=lambda _c: {}, prepare_for_job=lambda _s, _c: {}, supports=lambda *_a: False,
                              _impl=lambda _s: object())
    monkeypatch.setattr(media, "_media_plugin", lambda *_a: backend)
    monkeypatch.setattr(media, "_refuse_unsaved_private", lambda *_a: None)
    monkeypatch.setattr(media, "_workflow_kwargs", lambda *_a, **_k: {})
    monkeypatch.setattr(media, "_via_backend", lambda *_a, lyrics=None, **_k: got.update(lyrics=lyrics))
    song = tmp_path / "song.txt"
    song.write_bytes(SAVED[saved])

    ran = CliRunner().invoke(main, ["music", "tags", "--lyrics", str(song)])

    assert ran.exit_code == 0, ran.output
    assert got["lyrics"] == WORDS


def test_a_lyrics_file_that_is_no_text_is_said(tmp_path, capsys):
    from localm.cli import media
    path = tmp_path / "song.bin"
    path.write_bytes(b"\x00\x01\x02")
    with pytest.raises(SystemExit) as stopped:
        media._lyrics_text(str(path))
    assert stopped.value.code == 2 and "is not a text file" in capsys.readouterr().out


@pytest.mark.parametrize("saved", ["utf-8", "utf-8 with a mark", "ansi"])
def test_an_ignore_file_keeps_its_bytes_and_gets_the_entries(tmp_path, saved):
    from localm.plugins.coder.tools import git
    ignore = tmp_path / ".localcoder" / ".gitignore"
    ignore.parent.mkdir()
    ignore.write_bytes(SAVED[saved] + b"\n")
    exclude = tmp_path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True)
    exclude.write_bytes(SAVED[saved] + b"\n")

    git.ensure_private_state_ignored(tmp_path)
    git._ensure_locally_ignored(tmp_path, ".localm-worktrees/")

    for path, entry in ((ignore, b"/sessions/\n"), (exclude, b".localm-worktrees/\n")):
        data = path.read_bytes()
        assert data.startswith(SAVED[saved] + b"\n") and entry in data, path.name


def test_an_ignore_file_git_cannot_read_is_left_and_said(tmp_path):
    from localm.plugins.coder.tools import git
    ignore = tmp_path / ".localcoder" / ".gitignore"
    ignore.parent.mkdir()
    ignore.write_bytes(SAVED["utf-16"])
    exclude = tmp_path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True)
    exclude.write_bytes(SAVED["utf-16"])

    with pytest.raises(OSError, match="git cannot read"):
        git.ensure_private_state_ignored(tmp_path)
    git._ensure_locally_ignored(tmp_path, ".localm-worktrees/")

    assert ignore.read_bytes() == SAVED["utf-16"] and exclude.read_bytes() == SAVED["utf-16"]


def test_an_ignore_file_with_a_line_appended_in_utf16_still_takes_the_entries(tmp_path):
    from localm.plugins.coder.tools import git
    ignore = tmp_path / ".localcoder" / ".gitignore"
    ignore.parent.mkdir()
    before = b"*.tmp\r\n" + "notes.txt\r\n".encode("utf-16-le")
    ignore.write_bytes(before)

    git.ensure_private_state_ignored(tmp_path)

    data = ignore.read_bytes()
    assert data.startswith(before) and b"\n/sessions/\n" in data


@pytest.mark.parametrize("written", [b"/sessions/\r/repl_history\r", b"  /sessions/\n"])
def test_an_entry_git_would_not_read_is_added_again(tmp_path, written):
    from localm.plugins.coder.tools import git
    ignore = tmp_path / ".localcoder" / ".gitignore"
    ignore.parent.mkdir()
    ignore.write_bytes(written)

    git.ensure_private_state_ignored(tmp_path)

    assert b"\n/sessions/\n" in ignore.read_bytes()


def test_an_old_chat_memory_with_a_line_appended_in_utf16_is_read(tmp_path, monkeypatch):
    from localm.plugins.builtin.memory import plug
    path = tmp_path / "chat-memory.md"
    path.write_bytes(b"- likes tea\r\n" + "- has a dog\r\n".encode("utf-16-le"))
    monkeypatch.setattr(plug, "_legacy_memory_file", lambda: path)
    assert plug._read_memory().split("\n")[:2] == ["- likes tea", "- has a dog"]


@pytest.mark.parametrize("saved", SAVED)
def test_the_old_chat_memory_is_read(tmp_path, monkeypatch, saved):
    from localm.plugins.builtin.memory import plug
    path = tmp_path / "chat-memory.md"
    path.write_bytes(SAVED[saved])
    monkeypatch.setattr(plug, "_legacy_memory_file", lambda: path)
    assert plug._read_memory() == WORDS


def test_an_old_chat_memory_that_is_no_text_is_not_taken_for_empty(tmp_path, monkeypatch):
    from localm.plugins.builtin.memory import plug
    path = tmp_path / "chat-memory.md"
    path.write_bytes(codecs.BOM_UTF16_LE + b"a")
    monkeypatch.setattr(plug, "_legacy_memory_file", lambda: path)
    with pytest.raises(OSError):
        plug._read_memory()
