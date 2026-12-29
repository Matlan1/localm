# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ways a person can type a ComfyUI launch command on Windows, each started for real through
``ensure_comfy`` with a stand-in program that writes down the arguments it got."""
from __future__ import annotations

import json
import os
import sys

import pytest

from localm import cmdline
from localm.media import comfy_client

URL = "http://127.0.0.1:18199"

FORMS = {
    "program quoted": ('"{python}" "{plain}\\probe.py" --x', ["--x"]),
    "program unquoted": ("{python} probe.py --x", ["--x"]),
    "single-quoted word": ('"{python}" probe.py \'hello\'', ["hello"]),
    "value inside the word": ('"{python}" probe.py --out="D:\\my out"', ["--out=D:\\my out"]),
    "value as its own word": ('"{python}" probe.py --out "D:\\my out"', ["--out", "D:\\my out"]),
    "batch unquoted": ("{plain}\\run.bat --x", ["--x"]),
    "batch by its name": ("run.bat --x", ["--x"]),
    "batch quoted, spaced folder": ('"{spaced}\\run.bat" --x', ["--x"]),
    "batch single-quoted, spaced folder": ("'{spaced}\\run.bat' --x", ["--x"]),
    "batch unquoted, apostrophe": ("{apos}\\run.bat --x", ["--x"]),
    "batch in (2)": ('"{paren}\\run.bat" --x', ["--x"]),
    "batch in A&B": ('"{amp}\\run.bat"', []),
    "batch through a variable": ("%FORMDIR%\\run.bat --x", ["--x"]),
    "batch with a redirect": ('"{plain}\\run.bat" --x >nul', ["--x"]),
    "batch and another command": ('"{plain}\\run.bat" --x & echo done', ["--x"]),
    "batch, value as its own word": ('"{plain}\\run.bat" --out "D:\\my out"', ["--out", "D:\\my out"]),
    "batch, value inside the word": ('"{plain}\\run.bat" --out="D:\\out"', ["--out=D:\\out"]),
    "spaced batch and spaced value": ('"{spaced}\\run.bat" --out "D:\\my out"', ["--out", "D:\\my out"]),
    "folder ending in a backslash": ('"{python}" probe.py --out "D:\\out\\"', ["--out", "D:\\out\\"]),
    "spaced folder ending in a backslash": ('"{python}" probe.py --out "D:\\my out\\" --x',
                                            ["--out", "D:\\my out\\", "--x"]),
    "batch, folder ending in a backslash": ('"{plain}\\run.bat" --out "D:\\my out\\"', ["--out", "D:\\my out\\"]),
    "single-quoted word with double quotes": ('"{python}" probe.py \'say "a b"\'', ['say "a b"']),
}


@pytest.mark.skipif(os.name != "nt", reason="Windows command lines")
@pytest.mark.parametrize("form", FORMS)
def test_a_typed_launch_command_gets_its_arguments(tmp_path, monkeypatch, form):
    out = tmp_path / "argv.json"
    folders = {}
    for name, text in {"plain": "plain", "spaced": "Comfy UI", "apos": "O'Brien", "amp": "A&B",
                       "paren": "ComfyUI (2)"}.items():
        folder = tmp_path / text
        folder.mkdir()
        (folder / "probe.py").write_text(
            f"import json, sys\nopen({str(out)!r}, 'w').write(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
        (folder / "run.bat").write_text(f'@"{sys.executable}" "%~dp0probe.py" %*\r\n', encoding="utf-8")
        folders[name] = str(folder)
    monkeypatch.setenv("FORMDIR", folders["plain"])
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    monkeypatch.setattr("localm.media.managed_comfy.is_managed_comfy_installed", lambda: False)
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda url, **kw: None)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: out.exists() and out.read_text() != "")
    monkeypatch.setattr(comfy_client, "_spawned_procs", {})
    comfy_client.mark_comfy_dead(URL)
    command, expected = FORMS[form]

    ok, said = comfy_client.ensure_comfy(URL, launch_cmd=command.format(python=sys.executable, **folders),
                                         workdir=folders["plain"], wait_seconds=30)

    assert ok, said
    assert json.loads(out.read_text()) == expected
    comfy_client.mark_comfy_dead(URL)


@pytest.mark.parametrize("typed, handed", [
    ("'C:\\a b\\run.bat' --x", '"C:\\a b\\run.bat" --x'),
    ("C:\\Users\\O'Brien\\run.bat --x", "C:\\Users\\O'Brien\\run.bat --x"),
    ('run.bat "a \'b\' c"', 'run.bat "a \'b\' c"'),
    ("run.bat --title='a b'", "run.bat --title='a b'"),
])
def test_only_a_word_wrapped_in_single_quotes_changes(typed, handed):
    assert cmdline.windows_line(typed) == handed


def test_a_compile_command_keeps_an_include_path_with_a_space(tmp_path):
    from localm.plugins.coder import versioncheck
    folder = tmp_path / "my inc"
    folder.mkdir()
    entry = {"command": f'g++ -I"{folder}" -DN=1 -c a.cpp', "directory": str(tmp_path)}

    assert versioncheck._entry_flags(entry, tmp_path) == [f"-I{folder}", "-DN=1"]
    assert versioncheck._entry_flags({"command": "  ", "directory": str(tmp_path)}, tmp_path) == []
