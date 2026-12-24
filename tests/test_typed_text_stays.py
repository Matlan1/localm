# SPDX-License-Identifier: AGPL-3.0-or-later
"""On Windows, what is typed on the command line stays as typed. Only parameters that
name a file or folder have ``~``, variables and ``*`` replaced."""

from __future__ import annotations

import sys

import click
import pytest
from click.testing import CliRunner

from localm.cli import main
from localm.cli import _core
from localm.settings_schema import is_path_setting

#: Text parameters with a path-like word in their name that never take a file.
NOT_A_FILE = {"adapter", "diffusion_model"}
PATH_WORDS = {
    "adapter", "audio", "audios", "cert", "cwd", "dir", "file", "folder", "image", "images",
    "mmproj", "model", "out", "output", "path", "paths", "root", "roots", "spec", "target"}


def _commands(cmd, name=""):
    for key, sub in getattr(cmd, "commands", {}).items():
        yield from _commands(sub, f"{name} {key}".strip())
    if not isinstance(cmd, click.Group):
        yield name, cmd


def test_every_parameter_with_a_path_like_name_is_opened_as_a_file():
    forgotten = {
        f"{name}: {p.name}" for name, cmd in _commands(main) for p in cmd.params
        if isinstance(p.type, click.types.StringParamType) and p.name not in NOT_A_FILE
        and not getattr(p, "is_flag", False)
        and PATH_WORDS & set(p.name.split("_")) and p.name not in _core.PATH_PARAMETERS}
    assert not forgotten


def test_the_list_names_only_parameters_that_exist():
    assert _core.PATH_PARAMETERS <= {p.name for _, cmd in _commands(main) for p in cmd.params}


@pytest.fixture
def typed(tmp_path, monkeypatch):
    """Run a small command with the given arguments as on Windows, from a folder with
    three files, and return what it is given."""
    home = tmp_path / "me"
    home.mkdir()
    for name in ("one.md", "a.txt", "b.txt"):
        (tmp_path / name).write_text("x")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("DEMO_VAR", "secret")
    got = {}

    @click.group()
    def root():
        pass

    @root.command()
    @click.argument("paths", nargs=-1)
    @click.option("--prompt")
    @click.option("--scope", multiple=True)
    @click.option("--image", type=click.Path(), multiple=True)
    @click.option("--model")
    def work(**given):
        got.update(given)

    @root.command()
    @click.argument("key")
    @click.argument("value", required=False)
    def config(**given):
        got.update(given)
    _core._open_file_names(root)

    def run(*args):
        got.clear()
        done = CliRunner().invoke(root, args, catch_exceptions=False)
        assert done.exit_code == 0, done.output
        return dict(got, home=str(home))
    return run


@pytest.mark.parametrize("text", ["~", "$DEMO_VAR costs", "*.txt", "one*", "?.txt"])
def test_other_text_stays_as_typed(typed, text):
    given = typed("work", "--prompt", text, "--scope", text)
    assert (given["prompt"], given["scope"]) == (text, (text,))


def test_a_file_name_is_opened(typed):
    given = typed("work", "--model", "~", "--image", "$DEMO_VAR.png", "--image", "one*")
    assert given["model"] == given["home"]
    assert given["image"] == ("secret.png", "one.md")


def test_a_pattern_for_one_file_needs_exactly_one_match(typed):
    assert typed("work", "--model", "one.*")["model"] == "one.md"
    assert typed("work", "--model", "*.txt")["model"] == "*.txt"
    assert typed("work", "--model", "*.gguf")["model"] == "*.gguf"


def test_a_name_that_exists_is_not_a_pattern(typed, tmp_path):
    for name in ("app1", "app[1]", "$DEMO_VAR"):
        (tmp_path / name).mkdir()
    for name in ("app[1]", "$DEMO_VAR"):
        given = typed("work", name, "--model", name)
        assert (given["model"], given["paths"]) == (name, (name,))
    (tmp_path / "me" / "app[1]").mkdir()
    (tmp_path / "me" / "app1").mkdir()
    assert typed("work", "--model", "~/app[1]")["model"].endswith("app[1]")


def test_the_coder_takes_everything_as_typed(tmp_path, monkeypatch):
    got = {}

    @click.group()
    def root():
        pass

    @root.command("coder")
    @click.option("--cwd", type=click.Path())
    def coder(cwd):
        got["cwd"] = cwd
    _core._open_file_names(root)
    CliRunner().invoke(root, ["coder", "--cwd", "~"], catch_exceptions=False)
    assert got == {"cwd": "~"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows opens file names in localm itself")
def test_the_real_program_opens_file_names(tmp_path, monkeypatch):
    from localm.cli import models
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    got = []
    monkeypatch.setattr(models.add, "callback", lambda **given: got.append(given["path"]))
    done = CliRunner().invoke(main, ["add", "~"], catch_exceptions=False)
    assert (got, done.exit_code) == ([str(tmp_path)], 0), done.output


@pytest.mark.skipif(sys.platform != "win32", reason="Windows opens file names in localm itself")
def test_the_file_of_a_workflow_input_is_opened(tmp_path, monkeypatch):
    from localm.cli import media
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "mask.png").write_bytes(b"x")
    seen = []
    monkeypatch.setattr(media.Path, "is_file", lambda self: seen.append(str(self)) or False)
    with pytest.raises(SystemExit):
        media._workflow_kwargs(None, {}, ("mask=%USERPROFILE%\\mask.png",), (), {})
    assert seen == [str(tmp_path / "mask.png")]


def test_several_files_take_every_match(typed):
    assert sorted(typed("work", "*.txt", "*.gguf")["paths"]) == ["*.gguf", "a.txt", "b.txt"]


def test_the_value_of_a_setting_is_opened_when_it_is_a_file(typed):
    given = typed("config", "comfy_workdir", "~")
    assert given["value"] == given["home"]
    assert typed("config", "user_name", "~")["value"] == "~"
    assert typed("config", "comfy_workdir")["value"] is None


@pytest.mark.parametrize("key, path", [
    ("binary_dir", True), ("rag_allowed_roots", True), ("tls_cert", True), ("workdir", True),
    ("temp_location", True), ("native_vae", True), ("native_clip_l", True),
    ("native_clip_g", True), ("native_t5xxl", True), ("native_llm", True),
    ("native_clip_vision", True), ("native_high_noise_model", True), ("native_steps", False), ("user_name", False), ("", False)])
def test_which_settings_hold_a_file(key, path):
    assert is_path_setting(key) is path


def test_the_launcher_names_no_folder_that_does_not_exist():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "launcher.pyw").read_text(encoding="utf-8")
    assert "~/.localm" not in text
