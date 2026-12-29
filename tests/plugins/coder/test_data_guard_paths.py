"""localm's own key files stay out of reach of a coder session however a path is written.

The data folder can lie inside the coder's project. A restricted session is
refused such a file, an owner session under auto-approve is asked, and notes
that are one of those files are not read into the prompt.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import pytest

from localm import config as cfg
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall

MARKER = "key-file-marker"


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project that holds the data folder, with a key store in it."""
    root = tmp_path / "proj"
    home = root / "home"
    home.mkdir(parents=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    (home / "auth.json").write_text(f'[{{"note": "{MARKER}"}}]\n', encoding="utf-8")
    return root


def _session(root: Path, restricted: bool, asked: list) -> Agent:
    return Agent(_StubBackend(), cwd=root, auto_approve=True, always_confirm=set(),
                 restricted=restricted,
                 confirm_handler=lambda call, **_kw: asked.append(call) or False)


def _run(agent: Agent, tool: str, /, **args):
    call = ToolCall(name=tool, args=args, raw="", start=0, end=0)
    return agent._execute_tool(call, interactive=False)


FILE_TOOLS = {
    "read_file": lambda path: {"path": path},
    "outline_file": lambda path: {"path": path},
    "find_references": lambda path: {"symbol": "note", "path": path},
    "grep": lambda path: {"pattern": "note", "path": path},
    "edit_file": lambda path: {"path": path, "old": MARKER, "new": "changed"},
    "write_file": lambda path: {"path": path, "content": "changed\n"},
    "edit_files": lambda path: {"edits": [{"path": path, "old": MARKER, "new": "changed"}]},
    "patch_file": lambda path: {"path": path, "diff": f"@@ -1 +1 @@\n-[{{\"note\": \"{MARKER}\"}}]\n+changed\n"},
    "edit_notebook_cell": lambda path: {"path": path, "cell_index": 0, "source": "changed"},
}

WRITTEN = {
    "plain": "home/auth.json",
    "second": "~/../home/auth.json",
    "third": "x[/../home/auth.json",
}


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("path", list(WRITTEN.values()), ids=list(WRITTEN))
@pytest.mark.parametrize("tool", list(FILE_TOOLS))
def test_a_key_file_is_neither_read_nor_changed(proj, tool, path, restricted):
    before = (proj / "home" / "auth.json").read_bytes()
    asked: list = []
    result = _run(_session(proj, restricted, asked), tool, **FILE_TOOLS[tool](path))
    assert (proj / "home" / "auth.json").read_bytes() == before
    assert MARKER not in result.output and not result.ok
    assert len(asked) == (0 if restricted else 1)


FOLDER_TOOLS = {
    "list_dir": lambda path: {"path": path},
    "tree": lambda path: {"path": path},
    "search_files": lambda path: {"pattern": "*", "path": path},
}


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("path", ["home", "~/../home", "x[/../home"], ids=["plain", "second", "third"])
@pytest.mark.parametrize("tool", list(FOLDER_TOOLS))
def test_the_data_folder_is_not_listed(proj, tool, path, restricted):
    asked: list = []
    result = _run(_session(proj, restricted, asked), tool, **FOLDER_TOOLS[tool](path))
    assert "auth.json" not in result.output and not result.ok
    assert len(asked) == (0 if restricted else 1)


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("pattern", ["home/auth.json", "~/../home/auth.json", "x[/../home/auth.json",
                                     "home/*", "**/*.json"],
                         ids=["plain", "second", "third", "folder", "everywhere"])
@pytest.mark.parametrize("tool", ["grep", "search_replace"])
def test_a_pattern_never_opens_a_key_file(proj, tool, pattern, restricted):
    before = (proj / "home" / "auth.json").read_bytes()
    args = ({"pattern": "note", "glob": pattern} if tool == "grep"
            else {"pattern": "note", "replacement": "changed", "glob": pattern})
    result = _run(_session(proj, restricted, []), tool, **args)
    assert (proj / "home" / "auth.json").read_bytes() == before
    assert MARKER not in result.output


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("path", list(WRITTEN.values()), ids=list(WRITTEN))
def test_nothing_is_read_beside_a_call(proj, path, restricted):
    assert _session(proj, restricted, [])._unasked_read_target(path) is None


@pytest.mark.parametrize("path", list(WRITTEN.values()), ids=list(WRITTEN))
def test_a_sub_agent_is_not_given_a_key_file(proj, path):
    asked: list = []
    result = _run(_session(proj, False, asked), "spawn_agent", task="look", files=[path])
    assert len(asked) == 1 and MARKER not in result.output


def _short_name(path: Path) -> str:
    buf = ctypes.create_unicode_buffer(600)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 600):
        return ""
    return Path(buf.value).name


def _windows_writings(root: Path) -> dict:
    target = root / "home" / "auth.json"
    writings = {
        "capitals": "HOME/AUTH.JSON",
        "backslashes": "home\\auth.json",
        "trailing_dot": "home/auth.json.",
        "trailing_blank": "home/auth.json ",
        "stream": "home/auth.json::$DATA",
        "device": "\\\\?\\" + str(target),
        "drive_relative": target.drive + "home\\auth.json",
        "full": str(target),
    }
    short = _short_name(target)
    if short and short.lower() != "auth.json":
        writings["short_name"] = "home/" + short
    return writings


@pytest.mark.skipif(sys.platform != "win32", reason="Windows names")
@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("tool", ["read_file", "edit_file", "write_file"])
def test_a_key_file_stays_out_of_reach_under_every_windows_name(proj, tool, restricted):
    before = (proj / "home" / "auth.json").read_bytes()
    for name, path in _windows_writings(proj).items():
        result = _run(_session(proj, restricted, []), tool, **FILE_TOOLS[tool](path))
        assert (proj / "home" / "auth.json").read_bytes() == before, name
        assert MARKER not in result.output and not result.ok, name


def _link_dir(link: Path, target: Path) -> None:
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError, AttributeError) as e:
        pytest.skip(f"cannot create a directory link here: {e}")


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("path", ["shortcut/auth.json", "~/../shortcut/auth.json", "x[/../shortcut/auth.json"],
                         ids=["plain", "second", "third"])
def test_a_link_to_the_data_folder_changes_nothing(proj, path, restricted):
    _link_dir(proj / "shortcut", proj / "home")
    asked: list = []
    result = _run(_session(proj, restricted, asked), "read_file", path=path)
    assert MARKER not in result.output and not result.ok
    assert len(asked) == (0 if restricted else 1)


@pytest.mark.parametrize("value", ["home/*", "./home/*.json"])
def test_another_tools_path_into_the_data_folder_is_caught(proj, value):
    from localm.plugins.coder import data_guard
    assert data_guard.check("mcp_files_read", {"path": value}, proj, path_args=("path",)) is not None


@pytest.mark.skipif(sys.platform != "win32", reason="network drives are a Windows thing")
@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("path", list(WRITTEN.values()), ids=list(WRITTEN))
def test_a_key_file_is_not_read_in_a_project_on_another_drive(proj, monkeypatch, path, restricted):
    from localm import pathsafe
    drive = proj.drive.lower()
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive", lambda p: str(p)[:2].lower() == drive)
    asked: list = []
    result = _run(_session(proj, restricted, asked), "read_file", path=path)
    assert MARKER not in result.output and not result.ok
    assert len(asked) == (0 if restricted else 1)


@pytest.mark.parametrize("name,target", [("notes ", "home/auth.json"), ("notes", "//home/auth.json")],
                         ids=["first", "second"])
def test_a_search_does_not_follow_a_link_into_a_key_file(proj, name, target):
    if sys.platform == "win32":
        pytest.skip("Windows has no such link names")
    full = str(proj / "home" / "auth.json")
    (proj / name).symlink_to("/" + full if target.startswith("//") else full)
    before = (proj / "home" / "auth.json").read_bytes()
    for restricted in (True, False):
        agent = _session(proj, restricted, [])
        found = _run(agent, "grep", pattern="note").output
        _run(agent, "search_replace", pattern=MARKER, replacement="changed")
        assert MARKER not in found
        assert (proj / "home" / "auth.json").read_bytes() == before


@pytest.mark.parametrize("name", ["LOCALCODER.md", ".localcoder/system.md"], ids=["notes", "instructions"])
def test_a_note_is_not_written_into_a_key_file_and_the_warning_says_why(proj, monkeypatch, name):
    from localm.plugins.coder import memory
    _trusted(monkeypatch)
    link = proj / name
    link.parent.mkdir(exist_ok=True)
    try:
        link.symlink_to(proj / "home" / "auth.json")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create a file link here: {e}")
    before = (proj / "home" / "auth.json").read_bytes()
    if name == "LOCALCODER.md":
        with pytest.raises(OSError, match="one of LocaLM's own files"):
            memory.remember(proj, "a note to keep")
        with pytest.raises(OSError, match="one of LocaLM's own files"):
            memory.forget(proj, "note")
        said = memory.memory_warning(proj)
    else:
        said = memory.custom_instructions_warning(proj)
    assert (proj / "home" / "auth.json").read_bytes() == before
    assert "one of LocaLM's own files" in said


@pytest.mark.skipif(sys.platform != "win32", reason="network drives are a Windows thing")
@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
def test_links_in_a_project_on_another_drive_reach_no_key_file(proj, monkeypatch, restricted):
    from localm import pathsafe
    from localm.plugins.coder import data_guard, memory
    _link_dir(proj / "shortcut", proj / "home")
    drive = proj.drive.lower()
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive", lambda p: str(p)[:2].lower() == drive)
    _trusted(monkeypatch)
    assert data_guard.protected_file(proj / "shortcut" / "auth.json") is not None
    before = (proj / "home" / "auth.json").read_bytes()
    agent = _session(proj, restricted, [])
    for tool, args in (("grep", {"pattern": "note"}), ("grep", {"pattern": "note", "glob": "shortcut/*"}),
                       ("search_replace", {"pattern": "note", "replacement": "changed"})):
        assert MARKER not in _run(agent, tool, **args).output, (tool, args)
    assert (proj / "home" / "auth.json").read_bytes() == before
    try:
        (proj / "LOCALCODER.md").symlink_to(proj / "home" / "auth.json")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create a file link here: {e}")
    assert memory.find_memory_file(proj) is None
    assert MARKER not in str(_session(proj, restricted, [])._system_prompt)


def _long_way(proj, kind: str) -> str:
    """A path to the key store through more links than the guard follows."""
    if kind == "folder":
        _link_dir(proj / "loop", proj)
        return "loop/" * 33 + "home/auth.json"
    if kind == "files":
        target = proj / "home" / "auth.json"
        try:
            for i in range(34):
                (proj / f"hop{i}").symlink_to(target)
                target = proj / f"hop{i}"
        except (OSError, NotImplementedError) as e:
            pytest.skip(f"cannot create a file link here: {e}")
        return "hop33"
    if sys.platform != "linux":
        pytest.skip("Linux names")
    return "/proc/self/root" * 17 + str(proj / "home" / "auth.json")


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
@pytest.mark.parametrize("kind", ["folder", "files", "system"])
@pytest.mark.parametrize("tool", ["read_file", "edit_file"])
def test_a_long_way_to_a_key_file_is_no_way_in(proj, tool, kind, restricted):
    path = _long_way(proj, kind)
    before = (proj / "home" / "auth.json").read_bytes()
    asked: list = []
    result = _run(_session(proj, restricted, asked), tool, **FILE_TOOLS[tool](path))
    assert (proj / "home" / "auth.json").read_bytes() == before
    assert MARKER not in result.output and not result.ok
    # edit_file refuses a file link that ends elsewhere before anyone is asked.
    refused_outright = restricted or (tool == "edit_file" and kind == "files")
    assert len(asked) == (0 if refused_outright else 1)


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
def test_a_search_of_the_project_follows_no_long_way_into_a_key_file(proj, restricted):
    _long_way(proj, "files")
    before = (proj / "home" / "auth.json").read_bytes()
    agent = _session(proj, restricted, [])
    assert MARKER not in _run(agent, "grep", pattern="note").output
    _run(agent, "search_replace", pattern="note", replacement="changed")
    assert (proj / "home" / "auth.json").read_bytes() == before


def _trusted(monkeypatch):
    from localm.plugins.coder import memory
    monkeypatch.setattr(memory, "_project_trusted", lambda cwd: True)


@pytest.mark.parametrize("restricted", [True, False], ids=["shared", "owner"])
def test_a_key_file_named_as_memory_file_is_not_read(proj, monkeypatch, restricted):
    from localm.plugins.coder.memory import find_memory_file, memory_warning
    _trusted(monkeypatch)
    (proj / ".localcoder").mkdir()
    (proj / ".localcoder" / "config.toml").write_text('memory_file = "home/auth.json"\n', encoding="utf-8")
    agent = _session(proj, restricted, [])
    assert MARKER not in str(agent._system_prompt)
    assert find_memory_file(proj) is None
    assert "one of LocaLM's own files" in memory_warning(proj)


@pytest.mark.parametrize("name", ["LOCALCODER.md", ".localcoder/system.md"], ids=["notes", "instructions"])
def test_notes_that_are_a_link_to_a_key_file_are_not_read(proj, monkeypatch, name):
    _trusted(monkeypatch)
    link = proj / name
    link.parent.mkdir(exist_ok=True)
    try:
        link.symlink_to(proj / "home" / "auth.json")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create a file link here: {e}")
    assert MARKER not in str(_session(proj, True, [])._system_prompt)
