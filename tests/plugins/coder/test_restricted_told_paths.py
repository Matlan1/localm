"""A coder session without shell rights is told no full path of this computer by
LocaLM's own texts; the content of files is as it is."""

from __future__ import annotations

from pathlib import Path

import pytest

import localm.config as cfg
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.said_paths import told, told_note


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def proj(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    root = tmp_path / "secret-folder-above" / "Proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    return root


def _agent(root: Path, restricted: bool = True) -> Agent:
    return Agent(_StubBackend(), cwd=root, auto_approve=True, always_confirm=set(),
                 restricted=restricted)


def _run(agent: Agent, tool: str, /, **args):
    call = ToolCall(name=tool, args=args, raw="", start=0, end=0)
    return agent._execute_tool(call, interactive=False)


def _clean(text: str, root: Path) -> None:
    """No full path: a folder under the home folder may be written "~/..."."""
    for whole in (root, root.parent, Path.home()):
        assert str(whole) not in text and whole.as_posix() not in text, text
        assert str(whole).replace("\\", "\\\\") not in text, text


def test_a_path_below_the_folder_is_told_from_it_and_opens_the_file(proj):
    agent = _agent(proj)
    said = _run(agent, "list_dir", path="src/a.py")
    assert not said.ok
    _clean(said.output + said.summary, proj)
    named = said.output.split(": ", 1)[1].strip()
    assert Path(named) == Path("src/a.py")
    assert _run(agent, "read_file", path=named).ok


@pytest.mark.parametrize("tool, args", [
    ("read_file", {"path": "gone.py"}), ("tree", {"path": "gone"}), ("grep", {"pattern": "x", "path": "gone"}),
    ("list_dir", {"path": ".."}), ("read_file", {"path": "../up.txt"}),
    ("edit_file", {"path": "gone.py", "old_string": "a", "new_string": "b"}),
])
def test_an_error_names_no_folder_of_this_computer(proj, tool, args):
    said = _run(_agent(proj), tool, **args)
    assert not said.ok
    _clean(said.output + said.summary, proj)


def test_the_owner_is_told_the_full_path(proj):
    said = _run(_agent(proj, restricted=False), "read_file", path="gone.py")
    assert str(proj) in said.output


def test_what_the_call_itself_wrote_stays(proj):
    agent = _agent(proj)
    said = _run(agent, "edit_file", path="src/a.py", old_string="#!/usr/bin/env python", new_string="y")
    assert not said.ok
    if "#!" in said.output:
        assert "#!/usr/bin/env python" in said.output
    outside = str(proj.parent / "asked.txt")
    said = _run(agent, "read_file", path=outside)
    assert not said.ok and outside in said.output
    assert str(proj) not in said.output.replace(outside, "")


def test_a_folder_beside_the_project_is_not_told_as_part_of_it(tmp_path):
    root = tmp_path / "Proj"
    root.mkdir()
    text = f"cannot open {tmp_path / 'Proj-old' / 'x.py'} and {root}"
    said = told(text, root)
    assert str(tmp_path) not in said and said.endswith(" and .")
    assert said.startswith("cannot open ") and said.split(" and ")[0].endswith("x.py")


def test_a_repr_with_doubled_separators_is_told_from_the_folder(tmp_path):
    root = tmp_path / "Proj"
    root.mkdir()
    said = told(f"[Errno 13] Permission denied: {str(root / 'src' / 'a.py')!r}", root)
    assert str(tmp_path) not in said and str(tmp_path).replace("\\", "\\\\") not in said
    assert "src" in said and "a.py" in said


def test_only_the_note_of_a_successful_write_is_rewritten(tmp_path):
    root = tmp_path / "Proj"
    root.mkdir()
    content = f"see {root / 'kept.txt'}"
    note = f"\n[not atomic] a.py could not be replaced in one step ({root / '.a.tmp'})"
    said = told_note(content + note, root)
    assert said.startswith(content + "\n[not atomic] ")
    assert str(root) not in said[len(content):]


def test_undo_names_the_file_from_the_folder(proj):
    agent = _agent(proj)
    events: list = []
    agent.on_event = events.append
    assert _run(agent, "write_file", path="src/new.py", content="y = 2\n").ok
    summary = agent.undo()
    assert "new.py" in summary
    _clean(summary, proj)
    for event in events:
        if event.get("type") == "undone":
            _clean(event["text"], proj)


def test_a_session_tells_its_own_texts_the_same_way(proj):
    from localm.plugins.coder.sessions import CoderSession

    for restricted in (True, False):
        session = CoderSession(backend=_StubBackend(), cwd=proj, restricted=restricted)
        try:
            session._push({"type": "error", "text": f"OSError: cannot read {proj / 'src' / 'a.py'}"})
            said = session.history[-1]["text"]
            assert (str(proj) in said) is not restricted, said
        finally:
            session.close()


@pytest.mark.usefixtures("close_coder_sessions")
def test_the_routes_show_the_folder_whole_to_the_owner_only(proj, monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm import auth
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui

    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    owner = "owner-key-told-paths-0123456789"
    auth.set_api_key(owner)
    shared = auth.create_key("shared", ["coder"])
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch_model, active_model=lambda: "m")
    app.state.root_dir = str(proj)
    (proj / "LOCALCODER.md").write_text("notes\n", encoding="utf-8")
    key = {"Authorization": f"Bearer {shared['key']}"}
    with TestClient(app) as client:
        made = client.post("/api/coder/sessions", headers=key, json={"cwd": "."})
        assert made.status_code == 200, made.text
        sid = made.json()["id"]
        answers = [made.json()["cwd"], client.get("/api/coder/sessions", headers=key).json()["sessions"][0]["cwd"],
                   client.get(f"/api/coder/sessions/{sid}/memory", headers=key).json()["path"]]
        for answer in answers:
            _clean(answer, proj)
        assert answers[0].endswith("Proj")
        whole = client.get("/api/coder/sessions", headers={"Authorization": f"Bearer {owner}"}).json()["sessions"][0]["cwd"]
        assert Path(whole) == proj.resolve()
