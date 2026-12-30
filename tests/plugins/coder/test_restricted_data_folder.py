"""A session without shell rights does not see localm's data folder.

A Portable install keeps its data in <install>/home, so the folder can lie
inside the coder's project. A restricted session's file tools, its project map,
its notes and its left-behind note leave the whole folder out, and no such
session opens inside it. An owner session is as before.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from localm import config as cfg
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall

MARKER = "restricted-data-folder-marker"
CHAT = "home/chats/private-chat.json"
SENTENCE = ("The project lies in LocaLM's data folder. "
            "A session without shell rights does not open there.")


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project that holds the data folder, with private files in it."""
    root = tmp_path / "Proj"
    home = root / "home"
    (home / "chats").mkdir(parents=True)
    (home / "plugins" / "p").mkdir(parents=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    (home / "chats" / "private-chat.json").write_text(
        '{"title": "%s"}\n' % MARKER, encoding="utf-8")
    (home / "plugins" / "p" / "private_module.py").write_text(
        "def private_name():\n    return shared_helper()\n", encoding="utf-8")
    (root / "a.py").write_text("def shared_helper():\n    return 1\n", encoding="utf-8")
    (root / "notes.txt").write_text("project notes\n", encoding="utf-8")
    return root


def _agent(root: Path, restricted: bool, **kw) -> Agent:
    return Agent(_StubBackend(), cwd=root, auto_approve=True, always_confirm=set(),
                 restricted=restricted, **kw)


def _run(agent: Agent, tool: str, /, **args):
    call = ToolCall(name=tool, args=args, raw="", start=0, end=0)
    return agent._execute_tool(call, interactive=False)


def _private_files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in (root / "home").rglob("*") if p.is_file() and p.parent.name != "run"
            and p.suffix in (".json", ".py") and p.name.startswith("private")}


NAMED = [
    ("read_file", {"path": CHAT}),
    ("outline_file", {"path": "home/plugins/p/private_module.py"}),
    ("edit_file", {"path": CHAT, "old": MARKER, "new": "changed"}),
    ("write_file", {"path": "home/plugins/planted.py", "content": "planted = 1\n"}),
    ("edit_files", {"edits": [{"path": CHAT, "old": MARKER, "new": "changed"}]}),
    ("search_replace", {"pattern": MARKER, "replacement": "changed", "glob": "home/chats/*"}),
    ("grep", {"pattern": MARKER, "path": "home/chats"}),
    ("grep", {"pattern": MARKER, "glob": "home/chats/*.json"}),
    ("list_dir", {"path": "home/chats"}),
    ("tree", {"path": "home"}),
    ("search_files", {"pattern": "*.json", "path": "home"}),
    ("find_references", {"symbol": "shared_helper", "path": "home"}),
]


@pytest.mark.parametrize("name,args", NAMED, ids=[f"{i}-{n}" for i, (n, _a) in enumerate(NAMED)])
def test_a_call_naming_the_data_folder_is_refused(proj, name, args):
    before = _private_files(proj)
    result = _run(_agent(proj, True), name, **args)
    assert _private_files(proj) == before
    assert not (proj / "home" / "plugins" / "planted.py").exists()
    assert MARKER not in result.output and "private" not in result.output.replace(
        str(args.get("path", "")), "").replace(str(args.get("glob", "")), "")
    assert not result.ok and "data folder" in result.output


GATHERING = [
    ("grep", {"pattern": MARKER}),
    ("grep", {"pattern": "private_name"}),
    ("list_dir", {"path": "."}),
    ("tree", {"path": "."}),
    ("search_files", {"pattern": "**/*.json"}),
    ("search_files", {"pattern": "**/*.py"}),
    ("find_references", {"symbol": "shared_helper"}),
]


@pytest.mark.parametrize("name,args", GATHERING,
                         ids=[f"{i}-{n}" for i, (n, _a) in enumerate(GATHERING)])
def test_a_search_from_the_project_leaves_the_data_folder_out(proj, name, args):
    result = _run(_agent(proj, True), name, **args)
    said = result.output
    for private in ("private-chat", "private_module", '{"title"', "home/chats", "home\\chats"):
        assert private not in said, said


@pytest.mark.parametrize("name,args", GATHERING,
                         ids=[f"{i}-{n}" for i, (n, _a) in enumerate(GATHERING)])
def test_an_owner_session_still_searches_the_data_folder(proj, name, args):
    result = _run(_agent(proj, False), name, **args)
    assert any(word in result.output for word in ("private-chat", "private_module", "home")), result.output


LEFT_OUT = [
    ("grep", {"pattern": MARKER}),
    ("list_dir", {"path": "."}),
    ("tree", {"path": "."}),
    ("search_files", {"pattern": "**/*.json"}),
    ("search_replace", {"pattern": "shared_helper", "replacement": "x", "glob": "**/*.py", "dry_run": True}),
    ("find_references", {"symbol": "shared_helper"}),
]


@pytest.mark.parametrize("name,args", LEFT_OUT, ids=[n for n, _a in LEFT_OUT])
def test_the_answer_says_the_data_folder_is_left_out_and_names_no_scope(proj, name, args):
    said = _run(_agent(proj, True), name, **args).output
    assert "LocaLM's data folder" in said
    assert "scope" not in said


def test_with_a_scope_the_answer_names_both(proj):
    said = _run(_agent(proj, True, scope="**/*.py"), "grep", pattern="project notes").output
    assert "outside this session's scope" in said and "LocaLM's data folder" in said


@pytest.mark.parametrize("name,key,extra", [
    ("search_files", "pattern", {}),
    ("grep", "glob", {"pattern": "title"}),
    ("search_replace", "glob", {"pattern": "title", "replacement": "x", "dry_run": True}),
])
def test_a_guessed_file_name_is_not_answered(proj, name, key, extra):
    agent = _agent(proj, True)
    there = _run(agent, name, **{key: "**/private-c*"}, **extra).output
    absent = _run(agent, name, **{key: "**/private-z*"}, **extra).output
    assert there.replace("private-c", "private-z") == absent


@pytest.mark.parametrize("pattern", ["[h]ome/*", "h?me/chats/*", "*ome/**/*.json"])
def test_a_pattern_names_nothing_of_the_data_folder(proj, pattern):
    said = _run(_agent(proj, True), "search_files", pattern=pattern).output
    assert "auth.json" not in said and "private-chat" not in said


def test_a_large_folder_is_looked_through_without_a_lookup_per_file(proj, monkeypatch):
    from localm.plugins.coder import data_guard
    for place in ("many", ".venv"):
        (proj / place).mkdir(exist_ok=True)
        for i in range(60):
            (proj / place / f"f{i}.txt").write_text("needle\n", encoding="utf-8")
    agent = _agent(proj, True)
    seen: list = []
    real = data_guard.in_data_folder
    monkeypatch.setattr(data_guard, "in_data_folder", lambda *a, **kw: seen.append(a) or real(*a, **kw))
    assert "needle" in _run(agent, "grep", pattern="needle").output
    assert len(seen) < 30, len(seen)


def test_a_file_link_into_the_data_folder_stays_out_of_a_search(proj):
    try:
        (proj / "note.txt").symlink_to(proj / "home" / "chats" / "private-chat.json")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"cannot create a file link here: {e}")
    assert MARKER not in _run(_agent(proj, True), "grep", pattern=MARKER[:4]).output.replace(MARKER[:4] + "'", "")


ODD = ["~/../home/chats/private-chat.json", "x[/../home/chats/private-chat.json"]


@pytest.mark.parametrize("spelled", ODD, ids=["tilde", "bracket"])
@pytest.mark.parametrize("name,extra", [
    ("read_file", {}),
    ("edit_file", {"old": MARKER, "new": "changed"}),
    ("write_file", {"content": "changed\n"}),
])
def test_a_path_the_guard_could_read_differently_is_still_refused(proj, spelled, name, extra):
    before = _private_files(proj)
    result = _run(_agent(proj, True), name, path=spelled, **extra)
    assert _private_files(proj) == before
    assert MARKER not in result.output and not result.ok and "data folder" in result.output


@pytest.mark.parametrize("spelled", ["~/../home/auth.json", "x[/../home/auth.json"], ids=["tilde", "bracket"])
def test_an_owner_is_asked_for_a_key_file_under_any_spelling(proj, spelled):
    (proj / "home" / "auth.json").write_text(f'[{{"secret": "{MARKER}"}}]\n', encoding="utf-8")
    asked: list = []
    agent = _agent(proj, False, confirm_handler=lambda call, **_kw: asked.append(call) or False)
    result = _run(agent, "read_file", path=spelled)
    assert len(asked) == 1 and MARKER not in result.output


def test_project_parts_name_no_folder_of_the_data_folder(proj):
    (proj / "home" / "plugins" / "p" / "pyproject.toml").write_text(
        '[project]\nname = "p"\nrequires-python = ">=3.9"\n', encoding="utf-8")
    assert "home/plugins" in str(_agent(proj, False)._system_prompt)
    assert "home/plugins" not in str(_agent(proj, True)._system_prompt)


@pytest.mark.parametrize("name", ["git_diff", "git_log"])
def test_git_answers_the_same_for_a_private_file_that_is_there_and_one_that_is_not(proj, name):
    import subprocess
    for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"],
                 ["add", "a.py"], ["commit", "-qm", "one"]):
        subprocess.run(["git", *args], cwd=proj, check=True, capture_output=True)
    there = _run(_agent(proj, True), name, path="home/chats/private-chat.json")
    absent = _run(_agent(proj, True), name, path="home/chats/private-none.json")
    assert not there.ok and not absent.ok
    assert there.output.replace("private-chat", "private-none") == absent.output


def test_search_and_replace_over_the_project_changes_no_private_file(proj):
    before = _private_files(proj)
    result = _run(_agent(proj, True), "search_replace",
                  pattern="shared_helper", replacement="renamed_helper", glob="**/*.py")
    assert _private_files(proj) == before
    assert result.ok and "renamed_helper" in (proj / "a.py").read_text(encoding="utf-8")


def _link_dir(link: Path, target: Path) -> None:
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError, AttributeError) as e:
        pytest.skip(f"cannot create a directory link here: {e}")


def test_a_link_into_the_data_folder_is_the_data_folder(proj):
    _link_dir(proj / "shortcut", proj / "home")
    agent = _agent(proj, True)
    read = _run(agent, "read_file", path="shortcut/chats/private-chat.json")
    assert MARKER not in read.output and not read.ok
    found = _run(agent, "grep", pattern=MARKER)
    assert '{"title"' not in found.output


SPELLINGS = ["./home/chats/private-chat.json", "home/chats/../chats/private-chat.json"]
if sys.platform == "win32":
    SPELLINGS += ["HOME/Chats/private-chat.json", "home\\chats\\private-chat.json",
                  "home./chats/private-chat.json", "home/chats/private-chat.json::$DATA"]


@pytest.mark.parametrize("spelled", SPELLINGS)
def test_another_spelling_of_the_path_is_the_same_file(proj, spelled):
    result = _run(_agent(proj, True), "read_file", path=spelled)
    assert MARKER not in result.output and not result.ok


def test_the_project_map_of_a_restricted_session_has_no_private_file(proj):
    owner = _agent(proj, False)._project_map.to_context_string()
    assert "private_module" in owner
    said = _agent(proj, True)._project_map.to_context_string()
    assert "a.py" in said
    assert "private_module" not in said and "private-chat" not in said


def test_a_restricted_session_neither_reads_nor_writes_the_map_cache(proj):
    from localm.audit import SessionMode
    from localm.plugins.coder.agent.persistence import _project_map_path_for
    _agent(proj, False, mode=SessionMode.LOG)
    cache = _project_map_path_for(proj)
    before = cache.read_bytes()
    said = _agent(proj, True, mode=SessionMode.LOG)._project_map.to_context_string()
    assert "private_module" not in said
    assert cache.read_bytes() == before


def test_a_private_file_that_only_mentions_a_removed_name_is_not_named(proj):
    (proj / "home" / "plugins" / "p" / "private_words.py").write_text(
        "# lonely_name is described here\n", encoding="utf-8")
    (proj / "b.py").write_text("def lonely_name():\n    return 2\n", encoding="utf-8")
    result = _run(_agent(proj, True), "edit_file", path="b.py",
                  old="def lonely_name():\n    return 2\n", new="other = 2\n")
    assert result.ok, result.output
    assert "private_words" not in result.output


def test_removing_a_name_names_no_private_file(proj):
    result = _run(_agent(proj, True), "edit_file", path="a.py",
                  old="def shared_helper():\n    return 1\n", new="value = 1\n")
    assert result.ok, result.output
    assert "private_module" not in result.output


@pytest.mark.parametrize("restricted,seen", [(False, True), (True, False)])
def test_notes_kept_in_the_data_folder_are_not_injected(proj, monkeypatch, restricted, seen):
    from localm.plugins.coder import memory
    notes = proj / "home" / "notes.md"
    notes.write_text(f"note {MARKER}\n", encoding="utf-8")
    (proj / ".localcoder").mkdir()
    (proj / ".localcoder" / "config.toml").write_text('memory_file = "home/notes.md"\n',
                                                      encoding="utf-8")
    monkeypatch.setattr(memory, "_project_trusted", lambda cwd: True)
    agent = _agent(proj, restricted)
    assert (MARKER in agent._memory) is seen
    assert (MARKER in str(agent._system_prompt)) is seen


@pytest.mark.parametrize("place", ["home", "home/work"])
def test_no_restricted_session_opens_inside_the_data_folder(proj, place):
    folder = proj / place
    folder.mkdir(exist_ok=True)
    with pytest.raises(ValueError) as refused:
        _agent(folder, True)
    assert str(refused.value) == SENTENCE
    assert _agent(folder, False).cwd == folder


def test_a_job_without_shell_rights_says_that_it_left_the_folder_out(proj, monkeypatch):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job

    def run_task(self, prompt):
        _run(self, "grep", pattern=MARKER)
        return "done"

    monkeypatch.setattr(Agent, "run_task", run_task)
    monkeypatch.setattr(runner, "_coder_backend", lambda job: _StubBackend())
    out = runner._run_coder(Job(name="c", task_kind="coder", prompt="look around",
                                schedule_kind="interval", schedule=60, cwd=str(proj)))
    assert "[jobs] LocaLM's data folder was left out" in out


def test_a_job_that_met_nothing_of_it_says_nothing(proj, monkeypatch):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job

    def run_task(self, prompt):
        _run(self, "read_file", path="notes.txt")
        return "done"

    monkeypatch.setattr(Agent, "run_task", run_task)
    monkeypatch.setattr(runner, "_coder_backend", lambda job: _StubBackend())
    out = runner._run_coder(Job(name="c", task_kind="coder", prompt="read the notes",
                                schedule_kind="interval", schedule=60, cwd=str(proj)))
    assert "left out" not in out


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def _gui(monkeypatch, tmp_path, root: Path):
    """The coder routes over *root* as the project, and a shared key."""
    from fastapi import FastAPI

    from localm import auth
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui

    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    auth.set_api_key("owner-key-data-folder-0123456789")
    shared = auth.create_key("shared", ["coder"])
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    app.state.root_dir = str(root)
    return app, shared


def test_the_session_route_says_why_it_opens_none_there(proj, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    work = proj / "home" / "work"
    work.mkdir()
    app, shared = _gui(monkeypatch, tmp_path, work)
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=_h(shared["key"]), json={"cwd": "."})
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == SENTENCE


@pytest.mark.usefixtures("close_coder_sessions")
def test_the_memory_route_shows_no_notes_kept_in_the_data_folder(proj, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from localm.plugins.coder import memory
    (proj / "home" / "notes.md").write_text(f"note {MARKER}\n" * 400, encoding="utf-8")
    (proj / ".localcoder").mkdir()
    (proj / ".localcoder" / "config.toml").write_text('memory_file = "home/notes.md"\n',
                                                      encoding="utf-8")
    monkeypatch.setattr(memory, "_project_trusted", lambda cwd: True)
    app, shared = _gui(monkeypatch, tmp_path, proj)
    with TestClient(app) as client:
        made = client.post("/api/coder/sessions", headers=_h(shared["key"]), json={"cwd": "."})
        assert made.status_code == 200, made.text
        r = client.get(f"/api/coder/sessions/{made.json()['id']}/memory",
                       headers=_h(shared["key"]))
    assert r.status_code == 200, r.text
    assert MARKER not in r.text and r.json()["exists"] is False
    assert r.json()["warning"] is None and "notes.md" not in r.text


@pytest.mark.parametrize("restricted", [True, False])
def test_a_project_file_of_the_data_folder_names_no_language(proj, restricted):
    (proj / "home" / "private_name.csproj").write_text("<Project/>\n", encoding="utf-8")
    (proj / "a.cs").write_text("class A {}\n", encoding="utf-8")
    said = str(_agent(proj, restricted=restricted)._build_messages()[0]["content"])
    language = [line for line in said.splitlines() if line.startswith("Project language:")]
    assert not any("private_name" in line for line in language), language


def test_a_project_file_in_a_subfolder_is_still_found(proj):
    (proj / "app").mkdir()
    (proj / "app" / "shown.csproj").write_text("<Project/>\n", encoding="utf-8")
    assert "app/shown.csproj" in str(_agent(proj, restricted=True)._build_messages()[0]["content"])
