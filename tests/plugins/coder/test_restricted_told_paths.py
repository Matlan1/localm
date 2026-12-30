"""A coder session without shell rights is told no full path of this computer by
LocaLM's own texts; the content of files is as it is."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import localm.config as cfg
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.said_paths import told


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
    root = tmp_path / "secret-folder-above" / "Client Zqx Corp" / "Proj"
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


def test_a_call_that_succeeds_has_no_text_rewritten(proj, monkeypatch):
    from localm.plugins.coder.agent import execution

    rewritten: list = []
    monkeypatch.setattr(execution, "told", lambda text, *a: rewritten.append(text) or text)
    agent = _agent(proj)
    agent.on_event = lambda event: None
    assert _run(agent, "read_file", path="src/a.py").ok
    assert _run(agent, "write_file", path="src/b.py", content="y = 1\n").ok
    assert rewritten == []
    assert not _run(agent, "read_file", path="gone.py").ok
    assert rewritten


def test_the_owner_is_told_the_full_path(proj):
    said = _run(_agent(proj, restricted=False), "read_file", path="gone.py")
    assert str(proj) in said.output


def test_what_the_call_itself_wrote_stays(proj):
    agent = _agent(proj)
    said = _run(agent, "edit_file", path="src/a.py", old_string="#!/usr/bin/env python", new_string="y")
    assert not said.ok
    assert "Looking for: '#!/usr/bin/env python'" in said.output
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


@pytest.mark.parametrize("cut", ["secret-folder-above", "Client"])
def test_a_guessed_part_of_the_folder_uncovers_nothing_after_it(proj, cut):
    text = str(proj)
    guess = text[: text.index(cut) + len(cut)]
    agent = _agent(proj)
    for given in ({"old_string": guess, "new_string": "b"}, {"old_string": f"x {guess} y", "new_string": guess}):
        said = _run(agent, "edit_file", path="gone.py", **given)
        rest = said.output.replace(guess, "") + said.summary.replace(guess, "")
        assert not said.ok and "Zqx Corp" not in rest.replace("Client", "") and "Proj" not in rest, said.output


def test_a_path_the_message_does_not_hold_is_not_put_into_it(proj):
    guess = (proj / "src" / "a.py").as_posix()
    said = _run(_agent(proj), "edit_file", path="src/a.py", old_string="zzz", new_string=guess)
    assert not said.ok and "src/a.py" in said.output
    _clean(said.output + said.summary, proj)


@pytest.mark.parametrize("tool", ["read_file", "list_dir", "no_such_tool"])
def test_an_argument_with_control_characters_is_an_ordinary_error(proj, tool):
    assert not _run(_agent(proj), tool, path="gone\x005\x00/x").ok


def test_the_content_of_a_file_is_never_rewritten(proj):
    content = f"a = 1\n[not atomic] see {proj / 'kept.txt'}\n"
    (proj / "src" / "note.py").write_text(content, encoding="utf-8")
    said = _run(_agent(proj), "read_file", path="src/note.py")
    assert said.ok and str(proj / "kept.txt") in said.output


@pytest.mark.parametrize("restricted", [True, False])
def test_the_line_about_a_file_written_in_place(proj, monkeypatch, restricted):
    from localm import storekit

    def in_place(path, data, *args, **kwargs):
        path.write_bytes(data)
        return f"{path.name} could not be replaced in one step ({proj / '.hidden.tmp'})"

    monkeypatch.setattr(storekit, "replace_file", in_place)
    agent = _agent(proj, restricted=restricted)
    events: list = []
    agent.on_event = events.append
    said = _run(agent, "write_file", path="src/new.py", content="y = 2\n")
    assert said.ok and "[not atomic]" in said.output
    shown = [e["output"] for e in events if e.get("type") == "tool_result"]
    for text in [said.output, *shown]:
        assert (str(proj) in text) is not restricted, text


@pytest.mark.parametrize("stalls", [0, 2])
def test_the_report_of_a_cut_off_write_names_no_folder(proj, tmp_path, monkeypatch, stalls):
    from localm.plugins.coder.agent import cut_writes

    stored = tmp_path / "home" / "coder" / "kept" / "abc" / "big.py"
    kept = cut_writes.Kept(text="a\n", stalls=stalls, stored=stored)
    agent = _agent(proj)
    agent._kept_writes = {"big.py": kept}
    monkeypatch.setattr(cut_writes, "standing", lambda *a: "big.py is NOT written")
    answer = agent._with_kept_report("done")
    assert "big.py" in answer and str(tmp_path) not in answer, answer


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
        from localm.plugins.coder.sessions import CoderSession

        def fail(self, text):
            raise RuntimeError(f"model file is missing ({proj / 'm.gguf'})")

        monkeypatch.setattr(CoderSession, "run_estimate", fail)
        failed = client.post(f"/api/coder/sessions/{sid}/estimate", headers=key, json={"text": "plan it"})
        assert failed.status_code == 502 and "m.gguf" in failed.text, failed.text
        _clean(failed.json()["detail"], proj)
        whole = client.get("/api/coder/sessions", headers={"Authorization": f"Bearer {owner}"}).json()["sessions"][0]["cwd"]
        assert Path(whole) == proj.resolve()


# Lines of a file that read like paths of this computer.
PATH_LINES = ["#!/usr/bin/env python3", "LOG = '/var/log/app/server.log'", "port = 8080",
              'CONF = "/etc/nginx/nginx.conf"', "TOOL = r'C:\\Program Files\\Tool\\tool.exe'"]
MISSED = "LOG = '/var/log/app/serve.log'\nport = 8081\nCONF = 1\nTOOL = 2"


def _run_sh(proj) -> None:
    (proj / "src" / "run.sh").write_text("\n".join(PATH_LINES) + "\n", encoding="utf-8")


def _numbered(said: str, lines: list) -> None:
    """Every numbered line *said* shows is the line of that number of *lines*."""
    found = re.findall(r"^ *(\d+): (.*)$", said, re.M)
    assert found, said
    for number, text in found:
        assert text == lines[int(number) - 1], said


@pytest.mark.parametrize("tool, args", [
    ("edit_file", {"path": "src/run.sh", "old_string": MISSED, "new_string": "x"}),
    ("edit_files", {"edits": [{"path": "src/run.sh", "old": MISSED, "new": "x"}]}),
])
def test_a_missed_edit_quotes_the_file_as_it_is(proj, tool, args):
    _run_sh(proj)
    said = _run(_agent(proj), tool, **args)
    assert not said.ok
    _numbered(said.output, PATH_LINES)
    assert f"The file has, at line 2: `{PATH_LINES[1]}`" in said.output, said.output
    assert repr(PATH_LINES[0]) in said.output, said.output


def test_a_patch_that_does_not_apply_quotes_the_file_as_it_is(proj):
    _run_sh(proj)
    diff = "@@ -1,3 +1,3 @@\n #!/usr/bin/env python3\n-LOG = '/var/log/app/serve.log'\n+LOG = 1\n port = 8080\n"
    said = _run(_agent(proj), "patch_file", path="src/run.sh", diff=diff)
    assert not said.ok
    _numbered(said.output, PATH_LINES)
    assert f"reads {PATH_LINES[1]!r} where the diff has" in said.output, said.output


def test_an_edit_the_syntax_check_refuses_quotes_the_file_as_it_is(proj):
    lines = [PATH_LINES[1], "def f():", "    return " + PATH_LINES[4].split(" = ")[1]]
    (proj / "src" / "app.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    said = _run(_agent(proj), "edit_file", path="src/app.py", old_string="def f():", new_string="def f(:")
    assert not said.ok and "Edit NOT applied" in said.output, said.output
    _numbered(said.output, [lines[0], "def f(:", lines[2], ""])


def test_a_refused_overwrite_quotes_the_file_as_it_is(proj):
    _run_sh(proj)
    said = _run(_agent(proj), "write_file", path="src/run.sh", content="x = 1\n")
    assert not said.ok
    assert f"line 2: `{PATH_LINES[1]}`" in said.output, said.output


def test_what_is_quoted_is_kept_and_the_rest_is_still_told(proj):
    from localm.plugins.coder.said_paths import quoted, telling

    line = f"`{proj.parent / 'other'}`"
    with telling(True, proj):
        said = told(f"{quoted(line)} failed in {proj / 'src' / 'a.py'}", proj)
    assert said == f"{line} failed in {Path('src/a.py')}"
    assert str(proj.parent) not in told(f"cannot read {proj.parent / 'other'}", proj)
