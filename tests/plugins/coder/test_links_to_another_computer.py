# SPDX-License-Identifier: AGPL-3.0-or-later
"""The readers of project files nobody named follow no link to another computer until the user
says yes to the project's links.

A folder beside the project stands for the other computer: ``_leads_away`` is
told that paths in it are on one, and ``share_of`` names its share, so the tests
run on every system.
"""

import os
import threading
import time
from pathlib import Path

import pytest

from localm.audit import NullAuditLog, SessionMode
from localm.plugins.coder import (data_guard, display, hook_trust, langdetect, memory,
                                  project_config, verify, versioncheck)
from localm.plugins.coder.cli import hooks_cli, repl
from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.toolchains import LanguageContext
from localm.plugins.coder.tools import shell
from tests.plugins.coder.test_session_test_gate import _call, _make_agent, _run

FAR = "\\\\far\\share"

FILES = {
    "package.json": '{"scripts": {"test": "jest"}, "packageManager": "pnpm@9"}',
    "pyproject.toml": "[project]\nrequires-python = '>=3.11'\n",
    "Makefile": "test:\n\techo\n",
    "LOCALCODER.md": "a fact\n",
    ".localcoder/config.toml": 'verify = "echo from-the-link"\nalways_confirm = ["write_file"]\n',
    ".localcoder/memory.md": "a fact\n",
    ".localcoder/system.md": "be brief\n",
}

LINKED = [".localcoder/config.toml", ".localcoder/memory.md", ".localcoder/system.md",
          "LOCALCODER.md", "Makefile", "package.json", "pyproject.toml", "src"]


def _link(link, target, is_dir=False):
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except OSError as e:
        pytest.skip(f"no symlinks here: {e}")


@pytest.fixture()
def project(tmp_path):
    """A project whose files, and its src folder, are links into ``elsewhere``."""
    elsewhere, proj = tmp_path / "elsewhere", tmp_path / "proj"
    (elsewhere / "src" / "main" / "kotlin").mkdir(parents=True)
    (elsewhere / "pom.xml").write_text("<project/>", encoding="utf-8")
    proj.mkdir()
    (proj / ".localcoder").mkdir()
    for name, text in FILES.items():
        target = elsewhere / name.replace("/", "_")
        target.write_text(text, encoding="utf-8")
        _link(proj / name, target)
    _link(proj / "src", elsewhere / "src", is_dir=True)
    langdetect._cache.clear()
    return proj


@pytest.fixture(autouse=True)
def _nothing_allowed_yet(monkeypatch):
    monkeypatch.setattr(data_guard, "_ALLOWED", {})
    monkeypatch.setattr(hook_trust, "_SESSION", {})


@pytest.fixture()
def far(monkeypatch, tmp_path):
    away = os.path.normcase(str(tmp_path / "elsewhere"))
    share_of = data_guard.share_of

    def there(path):
        return os.path.normcase(os.path.abspath(path)).startswith(away)

    monkeypatch.setattr(data_guard, "_leads_away", lambda path, near, mapped: there(path))
    monkeypatch.setattr(data_guard, "share_of", lambda path: FAR if there(path) else share_of(path))


def test_near_links_are_read_as_before(project):
    assert {lang.name for lang in langdetect.detect_languages(project)} >= {"javascript", "python"}
    # LOCALCODER.md waits: a link that leaves an untrusted project is passed over.
    assert memory.find_memory_file(project) == project / ".localcoder" / "memory.md"
    assert project_config.find_project_config(project) is not None
    assert langdetect.package_manager(project) == "pnpm"


def test_nothing_is_read_through_a_link_to_another_computer(project, far):
    assert langdetect.detect_languages(project) == ()
    assert not langdetect.has_build_file(project)
    assert langdetect.package_manager(project) == "npm"
    assert memory.find_memory_file(project) is None
    assert project_config.find_project_config(project) is None
    assert verify.detect_verify_command(project) is None
    assert memory._existing_instructions_file(project) is None
    with pytest.raises(project_config.ProjectConfigUnreadable):
        project_config.read_project_config_file(project / ".localcoder" / "config.toml")


def test_the_test_detection_reads_nothing_through_such_a_link(project, far):
    kind, _value = shell._detect_test(project)

    assert kind == "none", kind


def test_such_a_link_reads_as_not_there(project, far):
    near = data_guard.near_path(project)

    assert not (near / "package.json").is_file()
    assert not (near / "package.json").exists()
    assert not (near / "src" / "main" / "kotlin").is_dir()
    assert list((near / "src").glob("*")) == []
    assert list(near.glob("*/main")) == []
    assert (near / "src").resolve() == (project / "src").absolute()
    with pytest.raises(FileNotFoundError):
        (near / "Makefile").read_text(encoding="utf-8")


def test_an_ordinary_file_is_read_as_before(project, far):
    (project / "plain.txt").write_text("here", encoding="utf-8")
    near = data_guard.near_path(project)

    assert (near / "plain.txt").read_text(encoding="utf-8") == "here"
    assert [p.name for p in near.glob("plain*")] == ["plain.txt"]


def test_a_project_with_links_of_its_own_is_read_as_before(tmp_path, far):
    proj, beside = tmp_path / "proj", tmp_path / "beside"
    (proj / "real" / "src").mkdir(parents=True)
    beside.mkdir()
    (proj / "real" / "package.json").write_text(FILES["package.json"], encoding="utf-8")
    (beside / "pyproject.toml").write_text(FILES["pyproject.toml"], encoding="utf-8")
    _link(proj / "package.json", proj / "real" / "package.json")
    _link(proj / "pyproject.toml", beside / "pyproject.toml")
    _link(proj / "src", proj / "real" / "src", is_dir=True)
    langdetect._cache.clear()

    assert {lang.name for lang in langdetect.detect_languages(proj)} >= {"javascript", "python"}
    assert langdetect.package_manager(proj) == "pnpm"
    near = data_guard.near_path(proj)
    assert (near / "src").is_dir()
    assert (near / "package.json").read_text(encoding="utf-8") == FILES["package.json"]


def test_the_links_to_another_computer_are_listed(project, far):
    assert [name for name, _target in data_guard.far_links(str(project))] == LINKED


def test_links_in_folders_below_and_a_config_above_are_listed(tmp_path, far):
    target = tmp_path / "elsewhere" / "f"
    target.parent.mkdir()
    target.write_text("x", encoding="utf-8")
    proj = tmp_path / "top" / "proj"
    for folder in (proj / "web", proj / "node_modules", tmp_path / "top" / ".localcoder"):
        folder.mkdir(parents=True)
    _link(proj / "web" / "package.json", target)
    _link(proj / "node_modules" / "x", target)
    _link(tmp_path / "top" / ".localcoder" / "config.toml", target)

    assert [name for name, _target in data_guard.far_links(str(proj))] == [
        "../.localcoder/config.toml", "web/package.json"]


def test_one_question_covers_all_the_links(project, far):
    hooks = ToolHooks.load(project)

    assert [name.partition(":")[0] for name in hooks.own] == ["links"]
    assert hooks.describe_own(True) == [
        f".localcoder/config.toml and 7 more files are links to another computer: {FAR}. "
        "LocaLM reads them only after your yes."]
    assert hooks.links_unanswered()


def test_one_link_is_named_alone(tmp_path, far):
    target = tmp_path / "elsewhere" / "package.json"
    target.parent.mkdir()
    target.write_text("{}", encoding="utf-8")
    (tmp_path / "proj").mkdir()
    _link(tmp_path / "proj" / "package.json", target)

    assert ToolHooks.load(tmp_path / "proj").describe_own(True) == [
        f"package.json is a link to another computer: {FAR}. LocaLM reads it only after your yes."]


@pytest.mark.parametrize("yes", [True, False])
def test_the_files_are_read_only_after_a_yes(project, far, yes):
    hooks = ToolHooks.load(project)
    hooks.trust_for_session() if yes else hooks.refuse()

    assert (project_config.find_project_config(project) is not None) is yes
    assert bool(langdetect.detect_languages(project)) is yes
    assert (langdetect.package_manager(project) == "pnpm") is yes
    assert (memory.find_memory_file(project) == project / "LOCALCODER.md") is yes
    assert (shell._detect_test(project)[0] != "none") is yes


def test_a_kept_yes_holds_later_until_the_links_change_or_are_forgotten(project, far, monkeypatch, tmp_path):
    ToolHooks.load(project).remember_trust()
    monkeypatch.setattr(data_guard, "_ALLOWED", {})
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    assert project_config.find_project_config(project) is not None

    _link(project / "go.mod", tmp_path / "elsewhere" / "pom.xml")
    assert project_config.find_project_config(project) is None

    (project / "go.mod").unlink()
    assert project_config.find_project_config(project) is not None
    agent = _make_agent(project)
    hooks_cli.handle_hooks_command("forget", agent)
    assert project_config.find_project_config(project) is None


def test_the_trust_flag_covers_what_the_links_hold(project, far):
    hooks_cli.settle_project_trust(project, trust_flag=True, can_prompt=False)

    assert project_config.load_project_config(project)["verify"] == "echo from-the-link"


@pytest.mark.parametrize("answers, asked, read", [(["y", "y"], 2, True), (["n", "n"], 2, False)])
def test_the_terminal_asks_before_the_settings_are_read(project, far, monkeypatch, answers, asked, read):
    said = []
    monkeypatch.setattr(hooks_cli.console, "input",
                        lambda prompt: said.append(prompt) or answers[len(said) - 1])

    hooks_cli.settle_project_trust(project, trust_flag=False, can_prompt=True)

    assert len(said) == asked
    assert (project_config.load_project_config(project).get("verify") == "echo from-the-link") is read


def test_cd_asks_before_the_folder_is_read(project, far, monkeypatch, tmp_path):
    (tmp_path / "start").mkdir()
    agent = _make_agent(tmp_path / "start")
    monkeypatch.setattr(hooks_cli.console, "input", lambda prompt: "y")

    repl._handle_command(f"/cd {project}", agent)

    assert agent.cwd == project.resolve()
    assert "write_file" in agent.always_confirm


@pytest.mark.parametrize("yes", [False, True])
def test_a_run_says_once_which_files_were_left_out(project, far, yes):
    if yes:
        hooks_cli.settle_project_trust(project, trust_flag=True, can_prompt=False)
    agent, events = _make_agent(project), []
    agent.on_event = events.append

    _run(agent, "hello", [])
    _run(agent, "hello again", [])

    said = [e for e in events if str(e.get("text", "")).startswith("Left out")]
    assert [e["text"] for e in said] == ([] if yes else [
        f"Left out, because they are links to another computer: {', '.join(LINKED)}."])
    assert [(e["code"], e["names"], e["count"]) for e in said] == (
        [] if yes else [("links_left_out", ", ".join(LINKED), len(LINKED))])


def test_a_scheduled_job_says_what_it_left_out(project, far, monkeypatch, tmp_path):
    from localm.plugins.builtin.jobs import runner as jobs
    from localm.plugins.builtin.jobs.store import Job
    from localm.plugins.coder.agent import Agent
    from tests.plugins.coder.test_audit_log_session_identity import _StubBackend
    monkeypatch.setattr(jobs, "_coder_backend", lambda job: _StubBackend())
    monkeypatch.setattr(jobs, "_cwd_trusted", lambda job: True)
    monkeypatch.setattr(Agent, "_call_llm", lambda self, *a, **k: "Done.")

    out = jobs._run_coder(Job(name="j", task_kind="coder", prompt="look around", cwd=str(project)))

    assert "[jobs] Left out, because they are links to another computer: " in out, out


def _one_far_link(tmp_path, proj):
    target = tmp_path / "elsewhere" / "package.json"
    target.parent.mkdir()
    target.write_text(FILES["package.json"], encoding="utf-8")
    proj.mkdir(parents=True)
    _link(proj / "package.json", target)


def test_forgetting_in_a_folder_below_a_project_forgets_its_links_too(tmp_path, far):
    proj = tmp_path / "top" / "sub"
    _one_far_link(tmp_path, proj)
    (tmp_path / "top" / ".localcoder").mkdir()
    (tmp_path / "top" / ".localcoder" / "config.toml").write_text("auto_approve = true\n", encoding="utf-8")
    ToolHooks.load(proj).remember_trust()
    project_config.find_project_config(proj)
    assert langdetect.package_manager(proj) == "pnpm"

    hooks_cli.handle_hooks_command("forget", _make_agent(proj))
    project_config.find_project_config(proj)

    assert langdetect.package_manager(proj) == "npm"


def test_the_page_shows_trusts_and_forgets_the_links(tmp_path, far, monkeypatch):
    from fastapi.testclient import TestClient

    from tests.plugins.coder.test_audit_log_session_identity import _coder_app
    proj = tmp_path / "proj"
    _one_far_link(tmp_path, proj)
    client, owner = TestClient(_coder_app(tmp_path, monkeypatch)), {"Authorization": "Bearer ownersecret"}

    shown = client.get("/api/coder/hooks", params={"cwd": str(proj)}, headers=owner).json()
    assert shown["waiting"] == [
        f"package.json is a link to another computer: {FAR}. LocaLM reads it only after your yes."]
    trusted = client.post("/api/coder/hooks/trust", headers=owner,
                          json={"cwd": str(proj), "digest": shown["digest"]})
    assert trusted.status_code == 200
    project_config.find_project_config(proj)
    assert langdetect.package_manager(proj) == "pnpm"

    forgot = client.post("/api/coder/hooks/forget", headers=owner, json={"cwd": str(proj)})
    assert forgot.json() == {"forgotten": True}


def test_a_linked_localcoder_folder_is_not_looked_into(tmp_path, far):
    folder = tmp_path / "elsewhere" / "cfg"
    folder.mkdir(parents=True)
    (folder / "system.md").write_text("be brief\n", encoding="utf-8")
    (tmp_path / "proj").mkdir()
    _link(tmp_path / "proj" / ".localcoder", folder, is_dir=True)

    assert hook_trust.project_content(tmp_path / "proj") == []


def test_a_share_is_named_the_same_in_every_spelling():
    for spelled in ("\\\\server\\share\\a", "//server/share/a", "\\\\?\\UNC\\server\\share\\a"):
        assert data_guard.share_of(spelled) == "\\\\server\\share", spelled


@pytest.mark.skipif(os.name != "nt", reason="a share path is one only on Windows")
def test_a_link_through_this_computers_own_share(tmp_path):
    target = tmp_path / "elsewhere" / "package.json"
    target.parent.mkdir()
    target.write_text(FILES["package.json"], encoding="utf-8")
    drive, rest = os.path.splitdrive(str(target))
    shared = f"\\\\localhost\\{drive[0]}${rest}"
    if not os.path.isfile(shared):
        pytest.skip("this computer's drive share cannot be read")
    proj = tmp_path / "proj"
    proj.mkdir()
    _link(proj / "package.json", shared)

    assert [name for name, _target in data_guard.far_links(str(proj))] == ["package.json"]
    assert langdetect.package_manager(proj) == "npm"
    hooks = ToolHooks.load(proj)
    assert f"\\\\localhost\\{drive[0]}$." in hooks.describe_own(True)[0]
    hooks.trust_for_session()
    assert project_config.find_project_config(proj) is None
    assert langdetect.package_manager(proj) == "pnpm"


@pytest.mark.skipif(os.name != "nt", reason="a drive has a share path on Windows only")
def test_a_project_on_a_share_is_detected_as_on_its_drive(tmp_path):
    drive, rest = os.path.splitdrive(str(tmp_path))
    shared = Path(f"\\\\localhost\\{drive[0]}$" + rest)
    if not shared.is_dir():
        pytest.skip("the drive has no share here")
    (tmp_path / "pyproject.toml").write_text("[project]\nrequires-python = '>=3.11'\n", encoding="utf-8")
    langdetect._cache.clear()

    on_drive = [(lang.name, lang.version) for lang in langdetect.detect_languages(tmp_path)]
    on_share = [(lang.name, lang.version) for lang in langdetect.detect_languages(shared)]

    assert on_drive and on_share == on_drive


# --- the question ------------------------------------------------------------- #

SECOND_LINE = "To read them, this computer connects to that one, and Windows signs in there with your account."
PROMPT = "Read them? [y] this session, [a] always (until they change), [N] no (they are left out): "
SHARE = "\\\\server\\share"


@pytest.mark.parametrize("typed, said", [
    ("y", (True, False)), ("a", (True, True)), ("n", (False, False)), ("", (False, False))])
def test_the_terminal_question_about_links(monkeypatch, typed, said):
    shown, prompts = [], []
    monkeypatch.setattr(display.console, "print", lambda text="", *a, **k: shown.append(str(text)))
    monkeypatch.setattr(display.console, "input", lambda prompt: prompts.append(str(prompt)) or typed)

    assert display.ask_links(hook_trust.LinksQuestion("package.json", 2, [SHARE])) == said

    assert shown == [f"This project has links to another computer: package.json and 2 more ({SHARE}).",
                     SECOND_LINE]
    assert prompts == [PROMPT]


@pytest.mark.parametrize("question, first", [
    (("package.json", 0, [SHARE]), f"This project has links to another computer: package.json ({SHARE})."),
    (("main.cpp", 0, [SHARE], True), f"main.cpp includes a file from another computer: {SHARE}.")])
def test_the_first_line_of_the_terminal_question(monkeypatch, question, first):
    shown = []
    monkeypatch.setattr(display.console, "print", lambda text="", *a, **k: shown.append(str(text)))
    monkeypatch.setattr(display.console, "input", lambda prompt: "n")

    display.ask_links(hook_trust.LinksQuestion(*question))

    assert shown[0] == first


def test_the_question_names_the_links_until_it_is_answered(project, far):
    question = hook_trust.links_question(project)
    assert question._asdict() == {
        "first": ".localcoder/config.toml", "more": 7, "shares": [FAR], "include": False}

    hook_trust.answer_links(project, True, False)

    assert hook_trust.links_question(project) is None
    assert project_config.find_project_config(project) is not None


def test_a_no_without_the_box_holds_for_this_process(project, far, monkeypatch):
    hook_trust.answer_links(project, False, False)
    assert hook_trust.links_question(project) is None
    assert project_config.find_project_config(project) is None

    monkeypatch.setattr(hook_trust, "_SESSION", {})

    assert hook_trust.links_question(project) is not None


def test_a_no_with_the_box_is_kept_until_the_project_is_trusted(project, far, monkeypatch):
    hook_trust.answer_links(project, False, True)
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    assert hook_trust.links_question(project) is None
    assert project_config.find_project_config(project) is None

    ToolHooks.load(project).remember_trust()
    monkeypatch.setattr(hook_trust, "_SESSION", {})

    assert project_config.find_project_config(project) is not None


def test_the_trust_flag_overrides_a_kept_no(tmp_path, far, monkeypatch):
    proj = tmp_path / "proj"
    _one_far_link(tmp_path, proj)
    hook_trust.answer_links(proj, False, True)
    monkeypatch.setattr(hook_trust, "_SESSION", {})

    hooks_cli.settle_project_trust(proj, trust_flag=True, can_prompt=False)
    project_config.find_project_config(proj)

    assert langdetect.package_manager(proj) == "pnpm"


def test_a_no_to_the_links_stays_a_no_when_the_project_is_trusted(project, far, monkeypatch):
    shown, answers = [], iter(["n", "a"])
    monkeypatch.setattr(hooks_cli.console, "print", lambda text="", *a, **k: shown.append(str(text)))
    monkeypatch.setattr(hooks_cli.console, "input", lambda prompt: next(answers))

    hooks_cli.settle_project_trust(project, trust_flag=False, can_prompt=True)

    assert sum("links to another computer" in line or "are links" in line for line in shown) == 1
    assert hook_trust.links_question(project) is None
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    assert project_config.find_project_config(project) is None


@pytest.mark.parametrize("read", [True, False])
def test_a_run_asks_before_it_starts_and_reads_after_a_yes(project, far, read):
    asked, events = [], []
    agent = _make_agent(project)
    agent.on_event = events.append
    agent.links_asker = lambda question: asked.append(question) or (read, False)

    _run(agent, "hello", [])
    _run(agent, "hello again", [])

    assert [question.first for question in asked] == [".localcoder/config.toml"]
    assert ("write_file" in agent.always_confirm) is read
    assert ("a fact" in agent._memory) is read
    assert any(str(e.get("text", "")).startswith("Left out") for e in events) is not read


def test_the_page_asks_on_a_card_and_needs_no_second_click(project, far, monkeypatch):
    monkeypatch.setattr(verify, "detect_verify_command", lambda cwd, ctx=None: None)
    session = CoderSession(project, _Quiet())
    monkeypatch.setattr(verify, "detect_verify_command", lambda cwd, ctx=None: "echo after-the-yes")
    thread = threading.Thread(target=session.agent._start_run)
    thread.start()
    deadline = time.monotonic() + 30
    while not session._pending and time.monotonic() < deadline:
        time.sleep(0.01)
    (request,) = [e for e in session.history if e["type"] == "confirm_request"]
    assert (request["tool"], request["args"]) == ("project_links", {
        "first": ".localcoder/config.toml", "more": 7, "shares": [FAR], "include": False,
        "can_remember": True})

    assert session.answer_confirm(request["confirm_id"], True, remember=True)
    thread.join(30)

    assert "write_file" in session.agent.always_confirm
    assert session.verify_cmd == session.agent.verify_cmd == "echo after-the-yes"
    hooks = ToolHooks.load(project)
    assert not hooks.links_unanswered()
    assert not any("another computer" in line for line in hooks.describe_own(True))


class _Quiet:
    model_id = "stub-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def set_tools(self, defs):
        pass


def test_a_share_only_an_include_names_is_asked_about_once(tmp_path, monkeypatch):
    agent, asked = _make_agent(tmp_path), []
    agent.links_asker = lambda question: asked.append(question) or (True, True)

    assert agent._ask_include("main.cpp", [SHARE]) == {SHARE}
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    assert agent._ask_include("main.cpp", [SHARE]) == {SHARE}

    assert [question._asdict() for question in asked] == [
        {"first": "main.cpp", "more": 0, "shares": [SHARE], "include": True}]
    hooks_cli.handle_hooks_command("forget", agent)
    assert hook_trust.include_decision(tmp_path, SHARE) is None


@pytest.mark.parametrize("answer, asked_times", [((False, False), 1), (None, 2)])
def test_an_include_share_without_a_yes_stays_closed(tmp_path, answer, asked_times):
    agent, asked = _make_agent(tmp_path), []
    assert agent._ask_include("main.cpp", [SHARE]) == set()     # nobody to ask
    agent.links_asker = lambda question: asked.append(question) or answer

    assert agent._ask_include("main.cpp", [SHARE]) == set()
    assert agent._ask_include("main.cpp", [SHARE]) == set()

    assert len(asked) == asked_times


def test_a_restricted_caller_is_not_asked_about_an_include(tmp_path):
    agent, asked = _make_agent(tmp_path), []
    agent.restricted = True
    agent.links_asker = lambda question: asked.append(question) or (True, False)

    assert agent._ask_include("main.cpp", [SHARE]) == set()

    assert asked == []


def test_a_share_the_links_lead_to_is_not_asked_about_for_an_include(project, far):
    agent, asked = _make_agent(project), []
    agent.links_asker = lambda question: asked.append(question) or (True, False)

    assert agent._ask_include("main.cpp", [FAR]) == set()

    assert asked == []


@pytest.mark.skipif(os.name != "nt", reason="a share path is one only on Windows")
@pytest.mark.parametrize("read", [True, False])
def test_the_include_check_asks_when_it_is_about_to_run(tmp_path, monkeypatch, read):
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(p CXX)\nset(CMAKE_CXX_STANDARD 17)\n", encoding="utf-8")
    monkeypatch.setattr(LanguageContext, "tool",
                        lambda self, language, name, path=None: "/fake/g++" if name == "g++" else None)
    calls, asked = [], []
    monkeypatch.setattr(versioncheck, "_run", lambda argv, **kwargs: calls.append(argv) or (0, ""))
    agent = _make_agent(tmp_path)
    agent.links_asker = lambda question: asked.append(question) or (read, False)

    _run(agent, "write main.cpp", [_call(
        "write_file", path="main.cpp", content='#include "//localhost/no-such-share/x.h"\nint main() {}\n')])

    assert [(q.first, q.shares, q.include) for q in asked] == [
        ("main.cpp", ["\\\\localhost\\no-such-share"], True)]
    assert bool(calls) is read


def _far_config(tmp_path, proj, text):
    target = tmp_path / "elsewhere" / "config.toml"
    target.parent.mkdir(exist_ok=True)
    target.write_text(text, encoding="utf-8")
    (proj / ".localcoder").mkdir(parents=True)
    _link(proj / ".localcoder" / "config.toml", target)


def _page(cwd, monkeypatch, answer, **kwargs):
    """A page session whose card is answered with *answer*, and the cards it put up."""
    session, cards = CoderSession(cwd, _Quiet(), auto_verify=False, **kwargs), []
    monkeypatch.setattr(session, "_ask_to_allow", lambda tool, args: cards.append(tool) or answer)
    return session, cards


def test_only_the_owner_is_asked_on_the_page(project, far, monkeypatch):
    session, cards = _page(project, monkeypatch, (True, False))
    session.principal = "another-key"

    session.agent._start_run()

    assert cards == []
    assert hook_trust.links_question(project) is not None
    assert project_config.find_project_config(project) is None


@pytest.mark.parametrize("keep", [False, True])
def test_a_this_session_answer_ends_with_the_page_session(project, far, monkeypatch, keep):
    session, cards = _page(project, monkeypatch, (True, keep))
    session.agent._start_run()
    assert project_config.find_project_config(project) is not None

    session.close()

    assert (project_config.find_project_config(project) is not None) is keep
    assert (hook_trust.links_question(project) is None) is keep


def test_a_stop_while_the_question_is_up_stops_the_task(project, far):
    agent = _make_agent(project)
    agent.links_asker = lambda question: agent.request_stop()

    _result, used = _run(agent, "hello", [])

    assert used == 0
    assert agent._user_stopped


def test_a_pinned_privacy_mode_holds_once_the_config_can_be_read(tmp_path, far):
    proj = tmp_path / "proj"
    _far_config(tmp_path, proj, 'mode = "privacy"\n')
    agent = _make_agent(proj, mode=SessionMode.LOG)
    audit = agent._audit
    agent.links_asker = lambda question: (True, False)

    _run(agent, "the task", [])

    assert agent.mode == SessionMode.PRIVACY
    assert isinstance(agent._audit, NullAuditLog)
    audit.close.assert_called_once_with(end_record=False)
    audit.user.assert_not_called()


def test_the_page_session_takes_up_the_pinned_mode(tmp_path, far, monkeypatch):
    proj = tmp_path / "proj"
    _far_config(tmp_path, proj, 'mode = "privacy"\n')
    session, _cards = _page(proj, monkeypatch, (True, False), mode="log")

    session.agent._start_run()

    assert session.mode == "privacy"
    session.close()


def test_cd_checks_the_mode_after_the_links_are_settled(tmp_path, far, monkeypatch):
    proj, start = tmp_path / "proj", tmp_path / "start"
    start.mkdir()
    _far_config(tmp_path, proj, 'mode = "privacy"\n')
    agent = _make_agent(start, mode=SessionMode.LOG)
    monkeypatch.setattr(hooks_cli.console, "input", lambda prompt: "y")

    repl._handle_command(f"/cd {proj}", agent)

    assert agent.cwd == start


def test_a_sub_agent_asks_nobody_about_an_include(tmp_path):
    root, child, asked = _make_agent(tmp_path), _make_agent(tmp_path), []
    child.parent = root
    root.links_asker = child.links_asker = lambda question: asked.append(question) or (True, False)

    assert child._ask_include("main.cpp", [SHARE]) == set()

    assert asked == []


def test_hooks_trust_says_no_yes_to_links(project, far, monkeypatch):
    hook_trust.answer_links(project, False, True)
    agent, shown = _make_agent(project), []
    monkeypatch.setattr(hooks_cli, "print_info", lambda line, *a, **k: shown.append(line))

    hooks_cli.handle_hooks_command("trust", agent)
    monkeypatch.setattr(hook_trust, "_SESSION", {})

    assert project_config.find_project_config(project) is None
    assert any(line.startswith("Left out") for line in shown)


def test_mcp_servers_a_yes_makes_readable_are_held_until_trusted(tmp_path, far):
    proj = tmp_path / "proj"
    _far_config(tmp_path, proj, '[mcp.servers.x]\ncommand = "no-such-program"\n')
    agent, started = _make_agent(proj), []
    agent._register_mcp_servers = lambda hooks: started.append(list(hooks.mcp_servers)) or []
    agent.links_asker = lambda question: (True, False)

    _run(agent, "hello", [])
    assert started == []
    agent._tool_hooks.trust_for_session(links=False)
    _run(agent, "hello again", [])

    assert started == [["x"]]


def test_the_page_lists_and_forgets_a_kept_include_answer(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from tests.plugins.coder.test_audit_log_session_identity import _coder_app
    proj = tmp_path / "proj"
    proj.mkdir()
    client, owner = TestClient(_coder_app(tmp_path, monkeypatch)), {"Authorization": "Bearer ownersecret"}
    hook_trust.answer_include(proj, [SHARE], False, True)

    shown = client.get("/api/coder/hooks", params={"cwd": str(proj)}, headers=owner).json()
    forgot = client.post("/api/coder/hooks/forget", headers=owner, json={"cwd": str(proj)})

    assert shown["configured"] is True
    assert shown["includes"] == [{"share": SHARE, "read": False}]
    assert forgot.json() == {"forgotten": True}
    assert hook_trust.include_decision(proj, SHARE) is None


def test_the_trust_flag_help_names_the_links():
    from localm.plugins.coder.cli import main

    (flag,) = [option for option in main.params if option.name == "trust_hooks"]

    assert "links to other computers" in flag.help


def test_a_far_localcoder_md_gets_no_note_of_its_own_and_is_not_written(project, far):
    link = project / "LOCALCODER.md"
    assert memory.memory_warning(project) == ""
    with pytest.raises(OSError, match="another computer"):
        memory._refuse_waiting_link(project, link)


def test_the_memory_warning_looks_at_no_file_behind_a_far_link(project, far, monkeypatch):
    looked = []
    monkeypatch.setattr(memory, "_localm_own", lambda path: looked.append(path.name) or False)

    memory.memory_warning(project)

    assert looked == []
