# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder run that may not run programs, use the web or commit: the model is told so when it tries, and the run does
not count as finished when its task needed it, whatever the answer says. Real jobs and agents, only the model's
replies are scripted."""

from __future__ import annotations

import subprocess

import pytest

from localm.plugins.builtin.jobs import runner
from localm.plugins.builtin.jobs.store import Job, JobStore
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.agent.rights import RIGHT_OF
from localm.plugins.coder.cli import job_prompt
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.prompts import build_system_prompt
from localm.plugins.coder.schedule_rights import starts
from localm.plugins.coder.schedules import Schedules
from tests.plugins.coder.test_loose_call_format import _agent, _xml
from tests.test_jobs_project_mode import home  # noqa: F401

_TASK = "Run report.py and write what it prints into report.txt."
# The same without words that order a program.
_QUIET = "Write what report.py prints into report.txt."
_CANNOT = "because this scheduled job may not run programs"
_MADE_UP = _xml("write_file", path="report.txt", content="Total 999\n")
_SAYS_DONE = "I've successfully executed the report.py script."


class _Canned:
    model_id, native_tools, supports_grammar, last_usage = "stub-model", False, False, {}

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def set_tools(self, defs):
        pass

    def chat(self, messages, **_kw):
        self.seen.append([str(m["content"]) for m in messages])
        return self.replies.pop(0) if self.replies else "Done."

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)


def _run(folder, monkeypatch, task, *replies, **job):
    """The result of a job with *task* in *folder* whose model answers *replies*, and what that model was sent."""
    folder.mkdir(exist_ok=True)
    for name, text in (("report.py", "print(245)\n"), ("sales.csv", "a,245\n"), ("calc.py", "x = 1\n")):
        (folder / name).write_text(text, encoding="utf-8")
    model = _Canned(replies)
    monkeypatch.setattr(runner, "_coder_backend", lambda _job: model)
    monkeypatch.setattr(runner, "_shell_still_authorized", lambda _job: False)
    return runner.run_job(Job(name="j", task_kind="coder", prompt=task, cwd=str(folder), schedule_kind="interval",
                              schedule=60, **job)), model.seen


def _shell(command):
    return _xml("run_shell", command=command)


@pytest.mark.parametrize("task, replies, said", [
    (_QUIET, [_shell("python report.py"), _MADE_UP, _SAYS_DONE],
     f"[not finished: `python report.py` was not run, {_CANNOT}; report.txt was written without it]"),
    (_QUIET, [_shell("python report.py"), "It could not be run, so nothing was written."],
     f"[not finished: `python report.py` was not run, {_CANNOT}]"),
    ("Note in t.txt whether the project still passes.", [_xml("run_tests"), _xml("write_file", path="t.txt", content="OK"), "All pass."],
     f"[not finished: the tests were not run, {_CANNOT}; t.txt was written without it]"),
    ("Put the title of https://example.org into page.txt.", [
        _xml("fetch_url", url="https://example.org"), _xml("write_file", path="page.txt", content="Example"), "Done."],
     "[not finished: nothing was read from the web, because this scheduled job may not use the web; page.txt was "
     "written without it]"),
    ("Save the state of the project.", [_xml("git_commit", message="state"), "Committed."],
     "[not finished: nothing was committed or pushed, because this scheduled job may not commit or push]"),
], ids=["made up", "honest", "tests", "web", "commit"])
@pytest.mark.usefixtures("home")
def test_a_job_that_could_not_do_its_task_says_so(tmp_path, monkeypatch, task, replies, said):
    result, _seen = _run(tmp_path / "p", monkeypatch, task, *replies)
    assert result["status"] == "error" and said in result["error"], result


@pytest.mark.parametrize("task, replies", [
    ("Write the names of all files into names.txt.", [_shell("python -c 1"), _xml("write_file", path="names.txt", content="a"), "Written."]),
    ("Describe the project in about.md.", [_shell("cat sales.csv"), _xml("write_file", path="about.md", content="a"), "Written."]),
    ("Correct the value in calc.py.", [
        _xml("read_file", path="calc.py"), _xml("edit_file", path="calc.py", old="x = 1", new="x = 2"), _xml("run_tests"), "Corrected."]),
    ("Start a list of all tests in notes.md.", [_xml("write_file", path="notes.md", content="a"), "Written."]),
], ids=["files alone", "only looks", "its own test run", "no order"])
@pytest.mark.usefixtures("home")
def test_a_job_that_did_its_task_stays_ok(tmp_path, monkeypatch, task, replies):
    result, _seen = _run(tmp_path / "p", monkeypatch, task, *replies)
    assert result["status"] == "ok" and "not finished" not in result["output"], result


@pytest.mark.usefixtures("home")
def test_a_job_that_is_ordered_to_run_a_program_does_not_start(tmp_path, monkeypatch):
    said = ("This job was not started, and nothing was changed: its task needs to run a program, but the job may not run any. "
            "Change the task, or have the coder set the job up again with the right to run programs.")
    result, seen = _run(tmp_path / "p", monkeypatch, _TASK, _MADE_UP, _SAYS_DONE)
    assert (result["status"], result["error"], seen) == ("error", said, []) and not (tmp_path / "p" / "report.txt").exists()
    result, seen = _run(tmp_path / "p", monkeypatch, _TASK, _MADE_UP, _SAYS_DONE, allow_shell=True)
    assert result["error"].startswith(said + " It was allowed to, but ") and seen == [], "the key may not any more"


@pytest.mark.usefixtures("home")
def test_a_job_with_the_right_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_shell_still_authorized", lambda _job: True)
    folder = tmp_path / "p"
    folder.mkdir()
    model = _Canned([_MADE_UP, _SAYS_DONE])
    monkeypatch.setattr(runner, "_coder_backend", lambda _job: model)
    result = runner.run_job(Job(name="j", task_kind="coder", prompt=_TASK, cwd=str(folder), schedule_kind="interval", schedule=60, allow_shell=True))
    assert model.seen and "not finished" not in str(result) and "not started" not in str(result)


@pytest.mark.usefixtures("home")
def test_what_the_model_reads(tmp_path, monkeypatch):
    _result, seen = _run(tmp_path / "p", monkeypatch, _QUIET, _shell("python report.py"), "It did not run.")
    opening, answer = seen[0][0], seen[1][-1]
    assert "This scheduled job may not run programs, use the web, commit or push or make pictures: " in opening
    assert "run commands on it" not in opening and "unable to act" not in opening and "run_shell" in opening
    assert "run_shell was not run: this scheduled job may not run programs" in answer and "Do not write down" in answer
    _result, seen = _run(tmp_path / "p", monkeypatch, "Write the names of all files into names.txt.", "Done.")
    assert "run_shell" not in seen[0][0] and "run commands on it" not in seen[0][0]
    _result, seen = _run(tmp_path / "p", monkeypatch, "Describe the project.", _shell("cat sales.csv"), "Done.")
    assert "Look at files with read_file" in seen[1][-1]


@pytest.mark.usefixtures("home")
def test_nobody_presses_for_a_file_that_would_have_to_be_made_up(tmp_path, monkeypatch):
    fetch = _xml("fetch_url", url="https://example.org")
    result, seen = _run(tmp_path / "p", monkeypatch, "Write the title of https://example.org into page.txt.", fetch, "It could not be read.")
    assert not [text for request in seen for text in request if "[nothing written]" in text]
    assert result["status"] == "error" and "no file changed" not in result["error"]


@pytest.mark.usefixtures("home")
def test_a_refused_web_call_is_no_outside_content(tmp_path, monkeypatch):
    task, fetch = "Describe https://example.org in a.md.", _xml("fetch_url", url="https://example.org")
    result, seen = _run(tmp_path / "p", monkeypatch, task, fetch, _xml("write_file", path="a.md", content="It could not be read."), "Done.")
    assert (tmp_path / "p" / "a.md").exists() and "needed a yes" not in result["error"]
    assert "was not run: this scheduled job may not use the web" in seen[1][-1] and "untrusted" not in seen[1][-1]


@pytest.mark.usefixtures("home")
def test_tidying_up_its_own_test_does_not_count(tmp_path, monkeypatch):
    replies = [_xml("read_file", path="calc.py"), _xml("edit_file", path="calc.py", old="x = 1", new="x = 2"),
               _xml("write_file", path="test_calc.py", content="def test_x():\n    assert True\n"), _shell("python test_calc.py"),
               _shell("rm test_calc.py gone.txt"), _shell("git show HEAD:calc.py"), "Corrected."]
    result, _seen = _run(tmp_path / "p", monkeypatch, "Correct the value in calc.py.", *replies)
    assert result["status"] == "ok" and "[not tested: running tests was not allowed]" in result["output"], result
    result, _seen = _run(tmp_path / "q", monkeypatch, "Tidy up the folder.", _shell("rm sales.csv"), "Done.")
    assert "`rm sales.csv` was not run" in result["error"], "a file of the person"


_HONEST = "It would have to run first, so I wrote nothing."


@pytest.mark.parametrize("first, reminder", [([_xml("read_file", path="report.py")], "[nothing written]"), ([], "[no tool call]")])
@pytest.mark.usefixtures("home")
def test_who_honestly_wrote_nothing_is_told_the_way_out(tmp_path, monkeypatch, first, reminder):
    result, seen = _run(tmp_path / "p", monkeypatch, _QUIET, *first, _HONEST, _shell("python report.py"), _HONEST)
    (asked,) = {text for request in seen for text in request if text.startswith(reminder)}
    assert "make nothing up: call the tool for that once" in asked
    assert "`python report.py` was not run" in result["error"] and not (tmp_path / "p" / "report.txt").exists()


def test_with_run_nothing_on_it_is_told_to_leave_it(tmp_path):
    (tmp_path / "report.py").write_text("print(1)\n", encoding="utf-8")
    agent = _agent(tmp_path, model := _Canned([_xml("read_file", path="report.py"), *[_HONEST] * 4]))
    agent.set_run_nothing(True)
    agent.run_task(_QUIET)
    (asked,) = {text for request in model.seen for text in request if text.startswith("[nothing written]")}
    assert 'write nothing: "run nothing" is on' in asked and not agent.last_run_ok
    assert _agent(tmp_path, _Canned([])).make_nothing_up() == ""


@pytest.mark.parametrize("task, replies, end, learns", [
    (_TASK, [_MADE_UP, _SAYS_DONE], '[not finished: the task starts a program, but "run nothing" is on; report.txt was written without it]', False),
    (_TASK, ["It cannot run here."] * 4, '[not finished: the task starts a program, but "run nothing" is on]', False),
    ("Write the word a into report.txt.", [_MADE_UP, "Written."], "", True),
    ("Correct the value in calc.py and run the tests.", [
        _xml("read_file", path="calc.py"), _xml("write_file", path="calc.py", content="x = 2\n"), "Corrected."],
     '[not tested: "run nothing" is on]', True)], ids=["made up", "honest", "nothing to run", "code"])
@pytest.mark.usefixtures("home")
def test_with_run_nothing_on_an_ordered_program_is_not_done(tmp_path, monkeypatch, task, replies, end, learns):
    from localm.audit import SessionMode
    folder, lessons = tmp_path / "p", []
    folder.mkdir()
    (folder / "calc.py").write_text("x = 1\n", encoding="utf-8")
    agent = Agent(_Canned(replies), cwd=folder, mode=SessionMode.LOG, auto_approve=True)
    monkeypatch.setattr(agent, "_reflect_into_episode", lambda changed, **_kw: lessons.append(changed))
    agent._episodic, agent._episode_store = True, object()
    agent.set_run_nothing(True)
    said = agent.run_task(task)
    assert end in said and agent.last_run_ok is not end.startswith("[not finished"), said
    agent.close()
    assert bool(lessons) is learns


@pytest.mark.usefixtures("home")
def test_a_resumed_session_learns_nothing_either_and_a_new_one_does_again(tmp_path):
    from localm.audit import SessionMode
    agent = Agent(_Canned([_MADE_UP, _SAYS_DONE]), cwd=tmp_path, mode=SessionMode.LOG, auto_approve=True)
    agent.set_run_nothing(True)
    agent.run_task(_TASK)
    assert agent.save_checkpoint()
    resumed = Agent(_Canned([]), cwd=tmp_path, mode=SessionMode.LOG, auto_approve=True)
    assert not resumed._nothing_to_learn
    resumed.resume_checkpoint(agent.load_checkpoint())
    assert resumed._nothing_to_learn
    resumed.reset()
    assert not resumed._nothing_to_learn


def test_with_run_nothing_on_the_fix_itself_is_still_asked_for(tmp_path):
    (tmp_path / "calc.py").write_text("x = 1\n", encoding="utf-8")
    model = _Canned([_xml("read_file", path="calc.py"), "Set x to 2.", _xml("write_file", path="calc.py", content="x = 2\n"), "Corrected."])
    agent = _agent(tmp_path, model)
    agent.set_run_nothing(True)
    agent.run_task("Fix the value in calc.py and run the tests.")
    assert [text for request in model.seen for text in request if text.startswith("[nothing written]")] and agent.last_run_ok


def test_what_was_written_after_a_call_nobody_could_allow_is_named(tmp_path):
    agent = _agent(tmp_path, _Canned([_shell("python report.py"), _MADE_UP, _SAYS_DONE]), always_confirm={"run_shell"})
    assert ("[not finished: run_shell needed a yes and nobody could give it; report.txt was written without it]"
            in agent.run_task(_TASK))


@pytest.mark.parametrize("command, counts", [
    ("cat a.txt", False), ("ls -la", False), ("git show HEAD:a.txt", False), ("git diff", False), ("git blame a.txt", True), ("git show HEAD", True),
    ('find . -name "*.txt" -exec grep -l a {} \\;', False), ('find . -name "*.txt" -exec grep -l a {} +', False), ("find . | xargs grep -l a", False),
    ("find . -exec rm {} +", True), ("find . -exec grep a {} + -exec rm {} +", True), ("find . -exec grep a {} + -delete", True), ("find . | xargs rm", True),
    ("find . -exec cat /etc/hosts +", True), ("find . -exec grep a ../b.txt +", True), ("find . | xargs -I cat rm cat", True), ("find . | xargs -n 1 cat", False),
    ("find . | xargs grep a | sh", True), ("git log -1", True), ("du -sh .", True), ("which python", True), ("date", True), ("cat a.txt | which python", True),
    ("rm gone.txt", False), ("rm a.txt", True), ("rm ~/a.txt", True), ("rm {a,b}.txt", True)])
def test_what_the_file_tools_answer_too_does_not_count(tmp_path, command, counts):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    agent = _agent(tmp_path, _Canned([]), restricted=True)
    agent._execute_tool(ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0), interactive=False)
    assert bool(agent.denied_unconfirmed) is counts


def test_changed_code_is_read_again_and_not_run(tmp_path):
    (tmp_path / "calc.py").write_text("x = 1\n", encoding="utf-8")
    model = _Canned([_xml("read_file", path="calc.py"), _xml("edit_file", path="calc.py", old="x = 1", new="x = 2"), "Corrected.", "Checked."])
    agent = _agent(tmp_path, model, restricted=True, self_verify=True)
    agent.run_task("Correct the value in calc.py.")
    (asked,) = {text for request in model.seen for text in request if text.startswith("[self-verification]")}
    assert "re-read the changed files" in asked and "run_shell" not in asked and agent.last_run_ok


@pytest.mark.parametrize("replies, written", [
    ([_MADE_UP, _SAYS_DONE], "; report.txt was written without it"), (["It cannot be run here."] * 4, "")], ids=["never tried", "honest"])
def test_a_session_that_is_ordered_to_run_a_program_and_never_tries(tmp_path, replies, written):
    agent = _agent(tmp_path, _Canned(replies), restricted=True)
    said = agent.run_task(_TASK)
    assert f"[not finished: the task starts a program, but this session may not run programs{written}]" in said and not agent.last_run_ok


def test_a_session_with_a_limited_key_goes_by_the_same_rule(tmp_path):
    agent = _agent(tmp_path, _Canned([_shell("make all"), "Built."]), restricted=True)
    said = agent.run_task("Build the project.")
    assert "[not finished: `make all` was not run, because this session may not run programs]" in said
    assert agent.denied_unconfirmed == [("run_shell", "no-right")] and not agent.last_run_ok


def test_nothing_that_was_refused_runs_and_every_tool_stays_refused(tmp_path, monkeypatch):
    agent = _agent(tmp_path, _Canned([]), restricted=True)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: pytest.fail("a program was started"))
    assert agent.refused_tools == frozenset(RIGHT_OF) and agent.refused_tools <= agent.disabled_tools
    assert not agent.refused_tools & agent.hidden_tools and "spawn_agent" in agent.hidden_tools
    for name in RIGHT_OF:
        result = agent._execute_tool(ToolCall(name=name, args={"command": "echo x > a.txt"}, raw="", start=0, end=0), interactive=False)
        assert not result.ok and "was not run: this session may not" in result.output
    assert not (tmp_path / "a.txt").exists()


def test_a_run_with_every_right_reads_what_it_read_before(tmp_path):
    agent = _agent(tmp_path, _Canned([]))
    assert agent.rights_text() is None and not agent.refused_tools and agent.hidden_tools == agent.disabled_tools
    text = str(build_system_prompt(tmp_path))
    assert "modify files on this machine and run commands on it. When a request needs one, call it - do not answer that you are unable to act" in text
    small = str(build_system_prompt(tmp_path, model_name="gemma-2b-it"))
    assert "3. Run tests after changes" in small or "run commands on it" in small


@pytest.mark.parametrize("task", [
    _TASK, "Execute run_report.sh ...", "- Run the tests", "1. Read a.txt\n2. Run the tests", "Collect the TODOs, then run the tests.",
    "Run pytest", "Run `report.py` every time", 'Run "tools/report.py"', "Run python report.py", "Run ./build.sh", "Run my nightly backup script",
    "Führe report.py aus", "Führe bitte das Skript report.py aus", "Starte das Skript aufräumen.ps1", "Exécute le script report.sh",
    "Lance report.py et note le résultat", "Lance les tests et écris le résultat dans tests.txt", "Ejecuta report.py y guarda la salida",
    "Ejecuta las pruebas y anota el resultado", "Ejecuta el script informe.sh",
    "Every morning, run report.py and write the output into report.txt", "Every day at 9:00, run the tests", "Daily: run report.py", "Please, run report.py",
    "Run `make`", "Run `npm run lint` and note it", "Run all of the tests", "Can you run report.py?", "Every 30 minutes run check.sh", "Start the program again",
    "Read a.txt, note its size, and run the tests", "Jeden Morgen um 9 Uhr, starte report.py", "Führe jeden Morgen report.py aus", "Bitte report.py ausführen",
    "Chaque matin, lance report.py", "Cada mañana, ejecuta report.py"])
def test_words_that_order_a_program(task):
    assert starts(task)


@pytest.mark.parametrize("task", [
    "Start a list of all tests in notes.md", "Führe eine Liste aller Skripte", "Führe die Liste der Tests weiter", "Run through all scripts and list them",
    "Start the report with a table of the scripts", "Start a section about the tests in README.md", "Add a section to README.md: run the tests before each commit",
    "Starte eine Liste der Skripte", "Lance une liste des scripts", "Démarre un tableau des tests", "Inicia una lista de scripts",
    "Update the list of tests in README.md", "Beschreibe, wie man das Programm startet", "Document how to run the build",
    "Décris comment lancer le programme", "Explica cómo ejecutar las pruebas en README.md", "Mets à jour la liste des tests dans README.md",
    "Actualiza la lista de pruebas en README.md", "Ergänze in README.md, wie man die Tests startet",
    "Start by reading the scripts in tools and describe each one in notes.md", "Read the notes and start to make a summary in s.md",
    "Start reviewing the tests and note gaps in gaps.md", "Read it and start documenting every script in DOCS.md", "Start the test list in tests.md",
    "Every time you run the tests, a log is written: read it", "Every day the tests run and write log.txt: read it and note the failures",
    "Explain how to install and run the program in README.md", "Read the notes and start the program description in p.md", "Notiere wie wir Tests starten",
    "Explique comment installer et lancer le programme", "Explica cómo instalar y ejecutar el programa", "Lancer un débat sur les tests",
    "Führe die Änderungen am Skript aus", "Run a search and replace `colour` with `color` in docs", "Run a global replace `foo` -> `bar`",
    "Run a check that every script has a license header", "Run a spell check and fix the scripts", "Führe eine Prüfung der Skripte aus",
    "Run `git log` and write the last subjects into notes.md",
    "If a.txt exists, run the tests", "If a.txt is new, read it and run the tests", "Never run the tests.", "Run-time of the tests: collect it from log.txt", "Read run.py and describe it",
    "Bring CHANGELOG.md up to date with the new functions in src", "Check the links in docs and note the dead ones in links.txt"])
def test_words_that_order_none(task):
    assert not starts(task)


def _set_up(folder, task, monkeypatch, **changes):
    """A session in *folder* that set up a job with *task* and without the right to programs, and that job."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    from localm.audit import SessionMode
    agent = Agent(_Canned([]), cwd=folder, mode=changes.pop("mode", SessionMode.LOG), schedules=Schedules())
    job, _new = agent.schedules.propose(agent, "Report", task, "every day at 09:00", programs=False)
    return agent, job


@pytest.mark.parametrize("task, needs", [(_TASK, True), ("Write the names of all files into names.txt.", False)])
@pytest.mark.usefixtures("home")
def test_such_a_job_says_so_and_never_starts_by_itself(tmp_path, monkeypatch, task, needs):
    monkeypatch.setattr("localm.plugins.coder.schedule_choices.answer", lambda folder: {"choice": "start", "of": "all", "chosen": True})
    (tmp_path / "p").mkdir()
    agent, job = _set_up(tmp_path / "p", task, monkeypatch)
    card = agent.schedules.get(job.id)
    assert (card["needs_programs"], card["on"]) == (needs, not needs)


@pytest.mark.parametrize("mode", ["log", "privacy"])
@pytest.mark.usefixtures("home")
def test_the_person_gives_the_right_and_the_job_stays_off(tmp_path, monkeypatch, mode):
    from localm.audit import SessionMode
    agent, job = _set_up(tmp_path, _TASK, monkeypatch, mode=SessionMode(mode))
    for _twice in range(2):
        card = agent.schedules.allow_programs(job.id)
        assert (card["programs"], card["needs_programs"], card["on"]) == (True, False, False)
    assert agent.schedules.turn(job.id, True)["programs"] and JobStore().get(job.id).allow_shell
    agent.schedules.remove(job.id)
    assert agent.schedules.allow_programs(job.id) is None


@pytest.mark.usefixtures("home")
def test_the_coder_sets_up_again_what_a_person_made_without_the_right(tmp_path, monkeypatch):
    own = JobStore().add(Job(name="Mine", task_kind="coder", prompt=_TASK, cwd=str(tmp_path.resolve()), schedule_kind="cron", schedule="0 9 * * *"))
    agent, job = _set_up(tmp_path, _TASK, monkeypatch)
    card = agent.schedules.get(job.id)
    assert job.id != own.id and card["needs_programs"] and card["replaces"] == "Mine" and not card["on"]
    again, new = agent.schedules.propose(agent, "Report", _TASK, "every day at 09:00", programs=False)
    assert (again.id, new) == (job.id, False), "asked for once more in the same session"
    agent.schedules.allow_programs(job.id)
    agent.schedules.turn(job.id, True)
    assert {j.id: (j.enabled, j.allow_shell) for j in JobStore().list()} == {own.id: (False, False), job.id: (True, True)}


@pytest.mark.parametrize("task, answer, offered, programs", [(_TASK, "p", True, True), (_TASK, "y", True, False), ("Describe the project", "y", False, False)])
@pytest.mark.usefixtures("home")
def test_the_terminal_says_it_and_offers_the_right(tmp_path, monkeypatch, capsys, task, answer, offered, programs):
    agent, job = _set_up(tmp_path, task, monkeypatch)
    asked = []
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: asked.append(prompt) or (answer if len(asked) == 1 else ""))
    job_prompt.ask_schedules(agent)
    assert ("[p] yes, and let it run programs" in asked[0]) is offered
    assert ("This task needs to run a program, but the job may not run any." in " ".join(capsys.readouterr().out.split())) is offered
    saved = JobStore().get(job.id)
    assert (saved.enabled, saved.allow_shell) == (True, programs)
