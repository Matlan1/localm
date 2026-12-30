# SPDX-License-Identifier: AGPL-3.0-or-later
"""schedule_job: what the model may ask for, and that the job it sets up is off until
the user turns it on, on the page or in the terminal."""

from __future__ import annotations

import json
import time
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

import localm.config
from localm.audit import SessionMode
from localm.plugins.builtin.jobs.store import Job, JobStore
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.cli import job_prompt
from localm.plugins.coder.schedules import (
    IN_ALL, PER_SESSION, Refused, Schedules, _asks_again, time_line, when)
from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_data_guard import _StubBackend


@pytest.fixture(autouse=True)
def jobs_plugin(monkeypatch):
    """The Jobs plugin counts as installed; ``jobs_plugin["on"] = False`` switches it off."""
    state = {"on": True}
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: state["on"])
    return state


@pytest.fixture
def proj(tmp_path):
    folder = tmp_path / "proj"
    folder.mkdir()
    return folder


def _agent(proj, schedules=None, mode=SessionMode.LOG, **kwargs):
    return Agent(_StubBackend(), cwd=proj, mode=mode, schedules=schedules, **kwargs)


def _ask(agent, **args):
    wish = {"name": "Morning tests", "task": "Look after the tests", "when": "every day at 09:00", "programs": False, **args}
    return agent._execute_tool(
        ToolCall(name="schedule_job", args=wish, raw="", start=0, end=0), interactive=False)


@pytest.mark.parametrize("words, line", [
    ("every day at 09:00", ("cron", "0 9 * * *")), ("daily at 9am", ("cron", "0 9 * * *")),
    ("Every morning at 9.", ("cron", "0 9 * * *")), ("at 23", ("cron", "0 23 * * *")),
    ("12 am", ("cron", "0 0 * * *")), ("12:30 pm", ("cron", "30 12 * * *")),
    ("in the evening at 6", ("cron", "0 18 * * *")), ("every afternoon at 15:10", ("cron", "10 15 * * *")),
    ("monday, friday at 18:30", ("cron", "30 18 * * 1,5")), ("Mondays and sun at 7:05", ("cron", "5 7 * * 1,0")),
    ("weekdays at 08:00", ("cron", "0 8 * * 1,2,3,4,5")),
    ("mon tue wed thu fri sat sun 09:00", ("cron", "0 9 * * *")),
    ("day 1 of every month at 07:00", ("cron", "0 7 1 * *")), ("31st of each month at 0:00", ("cron", "0 0 31 * *")),
    ("every 15 minutes", ("interval", 900)), ("every 90 min", ("interval", 5400)),
    ("hourly", ("interval", 3600)), ("Every hour", ("interval", 3600)), ("every 24 hours", ("interval", 86400)),
    ("*/30 * * * *", ("cron", "*/30 * * * *")), ("0 */2 * * *", ("cron", "0 */2 * * *")),
    ("0 * * * *", ("cron", "0 * * * *")), ("0 */24 * * *", ("cron", "0 0 * * *")),
    ("15th day of the month at 9 am", ("cron", "0 9 15 * *")), ("monthly on the 3rd at 9:00", ("cron", "0 9 3 * *")),
    ("0 9 * * *", ("cron", "0 9 * * *")), ("0 9 * * 1-5", ("cron", "0 9 * * 1,2,3,4,5")),
    ("30 18 * * MON,fri", ("cron", "30 18 * * 1,5")), ("0 9 * * 7", ("cron", "0 9 * * 0")),
    ("0 9 1 * *", ("cron", "0 9 1 * *")),
])
def test_words_and_cron_lines_become_a_time_line(words, line):
    assert time_line(words) == line


@pytest.mark.parametrize("words", [
    None, "", 9, ["monday"], "soon", "tomorrow at 9:00", "24:00", "9:60", "13 pm", "0 am", "every day",
    "every morning at 13:00", "every night at 2", "every second friday at 9:00", "every month at 9:00",
    "friday 13 at 9:00", "day 32 of every month at 9:00", "day 1 and 15 of the month at 9:00",
    "every day at 9:00 and 18:00", "not on monday at 9:00",
    "every 14 minutes", "every 0 minutes", "*/5 * * * *", "every 999999 hours",
    "every 3 day at 9:00", "every 2nd day at 9:00", "every 1 day at 9:00", "every 3rd month at 9:00",
    "every 3rd day of the month at 9:00", "every day at 9 am and 5", "every day at 9, at 17:00",
    "every evening at 12:00", "in the evening at 0:30", "every evening at 6 am", "every day on monday at 9:00",
    "day 1 at 9:00", "*/45 * * * *", "0 */5 * * *", "0 */0 * * *",
    "0 9-17 * * *", "0 9 1 * 1", "0 9 * 6 *", "0 9 1,15 * *", "0 25 * * *", "0 9 * * xyz", "* * * * *",
    "9" * 5000,
])
def test_a_time_it_cannot_keep_is_refused_in_words(words):
    with pytest.raises(Refused, match="Give 'when' like|most often|once a year"):
        time_line(words)


@pytest.mark.parametrize("kind, schedule, said", [
    ("cron", "5 7 * * *", {"kind": "daily", "time": "07:05"}),
    ("cron", "0 9 * * 1,0", {"kind": "weekly", "time": "09:00", "days": [0, 6]}),
    ("cron", "0 9 31 * *", {"kind": "monthly", "time": "09:00", "day": 31}),
    ("interval", 5400, {"kind": "minutes", "minutes": 90}),
    ("interval", 90, {"kind": "seconds", "seconds": 90}),
    ("cron", "45 7 * * 1-5", {"kind": "weekly", "time": "07:45", "days": [0, 1, 2, 3, 4]}),
    ("cron", "0 9 * * 7", {"kind": "weekly", "time": "09:00", "days": [6]}),
    ("cron", "0 9 * * 0-6", {"kind": "daily", "time": "09:00"}),
    ("cron", "* * * * *", {"kind": "minutes", "minutes": 1}), ("cron", "*/1 * * * *", {"kind": "minutes", "minutes": 1}),
    ("cron", "*/5 9-17 * * 1-5", {"kind": "other", "schedule": "*/5 9-17 * * 1-5"}),
    ("cron", "0 9 1 * 1", {"kind": "other", "schedule": "0 9 1 * 1"}),
])
def test_the_card_reads_any_time_line(kind, schedule, said):
    assert when(Job(name="n", prompt="p", schedule_kind=kind, schedule=schedule)) == said


def test_a_time_line_nobody_can_read_is_shown_as_it_is():
    job = Job(name="n", prompt="p", schedule_kind="cron", schedule="0 9 * * *")
    job.schedule = "0 9 * * xyz"
    assert when(job) == {"kind": "other", "schedule": "0 9 * * xyz"}


@pytest.mark.parametrize("sentence", [
    "Why does cron run this every day?", "Do the tests run every night?", "How do I run this every night, please?",
    "Can you explain what runs every night?", "Could you tell me how often the backup runs every week?",
    "What does twice a day mean", "Every morning the build fails, why?", "Translate los lunes to English.",
    "Warum läuft das jeden Tag?", "Wie oft läuft das jeden Tag?", "Gibt es einen Job, der jede Nacht läuft?",
    "Kannst du mir erklären, was jede Nacht passiert?", "Est-ce que ça tourne chaque nuit ?",
    "Fix the label le lundi in the calendar.", "¿Por qué se ejecuta esto cada día?", "¿Hay una tarea que corre cada noche?",
    "Fix the job that runs every night.", "Write a script that runs every minute.",
    "Make the job that runs every night faster.", "Don't create a job that runs every night.",
    "The plugin can create jobs that run every night.", "Add a test for the job that runs every night.",
    "How do I create a job that runs every night?", "Did you set up a job that runs every night?",
    "Explain how to create a task that runs every day.", "Erstelle keinen Job, der jede Nacht läuft.",
    "Mach den Job, der jede Nacht läuft, schneller.", "Corrige la tâche qui tourne chaque nuit.",
])
def test_a_question_about_regular_work_is_no_wish_for_it(sentence):
    assert not _asks_again(sentence)


@pytest.mark.parametrize("sentence", [
    "Can you run the tests every morning?", "Every morning at 9, run the tests, ok?", "How about running it every night?",
    "Is it possible to run the tests every night?", "Is the build ok? Run the tests every night.",
    "I want to know what changed every morning.", "Check every day why the build fails.", "Once a day, check the links.",
    "Kannst du die Tests immer montags laufen lassen?", "Räum montags den Ordner tmp auf.",
    "Prüfe die Links einmal pro Woche.", "Gibt es eine Möglichkeit, die Tests jede Nacht laufen zu lassen?",
    "Prüf jeden Tag, warum der Build fehlschlägt.", "Vérifie les liens une fois par semaine.",
    "Lance les tests le lundi matin.", "Quand tu peux, lance les tests chaque nuit.", "Tu lances les tests chaque nuit ?",
    "¿Puedes ejecutar las pruebas los lunes?", "Quita los archivos temporales cada noche.",
    "Set up a job that runs the tests every night.", "Create a task that checks the links every Monday.",
    "I need a job that cleans the logs every day.", "Schedule something that pings the site every hour.",
    "I'd like a reminder that shows the open TODOs every morning.", "Add a check that runs every hour.",
    "Can you set something up that runs the tests every night?",
    "Richte einen Job ein, der jede Nacht die Tests startet.", "Ich will einen Job, der täglich aufräumt.",
    "Ich brauche eine Aufgabe, die jeden Montag die Links prüft.",
    "Leg bitte einen neuen Job an, der täglich um 8 die Logs prüft.",
    "Crée une tâche qui lance les tests chaque nuit.", "J'ai besoin d'une tâche qui nettoie les logs chaque jour.",
    "Crea una tarea que ejecute las pruebas cada noche.", "Necesito algo que revise los enlaces cada lunes.",
])
def test_a_wish_for_regular_work_counts_however_it_is_put(sentence):
    assert _asks_again(sentence)


@pytest.mark.parametrize("words", ["le lundi ", "the every day ", ", der jeden Tag ", "the that every day "])
def test_a_very_long_request_is_read_at_once(words):
    began = time.process_time()
    assert not _asks_again(words * 20_000)
    assert time.process_time() - began < 5


@pytest.mark.parametrize("args, said", [
    ({"name": ""}, "short name"), ({"name": None}, "short name"), ({"name": "x" * 81}, "short name"),
    ({"name": "\x1b\x07"}, "short name"), ({"task": "  "}, "each time"), ({"task": "x" * 4001}, "each time"),
    ({"programs": "maybe"}, "true or false"), ({"when": "soon"}, "like: every day at 09:00"),
    ({"task": "python run.py"}, "'programs' to true"),
    ({"task": "cd shop && pytest -v"}, "'programs' to true"), ({"task": "tree -h > sizes.txt"}, "'programs' to true"), ({"task": ".\\\\run_tests.bat"}, "'programs' to true"),
])
def test_a_wrong_wish_saves_nothing(proj, args, said):
    result = _ask(_agent(proj, Schedules()), **args)
    assert not result.ok and said in result.output
    assert JobStore().list() == []


@pytest.mark.parametrize("kwargs", [
    {"auto_approve": True}, {"auto_approve": False},
    {"auto_approve": False, "confirm_handler": lambda call, **_kw: True},
])
def test_the_job_is_off_whatever_is_approved(proj, kwargs):
    schedules = Schedules()
    result = _ask(_agent(proj, schedules, **kwargs), name="A\x1b[31m name", programs=True)
    assert result.ok and "until they turn it on, not in the system's scheduler; do not say that it is running" in result.output
    (job,) = JobStore().list()
    assert (job.enabled, job.waiting, job.by_coder, job.last_run) == (False, "new", True, None)
    assert (job.task_kind, job.allow_shell, job.cwd) == ("coder", True, str(proj.resolve()))
    assert (job.name, job.session_mode, job.owner) == ("A[31m name", "log", None)
    assert job.id not in result.output
    assert [j.id for j in schedules.to_ask] == [job.id]


def test_a_short_month_is_told(proj):
    assert "without that day" in _ask(_agent(proj, Schedules()), when="day 31 of every month at 9:00").output


def test_the_job_keeps_the_sessions_limits_and_owner(proj):
    agent = _agent(proj, Schedules(owner="k" * 64), scope="src/**")
    assert _ask(agent).ok
    (job,) = JobStore().list()
    assert (job.scope, job.owner) == ("src/**", "k" * 64)
    no_shell = _agent(proj, Schedules(), disabled_tools=frozenset({"run_shell"}))
    assert "may not run programs" in _ask(no_shell, programs=True, task="other").output


def test_the_same_wish_makes_one_job(proj):
    agent = _agent(proj, Schedules())
    threads = [threading.Thread(target=_ask, args=(agent,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(JobStore().list()) == 1
    other = _agent(proj, Schedules())
    assert "set up already (Every day at 09:00). Nothing more to do" in _ask(other).output
    assert len(JobStore().list()) == 1 and len(other.schedules.to_ask) == 1
    JobStore().add(Job(name="mine", prompt="By hand", task_kind="coder", cwd=str(proj.resolve()),
                       schedule_kind="cron", schedule="0 9 * * *"))
    assert "It is on." in _ask(other, task="By hand").output
    assert len(other.schedules.to_ask) == 1, "a job the user made has no card"


@pytest.mark.parametrize("command, hinted", [
    ('schtasks /create /tn "T" /tr run.bat /sc daily', True), ("SCHTASKS.EXE /F /Create /TN x", True),
    ('echo "0 9 * * * x" | crontab -', True), ("Register-ScheduledTask -TaskName x", True),
    ("cd a && schtasks /create /tn x", True), ('powershell -c "Register-ScheduledTask -TaskName x"', True),
    ("schtasks /query", False), ("crontab -l", False), ("crontab -u root -l", False),
    ("git log --grep schedule", False), ("grep -rn crontab docs/", False), ("man crontab", False),
    ('findstr /s /c:"schtasks /create" *.py', False), ("rg Register-ScheduledTask src", False),
])
def test_the_systems_scheduler_brings_one_hint(proj, monkeypatch, command, hinted):
    from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
    ran = []
    monkeypatch.setattr(TOOL_REGISTRY["run_shell"], "fn",
                        lambda cwd, command, **_kw: ran.append(command) or ToolResult.success("ran"))
    call = ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0)
    events = []
    agent = _agent(proj, Schedules(), auto_approve=True, on_event=events.append)
    first = agent._execute_tool(call, interactive=False)
    assert ("Call schedule_job" in first.output) is hinted and bool(ran) is not hinted
    [end] = [e for e in events if e["type"] == "tool_result"]
    assert (end.get("why") == {"code": "schedules_itself"} and end["outcome"] == "not_run") is hinted
    assert agent._execute_tool(call, interactive=False).output == "ran", "asked for by name it runs"
    ran.clear()
    without = _agent(proj, None, auto_approve=True)
    assert without._execute_tool(call, interactive=False).output == "ran" and ran


def test_a_session_and_all_together_have_a_limit(proj):
    agent = _agent(proj, Schedules())
    for i in range(PER_SESSION):
        assert _ask(agent, task=f"task {i}").ok
    assert "set up 5 jobs already" in _ask(agent, task="one more").output
    agent.schedules.remove(JobStore().list()[0].id)
    assert _ask(agent, task="one more").ok
    for i in range(IN_ALL - PER_SESSION):
        JobStore().add(Job(name="n", prompt=f"old {i}", by_coder=True, waiting="new", enabled=False))
    assert "are on or waiting" in _ask(_agent(proj, Schedules()), task="too many").output


@pytest.mark.parametrize("kwargs", [
    {"schedules": None}, {"restricted": True}, {"dry_run": True}, {"patch_mode": True}, {"off": True},
])
def test_it_is_offered_only_where_the_user_answers(proj, jobs_plugin, kwargs):
    jobs_plugin["on"] = not kwargs.pop("off", False)
    agent = _agent(proj, **{"schedules": Schedules(), **kwargs})
    assert "schedule_job" in agent.disabled_tools
    assert not _ask(agent).ok
    jobs_plugin["on"] = True
    assert JobStore().list() == []


def test_it_is_offered_in_a_session_and_ends_with_the_plugin(proj, jobs_plugin):
    agent = _agent(proj, Schedules())
    assert "schedule_job" not in agent.disabled_tools
    jobs_plugin["on"] = False
    assert "switched off" in _ask(agent).output


def test_plan_mode_and_a_skills_limit_hold(proj):
    agent = _agent(proj, Schedules(), interactive_tools=True)
    agent._plan_mode = True
    assert "plan mode" in _ask(agent).output
    agent._plan_mode = False
    agent._active_skill_tools, agent._active_skill_names = frozenset({"read_file"}), ["s"]
    agent._active_skill_seq = agent._user_request_seq
    assert "the active skill (s)" in _ask(agent).output
    assert JobStore().list() == []


def test_a_store_that_cannot_be_written_is_told(proj, monkeypatch):
    def full(*_a, **_kw):
        raise OSError("disk full")
    monkeypatch.setattr(JobStore, "_write_all", full)
    result = _ask(_agent(proj, Schedules()))
    assert not result.ok and "not saved: disk full" in result.output


def _files(home):
    return sorted(str(p) for p in Path(home).rglob("*"))


def test_a_private_session_saves_nothing_before_turn_on(proj, tmp_path):
    import localm.config as cfg
    schedules = Schedules()
    agent = _agent(proj, schedules, mode=SessionMode.PRIVACY)
    before = _files(cfg.HOME_DIR)
    assert "saved only when they turn it on" in _ask(agent).output
    assert _files(cfg.HOME_DIR) == before
    (waiting,) = schedules.to_ask
    card = schedules.get(waiting.id)
    assert (card["stored"], card["private"], card["on"], schedules.unsaved()) == (False, True, False, True)
    card = schedules.turn(waiting.id, True)
    assert (card["id"], card["stored"], card["on"], schedules.unsaved()) == (waiting.id, True, True, False)
    assert schedules.turn(waiting.id, True)["on"] and len(JobStore().list()) == 1
    (job,) = JobStore().list()
    assert job.session_mode == "privacy" and job.last_run is not None and job.waiting == ""


def test_a_private_job_that_cannot_be_saved_still_waits(proj, monkeypatch):
    schedules = Schedules()
    _ask(_agent(proj, schedules, mode=SessionMode.PRIVACY))
    (waiting,) = schedules.to_ask
    with monkeypatch.context() as m:
        m.setattr(JobStore, "_write_all", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            schedules.turn(waiting.id, True)
    assert schedules.unsaved() and not schedules.get(waiting.id)["on"]
    schedules.forget()
    assert schedules.get(waiting.id) is None and JobStore().list() == []


def test_a_session_reaches_only_its_own_jobs(proj):
    theirs = JobStore().add(Job(name="n", prompt="p", by_coder=True))
    schedules = Schedules()
    schedules.remove(theirs.id)
    assert schedules.get(theirs.id) is None and schedules.turn(theirs.id, False) is None
    assert JobStore().get(theirs.id).enabled


@pytest.mark.parametrize("mode, answer, left", [
    (SessionMode.LOG, "y", (True, "")), (SessionMode.LOG, "", (False, "new")),
    (SessionMode.LOG, None, (False, "new")), (SessionMode.LOG, "r", None),
    (SessionMode.PRIVACY, "y", (True, "")), (SessionMode.PRIVACY, "", None),
    (SessionMode.PRIVACY, None, None),
])
def test_the_terminal_asks(proj, monkeypatch, capsys, mode, answer, left):
    agent = _agent(proj, Schedules(), mode=mode)
    _ask(agent, name="Morning [red]tests", programs=True)
    localm.config.update_config(lambda c: c.update(coder_schedules="ask"))      # so that nothing is asked about the next time
    asked = []
    answers = iter(["what?", answer])
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: (asked.append(prompt), next(answers))[1])
    monkeypatch.setattr(job_prompt, "_localm_open", lambda: False)
    job_prompt.ask_schedules(agent)
    said = " ".join(capsys.readouterr().out.split())
    assert "New scheduled job: Morning [red]tests" in said and "Every day at 09:00. Task: Look after the tests" in said
    assert ("private session" in said) is (mode == SessionMode.PRIVACY)
    assert ("this window alone does not start it" in said) is (answer == "y")
    assert len(asked) == 2 and not agent.schedules.to_ask
    assert [(j.enabled, j.waiting) for j in JobStore().list()] == ([] if left is None else [left])


@pytest.mark.parametrize("mode", [SessionMode.LOG, SessionMode.PRIVACY])
def test_the_model_reads_what_a_run_cannot_do(proj, mode):
    agent = _agent(proj, Schedules(), mode=mode)
    assert "start nothing" in _ask(agent, programs=False).output
    assert "start nothing" not in _ask(agent, programs=True).output


@pytest.mark.parametrize("args", [{}, {"programs": None}])
def test_without_the_word_about_programs_the_model_is_asked_and_nothing_is_set_up(proj, args):
    agent = _agent(proj, Schedules())
    result = agent._execute_tool(ToolCall(name="schedule_job", raw="", start=0, end=0, args={
        "name": "Morning tests", "task": "Look after the tests", "when": "every day at 09:00", **args}), interactive=False)
    assert not result.ok and "Not set up yet: 'programs' is missing" in result.output
    assert JobStore().list() == [] == agent.schedules.to_ask


def test_the_model_reads_the_time_and_whose_job_it_is(proj):
    events = []
    agent = _agent(proj, Schedules(), on_event=events.append)
    assert "switched off: On day 1 of every month at 07:00." in _ask(
        agent, when="day 1 of every month at 07:00").output
    JobStore().add(Job(name="mine", prompt="By hand", task_kind="coder", cwd=str(proj.resolve()),
                       schedule_kind="cron", schedule="0 9 * * *", enabled=False))
    said = _ask(agent, task="By hand").output
    assert "they turn it on on the Jobs page" in said and "waits" not in said
    assert [e["output"] for e in events if e["type"] == "tool_result"] == ["", ""], "that is for the model only"


@pytest.mark.parametrize("task", [
    "Name the tests in a.txt", "Compare a -> b and note it", "List every TODO",
    "Check that x > 3 in setup.py", "Make a summary of the open TODOs in todos.md", "make sure README.md is current",
    "Node versions: compare .nvmrc with package.json", "Git history is not needed; read CHANGELOG.md",
    "Py files over 500 lines: list them in big.md", "sh scripts in scripts/: check each has a header",
    "Read README.md && list broken links", "find every TODO and write it to TODO.md"])
def test_a_task_in_words_is_no_command(proj, task):
    assert _ask(_agent(proj, Schedules()), task=task, programs=False).ok


@pytest.mark.parametrize("mode", [SessionMode.LOG, SessionMode.PRIVACY])
def test_other_rights_take_the_place_of_a_waiting_job(proj, mode):
    agent = _agent(proj, Schedules(), mode=mode)
    _ask(agent)
    _ask(agent, programs=True)
    first, second = agent.schedules.to_ask
    assert agent.schedules.get(first.id) is None
    assert agent.schedules.get(second.id)["programs"] is True
    agent.schedules.turn(second.id, True)
    assert _ask(agent).ok
    assert [j.allow_shell for j in JobStore().list() if j.enabled] == [True], "one turned on stays"


def test_two_private_sessions_save_one_job(proj):
    sessions = [_agent(proj, Schedules(), mode=SessionMode.PRIVACY).schedules for _ in range(2)]
    ids = []
    for schedules in sessions:
        _ask(_agent(proj, schedules, mode=SessionMode.PRIVACY))
        ids.append(schedules.to_ask[0].id)
    sessions[0].turn(ids[0], True)
    with pytest.raises(Refused, match="on the Jobs page already"):
        sessions[1].turn(ids[1], True)
    assert len(JobStore().list()) == 1 and sessions[1].unsaved()


def test_the_users_own_click_has_no_limit(proj):
    schedules = Schedules()
    _ask(_agent(proj, schedules))
    for i in range(IN_ALL):
        JobStore().add(Job(name="n", prompt=f"old {i}", by_coder=True))
    assert schedules.turn(schedules.to_ask[0].id, True)["on"]


@pytest.mark.parametrize("answer", ["y", "", "r"])
def test_the_terminal_says_that_a_job_is_gone(proj, monkeypatch, capsys, answer):
    agent = _agent(proj, Schedules())
    _ask(agent)

    def read(prompt):
        for job in JobStore().list():
            JobStore().remove(job.id)
        return answer
    monkeypatch.setattr(job_prompt, "_read", read)
    job_prompt.ask_schedules(agent)
    said = capsys.readouterr().out
    assert "This job was removed." in said and "First run" not in said and "enable" not in said


def test_a_review_that_costs_money_is_said(proj, monkeypatch):
    import localm.config as cfg
    monkeypatch.setattr("localm.plugins.builtin.jobs.runner.reviewer_key_source",
                        lambda job, changes=None: "own" if job.allow_shell else None)
    cfg.update_config(lambda c: c.update(coder_review=True, coder_reviewer="anthropic", coder_mode="full"))
    paid = {}
    for mode in (SessionMode.LOG, SessionMode.PRIVACY):
        for programs in (True, False):
            schedules = Schedules()
            _ask(_agent(proj, schedules, mode=mode), programs=programs, task=f"{mode} {programs}")
            paid[mode.value, programs] = schedules.get(schedules.to_ask[0].id)["paid"]
    assert paid == {("log", True): "Anthropic", ("log", False): None,
                    ("privacy", True): None, ("privacy", False): None}


@pytest.mark.parametrize("line", ["set it up", "/resume"])
def test_the_prompt_asks_after_a_turn_and_after_a_command(proj, monkeypatch, line):
    from localm.plugins.coder.cli import repl
    agent = _agent(proj, Schedules())
    lines = iter([line, "exit"])
    asked = []
    monkeypatch.setattr(repl, "_setup_readline", lambda agent: None)
    monkeypatch.setattr(repl, "_read_input", lambda: (next(lines), []))
    monkeypatch.setattr(repl, "_handle_command", lambda text, agent: _ask(agent) and False)
    monkeypatch.setattr(agent, "chat", lambda text: _ask(agent))
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: asked.append(prompt) or "")
    repl._repl(agent)
    assert len(asked) == 1 and "Turn it on?" in asked[0]


@pytest.mark.parametrize("extra, answers, offered", [
    ([], True, True), ([], False, False), (["do it"], True, False),
    (["--patch-mode", "-"], True, False), (["--dry-run"], True, False),
])
def test_a_terminal_session_offers_it_when_somebody_answers(proj, monkeypatch, extra, answers, offered):
    from click.testing import CliRunner

    from localm.plugins.coder.cli import _main
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    built = []

    class Built(Exception):
        pass

    def build(backend, work_dir, **kwargs):
        built.append(_agent(proj, kwargs["schedules"], dry_run=kwargs["dry_run"]))
        raise Built
    monkeypatch.setattr(_main, "build_agent", build)
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: _StubBackend())
    monkeypatch.setattr(job_prompt, "can_ask", lambda **_kw: answers)
    result = CliRunner().invoke(_main.main, ["-m", "stub-model", "--cwd", str(proj), *extra])
    assert isinstance(result.exception, Built), (result.output, result.exception)
    assert ("schedule_job" not in built[0].disabled_tools) is offered


@pytest.mark.parametrize("mode, writes", [
    (SessionMode.LOG, True), ("full", True), (SessionMode.PRIVACY, False), ("privacy", False),
    ("nonsense", False), (None, False),
])
def test_only_a_known_mode_that_records_writes(mode, writes):
    from localm.audit import mode_writes
    assert mode_writes(mode) is writes


_WISH = "Write the test results to a file every morning at 9 a.m. Set that up."


@pytest.mark.parametrize("when_, second, pushed, wish", [
    ("every day at 09:00", "It waits for you.", False, _WISH), ("soon", "Done.", True, _WISH),
    ("every day at 09:00", "Both are done.", True,
     "Add a version check to setup.py, and run the tests every morning at 9.")])
def test_a_job_that_was_set_up_is_the_work_asked_for(proj, when_, second, pushed, wish):
    """The run ends well after the call, without a push to write a file; a refused call does not
    count, nor does a job whose task leaves out a file the user named."""
    agent = _agent(proj, Schedules(), max_turns=6)
    args = json.dumps({"name": "Morning tests", "when": when_, "task": "Run the tests", "programs": True})
    replies = iter([f'<tool_call>\n{{"name": "schedule_job", "args": {args}}}\n</tool_call>', *[second] * 5])
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(replies)):
        result = agent.run_task(wish)
    texts = [str(m.get("content", "")) for m in agent._messages if m["role"] == "user"]
    assert any("[nothing written]" in t for t in texts) is pushed
    assert ("no file changed" in result) is pushed and agent.last_run_ok is not pushed


_PS1 = "$a = New-ScheduledTaskAction -Execute x\nRegister-ScheduledTask -TaskName T -Action $a\n"
_CRON = "0 9 * * * cd /srv && ./run.sh\n"
_TIMER = "[Timer]\nOnCalendar=*-*-* 09:00:00\n"
_SENDS = "Open the Windows Task Scheduler and create a task there."


def _run(proj, wish, replies):
    """The run of *wish* with the model's *replies* (the last one again and again), the agent
    and what the model read after each."""
    agent = _agent(proj, Schedules(), auto_approve=True, max_turns=len(replies) + 3)
    left = iter(replies)
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(left, replies[-1])):
        result = agent.run_task(wish)
    return result, agent, "\n".join(str(m.get("content", "")) for m in agent._messages if m["role"] != "assistant")


def _write(name, text):
    return "<tool_call>\n" + json.dumps({"name": "write_file", "args": {"path": name, "content": text}}) + "\n</tool_call>"


@pytest.mark.parametrize("wish", [
    "Every morning at 9, run the tests and write the result to a file. Please set that up.",
    "Jeden Freitag um 18 Uhr sollen alle TODO-Kommentare in TODO.md gesammelt werden.",
    "Lance les tests tous les matins à 9 h.", "Ejecuta las pruebas cada día a las 9."])
@pytest.mark.parametrize("text", [_PS1, _CRON, _TIMER])
def test_a_file_for_the_systems_scheduler_brings_one_hint(proj, wish, text):
    _result, agent, read = _run(proj, wish, [_write("a.bat", "echo x\n"), _write("set_up.txt", text),
                                             _write("again.txt", text), "Done."])
    assert read.count("[hint] The file is written.") == 1 == read.count("[not scheduled]") and "ot needed" not in read
    assert [(proj / name).read_text(encoding="utf-8") for name in ("set_up.txt", "again.txt")] == [text] * 2


_FRIDAYS = "Jeden Freitag um 18 Uhr die TODO-Kommentare sammeln."


@pytest.mark.parametrize("wish, replies, hints", [
    (_FRIDAYS, [_write("a.bat", "echo x\n"), _SENDS, "Set up."], 1), (_FRIDAYS, [_SENDS, _SENDS], 1),
    (_FRIDAYS, ["All done."], 1), (_FRIDAYS, ["Where should the list go?"], 0),
    (_FRIDAYS, ["Should I open the Task Scheduler and create a task?"], 1), ("Can you collect the TODO comments every Friday at 6 pm?", [_SENDS, _SENDS], 1)])
def test_an_answer_without_a_job_brings_one_hint(proj, wish, replies, hints):
    _result, _agent_, read = _run(proj, wish, replies)
    assert read.count("[not scheduled]") == hints


@pytest.mark.parametrize("wish, name, text", [
    ("Write a script that registers a Windows scheduled task for the tests every morning.", "set_up.ps1", _PS1),
    ("Put a cron line into cron.txt that runs run.sh every day at 9.", "cron.txt", _CRON),
    ("Write a systemd timer that runs the tests every morning at 9.", "tests.timer", _TIMER)])
def test_who_asks_for_the_systems_scheduler_gets_it(proj, monkeypatch, wish, name, text):
    from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
    ran = []
    monkeypatch.setattr(TOOL_REGISTRY["run_shell"], "fn",
                        lambda cwd, command, **_kw: ran.append(command) or ToolResult.success("ran"))
    shell = {"name": "run_shell", "args": {"command": "schtasks /create /tn T /tr x /sc daily"}}
    result, _agent_, read = _run(proj, wish, [
        _write(name, text), "<tool_call>\n" + json.dumps(shell) + "\n</tool_call>",
        "Done: start it with the Task Scheduler, crontab or systemctl."])
    assert "schedule_job" not in read and "Done: start it" in result
    assert (proj / name).read_text(encoding="utf-8") == text and len(ran) == 1


@pytest.mark.parametrize("wish", [
    "Explain what a cron line is.", "Every morning the build fails, why?", "How do I run the tests every day?"])
def test_an_explanation_stays_one(proj, wish):
    result, _agent_, read = _run(proj, wish, [_SENDS])
    assert "schedule_job" not in read and _SENDS in result


def test_a_new_task_and_a_job_count(proj):
    schedules = Schedules()
    schedules.new_task("Run the tests every day.", ["old.txt"])
    assert schedules.after_answer(_SENDS) and schedules.after_answer(_SENDS) is None
    schedules.new_task("Run the tests every day.")
    schedules.set_up.append("Run the tests")
    assert schedules.after_answer(_SENDS) is None and schedules.beside_file(_PS1) is None
    schedules.new_task("Now the docs, every Friday.")
    assert schedules.after_answer(_SENDS)


_WISH = "Every Friday at 18:00 collect the TODO comments in TODO.md."
_SETS_UP = "Register-ScheduledTask -TaskName T -Action (New-ScheduledTaskAction -Execute collect.bat)\n"


def _shell(command):
    return "<tool_call>\n" + json.dumps({"name": "run_shell", "args": {"command": command}}) + "\n</tool_call>"


def _job(task="Collect the TODO comments in TODO.md", programs=False):
    return "<tool_call>\n" + json.dumps({"name": "schedule_job", "args": {
        "name": "TODOs", "when": "every friday at 18:00", "task": task, "programs": programs}}) + "\n</tool_call>"


_CREATE = _shell('schtasks /create /tn T /tr "C:\\\\shop\\\\collect.bat" /sc weekly')


def _left(proj, replies, wish=_WISH):
    """The files schedule_job calls not needed any more in the run of *wish*."""
    _result, _agent_, read = _run(proj, wish, [*replies, "Done."])
    assert "Set up and saved" in read
    return read.partition(" Not needed any more: ")[2].partition(". Delete ")[0]


@pytest.mark.parametrize("replies, left", [
    ([_write("collect.bat", "echo x > TODO.md\n"), _CREATE, _job()], "collect.bat"),
    ([_write("collect.bat", "powershell -File find.ps1\n"), _write("find.ps1", "dir\n"), _CREATE, _job()],
     "collect.bat, find.ps1"),
    ([_write("collect.bat", "echo x\n"), _write("set_up.ps1", _SETS_UP), _job()], "collect.bat, set_up.ps1"),
    ([_write("set_up.ps1", _SETS_UP), _write("notes.md", "About collect.bat\n"), _write("collect.bat", "echo x\n"),
      _job()], "set_up.ps1"),
    ([_write("helper.py", "x = 1\n"), _write("TODO.md", "none\n"), _job()], ""),
    ([_write("set_up.ps1", "dir\n"), _write("cron.md", _CRON), _job()], "")])
def test_the_answer_names_the_scripts_only_the_systems_scheduler_needed(proj, replies, left):
    assert _left(proj, replies) == left


@pytest.mark.parametrize("before", [{"collect.bat": "echo old\n"}, {"collect.bat": "echo old\n", "set_up.ps1": "dir\n"}])
def test_a_file_that_was_there_before_the_task_is_never_named(proj, before):
    for name, text in before.items():
        (proj / name).write_text(text, encoding="utf-8")
    reads = ["<tool_call>\n" + json.dumps({"name": "read_file", "args": {"path": name}}) + "\n</tool_call>" for name in before]
    left = _left(proj, [*reads, _write("collect.bat", "echo new\n"), _write("set_up.ps1", _SETS_UP), _job()])
    assert (proj / "collect.bat").read_text(encoding="utf-8") == "echo new\n"
    assert left == ("" if "set_up.ps1" in before else "set_up.ps1")


def test_a_file_of_an_earlier_task_is_never_named(proj):
    agent = _agent(proj, Schedules(), auto_approve=True, max_turns=6)
    for wish, replies in (("Write collect.bat.", [_write("collect.bat", "echo x\n"), "Done."]),
                          (_WISH, [_CREATE, _job(), "Done."])):
        left = iter(replies)
        with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(left, "Done.")):  # noqa: B023
            agent.run_task(wish)
    read = "\n".join(str(m.get("content", "")) for m in agent._messages)
    assert "Set up and saved" in read and "Not needed any more" not in read


@pytest.mark.parametrize("replies, wish", [
    ([_write("collect.bat", "echo x\n"), _CREATE, *[_job("Run collect.bat and check TODO.md", True)] * 2], _WISH),
    ([_write("collect.bat", "echo x\n"), _CREATE, *[_job("Run the script and check TODO.md", True)] * 2], _WISH),
    ([_write("collect.bat", "echo x\n"), _CREATE, *[_job("Run collect and check TODO.md", True)] * 2], _WISH),
    ([_write("find_2.bat", "echo x\n"), _shell("schtasks /create /tn T /tr find_2.bat /sc weekly"),
      _job("Do what find_2 does")], _WISH),
    ([_write("collect.bat", "echo x\n"), _CREATE, _job()], "Write collect.bat and start it every Friday at 18:00."),
    ([_write("collect.bat", "echo x\n"), _CREATE, _job()], "Every Friday at 18:00 start a script that collects TODOs."),
    ([_write("collect.bat", "echo x\n"), _write("run_tests.bat", "call collect.bat\n"), _CREATE, _job()], _WISH)])
def test_a_script_something_else_may_need_is_never_named(proj, replies, wish):
    (proj / "run_tests.bat").write_text("pytest\n", encoding="utf-8")
    assert _left(proj, replies, wish) == ""


@pytest.mark.parametrize("ran", [[_CREATE, _CREATE], [_shell("powershell -File set_up.ps1")]])
def test_nothing_is_named_once_the_systems_scheduler_may_use_it(proj, monkeypatch, ran):
    from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
    monkeypatch.setattr(TOOL_REGISTRY["run_shell"], "fn", lambda cwd, command, **_kw: ToolResult.success("ran"))
    assert _left(proj, [_write("collect.bat", "echo x\n"), _write("set_up.ps1", _SETS_UP), *ran, _job()]) == ""


_LIST_IT = "Every day at 7:04 write the file names into list.txt."
_MAKES, _SETS_LIST = _write("list_files.sh", "ls > list.txt\n"), _job("Write the file names into list.txt")


@pytest.mark.parametrize("wish, replies, left", [
    (_LIST_IT, [_MAKES, _SETS_LIST], ["list_files.sh"]),
    (_LIST_IT, [_MAKES, _shell("chmod +x list_files.sh"), _write("b.py", "x = 1\n"), _SETS_LIST], ["b.py", "list_files.sh"]),
    (_LIST_IT, [_write("list_files.sh", "sh b.sh\n"), _write("b.sh", "ls\n"), _SETS_LIST], ["b.sh", "list_files.sh"]),
    (_LIST_IT, [_write("old.sh", "ls\n"), _SETS_LIST], []),
    (_LIST_IT, [_MAKES, _write("notes.md", "Start list_files.sh\n"), _SETS_LIST], []),
    (_LIST_IT, [_MAKES, _job("Do what list_files.sh does")], []),
    (_LIST_IT, [_write("list_files.sh", ". ./names.sh\n"), _write("names.sh", "ls\n"), _job("Do what list_files.sh does")], []),
    (_LIST_IT, [_MAKES], []),
    (_LIST_IT, [_SETS_LIST], []),
    (_LIST_IT, [_MAKES, _write("notes.md", "x\n"), _SETS_LIST, "gone"], []),
    ("Every day at 7:04 run the tests, and write list_all.sh.", [_MAKES, _SETS_LIST], []),
    ("Make me a small calculator, and " + _LIST_IT.lower(), [_write("calc.py", "x = 1\n"), _SETS_LIST], []),
    ("Write the installer for the second PC. " + _LIST_IT, [_write("install.ps1", _SETS_UP), _SETS_LIST], []),
    (_LIST_IT, [_MAKES, _write("set_up.ps1", _SETS_UP), _shell("powershell -File set_up.ps1"), _SETS_LIST], []),
    (_LIST_IT, [_write("set_up.ps1", _SETS_UP), _write("go.sh", "pwsh set_up.ps1\n"), _shell("bash go.sh"), _SETS_LIST], []),
    ("Write list_files.sh, and every day at 7:04 the file names into list.txt.", [_MAKES, _SETS_LIST], [])])
def test_the_end_names_the_scripts_of_the_task_that_the_job_does_not_need(proj, wish, replies, left):
    (proj / "old.sh").write_text("echo old\n", encoding="utf-8")
    agent = _agent(proj, Schedules(), auto_approve=True, max_turns=len(replies) + 4)
    todo = iter(replies)

    def reply(*_a, **_k):
        said = next(todo, "All set.")
        if said == "gone":
            (proj / "list_files.sh").unlink()
        return "I have removed list_files.sh." if said == "gone" else said
    with patch.object(agent, "_call_llm", side_effect=reply):
        result = agent.run_task(wish)
    assert result.partition("not needed by the job: ")[2].partition(";")[0].partition("]")[0] == ", ".join(left)
    assert agent._run_end.tests()["unneeded"] == left


def test_who_says_more_during_the_task_gets_no_such_line(proj, monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.tools.interact._channel", lambda *_a: "terminal")
    monkeypatch.setattr("localm.plugins.coder.tools.interact._read_answer", lambda *_a: "Yes, keep it.")
    agent = _agent(proj, Schedules(), auto_approve=True, max_turns=6, interactive_tools=True)
    todo = iter([_MAKES, _SETS_LIST])

    def reply(*_a, **_k):
        said = next(todo, "All set.")
        if said == _SETS_LIST:
            agent.queue_message("I want to keep the script.")
        return said
    with patch.object(agent, "_call_llm", side_effect=reply):
        result = agent.run_task(_LIST_IT)
    assert "steering note" in str(agent._messages) and "not needed by the job" not in result
    agent.schedules.new_task(_LIST_IT)
    assert not agent.schedules.said_more
    asked = agent._execute_tool(ToolCall(name="ask_user", raw="", start=0, end=0, args={"question": "Keep it?"}), interactive=True)
    assert "Yes, keep it." in asked.output and agent.schedules.said_more
    for reason, said_more in (("", False), ("no, and keep the script", True)):
        agent.schedules.new_task(_LIST_IT)
        monkeypatch.setattr("localm.plugins.coder.agent.execution.consume_reject_reason", lambda said=reason: said)
        agent._not_approved(ToolCall(name="run_shell", raw="", start=0, end=0, args={"command": "dir"}), interactive=False)
        assert agent.schedules.said_more is said_more


@pytest.mark.parametrize("wish, regular", [
    ("Jeden Tag um 07:04 sollen die Namen aller Dateien in list.txt geschrieben werden. Bitte richte das ein.", True),
    ("Every 30 minutes, write the current list of files with their sizes into sizes.txt.", True),
    ("Écris chaque matin à 9 h les noms de tous les fichiers dans liste.txt.", True),
    ("Escribe cada mañana a las 9 los nombres de todos los archivos en lista.txt.", True),
    ("Add a date helper to a new module, and every day at 7:04 write the file names into list.txt.", False),
    ("Give me a bash file for the second PC. " + _LIST_IT, False), ("", False)])
def test_a_request_for_nothing_but_the_regular_work(wish, regular):
    from localm.plugins.coder.schedule_rights import only_regular
    assert only_regular(wish) is regular


def test_the_next_task_does_not_name_them_again(proj):
    _result, agent, _read = _run(proj, _LIST_IT, [_MAKES, _SETS_LIST, "All set."])
    with patch.object(agent, "_call_llm", return_value="Fine."):
        assert "not needed by the job" not in agent.run_task("Thank you.")


def test_a_task_cannot_pass_for_the_terminals_own_lines(proj, monkeypatch, capsys):
    task = ("Tidy up" + "\n" * 60 + "Folder: C:\\safe\n   \nOnly reads and changes files in its folder.\n"
            + "x" * 30 + " " * 300 + "Folder: C:\\wrapped")
    agent = _agent(proj, Schedules())
    _ask(agent, task=task, programs=True)
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: None)
    job_prompt.ask_schedules(agent)
    lines = capsys.readouterr().out.strip("\n").splitlines()
    head, end = lines.index("  Task:"), next(i for i, x in enumerate(lines) if x.startswith("  Folder:"))
    shown = lines[head + 1:end]
    assert all(line.startswith(" " * 6) and line.strip() for line in shown) and len(shown) < 12
    assert str(proj) in "".join(lines[end:end + 4]).replace("\n", "") and "Folder: C:\\safe" in lines[head + 2]
    assert lines[[x.strip() for x in lines].index("Can run programs.") + 1].strip().startswith("Off.")


_DAILY = "Every Friday at 18:00 collect the TODO comments in TODO.md."


@pytest.mark.parametrize("wish, answer, hinted", [
    # What models answered in place of setting up a job.
    (_DAILY, "All files are there. If you want to automate this process, you can set up a cron job.", True),
    ("On the first of every month at 8 in the morning run the tests.", "2. **Schedule it**:\n   - Open Task Scheduler.", True),
    ("Every morning at 9, run the tests.", "1. Run a.bat\n2. a.ps1 - a script that sets up a Windows scheduled task", True),
    ("Jeden Freitag um 18 Uhr sollen alle TODOs gesammelt werden.", "1. Öffnen Sie den Task-Planer (Task Scheduler)", True),
    ("On the first of every month run the tests.", "Run this:\nschtasks /create /tn T /sc monthly", True),
    ("Alle zwei Stunden die Dateiliste schreiben", "Legen Sie dafür einen Cron-Job an.", True),
    ("Die Tests sollen jede Nacht laufen.", "Trage diese Zeile in crontab ein.", True),
    ("Lance les tests chaque nuit.", "Ouvrez le planificateur de tâches.", True),
    ("Run the tests daily at 9 a.m. Write the result to r.txt.", "Add a cron job for it.", True),
    # A thing is described, or the scheduler is only mentioned.
    ("Fix the bug in the daily report script", "Fixed. Your crontab entry needs no change.", False),
    ("Fix the bug in the daily report script", "Fixed. Now open Task Scheduler and start the task.", False),
    ("Fix the script that runs every night.", "Done. Add the new path to your crontab.", False),
    ("The backup runs every night at 2. Make it skip node_modules.", "Done. Open Task Scheduler to start it.", False),
    ("Every morning at 9 the build fails, fix it.", "Fixed. You can add a cron job for a check.", False),
    ("Behebe den Fehler im Skript, das jede Nacht läuft.", "Behoben. Öffne die Aufgabenplanung.", False),
    ("Rename daily.py to nightly.py.", "Renamed. Open the crontab and change the name.", False),
    ("Le rapport est envoyé chaque lundi. Change le titre.", "Fait. Ouvrez le planificateur de tâches.", False),
    # It is asked for and there is no job, whatever the answer says.
    (_DAILY, "Collected. Your crontab entry needs no change.", True),
    (_DAILY, "Collected. You do not need to add a cron job.", True),
    # Without a time of day only a way past localm brings it.
    ("Every Friday collect the TODO comments in TODO.md.", "Collected.", False),
    ("Every 30 minutes write the file list to a.txt.", "Written.", False),
    ("Every 30 minutes write the file list to a.txt.", "Written. Add a cron job for it.", True),
    ("Show the sum for every day in the table.", "The table has it.", False)])
def test_the_hint_after_an_answer_needs_a_wish_without_a_job(proj, wish, answer, hinted):
    _result, _agent_, read = _run(proj, wish, [answer, answer])
    assert ("[not scheduled]" in read) is hinted


@pytest.mark.parametrize("sentence, named", [
    ("On weekdays at 7:45, check the links.", True), ("Every morning at 9, run the tests.", True), ("Run it daily at 9am.", True),
    ("On the first of every month at 8 in the morning run the tests.", True), ("Every night, run it by 11 p.m.", True),
    ("Jeden Freitag um 18 Uhr die TODOs sammeln.", True), ("Jeden Montag 8:30 die Links prüfen.", True),
    ("Lance les tests chaque matin à 9h30.", True), ("Lance les tests chaque jour à 9 h.", True),
    ("Ejecuta las pruebas cada día a las 9.", True), ("Ejecuta las pruebas cada día, 8 de la mañana.", True),
    ("Jeden Tag um 18.30 Uhr die Tests starten.", True), ("Every Friday at 6.30 run the tests.", True),
    ("Run the tests every night at midnight.", True), ("Chaque lundi, 18h30, lance les tests.", True),
    ("Every day: at 9:00 run the tests.", True), ("Run the tests every day:\nat 9:00.", True), ("Every day at 9 tidy up.", True),
    ("Every week look at 3 files.", False), ("Every day, count the errors at 12 places.", False),
    ("Every 30 minutes, write the file list.", False), ("Run the tests every night.", False),
    ("Every hour look at 10.5 percent of the files.", False), ("Fix it at 9:00. Every week, check the links.", False)])
def test_a_time_of_day_counts_where_the_same_sentence_wants_it_again_and_again(sentence, named):
    assert _asks_again(sentence) and _asks_again(sentence, True) is named


@pytest.mark.parametrize("replies, way_out", [
    (["All done."], True), ([_SENDS], False), ([_shell("crontab -l"), "All done."], False), ([_shell("grep -rn cron src"), "All done."], True),
    ([_write("set_up.txt", _CRON), "All done."], False)])
def test_only_who_did_not_turn_to_the_systems_scheduler_is_told_how_to_decline(proj, replies, way_out):
    _result, agent, _read = _run(proj, "Look after the tests every day at 9:00.", replies)
    (hint,) = [m["content"] for m in agent._messages if "[not scheduled]" in str(m["content"])]
    assert ("[no tool needed]" in hint) is way_out is not ("The user's request stands" in hint)


@pytest.mark.parametrize("task, files, begins", [
    ("Run the tests and append the result to history.txt", False, True), ("Alle Tests ausführen", False, True),
    ("Führe die Tests aus und schreibe das Ergebnis in eine Datei", False, True), ("Lance les tests et note le résultat", False, True),
    ("Ejecuta las pruebas", False, True), ("Read x.txt and run run_tests.sh", False, True), ("Start the build", False, True),
    ("Write the names of all files in this folder into list.txt", True, False), ("Sort the lines in names.txt alphabetically", True, False),
    ("Schreibe die Namen aller Dateien im aktuellen Ordner in list.txt", True, False),
    ("Alle TODO-Kommentare im Projekt in TODO.md sammeln", True, False),
    ("Check whether every file named in README.md still exists and note the missing ones in links.txt", True, False),
    ("Écris les noms de tous les fichiers du dossier dans liste.txt", True, False),
    ("Escribe los nombres de todos los archivos en lista.txt", True, False),
    ("Check that pytest passes and note the result in r.txt", False, False), ("Vérifie que pytest passe", False, False),
    ("Prüfe, ob alle Unittests durchlaufen und notiere es in status.txt", False, False), ("ls -1 > list.txt", False, False),
    ("Write the disk space into space.txt", False, False), ("Write the version of Python into v.txt", False, False),
    ("Count the lines of code with cloc and write them to loc.txt", False, False), ("Water the plants", False, False),
    ("Document how to run the tests in README.md", False, False), ("列出所有文件", False, False),
    ("Do not, under any circumstances, run the tests; only count the TODO comments", False, False),
    ("Nobody is to run any scripts; list the files", False, False), ("Sort the files into folders by name", False, False),
    ("Copy all files from this folder into the other folder", False, False), ("Do the check in check.py", False, False), ("list.txt", False, False)])
def test_what_the_words_of_a_task_say_about_programs(task, files, begins):
    from localm.plugins.coder.schedule_rights import only_files, starts
    assert (only_files(task), starts(task)) == (files, begins)


@pytest.mark.parametrize("request_, is_plain", [
    ("Every day at 07:04, write the names of all files in this folder into list.txt. Please set that up.", True),
    ("Jeden Tag um 07:04 sollen die Namen aller Dateien in list.txt geschrieben werden. Bitte richte das ein.", True),
    ("Every day at 9 check that pytest passes.", False), ("Jeden Tag prüfen, ob die Unittests durchlaufen.", False),
    ("Every day tell me how much RAM is free.", False), ("Write the names. " * 300 + "Then run the tests every day.", False), ("每天列出所有文件", False), ("", False)])
def test_what_the_words_of_a_request_say_about_programs(request_, is_plain):
    from localm.plugins.coder.schedule_rights import plain
    assert plain(request_) is is_plain


_LISTS, _TESTS, _SCRIPT = "Write the file names into list.txt", "Run the tests and note it", "Run list_files.py to list all files"
_WISHES_LIST, _WISHES_TESTS = "Every day at 7:04 write the file names into list.txt.", "Every day at 7:04 run the tests and note it."


@pytest.mark.parametrize("request_, calls, programs, said", [
    (_WISHES_LIST, [{"task": _LISTS, "programs": True}], False, "programs' false"),
    (_WISHES_LIST, [{"task": _LISTS}], False, "programs' false"),
    (_WISHES_LIST, [{"task": _LISTS, "programs": True}] * 2, True, "Set up and saved"),
    (_WISHES_LIST, [{"task": _LISTS, "programs": True, "when": "soon"}, {"when": "every day at 07:04"}], False, "Set up and saved"),
    (_WISHES_LIST, [{"task": _SCRIPT, "programs": True}], None, "the user seems to ask for no program"),
    (_WISHES_LIST, [{"task": _SCRIPT}], None, "the user seems to ask for no program"),
    (_WISHES_LIST, [{"task": _SCRIPT}, {"programs": False}], False, "Set up and saved"),
    (_WISHES_LIST, [{"task": _SCRIPT}, {"programs": True}], True, "Set up and saved"),
    (_WISHES_LIST, [{"task": _SCRIPT, "programs": True}, {"task": _LISTS, "programs": False}], False, "Set up and saved"),
    (_WISHES_LIST, [{"task": _SCRIPT, "programs": True}] * 2, True, "Set up and saved"),
    (_WISHES_TESTS, [{"task": _TESTS}], None, "'programs' is missing"),
    (_WISHES_TESTS, [{"task": _TESTS, "programs": True}], True, "Set up and saved"),
    (_WISHES_TESTS, [{"task": _LISTS, "programs": True}], True, "Set up and saved"),
    (_WISHES_TESTS, [{"task": _TESTS, "programs": False}], None, "true or false"),
    (_WISHES_TESTS, [{"task": _TESTS, "programs": False}] * 2, False, "Set up and saved"),
    (_WISHES_TESTS, [{"task": _TESTS, "programs": False}, {"programs": True}], True, "Set up and saved")])
def test_the_model_is_asked_once_about_programs_and_what_it_says_then_counts(proj, request_, calls, programs, said):
    agent = _agent(proj, Schedules())
    agent.schedules.new_task(request_)
    for call in calls:
        read = _call(agent, **{"name": "J", "when": "every day at 07:04", **call})
    assert [j.allow_shell for j in JobStore().list()] == ([] if programs is None else [programs])
    assert said in read


def test_a_list_of_files_starts_where_only_risky_jobs_wait(proj):
    from localm.plugins.coder import schedule_choices
    schedule_choices.choose(str(proj), "risky")
    agent = _agent(proj, Schedules())
    agent.schedules.new_task(_WISHES_LIST)
    _call(agent, name="J", task=_LISTS, when="every day at 07:04", programs=True)
    agent.schedules.new_task(_WISHES_TESTS)
    _call(agent, name="T", task=_TESTS, when="every day at 07:04", programs=True)
    assert {j.name: j.enabled for j in JobStore().list()} == {"J": True, "T": False}


@pytest.mark.parametrize("before, left_of_it", [("[no tool needed]\n", ""), ("I see.\n\n[No tool needed] ", "I see.\n\n")])
def test_the_mark_in_front_of_a_call_is_not_shown(proj, before, left_of_it):
    events = []
    agent = _agent(proj, Schedules(), auto_approve=True, max_turns=5, on_event=events.append)
    left = iter(["All done.", before + "I set it up now.\n" + _job(), "It waits for you."])
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(left)):
        agent.run_task("Look at the TODO comments every Friday at 18:00.")
    (shown,) = [e["text"] for e in events if e["type"] == "assistant_text" and "I set it up now." in e["text"]]
    assert shown.strip() == left_of_it + "I set it up now."


_ENDS = "no scheduled job was set up"
_LOOKS = '<tool_call>\n{"name": "list_dir", "args": {}}\n</tool_call>'


@pytest.mark.parametrize("ok, replies, hints, end, finished", [
    # What a model did for "On the first of every month run the tests": a file, the command, an answer.
    (False, [_write("set_up.ps1", _SETS_UP), _CREATE, _CREATE, _SENDS, _SENDS], 3, f"[not finished: {_ENDS}]", False),
    (False, [_write("set_up.ps1", _SETS_UP), "My solution is complete and working correctly."], 2, f"[not finished: {_ENDS}]", False),
    (False, ["All done.", _SENDS], 1, f"[not finished: {_ENDS}]", False),
    (False, ["Collected.", "All done."], 1, f"[{_ENDS}]", True),
    (False, [_LOOKS, "The table has the sum.", "[no tool needed] The table has the sum of each Friday."], 1, "", True),
    (False, [_LOOKS, "The table has the sum.", "[no tool needed]"], 1, "", True),
    (False, [_LOOKS, "All done.", "[no tool needed] Please schedule this job:\nschedule_job\nwhen: every friday at 18:00"], 1,
     f"[{_ENDS}]", True),
    (False, ["The table has the sum.", "[no tool needed]"], 1, "", True),
    (False, ["At what time on Fridays?"], 0, "", True),
    (False, [_LOOKS, _SENDS, _job(), "It waits for you."], 1, "", True),
    (True, [_CREATE, _CREATE, "It is set up."], 1, "", True)])
def test_each_way_past_localm_brings_the_hint_once_and_the_end_says_that_there_is_no_job(
        proj, monkeypatch, ok, replies, hints, end, finished):
    from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
    monkeypatch.setattr(TOOL_REGISTRY["run_shell"], "fn", lambda cwd, command, **_kw: (
        ToolResult.success("ran") if ok else ToolResult.error("not allowed")))
    result, agent, read = _run(proj, "Look at the TODO comments every Friday at 18:00.", replies)
    assert read.count("Call schedule_job") == hints
    assert (end in result if end else _ENDS not in result) and "[no tool needed]" not in result, result
    assert "[no tool needed]" not in replies or result.startswith("The table has the sum."), result
    assert (agent.last_run_ok, agent._run_end.tests()["no_job"]) == (finished, bool(end))


@pytest.mark.parametrize("facts, end, notes", [
    ({"no_job": "other"}, "not finished", "\n\n[not finished: no scheduled job was set up]"),
    ({"no_job": "none"}, "finished", "\n\n[no scheduled job was set up]"),
    ({"no_job": "other", "cut": "stopped"}, "tests fail", "\n\n[the tests did not finish: stopped]\n\n[no scheduled job was set up]"),
    ({"no_job": "none", "change_owed": True}, "no file changed",
     "\n\n[no scheduled job was set up]\n\n[no file changed, although the task asks for a change]")])
def test_failing_tests_decide_first_and_the_missing_job_is_always_named(facts, end, notes):
    from localm.plugins.coder.run_end import Facts, decide
    ended = decide(Facts(**facts))
    assert (ended.end, ended.notes()) == (end, notes)


def _call(agent, **args):
    return agent._execute_tool(ToolCall(name="schedule_job", raw="", start=0, end=0, args=args), interactive=False).output


_FIRST = {"name": "List", "task": "Keep list.txt in order", "when": "every day at 07:04"}


def test_what_the_first_call_said_stays_and_another_time_is_asked_about_once(proj):
    agent = _agent(proj, Schedules())
    assert "'programs' alone" in _call(agent, **_FIRST)
    said = _call(agent, **{**_FIRST, "when": "every day at 07:00"}, programs=False)
    assert "'every day at 07:04' and now as 'every day at 07:00'" in said and JobStore().list() == []
    said = _call(agent, when="every day at 07:04")
    assert "Every day at 07:04." in said and "Taken from your call before: name, task, programs." in said
    (job,) = JobStore().list()
    assert (job.name, job.prompt, job.schedule, job.allow_shell) == ("List", _FIRST["task"], "4 7 * * *", False)
    assert "a short name" in _call(agent, programs=True), "a job that is set up leaves nothing for the next call"


@pytest.mark.parametrize("calls, schedule, taken", [
    ([{"programs": True}], "4 7 * * *", "name, task, when"),
    ([{**_FIRST, "when": "daily at 7:04", "programs": True}], "4 7 * * *", ""),
    ([{**_FIRST, "when": "every day at 08:00", "programs": True}] * 2, "0 8 * * *", ""),
    ([{"when": "every day at 08:00"}, {"programs": True}], "4 7 * * *", "name, task, when"),
    ([{**_FIRST, "name": "Bad", "task": "Bad", "when": "every morning"}, {"name": "Bad", "when": "every day at 08:00"},
      {"programs": True}], "0 8 * * *", "name, task, when"),
    ([{"name": "Tests", "task": "Run the tests", "when": "every day at 09:00", "programs": True}], "0 9 * * *", "")])
def test_the_second_call_may_leave_out_what_the_first_said(proj, calls, schedule, taken):
    agent = _agent(proj, Schedules())
    said = [_call(agent, **call) for call in [_FIRST, *calls]][-1]
    (job,) = JobStore().list()
    assert job.schedule == schedule and said.partition("before: ")[2].partition(".")[0] == taken


def test_another_jobs_call_takes_nothing_from_the_one_before(proj):
    agent = _agent(proj, Schedules())
    _call(agent, **_FIRST)
    assert "what the job should do" in _call(agent, name="Tests", when="every day at 09:00", programs=True)
    assert JobStore().list() == []


@pytest.mark.parametrize("command, asked", [("schtasks /create /tn T /tr x", False), ("schtasks /create /?", True),
                                            ("crontab --help", True), ("dir", True)])
def test_only_a_command_that_sets_something_up_settles_the_wish(command, asked):
    schedules = Schedules()
    schedules.new_task("Run the tests every day at 9.")
    schedules.ran(command)
    assert bool(schedules.after_answer("Done.")) is asked


def test_a_new_task_forgets_the_call_before(proj):
    agent = _agent(proj, Schedules())
    _call(agent, **_FIRST)
    agent.schedules.new_task("Something else")
    assert "a short name" in _call(agent, programs=True) and JobStore().list() == []


@pytest.mark.parametrize("days, said", [(0, "today, Friday, at 09:00"), (1, "tomorrow, Saturday, at 09:00"),
                                        (7, "2027-01-01, Friday, at 09:00"), (None, "at the next of these times")])
def test_the_first_run_is_told_with_its_day(monkeypatch, days, said):
    from datetime import datetime, timedelta

    from localm.plugins.coder import schedules

    class Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 25, 6, 46)
    monkeypatch.setattr(schedules, "datetime", Now)
    at = None if days is None else (datetime(2026, 12, 25, 9) + timedelta(days=days)).timestamp()
    monkeypatch.setattr("localm.plugins.builtin.jobs.scheduler.next_run", lambda job: at)
    assert schedules.first_run(None) == said


def test_the_terminal_says_that_a_job_could_not_be_removed(proj, monkeypatch, capsys):
    agent = _agent(proj, Schedules(), mode=SessionMode.LOG)
    _ask(agent, name="Morning", programs=True)
    localm.config.update_config(lambda c: c.update(coder_schedules="ask"))
    monkeypatch.setattr(job_prompt, "_read", lambda prompt: "r")
    monkeypatch.setattr(job_prompt, "_localm_open", lambda: False)

    def refuse(self, job_id):
        raise OSError("The job was not removed: a result file is in use.")

    monkeypatch.setattr(Schedules, "remove", refuse)

    job_prompt.ask_schedules(agent)

    said = " ".join(capsys.readouterr().out.split())
    assert "The job was not removed: a result file is in use." in said
    assert "Removed." not in said
