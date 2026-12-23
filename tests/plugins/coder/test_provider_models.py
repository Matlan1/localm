# SPDX-License-Identifier: AGPL-3.0-or-later
"""The models a provider key offers, and which one a session uses."""
import socket
from types import SimpleNamespace

import click
import pytest
from click.core import ParameterSource
from click.testing import CliRunner

from localm.plugins.coder import doctor, model_catalog
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.cli import _main as cli_main
from localm.plugins.coder.cli import repl
from localm.plugins.coder.backends.http import (
    HTTPBackend,
    make_anthropic_backend,
    make_openai_backend,
)
from localm.plugins.coder.providers import saved_key
from tests._provider_standin import point_at, serving

KEY = "sk-test-0000000000000000"


@pytest.fixture
def standin(monkeypatch):
    with serving() as server:
        point_at(server, monkeypatch)
        yield server


def claude(model_id, lifecycle="active", name=None):
    return {"type": "model", "id": model_id, "lifecycle": lifecycle,
            "display_name": name or model_id}


def gpt(model_id, created=1, shutdown=None):
    return {"object": "model", "id": model_id, "created": created,
            "shutdown_date": shutdown}


def listing(name, **kw):
    make = make_anthropic_backend if name == "anthropic" else make_openai_backend
    return make(api_key=KEY, **kw).provider_models()


def test_claude_models_come_from_every_page_in_order_with_retired_left_out(standin):
    standin.model_rows = [
        claude("claude-fable-9", name="Claude Fable 9"),
        claude("claude-haiku-5-5"),
        claude("claude-opus-4-1", lifecycle="deprecated"),
        claude("claude-2", lifecycle="retired"),
        claude("claude-opus-5-6", name="Claude Opus 5.6"),
    ]
    standin.page_size = 2
    result = listing("anthropic")
    assert result.problem == ""
    assert [m.id for m in result.entries] == [
        "claude-opus-5-6", "claude-haiku-5-5", "claude-fable-9", "claude-opus-4-1"]
    assert [m.label for m in result.entries][:1] == ["Claude Opus 5.6"]
    assert [m.deprecated for m in result.entries] == [False, False, False, True]
    assert len([r for r in standin.requests if "/models" in r["path"]]) == 3


def test_openai_models_that_cannot_chat_are_marked_and_gone_ones_dropped(standin):
    standin.model_rows = [
        gpt("gpt-4o", created=5),
        gpt("gpt-4o-mini-tts", created=9),
        gpt("text-embedding-3-large", created=8),
        gpt("gpt-4", created=1, shutdown="2001-01-01"),
        gpt("gpt-5", created=7, shutdown="2999-01-01"),
        gpt("gpt-6.3-astra", created=2),
        gpt("o4-mini", created=3),
    ]
    result = listing("openai")
    assert [m.id for m in result.entries if not m.other] == [
        "gpt-6.3-astra", "gpt-5", "gpt-4o", "o4-mini"]
    assert {m.id for m in result.entries if m.other} == {
        "gpt-4o-mini-tts", "text-embedding-3-large"}
    assert [m.deprecated for m in result.entries if m.id == "gpt-5"] == [True]


def test_a_row_with_missing_fields_is_still_listed(standin):
    standin.model_rows = [{"id": "gpt-7"}, {"object": "model"}, "junk"]
    assert [m.id for m in listing("openai").entries] == ["gpt-7"]


@pytest.mark.parametrize("status, words", [
    (401, "refused the key (HTTP 401)"),
    (500, "could not be read (HTTP 500)"),
])
def test_a_list_that_cannot_be_read_says_why_without_the_key(standin, status, words):
    standin.status = status
    standin.reply = {"error": {"message": f"bad key {KEY}"}}
    result = listing("openai")
    assert result.entries == ()
    assert words in result.problem
    assert KEY not in result.problem


def test_an_answer_that_is_not_a_model_list_is_a_problem_not_an_empty_list(standin):
    standin.reply = ["nonsense"]
    result = listing("openai")
    assert result.entries == ()
    assert result.problem


def test_no_key_is_said(standin, home, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = make_openai_backend(api_key=saved_key("openai")).provider_models()
    assert "openai_api_key" in result.problem


def test_a_server_that_does_not_answer_is_said(monkeypatch):
    with serving() as server:
        point_at(server, monkeypatch)
        backend = make_openai_backend(api_key=KEY)
    result = backend.provider_models()
    assert "could not be read (no answer)" in result.problem


def check(name, model, **kw):
    make = make_anthropic_backend if name == "anthropic" else make_openai_backend
    return make(api_key=KEY, **kw).provider_model_check(model)


@pytest.mark.parametrize("row, found", [
    (claude("claude-x"), True),
    (claude("claude-x", lifecycle="deprecated"), True),
    (claude("claude-x", lifecycle="retired"), False),
    (claude("claude-y"), False),
])
def test_a_name_is_checked_with_the_provider(standin, row, found):
    standin.model_rows = [row]
    result = check("anthropic", "claude-x")
    assert (result.found, result.problem) == (found, "")


def test_an_openai_model_past_its_shutdown_date_is_not_found(standin):
    standin.model_rows = [gpt("gpt-4", shutdown="2001-01-01")]
    assert check("openai", "gpt-4").found is False


def test_a_name_cannot_change_what_is_asked_for(standin):
    check("openai", "a/../b?x=1")
    assert standin.requests[-1]["path"] == "/v1/openai/models/a%2F..%2Fb%3Fx%3D1"


@pytest.mark.parametrize("status, words", [
    (401, "refused the key (HTTP 401)"),
    (403, "refused the key (HTTP 403)"),
    (500, "HTTP 500"),
])
def test_a_name_that_cannot_be_checked_says_why(standin, status, words):
    standin.model_status = status
    result = check("openai", "gpt-x")
    assert result.found is None
    assert words in result.problem
    assert KEY not in result.problem


def test_a_check_with_no_answer_is_not_a_missing_model(monkeypatch):
    with serving() as server:
        point_at(server, monkeypatch)
        backend = make_openai_backend(api_key=KEY)
    result = backend.provider_model_check("gpt-x")
    assert result.found is None
    assert "no answer" in result.problem


def entries(*ids, other=()):
    return model_catalog.ModelList(tuple(
        model_catalog.ModelEntry(i, i, other=i in other) for i in ids))


class Provider:
    """Answers checks and the list from *ids*, and records what was asked."""

    def __init__(self, *ids, other=(), problem=""):
        self.listed = entries(*ids, other=other)
        self.problem = problem
        self.asked: list = []

    def check(self, model):
        self.asked.append(model)
        if self.problem:
            return model_catalog.ModelCheck(None, self.problem)
        return model_catalog.ModelCheck(self.listed.has(model))

    def listing(self):
        self.asked.append("LIST")
        if self.problem:
            return model_catalog.ModelList(problem=self.problem)
        return self.listed


def resolve(provider, **kw):
    return model_catalog.resolve_model(
        "anthropic", check=provider.check, listing=provider.listing, **kw)


def test_a_typed_model_the_key_has_is_used():
    provider = Provider("a", "b")
    assert resolve(provider, explicit="b", env="a", remembered="a") == ("b", [])
    assert provider.asked == ["b"]


def test_a_typed_model_the_key_lacks_stops_with_close_names():
    with pytest.raises(model_catalog.ModelUnknown) as refused:
        resolve(Provider("claude-sonnet-5-6", "claude-haiku-5-5"),
                explicit="claude-sonet-5-6")
    assert str(refused.value).startswith(
        "Anthropic has no model claude-sonet-5-6 for this key. "
        "Close names: claude-sonnet-5-6")


def test_a_typed_model_that_cannot_be_checked_is_used_and_said():
    assert resolve(Provider(problem="No answer."), explicit="b") == (
        "b", ["b was not checked: No answer."])


def test_the_environment_then_the_project_model_apply_when_the_key_has_them():
    provider = Provider("a", "b", "c")
    assert resolve(provider, env="b", project="c", remembered="a") == ("b", [])
    assert resolve(provider, project="c", remembered="a") == ("c", [])


def test_a_model_the_key_lacks_from_the_environment_or_project_is_ignored():
    model, notes = resolve(Provider("a", "b"), env="local-model", project="gemma",
                           remembered="b")
    assert model == "b"
    assert notes == [
        "LOCALCODER_MODEL (local-model) is not a model Anthropic offers this key; "
        "it was ignored.",
        "The project's model (gemma) is not a model Anthropic offers this key; "
        "it was ignored.",
    ]


def test_a_remembered_model_the_key_lacks_stops_and_says_how_to_change_it():
    with pytest.raises(model_catalog.ModelUnknown) as refused:
        resolve(Provider("a"), remembered="old")
    assert str(refused.value) == (
        "Anthropic has no model old for this key. It is the remembered model: "
        "name another with --model, or change it with "
        "localm config coder_anthropic_model <name>.")


def test_with_nothing_chosen_the_default_is_checked_and_no_list_is_read():
    provider = Provider("claude-opus-5-6", "b")
    assert resolve(provider) == ("claude-opus-5-6", [])
    assert provider.asked == ["claude-opus-5-6"]


def test_a_default_the_key_lacks_gives_way_to_the_first_listed_chat_model():
    provider = Provider("x-audio", "b", other=("x-audio",))
    assert resolve(provider) == (
        "b", ["claude-opus-5-6 is not offered to this key; using b."])
    assert provider.asked == ["claude-opus-5-6", "LIST"]


def test_a_default_that_cannot_be_checked_stands_and_is_said():
    assert resolve(Provider(problem="No answer.")) == (
        "claude-opus-5-6", ["claude-opus-5-6 was not checked: No answer."])


# ---- which model `localm coder --anthropic` / `--online` starts on ----------

@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    return folder


def started(tmp_path, model=None, source=ParameterSource.DEFAULT):
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    ctx.set_parameter_source("model", source)
    with ctx:
        return cli_main._build_backend(
            "anthropic", None, model, "localm", False, None, True, False,
            tmp_path, False, session_mode="log")


def remember(model):
    from localm.config import update_config
    update_config(lambda cfg: cfg.update(coder_anthropic_model=model))


def asked_for_the_list(standin):
    return [r for r in standin.requests if r["path"].split("?")[0].endswith("/models")]


@pytest.fixture
def keyed(standin, home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    standin.model_rows = [claude("claude-fable-9"), claude("claude-sonnet-5-6")]
    return standin


def test_the_default_is_used_without_reading_the_list(keyed, tmp_path):
    keyed.model_rows = [claude("claude-fable-9"), claude("claude-opus-5-6")]
    assert started(tmp_path).model_id == "claude-opus-5-6"
    assert asked_for_the_list(keyed) == []


def test_a_key_without_the_default_starts_on_a_model_it_has(keyed, tmp_path):
    assert started(tmp_path).model_id == "claude-sonnet-5-6"
    assert len(asked_for_the_list(keyed)) == 1


def test_a_remembered_model_is_used(keyed, tmp_path):
    remember("claude-fable-9")
    assert started(tmp_path).model_id == "claude-fable-9"


@pytest.mark.parametrize("typed", [True, False])
def test_a_wrong_name_stops_the_run_before_the_first_task(
        keyed, tmp_path, capsys, typed):
    if not typed:
        remember("claude-fable-8")
    with pytest.raises(SystemExit) as stopped:
        if typed:
            started(tmp_path, "claude-fable-8", ParameterSource.COMMANDLINE)
        else:
            started(tmp_path)
    assert stopped.value.code == 1
    said = " ".join(capsys.readouterr().out.split())
    assert "Anthropic has no model claude-fable-8 for this key." in said
    assert not [r for r in keyed.requests if r["method"] == "POST"]


def test_a_typed_model_is_checked_and_used(keyed, tmp_path):
    remember("claude-sonnet-5-6")
    backend = started(tmp_path, "claude-fable-9", ParameterSource.COMMANDLINE)
    assert backend.model_id == "claude-fable-9"
    assert asked_for_the_list(keyed) == []


def test_an_environment_model_the_key_does_not_offer_is_ignored_and_said(
        keyed, tmp_path, capsys):
    remember("claude-fable-9")
    backend = started(tmp_path, "gemma4-4b", ParameterSource.ENVIRONMENT)
    assert backend.model_id == "claude-fable-9"
    said = " ".join(capsys.readouterr().out.split())
    assert "LOCALCODER_MODEL (gemma4-4b) is not a model Anthropic offers" in said


@pytest.mark.parametrize("model, used", [
    ("claude-fable-9", "claude-fable-9"),
    ("gemma4-4b", "claude-sonnet-5-6"),
])
def test_the_projects_model_applies_when_the_key_offers_it(
        keyed, tmp_path, monkeypatch, model, used):
    monkeypatch.setattr(cli_main, "load_project_config", lambda folder: {"model": model})
    assert started(tmp_path, model).model_id == used


def test_without_a_key_the_built_in_default_stands(standin, home, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    monkeypatch.delenv("CI", raising=False)
    assert started(tmp_path).model_id == "claude-opus-5-6"
    assert standin.requests == []


# ---- /model in the interactive session --------------------------------------

def session(mode=SessionMode.LOG, model="claude-fable-9"):
    backend = make_anthropic_backend(model=model, api_key=KEY)
    return SimpleNamespace(backend=backend, mode=mode, set_model=backend.set_model)


def typed(agent, line, capsys):
    repl._handle_command(line, agent)
    return " ".join(capsys.readouterr().out.split())


def remembered_model():
    from localm.config import load_config
    return load_config().get("coder_anthropic_model")


def test_model_lists_what_the_key_offers_and_a_number_picks_one(keyed, capsys):
    keyed.model_rows = [claude("claude-fable-9", name="Claude Fable 9"),
                        claude("claude-sonnet-5-6"),
                        claude("claude-opus-4-1", lifecycle="deprecated")]
    agent = session()
    said = typed(agent, "/model", capsys)
    assert "1. claude-sonnet-5-6" in said
    assert "2. claude-fable-9 (Claude Fable 9) current" in said
    assert "3. claude-opus-4-1 deprecated" in said
    said = typed(agent, "/model 1", capsys)
    assert agent.backend.model_id == "claude-sonnet-5-6"
    assert remembered_model() == "claude-sonnet-5-6"
    assert "Model switched to claude-sonnet-5-6" in said


def test_models_that_do_not_look_like_chat_are_listed_apart(standin, home, capsys):
    standin.model_rows = [gpt("gpt-4o"), gpt("text-embedding-3-large")]
    backend = make_openai_backend(model="gpt-4o", api_key=KEY)
    agent = SimpleNamespace(backend=backend, mode=SessionMode.LOG,
                            set_model=backend.set_model)
    said = typed(agent, "/model", capsys)
    assert said.index("1. gpt-4o") < said.index("Other models") \
        < said.index("2. text-embedding-3-large")


def test_a_wrong_name_keeps_the_model_and_shows_close_ones(keyed, capsys):
    agent = session()
    said = typed(agent, "/model claude-sonet-5-6", capsys)
    assert agent.backend.model_id == "claude-fable-9"
    assert not remembered_model()
    assert "Anthropic has no model claude-sonet-5-6 for this key." in said
    assert "Close names: claude-sonnet-5-6" in said


def test_a_number_without_that_line_in_the_list_changes_nothing(keyed, capsys):
    agent = session()
    said = typed(agent, "/model 7", capsys)
    assert agent.backend.model_id == "claude-fable-9"
    assert "There is no model number 7" in said


def test_a_pick_in_privacy_mode_is_not_saved_and_is_said(keyed, capsys):
    agent = session(mode=SessionMode.PRIVACY)
    said = typed(agent, "/model claude-sonnet-5-6", capsys)
    assert agent.backend.model_id == "claude-sonnet-5-6"
    assert not remembered_model()
    assert "this session only" in said


def test_a_name_that_cannot_be_checked_is_used_and_said(keyed, capsys):
    keyed.model_status = 500
    agent = session()
    said = typed(agent, "/model claude-next", capsys)
    assert agent.backend.model_id == "claude-next"
    assert "claude-next was not checked" in said


def test_a_list_that_cannot_be_read_is_said_with_the_current_model(keyed, capsys):
    keyed.status = 500
    keyed.reply = {"error": {"message": "no"}}
    said = typed(session(), "/model", capsys)
    assert "could not be read (HTTP 500)" in said
    assert "Model: claude-fable-9" in said


@pytest.mark.parametrize("source", [ParameterSource.ENVIRONMENT,
                                    ParameterSource.DEFAULT])
def test_without_a_key_the_environment_or_project_model_stands(
        standin, home, tmp_path, monkeypatch, source):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    monkeypatch.delenv("CI", raising=False)
    remember("claude-fable-9")
    if source == ParameterSource.DEFAULT:
        monkeypatch.setattr(cli_main, "load_project_config",
                            lambda folder: {"model": "claude-haiku-5-5"})
    assert started(tmp_path, "claude-haiku-5-5", source).model_id == "claude-haiku-5-5"


def test_a_doctor_run_with_machine_output_says_it_on_stderr(keyed, tmp_path, capsys):
    remember("claude-fable-8")
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    ctx.set_parameter_source("model", ParameterSource.DEFAULT)
    with ctx:
        backend = cli_main._build_backend(
            "anthropic", None, None, "localm", False, None, False, False,
            tmp_path, False, probe_only=True, machine_output=True,
            session_mode="log")
    said = capsys.readouterr()
    assert said.out == ""
    assert "Anthropic has no model claude-fable-8" in " ".join(said.err.split())
    assert backend.model_id == "claude-fable-8"


# ---- a pinned backend that the network policy or the name lookup stops -------

@pytest.mark.parametrize("case, words", [
    ("off", "net_mode"),
    ("blocked", "net_deny"),
    ("unresolved", "(no answer)"),
])
def test_a_pinned_backend_says_why_and_does_not_raise(
        home, monkeypatch, case, words):
    def no_lookup(*args, **kwargs):
        raise socket.gaierror(11001, "getaddrinfo failed")
    backend = HTTPBackend("https://api.anthropic.com/v1", "m", api_key=KEY,
                          anthropic=True, pinned=True)
    monkeypatch.setattr(socket, "getaddrinfo", no_lookup)
    if case == "off":
        monkeypatch.setenv("LOCALM_NET_MODE", "off")
    elif case == "blocked":
        from localm.config import update_config
        update_config(lambda cfg: cfg.update(net_deny=["api.anthropic.com"]))
    listed = backend.provider_models()
    checked = backend.provider_model_check("x")
    assert listed.entries == () and checked.found is None
    assert words in listed.problem
    assert words in checked.problem


# ---- a remembered model the key no longer has, at a terminal -----------------

def answering(monkeypatch, *answers):
    """Have the person at the terminal answer *answers*; returns the prompts."""
    asked: list = []
    replies = iter(answers)

    def reply(prompt=""):
        asked.append(prompt)
        return next(replies)
    monkeypatch.setattr("click.termui.visible_prompt_func", reply)
    return asked


def starting(tmp_path, mode="log", ask=True):
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    ctx.set_parameter_source("model", ParameterSource.DEFAULT)
    with ctx:
        return cli_main._build_backend(
            "anthropic", None, None, "localm", False, None, True, False,
            tmp_path, False, session_mode=mode, ask_model=ask)


def test_a_gone_remembered_model_is_asked_for_and_the_pick_is_remembered(
        keyed, tmp_path, monkeypatch, capsys):
    remember("claude-gone")
    asked = answering(monkeypatch, "2")
    backend = starting(tmp_path)
    said = " ".join(capsys.readouterr().out.split())
    assert "Anthropic has no model claude-gone for this key." in said
    assert "1. claude-sonnet-5-6" in said and "2. claude-fable-9" in said
    assert "--model" not in said
    assert len(asked) == 1
    assert backend.model_id == "claude-fable-9"
    assert remembered_model() == "claude-fable-9"


def test_a_wrong_answer_is_asked_again(keyed, tmp_path, monkeypatch, capsys):
    remember("claude-gone")
    asked = answering(monkeypatch, "claude-fabel-9", "9", "claude-fable-9")
    backend = starting(tmp_path)
    said = " ".join(capsys.readouterr().out.split())
    assert len(asked) == 3
    assert "Close names: claude-fable-9" in said
    assert "There is no model number 9" in said
    assert backend.model_id == "claude-fable-9"


def test_no_answer_stops_and_keeps_the_remembered_model(
        keyed, tmp_path, monkeypatch, capsys):
    remember("claude-gone")
    answering(monkeypatch, "")
    with pytest.raises(SystemExit) as stopped:
        starting(tmp_path)
    assert stopped.value.code == 1
    assert remembered_model() == "claude-gone"


def test_in_privacy_mode_the_asked_pick_is_not_saved(
        keyed, tmp_path, monkeypatch, capsys):
    remember("claude-gone")
    answering(monkeypatch, "1")
    backend = starting(tmp_path, mode="privacy")
    assert backend.model_id == "claude-sonnet-5-6"
    assert remembered_model() == "claude-gone"
    assert "this session only" in capsys.readouterr().out


def test_without_a_person_to_ask_it_stops(keyed, tmp_path, monkeypatch, capsys):
    remember("claude-gone")
    asked = answering(monkeypatch, "1")
    with pytest.raises(SystemExit):
        starting(tmp_path, ask=False)
    assert asked == []
    said = " ".join(capsys.readouterr().out.split())
    assert "localm config coder_anthropic_model <name>" in said


@pytest.mark.parametrize("task, flags, terminal, asks", [
    ((), (), True, True),
    ((), (), False, False),
    (("say hello",), (), True, False),
    (("say hello",), ("--ci",), True, False),
])
def test_only_an_interactive_start_asks(
        home, tmp_path, monkeypatch, task, flags, terminal, asks):
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: terminal)
    seen: dict = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)
    monkeypatch.setattr(cli_main, "_build_backend", capture)
    result = CliRunner().invoke(
        cli_main.main, ["--anthropic", "--cwd", str(tmp_path), *flags, *task])
    assert "ask_model" in seen, result.output
    assert seen["ask_model"] is asks


# ---- the doctor's model line on a provider with a long list ------------------

@pytest.mark.parametrize("model, status", [
    ("claude-opus-5-6", "ok"),
    ("claude-gone", "warn"),
])
def test_the_doctor_finds_a_model_beyond_the_first_page(standin, home, model, status):
    standin.model_rows = [claude("claude-fable-9"), claude("claude-sonnet-5-6"),
                          claude("claude-opus-5-6")]
    standin.page_size = 1
    found = doctor.check_model(make_anthropic_backend(model=model, api_key=KEY))
    assert found.status == status, found.detail
