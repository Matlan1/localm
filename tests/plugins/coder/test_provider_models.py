# SPDX-License-Identifier: AGPL-3.0-or-later
"""The models a provider key offers, and which one a session uses."""
import click
import pytest
from click.core import ParameterSource

from localm.plugins.coder import model_catalog
from localm.plugins.coder.cli import _main as cli_main
from localm.plugins.coder.backends.http import (
    make_anthropic_backend,
    make_openai_backend,
)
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


def test_no_key_is_said(standin, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = make_openai_backend().provider_models()
    assert "openai_api_key" in result.problem


def test_a_server_that_does_not_answer_is_said(monkeypatch):
    with serving() as server:
        point_at(server, monkeypatch)
        backend = make_openai_backend(api_key=KEY)
    result = backend.provider_models()
    assert "could not be read (no answer)" in result.problem


def entries(*ids, other=()):
    return model_catalog.ModelList(tuple(
        model_catalog.ModelEntry(i, i, other=i in other) for i in ids))


def resolve(listed, **kw):
    return model_catalog.resolve_model("anthropic", listing=listed, **kw)


def test_a_typed_model_is_used_as_typed():
    assert resolve(entries("a"), explicit="b", env="a", remembered="a") == ("b", [])


def test_the_environment_then_the_project_model_apply_when_the_key_offers_them():
    listed = entries("a", "b", "c")
    assert resolve(listed, env="b", project="c", remembered="a") == ("b", [])
    assert resolve(listed, project="c", remembered="a") == ("c", [])


def test_a_model_the_key_does_not_offer_is_ignored_with_a_line():
    model, notes = resolve(entries("a", "b"), env="local-model", project="gemma",
                           remembered="b")
    assert model == "b"
    assert notes == [
        "LOCALCODER_MODEL (local-model) is not a model Anthropic offers this key; "
        "it was ignored.",
        "The project's model (gemma) is not a model Anthropic offers this key; "
        "it was ignored.",
    ]


def test_a_remembered_model_the_list_lacks_is_still_used_and_said():
    model, notes = resolve(entries("a"), remembered="old")
    assert model == "old"
    assert notes == ["old is not in Anthropic's list for this key."]


def test_with_nothing_chosen_the_first_listed_chat_model_is_used():
    assert resolve(entries("x-audio", "b", other=("x-audio",))) == ("b", [])


def test_without_a_list_the_built_in_default_is_used():
    assert resolve(model_catalog.ModelList(problem="no answer")) == (
        "claude-opus-5-6", [])


def test_without_a_list_a_chosen_model_is_used_and_said_to_be_unchecked():
    model, notes = resolve(model_catalog.ModelList(problem="no answer"),
                           project="gemma")
    assert model == "gemma"
    assert notes == ["The project's model (gemma) could not be checked against "
                     "Anthropic's list."]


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


def test_the_first_listed_model_is_used_when_nothing_is_chosen(keyed, tmp_path):
    assert started(tmp_path).model_id == "claude-sonnet-5-6"


def test_a_remembered_model_is_used(keyed, tmp_path):
    remember("claude-fable-9")
    assert started(tmp_path).model_id == "claude-fable-9"


def test_a_typed_model_needs_no_list(keyed, tmp_path):
    remember("claude-fable-9")
    backend = started(tmp_path, "claude-next", ParameterSource.COMMANDLINE)
    assert backend.model_id == "claude-next"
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
