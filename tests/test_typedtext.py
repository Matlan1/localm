"""Text a person typed or a model produced leaves technical lines; the rest stays."""

import json
import logging
from unittest.mock import MagicMock

import pytest
from starlette.requests import Request

from localm import typedtext
from localm.typedtext import REMOVED, Registry

OOM = ("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
       "GPU 0 has a total capacity of 8.00 GiB")
DENIED = "[WinError 5] Access is denied: 'D:/ai/models/llama.gguf' (test error, continue)"


@pytest.mark.parametrize("typed", ["error", "memory", "test", "continue", "out of memory"])
def test_the_programs_own_words_stay(typed):
    reg = Registry()
    reg.hand(typed)
    for line in (OOM, DENIED):
        assert reg.clean(line) == line


@pytest.mark.parametrize("typed, line", [
    ("Vandermeulen", "KeyError: 'vandermeulen'"),
    ("my sister Annelise", "no contact called my sister Annelise"),
    ("tell me how Annelise Vandermeulen hid the harvest money from them",
     "ValueError: cannot parse 'how Annelise Vandermeulen hid the harvest money'"),
    ("\u79c1\u306e\u79d8\u5bc6\u306e\u65e5\u8a18\u306b\u306f\u8ab0\u306b\u3082\u8a00\u3048\u306a\u3044\u3053\u3068\u304c\u66f8\u3044\u3066\u3042\u308b\u306e\u3067\u3059",
     "KeyError: '\u65e5\u8a18\u306b\u306f\u8ab0\u306b\u3082\u8a00\u3048\u306a\u3044\u3053\u3068\u304c\u66f8\u3044\u3066\u3042\u308b\u306e\u3067\u3059'"),
])
def test_typed_text_leaves_an_error_line(typed, line):
    reg = Registry()
    reg.hand(typed)
    out = reg.clean(line)
    assert REMOVED in out
    for gone in ("Vandermeulen", "vandermeulen", "Annelise", "\u8a00\u3048\u306a\u3044"):
        assert gone not in out


def test_an_error_pasted_after_it_occurred_is_whole_both_times():
    reg = Registry()
    reg.note_written(OOM)
    reg.hand("what does this mean? " + OOM)
    assert reg.clean(OOM) == OOM


def test_an_error_pasted_before_it_occurred_takes_nothing_from_it():
    reg = Registry()
    reg.hand("I got this yesterday:\n" + OOM + "\ncan you help?")
    assert reg.clean(OOM) == OOM


def test_a_path_inside_a_pasted_error_is_removed():
    reg = Registry()
    reg.hand("FileNotFoundError: [Errno 2] No such file or directory: "
             "'D:/docs/vandermeulen will.txt'")
    assert "vandermeulen" not in reg.clean("could not open D:/docs/vandermeulen will.txt")


def test_only_handed_fields_are_registered():
    reg = Registry()
    reg.hand_fields({"model": "Qwenish-Vandermeulen", "messages": [
        {"role": "vandermeulenrole", "content": [{"type": "text", "text": "Annelise"}]}]})
    assert reg.clean("model Qwenish-Vandermeulen role vandermeulenrole") == (
        "model Qwenish-Vandermeulen role vandermeulenrole")
    assert reg.clean("KeyError: Annelise") == f"KeyError: {REMOVED}"


@pytest.fixture
def fresh(monkeypatch):
    reg = Registry()
    for name in ("hand", "hand_fields", "hand_command", "clean", "clean_trace", "note_written",
                 "keep", "keep_all", "keep_models"):
        monkeypatch.setattr(typedtext, name, getattr(reg, name))
    return reg


def test_a_log_line_and_its_traceback_are_cleaned_and_content_records_are_not(fresh):
    from localm.debuglog import _CleanFormatter, _content_names

    fresh.hand("Annelise")
    formatter = _CleanFormatter("%(name)s: %(message)s")
    contact = "".join(["Anne", "lise"])   # no source line holds the whole name
    try:
        raise KeyError(contact)
    except KeyError:
        import sys
        record = logging.LogRecord("localm", logging.ERROR, __file__, 1,
                                   "no contact %s", ("Annelise",), sys.exc_info())
    out = formatter.format(record)
    assert "Annelise" not in out and "KeyError" in out and "Traceback" in out
    content = logging.LogRecord(_content_names()[0], logging.DEBUG, __file__, 1,
                                "Annelise", None, None)
    assert "Annelise" in formatter.format(content)


def test_the_error_and_reason_of_a_report_are_cleaned(fresh):
    from localm.bugreport.assembly import build_report

    fresh.hand("Annelise")
    report = build_report("it failed", reason="no contact Annelise",
                          error=KeyError("Annelise"))
    assert "Annelise" not in report
    assert "KeyError" in report


def test_a_reply_is_registered_when_its_stream_ends(fresh):
    stream = typedtext.remembering_reply(iter(["Anne", "lise"]))
    assert list(stream) == ["Anne", "lise"]
    assert fresh.clean("KeyError: Annelise") == f"KeyError: {REMOVED}"


def test_a_worker_command_registers_its_text_and_not_its_model(fresh):
    fresh.hand_command(("load", {"model_path": "D:/m/Qwenish-Vandermeulen.gguf"}))
    fresh.hand_command(("count_tokens", "Harvestine"))
    fresh.hand_command(("chat_stream", {"messages": [{"role": "user",
                                                       "content": "Passportine"}]}, 3))
    assert fresh.clean("Passportine") == REMOVED
    fresh.hand_command(("chat_stream", {"messages": [{"content": "Annelise"}]}, 4))
    assert fresh.clean("Harvestine Annelise Vandermeulen Qwenish") == (
        f"{REMOVED} {REMOVED} Vandermeulen Qwenish")


def test_a_request_body_and_query_are_registered_before_the_route(fresh):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.transport import TypedTextMiddleware

    app = FastAPI()
    seen = []

    @app.post("/v1/jobs")
    def add(body: dict):
        seen.append(fresh.clean("Annelise Vandermeulen Harvest Qwenish"))
        return body

    app.add_middleware(TypedTextMiddleware)
    body = {"name": "Annelise", "prompt": "Vandermeulen", "model": "Qwenish"}
    assert TestClient(app).post("/v1/jobs?q=Harvest", json=body).json() == body
    assert seen == [f"{REMOVED} {REMOVED} {REMOVED} Qwenish"]


def test_a_commands_typed_arguments_are_registered(fresh):
    import click
    from click.testing import CliRunner

    from localm.cli._core import _GracefulGroup

    seen = []

    @click.group(cls=_GracefulGroup)
    def cli():
        pass

    @cli.command()
    @click.argument("model")
    @click.argument("prompt")
    def ask(model, prompt):
        seen.append(fresh.clean("Qwenish Annelise"))

    result = CliRunner().invoke(cli, ["ask", "Qwenish", "Annelise"])
    assert result.exit_code == 0, result.output
    assert seen == [f"Qwenish {REMOVED}"]


@pytest.mark.parametrize("name, line", [
    ("unsloth/Qwen3-30B-A3B-GGUF",
     "ERROR pull failed: unsloth/Qwen3-30B-A3B-GGUF: 404 for file Qwen3-30B-A3B-Q4_K_M.gguf"),
    ("mistral small", "INFO model=Mistral-Small-3.2-24B-Q4_K_M loaded in 41.2 s"),
    ("Phi-4-mini", "ERROR Phi-4-mini-instruct-Q8_0.gguf: failed to allocate buffer of size 4080218931"),
])
def test_a_models_name_stays_also_when_it_was_typed_in_a_chat(name, line):
    reg = Registry()
    reg.keep(name)
    reg.hand(name)
    reg.hand(f"tell me how to load {name} on this computer today please")
    assert reg.clean(line) == line


def test_the_models_of_the_registry_stay_and_the_rest_of_a_typed_line_goes():
    reg = Registry()
    reg.keep_models({"Qwenish-Annelise-7B": {
        "path": "D:/private stuff/models/Harvestmodel-7B-Q4_K_M.gguf",
        "source": "hf:someone/Harvestmodel-GGUF"}})
    reg.hand("does Vandermeulen think that Harvestmodel 7B is any good at all")
    out = reg.clean("loading Harvestmodel-7B-Q4_K_M: does Vandermeulen think that Harvestmodel 7B is")
    assert "Vandermeulen" not in out
    assert "Harvestmodel-7B-Q4_K_M" in out and "Harvestmodel 7B" in out


def test_the_architecture_a_loader_names_stays():
    reg = Registry()
    reg.hand("qwen4moe")
    line = "unknown model architecture: 'qwen4moe'"
    assert reg.clean(line) == line


def test_a_model_search_and_a_pull_keep_their_words(fresh):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.transport import TypedTextMiddleware

    app = FastAPI()

    @app.get("/api/discover/search")
    def search(q: str):
        return {}

    @app.post("/api/models/pull")
    def pull(body: dict):
        return {}

    app.add_middleware(TypedTextMiddleware)
    client = TestClient(app)
    client.get("/api/discover/search?q=Annelise+Vandermeulen")
    client.post("/api/models/pull", json={"repo": "someone/Harvestmodel-GGUF",
                                          "filename": "Qwenish-Q4.gguf"})
    line = "Annelise Vandermeulen someone/Harvestmodel-GGUF Qwenish-Q4.gguf"
    fresh.hand(line)
    assert fresh.clean(line) == line


def test_the_programs_words_are_not_read_until_a_handed_word_turns_up(monkeypatch):
    program = typedtext._Program()
    monkeypatch.setattr(typedtext, "_program", program)
    reg = Registry()
    reg.hand("memory")
    reg.hand("out of memory")
    reg.clean("nothing of it here")
    assert program._sources is None
    assert reg.clean("out of memory") == "out of memory"
    assert program._sources is not None


def test_a_traceback_keeps_its_type_frames_and_source_lines(fresh):
    trace = ("Traceback (most recent call last):\n"
             '  File "D:/localm/localm/sessions.py", line 7, in load\n'
             "    stream = open_log_stream(vandermeulen)\n"
             "ZeroDivisionError: no contact Annelise\n"
             "  input_value='Annelise'")
    fresh.hand("stream = open_log_stream(vandermeulen)")
    fresh.hand("ZeroDivisionError")
    fresh.hand("Annelise")
    out = fresh.clean_trace(trace)
    assert "    stream = open_log_stream(vandermeulen)\n" in out
    assert f"ZeroDivisionError: no contact {REMOVED}" in out
    assert "Annelise" not in out


def test_many_short_lines_are_taken_in_and_cleaned():
    reg = Registry()
    reg.hand("\n".join(f"Berlin;customer{i};M" for i in range(60_000)))
    assert reg.clean("row Berlin;customer59999;M failed") == f"row {REMOVED} failed"


def test_a_long_text_is_not_a_name():
    reg = Registry()
    reg.keep("Annelise " * 100)
    reg.hand("Annelise")
    assert reg.clean("Annelise") == REMOVED


@pytest.mark.parametrize("path, body", [
    ("/api/workflows", {"workflow": {"6": {"inputs": {"text": "Annelise"}}}}),
    ("/api/comfy/run", {"tags": "Annelise"}),
])
def test_text_inside_an_uploaded_workflow_and_a_music_style_is_registered(fresh, path, body):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.transport import TypedTextMiddleware

    app = FastAPI()
    @app.post(path)
    def take(body: dict):
        return {}

    app.add_middleware(TypedTextMiddleware)
    TestClient(app).post(path, json=body)
    assert fresh.clean("Annelise") == REMOVED


@pytest.mark.parametrize("path", ["/api/gui-error", "/api/bug-report"])
def test_a_reported_error_is_not_taken_for_typed_text(fresh, path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.transport import TypedTextMiddleware

    app = FastAPI()

    @app.post(path)
    def take(body: dict):
        return {}

    app.add_middleware(TypedTextMiddleware)
    TestClient(app).post(path, json={"message": "Harvestine"})
    assert fresh.clean("Harvestine") == "Harvestine"


def test_a_body_nested_too_deeply_reaches_its_route(fresh):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.inference.app_assembly.transport import TypedTextMiddleware

    app = FastAPI()

    @app.post("/v1/anything")
    async def take(request: Request):
        return {"bytes": len(await request.body())}

    app.add_middleware(TypedTextMiddleware)
    body = "[" * 100_000 + "]" * 100_000
    response = TestClient(app).post("/v1/anything", content=body,
                                    headers={"content-type": "application/json"})
    assert response.json() == {"bytes": 200_000}


SERVER_ERROR = "quorvat tensor slurry overflowed while the decoder was warming"


def _attached_lines(*contents, error=False):
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": text}}]})
             for text in contents]
    if error:
        lines.append("data: " + json.dumps(
            {"choices": [{"delta": {}, "finish_reason": "error"}]}))
    return lines + ["data: [DONE]"]


def _attached_http_engine(monkeypatch, lines):
    from localm.inference.http_engine import HttpEngine

    resp = MagicMock(status_code=200, headers={})
    resp.iter_lines = lambda decode_unicode=False: iter(lines)
    monkeypatch.setattr("requests.post", lambda *a, **k: resp)
    return HttpEngine("http://127.0.0.1:9/v1", model="m")


def _attached_coder(monkeypatch, lines):
    from localm.plugins.coder.backends.http import HTTPBackend

    resp = MagicMock(status_code=200, ok=True, headers={})
    resp.iter_lines.return_value = [line.encode() for line in lines]
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    monkeypatch.setattr("localm.plugins.coder.backends.http._post_with_retry",
                        lambda *a, **k: resp)
    return HTTPBackend("http://127.0.0.1:9/v1", "m")


@pytest.mark.parametrize("attached", [_attached_http_engine, _attached_coder])
def test_a_chat_with_a_running_server_registers_its_text(fresh, monkeypatch, attached):
    client = attached(monkeypatch, _attached_lines("Harves", "tine"))
    assert "".join(client.chat_stream(
        [{"role": "user", "content": "Passportine"}])) == "Harvestine"
    assert fresh.clean("KeyError: Passportine Harvestine") == (
        f"KeyError: {REMOVED} {REMOVED}")


@pytest.mark.parametrize("attached", [_attached_http_engine, _attached_coder])
def test_the_servers_error_in_a_reply_is_not_taken_for_model_text(
        fresh, monkeypatch, attached):
    client = attached(monkeypatch,
                      _attached_lines("Harvestine", SERVER_ERROR, error=True))
    with pytest.raises(RuntimeError) as failure:
        list(client.chat_stream([{"role": "user", "content": "Passportine"}]))
    assert fresh.clean(str(failure.value)) == f"server error: {SERVER_ERROR}"
    assert fresh.clean("Passportine Harvestine") == f"{REMOVED} {REMOVED}"


@pytest.mark.parametrize("finish, content, kept", [
    ("stop", "Harvestine", False), ("error", SERVER_ERROR, True)])
def test_a_coder_call_without_a_stream_registers_its_text(
        fresh, monkeypatch, finish, content, kept):
    from localm.plugins.coder.backends.http import HTTPBackend

    resp = MagicMock(status_code=200, ok=True, headers={})
    resp.json.return_value = {"choices": [
        {"message": {"content": content}, "finish_reason": finish}]}
    resp.content = json.dumps(resp.json.return_value).encode()
    resp.text = resp.content.decode()
    monkeypatch.setattr("localm.plugins.coder.backends.http._post_with_retry",
                        lambda *a, **k: resp)
    backend = HTTPBackend("http://127.0.0.1:9/v1", "m")
    assert backend.chat([{"role": "user", "content": "Passportine"}]) == content
    assert fresh.clean("Passportine") == REMOVED
    assert (fresh.clean(content) == content) is kept
