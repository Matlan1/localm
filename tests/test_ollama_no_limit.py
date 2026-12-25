# SPDX-License-Identifier: AGPL-3.0-or-later
"""An Ollama request with ``num_predict`` -1 or -2 has no reply limit: the engine gets 0,
its value for unlimited, on every route, also after the hop to another LocaLM."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from localm import peer_routing
from localm.inference import ollama_protocol as P
from localm.inference.openai_compat import max_tokens_of
from localm.inference.protocol import ChatRequest, CompletionRequest
from tests.test_raw_completions import _app, _recording_engine, env  # noqa: F401 - a fixture

CASES = [(-1, 0), (-2, 0), (0, None), (None, None), (12, 12)]
ROUTES = [("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
          ("/api/generate", {"prompt": "hi"}),
          ("/api/generate", {"prompt": "hi", "raw": True})]


@pytest.mark.parametrize("num_predict,cap", CASES)
@pytest.mark.parametrize("path,body", ROUTES)
def test_the_engine_gets_the_limit_the_program_asked_for(env, path, body, num_predict, cap):  # noqa: F811
    engine = _recording_engine(reply="ok")
    with TestClient(_app(engine)) as c:
        r = c.post(path, json={"model": "test-model", "stream": False, **body,
                               "options": {"num_predict": num_predict}})
    assert r.status_code == 200, r.text
    assert engine.calls[0].get("max_tokens") == cap


@pytest.mark.parametrize("model,body", [
    (ChatRequest, {"messages": [{"role": "user", "content": "hi"}]}),
    (CompletionRequest, {"prompt": "hi"})])
def test_no_limit_survives_the_hop_to_another_localm(model, body):
    fields, _stop, _ignored = P.options_to_fields({"num_predict": -1})
    route = SimpleNamespace(peer_model="there", model="here")
    sent = peer_routing.forward_body(route, json.dumps({**body, **fields}).encode())
    assert max_tokens_of(model(**json.loads(sent))) == 0


def test_a_named_limit_beats_no_limit():
    req = ChatRequest(messages=[], no_reply_limit=True, max_completion_tokens=9)
    assert max_tokens_of(req) == 9
    assert max_tokens_of(ChatRequest(messages=[], max_tokens=0)) is None
