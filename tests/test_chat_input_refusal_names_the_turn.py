# SPDX-License-Identifier: AGPL-3.0-or-later
"""A chat request whose text the model's pre-tokenizer refuses says WHERE the
refused text is: ``X-Localm-Refusal: input-latest`` when the newest user turn is
refused on its own (a client can leave that turn out and go on), ``input`` when
it is elsewhere (resending the same history is refused again)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm.inference.backends.base import PretokenizerUnsafeInputError
from localm.inference.http_server import create_app

_RUN = "a" * 100
_REFUSAL = ("This model's pre-tokenizer (gpt-oss) crashes on an unbroken run of "
            "more than 64 letters; this input has a run of 100.")


def _text(m) -> str:
    c = m.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def _engine():
    engine = MagicMock()
    engine.display_name = "test-model"
    engine.supports_images = False
    engine.can_be_multimodal = False
    engine.supports_grammar = True
    engine.last_finish_reason = "stop"
    engine.count_tokens.return_value = 2
    engine.context_capacity.return_value = None
    type(engine).loaded = property(lambda self: True)

    def count(messages):
        if any(_RUN in _text(m) for m in messages):
            raise PretokenizerUnsafeInputError(_REFUSAL)
        return 3
    engine.count_messages_tokens.side_effect = count
    engine.chat_stream.side_effect = lambda messages, **kw: iter(["ok"])
    return engine


def _refusal(messages, *, stream):
    with TestClient(create_app(_engine())) as client:
        r = client.post("/v1/chat/completions",
                        json={"model": "test-model", "messages": messages,
                              "stream": stream})
    if r.status_code == 400:
        assert "pre-tokenizer" in r.json()["detail"]
        return r.headers.get("X-Localm-Refusal")
    errors = [json.loads(line[6:]).get("localm_error")
              for line in r.text.splitlines()
              if line.startswith("data: {")]
    errors = [e for e in errors if e]
    assert errors, f"no refusal in the reply: {r.status_code} {r.text[:300]}"
    assert errors[-1]["status"] == 400 and "pre-tokenizer" in errors[-1]["detail"]
    return errors[-1].get("refusal")


@pytest.mark.parametrize("stream", [False, True])
def test_the_newest_turn_refused_is_named_latest(stream):
    messages = [{"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": _RUN}]
    assert _refusal(messages, stream=stream) == "input-latest"


@pytest.mark.parametrize("stream", [False, True])
def test_an_attachment_row_of_the_newest_turn_counts_as_latest(stream):
    messages = [{"role": "user", "content": "document: " + _RUN},
                {"role": "user", "content": "summarise it"}]
    assert _refusal(messages, stream=stream) == "input-latest"


@pytest.mark.parametrize("stream", [False, True])
def test_refused_text_earlier_in_the_chat_is_not_named_latest(stream):
    messages = [{"role": "user", "content": "say it"},
                {"role": "assistant", "content": _RUN},
                {"role": "user", "content": "hi"}]
    assert _refusal(messages, stream=stream) == "input"
