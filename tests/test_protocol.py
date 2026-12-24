# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for localm.inference.protocol - UsageInfo and ChatChunk/ChatResponse."""

import json
import unittest

from localm.inference.protocol import (
    UsageInfo, ChatChunk, ChatResponse, FullChoice, Message, STATUS_ARGS_BY_CODE,
    STATUS_CODE_BY_TEXT, StatusText, status_code_of,
    make_chunk_id,
)


class TestUsageInfo(unittest.TestCase):
    def test_defaults_are_zero(self):
        u = UsageInfo()
        self.assertEqual(u.prompt_tokens, 0)
        self.assertEqual(u.completion_tokens, 0)
        self.assertEqual(u.total_tokens, 0)

    def test_set_values(self):
        u = UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        self.assertEqual(u.prompt_tokens, 10)
        self.assertEqual(u.completion_tokens, 5)
        self.assertEqual(u.total_tokens, 15)

    def test_serialises_to_dict(self):
        u = UsageInfo(prompt_tokens=3, completion_tokens=7, total_tokens=10)
        d = u.model_dump()
        self.assertEqual(d["prompt_tokens"], 3)
        self.assertEqual(d["completion_tokens"], 7)
        self.assertEqual(d["total_tokens"], 10)


class TestChatChunkDone(unittest.TestCase):
    def test_done_without_usage(self):
        chunk = ChatChunk.done("localm", "id123", 0)
        self.assertIsNone(chunk.usage)
        self.assertEqual(chunk.choices[0].finish_reason, "stop")

    def test_done_with_usage(self):
        usage = UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        chunk = ChatChunk.done("localm", "id123", 0, usage=usage)
        self.assertIsNotNone(chunk.usage)
        self.assertEqual(chunk.usage.total_tokens, 15)

    def test_done_serialises_usage(self):
        usage = UsageInfo(prompt_tokens=8, completion_tokens=4, total_tokens=12)
        chunk = ChatChunk.done("localm", "id123", 0, usage=usage)
        payload = chunk.model_dump_json()
        self.assertIn('"total_tokens":12', payload.replace(" ", ""))

    def test_token_chunk_no_usage(self):
        chunk = ChatChunk.token("hello", "localm", "id123", 0)
        self.assertIsNone(chunk.usage)


class TestStatusChunk(unittest.TestCase):
    def test_known_status_text_carries_its_code(self):
        for text, code in STATUS_CODE_BY_TEXT.items():
            chunk = ChatChunk.status_chunk(text, "localm", "id123", 0)
            self.assertEqual(chunk.choices[0].delta.status, text)
            self.assertEqual(chunk.choices[0].delta.status_code, code)

    def test_unknown_status_text_has_no_code(self):
        chunk = ChatChunk.status_chunk("Doing something new...", "localm", "id123", 0)
        self.assertEqual(chunk.choices[0].delta.status, "Doing something new...")
        self.assertIsNone(chunk.choices[0].delta.status_code)

    def test_serialises_status_code_additively(self):
        chunk = ChatChunk.status_chunk("Processing prompt...", "localm", "id123", 0)
        delta = json.loads(chunk.model_dump_json())["choices"][0]["delta"]
        self.assertEqual(delta["status"], "Processing prompt...")
        self.assertEqual(delta["status_code"], "processing")

    def test_every_status_code_has_a_gui_label_in_every_catalog(self):
        import re
        from pathlib import Path
        static = (Path(__file__).resolve().parents[1]
                  / "localm" / "plugins" / "gui" / "static")
        en = (static / "app" / "i18n-en.js").read_text(encoding="utf-8")
        catalogs = {"en": set(re.findall(r'^\s*"(chat\.status\.[A-Za-z]+)":', en, re.M))}
        for path in sorted((static / "i18n").glob("*.json")):
            catalogs[path.stem] = {k for k in json.loads(path.read_text(encoding="utf-8"))
                                   if k.startswith("chat.status.")}
        for code in [*STATUS_CODE_BY_TEXT.values(), *STATUS_ARGS_BY_CODE]:
            key = "chat.status." + re.sub(r"_([a-z])", lambda m: m.group(1).upper(), code)
            for lang, keys in catalogs.items():
                self.assertIn(key, keys, f"{lang} has no label for status code {code!r}")

    def test_a_parameterised_status_label_names_every_arg_in_every_catalog(self):
        """``caps`` is not shown: the page fills ``needs`` from it."""
        import re
        from pathlib import Path
        static = (Path(__file__).resolve().parents[1]
                  / "localm" / "plugins" / "gui" / "static")
        en = (static / "app" / "i18n-en.js").read_text(encoding="utf-8")
        catalogs = {"en": dict(re.findall(r'^\s*"(chat\.status\.[A-Za-z]+)": "(.*)",$', en, re.M))}
        for path in sorted((static / "i18n").glob("*.json")):
            catalogs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        for code, names in STATUS_ARGS_BY_CODE.items():
            key = "chat.status." + re.sub(r"_([a-z])", lambda m: m.group(1).upper(), code)
            for lang, catalog in catalogs.items():
                self.assertEqual(set(re.findall(r"\{(\w+)\}", catalog[key])), set(names) - {"caps"},
                                 f"{lang} {key}")

    def test_a_status_text_carries_its_code_and_args(self):
        text = StatusText("Loading 'b' beside 'a'...", "loading_beside",
                          {"model": "b", "resident": "'a'"})
        chunk = ChatChunk.status_chunk(text, "localm", "id123", 0)
        delta = json.loads(chunk.model_dump_json())["choices"][0]["delta"]
        self.assertEqual(delta["status"], "Loading 'b' beside 'a'...")
        self.assertEqual(delta["status_code"], "loading_beside")
        self.assertEqual(delta["status_args"], {"model": "b", "resident": "'a'"})
        self.assertEqual(status_code_of(text), "loading_beside")

    def test_a_plain_status_carries_no_args(self):
        chunk = ChatChunk.status_chunk("Processing prompt...", "localm", "id123", 0)
        self.assertIsNone(chunk.choices[0].delta.status_args)

    def test_token_chunk_has_no_status_code(self):
        chunk = ChatChunk.token("hello", "localm", "id123", 0)
        self.assertIsNone(chunk.choices[0].delta.status_code)


class TestChatResponse(unittest.TestCase):
    def _make_response(self, usage=None):
        return ChatResponse(
            id=make_chunk_id(),
            created=0,
            model="localm",
            choices=[
                FullChoice(message=Message(role="assistant", content="hi"), finish_reason="stop")
            ],
            usage=usage,
        )

    def test_response_no_usage(self):
        resp = self._make_response()
        self.assertIsNone(resp.usage)

    def test_response_with_usage(self):
        usage = UsageInfo(prompt_tokens=20, completion_tokens=10, total_tokens=30)
        resp = self._make_response(usage=usage)
        self.assertEqual(resp.usage.total_tokens, 30)

    def test_response_serialises(self):
        usage = UsageInfo(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        resp = self._make_response(usage=usage)
        d = resp.model_dump()
        self.assertEqual(d["usage"]["total_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
