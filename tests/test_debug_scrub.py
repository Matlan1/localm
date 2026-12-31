# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for internal-marker scrubbing and the debug log module."""

import ast
import logging
import os
from pathlib import Path

import pytest

from localm import debuglog
from localm.inference.backends.llamacpp.llama import (
    _filtered_stream,
    _scrub_stream,
    _utf8_pieces,
)


def _scrub(pieces):
    return "".join(_scrub_stream(iter(pieces)))


class TestUtf8PieceReassembly:
    """A multibyte character whose UTF-8 bytes straddle two tokens must be
    reassembled, not decoded into U+FFFD replacement characters mid-word."""

    def test_two_byte_char_split_across_tokens(self):
        # 'cafe<acute>' -> b'caf\xc3\xa9'; the e-acute is split between tokens.
        out = "".join(_utf8_pieces(iter([b"caf\xc3", b"\xa9", b"!"])))
        assert out == "café!"
        assert "�" not in out

    def test_three_byte_cjk_split_every_boundary(self):
        # '<CJK zhong>' = b'\xe4\xb8\xad' fed one byte per token.
        out = "".join(_utf8_pieces(iter([b"\xe4", b"\xb8", b"\xad"])))
        assert out == "中"
        assert "�" not in out

    def test_four_byte_emoji_split_every_boundary(self):
        # grinning-face emoji = b'\xf0\x9f\x98\x80' across four tokens.
        out = "".join(_utf8_pieces(iter([b"\xf0", b"\x9f", b"\x98", b"\x80"])))
        assert out == "\U0001f600"
        assert "�" not in out

    def test_truncated_tail_surfaces_as_replacement(self):
        # A genuinely incomplete trailing sequence (output cut off) must surface
        # as U+FFFD on the final flush, not be silently dropped.
        out = "".join(_utf8_pieces(iter([b"hi", b"\xe4\xb8"])))
        assert out == "hi�"

    def test_ascii_passes_through_unchanged(self):
        out = "".join(_utf8_pieces(iter([b"Hello, ", b"world", b"!"])))
        assert out == "Hello, world!"

    def test_old_per_token_decode_would_have_mangled_this(self):
        # Decoding each token's bytes in isolation produces replacement chars
        # at the split.
        per_token = "".join(b.decode("utf-8", errors="replace")
                            for b in [b"caf\xc3", b"\xa9"])
        assert "�" in per_token                  # the per-token result
        fixed = "".join(_utf8_pieces(iter([b"caf\xc3", b"\xa9"])))
        assert "�" not in fixed and fixed == "café"

    def test_feeds_cleanly_into_scrub_and_stop_filter(self):
        # The reassembled text stream still flows through the stop-string filter
        # and marker scrub (which operate on str) without corruption.
        pieces = _utf8_pieces(iter([b"caf\xc3", b"\xa9 <unused2> ", b"\xe4\xb8\xad"]))
        out = "".join(_scrub_stream(_filtered_stream(pieces)))
        assert out == "café  中"
        assert "�" not in out


class TestMarkerScrub:
    def test_harmony_channel_tags_become_think(self):
        text = ("<|channel|>analysis<|message|>Reasoning here."
                "<|channel|>final<|message|>The answer.")
        assert _scrub([text]) == "<think>\nReasoning here.\n</think>\nThe answer."

    def test_mangled_channel_tags_become_think(self):
        text = "<|channel>thought\nhmm<channel|>Good morning! How can I help?"
        assert _scrub([text]) == \
            "<think>\nhmm\n</think>\nGood morning! How can I help?"

    def test_gemma4_dialect_scrubbed(self):
        text = ('<|turn>model\nHe said <|"|>hi<|"|>.<turn|>')
        assert _scrub([text]) == 'He said "hi".'

    def test_gemma4_think_token_removed(self):
        assert _scrub(["<|think|>\nrest"]) == "\nrest"

    def test_gemma4_turn_marker_straddling_pieces(self):
        # '<|turn>' arrives as its own token; the role must not leak
        pieces = ["<|turn>", "model", "\nAnswer text long enough to flush "
                  "the holding buffer entirely, with room to spare."]
        out = _scrub(pieces)
        assert out.lstrip().startswith("Answer text")

    def test_unused_tokens_removed(self):
        assert _scrub(["before <unused2> after"]) == "before  after"

    def test_truncated_unused_token_at_stream_end(self):
        # A stream ending mid-token: "<unused2" with no closing ">"
        assert _scrub(["text then <unused2"]) == "text then "

    def test_marker_straddling_chunks(self):
        pieces = ["safe text <|chan", "nel|>thought", " more text"]
        assert _scrub(pieces) == "safe text <think>\n more text"

    def test_repeated_markers_all_normalised(self):
        pieces = ["<|channel>thought\n<channel|>"] * 5 + ["hello"]
        out = _scrub(pieces)
        assert "<|channel" not in out and "<channel|" not in out
        assert out.endswith("hello")

    def test_plain_text_untouched(self):
        text = "The square root: $\\sqrt{2}$ is about 1.414 < 2 and a | pipe."
        assert _scrub([text]) == text

    def test_html_like_text_untouched(self):
        text = "use <div> and <span> tags, x < y, a <= b"
        assert _scrub([text]) == text


class TestDebugLog:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LOCALM_DEBUG", "")   # debug off; teardown restores the old value
        monkeypatch.setattr(debuglog, "logs_dir", lambda: tmp_path / "logs")
        saved = list(debuglog.logger.handlers)
        # A ring buffer installed by a test is removed below, so its global goes back too.
        monkeypatch.setattr(debuglog, "_ring_handler", debuglog._ring_handler)
        yield
        for h in debuglog.logger.handlers[:]:
            if h not in saved:
                h.close()
                debuglog.logger.removeHandler(h)

    def test_disabled_by_default(self):
        assert debuglog.debug_enabled() is False
        assert debuglog.log_file_path() is None
        assert debuglog.native_stderr_target() is None

    def test_enable_creates_log_and_env(self):
        path = debuglog.enable_debug()
        assert path.is_file()
        assert debuglog.debug_enabled() is True
        assert debuglog.log_file_path() == path
        assert os.environ["LOCALM_DEBUG"] == str(path)
        debuglog.logger.debug("hello from test")
        for h in debuglog.logger.handlers:
            if isinstance(h, logging.FileHandler):
                h.flush()
        assert "hello from test" in path.read_text(encoding="utf-8")

    def test_attach_child_logging_survives_a_log_it_cannot_open(
            self, monkeypatch, tmp_path):
        missing = tmp_path / "gone" / "localm.log"
        monkeypatch.setenv("LOCALM_DEBUG", str(missing))
        seen = []
        recorder = logging.Handler()
        recorder.emit = seen.append
        saved_level = debuglog.logger.level
        monkeypatch.setattr(debuglog.logger, "handlers", [recorder])
        monkeypatch.setattr(debuglog, "_ring_handler", None)
        try:
            debuglog.attach_child_logging()
            debuglog.attach_child_logging()
            handlers = list(debuglog.logger.handlers)
            level = debuglog.logger.level
        finally:
            for h in debuglog.logger.handlers:
                if h is not recorder:
                    h.close()
            debuglog.logger.setLevel(saved_level)
        assert not any(isinstance(h, logging.FileHandler) for h in handlers)
        assert any(isinstance(h, logging.StreamHandler)
                   and not isinstance(h, logging.FileHandler) for h in handlers), handlers
        assert debuglog._ring_handler is not None and debuglog._ring_handler in handlers
        assert level == logging.DEBUG
        warnings = [r for r in seen if r.levelno == logging.WARNING]
        assert len(warnings) == 1, [r.getMessage() for r in warnings]
        assert str(missing) in warnings[0].getMessage()

    def test_enable_is_idempotent(self):
        first = debuglog.enable_debug()
        second = debuglog.enable_debug()
        assert first == second

    def test_native_stderr_target_appends_to_log(self):
        path = debuglog.enable_debug()
        fd = debuglog.native_stderr_target()
        assert fd is not None
        os.write(fd, b"GGML_ABORT: simulated native crash\n")
        os.close(fd)
        assert "simulated native crash" in path.read_text(encoding="utf-8")

    def test_debug_mode_scrubs_output_and_logs_raw(self, tmp_path, monkeypatch):
        """_decode_stream always scrubs; debug mode logs the raw text in log/full
        mode, but NEVER in privacy mode (chat content is not persisted there)."""
        import logging as _logging
        from tests._bare_llama import make_bare_llama

        def _flush():
            for h in debuglog.logger.handlers:
                if isinstance(h, _logging.FileHandler):
                    h.flush()

        llm = make_bare_llama()
        # _decode_stream decodes raw token BYTES through one UTF-8-safe stream,
        # so the tokenizer mock yields bytes, not str.
        llm._tokenizer.token_to_piece_bytes.side_effect = \
            lambda t: {1: b"<|channel|>", 2: b"thought", 3: b" hi"}[t]
        try:
            normal = "".join(llm._decode_stream(iter([1, 2, 3])))
            assert normal == "<think>\n hi"        # normalised in normal mode

            path = debuglog.enable_debug()
            # log mode: the raw, unscrubbed output IS captured in the debug log.
            monkeypatch.setenv("LOCALM_MODE", "log")
            debug = "".join(llm._decode_stream(iter([1, 2, 3])))
            assert debug == normal                 # scrubbed in debug mode too
            _flush()
            assert "<|channel|>thought hi" in path.read_text(encoding="utf-8")

            # privacy mode: a decode's raw content must NOT reach the debug log,
            # even though the log file is open.
            llm._tokenizer.token_to_piece_bytes.side_effect = \
                lambda t: {1: b"<|channel|>", 2: b"SECRETWORD", 3: b" x"}[t]
            monkeypatch.setenv("LOCALM_MODE", "privacy")
            "".join(llm._decode_stream(iter([1, 2, 3])))
            _flush()
            assert "SECRETWORD" not in path.read_text(encoding="utf-8")
        finally:
            llm._tokenizer = None


class TestHarmonyStopStrings:
    """A gpt-oss reply ends its analysis message with "<|end|>" and continues
    with the final channel, so "<|end|>" must not stop it there."""

    RAW = ("<|channel|>analysis<|message|>We need 17*23=391.<|end|>"
           "<|start|>assistant<|channel|>final<|message|>391")

    class _Tok:
        def __init__(self, eog_texts, single=True, fail=False):
            self.eog_texts, self.single, self.fail = eog_texts, single, fail
            self.ids = {}

        def encode(self, text, add_bos=True):
            if self.fail:
                raise RuntimeError("no vocab")
            ident = self.ids.setdefault(text, len(self.ids) + 100)
            return [ident] if self.single else [ident, ident + 1]

        def is_eog(self, token):
            return any(self.ids.get(t) == token for t in self.eog_texts)

    def test_a_harmony_vocabulary_drops_end_from_the_stop_strings(self):
        from localm.inference.backends.llamacpp.llama import _STOP_STRINGS, model_stop_strings
        stops = model_stop_strings(self._Tok(("<|return|>", "<|call|>")))
        assert stops == _STOP_STRINGS - {"<|end|>"}

    @pytest.mark.parametrize("tok_kw", [
        {"eog_texts": ("<|return|>",)}, {"eog_texts": (), "single": False},
        {"eog_texts": ("<|return|>", "<|call|>"), "fail": True}])
    def test_other_vocabularies_keep_end_as_a_stop_string(self, tok_kw):
        from localm.inference.backends.llamacpp.llama import _STOP_STRINGS, model_stop_strings
        assert model_stop_strings(self._Tok(**tok_kw)) == _STOP_STRINGS

    def test_a_harmony_reply_reaches_its_final_channel(self):
        from localm.inference.backends.llamacpp.llama import _STOP_STRINGS
        pieces = [self.RAW[i:i + 3] for i in range(0, len(self.RAW), 3)]
        out = "".join(_scrub_stream(_filtered_stream(iter(pieces),
                                                     _STOP_STRINGS - {"<|end|>"})))
        assert out == "<think>\nWe need 17*23=391.\n</think>\n391"

    def test_end_still_stops_a_reply_by_default(self):
        assert "".join(_filtered_stream(iter(["Hi.<|end|>more"]))) == "Hi."


def _call_name(call) -> str:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _clears_localm_debug_with_delenv(tree) -> list[int]:
    """Lines of ``delenv("LOCALM_DEBUG", ...)`` calls in a module that turns debug mode on."""
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    if not any(_call_name(c) in ("enable_debug", "honor_env_debug") for c in calls):
        return []
    return [c.lineno for c in calls
            if _call_name(c) == "delenv" and c.args
            and isinstance(c.args[0], ast.Constant) and c.args[0].value == "LOCALM_DEBUG"]


def test_the_delenv_sentinel_flags_a_module_that_enables_debug():
    leaky = ("def t(monkeypatch):\n"
             "    monkeypatch.delenv('LOCALM_DEBUG', raising=False)\n"
             "    debuglog.enable_debug()\n")
    scoped = leaky.replace("delenv('LOCALM_DEBUG', raising=False)", "setenv('LOCALM_DEBUG', '')")
    assert _clears_localm_debug_with_delenv(ast.parse(leaky)) == [2]
    assert _clears_localm_debug_with_delenv(ast.parse(scoped)) == []


def test_no_module_that_enables_debug_clears_localm_debug_with_delenv():
    """monkeypatch.delenv on an absent variable records nothing, so the value
    enable_debug() writes into os.environ outlives the test. A module that turns
    debug mode on sets LOCALM_DEBUG with monkeypatch.setenv instead."""
    tests_dir = Path(__file__).parent
    offenders = []
    for path in sorted(tests_dir.rglob("*.py")):
        for line in _clears_localm_debug_with_delenv(ast.parse(path.read_text(encoding="utf-8"))):
            offenders.append(f"{path.relative_to(tests_dir).as_posix()}:{line}")
    assert offenders == [], (
        "use monkeypatch.setenv(\"LOCALM_DEBUG\", \"\") so teardown restores it: "
        f"{offenders}")
