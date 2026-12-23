"""What a bug report and the debug log may hold: no typed text, every technical line."""

import hashlib
import logging
import os
import sys

import pytest

from localm.media.sdcpp import _child, pins

# The digest of the release tag whose LOG_ calls _LIBRARY_LINES copies.
_READ_TAG_DIGEST = "0d9e17113b616676"
SHORT = "Zqx"
LONG = "Zqx vandermeulen harvest"

# The lines the pinned stable-diffusion.cpp writes a prompt into, "{p}" standing for
# prompt text and "{w}" for one word of it.
_LIBRARY_LINES = [
    'split prompt "{p}" to 3 tokens ["{w}</w>", "x</w>"]',
    'split prompt "{p}" to tokens ["{w}", "x"]',
    "parse '{p}' to [['{w}', 1], ['x', 1.1]]",
    "parse '{p}\n{w}' to [['{w}', 1]]",
    "embedding '{w}' failed",
    "embedding '{w}' applied: 2 token(s), custom embeddings: 1",
    "embedding already read in: {w}",
    "embedding '{w}' has no usable tensor",
    "embedding '{w}' has fewer rows for text model 1, zero-padding",
    "Executing DGL program:\nlet text = \"{p}\";\nencode(text)",
]


def test_the_pinned_image_library_is_the_one_whose_log_lines_were_read():
    assert hashlib.sha256(pins.TAG.encode()).hexdigest()[:16] == _READ_TAG_DIGEST, (
        "the image library moved: read its LOG_ calls for prompt text again and "
        "update _child._redacted and _LIBRARY_LINES")


@pytest.mark.parametrize("prompt", [SHORT, LONG])
@pytest.mark.parametrize("line", _LIBRARY_LINES)
def test_no_library_line_keeps_a_prompt_word(monkeypatch, line, prompt):
    monkeypatch.setattr(_child._State, "redact", (prompt,) if len(prompt) >= 4 else ())
    monkeypatch.setattr(_child._State, "paths", ())
    msg = "x.cpp:12  - " + line.format(p=prompt, w="Zqx")
    out = _child._redacted(msg)
    assert "Zqx" not in out, out
    assert out.startswith("x.cpp:12  - ")


def test_the_token_count_of_a_split_prompt_line_stays():
    out = _child._redacted('split prompt "Zqx" to 3 tokens ["Zqx</w>"]')
    assert out == 'split prompt "<prompt>" to 3 tokens'


@pytest.mark.skipif(sys.platform != "win32", reason="Windows handle access rights")
@pytest.mark.parametrize("how", ["open_log_append", "native_stderr_target"])
def test_a_write_to_the_debug_log_lands_at_the_end_whatever_the_position(
        tmp_path, monkeypatch, how):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    from localm import debuglog

    log = tmp_path / "debug.log"
    log.write_bytes(b"first line\n")
    if how == "open_log_append":
        fd = debuglog.open_log_append(log)
    else:
        monkeypatch.setattr(debuglog, "log_file_path", lambda: log)
        fd = debuglog.native_stderr_target()
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(fd))
        kernel32.SetFilePointer(handle, 0, None, 0)
        written = wintypes.DWORD()
        assert kernel32.WriteFile(handle, b"second\n", 7, ctypes.byref(written), None)
    finally:
        os.close(fd)
    assert log.read_bytes() == b"first line\nsecond\n"


def test_the_debug_log_stream_appends(tmp_path):
    from localm import debuglog

    log = tmp_path / "debug.log"
    log.write_bytes(b"first\n")
    with debuglog.open_log_stream(log) as stream:
        stream.write("caf\u00e9 \udcff\n")
        stream.flush()
    assert log.read_text(encoding="utf-8").splitlines() == ["first", "caf\u00e9 \\udcff"]


_TOKEN_LINES = [
    "print_info: BOS token             = 128000 '<|begin_of_text|>'",
    "print_info: EOS token             = 128009 '<|eot_id|>'",
    "print_info: FIM PRE token         = 151659 '<|fim_prefix|>'",
    "2026-12-22 10:00:00,000 DEBUG   localm: print_info: LF token = 198 '\u010a'",
]


@pytest.mark.parametrize("line", _TOKEN_LINES)
def test_a_model_token_number_stays_in_a_report(line):
    from localm.bugreport.scrub import _scrub_secrets

    assert _scrub_secrets(line) == line


@pytest.mark.parametrize("line, secret", [
    ("token = 128000 'x'", "128000"),
    ("print_info: BOS token = 128000", "128000"),
    ("print_info: my token = 128000 'x'", "128000"),
    ("api_key=4471 'x'", "4471"),
    ("print_info: BOS secret = 4471 'x'", "4471"),
    ("print_info: BOS token = s3cr3t 'x'", "s3cr3t"),
])
def test_a_number_after_token_elsewhere_is_still_redacted(line, secret):
    from localm.bugreport.scrub import _scrub_secrets

    assert secret not in _scrub_secrets(line)


def test_the_standalone_python_reporter_scrubs_token_lines_the_same_way():
    import importlib.util
    from pathlib import Path

    from localm.bugreport.scrub import _scrub_secrets

    path = Path(__file__).resolve().parents[1] / "scripts" / "report_issue.py"
    spec = importlib.util.spec_from_file_location("standalone_reporter", path)
    reporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reporter)
    for line in [*_TOKEN_LINES, "token = 128000 'x'", "api_key=4471 'x'"]:
        assert reporter.scrub(line) == _scrub_secrets(line)


# --- the whole traceback ---------------------------------------------------- #

def _deep_failure():
    """An exception raised 40 frames deep from another one, raised again."""
    ns: dict = {}
    src = "\n".join(f"def step_{i}():\n    step_{i + 1}()" for i in range(40))
    exec(src + "\ndef step_40():\n    raise KeyError('root cause of it all')", ns)  # noqa: S102
    try:
        try:
            ns["step_0"]()
        except KeyError as inner:
            raise RuntimeError("the outer failure") from inner
    except RuntimeError as exc:
        return exc


def test_error_detail_holds_every_frame_and_the_cause():
    from localm.bugreport.assembly import build_report

    report = build_report("it failed", error=_deep_failure())
    for i in range(41):
        assert f"in step_{i}" in report, i
    assert "root cause of it all" in report
    assert "the outer failure" in report
    assert "earlier frames trimmed" not in report


def test_a_failed_command_writes_its_traceback_to_the_debug_log(monkeypatch, caplog):
    from types import SimpleNamespace

    from localm import bugreport
    from localm.cli._core import _GracefulGroup

    monkeypatch.setattr(bugreport, "report_failure", lambda **kw: None)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        _GracefulGroup._report_failure(SimpleNamespace(invoked_subcommand="pull"),
                                        _deep_failure())
    with_traceback = [r for r in caplog.records if r.exc_info]
    assert with_traceback and str(with_traceback[0].exc_info[1]) == "the outer failure"


# --- the whole log ----------------------------------------------------------- #

def _big_log(home, pid, lines=40_000):
    d = home / "logs"
    d.mkdir(parents=True, exist_ok=True)
    body = ["2026-12-22 10:00:00,000 ERROR   localm: the first error of the run"]
    # Each line has its own wording, so the digest folds none of them.
    body += [f"2026-12-22 10:{1 + i % 58:02d}:00,000 DEBUG   localm: step "
             f"{''.join(chr(97 + int(d)) for d in str(i))} of the load took {i % 97} ms"
             for i in range(lines)]
    body += ["2026-12-22 11:00:00,000 ERROR   localm: the last error of the run"]
    (d / f"localm_2026-12-22_100000_{pid}.log").write_text("\n".join(body) + "\n",
                                                         encoding="utf-8")


def test_a_log_over_two_million_characters_keeps_its_first_and_last_error(tmp_path):
    from localm import bugreport

    _big_log(tmp_path, 222)
    assert (tmp_path / "logs" / "localm_2026-12-22_100000_222.log").stat().st_size > 2_000_000
    digest, reason = bugreport._recent_log_tail_result(tmp_path, pid=222)
    assert reason == ""
    assert "the first error of the run" in digest
    assert "the last error of the run" in digest


def test_a_long_log_goes_whole_as_a_file_and_the_issue_stays_short(tmp_path):
    from localm import bugreport
    from localm.bugreport import layout
    from localm.bugreport.assembly import build_sections

    _big_log(tmp_path, 222)
    digest, _ = bugreport._recent_log_tail_result(tmp_path, pid=222)
    sections = build_sections("it failed", context={"recent_log_tail": digest},
                              error=_deep_failure())
    body, files = layout.upload_parts(sections)
    assert layout.utf16_len(body) <= layout.ISSUE_CHARS
    log = b"".join(data for name, data in files if name.startswith("log")).decode("utf-8")
    assert "the first error of the run" in log
    assert "the last error of the run" in log
    assert log.strip() == digest.strip()


def test_a_small_log_is_in_the_report_as_it_is(tmp_path):
    from localm.bugreport.assembly import build_report

    tail = "\n".join(f"2026-12-22 10:00:00,000 DEBUG   localm: line {i}" for i in range(200))
    report = build_report("it failed", context={"recent_log_tail": tail})
    assert tail in report
