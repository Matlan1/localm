# SPDX-License-Identifier: AGPL-3.0-or-later
"""A refused change to a Python file says what is wrong with it.

edit_file, edit_files, patch_file and write_file each refuse a change that would
leave the file with a syntax error. The advice in the refusal follows the error:
indentation advice for an indentation error, closing advice for an unclosed
bracket or string, and for any other error the line it is on and, where the cure
is certain, the cure, with nothing about indentation or brackets.
"""

import pytest

from localm.plugins.coder.tools.files import (
    _refusal_advice,
    _write_refusal,
    tool_edit_file,
    tool_edit_files,
    tool_patch_file,
    tool_write_file,
)

SRC = "def greet(name):\n    a = 1\n    return name\n"
# The line a model sent three times, verbatim.
GEMMA = "def greet(greeting: str = 'Hello', name: str) -> str:"

INDENT_NEW = "    a = 1\n        b = 2"
CLOSING_NEW = "    a = (1"


def _file(tmp_path):
    f = tmp_path / "g.py"
    f.write_text(SRC)
    return f


def _refused(result):
    assert not result.ok
    return result.output


def _edit_file(tmp_path, new, old="    a = 1"):
    _file(tmp_path)
    return _refused(tool_edit_file(tmp_path, "g.py", old, new))


def _edit_files(tmp_path, new, old="    a = 1"):
    _file(tmp_path)
    return _refused(tool_edit_files(
        tmp_path, [{"path": "g.py", "old": old, "new": new}]))


def _patch_file(tmp_path, kind):
    _file(tmp_path)
    if kind == "indent":
        diff = ("--- a/g.py\n+++ b/g.py\n@@ -1,3 +1,4 @@\n def greet(name):\n"
                "     a = 1\n+        b = 2\n     return name\n")
    elif kind == "closing":
        diff = ("--- a/g.py\n+++ b/g.py\n@@ -1,3 +1,3 @@\n def greet(name):\n"
                "-    a = 1\n+    a = (1\n     return name\n")
    else:
        diff = ("--- a/g.py\n+++ b/g.py\n@@ -1,3 +1,3 @@\n-def greet(name):\n"
                f"+{GEMMA}\n     a = 1\n     return name\n")
    return _refused(tool_patch_file(tmp_path, "g.py", diff))


INDENT_ADVICE = "indentation of"
CLOSING_ADVICE = "every bracket, brace and string you open is closed"
JSON_ESCAPING = "double quote must be written as"


def _only_indentation(out):
    assert INDENT_ADVICE in out
    assert "bracket" not in out
    assert JSON_ESCAPING not in out


def _only_closing(out):
    assert CLOSING_ADVICE in out
    assert "indentation" not in out


def _only_the_error(out):
    assert "The error is on line 1" in out
    assert GEMMA in out
    assert "put the parameters without a default before those with one" in out.lower()
    assert "e.g. `def f(a, b=1)`" in out
    assert "indentation" not in out
    assert "bracket" not in out
    assert JSON_ESCAPING not in out


class TestEditFile:
    def test_indentation_error(self, tmp_path):
        out = _edit_file(tmp_path, INDENT_NEW)
        _only_indentation(out)
        assert "The edited region would have read as below; this text is NOT in the file:" in out

    def test_unclosed_bracket(self, tmp_path):
        out = _edit_file(tmp_path, CLOSING_NEW)
        _only_closing(out)
        assert "The edited region would have read as below; this text is NOT in the file:" in out

    def test_other_error_the_gemma_line(self, tmp_path):
        out = _edit_file(tmp_path, GEMMA, old="def greet(name):")
        _only_the_error(out)
        assert "The edited region would have read as below; this text is NOT in the file:" in out
        assert "spans several lines" not in out


class TestEditFiles:
    def test_indentation_error(self, tmp_path):
        _only_indentation(_edit_files(tmp_path, INDENT_NEW))

    def test_unclosed_bracket(self, tmp_path):
        _only_closing(_edit_files(tmp_path, CLOSING_NEW))

    def test_other_error_the_gemma_line(self, tmp_path):
        _only_the_error(_edit_files(tmp_path, GEMMA, old="def greet(name):"))


class TestPatchFile:
    def test_indentation_error(self, tmp_path):
        _only_indentation(_patch_file(tmp_path, "indent"))

    def test_unclosed_bracket(self, tmp_path):
        _only_closing(_patch_file(tmp_path, "closing"))

    def test_other_error_the_gemma_line(self, tmp_path):
        _only_the_error(_patch_file(tmp_path, "other"))


class TestWriteFile:
    def test_indentation_error(self, tmp_path):
        out = _refused(tool_write_file(tmp_path, "n.py", "def f():"))
        _only_indentation(out)
        assert "Send the whole file again" in out

    def test_unclosed_bracket_explains_json_escaping(self, tmp_path):
        out = _refused(tool_write_file(tmp_path, "n.py", "x = (1"))
        assert JSON_ESCAPING in out
        assert "stopped early" in out
        assert "indentation" not in out

    def test_other_error_has_no_early_stop_advice(self):
        # A whole-file write refuses only an end-of-input error, so the other
        # classes reach the message through the helper.
        reason = ("Python syntax error: parameter without a default follows "
                  "parameter with a default (n.py, line 1)")
        out = _write_refusal("n.py", False, reason, GEMMA + "\n")
        assert "The error is on line 1" in out
        assert "stopped early" not in out
        assert JSON_ESCAPING not in out
        assert "Send the whole file again" in out


class TestRefusalAdvice:
    @pytest.mark.parametrize("message", [
        "unexpected indent", "expected an indented block after 'if' statement on line 1",
        "unindent does not match any outer indentation level",
        "inconsistent use of tabs and spaces in indentation"])
    def test_indentation_messages(self, message):
        reason = f"Python syntax error: {message} (x.py, line 2)"
        advice = _refusal_advice(reason, "a\nb\n", "edit")
        assert "indentation" in advice and "bracket" not in advice

    @pytest.mark.parametrize("message", [
        "'(' was never closed", "unterminated string literal (detected at line 1)",
        "unexpected EOF while parsing"])
    def test_closing_messages(self, message):
        reason = f"Python syntax error: {message} (x.py, line 1)"
        advice = _refusal_advice(reason, "a\n", "edit")
        assert "bracket" in advice and "indentation" not in advice

    def test_cut_off_ending_is_a_closing_error(self):
        advice = _refusal_advice("cut-off ending (an open string)", "x\n", "patch")
        assert "bracket" in advice and "indentation" not in advice

    def test_unknown_error_names_its_line_without_boilerplate(self):
        advice = _refusal_advice("Python syntax error: invalid syntax (x.py, line 2)",
                                 "a = 1\nb = = 2\n", "edit")
        assert "line 2: `b = = 2`" in advice
        assert "indentation" not in advice and "bracket" not in advice

    def test_positional_after_keyword(self):
        advice = _refusal_advice(
            "Python syntax error: positional argument follows keyword argument "
            "(x.py, line 1)", "f(x=1, 2)\n", "edit")
        assert "positional arguments before the keyword arguments" in advice
