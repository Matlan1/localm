# SPDX-License-Identifier: AGPL-3.0-or-later
"""No code of the coder writes a tool-call example of its own: every call the
model is shown comes from ``localm.inference.tool_formats``, so a session in
the model's native format is never taught json by one forgotten message."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import localm.plugins.coder as coder_pkg

_CODER = Path(coder_pkg.__file__).resolve().parent

# A string that writes a call: a json call object right after <tool_call>, or a
# native call head followed by a parameter.
_JSON_CALL_TEXT = re.compile(r'<tool_call>\s*\{\s*"name"')
_NATIVE_CALL_TEXT = re.compile(r"<function=\w+>\s*<parameter=")


def _docstring_nodes(tree: ast.AST) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                out.add(id(body[0].value))
    return out


def _is_call_object_dump(node: ast.AST) -> bool:
    """``json.dumps({"name": ..., "args"/"arguments": ...})``."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "dumps" and node.args
            and isinstance(node.args[0], ast.Dict)):
        return False
    keys = {k.value for k in node.args[0].keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return "name" in keys and bool(keys & {"args", "arguments", "parameters"})


def hardcoded_call_examples(root: Path) -> list[str]:
    """``file:line`` of every string literal (docstrings aside) under *root*
    that writes a tool call, and of every ``json.dumps`` of a call object."""
    hits: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docs = _docstring_nodes(tree)
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in docs
                    and (_JSON_CALL_TEXT.search(node.value)
                         or _NATIVE_CALL_TEXT.search(node.value))):
                hits.append(f"{rel}:{node.lineno}")
            elif _is_call_object_dump(node):
                hits.append(f"{rel}:{getattr(node, 'lineno', 0)}")
    return hits


def test_the_coder_writes_no_call_example_of_its_own():
    assert hardcoded_call_examples(_CODER) == []


def test_the_scan_finds_each_kind_of_hardcoded_example(tmp_path):
    (tmp_path / "a.py").write_text(
        'MSG = "write it as <tool_call>\\n{\\"name\\": \\"X\\", \\"args\\": {}}"\n',
        encoding="utf-8")
    (tmp_path / "b.py").write_text(
        "import json\n\n\ndef f(n, a):\n"
        "    return json.dumps({'name': n, 'args': a})\n", encoding="utf-8")
    (tmp_path / "c.py").write_text(
        "T = '<function=read_file>\\n<parameter=path>\\nx\\n</parameter>'\n",
        encoding="utf-8")
    (tmp_path / "d.py").write_text(
        '"""Docs may show <tool_call>\n{"name": "read_file"}."""\n'
        "OK = '<tool_call> tags'\n", encoding="utf-8")
    assert hardcoded_call_examples(tmp_path) == ["a.py:1", "b.py:5", "c.py:1"]
