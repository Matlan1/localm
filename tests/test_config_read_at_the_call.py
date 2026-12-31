"""Outside a function, no localm module imports load_config or home_dir by name
or assigns one to a name of its own."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from localm import config

REPO = Path(__file__).resolve().parents[1]
NAMES = {"load_config", "home_dir"}


def _copied_at_import(source: str) -> list[int]:
    """The lines of *source* that import one of NAMES, or assign an attribute of
    that name, outside a function."""
    found: list[int] = []
    pending: list[ast.AST] = [ast.parse(source)]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        imported = isinstance(node, ast.ImportFrom) and any(a.name in NAMES for a in node.names)
        assigned = (isinstance(node, (ast.Assign, ast.AnnAssign))
                    and isinstance(node.value, ast.Attribute) and node.value.attr in NAMES)
        if imported or assigned:
            found.append(node.lineno)
        pending.extend(ast.iter_child_nodes(node))
    return sorted(found)


def test_no_config_function_is_copied_at_import():
    found = [f"{path.relative_to(REPO).as_posix()}:{line}"
             for path in sorted((REPO / "localm").rglob("*.py"))
             for line in _copied_at_import(path.read_text(encoding="utf-8"))]
    assert not found, found


@pytest.mark.parametrize("source, lines", [
    ("from localm.config import load_config\n", [1]),
    ("from ..config import HOME_DIR, home_dir as where\n", [1]),
    ("from localm.model_manager import load_config\n", [1]),
    ("try:\n    from .config import load_config\nexcept ImportError:\n    pass\n", [2]),
    ("class Reader:\n    from localm.config import home_dir\n", [2]),
    ("def read():\n    from localm.config import load_config\n    return load_config()\n", []),
    ("from localm import config as localm_config\n", []),
    ("from localm import config\nread = config.load_config\n", [2]),
    ("from localm import config\nhome: object = config.home_dir\n", [2]),
    ("from localm import config\nhome = config.home_dir()\n", []),
])
def test_the_scan_finds_an_import_that_runs_at_import_time(source, lines):
    assert _copied_at_import(source) == lines


def test_a_config_replaced_after_import_is_the_one_read(monkeypatch, tmp_path):
    from localm.media import managed_comfy
    monkeypatch.setattr(config, "home_dir", lambda: tmp_path)
    assert managed_comfy.managed_comfy_paths().root.parent == tmp_path
