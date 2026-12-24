# SPDX-License-Identifier: AGPL-3.0-or-later
"""Python."""

from .spec import IDENT, USES, Language, left_out

PYTHON = Language(
    name="python", shown="Python", endings=(".py", ".pyi"),
    aliases=("py", "python3", "python2"),
    not_in=left_out((".pyi",), *(use for use in USES if use != "outline")),
    grammar="python",
    project_files=("pyproject.toml", "setup.py", "setup.cfg"),
    helping_files=(".python-version", "requirements.txt"),
    version_program=(("--version",), r"Python\s+(\d+\.\d+(?:\.\d+)?)"),
    outline=(("class", rf"^(\s*)class\s+({IDENT})"),
             ("function", rf"^(\s*)(?:async\s+)?def\s+({IDENT})")),
    definition_line=r"^\s*(?:async\s+)?(?:def|class)\s+\w",
    folders=("__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", "venv", ".venv",
             "env", ".env", ".tox", ".eggs", "*.egg-info"),
    test_family="python", test_tools=("python",),
    without={"lexer": "Python's own parser says where a text stops"},
)

LANGUAGES = (PYTHON,)
