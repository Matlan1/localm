# SPDX-License-Identifier: AGPL-3.0-or-later
"""Python."""

from .spec import IDENT, USES, Language, left_out

PYTHON = Language(
    name="python", shown="Python", endings=(".py", ".pyi"),
    aliases=("py", "python3", "python2"),
    not_in=left_out((".pyi",), *USES),
    grammar="python",
    project_files=("pyproject.toml", "setup.py", "setup.cfg"),
    helping_files=(".python-version", "requirements.txt"),
    version_program=(("--version",), r"Python\s+(\d+\.\d+(?:\.\d+)?)"),
    outline=(("class", rf"^(\s*)class\s+({IDENT})"),
             ("function", rf"^(\s*)(?:async\s+)?def\s+({IDENT})")),
    folders=("__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", "venv", ".venv",
             "env", ".env", ".tox", ".eggs", "*.egg-info"),
    test_family="python", test_tools=("python",),
    test_files=r"(?:^|/)(?:test_[^/]*|[^/]*_test)\.py$",
    no_code=r"(?:\"\"\"[\s\S]*?(?:\"\"\"|\Z)|'''[\s\S]*?(?:'''|\Z))",
    asserts=r"\bassert\w*\b|\bexpect\s*\(|\bpytest\.raises\b|\.should\b",
    switches_off=(r"@pytest\.mark\.(?:skip|skipif|xfail)\b|\bpytest\.(?:skip|xfail)\s*\(|\.skipTest\s*\("
                  r"|@(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)\b|^\s*if\s+(?:False|0|not\s+True)\s*:"),
    without={"lexer": "Python's own parser says where a text stops"},
)

LANGUAGES = (PYTHON,)
