# SPDX-License-Identifier: AGPL-3.0-or-later
"""The linters whose settings the coder looks for, in the order they run."""

from .spec import Linter

LINTERS = (
    Linter("ruff", "python", ("ruff.toml", ".ruff.toml"), sections={"pyproject.toml": "tool.ruff"}),
    Linter("flake8", "python", (".flake8",), sections={"setup.cfg": "flake8", "tox.ini": "flake8"}),
    Linter("basedpyright", "python", ("basedpyrightconfig.json",),
           sections={"pyproject.toml": "tool.basedpyright"}),
    Linter("pyright", "python", ("pyrightconfig.json",), sections={"pyproject.toml": "tool.pyright"}),
    Linter("eslint", "js",
           (*(f"eslint.config.{e}" for e in ("js", "mjs", "cjs", "ts", "mts", "cts")),
            *(f".eslintrc{e}" for e in ("", ".js", ".cjs", ".json", ".yml", ".yaml"))),
           keys={"package.json": "eslintConfig"}),
)
