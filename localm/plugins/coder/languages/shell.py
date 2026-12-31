# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell scripts: sh, bash and bats."""

from .spec import Language, left_out

_ENDINGS = (".sh", ".bash", ".bats")
_NAME = r"[A-Za-z_][\w:.-]*"

SHELL = Language(
    name="shell", shown="Shell", endings=_ENDINGS, aliases=("sh", "bash"), beside=5,
    started_by={"sh": ".sh", "dash": ".sh", "ksh": ".sh", "bash": ".bash", "bats": ".bats"},
    not_in=left_out(_ENDINGS, "syntax", "cut_off", "reminded"),
    grammar="bash", grammars={".bats": ""},
    outline=(("function", rf"^(\s*)function\s+({_NAME})"),
             ("function", rf"^(\s*)({_NAME})\s*\(\)\s*\{{?"),
             ("test", r"""^(\s*)@test\s+["']([^"']+)["']""")),
    test_tools=("bats",), test_family="shell", test_files=r"\.bats$", tests_in="*.bats",
    asserts=r"^\s*(?:\[{1,2}\s|test\s|(?:assert|refute)(?:_\w+)?\b)|\brun\s+(?:!|-\d)",
    switches_off=r"^\s*skip\b",
    without={"lexer": "the cut-off check has a scanner of its own for shell",
             "project_files": "scripts have none", "version_program": "a script names its shell in its first line"},
)

LANGUAGES = (SHELL,)
