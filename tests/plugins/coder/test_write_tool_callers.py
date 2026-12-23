# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's write tools are called only from the tool registry and the
search/replace paths."""

from __future__ import annotations

import re
from pathlib import Path

from localm.plugins.coder.tools import files as files_module


def test_the_only_callers_of_the_write_tools_are_the_registry_and_the_search_replace_paths():
    root = Path(files_module.__file__).parents[3]
    names = re.compile(r"\btool_(write_file|edit_file|edit_files|patch_file|search_replace"
                       r"|edit_notebook_cell)\b")
    allowed = {"plugins/coder/tools/files.py", "plugins/coder/tools/registry.py",
               "plugins/coder/tools/__init__.py", "plugins/coder/agent/execution.py",
               "plugins/coder/diffutil.py"}
    found = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
             if names.search(p.read_text(encoding="utf-8"))}
    assert found == allowed
