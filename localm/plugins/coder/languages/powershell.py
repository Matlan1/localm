# SPDX-License-Identifier: AGPL-3.0-or-later
"""PowerShell."""

from .spec import Language, left_out

_ENDINGS = (".ps1", ".psm1", ".psd1")

POWERSHELL = Language(
    name="powershell", shown="PowerShell", endings=_ENDINGS, aliases=("pwsh", "ps1"), beside=5,
    started_by={"pwsh": ".ps1", "powershell": ".ps1"},
    not_in=left_out(_ENDINGS, "syntax", "cut_off", "reminded"),
    outline=(("function", r"^(\s*)(?i:function|filter)\s+(?:(?i:global|script|local|private):)?([A-Za-z_][\w-]*)"),
             ("class", r"^(\s*)(?i:class|enum)\s+([A-Za-z_]\w*)")),
    without={"grammar": "not known yet", "lexer": "not known yet", "project_files": "scripts have none",
             "version_program": "not asked yet", "test_tools": "not known yet"},
)

LANGUAGES = (POWERSHELL,)
