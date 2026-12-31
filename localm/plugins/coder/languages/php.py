# SPDX-License-Identifier: AGPL-3.0-or-later
"""PHP."""

import re

from .spec import IDENT, NEVER, Language, Lexer

PHP = Language(
    name="php", tests_in="tests/ (*Test.php)", shown="PHP", endings=(".php",), started_by={"php": ".php"},
    grammar="php",
    lexer=Lexer(line_comments=("//", "#"), squote="string", bail=re.compile(r"\?>|<<<")),
    project_files=("composer.json",), helping_files=(".php-version",), part_with={"composer.json": ("vendor",)},
    version_program=(("-v",), r"^PHP (\d+\.\d+\.\d+)"), program_is="runtime",
    outline=(("class", rf"^(\s*)(?:(?:abstract|final)\s+)?(?:class|interface|trait|enum)\s+({IDENT})"),
             ("function", rf"^(\s*)(?:(?:public|private|protected|static|final|abstract)\s+)*function\s+&?({IDENT})")),
    test_tools=("pest", "phpunit", "composer"),
    test_family="php", test_files=r"Test\.php$",
    asserts=r"(?:->|::)assert\w+\(|\bexpect\(|->(?:to[A-Z]\w*|not\b)|->expect\w*\(|->should\w+\(",
    switches_off=r"(?:->|::)markTest(?:Skipped|Incomplete)\w*\(|->(?:skip|todo)\w*\(|\btodo\(|#\[\\?(?:\w+\\)*Requires\w*|@(?:requires|group\s+skip)\b" + NEVER,
)

LANGUAGES = (PHP,)
