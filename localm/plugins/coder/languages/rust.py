# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rust."""

import re

from .spec import IDENT, NO_TESTS, Language, Lexer, left_out

# A function up to its name, within one line (blanks and tabs, never \s).
FUNCTION = (r"(?:pub(?:\([^)\n]*\))?[ \t]+)?"
            r"(?:(?:const|async|unsafe|extern(?:[ \t]+\"[^\"\n]*\")?)[ \t]+)*fn[ \t]+")
_PUB = r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?"

RUST = Language(
    name="rust", shown="Rust", endings=(".rs",), aliases=("rs",),
    not_in=left_out((".rs",), *NO_TESTS),
    grammar="rust",
    lexer=Lexer(nested_comments=True, bail=re.compile(r"(?<![\w])b?r#*\"")),
    project_files=("Cargo.toml",),
    helping_files=("rust-toolchain", "rust-toolchain.toml"),
    version_program=(("--version",), r"^(?:rustc|rustfmt|cargo)\s+(\d+\.\d+\.\d+)"),
    outline=(("struct", rf"{_PUB}struct\s+({IDENT})"),
             ("enum", rf"{_PUB}enum\s+({IDENT})"),
             ("trait", rf"{_PUB}(?:unsafe\s+)?trait\s+({IDENT})"),
             ("impl", r"^(\s*)(?:unsafe\s+)?impl(?:<[^>]*>)?\s+([^{]+?)\s*\{?\s*$"),
             ("mod", rf"{_PUB}mod\s+({IDENT})"),
             ("function", rf"{_PUB}(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+({IDENT})")),
    definition_line=rf"^\s*{FUNCTION}\w",
    folders=("target",), test_tools=("cargo",),
)

LANGUAGES = (RUST,)
