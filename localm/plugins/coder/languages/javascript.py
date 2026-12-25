# SPDX-License-Identifier: AGPL-3.0-or-later
"""JavaScript and TypeScript."""

from .spec import DENO_FILES, IDENT, NEVER, NO_TESTS, Language, Lexer, left_out

# Comments, texts in single quotes and regular expressions.
_NO_CODE = r"//[^\n]*|/\*|'(?:\\.|[^'\\\n])*'|(?<=[(,=:!&|?{;\n])[ \t]*/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/"
_MODS = r"(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?"
_OUTLINE = (
    ("class", rf"^(\s*){_MODS}class\s+({IDENT})"),
    ("interface", rf"^(\s*){_MODS}interface\s+({IDENT})"),
    ("type", rf"^(\s*){_MODS}type\s+({IDENT})\s*(?:<[^=]*>)?\s*="),
    ("enum", rf"^(\s*){_MODS}(?:const\s+)?enum\s+({IDENT})"),
    ("function", rf"^(\s*){_MODS}(?:async\s+)?function\s*\*?\s*({IDENT})"),
    ("function", rf"^(\s*)(?:export\s+)?(?:const|let|var)\s+({IDENT})\s*(?::[^=]+)?=\s*"
                 rf"(?:async\s*)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|{IDENT}\s*=>)"),
    ("method", rf"^(\s+)(?:(?:public|private|protected|static|readonly|override|async|get|set)\s+)*"
               rf"({IDENT})\s*(?:<[^>()]*>)?\([^()]*\)\s*(?::\s*[^{{;=()]+)?\{{\s*$"),
)
_VERSION = (("--version",), r"^v(\d+\.\d+\.\d+)")
_LEXER = Lexer(squote="string", backtick="template", regex=True)
_JSX = Lexer(squote="string", backtick="template", regex=True, jsx=True)
_TESTS = r"\.(?:test|spec)\.[mc]?[jt]sx?$|(?:^|[/_])test\.[mc]?[jt]sx?$"
_ASSERTS = r"\bassert\w*\b|\bexpect\s*\(|\.should\b|\.to(?:Be|Equal|Throw|Match|Contain|Have)\w*\("
_OFF = (r"\b(?:it|test|describe)\.(?:skip|todo|ignore)\b|\b(?:xit|xtest|xdescribe)\s*\("
        r"|\b(?:it|test|describe)\s*\(.*\b(?:skip|todo|ignore)\s*:\s*(?:true|['\"`])|^\s*(?:skip|todo|ignore)\s*:\s*true,?\s*$" + NEVER)

JAVASCRIPT = Language(
    name="javascript", shown="JavaScript", endings=(".js", ".mjs", ".cjs", ".jsx"),
    aliases=("js", "node", "nodejs"),
    not_in=left_out((".mjs", ".cjs"), "text"),
    grammar="javascript", lexer=_LEXER, lexers={".jsx": _JSX},
    project_files=("package.json",), helping_files=(".nvmrc", ".node-version"),
    version_program=_VERSION, outline=_OUTLINE,
    folders=("node_modules", ".next", ".nuxt"), test_family="js", test_tools=("js", "deno"),
    test_files=_TESTS, no_code=_NO_CODE, asserts=_ASSERTS, switches_off=_OFF,
)

TYPESCRIPT = Language(
    name="typescript", shown="TypeScript", endings=(".ts", ".tsx", ".mts", ".cts"),
    aliases=("ts",),
    not_in=left_out((".mts", ".cts"), "counted", "text", *NO_TESTS),
    grammar="typescript", grammars={".tsx": "tsx"},
    grammar_shown={"tsx": "TypeScript (TSX)"},
    lexer=_LEXER, lexers={".tsx": _JSX},
    project_files=DENO_FILES, helping_files=("tsconfig.json",),
    version_program=_VERSION, outline=_OUTLINE,
    test_family="js", test_tools=("js", "deno"),
    test_files=_TESTS, no_code=_NO_CODE, asserts=_ASSERTS, switches_off=_OFF,
)

LANGUAGES = (JAVASCRIPT, TYPESCRIPT)
