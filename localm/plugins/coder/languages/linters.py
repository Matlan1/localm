# SPDX-License-Identifier: AGPL-3.0-or-later
"""The linters and formatters whose settings the coder looks for, in the order they run."""

import os
from pathlib import Path

from .spec import PLACED, Linter
from .testtools import _CARGO_ENV, _GO_ENV, _JS_ENV, _LOCKS, _RUBY_ENV

_JS = ("javascript", "typescript")
_PY = ("python",)
_PHP, _RUBY = ("php",), ("ruby",)
_PHP_BROKE = r"^PHP (?:Parse|Fatal) error: "
# RuboCop fetches settings that lie at an address: it is sent to a port of this computer that nothing listens on.
_NO_NETWORK = {**dict.fromkeys(("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"), "http://127.0.0.1:9"), "no_proxy": "", "NO_PROXY": ""}
_AT_AN_ADDRESS = ((r"Failed to open TCP connection to 127\.0\.0\.1:9\b", "its settings name others at an address, and it would have to download them"),)
_CODE = ("js", "mjs", "cjs", "ts", "mts", "cts")
_RC = ("", ".json", ".yml", ".yaml", ".js", ".cjs")
_BIOME = ("biome.json", "biome.jsonc", ".biome.json", ".biome.jsonc")
# Python keeps no compiled copy of a plugin that lies in the project.
_PYTHON_ENV = {"PYTHONDONTWRITEBYTECODE": "1"}
# What ruff needs to start and to find the person's own settings. It fills in any variable that settings name.
_RUFF_GETS = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
              "XDG_CONFIG_HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE")
# The formatter of ESLint that names every file it looked at.
_NAMES_FILES = str(Path(__file__).with_name("names_files.cjs"))
# A problem that a program names with the line alone; the usual pattern wants a column too.
_AT_LINE = r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+):(?P<line>\d+): "
# Pyright's line about settings it cannot read; it goes on without them.
_NOT_READ = r"^Config file .* could not be parsed"
_CHECKED = r"^Total files checked: (?P<count>\d+)$"
# A problem as the .NET tools print it.
_DOTNET = r"^[ \t]*(?P<file>\S.*?)\((?P<line>\d+),\d+\): (?P<rest>(?:error|warning) .+?)(?: \[[^\[\]\n]*\])?$"
# A file spotless would write another way with what it would change, and one that has a mistake.
_SPOTLESS = (r"^(?:\[ERROR\])? {4,6}(?P<file>\S.*\.\w+)$(?:\n(?:\[ERROR\])? {8}.*)*",
             r"^(?:\[ERROR\])? *(?P<file>\S.*?\.\w+):L(?P<line>\d+) (?P<rest>.+)$")
_FETCHES = "one of its steps (the formatter of Eclipse, Biome) downloads what it needs by itself"


def _plugin(name: str, identity: str) -> dict[str, str]:
    """The build files of Gradle with the pattern of a line that applies or sets up the plugin *name*."""
    line = (rf"\b(?:id|plugin|apply)\b[\s(:=]*[\"']{identity}[\"']|(?<![\w.])(?>[\w.]*?\bplugins\.)(?:[\w.]+\.)?{name}\w*\b"
            rf"|(?:^|[{{;])[ \t]*{name}[ \t]*(?:[{{;}}]|$)")
    return {"build.gradle": line, "build.gradle.kts": line}


# The elements with which a plugin of Maven names a file it writes, and how the report of Checkstyle names a file.
_WRITTEN = ("outputFile", "cacheFile", "rulesFiles", "indexFile")
_AUDITED = r"<file name=\"(?P<file>[^\"]+)\""
_REPORTS = ("-Dcheckstyle.output.file=${project.build.directory}/checkstyle-result.xml",
            "-Dcheckstyle.output.rules.file=${project.build.directory}/checkstyle-rules.xml")
# A line of .mvn/maven.config that sends the output into a file.
_LOGGED = (r"^[ \t]*(?:-\S+[ \t]+(?:[^-\s]\S*[ \t]+)?)*(?:-l(?!lr\b)|--log-file)", "its settings send what Maven prints into a file")
# The arguments with which clang writes a file although it only checks. clang-tidy takes the usual -o and -M out of
# compile_commands.json, and none out of its own settings.
WRITTEN_BY_CLANG = (r"-serialize-diagnostics|-Wp,(?:[^\s,\"]*(?<!-Wp),)*-MM?D|-dependency-(?:file|dot)|-module-dependency-dir"
                    r"|-header-include-file|-diagnostic-log-file|-save-stats|-stats-file|-gen-cdb-fragment-path"
                    r"|-fmodules-cache-path|/clang:-M")
LINTERS = (
    Linter("ruff", _PY, "ruff", ("check", "--no-cache", "--no-fix", "--no-fix-only", "--output-format=concise"),
           ("ruff.toml", ".ruff.toml"), sections={"pyproject.toml": "tool.ruff"}, over="each", code="inside",
           idle=r"No Python files found", count=r"^All checks passed!", gets=_RUFF_GETS),
    Linter("flake8", _PY, "python", ("--output-file=", "--format=default", "--benchmark"), (".flake8",), env=_PYTHON_ENV,
           sections={"setup.cfg": "flake8", "tox.ini": "flake8"}, count=r"^(?P<count>\d+)\s+total files processed$"),
    Linter("mypy", _PY, "python",
           ("--show-column-numbers", "--no-color-output", "--no-install-types", "--interactive",
            f"--cache-dir={os.devnull}"),
           ("mypy.ini", ".mypy.ini"), sections={"pyproject.toml": "tool.mypy", "setup.cfg": "mypy"}, env=_PYTHON_ENV,
           finding=(PLACED[0], _AT_LINE + r"(?P<rest>(?:error|warning): .+)$"),
           reports=("*_report", "junit_xml"), count=r"(?:^Success: no issues found in |\(checked )(?P<count>\d+) source files?",
           idle=r"^(?:\.?mypy\.ini|pyproject\.toml|setup\.cfg): (?!\[)", stops=r"\[syntax\]$"),
    Linter("basedpyright", _PY, "python", ("--baselinemode=discard", "--stats"), ("basedpyrightconfig.json",),
           sections={"pyproject.toml": "tool.basedpyright"}, idle=_NOT_READ, count=_CHECKED),
    Linter("pyright", _PY, "python", ("--stats",), ("pyrightconfig.json",), sections={"pyproject.toml": "tool.pyright"},
           env={"npm_config_offline": "true", "PYRIGHT_PYTHON_IGNORE_WARNINGS": "1"}, idle=_NOT_READ, count=_CHECKED),
    Linter("black", _PY, "python", ("-q", "-", "--stdin-filename", "{file}", "{cache}"), sections={"pyproject.toml": "tool.black"},
           formats=True, unless=((r"^[ \t]*\[tool\.black\].*(?:\n(?![ \t]*\[\w).*)*?\n[ \t]*[\"']?diff[\"']?[ \t]*=[ \t]*true",
                                  "its settings have it print a difference and not the text"),)),
    Linter("eslint", _JS, "node", ("--format", _NAMES_FILES),
           (*(f"eslint.config.{e}" for e in _CODE), *(f".eslintrc{e}" for e in _RC)), keys={"package.json": "eslintConfig"},
           env={"JITI_FS_CACHE": "false"}, finding=(r"^[ \t]+(?P<line>\d+):\d+[ \t]+(?P<rest>error[ \t].+)$",),
           skips=r"^[ \t]+\d+:\d+[ \t]+warning[ \t]+(?P<rest>File ignored [^.\n]*)", names=r"^(?P<file>(?:[A-Za-z]:)?[\\/].*)$"),
    Linter("biome", _JS, "node", ("lint", "--diagnostic-level=error"), _BIOME, over="each", code="inside",
           finding=(r"^(?>(?P<file>\S.*?):(?P<line>\d+):\d+ (?P<rule>\S+) ).*\u2501$\n[ \t]*\n[ \t]+\S (?P<rest>.+)$",),
           count=r"^Checked (?P<count>\d+) files? in "),
    Linter("biome format", _JS, "node", ("format", "--stdin-file-path={file}"), _BIOME, formats=True, code="inside"),
    Linter("prettier", _JS, "node", ("--stdin-filepath", "{file}"),
           (*(f"prettier.config.{e}" for e in _CODE), *(f".prettierrc.{e}" for e in _CODE), ".prettierrc",
            *(f".prettierrc.{e}" for e in ("json", "json5", "yml", "yaml", "toml"))),
           keys={"package.json": "prettier"}, formats=True),
    Linter("golangci-lint", ("go",), "golangci-lint",
           ("run", "--fix=false", "--modules-download-mode={modules}", "{reports}", "--path-prefix=", "--issues-exit-code=1",
            "--max-same-issues=0", "--max-issues-per-linter=0"),
           tuple(f".golangci.{e}" for e in ("yml", "yaml", "toml", "json")), over="folders", reads=("go.work",), env=dict(_GO_ENV),
           unless=((r"^use\b", "in a workspace of Go it could add lines to go.work.sum"),
                   # The old output.format of version 1, which counts more than --out-format.
                   (r"^(?:[^#\n]*[^\w#\n-])?format[\"']?[ \t]*[:=][ \t]*[\"']?(?:[\w-]+(?::std(?:out|err))?,)*[\w-]+:(?!std(?:out|err)\b)[^\s\"',]",
                    "its settings have it write a file")),
           instead=((r"unknown flag: --out-format", "its settings are written for version 1, and the program is version 2"),
                    (r"unknown flag: --output\.", "its settings are written for version 2, and the program is version 1")),
           finding=(PLACED[0], _AT_LINE + r"(?P<rest>\S.* \([\w-]+\))$"),
           idle=r"disabled by GOPROXY=off", stops=r"^\S.*(?:\n[ \t].*)*\(typecheck\)$"),
    Linter("clippy", ("rust",), "cargo", ("clippy", "--locked", "--workspace", "--all-targets", "--message-format=json-render-diagnostics"),
           ("clippy.toml", ".clippy.toml"), over="project", builds=True, env=dict(_CARGO_ENV), warns=True, stops=r"^error: (?:could not compile|failed to run custom build command)",
           names=r"^(?P<file>\S.*):$", units=r"^\{\"reason\":.*$",
           says={"Cargo.toml": r"^[ \t]*\[(?:workspace\.)?lints(?:\.clippy\b|\][ \t]*\n(?:(?![ \t]*\[).*\n)*?[ \t]*clippy\b)"},
           finding=(PLACED[0], r"^(?P<rest>(?:warning|error)\b[^\n]*)\n\s*--> (?P<file>\S.*?):(?P<line>\d+):\d+$")),
    Linter("rustfmt", ("rust",), "rustfmt", ("--edition", "{edition}", "--emit", "stdout"),
           ("rustfmt.toml", ".rustfmt.toml"), formats=True, env=dict(_CARGO_ENV)),
    Linter("checkstyle", ("java",), "gradle", ("checkstyleMain", "checkstyleTest"), over="project", builds=True,
           says=_plugin("checkstyle", r"(?:org\.gradle\.)?checkstyle"), names=_AUDITED,
           record=("build/reports/checkstyle/*.xml",), reports=("cacheFile",), strict=r"\bmaxWarnings\b",
           finding=(r"^\[ant:checkstyle\] \[(?:ERROR|(?P<mild>\w+))\] (?P<file>\S.*?):(?P<line>\d+)(?::\d+)?: (?P<rest>.+)$",)),
    Linter("checkstyle (Maven)", ("java",), "maven", ("checkstyle:check{execution}", *_REPORTS), over="project", builds=True,
           says={"pom.xml": r"<artifactId>\s*maven-checkstyle-plugin\s*<(?:(?!</plugin>|<artifactId>\s*maven-checkstyle-plugin\s*<)[\s\S])*?"
                            r"<(?:configLocation|checkstyleRules)>|<checkstyle\.config\.location>"}, reports=_WRITTEN,
           unless=((r"<(?:configLocation|checkstyle\.config\.location)>\s*https?:", "its rules come from the network"), _LOGGED),
           idle=r"with (?P<own>sun_checks\.xml) ruleset", strict=r"(?i)violationSeverity>\s*(?:warning|info)",
           names=_AUDITED, record=("target/checkstyle-result.xml",),
           finding=(r"^\[(?:ERROR|(?P<mild>WARN\w*|INFO))\] (?P<file>\S.*?):\[(?P<line>\d+)(?:,\d+)?\] (?P<rest>.+)$",)),
    Linter("spotless", ("java", "kotlin"), "gradle", ("spotlessCheck",), over="project", builds=True, finding=_SPOTLESS, env=dict(_JS_ENV),
           says=_plugin("spotless", r"com\.diffplug\.spotless"),
           unless=((r"(?<![\"'.\w])(?:(?:gr)?eclipse\w*[ \t]*[(\"']|biome[ \t]*\((?![\s\S]{0,200}?pathToExe))", _FETCHES),)),
    Linter("spotless (Maven)", ("java", "kotlin"), "maven", ("spotless:check", "-DspotlessFiles={patterns}"), over="project", builds=True,
           env=dict(_JS_ENV), says={"pom.xml": r"<artifactId>\s*spotless-maven-plugin\s*<"}, reports=_WRITTEN,
           unless=((r"<(?:gr)?eclipse(?:Cdt|Wtp)?\s*/?>|<biome>(?![\s\S]{0,400}?<pathToExe>)", _FETCHES), _LOGGED),
           count=r"^\[INFO\] Spotless\.(?:Java|Kotlin) is keeping (?P<count>\d+)",
           finding=(*_SPOTLESS, r"(?P<rest>Unable to format) file (?P<file>\S.*)$")),
    Linter("ktlint", ("kotlin",), "gradle", ("ktlintCheck",), over="project", builds=True,
           says=_plugin("ktlint", r"org\.jlleitschuh\.gradle\.ktlint"),
           idle=r"^Editorconfig property .* contains an invalid value", stops=r"KtLint failed to parse",
           finding=(PLACED[0], r"KtLint (?P<rest>failed to parse) file: (?P<file>\S.*)$")),
    Linter("detekt", ("kotlin",), "gradle", ("detekt",), over="project", builds=True,
           says=_plugin("detekt", r"(?:io\.gitlab\.arturbosch|dev)\.detekt")),
    Linter("dotnet format", ("csharp",), "dotnet", ("format", "--verify-no-changes", "--no-restore", "--include"), builds=True,
           says={".editorconfig": r"^[ \t]*(?:dotnet|csharp)_\w+"}, reads=("*.??proj", "global.json", "Directory.Build.*"),
           unless=((r"\bSdk=\"[^\"/]+/\d|<Sdk\s[^<>]*\bVersion=|\"msbuild-sdks\"",
                    "an SDK its project names comes from NuGet and could be downloaded"),),
           finding=(_DOTNET,), env={"DOTNET_CLI_UI_LANGUAGE": "en"}, idle=r"^[ \t]*Could not format "),
    Linter("fantomas", ("fsharp",), "dotnet", ("fantomas", "--check"),
           says=dict.fromkeys((".config/dotnet-tools.json", "dotnet-tools.json"), r"\"fantomas(?:-tool)?\"\s*:"),
           skips=r"^- (?P<file>\S.*?) (?P<rest>was ignored by \.fantomasignore)",
           finding=(r"^(?:! )?(?P<file>\S.*?\.fs[ix]?) (?P<rest>needs formatting)", _DOTNET)),
    Linter("clang-format", ("c", "cpp"), "clang-format", ("--assume-filename={file}",), (".clang-format", "_clang-format"),
           formats=True, code="never"),
    Linter("clang-tidy", ("c", "cpp"), "clang-tidy", ("--quiet", "-p", "{database}"), (".clang-tidy",), over="each", warns=True, reads=(".clang-tidy",),
           unless=((WRITTEN_BY_CLANG + r"|[\s'\"\[,]-M(?:[DFJ]|MD)", "its settings have it write a file"),),
           idle=r"^Error parsing \S.*\.clang-tidy", stops=r"\[clang-diagnostic-error\]$"),
    Linter("phpstan", _PHP, "vendor", ("analyse", "{settings}", "--no-progress", "--error-format=raw", "--memory-limit=-1"),
           ("phpstan.neon", "phpstan.neon.dist", "phpstan.dist.neon"), stops=r":Syntax error, ", idle=r"^Unexpected item '|" + _PHP_BROKE,
           finding=(r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+):(?P<line>\d+):(?P<rest>\S.+)$",)),
    Linter("psalm", _PHP, "vendor", ("--no-progress", "--no-cache"), ("psalm.xml", "psalm.xml.dist"),
           idle=r"^Psalm (?:requires a PHP version|does not run on PHP) |" + _PHP_BROKE,
           finding=(r"^ERROR: (?P<rule>\w+) - (?P<file>\S.*?):(?P<line>\d+):\d+ - (?P<rest>.+?)(?: \(see [^()\n]*\))?$",)),
    Linter("php-cs-fixer", _PHP, "vendor", ("fix", "--dry-run", "--path-mode=intersection", "--using-cache=no"),
           (".php-cs-fixer.php", ".php-cs-fixer.dist.php"), over="each", count=r"^Found \d+ of (?P<count>\d+) files? that can be fixed",
           idle=_PHP_BROKE + r"|\bcontain unknown fixers: ", stops=r"^Files that were not fixed due to errors",
           finding=(r"^ +\d+\) (?P<file>(?![/\\]|[A-Za-z]:)\S.*\.\w+)$",)),
    Linter("phpcs", _PHP, "vendor", ("-q", "--no-cache", "--report=emacs"), ("phpcs.xml", ".phpcs.xml", "phpcs.xml.dist", ".phpcs.xml.dist"), idle=_PHP_BROKE,
           unless=((r"<arg\s[^<>]*\bname=[\"']report-(?!width\b)", "its settings have it write a report into a file"),)),
    Linter("pint", _PHP, "vendor", ("--test",), ("pint.json",), env={"COLUMNS": "500"}, stops=r"^ *! \S.*\bParse error: ",
           count=r"^ *(?:PASS|FAIL) +\.+ (?P<count>\d+) files?", finding=(r"^ *\u2a2f (?P<file>\S.*?\.php) ++(?P<rest>\S.*?) *$",)),
    Linter("rubocop", _RUBY, "gem", ("--force-exclusion", "--cache", "false", "--format", "emacs", "--format", "simple"), (".rubocop.yml",),
           env={"RUBOCOP_OPTS": "", **_NO_NETWORK, **dict(_RUBY_ENV)}, instead=_AT_AN_ADDRESS, puts_back=_LOCKS,
           count=r"^(?P<count>\d+) files? inspected", stops=r": Lint/Syntax: "),
    Linter("standardrb", _RUBY, "gem", ("--no-fix", "--force-exclusion", "--format", "emacs", "--format", "simple"), (".standard.yml",), env={**_NO_NETWORK, **dict(_RUBY_ENV)}, instead=_AT_AN_ADDRESS,
           puts_back=_LOCKS, count=r"^(?P<count>\d+) files? inspected", stops=r": Lint/Syntax: "),
    # The compile checks.
    Linter("tsc", ("typescript",), "node", ("{refs}", "--noEmit", "--pretty", "false"), ("tsconfig.json",), over="project", compiles="types", puts_back=("*.tsbuildinfo",),
           finding=(r"^(?P<file>[^\s(][^(\n]*)\((?P<line>\d+),\d+\): error (?P<rest>TS\d+: (?!(?:6305|6310)).+)$",),
           instead=((r"error TS(?:6305|6310): ", "it can only be checked by building it into files"),)),
    Linter("go vet", ("go",), "go", ("vet", "-framepointer", "./..."), ("go.mod",), over="project", compiles="build", env=dict(_GO_ENV),
           finding=(r"^(?:vet(?:\.exe)?: )?(?P<file>\S.*?\.go):(?P<line>\d+):\d+: (?P<rest>(?!module lookup disabled|missing go\.sum|no required module).+)$",)),
    Linter("cargo check", ("rust",), "cargo", ("check", "--offline", "--workspace", "--all-targets", "--message-format=short"), ("Cargo.toml",),
           over="project", compiles="build", builds=True, env=dict(_CARGO_ENV), puts_back=("Cargo.lock",),
           finding=(r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*):(?P<line>\d+):\d+: (?P<rest>error.+)$",)),
    Linter("dotnet build", ("csharp", "fsharp"), "dotnet", ("build", "--no-restore", "-v:q", "-clp:NoSummary"), over="project",
           compiles="build", builds=True, reads=("*.??proj", "*.sln*", "Directory.Build.*"), env={"DOTNET_CLI_UI_LANGUAGE": "en"},
           finding=(r"^[ \t]*(?P<file>\S.*?)\((?P<line>\d+),\d+\): error (?P<rest>(?:CS|FS|BC)\d+: .+?)(?: \[[^\[\]\n]*\])?$",)),
    Linter("Maven compile", ("java", "kotlin"), "maven", ("test-compile",), ("pom.xml",), over="project", compiles="build", builds=True,
           finding=(r"^\[ERROR\] (?P<file>\S.*?):\[(?P<line>\d+),\d+\] (?P<rest>.+)$",)),
    Linter("Gradle compile", ("java", "kotlin"), "gradle", ("testClasses",),
           ("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts"), over="project", compiles="build", builds=True,
           finding=(r"^(?:e: (?:file://)?)?(?P<file>/?\S.*?\.(?:java|kts?)):(?P<line>\d+):(?:\d+)? (?:error: )?(?P<rest>.+)$",)),
    Linter("CMake build", ("c", "cpp"), "cmake", ("--build", "{build}"), ("CMakeLists.txt",), over="project", compiles="build", builds=True,
           reads=("*.cmake", "vcpkg.json", "conanfile.*"),
           finding=(r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*):(?P<line>\d+):\d+: (?:fatal )?(?P<rest>error: .+)$",   # gcc, clang
                    r"^[ \t]*(?:\d+>)?(?P<file>\S.*?)\((?P<line>\d+)(?:,\d+)?\) ?: (?:fatal )?(?P<rest>error C\d+: .+?)(?: \[[^\[\]\n]*\])?$")),
    Linter("shellcheck", ("shell",), "shellcheck", ("--format=gcc",), (".shellcheckrc", "shellcheckrc"),
           finding=(r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*):(?P<line>\d+):\d+: (?!error: ShellCheck only supports )(?P<rest>(?:error|warning|note): .+)$",),
           skips=r"^(?P<file>[^:\n]+):(?P<line>\d+):\d+: error: (?P<rest>ShellCheck only supports .+) \[SC1071\]$"),
    # A setting only shfmt knows, or a section of shell files that sets the indent.
    Linter("shfmt", ("shell",), "shfmt", ("{ignored}", "--filename={file}"), formats=True,
           says={".editorconfig": r"^[ \t]*(?:shell_variant|binary_next_line|switch_case_indent|space_redirects|function_next_line"
                                  r"|keep_padding)[ \t]*=|^\[(?:\[shell\]|[^\]\n]{0,80}\b(?:sh|bash|bats)\b[^\]\n]{0,80})\][^\n]*\n"
                                  r"(?:(?![ \t]*\[)[^\n]*\n)*?[ \t]*(?:indent_style|simplify)[ \t]*="}),
    Linter("PSScriptAnalyzer", ("powershell",), "pwsh", ("-NoProfile", "-NonInteractive", "-Command", "{analyze}"),
           ("PSScriptAnalyzerSettings.psd1",), over="project", count=r"^analyzed (?P<count>\d+) files$",
           instead=((r"PSScriptAnalyzer was not found", "the module PSScriptAnalyzer is not installed"),)),
)
