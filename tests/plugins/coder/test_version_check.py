# SPDX-License-Identifier: AGPL-3.0-or-later
"""The version-aware syntax note for Java, C and C++ files: an error only the
project's own release or standard reports becomes a note, an error both the
project's and the newest one report does not, and nothing runs without a known
version, a compiler or outside a normal session."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from localm.plugins.coder import data_guard, langdetect, toolchains, versioncheck
from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.project_config import find_project_config
from localm.plugins.coder.syntaxcheck import other_syntax_note
from localm.plugins.coder.toolchains import LanguageContext, session_context

JAVA_OLD = "public class A {\n    record P(int x) {}\n}\n"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    langdetect._cache.clear()
    langdetect._parts_cache.clear()
    versioncheck._javac_major.clear()
    versioncheck._compile_commands.clear()
    monkeypatch.setattr(toolchains, "_python_lists", {})


@pytest.fixture
def no_time_limit(monkeypatch):
    """A real compiler gets as long as this machine needs."""
    monkeypatch.setattr(versioncheck, "COMPILE_TIMEOUT_S", None)


def _java_project(tmp_path: Path, release: str = "8"):
    (tmp_path / "pom.xml").write_text(
        f"<project><properties><maven.compiler.release>{release}"
        "</maven.compiler.release></properties></project>")
    return session_context(tmp_path)


def _fake_javac(monkeypatch, newest: int, reports: dict):
    """A javac of release *newest* whose ``--release N`` run prints
    ``reports[N]`` (a list of ``(line, message)``); returns the argv list."""
    monkeypatch.setattr(LanguageContext, "tool",
                        lambda self, language, name, path=None: "/fake/javac"
                        if (language, name) == ("java", "javac") else None)
    calls: list[list[str]] = []

    def run(argv, *, cwd, stdin=None):
        calls.append(list(argv))
        if "-version" in argv:
            return 0, f"javac {newest}.0.2\n"
        rel = int(argv[argv.index("--release") + 1])
        lines = "".join(f"A.java:{n}: error: {m}\n    source\n    ^\n"
                        for n, m in reports.get(rel, []))
        return (1 if lines else 0), lines

    monkeypatch.setattr(versioncheck, "_run", run)
    return calls


def test_a_java_8_project_given_a_record_gets_a_note(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "8")
    calls = _fake_javac(monkeypatch, 21, {8: [(2, "records are not supported in -source 8")]})
    note = other_syntax_note(tmp_path / "A.java", JAVA_OLD, ctx)
    assert note is not None
    assert "javac --release 8 reports in A.java: line 2: records are not supported" in note
    assert "--release 21 accepts this" in note and "Java 8" in note
    assert ["--release", "8"] == calls[1][calls[1].index("--release"):][:2]
    assert "-proc:none" in calls[1]


def test_an_error_both_releases_report_is_not_a_version_error(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "8")
    same = [(2, "cannot find symbol")]
    _fake_javac(monkeypatch, 21, {8: same, 21: same})
    note = other_syntax_note(tmp_path / "A.java", JAVA_OLD, ctx)
    assert note is None or "javac --release" not in note


def test_a_project_on_the_newest_release_runs_no_compiler_again(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "21")
    calls = _fake_javac(monkeypatch, 21, {21: [(2, "boom")]})
    other_syntax_note(tmp_path / "A.java", JAVA_OLD, ctx)
    assert not any("--release" in c for c in calls)


def test_no_note_without_a_known_version_or_a_compiler(tmp_path, monkeypatch):
    (tmp_path / "pom.xml").write_text("<project/>")
    ctx = session_context(tmp_path)
    calls = _fake_javac(monkeypatch, 21, {8: [(2, "x")]})
    note = other_syntax_note(tmp_path / "A.java", JAVA_OLD, ctx)
    assert note is None or "javac --release" not in note
    assert not any("--release" in c for c in calls)

def test_no_note_without_a_compiler(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "8")
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None: None)
    calls: list = []
    monkeypatch.setattr(versioncheck, "_run", lambda *a, **k: calls.append(a) or (0, ""))
    assert versioncheck.version_note("java", tmp_path / "A.java", JAVA_OLD, ctx) is None
    assert calls == []


def test_a_restricted_session_runs_nothing(tmp_path, monkeypatch):
    (tmp_path / "pom.xml").write_text(
        "<project><properties><maven.compiler.release>8</maven.compiler.release>"
        "</properties></project>")
    ctx = session_context(tmp_path, restricted=True)
    calls = _fake_javac(monkeypatch, 21, {8: [(2, "x")]})
    assert versioncheck.version_note("java", tmp_path / "A.java", JAVA_OLD, ctx) is None
    assert calls == []


def test_a_compiler_that_cannot_run_gives_no_note(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "8")
    _fake_javac(monkeypatch, 21, {})

    def broken(argv, *, cwd, stdin=None):
        raise OSError("not runnable")

    monkeypatch.setattr(versioncheck, "_run", broken)
    assert versioncheck.version_note("java", tmp_path / "A.java", JAVA_OLD, ctx) is None


@pytest.mark.parametrize("text,expected", [
    ("8", 8), ("1.8", 8), ("1.8.0", 8), ("17", 17), ("17.0.2", 17), ("21", 21),
    ("", None), ("abc", None)])
def test_release_numbers(text, expected):
    assert versioncheck.release_number(text) == expected


def test_compile_commands_flags_keep_only_include_paths_and_macros(tmp_path):
    entry = {"directory": str(tmp_path), "file": "a.cpp", "arguments": [
        "g++", "-I", "inc", "-Ilib", "-isystem", "sys", "-DX=1", "-D", "Y",
        "-fplugin=evil.so", "-include", "boom.h", "-o", "a.o", "-c", "a.cpp"]}
    flags = versioncheck._entry_flags(entry, tmp_path)
    assert flags == [f"-I{tmp_path / 'inc'}", f"-I{tmp_path / 'lib'}",
                     f"-isystem{tmp_path / 'sys'}", "-DX=1", "-DY"]
    string_entry = {"directory": str(tmp_path), "file": "a.cpp",
                    "command": "g++ -Iinc -DZ=2 -fplugin=evil.so -c a.cpp"}
    assert versioncheck._entry_flags(string_entry, tmp_path) == [f"-I{tmp_path / 'inc'}", "-DZ=2"]


def test_compile_commands_are_found_by_file(tmp_path):
    (tmp_path / "build").mkdir()
    (tmp_path / "a.cpp").write_text("int main() {}\n")
    (tmp_path / "build" / "compile_commands.json").write_text(json.dumps(
        [{"directory": str(tmp_path), "file": "a.cpp", "command": "g++ -Ifoo -c a.cpp"}]))
    found = versioncheck._load_compile_commands(tmp_path)
    key = os.path.normcase(os.path.realpath(tmp_path / "a.cpp"))
    assert key in found
    (tmp_path / "build" / "compile_commands.json").write_text("not json")
    versioncheck._compile_commands.clear()
    assert versioncheck._load_compile_commands(tmp_path) == {}


def _gpp():
    return shutil.which("g++") or shutil.which("clang++")


CPP20_ONLY = "#include <concepts>\ntemplate <std::integral T> T f(T x) { return x; }\n"


def _cpp_project(tmp_path: Path, standard: str):
    (tmp_path / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION 3.16)\nproject(p CXX)\nset(CMAKE_CXX_STANDARD {standard})\n")
    return session_context(tmp_path)


@pytest.mark.skipif(_gpp() is None, reason="no g++ or clang++ on this machine")
def test_a_cpp17_project_given_cpp20_syntax_gets_a_note_from_the_real_compiler(tmp_path, no_time_limit):
    ctx = _cpp_project(tmp_path, "17")
    note = other_syntax_note(tmp_path / "a.cpp", CPP20_ONLY, ctx)
    assert note is not None and "-std=c++17 reports in a.cpp" in note, note
    assert "std::integral" in note and "project's C++17" in note


@pytest.mark.skipif(_gpp() is None, reason="no g++ or clang++ on this machine")
def test_a_cpp20_project_gets_no_version_note_for_cpp20_syntax(tmp_path, no_time_limit):
    ctx = _cpp_project(tmp_path, "20")
    note = other_syntax_note(tmp_path / "a.cpp", CPP20_ONLY, ctx)
    assert note is None, note


@pytest.mark.skipif(_gpp() is None, reason="no g++ or clang++ on this machine")
def test_a_real_syntax_error_is_left_to_the_tree_sitter_note(tmp_path, no_time_limit):
    ctx = _cpp_project(tmp_path, "17")
    note = other_syntax_note(tmp_path / "a.cpp", "int main() { return 0 }\n", ctx)
    assert note is not None and "tree-sitter" in note and "-std=" not in note


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("clang") is None,
                    reason="no gcc or clang on this machine")
def test_a_c99_project_given_a_c23_keyword_gets_a_note(tmp_path, no_time_limit):
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(p C)\nset(CMAKE_C_STANDARD 99)\n")
    ctx = session_context(tmp_path)
    note = other_syntax_note(tmp_path / "a.c", "int main(void) { constexpr int x = 1; return x; }\n", ctx)
    assert note is not None and "-std=c99 reports in a.c" in note, note


def test_javac_is_given_a_fixed_file_name_never_the_projects(tmp_path, monkeypatch):
    ctx = _java_project(tmp_path, "8")
    calls = _fake_javac(monkeypatch, 21, {8: [(2, "records are not supported in -source 8")]})
    note = other_syntax_note(tmp_path / "@evil.java", JAVA_OLD, ctx)
    compiles = [c for c in calls if "--release" in c]
    assert compiles and all(c[-1] == versioncheck._JAVA_FILE for c in compiles)
    assert "@evil.java" not in " ".join(" ".join(c) for c in calls)
    assert note is not None and "in @evil.java" in note


def test_network_include_paths_from_compile_commands_are_dropped(tmp_path):
    entry = {"directory": str(tmp_path), "file": "a.cpp", "arguments": [
        "g++", "-I//host/share/inc", "-I", "\\\\host\\share\\inc", "-isystem//h/s", "-Iok"]}
    assert versioncheck._entry_flags(entry, tmp_path) == [f"-I{tmp_path / 'ok'}"]


def test_compilers_run_with_the_english_locale(tmp_path, monkeypatch):
    seen: dict = {}

    class _Done:
        returncode, stderr, stdout = 0, b"", b""

    def fake_run(argv, **kwargs):
        seen.update(kwargs.get("env") or {})
        return _Done()

    monkeypatch.setattr(versioncheck.subprocess, "run", fake_run)
    versioncheck._run(["x"], cwd=str(tmp_path))
    assert seen["LC_ALL"] == "C" and seen["LANG"] == "C"


@pytest.mark.parametrize("error", [
    OSError("not runnable"), subprocess.TimeoutExpired("javac", 10.0)], ids=["cannot run", "too slow"])
def test_a_compiler_that_cannot_run_is_warned_about_once_and_not_cached(
        tmp_path, monkeypatch, caplog, error):
    ctx = _java_project(tmp_path, "8")
    monkeypatch.setattr(LanguageContext, "tool",
                        lambda self, language, name, path=None: "/fake/javac"
                        if (language, name) == ("java", "javac") else None)
    versioncheck._warned.clear()

    def broken(argv, *, cwd, stdin=None):
        raise error

    monkeypatch.setattr(versioncheck, "_run", broken)
    with caplog.at_level("DEBUG", logger="localm"):
        for _ in range(2):
            assert versioncheck.version_note("java", tmp_path / "A.java", JAVA_OLD, ctx) is None
    warnings = [r for r in caplog.records if r.levelname == "WARNING"
                and "version check" in r.getMessage()]
    assert len(warnings) == 1
    assert "/fake/javac" not in versioncheck._javac_major


@pytest.mark.skipif(shutil.which("javac") is None, reason="no javac on this machine")
def test_a_real_javac_flags_a_record_in_a_java_8_project_only(tmp_path, no_time_limit):
    ctx = _java_project(tmp_path, "8")
    exe = ctx.tool("java", "javac", tmp_path / "A.java")
    if exe is None or (versioncheck._javac_major_of(exe) or 0) < 16:
        pytest.skip("the javac found here is older than Java 16 (no record)")
    note = other_syntax_note(tmp_path / "A.java", JAVA_OLD, ctx)
    assert note is not None and "javac --release 8 reports in A.java: line 2" in note
    assert "accepts this" in note
    broken = "public class A {\n    int x = ;\n}\n"
    other = other_syntax_note(tmp_path / "A.java", broken, ctx)
    assert other is None or "--release 8 reports" not in other


def test_a_deeply_nested_compile_commands_file_is_ignored(tmp_path):
    (tmp_path / "compile_commands.json").write_text("[" * 100000 + "]" * 100000)
    assert versioncheck._load_compile_commands(tmp_path) == {}


@pytest.mark.parametrize("source", [
    '#include "\\\\host\\share\\x.h"\n',
    "#include <//host/share/x.h>\n",
    "#include/**/<//host/share/x.h>\n",
    "  # include \\\n\"//host/share/x.h\"\n",
    "%:include \"//host/share/x.h\"\n",
    '??=include "??/??/host??/share??/x.h"\n',
    '#include "near.h"\n',
    '#include/**/"near.h"\n',
    '/**/#include "near.h"\n',
    '#/**/include "near.h"\n',
    '\f#include "near.h"\n',
    '#include /* a\n comment */ "near.h"\n',
    "#include <far.h>\n",
    '#include "marked.h"\n',
    '#if __has_include(<//host/share/x.h>)\n#endif\n',
    '#pragma GCC dependency "//host/share/x"\n',
    '_Pragma("GCC dependency \\"x\\"")\n',
    'const char *a = R"(/*)";\n#include "//host/share/x.h"\n/**/\n',
    'const char *a = R"(no end\n',
])
def test_a_source_that_leads_to_another_computer_is_told_apart(tmp_path, source):
    (tmp_path / "near.h").write_text('#include "//host/share/x.h"\n', encoding="utf-8")
    (tmp_path / "marked.h").write_text('\ufeff#include "near.h"\n', encoding="utf-8")
    (tmp_path / "inc").mkdir()
    (tmp_path / "inc" / "far.h").write_text('#include <\\\\host\\share\\x.h>\n', encoding="utf-8")

    assert versioncheck._shares_reached([source], tmp_path, [tmp_path / "inc"], tmp_path, True) != set()


def test_an_ordinary_source_does_not_lead_to_another_computer(tmp_path):
    (tmp_path / "a.h").write_text('#include "b.h"\n// see docs/x\n', encoding="utf-8")
    (tmp_path / "b.h").write_text('#include "a.h"\n#endif //A_H\n', encoding="utf-8")
    source = ('#include <stddef.h> // https://example.com/docs/\n#include "a.h"\n'
              '#define HOMEPAGE "https://example.com/"\n#define MARK "//"\n// TODO/FIXME\n'
              'int n = 1\'000\'000; /* #include "//host/share/x.h" */\n// #include "//host/share/x.h"\n'
              'const char *u = "#include //host/share/x";\n#if a < b && c > 0\n#endif\n'
              'const char *r = R"(\n#include "//host/share/x.h"\n)";\n')

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True) == set()


@pytest.mark.parametrize("source", [
    "#include HEADER\n", '#define H "a.h"\n#include H\n', "#if __has_include(PATH)\n#endif\n"])
def test_a_macro_that_names_an_include_does_not_stop_the_check(tmp_path, source):
    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True) == set()


def test_the_shares_the_includes_name_are_told_but_for_the_allowed_ones(tmp_path):
    source = '#include "//localhost/first/x.h"\n#include <\\\\localhost\\second\\y.h>\n'

    def reached(*allowed):
        return versioncheck._shares_reached([source], tmp_path, [], tmp_path, True, frozenset(allowed))

    assert reached() == {"\\\\localhost\\first", "\\\\localhost\\second"}
    assert reached("\\\\localhost\\first") == {"\\\\localhost\\second"}


@pytest.mark.skipif(os.name != "nt", reason="a share path is one only on Windows")
@pytest.mark.parametrize("named, runs, allowed", [
    ("<//localhost/no-such-share/x.h>", False, []), ("<vector>", True, []), ("HEADER", True, []),
    ("<//localhost/no-such-share/x.h>", True, ["\\\\localhost\\no-such-share"])])
def test_no_compiler_is_started_on_a_source_that_names_a_share(tmp_path, monkeypatch, named, runs, allowed):
    monkeypatch.setattr(data_guard, "_ALLOWED", {})
    ctx = _cpp_project(tmp_path, "17")
    if allowed:     # the person says yes to a link of the project that leads to the same share
        os.symlink(allowed[0] + "\\linked.h", tmp_path / "linked.h")
        ToolHooks.load(tmp_path).trust_for_session()
        find_project_config(tmp_path)     # a run reads the config after an answer
    monkeypatch.setattr(LanguageContext, "tool",
                        lambda self, language, name, path=None: "/fake/g++" if name == "g++" else None)
    calls = []
    monkeypatch.setattr(versioncheck, "_run", lambda argv, **kwargs: calls.append(argv) or (0, ""))

    note = versioncheck.version_note("cpp", tmp_path / "a.cpp", f"#include {named}\n", ctx)

    assert bool(calls) is runs
    assert (note is None) if runs else (
        "was not run on a.cpp" in note and "(\\\\localhost\\no-such-share)" in note)


@pytest.mark.skipif(os.name != "nt", reason="a share path is one only on Windows")
def test_a_macro_of_the_compile_command_that_names_a_share_stops_the_check(tmp_path, monkeypatch):
    ctx = _cpp_project(tmp_path, "17")
    (tmp_path / "compile_commands.json").write_text(json.dumps([{
        "directory": str(tmp_path), "file": "a.cpp",
        "arguments": ["g++", '-DH="//localhost/no-such-share/x.h"', "-c", "a.cpp"]}]), encoding="utf-8")
    monkeypatch.setattr(LanguageContext, "tool",
                        lambda self, language, name, path=None: "/fake/g++" if name == "g++" else None)
    calls = []
    monkeypatch.setattr(versioncheck, "_run", lambda argv, **kwargs: calls.append(argv) or (0, ""))

    note = versioncheck.version_note("cpp", tmp_path / "a.cpp", "#include H\n", ctx)

    assert not calls and "(\\\\localhost\\no-such-share)" in note, note


@pytest.mark.parametrize("source", [
    '#define H "near.h"\n#include H\n',
    "#define H <far.h>\n#include H\n",
    '#define H "near.h"\n#include/**/H\n',
    '#include "names.h"\n#include NEAR\n',
    "#define S(x) <x>\n#include S(\\\\host\\share\\x.h)\n",
    "#define S(x) <x>\n#define P \\\\host\\share\\x.h\n#include S(P)\n",
    "#define S(x) #x\n#include S(near.h)\n",
])
def test_an_include_that_a_macro_names_is_followed_to_another_computer(tmp_path, source):
    (tmp_path / "near.h").write_text('#include "//host/share/x.h"\n', encoding="utf-8")
    (tmp_path / "names.h").write_text('#define NEAR "near.h"\n', encoding="utf-8")
    (tmp_path / "inc").mkdir()
    (tmp_path / "inc" / "far.h").write_text('#include <\\\\host\\share\\x.h>\n', encoding="utf-8")

    assert versioncheck._shares_reached([source], tmp_path, [tmp_path / "inc"], tmp_path, True)


def test_strings_of_macros_beside_a_macro_include_do_not_stop_the_check(tmp_path):
    (tmp_path / "near.h").write_text('#define SEP "\\\\"\n#define SLASHES "//"\n#define TEXT "a b?*"\n', encoding="utf-8")
    source = ('#define H "near.h"\n#include H\n#define PATH "C:\\\\dir\\\\x"\n'
              '#define ASK "\\\\\\\\host\\\\share is typed like this"\n#define CONFIG_H <cfg/absent.h>\n#include CONFIG_H\n')

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True) == set()


def test_ordinary_strings_of_macros_are_not_taken_for_files(tmp_path, monkeypatch):
    (tmp_path / "near.h").write_text('#define LOG "NUL"\n#define FMT "z: %d"\n#define WHERE "see http://x/y.h"\n', encoding="utf-8")
    (tmp_path / "broken.txt").write_text('R"(', encoding="utf-8")
    (tmp_path / "table.dat").write_bytes(b'#include "//host/share/x.h"\n' + b"0" * 2_100_000)
    source = ('#define H "near.h"\n#include H\n#define NOTE "broken.txt"\n#define DATA "table.dat"\n'
              '#define DIR C:\\\\Windows\\\\x\n#include CONFIG\n')
    asked = []
    followed = versioncheck.follow_links
    monkeypatch.setattr(versioncheck, "follow_links", lambda path, *rest: asked.append(os.path.basename(path)) or followed(path, *rest))

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True) == set()
    assert not {"NUL", "z: %d"} & set(asked)


def test_a_header_that_a_macro_names_is_read_whatever_its_size(tmp_path):
    (tmp_path / "big.h").write_bytes(b'#include "//host/share/x.h"\n' + b"//" + b"0" * 2_100_000)

    assert versioncheck._shares_reached(['#define H "big.h"\n#include H\n'], tmp_path, [], tmp_path, True)


def test_a_share_in_a_character_literal_beside_a_macro_include_is_not_taken_for_one(tmp_path):
    source = "#define FIRST(a,b) <a>\n" + "".join(
        f"#include FIRST(absent.h,{text})\n" for text in ("L'\\\\h\\s'", "u8' \\\\h\\s'", "1'000' \\\\h\\s'"))

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True, numbers=(True,)) == set()


_BY_NUMBER = "#define SECOND(a,b) <b>\n#include SECOND(%s,%s)\n"


@pytest.mark.parametrize("first", ["1'x'", "0x1f' '", "1'x',/**/2"])
@pytest.mark.parametrize("second", ["\\\\host\\share\\x.h", "near.h"])
def test_a_quote_behind_a_number_begins_a_literal_before_c23_and_cpp14(tmp_path, first, second):
    (tmp_path / "near.h").write_text('#include "//host/share/x.h"\n', encoding="utf-8")
    source = (_BY_NUMBER % (first, second)).replace("SECOND(a,b) <b>", "SECOND(a,...) <__VA_ARGS__>")

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, False)


def test_a_share_on_a_computer_named_by_its_address_is_found(tmp_path):
    source = _BY_NUMBER % ("1'0", "\\\\10.0.0.1\\share\\x.h")

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True) == {"\\\\10.0.0.1\\share"}


def test_a_name_with_a_dollar_sign_is_no_number(tmp_path):
    source = _BY_NUMBER % ("$1'x'", "\\\\host\\share\\x.h")

    for numbers in ((True,), (False,)):
        assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True, numbers=numbers)


@pytest.mark.skipif(os.name != "nt", reason="a share path is one only on Windows")
@pytest.mark.parametrize("language, version, ways", [
    ("c", "17", {True, False}), ("cpp", "98", {True, False}), ("cpp", "11", {True, False}), ("cpp", "14", {True}), ("cpp", "20", {True})])
def test_a_text_is_read_as_the_standards_of_its_check_do(tmp_path, monkeypatch, language, version, ways):
    name = {"c": "C", "cpp": "CXX"}[language]
    (tmp_path / "CMakeLists.txt").write_text(f"project(p {name})\nset(CMAKE_{name}_STANDARD {version})\n")
    ctx = session_context(tmp_path)
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None: "/fake/compiler")
    seen = set()
    real = versioncheck._included
    monkeypatch.setattr(versioncheck, "_included", lambda text, cpp, parted: seen.add(parted) or real(text, cpp, parted))
    monkeypatch.setattr(versioncheck, "_run", lambda *a, **k: (0, ""))

    versioncheck.version_note(language, tmp_path / "a.c", "int a;\n", ctx)

    assert seen == ways


def test_an_unclosed_literal_is_read_once():
    line = '#define X "' + '\\"' * 40_000 + "\n"
    began = time.perf_counter()

    assert versioncheck._included(line, True) is not None

    assert time.perf_counter() - began < 5


@pytest.mark.parametrize("name, value", [("noext", '"noext"'), ("leak.dat", '"leak.dat"'), ("impl.c", '"impl.c"'),
                                         ("leak.txt", "<leak.txt>")])
def test_whatever_a_macro_include_names_is_followed(tmp_path, name, value):
    (tmp_path / name).write_bytes(b'#include "//host/share/x.h"\n//' + b"0" * 2_100_000)
    source = f"#define A B\n#define B {value}\n#include A\n"

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True)


def test_a_header_a_macro_names_whose_content_cannot_be_told_stops_the_check(tmp_path):
    (tmp_path / "leaky.h").write_text('_Pragma("GCC dependency \\"//host/share/x\\"")\n', encoding="utf-8")

    assert versioncheck._shares_reached(['#define H "leaky.h"\n#include H\n'], tmp_path, [], tmp_path, True) is None


@pytest.mark.parametrize("source", [
    "#define S(x) <x>\n#include S(\\/host\\share\\x.h)\n",
    "#define S(x) <x>\n#define P /\\host\\share\\x.h\n#include S(P)\n",
    "#define STR(x) #x\n#define H STR(near.h)\n#include H\n",
    "#define ID(x) x\n#include ID(\"near.h\")\n",
    "#define ID(x) x\n#include ID(<near.h>)\n",
    "#define FIRST(a,b) #a\n#include FIRST(near.h,1)\n",
    "#define $H \"near.h\"\n#include $H\n",
    "#define STR(x) #x\n#include STR(noext)\n",
    "#define SECOND(a,b) <b>\n#include SECOND(1'0, \\\\host\\share\\x.h)\n",
    *(f"#define SECOND(a,b) <b>\n#include SECOND({first},{second})\n"
      for first in ("' '", "L' '", "u' '", "U' '", "u8' '", "x' '", "1e+3' '", "')'", "L')'", "'('", "L'\\''", '")"')
      for second in ("\\\\host\\share\\x.h", "near.h")),
])
def test_more_shapes_of_a_macro_include_are_followed(tmp_path, source):
    for name in ("near.h", "noext"):
        (tmp_path / name).write_text('#include "//host/share/x.h"\n', encoding="utf-8")

    assert versioncheck._shares_reached([source], tmp_path, [], tmp_path, True)


@pytest.mark.parametrize("flags", [["-DH=near.h"], ["-D", "H=near.h"]])
def test_a_macro_of_the_compile_command_is_followed(tmp_path, flags):
    (tmp_path / "near.h").write_text('#include "//host/share/x.h"\n', encoding="utf-8")
    source = "#define STR(x) #x\n#define XSTR(x) STR(x)\n#include XSTR(H)\n"

    assert versioncheck._shares_reached([source, versioncheck._compile_macros(flags)], tmp_path, [], tmp_path, True)
