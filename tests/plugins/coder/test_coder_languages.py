# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's project language and version: detection, the user's override and
toolchain paths, the version-aware syntax check, and the build-tool test runners."""

import os
import sys
import time
from pathlib import Path

import pytest

from localm.plugins.coder import grammars, langdetect, syntaxcheck, testrunners, toolchains
from localm.plugins.coder.langdetect import (
    detect_languages, parse_language_spec, parse_python_requirement)
from localm.plugins.coder.toolchains import (
    LanguageSettings, Toolchain, ToolchainError, resolve_context, session_context,
    using_context)
from localm.plugins.coder.tools.files import (
    _read_syntax_note, tool_edit_file, tool_write_file)

_OWN = f"{sys.version_info[0]}.{sys.version_info[1]}"
_PY314_ONLY = "    try:\n        return 1\n    except ValueError, TypeError:\n        return 2\n"


@pytest.fixture(autouse=True)
def _fresh_caches(monkeypatch):
    langdetect._cache.clear()
    langdetect._parts_cache.clear()
    monkeypatch.setattr(toolchains, "_python_lists", {})
    yield
    from localm.plugins.coder.pycheck import stop_all
    stop_all()


def _no_pythons(monkeypatch):
    monkeypatch.setattr(toolchains, "installed_pythons", lambda refresh=False, exclude=None: ())


def _python(version: str):
    """An installed CPython *version* (``3.14``) found the way the coder finds
    one, or None."""
    for tool in toolchains.installed_pythons():
        if tool.minor() == toolchains._version_tuple(version):
            return tool
    return None


# --------------------------------------------------------------------------- #
#  Detection                                                                    #
# --------------------------------------------------------------------------- #

def test_requires_python_gives_a_lower_bound(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nrequires-python = ">=3.10,<3.14"\n')
    (lang,) = detect_languages(tmp_path)
    assert (lang.name, lang.version, lang.at_least, lang.below) == ("python", "3.10", True, "3.14")
    assert lang.label() == "Python 3.10 or newer"


def test_python_version_file_beats_requires_python_and_venv_beats_both(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.9"\n')
    (tmp_path / ".python-version").write_text("3.13.1\n")
    assert detect_languages(tmp_path)[0].version == "3.13"
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /x\nversion_info = 3.11.9\n")
    langdetect._cache.clear()
    langdetect._parts_cache.clear()
    lang = detect_languages(tmp_path)[0]
    assert (lang.version, lang.source) == ("3.11", ".venv/pyvenv.cfg")


@pytest.mark.parametrize("spec,expected", [
    (">=3.9", ("3.9", True, "")),
    ("~=3.10", ("3.10", True, "4")),
    ("==3.11.*", ("3.11", False, "")),
    (">=3.8, <=3.12", ("3.8", True, "3.13")),
    ("^3.11", ("3.11", True, "4")),
    ("~3.11", ("3.11", False, "")),
    ("~=3.10.2", ("3.10", True, "3.11")),
    ("3.11", ("3.11", False, "")),
    ("", ("", False, "")),
])
def test_requires_python_specifiers(spec, expected):
    assert parse_python_requirement(spec) == expected


@pytest.mark.parametrize("files,expected", [
    ({"pom.xml": "<project><properties><maven.compiler.release>17</maven.compiler.release>"
                 "</properties></project>"}, [("java", "17")]),
    ({"pom.xml": "<project><properties><maven.compiler.source>1.8</maven.compiler.source>"
                 "</properties></project>"}, [("java", "8")]),
    ({"build.gradle.kts": "java { toolchain { languageVersion.set(JavaLanguageVersion.of(21)) } }"},
     [("java", "21")]),
    ({"CMakeLists.txt": "project(demo LANGUAGES CXX)\nset(CMAKE_CXX_STANDARD 20)\n"},
     [("cpp", "20")]),
    ({"meson.build": "project('demo', 'c', default_options: ['c_std=c11'])\n"},
     [("c", "11")]),
    ({"App.csproj": "<Project><PropertyGroup><TargetFramework>net8.0</TargetFramework>"
                    "<LangVersion>12</LangVersion></PropertyGroup></Project>"}, [("csharp", "12")]),
    ({"package.json": '{"engines": {"node": ">=20.1"}}'}, [("javascript", "20.1")]),
    ({"package.json": '{"devDependencies": {"typescript": "5"}}',
      "tsconfig.json": '{"compilerOptions": {"target": "ES2022"}}'}, [("typescript", "5")]),
    ({"go.mod": "module x\n\ngo 1.22\n"}, [("go", "1.22")]),
    ({"Cargo.toml": '[package]\nname = "x"\nedition = "2021"\nrust-version = "1.75"\n'},
     [("rust", "2021")]),
])
def test_each_build_file_gives_its_language_and_version(tmp_path, files, expected):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    assert [(lang.name, lang.version) for lang in detect_languages(tmp_path)] == expected


@pytest.mark.parametrize("name, text", [
    (".python-version", "1" * 60_000),
    ("setup.cfg", "\n" * 100_000),
    ("CMakeLists.txt", "project(" * 25_000),
    ("meson.build", "project(" * 25_000),
    ("app.csproj", "<LangVersion>" + " " * 3_000),
])
def test_a_hostile_build_file_does_not_hold_the_detection_up(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    start = time.perf_counter()
    detect_languages(tmp_path)
    assert time.perf_counter() - start < 3


def test_no_signal_gives_no_language(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    assert detect_languages(tmp_path) == ()


def _files(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("x")


def test_a_folder_without_a_build_file_has_the_languages_of_its_source_files(tmp_path):
    _files(tmp_path, "a.js", "deep/b.py", "c.py", "node_modules/d.go", "part/e.rs", "part/go.mod", "notes.txt")
    assert [(lang.name, lang.version, lang.source, lang.files) for lang in detect_languages(tmp_path)] == [
        ("python", "", "2 source files", 2), ("javascript", "", "1 source file", 1)]
    ctx = resolve_context(tmp_path)
    assert ctx.context_line().startswith(
        "Project language: Python; also JavaScript.\n")
    assert ctx.languages(tmp_path / "deep" / "b.py") == ()


@pytest.mark.parametrize("name", ["Makefile", "requirements.txt", "pyproject.toml"])
def test_a_build_file_alone_says_what_the_language_is(tmp_path, name):
    _files(tmp_path, "a.rs", "b.rs")
    (tmp_path / name).write_text("")
    assert "rust" not in [lang.name for lang in detect_languages(tmp_path)]


def test_a_count_that_was_ended_names_no_number(tmp_path, monkeypatch):
    _files(tmp_path, "a.py", *(f"d{n}/b.py" for n in range(5)))
    for limit in ("_COUNT_FOLDERS", "_COUNT_LIMIT"):
        with monkeypatch.context() as m:
            m.setattr(langdetect, limit, 3)
            langdetect._cache.clear()
            [lang] = detect_languages(tmp_path)
        assert (lang.name, lang.source, lang.files) == ("python", "source files", 0), limit


def test_a_large_folder_does_not_hide_the_language_of_another(tmp_path):
    _files(tmp_path, *(f"a/{n}.py" for n in range(2200)), *(f"z/{n}.js" for n in range(2100)))
    assert [(lang.name, lang.files) for lang in detect_languages(tmp_path)] == [("python", 2200), ("javascript", 2100)]


def test_loose_files_of_a_drive_or_of_the_users_own_folder_are_not_counted(tmp_path, monkeypatch):
    _files(tmp_path, "a.py")
    monkeypatch.setattr(langdetect, "_count_sources", lambda root: pytest.fail(f"counted {root}"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert detect_languages(tmp_path) == ()
    assert langdetect._of_loose_files(Path(tmp_path.anchor)) == ()


def test_mixed_project_lists_the_language_with_most_sources_first(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text("project(x LANGUAGES CXX)\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.12"\n')
    src = tmp_path / "src"
    src.mkdir()
    for n in range(3):
        (src / f"m{n}.py").write_text("x = 1\n")
    (src / "ext.cpp").write_text("int f() { return 0; }\n")
    assert [lang.name for lang in detect_languages(tmp_path)] == ["python", "cpp"]
    for n in range(5):
        (src / f"e{n}.cpp").write_text("int f() { return 0; }\n")
    langdetect._cache.clear()
    langdetect._parts_cache.clear()
    assert [lang.name for lang in detect_languages(tmp_path)] == ["cpp", "python"]


def test_detection_follows_a_changed_build_file(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nrequires-python = ">=3.10"\n')
    assert detect_languages(tmp_path)[0].version == "3.10"
    pyproject.write_text('[project]\nrequires-python = ">=3.13"\n')
    os.utime(pyproject, ns=(1, 10**18))
    assert detect_languages(tmp_path)[0].version == "3.13"


def test_language_spec_parsing():
    assert parse_language_spec("C++@c++20") == ("cpp", "20")
    assert parse_language_spec("py@3.13") == ("python", "3.13")
    assert parse_language_spec("rust") == ("rust", "")
    with pytest.raises(ValueError, match="unknown language 'cobol'"):
        parse_language_spec("cobol@85")


# --------------------------------------------------------------------------- #
#  The user's choice and toolchain paths                                        #
# --------------------------------------------------------------------------- #

def test_the_users_language_comes_first_and_says_so(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.10"\n')
    ctx = resolve_context(tmp_path, toolchains.settings_from_values("python@3.13,cpp@20"))
    assert [(lang.name, lang.version, lang.source) for lang in ctx.languages()] == [
        ("python", "3.13", "set by the user"), ("cpp", "20", "set by the user")]
    assert ctx.context_line().startswith(
        "Project language: Python 3.13 (set by the user); also C++20 (set by the user).")


def test_a_toolchain_path_gives_the_version_read_from_the_binary(tmp_path):
    ctx = resolve_context(tmp_path, toolchains.settings_from_values(
        (), {"python": sys.executable}))
    lang = ctx.language("python")
    assert lang.version == _OWN
    assert sys.executable not in ctx.context_line()


def test_a_missing_toolchain_path_is_an_error(tmp_path):
    with pytest.raises(ToolchainError, match="no such file"):
        resolve_context(tmp_path, toolchains.settings_from_values(
            (), {"python": str(tmp_path / "nope.exe")}))


def test_a_toolchain_that_reports_another_language_is_an_error(tmp_path):
    with pytest.raises(ToolchainError, match="which is not Go"):
        resolve_context(tmp_path, toolchains.settings_from_values((), {"go": sys.executable}))


def test_an_untrusted_projects_toolchain_table_is_refused_with_a_note(tmp_path):
    cfg = tmp_path / ".localcoder"
    cfg.mkdir()
    exe = sys.executable.replace("\\", "/")
    (cfg / "config.toml").write_text(f'[toolchains]\npython = "{exe}"\n')
    ctx = session_context(tmp_path, trusted=False)
    assert ("", "python") not in ctx.user_toolchains
    assert any("ignored until you trust this project" in n for n in ctx.notes)
    trusted = session_context(tmp_path, trusted=True)
    assert trusted.user_toolchains[("", "python")].origin == "project [toolchains]"


def test_a_search_never_returns_a_program_inside_the_project(tmp_path, monkeypatch):
    planted = tmp_path / "bin" / "gofmt.exe"
    planted.parent.mkdir()
    planted.write_text("")
    monkeypatch.setattr("localm.sysprog.find_on_path",
                        lambda name, skip=None: None if skip and skip(str(planted))
                        else str(planted))
    assert toolchains.find_tool("gofmt", tmp_path) is None
    assert toolchains.find_tool("gofmt", tmp_path.parent / "elsewhere") == str(planted)


# --------------------------------------------------------------------------- #
#  The Python check by version                                                  #
# --------------------------------------------------------------------------- #

def _project(tmp_path, spec):
    (tmp_path / "pyproject.toml").write_text(f'[project]\nrequires-python = "{spec}"\n')
    (tmp_path / "m.py").write_text("def f():\n    return 1\n")
    return session_context(tmp_path)


def test_a_314_only_edit_is_applied_in_a_314_project(tmp_path):
    if _python("3.14") is None:
        pytest.skip("no Python 3.14 is installed on this machine, so a 3.14 project "
                    "cannot be checked by its own version here")
    ctx = _project(tmp_path, ">=3.14")
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", _PY314_ONLY)
    assert result.ok, result.output
    assert "except ValueError, TypeError:" in (tmp_path / "m.py").read_text()


def test_a_314_only_edit_is_still_refused_in_a_project_on_localms_python(tmp_path):
    ctx = _project(tmp_path, f"=={_OWN}.*")
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", _PY314_ONLY)
    assert not result.ok
    assert "multiple exception types must be parenthesized" in result.output


def test_a_really_broken_edit_is_refused_by_the_projects_python(tmp_path):
    if _python("3.14") is None:
        pytest.skip("no Python 3.14 is installed on this machine")
    ctx = _project(tmp_path, ">=3.14")
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", "    return (1\n")
    assert not result.ok
    assert "was never closed" in result.output


def test_a_python_that_is_not_installed_gives_notes_and_no_refusal(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, "==3.99.*")
    judge = ctx.python_judge()
    assert (judge.kind, judge.reason) == ("fallback", "Python 3.99 is not installed here")
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", _PY314_ONLY)
        assert result.ok, result.output
        note = _read_syntax_note(tmp_path / "m.py", (tmp_path / "m.py").read_text())
    assert note == ""


def test_the_fallback_note_never_orders_a_rewrite(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    monkeypatch.setattr(syntaxcheck, "_tree_sitter_errors", lambda *args: None)
    ctx = _project(tmp_path, "==3.99.*")
    (tmp_path / "m.py").write_text("x = (1\n")
    with using_context(ctx):
        note = _read_syntax_note(tmp_path / "m.py", "x = (1\n")
    assert "could not be checked here" in note
    assert "Python 3.99 may accept it" in note
    assert "do not rewrite code that works" in note
    assert "ERROR" not in note and "fix it" not in note.lower()


def test_the_session_says_when_the_projects_python_is_not_installed(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, "==3.99.*")
    assert any("Python 3.99 is not installed here" in note for note in ctx.notes)
    assert toolchains.missing_python(ctx) == "3.99"


def test_a_lower_bound_project_is_judged_by_localms_python_when_supported(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, ">=3.8")
    judge = ctx.python_judge()
    assert judge.refuses and judge.interpreter is None


def test_the_checker_answers_the_same_as_compile(tmp_path):
    from localm.plugins.coder.pycheck import compile_with
    compile_with(sys.executable, sys.version_info[0], "x = 1\n")
    with pytest.raises(SyntaxError) as info:
        compile_with(sys.executable, sys.version_info[0], "def f(:\n    pass\n", "x.py")
    assert info.value.lineno == 1
    with pytest.raises(IndentationError):
        compile_with(sys.executable, sys.version_info[0], "def f():\npass\n")


# --------------------------------------------------------------------------- #
#  Other languages                                                              #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name,good,bad", [
    ("A.java", "class A { void f() { int x = 1; } }\n", "class A { void f() { int x = 1 } }\n"),
    ("a.cpp", "int main() { auto f = [](int x) { return x; }; return f(0); }\n",
     "int main() { return 0 }\n"),
    ("P.cs", "class P { static void Main() { var x = 1; } }\n", "class P { void M() { var x = ; } }\n"),
    ("a.ts", "const x: number = 1;\nfunction f(a: string): void {}\n", "let x: number = ;\n"),
    ("A.kt", "fun main() {\n    println(\"hi\")\n}\n", "fun main() {\n    val x = \n}\n"),
    ("a.php", "<?php\nfunction f($a) { return $a + 1; }\n", "<?php\nfunction f($a) { $x = ; }\n"),
    ("a.rb", "def f(a)\n  a + 1\nend\n", "def f(a\n  a + \nend end\n"),
    ("a.swift", "func f(a: Int) -> Int {\n    return a + 1\n}\n", "func f(a: Int) -> Int {\n    let x = \n}\n"),
    ("A.scala", "object A { def f(a: Int): Int = a + 1 }\n", "object A { def f(a: Int: Int = a + \n"),
])
def test_other_languages_get_a_note_never_a_refusal(tmp_path, name, good, bad):
    ok = tool_write_file(tmp_path, name, good)
    assert ok.ok and "[syntax check]" not in ok.output
    broken = tool_write_file(tmp_path, name, bad)
    assert broken.ok, broken.output
    assert "[syntax check] the tree-sitter" in broken.output
    assert "leave it as it is" in broken.output


def test_without_tree_sitter_other_languages_get_no_note_and_no_error(tmp_path, monkeypatch):
    monkeypatch.setattr(grammars, "language", lambda key: None)
    result = tool_write_file(tmp_path, "A.java", "class A { void f() { int x = 1 } }\n")
    assert result.ok and "[syntax check]" not in result.output


# --------------------------------------------------------------------------- #
#  Test runners                                                                 #
# --------------------------------------------------------------------------- #

def _fake_tools(monkeypatch, *names):
    monkeypatch.setattr("localm.plugins.coder.tools.shell.resolve_runner",
                        lambda name: f"/bin/{name}" if name in names else None)
    monkeypatch.setattr("localm.plugins.coder.tools.shell.resolve_tool",
                        lambda name, project=None: f"/bin/{name}" if name in names else None)


def test_nothing_recognised_says_so_instead_of_running_pytest(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test_runner, tool_run_tests
    called = []
    monkeypatch.setattr("localm.plugins.coder.tools.shell.run_subprocess",
                        lambda *a, **k: called.append(a))
    (tmp_path / "README.md").write_text("hi")
    result = tool_run_tests(tmp_path)
    assert not result.ok and "No test runner was recognised" in result.output
    assert called == [] and _detect_test_runner(tmp_path) is None


def test_a_maven_project_runs_its_wrapper(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "mvn")
    (tmp_path / "pom.xml").write_text("<project/>")
    wrapper = tmp_path / ("mvnw.cmd" if sys.platform == "win32" else "mvnw")
    wrapper.write_text("")
    plan = testrunners.build_plan("maven", tmp_path)
    assert plan.steps == (("test", (str(wrapper.resolve()), "-B", "-ntp", "test")),)
    wrapper.unlink()
    assert testrunners.build_plan("maven", tmp_path).steps[0][1][0] == "/bin/mvn"


def test_a_java_toolchain_sets_java_home(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "gradle")
    (tmp_path / "build.gradle").write_text("")
    ctx = resolve_context(tmp_path)
    jdk = tmp_path / "jdk" / "bin" / "javac.exe"
    ctx.user_toolchains[("", "java")] = Toolchain("java", str(jdk), "21", "set by the user")
    plan = testrunners.build_plan("gradle", tmp_path, ctx)
    assert plan.env == {"JAVA_HOME": str((tmp_path / "jdk").resolve())}


def test_cmake_without_a_build_folder_configures_build_and_says_so(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    plan = testrunners.build_plan("cmake", tmp_path)
    assert [label for label, _ in plan.steps] == ["configure", "build", "test"]
    assert plan.steps[0][1][1:] == ("-S", ".", "-B", "build")
    assert plan.fresh and "Configured the project into build/" in plan.note


def test_cmake_uses_an_existing_build_folder_and_never_reconfigures_it(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    build = tmp_path / "cmake-build-debug"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    plan = testrunners.build_plan("cmake", tmp_path)
    assert [label for label, _ in plan.steps] == ["build", "test"]
    assert plan.steps[1][1][1:] == ("--test-dir", "cmake-build-debug", "--output-on-failure")
    assert not plan.fresh


def test_cmake_leaves_a_build_folder_of_something_else_alone(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "keep.txt").write_text("mine")
    with pytest.raises(testrunners.NotRunnable, match="left alone"):
        testrunners.build_plan("cmake", tmp_path)


def test_cmake_presets_come_first(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "CMakePresets.json").write_text(
        '{"version": 6, "configurePresets": [{"name": "dev", "binaryDir": "out"}],'
        ' "buildPresets": [{"name": "dev-build", "configurePreset": "dev"}],'
        ' "testPresets": [{"name": "base", "hidden": true, "configurePreset": "dev"},'
        ' {"name": "dev-test", "configurePreset": "dev"}]}')
    plan = testrunners.build_plan("cmake", tmp_path)
    assert [step[1][1:3] for step in plan.steps] == [
        ("--preset", "dev"), ("--build", "--preset"), ("--preset", "dev-test")]


def test_make_needs_a_test_or_check_target(tmp_path, monkeypatch):
    _fake_tools(monkeypatch, "make")
    (tmp_path / "Makefile").write_text("all:\n\tcc a.c\n")
    assert testrunners.present_kinds(tmp_path) == []
    (tmp_path / "Makefile").write_text("all:\n\tcc a.c\ncheck: all\n\t./a\n")
    assert testrunners.build_plan("make", tmp_path).steps[0][1] == ("/bin/make", "check")


def test_the_users_language_picks_its_runner_first(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test
    _fake_tools(monkeypatch, "cmake", "ctest", "npm")
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    assert _detect_test(tmp_path)[0] == "js"
    ctx = resolve_context(tmp_path, toolchains.settings_from_values("cpp@20"))
    with using_context(ctx):
        kind, plan = _detect_test(tmp_path)
    assert kind == "plan" and plan.runner == "ctest"


def test_the_verify_oracle_does_not_configure_a_build_folder(tmp_path, monkeypatch):
    from localm.plugins.coder import verify
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    assert verify.detect_verify_command(tmp_path) is None
    assert "no configured build folder" in verify.no_check_reason(tmp_path)
    build = tmp_path / "build"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    command = verify.detect_verify_command(tmp_path)
    assert "--test-dir" in command and "&&" in command


def test_a_path_is_refused_with_the_way_to_name_tests(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import tool_run_tests
    _fake_tools(monkeypatch, "mvn")
    (tmp_path / "pom.xml").write_text("<project/>")
    result = tool_run_tests(tmp_path, path="src/test/java/ATest.java")
    assert not result.ok and "tests=" in result.output


# --------------------------------------------------------------------------- #
#  The prompt                                                                   #
# --------------------------------------------------------------------------- #

def test_the_prompt_carries_the_language_line(tmp_path):
    from localm.plugins.coder.prompts import build_system_prompt
    line = "Project language: Go 1.22 (go.mod). Write code this version accepts."
    prompt = str(build_system_prompt(tmp_path, language_line=line))
    assert prompt.index("Working directory:") < prompt.index(line)
    assert line not in str(build_system_prompt(tmp_path))


def test_settings_reach_a_sub_agent_in_its_own_folder(tmp_path):
    ctx = resolve_context(tmp_path, toolchains.settings_from_values(
        "python@3.13", {"python": sys.executable}))
    child = toolchains.for_child(ctx, tmp_path / "wt", restricted=True)
    assert child.cwd == tmp_path / "wt" and child.restricted
    assert child.settings == ctx.settings
    assert child.user_toolchains[("", "python")].path == ctx.user_toolchains[("", "python")].path


def test_a_spawned_sub_agent_gets_the_parents_settings(tmp_path):
    from types import SimpleNamespace

    from localm.plugins.coder.tools.agents import _child_language_context
    ctx = resolve_context(tmp_path, toolchains.settings_from_values("python@3.13"))
    parent = SimpleNamespace(language_context=ctx, restricted=True)
    child = _child_language_context(parent, tmp_path / "wt")
    assert child.cwd == tmp_path / "wt" and child.restricted
    assert child.settings == ctx.settings
    assert _child_language_context(SimpleNamespace(), tmp_path) is None


def test_a_settings_value_must_be_well_formed():
    with pytest.raises(ValueError, match="language=path"):
        toolchains.settings_from_values((), ["python"])
    assert toolchains.settings_from_values("auto") == LanguageSettings()


# --------------------------------------------------------------------------- #
#  Mixed projects: per file, per folder                                         #
# --------------------------------------------------------------------------- #

def _monorepo(tmp_path):
    (tmp_path / "pyproject.toml").write_text(f'[project]\nrequires-python = "=={_OWN}.*"\n')
    front = tmp_path / "frontend"
    (front / "src").mkdir(parents=True)
    (front / "package.json").write_text('{"engines": {"node": ">=22"}, '
                                        '"devDependencies": {"typescript": "5"}}')
    (front / "tsconfig.json").write_text('{"compilerOptions": {"target": "ES2022"}}')
    (front / "src" / "app.ts").write_text("export const x: number = 1;\n")
    back = tmp_path / "services" / "api"
    back.mkdir(parents=True)
    (back / "pyproject.toml").write_text('[project]\nrequires-python = "==3.99.*"\n')
    (back / "main.py").write_text("x = 1\n")
    return front, back


def test_a_file_gets_the_language_of_the_nearest_build_file(tmp_path):
    front, back = _monorepo(tmp_path)
    ctx = resolve_context(tmp_path)
    assert ctx.language("python").version == _OWN
    ts = ctx.file_language(front / "src" / "app.ts")
    assert (ts.name, ts.version, ts.target, ts.runtime) == ("typescript", "5", "ES2022", "22")
    assert ctx.file_language(back / "main.py").version == "3.99"
    assert ctx.scope(back / "main.py").folder == "services/api"
    assert "frontend/ TypeScript 5 (target ES2022, Node 22)" in ctx.context_line()
    assert "services/api/ Python 3.99" in ctx.context_line()


def test_the_part_note_comes_once_per_part_until_compaction(tmp_path):
    front, back = _monorepo(tmp_path)
    ctx = resolve_context(tmp_path)
    assert ctx.file_note(front / "src" / "app.ts") == "[frontend/: TypeScript 5 (target ES2022, Node 22)]"
    assert ctx.file_note(front / "package.json") == ""
    assert ctx.file_note(back / "main.py") == "[services/api/: Python 3.99]"
    assert ctx.file_note(tmp_path / "pyproject.toml") == ""
    ctx.forget_notes()
    assert ctx.file_note(front / "src" / "app.ts").startswith("[frontend/:")


def test_a_file_with_no_build_file_above_it_gets_no_language(tmp_path):
    (tmp_path / "docs" / "snippets").mkdir(parents=True)
    path = tmp_path / "docs" / "snippets" / "x.ts"
    path.write_text("let a = 1;\n")
    ctx = resolve_context(tmp_path)
    sc = ctx.scope(path)
    assert (sc.folder, sc.languages) == ("", ())
    assert ctx.file_language(path) is None and ctx.file_note(path) == ""


def test_a_nested_python_part_is_checked_against_its_own_version(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    front, back = _monorepo(tmp_path)
    ctx = resolve_context(tmp_path)
    assert ctx.python_judge(back / "main.py").kind == "fallback"
    assert ctx.python_judge(tmp_path / "tool.py").refuses
    (tmp_path / "tool.py").write_text("def f():\n    return 1\n")
    with using_context(ctx):
        root_edit = tool_edit_file(tmp_path, "tool.py", "    return 1\n", _PY314_ONLY)
        part_edit = tool_edit_file(back, "main.py", "x = 1\n", "def f():\n" + _PY314_ONLY)
    assert not root_edit.ok
    assert part_edit.ok, part_edit.output


def test_a_folder_choice_beats_the_project_wide_one_which_beats_detection(tmp_path):
    front, _ = _monorepo(tmp_path)
    other = tmp_path / "admin"
    other.mkdir()
    (other / "tsconfig.json").write_text('{"compilerOptions": {"target": "ES2019"}}')
    settings = toolchains.settings_from_values(["frontend/=typescript@5.6", "typescript@5.0"])
    ctx = resolve_context(tmp_path, settings)
    front_ts = ctx.file_language(front / "src" / "app.ts")
    assert (front_ts.version, front_ts.source, front_ts.target) == (
        "5.6", "set by the user for frontend/", "ES2022")
    assert ctx.file_language(other / "a.ts").version == "5.0"
    assert ctx.language("typescript").version == "5.0"


def test_folder_entries_parse_and_stay_inside_the_project():
    assert toolchains.parse_language_entry("frontend/=typescript@5.6") == (
        "frontend", "typescript", "5.6")
    assert toolchains.parse_toolchain_spec("frontend/node=/opt/node") == (
        "frontend", "javascript", "/opt/node")
    with pytest.raises(ValueError, match="inside the project"):
        toolchains.parse_language_entry("../x/=python@3.12")
    with pytest.raises(ValueError, match="relative to the project"):
        toolchains.parse_language_entry("/etc/=python@3.12")


def test_the_config_takes_a_table_keyed_by_folder(tmp_path):
    cfg = tmp_path / ".localcoder"
    cfg.mkdir()
    exe = sys.executable.replace("\\", "/")
    (cfg / "config.toml").write_text(
        '[language]\n"." = "python@3.13"\nfrontend = ["typescript@5.6"]\n'
        f'[toolchains.backend]\npython = "{exe}"\n')
    ctx = session_context(tmp_path, trusted=False)
    assert set(ctx.settings.config_languages) == {
        ("", "python", "3.13"), ("frontend", "typescript", "5.6")}
    assert any("backend/python" in n and "ignored" in n for n in ctx.notes)
    trusted = session_context(tmp_path, trusted=True)
    assert trusted.toolchain_for("backend/x.py", "python") is not None
    assert trusted.toolchain_for("", "python") is None


def test_run_tests_in_a_part_runs_that_parts_runner_there(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    front, _ = _monorepo(tmp_path)
    (front / "package.json").write_text('{"scripts": {"test": "jest"}}')
    seen = []

    class Done:
        not_found = cancelled = timed_out = False
        error = None
        returncode, stdout, stderr = 0, "ok", ""

    monkeypatch.setattr(shell, "run_subprocess",
                        lambda cmd, cwd, **k: seen.append((cmd, cwd)) or Done())
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    result = shell.tool_run_tests(tmp_path, path="frontend/src")
    assert result.ok, result.output
    assert result.output.startswith("<folder>frontend/</folder>")
    cmd, cwd = seen[-1]
    assert Path(cwd) == front.resolve() and "npm" in cmd[0] and cmd[-1] == "src"


def test_no_runner_at_the_top_names_the_parts(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text("{}")
    result = shell.tool_run_tests(tmp_path)
    assert not result.ok and "web/" in result.output and "path=<part>" in result.output


def test_the_agent_appends_the_part_note_to_a_file_tool_result(tmp_path):
    from types import SimpleNamespace

    from localm.plugins.coder.agent.execution import _ExecutionMixin
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder.tools import ToolResult
    front, _ = _monorepo(tmp_path)
    agent = SimpleNamespace(language_context=resolve_context(tmp_path), cwd=tmp_path)
    call = ToolCall(name="read_file", args={"path": "frontend/src/app.ts"}, raw="", start=0, end=0)
    first = _ExecutionMixin._with_language_note(agent, call, ToolResult.success("body"))
    again = _ExecutionMixin._with_language_note(agent, call, ToolResult.success("body"))
    assert str(first.output).endswith("[frontend/: TypeScript 5 (target ES2022, Node 22)]")
    assert str(again.output) == "body"


def _gui_app(tmp_path, monkeypatch, project):
    from fastapi import FastAPI

    import localm.config as _cfg
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch_model,
               active_model=lambda: "m")
    app.state.root_dir = str(project)
    return app, {"Authorization": "Bearer ownersecret"}


def test_the_setup_routes_list_the_parts_and_read_a_toolchains_version(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    _no_pythons(monkeypatch)
    project = tmp_path / "mono"
    project.mkdir()
    front, back = _monorepo(project)
    (project / "pyproject.toml").unlink()
    app, owner = _gui_app(tmp_path, monkeypatch, project)
    with TestClient(app) as client:
        data = client.get("/api/coder/languages", headers=owner,
                          params={"cwd": str(project)}).json()
        assert data["authorized"] is True and data["detected"] == []
        parts = {p["folder"]: [d["label"] for d in p["detected"]] for p in data["parts"]}
        assert parts == {"frontend": ["TypeScript 5 (target ES2022, Node 22)"],
                         "services/api": ["Python 3.99"]}
        ok = client.post("/api/coder/languages/probe", headers=owner,
                         json={"language": "python", "path": sys.executable})
        assert ok.status_code == 200 and ok.json()["version"].startswith(_OWN)
        wrong = client.post("/api/coder/languages/probe", headers=owner,
                            json={"language": "go", "path": sys.executable})
        assert wrong.status_code == 400 and "which is not Go" in wrong.json()["detail"]


def test_the_setup_route_says_which_languages_take_a_program(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    _no_pythons(monkeypatch)
    project = tmp_path / "scripts"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "x"\n')
    for number in range(5):
        (project / f"s{number}.sh").write_text("echo\n")
    app, owner = _gui_app(tmp_path, monkeypatch, project)
    with TestClient(app) as client:
        data = client.get("/api/coder/languages", headers=owner, params={"cwd": str(project)}).json()
    assert [(d["name"], d["toolchain"]) for d in data["detected"]] == [("python", True), ("shell", False)]


# --------------------------------------------------------------------------- #
#  Review fixes                                                                 #
# --------------------------------------------------------------------------- #

def _python_with_tests(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n')
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("def test_a():\n    pass\n")


def test_a_makefile_or_cmake_in_a_python_project_keeps_pytest(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test
    _fake_tools(monkeypatch, "make", "cmake", "ctest")
    _python_with_tests(tmp_path)
    (tmp_path / "Makefile").write_text("test:\n\tpytest\n")
    (tmp_path / "CMakeLists.txt").write_text("project(ext)\n")
    kind, command = _detect_test(tmp_path)
    assert kind == "python" and "pytest" in command


def test_a_build_tool_that_cannot_run_falls_through_to_the_next(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test
    _fake_tools(monkeypatch, "make")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "Makefile").write_text("check:\n\techo ok\n")
    kind, plan = _detect_test(tmp_path)
    assert kind == "plan" and plan.runner == "make"


def test_a_package_json_without_a_test_script_yields_to_maven(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test
    _fake_tools(monkeypatch, "mvn", "npm")
    (tmp_path / "pom.xml").write_text("<project/>")
    (tmp_path / "package.json").write_text('{"scripts": {"build": "vite build"}}')
    kind, plan = _detect_test(tmp_path)
    assert kind == "plan" and plan.runner == "maven"


def test_a_c_project_with_a_helper_script_runs_make(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.shell import _detect_test
    _fake_tools(monkeypatch, "make")
    (tmp_path / "Makefile").write_text("test:\n\t./run\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "gen.py").write_text("print(1)\n")
    kind, plan = _detect_test(tmp_path)
    assert kind == "plan" and plan.runner == "make"


def test_a_part_without_a_python_version_takes_the_enclosing_projects(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = "==3.99.*"\n')
    web = tmp_path / "web"
    (web / "scripts").mkdir(parents=True)
    (web / "package.json").write_text("{}")
    (web / "scripts" / "gen.py").write_text("x = 1\n")
    ctx = resolve_context(tmp_path)
    judge = ctx.python_judge(web / "scripts" / "gen.py")
    assert (judge.kind, judge.target) == ("fallback", "3.99")
    assert ctx.file_note(web / "scripts" / "gen.py") == "[web/: JavaScript]"


def test_an_auxiliary_build_file_does_not_make_a_part(tmp_path):
    from localm.plugins.coder.tools.shell import _part_of
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.9"\n')
    for folder, name in (("docs", "requirements.txt"), ("scripts", "Makefile"),
                         ("tests", "requirements.txt")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_text("x\n")
    (tmp_path / "tests" / "unit").mkdir()
    (tmp_path / "tests" / "unit" / "test_a.py").write_text("def test_a():\n    pass\n")
    ctx = resolve_context(tmp_path)
    assert langdetect.find_subprojects(tmp_path) == []
    assert ctx.scope(tmp_path / "docs" / "conf.py").folder == ""
    assert ctx.language("python", tmp_path / "scripts" / "x.py").version == "3.9"
    assert _part_of(tmp_path, "tests/unit/test_a.py") is None


def test_a_folder_with_only_an_auxiliary_file_is_still_a_project_on_its_own(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / ".python-version").write_text("3.99\n")
    ctx = resolve_context(tmp_path)
    assert langdetect.find_subprojects(tmp_path) == ["tool"]
    assert ctx.language("python", tool / "x.py").version == "3.99"


def test_the_fallback_still_refuses_what_no_python_parses(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, "==3.99.*")
    with using_context(ctx):
        broken = tool_edit_file(tmp_path, "m.py", "    return 1\n", "    return (1\n")
        modern = tool_edit_file(tmp_path, "m.py", "    return 1\n", _PY314_ONLY)
    assert not broken.ok and "was never closed" in broken.output
    assert modern.ok, modern.output


def test_a_checker_with_no_answer_still_refuses_what_no_python_parses(tmp_path, monkeypatch):
    from localm.plugins.coder import pycheck
    fake = Toolchain("python", sys.executable, "3.99.0", "test")
    monkeypatch.setattr(toolchains, "installed_pythons", lambda refresh=False, exclude=None: (fake,))

    def no_answer(*args, **kwargs):
        raise pycheck.CheckUnavailable("the checker did not answer")

    monkeypatch.setattr(pycheck, "compile_with", no_answer)
    ctx = _project(tmp_path, "==3.99.*")
    assert ctx.python_judge().kind == "exact"
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", "    return (1\n")
    assert not result.ok and "was never closed" in result.output


def test_the_python_scan_never_runs_a_program_from_the_current_folder(tmp_path, monkeypatch):
    planted = tmp_path / ("py.exe" if sys.platform == "win32" else "py")
    planted.write_text("")
    planted.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.curdir)
    assert toolchains._which("py") is None
    monkeypatch.setenv("PATH", str(tmp_path))
    assert toolchains._which("py") is None
    monkeypatch.chdir(tmp_path.parent)
    assert os.path.normcase(toolchains._which("py")) == os.path.normcase(str(planted))


def test_installing_python_runs_uv_with_its_files_in_localms_home(tmp_path, monkeypatch):
    import subprocess
    calls = []
    home = tmp_path / "home" / "toolchains"

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(toolchains.subprocess, "run", run)
    monkeypatch.setattr(toolchains, "python_install_refusal", lambda: None)
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: home)
    monkeypatch.setattr("localm.uv_tool.own_uv", lambda root: "/bin/uv")
    monkeypatch.setattr(toolchains, "_home_pythons", lambda: [("3.12.1", "/x/other"), ("3.11.9", "/x/python")])
    assert toolchains.install_python("3.11") == Toolchain("python", "/x/python", "3.11.9", "localm home")
    (argv, kwargs), = calls
    assert {"--no-config", "--no-bin", "--no-registry"} <= set(argv)
    assert argv[argv.index("--install-dir") + 1] == str(home / "python")
    assert argv[argv.index("--cache-dir") + 1] == str(home / "uv-cache")
    assert kwargs["cwd"] == str(home / "python")


def test_a_formatter_failure_without_a_location_is_not_a_syntax_error():
    with pytest.raises(OSError) as caught:
        syntaxcheck._run_formatter(
            [sys.executable, "-c",
             "import sys; sys.stderr.write('error: invalid edition 2024'); sys.exit(1)"], "x")
    assert "invalid edition 2024" in str(caught.value)


def test_cmake_presets_with_nothing_configured_are_no_oracle(tmp_path, monkeypatch):
    from localm.plugins.coder import verify
    _fake_tools(monkeypatch, "cmake", "ctest")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "CMakePresets.json").write_text(
        '{"version": 6, "configurePresets": [{"name": "dev", "binaryDir": "out"}],'
        ' "testPresets": [{"name": "t", "configurePreset": "dev"}]}')
    assert verify.detect_verify_command(tmp_path) is None
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    assert "--preset" in verify.detect_verify_command(tmp_path)


def test_the_oracle_uses_the_sessions_language_and_toolchain_environment(tmp_path, monkeypatch):
    from localm.plugins.coder import verify
    _fake_tools(monkeypatch, "mvn", "npm")
    (tmp_path / "pom.xml").write_text("<project/>")
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.test.js").write_text("test('a', () => {});\n")
    ctx = resolve_context(tmp_path, toolchains.settings_from_values(["java"]))
    assert "npm" in str(verify.detect_verify_command(tmp_path))
    assert "mvn" in str(verify.detect_verify_command(tmp_path, ctx))
    plan = testrunners.TestPlan("maven", (("test", ("mvn", "test")),),
                                env={"JAVA_HOME": "/opt/jdk"})
    command = testrunners.plan_as_command(plan)
    assert isinstance(command, str) and "JAVA_HOME" in command and "/opt/jdk" in command


def test_project_text_reaches_the_prompt_on_one_short_line(tmp_path):
    spec = ">=3.9" + ",!=3.9.1" * 200
    (tmp_path / "pyproject.toml").write_text(f'[project]\nrequires-python = "{spec}"\n')
    (lang,) = detect_languages(tmp_path)
    assert lang.version == "3.9"
    assert len(lang.source) <= 120 and "\n" not in lang.source
    assert len(resolve_context(tmp_path).context_line()) < 300


def test_a_toolchain_on_a_network_share_is_refused_by_the_gui(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    project = tmp_path / "p"
    project.mkdir()
    app, owner = _gui_app(tmp_path, monkeypatch, project)
    with TestClient(app) as client:
        response = client.post("/api/coder/sessions", headers=owner, json={
            "cwd": str(project), "toolchains": {"python": r"\\server\share\python.exe"}})
    assert response.status_code == 400
    assert "UNC" in response.json()["detail"]


def test_a_part_under_a_folder_with_only_a_makefile_is_listed(tmp_path):
    (tmp_path / "Makefile").write_text("all:\n\techo\n")
    (tmp_path / "svc" / "api").mkdir(parents=True)
    (tmp_path / "svc" / "api" / "requirements.txt").write_text("flask\n")
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text("{}")
    ctx = resolve_context(tmp_path)
    assert sorted(langdetect.find_subprojects(tmp_path)) == ["svc/api", "web"]
    assert ctx.scope(tmp_path / "svc" / "api" / "app.py").folder == "svc/api"


def test_the_npm_init_stub_is_not_a_test_script(tmp_path):
    from localm.plugins.coder.tools.shell import _detect_test
    _python_with_tests(tmp_path)
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}')
    kind, command = _detect_test(tmp_path)
    assert kind == "python" and "pytest" in command


def test_a_gui_session_and_the_doctor_order_runners_by_the_language(tmp_path, monkeypatch):
    from localm.plugins.coder.doctor import check_verify
    from localm.plugins.coder.sessions import CoderSession
    _fake_tools(monkeypatch, "mvn", "npm")
    (tmp_path / "pom.xml").write_text("<project/>")
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.test.js").write_text("test('a', () => {});\n")
    ctx = resolve_context(tmp_path, toolchains.settings_from_values(["java"]))
    assert "npm" in str(CoderSession._detect_verify(tmp_path))
    assert "mvn" in str(CoderSession._detect_verify(tmp_path, ctx))
    assert "mvn" in check_verify(tmp_path, language_context=ctx).detail
    (tmp_path / ".localcoder").mkdir()
    (tmp_path / ".localcoder" / "config.toml").write_text('language = "java"\n')
    assert "mvn" in check_verify(tmp_path).detail



# --------------------------------------------------------------------------- #
#  Multi-module builds                                                          #
# --------------------------------------------------------------------------- #

class _Done:
    not_found = cancelled = timed_out = False
    error = None
    returncode, stdout, stderr = 0, "ok", ""


def _record_runs(monkeypatch):
    from localm.plugins.coder.tools import shell
    seen = []
    monkeypatch.setattr(shell, "run_subprocess",
                        lambda cmd, cwd, **k: seen.append((cmd, cwd)) or _Done())
    return seen


def test_a_cmake_subdirectory_runs_its_tests_from_the_root_build(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "CMakeLists.txt").write_text(
        "project(p CXX)\nenable_testing()\nadd_subdirectory(tests)\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "CMakeLists.txt").write_text("add_test(NAME t COMMAND t)\n")
    _fake_tools(monkeypatch, "cmake", "ctest")
    seen = _record_runs(monkeypatch)
    assert langdetect.find_subprojects(tmp_path) == []
    result = shell.tool_run_tests(tmp_path, path="tests")
    assert result.ok, result.output
    assert "<folder>" not in result.output
    assert [Path(cwd) for _, cwd in seen] == [tmp_path] * 3
    configure, _build, test = (cmd for cmd, _ in seen)
    assert configure[1:] == ["-S", ".", "-B", "build"]
    assert test[1:3] == ["--test-dir", "build/tests"]
    assert not (tmp_path / "tests" / "build").exists()


def test_a_gradle_subproject_runs_through_the_root_wrapper(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "settings.gradle").write_text("include 'app'\n")
    (tmp_path / "build.gradle").write_text("")
    wrapper = tmp_path / ("gradlew.bat" if sys.platform == "win32" else "gradlew")
    wrapper.write_text("")
    (tmp_path / "app" / "src").mkdir(parents=True)
    (tmp_path / "app" / "build.gradle").write_text("plugins { id 'java' }\n")
    _fake_tools(monkeypatch)
    seen = _record_runs(monkeypatch)
    assert langdetect.find_subprojects(tmp_path) == []
    result = shell.tool_run_tests(tmp_path, path="app/src")
    assert result.ok, result.output
    (cmd, cwd), = seen
    if isinstance(cmd, str):
        assert str(wrapper.resolve()) in cmd and ":app:test" in cmd
    else:
        assert cmd[0] == str(wrapper.resolve()) and cmd[1] == ":app:test"
    assert Path(cwd) == tmp_path


def test_a_maven_module_runs_from_the_parent_pom(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "pom.xml").write_text("<project><modules><module>core</module>"
                                      "</modules></project>")
    test_dir = tmp_path / "core" / "src" / "test" / "java"
    test_dir.mkdir(parents=True)
    (tmp_path / "core" / "pom.xml").write_text("<project/>")
    (test_dir / "CoreTest.java").write_text("class CoreTest {}\n")
    _fake_tools(monkeypatch, "mvn")
    seen = _record_runs(monkeypatch)
    assert langdetect.find_subprojects(tmp_path) == []
    result = shell.tool_run_tests(tmp_path, path="core/src/test/java/CoreTest.java")
    assert result.ok, result.output
    (cmd, cwd), = seen
    assert Path(cwd) == tmp_path
    assert cmd[cmd.index("-pl") + 1] == "core" and "-am" in cmd and "test" in cmd and cmd[-1] == "-Dtest=CoreTest"


def test_a_folder_with_a_build_of_its_own_stays_a_part(tmp_path):
    (tmp_path / "pom.xml").write_text("<project/>")
    (tmp_path / "settings.gradle").write_text("include 'app'\n")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "settings.gradle").write_text("")
    (tmp_path / "tools" / "build.gradle").write_text("")
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "package.json").write_text("{}")
    assert sorted(langdetect.find_subprojects(tmp_path)) == ["tools", "web"]


# --------------------------------------------------------------------------- #
#  Toolchain version beside the language version                                #
# --------------------------------------------------------------------------- #

def test_a_compiler_is_named_beside_the_standard_never_as_it(tmp_path, monkeypatch):
    compiler = tmp_path / ("g++.exe" if sys.platform == "win32" else "g++")
    compiler.write_text("")
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: "13.2.0")
    (tmp_path / "CMakeLists.txt").write_text("set(CMAKE_CXX_STANDARD 17)\n")
    ctx = resolve_context(tmp_path, toolchains.settings_from_values(
        (), {"cpp": str(compiler)}))
    lang = ctx.language("cpp")
    assert (lang.version, lang.toolchain) == ("17", "compiler g++ 13.2.0")
    assert lang.label() == "C++17, compiler g++ 13.2.0"
    typed = resolve_context(tmp_path, toolchains.settings_from_values(
        "cpp@20", {"cpp": str(compiler)}))
    assert typed.language("cpp").version == "20"
    assert not any("13.2.0" in note for note in typed.notes)


def test_rustfmt_gets_an_edition_never_a_compiler_version(tmp_path, monkeypatch):
    from localm.plugins.coder import syntaxcheck
    seen = []
    monkeypatch.setattr(syntaxcheck, "_run_formatter",
                        lambda argv, text: seen.append(argv) or [])
    rustc = tmp_path / ("rustc.exe" if sys.platform == "win32" else "rustc")
    rustc.write_text("")
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: "1.80.0")
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "a"\nedition = "2018"\n')
    ctx = resolve_context(tmp_path, toolchains.settings_from_values((), {"rust": str(rustc)}))
    monkeypatch.setattr(ctx, "tool", lambda lang, name, path=None: "/bin/rustfmt")
    syntaxcheck._toolchain_note("rust", tmp_path / "a.rs", "fn main() {}\n", ctx)
    argv, = seen
    assert argv[argv.index("--edition") + 1] == "2018"


# --------------------------------------------------------------------------- #
#  Restricted sessions run no toolchain                                         #
# --------------------------------------------------------------------------- #

def test_a_restricted_session_runs_no_project_toolchain(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: ran.append(path) or "3.12.1")
    settings = LanguageSettings(config_toolchains=(("", "python", sys.executable),))
    ctx = resolve_context(tmp_path, settings, trusted=True, restricted=True)
    assert ran == [] and ctx.user_toolchains == {}
    assert any("restricted session runs no program" in note for note in ctx.notes)
    with pytest.raises(ToolchainError, match="restricted"):
        resolve_context(tmp_path, toolchains.settings_from_values((), {"python": sys.executable}),
                        restricted=True)
    resolve_context(tmp_path, settings, trusted=True)
    assert ran == [sys.executable]


# --------------------------------------------------------------------------- #
#  extra_args reach a batch runner literally                                    #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe runs batch files on Windows only")
@pytest.mark.parametrize("runner", ["maven", "npm"])
def test_extra_args_reach_a_batch_runner_literally(tmp_path, monkeypatch, runner):
    from localm.plugins.coder.tools import shell
    tools = tmp_path / "tools"
    tools.mkdir()
    project = tmp_path / "p"
    project.mkdir()
    name = "mvn" if runner == "maven" else "npm"
    script = tools / f"{name}.cmd"
    script.write_text("@echo ARGS %*\r\n")
    monkeypatch.setattr(shell, "resolve_tool", lambda n, project=None: str(script))
    if runner == "maven":
        (project / "pom.xml").write_text("<project/>")
    else:
        (project / "package.json").write_text('{"scripts": {"test": "jest"}}')
    result = shell.tool_run_tests(project, runner=runner,
                                  extra_args="-Dtest=A#m1+m2 x&echo INJECTED")
    lines = [ln.strip() for ln in result.output.splitlines()]
    assert "INJECTED" not in lines, result.output
    assert any(ln.startswith("ARGS") and "-Dtest=A#m1+m2" in ln and "x&echo" in ln
               for ln in lines), result.output


# --------------------------------------------------------------------------- #
#  Nothing is run from inside the project                                      #
# --------------------------------------------------------------------------- #

def test_a_build_tool_in_the_project_folder_is_never_picked(tmp_path, monkeypatch):
    from localm.plugins.coder.testrunners import NotRunnable, build_plan
    suffix = ".exe" if sys.platform == "win32" else ""
    project = tmp_path / "p"
    tools = tmp_path / "tools"
    for folder in (project, tools):
        folder.mkdir()
        for name in ("cmake", "ctest"):
            exe = folder / (name + suffix)
            exe.write_text("")
            exe.chmod(0o755)
    (project / "CMakeLists.txt").write_text("project(p)\n")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))
    with pytest.raises(NotRunnable):
        build_plan("cmake", project)
    monkeypatch.setenv("PATH", os.pathsep.join([str(project), str(tools)]))
    plan = build_plan("cmake", project)
    assert all(Path(argv[0]).parent == tools for _, argv in plan.steps)


def test_the_python_scan_never_runs_a_python_inside_the_project(tmp_path, monkeypatch):
    project = tmp_path / "p"
    scripts = project / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    scripts.mkdir(parents=True)
    for name in ("python", "python3", "py"):
        exe = scripts / (name + (".exe" if sys.platform == "win32" else ""))
        exe.write_text("")
        exe.chmod(0o755)
    ran = []
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: ran.append(path) or "3.12.1")
    monkeypatch.setattr(toolchains, "_run", lambda argv, **k: ran.append(argv[0]) or (0, ""))
    monkeypatch.setattr(toolchains, "_uv_pythons", lambda exclude=None: [])
    monkeypatch.setattr(toolchains, "_home_pythons", lambda: [])
    monkeypatch.setenv("PATH", str(scripts))
    assert toolchains.installed_pythons(refresh=True, exclude=project) == ()
    assert ran == []


# --------------------------------------------------------------------------- #
#  A tree-sitter that cannot load is said                                       #
# --------------------------------------------------------------------------- #

def test_a_tree_sitter_that_cannot_load_is_a_warning_and_a_note(tmp_path, monkeypatch, caplog):
    import logging

    from localm.plugins.coder import syntaxcheck
    from localm.plugins.coder.doctor import check_syntax
    from localm.plugins.coder.toolchains import PythonJudge

    def broken(key):
        raise ValueError("Incompatible Language version 99")

    monkeypatch.setattr(grammars, "_loaded", {})
    monkeypatch.setattr(grammars, "_load_errors", {})
    monkeypatch.setattr(grammars, "_grammar", broken)
    with caplog.at_level(logging.WARNING):
        note = syntaxcheck.python_fallback_note(
            tmp_path / "m.py", "def f(:\n", PythonJudge("fallback", None, "3.99", "not installed"))
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("cannot be loaded" in m and "no longer refused" in m for m in warned), warned
    assert note and "was not refused" in note
    check = check_syntax()
    assert check.status == "warn" and "Incompatible Language version 99" in check.detail


# --------------------------------------------------------------------------- #
#  The GUI's language lookup is bounded                                         #
# --------------------------------------------------------------------------- #

def test_the_parts_walk_is_bounded_and_skips_a_drive_root(tmp_path, monkeypatch):
    monkeypatch.setattr(langdetect, "_PARTS_SCAN_LIMIT", 5)
    for i in range(12):
        (tmp_path / f"d{i:02}" / "x").mkdir(parents=True)
    (tmp_path / "d11" / "x" / "package.json").write_text("{}")
    assert langdetect.find_subprojects(tmp_path) == []
    monkeypatch.setattr(langdetect, "_PARTS_SCAN_LIMIT", 400)
    langdetect._parts_cache.clear()
    assert langdetect.find_subprojects(tmp_path) == ["d11/x"]
    drive = Path(os.path.abspath(os.sep))
    assert langdetect.find_subprojects(drive) == []


# --------------------------------------------------------------------------- #
#  uv and the external checker                                                  #
# --------------------------------------------------------------------------- #

def test_uv_lists_pythons_without_its_config_and_with_its_cache_in_the_home(tmp_path,
                                                                           monkeypatch):
    home = tmp_path / "home" / "toolchains"
    seen = []
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: home)
    monkeypatch.setattr("localm.uv_tool.own_uv", lambda root: "/bin/uv")
    monkeypatch.setattr(toolchains, "_run", lambda argv, **k: seen.append(argv) or (0, "[]"))
    assert toolchains._uv_pythons() == []
    argv, = seen
    assert argv[:3] == ["/bin/uv", "python", "list"] and "--no-config" in argv
    assert argv[argv.index("--cache-dir") + 1] == str(home / "uv-cache")
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: None)
    assert toolchains._uv_pythons() == [] and len(seen) == 1


def test_an_interpreter_of_another_version_judges_edits_through_the_checker(tmp_path,
                                                                           monkeypatch):
    from localm.plugins.coder import pycheck
    fake = Toolchain("python", sys.executable, "3.99.0", "test")
    monkeypatch.setattr(toolchains, "installed_pythons",
                        lambda refresh=False, exclude=None: (fake,))
    real = pycheck.compile_with
    used = []
    monkeypatch.setattr(pycheck, "compile_with",
                        lambda exe, *a, **k: used.append(exe) or real(exe, *a, **k))
    ctx = _project(tmp_path, "==3.99.*")
    judge = ctx.python_judge()
    assert (judge.kind, judge.interpreter) == ("exact", fake)
    with using_context(ctx):
        good = tool_edit_file(tmp_path, "m.py", "    return 1\n", "    return 2\n")
        bad = tool_edit_file(tmp_path, "m.py", "    return 2\n", "    return (2\n")
    assert good.ok, good.output
    assert not bad.ok and "Python syntax error" in bad.output
    assert used and set(used) == {sys.executable}



def _link_to(target: Path, link: Path) -> bool:
    """Make *link* a junction (Windows) or symlink to the folder *target*;
    False when this system does not allow it."""
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    return True


def test_a_project_folder_spelled_differently_on_path_is_still_skipped(tmp_path, monkeypatch):
    project = tmp_path / "Proj"
    tools = project / "bin"
    tools.mkdir(parents=True)
    exe = tools / ("cmake.exe" if sys.platform == "win32" else "cmake")
    exe.write_text("")
    exe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    entries = [str(tools) + os.sep]
    if sys.platform == "win32":
        entries += [str(tools).upper(), str(tools).replace("\\", "/"),
                    toolchains._short_name(str(tools)) or str(tools)]
    for entry in entries:
        monkeypatch.setenv("PATH", entry)
        assert toolchains.find_tool("cmake", project) is None, entry
    monkeypatch.setenv("PATH", str(tools))
    assert toolchains.find_tool("cmake", tmp_path / "elsewhere") is not None
    link = tmp_path / "opened-through"
    if not _link_to(project, link):
        pytest.skip("this system does not allow a folder link")
    assert toolchains.find_tool("cmake", link) is None



# --------------------------------------------------------------------------- #
#  The 3.14 edit a small model was refused                                      #
# --------------------------------------------------------------------------- #

def test_the_314_except_form_is_applied_without_a_314_interpreter(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, ">=3.14")
    assert ctx.python_judge().kind == "fallback"
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", _PY314_ONLY)
    assert result.ok, result.output
    assert "except ValueError, TypeError:" in (tmp_path / "m.py").read_text()


def test_a_refused_edit_says_the_file_is_unchanged_after_the_text_it_shows(tmp_path):
    (tmp_path / "m.py").write_text("def f():\n    return 1\n")
    with using_context(resolve_context(tmp_path)):
        result = tool_edit_file(tmp_path, "m.py", "    return 1\n", "    return (1\n")
    assert not result.ok
    out = result.output
    assert out.startswith("Edit NOT applied - m.py is unchanged")
    assert "this text is NOT in the file" in out
    assert out.rstrip().endswith(
        "m.py still has its old text there. A next edit must match the old text, "
        "not the text above.")
    assert (tmp_path / "m.py").read_text() == "def f():\n    return 1\n"


def test_the_repeat_breakers_file_check_uses_the_sessions_language(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from localm.plugins.coder.agent.execution import _ExecutionMixin
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, ">=3.14")
    (tmp_path / "m.py").write_text("def f():\n" + _PY314_ONLY)
    agent = SimpleNamespace(patch_mode=False, language_context=ctx)
    assert _ExecutionMixin._file_problem(agent, tmp_path / "m.py") == ""



# --------------------------------------------------------------------------- #
#  Second review round                                                          #
# --------------------------------------------------------------------------- #

def test_an_installed_python_is_seen_by_every_project_at_once(tmp_path, monkeypatch):
    import subprocess
    home = tmp_path / "home" / "toolchains"
    project = tmp_path / "p"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nrequires-python = "==3.11.*"\n')
    folder = home / "python" / "cpython-3.11"
    exe = folder / ("python.exe" if sys.platform == "win32" else "bin/python3")
    real_probe = toolchains.probe_version
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: home)
    monkeypatch.setattr(toolchains, "_py_launcher", lambda exclude=None: [])
    monkeypatch.setattr(toolchains, "_uv_pythons", lambda exclude=None: [])
    monkeypatch.setattr(toolchains, "_path_pythons",
                        lambda exclude=None: [(_OWN + ".0", sys.executable)])
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: (
        "3.11.9" if Path(path) == exe else real_probe(name, path)))
    monkeypatch.setattr(toolchains, "python_install_refusal", lambda: None)
    monkeypatch.setattr("localm.uv_tool.own_uv", lambda root: "/bin/uv")

    def uv_install(argv, **kwargs):
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(toolchains.subprocess, "run", uv_install)
    ctx = resolve_context(project)
    assert ctx.python_judge().kind == "fallback"
    assert toolchains.missing_python(ctx) == "3.11"
    toolchains.install_python("3.11")
    judge = ctx.python_judge()
    assert judge.kind == "exact" and Path(judge.interpreter.path) == exe
    assert toolchains.missing_python(ctx) is None


def test_a_scope_error_is_refused_without_the_projects_python(tmp_path, monkeypatch):
    _no_pythons(monkeypatch)
    ctx = _project(tmp_path, ">=3.14")
    assert ctx.python_judge().kind == "fallback"
    with using_context(ctx):
        result = tool_edit_file(tmp_path, "m.py", "def f():\n    return 1\n", "return 1\n")
        modern = tool_edit_file(tmp_path, "m.py", "def f():\n    return 1\n",
                                "def f():\n" + _PY314_ONLY)
    assert not result.ok and "'return' outside function" in result.output
    assert modern.ok, modern.output


def test_a_nested_build_file_that_is_no_module_is_named(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "pom.xml").write_text("<project><modules><module>core</module>"
                                      "</modules></project>")
    for name in ("core", "scratch"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "pom.xml").write_text("<project/>")
    _fake_tools(monkeypatch, "mvn")
    seen = _record_runs(monkeypatch)
    result = shell.tool_run_tests(tmp_path, path="scratch")
    assert not result.ok and seen == []
    assert "scratch/pom.xml is not a module of the root build" in result.output
    assert shell.tool_run_tests(tmp_path, path="core").ok


def test_the_parts_walk_counts_each_subfolder_it_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(langdetect, "_PARTS_SCAN_LIMIT", 10)
    for i in range(30):
        (tmp_path / f"d{i:02}").mkdir()
    (tmp_path / "d29" / "package.json").write_text("{}")
    reads = []
    real = langdetect._signature
    monkeypatch.setattr(langdetect, "_signature", lambda root, part=False: reads.append(root) or real(root, part))
    assert langdetect.find_subprojects(tmp_path) == []
    assert len(reads) <= 10



# --------------------------------------------------------------------------- #
#  Follow-ups                                                                   #
# --------------------------------------------------------------------------- #

def _programs(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        exe = folder / (name + (".cmd" if sys.platform == "win32" and name in ("npm", "yarn")
                                else ".exe" if sys.platform == "win32" else ""))
        exe.write_text("")
        exe.chmod(0o755)


def test_cargo_go_npm_and_yarn_are_never_taken_from_the_project(tmp_path, monkeypatch):
    from localm.plugins.coder import verify
    from localm.plugins.coder.tools import shell
    project, tools = tmp_path / "p", tmp_path / "tools"
    _programs(project, "cargo", "go", "npm", "yarn")
    _programs(tools, "cargo", "go", "npm", "yarn")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join([str(project), str(tools)]))
    (project / "Cargo.toml").write_text('[package]\nname = "p"\n')
    assert Path(shell._detect_test(project)[1][0]).parent == tools
    (project / "Cargo.toml").unlink()
    (project / "go.mod").write_text("module p\n")
    assert Path(shell._detect_test(project)[1][0]).parent == tools
    for manager in ("npm", "yarn"):
        assert Path(shell._js_test_command(project, manager)[0]).parent == tools
    monkeypatch.setenv("PATH", str(project))
    assert not any(verify._runner_available(n, project) for n in ("cargo", "go", "npm", "yarn"))


def test_a_path_entry_that_links_into_the_project_is_skipped(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    _programs(project / "bin", "cmake")
    _programs(tmp_path / "tools", "cmake")
    link = tmp_path / "linked-bin"
    if not _link_to(project / "bin", link):
        pytest.skip("this system does not allow a folder link")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([str(link), str(tmp_path / "tools")]))
    found = toolchains.find_tool("cmake", project)
    assert found is not None and Path(found).parent == tmp_path / "tools"


@pytest.mark.skipif(sys.platform != "win32", reason="the system folder is a Windows notion")
def test_a_program_in_the_system_folder_is_never_resolved(tmp_path, monkeypatch):
    system = tmp_path / "Windows"
    _programs(system, "cmake")
    monkeypatch.setenv("SystemRoot", str(system))
    monkeypatch.setenv("PATH", str(system))
    monkeypatch.chdir(tmp_path)
    resolved = []
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, *a, **k: resolved.append(p) or real(p, *a, **k))
    assert toolchains.find_tool("cmake", tmp_path / "p") is not None
    assert not [p for p in resolved if str(system).lower() in str(p).lower()]


def test_gradle_modules_come_from_the_settings_includes(tmp_path, monkeypatch):
    from localm.plugins.coder.testrunners import NotRunnable, build_plan
    (tmp_path / "settings.gradle").write_text(
        "rootProject.name = 'demo'\n// include 'stray'\ninclude 'app'\ninclude(':ext')\n"
        "project(':ext').projectDir = file('modules/x')\n")
    for name in ("app", "stray", "modules/x"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "build.gradle").write_text("")
    _fake_tools(monkeypatch, "gradle")
    plan = build_plan("gradle", tmp_path, subdir="modules/x")
    assert plan.steps[0][1][1] == ":ext:test"
    assert build_plan("gradle", tmp_path, subdir="app").steps[0][1][1] == ":app:test"
    with pytest.raises(NotRunnable, match="stray/build.gradle is not included"):
        build_plan("gradle", tmp_path, subdir="stray")


def test_cmake_modules_come_from_the_expanded_add_subdirectory(tmp_path, monkeypatch):
    from localm.plugins.coder.testrunners import NotRunnable, build_plan
    (tmp_path / "CMakeLists.txt").write_text(
        "project(p CXX)\nenable_testing()\nset(LIBDIR src/lib)\n"
        "add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${LIBDIR})\n")
    for name in ("src/lib", "other"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "CMakeLists.txt").write_text("")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    _fake_tools(monkeypatch, "cmake", "ctest")
    assert build_plan("cmake", tmp_path, subdir="src/lib").steps
    with pytest.raises(NotRunnable, match="other/CMakeLists.txt is not a module"):
        build_plan("cmake", tmp_path, subdir="other")


def test_the_tree_sitter_requirements_take_patch_releases_of_the_locked_version():
    import tomllib
    from packaging.requirements import Requirement
    from packaging.version import Version
    root = Path(__file__).resolve().parents[3]
    deps = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lock = {p["name"]: p["version"] for p in
            tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]}
    reqs = [Requirement(d) for d in deps["project"]["dependencies"]
            if d.startswith("tree-sitter")]
    assert len(reqs) == 16
    for req in reqs:
        locked = Version(lock[req.name])
        patch = f"{locked.major}.{locked.minor}.{locked.micro + 1}"
        minor = f"{locked.major}.{locked.minor + 1}.0"
        assert req.specifier.contains(str(locked)), req
        assert req.specifier.contains(patch), req
        assert not req.specifier.contains(minor), req



@pytest.mark.parametrize("runner,marker", [
    ("auto", ("Cargo.toml", '[package]\nname = "p"\n')),
    ("auto", ("go.mod", "module p\n")),
    ("auto", ("package.json", '{"scripts": {"test": "jest"}}')),
    ("cargo", None), ("go", None), ("npm", None), ("yarn", None),
])
def test_a_runner_only_in_the_project_is_never_run(tmp_path, monkeypatch, runner, marker):
    from localm.plugins.coder.tools import shell
    project = tmp_path / "p"
    _programs(project, "cargo", "go", "npm", "yarn")
    if marker:
        (project / marker[0]).write_text(marker[1])
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))
    seen = _record_runs(monkeypatch)
    result = shell.tool_run_tests(project, runner=runner)
    assert not result.ok and seen == []
    assert "is not installed: it is not on PATH outside the project folder" in result.output


@pytest.mark.parametrize("name,text", [
    ("settings.gradle.kts", 'include(\n    ":app",\n    ":lib",\n)\n'),
    ("settings.gradle", "include 'app',\n        'lib'\n"),
])
def test_a_gradle_include_over_several_lines_lists_every_module(tmp_path, monkeypatch,
                                                                 name, text):
    from localm.plugins.coder.testrunners import NotRunnable, build_plan
    (tmp_path / name).write_text(text)
    for folder in ("app", "lib", "stray"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "build.gradle").write_text("")
    _fake_tools(monkeypatch, "gradle")
    assert build_plan("gradle", tmp_path, subdir="lib").steps[0][1][1] == ":lib:test"
    with pytest.raises(NotRunnable, match="stray/build.gradle is not included"):
        build_plan("gradle", tmp_path, subdir="stray")


@pytest.mark.parametrize("text", [
    'def p = "demo"\ninclude "${p}-app"\n',
    "include ':e'\nproject(':e').projectDir = file('/opt/elsewhere')\n",
    "['demo-app'].each { include it }\n",
])
def test_a_gradle_settings_file_it_cannot_read_accepts_the_module(tmp_path, monkeypatch, text):
    from localm.plugins.coder.testrunners import build_plan
    (tmp_path / "settings.gradle").write_text(text)
    (tmp_path / "demo-app").mkdir()
    (tmp_path / "demo-app" / "build.gradle").write_text("")
    _fake_tools(monkeypatch, "gradle")
    assert build_plan("gradle", tmp_path, subdir="demo-app").steps[0][1][1] == ":demo-app:test"


def test_cmake_follows_each_branch_and_skips_bracket_comments(tmp_path, monkeypatch):
    from localm.plugins.coder.testrunners import NotRunnable, build_plan
    (tmp_path / "CMakeLists.txt").write_text(
        "project(p CXX)\nenable_testing()\nif(WIN32)\n  set(D win)\nelse()\n  set(D posix)\n"
        "endif()\nadd_subdirectory(${D})\n#[[\nadd_subdirectory(hidden)\n]]\n")
    for name in ("win", "posix", "hidden"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "CMakeLists.txt").write_text("")
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\n")
    _fake_tools(monkeypatch, "cmake", "ctest")
    assert build_plan("cmake", tmp_path, subdir="win").steps
    assert build_plan("cmake", tmp_path, subdir="posix").steps
    with pytest.raises(NotRunnable, match="hidden/CMakeLists.txt is not a module"):
        build_plan("cmake", tmp_path, subdir="hidden")


def test_a_program_whose_folder_cannot_be_resolved_counts_as_inside(tmp_path, monkeypatch,
                                                                   caplog):
    import logging
    _programs(tmp_path / "tools", "cmake")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "tools"))

    def refuse(path, *a, **k):
        raise OSError("cannot resolve")

    monkeypatch.setattr(os.path, "realpath", refuse)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert toolchains.find_tool("cmake", tmp_path / "p") is None
    assert "could not be resolved" in caplog.text
