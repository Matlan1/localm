# SPDX-License-Identifier: AGPL-3.0-or-later
"""The compile checks before the end of a run, what the end says about them, and what is told about each language."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import display, doctor, languages, predone_checks, project_checks, run_end
from localm.plugins.coder.cli import hooks_cli
from localm.plugins.coder.hook_trust import config_key, remember_checks
from localm.plugins.coder.languages.getting import SITES, comes_from
from localm.plugins.coder.predone_checks import check_places, configured_linters, run_checks
from localm.plugins.coder.testrunners import NotRunnable
from localm.plugins.coder.toolchains import LanguageSettings, resolve_context
from localm.plugins.coder.tools import shell
from tests.plugins.coder.test_session_test_gate import _call, _env, _make_agent, _run  # noqa: F401

COMPILE_CHECKS = True
_RECORDED = json.loads((Path(__file__).parents[2] / "fixtures" / "coder_compile_checks.json").read_text(encoding="utf-8"))
_CHECKS = {linter.name: linter for linter in languages.LINTERS if linter.compiles}
_SETTINGS = {"tsc": "tsconfig.json", "go vet": "go.mod", "cargo check": "Cargo.toml", "dotnet build": "x.csproj",
             "Maven compile": "pom.xml", "Gradle compile": "build.gradle", "CMake build": "CMakeLists.txt"}
_GO_ERROR = "# x\nvet: ./x.go:3:24: undefined: nope\n"
_TS_ERROR = "a.ts(1,7): error TS2322: Type 'string' is not assignable to type 'number'.\n"


def _put(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def compiler(monkeypatch):
    """Answers each start of a check with ``says[name]``, a ``(exit code, output)``, and lists the starts in ``ran``."""
    box = SimpleNamespace(says={}, ran=[], does=lambda cwd: None)

    def run(cwd, linter, argv, cancel, may_start, text=""):
        box.ran.append((linter.name, Path(cwd).name, argv))
        box.does(Path(cwd))
        code, output = box.says.get(linter.name, (0, ""))
        return SimpleNamespace(returncode=code, stdout=output.replace("{root}", Path(cwd).as_posix()), stderr="")
    monkeypatch.setattr(predone_checks, "_tool_command", lambda cwd, name, files, download=None: [name])
    monkeypatch.setattr(predone_checks, "_run", run)
    return box


# --- the seven programs --------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(_RECORDED))
def test_what_a_compiler_printed_is_read(tmp_path, compiler, name):
    case = _RECORDED[name]
    _put(tmp_path, {_SETTINGS[case["linter"]]: "", **dict.fromkeys(case["files"], "x\n")})
    compiler.says[case["linter"]] = case["exit"], case["output"]
    run = run_checks(tmp_path, case["files"])
    assert compiler.ran and run.findings == frozenset(case.get("findings", ()))
    if reason := case.get("not_run"):
        assert run.state == "unavailable" and reason.replace("{root}", tmp_path.resolve().as_posix())[:50] in run.notes[0]
    else:
        assert run.state == ("failed" if case["findings"] else "clean") and not run.notes
    assert bool(run.broken) is (bool(case.get("findings")) and _CHECKS[case["linter"]].compiles == "build")


@pytest.mark.parametrize("name", sorted(_CHECKS))
def test_each_check_is_set_up_by_the_project_and_reads_its_languages(tmp_path, name):
    assert name not in configured_linters(tmp_path)
    _put(tmp_path, {_SETTINGS[name]: ""})
    assert name in configured_linters(tmp_path)
    assert name in {case["linter"] for case in _RECORDED.values()}


@pytest.mark.parametrize("output", ["{root}/x.c:1:25: error: 'nope' undeclared\n", "D:/other/../x.c:1:25: note: nothing\n{root}/x.c:1:25: fatal error: y.h: No such file\n",
                                    "  {root}/x.c(1,25): error C2065: 'nope': undeclared identifier [D:\\b\\p.vcxproj]\n",
                                    "{root}/x.c(1): error C2065: 'nope': undeclared identifier\n"])
def test_a_c_compiler_of_any_platform_is_read(tmp_path, compiler, output):
    _put(tmp_path, {"CMakeLists.txt": "", "x.c": "x\n"})
    compiler.says["CMake build"] = 2, output
    run = run_checks(tmp_path, ["x.c"])
    assert run.broken and all(found.startswith("x.c: ") for found in run.findings)


def test_a_typescript_project_that_names_others_is_checked_with_them(tmp_path):
    _put(tmp_path, {"tsconfig.json": "{}"})
    args = ["tsc", *_CHECKS["tsc"].args]
    assert predone_checks._filled(tmp_path, args, ["a.ts"]) == ["tsc", "--noEmit", "--pretty", "false"]
    _put(tmp_path, {"tsconfig.json": '{"files": [], "references": [{"path": "lib"}]}'})
    assert predone_checks._filled(tmp_path, args, ["a.ts"])[1] == "-b"


def test_cmake_without_a_build_folder_is_not_checked(tmp_path, monkeypatch):
    _put(tmp_path, {"CMakeLists.txt": "", "x.c": "x\n"})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["cmake"])
    run = run_checks(tmp_path, ["x.c"])
    assert run.state == "unavailable" and "it needs a configured build folder" in run.notes[0]


# --- which problems count ------------------------------------------------------- #

@pytest.mark.parametrize("name, code, output, files, found", [
    ("tsc", 2, "b.ts(2,1): error TS2554: Expected 1 arguments, but got 0.\n", {"a.ts": "", "b.ts": "import { f } from './a'\n"}, {"b.ts"}),
    ("tsc", 2, "c.ts(2,1): error TS2554: Expected 1 arguments, but got 0.\n", {"a.ts": "", "c.ts": "import { f } from './d'\n"}, set()),
    ("tsc", 2, "node_modules/x/a.ts(2,1): error TS1: No.\n", {"a.ts": "", "node_modules/x/a.ts": "import '../../a'\n"}, set()),
    ("tsc", 2, "c.ts(2,1): error TS7005: No.\n", {"tsconfig.json": "{}", "c.ts": ""}, {"c.ts"}),
    ("go vet", 1, "vet: ./other/o.go:1:1: undefined: f\n", {"x.go": "", "other/o.go": ""}, {"other/o.go"}),
])
def test_an_error_in_an_unchanged_file_counts_when_the_change_can_cause_it(tmp_path, compiler, name, code, output, files, found):
    _put(tmp_path, {_SETTINGS[name]: "", **files})
    compiler.says[name] = code, output
    run = run_checks(tmp_path, [next(iter(files))])
    assert {finding.partition(": ")[0] for finding in run.findings} == found


@pytest.mark.parametrize("name, file, output", [
    ("Maven compile", "src/A.java", "[ERROR] /{root}/src/A.java:[3,5] cannot find symbol\n"),
    ("Gradle compile", "src/A.kt", "e: file:///{root}/src/A.kt:2:22 Return type mismatch.\n"),
])
def test_a_path_as_maven_and_kotlin_print_it_is_read(tmp_path, compiler, monkeypatch, name, file, output):
    """Maven and Kotlin print /D:/folder/file on Windows, Kotlin with %20 for a blank."""
    root = _put(tmp_path / "my project", {_SETTINGS[name]: "", file: "x\n"})
    path = root.resolve().as_posix().lstrip("/")
    compiler.says[name] = 1, output.replace("{root}", path if name == "Maven compile" else path.replace(" ", "%20"))
    run = run_checks(root, [file])
    assert run.broken and all(found.startswith(f"{file}: ") for found in run.broken), run


def test_a_drive_after_a_slash_is_a_drive(tmp_path, compiler):
    """Off Windows ``D:`` is the name of a folder."""
    file = "src/A.java" if os.name == "nt" else "D:/src/A.java"
    _put(tmp_path, {"pom.xml": "", file: "x\n"})
    named = (tmp_path.resolve() / file).as_posix() if os.name == "nt" else file
    compiler.says["Maven compile"] = 1, f"[ERROR] /{named}:[3,5] cannot find symbol\n"
    assert run_checks(tmp_path, [file]).broken == {f"{file}: cannot find symbol"}


def test_go_on_windows_names_itself_with_its_ending(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "", "x.go": ""})
    compiler.says["go vet"] = 1, "# x\nvet.exe: x.go:3:24: undefined: nope\n"
    assert run_checks(tmp_path, ["x.go"]).broken == {"x.go: undefined: nope"}


@pytest.mark.parametrize("above", ["build", "env", "dist", "target", "plain"])
@pytest.mark.parametrize("name, code, output", [
    ("cargo check", 101, "src/user.rs:1:1: error[E0425]: cannot find function\n"), ("tsc", 2, "src/user.ts(1,1): error TS2305: No export.\n")])
def test_the_folders_above_the_project_do_not_matter(tmp_path, compiler, above, name, code, output):
    end = "rs" if name == "cargo check" else "ts"
    root = _put(tmp_path / above / "proj", {_SETTINGS[name]: "", f"src/lib.{end}": "", f"src/user.{end}": "import { f } from './lib'\n"})
    compiler.says[name] = code, output
    assert {found.partition(": ")[0] for found in run_checks(root, [f"src/lib.{end}"]).findings} == {f"src/user.{end}"}


def test_an_error_outside_the_project_is_not_passed_over(tmp_path, compiler):
    _put(tmp_path, {"Cargo.toml": "[workspace]\n", "app/src/main.rs": "", "core/Cargo.toml": "", "core/src/lib.rs": ""})
    compiler.says["cargo check"] = 101, "app/src/main.rs:1:1: error[E0425]: cannot find function\n"
    run = run_checks(tmp_path / "core", ["src/lib.rs"])
    assert not run.findings and "the code does not compile, in files this task did not change: app/src/main.rs: error[E0425]" in run.notes[0]


@pytest.mark.parametrize("name, settings, changed", [
    ("cargo check", {"Cargo.toml": ""}, "Cargo.toml"), ("go vet", {"go.mod": ""}, "go.mod"), ("go vet", {"go.mod": "", "a.go": ""}, "gone.go"),
    ("dotnet build", {"x.csproj": ""}, "x.csproj"), ("CMake build", {"CMakeLists.txt": "", "a.cmake": ""}, "a.cmake"),
    ("Maven compile", {"pom.xml": ""}, "pom.xml"), ("tsc", {"tsconfig.json": ""}, "gone.ts")])
def test_a_build_file_or_a_deleted_file_is_a_change_too(tmp_path, compiler, name, settings, changed):
    _put(tmp_path, settings)
    run_checks(tmp_path, [changed])
    assert [started for started, *_ in compiler.ran] == [name]


def test_a_cargo_file_that_is_nested_too_deep_is_checked_in_its_own_folder(tmp_path):
    _put(tmp_path, {"Cargo.toml": "[workspace]\nmembers = " + "[" * 5000 + "]" * 5000 + "\n", "one/Cargo.toml": "", "one/a.rs": ""})
    assert [folder.name for folder in check_places(tmp_path, ["one/a.rs"])] == ["one"]


def test_a_text_file_starts_nothing(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "", "README.md": ""})
    assert run_checks(tmp_path, ["README.md", "gone.py"]).state == "unavailable" and not compiler.ran


@pytest.mark.parametrize("files, changed, places", [
    ({"ruff.toml": "", "backend/pyproject.toml": "", "backend/a.py": ""}, "backend/a.py", {"": "ruff"}),
    ({"ruff.toml": "", "backend/ruff.toml": "", "backend/pyproject.toml": "", "backend/a.py": ""}, "backend/a.py", {"backend": "ruff"}),
    ({"tsconfig.json": "", "packages/a/package.json": "{}", "packages/a/a.ts": ""}, "packages/a/a.ts", {"": "tsc"}),
    ({"Cargo.toml": '[workspace]\nmembers = ["crates/*"]\n', "crates/core/Cargo.toml": "", "crates/core/src/lib.rs": ""}, "crates/core/src/lib.rs", {"": "cargo check"}),
    ({"Cargo.toml": '[workspace]\nmembers = ["crates/*"]\nexclude = ["crates/old"]\n', "crates/old/Cargo.toml": "", "crates/old/a.rs": ""}, "crates/old/a.rs", {"crates/old": "cargo check"}),
    ({"Cargo.toml": '[workspace]\nmembers = ["a"]\n', "tool/Cargo.toml": "", "tool/a.rs": ""}, "tool/a.rs", {"tool": "cargo check"}),
    ({"Cargo.toml": '[workspace]\nmembers = ["in/*"]\n', "in/Cargo.toml": '[workspace]\nmembers = ["x"]\n', "in/x/Cargo.toml": "", "in/x/a.rs": ""}, "in/x/a.rs", {"in": "cargo check"}),
    ({"Cargo.toml": "[workspace\n", "tool/Cargo.toml": "", "tool/a.rs": ""}, "tool/a.rs", {"tool": "cargo check"}),
    ({"x.sln": '"lib\\lib.csproj"', "lib/lib.csproj": "", "lib/A.cs": ""}, "lib/A.cs", {"": "dotnet build"}),
    ({"x.sln": '"app\\app.csproj"', "app/app.csproj": "", "lib/lib.csproj": "", "lib/A.cs": ""}, "lib/A.cs", {"lib": "dotnet build"}),
    ({"Cargo.toml": "[package]\n", "tool/Cargo.toml": "", "tool/src/lib.rs": ""}, "tool/src/lib.rs", {"tool": "cargo check"}),
])
def test_a_check_runs_where_it_is_set_up(tmp_path, files, changed, places):
    _put(tmp_path, files)
    found = check_places(tmp_path, [changed])
    assert {folder.relative_to(tmp_path.resolve()).as_posix().strip("."): " ".join(names) for folder, names in found.items()} == places


@pytest.mark.parametrize("cmake, newer, runs", [("FetchContent_Declare(x)", True, False), ("FetchContent_Declare(x)", False, True),
                                                ("ExternalProject_Add(x)", False, False), ("add_library(x x.c)", True, True)])
def test_cmake_that_would_download_is_not_started(tmp_path, cmake, newer, runs):
    _put(tmp_path, {"CMakeLists.txt": cmake, "x.c": "", "build/CMakeCache.txt": f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path.resolve().as_posix()}\n"})
    os.utime(tmp_path / "build/CMakeCache.txt", (1e9, 1e9))
    os.utime(tmp_path / "CMakeLists.txt", (2e9, 2e9) if newer else (5e8, 5e8))
    args = ["cmake", *_CHECKS["CMake build"].args]
    if runs:
        assert predone_checks._filled(tmp_path.resolve(), args, ["x.c"]) == ["cmake", "--build", "build"]
    else:
        with pytest.raises(NotRunnable, match="fetches code from elsewhere"):
            predone_checks._filled(tmp_path.resolve(), args, ["x.c"])


_GO = "package x\n\ntype Price struct {\n\tNet int\n}\n\nfunc Total(net int) int {\n\treturn net\n}\n"


@pytest.mark.parametrize("old, new, user, counts", [
    ("return net", "return net + 1", "Total(1)", False), ("(net int) int", "(net,\n\ttax int) int", "Total(1)", True), ("Net int", "Net string", "p.Net", True),
    ("(net int) int", "(net,\n\ttax int) int", "Totals(1)", False), ("func Total", "func Sum", "Total(1)", True), (_GO, "", "Total(1)", True), (_GO, _GO, "Total(1)", False)])
def test_an_error_in_an_unchanged_file_counts_when_it_uses_what_was_declared_another_way(tmp_path, compiler, old, new, user, counts):
    _put(tmp_path, {"go.mod": "", "x.go": _GO.replace(old, new), "cmd/m.go": f"package main\n\nvar a = {user}\n"})
    compiler.says["go vet"] = 1, "# x\n# x/cmd\nvet: cmd/m.go:3:9: no\n"
    run = run_checks(tmp_path, ["x.go"], before=lambda rel: _GO)
    assert run.broken == ({"cmd/m.go: no"} if counts else set())
    assert run.notes == ([] if counts else ["go vet did not check x.go: the code does not compile, in files this task did not change: cmd/m.go: no"])


@pytest.mark.parametrize("changed, before", [("go.mod", "module x\n"), ("x.go", None)])
def test_after_a_changed_build_file_or_an_unknown_text_every_error_counts(tmp_path, compiler, changed, before):
    _put(tmp_path, {"go.mod": "module y\n", "x.go": _GO, "cmd/m.go": "package main\n"})
    compiler.says["go vet"] = 1, "vet: cmd/m.go:3:9: no\n"
    assert run_checks(tmp_path, [changed], before=lambda rel: before).broken == {"cmd/m.go: no"}


def test_after_a_build_file_that_is_code_itself_every_error_counts(tmp_path, compiler):
    _put(tmp_path, {"build.gradle.kts": "val version = 2\n", "src/main/java/A.java": "class A {}\n"})
    compiler.says["Gradle compile"] = 1, "{root}/src/main/java/A.java:1: error: cannot find symbol\n"
    assert run_checks(tmp_path, ["build.gradle.kts"], before=lambda rel: "val version = 1\n").broken == {"src/main/java/A.java: cannot find symbol"}


def test_a_linter_problem_in_an_old_line_is_told_once_in_each_part(tmp_path, compiler):
    _put(tmp_path, {f"{part}/{name}": text for part in ("a", "b") for name, text in {
        "pyproject.toml": "", "ruff.toml": "", "x.py": "x = 1\ny = 2\n"}.items()})
    compiler.says["ruff"] = 1, "x.py:1:1: E999 bad\n"
    seen, asked = {}, []
    task = (lambda rel: asked.append(rel) or "x = 1\n", seen)
    first = run_checks(tmp_path, ["a/x.py", "b/x.py"], task=task)
    assert set(first.once) == {"ruff in a/", "ruff in b/"} and not first.findings, first
    assert set(seen) == {("ruff", "a/x.py"), ("ruff", "b/x.py")} and set(asked) == {"a/x.py", "b/x.py"}
    assert not run_checks(tmp_path, ["a/x.py", "b/x.py"], task=task).once


def test_an_error_of_a_compiler_counts_in_an_old_line_too(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "", "x.go": _GO + "\nvar a = Total(1)\n"})
    compiler.says["go vet"] = 1, "vet: x.go:11:9: not enough arguments\n"
    seen = {}
    run = run_checks(tmp_path, ["x.go"], task=(lambda rel: _GO.replace("net int)", "net, b int)") + "\nvar a = Total(1)\n", seen))
    assert run.broken == {"x.go: not enough arguments"} and not run.once and not seen


def test_a_green_run_of_all_tests_has_built_the_code(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "", "tsconfig.json": "", "x.go": "", "a.ts": ""})
    run_checks(tmp_path, ["x.go", "a.ts"], compiled=True)
    assert [name for name, *_ in compiler.ran] == ["tsc"]


def test_each_part_of_the_project_is_checked_in_its_folder(tmp_path, compiler):
    _put(tmp_path, {"frontend/package.json": "{}", "frontend/tsconfig.json": "{}", "frontend/a.ts": "", "backend/go.mod": "", "backend/x.go": ""})
    compiler.says = {"tsc": (2, _TS_ERROR), "go vet": (1, _GO_ERROR)}
    run = run_checks(tmp_path, ["frontend/a.ts", "backend/x.go"])
    assert {(name, folder) for name, folder, _ in compiler.ran} == {("tsc", "frontend"), ("go vet", "backend")}
    assert {finding.partition(": ")[0] for finding in run.findings} == {"frontend/a.ts", "backend/x.go"}
    assert run.state == "failed" and set(run.tools) == {"tsc", "go vet"}
    assert {finding.partition(": ")[0] for finding in run.broken} == {"backend/x.go"} and "In backend/:\ngo vet:" in run.output


# --- what the program writes ----------------------------------------------------- #

@pytest.mark.parametrize("name, settings, held, file", [
    ("cargo check", "Cargo.toml", None, "src/lib.rs"), ("cargo check", "Cargo.toml", "old\n", "src/lib.rs"),
    ("tsc", "tsconfig.json", None, "a.ts"), ("tsc", "tsconfig.json", "old\n", "a.ts"),
])
def test_a_file_the_compiler_writes_is_put_back_and_its_result_counts(tmp_path, compiler, name, settings, held, file):
    written = "Cargo.lock" if name == "cargo check" else "tsconfig.tsbuildinfo"
    _put(tmp_path, {settings: "", file: "x\n", **({written: held} if held else {})})
    compiler.does = lambda cwd: (cwd / written).write_text("new\n", encoding="utf-8")
    compiler.says = {"cargo check": (101, "src/lib.rs:1:1: error[E0308]: mismatched types\n"), "tsc": (2, _TS_ERROR)}
    run = run_checks(tmp_path, [file])
    assert run.state == "failed" and not run.notes
    assert ((tmp_path / written).read_text(encoding="utf-8") if held else (tmp_path / written).exists()) == (held or False)


@pytest.mark.parametrize("held", ["old\n", None])
def test_a_file_that_another_program_holds_costs_nothing_that_was_found(tmp_path, compiler, monkeypatch, held):
    _put(tmp_path, {"Cargo.toml": "", "src/lib.rs": "x\n", **({"Cargo.lock": held} if held else {})})
    write, unlink = Path.write_bytes, Path.unlink

    def shut(real):
        def used(self, *args, **kwargs):
            if self.name == "Cargo.lock":
                raise PermissionError(13, "used by another program")
            return real(self, *args, **kwargs)
        return used

    def compiled(cwd):
        with open(cwd / "Cargo.lock", "w", encoding="utf-8") as lock:
            lock.write("new\n")
        monkeypatch.setattr(Path, "write_bytes", shut(write))
        monkeypatch.setattr(Path, "unlink", shut(unlink))
    compiler.does = compiled
    compiler.says["cargo check"] = 101, "src/lib.rs:1:1: error[E0308]: mismatched types\n"
    run = run_checks(tmp_path, ["src/lib.rs"])
    assert run.broken == {"src/lib.rs: error[E0308]: mismatched types"}
    assert "cargo check wrote Cargo.lock, and that could not be put back" in run.notes


def test_a_file_that_cannot_be_read_before_does_not_stop_the_check(tmp_path, compiler, monkeypatch):
    _put(tmp_path, {"Cargo.toml": "", "src/lib.rs": "x\n", "Cargo.lock": "old\n"})
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError(13, "held")) if self.name == "Cargo.lock" else real(self))
    compiler.says["cargo check"] = 101, "src/lib.rs:1:1: error[E0308]: mismatched types\n"
    assert run_checks(tmp_path, ["src/lib.rs"]).broken
    assert (tmp_path / "Cargo.lock").read_text(encoding="utf-8") == "old\n"


def test_the_lock_file_of_a_workspace_is_put_back(tmp_path, compiler):
    _put(tmp_path, {"Cargo.toml": '[workspace]\nmembers = ["one"]\n', "one/Cargo.toml": "", "one/src/lib.rs": "x\n"})
    compiler.does = lambda cwd: (tmp_path / "Cargo.lock").write_text("new\n", encoding="utf-8")
    run_checks(tmp_path, ["one/src/lib.rs"])
    assert compiler.ran and not (tmp_path / "Cargo.lock").exists()


def test_a_check_that_changes_another_file_does_not_count(tmp_path, compiler):
    _put(tmp_path, {"Cargo.toml": "", "src/lib.rs": "x\n"})
    compiler.does = lambda cwd: (cwd / "src/lib.rs").write_text("y\n", encoding="utf-8")
    compiler.says["cargo check"] = 101, "src/lib.rs:1:1: error[E0308]: mismatched types\n"
    run = run_checks(tmp_path, ["src/lib.rs"])
    assert not run.findings and "files changed while cargo check ran: src/lib.rs. It was asked about one of them" in run.notes[0]


def test_the_build_folder_of_cmake_is_its_own(tmp_path, compiler):
    _put(tmp_path, {"CMakeLists.txt": "", "x.c": "x\n", "cmake-build-debug/CMakeCache.txt": "CMAKE_HOME_DIRECTORY:INTERNAL=" + tmp_path.as_posix()})
    compiler.does = lambda cwd: (cwd / "cmake-build-debug/x.o").write_text("o", encoding="utf-8")
    compiler.says["CMake build"] = 2, "{root}/x.c:1:1: error: no\n"
    told = []
    run = run_checks(tmp_path, ["x.c"], wrote=lambda name, files: told.append(files))
    assert run.broken and not run.notes and not told


# --- with the real programs ------------------------------------------------------ #

@pytest.mark.parametrize("program, name, files, file", [
    ("go", "go vet", {"go.mod": "module x\n\ngo 1.21\n", "x.go": 'package x\n\nfunc f() int { return "a" }\n'}, "x.go"),
    ("cargo", "cargo check", {"Cargo.toml": '[package]\nname = "x"\nversion = "0.1.0"\nedition = "2021"\n', "src/lib.rs": 'pub fn f() -> i32 { "a" }\n'}, "src/lib.rs"),
    ("cmake", "CMake build", {"CMakeLists.txt": "cmake_minimum_required(VERSION 3.10)\nproject(x C)\nadd_library(x x.c)\n", "x.c": "int f(void) { return nope; }\n"}, "x.c"),
], ids=["go", "cargo", "cmake"])
def test_the_real_compiler_names_the_error_and_leaves_the_files(tmp_path, program, name, files, file):
    if shutil.which(program) is None:
        pytest.skip(f"{program} is not installed")
    _put(tmp_path, files)
    if program == "cmake" and subprocess.run(["cmake", "-S", ".", "-B", "build"], cwd=tmp_path, capture_output=True, timeout=300).returncode:
        pytest.skip("cmake finds no C compiler")
    run = run_checks(tmp_path, [file])
    assert run.broken and [finding.partition(": ")[0] for finding in run.findings] == [file], run
    assert run.tools == [name] and not run.notes
    assert {path.name for path in tmp_path.iterdir()} <= {*(name.split("/")[0] for name in files), "build", "target"}


@pytest.mark.skipif(shutil.which("go") is None, reason="go is not installed")
@pytest.mark.parametrize("b, found", [
    ('func F() int { return "a" }\n', {"b/b.go"}), ('import "fmt"\n\nfunc F() int { fmt.Printf("%d", "a"); return 1 }\n', set())],
    ids=["does not compile", "only a finding of vet"])
def test_go_names_the_error_of_an_imported_package_and_no_finding_of_vet(tmp_path, b, found):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n", "a/a.go": 'package a\n\nimport "x/b"\n\nvar A = b.F()\n', "b/b.go": "package b\n\n" + b})
    run = run_checks(tmp_path, ["a/a.go"])
    assert {finding.partition(": ")[0] for finding in run.broken} == found and run.state == ("failed" if found else "clean"), run


# --- the end of a run ------------------------------------------------------------ #

def test_go_that_does_not_compile_is_not_finished(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, _GO_ERROR
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "write x.go", [_call("write_file", path="x.go", content="package x\n")])
    sent = [str(m.get("content", "")) for m in agent._messages if "[lint]" in str(m.get("content", ""))]
    assert "The compile check (go vet) reports that the code does not compile:" in sent[0]
    assert "[not finished: the code does not compile: x.go: undefined: nope" in result
    assert agent._run_end.end == run_end.NOT_FINISHED


@pytest.mark.parametrize("new, end", [(_GO.replace("return net", "return net + 1"), run_end.FINISHED),
                                      (_GO.replace("(net int)", "(net, tax int)"), run_end.NOT_FINISHED)], ids=["broken before", "caller broken by the task"])
def test_what_was_broken_before_does_not_decide_how_the_task_ended(tmp_path, compiler, new, end):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n", "x.go": _GO, "cmd/m.go": "package main\n\nvar a = Total(1)\n"})
    compiler.says["go vet"] = 1, "vet: cmd/m.go:3:9: not enough arguments\n"
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "change x.go", [_call("read_file", path="x.go"), _call("write_file", path="x.go", content=new), "Done."])
    said = agent._run_end.tests()
    assert (agent._run_end.end, said["not_built"], said["not_checked"]) == (end, end == run_end.NOT_FINISHED, [] if said["not_built"] else ["go vet"]), result
    assert ("in files this task did not change: cmd/m.go: not enough arguments]" in result) is (end == run_end.FINISHED)
    assert ("[not finished: the code does not compile: cmd/m.go: not enough arguments" in result) is (end == run_end.NOT_FINISHED)


def test_a_caller_in_the_same_file_that_the_task_did_not_touch_keeps_the_run_from_finishing(tmp_path, compiler):
    old = _GO + "\nfunc All() int {\n\treturn Total(1)\n}\n"
    new = old.replace("(net int)", "(net, tax int)")
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n", "x.go": old})
    line = new.splitlines().index("\treturn Total(1)") + 1
    compiler.says["go vet"] = 1, f"# x\nvet: ./x.go:{line}:15: not enough arguments in call to Total\n"
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "Total takes the tax too", [_call("read_file", path="x.go"), _call("write_file", path="x.go", content=new), "Done."])
    assert agent._run_end.end == run_end.NOT_FINISHED and agent._run_end.tests()["not_built"], result
    assert "[not finished: the code does not compile: x.go: not enough arguments in call to Total" in result


def test_only_what_was_not_checked_is_listed_as_that(tmp_path, compiler, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    monkeypatch.setattr(predone_checks, "run_checks", lambda *_a, **_k: predone_checks.LintRun("silent", notes=[
        "golangci-lint reported nothing for x.go; it does not say which files it looks at", "files changed while eslint ran: b.txt.",
        "go vet did not check x.go: no", "mypy was not started: running was switched off"]))
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "write x.go", [_call("write_file", path="x.go", content="package x\n")])
    assert "[not checked: go vet did not check x.go: no; mypy was not started: running was switched off]" in result
    assert agent._run_end.tests()["not_checked"] == ["go vet", "mypy"]


def test_the_page_can_say_it_in_its_own_words(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, _GO_ERROR
    events = []
    _run(_make_agent(tmp_path, on_event=events.append), "write x.go", [_call("write_file", path="x.go", content="package x\n")])
    [first, *_] = [event for event in events if event.get("code") == "lint_broken"]
    assert (first["name"], first["count"], first["round"]) == ("go vet", 1, 1) and not [event for event in events if event.get("code") == "lint_fix"]


def test_a_note_of_a_part_keeps_its_words_and_names_its_files_from_the_project(tmp_path, compiler):
    _put(tmp_path, {"back/go.mod": "", "back/x.go": "", "back/y.go": ""})
    compiler.says["go vet"] = 1, "x.go:3:8: module lookup disabled by GOPROXY=off\n"
    [note] = run_checks(tmp_path, ["back/x.go", "back/y.go"]).notes
    assert str(note).startswith("go vet did not check x.go, y.go: ") and str(note).endswith(" (in back/)")
    said = vars(note)
    assert (said["code"], said["name"], said["files"]) == ("lint_skipped", "go vet", "back/x.go, back/y.go") and "download" in said["why"]
    [off] = run_checks(tmp_path, ["back/x.go"], may_start=lambda: False).notes
    assert vars(off) == {"code": "lint_off", "name": "go vet"}


def test_a_closing_line_stands_once(tmp_path):
    agent, st = _make_agent(tmp_path), SimpleNamespace()
    for _ in range(2):
        agent._closing_notice(st, run_end.Said("\n\n[lint] no", code="lint_still"))
    assert st.closing_notices == ["\n\n[lint] no"]


def test_go_that_compiles_after_the_fix_is_finished(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, _GO_ERROR
    compiler.does = lambda cwd: compiler.says.update({"go vet": (0, "")} if "fixed" in (cwd / "x.go").read_text("utf-8") else {})
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "write x.go", [_call("write_file", path="x.go", content="package x\n"), "Done.",
                                           _call("write_file", path="x.go", content="package x // fixed\n")])
    assert "does not compile" not in result and agent._run_end.end == run_end.FINISHED


def test_an_old_verdict_is_not_repeated_for_changed_code(tmp_path, compiler, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, _GO_ERROR
    agent = _make_agent(tmp_path)
    check = agent._run_lint_gate
    monkeypatch.setattr(agent, "_run_lint_gate", lambda *args: None if compiler.ran else check(*args))
    result, _ = _run(agent, "write x.go", [_call("write_file", path="x.go", content="package x\n"), "Done.",
                                           _call("write_file", path="x.go", content="package x // fixed\n")])
    assert len(compiler.ran) == 1 and "[not finished: the code does not compile" not in result
    assert "[not checked: go vet did not check the last changes in x.go, and before them the code did not compile]" in result, result
    assert (agent._run_end.tests()["not_built"], agent._run_end.tests()["not_checked"]) == (False, ["go vet"])


@pytest.mark.parametrize("fixed", [True, False])
def test_a_later_change_is_compiled_again_after_the_check_gave_up(tmp_path, compiler, monkeypatch, fixed):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, _GO_ERROR
    compiler.does = lambda cwd: compiler.says.update({"go vet": (0, "")} if fixed and (cwd / "a.json").exists() else {})
    agent, asked = _make_agent(tmp_path), []

    def requirements(response, interactive, st):
        if not getattr(st, "lint_settled", False) or asked:
            return None
        asked.append(len(compiler.ran))
        agent._add_gate_feedback(response, "Write a.json.")
        return False, ""
    monkeypatch.setattr(agent, "_run_requirements_gate", requirements)
    replies = iter([_call("write_file", path="x.go", content="package x\n")])
    monkeypatch.setattr(agent, "_call_llm", lambda *_a, **_k: next(replies, None) or (
        _call("write_file", path="a.json", content="{}\n") if asked and not (tmp_path / "a.json").exists() else "Done."))
    result = agent.run_task("write x.go")
    assert asked and len(compiler.ran) > asked[0]
    assert ("[not finished: the code does not compile" in result) is not fixed, result


def test_a_changed_project_file_outdates_a_green_run():
    from localm.plugins.coder.session_tests import _COUNTED
    assert all(_COUNTED.search(name) for name in ("lib/lib.csproj", "a.fsproj", "x.sln", "x.slnx", "Directory.Build.props", "a.targets", "a.cmake"))


def test_only_what_keeps_the_code_from_compiling_is_named_so(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n", "tsconfig.json": "{}"})
    compiler.says = {"go vet": (1, _GO_ERROR), "tsc": (2, _TS_ERROR)}
    result, _ = _run(_make_agent(tmp_path), "write both", [
        _call("write_file", path="x.go", content="package x\n"), _call("write_file", path="a.ts", content="const a = 1\n")])
    assert "[not finished: the code does not compile: x.go: undefined: nope" in result
    assert "TS2322" not in result.partition("the code does not compile: ")[2].partition("]")[0]


def test_a_type_error_is_named_and_the_run_is_finished(tmp_path, compiler):
    _put(tmp_path, {"tsconfig.json": "{}"})
    compiler.says["tsc"] = 2, _TS_ERROR
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "write a.ts", [_call("write_file", path="a.ts", content="const a = 1\n")])
    assert "[lint] tsc still reports 1 problem(s)" in result and agent._run_end.end == run_end.FINISHED


def test_what_could_not_be_checked_is_listed_at_the_end(tmp_path, compiler):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    compiler.says["go vet"] = 1, "x.go:3:8: module lookup disabled by GOPROXY=off\n"
    result, _ = _run(_make_agent(tmp_path), "write x.go", [_call("write_file", path="x.go", content="package x\n")])
    assert "[not checked: go vet did not check x.go: it would have to download something first" in result


def test_a_test_tool_that_is_missing_is_the_reason_for_untested_code(tmp_path, compiler, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    monkeypatch.setattr(shell, "_runner_path", lambda name, cwd: (_ for _ in ()).throw(NotRunnable("go is not installed.")))
    result, _ = _run(_make_agent(tmp_path), "write x.go", [
        _call("write_file", path="x.go", content="package x\n"), _call("run_tests"), "Done."])
    assert re.search(r"\[not tested: [^\]]*go is not installed", result), result


# --- the question ----------------------------------------------------------------- #

@pytest.mark.parametrize("name", sorted(_CHECKS))
def test_the_person_is_asked_about_each_check_in_every_part(tmp_path, monkeypatch, name):
    _put(tmp_path, {"README.md": "", f"part/{_SETTINGS[name]}": ""})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["program"])
    assert name in project_checks.folder_checks(tmp_path, None, linters_only=True)


@pytest.mark.parametrize("part", ["apps/x/services/api", "dist/tool"])
def test_a_part_that_only_a_changed_file_shows_needs_the_yes(tmp_path, compiler, monkeypatch, part):
    _put(tmp_path, {f"{part}/Cargo.toml": "[package]\n", f"{part}/src/lib.rs": "x\n"})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["program"])
    agent, asked = _make_agent(tmp_path, auto_approve=False, confirm_handler=lambda call, agent=None: True), []
    agent.checks_asker = lambda names: asked.append(names) or (False, False)
    file = f"{part}/src/lib.rs"
    _run(agent, "change the file", [_call("read_file", path=file), _call("write_file", path=file, content="y\n"), "Done."])
    assert asked and "cargo check" in asked[0] and not compiler.ran


@pytest.mark.parametrize("name", sorted(_CHECKS))
@pytest.mark.parametrize("answer", ["no", "run nothing", "yes"])
def test_a_check_needs_the_yes_for_the_checks_of_the_project(tmp_path, compiler, monkeypatch, name, answer):
    file = {"tsc": "a.ts", "go vet": "a.go", "cargo check": "a.rs", "dotnet build": "a.cs", "CMake build": "a.c"}.get(name, "A.java")
    _put(tmp_path, {_SETTINGS[name]: "", file: "x\n"})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["program"])
    agent, asked = _make_agent(tmp_path, auto_approve=False, confirm_handler=lambda call, agent=None: True), []
    agent.checks_asker = lambda names: asked.append(names) or (True, False)
    if answer == "no":
        agent.checks_session[config_key(agent.checks_folder)] = False
    _run(agent, "change the file" + (", but do not run anything" if answer == "run nothing" else ""),
         [_call("read_file", path=file), _call("write_file", path=file, content="y\n"), "Done."])
    assert (name in [started for started, *_ in compiler.ran]) is (answer == "yes")
    assert bool(asked) is (answer == "yes")


# --- what is told about a language ------------------------------------------------- #

def _context(name: str, shown: str):
    return SimpleNamespace(languages=lambda: (SimpleNamespace(name=name, label=lambda: shown),), parts=lambda: ())


def test_doctor_names_what_is_missing_and_where_it_comes_from(tmp_path, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n"})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: None)
    monkeypatch.setattr(shell, "_runner_path", lambda name, cwd: (_ for _ in ()).throw(NotRunnable("go is not installed." + comes_from("go"))))
    [line] = doctor.check_languages(tmp_path, _context("go", "Go 1.24"))
    assert line.name == "language:go" and line.status == doctor.WARN
    assert line.detail == ("Go 1.24; go is not installed. It comes from go.dev/dl; "
                           "go vet is not installed. It comes from go.dev/dl")


def test_doctor_names_what_runs_the_tests_and_checks(tmp_path, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n"})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["go"])
    monkeypatch.setattr(shell, "_runner_path", lambda name, cwd: name)
    [line] = doctor.check_languages(tmp_path, _context("go", "Go 1.24"))
    assert (line.status, line.detail) == (doctor.OK, "Go 1.24; tests: go; compile check: go vet")


def test_doctor_has_the_languages_of_every_part_and_no_module_it_did_not_look_for(tmp_path, monkeypatch):
    _put(tmp_path, {"backend/pyproject.toml": "[tool.mypy]\n", "frontend/package.json": "{}", "frontend/tsconfig.json": "{}", "frontend/a.ts": "", "backend/a.py": ""})
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["python", "-m", linter.name])
    lines = {line.name: line.detail for line in doctor.check_languages(tmp_path, resolve_context(tmp_path, LanguageSettings()))}
    assert "linter: mypy (if its Python has it)" in lines["language:python (backend)"]
    assert "language:typescript (frontend)" in lines, lines


@pytest.mark.parametrize("entry", [lang for lang in languages.KNOWN if lang.test_tools], ids=lambda lang: lang.name)
def test_doctor_has_a_line_for_every_language(tmp_path, entry):
    [line] = doctor.check_languages(tmp_path, _context(entry.name, entry.shown))
    assert line.detail.startswith(entry.shown) and line.status in (doctor.OK, doctor.WARN)


def test_the_model_is_told_where_the_tests_are(tmp_path):
    _put(tmp_path, {"go.mod": "module x\n\ngo 1.21\n"})
    line = resolve_context(tmp_path, LanguageSettings()).context_line()
    assert "\nTests: Go in *_test.go beside the code." in line
    assert all(lang.tests_in for lang in languages.KNOWN if lang.test_tools)


def test_every_program_has_a_place_it_comes_from():
    programs = {program for tool in languages.STARTED if not tool.by_path for program in tool.programs} - {"gradlew", "mvnw", "gmake", "mingw32-make"}
    programs |= {"php", "ruby", "composer"}         # what starts the test programs that lie in the project
    assert programs <= set(SITES), programs - set(SITES)
    assert comes_from("nothing") == ""


@pytest.mark.parametrize("files", [
    {"p/x.csproj": '<Project Sdk="Some.Custom.Sdk/1.2.3"></Project>'},
    {"p/x.csproj": '<Project Sdk="Some.Custom.Sdk"></Project>',
     "global.json": '{"msbuild-sdks": {"Some.Custom.Sdk": "1.2.3"}}'},
    {"p/x.csproj": '<Project Sdk="Microsoft.NET.Sdk"></Project>',
     "Directory.Build.props": '<Project><Sdk Name="Some.Custom.Sdk" Version="1.2.3" /></Project>'},
])
def test_dotnet_build_is_not_started_while_it_would_download_an_sdk(tmp_path, monkeypatch, files):
    for name in ("APPDATA", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("NUGET_PACKAGES", str(tmp_path / "packages"))
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["dotnet"])
    _put(tmp_path / "proj", files)
    part = tmp_path / "proj" / "p"

    with pytest.raises(predone_checks.NotRunnable, match="download Some.Custom.Sdk 1.2.3"):
        predone_checks._tool_command(part, "dotnet build", ["x.csproj"])

    (tmp_path / "packages" / "some.custom.sdk" / "1.2.3").mkdir(parents=True)
    assert predone_checks._tool_command(part, "dotnet build", ["x.csproj"])[:2] == ["dotnet", "build"]


def _dotnet(tmp_path, monkeypatch, files):
    for name in ("APPDATA", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("NUGET_PACKAGES", str(tmp_path / "packages"))
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["dotnet"])
    _put(tmp_path / "proj", files)
    return tmp_path / "proj"


@pytest.mark.parametrize("files", [
    {"a.sln": 'Project("x") = "App", "src/apps/App/App.csproj", "y"',
     "src/apps/App/App.csproj": '<Project Sdk="Some.Custom.Sdk/1.2.3"></Project>', "lib/lib.csproj": ""},
    {"x.csproj": "<Project Sdk='Some.Custom.Sdk/1.2.3'></Project>"},
])
def test_dotnet_build_waits_for_an_sdk_of_any_project_it_builds(tmp_path, monkeypatch, files):
    root = _dotnet(tmp_path, monkeypatch, files)

    with pytest.raises(predone_checks.NotRunnable, match="download Some.Custom.Sdk 1.2.3"):
        predone_checks._tool_command(root, "dotnet build", ["lib/a.cs"])


def test_dotnet_build_is_not_started_when_the_project_moves_the_package_folder(tmp_path, monkeypatch):
    root = _dotnet(tmp_path, monkeypatch, {
        "x.csproj": '<Project Sdk="Some.Custom.Sdk/1.2.3"></Project>',
        "nuget.config": '<configuration><config><add key="globalPackagesFolder" value="p" /></config></configuration>'})
    monkeypatch.delenv("NUGET_PACKAGES")

    with pytest.raises(predone_checks.NotRunnable, match="could be downloaded"):
        predone_checks._tool_command(root, "dotnet build", ["x.csproj"])


def test_dotnet_build_runs_past_a_commented_out_sdk(tmp_path, monkeypatch):
    root = _dotnet(tmp_path, monkeypatch, {
        "x.csproj": '<Project Sdk="Microsoft.NET.Sdk"></Project>',
        "Directory.Build.props": '<Project><!-- <Sdk Name="Some.Custom.Sdk" Version="1.2.3" /> --></Project>'})

    assert predone_checks._tool_command(root, "dotnet build", ["x.csproj"])[:2] == ["dotnet", "build"]


# --- an SDK that dotnet build downloads first --------------------------------------- #

_LINE = "dotnet build first downloads the SDK Some.Custom.Sdk 1.2.3 from nuget.org."


@pytest.fixture
def sdk_project(tmp_path, monkeypatch):
    """A .NET project whose SDK is not on this PC, and the list of the builds that started."""
    for name in ("APPDATA", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "user"))
    monkeypatch.setenv("NUGET_PACKAGES", str(tmp_path / "packages"))
    monkeypatch.delenv("NUGET_FALLBACK_PACKAGES", raising=False)
    monkeypatch.setattr(predone_checks, "_start_of", lambda cwd, linter: ["dotnet"])
    ran = []
    monkeypatch.setattr(predone_checks, "_run", lambda cwd, linter, argv, cancel, may_start, text="": (
        ran.append(linter.name) or SimpleNamespace(returncode=0, stdout="", stderr="")))
    return _put(tmp_path / "proj", {
        "x.csproj": '<Project Sdk="Some.Custom.Sdk/1.2.3"></Project>', "a.cs": "x\n"}), ran


def _build(root, asker):
    agent = _make_agent(root, auto_approve=asker is None, confirm_handler=lambda call, agent=None: True)
    agent.checks_asker = asker
    result, _ = _run(agent, "change the file", [
        _call("read_file", path="a.cs"), _call("write_file", path="a.cs", content="y\n"), "Done."])
    return result


def test_the_question_says_the_download_and_a_yes_covers_it(sdk_project, monkeypatch):
    root, ran = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    asked = []

    _build(root, lambda names: asked.append(names) or (True, True))
    _put(root, {"a.cs": "x\n"})
    _build(root, lambda names: asked.append(names) or (False, False))

    assert len(asked) == 1 and asked[0][-1] == _LINE and ran == ["dotnet build", "dotnet build"]


def test_the_page_card_gets_the_download_as_parts(sdk_project, monkeypatch):
    from localm.plugins.coder.sessions import CoderSession
    root, _ = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    page = SimpleNamespace(_ask_to_allow=lambda tool, args: args)

    args = CoderSession._ask_project_checks(page, ["npm test", *project_checks.download_lines(root)])

    assert args == {"checks": ["npm test"], "downloads": [{"sdks": "Some.Custom.Sdk 1.2.3", "own_sources": False}]}


@pytest.mark.parametrize("net, builds, why", [
    ("allow", ["dotnet build"], ""), ("off", [], "Network access is off (net_mode=off), so ")])
def test_the_network_setting_decides_the_download_without_a_line(sdk_project, monkeypatch, net, builds, why):
    root, ran = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", net)
    asked = []

    result = _build(root, lambda names: asked.append(names) or (True, False))

    assert ran == builds and why in result, result
    assert asked and not any("downloads the SDK" in line for line in asked[0])


def test_a_yes_from_before_the_download_does_not_cover_it(sdk_project, monkeypatch):
    root, ran = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    remember_checks(root, True)

    result = _build(root, lambda names: (True, True))

    assert not ran and "which your yes to this project's checks did not name" in result, result


def test_with_nobody_to_ask_the_download_stays_refused(sdk_project, monkeypatch):
    root, ran = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    remember_checks(root, True, ["Some.Custom.Sdk 1.2.3"])

    result = _build(root, None)

    assert not ran and "it would have to download Some.Custom.Sdk 1.2.3 first" in result, result


def test_the_question_at_the_start_of_the_terminal_says_the_download(sdk_project, monkeypatch):
    root, _ran = sdk_project
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    _put(root, {".localcoder/system.md": "be brief\n"})
    shown = []
    monkeypatch.setattr(hooks_cli.console, "print", lambda text="", *a, **k: shown.append(str(text)))
    monkeypatch.setattr(hooks_cli.console, "input", lambda prompt: "y")

    hooks_cli.settle_project_trust(root, trust_flag=False, can_prompt=True, list_checks=True)

    assert _LINE in shown
    assert any("after tasks that change files: " in line and "dotnet build" in line and "SDK" not in line for line in shown)


def test_the_terminal_question_shows_the_download_on_its_own_line(monkeypatch):
    shown = []
    monkeypatch.setattr(display.console, "print", lambda text="", *a, **k: shown.append(str(text)))
    monkeypatch.setattr(display.console, "input", lambda prompt: "y")

    display.ask_project_checks(["dotnet build", project_checks.Download(_LINE)])

    assert f"  {_LINE}" in shown and "  This project has its own checks: dotnet build" in shown


def test_the_line_names_the_sources_the_project_sets(tmp_path):
    _put(tmp_path, {"nuget.config": '<configuration><packageSources><clear />'
                    '<add key="own" value="https://packages.example/index.json" /></packageSources></configuration>'})

    assert predone_checks.sdk_source(tmp_path) == "the project's package sources"


_FEED = '<add key="own" value="https://packages.example/index.json" />'


@pytest.mark.parametrize("config, encoding", [
    ("<configuration><packageSources >" + _FEED + "</packageSources></configuration>", "utf-8"),
    ("<configuration><!-- <packageSources></packageSources> --><packageSources>" + _FEED
     + "</packageSources></configuration>", "utf-8"),
    ("<configuration><packageSources>" + _FEED + "</packageSources></configuration>", "utf-16"),
    ("<configuration><packageSources>", "utf-8")])
def test_a_feed_written_another_way_is_not_called_nuget_org(tmp_path, config, encoding):
    (tmp_path / "nuget.config").write_text(config, encoding=encoding)

    assert predone_checks.sdk_source(tmp_path) == "the project's package sources"


def test_a_config_that_names_no_source_leaves_nuget_org(tmp_path):
    _put(tmp_path, {"nuget.config": "<configuration><config /></configuration>"})

    assert predone_checks.sdk_source(tmp_path) == "nuget.org"


def test_looking_for_the_download_opens_no_project_on_another_computer(sdk_project, monkeypatch):
    root, _ran = sdk_project
    _put(root, {"x.csproj": '<Project><ItemGroup><ProjectReference Include="//localhost/no-such-share/y.csproj" />'
                '</ItemGroup></Project>'})
    opened = []
    read = predone_checks.near_path(root).__class__.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **k: opened.append(str(path)) or read(path, *a, **k))

    assert predone_checks.sdks_to_fetch(root) == []
    assert opened and not any("no-such-share" in path for path in opened)
