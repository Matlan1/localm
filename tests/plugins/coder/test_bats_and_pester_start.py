"""bats and Pester as run_tests and the check before "done" start them."""
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import change_tests, doctor, project_checks, script_tests, session_tests, testrunners, verify
from localm.plugins.coder.testrunners import NotRunnable
from localm.plugins.coder import testresults
from localm.plugins.coder.testresults import NONE, read_failed
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult

_TAP = "1..2\nok 1 adds\nnot ok 2 takes away\n# (in test file test/calc.bats, line 4)\n#   `false' failed\n"


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8", newline="\n")


def _on_path(monkeypatch, **programs) -> None:
    """Only these programs are found, each at the path given."""
    monkeypatch.setattr(script_tests, "_which", lambda name, cwd: programs.get(name))


def _one_line(result) -> str:
    return result.output.replace("\n", " | ")[:1500]


PROJECT = {
    "calc.sh": "add() { echo $(($1 + $2)); }\n",
    "test/calc.bats": "@test 'adds' { :; }\n",
    "test/more/other.bats": "@test 'other' { :; }\n",
    "test/bats/bin/bats": "#!/usr/bin/env bash\n",
    "test/bats/test/own.bats": "@test 'of bats itself' { :; }\n",
    "test/lib/.git": "gitdir: ../../.git/modules/lib\n",
    "test/lib/lib.bats": "@test 'of the library' { :; }\n",
    "node_modules/x/x.bats": "@test 'of a package' { :; }\n",
    "Calc.ps1": "function Add-Number($a, $b) { $a + $b }\n",
    "tests/Calc.Tests.ps1": "Describe 'Calc' { }\n",
    "vendor/dep/Dep.Tests.ps1": "Describe 'Dep' { }\n",
}


@pytest.fixture
def project(tmp_path):
    _write(tmp_path, PROJECT)
    (tmp_path / "vendor" / "autoload.php").write_text("<?php\n")
    return tmp_path


def test_the_test_files_are_those_of_the_project_itself(project):
    assert script_tests.test_files(project, "bats") == ["test/calc.bats", "test/more/other.bats"]
    assert script_tests.test_files(project, "pester") == ["tests/Calc.Tests.ps1"]
    assert script_tests.test_files(project, "bats", "test/more") == ["test/more/other.bats"]


def test_a_run_of_all_gives_bats_the_folders_that_hold_tests(project, monkeypatch):
    _on_path(monkeypatch, bash="/bin/bash", git=None)
    monkeypatch.setattr(script_tests.sys, "platform", "linux")
    plan = script_tests.bats_plan("bats", project, None, "", ("-f", "^(adds)$"))
    [(_, argv)] = plan.steps
    assert argv == ("/bin/bash", str(project / "test/bats/bin/bats"), "-f", "^(adds)$", "test", "test/more")
    assert script_tests.bats_plan("bats", project, None, "test/calc.bats", ()).steps[0][1][2:] == ("test/calc.bats",)
    assert testresults.test_program(list(argv)) == "bats" and project_checks.check_name(list(argv)) == "bats"


def test_on_windows_bats_is_run_by_the_bash_of_git(tmp_path, monkeypatch):
    _write(tmp_path, {"a.bats": "", "Git/cmd/git.exe": "", "Git/bin/bash.exe": "", "npm/bats.cmd": "", "npm/node_modules/bats/bin/bats": ""})
    monkeypatch.setattr(script_tests.sys, "platform", "win32")
    _on_path(monkeypatch, bats=str(tmp_path / "npm" / "bats.cmd"), git=str(tmp_path / "Git" / "cmd" / "git.exe"))
    [(_, argv)] = script_tests.bats_plan("bats", tmp_path, None, "a.bats", ()).steps
    assert argv == (str(tmp_path / "Git" / "bin" / "bash.exe"), str(tmp_path / "npm" / "node_modules" / "bats" / "bin" / "bats"), "a.bats")
    _on_path(monkeypatch, bats=str(tmp_path / "npm" / "bats.cmd"), git=None)
    with pytest.raises(NotRunnable, match="Git for Windows was not found"):
        script_tests.bats_plan("bats", tmp_path, None, "a.bats", ())


def test_pester_is_given_the_files_and_the_names(project, monkeypatch):
    _on_path(monkeypatch, pwsh="/usr/bin/pwsh")
    plan = script_tests.pester_plan("pester", project, None, "", ("-FullNameFilter", "Calc.adds", "Calc.it's $(x)", "-Tag", "fast"))
    [(_, argv)] = plan.steps
    assert argv[:4] == ("/usr/bin/pwsh", "-NoProfile", "-NonInteractive", "-Command")
    line = argv[4]
    assert line.endswith("-Path './tests/Calc.Tests.ps1' -FullNameFilter 'Calc.adds','Calc.it''s $(x)' -Tag 'fast'")
    assert '"' not in line and "vendor" not in line
    assert testresults.test_program(list(argv)) == "pester" and project_checks.check_name(list(argv)) == "Pester"


@pytest.mark.parametrize("kind, path, programs, said", [
    ("bats", "", {}, "bats was not found"),
    ("bats", "calc.sh", {"bats": "/usr/bin/bats"}, "calc.sh is no test file of bats"),
    ("pester", "", {}, "PowerShell was not found"),
    ("pester", "Calc.ps1", {"pwsh": "/usr/bin/pwsh"}, "Calc.ps1 is no test file of Pester"),
])
def test_what_cannot_be_started_says_why(tmp_path, monkeypatch, kind, path, programs, said):
    _write(tmp_path, {"calc.sh": "", "Calc.ps1": "", "a.bats": "", "A.Tests.ps1": ""})
    monkeypatch.setattr(script_tests.sys, "platform", "linux")
    _on_path(monkeypatch, **programs)
    with pytest.raises(NotRunnable, match=said):
        script_tests.PLANS[kind](kind, tmp_path, None, path, ())


@pytest.mark.parametrize("output, said", [
    ("Pester was not found\n", "Pester was not found"),
    ("Pester 3.4.0 is too old for LocaLM to start; Pester 5 or newer is needed\n",
     "Pester 3.4.0 is too old for LocaLM to start; Pester 5 or newer is needed"),
])
def test_a_missing_or_old_pester_is_said(output, said):
    line = ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script_tests._PESTER + " -Path './A.Tests.ps1'"]
    assert read_failed(line, output) == (NONE, said)


def test_scripts_are_run_on_their_own_only_where_they_are_the_project(tmp_path):
    _write(tmp_path, {"calc.sh": "", "test/calc.bats": ""})
    assert shell._test_kinds(tmp_path) == (["bats"], [])
    _write(tmp_path, {"pyproject.toml": "[project]\nname = 'x'\n", "a.py": "", "b.py": "", "tests/test_a.py": "def test_a():\n    pass\n"})
    sure, unsure = shell._test_kinds(tmp_path)
    assert "python" in sure and "bats" not in sure and "bats" in unsure
    assert shell._path_files_language(tmp_path / "test") == "shell"
    assert shell._file_language("test/calc.bats") == "shell" and shell._file_language("calc.sh") is None


def test_a_changed_script_is_covered_by_the_tests_that_name_it(tmp_path):
    _write(tmp_path, {"lib/calc.sh": "", "lib/alone.sh": "", "Mod.psm1": "", "test/x.bats": "load ../lib/calc.sh\n",
                      "test/calc.bats": "", "tests/Mod.Tests.ps1": "", "test/lib/.git": "", "test/lib/calc.bats": ""})
    tests, uncovered = session_tests.covering_tests(tmp_path, ["lib/calc.sh", "lib/alone.sh", "Mod.psm1"])
    assert sorted(tests) == ["test/calc.bats", "test/x.bats", "tests/Mod.Tests.ps1"]
    assert uncovered == ["lib/alone.sh"]


def _pwsh_with_pester() -> str:
    pwsh = shutil.which("pwsh")
    if pwsh and subprocess.run([pwsh, "-NoProfile", "-Command", "if (Get-Module -ListAvailable Pester | Where-Object Version -ge '5.0') { 'yes' }"],
                               capture_output=True, text=True, timeout=120).stdout.strip() == "yes":
        return pwsh
    return ""


def test_run_tests_runs_pester_and_reads_what_failed(tmp_path):
    if not _pwsh_with_pester():
        pytest.skip("no PowerShell with Pester 5 here")
    _write(tmp_path, {"Calc.ps1": "function Add-Number($a, $b) { $a + $b }\n",
                      "Calc.Tests.ps1": "BeforeAll { . $PSScriptRoot/Calc.ps1 }\nDescribe 'Calc' {\n  It 'adds' { Add-Number 1 2 | Should -Be 3 }\n"
                                        "  It 'is wrong' { Add-Number 1 2 | Should -Be 4 }\n}\n"})
    result = shell.tool_run_tests(tmp_path)
    assert not result.ok and "<status>failed" in result.output and "is wrong" in result.output, _one_line(result)
    one = shell.tool_run_tests(tmp_path, tests="Calc.adds")
    assert one.ok and "<status>passed</status>" in one.output, _one_line(one)


def test_run_tests_starts_the_bats_of_the_project(tmp_path):
    if sys.platform == "win32" and not shutil.which("git"):
        pytest.skip("no Git for Windows here")
    _write(tmp_path, {"test/calc.bats": "@test 'adds' { :; }\n",
                      "node_modules/bats/bin/bats": "#!/usr/bin/env bash\nprintf '%b' '" + _TAP.replace("'", "'\\''").replace("\n", "\\n") + "'\n"
                                                    "exit 1\n"})
    result = shell.tool_run_tests(tmp_path)
    assert not result.ok and "<status>failed (exit 1)</status>" in result.output and "takes away" in result.output, _one_line(result)


def test_the_runner_of_a_script_is_named_for_the_doctor(tmp_path, monkeypatch):
    _write(tmp_path, {"calc.sh": "", "test/calc.bats": ""})
    monkeypatch.setattr(script_tests, "_bats", lambda cwd: ["bats"])
    assert testrunners.tool_for(tmp_path, "x.sh")[0] == "bats"
    (tmp_path / "test" / "calc.bats").unlink()
    with pytest.raises(NotRunnable):
        testrunners.tool_for(tmp_path, "x.sh")


def test_a_written_bats_file_does_not_replace_the_tests_of_another_language(tmp_path, monkeypatch):
    _write(tmp_path, {"Cargo.toml": "[package]\nname = 'x'\n", "src/lib.rs": "", "test/x.bats": ""})
    monkeypatch.setattr(script_tests, "_bats", lambda cwd: ["bats"])
    assert shell._path_language(tmp_path, ".", ["test/x.bats", "src/lib.rs"]) is None
    (tmp_path / "Cargo.toml").unlink()
    (tmp_path / "src" / "lib.rs").unlink()
    _write(tmp_path, {"calc.sh": ""})
    assert shell._path_language(tmp_path, ".", ["test/x.bats"])[0] == "plan"


def test_pester_options_reach_the_line(project, monkeypatch):
    _on_path(monkeypatch, pwsh="/usr/bin/pwsh")
    [(_, argv)] = script_tests.pester_plan("pester", project, None, "", ("-Tag:fast", "-TestName", "adds", "-ExcludeTagFilter", "db")).steps
    assert argv[4].endswith("-Tag 'fast' -TestName 'adds' -ExcludeTagFilter 'db'")
    assert "[Alias('TagFilter')]" in argv[4] and "[CmdletBinding()]" in argv[4]


@pytest.mark.parametrize("output", ["Pester 3.4.0 is too old for LocaLM to start; Pester 5 or newer is needed\n",
                                    "Pester was not found\n", "PowerShell could not load Pester: running scripts is disabled\n"])
def test_a_check_that_could_not_run_pester_is_no_failed_check(tmp_path, monkeypatch, output):
    line = verify.FoundCommand("pwsh -NoProfile")
    monkeypatch.setattr(verify, "run_subprocess", lambda *args, **kwargs: SubprocessResult(ok=False, returncode=1, stdout=output, stderr=""))
    monkeypatch.setattr(testresults, "test_program", lambda command: "pester")
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    outcome = verify.run_verify(line, tmp_path)
    assert verify.launch_failed(outcome) and verify.is_inconclusive(line, outcome[0], True)


def test_run_tests_of_all_bats_folders_counts_the_files_in_them(tmp_path):
    base = tmp_path.resolve()
    for tool, reaches in (("run_tests", True), ("run_shell", False)):
        run = session_tests.TestRun(tool, {}, "bats", "passed", "", base)
        assert run.reaches(base / "test" / "calc.bats") is reaches


def test_the_doctor_names_no_lack_for_scripts_without_tests(tmp_path):
    _write(tmp_path, {"calc.sh": ""})
    entry = SimpleNamespace(name="shell", label=lambda: "shell")
    [check] = doctor.check_languages(tmp_path, SimpleNamespace(languages=lambda: [entry], parts=list))
    assert check.status == doctor.OK and "tests:" not in check.detail


def test_tests_of_packages_alone_do_not_make_a_project_one_of_bats(tmp_path):
    _write(tmp_path, {"node_modules/x/x.bats": "", "test/bats/bin/bats": "", "test/bats/own.bats": ""})
    assert not script_tests.present("bats", tmp_path)
    _write(tmp_path, {"test/calc.bats": ""})
    assert script_tests.present("bats", tmp_path)


def test_a_pester_option_the_line_does_not_take_starts_nothing(project, monkeypatch):
    _on_path(monkeypatch, pwsh="/usr/bin/pwsh")
    with pytest.raises(NotRunnable, match="does not take -CI"):
        script_tests.pester_plan("pester", project, None, "", ("-CI",))
    [(_, argv)] = script_tests.pester_plan("pester", project, None, "", ("-Output", "Detailed", "-Tag", "fast,slow")).steps
    assert argv[4].endswith("-Output 'Detailed' -Tag 'fast','slow'")


def test_a_run_of_all_bats_tests_counts_no_file_that_it_leaves_out(project):
    base = project.resolve()
    run = session_tests.TestRun("run_tests", {}, "bats", "passed", "", base)
    for rel, counted in (("test/calc.bats", True), ("build/x.bats", False), ("test/lib/lib.bats", False),
                         ("test/bats/test/own.bats", False), ("node_modules/x/x.bats", False)):
        assert run.reaches(base / rel) is counted, rel


def test_a_message_of_a_test_is_not_taken_for_a_missing_tool():
    assert read_failed("bats test", "1..1\nnot ok 1 a\n# bash: bats: command not found\n") == ("", "")


def test_a_run_of_all_pester_tests_counts_no_file_that_it_leaves_out(project):
    base = project.resolve()
    ours = session_tests.TestRun("run_tests", {}, "pester", "passed", "", base)
    for rel, counted in (("tests/Calc.Tests.ps1", True), ("build/x.Tests.ps1", False), ("test/lib/L.Tests.ps1", False),
                         ("build/helper.ps1", True)):
        assert ours.reaches(base / rel) is counted, rel
    typed = session_tests.TestRun("run_shell", {"command": "Invoke-Pester"}, "pester", "passed", "", base)
    assert typed.reaches(base / "build" / "x.Tests.ps1")


@pytest.mark.parametrize("picks", [("-Output",), ("-Tag",), ("-Tag", "a", "-TagFilter", "b"), ("-Tag", "a", "-tag", "b"),
                                   ("-Output", "Detailed", "x"), ("-Output", "loud")])
def test_a_pester_option_without_its_one_value_starts_nothing(project, monkeypatch, picks):
    _on_path(monkeypatch, pwsh="/usr/bin/pwsh")
    with pytest.raises(NotRunnable, match="once and with a value"):
        script_tests.pester_plan("pester", project, None, "", picks)


def test_in_a_large_project_the_tests_of_a_changed_script_are_chosen(tmp_path):
    _write(tmp_path, {"calc.sh": "", "test/calc.bats": "load ../calc.sh\n", "test/test_helper.bash": "",
                      **{f"test/other{at}.bats": "" for at in range(change_tests.FEW_TEST_FILES + 1)}})
    tests = session_tests.SessionTests(tmp_path)
    tests.begin()
    (tmp_path / "calc.sh").write_text("echo 1\n")
    tests.look()
    assert change_tests.of_the_change(tests).files == ("test/calc.bats",)
    (tmp_path / "test" / "test_helper.bash").write_text("echo 2\n")
    tests.look()
    assert change_tests.of_the_change(tests) is None


_HOSTILE = ["a b", "it's", "x'; Write-Output INJECTED; '", "\u2018y\u2019; Write-Output INJECTED; \u201a\u201b",
            '$(Write-Output INJECTED) "q" & ; |']


@pytest.mark.parametrize("name", ["pwsh", "powershell"])
def test_hostile_test_names_reach_the_real_powershell_as_they_are(project, monkeypatch, name):
    shell_path = shutil.which(name)
    if not shell_path:
        pytest.skip(f"{name} is not installed")
    monkeypatch.setattr(script_tests, "_which", lambda program, cwd: shell_path if program == "pwsh" else None)
    [(_, argv)] = script_tests.pester_plan("pester", project, None, "tests/Calc.Tests.ps1", ("-FullNameFilter", *_HOSTILE)).steps
    echo = ("& { [CmdletBinding()] param([string[]]$Path, [string[]]$FullNameFilter) [Console]::OutputEncoding = "
            "[Text.UTF8Encoding]::new($false); $FullNameFilter }")
    argv = list(argv)
    argv[4] = argv[4].replace(script_tests._PESTER, echo)
    done = subprocess.run(argv, capture_output=True, encoding="utf-8", timeout=60)
    assert done.stdout.splitlines() == _HOSTILE, (done.stdout, done.stderr)
