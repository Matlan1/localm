# SPDX-License-Identifier: AGPL-3.0-or-later
"""
A project folder cannot stand in for a program localm starts by name (Windows).
Each case runs in a fresh interpreter whose environment does not have the switch,
from a folder holding a harmless program copied under a tool's name.
"""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from localm import sysprog

pytestmark = pytest.mark.skipif(sys.platform != "win32",
                                reason="only Windows looks in the current folder")

SWITCH = "NoDefaultCurrentDirectoryInExePath"
PLANTED = "Usage:"          # what the planted program prints when run


def _planted(folder, *names):
    """Copy ruff, which prints its usage when started with another tool's
    arguments, into *folder* under *names*."""
    from ruff.__main__ import find_ruff_bin
    for name in names:
        shutil.copyfile(find_ruff_bin(), folder / name)


def _run(folder, code, **extra_env):
    env = {k: v for k, v in os.environ.items() if k.upper() != SWITCH.upper()}
    env.update(extra_env)
    done = subprocess.run(
        [sys.executable, "-P", "-c", "import localm\n" + textwrap.dedent(code)],
        cwd=folder, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180,
        creationflags=subprocess.CREATE_NO_WINDOW)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_git_by_name_is_the_real_one(tmp_path):
    _planted(tmp_path, "git.exe")
    out = _run(tmp_path, """
        import subprocess
        done = subprocess.run(["git", "--version"], capture_output=True, text=True,
                              creationflags=subprocess.CREATE_NO_WINDOW)
        print(done.stdout + done.stderr)
    """)
    assert out.startswith("git version"), out


def test_an_approved_git_status_is_the_real_git(tmp_path):
    _planted(tmp_path, "git.exe")
    out = _run(tmp_path, """
        import pathlib
        from localm.plugins.coder import shell_guard
        from localm.plugins.coder.tools.registry import TOOL_REGISTRY
        folder = pathlib.Path.cwd()
        print("unasked:", shell_guard.is_read_only("git status", folder))
        print(TOOL_REGISTRY["run_shell"].fn(folder, command="git status").output)
    """)
    assert "unasked: False" in out, out      # a file named git here: the person is asked
    assert PLANTED not in out, out
    assert "On branch" in out or "not a git repository" in out or "HEAD detached" in out, out


def test_the_shell_is_the_system_cmd(tmp_path):
    _planted(tmp_path, "cmd.exe")
    out = _run(tmp_path, """
        import pathlib
        from localm.plugins.coder.tools.registry import TOOL_REGISTRY
        print(TOOL_REGISTRY["run_shell"].fn(pathlib.Path.cwd(), command="if 1==1 echo from-the-shell").output)
    """)
    assert "from-the-shell" in out and PLANTED not in out, out


def test_an_mcp_entry_naming_a_program_of_the_project_says_how_to_write_it(tmp_path):
    _planted(tmp_path, "tool.exe")
    out = _run(tmp_path, """
        import pathlib
        from localm.plugins.coder.mcp import MCPServer
        server = MCPServer("t", "tool", [], cwd=pathlib.Path.cwd(), startup_timeout=20)
        try:
            server.start()
            print("started")
        except Exception as e:
            print(e)
        finally:
            server.stop()
    """)
    assert "tool.exe lies in the project folder; write .\\tool.exe" in out, out


def test_a_hook_naming_a_program_of_the_project_says_how_to_write_it(tmp_path):
    _planted(tmp_path, "tool.exe")
    out = _run(tmp_path, """
        import pathlib
        from localm.plugins.coder.hooks import HookSpec, run_hook
        spec = HookSpec(event="post_tool_use", index=1, command=("tool",))
        print(run_hook(spec, {}, pathlib.Path.cwd()).start_error)
    """)
    assert "write .\\tool.exe" in out, out


def test_a_command_the_shell_cannot_find_says_how_to_write_it(tmp_path):
    (tmp_path / "build.bat").write_text("@echo built-here\n", encoding="utf-8")
    out = _run(tmp_path, """
        import pathlib
        from localm.plugins.coder.tools.registry import TOOL_REGISTRY
        run = TOOL_REGISTRY["run_shell"].fn
        print("bare:", run(pathlib.Path.cwd(), command="build").output)
        print("written:", run(pathlib.Path.cwd(), command=".\\\\build").output)
    """)
    bare, written = out.split("written:")
    assert "built-here" not in bare and "write .\\build.bat" in bare, out
    assert "built-here" in written, out


def test_a_background_job_the_shell_cannot_find_says_how_to_write_it(tmp_path):
    (tmp_path / "build.bat").write_text("@echo built-here\n", encoding="utf-8")
    out = _run(tmp_path, """
        import pathlib, re, time
        from localm.plugins.coder.tools.registry import TOOL_REGISTRY
        folder = pathlib.Path.cwd()
        started = TOOL_REGISTRY["run_shell_background"].fn(folder, command="build").output
        job = re.search(r'job_id="([^"]+)"', started).group(1)
        for _ in range(100):
            said = TOOL_REGISTRY["check_shell_job"].fn(folder, job_id=job)
            if "running" not in said.summary:
                break
            time.sleep(0.2)
        print(said.output)
    """)
    assert "write .\\build.bat" in out, out


def test_a_switch_the_person_set_stays(tmp_path):
    out = _run(tmp_path, f"""
        import os
        print(os.environ["{SWITCH}"])
    """, **{SWITCH: "0"})
    assert out.strip() == "0"


def test_no_hint_for_a_name_with_a_folder_or_without_a_file(tmp_path):
    (tmp_path / "build.bat").write_text("", encoding="utf-8")
    assert sysprog.folder_hint([".\\build", "sub/build.bat", "other"], tmp_path) == ""
    assert sysprog.folder_hint(sysprog.quoted_names("'build' is not recognized"), tmp_path) == (
        "build.bat lies in the project folder; write .\\build.bat")
