# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM opens no path on another computer because a file of the project names it."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys

import pytest

from localm.plugins.coder import data_guard, langdetect, near_git, session_tests, shell_guard, testrunners, versioncheck
from localm.plugins.coder.data_guard import local_path
from localm.plugins.coder.near_git import far_setting
from localm.plugins.coder.tools import git as git_tools
from localm.plugins.coder.verify import detect_verify_command
from tests.plugins.coder.test_git_tools_hardened import _repo, _run

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
windows = pytest.mark.skipif(sys.platform != "win32", reason="network paths of Windows")
FAR = "//far.invalid/share"
BACK = FAR.replace("/", "\\")


@pytest.fixture
def touched(monkeypatch):
    """The far paths that Python code asked the system about; none is really asked for."""
    found: list[str] = []
    for module, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (os, "listdir"), (os.path, "realpath"),
                         (os.path, "isdir"), (os.path, "isfile"), (os.path, "exists"), (io, "open")):
        real = getattr(module, name)

        def spy(path, *args, _real=real, **kwargs):
            if str(path).replace("/", "\\").startswith("\\\\far.invalid"):
                found.append(str(path))
                raise FileNotFoundError(path)
            return _real(path, *args, **kwargs)
        monkeypatch.setattr(module, name, spy)
    monkeypatch.setattr(testrunners, "_which", lambda name, cwd: name)
    return found


def _preset(folder: str) -> dict:
    return {"CMakeLists.txt": "project(x)", "CMakePresets.json": json.dumps({
        "configurePresets": [{"name": "a", "binaryDir": folder}],
        "testPresets": [{"name": "t", "configurePreset": "a"}]})}


_WRAPPER = "gradle/wrapper/gradle-wrapper.properties"
_ARCHIVE = "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.0-bin.zip\n"
_READERS = {
    "binaryDir": (_preset(FAR), detect_verify_command),
    "binaryDir, other slashes": (_preset("\\/far.invalid/share"), detect_verify_command),
    "binaryDir, device": (_preset("//?/UNC/far.invalid/share"), detect_verify_command),
    "CMakeCache": ({"CMakeLists.txt": "project(x)", "build/CMakeCache.txt": f"CMAKE_HOME_DIRECTORY:INTERNAL={FAR}\n"},
                   detect_verify_command),
    "gradle include": ({"settings.gradle": f"include '{BACK}'\n"}, langdetect.detect_languages),
    "gradle include, colons": ({"settings.gradle": "include ':/:far.invalid:share'\n"}, langdetect.detect_languages),
    "gradle include, test command": ({"settings.gradle": f"include 'a', '{BACK}'\n", "gradlew": "", "gradlew.bat": ""},
                                     detect_verify_command),
    "distributionPath": ({_WRAPPER: _ARCHIVE + f"distributionPath={FAR}\n"},
                         lambda root: testrunners.wrapped_tools(root, "gradlew")),
    "distributionUrl": ({_WRAPPER: f"distributionUrl={BACK}\\gradle-8.0-bin.zip\n"},
                        lambda root: testrunners.wrapped_tools(root, "gradlew")),
    "compile_commands": ({"compile_commands.json": json.dumps([
        {"directory": FAR, "file": "a.c"}, {"directory": "C:/x", "file": BACK + "\\b.c"}])},
        versioncheck._load_compile_commands),
}


@pytest.mark.parametrize("name", sorted(_READERS))
def test_a_project_file_makes_localm_open_no_far_path(tmp_path, touched, name):
    files, read = _READERS[name]
    for file, text in files.items():
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text(text, encoding="utf-8")
    read(tmp_path)
    assert touched == []


def test_a_far_include_folder_is_left_out(tmp_path):
    entry = {"directory": str(tmp_path), "arguments": ["cc", "-I" + FAR, "-Iinc", "-DX=1", "a.c"]}
    assert versioncheck._entry_flags(entry, tmp_path) == ["-I" + str(tmp_path / "inc"), "-DX=1"]
    assert versioncheck._entry_flags({**entry, "directory": FAR}, tmp_path) == ["-DX=1"]


def _quoted(path: str) -> str:
    return path.replace("\\", "\\\\")


@needs_git
@pytest.mark.parametrize("config, named", [
    (f"[core]\n\texcludesFile = {FAR}/x\n", "core.excludesfile"),
    (f'[CORE] EXCLUDESFILE = "{_quoted(BACK)}\\\\x" ; note\n', "core.excludesfile"),
    ('[core]\n\tattributesFile = "/"\\\n/far.invalid/x\n', "core.attributesfile"),
    (f"[core]\n\tworktree = {FAR}\n", "core.worktree"),
    (f"[core]\n\texcludesFile = %(prefix)/{FAR}/x\n", "core.excludesfile"),
    (f"[core]\n\texcludesFile = :(optional){FAR}/x\n", "core.excludesfile"),
    ("[core]\n\texcludesFile = //?/UNC/far.invalid/share/x\n", "core.excludesfile"),
    ("[core]\n\texcludesFile = \\\\??\\\\UNC\\\\far.invalid\\\\share\\\\x\n", "core.excludesfile"),
    (f"[mailmap]\n\tfile = {FAR}/x\n", "mailmap.file"),
    (f"[diff]\n\torderFile = {FAR}/x\n", "diff.orderfile"),
    (f"[include]\n\tpath = {FAR}/x\n", "include.path"),
    (f'[includeIf "onbranch:never"]\n\tpath = {FAR}/x\n', "includeif.path"),
    ("[include]\n\tpath = m\u00f6re\n", "core.excludesfile"),
    (f'[remote "o"]\n\turl = {FAR}/x\n\tpromisor = true\n', "remote.o.url"),
    (f"[user]\n\tsigningKey = {FAR}/key\n", "user.signingkey"),
    (f'[gpg "ssh"]\n\tallowedSignersFile = {FAR}/x\n', "gpg.ssh.allowedsignersfile"),
])
def test_git_is_not_started_where_its_settings_lead_away(tmp_path, monkeypatch, config, named):
    repo = _repo(tmp_path, "")
    (repo / "pkg").mkdir()
    (repo / ".git" / "m\u00f6re").write_text("[include]\n\tpath = next\n", encoding="utf-8")
    (repo / ".git" / "next").write_text(f"[core]\n\texcludesFile = {FAR}/x\n", encoding="utf-8")
    with open(repo / ".git" / "config", "a", encoding="utf-8", newline="") as fh:
        fh.write(config)
    started = []
    monkeypatch.setattr(git_tools, "run_subprocess", lambda *a, **k: started.append(a))
    assert far_setting(str(repo / "pkg")) == named
    for tool in (git_tools.tool_git_status, git_tools.tool_git_log, git_tools.tool_git_diff):
        assert tool(repo / "pkg").output == f"git was not run: {named} in this repository leads to another computer."
    assert "leads to another computer" in git_tools.run_git(("status",), repo, timeout=5).error
    assert session_tests._ignored(repo) == (False, set())
    assert started == []
    with pytest.raises(OSError):
        shell_guard._ask_git(str(repo), "rev-parse")
    assert not shell_guard.is_read_only("git status", repo)


@needs_git
@pytest.mark.parametrize("file, text, named", [
    ("objects/info/alternates", f"{FAR}/objects\n", "objects/info/alternates"),
    ("objects/info/alternates", f'"a"x{FAR}/objects\n', "objects/info/alternates"),
    ("objects/info/alternates", f"../../far/objects\n#\n{FAR}/objects", "objects/info/alternates"),
    ("commondir", f"{FAR}\n", "commondir"),
    ("config.worktree", f"[core]\n\tworktree = {FAR}\n", "core.worktree"),
])
def test_the_other_files_of_git_are_read_too(tmp_path, file, text, named):
    repo = _repo(tmp_path, "")
    (repo / ".git" / file).write_text(text, encoding="utf-8")
    assert far_setting(str(repo)) == named


@needs_git
def test_a_git_file_that_leads_away_is_found_in_folders_below_too(tmp_path, monkeypatch):
    monkeypatch.setattr(near_git.sys, "platform", "win32")
    repo = _repo(tmp_path, "")
    assert far_setting(str(repo), look=True) is None
    near_git._looked.clear()
    (repo / "a" / "b").mkdir(parents=True)
    (repo / "a" / "b" / ".git").write_text(f"gitdir: {FAR}/x\n", encoding="utf-8")
    assert far_setting(str(repo)) is None
    assert far_setting(str(repo), look=True) == f"{os.path.join('a', 'b')}: .git"
    assert far_setting(str(repo / "a" / "b")) == ".git"


@needs_git
@pytest.mark.parametrize("inner", ["plain folder", "not valid", "no target"])
def test_a_folder_that_git_passes_over_hides_nothing(tmp_path, inner):
    top = tmp_path / "top"
    (top / "pkg").mkdir(parents=True)
    if inner == "plain folder":
        (top / "pkg" / "commondir").write_text(f"{FAR}/x\n", encoding="utf-8")
        for head in ("ref: refs/heads/master\n", "A" * 40 + "\n"):
            (top / "pkg" / "HEAD").write_text(head, encoding="utf-8")
            assert far_setting(str(top / "pkg")) == "commondir"
        return
    _run(top, "init", "-q")
    _run(top, "config", "core.excludesFile", f"{FAR}/x")
    dot_git = top / "pkg" / ".git"
    if inner == "not valid":
        for name in ("objects", "refs"):
            (dot_git / name).mkdir(parents=True)
        (dot_git / "HEAD").write_bytes(b"ref:\x0brefs/heads/x\n")
    elif os.name == "nt":
        import _winapi
        (tmp_path / "gone").mkdir()
        _winapi.CreateJunction(str(tmp_path / "gone"), str(dot_git))
        (tmp_path / "gone").rmdir()
    else:
        dot_git.symlink_to(tmp_path / "gone")
    assert far_setting(str(top / "pkg")) == "core.excludesfile"


@needs_git
@pytest.mark.parametrize("name", ["modules/group/lib", "modules/logs", "modules/a/logs", "worktrees/wt/modules/lib"])
def test_the_git_folder_of_a_submodule_is_looked_at(tmp_path, name):
    repo = _repo(tmp_path, "")
    _run(repo, "worktree", "add", "-q", str(tmp_path / "wt"))
    module = repo / ".git" / name
    if name == "modules/a/logs":
        module.parent.mkdir(parents=True)
        (module.parent / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    repo = tmp_path / "wt" if "wt" in name else repo
    (module / "objects" / "info").mkdir(parents=True)
    (module / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    assert far_setting(str(repo), look=True) is None
    (module / "objects" / "info" / "alternates").write_text(f"{FAR}/objects\n", encoding="utf-8")
    assert "alternates" in str(far_setting(str(repo), look=True))


@needs_git
def test_what_git_cannot_read_above_a_repository_does_not_matter(tmp_path, monkeypatch):
    outer = tmp_path / "outer"
    outer.mkdir()
    _run(outer, "init", "-q")
    (outer / "objects").mkdir()
    (outer / "HEAD").write_text("the head of the project\n", encoding="utf-8")
    (outer / "config").write_text("a: [b\n", encoding="utf-8")
    assert far_setting(str(outer), look=True) is None
    inner = _repo(outer, "")
    (outer / ".git" / "config").write_text("[core\n", encoding="utf-8")
    assert far_setting(str(inner), look=True) is None
    assert str(far_setting(str(outer))).startswith("unreadable")

    def late(*_args):
        raise OSError("git did not answer")
    monkeypatch.setattr(near_git.sys, "platform", "win32")
    monkeypatch.setattr(shell_guard, "_ask_git", late)
    assert "cannot be judged" in git_tools.tool_git_status(inner).output


@needs_git
def test_files_that_name_each_other_without_end_are_given_up(tmp_path):
    repo = _repo(tmp_path, "")
    (repo / ".git" / "objects" / "info" / "alternates").write_text("../objects\n" * 4, encoding="utf-8")
    assert far_setting(str(repo)) is None
    for n in range(9):
        (repo / ".git" / f"i{n}").write_text(f"[include]\n\tpath = i{n + 1}\n" * 3, encoding="utf-8")
    _run(repo, "config", "include.path", "i0")
    assert far_setting(str(repo)) == "unreadable (too many settings files)"
    assert "cannot be judged" in git_tools.tool_git_status(repo).output


_SETTINGS = {
    "plain": "[core]\n\tbare = false\n[remote \"origin\"]\n\turl = https://h/a.git\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n",
    "bom and windows lines": "\ufeff[User]\r\n\tName = J\u00f6rg \"M  \" x ; note\r\n\temail\r\n",
    "quotes and lines": '[a "B.c \\"d\\" \\\\"] k = "x # y" z\\\n  more # end\n\tn = a\\tb\\\\c\n[A]K2=1\n',
    "old names": "[branch.Main]\n\tremote = x\n",
    "included": "[include]\n\tpath = w\u00f6rk/more\n[alias]\n\tst = status\n[include]\n\tpath = missing\n",
    "conditional": '[includeIf "gitdir:**"]\n\tpath = w\u00f6rk/more\n',
}


@needs_git
@pytest.mark.parametrize("name", sorted(_SETTINGS))
def test_settings_are_read_as_git_reads_them(tmp_path, name):
    repo = tmp_path / "r\u00e4um"
    repo.mkdir()
    _run(repo, "init", "-q")
    folder = repo / ".git"
    (folder / "w\u00f6rk").mkdir()
    (folder / "w\u00f6rk" / "more").write_text("[include]\n\tpath = ../last\n[x]\n\ty = 1\n", encoding="utf-8")
    (folder / "last").write_text("[x]\n\tz = \"  2 \"\n", encoding="utf-8")
    text = (folder / "config").read_text(encoding="utf-8")
    (folder / "config").write_bytes((_SETTINGS[name] + ("\n" if name != "plain" else "") + text).encode("utf-8"))
    said = subprocess.run(["git", "config", "--list", "-z", "--local", "--includes"], cwd=repo, capture_output=True,
                          check=True).stdout.decode("utf-8")
    ours = [".".join(filter(None, (s.section, s.name, s.key))) + ("" if s.value is None else "\n" + s.value)
            for s in near_git.own_settings(str(folder), str(folder), str(repo))]
    assert ours == said.split("\0")[:-1]


@needs_git
def test_ordinary_repositories_and_the_persons_own_settings_keep_git(tmp_path, monkeypatch):
    settings = tmp_path / "gitconfig"
    settings.write_text(f"[core]\n\texcludesFile = {FAR}/mine\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    (tmp_path / "x").mkdir()
    inner = _repo(tmp_path / "x", "")
    repo = _repo(tmp_path, f'[remote "nas"]\n\turl = {FAR}/a.git\n\tpushurl = {FAR}/b.git\n[url "{FAR}/"]\n\tinsteadOf = n:\n'
                           "[core]\n\texcludesFile = .git/info/mine\n\tcommentString = //\n"
                           '[svn-remote "svn"]\n\turl = file:////nas/svn/x\n[diff "x"]\n\txfuncname = "//.*"\n')
    _run(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "lib")
    _run(repo, "worktree", "add", "-q", str(tmp_path / "wt"))
    for folder in (repo, repo / "lib", tmp_path / "wt", tmp_path):
        assert far_setting(str(folder), look=True) is None


@windows
@pytest.mark.parametrize("root, value, near", [
    (r"\\nas\team\p", r"\\nas\team\p\build", True),
    (r"\\nas\team\p", "//NAS/Team/other", True),
    (r"\\nas\team\p", r"\\nas\else\p", False),
    (r"\\wsl.localhost\Ubuntu\home\me\p", "/home/me/p/.git/worktrees/x", True),
    (r"\\wsl$\Ubuntu\home\me\p", r"\\wsl$\Ubuntu\home\me\build", True),
    (r"Z:\p", r"Z:\p\build", True),
    (r"Z:\p", r"\\nas\team\p\.git", True),
    (r"C:\p", r"\\corp\home\me\.gradle", True),
    (r"C:\p", r"\\nas\team\p", False),
    (r"C:\p", r"Z:\p", False),
    (r"C:\p", "build", True),
])
def test_the_share_of_the_project_and_of_the_home_folder_stay_open(monkeypatch, root, value, near):
    monkeypatch.setattr("localm.pathsafe.is_mapped_network_drive", lambda raw: raw[:2].upper() == "Z:")
    monkeypatch.setattr(data_guard, "_first_link_target", lambda path: None)
    monkeypatch.setattr(os.path, "expanduser", lambda path: path.replace("~", r"\\corp\home\me"))
    monkeypatch.setattr(os.path, "realpath", lambda path, **k: r"\\nas\team" + "\\" if path == "Z:\\" else path)
    assert (local_path(value, root) is not None) is near
    if value == r"Z:\p":
        assert local_path(value, root, mapped=True)
