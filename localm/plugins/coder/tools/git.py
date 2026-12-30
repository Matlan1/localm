# SPDX-License-Identifier: AGPL-3.0-or-later
"""Git tools: the shared ``_git`` runner plus the status/diff/log read commands
and the commit/push/create-branch write commands.

Also holds the git-worktree helpers used by ``tools/parallel.py`` to give each
concurrently-dispatched child agent its own isolated checkout. Those are plain
helpers, NOT entries in TOOL_REGISTRY: handing the model a raw ``git worktree add``
would let it create checkouts at arbitrary paths for no benefit the parallel
dispatch does not already provide. Keeping them un-exposed keeps the blast radius
to the one caller that needs them."""

from __future__ import annotations

import codecs
import json
import os
import re
from pathlib import Path
from typing import IO, Callable, Optional

from .. import near_git
from ..data_guard import real_local, near_path
from .base import (
    NOTHING, SubprocessResult, ToolResult, _confine, _partial_on_timeout, _truncate, because, run_subprocess,
)

_NULL_DEVICE = "NUL" if os.name == "nt" else "/dev/null"

_HARDENING_CONFIG = (
    "core.fsmonitor=",
    f"core.hooksPath={_NULL_DEVICE}",
    "protocol.ext.allow=never",
    "safe.bareRepository=explicit",
    "diff.external=",
)

_NO_DRIVER_COMMANDS = frozenset({"diff", "log", "show"})

_DROPPED_ENV = ("GIT_EXTERNAL_DIFF", "GIT_PAGER", "PAGER")


def git_argv(*args: str, config: tuple[str, ...] = ()) -> list[str]:
    """Full argv for a git command that cannot run a program named by the
    repository: fsmonitor, hooks, ext:: transports and a discovered bare
    repository are switched off, and diff, log and show skip external diff
    and textconv drivers. *config* adds ``key=value`` settings."""
    argv = ["git"]
    for item in (*_HARDENING_CONFIG, *config):
        argv += ["-c", item]
    if args and args[0] in _NO_DRIVER_COMMANDS:
        return [*argv, args[0], "--no-ext-diff", "--no-textconv", *args[1:]]
    return [*argv, *args]


# In a partial clone git downloads objects it is missing. git 2.45 and newer leave
# them out under this variable.
NO_LAZY_FETCH = {"GIT_NO_LAZY_FETCH": "1"}
_LEFT_OUT = ("lazy fetching disabled", "from promisor remote", "fatal: Cannot read blob")
_git_numbers: list[tuple[int, int]] = []


def _stops_lazy_fetch() -> bool:
    """Whether the installed git honours :data:`NO_LAZY_FETCH`. False when its version cannot be read."""
    if not _git_numbers:
        said = run_subprocess(["git", "--version"], Path(__file__).parent, timeout=10)
        found = re.search(r"(?<!\d)(\d++)\.(\d++)", str(said.stdout or ""))
        if found is None:
            return False
        _git_numbers.append((int(found[1]), int(found[2])))
    return _git_numbers[0] >= (2, 45)


def partial_clone(cwd: Path) -> bool:
    """Whether the repository git uses at *cwd* is a partial clone."""
    from .. import shell_guard
    try:
        return any(key in ("promisor", "partialclone")
                   for _section, _name, key, _value in shell_guard._git_settings(str(cwd)))
    except (OSError, ValueError):
        return False


def downloads_unasked(cwd: Path) -> bool:
    """Whether git at *cwd* may download objects for a command that only reads, although
    the network mode is not ``allow``: a partial clone with a git older than 2.45."""
    from localm.netpolicy import network_mode
    return network_mode() != "allow" and not _stops_lazy_fetch() and partial_clone(cwd)


def left_objects_out(cwd: Path, output: str) -> bool:
    """Whether *output* of a git command run at *cwd* under :data:`NO_LAZY_FETCH` says
    that objects of a partial clone were missing."""
    return any(said in output for said in _LEFT_OUT) and partial_clone(cwd)


def _read_env() -> Optional[dict]:
    """The environment of a git read tool: without downloads unless the network mode is ``allow``."""
    from localm.netpolicy import network_mode
    return None if network_mode() == "allow" else {**os.environ, **NO_LAZY_FETCH}


def git_env(env: Optional[dict] = None) -> dict:
    """Environment for a hardened git: *env* (default ``os.environ``) copied,
    with program-naming variables removed. The system and global config stay in
    effect (line endings, credential helper, symlinks); the ``-c`` settings in
    :func:`git_argv` override them for every hardened key. See
    test_system_line_ending_config_still_applies."""
    out = dict(os.environ if env is None else env)
    for name in _DROPPED_ENV:
        out.pop(name, None)
    return out


def repo_runs_programs(cwd: Path) -> bool:
    """True when the repository at *cwd* has local configuration or hooks that
    can make a read command run a program, or that cannot be inspected."""
    from .. import shell_guard
    try:
        return shell_guard._git_runs_programs(str(cwd), str(cwd))
    except Exception:
        return True


_UNREAD_SETTINGS = "git settings that could not be read"


def git_programs(cwd: Path, push_to: Optional[str] = None) -> tuple[str, ...]:
    """The programs git may start when files of the repository at *cwd* are
    committed or checked out (shell_guard.commit_programs), or when it is pushed to the
    remote *push_to* (shell_guard.push_programs); one entry saying so when that cannot
    be told."""
    from .. import shell_guard
    try:
        return tuple(shell_guard.commit_programs(str(cwd)) if push_to is None
                     else shell_guard.push_programs(str(cwd), push_to.strip() or "origin"))
    except (OSError, ValueError) as e:
        return (f"{_UNREAD_SETTINGS} ({type(e).__name__})",)


def git_program_can_change(cwd: Path, program: str) -> bool:
    """Whether a file written in the project at *cwd* can change what *program*
    (:func:`git_programs`) does: a word of it names a file, folder or Python
    module that exists in the project now, or cannot be placed (a variable, a
    wildcard, an escaped space), or it stands for settings kept elsewhere."""
    if program.startswith((_UNREAD_SETTINGS, "settings from ", "hooks in ")) or re.search(r"[$`~*?\[]|\\ ", program):
        return True
    words = {w.strip("\"'") for w in re.split(r"[\s;|&=()<>]+", program)}
    words |= {a or b for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', program)}
    folders = [near_path(cwd)]
    while not (folders[-1] / ".git").exists() and folders[-1].parent != folders[-1]:
        folders.append(folders[-1].parent)
    top = os.path.realpath(folders[-1])
    for word in words - {""}:
        module = word.replace(".", "/")
        for folder in folders:
            for name in (word, module, module + ".py"):
                path = os.path.join(folder, name)
                if real_local(path, str(folder), mapped=True) is None:
                    return True
                real = os.path.normcase(os.path.realpath(path))
                if os.path.exists(path) and real.startswith(os.path.normcase(top)):
                    return True
    return False


def unread_settings(programs: tuple[str, ...]) -> bool:
    """Whether *programs* (:func:`git_programs`) say that the settings cannot be read."""
    return any(program.startswith(_UNREAD_SETTINGS) for program in programs)


def git_start_note(programs: tuple[str, ...]) -> str:
    """One line naming all *programs* (:func:`git_programs`) for a question, each whole
    and quoted, with control and non-ASCII characters escaped; "" when there are none."""
    if not programs:
        return ""
    return f"This repository's git settings start programs here: {', '.join(map(json.dumps, programs))}."


def far_refusal(cwd: Path, look: bool = False) -> Optional[str]:
    """Why git is not run in *cwd*: its repository leads git to another computer
    (near_git.far_setting, *look* as there). None when it may run."""
    found = near_git.far_setting(str(cwd), look)
    return None if found is None else (
        f"git was not run: {found} in this repository "
        + ("cannot be judged." if found.startswith("unreadable") else "leads to another computer."))


def run_git(argv_args: tuple, cwd: Path, *, timeout: float,
            env: Optional[dict] = None, config: tuple[str, ...] = (), stdin: Optional[IO[bytes]] = None):
    """Run a hardened git and return the raw SubprocessResult, one with an error when the
    repository leads git to another computer (:func:`far_refusal`)."""
    refused = None if (os.environ if env is None else env).get("GIT_DIR") else far_refusal(cwd)
    if refused is not None:
        return SubprocessResult(ok=False, error=refused)
    return run_subprocess(git_argv(*argv_args, config=config), cwd, timeout=timeout,
                          env=git_env(env), stdin=stdin)


def _not_run(result, command: str) -> Optional[str]:
    """Why the git *command* behind *result* did not run to its end, or None."""
    if result.not_found:
        return "git not found in PATH"
    if result.timed_out:
        return f"git {command} timed out{_partial_on_timeout(result)}"
    return result.error


def _git(cwd: Path, *args: str, timeout: int = 10, env: Optional[dict] = None,
         config: tuple[str, ...] = (),
         words: Optional[Callable[[str], str]] = None) -> tuple[str, bool]:
    """Run a hardened git command and return (output, ok).

    *env* is the base environment (default ``os.environ``); the hardening
    variables are applied on top of it. *words* rewrites what git says itself
    (its error output and why it did not run), never its standard output.
    """
    result = run_git(args, cwd, timeout=timeout, env=env, config=config)
    failed = _not_run(result, args[0])
    if failed is not None:
        return (words(failed) if words else failed), False
    stdout, stderr = str(result.stdout), str(result.stderr)
    if words:
        stderr = words(stderr)
    out = (stdout + stderr).strip() or "(no output)"
    return out, result.ok


# git's settings for a restricted session: paths as the project folder sees them,
# letters outside ASCII as they are, and a submodule as one line under its path.
_RESTRICTED_GIT_CONFIG = ("status.relativePaths=true", "core.quotePath=false",
                          "diff.submodule=short")

_QUOTED_PATH = re.compile(r"""(['"])(?:[A-Za-z]:[\\/]|/|\\\\).*\1""")
# An absolute path and the rest of its line: a path may hold blanks.
_ABSOLUTE_PATH = re.compile(r"""(?<![\w.<>/\\-])(?:[A-Za-z]:[\\/]|/|\\\\).*""")
_NO_GIT_FAR = ("git was not run: a setting of this repository leads to another computer, "
               "or cannot be read.")


# A blank inside a quoted file name: what follows it does not start a path.
_IN_QUOTED_NAME = re.compile(r"""(?:^|[\s(])'[^']*\s$""")


def _restricted_words(prefix: str) -> Callable[[str], str]:
    """A rewrite of what git says itself for a restricted session: a path written
    from the repository root is written as seen from the project folder (*prefix*,
    below that root), and every absolute path ``<path>``; an unquoted one takes the
    rest of its line with it. Never for file content."""
    parts = [part for part in prefix.split("/") if part]
    heads = [r"[\\/]".join(map(re.escape, parts[:depth])) for depth in range(len(parts), 0, -1)]
    above = re.compile(rf"(?<![\w.\\/-])(?:{'|'.join(f'({head})' for head in heads)})[\\/]") if heads else None

    def seen_from_project(found: re.Match) -> str:
        if _IN_QUOTED_NAME.search(found.string[:found.start()].rpartition("\n")[2]):
            return found.group(0)
        return "../" * ((found.lastindex or 1) - 1)

    def words(text: str) -> str:
        if above:
            text = above.sub(seen_from_project, text)
        text = _QUOTED_PATH.sub(r"\1<path>\1", text)
        return _ABSOLUTE_PATH.sub("<path>", text)
    return words


def _project_prefix(cwd: Path) -> str:
    """The project folder below the repository root, ending in "/", or ""."""
    found = run_git(("rev-parse", "--show-prefix"), cwd, timeout=10,
                    config=_RESTRICTED_GIT_CONFIG)
    return str(found.stdout).strip() if found.ok else ""


_RISKY_REFUSAL = ("refused: this repository's configuration or hooks can run "
                  "programs, so git is not run on it")


# A path that starts with two separators, also behind the magic words of a pathspec.
_FAR_PATH = re.compile(r"(?:^|[:)!^])(?:[\\/]{2}|[\\/]\?\?[\\/])")


def _refuse_risky(cwd: Path, name: str, path: str = "",
                  restricted: bool = False) -> Optional[ToolResult]:
    if _FAR_PATH.search(str(path or "")):
        return ToolResult.error(f"{name} was not run: '{path}' is outside the project folder.")
    far = far_refusal(cwd, look=True)
    if far is not None:
        return ToolResult.error(_NO_GIT_FAR if restricted else far)
    if repo_runs_programs(cwd):
        return ToolResult.error(f"{name} {_RISKY_REFUSAL}")
    if name != "git status" and downloads_unasked(cwd):
        return ToolResult.error(
            f"{name} was not run: this is a partial clone, and a git older than 2.45 cannot be "
            "kept from downloading. The same command through run_shell asks first.")
    return None


_PATH_UNKNOWN = ("Path not found: {path} is not in the working tree and git has "
                 "no record of it, so there is nothing to show for it.")


def _restricted_pathspecs(cwd: Path, path: str) -> list[str] | ToolResult:
    """The pathspecs a restricted session's git read is limited to: *path*, taken
    literally, or without one (or with one naming the folder) the whole project
    folder, in both cases without localm's data folder. Empty when the folder is
    the repository root and nothing has to be left out. The error to answer with
    when *path* leaves the folder or is localm's own data, or git fails or finds
    no repository."""
    from localm.config import home_dir
    from localm.pathsafe import is_unc_or_device_path

    from ..data_guard import in_data_folder
    try:
        root = cwd.resolve()
        if path and not is_unc_or_device_path(path) and (root / path).resolve() == root:
            path = ""
        prefix = run_git(("rev-parse", "--show-prefix"), cwd, timeout=10)
        if not prefix.ok:
            return ToolResult.error(_not_run(prefix, "rev-parse")
                                    or str(prefix.stderr).strip()
                                    or "git found no repository")
        target = _confine(cwd, path or ".")
        if path and in_data_folder(target):
            return ToolResult.error(
                f"'{path}' is localm's own data, which a restricted session may "
                "not touch.")
        home = home_dir().resolve()
        specs = [f":(literal){target.relative_to(root).as_posix()}" if path else "."]
        if home == root or home in root.parents:
            return ToolResult.error(
                "This folder is inside localm's data folder, which a restricted "
                "session may not touch.")
        if root in home.parents:
            specs.append(f":(exclude,literal){home.relative_to(root).as_posix()}")
        if specs == ["."] and not str(prefix.stdout).strip():
            specs = []
    except (PermissionError, OSError, ValueError) as exc:
        return ToolResult.error(str(exc))
    return specs


_MAX_LINK_HOPS = 32


def _stays_inside(path: str, roots: list[str], hops: int = 0) -> bool:
    """Whether *path* lies under one of *roots* (the project folder's absolute,
    case-folded forms) once every junction and link met below it is followed.
    Only paths below a root are looked at, so a link that leads elsewhere is not
    opened."""
    from ..data_guard import _is_link
    path = os.path.normpath(path)
    folded = os.path.normcase(path)
    root = next((r for r in roots
                 if folded == r or folded.startswith(os.path.join(r, ""))), None)
    if root is None:
        return False
    current = path[:len(root)]
    parts = [part for part in path[len(root):].split(os.sep) if part]
    for i, part in enumerate(parts):
        current = os.path.join(current, part)
        if not _is_link(current):
            continue
        if hops >= _MAX_LINK_HOPS:
            return False
        target = os.readlink(current)
        if target.startswith("\\\\?\\UNC\\"):
            target = "\\\\" + target[8:]
        elif target.startswith("\\\\?\\"):
            target = target[4:]
        if not os.path.isabs(target):
            target = os.path.join(os.path.dirname(current), target)
        return _stays_inside(os.path.join(target, *parts[i + 1:]), roots, hops + 1)
    return True


def _linked_out_excludes(cwd: Path, specs: list[str]) -> list[str] | ToolResult:
    """*specs* with an exclude for every place a junction or link takes a
    changed, deleted or untracked file they cover outside the project folder:
    the first part of the file's path that leaves it."""
    listed = run_git(("ls-files", "-z", "--modified", "--deleted", "--others",
                      "--exclude-standard", "--", *(specs or ["."])), cwd, timeout=15)
    if not listed.ok:
        return ToolResult.error(_not_run(listed, "ls-files")
                                or str(listed.stderr).strip()
                                or "git could not list the files")
    folder = os.path.abspath(cwd)
    roots = [os.path.normcase(folder), os.path.normcase(str(cwd.resolve()))]
    inside: dict[str, bool] = {}
    out = list(specs)
    for name in filter(None, str(listed.stdout).split("\0")):
        parts = name.rstrip("/").split("/")
        for depth in range(1, len(parts) + 1):
            prefix = "/".join(parts[:depth])
            if prefix not in inside:
                try:
                    inside[prefix] = _stays_inside(os.path.join(folder, prefix), roots)
                except (OSError, ValueError):
                    inside[prefix] = False
                if not inside[prefix]:
                    out.append(f":(exclude,literal){prefix}")
            if not inside[prefix]:
                break
    if len(out) > len(specs) and not specs:
        out.insert(0, ".")
    return out


def _path_unknown(cwd: Path, path: str, spec: str = "",
                  config: tuple[str, ...] = ()) -> bool:
    """True when *path* is not on disk, not tracked and in no commit's history,
    so an empty answer for it means "no such path", not "no changes". *spec* is
    the pathspec git is asked with, when it is not *path* itself."""
    try:
        if (cwd / path).exists():
            return False
    except (OSError, ValueError):
        return False
    _, tracked = _git(cwd, "ls-files", "--error-unmatch", "--", spec or path)
    if tracked:
        return False
    out, ok = _git(cwd, "log", "-1", "--all", "--format=%h", "--", spec or path,
                   config=config)
    return ok and out == "(no output)"


def tool_git_status(cwd: Path, _restricted: bool = False) -> ToolResult:
    """Return the output of `git status --short` in the working directory; for a
    restricted session, of the working directory only."""
    refused = _refuse_risky(cwd, "git status", restricted=_restricted)
    if refused is not None:
        return refused
    args = ["status", "--short", "--branch"]
    # Finding renames reads file contents.
    if downloads_unasked(cwd):
        args.append("--no-renames")
    extra: dict = {}
    if _restricted:
        words = _restricted_words(_project_prefix(cwd))
        specs = _restricted_pathspecs(cwd, "")
        if not isinstance(specs, ToolResult):
            specs = _linked_out_excludes(cwd, specs)
        if isinstance(specs, ToolResult):
            return ToolResult.error(words(specs.output))
        if specs:
            args += ["--", *specs]
        extra = {"config": _RESTRICTED_GIT_CONFIG, "words": words}
    out, ok = _git(cwd, *args, env=_read_env(), **extra)
    return ToolResult(ok=ok, output=out, summary=f"git status ({len(out.splitlines())} lines)")


def tool_git_diff(cwd: Path, path: str = "", staged: bool = False,
                  _restricted: bool = False) -> ToolResult:
    """
    Return `git diff` output.

    Parameters
    ----------
    path   : limit diff to this file or directory (optional)
    staged : if True, show staged changes (`git diff --cached`)

    A restricted session sees the working directory only, gets no summary above
    the diff, and sees a conflicted file compared with this side of the merge.
    """
    refused = _refuse_risky(cwd, "git diff", path, restricted=_restricted)
    if refused is not None:
        return refused
    # git names paths from the repository root in its summary of a conflicted file
    # and in a diff of both sides; the restricted form has neither.
    args = ["diff", "-p"] if _restricted else ["diff", "--stat", "-p"]
    if staged:
        args.append("--cached")
    elif _restricted:
        args.append("-2")
    specs = [path] if path else []
    extra: dict = {}
    if _restricted:
        words = _restricted_words(_project_prefix(cwd))
        limited = _restricted_pathspecs(cwd, path)
        if not isinstance(limited, ToolResult) and not staged:
            limited = _linked_out_excludes(cwd, limited)
        if isinstance(limited, ToolResult):
            return ToolResult.error(words(limited.output))
        specs = limited
        args.append("--relative")
        extra = {"config": _RESTRICTED_GIT_CONFIG, "words": words}
    if specs:
        args += ["--", *specs]
    out, ok = _git(cwd, *args, timeout=15, env=_read_env(), **extra)
    if ok and path and specs and out == "(no output)" and _path_unknown(cwd, path, specs[0]):
        return ToolResult.error(_PATH_UNKNOWN.format(path=path))
    out, trunc = _truncate(out)
    return ToolResult(ok=ok, output=out, summary="git diff" + (" --cached" if staged else ""), truncated=trunc)


def tool_git_log(cwd: Path, n: int = 10, path: str = "",
                 _restricted: bool = False) -> ToolResult:
    """Return the last n commits as a compact log; for a restricted session, the
    commits of the working directory only."""
    refused = _refuse_risky(cwd, "git log", path, restricted=_restricted)
    if refused is not None:
        return refused
    args = ["log", f"--max-count={n}", "--oneline", "--decorate"]
    specs = [path] if path else []
    config: tuple[str, ...] = ()
    extra: dict = {}
    if _restricted:
        words = _restricted_words(_project_prefix(cwd))
        limited = _restricted_pathspecs(cwd, path)
        if isinstance(limited, ToolResult):
            return ToolResult.error(words(limited.output))
        specs = limited
        # A user's log.follow would report commits of the file under other folders.
        config = ("log.follow=false", *_RESTRICTED_GIT_CONFIG)
        extra = {"words": words}
    if specs:
        args += ["--", *specs]
    out, ok = _git(cwd, *args, config=config, env=_read_env(), **extra)
    if (ok and path and specs and out == "(no output)"
            and _path_unknown(cwd, path, specs[0], config)):
        return ToolResult.error(_PATH_UNKNOWN.format(path=path))
    return ToolResult(ok=ok, output=out, summary=f"git log -{n}")


PRIVATE_PROJECT_PATHS = (
    ".localcoder/sessions",
    ".localcoder/repl_history",
    ".localcoder/checkpoint.json",
)


def _ignore_file_bytes(path: Path) -> Optional[bytes]:
    """The bytes of the ignore file *path*, b"" when there is none, None when its mark
    says it is UTF-16 or UTF-32, which git does not read. Raises OSError."""
    data = path.read_bytes() if path.exists() else b""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_BE)):
        return None
    return data


def _ignore_lines(data: bytes) -> set:
    """The lines of an ignore file as git reads them: without the UTF-8 mark and the
    spaces and returns that end a line."""
    return {line.rstrip(b" \r") for line in data.removeprefix(codecs.BOM_UTF8).split(b"\n")}


def ensure_private_state_ignored(project: Path) -> None:
    """Make git ignore localm's own session files in *project*.

    Adds the missing entries of ``PRIVATE_PROJECT_PATHS`` to
    ``.localcoder/.gitignore`` (created if absent); existing lines are kept and
    the rest of ``.localcoder`` stays committable. Raises OSError when the file
    cannot be written, so a caller never writes private state it could not
    protect."""
    folder = project / ".localcoder"
    wanted = []
    for rel in PRIVATE_PROJECT_PATHS:
        name = rel.split("/", 1)[1]
        wanted.append("/" + name + ("/" if name == "sessions" else ""))
    ignore = folder / ".gitignore"
    folder.mkdir(parents=True, exist_ok=True)
    data = _ignore_file_bytes(ignore)
    if data is None:
        raise OSError(f"git cannot read {ignore}: it is not saved as UTF-8 or ANSI text")
    have = _ignore_lines(data)
    missing = [w for w in wanted if w.encode() not in have]
    if not missing:
        return
    sep = "" if (not data or data.endswith(b"\n")) else "\n"
    with ignore.open("ab") as fh:
        fh.write((sep + "".join(m + "\n" for m in missing)).encode())


def _unstage_private(cwd: Path) -> Optional[str]:
    """Take localm's own session files out of the index; the error text, or None."""
    out, ok = _git(cwd, "reset", "-q", "--", *PRIVATE_PROJECT_PATHS)
    return None if ok else out


def tool_git_commit(
    cwd: Path,
    message: str,
    files: Optional[list] = None,
) -> ToolResult:
    """
    Stage files and create a git commit.

    Parameters
    ----------
    message:
        Commit message.
    files:
        List of file paths to stage.  When omitted, stages every change,
        new untracked files included (``git add -A``; ignored files stay out).

    localm's own session state in the project (``PRIVATE_PROJECT_PATHS``:
    transcripts, input history, a legacy checkpoint) is never committed, whether
    or not it is named in *files*. Staging a file starts the filters the
    repository names; the caller asks first (:func:`git_start_note`).
    """
    # Stage
    if files:
        for f in files:
            out, ok = _git(cwd, "add", "--", f)
            if not ok:
                return ToolResult.error(f"Failed to stage '{f}': {out}")
    else:
        out, ok = _git(cwd, "add", "-A")
        if not ok:
            return ToolResult.error(f"Failed to stage changes: {out}")

    failed = _unstage_private(cwd)
    if failed is not None:
        return ToolResult.error(
            f"Not committed: localm's own session files could not be kept out of "
            f"the commit: {failed}")

    # Commit
    out, ok = _git(cwd, "commit", "-m", message, timeout=30)
    if not ok:
        if "nothing to commit" in out.lower() or "nothing added to commit" in out.lower():
            return ToolResult.success(
                "Nothing to commit, working tree clean.",
                summary="git commit - nothing to commit", outcome=NOTHING,
                why=because("nothing_to_commit"),
            )
        return ToolResult.error(f"git commit failed: {out}")

    return ToolResult.success(out, summary=f"git commit: {message[:60]}")


_REMOTE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_PUSH_REFUSED_REF_RE = re.compile(r"^ ! \[", re.MULTILINE)
_PUSH_ACCEPTED_REF_RE = re.compile(r"^ [ +*-] \S", re.MULTILINE)
_PUSH_BEHIND_RE = re.compile(
    r"^ ! \[(?:remote )?rejected\] .*\((?:non-fast-forward|fetch first)\)\s*$",
    re.MULTILINE)


def _push_failure(out: str) -> str:
    """The answer to a failed push whose git output is *out*.

    The remote is called ahead only where git refused a ref as
    ``(non-fast-forward)`` or ``(fetch first)``, and unchanged only where git
    refused a ref and accepted none. Every other failure is git's own text."""
    unchanged = (" Nothing was changed on the remote."
                 if _PUSH_REFUSED_REF_RE.search(out)
                 and not _PUSH_ACCEPTED_REF_RE.search(out) else "")
    if _PUSH_BEHIND_RE.search(out):
        return ("git push was rejected: the remote has commits the rejected branch "
                f"does not have, or that branch moved there.{unchanged} Fetch and "
                f"merge or rebase, then push again.\n{out}")
    return f"git push failed.{unchanged}\n{out}"


def _current_branch_name(cwd: Path) -> str:
    """The branch HEAD is on, also when it has no commit yet; "" when HEAD is detached."""
    out, ok = _git(cwd, "symbolic-ref", "--short", "-q", "HEAD")
    if not ok:
        return ""
    return out.splitlines()[0].strip() if out and out != "(no output)" else ""


def _has_upstream(cwd: Path, branch: str) -> bool:
    _, ok = _git(cwd, "rev-parse", "--abbrev-ref", "--symbolic-full-name",
                 f"{branch}@{{upstream}}")
    return ok


def _remote_names(cwd: Path) -> Optional[list[str]]:
    out, ok = _git(cwd, "remote")
    if not ok:
        return None
    return [] if out == "(no output)" else [n.strip() for n in out.splitlines() if n.strip()]


def git_push_refusal(cwd: Path, remote: str, branch: str) -> Optional[str]:
    """Why a ``git_push`` of *branch* (empty for the current branch) to *remote* is
    certain to fail, as a plain sentence, or None when it can be tried.

    Covers a repository with no remote, a remote name this repository does not
    have, and a detached HEAD with no branch named. Reads git's configuration
    only."""
    names = _remote_names(cwd)
    if names is None:
        return None
    if not names:
        return ("This repository has no remote, so there is nowhere to push. Add "
                "one with `git remote add <name> <url>`.")
    if _REMOTE_NAME_RE.match(remote) and remote not in names:
        return (f"This repository has no remote named '{remote}'. Its remotes: "
                f"{', '.join(names)}. Pass remote=<name> to choose one.")
    if not branch and not _current_branch_name(cwd):
        return ("HEAD is detached, so there is no current branch to push. Name "
                "the branch with branch=<name>, or check a branch out first.")
    return None


def tool_git_push(
    cwd: Path,
    remote: str = "origin",
    branch: str = "",
) -> ToolResult:
    """Push a branch to a remote: the named *branch*, else the current one.

    A *remote* that is empty after stripping, or a *remote* or *branch* that
    begins with ``-``, is refused; the two are passed after ``--`` so git never
    reads either as an option. With no *branch* given, a current branch that has
    no upstream yet is pushed with ``--set-upstream`` and the answer says so."""
    remote = (remote or "origin").strip()
    branch = (branch or "").strip()
    for label, value in (("remote", remote), ("branch", branch)):
        if value.startswith("-"):
            return ToolResult.error(
                f"git push refused: the {label} {value!r} begins with '-', which "
                "git would read as an option.")
    if not remote:
        return ToolResult.error("git push refused: the remote is empty.")
    refusal = git_push_refusal(cwd, remote, branch)
    if refusal is not None:
        return ToolResult.error(f"git push refused: {refusal}")
    args = ["push"]
    sets_upstream = False
    if not branch:
        current = _current_branch_name(cwd)
        if current and not _has_upstream(cwd, current):
            args.append("--set-upstream")
            sets_upstream = True
            branch = current
    args += ["--", remote]
    if branch:
        args.append(branch)
    out, ok = _git(cwd, *args, timeout=60)
    if not ok:
        return ToolResult.error(_push_failure(out))
    if sets_upstream:
        out += (f"\nUpstream set: '{branch}' had none, so it now tracks "
                f"{remote}/{branch}.")
    return ToolResult.success(out, summary=f"git push {remote}")


# --------------------------------------------------------------------------
# Worktree helpers (used by tools/parallel.py; not registry tools)
# --------------------------------------------------------------------------

# Every worktree this feature creates is named with this prefix, so an orphan left
# behind by a hard kill is identifiable as OURS and can be reaped without guessing.
# A crash between "add" and "remove" cannot be prevented, only made discoverable.
WORKTREE_PREFIX = "coder-child-"

# Where child worktrees live, relative to the repo root. Matches the convention this
# repo already uses for agent worktrees.
WORKTREE_SUBDIR = Path(".claude") / "worktrees"


def git_repo_root(cwd: Path) -> Optional[Path]:
    """Absolute path of the repo containing *cwd*, or None if it is not a repo."""
    out, ok = _git(cwd, "rev-parse", "--show-toplevel")
    if not ok:
        return None
    first = out.splitlines()[0].strip() if out else ""
    return Path(first) if first else None


def git_current_branch(cwd: Path) -> str:
    """Current branch name, or "" when detached or unavailable."""
    out, ok = _git(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    if not ok:
        return ""
    name = out.splitlines()[0].strip() if out else ""
    return "" if name == "HEAD" else name


def git_is_dirty(cwd: Path) -> bool:
    """True when the working tree has staged, unstaged, or untracked changes."""
    out, ok = _git(cwd, "status", "--porcelain")
    if not ok:
        return False
    return bool(out.strip()) and out.strip() != "(no output)"


def _ensure_locally_ignored(repo: Path, rel: str) -> None:
    """Make *rel* ignored via .git/info/exclude (local, untracked).

    A worktree created INSIDE the repo shows up as untracked in the user's
    ``git status`` unless the path is ignored, which is noise we would be
    inflicting on their working tree. ``.git/info/exclude`` is the right lever:
    it is local-only and never committed, so we are not editing the user's
    tracked ``.gitignore`` behind their back. Best-effort by design - failing to
    tidy git status must never fail a dispatch - but we only skip silently when
    the path is ALREADY ignored, which is the benign case. A file in an encoding
    git does not read is left as it is, with a line in the debug log.
    """
    _, already = _git(repo, "check-ignore", "-q", rel)
    if already:
        return
    exclude = repo / ".git" / "info" / "exclude"
    try:
        existing = _ignore_file_bytes(exclude)
        if existing is None:
            from localm.debuglog import logger
            logger.debug("coder: %s is in an encoding git does not read, left as it is", exclude)
            return
        if rel.encode() in _ignore_lines(existing):
            return
        exclude.parent.mkdir(parents=True, exist_ok=True)
        sep = "" if (not existing or existing.endswith(b"\n")) else "\n"
        with exclude.open("ab") as fh:
            fh.write(f"{sep}# added by localm coder parallel dispatch\n{rel}\n".encode())
    except OSError:
        # Cosmetic only: without this the child worktree merely shows as untracked
        # in the user's git status. Never worth failing a dispatch over.
        pass


def git_worktree_add(repo: Path, path: Path, branch: str,
                     base: str = "HEAD") -> tuple[str, bool]:
    """Create a worktree at *path* on a NEW branch *branch* based at *base*.

    Always creates a fresh branch (``worktree add -b``). That is what keeps this
    safe on two counts the caller depends on:
    - the new worktree is never checked out on master (or any existing branch), so
      it cannot collide with a branch already checked out elsewhere; and
    - the SHARED main checkout is never switched, branched, or reset - ``worktree
      add`` only ever touches the new directory.
    """
    if not branch or branch in {"master", "main", "HEAD"}:
        return (f"refusing to create a child worktree on '{branch}': child work "
                "must go on its own fresh branch, never a shared one"), False
    # An existing branch would mean reusing state from a previous run; the caller
    # generates unique names, so a collision here is a bug worth reporting loudly
    # rather than silently resuming into someone else's branch.
    _, exists = _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}")
    if exists:
        return f"branch '{branch}' already exists; refusing to reuse it", False

    path.parent.mkdir(parents=True, exist_ok=True)
    # Ignore the worktrees DIRECTORY once, not each child path: a per-child entry
    # would grow .git/info/exclude by a line on every dispatch, forever.
    try:
        path.relative_to(repo)
    except ValueError:
        pass
    else:
        _ensure_locally_ignored(repo, WORKTREE_SUBDIR.as_posix() + "/")

    out, ok = _git(repo, "worktree", "add", "-b", branch, str(path), base, timeout=60)
    if ok:
        from ..toolchains import copy_made
        copy_made(path, repo)
    return out, ok


def git_worktree_remove(repo: Path, path: Path) -> tuple[str, bool]:
    """Remove the worktree at *path*.

    Deliberately NEVER passes ``--force``. A removal that fails because the tree is
    dirty or because a live process still holds it is a REAL condition, not a
    spurious error to bulldoze: ``--force`` would delete a child's uncommitted work,
    which is precisely the outcome this feature exists to prevent. The caller
    commits the child's work to its branch BEFORE removing, so a dirty tree here
    means something went wrong and the operator needs to know.

    What commands of the child left running in it is ended first.
    """
    from ..leftovers import end_in
    end_in(path)
    out, ok = _git(repo, "worktree", "remove", str(path), timeout=60)
    if ok:
        return out, True

    low = out.lower()
    if "locked" in low:
        reason = "the worktree is locked"
    elif "contains modified or untracked files" in low or "dirty" in low:
        reason = ("it still has uncommitted changes (the child's work was not "
                  "committed - not removing, so nothing is lost)")
    elif ("permission" in low or "being used" in low or "busy" in low
          or "not empty" in low):
        reason = ("a live process still holds it (this is real, not spurious - "
                  "something is still running in that directory)")
    else:
        reason = "git declined"
    return f"could not remove worktree {path}: {reason}: {out}", False


# `git worktree prune -n -v` reports each record it WOULD drop as
# "Removing worktrees/<name>: <reason>", where <name> is the administrative
# record under .git/worktrees/ and derives from the worktree directory's own
# basename.
_PRUNE_RECORD_RE = re.compile(r"^Removing\s+worktrees/(?P<name>.+?):")


def git_prune_child_worktrees(repo: Path) -> tuple[str, bool]:
    """Prune stale worktree records, but ONLY when every one of them is ours.

    `git worktree prune` takes no pathspec (`usage: git worktree prune [-n] [-v]
    [--expire <expire>]`), so a bare call drops the administrative record of
    EVERY registered worktree whose directory is currently missing - in the
    USER's repo, not just localm's. Git's own documentation names the victim: a
    worktree "stored on a portable device or network share which is not always
    mounted" is indistinguishable from an abandoned one, and recovering it needs
    `git worktree repair`.

    So: ask git what it WOULD prune, and prune only when every record listed is
    one of ours (the ``coder-child-`` prefix). Anything else, INCLUDING a line
    that cannot be parsed, fails CLOSED - the prune is skipped and the reason is
    reported. A leftover record of our own is harmless and already surfaced in
    the dispatch report; a dropped foreign record cannot be recovered from here.

    Returns (message, ok). ok=False means nothing was pruned and the message says
    what stopped it, for the caller to surface rather than swallow.
    """
    # Force git's own messages to English FOR THIS PROBE. The line we parse is
    # gettext-translated (git's source emits `Removing %s/%s: %s` through _()),
    # so on a build that ships message catalogs a localized line would fail the
    # regex below - and the fail-closed branch would then report OUR OWN records
    # as foreign, print a message that is simply untrue, and disable the cleanup
    # permanently on that machine. Merged onto os.environ, never passed bare:
    # env REPLACES the environment, and a git without PATH does not run at all.
    probe_env = {**os.environ, "LC_ALL": "C", "LANGUAGE": ""}
    out, ok = _git(repo, "worktree", "prune", "-n", "-v", timeout=30,
                   env=probe_env)
    if not ok:
        return f"could not check what `git worktree prune` would remove: {out}", False

    ours: list[str] = []
    foreign: list[str] = []
    for line in out.splitlines():
        text = line.strip()
        if not text or text == "(no output)":
            continue
        match = _PRUNE_RECORD_RE.match(text)
        if match is None:
            # An unrecognised line (a git output-format change, or a translated
            # build) means we cannot tell whose record it is. Fail closed.
            foreign.append(text)
        elif match.group("name").startswith(WORKTREE_PREFIX):
            ours.append(match.group("name"))
        else:
            foreign.append(match.group("name"))

    if foreign:
        return (
            "skipped `git worktree prune`: it would also drop worktree records "
            "this plugin does not own (" + "; ".join(foreign) + "). A worktree on "
            "an unmounted drive or network share looks missing to git, so pruning "
            "would discard it; restore one with `git worktree repair`."
        ), False
    if not ours:
        return "(nothing to prune)", True
    return _git(repo, "worktree", "prune", timeout=30)


def git_list_child_worktrees(repo: Path) -> list[Path]:
    """Every registered worktree whose directory name marks it as one of ours.

    Used to surface orphans left by a hard kill, so they can be reaped instead of
    silently accumulating.
    """
    out, ok = _git(repo, "worktree", "list", "--porcelain", timeout=30)
    if not ok:
        return []
    found: list[Path] = []
    for line in out.splitlines():
        m = re.match(r"^worktree\s+(.*)$", line.strip())
        if not m:
            continue
        p = Path(m.group(1).strip())
        if p.name.startswith(WORKTREE_PREFIX):
            found.append(p)
    return found


def git_commit_all_in(cwd: Path, message: str) -> tuple[str, bool]:
    """Stage and commit everything in *cwd*, including untracked files.

    Committing a child's work is what makes the worktree disposable: the BRANCH is
    the durable artifact the human reviews and merges, the worktree is transient.
    Committing is NOT merging - the parent's tree is untouched either way.
    """
    out, ok = _git(cwd, "add", "-A", timeout=30)
    if not ok:
        return f"failed to stage child work: {out}", False
    failed = _unstage_private(cwd)
    if failed is not None:
        return f"failed to keep localm's session files out of the commit: {failed}", False
    out, ok = _git(cwd, "commit", "-m", message, timeout=60)
    if not ok and "nothing to commit" in out.lower():
        return "nothing to commit", True
    return out, ok


def tool_git_create_branch(
    cwd: Path,
    name: str,
    checkout: bool = True,
) -> ToolResult:
    """
    Create a new git branch.

    Parameters
    ----------
    name:
        Branch name, e.g. ``feat/my-feature``.
    checkout:
        Switch to the new branch after creating it (default: True).
    """
    if checkout:
        out, ok = _git(cwd, "checkout", "-b", name)
    else:
        out, ok = _git(cwd, "branch", name)
    if not ok:
        return ToolResult.error(f"git branch failed: {out}")
    action = "created and checked out" if checkout else "created"
    text = out if out and out != "(no output)" else f"Branch '{name}' {action}."
    return ToolResult.success(text, summary=f"git branch {name}")
