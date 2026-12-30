# SPDX-License-Identifier: AGPL-3.0-or-later
"""Project tool hooks: user commands run before and after a coder tool call.

Declared in ``.localcoder/config.toml``::

    [[hooks.pre_tool_use]]
    matcher = "write_file|edit_file"     # regex matched against the whole tool
                                         # name; "*" or absent matches every tool
    command = "python scripts/guard.py"  # a string runs through the platform
                                         # shell; a list runs as an argv
    timeout = 30                         # seconds (default 60, at most 600)

    [[hooks.post_tool_use]]
    matcher = "write_file|edit_file|patch_file"
    command = ["ruff", "check", "--quiet", "."]

Each hook gets one JSON object on stdin, ASCII-only (other characters are
``\\uXXXX`` escapes)::

    {"event": "pre_tool_use", "tool": "write_file", "args": {...},
     "cwd": "<session folder>", "project_dir": "<folder holding .localcoder>",
     "plan_mode": false}

and a ``post_tool_use`` hook also gets ``"ok"`` (whether the tool succeeded),
``"output"`` (the tool's output, at most _PAYLOAD_OUTPUT_CAP characters) and
``"output_truncated"``. The command runs in the project folder with
``LOCALM_CODER_HOOK_EVENT``, ``LOCALM_CODER_TOOL`` and
``LOCALM_CODER_PROJECT_DIR`` set.

Exit codes:

* ``pre_tool_use``: 0 lets the call proceed. 2 blocks it, and the hook's stderr
  is the reason the model is given. Any other outcome (another exit code, a
  timeout, a command that cannot start) also blocks the call: a gate that could
  not give a verdict does not pass. An invalid ``pre_tool_use`` entry blocks
  every tool call until it is fixed.
* Untrusted hooks never run. A call an untrusted ``pre_tool_use`` hook matches
  is refused; untrusted ``post_tool_use`` hooks
  are skipped.
* ``post_tool_use``: 0 does nothing. 2 adds the hook's stderr to the tool result
  the model sees. Any other outcome is reported to the user as a warning and
  leaves the result unchanged. An invalid entry is reported and skipped.

Hooks of every matching entry run in the order declared; the first
``pre_tool_use`` hook that blocks stops the rest. Hooks never run in a
restricted session, and project hooks run only once trusted (hook_trust.py).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from localm.textguard import neutralise
from .data_guard import near_path

EVENTS = ("pre_tool_use", "post_tool_use")
PRE, POST = EVENTS

BLOCK_EXIT = 2
DEFAULT_TIMEOUT = 60.0
MAX_TIMEOUT = 600.0

_FEEDBACK_CAP = 4000
_PAYLOAD_OUTPUT_CAP = 100_000
_POLL_SECONDS = 0.25
_DRAIN_SECONDS = 2.0
_OUTPUT_CAP = 1_000_000
_ENTRY_KEYS = frozenset({"matcher", "command", "timeout"})


def display_safe(text: str) -> str:
    """*text* for display at a trust or run decision: printable ASCII kept,
    every other character (controls, bidi and zero-width marks, any non-ASCII)
    shown as a ``\\uXXXX`` or ``\\UXXXXXXXX`` escape, as
    :meth:`ToolHooks.describe_mcp` shows MCP servers."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x20 <= code < 0x7F:
            out.append(ch)
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    return "".join(out)


@dataclass(frozen=True)
class HookSpec:
    """One declared hook. *error* is set when the entry is invalid; an invalid
    entry matches every tool."""
    event: str
    index: int
    matcher: str = "*"
    command: Union[str, tuple[str, ...]] = ""
    timeout: float = DEFAULT_TIMEOUT
    error: Optional[str] = None
    regex: Optional[re.Pattern] = field(default=None, compare=False)

    @property
    def label(self) -> str:
        if self.index == 0:
            return "hooks table"
        return f"{self.event} hook #{self.index}"

    def command_text(self, limit: Optional[int] = 120) -> str:
        """The command as one line; cut to *limit* characters unless None."""
        text = (self.command if isinstance(self.command, str)
                else " ".join(self.command))
        if limit is None or len(text) <= limit:
            return text
        return text[:limit - 3] + "..."

    def matches(self, tool: str) -> bool:
        if self.error is not None or self.regex is None:
            return True
        return self.regex.fullmatch(tool) is not None


@dataclass
class HookOutcome:
    """What running one hook produced. *returncode* is None when the process
    did not finish (timed out, cancelled, or never started)."""
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    cancelled: bool = False
    start_error: Optional[str] = None

    def describe_failure(self, timeout: float) -> str:
        """A short phrase for an outcome that was not exit 0 or exit 2."""
        if self.start_error is not None:
            return f"could not start ({self.start_error})"
        if self.timed_out:
            return f"timed out after {timeout:g}s"
        if self.cancelled:
            return "was stopped because the run was cancelled"
        tail = _tail(self.stderr or self.stdout)
        return f"exited {self.returncode}" + (f": {tail}" if tail else "")


def _tail(text: str, cap: int = _FEEDBACK_CAP) -> str:
    text = (text or "").strip()
    return text if len(text) <= cap else "..." + text[-cap:]


def _parse_entry(event: str, index: int, entry: Any) -> HookSpec:
    def broken(msg: str) -> HookSpec:
        return HookSpec(event=event, index=index, error=msg)

    if not isinstance(entry, dict):
        return broken("an entry must be a table with a 'command'")
    unknown = sorted(set(entry) - _ENTRY_KEYS)
    if unknown:
        return broken("unknown key(s) " + ", ".join(repr(k) for k in unknown))

    command = entry.get("command")
    if isinstance(command, str):
        if not command.strip():
            return broken("'command' is empty")
        cmd: Union[str, tuple[str, ...]] = command
    elif (isinstance(command, list) and command
          and all(isinstance(a, str) for a in command) and command[0].strip()):
        cmd = tuple(command)
    else:
        return broken("'command' must be a non-empty string or list of strings")

    matcher = entry.get("matcher", "*")
    if not isinstance(matcher, str):
        return broken("'matcher' must be a string")
    matcher = matcher.strip()
    regex = None
    if matcher not in ("", "*"):
        try:
            regex = re.compile(matcher)
        except re.error as e:
            return broken(f"'matcher' is not a valid regular expression ({e})")

    timeout = entry.get("timeout", DEFAULT_TIMEOUT)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return broken("'timeout' must be a number of seconds")
    if not 0 < timeout <= MAX_TIMEOUT:
        return broken(f"'timeout' must be above 0 and at most {MAX_TIMEOUT:g}")

    return HookSpec(event=event, index=index, matcher=matcher, command=cmd,
                    timeout=float(timeout), regex=regex)


def parse_hooks(table: Any) -> tuple[list[HookSpec], list[HookSpec], list[str]]:
    """Parse a ``[hooks]`` table into (pre hooks, post hooks, warnings).

    An invalid ``pre_tool_use`` entry is kept, with its error set, so it blocks
    every call; an invalid ``post_tool_use`` entry is dropped. Each invalid
    entry produces one warning. A ``[hooks]`` value that is not a table, and
    each unknown event name in it, becomes one invalid ``pre_tool_use`` entry."""
    pre: list[HookSpec] = []
    post: list[HookSpec] = []
    warnings: list[str] = []
    if not isinstance(table, dict):
        spec = HookSpec(event=PRE, index=0,
                        error="'hooks' must be a table of pre_tool_use / post_tool_use lists")
        warnings.append(f"Tool hooks: {spec.error}; every tool call is blocked until it is fixed.")
        return [spec], post, warnings

    unknown = [HookSpec(event=PRE, index=0,
                        error=f"unknown event '{key}' (known: {', '.join(EVENTS)})")
               for key in sorted(set(table) - set(EVENTS), key=str)]
    for spec in unknown:
        warnings.append(f"Tool hooks: {spec.error}; every tool call is blocked "
                        "until it is fixed.")
    pre.extend(unknown)

    for event, out in ((PRE, pre), (POST, post)):
        raw = table.get(event)
        if raw is None:
            continue
        entries = [raw] if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            entries = [raw]
        for i, entry in enumerate(entries, start=1):
            spec = _parse_entry(event, i, entry)
            if spec.error is None:
                out.append(spec)
            elif event == PRE:
                out.append(spec)
                warnings.append(f"Tool hooks: {spec.label} is invalid ({spec.error}); "
                                "every tool call is blocked until it is fixed.")
            else:
                warnings.append(f"Tool hooks: {spec.label} is invalid ({spec.error}) "
                                "and will not run.")
    return pre, post, warnings


def _json_payload(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=True, default=str)


def _drain(stream, sink: list, cap: int) -> None:
    """Read *stream* to EOF into *sink*, keeping at most *cap* bytes."""
    kept = 0
    try:
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                break
            if kept < cap:
                sink.append(chunk[:cap - kept])
                kept += len(sink[-1])
    except (OSError, ValueError):
        pass


def _shell_argv(command: str) -> Union[list, str]:
    """*command* run through the platform shell, in the form
    ``subprocess.Popen`` receives it unchanged (see ``platform_shell``)."""
    from .tools.base import platform_shell
    return platform_shell(command)


def _feed(stream, data: bytes) -> None:
    """Write *data* to *stream* and close it; a hook that exits or closes its
    stdin early ends the write."""
    try:
        stream.write(data)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def run_hook(spec: HookSpec, payload: dict, project_dir: Path,
             cancel: Optional[Callable[[], bool]] = None) -> HookOutcome:
    """Run *spec*'s command with *payload* as JSON on stdin, in *project_dir*.

    Stdin is written and stdout/stderr are read on their own threads, so the
    spec's timeout and *cancel* are checked every _POLL_SECONDS whatever the
    hook does with its pipes. At the timeout or on cancel the process and
    everything it started are killed. After the hook process ends, output is
    collected for at most _DRAIN_SECONDS more, so a process that escaped the
    kill and still holds a pipe cannot hold the call. Each stream keeps at most
    _OUTPUT_CAP bytes. Never raises for a failure of the command."""
    from .leftovers import Command
    from .tools.base import _kill_tree
    from localm.config import user_command_env

    argv = (_shell_argv(spec.command) if isinstance(spec.command, str)
            else list(spec.command))
    env = user_command_env()
    env["LOCALM_CODER_HOOK_EVENT"] = spec.event
    env["LOCALM_CODER_TOOL"] = str(payload.get("tool", ""))
    env["LOCALM_CODER_PROJECT_DIR"] = str(project_dir)
    command = Command(env, argv, project_dir)
    try:
        proc = subprocess.Popen(
            argv, cwd=str(project_dir), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    except Exception as e:
        from localm import sysprog
        hint = (sysprog.folder_hint(argv[:1], project_dir)
                if isinstance(e, FileNotFoundError) and isinstance(argv, list) else "")
        return HookOutcome(start_error=f"{str(e) or type(e).__name__}{'; ' + hint if hint else ''}")

    command.started(proc.pid)
    out: list = []
    err: list = []
    threads = [
        threading.Thread(target=_feed, args=(proc.stdin, _json_payload(payload).encode("utf-8")),
                         daemon=True),
        threading.Thread(target=_drain, args=(proc.stdout, out, _OUTPUT_CAP), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, err, _OUTPUT_CAP), daemon=True),
    ]
    for t in threads:
        t.start()

    def _collect(**flags) -> HookOutcome:
        drain_deadline = time.monotonic() + _DRAIN_SECONDS
        for t, stream in zip(threads[1:], (proc.stdout, proc.stderr), strict=True):
            t.join(max(0.0, drain_deadline - time.monotonic()))
            if stream is not None and not t.is_alive():
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if flags.get("timed_out") or flags.get("cancelled"):
            try:
                proc.wait(timeout=_DRAIN_SECONDS)
            except subprocess.TimeoutExpired:
                pass

        def _text(chunks: list) -> str:
            return b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
        stderr = _text(err)
        if proc.returncode not in (None, 0):
            from localm import sysprog
            hint = sysprog.folder_hint(sysprog.quoted_names(stderr), project_dir)
            if hint:
                stderr += f"\n{hint}"
        return HookOutcome(stdout=_text(out), stderr=stderr, **flags)

    deadline = time.monotonic() + spec.timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_tree(proc)
                return _collect(timed_out=True)
            if cancel is not None and cancel():
                _kill_tree(proc)
                return _collect(cancelled=True)
            try:
                proc.wait(timeout=min(remaining, _POLL_SECONDS))
            except subprocess.TimeoutExpired:
                continue
            break
        command.code = proc.returncode
    except BaseException:
        _kill_tree(proc)
        raise
    finally:
        command.ended()
    return _collect(returncode=proc.returncode)


@dataclass
class PostHookReport:
    """Text a post hook gave the model (*feedback*) and the problems to show the
    user (*warnings*)."""
    feedback: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verdicts: dict[str, tuple[str, str]] = field(default_factory=dict)  # by label: command, objection or ""


class Objections:
    """What the post_tool_use hooks of the project *cwd* object to, by hook and file."""

    def __init__(self, cwd: Path) -> None:
        self.cwd, self._open = near_path(cwd), {}

    def take(self, report: PostHookReport, tool: str, files: list, wrote: bool) -> list[str]:
        """The sentences of the objections to a call of *tool* on *files*. When it *wrote* them they
        stay open, and each verdict ends what the same hook said about the same file."""
        said = []
        for label, (command, objection) in report.verdicts.items():
            for file in [os.path.normpath(f).replace("\\", "/") for f in files] or [""]:
                key = label, file and os.path.normcase(os.path.abspath(self.cwd / file))
                if wrote:
                    self._open.pop(key, None)
                if objection.strip():
                    where, line = f"in {file}" if file else f"after {tool}", objection.strip().splitlines()[0][:200]
                    said.append(neutralise(" ".join(f"your check {command} reports a problem {where}: {line}".split())))
                    if wrote:
                        self._open[key] = said[-1]
        return said

    def still_open(self) -> list[str]:
        """The objections nothing has settled, without those about a file that is gone."""
        return [said for (_label, path), said in self._open.items() if not path or os.path.exists(path)]


class ToolHooks:
    """The hooks one project config declares, and whether they may run."""

    def __init__(self, config_path: Path, table: Any, *, trusted: bool = False,
                 mcp_servers: Optional[dict] = None, digest: Optional[str] = None,
                 trust_path: Optional[Path] = None,
                 project_items: Optional[list[str]] = None,
                 guard: Optional[str] = None, own: Optional[dict] = None):
        """*table* is the ``[hooks]`` table and *mcp_servers* the MCP servers
        (mcp.mcp_servers_from) of the config at *config_path*. *digest* is what
        trust is recorded against, under *trust_path* (default *config_path*);
        it defaults to ``hooks_digest(table)``. *project_items* lists the other
        settings and files the trust covers (hook_trust.gated_items), *guard* is its
        hook_trust.guard_digest and *own* what is asked about by itself
        (hook_trust.own_items)."""
        from .hook_trust import hooks_digest
        self.config_path = Path(config_path)
        self.trust_path = Path(trust_path) if trust_path is not None else self.config_path
        self.project_dir = self.config_path.parent.parent
        self.digest = digest if digest is not None else hooks_digest(table)
        self.pre, self.post, self.warnings = parse_hooks(table)
        self.mcp_servers: dict = dict(mcp_servers or {})
        self.project_items: list[str] = list(project_items or [])
        self.guard = guard
        self.own: dict = dict(own or {})
        self.trusted = trusted
        self.trust_source: Optional[str] = "store" if trusted else None
        self.revoked = False
        self.loaded_cwd: Optional[Path] = None
        self._lock = threading.Lock()
        self._untrusted_reported = False

    @classmethod
    def load(cls, cwd: Path) -> Optional[ToolHooks]:
        """The hooks and MCP servers in the project config nearest *cwd* and
        the other settings and files the project trust covers (hook_trust.py),
        with ``trusted`` read from this process's decisions and then the trust
        store against project_digest of that same read. None when nothing
        needs trust. Raises ProjectConfigUnreadable when the config exists but
        cannot be read."""
        from .hook_trust import (add_guard, gated_items, guard_digest, has_gated, is_trusted,
                                 own_items, project_digest, session_decision, trust_subject)
        from .mcp import mcp_servers_from
        path, raw, anchor, content = trust_subject(near_path(cwd))
        servers = mcp_servers_from(raw)
        gated = has_gated(raw, content)
        own = own_items(near_path(cwd), path, raw)
        if "hooks" not in raw and not servers and not gated and not own:
            return None
        hooks = cls(path if path is not None else anchor, raw.get("hooks", {}),
                    mcp_servers=servers, digest=project_digest(raw, content),
                    trust_path=anchor,
                    project_items=gated_items(raw, content) if gated else [],
                    guard=guard_digest(raw), own=own)
        hooks.loaded_cwd = near_path(cwd).resolve()
        if hooks.needs_trust():
            decided = session_decision(anchor, hooks.digest, hooks.guard)
            if decided is not None:
                hooks.trusted = decided
                hooks.revoked = not decided
                hooks.trust_source = "session" if decided else None
            else:
                hooks.trusted = is_trusted(anchor, hooks.digest, hooks.guard)
                hooks.trust_source = "store" if hooks.trusted else None
                if hooks.trusted and hooks.guard is not None:
                    add_guard(anchor, hooks.digest, hooks.guard)
        return hooks

    @classmethod
    def unreadable(cls, config_path: Path, error: str) -> ToolHooks:
        """Hooks for a project config that exists but cannot be parsed and
        mentions hooks: one invalid ``pre_tool_use`` entry, so every tool call
        is refused until the file is fixed."""
        hooks = cls(config_path, {})
        hooks.pre = [HookSpec(event=PRE, index=0,
                              error=f"the project config could not be read ({error})")]
        hooks.warnings = [f"Tool hooks: {config_path} could not be read and mentions "
                          "hooks, so every tool call is blocked until it is fixed."]
        hooks.trusted = True
        hooks.trust_source = "fixed"
        return hooks

    def has_hooks(self) -> bool:
        return bool(self.pre or self.post)

    def has_mcp(self) -> bool:
        return bool(self.mcp_servers)

    def has_commands(self) -> bool:
        """Whether the config declares a hook or an MCP server."""
        return self.has_hooks() or self.has_mcp()

    def has_project_items(self) -> bool:
        """Whether the trust covers settings or files besides hooks and MCP
        servers (``project_items``)."""
        return bool(self.project_items)

    def needs_trust(self) -> bool:
        """Whether anything the trust digest covers takes effect only once trusted. What
        is asked about by itself is not part of that: describe_own."""
        return self.has_commands() or self.has_project_items()

    def allowed(self, name: str) -> bool:
        """Whether the item *name* of ``own`` may be used: the user said yes to it and, unless
        it has a record path of its own, the rest of the project needs no trust or has it, and
        nothing was revoked."""
        from .hook_trust import own_decision
        item = self.own.get(name)
        if item is None or item.record is None and (self.revoked or self.needs_trust() and not self.trusted):
            return False
        return own_decision(item.record or self.trust_path, name, item) is True

    def links_unanswered(self) -> bool:
        """Whether the project's links to another computer have no answer yet."""
        from .hook_trust import own_decision
        return any(item.record is not None and own_decision(item.record, name, item) is None
                   for name, item in self.own.items())

    def _own(self, links: bool) -> dict:
        """``own``, without *links* leaving out the project's links to another computer, which
        have a question of their own."""
        return {name: item for name, item in self.own.items() if links or item.record is None}

    def describe_own(self, waiting: bool, links: bool = True) -> list[str]:
        """One line per own item (_own) that is held back (*waiting*) or in use, by display_safe."""
        return [display_safe(line) for name, item in self._own(links).items()
                if self.allowed(name) is not waiting for line in item.lines]

    def untrusted(self) -> bool:
        """Whether nothing of the project is trusted, own items only without the rest."""
        return not (self.trusted if self.needs_trust() else self.describe_own(False))

    def unanswered(self, links: bool = True) -> bool:
        """Whether the project is not trusted or an own item (_own) has no answer yet."""
        from .hook_trust import own_decision
        return self.needs_trust() and not self.trusted or any(
            own_decision(item.record or self.trust_path, name, item) is None
            for name, item in self._own(links).items())

    def shown_digest(self) -> str:
        """The digest of everything a yes covers, own items included."""
        from .hook_trust import hooks_digest
        return hooks_digest([self.digest, self.guard, {n: i.digest for n, i in self.own.items()}])

    def refuse(self) -> None:
        """Record a no, for this process, to everything that is not trusted yet."""
        from .hook_trust import own_decision, set_session_decision
        for name, item in self.own.items():
            if own_decision(item.record or self.trust_path, name, item) is None:
                set_session_decision(item.record or self.trust_path, item.digest, False, name=name)
        if self.needs_trust() and not self.trusted:
            self.revoke()
            set_session_decision(self.trust_path, self.digest, False, self.guard)

    def applies(self, event: str, tool: str) -> bool:
        specs = self.pre if event == PRE else self.post
        return any(s.matches(tool) for s in specs)

    def trust_for_session(self, links: bool = True) -> None:
        """Trust these hooks and the rest of the project (_own) for this process."""
        from .hook_trust import set_session_decision
        for name, item in self._own(links).items():
            set_session_decision(item.record or self.trust_path, item.digest, True, name=name)
        if self.trust_source == "store":
            return
        self.trusted = True
        self.trust_source = "session"
        self.revoked = False
        set_session_decision(self.trust_path, self.digest, True, self.guard)

    def revoke(self) -> None:
        """Stop these hooks for the rest of the session, whatever the trust
        store says."""
        self.trusted = False
        self.trust_source = None
        self.revoked = True

    def refresh_trust(self) -> bool:
        """Re-read the trust store, so trust granted or withdrawn elsewhere
        (another session, the GUI) applies. Hooks trusted for this session only
        stay trusted; revoked hooks stay off. Returns ``trusted``."""
        if self.revoked or not self.needs_trust() or self.trust_source in ("session", "fixed"):
            return self.trusted
        from .hook_trust import is_trusted, renewed_digest, session_decision
        self.digest = renewed_digest(self.trust_path, self.digest)
        if session_decision(self.trust_path, self.digest, self.guard):
            self.trusted = True
            self.trust_source = "session"
            return True
        stored = is_trusted(self.trust_path, self.digest, self.guard)
        self.trusted = stored
        self.trust_source = "store" if stored else None
        return self.trusted

    def remember_trust(self, links: bool = True) -> None:
        """Trust these hooks and the rest of the project (_own) now and record it for later
        sessions. Raises OSError or TrustStoreUnreadable when the record cannot be written; the
        hooks are trusted for this session either way."""
        from .hook_trust import clear_session_decision, remember_trust
        self.trusted = True
        self.trust_source = "session"
        self.revoked = False
        clear_session_decision(self.trust_path, links)
        for item in self._own(links).values():
            if item.record is not None:
                clear_session_decision(item.record)
        remember_trust(self.trust_path, self.digest, self.guard, self._own(links))
        self.trust_source = "store"

    def claim_untrusted_report(self) -> bool:
        """True exactly once per session: the caller reports that these hooks
        are not trusted and were not run."""
        with self._lock:
            if self._untrusted_reported:
                return False
            self._untrusted_reported = True
            return True

    def untrusted_message(self) -> str:
        if not self.has_commands():
            return (f"The project settings and files in {self.trust_path.parent} are "
                    "not trusted, so they are not used: "
                    + "; ".join(self.project_items)
                    + ". Review them and trust them with /hooks trust or "
                    "--trust-hooks.")
        msg = self._untrusted_commands_message()
        if self.project_items:
            msg += (" Also not used until trusted: " + "; ".join(self.project_items)
                    + ".")
        return msg

    def describe_project(self) -> list[str]:
        """One line per setting or file besides hooks and MCP servers the
        trust covers, for display to the user."""
        return list(self.project_items)

    def _untrusted_commands_message(self) -> str:
        if not self.has_hooks():
            from .mcp import untrusted_servers_message
            return untrusted_servers_message(self.config_path, self.mcp_servers)
        if not self.has_mcp():
            return (f"Tool hooks in {self.config_path} are not trusted, so none of them "
                    "run: a tool call a pre_tool_use hook would check is refused, and "
                    "post_tool_use hooks are skipped. Review them and trust them with "
                    "/hooks trust or --trust-hooks, or remove them from the file.")
        return (f"Tool hooks and MCP servers in {self.config_path} are not trusted: "
                "no MCP server was started, none of the hooks run, a tool call a "
                "pre_tool_use hook would check is refused, and post_tool_use hooks "
                "are skipped. Review them and trust them with /hooks trust or "
                "--trust-hooks, or remove them from the file.")

    def untrusted_block_reason(self, tool: str) -> str:
        return (f"{tool} was not run: the project's pre_tool_use hooks in "
                f"{self.config_path} would check it, and they are not trusted, so "
                "the check cannot run. The user can trust them (/hooks trust or "
                "--trust-hooks) or remove them.")

    def describe_mcp(self, trust_note: bool = True) -> list[str]:
        """One line per MCP server, for display to the user: its name, the
        command line it starts as a JSON list, its env, and whether its tool
        calls skip confirmation. Control and non-ASCII characters are shown as
        ``\\uXXXX`` escapes. *trust_note* False leaves the trailing "trusted"
        note off, for a caller that shows it in its own words."""
        from .mcp import mcp_argv
        lines = []
        for name, spec in self.mcp_servers.items():
            argv = mcp_argv(spec)
            line = (f"MCP server {json.dumps(str(name), ensure_ascii=True)}: "
                    f"{json.dumps(argv, ensure_ascii=True)}")
            env = spec.get("env")
            if env:
                line += f" env {json.dumps(env, ensure_ascii=True, sort_keys=True, default=str)}"
            if trust_note and spec.get("trusted"):
                line += " (trusted = true: its tool calls are not confirmed)"
            lines.append(line)
        return lines

    def describe(self) -> list[str]:
        """One line per hook, for display to the user, through
        :func:`display_safe`."""
        lines = []
        for spec in (*self.pre, *self.post):
            if spec.error is not None:
                lines.append(f"{spec.label}: INVALID ({display_safe(spec.error)})")
            else:
                lines.append(f"{spec.label}: [{display_safe(spec.matcher)}] "
                             f"{display_safe(spec.command_text(None))} "
                             f"(timeout {spec.timeout:g}s)")
        return lines

    def _payload(self, event: str, tool: str, args: dict, cwd: Path,
                 project_dir: Path, plan_mode: bool) -> dict:
        return {"event": event, "tool": tool, "args": args, "cwd": str(cwd),
                "project_dir": str(project_dir), "plan_mode": plan_mode}

    def run_pre(self, tool: str, args: dict, cwd: Path,
                cancel: Optional[Callable[[], bool]] = None,
                on_start: Optional[Callable[[HookSpec], None]] = None,
                permit: Optional[Callable[[HookSpec], Optional[str]]] = None,
                project_dir: Optional[Path] = None, plan_mode: bool = False,
                ) -> Optional[str]:
        """Run the matching pre hooks. Returns None when the call may proceed,
        else the reason it is blocked. Only for trusted hooks: the caller checks
        ``trusted`` first.

        *permit*, when given, is asked before each hook runs and returns None
        to run it or the reason it may not; a hook that may not run blocks the
        call. *project_dir* overrides the folder the hooks run in. Each hook
        reads in its payload whether *plan_mode* is on."""
        run_dir = near_path(project_dir) if project_dir is not None else self.project_dir
        payload = self._payload(PRE, tool, args, cwd, run_dir, plan_mode)
        for spec in self.pre:
            if not spec.matches(tool):
                continue
            if spec.error is not None:
                return (f"{tool} was not run: the project's {spec.label} in "
                        f"{self.config_path} is invalid ({spec.error}), and every "
                        "tool call is blocked until it is fixed.")
            if permit is not None:
                refusal = permit(spec)
                if refusal is not None:
                    return (f"{tool} was not run: the project's {spec.label} "
                            f"({spec.command_text()}) did not run because {refusal}.")
            if on_start is not None:
                on_start(spec)
            outcome = run_hook(spec, payload, run_dir, cancel)
            if outcome.returncode == 0:
                continue
            if outcome.returncode == BLOCK_EXIT:
                reason = _tail(outcome.stderr) or "(the hook gave no reason on stderr)"
                return (f"{tool} was blocked by the project's {spec.label} "
                        f"({spec.command_text()}): {reason}")
            return (f"{tool} was not run: the project's {spec.label} "
                    f"({spec.command_text()}) {outcome.describe_failure(spec.timeout)}, "
                    "and a pre_tool_use hook that does not exit 0 blocks the call.")
        return None

    def run_post(self, tool: str, args: dict, cwd: Path, ok: bool, output: str,
                 cancel: Optional[Callable[[], bool]] = None,
                 on_start: Optional[Callable[[HookSpec], None]] = None,
                 permit: Optional[Callable[[HookSpec], Optional[str]]] = None,
                 project_dir: Optional[Path] = None, plan_mode: bool = False,
                 ) -> PostHookReport:
        """Run the matching post hooks. Only for trusted hooks: the caller
        checks ``trusted`` first. The options are those of run_pre; a
        hook *permit* refuses is skipped with a warning."""
        report = PostHookReport()
        text = str(output or "")
        run_dir = near_path(project_dir) if project_dir is not None else self.project_dir
        payload = self._payload(POST, tool, args, cwd, run_dir, plan_mode)
        payload["ok"] = bool(ok)
        payload["output"] = text[:_PAYLOAD_OUTPUT_CAP]
        payload["output_truncated"] = len(text) > _PAYLOAD_OUTPUT_CAP
        for spec in self.post:
            if not spec.matches(tool):
                continue
            if permit is not None:
                refusal = permit(spec)
                if refusal is not None:
                    report.warnings.append(
                        f"The project's {spec.label} ({spec.command_text()}) after {tool} "
                        f"did not run because {refusal}.")
                    continue
            if on_start is not None:
                on_start(spec)
            outcome = run_hook(spec, payload, run_dir, cancel)
            if outcome.returncode == 0:
                report.verdicts[spec.label] = (spec.command_text(None)[-60:], "")
                continue
            if outcome.returncode == BLOCK_EXIT:
                report.feedback.append(
                    _tail(outcome.stderr) or "(the hook exited 2 with no message on stderr)")
                report.verdicts[spec.label] = (spec.command_text(None)[-60:], report.feedback[-1])
                continue
            report.warnings.append(
                f"The project's {spec.label} ({spec.command_text()}) after {tool} "
                f"{outcome.describe_failure(spec.timeout)}.")
        return report
