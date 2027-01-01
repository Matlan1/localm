# SPDX-License-Identifier: AGPL-3.0-or-later
"""Environment checks for ``localm coder doctor`` and the REPL ``/doctor``.

Each check answers one question about the session the coder is about to run and
returns a :class:`Check`. A check that raises is reported as a ``fail`` carrying
the exception, never skipped, so one broken probe cannot hide the others.

Statuses: ``ok`` (healthy), ``info`` (nothing wrong, worth knowing), ``warn``
(works, but degraded), ``fail`` (the session will not work as configured),
``skip`` (nothing to check). Only ``fail`` makes :func:`report_ok` false.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, cast

OK, INFO, WARN, FAIL, SKIP = "ok", "info", "warn", "fail", "skip"

# Repo-map share of the context window above which the map is reported.
MAP_WARN_FRACTION = 0.25
MAP_FAIL_FRACTION = 0.50

_GIT_TIMEOUT_S = 15

# Longest transport error quoted in a report line.
_ERROR_CHARS = 120


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str

    def as_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def _guard(name: str, fn: Callable[[], Check | list[Check]]) -> list[Check]:
    """Run one check; an exception becomes a ``fail`` that names it."""
    try:
        out = fn()
    except Exception as exc:                                   # noqa: BLE001
        return [Check(name, FAIL, f"check raised {type(exc).__name__}: {exc}")]
    return out if isinstance(out, list) else [out]


# ------------------------------------------------------------------ #
#  Individual checks                                                   #
# ------------------------------------------------------------------ #

def check_model(backend) -> Check:
    """Does the model server answer, accept the key, and list the model?"""
    probe = getattr(backend, "probe", None)
    model = getattr(backend, "model_id", "(unknown)")
    if not callable(probe):
        return Check("model", SKIP,
                     f"{model}: backend has no HTTP endpoint to probe")
    res = cast(dict, probe())
    status = res.get("status")
    if status is None:
        return Check("model", FAIL,
                     f"{model}: server not reachable at {res.get('url')} "
                     f"({str(res.get('error'))[:_ERROR_CHARS]})")
    if status == 401:
        return Check("model", FAIL,
                     f"{model}: server rejected the API key (HTTP {status})")
    if status == 403:
        return Check("model", WARN,
                     f"{model}: the server refused to list its models for this "
                     "key (HTTP 403), which does not mean chat requests are "
                     "refused; only the model list was tested")
    if status >= 500:
        return Check("model", FAIL, f"{model}: server error (HTTP {status})")
    if not 200 <= status < 300:
        return Check("model", WARN,
                     f"{model}: server answered HTTP {status} for /models, so "
                     "its model list could not be read")
    models = res.get("models")
    if models is None:
        return Check("model", OK, f"{model}: server reachable")
    if model not in models and model not in ("", "localm"):
        source_of = getattr(backend, "provider_key_source", None)
        if callable(source_of) and source_of() is not None:
            return _provider_model_line(backend, model)
        return Check("model", WARN,
                     f"{model}: server reachable but does not list this model "
                     f"({len(models)} listed)")
    return Check("model", OK, f"{model}: server reachable")


def _provider_model_line(backend, model: str) -> Check:
    """The model line for a provider whose first list page lacks *model*: the
    provider is asked about that one name."""
    result = backend.provider_model_check(model)
    if result.found:
        return Check("model", OK, f"{model}: server reachable")
    if result.found is False:
        return Check("model", WARN,
                     f"{model}: the provider does not list this model for your key")
    return Check("model", WARN, f"{model}: not checked. {result.problem}")


def check_key(backend) -> Optional[Check]:
    """Where an online provider's API key comes from; None for any other
    server."""
    source_of = getattr(backend, "provider_key_source", None)
    found = cast("Optional[tuple]", source_of() if callable(source_of) else None)
    if found is None:
        return None
    from localm.model_source_credentials import env_name
    provider, source = found
    setting = provider.credential_key
    variable = env_name(setting)
    if source == "saved":
        return Check("key", OK, f"{provider.label} API key: the saved key")
    if source == "env":
        return Check("key", OK, f"{provider.label} API key: the {variable} "
                                "environment variable")
    if source == "session":
        return Check("key", OK, f"{provider.label} API key: given for this session")
    if source == "unreadable":
        used = (f"using {variable}" if os.environ.get(variable, "").strip()
                else f"and {variable} is not set")
        return Check("key", WARN, f"{provider.label} API key: the saved keys cannot "
                                  f"be read; {used}")
    return Check("key", FAIL, f"no {provider.label} API key: save one with "
                              f"`localm config {setting}` or set {variable}")


def check_tools(backend) -> Check:
    """Which tool-call protocol will this session speak?"""
    native = (bool(getattr(backend, "native_tools", False))
              and bool(getattr(backend, "supports_native_tools", True)))
    grammar = bool(getattr(backend, "supports_grammar", False))
    if native:
        return Check("tool-calls", OK, "native tool calls (OpenAI tools API)")
    if grammar:
        return Check("tool-calls", OK,
                     "XML tool calls; the localm server is asked to hold a call "
                     "to the tool-call grammar once its opening tag appears (text "
                     "before it is unconstrained, and a backend that cannot "
                     "honour a grammar runs without it)")
    return Check("tool-calls", WARN,
                 "XML tool calls taught in the prompt and not grammar-"
                 "constrained: a small model may emit malformed calls. "
                 "--native-tools (with --url) uses the server's tools API "
                 "where it has one")


def check_context(backend, work_dir: Path, project_map=None) -> Check:
    """Context window against the size of the repo map injected into the prompt."""
    cap = None
    get_cap = getattr(backend, "context_capacity", None)
    if callable(get_cap):
        cap = get_cap()
    if project_map is None:
        from .indexer import ProjectMap
        project_map = ProjectMap.build(work_dir)
    map_tokens = len(project_map.to_context_string()) // 4
    files = project_map.file_count()
    if not isinstance(cap, int) or cap <= 0:
        if getattr(backend, "ctx_window_pending", False) is True:
            why = (getattr(backend, "ctx_unknown_reason", None)
                   or "no reply has reported it")
            return Check("context", INFO,
                         f"window not known yet: {why}; the first reply "
                         f"reports it; repo map is ~{map_tokens} tokens "
                         f"({files} files)")
        return Check("context", INFO,
                     f"window not reported by this server; repo map is "
                     f"~{map_tokens} tokens ({files} files)")
    share = map_tokens / cap
    text = (f"window {cap} tokens; repo map ~{map_tokens} tokens "
            f"({files} files, {share:.0%} of the window)")
    if share >= MAP_FAIL_FRACTION:
        return Check("context", FAIL, text + ": too little room left for the "
                     "conversation; load the model with a larger context")
    if share >= MAP_WARN_FRACTION:
        return Check("context", WARN, text + ": leaves less room for the "
                     "conversation")
    return Check("context", OK, text)


def _git(work_dir: Path, *args: str) -> subprocess.CompletedProcess:
    """Run a hardened git in *work_dir* (no fsmonitor, hooks or external
    drivers). Raises FileNotFoundError when git is missing and
    subprocess.TimeoutExpired on a timeout."""
    from .tools.git import run_git
    argv = ("--no-optional-locks", "-C", str(work_dir), *args)
    res = run_git(argv, Path(work_dir), timeout=_GIT_TIMEOUT_S)
    if res.not_found:
        raise FileNotFoundError("git")
    if res.timed_out:
        raise subprocess.TimeoutExpired(["git", *args], _GIT_TIMEOUT_S)
    if res.error is not None:
        raise OSError(res.error)
    return subprocess.CompletedProcess(
        ["git", *args], cast(int, res.returncode), res.stdout, res.stderr)


def check_git(work_dir: Path) -> Check:
    """Is the working directory a git work tree, on which branch, how dirty?"""
    try:
        return _check_git(work_dir)
    except FileNotFoundError:
        return Check("git", WARN, "git was not found on PATH")
    except subprocess.TimeoutExpired:
        return Check("git", WARN,
                     f"git did not answer within {_GIT_TIMEOUT_S} s")


def _check_git(work_dir: Path) -> Check:
    inside = _git(work_dir, "rev-parse", "--is-inside-work-tree")
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return Check("git", WARN, "not a git work tree")
    branch = _git(work_dir, "symbolic-ref", "--short", "-q", "HEAD")
    label = (branch.stdout.strip() if branch.returncode == 0
             else "detached HEAD")
    from .tools.git import repo_runs_programs
    if repo_runs_programs(work_dir):
        return Check("git", INFO, f"branch {label}; changes not counted: this "
                     "repository's configuration or hooks can run programs")
    status = _git(work_dir, "status", "--porcelain")
    if status.returncode != 0:
        return Check("git", WARN,
                     f"branch {label}; git status failed: "
                     f"{status.stderr.strip()[:200]}")
    changed = len([ln for ln in status.stdout.splitlines() if ln.strip()])
    return Check("git", OK if not changed else INFO,
                 f"branch {label}, "
                 + ("clean" if not changed else f"{changed} changed file(s)"))


def _first_word(command) -> str:
    if isinstance(command, (list, tuple)):
        return str(command[0]) if command else ""
    try:
        words = shlex.split(str(command))
    except ValueError:
        words = str(command).split()
    return words[0] if words else ""


def _config_language_context(work_dir: Path):
    """A language context from the project config's ``language`` entries only
    (no toolchain is run), or None when the config cannot be read."""
    try:
        from .project_config import load_project_config
        from .toolchains import LanguageSettings, resolve_context, settings_from_config
        languages, _ = settings_from_config(load_project_config(work_dir))
        return resolve_context(work_dir, LanguageSettings(config_languages=tuple(languages)))
    except Exception as e:                                     # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("doctor: no language settings from the project config (%s)", e)
        return None


def check_languages(work_dir: Path, ctx=None) -> list[Check]:
    """One line for each language of the project: its version, what runs its tests, its linters and compile check, and what
    is missing with where it comes from. Starts no program."""
    from . import languages
    from .languages.getting import comes_from
    from .predone_checks import _BY_NAME, _start_of, configured_linters
    from .script_tests import present
    from .testrunners import NotRunnable, starts
    from .tools.shell import runner_for
    ctx = ctx if ctx is not None else _config_language_context(work_dir)
    out, known = [], {one.name: one for one in languages.KNOWN}
    places = [("", ctx.languages()), *((part.folder, part.languages) for part in ctx.parts())] if ctx is not None else []
    for folder, lang in [(folder, lang) for folder, langs in places for lang in langs if lang.name in known]:
        root, said, lacks = work_dir / folder, [lang.label()], []
        try:
            tools, scripts = known[lang.name].test_tools, known[lang.name].test_family in ("shell", "powershell")
            if tools and starts(known[lang.name]) and (not scripts or present(tools[0], root)):
                said.append(f"tests: {runner_for(root, known[lang.name])}")
        except NotRunnable as exc:
            lacks.append(str(exc))
        for linter in [_BY_NAME[name] for name in configured_linters(root) if lang.name in _BY_NAME[name].languages]:
            try:
                if there := _start_of(root, linter):
                    said.append(f"{'compile check' if linter.compiles else 'linter'}: {linter.name}{' (if its Python has it)' if '-m' in there else ''}")
                else:
                    lacks.append(f"{linter.name} is not installed." + comes_from(linter.start))
            except NotRunnable as exc:
                lacks.append(f"{linter.name}: {exc}")
        out.append(Check(f"language:{lang.name}{folder and f' ({folder})'}", WARN if lacks else OK, "; ".join(part.rstrip(".") for part in said + lacks)))
    return out


def check_verify(work_dir: Path, verify_cmd=None, *,
                 verify_off: bool = False, language_context=None) -> Check:
    """Is there a verify command, and does its program resolve? ``verify_off``
    reports a session that has verification turned off. *language_context* is
    the session's (its language choice orders the runners); without one, the
    project config's ``language`` entries are used."""
    from .verify import command_text, detect_verify_command, no_check_reason
    if verify_off:
        return Check("verify", INFO,
                     "verification is off for this session (/verify auto "
                     "turns it back on)")
    ctx = language_context if language_context is not None else _config_language_context(work_dir)
    command = verify_cmd or detect_verify_command(work_dir, ctx)
    if not command:
        reason = no_check_reason(work_dir, ctx)
        if reason:
            return Check("verify", WARN,
                         "this project has a pytest setup but no check can "
                         "run: " + reason)
        return Check("verify", INFO,
                     "no verify command: a turn that changes files is not "
                     "gated on an exit-code check (set `verify` in "
                     ".localcoder/config.toml or pass --verify)")
    shown = command_text(command)
    word = _first_word(command)
    if word and shutil.which(word) is None:
        return Check("verify", WARN,
                     f"`{shown}`: `{word}` not found on PATH (fine only if "
                     "it is a shell builtin)")
    return Check("verify", OK, f"`{shown}` resolves")


def check_syntax() -> Check:
    """Can the tree-sitter syntax check be loaded?"""
    from . import grammars
    from .languages.queries import QUERIES
    from .syntaxcheck import tree_sitter_problem
    problem = tree_sitter_problem()
    if problem:
        return Check("syntax", WARN, problem)
    broken = [f"{tool} misses names in {key} files" for key in QUERIES for tool, used in (
        ("find_references", ("definitions", "values", "calls")), ("outline_file", ("definitions", "listed")))
              if any(grammars.query(key, which) is None for which in used)]
    if broken:
        return Check("syntax", WARN, "; ".join(broken))
    return Check("syntax", OK, "the tree-sitter syntax check loads")


def check_project_config(work_dir: Path) -> Check:
    """Does the project config parse? An unreadable one refuses the session."""
    from .project_config import (
        ProjectConfigUnreadable,
        find_project_config,
        load_project_config,
    )
    path = find_project_config(work_dir)
    if path is None:
        return Check("config", INFO, "no .localcoder/config.toml")
    try:
        load_project_config(work_dir)
    except ProjectConfigUnreadable as exc:
        return Check("config", FAIL, f"{path.name} unreadable: {exc}")
    return Check("config", OK, f"{path.name} readable")


def check_mcp(work_dir: Path, trusted_servers: Optional[dict] = None) -> list[Check]:
    """Start each trusted MCP server on its own throwaway process, count its
    tools, and stop it. Never touches the session's pooled servers.

    *trusted_servers* are servers the caller knows the user trusts (a session's
    own); without them only a config the trust store trusts as it is now is
    started. Untrusted servers are not started and are reported as warnings."""
    from .mcp import MCPError, MCPServer, load_mcp_config, load_trusted_mcp_config
    from .project_config import ProjectConfigUnreadable
    try:
        configured = load_mcp_config(work_dir)
        trusted = (trusted_servers if trusted_servers is not None
                   else load_trusted_mcp_config(work_dir)[0])
    except ProjectConfigUnreadable as exc:
        return [Check("mcp", FAIL, f"project config unreadable: {exc}")]
    if not configured and not trusted:
        return [Check("mcp", SKIP, "no MCP servers configured")]
    out: list[Check] = [
        Check(f"mcp:{name}", WARN,
              "not trusted, not started (/hooks trust or --trust-hooks)")
        for name in configured if name not in trusted]
    for name, spec in trusted.items():
        label = f"mcp:{name}"
        server = MCPServer.from_spec(name, spec, work_dir)
        try:
            server.start()
            out.append(Check(label, OK, f"{len(server.tools)} tool(s)"))
        except MCPError as exc:
            out.append(Check(label, FAIL, str(exc)))
        except Exception as exc:                               # noqa: BLE001
            out.append(Check(label, FAIL,
                             f"failed to start: {type(exc).__name__}: {exc}"))
        finally:
            server.stop()
    return out


# ------------------------------------------------------------------ #
#  Runner and formatting                                               #
# ------------------------------------------------------------------ #

def run_doctor(work_dir: Path, backend, *, verify_cmd=None,
               verify_off: bool = False, project_map=None,
               check_mcp_servers: bool = True,
               trusted_mcp_servers: Optional[dict] = None,
               language_context=None) -> list[Check]:
    """Run every check and return the results in a fixed order.
    *trusted_mcp_servers* as for check_mcp; *language_context* as for
    check_verify."""
    checks: list[Check] = []
    checks += _guard("model", lambda: check_model(backend))
    checks += _guard("key", lambda: check_key(backend) or [])
    checks += _guard("tool-calls", lambda: check_tools(backend))
    checks += _guard("context",
                     lambda: check_context(backend, work_dir, project_map))
    checks += _guard("git", lambda: check_git(work_dir))
    checks += _guard("verify", lambda: check_verify(work_dir, verify_cmd,
                                                 verify_off=verify_off,
                                                 language_context=language_context))
    checks += _guard("languages", lambda: check_languages(work_dir, language_context))
    checks += _guard("syntax", check_syntax)
    checks += _guard("config", lambda: check_project_config(work_dir))
    if check_mcp_servers:
        checks += _guard("mcp", lambda: check_mcp(work_dir, trusted_mcp_servers))
    return checks


def report_ok(checks: list[Check]) -> bool:
    """True when no check failed."""
    return not any(c.status == FAIL for c in checks)


_MARK = {OK: "ok  ", INFO: "info", WARN: "warn", FAIL: "FAIL", SKIP: "skip"}


def format_text(checks: list[Check]) -> str:
    """Plain-text report: one ``[mark] name  detail`` line per check."""
    from localm.console import strip_controls
    width = max((len(c.name) for c in checks), default=0)
    lines = [f"[{_MARK[c.status]}] {c.name.ljust(width)}  "
             f"{strip_controls(c.detail)}" for c in checks]
    failed = sum(c.status == FAIL for c in checks)
    warned = sum(c.status == WARN for c in checks)
    lines.append(f"{len(checks)} checks: {failed} failed, {warned} warning(s)")
    return "\n".join(lines)


def format_json(checks: list[Check]) -> str:
    """One JSON object: ``{"ok": bool, "checks": [...]}``."""
    return json.dumps({"ok": report_ok(checks),
                       "checks": [c.as_dict() for c in checks]}, indent=2)


def format_jsonl(checks: list[Check]) -> str:
    """One ``check`` record per line, then a closing ``summary`` record."""
    rows = [{"type": "check", **c.as_dict()} for c in checks]
    rows.append({"type": "summary", "ok": report_ok(checks),
                 "failed": sum(c.status == FAIL for c in checks),
                 "warnings": sum(c.status == WARN for c in checks)})
    return "\n".join(json.dumps(r) for r in rows)


def render(checks: list[Check], output_format: str = "text") -> str:
    fmt = (output_format or "text").lower()
    if fmt == "json":
        return format_json(checks)
    if fmt == "jsonl":
        return format_jsonl(checks)
    return format_text(checks)


__all__ = [
    "Check", "run_doctor", "report_ok", "render",
    "format_text", "format_json", "format_jsonl",
    "OK", "INFO", "WARN", "FAIL", "SKIP",
]
