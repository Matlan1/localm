# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coder plugin: the offline AI coding agent on the GUI surface.

Routes (mounted by the engine, auto-scoped to the ``coder`` capability):
  GET    /api/coder/sessions                    - list live sessions + active model
  POST   /api/coder/sessions                    - start a session (optional model switch)
  GET    /api/coder/sessions/{id}/events        - SSE event stream (?replay=true, ?after=N)
  POST   /api/coder/sessions/{id}/message       - send a task / steering message
  POST   /api/coder/sessions/{id}/keep-fixing   - go on until the tests pass
  POST   /api/coder/sessions/{id}/estimate      - plan a task without running it
  POST   /api/coder/sessions/{id}/confirm       - answer a pending confirmation
  POST   /api/coder/sessions/{id}/undo          - revert the last file write
  POST   /api/coder/sessions/{id}/compact       - summarise old history
  POST   /api/coder/sessions/{id}/model         - repoint this session's model
  POST   /api/coder/sessions/{id}/settings      - approve / scope / verify, live
  POST   /api/coder/sessions/{id}/cwd           - move the session to another dir
  GET    /api/coder/sessions/{id}/memory        - the project-memory file
  POST   /api/coder/sessions/{id}/memory        - append a memory bullet
  POST   /api/coder/sessions/{id}/memory/forget - drop matching bullets
  GET    /api/coder/sessions/{id}/background    - this session's background jobs
  GET    /api/coder/sessions/{id}/schedules/{job} - a scheduled job this session set up
  POST   /api/coder/sessions/{id}/schedules/{job} - turn it on or off
  POST   /api/coder/sessions/{id}/schedules/{job}/programs - let it run programs
  DELETE /api/coder/sessions/{id}/schedules/{job} - remove it
  GET    /api/coder/sessions/{id}/log           - parsed JSONL audit log (log/full)
  GET    /api/coder/sessions/{id}/result        - last finished task, as JSON
  GET    /api/coder/sessions/{id}/files         - files changed this session
  GET    /api/coder/sessions/{id}/files/diff    - cumulative session diff
  GET    /api/coder/sessions/{id}/patch         - patch-mode diff (non-consuming)
  GET    /api/coder/sessions/{id}/patch/download- the same diff as a .patch file
  POST   /api/coder/sessions/{id}/stop          - interrupt the current task
  DELETE /api/coder/sessions/{id}               - terminate the session
  GET    /api/coder/history                     - browse past session audit logs
  GET    /api/coder/history/{name}              - read one past audit log
  DELETE /api/coder/checkpoints                 - delete one past session
  DELETE /api/coder/projects                    - forget a project, delete its past sessions
  GET    /api/coder/episodes                    - stored lessons for a project
  GET    /api/coder/hooks                       - a project's tool hooks and MCP servers, and their trust
  POST   /api/coder/hooks/trust                 - trust and remember them
  POST   /api/coder/hooks/forget                - withdraw that trust
  POST   /api/coder/jobs                        - start a background shell job of a run
  GET    /api/coder/jobs                        - this server's background shell jobs
  DELETE /api/coder/jobs                        - take the jobs that have ended out of the list
  GET    /api/coder/jobs/lease                  - hold a run open (SSE); lapses after a grace
  POST   /api/coder/jobs/release                - a run ended: stop its jobs that are not kept
  GET    /api/coder/jobs/{id}                   - one job, its ports and output tail
  POST   /api/coder/jobs/{id}/disposition       - keep until the server stops, or stop with the run (scope: job, session, project)
  POST   /api/coder/jobs/{id}/stop              - stop a job and its process tree

The REPL's own session controls have a web form here for the same reason
(parity audit O6): /approve, /scope and /verify are the settings route, /cd is
the cwd route, /remember + /forget + /memory are the three memory routes, /bg is
and /bg is the background route. Until now a GUI session could not revoke its
own auto-approve, and the workaround suggested for the others (start again with
resume) does not exist in privacy mode.

Six options that were CLI-only have a web form here, per the standing
CLI/GUI parity rule: --estimate (the estimate route), --patch-mode (the
patch_mode field + the two patch routes), --native-tools (the native_tools
field, with the effective value reported back), --output-format json (the result
route), --episodes (the episodes route), and --until (unified onto the existing
verify/auto_verify oracle, whose stall limit verify_max_retries now exposes).

The agentic coder runs shell commands and writes files, so the engine gates every
route above on the ``coder`` capability scope. Live sessions need the kernel GUI's
shared services (``request.app.state.coder_sessions`` / ``.switch_model`` /
``.self_url`` / ``.active_model``), published by ``attach_gui``; the routes degrade
to 503 when those are absent (headless / no GUI). The read-only history endpoints
read ``<data dir>/sessions/*.jsonl`` directly and work without the GUI.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from localm.pathsafe import confined_file as _confined_file
from localm.pathsafe import is_unc_or_device_path as _is_unc_or_device_path
from localm.plugins.coder.backends.base import ModelSwitchUnsupported
from localm.plugins.coder.providers import (PROVIDERS, Payer, SavedKey,
                                            by_base_url, saved_key)
from localm.plugins.coder.sessions import CoderSession, SessionUnavailable
from localm.plugins.coder.turn_limit import MAX_EXTEND
from localm.executor import get_plugin_executor
from localm.jsonl import split_jsonl
from localm.streaming_response import StreamingResponse

_safe_router = APIRouter()
_session_router = APIRouter()
_owner_router = APIRouter()

# SSE keepalive interval - must beat proxy/browser idle timeouts.
_KEEPALIVE_S = 15
# How often a job lease stream checks that its client is still connected.
_LEASE_POLL_S = 1.0
# The longest GET /api/coder/jobs/{id} waits for a fresh port sample.
_PORT_SAMPLE_TIMEOUT_S = 5.0


# ------------------------------------------------------------------ #
#  Request models                                                     #
# ------------------------------------------------------------------ #

class CreateSessionRequest(BaseModel):
    cwd: str
    auto_approve: bool = False
    # 0 = no turn limit. None here, and for the sampling below, = what the project's
    # .localcoder/config.toml says, else the default.
    max_turns: int | None = Field(None, ge=0)
    mode: str | None = None           # None = config coder_mode/mode, else privacy
    model: str | None = None          # switch active engine when given
    # What *model* is to the session, as in SetModelRequest. False: a session that is
    # joined keeps its model, and a key that may not switch models gets the active one.
    pin: bool = True
    # Proceed with a model switch that answered 409 confirm_required (a busy
    # model in the way, or a load that would fall back to CPU offload).
    force: bool = False
    # Load the model beside the other models instead of unloading them (the
    # answer to a confirm_required with reason "unload_choice").
    keep_others: bool = False
    # Load although the weights the CPU reads do not fit the free RAM (the
    # answer to a confirm_required with reason "ram_short").
    ram_ok: bool = False
    scope: str | None = None          # glob restricting file-access tools
    dry_run: bool = False             # destructive tools report but don't run
    # The CLI's --interactive-confirm: auto-approve file writes but STILL prompt
    # before shell execution. Only meaningful with auto_approve, which is what it
    # carves an exception out of; on its own it changes nothing, because every
    # destructive tool already prompts.
    interactive_confirm: bool = False
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = None
    # Pins the sampler's RNG (the CLI's --seed). A plain generation kwarg
    # alongside the two above, forwarded the same way.
    seed: int | None = None
    resume: bool = False              # restore this cwd's saved conversation
    # WHICH past conversation to restore, when several are saved for this cwd.
    # None + resume -> the most recent, unchanged. An id (from
    # /api/coder/dormant) continues that particular session instead.
    resume_checkpoint_id: str | None = None
    custom_instructions: str | None = None   # extra system-prompt guidance
    # The project's language(s) and version, "python@3.13" (comma separated for
    # several); None or "" = detected. The CLI's --language.
    language: str | None = None
    # Interpreter or compiler path per language (the CLI's --toolchain). Runs
    # the named program, so a restricted session may not set it.
    toolchains: dict[str, str] | None = None
    # Exit-code oracle: a command the HARNESS runs before a turn that changed
    # files may finish. None + auto_verify -> the project's detected check.
    # Ignored for a restricted (scoped-key) session, which has no execution.
    verify: str | None = None
    auto_verify: bool = True
    # How many fix attempts that oracle gets before it reports failure - the web
    # equivalent of the CLI's --goal-max-iters, and bounded the same way (1-50)
    # so a request cannot pin the shared engine on an unbounded retry loop. None
    # keeps the Agent's own default.
    verify_max_retries: int | None = Field(
        None, ge=1, le=50,
        description=("How many times in a row the project check may fail with the same "
                     "failing tests before the agent stops asking for fixes and the task "
                     "is reported as not verified (default 2). While the failing tests "
                     "change, the agent keeps fixing, up to 8 rounds (or this number, "
                     "when it is higher) or 20 minutes."))
    # Capture every file write as a unified diff and touch nothing on disk (the
    # CLI's --patch-mode). The accumulated patch is read back from
    # GET .../patch and saved with .../patch/download - a browser has no output
    # FILE for the CLI's argument to name.
    patch_mode: bool = False
    # Ask for the OpenAI-compatible native tools protocol (the CLI's
    # --native-tools). Wired straight to the backend; whether the connected
    # server can honour it is reported back rather than assumed - see
    # create_session.
    native_tools: bool = False
    # WHICH model server answers this session, the web form of the CLI's
    # --online / --anthropic / --url. Per session, never global config: a
    # global default is how a later project's source reaches a cloud provider
    # without anyone deciding, and that failure is silent.
    #   local (default) - this localm. Offline, grammar-constrained tool calls.
    #   url             - any OpenAI-compatible endpoint. On this machine
    #                     (Ollama, LM Studio, vLLM) or off it; _resolve_backend
    #                     classifies which, because the privacy consequence
    #                     differs even though it is one field to the user.
    #   openai / anthropic - the provider APIs. Off-machine, and it costs money.
    backend: str = "local"
    backend_url: str | None = None      # required for backend="url"
    backend_model: str | None = None    # model id at the far end; blank = provider default
    # Per-session credential for an off-machine backend, held in memory for the
    # life of the session and NEVER written to disk (that is a later stage, and
    # it needs its own review as a new secret at rest). Blank falls back to
    # OPENAI_API_KEY / ANTHROPIC_API_KEY, which is how the CLI already resolves
    # them. Never echoed back by session.info().
    backend_api_key: str | None = None


class MessageRequest(BaseModel):
    text: str
    typed: str | None = None      # what the person typed of it; all when absent or not in it


class EstimateRequest(BaseModel):
    text: str


class KeptAsksRequest(BaseModel):
    put_back: bool
    names: list[str]        # the tools the line named


class KeepFixingRequest(BaseModel):
    id: str      # the id of the newest keep_fixing event


class EpisodeTargetRequest(BaseModel):
    """Which project's lessons an episode WRITE operation applies to.

    A body rather than a query parameter, unlike the two read routes: these are
    state-changing, so they must be unsafe methods, and an unsafe method is what
    the CSRF check applies to. A destructive operation reachable by a URL alone
    is one someone can be walked into.
    """
    cwd: str


class ConsolidateRequest(EpisodeTargetRequest):
    """*model* merges the lessons; None or "" for the active one."""
    model: str | None = None


class CheckpointTargetRequest(BaseModel):
    """Which saved session to delete: its project and its checkpoint id, the
    ``path`` and ``id`` of a /api/coder/dormant row."""
    cwd: str
    checkpoint_id: str


class ProjectTargetRequest(BaseModel):
    """Which remembered project to remove: the ``path`` of a
    /api/coder/dormant project row."""
    path: str


class ScheduleChoiceRequest(BaseModel):
    """The answer for the coder's jobs in *folder*: ``ask``, ``risky`` or ``start``, or
    None to use the general one."""
    folder: str
    choice: Optional[str] = None


class SetModelRequest(BaseModel):
    model: str
    # Proceed with a model switch that answered 409 confirm_required.
    force: bool = False
    # Load the model beside the other models instead of unloading them.
    keep_others: bool = False
    # Load although the weights the CPU reads do not fit the free RAM.
    ram_ok: bool = False
    # True: the session is always answered by this model. False: it is the
    # preferred model (the GUI's follow-the-loaded-model repoint), and a
    # request it cannot serve is answered by an installed model that can.
    pin: bool = True


class SessionSettingsRequest(BaseModel):
    """Live changes to a running session (the REPL's /approve, /scope, /verify).

    Every field is optional, and ABSENT is not the same as NULL: a field the
    caller did not send is left alone, a field sent as null is CLEARED. That
    distinction is read off ``model_fields_set``, so one PATCH-shaped call can
    say "turn scope off" without also having to restate the verify command, and
    "leave scope as it is" without a magic sentinel string.
    """
    auto_approve: bool | None = None
    scope: str | None = None
    # A command to run, or null for no exit-code check at all. Mutually
    # exclusive with auto_verify below: sending both asks for a specific command
    # AND for re-detection, which cannot both be honoured, so it is refused
    # rather than resolved by an ordering nobody can see.
    verify: str | None = None
    # True re-detects the project's own check (the REPL's `/verify auto`).
    auto_verify: bool | None = None
    # False leaves plan mode (the REPL's `/plan off`); True enters it.
    plan_mode: bool | None = None
    # The switch "run nothing" (the REPL's `/run-nothing on|off`).
    run_nothing: bool | None = None
    # True forgets the answer about the project's own checks (`/verify ask`).
    checks_ask_again: bool | None = None
    # Which tests run for the project of the session (which_tests.CHOICES); null takes its own choice away.
    tests_working: str | None = None
    tests_end: str | None = None


class SessionCwdRequest(BaseModel):
    cwd: str


class MemoryRequest(BaseModel):
    text: str


class MemoryForgetRequest(BaseModel):
    """Which bullets to drop. A body rather than a query parameter for the same
    reason as EpisodeTargetRequest: this destroys user content, so it must be an
    unsafe method, and an unsafe method is what the CSRF check applies to."""
    pattern: str


class ConfirmRequest(BaseModel):
    confirm_id: str
    approved: bool
    always_allow: bool = False        # approve, and for this session what the question's box says
    # A plan approval only: "autorun" approves and switches on auto-run for the
    # task; "revise" (approved false) carries the note in feedback.
    verdict: Literal["approve", "autorun", "revise"] | None = None
    # The first-time web search question only: what the approval switches on.
    # Without it the approval keeps no choice.
    search_choice: Literal["all", "wikipedia"] | None = None
    # The project-checks question only, from the owner: keep the answer.
    remember: bool = False
    feedback: str = Field("", max_length=4000)
    # A turn-limit question only: the turns to give the task, 0 for no limit.
    extend_by: int | None = Field(None, ge=0, le=MAX_EXTEND)


# ------------------------------------------------------------------ #
#  Shared-service access (published by the GUI's attach_gui)          #
# ------------------------------------------------------------------ #

def _sessions(request: Request):
    """The live SessionManager, or 503 when the GUI server isn't running."""
    mgr = getattr(request.app.state, "coder_sessions", None)
    if mgr is None:
        raise HTTPException(503, "Coder sessions need the localm GUI server "
                                 "(run `localm gui`).")
    return mgr


def _browser_enabled_for(is_owner: bool, held: set) -> bool:
    """Whether a session opened by this caller may drive the browser.

    Both must hold: the caller has the browser capability (the owner has every
    capability), and browser_enabled is switched on. A config that cannot be
    read answers False.
    """
    from localm import scopes as _S
    if not (is_owner or _S.BROWSER in held or _S.ADMIN in held):
        return False
    try:
        from localm.config import load_config
        return bool(load_config().get("browser_enabled", False))
    except Exception:
        return False


def _principal_from_request(request: Request) -> tuple[bool, str | None]:
    """Identify the caller for session isolation: returns ``(is_owner, principal)``.

    The OWNER (an ADMIN/owner key, or open-mode loopback) is ``(True, None)`` and
    may touch every session. A minted, non-owner scoped key is ``(False, <hash of
    its bearer>)`` and may touch only the sessions IT created. The principal is a
    SHA-256 of the presented bearer, so it identifies the key without storing it."""
    from localm.inference.http_server import caller_is_operator, principal_id
    if caller_is_operator(request):
        return True, None
    return False, principal_id(request)


def _presents_owner_key(request: Request) -> bool:
    """Whether the request presents the owner key itself, decided without
    the keystore: a bearer equal to ``auth.get_api_key()`` (constant-time), or
    a session cookie the owner key minted (``caller_minted_by_owner_key``).
    An ADMIN keystore key is not the owner key."""
    from localm import auth
    from localm.inference.http_server import _request_token, caller_minted_by_owner_key
    token, source = _request_token(request)
    if source == "cookie":
        return caller_minted_by_owner_key(request)
    return bool(token) and auth.ct_equal(token.strip(), auth.get_api_key())


def _caller_identity(request: Request) -> tuple[bool, str | None, str | None]:
    """``(is_owner, principal, key_hash)`` of the caller, resolved once:
    *principal* as :func:`_principal_from_request` gives it, *key_hash* the
    sha256 of the keystore key the request presented (bearer or session
    cookie), None for the owner key, open mode and no key. The keystore is read
    once for *key_hash*. Fails closed: raises HTTPException 503 when the
    keystore cannot be read, and 401 when the presented keystore key is not a
    live one, so nothing is started or opened under a key whose revoke
    could not reach it."""
    from localm import auth
    from localm.inference.http_server import principal_id, request_is_open
    is_owner, principal = _principal_from_request(request)
    if request_is_open(request):
        return is_owner, principal, None
    if is_owner and _presents_owner_key(request):
        return True, None, None
    presented = principal if not is_owner else principal_id(request)
    if presented is None:
        if not is_owner:
            raise HTTPException(401, "The key of this request could not be resolved.")
        return True, None, None
    live = auth.key_hash_live_checked(presented)
    if live is None:
        raise HTTPException(503, "The keystore could not be read; try again.")
    if not live:
        raise HTTPException(401, "The key of this request is not live.")
    return is_owner, principal, presented


def _get_session(request: Request, session_id: str):
    session = _sessions(request).get(session_id)
    if session is None:
        raise HTTPException(404, f"No such session: {session_id}")
    is_owner, principal = _principal_from_request(request)
    # Isolation: a scoped caller may only touch the sessions IT created - it must
    # not read or steer the owner's full-capability sessions (which keep run_shell).
    # 404 (not 403) so a scoped key cannot even probe which session ids exist.
    if not is_owner and session.principal != principal:
        raise HTTPException(404, f"No such session: {session_id}")
    return session


def _bind_session(request: Request, session_id: str) -> None:
    """Router dependency of the session-scoped tier: resolves the session the
    caller may touch (404 for an unknown id or another principal's session) and
    hands it to the handler as ``request.state.coder_session``."""
    session = _get_session(request, session_id)
    # A GET or a stop spends nothing; ending the session writes the session's
    # own closing notes, as the idle reaper does.
    if request.method == "POST" and not request.url.path.endswith("/stop"):
        _refuse_owner_spending(request, session)
    request.state.coder_session = session


_session_router.dependencies.append(Depends(_bind_session))


def _owner_only(status: int, detail: str):
    """Dependency for one owner-only route: refuses a non-owner caller with
    *status* and *detail* before the handler runs."""
    def _require_owner(request: Request) -> None:
        is_owner, _ = _principal_from_request(request)
        if not is_owner:
            raise HTTPException(status, detail)
    return Depends(_require_owner)


# ------------------------------------------------------------------ #
#  Coder LLM backend selection                                       #
# ------------------------------------------------------------------ #
# A GUI coder session was hardwired to this localm; the terminal has had
# --online / --anthropic / --url since the beginning. This closes that parity
# gap. Everything below is PER SESSION.

_BACKEND_MODES = ("local", "url", "openai", "anthropic")

# Fixed provider bases. Constants rather than user input, so only "url" is a
# GUI-supplied destination - but all three still pass netpolicy below, because
# net_mode=off means the user disabled network access, and that must hold for a
# provider we picked just as much as for one they typed.
_PROVIDER_BASE = {name: p.base_url for name, p in PROVIDERS.items()}


def _provider_url(backend) -> bool:
    """True when *backend* talks to Anthropic or OpenAI."""
    return by_base_url(getattr(backend, "_base_url", "")) is not None


def _in_callers_environment(request: Request, fn, *args, **kwargs):
    """``fn(*args, **kwargs)``; for a caller who may not use the owner's Claude
    and OpenAI keys, every program it starts gets none of them. Blocking: call
    it on a worker thread."""
    from localm.config import withheld_owner_keys
    from localm.inference.http_server import caller_may_use_owner_keys
    with withheld_owner_keys(not caller_may_use_owner_keys(request)):
        return fn(*args, **kwargs)


def _refuse_owner_spending(request: Request, session) -> None:
    """403 when *session* spends Claude or OpenAI money (its model server or its
    reviewer is a provider) and the caller neither started it nor is the owner,
    unless the money is the owner's and the caller may use the owner's keys."""
    reviewer = getattr(session.agent, "_reviewer", None)
    spent = [backend for backend in (session.agent.backend,
                                     getattr(reviewer, "backend", None))
             if _provider_url(backend)]
    caller = _caller_identity(request)[2]
    if not spent or caller == session.key_hash or Payer(caller).is_owner():
        return
    from localm.inference.http_server import caller_may_use_owner_keys
    # A saved key says whose it is; a typed one is its session's payer's.
    owners = all(key.source() in ("saved", "env") if isinstance(key, SavedKey)
                 else session.agent.payer.is_owner()
                 for key in (getattr(backend, "_api_key", None) for backend in spent))
    if not (owners and caller_may_use_owner_keys(request)):
        raise HTTPException(
            403, "This session spends Claude or OpenAI money for another key, so "
                 "this key may not work in it.")


def _url_leaves_machine(url: str) -> bool:
    """True when *url* points somewhere other than this machine.

    Uses ``bindhost.is_loopback_host``, the canonical classifier: the whole
    127.0.0.0/8 block (e.g. ``127.0.0.2``) is correctly local, and ``0.0.0.0``
    / an empty host are NOT treated as local. A wildcard bind address is not a
    destination and a missing host is malformed, so calling either "on this
    machine" would grant the quiet path to a string nobody validated.
    Unparseable input answers True, because the only safe answer to "might
    this leave the machine" is yes.
    """
    from urllib.parse import urlparse
    try:
        from localm.bindhost import is_loopback_host
        return not is_loopback_host((urlparse(url).hostname or "").lower())
    except Exception:
        return True


def _tool_capability_note(model_name: str, pinned: bool = True) -> str:
    """A note when the model this coder session names is not confirmed to emit
    structured tool calls and an installed chat model is, else "".

    Pinned: a suggestion naming the capable models, since the pin is honored.
    Not pinned: says which installed model answers the session's requests
    instead (the server routes each request that needs tool calls to it).

    Blocking (registry read plus a probe per candidate); callers run it off the
    event loop.

    Says nothing when the model is confirmed tool-capable, when nothing better is
    installed, or when the answer is UNKNOWN for the pinned case: an unmeasured
    model is not a model known to lack tool support. The coder's tool calls are
    PROMPTED rather than template-driven, so a model without a tool-calling
    template still works - this reports a fitness difference, never a
    blocker."""
    from localm.model_manager import capabilities as _caps
    try:
        if not model_name:
            return ""
        reg = _caps._registry._mm.load_registry()
        if not pinned:
            from localm.inference import http_server as _hs
            decision = _hs.plan_capability_route(
                model_name, [], [_caps.TOOL_USE], pin_model=False)
            if not decision.routed and decision.skipped:
                return (f"{model_name} is not confirmed to format structured "
                        f"tool calls, and it answers this session's requests: "
                        f"{decision.describe_skipped()}.")
            if not decision.routed and decision.suggested:
                why = f" ({decision.ask_reason})" if decision.ask_reason else ""
                return (f"{model_name} is not confirmed to format structured tool "
                        f"calls; {decision.suggested} is, but it was not loaded"
                        f"{why}. Pick it for the session to use it.")
            if not decision.routed:
                return ""
            return (f"{model_name} is not confirmed to format structured tool "
                    f"calls, so this session's requests are answered by "
                    f"{decision.resolved}, an installed model that is. Pick a "
                    f"model for the session to always use that one instead.")
        if _caps.model_tool_use_capability(model_name, reg=reg) is not False:
            return ""
        from localm.inference.capability_routing import CapabilityNeeds, capable_models
        better = capable_models(CapabilityNeeds(capabilities=(_caps.TOOL_USE,)),
                                exclude=model_name, reg=reg)
        if not better:
            return ""
        return (f"{model_name} has no tool-call formatting in its chat template. "
                f"Tool calls still work (the coder prompts for them), but these "
                f"installed models are built for it: {', '.join(better[:5])}. "
                f"Pass one as 'model' to use it.")
    except (OSError, ValueError):
        return ""


def _checked_destination(base: str, session_mode: str) -> bool:
    """Whether *base* leaves this machine; 400 for a bad URL, 403 when the network
    policy or privacy mode refuses it. Blocking: the policy resolves DNS."""
    from localm.netpolicy import NetworkPolicyError, check_url, check_url_shape
    from localm import remotegate

    # Shape first: only then do the parser and the HTTP client agree on the host.
    try:
        check_url_shape(base)
    except NetworkPolicyError as e:
        raise HTTPException(400, str(e)) from e
    leaves = _url_leaves_machine(base)
    # The network policy applies only to an address off this machine.
    if leaves:
        try:
            check_url(base)
        except NetworkPolicyError as e:
            raise HTTPException(403, f"Network policy refused {base}: {e}") from e
    if leaves and not remotegate.remote_allowed_for_mode(session_mode):
        raise HTTPException(403, remotegate.refusal_message("Off-machine models"))
    return leaves


def _resolve_backend(req: CreateSessionRequest, *, self_url: str,
                     model_name: str, restricted: bool, session_mode: str,
                     payer: Payer, model_pinned: bool = True,
                     instance_token=None):
    """Build this session's LLM backend and describe it honestly.

    Returns ``(backend, descriptor, notes)``. The descriptor is what
    ``session.info()`` reports, so a UI can show WHILE THE SESSION RUNS that it
    is talking to a remote model rather than only at the moment it was picked -
    a hint shown once at selection does not meet "obvious while it is on".

    BLOCKING: netpolicy resolves DNS. Call this off the event loop.

    The descriptor carries no credential, and neither does ``info()``: a secret
    that round-trips to a client is a secret in a browser history, a proxy log
    and a screenshot.
    """
    mode = (req.backend or "local").strip().lower()
    if mode not in _BACKEND_MODES:
        raise HTTPException(
            400, f"Unknown backend {mode!r}. Choose one of: "
                 f"{', '.join(_BACKEND_MODES)}.")

    notes: list[str] = []

    if mode == "local":
        from localm.auth import resolve_bearer_token
        from localm.plugins.coder.backends.http import HTTPBackend
        backend = HTTPBackend(
            self_url,
            model=model_name,
            api_key=resolve_bearer_token(instance_token) or "localm",
            localm_server=True,   # self-connection: grammar sampling available
            native_tools=req.native_tools,
            model_pinned=model_pinned,
            required_capabilities=("tool_use",),
        )
        return backend, {"backend": "local", "leaves_machine": False,
                         "target": "this localm", "model": model_name}, notes

    # ---- everything past here is a NON-default backend ------------------- #

    # Owner-only, matching coder_reviewer's admin_only=True. A minted, non-owner
    # key must not be able to point the coder anywhere: that is an exfil channel
    # for the project's source and a billing channel for someone else's account.
    if restricted and mode == "url":
        raise HTTPException(
            403, "Another address needs the owner key or a key with coder:full. "
                 "This key can use this localm, Claude or OpenAI.")

    if mode == "url":
        base = (req.backend_url or "").strip()
        if not base:
            raise HTTPException(400, "backend='url' needs backend_url.")
        if not (base.startswith("http://") or base.startswith("https://")):
            raise HTTPException(
                400, "backend_url must start with http:// or https://.")
    else:
        base = _PROVIDER_BASE[mode]

    leaves = _checked_destination(base, session_mode)

    api_key = (req.backend_api_key or "").strip()
    from localm.plugins.coder.backends.http import HTTPBackend
    whose = ""
    if mode in ("openai", "anthropic"):
        from localm.model_source_credentials import provider_key_problem
        provider = PROVIDERS[mode]
        if api_key:
            problem = provider_key_problem(api_key)
            if problem:
                raise HTTPException(
                    400, f"The {provider.label} API key cannot be used: {problem}.")
            key, whose = api_key, "the key you typed"
        else:
            key = saved_key(mode, payer)
            source = key.source()
            if not key():
                # Refused now, naming the cause, rather than building a session
                # that fails on its first message.
                raise HTTPException(
                    400, f"No {provider.label} API key. {key.advice()}")
            whose = ("your saved key" if source == "own"
                     else "the owner's key" if not payer.is_owner()
                     else "your saved key" if source == "saved"
                     else "the key from this computer's environment")
        from localm.config import load_config
        target_model = ((req.backend_model or "").strip()
                        or str(load_config().get(f"coder_{mode}_model") or "")
                        or provider.default_model)
        from localm.plugins.coder.backends.http import (make_anthropic_backend,
                                                        make_openai_backend)
        factory = (make_openai_backend if mode == "openai"
                   else make_anthropic_backend)
        backend = factory(model=target_model, api_key=key, gate_mode=session_mode,
                          native_tools=req.native_tools, pinned=leaves)
    else:
        target_model = (req.backend_model or "").strip() or model_name
        backend = HTTPBackend(
            base,
            model=target_model,
            # A local OpenAI-compatible server (Ollama, LM Studio, llama.cpp)
            # usually ignores the bearer entirely; "localm" is the placeholder
            # the backend's own docstring names for that case.
            api_key=api_key or "localm",
            gate_mode=session_mode,
            # localm_server stays FALSE even for a URL that happens to point at
            # another localm: an unknown third-party server can 400 on grammar
            # kwargs it does not understand.
            native_tools=req.native_tools,
            # Pinned exactly when check_url validated this address above -
            # pinned_request requires that to have already passed.
            pinned=leaves,
        )
    if leaves:
        using = f", with {whose}" if whose else ""
        notes.append(
            "This session sends your prompts and the file contents it reads to "
            f"{base}{using}. They leave this machine.")
    # Said out loud rather than left for the user to infer from a capability
    # they cannot see, the same way native_tools is.
    if not backend.supports_grammar:
        notes.append(
            "Grammar-constrained tool calls are off for this backend; the "
            "session uses the text tool-call convention instead.")
    return backend, {"backend": mode, "leaves_machine": leaves,
                     "target": base, "model": target_model}, notes


def _answered_by_peer(model: str) -> bool:
    """Whether another LocaLM answers with *model* through an accepted peer route."""
    from localm import peer_routing
    return peer_routing.get_route(model) is not None


def _needs_engine_switch(model: str, active: str | None) -> bool:
    """Whether answering with *model* makes this server load another model: it is neither
    the *active* one nor answered by another LocaLM through an accepted peer route."""
    return model != active and not _answered_by_peer(model)


def _keep_to_loaded_model(backend, model: str, active_model) -> bool:
    """Bind *backend*, of a session whose key may not switch models, to what the server has.
    *model* answered by another LocaLM stays the session's, and nothing is loaded here for
    it. Otherwise every request is answered by the model in use (the backend names
    *active_model*, else ``model_to_follow``) and True is returned."""
    from localm.inference.http_server import model_to_follow, switch_under_way
    peer = _answered_by_peer(model)
    backend.loads_models = not peer
    backend.model_source = None if peer else (
        lambda: active_model() or model_to_follow())
    backend.model_changing = None if peer else switch_under_way
    if not peer:
        backend.model_pinned = False
    return not peer


async def _ensure_model_loaded(request: Request, model: str, *,
                               force: bool = False, keep_others: bool = False,
                               ram_ok: bool = False) -> None:
    """Load *model* as the shared engine through ``app.state.switch_model``.

    Returns without loading anything, and without raising, when *model* has an
    accepted peer route (``localm.peer_routing.get_route``).

    Otherwise returns only when the switch reports ``loaded`` or
    ``already_active``, or reports no status at all (a minimal switch
    callable). ``force``, ``keep_others`` and ``ram_ok`` are passed to the switch
    only when True.

    Raises HTTPException, only for a model without a peer route:
      503  no switch_model is wired, or the load was superseded, cancelled or
           reported any other status;
      409  the load needs confirmation; ``detail`` is the switch's
           ``confirm_required`` result (``status``, ``model``, ``detail`` and
           any figures it carries) and a retry with ``force`` proceeds, or with
           ``keep_others`` for a ``reason`` "unload_choice", or with ``ram_ok``
           for a ``reason`` "ram_short";
      500  the switch raised; an HTTPException it raised passes through
           unchanged.
    """
    from localm import peer_routing
    if peer_routing.get_route(model) is not None:
        return
    switch_model = getattr(request.app.state, "switch_model", None)
    if switch_model is None:
        raise HTTPException(503, "Model switching needs the localm GUI server.")
    from localm.inference.http_server import request_context_window
    from localm.plugins.coder.backends.http import HTTPBackend
    request_context_window(model, HTTPBackend.AGENT_CONTEXT_RESERVE)
    try:
        options: dict = {}
        if keep_others:
            options["keep_others"] = True
        elif force:
            options["force"] = True
        if ram_ok:
            options["ram_ok"] = True
        res = await switch_model(model, **options)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to load {model}: {e}") from e
    status = res.get("status") if isinstance(res, dict) else None
    if status in (None, "loaded", "already_active"):
        return
    if status == "confirm_required":
        raise HTTPException(409, {
            **res, "status": "confirm_required", "model": model,
            "detail": res.get("detail") or f"Loading '{model}' needs confirmation."})
    if status == "superseded":
        raise HTTPException(
            503, f"Model load was superseded by a newer request: {res.get('by')}")
    if status == "cancelled":
        raise HTTPException(503, f"Model load was cancelled: {res.get('reason')}")
    raise HTTPException(503, f"Model load of {model} did not complete: {status}")


def _set_session_model(session: CoderSession, model: str,
                       pinned: Optional[bool] = None) -> None:
    """Repoint *session* at *model*, or raise HTTPException 409 when the
    session is busy or its backend cannot switch models in place. *pinned*
    is passed to ``CoderSession.set_model``."""
    try:
        switched = session.set_model(model, pinned=pinned)
    except ModelSwitchUnsupported as e:
        raise HTTPException(409, str(e)) from e
    if not switched:
        raise HTTPException(409, "Session is busy; cannot switch models mid-task")


# ------------------------------------------------------------------ #
#  Session lifecycle                                                  #
# ------------------------------------------------------------------ #

def _review_note(session) -> str:
    """Says the review is billed to the caller's saved key, or "" when it is not."""
    reviewer = getattr(session.agent, "_reviewer", None)
    key = getattr(getattr(reviewer, "backend", None), "_api_key", None)
    if not (isinstance(key, SavedKey) and key.source() == "own"):
        return ""
    return f"The review of its changes is billed to your saved {key.provider.label} key."


def _configured_mode(cwd=None):
    from localm.audit import effective_mode
    return effective_mode("coder", cwd=cwd)


def _remember_model(name: str, backend, model: str) -> None:
    """Save *model* as the owner's model for provider *name* unless the provider
    lacks it. Blocking; a failed save is logged."""
    from localm.config import ConfigUnreadable, load_config
    from localm.config_write import set_global_config_key
    setting = f"coder_{name}_model"
    try:
        if (str(load_config().get(setting) or "") != model
                and backend.provider_model_check(model).found is not False):
            set_global_config_key(setting, model, is_owner=True)
    except (OSError, ValueError, ConfigUnreadable) as e:
        from localm.debuglog import logger
        logger.warning("the model picked for %s was not saved (%s)",
                       name, type(e).__name__)


def _holder_key_id(request: Request) -> Optional[str]:
    from localm import auth
    key_hash = _caller_identity(request)[2]
    if key_hash is None or auth.is_owner_identity(key_hash):
        return None
    return auth.live_key_id(key_hash)


async def _json_object(request: Request) -> dict:
    try:
        body = await request.json()
    except (ValueError, RecursionError):
        return {}
    return body if isinstance(body, dict) else {}


@_safe_router.get("/api/coder/provider-keys")
async def provider_keys(request: Request):
    """Which provider keys the caller saved, never a value; ``holder``: not the owner."""
    from fastapi.concurrency import run_in_threadpool

    def _read():
        from localm.model_source_credentials import own_credential
        key_id = _holder_key_id(request)
        out = {}
        for name, provider in PROVIDERS.items():
            value, read_ok = (own_credential(key_id, provider.credential_key)
                              if key_id else (None, True))
            out[name] = {"own": bool(value) if read_ok else None}
        return {"holder": key_id is not None, "providers": out}

    return await run_in_threadpool(_read)


@_safe_router.put("/api/coder/provider-keys/{provider}")
async def save_provider_key(provider: str, request: Request):
    """Save the caller's own key (``{"api_key"}``, blank removes). 409 for the owner."""
    from fastapi.concurrency import run_in_threadpool
    if provider not in PROVIDERS:
        raise HTTPException(404, "No such provider.")
    value = (await _json_object(request)).get("api_key")
    if not isinstance(value, str):
        raise HTTPException(400, 'Send the key as "api_key"; a blank one removes it.')

    def _save():
        from localm.model_source_credentials import remember_secret, set_credentials
        from localm.storekit import ConfigUnreadable
        remember_secret(value)
        key_id = _holder_key_id(request)
        if key_id is None:
            raise HTTPException(409, "Your own keys are saved in Settings > "
                                     "Plugins > Coder.")
        try:
            warnings = set_credentials(
                {PROVIDERS[provider].credential_key: value}, key_id=key_id)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except ConfigUnreadable as e:
            raise HTTPException(
                409, "The file with the saved keys cannot be read, so nothing was "
                     "changed. The owner has to repair or remove it.") from e
        return {"own": bool(value.strip()), "warnings": warnings}

    return await run_in_threadpool(_save)


def _listing_backend(server: str, body: dict, payer: Payer, restricted: bool):
    """The backend to list *server*'s models with, after the checks a session
    makes; None when the caller has no key."""
    from localm.audit import mode_at_least_as_private, parse_mode
    from localm.model_source_credentials import provider_key_problem, remember_secret
    from localm.plugins.coder.backends.http import (HTTPBackend, make_anthropic_backend,
                                                    make_openai_backend)
    floor = _configured_mode()
    mode = floor.value
    if body.get("mode"):
        try:
            wanted = parse_mode(str(body["mode"]))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        # A plain coder key never asks in a less private mode than the owner set.
        if not restricted or mode_at_least_as_private(wanted, floor):
            mode = wanted.value
    typed = str(body.get("backend_api_key") or "").strip()
    remember_secret(typed)
    if typed and provider_key_problem(typed):
        return None
    if server == "url":
        if restricted:
            raise HTTPException(
                403, "Another address needs the owner key or a key with coder:full.")
        base = str(body.get("backend_url") or "").strip()
        if not base.startswith(("http://", "https://")):
            raise HTTPException(400, "backend_url must start with http:// or https://.")
        leaves = _checked_destination(base, mode)
        return HTTPBackend(base.rstrip("/"), "-", api_key=typed or "localm",
                           gate_mode=mode, pinned=leaves)
    key = typed or saved_key(server, payer)
    if callable(key) and not key():
        return None
    leaves = _checked_destination(PROVIDERS[server].base_url, mode)
    factory = make_openai_backend if server == "openai" else make_anthropic_backend
    return factory(api_key=key, gate_mode=mode, pinned=leaves)


@_safe_router.post("/api/coder/providers/{server}/models")
async def provider_model_list(server: str, request: Request):
    """``{"models", "problem"}`` for *server* ("openai", "anthropic", "url"); body:
    ``backend_api_key``, ``backend_url``, ``mode`` or a running ``session_id``."""
    from fastapi.concurrency import run_in_threadpool

    from localm import scopes as _S
    from localm.inference.http_server import caller_grants as _caller_grants
    if server not in PROVIDERS and server != "url":
        raise HTTPException(404, "No such model server.")
    body = await _json_object(request)
    restricted = not _caller_grants(request, _S.CODER_FULL)

    def _list():
        session_id = body.get("session_id")
        if session_id:
            session = _get_session(request, str(session_id))
            _refuse_owner_spending(request, session)
            backend = session.agent.backend
            if (session.backend_info or {}).get("backend", "local") == "local":
                backend = None
        else:
            payer = Payer(_caller_identity(request)[2], page=True)
            backend = _listing_backend(server, body, payer, restricted)
        if backend is None:
            return {"models": [], "problem": ""}
        if _provider_url(backend):
            listed = backend.provider_models()
            return {"models": [entry.id for entry in listed.entries],
                    "problem": listed.problem}
        found = backend.probe()["models"]
        return {"models": found or [],
                "problem": "" if found is not None else
                "The server's model list could not be read."}

    return await run_in_threadpool(_list)


def _for_caller(request: Request, answer: dict, *keys: str, restricted=None) -> dict:
    """*answer* about one session with the paths under *keys* as this caller is shown
    them: whole for a session with shell rights and for the owner, else scrubbed
    (``http_server.path_formatter``). *restricted* says whether the session is one
    without shell rights; None reads it from *answer*."""
    if not (answer.get("restricted") if restricted is None else restricted):
        return answer
    from localm.inference.http_server import path_formatter
    from localm.pathscrub import map_strings
    show = path_formatter(request)
    return {**answer, **{key: map_strings(answer[key], show) for key in keys if answer.get(key)}}


def _refusal(request: Request, text: str, restricted: bool, status: int = 400) -> HTTPException:
    """An error of *status* whose *text* may name a path; for a session without shell rights, as
    this caller is shown it (``http_server.path_formatter``)."""
    if not restricted:
        return HTTPException(status, text)
    from localm.inference.http_server import path_formatter
    return HTTPException(status, path_formatter(request)(text))


@_safe_router.get("/api/coder/sessions")
async def list_sessions(request: Request):
    mgr = _sessions(request)
    is_owner, principal = _principal_from_request(request)
    mgr.reap_idle_in_background()
    sessions = mgr.list(principal=principal, is_owner=is_owner, reap=False)
    return {"sessions": [_for_caller(request, s, "cwd") for s in sessions],
            "active_model": request.app.state.active_model()}


@_safe_router.post("/api/coder/sessions")
async def create_session(req: CreateSessionRequest, request: Request):
    mgr = _sessions(request)
    active_model = request.app.state.active_model
    self_url = request.app.state.self_url

    # Safe-to-share scoping. The OWNER (an ADMIN/owner key, or open-mode loopback)
    # gets the full coder: any directory, every tool. A MINTED, non-owner coder-
    # scoped key gets a RESTRICTED session - locked to read + confined-edit tools
    # (no run_shell/run_tests/git-hooks/network/sub-agents, all RCE or exfil
    # vectors), forced into the project root, and isolated to its own sessions. So
    # a key you hand out can read and edit this project but cannot execute
    # anything; you review and run. (run_shell is cwd-independent, and write_file +
    # run_tests/git-hooks is RCE, so disabling the executing tools - not just
    # confining the cwd - is the real containment.)
    from fastapi.concurrency import run_in_threadpool
    from localm import auth
    is_owner, principal, creating_key = await run_in_threadpool(_caller_identity, request)
    cuts = await run_in_threadpool(auth.cuts_at_start, creating_key)
    # A key carrying the privileged coder:full scope (owner-only to mint) gets the
    # UNRESTRICTED coder, same as the owner; a plain coder-scoped key stays
    # restricted (read + confined edit, no shell).
    from localm import scopes as _S
    from localm.inference.http_server import caller_grants as _caller_grants
    from localm.inference.http_server import caller_scopes as _caller_scopes
    held = _caller_scopes(request) or set()
    restricted = not _caller_grants(request, _S.CODER_FULL)
    # Browser automation needs BOTH: the capability on the key, and the setting
    # switched on. A restricted (non coder:full) session gets no browser tools
    # whatever the key holds.
    browser_enabled = _browser_enabled_for(is_owner, held)

    if restricted:
        # Force the session into the instance's project root, ignoring req.cwd, so
        # a scoped key cannot point the (confined) file tools at arbitrary paths.
        root = getattr(request.app.state, "root_dir", None) or str(Path.cwd())
        from localm.plugins.coder.data_guard import project_path
        cwd = project_path(Path(root).expanduser().resolve())
        if not cwd.is_dir():
            raise _refusal(request, f"Project root is not a directory: {cwd}", restricted)
        from localm.plugins.coder import data_guard
        if data_guard.in_data_folder(cwd):
            raise HTTPException(400, data_guard.PROJECT_IN_DATA)
    else:
        # req.cwd is client-supplied (HTTP request body) - refuse UNC/device
        # syntax unconditionally, BEFORE cwd.is_dir()/.resolve() below ever
        # run. Checked on the EXPANDED string, not the raw one: expanduser()
        # is pure string/env-var work (no syscall), so it is safe to run
        # first, and a `~` value whose configured home directory is itself a
        # UNC path (a real roaming-profile configuration) would otherwise
        # expand INTO a UNC string after a pre-expansion check had already
        # cleared it - the check must see the same string that reaches
        # is_dir()/resolve(). Same guard as run_coder_task in
        # mcpserver/tools/media_coder.py. This is the branch the OWNER (or open-mode's
        # default-owner caller) and coder:full keys take - the `restricted`
        # branch above already
        # ignores req.cwd entirely and uses root_dir instead, so it needs no
        # guard of its own; the MORE-trusted branch is the one that actually
        # touches the string, not the less-trusted one.
        cwd = Path(req.cwd).expanduser()
        if _is_unc_or_device_path(str(cwd)):
            raise HTTPException(
                400, "'cwd' must be a local directory path, not a UNC or device path.")
        if not cwd.is_dir():
            raise HTTPException(400, f"Not a directory: {req.cwd}")
        from localm.plugins.coder.data_guard import project_path
        cwd = project_path(cwd.resolve())

    # A resume of a directory that already has a RESUMED session running here
    # must join that one, not start a second: the GUI's "past sessions" rail
    # is a snapshot (not live), so a row for an already-resumed checkpoint
    # stays clickable, and repeat clicks would otherwise each spawn their own
    # CoderSession with its own open events stream that nothing ever tears
    # down. Scoped to an existing session that was ITSELF opened via resume -
    # a resume request must still be free to load a saved checkpoint into a
    # cwd that only has a plain (non-resumed) session running, which is a
    # different, legitimate request the join would otherwise silently eat.
    # Gated on `not restricted` for the same reason the resume-from-
    # checkpoint call below is (line ~629): a restricted session never
    # actually resumes history, so it has no "same conversation" to rejoin.
    if req.resume and not restricted:
        existing = mgr.find_by_cwd(cwd, principal=principal)
        if existing is not None and existing.opened_via_resume:
            await run_in_threadpool(_refuse_owner_spending, request, existing)
            wanted = req.resume_checkpoint_id
            if wanted is None or wanted == existing.checkpoint_id:
                if req.model and req.pin and req.model != existing.model:
                    if existing.busy:
                        raise HTTPException(409, "Session is busy; cannot switch models mid-task")
                    is_local = not (existing.backend_info and existing.backend_info.get("backend") != "local")
                    if is_local and req.model != active_model():
                        from localm.config import load_registry
                        if req.model not in load_registry():
                            raise HTTPException(404, f"Model not registered: {req.model}")
                        await _ensure_model_loaded(request, req.model, force=req.force,
                                          keep_others=req.keep_others,
                                          ram_ok=req.ram_ok)
                    _set_session_model(existing, req.model, pinned=True)
                return {**_for_caller(request, existing.info(), "cwd"), "resumed": False,
                        "notes": ["Already open - joined the session already "
                                  "running for this folder instead of starting "
                                  "another."]}
            # A DIFFERENT saved conversation was named: it is neither joined
            # nor opened alongside the running one. See
            # test_resuming_a_different_checkpoint_does_not_join_the_wrong_one.
            raise HTTPException(
                409, "This folder already has a coder session open, and a "
                     "folder runs one at a time. End that session to continue "
                     "a different saved conversation here.")

    # A per-session model switch changes the one shared engine for EVERYONE, so a
    # scoped key must not trigger it (DoS / interfering with the owner's session).
    if (restricted and not req.pin and req.model
            and _needs_engine_switch(req.model, active_model())):
        req = req.model_copy(update={"model": None})
    if req.model and req.model != active_model():
        if restricted and _needs_engine_switch(req.model, active_model()):
            raise HTTPException(
                403, "Switching models needs the owner key; a scoped key uses the "
                "active model.")
        from localm.config import load_registry
        if req.model not in load_registry():
            raise HTTPException(404, f"Model not registered: {req.model}")
        await _ensure_model_loaded(request, req.model, force=req.force,
                                          keep_others=req.keep_others,
                                          ram_ok=req.ram_ok)

    from localm.audit import mode_at_least_as_private, parse_mode, project_mode
    # Pass the session's project dir so a per-project .localcoder/config.toml mode
    # is honored by the GUI coder, not just the global coder_mode.
    # Resolved BEFORE the backend, not after: the privacy gate needs it to decide
    # whether this session may talk to an off-machine model at all.
    floor_mode = _configured_mode(cwd)
    if req.mode:
        try:
            requested_mode = parse_mode(req.mode)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        # A scoped key must not force a less-private mode than the project's
        # configured floor - the same shape as the req.model gate above (a
        # restricted key cannot switch models either).
        if restricted and not mode_at_least_as_private(requested_mode, floor_mode):
            raise HTTPException(
                403, "Requesting a less private mode needs the owner key; a "
                "scoped key uses the project's configured mode.")
    session_mode = req.mode or floor_mode.value
    # A mode the project pins is a floor for every caller, the owner included.
    pinned_mode = project_mode(cwd)
    pin_note = None
    if pinned_mode is not None and not mode_at_least_as_private(
            parse_mode(session_mode), pinned_mode):
        pin_note = (f"This project pins {pinned_mode.value} mode in "
                    f".localcoder/config.toml, so this session runs in "
                    f"{pinned_mode.value} mode, not {parse_mode(session_mode).value}.")
        session_mode = pinned_mode.value

    loop = asyncio.get_running_loop()
    # WHICH model server answers this session. Off the event loop:
    # netpolicy resolves DNS for a non-local backend, and a blocking resolve in
    # an async handler stalls every request this server is serving, not just
    # this one.
    payer = Payer(creating_key, page=True)
    withheld = not await run_in_threadpool(payer.may_use_owner_keys)
    backend, backend_info, notes = await loop.run_in_executor(
        get_plugin_executor(),
        lambda: _resolve_backend(req, self_url=self_url, payer=payer,
                                 model_name=req.model or active_model(),
                                 restricted=restricted,
                                 session_mode=session_mode,
                                 model_pinned=bool(req.model) and req.pin,
                                 instance_token=getattr(
                                     request.app.state, "instance_token", None)))
    # The request is wired to the backend for real; whether the backend sends it
    # is a separate question and the caller is told the answer rather than left
    # to assume. A localm self-connection runs on localm's own grammar-constrained
    # tool-call convention and does not send the OpenAI tools fields. Nothing
    # errors either way; saying nothing is what would make an ignored option
    # indistinguishable from an applied one.
    # A localm server records this session's requests no less privately than
    # the session's own mode.
    if pin_note:
        notes.append(pin_note)
    if hasattr(backend, "session_mode"):
        backend.session_mode = parse_mode(session_mode).value
    follows = (restricted and backend_info.get("backend") == "local"
               and _keep_to_loaded_model(backend, req.model or active_model(), active_model))
    if req.native_tools and not backend.supports_native_tools:
        notes.append(
            "native_tools was not applied: this session talks to localm's own "
            "server, where it uses localm's tool-call convention "
            "(grammar-constrained where the loaded model supports it).")

    # A SUGGESTION, never a switch. The coder pins the active model, and a
    # per-session model switch changes the one shared engine for every other
    # caller (see the req.model branch above), so this reports the better
    # candidate and leaves the choice with the user. Local backend only: the
    # capability registry describes THIS install's models and says nothing about
    # a remote endpoint's.
    if backend_info.get("backend") == "local":
        _cap_note = await loop.run_in_executor(
            get_plugin_executor(),
            lambda: _tool_capability_note(backend_info.get("model") or "",
                                          pinned=bool(req.model) and req.pin and not follows))
        if _cap_note:
            notes.append(_cap_note)

    from localm.plugins.coder.demands import project_demands, unreadable
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    try:
        demands = await run_in_threadpool(project_demands, cwd)
    except ProjectConfigUnreadable as e:
        raise _refusal(request, unreadable(e), restricted) from e
    notes.extend(demands.notes())
    gen_kwargs = dict(demands.values)
    project_turns: int = gen_kwargs.pop("max_turns", 40)
    max_turns = project_turns if req.max_turns is None else req.max_turns
    for key in ("temperature", "max_tokens", "seed"):
        if getattr(req, key) is not None:
            gen_kwargs[key] = getattr(req, key)

    # Omitted -> the Agent's own default stays the single source of truth,
    # matching how temperature/max_tokens above are handled rather than
    # duplicating the number here.
    verify_kwargs = {}
    if req.verify_max_retries is not None:
        verify_kwargs["verify_max_retries"] = req.verify_max_retries

    if req.toolchains and restricted:
        raise HTTPException(403, "A toolchain path runs that program; this key's "
                                 "session cannot set one.")
    for tool_path in (req.toolchains or {}).values():
        if _is_unc_or_device_path(str(tool_path)):
            raise HTTPException(400, "A toolchain path must be a local file, not a UNC "
                                     "or device path.")
    from localm.plugins.coder.toolchains import ToolchainError, session_context
    from localm.config import withheld_owner_keys

    def _language_context():
        with withheld_owner_keys(withheld):
            return session_context(cwd, req.language or (), req.toolchains,
                                   restricted=restricted)

    try:
        language_context = await loop.run_in_executor(get_plugin_executor(),
                                                      _language_context)
    except (ValueError, ToolchainError, ProjectConfigUnreadable) as e:
        raise _refusal(request, f"Language settings: {e}", restricted) from e
    notes.extend(language_context.notes)

    from localm.inference.http_server import caller_grants
    from localm.plugins.coder.schedules import Schedules
    schedules = Schedules(owner=creating_key) if caller_grants(request, "jobs") else None

    # Agent construction scans the project (map build) - keep it off the loop
    def _new_session():
        with withheld_owner_keys(withheld):
            return CoderSession(
                cwd,
                backend,
                auto_approve=req.auto_approve,
                max_turns=max_turns,
                mode=session_mode,
                scope=req.scope,
                dry_run=req.dry_run,
                interactive_confirm=req.interactive_confirm,
                patch_mode=req.patch_mode,
                restricted=restricted,
                browser_enabled=browser_enabled,
                custom_instructions=req.custom_instructions,
                verify=req.verify,
                auto_verify=req.auto_verify,
                backend_info=backend_info,
                language_context=language_context,
                payer=payer,
                schedules=schedules,
                **verify_kwargs,
                **gen_kwargs,
            )

    session = await loop.run_in_executor(get_plugin_executor(), _new_session)
    session.principal = principal      # who owns this session (None = the owner)
    session.key_hash, session.key_cuts = creating_key, cuts
    from localm.plugins.coder import jobctl as _jobctl
    # The background jobs this session's agent may name to its model: every
    # job for the owner, else the ones this key's sessions started.
    session.agent.job_viewer = _jobctl.ANY if is_owner else principal
    session.agent.knowledge_key = None if is_owner else creating_key or ""
    # Only the owner is asked which web search services to switch on.
    session.agent.may_choose_search = is_owner
    # Whether THIS session is itself a resume, for the join-guard above: it
    # must be able to tell "a resume request landed on an already-resumed
    # session" (join it) apart from "a resume request landed on a plain,
    # never-resumed session" (load the checkpoint into a genuinely new one
    # instead, unaffected by the plain session already running).
    session.opened_via_resume = bool(req.resume and not restricted)
    mgr.create(session)
    picked = (req.backend_model or "").strip()
    if picked and payer.is_owner() and backend_info.get("backend") in PROVIDERS:
        loop.run_in_executor(get_plugin_executor(), _remember_model,
                             backend_info["backend"], backend, picked)
    review_note = await run_in_threadpool(_review_note, session)
    if review_note:
        notes.append(review_note)
    if creating_key:
        if await run_in_threadpool(auth.key_hash_live_checked, creating_key, cuts) is False:
            await run_in_threadpool(mgr.remove, session.id)
            raise HTTPException(401, "The key that opened this session was revoked or lost a right.")
    # Optional resume: restore this cwd's saved conversation into the new
    # session. Owner / coder:full only - a restricted scoped session must not
    # load the owner's prior conversation. The checkpoint read runs off the loop.
    resumed = False
    if req.resume and not restricted:
        resumed = await loop.run_in_executor(
            get_plugin_executor(), session.resume_from_checkpoint,
            req.resume_checkpoint_id)
    return _for_caller(request, {**session.info(), "resumed": resumed, "notes": notes},
                       "cwd", "notes")


@_session_router.get("/api/coder/sessions/{session_id}/events")
async def session_events(session_id: str, request: Request, replay: bool = False,
                         after: int | None = Query(None, ge=0)):
    """SSE event stream. ``?replay=true`` first re-sends the session's
    event history (so a reloaded page rebuilds its feed), then goes live.
    ``?after=N`` carries on after the event with that ``seq``; when that is not
    possible a ``reset`` event and the whole history come instead. Every open
    stream receives every event (``CoderSession.follow``). A reader so slow that
    events were lost gets the later ones, or, with ``replay`` or ``after``, the
    end of the stream."""
    session = request.state.coder_session
    loop = asyncio.get_running_loop()

    def _frame(number, event) -> str:
        shown = event if number is None else {**event, "seq": number}
        return f"data: {json.dumps(shown, ensure_ascii=False)}\n\n"

    async def _stream():
        woken = asyncio.Event()
        woken.set()
        first, events = session.follow(lambda: loop.call_soon_threadsafe(woken.set),
                                       replay=replay, after=after)
        try:
            for number, event in first:
                yield _frame(number, event)
            while True:
                try:
                    await asyncio.wait_for(woken.wait(), _KEEPALIVE_S)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                woken.clear()
                waiting, lost = session.take(events)
                if lost and (replay or after is not None):
                    return
                for number, event in waiting:
                    yield _frame(number, event)
                    if event.get("type") == "closed":
                        return
        finally:
            session.unsubscribe(events)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@_session_router.post("/api/coder/sessions/{session_id}/undo")
async def session_undo(session_id: str, request: Request):
    session = request.state.coder_session
    if session.busy:
        raise HTTPException(409, "The agent is working; undo once it has finished")
    summary = session.undo()
    if summary is None:
        raise HTTPException(409, "Nothing to undo")
    return {"status": "undone", "summary": summary}


@_session_router.post("/api/coder/sessions/{session_id}/compact")
async def session_compact(session_id: str, request: Request):
    session = request.state.coder_session
    if session.busy:
        raise HTTPException(409, "The agent is working; compact once it has finished")
    loop = asyncio.get_running_loop()
    compacted = await loop.run_in_executor(get_plugin_executor(), session.compact)
    if not compacted:
        raise HTTPException(409, "Nothing to compact")
    return {"status": "compacted"}


@_session_router.get("/api/coder/sessions/{session_id}/log")
async def session_log(session_id: str, request: Request):
    """Parsed JSONL audit log (log/full modes only)."""
    session = request.state.coder_session
    path = session.audit_log_path()
    if path is None:
        raise HTTPException(404, "No audit log for this session "
                                 "(privacy mode keeps nothing)")
    if not Path(path).is_file():
        raise HTTPException(404, "This session's audit log is not on disk "
                                 "(it may have been deleted)")
    entries = []
    for line in split_jsonl(Path(path).read_text(encoding="utf-8", errors="replace")):
        try:
            entries.append(json.loads(line))
        except (ValueError, RecursionError):
            continue
    if session.restricted:
        from localm.inference.http_server import path_formatter
        show = path_formatter(request)
        entries = [{**entry, "data": {**entry["data"], "message": show(entry["data"]["message"])}}
                   if entry.get("type") == "notice" else entry for entry in entries]
    return _for_caller(request, {"path": str(path), "entries": entries}, "path",
                       restricted=session.restricted)


@_session_router.post("/api/coder/sessions/{session_id}/message")
async def session_message(session_id: str, req: MessageRequest, request: Request):
    session = request.state.coder_session
    if not req.text.strip():
        raise HTTPException(400, "Empty message")
    known = req.typed is not None and req.typed in req.text
    status = session.send_message(req.text, typed=[req.typed] if known else None)
    if status == "closed":
        raise HTTPException(409, "Session is closed")
    # "started" begins a task; "queued" steers the running one - the text
    # is injected into the conversation at the next turn boundary.
    return {"status": status}


@_session_router.post("/api/coder/sessions/{session_id}/keep-fixing")
async def session_keep_fixing(session_id: str, req: KeepFixingRequest, request: Request):
    """Go on with the task of the last run until its tests pass, or run the tests it left out."""
    own = request.state.coder_session
    if own.agent.may_run_tests() and any(
            s["busy"] and s["id"] != session_id and s["cwd"] == str(own.cwd)
            for s in request.app.state.coder_sessions.list(reap=False)):
        raise HTTPException(409, "Another conversation is working in this folder. Run the tests when it is done.")
    if not request.state.coder_session.keep_fixing(req.id):
        raise HTTPException(409, "The agent is working" if request.state.coder_session.busy
                            else "This offer is no longer open")
    return {"status": "started"}


@_session_router.post("/api/coder/sessions/{session_id}/kept-asks")
async def session_kept_asks(session_id: str, req: KeptAsksRequest, request: Request):
    """Answer the line about tools that went missing from the project's ``always_confirm``:
    put them back into it, or let them no longer ask. 403 for a shared-key session."""
    from starlette.concurrency import run_in_threadpool

    from localm.plugins.coder.kept_asks import TrustStoreUnreadable
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    session = request.state.coder_session
    if session.restricted:
        raise HTTPException(403, "A shared-key session cannot change the project's settings.")
    try:
        names = await run_in_threadpool(session.settle_kept_asks, req.put_back, req.names)
    except (OSError, ValueError, TrustStoreUnreadable, ProjectConfigUnreadable) as e:
        raise HTTPException(409, str(e)) from e
    return {"asks_kept": names}


@_session_router.post("/api/coder/sessions/{session_id}/estimate")
async def session_estimate(session_id: str, req: EstimateRequest, request: Request):
    """Plan a task without running it: the web form of the CLI's --estimate.

    One planning turn, zero tool calls, and NOTHING added to the conversation
    (see ``coder.estimate.estimate_task`` for why that matters more here than in
    the CLI, which exits immediately afterwards). Refused while the session is
    busy: an estimate is a pre-flight on work you have not started, and running
    one against the shared engine mid-task would both queue behind the running
    turn and read as if it described it.

    The busy/closed decision is the SESSION's, taken under its own lock in
    ``run_estimate``, not a check made here - reading ``session.busy`` from the
    route and acting on it afterwards is check-then-act with a real window, and
    this route is a SECOND trigger for a backend that until now had exactly one.

    The plan is pushed into the session feed as well as returned, so every open
    tab sees it - the same contract every other session event has."""
    session = request.state.coder_session
    if not req.text.strip():
        raise HTTPException(400, "Empty task")
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(
            get_plugin_executor(), session.run_estimate, req.text)
    except SessionUnavailable as e:
        # The session refused the claim. A DEDICATED type, never a broad
        # RuntimeError: a model that raises RuntimeError would otherwise be
        # reported as a busy session - a fault hidden behind a status that
        # invites a retry.
        raise HTTPException(
            409, "Session is closed" if e.reason == "closed"
            else "Session is busy - estimate before starting a task") from e
    except Exception as e:                                     # noqa: BLE001
        raise _refusal(request, f"Estimate failed: {type(e).__name__}: {e}",
                       session.restricted, status=502) from e
    return result


@_session_router.get("/api/coder/sessions/{session_id}/result")
async def session_result(session_id: str, request: Request):
    """The last finished task's machine-readable result.

    The web equivalent of the CLI's ``--output-format json``: the same
    ``{ok, response, turns, total_tokens}`` payload (plus this surface's
    ``verify_state`` and ``changed_files``), readable by a client that is not
    holding the SSE stream open. 404 while no task has finished yet - an empty
    body would be indistinguishable from a task that produced nothing."""
    session = request.state.coder_session
    if session.last_result is None:
        raise HTTPException(404, "No finished task in this session yet")
    return session.last_result


@_session_router.get("/api/coder/sessions/{session_id}/patch")
async def session_patch(session_id: str, request: Request):
    """The unified diff a patch-mode session has captured instead of writing.

    Reading NEVER consumes it (``session.current_patch()``, not
    ``agent.flush_patch()``): a reloaded tab, a retry or a second reader must
    see the same patch, and a drain-on-read would look identical the first time
    and be empty ever after. 409 when the session is not in patch mode, because
    an empty diff there means "everything was written to disk", which is the
    opposite of what this endpoint reports."""
    session = request.state.coder_session
    if not session.patch_mode:
        raise HTTPException(
            409, "This session is not in patch mode - its writes went to disk. "
                 "Start a session with patch_mode=true to capture them instead.")
    loop = asyncio.get_running_loop()
    patch = await loop.run_in_executor(get_plugin_executor(), session.current_patch)
    return {"patch": patch, "empty": not patch}


@_session_router.get("/api/coder/sessions/{session_id}/patch/download")
async def session_patch_download(session_id: str, request: Request):
    """The same patch as a .patch attachment - the web form of the CLI's
    ``--patch-mode FILE``, where the file lands on the CLIENT's disk because
    that is the only disk a browser can write to.

    Streamed from memory, never through a server-side temp file: the whole point
    of patch mode is that this content did not touch a disk."""
    session = request.state.coder_session
    if not session.patch_mode:
        raise HTTPException(
            409, "This session is not in patch mode - its writes went to disk.")
    loop = asyncio.get_running_loop()
    patch = await loop.run_in_executor(get_plugin_executor(), session.current_patch)
    if not patch:
        raise HTTPException(404, "Nothing captured yet - the agent has not written "
                                 "anything in this session")
    return Response(
        content=patch,
        media_type="text/x-patch",
        headers={"Content-Disposition":
                 f'attachment; filename="coder-session-{session.id}.patch"'},
    )


@_session_router.post("/api/coder/sessions/{session_id}/confirm")
async def session_confirm(session_id: str, req: ConfirmRequest, request: Request):
    session = request.state.coder_session
    if not session.answer_confirm(req.confirm_id, req.approved,
                                  always_allow=req.always_allow,
                                  verdict=req.verdict, feedback=req.feedback,
                                  extend_by=req.extend_by,
                                  search_choice=req.search_choice,
                                  remember=req.remember and _is_owner(request)):
        raise HTTPException(409, "No matching pending confirmation")
    return {"status": "answered", "approved": req.approved,
            "always_allow": req.approved and req.always_allow}


@_session_router.get("/api/coder/sessions/{session_id}/files")
async def session_files(session_id: str, request: Request):
    """Files the agent has changed this session, with change counts."""
    session = request.state.coder_session
    return {"files": session.changed_files()}


@_session_router.get("/api/coder/sessions/{session_id}/files/diff")
async def session_files_diff(session_id: str, request: Request, path: str = ""):
    """Cumulative unified diff of session changes (?path= for one file).

    Diffs only files the agent's tracker recorded - arbitrary paths
    cannot be read through this endpoint."""
    session = request.state.coder_session
    loop = asyncio.get_running_loop()
    diff = await loop.run_in_executor(
        get_plugin_executor(), session.session_diff, path or None)
    if path and not diff:
        raise HTTPException(404, f"'{path}' was not changed this session")
    return {"diff": diff}


@_session_router.get("/api/coder/sessions/{session_id}/files/download")
async def session_file_download(session_id: str, request: Request, path: str = ""):
    """Download one file the agent created/changed this session.

    For pulling coder output onto a phone (or any client). Restricted to files
    the session's change tracker recorded AND confined to the session root, so
    it is NOT an arbitrary-file-read primitive - an untracked path, an escaping
    path, or a since-deleted file is refused."""
    session = request.state.coder_session
    if not path:
        raise HTTPException(400, "path is required")
    tracked = {f["path"] for f in session.changed_files()}
    if path not in tracked:
        raise HTTPException(404, f"'{path}' was not changed this session")
    try:
        root = Path(session.cwd).resolve()
        abs_path = (root / path).resolve()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, "Invalid path") from e
    if abs_path != root and root not in abs_path.parents:
        raise HTTPException(400, "Path escapes the session root")
    if not abs_path.is_file():
        raise HTTPException(404, f"'{path}' no longer exists on disk")
    return FileResponse(str(abs_path), filename=abs_path.name,
                        media_type="application/octet-stream")


@_session_router.post("/api/coder/sessions/{session_id}/stop")
async def session_stop(session_id: str, request: Request):
    session = request.state.coder_session
    session.stop()
    return {"status": "stopping"}


@_session_router.post("/api/coder/sessions/{session_id}/model")
async def session_set_model(session_id: str, req: SetModelRequest, request: Request):
    """Repoint an existing session's pinned model.

    Without this route a session's model is fixed forever at creation time
    (CoderSession.set_model's docstring in sessions.py has the full story of
    why that is a bug, not just a limitation) - the GUI's model switcher had no
    way to reach an already-running coder session at all, so it kept sending
    the ORIGINAL model on every request and could reload it right back into
    VRAM after the user switched away from it.

    Same trust model as create_session's optional model switch above: a
    per-session model change repoints the ONE shared engine for EVERYONE, so a
    scoped key must not trigger it (DoS / interfering with the owner's
    session) - mirrored here rather than factored out, since the "did the
    caller actually ask for a change" gate differs (there it is optional and
    compared against active_model(); here it is the whole point of the call)."""
    session = request.state.coder_session
    if session.busy:
        # Fail fast, before the (expensive, globally-visible) switch_model call
        # below - session.set_model()'s own lock-protected busy check is the
        # authoritative gate against the case where this races a message.
        raise HTTPException(409, "Session is busy; cannot switch models mid-task")

    active_model = request.app.state.active_model
    is_owner, _ = _principal_from_request(request)
    from localm import scopes as _S
    from localm.inference.http_server import caller_grants as _caller_grants
    restricted = not _caller_grants(request, _S.CODER_FULL)

    is_local = not (session.backend_info and session.backend_info.get("backend") != "local")
    if is_local:
        if req.model != active_model():
            if restricted and _needs_engine_switch(req.model, active_model()):
                raise HTTPException(
                    403, "Switching models needs the owner key; a scoped key uses the "
                    "active model.")
            from localm.config import load_registry
            if req.model not in load_registry():
                raise HTTPException(404, f"Model not registered: {req.model}")
            await _ensure_model_loaded(request, req.model, force=req.force,
                                          keep_others=req.keep_others,
                                          ram_ok=req.ram_ok)

    keeps_to = is_local and (restricted or session.restricted)
    follows = keeps_to and not _answered_by_peer(req.model)
    _set_session_model(session, req.model, pinned=req.pin and not follows)
    if keeps_to:
        _keep_to_loaded_model(session.agent.backend, req.model, active_model)
    return _for_caller(request, session.info(), "cwd")


@_session_router.post("/api/coder/sessions/{session_id}/settings")
async def session_settings(session_id: str, req: SessionSettingsRequest,
                           request: Request):
    """Change auto-approve, scope or verification on a LIVE session.

    The REPL has had /approve, /scope and /verify since the beginning; the web
    surface had none of them, and the workaround on record (start again with
    resume) needs a checkpoint, which privacy mode never writes - and privacy is
    the default on both surfaces. So for a default GUI session there was no
    route to any of this at all.

    DELIBERATELY NOT BUSY-GUARDED, unlike the model route. The safety-relevant
    half of this is REVOKING auto-approve, and the moment a user reaches for
    that is precisely the moment the agent is mid-run doing something they want
    stopped. A 409 there would refuse the control in the only case it exists
    for. Tightening a scope is the same shape. These are attribute writes read
    at the next tool dispatch, not state a running turn can tear.
    """
    session = request.state.coder_session
    if session.closed:
        raise HTTPException(409, "Session is closed")
    sent = req.model_fields_set
    if "verify" in sent and req.auto_verify:
        raise HTTPException(
            400, "Send either verify (a specific command) or auto_verify "
                 "(re-detect the project's check), not both.")

    changed: list[str] = []
    if "auto_approve" in sent and req.auto_approve is not None:
        session.set_auto_approve(req.auto_approve)
        changed.append("auto_approve")
    if "scope" in sent:
        session.set_scope(req.scope)
        changed.append("scope")
    if "verify" in sent or req.auto_verify:
        try:
            session.set_verify(req.verify, detect=bool(req.auto_verify))
        except SessionUnavailable as e:
            raise HTTPException(409, str(e)) from e
        changed.append("verify")
    for when in ("working", "end"):
        if f"tests_{when}" not in sent:
            continue
        if session.restricted or session.principal is not None:
            raise HTTPException(403, "Only the owner's own sessions can change which tests run.")
        from localm.plugins.coder.which_tests import choose
        try:
            choose(session.cwd, when, getattr(req, f"tests_{when}"))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except OSError as e:
            raise HTTPException(500, str(e)) from e
        changed.append(f"tests_{when}")
    if req.checks_ask_again:
        try:
            session.ask_checks_again()
        except SessionUnavailable as e:
            raise HTTPException(409, str(e)) from e
        changed.append("checks_ask_again")
    if "plan_mode" in sent and req.plan_mode is not None:
        session.agent.set_plan_mode(req.plan_mode)
        session.say_offer()
        changed.append("plan_mode")
    if "run_nothing" in sent and req.run_nothing is not None:
        session.agent.set_run_nothing(req.run_nothing)
        if not session.busy:     # a run saves it with the conversation
            session.persist_checkpoint()
        session.say_offer()
        changed.append("run_nothing")
    # info() reports the EFFECTIVE state, so the caller reads back what actually
    # took rather than an echo of what it asked for - a re-detect that found no
    # check is the case that must not look like a check was set.
    from localm.plugins.coder.jobs_run import running_commands
    return {**_for_caller(request, session.info(), "cwd"), "changed": changed,
            **({"commands_running": running_commands(session.agent)} if "run_nothing" in changed else {})}


@_session_router.post("/api/coder/sessions/{session_id}/cwd")
async def session_set_cwd(session_id: str, req: SessionCwdRequest,
                          request: Request):
    """Move a live session to another project directory (the REPL's /cd).

    Unreachable from the web surface in EVERY mode until now, including the
    resume workaround, because a checkpoint is looked up by cwd - so there was
    no shape of request that could move a conversation to another project.

    REFUSED for a restricted (scoped-key) session, and that is the whole
    containment: create_session forces such a session into the instance's
    project root and ignores the cwd it was given, so a route that moved it
    afterwards would hand back exactly what was taken away. Refused on the
    SESSION's restriction rather than the caller's, so an owner cannot move a
    shared key's session out of the root either.

    Busy-guarded where /settings is not: this rebuilds the project map and the
    system prompt, so applying it under a running turn would change the prompt
    out from under a request already in flight.
    """
    session = request.state.coder_session
    if session.closed:
        raise HTTPException(409, "Session is closed")
    if session.restricted:
        raise HTTPException(
            403, "A shared-key session is confined to the project root and "
                 "cannot change directory.")
    # Client-supplied path: refuse UNC/device syntax unconditionally, on the
    # EXPANDED string, BEFORE is_dir()/resolve() ever run - the same guard and
    # the same reasoning as create_session's cwd check.
    cwd = Path(req.cwd).expanduser()
    if _is_unc_or_device_path(str(cwd)):
        raise HTTPException(
            400, "'cwd' must be a local directory path, not a UNC or device path.")
    if not cwd.is_dir():
        raise HTTPException(400, f"Not a directory: {req.cwd}")
    cwd = cwd.resolve()

    # A project that declared itself private does not get a transcript. The
    # reasoning lives with the helper, which the REPL's /cd shares.
    from localm.plugins.coder.privacy import refuse_move_into_stricter_project
    refusal = refuse_move_into_stricter_project(session.mode, cwd)
    if refusal:
        raise HTTPException(409, refusal)

    # Rebuilding the project map scans the tree - the same reason create_session
    # builds its Agent in the executor rather than on the loop.
    loop = asyncio.get_running_loop()
    moved = await loop.run_in_executor(
        get_plugin_executor(), session.set_cwd, cwd)
    if not moved:
        raise HTTPException(409, "Session is busy; cannot change directory "
                                 "mid-task")
    return _for_caller(request, session.info(), "cwd")


@_session_router.get("/api/coder/sessions/{session_id}/memory")
async def session_memory(session_id: str, request: Request):
    """The project-memory file (LOCALCODER.md) this session injects.

    NOT owner-gated, unlike history and episodes: those are the owner's own
    records held in the localm home directory, while this is a file in the
    session's own project directory that a restricted session's read_file can
    already read. Changing it (the two POST routes below) is refused for a
    restricted session, as its write tools are.
    """
    session = request.state.coder_session
    return _for_caller(request, session.memory(), "path", "warning",
                       restricted=session.restricted)


@_session_router.post("/api/coder/sessions/{session_id}/memory")
async def session_remember(session_id: str, req: MemoryRequest, request: Request):
    """Append a bullet to the project memory (the REPL's /remember).

    The RELOAD is the point, not the write. A GUI session loads and injects
    LOCALCODER.md but had no way to change it, and asking the agent to edit the
    file does not call reload_memory - so an edit made that way sat in the file
    without reaching the running session, taking effect only next session. This
    goes through the agent, so the system prompt is rebuilt now.
    """
    session = request.state.coder_session
    if session.closed:
        raise HTTPException(409, "Session is closed")
    if session.restricted:
        raise HTTPException(
            403, "A restricted session cannot change the project memory.")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is required")
    try:
        return session.remember(text)
    except OSError as e:
        raise HTTPException(500, f"Could not write the memory file: {e}") from e


@_session_router.post("/api/coder/sessions/{session_id}/memory/forget")
async def session_forget(session_id: str, req: MemoryForgetRequest,
                         request: Request):
    """Drop memory bullets matching a substring (the REPL's /forget).

    ``removed`` and ``had_file`` come back alongside the new memory so a caller
    can tell "there is no memory file" from "no entry matched" - both leave the
    memory unchanged, and they call for different next steps.
    """
    session = request.state.coder_session
    if session.closed:
        raise HTTPException(409, "Session is closed")
    if session.restricted:
        raise HTTPException(
            403, "A restricted session cannot change the project memory.")
    pattern = req.pattern.strip()
    if not pattern:
        raise HTTPException(400, "pattern is required")
    try:
        return session.forget(pattern)
    except OSError as e:
        raise HTTPException(500, f"Could not rewrite the memory file: {e}") from e


@_session_router.get("/api/coder/sessions/{session_id}/background")
async def session_background(session_id: str, request: Request):
    """Background jobs THIS session started (the REPL's /bg).

    An owner GUI session can start background shell jobs and sub-agents through
    run_shell_background / spawn_agent_background, and had nowhere to enumerate
    them - it could only poll an id the model happened to mention.

    Scoped to this session's own jobs, never the whole registry: get_registry()
    is process-wide, and a GUI server runs many sessions in one process, so an
    unfiltered list would show one session another's work - and job labels are
    full command lines, so it would also read the owner's commands out to a
    scoped key. ``supported`` is reported because a restricted session has no
    background tools at all, and "none yet" must not look the same as "never".
    """
    session = request.state.coder_session
    return {**session.background(), "supported": not session.restricted}


class ScheduleRequest(BaseModel):
    on: bool


async def _on_schedules(request: Request, fn):
    """``fn(schedules)`` of the session's scheduled jobs on a worker thread, or
    ``{"gone": true}`` when it answers None. 403 for a key without ``jobs``, 409 when
    the session or the server has no scheduled jobs or a limit is reached, 500 when
    the job cannot be saved."""
    from fastapi.concurrency import run_in_threadpool

    from localm.inference.http_server import caller_grants, path_formatter
    from localm.plugins.coder.schedules import Refused, jobs_active
    schedules = request.state.coder_session.schedules
    if not caller_grants(request, "jobs"):
        raise HTTPException(403, "This key may not use scheduled jobs.")
    if schedules is None or not await run_in_threadpool(jobs_active):
        raise HTTPException(409, "The Jobs plugin is switched off.")
    try:
        return await run_in_threadpool(fn, schedules) or {"gone": True}
    except Refused as e:
        raise HTTPException(409, str(e)) from e
    except (OSError, RuntimeError, ValueError, LookupError) as e:
        raise HTTPException(500, path_formatter(request)(str(e))) from e


@_session_router.get("/api/coder/sessions/{session_id}/schedules/{job_id}")
async def session_schedule(session_id: str, job_id: str, request: Request):
    """What the card of a scheduled job this session set up shows."""
    return await _on_schedules(request, lambda s: s.get(job_id))


@_session_router.post("/api/coder/sessions/{session_id}/schedules/{job_id}")
async def session_schedule_turn(session_id: str, job_id: str, req: ScheduleRequest,
                                request: Request):
    """Turn the job on or off. The job of a private session is saved by turning it on."""
    return await _on_schedules(request, lambda s: s.turn(job_id, req.on))


@_session_router.post("/api/coder/sessions/{session_id}/schedules/{job_id}/programs")
async def session_schedule_programs(session_id: str, job_id: str, request: Request):
    """Let the job run programs. 403 unless the caller holds ``coder:full``."""
    from localm import scopes as _S
    from localm.inference.http_server import caller_grants
    if not caller_grants(request, _S.CODER_FULL):
        raise HTTPException(403, "This key may not let a job run programs.")
    return await _on_schedules(request, lambda s: s.allow_programs(job_id))


@_session_router.delete("/api/coder/sessions/{session_id}/schedules/{job_id}")
async def session_schedule_remove(session_id: str, job_id: str, request: Request):
    return await _on_schedules(request, lambda s: s.remove(job_id))


@_session_router.delete("/api/coder/sessions/{session_id}")
async def session_delete(session_id: str, request: Request):
    # remove() -> CoderSession.close() -> agent.close() is BLOCKING work: a
    # checkpoint write, the audit close, and - for a session that ran run_shell -
    # _detect_shell_changes(), which shells out to `git status --porcelain`
    # (timeout 10) plus up to two `git diff`s (timeout 15 each). Inline on this
    # async handler that froze the whole event loop, and every concurrent request
    # with it, for the git duration. Offload it, matching the pattern the other
    # potentially-slow routes here already use.
    #
    # Bounded at a bit over the roughly 40s worst-case git
    # budget above. Safe against corruption: SessionManager.remove() pops
    # session_id from its dict BEFORE close() runs (sessions.py), so an
    # abandoned close() cannot race a second DELETE of the SAME id - the
    # retry would see the id already gone and 404 immediately rather than
    # double-closing; the checkpoint file close() writes is keyed to this
    # session's own unique id, never shared with another session.
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    try:
        removed = await run_in_threadpool_bounded(
            _sessions(request).remove, session_id, timeout=60.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Closing the session timed out: {e}") from e
    if removed is None:
        raise HTTPException(404, f"No such session: {session_id}")
    lost = getattr(removed.agent, "transcript_error", None)
    if lost:
        from localm.inference.http_server import path_formatter
        return {"status": "closed", "transcript_error": path_formatter(request)(lost)}
    return {"status": "closed"}


# ------------------------------------------------------------------ #
#  Session history (read-only; works without the GUI services)        #
# ------------------------------------------------------------------ #
# Browser for past audit logs (<data dir>/sessions/*.jsonl, written in log/full
# modes). Live sessions have /log; this lists what earlier sessions - including
# ones from before a server restart - left behind. Privacy mode writes no logs,
# so the list is simply empty.

@_safe_router.get("/api/coder/history")
async def coder_history(request: Request):
    # Past session logs are the OWNER's audit trail (other coder sessions' commands
    # and file contents). They are not tagged per-key, so a scoped/shared key sees
    # none of them - only the owner browses history.
    is_owner, _ = _principal_from_request(request)
    if not is_owner:
        # "authorized": False lets the GUI say "sign in as the owner" instead of
        # mislabelling this as privacy mode, which would be indistinguishable
        # from it.
        return {"enabled": False, "authorized": False, "logs": []}
    from localm import audit as _audit
    from localm.audit import SessionMode, effective_mode
    sessions_dir = _audit._SESSIONS_DIR
    items = []
    if sessions_dir.is_dir():
        # Coder sessions are the ONLY ones labelled "localcoder" (AuditLog
        # filename = <ts>_<pid>_<session_id>_<label>.jsonl). Regular GUI chat
        # goes through the HTTP server as "_server.jsonl" and the CLI chat REPL
        # as "_chat.jsonl", and all three share this directory - so glob the
        # coder label only, or coder history lists chat sessions too
        # (coder-history-chat).
        for p in sorted(sessions_dir.glob("*_localcoder.jsonl"),
                        key=lambda f: f.stat().st_mtime, reverse=True)[:100]:
            items.append({
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "mtime": p.stat().st_mtime,
            })
    return {"enabled": effective_mode("coder") != SessionMode.PRIVACY,
            "authorized": True, "logs": items}


@_owner_router.get("/api/coder/history/{name}", dependencies=[_owner_only(404, "No such log")])
async def coder_history_entries(name: str, request: Request):
    # Reading a past log would expose the owner's coder transcript (commands, file
    # contents); a scoped/shared key may not (the logs are not per-key tagged).
    from localm import audit as _audit
    # Only coder logs are listed by coder_history; reading a chat/server log
    # ("_server.jsonl"/"_chat.jsonl") through the coder endpoint makes no sense
    # (coder-history-chat). Path traversal is still blocked by _confined_file.
    if not name.endswith("_localcoder.jsonl"):
        raise HTTPException(400, "Invalid log name")
    path = _confined_file(_audit._SESSIONS_DIR, name, "session log")
    entries = []
    for line in split_jsonl(path.read_text(encoding="utf-8", errors="replace")):
        try:
            entries.append(json.loads(line))
        except (ValueError, RecursionError):
            continue
    return {"path": str(path), "entries": entries}


def _with_zone(row: dict) -> dict:
    """*row* of ``list_checkpoints`` or ``checkpoint_info`` with its saved time, and
    the one of its ``alternative``, in the form that names the time zone: a browser
    reads a time without one as its own. A time that cannot be read stays as it is."""
    row = dict(row)
    stamp = row.get("interrupted_at")
    if isinstance(stamp, str):
        with contextlib.suppress(ValueError, OSError, OverflowError):
            row["interrupted_at"] = datetime.fromisoformat(stamp).astimezone().isoformat()
    if row.get("alternative"):
        row["alternative"] = _with_zone(row["alternative"])
    return row


@_safe_router.get("/api/coder/resumable")
async def coder_resumable(request: Request, cwd: str = ""):
    """Is there a saved conversation to resume for *cwd*?

    Owner-only: resuming restores the OWNER's prior conversation, so a scoped /
    shared key is never told one exists (and create_session also refuses resume
    for a restricted session). Returns ``{"resumable": false}`` when there is
    nothing to resume or the caller is not the owner."""
    is_owner, _ = _principal_from_request(request)
    if not is_owner:
        return {"resumable": False}
    if not cwd.strip():
        raise HTTPException(400, "cwd is required")
    try:
        p = Path(cwd).expanduser()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, "Invalid cwd") from e
    # `cwd` is a raw HTTP query parameter, and this is a GET route with no CSRF
    # check on it (CSRF only applies to unsafe methods) - refuse UNC/device
    # syntax unconditionally, BEFORE p.is_dir()/.resolve() below ever run.
    # Checked on the EXPANDED string (see create_session's cwd guard for why:
    # expanduser() is pure string/env-var work, no syscall, so it is safe to
    # run first and check what actually reaches is_dir()/resolve()).
    if _is_unc_or_device_path(str(p)):
        raise HTTPException(
            400, "'cwd' must be a local directory path, not a UNC or device path.")
    if not p.is_dir():
        return {"resumable": False}
    from localm.plugins.coder.agent import checkpoint_info
    info = checkpoint_info(p.resolve())
    if not info:
        return {"resumable": False}
    if info.get("unreadable"):
        return {"resumable": False, "unreadable": True}
    return {"resumable": True, "cwd": str(p.resolve()), **_with_zone(info)}


# A permanent statement, not an empty-state message. The list below is
# INCOMPLETE by construction for anyone who uses privacy mode, and a surface
# that only admits that when it happens to be empty reads as an excuse for a
# short list rather than as a property of the feature.
_PRIVACY_NOTE = "Privacy-mode sessions are never recorded and never appear here."


def _dormant_for(path_str: str) -> list:
    """Past conversations saved for one project, newest first.

    Checkpoints are keyed on a digest of the project path and live under the
    data dir, NOT inside the project - so this still answers for a project
    directory that has been moved or deleted, which is exactly when a user most
    wants their conversation back.

    Privacy-mode sessions cannot appear: that mode writes no checkpoint at all
    (see Agent.save_checkpoint), so the omission is structural here rather than
    a filter this route could get wrong.
    """
    from localm.plugins.coder.agent.checkpoint import list_checkpoints
    try:
        return [_with_zone(row) for row in list_checkpoints(Path(path_str))]
    except Exception:
        # One unreadable project must not blank the whole listing; the rest of
        # the response is still true and useful.
        return []


@_safe_router.get("/api/coder/dormant")
async def coder_dormant(request: Request, cwd: str = ""):
    """Past coder conversations, grouped by project, resumable by id.

    Owner-only for the same reason /api/coder/resumable is: a session title is
    the user's own words about their own work, so a scoped or shared key is
    never shown one.

    *cwd* is optional and only decides which group is marked ``current`` - the
    listing spans every remembered project either way, which is the point: a
    past session is reachable without first typing its project path back into
    the form.
    """
    is_owner, _ = _principal_from_request(request)
    if not is_owner:
        return {"projects": [], "privacy_note": _PRIVACY_NOTE}

    current = ""
    if cwd.strip():
        try:
            p = Path(cwd).expanduser()
        except (OSError, ValueError, RuntimeError) as e:
            raise HTTPException(400, "Invalid cwd") from e
        # Same guard, in the same order, as the resumable probe above: refuse
        # UNC/device syntax on the EXPANDED string before any filesystem call.
        if _is_unc_or_device_path(str(p)):
            raise HTTPException(
                400, "'cwd' must be a local directory path, not a UNC or device path.")
        try:
            current = str(p.resolve())
        except (OSError, ValueError, RuntimeError) as e:
            raise HTTPException(400, "Invalid cwd") from e

    def _collect() -> list:
        from localm.plugins.coder.projects import list_projects
        rows, seen = [], set()
        if current:
            rows.append({"path": current, "name": Path(current).name or current,
                         "available": Path(current).is_dir(), "current": True,
                         "sessions": _dormant_for(current)})
            seen.add(os.path.normcase(current))
        for entry in list_projects():
            path = str(entry.get("path") or "")
            if not path or os.path.normcase(path) in seen:
                continue
            seen.add(os.path.normcase(path))
            rows.append({"path": path,
                         "name": entry.get("name") or path,
                         "available": bool(entry.get("available")),
                         "current": False,
                         "sessions": _dormant_for(path)})
        return rows

    # Off the event loop: this globs and parses a JSON file per checkpoint per
    # project, which is unbounded filesystem work and would otherwise stall
    # every other request while it runs.
    loop = asyncio.get_running_loop()
    projects = await loop.run_in_executor(get_plugin_executor(), _collect)
    return {"projects": projects, "privacy_note": _PRIVACY_NOTE}


def _local_path(value: str, field: str) -> Path:
    """*value* expanded to a Path. Refuses an empty value and UNC or device
    syntax, checked on the expanded string before any filesystem call."""
    if not value.strip():
        raise HTTPException(400, f"{field} is required")
    try:
        p = Path(value).expanduser()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, f"Invalid {field}") from e
    if _is_unc_or_device_path(str(p)):
        raise HTTPException(
            400, f"'{field}' must be a local directory path, not a UNC or device path.")
    return p


def _live_sessions(request: Request) -> list:
    """Every live coder session, across every principal; empty when the GUI
    session services are absent."""
    mgr = getattr(request.app.state, "coder_sessions", None)
    return mgr.snapshot() if mgr is not None else []


async def _saved_session_op(fn, failure: str):
    """Run a saved-session delete off the event loop. An HTTPException passes
    through; any other failure becomes a 500 whose detail is *failure*
    followed by the error."""
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_plugin_executor(), fn)
    except HTTPException:
        raise
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(500, f"{failure}: {type(e).__name__}: {e}") from e


@_owner_router.delete("/api/coder/checkpoints", dependencies=[_owner_only(403, "Owner only")])
async def coder_checkpoint_delete(request: Request, req: CheckpointTargetRequest):
    """Delete ONE past session: the checkpoint file a /api/coder/dormant row
    names. Owner-only. Not reversible.

    409 while a live session holds that checkpoint. 404 when there is no such
    saved session. Success is reported only after the file is confirmed gone.
    """
    root = _local_path(req.cwd, "cwd")
    from localm.plugins.coder.agent.checkpoint import (
        delete_checkpoint, is_valid_checkpoint_id,
    )
    if not is_valid_checkpoint_id(req.checkpoint_id):
        raise HTTPException(400, "Invalid checkpoint id")
    live = _live_sessions(request)

    def _delete():
        if any(s.checkpoint_id == req.checkpoint_id for s in live):
            raise HTTPException(
                409, "This conversation is open in a live coder session. End "
                     "that session first, then delete it.")
        if not delete_checkpoint(root, req.checkpoint_id):
            raise HTTPException(
                404, f"No saved session {req.checkpoint_id} for this project")
        return {"deleted": req.checkpoint_id}

    return await _saved_session_op(_delete, "Could not delete the saved session")


@_owner_router.delete("/api/coder/projects", dependencies=[_owner_only(403, "Owner only")])
async def coder_project_delete(request: Request, req: ProjectTargetRequest):
    """Remove ONE project from the coder's list and delete every saved session
    for it. Owner-only. Not reversible.

    The project directory itself is left alone. 409 while a live session is open
    in the project. 404 when the project is neither listed nor
    has any saved session. Success is reported only after the list entry and
    every saved session are confirmed gone.
    """
    root = _local_path(req.path, "path")
    live = _live_sessions(request)

    def _remove():
        from localm.plugins.coder.agent.checkpoint import (
            _legacy_home_checkpoint_path_for, _project_dir_for,
            delete_project_checkpoints,
        )
        from localm.plugins.coder.projects import forget_project
        key = os.path.normcase(str(root.resolve()))
        if any(os.path.normcase(str(s.cwd)) == key for s in live):
            raise HTTPException(
                409, "A coder session is open in this project. End it first, "
                     "then remove the project.")
        had_data = any(os.path.lexists(p) for p in (
            _project_dir_for(root), _legacy_home_checkpoint_path_for(root)))
        deleted = delete_project_checkpoints(root)
        forgotten = forget_project(root)
        if not (had_data or forgotten):
            raise HTTPException(404, f"No such project: {req.path}")
        return {"removed": req.path, "sessions_deleted": deleted,
                "forgotten": forgotten}

    return await _saved_session_op(_remove, "Could not remove the project")


# ------------------------------------------------------------------ #
#  How much the coder may schedule on its own                         #
# ------------------------------------------------------------------ #

def _coders_jobs_on() -> list:
    """The ids of the owner's jobs that the coder set up and that are on."""
    from localm.plugins.coder.schedules import jobs_active
    if not jobs_active():
        return []
    from localm.plugins.lookup import plugin_api
    return [j.id for j in plugin_api("jobs", "store").JobStore().list()
            if j.by_coder and j.enabled and j.owner is None]


def _schedule_choices() -> dict:
    from localm.plugins.coder import schedule_choices
    from localm.plugins.coder.schedules import jobs_active
    return {"general": schedule_choices.general(), "folders": schedule_choices.folders(),
            "on": len(_coders_jobs_on()), "jobs": jobs_active()}


@_owner_router.get("/api/coder/schedule-choices", dependencies=[_owner_only(403, "Owner only")])
async def coder_schedule_choices(folder: str = ""):
    """Whether the coder's jobs wait: ``general`` (the setting) and ``folders`` with
    their own answer, each None when it cannot be read; ``on``: how many of the
    owner's jobs that the coder set up are on; ``jobs``: whether the Jobs plugin is.
    With *folder* also ``answer``, the one that counts for it, and ``without``, the one
    that would without its own."""
    from localm.plugins.coder import schedule_choices
    path = _local_path(folder, "folder") if folder else None
    return await _saved_session_op(lambda: {
        **_schedule_choices(), **({"answer": schedule_choices.answer(path),
            "without": schedule_choices.answer(path, own=False)} if path else {})},
        "Could not read the answers")


@_owner_router.put("/api/coder/schedule-choices", dependencies=[_owner_only(403, "Owner only")])
async def coder_schedule_choose(req: ScheduleChoiceRequest):
    """Keep a folder's own answer, or drop it."""
    from localm.plugins.coder import schedule_choices
    folder = _local_path(req.folder, "folder")

    def _choose():
        try:
            schedule_choices.choose(folder, req.choice)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return _schedule_choices()

    return await _saved_session_op(_choose, "Could not save the answer")


@_owner_router.post("/api/coder/schedule-choices/discard", dependencies=[_owner_only(403, "Owner only")])
async def coder_schedules_discard():
    """Empty the file with the folders' answers when it cannot be read."""
    def _discard():
        from localm.plugins.coder import schedule_choices
        schedule_choices.discard_unreadable()
        return _schedule_choices()

    return await _saved_session_op(_discard, "Could not discard the answers")


@_owner_router.post("/api/coder/schedule-choices/turn-off", dependencies=[_owner_only(403, "Owner only")])
async def coder_schedules_turn_off():
    """Turn off the owner's jobs that the coder set up."""
    def _turn_off():
        from localm.plugins.lookup import plugin_api
        for job_id in _coders_jobs_on():
            try:
                plugin_api("jobs", "store").JobStore().update(job_id, enabled=False)
            except KeyError:
                continue        # removed meanwhile
        return _schedule_choices()

    return await _saved_session_op(_turn_off, "Could not turn the jobs off")


# ------------------------------------------------------------------ #
#  Episodic memory (the CLI's --episodes family)                      #
# ------------------------------------------------------------------ #

def _is_owner(request: Request) -> bool:
    """Owner-only is the gate for EVERY episode operation, read or write.

    Lessons are the owner's own record of their own projects, and a restricted
    (scoped-key) session is excluded from episodic memory entirely - it neither
    recalls a lesson nor writes one - so nothing here can belong to a shared key.
    """
    is_owner, _ = _principal_from_request(request)
    return is_owner


def _episode_root(cwd: str) -> Path:
    """Validate a caller-supplied project path and return the key to file under.

    ONE helper rather than a copy per route: five near-identical guards is five
    chances for one to drift, and the one that drifts is the one that stops
    refusing UNC.

    NO is_dir() check. Lessons live under the localm data dir keyed by the
    RESOLVED project path, so a directory that has been moved or removed still
    has an entry and stays reachable here.

    That leaves resolve() as the ONLY filesystem touch on a client-supplied
    string, and resolve() is required: the CLI derives the very same key by
    resolving the same way, so the two surfaces would otherwise disagree about
    which project they are looking at. UNC and device syntax is refused
    LEXICALLY, before that call - a GET carries no CSRF check, and a UNC string
    reaching the filesystem is an SMB dial.
    """
    if not cwd.strip():
        raise HTTPException(400, "cwd is required")
    try:
        p = Path(cwd).expanduser()
    except (OSError, ValueError, RuntimeError) as e:
        raise HTTPException(400, "Invalid cwd") from e
    if _is_unc_or_device_path(str(p)):
        raise HTTPException(
            400, "'cwd' must be a local directory path, not a UNC or device path.")
    return p.resolve()


async def _episode_op(fn):
    """Run a store operation off the event loop, turning a failure into a 5xx
    that NAMES it rather than a clean-looking empty result. Every episode route
    goes through this so no operation can quietly half-happen."""
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_plugin_executor(), fn)
    except HTTPException:
        raise
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(
            500, f"Episode store operation failed: {type(e).__name__}: {e}") from e


async def _episode_change(fn):
    """``_episode_op`` for one that leaves the lessons as they were when their files
    cannot be read or written: a 503 that says so."""
    from localm.plugins.coder.episodes import NOT_WRITTEN

    def _run():
        try:
            return fn()
        except OSError as e:
            raise HTTPException(503, NOT_WRITTEN) from e

    return await _episode_op(_run)


@_safe_router.get("/api/coder/episodes")
async def coder_episodes(request: Request, cwd: str = ""):
    """The episodic-memory lessons stored for *cwd*: the CLI's ``--episodes``.

    OWNER-ONLY, for the same reason ``/api/coder/resumable`` is: these are the
    owner's own past sessions on their own projects, and a restricted (scoped-
    key) session is excluded from episodic memory entirely - it neither recalls
    a lesson nor writes one - so there is nothing here that belongs to a shared
    key. A non-owner gets an empty list and ``authorized: false`` rather than a
    403, so a client can say "owner only" instead of "none stored".

    Read-only. Forgetting, restoring and consolidating a lesson are separate CLI
    flags with their own destructive semantics and are not exposed here.

    Lessons live under the localm data dir, never inside the project, so the
    ``cwd`` here is only the KEY they are filed under; nothing in the project
    tree is read, and a directory that no longer exists still has its lessons."""
    if not _is_owner(request):
        return {"episodes": [], "cwd": None, "authorized": False}
    root = _episode_root(cwd)

    def _read():
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(root)
        return [
            {"id": e.id, "outcome": e.outcome, "lesson": e.lesson,
             "summary": e.summary, "task": e.task, "turns": e.turns,
             "ts": e.ts, "merged": e.merged, "files": list(e.files)}
            for e in store.all()
        ]

    loop = asyncio.get_running_loop()
    try:
        episodes = await loop.run_in_executor(get_plugin_executor(), _read)
    except Exception as e:                                     # noqa: BLE001
        # An unreadable store is NOT an empty one, and reporting it as empty
        # would be the exact "clean negative for a step that failed" the CLI's
        # own archive path refuses to do (see cli/_main.py's --episodes-archive).
        raise HTTPException(
            500, f"Could not read the episode store for {root}: "
                 f"{type(e).__name__}: {e}") from e
    return {"episodes": episodes, "cwd": str(root)}


@_safe_router.get("/api/coder/episodes/archive")
async def coder_episodes_archive(request: Request, cwd: str = ""):
    """Lessons this project has DROPPED and can get back: ``--episodes-archive``.

    An unreadable archive is NOT an empty one, and that difference is the whole
    point of this endpoint: the lesson you are looking for may be sitting in
    there, recoverable, while a 200 with an empty list would tell you it is gone.
    The CLI refuses that collapse by exiting non-zero; here it is a 503, because
    the condition is transient (another process holding the file) and a retry is
    the right next move.

    A non-owner gets an empty list and ``authorized: false``, as for the
    stored lessons.
    """
    if not _is_owner(request):
        return {"archived": [], "cwd": None, "authorized": False}
    root = _episode_root(cwd)

    def _read():
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(root)
        rows = store.forgotten()
        if not rows and not store.last_forgotten_ok:
            raise HTTPException(
                503, "The episode archive exists but could not be read, so this "
                     "list would be INCOMPLETE. It may be locked by another "
                     "process - try again.")
        return rows

    rows = await _episode_op(_read)
    return {"archived": rows, "cwd": str(root)}


@_owner_router.post("/api/coder/episodes/{episode_id}/forget", dependencies=[_owner_only(404, "No such episode")])
async def coder_episode_forget(episode_id: str, request: Request,
                               req: EpisodeTargetRequest):
    """Drop ONE lesson from recall: ``--forget-episode``.

    Reversible - the record is archived first - so this is a plain POST rather
    than something the UI has to frighten anyone about. When that copy cannot be
    written the lesson stays, and the answer is a 503 that says so.
    """
    root = _episode_root(req.cwd)

    def _forget():
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(root)
        if not store.forget(episode_id):
            raise HTTPException(404, f"No episode with id {episode_id}")

    await _episode_change(_forget)
    return {"forgotten": episode_id, "recoverable": True, "warning": None}


@_owner_router.post("/api/coder/episodes/{episode_id}/restore", dependencies=[_owner_only(404, "No such episode")])
async def coder_episode_restore(episode_id: str, request: Request,
                                req: EpisodeTargetRequest):
    """Put an archived lesson back into recall: ``--restore-episode``.

    Carries the CLI's caveat: the archive may not have been updated, so the
    lesson is live AND still listed as forgotten.
    """
    root = _episode_root(req.cwd)

    def _restore():
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(root)
        ep = store.restore(episode_id)
        if ep is None:
            if not store.last_forgotten_ok:
                # The archive EXISTS but could not be read, so "no such id" is a
                # claim we cannot make - the episode may well be in there.
                raise HTTPException(
                    503, "The episode archive could not be read, so this id "
                         "could not be looked up. Nothing was changed - try "
                         "again.")
            raise HTTPException(404, f"No archived episode with id {episode_id}")
        return {
            "restored": ep.id,
            "lesson": ep.lesson or ep.summary,
            "archive_updated": store.last_restore_archive_ok,
        }

    out = await _episode_change(_restore)
    notes = []
    if not out["archive_updated"]:
        notes.append("The lesson is live again, but the archive could not be "
                     "updated, so it is also still listed as forgotten.")
    out["notes"] = notes
    return out


@_owner_router.delete("/api/coder/episodes", dependencies=[_owner_only(403, "Owner only")])
async def coder_episodes_clear(request: Request, req: EpisodeTargetRequest):
    """Erase ALL episodic memory for a project, archive and unfinished lessons included:
    ``--forget-episodes``.

    NOT reversible, and the archive goes too: "cleared episodic memory" while the
    lesson text still sat in a sidecar would be a privacy claim that is not true.
    The counts are read BEFORE the erase so the response can
    say what was actually destroyed - afterwards there is nothing left to count.
    """
    root = _episode_root(req.cwd)

    def _clear():
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(root)
        live = len(store.all())
        archived = len(store.forgotten())
        store.clear()
        # Read back rather than trusting the unlink. This is the one episode
        # operation with no undo: a partial erase leaves lesson text on disk
        # under a privacy promise that was not kept, so it is never reported
        # as success.
        after = EpisodeStore(root)
        remaining = len(after.all()) + len(after.forgotten())
        if not after.last_forgotten_ok:
            raise HTTPException(
                500, "Erase could not be confirmed: the episode archive could not "
                     "be read, so this is NOT reported as cleared.")
        if remaining:
            raise HTTPException(
                500, f"Erase did not fully complete: {remaining} record(s) "
                     "remain, so this is NOT reported as cleared.")
        return {"erased": live, "erased_archived": archived}

    return await _episode_op(_clear)


@_owner_router.post("/api/coder/episodes/consolidate", dependencies=[_owner_only(403, "Owner only")])
async def coder_episodes_consolidate(request: Request, req: ConsolidateRequest):
    """Ask the model to merge related lessons into one: ``--consolidate-episodes``.

    OPT-IN and manual only, never automatic - a local model rewriting stored
    memory is exactly where one bad merge poisons every future run. Every input
    is archived, so a merge it gets wrong is reversible with restore.

    Reports what it DID (groups, merged, replaced, archived, skipped) rather than
    mutating silently, and a group whose merge came back unusable is counted as
    skipped and left alone.
    """
    root = _episode_root(req.cwd)
    self_url = getattr(request.app.state, "self_url", None)
    active_model = getattr(request.app.state, "active_model", None)
    instance_token = getattr(request.app.state, "instance_token", None)
    if not self_url or active_model is None:
        raise HTTPException(503, "Consolidation needs the localm GUI server "
                                 "(run `localm gui`).")

    def _consolidate():
        from localm.auth import resolve_bearer_token
        from localm.plugins.coder.backends.http import HTTPBackend
        from localm.plugins.coder.episodes import EpisodeStore, consolidate
        from localm.textnorm import strip_think
        # Pinned to this localm. This HTTPBackend does NOT follow a session's
        # backend selection, unlike the one in create_session.
        # The session ESTIMATE route builds no backend at all - it calls
        # session.run_estimate and therefore already uses the session's own
        # backend, selection included.
        from localm.audit import effective_mode
        backend = HTTPBackend(
            self_url,
            model=req.model or active_model(),
            api_key=resolve_bearer_token(instance_token) or "localm",
            localm_server=True,
        )
        backend.session_mode = effective_mode("coder", cwd=req.cwd).value

        def _complete(prompt: str) -> str:
            return strip_think(
                backend.chat([{"role": "user", "content": prompt}],
                             max_tokens=1024) or "")

        return consolidate(EpisodeStore(root), complete=_complete)

    return await _episode_change(_consolidate)


class HooksTrustRequest(BaseModel):
    """Trust the tool hooks and MCP servers of one project: its folder and the
    digest of what the user was shown, from GET /api/coder/hooks."""
    cwd: str
    digest: str


async def _hooks_op(fn):
    """Run a hooks operation off the event loop; a failure becomes a 5xx that
    names it."""
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_plugin_executor(), fn)
    except HTTPException:
        raise
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(
            500, f"Tool hooks operation failed: {type(e).__name__}: {e}") from e


def _load_hooks(root: Path):
    """The ToolHooks for *root*, or None. An unreadable project config is a 422."""
    from localm.plugins.coder.hooks import ToolHooks
    from localm.plugins.coder.project_config import ProjectConfigUnreadable
    try:
        return ToolHooks.load(root)
    except ProjectConfigUnreadable as e:
        raise HTTPException(422, f"Project config could not be read: {e}") from e


def _unrestricted_coder(request: Request) -> bool:
    """True for a caller whose coder sessions are unrestricted (the owner, or a
    key holding coder:full)."""
    from localm import scopes as _S
    from localm.inference.http_server import caller_grants as _caller_grants
    return bool(_caller_grants(request, _S.CODER_FULL))


@_safe_router.get("/api/coder/languages")
async def coder_languages(request: Request, cwd: str = ""):
    """What the coder detects for the project at *cwd* and what is installed,
    for the setup form's language field.

    ``detected``: ``[{"name", "version", "label", "source", "files", "toolchain"}]``, primary first,
    for the folder itself (``files``: ``ProjectLanguage.files``; ``toolchain``: whether its program can be named). ``parts``: ``[{"folder", "detected": [...]}]``,
    the project's folders with build files of their own, each with what was
    detected there (the same entries).
    ``installed``: the Pythons on this machine ``[{"language", "version",
    "path", "origin"}]``. ``suggestions``: ``name@version`` values built from
    both. ``project``: the turn limit and sampling the project sets
    (demands.Demands.values). ``missing_python``: the project's Python version when none of it is
    installed (else null) and ``install_allowed`` whether localm may download
    one now. ``notes``: what a session would warn about. A caller whose
    sessions are restricted gets ``{"authorized": false}``."""
    if not _unrestricted_coder(request):
        return {"authorized": False}
    root = _episode_root(cwd)
    if not root.is_dir():
        raise HTTPException(400, f"Not a directory: {cwd}")

    def _read():
        from localm.plugins.coder.demands import project_demands, unreadable
        from localm.plugins.coder.project_config import ProjectConfigUnreadable
        from localm.plugins.coder.toolchains import (
            ToolchainError, installed_pythons, missing_python, python_install_refusal,
            session_context, takes_toolchain)
        notes: list[str] = []
        project: dict = {}
        try:
            project = project_demands(root).values
            ctx = session_context(root)
            notes.extend(ctx.notes)
        except (ValueError, ToolchainError, ProjectConfigUnreadable) as e:
            from localm.plugins.coder.toolchains import resolve_context
            ctx = resolve_context(root)
            notes.append(unreadable(e) if isinstance(e, ProjectConfigUnreadable) else f"Language settings: {e}")
        from localm.plugins.coder.langdetect import detect_languages, find_subprojects

        def _entries(langs):
            return [{"name": lang.name, "version": lang.version, "label": lang.label(),
                     "source": lang.source, "files": lang.files, "toolchain": takes_toolchain(lang.name)} for lang in langs]

        detected = _entries(detect_languages(root))
        parts = [{"folder": folder, "detected": _entries(detect_languages(root / folder))}
                 for folder in find_subprojects(root)]
        pythons = [{"language": "python", "version": tool.version, "path": tool.path,
                    "origin": tool.origin} for tool in installed_pythons(exclude=root)]
        suggestions: list[str] = []
        for entry in detected + [e for part in parts for e in part["detected"]]:
            value = f"{entry['name']}@{entry['version']}" if entry["version"] else entry["name"]
            if value not in suggestions:
                suggestions.append(value)
        for tool in pythons:
            short = ".".join(tool["version"].split(".")[:2])
            if f"python@{short}" not in suggestions:
                suggestions.append(f"python@{short}")
        missing = missing_python(ctx)
        return {"authorized": True, "cwd": str(root), "detected": detected, "parts": parts,
                "installed": pythons, "suggestions": suggestions,
                "missing_python": missing,
                "install_allowed": bool(missing) and python_install_refusal() is None,
                "notes": notes, "project": project}

    return await _hooks_op(
        lambda: _in_callers_environment(request, _read))


class ToolchainProbeRequest(BaseModel):
    language: str
    path: str


@_safe_router.post("/api/coder/languages/probe")
async def coder_toolchain_probe(req: ToolchainProbeRequest, request: Request):
    """The version the interpreter or compiler at *path* reports for
    *language*: ``{"language", "path", "version"}``; 400 with the reason when
    it cannot be used (missing, does not run, another language). Runs the
    program, so only for a caller whose sessions are unrestricted (403)."""
    if not _unrestricted_coder(request):
        raise HTTPException(403, "Only an unrestricted coder session can set a toolchain.")
    if _is_unc_or_device_path(req.path):
        raise HTTPException(400, "The path must be a local file, not a UNC or device path.")

    def _probe():
        from localm.plugins.coder.toolchains import (ToolchainError, parse_toolchain_spec,
                                                     probe_version)
        try:
            _folder, language, path = parse_toolchain_spec(f"{req.language}={req.path}")
            version = probe_version(language, path)
        except (ValueError, ToolchainError) as e:
            raise HTTPException(400, str(e)) from e
        return {"language": language, "path": path, "version": version}

    return await _hooks_op(
        lambda: _in_callers_environment(request, _probe))


class PythonInstallRequest(BaseModel):
    version: str


@_owner_router.post("/api/coder/languages/install-python",
                    dependencies=[_owner_only(403, "Owner only")])
async def coder_install_python(req: PythonInstallRequest, request: Request):
    """Install CPython *version* (``3.11``) with uv into localm's home folder,
    on the user's request from the setup form: ``{"version", "path"}``; 400
    with the reason when it was not installed (the network setting, no uv, a
    uv error)."""
    def _install():
        from localm.plugins.coder.toolchains import ToolchainError, install_python
        try:
            tool = install_python(req.version.strip())
        except ToolchainError as e:
            raise HTTPException(400, str(e)) from e
        return {"version": tool.version, "path": tool.path}

    return await _hooks_op(
        lambda: _in_callers_environment(request, _install))


@_safe_router.get("/api/coder/hooks")
async def coder_hooks(request: Request, cwd: str = ""):
    """The tool hooks and MCP servers the project config nearest *cwd*
    declares, and whether they are trusted: the web form of the REPL's
    ``/hooks``.

    Owner-only: trusting them lets them run commands on this machine. A
    non-owner gets ``configured: false`` and ``authorized: false`` and
    nothing else. ``digest`` is what
    POST /api/coder/hooks/trust must echo back. ``mcp_servers`` lists each
    server as ``{"name", "argv", "env", "trusted_calls", "line"}``, where
    ``line`` is the one-line description the REPL shows. ``project`` lists
    the other settings and files the trust covers (auto_approve, verify, model,
    a widening mode, .localcoder/system.md, memory.md, skills), one display
    line each. ``own`` lists the items asked about by themselves (hook_trust.own_items) in
    use, ``waiting`` the others; ``rest``: ``trusted`` is about anything else. ``includes`` lists
    the kept answers about shares that C and C++ includes name, each as ``{"share", "read"}``. Each hook's
    ``matcher``, ``command`` and ``error`` come escaped by
    ``hooks.display_safe`` (non-ASCII as ``\\uXXXX``)."""
    if not _is_owner(request):
        return {"configured": False, "cwd": None, "authorized": False}
    root = _episode_root(cwd)

    def _read():
        from localm.plugins.coder.data_guard import near_path
        from localm.plugins.coder.hook_trust import include_answers
        from localm.plugins.coder.hooks import display_safe
        from localm.plugins.coder.mcp import mcp_argv
        hooks = _load_hooks(root)
        includes = [{"share": display_safe(share), "read": read}
                    for share, read in sorted(include_answers(root).items())]
        if hooks is None or not (hooks.needs_trust() or hooks.own):
            return {"configured": bool(includes), "cwd": str(root), "rest": False,
                    "includes": includes, "warnings": list(hooks.warnings) if hooks else []}
        return {
            "configured": True, "cwd": str(root), "includes": includes,
            "config_path": str(hooks.config_path) if near_path(hooks.config_path).is_file() else "",
            "project": [display_safe(line) for line in hooks.describe_project()],
            "own": hooks.describe_own(False), "waiting": hooks.describe_own(True),
            "rest": hooks.needs_trust(),
            "trusted": hooks.trusted, "digest": hooks.shown_digest(),
            "warnings": list(hooks.warnings),
            "hooks": [
                {"event": s.event, "index": s.index, "label": s.label,
                 "matcher": display_safe(s.matcher),
                 "command": display_safe(s.command_text(None)),
                 "timeout": s.timeout,
                 "error": None if s.error is None else display_safe(s.error)}
                for s in (*hooks.pre, *hooks.post)
            ],
            "mcp_servers": [
                {"name": str(name),
                 "argv": mcp_argv(spec),
                 "env": ({str(k): str(v) for k, v in spec["env"].items()}
                         if isinstance(spec.get("env"), dict) else {}),
                 "trusted_calls": bool(spec.get("trusted", False)),
                 "line": line}
                for (name, spec), line in zip(hooks.mcp_servers.items(),
                                              hooks.describe_mcp(trust_note=False), strict=True)
            ],
        }

    return await _hooks_op(_read)


@_owner_router.post("/api/coder/hooks/trust", dependencies=[_owner_only(404, "No tool hooks")])
async def coder_hooks_trust(request: Request, req: HooksTrustRequest):
    """Trust and remember the project's tool hooks and MCP servers: the web
    form of ``--trust-hooks`` / ``/hooks trust``.

    409 when they no longer match ``digest`` (they changed after they were
    shown), so only what the user saw is trusted. A running session whose
    hooks were untrusted picks the trust up at its next matching call, and
    starts MCP servers it held back when its next task starts."""
    root = _episode_root(req.cwd)

    def _trust():
        from localm.plugins.coder.hook_trust import TrustStoreUnreadable
        hooks = _load_hooks(root)
        if hooks is None or not (hooks.needs_trust() or hooks.own):
            raise HTTPException(
                404, "No tool hooks or MCP servers are configured for this project.")
        if req.digest != hooks.shown_digest():
            raise HTTPException(
                409, "The tool hooks or MCP servers changed since they were shown. "
                     "Review them again before trusting them.")
        try:
            hooks.remember_trust()
        except TrustStoreUnreadable as e:
            raise HTTPException(500, f"The hook trust record could not be read: {e}") from e
        return {"trusted": True, "digest": hooks.shown_digest()}

    return await _hooks_op(_trust)


@_owner_router.post("/api/coder/hooks/forget", dependencies=[_owner_only(404, "No tool hooks")])
async def coder_hooks_forget(request: Request, req: EpisodeTargetRequest):
    """Withdraw the remembered trust for the project's tool hooks and MCP
    servers: the web form of ``/hooks forget``. Running sessions that trusted
    the hooks through the store stop them at their next matching tool call;
    MCP servers already started keep running until their session ends, and
    later sessions start none."""
    root = _episode_root(req.cwd)

    def _forget():
        from localm.plugins.coder.hook_trust import (
            TrustStoreUnreadable, clear_session_decision, forget_trust, include_answers,
            notes_link_target, project_folder, trust_path)
        from localm.plugins.coder.data_guard import far_links, near_path
        from localm.plugins.coder.project_config import find_project_config
        config = find_project_config(root)
        if (config is None and not near_path(project_folder(root)).is_dir()
                and notes_link_target(root) is None and not far_links(str(root))
                and not include_answers(root)):
            raise HTTPException(404, "No project config found for this folder.")
        path = trust_path(root)
        try:
            clear_session_decision(path)
            # The answer about links to another computer has a record of its own.
            return {"forgotten": any([forget_trust(path),
                                      forget_trust(project_folder(root) / "config.toml")])}
        except TrustStoreUnreadable as e:
            raise HTTPException(500, f"The hook trust record could not be read: {e}") from e

    return await _hooks_op(_forget)


# ------------------------------------------------------------------ #
#  Background jobs of this server (jobctl)                            #
# ------------------------------------------------------------------ #
# Every route takes the permission that runs shell commands in the coder: the
# owner, or a key with coder:full. A non-owner caller sees and acts on only
# the jobs it started and the jobs of its own sessions. The environment a
# start carries is never logged.

class StartJobRequest(BaseModel):
    argv: list[str] | str
    cwd: str
    env: dict[str, str] | None = None
    owner: str = Field(..., min_length=1, max_length=128)
    run_label: str | None = Field(None, max_length=200)
    label: str | None = Field(None, max_length=8000)
    disposition: Literal["with_run", "keep"] = "with_run"
    # The user approved this exact command (config.approved_coder_command).
    # Counts only from the owner.
    approved: bool = False


class JobDispositionRequest(BaseModel):
    disposition: Literal["with_run", "keep"]
    # How far the answer reaches: this job, the rest of the session that holds
    # the job (its later jobs), or every later job in the job's project.
    scope: Literal["job", "session", "project"] = "job"


class JobStopRequest(BaseModel):
    scope: Literal["job", "session", "project"] = "job"


class ReleaseJobsRequest(BaseModel):
    owner: str = Field(..., min_length=1, max_length=128)


def _require_coder_full(request: Request) -> None:
    from localm import scopes as _S
    from localm.inference.http_server import caller_grants
    if not caller_grants(request, _S.CODER_FULL):
        raise HTTPException(403, "Background jobs need the owner key or a key "
                                 "with coder:full.")


_jobs_router = APIRouter(dependencies=[Depends(_require_coder_full)])


def _job_viewer(request: Request) -> dict:
    """``principal`` and ``owners`` for jobctl.visible: the owner sees every
    job; a scoped caller its own and its sessions' jobs."""
    from localm.plugins.coder import jobctl
    is_owner, principal = _principal_from_request(request)
    if is_owner:
        return {"principal": jobctl.ANY, "owners": None}
    mgr = getattr(request.app.state, "coder_sessions", None)
    owners = set()
    for s in (mgr.snapshot() if mgr is not None else ()):
        if s.principal == principal:
            owner = getattr(s.agent, "job_owner", None)
            if owner:
                owners.add(owner)
    return {"principal": principal, "owners": owners}


def _visible_job(request: Request, job_id: str):
    from localm.plugins.coder import jobctl
    job = jobctl.get(job_id)
    if job is None or job.kind != "shell" or not jobctl.visible(job, **_job_viewer(request)):
        raise HTTPException(404, f"No such job: {job_id}")
    return job


@_jobs_router.post("/api/coder/jobs")
async def coder_job_start(req: StartJobRequest, request: Request):
    """Start a background shell job owned by the run *owner*. When that run
    already runs the same command in the same folder, the running job is
    returned with ``duplicate: true`` and nothing starts."""
    from fastapi.concurrency import run_in_threadpool

    from localm import auth
    from localm.config import approved_coder_command
    from localm.plugins.coder import jobctl
    from localm.plugins.coder.background import JobCapacityError
    is_owner, principal, key_hash = await run_in_threadpool(_caller_identity, request)
    key_cuts = await run_in_threadpool(auth.cuts_at_start, key_hash)
    if not req.argv or (isinstance(req.argv, list) and not all(req.argv)):
        raise HTTPException(400, "argv must name a command")
    cwd = Path(req.cwd)
    if not cwd.is_absolute() or _is_unc_or_device_path(req.cwd):
        raise HTTPException(400, "cwd must be an absolute local folder")

    def _launch(*args, **kwargs):
        with approved_coder_command(is_owner and req.approved):
            return jobctl.launch(*args, **kwargs)

    try:
        job, how = await run_in_threadpool(
            _in_callers_environment, request,
            _launch, req.argv, cwd, owner=req.owner, run_label=req.run_label,
            env=req.env, principal=principal, key_hash=key_hash, key_cuts=key_cuts,
            label=req.label, disposition=req.disposition)
    except JobCapacityError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except OSError as e:
        raise HTTPException(400, f"Could not start the job: {e}") from e
    return {**jobctl.describe(job), **how}


@_jobs_router.get("/api/coder/jobs")
async def coder_jobs_list(request: Request, owner: str | None = None):
    from localm.plugins.coder import jobctl
    jobs = jobctl.list_jobs(**_job_viewer(request),
                            owner=jobctl.ANY if owner is None else owner)
    return {"jobs": jobs}


@_jobs_router.delete("/api/coder/jobs")
async def coder_jobs_clear(request: Request):
    """Take the jobs that have ended out of the list (the caller's own, for a
    non-owner key). Running jobs stay."""
    from localm.plugins.coder import jobctl
    return {"cleared": jobctl.clear_finished(**_job_viewer(request))}


@_jobs_router.get("/api/coder/jobs/lease")
async def coder_jobs_lease(request: Request, owner: str):
    """Hold the run *owner* open. The stream sends a keepalive every
    _KEEPALIVE_S seconds; once the last stream of *owner* closes and none
    opens within jobctl.LEASE_GRACE_S seconds, its jobs that are not kept
    stop."""
    from localm.plugins.coder import jobctl
    if not owner or len(owner) > 128:
        raise HTTPException(400, "owner is required")
    viewer = _job_viewer(request)

    async def _stream():
        jobctl.leases.opened(owner, viewer["principal"])
        try:
            yield f"data: {json.dumps({'type': 'lease', 'owner': owner})}\n\n"
            quiet = 0.0
            while True:
                if await request.is_disconnected():
                    return
                await asyncio.sleep(_LEASE_POLL_S)
                quiet += _LEASE_POLL_S
                if quiet >= _KEEPALIVE_S:
                    quiet = 0.0
                    yield ": keepalive\n\n"
        finally:
            jobctl.leases.closed(owner, viewer["principal"])

    return StreamingResponse(_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@_jobs_router.post("/api/coder/jobs/release")
async def coder_jobs_release(req: ReleaseJobsRequest, request: Request):
    """The run *owner* ended: stop its jobs that are not kept."""
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.coder import jobctl
    viewer = _job_viewer(request)
    principal = viewer["principal"]
    if principal is not jobctl.ANY and req.owner in (viewer["owners"] or ()):
        principal = jobctl.ANY

    def _release():
        return jobctl.release(req.owner, principal=principal)

    try:
        stopped = await run_in_threadpool_bounded(_release, timeout=120.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Stopping the jobs timed out: {e}") from e
    return {"stopped": [{"id": i, "outcome": o} for i, o in stopped]}


@_jobs_router.get("/api/coder/jobs/{job_id}")
async def coder_job_get(job_id: str, request: Request, output_chars: int = 0):
    """One job. Its ports are sampled now, for at most _PORT_SAMPLE_TIMEOUT_S
    seconds; past that the record carries the last sample's ports and
    ``ports_stale: true``."""
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.coder import jobctl
    job = _visible_job(request, job_id)
    stale = False
    if job.active:
        try:
            await run_in_threadpool_bounded(jobctl.ports, job,
                                            timeout=_PORT_SAMPLE_TIMEOUT_S)
        except ThreadCallTimeout:
            stale = True
    return {**jobctl.describe(job, output_chars=max(0, output_chars)),
            "ports_stale": stale}


def _session_of_job(job):
    """The live GUI session whose agent started *job*, or None."""
    from localm.plugins.coder import sessions as _sessions_mod
    owner = getattr(job, "owner", None)
    if not owner:
        return None
    with _sessions_mod._live_managers_lock:
        managers = list(_sessions_mod._live_managers)
    for manager in managers:
        for session in manager.snapshot():
            if getattr(session.agent, "job_owner", None) == owner:
                return session
    return None


def _remember_answer(job, setting: str, scope: str) -> dict:
    """Remember the user's answer (*setting* ``keep`` or ``stop``) beyond *job*
    for *scope*, and close the job's card. Returns ``{"scope", "remembered",
    "note"}``; *note* says why an answer could not be remembered (no live
    session holds the job, or the project's store could not be written)."""
    from localm.plugins.coder import jobs_run
    session = _session_of_job(job)
    if session is not None:
        session.job_card_answered(job.id)
    out: dict = {"scope": scope, "remembered": False, "note": ""}
    if scope == "job":
        return out
    if scope == "session" and session is None:
        out["note"] = ("No live coder session holds this job, so the answer was "
                       "not remembered.")
        return out
    out["remembered"], words = jobs_run.remember(
        session.agent if session is not None else None,
        getattr(job, "cwd", None), setting, scope)
    out["note"] = "" if out["remembered"] else words.strip()
    return out


def _tell_session(job, line: str) -> None:
    """Tell the model, at its next turn, what the user answered about *job*."""
    session = _session_of_job(job)
    if session is not None:
        session.agent.__dict__.setdefault("_job_answer_notes", []).append(line)
        session.agent.__dict__.setdefault("_jobs_asked", set()).add(job.id)


@_jobs_router.post("/api/coder/jobs/{job_id}/disposition")
async def coder_job_disposition(job_id: str, req: JobDispositionRequest,
                                request: Request):
    from localm.plugins.coder import jobctl
    job = _visible_job(request, job_id)
    try:
        jobctl.set_disposition(job.id, req.disposition)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    setting = "keep" if req.disposition == "keep" else "stop"
    remembered = _remember_answer(job, setting, req.scope)
    if req.disposition == "keep":
        from localm.plugins.coder.tools.shell import kept_stop_hint
        line = f"{job.id} kept running; {kept_stop_hint(job.id)}."
    else:
        line = f"{job.id} stops when this run ends."
    if remembered["remembered"]:
        line += f" From now on this {req.scope} {_REMEMBERED_WORDS[setting]}."
    _tell_session(job, line)
    return {**jobctl.describe(job), "answer": remembered}


_REMEMBERED_WORDS = {
    "keep": "keeps its background jobs running until the localm server stops",
    "stop": "stops its background jobs with the run",
}


@_jobs_router.post("/api/coder/jobs/{job_id}/stop")
async def coder_job_stop(job_id: str, request: Request,
                         req: Optional[JobStopRequest] = None):
    from localm.inference._threadpool_timeout import (
        ThreadCallTimeout, run_in_threadpool_bounded,
    )
    from localm.plugins.coder import jobctl
    job = _visible_job(request, job_id)
    try:
        outcome = await run_in_threadpool_bounded(jobctl.stop, job, timeout=30.0)
    except ThreadCallTimeout as e:
        raise HTTPException(504, f"Stopping the job timed out: {e}") from e
    remembered = _remember_answer(job, "stop", req.scope if req else "job")
    line = f"{job.id} stopped by the user: {outcome}."
    if remembered["remembered"]:
        line += f" From now on this {remembered['scope']} {_REMEMBERED_WORDS['stop']}."
    _tell_session(job, line)
    return {**jobctl.describe(job), "outcome": outcome, "answer": remembered}


def _stamp_session_key(job) -> None:
    """Submit listener: a job the agent of a live GUI session started carries
    the keystore key that session was opened with (``session.key_hash``), so
    the key's revoke or expiry stops it also after the session closed."""
    owner = getattr(job, "owner", None)
    if not owner or getattr(job, "key_hash", None):
        return
    from localm.plugins.coder import jobctl
    from localm.plugins.coder import sessions as _sessions_mod
    with _sessions_mod._live_managers_lock:
        managers = list(_sessions_mod._live_managers)
    for manager in managers:
        for session in manager.snapshot():
            if (getattr(session.agent, "job_owner", None) == owner
                    and getattr(session, "key_hash", None)):
                job.key_hash, job.key_cuts = session.key_hash, getattr(session, "key_cuts", None)
                jobctl.key_watch.ensure()
                return


def _end_jobs_of_revoked_key(key_hash) -> None:
    """Revoke listener: stop every background job the revoked key started
    through the jobs route, kept ones too."""
    from localm.plugins.coder import jobctl
    jobctl.log_stopped(jobctl.end_key_jobs(key_hash), "its key was revoked")


def _push_job_port(job, event: dict) -> None:
    """Send a job_port event to the live GUI session that owns *job*. A job
    that opens a port is decided by the session's or the project's remembered
    choice when there is one (``keep`` keeps it; the event says so in
    ``decided`` and ``level``); otherwise its card waits for an answer and
    holds the session open meanwhile."""
    from localm.debuglog import logger
    from localm.plugins.coder import jobctl
    from localm.plugins.coder.job_choices import choice_for
    session = _session_of_job(job)
    if session is None:
        return
    event = dict(event)
    if event.get("open"):
        try:
            choice, level = choice_for(
                getattr(job, "cwd", None) or session.agent.cwd,
                getattr(session.agent, "job_choice", None))
        except Exception:                                   # noqa: BLE001
            logger.warning("coder: the remembered choice for job %s could not be "
                           "read; its card asks", job.id, exc_info=True)
            choice, level = "ask", "setting"
        if choice == "keep" and getattr(job, "disposition", "") != "keep":
            try:
                jobctl.set_disposition(job.id, "keep")
            except Exception:                               # noqa: BLE001
                logger.warning("coder: job %s could not be kept by the %s choice",
                               job.id, level, exc_info=True)
                choice = "ask"
        if choice == "ask" and getattr(job, "disposition", "") != "keep":
            session.hold_for_job_card(job.id)
        event["decided"] = None if choice == "ask" else choice
        event["level"] = level
    session._push(event)


def _push_job_changed(job) -> None:
    """Tell the live GUI session that owns the shell job *job* that it ended or
    was kept or let go, so its line reads the job again."""
    session = _session_of_job(job) if job.kind == "shell" else None
    if session is not None:
        session._push({"type": "job_changed", "job_id": job.id, "state": job.state,
                       "left": job.left})


def _follow_model_rename(old_name: str, new_name: str) -> None:
    from localm.plugins.coder.sessions import follow_model_rename
    follow_model_rename(old_name, new_name)


@_owner_router.get("/api/coder/model-suggestions/{setting}",
                   dependencies=[_owner_only(403, "Owner only")])
async def model_suggestions(setting: str, request: Request):
    """The model ids the Settings box of *setting* offers."""
    from fastapi.concurrency import run_in_threadpool

    from localm.plugins.coder import model_settings
    return await run_in_threadpool(_in_callers_environment, request,
                                   model_settings.suggestions, setting)


_router = APIRouter()
_router.include_router(_safe_router)
_router.include_router(_session_router)
_router.include_router(_owner_router)
_router.include_router(_jobs_router)


def register(host) -> None:
    host.mount_router(_router)
    from localm.plugins.coder import model_settings
    model_settings.register()
    from localm import model_ids
    model_ids.add_rename_listener(_follow_model_rename)
    from localm.plugins.coder import background as _bg
    from localm.plugins.coder import ports as _ports
    _bg.add_submit_listener(_stamp_session_key)
    _bg.add_submit_listener(_ports.watch)
    _bg.add_change_listener(_push_job_changed)
    from localm import auth as _auth
    _auth.add_revoke_listener(_end_jobs_of_revoked_key)
    _ports.add_listener(_push_job_port)


def unregister() -> None:
    """End every live coder session, so none keeps running once the plugin's
    routes (stop included) are gone. Runs on every unload: disable, uninstall
    and a refresh to a new plugin version."""
    from localm.plugins.coder import background as _bg
    from localm.plugins.coder import model_settings
    from localm.plugins.coder import ports as _ports
    model_settings.unregister()
    _bg.remove_submit_listener(_ports.watch)
    _bg.remove_change_listener(_push_job_changed)
    _bg.remove_submit_listener(_stamp_session_key)
    from localm import auth as _auth
    _auth.remove_revoke_listener(_end_jobs_of_revoked_key)
    _ports.remove_listener(_push_job_port)
    from localm.plugins.coder.sessions import stop_all_live_sessions
    stop_all_live_sessions()
