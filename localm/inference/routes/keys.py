# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scoped API key routes (auth.json): list, create, revoke."""

from __future__ import annotations

import threading
import time

from fastapi import Depends, FastAPI, HTTPException, Request, Response

import localm.inference.http_server as _hs
from localm import scopes
from localm.bindhost import is_loopback_host as _is_loopback
from localm.memory import entries_of_key
from localm.rag.collection_lock import CollectionLockedError

#: Held across the last-key check and the revoke of one DELETE /v1/keys/{id}.
_REVOKE_LOCK = threading.Lock()

#: Seconds DELETE /v1/keys/{id} waits for the key's cancelled jobs to end.
_JOB_END_WAIT_S = 2.0


def _plugin_scopes(mgr) -> set:
    """The scopes of the installed plugins; empty when they could not be read."""
    if mgr is not None:
        try:
            return mgr.installed_scopes()
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.warning("could not read the installed plugins' scopes: %s", e,
                         exc_info=True)
    return set()


def _memory_word(body: dict) -> str:
    """"own" or "owner", whose chat memory *body* gives the key; HTTPException 400 for
    anything else."""
    word = body.get("memory", "own")
    if word not in ("own", "owner"):
        raise HTTPException(400, "'memory' must be 'own' or 'owner'")
    return word


def _change_of(body: dict) -> dict:
    """The arguments of ``auth.change_key`` that *body* asks for; HTTPException 400 for
    anything else."""
    wanted: dict = {}
    name, held = body.get("name"), body.get("scopes")
    if "name" in body:
        if not isinstance(name, str):
            raise HTTPException(400, "'name' must be a text")
        wanted["name"] = name
    if "memory" in body:
        wanted["memory"] = _memory_word(body)
    if "fs_access" in body:
        if body["fs_access"] not in ("none", "host"):
            raise HTTPException(400, "'fs_access' must be 'none' or 'host'")
        wanted["fs_access"] = body["fs_access"]
    if "rag_roots" in body:
        roots = body["rag_roots"]
        if not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
            raise HTTPException(400, "'rag_roots' must be a list of folder paths")
        wanted["rag_roots"] = roots
        if "rag_roots_before" in body:
            before = body["rag_roots_before"]
            if not isinstance(before, list) or not all(isinstance(r, str) for r in before):
                raise HTTPException(400, "'rag_roots_before' must be a list of folder paths")
            wanted["rag_roots_before"] = before
    if "owner_provider_keys" in body:
        if not isinstance(body["owner_provider_keys"], bool):
            raise HTTPException(400, "'owner_provider_keys' must be true or false")
        wanted["owner_provider_keys"] = body["owner_provider_keys"]
    if "scopes" in body:
        if not isinstance(held, list) or not all(isinstance(s, str) for s in held):
            raise HTTPException(400, "'scopes' must be a list of scope strings")
        wanted["scopes"] = held
        before = body.get("scopes_before")
        if "scopes_before" in body:
            if not isinstance(before, list) or not all(isinstance(s, str) for s in before):
                raise HTTPException(400, "'scopes_before' must be a list of scope strings")
            wanted["scopes_before"] = before
    if "expires" in body and body["expires"] is None:
        wanted["expires"] = None
    elif "expires_in" in body and type(body["expires_in"]) in (int, float):
        try:
            wanted["expires"] = time.time() + body["expires_in"]
        except OverflowError as e:
            raise HTTPException(400, "'expires_in' is too large") from e
    if not body or len(wanted) != len(body):
        raise HTTPException(400, 'The body must be {"chat": true} or {"chat": false}, or hold '
                                 "'name', 'scopes', 'memory', 'fs_access', 'rag_roots', "
                                 "'owner_provider_keys', and 'expires_in' or \"expires\": null")
    return wanted


def register(app: FastAPI, ctx) -> None:
    require_scope = _hs.require_scope

    @app.get("/v1/keys", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def list_keys_ep(request: Request):
        from localm.auth import list_keys, owner_key_downgrade_warning
        from localm.config import load_config
        # is_owner lets the GUI hide owner-only (privileged) scope choices from a
        # mere keys:admin device; presets ride along so a keys:admin key WITHOUT
        # config:read can still see the quick-select bundles.
        is_owner = _hs.caller_is_admin_key(request)
        presets = load_config().get("key_presets", [])
        # Not owner-gated. In open mode caller is None and an is_owner gate
        # would hide this in exactly the case it matters. In protected mode via
        # a scoped keystore, a non-owner keys:admin caller can also reach this
        # field - the same exposure list_keys() already gives that caller class
        # on this same route, unconditionally.
        warning = owner_key_downgrade_warning()
        if warning is not None:
            warning = _hs.path_formatter(request)(warning)
        return {"keys": list_keys(), "is_owner": is_owner, "presets": presets,
                "may_grant_owner_keys": is_owner and _hs.caller_may_use_owner_keys(request),
                "owner_key_warning": warning}

    @app.post("/v1/keys", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def create_key_ep(request: Request, response: Response, body: dict):
        from localm import auth
        from localm.auth import create_key
        from localm.config import ConfigLockTimeout, ConfigUnreadable
        from localm.jobmanager import JobManager
        # Capture BEFORE minting: True only when this is the very first key on an
        # otherwise-keyless install (the open -> protected transition).
        was_open = not auth.any_key_configured()
        if not isinstance(body.get("name") or "", str):
            raise HTTPException(400, "'name' must be a text")
        scope_list = body.get("scopes", [])
        if not isinstance(scope_list, list):
            raise HTTPException(400, "'scopes' must be a list of scope strings")
        # Prefer a server-computed deadline from a relative TTL (expires_in seconds)
        # so a key's lifetime never depends on the client's clock; fall back to an
        # absolute epoch (expires) for raw API clients that want a specific deadline.
        expires = body.get("expires")
        expires_in = body.get("expires_in")
        if expires_in is not None:
            try:
                expires = time.time() + float(expires_in)
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, "'expires_in' must be seconds (a number)") from exc
        elif expires is not None:
            try:
                expires = float(expires)
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, "'expires' must be an epoch number or null") from exc
        # Only an owner/ADMIN caller may grant privileged scopes. In open mode
        # privileged grants are refused.
        is_owner = _hs.caller_is_admin_key(request)
        # The same owner-only gate covers host-filesystem reach, refused rather
        # than silently downgraded to "none".
        fs_access = auth.norm_fs_access(body.get("fs_access"))
        if fs_access != "none" and not is_owner:
            raise HTTPException(
                403,
                f"Refusing to grant fs_access={fs_access!r}: only the owner key "
                "may grant a new key host-filesystem reach."
            )
        # The same owner-only gate covers RAG-indexing reach: a key-scoped
        # rag_roots list REPLACES the whitelist rather than narrowing it
        # (rag/store.py's confine_index_path). Refused rather than silently
        # downgraded to unrestricted.
        rag_roots_in = body.get("rag_roots")
        if rag_roots_in is not None and not isinstance(rag_roots_in, list):
            raise HTTPException(400, "'rag_roots' must be a list of folder paths")
        rag_roots = auth.norm_rag_roots(rag_roots_in)
        if rag_roots and not is_owner:
            raise HTTPException(
                403,
                "Refusing to set rag_roots: only the owner key may confine a "
                "new key's RAG-indexing reach to specific folders."
            )
        # The owner's Claude and OpenAI keys: the owner grants them, and so does
        # an admin key that has them itself.
        owner_keys = body.get("owner_provider_keys", False)
        if not isinstance(owner_keys, bool):
            raise HTTPException(400, "'owner_provider_keys' must be true or false")
        if owner_keys and not (is_owner and _hs.caller_may_use_owner_keys(request)):
            raise HTTPException(
                403, "Only the owner, or an admin key that may use them itself, "
                     "can let a new key use the owner's Claude and OpenAI keys.")
        memory = _memory_word(body)
        if memory == "owner" and not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner or an admin key can let a new key use "
                                     "the owner's memory.")
        if not is_owner:
            beyond = [s for s in scopes.normalize(scope_list)
                      if not _hs.caller_grants(request, s)]
            if beyond:
                raise HTTPException(
                    403,
                    f"Refusing to grant scope(s) {', '.join(beyond)}: a key may "
                    "only mint keys with scopes it holds itself.")
        mgr = getattr(app.state, "plugin_manager", None)
        try:
            created = create_key(body.get("name", ""), scope_list,
                                 allow_privileged=is_owner, expires=expires,
                                 fs_access=fs_access, rag_roots=rag_roots or None,
                                 plugin_scopes=_plugin_scopes(mgr),
                                 owner_provider_keys=owner_keys, memory=memory,
                                 by=JobManager._revocable_key(_hs.principal_id(request)))
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except ConfigUnreadable as e:
            raise HTTPException(409, str(e)) from e
        # Catch at grant: warn (do not block) when a granted scope unlocks a
        # plugin the host cannot serve yet (not installed / missing pip extras).
        if mgr is not None:
            try:
                warns = mgr.scope_deps_warnings(scope_list)
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.warning("could not check plugin readiness for granted scopes: %s",
                             e, exc_info=True)
                warns = ["Could not check whether the plugins behind these scopes "
                         "are installed and ready; the key was created."]
            if warns:
                created = {**created, "warnings": warns}
        # Lockout guard: in open mode the loopback GUI is trusted via the
        # per-process shell token, which the server stops honouring the instant
        # auth turns on. On the FIRST key minted from a loopback bind, seed a
        # persistent owner key and hand THIS browser an owner session cookie
        # (future `localm gui` loads re-establish it; web.py). Loopback plus
        # open-mode only.
        owner = None
        if was_open and _is_loopback(getattr(app.state, "bind_host", "127.0.0.1")):
            try:
                owner, owner_created = auth.ensure_owner_key()
            except (ConfigUnreadable, ConfigLockTimeout, OSError) as e:
                from localm.debuglog import logger as _dbg
                _dbg.warning("first key: the owner key was not seeded: %s", e)
                created = {**created, "owner_key_created": False, "warnings": [
                    *created.get("warnings", []),
                    "No owner session was set up for this browser: the owner "
                    "key could not be checked or written. The new key was "
                    "created."]}
            else:
                created = {**created, "owner_key_created": owner_created}
        if owner is not None:
            # An OPAQUE owner session (id in the cookie, never the key), so this
            # browser keeps full access across a later key roll.
            # owner_key_minted: see sessions.create. _is_owner_key re-compares
            # against the live value, so a seed that did not take reports False.
            from fastapi.concurrency import run_in_threadpool
            seeded: str = owner
            await run_in_threadpool(
                lambda: _hs.start_session(request, response, scopes={scopes.ADMIN},
                                          key_hash=auth._hash_key(seeded),
                                          fs_access="host",
                                          owner_key_minted=auth._is_owner_key(seeded)))
            # CSRF is derived from the session (client fetches it from
            # GET /api/session); no separate CSRF cookie to set.
        # The plaintext key is returned exactly once - it is never recoverable.
        return created

    @app.delete("/v1/keys/{key_id}", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def revoke_key_ep(key_id: str, request: Request, last_key: str = "",
                            forget: bool = False):
        """Revoke a named key and end what runs under it: its browser sessions,
        the coder sessions it created, its running jobs and its open streams.
        ``jobs`` in the reply lists those jobs (``{"id", "kind", "label",
        "cancelled", "ended"}``); ``cancelled`` is False for one that runs to its
        end, ``ended`` is False for one whose work has not stopped yet, and
        ``label`` is null for a caller other than the operator.
        Answers 409 when the server is reachable from the network, must hold a
        key, and this is its last one. With ``?last_key=ask`` it also answers 409,
        with ``LAST_KEY_HEADER``, when this is the last key and ``require_auth``
        would then refuse everyone. ``?forget=true`` (owner or admin only) also erases
        what the key's own memory holds; ``warnings`` says when that failed."""
        from fastapi.concurrency import run_in_threadpool

        from localm import auth
        from localm.config import ConfigUnreadable
        needs_key = _hs.network_bind_needs_key(request.app)
        if forget and not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner or an admin key can delete what was "
                                     "remembered with another key.")

        problems: list = []

        def _revoke():
            with _REVOKE_LOCK:
                if ((needs_key or last_key == "ask")
                        and auth.removal_leaves_no_key(revoke_id=key_id)):
                    if needs_key:
                        raise HTTPException(409, _hs.LAST_KEY_NETWORK_DETAIL)
                    demands = auth.require_auth_source()
                    if demands:
                        raise _hs.last_key_refusal(demands)
                key_hash = auth.key_hash_of(key_id)
                done = auth.revoke_key(key_id, problems=problems)
            if done and key_hash and forget:
                try:
                    entries_of_key(key_hash, forget=True)
                except Exception as e:
                    problems.append("The key is revoked, but what was remembered with it was not "
                                    f"deleted: {e}")
            jobs = getattr(request.app.state, "jobs", None)
            if not done or key_hash is None or jobs is None:
                return done, []
            return True, jobs.jobs_of_revoked_key(key_hash, wait_s=_JOB_END_WAIT_S)

        try:
            revoked, ran = await run_in_threadpool(_revoke)
        except ConfigUnreadable as e:
            raise HTTPException(409, str(e)) from e
        if not revoked:
            raise HTTPException(404, f"No such key: {key_id}")
        if not _hs.caller_is_operator(request):
            ran = [{**row, "label": None} for row in ran]
        reply = {"status": "revoked", "id": key_id, "jobs": ran}
        if problems:
            show = _hs.path_formatter(request)
            reply["warnings"] = [show(problem) for problem in problems]
        return reply

    @app.patch("/v1/keys/{key_id}", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def change_key_ep(key_id: str, request: Request, body: dict):
        """Let a named key chat, or stop it (``{"chat": true}`` or ``{"chat": false}``),
        or change its ``name``, its ``memory`` (``"own"``, or ``"owner"`` for the owner's), its ``scopes`` (the whole list; with ``scopes_before``
        only when it still holds just those), its reach to the files of this computer
        (``fs_access``, ``"none"`` or ``"host"``), its folders for Knowledge (``rag_roots``, a
        list, ``[]`` for the general rule), its use of the owner's Claude and OpenAI keys
        (``owner_provider_keys``) and its expiry
        (``expires_in`` seconds from now, or ``"expires": null`` for never), each alone
        or together. Owner or admin only. Counts from the key's next request on, in
        browsers that are signed in with it too. When it loses a scope other than
        ``chat`` or reaches less than before, what runs under it ends. Returns ``{"id", "scopes", "can_chat"}``, for
        a change also ``name`` and ``expires``, and ``warnings`` when something could
        not be saved. 400 for any other body, for an unknown new scope and for stopping
        the chat of a key that holds ``admin``, 403 for a privileged new scope from
        anyone but the owner or an admin key, 404 for an unknown key, 409 when the key
        file cannot be read, when nobody could manage this server afterwards and when
        ``scopes_before`` does not hold any more."""
        from fastapi.concurrency import run_in_threadpool

        from localm import auth
        from localm.config import ConfigUnreadable
        from localm.jobmanager import JobManager
        if not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner or an admin key can change "
                                     "what another key may do.")
        problems: list = []
        if set(body) == {"chat"} and isinstance(body["chat"], bool):
            def change(by):
                return auth.set_key_chat(key_id, body["chat"], problems, by)
        else:
            wanted = _change_of(body)
            mgr = getattr(app.state, "plugin_manager", None)

            def change(by):
                return auth.change_key(
                    key_id, **wanted, plugin_scopes=_plugin_scopes(mgr), problems=problems, by=by,
                    allow_privileged=_hs.caller_is_admin_key(request))
        try:
            changed = await run_in_threadpool(
                lambda: change(JobManager._revocable_key(_hs.principal_id(request))))
        except (ConfigUnreadable, auth.KeyChangeConflict) as e:
            raise HTTPException(409, str(e)) from e
        except PermissionError as e:
            raise HTTPException(403, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if changed is None:
            raise HTTPException(404, f"No such key: {key_id}")
        return {**changed, "warnings": problems} if problems else changed

    async def _its_memory(key_id: str, request: Request, forget: bool) -> dict:
        from fastapi.concurrency import run_in_threadpool

        from localm import auth
        if not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner or an admin key can see how much was "
                                     "remembered with another key, or delete it.")

        def _ask() -> int:
            key_hash = auth.key_hash_of(key_id)
            if key_hash is None:
                raise HTTPException(404, f"No such key: {key_id}")
            return entries_of_key(key_hash, forget=forget)

        try:
            return {"id": key_id, "entries": await run_in_threadpool(_ask)}
        except CollectionLockedError as e:
            raise HTTPException(409, str(e)) from e
        except OSError as e:
            raise HTTPException(500, _hs.path_formatter(request)(str(e))) from e

    @app.get("/v1/keys/{key_id}/memory", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def key_memory_ep(key_id: str, request: Request):
        """How many ``entries`` the key's own memory holds. Owner or admin only."""
        return await _its_memory(key_id, request, False)

    @app.delete("/v1/keys/{key_id}/memory", dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def forget_key_memory_ep(key_id: str, request: Request):
        """Erase for good what the key's own memory holds; never the owner's memory, also when
        the key uses that. ``entries`` says how many there were. Owner or admin only.
        500 when a file could not be erased."""
        return await _its_memory(key_id, request, True)

    @app.delete("/v1/keys/{key_id}/provider-keys",
                dependencies=[Depends(require_scope(scopes.KEYS_ADMIN))])
    async def remove_provider_keys_ep(key_id: str, request: Request):
        """Delete the provider keys the key *key_id* saved. Owner or admin only."""
        from fastapi.concurrency import run_in_threadpool

        from localm import model_source_credentials as msc
        from localm.auth import list_keys
        from localm.config import ConfigUnreadable
        if not _hs.caller_is_operator(request):
            raise HTTPException(403, "Only the owner or an admin key can remove "
                                     "another key's saved keys.")

        def _remove():
            if key_id not in {k["id"] for k in list_keys()}:
                raise HTTPException(404, f"No such key: {key_id}")
            msc.set_credentials(
                {name: "" for name in msc.PROVIDER_CREDENTIAL_KEYS}, key_id=key_id)

        try:
            await run_in_threadpool(_remove)
        except ConfigUnreadable as e:
            raise HTTPException(409, str(e)) from e
        return {"status": "removed", "id": key_id}
