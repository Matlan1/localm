# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI llama.cpp runtime routes: check what is provisioned, and provision it -
the same space as /api/update/* (localm/inference/routes/admin.py) but for the
NATIVE runtime `localm setup-llama` provisions, not the Python source tree.

  GET  /api/runtime/check   -> read-only: is a different build available for
                               the currently installed backend, per
                               setup_llama.check_runtime_update(), plus the
                               user's chosen backend when a different one is
                               installed (requested, requested_reason), and
                               the backend localm loads (in_use,
                               in_use_source), and the backends that can be
                               installed on this platform (backends).
  POST /api/runtime/keep    -> keep the installed backend: forget the recorded
                               choice of a backend that could not be used.
  POST /api/runtime/update  -> dispatch `localm setup-llama --backend <b>
                               [--tag <t> | --rollback] --force --yes` as a
                               background JOB (a real download + native
                               load-test can take a while, same shape as
                               /api/comfy/update); returns {"job_id"} to stream.

The POST takes a backend, a tag and a rollback flag, so a GUI-only user can
install a runtime in the first place, switch backend, choose a build, and go
back to the build that worked before a bad upstream release. It does not refuse
when nothing is installed.

Nothing about provisioning is decided here. The route validates its inputs and
hands them to the EXISTING command, so the backend-resolution, load-test,
fallback and pin rules stay in the setup_llama package - notably
_provision_with_fallback, which keeps a backend that cannot load on this
machine from being left installed.

Safety: setup-llama's own _provisioning_lock (localm/setup_llama/) is what
serializes this against a concurrent `localm update` re-provision or a user's
own terminal `setup-llama` run. jobs.has_running() below is a fast,
same-process guard for the double-click case; the file lock is the
cross-process guarantee. The job KIND is one string for every variant, so an
install, a switch and an update cannot be started concurrently through this
route either.
"""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request

from localm import scopes
from localm.inference._threadpool_timeout import ThreadCallTimeout, run_in_threadpool_bounded
from localm.inference.http_server import principal_id, require_scope
from localm.plugins.gui.web import RuntimeSetupRequest

# check_runtime_update() makes a real network request (the same release listing
# a bare `setup-llama` resolves against) when no pin is set, so the call is
# bounded.
_CHECK_TIMEOUT_S = 15.0

# Answer for an update that names no backend while the installed runtime is
# one the user supplied (setup-llama --from or --url, marker "custom").
_CUSTOM_BUILD_REFUSAL = (
    "The installed llama.cpp runtime is a build you supplied yourself "
    "(setup-llama --from or --url), so it cannot be updated or rolled back "
    "from here. Pick a backend to replace it with a downloaded build, or run "
    "`localm setup-llama --from <dir>` (or `--url <archive>`) again with the "
    "newer build.")


def _backend_refusal_here(backend: str) -> Optional[str]:
    """The reason `setup-llama --backend <backend>` refuses *backend* on this
    platform and CPU architecture, or None when it accepts it. Performs no I/O."""
    import click

    from localm.setup_llama.assets import _require_backend_here
    try:
        _require_backend_here(backend)
    except click.ClickException as e:
        return e.format_message()
    return None


def register(app: FastAPI, ctx) -> None:
    jobs = ctx.jobs
    running: dict = {}

    @app.post("/api/runtime/finish",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def runtime_finish_ep():
        """Stop the replies a running runtime update waits for. 409 when none runs."""
        if not jobs.has_running("runtime-update") or "exchange" not in running:
            raise HTTPException(409, "No runtime update is running.")
        running["exchange"].finish_now.set()
        return {"status": "stopping"}

    @app.get("/api/runtime/check",
             dependencies=[Depends(require_scope(scopes.CONFIG_READ))])
    async def runtime_check_ep():
        """Whether a different llama.cpp build is available for the backend
        actually installed on this box. Read-only; never provisions anything.
        See setup_llama.check_runtime_update() for the comparison rules
        (pin-aware, amd-rocm uses its fixed tag, never queries a release
        listing needlessly).

        ``backends`` lists the members of setup_llama.BACKENDS that
        `setup-llama --backend` accepts on this platform and CPU architecture,
        in BACKENDS order; "auto" is always one of them."""
        from localm import setup_llama

        def _check():
            out = dict(setup_llama.check_runtime_update())
            choice = setup_llama.backend_choice()
            out["requested"] = choice["requested"] if choice else None
            out["requested_reason"] = choice["reason"] if choice else None
            use = setup_llama.runtime_in_use()
            out["in_use"] = use["backend"]
            out["in_use_source"] = use["source"]
            out["backends"] = [b for b in setup_llama.BACKENDS
                               if _backend_refusal_here(b) is None]
            out["job"] = running["job"].id if jobs.has_running("runtime-update") and running else None
            return out
        try:
            return await run_in_threadpool_bounded(_check, timeout=_CHECK_TIMEOUT_S)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Checking the runtime timed out: {e}") from e

    @app.post("/api/runtime/keep",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def runtime_keep_ep():
        """Keep the installed backend: forget a recorded choice of a different
        backend that could not be used here. Changes no files but that record.
        Returns ``{"backend": <installed>, "dropped": <the forgotten choice or
        null>}``; 409 when no runtime is installed."""
        from localm import setup_llama

        def _keep():
            target = setup_llama._repo_runtime_lib()
            with setup_llama._provisioning_lock(target):
                installed = setup_llama._provisioned_backend(target)
                if not installed:
                    return None
                choice = setup_llama.backend_choice()
                if not setup_llama._record_backend_choice(target, None):
                    raise OSError("the recorded backend choice could not be removed")
            return {"backend": installed, "dropped": choice["requested"] if choice else None}
        try:
            result = await run_in_threadpool_bounded(_keep, timeout=_CHECK_TIMEOUT_S)
        except setup_llama.ProvisioningBusyError as e:
            raise HTTPException(409, f"A runtime install is running: {e}") from e
        except OSError as e:
            raise HTTPException(500, str(e)) from e
        if result is None:
            raise HTTPException(409, "No llama.cpp runtime is installed.")
        return result

    @app.post("/api/runtime/update",
              dependencies=[Depends(require_scope(scopes.CONFIG_WRITE))])
    async def runtime_update_ep(request: Request,
                                req: Optional[RuntimeSetupRequest] = None):
        """Provision the llama.cpp runtime, by running the EXISTING `localm
        setup-llama` entry point as a background job (--force so it actually
        replaces the build; --yes so the unattended subprocess never blocks on
        a prompt nothing will answer).

        The backend is the one asked for, else the one already installed, else
        'auto', so an empty body gets the same hardware detection a bare
        `localm setup-llama` performs. `rollback` pins and installs the previous
        build recorded for that backend instead of `tag`'s explicit one; the two
        are mutually exclusive, same as the CLI.

        A request that names no backend re-provisions the installed one with
        --keep-choice, so a recorded choice of another backend survives a build
        update or rollback.

        Refuses (400) a request that names no backend (or, for rollback,
        names 'auto') while the installed runtime is a user-supplied build
        (marker "custom", from `setup-llama --from` or `--url`): no download
        refreshes it, and setup-llama's --backend does not accept "custom".
        Refuses (400) a named backend `setup-llama --backend` does not accept
        on this platform and CPU architecture, with its reason.

        Fetches and tests the build beside the installed one, waits until no reply is running
        (``runtime_exchange.Exchange``), replaces it and loads the chat model again. A named
        backend that does not work here leaves the installed one in place.

        The same request while it runs answers with the running job; another one is refused
        (409). A concurrent
        `localm update` re-provision or a bare terminal `setup-llama` is refused
        by the job itself, via setup-llama's own cross-process provisioning
        lock."""
        from localm import setup_llama
        req = req or RuntimeSetupRequest()

        # Both inputs are validated here against setup_llama's own definitions,
        # so a bad value is a 400 rather than a job that starts and then fails.
        wanted = (req.backend or "").strip().lower() or None
        if wanted is not None and wanted not in setup_llama.BACKENDS:
            raise HTTPException(
                400, f"Unknown backend {req.backend!r}. One of: "
                     f"{', '.join(setup_llama.BACKENDS)}.")
        refusal = _backend_refusal_here(wanted) if wanted is not None else None
        if refusal is not None:
            raise HTTPException(400, refusal)
        tag = (req.tag or "").strip() or None
        if tag is not None and not setup_llama.is_safe_tag(tag):
            raise HTTPException(
                400, f"{req.tag!r} is not a usable release tag. "
                     f"{setup_llama.TAG_HELP}")
        rollback = bool(req.rollback)
        if rollback and tag is not None:
            raise HTTPException(
                400, "'tag' and 'rollback' both choose a build; send only "
                     "one. Rollback goes to the previous recorded build; "
                     "tag names one.")

        # installed_backend() returns None for TWO states - nothing provisioned,
        # and provisioned by an install too old to have written the marker (or a
        # hand-placed build) - which are indistinguishable here, so the fallback
        # to "auto" re-detects hardware in both cases and can land on a
        # different backend than an unmarked build on disk. An EXPLICIT backend
        # always wins over both.
        installed = setup_llama.installed_backend()
        if rollback:
            # "auto" is the CLI's hardware-detect default, not a real backend to
            # hold history for, so it is treated as "not named" here and falls
            # through to whatever is installed - the same as
            # setup_llama._apply_version_request does for
            # `--backend auto --rollback`.
            backend = wanted if wanted and wanted != "auto" else installed
            if not backend:
                raise HTTPException(
                    400, "Rollback needs to know which backend - nothing is "
                         "recorded as installed on this machine. Name one "
                         "explicitly.")
            if backend == "custom":
                raise HTTPException(400, _CUSTOM_BUILD_REFUSAL)
            if backend == "amd-rocm":
                raise HTTPException(
                    400, "The amd-rocm backend cannot be rolled back: its "
                         "build is fixed by the localm release, not chosen "
                         "from upstream llama.cpp releases.")
            prev = setup_llama.previous_tag(backend)
            if not prev:
                raise HTTPException(
                    400, f"No earlier llama.cpp build is recorded for the "
                         f"{backend} backend, so there is nothing to roll "
                         "back to.")
        else:
            backend = wanted or installed or "auto"
            if backend == "custom":
                raise HTTPException(400, _CUSTOM_BUILD_REFUSAL)
        args = ["setup-llama", "--backend", backend]
        if rollback:
            args += ["--rollback"]
        elif tag:
            args += ["--tag", tag]
        args += ["--force", "--yes", "--ask"]
        if installed and backend != "auto":
            args.append("--only")
        if wanted is None:
            args.append("--keep-choice")
        if jobs.has_running("runtime-update"):
            if running.get("args") == args:
                return {"job_id": running["job"].id}
            raise HTTPException(409, "Another change of the runtime is running.")
        from localm.inference.runtime_exchange import Exchange
        exchange = Exchange()
        job = jobs.start_cli(
            "runtime-update", args, ready=exchange.ready, after=exchange.after,
            host_label=("llama.cpp runtime update" if installed
                        else "llama.cpp runtime setup"),
            owner=principal_id(request))
        running.update(args=args, exchange=exchange, job=job)
        return {"job_id": job.id}
