# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 worker process. Runs only inside the child spawned by ``V1Runner``.

Protocol: ``req_q`` carries ``("generate", payload)``, ``("probe", {"cards"})`` (answered with
``("ok", {"cpu_reason": why PyTorch sees no GPU, or None})``) and ``("shutdown", None)``; ``cards`` in
the first payload are the variables the process narrows itself with (``card_use.enter``);
``resp_q`` carries ``("progress", dict)``, ``("log", str)`` and exactly one final
``("ok", dict)``, ``("cancelled", str)``, ``("error", str)`` or ``("budget_refused", str)``
per command. ``cancel_event`` set by the parent cancels the job in flight.
"""

import os
import queue as _queue

from localm import card_use, typedtext

from . import V1BudgetRefused, V1Cancelled, V1Error
from .constants import MIOPEN_FIND_MODE

def configure_environment() -> None:
    """Set offline model loading and the GPU library's convolution find mode (FAST: the
    top-ranked solver is taken without timing candidates). A find mode the person already
    set stays."""
    from localm import comgr_temp
    comgr_temp.register()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("MIOPEN_FIND_MODE", MIOPEN_FIND_MODE)


def _probe():
    """None when PyTorch sees a CUDA or ROCm GPU, else why it does not."""
    import torch

    if torch.cuda.is_available():
        return None
    from .engine import cpu_reason
    return cpu_reason(torch)


def worker_main(req_q, resp_q, cancel_event, crash_trace_path=None, job=None) -> None:
    """Child entry point: serve commands until "shutdown" or a closed queue. *job*
    (``job(payload, cache, on_event, cancel_check)``, a picklable callable) replaces
    ``engine.run`` as the code that makes one song."""
    from localm.debuglog import arm_child_crash_trace, attach_child_logging
    attach_child_logging()
    arm_child_crash_trace(crash_trace_path, "ACE-Step v1 worker")
    from localm._mp_spawn import (add_venv_dll_directories, ignore_interrupt_signals,
                                  install_parent_death_watchdog,
                                  prepare_localm_process, suppress_native_error_dialogs)
    prepare_localm_process("acestep v1 worker")
    install_parent_death_watchdog()
    ignore_interrupt_signals()
    suppress_native_error_dialogs()
    if job is None:
        configure_environment()
        add_venv_dll_directories()
    cache: dict = {}

    def on_event(kind, data):
        resp_q.put((kind, data))

    while True:
        try:
            cmd = req_q.get()
        except (EOFError, OSError, _queue.Empty):
            return
        if cmd is None or cmd[0] == "shutdown":
            return
        name, payload = cmd[0], (cmd[1] if len(cmd) > 1 else {})
        typedtext.hand_command(cmd)
        try:
            card_use.enter((payload or {}).get("cards"))
        except RuntimeError as e:
            resp_q.put(("error", str(e)))
            continue
        if name == "probe":
            try:
                resp_q.put(("ok", {"cpu_reason": _probe()}))
            except Exception as e:  # noqa: BLE001
                resp_q.put(("error", f"{type(e).__name__}: {e}"))
            continue
        if name != "generate":
            resp_q.put(("error", f"unknown ACE-Step v1 worker command: {name!r}"))
            continue
        try:
            run = job
            if run is None:
                from . import engine
                run = engine.run
            result = run(payload, cache, on_event, cancel_event.is_set)
            resp_q.put(("ok", result))
        except V1Cancelled:
            resp_q.put(("cancelled", "Generation cancelled."))
        except V1BudgetRefused as e:
            resp_q.put(("budget_refused", str(e)))
        except V1Error as e:
            resp_q.put(("error", str(e)))
        except Exception as e:  # noqa: BLE001
            resp_q.put(("error", f"{type(e).__name__}: {e}" if str(e) else type(e).__name__))
