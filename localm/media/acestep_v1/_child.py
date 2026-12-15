# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 worker process. Runs only inside the child spawned by ``V1Runner``.

Protocol: ``req_q`` carries ``("generate", payload)`` and ``("shutdown", None)``;
``resp_q`` carries ``("progress", dict)``, ``("log", str)`` and exactly one final
``("ok", dict)``, ``("cancelled", str)``, ``("error", str)`` or ``("budget_refused", str)``
per command. ``cancel_event`` set by the parent cancels the job in flight.
"""

import os
import queue as _queue
import time

from . import V1BudgetRefused, V1Cancelled, V1Error
from .constants import MIOPEN_FIND_MODE

TEST_MODE_ENV = "LOCALM_ACESTEP_V1_TEST_MODE"


def _fake_generate(mode: str, payload: dict, resp_q, cancel_event):
    """Worker behaviours for tests: ``ok`` writes a tone, ``slow`` runs until cancelled
    or killed, ``exit`` ends the process, ``budget`` refuses."""
    import numpy as np

    from . import engine

    if mode == "exit":
        os._exit(134)
    if mode == "budget":
        raise V1BudgetRefused("needs more free video memory")
    if mode in ("slow", "slow-ignore"):
        open(payload["out_path"] + ".part", "wb").close()
        resp_q.put(("progress", {"stage": "sampling", "done": 1, "total": 60}))
        while mode == "slow-ignore" or not cancel_event.is_set():
            time.sleep(0.05)
        raise V1Cancelled()
    tone = np.sin(np.linspace(0, 2000, 48000)).astype(np.float32) * 0.5
    engine.write_wav(np.stack([tone, tone], axis=1), payload["out_path"])
    return {"seconds": 1.0, "device": "fake"}


def configure_environment() -> None:
    """Offline model loading, and the convolution find mode: a convolution shape the GPU
    library has not seen takes its top-ranked solver instead of being timed against every
    candidate. A mode the person already set stays."""
    from localm import comgr_temp
    comgr_temp.register()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("MIOPEN_FIND_MODE", MIOPEN_FIND_MODE)


def worker_main(req_q, resp_q, cancel_event, crash_trace_path=None) -> None:
    """Child entry point: serve commands until "shutdown" or a closed queue."""
    from localm.debuglog import attach_child_logging
    attach_child_logging()
    from localm._mp_spawn import (add_venv_dll_directories, ignore_interrupt_signals,
                                  install_parent_death_watchdog,
                                  lower_and_report_memory_priority, suppress_native_error_dialogs)
    lower_and_report_memory_priority("acestep v1 worker")
    install_parent_death_watchdog()
    ignore_interrupt_signals()
    suppress_native_error_dialogs()
    mode = os.environ.get(TEST_MODE_ENV)
    if not mode:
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
        name, payload = cmd[0], (cmd[1] if len(cmd) > 1 else None)
        if name != "generate":
            resp_q.put(("error", f"unknown ACE-Step v1 worker command: {name!r}"))
            continue
        try:
            if mode:
                result = _fake_generate(mode, payload, resp_q, cancel_event)
            else:
                from . import engine
                result = engine.run(payload, cache, on_event, cancel_event.is_set)
            resp_q.put(("ok", result))
        except V1Cancelled:
            resp_q.put(("cancelled", "Generation cancelled."))
        except V1BudgetRefused as e:
            resp_q.put(("budget_refused", str(e)))
        except V1Error as e:
            resp_q.put(("error", str(e)))
        except Exception as e:  # noqa: BLE001
            resp_q.put(("error", f"{type(e).__name__}: {e}" if str(e) else type(e).__name__))
