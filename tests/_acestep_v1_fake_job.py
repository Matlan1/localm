# SPDX-License-Identifier: AGPL-3.0-or-later
"""Worker jobs for the ACE-Step v1 runner tests: stand-ins for ``engine.run`` that a spawned
worker runs through ``V1Runner(worker_job=functools.partial(fake_job, mode))``."""

import os
import time

from localm.media.acestep_v1 import V1BudgetRefused, V1Cancelled


def fake_job(mode, payload, cache, on_event, cancel_check):
    """``ok`` writes a tone, ``slow`` runs until cancelled, ``slow-ignore`` runs until killed,
    ``exit`` ends the process, ``fault`` ends it by a native abort, ``budget`` refuses, ``chatty`` reports progress for 2.5 s before
    it finishes, ``silent`` says nothing for 30 s."""
    import numpy as np

    from localm.media.acestep_v1 import engine

    if mode == "exit":
        os._exit(134)
    if mode == "fault":
        os.abort()
    if mode == "silent":
        time.sleep(30)
    if mode == "chatty":
        for step in range(1, 9):
            on_event("progress", {"stage": "sampling", "done": step, "total": 8})
            time.sleep(0.3)
    if mode == "budget":
        raise V1BudgetRefused("needs more free video memory")
    if mode in ("slow", "slow-ignore"):
        open(payload["out_path"] + ".part", "wb").close()
        on_event("progress", {"stage": "sampling", "done": 1, "total": 60})
        while mode == "slow-ignore" or not cancel_check():
            time.sleep(0.05)
        raise V1Cancelled()
    tone = np.sin(np.linspace(0, 2000, 48000)).astype(np.float32) * 0.5
    engine.write_wav(np.stack([tone, tone], axis=1), payload["out_path"])
    return {"seconds": 1.0, "device": "fake"}
