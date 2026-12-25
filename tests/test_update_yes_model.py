# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm update --yes`` while a server has a model loaded: the model's worker and the
graphics memory probe belong to the server that restarts, so nothing is left that the
update would end for good."""

from __future__ import annotations

import sys
from pathlib import Path

from localm import procs, selfcmd, updater_handoff


def _purposes() -> list:
    """What localm records for the worker of a loaded model and for the memory probe."""
    worker = procs._purpose([sys.executable, "-c", "pass", "--multiprocessing-fork"])
    probe = procs._purpose(selfcmd.module_argv("localm.inference.backends.llamacpp._vram_probe"))
    return [worker, probe]


def _prepared(processes: list, servers: dict) -> updater_handoff.Prepared:
    return updater_handoff.Prepared(Path("."), "0" * 32, "1", "2", None, True, None, False, None,
                                    processes=processes, servers=servers)


def test_the_helpers_of_a_loaded_model_end_with_their_server_only():
    """Those of a server that restarts end with it; those of a ``localm run`` in another
    window are still asked about."""
    server = {"key": "10-a", "pid": 10, "purpose": "serve", "parent": None}
    run = {"key": "20-b", "pid": 20, "purpose": "run", "parent": None}
    mine = [{"key": f"{11 + i}-c", "pid": 11 + i, "purpose": p, "parent": "10-a"}
            for i, p in enumerate(_purposes())]
    theirs = [{"key": f"{21 + i}-d", "pid": 21 + i, "purpose": p, "parent": "20-b"}
              for i, p in enumerate(_purposes())]
    lost = _prepared([server, run, *mine, *theirs], {"10-a": {}}).lost()
    assert lost == [run, *theirs]


def test_a_probe_of_the_models_worker_ends_with_the_server_too():
    server = {"key": "10-a", "pid": 10, "purpose": "serve", "parent": None}
    worker, probe = _purposes()
    model = {"key": "11-b", "pid": 11, "purpose": worker, "parent": "10-a"}
    its_probe = {"key": "12-c", "pid": 12, "purpose": probe, "parent": "11-b"}
    assert _prepared([server, model, its_probe], {"10-a": {}}).lost() == []


def test_a_helper_started_through_a_venvs_launcher_is_its_starters(monkeypatch):
    """On Windows the python.exe of a venv starts the interpreter that runs the helper."""
    probe = _purposes()[1]
    entries = [procs.Entry(10, "a", "serve", None),
               procs.Entry(11, "b", "tool", (10, "a"), recorded=False),
               procs.Entry(12, "c", probe, (11, "b"))]
    monkeypatch.setattr(procs, "current", lambda: procs.Entry(99, "z", "update", None))
    monkeypatch.setattr(updater_handoff, "_family", lambda _root: (entries, []))
    found = {p["pid"]: p for p in updater_handoff.other_processes("root")}
    assert sorted(found) == [10, 12] and found[12]["parent"] == "10-a"
