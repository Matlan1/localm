# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test that restarts the server never re-provisions the native runtime.

``http_server._do_restart`` runs the pending runtime and component update steps
(``_finish_pending_update_steps``), which record a repair and download and copy
a runtime whenever the installed runtime trails the build this release pins.
``tests/conftest.py`` replaces ``_finish_pending_runtime_update`` for every
test not marked ``real_runtime_update``."""

from __future__ import annotations

import pytest

from localm import _version
from localm.inference import embedder as emb
from localm.inference import http_server as hs


@pytest.fixture
def steps(monkeypatch):
    """_do_restart with nothing loaded, the re-exec and the environment it hands over
    replaced, and the update steps recorded instead of carried out."""
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(emb, "active_requests", lambda: 1)
    monkeypatch.setattr(_version, "AT_START", "0.3.4")
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.4")
    calls = []
    monkeypatch.setattr(hs, "_finish_pending_update_steps",
                        lambda: calls.append("steps") or False)

    def execv_restart(port, instance_id, *, update_steps_done=False, watched=False, armed=False):
        raise SystemExit(0)
    monkeypatch.setattr(hs, "_execv_restart", execv_restart)
    monkeypatch.setattr(hs, "_set_restart_env", lambda: None)
    return calls


def test_a_restart_in_a_test_does_not_run_the_update_steps(steps):
    with pytest.raises(SystemExit):
        hs._do_restart()
    assert steps == []


@pytest.mark.real_runtime_update
def test_a_test_marked_real_runtime_update_restarts_with_the_steps(steps):
    with pytest.raises(SystemExit):
        hs._do_restart()
    assert steps == ["steps"]
