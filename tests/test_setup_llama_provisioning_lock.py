# SPDX-License-Identifier: AGPL-3.0-or-later
"""_provisioning_lock: cross-process single-flight around setup-llama's own
provisioning steps. The GUI's standalone runtime-update button is a SECOND
trigger onto the same directory that a `localm update` re-provision or a user's
own `setup-llama` invocation can already be mutating.

Cross-process exclusion is the actual claim, so those tests spawn a REAL second
interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import setup_llama as sl

# The holder subprocess is a script run by path, which does NOT get cwd inserted
# onto sys.path (only -m and -c do), so PYTHONPATH is forced explicitly to make
# it import the SAME localm tree this test process resolved `sl` from.
_REPO_ROOT = str(Path(sl.__file__).resolve().parents[2])

# A fixed, argv-driven holder script (no string interpolation into code: every
# value crosses the process boundary as a plain argv element, never templated
# into source text). Takes <target-dir> <marker-file> <hold-seconds>, acquires
# the lock, writes the marker to signal "I am holding it now", sleeps, exits.
_HOLDER_SCRIPT = (Path(__file__).parent / "_setup_llama_lock_holder.py")


def _free(target):
    """Take and drop the lock: raises when another still holds it."""
    with sl._provisioning_lock(target):
        pass


def _holding_process(tmp_path, target, hold_s):
    """A real second process that holds the lock, once it does."""
    marker = tmp_path / "holding.marker"
    env = os.environ.copy()
    env["PYTHONPATH"] = _REPO_ROOT
    holder = subprocess.Popen(
        [sys.executable, str(_HOLDER_SCRIPT), str(target), str(marker), hold_s],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    deadline = time.time() + 30.0
    while not marker.exists():
        if holder.poll() is not None:
            pytest.fail(f"holder process exited early: {holder.stdout.read()}")
        if time.time() > deadline:
            holder.kill()
            pytest.fail("holder never reported taking the lock")
        time.sleep(0.05)
    return holder


def test_lock_round_trips_cleanly(tmp_path):
    """The ordinary case: acquire, do work, release - free again, and no lock folder."""
    target = tmp_path / "rt"
    target.mkdir()
    lock = sl._provision_lock_path(target)
    assert not lock.exists()
    with sl._provisioning_lock(target):
        assert not lock.exists()
        with pytest.raises(sl.ProvisioningBusyError):
            with sl._provisioning_lock(target):
                pytest.fail("the lock was taken twice")
    _free(target)


def test_lock_released_even_when_the_body_raises(tmp_path):
    """finally releases the lock on ANY exit, not only a clean one - a leaked
    lock from an ordinary exception would wedge every later provision until
    someone deletes a folder by hand."""
    target = tmp_path / "rt"
    target.mkdir()
    with pytest.raises(ValueError):
        with sl._provisioning_lock(target):
            raise ValueError("boom")
    _free(target)


def test_lock_released_even_on_sys_exit(tmp_path):
    """main()'s body calls sys.exit() liberally (RuntimeInUseError, a bad
    archive, ...). SystemExit must not leak the lock either, or a legitimate
    refusal inside the locked section would wedge the NEXT run."""
    target = tmp_path / "rt"
    target.mkdir()
    with pytest.raises(SystemExit):
        with sl._provisioning_lock(target):
            sys.exit(1)
    _free(target)


def test_a_folder_of_an_older_localm_counts_while_its_owner_runs(tmp_path, monkeypatch):
    target = tmp_path / "rt"
    target.mkdir()
    lock = sl._provision_lock_path(target)
    lock.mkdir()
    (lock / sl._PROVISION_LOCK_OWNER).write_text(json.dumps({"pid": 424242}))
    monkeypatch.setattr("localm.procs.list", lambda *a, **k: [SimpleNamespace(pid=424242)])

    with pytest.raises(sl.ProvisioningBusyError, match="already provisioning"):
        with sl._provisioning_lock(target):
            pytest.fail("must never enter the body while busy")
    assert lock.is_dir()


@pytest.mark.parametrize("owner", [None, "{torn", json.dumps({"pid": 99999999})])
def test_a_folder_left_behind_is_cleared(tmp_path, monkeypatch, owner):
    target = tmp_path / "rt"
    target.mkdir()
    lock = sl._provision_lock_path(target)
    lock.mkdir()
    if owner is not None:
        (lock / sl._PROVISION_LOCK_OWNER).write_text(owner)
    monkeypatch.setattr("localm.procs.list", lambda *a, **k: [SimpleNamespace(pid=424242)])

    with sl._provisioning_lock(target):
        assert not lock.exists()


def test_provisioning_busy_error_exits_non_zero_and_says_why(capsys):
    with pytest.raises(SystemExit) as exc:
        sl._exit_provisioning_busy(sl.ProvisioningBusyError("Another setup-llama run is busy."))
    assert exc.value.code != 0
    assert "Another setup-llama run is busy." in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  Cross-process proof: two REAL interpreters, not a mocked liveness check.    #
# --------------------------------------------------------------------------- #

def test_lock_actually_serializes_across_two_real_processes(tmp_path):
    """A real second process holds the lock: an attempt here is refused at once."""
    target = tmp_path / "rt"
    target.mkdir()
    holder = _holding_process(tmp_path, target, "3.0")
    try:
        started = time.time()
        with pytest.raises(sl.ProvisioningBusyError):
            with sl._provisioning_lock(target):
                pytest.fail("a second, concurrent acquire must never enter the body")
        assert time.time() - started < 1.0, "the refusal must fail fast, not wait"
    finally:
        holder.wait(timeout=15)
    assert holder.returncode == 0, holder.stdout.read()
    _free(target)


def test_a_killed_holder_frees_the_lock_at_once(tmp_path):
    target = tmp_path / "rt"
    target.mkdir()
    holder = _holding_process(tmp_path, target, "120")
    holder.kill()
    holder.wait(timeout=15)
    _free(target)
