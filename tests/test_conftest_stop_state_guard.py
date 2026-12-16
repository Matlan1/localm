# SPDX-License-Identifier: AGPL-3.0-or-later
"""tests/conftest.py fails the test that leaves a coder session live or
``localm.vram.MEDIA_CLOSING`` set, and clears the flag so the next test starts
without it; ``close_coder_sessions`` closes what a test opened."""

from __future__ import annotations

from pathlib import Path

pytest_plugins = ["pytester"]

_REAL_CONFTEST = str(Path(__file__).parent / "conftest.py").replace("\\", "/")
_REPO_ROOT = str(Path(__file__).resolve().parent.parent).replace("\\", "/")

_INNER = '''
import types

from localm import vram
from localm.plugins.coder.sessions import SessionManager

_MANAGER = SessionManager()
_closed = []


def _session(sid):
    return types.SimpleNamespace(id=sid, project="p", key_hash=None,
                                 close=lambda: _closed.append(sid))


def test_1_leaves_a_session_open():
    _MANAGER.create(_session("left-open"))


def test_2_sets_the_closing_flag():
    assert _MANAGER.snapshot() == []
    assert "left-open" in _closed
    vram.MEDIA_CLOSING.set()


def test_3_starts_without_the_flag():
    assert not vram.MEDIA_CLOSING.is_set()


def test_4_opens_a_session_under_the_fixture(close_coder_sessions):
    _MANAGER.create(_session("closed-by-fixture"))


def test_5_the_fixture_closed_it():
    assert _MANAGER.snapshot() == []
    assert "closed-by-fixture" in _closed
'''


def test_the_guard_names_the_test_that_left_stop_state(pytester):
    pytester.makeconftest(
        "import importlib.util as _u, sys\n"
        "sys.path.insert(0, r'" + _REPO_ROOT + "')\n"
        "_s = _u.spec_from_file_location('_localm_real_conftest', r'" + _REAL_CONFTEST + "')\n"
        "_m = _u.module_from_spec(_s)\n"
        "sys.modules['_localm_real_conftest'] = _m\n"
        "_s.loader.exec_module(_m)\n"
        "_no_stop_state_left_behind = _m._no_stop_state_left_behind\n"
        "close_coder_sessions = _m.close_coder_sessions\n")
    pytester.makepyfile(test_inner=_INNER)
    result = pytester.runpytest_subprocess("-p", "no:randomly", "-p", "no:cacheprovider",
                                           "-p", "no:xdist")
    result.assert_outcomes(passed=5, errors=2)
    out = result.stdout.str()
    assert "test_1_leaves_a_session_open left stop state behind" in out
    assert "coder session left-open" in out
    assert "test_2_sets_the_closing_flag left stop state behind" in out
    assert "MEDIA_CLOSING is set" in out


def test_every_test_runs_under_the_guard(request):
    assert "_no_stop_state_left_behind" in request.fixturenames


_INNER_PLUGIN_STOP = '''
from localm.plugins.builtin.memory import plug


def test_1_unloads_the_memory_plugin():
    plug._request_stop()
    assert plug._stop.is_set()


def test_2_starts_with_the_memory_plugin_flag_clear():
    assert not plug._stop.is_set()
'''


def test_a_plugin_unload_does_not_leave_the_memory_stop_flag_set(pytester):
    pytester.makeconftest(
        "import importlib.util as _u, sys\n"
        "sys.path.insert(0, r'" + _REPO_ROOT + "')\n"
        "_s = _u.spec_from_file_location('_localm_real_conftest', r'" + _REAL_CONFTEST + "')\n"
        "_m = _u.module_from_spec(_s)\n"
        "sys.modules['_localm_real_conftest'] = _m\n"
        "_s.loader.exec_module(_m)\n"
        "_process_stop_flags_start_clear = _m._process_stop_flags_start_clear\n")
    pytester.makepyfile(test_inner=_INNER_PLUGIN_STOP)
    result = pytester.runpytest_subprocess("-p", "no:randomly", "-p", "no:cacheprovider",
                                           "-p", "no:xdist")
    result.assert_outcomes(passed=2)
