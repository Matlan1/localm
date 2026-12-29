# SPDX-License-Identifier: AGPL-3.0-or-later
"""tests/conftest.py puts the cached pid-space id back after every test, so a test
that fakes another system does not give the tests after it that system's id."""

from __future__ import annotations

from pathlib import Path

pytest_plugins = ["pytester"]

_REAL_CONFTEST = str(Path(__file__).parent / "conftest.py").replace("\\", "/")
_REPO_ROOT = str(Path(__file__).resolve().parent.parent).replace("\\", "/")


def test_an_id_worked_out_on_a_faked_system_is_gone_in_the_next_test(pytester):
    pytester.makeconftest(
        "import importlib.util as _u, sys\n"
        "sys.path.insert(0, r'" + _REPO_ROOT + "')\n"
        "_s = _u.spec_from_file_location('_localm_real_conftest', r'" + _REAL_CONFTEST + "')\n"
        "_m = _u.module_from_spec(_s)\n"
        "sys.modules['_localm_real_conftest'] = _m\n"
        "_s.loader.exec_module(_m)\n"
        "_restore_pid_space = _m._restore_pid_space\n")
    pytester.makepyfile(
        "import sys\n"
        "from localm import procid\n\n\n"
        "seen = []\n\n\n"
        "def test_1_fakes_another_system(monkeypatch):\n"
        "    monkeypatch.setattr(sys, 'platform', 'darwin')\n"
        "    seen.append(procid.pid_space_id())\n\n\n"
        "def test_2_gets_the_id_of_this_one():\n"
        "    assert procid.pid_space_id() != seen[0]\n")
    result = pytester.runpytest_subprocess("-p", "no:randomly", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)
