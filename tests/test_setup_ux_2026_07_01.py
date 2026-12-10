# SPDX-License-Identifier: AGPL-3.0-or-later
"""Setup/UX behaviour:

  - the console-script venv guard (localm / localcoder)
  - LOCALM_DEBUG=1 opens the debug log file
  - a bad LLAMA_CPP_LIB override warns instead of falling back silently
  - a broken (installed but unimportable-as-expected) localm_llama_runtime
    warns instead of falling back silently
"""

import logging
import sys
import types

import pytest
from tests._runtime_pkg import as_pip_install


@pytest.fixture(autouse=True)
def _runtime_is_a_pip_install(monkeypatch, tmp_path):
    as_pip_install(monkeypatch, tmp_path / "site-packages")


# --------------------------------------------------------------------------- #
#  The venv guard, and its console-script wiring
# --------------------------------------------------------------------------- #

def test_require_venv_exits_when_deps_absent(monkeypatch):
    # A bare interpreter: not a venv AND the runtime deps are not importable,
    # which is the one case the guard exits on.
    import localm._venvguard as vg
    monkeypatch.setattr(vg.sys, "prefix", "/usr")
    monkeypatch.setattr(vg.sys, "base_prefix", "/usr")     # prefix == base -> not a venv
    monkeypatch.setattr(vg, "_missing_runtime_deps", lambda: ["fastapi"])
    with pytest.raises(SystemExit):
        vg.require_venv()


def test_require_venv_passes_inside_venv(monkeypatch):
    import localm._venvguard as vg
    monkeypatch.setattr(vg.sys, "prefix", "/proj/.venv")
    monkeypatch.setattr(vg.sys, "base_prefix", "/usr")     # differ -> a venv
    monkeypatch.setattr(vg, "_missing_runtime_deps", lambda: [])
    vg.require_venv()   # must not raise


def test_require_venv_exits_in_another_projects_venv_without_the_deps(monkeypatch):
    import localm._venvguard as vg
    monkeypatch.setattr(vg.sys, "prefix", "/other/.venv")
    monkeypatch.setattr(vg.sys, "base_prefix", "/usr")     # differ -> a venv
    monkeypatch.setattr(vg, "_missing_runtime_deps", lambda: ["fastapi"])
    with pytest.raises(SystemExit) as exc:
        vg.require_venv()
    assert "virtual environment" in str(exc.value.code)


def test_require_venv_passes_outside_venv_when_deps_present(monkeypatch):
    # A NON-.venv interpreter that DOES have the deps (pipx / container /
    # system-wide / cold install / CI editable) must run, not be blocked.
    import localm._venvguard as vg
    monkeypatch.setattr(vg.sys, "prefix", "/usr")
    monkeypatch.setattr(vg.sys, "base_prefix", "/usr")     # prefix == base -> not a venv
    monkeypatch.setattr(vg, "_missing_runtime_deps", lambda: [])
    vg.require_venv()   # must not raise


def test_the_guard_checks_every_core_dependency_the_cli_loads_at_startup():
    import importlib.metadata as md
    import json
    import re
    import subprocess
    import sys
    import tomllib
    from pathlib import Path

    import localm._venvguard as vg
    root = Path(__file__).resolve().parent.parent
    deps = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["dependencies"]
    core = {re.split(r"[<>=!~;\[ ]", d, maxsplit=1)[0].strip().lower() for d in deps}
    proc = subprocess.run(
        [sys.executable, "-c",
         "import json, sys; import localm.cli; print(json.dumps(sorted(sys.modules)))"],
        capture_output=True, text=True, timeout=120, cwd=str(root),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert proc.returncode == 0, proc.stderr
    loaded = {m.split(".")[0] for m in json.loads(proc.stdout.strip().splitlines()[-1])}
    dists = md.packages_distributions()
    needed = {m for m in loaded
              if any(d.lower().replace("_", "-") in core for d in dists.get(m, ()))}
    assert needed, "the startup import set was read"
    assert needed <= set(vg._CORE_DEPS), sorted(needed - set(vg._CORE_DEPS))


def test_the_venv_message_names_what_is_missing(monkeypatch):
    import importlib.util

    import localm._venvguard as vg
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "starlette" else real(name, *a))
    with pytest.raises(SystemExit) as exc:
        vg.require_venv()
    assert "missing: starlette" in str(exc.value.code)


def test_runtime_deps_present_true_in_this_env():
    # This test process has localm installed with its deps, so the probe is True -
    # i.e. the guard would let this interpreter run even outside a .venv.
    import localm._venvguard as vg
    assert vg._runtime_deps_present() is True


def test_console_main_entrypoints_import():
    # The console-scripts targets in pyproject must resolve to callables.
    import importlib
    import tomllib
    from pathlib import Path
    data = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    table = data["tool"]["hatch"]["metadata"]["hooks"]["custom"]["console-scripts"]
    assert set(table) == {"localm", "localcoder"}
    for target in table.values():
        module, attr = target.split(":")
        assert callable(getattr(importlib.import_module(module), attr))


def test_bare_main_still_importable_for_in_process_callers():
    # The `localm coder` route and the test suite call `main` directly, so it
    # stays importable and separate from the guarded console_main.
    from localm.cli import main as group
    from localm.plugins.coder.cli import main as coder_cmd
    assert group is not None and coder_cmd is not None


# --------------------------------------------------------------------------- #
#  LOCALM_DEBUG=1 opens a real log file
# --------------------------------------------------------------------------- #

def test_honor_env_debug_opens_log_on_env_request(tmp_path, monkeypatch):
    from localm import debuglog
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setenv("LOCALM_DEBUG", "1")                # a request, not a path
    saved = list(debuglog.logger.handlers)
    try:
        assert debuglog.log_file_path() is None            # "1" is not a log path
        debuglog.honor_env_debug()
        p = debuglog.log_file_path()
        assert p is not None and p.exists(), "LOCALM_DEBUG=1 must write a log file"
    finally:
        for h in list(debuglog.logger.handlers):
            if h not in saved:
                debuglog.logger.removeHandler(h)


def test_honor_env_debug_noop_when_unset(monkeypatch):
    from localm import debuglog
    monkeypatch.setenv("LOCALM_DEBUG", "")
    before = list(debuglog.logger.handlers)
    debuglog.honor_env_debug()
    assert list(debuglog.logger.handlers) == before        # nothing opened


# --------------------------------------------------------------------------- #
#  A bad explicit LLAMA_CPP_LIB warns
# --------------------------------------------------------------------------- #

def test_bad_llama_cpp_lib_warns(tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "_warned_explicit_lib", False)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = _Capture()
    _loader.logger.addHandler(h)
    try:
        _loader.runtime_binary_dir()   # resolves to bundled runtime or None, not the bad path
    finally:
        _loader.logger.removeHandler(h)

    assert any("LLAMA_CPP_LIB" in m for m in records), \
        "a bad LLAMA_CPP_LIB override must surface a warning, not silently fall back"


def test_bad_llama_cpp_lib_warns_once(tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "_warned_explicit_lib", False)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = _Capture()
    _loader.logger.addHandler(h)
    try:
        _loader.runtime_binary_dir()
        _loader.runtime_binary_dir()
        _loader.runtime_binary_dir()
    finally:
        _loader.logger.removeHandler(h)

    hits = [m for m in records if "LLAMA_CPP_LIB" in m]
    assert len(hits) == 1, f"the warning must fire once per process, got {len(hits)}"


# --------------------------------------------------------------------------- #
#  A broken localm_llama_runtime install warns, but a simply-not-installed one
#  (the normal pre-`setup-llama` state) stays silent
# --------------------------------------------------------------------------- #

def test_broken_llama_runtime_warns(monkeypatch):
    from localm.inference.backends.llamacpp import _loader

    fake = types.ModuleType("localm_llama_runtime")   # no lib_dir() attribute
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", fake)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = _Capture()
    _loader.logger.addHandler(h)
    try:
        _loader.runtime_binary_dir()
    finally:
        _loader.logger.removeHandler(h)

    assert any("localm_llama_runtime" in m and "broken" in m for m in records), \
        "an installed-but-broken localm_llama_runtime must warn, not silently fall back"


def test_broken_llama_runtime_warning_latched_not_repeated(monkeypatch):
    """The broken-install warning must fire at WARNING once per distinct
    message, not on every _candidate_dirs() call - the config read and the
    directory glob happen on every resolution, but the warning about a
    condition that has not changed must not."""
    from localm.inference.backends.llamacpp import _loader

    # A prior test in this module (or a prior run of this one) may have
    # already warned about the exact same broken-runtime message and left the
    # latch set, which would make even this test's FIRST call read as a
    # repeat. Start from a clean latch, same as _reset_runtime_warning_state
    # does for the sibling LLAMA_CPP_LIB latch below.
    monkeypatch.setattr(_loader, "_last_warned_broken_runtime", None, raising=False)
    monkeypatch.setattr(_loader, "_last_broken_runtime_warning", None, raising=False)

    fake = types.ModuleType("localm_llama_runtime")   # no lib_dir() attribute
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", fake)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    h = _Capture()
    _loader.logger.addHandler(h)
    try:
        _loader._candidate_dirs()
        _loader._candidate_dirs()
    finally:
        _loader.logger.removeHandler(h)

    warnings = [r for r in records
               if r.levelno == logging.WARNING and "broken" in r.getMessage()]
    assert len(warnings) == 1, \
        f"the broken-runtime warning must fire once per distinct message, got {len(warnings)}"
    assert _loader._last_broken_runtime_warning is not None, \
        "the warning text must stay available to last_runtime_resolution_warning() " \
        "even once the WARNING log line itself is no longer repeated"


def test_missing_llama_runtime_stays_silent(monkeypatch):
    from localm.inference.backends.llamacpp import _loader

    monkeypatch.setitem(sys.modules, "localm_llama_runtime", None)  # simulates ImportError
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = _Capture()
    _loader.logger.addHandler(h)
    try:
        _loader.runtime_binary_dir()
    finally:
        _loader.logger.removeHandler(h)

    assert records == [], \
        "a simply-not-yet-installed runtime wheel is the normal pre-setup state, not a warning"


# --------------------------------------------------------------------------- #
#  last_runtime_resolution_warning() surfaces the same warnings beyond --debug
# --------------------------------------------------------------------------- #

def _reset_runtime_warning_state(monkeypatch, _loader):
    monkeypatch.setattr(_loader, "_warned_explicit_lib", False)
    monkeypatch.setattr(_loader, "_last_broken_runtime_warning", None, raising=False)
    monkeypatch.setattr(_loader, "_last_explicit_lib_warning", None, raising=False)


def test_last_runtime_resolution_warning_none_by_default(monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    assert _loader.last_runtime_resolution_warning() is None


def test_last_runtime_resolution_warning_reflects_bad_llama_cpp_lib(tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))

    _loader.runtime_binary_dir()

    warning = _loader.last_runtime_resolution_warning()
    assert warning and "LLAMA_CPP_LIB" in warning


def test_last_runtime_resolution_warning_reflects_broken_runtime(monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    fake = types.ModuleType("localm_llama_runtime")   # no lib_dir() attribute
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", fake)

    _loader.runtime_binary_dir()

    warning = _loader.last_runtime_resolution_warning()
    assert warning and "broken" in warning


def test_last_runtime_resolution_warning_combines_both(tmp_path, monkeypatch):
    """NEGATIVE-adjacent: both conditions can be true at once (a broken wheel AND
    a bad override), and neither must silently drop the other."""
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))
    fake = types.ModuleType("localm_llama_runtime")
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", fake)

    _loader.runtime_binary_dir()

    warning = _loader.last_runtime_resolution_warning()
    assert warning and "LLAMA_CPP_LIB" in warning and "broken" in warning


def test_last_runtime_resolution_warning_stays_none_when_runtime_simply_absent(monkeypatch):
    """NEGATIVE CASE: the normal pre-`setup-llama` state must not manufacture a
    warning, matching test_missing_llama_runtime_stays_silent."""
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", None)

    _loader.runtime_binary_dir()

    assert _loader.last_runtime_resolution_warning() is None


def test_last_runtime_resolution_warning_clears_when_the_runtime_is_fixed(monkeypatch):
    """A later CLEAN resolution must clear a stale broken-install warning -
    otherwise a reinstalled localm_llama_runtime still reads as broken."""
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    broken = types.ModuleType("localm_llama_runtime")   # no lib_dir() attribute
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", broken)
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is not None

    fixed = types.ModuleType("localm_llama_runtime")
    fixed.LIB_DIR = "not-provisioned"
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", fixed)
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is None


def test_last_runtime_resolution_warning_clears_when_llama_cpp_lib_is_unset(tmp_path, monkeypatch):
    """Unsetting a bad LLAMA_CPP_LIB override must clear its warning - otherwise
    the message keeps describing an override that no longer applies."""
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is not None

    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is None


def test_last_runtime_resolution_warning_clears_when_llama_cpp_lib_is_fixed(tmp_path, monkeypatch):
    """Pointing LLAMA_CPP_LIB at a directory that DOES contain the library must
    clear a stale warning from an earlier bad value."""
    from localm.inference.backends.llamacpp import _loader
    _reset_runtime_warning_state(monkeypatch, _loader)
    monkeypatch.setenv("LLAMA_CPP_LIB", str(tmp_path / "nope" / "llama.dll"))
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is not None

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / _loader.lib_filename()).write_bytes(b"")
    monkeypatch.setenv("LLAMA_CPP_LIB", str(good_dir / _loader.lib_filename()))
    _loader.runtime_binary_dir()
    assert _loader.last_runtime_resolution_warning() is None
