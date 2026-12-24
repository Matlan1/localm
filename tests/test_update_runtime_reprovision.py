# SPDX-License-Identifier: AGPL-3.0-or-later
"""Applying an update brings the native llama.cpp runtime to the release's pin:
the decision (staged pins vs the installed marker, the user's pin or "latest"
choice, amd-rocm's own build), the re-provision after the swap, a runtime held
by another process (nothing changed, finished on the next start), a failed
re-provision (previous runtime put back, never reported as success), and a
rollback that restores the runtime it replaced."""

import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from localm import _apply_update as au
from localm import _version, updater, updater_runtime
from localm.bugreport import LocalmError
from tests._old_client_update import old_client_update
from tests._net_config import set_config
from tests._update_signing import envelope, keyset
from localm.setup_llama import card_family

pytestmark = pytest.mark.real_runtime_update

_PRIV = Ed25519PrivateKey.generate()
_RECOVERY = [Ed25519PrivateKey.generate() for _ in range(3)]

_PINS_031 = ('_ROCM_TAG = "b1349"\n_ROCM_CPU_TAG = "b11719"\n'
             '_ROCM_BUILD = f"{_ROCM_TAG}-cpu-{_ROCM_CPU_TAG}"\n_PINNED_TAG = "b11757"\n')
_PINS_032 = ('_ROCM_TAG = "b1355"\n_ROCM_CPU_TAG = "b11908"\n'
             '_ROCM_BUILD = f"{_ROCM_TAG}-cpu-{_ROCM_CPU_TAG}"\n_PINNED_TAG = "b11928"\n')
_BIG = 70 * 1024


def _lib(root: Path) -> Path:
    return root / au.RUNTIME_LIB


def _provision(root: Path, backend: str, build, dll: bytes = b"old-dll") -> Path:
    """A provisioned runtime dir with a real marker, a library and the sentinel."""
    lib = _lib(root)
    lib.mkdir(parents=True, exist_ok=True)
    (lib / ".gitkeep").write_text("", encoding="utf-8")
    (lib / "llama.dll").write_bytes(dll * (_BIG // len(dll) + 1))
    (lib / ".localm-backend").write_text(f"{backend} {build}" if build else backend,
                                         encoding="utf-8")
    return lib


def _tree(root: Path, pins: str = _PINS_032, version: str = "0.3.2") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "localm" / "setup_llama").mkdir(parents=True, exist_ok=True)
    (root / "localm" / "setup_llama" / "pins.py").write_text(pins, encoding="utf-8")
    (root / "localm" / "setup_llama" / "cli.py").write_text('opt = "--keep-choice"\n',
                                                             encoding="utf-8")
    (root / "VERSION").write_text(version, encoding="utf-8")
    return root


def _fake_setup_llama(root: Path, build: str, *, backend=None, rc=0, calls=None):
    """A runner standing in for the `setup-llama` child: clears the runtime dir
    the way setup-llama does, then writes a new library and marker."""
    def run(cmd):
        if calls is not None:
            calls.append(list(cmd))
        if "setup-llama" not in cmd:
            return 0
        lib = _lib(root)
        for f in lib.iterdir():
            if f.is_file() and f.name not in (".gitkeep",):
                f.unlink()
        (lib / "llama.dll").write_bytes(b"new-dll" * (_BIG // 7 + 1))
        if rc == 0:
            used = backend or cmd[cmd.index("--backend") + 1]
            (lib / ".localm-backend").write_text(f"{used} {build}", encoding="utf-8")
        return rc
    return run


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """A data dir and a mutable config (the user's runtime pin goes here)."""
    conf = {"bugreport_upload_url": "https://w"}
    set_config(monkeypatch, lambda: conf)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    return conf


# ------------------------------- the decision --------------------------------

def test_staged_pins_reads_the_pins_file_as_text(tmp_path):
    pins = updater_runtime.staged_pins(_tree(tmp_path / "s"))
    assert pins == {"pinned_tag": "b11928", "macos_x64_tag": None, "hip_linux_tag": None, "rocm_tag": "b1355",
                    "rocm_cpu_tag": "b11908", "rocm_build": "b1355-cpu-b11908"}


def test_staged_pins_of_an_older_single_file_layout(tmp_path):
    root = tmp_path / "s"
    (root / "localm").mkdir(parents=True)
    (root / "localm" / "setup_llama.py").write_text(
        'X = 1\n_ROCM_TAG = "b1288"\n_PINNED_TAG = "b9000"\n', encoding="utf-8")
    pins = updater_runtime.staged_pins(root)
    assert pins["pinned_tag"] == "b9000"
    assert pins["rocm_build"] == "b1288", "before _ROCM_BUILD the marker recorded _ROCM_TAG"


def test_a_newer_upstream_pin_reprovisions_the_installed_backend(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "vulkan", "b11757")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert (p["reprovision"], p["backend"], p["current"], p["target"]) == (
        True, "vulkan", "b11757", "b11928")
    assert "b11757 to b11928" in p["note"]


def test_the_same_pin_needs_nothing(tmp_path, cfg):
    inst = _tree(tmp_path / "inst")
    _provision(inst, "vulkan", "b11928")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False and p["note"] is None


def test_amd_rocm_compares_its_own_build_not_the_upstream_pin(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "amd-rocm", "b1349-cpu-b11719")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is True
    assert p["target"] == "b1355-cpu-b11908"


def test_amd_rocm_whose_overlay_failed_for_the_staged_tag_is_current(tmp_path, cfg):
    inst = _tree(tmp_path / "inst")
    lib = _provision(inst, "amd-rocm", "b1355")
    (lib / ".localm-cpu-overlay-failed").write_text('{"tag": "b11908"}', encoding="utf-8")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is False
    (lib / ".localm-cpu-overlay-failed").write_text('{"tag": "b11719"}', encoding="utf-8")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is True


def _without_kernel_packs(lib: Path) -> Path:
    """The amd-rocm layout an earlier setup left: rocm_kpack.dll, no .kpack/."""
    (lib / "rocm_kpack.dll").write_bytes(b"kpack")
    return lib


def test_amd_rocm_at_the_pin_without_kernel_packs_is_reprovisioned(tmp_path, cfg):
    inst = _tree(tmp_path / "inst")
    _without_kernel_packs(_provision(inst, "amd-rocm", "b1355-cpu-b11908"))
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert (p["reprovision"], p["kernel_packs"], p["current"], p["target"]) == (
        True, True, "b1355-cpu-b11908", "b1355-cpu-b11908")
    assert p["note"] == ("re-provisions the amd-rocm runtime b1355-cpu-b11908 to add the "
                         "ROCm kernel packs an earlier setup left out")


@pytest.mark.parametrize("state", ["packs", "marker", "no rocm_kpack"])
def test_amd_rocm_at_the_pin_with_its_kernel_packs_needs_nothing(tmp_path, cfg, state):
    """Packs present, a setup that already copied them (its marker), or a build
    without rocm_kpack."""
    inst = _tree(tmp_path / "inst")
    lib = _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    if state != "no rocm_kpack":
        _without_kernel_packs(lib)
    if state == "packs":
        (lib / ".kpack").mkdir()
        (lib / ".kpack" / "blas_lib_gfx1030.kpack").write_bytes(b"pack")
    elif state == "marker":
        (lib / ".localm-kernel-packs").write_text("1\n", encoding="utf-8")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False and p["note"] is None and p["kernel_packs"] is False


def test_a_failed_overlay_build_without_kernel_packs_is_a_kernel_pack_repair(tmp_path, cfg):
    """b1355 with the overlay failed for this release's CPU tag counts as this
    release's build, so the kernel packs are the only reason to re-provision."""
    inst = _tree(tmp_path / "inst")
    lib = _without_kernel_packs(_provision(inst, "amd-rocm", "b1355"))
    (lib / ".localm-cpu-overlay-failed").write_text('{"tag": "b11908"}', encoding="utf-8")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert (p["reprovision"], p["kernel_packs"], p["current"]) == (True, True, "b1355")
    assert "to add the ROCm kernel packs" in p["note"]


def test_an_older_build_without_kernel_packs_names_the_build_change(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    _without_kernel_packs(_provision(inst, "amd-rocm", "b1349-cpu-b11719"))
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert (p["reprovision"], p["kernel_packs"]) == (True, False)
    assert "b1349-cpu-b11719 to b1355-cpu-b11908" in p["note"]


def test_a_user_pin_is_kept_and_named(tmp_path, cfg):
    cfg["llama_runtime_pin"] = "b11600"
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "vulkan", "b11600")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False
    assert p["note"] == "kept your pinned llama.cpp build b11600; this release ships b11928"


def test_a_pin_does_not_apply_to_amd_rocm(tmp_path, cfg):
    cfg["llama_runtime_pin"] = "b11600"
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "amd-rocm", "b1349-cpu-b11719")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is True


def test_tracking_latest_is_kept_without_a_network_call(tmp_path, cfg, monkeypatch):
    cfg["llama_runtime_pin"] = "latest"
    import localm.setup_llama as sl
    monkeypatch.setattr(sl, "_latest_tag", lambda: pytest.fail("no network for the update"))
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "vulkan", "b11999")
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False
    assert "follow upstream's newest" in p["note"] and "b11928" in p["note"]


def test_an_unrecorded_build_is_left_alone_and_said(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    _provision(inst, "vulkan", None)
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False
    assert "does not record its build" in p["note"]
    assert "localm setup-llama --backend vulkan --force" in p["note"]


def test_nothing_provisioned_needs_nothing(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    p = updater_runtime.plan(_tree(tmp_path / "s"), inst)
    assert p["reprovision"] is False and p["note"] is None


def test_check_runtime_update_and_the_updater_share_one_target(tmp_path, cfg, monkeypatch):
    import localm.setup_llama as sl
    from localm.setup_llama import versions
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: _lib(tmp_path / "inst"))
    _provision(tmp_path / "inst", "vulkan", "b11757")
    assert versions.check_runtime_update()["target"] == versions.runtime_target("vulkan")[0]
    assert versions.runtime_target("amd-rocm", pin="b1")[1] == "release"
    assert versions.runtime_target("vulkan", pin="b1") == ("b1", "pin")
    assert versions.runtime_target("vulkan", tracking=True) == (None, "latest")


# ------------------------------ apply end to end -----------------------------

def _zip(version, files, deps='"click"'):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("VERSION", version)
        z.writestr("pyproject.toml", f'[project]\nname = "localm"\ndependencies = [{deps}]\n')
        z.writestr("uv.lock", "version = 1\n")
        z.writestr("localm/__init__.py", f"# {version}")
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def _download(data):
    def opener(url, headers, timeout, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return opener


@pytest.fixture
def install(tmp_path, cfg, monkeypatch):
    """An install at 0.3.1 with its pins and the amd-rocm b1349 runtime provisioned."""
    monkeypatch.setattr(updater, "_PINNED_KEYSET", keyset(1, [_PRIV], _RECOVERY))
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.1")
    inst = _tree(tmp_path / "inst", _PINS_031, "0.3.1")
    (inst / "localm" / "__init__.py").write_text("# 0.3.1", encoding="utf-8")
    (inst / "pyproject.toml").write_text(
        '[project]\nname = "localm"\ndependencies = ["click"]\n', encoding="utf-8")
    _provision(inst, "amd-rocm", "b1349-cpu-b11719")
    return inst


def _release(version="0.3.2", pins=_PINS_032, extra=None, deps='"click"'):
    files = {"localm/setup_llama/pins.py": pins,
             "localm/setup_llama/cli.py": 'opt = "--keep-choice"\n'}
    files.update(extra or {})
    data = _zip(version, files, deps)
    return data, envelope(data, [_PRIV])


def _marker(inst):
    return (_lib(inst) / ".localm-backend").read_text(encoding="utf-8")


def test_the_server_defers_the_reprovision_to_its_restart(install):
    data, sig = _release()
    res = old_client_update(install, data, runner=lambda c: pytest.fail(f"unexpected step {c}"),
                            defer=True)
    assert res["runtime"] is None
    pending = updater_runtime.read_pending()
    assert (pending["backend"], pending["target"]) == ("amd-rocm", "b1355-cpu-b11908")
    status = updater_runtime.finish_pending(
        root=install, runner=_fake_setup_llama(install, "b1355-cpu-b11908"))
    assert status["state"] == "updated"
    assert updater_runtime.read_pending() is None


def test_rollback_restores_the_runtime_the_update_replaced(install):
    data, sig = _release()
    old_client_update(install, data, runner=_fake_setup_llama(install, 'b1355-cpu-b11908'))
    assert _marker(install) == "amd-rocm b1355-cpu-b11908"
    updater.rollback_last(installed=install)
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.1"
    assert _marker(install) == "amd-rocm b1349-cpu-b11719"
    assert (_lib(install) / "llama.dll").read_bytes().startswith(b"old-dll")


# ------------------------- a runtime held by a process -----------------------

def _hold(path: Path):
    """A real second process holding *path* the way a loaded runtime is held:
    loaded as a DLL on Windows, mapped on Linux."""
    if sys.platform == "win32":
        code = ("import ctypes, os, sys; ctypes.CDLL(sys.argv[1]); "
                "print('ready', os.getpid(), flush=True); sys.stdin.read()")
    else:
        code = ("import mmap, sys; f = open(sys.argv[1], 'rb'); "
                "m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); import os; "
                "print('ready', os.getpid(), flush=True); sys.stdin.read()")
    p = subprocess.Popen([sys.executable, "-I", "-c", code, str(path)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    word, pid = p.stdout.readline().split()
    assert word == "ready"
    p.holder_pid = int(pid)
    return p


def _hold_foreign(path: Path):
    """Like :func:`_hold`, but the holder's parent has exited, so it is not a
    descendant of this process: a process of another program."""
    code = ("import ctypes, os, sys; ctypes.CDLL(sys.argv[1]); "
            "print('ready', os.getpid(), flush=True); sys.stdin.read()")
    if sys.platform != "win32":
        code = ("import mmap, os, sys; f = open(sys.argv[1], 'rb'); "
                "m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); "
                "print('ready', os.getpid(), flush=True); sys.stdin.read()")
    return _detached(code, str(path))


def _detached(code: str, *args):
    """Run *code* in a Python whose parent has exited; it shares this test's
    pipes. Returns the Popen of the parent, with ``holder_pid`` and ``words``
    (the child's first line)."""
    launch = ("import subprocess, sys; "
              "subprocess.Popen([sys.executable, '-I', '-c'] + sys.argv[1:])")
    p = subprocess.Popen([sys.executable, "-I", "-c", launch, code, *args],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    words = p.stdout.readline().split()
    assert words and words[0] == "ready", words
    p.wait(timeout=30)
    p.words = words
    p.holder_pid = int(words[1])
    return p


def _alive(pid: int) -> bool:
    from localm import install_manifest
    return any(row[0] == pid for row in install_manifest.list_processes())


def _release_hold(p):
    p.stdin.close()
    p.wait(timeout=30)
    for pid in getattr(p, "pids", [getattr(p, "holder_pid", None)]):
        if pid and _alive(pid):
            from localm import install_manifest
            install_manifest._stop(pid, timeout=10)


def _real_library(lib: Path) -> Path:
    """Put a real loadable library at lib/llama.dll."""
    if sys.platform == "win32":
        import _socket
        src = Path(_socket.__file__)
    else:
        src = Path(sys.executable).resolve()
    dst = lib / "llama.dll"
    dst.write_bytes(src.read_bytes())
    return dst


def test_the_restart_boot_does_not_start_a_download(install, monkeypatch):
    data, sig = _release()
    old_client_update(install, data, defer=True)
    from localm.cli import _core
    monkeypatch.setattr(updater, "repo_root", lambda: install)
    monkeypatch.setenv("LOCALM_RESTART_IN_PROGRESS", "1")
    monkeypatch.setenv("LOCALM_UPDATE_STEPS_DONE", "1")
    monkeypatch.setenv("LOCALM_FINISH_UPDATE_AFTER_START", "")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("no provision"))
    _core._update_steps_at_start("gui")
    assert updater_runtime.read_pending() is not None
    assert os.environ["LOCALM_FINISH_UPDATE_AFTER_START"] == "1"


@pytest.mark.skipif(not (sys.platform == "win32" or sys.platform.startswith("linux")),
                    reason="holder detection covers Windows and Linux")
def test_a_foreign_holder_refuses_the_rollback_with_nothing_changed(install):
    data, sig = _release()
    old_client_update(install, data, runner=_fake_setup_llama(install, 'b1355-cpu-b11908'))
    held = _real_library(_lib(install))
    before = au._tree_signature(_lib(install))
    holder = _hold_foreign(held)
    try:
        with pytest.raises(LocalmError) as ei:
            updater.rollback_last(installed=install)
        assert _alive(holder.holder_pid)
    finally:
        _release_hold(holder)
    assert "nothing was rolled back" in ei.value.summary
    assert f"pid {holder.holder_pid}" in ei.value.reason
    assert au._tree_signature(_lib(install)) == before
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.2", \
        "the code is left as it was"


def test_the_restart_path_carries_out_a_pending_reprovision(install, monkeypatch):
    data, sig = _release()
    old_client_update(install, data, defer=True)
    import localm.inference.backends.llamacpp._loader as loader
    import localm.inference.http_server as hs
    stopped = []
    monkeypatch.setattr(loader, "stop_probe_daemon", lambda *a, **k: stopped.append(1))
    monkeypatch.setattr(updater, "repo_root", lambda: install)
    fake = _fake_setup_llama(install, "b1355-cpu-b11908")
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, fake(cmd)))
    hs._finish_pending_runtime_update()
    assert stopped == [1]
    assert _marker(install) == "amd-rocm b1355-cpu-b11908"
    assert updater_runtime.last_status()["state"] == "updated"


def test_a_runtime_step_that_rolls_the_update_back_stays_visible_with_what_to_do(install,
                                                                                 monkeypatch):
    from localm import updater_parts
    data, sig = _release()
    old_client_update(install, data, defer=True)
    import localm.inference.http_server as hs
    monkeypatch.setattr(updater, "repo_root", lambda: install)
    monkeypatch.setattr(updater_runtime, "_runtime_loads",
                        lambda lib, backend, sl: (False, "the restored runtime does not load"))
    fake = _fake_setup_llama(install, "b1355-cpu-b11908", rc=1)
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, fake(cmd)))
    assert hs._finish_pending_runtime_update() is True
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.1"
    steps = updater_parts.installed_parts(install)["last_steps"]
    assert len(steps) == 1, "a note both parts recorded is listed once"
    note = steps[0]["note"]
    assert "NOT updated" in note and "setup-llama exited 1" in note
    assert "To try again" in note and "Update now" in note
    assert "--force" not in note, "the command of the version rolled back from is not offered"


def test_a_later_failed_step_is_named_after_a_rollback_that_restores_the_runtime(install,
                                                                                 monkeypatch):
    from localm import updater_components, updater_parts
    data, sig = _release()
    old_client_update(install, data, defer=True)
    monkeypatch.setattr(updater, "repo_root", lambda: install)
    fake = _fake_setup_llama(install, "b1355-cpu-b11908")
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, fake(cmd)))
    assert updater_runtime.finish_pending()["state"] == "updated"
    (updater._updates_dir() / updater_components.STATUS_FILE).write_text(json.dumps(
        {"state": "failed", "components": [], "note": "the PyTorch stack was not updated",
         "error": "uv exited 2", "root": str(install), "version": "0.3.2",
         "at": time.time()}), encoding="utf-8")
    updater.rollback_last(installed=install)
    notes = [s["note"] for s in updater_parts.installed_parts(install)["last_steps"]]
    assert any("the PyTorch stack was not updated" in n and "To try again" in n for n in notes)


# ------------------------------------ doctor ---------------------------------

def test_doctor_flags_a_runtime_behind_the_release_pin(tmp_path, cfg, monkeypatch):
    import localm.setup_llama as sl
    import importlib
    doctor = importlib.import_module("localm.cli.doctor")
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: _lib(tmp_path / "inst"))
    _provision(tmp_path / "inst", "vulkan", "b11000")
    out = io.StringIO()
    from rich.console import Console
    monkeypatch.setattr(doctor, "console", Console(file=out, width=300))
    doctor._check_runtime_matches_release("b11000")
    text = out.getvalue()
    _PINNED_TAG = sl.machine_release_tag()
    assert f"ships llama.cpp build {_PINNED_TAG} for vulkan, but b11000" in text
    assert "localm setup-llama --backend vulkan --force" in text
    out.truncate(0)
    out.seek(0)
    doctor._check_runtime_matches_release(_PINNED_TAG)
    assert "ships" not in out.getvalue()


def test_pending_marker_round_trip(tmp_path, cfg):
    updater_runtime.write_pending({"backend": "vulkan", "current": "a", "target": "b",
                                   "pins": {}}, root=tmp_path, version="9")
    data = updater_runtime.read_pending()
    assert (data["backend"], data["from"], data["target"]) == ("vulkan", "a", "b")
    assert json.loads((updater._updates_dir() / updater_runtime.PENDING_FILE)
                      .read_text(encoding="utf-8"))["version"] == "9"
    updater_runtime.clear_pending()
    assert updater_runtime.read_pending() is None


# ------------------------------- first-start catch-up --------------------------

def _start(install, monkeypatch, command="gui", rc=0, calls=None, build="b1355-cpu-b11908"):
    """Run the CLI start hook for *command* on *install*, with `setup-llama` as
    the fake child (exit *rc*)."""
    from localm.cli import _core
    fake = _fake_setup_llama(install, build, rc=rc, calls=calls)
    monkeypatch.setattr(updater, "repo_root", lambda: install)
    monkeypatch.delenv("LOCALM_RESTART_IN_PROGRESS", raising=False)
    monkeypatch.delenv("LOCALM_UPDATE_STEPS_DONE", raising=False)
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, fake(cmd)))
    _core._finish_pending_runtime_update(command)


@pytest.fixture(autouse=True)
def _card_unread(monkeypatch):
    """The card in the machine is not read: a started process would show in the calls these tests assert."""
    monkeypatch.setattr(card_family, "current_family", lambda backend: "")


@pytest.fixture
def updated_by_an_old_updater(tmp_path, cfg, monkeypatch):
    """An install whose code is this release (pins b1355) but whose runtime is
    still the b1349 build an older updater left in place: no pending marker."""
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.2")
    inst = _tree(tmp_path / "inst", _PINS_032, "0.3.2")
    _provision(inst, "amd-rocm", "b1349-cpu-b11719")
    return inst


def test_first_start_brings_a_runtime_an_old_updater_left_behind_to_the_pin(
        updated_by_an_old_updater, monkeypatch):
    inst = updated_by_an_old_updater
    calls = []
    _start(inst, monkeypatch, calls=calls)
    assert [c for c in calls if "setup-llama" in c], calls
    assert _marker(inst) == "amd-rocm b1355-cpu-b11908"
    assert updater_runtime.read_pending() is None
    calls.clear()
    _start(inst, monkeypatch, calls=calls)
    assert calls == [], "a current runtime is left alone"


@pytest.mark.parametrize("archive_has_packs", [True, False])
def test_first_start_adds_missing_kernel_packs_once(tmp_path, cfg, monkeypatch,
                                                   archive_has_packs):
    """A runtime at this release's build whose setup left out .kpack/ is
    re-provisioned at the first start, and never again afterwards, also when the
    archive brought no packs."""
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.2")
    inst = _tree(tmp_path / "inst", _PINS_032, "0.3.2")
    lib = _without_kernel_packs(_provision(inst, "amd-rocm", "b1355-cpu-b11908"))
    fake = _fake_setup_llama(inst, "b1355-cpu-b11908")
    calls = []

    def setup_llama(cmd):
        calls.append(list(cmd))
        rc = fake(cmd)
        (lib / "rocm_kpack.dll").write_bytes(b"kpack")
        (lib / ".localm-kernel-packs").write_text("1\n", encoding="utf-8")
        if archive_has_packs:
            (lib / ".kpack").mkdir(exist_ok=True)
            (lib / ".kpack" / "blas_lib_gfx1030.kpack").write_bytes(b"pack")
        return rc

    from localm.cli import _core
    monkeypatch.setattr(updater, "repo_root", lambda: inst)
    monkeypatch.delenv("LOCALM_RESTART_IN_PROGRESS", raising=False)
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, setup_llama(cmd)))
    printed = []
    monkeypatch.setattr(_core.console, "print", lambda *a, **kw: printed.append(str(a[0])))
    _core._finish_pending_runtime_update("gui")
    out = "\n".join(printed)
    assert [c for c in calls if "setup-llama" in c], calls
    assert "add the ROCm kernel packs an earlier setup left out" in out
    assert "is installed; updating it" not in out
    assert updater_runtime.last_status()["state"] == "updated"
    calls.clear()
    _core._finish_pending_runtime_update("gui")
    assert calls == [], "a runtime that went through the new setup is left alone"


def test_first_start_retries_after_a_failure_and_keeps_the_old_runtime(
        updated_by_an_old_updater, monkeypatch):
    inst = updated_by_an_old_updater
    monkeypatch.setattr(updater_runtime, "_runtime_loads",
                        lambda lib, backend, sl: (False, "the restored runtime does not load"))
    before = au._tree_signature(_lib(inst))
    _start(inst, monkeypatch, rc=1)
    assert au._tree_signature(_lib(inst)) == before
    assert updater_runtime.last_status()["state"] == "failed"
    calls = []
    _start(inst, monkeypatch, calls=calls)
    assert [c for c in calls if "setup-llama" in c], "the next start tries again"
    assert _marker(inst) == "amd-rocm b1355-cpu-b11908"


def test_first_start_leaves_a_user_pin_and_a_custom_build(updated_by_an_old_updater, cfg,
                                                         monkeypatch):
    inst = updated_by_an_old_updater
    _provision(inst, "vulkan", "b11600")
    cfg["llama_runtime_pin"] = "b11600"
    _start(inst, monkeypatch, calls=[])
    assert _marker(inst) == "vulkan b11600"
    cfg.pop("llama_runtime_pin")
    _provision(inst, "custom", None)
    calls = []
    _start(inst, monkeypatch, calls=calls)
    assert calls == [] and _marker(inst) == "custom"


def test_first_start_only_for_commands_that_load_the_runtime(updated_by_an_old_updater,
                                                             monkeypatch):
    calls = []
    _start(updated_by_an_old_updater, monkeypatch, command="ps", calls=calls)
    assert calls == []
    assert updater_runtime.read_pending() is None


def test_a_pending_reprovision_of_a_rolled_back_version_is_dropped(install):
    data, sig = _release()
    old_client_update(install, data, defer=True)
    assert updater_runtime.read_pending()["version"] == "0.3.2"
    updater.rollback_last(installed=install)
    assert updater_runtime.finish_pending(
        root=install, runner=lambda c: pytest.fail(f"must not provision {c}")) is None
    assert updater_runtime.read_pending() is None
    assert _marker(install) == "amd-rocm b1349-cpu-b11719"


@pytest.mark.skipif(not (sys.platform == "win32" or sys.platform.startswith("linux")),
                    reason="holder detection covers Windows and Linux")
def test_a_runtime_released_while_waiting_is_reprovisioned(install):
    import threading
    held = _real_library(_lib(install))
    data, sig = _release()
    old_client_update(install, data, defer=True)
    holder = _hold(held)
    threading.Timer(1.0, _release_hold, args=(holder,)).start()
    status = updater_runtime.finish_pending(
        root=install, runner=_fake_setup_llama(install, "b1355-cpu-b11908"), wait=30)
    assert status["state"] == "updated", status
    assert _marker(install) == "amd-rocm b1355-cpu-b11908"


# ------------------- this install's own processes are stopped -----------------

# The worker holds the library the way _hold does: loaded on Windows, mapped
# elsewhere.
_SERVER = (
    "import os, subprocess, sys\n"
    "load = ('ctypes.CDLL(sys.argv[1])' if sys.platform == 'win32' else\n"
    "        'f = open(sys.argv[1], \"rb\"); '\n"
    "        'm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)')\n"
    "worker = ('import ctypes, mmap, os, sys, time; ' + load + '; '\n"
    "          'print(os.getpid(), flush=True)\\nwhile True: time.sleep(1)')\n"
    "w = subprocess.Popen([sys.executable, '-I', '-c', worker, sys.argv[1]],\n"
    "                     stdout=subprocess.PIPE, text=True)\n"
    "wpid = w.stdout.readline().strip()\n"
    "print('ready', os.getpid(), wpid, flush=True)\n"
    "sys.stdin.read()\n")


def _background_server(install, home: Path):
    """A real localm-server stand-in registered in *home*'s instance registry,
    whose model worker (a real child process) holds the runtime's library.
    Neither is a descendant of this test process."""
    from datetime import datetime, UTC
    from localm import instances
    p = _detached(_SERVER, str(_lib(install) / "llama.dll"))
    assert len(p.words) == 3, f"the stand-in's worker did not start: {p.words}"
    server_pid, worker_pid = p.holder_pid, int(p.words[2])
    p.pids = [worker_pid, server_pid]
    iid = instances.new_instance_id()
    run = instances.run_dir(home)
    run.mkdir(parents=True, exist_ok=True)
    (run / f"{iid}.json").write_text(json.dumps({
        "instance_id": iid, "pid": server_pid, "port": 1, "host": "127.0.0.1",
        "root_dir": str(install), "mode": "api", "version": "0.3.1",
        "started": datetime.now(UTC).isoformat(), "token": "t"}), encoding="utf-8")
    assert any(h.get("pid") == worker_pid for h in updater_runtime.holders(_lib(install)))
    return p, server_pid, worker_pid, run / f"{iid}.json"


def _home():
    from localm.config import home_dir
    return home_dir()


@pytest.mark.skipif(sys.platform != "win32" and not sys.platform.startswith("linux"),
                    reason="holder detection covers Windows and Linux")
def test_the_rollback_stops_this_installs_background_server_and_restores_both(install):
    data, sig = _release()
    old_client_update(install, data, runner=_fake_setup_llama(install, 'b1355-cpu-b11908'))
    _real_library(_lib(install))
    server, server_pid, worker_pid, _entry = _background_server(install, _home())
    said = []
    try:
        updater.rollback_last(installed=install, say=said.append)
        assert not _alive(worker_pid) and not _alive(server_pid)
    finally:
        _release_hold(server)
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.1"
    assert _marker(install) == "amd-rocm b1349-cpu-b11719"
    assert said[0] == f"Stopping the background localm server (pid {server_pid})..."


@pytest.mark.skipif(sys.platform != "win32" and not sys.platform.startswith("linux"),
                    reason="holder detection covers Windows and Linux")
def test_a_rollback_from_the_half_state_brings_the_runtime_back_too(install):
    data, sig = _release()
    old_client_update(install, data, runner=_fake_setup_llama(install, 'b1355-cpu-b11908'))
    (install / "VERSION").write_text("0.3.1", encoding="utf-8")
    (install / "localm" / "__init__.py").write_text("# 0.3.1", encoding="utf-8")
    _real_library(_lib(install))
    server, _server_pid, _worker_pid, _entry = _background_server(install, _home())
    try:
        updater.rollback_last(installed=install)
    finally:
        _release_hold(server)
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.1"
    assert _marker(install) == "amd-rocm b1349-cpu-b11719"
    assert (_lib(install) / "llama.dll").read_bytes().startswith(b"old-dll")


def test_a_runtime_that_cannot_be_restored_leaves_the_code_too(install, monkeypatch):
    data, sig = _release()
    old_client_update(install, data, runner=_fake_setup_llama(install, 'b1355-cpu-b11908'))
    before = au._tree_signature(_lib(install))
    real = au.restore_runtime
    calls = []

    def failing_first(snapshot, lib):
        calls.append(Path(snapshot).name)
        return ["native runtime: simulated"] if len(calls) == 1 else real(snapshot, lib)
    monkeypatch.setattr(au, "restore_runtime", failing_first)
    with pytest.raises(LocalmError) as ei:
        updater.rollback_last(installed=install)
    assert "nothing was rolled back" in ei.value.summary
    assert au._tree_signature(_lib(install)) == before
    assert (install / "VERSION").read_text(encoding="utf-8") == "0.3.2"


# ------------------------- a release build that does not work -----------------

def test_the_kept_record_is_not_part_of_the_runtime_and_never_writes_into_a_snapshot(tmp_path):
    lib = _provision(tmp_path / "inst", "vulkan", "b11757")
    snap = tmp_path / "snap"
    au.snapshot_runtime(lib, snap)
    updater_runtime._record_kept(lib, "vulkan", "b11757", "b11928", "did not load")
    assert au.runtime_differs(lib, snap) is False
    twin = snap / updater_runtime.KEPT_RECORD
    import os
    os.link(lib / updater_runtime.KEPT_RECORD, twin)
    updater_runtime._record_kept(lib, "vulkan", "b11757", "b12000", "did not load")
    assert '"b11928"' in twin.read_text(encoding="utf-8")
    assert updater_runtime.kept_runtime(lib)["target"] == "b12000"


def test_a_kept_record_for_another_build_or_backend_does_not_stop_the_reprovision(tmp_path, cfg):
    inst = _tree(tmp_path / "inst", _PINS_031)
    lib = _provision(inst, "vulkan", "b11757")
    updater_runtime._record_kept(lib, "vulkan", "b11000", "b11928", "did not load")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is True
    updater_runtime._record_kept(lib, "cuda", "b11757", "b11928", "did not load")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is True
    updater_runtime._record_kept(lib, "vulkan", "b11757", "b11928", "did not load")
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is False


def test_the_load_check_loads_this_installs_library_through_the_probe(tmp_path):
    from types import SimpleNamespace
    seen = {}
    sl = SimpleNamespace(
        _lib_name=lambda: "llama.lib-under-test",
        _native_gpu_loads_ok=lambda env=None: seen.update(gpu=env["LLAMA_CPP_LIB"]) or (True, ""),
        _native_loads_ok=lambda env=None: seen.update(cpu=env["LLAMA_CPP_LIB"]) or loads[0])
    loads = [(True, "")]
    lib = tmp_path / "lib"
    lib.mkdir()
    ok, why = updater_runtime._runtime_loads(lib, "cuda", sl)
    assert ok is False and "llama.lib-under-test is missing" in why and seen == {}
    (lib / "llama.lib-under-test").write_bytes(b"x")
    assert updater_runtime._runtime_loads(lib, "cuda", sl) == (True, "")
    loads[0] = (False, "no")
    assert updater_runtime._runtime_loads(lib, "cpu", sl) == (False, "no")
    assert updater_runtime._runtime_loads(lib, "cuda", sl) == (False, "no")
    library = str(lib / "llama.lib-under-test")
    assert seen == {"gpu": library, "cpu": library}


@pytest.mark.parametrize("state, stops", [("failed", True), ("waiting", True), ("kept", False),
                                           ("updated", False), ("current", False)])
def test_only_failed_and_waiting_stop_an_update(state, stops):
    assert updater_runtime.failed({"state": state}) is stops
    assert updater_runtime.failed(None) is False


def test_doctor_names_a_kept_runtime_and_how_to_try_again(tmp_path, cfg, monkeypatch):
    import importlib
    import localm.setup_llama as sl
    _PINNED_TAG = sl.machine_release_tag()
    doctor = importlib.import_module("localm.cli.doctor")
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: _lib(tmp_path / "inst"))
    lib = _provision(tmp_path / "inst", "vulkan", "b11000")
    updater_runtime._record_kept(lib, "vulkan", "b11000", _PINNED_TAG, "the load test failed")
    out = io.StringIO()
    from rich.console import Console
    monkeypatch.setattr(doctor, "console", Console(file=out, width=300))
    doctor._check_runtime_matches_release("b11000")
    text = out.getvalue()
    assert (f"kept the vulkan runtime b11000: this release's {_PINNED_TAG} did not work here "
            "(the load test failed)") in text
    assert "to try it again: localm setup-llama --backend vulkan --force" in text
    assert "ships llama.cpp build" not in text


def test_the_kept_record_names_the_build_read_from_the_restored_runtime(tmp_path, cfg,
                                                                       monkeypatch):
    inst = _tree(tmp_path / "inst")
    lib = _provision(inst, "vulkan", "b11757")
    pending = {"backend": "vulkan", "current": None, "target": "b11928",
               "pins": updater_runtime.staged_pins(inst)}
    updater_runtime.write_pending(pending, root=inst, version="0.3.2")
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda lib, backend, sl: (True, ""))
    st = updater_runtime.finish_pending(
        root=inst, runner=_fake_setup_llama(inst, "b11928", backend="cpu"), wait=0)
    assert st["state"] == "kept", st
    assert updater_runtime.kept_runtime(lib)["kept"] == "b11757"
    assert "kept the vulkan runtime b11757" in st["note"]
    assert updater_runtime.plan(inst, inst)["reprovision"] is False


def test_a_restored_runtime_with_no_recorded_build_is_kept_and_names_how_to_try_again(
        tmp_path, cfg, monkeypatch):
    inst = _tree(tmp_path / "inst")
    lib = _provision(inst, "vulkan", None)
    pending = {"backend": "vulkan", "current": None, "target": "b11928",
               "pins": updater_runtime.staged_pins(inst)}
    updater_runtime.write_pending(pending, root=inst, version="0.3.2")
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda lib, backend, sl: (True, ""))
    st = updater_runtime.finish_pending(
        root=inst, runner=_fake_setup_llama(inst, "b11928", backend="cpu"), wait=0)
    assert st["state"] == "kept", st
    assert updater_runtime.kept_runtime(lib) is None
    assert "did not work here" in st["note"] and "To try it again: " in st["note"]
    assert "could not be installed" not in st["note"]
    assert "tried again on the next start" not in st["note"]
    assert updater_runtime.plan(inst, inst)["reprovision"] is False


def test_a_missing_visual_cpp_runtime_does_not_roll_the_runtime_back(install):
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    data, sig = _release()
    old_client_update(install, data, defer=True)
    placed = _fake_setup_llama(install, "b1355-cpu-b11908")

    def run(cmd):
        placed(cmd)
        return VC_RUNTIME_ABSENT_EXIT
    status = updater_runtime.finish_pending(root=install, runner=run)
    assert status["state"] == "updated", status
    assert "Microsoft Visual C++ Redistributable" in status["note"]
    assert "localm setup-llama" in status["note"]
    assert _marker(install) == "amd-rocm b1355-cpu-b11908"


# ------------------------------ an Intel Mac ----------------------------------
# Every decision about "this release's build" gives an Intel Mac _MACOS_X64_TAG.

_PINS_OLD_MAC = '_ROCM_TAG = "b1400"\n_ROCM_CPU_TAG = "b13029"\n_PINNED_TAG = "b13029"\n'
_PINS_NEW_MAC = ('_ROCM_TAG = "b1404"\n_ROCM_CPU_TAG = "b13170"\n_PINNED_TAG = "b13361"\n'
                 '_MACOS_X64_TAG = "b13170"\n')


@pytest.fixture
def mac(monkeypatch):
    """This process runs as macOS on *mac.arch* ("x64" unless a test changes it)."""
    from localm import hwdetect

    class Mac:
        arch = "x64"
    m = Mac()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: m.arch)
    return m


def test_staged_pins_reads_the_intel_mac_tag(tmp_path):
    pins = updater_runtime.staged_pins(_tree(tmp_path / "s", _PINS_NEW_MAC))
    assert (pins["pinned_tag"], pins["macos_x64_tag"]) == ("b13361", "b13170")


@pytest.mark.parametrize("arch, want", [("x64", "b13170"), ("arm64", "b13361")])
def test_an_update_from_b13029_targets_the_intel_mac_tag_on_an_intel_mac(
        tmp_path, cfg, mac, arch, want):
    mac.arch = arch
    inst = _tree(tmp_path / "inst", _PINS_OLD_MAC)
    _provision(inst, "cpu", "b13029")
    p = updater_runtime.plan(_tree(tmp_path / "s", _PINS_NEW_MAC), inst)
    assert (p["reprovision"], p["target"], p["source"]) == (True, want, "release")


def test_a_staged_release_without_an_intel_mac_tag_targets_its_pinned_tag(tmp_path, cfg, mac):
    inst = _tree(tmp_path / "inst", _PINS_OLD_MAC)
    _provision(inst, "cpu", "b12939")
    p = updater_runtime.plan(_tree(tmp_path / "s", _PINS_OLD_MAC), inst)
    assert p["target"] == "b13029"


def test_an_intel_mac_on_its_tag_needs_nothing(tmp_path, cfg, mac):
    inst = _tree(tmp_path / "inst", _PINS_NEW_MAC)
    _provision(inst, "cpu", "b13170")
    assert updater_runtime.plan(_tree(tmp_path / "s", _PINS_NEW_MAC), inst)["reprovision"] is False


def test_a_reprovision_an_older_localm_planned_installs_the_intel_mac_tag(tmp_path, cfg, mac):
    inst = _tree(tmp_path / "inst", _PINS_NEW_MAC, "0.3.6")
    _provision(inst, "cpu", "b13029")
    updater_runtime.write_pending({"backend": "cpu", "current": "b13029", "target": "b13361",
                                   "pins": {"pinned_tag": "b13361"}}, root=inst, version="0.3.6")
    calls = []
    status = updater_runtime.finish_pending(
        root=inst, runner=_fake_setup_llama(inst, "b13170", calls=calls), env={}, wait=5)
    assert status["state"] == "updated", status
    assert status["to"] == "b13170"
    assert _marker(inst) == "cpu b13170"
    assert [c for c in calls if "setup-llama" in c]


def test_doctor_and_the_update_check_take_the_intel_mac_tag_as_current(tmp_path, cfg, mac,
                                                                         monkeypatch):
    import importlib

    import localm.setup_llama as sl
    from localm.setup_llama import versions
    from rich.console import Console
    doctor = importlib.import_module("localm.cli.doctor")
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: _lib(tmp_path / "inst"))
    out = io.StringIO()
    monkeypatch.setattr(doctor, "console", Console(file=out, width=300))
    _provision(tmp_path / "inst", "cpu", sl._MACOS_X64_TAG)
    assert versions.check_runtime_update()["newer"] is False
    doctor._check_runtime_matches_release(sl._MACOS_X64_TAG)
    assert "ships" not in out.getvalue()
    _provision(tmp_path / "inst", "cpu", "b13029")
    assert versions.check_runtime_update()["target"] == sl._MACOS_X64_TAG
    doctor._check_runtime_matches_release("b13029")
    assert f"ships llama.cpp build {sl._MACOS_X64_TAG} for cpu, but b13029" in out.getvalue()


# ------------------------------- hip on Linux ---------------------------------
# Every decision about "this release's build" gives hip on Linux _HIP_LINUX_TAG.

_PINS_OLD_HIP = '_ROCM_TAG = "b1404"\n_ROCM_CPU_TAG = "b13170"\n_PINNED_TAG = "b13029"\n'
_PINS_NEW_HIP = ('_ROCM_TAG = "b1415"\n_ROCM_CPU_TAG = "b13614"\n_PINNED_TAG = "b13683"\n'
                 '_HIP_LINUX_TAG = "b13361"\n')


@pytest.fixture
def linux(monkeypatch):
    """This process runs as x64 Linux; no graphics card is looked at."""
    from localm import hwdetect, setup_llama as sl
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    for name in ("replacement_backend", "foreign_build"):
        monkeypatch.setattr(sl, name, lambda *a, **k: "")
    monkeypatch.setattr(sl, "moved_card", lambda *a, **k: None)
    monkeypatch.setattr(sl, "_latest_tag", lambda: pytest.fail("no network for the update"))
    return sl


@pytest.mark.parametrize("backend, have, want", [
    ("hip", "b13029", "b13361"), ("hip", "b13361", None), ("vulkan", "b13361", "b13683")])
@pytest.mark.parametrize("updating", [False, True])
def test_an_update_on_linux_targets_the_release_of_the_installed_backend(
        tmp_path, cfg, linux, backend, have, want, updating):
    inst = _tree(tmp_path / "inst", _PINS_OLD_HIP)
    _provision(inst, backend, have)
    p = updater_runtime.plan(_tree(tmp_path / "s", _PINS_NEW_HIP), inst, updating=updating)
    assert (p["reprovision"], p["target"]) == (want is not None, want or have)


def test_a_staged_release_without_a_linux_hip_tag_targets_its_pinned_tag(tmp_path, cfg, linux):
    inst = _tree(tmp_path / "inst", _PINS_OLD_HIP)
    _provision(inst, "hip", "b12939")
    p = updater_runtime.plan(_tree(tmp_path / "s", _PINS_OLD_HIP), inst)
    assert p["target"] == "b13029"


def test_an_exchange_of_the_backend_takes_the_new_backends_release(tmp_path, cfg, linux, monkeypatch):
    monkeypatch.setattr(linux, "foreign_build", lambda backend: "hip")
    inst = _tree(tmp_path / "inst", _PINS_OLD_HIP)
    _provision(inst, "vulkan", "b13029")
    p = updater_runtime.plan(_tree(tmp_path / "s", _PINS_NEW_HIP), inst, updating=True)
    assert (p["backend"], p["target"]) == ("hip", "b13361")


def test_a_reprovision_an_older_localm_planned_installs_the_linux_hip_tag(tmp_path, cfg, linux):
    inst = _tree(tmp_path / "inst", _PINS_NEW_HIP, "0.3.7")
    _provision(inst, "hip", "b13029")
    updater_runtime.write_pending({"backend": "hip", "current": "b13029", "target": "b13683",
                                   "pins": {"pinned_tag": "b13683"}}, root=inst, version="0.3.7")
    status = updater_runtime.finish_pending(
        root=inst, runner=_fake_setup_llama(inst, "b13361"), env={}, wait=5)
    assert (status["state"], status["to"]) == ("updated", "b13361"), status
    assert _marker(inst) == "hip b13361"
