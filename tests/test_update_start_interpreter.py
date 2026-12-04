# SPDX-License-Identifier: AGPL-3.0-or-later
"""``updater_handoff.running_python``: the update program of a build is started by the
interpreter file this process runs from, also under the branded ``LocaLM.exe`` copy,
where CPython names a ``sys._base_executable`` (``<base_prefix>/LocaLM.exe``) that does
not exist; and a start that fails says the update was not started and nothing changed."""

import io
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest

from localm import _version, updater_handoff
from localm.bugreport import LocalmError
from tests._update_signing import Trust, envelope

REPO = Path(__file__).resolve().parents[1]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_the_update_program_starts_from_the_file_this_process_runs():
    exe = updater_handoff.running_python()
    assert os.path.isfile(exe)
    r = subprocess.run([exe, "-I", "-S", "-c", "print('started')"], capture_output=True,
                       text=True, timeout=60, creationflags=_NO_WINDOW)
    assert r.returncode == 0 and r.stdout.strip() == "started", r.stderr


def _renamed_launcher(tmp_path: Path) -> Path:
    """A branded copy of this interpreter built as ``applaunch.make_windows_launcher``
    builds ``<venv>/localm-app/LocaLM.exe``: the base binary and its loader DLLs copied
    under another name, beside a ``pyvenv.cfg`` whose home is the base install."""
    import shutil
    real_base = Path(updater_handoff.running_python()).resolve()
    venv = tmp_path / "venv"
    (venv / "localm-app").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {real_base.parent}\n", encoding="utf-8")
    launcher = venv / "localm-app" / "LocaLM.exe"
    shutil.copy2(real_base, launcher)
    for pattern in ("python3*.dll", "vcruntime*.dll"):
        for dll in real_base.parent.glob(pattern):
            shutil.copy2(dll, launcher.parent / dll.name)
    return launcher


@pytest.mark.skipif(sys.platform != "win32", reason="the branded copy is a Windows build")
def test_under_the_branded_launcher_the_check_of_the_new_version_starts(tmp_path):
    launcher = _renamed_launcher(tmp_path)
    program = tmp_path / "applier" / "update_mechanism"
    program.mkdir(parents=True)
    (program / "__main__.py").write_text(textwrap.dedent("""\
        import pathlib, sys
        pathlib.Path(sys.argv[2], "checked").write_text(sys.argv[1] + " " + sys.argv[3])
        """), encoding="utf-8")
    root = tmp_path / "inst"
    root.mkdir()
    script = tmp_path / "start.py"
    script.write_text(textwrap.dedent(f"""\
        import os, sys
        from localm import updater_handoff
        assert not os.path.isfile(sys._base_executable), sys._base_executable
        print("interpreter", updater_handoff.running_python())
        said = []
        code = updater_handoff._run_check({str(program)!r}, {str(root)!r}, "u1", said.append)
        print("code", code, said)
        """), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    r = subprocess.run([str(launcher), str(script)], capture_output=True, text=True,
                       timeout=120, env=env, cwd=str(REPO), creationflags=_NO_WINDOW)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"interpreter {launcher}" in r.stdout
    assert "code 0" in r.stdout
    assert (root / "checked").read_text(encoding="utf-8") == "check u1"


def _build(version: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("VERSION", version)
        z.writestr("localm/__init__.py", f"# {version}")
        z.writestr("pyproject.toml", '[project]\nname = "localm"\ndependencies = ["click"]\n')
    return buf.getvalue()


def test_a_program_that_cannot_be_started_leaves_the_install_and_says_so(
        tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"bugreport_upload_url": "https://w"})
    monkeypatch.setattr(_version, "read_version", lambda: "0.1.0")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    trust = Trust(monkeypatch)
    inst = tmp_path / "inst"
    (inst / "localm").mkdir(parents=True)
    (inst / "localm" / "__init__.py").write_text("# 0.1.0", encoding="utf-8")
    (inst / "VERSION").write_text("0.1.0", encoding="utf-8")
    data = _build("0.2.0")

    def no_such_program(*a, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    def opener(url, headers, timeout, dest):
        Path(dest).write_bytes(data)

    monkeypatch.setattr(updater_handoff.subprocess, "Popen", no_such_program)
    with pytest.raises(LocalmError) as ei:
        updater_handoff.prepare(5, signature=envelope(data, [trust.r]), installed=inst,
                                download_opener=opener)
    assert "the update was not started; nothing was changed" in str(ei.value)
    assert "could not be started" in ei.value.reason
    assert (inst / "VERSION").read_text(encoding="utf-8") == "0.1.0"
    assert not list(inst.glob(".localm-update/*/new"))
