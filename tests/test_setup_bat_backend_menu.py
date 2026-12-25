# SPDX-License-Identifier: AGPL-3.0-or-later
"""setup.bat's llama.cpp backend menu comes from localm.setup_spec.

The menu rows, the prompt range and the "provision later" hint come from
``python -m localm.setup_spec backend-menu <rec>`` and ``backend-hint``, the
same calls setup.sh makes. These tests cut the real blocks out of setup.bat and
run them under cmd.exe, with ``.venv\\Scripts\\python`` replaced by a stub that
prints canned rows (or by the real interpreter), so what they pin is the batch
behaviour itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._setup_bat import ask_routine

ROOT = Path(__file__).resolve().parents[1]
BAT = (ROOT / "setup.bat").read_text(encoding="utf-8")

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="runs setup.bat blocks under cmd.exe")

MENU_START = "rem ---- choose the llama.cpp backend"
MENU_END = "rem ---- PyTorch + transformers for HuggingFace models"
HINT_START = "rem  SLB: the backends setup-llama has a build of"
HINT_END = 'echo.\nif /i "%BACKEND%"=="own" ('

ROWS = [
    ("1", "cuda", "for NVIDIA cards, everything included   (recommended)"),
    ("2", "vulkan", "also runs on your RTX 4070"),
    ("3", "cpu", "runs on the processor only"),
    ("4", "sycl", "needs Intel graphics"),
    ("5", "own", "I will build or provide my own (skip the download)"),
]


def _between(start: str, end: str) -> str:
    text = BAT.replace("\r\n", "\n")
    a = text.index(start)
    return text[a:text.index(end, a)]


_FAKE_SPEC = '''import sys
from pathlib import Path
here = Path(__file__).parent
with open(here / "calls.txt", "a", encoding="utf-8") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
answer = {"backend-menu": "menu.txt", "backend-hint": "hint.txt"}.get(sys.argv[1])
if answer and (here / answer).is_file():
    if "--keys" in sys.argv:
        Path(sys.argv[-1]).write_text((here / "keys.txt").read_text(encoding="utf-8"),
                                      encoding="utf-8")
    sys.stdout.write((here / answer).read_text(encoding="utf-8"))
'''


def _venv_python(tmp_path: Path) -> None:
    """A copy of this interpreter at .venv\\Scripts\\python.exe."""
    scripts = tmp_path / ".venv" / "Scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sys.executable, scripts / "python.exe")
    if (Path(sys.prefix) / "pyvenv.cfg").is_file():
        shutil.copy2(Path(sys.prefix) / "pyvenv.cfg", tmp_path / ".venv" / "pyvenv.cfg")


def _stub_python(tmp_path: Path, *, menu: list[tuple[str, str, str]] | None,
                 hint: str | None = None) -> Path:
    """.venv\\Scripts\\python.exe with a stand-in localm.setup_spec on
    PYTHONPATH (see _env) that prints menu.txt / hint.txt, writes keys.txt to the
    file after --keys and records each call's arguments in calls.txt."""
    _venv_python(tmp_path)
    pkg = tmp_path / "fake" / "localm"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "setup_spec.py").write_text(_FAKE_SPEC, encoding="utf-8")
    if menu is not None:
        (pkg / "menu.txt").write_text(
            "".join(f"    [{n}] {key} - {text}\n" for n, key, text in menu), encoding="utf-8")
        (pkg / "keys.txt").write_text(
            "".join(f"{n} {key}\n" for n, key, _ in menu), encoding="utf-8")
    if hint is not None:
        (pkg / "hint.txt").write_text(hint + "\n", encoding="utf-8")
    return pkg / "calls.txt"


def _env(tmp_path: Path) -> dict[str, str]:
    return {"PYTHONPATH": str(tmp_path / "fake")}


def _run(tmp_path: Path, body: str, stdin: str = "\n", env: dict[str, str] | None = None) -> str:
    script = (
        "@echo off\n"
        "setlocal EnableDelayedExpansion\n"
        'set "STMP=stmp"\n'
        + body
        + "\nexit /b 0\n"
        ":flush\nexit /b 0\n"
        + ask_routine(BAT.replace("\r\n", "\n")) + "\n"
        + _between(":check_pick\n", ":uv_portable_missing")
    )
    (tmp_path / "stmp").mkdir(exist_ok=True)
    driver = tmp_path / "driver.bat"
    driver.write_bytes(script.replace("\n", "\r\n").encode("utf-8"))
    run_env = {**os.environ, **(env or {})}
    done = subprocess.run(
        ["cmd.exe", "/d", "/c", str(driver)], cwd=tmp_path, input=stdin,
        capture_output=True, text=True, timeout=60, env=run_env, check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def _menu(tmp_path: Path, rec: str, pick: str = "", rows=ROWS) -> str:
    body = f'set "REC={rec}"\n' + _between(MENU_START, MENU_END) + "\necho BACKEND=!BACKEND!\n"
    _stub_python(tmp_path, menu=rows)
    return _run(tmp_path, body, stdin=pick + "\n", env=_env(tmp_path))


def _listed(out: str) -> list[str]:
    return [line.strip().split("]")[0].lstrip("[") for line in out.splitlines()
            if line.strip().startswith("[") and "]" in line and "is not offered" not in line]


def test_every_row_the_spec_prints_is_listed_with_its_label(tmp_path):
    out = _menu(tmp_path, "cuda")
    assert _listed(out) == ["1", "2", "3", "4", "5"]
    for n, key, text in ROWS:
        assert f"   [{n}] {key} - {text}" in out
    assert "Pick 1-5 [1]:" in out
    assert "BACKEND=cuda" in out


@pytest.mark.parametrize("chosen", ["", "cpu"])
def test_only_the_wish_for_the_processor_is_passed_to_the_spec(tmp_path, chosen):
    body = f'set "REC=vulkan"\nset "CPUONLY={chosen}"\n' + _between(MENU_START, MENU_END)
    calls = _stub_python(tmp_path, menu=ROWS)
    _run(tmp_path, body, env=_env(tmp_path))
    assert calls.read_text(encoding="utf-8").split() == [
        "backend-menu", *([chosen] if chosen else []), "--keys", "stmp\\localm_menu.txt"]


GPU_START = "rem  Plain-language opt-out before the numbered menu below"


@pytest.mark.parametrize("vendor, rec, answer, asked, result", [
    ("amd", "amd-rocm", "", True, "REC=amd-rocm CPUONLY=."),
    ("amd", "amd-rocm", "n", True, "REC=cpu CPUONLY=cpu."),
    ("none", "cpu", "n", False, "REC=cpu CPUONLY=."),
    ("unknown", "vulkan", "n", False, "REC=vulkan CPUONLY=."),
])
def test_the_gpu_question_is_asked_only_for_a_card_that_was_read(tmp_path, vendor, rec, answer,
                                                                asked, result):
    body = (f'set "VENDOR={vendor}"\nset "REC={rec}"\n' + _between(GPU_START, MENU_START)
            + "\necho REC=!REC! CPUONLY=!CPUONLY!.\n")
    out = _run(tmp_path, body, stdin=answer + "\n")
    assert ("GPU acceleration looks available" in out) is asked
    assert result in out


PROVISION_START = 'echo.\nif /i "%BACKEND%"=="own" ('
PROVISION_END = "call :step_done native-runtime"


@pytest.mark.parametrize("row, args", [
    (("1", "vulkan", "x"), "--backend vulkan"),
    (("1", "vulkan --keep-choice", "x"), "--backend vulkan --keep-choice"),
    (("1", "own-build", "x"), "--yes"),
])
def test_the_picked_entry_decides_the_setup_llama_options(tmp_path, row, args):
    _stub_python(tmp_path, menu=[row, ("2", "own", "y")])
    call = ".venv\\Scripts\\localm setup-llama"
    block = _between(PROVISION_START, PROVISION_END).replace(call, "echo CALLED")
    out = _run(tmp_path, 'set "REC=cpu"\nset "SLFORCE="\n' + _between(MENU_START, MENU_END) + block,
               env=_env(tmp_path))
    called = [" ".join(ln.split()) for ln in out.splitlines() if ln.startswith("CALLED")]
    assert called == [f"CALLED {args}"]


@pytest.mark.parametrize("option", ["", "--keep-choice"])
def test_the_retry_after_a_failure_keeps_the_option_of_the_picked_entry(tmp_path, option):
    block = _between(PROVISION_START, PROVISION_END).replace(
        ".venv\\Scripts\\localm setup-llama --backend %BACKEND% %SLFORCE%", "cmd /d /c exit 1 & rem")
    block = block.replace("call :provision_failed", "echo RETRY !PFHINT!")
    assert "exit 1 & rem" in block and "echo RETRY" in block
    out = _run(tmp_path, f'set "BACKEND=vulkan"\nset "SLFORCE="\nset "SLOPT={option}"\n' + block,
               env=None)
    retry = " ".join([".venv\\Scripts\\localm setup-llama --backend vulkan --force", option]).strip()
    assert [ln.strip() for ln in out.splitlines() if "RETRY" in ln] == [f"RETRY {retry}"], out


def test_an_own_build_that_does_not_load_ends_with_the_recommended_one(tmp_path):
    block = _between(PROVISION_START, PROVISION_END).replace(
        ".venv\\Scripts\\localm setup-llama --yes\n", "cmd /d /c exit 1\n")
    block = block.replace("call :provision_failed", "echo RETRY !PFHINT!& echo SAID !PFDETAIL!")
    assert "exit 1\n" in block and "echo RETRY" in block
    out = _run(tmp_path, 'set "BACKEND=own-build"\nset "REC=cuda"\n' + block, env=None)
    lines = [ln.strip() for ln in out.splitlines()]
    assert "RETRY .venv\\Scripts\\localm setup-llama --backend cuda" in lines, out
    assert "SAID Your own llama.cpp build did not pass the load test. It stays installed." in lines, out


def test_a_key_file_of_an_earlier_run_is_not_read(tmp_path):
    (tmp_path / "stmp").mkdir()
    (tmp_path / "stmp" / "localm_menu.txt").write_text("1 cuda\n", encoding="utf-8")
    out = _menu(tmp_path, "vulkan", rows=None)
    assert "Could not list the llama.cpp backends" in out and "BACKEND=vulkan" in out


@pytest.mark.parametrize("pick, backend", [("2", "vulkan"), ("3", "cpu"), ("4", "sycl"),
                                           ("5", "own"), ("1", "cuda")])
def test_a_listed_number_picks_its_backend(tmp_path, pick, backend):
    out = _menu(tmp_path, "cuda", pick=pick)
    assert f"BACKEND={backend}" in out
    assert "is not offered" not in out


@pytest.mark.parametrize("pick", ["6", "9", "12"])
def test_an_unlisted_number_is_asked_again(tmp_path, pick):
    out = _menu(tmp_path, "cuda", pick=pick)
    assert "Type a number from 1 to 5." in out
    assert "BACKEND=cuda" in out


def test_a_blank_pick_takes_the_recommendation_and_junk_is_asked_again(tmp_path):
    out = _menu(tmp_path, "cuda")
    assert "BACKEND=cuda" in out and "Type a number" not in out
    out = _menu(tmp_path, "cuda", pick="zz")
    assert "Type a number from 1 to 5." in out and "BACKEND=cuda" in out


def test_the_prompt_range_follows_the_number_of_rows(tmp_path):
    rows = [("1", "cpu", "runs on the processor only   (recommended)"),
            ("2", "metal", "for Apple Silicon"),
            ("3", "own", "I will build or provide my own (skip the download)")]
    out = _menu(tmp_path, "cpu", pick="3", rows=rows)
    assert "Pick 1-3 [1]:" in out
    assert "BACKEND=own" in out


def test_no_menu_from_the_spec_says_so_and_uses_the_recommendation(tmp_path):
    out = _menu(tmp_path, "vulkan", rows=None)
    assert "[!] Could not list the llama.cpp backends for this machine; using vulkan." in out
    assert "Pick " not in out
    assert "BACKEND=vulkan" in out


def test_an_empty_menu_file_counts_as_no_menu(tmp_path):
    out = _menu(tmp_path, "cpu", rows=[])
    assert "Could not list the llama.cpp backends" in out
    assert "BACKEND=cpu" in out


AWKWARD = "AMD Radeon %PATH% & calc | x > y < z ^ !BACKEND! (TM) RX 9070 XT"


def test_the_real_list_is_shown_and_its_numbers_give_the_backends(tmp_path):
    """The real interpreter and the real localm.setup_spec, on a machine whose
    adapter name is full of characters cmd.exe gives a meaning."""
    _venv_python(tmp_path)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        "from localm import hwdetect, runtime_location\n"
        f"hwdetect._win_gpu_names = lambda: ({AWKWARD!r}, True)\n"
        "hwdetect.amd_gpu_archs = lambda: ['gfx1201']\n"
        "hwdetect._win_driverless = lambda listed: ([], False)\n"
        "hwdetect._nvidia_smi_cards = lambda: []\n"
        "hwdetect.machine_arch = lambda: 'x64'\n"
        "runtime_location.installed_record = lambda: ('', '')\n", encoding="utf-8")
    body = 'set "REC=vulkan"\n' + _between(MENU_START, MENU_END) + "\necho BACKEND=!BACKEND!\n"
    out = _run(tmp_path, body, stdin="2\n",
               env={"PYTHONPATH": os.pathsep.join([str(site), str(ROOT)])})
    assert "Your graphics card: AMD Radeon PATH calc x y z BACKEND RX 9070 XT" in out, out
    assert "[1] amd-rocm - the build for your" in out and "(recommended)" in out
    assert "[7] I will build or provide my own (skip the download)" in out
    assert "Pick 1-7 [1]:" in out
    assert "BACKEND=hip" in out


def _hint(tmp_path: Path, hint: str | None) -> str:
    _stub_python(tmp_path, menu=None, hint=hint)
    return _run(tmp_path, _between(HINT_START, HINT_END) + "\necho SLB=!SLB!\n",
                env=_env(tmp_path))


def test_provision_later_hint_comes_from_the_spec(tmp_path):
    assert "SLB=vulkan|cuda|cpu" in _hint(tmp_path, "vulkan|cuda|cpu")


def test_provision_later_hint_without_an_answer_is_a_placeholder(tmp_path):
    assert "SLB=backend" in _hint(tmp_path, None)


def test_no_backend_list_is_hardcoded():
    code = [ln for ln in BAT.splitlines() if not ln.strip().lower().startswith("rem")]
    text = "\n".join(code)
    assert "localm.setup_spec backend-menu" in text
    assert "localm.setup_spec backend-hint" in text
    for gone in ("AVAILFALL", "hwdetect backends", ":backend_pickrange", ":backend_unoffered",
                 ":backend_hint", "amd-rocm sycl", "vulkan cuda"):
        assert gone not in text, gone


def test_the_menu_reads_the_same_spec_setup_sh_does():
    sh = (ROOT / "setup.sh").read_text(encoding="utf-8")
    for call in ("localm.setup_spec backend-menu", "localm.setup_spec backend-hint"):
        assert call in BAT and call in sh
