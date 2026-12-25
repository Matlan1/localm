# SPDX-License-Identifier: AGPL-3.0-or-later
"""timm and open_clip_torch are installed after the PyTorch install in every setup
variant and in the updater, from one list (``hwdetect.TORCH_COUPLED_REQUIREMENTS``),
held to the installed torch by ``hwdetect.TORCH_PINS_FILE``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from localm import hwdetect, updater, updater_components as uc
from localm.model_manager import missing_packages, model_packages

ROOT = Path(__file__).resolve().parent.parent
COUPLED = hwdetect.TORCH_COUPLED_REQUIREMENTS


def _name(req: str) -> str:
    return re.split(r"[<>=;\[ ]", req, maxsplit=1)[0].replace("_", "-").lower()


def _floor(req: str) -> str:
    found = re.search(r">=\s*([\d.]+)", req)
    assert found, req
    return found.group(1)


def test_the_list_names_timm_and_open_clip_with_the_floors_the_extra_and_on_demand_use():
    import tomllib
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    gpu = {_name(r): r for r in data["project"]["optional-dependencies"]["gpu"]}
    assert [_name(r) for r in COUPLED] == ["timm", "open-clip-torch"]
    for req in COUPLED:
        assert _floor(req) == _floor(gpu[_name(req)]), req
    assert _floor(COUPLED[0]) == model_packages.ON_DEMAND["timm"].floor
    assert _floor(COUPLED[1]) == model_packages.ON_DEMAND["open_clip"].floor


@pytest.mark.parametrize("plat, machine", [("win32", "AMD64"), ("win32", "ARM64"),
                                           ("linux", "x86_64"), ("linux", "aarch64"),
                                           ("darwin", "arm64")])
def test_the_markers_leave_out_only_what_the_platform_gaps_leave_out(plat, machine):
    from packaging.requirements import Requirement
    env = {"sys_platform": plat, "platform_machine": machine}
    got = set()
    for r in COUPLED:
        marker = Requirement(r).marker
        if marker is None or marker.evaluate(env):
            got.add(_name(r))
    assert ("open-clip-torch" in got) == missing_packages.PLATFORM_GAPS["open_clip"](plat, machine)
    assert "timm" in got


def test_torch_coupled_writes_the_requirements_file(tmp_path, capsys):
    out = tmp_path / "coupled.txt"
    assert hwdetect.main(["torch-coupled", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines() == list(COUPLED)
    assert capsys.readouterr().out == ""
    assert hwdetect.main(["torch-coupled"]) == 0
    assert capsys.readouterr().out.splitlines() == list(COUPLED)
    assert hwdetect.main(["torch-coupled", "--out", str(tmp_path / "no" / "c.txt")]) == 1
    assert hwdetect.main(["torch-coupled", "--out"]) == 2


def _logical_lines(text: str) -> list:
    out, cur = [], ""
    for ln in text.splitlines():
        ln = ln.strip()
        if ln.endswith("\\"):
            cur += ln[:-1].strip() + " "
            continue
        out.append(cur + ln)
        cur = ""
    return out


@pytest.mark.parametrize("script, python, coupled, pins", [
    ("setup.bat", r".venv\Scripts\python", r'".venv\localm-torch-coupled.txt"',
     r'".venv\localm-torch-pins.txt"'),
    ("setup.sh", ".venv/bin/python", ".venv/localm-torch-coupled.txt",
     ".venv/localm-torch-pins.txt"),
])
def test_every_console_setup_installs_the_coupled_packages_after_the_hf_install(
        script, python, coupled, pins):
    assert coupled.strip('"').replace("\\", "/") == hwdetect.TORCH_COUPLED_FILE
    text = (ROOT / script).read_text(encoding="utf-8")
    lines = (_logical_lines(text) if script.endswith(".sh")
             else [ln.strip() for ln in text.splitlines()])
    hf = [i for i, ln in enumerate(lines) if 'pip install -p .venv -e ".[hf,audio]"' in ln]
    install = f"pip install -p .venv -r {coupled} -c {pins}"
    mine = [i for i, ln in enumerate(lines) if install in ln]
    assert len(hf) == 1 and len(mine) == 1 and hf[0] < mine[0], (hf, mine)
    at = mine[0]
    if script.endswith(".sh"):
        step = (f"{python} -m localm.hwdetect torch-coupled --out {coupled} && "
                f'uv_step "Installing timm and open_clip" no-offer {install} ||')
        assert lines[at].startswith(step), lines[at]
    else:
        assert lines[at - 3:at + 2] == [
            f"{python} -m localm.hwdetect torch-coupled --out {coupled}",
            'if "!errorlevel!"=="0" (',
            'set "UVNAME=Installing timm and open_clip"',
            f'set "UVARGS={install}"',
            "call :uv_step"], lines[at - 3:at + 2]


def test_the_gui_installer_installs_the_coupled_packages_after_the_hf_install():
    text = (ROOT / "installer" / "gui.py").read_text(encoding="utf-8")
    assert f'TORCH_COUPLED_FILE = "{hwdetect.TORCH_COUPLED_FILE}"' in text
    hf = text.index('"-e", ".[hf,audio]"')
    ask = text.index('"torch-coupled"', hf)
    window = " ".join(text[ask:ask + 600].split())
    assert '"-r", TORCH_COUPLED_FILE, "-c", TORCH_PINS_FILE' in window


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "localm").mkdir()
    (tmp_path / "localm" / "hwdetect.py").write_text(
        (ROOT / "localm" / "hwdetect.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1"\n',
                                             encoding="utf-8")
    return tmp_path


HF_STEP = ["pip", "install", "-p", ".venv", "-r", "pyproject.toml", "--extra", "hf",
           "--extra", "audio"]


@pytest.mark.parametrize("spec", ["torch torchvision --torch-backend=cu126",
                                  "torch==2.11.0+rocm7.13.0 --index-url https://x/"])
def test_the_updaters_last_command_installs_the_hf_extras_and_the_coupled_packages(tree, spec):
    reqs, commands, _line = uc.torch_step(tree, spec)
    assert len(commands) == 2
    assert commands[-1] == [*HF_STEP, *COUPLED, "-c", hwdetect.TORCH_PINS_FILE]
    assert set(COUPLED) <= set(reqs)


def test_the_updater_leaves_the_coupled_packages_out_for_a_tree_without_the_list(tree):
    (tree / "localm" / "hwdetect.py").write_text("X = 1\n", encoding="utf-8")
    reqs, commands, _line = uc.torch_step(tree, "torch torchvision --torch-backend=cpu")
    assert commands[-1] == [*HF_STEP, "-c", hwdetect.TORCH_PINS_FILE]
    assert not set(COUPLED) & set(reqs)


def test_the_updater_checks_after_its_move_the_command_that_installs_both(tree, monkeypatch):
    from localm.update_mechanism import steps_packages
    import inspect
    src = inspect.getsource(steps_packages)
    assert "[str(uv), *more[-1]]" in src
    monkeypatch.setattr(updater, "_uv_for_deps", lambda root: "uv")
    (tree / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
    _reqs, commands, _line = uc.torch_step(tree, "torch torchvision --torch-backend=cpu")
    seen = list(uc._commands({"name": "pytorch", "items": commands}, tree))
    last = seen[-1]
    assert last[0] == "uv" and "--extra" in last and "hf" in last
    assert all(r in last for r in COUPLED)
    assert last[-2:] == ["-c", hwdetect.TORCH_PINS_FILE]
    assert (tree / hwdetect.TORCH_PINS_FILE).exists()
