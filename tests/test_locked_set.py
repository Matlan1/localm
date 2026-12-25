# SPDX-License-Identifier: AGPL-3.0-or-later
"""The packages around PyTorch follow the release's lock (``localm.locked_set``), PyTorch
itself the graphics card: in setup, in an update and in a plugin's install."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from localm import hwdetect, locked_set, updater_components as uc
from localm.plugins import deps
from localm.update_mechanism import job, mover, steps_packages, steps_update
from tests import _update_mechanism as um
from tests.test_update_mechanism_packages import World, wheel
from tests.test_update_steps_packages import Index

ROOT = Path(__file__).resolve().parents[1]
ID = um.UPDATE_ID
_FROM_PYTORCH = re.compile(r"torch(vision|audio)?|triton|nvidia-.*|cuda-.*|rocm.*")


def _lock(folder: Path, packages: dict, **extras) -> Path:
    """A lock of localm with *extras*, whose entries and *packages*'s needs are names or
    ``name|marker``."""
    def needs(names):
        rows = [dict(zip(("name", "marker"), n.split("|"), strict=False)) for n in names]
        return "[" + ", ".join("{ " + ", ".join(f'{k} = "{v}"' for k, v in r.items()) + " }"
                               for r in rows) + "]"
    text = 'version = 1\n[[package]]\nname = "localm"\nversion = "1"\ndependencies = ' + needs(
        extras.pop("base", [])) + "\n[package.optional-dependencies]\n"
    text += "".join(f"{e} = {needs(names)}\n" for e, names in extras.items())
    for name, (version, wants) in packages.items():
        text += (f'[[package]]\nname = "{name.split("@")[0]}"\nversion = "{version}"\n'
                 f"dependencies = {needs(wants)}\n")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "uv.lock").write_text(text, encoding="utf-8")
    return folder


# ------------------------------------------------------------------ the list

def test_this_releases_list_names_the_packages_of_the_step_and_nothing_of_pytorch():
    found = locked_set.versions(ROOT)
    assert {"transformers", "tokenizers", "huggingface-hub", "accelerate", "soundfile", "timm",
            "open-clip-torch"} <= set(found)
    assert [n for n in found if _FROM_PYTORCH.fullmatch(n)] == []


def test_the_list_and_hwdetect_name_the_same_packages():
    assert locked_set.TORCH == hwdetect.TORCH_PIN_PACKAGES
    assert list(locked_set.HF_MORE) == [uc._canon(re.split("[>;]", r)[0])
                                        for r in hwdetect.TORCH_COUPLED_REQUIREMENTS]


def test_what_only_pytorch_brings_is_left_out_and_what_others_need_too_is_not(tmp_path):
    root = _lock(tmp_path, {"torch": ("2", ["kernels-of-torch", "shared"]), "shared": ("3", []),
                            "kernels-of-torch": ("1", []), "transformers": ("5", ["shared"])},
                 hf=["transformers", "torch"], audio=[])
    assert locked_set.versions(root) == {"shared": "3", "transformers": "5"}
    assert locked_set.torch_only(root, ["hf"]) == ["kernels-of-torch", "torch"]
    assert locked_set.torch_only(root, ["audio"]) == []


def test_a_package_locked_twice_or_for_another_system_is_not_asked_for(tmp_path):
    root = _lock(tmp_path, {"two@a": ("1", []), "two@b": ("2", []), "one": ("1", []),
                            "mac": ("1", [])},
                 hf=["two", "one", "mac|sys_platform == 'nowhere'"])
    assert locked_set.versions(root) == {"one": "1", "mac": "1"}
    assert locked_set.versions(root, applies=uc._applies) == {"one": "1"}


@pytest.mark.parametrize("lock", [None, "not a lock ["])
def test_without_a_readable_lock_nothing_is_held_and_setup_says_so(tmp_path, monkeypatch, capsys,
                                                                   lock):
    if lock:
        (tmp_path / "uv.lock").write_text(lock, encoding="utf-8")
    (tmp_path / "localm").mkdir()
    monkeypatch.setattr(hwdetect, "__file__", str(tmp_path / "localm" / "hwdetect.py"))
    monkeypatch.setattr(hwdetect, "torch_pins", lambda: ["torch==2.14.1+cu126"])
    assert hwdetect.main(["torch-pins"]) == 0
    out, err = capsys.readouterr()
    assert out == "torch==2.14.1+cu126\n" and "there is no uv.lock here" in err


def test_the_pins_file_holds_the_installed_pytorch_and_the_locked_packages(tmp_path, monkeypatch,
                                                                           capsys):
    monkeypatch.setattr(hwdetect, "torch_pins", lambda: ["torch==2.14.1+cu126"])
    locked = [f"{n}=={v}" for n, v in locked_set.versions(ROOT).items()]
    assert hwdetect.main(["torch-pins", "--out", str(tmp_path / "p.txt")]) == 0
    assert (tmp_path / "p.txt").read_text(encoding="utf-8").splitlines() == [
        "torch==2.14.1+cu126", *locked]
    assert hwdetect.main(["torch-pins", "--without-torch"]) == 0
    assert capsys.readouterr().out.splitlines() == locked


def test_a_pytorch_too_old_for_the_locked_packages_is_named(monkeypatch, capsys):
    monkeypatch.setattr(hwdetect, "torch_pins", lambda: ["torch==2.9.1+cu126"])
    assert hwdetect.main(["torch-pins"]) == 0
    out, err = capsys.readouterr()
    assert out == "torch==2.9.1+cu126\n" and "PyTorch 2.9.1+cu126 is too old" in err


@pytest.mark.parametrize("version,old", [("2.9.1+cu126", True), ("2.10.0", False),
                                         ("2.14.1+cpu", False), ("3.0", False), ("odd", False)])
def test_which_pytorch_is_too_old(version, old):
    assert locked_set.too_old(version) is old


# ------------------------------------------------------------- PyTorch stays

def test_an_updates_dependency_step_leaves_pytorch_alone(tmp_path):
    root = _lock(tmp_path, {"torch": ("2", ["triton"]), "triton": ("3", []),
                            "xgrammar": ("1", ["torch"])}, grammar=["xgrammar"], voice=[])
    assert steps_packages.sync_argv("uv", ["grammar"], root)[-4:] == [
        "--no-install-package", "torch", "--no-install-package", "triton"]
    assert "--no-install-package" not in steps_packages.sync_argv("uv", ["voice"], root)


@pytest.mark.parametrize("there", [True, False])
def test_a_plugins_install_leaves_an_installed_pytorch_alone(tmp_path, monkeypatch, there):
    import importlib.metadata as md

    from localm.pyinstall import LockedRequirement
    root = _lock(tmp_path, {"torch": ("2.14.1", ["triton"]), "triton": ("3", []),
                            "exllamav3": ("1", ["torch"])}, exllama=["exllamav3"])

    def version(name):
        if name == "torch" and there:
            return "2.11.0+cu126"
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", version)
    monkeypatch.setattr(deps.pyinstall, "locked_requirements", lambda *a, **k: [
        LockedRequirement(n, "1") for n in ("exllamav3", "torch", "triton")])
    chosen = [e.name for e in deps._locked_selection("uv", root, ["exllama"])]
    assert chosen == (["exllamav3"] if there else ["exllamav3", "torch", "triton"])


# ---------------------------------------------------------- a whole update

@pytest.fixture
def world(tmp_path):
    pytest.importorskip("uv")
    w = World(tmp_path / "world")
    for v in ("1.0", "2.0"):
        wheel(w.wheels, "hub", v, {"hub.py": ""})
        wheel(w.wheels, "glue", v, {"glue.py": ""},
              requires=("torch>=2.10",) if v == "2.0" else ())
        wheel(w.wheels, "transformers", v, {"transformers.py": ""},
              requires=(f"hub=={v}", "glue"))
    for v in ("2.14.1", "2.14.1+mine", "2.9.0+mine"):
        wheel(w.wheels, "torch", v, {"torch.py": f"V = {v!r}\n"})
    w.index = Index(w.wheels)
    yield w
    if w.index.server.socket.fileno() != -1:
        w.index.stop()


def _release(world, folder: Path, v: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "VERSION").write_text(str(v), encoding="utf-8")
    (folder / "pyproject.toml").write_text(
        f'[project]\nname = "localm"\nversion = "{v}"\nrequires-python = ">=3.12"\n'
        f'dependencies = ["hub=={v}.0"]\n[project.optional-dependencies]\n'
        f'hf = ["transformers>=1.0", "glue>=1.0", "torch"]\n'
        "audio = []\ncoder = []\nvoice = []\nmonitor = []\n"
        f'[[tool.uv.index]]\nurl = {json.dumps(world.index.url)}\ndefault = true\n'
        f'[tool.uv]\nconstraint-dependencies = ["transformers=={v}.0", "glue=={v}.0", "torch==2.14.1"]\n',
        encoding="utf-8")
    world.run(folder, "lock", "--python", sys.executable)


@pytest.mark.parametrize("torch,spec,glue", [
    ("2.14.1", "torch==2.14.1", "2.0"),
    ("2.14.1+mine", "torch==2.14.1", "2.0"),
    ("2.14.1+mine", "", "2.0"),
    ("2.9.0+mine", "", "1.0"),
], ids=["setups own", "the person's own", "processor runtime", "the person's old one"])
def test_after_an_update_no_package_asks_for_what_is_not_there(world, tmp_path, monkeypatch, torch,
                                                               spec, glue):
    root = tmp_path / "root"
    _release(world, root, 1)
    world.run(root, "venv", "--python", sys.executable)
    world.run(root, "sync", "--frozen", "--inexact", "--no-config", "--no-install-project",
              "--extra", "hf")
    world.run(root, "pip", "install", "-p", ".venv", f"torch=={torch}")
    new = root / ".localm-update" / ID / "new"
    _release(world, new, 2)
    if glue == "1.0":      # a release whose range moves on, as ours does with each transformers
        text = (new / "pyproject.toml").read_text(encoding="utf-8")
        (new / "pyproject.toml").write_text(text.replace("transformers>=1.0", "transformers>=2.0"),
                                            encoding="utf-8")
    (root / ".localm-update" / ID / "plans").mkdir()
    monkeypatch.setattr(uc, "_llama_backend", lambda _root: "any")
    monkeypatch.setattr(uc, "torch_args", lambda *a: spec and f"{spec} --index-url {world.index.url}")
    monkeypatch.setattr("localm.pyinstall.check_command", lambda *a: None)
    future = steps_packages.Future(root, ID, world.uv, env=world.env, tree=new, say=lambda _t: None)
    step = future.sync(steps_packages.used_extras(root, new, world.uv, env=world.env))
    plan = uc._plan_torch(new, root, True)
    assert plan["update"] and "transformers 1.0 (wants" in plan["note"]
    ready = uc.fetch_pytorch(future, plan["items"], lambda _t: None)
    world.index.stop()
    with job.Lock(root) as lock:
        job.start(lock, ID, old="1", new="2")
        job.advance(lock, job.MOVING)
        job.advance(lock, job.STEPS)
        for name in ("pyproject.toml", "uv.lock", "VERSION"):
            (root / name).write_bytes((new / name).read_bytes())
        steps_packages.run_packages(root, ID, step, ready, world.uv, env=world.env)
    found = {n: d["version"] for n, d in uc.dists(uc.site_packages(root / ".venv")).items()}
    assert found == {"hub": "2.0", "transformers": "2.0", "glue": glue, "torch": torch}
    world.run(root, "pip", "check", "--python", str(mover.venv_of(root)))
    assert uc._plan_torch(root, root, True)["update"] is False, "the next start would do it again"


# --------------------------------------------------------------- what is new

def _installed(root: Path, **versions) -> None:
    for name, version in versions.items():
        d = root / ".venv" / "Lib" / "site-packages" / f"{name}-{version}.dist-info"
        d.mkdir(parents=True)
        (d / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")


def _two_releases(tmp_path, have, before="5.1", after="5.2"):
    root = _lock(tmp_path / "root", {"transformers": (before, [])}, hf=["transformers"])
    new = _lock(tmp_path / "new", {"transformers": (after, [])}, hf=["transformers"])
    _installed(root, torch="2.14.1", transformers=have)
    return uc._behind(new, root, uc.dists(uc.site_packages(root / ".venv")))


def test_an_older_package_and_the_last_releases_own_are_behind_a_newer_one_of_the_person_is_not(
        tmp_path):
    assert _two_releases(tmp_path / "a", "5.0") == ["transformers>=5.2"]
    assert _two_releases(tmp_path / "b", "5.1") == ["transformers==5.2"]
    assert _two_releases(tmp_path / "c", "5.3") == []
    assert _two_releases(tmp_path / "d", "5.2") == []
    assert _two_releases(tmp_path / "e", "5.1", after="5.0.9") == ["transformers==5.0.9"]


def test_a_package_that_is_not_installed_is_no_difference(tmp_path):
    root = _lock(tmp_path, {"transformers": ("5", []), "peft": ("1", [])},
                 hf=["transformers", "peft"])
    _installed(root, torch="2.14.1", transformers="5")
    assert uc._behind(root, root, uc.dists(uc.site_packages(root / ".venv"))) == []


def test_the_pytorch_of_a_mac_counts_as_setups_own(tmp_path, monkeypatch):
    root = _lock(tmp_path, {"transformers": ("5.2", [])}, hf=["transformers"])
    (root / "pyproject.toml").write_text(
        '[project]\nname = "localm"\n[project.optional-dependencies]\nhf = ["transformers"]\n',
        encoding="utf-8")
    _installed(root, torch="2.14.1", torchvision="0.29.1", transformers="5.1")
    monkeypatch.setattr(uc, "_llama_backend", lambda _root: "metal")
    monkeypatch.setattr(uc, "torch_args", lambda *a: "torch torchvision")
    plan = uc._plan_torch(root, root, True)
    assert plan["update"] and not plan["kept"] and plan["items"][0][-2:] == ["torch", "torchvision"]
    assert plan["note"] == "updates the PyTorch stack: transformers 5.1 (wants >=5.2)"
    assert uc.plan_torch_for_card(root)["update"] is False, "the card needs no other PyTorch"


def test_the_bundled_rocm_build_is_installed_with_the_locked_packages(tmp_path, monkeypatch):
    root = _lock(tmp_path, {"transformers": ("5.2", [])}, hf=["transformers"])
    (root / "pyproject.toml").write_text('[project]\nname = "localm"\n', encoding="utf-8")
    _installed(root, torch="2.11.0+rocm7.13.0")
    monkeypatch.setattr("localm.updater._uv_for_deps", lambda _root: "uv")
    _reqs, commands, _line = uc.torch_step(root, "-e .[gpu]")
    assert commands[0][-2:] == ["-c", hwdetect.TORCH_PINS_FILE]
    assert len(list(uc._commands({"name": "pytorch", "items": commands}, root))) == 1
    assert (root / hwdetect.TORCH_PINS_FILE).read_text(encoding="utf-8") == "transformers==5.2\n"


def test_setup_bat_installs_the_bundled_rocm_build_with_the_locked_packages():
    lines = [ln.strip() for ln in (ROOT / "setup.bat").read_text(encoding="utf-8").splitlines()]
    at = next(i for i, ln in enumerate(lines) if '".[gpu,audio]"' in ln and ln.startswith("set "))
    assert lines[at - 3:at + 2] == [
        r'.venv\Scripts\python -P -m localm.hwdetect torch-pins --without-torch --out ".venv\localm-torch-pins.txt"',
        'if "!errorlevel!"=="0" (', 'set "UVNAME=Installing PyTorch"',
        r'set "UVARGS=pip install -p .venv -e ".[gpu,audio]" -c ".venv\localm-torch-pins.txt""',
        "call :uv_step"]


# ------------------------------------------------------------ the update's test

@pytest.mark.parametrize("fails,models,said", [
    ("", True, None), ("transformers", True, "the new transformers does not load: broken"),
    ("transformers", False, None), ("torch", True, "the new PyTorch does not load: broken")])
def test_an_update_tests_transformers_with_the_new_pytorch(tmp_path, monkeypatch, fails, models,
                                                           said):
    _installed(tmp_path, torch="2.14.1", transformers="5.2")
    loads = {"import torch": "torch", steps_update._MODELS: "transformers"}
    monkeypatch.setattr(steps_update, "run_child",
                        lambda argv, **k: (int(loads[argv[-1]] == fails), "broken"))
    why = steps_update.why_torch_fails(tmp_path / ".venv", env={}, models=models)
    assert why == said
