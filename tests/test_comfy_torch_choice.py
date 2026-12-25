# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which PyTorch the managed ComfyUI gets on a PC with several makers' graphics, and
what happens to an installed one made for Intel graphics beside an AMD card: no update
replaces it, the user is told, and the user's own command does."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import hwdetect, updater_components as uc
from localm.media import managed_comfy_fresh as fresh
from localm.media import managed_comfy_packages as packages
from localm.media import managed_comfy_update as upd

REPO = Path(__file__).resolve().parents[1]
XPU = "2.16.0+xpu"


def _det(vendors, *labels, archs=(), **kw):
    return hwdetect.Detection(vendors=list(vendors), gpu_names="\n".join(labels).lower(),
                              gpu_labels=list(labels), gpu_archs=list(archs), **kw)


RX9070 = "AMD Radeon RX 9070 XT"
UHD = "Intel UHD Graphics 770"
AMD_BESIDE_INTEL = _det(["amd", "intel"], RX9070, UHD, archs=["gfx1201"])
AMD_ALONE = _det(["amd"], RX9070, archs=["gfx1201"])

MACHINES = [
    ("amd card, intel graphics", AMD_BESIDE_INTEL, "rocm", "gfx120X-all/"),
    ("the same, chip not read", _det(["amd", "intel"], RX9070, UHD), "rocm", "gfx120X-all/"),
    ("rx 6800, intel graphics", _det(["amd", "intel"], "AMD Radeon RX 6800", UHD,
                                     archs=["gfx1030"]), "rocm", "gfx103X-all/"),
    ("amd card, intel card", _det(["amd", "intel"], RX9070, "Intel Arc B580 Graphics",
                                  archs=["gfx1201"]), "rocm", "gfx120X-all/"),
    ("ryzen graphics, intel card", _det(["amd", "intel"], "AMD Radeon Graphics",
                                        "Intel Arc B580 Graphics", archs=["gfx1036"]), "xpu", "xpu"),
    ("ryzen graphics by name, intel card", _det(["amd", "intel"], "AMD Radeon 780M Graphics",
                                                "Intel Arc A770 Graphics"), "xpu", "xpu"),
    ("amd card without a pytorch, intel graphics",
     _det(["amd", "intel"], "AMD Radeon RX 5700 XT", UHD, archs=["gfx1010"]), "xpu", "xpu"),
    ("the same beside ryzen graphics",
     _det(["amd", "intel"], "AMD Radeon RX 5700 XT", "AMD Radeon Graphics", "Intel Arc A380 Graphics",
          archs=["gfx1010", "gfx1036"]), "xpu", "xpu"),
    ("amd card alone", AMD_ALONE, "rocm", "gfx120X-all/"),
    ("intel alone", _det(["intel"], UHD), "xpu", "xpu"),
    ("detection failed", _det([], probe_ok=False), "cpu", "cpu"),
]


@pytest.mark.parametrize("plat", ["win32", "linux"])
@pytest.mark.parametrize("name,det,variant,index", MACHINES, ids=[m[0] for m in MACHINES])
def test_the_pytorch_follows_the_card(monkeypatch, plat, name, det, variant, index):
    monkeypatch.setattr(sys, "platform", plat)
    spec = fresh.comfy_torch_spec(det)
    assert spec.index_url is not None
    assert (spec.variant, spec.index_url.split("/whl/")[1]) == (variant, index)


def test_an_nvidia_card_still_comes_first(monkeypatch):
    monkeypatch.setattr(hwdetect, "_cuda_is_blackwell", lambda: False)
    det = _det(["nvidia", "amd", "intel"], "NVIDIA GeForce RTX 4070", RX9070, UHD, archs=["gfx1201"])
    assert fresh.comfy_torch_spec(det).variant == "cuda"


def test_intels_pytorch_beside_an_amd_card_without_one_says_so():
    notes = {name: fresh.comfy_torch_spec(det).note for name, det, _v, _i in MACHINES}
    assert notes["amd card without a pytorch, intel graphics"] == fresh.NO_AMD_TORCH_NOTE
    assert notes["ryzen graphics, intel card"] == notes["intel alone"] == ""


# ------------------------------ an installed one ------------------------------

def _install(root: Path, torch: str, **marker) -> Path:
    """A managed ComfyUI at *root* with the PyTorch *torch*. Returns its site-packages."""
    from localm.media import source_archive
    root.mkdir(parents=True, exist_ok=True)
    (root / "main.py").write_text("v1\n", encoding="utf-8")
    source_archive.write_record(root, fresh.COMFYUI_REPO, "1" * 40, ["main.py"])
    (root / fresh.MARKER_FILENAME).write_text(json.dumps(
        {"source": "fresh", "commit": "1" * 40, "comfyui_version": "v0.42.1"} | marker),
        encoding="utf-8")
    from localm.media import managed_comfy as mc
    py = mc._venv_python_path(root)
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")
    site = root / "venv" / "Lib" / "site-packages"
    for name in ("torch", "torchvision"):
        d = site / f"{name}-{torch}.dist-info"
        d.mkdir(parents=True)
        (d / "METADATA").write_text(f"Name: {name}\nVersion: {torch}\n", encoding="utf-8")
    return site


@pytest.fixture
def machine(monkeypatch):
    """Sets the hardware this process and the asked localm tree see."""
    def use(det):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(hwdetect, "detect", lambda *a, **k: det)
        monkeypatch.setattr(uc, "comfy_info", lambda tree: {
            "torch": fresh.comfy_torch_install_args(fresh.comfy_torch_spec(det)), "nodes": [],
            "vendors": det.vendors, "card": fresh.amd_card(det)})
    return use


def _plan(home: Path, commit="1" * 40):
    return uc._plan_comfy({"commit": commit, "version": "v0.42.1"}, home, REPO, True)


def test_an_update_keeps_intels_pytorch_and_says_how_to_switch(tmp_path, machine):
    machine(AMD_BESIDE_INTEL)
    site = _install(uc.comfy_root(tmp_path), XPU)
    p = _plan(tmp_path)
    assert (p["update"], p["kept"]) == (False, True)
    assert p["note"] == (
        "kept the PyTorch of the managed ComfyUI (2.16.0+xpu, made for Intel graphics); it cannot "
        "use your RX 9070 XT. To switch: localm comfy update --reinstall-requirements "
        "(downloads several GB)")
    assert packages.torch_args(site, keep=True) is None


def test_a_new_comfyui_version_keeps_intels_pytorch_too(tmp_path, machine):
    machine(AMD_BESIDE_INTEL)
    _install(uc.comfy_root(tmp_path), XPU)
    p = _plan(tmp_path, commit="2" * 40)
    assert p["update"] is True and not any("PyTorch" in i for i in p["items"])
    assert "kept the PyTorch of the managed ComfyUI" in p["note"]
    said = uc.remarks([p, uc._new("uv") | {"note": "a note"}])
    assert len(said) == 2 and said[0].startswith("kept the PyTorch of the managed ComfyUI")
    assert "updates the managed" not in said[0] and said[1] == "a note"


def test_the_sentence_reaches_the_update_and_doctor(tmp_path, machine, monkeypatch, capsys):
    """Both read it from the plan, also when ComfyUI's own version moves."""
    import importlib
    from localm import updater
    from localm.cli import update_prepare
    from localm import updater_runtime
    machine(AMD_BESIDE_INTEL)
    _install(uc.comfy_root(tmp_path), XPU)
    moves = _plan(tmp_path, commit="2" * 40)
    plans = [moves if n == "comfyui" else uc._new(n) for n in uc.ORDER]
    monkeypatch.setattr(uc, "plan", lambda *a, **k: plans)
    monkeypatch.setattr(updater_runtime, "plan", lambda *a, **kw: {"note": None, "reprovision": False})
    monkeypatch.setattr(updater, "_deps_env", lambda root: {})
    monkeypatch.setattr(update_prepare, "_prepare_comfyui", lambda *a: {})
    out = update_prepare._prepare(tmp_path, "u", "uv", lambda m: None)
    assert [n for n in out["notes"] if "it cannot use your RX 9070 XT" in n]
    importlib.import_module("localm.cli.doctor")._check_components()
    shown = " ".join(capsys.readouterr().out.split())
    assert "it cannot use your RX 9070 XT" in shown


@pytest.mark.parametrize("archs,variant", [(["gfx1201", "gfx1010"], "rocm"), ([], "rocm"),
                                           (["gfx1010", "gfx1201"], "xpu")])
def test_of_two_amd_cards_the_one_amds_pytorch_is_for_is_named(archs, variant):
    """AMD's PyTorch is taken only when the first card is one it is for."""
    det = _det(["amd", "intel"], "AMD Radeon RX 5700 XT", RX9070, UHD, archs=archs)
    assert fresh.comfy_torch_spec(det).variant == variant
    assert fresh.amd_card(det) == "RX 9070 XT"


def test_the_users_own_command_switches_to_amds_pytorch(tmp_path, machine):
    machine(AMD_BESIDE_INTEL)
    site = _install(uc.comfy_root(tmp_path), XPU)
    args = packages.torch_args(site)
    assert args is not None
    assert args[0] == hwdetect.amd_rocm_win_torch_packages()[0]
    assert args[-1].endswith("/gfx120X-all/")


@pytest.mark.parametrize("build", [XPU, "2.9.1+cu126", "2.9.1+cpu", "2.9.1+rocm7.13.0"])
def test_a_build_no_card_here_needs_is_replaced_by_the_next_update(tmp_path, machine, build):
    """Intel's build without Intel graphics, NVIDIA's after a change of the card, the
    processor's, and an older one of AMD's."""
    machine(AMD_ALONE)
    site = _install(uc.comfy_root(tmp_path), build)
    p = _plan(tmp_path)
    assert (p["update"], p["kept"]) == (True, False)
    assert p["items"][0].startswith(f"PyTorch: torch {build} (wants ==")
    assert packages.torch_args(site, keep=True) is not None


def test_nvidias_build_is_replaced_beside_intel_graphics_when_its_card_is_gone(tmp_path, machine):
    machine(AMD_BESIDE_INTEL)
    site = _install(uc.comfy_root(tmp_path), "2.9.1+cu126")
    assert _plan(tmp_path)["update"] is True
    assert packages.torch_args(site, keep=True) is not None


def test_intels_pytorch_on_an_intel_card_is_no_topic(tmp_path, machine):
    machine(_det(["amd", "intel"], "AMD Radeon Graphics", "Intel Arc B580 Graphics",
                 archs=["gfx1036"]))
    root = uc.comfy_root(tmp_path)
    _install(root, XPU)
    p = _plan(tmp_path)
    assert (p["update"], p["kept"], p["note"]) == (False, False, None)
    assert packages.unfit_torch(root) is None


RELEASE = ("torch==2.14.1", "torchvision==0.29.1")


@pytest.mark.parametrize("platform, macos, det, packages_", [
    ("win32", "", _det(["intel"], "Intel Arc B580 Graphics"), RELEASE),
    ("linux", "", _det(["intel"], "Intel Arc B580 Graphics"), RELEASE),
    ("darwin", "15.6", _det(["apple"], "Apple M4"), RELEASE),
    ("darwin", "13.7", _det(["apple"], "Apple M1"), ("torch", "torchvision")),
    ("linux", "", _det([]), ("torch", "torchvision")),
    ("win32", "", _det(["nvidia"], "NVIDIA GeForce RTX 4090"), ("torch", "torchvision"))])
def test_a_new_comfyui_gets_the_pytorch_of_a_new_install_on_intel_and_a_mac(monkeypatch, platform, macos, det, packages_):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(hwdetect.platform, "mac_ver", lambda: (macos, ("", "", ""), "arm64"))
    spec, asked = fresh.new_torch_spec(det), fresh.comfy_torch_spec(det)
    assert spec.packages == packages_ and asked.packages == ("torch", "torchvision")
    assert (spec.variant, spec.index_url) == (asked.variant, asked.index_url)


def test_setting_a_comfyui_up_asks_for_that_pytorch(monkeypatch):
    class Asked(Exception):
        pass

    def asked(det):
        raise Asked(det)
    monkeypatch.setattr(fresh, "new_torch_spec", asked)
    with pytest.raises(Asked):
        fresh.provision_fresh({}, det=_det(["intel"], "Intel Arc B580 Graphics"))


def test_an_installed_comfyui_on_an_intel_card_keeps_its_newer_pytorch(tmp_path, machine):
    """Through an update, also to another ComfyUI version, and through the user's own command."""
    machine(_det(["intel"], "Intel Arc B580 Graphics"))
    site = _install(uc.comfy_root(tmp_path), XPU)
    for commit in ("1" * 40, "2" * 40):
        assert not any("PyTorch" in i for i in _plan(tmp_path, commit=commit)["items"])
    assert packages.torch_args(site) is packages.torch_args(site, keep=True) is None


def test_a_comfyui_that_moves_to_an_intel_card_gets_the_release(tmp_path, machine):
    machine(_det(["intel"], "Intel Arc B580 Graphics"))
    site = _install(uc.comfy_root(tmp_path), "2.14.1+cu126")
    assert packages.torch_args(site)[:3] == ["torch==2.14.1+xpu", "torchvision==0.29.1+xpu", "--index-url"]


def test_the_unfit_pytorch_is_told_with_the_card(tmp_path, machine):
    machine(AMD_BESIDE_INTEL)
    root = uc.comfy_root(tmp_path)
    _install(root, XPU)
    assert packages.unfit_torch(root) == {"build": XPU, "card": "RX 9070 XT"}


@pytest.mark.parametrize("build,marker,record", [
    ("2.11.0+rocm7.13.0", {}, True), ("2.9.1+cu126", {}, True), ("2.9.1", {}, True),
    (XPU, {"comfyui_version": None}, True), (XPU, {}, False)])
def test_nothing_is_detected_or_told_otherwise(tmp_path, monkeypatch, build, marker, record):
    root = tmp_path / "comfyui"
    _install(root, build, **marker)
    if not record:
        from localm.media import source_archive
        monkeypatch.setattr(source_archive, "tree_commit", lambda r: None)
    monkeypatch.setattr(hwdetect, "detect", lambda *a, **k: pytest.fail("detected"))
    assert packages.unfit_torch(root) is None


def test_the_tree_tells_the_makers_and_the_card(monkeypatch):
    info = uc.comfy_info(REPO)
    assert info is not None
    assert isinstance(info["vendors"], list) and info["card"]


ROCM = "2.11.0+rocm7.13.0"


@pytest.mark.parametrize("installed,coming,gone", [
    ({"torch": XPU, "triton-xpu": "3.9.1"}, {"torch": ROCM}, ["triton-xpu"]),
    ({"torch": XPU, "triton-xpu": "3.9.1"}, {"torch": "2.17.0+xpu"}, []),
    ({"torch": XPU, "triton-xpu": "3.9.1"}, {"torch": ROCM, "triton-xpu": "3.10"}, []),
    ({"torch": XPU, "triton-xpu": "3.9.1"}, {"aiohttp": "3.0"}, []),
    ({"torch": "2.9.1+rocm7.13.0", "triton-xpu": "3.9.1"}, {"torch": ROCM}, []),
    ({"torch": XPU, "triton": "3.5.0", "triton-windows": "3.5.0"}, {"torch": ROCM}, []),
    ({"triton-xpu": "3.9.1"}, {"torch": ROCM}, [])])
def test_intels_triton_goes_with_intels_pytorch(installed, coming, gone):
    """Not with another maker's, and no Triton the user installed under another name."""
    assert packages.leaving({n: {"version": v} for n, v in installed.items()}, coming) == gone


GFX103, GFX120 = "rocm-sdk-libraries-gfx103x-all", "rocm-sdk-libraries-gfx120x-all"


@pytest.mark.parametrize("installed,coming,gone", [
    ({"torch": ROCM, GFX103: "7.13.0", GFX120: "7.13.0"}, {"torch": ROCM, GFX103: "7.13.0"}, [GFX120]),
    ({"torch": ROCM, GFX120: "7.13.0"}, {"torch": ROCM, GFX120: "7.13.0"}, []),
    ({"torch": ROCM, GFX120: "7.13.0"}, {"aiohttp": "3.0"}, [])])
def test_the_library_of_another_amd_family_goes_with_its_pytorch(installed, coming, gone):
    assert packages.leaving({n: {"version": v} for n, v in installed.items()}, coming) == gone


@pytest.mark.parametrize("built,gone", [("gfx103x", [GFX120]), ("gfx120x", [GFX103]), ("", []), ("gfx117x", [])])
def test_only_the_library_of_the_fetched_family_stays(built, gone):
    assert uc.amd_libraries_left(["torch", "rocm-sdk-core", GFX103, GFX120], built) == gone


@pytest.mark.parametrize("staged", [True, False])
def test_the_fetched_pytorch_says_which_library_goes(monkeypatch, tmp_path, staged):
    from types import SimpleNamespace

    from localm import pyinstall
    from localm.update_mechanism import packages as staging
    for folder, names in (("venv", (GFX103, GFX120)), ("stage", ("rocm",))):
        for name in names:
            info = tmp_path / folder / "Lib" / "site-packages" / f"{name.replace('-', '_')}-7.13.0.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Name: {name}\nVersion: 7.13.0\n" + (
                "Requires-Dist: rocm-sdk-libraries-gfx103X-all==7.13.0; extra == \"libraries\"\n"
                if name == "rocm" else ""), encoding="utf-8")
    told = []
    monkeypatch.setattr(pyinstall, "check_command", lambda argv, tree: None)
    monkeypatch.setattr(staging, "stage_leaving", lambda root, update_id, names: told.append(names))
    future = SimpleNamespace(uv="uv", tree=tmp_path, root=tmp_path, id="x", stage=tmp_path / "stage",
                             venv=tmp_path / "venv", staged=staged, add=lambda argv: True)
    uc.fetch_pytorch(future, [["pip", "install", "torch"]], lambda line: None)
    assert told == ([[GFX120]] if staged else [])


def test_the_switch_takes_intels_triton_out(tmp_path, machine, monkeypatch):
    """The real preparation of the update, with a stand-in for pip."""
    import zipfile
    from localm.update_mechanism import mover, steps
    from localm.update_mechanism import packages as moved
    machine(AMD_BESIDE_INTEL)
    root = uc.comfy_root(tmp_path)
    site = _install(root, XPU)
    triton = site / "triton_xpu-3.9.1.dist-info"
    triton.mkdir()
    (triton / "METADATA").write_text("Name: triton_xpu\nVersion: 3.9.1\n", encoding="utf-8")

    def pip(cmd, **kw):
        if "--report" in cmd:
            Path(cmd[cmd.index("--report") + 1]).write_text(json.dumps({"install": [
                {"metadata": {"name": "torch", "version": ROCM},
                 "download_info": {"url": "https://x/torch.whl"}}]}), encoding="utf-8")
        elif "wheel" in cmd:
            with zipfile.ZipFile(Path(cmd[cmd.index("--wheel-dir") + 1]) / "torch.whl", "w"):
                pass
        return True, ""
    noted = []
    monkeypatch.setattr(moved, "note_staged", lambda *a: noted.append(a))
    with steps.Work(root) as work:
        assert packages.prepare(work, site.parent.parent / "Scripts" / "python.exe", tmp_path / "none",
                                on_progress=None, say=lambda m: None, run=pip) is True
    (_root, _id, step, installed, gone), = noted
    assert (step, list(installed), gone) == (mover.VENV, ["torch"], ["triton-xpu"])


# ------------------------------ who passes what -------------------------------

def test_an_update_of_localm_keeps_and_the_users_command_does_not(tmp_path, monkeypatch):
    from localm.cli import update_prepare
    from localm.media import managed_comfy as mc
    from localm.update_mechanism import job, steps
    seen = []
    monkeypatch.setattr(upd, "prepare", lambda *a, **k: seen.append(k.get("keep_torch"))
                        or upd.Prepared("t", "p"))
    monkeypatch.setattr(upd, "package_indexes", lambda: [])
    monkeypatch.setattr(mc, "managed_comfy_paths", lambda: SimpleNamespace(root=tmp_path / "c"))
    monkeypatch.setattr(mc, "why_managed_comfy_is_unsettled", lambda s: None)
    monkeypatch.setattr(mc, "_acquire_update_lock", lambda *a: (True, ""))
    monkeypatch.setattr(mc, "_release_update_lock", lambda: None)
    monkeypatch.setattr(steps, "sweep", lambda f: None)
    monkeypatch.setattr(job, "own_part", lambda *a: None)
    monkeypatch.setattr(update_prepare, "_located", lambda r, f: "c")
    update_prepare._prepare_comfyui(tmp_path, "u", {"label": "ComfyUI"}, lambda m: None)
    assert seen == [True]


def test_the_first_start_after_an_update_keeps():
    cmd = next(uc._commands({"name": "comfyui"}, REPO))
    assert cmd[-2:] == ["--reinstall-requirements", "--keep-torch"]


@pytest.mark.parametrize("argv,keep", [(["--reinstall-requirements"], False),
                                       (["--reinstall-requirements", "--keep-torch"], True)])
def test_comfy_update_hands_the_choice_on(monkeypatch, argv, keep):
    from click.testing import CliRunner
    from localm.cli.comfy import comfy_update
    from localm.media import managed_comfy as mc
    from localm.media.managed_comfy_provision import ProvisionResult
    seen = {}
    monkeypatch.setattr(mc, "is_managed_comfy_installed", lambda: True)
    monkeypatch.setattr(upd, "update_managed_comfy", lambda cfg, **k: seen.update(k) or
                        ProvisionResult(ok=True, status="noop", managed_root=Path("."), message="ok"))
    r = CliRunner().invoke(comfy_update, argv)
    assert r.exit_code == 0, r.output
    assert (seen["reinstall_requirements"], seen["keep_torch"]) == (True, keep)


@pytest.mark.parametrize("keep", [False, True])
def test_preparing_an_update_hands_the_choice_to_the_packages(tmp_path, monkeypatch, keep):
    from localm.update_mechanism import steps
    root = tmp_path / "comfyui"
    _install(root, XPU)
    seen = []
    monkeypatch.setattr(packages, "prepare", lambda *a, **k: seen.append(k["keep_torch"]) or False)
    monkeypatch.setattr(upd, "_stage_nodes", lambda *a: None)
    monkeypatch.setattr(upd, "_stage_patches", lambda *a: [])
    with steps.Work(root) as work:
        upd.prepare(work, root, repo="r", target="1" * 40, version=None, reinstall=True,
                    on_progress=None, say=lambda m: None, keep_torch=keep)
    assert seen == [keep]


# --------------------------------- the texts ----------------------------------

def test_comfy_status_names_the_unfit_pytorch(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from localm.cli.comfy import comfy_status
    from localm.media import managed_comfy as mc
    monkeypatch.setattr(mc, "is_managed_comfy_installed", lambda: True)
    found = [{"build": XPU, "card": "RX 9070 XT"}, None]
    monkeypatch.setattr(packages, "unfit_torch", lambda root: found.pop(0))
    text = " ".join(CliRunner().invoke(comfy_status, ["--no-ping"]).output.split())
    assert ("PyTorch : 2.16.0+xpu, made for Intel graphics; it cannot use your RX 9070 XT. "
            "To switch: localm comfy update --reinstall-requirements") in text
    assert "PyTorch" not in CliRunner().invoke(comfy_status, ["--no-ping"]).output


@pytest.mark.parametrize("answer", [{"build": XPU, "card": "RX 9070 XT"}, None, OSError("x")])
def test_the_settings_panel_is_told(tmp_path, monkeypatch, answer):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import localm.config as cfg
    from localm.media import managed_comfy as mc
    from localm.plugins.gui.web import attach_gui
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    _install(mc.managed_comfy_paths().root, XPU)

    def look(root):
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(packages, "unfit_torch", look)
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=lambda name: {},
               active_model=lambda: "")
    with TestClient(app) as client:
        r = client.get("/api/comfy/managed-status")
    assert r.status_code == 200, r.text
    assert r.json()["torch_unfit"] == (answer if isinstance(answer, dict) else None)


AMD_INDEX = "https://repo.amd.com/rocm/whl/{}-all/"
NAMES = ["torch", "torchvision", "rocm", "rocm-sdk-core"]


@pytest.mark.parametrize("family,rocm,library,taken", [
    ("gfx120X", True, None, [*NAMES, GFX120]),       # rocm names the family
    ("gfx120X", False, "wanted", [*NAMES, GFX120]),  # rocm is broken too, the library names it
    ("gfx120X", False, "there", NAMES),
    ("gfx103X", True, None, [])])                    # the lock has these, with checksums
def test_a_broken_amd_package_is_fetched_for_the_family_it_was(tmp_path, monkeypatch, family, rocm, library, taken):
    """After an exchange that was put back; both families have the same versions."""
    from localm.update_mechanism import mover, steps_packages
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    venv = tmp_path / ".venv"
    site = venv / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes((REPO / "uv.lock").read_bytes())
    has = {"rocm": f'Requires-Dist: rocm-sdk-libraries-{family}-all==7.13.0; extra == "libraries"\n'} if rocm else {}
    if library == "there":
        has[GFX120] = ""
    for name, more in has.items():
        info = site / f"{name.replace('-', '_')}-7.13.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 7.13.0\n{more}", encoding="utf-8")
    wanted = [("torch", ROCM.replace("2.9.1", "2.11.0")), ("torchvision", "0.26.0+rocm7.13.0"),
              ("rocm", "7.13.0"), ("rocm-sdk-core", "7.13.0"), ("timm", "1.0.30")]
    if GFX120 in taken:
        wanted.append((GFX120, "7.13.0"))
    ran = []

    def run(argv, cwd, env):
        listing = argv[argv.index("-r") + 1]
        with open(listing, encoding="utf-8") as fh:
            ran.append((argv, [line.split(" ")[0].split("===")[0] for line in fh]))
        return 0, ""
    monkeypatch.setattr(mover, "work_folder", lambda root, update_id: tmp_path)
    monkeypatch.setattr(steps_packages, "_until_free", lambda *a: None)
    monkeypatch.setattr(steps_packages, "_keep_edits", lambda *a: None)
    steps_packages.reinstall(tmp_path, "x", mover.PACKAGES, wanted, "uv", env={}, run=run)
    amd = [(argv, names) for argv, names in ran if AMD_INDEX.format(family) in argv]
    assert [n for _argv, names in amd for n in names] == taken
    rest = [n for argv, names in ran if (argv, names) not in amd for n in names]
    assert sorted(rest) == sorted(n for n, _v in wanted if n not in taken)


@pytest.mark.parametrize("there,wanted", [
    ((), NAMES),
    ((), ["torch"]),              # the lock has it, for the RX 6000
    (("rocm",), ["torch"]),       # rocm is there and names no family
    ((GFX103, GFX120), ["rocm"])])
def test_a_broken_amd_package_of_an_unknown_family_is_not_guessed(tmp_path, monkeypatch, there, wanted):
    from localm.update_mechanism import mover, steps_packages
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    site.mkdir(parents=True)
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes((REPO / "uv.lock").read_bytes())
    for name in there:
        info = site / f"{name.replace('-', '_')}-7.13.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 7.13.0\n", encoding="utf-8")
    monkeypatch.setattr(mover, "work_folder", lambda root, update_id: tmp_path)
    monkeypatch.setattr(steps_packages, "_until_free", lambda *a: None)
    monkeypatch.setattr(steps_packages, "_keep_edits", lambda *a: None)
    versions = {"torch": "2.11.0+rocm7.13.0", "torchvision": "0.26.0+rocm7.13.0"}
    with pytest.raises(mover.Refused, match="does not say which AMD cards"):
        steps_packages.reinstall(
            tmp_path, "x", mover.PACKAGES, [(n, versions.get(n, "7.13.0")) for n in wanted], "uv", env={},
            run=lambda *a: pytest.fail("fetched"))


@pytest.mark.parametrize("version", ["2.9.0+rocm7.2", "2.9.1+cu126"])
def test_a_pytorch_that_is_not_amds_own_keeps_its_way_beside_a_rocm_left_over(tmp_path, version):
    from localm.update_mechanism import steps_packages
    for name in ("rocm", GFX103):
        info = tmp_path / "Lib" / "site-packages" / f"{name.replace('-', '_')}-7.13.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 7.13.0\n", encoding="utf-8")
    assert steps_packages._amd_builds(REPO, tmp_path, [("torch", version), ("rocm-docs-core", "1.0")]) == (
        "https://repo.amd.com/rocm/whl/gfx103X-all/", [])


@pytest.mark.parametrize("version", ["2.9.0+rocm7.2", "2.9.1+cu126"])
def test_a_pytorch_that_is_not_amds_own_keeps_its_way(tmp_path, version):
    from localm.update_mechanism import steps_packages
    (tmp_path / "Lib" / "site-packages").mkdir(parents=True)
    assert steps_packages._amd_builds(REPO, tmp_path, [("torch", version)]) == ("", [])


def test_the_other_packages_are_put_back_before_amds_are_refused(tmp_path, monkeypatch):
    from localm.update_mechanism import mover, steps_packages
    (tmp_path / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    (tmp_path / "uv.lock").write_bytes((REPO / "uv.lock").read_bytes())
    monkeypatch.setattr(mover, "work_folder", lambda root, update_id: tmp_path)
    monkeypatch.setattr(steps_packages, "_until_free", lambda *a: None)
    monkeypatch.setattr(steps_packages, "_keep_edits", lambda *a: None)
    ran = []
    with pytest.raises(mover.Refused, match="does not say which AMD cards"):
        steps_packages.reinstall(tmp_path, "x", mover.PACKAGES, [("rocm", "7.13.0"), ("a-package", "1.0")],
                                 "uv", env={}, run=lambda argv, cwd, env: ran.append(argv) or (0, ""))
    assert len(ran) == 1 and (tmp_path / "other.txt").read_text(encoding="utf-8") == "a-package===1.0\n"


def test_amds_packages_per_chip_keep_their_way(tmp_path):
    """AMD's other index: one device package per chip beside the same rocm and torch."""
    from localm.update_mechanism import steps_packages
    (tmp_path / "Lib" / "site-packages").mkdir(parents=True)
    wanted = [("torch", "2.12.0+rocm7.14.0"), ("rocm", "7.14.0"), ("rocm-sdk-device-gfx1030", "7.14.0")]
    assert steps_packages._amd_builds(REPO, tmp_path, wanted) == ("", [])


@pytest.mark.parametrize("platform,taken", [("linux", ["torch", "rocm"]), ("win32", [])])
def test_only_windows_takes_the_locks_files_of_the_rx_6000(tmp_path, monkeypatch, platform, taken):
    from localm.update_mechanism import steps_packages
    monkeypatch.setattr(hwdetect.sys, "platform", platform)
    monkeypatch.setattr(hwdetect, "amd_torch_built_for", lambda site: "gfx103x")
    (tmp_path / "Lib" / "site-packages").mkdir(parents=True)
    wanted = [("torch", "2.11.0+rocm7.13.0"), ("rocm", "7.13.0")]
    index, found = steps_packages._amd_builds(REPO, tmp_path, wanted)
    assert index == AMD_INDEX.format("gfx103X") and [n for n, _v in found] == taken
