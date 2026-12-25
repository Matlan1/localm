# SPDX-License-Identifier: AGPL-3.0-or-later
"""An update and a second setup on a PC whose graphics card is of another maker than the
one LocaLM was installed for, or is away: the update goes on, the runtime is exchanged
or left, and PyTorch is replaced."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from localm import hwdetect, updater_runtime
from localm import setup_llama as sl
from localm.cli import update_prepare
from localm.hwdetect import Detection
from localm.setup_llama import card_family, cli
from localm.update_mechanism import job, steps
from tests.test_update_runtime_reprovision import (_PINS_032, _lib, _provision,  # noqa: F401
                                                   _tree, cfg)

RTX = "NVIDIA GeForce RTX 4070"
RX = "AMD Radeon RX 9070 XT"
UHD = "Intel UHD Graphics 770"
RYZEN = "AMD Radeon Graphics"


def _pc(*names, archs=(), tools=(), **kw):
    """What ``detect`` answers on a PC that lists the adapters *names*; *tools* are makers
    only a left-over program stands for."""
    vendors = {hwdetect.label_vendor(n) for n in names} | set(tools)
    return Detection(vendors=[v for v in hwdetect.VENDORS if v in vendors],
                     gpu_names="\n".join(names).lower(), gpu_archs=list(archs),
                     gpu_labels=[n for n in names if hwdetect.label_vendor(n)], **kw)


@pytest.fixture
def pc(monkeypatch):
    """A Windows x64 PC without a ROCm toolkit; call it with what :func:`_pc` takes."""
    for module in (hwdetect.sys, card_family.sys):
        monkeypatch.setattr(module, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)

    def set_(*names, **kw):
        det = _pc(*names, **kw)
        monkeypatch.setattr(hwdetect, "detect", lambda *a: det)
        monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: list(det.gpu_archs))
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: SimpleNamespace(
            present="nvidia" in det.vendors, cuda_line="cuda-12"))
        return det
    return set_


@pytest.mark.parametrize("backend, names, kw, answer", [
    ("cuda", (RX,), {"archs": ["gfx1201"]}, "amd-rocm"),
    ("cuda", (RX, UHD), {"archs": ["gfx1201"]}, "amd-rocm"),
    ("cuda", ("AMD Radeon RX 580",), {}, "vulkan"),
    ("cuda", ("Intel Arc B580 Graphics",), {}, "sycl"),
    ("amd-rocm", (RTX,), {}, "cuda"),
    ("amd-rocm", (RTX,), {"tools": ("amd",)}, "cuda"),
    ("cuda", (RX,), {"archs": ["gfx1201"], "tools": ("nvidia",)}, "amd-rocm"),
    ("amd-rocm", (), {"tools": ("amd",)}, "away"),
    ("hip", (RTX, UHD), {}, "cuda"),
    ("sycl", (RTX,), {}, "cuda"),
    ("amd-rocm", ("AMD Radeon RX 580",), {}, "vulkan"),
    ("hip", ("NVIDIA Corporation Device 2c02",), {}, "cuda"),
    ("amd-rocm", (RTX, RYZEN), {"archs": ["gfx1036"]}, "cuda"),
    ("hip", (RTX, RYZEN), {"archs": ["gfx1036"]}, ""),
    ("amd-rocm", (RTX, RYZEN), {}, "cuda"),
    ("amd-rocm", (RYZEN,), {}, ""),
    ("amd-rocm", (RYZEN,), {"archs": ["gfx1036"]}, "away"),
    ("sycl", (RTX, "Intel UHD Graphics 630"), {}, "cuda"),
    ("cuda", (UHD,), {}, "away"),
    ("cuda", ("Intel Arc B390",), {}, "away"),
    ("cuda", ("AMD Radeon 780M Graphics",), {"archs": ["gfx1103"]}, "away"),
    ("cuda", (), {}, "away"),
    ("cuda", (RTX,), {}, ""),
    ("cuda", (RTX, RX), {"archs": ["gfx1201"]}, ""),
    ("amd-rocm", (RX,), {"archs": ["gfx1201"]}, ""),
    ("sycl", (UHD, RTX), {}, ""),
    ("vulkan", (RX,), {"archs": ["gfx1201"]}, ""),
    ("cpu", (RX,), {"archs": ["gfx1201"]}, ""),
    ("custom", (RX,), {"archs": ["gfx1201"]}, ""),
    ("cuda", (), {"probe_ok": False}, ""),
    ("cuda", (), {"probe_ok": False, "tools": ("amd",)}, ""),
])
def test_a_build_no_card_of_the_pc_can_use(pc, backend, names, kw, answer):
    pc(*names, **kw)
    assert sl.foreign_build(backend) == answer


@pytest.mark.parametrize("line, maker, archs, answer", [
    ("advanced micro devices, inc. [amd/ati] device 7590", "amd", ["gfx1201"], "amd-rocm"),
    ("advanced micro devices, inc. [amd/ati] device 7590", "amd", [], ""),
    ("intel corporation device e20b", "intel", [], ""),
    ("intel corporation device e20b\n00:02.0 vga compatible controller: intel corporation "
     "raptor lake-s gt1 [uhd graphics 770]", "intel", [], ""),
    ("intel corporation hd graphics 620 (rev 02)", "intel", [], "away")])
def test_a_card_linux_has_no_name_for(pc, line, maker, archs, answer):
    det = pc(archs=archs, tools=(maker,))
    det.gpu_names = f"03:00.0 vga compatible controller: {line}"
    assert sl.foreign_build("cuda") == answer


def test_only_an_update_exchanges_the_build_of_another_maker(pc, tmp_path, cfg):  # noqa: F811
    pc(RX, archs=["gfx1201"])
    inst, staged = _tree(tmp_path / "inst"), _tree(tmp_path / "s", _PINS_032)
    _provision(inst, "cuda", "b11757")
    start = updater_runtime.plan(staged, inst)
    assert (start["backend"], start["target"], "replaces" in start) == ("cuda", "b11928", False)
    update = updater_runtime.plan(staged, inst, updating=True)
    assert (update["reprovision"], update["backend"], update["target"], update["replaces"],
            update["foreign"]) == (True, "amd-rocm", "b1355-cpu-b11908", "cuda", "b11928")
    assert update["note"] == ("moves the runtime from cuda to amd-rocm: the cuda build cannot "
                              "use a graphics card of this PC")


@pytest.mark.parametrize("choice, target", [({"llama_runtime_tag": "b11000"}, "b11000"),
                                            ({}, "b11928")])
def test_the_exchange_installs_the_build_setup_llama_would(pc, tmp_path, cfg,  # noqa: F811
                                                           monkeypatch, choice, target):
    pc(RTX)
    monkeypatch.setattr(sl, "pinned_tag", lambda: choice.get("llama_runtime_tag"))
    monkeypatch.setattr(sl, "tracks_latest", lambda: False)
    inst = _tree(tmp_path / "inst")
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    update = updater_runtime.plan(_tree(tmp_path / "s"), inst, updating=True)
    assert (update["reprovision"], update["backend"], update["target"]) == (True, "cuda", target)


def test_an_update_does_not_move_to_the_graphics_of_the_processor_beside_a_card(
        pc, tmp_path, cfg):  # noqa: F811
    inst, staged = _tree(tmp_path / "inst"), _tree(tmp_path / "s")
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    pc(RTX, RYZEN, archs=["gfx1036"])
    assert updater_runtime.plan(staged, inst, updating=True)["backend"] == "cuda"
    assert not updater_runtime.plan(staged, inst)["reprovision"]
    pc(RYZEN, archs=["gfx1036"])
    assert updater_runtime.plan(staged, inst, updating=True)["backend"] == "hip"


def test_who_follows_the_newest_build_keeps_the_runtime_in_an_update(pc, tmp_path, cfg,  # noqa: F811
                                                                     monkeypatch):
    pc(RTX)
    monkeypatch.setattr(sl, "pinned_tag", lambda: None)
    monkeypatch.setattr(sl, "tracks_latest", lambda: True)
    inst = _tree(tmp_path / "inst")
    _provision(inst, "amd-rocm", "b1349-cpu-b11719")
    staged = _tree(tmp_path / "s")
    update = updater_runtime.plan(staged, inst, updating=True)
    assert (update["backend"], update["away"], "replaces" in update) == ("amd-rocm", "cuda", False)
    updater_runtime._record_kept(_lib(inst), "amd-rocm", update["current"], update["target"],
                                 updater_runtime.NO_CARD)
    assert updater_runtime.plan(staged, inst)["reprovision"] is False


def test_a_start_says_why_the_runtime_was_kept(pc, tmp_path, cfg):  # noqa: F811
    pc(UHD)
    inst = _tree(tmp_path / "inst")
    _provision(inst, "cuda", "b11757")
    updater_runtime._record_kept(_lib(inst), "cuda", "b11757", "b11928", updater_runtime.NO_CARD)
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["note"] == (
        "kept the cuda runtime b11757: its graphics card was not in the PC at the last update; "
        "once the card is back: localm setup-llama --backend cuda --force")


@pytest.mark.parametrize("backend, cards, kw, installed, why, offered", [
    ("cuda", (RTX,), {}, "b11757", updater_runtime.NO_CARD, True),
    ("cuda", (), {}, "b11757", updater_runtime.NO_DRIVER, False),
    ("cuda", (RTX,), {}, "b11757", updater_runtime.NO_DRIVER, True),
    ("cuda", (UHD,), {}, "b11757", updater_runtime.NO_CARD, False),
    ("cuda", (RX,), {}, "b11757", updater_runtime.NO_CARD, False),
    ("cuda", (), {}, "b11757", updater_runtime.NO_CARD, False),
    ("cuda", (RTX,), {"probe_ok": False}, "b11757", updater_runtime.NO_CARD, False),
    ("sycl", (UHD, RTX), {}, "b11757", updater_runtime.NO_CARD, False),
    ("cuda", (RTX,), {}, "b11928", updater_runtime.NO_CARD, False),
    ("cuda", (RTX,), {}, "b11757", "no device", False)])
def test_a_kept_runtime_can_be_updated_once_its_card_is_back(pc, tmp_path, cfg, backend, cards,  # noqa: F811
                                                             kw, installed, why, offered):
    from localm import updater_parts
    pc(*cards, **kw)
    inst = _tree(tmp_path / "inst")
    _provision(inst, backend, installed)
    updater_runtime._record_kept(_lib(inst), backend, "b11757", "b11928", why)
    assert updater_parts.installed_parts(inst)["runtime_to_update"] == (
        {"backend": backend, "build": "b11757",
         **({"driver": True} if why == updater_runtime.NO_DRIVER else {})} if offered else None)


def test_the_note_about_a_kept_runtime_goes_with_that_runtime(tmp_path, monkeypatch):
    from localm import updater, updater_parts
    note = (f"kept the cuda runtime b1: {updater_runtime.NO_CARD}. When the card is back: "
            "localm setup-llama --backend cuda --force")
    monkeypatch.setattr(updater, "last_result", lambda: {
        "note": "", "notes": [note, "kept your PyTorch"], "at": time.time()})
    inst = _tree(tmp_path / "inst")
    _provision(inst, "cuda", "b1")
    updater_runtime._record_kept(_lib(inst), "cuda", "b1", "b2", updater_runtime.NO_CARD)
    assert updater_parts._last_steps(None, inst)[0]["note"] == f"{note}\nkept your PyTorch"
    (_lib(inst) / updater_runtime.KEPT_RECORD).unlink()
    assert updater_parts._last_steps(None, inst)[0]["note"] == "kept your PyTorch"


@pytest.mark.parametrize("why, again", [
    (updater_runtime.NO_CARD, False), (updater_runtime.NO_DRIVER, False), ("no device", True)])
def test_a_start_leaves_what_an_update_kept_for_a_card_that_was_away(pc, tmp_path, cfg,  # noqa: F811
                                                                     monkeypatch, why, again):
    pc(UHD)
    inst = _tree(tmp_path / "inst")
    _provision(inst, "cuda", "b11928")
    monkeypatch.setattr(updater_runtime, "_is_current", lambda *a, **kw: False)
    updater_runtime._record_kept(_lib(inst), "cuda", "b11928", "b11928", why)
    assert updater_runtime.plan(_tree(tmp_path / "s"), inst)["reprovision"] is again


@pytest.mark.parametrize("why", [updater_runtime.NO_CARD, updater_runtime.NO_DRIVER])
def test_an_update_with_the_card_back_brings_the_kept_runtime_up_to_date(pc, tmp_path,  # noqa: F811
                                                                         cfg, why):  # noqa: F811
    pc(RTX)
    inst, staged = _tree(tmp_path / "inst"), _tree(tmp_path / "s")
    _provision(inst, "cuda", "b11757")
    updater_runtime._record_kept(_lib(inst), "cuda", "b11757", "b11928", why)
    assert updater_runtime.plan(staged, inst)["reprovision"] is False
    assert updater_runtime.plan(staged, inst, updating=True)["reprovision"] is True


def test_the_whole_preparation_of_an_update_asks_about_the_cards(pc, tmp_path, cfg,  # noqa: F811
                                                                 monkeypatch):
    from localm import updater, updater_components
    pc(RX, archs=["gfx1201"])
    inst = _tree(tmp_path / "inst")
    _provision(inst, "cuda", "b11757")
    monkeypatch.setattr(updater_components, "plan", lambda *a, **kw: [
        {"name": n, "update": False, "note": None}
        for n in ("pytorch", "sdcpp", "koboldcpp", "comfyui", "uv")])
    monkeypatch.setattr(updater, "_deps_env", lambda root: {})
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda *a: (False, "no device"))
    monkeypatch.setattr(update_prepare, "_prepare_runtime",
                        lambda root, update_id, plan, out, say: plan)
    (plan,) = update_prepare._prepare(inst, "0" * 32, "uv", lambda line: None)["parts"]
    assert (plan["backend"], plan["replaces"]) == ("amd-rocm", "cuda")


def test_no_load_test_is_made_when_the_update_brings_no_runtime(pc, tmp_path, cfg,  # noqa: F811
                                                                monkeypatch):
    pc(UHD)
    inst = _tree(tmp_path / "inst")
    _provision(inst, "cuda", "b11928")
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda *a: pytest.fail("not asked"))
    assert update_prepare._runtime_plan(_tree(tmp_path / "s"), inst)["reprovision"] is False


@pytest.mark.parametrize("card", [RTX, UHD])
@pytest.mark.parametrize("finds_a_device", [True, False])
def test_a_build_that_finds_a_device_is_not_exchanged(pc, tmp_path, cfg, monkeypatch,  # noqa: F811
                                                      finds_a_device, card):
    pc(card)
    inst, staged = _tree(tmp_path / "inst"), _tree(tmp_path / "s")
    _provision(inst, "hip", "b11757")
    asked = []
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda lib, backend, module: (
        asked.append((lib, backend)) or finds_a_device, ""))
    plan = update_prepare._runtime_plan(staged, inst)
    changed = plan.get("replaces") or plan.get("away")
    assert plan["reprovision"] and changed == (None if finds_a_device else "hip")
    assert plan["backend"] == ("cuda" if card == RTX and not finds_a_device else "hip")
    assert asked == [(_lib(inst), "hip")]


@pytest.fixture
def prepare(monkeypatch, tmp_path):
    """``_prepare_runtime`` for a plan; *loads* maps a backend to whether the installed
    runtime passes its test, *code* is what ``setup-llama`` ends with."""
    fetched = []
    monkeypatch.setattr(hwdetect, "detect", lambda *a: Detection())
    monkeypatch.setattr(updater_runtime, "runtime_lib", lambda root: tmp_path / "lib")
    monkeypatch.setattr(job, "own_part", lambda *a: None)
    monkeypatch.setattr(job, "discard", lambda *a: None)
    monkeypatch.setattr(steps, "unsettled", lambda *a, **kw: None)
    monkeypatch.setattr(steps, "sweep", lambda folder: None)
    monkeypatch.setattr(steps, "Place", lambda folder, update_id: SimpleNamespace(
        beside=lambda name: folder / name))

    def run(plan, loads, code=sl.BUILD_UNUSABLE_EXIT):
        monkeypatch.setattr(updater_runtime, "_runtime_loads",
                            lambda live, backend, module: (loads[backend], "no device"))
        monkeypatch.setattr(update_prepare, "_run_localm",
                            lambda args, say: (fetched.append(args) or code, "no device"))
        out = {"notes": [], "kept": []}
        part = update_prepare._prepare_runtime(tmp_path, "0123456789abcdef", plan, out,
                                               lambda line: None)
        return part, out, fetched
    return run


def _plan(**kw):
    return {"backend": "cuda", "current": "b1", "target": "b2", "pins": {}, **kw}


def test_an_update_leaves_the_runtime_of_a_card_that_is_away(prepare):
    part, out, fetched = prepare(_plan(away="cuda"), {"cpu": True, "cuda": False})
    assert part is None and fetched == []
    assert out["kept"] == [{"backend": "cuda", "kept": "b1", "target": "b2",
                            "why": "no graphics card it can use is in this PC now"}]
    assert out["notes"] == ["kept the cuda runtime b1: no graphics card it can use is in this PC "
                            "now. When the card is back: localm setup-llama --backend cuda --force"]


def test_an_update_says_that_the_card_has_no_driver(prepare, monkeypatch, tmp_path):
    from localm import updater_parts
    monkeypatch.setattr(hwdetect, "detect", lambda *a: Detection(driverless=["nvidia"]))
    _part, out, _fetched = prepare(_plan(away="cuda"), {"cpu": True})
    assert out["kept"][0]["why"] == updater_runtime.NO_DRIVER
    assert out["notes"] == [f"kept the cuda runtime b1: {updater_runtime.NO_DRIVER}. "
                            "Once it has one: localm setup-llama --backend cuda --force"]
    monkeypatch.setattr(updater_runtime, "plan", lambda *a: {
        "backend": "cuda", "current": "b1", "card_back": updater_runtime.NO_DRIVER})
    assert updater_parts.installed_parts(_tree(tmp_path / "inst"))["runtime_to_update"] == {
        "backend": "cuda", "build": "b1", "driver": True}


def test_a_driver_another_card_lacks_changes_nothing(prepare, monkeypatch):
    monkeypatch.setattr(hwdetect, "detect", lambda *a: Detection(driverless=["amd"]))
    _part, out, _fetched = prepare(_plan(away="cuda"), {"cpu": True})
    assert out["kept"][0]["why"] == updater_runtime.NO_CARD


def test_an_update_names_the_build_for_the_card_that_is_here(prepare):
    _part, out, _fetched = prepare(_plan(away="vulkan"), {"cpu": True})
    assert out["notes"][0].endswith(
        "For the card that is here: localm setup-llama --backend vulkan --force")


@pytest.mark.parametrize("plan", [
    {"away": "cuda"}, {"backend": "vulkan", "replaces": "cuda", "foreign": "b3"}])
def test_an_update_whose_new_and_old_runtime_do_not_load_is_still_refused(prepare, plan):
    with pytest.raises(update_prepare.PrepareFailed):
        prepare(_plan(**plan), {"cpu": False, "cuda": False})


def test_an_update_says_that_it_exchanged_the_runtime(prepare, monkeypatch):
    monkeypatch.setattr(sl, "_provisioned_backend", lambda folder: "vulkan")
    monkeypatch.setattr(sl, "_provisioned_build", lambda folder: "b2")
    monkeypatch.setattr(updater_runtime, "_is_current", lambda *a, **kw: True)
    plan = _plan(backend="vulkan", replaces="cuda", foreign="b3", note="moves the runtime")
    part, out, _fetched = prepare(plan, {}, code=0)
    assert (part["backend"], part["to"], out["notes"], out["kept"]) == (
        "vulkan", "b2", ["moves the runtime"], [])


def test_a_fitting_build_that_does_not_work_leaves_the_installed_one(prepare):
    plan = _plan(backend="vulkan", target="b2", replaces="cuda", foreign="b3")
    part, out, fetched = prepare(plan, {"cpu": True})
    assert part is None and fetched[0][:3] == ["setup-llama", "--backend", "vulkan"]
    assert out["kept"][0]["backend"] == "cuda" and out["kept"][0]["target"] == "b3"
    assert out["notes"] == ["kept the cuda runtime b1: this release's vulkan b2 did not work "
                            "here (no device)"]


@pytest.mark.parametrize("names, archs, device, picks, kept", [
    ((RTX,), (), False, "cuda", False),
    ((RTX,), (), True, "cuda", True),
    ((RTX,), (), False, "vulkan", True),
    ((RX,), ("gfx1201",), False, "amd-rocm", True),
    ((UHD,), (), False, "sycl", True)])
def test_setup_llama_without_a_backend_exchanges_a_foreign_build(
        pc, monkeypatch, tmp_path, capsys, names, archs, device, picks, kept):
    pc(*names, archs=archs)
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", lambda: (device, ""))
    monkeypatch.setattr(sl, "_auto_backend", lambda: picks)
    (tmp_path / ".localm-backend").write_text("amd-rocm b1 for=gfx120x", encoding="utf-8")
    (tmp_path / "llama.dll").write_bytes(b"x")
    monkeypatch.setattr(cli, "_refuse_when_net_off", lambda: None)
    monkeypatch.setattr(cli, "_release_build_when_stale", lambda *a: None)
    monkeypatch.setattr(sl, "_ensure_importable", lambda: None)
    monkeypatch.setattr(cli, "_vc_runtime_for_kept_install", lambda *a: None)
    assert cli._keeps_existing_install(tmp_path, "llama.dll", "auto", False, True) is kept
    said = " ".join(capsys.readouterr().out.split())
    assert ("cannot use a graphics card of this PC. Installing the cuda build" in said) is not kept


# ------------------------------------------------------------------ PyTorch

AGAIN = "--reinstall-package=torch --reinstall-package=torchvision"


@pytest.mark.parametrize("backend, names, caps, installed, replaced", [
    ("cuda", [RTX, RYZEN], [(8, 9)], "rocm7.13.0", True),
    ("cuda", [RTX, UHD], [(8, 9)], "xpu", True),
    ("cuda", [RTX], [(8, 9)], "rocm7.13.0", True),
    ("cuda", [RTX], [(8, 9)], "cpu", True),
    ("cuda", [RTX], [(12, 0)], "cu126", True),
    ("vulkan", [RTX], [(8, 9)], "rocm7.13.0", True),
    ("sycl", [UHD], [], "cu126", True),
    ("vulkan", [RX, UHD], [], "rocm7.13.0", False),
    ("vulkan", [RX, UHD], [], "cpu", False),
    ("cuda", [RTX, RX], [(8, 9)], "rocm7.13.0", False),
    ("cuda", [RTX], [(12, 0)], "cu128", False),
    ("cuda", [RTX], [(12, 0)], "cu132", False),
    ("cuda", [RTX], [(8, 9)], "cu126", False),
    ("cuda", [RTX], [(8, 9)], "cu130", False),
    ("cuda", [RTX], [(6, 1)], "cu130", True),
    ("cuda", [RTX], [(6, 1), (8, 9)], "cu130", False),
    ("cuda", [RTX], [], "cu130", False),
    ("cuda", [RTX], [(8, 9)], "", False),
    ("cuda", [RTX], [(8, 9)], None, False),
])
def test_setup_replaces_only_a_pytorch_no_card_here_can_use(monkeypatch, backend, names, caps,
                                                            installed, replaced):
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: caps)
    there = {} if installed is None else {"torch": installed, "torchvision": installed}
    args = hwdetect.torch_pip_args(backend, _pc(*names), there)
    assert args.startswith(" ".join(hwdetect.torch_release("xpu")) if backend == "sycl" else "torch torchvision")
    assert args.endswith(AGAIN) is replaced and ("--reinstall" in args) is replaced


@pytest.mark.parametrize("folder", ["Lib/site-packages", "lib/python3.12/site-packages"])
def test_the_command_reads_the_environment_it_is_told(monkeypatch, tmp_path, capsys, folder):
    monkeypatch.setattr(hwdetect, "detect", lambda: _pc(RTX))
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    for name in ("torch-2.11.0+rocm7.13.0", "torchvision-0.26.0", "torchaudio-2.11.0+rocm7.13.0"):
        (tmp_path / folder / f"{name}.dist-info").mkdir(parents=True)
    assert hwdetect.installed_torch(tmp_path) == {
        "torch": "rocm7.13.0", "torchvision": "", "torchaudio": "rocm7.13.0"}
    assert hwdetect.main(["torch-args", "cuda", str(tmp_path)]) == 0
    said = capsys.readouterr().out.strip()
    assert said.startswith("torch torchvision torchaudio ")
    assert said.endswith(f"{AGAIN} --reinstall-package=torchaudio")
