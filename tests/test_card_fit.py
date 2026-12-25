# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM says when the graphics card of the PC is not used because its parts were chosen
for other hardware, stays quiet on every PC where all is well, and sets the parts up after
one yes (``localm setup-card``)."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import socket
import threading
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from localm import card_fit, discover, hwdetect, updater, updater_components, updater_runtime
from localm import setup_llama as sl
from localm.cli import chat, main, maintenance, setup_card, update_prepare
from localm.media import managed_comfy_fresh, managed_comfy_packages
from localm.media.managed_comfy_fresh import comfy_torch_spec
from localm.plugins.gui import cli as gui
from localm.setup_llama import card_family, runtime_dir
from tests.conftest import make_console_wide_and_plain
from tests.test_update_after_card_change import RTX, RX, RYZEN, UHD, _pc, pc  # noqa: F401
from tests.test_update_runtime_reprovision import _PINS_032, _provision, _tree, cfg  # noqa: F401

ARC = "Intel Arc B580 Graphics"
ASKS_FOR_BOTH = setup_card._pytorch_to_replace
PLAN_FOR_CARD = updater_components.plan_torch_for_card
doctor = importlib.import_module("localm.cli.doctor")


@pytest.fixture(autouse=True)
def _plain_console(monkeypatch):
    make_console_wide_and_plain(monkeypatch)


@pytest.fixture
def install(pc, tmp_path, monkeypatch):  # noqa: F811
    """An install on a made-up PC; call it with the runtime's marker and what ``_pc``
    takes. ``.lib`` is its runtime folder, ``.finds`` whether the runtime finds a device."""
    lib = tmp_path / "lib"
    lib.mkdir()
    out = SimpleNamespace(lib=lib, finds=False, torch="", comfy="", settings={}, tests=0,
                          source="provisioned", coming={"update": True, "wanted": "cu126"},
                          beside=[])

    def loads():
        out.tests += 1
        return out.finds, ""
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: lib)
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"source": out.source})
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", loads)
    monkeypatch.setattr(updater, "in_container_image", lambda: False)
    monkeypatch.setattr("localm.config.load_config", lambda: {"n_gpu_layers": 99, **out.settings})
    monkeypatch.setattr(hwdetect, "installed_torch",
                        lambda *a: {"torch": out.torch} if out.torch else {})
    monkeypatch.setattr(updater_components, "plan_torch_for_card",
                        lambda root, backend: out.beside.append(backend) or out.coming)
    monkeypatch.setattr(managed_comfy_packages, "torch_of_another_maker", lambda root, det:
                        managed_comfy_packages._of_another_maker(
                            {"torch": {"version": out.comfy}}, det))

    def set_(marker, *names, cap="8.9", line="cuda-12", **kw):
        (lib / ".localm-backend").write_text(marker, encoding="utf-8")
        det = pc(*names, **kw)
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: SimpleNamespace(
            present="nvidia" in det.vendors, cuda_line=line, compute_capability=cap,
            caps=[tuple(map(int, cap.split(".")))] if cap else [],
            driver_runs=lambda needs: True, cuda_capability="", pick=None))
        monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities",
                            lambda: [tuple(map(int, cap.split(".")))] if cap else [])
        return out
    out.set = set_
    return out


def _record(lib, cards, later=()):
    (lib / ".localm-backend-cards").write_text(json.dumps({"cards": cards, "later": list(later)}),
                                               encoding="utf-8")


NVIDIA_RUNTIME = "is not used: LocaLM was set up for an NVIDIA card and runs on the processor."
RX6000 = "is not used: LocaLM was set up for RX 6000 cards and models stop at the first answer."
CHIP = {"archs": ["gfx1201"]}


@pytest.mark.parametrize("marker, names, kw, had, words", [
    ("cuda b1 for=cuda-12", (RX,), CHIP, None, f"Your RX 9070 XT {NVIDIA_RUNTIME}"),
    ("cuda b1 for=cuda-12", (RX, UHD), CHIP, ["nvidia"], f"Your RX 9070 XT {NVIDIA_RUNTIME}"),
    ("cuda b1 for=cuda-12", (ARC,), {}, None, f"Your Arc B580 {NVIDIA_RUNTIME}"),
    ("amd-rocm b1 for=gfx103x", (RX,), CHIP, None, f"Your RX 9070 XT {RX6000}"),
    ("amd-rocm b1 for=gfx103x", (RX, "AMD Radeon 610M"), {"archs": ["gfx1201", "gfx1036"]}, None,
     f"Your RX 9070 XT {RX6000}"),
    ("amd-rocm b1 for=gfx120x", ("AMD Radeon RX 580",), {}, None,
     "Your RX 580 is not used: LocaLM was set up for another card and models stop at the first "
     "answer."),
    ("amd-rocm b1 for=gfx120x", (RTX,), {}, None,
     "Your RTX 4070 is not used: LocaLM was set up for an AMD card and runs on the processor."),
    ("amd-rocm b1 for=gfx120x", (ARC,), {}, None,
     "Your Arc B580 is not used: LocaLM was set up for an AMD card and runs on the processor."),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce GTX 1080",), {"cap": "6.1"}, None,
     "Your GTX 1080 is not used: LocaLM was set up for another NVIDIA card."),
    ("cpu b1", (RTX,), {}, [], "Your RTX 4070 is not used: LocaLM was set up for the processor."),
    ("sycl b1", (RTX, UHD), {}, [],
     "Your RTX 4070 is not used: LocaLM was set up for the graphics inside the processor."),
    ("amd-rocm b1 for=gfx103x", (RX, "AMD Radeon RX 6800"), {"archs": ["gfx1201", "gfx1030"]}, None,
     f"Your RX 9070 XT {RX6000}"),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce GTX 1080", "NVIDIA GeForce GTX 1070"), {"cap": "6.1"},
     None, "Your graphics card is not used: LocaLM was set up for another NVIDIA card."),
    ("amd-rocm b1 for=gfx120x", (RTX, RYZEN), {"archs": ["gfx1036"]}, None,
     "Your RTX 4070 is not used: LocaLM was set up for an AMD card and models stop at the first "
     "answer."),
    ("amd-rocm b1 for=gfx103x", ("AMD Radeon 680M",), {"archs": ["gfx1035"]}, None,
     "Your Radeon 680M is not used: LocaLM was set up for another card and models stop at the "
     "first answer."),
    ("sycl b1", (RTX, UHD), {}, ["intel"],
     "Your RTX 4070 is not used: LocaLM was set up for Intel graphics."),
    ("amd-rocm b1 for=gfx110x", (RTX, "AMD Radeon 780M Graphics"), {"archs": ["gfx1103"]}, ["amd"],
     "Your RTX 4070 is not used: LocaLM was set up for an AMD card."),
    # Quiet.
    ("cuda b1 for=cuda-12", ("NVIDIA GeForce RTX 5090",), {"cap": "12.0", "line": "cuda-13"}, None,
     ""),
    ("sycl b1", (RTX, UHD), {}, ["nvidia"], ""),
    ("amd-rocm b1 for=gfx110x", (RTX, "AMD Radeon 780M Graphics"), {"archs": ["gfx1103"]}, None, ""),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce RTX 5090",), {"cap": ""}, None, ""),
    ("cuda b1 for=cuda-12", ("AMD Radeon 820M Graphics",), {"archs": ["gfx1153"]}, None, ""),
    ("cpu b1", (RTX,), {}, ["nvidia"], ""),
    ("cpu b1", (RTX,), {}, None, ""),
    ("cuda b1 for=cuda-13", (RTX,), {}, [], ""),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce RTX 2060",), {"cap": "7.5"}, None, ""),
    ("cuda b1 for=cuda-12", (RTX,), {}, None, ""),
    ("cuda b1 for=cuda-12", (RTX, "NVIDIA GeForce RTX 3060"), {}, None, ""),
    ("cuda b1 for=cuda-12", (RTX, RX), CHIP, None, ""),
    ("cuda b1 for=cuda-12", (UHD,), {}, None, ""),
    ("cuda b1 for=cuda-12", ("AMD Radeon 780M Graphics",), {"archs": ["gfx1103"]}, None, ""),
    ("amd-rocm b1 for=gfx120x", (RX,), CHIP, None, ""),
    ("vulkan b1", (RX,), CHIP, [], ""),
    ("vulkan b1", (RTX, RYZEN), {}, [], ""),
    ("cuda b1 for=cuda-12", (), {}, None, ""),
    ("cpu b1", (), {}, [], ""),
    ("cpu b1", (UHD,), {}, [], ""),
    ("cuda b1 for=cuda-12", (), {"probe_ok": False, "tools": ("amd",)}, None, ""),
    ("cuda b1 for=cuda-12", (), {"tools": ("amd",)}, None, ""),
    ("custom", (RX,), CHIP, [], ""),
])
def test_when_it_speaks(install, marker, names, kw, had, words):
    install.set(marker, *names, **kw)
    if had is not None:
        _record(install.lib, had)
    fit = card_fit.misfit()
    assert (fit.sentence() if fit else "") == words


@pytest.mark.parametrize("marker, names, kw, had, backend", [
    ("cuda b1 for=cuda-12", (RX,), {**CHIP, "tools": ("nvidia",)}, None, "amd-rocm"),
    ("amd-rocm b1 for=gfx103x", (RTX, RX), CHIP, None, "amd-rocm"),
    ("amd-rocm b1 for=gfx103x", ("AMD Radeon 680M",), {"archs": ["gfx1035"]}, None, "hip"),
    ("amd-rocm b1 for=gfx120x", (RYZEN,), {"archs": ["gfx1036"]}, None, "hip"),
    ("cpu b1", (RTX,), {}, [], "cuda"), ("sycl b1", (RTX, UHD), {}, ["intel"], "cuda")])
def test_the_runtime_that_is_offered(install, marker, names, kw, had, backend):
    install.set(marker, *names, **kw)
    if had is not None:
        _record(install.lib, had)
    assert card_fit.misfit().backend == backend


def test_a_runtime_that_finds_a_device_is_no_misfit(install):
    install.set("cuda b1 for=cuda-12", RX, **CHIP).finds = True
    assert card_fit.misfit() is None and install.tests == 1


@pytest.mark.parametrize("change", [{"source": "LLAMA_CPP_LIB"}, {"source": "binary_dir"},
                                    {"source": None}, {"settings": {"n_gpu_layers": 0}}])
def test_quiet_with_another_runtime_or_without_gpu_layers(install, change):
    vars(install.set("cuda b1 for=cuda-12", RX, **CHIP)).update(change)
    assert card_fit.misfit() is None


def test_beside_a_runtime_of_ones_own_only_comfyui_is_judged(install):
    vars(install.set("cuda b1 for=cuda-12", RX, **CHIP)).update(
        source="LLAMA_CPP_LIB", torch="cu126", comfy="2.9.1+cu126")
    fit = card_fit.misfit()
    assert (fit.made_for, fit.torch, fit.comfy) == ("", "", "nvidia")


def test_quiet_in_the_container_image_and_on_macos(install, monkeypatch):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    assert card_fit.misfit()
    monkeypatch.setattr(card_fit.sys, "platform", "darwin")
    assert card_fit.misfit() is None
    monkeypatch.setattr(card_fit.sys, "platform", "win32")
    monkeypatch.setattr(updater, "in_container_image", lambda: True)
    assert card_fit.misfit() is None


@pytest.mark.parametrize("names, torch, comfy, words", [
    ((RTX, UHD), "rocm7.13.0", "", "Your RTX 4070 is not used by HuggingFace models: the installed "
                                   "PyTorch was made for an AMD card."),
    ((RTX, UHD), "", "2.16.0+xpu", "Your RTX 4070 is not used by ComfyUI: the installed PyTorch was "
                                   "made for Intel graphics."),
    ((RTX, UHD), "cu126", "2.9.1+cu126", ""), ((RTX,), "cpu", "2.9.1+cpu", ""),
    ((RTX,), "", "2.9.1", ""),
    (("AMD Radeon RX 580", UHD), "", "2.9.1+xpu", ""), (("AMD Radeon 680M",), "cu126", "", "")])
def test_a_pytorch_for_a_maker_that_is_gone(install, names, torch, comfy, words):
    vars(install.set("vulkan b1", *names)).update(torch=torch, comfy=comfy)
    fit = card_fit.misfit()
    assert (fit.sentence() if fit else "") == words


@pytest.mark.parametrize("coming", [{"update": False, "wanted": "cu126"},
                                    {"update": True, "wanted": "xpu"},
                                    {"update": True, "wanted": None}])
def test_a_pytorch_setup_card_would_not_replace_is_no_reason_to_speak(install, coming):
    vars(install.set("vulkan b1", RTX)).update(torch="rocm7.13.0", coming=coming)
    assert card_fit.misfit() is None


@pytest.mark.parametrize("cap, runtime, torch, speaks", [
    ((12, 0), "cuda-13", "cu126", True), ((12, 0), "cuda-13", "cu130", False),
    ((8, 6), "cuda-13", "cu130", False), ((8, 6), "cuda-12", "cu118", False),
    ((6, 1), "cuda-12", "cu130", True), ((12, 0), "cuda-13", "", False)])
def test_a_pytorch_without_code_for_a_card_of_its_maker(install, monkeypatch, cap, runtime, torch,
                                                        speaks):
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [cap])
    vars(install.set(f"cuda b1 for={runtime}", RTX, cap=".".join(map(str, cap)),
                     line="cuda-12-upstream" if cap >= (12, 0) else "cuda-12")).update(torch=torch)
    fit = card_fit.misfit()
    assert bool(fit) == speaks
    if speaks:
        assert fit.sentence() == ("Your RTX 4070 is not used by HuggingFace models: the installed "
                                  "PyTorch was made for another NVIDIA card.")
        install.coming = {"update": False, "wanted": "cu130"}
        assert card_fit.misfit() is None


def test_the_pytorch_is_judged_beside_the_runtime_that_comes(install):
    vars(install.set("cuda b1 for=cuda-12", RX, **CHIP)).update(
        torch="cu126", coming={"update": True, "wanted": "rocm7.13.0"})
    assert card_fit.misfit().torch == "nvidia" and install.beside == ["amd-rocm"]


def test_not_now_lasts_until_the_cards_or_the_parts_change(install):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    card_fit.not_now(card_fit.misfit())
    assert card_fit.misfit() is None
    assert card_fit.misfit(asked=True) and install.tests == 1
    install.set("cuda b2 for=cuda-12", RX, **CHIP)
    assert card_fit.misfit() is None
    install.torch = "cu126"
    assert card_fit.misfit()
    install.torch = ""
    install.set("cuda b1 for=cuda-12", "AMD Radeon RX 7900 XT", archs=["gfx1100"])
    assert card_fit.misfit()


@pytest.mark.parametrize("text", ["", "{", "[]", '{"cards": "yes"}', '{"cards": [], "later": 3}'])
def test_a_damaged_record(install, text):
    install.set("cpu b1", RTX)
    (install.lib / ".localm-backend-cards").write_text(text, encoding="utf-8")
    assert bool(card_fit.misfit()) == text.startswith('{"cards": []')


def test_a_failure_is_logged_and_says_nothing(install, monkeypatch, caplog):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    monkeypatch.setattr(hwdetect, "detect", lambda *a: 1 / 0)
    assert card_fit.misfit() is None
    assert "could not tell whether the graphics card is used" in caplog.text


# ------------------------------------------------------------------ the record

@pytest.mark.parametrize("backend, names, kw, chosen, cards", [
    ("cpu", (RTX,), {}, True, ["nvidia"]), ("cpu", (UHD,), {}, True, []), ("cpu", (), {}, True, []),
    ("cpu", (), {"probe_ok": False}, True, None),
    ("cpu", (), {"probe_ok": False}, False, "no record"),
    ("cuda", (RTX,), {}, False, ["nvidia"]), ("vulkan", (RTX,), {}, False, ["nvidia"]),
    ("cpu", (UHD,), {}, False, []),
    ("cpu", (RTX,), {}, False, "no record"), ("sycl", (RTX, UHD), {}, False, "no record")])
def test_what_an_install_and_an_update_record(install, backend, names, kw, chosen, cards):
    install.set(f"{backend} b1", *names, **kw)
    card_family.note_cards(install.lib, backend, chosen=chosen)
    there = (install.lib / ".localm-backend-cards").is_file()
    assert (card_family.read_cards(install.lib)["cards"] if there else "no record") == cards


def test_the_end_of_an_update_makes_the_record(install, monkeypatch, tmp_path):
    from localm import install_manifest, updater_parts
    install.set("cpu b1", UHD)
    monkeypatch.setattr(updater, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(updater_runtime, "runtime_lib", lambda root: install.lib)
    monkeypatch.setattr(updater_parts, "note_kept_record", lambda *a: None)
    monkeypatch.setattr(install_manifest, "refresh_lib", lambda lib: None)
    monkeypatch.setattr(sl, "_record_runtime_history", lambda *a: None)
    assert update_prepare.record("0.3.6", "0.3.7", []) == []
    assert card_family.read_cards(install.lib)["cards"] == []


def test_an_update_keeps_the_record_and_a_choice_renews_it(install):
    install.set("cpu b1", RTX)
    _record(install.lib, [], [["x"]])
    card_family.note_cards(install.lib, "cpu", chosen=False)
    assert card_family.read_cards(install.lib) == {"cards": [], "later": [["x"]], "idle": None, "table": False, "waits": False}
    card_family.note_cards(install.lib, "cpu", chosen=True)
    assert card_family.read_cards(install.lib) == {"cards": ["nvidia"], "later": [], "idle": None, "table": True, "waits": False}


def test_an_update_while_the_card_is_out_keeps_that_it_was_there(install):
    install.set("cpu b1", UHD)
    _record(install.lib, ["nvidia"])
    card_family.note_cards(install.lib, "cpu", chosen=False)
    assert card_family.read_cards(install.lib)["cards"] == ["nvidia"]


def test_a_new_runtime_takes_the_record_along(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    _record(live, [])
    with runtime_dir.staged_runtime(live, tmp_path / "new") as staged:
        assert card_family.read_cards(staged) == {"cards": [], "later": [], "idle": None, "table": False, "waits": False}
    runtime_dir._clear_target(live)
    assert card_family.read_cards(live) == {"cards": [], "later": [], "idle": None, "table": False, "waits": False}
    assert runtime_dir._files_to_replace(live) == [live / ".localm-backend-cards"]


# ------------------------------------------------------------------ the start and updates

@pytest.mark.parametrize("backend, build, names, chip", [
    ("amd-rocm", "b1355-cpu-b11908", ("AMD Radeon RX 5700 XT",), "gfx1010"),
    ("amd-rocm", "b1355-cpu-b11908 for=gfx103x", (RX,), "gfx1201")])
def test_a_start_no_longer_exchanges_the_runtime_for_a_card(pc, tmp_path, cfg,  # noqa: F811
                                                            backend, build, names, chip):
    pc(*names, archs=[chip])
    inst = _tree(tmp_path / "inst", _PINS_032)
    lib = _provision(inst, backend, build.split()[0])
    (lib / ".localm-backend").write_text(f"{backend} {build}", encoding="utf-8")
    update = updater_runtime.plan(inst, inst, updating=True)
    assert (update["reprovision"], update["card"]) == (True, True)
    assert not updater_runtime.plan(inst, inst)["reprovision"]
    assert updater_runtime.catch_up(inst) is None


def test_a_start_still_installs_the_build_of_the_version(pc, tmp_path, cfg):  # noqa: F811
    pc(RTX)
    inst = _tree(tmp_path / "inst", _PINS_032)
    _provision(inst, "cuda", "b11757")
    plan = updater_runtime.plan(inst, inst)
    assert (plan["reprovision"], plan["target"], plan.get("card")) == (True, "b11928", None)


@pytest.mark.parametrize("build, kept", [("", False), ("b1", True)])
def test_a_start_leaves_a_build_the_version_leaves(pc, tmp_path, cfg, build, kept):  # noqa: F811
    pc(RX, archs=["gfx1201"])
    inst = _tree(tmp_path / "inst", _PINS_032)
    lib = _provision(inst, "amd-rocm", "b1")
    (lib / ".localm-backend").write_text(f"amd-rocm {build} for=gfx103x", encoding="utf-8")
    if kept:
        updater_runtime._record_kept(lib, "amd-rocm", "b1", "b1355-cpu-b11908", "it did not load")
    assert not updater_runtime.plan(inst, inst)["reprovision"]


def test_a_build_the_version_replaces_anyway_is_the_one_for_the_card(pc, tmp_path, cfg):  # noqa: F811
    pc(RX, archs=["gfx1201"])
    inst = _tree(tmp_path / "inst", _PINS_032)
    lib = _provision(inst, "amd-rocm", "b1")
    (lib / ".localm-backend").write_text("amd-rocm b1 for=gfx103x", encoding="utf-8")
    plan = updater_runtime.plan(inst, inst)
    assert (plan["reprovision"], plan["card"]) == (True, True)


def test_an_update_leaves_the_graphics_a_build_has_no_code_for(pc, tmp_path, cfg,  # noqa: F811
                                                                monkeypatch):
    pc(RTX, RYZEN, archs=["gfx1036"])
    inst = _tree(tmp_path / "inst", _PINS_032)
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    monkeypatch.setattr(updater_runtime, "_runtime_loads", lambda *a: (True, ""))
    assert update_prepare._runtime_plan(inst, inst)["backend"] == "cuda"


@pytest.mark.parametrize("plan, words", [
    ({"card": True}, "Your RX 9070 XT needs another runtime than the one installed. The update "
                     "brings it along."),
    ({"reprovision": True}, ""), ({"away": "cuda"}, "")])
def test_what_an_update_says_before_its_question(pc, monkeypatch, plan, words):  # noqa: F811
    pc(RX, UHD, archs=["gfx1201"])
    monkeypatch.setattr(update_prepare, "_runtime_plan", lambda tree, root: plan)
    assert update_prepare.other_runtime_note() == words


def test_an_update_asks_when_the_note_cannot_be_made(monkeypatch, caplog):
    monkeypatch.setattr(update_prepare, "_runtime_plan", lambda tree, root: 1 / 0)
    assert update_prepare.other_runtime_note() == ""
    assert "could not tell whether the update exchanges the runtime" in caplog.text


@pytest.fixture
def updates(monkeypatch):
    monkeypatch.setattr(update_prepare, "other_runtime_note", lambda: "THE NOTE")
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {
        "current": "0.3.7", "latest": "0.3.8", "newer": True, "asset": {"id": 1}, "notes": ""})


def test_the_update_names_the_runtime_before_its_question(updates):
    out = CliRunner().invoke(main, ["update"], input="n\n").output
    assert out.index("Update available") < out.index("Checking whether") < out.index("THE NOTE") \
        < out.index("Download and apply 0.3.8?") < out.index("Not applied")
    assert "THE NOTE" in CliRunner().invoke(main, ["update", "--check"]).output


@pytest.mark.parametrize("version, said", [("0.3.8", True), ("0.3.7", True), ("0.3.6", False)])
def test_a_chosen_version_names_it_unless_it_is_older(updates, monkeypatch, capsys, version, said):
    monkeypatch.setattr(maintenance.click, "confirm", lambda *a, **k: False)
    fake = SimpleNamespace(fetch_release=lambda v: {"version": v, "asset": {"id": 1}},
                           _direction=updater._direction)
    monkeypatch.setattr("localm._version.read_version", lambda: "0.3.7")
    maintenance._update_to(fake, version, yes=False, allow_unverified=False)
    assert ("THE NOTE" in capsys.readouterr().out) is said


# ------------------------------------------------------------------ where it is said

@pytest.fixture
def unused(monkeypatch):
    fit = card_fit.Misfit("RX 9070 XT", "an NVIDIA card", "runs on the processor", "amd-rocm")
    monkeypatch.setattr(card_fit, "misfit", lambda **kw: fit)
    monkeypatch.setattr(card_fit, "_look", None)
    monkeypatch.setattr(card_fit, "_trying", threading.Event())
    return fit


LINES = [f"Your RX 9070 XT {NVIDIA_RUNTIME}", "Set it up for this card: localm setup-card"]


def test_a_command_says_it_once_when_asked_for_what_was_found(unused, caplog):
    caplog.set_level(logging.INFO, logger="localm")
    said = []
    card_fit.say_found()
    end = card_fit.look(said.append)
    card_fit._look._thread.join(20)
    assert not said
    card_fit.say_found()
    assert said == LINES and LINES[0] in caplog.text
    assert all(r.levelno < logging.WARNING for r in caplog.records), "the console shows it twice"
    card_fit.say_found()
    end()
    assert said == LINES


def test_a_command_also_says_what_others_found(unused):
    said = []
    end = card_fit.look(said.append, lambda: ["one", "two"])
    card_fit._look._thread.join(20)
    end()
    assert said == [*LINES, "one", "two"]


@pytest.mark.parametrize("trying", [False, True])
def test_only_the_trial_of_the_runtime_holds_a_command(unused, monkeypatch, trying):
    go, said, waits = threading.Event(), [], []

    def answer(**kw):
        go.wait(20)
        return unused
    monkeypatch.setattr(card_fit, "misfit", answer)
    end = card_fit.look(said.append)
    thread, join = card_fit._look._thread, card_fit._look._thread.join
    monkeypatch.setattr(thread, "join", lambda limit: (waits.append(limit), go.set(), join(20)))
    if trying:
        card_fit._trying.set()
    end()
    assert (said, waits) == ((LINES, [card_fit._WAIT_S]) if trying else ([], []))
    go.set()
    join(20)


def test_run_and_the_coder_look_and_say_it_before_a_question(unused, monkeypatch):
    from localm.plugins.coder.cli import _main as coder, repl
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)

    class Reached(BaseException):
        pass

    more = []

    def reached(*a):
        more.extend(a[1:])
        raise Reached
    monkeypatch.setattr(card_fit, "look", reached)
    monkeypatch.setattr(card_fit, "say_found", reached)
    for command, args in ((main, ["run", "m", "-p", "x"]), (coder.main, ["a task"])):
        with pytest.raises(Reached):
            command.main(args, standalone_mode=False)
    assert more == [discover.gpu_choice_lines] * 2
    with pytest.raises(Reached):
        chat._interactive(SimpleNamespace(display_name="m"), None, {}, router=object())
    with pytest.raises(Reached):
        repl._read_input()


def test_a_server_says_it_at_every_start_once_it_answers(unused, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="localm")
    monkeypatch.setattr(discover, "gpu_choice_lines", lambda: ["GPU 0 is another card now"])
    said, done = [], threading.Event()
    console = SimpleNamespace(print=lambda text, **kw: (said.append(text),
                                                        len(said) == 3 and done.set()))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        gui._say_unused_card(console, "127.0.0.1", server.getsockname()[1], threading.Event())
        assert not done.wait(0.4) and not said
        server.listen()
        assert done.wait(20)
    assert said == [*LINES, "GPU 0 is another card now"] and LINES[0] in caplog.text


def test_a_console_that_is_gone_ends_the_look_of_a_server(unused, monkeypatch):
    tries, ended = [], threading.Event()

    def gone(*a, **kw):
        tries.append(a)
        raise OSError("the pipe is closed")
    monkeypatch.setattr(threading, "excepthook", lambda args: ended.set())
    monkeypatch.setattr(socket, "create_connection",
                        lambda *a: SimpleNamespace(close=lambda: None))
    gui._say_unused_card(SimpleNamespace(print=gone), "127.0.0.1", 1, threading.Event())
    assert ended.wait(20) and len(tries) == 1


def test_the_look_of_a_server_that_never_came_up_ends(unused, monkeypatch):
    knocks, stopped = [], threading.Event()

    def refused(*a):
        knocks.append(a)
        stopped.set()
        raise ConnectionRefusedError
    monkeypatch.setattr(socket, "create_connection", refused)
    before = set(threading.enumerate())
    gui._say_unused_card(None, "127.0.0.1", 1, stopped)
    for thread in set(threading.enumerate()) - before:
        thread.join(20)
        assert not thread.is_alive()
    assert len(knocks) == 1


def test_doctor_names_the_reason_and_the_command(unused, capsys):
    doctor._check_card_fit()
    out = " ".join(capsys.readouterr().out.split())
    assert LINES[0] in out and "localm setup-card" in out
    assert "_check_card_fit()" in inspect.getsource(inspect.unwrap(doctor.doctor.callback))
    assert "_say_unused_card(" in inspect.getsource(inspect.unwrap(gui.main.callback))


def test_the_failed_first_answer_names_the_card(unused, tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp import _gpu_targets as gt
    monkeypatch.setattr(gt, "cards_and_kernels", lambda d: (
        [sl.Card("gfx1201", False)], {"gfx1030"}))
    unused.made_for, unused.effect = "RX 6000 cards", "models stop at the first answer"
    assert gt.unsupported_gpu_detail(tmp_path) == (
        f" Your RX 9070 XT {RX6000} Set it up for this card: localm setup-card")
    unused.made_for = ""
    assert "gfx1201" in gt.unsupported_gpu_detail(tmp_path)


# ------------------------------------------------------------------ localm setup-card

@pytest.fixture
def setup(monkeypatch, unused, pc):  # noqa: F811
    """``localm setup-card`` with every step recorded; ``.fail`` names one that fails,
    ``.older`` the PyTorches made for another card of the same maker."""
    pc(RX)
    out = SimpleNamespace(steps=[], fail="", code=5, settings={"n_gpu_layers": 99},
                          pictures=False, held=[], state="updated", fit=unused, marker={},
                          replaces=True, older=(False, False), no_torch=False)

    def run(argv):
        name = next(a for a in argv if a in ("setup-llama", "comfy", "setup-sdcpp"))
        out.steps.append(argv[argv.index(name):])
        return SimpleNamespace(returncode=out.code if name == out.fail else 0)

    def misfit(**kw):
        done = [s if isinstance(s, str) else s[0] for s in out.steps]
        if out.fit is None or not done or out.fit.driver:
            return out.fit
        left = card_fit.Misfit(out.fit.card, torch="" if "pytorch" in done else out.fit.torch,
                               comfy="" if "comfy" in done else out.fit.comfy)
        return left if left.torch or left.comfy else None
    monkeypatch.setattr(card_fit, "misfit", misfit)
    monkeypatch.setattr(setup_card.subprocess, "run", run)
    monkeypatch.setattr(setup_card, "_picture_engine_is_foreign", lambda: out.pictures)
    monkeypatch.setattr(setup_card, "_say_pytorch_that_stays", lambda: None)
    monkeypatch.setattr(setup_card, "_no_pytorch", lambda: out.no_torch)
    monkeypatch.setattr(setup_card, "_pytorch_to_replace",
                        lambda fit, det, models: (bool(models and fit and fit.torch) or out.older[0],
                                                  bool(fit and fit.comfy) or out.older[1]))
    monkeypatch.setattr("localm.setup_llama.cli._refuse_when_net_off", lambda: None)
    monkeypatch.setattr("localm.config.load_config", lambda: out.settings)
    monkeypatch.setattr("localm.config.update_config", lambda change: change(out.settings))
    monkeypatch.setattr(hwdetect, "recommended_install_backend", lambda *a: "amd-rocm")
    monkeypatch.setattr("localm.media.source_archive.tree_commit", lambda root: "abc")
    monkeypatch.setattr(updater_components, "_read_json", lambda path: out.marker)
    monkeypatch.setattr(updater_components, "plan_torch_for_card",
                        lambda root: {"name": "pytorch", "update": out.replaces})
    monkeypatch.setattr(updater_components, "torch_holders", lambda root: out.held)
    monkeypatch.setattr(updater_components, "write_pending",
                        lambda plans, **kw: out.steps.append(("pending", kw["repair"], kw["new_maker"])))
    monkeypatch.setattr(updater_components, "finish_pending", lambda **kw: (
        out.steps.append("pytorch"), {"state": out.state, "note": "WHY"})[1])
    def call(*args, **kw):
        done = CliRunner().invoke(main, ["setup-card", *args], **kw)
        return SimpleNamespace(exit_code=done.exit_code, output=done.output)
    out.call = call
    return out


def test_one_yes_sets_up_every_part(setup):
    setup.fit.torch, setup.fit.comfy, setup.pictures = "nvidia", "nvidia", True
    setup.settings.update(main_gpu_index=1, gpu_split_ratios=[1, 2])
    done = setup.call(input="\n")
    assert setup.steps == [["setup-llama", "--backend", "auto", "--force", "--yes"],
                           ("pending", True, True), "pytorch",
                           ["comfy", "update", "--reinstall-requirements", "--commit", "abc"],
                           ["setup-sdcpp", "--yes"]]
    assert setup.settings == {"n_gpu_layers": 99, "main_gpu_index": None, "gpu_split_ratios": None}
    question = done.output.index("Do it now?")
    for words in (LINES[0], "amd-rocm, about 0.6 GB", "back to automatic: Main GPU, GPU split shares",
                  "PyTorch for HuggingFace models", "PyTorch of ComfyUI",
                  "the engine for pictures and videos"):
        assert words in done.output[:question]
    assert done.exit_code == 0 and "Done. LocaLM is set up for your RX 9070 XT." in done.output


def test_no_and_no_answer_change_nothing(setup):
    assert "Nothing changed" in setup.call(input="n\n").output
    assert setup.call(input="").exit_code == 1
    assert setup.steps == []


def test_a_step_that_fails_ends_it(setup):
    setup.fit.torch, setup.fail = "nvidia", "setup-llama"
    setup.settings["main_gpu_index"] = 1
    done = setup.call("--yes")
    assert (done.exit_code, len(setup.steps), setup.settings["main_gpu_index"]) == (5, 1, 1)
    assert "Not finished: The runtime for models failed" in done.output


def test_a_runtime_that_only_lacks_the_visual_c_runtime_is_in_place(setup):
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    setup.fail, setup.code, setup.settings["main_gpu_index"] = "setup-llama", VC_RUNTIME_ABSENT_EXIT, 1
    done = setup.call("--yes")
    assert (done.exit_code, setup.settings["main_gpu_index"]) == (VC_RUNTIME_ABSENT_EXIT, None)
    assert "the runtime is in place" in done.output


def test_the_picture_engine_alone_is_set_up(setup):
    setup.fit, setup.pictures = None, True
    done = setup.call("--yes")
    assert setup.steps == [["setup-sdcpp", "--yes"]] and done.exit_code == 0
    assert "The engine for pictures and videos was made for another graphics card." in done.output


def test_a_comfyui_at_a_version_of_localm_goes_to_the_current_one(setup):
    setup.fit.comfy, setup.marker = "nvidia", {"comfyui_version": "0.9"}
    setup.call("--yes")
    assert setup.steps[-1] == ["comfy", "update", "--reinstall-requirements"]


@pytest.mark.parametrize("names, label, words", [
    ((RX,), "cu126", "The installed PyTorch was made for an NVIDIA card and stays"),
    ((RTX, RX), "cu126", ""), ((RX, UHD), "xpu", ""), ((RX,), "cpu", "")])
def test_a_pytorch_that_stays_is_named(pc, monkeypatch, capsys, names, label, words):  # noqa: F811
    pc(*names)
    monkeypatch.setattr(hwdetect, "installed_torch", lambda *a: {"torch": label})
    setup_card._say_pytorch_that_stays()
    out = " ".join(capsys.readouterr().out.split())
    assert words in out and bool(words) == bool(out)


@pytest.mark.parametrize("state, code", [("failed", 1), ("waiting", 1), ("current", 0)])
def test_a_pytorch_that_is_not_replaced(setup, state, code):
    setup.fit.torch, setup.state = "nvidia", state
    done = setup.call("--yes")
    assert done.exit_code == code and ("WHY" in done.output) is bool(code)


def test_a_pytorch_the_new_runtime_has_none_for_is_left(setup):
    setup.fit.torch, setup.replaces = "nvidia", False
    setup.call("--yes")
    assert [s[0] for s in setup.steps] == ["setup-llama"]


@pytest.mark.parametrize("backend, asked", [("amd-rocm", "auto"), ("hip", "hip")])
def test_a_runtime_that_is_not_the_automatic_one_is_named(setup, backend, asked):
    setup.fit.backend = backend
    done = setup.call("--yes")
    assert setup.steps[0][:3] == ["setup-llama", "--backend", asked]
    assert f"the runtime for models: {backend}" in done.output


@pytest.mark.parametrize("pictures, comfy, steps", [
    (False, False, []), (True, False, ["setup-sdcpp"]), (True, True, ["comfy", "setup-sdcpp"])])
def test_with_gpu_layers_0_only_the_parts_for_models_are_left(setup, pictures, comfy, steps):
    setup.settings["n_gpu_layers"], setup.pictures, setup.older = 0, pictures, (False, comfy)
    done = setup.call("--yes")
    assert "GPU layers is set to 0" in done.output and done.exit_code == 0
    assert [s[0] for s in setup.steps] == steps
    assert ("Nothing else to set up" in done.output) is not bool(steps)


@pytest.fixture
def stacks(setup, monkeypatch, tmp_path, pc):  # noqa: F811
    """``localm setup-card`` that asks for both PyTorches itself. Call it with the cards, the
    installed runtime, the version of both PyTorches and what else ``_pc`` takes."""
    parts = SimpleNamespace(there={}, source="provisioned", backend="")
    monkeypatch.setattr(setup_card, "_pytorch_to_replace", ASKS_FOR_BOTH)
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"source": parts.source})
    monkeypatch.setattr(sl, "installed_backend", lambda: parts.backend)
    monkeypatch.setattr(updater, "in_container_image", lambda: False)
    own = updater_components
    monkeypatch.setattr(own, "plan_torch_for_card", PLAN_FOR_CARD)
    monkeypatch.setattr(own, "_llama_backend", lambda root: parts.backend)
    monkeypatch.setattr(own, "torch_labels", lambda tree: {"cu126", "cu130", "rocm7.13.0"})
    monkeypatch.setattr(own, "torch_args", lambda tree, backend, venv: hwdetect.torch_pip_args(
        backend, hwdetect.detect(), {"torch": parts.there["torch"]["version"].partition("+")[2]}))
    monkeypatch.setattr(own, "torch_step", lambda tree, spec: (
        [r for r in own._requirements_in(spec.split()) if "==" in r], [],
        spec.partition("--torch-backend=")[2].partition(" ")[0] or None))
    for module in (own, managed_comfy_packages.shared.updater_components):
        monkeypatch.setattr(module, "site_packages", lambda venv: tmp_path)
        monkeypatch.setattr(module, "dists", lambda site: parts.there)

    def set_(names, backend, torch, *, cap=(8, 9), library="gfx120x-all", **kw):
        pc(*names, **kw)
        monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [cap])
        parts.backend = backend
        parts.there = {"torch": {"version": torch}}
        if "rocm" in torch:
            wanted = hwdetect.amd_rocm_torch_args("gfx120x").split() + managed_comfy_fresh.                comfy_torch_install_args(comfy_torch_spec(_pc(RX, archs=["gfx1201"])))
            parts.there |= {r.split("==")[0]: {"version": r.split("==")[1]} for r in wanted
                            if "==" in r and "libraries" not in r}
            parts.there[f"rocm-sdk-libraries-{library}"] = {"version": "7.13.0"}
        return parts
    setup.set = set_
    return setup


ROCM, NEW, OLD = "2.11.0+rocm7.13.0", {"archs": ["gfx1201"]}, "NVIDIA GeForce GTX 1080"


@pytest.mark.parametrize("names, backend, torch, kw, answer", [
    (("NVIDIA GeForce RTX 5070",), "cuda", "2.9.1+cu126", {"cap": (12, 0)}, (True, True)),
    ((OLD,), "cuda", "2.9.1+cu130", {"cap": (6, 1)}, (True, True)),
    ((RX,), "amd-rocm", ROCM, {**NEW, "library": "gfx103x-all"}, (True, True)),
    ((RX,), "amd-rocm", ROCM, NEW, (False, False)),
    ((RTX,), "cuda", "2.9.1+cu126", {}, (False, False)),
    ((RTX,), "cuda", "2.9.1+cu130", {}, (False, False)),
    ((RTX, RX), "amd-rocm", "2.9.1+cu126", NEW, (False, False)),
    ((RX, ARC), "amd-rocm", "2.9.1+xpu", NEW, (False, False)),
    (("AMD Radeon 780M Graphics",), "amd-rocm", ROCM, {"archs": ["gfx1103"]}, (False, False)),
    ((), "cuda", "2.9.1+cu126", {"cap": (12, 0), "probe_ok": False}, (False, False))])
def test_both_pytorches_are_asked_for_beside_a_runtime_that_fits(stacks, names, backend, torch, kw,
                                                                 answer):
    stacks.set(names, backend, torch, **kw)
    assert ASKS_FOR_BOTH(None, hwdetect.detect(), True) == answer
    assert ASKS_FOR_BOTH(None, hwdetect.detect(), False) == (False, answer[1])


@pytest.mark.parametrize("names, backend, kw, source, asked", [
    ((RX,), "amd-rocm", NEW, "provisioned", True), ((RTX,), "cuda", {}, "provisioned", True),
    ((RX,), "amd-rocm", NEW, "binary_dir", False), ((UHD,), "sycl", {}, "provisioned", False)])
def test_a_missing_pytorch_is_asked_for_again_beside_a_runtime_that_fits(stacks, monkeypatch, names,
                                                                         backend, kw, source, asked):
    """After a setup that changed the runtime and then failed at PyTorch."""
    parts = stacks.set(names, backend, "2.9.1+cu126", **kw)
    parts.there, parts.source, stacks.no_torch = {}, source, True
    monkeypatch.setattr(updater_components, "torch_args",
                        lambda tree, backend, venv: hwdetect.torch_pip_args(backend, hwdetect.detect()))
    monkeypatch.setattr(updater_components, "torch_step", lambda tree, spec: (
        updater_components._requirements_in(spec.split()), [], None))
    assert ASKS_FOR_BOTH(None, hwdetect.detect(), True) == (asked, False)
    assert ASKS_FOR_BOTH(None, hwdetect.detect(), False) == (False, False)
    # It does not come along unasked when only ComfyUI's PyTorch is for other cards.
    assert ASKS_FOR_BOTH(card_fit.Misfit("X", comfy="amd"), hwdetect.detect(), True)[0] is False


def test_the_setup_says_that_pytorch_is_missing(setup):
    setup.fit, setup.older, setup.no_torch = None, (True, False), True
    done = CliRunner().invoke(main, ["setup-card", "--yes"])
    assert "PyTorch is not installed, so HuggingFace models do not run." in done.output
    assert "made for" not in done.output and "pytorch" in setup.steps


def test_whether_an_install_has_no_pytorch(monkeypatch, tmp_path):
    monkeypatch.setattr(updater, "repo_root", lambda: tmp_path)
    assert setup_card._no_pytorch() is False   # no environment to look into
    _amd_torch(tmp_path / ".venv" / "Lib" / "site-packages", "gfx120X")
    assert setup_card._no_pytorch() is False
    import shutil
    shutil.rmtree(tmp_path / ".venv" / "Lib" / "site-packages" / f"torch-{ROCM}.dist-info")
    assert setup_card._no_pytorch() is True


def test_beside_a_new_runtime_the_pytorch_goes_with_it(stacks):
    parts = stacks.set((RTX, RX), "cuda", "2.9.1+cu126", **NEW)
    fit = card_fit.Misfit("X", "another card", backend="amd-rocm")
    assert ASKS_FOR_BOTH(fit, hwdetect.detect(), True)[0] is True
    parts.source = "binary_dir"
    stacks.set(("NVIDIA GeForce RTX 5070",), "cuda", "2.9.1+cu126", cap=(12, 0))
    assert ASKS_FOR_BOTH(None, hwdetect.detect(), True) == (False, True)
    assert ASKS_FOR_BOTH(card_fit.Misfit("X", torch="amd"), hwdetect.detect(), True)[0] is True


def test_a_run_after_one_that_broke_off_finishes_the_rest(stacks):
    stacks.set(("NVIDIA GeForce RTX 5070",), "cuda", "2.9.1+cu126", cap=(12, 0))
    stacks.fit = card_fit.Misfit("RTX 5070", "another NVIDIA card", backend="cuda")
    stacks.state = "failed"
    assert stacks.call("--yes").exit_code == 1
    assert [s if isinstance(s, str) else s[0] for s in stacks.steps] == [
        "setup-llama", "pending", "pytorch"]
    stacks.steps, stacks.fit, stacks.state = [], None, "updated"
    done = stacks.call("--yes")
    assert "The installed PyTorch is not the one for your RTX 5070." in done.output
    assert [s if isinstance(s, str) else s[0] for s in stacks.steps] == ["pending", "pytorch", "comfy"]
    assert done.exit_code == 0 and "Done. LocaLM is set up for your RTX 5070." in done.output


def test_a_pytorch_in_use_is_replaced_at_the_next_start(setup):
    setup.fit.torch, setup.held = "nvidia", [{"pid": 1, "name": "x"}]
    done = setup.call("--yes")
    assert setup.steps[-1] == ("pending", True, True)
    assert done.exit_code == 0 and "Restart LocaLM to finish" in done.output


@pytest.mark.parametrize("backend, names, words", [
    ("cpu", (RX,), "The installed runtime is 'cpu', which does not use your graphics card."),
    ("cpu", (UHD,), "Nothing to set up"), ("vulkan", (RX,), "Nothing to set up")])
def test_a_runtime_beside_the_card_is_named_to_who_asks(setup, pc, monkeypatch, backend,  # noqa: F811
                                                        names, words):
    setup.fit = None
    pc(*names)
    monkeypatch.setattr(sl, "installed_backend", lambda: backend)
    done = setup.call("--yes")
    assert words in done.output and done.exit_code == 0 and setup.steps == []


def test_nothing_to_set_up_and_cards_that_cannot_be_read(setup, pc):  # noqa: F811
    setup.fit = None
    pc(RX)
    assert "Nothing to set up" in setup.call("--yes").output
    pc(probe_ok=False)
    done = setup.call("--yes")
    assert done.exit_code == 1 and "could not be read" in done.output


def test_later_is_recorded_and_downloads_nothing(setup, monkeypatch):
    told = []
    monkeypatch.setattr(card_fit, "not_now", told.append)
    assert setup.call("--later").exit_code == 0
    assert told == [setup.fit] and setup.steps == []


@pytest.mark.parametrize("have, names, foreign", [
    (["cuda"], (RX,), True), (["cuda", "vulkan"], (RX,), False), (["cuda"], (RTX,), False),
    (["rocm"], (RTX,), True), ([], (RX,), False), (["cuda"], (UHD,), False),
    (["rocm"], (RTX, RYZEN), True)])
def test_the_picture_engine(pc, monkeypatch, have, names, foreign):  # noqa: F811
    from localm.media.sdcpp import runtime
    pc(*names)
    monkeypatch.setattr(runtime, "installed", lambda b: b if b in have else None)
    assert setup_card._picture_engine_is_foreign() is foreign


# ------------------------------------------------------------------ PyTorch

def test_the_permission_to_change_the_maker_reaches_the_plan(monkeypatch, tmp_path):
    root = tmp_path / "inst"
    root.mkdir()
    (root / "VERSION").write_text("0.3.7", encoding="utf-8")
    monkeypatch.setattr(updater_components, "_updates_dir", lambda create=True: tmp_path)
    asked = []
    monkeypatch.setattr(updater_components, "plan",
                        lambda *a, **kw: asked.append(kw["new_maker"]) or [])
    for new_maker in (True, False):
        updater_components.write_pending([], root=root, version="0.3.7", repair=True,
                                         new_maker=new_maker)
        updater_components.finish_pending(root=root)
    assert asked == [True, False]


def test_comfyuis_pytorch_of_another_maker_is_exchanged_on_request_only(monkeypatch, tmp_path):
    mcp = managed_comfy_packages
    monkeypatch.setattr(hwdetect, "detect", lambda *a: _pc(RTX))
    have = {"torch": {"version": "2.16.0+xpu"}, "torchvision": {"version": "0.29.2+xpu"},
            "torchaudio": {"version": "2.16.0+xpu"}, "numpy": {"version": "2.5.5"}}
    monkeypatch.setattr(mcp.shared.updater_components, "dists", lambda site: have)
    index = comfy_torch_spec(_pc(RTX)).index_url
    assert mcp.torch_args(tmp_path) == ["torch!=2.16.0+xpu", "torchvision!=0.29.2+xpu",
                                        "torchaudio!=2.16.0+xpu", "--index-url", index]
    assert mcp.torch_args(tmp_path, keep=True) is None
    have["torch"]["version"] = "2.14.1+cu126"
    assert mcp.torch_args(tmp_path) is None
    have["torch"]["version"] = "2.16.0+xpu"
    monkeypatch.setattr(hwdetect, "detect", lambda *a: _pc("AMD Radeon RX 580", UHD))
    assert mcp.torch_args(tmp_path) is None


@pytest.mark.parametrize("have, index, cap, replaced", [
    ("cu126", "cu130", (12, 0), True), ("cu130", "cu130", (12, 0), False),
    ("cu126", "cu126", (8, 9), False), ("cpu", "cu130", (12, 0), False),
    ("cu130", "cu126", (6, 1), True), ("cu130", "cu126", (8, 9), False)])
def test_comfyuis_cuda_line_without_code_for_the_card_goes(monkeypatch, tmp_path, have, index, cap,
                                                          replaced):
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [cap])
    monkeypatch.setattr(hwdetect, "detect", lambda *a: _pc("NVIDIA GeForce RTX 5090"))
    monkeypatch.setattr(hwdetect, "pytorch_index_url", lambda which: f"https://x/whl/{index}")
    monkeypatch.setattr(managed_comfy_packages.shared.updater_components, "dists",
                        lambda site: {"torch": {"version": f"2.9.1+{have}"}})
    args = managed_comfy_packages.torch_args(tmp_path)
    assert args == ([f"torch!=2.9.1+{have}", "--index-url", f"https://x/whl/{index}"]
                    if replaced else None)


@pytest.mark.parametrize("have, forced", [("2.11.0+rocm7.13.0", True), ("2.9.1+cu126", False)])
def test_comfyuis_amd_pytorch_of_another_family_is_replaced_by_the_same_version(monkeypatch, tmp_path,
                                                                                have, forced):
    det = _pc(RX, archs=["gfx1201"])
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "detect", lambda *a: det)
    wanted = managed_comfy_fresh.comfy_torch_install_args(comfy_torch_spec(det))
    there = {r.split("==")[0]: {"version": r.split("==")[1]} for r in wanted if "==" in r}
    there["torch"] = {"version": have}
    library = next(n for n in there if n.startswith("rocm-sdk-libraries"))
    uc = managed_comfy_packages.shared.updater_components
    monkeypatch.setattr(uc, "dists", lambda site: {n: v for n, v in there.items() if n != library})
    args = managed_comfy_packages.torch_args(tmp_path)
    assert args == (["--force-reinstall", "--no-deps"] if forced else []) + wanted


def test_which_cuda_13_builds_run_on(monkeypatch, tmp_path):
    (tmp_path / ".localm-backend").write_text("cuda b1 for=cuda-13", encoding="utf-8")
    for cap, moved in (("7.5", None), ("8.9", None), ("6.1", ("cuda-13", "cuda-12")), ("", None)):
        monkeypatch.setattr(sl, "nvidia_preflight", lambda c=cap: SimpleNamespace(
            present=True, cuda_line="cuda-12", compute_capability=c,
            caps=[tuple(map(int, c.split(".")))] if c else [], driver_runs=lambda needs: True))
        assert card_family.moved_card(tmp_path, "cuda") == moved


@pytest.mark.parametrize("platform, moved", [("linux", None), ("win32", ("gfx103x", "gfx120x"))])
def test_the_linux_hip_build_has_code_for_every_family(pc, monkeypatch, tmp_path, platform, moved):  # noqa: F811
    pc(RX, archs=["gfx1201"])
    monkeypatch.setattr(card_family.sys, "platform", platform)
    monkeypatch.setattr(card_family, "runtime_kernel_targets", lambda d: {"gfx1030", "gfx1201"})
    (tmp_path / ".localm-backend").write_text("hip b1 for=gfx103x", encoding="utf-8")
    assert card_family.moved_card(tmp_path, "hip") == moved


# ------------------------------------------- AMD's PyTorch of another family of cards

ROCM = "2.11.0+rocm7.13.0"
R6800 = "AMD Radeon RX 6800"


def _amd_torch(site, built, *libraries):
    """What AMD's PyTorch for the family *built* ("gfx120X") leaves in *site*, with the
    library packages of the families *libraries*. Every version is the same for all of them."""
    named = f'Requires-Dist: rocm-sdk-libraries-{built}-all==7.13.0; extra == "libraries"\n' if built else ""
    for name, version, more in [("torch", ROCM, ""), ("torchvision", "0.26.0+rocm7.13.0", ""),
                                ("torchaudio", ROCM, ""), ("rocm", "7.13.0", named),
                                ("rocm-sdk-core", "7.13.0", ""),
                                *((f"rocm-sdk-libraries-{f.lower()}-all", "7.13.0", "") for f in libraries)]:
        folder = site / f"{name.replace('-', '_')}-{version}.dist-info"
        folder.mkdir(parents=True)
        (folder / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n{more}", encoding="utf-8")


#: What is in the PC, the family PyTorch was built for, the libraries that are there, and
#: the cards it was made for when they are others than the one in the PC.
FAMILIES = [
    (R6800, "gfx1030", "gfx120X", ("gfx103X", "gfx120X"), "RX 9000 cards"),
    (RX, "gfx1201", "gfx103X", ("gfx103X", "gfx120X"), "RX 6000 cards"),
    ("AMD Radeon RX 7900 XT", "gfx1100", "gfx120X", ("gfx110X", "gfx120X"), "RX 9000 cards"),
    (R6800, "gfx1030", "gfx103X", ("gfx103X",), ""),
    (RX, "gfx1201", "gfx120X", ("gfx103X", "gfx120X"), ""),   # right, with a library left over
    (RX, "gfx1201", "", ("gfx103X", "gfx120X"), "")]          # rocm does not say


@pytest.mark.parametrize("name, chip, built, libraries, made_for", FAMILIES)
def test_amds_pytorch_of_another_family_is_seen_in_every_place(pc, monkeypatch, tmp_path, name, chip,  # noqa: F811
                                                               built, libraries, made_for):
    det = pc(name, archs=[chip])
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    _amd_torch(site, built, *libraries)
    root = updater.repo_root()
    monkeypatch.setattr(updater_components, "torch_args",
                        lambda *a: hwdetect.torch_pip_args("amd-rocm", det))
    monkeypatch.setattr(updater_components, "_extras", lambda tree, extras: [
        "rocm-sdk-libraries-gfx103x-all"] if "gpu" in extras else [])
    monkeypatch.setattr(hwdetect, "TORCH_COUPLED_REQUIREMENTS", ())
    plan = updater_components._plan_torch(root, tmp_path, True, new_maker=True, backend="amd-rocm")
    assert (f"torch for {made_for}" in (plan["note"] or "")) == bool(made_for)
    assert bool(managed_comfy_packages.torch_args(site)) == bool(made_for)
    assert card_fit._other_amd_cards("rocm7.13.0", site, det) == made_for


@pytest.mark.parametrize("version, built, words", [
    (ROCM, "gfx103X", "Your RX 9070 XT is not used by ComfyUI: the installed PyTorch was made for RX 6000 cards."),
    (ROCM, "gfx120X", ""), ("2.14.1+cu126", "gfx103X", "")])   # the last with a rocm left over
def test_the_notice_speaks_when_only_comfyuis_pytorch_is_of_another_family(install, monkeypatch, tmp_path,
                                                                           version, built, words):
    from localm.media import managed_comfy
    root = tmp_path / "comfy"
    site = root / "venv" / "Lib" / "site-packages"
    _amd_torch(site, built, built)
    (site / f"torch-{ROCM}.dist-info" / "METADATA").write_text(f"Name: torch\nVersion: {version}\n", encoding="utf-8")
    monkeypatch.setattr(managed_comfy, "managed_comfy_paths", lambda: SimpleNamespace(root=root))
    install.set("amd-rocm b1 for=gfx120x", RX, **CHIP)
    fit = card_fit.misfit()
    assert (fit.sentence() if fit else "") == words


def test_comfyuis_amd_pytorch_is_not_named_beside_an_nvidia_card(install, monkeypatch, tmp_path):
    """The setup gives ComfyUI the PyTorch for the NVIDIA card or leaves it, never AMD's."""
    from localm.media import managed_comfy
    root = tmp_path / "comfy"
    _amd_torch(root / "venv" / "Lib" / "site-packages", "gfx103X", "gfx103X")
    monkeypatch.setattr(managed_comfy, "managed_comfy_paths", lambda: SimpleNamespace(root=root))
    install.set("cuda b1 for=cuda-12", RTX, RX, **CHIP)
    assert card_fit.misfit() is None


def test_the_notice_reads_localms_own_pytorch(install, monkeypatch, tmp_path):
    root = tmp_path / "inst"
    _amd_torch(root / ".venv" / "Lib" / "site-packages", "gfx103X", "gfx103X")
    monkeypatch.setattr(updater, "repo_root", lambda: root)
    install.set("amd-rocm b1 for=gfx120x", RX, **CHIP)
    install.torch, install.coming = "rocm7.13.0", {"update": True, "wanted": "rocm7.13.0"}
    assert card_fit.misfit().torch == "RX 6000 cards"


@pytest.mark.parametrize("built, planned", [("gfx103X", ["PyTorch: torch for RX 6000 cards"]), ("gfx120X", [])])
def test_an_update_of_comfyui_exchanges_the_pytorch_of_another_family(pc, monkeypatch, tmp_path, built, planned):  # noqa: F811
    det = pc(RX, archs=["gfx1201"])
    site = tmp_path / "venv" / "Lib" / "site-packages"
    _amd_torch(site, built, "gfx103X", "gfx120X")
    wanted = managed_comfy_fresh.comfy_torch_install_args(comfy_torch_spec(det))
    monkeypatch.setattr(updater_components, "comfy_info", lambda tree: {"torch": wanted})
    monkeypatch.setattr(updater_components, "unsatisfied", lambda reqs, installed: [])
    assert updater_components._comfy_extra_changes(tmp_path, tmp_path) == (planned, None)


@pytest.mark.parametrize("name, chip, own, other", [
    (R6800, "gfx1030", "gfx103X", "gfx120X"), (RX, "gfx1201", "gfx120X", "gfx103X")])
def test_a_half_install_gets_its_own_library_when_the_other_goes(pc, monkeypatch, tmp_path, name, chip, own, other):  # noqa: F811
    det = pc(name, archs=[chip])
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    _amd_torch(site, own, other)
    monkeypatch.setattr(updater_components, "torch_args", lambda *a: hwdetect.torch_pip_args("amd-rocm", det))
    monkeypatch.setattr(updater_components, "_extras", lambda tree, extras: [
        "rocm-sdk-libraries-gfx103x-all"] if "gpu" in extras else [])
    monkeypatch.setattr(hwdetect, "TORCH_COUPLED_REQUIREMENTS", ())
    plan = updater_components._plan_torch(updater.repo_root(), tmp_path, True, new_maker=True, backend="amd-rocm")
    library = f"rocm-sdk-libraries-{own.lower()}-all"
    assert plan["update"] and f"{library} missing" in plan["note"]
    left = updater_components.amd_libraries_left([library, f"rocm-sdk-libraries-{other.lower()}-all"],
                                                 hwdetect.amd_torch_built_for(site))
    assert left == [f"rocm-sdk-libraries-{other.lower()}-all"]


def test_only_amds_pytorch_is_asked_for_its_family(pc, tmp_path):  # noqa: F811
    _amd_torch(tmp_path, "gfx103X", "gfx103X")
    det = pc(RX, archs=["gfx1201"])
    assert card_fit._other_amd_cards("cu126", tmp_path, det) == ""
    assert card_fit._other_amd_cards("rocm7.13.0", None, det) == ""
    old = pc("AMD Radeon RX 580", archs=["gfx803"])
    assert card_fit._other_amd_cards("rocm7.13.0", tmp_path, old) == ""
    assert updater_components.other_amd_family(["torch==2.14.1"], tmp_path) == []


def test_the_notice_names_the_cards_amds_pytorch_was_made_for(install, monkeypatch):
    install.set("amd-rocm b1 for=gfx120x", RX, **CHIP)
    install.torch, install.coming = "rocm7.13.0", {"update": True, "wanted": "rocm7.13.0"}
    monkeypatch.setattr(card_fit, "_other_amd_cards", lambda torch, site, det: "RX 6000 cards")
    fit = card_fit.misfit()
    assert fit.sentence() == ("Your RX 9070 XT is not used by HuggingFace models: the installed "
                              "PyTorch was made for RX 6000 cards.")
    todo = setup_card.Needed("RX 9070 XT", fit, True, False, False, {})
    monkeypatch.setattr("localm.card_setup.drop_misfit", lambda: None)
    monkeypatch.setattr(update_prepare, "other_runtime_note", lambda: "")
    assert setup_card._state(todo)["needed"]["torch_for"] == "RX 6000 cards"


# ------------------------------------------------ PyTorch after a setup for the processor

@pytest.fixture
def without_torch(monkeypatch, tmp_path):
    """An install without PyTorch, as a setup for the processor makes it, with a card in the
    PC whose runtime takes the NVIDIA one."""
    root = tmp_path / "inst"
    (root / ".venv" / "Lib" / "site-packages").mkdir(parents=True)
    (root / "VERSION").write_text("0.3.7", encoding="utf-8")
    monkeypatch.setattr(updater, "repo_root", lambda: root)
    monkeypatch.setattr(updater_components, "_updates_dir", lambda create=True: tmp_path)
    monkeypatch.setattr(updater_components, "_llama_backend", lambda r: "cuda")
    monkeypatch.setattr(updater_components, "torch_args",
                        lambda *a: "torch torchvision --torch-backend=cu126")
    monkeypatch.setattr(updater_components, "_extras", lambda tree, extras: ["transformers>=5"])
    monkeypatch.setattr(updater_components, "comfy_info", lambda tree: None)
    return root


def test_the_setup_for_a_new_card_brings_a_missing_pytorch(without_torch):
    plan = updater_components.plan_torch_for_card(without_torch, "cuda", new_maker=True)
    assert plan["update"] and plan["installed"] is False and plan["wanted"] == "cu126"
    assert "torch missing" in plan["note"] and "transformers missing" in plan["note"]
    assert len(plan["items"]) == 2


def test_the_runtime_for_the_processor_brings_none(without_torch, monkeypatch):
    monkeypatch.setattr(updater_components, "torch_args", lambda *a: hwdetect.torch_pip_args("cpu", _pc(RTX)))
    assert updater_components.plan_torch_for_card(without_torch, "cpu")["update"] is False


def test_no_update_installs_a_missing_pytorch(without_torch):
    """Neither one the person starts nor the check at a start."""
    plans = {p["name"]: p for p in updater_components.plan(without_torch, without_torch, deep=True)}
    assert plans["pytorch"] == updater_components._new("pytorch")   # nothing to do and nothing to say
    updater_components.catch_up(without_torch)
    pending = updater_components.read_pending() or {}
    assert not [p for p in pending.get("components", []) if p.get("name") == "pytorch" and p.get("update")]


# --------------------------------------------------------------- a card without its driver

NO_DRIVER = "There is an NVIDIA card in this PC, but Windows has no working driver for it."


def _bare(install, marker, *names, chip="nvidia:2786", **kw):
    """:func:`install` with a card Windows has no driver for beside the cards *names*."""
    install.set(marker, *names, **kw)
    det = hwdetect.detect()
    det.driverless, det.driverless_chips = [chip.partition(":")[0]], [chip]
    return det


@pytest.mark.parametrize("marker, names, kw", [
    ("cpu b1", (), {}), ("sycl b1", (UHD,), {}), ("cuda b1 for=cuda-12", (), {}),
    ("amd-rocm b1 for=gfx110x", ("AMD Radeon 780M Graphics",), {"archs": ["gfx1103"]})])   # runs on it
def test_a_card_without_its_driver_is_told_until_not_now(install, marker, names, kw):
    det = _bare(install, marker, *names, **kw)
    said, later = card_fit.notice()
    assert said.startswith(NO_DRIVER) and later == "To hear no more about it: localm setup-card --later"
    fit = card_fit.misfit()
    assert fit.sentence() == fit.driver and not (fit.made_for or fit.torch or fit.comfy)
    card_fit.not_now(fit)
    assert card_fit.notice() == [] and card_fit.is_later(card_fit.misfit(asked=True))
    det.driver_restart = True
    assert "only after a restart" in card_fit.notice()[0]
    det.driver_restart, det.driverless_chips = False, ["nvidia:2c02"]   # another card of the same maker
    assert card_fit.notice()[0].startswith(NO_DRIVER)


@pytest.fixture
def vulkan(install, monkeypatch):
    """``vulkan(driver, caps, names)``: an install with Vulkan, chosen before the table of CUDA
    builds, on a Windows PC whose nvidia-smi lists these cards."""
    monkeypatch.setattr(sl, "_platform_key", lambda: "win32")

    def set_(driver, caps=("8.9",), names=("NVIDIA GeForce RTX 4070",), beside=()):
        install.set("vulkan b1", *names, *beside, cap=max(caps, key=float))
        _record(install.lib, ["nvidia"])
        info = sl.NvidiaInfo(present=True, gpu_name=names[0], cuda_capability=driver,
                             compute_capability=max(caps, key=float),
                             capabilities=list(caps), gpus=[{"index": i, "name": n} for i, n in enumerate(names)])
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: info)
        return install
    return set_


def test_a_card_that_had_to_take_vulkan_is_told_once_that_cuda_works(vulkan):
    lib = vulkan("12.3").lib
    fit = card_fit.misfit()
    assert (fit.card, fit.made_for, fit.effect, fit.backend) == ("RTX 4070", "Vulkan", "", "cuda")
    assert card_fit.notice() == [
        "LocaLM can now use your RTX 4070 with CUDA. It then usually reads long texts and conversations "
        "faster and writes answers at about the same speed. Until now the card ran with Vulkan.",
        "Set it up for this card: localm setup-card"]
    card_fit.not_now(fit)
    assert card_fit.misfit() is None and card_fit.misfit(asked=True) == fit
    card_family.note_cards(lib, "vulkan", chosen=False)   # an update
    assert card_fit.misfit() is None and card_fit.misfit(asked=True) == fit


@pytest.mark.parametrize("driver", ["12.4", "11.8", ""])
def test_vulkan_that_was_picked_or_is_still_needed_is_no_notice(vulkan, driver):
    """CUDA was offered already, does not run with this driver, or the driver says nothing."""
    vulkan(driver)
    assert card_fit.misfit(asked=True) is None


def test_after_a_choice_from_now_on_nothing_is_said_about_vulkan(vulkan):
    """Also when CUDA was tried and did not work, so that Vulkan was installed again."""
    lib = vulkan("12.3").lib
    card_family.note_cards(lib, "vulkan", chosen=True)
    assert card_fit.misfit(asked=True) is None


@pytest.mark.parametrize("caps, names, said", [
    (("12.0", "3.5"), ("NVIDIA GeForce RTX 5090", "NVIDIA GeForce GTX 780"), "RTX 5090"),
    (("3.5", "12.0"), ("NVIDIA GeForce GTX 780", "NVIDIA GeForce RTX 5090"), "RTX 5090"),
    (("12.0", "6.1"), ("NVIDIA GeForce RTX 5090", "NVIDIA GeForce GTX 1080"), "graphics card")])
def test_of_two_cards_the_one_that_gets_cuda_is_named(vulkan, caps, names, said):
    vulkan("13.4", caps, names)
    assert card_fit.misfit().card == said


def test_cuda_is_not_offered_where_vulkan_uses_a_card_of_another_maker_too(vulkan):
    vulkan("12.3", beside=(RX,))
    assert card_fit.misfit(asked=True) is None


@pytest.mark.parametrize("torch, comfy", [("cu126", ""), ("", "2.9.1+rocm7.13.0")])
def test_a_pytorch_that_does_not_run_is_told_before_the_offer(vulkan, torch, comfy):
    install = vulkan("13.0", ("12.0",), ("NVIDIA GeForce RTX 5070",))
    install.torch, install.comfy, install.coming = torch, comfy, {"update": True, "wanted": "cu130"}
    fit = card_fit.misfit()
    assert (fit.made_for, bool(fit.torch), bool(fit.comfy)) == ("", bool(torch), bool(comfy))
    assert fit.sentence().startswith("Your RTX 5070 is not used by ")
    install.torch = install.comfy = ""
    assert card_fit.misfit().made_for == "Vulkan"


@pytest.mark.parametrize("fail, code", [("", 0), ("setup-llama", 5)])
def test_cuda_that_does_not_work_leaves_vulkan_and_the_settings(setup, fail, code):
    setup.fit, setup.fail = card_fit.Misfit("RTX 4070", card_fit.VULKAN, "", "cuda"), fail
    setup.settings["main_gpu_index"] = 1
    done = CliRunner().invoke(main, ["setup-card", "--yes"])
    assert setup.steps == [["setup-llama", "--backend", "cuda", "--force", "--yes", "--only"]]
    assert (done.exit_code, setup.settings["main_gpu_index"]) == (code, 1 if fail else None)
    assert ("Not finished" in done.output, "Done." in done.output) == (bool(fail), not fail)


def test_nothing_is_said_beside_a_card_that_works(install):
    _bare(install, "cuda b1 for=cuda-12", RTX, chip="amd:164e")
    assert card_fit.misfit(asked=True) is None


def test_graphics_that_stop_models_come_before_a_card_without_a_driver(install):
    _bare(install, "amd-rocm b1 for=gfx103x", "AMD Radeon 680M", archs=["gfx1035"])
    assert card_fit.misfit().sentence().startswith("Your Radeon 680M is not used")
    card_fit.not_now(card_fit.misfit())
    assert card_fit.misfit().driver.startswith(NO_DRIVER)


@pytest.mark.parametrize("args, code, more", [
    ([], 0, ""), (["--later"], 0, "says nothing more about it until the cards change")])
def test_setup_card_names_the_missing_driver_and_sets_nothing_up(setup, monkeypatch, args, code, more):
    asked = []
    monkeypatch.setattr(card_fit, "not_now", asked.append)
    setup.fit = card_fit.Misfit("graphics card", driver=f"{NO_DRIVER} Install it.")
    done = CliRunner().invoke(main, ["setup-card", *args])
    assert done.exit_code == code and NO_DRIVER in done.output and more in done.output
    assert setup.steps == [] and len(asked) == len(args) and "Nothing to set up" not in done.output


@pytest.mark.parametrize("args, times", [(["--later"], 1), ([], 0)])
def test_not_now_in_the_terminal_ends_a_failed_try_too(setup, monkeypatch, args, times):
    forgotten = []
    monkeypatch.setattr("localm.card_setup.forget_failure", lambda: forgotten.append(1))
    setup.fit = card_fit.Misfit("graphics card", driver=NO_DRIVER)
    CliRunner().invoke(main, ["setup-card", *args])
    assert len(forgotten) == times


def test_the_other_parts_are_set_up_beside_a_card_without_its_driver(setup):
    setup.fit = card_fit.Misfit("graphics card", driver=f"{NO_DRIVER} Install it.")
    setup.older = (True, False)
    done = CliRunner().invoke(main, ["setup-card", "--yes"])
    assert done.exit_code == 0 and NO_DRIVER in done.output and "pytorch" in setup.steps
    assert "Not finished" not in done.output


def test_the_page_gets_the_sentence_about_the_driver(monkeypatch):
    monkeypatch.setattr("localm.card_setup.drop_misfit", lambda: None)
    monkeypatch.setattr(card_fit, "is_later", lambda fit: False)
    fit = card_fit.Misfit("graphics card", driver=NO_DRIVER)
    state = setup_card._state(setup_card.Needed("graphics card", fit, False, False, False, {}))
    assert (state["driver"], state["needed"], state["later"]) == (NO_DRIVER, None, False)


def test_diagnostics_name_the_driver_and_no_setup(monkeypatch, capsys):
    make_console_wide_and_plain(monkeypatch)
    monkeypatch.setattr(card_fit, "misfit", lambda **kw: card_fit.Misfit("graphics card", driver=NO_DRIVER))
    doctor._check_card_fit()
    out = " ".join(capsys.readouterr().out.split())
    assert NO_DRIVER in out and "setup-card" not in out
