# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM says when the graphics card of the PC is not used because its parts were chosen
for other hardware, stays quiet on every PC where all is well, and sets the parts up after
one yes (``localm setup-card``)."""

from __future__ import annotations

import json
import socket
import threading
import time
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from localm import card_fit, hwdetect, updater, updater_components, updater_runtime
from localm import setup_llama as sl
from localm.cli import _core, main, maintenance, setup_card, update_prepare
from localm.media.managed_comfy_fresh import comfy_torch_spec
from localm.setup_llama import card_family, runtime_dir
from tests.test_update_after_card_change import RTX, RX, RYZEN, UHD, _pc, pc  # noqa: F401
from tests.test_update_runtime_reprovision import _PINS_032, _provision, _tree, cfg  # noqa: F401

ARC = "Intel Arc B580 Graphics"


@pytest.fixture
def install(pc, tmp_path, monkeypatch):  # noqa: F811
    """An install on a made-up PC; call it with the runtime's marker and what ``_pc``
    takes. ``.lib`` is its runtime folder, ``.finds`` whether the runtime finds a device."""
    lib = tmp_path / "lib"
    lib.mkdir()
    out = SimpleNamespace(lib=lib, finds=False, torch="", comfy="", settings={}, tests=0,
                          source="provisioned")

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
    monkeypatch.setattr(updater_components, "plan_torch_for_card", lambda root: {"update": True})
    monkeypatch.setattr("localm.media.managed_comfy_packages.torch_version",
                        lambda root: out.comfy)

    def set_(marker, *names, cap="8.9", line="cuda-12", **kw):
        (lib / ".localm-backend").write_text(marker, encoding="utf-8")
        det = pc(*names, **kw)
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: SimpleNamespace(
            present="nvidia" in det.vendors, cuda_line=line, compute_capability=cap))
        return out
    out.set = set_
    return out


def _record(lib, card, later=()):
    (lib / ".localm-backend-cards").write_text(json.dumps({"card": card, "later": list(later)}),
                                               encoding="utf-8")


NVIDIA_RUNTIME = "is not used: LocaLM was set up for an NVIDIA card and runs on the processor."
RX6000 = "is not used: LocaLM was set up for RX 6000 cards and models stop at the first answer."
CHIP = {"archs": ["gfx1201"]}


@pytest.mark.parametrize("marker, names, kw, card, words", [
    ("cuda b1 for=cuda-12", (RX,), CHIP, None, f"Your RX 9070 XT {NVIDIA_RUNTIME}"),
    ("cuda b1 for=cuda-12", (RX, UHD), CHIP, True, f"Your RX 9070 XT {NVIDIA_RUNTIME}"),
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
    ("cuda b1 for=cuda-12", ("NVIDIA GeForce RTX 5090",), {"cap": "12.0", "line": "cuda-13"}, None,
     "Your RTX 5090 is not used: LocaLM was set up for another NVIDIA card."),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce GTX 1080",), {"cap": "6.1"}, None,
     "Your GTX 1080 is not used: LocaLM was set up for another NVIDIA card."),
    ("cpu b1", (RTX,), {}, False, "Your RTX 4070 is not used: LocaLM was set up for the processor."),
    ("sycl b1", (RTX, UHD), {}, False,
     "Your RTX 4070 is not used: LocaLM was set up for the graphics inside the processor."),
    # Quiet.
    ("cpu b1", (RTX,), {}, True, ""),
    ("cpu b1", (RTX,), {}, None, ""),
    ("cuda b1 for=cuda-13", (RTX,), {}, False, ""),
    ("cuda b1 for=cuda-13", ("NVIDIA GeForce RTX 2060",), {"cap": "7.5"}, None, ""),
    ("cuda b1 for=cuda-12", (RTX,), {}, None, ""),
    ("cuda b1 for=cuda-12", (RTX, "NVIDIA GeForce RTX 3060"), {}, None, ""),
    ("cuda b1 for=cuda-12", (RTX, RX), CHIP, None, ""),
    ("cuda b1 for=cuda-12", (UHD,), {}, None, ""),
    ("cuda b1 for=cuda-12", ("AMD Radeon 780M Graphics",), {"archs": ["gfx1103"]}, None, ""),
    ("amd-rocm b1 for=gfx120x", (RX,), CHIP, None, ""),
    ("vulkan b1", (RX,), CHIP, False, ""),
    ("vulkan b1", (RTX, RYZEN), {}, False, ""),
    ("cuda b1 for=cuda-12", (), {}, None, ""),
    ("cpu b1", (), {}, False, ""),
    ("cuda b1 for=cuda-12", (), {"probe_ok": False, "tools": ("amd",)}, None, ""),
    ("cuda b1 for=cuda-12", (), {"tools": ("amd",)}, None, ""),
    ("custom", (RX,), CHIP, False, ""),
])
def test_when_it_speaks(install, marker, names, kw, card, words):
    install.set(marker, *names, **kw)
    if card is not None:
        _record(install.lib, card)
    fit = card_fit.misfit()
    assert (fit.sentence() if fit else "") == words


def test_a_runtime_that_finds_a_device_is_no_misfit(install):
    install.set("cuda b1 for=cuda-12", RX, **CHIP).finds = True
    assert card_fit.misfit() is None and install.tests == 1


@pytest.mark.parametrize("change", [{"source": "LLAMA_CPP_LIB"}, {"source": "binary_dir"},
                                    {"source": None}, {"settings": {"n_gpu_layers": 0}}])
def test_quiet_with_another_runtime_or_without_gpu_layers(install, change):
    vars(install.set("cuda b1 for=cuda-12", RX, **CHIP)).update(change)
    assert card_fit.misfit() is None


def test_quiet_in_the_container_image_and_on_macos(install, monkeypatch):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    assert card_fit.misfit()
    monkeypatch.setattr(card_fit.sys, "platform", "darwin")
    assert card_fit.misfit() is None
    monkeypatch.setattr(card_fit.sys, "platform", "win32")
    monkeypatch.setattr(updater, "in_container_image", lambda: True)
    assert card_fit.misfit() is None


@pytest.mark.parametrize("torch, comfy, words", [
    ("rocm7.13.0", "", "Your RTX 4070 is not used by HuggingFace models: the installed PyTorch "
                       "was made for an AMD card."),
    ("", "2.16.0+xpu", "Your RTX 4070 is not used by ComfyUI: the installed PyTorch was made for "
                       "Intel graphics."),
    ("cu126", "2.9.1+cu126", ""), ("cpu", "2.9.1+cpu", ""), ("", "2.9.1", "")])
def test_a_pytorch_for_a_maker_that_is_gone(install, torch, comfy, words):
    vars(install.set("vulkan b1", RTX, UHD)).update(torch=torch, comfy=comfy)
    fit = card_fit.misfit()
    assert (fit.sentence() if fit else "") == words


def test_a_pytorch_setup_card_would_not_replace_is_no_reason_to_speak(install, monkeypatch):
    install.set("vulkan b1", RTX).torch = "rocm7.13.0"
    monkeypatch.setattr(updater_components, "plan_torch_for_card", lambda root: {"update": False})
    assert card_fit.misfit() is None


def test_not_now_lasts_until_the_cards_or_the_parts_change(install):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    card_fit.not_now(card_fit.misfit())
    assert card_fit.misfit() is None and install.tests == 1
    assert card_fit.misfit(asked=True)
    install.set("cuda b2 for=cuda-12", RX, **CHIP)
    assert card_fit.misfit() is None
    install.torch = "cu126"
    assert card_fit.misfit()
    install.torch = ""
    install.set("cuda b1 for=cuda-12", "AMD Radeon RX 7900 XT", archs=["gfx1100"])
    assert card_fit.misfit()


@pytest.mark.parametrize("text", ["", "{", "[]", '{"card": "yes"}', '{"card": false, "later": 3}'])
def test_a_damaged_record(install, text):
    install.set("cpu b1", RTX)
    (install.lib / ".localm-backend-cards").write_text(text, encoding="utf-8")
    assert bool(card_fit.misfit()) == text.startswith('{"card": false')


def test_a_failure_is_logged_and_says_nothing(install, monkeypatch, caplog):
    install.set("cuda b1 for=cuda-12", RX, **CHIP)
    monkeypatch.setattr(hwdetect, "detect", lambda *a: 1 / 0)
    assert card_fit.misfit() is None
    assert "could not tell whether the graphics card is used" in caplog.text


# ------------------------------------------------------------------ the record

@pytest.mark.parametrize("backend, names, kw, chosen, card", [
    ("cpu", (RTX,), {}, True, True), ("cpu", (UHD,), {}, True, False), ("cpu", (), {}, True, False),
    ("cpu", (), {"probe_ok": False}, True, None),
    ("cuda", (RTX,), {}, False, True), ("vulkan", (RTX,), {}, False, True),
    ("cpu", (UHD,), {}, False, False),
    ("cpu", (RTX,), {}, False, "no record"), ("sycl", (RTX, UHD), {}, False, "no record")])
def test_what_an_install_and_an_update_record(install, backend, names, kw, chosen, card):
    install.set(f"{backend} b1", *names, **kw)
    card_family.note_cards(install.lib, backend, chosen=chosen)
    record = card_family.read_cards(install.lib)
    assert (record["card"] if record else "no record") == card


def test_an_update_keeps_the_record_and_a_choice_renews_it(install):
    install.set("cpu b1", RTX)
    _record(install.lib, False, [["x"]])
    card_family.note_cards(install.lib, "cpu", chosen=False)
    assert card_family.read_cards(install.lib) == {"card": False, "later": [["x"]]}
    card_family.note_cards(install.lib, "cpu", chosen=True)
    assert card_family.read_cards(install.lib) == {"card": True, "later": []}


def test_a_new_runtime_takes_the_record_along(tmp_path):
    live = tmp_path / "live"
    live.mkdir()
    _record(live, False)
    with runtime_dir.staged_runtime(live, tmp_path / "new") as staged:
        assert card_family.read_cards(staged) == {"card": False, "later": []}
    runtime_dir._clear_target(live)
    assert card_family.read_cards(live) == {"card": False, "later": []}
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
    update = updater_runtime.plan(inst, inst)
    assert (update["reprovision"], update["card"]) == (True, True)
    assert not updater_runtime.plan(inst, inst, at_start=True)["reprovision"]


def test_a_start_still_installs_the_build_of_the_version(pc, tmp_path, cfg):  # noqa: F811
    pc(RTX)
    inst = _tree(tmp_path / "inst", _PINS_032)
    _provision(inst, "cuda", "b11757")
    plan = updater_runtime.plan(inst, inst, at_start=True)
    assert (plan["reprovision"], plan["target"], plan.get("card")) == (True, "b11928", None)


def test_the_starts_ask_without_the_card(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(updater_runtime, "read_pending", lambda: None)
    monkeypatch.setattr(updater_components, "read_pending", lambda: None)
    monkeypatch.setattr(updater_runtime, "_settle", lambda root: None)
    monkeypatch.setattr(updater_components, "plan", lambda *a, **k: [])
    monkeypatch.setattr(updater_runtime, "plan",
                        lambda *a, **k: asked.append(k) or {"reprovision": False})
    updater_runtime.catch_up(tmp_path)
    _core._defer_update_steps_to_a_restart()
    assert asked == [{"at_start": True}] * 2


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
    fit = card_fit.Misfit("RX 9070 XT", "an NVIDIA card", "runs on the processor")
    monkeypatch.setattr(card_fit, "misfit", lambda **kw: fit)
    monkeypatch.setattr(card_fit, "_told", threading.Event())
    return fit


LINES = [f"Your RX 9070 XT {NVIDIA_RUNTIME}", "Set it up for this card: localm setup-card"]


def test_a_load_says_it_once_after_the_model_is_there(unused, caplog):
    said = []
    for _ in range(2):
        with card_fit.beside_load(said.append):
            time.sleep(0.05)
            said.append("loaded")
    assert said == ["loaded", *LINES, "loaded"]
    assert LINES[0] in caplog.text


def test_a_slow_answer_comes_at_the_end_of_the_program(unused, monkeypatch):
    monkeypatch.setattr(card_fit, "_WAIT_S", 0.05)
    go, said, at_end = threading.Event(), [], []
    monkeypatch.setattr(card_fit, "misfit", lambda **kw: go.wait(20) and unused)
    monkeypatch.setattr(card_fit.atexit, "register", at_end.append)
    with card_fit.beside_load(said.append):
        pass
    assert not said and len(at_end) == 1
    monkeypatch.setattr(card_fit, "_WAIT_S", 20)
    go.set()
    at_end[0]()
    assert said == LINES


def test_run_and_coder_say_it_beside_the_load(unused, capsys):
    from localm.cli import chat
    from localm.plugins.coder.backends.local_engine import LocalEngineBackend
    engine = SimpleNamespace(loaded=False, load=lambda: None)
    router = SimpleNamespace(_engines={"m": engine}, model_name="m")
    chat._TurnRouter._use(router, "m", keep_model=False)
    assert LINES[0] in " ".join(capsys.readouterr().err.split())
    card_fit._told.clear()
    LocalEngineBackend._ensure_loaded(SimpleNamespace(_loaded=False, _engine=engine))
    assert capsys.readouterr().err.splitlines() == LINES


def test_a_server_says_it_at_every_start_once_it_answers(unused, caplog):
    from localm.plugins.gui import cli as gui
    said, done = [], threading.Event()
    console = SimpleNamespace(print=lambda text, **kw: (said.append(text),
                                                        len(said) == 2 and done.set()))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        gui._say_unused_card(console, "127.0.0.1", server.getsockname()[1])
        assert not done.wait(0.4) and not said
        server.listen()
        assert done.wait(20)
    assert said == LINES and LINES[0] in caplog.text


def test_doctor_names_the_reason_and_the_command(unused, capsys):
    from localm.cli import doctor
    doctor._check_card_fit()
    out = " ".join(capsys.readouterr().out.split())
    assert LINES[0] in out and "localm setup-card" in out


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
def setup(monkeypatch, unused):
    """``localm setup-card`` with every step recorded; ``.fail`` names one that fails."""
    out = SimpleNamespace(steps=[], fail="", settings={"n_gpu_layers": 99}, pictures=False,
                          held=[], state="updated", fit=unused)

    def run(argv):
        name = next(a for a in argv if a in ("setup-llama", "comfy", "setup-sdcpp"))
        out.steps.append(argv[argv.index(name):])
        return SimpleNamespace(returncode=3 if name == out.fail else 0)

    def misfit(**kw):
        return None if out.steps and not out.fail else out.fit
    monkeypatch.setattr(card_fit, "misfit", misfit)
    monkeypatch.setattr(setup_card.subprocess, "run", run)
    monkeypatch.setattr(setup_card, "_picture_engine_is_foreign", lambda: out.pictures)
    monkeypatch.setattr("localm.setup_llama.cli._refuse_when_net_off", lambda: None)
    monkeypatch.setattr("localm.config.load_config", lambda: out.settings)
    monkeypatch.setattr("localm.config.update_config", lambda change: change(out.settings))
    monkeypatch.setattr(hwdetect, "recommended_install_backend", lambda *a: "amd-rocm")
    monkeypatch.setattr("localm.media.source_archive.tree_commit", lambda root: "abc")
    monkeypatch.setattr(updater_components, "plan_torch_for_card", lambda root: {"name": "pytorch"})
    monkeypatch.setattr(updater_components, "torch_holders", lambda root: out.held)
    monkeypatch.setattr(updater_components, "write_pending",
                        lambda plans, **kw: out.steps.append(("pending", kw["repair"], kw["new_maker"])))
    monkeypatch.setattr(updater_components, "finish_pending", lambda **kw: (
        out.steps.append("pytorch"), {"state": out.state, "note": "WHY"})[1])
    out.call = lambda *args, **kw: CliRunner().invoke(main, ["setup-card", *args], **kw)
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
        assert done.output.index(words) < question
    assert done.exit_code == 0 and "Done. LocaLM is set up for your RX 9070 XT." in done.output


def test_no_and_no_answer_change_nothing(setup):
    assert "Nothing changed" in setup.call(input="n\n").output
    assert setup.call(input="").exit_code == 1
    assert setup.steps == []


def test_a_step_that_fails_ends_it(setup):
    setup.fit.torch, setup.fail = "nvidia", "setup-llama"
    setup.settings["main_gpu_index"] = 1
    done = setup.call("--yes")
    assert (done.exit_code, len(setup.steps), setup.settings["main_gpu_index"]) == (3, 1, 1)
    assert "Not finished: The runtime for models failed" in " ".join(done.output.split())


@pytest.mark.parametrize("state, code", [("failed", 1), ("waiting", 1), ("current", 0)])
def test_a_pytorch_that_is_not_replaced(setup, state, code):
    setup.fit.torch, setup.state = "nvidia", state
    done = setup.call("--yes")
    assert done.exit_code == code and ("WHY" in done.output) is bool(code)


def test_a_pytorch_in_use_is_replaced_at_the_next_start(setup):
    setup.fit.torch, setup.held = "nvidia", [{"pid": 1, "name": "x"}]
    done = setup.call("--yes")
    assert setup.steps[-1] == ("pending", True, True)
    assert done.exit_code == 0 and "Restart LocaLM to finish" in done.output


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
    (["rocm"], (RTX,), True), ([], (RX,), False)])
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
    from localm.media import managed_comfy_packages as mcp
    monkeypatch.setattr(hwdetect, "detect", lambda *a: _pc(RTX))
    have = {"torch": {"version": "2.16.0+xpu"}, "torchvision": {"version": "0.29.2+xpu"}}
    monkeypatch.setattr(updater_components, "dists", lambda site: have)
    index = comfy_torch_spec(_pc(RTX)).index_url
    assert mcp.torch_args(tmp_path) == ["torch!=2.16.0+xpu", "torchvision!=0.29.2+xpu",
                                        "--index-url", index]
    assert mcp.torch_args(tmp_path, keep=True) is None
    have["torch"]["version"] = "2.14.1+cu126"
    assert mcp.torch_args(tmp_path) is None


def test_which_cuda_13_builds_run_on(monkeypatch, tmp_path):
    (tmp_path / ".localm-backend").write_text("cuda b1 for=cuda-13", encoding="utf-8")
    for cap, moved in (("7.5", None), ("8.9", None), ("6.1", ("cuda-13", "cuda-12")),
                       ("", ("cuda-13", "cuda-12"))):
        monkeypatch.setattr(sl, "nvidia_preflight", lambda c=cap: SimpleNamespace(
            present=True, cuda_line="cuda-12", compute_capability=c))
        assert card_family.moved_card(tmp_path, "cuda") == moved
