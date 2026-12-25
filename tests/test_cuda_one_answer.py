# SPDX-License-Identifier: AGPL-3.0-or-later
"""One answer to "does CUDA run on this PC": setup's list and its questions, the page, the
report, doctor, the notice after a new driver and the containers, for made-up PCs."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localm import card_fit, cuda_fit, hwdetect, runtime_choice, setup_spec
from localm import setup_llama as sl
from localm.media.koboldcpp import runtime as kobold
from localm.media.sdcpp import runtime as sdcpp
from localm.runtime_location import Installed
from localm.setup_llama import card_family, cuda, pins
from tests import test_discover_route

REPO = Path(__file__).resolve().parent.parent
WIN, LINUX = "win32", "linux"


@pytest.fixture
def pc(monkeypatch):
    """``pc(label, chips, driver, ...)``: the Detection of a PC with these NVIDIA cards, on
    which every part of LocaLM reads the same."""
    def make(labels, caps=(), driver="", system=WIN, glibc="", arch="x64", **extra):
        labels = [labels] if isinstance(labels, str) else list(labels)
        chips = [tuple(map(int, c.split("."))) for c in caps]
        monkeypatch.setattr(hwdetect.sys, "platform", system)
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
        monkeypatch.setattr(platform, "libc_ver", lambda *a, **k: ("glibc", glibc) if glibc else ("", ""))
        monkeypatch.setattr(sl, "_platform_key", lambda: system)
        monkeypatch.setattr(sl, "_machine_arch", lambda: arch)
        key = "windows" if system == WIN else "linux"
        for media in (sdcpp, kobold):
            monkeypatch.setattr(media, "platform_key", lambda: key)
        monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: chips)
        info = sl.NvidiaInfo(present=True, gpu_name=labels[0] if labels else "", driver_version="1.0",
                             cuda_capability=driver, capabilities=list(caps),
                             compute_capability=".".join(map(str, max(chips, default=()))))
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: info)
        det = hwdetect.Detection(**{
            "vendors": ["nvidia"], "gpu_labels": labels, "gpu_names": " ".join(labels).lower(),
            "cuda_caps": chips, "cuda_driver": driver, **extra})
        monkeypatch.setattr(hwdetect, "detect", lambda venv=None: det)
        return det
    return make


RTX_3060, GT_730, GTX_970 = "NVIDIA GeForce RTX 3060", "NVIDIA GeForce GT 730", "NVIDIA GeForce GTX 970"
CASES = [
    ((RTX_3060, ["8.6"], "11.7"), "driver", "runs on your RTX 3060 with a newer NVIDIA driver, one for "
                                            "CUDA 12.0 or newer; found: 11.7"),
    ((GTX_970, ["5.2"], "12.4", LINUX, "2.39"), "driver", "runs on your GTX 970 with a newer NVIDIA "
                                                          "driver, one for CUDA 12.8 or newer; found: 12.4"),
    ((GT_730, ["3.5"], "11.4"), "code", "does not support your GT 730"),
    ((RTX_3060, ["8.6"], "13.0", LINUX, "2.31"), "system",
     "needs a newer Linux, with glibc 2.34 or newer; found: 2.31"),
    ((RTX_3060, ["8.6"], "13.0", LINUX, "2.36", "arm64"), "arm",
     "needs a Blackwell card or newer on this ARM PC"),
    (("NVIDIA GB200", ["10.0"], "13.5", LINUX, "2.31", "arm64"), "system",
     "needs a newer Linux, with glibc 2.34 or newer; found: 2.31"),
]


@pytest.mark.parametrize("machine, reason, sentence", CASES)
def test_where_cuda_cannot_run_every_part_says_so(pc, machine, reason, sentence):
    from localm.bugreport.diagnostics import collect_diagnostics
    det = pc(*machine)
    assert hwdetect.cuda_obstacle(det).reason == reason
    assert hwdetect.recommended_install_backend(det) == "vulkan"
    verdict, text = setup_spec.build_text("cuda", det)
    assert text == sentence and verdict in (runtime_choice.NEEDS, runtime_choice.OTHER)
    assert setup_spec.what_keeps_cuda_off() == f"cuda: {sentence}"
    menu = setup_spec.menu_text(setup_spec.backend_rows(det))
    assert re.search(r"vulkan +- .*\(recommended\)", menu) and sentence in menu
    report = collect_diagnostics()
    assert report["recommended_backend"] == "vulkan"
    assert report["nvidia_cuda_kept_off"].split()[0] == reason


@pytest.mark.parametrize("machine", [
    (RTX_3060, ["8.6"], "12.0"),
    (RTX_3060, ["8.6"], "13.0", LINUX, "2.35"),
    (["NVIDIA GeForce RTX 5070", "NVIDIA GeForce GTX 1080"], ["12.0", "6.1"], "13.0"),
    ("NVIDIA GeForce RTX 9999",),                          # nothing could be read
    ("NVIDIA GeForce RTX 6090", ["14.0"], "14.1"),         # a chip nobody listed
    (RTX_3060, ["8.6"], ""),                               # a driver line nobody can read
    (RTX_3060, ["8.6"], "new", LINUX, "2.39"),
    (RTX_3060, ["8.6"], "13.0", LINUX),                    # a Linux without glibc
    (RTX_3060, ["8.6"], "13.0", LINUX, "two"),
    ("NVIDIA GB200", ["10.0"], "13.5", LINUX, "2.35", "arm64"),
])
def test_what_runs_or_is_not_known_is_tried(pc, machine):
    det = pc(*machine)
    assert hwdetect.cuda_obstacle(det) is None
    assert hwdetect.recommended_install_backend(det) == "cuda"
    assert setup_spec.build_text("cuda", det) == ("best", "for NVIDIA cards, everything included")
    assert setup_spec.what_keeps_cuda_off() == ""


@pytest.mark.parametrize("arch, system, glibc", [("x64", WIN, ""), ("x64", LINUX, "2.39"), ("x64", LINUX, "2.35"),
                                                 ("x64", LINUX, "2.31"), ("arm64", LINUX, "2.39"),
                                                 ("arm64", LINUX, "2.31")])
def test_the_list_of_setup_and_its_questions_agree(pc, monkeypatch, arch, system, glibc):
    monkeypatch.setattr(sl, "_flush_stdin", lambda: None)
    for caps in ([], ["3.5"], ["5.2"], ["6.1"], ["7.0"], ["7.5"], ["8.6"], ["8.9"], ["9.0"], ["10.3"], ["12.0"],
                 ["12.0", "6.1"], ["8.9", "3.5"], ["14.0"]):
        for driver in ("", "11.7", "12.0", "12.2", "12.4", "12.8", "12.9", "13.0", "13.4", "13.5", "14.1"):
            det = pc(["NVIDIA card"], caps, driver, system, glibc, arch)
            asked = cuda._cuda_setup_dialogue(sl.nvidia_preflight(), True, det, explicit=False)[0]
            assert hwdetect.recommended_install_backend(det) == asked, (caps, driver)


def test_the_driver_is_read_from_the_banner_else_from_the_long_answer(monkeypatch):
    said = {(): "Driver Version: 552.22   CUDA Version: 12.4", ("-q",): "CUDA Version       : 13.0"}
    monkeypatch.setattr(hwdetect.sysprog, "find", lambda name: name)
    monkeypatch.setattr(hwdetect, "_run", lambda cmd: said[tuple(cmd[1:])])
    assert hwdetect._cuda_of_driver() == "12.4"
    said[()] = "Driver Version: 552.22"
    assert hwdetect._cuda_of_driver() == "13.0"
    said[("-q",)] = ""
    assert hwdetect._cuda_of_driver() == ""


def test_the_detection_reads_card_and_driver(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", WIN)
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: (names, True))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [])
    monkeypatch.setattr(hwdetect.shutil, "which", lambda name: None)
    monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: [])
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [(8, 6)])
    monkeypatch.setattr(hwdetect, "_cuda_of_driver", lambda: "12.4")
    names = "NVIDIA GeForce RTX 3060\n"
    det = hwdetect.detect()
    assert (det.cuda_caps, det.cuda_driver) == ([(8, 6)], "12.4")
    names = "AMD Radeon RX 9070 XT\n"
    det = hwdetect.detect()
    assert (det.cuda_caps, det.cuda_driver) == ([], "")


def test_where_no_build_has_code_no_driver_is_enough():
    nothing = cuda_fit.pick(WIN, "x64", [(3, 5)], (14, 1)).needs
    assert nothing == () and not cuda_fit.runs_with((14, 1), nothing) and not cuda_fit.runs_with(None, nothing)


def test_the_answer_needs_no_package():
    asked = ("import sys; sys.path.insert(0, sys.argv[1]); from localm import cuda_fit; "
             "print(cuda_fit.obstacle('win32', 'x64', [(8, 6)], '11.7').reason)")
    run = subprocess.run([sys.executable, "-I", "-S", "-c", asked, str(REPO)], capture_output=True,
                         text=True, timeout=60)
    assert run.stdout.strip() == "driver", run.stderr


def test_the_table_has_the_toolkits_of_the_pinned_files():
    table = cuda_fit.BUILDS
    assert {line: b[0] for line, b in table[WIN, "x64"].items()} == pins._CUDA_TOOLKIT["win"]
    assert table[LINUX, "x64"][cuda_fit.UPSTREAM][0] == pins._CUDA_TOOLKIT["ubuntu"]["cuda-12"]


# ------------------------------------------------------------------ nouveau

def test_a_card_on_nouveau_uses_vulkan_for_text_pictures_and_music(pc, capsys):
    det = pc([], system=LINUX, glibc="2.39", vendors=[], other_gpus=["NVIDIA GeForce GTX 1070"])
    assert hwdetect.recommended_install_backend(det) == "vulkan"
    assert sdcpp.route(det).backend == kobold.recommended_backend(det) == "vulkan"
    assert setup_spec.build_text("cuda", det)[1] == "needs NVIDIA's own driver instead of nouveau"
    hwdetect.main([])
    assert capsys.readouterr().out.strip() == "nvidia vulkan"


def test_without_any_card_everything_stays_on_the_processor(pc, capsys):
    det = pc([], system=LINUX, glibc="2.39", vendors=[])
    assert sdcpp.route(det).backend == kobold.recommended_backend(det) == "cpu"
    assert setup_spec.build_text("cuda", det)[1] == "needs an NVIDIA card"
    hwdetect.main([])
    assert capsys.readouterr().out.strip() == "none cpu"


# ------------------------------------------------------------------ after a new driver

def _judged(lib, det):
    return card_fit._runtime(lib, "vulkan", det, ["nvidia"], card_family.read_cards(lib), [])


def test_a_new_driver_that_lets_cuda_run_is_told_once_vulkan_was_installed_for_the_old_one(pc, tmp_path):
    old = pc(RTX_3060, ["8.6"], "11.7")
    card_family.note_cards(tmp_path, "vulkan", chosen=True)
    assert _judged(tmp_path, old)[1] == ""
    assert _judged(tmp_path, pc(RTX_3060, ["8.6"], "12.4")) == ("RTX 3060", card_fit.VULKAN, "", "cuda")


@pytest.mark.parametrize("before", [
    dict(labels=RTX_3060, caps=["8.6"], driver="13.0", system=LINUX, glibc="2.31"),
    dict(labels=[], system=LINUX, glibc="2.39", vendors=[], other_gpus=[RTX_3060])])
def test_a_newer_linux_or_nvidias_own_driver_is_told_once_too(pc, tmp_path, before):
    pc(**before)
    card_family.note_cards(tmp_path, "vulkan", chosen=True)
    after = pc(RTX_3060, ["8.6"], "13.0", LINUX, "2.39")
    assert _judged(tmp_path, after) == ("RTX 3060", card_fit.VULKAN, "", "cuda")


def test_an_installed_cuda_stays_first_in_the_list_of_setup(pc):
    det = pc(RTX_3060, ["8.6"], "11.7")
    rows = setup_spec.backend_rows(det, installed=Installed(backend="cuda"))
    assert next(r.key for r in rows if r.key) == "cuda"


@pytest.mark.parametrize("caps, driver", [(["8.6"], "12.4"), (["3.5"], "11.4")])
def test_who_took_vulkan_for_another_reason_hears_nothing(pc, tmp_path, caps, driver):
    pc(RTX_3060, caps, driver)
    card_family.note_cards(tmp_path, "vulkan", chosen=True)
    assert _judged(tmp_path, pc(RTX_3060, ["8.6"], "13.5"))[1] == ""


# ------------------------------------------------------------------ containers

@pytest.mark.parametrize("line, card, cap, starts, needs", [
    ("cuda-12", "RTX 4090", "8.9", ("12.0", "12.2", "13.4", ""), {"11.7": "12.0"}),
    ("cuda-12", "RTX 5090", "12.0", ("12.9", "13.0"), {"12.8": "12.9"}),
    ("cuda-13", "RTX 5090", "12.0", ("13.0", "13.4", "13.5"), {"12.9": "Use the cuda image", "12.4": "13.0"}),
    ("cuda-13", "RTX 4090", "8.9", ("13.0",), {"12.4": "Use the cuda image", "11.7": "13.0"}),
    ("cuda-12", "GTX 1080", "6.1", (), {"13.5": "No CUDA image supports this card"}),
    ("cuda-13", "a new card", "14.0", ("14.1",), {}),
    ("cuda-12", "a card without a number", "", ("12.4", ""), {"12.2": "12.4"}),
    ("cuda-13", "a card without a number", "", ("13.5", ""), {"13.0": "13.5"}),
])
def test_a_container_starts_exactly_where_its_file_runs(pc, monkeypatch, line, card, cap, starts, needs):
    monkeypatch.setattr(cuda, "staged_cuda_line", lambda target: line)
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", lambda: (True, ""))
    for driver in starts:
        pc(card, [cap] if cap else [], driver, LINUX, "2.39")
        assert cuda.check_staged_cuda_runtime(Path())[0], driver
    for driver, said in needs.items():
        pc(card, [cap] if cap else [], driver, LINUX, "2.39")
        ok, lines = cuda.check_staged_cuda_runtime(Path())
        assert not ok and said in " ".join(lines), (driver, lines)


def test_with_two_cards_a_container_names_none_that_would_run(pc, monkeypatch):
    monkeypatch.setattr(cuda, "staged_cuda_line", lambda target: "cuda-12")
    pc(["RTX 4090", "RTX 5090"], ["8.9", "12.0"], "12.4", LINUX, "2.39")
    ok, lines = cuda.check_staged_cuda_runtime(Path())
    assert not ok and "needs 12.9 or newer. " in lines[0]


def test_an_old_card_beside_a_new_one_does_not_keep_a_container_from_starting(pc, monkeypatch):
    monkeypatch.setattr(cuda, "staged_cuda_line", lambda target: "cuda-12")
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", lambda: (True, ""))
    pc(["RTX 4090", "GTX 1080"], ["8.9", "6.1"], "12.4", LINUX, "2.39")
    assert cuda.check_staged_cuda_runtime(Path())[0]


# ------------------------------------------------------------------ the page

def test_the_page_has_every_sentence_in_four_languages_without_a_command():
    static = REPO / "localm" / "plugins" / "gui" / "static"
    english = (static / "app" / "i18n-en.js").read_text(encoding="utf-8")
    for reason in ("nvidia-no-code", "nvidia-driver", "nvidia-old-linux", "nvidia-nouveau"):
        key = f"settings.runtime.reason.{reason}"
        assert f'"{key}": "{setup_spec.REASONS[reason]}"' in english
        texts = [json.loads((static / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))[key]
                 for lang in ("de", "es", "fr")]
        slots = set(re.findall(r"{\w+}", setup_spec.REASONS[reason]))
        for text in texts:
            assert set(re.findall(r"{\w+}", text)) == slots and "localm" not in text.lower()


gui_app = test_discover_route.gui_app


def test_the_page_gets_the_version_that_is_needed(gui_app, pc):
    pc(RTX_3060, ["8.6"], "11.7")
    with TestClient(gui_app[0]) as client:
        rows = client.get("/api/backend", headers=test_discover_route._hdr()).json()
    assert rows["recommended"] == "vulkan"
    assert [(b["reason"], b["needs"], b["found"]) for b in rows["builds"] if b["key"] == "cuda"] == [
        ("nvidia-driver", "12.0", "11.7")]
