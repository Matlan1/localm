# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which builds setup and Settings call the right one, a running one or one for
other hardware, for each kind of machine: localm.runtime_choice.judge_builds, the
detection and recommendation it rests on, and the list localm.setup_spec words."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import pytest

from localm import hip_sdk, hwdetect, rocm_paths, runtime_choice, runtime_location, setup_spec
from localm.hwdetect import Detection
from localm.runtime_choice import BEST, RUNS

AMD_ARCHS = [a for fam in hwdetect.AMD_ROCM_FAMILIES.values() for a in fam.archs]


@pytest.fixture
def on(monkeypatch):
    """Call it with a platform (and an architecture) to stand on that system."""
    def _on(plat="win32", arch="x64"):
        monkeypatch.setattr(hwdetect.sys, "platform", plat)
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
        monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
        monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
        monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    _on()
    return _on


def machine(*labels, chips=(), rocm="", version="", **kw) -> Detection:
    """A Detection of the adapters named *labels*, as detect() would fill it."""
    vendors = [v for v in hwdetect.VENDORS if any(hwdetect.label_vendor(n) == v for n in labels)]
    return Detection(vendors=vendors, gpu_names="\n".join(labels).lower(), gpu_archs=list(chips),
                     gpu_labels=list(labels), rocm=rocm, rocm_version=version, **kw)


RX9070 = ("AMD Radeon RX 9070 XT",)
UNREAD = dict(probe_ok=False, probe_error="not answered")

# (system, machine) -> the rows as "backend verdict reason", in list order.
WIN, LINUX = ("win32", "x64"), ("linux", "x64")
MACHINES = {
    "RX 9070 XT": (WIN, machine(*RX9070, chips=["gfx1201"]), """
        amd-rocm best amd-build | hip runs hip-beside-amd-rocm | vulkan runs driver-only-beside
        cpu runs processor | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 9070 XT beside its processor's graphics": (
        WIN, machine("AMD Radeon Graphics", *RX9070, chips=["gfx1036", "gfx1201"]), """
        amd-rocm best amd-build | hip runs hip-beside-amd-rocm | vulkan runs driver-only-beside
        cpu runs processor | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 9070 XT, chip not read": (WIN, machine(*RX9070), """
        amd-rocm best amd-build | hip runs hip-beside-amd-rocm | vulkan runs driver-only-beside
        cpu runs processor | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 5700 XT": (WIN, machine("AMD Radeon RX 5700 XT", chips=["gfx1010"]), """
        hip best hip-downloads | vulkan runs driver-only-beside | cpu runs processor
        amd-rocm other amd-no-build | cuda other needs-nvidia | sycl other needs-intel"""),
    "Radeon 680M": (WIN, machine("AMD Radeon 680M Graphics", chips=["gfx1035"]), """
        hip best hip-downloads | vulkan runs driver-only-beside | cpu runs processor
        amd-rocm other amd-no-build | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 580": (WIN, machine("AMD Radeon RX 580"), """
        vulkan best driver-only | cpu runs processor | amd-rocm other amd-no-build
        hip other hip-no-support | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 640": (WIN, machine("AMD Radeon RX 640"), """
        vulkan best driver-only | cpu runs processor | amd-rocm other amd-no-build
        hip other hip-no-support | cuda other needs-nvidia | sycl other needs-intel"""),
    "AMD graphics without a model or chip": (WIN, machine("AMD Radeon Graphics"), """
        vulkan best driver-only | cpu runs processor | amd-rocm unknown amd-if-rx6000
        hip unknown amd-if-rx5000 | cuda other needs-nvidia | sycl other needs-intel"""),
    "RX 9070 XT beside Intel graphics": (
        WIN, machine(*RX9070, "Intel UHD Graphics 770", chips=["gfx1201"]), """
        amd-rocm best amd-build | hip runs hip-beside-amd-rocm | sycl runs intel-build
        vulkan runs driver-only-beside | cpu runs processor | cuda other needs-nvidia"""),
    "Intel Arc beside an AMD processor": (
        WIN, machine("AMD Radeon Graphics", "Intel Arc B580 Graphics", chips=["gfx1036"]), """
        vulkan best driver-only | hip runs hip-downloads | sycl runs intel-build
        cpu runs processor | amd-rocm other amd-no-build | cuda other needs-nvidia"""),
    "RTX 4070": (WIN, machine("NVIDIA GeForce RTX 4070"), """
        cuda best nvidia-build | vulkan runs driver-only-beside | cpu runs processor
        amd-rocm other needs-amd-rx6000 | hip other needs-amd | sycl other needs-intel"""),
    "Arc A770": (WIN, machine("Intel Arc A770 Graphics"), """
        sycl best intel-build | vulkan runs driver-only-beside | cpu runs processor
        amd-rocm other needs-amd-rx6000 | hip other needs-amd | cuda other needs-nvidia"""),
    "UHD 620": (WIN, machine("Intel UHD Graphics 620"), """
        vulkan best driver-only | cpu runs processor | amd-rocm other needs-amd-rx6000
        hip other needs-amd | cuda other needs-nvidia | sycl other intel-older"""),
    "UHD P630": (WIN, machine("Intel UHD Graphics P630"), """
        vulkan best driver-only | cpu runs processor | amd-rocm other needs-amd-rx6000
        hip other needs-amd | cuda other needs-nvidia | sycl other intel-older"""),
    "Snapdragon X": (("win32", "arm64"), Detection(other_gpus=["Qualcomm Adreno X1-85 GPU"]), """
        cpu best processor | vulkan unknown any-card | cuda other needs-nvidia"""),
    "no graphics card": (WIN, Detection(), """
        cpu best no-card | amd-rocm other needs-amd-rx6000 | hip other needs-amd
        cuda other needs-nvidia | sycl other needs-intel | vulkan other needs-card"""),
    "card not read": (WIN, Detection(**UNREAD), """
        vulkan best any-card | amd-rocm unknown for-amd-rx6000 | hip unknown for-amd
        cuda unknown for-nvidia | sycl unknown for-intel | cpu runs processor"""),
    "Linux, RX 7800 XT, ROCm 7": (
        LINUX, machine("AMD Radeon RX 7800 XT", chips=["gfx1101"], rocm="ready", version="7.2"), """
        hip best hip-installed-rocm | vulkan runs driver-only-beside-linux | cpu runs processor
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, RX 7800 XT, ROCm 6": (
        LINUX, machine("AMD Radeon RX 7800 XT", chips=["gfx1101"], rocm="old", version="6.4"), """
        vulkan best driver-only-linux | cpu runs processor | hip needs hip-needs-rocm
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, RX 7800 XT, no ROCm": (
        LINUX, machine("AMD Radeon RX 7800 XT", chips=["gfx1101"], rocm="absent"), """
        vulkan best driver-only-linux | cpu runs processor | hip needs hip-needs-rocm
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, RX 580, ROCm 7": (
        LINUX, machine("AMD Radeon RX 580", chips=["gfx803"], rocm="ready", version="7.2"), """
        vulkan best driver-only-linux | cpu runs processor | hip other hip-no-support
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, RX 580 beside a Ryzen 7000 chip, ROCm 7": (
        LINUX, Detection(vendors=["amd"], gpu_archs=["gfx803", "gfx1036"], rocm="ready",
                         gpu_labels=["AMD Radeon RX 580"], gpu_names="[amd/ati] radeon rx 580"), """
        vulkan best driver-only-linux | hip runs hip-installed-rocm | cpu runs processor
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, gfx1153, ROCm 7": (
        LINUX, machine("AMD Radeon Graphics", chips=["gfx1153"], rocm="ready"), """
        vulkan best driver-only-linux | cpu runs processor | hip other hip-no-support
        cuda other needs-nvidia | sycl other needs-intel"""),
    "WSL, AMD known by its ROCm 7 alone": (
        LINUX, Detection(vendors=["amd"], rocm="ready"), """
        hip best hip-installed-rocm | vulkan runs driver-only-beside-linux | cpu runs processor
        cuda other needs-nvidia | sycl other needs-intel"""),
    "Linux, RTX 4060 beside an AMD chip without a name": (
        LINUX, Detection(vendors=["nvidia", "amd"], gpu_archs=["gfx1036"], rocm="absent",
                         gpu_labels=["NVIDIA GeForce RTX 4060"]), """
        cuda best nvidia-build | vulkan runs driver-only-beside-linux | cpu runs processor
        hip needs hip-needs-rocm | sycl other needs-intel"""),
    "Linux, Arc A770": (LINUX, machine("Intel Arc A770"), """
        vulkan best driver-only-linux | cpu runs processor | sycl needs intel-needs-oneapi
        hip other needs-amd | cuda other needs-nvidia"""),
    "Linux, RTX 4070": (LINUX, machine("NVIDIA GeForce RTX 4070"), """
        cuda best nvidia-build | vulkan runs driver-only-beside-linux | cpu runs processor
        hip other needs-amd | sycl other needs-intel"""),
    "Linux on ARM, NVIDIA": (("linux", "arm64"), machine("NVIDIA GB10"), """
        cuda best nvidia-build | vulkan runs driver-only-beside-linux | cpu runs processor"""),
    "Linux on s390x": (("linux", "s390x"), Detection(), "cpu best no-card"),
    "Apple Silicon": (("darwin", "arm64"), Detection(vendors=["apple"]),
                      "metal best apple | cpu runs processor"),
    "Intel Mac": (("darwin", "x64"), Detection(), "cpu best processor"),
    "Mac, not read": (("darwin", "arm64"), Detection(**UNREAD),
                      "cpu best processor | metal unknown apple"),
}


def _expected(text: str) -> list:
    return [tuple(row.split()) for line in text.strip().splitlines() for row in line.split("|")]


@pytest.mark.parametrize("name", MACHINES)
def test_each_machine_gets_its_list(on, name):
    system, det, expected = MACHINES[name]
    on(*system)
    assert [(b.key, b.verdict, b.reason) for b in runtime_choice.judge_builds(det)] == _expected(expected)


@pytest.mark.parametrize("name", MACHINES)
def test_a_list_holds_every_build_once_with_one_recommendation(on, name):
    system, det, _ = MACHINES[name]
    on(*system)
    builds = runtime_choice.judge_builds(det)
    assert sorted(b.key for b in builds) == sorted(hwdetect.prebuilt_backends())
    assert [b.key for b in builds if b.verdict == BEST] == [hwdetect.recommended_install_backend(det)]


@pytest.mark.parametrize("plat", ["win32", "linux"])
@pytest.mark.parametrize("arch", [*AMD_ARCHS, "gfx803", "gfx900", "gfx1010", "gfx1012", "gfx1250"])
def test_the_amd_verdicts_say_what_the_builds_hold(on, plat, arch):
    on(plat)
    det = machine("AMD Radeon Graphics", chips=[arch], rocm="ready")
    rows = {b.key: b.verdict in (BEST, RUNS) for b in runtime_choice.judge_builds(det)}
    if plat == "win32":
        assert rows["amd-rocm"] == (hwdetect.amd_backend_for_chips([arch]) == "amd-rocm")
        assert rows["hip"] == (arch in hwdetect.hip_kernel_chips())
    else:
        assert rows["hip"] == (arch in hwdetect.hip_linux_chips())


def test_the_judgement_holds_codes_and_card_names_only(on):
    for system, det, _ in MACHINES.values():
        on(*system)
        for b in runtime_choice.judge_builds(det):
            assert re.fullmatch(r"[a-z0-9-]+", b.reason), b
            assert b.reason in setup_spec.REASONS
            assert set(b.params) <= {"found", "maker"}
            assert b.params.get("maker", "AMD") in ("AMD", "NVIDIA", "Intel", "Apple")
            assert b.card == "" or any(b.card in n for n in det.gpu_labels), b


def test_the_linux_hip_build_facts_name_the_release_it_installs():
    """A new _HIP_LINUX_TAG needs its Linux ROCm archive read again: unpack it, put
    localm.setup_llama.card_family.runtime_kernel_targets(<folder>) into
    hip_sdk.HIP_LINUX_CHIPS under the new tag, and compare the libraries
    libggml-hip.so links with rocm_paths.HIP_LINUX_LIBRARIES."""
    from localm.setup_llama import pins
    assert list(hip_sdk.HIP_LINUX_CHIPS) == [pins._HIP_LINUX_TAG]


# --------------------------------------------------------------------------- #
#  The detection behind it                                                     #
# --------------------------------------------------------------------------- #

LSPCI = ("03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] "
         "Navi 48 [Radeon RX 9070/9070 XT/9070 GRE] (rev c0)")


@pytest.mark.parametrize("line, label, card", [
    ("AMD Radeon RX 9070 XT", "AMD Radeon RX 9070 XT", "RX 9070 XT"),
    ("AMD Radeon(TM) 780M Graphics", "AMD Radeon 780M Graphics", "Radeon 780M"),
    ("AMD Radeon(TM) Graphics", "AMD Radeon Graphics", "Radeon Graphics"),
    ("Intel(R) UHD Graphics 770", "Intel UHD Graphics 770", "UHD Graphics 770"),
    ("Intel(R) Graphics", "Intel Graphics", "Intel Graphics"),
    ("NVIDIA GeForce RTX 4070", "NVIDIA GeForce RTX 4070", "RTX 4070"),
    ("Intel(R) Arc(TM) B580 Graphics", "Intel Arc B580 Graphics", "Arc B580"),
    (LSPCI, "AMD Radeon RX 9070/9070 XT/9070 GRE", "RX 9070/9070 XT/9070 GRE"),
    ("01:00.0 3D controller: NVIDIA Corporation AD104 [GeForce RTX 4070] (rev a1)",
     "NVIDIA GeForce RTX 4070", "RTX 4070"),
    ("0a:00.0 Display controller: Advanced Micro Devices, Inc. [AMD/ATI] Device 7550", "", ""),
    ('AMD Radeon %PATH% "x" & calc !y! ^', "AMD Radeon PATH x calc y", "Radeon PATH x calc y"),
])
def test_an_adapter_is_shown_by_its_name(line, label, card):
    assert hwdetect._adapter_label(line) == label
    assert runtime_choice.short_card(label) == card


def _smi(monkeypatch, tmp_path, body: str) -> list:
    """An nvidia-smi that runs the Python *body*; the processes it starts."""
    script = tmp_path / "smi.py"
    script.write_text(body, encoding="utf-8")
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.sysprog, "find", lambda n: n)
    real, started = subprocess.Popen, []
    monkeypatch.setattr(hwdetect.subprocess, "Popen", lambda cmd, **kw: started.append(
        real([sys.executable, "-I", str(script)], **kw)) or started[-1])
    return started


NO_DRIVER = ("print(\"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA "
             "driver.\"); raise SystemExit(9)")


@pytest.mark.parametrize("names, smi, vendors, best", [
    ("AMD Radeon RX 9070 XT", NO_DRIVER, ["amd"], "amd-rocm"),
    ("AMD Radeon RX 9070 XT", "print('No devices were found')", ["amd"], "amd-rocm"),
    ("Microsoft Basic Display Adapter", "print('GPU 0: NVIDIA GeForce RTX 4070 (UUID: GPU-1)')",
     ["nvidia"], "cuda"),
    ("Microsoft Basic Display Adapter", "print('some new wording')", ["nvidia"], "cuda"),
])
def test_an_nvidia_smi_counts_unless_it_says_there_is_no_card(on, monkeypatch, tmp_path, names,
                                                              smi, vendors, best):
    _smi(monkeypatch, tmp_path, smi)
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: (names, True))
    monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: [])
    det = hwdetect.detect()
    assert det.vendors == vendors
    assert hwdetect.recommended_install_backend(det) == best
    if "RTX" in smi:
        assert det.gpu_labels == ["NVIDIA GeForce RTX 4070"]


@pytest.mark.parametrize("said, label, card", [
    ("Tesla T4", "NVIDIA Tesla T4", "Tesla T4"),
    ("GRID T4-4Q", "NVIDIA GRID T4-4Q", "GRID T4-4Q"),
    ("NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-40GB", "A100-SXM4-40GB"),
])
def test_a_card_only_nvidia_smi_knows_keeps_its_name(on, monkeypatch, said, label, card):
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("", False))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [said])
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    det = hwdetect.detect()
    assert det.vendors == ["nvidia"] and det.gpu_labels == [label]
    text = _text(det)
    assert f"Your graphics card: {label}\n" in text and f"also runs on your {card}," in text


@pytest.mark.parametrize("name, other, first", [
    ("Qualcomm(R) Adreno(TM) X1-85 GPU", ["Qualcomm Adreno X1-85 GPU"],
     "cpu    - runs on the processor only"),
    ("Microsoft Basic Display Adapter", [], "cpu    - no graphics card found; runs on the processor"),
])
def test_a_graphics_chip_localm_has_no_build_for_is_not_called_missing(on, monkeypatch, name, other,
                                                                      first):
    on("win32", "arm64")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: (name, True))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [])
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    det = hwdetect.detect()
    assert det.other_gpus == other and hwdetect.recommended_install_backend(det) == "cpu"
    text = _text(det)
    assert f"[1] {first}   (recommended)" in text
    assert ("needs a graphics card" in text) is not bool(other)
    assert ("Your graphics card: Qualcomm Adreno X1-85 GPU" in text) is bool(other)


def test_an_amd_chip_without_a_name_is_not_mistaken_for_the_other_card(on):
    system, det, _ = MACHINES["Linux, RTX 4060 beside an AMD chip without a name"]
    on(*system)
    text = _text(det)
    assert "Your graphics cards: NVIDIA GeForce RTX 4060, AMD graphics chip\n" in text
    assert "hip    - runs on your AMD graphics chip once AMD's ROCm 7 or newer is installed" in text


@pytest.mark.parametrize("system, labels, chips, key, card", [
    (LINUX, ("Intel UHD Graphics 630", "Intel Arc A770"), [], "vulkan", "Arc A770"),
    (WIN, ("Intel UHD Graphics 770", "Intel Arc B580 Graphics"), [], "vulkan", "Arc B580"),
    (WIN, ("Intel Iris Xe Graphics", "Intel Arc Pro B60 Graphics"), [], "vulkan", "Arc Pro B60"),
    (WIN, ("AMD Radeon RX Vega 11 Graphics", "Radeon RX 580 Series"), [], "vulkan", "RX 580 Series"),
    (WIN, ("AMD Radeon RX Vega 11 Graphics", "Radeon RX 580 Series"), [], "amd-rocm", "RX 580 Series"),
    (WIN, ("AMD Radeon 780M Graphics", "AMD Radeon VII"), ["gfx1103"], "vulkan", "Radeon VII"),
    (WIN, ("AMD Radeon Graphics", "Radeon RX Vega 56"), [], "vulkan", "RX Vega 56"),
])
def test_a_card_is_named_before_the_graphics_in_the_processor(on, system, labels, chips, key, card):
    on(*system)
    builds = {b.key: b for b in runtime_choice.judge_builds(machine(*labels, chips=chips))}
    assert builds[key].card == card


@pytest.mark.parametrize("label", ["AMD Radeon 520", "AMD Radeon 530", "AMD Radeon 540X",
                                   "AMD Radeon 630", "AMD Radeon(TM) 530", "Radeon Pro WX 5100"])
def test_older_radeons_without_rx_have_no_rocm_build(on, label):
    det = machine("Intel UHD Graphics 620", label)
    verdicts = {b.key: b.verdict for b in runtime_choice.judge_builds(det)}
    assert verdicts["amd-rocm"] == verdicts["hip"] == runtime_choice.OTHER
    assert verdicts["vulkan"] == BEST


def test_an_nvidia_smi_that_hangs_counts_as_nvidia_within_its_limit(on, monkeypatch, tmp_path):
    started = _smi(monkeypatch, tmp_path, "import time; time.sleep(60)")
    monkeypatch.setattr(hwdetect, "_NVIDIA_SMI_LIMIT_S", 1)
    began = time.monotonic()
    assert hwdetect._nvidia_smi_cards() is None
    assert time.monotonic() - began < 30
    assert [p.poll() is not None for p in started] == [True], "it is ended, not left running"


def _linux(on, monkeypatch, lspci, chips=(), wsl=False):
    """detect() on a Linux machine with a ROCm installed and the *lspci* display lines."""
    on("linux")
    monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: (lspci, True))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [])
    monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: list(chips))
    monkeypatch.setattr(hwdetect, "linux_rocm_state", lambda venv=None: ("ready", "7.2"))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: "/x" if n == "rocminfo" else None)
    monkeypatch.setattr(hwdetect.Path, "exists", lambda self: wsl)
    return hwdetect.detect()


INTEL_LINE = "00:02.0 VGA compatible controller: Intel Corporation AlderLake-S GT1 [UHD Graphics 770]"
NVIDIA_LINE = "01:00.0 VGA compatible controller: NVIDIA Corporation AD104 [GeForce RTX 4070] (rev a1)"


@pytest.mark.parametrize("lspci, kw, vendors", [
    (NVIDIA_LINE, {}, ["nvidia"]),
    (INTEL_LINE, {}, ["intel"]),
    (NVIDIA_LINE, dict(chips=["gfx1201"]), ["nvidia", "amd"]),
    (INTEL_LINE, dict(wsl=True), ["amd", "intel"]),
    ("", {}, ["amd"]),
])
def test_a_rocm_left_from_an_earlier_card_is_no_amd_card(on, monkeypatch, lspci, kw, vendors):
    det = _linux(on, monkeypatch, lspci, **kw)
    assert det.vendors == vendors
    assert ("AMD graphics chip" in _text(det)) is ("amd" in vendors)


def test_a_processor_chip_with_rocm_code_does_not_stand_for_the_card_beside_it(on):
    system, det, _ = MACHINES["Linux, RX 580 beside a Ryzen 7000 chip, ROCm 7"]
    on(*system)
    assert "hip    - runs on your AMD graphics chip with the ROCm on this PC" in _text(det)
    assert "vulkan - runs on your RX 580 with" in _text(det)


@pytest.mark.parametrize("chip", ["gfx902", "gfx909", "gfx90c", "gfx1033", "gfx1036"])
def test_beside_an_arc_the_graphics_in_the_processor_are_not_the_card(on, chip):
    det = machine("AMD Radeon Graphics", "Intel Arc B580", chips=[chip])
    assert "[1] vulkan   - runs on your Arc B580 with just its normal driver" in _text(det)


@pytest.mark.parametrize("labels", [
    ("AMD Radeon R7 Graphics", "NVIDIA GeForce 840M"),
    ("Intel HD Graphics 3000", "AMD Radeon HD 7610M"),
])
def test_a_number_in_another_name_is_no_amd_family(on, labels):
    det = machine(*labels)
    assert hwdetect.amd_gfx_family(det.gpu_names) == ""
    verdicts = {b.key: b.verdict for b in runtime_choice.judge_builds(det)}
    assert verdicts["amd-rocm"] == verdicts["hip"] == runtime_choice.OTHER


def test_nvidia_smi_is_not_asked_when_an_adapter_name_says_nvidia(on, monkeypatch):
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("NVIDIA GeForce RTX 4070", True))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: pytest.fail("asked"))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    assert hwdetect.detect().vendors == ["nvidia"]


@pytest.mark.parametrize("name, older", [
    ("Intel(R) HD Graphics 530", True), ("Intel(R) UHD Graphics 630", True),
    ("Intel(R) Iris(R) Graphics 540", True), ("Intel(R) Iris(R) Plus Graphics", True), ("Intel(R) Iris(R) Xe Graphics", False),
    ("Intel(R) UHD Graphics 770", False), ("Intel(R) UHD Graphics", False),
    ("Intel(R) Arc(TM) B580 Graphics", False)])
def test_the_intel_generation_is_read_from_the_name(on, name, older):
    det = Detection(vendors=["intel"], gpu_names=name.lower())
    assert hwdetect.intel_sycl_covers(det) is not older
    assert hwdetect.recommended_install_backend(det) == ("vulkan" if older else "sycl")


def test_a_card_that_could_not_be_read_gets_no_gpu_pytorch(on):
    for plat in ("win32", "linux"):
        on(plat)
        det = Detection(**UNREAD)
        assert hwdetect.recommended_install_backend(det) == "vulkan"
        assert hwdetect.torch_pip_args("vulkan", det) == ""


def test_an_amd_card_beside_intel_graphics_gets_amds_pytorch(on):
    det = machine(*RX9070, "Intel UHD Graphics 770", chips=["gfx1201"])
    args = hwdetect.torch_pip_args(hwdetect.recommended_install_backend(det), det)
    assert "/gfx120X-all/" in args and "xpu" not in args


# --------------------------------------------------------------------------- #
#  ROCm on Linux                                                               #
# --------------------------------------------------------------------------- #

def test_rocm_state_tells_ready_old_and_absent(on, monkeypatch):
    on("linux")
    monkeypatch.setattr(rocm_paths, "installed_rocm_version", lambda: "6.4")
    monkeypatch.setattr(rocm_paths, "hip_libraries_load", lambda venv: False)
    assert hwdetect.linux_rocm_state() == ("absent", "")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: True)
    assert hwdetect.linux_rocm_state() == ("old", "6.4")
    asked = []
    monkeypatch.setattr(rocm_paths, "hip_libraries_load", lambda venv: asked.append(venv) or True)
    assert hwdetect.linux_rocm_state("a venv")[0] == "ready" and asked == ["a venv"]


@pytest.mark.parametrize("text, version", [("6.4.0-47\n", "6.4"), ("7.2.4", "7.2"), ("x", ""), ("", "")])
def test_the_installed_rocm_version_is_read_from_its_file(monkeypatch, tmp_path, text, version):
    (tmp_path / ".info").mkdir()
    (tmp_path / ".info" / "version").write_text(text, encoding="ascii")
    monkeypatch.setattr(rocm_paths, "OPT_ROCM", tmp_path)
    assert rocm_paths.installed_rocm_version() == version


def test_libraries_that_are_not_there_do_not_load(monkeypatch, tmp_path):
    monkeypatch.setattr(rocm_paths, "rocm_runtime_dirs", lambda venv=None: [tmp_path])
    monkeypatch.setattr(rocm_paths, "HIP_LINUX_LIBRARIES", ("libnot-there.so.7",))
    assert rocm_paths.hip_libraries_load() is False


def test_libraries_that_are_there_load(monkeypatch):
    there = {"win32": "kernel32.dll", "darwin": "libSystem.B.dylib"}.get(sys.platform, "libc.so.6")
    monkeypatch.setattr(rocm_paths, "rocm_runtime_dirs", lambda venv=None: [])
    monkeypatch.setattr(rocm_paths, "HIP_LINUX_LIBRARIES", (there,))
    assert rocm_paths.hip_libraries_load() is True
    monkeypatch.setattr(rocm_paths, "HIP_LINUX_LIBRARIES", (there, "libnot-there.so.7"))
    assert rocm_paths.hip_libraries_load() is False


def test_a_load_check_without_an_answer_does_not_say_no(monkeypatch):
    def late(*a, **k):
        raise subprocess.TimeoutExpired("x", 1)
    monkeypatch.setattr(rocm_paths.subprocess, "run", late)
    assert rocm_paths.hip_libraries_load() is True


def test_the_wheels_of_a_named_venv_are_found(monkeypatch, tmp_path):
    lib = tmp_path / ("Lib/site-packages/_rocm_sdk_core/bin" if sys.platform == "win32"
                      else "lib/python3.12/site-packages/_rocm_sdk_core/lib")
    lib.mkdir(parents=True)
    assert lib in rocm_paths.rocm_runtime_dirs(tmp_path)


def test_the_judgement_needs_no_installed_package():
    """The setup window and a fresh .venv have the standard library only."""
    code = ("import sys; sys.path.insert(0, sys.argv[1])\n"
            "from localm import hwdetect, runtime_location, setup_spec\n"
            "print(len(setup_spec.backend_rows(hwdetect.Detection(vendors=['amd'], rocm='old'),"
            " installed=runtime_location.installed_record())))")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-I", "-S", "-c", code, root], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and int(r.stdout) > 3, r.stderr


# --------------------------------------------------------------------------- #
#  The list as setup shows it                                                  #
# --------------------------------------------------------------------------- #

def _text(det, **kw) -> str:
    return setup_spec.menu_text(setup_spec.backend_rows(det, **kw))


def test_the_list_for_an_rx_9070_xt_word_for_word(on):
    assert _text(MACHINES["RX 9070 XT"][1]) == """
  Your graphics card: AMD Radeon RX 9070 XT

  Runs on this PC:
    [1] amd-rocm - the build for your RX 9070 XT, everything included   (recommended)
    [2] hip      - for AMD cards without an amd-rocm build, such as RX 5000; also runs on yours
    [3] vulkan   - also runs on your RX 9070 XT, with just its normal driver; try it if [1] has problems
    [4] cpu      - runs on the processor only

  For other hardware:
    [5] cuda     - needs an NVIDIA card
    [6] sycl     - needs Intel graphics

    [7] I will build or provide my own (skip the download)
"""


def test_the_list_for_a_card_that_was_not_read_recommends_nothing(on):
    text = _text(Detection(**UNREAD))
    assert text.startswith("\n  LocaLM could not read your graphics card. Pick the build that fits it:\n"
                           "    [1] vulkan   - uses your graphics card if its driver supports Vulkan")
    assert "recommended" not in text and "Runs on this PC" not in text


def test_an_old_rocm_is_named(on):
    on("linux")
    assert ("[3] hip    - runs on your RX 7800 XT once AMD's ROCm 7 or newer is installed; found: 6.4\n"
            in _text(MACHINES["Linux, RX 7800 XT, ROCm 6"][1]))


def test_the_processor_as_the_users_choice_comes_first_without_a_recommendation(on):
    lines = [ln for ln in _text(MACHINES["RX 9070 XT"][1], cpu_only=True).splitlines() if "[" in ln]
    assert lines[0] == "    [1] cpu      - your choice: runs on the processor only"
    assert lines[1].startswith("    [2] amd-rocm") and lines[1].endswith("(recommended)")
    assert "try it if [2] has problems" in lines[3]


def _entries(det, **kw) -> list:
    return [r for r in setup_spec.backend_rows(det, **kw) if r.key]


def _first(det, installed) -> tuple:
    row = _entries(det, installed=installed)[0]
    return row.key, row.mark


@pytest.mark.parametrize("name, installed, first", [
    # An installed build stays the first entry although the recommendation is another now.
    ("RX 640", ("vulkan", ""), ("vulkan", "(installed, recommended)")),
    ("RX 9070 XT beside Intel graphics", ("vulkan", ""), ("vulkan", "(installed)")),
    ("UHD 620", ("sycl", ""), ("sycl", "(installed)")),
    ("RX 9070 XT", ("amd-rocm", "gfx120x"), ("amd-rocm", "(installed, recommended)")),
    # A build of the user's own stays.
    ("RX 9070 XT", ("custom", ""), ("own-build", "(installed)")),
    ("card not read", ("custom", ""), ("own-build", "(installed)")),
    # A backend the user chose and did not get is offered again.
    ("RTX 4070", ("vulkan", "", "cuda"), ("cuda", "(your earlier choice, recommended)")),
    ("RX 9070 XT", ("vulkan", "", "hip"), ("hip", "(your earlier choice)")),
    ("RX 580", ("cpu", "", "vulkan"), ("vulkan", "(your earlier choice, recommended)")),
    ("card not read", ("cpu", "", "vulkan"), ("vulkan", "(your earlier choice)")),
    # A choice that does not run here as it is leaves the first place to the recommendation.
    ("UHD 620", ("vulkan", "", "sycl"), ("vulkan", "(installed, recommended)")),
    ("Linux, Arc A770", ("vulkan", "", "sycl"), ("vulkan", "(installed, recommended)")),
    # It cannot use a card, the card it was made for is gone, or nothing is installed.
    ("RX 9070 XT", ("cpu", ""), ("amd-rocm", "(recommended)")),
    ("card not read", ("cpu", ""), ("vulkan", "")),
    ("no graphics card", ("cpu", ""), ("cpu", "(installed, recommended)")),
    ("no graphics card", ("vulkan", ""), ("cpu", "(recommended)")),
    ("RX 9070 XT", ("vulkan", "", "cuda"), ("amd-rocm", "(recommended)")),
    ("RX 580", ("hip", ""), ("vulkan", "(recommended)")),
    ("RX 640", ("amd-rocm", "gfx103x"), ("vulkan", "(recommended)")),
    ("Linux, RX 7800 XT, ROCm 6", ("hip", ""), ("vulkan", "(recommended)")),
    ("RX 9070 XT", ("cuda", "cuda-12"), ("amd-rocm", "(recommended)")),
    ("RX 5700 XT", ("amd-rocm", "gfx120x"), ("hip", "(recommended)")),
    ("RX 9070 XT", ("", ""), ("amd-rocm", "(recommended)")),
])
def test_a_repeated_setup_offers_the_installed_build_first(on, name, installed, first):
    system, det, _ = MACHINES[name]
    on(*system)
    assert _first(det, installed) == first


def test_enter_never_takes_a_build_the_list_calls_unusable(on):
    for name, (system, det, _) in MACHINES.items():
        on(*system)
        builds = {b.key: b for b in runtime_choice.judge_builds(det)}
        for installed in builds:
            for choice in ("", *builds):
                first, _mark = _first(det, (installed, "", choice))
                assert builds[first].reason not in runtime_choice.CANNOT_RUN, (name, installed, choice)
                assert first != "cpu" or hwdetect.recommended_install_backend(det) == "cpu"


def test_enter_leaves_a_choice_recorded_that_it_does_not_take(on):
    """The first entry keeps the record of a choice that can run here later; an entry
    the user goes to and the wish for the processor do not, and a choice for other
    hardware is not kept."""
    system, det, _ = MACHINES["Linux, RX 7800 XT, no ROCm"]
    on(*system)
    kept = {r.key for r in _entries(det, installed=("vulkan", "", "hip")) if r.keep_choice}
    assert kept == {"vulkan"}
    for kw in (dict(installed=("vulkan", "", "cuda")), dict(installed=("vulkan", "")),
               dict(installed=("vulkan", "", "hip"), cpu_only=True)):
        assert not any(r.keep_choice for r in _entries(det, **kw)), kw
    on()
    for name, choice in (("RTX 4070", "amd-rocm"), ("RX 9070 XT", "cuda"), ("UHD 620", "sycl")):
        rows = _entries(MACHINES[name][1], installed=("vulkan", "", choice))
        assert not any(r.keep_choice for r in rows), (name, choice)


def test_a_build_of_the_users_own_is_listed_beside_the_processor_as_choice(on):
    rows = _entries(MACHINES["RX 9070 XT"][1], installed=("custom", ""), cpu_only=True)
    assert [(r.number, r.key) for r in rows[:3]] == [("1", "cpu"), ("2", "own-build"), ("3", "amd-rocm")]


def test_an_installed_build_is_not_said_to_be_for_other_hardware(on):
    rows = _entries(MACHINES["UHD 620"][1], installed=("sycl", ""))
    assert rows[0].text == ("the build you have now; officially for Intel graphics from the "
                            "11th generation on")
    assert "made for Intel graphics from the 11th generation on" in _text(MACHINES["UHD 620"][1])


def test_an_installed_build_that_cannot_run_keeps_its_mark(on):
    rows = setup_spec.backend_rows(MACHINES["RX 580"][1], installed=("hip", ""))
    assert [(r.key, r.mark) for r in rows if r.mark] == [("vulkan", "(recommended)"),
                                                         ("hip", "(installed)")]


@pytest.mark.parametrize("cards, chips, key, sentence", [
    (("AMD Radeon RX 5700 XT", "AMD Radeon 780M Graphics"), ["gfx1010", "gfx1103"], "amd-rocm",
     "the build for your Radeon 780M, everything included"),
    (("AMD Radeon RX 580", "AMD Radeon Graphics"), ["gfx1103"], "amd-rocm",
     "the build for your Radeon Graphics, everything included"),
    (("AMD Radeon RX 580", "AMD Radeon RX 570"), ["gfx1103"], "amd-rocm",
     "the build for your AMD graphics chip, everything included"),
    (("AMD Radeon Graphics", "AMD Radeon RX 9070 XT"), ["gfx1201", "gfx1036"], "amd-rocm",
     "the build for your RX 9070 XT, everything included"),
    (("AMD Radeon RX 580", "AMD Radeon RX 570"), [], "amd-rocm", "has no build for your RX 580"),
])
def test_of_two_amd_cards_the_one_the_build_is_for_is_named(on, cards, chips, key, sentence):
    assert setup_spec.build_text(key, machine(*cards, chips=chips))[1] == sentence


def test_an_update_keeps_the_installed_build_whatever_is_recommended_now(on, monkeypatch):
    from localm import setup_llama, updater
    for name, installed in (("RX 640", "amd-rocm"), ("RX 9070 XT beside Intel graphics", "vulkan")):
        det = MACHINES[name][1]
        monkeypatch.setattr(hwdetect, "detect", lambda det=det: det)
        monkeypatch.setattr(setup_llama, "installed_backend", lambda b=installed: b)
        assert hwdetect.recommended_install_backend() != installed
        assert updater._installed_backend() == installed


def test_the_installed_record_reads_the_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_location, "runtime_lib_dir", lambda: tmp_path)
    assert runtime_location.installed_record() == ("", "", "")
    marker = tmp_path / runtime_location.BACKEND_MARKER
    marker.write_text("amd-rocm b1415-cpu-b13614 for=gfx120x\n", encoding="utf-8")
    assert runtime_location.installed_record() == ("", "", ""), "no library, so nothing is installed"
    (tmp_path / runtime_location.LOADABLE_LIBS[0]).touch()
    assert runtime_location.installed_record() == ("amd-rocm", "gfx120x", "")
    marker.write_text("vulkan\n", encoding="utf-8")
    choice = tmp_path / runtime_location.CHOICE_MARKER
    for text, read in (('{"requested": "cuda", "reason": "x"}', "cuda"),
                       ('{"requested": "vulkan"}', ""), ("not json", ""), ("[1]", ""),
                       ('{"requested": 5}', "")):
        choice.write_text(text, encoding="utf-8")
        assert runtime_location.installed_record() == ("vulkan", "", read), text


def test_the_command_prints_the_list_and_writes_the_keys(on, monkeypatch, tmp_path, capsys):
    det = MACHINES["RX 9070 XT"][1]
    monkeypatch.setattr(hwdetect, "detect", lambda: det)
    monkeypatch.setattr(runtime_location, "installed_record", lambda: ("", ""))
    keys = tmp_path / "a folder" / "keys.txt"
    keys.parent.mkdir()
    assert setup_spec.main(["backend-menu", "--keys", str(keys)]) == 0
    assert capsys.readouterr().out == _text(det)
    assert keys.read_text(encoding="ascii") == "1 amd-rocm\n2 hip\n3 vulkan\n4 cpu\n5 cuda\n6 sycl\n7 own\n"
    assert setup_spec.main(["backend-menu", "cpu", "--keys", str(keys)]) == 0
    assert keys.read_text(encoding="ascii").startswith("1 cpu\n2 amd-rocm\n")
    monkeypatch.setattr(runtime_location, "installed_record", lambda: ("vulkan", "", "cpu"))
    assert setup_spec.main(["backend-menu", "--keys", str(keys)]) == 0
    assert keys.read_text(encoding="ascii").startswith("1 amd-rocm --keep-choice\n2 hip\n")
    for bad in (["backend-menu"], ["backend-menu", "vulkan", "--keys", "x"], ["backend-menu", "--keys"]):
        assert setup_spec.main(bad) == 2


# --------------------------------------------------------------------------- #
#  Refusals and warnings use the same reasons                                  #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name, chosen, said", [
    ("RX 580", "amd-rocm", "Heads up: amd-rocm has no build for your RX 580. This PC has: AMD Radeon RX 580."),
    ("RX 9070 XT", "cuda", "Heads up: cuda needs an NVIDIA card. This PC has: AMD Radeon RX 9070 XT."),
    ("RX 9070 XT", "hip", ""), ("RX 9070 XT", "vulkan", ""), ("no graphics card", "cuda", ""),
    ("card not read", "cuda", "")])
def test_a_build_for_other_hardware_is_flagged_once(on, monkeypatch, capsys, name, chosen, said):
    from localm import setup_llama as sl
    det = MACHINES[name][1]
    monkeypatch.setattr(hwdetect, "detect", lambda: det)
    sl._warn_off_profile(chosen)
    out = " ".join(capsys.readouterr().out.split())
    assert (said in out) if said else out == ""


def test_the_amd_rocm_refusal_names_the_card(on, monkeypatch):
    import click

    from localm.setup_llama import assets
    det = MACHINES["RX 580"][1]
    monkeypatch.setattr(hwdetect, "detect", lambda: det)
    monkeypatch.setattr(assets.sys, "platform", "win32")
    monkeypatch.setattr(assets, "_require_prebuilt", lambda *a: None)
    with pytest.raises(click.ClickException) as e:
        assets._resolve_amd_rocm_asset()
    assert e.value.message.startswith("amd-rocm has no build for your RX 580 (")
    assert "--backend vulkan" in e.value.message


# --------------------------------------------------------------- a card without its driver

@pytest.mark.parametrize("found, bare, best, reasons", [
    ([], ["nvidia"], "cpu", {"cuda": "needs-driver", "vulkan": "needs-driver", "cpu": "processor",
                             "sycl": "needs-intel"}),
    (["intel"], ["nvidia"], "sycl", {"cuda": "needs-driver", "vulkan": "driver-only-beside",
                                     "cpu": "processor"}),
    ([], [], "cpu", {"cuda": "needs-nvidia", "vulkan": "needs-card", "cpu": "no-card"})])
def test_a_card_without_its_driver_is_not_called_missing(monkeypatch, found, bare, best, reasons):
    from localm import setup_spec
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    names = ["Intel UHD Graphics 770"] if found else []
    det = hwdetect.Detection(vendors=found, gpu_names="\n".join(names).lower(), gpu_labels=names,
                             driverless=bare)
    builds = {b.key: b for b in runtime_choice.judge_builds(det)}
    assert {k: builds[k].reason for k in reasons} == reasons
    assert next(k for k, b in builds.items() if b.verdict == runtime_choice.BEST) == best
    assert ("needs-driver" in runtime_choice.CANNOT_RUN
            and (not bare or builds["cuda"].verdict == runtime_choice.OTHER))
    first = setup_spec.backend_rows(det)[0].text
    assert (first == hwdetect.driver_missing(det)) is bool(bare)
