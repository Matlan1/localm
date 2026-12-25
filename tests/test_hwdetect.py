# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for localm.hwdetect: GPU-vendor detection and the install/runtime backend
selection policy. hwdetect drives which llama.cpp backend and which PyTorch wheel
the installers provision. Everything is mocked - no real GPU, subprocess, or
network - so the policy is pinned deterministically on any machine, including a
GPU-less CI box."""

import subprocess

import types

import pytest

from localm import hwdetect
from localm.hwdetect import Detection


@pytest.fixture(autouse=True)
def _x64_process(monkeypatch):
    """Every test here runs as an x64 process unless it says otherwise."""
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")


@pytest.fixture(autouse=True)
def _nvidia_smi_is_the_faked_one(monkeypatch):
    """The nvidia-smi a test sees is the one its ``shutil.which`` names."""
    real = hwdetect.sysprog.find
    monkeypatch.setattr(hwdetect.sysprog, "find", lambda name: (
        hwdetect.shutil.which(name) if name == "nvidia-smi" else real(name)))


# --------------------------- _run (never raises) ---------------------------

def test_run_returns_empty_on_missing_tool(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("no such tool")
    monkeypatch.setattr(subprocess, "run", boom)
    assert hwdetect._run(["nonexistent-tool"]) == ""


def test_run_returns_empty_on_timeout(monkeypatch):
    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=8)
    monkeypatch.setattr(subprocess, "run", boom)
    assert hwdetect._run(["slow"]) == ""


def test_run_combines_stdout_and_stderr(monkeypatch):
    class R:
        stdout = "out"
        stderr = "err"
        returncode = 0
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert hwdetect._run(["x"]) == "outerr"


def test_run_ok_is_false_on_missing_tool(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("no such tool")
    monkeypatch.setattr(subprocess, "run", boom)
    assert hwdetect._run_ok(["nonexistent-tool"]) == ("", False)


def test_run_ok_is_false_on_nonzero_exit(monkeypatch):
    """A tool that ran and FAILED did not answer the question either. Its output
    is still returned unchanged (long-standing behaviour detect() tolerates); only
    the flag records that it cannot be read as an answer."""
    class R:
        stdout = "some error text"
        stderr = ""
        returncode = 1
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert hwdetect._run_ok(["x"]) == ("some error text", False)


def test_run_ok_is_true_on_clean_exit_with_no_output(monkeypatch):
    """The load-bearing case: exit 0 with nothing to say IS an answer ("this box
    has no display adapters"), and must not read as a failed probe."""
    class R:
        stdout = ""
        stderr = ""
        returncode = 0
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    assert hwdetect._run_ok(["x"]) == ("", True)


# ------------- the three-state result: found / none / unknown -------------
#
# has_gpu is a BOOLEAN and cannot express "we could not ask": it is False both
# for a box with no GPU and for a box whose enumeration never ran. gpu_state is
# the discriminator, and these tests pin that those two inputs produce DIFFERENT
# values.

def test_probe_that_ran_and_found_nothing_is_none(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names",
                        lambda: ("microsoft basic display adapter", True))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    d = hwdetect.detect()
    assert d.vendors == []
    assert d.gpu_state == "none"
    assert d.probe_ok is True
    assert d.probe_error == ""


def test_probe_that_could_not_run_is_unknown_not_none(monkeypatch):
    """Same empty vendor list, opposite epistemic state."""
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("", False))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    d = hwdetect.detect()
    assert d.vendors == []
    assert d.gpu_state == "unknown"
    assert d.probe_ok is False
    assert d.probe_error, "a failed probe must record WHY, not just that it failed"
    # The recommendation stays conservative and has_gpu stays False: this makes
    # the state VISIBLE without turning a best-effort probe into a hard failure
    # or a positive claim.
    assert d.has_gpu is False
    assert d.recommended == "cpu"


def test_linux_probe_that_could_not_run_is_unknown(monkeypatch):
    """lspci is absent on plenty of minimal installs and containers, where
    "no display controllers" would be fabricated rather than measured."""
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: ("", False))
    monkeypatch.setattr(hwdetect.sysprog, "find", lambda name: None)
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    d = hwdetect.detect()
    assert d.gpu_state == "unknown"


def test_a_linux_box_without_lspci_names_lspci_and_its_package(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect.sysprog, "find", lambda name: None)
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    d = hwdetect.detect()
    assert d.gpu_state == "unknown"
    assert "lspci is not installed" in d.probe_error
    assert "pciutils" in d.probe_error


def test_a_linux_lspci_that_fails_is_named(monkeypatch, tmp_path):
    lspci = tmp_path / "lspci"
    lspci.write_text("#!/bin/sh\nexit 1\n")
    lspci.chmod(0o755)
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect.sysprog, "find",
                        lambda name: str(lspci) if name == "lspci" else None)
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    d = hwdetect.detect()
    assert d.gpu_state == "unknown"
    assert d.probe_error.startswith("lspci did not list the display adapters")


def test_a_windows_enumeration_that_did_not_answer_names_both_tools(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("", False))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    d = hwdetect.detect()
    assert "PowerShell" in d.probe_error and "wmic" in d.probe_error


def test_vendor_found_by_smi_stays_found_despite_a_failed_enumeration(monkeypatch):
    """A failed probe cannot RETRACT evidence another probe supplied: nvidia-smi
    on PATH is positive proof even when the adapter enumeration did not run.
    probe_ok stays factual (the enumeration really did fail); gpu_state resolves
    the two into the answer."""
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("", False))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.shutil, "which",
                        lambda n: "C:/w/nvidia-smi.exe" if n == "nvidia-smi" else None)
    d = hwdetect.detect()
    assert d.vendors == ["nvidia"]
    assert d.gpu_state == "found"
    assert d.probe_ok is False


def test_macos_uname_failure_is_unknown_not_intel(monkeypatch):
    """uname producing anything other than arm64 must not be read as
    source="macos intel" when uname did not run at all. On an Apple Silicon box
    that asserts the wrong architecture and costs the Metal recommendation."""
    monkeypatch.setattr(hwdetect.sys, "platform", "darwin")
    monkeypatch.setattr(hwdetect, "_run_ok", lambda cmd: ("", False))
    d = hwdetect.detect()
    assert d.gpu_state == "unknown"
    assert "intel" not in d.source
    assert d.recommended == "cpu"       # still conservative, just not mislabelled


def test_macos_intel_still_reports_none_when_uname_answered(monkeypatch):
    """The guard on the test above: a real Intel Mac is a genuine negative and
    must keep saying so."""
    monkeypatch.setattr(hwdetect.sys, "platform", "darwin")
    monkeypatch.setattr(hwdetect, "_run_ok", lambda cmd: ("x86_64\n", True))
    d = hwdetect.detect()
    assert d.gpu_state == "none"
    assert d.source == "macos intel"


# --------------------------- detect(): win32 ---------------------------

def _win(monkeypatch, names, which=lambda n: None):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: (names.lower(), True))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.shutil, "which", which)


# What Windows answers for each graphics adapter on the PCI bus: maker and chip, service, code, restart.
@pytest.fixture
def windows_says(monkeypatch):
    """Call it with Windows' answer and whether the question ran; ``.asked`` counts."""
    out = types.SimpleNamespace(asked=0)
    monkeypatch.setattr(hwdetect, "_card_states", {})

    def says(answer, ok=True):
        def run(cmd):
            out.asked += 1
            return answer + "\n", ok
        monkeypatch.setattr(hwdetect, "_run_ok", run)
    out.says = says
    return out


@pytest.mark.parametrize("answer, ok, chips, restart", [
    ("VEN_10DE&DEV_2786|BasicDisplay|0|False", True, ["nvidia:2786"], False),
    ("VEN_1002&DEV_7550||28|", True, ["amd:7550"], False),     # nothing drives it, no answer about a restart
    ("VEN_8086&DEV_4680|BasicDisplay|0|False\r\nVEN_10de&DEV_2786|basicdisplay|0|False", True,
     ["intel:4680", "nvidia:2786"], False),
    ("VEN_1002&DEV_7550|BasicDisplay|0|True", True, ["amd:7550"], True),   # the driver waits for a restart
    ("VEN_10DE&DEV_2786|nvlddmkm|14|False", True, ["nvidia:2786"], True),
    ("VEN_1002&DEV_7550|amduw23g-206916-769c9cb8|0|False", True, [], False),
    ("VEN_10DE&DEV_2786|nvlddmkm|0|True", True, [], False),    # an update of a driver that works
    ("VEN_10DE&DEV_2786|nvlddmkm|43|False", True, [], False),  # a card that failed, not one without a driver
    ("VEN_1414&DEV_5353|BasicDisplay|0|False", True, [], False),   # a virtual machine
    ("Get-CimInstance : VEN_10DE&DEV_2786 is not | recognised", True, [], False),
    ("", True, [], False), ("", False, [], False)])
def test_which_cards_windows_has_no_driver_for(windows_says, answer, ok, chips, restart):
    windows_says.says(answer, ok)
    assert hwdetect._win_driverless("x") == (chips, restart)


def test_an_answer_of_windows_is_kept_a_while_and_a_failed_question_is_not(windows_says, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(hwdetect.time, "monotonic", lambda: now[0])
    windows_says.says("", False)
    assert hwdetect._win_driverless("x")[0] == [] and hwdetect._win_driverless("x")[0] == []
    assert windows_says.asked == 2
    windows_says.says("VEN_10DE&DEV_2786|BasicDisplay|0|False")
    for _ in range(3):
        assert hwdetect._win_driverless("x")[0] == ["nvidia:2786"]
    assert windows_says.asked == 3
    windows_says.says("VEN_10DE&DEV_2786|BasicDisplay|0|True")
    assert hwdetect._win_driverless("another list")[1] is True and hwdetect._win_driverless("x")[1] is False
    now[0] += 61
    assert hwdetect._win_driverless("x")[1] is True


@pytest.mark.parametrize("names, chips, found, driverless, waits", [
    ("Microsoft Basic Display Adapter", ["nvidia:2786"], [], ["nvidia"], True),
    ("Intel(R) UHD Graphics 770\nMicrosoft Basic Display Adapter", ["nvidia:2786"], ["intel"], ["nvidia"], True),
    ("AMD Radeon 780M Graphics\nMicrosoft Basic Display Adapter", ["intel:e20b"], ["amd"], ["intel"], True),
    # beside a card that works: graphics inside the processor look the same as a second card
    ("NVIDIA GeForce RTX 4070\nMicrosoft Basic Display Adapter", ["amd:164e"], ["nvidia"], ["amd"], False),
    ("NVIDIA GeForce RTX 4070", [], ["nvidia"], [], False)])
def test_a_card_without_a_driver_is_there_and_not_found(monkeypatch, names, chips, found, driverless, waits):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: (names, True))
    monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [])
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: [])
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: (chips, True))
    d = hwdetect.detect()
    assert (d.vendors, d.driverless, d.driver_restart, d.driverless_chips) == (found, driverless, True, chips)
    assert hwdetect.waits_for_driver(d) is waits


RTX, RX, ARC = (0x10de, 0x2786), (0x1002, 0x7550), (0x8086, 0xe20b)


def _bus(root, *cards):
    """/sys/bus/pci/devices with *cards*, each ``(ids, driver)``, and a sound card without a driver."""
    for n, ((maker, chip), driver, *kind) in enumerate([*cards, ((0x10de, 0x22bc), None, 0x040300)]):
        device = root / f"0000:0{n + 1}:00.0"
        device.mkdir()
        for name, value in (("vendor", maker), ("device", chip), ("class", *(kind or [0x030000]))):
            (device / name).write_text(f"{value:#x}\n", encoding="ascii")
        (device / "uevent").write_text((f"DRIVER={driver}\n" if driver else "") + "PCI_CLASS=1\n", encoding="ascii")
    return root


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """Detection on a Linux PC whose PCI bus and lspci lines are made up."""
    def detect(lspci, *cards):
        bus, read = _bus(tmp_path, *cards), hwdetect._linux_cards
        monkeypatch.setattr(hwdetect, "_linux_cards", lambda: read(bus))
        monkeypatch.setattr(hwdetect.sys, "platform", "linux")
        monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: ("\n".join(
            f"0{n + 1}:00.0 VGA compatible controller: {line}" for n, line in enumerate(lspci)), True))
        monkeypatch.setattr(hwdetect, "_nvidia_smi_cards", lambda: [])
        monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
        monkeypatch.setattr(hwdetect, "_rocm_left_over", lambda *a: True)
        monkeypatch.setattr(hwdetect, "linux_rocm_state", lambda venv=None: ("absent", ""))
        monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: [])
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
        return hwdetect.detect()
    return detect


NV = "NVIDIA Corporation AD104 [GeForce RTX 4070]"
AMD = "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon RX 9070 XT]"
INTEL = "Intel Corporation Battlemage G21 [Arc B580]"


@pytest.mark.parametrize("lspci, cards, found, driverless", [
    ([NV], [(RTX, "nvidia")], ["nvidia"], []),
    ([NV], [(RTX, None)], [], ["nvidia"]), ([AMD], [(RX, None)], [], ["amd"]), ([INTEL], [(ARC, None)], [], ["intel"]),
    ([NV, AMD], [(RTX, None), (RX, "amdgpu")], ["amd"], ["nvidia"]),
    ([NV, NV], [(RTX, None), (RTX, "nvidia")], ["nvidia"], ["nvidia"]),
    ([NV], [(RTX, "vfio-pci")], ["nvidia"], []),          # given to a virtual machine
    ([NV], [], ["nvidia"], []),                           # Linux does not say
])
def test_a_linux_card_without_a_kernel_driver_is_there_and_not_found(linux, lspci, cards, found, driverless):
    d = linux(lspci, *cards)
    assert (d.vendors, d.driverless, d.driver_restart, d.other_gpus) == (found, driverless, False, [])
    assert hwdetect.waits_for_driver(d) is (not found)
    if driverless:
        assert "but Linux has no working driver for it. Install its driver" in hwdetect.driver_missing(d)


def test_a_device_linux_says_nothing_readable_about_is_left_out(tmp_path):
    bus = _bus(tmp_path, (RTX, None), (RX, None), (ARC, None))
    (bus / "0000:01:00.0/uevent").unlink()
    (bus / "0000:02:00.0/device").write_text("?", encoding="ascii")
    assert hwdetect._linux_cards(bus) == [("intel", "intel:e20b", "")]
    assert hwdetect._linux_cards(bus / "gone") == []


def test_a_card_on_nouveau_gets_vulkan_and_no_build_for_nvidias_driver(linux):
    from localm.media import managed_comfy_fresh
    from localm.media.koboldcpp import runtime as kobold
    from localm.media.sdcpp import runtime as sdcpp
    d = linux([NV], (RTX, "nouveau"))
    assert (d.vendors, d.driverless) == ([], []) and len(d.other_gpus) == 1 and "RTX 4070" in d.other_gpus[0]
    assert hwdetect.recommended_install_backend(d) == "vulkan"
    assert hwdetect.recommended_torch_variant("vulkan", d) == "none"
    assert managed_comfy_fresh.comfy_torch_spec(d).variant == "cpu"
    assert "cuda" not in (kobold.recommended_backend(d), sdcpp.route(d).backend)


def test_beside_a_card_that_works_nouveau_does_not_decide(linux):
    d = linux([NV, AMD], (RTX, "nouveau"), (RX, "amdgpu"))
    assert (d.vendors, hwdetect.recommended_install_backend(d)) == (["amd"], "vulkan")
    assert hwdetect.recommended_torch_variant("cuda", d) == "cuda"   # asked for by name


@pytest.mark.parametrize("backend, other, said", [
    ("vulkan", ["NVIDIA GeForce RTX 4070"], True), ("cpu", ["NVIDIA GeForce RTX 4070"], False),
    ("vulkan", ["Qualcomm Adreno X1-85 GPU"], False)])
def test_doctor_says_why_vulkan_computes_on_the_processor(monkeypatch, capsys, backend, other, said):
    import importlib
    doctor = importlib.import_module("localm.cli.doctor")
    monkeypatch.setattr(doctor, "_provisioned_backend_name", lambda find: backend)
    monkeypatch.setattr(doctor, "_probe_gpu_devices", lambda: {"loaded": True, "devices": [("CPU", 0)]})
    monkeypatch.setattr(hwdetect, "detect", lambda *a: hwdetect.Detection(other_gpus=other))
    doctor._check_gpu_verdict(None, True, False)
    out = " ".join(capsys.readouterr().out.split())
    assert "CPU mode only" in out and ("Linux' own driver nouveau. Install NVIDIA's driver" in out) is said


def test_what_is_said_about_a_card_without_a_driver(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    said = hwdetect.driver_missing
    assert said(hwdetect.Detection()) == ""
    assert said(hwdetect.Detection(driverless=["nvidia"])) == (
        "There is an NVIDIA card in this PC, but Windows has no working driver for it. Install its driver "
        "and start LocaLM again, then LocaLM can use the card.")
    assert said(hwdetect.Detection(driverless=["amd"], driver_restart=True)) == (
        "There is an AMD card in this PC, but Windows uses its driver only after a restart. Restart the "
        "PC, then LocaLM can use the card.")


def test_detect_win_nvidia(monkeypatch):
    _win(monkeypatch, "NVIDIA GeForce RTX 4090")
    d = hwdetect.detect()
    assert d.vendors == ["nvidia"]
    assert d.recommended == "vulkan"
    assert d.has_gpu is True
    assert d.source == "win32 video controllers"


def test_detect_win_amd_radeon(monkeypatch):
    _win(monkeypatch, "AMD Radeon RX 6800 XT")
    d = hwdetect.detect()
    assert d.vendors == ["amd"]
    assert d.recommended == "vulkan"


def test_detect_win_intel_arc(monkeypatch):
    _win(monkeypatch, "Intel(R) Arc(TM) A770 Graphics")
    assert hwdetect.detect().vendors == ["intel"]


def test_detect_win_intel_igpu_iris_xe(monkeypatch):
    # Integrated Intel GPUs (Iris Xe, UHD, "Intel Graphics" on Meteor/Lunar
    # Lake) never contain "arc" in their adapter name, so the arc-only match
    # missed them entirely - a real box would fall through to "cpu".
    _win(monkeypatch, "Intel(R) Iris(R) Xe Graphics")
    assert hwdetect.detect().vendors == ["intel"]


def test_detect_win_intel_igpu_uhd(monkeypatch):
    _win(monkeypatch, "Intel(R) UHD Graphics 770")
    assert hwdetect.detect().vendors == ["intel"]


def test_detect_win_no_gpu_is_cpu(monkeypatch):
    _win(monkeypatch, "Microsoft Basic Display Adapter")
    d = hwdetect.detect()
    assert d.vendors == []
    assert d.recommended == "cpu"
    assert d.has_gpu is False


def test_detect_win_vendor_priority_order(monkeypatch):
    # Names mention amd first, but the result is priority-ordered (nvidia, amd).
    _win(monkeypatch, "AMD Radeon RX 6800\nNVIDIA GeForce RTX 4090")
    assert hwdetect.detect().vendors == ["nvidia", "amd"]


def test_detect_win_nvidia_smi_on_path_counts(monkeypatch):
    # No GPU name, but nvidia-smi present -> nvidia detected.
    _win(monkeypatch, "", which=lambda n: "Z:/x/nvidia-smi.exe" if n == "nvidia-smi" else None)
    assert hwdetect.detect().vendors == ["nvidia"]


def test_detect_win_mixed_signal_sources(monkeypatch):
    # nvidia from the adapter NAME, amd from a TOOL (rocm-smi): two different
    # signal sources combine, priority-ordered.
    _win(monkeypatch, "NVIDIA GeForce RTX 4090",
         which=lambda n: "rocm-smi.exe" if n == "rocm-smi" else None)
    assert hwdetect.detect().vendors == ["nvidia", "amd"]


# --------------------------- detect(): darwin ---------------------------

def test_detect_macos_arm64_is_metal(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "darwin")
    monkeypatch.setattr(hwdetect, "_run_ok", lambda cmd: ("arm64\n", True))
    d = hwdetect.detect()
    assert d.vendors == ["apple"]
    assert d.recommended == "metal"


def test_detect_macos_intel_is_cpu(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "darwin")
    monkeypatch.setattr(hwdetect, "_run_ok", lambda cmd: ("x86_64\n", True))
    d = hwdetect.detect()
    assert d.vendors == []
    assert d.recommended == "cpu"


# --------------------------- detect(): linux ---------------------------

def test_detect_linux_nvidia_via_smi(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: ("", True))
    monkeypatch.setattr(hwdetect.shutil, "which",
                        lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None)
    # Pin /opt/rocm absent: the detector treats that dir as an AMD signal, and the
    # WSL/Linux test host may actually have it, which would add a spurious "amd".
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    d = hwdetect.detect()
    assert d.vendors == ["nvidia"]
    assert d.source == "lspci / driver tools"


def test_detect_linux_amd_via_rocminfo(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: ("", True))
    monkeypatch.setattr(hwdetect.shutil, "which",
                        lambda n: "/usr/bin/rocminfo" if n == "rocminfo" else None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)  # isolate the rocminfo signal
    assert hwdetect.detect().vendors == ["amd"]


def test_detect_linux_no_gpu_is_cpu(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_linux_gpu_names", lambda: ("", True))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    # Guard against a real /opt/rocm on the test host skewing the result.
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    d = hwdetect.detect()
    assert d.vendors == []
    assert d.recommended == "cpu"


def test_detect_linux_intel_igpu_without_arc_xe_dg2_substring(monkeypatch):
    # _linux_gpu_names() already filters to vga/3d-controller/display lines, so
    # any "intel" hit there is real GPU hardware - integrated Intel graphics
    # (e.g. Raptor Lake-P) reports a name with none of "arc"/"xe"/"dg2" in it,
    # and used to be invisible to vendor detection entirely.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(
        hwdetect, "_linux_gpu_names",
        lambda: ("00:02.0 vga compatible controller: intel corporation "
                  "raptor lake-p integrated graphics controller", True))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    assert hwdetect.detect().vendors == ["intel"]


def test_detect_never_raises_even_with_dead_probes(monkeypatch):
    # All probes return nothing/raise-internally; detect() must still yield a
    # valid Detection, never propagate.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_win_gpu_names", lambda: ("", True))
    monkeypatch.setattr(hwdetect, "_win_driverless", lambda listed: ([], False))
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    d = hwdetect.detect()
    assert isinstance(d, Detection)
    assert d.recommended in ("cpu", "vulkan")


# ------------------- recommended_install_backend (policy) -------------------

@pytest.mark.parametrize("vendors,plat,arch,expected", [
    (["apple"], "darwin", "arm64", "metal"),
    ([], "linux", "x64", "cpu"),
    ([], "win32", "x64", "cpu"),
])
def test_install_backend_early_return_branches(monkeypatch, vendors, plat, arch, expected):
    monkeypatch.setattr(hwdetect.sys, "platform", plat)
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
    assert hwdetect.recommended_install_backend(Detection(vendors=vendors)) == expected


def test_install_backend_win_nvidia_is_cuda(monkeypatch):
    # NVIDIA on Windows -> cuda: the release ships a self-contained cudart
    # bundle. The setup-llama driver preflight + load-test fall back to vulkan
    # if unsupported.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    d = Detection(vendors=["nvidia"], gpu_names="nvidia geforce rtx 4090")
    assert hwdetect.recommended_install_backend(d) == "cuda"


def test_install_backend_linux_nvidia_is_cuda(monkeypatch):
    # NVIDIA on Linux -> cuda: llama.cpp ships a self-contained cudart bundle on
    # Linux too, so setup-llama fetches the CUDA runtime libraries itself and no
    # system Toolkit is needed.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    d = Detection(vendors=["nvidia"], gpu_names="nvidia geforce rtx 4090")
    assert hwdetect.recommended_install_backend(d) == "cuda"


def test_install_backend_linux_nvidia_blackwell_is_cuda(monkeypatch):
    # Compute capability alone, not the platform, decides NVIDIA gets cuda.
    # recommended_install_backend does not branch on architecture itself (that is
    # NvidiaInfo.cuda_line's job), so this confirms a Blackwell-named/CC-bearing
    # card is not excluded by name-based reasoning.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    d = Detection(vendors=["nvidia"], gpu_names="nvidia rtx pro 4000 blackwell")
    assert hwdetect.recommended_install_backend(d) == "cuda"


def test_install_backend_win_amd_rx6000_is_rocm(monkeypatch):
    # gfx103X keeps the self-contained amd-rocm bundle EVEN when a system ROCm
    # toolkit is also present - it needs no toolkit at all, so it wins outright.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: True)
    d = Detection(vendors=["amd"], gpu_names="amd radeon rx 6800 xt")
    assert hwdetect.recommended_install_backend(d) == "amd-rocm"


@pytest.mark.parametrize("toolkit", [False, True])
@pytest.mark.parametrize("name", ["amd radeon rx 7900 xtx", "amd radeon rx 9070 xt"])
def test_install_backend_win_amd_rx7000_and_rx9000_is_rocm(monkeypatch, name, toolkit):
    # Every family with a self-contained amd-rocm build gets it, with or without
    # a system ROCm toolkit.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: toolkit)
    d = Detection(vendors=["amd"], gpu_names=name)
    assert hwdetect.recommended_install_backend(d) == "amd-rocm"


@pytest.mark.parametrize("name", [
    "", "amd radeon(tm) graphics", "amd radeon rx 580",
    "amd radeon rx 5700", "amd radeon vii", "amd instinct mi100",
])
def test_install_backend_win_amd_unsupported_family_without_rocm_is_vulkan(monkeypatch, name):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    assert hwdetect.recommended_install_backend(
        Detection(vendors=["amd"], gpu_names=name)) == "vulkan"


@pytest.mark.parametrize("name", ["", "amd radeon(tm) graphics", "amd radeon rx 5700"])
def test_install_backend_win_amd_unknown_name_with_rocm_is_hip(monkeypatch, name):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: True)
    assert hwdetect.recommended_install_backend(
        Detection(vendors=["amd"], gpu_names=name)) == "hip"


def test_install_backend_win_amd_order_must_be_exact(monkeypatch):
    # The amd-rocm case requires vendors == ["amd"] exactly. A mixed list that
    # includes nvidia resolves to cuda on Windows, NOT the AMD build.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    assert hwdetect.recommended_install_backend(
        Detection(vendors=["amd", "nvidia"], gpu_names="rx 6800")) == "cuda"


def test_install_backend_linux_amd_without_rocm_is_vulkan(monkeypatch):
    # No self-contained bundle exists for Linux AMD, and with no system ROCm
    # toolkit detected, hip genuinely cannot run here -> vulkan is correct.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    d = Detection(vendors=["amd"], gpu_names="amd radeon rx 6800")
    assert hwdetect.recommended_install_backend(d) == "vulkan"


def test_install_backend_linux_amd_with_rocm_is_hip(monkeypatch):
    # hip is a real downloadable binary on Linux too
    # (setup_llama._BACKEND_ASSETS), viable the moment a system ROCm it can load is
    # detected.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: True)
    monkeypatch.setattr(hwdetect.rocm_paths, "hip_libraries_load", lambda venv: True)
    d = Detection(vendors=["amd"], gpu_names="amd radeon rx 6800")
    assert hwdetect.recommended_install_backend(d) == "hip"


def test_install_backend_intel_windows_is_sycl(monkeypatch):
    # Windows sycl is self-contained (bundles the whole oneAPI/Level-Zero
    # runtime, only the GPU driver is needed) and real-hardware testing
    # confirmed it loads and generates, so it is the default here - the same
    # shape as the self-contained amd-rocm bundle.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    d = Detection(vendors=["intel"], gpu_names="intel(r) arc(tm) a770 graphics")
    assert hwdetect.recommended_install_backend(d) == "sycl"


def test_install_backend_intel_linux_is_vulkan_not_sycl(monkeypatch):
    # Linux sycl needs a separate system oneAPI install most users will not
    # have, so auto-picking it would routinely hit the fallback rather than
    # "just work" - the same reasoning that keeps AMD off hip without a
    # detected toolkit (_rocm_toolkit_present). sycl stays an explicit menu
    # pick (setup.sh/installer/gui.py) here. If this ever changes, it is a
    # deliberate policy decision, not a one-line accident - update this
    # test's name too.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    d = Detection(vendors=["intel"], gpu_names="intel(r) arc(tm) a770 graphics")
    assert hwdetect.recommended_install_backend(d) == "vulkan"


# ------------------------- _rocm_toolkit_present -------------------------

def test_rocm_toolkit_present_via_rocminfo(monkeypatch):
    monkeypatch.setattr(hwdetect.shutil, "which",
                        lambda n: "/usr/bin/rocminfo" if n == "rocminfo" else None)
    assert hwdetect._rocm_toolkit_present() is True


def test_rocm_toolkit_present_via_rocm_smi(monkeypatch):
    monkeypatch.setattr(hwdetect.shutil, "which",
                        lambda n: "/usr/bin/rocm-smi" if n == "rocm-smi" else None)
    assert hwdetect._rocm_toolkit_present() is True


def test_rocm_toolkit_present_via_opt_rocm_dir_linux_only(monkeypatch):
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: True)
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    assert hwdetect._rocm_toolkit_present() is True
    # The /opt/rocm check is Linux-only: confirm it is NOT consulted on Windows.
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    assert hwdetect._rocm_toolkit_present() is False


def test_rocm_toolkit_absent_is_false(monkeypatch):
    monkeypatch.setattr(hwdetect.shutil, "which", lambda n: None)
    monkeypatch.setattr(hwdetect.Path, "is_dir", lambda self: False)
    assert hwdetect._rocm_toolkit_present() is False


# ----------------------- recommended_torch_variant -----------------------

@pytest.mark.parametrize("backend,expected", [
    ("cuda", "cuda"),
    ("amd-rocm", "rocm"),
    ("rocm", "rocm"),
    ("hip", "rocm"),
    ("sycl", "xpu"),
    ("cpu", "none"),
])
def test_torch_variant_by_explicit_backend(backend, expected):
    # Explicit backend wins regardless of detected hardware (pass no GPU).
    assert hwdetect.recommended_torch_variant(backend, Detection(vendors=[])) == expected


def test_torch_variant_vulkan_routes_by_detected_gpu():
    assert hwdetect.recommended_torch_variant("vulkan", Detection(vendors=["nvidia"])) == "cuda"
    assert hwdetect.recommended_torch_variant("vulkan", Detection(vendors=["intel"])) == "xpu"
    assert hwdetect.recommended_torch_variant("vulkan", Detection(vendors=["amd"])) == "none"
    assert hwdetect.recommended_torch_variant("vulkan", Detection(vendors=[])) == "none"


def test_torch_variant_unknown_backend_routes_by_gpu():
    # "own"/empty/unknown are vendor-neutral too; never rocm on a neutral pick.
    assert hwdetect.recommended_torch_variant("", Detection(vendors=["nvidia"])) == "cuda"
    assert hwdetect.recommended_torch_variant("own", Detection(vendors=["amd"])) == "none"


# ------------------------- amd family helpers -------------------------

@pytest.mark.parametrize("name,fam", [
    ("amd radeon rx 9070", "gfx120x"),
    ("amd radeon rx 7900 xtx", "gfx110x"),
    ("amd radeon rx 6800 xt", "gfx103x"),
    ("amd radeon rx 6900 xt", "gfx103x"),
    ("amd radeon rx 5700", ""),
    ("amd radeon vii", ""),
    ("rx", ""),            # substring but no family digit
    ("rx 4", ""),          # undefined family
    ("some old card", ""),  # no rx token at all
    ("", ""),
])
def test_amd_gfx_family(name, fam):
    assert hwdetect.amd_gfx_family(name) == fam


# ------------------------- torch_pip_args (wheel source) -------------------

def test_torch_pip_args_cuda(monkeypatch):
    # Deterministic regardless of the test-running machine's own hardware.
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    args = hwdetect.torch_pip_args("cuda", Detection(vendors=["nvidia"]))
    assert "cu126" in args and args.startswith("torch torchvision")


def test_torch_pip_args_cuda_on_linux_brings_the_triton_kernels_for_linear_attention(monkeypatch):
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    args = hwdetect.torch_pip_args("cuda", Detection(vendors=["nvidia"]))
    assert args.split() == ["torch", "torchvision", "fla-core==0.6.0", "--torch-backend=cu126"]


@pytest.mark.parametrize("plat", ["win32", "darwin"])
def test_torch_pip_args_cuda_elsewhere_does_not(monkeypatch, plat):
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    monkeypatch.setattr(hwdetect.sys, "platform", plat)
    args = hwdetect.torch_pip_args("cuda", Detection(vendors=["nvidia"]))
    assert args.split() == ["torch", "torchvision", "--torch-backend=cu126"]


def test_torch_pip_args_only_cuda_brings_the_triton_kernels(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    for backend, det in (("cpu", Detection(vendors=[])), ("rocm", Detection(vendors=["amd"], gpu_names="rx 6800")),
                         ("sycl", Detection(vendors=["intel"]))):
        assert "fla-core" not in hwdetect.torch_pip_args(backend, det)


def test_the_setup_pin_of_fla_core_is_the_version_localm_offers_on_demand():
    from localm.model_manager.model_packages import ON_DEMAND
    assert hwdetect._FLA_CORE_LINUX_CUDA == f"fla-core=={ON_DEMAND['fla'].floor}"


def test_torch_pip_args_cpu_is_empty():
    assert hwdetect.torch_pip_args("cpu", Detection(vendors=[])) == ""


def test_torch_pip_args_rocm_linux(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    args = hwdetect.torch_pip_args("rocm", Detection(vendors=["amd"], gpu_names="rx 5700"))
    assert args == "torch torchvision --torch-backend=rocm7.2"
    args = hwdetect.torch_pip_args("rocm", Detection(vendors=["amd"], gpu_names="rx 6800"))
    assert "--index-url https://repo.amd.com/rocm/whl/gfx103X-all/" in args


def test_torch_pip_args_rocm_win_gfx103x_uses_bundled(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    args = hwdetect.torch_pip_args("amd-rocm", Detection(vendors=["amd"], gpu_names="rx 6800"))
    assert args == "-e .[gpu]"


def test_torch_pip_args_rocm_win_gfx110x_uses_amd_wheels(monkeypatch):
    """RX 7000/9000 resolve from their family's AMD index alone."""
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    args = hwdetect.torch_pip_args("amd-rocm", Detection(vendors=["amd"], gpu_names="rx 7900"))
    assert f"--index-url {hwdetect.amd_rocm_win_index('gfx110x')}" in args
    assert "--find-links" not in args
    assert "--torch-backend" not in args
    assert "--extra-index-url" not in args


def test_torch_pip_args_rocm_win_unknown_amd_is_empty(monkeypatch):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    args = hwdetect.torch_pip_args("amd-rocm", Detection(vendors=["amd"], gpu_names="some old card"))
    assert args == ""


# ------------------------------- main() CLI -------------------------------

def test_main_prints_vendor_and_backend(monkeypatch, capsys):
    # Pin Linux so the install-backend is deterministic; this asserts the OUTPUT
    # FORMAT "<vendor> <backend>", and NVIDIA is cuda on both platforms, so this
    # and the Windows path share one expectation. main() calls
    # recommended_install_backend(d), NOT d.recommended, so the "vulkan" passed
    # to Detection() below is the WRONG legacy value and main() must ignore it.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "detect",
                        lambda: Detection(vendors=["nvidia"], recommended="vulkan"))
    assert hwdetect.main([]) == 0
    assert capsys.readouterr().out.strip() == "nvidia cuda"


def test_main_no_gpu_prints_none_cpu(monkeypatch, capsys):
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(vendors=[], recommended="cpu"))
    hwdetect.main([])
    assert capsys.readouterr().out.strip() == "none cpu"


def test_main_torch_subcommand(monkeypatch, capsys):
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(vendors=["nvidia"]))
    hwdetect.main(["torch", "vulkan"])
    assert capsys.readouterr().out.strip() == "cuda"


def test_main_torch_args_subcommand(monkeypatch, capsys):
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(vendors=["nvidia"]))
    # Deterministic regardless of the test-running machine's own hardware.
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    hwdetect.main(["torch-args", "cuda"])
    assert "cu126" in capsys.readouterr().out


def test_main_torch_args_missing_backend_defaults_empty(monkeypatch, capsys):
    # "torch-args" with no backend -> backend="" -> vendor-neutral routing by GPU.
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(vendors=["nvidia"]))
    # Deterministic regardless of the test-running machine's own hardware.
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    hwdetect.main(["torch-args"])
    assert "cu126" in capsys.readouterr().out   # neutral + nvidia -> cuda wheels


def test_main_torch_missing_backend_defaults_empty(monkeypatch, capsys):
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(vendors=[]))
    hwdetect.main(["torch"])
    assert capsys.readouterr().out.strip() == "none"   # neutral + no gpu -> none


def test_main_unknown_subcommand_prints_vendor_line(monkeypatch, capsys):
    # An unrecognised first arg is not a subcommand: fall through to the default
    # "<vendor> <install-backend>" form, never an error.
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "detect",
                        lambda: Detection(vendors=["amd"], recommended="vulkan",
                                          gpu_names="rx 6800"))
    assert hwdetect.main(["wat"]) == 0
    assert capsys.readouterr().out.strip() == "amd vulkan"


def test_run_ok_does_not_start_a_program_that_is_not_installed(monkeypatch):
    """A probe whose program sysprog could not find did not run, and nothing is
    started under a bare name in its place."""
    started = []
    monkeypatch.setattr(hwdetect.subprocess, "run", lambda *a, **k: started.append(a))
    assert hwdetect._run_ok([None, "-m"]) == ("", False)
    assert started == []
