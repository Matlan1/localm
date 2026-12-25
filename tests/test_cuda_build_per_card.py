# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which CUDA build an NVIDIA card gets, by its chip, the driver and the system: the build
must have code for every card of the PC and run with its driver. Offline, with invented
answers of nvidia-smi; that a card computes with its build is not shown here."""

from __future__ import annotations

import pytest

from localm import hwdetect, setup_llama as sl
from localm.setup_llama import card_family, cuda, pins, provision

VULKAN = "vulkan"
UPSTREAM = pins._CUDA_UPSTREAM


@pytest.fixture
def pc(monkeypatch):
    """``pc(system, driver, *caps)``: the NvidiaInfo of a PC with cards of these chips."""
    monkeypatch.setattr(cuda.platform, "libc_ver", lambda: ("glibc", "2.39"))

    def make(system, driver, *caps, arch="x64"):
        monkeypatch.setattr(sl, "_platform_key", lambda: system)
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
        info = sl.NvidiaInfo(present=True, gpu_name="Card", driver_version="1.0",
                             cuda_capability=driver, capabilities=list(caps),
                             compute_capability=cuda._newest_capability(list(caps)))
        monkeypatch.setattr(sl, "nvidia_preflight", lambda: info)
        return info
    return make


def _gets(info) -> str:
    backend, _, _ = sl._cuda_setup_dialogue(info, assume_yes=True)
    return info.cuda_line if backend == "cuda" else backend


@pytest.mark.parametrize("system, caps, driver, build, compiles", [
    # RTX 30 and 40: machine code, any driver of CUDA 12
    ("win32", ["8.6"], "12.0", "cuda-12", False), ("win32", ["8.9"], "12.3", "cuda-12", False),
    ("win32", ["8.9"], "13.5", "cuda-12", False), ("win32", ["8.9"], "11.8", VULKAN, False),
    ("linux", ["8.9"], "12.0", "cuda-12", False), ("linux", ["8.9"], "13.5", "cuda-12", False),
    # RTX 20 and GTX 16: compiled on Windows, machine code on Linux
    ("win32", ["7.5"], "12.4", "cuda-12", True), ("win32", ["7.5"], "12.3", VULKAN, True),
    ("linux", ["7.5"], "12.0", "cuda-12", False),
    # GTX 900, GTX 10, Volta
    ("win32", ["6.1"], "12.4", "cuda-12", True), ("win32", ["6.1"], "12.2", VULKAN, True),
    ("linux", ["5.2"], "12.8", UPSTREAM, True), ("linux", ["6.1"], "13.0", UPSTREAM, True),
    ("linux", ["7.0"], "12.8", UPSTREAM, True), ("linux", ["6.1"], "12.7", VULKAN, True),
    # RTX 50
    ("win32", ["12.0"], "12.8", "cuda-12", True), ("win32", ["12.0"], "12.9", "cuda-12", True),
    ("win32", ["12.0"], "13.0", "cuda-13", False), ("win32", ["12.0"], "13.5", "cuda-13", False),
    ("linux", ["12.0"], "12.8", UPSTREAM, False), ("linux", ["12.0"], "13.5", UPSTREAM, False),
    # Kepler: no build has code for it
    ("win32", ["3.5"], "11.4", VULKAN, False), ("linux", ["3.5"], "13.5", VULKAN, False),
    # several cards: one build for all of them
    ("win32", ["12.0", "6.1"], "13.0", "cuda-12", True),
    ("win32", ["8.9", "6.1"], "12.2", VULKAN, True),
    ("linux", ["8.9", "6.1"], "12.4", "cuda-12", False),   # no driver for both: the newest one
    ("linux", ["6.1", "8.9"], "12.2", VULKAN, True),
    ("win32", ["8.9", "3.5"], "12.4", "cuda-12", False),   # a card no build has code for
    ("linux", ["3.5", "8.9"], "13.0", "cuda-12", False),
    ("win32", ["3.5", "12.0"], "13.5", "cuda-13", False),
    ("win32", ["6.1", "8.9"], "12.4", "cuda-12", True),
    ("win32", ["7.5", "12.0"], "13.5", "cuda-13", True),   # ready code for the newest one
    ("win32", ["7.5", "12.0"], "13.4", "cuda-12", True),
    ("linux", ["8.9", "6.1"], "12.8", UPSTREAM, True),
    ("linux", ["8.9", "12.0"], "13.0", UPSTREAM, False),
])
def test_the_build_for_the_cards_and_the_driver(pc, system, caps, driver, build, compiles):
    info = pc(system, driver, *caps)
    assert _gets(info) == build
    assert bool(info.pick.compiles) is compiles


@pytest.mark.parametrize("system", ["win32", "linux"])
@pytest.mark.parametrize("caps", [[], ["N/A"]])
def test_a_card_that_cannot_be_read_keeps_the_12_line_and_its_driver_floor(pc, system, caps):
    assert _gets(pc(system, "12.4", *caps)) == "cuda-12"
    assert _gets(pc(system, "12.3", *caps)) == VULKAN
    assert _gets(pc(system, "", *caps)) == "cuda-12"


@pytest.mark.parametrize("cap, driver, build", [("12.1", "13.5", "cuda-13"), ("12.1", "13.4", VULKAN),
                                                ("9.0", "13.5", VULKAN)])
def test_arm_keeps_its_one_build(pc, cap, driver, build):
    assert _gets(pc("linux", driver, cap, arch="arm64")) == build


@pytest.mark.parametrize("cap, backend", [("6.1", VULKAN), ("N/A", "cuda")])
def test_an_update_tries_cuda_on_a_driver_too_old_only_for_a_chip_it_cannot_judge(pc, cap, backend):
    info = pc("win32", "12.2", cap)
    assert info.driver_ok is False
    assert sl._cuda_setup_dialogue(info, assume_yes=True, same_major_ok=True)[0] == backend


def test_what_is_said_when_no_build_runs(pc, capsys):
    def reason(info):
        return sl._cuda_setup_dialogue(info, assume_yes=True)[2]
    assert "supports CUDA 12.4, but" in reason(pc("linux", "12.4", "6.1"))
    assert "needs CUDA 12.8 or newer" in reason(pc("linux", "12.4", "6.1"))
    assert reason(pc("win32", "11.4", "3.5")) == "no CUDA build has code for this card"


@pytest.mark.parametrize("caps, driver, said", [(["6.1"], "12.8", True), (["8.9"], "12.8", False),
                                                (["12.0"], "12.8", False)])
def test_the_longer_first_start_is_said_only_for_a_card_without_ready_code(pc, capsys, caps,
                                                                            driver, said):
    assert _gets(pc("linux", driver, *caps)) != VULKAN
    assert ("first start with this card takes longer" in
            " ".join(capsys.readouterr().out.split())) is said


@pytest.mark.parametrize("libc, vulkan", [
    (("glibc", "2.31"), True), (("glibc", "2.33"), True), (("glibc", "2.34"), False),
    (("glibc", "2.35"), False), (("glibc", "2.38"), False),
    (("glibc", "2.41"), False), (("", ""), False), (("musl", "1.2"), False)])
def test_an_older_linux_gets_vulkan_before_anything_is_downloaded(pc, monkeypatch, libc, vulkan):
    info = pc("linux", "13.5", "8.9")
    monkeypatch.setattr(cuda.platform, "libc_ver", lambda: libc)
    backend, _, reason = sl._cuda_setup_dialogue(info, assume_yes=True)
    assert backend == (VULKAN if vulkan else "cuda")
    if vulkan:
        assert "glibc 2.34 or newer" in reason and reason.endswith(f"this one has {libc[1]}")


def test_windows_is_not_asked_for_its_glibc(pc, monkeypatch):
    info = pc("win32", "13.5", "8.9")
    monkeypatch.setattr(cuda.platform, "libc_ver", lambda: ("glibc", "2.0"))
    assert _gets(info) == "cuda-12"


# ------------------------------------------------- the files of upstream's Linux build

@pytest.mark.parametrize("listed", [True, False])
def test_upstreams_linux_build_comes_with_its_own_libraries(pc, monkeypatch, tmp_path, listed):
    pc("linux", "12.8", "6.1")
    monkeypatch.setattr(provision.sys, "platform", "linux")
    tag, toolkit = sl._PINNED_TAG, pins._CUDA_TOOLKIT["ubuntu"]["cuda-12"]
    names = [f"llama-{tag}-bin-ubuntu-cuda-{toolkit}-x64.tar.gz",
             f"cudart-llama-{tag}-bin-ubuntu-cuda-{toolkit}-x64.tar.gz"]
    repos, fetched = [], []

    def assets(tag, repo=None):
        repos.append(repo)
        return [{"name": n, "browser_download_url": f"https://github.com/x/{n}",
                 "digest": f"sha256:{sha}"} for n, sha in sl._PINNED_FALLBACK_SHA256.items()
                if listed]
    monkeypatch.setattr(sl, "_release_assets", assets)
    monkeypatch.setattr(sl, "_fetch_verified",
                        lambda url, target, sha, what: fetched.append((url.rsplit("/")[-1], sha)))
    monkeypatch.setattr(sl, "_fetch_and_place",
                        lambda url, target, sha: fetched.append((url.rsplit("/")[-1], sha)) or 3)
    monkeypatch.setattr(sl, "_fetch_cuda_runtime_libs", lambda *a: pytest.fail("PyPI was asked"))
    assert sl._provision_backend("cuda", tmp_path, None, True, UPSTREAM) == tag
    assert fetched == [(n, sl._PINNED_FALLBACK_SHA256[n]) for n in names]
    assert pins._CUDA_LINUX_REPO not in repos


def test_an_update_does_not_take_its_libraries_for_the_ones_from_pypi(tmp_path):
    from localm import updater_runtime
    root = pins.__file__.replace("\\", "/").rsplit("/localm/", 1)[0]
    (tmp_path / "libcublas.so.12").write_text("x", encoding="utf-8")
    marker = tmp_path / ".localm-backend"
    marker.write_text("cuda b1 for=cuda-12", encoding="utf-8")
    assert updater_runtime._cuda_state(tmp_path, root, root) is not None
    marker.write_text(f"cuda b1 for={UPSTREAM}", encoding="utf-8")
    assert updater_runtime._cuda_state(tmp_path, root, root) is None
    (tmp_path / "libcublas.so.12").unlink()
    marker.write_text("cuda b1 for=cuda-12", encoding="utf-8")      # Windows, ARM: no PyPI library
    assert updater_runtime._cuda_state(tmp_path, root, root) is None


# ------------------------------------------------- a card that was changed

@pytest.mark.parametrize("system, built, caps, driver, moved", [
    ("win32", "cuda-12", ["12.0"], "13.5", None),          # compiled by the driver, runs
    ("win32", "cuda-13", ["8.9"], "13.0", None),
    ("win32", "cuda-13", ["6.1"], "13.0", ("cuda-13", "cuda-12")),
    ("linux", "cuda-13", ["12.0"], "13.5", None),          # an install from before
    ("linux", "cuda-12", ["6.1"], "13.0", ("cuda-12", UPSTREAM)),
    ("linux", "cuda-12", ["12.0"], "12.8", ("cuda-12", UPSTREAM)),   # compiled, driver too old
    ("linux", UPSTREAM, ["8.9"], "12.2", None),
    ("win32", "cuda-13", ["8.9", "3.5"], "13.5", None),
])
def test_a_card_is_a_changed_one_only_when_the_build_does_not_run_on_it(
        pc, tmp_path, system, built, caps, driver, moved):
    pc(system, driver, *caps)
    (tmp_path / ".localm-backend").write_text(f"cuda b1 for={built}", encoding="utf-8")
    assert card_family.moved_card(tmp_path, "cuda") == moved


def test_cards_that_nvidia_smi_cannot_read_are_not_changed_ones(monkeypatch, tmp_path):
    """After a driver update and before the restart nvidia-smi prints this one sentence."""
    monkeypatch.setattr(sl, "_nvidia_smi", lambda *a: "Failed to initialize NVML: Driver/library "
                                                      "version mismatch\n")
    assert sl.nvidia_preflight().present
    for built in ("cuda-12", "cuda-13", UPSTREAM):
        (tmp_path / ".localm-backend").write_text(f"cuda b1 for={built}", encoding="utf-8")
        assert card_family.moved_card(tmp_path, "cuda") is None


def test_a_newer_toolkit_of_upstreams_linux_build_is_found_by_name(pc, monkeypatch):
    pc("linux", "13.5", "12.0")
    monkeypatch.setattr(sl, "_release_assets", lambda tag, repo=None: [
        {"name": n, "browser_download_url": f"https://github.com/x/{n}"} for n in (
            "cudart-llama-b9-bin-ubuntu-cuda-12.9-x64.tar.gz",
            "llama-b9-bin-ubuntu-cuda-12.9-arm64.tar.gz", "llama-b9-bin-ubuntu-cuda-12.9-x64.tar.gz")])
    url, _, _ = sl._resolve_backend_asset("cuda", UPSTREAM, "b9")
    assert url.endswith("/llama-b9-bin-ubuntu-cuda-12.9-x64.tar.gz")


# ------------------------------------------------- the container images

@pytest.mark.parametrize("cap, driver, images", [
    ("8.9", "12.4", {"cuda-12"}), ("12.0", "13.5", {"cuda-12", "cuda-13"}), ("6.1", "13.5", set())])
def test_a_container_image_is_judged_by_the_line_it_carries(pc, monkeypatch, tmp_path, cap, driver,
                                                           images):
    pc("linux", driver, cap)
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", lambda: (True, ""))
    for line in ("cuda-12", "cuda-13"):
        sl.record_staged_cuda(tmp_path, line)
        assert sl.check_staged_cuda_runtime(tmp_path)[0] is (line in images)


def test_every_build_of_the_table_has_a_file_to_install():
    for (system, _arch), builds in pins._CUDA_BUILDS.items():
        assert set(builds) <= set(sl._ASSET_MATCH[system]["cuda"])
        for toolkit, code, ptx in builds.values():
            assert cuda._ver_tuple(toolkit) and code and ptx


@pytest.mark.parametrize("system, driver, caps, told", [
    # before the table: a driver of CUDA 12.4, of 13.5 for an RTX 50
    ("win32", "12.3", ["8.9"], True), ("win32", "12.4", ["8.9"], False),
    ("linux", "12.3", ["7.5"], True), ("linux", "12.4", ["7.5"], False),
    ("win32", "13.4", ["12.0"], True), ("win32", "13.5", ["12.0"], False),
    ("win32", "12.8", ["12.0"], True), ("linux", "12.8", ["12.0"], True),
    # on Linux no card below 7.5, whatever its driver
    ("linux", "12.8", ["6.1"], True), ("linux", "13.5", ["6.1"], True), ("win32", "13.5", ["6.1"], False),
    # Vulkan is still what they get
    ("win32", "11.8", ["8.9"], False), ("win32", "12.3", ["6.1"], False), ("win32", "12.3", ["12.0"], False),
    ("linux", "12.7", ["6.1"], False), ("linux", "13.5", ["3.5"], False),
    # not known
    ("linux", "", ["6.1"], False), ("win32", "12.3", [], False),
    # several cards: the newest one decided
    ("win32", "13.4", ["12.0", "6.1"], True), ("linux", "12.4", ["8.9", "6.1"], False),
])
def test_who_had_to_take_vulkan_and_gets_cuda_now(pc, system, driver, caps, told):
    assert cuda.new_to_cuda(pc(system, driver, *caps)) == (["Card"] if told else [])


def test_no_cuda_is_promised_on_an_old_linux_or_without_nvidias_driver(pc, monkeypatch):
    info = pc("linux", "12.8", "6.1")
    assert cuda.new_to_cuda(info) == ["Card"]
    assert cuda.new_to_cuda(sl.NvidiaInfo()) == []
    monkeypatch.setattr(cuda.platform, "libc_ver", lambda: ("glibc", "2.35"))
    assert cuda.new_to_cuda(info) == ["Card"]
    monkeypatch.setattr(cuda.platform, "libc_ver", lambda: ("glibc", "2.33"))
    assert cuda.new_to_cuda(info) == []
