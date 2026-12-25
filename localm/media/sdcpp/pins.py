# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stable-diffusion.cpp build localm installs, and the asset table used to
find and verify it.

One upstream release tag, one commit, and the sha256 of every archive localm
may install from it. ``_binding.py`` binds the C structs of exactly this commit;
``_binding.verify_abi`` refuses a library whose ``sd_commit()`` differs.
"""

from __future__ import annotations

REPO = "leejet/stable-diffusion.cpp"

TAG = "master-1300-43c763e"

COMMIT = "43c763e8e1ea88b6fa50a0fa32d420c58ae027ff"

_BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"

# (platform, backend) -> (asset name, sha256). platform is "windows", "linux"
# or "macos-arm64".
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "cpu"): (
        "sd-master-43c763e-bin-win-cpu-x64.zip",
        "ba1d9ba75db7fba989a3e30075b5e6e4dcfecf1f0317585ba68dac2cb82d050a"),
    ("windows", "vulkan"): (
        "sd-master-43c763e-bin-win-vulkan-x64.zip",
        "cf6b9b5a947d8f718fa1a1473ebadcc82658d300082cb5eceb071ca72f06d3a5"),
    ("windows", "cuda"): (
        "sd-master-43c763e-bin-win-cuda12-x64.zip",
        "c0449c418a16f41142dd1846a4511e32bb277765861b7ae6c56169893d6f478d"),
    ("windows", "rocm"): (
        "sd-master-43c763e-bin-win-rocm-10.1.0-x64.zip",
        "6181c40d4ac54c17634296aebb57941b7936ac099ee93dbcc34b0b1b7f0eb01c"),
    ("linux", "cpu"): (
        "sd-master-43c763e-bin-Linux-Ubuntu-24.04-x86_64.zip",
        "563bd9f8a4ee190fb132ae9b3db35e2690203b95af89be33671d952cdd7ac60e"),
    ("linux", "vulkan"): (
        "sd-master-43c763e-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        "ef01d5a1198d1a4cf838edfb9bf5eadf7d172887b363b750658b407f10f6b5c0"),
    ("linux", "rocm"): (
        "sd-master-43c763e-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
        "2e60aff0b3bf2620a2e52605258e912cda9db02639853540b2fafb65c9b0f75b"),
    ("macos-arm64", "metal"): (
        "sd-master-43c763e-bin-Darwin-macOS-26.7.3-arm64.zip",
        "17b1414e04cbf4de047200d71b1163440ac5cb8cb71a8537896975a23f0c680d"),
}

# Extra archives installed into the same directory as the main one.
EXTRA_ASSETS: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("windows", "cuda"): [(
        "cudart-sd-bin-win-cu12-x64.zip",
        "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d")],
}


#: The release tag whose archives the tables below were read from. A pin bump
#: that does not re-read them leaves this behind ``TAG``, and
#: ``tests/test_sdcpp_vendor_routing.py`` fails.
KERNELS_VERIFIED_TAG = "master-1300-43c763e"

#: Lowest NVIDIA compute capability the CUDA archive runs on: it carries machine
#: code and PTX for sm_61, 70, 75, 80, 86, 89, 90, 100 and 120 (Pascal to
#: Blackwell), and PTX runs on any newer card.
CUDA_MIN_CAPABILITY = (6, 1)

#: The CUDA major version the archive was made with; a driver of it or a newer one runs it.
CUDA_MAJOR = 12

#: The AMD GPU architectures the ROCm archive of each platform carries kernels
#: for (the gfx names in its ggml-hip device code).
ROCM_ARCHS: dict[str, tuple[str, ...]] = {
    "windows": (
        "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1033",
        "gfx1034", "gfx1035", "gfx1036", "gfx1100", "gfx1101", "gfx1102", "gfx1103",
        "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"),
    "linux": (
        "gfx900", "gfx906", "gfx908", "gfx90a", "gfx90c", "gfx942", "gfx950",
        "gfx1010", "gfx1011", "gfx1012", "gfx1030", "gfx1031", "gfx1032", "gfx1033",
        "gfx1034", "gfx1035", "gfx1036", "gfx1100", "gfx1101", "gfx1102", "gfx1103",
        "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"),
}

#: (platform, vendor) pairs upstream publishes no vendor build for. localm runs
#: the GPU on the Vulkan build there and says so.
UPSTREAM_GAPS: dict[tuple[str, str], str] = {
    ("linux", "nvidia"): "stable-diffusion.cpp publishes a CUDA build for Windows only",
    ("windows", "intel"): "stable-diffusion.cpp publishes no SYCL (Intel) build",
    ("linux", "intel"): "stable-diffusion.cpp publishes no SYCL (Intel) build",
}


def asset_url(name: str) -> str:
    """The download URL of release asset *name* at ``TAG``."""
    return _BASE_URL + name
