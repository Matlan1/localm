# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stable-diffusion.cpp build localm installs, and the asset table used to
find and verify it.

One upstream release tag, one commit, and the sha256 of every archive localm
may install from it. ``_binding.py`` binds the C structs of exactly this commit;
``_binding.verify_abi`` refuses a library whose ``sd_commit()`` differs.
"""

from __future__ import annotations

REPO = "leejet/stable-diffusion.cpp"

TAG = "master-1043-3be2378"

COMMIT = "3be23788fc0c9f35a2c24b1211caae11d4a54dbc"

_BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"

# (platform, backend) -> (asset name, sha256). platform is "windows", "linux"
# or "macos-arm64".
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "cpu"): (
        "sd-master-3be2378-bin-win-cpu-x64.zip",
        "10ef877a334c97d014e3e23b4bf6c9077f6b78ff9da3bb157664d2103cb1ae0f"),
    ("windows", "vulkan"): (
        "sd-master-3be2378-bin-win-vulkan-x64.zip",
        "a5e1fa679561a3bb99b114a8f4a41e67239da29173ff725391ecfa5772e869ee"),
    ("windows", "cuda"): (
        "sd-master-3be2378-bin-win-cuda12-x64.zip",
        "76da083337834ff9c383c5f80a49c8cf7485f8fa28d1fac1ef5ce057bbcb3e51"),
    ("windows", "rocm"): (
        "sd-master-3be2378-bin-win-rocm-10.1.0-x64.zip",
        "df5ce14e778784ab9f5302aab72bda49c3e4b512f15fea0ad5f32c616e5c5015"),
    ("linux", "cpu"): (
        "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64.zip",
        "01e1c773c1bc2a6276952f6dbd13294e58b7255c659b4a770086934c4e8fad3a"),
    ("linux", "vulkan"): (
        "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        "7608901016fb4a348bc5b75c46fc971085dadadf44e6f30daa97301844b1ce2e"),
    ("linux", "rocm"): (
        "sd-master-3be2378-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
        "0058c3547163d455c478ab593653908bfaadaf2d48e4224ad9669e9509b1c67d"),
    ("macos-arm64", "metal"): (
        "sd-master-3be2378-bin-Darwin-macOS-26.6.2-arm64.zip",
        "ec40c7b84d86333ea89a9a52745fce25c3081122f6207a4370f35b504df99252"),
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
KERNELS_VERIFIED_TAG = "master-1043-3be2378"

#: Lowest NVIDIA compute capability the CUDA archive runs on: it carries machine
#: code and PTX for sm_61, 70, 75, 80, 86, 89, 90, 100 and 120 (Pascal to
#: Blackwell), and PTX runs on any newer card.
CUDA_MIN_CAPABILITY = (6, 1)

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
