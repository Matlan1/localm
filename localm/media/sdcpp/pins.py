# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stable-diffusion.cpp build localm installs, and the asset table used to
find and verify it.

One upstream release tag, one commit, and the sha256 of every archive localm
may install from it. ``_binding.py`` binds the C structs of exactly this commit;
``_binding.verify_abi`` refuses a library whose ``sd_commit()`` differs.
"""

from __future__ import annotations

REPO = "leejet/stable-diffusion.cpp"

TAG = "master-1248-c48ce01"

COMMIT = "c48ce0100162b7ee95638844b5d21602b5f7f4fc"

_BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"

# (platform, backend) -> (asset name, sha256). platform is "windows", "linux"
# or "macos-arm64".
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "cpu"): (
        "sd-master-c48ce01-bin-win-cpu-x64.zip",
        "c9a7932dd6a893b05af6405b4f8636dcb3792c23a13f1c549eb46b7d4762b9a4"),
    ("windows", "vulkan"): (
        "sd-master-c48ce01-bin-win-vulkan-x64.zip",
        "88d535146a09ba4a3126d1104654169f96c97f5b17bf9771c1979b6dde8bb3b6"),
    ("windows", "cuda"): (
        "sd-master-c48ce01-bin-win-cuda12-x64.zip",
        "67370b8a2b784de229973e43e4409afd08329ad57927781206512078ab3936b4"),
    ("windows", "rocm"): (
        "sd-master-c48ce01-bin-win-rocm-10.1.0-x64.zip",
        "cf81956e916ec808bcf8c2e65eb3136ba0ddff4b5f0fdcf8df1403b045858be3"),
    ("linux", "cpu"): (
        "sd-master-c48ce01-bin-Linux-Ubuntu-24.04-x86_64.zip",
        "2f084605235aab18d62df206c6edeaa113d7c3029f6643cf6594dae3ec113fc8"),
    ("linux", "vulkan"): (
        "sd-master-c48ce01-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        "1941732181fdeef66f864571ccbb2959dccc5eb9099307fba202a01e906bc79f"),
    ("linux", "rocm"): (
        "sd-master-c48ce01-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
        "00a254f6ce2391a97f6f31ec0bf3399e3e40c790ea10cd0580aae44853f80f75"),
    ("macos-arm64", "metal"): (
        "sd-master-c48ce01-bin-Darwin-macOS-26.7.3-arm64.zip",
        "433e0b33288585e8db454cf8800b99713cc50ce34ced434c72a74e81e8070e55"),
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
KERNELS_VERIFIED_TAG = "master-1248-c48ce01"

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
