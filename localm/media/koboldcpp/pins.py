# SPDX-License-Identifier: AGPL-3.0-or-later
"""The KoboldCpp release localm installs for native music generation, and the
asset table used to find and verify it.

One release tag; every asset localm may install from it with its exact size and
sha256. The music backend talks to KoboldCpp over its HTTP API only, so a pin
bump needs the live generation check re-run, not a struct layout check.
"""

from __future__ import annotations

REPO = "LostRuins/koboldcpp"

TAG = "v1.127.1"

# What ``koboldcpp-launcher --version`` prints for this tag.
VERSION = "1.127.1"

_BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"

# (platform, build) -> (asset name, size in bytes, sha256). platform is
# "windows", "linux" or "macos-arm64". The "cuda" builds also carry the Vulkan
# and CPU backends; "nocuda" carries Vulkan and CPU; "metal" is the Apple
# Silicon build.
ASSETS: dict[tuple[str, str], tuple[str, int, str]] = {
    ("windows", "cuda"): (
        "koboldcpp.exe", 693114647,
        "afd5779f375cc2f8dc2b45506d16006596baf66e6e801fa7519e617fc9c61a5e"),
    ("windows", "nocuda"): (
        "koboldcpp-nocuda.exe", 91535700,
        "29485b8d5310a56e0c764e5ec493f8dc09a18e48f43559cb5876ba22e70e1cb8"),
    ("linux", "cuda"): (
        "koboldcpp-linux-x64", 702121640,
        "807e11312c58221bdd318ae90edf78476c791f0e95d7703759bae403adf0bf08"),
    ("linux", "nocuda"): (
        "koboldcpp-linux-x64-nocuda", 109509352,
        "19680f5ba85993259110408ade09d95bb9f191b1bcb372a7a2a3c02abf325e63"),
    ("macos-arm64", "metal"): (
        "koboldcpp-mac-arm64", 75527952,
        "66ef6d9cede102255de488bbf67fc4f785c3f2907cce7560476898abd69606f1"),
}


#: Lowest NVIDIA compute capability the CUDA build has code for, and the CUDA major version
#: it was made with; a driver of that one or a newer one runs it.
CUDA_MIN_CAPABILITY, CUDA_MAJOR = (5, 0), 12


def asset_url(name: str) -> str:
    """The download URL of release asset *name* at ``TAG``."""
    return _BASE_URL + name
