# SPDX-License-Identifier: AGPL-3.0-or-later
"""The KoboldCpp release localm installs for native music generation, and the
asset table used to find and verify it.

One release tag; every asset localm may install from it with its exact size and
sha256. The music backend talks to KoboldCpp over its HTTP API only, so a pin
bump needs the live generation check re-run, not a struct layout check.
"""

from __future__ import annotations

REPO = "LostRuins/koboldcpp"

TAG = "v1.126.2"

# What ``koboldcpp-launcher --version`` prints for this tag.
VERSION = "1.126.2"

_BASE_URL = f"https://github.com/{REPO}/releases/download/{TAG}/"

# (platform, build) -> (asset name, size in bytes, sha256). platform is
# "windows", "linux" or "macos-arm64". The "cuda" builds also carry the Vulkan
# and CPU backends; "nocuda" carries Vulkan and CPU; "metal" is the Apple
# Silicon build.
ASSETS: dict[tuple[str, str], tuple[str, int, str]] = {
    ("windows", "cuda"): (
        "koboldcpp.exe", 660626255,
        "2307290b5dd7d8a2c37975344627a10af892393c8dcf9a565ebe49b3e4406847"),
    ("windows", "nocuda"): (
        "koboldcpp-nocuda.exe", 91750726,
        "6943814a54ffdbf7b28d9097882cce866bbca237c35598ba91881932bf2234ac"),
    ("linux", "cuda"): (
        "koboldcpp-linux-x64", 668218528,
        "13c5fc9bb3b389a1b6faf390a08c8c6eb7447e161b02b00161919dbfebdd654d"),
    ("linux", "nocuda"): (
        "koboldcpp-linux-x64-nocuda", 109352008,
        "cbb0007d7b96ae6dc030af947601cf30f3ac1128f1c08eea9f6f96e80b1ea269"),
    ("macos-arm64", "metal"): (
        "koboldcpp-mac-arm64", 71515536,
        "46fdb957b6fd4313c8c4286229814f6339d1d6e3cf76ab2c369bafea88560472"),
}


def asset_url(name: str) -> str:
    """The download URL of release asset *name* at ``TAG``."""
    return _BASE_URL + name
