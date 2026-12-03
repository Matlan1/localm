# SPDX-License-Identifier: AGPL-3.0-or-later
"""The llama.cpp builds ``localm setup-llama`` installs, and the asset tables used to
find and verify them.

scripts/bump_llama_pin.py, scripts/bump_rocm_pin.py, scripts/check_llama_pin.py,
scripts/check_llama_rocm_pin.py and scripts/check_mtp_arch_allowlist.py read and
rewrite these constants as text, so each keeps its one-assignment shape.
"""

from __future__ import annotations

import re

from localm.hwdetect import AMD_ROCM_FAMILIES

# Self-contained AMD build: lemonade-sdk llama.cpp ROCm build for gfx103X
# (RDNA2), Windows-only. Bundles its own ROCm runtime, so AMD RX 6000 users need
# no separate HIP SDK. See rocm-canary-forge/windows-native for the provenance.
DEFAULT_URL = (
    "https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/"
    "b1384/llama-b1384-windows-rocm-gfx103X-x64.zip"
)


# sha256 of the DEFAULT_URL asset, used when the release lookup is unavailable.
# Named rather than repeated inline so the URL and its pin cannot drift apart.
DEFAULT_URL_SHA256 = (
    "4c76e7ad6d7ba09467195c2a1b1577eb8390bef22ae5d881f83af4370b1ddc09"
)


# The lemonade-sdk release tag DEFAULT_URL points at. The struct layouts it
# carries are bound by inference/backends/llamacpp/_structs.py and _abi.py,
# which bind every layout from lemonade b1288 on, so an already-provisioned
# runtime keeps working. (b1xxx here are lemonade-sdk tags, NOT ggml-org ones -
# the two schemes collide; see inference/backends/llamacpp/_structs.py.)
_ROCM_TAG = "b1384"


# The upstream llama.cpp release built from the SAME commit as _ROCM_TAG. Its
# Windows CPU archive supplies the SIMD (AVX2/AVX-512) ggml-cpu variants the
# amd-rocm build lacks: that build compiles its CPU backend with every x86
# instruction-set option off. The variant binds to that build's ggml-base, so
# this must name the upstream release of _ROCM_TAG's commit. See
# localm/setup_llama/rocm_cpu.py.
_ROCM_CPU_TAG = "b12617"
_ROCM_CPU_ASSET = f"llama-{_ROCM_CPU_TAG}-bin-win-cpu-x64.zip"

# The amd-rocm build identity recorded in the runtime marker once the SIMD CPU
# backend is installed over it. Path-segment safe (see versions._TAG_SAFE_RE).
_ROCM_BUILD = f"{_ROCM_TAG}-cpu-{_ROCM_CPU_TAG}"


# Maps hwdetect.amd_family()'s return value to the lemonade-sdk asset name
# fragment for the self-contained amd-rocm build of that family, built from
# hwdetect.AMD_ROCM_FAMILIES. An unrecognised card has no entry: setup-llama
# refuses amd-rocm for it and names the backends that run on it.
_AMD_ROCM_ASSET_TAG = {fam: v.tag for fam, v in AMD_ROCM_FAMILIES.items()}


# Upstream llama.cpp prebuilts (ggml-org/llama.cpp).
_UPSTREAM_REPO = "ggml-org/llama.cpp"


# THE BUILD localm INSTALLS. One constant, decided here, never computed while a
# user is running setup.
#
# Resolving upstream's newest release with uploaded assets at RUNTIME would let
# a third party's publish break every fresh and updating install with no localm
# change at all, so the tag is a constant instead.
#
# "CONFIRMED" here means the build was downloaded, loaded through localm's real
# loader, and made to GENERATE TOKENS with a real model - not merely that it
# loads. scripts/confirm_llama_runtime.py is that check, and the per-backend
# record of what each pin rests on is _PIN_CONFIRMATION below.
#
# ONE CONSTANT, NOT ONE PER BACKEND: upstream ships ONE llama.dll for every
# backend of a given tag (the backend lives in the separate ggml-* plugin
# libraries), so the struct layout this gate cares about cannot differ between
# them, and the confirm script re-checks that byte-identity at each new pin.
# GENERATION is the part that IS backend-specific, which is what
# _PIN_CONFIRMATION records.
#
# STAYING CLOSE TO UPSTREAM IS PART OF THE REQUIREMENT: a pin nobody advances
# fails a user as surely as tracking latest does. scripts/check_llama_pin.py
# reports how far behind this constant has fallen, and `--tag latest` is the
# escape hatch for a user who needs an upstream fix today.
_PINNED_TAG = "b12939"


# WHAT THE PIN RESTS ON, PER BACKEND. Not a boolean and not a single "confirmed"
# flag: a confirmation job that is green because it SILENTLY SKIPPED the backends
# it could not test would carry the word "confirmed" without the evidence.
#
# The asymmetry is hardware: a GitHub runner has no
# GPU, so CI can honestly generate on cpu only. vulkan and hip are confirmed on
# the maintainer's box. cuda, sycl and metal need hardware nobody here has.
#
# What every entry DOES rest on, including the untested ones, is the byte-
# identity above: the ABI/struct compatibility that broke in the incident this
# pin exists to prevent is carried by one shared llama library, so confirming it
# once confirms it for all of them. What an untested entry does NOT rest on is
# any evidence that THAT backend's ggml plugin produces tokens on that hardware.
# Say which of the two you have; never round the second up to the first.
_PIN_CONFIRMATION = {
    "cpu": "load + generate, measured (Windows x64; devices: CPU only, which is "
           "also the control proving the GPU column below is not vacuous)",
    "vulkan": "load + generate, measured (Windows x64, AMD RX 9070 XT / gfx1201; "
              "the runtime registered a Vulkan0 GPU device)",
    # TO CONFIRM cuda: on NVIDIA hardware, run
    #     python scripts/confirm_llama_runtime.py --tag <_PINNED_TAG> --backend cuda --receipt <file>.json
    # and on a PASS, change this entry to the same "load + generate, measured
    # (<platform>, <card>)" shape as "cpu"/"vulkan" above, citing the receipt.
    # Maintainer-run, occasional cadence.
    "cuda": "ABI only (shared llama library); generation NOT measured - no NVIDIA hardware",
    "sycl": "ABI only (shared llama library); generation NOT measured - no Intel GPU",
    "hip": "load + generate, measured (Windows x64, AMD RX 9070 XT / gfx1201; the "
           "runtime registered a ROCm0 GPU device, with AMD's ROCm libraries added by "
           "setup)",
    "metal": "ABI only (shared llama library); generation NOT measured - no Apple Silicon",
    # Not an upstream tag at all: the lemonade-sdk build, pinned separately by
    # _ROCM_TAG, so this table's subject (_PINNED_TAG) does not describe it.
    "amd-rocm": "out of scope for _PINNED_TAG - pinned separately as _ROCM_TAG, "
                "whose generation was NOT measured by this pin's confirmation",
}


# Stored in the `llama_runtime_pin` config key to mean "track upstream's newest
# release", the opt-in to bleeding edge. A SENTINEL rather than an empty value
# because empty now means the shipped pin, which is the safe default; a user who
# wants upstream's newest has to say so, and it stays visible in their config.
#
# Kept OUT of pinned_tag()'s return value. Every existing caller of that
# function treats what it returns as an exact release tag and interpolates
# it into a URL path segment, so letting the sentinel through would produce a
# confident request for a release literally named "latest". tracks_latest() is
# the second accessor instead, and _tag_for() is the only place that consults
# both.
_TRACK_LATEST = "latest"


# The documented word for "go back to the build localm ships and confirmed".
# Distinct from `--tag latest`: those are two different destinations, so each
# has its own word.
_TRACK_DEFAULT = "default"


# Linux x64 CUDA builds come from this third-party repo, which uses upstream's
# bNNNNN tags and asset-name convention. Linux ARM64 CUDA builds come from
# upstream's own release.
_CUDA_LINUX_REPO = "hybridgroup/llama-cpp-builder"

# Offline checksums for the Linux CUDA assets of _PINNED_TAG on _CUDA_LINUX_REPO.
# Only consulted when that repo's release listing is unavailable.
_CUDA_LINUX_PINNED_SHA256 = {
    "llama-b12939-bin-ubuntu-cuda-13-x64.tar.gz": "cdceabb5e649d28b6fd55076c81321af376b190ac6fca6b500f4b531fc04eb6d",
    "llama-b12939-bin-ubuntu-cuda-x64.tar.gz": "aab0c289213c7908c90308921d0a45670cc15e713e1a1f8d91e532f368283ed8",
}


# Offline checksums for the assets of the pinned builds. Only consulted when the
# release API is unreachable or publishes no `digest` - the online path reads the
# digest straight off the asset listing.
#
# THE _PINNED_TAG ENTRIES ARE WHAT KEEP THE PIN SELF-CONTAINED. The API and the
# download CDN are different hosts with different failure modes, so "the release
# listing is unavailable but the download works" is a real state (an API rate
# limit is the common way in). Without a checksum for the pinned tag, that state
# would install the pin UNVERIFIED - a quiet downgrade of the integrity guarantee
# in exactly the situation the pin exists to be reliable in. So the pin and its
# digests move together: bump one, bump the other.
#
# THE TABLE HOLDS EXACTLY THE TAGS THIS FILE PINS, and a test enforces that: an
# entry for a tag nothing resolves to is a stale pin that reads as coverage.
#
# The values are the API's own `digest` fields.
_PINNED_FALLBACK_SHA256 = {
    # tag b12939 upstream assets (_PINNED_TAG). The three cudart bundles carry no
    # tag in their names and upstream re-uploads the same file each release.
    "cudart-llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz": "5027503ef963accdd2957c8c1cef4ab64bd9c64dc7db2f41f5071a8dd6763cd2",
    "cudart-llama-b12939-bin-ubuntu-cuda-13.5-arm64.tar.gz": "dfbf46e2a03d94dd32f2994bacea211b53c5dd12881599c0a1b76632fa7e1cfa",
    "cudart-llama-b12939-bin-ubuntu-cuda-13.5-x64.tar.gz": "8d8025951d8ead396a2c4a464b9a5fb437b3c482aefdf8ced962084259b5fe28",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b12939-bin-android-arm64-snapdragon.tar.gz": "14a9327adbdd006362545d7c5aa510e16a5702aa1762554c78477eb6e2d51ca4",
    "llama-b12939-bin-android-arm64.tar.gz": "d184c4340da71794fa2a0b3e0dd979ca67816fc1866172a5e5392ad286eaf19d",
    "llama-b12939-bin-linux-arm64-snapdragon.tar.gz": "e30593187abec2c0b3f11b9a322f8791f502a700ea179a43ac13c330415088a3",
    "llama-b12939-bin-macos-arm64.tar.gz": "040040768b96fb282c6529b8df45d4b09e63bfb94e895d550c2ef1bf3143a917",
    "llama-b12939-bin-macos-x64.tar.gz": "d498bccf0c597adfda09a1c32b546c52ec5015dda067ccbf867169d206b60c63",
    "llama-b12939-bin-ubuntu-26.04-s390x.tar.gz": "788e43882ea8b306aad640eadee804e79c39e5b67774e18a16ee50675cf92485",
    "llama-b12939-bin-ubuntu-arm64.tar.gz": "5053685e9da677cd272417ce2cc219dbf6667b004b71263a22d54c206bc2a1c8",
    "llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz": "7daafb3c353abf1405e33dbe4ab47a6d076bbea456ebfebece91d7b11c9e5a7e",
    "llama-b12939-bin-ubuntu-cuda-13.5-arm64.tar.gz": "62af04fe1399057043f54c69e8b03c6575171b171b97f49787c3e9cbb9b46373",
    "llama-b12939-bin-ubuntu-cuda-13.5-x64.tar.gz": "d5d538e23f8531ca176519843af31cb6e516cd09508c8bb3c6f452272445c8ef",
    "llama-b12939-bin-ubuntu-openvino-2026.4.1-x64.tar.gz": "3ce805d6fac5611fd787281c0cb4565228f115fe137ad651dbf9cc6592936d99",
    "llama-b12939-bin-ubuntu-rocm-10.0-x64.tar.gz": "e47e34c0ac71dbe9d8438dc0ebc498024573b21a5d732bd766e892caaf115188",
    "llama-b12939-bin-ubuntu-s390x.tar.gz": "05d078091c9c7cbd6b49ca19c0329255fddb73c2955ef0785440730373af2bb9",
    "llama-b12939-bin-ubuntu-sycl-fp16-x64.tar.gz": "8d3a01cce59754d49f51800f2cba82c1701cccdc9659b1686a1ec5d91391d267",
    "llama-b12939-bin-ubuntu-sycl-fp32-x64.tar.gz": "5729a2feea07fe436679c91d086e5025082bb6f4a372af615bb670c9eeab833b",
    "llama-b12939-bin-ubuntu-vulkan-arm64.tar.gz": "e9e2368ae5db8b410dca8a7568add3e7990d22b5796c28c4ab795c4c68f837ac",
    "llama-b12939-bin-ubuntu-vulkan-x64.tar.gz": "059d59e6debfc0888d2784d99413688fc5d7f2cbf1f51077b2523f9264d8a447",
    "llama-b12939-bin-ubuntu-x64.tar.gz": "eebe8be35ecdb31d4c34ee1c80bcc3e8b197c5373874a37818e170d60679cdd6",
    "llama-b12939-bin-ubuntu-zdnn-s390x.tar.gz": "ba3cb357630f0b8c08d66e912f311537369dda76248e947ddccbd9c10c16b9d3",
    "llama-b12939-bin-win-cpu-arm64.zip": "25a20d1065526ac4ff48c6cda335e13629b617f2339ef0587ccb850534b8b147",
    "llama-b12939-bin-win-cpu-x64.zip": "68a6b1fa1c3ed2ee6e0944fb2b377b6f751c6f6942d45d12ba186773332978be",
    "llama-b12939-bin-win-cuda-12.4-x64.zip": "811c10c86ebef91d22bc03cf74c031f6f34f7fdfd1861002525cce0d5e05417b",
    "llama-b12939-bin-win-cuda-13.5-arm64.zip": "c949f1d64b4138707b4f501204a03aae3fc3e87d1ca657f2f5c1bd659865b8ca",
    "llama-b12939-bin-win-cuda-13.5-x64.zip": "5886cf4e6b2493620a437b1f0653401458d64c1e54d5c20c0e4e2d4cd9380696",
    "llama-b12939-bin-win-opencl-adreno-arm64.zip": "b6c45feb0ac908a39e297e4fdd434b9d5ee6da83209a853db32de0b4176329a6",
    "llama-b12939-bin-win-openvino-2026.4.1-x64.zip": "be36c22c0ebda9db833d9dd5c17974becff5f26f50fb76cb6959edf3568da03d",
    "llama-b12939-bin-win-rocm-10.0-x64.zip": "b8bd2639e907a5ed664599b9f92c05ac5804cd7d933bccd8c401782068b5cacd",
    "llama-b12939-bin-win-sycl-x64.zip": "d4fb16114ef98134e1e007483c00f11fc2b25f5368ce378d80baad9015fed45e",
    "llama-b12939-bin-win-vulkan-arm64.zip": "9b9502228997645c32e3c3cbfc52b2fa517113dd576727ec5b64c87933613800",
    "llama-b12939-bin-win-vulkan-x64.zip": "c12b1deb323c3ec7158d6c16184fcd701b7da2ec5ad1c7d929c50931d3c14edf",
    "llama-b12939-ui.tar.gz": "7616408bf7ebfcd94aed8c286298f3ff44dc9cee81aa3973380eb9a029dc2f98",
    "llama-b12939-xcframework.zip": "1c4054d74c44ab9749efe86671a3b61c8cf15507ea21a3c57071fd97e8b106f5",
    # tag b1384 ROCm assets (llama.cpp 44c20b1c0a1c, ROCm 10.3.0a20261121)
    "llama-b1384-windows-rocm-gfx103X-x64.zip": "4c76e7ad6d7ba09467195c2a1b1577eb8390bef22ae5d881f83af4370b1ddc09",
    "llama-b1384-windows-rocm-gfx110X-x64.zip": "c9af3436ed233dd3a4900530acccfa4817ceb787e9aa90e3e07c2c9883b32696",
    "llama-b1384-windows-rocm-gfx1150-x64.zip": "a9be0e1902aaf3ead0642c7e3c64df603e53bf53b754c14ca7766889b4afa79e",
    "llama-b1384-windows-rocm-gfx1151-x64.zip": "0dbda3cdff0a64049dd29df50abd5143f57a3bffec9c01a33f76d213a62c4237",
    "llama-b1384-windows-rocm-gfx1152-x64.zip": "e6c03b1a7c99b58d9551d37c7495338bc1e62dc180260b163cf0441a149f9849",
    "llama-b1384-windows-rocm-gfx1153-x64.zip": "bce30114dc39a506d00f81e8d539908b5700d99b29a850306d6b93d13cced24c",
    "llama-b1384-windows-rocm-gfx117X-x64.zip": "b5275d3c79299c7528f62452e61a93d66349ee72f95266d1c2e9aa6e452c2341",
    "llama-b1384-windows-rocm-gfx120X-x64.zip": "f0786e944b7d6e2462cb868a33cadd6f7042af51094abf5673f8aaa96fb3098c",
    "llama-b1384-windows-rocm-gfx908-x64.zip": "e816d358d4791f2154317f2e0c6a5d5c09da905ccaf508334af385570acefc39",
    "llama-b1384-windows-rocm-gfx90a-x64.zip": "b89948f17a4ae33bd5c8725dfe8e446c94eeabc3c5641a88c13785201a04055a",
    "llama-b1384-ubuntu-rocm-gfx103X-x64.zip": "a970f78e1535992629520bff0e159ef91fe49e3c0c6356c86382a49f684e9d14",
    "llama-b1384-ubuntu-rocm-gfx110X-x64.zip": "4a72489636383ded38e85186e26d516d4bb2b26b661a34dad0c4a81128435dd9",
    "llama-b1384-ubuntu-rocm-gfx1150-x64.zip": "30ddc82ab26301747bc70d58662642373b5b18173d6214696fb210076e0e2d17",
    "llama-b1384-ubuntu-rocm-gfx1151-x64.zip": "a838b224d2e12039158c4b44931d8311b47bc6c3e8557674adcc22f9433a0943",
    "llama-b1384-ubuntu-rocm-gfx1152-x64.zip": "57dc1115b54a2e6f0d66080f951d2c0cf5911b779d7db340185749aef88b2d26",
    "llama-b1384-ubuntu-rocm-gfx1153-x64.zip": "5fd6682a81b927c2100b0e3ebc1121a86696fe9cad50c204c5404e31f3053b0f",
    "llama-b1384-ubuntu-rocm-gfx117X-x64.zip": "0397350eaabd8626e3be516e4ed731f5e73b8ca94c13f3281d16c3f1ad24091f",
    "llama-b1384-ubuntu-rocm-gfx120X-x64.zip": "171c1b1e45471f15f479732fcefc2ca8474bff633218236a9fdd094c17f75d3f",
    "llama-b1384-ubuntu-rocm-gfx908-x64.zip": "8c9549fe9391fffe2eba2bd0390a43a1fc327d53b086dc0b78e006391bb0414b",
    "llama-b1384-ubuntu-rocm-gfx90a-x64.zip": "a2346faf088a7aea376e3c8d17a1e4d5cd448e96914cb25e557a4dca6de65815",
    # tag b12617 upstream Windows CPU archive (_ROCM_CPU_ASSET), the amd-rocm
    # build's SIMD CPU backend
    "llama-b12617-bin-win-cpu-x64.zip": "d682c5ad5b689626c1f2d33f48a68008a0f3ed0498ffdfa27a9358b55a11561e",
}


def _pinned_cuda_toolkit(os_fragment: str, major: str) -> str:
    """The ``X.Y`` CUDA toolkit of the _PINNED_TAG build for *os_fragment*
    (``"win"`` or ``"ubuntu"``) and CUDA *major* (``"12"`` or ``"13"``), read
    from the asset names in _PINNED_FALLBACK_SHA256. Raises RuntimeError
    unless exactly one such version is pinned."""
    rx = re.compile(rf"^llama-{re.escape(_PINNED_TAG)}-bin-{os_fragment}-cuda-"
                    rf"({major}\.\d+)-(?:x64|arm64)\.(?:zip|tar\.gz)$")
    found = {m.group(1) for name in _PINNED_FALLBACK_SHA256 if (m := rx.match(name))}
    if len(found) != 1:
        raise RuntimeError(f"_PINNED_FALLBACK_SHA256 pins {sorted(found) or 'no'} CUDA "
                           f"{major}.x build(s) of {_PINNED_TAG} for {os_fragment}; "
                           "expected exactly one")
    return found.pop()


# The CUDA toolkit of each pinned build line, per platform:
# {"win": {"cuda-12": "12.4", "cuda-13": "13.5"}, "ubuntu": {...}}.
_CUDA_TOOLKIT = {os_fragment: {f"cuda-{major}": _pinned_cuda_toolkit(os_fragment, major)
                               for major in ("12", "13")}
                 for os_fragment in ("win", "ubuntu")}


# Per-backend asset matcher: substrings that must appear in the release asset
# name for (platform, backend). Substring matching (not exact names) keeps this
# robust to upstream version suffixes drifting (e.g. cuda-12.4, rocm-7.2).
# "{arch}" is replaced by this process's architecture (hwdetect.machine_arch),
# and an asset whose name carries a different architecture never matches. Which
# architectures each backend has a build for is hwdetect.PREBUILT_ARCHES.
_ASSET_MATCH = {
    "win32": {
        "cpu":    ["bin-win-cpu-{arch}"],
        "vulkan": ["bin-win-vulkan-{arch}"],
        # Keyed by CUDA LINE (NvidiaInfo.cuda_line), not a flat preference
        # list: a Blackwell-class GPU must never fall through to a 12.x asset
        # even as a "closest match" fallback, since that build's fatbin has no
        # kernels for it (see the _CUDA_LINE block for the full rationale).
        "cuda": {
            "cuda-12": [f"bin-win-cuda-{_CUDA_TOOLKIT['win']['cuda-12']}-{{arch}}",
                        "bin-win-cuda-12"],
            "cuda-13": [f"bin-win-cuda-{_CUDA_TOOLKIT['win']['cuda-13']}-{{arch}}",
                        "bin-win-cuda-13"],
        },
        "sycl":   ["bin-win-sycl-x64"],
        # Upstream renamed the Windows ROCm/HIP asset at b10356:
        # "bin-win-hip-radeon-x64" -> "bin-win-rocm-<version>-x64" (e.g.
        # bin-win-rocm-7.14-x64), the same shape as the Linux asset's own
        # versioned name. Without a fragment matching the new name this backend
        # guesses a URL for a filename that does not exist and 404s.
        #
        # ORDER: newest naming first, mirroring the Linux entry's "specific, then
        # generic" shape below. The OLD name is LAST so an explicit --tag on a
        # pre-rename release still resolves.
        "hip":    ["bin-win-rocm-7.14-x64", "bin-win-rocm", "bin-win-hip-radeon-x64"],
    },
    "linux": {
        "cpu":    ["bin-ubuntu-{arch}"],
        "vulkan": ["bin-ubuntu-vulkan-{arch}"],
        "cuda": {
            "cuda-12": [f"bin-ubuntu-cuda-{_CUDA_TOOLKIT['ubuntu']['cuda-12']}-{{arch}}",
                        "bin-ubuntu-cuda-12"],
            "cuda-13": [f"bin-ubuntu-cuda-{_CUDA_TOOLKIT['ubuntu']['cuda-13']}-{{arch}}",
                        "bin-ubuntu-cuda-13"],
        },
        "sycl":   ["bin-ubuntu-sycl-fp16-x64", "bin-ubuntu-sycl-fp16", "bin-ubuntu-sycl"],
        # Same versioned-name drift as the Windows entry above: 7.2 at the old
        # fallback tag, 7.14 at the pinned one. Newest first, generic last.
        "hip":    ["bin-ubuntu-rocm-7.14-x64", "bin-ubuntu-rocm-7.2-x64", "bin-ubuntu-rocm"],
    },
    "darwin": {
        "cpu":    ["bin-macos-{arch}"],
        "metal":  ["bin-macos-arm64"],
    },
}


# AMD's ROCm library wheels for the upstream Windows hip build. That build ships
# ggml-hip.dll with the HIP runtime (amdhip64_7.dll, amd_comgr.dll, rocm_kpack.dll)
# but not the BLAS libraries ggml-hip.dll links (hipblas.dll and its rocBLAS,
# rocSOLVER, hipBLASLt and origami dependencies) nor their GPU kernels. This is
# the index of the AMD wheels upstream builds that archive against
# ("rocm[libraries,devel]" at the ROCm release its asset name carries).
# localm/setup_llama/hip_libraries.py fetches rocm-sdk-libraries for the
# libraries and one rocm-sdk-device-<gfx> wheel per GPU architecture for the
# kernels.
_HIP_SDK_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"

# The ROCm release ("major.minor" of the bundled amdhip64_7.dll's file version,
# which is also the version in the upstream asset name, e.g. win-rocm-10.0) ->
# the wheels of that release: (file name, size in bytes, sha256). The device
# entries are the GPU architectures the build's ggml-hip.dll carries code for.
_HIP_SDK_WHEELS = {
    "10.0": {
        "version": "10.0.0",
        "libraries": ("rocm_sdk_libraries-10.0.0-py3-none-win_amd64.whl", 116831755,
                      "bfc7a1bd3b6050fb4d36d8ac2eea80d3afd70c5604a29142463d6cb890fc73bf"),
        "devices": {
            "gfx1010": (47525108, "2b6da925376de9689ab9f22ce7cc55b6d476722d9458fbd1ec52d4aa066d3e6c"),
            "gfx1011": (47190349, "1a6de3efe7bc92b1e55367a767eecf0468231b03d9319494d1e4b077571b6757"),
            "gfx1012": (47187798, "51f2998d2f33164e4a14594107e6c33db54da1d9867fa6947ea993997c4ae06e"),
            "gfx1030": (52153384, "19ada0359b499c19c1ecb1cba21b067fce89b4f0b0de6f0f7b76cbef85dcb85b"),
            "gfx1031": (52179193, "ab7cbfb41e1ada00fb7254c974f7386303cdd1139a170fb022e84e6f10d9f5f2"),
            "gfx1032": (52182885, "5d0581e077cc1a482e70430539c63e60c4b4d7b9b82be0ac0bab6d62c3feb4de"),
            "gfx1033": (52186039, "46ba5b395bf75756f9c5f1154b2083dd576221dfbd15620b5fa597f498aad798"),
            "gfx1034": (52183796, "8d527c2f127d42ecb098e0abc45c15ca28689b6317f01b99d455e6d3562a3b52"),
            "gfx1035": (52181539, "c06479bad4963f4aecde4e0fe102eb39ae652e80da62546c3bd3fb0b9079a0a4"),
            "gfx1036": (52183283, "655f343cd805f21bfd45244902f99afba9b7ada323288a1b9ba3336bd41c1ccc"),
            "gfx1100": (189830160, "db39cbc5aae7a67c73d76692899a6a89bbc10eafc92f856f48e9c03247a91f8e"),
            "gfx1101": (185030273, "7b8edd82943a11c29c80f84c95822e36ddd794b7024878e9660170d050a29243"),
            "gfx1102": (183114327, "b9e0f3fa492f0a05a5c4f479b80915477911f8402956c0e2c593b593d6214531"),
            "gfx1103": (55710049, "3de6ba204d78e0cb2a32cf064371c181d7a17d1ca8b25537b1a7f11eaa66fa17"),
            "gfx1150": (134574199, "22c19fcee580102cdc2f9379edf056643843c86ac6312dcf34d8ed21964c2cc4"),
            "gfx1151": (139346623, "1ab27ebfe61ea3c3fd2c5c1a0e780ae22ed9b662106ce0aefda0a30e3b11577f"),
            "gfx1152": (134480596, "88db4e79f31bef68bf8cb321fb83704dda6d11ad6da8dcfbdc8660f077c7195c"),
            "gfx1153": (134629087, "1fde64d87edd815403014743700000a016435f040c43114e764b5cc7b919413c"),
            "gfx1200": (377648520, "f33226078932ee2200f5595c521895edf5d7abf3170975d8c6f72a2a3949f516"),
            "gfx1201": (312303802, "c6e4c5a0da941230bed975765e644597570081c9a41654d5a052c277167f4576"),
        },
    },
}


# Backends a user may request directly (in addition to the special "auto" and
# the self-contained "amd-rocm").
_UPSTREAM_BACKENDS = ("vulkan", "cuda", "sycl", "hip", "cpu", "metal")
