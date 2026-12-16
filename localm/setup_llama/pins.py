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
    "b1404/llama-b1404-windows-rocm-gfx103X-x64.zip"
)


# sha256 of the DEFAULT_URL asset, used when the release lookup is unavailable.
# Named rather than repeated inline so the URL and its pin cannot drift apart.
DEFAULT_URL_SHA256 = (
    "55a94c645a71a982c2ce0c1e01ce4e916d6eb5baf59bb92798fa23d8449dc5b6"
)


# The lemonade-sdk release tag DEFAULT_URL points at. The struct layouts it
# carries are bound by inference/backends/llamacpp/_structs.py and _abi.py,
# which bind every layout from lemonade b1288 on, so an already-provisioned
# runtime keeps working. (b1xxx here are lemonade-sdk tags, NOT ggml-org ones -
# the two schemes collide; see inference/backends/llamacpp/_structs.py.)
_ROCM_TAG = "b1404"


# The upstream llama.cpp release built from the SAME commit as _ROCM_TAG. Its
# Windows CPU archive supplies the SIMD (AVX2/AVX-512) ggml-cpu variants the
# amd-rocm build lacks: that build compiles its CPU backend with every x86
# instruction-set option off. The variant binds to that build's ggml-base, so
# this must name the upstream release of _ROCM_TAG's commit. See
# localm/setup_llama/rocm_cpu.py.
_ROCM_CPU_TAG = "b13170"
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
_PINNED_TAG = "b13361"


# The upstream release an Intel Mac (macOS x64) installs in place of _PINNED_TAG:
# a confirmed release that publishes a macOS x64 build (upstream publishes none
# after b13171). versions.machine_release_tag() is where it replaces _PINNED_TAG.
_MACOS_X64_TAG = "b13170"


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
    "llama-b13361-bin-ubuntu-cuda-13-x64.tar.gz": "31d6fb1d00cd713c36597b31741c6ee2d8df7d476bc7a56af01f793c9f45a70c",
    "llama-b13361-bin-ubuntu-cuda-x64.tar.gz": "30d3d2eee9953f66f3b8ea2a3e546f69fb99bbb66bc87a5f5ed6f45b6ab4d597",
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
    # tag b13361 upstream assets (_PINNED_TAG). The three cudart bundles carry no
    # tag in their names and upstream re-uploads the same file each release.
    "cudart-llama-b13361-bin-ubuntu-cuda-12.8-x64.tar.gz": "349341681908c44ded5404741e05c7609a9f437c648808d22e9014092c03081a",
    "cudart-llama-b13361-bin-ubuntu-cuda-13.5-arm64.tar.gz": "4acb4cc1f6c1098df03ba467459bb292c40c61948013f022380383b44799ce0a",
    "cudart-llama-b13361-bin-ubuntu-cuda-13.5-x64.tar.gz": "9e23d2c698006652b1cd58b60fd7d31ff8db693650ae75a28a0fbb75b1abb46f",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b13361-bin-android-arm64-snapdragon.tar.gz": "6561821cbc133c2cb3aae13c73d4362a982bf105d9474d060ea1530812663d25",
    "llama-b13361-bin-android-arm64.tar.gz": "90adcb6566a50d434e2fdd14ec7e3c26c3f69221cf4b376707e9ad5dc02f0b05",
    "llama-b13361-bin-linux-arm64-snapdragon.tar.gz": "6fa52eccf905ffbaa53ef1435e7c227ec8069fe610022a4740e31cf0555b3da7",
    "llama-b13361-bin-macos-arm64.tar.gz": "37b5ee4943c0beba867aa256c050c895eaf85ba7c238afbe09a3bf4e75568dc9",
    "llama-b13361-bin-ubuntu-26.04-s390x.tar.gz": "440b673f3c76dbbd355ba6070ae4ce230de7c4198967c65a75052e7e5e2eec8a",
    "llama-b13361-bin-ubuntu-arm64.tar.gz": "4968070211299844f27eace7a427f02d1dbd67fa1e1eac0d94360c41f1efb01d",
    "llama-b13361-bin-ubuntu-cuda-12.8-x64.tar.gz": "9348cfbfb33616730c3b244ac98827128cea34354b01a47b5358a6b61058ee4a",
    "llama-b13361-bin-ubuntu-cuda-13.5-arm64.tar.gz": "f72c5973e43027fbb745aab500a0fc655a7f6bad3eec88d4d0d323395e18e7f5",
    "llama-b13361-bin-ubuntu-cuda-13.5-x64.tar.gz": "b30da7a6e668ab8fcf8058d45086cb9b8b61ffe3c5d5ff026d588738fcab19ab",
    "llama-b13361-bin-ubuntu-openvino-2026.5.1-x64.tar.gz": "db8adc47dc19b43f3991467456608a4eeae299c396ad91dcdba1cc408641a45c",
    "llama-b13361-bin-ubuntu-rocm-10.0-x64.tar.gz": "3f162ab20a9771b0dbb544dc4b4f6214d9bbdc287c674c29f96cb4638b4f1b57",
    "llama-b13361-bin-ubuntu-s390x.tar.gz": "bfd906779a16c86a6345a23b141c444942fbe2c76449079683ca88dfe684bd68",
    "llama-b13361-bin-ubuntu-sycl-fp16-x64.tar.gz": "a698ae61985326096382ffdb0c856295245adf141e76853dc00d172b0538391c",
    "llama-b13361-bin-ubuntu-sycl-fp32-x64.tar.gz": "8b516504d446755c17cb6ae8663664cb6e9f874c036b46adf0d3b18315afac88",
    "llama-b13361-bin-ubuntu-vulkan-arm64.tar.gz": "b5a9f8d41f82c24392af56e04a4a9ba852c4362ee5a93976bfd296c920a59fb1",
    "llama-b13361-bin-ubuntu-vulkan-x64.tar.gz": "8a5ea845a3630203d1e0c5fe492b6e31b148a267374456106e0b6dcfe0259274",
    "llama-b13361-bin-ubuntu-x64.tar.gz": "873e899923e62c25cf0619b2ce06af144f1442c0ebc6d80501e91a9e1f6066bb",
    "llama-b13361-bin-ubuntu-zdnn-s390x.tar.gz": "fa2e2a2fcd6cf10c4ceeb9eb1841bdcd8c39bc2178f5c9a8f99f9fe48f5bb30a",
    "llama-b13361-bin-win-cpu-arm64.zip": "b554f8a766b709bc2887a29148a84ed99f1c683adbf06aed0edf50153168586f",
    "llama-b13361-bin-win-cpu-x64.zip": "1f5697de2e5a40aedc7ac3397603e1ff48babf8ee0e9fdabbb48155e68ba30dd",
    "llama-b13361-bin-win-cuda-12.4-x64.zip": "2e7c914a805d3230218f4eafb3cbadb3d62e185f06378931d0ba040c6fbd7b44",
    "llama-b13361-bin-win-cuda-13.5-arm64.zip": "a4cca01338d7a59ce547ccf6ba7975ead2d7f28640202b9fc30692b7617c10cf",
    "llama-b13361-bin-win-cuda-13.5-x64.zip": "b91b1bb56b675294fa7968fc2e9ba8fec43135a02ae3b4556b0c75cb0d17ddb9",
    "llama-b13361-bin-win-opencl-adreno-arm64.zip": "5c8f69128f92c9c31b9996976d399ce397cdf126b9e581c47b1e020fba1dd05d",
    "llama-b13361-bin-win-openvino-2026.5.1-x64.zip": "987a64dc19c1bee999f04c87a738c89b3d8b1989f92c7cdb56e3e1fe101c4daa",
    "llama-b13361-bin-win-rocm-10.0-x64.zip": "57aef4dc10ef38de35ea46ea75f47a2cb6a4b767293a3b18d3f1860f159bac23",
    "llama-b13361-bin-win-sycl-x64.zip": "f048589ae3c6cf8749139e93aea0042ba6b46249a76c21cd763c4ecffd81f02d",
    "llama-b13361-bin-win-vulkan-arm64.zip": "a78f931761916a921c725fc7e8674718162fb9c6af9aa183191a717e7ae3a178",
    "llama-b13361-bin-win-vulkan-x64.zip": "987b5fc2058fdbefac6cd17eeafb3cc64304ecb3a9a829ea9f1f3b88ed7467e4",
    "llama-b13361-ui.tar.gz": "2f0d2953b7f5fce8e3900f46e4414fb88d46a4517ee50ffd421640cd2ae6fdcc",
    "llama-b13361-xcframework.zip": "25f52a04b364275170e82d1ed4972f087e010fb411bfec1b8465659270de33f8",
    # tag b1404 ROCm assets (llama.cpp b03a763b5bb0, ROCm 10.4.0a20261210)
    "llama-b1404-windows-rocm-gfx103X-x64.zip": "55a94c645a71a982c2ce0c1e01ce4e916d6eb5baf59bb92798fa23d8449dc5b6",
    "llama-b1404-windows-rocm-gfx110X-x64.zip": "95c6b7e197e5362fd2476e452a710be14bd37ae7db9d832558e49cb78f9ef580",
    "llama-b1404-windows-rocm-gfx1150-x64.zip": "c364b670d67157bda02de02afe6cf442d7767f19fab3a055eb4f53329262d10e",
    "llama-b1404-windows-rocm-gfx1151-x64.zip": "4d17d5c9dd34b2b74135a7b485cb543c66b758a51c923c22a2b985dc4530cce0",
    "llama-b1404-windows-rocm-gfx1152-x64.zip": "6cafa39d05d1d6971129797fc35f068a5185c07c11ff3fb72ddee4fdb51025a0",
    "llama-b1404-windows-rocm-gfx1153-x64.zip": "aa0600c194e1da8719411e1abf69340049bf247f9877e607e935df3f0a6cccbb",
    "llama-b1404-windows-rocm-gfx117X-x64.zip": "15668f827badc41a7456f8f959b9894ccfc7642aefa3783ed13033cb6ad273b1",
    "llama-b1404-windows-rocm-gfx120X-x64.zip": "ed2b699f88fc2d5ade2f5b117ec8a9f449b5a1f8e648fff31707acdd611eacde",
    "llama-b1404-windows-rocm-gfx908-x64.zip": "200b0c2ee221849496697c4025a7b90a1f0442df390a88d18971bfd2af9d37b5",
    "llama-b1404-windows-rocm-gfx90a-x64.zip": "f6553d3a148569f13d80a7db5f6a9e0e1e54c66ff43905158923601e1c6b3b3c",
    "llama-b1404-ubuntu-rocm-gfx103X-x64.zip": "74149bb10d7d086355f6412c697504453b27030622adea8cad46796ae2f1bd25",
    "llama-b1404-ubuntu-rocm-gfx110X-x64.zip": "b92f1ac8b477f5b4843a7632cfc840c1df94c2162754b72ffb24b7bf7360b990",
    "llama-b1404-ubuntu-rocm-gfx1150-x64.zip": "7481dbf4099c6ba575ddcdcd2e2ac5ff4197866e06b3f1d6c15ce731370fe35d",
    "llama-b1404-ubuntu-rocm-gfx1151-x64.zip": "b19c4ee0668fe956989172feacfbb007f6eb8db74e663dcb4f49048c0482edea",
    "llama-b1404-ubuntu-rocm-gfx1152-x64.zip": "b07c7811c85959bc08adfed884fdee78fe719a977fbf26c589c8187e6296973a",
    "llama-b1404-ubuntu-rocm-gfx1153-x64.zip": "d28c2a7a064148d845888495223cb650fb1ce32cd62b6f4913604fc69528e98d",
    "llama-b1404-ubuntu-rocm-gfx117X-x64.zip": "e24745663bf1900baa6ddeab3a0b5144eabdecddf3cebe0b3cba24e5a2de4018",
    "llama-b1404-ubuntu-rocm-gfx120X-x64.zip": "bf9dc616f65c3ac71447d9dea543c716dcb608e6a51790b189ccd7f15e4355db",
    "llama-b1404-ubuntu-rocm-gfx908-x64.zip": "46e16d28f0dee8bbc64541c72c3629d2f3f7fc068273262c6c2b253873657baf",
    "llama-b1404-ubuntu-rocm-gfx90a-x64.zip": "f03406cdffae51843f921f84b80d5a1dcf1fc5c20ca9f77914123af1ad4e6015",
    # tag b13170 upstream Windows CPU archive (_ROCM_CPU_ASSET), the amd-rocm
    # build's SIMD CPU backend
    "llama-b13170-bin-win-cpu-x64.zip": "a4b0fa83f3cea21eec1239c8739ec1494fcfcbf3e5d5a6f62942146d0bf4e780",
    # tag b13170 upstream macOS x64 archive (_MACOS_X64_TAG), the Intel Mac build
    "llama-b13170-bin-macos-x64.tar.gz": "4cf88a6ee9c217901d6e7c574f6299acb85839a81bb8ea35678387f8bae35ddb",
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
