# SPDX-License-Identifier: AGPL-3.0-or-later
"""The llama.cpp builds ``localm setup-llama`` installs, and the asset tables used to
find and verify them.

scripts/bump_llama_pin.py, scripts/bump_rocm_pin.py, scripts/check_llama_pin.py,
scripts/check_llama_rocm_pin.py and scripts/check_mtp_arch_allowlist.py read and
rewrite these constants as text, so each keeps its one-assignment shape.
"""

from __future__ import annotations

import re

from localm.hip_sdk import _HIP_SDK_INDEX, _HIP_SDK_WHEELS  # noqa: F401
from localm.hwdetect import AMD_ROCM_FAMILIES

# Self-contained AMD build: lemonade-sdk llama.cpp ROCm build for gfx103X
# (RDNA2), Windows-only. Bundles its own ROCm runtime, so AMD RX 6000 users need
# no separate HIP SDK. See rocm-canary-forge/windows-native for the provenance.
DEFAULT_URL = (
    "https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/"
    "b1415/llama-b1415-windows-rocm-gfx103X-x64.zip"
)


# sha256 of the DEFAULT_URL asset, used when the release lookup is unavailable.
# Named rather than repeated inline so the URL and its pin cannot drift apart.
DEFAULT_URL_SHA256 = (
    "4d393048c3c8c44d6ecc5c71bb5441a36058a5dcba8789e12129f4372c1a7db8"
)


# The lemonade-sdk release tag DEFAULT_URL points at. The struct layouts it
# carries are bound by inference/backends/llamacpp/_structs.py and _abi.py,
# which bind every layout from lemonade b1288 on, so an already-provisioned
# runtime keeps working. (b1xxx here are lemonade-sdk tags, NOT ggml-org ones -
# the two schemes collide; see inference/backends/llamacpp/_structs.py.)
_ROCM_TAG = "b1415"


# The upstream llama.cpp release built from the SAME commit as _ROCM_TAG. Its
# Windows CPU archive supplies the SIMD (AVX2/AVX-512) ggml-cpu variants the
# amd-rocm build lacks: that build compiles its CPU backend with every x86
# instruction-set option off. The variant binds to that build's ggml-base, so
# this must name the upstream release of _ROCM_TAG's commit. See
# localm/setup_llama/rocm_cpu.py.
_ROCM_CPU_TAG = "b13614"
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


# The upstream release the Linux ``hip`` backend installs in place of _PINNED_TAG:
# a release that publishes a Linux ROCm archive (upstream publishes none after
# b13468). versions.machine_release_tag() is where it replaces _PINNED_TAG, and
# hip_sdk.HIP_LINUX_CHIPS lists the GPU chips its library has code for. It is out
# of scope for _PIN_CONFIRMATION, whose hip entry is the Windows build.
_HIP_LINUX_TAG = "b13361"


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
    # tag b1415 ROCm assets (llama.cpp de66854b3240, ROCm 10.4.0a20261222)
    "llama-b1415-windows-rocm-gfx103X-x64.zip": "4d393048c3c8c44d6ecc5c71bb5441a36058a5dcba8789e12129f4372c1a7db8",
    "llama-b1415-windows-rocm-gfx110X-x64.zip": "f7214e3d7e0141b77e6ec2fc30ac672fbfab3b5c5b5ae6c3b1893626c6303414",
    "llama-b1415-windows-rocm-gfx1150-x64.zip": "e49ae3819898cf0692ddc2218a9fa32f0d9ccc19f63c100cce90c749397e73d6",
    "llama-b1415-windows-rocm-gfx1151-x64.zip": "be3e4904afc8f644b90294d61f8dc7ddf1fbeceaeb876d865acf32db539f5d57",
    "llama-b1415-windows-rocm-gfx1152-x64.zip": "ebf5c854e6ab4100f27c9d0b0d26667b8ddf32f1082dbc5b2f6e03f15ceb31d3",
    "llama-b1415-windows-rocm-gfx1153-x64.zip": "845b9749be44e42b71aab4ee2c4d5c21ce38ee7531feaaee27c9229913db542c",
    "llama-b1415-windows-rocm-gfx117X-x64.zip": "53ed0464836ef6247f00debaf31e11562a1c940c7012d171fced15e9704b0194",
    "llama-b1415-windows-rocm-gfx120X-x64.zip": "aeca8fb712d389cfe4fc56f169e12ce14042d8d2aa1597439fd9bc08de6bd1e9",
    "llama-b1415-windows-rocm-gfx906-x64.zip": "9cd54f4900040551674e280b1d64f163ae6e5bfe502df04ad5353f64066ffdda",
    "llama-b1415-windows-rocm-gfx908-x64.zip": "206fc47d036db37fe11ce4e5457a6010f2fb8e95b31eb4356bb8830a68559c21",
    "llama-b1415-windows-rocm-gfx90a-x64.zip": "5a64601c70c8df2355c13f5efbe8e0464a4ab440df6674fdde245ffb784857b4",
    "llama-b1415-ubuntu-rocm-gfx103X-x64.zip": "a4db5e27c5dba9d9fdbf91d9c64fcbe32dbbaeca53a83cd71c00c97f1e4399db",
    "llama-b1415-ubuntu-rocm-gfx110X-x64.zip": "3de0c89e08a0e59186c74ea3d2c23a69da894025fb86765b9f584b9f0813c20d",
    "llama-b1415-ubuntu-rocm-gfx1150-x64.zip": "c91ba93bc92a8206df7f4d709f9e08ad569aee6c29c01b17ea724e4b14e63d83",
    "llama-b1415-ubuntu-rocm-gfx1151-x64.zip": "0b78b2b76fa0d725aa3f10a754b5e15164d4bfb32786dd323f9d735c6fd5865b",
    "llama-b1415-ubuntu-rocm-gfx1152-x64.zip": "60c5d6052a32dfba88b6f3a3f9e06644e438a811fa3ee8869578591e12bc3f0a",
    "llama-b1415-ubuntu-rocm-gfx1153-x64.zip": "3283cac5c50337c308ada488fcb4ba2fa81dea5715f543b9638e1e534eae4e50",
    "llama-b1415-ubuntu-rocm-gfx117X-x64.zip": "aa732e059478980447bb4816529d794f5ff2b1e2d77ce453f0395e344af749f8",
    "llama-b1415-ubuntu-rocm-gfx120X-x64.zip": "87896d5d93ff4f03d09384e2b8e57d426299dbd15554fb44e896d0bc083ad3d3",
    "llama-b1415-ubuntu-rocm-gfx906-x64.zip": "dbd5a1d0c8f11200a9648a1a50ed5247a80caf9329a8bb19367d8bdd8a8e86bf",
    "llama-b1415-ubuntu-rocm-gfx908-x64.zip": "622885078136a13dbc764c674132a6c9cecf95d5aaf4f679551646f2b13ee70c",
    "llama-b1415-ubuntu-rocm-gfx90a-x64.zip": "91d35e05c98df2bf27dfd360839cc3d799811e86c6ea803b1282ef4f95251cbb",
    # tag b13614 upstream Windows CPU archive (_ROCM_CPU_ASSET), the amd-rocm
    # build's SIMD CPU backend
    "llama-b13614-bin-win-cpu-x64.zip": "0ea7d7e3b26fe07c9c70a79937792c4a5c7c815061e6898fb8882103aa450d56",
    # tag b13361 upstream Linux x64 ROCm archive (_HIP_LINUX_TAG), the Linux hip build
    "llama-b13361-bin-ubuntu-rocm-10.0-x64.tar.gz": "3f162ab20a9771b0dbb544dc4b4f6214d9bbdc287c674c29f96cb4638b4f1b57",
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


# Upstream's own CUDA 12 build for Linux x64, beside the one of _CUDA_LINUX_REPO.
_CUDA_UPSTREAM = "cuda-12-upstream"

# The oldest glibc the Linux CUDA builds load with, and the oldest one the builds for x64 load
# with once older_glibc.py has adapted them.
_CUDA_LINUX_GLIBC = (2, 38)
_CUDA_LINUX_GLIBC_ADAPTED = (2, 34)

# The CUDA builds of _PINNED_TAG per (platform, architecture): the CUDA toolkit each was
# made with, the GPU chips (compute capability) it has machine code for, and those it has
# PTX for, which the driver compiles on the user's PC for any chip as new or newer.
# cuda.pick_cuda_build takes the first one listed that fits. "cuda-13" on Linux x64 is the
# one of the cuda13 container image. scripts/cuda_builds.py reads chips and glibc out of
# the files; scripts/bump_llama_pin.py refuses a table that differs.
_CUDA_BUILDS = {
    ("win32", "x64"): {
        "cuda-12": (_CUDA_TOOLKIT["win"]["cuda-12"], "8.6 8.9", "5.0 6.1 7.0 7.5 8.0 9.0"),
        "cuda-13": (_CUDA_TOOLKIT["win"]["cuda-13"], "8.6 8.9 10.3 12.0 12.1", "7.5 8.0 9.0"),
    },
    ("linux", "x64"): {
        "cuda-12": ("12.9", "7.5 8.0 8.6 8.9 9.0", "7.5 8.0 8.6 8.9 9.0"),
        _CUDA_UPSTREAM: (_CUDA_TOOLKIT["ubuntu"]["cuda-12"], "8.6 8.9 12.0",
                         "5.0 6.1 7.0 7.5 8.0 9.0"),
        "cuda-13": ("13.0", "7.5 8.0 8.6 8.9 9.0", "7.5 8.0 8.6 8.9 9.0"),
    },
}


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
        # Keyed by CUDA line (NvidiaInfo.cuda_line), not a flat preference list: the
        # lines have code for different chips (_CUDA_BUILDS).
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
            _CUDA_UPSTREAM: [f"bin-ubuntu-cuda-{_CUDA_TOOLKIT['ubuntu']['cuda-12']}-{{arch}}",
                             "bin-ubuntu-cuda-12"],
            "cuda-13": [f"bin-ubuntu-cuda-{_CUDA_TOOLKIT['ubuntu']['cuda-13']}-{{arch}}",
                        "bin-ubuntu-cuda-13"],
        },
        "sycl":   ["bin-ubuntu-sycl-fp16-x64", "bin-ubuntu-sycl-fp16", "bin-ubuntu-sycl"],
        # Same versioned names as the Windows entry above. The last one matches
        # any version: the pinned tag's archive is named rocm-10.0 and links the
        # libraries in rocm_paths.HIP_LINUX_LIBRARIES (ROCm 7 and newer).
        "hip":    ["bin-ubuntu-rocm-7.14-x64", "bin-ubuntu-rocm-7.2-x64", "bin-ubuntu-rocm"],
    },
    "darwin": {
        "cpu":    ["bin-macos-{arch}"],
        "metal":  ["bin-macos-arm64"],
    },
}


# Backends a user may request directly (in addition to the special "auto" and
# the self-contained "amd-rocm").
_UPSTREAM_BACKENDS = ("vulkan", "cuda", "sycl", "hip", "cpu", "metal")
