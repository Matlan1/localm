# SPDX-License-Identifier: AGPL-3.0-or-later
"""The llama.cpp builds ``localm setup-llama`` installs, and the asset tables used to
find and verify them.

scripts/bump_llama_pin.py, scripts/bump_rocm_pin.py, scripts/check_llama_pin.py,
scripts/check_llama_rocm_pin.py and scripts/check_mtp_arch_allowlist.py read and
rewrite these constants as text, so each keeps its one-assignment shape.
"""

from __future__ import annotations

import re

from localm.cuda_fit import (  # noqa: F401
    BUILDS as _CUDA_BUILDS, LINUX_GLIBC as _CUDA_LINUX_GLIBC,
    LINUX_GLIBC_ADAPTED as _CUDA_LINUX_GLIBC_ADAPTED, UPSTREAM as _CUDA_UPSTREAM)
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
_PINNED_TAG = "b13800"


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
    "llama-b13800-bin-ubuntu-cuda-13-x64.tar.gz": "3d255c784a3c78eee29a69804e51f6246d012e3a3ecec02c7861160b1947964b",
    "llama-b13800-bin-ubuntu-cuda-x64.tar.gz": "1dd82350ff0c49ff4222cabe44226df09cf396a22593a1277fdc7df33a2442ec",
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
    # tag b13800 upstream assets (_PINNED_TAG). The three cudart bundles carry no
    # tag in their names and upstream re-uploads the same file each release.
    "cudart-llama-b13800-bin-ubuntu-cuda-12.8-x64.tar.gz": "ff2d78af1c967f6d56c54c510f2bea8fd88878b6b03900cd94084eabde7f7ce7",
    "cudart-llama-b13800-bin-ubuntu-cuda-13.5-arm64.tar.gz": "e6f21694fa17ff80e41a5eb1b761b8f87f2a6f1ffa1107e3e64458e86a2a5bbb",
    "cudart-llama-b13800-bin-ubuntu-cuda-13.5-x64.tar.gz": "53735d9848c21f08a7e2f318320c654c7a101cf1493eedc143f837980ef6c4ca",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b13800-bin-android-arm64-snapdragon.tar.gz": "dd087521934e6f9613868d22102b4a21ff0f34e783a22e9b17ea2621ca7b4817",
    "llama-b13800-bin-android-arm64.tar.gz": "cc11dc05e07d2f10f8b734bfdb094aea62e9b5e7d566ef7ddb0686f3566ead1b",
    "llama-b13800-bin-linux-arm64-snapdragon.tar.gz": "c3cfa4f3d3c7c0a3f6de64e9846b6aa51e52fa810ebb74325ca5af8c31a1e9bb",
    "llama-b13800-bin-macos-arm64.tar.gz": "e161a1fbccdbb485384f97a6fde84aeff79f9de22802e675d36a60fc8f32c971",
    "llama-b13800-bin-ubuntu-26.04-s390x.tar.gz": "e3dd71af44aab7a87a9db1ba1a84c43904498172d5e871e0ba57bf1f5e531cce",
    "llama-b13800-bin-ubuntu-arm64.tar.gz": "168fa8aded1d099a6d1e08b406ac4703f6034bd9fa648b1f4ad37aa05a794517",
    "llama-b13800-bin-ubuntu-cuda-12.8-x64.tar.gz": "060ff9fad4f390588d9232588b66b35c858478b86f38256c15d90f2bf42d8b93",
    "llama-b13800-bin-ubuntu-cuda-13.5-arm64.tar.gz": "07bbafbbf503c45dad90314da5eedb4d496bdf10821085f5a8372c707f7a6ac4",
    "llama-b13800-bin-ubuntu-cuda-13.5-x64.tar.gz": "199022835f29a1a65eba68abae3a68dd013f2404dce154ce0766425e69400142",
    "llama-b13800-bin-ubuntu-openvino-2026.5.1-x64.tar.gz": "f0adac4ca7b545c133b6048651fdaf504c8138e6d2e4924c8a60fcbe8d59a994",
    "llama-b13800-bin-ubuntu-s390x.tar.gz": "bc498cb743f127fe47e6205c766e520eb54ae03bf09203c5b4032e6fc0013e33",
    "llama-b13800-bin-ubuntu-sycl-fp16-x64.tar.gz": "a3e7ae3f95aaf11d8ddd42ca73074e61f0b90450a1ae1347d54f99ff5593fc44",
    "llama-b13800-bin-ubuntu-sycl-fp32-x64.tar.gz": "c4d52c9b9985dce9d05fcafa9150df7220db801b8e2a98a0f7ec6f5b65b028de",
    "llama-b13800-bin-ubuntu-vulkan-arm64.tar.gz": "8e3a8549c684a10cf918b8110be2c1207d5e51dac722e38b2ac3d5f0845cfb76",
    "llama-b13800-bin-ubuntu-vulkan-x64.tar.gz": "2833d67e7b3ab068c9188d0713b8882784367c6ac7e8c2a515598755a0abdc35",
    "llama-b13800-bin-ubuntu-x64.tar.gz": "7c3d012802bdb004a4b0a07fdd750e6aff465504d827337c91697bec0888aa08",
    "llama-b13800-bin-ubuntu-zdnn-s390x.tar.gz": "63f90ecd3cb9286de320c73edab1bc1e4b5f031e46fd768afdf81b2e2cc35418",
    "llama-b13800-bin-win-cpu-arm64.zip": "e1ab6a6648af4219a5c99e195604529c12a17d02bcf97adb137cae4d38a894f6",
    "llama-b13800-bin-win-cpu-x64.zip": "a019e2390e76e5dcc7a09d851feff3f2cd707192878ac02ccdea655294060822",
    "llama-b13800-bin-win-cuda-12.4-x64.zip": "3f5884ac5e8ccfa069a3cac508a778cc1092ba14b6c00d972c48cb31cbcf2db5",
    "llama-b13800-bin-win-cuda-13.5-arm64.zip": "9466d8fbf7d734597445c540508945b76de7d0f24e14fc9da1cd665509ce72de",
    "llama-b13800-bin-win-cuda-13.5-x64.zip": "cec63ff14aece3512dd9c3ba8ff74d27e95b90e2303d76c2149dc2296ef6da83",
    "llama-b13800-bin-win-opencl-adreno-arm64.zip": "aa62bb1b99bc7b49f9784b43e6365dc1460eef43548d3738ce066de1361d2db9",
    "llama-b13800-bin-win-openvino-2026.5.1-x64.zip": "6fd67dc575c98521faae2d0124b1197451fc64e016aadad5c8d8c0e1cc16b913",
    "llama-b13800-bin-win-rocm-10.0-x64.zip": "2cc373aec278efc89d8f8bb8f3aa4f81375a8a6e8253f06f4fe352f48bc43fd0",
    "llama-b13800-bin-win-sycl-x64.zip": "742a5c82739be83bba5b37f9102c470fdee1fd59e223b7542cc1204a34a362b0",
    "llama-b13800-bin-win-vulkan-arm64.zip": "2fbb632f1bb571ebfe77a45572966bac8cd24ebbc5f4f8ec09ac423e699967a0",
    "llama-b13800-bin-win-vulkan-x64.zip": "cecb2f90529c985f5b77e02c87a3a676648b4389340748d8db9008f9fba46b12",
    "llama-b13800-ui.tar.gz": "106d86edcec570c038158a591b76ea0a351472a4562f687d16353d6729931e1b",
    "llama-b13800-xcframework.zip": "3fe4b998a758bdfe151681dc7a4abe48a0429dee7f24a474e581466213f2173e",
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
