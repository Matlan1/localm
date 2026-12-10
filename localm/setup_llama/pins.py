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
    "b1400/llama-b1400-windows-rocm-gfx103X-x64.zip"
)


# sha256 of the DEFAULT_URL asset, used when the release lookup is unavailable.
# Named rather than repeated inline so the URL and its pin cannot drift apart.
DEFAULT_URL_SHA256 = (
    "08cc3c83d68b571256c7e5e9bc200ba3c62b50e59b224650e2ea99d02c618f4c"
)


# The lemonade-sdk release tag DEFAULT_URL points at. The struct layouts it
# carries are bound by inference/backends/llamacpp/_structs.py and _abi.py,
# which bind every layout from lemonade b1288 on, so an already-provisioned
# runtime keeps working. (b1xxx here are lemonade-sdk tags, NOT ggml-org ones -
# the two schemes collide; see inference/backends/llamacpp/_structs.py.)
_ROCM_TAG = "b1400"


# The upstream llama.cpp release built from the SAME commit as _ROCM_TAG. Its
# Windows CPU archive supplies the SIMD (AVX2/AVX-512) ggml-cpu variants the
# amd-rocm build lacks: that build compiles its CPU backend with every x86
# instruction-set option off. The variant binds to that build's ggml-base, so
# this must name the upstream release of _ROCM_TAG's commit. See
# localm/setup_llama/rocm_cpu.py.
_ROCM_CPU_TAG = "b13029"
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
_PINNED_TAG = "b13029"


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
    "llama-b13029-bin-ubuntu-cuda-13-x64.tar.gz": "8e9bea27ed35c171efb4ae546fff7fb21527629dad9bbb0804116ab9430eb5c2",
    "llama-b13029-bin-ubuntu-cuda-x64.tar.gz": "867d0907098e94d8c84a96c91ac6ae533e9c52f0caf2e6f9bcca71252167e170",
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
    # tag b13029 upstream assets (_PINNED_TAG). The three cudart bundles carry no
    # tag in their names and upstream re-uploads the same file each release.
    "cudart-llama-b13029-bin-ubuntu-cuda-12.8-x64.tar.gz": "08802b1604d866f9f3daccb87f119c82b306cd767ac21e888f8a9aaab45a3984",
    "cudart-llama-b13029-bin-ubuntu-cuda-13.5-arm64.tar.gz": "3bbc33ab5f2d3c98c8a6337e49dbf42c403482fcdba2c59555516d58bffd28ad",
    "cudart-llama-b13029-bin-ubuntu-cuda-13.5-x64.tar.gz": "ed246d441336369a9856b5ea585b675e8437383bb33d444a01b445407a28d6e1",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-b13029-bin-android-arm64-snapdragon.tar.gz": "78d4b4a0b763e516a9573353b94262b0fea8128ab1c741378823c2fe3e46dcd5",
    "llama-b13029-bin-android-arm64.tar.gz": "c703891376fb1311b460af3acad3f6548457a805b1887b8028369ef4460e6b1f",
    "llama-b13029-bin-linux-arm64-snapdragon.tar.gz": "bff338d5888d03101732bbe5e473fd10fe0b607514c81902839cd2e1da583663",
    "llama-b13029-bin-macos-arm64.tar.gz": "41b1fb14a092b2bc4d8670338b062f23a45bbfcbc4baadbb500773b36aac485f",
    "llama-b13029-bin-macos-x64.tar.gz": "165438cf0cafbb5c91ac8b5a8abc2a3e6a0c32e652a862d5b4325487be49f8f2",
    "llama-b13029-bin-ubuntu-26.04-s390x.tar.gz": "c1e76edce820faafc4d1f13d9fe742a70806cfbe7b4ffd32e6649a1f0494da51",
    "llama-b13029-bin-ubuntu-arm64.tar.gz": "91a291a44947329e556f40a2c2d1f6e2f7153550eeefc8f8766ff3dc13e02587",
    "llama-b13029-bin-ubuntu-cuda-12.8-x64.tar.gz": "0b42ab9914f57f116e77fe9ef47add17561f56a9dbb26ea1b11e0d78745ac829",
    "llama-b13029-bin-ubuntu-cuda-13.5-arm64.tar.gz": "02d3b14e046a35135a59c249e1c8491aabb66ac15c95c45ec187e658e8e2db5c",
    "llama-b13029-bin-ubuntu-cuda-13.5-x64.tar.gz": "30b70d0bf0de7859b334bf998c00aef7f49d0f28447e727730008afef77d81fe",
    "llama-b13029-bin-ubuntu-openvino-2026.5-x64.tar.gz": "9eacc2f67fe865038a48447214b6baa97d63fd318047aa8e7d97a2f0b2d7a0bf",
    "llama-b13029-bin-ubuntu-rocm-10.0-x64.tar.gz": "51eb79beb548b144eb874b60c112993224f7ba723ed1b634791aff71e80a1b0f",
    "llama-b13029-bin-ubuntu-s390x.tar.gz": "75768a3e759944c855f2eab523a80363f12355a25a61aa31bf4a516ec8c3e649",
    "llama-b13029-bin-ubuntu-sycl-fp16-x64.tar.gz": "138e86205a39e0787dddd20f004bea39deea8d8f9098106631413aca28b44505",
    "llama-b13029-bin-ubuntu-sycl-fp32-x64.tar.gz": "782ea66438e42ba6069df6f36c62ecbca2d59b8d06062d37615eb88e4c307414",
    "llama-b13029-bin-ubuntu-vulkan-arm64.tar.gz": "a7b2716e6a64b0a4da07706607ee55ce538cd8f076fe0b0a6b529e4661ce83a1",
    "llama-b13029-bin-ubuntu-vulkan-x64.tar.gz": "ef2a06a05a4efad5ddcd24103c9b028e2f85be4e119f081c3bc2a388e992a983",
    "llama-b13029-bin-ubuntu-x64.tar.gz": "5ee3d4fd5372d912e7608556864ca66640d1d61bd5be8739a602f2626f5e5201",
    "llama-b13029-bin-ubuntu-zdnn-s390x.tar.gz": "7f0c55b0d199e8dac8fb30918bf0c2e990b4e85c5e3e794096b5c15712d2579e",
    "llama-b13029-bin-win-cpu-arm64.zip": "f300591ca786026a592dab0bed218caa028b8f8e21f87198fdb904df00dfe4bd",
    "llama-b13029-bin-win-cuda-12.4-x64.zip": "32a42f8b89dac708f02edcea5c39eeef31c61cd671c7dd2c72bec6ef0f040a8e",
    "llama-b13029-bin-win-cuda-13.5-arm64.zip": "9769943bb64328064fe25b4a4208f8d8daa5070dd9ab83184dcd4575a0250545",
    "llama-b13029-bin-win-cuda-13.5-x64.zip": "f004dcf066a749f7b0c3faaef7c6190d346488123cd9199a6a5cca4c6c084345",
    "llama-b13029-bin-win-opencl-adreno-arm64.zip": "1262a338ac72ff659ef72532c33193692a8cbbb9e06e5e54d1ae121947c992ad",
    "llama-b13029-bin-win-openvino-2026.5-x64.zip": "f3da8614628c3c5ba48a04807eaaf4abc50de6d4d18b0956b1fb9c48f2348e3b",
    "llama-b13029-bin-win-rocm-10.0-x64.zip": "68c88a1b9ab429238809fbc480e5f691c9cfd1eb7ec901dd14884543bc399197",
    "llama-b13029-bin-win-sycl-x64.zip": "4da86994331f5fb5af5129db8e8a95c9c3fd74e3bb3c7b2f54e06d9d8368981d",
    "llama-b13029-bin-win-vulkan-arm64.zip": "62cd6f21053700ddeb59f6d758b80956774de884321cb91e6d9ccd7623b07beb",
    "llama-b13029-bin-win-vulkan-x64.zip": "691fdff692b3c960f94c4fec56fe482d03ab7e1a7df7fe0d1fbe5d438131f36f",
    "llama-b13029-ui.tar.gz": "32d103db954da8cf9b1dd661a3d12f6ee34a3f2ccfb049bbc2d1a29541fa2330",
    "llama-b13029-xcframework.zip": "4aed067a1db237cda279a9f607fec6029289265af40fbe6652196a626eb9d995",
    # tag b1400 ROCm assets (llama.cpp abc7f6f2dc17, ROCm 10.4.0a20261206)
    "llama-b1400-windows-rocm-gfx103X-x64.zip": "08cc3c83d68b571256c7e5e9bc200ba3c62b50e59b224650e2ea99d02c618f4c",
    "llama-b1400-windows-rocm-gfx110X-x64.zip": "85a69243b4a1db293076120d160510ced60392e21ebb229b37215c0c4b64ac25",
    "llama-b1400-windows-rocm-gfx1150-x64.zip": "afd27eb698ee438cdef61d3e496eba5cbadefada8f9594084b0af0e91b828620",
    "llama-b1400-windows-rocm-gfx1151-x64.zip": "f4764363d8bc297681f8714d0f5408d7e7c3855e0d87a19da112c0a1a5d7c1e3",
    "llama-b1400-windows-rocm-gfx1152-x64.zip": "ddea5ee3bf6640fe1d5cbfa62482991c0d960a24820264e07d3328aa5e8886e5",
    "llama-b1400-windows-rocm-gfx1153-x64.zip": "624cb1069c75540a60cd9b7429b1c5bfbce9809dd12ed36212b4a18b10fbb231",
    "llama-b1400-windows-rocm-gfx117X-x64.zip": "bbff7bee14315da64198f0fd3711fc2fe9a34c5e6cc9745fb25f730c76d094fd",
    "llama-b1400-windows-rocm-gfx120X-x64.zip": "8f14eb2cbe24c04d04c28a2d56c2824baa4537fd9a28273081cf1d710a676c3e",
    "llama-b1400-windows-rocm-gfx908-x64.zip": "9f7031890e514ce37ee850d3ff3ecc68aeb5d445e10ce82f697c9446c65fd823",
    "llama-b1400-windows-rocm-gfx90a-x64.zip": "c4777946f408d7e29b536d5eb37b38f10e5a3491b1b4621a247f6ff30618014b",
    "llama-b1400-ubuntu-rocm-gfx103X-x64.zip": "84c3f087413a4d0a97fe2d05ee6faa8cd094212a7da35e95008afbfcd242527c",
    "llama-b1400-ubuntu-rocm-gfx110X-x64.zip": "be5f3412cfa2c26817c289e16b29f3f48922703ee3547b2b28e9fb157a00225b",
    "llama-b1400-ubuntu-rocm-gfx1150-x64.zip": "df30454e4a1ead64e1ac791eb6555ba036f9958f857b1e980897df11eaac8d8f",
    "llama-b1400-ubuntu-rocm-gfx1151-x64.zip": "9de19078925c6896ba6a7af90e4d00d6bfa6603e027bcb67414137e2bd6d266f",
    "llama-b1400-ubuntu-rocm-gfx1152-x64.zip": "a2789b9baff0c17187c1cc98c323bfd3a397208e0338bec093a9eee63ae8aa5e",
    "llama-b1400-ubuntu-rocm-gfx1153-x64.zip": "e14bda2ddc36550494092bb2e8274bbf7aa8b9b2798218654434bdcd199bd9e4",
    "llama-b1400-ubuntu-rocm-gfx117X-x64.zip": "98f788e28f2fb5143dbf8699b305314f71bb0f818b8bc00100562ebb336f2daf",
    "llama-b1400-ubuntu-rocm-gfx120X-x64.zip": "ace99d86d23e589e608c1c7e2fee56d6cd63e6fd471bd793566bc9536f743836",
    "llama-b1400-ubuntu-rocm-gfx908-x64.zip": "f4630886d5955065462e17d55c116166c747d50ee1d7ad72fddde2cee51b4e0e",
    "llama-b1400-ubuntu-rocm-gfx90a-x64.zip": "bad7e574cc40dd5819f028c082eeac718af82ccf7051481223158dfcfff25488",
    # tag b13029 upstream Windows CPU archive (_ROCM_CPU_ASSET), the amd-rocm
    # build's SIMD CPU backend
    "llama-b13029-bin-win-cpu-x64.zip": "00621ea2cae203cc70867d001d800ae1dadbbf047fb46a857732514bbab58501",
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
