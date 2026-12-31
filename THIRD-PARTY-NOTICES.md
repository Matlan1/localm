# Third-Party Notices

localm is licensed under AGPL-3.0-or-later (see [LICENSE](LICENSE)). It includes,
or at release time bundles, third-party components that remain under their own
licenses. The AGPL covers localm's own code, not these components. Their licenses
and copyrights are reproduced or referenced below.

## Vendored in this repository (browser assets)

Shipped under `localm/plugins/*/static/vendor/` so the GUI runs offline without a
CDN. Each keeps its own license:

| Component | Used for | License | Copyright |
|---|---|---|---|
| marked | Markdown rendering | MIT | (c) 2018-2026 MarkedJS, (c) 2011-2018 Christopher Jeffrey; its license file also carries the Markdown notice, (c) 2004 John Gruber |
| DOMPurify (`purify`) | HTML sanitizing | Apache-2.0 OR MPL-2.0 | (c) Cure53 and contributors |
| highlight.js (`highlight` + `github-dark` theme) | Code highlighting | BSD-3-Clause | (c) 2006 Ivan Sagalaev and contributors |
| KaTeX (`katex`, `auto-render`, `KaTeX_*` fonts) | Math rendering | MIT | (c) 2013-2020 Khan Academy and other contributors |
| Inter (`vendor/inter`, Latin woff2 + `OFL.txt`) | UI typeface | SIL OFL 1.1 | (c) 2016 The Inter Project Authors |
| Swagger UI (`swagger-ui-bundle.js`, `swagger-ui.css`) | The list of API calls at `/docs` | Apache-2.0 | (c) 2020-2021 SmartBear Software Inc. |
| jsQR | QR-code camera scanning (phone pairing) | Apache-2.0 | (c) Cosmo Wolfe and contributors |

Each license text sits beside the vendored files in
`localm/plugins/gui/static/vendor/`, copied unchanged from the upstream release
that is vendored: `LICENSE.marked`, `LICENSE.dompurify` (Apache-2.0) and
`LICENSE.dompurify-mpl` (MPL-2.0), `LICENSE.highlightjs`, `LICENSE.katex`,
`LICENSE.jsqr`, `LICENSE.swagger-ui` with `NOTICE.swagger-ui`, and `inter/OFL.txt`.
`swagger-ui-bundle.js.LICENSE.txt` is the license list that Swagger UI ships with its
bundle.

The TTS plugin vendors a separate browser bundle (`kokoro.min.js`) under
`localm/plugins/builtin/tts/static/vendor/`. Its components and licenses are
documented in
[`localm/plugins/builtin/tts/static/vendor/NOTICE.md`](localm/plugins/builtin/tts/static/vendor/NOTICE.md),
with each license text beside the bundle (`LICENSE.kokoro-js`,
`LICENSE.transformers-js`, `LICENSE.onnxruntime-web`, `LICENSE.espeak-ng`):

| Component | Used for | License | Copyright |
|---|---|---|---|
| kokoro-js | Kokoro text-to-speech model runner | Apache-2.0 | per upstream; text in `LICENSE.kokoro-js` |
| transformers.js (`@huggingface/transformers`) | Model loading and inference in the browser | Apache-2.0 | per upstream; text in `LICENSE.transformers-js` |
| onnxruntime-web | ONNX runtime (WebAssembly) | MIT | (c) Microsoft Corporation |
| phonemizer | Text-to-phoneme wrapper | Apache-2.0 | per upstream; covered by the kokoro-js notice |
| eSpeak NG (compiled into `phonemizer`, plus the `espeak-ng-data/` dictionaries) | Phoneme engine and non-English pronunciation dictionaries | GPL-3.0-or-later | (c) the eSpeak NG authors; text in `LICENSE.espeak-ng` |

The TTS bundle is not wholly permissive. eSpeak NG is GPL-3.0-or-later and is
compiled into `kokoro.min.js` (its WebAssembly build and `espeak-ng-data` payload),
and its five non-English dictionaries are committed beside the bundle. Section 13
of the AGPL permits combining an AGPL-covered work with a GPL-3.0 work, so the
combination is licensed, and the combined bundle carries eSpeak NG under the GPL.

The test suite carries four Gemma 4 chat templates from Google's `google/gemma-4-E2B-it` and
`google/gemma-4-31B-it` model repositories (Apache-2.0, (c) Google LLC) as test fixtures in
[`tests/fixtures/gemma4_chat_templates/`](https://github.com/Matlan1/localm/blob/master/tests/fixtures/gemma4_chat_templates/README.md). They are
not shipped in the package.

## Vendored in this repository (Python)

`localm/media/acestep_v1/vendor/` contains the ACE-Step v1 network code that the native Music backend runs: the diffusion
transformer, lyric encoder, vocoder, attention modules, and the Euler, Heun and PingPong schedulers. All of it is under Apache-2.0.

- The network modules come from [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash)
  (`acemusic/backend/step10/`), which adapts [`ace-step/ACE-Step`](https://github.com/ace-step/ACE-Step) at revision
  `74121a5d8a9af2fd651ba70869e78868442f6329`.
- The three schedulers come from `ace-step/ACE-Step` at that revision.

The upstream headers are kept. The license text beside the code is `LICENSE.ace-step`; some file headers call it `LICENSE.txt`.

| Component | Purpose | License | Copyright |
|---|---|---|---|
| ACE-Step v1 model code | Text-to-music network definitions | Apache-2.0 | (c) 2025 Timedomain Inc. and stepfun; (c) 2024 The HuggingFace Team (transformer and attention modules); (c) 2024 Stability AI, Katherine Crowson and The HuggingFace Team (schedulers) |

## Bundled at release time (native inference binaries)

The `localm-llama-runtime` package carries native inference binaries. They are not in this repository; `localm setup-llama` downloads
them. It also puts their license files into the runtime's `lib/` folder, so an installer or release that ships these binaries ships
the license texts too:

- The upstream `LICENSE` becomes `LICENSE.llama-cpp`. If the archive has none, localm writes its own copy of the MIT notice.
- Any other license file keeps its own name. Upstream's Windows archives carry `LICENSE-LLVM-OpenMP`, kept as `LICENSE.llvm-openmp`.
- An archive added later, such as the CUDA runtime, never replaces a license file that is already there.

On x64 Linux with glibc 2.34 to 2.37, LocaLM changes the CUDA builds of llama.cpp it downloads: it gives a few system functions in the
files (such as `strtol` and `sscanf`) their older names and versions. No program code in them is changed, and NVIDIA's own libraries stay
as they are. The file `.localm-adapted` beside them lists the changed files with their sha256 before and after.

| Component | License |
|---|---|
| llama.cpp | MIT (c) 2023-2026 The ggml authors |
| ggml | MIT (c) 2023-2026 The ggml authors |
| AMD ROCm runtime libraries (GPU builds) | Permissive (MIT / BSD-style); see AMD's distribution |
| LLVM OpenMP runtime (`libomp`, upstream Windows builds) | Apache-2.0 WITH LLVM-exception; kept beside it as `LICENSE.llvm-openmp` |
| libgomp (GCC's OpenMP runtime, Linux; from Debian's `libgomp1` package) | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1; `setup-llama` writes the notice beside it as `LICENSE.libgomp` |
| libstdc++ (GCC's C++ library, only on a Linux with an older one; from Debian's `libstdc++6` package) | GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1; `setup-llama` writes the notice beside it as `LICENSE.libstdcxx` |

Two more native runtimes are downloaded from their upstream releases at the user's request. This repository does not redistribute
them, and localm adds or removes no license file:

- stable-diffusion.cpp (MIT; `localm setup-sdcpp`), loaded into a localm worker process. Its archive carries
  `stable-diffusion.cpp.txt` and `ggml.txt`, both MIT texts.
- KoboldCpp (AGPL-3.0; `localm setup-music`), run as a separate program, see the arm's-length section below. It carries `LICENSE.md`
  (AGPL-3.0) and a `vendor_licenses/` folder.

The NVIDIA CUDA runtime libraries (cudart and cuBLAS) are proprietary, not open source. They are not part of this repository, and
NVIDIA's CUDA license terms apply to them. They are downloaded only when the user picks a CUDA build
(`localm setup-llama --backend cuda`, `localm setup-sdcpp --backend cuda`):

- On Linux from NVIDIA's own PyPI packages: `nvidia-cuda-runtime`, `nvidia-cublas` and their `-cu12` variants, which declare
  `LicenseRef-NVIDIA-Proprietary`. Each package's license file stays beside the libraries as `LICENSE.<package>`, for example
  `LICENSE.nvidia-cublas-cu12`.
- On Windows, and for llama.cpp on Linux ARM64 and for some cards on Linux x64, from the `cudart` bundle of the upstream llama.cpp or stable-diffusion.cpp release.
  These bundles carry no license file, so localm writes `LICENSE.nvidia-cuda` beside the libraries. It names
  [NVIDIA's CUDA license](https://docs.nvidia.com/cuda/eula/index.html).

## Python dependencies (installed from PyPI)

localm declares its Python dependencies in `pyproject.toml`. pip or uv installs them from PyPI (the AMD ROCm packages from AMD's own
index). They are not part of this repository, the release zip, the wheel or the sdist, so their license texts are not reproduced
here.

The Docker image (`ghcr.io/matlan1/localm`) is different. It contains the installed dependencies, uv, the llama.cpp runtime and, in
the `cuda` and `cuda13` images, NVIDIA's CUDA runtime libraries. It carries their license texts:

- localm's `LICENSE` and this file: `/usr/share/doc/localm/`
- uv: `/usr/share/doc/uv/`
- each Python package: its `.dist-info` folder under `/opt/venv`
- llama.cpp and NVIDIA: beside the runtime libraries, as described above
- Ubuntu packages: `/usr/share/doc/<package>/`

Most dependencies are permissive (MIT / BSD / Apache-2.0 / HPND / ISC / PSF / OLDAP-2.8). The exceptions follow. An extra is an
optional set of packages, such as `localm[voice]`.

### MPL-2.0

| Package | License | Installed with |
|---|---|---|
| `certifi` | MPL-2.0 | every install |
| `tqdm` | MPL-2.0 AND MIT | every install, through `huggingface-hub` |
| `hypothesis` | MPL-2.0 | `dev` (tests only) |
| `pathspec` | MPL-2.0 | `docs`, through `mkdocs` |

### LGPL

| Package | License | Installed with |
|---|---|---|
| `zeroconf` | LGPL-2.1-or-later | every install |
| `num2words` | LGPL | `gpu`, `hf` |
| `easydict` | LGPL-3.0-only | `gpu`, `hf` |
| `soxr` | LGPL-2.1-or-later | `gpu`, `hf`, through `librosa` |
| `frozendict` | LGPL-3.0-only | `gpu`, `hf`, through `x-transformers` |
| `PyQt6-Qt6`, `PyQt6-WebEngine-Qt6` | LGPL v3 | `desktop` on Linux |

### GPL

| Package | License | Installed with |
|---|---|---|
| `PyQt6`, `PyQt6-WebEngine` | GPL-3.0-only | `desktop` on Linux, through `pywebview[qt]` |
| `Distance` | GPL (its license file is version 2) | `gpu`, `hf`, through `g2p-en` |

Riverbank Computing also sells `PyQt6` and `PyQt6-WebEngine` under a commercial license. `setup.sh` and `setup.bat` install the
`desktop` extra only if you choose the app window.

### Libraries inside other packages

These packages are permissive themselves, but the files on PyPI contain libraries under other terms:

| Package | Contains | Installed with |
|---|---|---|
| `av` (PyAV, BSD-3-Clause) | FFmpeg (LGPL-3.0-or-later), libx264 and libx265 (both GPL-2.0-or-later) | `voice`, `gpu`, `hf` |
| `decord` (Apache-2.0) | FFmpeg with GPL parts. The Windows build names GPL-3.0-or-later as its license. The Linux build calls itself "nonfree and unredistributable". | `gpu`, `hf` on x64 Windows and Linux |
| `opencv-python-headless` (Apache-2.0) | FFmpeg (LGPL-2.1) | `gpu`, `hf` |
| `soundfile` (BSD-3-Clause) | libsndfile (LGPL-2.1) | `audio`, and `gpu` and `hf` through `librosa` |
| `scipy` (BSD-3-Clause) | GCC runtime library (GPL-3.0-or-later WITH GCC-exception-3.1) | `gpu`, `hf` |

### Proprietary

On Linux, PyTorch from PyPI depends on NVIDIA's CUDA packages, such as `nvidia-cublas`. They are proprietary
(`LicenseRef-NVIDIA-Proprietary`). The `hf`, `gpu` and `grammar` extras bring PyTorch if it is not installed
yet. The `exllama` plugin downloads its own PyTorch with NVIDIA's CUDA packages, ExLlamaV3 (MIT)
from its GitHub release, sentencepiece (Apache-2.0), protobuf (BSD-3-Clause) and zig (MIT), each pinned by sha256 in the plugin's requirements file.

On Windows the plugin downloads `triton-windows` from PyPI in place of zig and NVIDIA's separate packages, also pinned by sha256. The
package is MIT licensed. It contains the Tiny C Compiler (`tcc.exe`, `libtcc.dll`), for which it names no license; the TinyCC project's
is LGPL-2.1. It also contains files of NVIDIA's CUDA toolkit (`ptxas.exe`, `cuda.h`, `cuda.lib`, `libdevice.10.bc`), whose header calls
them proprietary. The PyTorch for Windows from pytorch.org contains NVIDIA's CUDA libraries.

### Not confirmed

`rocm`, `rocm-sdk-core` and `rocm-sdk-libraries-gfx103x-all` (the `gpu` extra on Windows) come from AMD's package index
(<https://repo.amd.com/rocm/whl/>). Their package metadata names no license. Check AMD's ROCm terms if you rely on them.

### What this means

localm uses each package above unmodified, as a separate package that pip or uv installs. MPL-2.0 and the LGPL are weak copyleft
licenses. For localm they ask only that the upstream license notices are kept.

The GPL is a strong copyleft license. Whether a build that includes the `desktop`, `gpu`, `hf` or `voice` extra may be passed on under
localm's AGPL-3.0-or-later is a legal question that this file does not answer. Get your own advice before you distribute such a build.

`tree-sitter` and its grammar packages (`tree-sitter-bash`, `tree-sitter-powershell`, `tree-sitter-c`, `-c-sharp`, `-cpp`, `-fsharp`, `-go`, `-java`, `-javascript`, `-kotlin`, `-php`,
`-python`, `-ruby`, `-rust`, `-scala`, `-swift`, `-typescript`) and `pyflakes` are MIT licensed. `psutil` is BSD-3-Clause.

## Arm's-length tools (not bundled, linked, or redistributed)

localm works with some external programs over HTTP or as separate processes, for example:

- ComfyUI (GPL-3.0; image, music and video generation)
- the ComfyUI-GGUF node (Apache-2.0)
- KoboldCpp (AGPL-3.0; native music)

The user installs these programs, or localm downloads them unmodified from upstream on request. They are not bundled, linked
(statically or dynamically), or redistributed by localm, so their licenses (including
GPL / AGPL) do not extend to localm or its users.
