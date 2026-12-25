# Graphics cards

You normally do nothing here: setup reads your graphics card and installs the matching build. LocaLM runs GGUF models with
[llama.cpp](https://github.com/ggml-org/llama.cpp), and there is one build of it per kind of card.

- [Check that the card is used](#check-that-the-card-is-used)
- [The builds](#the-builds)
- [Choose another build](#choose-another-build)
- [Pin a version or go back](#pin-a-version-or-go-back)
- [NVIDIA](#nvidia-cuda), [AMD](#amd-rocm-hip), [Intel](#intel), [Apple](#apple), [no graphics card](#no-graphics-card)
- [After a change of the graphics card](#after-a-change-of-the-graphics-card)
- [PyTorch for Hugging Face models](#huggingface-transformers-pytorch)
- [Your own llama.cpp build](#your-own-llamacpp-build)

To fit bigger models or use several cards, see [model tuning](model-tuning.md).

## Check that the card is used

```bash
localm doctor
```

Look for the line that starts with `GPU:`. On a working setup it ends with `used for inference`:

```text
GPU: CUDA0 (cuda) - used for inference
```

If it says `CPU mode only`, or that the card is not used, the lines around it say why and what to run. In the page, the same
check is under **Settings > System > Diagnostics > Run diagnostics** (Advanced view).

`localm gpus` lists the cards LocaLM sees and their memory. If you have several, it and **Settings** also name a card the installed
engine cannot use; GGUF models run without it. If it shows no memory on Linux for an Intel card or for AMD graphics
built into the processor, add yourself to the `render` group and log in again:

```bash
sudo usermod -aG render $USER
```

A card that works can still be too small for a model. LocaLM then puts as many layers on it as fit and runs the rest on the
processor, which is slower. It says so when the model loads, for example `28/40 layers on GPU, rest on CPU`. See
[models that do not fit](model-tuning.md#layers-on-the-graphics-card).

## The builds

| Build | For | What you need | Setup picks it for |
|---|---|---|---|
| `cuda` | NVIDIA cards | A recent NVIDIA driver | NVIDIA on Windows and Linux |
| `amd-rocm` | AMD RX 6000, 7000, 9000 and [others](#amd-rocm-hip), Windows only | The AMD driver | Those cards |
| `hip` | AMD RX 5000 and newer, Instinct MI100 and newer on Linux | Windows: the AMD driver. Linux: ROCm 7 or newer | Windows: chips `amd-rocm` does not cover. Linux: when ROCm 7 is installed |
| `sycl` | Intel Arc, and Intel graphics from the 11th processor generation on | Windows: the Intel driver. Linux: Intel oneAPI | Those chips on Windows |
| `vulkan` | Any AMD, NVIDIA or Intel card | A driver with Vulkan | Every other card, or when the card could not be read |
| `metal` | Apple Silicon | Nothing | Apple Silicon |
| `cpu` | Computers without a graphics card | Nothing | No card found, and Intel Macs |

Everything else a build needs is downloaded with it. You do not install the CUDA Toolkit, and on Windows no ROCm or oneAPI.

On ARM computers there are `cpu`, `vulkan` and `cuda` builds. `cuda` runs there only on Blackwell cards and newer.

## Choose another build

In the page, open **Settings > System > Updates > Inference runtime** (Advanced view). Pick a **Backend** and press the
button under it. In a terminal:

```bash
localm setup-llama --backend vulkan
```

`localm setup-llama` without a backend detects the card. If a runtime is installed that can use the card, it stays.

- On Windows, unload the models first (`localm unload`). The files cannot be replaced while a model uses them.
- LocaLM tests the new build before it keeps it. If it does not work here, you are told why and offered the Vulkan build. If
  Vulkan itself fails, you are offered the CPU build. With `--yes` that happens without a question.
- If another build had to be installed, LocaLM remembers what you chose, and `localm doctor` shows it. To try it again, add
  `--force`. To keep the installed one, name it: `localm setup-llama --backend vulkan`.
- With [network access](network.md) set to off, the download is refused unless model downloads are allowed.
- On Windows every build needs the Microsoft Visual C++ Redistributable. If it is missing, setup offers to install it.

If Vulkan works but the build for your card does not, stay on Vulkan. It only uses the normal display driver.

## Pin a version or go back

Each LocaLM release installs one fixed llama.cpp version. You can choose another one:

```bash
localm setup-llama --tag b10355     # install this version (an example) and keep it
localm setup-llama --tag latest     # follow the newest llama.cpp (not tested with LocaLM)
localm setup-llama --tag default    # back to the version of this LocaLM release
localm setup-llama --rollback       # back to the version you had before
```

The choice also holds for later updates of LocaLM, until you use `--tag default`. After an update of LocaLM that made models
slower or stopped them from loading, try `--rollback`.

The page has the same under **Inference runtime**: type a version into **Build**, or press **Roll back**. `localm doctor`
shows the installed version and whether it is pinned.

The `amd-rocm` build is the exception. Its version belongs to the LocaLM release, so a pin has no effect on it and
`--rollback` is refused.

## NVIDIA (CUDA)

Setup installs `cuda` and downloads the CUDA libraries with it. Your driver must be new enough:

| Card | Windows: the driver must support | Linux: the driver must support |
|---|---|---|
| RTX 50 series | CUDA 12.8 or newer | CUDA 12.8 or newer |
| RTX 30 and 40 series | CUDA 12.0 or newer | CUDA 12.0 or newer |
| RTX 20 and GTX 16 series | CUDA 12.4 or newer | CUDA 12.0 or newer |
| GTX 900 and GTX 10 series, Titan V | CUDA 12.4 or newer | CUDA 12.8 or newer |

With several NVIDIA cards, LocaLM takes a build that runs on all of them, if there is one for your driver. ARM computers need CUDA 13.5 or newer.

On Linux, the system must have glibc 2.34 or newer, as in Ubuntu 22.04, Debian 12 or Red Hat 9. `ldd --version` shows yours. The
CUDA files are made for glibc 2.38. On an older system LocaLM gives a few system functions in them their older names, so that they
load there; what computes stays as published. If that is not possible, LocaLM says why and uses Vulkan. ARM computers need glibc 2.38.

On some cards the first start takes longer, because the NVIDIA driver first prepares the engine for them. This happens again after
a driver update.

`nvidia-smi` shows the version your driver supports, in the top right corner. If it is too old, LocaLM uses Vulkan until you
update the driver. Then run:

```bash
localm setup-llama --backend cuda --force
```

On 64-bit Intel and AMD Linux, the CUDA build for the GTX 16, RTX 20, 30 and 40 series comes from the project
[hybridgroup/llama-cpp-builder](https://github.com/hybridgroup/llama-cpp-builder), and the CUDA libraries from PyPI. For the other
cards, both come from llama.cpp itself.

## AMD (ROCm, HIP)

### Windows

Setup reads the chip of your card and picks the build:

| Card | Build |
|---|---|
| RX 6000, 7000 and 9000 series | `amd-rocm` |
| Radeon PRO W6000 and W7000, Radeon AI PRO R9700 | `amd-rocm` |
| Radeon 740M, 760M, 780M, 840M, 860M, 880M, 890M, 8040S, 8050S, 8060S | `amd-rocm` |
| Instinct MI100 and MI200 | `amd-rocm` |
| RX 5000 series, Radeon 610M, 660M, 680M | `hip` |
| Older cards | `vulkan` |

Neither `amd-rocm` nor `hip` needs a ROCm installation or the HIP SDK on Windows. The download has everything.

### Linux

`hip` needs ROCm 7 or newer from your distribution or from [AMD](https://rocm.docs.amd.com/). It can use an older llama.cpp
version than the other builds. Without it, setup installs `vulkan`, which works with the normal driver. After you installed
ROCm:

```bash
localm setup-llama --backend hip
```

There is no `amd-rocm` build for Linux.

## Intel

On Windows, setup installs `sycl` for Arc cards and for the graphics of 11th generation processors and newer. Older Intel
graphics get `vulkan`.

On Linux, setup installs `vulkan`. If you have Intel oneAPI installed, you can try
`localm setup-llama --backend sycl`.

Graphics built into the processor use the computer's normal memory, so a model needs that much free RAM.

## Apple

On Apple Silicon, setup installs `metal`. This is experimental: running GGUF models on the Apple GPU has not been tested. If a
model fails or hangs, run it on the processor:

```bash
localm config n_gpu_layers 0
```

Intel Macs always use the processor. They get an older llama.cpp version, because newer ones have no build for them.

## No graphics card

Setup installs `cpu`. Start with a small model, such as `llama3.2-1b` or `llama3.2-3b`.

If you have a card and want to keep it free, leave the build as it is. Under **Settings > Model** (Basic view), set
**Graphics card** to **Do not use it**, or start one GGUF model with `-g 0`:

```bash
localm run llama3.2-3b --no-server -g 0
```

Images, music, video and Hugging Face models still use the card.

## After a change of the graphics card

LocaLM tells you if your new card is not used because it was set up for another one, for example: "Your RX 9070 XT is not
used: LocaLM was set up for an NVIDIA card."

On the page, press **Set up for this card**. You can go on using LocaLM while it downloads what the card needs. Then
**Restart now** exchanges the parts. With PyTorch that takes a few minutes. If you pressed **Not now**, the button
stays in Settings under **Inference runtime** (Advanced view).

In the terminal, run:

```bash
localm setup-card           # shows what it will replace and how much it downloads, then asks
localm setup-card --yes     # without the question
localm setup-card --later   # not now, and do not remind me
```

It replaces what was made for the old card: the llama.cpp build, PyTorch, the PyTorch of LocaLM's own ComfyUI, and the engine
for images and video. If the llama.cpp build is replaced, a saved **Main GPU** (Advanced view) or GPU split goes back to automatic.

If LocaLM is running, the command replaces PyTorch at the next start.

## HuggingFace Transformers (PyTorch)

GGUF models do not need PyTorch, so skip this if you only use those. You need it for models in the Hugging Face format, which
are folders of `.safetensors` files.

Setup installs PyTorch together with the builds `cuda`, `amd-rocm`, `hip`, `sycl` and `metal`, and with `vulkan` if you have an
NVIDIA or Intel card. With `cpu`, and with `vulkan` on an AMD card, you add it yourself. `localm doctor` shows if it is there.

On an Intel Mac, Hugging Face models do not work, because there is no current PyTorch for it.

Run the commands below in the LocaLM folder. They use [uv](https://docs.astral.sh/uv/getting-started/installation/). If your
terminal does not find it, setup may have put it in the folder: use `.uv\uv.exe` on Windows or `./.uv/uv` on Linux and macOS.

### Step 1: PyTorch for your card

LocaLM knows which packages your card needs and can hand them to `uv`. Replace `cuda` with the build for your card: `cuda`,
`amd-rocm` (AMD on Windows), `hip` (AMD on Linux), `sycl` (Intel) or `metal` (Apple Silicon).

Linux and macOS:

```bash
uv pip install -p .venv $(.venv/bin/python -m localm.hwdetect torch-args cuda)
```

Windows, in PowerShell:

```powershell
uv pip install -p .venv (.venv\Scripts\python -m localm.hwdetect torch-args cuda).Split(" ")
```

If `uv` reports a missing or empty package, there is no PyTorch build for your card. That is the case for RX 5000 cards on
Windows. For these cards, and for computers without a graphics card, install the one for the processor:

```bash
uv pip install -p .venv torch torchvision --torch-backend=cpu
```

### Step 2: the other packages

The last two commands add timm and open_clip, which image and CLIP models need.

Linux and macOS:

```bash
.venv/bin/python -m localm.hwdetect torch-pins --out .venv/localm-torch-pins.txt
uv pip install -p .venv -e ".[hf]" -c .venv/localm-torch-pins.txt
.venv/bin/python -m localm.hwdetect torch-coupled --out .venv/localm-torch-coupled.txt
uv pip install -p .venv -r .venv/localm-torch-coupled.txt -c .venv/localm-torch-pins.txt
```

Windows:

```powershell
.venv\Scripts\python -m localm.hwdetect torch-pins --out .venv/localm-torch-pins.txt
uv pip install -p .venv -e ".[hf]" -c .venv/localm-torch-pins.txt
.venv\Scripts\python -m localm.hwdetect torch-coupled --out .venv/localm-torch-coupled.txt
uv pip install -p .venv -r .venv/localm-torch-coupled.txt -c .venv/localm-torch-pins.txt
```

RX 6000 cards on Windows do not need this step. Their PyTorch package brings the others with it.

### If you installed with pip

Activate your environment and install PyTorch, again with the build for your card in place of `cuda`. Linux and macOS:

```bash
pip install uv
uv pip install $(python -m localm.hwdetect torch-args cuda)
```

Windows, in PowerShell:

```powershell
pip install uv
uv pip install (python -m localm.hwdetect torch-args cuda).Split(" ")
```

Then the other packages, on every system:

```bash
python -m localm.hwdetect torch-pins --out torch-pins.txt
uv pip install "localm[hf]" -c torch-pins.txt
python -m localm.hwdetect torch-coupled --out torch-coupled.txt
uv pip install -r torch-coupled.txt -c torch-pins.txt
```

On Windows with an RX 6000 card, PyTorch can only be installed from a downloaded or cloned LocaLM folder.

### PyTorch by hand

Use this if LocaLM does not recognize your card. Pick one line:

```bash
# NVIDIA up to the RTX 40 series
uv pip install -p .venv torch torchvision --torch-backend=cu126

# NVIDIA RTX 50 series, RTX PRO Blackwell, B100, B200
uv pip install -p .venv torch torchvision --torch-backend=cu130

# Intel Arc and other recent Intel graphics
uv pip install -p .venv torch torchvision --torch-backend=xpu

# AMD RX 6000 on Windows
uv pip install -p .venv -e ".[gpu]"

# AMD on Linux, for a card that is not in the table below
uv pip install -p .venv torch torchvision --torch-backend=rocm7.2

# Apple Silicon
uv pip install -p .venv torch torchvision
```

For other AMD cards, take the two values from the table and put them in place of `LIBRARIES` and `INDEX`:

```bash
uv pip install -p .venv torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0 rocm==7.13.0 rocm-sdk-core==7.13.0 LIBRARIES INDEX --no-config --reinstall-package=torch --reinstall-package=torchvision --reinstall-package=rocm --reinstall-package=rocm-sdk-core
```

| Card | System | `LIBRARIES` | `INDEX` |
|---|---|---|---|
| RX 9000, Radeon AI PRO R9700 | Windows, Linux | `rocm-sdk-libraries-gfx120x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx120X-all/` |
| RX 7000, Radeon PRO W7000, 740M, 760M, 780M | Windows, Linux | `rocm-sdk-libraries-gfx110x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx110X-all/` |
| Radeon 8040S, 8050S, 8060S | Windows, Linux | `rocm-sdk-libraries-gfx1151==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1151/` |
| Radeon 880M, 890M | Windows, Linux | `rocm-sdk-libraries-gfx1150==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1150/` |
| Radeon 840M, 860M | Windows, Linux | `rocm-sdk-libraries-gfx1152==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1152/` |
| RX 6000 | Linux | `rocm-sdk-libraries-gfx103x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx103X-all/` |
| Instinct MI200 | Linux | `rocm-sdk-libraries-gfx90a==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx90a/` |
| Instinct MI100 | Linux | `rocm-sdk-libraries-gfx908==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx908/` |

Then continue with step 2.

### Which device a Hugging Face model uses

LocaLM picks the graphics card by itself. To choose, add `--device` to `localm run`: `cuda` (also for AMD cards), `cuda:1` for
the second card, `xpu` for Intel, `mps` for Apple Silicon, or `cpu`.

## Your own llama.cpp build

Build llama.cpp with shared libraries as its
[build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) describes. Then copy the result into LocaLM:

```bash
localm setup-llama --from PATH
```

`PATH` is the folder with `llama.dll`, `libllama.so` or `libllama.dylib` and the `ggml` libraries, often `build/bin`. Use
`--url` for an archive on the web, and `--sha256` to check it.

Use a llama.cpp version close to the one `localm doctor` shows. If the two do not match, LocaLM refuses to load it.

To use a build where it is, without copying it, enter its folder under **Settings > Model > llama.cpp binary folder**
(`binary_dir`, Advanced view). For a single session, set the `LLAMA_CPP_LIB` environment variable to the folder:

```bash
export LLAMA_CPP_LIB=PATH           # Linux, macOS
```

```powershell
$env:LLAMA_CPP_LIB = "PATH"         # Windows
```

Both take precedence over the installed build, and `LLAMA_CPP_LIB` over the setting. `localm doctor` tells you when one of them
is in use.

## Mixture-of-Experts: reducing VRAM footprint

A Mixture-of-Experts model can keep part of its weights in normal memory and still run at a usable speed. LocaLM does this by
itself when such a model does not fit. The settings are in
[model tuning](model-tuning.md#mixture-of-experts-models).

## Unpinned host weights: when loading a large model freezes the desktop

If Windows freezes for seconds while a large model loads, turn on **Prevent freezing while large models load** (Advanced view). It makes reading long prompts
slower. See [model tuning](model-tuning.md#the-desktop-freezes-while-a-model-loads).
