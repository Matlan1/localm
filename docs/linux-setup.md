# Linux and macOS

[Install LocaLM](install.md#linux-and-macos) has the steps. This page has what is special on Linux, on a Mac, in WSL and in a
virtual machine.

- [Before you install](#before-you-install)
- [Older Linux systems](#older-linux-systems)
- [Start LocaLM](#start-localm)
- [Graphics cards on Linux](#graphics-cards-on-linux)
- [PyTorch on Linux](#pytorch-on-linux)
- [macOS](#macos)
- [WSL2 and virtual machines](#wsl2-and-virtual-machines)

## Before you install

You need `git` and `curl`. Setup brings its own Python and does not use `sudo`.

The one-line installer uses `~/localm`. To install somewhere else, set `LOCALM_DIR` on the `bash` side of the pipe:

```bash
curl -fsSL https://raw.githubusercontent.com/Matlan1/localm/master/install.sh | LOCALM_DIR=~/apps/localm bash
```

## Older Linux systems

The engines for text, pictures and video need a Linux with glibc 2.34 or newer, as in Ubuntu 22.04, Debian 12 or Red Hat 9.
`ldd --version` shows yours. On an older system LocaLM says so before it downloads an engine.

Some engines are made for glibc 2.38. On a system between the two, LocaLM gives a few system functions in their files their older
names, so that they load there. What computes stays as published. `localm doctor` shows when the text engine was adapted.

On ARM64 the [app window](native-app.md) needs glibc 2.39 or newer, as in Ubuntu 24.04.

On Red Hat Enterprise Linux 9, Rocky Linux 9 and AlmaLinux 9 the system's C++ library is older than the engines need. LocaLM then
downloads a newer one and puts it beside the engine. Your system stays as it is.

## Start LocaLM

Run these in the LocaLM folder:

```bash
./localm-launcher.sh           # the launcher window
./localm.sh gui                # the page in your browser
./localm.sh run llama3.2-3b    # chat in the terminal
```

`./localm.sh` takes the same commands as `localm`. To type `localm` in any folder, answer yes when setup asks about it. Setup then
links it into `~/.local/bin`. The one-line installer does not ask. Run `bash setup.sh` in the LocaLM folder afterwards and choose
**Install again / repair**.

On a computer without a desktop, use `./localm.sh gui --no-browser`. [Phone](phone.md) explains how to open the page from another
device.

If the launcher says that Tk is missing, install the package it names, for example `sudo apt install python3-tk`.

## Graphics cards on Linux

Setup picks the build for your card. The drivers have to come from your system:

| Card | What you install | Build setup picks |
|---|---|---|
| NVIDIA | The NVIDIA driver. The CUDA Toolkit is not needed. | `cuda` |
| AMD, with ROCm 7 or newer | The ROCm runtime | `hip`, if it supports your card, else `vulkan` |
| AMD, without ROCm 7 | The Vulkan driver, usually part of Mesa | `vulkan` |
| Intel | The Vulkan driver, usually part of Mesa | `vulkan` |

If you install ROCm later, run setup's choice again:

```bash
./localm.sh setup-llama --force
```

The project has not tested the `hip` build on a Linux computer with an AMD card. If it fails, use
`./localm.sh setup-llama --backend vulkan`.

An Intel card can also use the `sycl` build, which needs Intel's oneAPI runtime on the system.

Pictures and video on an NVIDIA card use NVIDIA's Vulkan driver. On a system without a desktop it needs `libvulkan1`, `libgl1`,
`libegl1` and `libxext6` (Debian, Ubuntu), or `vulkan-loader`, `libglvnd-glx`, `libglvnd-egl` and `libXext` (Fedora, Rocky).
Without them LocaLM makes pictures on the processor and names the missing ones.

On ARM64 there are `cpu`, `vulkan` and `cuda` builds. The `cuda` one is only for NVIDIA cards of the Blackwell generation or
newer.

If a message names a missing `.so` file, install the package that contains it and run `./localm.sh setup-llama --force`. For
`libvulkan.so.1` that is `libvulkan1` on Debian and Ubuntu.

[Graphics cards](gpu-setup.md) has the details, and how to use a llama.cpp you built yourself.

## PyTorch on Linux

Only Hugging Face models that are not GGUF need PyTorch. Setup installs it if your build and card have one. It does not install it
with the `cpu` build, or with the `vulkan` build on an AMD card.

This prints the packages for an AMD card. Use `cuda` in place of `hip` for NVIDIA:

```bash
.venv/bin/python -m localm.hwdetect torch-args hip
```

Put what it prints after `uv pip install -p .venv`, as in this example. With the recommended setup, `uv` is in the LocaLM folder:

```bash
./.uv/uv pip install -p .venv torch torchvision --torch-backend=rocm7.2
./.uv/uv pip install -p .venv -e ".[hf]"
```

The extra `localm[gpu]` is Windows-only. On Linux it does not install PyTorch for your card.
[PyTorch for your card](gpu-setup.md#huggingface-transformers-pytorch) lists all the variants.

## macOS

LocaLM needs macOS 14 or newer on Apple Silicon and macOS 13.3 or newer on an Intel Mac.

macOS support is experimental. Answers computed on the Apple graphics processor (Metal) are not tested by the project.

| Mac | Build |
|---|---|
| Apple Silicon | `metal` |
| Intel | `cpu`, from an older llama.cpp release, because newer ones have no build for Intel Macs. The newest models may not load. |

- Start LocaLM with `./localm-launcher.sh` or `./localm.sh gui`. Setup creates no app and no entry in Applications.
- If models fail or hang on Apple Silicon, run them on the processor:

  ```bash
  ./localm.sh config n_gpu_layers 0
  ```

  `setup-llama --backend cpu` does not do this. It installs the same build as `metal`.
- Setup installs PyTorch on Apple Silicon. On an Intel Mac, Hugging Face models that are not GGUF do not work, because there is no
  current PyTorch for it.
- If the launcher says that Tk is missing, run `brew install python-tk`.

## WSL2 and virtual machines

**WSL2:** Install LocaLM in the Linux file system, for example in `~/localm`. In a folder under `/mnt/c` the install can end up
without the `localm` command.

An NVIDIA card works in WSL2 with the driver installed in Windows. ROCm for AMD cards is experimental there. You can also install
LocaLM directly in Windows.

**Virtual machines:** VMware, VirtualBox and Hyper-V show the guest a virtual display adapter, so LocaLM runs on the processor. To
use the real card, the host must hand it over with PCI passthrough.
