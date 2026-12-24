# Install LocaLM

Setup detects your graphics card, installs the matching build, and downloads its own Python. Everything can stay in one folder.

- [Windows](#windows)
- [Linux and macOS](#linux-and-macos)
- [With pip](#with-pip)
- [Docker](#docker)
- [By hand](#by-hand)

## What you need

- Windows or Linux. macOS works but is experimental ([details](linux-setup.md#macos)).
- An internet connection for setup and for downloading models.
- Disk space. For most graphics cards, setup also installs PyTorch, which takes several GB. The smallest starter model takes about
  0.8 GB, larger ones 5 to 10 GB and more.
- A graphics card is optional. Without one, models run on the processor, which is slower. See [graphics cards](gpu-setup.md).

## Windows

1. Download `localm-<version>.zip` from the [latest release](https://github.com/Matlan1/localm/releases/latest).
2. Unpack it into a folder of its own, on a drive of this computer. LocaLM stays in that folder. Setup does not run from a
   network folder.
3. Double-click `setup-gui.bat` and follow the window. The recommended choices are already picked.
4. When it is done, let it start LocaLM, or use the shortcut.

If you prefer a console, double-click `setup.bat` instead. It asks the same questions, and Enter takes the recommended answer.

If setup says that the Microsoft Visual C++ Redistributable is missing, let it install that. The GPU and CPU builds need it.

You can also use Git:

```powershell
git clone https://github.com/Matlan1/localm.git
cd localm
.\setup.bat
```

## Linux and macOS

You need `git` and `curl`. This installs the current development version into `~/localm` and takes the recommended answer to every
question:

```bash
curl -fsSL https://raw.githubusercontent.com/Matlan1/localm/master/install.sh | bash
```

To answer the questions yourself, run setup from a clone:

```bash
git clone https://github.com/Matlan1/localm.git
cd localm
bash setup.sh          # in the terminal
./setup-gui.sh         # or in a window
```

To install a release, clone its tag. The [releases page](https://github.com/Matlan1/localm/releases) lists them:

```bash
git clone --depth 1 --branch vVERSION https://github.com/Matlan1/localm.git
```

[Linux and macOS](linux-setup.md) covers drivers, WSL, and what differs on a Mac.

## What setup asks

| Question | Recommended | Meaning |
|---|---|---|
| Python tooling | Portable | Python and its packages stay in the LocaLM folder. **Shared** uses the normal place in your user profile. |
| Where data lives | `home` in the LocaLM folder | Models, chats and settings go there. A custom path can be on another drive. See [your data](data.md). |
| How the page opens | Browser tab | Or its own [app window](native-app.md). |
| Build | The one for your card | Any other build for your system can be picked too. |
| Shortcut or menu entry | LocaLM launcher | The launcher lets you choose between page, terminal chat, server and coder. Not on macOS. |
| `localm` in every terminal | No | Yes puts the `localm` command on your PATH. |
| Plugins | Coder, Knowledge, web search, read aloud | You can change this later on the Plugins page. |

## Check that it works

Run this in the LocaLM folder. It reports Python, the llama.cpp build, your graphics card and its memory:

```powershell
.\localm.bat doctor
```

```bash
./localm.sh doctor
```

If a line says something is missing, it also says how to fix it. For anything else see [troubleshooting](troubleshooting.md).

Next: [first steps](quickstart.md).

## With pip

This installs LocaLM into a Python environment you manage. You need Python 3.12; other versions do not work.

Choose a data folder first. Without `LOCALM_HOME`, models and chats are stored inside the Python environment and are deleted
with it.

```bash
export LOCALM_HOME=~/localm-data            # Linux, macOS: add this line to your shell profile
```

```powershell
setx LOCALM_HOME "$env:USERPROFILE\localm-data"    # Windows: then open a new terminal
```

Then install LocaLM and the build for your graphics card:

```bash
pip install localm
localm setup-llama
```

`localm plugin setup` lets you pick plugins, and `localm make-launcher` builds the `LocaLM` program for Windows and Linux.

To run Hugging Face models that are not GGUF, also install [PyTorch for your card](gpu-setup.md#huggingface-transformers-pytorch).

## Docker

There are images for the processor, Vulkan and NVIDIA. They run the API server, and the page if you ask for it. See
[Docker](docker.md).

## By hand

Use this if you want to control every step. It needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and a clone.

```bash
git clone https://github.com/Matlan1/localm.git
cd localm
uv venv --python 3.12 .venv
uv pip install -p .venv -e ".[coder,voice,monitor]"
.venv/bin/localm setup-llama
```

On Windows the last line is `.venv\Scripts\localm setup-llama`.

To keep uv's Python and downloads in the clone as well, run this in the clone before the first `uv` command.

Linux and macOS:

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.python" UV_CACHE_DIR="$PWD/.cache" UV_PYTHON_PREFERENCE=only-managed
```

Windows, in PowerShell:

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.python"
$env:UV_CACHE_DIR = "$PWD\.cache"
$env:UV_PYTHON_PREFERENCE = "only-managed"
```

Do not install LocaLM with `uv tool install`. It allows one LocaLM per user, and a second one replaces the first.

### Extras

An extra is a set of Python packages for one feature. `localm plugin install NAME` installs the extra a plugin needs, so you
only need this table for a pip or manual install, for example `pip install "localm[coder,rag]"`.

The defined extras are:

| Extra | What it adds |
|---|---|
| `coder` | The coding agent. It needs no further packages. |
| `rag` | Knowledge. It needs no further packages. |
| `voice` | Speech to text for the microphone button (Whisper, on the processor) |
| `browser` | A browser the coding agent can drive. Also run `localm setup-browser`. |
| `desktop` | An app window for `localm gui` |
| `monitor` | The hardware display in the status bar |
| `hf` | Hugging Face models that are not GGUF. Install PyTorch for your card first. |
| `gpu` | The same for AMD RX 6000 cards on Windows, with PyTorch included. Only in a downloaded or cloned LocaLM folder, not with pip. |
| `audio` | Audio as input for Hugging Face models |
| `grammar` | Structured output for Hugging Face models |
| `exllama` | EXL2 and EXL3 models, on Linux with an NVIDIA card and the CUDA toolkit. Install it together with `hf`. |
| `cpu` | Nothing. It marks an install as processor-only. |
| `dev` | Tools for working on LocaLM itself |
| `docs` | Tools for building this documentation as a website |

Not every plugin needs an extra. Images, video and music download what they need on first use.

## Verify a download

Each release has a signature beside its zip. [Verifying a release](security.md#verifying-a-release) shows how to check it.
