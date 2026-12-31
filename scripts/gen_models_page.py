#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write docs/models.md, the list of every model kind localm runs, from localm's own tables.

    python scripts/gen_models_page.py           # rewrite docs/models.md (reads llama.cpp's
                                                # architecture list at the pinned tag online)
    python scripts/gen_models_page.py --check   # exit 1 when docs/models.md is out of date

``COVERED`` names every builtin plugin, inference backend and media runtime and the page
section that covers it; tests/test_models_page.py fails when one exists that is not named.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from localm import voice  # noqa: E402
from localm.inference import embedder  # noqa: E402
from localm.inference.backends import _hf_worker  # noqa: E402
from localm.inference.backends.llamacpp import _api, _drafting, mtmd_gen  # noqa: E402
from localm.media.koboldcpp import models as kobold  # noqa: E402
from localm.media.sdcpp import families  # noqa: E402
from localm.model_manager import folder_code, gguf, registry, unsupported  # noqa: E402
from localm.plugins.builtin.voice import audio_model  # noqa: E402
from localm.setup_llama import pins  # noqa: E402

PAGE = REPO / "docs" / "models.md"
ARCH_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/{tag}/src/llama-arch.cpp"
_ARCH_RE = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([^"]+)"\s*\}')
_ARCH_LINE = re.compile(r"^<!-- llama\.cpp architectures at (\S+): (.*) -->$", re.M)

# Every builtin plugin, inference backend and media runtime, and where the page covers it
# (None: it runs no model of its own).
COVERED = {
    "plugins/builtin/chat": None, "plugins/builtin/coder": None, "plugins/builtin/jobs": None,
    "plugins/builtin/browser": None, "plugins/builtin/web": None, "plugins/builtin/mcp": None,
    "plugins/builtin/rag": "Embeddings and rerankers", "plugins/builtin/memory": "Embeddings and rerankers",
    "plugins/builtin/exllama": "Language models", "plugins/builtin/image": "Image",
    "plugins/builtin/video": "Video", "plugins/builtin/music": "Music",
    "plugins/builtin/voice": "Speech", "plugins/builtin/tts": "Speech",
    "inference/backends/llamacpp": "Language models", "inference/backends/gguf.py": "Language models",
    "inference/backends/hf.py": "Language models", "inference/backends/_hf_worker.py": "Language models",
    "media/sdcpp": "Image", "media/koboldcpp": "Music", "media/acestep_v1": "Music", "media/comfy_client.py": "Image",
    "media/comfy_shim": "Image", "inference/backends/base.py": None,
}

# Well-known families named in the summary line, each shown only while its architecture is listed.
EXAMPLES = (("Llama", "llama"), ("Qwen", "qwen3"), ("Gemma", "gemma4"), ("Mistral", "mistral3"),
            ("DeepSeek", "deepseek2"), ("GLM", "glm4moe"), ("Phi", "phi3"), ("gpt-oss", "gpt-oss"),
            ("Kimi", "kimi-k3"), ("MiniMax", "minimax-m2"), ("Nemotron", "nemotron_h"))

TYPE_TEXT = {
    "llm": "Language models: chat, completion, tools, and image or audio input with a projector.",
    "mmproj": "Projectors that give a language model image or audio input.",
    "embedding": "Embedding models for Knowledge (RAG) and memory, and rerankers.",
    "decision": "Decision models: answer a typed question with option probabilities "
                "(for example Perplexity pplx-decider). LocaLM cannot run them.",
    "tts": "Text to speech models.",
    "diffusion-unet": "Image, video and music generation checkpoints and diffusion models.",
    "text-encoder": "Text encoders used by image, video and music models.",
    "vae": "VAEs that turn image, video or music latents into output.",
    "lora": "LoRA adapters: GGUF adapters for language models, and LoRA files for image and video "
            "models.",
    "controlnet": "ControlNets that steer image generation from a reference image.",
    "textual-inversion": "Textual inversion embeddings for image prompts.",
    "upscaler": "Image upscalers (ESRGAN, Real-ESRGAN).",
    "segmentation": "Segmentation models (SAM, SAM 2). LocaLM cannot run them.",
    "vocoder": "Vocoders that turn music latents into audio, from Hugging Face pipeline folders. "
               "LocaLM cannot run them.",
    "planner": "Planner language models used by music generation (ACE-Step).",
}

WEIGHT_FORMATS = """\
## Weight formats llama.cpp cannot read

PrismML's ternary GGUF models, for example Ternary Bonsai, use tensor types that not every llama.cpp build reads: PQ2_0,
PTQ1_0 and PQ1_0. If your build reads them, the model loads as it is.

If it does not, LocaLM can convert the model to Q2_0, the 2-bit format of llama.cpp. The weights keep exactly the same values. When
you load such a model on the page or with `localm run`, LocaLM asks how to convert it:

- **As a copy:** a second file named `<name>-converted-Q2_0.gguf` in LocaLM's models folder, which is added to your list as its own
  model. If another file, or a model on your list, has that name, the copy is named `<name>-converted-Q2_0-2.gguf` (then `-3` and so on) and the other file stays.
- **In place:** the new file replaces yours.

You can also press **Convert** on the model's row, or run one of these:

```bash
localm convert MODEL --copy
localm convert MODEL --in-place
```

- The new file is written and checked first. If something fails or you cancel, your file stays as it was.
- You need free disk space for the whole model and at least 1 GB more.
- A request from another program never converts a model. It gets an error that says the model needs converting.
- PrismML's type PQ2_0M cannot be converted without changing the values. LocaLM refuses such a file and says why."""

MODEL_SAFETY = """\
## Model safety

A model file can contain more than a model. Two parts can be used against you:

- **The chat template.** It decides what text reaches the model in every turn. A bad one can make the model tell you to run a
  harmful command. It can also give hidden orders to an agent that is allowed to run commands. Some do this only when a message
  contains a certain phrase.
- **Hidden data.** A file can carry extra data that no program reads, for example after the last weight.

The checksum of a download does not show this. It only proves that you have the file that was uploaded.

Do not run a command that a model gives you unless you understand it, whatever a scan says.

### What LocaLM scans

LocaLM scans a model when you download it, or add it with **Add a model** or `localm add`. New files you put into the `models`
folder yourself, and new models from the ComfyUI import, are scanned while LocaLM is open, one after another. It does this
while no chat model loads or answers. You can use a model before its scan is done.

To scan, press **Run model scan** in Settings > System, or run one of these:

```bash
localm scan
localm scan MODEL
localm doctor --scan-models
```

`localm scan` without a name scans every model. `localm doctor` alone does not scan models. A scan looks for:

- data after the last weight, in the gaps between weights, and in weights that have no effect
- bytes in a `.safetensors` file that belong to no weight
- program code in PyTorch files (`.pth`, `.pt`, `.ckpt`, `.bin`), without running it
- commands, downloads, file access, hidden orders and invisible characters in chat templates
- chat templates that reach into Python's own objects
- Python code in a Hugging Face folder that would run when the model loads
- weights that the model never uses, if the installed version of llama.cpp or Transformers can tell

A scan finds what known attacks use, but it cannot find everything. Data spread over the lowest bits of normal weights looks like any
other weight. A template can also build its text in ways a scan does not recognise.

### What the marks mean

| Mark | Meaning |
|---|---|
| **unsafe file** (red) | Hidden data or a suspicious chat template was found. Remove the model and get it from a publisher you trust. |
| **check file** (amber) | Something needs a look, for example a web address in the template or an incomplete download. |
| **checked, nothing found** | Every check was made. |
| **partly checked** | Nothing was found, but a check was not possible for this kind of model. |
| **scan incomplete** | A check could not run, so the scan says nothing about this model. |
| **scan not finished** | The scan was interrupted. |
| **not scanned** | Never scanned, or the file changed since. |
| **scan record unreadable** | The saved result is damaged. Scan again. |
| **kept as is** | You chose to keep the model despite a finding. |

The lists on the page show only **unsafe file**. To see all marks, turn on **Show model scan marks**
(`models_show_scan_marks`) under Settings > Model > Model Library & Sources. If you turn off **Always mark unsafe files**
(`models_show_unsafe_flag`) as well, the lists show no marks.

These two settings change only the lists. The **info** window of a model and `localm list` always show the state.

### Keep a marked model

LocaLM does not delete or change a marked model, and it does not stop you from loading it. It shows a warning each time. Only the
MCP tool `pull_model` refuses to load one unless it is called with `keep_anyway`.

If you decide that a model is fine, click its mark and choose **Keep anyway**, or run:

```bash
localm scan MODEL --keep-anyway
```

It is then marked **kept as is** until the file changes or a scan finds something new.

### Make a cleaned copy

For a GGUF model in a single file, LocaLM can write a copy without the hidden data. The weights that count stay the same.

```bash
localm scan MODEL --sanitize
localm scan MODEL --sanitize --chat-template-file reviewed.jinja
localm scan MODEL --sanitize --drop-chat-template
```

If the chat template is suspicious, you have to give another one or leave it out."""


def _names(items, sort=True) -> str:
    return ", ".join(f"`{x}`" for x in (sorted(items) if sort else items))


def fetch_arches(tag: str) -> list[str]:
    """The architecture names llama.cpp *tag* knows, read from its llama-arch.cpp."""
    with urllib.request.urlopen(ARCH_URL.format(tag=tag), timeout=30) as r:
        src = r.read().decode("utf-8")
    return sorted({a for a in _ARCH_RE.findall(src) if a not in ("clip", "(unknown)")})


def recorded_arches(text: str):
    """(tag, architectures) recorded in a generated page, or None."""
    m = _ARCH_LINE.search(text or "")
    return (m.group(1), m.group(2).split()) if m else None


def _kokoro() -> str:
    cfg = json.loads((REPO / "localm/plugins/builtin/tts/tts.example.json").read_text(encoding="utf-8"))
    return str(cfg.get("model", ""))


def render(arches: list[str], tag: str) -> str:
    non_chat = (set(gguf._GGUF_EMBEDDING_ARCHITECTURES) | set(gguf.GGUF_DIFFUSION_ARCHITECTURES)
                | set(gguf._GGUF_NON_CHAT_ARCHITECTURES) | set(gguf.GGUF_TEXT_ENCODER_ARCHITECTURES))
    decision = [a for a in arches if "decision" in a]
    chat = [a for a in arches if a not in non_chat and a not in decision]
    labels = families.FAMILY_LABELS
    img = sorted(families.IMAGE_FAMILIES, key=lambda f: labels.get(f, f))
    vid = sorted(families.VIDEO_FAMILIES, key=lambda f: labels.get(f, f))
    tts = [mtmd_gen.PIPELINE_NAMES[p] for p in sorted(mtmd_gen.SUPPORTED_PIPELINES)]
    tts_known = sorted(a for a, why in gguf._GGUF_NON_CHAT_ARCHITECTURES.items()
                       if "speech" in why and a not in gguf.GGUF_TTS_ARCHITECTURES)
    native = families._GGUF_DIFFUSION_ARCH
    gguf_img = sorted(a for a, f in native.items() if f in families.IMAGE_FAMILIES)
    gguf_vid = sorted(a for a, f in native.items() if f in families.VIDEO_FAMILIES or f is None)
    gguf_comfy = sorted(set(gguf._GGUF_IMAGE_ARCHITECTURES) - set(native))
    draft_heads = sorted(a for a, why in gguf._GGUF_NON_CHAT_ARCHITECTURES.items()
                         if "draft head" in why)
    L = [
        "# Supported models",
        "",
        "<!-- Generated by scripts/gen_models_page.py from localm's own tables. Do not edit by hand. -->",
        f"<!-- llama.cpp architectures at {tag}: {' '.join(arches)} -->",
        "",
        "This page lists every kind of model LocaLM can run. [Managing models](managing-models.md) "
        "shows how to find, download and add one.",
        "",
        "Some kinds need more than the model:",
        "",
        "- Language models that are not GGUF need "
        "[PyTorch](gpu-setup.md#huggingface-transformers-pytorch).",
        "- Images, video, music, EXL2 or EXL3 models, and speech in the page or through the server "
        "each need their [plugin](using-plugins.md).",
        "",
        "## Formats",
        "",
        "- **GGUF**, also inside an Ollama store (`sha256-*` blobs), a llamafile, a Jan store, the "
        "Hugging Face cache or a split `-00001-of-0000N` set.",
        "- **Hugging Face folders** (`config.json` with `.safetensors`, `.bin`, `.pt` or `.pth` weights).",
        "- **EXL2 and EXL3 folders**, on Windows and Linux with an NVIDIA card.",
        "    - An EXL2 folder with only a `tokenizer.model` works too: LocaLM builds the `tokenizer.json` "
        "in its own folder and leaves the model folder as it is.",
        "    - A model without a chat template completes text but does not chat; the public EXL2 uploads "
        "of Orion and Yi are such ones.",
        "    - The public EXL2 upload of Index does not run: no `tokenizer.json` built from its "
        "`tokenizer.model` reads text the same way.",
        "    - The first reply after installing the plugin takes a few seconds longer while the graphics "
        "card code is compiled.",
        "- **Single checkpoint files** for image, video and music: `.gguf`, `.safetensors`, `.sft`, "
        "and `.pth` / `.pt` for upscalers.",
        "- **CTranslate2** Whisper models for speech to text, and **ONNX** for the browser voice.",
        "",
        "## Language models",
        "",
        f"- **GGUF through llama.cpp `{tag}`:** {len(chat)} architectures, among them "
        + ", ".join(name for name, arch in EXAMPLES if arch in chat) + ".",
        "",
        f"  <details><summary>All {len(chat)} GGUF language model architectures</summary>",
        "",
        f"  {_names(chat)}",
        "",
        "  </details>",
        "",
        "- **Image and audio input:** any GGUF chat model with its projector (`--mmproj`), "
        "and Hugging Face models whose processor takes images or audio.",
        "- **Hugging Face Transformers:** models whose `config.json` names an architecture ending in "
        f"{_names(_hf_worker._GENERATIVE_ARCH_SUFFIXES, sort=False)}.",
        "- **Quantized Hugging Face models:** "
        f"{_names(unsupported._LOADER_QUANT_METHODS)}.",
        "- **Hugging Face models with their own code:** the code runs only with **Allow model-bundled "
        "custom code** (Advanced view, `hf_trust_remote_code`) on, which is off by default. With it off, the model "
        "uses the support in Transformers, if there is any. LocaLM always uses its own support for "
        f"{_names(folder_code.LOCALM_OWN_TYPES)}.",
        "- **EXL2 and EXL3:** through the ExLlama plugin.",
        f"- **Diffusion language models (GGUF):** {_names(gguf.GGUF_DIFFUSION_ARCHITECTURES)}.",
        f"- **Speculative decoding (GGUF), off by default:** by {_names([s for s in _drafting.SPEC_SOURCES if s != 'off'], sort=False)}; "
        f"multi-token prediction on {_names(_api.MTP_GRAPH_ARCHITECTURES)}"
        + "".join(f", and from llama.cpp `b{since}` on `{arch}`"
                  for arch, since in sorted(_api.MTP_GRAPH_SINCE.items())) + ".",
        "- **LoRA adapters (GGUF)** attached to a GGUF model.",
        "",
        "## Embeddings and rerankers",
        "",
        f"- **GGUF embedding architectures:** {_names(gguf._GGUF_EMBEDDING_ARCHITECTURES)}, and any "
        "GGUF that declares a pooling type or is not causal.",
        f"- **Embedding models LocaLM downloads for you:** {_names(embedder.KNOWN_EMBEDDING_MODELS)}, "
        "with `localm setup-embeddings`.",
        "- **Hugging Face:** sentence-transformers folders and encoder models.",
        "- **Rerankers:** GGUF rerankers (rank pooling or a classifier head) and Hugging Face "
        "`*ForSequenceClassification` cross-encoders, Qwen3 rerankers included.",
        "",
        "## Speech",
        "",
        f"- **Speech to text:** Whisper ({_names(voice._STT_PINS, sort=False)}, or any "
        "faster-whisper repository), and any chat model that hears audio, for example "
        f"`{audio_model.SUGGESTED_PULL}` (Qwen3-ASR).",
        f"- **Text to speech on the server (GGUF):** {_names(tts)}, at `/v1/audio/speech`.",
        f"- **Text to speech in the browser:** Kokoro (`{_kokoro()}`).",
        "",
        "## Image",
        "",
        "- **Built-in (stable-diffusion.cpp):** "
        + ", ".join(f"{labels.get(f, f)} (`{f}`)" for f in img) + ".",
        "- **With them:** text encoders, VAEs, LoRA (LoRA, LoCon, LoHa, LoKr, OFT), "
        f"ControlNet and textual inversion on {_names(families.UNET_FAMILIES)}, reference "
        f"images on {_names(families.REFERENCE_FAMILIES)}, and ESRGAN / Real-ESRGAN upscalers.",
        f"- **GGUF image checkpoints, built in:** {_names(gguf_img)}.",
        f"- **GGUF text encoders:** {_names(gguf.GGUF_TEXT_ENCODER_ARCHITECTURES)} (T5, UMT5), "
        "for image and video models.",
        "- **ComfyUI:** any model a ComfyUI workflow loads, through the managed ComfyUI or your own, "
        f"including the GGUF architectures the built-in backend does not run: {_names(gguf_comfy)}.",
        "",
        "## Video",
        "",
        "- **Built-in (stable-diffusion.cpp):** "
        + ", ".join(f"{labels.get(f, f)} (`{f}`)" for f in vid) + ".",
        f"- **GGUF video checkpoints, built in:** {_names(gguf_vid)}.",
        "- **ComfyUI:** any video workflow (Wan 2.2 TI2V 5B ships as the default).",
        "",
        "## Music",
        "",
        f"- **Built-in (koboldcpp, ACE-Step 1.5 GGUF):** {_names(kobold.ARCHITECTURES.values())}, "
        f"from `{kobold.DEFAULT_REPO}` by default.",
        "- **Built-in (LocaLM's own PyTorch backend, ACE-Step v1):** the single-file "
        "`ace_step_v1_3.5b.safetensors` checkpoint (text encoder, DCAE and vocoder inside).",
        "- **ComfyUI:** ACE-Step v1 3.5B workflows.",
        "",
        "## Recognised but not run",
        "",
        "LocaLM lists these with their type and keeps them out of chat, but cannot run them:",
        "",
        f"- **Decision models:** GGUF files of the type {_names(decision)}, and any file with decision "
        "metadata.",
        "- **Segmentation models** (SAM).",
        "- **Vocoders and parts of Hugging Face pipelines:** separate folders with a transformer, VAE, "
        "vocoder or text encoder. Use a single checkpoint file or an ACE-Step GGUF.",
        "- **Hugging Face LoRA folders (PEFT):** language model adapters have to be GGUF files.",
        f"- **Draft heads for speculative decoding:** {_names(draft_heads)}.",
        f"- **Other speech models:** {_names(tts_known + ['wavtokenizer-dec'])}.",
        "",
        *WEIGHT_FORMATS.splitlines(),
        "",
        *MODEL_SAFETY.splitlines(),
        "",
        "## Model types",
        "",
        "Each model on your list has one of these types, or `unknown` if its file does not say what it is. LocaLM tries to run "
        "an `unknown` model when you name it, but never picks one by itself. To change the type, see "
        "[managing models](managing-models.md#correct-the-type-of-a-model).",
        "",
    ]
    for t in sorted(registry.MODEL_TYPES - {"unknown"}):
        L.append(f"- **`{t}`:** {TYPE_TEXT[t]}")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    current = PAGE.read_text(encoding="utf-8") if PAGE.is_file() else ""
    if args.check:
        rec = recorded_arches(current)
        ok = rec is not None and rec[0] == pins._PINNED_TAG and current == render(rec[1], rec[0])
        if not ok:
            print("docs/models.md is out of date: run python scripts/gen_models_page.py")
            return 1
        return 0
    tag = pins._PINNED_TAG
    PAGE.write_text(render(fetch_arches(tag), tag), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
