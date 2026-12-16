# SPDX-License-Identifier: AGPL-3.0-or-later
"""The facts about a loaded model set the native media backends plan a job
with, read from the model files' tensor headers before stable-diffusion.cpp
builds anything.

Each rule follows the stable-diffusion.cpp code that logs the same value when
it builds the component (at the commit pinned in ``pins.py``):

* ``vae_decoder_ch``: AutoencoderKL ``detect_decoder_ch``
  (``src/model/vae/auto_encoder_kl.hpp``), ``decoder.conv_in.weight`` output
  channels over the last channel multiplier (4).
* ``wan_vae_conv``: ``WanVAERunner`` (``src/model/vae/wan_vae.hpp``),
  ``"2D"`` when ``decoder.conv1.weight`` has ``ne[2] > 3``, else ``"3D"``.
* ``dit_hidden``, ``dit_heads``: Flux ``FluxConfig`` detection
  (``src/model/diffusion/flux.hpp``) and MMDiT (``mmdit.hpp``; its head count
  is its depth).
* ``dit_hidden``, ``dit_patch``: HunyuanVideo (``hunyuan.hpp``).
* ``desc``: ``WanRunner`` (``src/model/diffusion/wan.hpp``), the
  description it logs (``Wan2.1-T2V-1.3B``, ...).
* ``vae_weight_bytes``: the VAE's weights as the file stores them (a tensor
  whose element type is not read counts 4 bytes per element), and
  ``vae_kernel_bytes``: the largest element size of the VAE decoder's tensors
  (the im2col matrix of a convolution has its kernel's element type), 4 when
  not read.

Shapes are PyTorch order (``families.read_tensors``); ggml's ``ne[i]`` of a
rank *r* tensor is ``shape[r - 1 - i]``. A file whose header cannot be read
gives no facts. Every function returns None for a fact it cannot read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import families

_KL_LAST_CH_MULT = 4

_FLUX_DEFAULT_HIDDEN = 3072
_FLUX_DEFAULT_HEADS = 24
_MMDIT_DEPTH_HIDDEN = 64


def _ne(shape: tuple, i: int) -> Optional[int]:
    """ggml ``ne[i]`` of a tensor of PyTorch *shape*; None past its rank."""
    return int(shape[len(shape) - 1 - i]) if 0 <= i < len(shape) else None


def _ends(tensors: dict, suffix: str) -> Optional[tuple]:
    """The shape of the last tensor (file order) whose name is *suffix* or
    ends with ``"." + suffix``."""
    found = None
    for name, shape in tensors.items():
        if name == suffix or name.endswith("." + suffix):
            found = shape
    return found


def diffusion_tensors(tensors: dict) -> dict:
    """The tensors of the diffusion model in *tensors*: those under
    ``model.diffusion_model.`` when the file has any (a checkpoint), else all."""
    inner = {n: s for n, s in tensors.items() if n.startswith(families.DIFFUSION_PREFIX)}
    return inner or tensors


def vae_decoder_ch(tensors: dict) -> Optional[int]:
    """The AutoencoderKL decoder base channel count, or None when the file has
    no ``decoder.conv_in.weight`` or its channels do not divide."""
    shape = _ends(tensors, "decoder.conv_in.weight")
    if shape is None or len(shape) < 4:
        return None
    out = _ne(shape, 3)
    if not out or out % _KL_LAST_CH_MULT:
        return None
    return out // _KL_LAST_CH_MULT


def wan_vae_conv(tensors: dict) -> Optional[str]:
    """``"2D"`` or ``"3D"`` for a Wan VAE, None when the file has no
    ``decoder.conv1.weight``."""
    shape = _ends(tensors, "decoder.conv1.weight")
    if shape is None or len(shape) < 3:
        return None
    return "2D" if (_ne(shape, 2) or 0) > 3 else "3D"


def flux_shape(tensors: dict) -> tuple[int, int]:
    """``(hidden_size, num_heads)`` of a Flux-layout diffusion model."""
    hidden, head_dim = _FLUX_DEFAULT_HIDDEN, 0
    for name, shape in tensors.items():
        if name.endswith("txt_in.weight") and len(shape) >= 2:
            hidden = int(_ne(shape, 1) or hidden)
        if (name.endswith("single_blocks.0.norm.key_norm.scale")
                or name.endswith("double_blocks.0.txt_attn.norm.key_norm.scale")):
            head_dim = int(_ne(shape, 0) or 0)
    heads = hidden // head_dim if head_dim > 0 else _FLUX_DEFAULT_HEADS
    return hidden, heads


def mmdit_shape(tensors: dict) -> Optional[tuple[int, int]]:
    """``(hidden_size, num_heads)`` of an MMDiT (SD3) diffusion model, or None
    when it has no ``joint_blocks``."""
    hidden, depth = None, 0
    for name, shape in tensors.items():
        if "x_embedder.proj.weight" in name and len(shape) == 4:
            hidden = _ne(shape, 3)
        elif ("t_embedder.mlp.0.weight" in name or "y_embedder.mlp.0.weight" in name) \
                and len(shape) == 2:
            hidden = _ne(shape, 1)
        elif (("final_layer.linear.weight" in name and len(shape) == 2)
              or ("pos_embed" in name and len(shape) == 3)):
            hidden = _ne(shape, 0)
        at = name.find("joint_blocks.")
        if at >= 0:
            index = name[at + len("joint_blocks."):].split(".", 1)[0]
            if index.isdigit():
                depth = max(depth, int(index) + 1)
    if depth == 0:
        return None
    if not hidden or hidden <= 0:
        hidden = _MMDIT_DEPTH_HIDDEN * depth
    return int(hidden), depth


def hunyuan_shape(tensors: dict) -> tuple[Optional[int], Optional[int]]:
    """``(hidden_size, spatial patch size)`` of a HunyuanVideo diffusion model
    whose ``img_in.proj.weight`` is a 5D convolution; ``(None, None)`` otherwise."""
    shape = _ends(tensors, "img_in.proj.weight")
    if shape is None or len(shape) != 5:
        return None, None
    return _ne(shape, 4), _ne(shape, 1)


def _block_index(name: str, marker: str) -> Optional[int]:
    at = name.find(marker)
    if at < 0:
        return None
    head = name[at + len(marker):].split(".", 1)[0]
    return int(head) if head.lstrip("-").isdigit() else None


def wan_desc(tensors: dict, version: str) -> Optional[str]:
    """The description stable-diffusion.cpp gives a Wan diffusion model with
    *tensors* that it detected as *version* (``sd_get_model_version_name``),
    or None for a layer count it does not know."""
    num_layers = vace_layers = 0
    model_type, flf = "t2v", False
    for name in tensors:
        vace = _block_index(name, "vace_blocks.")
        if vace is not None or "vace_blocks." in name:
            if vace is not None:
                vace_layers = max(vace_layers, vace + 1)
            continue
        block = _block_index(name, "blocks.")
        if block is not None or "blocks." in name:
            if block is not None:
                num_layers = max(num_layers, block + 1)
            continue
        if "img_emb" in name:
            model_type = "i2v"
        if "audio_injector" in name or "casual_audio_encoder" in name:
            model_type = "s2v"
        if "img_emb.emb_pos" in name:
            flf = True
    if num_layers == 30:
        if version == "Wan 2.2 TI2V":
            return "Wan2.2-TI2V-5B"
        if vace_layers > 0:
            return "Wan2.1-VACE-1.3B"
        return "Wan2.1-I2V-1.3B" if model_type == "i2v" else "Wan2.1-T2V-1.3B"
    if num_layers == 40:
        if version == "Wan 2.2 S2V":
            return "Wan2.2-S2V-14B"
        if model_type == "t2v":
            if version == "Wan 2.2 I2V":
                return "Wan2.2-I2V-14B"
            return "Wan2.x-VACE-14B" if vace_layers > 0 else "Wan2.x-T2V-14B"
        return "Wan2.1-FLF2V-14B" if flf else "Wan2.1-I2V-14B"
    return None


CHECKPOINT_SUFFIXES = (".pth", ".pt", ".ckpt", ".bin")


_VAE_PREFIXES = ("first_stage_model.", "vae.")


def vae_tensors(tensors: dict) -> dict:
    """The VAE tensors of *tensors*: those under a VAE prefix when the file has
    any (a checkpoint), else all (a VAE file)."""
    inner = {n: s for n, s in tensors.items() if n.startswith(_VAE_PREFIXES)}
    return inner or tensors


def vae_bytes(tensors: dict, element_bytes: Optional[dict]) -> tuple[int, int]:
    """``(weight bytes, decoder kernel element bytes)`` of VAE *tensors* (as
    ``vae_tensors`` gives them) with per-tensor *element_bytes*
    (``families.read_element_bytes``); an element size not given counts 4."""
    sizes = element_bytes or {}
    total, kernel = 0, 0
    for name, shape in tensors.items():
        n = 1
        for d in shape:
            n *= int(d)
        e = int(sizes.get(name, 4))
        total += n * e
        if "decoder." in name and len(shape) >= 4:
            kernel = max(kernel, e)
    return total, kernel or 4


def _read(path) -> Optional[dict]:
    """The tensor shapes of the model file at *path*: ``families.read_tensors``,
    and for a zip-format ``.ckpt`` or ``.bin`` checkpoint the same no-unpickling
    reader it uses for ``.pth``. None when there is no file or it cannot be read."""
    if not path:
        return None
    got = families.read_tensors(Path(path), CHECKPOINT_SUFFIXES)
    return got[0] if got else None


def load_facts(ctx: dict, version: str) -> dict:
    """The planning facts for the model set *ctx* (the load's context fields:
    ``model_path``, ``diffusion_model_path``, ``vae_path``) that the library
    detected as *version*: ``vae_decoder_ch``, ``wan_vae_conv``, ``dit_hidden``,
    ``dit_heads``, ``dit_patch`` and ``desc``, each None when it does not apply
    or cannot be read."""
    out: dict = {"vae_decoder_ch": None, "wan_vae_conv": None, "dit_hidden": None,
                 "dit_heads": None, "dit_patch": None, "desc": "", "vae_weight_bytes": None,
                 "vae_kernel_bytes": None}
    main = _read(ctx.get("diffusion_model_path") or ctx.get("model_path"))
    vae_path = ctx.get("vae_path") if _read(ctx.get("vae_path")) is not None else ctx.get("model_path")
    vae = _read(vae_path)
    if vae is not None and vae_path:
        out["wan_vae_conv"] = wan_vae_conv(vae)
        if out["wan_vae_conv"] is None:
            out["vae_decoder_ch"] = vae_decoder_ch(vae)
        out["vae_weight_bytes"], out["vae_kernel_bytes"] = vae_bytes(
            vae_tensors(vae), families.read_element_bytes(Path(vae_path)))
    if main is None:
        return out
    dit = diffusion_tensors(main)
    if version.startswith("Wan"):
        out["desc"] = wan_desc(dit, version) or ""
    elif version == "Hunyuan Video":
        out["dit_hidden"], out["dit_patch"] = hunyuan_shape(dit)
    elif version.startswith("SD3"):
        shape = mmdit_shape(dit)
        if shape is not None:
            out["dit_hidden"], out["dit_heads"] = shape
    elif any(n.endswith("txt_in.weight") or "double_blocks." in n for n in dit):
        out["dit_hidden"], out["dit_heads"] = flux_shape(dit)
    return out
