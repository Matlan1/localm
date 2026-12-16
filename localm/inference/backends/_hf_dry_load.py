"""Ask transformers which weight names of a model folder its model class does not read.

Run as ``python -m localm.inference.backends._hf_dry_load <folder>``. The model is built
on the ``meta`` device (no weight is read or allocated) with the classes localm loads
the folder with and no folder code is run. The last line printed on stdout is
``RESULT <json>`` with ``unexpected_keys`` (weights in the files the model has no
parameter for), ``auxiliary_keys`` (weights of the extra next-token prediction layers the
config declares), ``missing_keys`` and the ``mismatched`` count, or ``ERROR <text>`` when the
model cannot be built.

The weights the model takes no part of are compared before transformers drops any name by
its own patterns. A leftover counts as read only when it is one of these, with that name and
size: a weight or buffer of this model class or of another class of the same model type; a
per-layer copy of the rotary frequencies; a batch counter; a stored causal attention mask.

Exit codes: 0 an answer was printed, 3 torch or transformers is not installed.
"""
from __future__ import annotations

import importlib
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any


def _model_class(transformers, config: dict):
    architecture = (config.get("architectures") or [None])[0]
    found = getattr(transformers, architecture, None) if isinstance(architecture, str) else None
    return found if found is not None else transformers.AutoModelForCausalLM


def _file_shapes(folder: Path, torch) -> dict:
    """``{weight name: shape}`` of every safetensors header and pickled ``.bin`` under *folder*."""
    shapes: dict = {}
    for path in sorted(folder.rglob("*.safetensors")):
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        shapes.update({name: tuple(entry["shape"]) for name, entry in header.items() if name != "__metadata__"})
    for path in sorted(folder.rglob("*.bin")):
        if not path.name.startswith(("pytorch_model", "adapter_model", "diffusion_pytorch_model")):
            continue
        state = torch.load(path, map_location="meta", weights_only=True)
        shapes.update({name: tuple(value.shape) for name, value in state.items() if hasattr(value, "shape")})
    return shapes


def _prefixed(prefix: str, names: dict) -> dict:
    """*names* with every key also under the base model's *prefix*."""
    if not prefix:
        return names
    return {**{f"{prefix}.{name}": value for name, value in names.items()}, **names}


def _taken_by(model) -> dict:
    """``{name: shape}`` of every parameter and buffer of *model*, persistent or not."""
    return {**{name: tuple(t.shape) for name, t in model.named_buffers(remove_duplicate=False)},
            **{name: tuple(t.shape) for name, t in model.named_parameters(remove_duplicate=False)},
            **{name: tuple(t.shape) for name, t in model.state_dict().items()}}


def _family_takes(torch, transformers, model) -> dict:
    """:func:`_taken_by` of *model* and of every other model class its modelling module has
    for the same config."""
    prefix = getattr(model, "base_model_prefix", "")
    takes = _prefixed(prefix, _taken_by(model))
    module = sys.modules[type(model).__module__]
    for cls in list(vars(module).values()):
        if not (isinstance(cls, type) and issubclass(cls, transformers.PreTrainedModel)
                and cls is not type(model) and cls.__module__ == module.__name__
                and getattr(cls, "config_class", None) is type(model.config)):
            continue
        try:
            with torch.device("meta"):
                sibling = cls(model.config)
        except Exception:  # noqa: BLE001 - a class that cannot be built takes nothing, so more is left over.
            continue
        for name, shape in _prefixed(prefix, _taken_by(sibling)).items():
            takes.setdefault(name, shape)
    return takes


def _stored_tensor(torch, folder: Path, key: str):
    """The tensor *folder*'s weight files store under *key*, or None."""
    from safetensors import safe_open
    for path in sorted(folder.rglob("*.safetensors")):
        with safe_open(str(path), framework="pt") as handle:
            if key in set(handle.keys()):
                return handle.get_tensor(key)
    for path in sorted(folder.rglob("*.bin")):
        if path.name.startswith(("pytorch_model", "adapter_model", "diffusion_pytorch_model")):
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if key in state:
                return state[key]
    return None


def _is_causal_mask(torch, folder: Path, key: str, shape: tuple) -> bool:
    """Whether the stored tensor *key* is exactly the lower-triangular attention mask of *shape*."""
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[2] != shape[3]:
        return False
    stored = _stored_tensor(torch, folder, key)
    if stored is None:
        return False
    mask = torch.ones(shape[2], shape[3]).tril().bool()[None, None]
    return bool(torch.equal(stored != 0, mask)) and bool(((stored == 0) | (stored == 1)).all())


def _sort_leftovers(torch, transformers, model, folder: Path, leftovers) -> tuple[list, list]:
    """``(unread, auxiliary)`` of the weight names *leftovers* the built *model* takes no part
    of: *unread* no loader uses; *auxiliary* belong to the next-token prediction layers the
    config declares beyond its hidden layers."""
    if not leftovers:
        return [], []
    prefix = getattr(model, "base_model_prefix", "")
    takes = _family_takes(torch, transformers, model)
    modules = set(_prefixed(prefix, dict(model.named_modules())))
    rotary = {tuple(t.shape) for name, t in model.named_buffers() if name.endswith("rotary_emb.inv_freq")}
    shapes = _prefixed(prefix, _file_shapes(folder, torch))
    config = getattr(model.config, "text_config", None) or model.config
    layers = getattr(config, "num_hidden_layers", None)
    extra = getattr(config, "num_nextn_predict_layers", 0) or 0
    unread, auxiliary = [], []
    for key in sorted(leftovers):
        shape = shapes.get(key, shapes.get(key.removeprefix(prefix + ".")))
        parent, _, leaf = key.rpartition(".")
        if shape is not None and takes.get(key) == shape:
            continue
        if (leaf in ("inv_freq", "original_inv_freq") and parent.endswith(".rotary_emb")
                and parent.removesuffix(".rotary_emb") in modules and shape in rotary):
            continue
        if leaf == "num_batches_tracked" and parent in modules and shape == ():
            continue
        if parent.endswith(".attn") and parent in modules and shape is not None:
            if leaf == "masked_bias" and shape in ((), (1,)):
                continue
            if (leaf in ("bias", "causal_mask") and shape[-1:] == (getattr(config, "max_position_embeddings", 0),)
                    and _is_causal_mask(torch, folder, key, shape)):
                continue
        layer = re.match(r"(?:.*?\.)?layers\.(\d+)\.", key)
        if layer and layers and layers <= int(layer.group(1)) < layers + extra:
            auxiliary.append(key)
            continue
        unread.append(key)
    return unread, auxiliary


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: _hf_dry_load <folder>", file=sys.stderr)
        return 2
    try:
        import torch
        import transformers
    except ImportError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    from localm.model_manager import folder_code
    folder = Path(argv[1])
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        module = folder_code.LOCALM_OWN_TYPES.get(config.get("model_type"))
        if module is not None:
            importlib.import_module(module).register()
        from localm.inference.backends.awq import register_native_awq_quantizer
        register_native_awq_quantizer()
        seen: dict = {}
        adjust = transformers.PreTrainedModel._adjust_missing_and_unexpected_keys

        def _keep_unfiltered(self, loading_info):
            seen["unexpected"] = set(loading_info.unexpected_keys)
            return adjust(self, loading_info)

        transformers.PreTrainedModel._adjust_missing_and_unexpected_keys = _keep_unfiltered
        loaded: Any = _model_class(transformers, config).from_pretrained(
            str(folder), device_map="meta", output_loading_info=True, trust_remote_code=False)
        model, info = loaded
        if "unexpected" not in seen:
            raise RuntimeError("this transformers does not report the weight names before filtering them")
        unread, auxiliary = _sort_leftovers(torch, transformers, model, folder, seen["unexpected"])
    except Exception as exc:  # noqa: BLE001 - the parent reports it as a model that could not be built.
        print("ERROR " + " ".join(f"{type(exc).__name__}: {exc}".split())[:300], flush=True)
        return 0
    print("RESULT " + json.dumps({"unexpected_keys": unread, "auxiliary_keys": auxiliary,
                                  "missing_keys": sorted(map(str, info.get("missing_keys", []))),
                                  "mismatched": len(info.get("mismatched_keys", []))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
