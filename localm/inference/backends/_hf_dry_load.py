"""Ask transformers which weight names of a model folder its model class does not read.

Run as ``python -m localm.inference.backends._hf_dry_load <folder>``. The model is built
on the ``meta`` device (no weight is read or allocated) with the classes localm loads
the folder with and no folder code is run. The last line printed on stdout is
``RESULT <json>`` with ``unexpected_keys`` (weights in the files the model has no
parameter for), for an EXL2 or EXL3 folder ``broken_keys`` (quantized layers lacking a
tensor), ``missing_keys`` (weights of the model the files do not hold) and
``misshaped_keys`` (weights of the wrong size), ``auxiliary_keys`` (weights of the extra next-token prediction layers the
config declares) and ``unused_keys`` with their ``unused_bytes`` (weights of other parts of
this model type, and older stored buffers, that the built model does not read), or
``ERROR <text>`` when the model cannot be built.

The weights the model takes no part of are compared before transformers drops any name by
its own patterns. A leftover counts as read only when it is one of these, with that name and
size in every file that declares it: a weight or buffer of this model class or of another
class of the same model type, or a buffer older versions of a model stored.

Exit codes: 0 an answer was printed, 3 torch or transformers is not installed.
"""
from __future__ import annotations

import copy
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


_PICKLED_WEIGHTS = ("pytorch_model", "adapter_model", "diffusion_pytorch_model")


def _file_shapes(folder: Path, torch, sizes: dict) -> dict:
    """``{weight name: {shape, ...}}`` of every safetensors header and pickled ``.bin`` under
    *folder*: every shape any of the files declares under that name. *sizes* is filled with
    ``{weight name: bytes}``, the largest any file gives it."""
    shapes: dict = {}
    for path in sorted(folder.rglob("*.safetensors")):
        try:
            with open(path, "rb") as f:
                header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        except (ValueError, RecursionError, struct.error):
            continue  # A file with no readable header declares no shape, so its names are left over.
        for name, entry in header.items():
            if name != "__metadata__":
                shapes.setdefault(name, set()).add(tuple(entry["shape"]))
                begin, end = entry["data_offsets"]
                sizes[name] = max(sizes.get(name, 0), end - begin)
    for path in sorted(folder.rglob("*.bin")):
        if not path.name.startswith(_PICKLED_WEIGHTS):
            continue
        state = torch.load(path, map_location="meta", weights_only=True)
        for name, value in state.items():
            if hasattr(value, "shape"):
                shapes.setdefault(name, set()).add(tuple(value.shape))
                sizes[name] = max(sizes.get(name, 0), value.numel() * value.element_size())
    return shapes


def _renamed_shapes(transformers, model, shapes: dict, sizes: dict) -> dict:
    """:func:`_file_shapes` *shapes* also under the name transformers gives each weight when it
    loads it into *model*; *sizes* gains the same names."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    mapping = get_model_conversion_mapping(model)
    renamings = [m for m in mapping if isinstance(m, WeightRenaming)]
    converters = [m for m in mapping if isinstance(m, WeightConverter)]
    prefix = getattr(model, "base_model_prefix", "") or None
    state = model.state_dict()
    out: dict = {name: set(found) for name, found in shapes.items()}
    for name, found in shapes.items():
        renamed, _ = rename_source_key(name, renamings, converters, prefix, state)
        if renamed not in state and name in state:
            renamed, _ = rename_source_key(name, [], [], prefix, state)
        if renamed != name:
            out.setdefault(renamed, set()).update(found)
            sizes[renamed] = max(sizes.get(renamed, 0), sizes.get(name, 0))
    return out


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
    for the same config, those built with two labels: the folder's own label list sizes no
    weight this model does not have."""
    prefix = getattr(model, "base_model_prefix", "")
    takes = _prefixed(prefix, _taken_by(model))
    module = sys.modules[type(model).__module__]
    config = copy.deepcopy(model.config)
    config.num_labels = 2
    for cls in list(vars(module).values()):
        if not (isinstance(cls, type) and issubclass(cls, transformers.PreTrainedModel)
                and cls is not type(model) and cls.__module__ == module.__name__
                and getattr(cls, "config_class", None) is type(model.config)):
            continue
        try:
            with torch.device("meta"):
                sibling = cls(config)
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


def _legacy_buffer(torch, config, modules: set, rotary: set, folder: Path, key: str, shape: tuple) -> bool:
    """Whether *key* of *shape* is a buffer older versions of a model stored and this one builds
    itself or never reads: a layer's rotary frequencies, a batch counter, a causal attention
    mask, or T5's unused cross-attention position bias."""
    parent, _, leaf = key.rpartition(".")
    if (leaf in ("inv_freq", "original_inv_freq") and parent.endswith(".rotary_emb")
            and parent.removesuffix(".rotary_emb") in modules):
        return shape in rotary
    if leaf == "num_batches_tracked" and parent in modules:
        return shape == ()
    if parent.endswith((".attn", ".attention")) and parent in modules:
        if leaf == "masked_bias":
            return shape in ((), (1,))
        return (leaf in ("bias", "causal_mask")
                and shape[-1:] == (getattr(config, "max_position_embeddings", 0),)
                and _is_causal_mask(torch, folder, key, shape))
    if leaf == "weight" and parent.endswith(".EncDecAttention.relative_attention_bias"):
        return (parent.removesuffix(".relative_attention_bias") in modules
                and shape == (getattr(config, "relative_attention_num_buckets", None),
                              getattr(config, "num_heads", None)))
    return False


# The most next-token prediction layers a config can declare beyond its hidden
# layers and still have them counted as such.
_MAX_EXTRA_LAYERS = 2
_LAYER = re.compile(r"(?:.*?\.)?layers\.(\d+)\.(.+)")


def _layer_shapes(config, takes: dict) -> dict:
    """``{name inside a layer: {shape, ...}}`` a next-token prediction layer's weights may have:
    those of the hidden layers, and the extra ones such a layer adds."""
    hidden = getattr(config, "hidden_size", 0)
    vocab = getattr(config, "vocab_size", 0)
    shapes: dict = {"embed_tokens.weight": {(vocab, hidden)}, "shared_head.head.weight": {(vocab, hidden)},
                    "shared_head.norm.weight": {(hidden,)}, "enorm.weight": {(hidden,)},
                    "hnorm.weight": {(hidden,)}, "eh_proj.weight": {(hidden, 2 * hidden)}}
    for name, shape in takes.items():
        layer = _LAYER.fullmatch(name)
        if layer:
            shapes.setdefault(layer.group(2), set()).add(shape)
    return shapes


# The most a stored size of a quantized layer may exceed the model's: ExLlama pads to it.
_PADDING = 32
# The shape of a stand-in weight whose size the files do not tell.
_UNTOLD = (0,)


def _fits(stored: tuple, wanted: tuple) -> bool:
    """Whether a stored size *stored* can be the weight of size *wanted*, padded or not,
    in either order of its two sides."""
    if stored == _UNTOLD:
        return True
    return len(stored) == len(wanted) and any(
        all(0 <= have - need < _PADDING for have, need in zip(order, wanted))
        for order in (stored, stored[::-1]))


def _exl_model(torch, transformers, config: dict, folder: Path, method: str, seen: dict):
    """The model of the EXL folder *folder*, built on the meta device from a stand-in for
    each stored weight (:func:`localm.model_manager.exl_layout.folder_view`), so the names
    transformers gives the weights are compared. Fills *seen* with ``broken`` and
    ``misshaped``."""
    from localm.model_manager import exl_layout
    view = exl_layout.folder_view(folder, method)
    stand_ins = {name: torch.empty(_UNTOLD if shape is None else shape, device="meta", dtype=torch.float16)
                 for name, shape in view.weights.items()}
    plain = transformers.AutoConfig.from_pretrained(str(folder), trust_remote_code=False)
    for owner in (plain, getattr(plain, "text_config", None)):
        if owner is not None and getattr(owner, "quantization_config", None) is not None:
            del owner.quantization_config
    model_class = _model_class(transformers, config)
    if model_class is transformers.AutoModelForCausalLM:
        model_class = model_class._model_mapping[type(plain)]
    model, info = model_class.from_pretrained(
        None, config=plain, state_dict=stand_ins, device_map="meta", use_kernels=False,
        ignore_mismatched_sizes=True, output_loading_info=True)
    seen["broken"] = view.broken
    seen["misshaped"] = sorted(name for name, stored, wanted in info["mismatched_keys"]
                               if not _fits(tuple(stored), tuple(wanted)))
    return model


def _sort_leftovers(torch, transformers, model, folder: Path, leftovers) -> tuple[list, list, list]:
    """``(unread, auxiliary, unused)`` of the weight names *leftovers* the built *model* takes
    no part of: *unread* no loader uses; *auxiliary* belong to the next-token prediction layers
    the config declares beyond its hidden layers, with the names and sizes of a layer; *unused*
    are ``(name, bytes)`` of weights another class of this model type takes, and of buffers
    older versions stored, which *model* does not read."""
    if not leftovers:
        return [], [], []
    prefix = getattr(model, "base_model_prefix", "")
    takes = _family_takes(torch, transformers, model)
    modules = set(_prefixed(prefix, dict(model.named_modules())))
    rotary = {tuple(t.shape) for name, t in model.named_buffers() if name.endswith("rotary_emb.inv_freq")}
    own = _prefixed(prefix, _taken_by(model))
    sizes: dict = {}
    shapes = _renamed_shapes(transformers, model, _file_shapes(folder, torch, sizes), sizes)
    config = getattr(model.config, "text_config", None) or model.config
    layers = getattr(config, "num_hidden_layers", None)
    extra = min(getattr(config, "num_nextn_predict_layers", 0) or 0, _MAX_EXTRA_LAYERS)
    layer_shapes = _layer_shapes(config, takes) if extra else {}
    unread, auxiliary, unused = [], [], []
    for key in sorted(leftovers):
        bare = key.removeprefix(prefix + ".")
        found = shapes.get(key) or shapes.get(bare) or set()
        if found and all(takes.get(key) == shape
                         or _legacy_buffer(torch, config, modules, rotary, folder, key, shape)
                         for shape in found):
            if not all(own.get(key) == shape for shape in found):
                unused.append((key, sizes.get(key, sizes.get(bare, 0))))
            continue
        layer = _LAYER.fullmatch(key)
        if (layer and layers and found and layers <= int(layer.group(1)) < layers + extra
                and found <= layer_shapes.get(layer.group(2), set())):
            auxiliary.append(key)
            continue
        unread.append(key)
    return unread, auxiliary, unused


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
    from localm.model_manager import exl_layout, folder_code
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
            adjusted = adjust(self, loading_info)
            seen["missing"] = sorted(loading_info.missing_keys)
            return adjusted

        transformers.PreTrainedModel._adjust_missing_and_unexpected_keys = _keep_unfiltered
        method = exl_layout.quant_method(config)
        model: Any = (
            _exl_model(torch, transformers, config, folder, method, seen) if method in exl_layout.METHODS
            else _model_class(transformers, config).from_pretrained(
                str(folder), device_map="meta", trust_remote_code=False, use_kernels=False))
        if "unexpected" not in seen:
            raise RuntimeError("this transformers does not report the weight names before filtering them")
        unread, auxiliary, unused = _sort_leftovers(torch, transformers, model, folder, seen["unexpected"])
    except Exception as exc:  # noqa: BLE001 - the parent reports it as a model that could not be built.
        print("ERROR " + " ".join(f"{type(exc).__name__}: {exc}".split())[:300], flush=True)
        return 0
    exl = method in exl_layout.METHODS
    print("RESULT " + json.dumps({"unexpected_keys": unread, "auxiliary_keys": auxiliary,
                                  "broken_keys": list(seen.get("broken", ())),
                                  "missing_keys": seen.get("missing", []) if exl else [],
                                  "misshaped_keys": seen.get("misshaped", []),
                                  "unused_keys": [name for name, _size in unused],
                                  "unused_bytes": sum(size for _name, size in unused)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
