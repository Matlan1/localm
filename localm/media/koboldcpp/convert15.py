# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACE-Step 1.5 diffusion model (DiT) from ``.safetensors`` to the GGUF the native
runtime loads.

The GGUF holds what acestep.cpp's ``convert.py`` writes for a DiT: every tensor of the
DiT under its own name, the model's configuration as ``acestep-dit.*`` and ``acestep.*``
keys plus the whole configuration as ``acestep.config_json``, and the ``silence_latent``
tensor ([15000, 64], float32). Tensors keep their stored type (BF16, F16 or F32, all of
which the runtime loads); FP8 tensors are widened to F16, which holds every FP8 value
exactly.

Accepted layouts: the DiT under bare names (the official ``acestep-v15-*`` folders,
ComfyUI's split diffusion model) or under ``model.diffusion_model.`` (ComfyUI's
all-in-one file, whose DiT part is converted), in one file or as the shards an official
folder's ``model.safetensors.index.json`` names. The configuration is the
``config.json`` beside the file, else the official configuration of the model size the
tensors match (hidden size, decoder layers, attention heads, MLP width), with the turbo
or base variant the caller chooses (:class:`VariantNeeded` when it chose none). The
silence latent is the
``silence_latent.pt`` beside the file, else the one in a registered ACE-Step 1.5 DiT
GGUF, else the official file, downloaded (3.8 MB, pinned revision and sha256).

A converted file sits in ``<data dir>/cache/acestep15/``, named after the source's
path, size, modification time and variant, with a ``.source.json`` beside it naming the
source, so a second job reuses it. It is written beside its final name and renamed once
complete and checked; a failed or cancelled conversion removes what it wrote.
:func:`prune` removes conversions whose source is no longer registered or has changed,
and partial files of processes that are gone.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

DIT_MARKERS = ("encoder.lyric_encoder.", "detokenizer.", "null_condition_emb")
PREFIXES = ("", "model.diffusion_model.")
SILENCE_NAME = "silence_latent"
SILENCE_SHAPE = (15000, 64)
SILENCE_BYTES = SILENCE_SHAPE[0] * SILENCE_SHAPE[1] * 4
SILENCE_REPO = "ACE-Music/Ace-Step1.5"
SILENCE_REVISION = "19671f406d603126926c1b7e2adc169acbcade22"
SILENCE_FILE = "acestep-v15-turbo/silence_latent.pt"
SILENCE_SHA256 = "a778e9dd942f5e8b2c09c55370782d318834432b03dabbcdf70e6ed49ad6358b"
SILENCE_SIZE = 3841215
SILENCE_URL = (f"https://huggingface.co/{SILENCE_REPO}/resolve/{SILENCE_REVISION}/"
               f"{SILENCE_FILE}")
ARCH = "acestep-dit"
FORMAT_VERSION = 1

_ALIGN = 32
_GGUF_VERSION = 3
# GGUF metadata value types.
_U32, _I32, _F32, _BOOL, _STR, _ARR = 4, 5, 6, 7, 8, 9
# ggml tensor types.
_GGML = {"F32": 0, "F16": 1, "BF16": 30}
_FP8 = ("F8_E4M3", "F8_E5M2")

_U32_KEYS = ("in_channels", "audio_acoustic_hidden_dim", "patch_size", "sliding_window",
             "fsq_dim", "text_hidden_dim", "timbre_hidden_dim",
             "num_lyric_encoder_hidden_layers", "num_timbre_encoder_hidden_layers",
             "num_audio_decoder_hidden_layers", "num_attention_pooler_hidden_layers",
             "encoder_hidden_size", "encoder_intermediate_size",
             "encoder_num_attention_heads", "encoder_num_key_value_heads")

_COMMON: dict[str, Any] = {"architectures": ["AceStepConditionGenerationModel"], "audio_acoustic_hidden_dim": 64,
           "fsq_dim": 2048, "fsq_input_levels": [8, 8, 8, 5, 5, 5], "fsq_input_num_quantizers": 1,
           "head_dim": 128, "in_channels": 192, "max_position_embeddings": 32768,
           "model_type": "acestep", "num_attention_pooler_hidden_layers": 2,
           "num_audio_decoder_hidden_layers": 24, "num_key_value_heads": 8,
           "num_lyric_encoder_hidden_layers": 8, "num_timbre_encoder_hidden_layers": 4,
           "patch_size": 2, "pool_window_size": 5, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
           "sliding_window": 128, "text_hidden_dim": 1024, "timbre_fix_frame": 750,
           "timbre_hidden_dim": 64, "vocab_size": 64003}
# hidden size -> the official configuration of that model size (ACE-Music/Ace-Step1.5
# acestep-v15-turbo and the XL turbo), without the turbo marks.
BUILTIN_CONFIGS: dict[int, dict[str, Any]] = {
    2048: dict(_COMMON, hidden_size=2048, intermediate_size=6144, num_attention_heads=16,
               num_hidden_layers=24),
    2560: dict(_COMMON, hidden_size=2560, intermediate_size=9728, num_attention_heads=32,
               num_hidden_layers=32, encoder_hidden_size=2048, encoder_intermediate_size=6144,
               encoder_num_attention_heads=16, encoder_num_key_value_heads=8),
}

Progress = Callable[[str], None]
CancelCheck = Callable[[], bool]


class ConvertError(RuntimeError):
    """The file cannot be converted; the message says why and what would help."""


class ConvertCancelled(Exception):
    """The conversion was cancelled; nothing was left behind."""


class VariantNeeded(ConvertError):
    """No config.json says whether the DiT is turbo or base: the caller chooses.
    ``guess`` is what the file or registry name suggests (``"turbo"``, ``"base"`` or
    None)."""

    def __init__(self, message: str, guess: Optional[str]):
        super().__init__(message)
        self.guess = guess


VARIANTS = ("turbo", "base")


_LOCK = threading.Lock()
_HEADER_CACHE: dict = {}


def _read_safetensors_header(path: Path) -> tuple[dict, int]:
    """``(header, data offset)`` of the safetensors file *path*, without ``__metadata__``."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("the file is shorter than a safetensors header")
        (size,) = struct.unpack("<Q", head)
        if size > 100 * 1024 * 1024:
            raise ValueError("the safetensors header is implausibly large")
        try:
            header = json.loads(f.read(size))
        except RecursionError as e:
            raise ValueError("the safetensors header is nested too deeply") from e
    if not isinstance(header, dict):
        raise ValueError("the header is not a table of tensors")
    header.pop("__metadata__", None)
    if not all(isinstance(v, dict) for v in header.values()):
        raise ValueError("the header is not a table of tensors")
    return header, 8 + size


def shard_files(path) -> list:
    """The safetensors files that make up *path*: the file itself; or for a folder, its
    ``model.safetensors``, the shards its ``model.safetensors.index.json`` names, or its
    ``diffusion_pytorch_model.safetensors``. Empty when there are none or the index cannot
    be read."""
    p = Path(path)
    try:
        if p.is_file():
            return [p] if p.suffix.lower() == ".safetensors" else []
        if not p.is_dir():
            return []
        if (p / "model.safetensors").is_file():
            return [p / "model.safetensors"]
        index = p / "model.safetensors.index.json"
        if index.is_file():
            data = json.loads(index.read_text(encoding="utf-8"))
            names = sorted(set((data.get("weight_map") or {}).values()))
            files = [p / n for n in names]
            return files if files and all(f.is_file() for f in files) else []
        if (p / "diffusion_pytorch_model.safetensors").is_file():
            return [p / "diffusion_pytorch_model.safetensors"]
    except (OSError, ValueError, RecursionError, AttributeError, TypeError):
        return []
    return []


def _tensors(files: list) -> dict:
    """``{name: (file, data offset, info)}`` over the shards *files*."""
    out = {}
    for f in files:
        header, base = _read_safetensors_header(f)
        for name, info in header.items():
            out[name] = (f, base, info)
    return out


def dit_prefix(path) -> Optional[str]:
    """The tensor-name prefix the ACE-Step 1.5 DiT is stored under in *path* (a file or a
    folder), ``""`` for bare names; None when *path* holds no 1.5 DiT or cannot be read.
    Cached by path, size and modification time. Never raises."""
    files = shard_files(path)
    if not files:
        return None
    try:
        stamp = tuple((str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    except OSError:
        return None
    with _LOCK:
        if stamp in _HEADER_CACHE:
            return _HEADER_CACHE[stamp]
    try:
        names = list(_tensors(files))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    found = None
    for prefix in PREFIXES:
        if all(any(n.startswith(prefix + m) for n in names) for m in DIT_MARKERS):
            found = prefix
            break
    with _LOCK:
        if len(_HEADER_CACHE) > 256:
            _HEADER_CACHE.clear()
        _HEADER_CACHE[stamp] = found
    return found


def output_dir() -> Path:
    from localm.config import cache_dir
    return cache_dir() / "acestep15"


def output_path(path, variant: Optional[str] = None) -> Path:
    """Where the conversion of *path* is kept: named after the source's resolved path,
    size and modification time, the chosen *variant* and this converter's format
    version."""
    files = shard_files(path)
    stamp = [FORMAT_VERSION, str(Path(path).resolve()), variant]
    for f in files:
        st = f.stat()
        stamp += [f.name, st.st_size, st.st_mtime_ns]
    digest = hashlib.sha256(json.dumps(stamp).encode("utf-8")).hexdigest()[:16]
    stem = Path(path).stem if Path(path).is_file() else Path(path).name
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:60]
    return output_dir() / f"{safe}-{digest}.gguf"


def converted(path, variant: Optional[str] = None) -> Optional[Path]:
    """The finished conversion of *path* (with *variant*) when it exists and its header
    checks out, else None. Never raises."""
    try:
        out = output_path(path, variant)
        if out.is_file():
            check_gguf(out)
            return out
    except (OSError, ValueError, ConvertError):
        return None
    return None


def config_for(path, name_hint: str, tensors: dict, prefix: str,
               variant: Optional[str] = None) -> tuple[dict, str]:
    """``(config, where it came from)`` for the DiT at *path*: the ``config.json`` in its
    folder (or beside its file), else the official configuration of the size its tensors
    match, as the *variant* (``VARIANTS``) chosen. Raises :class:`ConvertError` naming the
    facts that match no official size, and :class:`VariantNeeded` (with what *name_hint*
    and the file name suggest) when no variant is chosen."""
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    cfg_path = folder / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            raise ConvertError(f"{cfg_path} cannot be read: {e}") from e
        if isinstance(cfg, dict) and cfg.get("model_type") == "acestep" and cfg.get("hidden_size"):
            return cfg, str(cfg_path)
    facts = model_facts(tensors, prefix)
    base, mismatched = None, []
    for hidden, known in BUILTIN_CONFIGS.items():
        wrong = [f"{label} {facts.get(key)} (official {known[key]})"
                 for key, label in _FACT_LABELS.items() if facts.get(key) != known[key]]
        if not wrong:
            base = known
            break
        mismatched.append(f"the {hidden}-wide model: " + ", ".join(wrong))
    if base is None:
        raise ConvertError(
            "No config.json is beside this ACE-Step 1.5 DiT and its tensors match no official "
            "model size; " + "; ".join(mismatched) + ". Put the model's config.json beside it")
    if variant not in VARIANTS:
        from .sampling import turbo_by_name
        turbo = turbo_by_name(f"{name_hint} {p.name}")
        guess = None if turbo is None else "turbo" if turbo else "base"
        raise VariantNeeded(
            "No config.json is beside this ACE-Step 1.5 DiT, and turbo and base models hold the "
            "same tensors: choose the variant (turbo, or base for base and SFT models)"
            + (f"; its name suggests {guess}" if guess else ""), guess)
    cfg: dict[str, Any] = dict(base)
    if variant == "turbo":
        cfg.update(is_turbo=True, model_version="turbo")
    else:
        cfg["is_turbo"] = False
    return cfg, f"the official {base['hidden_size']}-wide {variant} configuration (chosen)"


_FACT_LABELS = {"hidden_size": "hidden size", "num_hidden_layers": "decoder layers",
                "num_attention_heads": "attention heads", "num_key_value_heads": "key/value heads",
                "intermediate_size": "MLP width"}


def model_facts(tensors: dict, prefix: str) -> dict:
    """The configuration values the DiT's tensors (``{name: (file, offset, info)}``, names
    under *prefix*) show: hidden size, decoder layers, attention and key/value heads,
    MLP width. A value no tensor shows is absent."""
    def shape(name):
        info = tensors.get(prefix + name)
        return info[2].get("shape") if info else None

    out: dict = {}
    emb = shape("null_condition_emb")
    if emb:
        out["hidden_size"] = int(emb[-1])
    layers = {n[len(prefix):].split(".")[2] for n in tensors
              if n.startswith(prefix + "decoder.layers.")}
    if layers:
        out["num_hidden_layers"] = len(layers)
    head_dim = _COMMON["head_dim"]
    for key, name, per in (("num_attention_heads", "self_attn.q_proj.weight", head_dim),
                           ("num_key_value_heads", "self_attn.k_proj.weight", head_dim),
                           ("intermediate_size", "mlp.gate_proj.weight", 1)):
        rows = shape("decoder.layers.0." + name)
        if rows:
            out[key] = int(rows[0]) // per
    return out


class _TensorRecord:
    """What ``torch._utils._rebuild_tensor_v2`` would receive, kept as data."""

    def __init__(self, storage, offset, size, stride, *_rest):
        self.storage, self.offset = storage, offset
        self.size, self.stride = tuple(size), tuple(stride)


class _OrderedDict(dict):
    pass


_PT_GLOBALS = {("torch._utils", "_rebuild_tensor_v2"): _TensorRecord,
               ("torch", "FloatStorage"): "FloatStorage",
               ("collections", "OrderedDict"): _OrderedDict}


def _pt_tensor(raw_pickle: bytes) -> _TensorRecord:
    """The single tensor record of a torch file's ``data.pkl``, read by an unpickler that
    builds nothing but the names in ``_PT_GLOBALS`` (any other global refuses the file)."""
    import io
    import pickle

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            found = _PT_GLOBALS.get((module, name))
            if found is None:
                raise ConvertError(f"silence_latent.pt refers to {module}.{name}, which a "
                                   "silence latent does not hold; it was not read")
            return found

        def persistent_load(self, pid):
            if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
                raise ConvertError("silence_latent.pt holds an unexpected storage record")
            return {"type": pid[1], "key": str(pid[2]), "numel": pid[4]}

    try:
        record = Reader(io.BytesIO(raw_pickle)).load()
    except ConvertError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ConvertError(f"silence_latent.pt cannot be read: {type(e).__name__}: {e}") from e
    if not isinstance(record, _TensorRecord):
        raise ConvertError("silence_latent.pt holds no single tensor")
    return record


def _silence_from_pt(pt: Path) -> bytes:
    """The silence latent of the torch file *pt* as float32 bytes of shape [15000, 64].
    The file's tensor record is read without running its pickle, and must be one float32
    tensor of shape [1, 64, 15000] or [64, 15000], contiguous, at offset 0, in the file's
    own storage."""
    try:
        with zipfile.ZipFile(pt) as z:
            names = z.namelist()
            pkl = next((n for n in names if n.endswith("/data.pkl")), None)
            if pkl is None:
                raise ConvertError(f"{pt} is not a torch tensor file")
            record = _pt_tensor(z.read(pkl))
            storage = record.storage
            frames, channels = SILENCE_SHAPE
            layouts = {(1, channels, frames): (channels * frames, frames, 1),
                       (channels, frames): (frames, 1)}
            if (storage.get("type") != "FloatStorage"
                    or layouts.get(record.size) != record.stride or record.offset != 0
                    or storage.get("numel") != SILENCE_SHAPE[0] * SILENCE_SHAPE[1]):
                raise ConvertError(
                    f"{pt} holds a {storage.get('type')} tensor of shape {list(record.size)}, "
                    f"stride {list(record.stride)}, not the float32 [1, 64, 15000] silence "
                    "latent")
            entry = pkl[:-len("data.pkl")] + "data/" + storage["key"]
            if entry not in names:
                raise ConvertError(f"{pt} lacks the data of its tensor")
            raw = z.read(entry)
    except (OSError, zipfile.BadZipFile) as e:
        raise ConvertError(f"{pt} cannot be read: {e}") from e
    if len(raw) != SILENCE_BYTES:
        raise ConvertError(f"{pt} holds {len(raw)} bytes, not the 64 x 15000 float32 latent")
    return _transpose_f32(raw, SILENCE_SHAPE[1], SILENCE_SHAPE[0])


def _transpose_f32(raw: bytes, rows: int, cols: int) -> bytes:
    """The little-endian float32 matrix *raw* ([rows, cols], row-major) transposed to
    [cols, rows], as little-endian float32 bytes."""
    import array
    src = array.array("f")
    src.frombytes(raw)
    if sys.byteorder == "big":
        src.byteswap()
    out = array.array("f", bytes(len(raw)))
    for r in range(rows):
        out[r::rows] = src[r * cols:(r + 1) * cols]
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def _silence_from_gguf(path: Path) -> Optional[bytes]:
    """The ``silence_latent`` tensor of the GGUF at *path*, or None when it has none."""
    kv, tensors, data_start = read_gguf(path)
    info = tensors.get(SILENCE_NAME)
    if info is None or info["type"] != _GGML["F32"] or tuple(info["shape"]) != SILENCE_SHAPE:
        return None
    with open(path, "rb") as f:
        f.seek(data_start + info["offset"])
        raw = f.read(SILENCE_BYTES)
    return raw if len(raw) == SILENCE_BYTES else None


def silence_latent(path, say: Progress) -> tuple[bytes, str]:
    """``(latent bytes, where it came from)``: ``silence_latent.pt`` beside *path*, else
    a registered ACE-Step 1.5 DiT GGUF's, else the official file downloaded into the
    conversion folder (network policy and sha256 checked by localm's pull)."""
    p = Path(path)
    beside = (p if p.is_dir() else p.parent) / "silence_latent.pt"
    if beside.is_file():
        return _silence_from_pt(beside), str(beside)
    for gguf_path in _registered_dit_ggufs():
        try:
            raw = _silence_from_gguf(gguf_path)
        except (OSError, ValueError):
            continue
        if raw is not None:
            return raw, str(gguf_path)
    cached = output_dir() / "silence_latent.pt"
    if not cached.is_file():
        _download_silence(cached, say)
    elif _sha256(cached) != SILENCE_SHA256:
        cached.unlink(missing_ok=True)
        raise ConvertError(f"{cached} is not the official silence latent; it was removed")
    return _silence_from_pt(cached), f"{SILENCE_REPO} {SILENCE_FILE}"


def _download_silence(target: Path, say: Progress) -> None:
    """Fetch the official silence latent to *target* through the KoboldCpp runtime's
    pinned download (network policy, size and sha256 checked); nothing is left at
    *target* when it fails."""
    from localm import netpolicy

    from . import runtime
    say(f"Downloading the ACE-Step 1.5 silence latent (3.8 MB) from {SILENCE_REPO}...")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    why = None
    try:
        runtime._download(SILENCE_URL, part, say, "the silence latent")
        runtime.verify_file(part, SILENCE_SIZE, SILENCE_SHA256, "the silence latent")
        os.replace(part, target)
    except netpolicy.NetworkPolicyError as e:
        from localm.media.runtime_files import refused_download_message
        why = refused_download_message(e)
    except runtime.DownloadError as e:
        why = str(e)
    finally:
        part.unlink(missing_ok=True)
    if why is not None:
        raise ConvertError(
            f"The ACE-Step 1.5 silence latent is needed to convert this DiT and could not be "
            f"downloaded ({why}). Put silence_latent.pt from {SILENCE_REPO} ({SILENCE_FILE}) "
            "beside the file, or download the default ACE-Step 1.5 DiT GGUF, which holds it.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _registered_dit_ggufs() -> list:
    from localm.config import load_registry
    from localm.pathsafe import is_unc_or_device_path
    out = []
    for entry in load_registry().values():
        if not isinstance(entry, dict) or entry.get("architecture") != ARCH:
            continue
        raw = str(entry.get("path") or "")
        if raw and not is_unc_or_device_path(raw) and Path(raw).is_file():
            out.append(Path(raw))
    return out


def _fp8_table(kind: str) -> list:
    """The float16 value (a Python float, exact in float16) of each of the 256 FP8 codes
    of *kind* (E4M3FN or E5M2)."""
    out = [0.0] * 256
    exp_bits, man_bits, bias = (4, 3, 7) if kind == "F8_E4M3" else (5, 2, 15)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        e = (code >> man_bits) & ((1 << exp_bits) - 1)
        m = code & ((1 << man_bits) - 1)
        if kind == "F8_E4M3" and e == 0xF and m == 0x7:
            value = float("nan")
        elif kind == "F8_E5M2" and e == 0x1F:
            value = float("nan") if m else sign * float("inf")
        elif e == 0:
            value = sign * (m / (1 << man_bits)) * 2.0 ** (1 - bias)
        else:
            value = sign * (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
        out[code] = value
    return out


def _fp8_widener(kind: str):
    """A function turning the FP8 bytes of *kind* into the little-endian float16 bytes of
    the same values, two output bytes per input byte."""
    halves = [struct.pack("<e", v) for v in _fp8_table(kind)]
    low = bytes(h[0] for h in halves)
    high = bytes(h[1] for h in halves)

    def widen(raw: bytes) -> bytes:
        out = bytearray(2 * len(raw))
        out[0::2] = raw.translate(low)
        out[1::2] = raw.translate(high)
        return bytes(out)
    return widen


def _kv_bytes(key: str, vtype: int, value) -> bytes:
    def s(text: str) -> bytes:
        data = text.encode("utf-8")
        return struct.pack("<Q", len(data)) + data
    out = s(key) + struct.pack("<I", vtype)
    if vtype == _U32:
        return out + struct.pack("<I", int(value))
    if vtype == _F32:
        return out + struct.pack("<f", float(value))
    if vtype == _BOOL:
        return out + struct.pack("<?", bool(value))
    if vtype == _STR:
        return out + s(value)
    return out + struct.pack("<IQ", _I32, len(value)) + b"".join(
        struct.pack("<i", int(v)) for v in value)


def metadata(cfg: dict, name: str) -> list:
    """``[(key, type, value)]`` of the DiT GGUF for configuration *cfg*, in the order and
    with the types acestep.cpp's converter writes them."""
    a = ARCH
    kv: list[tuple[str, int, Any]] = [("general.architecture", _STR, a),
                                      ("general.name", _STR, name)]
    standard = (("num_hidden_layers", "block_count", _U32), ("hidden_size", "embedding_length", _U32),
                ("intermediate_size", "feed_forward_length", _U32),
                ("num_attention_heads", "attention.head_count", _U32),
                ("num_key_value_heads", "attention.head_count_kv", _U32),
                ("head_dim", "attention.key_length", _U32), ("vocab_size", "vocab_size", _U32),
                ("max_position_embeddings", "context_length", _U32),
                ("rms_norm_eps", "attention.layer_norm_rms_epsilon", _F32))
    for src, key, vtype in standard:
        if src in cfg:
            kv.append((f"{a}.{key}", vtype, cfg[src]))
    if cfg.get("rope_theta"):
        kv.append((f"{a}.rope.freq_base", _F32, float(cfg["rope_theta"])))
    for key in _U32_KEYS:
        if key in cfg:
            kv.append((f"acestep.{key}", _U32, cfg[key]))
    if cfg.get("is_turbo"):
        kv.append(("acestep.is_turbo", _BOOL, True))
    if cfg.get("fsq_input_levels"):
        kv.append(("acestep.fsq_input_levels", _ARR, list(cfg["fsq_input_levels"])))
    kv.append(("acestep.config_json", _STR, json.dumps(cfg, separators=(",", ":"))))
    return kv


def _pad(n: int) -> int:
    return -n % _ALIGN


def plan(path) -> tuple[dict, str]:
    """``(tensors, prefix)`` of the DiT at *path*: ``{gguf name: (file, offset, info)}``
    for every tensor of the DiT. Raises :class:`ConvertError` for a file that is no
    1.5 DiT or holds a tensor type that cannot be carried over."""
    files = shard_files(path)
    if not files:
        raise ConvertError(f"{path} holds no safetensors file")
    prefix = dit_prefix(path)
    if prefix is None:
        raise ConvertError(f"{path} holds no ACE-Step 1.5 diffusion model")
    try:
        everything = _tensors(files)
    except (OSError, ValueError) as e:
        raise ConvertError(f"{path} cannot be read: {e}") from e
    out = {}
    for name, (f, base, info) in everything.items():
        if not name.startswith(prefix):
            continue
        dtype = info.get("dtype")
        if dtype not in _GGML and dtype not in _FP8:
            raise ConvertError(f"Tensor {name} is stored as {dtype}, which the ACE-Step 1.5 "
                               "runtime cannot load; use a BF16, F16 or F32 copy of the model")
        out[name[len(prefix):]] = (f, base, info)
    if any(n.endswith(("scale_weight", "scale_input", "weight_scale")) for n in out):
        raise ConvertError("This DiT stores scaled FP8 weights (a scale per tensor); use the "
                           "BF16 model instead")
    if SILENCE_NAME in out:
        out.pop(SILENCE_NAME)
    return out, prefix


def output_bytes(tensors: dict) -> int:
    """Bytes the GGUF data section takes for *tensors* plus the silence latent."""
    total = 0
    for _f, _base, info in tensors.values():
        start, end = info["data_offsets"]
        n = end - start
        total += (n * 2 if info["dtype"] in _FP8 else n) + _ALIGN
    return total + SILENCE_BYTES + _ALIGN


def convert(path, *, name_hint: str = "", variant: Optional[str] = None,
            on_progress: Optional[Progress] = None,
            cancel_check: Optional[CancelCheck] = None) -> Path:
    """The GGUF of the ACE-Step 1.5 DiT at *path* (a file or an official folder), as the
    *variant* chosen when no config.json says it: the existing conversion, or a new one
    written now. Announces itself through *on_progress*, stops when *cancel_check* returns
    true (raises :class:`ConvertCancelled`), refuses when the disk lacks the room for a
    second copy of the weights, and removes what it wrote when it fails. Raises
    :class:`ConvertError` (:class:`VariantNeeded` among them) saying why it cannot
    convert."""
    say = on_progress or (lambda _m: None)
    cancelled = cancel_check or (lambda: False)
    tensors, prefix = plan(path)
    cfg, cfg_from = config_for(path, name_hint, {prefix + k: v for k, v in tensors.items()},
                               prefix, variant)
    key = variant if cfg_from.endswith("(chosen)") else None
    done = converted(path, key)
    if done is not None:
        return done
    out = output_path(path, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    need = output_bytes(tensors) + (1 << 20)
    free = shutil.disk_usage(out.parent).free
    if free < need:
        raise ConvertError(
            f"Converting this ACE-Step 1.5 DiT needs {need / 1024 ** 3:.1f} GB free in "
            f"{out.parent}; only {free / 1024 ** 3:.1f} GB is free")
    silence, silence_from = silence_latent(path, say)
    say(f"Converting the ACE-Step 1.5 diffusion model {Path(path).name} for the native runtime "
        f"once ({need / 1024 ** 3:.1f} GB, configuration from {cfg_from}, silence latent from "
        f"{silence_from}); later songs reuse it.")
    import uuid
    part = out.with_name(f"{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    record = _sidecar(out)
    try:
        _write(part, tensors, cfg, Path(path).stem, silence, say, cancelled)
        check_gguf(part, expect_tensors=len(tensors) + 1)
        record_part = record.with_name(f"{record.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
        record_part.write_text(json.dumps({"source": str(Path(path).resolve()), "variant": key}),
                               encoding="utf-8")
        os.replace(record_part, record)
        os.replace(part, out)
    except BaseException:
        part.unlink(missing_ok=True)
        if not out.exists():
            record.unlink(missing_ok=True)
        raise
    say(f"Converted: {out.name}.")
    return out


def _sidecar(out: Path) -> Path:
    return out.with_name(out.name[:-len(".gguf")] + ".source.json")


def prune(registered: list) -> list:
    """Remove the conversions in ``output_dir()`` whose source is not among the
    *registered* paths (registry entry paths), or has changed since (its current
    conversion name differs), or whose record is missing; and the partial files of
    processes that have ended. Returns the files removed. Never raises; a file that
    cannot be removed is logged and kept."""
    from localm.debuglog import logger
    folder = output_dir()
    if not folder.is_dir():
        return []
    sources = set()
    for raw in registered:
        try:
            sources.add(os.path.normcase(str(Path(raw).resolve())))
        except (OSError, ValueError):
            continue
    removed: list = []

    def drop(p: Path) -> None:
        try:
            p.unlink(missing_ok=True)
            removed.append(p)
        except OSError as e:
            logger.warning("acestep15: could not remove %s: %s", p, e)

    for gguf in folder.glob("*.gguf"):
        record = _sidecar(gguf)
        try:
            data = json.loads(record.read_text(encoding="utf-8"))
            source = str(data["source"])
            current = output_path(source, data.get("variant"))
            keep = (os.path.normcase(source) in sources
                    and os.path.normcase(str(current)) == os.path.normcase(str(gguf)))
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            keep = False
        if not keep:
            drop(gguf)
            if record.exists():
                drop(record)
    from localm.instances import pid_alive
    for part in folder.glob("*.part"):
        pieces = part.name.split(".")
        try:
            pid = int(pieces[-3])
        except (IndexError, ValueError):
            pid = None
        if pid is None or not pid_alive(pid):
            drop(part)
    return removed


def _write(target: Path, tensors: dict, cfg: dict, name: str, silence: bytes,
           say: Progress, cancelled: CancelCheck) -> None:
    names = sorted(tensors)
    infos, offset = [], 0
    for n in names:
        info = tensors[n][2]
        start, end = info["data_offsets"]
        size = end - start
        dtype = info["dtype"]
        if dtype in _FP8:
            gtype, size = _GGML["F16"], size * 2
        else:
            gtype = _GGML[dtype]
        infos.append((n, list(info["shape"]), gtype, offset, size))
        offset += size + _pad(size)
    infos.append((SILENCE_NAME, list(SILENCE_SHAPE), _GGML["F32"], offset, SILENCE_BYTES))
    kv = metadata(cfg, name)
    head = b"GGUF" + struct.pack("<IQQ", _GGUF_VERSION, len(infos), len(kv))
    head += b"".join(_kv_bytes(k, t, v) for k, t, v in kv)
    for n, shape, gtype, off, _size in infos:
        data = n.encode("utf-8")
        head += struct.pack("<Q", len(data)) + data + struct.pack("<I", len(shape))
        head += b"".join(struct.pack("<Q", int(d)) for d in reversed(shape))
        head += struct.pack("<IQ", gtype, off)
    head += b"\0" * _pad(len(head))
    tables = {k: _fp8_widener(k) for k in _FP8}
    total = sum(i[4] for i in infos)
    written, shown = 0, -1
    handles: dict = {}
    try:
        with open(target, "wb") as out:
            out.write(head)
            for (n, _shape, _gtype, _off, size) in infos[:-1]:
                if cancelled():
                    raise ConvertCancelled()
                src, base, info = tensors[n]
                fh = handles.get(src)
                if fh is None:
                    fh = handles[src] = open(src, "rb")
                start, end = info["data_offsets"]
                fh.seek(base + start)
                raw = fh.read(end - start)
                if len(raw) != end - start:
                    raise ConvertError(f"{src} ends before tensor {n} does")
                if info["dtype"] in _FP8:
                    raw = tables[info["dtype"]](raw)
                out.write(raw)
                out.write(b"\0" * _pad(size))
                written += size
                pct = int(100 * written / total)
                if pct >= shown + 10:
                    shown = pct
                    say(f"Converting: {pct}%")
            out.write(silence)
            out.write(b"\0" * _pad(SILENCE_BYTES))
            out.flush()
            os.fsync(out.fileno())
    finally:
        for fh in handles.values():
            fh.close()


def read_gguf(path) -> tuple[dict, dict, int]:
    """``(metadata, tensors, data offset)`` of the GGUF at *path*: ``metadata`` maps key
    to value (arrays as lists), ``tensors`` maps name to ``{"shape", "type", "offset"}``
    (shape in row-major order). Raises ``ValueError`` for a file that is no GGUF."""
    with open(path, "rb") as f:
        data = f.read(8 * 1024 * 1024)
    pos = 0

    def take(fmt: str) -> Any:
        nonlocal pos
        size = struct.calcsize(fmt)
        if pos + size > len(data):
            raise ValueError("the GGUF header is cut off")
        (val,) = struct.unpack_from("<" + fmt, data, pos)
        pos += size
        return val

    def text():
        nonlocal pos
        n = take("Q")
        if pos + n > len(data):
            raise ValueError("the GGUF header is cut off")
        out = data[pos:pos + n].decode("utf-8")
        pos += n
        return out

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q",
              12: "d"}

    def value(vtype):
        if vtype == _STR:
            return text()
        if vtype == _ARR:
            etype, n = take("I"), take("Q")
            return [value(etype) for _ in range(n)]
        if vtype not in scalar:
            raise ValueError(f"unknown GGUF value type {vtype}")
        return take(scalar[vtype])

    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = 4
    version, n_tensors, n_kv = take("I"), take("Q"), take("Q")
    if version not in (2, 3):
        raise ValueError(f"GGUF version {version} is not supported")
    kv = {}
    for _ in range(n_kv):
        key = text()
        kv[key] = value(take("I"))
    tensors = {}
    for _ in range(n_tensors):
        name = text()
        dims = [take("Q") for _ in range(take("I"))]
        gtype, offset = take("I"), take("Q")
        tensors[name] = {"shape": list(reversed(dims)), "type": gtype, "offset": offset}
    align = int(kv.get("general.alignment", _ALIGN))
    return kv, tensors, pos + (-pos % align)


def check_gguf(path, expect_tensors: Optional[int] = None) -> None:
    """Raise :class:`ConvertError` unless the GGUF at *path* reads back as an ACE-Step 1.5
    DiT the runtime accepts: the architecture, the configuration keys its loader
    requires, the silence latent, every tensor inside the file, and *expect_tensors*
    tensors when given."""
    try:
        kv, tensors, data_start = read_gguf(path)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        raise ConvertError(f"{path} does not read back as a GGUF: {e}") from e
    if kv.get("general.architecture") != ARCH:
        raise ConvertError(f"{path} is not an {ARCH} GGUF")
    required = [f"{ARCH}.{k}" for k in ("block_count", "embedding_length", "feed_forward_length",
                                         "attention.head_count", "attention.head_count_kv",
                                         "attention.key_length", "rope.freq_base",
                                         "attention.layer_norm_rms_epsilon")]
    required += [f"acestep.{k}" for k in ("in_channels", "audio_acoustic_hidden_dim",
                                           "patch_size", "sliding_window")]
    absent = [k for k in required if not kv.get(k)]
    if absent:
        raise ConvertError(f"{path} lacks the configuration keys {', '.join(absent)}")
    if SILENCE_NAME not in tensors:
        raise ConvertError(f"{path} lacks the silence latent")
    if expect_tensors is not None and len(tensors) != expect_tensors:
        raise ConvertError(f"{path} holds {len(tensors)} tensors, not {expect_tensors}")
    sizes = {0: 4, 1: 2, 30: 2}
    end = data_start
    for t in tensors.values():
        if t["type"] in sizes:
            n = 1
            for d in t["shape"]:
                n *= d
            end = max(end, data_start + t["offset"] + n * sizes[t["type"]])
    if Path(path).stat().st_size < end:
        raise ConvertError(f"{path} ends before its tensors do")
