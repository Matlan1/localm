# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which files of a folder belong to the Hugging Face model in it.

A downloaded model has the file list of its repository (:func:`recorded`). For any
other folder the exact file names such a model consists of decide (:func:`by_name`),
so a file somebody keeps beside the model is not taken for a part of it."""

from __future__ import annotations

import json
import os
import re
import stat as _stat
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Optional

from ..debuglog import logger
from . import placing

_NAMES = frozenset({
    "config.json", "generation_config.json", "adapter_config.json", "quantize_config.json",
    "quantization_config.json", "scheduler_config.json", "preprocessor_config.json",
    "processor_config.json", "image_processor_config.json", "video_preprocessor_config.json",
    "feature_extractor_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "tiktoken.model", "sentencepiece.bpe.model", "spiece.model", "vocab.json", "vocab.txt",
    "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
    "chat_template.json", "modules.json", "sentence_bert_config.json",
    "config_sentence_transformers.json", "silence_latent.pt", ".gitattributes", "readme.md",
    "license", "license.txt", "license.md", "notice", "notice.txt", "use_policy.md",
})
_WEIGHT_RE = re.compile(
    r"(model|pytorch_model|diffusion_pytorch_model|adapter_model|consolidated)"
    r"(\.[a-z0-9_]+)?(-\d{5}-of-\d{5})?\.(safetensors|bin|pth)(\.index\.json)?", re.IGNORECASE)
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".h5", ".msgpack")
_MAX_JSON_BYTES = 64 * 1024 * 1024
_IMPORT_RE = re.compile(r"^\s*from\s+\.(\w+)\s+import", re.MULTILINE)
_HF_DATA = PurePosixPath(".cache/huggingface")
SIDE_FILES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})


def _json(path: Path) -> object:
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def is_link(path: Path | os.DirEntry) -> bool:
    """True for a symbolic link or a Windows junction."""
    try:
        if isinstance(path, os.DirEntry):
            return path.is_symlink() or path.is_junction()
        return os.path.islink(path) or os.path.isjunction(path)
    except OSError:
        return False


def walk(folder: Path) -> Iterator[str]:
    """Every file and link below *folder*, ``/``-separated relative to it. A link to a
    folder is one item; nothing behind it is listed."""
    todo = [""]
    while todo:
        rel = todo.pop()
        with os.scandir(folder / rel if rel else folder) as entries:
            for e in entries:
                name = f"{rel}/{e.name}" if rel else e.name
                if e.is_dir(follow_symlinks=False) and not is_link(e):
                    todo.append(name)
                else:
                    yield name


def _code_files(folder: Path) -> set[str]:
    """The Python files the configs in *folder* name in ``auto_map``, and the ones
    in it that those import."""
    todo: set[str] = set()
    for name in ("config.json", "tokenizer_config.json", "processor_config.json",
                 "preprocessor_config.json", "generation_config.json"):
        data = _json(folder / name)
        auto = data.get("auto_map") if isinstance(data, dict) else None
        for value in (auto.values() if isinstance(auto, dict) else []):
            for ref in (value if isinstance(value, list) else [value]):
                if isinstance(ref, str) and ref:
                    todo.add(ref.split("--")[-1].split(".")[0] + ".py")
    found: set[str] = set()
    while todo:
        name = todo.pop()
        path = folder / name
        if name in found or not path.is_file():
            continue
        found.add(name)
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        todo |= {m + ".py" for m in _IMPORT_RE.findall(text)}
    return found


def _indexed_weights(folder: Path) -> set[str]:
    out: set[str] = set()
    for index in folder.glob("*.index.json"):
        data = _json(index)
        weights = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weights, dict):
            out |= {v for v in weights.values() if isinstance(v, str)}
    return out


def _module_folders(folder: Path) -> set[str]:
    """The subfolders a sentence-transformers ``modules.json`` names."""
    data = _json(folder / "modules.json")
    return {str(m["path"]).strip("/") for m in (data if isinstance(data, list) else [])
            if isinstance(m, dict) and m.get("path")}


def by_name(folder: Path) -> list[str]:
    """The files of the model in *folder*, by the names such a model uses."""
    code, weights, modules = _code_files(folder), _indexed_weights(folder), _module_folders(folder)
    out = []
    for rel in walk(folder):
        parent, _, name = rel.rpartition("/")
        known = name.casefold() in _NAMES or _WEIGHT_RE.fullmatch(name) is not None
        if (not parent and (known or name in code or name.casefold().endswith(".tiktoken"))
                or rel in weights or parent in modules and known
                or parent == "additional_chat_templates" and name.endswith(".jinja")):
            out.append(rel)
    return sorted(out)


def downloaded(folder: Path) -> list[str]:
    """The files in *folder* that huggingface_hub recorded as downloaded into it and
    that were not changed since."""
    try:
        from huggingface_hub._local_folder import read_download_metadata
    except ImportError:
        return []
    records = folder / _HF_DATA / "download"
    out = []
    try:
        names = [r for r in walk(records) if r.endswith(".metadata")] if records.is_dir() else []
    except OSError:
        return []
    for rel in names:
        name = rel[:-len(".metadata")]
        if name.startswith("localm-staging/") or not (folder / name).is_file():
            continue
        try:
            if read_download_metadata(folder, name) is not None:
                out.append(name)
        except (OSError, ValueError) as e:
            logger.debug("cannot read the download record of %s in %s: %s", name, folder, e)
    return sorted(out)


def recognised(folder: Path) -> list[str]:
    """The files of the model in *folder* as they are now: :func:`downloaded` and
    :func:`by_name` together."""
    return sorted({*downloaded(folder), *by_name(folder)})


def model_files(folder: Path, recorded: Optional[Iterable[str]] = None) -> list[str]:
    """The files in *folder*, ``/``-separated relative to it, that belong to its model:
    *recorded* (the list stored with the entry), else the :func:`recognised` ones. What huggingface_hub and localm keep there about the
    download, and the side files a desktop leaves, belong to it too; the originals a
    cut-off replacement set aside (``.localm-old-*``) never do."""
    names = set(recognised(folder)) if recorded is None else {str(n) for n in recorded}
    out = []
    for rel in walk(folder):
        first = rel.split("/", 1)[0].casefold()
        if first.startswith(".localm-old-"):
            continue
        if (rel in names or first == ".cache" or placing.reserved(rel)
                or "/" not in rel and first in SIDE_FILES):
            out.append(rel)
    return sorted(out)


def unknown_weights(folder: Path, files: Iterable[str]) -> list[str]:
    """Weight files in *folder* that are not among the model's own *files*."""
    own = set(files)
    return sorted(r for r in walk(folder)
                  if r not in own and r.casefold().endswith(_WEIGHT_SUFFIXES))


def stamp(path: Path) -> Optional[tuple[int, int]]:
    """Size and modification time of the file (or link) *path*, or None."""
    try:
        st = os.lstat(path)
    except (OSError, ValueError):
        return None
    return None if _stat.S_ISDIR(st.st_mode) else (st.st_size, st.st_mtime_ns)
