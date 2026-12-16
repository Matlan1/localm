"""Where a Hugging Face model folder can carry code, read without running it.

Used by the integrity scan and by the loader's custom-code check, so both name
the same files. Nothing here imports or executes anything from the folder.
"""
from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Files transformers consults for an ``auto_map``.
AUTO_MAP_FILES = ("config.json", "tokenizer_config.json", "preprocessor_config.json",
                  "processor_config.json", "video_preprocessor_config.json")
# Model types whose classes in transformers load the checkpoint whatever the
# folder's own code says.
TRANSFORMERS_FIRST = frozenset({"kimi_linear"})
# Model types localm has its own classes for, used instead of the folder's code
# while ``hf_trust_remote_code`` is off.
LOCALM_OWN_TYPES = {
    "ouro": "localm.inference.backends._hf_ouro",
    "qwen": "localm.inference.backends._hf_qwen_v1",
}
# Model types localm loads on its own classes whatever ``hf_trust_remote_code``
# says: the folder's code loads their checkpoints wrongly on the transformers localm uses.
LOCALM_OWN_ALWAYS = frozenset({"qwen"})
# Model types that always load on classes localm or transformers provide.
NATIVE_TYPES = TRANSFORMERS_FIRST | LOCALM_OWN_ALWAYS
def has_transformers_support(folder: Path) -> bool:
    """True when the installed transformers, or localm itself (``LOCALM_OWN_TYPES``), has
    classes for the ``model_type`` in the ``config.json`` of *folder*. Reads files only;
    nothing is imported."""
    import importlib.util
    try:
        model_type = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("model_type")
        spec = importlib.util.find_spec("transformers")
    except (OSError, ValueError, ImportError, AttributeError, RecursionError) as e:
        logger.debug("could not check for transformers' own support of %s: %s", folder, e)
        return False
    if not isinstance(model_type, str) or not model_type or spec is None or not spec.origin:
        return False
    name = model_type.replace("-", "_")
    if not name.isidentifier():
        return False
    if model_type in LOCALM_OWN_TYPES:
        return True
    return (Path(spec.origin).parent / "models" / name / f"configuration_{name}.py").is_file()


# Files that are code or compiled code.
CODE_SUFFIXES = (".py", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".so", ".dll",
                 ".dylib", ".pyd")
# Files of a kind localm never loads.
UNLOADED_SUFFIXES = (".pkl", ".pickle", ".joblib", ".npy", ".npz", ".h5", ".hdf5", ".msgpack")
# The folder transformers loads ``generate`` from when ``trust_remote_code`` is on.
CUSTOM_GENERATE_DIR = "custom_generate"
# Largest Python file parsed.
MAX_PY_BYTES = 2 * 1024 * 1024
# Longest string literal in bundled code that is not reported as a blob.
MAX_LITERAL = 4096
# Most files listed in a message.
LIST_MAX = 8

# Calls in bundled code that start programs, open connections, load native code or
# run text as code. Names are matched as written (``subprocess.run``) or by their
# last part.
_CALL_PREFIXES = ("subprocess.", "os.exec", "os.spawn", "socket.", "urllib.", "requests.",
                  "httpx.", "http.client.", "ctypes.", "asyncio.create_subprocess")
_CALL_NAMES = frozenset({"os.system", "os.popen", "exec", "eval", "compile", "__import__",
                         "marshal.loads", "pickle.loads", "pickle.load", "importlib.import_module"})


@dataclass
class FolderCode:
    """What :func:`inspect_folder` found."""
    model_type: Optional[str] = None
    auto_map_files: list = field(default_factory=list)
    custom_generate: bool = False
    code_files: list = field(default_factory=list)
    unloaded_files: list = field(default_factory=list)
    adapter_base: Optional[str] = None
    calls: list = field(default_factory=list)
    unreadable: list = field(default_factory=list)
    read_files: list = field(default_factory=list)

    @property
    def declares_custom_code(self) -> bool:
        return bool(self.auto_map_files) or self.custom_generate

    @property
    def ships_code(self) -> bool:
        return self.declares_custom_code or bool(self.code_files)


def _read_json(path: Path, found: FolderCode) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        logger.debug("folder code: could not parse %s: %s", path, exc)
        found.unreadable.append(path.name)
        return None
    return data if isinstance(data, dict) else None


def _call_name(node: ast.Call) -> str:
    parts: list = []
    cur = node.func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _python_calls(path: Path, rel: str, found: FolderCode) -> None:
    try:
        if path.stat().st_size > MAX_PY_BYTES:
            found.unreadable.append(rel)
            return
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError, MemoryError):
        found.unreadable.append(rel)
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in _CALL_NAMES or name.startswith(_CALL_PREFIXES):
                found.calls.append(f"{rel}:{node.lineno} {name}")
        elif (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
              and len(node.value) > MAX_LITERAL):
            found.calls.append(f"{rel}:{node.lineno} a string of {len(node.value)} characters")


def inspect_folder(folder: Path) -> FolderCode:
    """The code-carrying parts of the model folder *folder*. Never raises for
    the folder's content; files it could not read are in ``unreadable``."""
    found = FolderCode()
    folder = Path(folder)
    for name in AUTO_MAP_FILES:
        p = folder / name
        if not p.is_file():
            continue
        found.read_files.append(name)
        data = _read_json(p, found)
        if data is None:
            continue
        if name == "config.json" and isinstance(data.get("model_type"), str):
            found.model_type = data["model_type"]
        if data.get("auto_map"):
            found.auto_map_files.append(name)
    found.custom_generate = (folder / CUSTOM_GENERATE_DIR).is_dir()
    adapter = folder / "adapter_config.json"
    if adapter.is_file():
        found.read_files.append("adapter_config.json")
        data = _read_json(adapter, found)
        base = data.get("base_model_name_or_path") if data else None
        if isinstance(base, str) and base:
            found.adapter_base = base
    try:
        files = sorted(p for p in folder.rglob("*") if p.is_file())
    except OSError:
        found.unreadable.append(folder.name)
        return found
    for p in files:
        rel = p.relative_to(folder).as_posix()
        suffix = p.suffix.lower()
        if suffix in CODE_SUFFIXES:
            found.code_files.append(rel)
            if suffix == ".py":
                found.read_files.append(rel)
                _python_calls(p, rel, found)
        elif suffix in UNLOADED_SUFFIXES:
            found.unloaded_files.append(rel)
    return found


def declares_custom_code(folder: Path) -> bool:
    """True when the folder asks transformers to run its own Python: an
    ``auto_map`` entry, or a ``custom_generate`` folder."""
    found = FolderCode()
    folder = Path(folder)
    if not folder.is_dir():
        return False
    for name in AUTO_MAP_FILES:
        p = folder / name
        if p.is_file():
            data = _read_json(p, found)
            if data and data.get("auto_map"):
                return True
    return (folder / CUSTOM_GENERATE_DIR).is_dir()


def stamp_names(folder: Path) -> list[str]:
    """Names (relative, ``/`` separators) of the files :func:`inspect_folder`
    reads in *folder*, for the scan's change stamp."""
    folder = Path(folder)
    names = [n for n in (*AUTO_MAP_FILES, "adapter_config.json") if (folder / n).is_file()]
    try:
        names += [p.relative_to(folder).as_posix() for p in sorted(folder.rglob("*.py"))
                  if p.is_file()]
    except OSError:
        pass
    return names


def listed(names: list[str]) -> str:
    """*names* as one phrase, at most ``LIST_MAX`` shown."""
    shown = ", ".join(names[:LIST_MAX])
    more = len(names) - LIST_MAX
    return shown + (f" and {more} more" if more > 0 else "")
