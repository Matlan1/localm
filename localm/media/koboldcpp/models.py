# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step 1.5 model files the native music backend loads, and pulling the
default set.

Each component is configured as a localm registry model name or a file path,
and must carry that component's GGUF architecture. Unset components use
``DEFAULT_FILES`` from ``DEFAULT_REPO``. A generation never downloads them
(``resolve_models`` with ``pull_missing=False`` raises :class:`ModelError` naming
the missing files); ``localm setup-music`` and the Music page's download offer
pull them through localm's model pull (so the download goes through the same
network policy, verification and registry as any other model) with progress. When a different model already holds
a default file's registry name, the default is pulled under ``DISTINCT_PREFIX``
plus that name.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional

from .server import Cancelled, ModelSet

DEFAULT_REPO = "Serveurperso/ACE-Step-1.5-GGUF"

# component -> default file in DEFAULT_REPO.
DEFAULT_FILES = {
    "lm": "acestep-5Hz-lm-0.6B-Q8_0.gguf",
    "text_encoder": "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "dit": "acestep-v15-turbo-Q4_K_M.gguf",
    "vae": "vae-BF16.gguf",
}

# Commit of DEFAULT_REPO the default files below were measured at.
DEFAULT_REVISION = "666ac70204440867d8c01ba4b119cc79c95b370a"

# component -> sha256 of its default file. A pull passes it as ``--sha256``, so
# a file whose bytes differ is refused or deleted.
DEFAULT_SHA256 = {
    "lm": "bdaf9e292d4470f31c19cafeaca1b74936a114667e3a85e5d33b65247e9908ec",
    "text_encoder": "972f23255e46adfe744a0eb9a0039f3c63988f65753b0968d776e8b27168c321",
    "dit": "55b4d8514850f3d0f82536f37e99673aaf48df802b5ae5b153eea32a2e2daa5e",
    "vae": "0599862ac5d15cd308e1d2e368373aea6c02e25ebd1737ad4a4562a0901b0ef8",
}

# component -> size in bytes of its default file.
DEFAULT_SIZES = {
    "lm": 709846656,
    "text_encoder": 784144960,
    "dit": 1445710272,
    "vae": 337420928,
}

# component -> the general.architecture its GGUF must carry.
ARCHITECTURES = {
    "lm": "acestep-lm",
    "text_encoder": "acestep-text-enc",
    "dit": "acestep-dit",
    "vae": "acestep-vae",
}

# component -> the localm registry type its GGUF registers as.
REGISTRY_TYPES = {
    "lm": "planner",
    "text_encoder": "text-encoder",
    "dit": "diffusion-unet",
    "vae": "vae",
}

DISTINCT_PREFIX = "ace-step-"

COMPONENTS = ("text_encoder", "dit", "vae", "lm")

_OVERHEAD_WITH_LM = int(3.5 * 1024 ** 3)
_OVERHEAD_WITHOUT_LM = int(1.75 * 1024 ** 3)

Progress = Callable[[str], None]
CancelCheck = Callable[[], bool]


class ModelError(RuntimeError):
    """A configured model could not be found or is not that component, or the
    default could not be pulled."""


LABELS = {"text_encoder": "text encoder", "dit": "diffusion", "vae": "VAE",
          "lm": "planner"}


def _label(component: str) -> str:
    return LABELS.get(component, component.replace("_", " "))


def default_names(component: str) -> list[str]:
    """Registry names the default file of *component* may be registered under:
    the name ``localm pull`` gives it, then the distinct name."""
    stem = Path(DEFAULT_FILES[component]).stem
    return [stem, DISTINCT_PREFIX + stem]


def shown_name(value: str) -> str:
    """*value* as shown to users: a registered model name unchanged, a file path
    as its file name only."""
    value = (value or "").strip()
    return PureWindowsPath(value).name if ("/" in value or "\\" in value) else value


def _raw_path(value: str) -> str:
    from localm.model_manager import get_model_path
    found = get_model_path(value)
    return str(found) if found is not None else value


def is_network_or_device(value: str) -> bool:
    """True when *value*, or the file a registry name points at, is a UNC or
    device path. Judged on the string alone, without touching the filesystem."""
    from localm.pathsafe import is_unc_or_device_path
    value = (value or "").strip()
    return bool(value) and is_unc_or_device_path(_raw_path(value))


def resolve_path(value: str) -> Optional[Path]:
    """The file for a configured *value*: a registry model name, else a local
    file path. None when it is neither, and for a UNC or device path, which is
    never opened."""
    value = (value or "").strip()
    if not value or is_network_or_device(value):
        return None
    p = Path(_raw_path(value)).expanduser()
    try:
        return p if p.is_file() else None
    except OSError:
        return None


def architecture_of(path: Path) -> Optional[str]:
    from localm.model_manager import gguf_architecture
    try:
        return gguf_architecture(path)
    except Exception:  # noqa: BLE001
        return None


def find_default(component: str) -> Optional[Path]:
    """The downloaded default file of *component*, or None. A registry entry
    under a default name whose architecture is not this component's is skipped."""
    for name in default_names(component):
        p = resolve_path(name)
        if p is not None and architecture_of(p) == ARCHITECTURES[component]:
            return p
    return None


def default_pull(component: str) -> tuple[str, Optional[str]]:
    """``(spec, name)`` for pulling the default file of *component*: *name* is
    None when its usual registry name is free, else the distinct name."""
    spec = f"{DEFAULT_REPO}:{DEFAULT_FILES[component]}"
    plain = default_names(component)[0]
    return spec, (None if resolve_path(plain) is None else default_names(component)[1])


def _pull(spec: str, name: Optional[str], on_progress: Progress,
          cancel_check: CancelCheck, sha256: Optional[str] = None) -> None:
    from localm.model_manager._shared import PROGRESS_SENTINEL
    env = dict(os.environ, LOCALM_PROGRESS_JSON="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    from localm import selfcmd
    argv = selfcmd.argv("pull", flags=("-X", "utf8"))
    if name:
        argv += ["--name", name]
    if sha256:
        argv += ["--sha256", sha256]
    proc = subprocess.Popen(
        argv + ["--", spec],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env)
    tail: list = []
    last_pct = [-10.0]

    def _read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            if PROGRESS_SENTINEL in line:
                try:
                    data = json.loads(line.partition(PROGRESS_SENTINEL)[2])
                except (ValueError, RecursionError):
                    continue
                pct = data.get("pct") if isinstance(data, dict) else None
                total = data.get("total") if isinstance(data, dict) else None
                if isinstance(pct, (int, float)) and pct >= last_pct[0] + 10:
                    last_pct[0] = pct
                    size = f" of {total / 1024 ** 3:.2f} GB" if total else ""
                    on_progress(f"Downloading {spec.rsplit(':', 1)[-1]}: {pct:.0f}%{size}")
                continue
            tail.append(line)
            del tail[:-6]

    reader = threading.Thread(target=_read, name="music-model-pull", daemon=True)
    reader.start()
    while proc.poll() is None:
        reader.join(0.25)
        if cancel_check():
            proc.kill()
            proc.wait()
            raise Cancelled()
    reader.join(5)
    if proc.returncode != 0:
        raise ModelError(f"could not download {spec}: " + (" / ".join(tail) or
                                                            f"exit code {proc.returncode}"))


def safetensors_dit(value: str) -> Optional[Path]:
    """The file or folder a configured DiT *value* (a registry name or a path) names
    when it holds an ACE-Step 1.5 DiT as ``.safetensors`` (``convert15.dit_prefix``),
    else None. A network or device path is never read."""
    from . import convert15
    value = (value or "").strip()
    if not value or is_network_or_device(value):
        return None
    p = Path(_raw_path(value)).expanduser()
    return p if convert15.dit_prefix(p) is not None else None


def resolve_models(native_cfg: dict, *, use_lm: bool = True, pull_missing: bool = True,
                   on_progress: Optional[Progress] = None,
                   cancel_check: Optional[CancelCheck] = None,
                   convert: bool = False) -> ModelSet:
    """The model set for *native_cfg* (``plugins.music.native``).

    A configured component must resolve to a file with that component's
    architecture, or :class:`ModelError` says why; it is never replaced by the
    default. A configured DiT that is ACE-Step 1.5 as ``.safetensors`` resolves to its
    GGUF conversion (``convert15``), made now when *convert* is true; without
    *convert* a DiT not converted yet is checked to be convertible (else
    :class:`ModelError` says why) and resolves to the source itself. An unset component uses
    the default, pulled first when *pull_missing* is true. The LM is skipped when
    *use_lm* is false. Raises :class:`Cancelled` when *cancel_check* stops a
    conversion."""
    say = on_progress or (lambda _m: None)
    cancelled = cancel_check or (lambda: False)
    paths: dict = {}
    not_downloaded: list = []
    for comp in COMPONENTS:
        if comp == "lm" and not use_lm:
            continue
        configured = str(native_cfg.get(comp) or "").strip()
        source = safetensors_dit(configured) if comp == "dit" else None
        if source is not None:
            variant = str(native_cfg.get("variant") or "")
            paths[comp] = _converted_dit(source, configured, convert, say, cancelled,
                                         variant if variant in ("turbo", "base") else None)
            continue
        if configured:
            shown = shown_name(configured)
            if is_network_or_device(configured):
                raise ModelError(
                    f"the configured music {_label(comp)} model '{shown}' is a network or "
                    "device path, which is not allowed")
            p = resolve_path(configured)
            if p is None:
                raise ModelError(
                    f"the configured music {_label(comp)} model '{shown}' "
                    "is not a file or a model in the library")
            arch = architecture_of(p)
            if arch != ARCHITECTURES[comp]:
                raise ModelError(
                    f"the configured music {_label(comp)} model '{shown}' is not an "
                    f"ACE-Step {_label(comp)} model (its architecture is "
                    f"{arch or 'unreadable'}, "
                    f"expected {ARCHITECTURES[comp]})")
            paths[comp] = p
            continue
        p = find_default(comp)
        if p is None:
            if not pull_missing:
                not_downloaded.append(comp)
                continue
            spec, name = default_pull(comp)
            say(f"Downloading the default music {_label(comp)} model "
                f"({DEFAULT_FILES[comp]})...")
            _pull(spec, name, say, cancelled, DEFAULT_SHA256[comp])
            p = find_default(comp)
            if p is None:
                raise ModelError(f"{spec} downloaded but is not in the model library as an "
                                 f"ACE-Step {_label(comp)} model")
        paths[comp] = p
    if not_downloaded:
        size = sum(DEFAULT_SIZES[c] for c in not_downloaded) / 1024 ** 3
        labels = [_label(c) for c in not_downloaded]
        named = (", ".join(labels[:-1]) + " and " + labels[-1]) if len(labels) > 1 \
            else labels[0]
        raise ModelError(
            f"the default ACE-Step {named} "
            f"model{'s are' if len(not_downloaded) > 1 else ' is'} not downloaded "
            f"({size:.1f} GB): run 'localm setup-music', or generate from the Music "
            "page, which offers the download")
    return ModelSet(text_encoder=str(paths["text_encoder"]), dit=str(paths["dit"]),
                    vae=str(paths["vae"]),
                    lm=str(paths["lm"]) if "lm" in paths else None)


def _converted_dit(source: Path, configured: str, convert: bool, say: Progress,
                   cancelled: CancelCheck, variant: Optional[str] = None) -> Path:
    from . import convert15
    try:
        if not convert:
            tensors, prefix = convert15.plan(source)
            cfg, cfg_from = convert15.config_for(
                source, configured, {prefix + k: v for k, v in tensors.items()}, prefix, variant)
            done = convert15.converted(source, variant if cfg_from.endswith("(chosen)") else None)
            return done if done is not None else source
        from localm.config import load_registry
        registered = [str(e.get("path")) for e in load_registry().values()
                      if isinstance(e, dict) and e.get("path")]
        convert15.prune(registered + [str(source)])
        return convert15.convert(source, name_hint=configured, variant=variant,
                                 on_progress=say, cancel_check=cancelled)
    except convert15.ConvertCancelled as e:
        raise Cancelled("the conversion was cancelled") from e
    except convert15.VariantNeeded as e:
        raise ModelError(
            f"the music diffusion model '{shown_name(configured)}' is ACE-Step 1.5 without a "
            f"config.json: {e}. Choose it in the Variant field on the Music page, with "
            "--variant on localm music, as native_models.variant in the API, or in Settings "
            "> Media > Music") from e
    except (convert15.ConvertError, OSError) as e:
        raise ModelError(f"the music diffusion model '{shown_name(configured)}' could not be "
                         f"converted: {e}") from e


def estimate_bytes(models: ModelSet) -> int:
    """Approximate VRAM the model set needs: the files plus the planner's KV
    cache and working buffers."""
    total = 0
    for p in (models.text_encoder, models.dit, models.vae, models.lm):
        if p:
            try:
                total += Path(p).stat().st_size
            except OSError:
                pass
    return total + (_OVERHEAD_WITH_LM if models.lm else _OVERHEAD_WITHOUT_LM)
