# SPDX-License-Identifier: AGPL-3.0-or-later
"""The environment and app-state snapshot a report carries: platform, GPUs,
native runtime, loaded model, session mode, plugins, the allowlisted config
subset, dependency versions, and the in-memory recent-activity log.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Optional

import localm.bugreport as _br


def _localm_version() -> str:
    # Live VERSION-file read, falling back to installed metadata.
    try:
        from localm._version import read_version
        return read_version()
    except Exception:
        return "unknown"


def _runtime_libs() -> tuple:
    """(binary_dir or None, sorted list of native library file NAMES present).
    Names only - never full paths beyond the resolved dir, never contents."""
    try:
        from localm.inference.backends.llamacpp._loader import (
            lib_filename, runtime_binary_dir)
        d = runtime_binary_dir()
        if d is None:
            return None, [], ""
        # Shared libraries only; the bundled llama-*.exe tools are skipped.
        names = sorted(
            f.name for f in Path(d).iterdir()
            if f.is_file() and (f.suffix.lower() in (".dll", ".so", ".dylib")
                                or ".so." in f.name)
        )
        return d, names, lib_filename()
    except Exception:
        return None, [], ""


# Shown for an environment field whose probe ran but returned nothing.
_NOT_DETECTED = "not detected"


def _gpu_inventory() -> list:
    """Every GPU in this process's last completed ``discover.list_gpus``
    reading, one line each: index, name, and free / total memory, numbered as
    torch numbers them (nvidia-smi's own order for a line marked "via
    nvidia-smi"). That is not llama.cpp's device numbering on a Vulkan or
    SYCL build, nor when an integrated GPU sits beside a discrete one. Never probes: a
    process that has not read its GPUs yet gets one ``not measured`` line, and
    an empty reading one ``not detected`` line. Never raises."""
    try:
        from localm.discover import last_gpu_reading
        gpus = last_gpu_reading()
    except Exception as e:
        return [f"not measured ({type(e).__name__})"]
    if gpus is None:
        return ["not measured in this process"]
    if not gpus:
        return [_NOT_DETECTED]
    gb = 1024 ** 3
    lines = []
    for g in gpus:
        if not isinstance(g, dict):
            continue
        free, total = g.get("free"), g.get("total")
        if isinstance(free, int) and isinstance(total, int):
            mem = f"{free / gb:.1f} of {total / gb:.1f} GB free"
        elif isinstance(total, int):
            mem = f"{total / gb:.1f} GB total, free {_NOT_DETECTED}"
        else:
            mem = f"memory {_NOT_DETECTED}"
        src = f" via {g['source']}" if g.get("source") else ""
        lines.append(f"{g.get('index')}: {g.get('name') or _NOT_DETECTED} "
                     f"({mem}{src})")
    return lines


def collect_diagnostics(context: Optional[dict] = None) -> dict:
    """Gather a safe, useful environment snapshot. Never raises."""
    context = dict(context or {})
    diag: dict = {}
    try:
        diag["localm_version"] = _localm_version()
        diag["python"] = sys.version.split()[0]
        diag["platform"] = platform.platform()
        diag["machine"] = platform.machine()
    except Exception:
        # Omit these basic fields on failure; the rest of the snapshot is
        # gathered by the independently guarded blocks below.
        pass

    try:
        from localm import hwdetect
        det = hwdetect.detect()
        if det.gpu_state == "unknown":
            # The adapter enumeration did not run: an empty list would read as
            # "this box has no GPU".
            diag["gpu_vendors"] = (
                f"detection failed ({det.probe_error or 'adapter enumeration did not run'})")
        else:
            diag["gpu_vendors"] = det.vendors or []
        if det.driverless:
            diag["gpu_without_driver"] = [*det.driverless, *["restart needed"] * det.driver_restart]
        # recommended_install_backend, NOT det.recommended: the latter is the
        # blanket "vulkan whenever any GPU is present" value and can contradict
        # what the installer would actually provision.
        diag["recommended_backend"] = hwdetect.recommended_install_backend(det)
        diag["detect_source"] = det.source
        off = hwdetect.cuda_obstacle(det)
        if off:
            diag["nvidia_cuda_kept_off"] = " ".join(filter(None, off))
    except Exception as e:
        diag["gpu_vendors"] = f"detection failed ({type(e).__name__})"

    # NVIDIA driver / CUDA capability, when an NVIDIA GPU is involved.
    try:
        from localm.setup_llama import nvidia_preflight
        vendors = diag.get("gpu_vendors")
        if (isinstance(vendors, list) and "nvidia" in vendors) or context.get("backend") == "cuda":
            nv = nvidia_preflight()
            if nv.present:
                diag["nvidia_gpu"] = nv.gpu_name or _NOT_DETECTED
                diag["nvidia_driver"] = nv.driver_version or _NOT_DETECTED
                diag["nvidia_cuda_capability"] = nv.cuda_capability or _NOT_DETECTED
                diag["nvidia_compute_capability"] = nv.compute_capability or _NOT_DETECTED
                diag["nvidia_cuda_line"] = (
                    "none" if diag.get("nvidia_cuda_kept_off") == "code" else nv.cuda_line)
                diag["nvidia_gpus"] = [
                    f"{g['index']}: {g['name'] or _NOT_DETECTED} "
                    f"({g['free_mib'] / 1024:.1f} of {g['total_mib'] / 1024:.1f} GB free)"
                    for g in (getattr(nv, "gpus", None) or [])
                ] or [_NOT_DETECTED]
                if getattr(nv, "failed", ""):
                    diag["nvidia_smi_failed"] = _br._scrub_secrets(nv.failed)
    except Exception:
        # Omit the NVIDIA fields on failure (no nvidia-smi, a driver hiccup).
        pass

    diag["gpus"] = _gpu_inventory()

    try:
        res = _runtime_libs()
        binary_dir = res[0]
        names = res[1]
        diag["native_runtime_provisioned"] = binary_dir is not None
        diag["native_libs"] = names
    except Exception:
        # Omit the native library names when the runtime dir is missing or
        # unreadable.
        pass

    # WHICH llama.cpp build is installed, and whether the user has pinned one.
    # Separately guarded from the library listing above so one failing does not
    # cost the other. Recorded at provision time by setup_llama, so this is a
    # lookup, not a probe.
    try:
        from localm import setup_llama
        build = setup_llama.installed_build()
        backend = setup_llama.installed_backend()
        if backend:
            diag["native_runtime_backend"] = backend
        choice = setup_llama.backend_choice()
        if choice:
            diag["native_runtime_requested"] = choice["requested"]
            diag["native_runtime_requested_reason"] = (
                _br._scrub_secrets(choice["reason"]) if choice["reason"] else "not recorded")
        use = setup_llama.runtime_in_use()
        if use["source"] not in (None, "provisioned"):
            diag["native_runtime_in_use"] = f"{use['backend'] or 'unknown'} (from {use['source']})"
        # "not recorded" rather than an omitted field, so an install with no
        # recorded tag stays distinguishable from a failed collection.
        diag["native_runtime_build"] = (
            setup_llama.describe_build(build, backend) if build else "not recorded")
        if use["dir"] and (system := setup_llama.adapted_for(use["dir"])):
            diag["native_runtime_adapted"] = f"glibc {system}"
        pin = setup_llama.pinned_tag()
        if pin:
            diag["native_runtime_pin"] = pin
    except Exception:
        # Omit these fields when the marker/config is unreadable or setup_llama
        # cannot import on a broken install.
        pass

    # Caller-supplied context (chosen backend, the operation, etc.).
    for k in ("operation", "backend", "requested_backend", "with_cudart"):
        if k in context:
            diag[k] = context[k]

    # App / runtime state. Each collector is independently guarded and returns
    # empty on failure, so a missing piece never costs the rest of the report.
    diag["loaded_model"] = _loaded_model_info()
    diag.update(_runtime_state())          # session_mode, debug_mode
    diag["enabled_plugins"] = _enabled_plugins()
    diag["config_subset"] = _safe_config_subset()
    diag["config_unreadable"] = _config_unreadable()
    diag["dependencies"] = _dependency_versions()
    diag.update(_from_sources())
    return diag


def add_source(field: str, collect) -> None:
    """Add the diagnostics field *field* to every report from now on, its value what
    *collect()* returns when the report is made. Raises nothing."""
    _br._diagnostic_sources[field] = collect


def _from_sources() -> dict:
    """``{field: value}`` of every :func:`add_source` field. A source that raises
    gives ``{"error": <exception type>}`` and its failure goes to the log."""
    out = {}
    for field, collect in list(_br._diagnostic_sources.items()):
        try:
            out[field] = collect()
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("bug report: the %s diagnostics could not be collected: %s",
                           field, e)
            out[field] = {"error": type(e).__name__}
    return out


# Config keys SAFE to echo into a report and useful for debugging a setup. An
# allowlist (never the whole config) so a future secret-bearing key cannot be
# auto-leaked; path-like values are home-scrubbed and URL-like values
# credential-scrubbed before they are rendered. The API key lives in auth.key,
# never config.json.
_SAFE_CONFIG_KEYS = (
    "binary_dir", "n_ctx", "n_ctx_max", "n_ctx_grow", "ctx_auto", "ctx_reserve", "n_gpu_layers",
    "n_gpu_layers_auto", "n_cpu_moe", "moe_cache_mib", "cpu_threads", "use_mmap", "gguf_unpin_host_weights", "kv_cache_type", "mtp_enabled", "mtp_draft_tokens",
    "spec_source", "spec_draft_tokens", "spec_draft_model", "parallel_slots",
    "main_gpu_index",
    "gpu_split_indices", "gpu_split_ratios", "max_tokens",
    "model_swap_policy", "unload_for_room", "idle_unload_seconds", "reload_llm_after_imagine",
    "port", "require_auth", "cors_origins", "mode", "chat_mode", "coder_mode",
    "net_mode", "comfy_launch_cmd", "comfy_workdir", "comfy_api_url",
    "net_search_url", "coder_reviewer", "coder_review", "voice_stt_model",
)


# Distributions whose versions actually shape a localm failure. Optional / absent
# packages are simply skipped, so this stays correct across install profiles.
_REPORTED_DISTS = (
    "localm", "localm-llama-runtime", "llama-cpp-python", "torch", "transformers",
    "huggingface-hub", "fastapi", "uvicorn", "ctranslate2", "faster-whisper", "av",
)


def _loaded_model_info() -> dict:
    """Snapshot of the in-process inference engine (model, backend, loaded?, ctx).

    Empty when no server engine is loaded in THIS process (e.g. a CLI
    ``bug-report``) or it cannot be read. Never raises."""
    try:
        from localm.inference import http_server as hs
        eng = getattr(hs, "_engine", None)
        if eng is None:
            return {}
        info: dict = {
            "model": getattr(eng, "display_name", "") or "(unnamed)",
            "loaded": bool(getattr(eng, "loaded", False)),
        }
        backend = getattr(eng, "_backend", None)
        if backend is not None:
            info["backend"] = type(backend).__name__
        ctx = getattr(eng, "effective_ctx_max", None)
        if ctx:
            info["effective_ctx_max"] = ctx
        return info
    except Exception:
        return {}


def _runtime_state() -> dict:
    """Session mode + debug flag. These explain WHY a report may carry little
    history: privacy mode writes nothing, and a non-debug run keeps no log file.
    Never raises."""
    state: dict = {}
    try:
        from localm.audit import effective_mode
        state["session_mode"] = effective_mode("server").value
    except Exception:
        # Omit the session mode when it cannot be read. This is a status
        # readout, NOT the privacy-mode gate that protects session writes.
        pass
    try:
        from localm.debuglog import debug_enabled
        state["debug_mode"] = bool(debug_enabled())
    except Exception:
        # Omit the debug flag when it cannot be read.
        pass
    return state


def _enabled_plugins() -> list:
    """Names of enabled engine plugins, from config. Never raises."""
    try:
        from localm.config import load_config
        pl = load_config().get("plugins_enabled", [])
        return [str(p) for p in pl] if isinstance(pl, list) else []
    except Exception:
        return []


def _safe_config_subset() -> dict:
    """An allowlisted, scrubbed slice of the user config: enough to debug a setup
    problem (context sizing, ports, media URLs, privacy mode) without any secret.
    Never raises."""
    try:
        from localm.config import load_config
        cfg = load_config()
    except Exception:
        return {}
    out: dict = {}
    for key in _SAFE_CONFIG_KEYS:
        if key not in cfg:
            continue
        out[key] = _scrub_config_value(cfg[key])
    return out


def _scrub_config_value(val):
    """*val* with every string inside it passed through ``_scrub_secrets``: a
    ``str`` directly, the values and ``str`` keys of a ``dict`` and the items
    of a ``list``/``tuple`` recursively (a tuple comes back as a list).
    ``bool``, ``int``, ``float`` and ``None`` are returned unchanged; any other
    type is rendered with ``str()`` and scrubbed."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return _br._scrub_secrets(val)
    if isinstance(val, dict):
        return {(_br._scrub_secrets(k) if isinstance(k, str) else k): _scrub_config_value(v)
                for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_scrub_config_value(v) for v in val]
    return _br._scrub_secrets(str(val))


def _config_unreadable() -> bool:
    """True only when config.json (or its .bak) EXISTS and could not be parsed,
    in which case _safe_config_subset() is showing built-in defaults rather than
    the user's real settings - see config.load_config_checked. Independent of
    _safe_config_subset (which stays on load_config(), where the signal this
    needs is discarded), so a corrupt config does not render identically to no
    config at all. Never raises."""
    try:
        from localm.config import load_config_checked
        return not load_config_checked()[1]
    except Exception:
        # Could not even determine read_ok (e.g. a broken install failing the
        # import): say nothing rather than assert a corruption we never checked.
        return False


def _dependency_versions() -> dict:
    """Versions of the packages that shape a localm failure (native runtime, HF
    stack, server stack). Absent packages are omitted. localm itself is listed
    with the running version (``_localm_version``), not the installed metadata.
    Never raises."""
    out: dict = {}
    try:
        from importlib.metadata import PackageNotFoundError, version
    except Exception:
        return out
    for dist in _REPORTED_DISTS:
        if dist == "localm":
            out[dist] = _localm_version()
            continue
        try:
            out[dist] = version(dist)
        except PackageNotFoundError:
            continue
        except Exception:
            continue
    return out


def _ring_activity() -> list:
    """The in-memory recent-activity buffer without its chat-content records,
    or [] if unavailable. Never raises."""
    try:
        from localm._log_digest import withhold_content
        from localm.debuglog import recent_activity
        lines = recent_activity()
        try:
            from localm.config import home_dir
            pre_log = home_dir() / "logs" / "pre_restart.log"
            if pre_log.exists():
                lines = pre_log.read_text(encoding="utf-8").splitlines() + ["--- RESTART ---"] + lines
                try:
                    pre_log.unlink(missing_ok=True)
                except OSError as e:
                    # Privacy cleanup: the plaintext pre-restart log is deleted
                    # after being folded into the report. If the delete fails
                    # the file PERSISTS on disk, so the failure is logged rather
                    # than swallowed and the leftover stays discoverable.
                    from localm.debuglog import logger
                    logger.warning(
                        "bugreport: could not delete %s after reading it (%s); "
                        "the plaintext log remains on disk", pre_log, e)
        except Exception:
            # A missing or unreadable pre-restart log leaves the in-memory
            # activity on its own.
            pass
        return withhold_content(lines)
    except Exception:
        return []
