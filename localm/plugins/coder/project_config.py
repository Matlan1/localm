# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Per-project configuration loader for localcoder.

Reads ``.localcoder/config.toml`` from the working directory (or any parent).
Values are merged under CLI options - CLI flags always win.

Supported keys
--------------
model           = "gemma4-4b"
max_turns       = 20                      # turns per task; 0 is no turn limit
auto_approve    = false
always_confirm  = ["run_shell", "run_shell_background"]  # prompt even under auto_approve
memory_file     = ".localcoder/memory.md" # replaces the default memory search order;
                                          # relative to the project root, must stay
                                          # inside it
# max_tokens    = 4096                    # tokens per reply; unset: the server's limit,
                                          # grown on its own when a reply is cut off
temperature     = 0.7
repeat_penalty  = 1.0                     # positive number; the coder sends 1.0 (no
                                          # penalty) to a localm server unless set here
mode            = "privacy"               # privacy | log | full
seed            = 1234                    # RNG seed for reproducible sampling
verify          = "pytest -x && ruff check"  # exit-code check for interactive
                                          # sessions; overrides auto-detection
diagnostics     = false                   # no look for mistakes after .py edits
compaction_flush = false                  # skip the durable-notes pass before
                                          # compaction (on by default)
auto_allow_read_only_shell = true         # run provably read-only shell commands
                                          # inside the project without asking
language        = "python@3.13"           # the project's language and version
                                          # (a list for several); overrides
                                          # detection; for the same folder the
                                          # CLI's --language wins, and a choice
                                          # for a deeper folder wins over both

[toolchains]                              # interpreter or compiler per language;
python = "/usr/bin/python3.13"            # used only once the project is trusted

``auto_approve``, ``verify``, ``model``, ``memory_file``, ``[toolchains]`` and a ``mode``
that records more than the user's own coder mode take effect only once the project is
trusted (hook_trust.py). KEYS says of every key whether it needs that.

``model_refs`` is an optional ``{name as written: model id}`` table (the shape
config.json uses) that lets ``model`` follow a rename; a name with no entry still
resolves through the model's former names (``localm.model_ids``).

Tables read by their own loaders rather than by load_project_config:
``[mcp.servers.*]`` (mcp.py) and ``[[hooks.pre_tool_use]]`` /
``[[hooks.post_tool_use]]`` (hooks.py).

The file is optional; absent keys fall through to CLI defaults.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


_CONFIG_NAME = ".localcoder/config.toml"

# Every key load_project_config knows. "asks": left out until the project is trusted
# (``mode`` only when it widens). "alone": asked about by itself and held back where it is
# used (toolchains.resolve_context). "guards": a change to it asks again in a project that
# is trusted (hook_trust.guard_digest). "free": starts no program, loosens no protection.
KEYS: dict[str, str] = {
    "auto_approve": "asks", "verify": "asks", "model": "asks", "mode": "asks",
    "memory_file": "asks",
    "toolchains": "alone",
    "always_confirm": "guards", "model_refs": "guards",
    "max_turns": "free", "max_tokens": "free", "temperature": "free",
    "repeat_penalty": "free", "seed": "free", "diagnostics": "free",
    "auto_allow_read_only_shell": "free", "compaction_flush": "free", "language": "free",
}


def find_project_config(cwd: Path) -> Path | None:
    """Walk up from cwd looking for .localcoder/config.toml."""
    from .data_guard import near_path
    from .hook_trust import allow_links
    allow_links(cwd)
    current = near_path(cwd).resolve()
    for _ in range(10):   # cap the walk
        candidate = current / _CONFIG_NAME
        if candidate.is_file():
            return candidate
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


class ProjectConfigUnreadable(Exception):
    """``.localcoder/config.toml`` EXISTS but could not be read or parsed.

    Carries the offending path as ``.path`` so a local surface can point at it."""

    def __init__(self, message: str, path: Path | None = None):
        super().__init__(message)
        self.path = path


def read_project_config_file(path: Path) -> dict[str, Any]:
    """Parse the TOML file at *path* and return every table in it, unfiltered.

    Raises ProjectConfigUnreadable (carrying ``.path``) when the file cannot be
    read or parsed, or when no TOML parser is available."""
    try:
        import tomllib                     # Python 3.11+
    except ImportError:                    # pragma: no cover - requires-python >=3.12
        try:
            import tomli as tomllib        # backport for 3.10 and below
        except ImportError as e:
            raise ProjectConfigUnreadable(
                f"{path}: no TOML parser is available to read it", path) from e

    try:
        from .data_guard import near_path
        with near_path(path).open("rb") as f:
            raw = tomllib.load(f)
    except Exception as e:
        raise ProjectConfigUnreadable(f"{path}: {e}", path) from e
    return raw


def mode_widens(value: Any) -> bool:
    """Whether a project ``mode`` of *value* records more than the coder mode
    resolved without any project config. False for a value that is not a valid
    mode."""
    from localm.audit import _MODE_PERSISTENCE, SessionMode, effective_mode
    try:
        mode = SessionMode(str(value).strip().lower())
    except ValueError:
        return False
    return _MODE_PERSISTENCE[mode] > _MODE_PERSISTENCE[effective_mode("coder")]


def load_project_config(cwd: Path, *, trusted: bool | None = None) -> dict[str, Any]:
    """
    Load .localcoder/config.toml nearest to cwd.

    Returns an empty dict when NO file is found. Raises ProjectConfigUnreadable
    when a file EXISTS but cannot be read or parsed.

    That distinction is load-bearing. Returning ``{}`` for an unparseable file is
    byte-identical to "there is no project config here", and two of the keys it
    would silently drop are SAFETY settings rather than preferences:
    ``always_confirm`` (the user's "prompt me before a shell command even under
    --yes") empties at cli/_main.py, so shell tool calls run unprompted, and
    ``mode = "privacy"`` is dropped there and in audit.effective_mode, so a
    session the user marked private falls through to the global coder_mode and a
    transcript is written to disk.

    The message names the full path because every consumer is a LOCAL surface
    (the coder CLI and the debug log, which pathscrub redacts for bug reports);
    effective_mode never propagates it, it fails safe to PRIVACY instead.

    Unknown keys are still ignored silently: that is forward compatibility, not
    a failure.

    While the project is not trusted (``hook_trust.project_trusted``; *trusted*
    overrides that lookup), ``auto_approve``, ``verify`` and ``model`` are left
    out (``memory_file`` as well), and so is a ``mode`` that records more than the coder mode resolved
    without the project.
    """
    cfg, dropped, path = _load_with_trust(cwd, trusted)
    if dropped:
        from localm.debuglog import logger
        logger.debug("project config %s is not trusted; ignoring %s", path,
                     ", ".join(dropped))
    return cfg


def ignored_untrusted_keys(cwd: Path, *, trusted: bool | None = None) -> list[str]:
    """The keys of the project config that :func:`load_project_config` leaves
    out because the project is not trusted (empty when it is trusted, has no
    config, or sets none of them). Raises like ``load_project_config`` when the
    file cannot be read."""
    return _load_with_trust(cwd, trusted)[1]


def _load_with_trust(cwd: Path, trusted: bool | None):
    """``(config, keys left out for want of trust, config path)``."""
    path = find_project_config(cwd)
    if path is None:
        return {}, [], None                # genuinely absent: no project config
    raw = read_project_config_file(path)

    cfg = {k: v for k, v in raw.items() if k in KEYS}
    if "max_turns" in cfg:
        from .turn_limit import validate_max_turns
        try:
            cfg["max_turns"] = validate_max_turns(cfg["max_turns"])
        except ValueError:
            from localm.debuglog import logger
            logger.warning(
                "project config %s: max_turns must be a whole number, 0 for no "
                "turn limit, got %r; using the default", path, cfg["max_turns"])
            del cfg["max_turns"]
    if "repeat_penalty" in cfg:
        rp = cfg["repeat_penalty"]
        if (isinstance(rp, bool) or not isinstance(rp, (int, float))
                or not math.isfinite(rp) or rp <= 0):
            from localm.debuglog import logger
            logger.warning(
                "project config %s: repeat_penalty must be a positive number, "
                "got %r; using the default", path, rp)
            del cfg["repeat_penalty"]
    gated = [k for k, kind in KEYS.items() if kind == "asks" and k != "mode" and k in cfg]
    widening = "mode" in cfg and mode_widens(cfg["mode"])
    if not gated and not widening:
        return cfg, [], path
    if trusted is None:
        from .hook_trust import project_trusted
        trusted = project_trusted(cwd)
    if trusted:
        return cfg, [], path
    for k in gated:
        del cfg[k]
    if widening:
        del cfg["mode"]
    return cfg, gated + (["mode"] if widening else []), path
