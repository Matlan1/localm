# SPDX-License-Identifier: AGPL-3.0-or-later
"""The first-party plugin catalog: core's ONLY knowledge of plugins it does not
have installed.

localm itself is just a model loader + chat (chat being the preinstalled,
protected plugin #0) + the plugin engine. It knows nothing about the other
features except this small static catalog, which lets it:

  1. Tell a surface which chat commands each first-party plugin provides, so
     the chat composer can say "/remember needs the memory plugin" for a plugin
     that is off. The hint can be turned off (config: suggest_plugins=False).
  2. Resolve WHERE to install a first-party plugin from: the bundled store on
     disk. A plugin missing from the store has no source today; install raises
     NotImplementedError when the entry carries a repo URL and KeyError otherwise.
  3. List what is available to install (the catalog minus what is installed).

This module holds NO plugin code and imports nothing heavy; it is just data.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

from localm.debuglog import logger

# Base for first-party plugin repos; blank, so a first-party plugin is always
# sourced from the bundled store. A set repo URL is not fetched.
GITHUB_BASE = ""


@dataclass(frozen=True)
class CatalogEntry:
    name: str
    description: str = ""
    commands: tuple = ()          # chat composer commands (and aliases) it provides
    extra: str = ""               # pip extra carrying its heavy dependencies
    github: str = ""              # explicit repo URL (else derived from GITHUB_BASE)
    preinstalled: bool = False    # installed out of the box (chat)
    protected: bool = False       # cannot be uninstalled or disabled (chat)
    offered: bool = True          # listed as available to install; False keeps
                                  # it out of every listing while an explicit
                                  # `localm plugin install <name>` still works
    opt_in: bool = False          # never part of "install everything"
    needs_nvidia: bool = False    # runs only on x86-64 Windows or Linux with an NVIDIA GPU
    needs_driver: str = ""        # oldest NVIDIA driver version it runs with
    needs_capability: tuple = ()  # oldest NVIDIA compute capability it has code for

    def source_url(self) -> str:
        """Repo to fetch from when the plugin is missing from the bundled store."""
        if self.github:
            return self.github
        if GITHUB_BASE:
            return f"{GITHUB_BASE.rstrip('/')}/localm-plugin-{self.name}"
        return ""


# What installing the exllama plugin's packages fetches and occupies on this system.
_EXLLAMA_SIZE = "2.2 GB, 3.4 GB on disk" if sys.platform == "win32" else "3.1 GB, 5.6 GB on disk"

# The bundled first-party catalog. Order is display order.
CATALOG: tuple = (
    CatalogEntry("chat", "Chat with your local model",
                 preinstalled=True, protected=True),
    CatalogEntry("coder", "Offline AI coding agent"),
    CatalogEntry("browser", "An automated web browser the model can drive",
                 extra="browser"),
    CatalogEntry("image", "Image generation (built in, or ComfyUI)",
                 commands=("generate-image", "imagine")),
    CatalogEntry("music", "Music generation (ACE-Step, native or through ComfyUI)",
                 commands=("generate-music", "music")),
    CatalogEntry("video", "Short-video generation (built in, or ComfyUI)",
                 commands=("generate-video", "video")),
    CatalogEntry("rag", "Document collections for retrieval-augmented chat"),
    CatalogEntry("web", "Web search and page fetch for chat",
                 commands=("web",)),
    CatalogEntry("memory", "Remember durable facts about you across chats",
                 commands=("remember", "memory")),
    CatalogEntry("voice", "Speech-to-text for the chat mic button",
                 extra="voice"),
    CatalogEntry("tts", "Text-to-speech (neural voices) for reading replies aloud"),
    CatalogEntry("mcp", "Expose your local models to MCP clients"),
    CatalogEntry("jobs", "Scheduled recurring tasks"),
    CatalogEntry("exllama", "Run EXL2 and EXL3 models with ExLlama (NVIDIA GPU, Windows or Linux x86-64). "
                 f"Downloads its own PyTorch: {_EXLLAMA_SIZE}",
                 opt_in=True, needs_nvidia=True, needs_driver="580", needs_capability=(7, 5)),
)

_BY_NAME = {e.name: e for e in CATALOG}
_BY_COMMAND = {cmd: e for e in CATALOG for cmd in e.commands}


def get(name: str) -> CatalogEntry | None:
    return _BY_NAME.get(name)


def for_command(command: str) -> CatalogEntry | None:
    """The first-party plugin that provides the chat command *command*, if any."""
    return _BY_COMMAND.get(command)


def commands() -> dict:
    """Map of chat command -> providing plugin name, across the whole catalog.
    Lets the chat composer recognise a command that belongs to a known but
    inactive plugin instead of treating it as unknown."""
    return {cmd: e.name for cmd, e in _BY_COMMAND.items()}


def names() -> tuple:
    return tuple(_BY_NAME)


@lru_cache(maxsize=1)
def _machine() -> tuple:
    """``(card, sentence)`` of this machine, probed once per process; hwdetect never raises. *card* is
    ``(driver version, compute capability of the newest card)`` of an NVIDIA GPU on an x86-64 Windows
    or Linux new enough for the engines, "" and () for what was not read, None on every other machine.
    *sentence* tells of an NVIDIA card there that has no working driver, "" without one."""
    from localm import hwdetect
    if (hwdetect.platform_key() not in ("win32", "linux") or hwdetect.machine_arch() != "x64"
            or hwdetect.system_too_old()):
        return None, ""
    found = hwdetect.detect()
    if "nvidia" in found.vendors:
        return (hwdetect.nvidia_driver_version(), max(found.cuda_caps, default=())), ""
    if "nvidia" in found.driverless:
        return None, hwdetect.driver_missing(replace(found, driverless=["nvidia"]))
    return None, ""


def _card() -> Optional[tuple]:
    """The NVIDIA card of :func:`_machine`, or None."""
    return _machine()[0]


def _nvidia_pc() -> bool:
    """Whether :func:`_card` found one."""
    return _card() is not None


# Held across the hardware check, which is bounded by hwdetect's subprocess
# timeout. Taken only on worker threads, and no other lock is taken under it.
_hardware_check_lock = threading.Lock()
_hardware_checked = False


def check_hardware() -> None:
    """Run the hardware check :func:`offered` depends on and cache its answer.
    The first call of a process asks the system for its display adapters (``lspci``,
    PowerShell), for up to 8 s each, so call this off the event loop. Concurrent callers
    wait for one check. Never raises."""
    global _hardware_checked
    with _hardware_check_lock:
        _nvidia_pc()
        _hardware_checked = True


async def check_hardware_off_loop() -> None:
    """:func:`check_hardware` on a worker thread, unless it has already run.
    Afterwards :func:`offered` starts no process and can run on the event loop."""
    if not _hardware_checked:
        import asyncio
        await asyncio.to_thread(check_hardware)


def card_obstacle(entry: CatalogEntry) -> str:
    """The sentence for a machine whose NVIDIA driver or newest card is older than *entry*
    needs, "" for every other machine and for what was not read."""
    found = _card()
    if found is None:
        return ""
    from localm import cuda_fit
    driver, capability = found
    if entry.needs_driver and driver and not cuda_fit.ver_at_least(cuda_fit.ver(driver),
                                                                   cuda_fit.ver(entry.needs_driver)):
        return (f"The ExLlama plugin needs NVIDIA driver {entry.needs_driver} or newer. "
                f"This PC has {driver}.")
    if entry.needs_capability and capability and capability < entry.needs_capability:
        logger.debug("%s: the newest card has compute capability %s, older than %s",
                     entry.name, ".".join(map(str, capability)), ".".join(map(str, entry.needs_capability)))
        return ("The ExLlama plugin needs an NVIDIA card from the GTX 16 or RTX 20 series or "
                "newer. The card in this PC is older.")
    return ""


def runnable_here(entry: CatalogEntry) -> bool:
    """False when *entry* needs hardware, a platform or a driver this machine lacks."""
    return not entry.needs_nvidia or (_nvidia_pc() and not card_obstacle(entry))


def not_runnable_reason(entry: CatalogEntry) -> str:
    """Why *entry* cannot run on this machine, or "" when it can."""
    if runnable_here(entry):
        return ""
    from localm import hwdetect
    if hwdetect.system_too_old():
        return hwdetect.system_too_old()
    if hwdetect.platform_key() in ("win32", "linux") and hwdetect.machine_arch() != "x64":
        return "needs an x86-64 computer, which this one is not"
    if _nvidia_pc():
        return card_obstacle(entry)
    return _machine()[1] or "needs Windows or Linux with an NVIDIA GPU, which this machine does not have"


def offered_entry(entry: CatalogEntry) -> bool:
    """Whether *entry* is offered by setup on this machine: offered, and able
    to run here."""
    return entry.offered and runnable_here(entry)


def listed(name: str) -> bool:
    """Whether *name* is listed as available to install: False only for a
    catalog entry that is not offered. An entry that cannot run on this
    machine is listed, with :func:`not_runnable_reason` saying why."""
    entry = _BY_NAME.get(name)
    return entry is None or entry.offered


def offered(name: str) -> bool:
    """False for a catalog entry that is not offered or cannot run on this
    machine; True for every other name, including one the catalog does not
    list."""
    entry = _BY_NAME.get(name)
    return entry is None or offered_entry(entry)


def preinstalled() -> tuple:
    """Plugins that ship installed out of the box (chat)."""
    return tuple(e.name for e in CATALOG if e.preinstalled)


def protected() -> frozenset:
    """Plugins that cannot be uninstalled or disabled (chat)."""
    return frozenset(e.name for e in CATALOG if e.protected)
