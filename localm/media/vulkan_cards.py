# SPDX-License-Identifier: AGPL-3.0-or-later
"""Show a Vulkan media engine only the chosen card.

ggml's Vulkan part, in stable-diffusion.cpp and in KoboldCpp, takes only the devices
``GGML_VK_VISIBLE_DEVICES`` lists, by their number in Vulkan's own order. The card is found in that
order by its PCI bus (``_vulkan_probe``), not by its number elsewhere."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

from localm.debuglog import logger

VARIABLE = "GGML_VK_VISIBLE_DEVICES"
_PROBE = Path(__file__).with_name("_vulkan_probe.py")
_LIMIT_S = 20.0
_DISCRETE = 2
# VkDriverId: the drivers taken first where two of them show the same card (AMD's and Intel's in
# Mesa, NVIDIA's own), and the translation layer that is taken last.
_FIRST, _LAST = (3, 4, 6), 23


def listed() -> list:
    """The Vulkan devices as ``_vulkan_probe`` prints them, each with the ``bus`` of its Windows
    adapter where the driver gives none; [] when they cannot be read (logged)."""
    try:
        r = subprocess.run([sys.executable, "-I", str(_PROBE)], stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=_LIMIT_S, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise OSError(r.stderr.strip() or f"exit code {r.returncode}")
        found = json.loads(r.stdout)
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as e:
        logger.warning("the Vulkan devices could not be listed: %s", e)
        return []
    if any(d["bus"] is None and d["luid"] for d in found):
        from localm.gpu_usage import _luid_key
        from localm.media.sdcpp import gpureset
        try:
            bus_of = {a.luid: a.bus for a in gpureset.Host().adapters()}
        except OSError as e:
            logger.debug("the Windows adapters could not be listed: %s", e)
            bus_of = {}
        for d in found:
            if d["bus"] is None and d["luid"]:
                d["bus"] = bus_of.get(_luid_key(int(d["luid"][:8], 16), int(d["luid"][8:], 16)))
    return found


def _once(devices: list) -> list:
    """*devices* with one entry for each PCI address: the one of the driver that is taken first."""
    best: dict = {}
    for d in sorted(devices, key=lambda d: (d["driver"] == _LAST, d["driver"] not in _FIRST, d["number"])):
        best.setdefault(("no bus", d["number"]) if d["bus"] is None else
                        (d.get("domain"), d["bus"], d.get("device")), d)
    return sorted(best.values(), key=lambda d: d["number"])


def environment(card) -> Optional[dict]:
    """The variable that shows a Vulkan engine only *card* (``discover.MediaCard``), or None with a
    warning when the card cannot be told apart. Where a bus is not known, or not one card's alone, the card is taken by its
    name when no other has it, or by its place when the cards it was chosen among are in Vulkan's own
    order (``MediaCard.vulkan_order``) and are Vulkan's separate cards, name for name."""
    def named(d) -> str:
        return " ".join(str(d.get("name") or "").split()).casefold()
    found = _once(listed())
    own = next((g for g in card.listed if g.get("index") == card.index), {})
    by_bus = card.bus is not None and not card.shares_bus
    match = [d for d in found if by_bus and d["bus"] == card.bus]
    if not match:
        match = [d for d in found if named(d) == named(own) and not (by_bus and d["bus"] is not None)]
        separate = [d for d in found if d["kind"] == _DISCRETE]
        if (len(match) > 1 and card.vulkan_order
                and list(map(named, separate)) == list(map(named, card.listed))):
            match = [separate[list(card.listed).index(own)]]
    if len(match) != 1:
        logger.warning("GPU %s (%s) could not be told apart among the %d Vulkan devices; the media engine "
                       "takes a card of its own", card.index, own.get("name"), len(found))
        return None
    return {VARIABLE: str(match[0]["number"])}
