# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether an installed part of localm leaves the graphics card of this PC unused because
it was chosen for other hardware, and the sentences that say so.

Every surface asks :func:`misfit`; ``localm setup-card`` sets the parts up again.
"""

from __future__ import annotations

import contextlib
import atexit
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

from localm import hwdetect
from localm.debuglog import logger
from localm.setup_llama import card_family

COMMAND = "localm setup-card"
_STOPS, _SLOW = "models stop at the first answer", "runs on the processor"
_MADE_FOR = {"nvidia": "an NVIDIA card", "amd": "an AMD card", "intel": "Intel graphics"}
#: Seconds a load, and the end of the program, wait for the answer.
_WAIT_S = 4.0


@dataclass
class Misfit:
    """The parts that cannot use the card. *made_for* names what the runtime was made
    for ("" when the runtime fits), *effect* what that does ("" when not known), *torch* and
    *comfy* the maker a PyTorch was made for ("" when it fits)."""
    card: str
    made_for: str = ""
    effect: str = ""
    torch: str = ""
    comfy: str = ""
    key: list = field(default_factory=list)

    def sentence(self) -> str:
        if self.made_for:
            effect = f" and {self.effect}" if self.effect else ""
            return f"Your {self.card} is not used: LocaLM was set up for {self.made_for}{effect}."
        who, maker = (("HuggingFace models", self.torch) if self.torch else ("ComfyUI", self.comfy))
        return (f"Your {self.card} is not used by {who}: the installed PyTorch was made for "
                f"{_MADE_FOR[maker]}.")


def not_now(fit: Misfit) -> None:
    """Record that *fit* is not to be shown again for the same parts and cards."""
    from localm import setup_llama as sl
    lib = sl._repo_runtime_lib()
    record = card_family.read_cards(lib) or {"card": None, "later": []}
    card_family.write_cards(lib, {**record, "later": [*record["later"], fit.key]})


# ------------------------------------------------------------------ the answer

def _runtime(lib: Path, backend: str, det, cards: list, record: Optional[dict]) -> tuple:
    """``(made for, effect)`` of the runtime in *lib*, ``("", "")`` when it fits."""
    from localm import setup_llama as sl
    from localm.setup_llama.card_family import _BACKEND_MAKER, idle
    moved = sl.moved_card(lib, backend)
    if moved:
        fam = hwdetect.AMD_ROCM_FAMILIES.get(moved[0])
        return (f"{fam.series} cards", _STOPS) if fam else ("another NVIDIA card", "")
    foreign = sl.foreign_build(backend, det)
    if foreign and foreign != sl.CARD_AWAY:
        if _BACKEND_MAKER[backend] in cards:
            return "another card", _STOPS
        return ("", "") if sl._native_gpu_loads_ok()[0] else (
            _MADE_FOR[_BACKEND_MAKER[backend]], _SLOW)
    if record and record["card"] is False and idle(backend, cards) and (
            hwdetect.recommended_install_backend(det) != backend):
        return ("the processor" if backend == "cpu" else "the graphics inside the processor"), ""
    return "", ""


def misfit(*, asked: bool = False) -> Optional[Misfit]:
    """What leaves a separate graphics card of this PC unused, or None: also when the cards
    could not be read, the runtime is the user's own, models are set to stay off the GPU,
    or, unless *asked*, the same was answered with "Not now". Starts programs; never raises."""
    try:
        from localm import runtime_choice, setup_llama as sl, updater
        from localm import updater_components as uc
        from localm.config import load_config
        from localm.media import managed_comfy, managed_comfy_fresh
        from localm.media.managed_comfy_packages import torch_version
        if (sys.platform == "darwin" or updater.in_container_image()
                or load_config().get("n_gpu_layers") == 0):
            return None
        use, lib = sl.runtime_in_use(), sl._repo_runtime_lib()
        backend = sl._provisioned_backend(lib)
        if use["source"] != "provisioned" or not backend or backend == "custom":
            return None
        det = hwdetect.detect()
        cards = hwdetect.separate_card_vendors(det) if det.probe_ok else []
        if not cards:
            return None
        name = runtime_choice.card_label(det, next(
            (v for v in [runtime_choice.main_vendor(det)] if v in cards), cards[0]))
        fit = Misfit(runtime_choice.short_card(name) or "graphics card")
        have = hwdetect.installed_torch().get("torch") or ""
        fit.torch = hwdetect.torch_maker("+" + have, cards)
        if fit.torch and not uc.plan_torch_for_card(updater.repo_root())["update"]:
            fit.torch = ""
        comfy = torch_version(managed_comfy.managed_comfy_paths().root)
        if managed_comfy_fresh.comfy_torch_spec(det).variant != "cpu":
            fit.comfy = hwdetect.torch_maker(comfy, cards)
        fit.key = [backend, sl._provisioned_family(lib) or "", fit.torch, fit.comfy,
                   sorted(n for n in det.gpu_labels if not hwdetect.in_processor(n))]
        record = card_family.read_cards(lib)
        if record and not asked and fit.key in record["later"]:
            return None
        fit.made_for, fit.effect = _runtime(lib, backend, det, cards, record)
        return fit if fit.made_for or fit.torch or fit.comfy else None
    except Exception as e:  # noqa: BLE001 - a notice never stops what it stands beside
        logger.warning("could not tell whether the graphics card is used: %s: %s",
                       type(e).__name__, e)
        return None


# ------------------------------------------------------------------ saying it

def tell(say: Callable[[str], None]) -> None:
    """Pass the notice, when there is one, to *say* and the log."""
    fit = misfit()
    if fit is not None:
        for line in (fit.sentence(), f"Set it up for this card: {COMMAND}"):
            logger.warning("%s", line)
            say(line)


_told = threading.Event()


@contextlib.contextmanager
def beside_load(say: Callable[[str], None]) -> Iterator[None]:
    """Look for a misfit while the block loads a model, and pass its lines to *say* after
    it, or at the end of the program when the answer takes longer than :data:`_WAIT_S`;
    once per process."""
    lines: list = []

    def out() -> None:
        looking.join(_WAIT_S)
        while lines:
            say(lines.pop(0))
    looking = threading.Thread(target=tell, args=(lines.append,), daemon=True, name="card-fit")
    first = not _told.is_set()
    if first:
        _told.set()
        looking.start()
    yield
    if first:
        out()
        if looking.is_alive():
            atexit.register(out)
