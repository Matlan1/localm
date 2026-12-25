# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether an installed part of localm leaves the graphics card of this PC unused because
it was chosen for other hardware, and the sentences that say so.

Every surface asks :func:`misfit`; ``localm setup-card`` sets the parts up again.
"""

from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from localm import hwdetect, runtime_choice
from localm.debuglog import logger
from localm.setup_llama import card_family, cuda

COMMAND = "localm setup-card"
_STOPS, _SLOW = "models stop at the first answer", "runs on the processor"
#: What :class:`Misfit` names as ``made_for`` when a card with Vulkan can have CUDA now.
VULKAN = "Vulkan"
MADE_FOR = {"nvidia": "an NVIDIA card", "amd": "an AMD card", "intel": "Intel graphics",
            "other nvidia": "another NVIDIA card"}
#: Seconds the end of a command waits for :data:`_trying`.
_WAIT_S = 10.0
#: Set once the installed runtime is tried, which takes seconds.
_trying = threading.Event()


@dataclass
class Misfit:
    """The parts that cannot use the card. *made_for* names what the runtime was made
    for ("" when the runtime fits), *effect* what that does ("" when not known), *backend*
    the one for the card, *torch* and *comfy* the maker a PyTorch was made for that setup
    would replace ("" for none), *driver* the sentence about a card without its driver when
    that is all there is to say: no setup helps then."""
    card: str
    made_for: str = ""
    effect: str = ""
    backend: str = ""
    torch: str = ""
    comfy: str = ""
    key: list = field(default_factory=list)
    driver: str = ""

    def sentence(self) -> str:
        if self.driver:
            return self.driver
        if self.made_for == VULKAN:
            return (f"LocaLM can now use your {self.card} with CUDA. It then usually reads long texts "
                    "and conversations faster and writes answers at about the same speed. Until now "
                    "the card ran with Vulkan.")
        if self.made_for:
            effect = f" and {self.effect}" if self.effect else ""
            return f"Your {self.card} is not used: LocaLM was set up for {self.made_for}{effect}."
        who, maker = (("HuggingFace models", self.torch) if self.torch else ("ComfyUI", self.comfy))
        return (f"Your {self.card} is not used by {who}: the installed PyTorch was made for "
                f"{MADE_FOR.get(maker, maker)}.")


def not_now(fit: Misfit) -> None:
    """Record that *fit* is not to be shown again for the same parts and cards."""
    from localm import setup_llama as sl
    lib = sl._repo_runtime_lib()
    record = card_family.read_cards(lib)
    card_family.write_cards(lib, {**record, "later": [*record["later"], fit.key]})


def is_later(fit: Misfit) -> bool:
    """Whether :func:`not_now` was called for *fit*."""
    from localm import setup_llama as sl
    return fit.key in card_family.read_cards(sl._repo_runtime_lib())["later"]


# ------------------------------------------------------------------ the answer

def _name(det, maker: str, family: str = "") -> str:
    """The short name of *maker*'s card, of the AMD *family* when given; "graphics card"
    when it has no name or several could be meant."""
    labels = [n for n in det.gpu_labels if hwdetect.label_vendor(n) == maker]
    if maker in hwdetect.separate_card_vendors(det):
        labels = [n for n in labels if not hwdetect.in_processor(n)]
    if family:
        labels = [n for n in labels if hwdetect.amd_gfx_family(n.lower()) == family] or labels
    return runtime_choice.short_card(labels[0]) if len(set(labels)) == 1 else "graphics card"


def _runtime(lib: Path, backend: str, det, cards: list, record: dict, key: list) -> tuple:
    """``(card, made for, effect, backend)`` of the runtime in *lib* as in :class:`Misfit`,
    made for "" when it fits. That a runtime made for another maker finds no device is
    recorded with *key* and not tried again."""
    from localm import setup_llama as sl
    maker = card_family._BACKEND_MAKER.get(backend, "")
    main = runtime_choice.main_vendor(det)
    card = _name(det, main if main in cards else cards[0])
    best = hwdetect.recommended_install_backend(det)
    fits = card, "", "", backend
    foreign = sl.foreign_build(backend, det).replace(sl.CARD_AWAY, "")
    other = sl.replacement_backend(backend) or foreign
    moved = sl.moved_card(lib, backend) if maker in cards and not other else None
    if moved:
        fam = hwdetect.AMD_ROCM_FAMILIES.get(moved[0])
        return ((_name(det, maker, moved[1]), f"{fam.series} cards", _STOPS, backend) if fam
                else (_name(det, maker), "another NVIDIA card", "", backend))
    if maker in cards and other:
        same = card_family._BACKEND_MAKER.get(other) == maker
        return _name(det, maker) if same else card, "another card", _STOPS, other
    if foreign:
        if card_family.lacks_kernels(backend, det):
            return card, MADE_FOR[maker], _STOPS, foreign
        if record["idle"] != key:
            _trying.set()
            if sl._native_gpu_loads_ok()[0]:
                return fits
            card_family.write_cards(lib, {**record, "idle": key})
        return card, MADE_FOR[maker], _SLOW, foreign
    if backend == "vulkan" and best == "cuda" and cards == ["nvidia"] and (
            record["waits"] or not record["table"]):
        new = {_name(det, "nvidia")} if record["waits"] else set(cuda.new_to_cuda(sl.nvidia_preflight()))
        if new:
            return runtime_choice.short_card(new.pop()) if len(new) == 1 else "graphics card", VULKAN, "", best
    had = record["cards"]
    if had is None or best == backend or not card_family.idle(backend, cards):
        return fits
    if maker and maker in had:
        return card, MADE_FOR[maker], "", best
    return fits if had else (card, "the processor" if backend == "cpu" else
                             "the graphics inside the processor", "", best)


def _lacks_code(torch: str) -> bool:
    """Whether *torch* ("cu126") is a CUDA build without code for the NVIDIA cards of this PC."""
    line = re.fullmatch(r"cu(\d+)", torch)
    wanted = hwdetect._CUDA_BLACKWELL_FIRST_LINE * hwdetect._cuda_is_blackwell()
    return bool(line) and hwdetect.cuda_line_unfit(int(line[1]), wanted)


def _other_amd_cards(torch: str, site, det) -> str:
    """The cards ("RX 9000 cards") AMD's PyTorch *torch* ("rocm7.13.0") in *site* was built
    for when they are of another family than the AMD card of *det*, else ""."""
    built = hwdetect.amd_torch_built_for(site) if site and torch.startswith("rocm") else ""
    wanted = hwdetect.amd_torch_family(det) if built else ""
    return f"{hwdetect.AMD_ROCM_FAMILIES[built].series} cards" if wanted and built != wanted else ""


def misfit(*, asked: bool = False) -> Optional[Misfit]:
    """What leaves a separate graphics card of this PC unused, or stops models on AMD
    graphics inside the processor. None when all is well, and when the cards could not be
    read, models are set to stay off the GPU, or, unless *asked*, the same was answered with
    "Not now". A runtime of the user's own is not judged. Starts programs; never raises."""
    try:
        from localm import setup_llama as sl, updater
        from localm import updater_components as uc
        from localm.config import load_config
        from localm.media import managed_comfy, managed_comfy_packages
        if (sys.platform == "darwin" or updater.in_container_image()
                or load_config().get("n_gpu_layers") == 0):
            return None
        source, lib = sl.runtime_in_use()["source"], sl._repo_runtime_lib()
        backend = sl._provisioned_backend(lib)
        if source is not None and (source != "provisioned" or backend == "custom"):
            backend = "own"
        if source is None or not backend:
            return None
        det = hwdetect.detect()
        record, bare = card_family.read_cards(lib), ["driver", det.driver_restart, *det.driverless_chips]
        driver = Misfit("graphics card", key=bare, driver=hwdetect.driver_missing(det)) if (
            hwdetect.waits_for_driver(det) and (asked or bare not in record["later"])) else None
        cards = hwdetect.separate_card_vendors(det) if det.probe_ok else []
        inside = not cards and backend in ("amd-rocm", "hip") and det.probe_ok and (
            "amd" in hwdetect.named_vendors(det))
        if not cards and not inside:
            return driver
        torch = comfy = ""
        if not inside:
            version = "" if backend == "own" else hwdetect.installed_torch().get("torch") or ""
            torch = hwdetect.torch_maker("+" + version, cards) or (
                "other nvidia" if "nvidia" in cards and _lacks_code(version) else "") or _other_amd_cards(
                version, uc.site_packages(updater.repo_root() / ".venv"), det)
            root = managed_comfy.managed_comfy_paths().root
            site = uc.site_packages(root / "venv")
            family = site and _other_amd_cards(
                managed_comfy_packages._torch(uc.dists(site)).partition("+")[2], site, det)
            comfy = managed_comfy_packages.torch_of_another_maker(root, det) or (
                family if family and managed_comfy_packages.torch_to_set_up(root, det, any_maker=False) else "")
        names = [n for n in det.gpu_labels if inside or not hwdetect.in_processor(n)]
        key = [backend, sl._provisioned_family(lib) or "", torch, comfy, sorted(names)]
        if not asked and key in record["later"]:
            return driver
        card, made_for, effect, coming = _runtime(
            lib, backend, det, ["amd"] if inside else cards, record, key)
        if torch:
            plan = uc.plan_torch_for_card(updater.repo_root(), coming)
            if not plan["update"] or hwdetect.torch_maker(f"+{plan['wanted']}", []) not in cards:
                torch = ""
        if made_for == VULKAN and (torch or comfy):
            made_for, coming = "", backend   # what does not run is told first, this offer after it
        fit = Misfit(card, made_for, effect, coming, torch, comfy, key)
        return fit if made_for or torch or comfy else driver
    except Exception as e:  # noqa: BLE001 - a notice never stops what it stands beside
        logger.warning("could not tell whether the graphics card is used: %s: %s",
                       type(e).__name__, e)
        return None


# ------------------------------------------------------------------ saying it

def notice() -> list:
    """The lines about an unused card, also written to the log; [] when all is well."""
    fit = misfit()
    lines = [fit.sentence(), f"To hear no more about it: {COMMAND} --later" if fit.driver else
             f"Set it up for this card: {COMMAND}"] if fit else []
    for line in lines:
        logger.info("%s", line)
    return lines


class Look:
    """A look for a misfit while a terminal command runs, and for what *more* return. Its
    lines go to *say* when :meth:`say_found` or :meth:`end` is called."""

    def __init__(self, say: Callable[[str], None], *more: Callable[[], list]) -> None:
        self._say, self._lines = say, []
        self._thread = threading.Thread(
            target=lambda: [self._lines.extend(lines()) for lines in (notice, *more)],
            daemon=True, name="card-fit")
        self._thread.start()

    def say_found(self) -> None:
        """Say what was found up to now. Never waits."""
        while self._lines:
            self._say(self._lines.pop(0))

    def end(self) -> None:
        """Say what was found; waits, up to :data:`_WAIT_S`, only while a runtime made for
        another maker's card is being tried."""
        if _trying.is_set():
            self._thread.join(_WAIT_S)
        self.say_found()


_look: Optional[Look] = None


def look(say: Callable[[str], None], *more: Callable[[], list]) -> Callable[[], None]:
    """Start the :class:`Look` of this command; returns its :meth:`Look.end`."""
    global _look
    _look = Look(say, *more)
    return _look.end


def say_found() -> None:
    """:meth:`Look.say_found` of this command, when it has a look."""
    if _look is not None:
        _look.say_found()
