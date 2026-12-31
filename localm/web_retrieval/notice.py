# SPDX-License-Identifier: AGPL-3.0-or-later
"""``SearchNotice``: who answered a search, and who else got its words."""

from __future__ import annotations

from dataclasses import dataclass, field

from .services import (
    BAD_KEY,
    BUSY,
    DENIED,
    NO_KEY,
    NO_PAGE,
    NOTHING,
    REFUSED,
    SILENT,
    UNREACHABLE,
    USED_UP,
    WIKIPEDIA,
    label,
)

#: Reasons that pass by themselves.
_PASSING = frozenset({BUSY, SILENT, REFUSED})

NO_CHOICE_TEXT = (
    "Only Wikipedia was searched, because no search service is switched on. "
    "The owner can switch them on: localm config web_search_services no-account (your "
    "search words then go to Parallel, Keenable, Exa and You.com, which keep "
    "them and may use them to train AI; Keenable is for personal use only).")


def _names(ids: list[str]) -> str:
    names = [label(i) for i in ids]
    return names[0] if len(names) == 1 else (
        ", ".join(names[:-1]) + " and " + names[-1])


@dataclass
class SearchNotice:
    """``chosen`` is False while no choice of services was made; ``services``
    are the ids switched on, in order, Wikipedia aside (``wikipedia``).
    ``answered`` is the id of the service whose results were used, or "".
    ``asked`` holds one entry per service that gave none: its id, the reason
    (``services.REASONS``) and whether it got the search words. ``way_out`` is
    the sentence about a proxy that kept every service out of reach, or "".

    Every value is an id, a reason or a flag of localm's own; no text from a
    service is in it."""

    chosen: bool = False
    services: list[str] = field(default_factory=list)
    wikipedia: bool = True
    answered: str = ""
    asked: list[dict] = field(default_factory=list)
    way_out: str = ""

    def add(self, service_id: str, reason: str, *, got_words: bool) -> None:
        self.asked.append({"service": service_id, "label": label(service_id),
                           "reason": reason, "got_words": got_words})

    def _with(self, *reasons: str) -> list[str]:
        return [a["service"] for a in self.asked if a["reason"] in reasons]

    @property
    def only_wikipedia(self) -> bool:
        """True when Wikipedia alone gave the results."""
        return self.answered == WIKIPEDIA

    @property
    def only_finders(self) -> bool:
        """True when every service switched on was left out because it only
        finds pages, and Wikipedia is off."""
        left_out = [a["service"] for a in self.asked
                    if a["reason"] == NO_PAGE and not a["got_words"]]
        return bool(left_out) and not self.wikipedia and \
            set(left_out) == set(self.services)

    def _outcome(self) -> str:
        reasons = {a["reason"] for a in self.asked if a["service"] != WIKIPEDIA}
        if self.only_finders:
            return (f"{_names(self.services)} only finds pages, and no page is "
                    "read here. Switch on another service.")
        if self.answered and not self.only_wikipedia:
            return f"Answered by {label(self.answered)}."
        if self.only_wikipedia:
            if not self.chosen:
                return NO_CHOICE_TEXT
            if reasons & _PASSING:
                return ("The search services are busy right now, so only "
                        "Wikipedia was searched. Try again in a few minutes.")
            if reasons and reasons <= {UNREACHABLE}:
                return ("LocaLM could not reach the search services, so only "
                        "Wikipedia was searched.")
            if NOTHING in reasons:
                return ("The search services found nothing, so Wikipedia was "
                        "searched.")
            if not reasons:
                return "Only Wikipedia was searched, as you chose."
            return ("The results come from Wikipedia only."
                    if any(a["got_words"] for a in self.asked)
                    else "Only Wikipedia was searched.")
        every = {a["reason"] for a in self.asked}
        if every and every <= {UNREACHABLE}:
            return " ".join(filter(None, ["LocaLM could not reach the internet.", self.way_out]))
        if every and every <= {NOTHING}:
            return ("The search services found nothing." if self.services
                    else "Wikipedia found nothing.")
        if not self.services and every & _PASSING:
            if any(a["reason"] == BUSY and not a["got_words"] for a in self.asked):
                return ("Wikipedia is busy because of other searches of this "
                        "LocaLM. Try again in a moment.")
            return "Wikipedia is busy right now. Try again in a moment."
        if every & _PASSING:
            return ("The search services are busy right now. Try again in a few "
                    "minutes.")
        return "No search service gave a result."

    def text(self) -> str:
        """The notice as English sentences."""
        out = [self._outcome()]
        for ids, sentence in (
                (self._with(BAD_KEY), "{} does not accept your key any more."),
                (self._with(USED_UP), "Your free searches at {} are used up."),
                (self._with(NO_KEY), "{} needs a key first."),
                (self._with(DENIED), "Your network settings do not allow {}.")):
            out += [sentence.format(label(i)) for i in ids]
        for entry in self.asked:
            if entry["reason"] == NO_PAGE and not self.only_finders:
                out.append(f"LocaLM could not read the pages {entry['label']} found."
                           if entry["got_words"] else
                           f"{entry['label']} only finds pages and does not "
                           "answer here.")
        got = [a for a in self.asked if a["got_words"] and a["service"] != WIKIPEDIA]
        busy = [a["service"] for a in got if a["reason"] == BUSY]
        others = [a["service"] for a in got if a["reason"] != BUSY]
        if self.answered and not self.only_wikipedia:
            for ids, one, many in ((busy, "was busy", "were busy"),
                                   (others, "gave no result", "gave no result")):
                if ids:
                    out.append(f"{_names(ids)} {one}; it got your search words too."
                               if len(ids) == 1 else
                               f"{_names(ids)} {many}; they got your search words too.")
        elif got:
            out.append(f"{_names([a['service'] for a in got])} got your search "
                       "words.")
        return " ".join(out)

    def to_dict(self) -> dict:
        return {"chosen": self.chosen, "services": list(self.services),
                "wikipedia": self.wikipedia, "answered": self.answered,
                "answered_label": label(self.answered) if self.answered else "",
                "only_wikipedia": self.only_wikipedia,
                "asked": [dict(a) for a in self.asked], "way_out": self.way_out,
                "text": self.text()}
