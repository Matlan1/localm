# SPDX-License-Identifier: AGPL-3.0-or-later
"""The earlier wordings of a fact: what it said before learning changed it.

They stand as one text in ``meta["earlier"]`` of the record (a JSON list, the newest
first), which every version since the long facts carries along. ``put_on_top`` and
``put_below`` add one, ``adopt`` those of another copy of the record. Facts that "Both are
true" made out of one record have the same ``meta["split"]``."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Iterable, NamedTuple, Optional

from localm.textlang import foreign_language, telling_words

from .record import MemoryRecord, _new_id

EARLIER = "earlier"
SPLIT = "split"
#: Characters ``meta["earlier"]`` has at most: what ``POST /api/memory/back`` takes for one entry.
MAX_CHARS = 2000


class Wording(NamedTuple):
    """One earlier wording: its text, since when it was said (seconds since 1970, 0 when that
    is not known) and its source when it was not learned ("user", "import"), else ""."""

    text: str
    at: float = 0.0
    source: str = ""


#: The articles of each language: they change nothing about what a fact says.
_ARTICLES = {"en": frozenset("the a an".split()),
             "de": frozenset("der die das den dem ein eine einen einem einer".split()),
             "fr": frozenset("le la les un une".split()), "es": frozenset("el los la las un una".split())}
_USER_IN = (("de", re.compile(r"\b(?:be)?nutzer", re.IGNORECASE)), ("fr", re.compile(r"\butilisat", re.IGNORECASE)),
            ("es", re.compile(r"\busuari", re.IGNORECASE)), ("en", re.compile(r"\busers?\b", re.IGNORECASE)))


def language(text: str) -> str:
    """"de", "fr" or "es" when *text* calls the user so or has several small words of that
    language, else "en"."""
    return next((lang for lang, user in _USER_IN if user.search(text)), None) or foreign_language(telling_words(text)) or "en"


#: What stands around a word and does not belong to it.
_AROUND = ".,;:!?\u2026\u3002\uff01\uff1f\"\u201c\u201d\u201e\u00ab\u00bb()[]"


def words_of(text: str, lang: str = "") -> list[str]:
    """The words of *text*, cut at spaces, without the articles of its language (*lang*, default:
    what ``language`` says) and without the
    punctuation around them. Every sign in or at a word counts ("-5", ".5", "C++", "A-", "1/2",
    "Tarek's"), and capital letters do, except for the first word."""
    articles, out = _ARTICLES[lang or language(text)], []
    for word in unicodedata.normalize("NFC", text).split():
        bare = word.strip(_AROUND)
        if bare[:1].isdigit() and word[:1] == ".":
            bare = "." + bare
        if not out and bare != bare.upper():
            bare = bare.lower()
        if bare and bare not in articles:
            out.append(bare)
    return out


def same_words(one: str, other: str) -> bool:
    """Whether two facts have the same words in the same order, whatever the punctuation around
    them and their articles: "lives in Bern" and "lives in Berlin" do not, nor do "C" and "C++"."""
    return words_of(one) == words_of(other)


def earlier(record: MemoryRecord) -> list[Wording]:
    """The earlier wordings of *record*, the newest first. What cannot be read as a list of
    them is given as one wording without a date."""
    raw = record.meta.get(EARLIER)
    if raw is None or raw == "":
        return []
    try:
        out = [Wording(e["text"], float(e.get("at") or 0.0), str(e.get("by") or "")) for e in json.loads(raw)]
        if all(isinstance(w.text, str) and w.text.strip() for w in out):
            return [w if math.isfinite(w.at) else w._replace(at=0.0) for w in out]
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        pass
    return [Wording(raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False))]


def told(record: MemoryRecord) -> list[dict]:
    """The earlier wordings of *record* as the page, the terminal and programs get them."""
    return [{"text": w.text, "at": w.at} for w in earlier(record)]


def _keep(record: MemoryRecord, wordings: Iterable[Wording], text: str) -> bool:
    """Make *wordings*, without those that say *text* or one before them in the same words,
    the earlier ones of *record*. False, with nothing changed, when they do not fit."""
    kept: list[Wording] = []
    for w in wordings:
        if not any(same_words(w.text, other) for other in (text, *(k.text for k in kept))):
            kept.append(w)
    raw = json.dumps([{"text": w.text, **({"at": w.at} if w.at else {}), **({"by": w.source} if w.source else {})}
                      for w in kept], ensure_ascii=False, separators=(",", ":")) if kept else ""
    if len(raw) > MAX_CHARS:
        return False
    record.meta = {k: v for k, v in record.meta.items() if k != EARLIER}
    if raw:
        record.meta[EARLIER] = raw
    return True


def _top(record: MemoryRecord) -> Wording:
    return Wording(record.text, record.created, "" if record.source == "synth" else record.source)


def put_on_top(record: MemoryRecord, text: str, now: float, said: Optional[float] = None) -> bool:
    """Let *record* say *text*, which was said at *said* (default: *now*), and keep what it said
    as its newest earlier wording. False, with nothing changed, when there is no room for that."""
    if not _keep(record, [_top(record), *earlier(record)], text):
        return False
    record.text = text
    record.created = now if said is None else said
    record.updated = record.last_used = now
    return True


def put_below(record: MemoryRecord, text: str, now: float) -> bool:
    """Add *text*, of which nobody knows when it was said, as the last earlier wording of
    *record*. False, with nothing changed, when there is no room for it."""
    if not _keep(record, [*earlier(record), Wording(text)], record.text):
        return False
    record.last_used = now
    return True


def adopt(record: MemoryRecord, other: MemoryRecord) -> bool:
    """Add what *other* says and said before, as far as *record* does not say it, to the
    earlier wordings of *record*. False, with nothing changed, when there is no room."""
    return _keep(record, [*earlier(record), _top(other), *earlier(other)], record.text)


def tidy(record: MemoryRecord) -> None:
    """Leave out an earlier wording that says what *record* says now."""
    if record.meta.get(EARLIER):
        _keep(record, earlier(record), record.text)


def take_out(record: MemoryRecord, text: str, now: float) -> Optional[MemoryRecord]:
    """A fact of its own with the earlier wording *text* of *record*, which loses it. Both get
    the same ``split`` mark. None when *record* has no such wording."""
    wordings = earlier(record)
    one = next((w for w in wordings if w.text == text), None)
    if one is None or not _keep(record, [w for w in wordings if w is not one], record.text):
        return None
    mark = record.meta[SPLIT] = str(record.meta.get(SPLIT) or _new_id())
    return MemoryRecord(text=one.text, kind=record.kind, source=one.source or "synth", importance=record.importance,
                        created=one.at or record.created, updated=now, last_used=now, meta={SPLIT: mark})
