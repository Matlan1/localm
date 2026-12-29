# SPDX-License-Identifier: AGPL-3.0-or-later
"""Callback types taken by ``Collection``'s indexing and search methods, and the
small names every module of the store shares."""

from __future__ import annotations

from typing import Callable, Optional


ClassifyFn = Callable[[str], Optional[str]]


DescribeImageFn = Callable[[bytes, str], Optional[str]]


TranscribeAudioFn = Callable[[bytes, str], str]


EmbedFn = Callable[[list[str]], list[list[float]]]


RerankFn = Callable[[str, list[str]], list[float]]


# Called with a human-readable message as the sole positional argument. A call
# site with an exact numerator/denominator additionally passes phase/done/total/
# unit as keywords; any sink such a site can reach must accept and ignore them
# (**_). An empty message carries only those keywords: a sink shows no line for it.
ProgressFn = Callable[..., None]


class EmbedTextRefused(RuntimeError):
    """Raised by an ``EmbedFn`` when the embedding model cannot take one of the
    texts. Other texts are unaffected."""


class EmbeddingLossRefused(ValueError):
    """A forced re-index would have removed the embeddings of a document it
    could not re-embed. Nothing was saved: the collection is as it was."""


def count_noun(n: int, noun: str) -> str:
    """``"1 chunk"`` / ``"2 chunks"``: the count with the noun in the right number."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def left_out_sentence(n: int) -> str:
    """The line that says *n* files looking like key files were left out."""
    return (f"{count_noun(n, 'file')} that {'looks' if n == 1 else 'look'} like keys, "
            f"passwords or certificates {'was' if n == 1 else 'were'} left out")


def removed_sentence(n: int) -> str:
    """The line that says *n* documents removed before stay out of their folder."""
    return (f"{count_noun(n, 'file')} removed from this collection earlier "
            f"{'stays' if n == 1 else 'stay'} out")


def kept_for_owner_sentence(n: int) -> str:
    """The line that says indexed files were not read again because the run was not
    the owner's, without their number *n*; empty for none."""
    return ("Files with keys, passwords or certificates were not read again: only "
            "the owner's own re-sync does that" if n else "")


def not_indexed_summary(items: list, limit: int = 8) -> list[str]:
    """One line per reason among *items* (``{"path", "reason"}`` entries of an
    indexing result's ``not_indexed``), most frequent first: ``"200 binary or
    unsupported format (.opus)"``. At most *limit* lines; the rest are folded
    into a last ``"N more for other reasons"`` line. Empty for no items."""
    counts: dict[str, int] = {}
    for item in items:
        reason = str(item.get("reason") or "no text to index")
        counts[reason] = counts.get(reason, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    lines = [f"{n} {reason}" for reason, n in ranked[:limit]]
    rest = sum(n for _reason, n in ranked[limit:])
    if rest:
        lines.append(f"{rest} more for other reasons")
    return lines
