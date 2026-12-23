# SPDX-License-Identifier: AGPL-3.0-or-later
"""The reranker behind ``Collection.query(rerank_fn=...)``: scores retrieved
chunks against the query with a registered reranker GGUF, as configured by
``rag_rerank``, ``rag_rerank_model`` and ``rag_rerank_candidates``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple, Optional

from localm.debuglog import logger as _log

from ._store.indexing import _sha256_file
from ._store.search import DEFAULT_RERANK_CANDIDATES
from ._store.types import RerankFn

_WARNED_MIN_SCORES: set[str] = set()

MIN_CANDIDATES = 5
MAX_CANDIDATES = 100


class RerankPlan(NamedTuple):
    """What a Knowledge query does about reranking.

    *fn* is the rerank function, or None when the query is not reranked;
    *candidates* is how many hits the reranker sees; *model* is the reranker's
    registered name when *fn* is set; *note* says why a wanted rerank cannot run
    (None when reranking is off or simply not installed); *min_score* is the
    reranker score a hit needs to count as relevant under
    ``relevant_only``: the ``rag_rerank_min_score`` setting, else the measured
    value for the reranker file, else None and the relevance floor stays the
    gate; *lean_score* is the measured score at which that reranker file leans
    toward relevant, which ``Collection.query`` accepts below *min_score* when
    the cosine and keyword signals agree (None for an unmeasured file or when
    ``rag_rerank_min_score`` sets another minimum)."""
    fn: Optional[RerankFn]
    candidates: int
    model: Optional[str]
    note: Optional[str]
    min_score: Optional[float] = None
    lean_score: Optional[float] = None

    def query_kwargs(self) -> dict:
        """The ``Collection.query`` keyword arguments that carry out this plan."""
        return {"rerank_fn": self.fn, "rerank_candidates": self.candidates,
                "rerank_min_score": self.min_score,
                "rerank_lean_score": self.lean_score}


#: Minimum relevant score by the sha256 of the measured reranker file:
#: bge-reranker-v2-m3-Q8_0.gguf from gpustack/bge-reranker-v2-m3-GGUF (an
#: unbounded logit) and qwen3-reranker-0.6b-q8_0.gguf from
#: ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF (the probability of "yes"). Scores
#: are only comparable within one model.
CALIBRATED_MIN_SCORES: dict[str, float] = {
    "a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3": -1.5,
    "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48": 0.5,
}

#: The size in bytes of each measured reranker file: a registered file with no
#: recorded sha256 is hashed only when its size is one of these.
CALIBRATED_FILE_SIZES: frozenset[int] = frozenset({635676416, 639153184})

#: The lower score, by the same sha256 and on the same scale, at which each
#: measured reranker file leans toward relevant: ``RerankPlan.lean_score``.
CALIBRATED_LEAN_SCORES: dict[str, float] = {
    "a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3": -2.5,
    "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48": 0.05,
}


def calibrated_min_score(name: str) -> Optional[float]:
    """The minimum relevant score for the registered reranker *name*, or None
    when its registered file is not one of the measured files in
    ``CALIBRATED_MIN_SCORES`` (matched by sha256, whatever it is named)."""
    return CALIBRATED_MIN_SCORES.get(_registered_sha256(name))


def calibrated_lean_score(name: str) -> Optional[float]:
    """The ``CALIBRATED_LEAN_SCORES`` entry for the registered reranker *name*,
    matched like ``calibrated_min_score``."""
    return CALIBRATED_LEAN_SCORES.get(_registered_sha256(name))


def _registered_sha256(name: str) -> str:
    """The sha256 the registry records for *name*, else the one computed by
    ``_hash_measured_size``, else ""."""
    from localm.config import load_registry
    entry = load_registry().get(name)
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("sha256") or "").lower() or _hash_measured_size(name, entry)


def _hash_measured_size(name: str, entry: dict) -> str:
    """For a registered *name* with no recorded sha256 whose file is exactly as
    large as a measured reranker file: hash that file, record the digest in the
    registry and return it. "" for any other size, or when the file cannot be
    read (logged at DEBUG)."""
    from localm.config import update_registry
    path = entry.get("path")
    if not isinstance(path, str) or not path:
        return ""
    try:
        if Path(path).stat().st_size not in CALIBRATED_FILE_SIZES:
            return ""
        digest = _sha256_file(Path(path))
    except OSError as e:
        _log.debug("could not hash reranker %r: %s", name, e)
        return ""

    def _record(reg: dict) -> None:
        current = reg.get(name)
        if (isinstance(current, dict) and current.get("path") == path
                and not current.get("sha256")):
            current["sha256"] = digest

    try:
        update_registry(_record)
    except OSError as e:
        _log.debug("could not record the sha256 of reranker %r: %s", name, e)
    return digest


def configured_min_score(cfg: dict, calibrated: Optional[float]) -> Optional[float]:
    """``rag_rerank_min_score`` from *cfg* when it is a finite number, else
    *calibrated*. A value that is set but unusable is logged and ignored."""
    raw = cfg.get("rag_rerank_min_score")
    if raw is None or raw == "":
        return calibrated
    if not isinstance(raw, bool):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = math.nan
        if math.isfinite(value):
            return value
    if repr(raw) not in _WARNED_MIN_SCORES:
        _WARNED_MIN_SCORES.add(repr(raw))
        _log.warning("Ignoring rag_rerank_min_score=%r: not a finite number", raw)
    return calibrated


def make_rerank_fn(model: Optional[str] = None) -> tuple[str, RerankFn]:
    """``(registered name, rerank function)`` for the reranker *model* (the only
    registered reranker when *model* is empty).

    Raises ``localm.inference.reranker.RerankerModelError`` when no usable
    reranker is registered. The returned function scores a query against each
    text (higher is more relevant) and raises when the model cannot load or
    score, which ``Collection.query`` reports as a degrade."""
    from localm.inference import reranker
    name, path = reranker.resolve_reranker(model)

    def rerank_fn(query: str, texts: list[str]) -> list[float]:
        outcome = reranker.rerank(path, query, texts)
        return [float(item["scores"][0]) for item in outcome.scored]

    return name, rerank_fn


def configured_candidates(cfg: dict) -> int:
    """``rag_rerank_candidates`` from *cfg*, clamped to the supported range."""
    try:
        n = int(cfg.get("rag_rerank_candidates", DEFAULT_RERANK_CANDIDATES))
    except (TypeError, ValueError):
        n = DEFAULT_RERANK_CANDIDATES
    return max(MIN_CANDIDATES, min(MAX_CANDIDATES, n))


def rerank_plan(cfg: Optional[dict] = None, *,
                enabled: Optional[bool] = None) -> RerankPlan:
    """The reranking a Knowledge query should do under *cfg* (default: the live
    config). *enabled* overrides ``rag_rerank`` for one query.

    Never raises: a configured reranker that cannot be resolved yields a plan
    with no function and the reason in ``note``; no reranker installed yields
    a plan with no function and no note."""
    if cfg is None:
        from localm.config import load_config
        cfg = load_config()
    candidates = configured_candidates(cfg)
    wanted = bool(cfg.get("rag_rerank", True)) if enabled is None else enabled
    if not wanted:
        return RerankPlan(None, candidates, None, None)
    from localm.inference import reranker
    model = str(cfg.get("rag_rerank_model") or "").strip()
    if not model:
        installed = reranker.registered_rerankers()
        if not installed:
            return RerankPlan(None, candidates, None, None)
        if len(installed) > 1:
            return RerankPlan(None, candidates, None,
                              f"several rerankers are installed ({', '.join(installed)}); "
                              "choose one on the Knowledge page or set rag_rerank_model")
    try:
        name, fn = make_rerank_fn(model)
    except reranker.RerankerModelError as e:
        return RerankPlan(None, candidates, None, str(e))
    calibrated = calibrated_min_score(name)
    min_score = configured_min_score(cfg, calibrated)
    lean = None
    if calibrated is not None and min_score == calibrated:
        lean = calibrated_lean_score(name)
    return RerankPlan(fn, candidates, name, None, min_score, lean)
