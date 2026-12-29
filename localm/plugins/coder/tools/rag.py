# SPDX-License-Identifier: AGPL-3.0-or-later
"""RAG tools: rag_list_collections and rag_search.

Both delegate to localm.rag.store (the RAG plugin's own data model) directly,
in-process - no HTTP round-trip, no dependency on the rag plugin's router being
mounted. Only an unrestricted session has them (SAFE_RESTRICTED_TOOLS, registry.py).
In one that runs under another key than the owner's they show the collections that key
may use, asked at each call; a session under a key without a right to Knowledge is not
offered them (KNOWLEDGE_TOOLS)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import NOTHING, ToolResult

KNOWLEDGE_TOOLS = frozenset({"rag_list_collections", "rag_search"})


def _may_search(key: str) -> bool:
    """Whether the key *key* (its hash) has a right to Knowledge."""
    from localm import auth, scopes
    return scopes.grants(auth.scopes_for_key_hash(key) or set(), scopes.RAG_SEARCH)


def withheld_knowledge_tools(key: Optional[str]) -> frozenset:
    """The tools of this module a session under the key *key* (its hash; None: the owner)
    is not offered: all of them when the key has no right to Knowledge."""
    return frozenset() if key is None or _may_search(key) else KNOWLEDGE_TOOLS


def _names_for(key: Optional[str]) -> list:
    """The collections the key *key* may use; None, the owner, may use all."""
    from localm import auth
    from localm.rag.store import Collection, collection_names
    names = collection_names()
    if key is None:
        return names
    roots = auth.rag_roots_for_key_hash(key)
    if roots is None or not _may_search(key):
        return []
    return [n for n in names if Collection.is_there_for(n, key)
            and (not roots or Collection.confined_to(n, roots, sender=key))]


def tool_rag_list_collections(cwd: Path, _key: Optional[str] = None) -> ToolResult:
    """List every indexed RAG collection with its stats.

    Metadata only (names, doc/chunk counts, retrieval mode) - no document
    content - so this is auto-approved, the same trust tier as list_dir."""
    from localm.rag.store import Collection

    names = _names_for(_key)
    if not names:
        return ToolResult.success(
            "No RAG collections have been indexed yet. Create one with: "
            "localm rag add <name> <path>",
            summary="0 collections", outcome=NOTHING,
        )
    lines = []
    for name in names:
        coll = Collection(name, cache=False)
        stats = coll.stats() if _key is None else coll.detail(sender=_key)
        mode = "hybrid" if stats["has_vectors"] else "BM25"
        missing = f", {stats['n_missing']} missing" if stats["n_missing"] else ""
        lines.append(
            f"- {name}: {stats['n_docs']} docs, {stats['n_chunks']} chunks, "
            f"{mode}{missing}"
        )
    return ToolResult.success(
        "\n".join(lines),
        summary=f"{len(names)} collection(s)",
    )


def tool_rag_search(cwd: Path, collection: str, query: str, k: int = 4,
                    _key: Optional[str] = None) -> ToolResult:
    """Query a RAG collection and return the top-k matching excerpts.

    SECURITY: retrieved chunk text is UNTRUSTED - it comes from a file the owner
    indexed, but its CONTENT was never vetted for injected instructions (see
    plugins/builtin/rag/plug.py's _neutralise_hits). Collection.query() itself
    does NOT neutralise its output; that defence lives only at the RAG plugin's
    HTTP route, applied AFTER query() returns. A direct in-process caller must
    therefore call neutralise() itself, or it reopens the
    indirect-prompt-injection hole the route closed. This tool is also registered
    with untrusted_output=True (registry.py), so the coder's provenance layer
    additionally fences the whole result for the model, matching
    fetch_url/web_search - the two defences are complementary (per-chunk content
    vs. whole-result framing).

    Embeddings are not used here (embed_fn=None): a coder tool call has no HTTP
    request to source a running embedding model's self-URL from, so retrieval is
    lexical-only (BM25), the same default `localm rag query` uses on the CLI
    without --embed."""
    from localm.rag.store import Collection
    from localm.textguard import neutralise

    if not query.strip():
        return ToolResult.error("query must not be empty.")

    coll = Collection(collection)
    if not coll.exists() or _key is not None and coll.name not in _names_for(_key):
        available = _names_for(_key)
        hint = (f" Available: {', '.join(available)}." if available
                else " No collections have been indexed yet.")
        return ToolResult.error(f"No RAG collection named '{collection}'.{hint}")

    if _key is not None:
        coll = coll.open_view(_key)
    hits = coll.query(query, k=max(1, min(int(k), 20)), embed_fn=None)
    if not hits:
        return ToolResult.success(
            f"No matches for '{query}' in collection '{collection}'.",
            summary=f"rag_search '{collection}': 0 hits", outcome=NOTHING,
        )

    lines = []
    for i, hit in enumerate(hits, 1):
        text = neutralise(str(hit.get("text", "")))
        source = hit.get("source", "?")
        pos = hit.get("pos")
        loc = f"{source}:{pos}" if pos is not None else str(source)
        lines.append(f"[{i}] {loc} (score {hit.get('score', 0):.3f})\n{text}")

    return ToolResult.success(
        "\n\n".join(lines),
        summary=f"rag_search '{collection}': {len(hits)} hit(s)",
    )
