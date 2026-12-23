// SPDX-License-Identifier: AGPL-3.0-or-later
// Doubles for the web retrieval route shared by the GUI web tests.

/** The /api/web/retrieve response (web/plug.py) for *results*, each
 *  {title, url, snippet, page?}: a row with `page` is a page-backed source
 *  whose evidence chunk is that text; a row without one is snippet-only.
 *  prompt_text mirrors EvidenceBundle.to_prompt_text(); the server has
 *  already defanged it and declares it untrusted. */
export function bundleOf(query, results, extra = {}) {
  const sources = results.map((r, i) => ({
    id: `S${i + 1}`, url: r.url, canonical_url: r.url, title: r.title,
    snippet: r.snippet || "", provider_rank: i + 1,
    retrieval_status: r.page ? "fetched" : "failed",
    grounding: r.page ? "page-backed" : (r.snippet ? "snippet-only" : "failed"),
    final_url: r.url, error: r.page ? null : "RuntimeError: HTTP 404",
    region: r.page ? "main" : null, text_chars: r.page ? r.page.length : 0,
    untrusted_fields: r.page ? ["title", "snippet"] : ["title", "snippet", "error"],
  }));
  const chunks = results.filter((r) => r.page || r.snippet).map((r, i) => ({
    source_id: `S${i + 1}`, text: r.page || r.snippet, score: 1, offset: 0,
    kind: r.page ? "page" : "snippet", untrusted_fields: ["text"],
  }));
  const read = sources.filter((x) => x.grounding === "page-backed").length;
  const grounding = read ? "page-backed" : (chunks.length ? "snippet-only" : "failed");
  const summary = grounding === "page-backed"
    ? `page-backed: ${read} of ${sources.length} sources read`
    : grounding === "snippet-only"
      ? `snippet-only: no page was read, ${chunks.length} search snippet${chunks.length === 1 ? "" : "s"} only`
      : "failed: no evidence, no page was read";
  const lines = [`Grounding: ${summary}`];
  if (sources.length) {
    lines.push("Sources:");
    for (const x of sources) {
      lines.push(`[${x.id}] ${x.title || "(untitled)"} - ${x.url} (${x.grounding}` +
                 (x.error ? `, ${x.error}` : "") + ")");
    }
  }
  if (chunks.length) {
    lines.push("", "Evidence:");
    for (const c of chunks) lines.push(`[${c.source_id}${c.kind === "page" ? "" : " snippet"}] ${c.text}`);
  }
  return {
    query, provider: "stub", search_status: "ok", search_error: null,
    grounding, grounding_summary: summary, budget_chars: 12000,
    per_source_cap_chars: 4000, total_chars: chunks.reduce((n, c) => n + c.text.length, 0),
    sources, chunks, prompt_text: lines.join("\n"), untrusted_fields: ["prompt_text"],
    notice: null, ...extra,
  };
}

/** *bundle* (a bundleOf result) with its sources numbered S<first>,
 *  S<first+1>, ... in order, its chunks and prompt text rewritten to match,
 *  as EvidenceBundle.renumber does on the server. */
export function renumberBundle(bundle, first) {
  bundle = { sources: [], chunks: [], prompt_text: "", ...bundle };
  const map = new Map(bundle.sources.map((s, i) => [s.id, `S${first + i}`]));
  const id = (old) => map.get(old) || old;
  return {
    ...bundle,
    sources: bundle.sources.map((s) => ({ ...s, id: id(s.id) })),
    chunks: bundle.chunks.map((c) => ({ ...c, source_id: id(c.source_id) })),
    prompt_text: bundle.prompt_text.replace(/\[S(\d+)/g, (_m, n) => "[" + id(`S${n}`)),
  };
}

/** The lookups web tool *calls* ask for, as the server's
 *  batch.expand_calls lists them: [{name, target}]. */
export function expandCalls(calls) {
  const out = [];
  for (const call of calls || []) {
    const a = (call && call.args) || {};
    const keys = call.name === "web_search" ? ["queries", "query"]
      : call.name === "fetch_url" ? ["urls", "url"] : [];
    for (const k of keys) {
      for (const v of (Array.isArray(a[k]) ? a[k] : [a[k]])) {
        if (typeof v === "string" && v.trim()) out.push({ name: call.name, target: v.trim() });
      }
    }
  }
  return out;
}

const lookupKey = (lk) => lk.name + ":" + lk.target.trim().toLowerCase().replace(/\s+/g, " ");

/** A streamed /api/web/lookups response (web/plug.py) for request *body*,
 *  as server-sent event frames: `lookups`, then for each lookup in call
 *  order `start` and `result` (or only `result` for one not run), then
 *  `end`. Each lookup that runs is sent through *fetchFn* as the single
 *  request the server would make for it (POST /api/web/retrieve with
 *  {query}, or /api/web/fetch with {url}), so a test's fetch double and its
 *  call log see every lookup; a refused or failed answer (or a search whose
 *  bundle says failed) becomes a failed result. */
export async function lookupsResponse(body, fetchFn) {
  const lookups = expandCalls(body.calls);
  const seen = new Set(body.seen || []);
  let next = body.first_source || 1;
  let started = 0;
  const frames = [{ type: "lookups", lookups: lookups.map((lk, index) => ({
    index, tool: lk.name === "web_search" ? "search" : "fetch",
    [lk.name === "web_search" ? "query" : "url"]: lk.target })) }];
  for (const [index, lk] of lookups.entries()) {
    const tool = lk.name === "web_search" ? "search" : "fetch";
    const subject = tool === "search" ? { query: lk.target } : { url: lk.target };
    const key = lookupKey(lk);
    if (seen.has(key)) {
      frames.push({ type: "result", index, result: { tool, ...subject, status: "duplicate",
                                                     attempts: 0, error: "the same lookup already ran" } });
      continue;
    }
    if (body.limit !== null && body.limit !== undefined && started >= body.limit) {
      frames.push({ type: "result", index, result: { tool, ...subject, status: "skipped", attempts: 0,
                                                     error: `the limit of ${body.limit} web lookups was reached` } });
      continue;
    }
    seen.add(key);
    started += 1;
    frames.push({ type: "start", index, started_at: 1000 });
    const url = tool === "search" ? "/api/web/retrieve" : "/api/web/fetch";
    const req = tool === "search" ? { query: lk.target } : { url: lk.target, max_chars: 6000 };
    let error = "";
    let data = null;
    try {
      const r = await fetchFn(url, { method: "POST", body: JSON.stringify(req) });
      data = await r.json();
      if (!r.ok) error = (data && data.detail) || r.statusText || "failed";
      else if (tool === "search" && data.search_status === "failed") {
        error = "Search failed: " + (data.search_error || "no results");
      }
    } catch (e) {
      error = e.message;
    }
    if (error) {
      frames.push({ type: "result", index, result: { tool, ...subject, status: "failed", attempts: 2,
                                                     error, refused: false } });
    } else if (tool === "search") {
      const b = renumberBundle(data, next);
      next += b.sources.length;
      const { query: _q, untrusted_fields: _u, ...rest } = b;
      frames.push({ type: "result", index, result: { tool, ...subject, status: "done", attempts: 1,
                                                     started_at: 1000, finished_at: 1500, ...rest } });
    } else {
      frames.push({ type: "result", index, result: {
        tool, ...subject, status: "done", attempts: 1, started_at: 1000, finished_at: 1500,
        page: { url: data.url || lk.target, text: data.text || "", truncated: !!data.truncated } } });
    }
  }
  frames.push({ type: "end", next_source: next });
  return sseResponse(frames);
}

/** A fetch Response whose body streams *frames* as server-sent events, one
 *  frame per read. */
export function sseResponse(frames) {
  const chunks = frames.map((f) => new TextEncoder().encode(`data: ${JSON.stringify(f)}\n\n`));
  return {
    ok: true, status: 200, frames,
    body: { getReader() {
      let i = 0;
      return { read: async () => (i < chunks.length
        ? { done: false, value: chunks[i++] } : { done: true, value: undefined }) };
    } },
    json: async () => { throw new Error("streamed response"); },
  };
}
