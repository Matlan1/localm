// SPDX-License-Identifier: AGPL-3.0-or-later
// Several web searches and page reads from one model reply run at the same
// time through POST /api/web/lookups: every call and every question of a
// web_search list runs, each result keeps its own sources numbered uniquely
// over the conversation, net_mode=ask asks once for all of them, a failed or
// deferred lookup is reported by name, each running lookup is shown, and Stop
// ends them all.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { bundleOf, lookupsResponse, sseResponse } from "./web-fixtures.mjs";

const jsonResp = (obj) => ({
  ok: true, status: 200, json: async () => obj, text: async () => JSON.stringify(obj),
});

const content = (s) => [
  { choices: [{ delta: { content: s } }] },
  { choices: [{ delta: {}, finish_reason: "stop" }] },
];
const call = (name, args) => `<tool_call>${JSON.stringify({ name, args })}</tool_call>`;
const ROWS = [{ title: "T1", url: "https://one.example/", snippet: "s1", page: "page one" },
              { title: "T2", url: "https://two.example/", snippet: "s2", page: "page two" }];

/** Drive runCompletion against a fetch double. *lookups(body, inner)* answers
 *  /api/web/lookups (default: lookupsResponse through the double itself);
 *  *netMode* is the server's net_mode. */
async function run({ rounds, history = null, netMode = "allow", lookups = null,
                     retrieve = null, setup = null }) {
  const calls = [];
  const impl = async (url, opts = {}) => {
    let body;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { body = opts.body; }
    calls.push({ url: String(url), body, signal: opts.signal });
    if (String(url) === "/v1/config") return jsonResp({ net_mode: netMode });
    if (String(url) === "/api/web/lookups") {
      return lookups ? lookups(body, impl, opts) : lookupsResponse(body, impl);
    }
    if (String(url) === "/api/web/retrieve") {
      return retrieve ? retrieve(body) : jsonResp(bundleOf(body.query, ROWS));
    }
    if (String(url) === "/api/web/fetch") {
      return jsonResp({ url: body.url, text: "page at " + body.url, truncated: false });
    }
    return jsonResp({});
  };
  const { window } = loadApp({ fetchImpl: impl });
  window.maybeCompactConversation = async () => {};
  const queue = rounds.slice();
  window.readSSE = async (_r, onData) => {
    for (const d of queue.shift() || content("")) onData(JSON.stringify(d));
  };
  const doc = window.document;
  doc.getElementById("p-speak").checked = false;
  doc.getElementById("p-memory").checked = false;
  doc.getElementById("p-web").checked = true;
  const conv = { id: "c1", title: "t",
                 messages: history ? history.slice() : [{ role: "user", content: "hi" }] };
  window.__testConv = conv;
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;");
  if (setup) await setup(window);
  const done = window.runCompletion(conv);
  return { window, conv, calls, done,
           completions: () => calls.filter((c) => c.url === "/v1/chat/completions") };
}

const toolEvents = (conv) => conv.messages.filter((m) => m.kind === "tool");
const sentText = (completion) => completion.body.messages.map((m) => m.content).join("\n");

test("one web_search with a list of questions runs every question in one batch, each with its own result", async () => {
  const r = await run({ rounds: [content(call("web_search", { queries: ["vienna weather", "graz weather"] })),
                                 content("Cloudy [S1], sunny [S3].")] });
  await r.done;
  const batches = r.calls.filter((c) => c.url === "/api/web/lookups");
  assert.equal(batches.length, 1);
  assert.equal(JSON.stringify(batches[0].body.calls),
    JSON.stringify([{ name: "web_search", args: { queries: ["vienna weather", "graz weather"] } }]));
  assert.deepEqual(r.calls.filter((c) => c.url === "/api/web/retrieve").map((c) => c.body.query),
    ["vienna weather", "graz weather"]);
  const evs = toolEvents(r.conv);
  assert.deepEqual(evs.map((e) => [e.query, e.status]),
    [["vienna weather", "done"], ["graz weather", "done"]]);
  const sent = sentText(r.completions()[1]);
  assert.equal((sent.match(/\[Results of web_search/g) || []).length, 2);
  assert.ok(sent.indexOf("vienna weather") < sent.indexOf("graz weather"), "call order");
});

test("source ids are unique over the conversation: a new batch numbers on from earlier results", async () => {
  const earlier = { kind: "tool", tool: "search", status: "done", query: "old",
                    sources: [{ id: "S1" }, { id: "S2" }, { id: "S3" }], prompt_text: "" };
  const r = await run({
    history: [{ role: "user", content: "a" }, earlier, { role: "assistant", content: "x" },
              { role: "user", content: "more" }],
    rounds: [content(call("web_search", { queries: ["p", "q"] })), content("done")],
  });
  await r.done;
  const batch = r.calls.find((c) => c.url === "/api/web/lookups");
  assert.equal(batch.body.first_source, 4);
  const ids = toolEvents(r.conv).slice(1).map((e) => e.sources.map((s) => s.id));
  assert.equal(JSON.stringify(ids), JSON.stringify([["S4", "S5"], ["S6", "S7"]]));
});

test("/web numbers its sources after the conversation's earlier results", async () => {
  const earlier = { kind: "tool", tool: "search", status: "done", query: "old",
                    sources: [{ id: "S1" }, { id: "S2" }], prompt_text: "" };
  const r = await run({ history: [{ role: "user", content: "a" }, earlier], rounds: [content("ok")] });
  await r.done;
  await new Promise((res) => setTimeout(res, 300));      // let the boot model refresh settle
  runScript(r.window, "modelCache.active = 'm';");
  await r.window.runWebInChat("linz museum");
  const retrieve = r.calls.find((c) => c.url === "/api/web/retrieve");
  assert.equal(retrieve.body.first_source, 3);
});

test("net_mode=ask asks ONE question listing every lookup of the reply; deny runs none", async () => {
  const prompts = [];
  const r = await run({
    netMode: "ask",
    rounds: [content(call("web_search", { queries: ["a", "b"] }) + "\n" +
                     call("fetch_url", { url: "https://c.example/" })),
             content("I could not look that up.")],
    setup: (w) => { w.confirmWebRequest = (x) => { prompts.push(x); return Promise.resolve(false); }; },
  });
  await r.done;
  assert.equal(prompts.length, 1, "one question for the whole reply");
  assert.equal(JSON.stringify(prompts[0].map((lk) => [lk.name, lk.target])),
    JSON.stringify([["web_search", "a"], ["web_search", "b"], ["fetch_url", "https://c.example/"]]));
  assert.equal(r.calls.filter((c) => c.url === "/api/web/lookups").length, 0, "denied: nothing ran");
  assert.deepEqual(toolEvents(r.conv).map((e) => e.status), ["denied", "denied", "denied"]);
});

test("the approval dialog lists every lookup it asks about", async () => {
  const { window } = loadApp();
  const p = window.confirmWebRequest([{ name: "web_search", target: "alpha" },
                                      { name: "fetch_url", target: "https://b.example/" }]);
  const modal = window.document.getElementById("modal");
  const items = [...modal.querySelectorAll(".web-ask-list li")].map((li) => li.textContent);
  assert.equal(items.length, 2);
  assert.match(items[0], /alpha/);
  assert.match(items[1], /https:\/\/b\.example\//);
  assert.match(modal.textContent, /these 2 web lookups/);
  [...modal.querySelectorAll("button")].find((b) => b.textContent === "Allow").click();
  assert.equal(await p, true);
});

test("one failed lookup does not stop the others; the model is told which one failed and why", async () => {
  const r = await run({
    retrieve: (body) => (body.query === "bad"
      ? { ok: false, status: 502, statusText: "Bad Gateway",
          json: async () => ({ detail: "Retrieval failed: search.example timed out" }) }
      : jsonResp(bundleOf(body.query, ROWS))),
    rounds: [content(call("web_search", { queries: ["good", "bad", "fine"] })), content("partial")],
  });
  await r.done;
  assert.deepEqual(toolEvents(r.conv).map((e) => [e.query, e.status]),
    [["good", "done"], ["bad", "failed"], ["fine", "done"]]);
  const sent = sentText(r.completions()[1]);
  assert.match(sent, /\[Web request failed: web_search "bad": Retrieval failed: search\.example timed out\]/);
  assert.equal((sent.match(/\[Results of web_search/g) || []).length, 2);
});

test("a lookup that worked on its second attempt says the first one failed", async () => {
  const r = await run({
    lookups: (body) => sseResponse([
      { type: "lookups", lookups: [{ index: 0, tool: "search", query: "q" }] },
      { type: "start", index: 0, started_at: 1 },
      { type: "result", index: 0, result: { ...bundleOf("q", ROWS), tool: "search", query: "q",
        status: "done", attempts: 2, first_error: "DuckDuckGo timed out", started_at: 1, finished_at: 2 } },
      { type: "end", next_source: 3 },
    ]),
    rounds: [content(call("web_search", { query: "q" })), content("ok")],
  });
  await r.done;
  const ev = toolEvents(r.conv)[0];
  assert.match(r.window.toolEventNotice(ev), /first attempt failed \(DuckDuckGo timed out\)/);
  assert.match(sentText(r.completions()[1]),
    /\[Results of web_search "q"\] \([^)]*\) \(the first attempt failed: DuckDuckGo timed out; this second attempt worked\)/);
});

test("a lookup that needs another one's result is not run with it, and the model is told to ask later", async () => {
  const r = await run({
    lookups: (body) => sseResponse([
      { type: "lookups", lookups: [{ index: 0, tool: "search", query: "a" },
                                   { index: 1, tool: "fetch", url: "{url from S1}" }] },
      { type: "result", index: 1, result: { tool: "fetch", url: "{url from S1}", status: "deferred",
        attempts: 0, error: "it refers to the result of another lookup ({url from S1}), so it cannot run at the same time" } },
      { type: "start", index: 0, started_at: 1 },
      { type: "result", index: 0, result: { ...bundleOf("a", ROWS), tool: "search", query: "a",
        status: "done", attempts: 1 } },
      { type: "end", next_source: 3 },
    ]),
    rounds: [content(call("web_search", { query: "a" }) + call("fetch_url", { url: "{url from S1}" })),
             content("ok")],
  });
  await r.done;
  const evs = toolEvents(r.conv);
  assert.deepEqual(evs.map((e) => e.status), ["done", "deferred"]);
  assert.match(r.window.toolEventNotice(evs[1]), /needs the result of another lookup/);
  assert.match(sentText(r.completions()[1]),
    /\[web request not run\] fetch_url "\{url from S1\}" was not run: it refers to the result of another lookup.*Ask for it in a later reply/);
});

/** A /api/web/lookups response that sends *frames*, then waits for *gate*
 *  (or, with *abortable*, until the request is aborted, then fails like a
 *  browser's body read: AbortError). */
function gatedStream(frames, { gate = null, signal = null, more = [] } = {}) {
  const enc = (f) => new TextEncoder().encode(`data: ${JSON.stringify(f)}\n\n`);
  let i = 0;
  let j = 0;
  return {
    ok: true, status: 200,
    body: { getReader() {
      return { read: async () => {
        if (i < frames.length) return { done: false, value: enc(frames[i++]) };
        if (signal) {
          await new Promise((_res, rej) => {
            if (signal.aborted) rej(new DOMException("aborted", "AbortError"));
            signal.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
          });
        }
        if (gate) await gate;
        if (j < more.length) return { done: false, value: enc(more[j++]) };
        return { done: true, value: undefined };
      } };
    } },
  };
}

const waitFor = async (pred) => {
  for (let k = 0; k < 200 && !pred(); k++) await new Promise((res) => setTimeout(res, 10));
  assert.ok(pred(), "condition never became true");
};

test("the chat shows each lookup while it runs, then its own result", async () => {
  let open;
  const gate = new Promise((res) => { open = res; });
  const r = await run({
    lookups: () => gatedStream([
      { type: "lookups", lookups: [{ index: 0, tool: "search", query: "a" },
                                   { index: 1, tool: "search", query: "b" },
                                   { index: 2, tool: "search", query: "c" }] },
      { type: "start", index: 0, started_at: 1 },
      { type: "start", index: 1, started_at: 1 },
    ], { gate, more: [
      { type: "result", index: 0, result: { ...bundleOf("a", ROWS), tool: "search", query: "a", status: "done", attempts: 1 } },
      { type: "result", index: 1, result: { ...bundleOf("b", ROWS), tool: "search", query: "b", status: "done", attempts: 1 } },
      { type: "start", index: 2, started_at: 1 },
      { type: "result", index: 2, result: { ...bundleOf("c", ROWS), tool: "search", query: "c", status: "done", attempts: 1 } },
      { type: "end", next_source: 7 },
    ] }),
    rounds: [content(call("web_search", { queries: ["a", "b", "c"] })), content("ok")],
  });
  const box = r.window.document.getElementById("chat-messages");
  const cards = () => [...box.querySelectorAll(".tool-card")].map((c) =>
    [c.querySelector(".tool-title").textContent, c.querySelector(".tool-status").textContent]);
  await waitFor(() => cards().length === 3);
  assert.deepEqual(cards(), [["Web search: a", "in progress"], ["Web search: b", "in progress"],
                             ["Web search: c", "waiting"]]);
  runScript(r.window, "window.__busy = !!chat.webCall;");
  assert.equal(r.window.__busy, true, "nothing else can send while they run");
  open();
  await r.done;
  assert.deepEqual(cards().map((c) => c[1]), ["done", "done", "done"]);
});

test("Stop ends every running lookup: the request is aborted and no further completion runs", async () => {
  let lookupSignal = null;
  const r = await run({
    lookups: (_body, _impl, opts) => {
      lookupSignal = opts.signal;
      return gatedStream([
        { type: "lookups", lookups: [{ index: 0, tool: "search", query: "a" },
                                     { index: 1, tool: "search", query: "b" }] },
        { type: "start", index: 0, started_at: 1 },
        { type: "start", index: 1, started_at: 1 },
      ], { signal: opts.signal });
    },
    rounds: [content(call("web_search", { queries: ["a", "b"] })), content("never")],
  });
  await waitFor(() => toolEvents(r.conv).filter((e) => e.status === "running").length === 2);
  runScript(r.window, "chat.abort.abort();");
  const out = await r.done;
  assert.equal(out.stopped, true);
  assert.ok(lookupSignal && lookupSignal.aborted, "the lookups request was aborted, which stops the batch");
  assert.deepEqual(toolEvents(r.conv).map((e) => e.status), ["cancelled", "cancelled"]);
  assert.equal(r.completions().length, 1, "no completion after Stop");
  assert.match(r.window.toolEventNotice(toolEvents(r.conv)[0]), /Stopped before it finished/);
});

test("a reply with several calls is re-sent with every call, one per result", async () => {
  const reply = call("web_search", { query: "a" }) + "\n" + call("fetch_url", { url: "https://c.example/" });
  const r = await run({ rounds: [content(reply), content("ok")] });
  await r.done;
  const sent = r.completions()[1].body.messages.find((m) => m.role === "assistant").content;
  assert.equal(sent, reply);
});

test("a lookup put off is named to the server when the next reply's lookups are sent", async () => {
  let round = 0;
  const r = await run({
    lookups: (body) => {
      round += 1;
      const q = body.calls[0].args.queries;
      return sseResponse([
        { type: "lookups", lookups: q.map((query, index) => ({ index, tool: "search", query })) },
        { type: "start", index: 0, started_at: 1 },
        { type: "result", index: 0, result: { ...bundleOf(q[0], ROWS), tool: "search", query: q[0],
          status: "done", attempts: 1 } },
        round === 1
          ? { type: "result", index: 1, result: { tool: "search", query: q[1], status: "deferred",
              attempts: 0, error: "it refers to the result of another lookup" } }
          : { type: "result", index: 1, result: { ...bundleOf(q[1], ROWS), tool: "search", query: q[1],
              status: "done", attempts: 1 } },
        { type: "end", next_source: 3 },
      ]);
    },
    rounds: [content(call("web_search", { queries: ["a", "notes for <first result>"] })),
             content(call("web_search", { queries: ["b", "notes for <first result>"] })),
             content("ok")],
  });
  await r.done;
  const batches = r.calls.filter((c) => c.url === "/api/web/lookups");
  assert.equal(JSON.stringify(batches.map((c) => c.body.put_off)),
    JSON.stringify([[], ["web_search:notes for <first result>"]]));
});

test("a round that put a lookup off leaves one more round to ask for it", async () => {
  const same = bundleOf("x", ROWS);
  const r = await run({
    lookups: (body) => {
      const q = body.calls[0].args.queries;
      return sseResponse([
        { type: "lookups", lookups: q.map((query, index) => ({ index, tool: "search", query })) },
        ...q.map((query, index) => (query.includes("<")
          ? { type: "result", index, result: { tool: "search", query, status: "deferred", attempts: 0,
              error: "it refers to the result of another lookup" } }
          : { type: "result", index, result: { ...same, tool: "search", query, status: "done", attempts: 1 } })),
        { type: "end", next_source: 3 },
      ]);
    },
    rounds: [content(call("web_search", { queries: ["a"] })),
             content(call("web_search", { queries: ["b"] })),
             content(call("web_search", { queries: ["c", "about <first result>"] })),
             content(call("web_search", { queries: ["about <first result>"] })),
             content("ok")],
  });
  await r.done;
  assert.equal(r.calls.filter((c) => c.url === "/api/web/lookups").length, 4);
});

test("a refused batch request stores one failed result per lookup, naming each", async () => {
  const r = await run({
    lookups: () => ({ ok: false, status: 403, statusText: "Forbidden",
                      json: async () => ({ detail: "network access is off" }) }),
    rounds: [content(call("web_search", { queries: ["a", "b"] })), content("ok")],
  });
  await r.done;
  assert.deepEqual(toolEvents(r.conv).map((e) => [e.query, e.status, e.error]),
    [["a", "failed", "network access is off"], ["b", "failed", "network access is off"]]);
});

test("the note shown for a tool call names every question or URL it asks for", () => {
  const { window } = loadApp();
  const shown = window.formatToolCalls(
    call("web_search", { queries: ["vienna weather", "best [first] camera"] }) +
    call("fetch_url", { urls: ["https://a.example/", "https://b.example/"] }) +
    call("web_search", { query: "one" }));
  assert.match(shown, /web search: "vienna weather", "best \[first\] camera"/);
  assert.match(shown, /read page: https:\/\/a\.example\/, https:\/\/b\.example\//);
  assert.match(shown, /web search: "one"/);
});

test("/web shows Stop while it searches; Stop ends the request and the next message works", async () => {
  const r = await run({
    rounds: [content("ok")],
    retrieve: () => jsonResp(bundleOf("x", ROWS)),
  });
  await r.done;
  await new Promise((res) => setTimeout(res, 300));      // let the boot model refresh settle
  runScript(r.window, "modelCache.active = 'm';");
  const doc = r.window.document;
  let seen = null;
  const inner = r.window.fetch;
  r.window.fetch = (url, opts = {}) => {
    if (String(url) !== "/api/web/retrieve") return inner(url, opts);
    seen = opts.signal;
    return new Promise((_res, rej) => {
      opts.signal.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError")));
    });
  };
  const before = r.completions().length;
  const turn = r.window.runWebInChat("slow thing");
  await waitFor(() => seen);
  const send = doc.getElementById("chat-send");
  assert.ok(send.classList.contains("stop"), "Stop is shown while /web searches");
  send.click();
  await turn;
  assert.ok(seen.aborted);
  const ev = toolEvents(r.conv).at(-1);
  assert.equal(ev.status, "cancelled");
  assert.match(ev.note, /was stopped before it finished/);
  assert.equal(r.completions().length, before, "no reply is generated after Stop");
  assert.ok(!send.classList.contains("stop"));
  r.window.fetch = inner;
  await r.window.runWebInChat("again");
  assert.equal(toolEvents(r.conv).at(-1).status, "done");
});

test("a lookup past the per-reply cap says so to the reader and the model", async () => {
  const r = await run({
    lookups: () => sseResponse([
      { type: "lookups", lookups: [{ index: 0, tool: "search", query: "a" },
                                   { index: 1, tool: "search", query: "b" }] },
      { type: "start", index: 0, started_at: 1 },
      { type: "result", index: 0, result: { ...bundleOf("a", ROWS), tool: "search", query: "a",
        status: "done", attempts: 1 } },
      { type: "result", index: 1, result: { tool: "search", query: "b", status: "skipped",
        attempts: 0, error: "only the first 100 lookups of one reply run", reply_cap: 100 } },
      { type: "end", next_source: 3 },
    ]),
    rounds: [content(call("web_search", { queries: ["a", "b"] })), content("ok")],
  });
  await r.done;
  const ev = toolEvents(r.conv)[1];
  assert.match(r.window.toolEventNotice(ev), /only the first 100 lookups of one reply run/);
  assert.match(sentText(r.completions()[1]), /web_search "b" was not run: only the first 100 lookups/);
});
