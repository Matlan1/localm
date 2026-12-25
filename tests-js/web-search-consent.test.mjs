// SPDX-License-Identifier: AGPL-3.0-or-later
// Who gets the search words: the first-time window before any search, what
// Deny, x, "Allow" and "Only Wikipedia" each do, the line of the later window,
// and the line and buttons under a search's card.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { bundleOf, lookupsResponse } from "./web-fixtures.mjs";

const jsonResp = (obj, ok = true) => ({
  ok, status: ok ? 200 : 500, statusText: ok ? "OK" : "Server Error",
  json: async () => obj, text: async () => JSON.stringify(obj),
});
const content = (s) => [
  { choices: [{ delta: { content: s } }] },
  { choices: [{ delta: {}, finish_reason: "stop" }] },
];
const call = (name, args) => `<tool_call>${JSON.stringify({ name, args })}</tool_call>`;
const SEARCH = call("web_search", { query: "vacuum" });
const BOTH = SEARCH + "\n" + call("fetch_url", { url: "https://c.example/" });
const ROWS = [{ title: "T", url: "https://one.example/", snippet: "s", page: "page one" }];
const ALL = ["parallel", "keenable", "exa", "you", "wikipedia"];
const OFFERED = [
  { id: "parallel", label: "Parallel", words: "train" },
  { id: "keenable", label: "Keenable", words: "train" },
  { id: "exa", label: "Exa", words: "train" }, { id: "you", label: "You.com", words: "train" },
];
const info = (extra = {}) => ({
  own_server: false, chosen: false, services: OFFERED, wikipedia: true, can_change: true,
  ...extra,
});

const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
async function until(check, what) {
  for (let i = 0; i < 200; i++) {
    if (check()) return;
    await tick();
  }
  assert.fail("timed out waiting for " + what);
}

async function app({ services = info(), netMode = "allow", rounds = [], saveFails = false,
                     saveWaits = null, retrieve = null } = {}) {
  const calls = [];
  const state = { services };
  const impl = async (url, opts = {}) => {
    let body = null;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { /* not JSON */ }
    const path = String(url);
    calls.push({ url: path, method: opts.method || "GET", body });
    if (path === "/api/web/services") return jsonResp(state.services);
    if (path === "/v1/config" && opts.method === "PATCH") {
      if (saveFails) return jsonResp({ detail: "disk full" }, false);
      if (saveWaits) await saveWaits;
      state.services = { ...state.services, chosen: true };
      return jsonResp({});
    }
    if (path === "/v1/config") return jsonResp({ net_mode: netMode });
    if (path === "/api/web/lookups") return lookupsResponse(body, impl);
    if (path === "/api/web/retrieve") {
      return jsonResp(retrieve ? retrieve(body.query) : bundleOf(body.query, ROWS));
    }
    if (path === "/api/web/fetch") return jsonResp({ url: body.url, text: "page", truncated: false });
    return jsonResp({});
  };
  const { window } = loadApp({ fetchImpl: impl });
  window.maybeCompactConversation = async () => {};
  const queue = rounds.slice();
  window.readSSE = async (_r, onData) => {
    for (const d of queue.shift() || content("ok")) onData(JSON.stringify(d));
  };
  const doc = window.document;
  await tick(300);
  doc.getElementById("p-speak").checked = false;
  doc.getElementById("p-memory").checked = false;
  doc.getElementById("p-web").checked = true;
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  window.__testConv = conv;
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;" +
    "modelCache.active = 'm';");
  const modal = doc.getElementById("modal");
  const body = doc.getElementById("modal-body");
  const open = () => modal.style.display === "flex";
  const press = (label) => {
    const b = [...body.querySelectorAll("button")].find((x) => x.firstChild.textContent === label);
    assert.ok(b, "no button " + label);
    b.click();
  };
  return {
    window, doc, conv, calls, queue, modal, body, open, press,
    opened: () => until(open, "the window"),
    closeX: () => doc.getElementById("modal-close").click(),
    remember: () => { body.querySelector(".web-ask-remember input").checked = true; },
    searched: () => calls.filter((c) => c.url === "/api/web/retrieve").map((c) => c.body.query),
    fetched: () => calls.filter((c) => c.url === "/api/web/fetch").map((c) => c.body.url),
    saved: () => calls.filter((c) => c.url === "/v1/config" && c.method === "PATCH")
      .map((c) => c.body.web_search_services),
    events: () => conv.messages.filter((m) => m.kind === "tool"),
    again: async (...more) => {
      queue.push(...more);
      conv.messages.push({ role: "user", content: "again" });
      return window.runCompletion(conv);
    },
  };
}

test("Allow: the window names who gets the words, nothing is sent before it, the choice is saved, the search runs", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  assert.equal(a.body.querySelector("p").textContent,
    "The model wants to search the web and read the top result pages for:");
  assert.match(a.body.textContent, /go to Parallel\. If it does not answer: Keenable, Exa or You\.com, last Wikipedia\./);
  assert.match(a.body.textContent, /keep your search words and may use them to train AI\. Keenable is for personal use only\./);
  assert.match(a.body.textContent, /also for scheduled jobs and connected apps\. Change it any time in Settings\./);
  await tick(100);
  assert.deepEqual(a.searched(), []);
  assert.deepEqual(a.saved(), []);
  a.press("Allow");
  await done;
  assert.equal(JSON.stringify(a.saved()), JSON.stringify([ALL]));
  assert.deepEqual(a.searched(), ["vacuum"]);
});

test("Only Wikipedia saves Wikipedia alone and runs the search", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  a.press("Only Wikipedia");
  await done;
  assert.equal(JSON.stringify(a.saved()), JSON.stringify([["wikipedia"]]));
  assert.deepEqual(a.searched(), ["vacuum"]);
});

test("a save that fails is shown in the window, which stays open, and nothing is searched", async () => {
  const a = await app({ rounds: [content(SEARCH)], saveFails: true });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  a.press("Allow");
  await until(() => /Could not save: disk full/.test(a.body.textContent), "the failure");
  assert.ok(a.open());
  assert.deepEqual(a.searched(), []);
  a.closeX();
  await done;
  assert.deepEqual(a.searched(), []);
});

test("mode allow, Deny: the window lists only the search, the page read runs, and it is not asked again in this reply", async () => {
  const a = await app({ rounds: [content(BOTH), content(call("web_search", { query: "other" }))] });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  assert.doesNotMatch(a.body.textContent, /c\.example/);
  a.press("Deny");
  await done;
  assert.deepEqual(a.searched(), []);
  assert.deepEqual(a.fetched(), ["https://c.example/"]);
  assert.deepEqual(a.saved(), []);
  assert.ok(!a.open());
  assert.deepEqual(a.events().map((e) => [e.tool, e.status]),
    [["search", "denied"], ["fetch", "done"], ["search", "denied"]]);
});

for (const how of ["Deny", "x"]) {
  test(`mode ask, ${how} refuses what the window lists, this once: the next message asks again`, async () => {
    const a = await app({ netMode: "ask", rounds: [content(BOTH)] });
    const done = a.window.runCompletion(a.conv);
    await a.opened();
    assert.match(a.body.textContent, /c\.example/);
    if (how === "x") a.closeX(); else a.press("Deny");
    await done;
    assert.deepEqual([a.searched(), a.fetched()], [[], []]);
    const next = a.again(content(SEARCH));
    await a.opened();
    a.press("Only Wikipedia");
    await next;
    assert.deepEqual(a.searched(), ["vacuum"]);
  });
}

for (const netMode of ["ask", "allow"]) {
  test(`mode ${netMode}: an earlier don't-ask-again Allow does not skip the first-time window; a ticked Deny holds it back`, async () => {
    const a = await app({ netMode, rounds: [content(SEARCH)] });
    runScript(a.window, "setWebAskSession(true);");
    const done = a.window.runCompletion(a.conv);
    await a.opened();
    assert.match(a.body.textContent, /go to Parallel/);
    a.remember();
    a.press("Deny");
    await done;
    await a.again(content(SEARCH));
    assert.ok(!a.open());
    assert.deepEqual(a.searched(), []);
  });
}

test("mode allow: after a ticked Deny no page is read either", async () => {
  const a = await app({ rounds: [content(call("fetch_url", { url: "https://c.example/" }))] });
  runScript(a.window, "setWebAskSession(false);");
  await a.window.runCompletion(a.conv);
  assert.ok(!a.open());
  assert.deepEqual([a.searched(), a.fetched()], [[], []]);
});

test("closing the window while Allow is being saved takes the choice back", async () => {
  let save;
  const saving = new Promise((r) => { save = r; });
  const a = await app({ rounds: [content(SEARCH)], saveWaits: saving });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  a.press("Allow");
  await tick();
  assert.ok([...a.body.querySelectorAll(".web-ask-actions button")].every((b) => b.disabled));
  a.closeX();
  await done;
  save();
  await until(() => a.saved().length === 2, "the second save");
  assert.equal(JSON.stringify(a.saved()), JSON.stringify([ALL, []]));
  assert.deepEqual(a.searched(), []);
});

test("an own server: the usual window has no new line, mode allow asks nothing", async () => {
  const own = info({ own_server: true });
  const asked = await app({ services: own, netMode: "ask", rounds: [content(SEARCH)] });
  const done = asked.window.runCompletion(asked.conv);
  await asked.opened();
  assert.equal(asked.body.querySelectorAll(".web-ask-say").length, 0);
  asked.press("Allow");
  await done;
  assert.deepEqual([asked.searched(), asked.saved()], [["vacuum"], []]);
  const shown = card(asked, event({ provider: "searxng", notice: null }));
  assert.equal(shown.querySelector(".search-offer"), null);

  const free = await app({ services: own, rounds: [content(SEARCH)] });
  await free.window.runCompletion(free.conv);
  assert.ok(!free.open());
  assert.deepEqual(free.searched(), ["vacuum"]);
});

test("no choice and not the owner: no question about services, the search goes on", async () => {
  const services = info({ can_change: false });
  const asked = await app({ services, netMode: "ask", rounds: [content(SEARCH)] });
  const done = asked.window.runCompletion(asked.conv);
  await asked.opened();
  assert.match(asked.body.textContent,
    /Only Wikipedia is searched\. Ask the owner of this LocaLM to set up web search\./);
  assert.doesNotMatch(asked.body.textContent, /Parallel/);
  asked.press("Allow");
  await done;
  assert.deepEqual([asked.searched(), asked.saved()], [["vacuum"], []]);

  const free = await app({ services, rounds: [content(SEARCH)] });
  await free.window.runCompletion(free.conv);
  assert.ok(!free.open());
  assert.deepEqual(free.searched(), ["vacuum"]);
});

test("a chosen service without its key: the window says so, not that Wikipedia is searched", async () => {
  const services = info({ chosen: true, services: [], wikipedia: false, needs_key: ["Tavily"] });
  const a = await app({ services, netMode: "ask", rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  assert.equal(a.body.querySelector(".web-ask-say").textContent, "Tavily needs a key first.");
  a.press("Deny");
  await done;
});

test("/web with network access off: no window, nothing saved, the server's refusal is shown", async () => {
  for (const [services, offer] of [[info({ net_off: true }), false],
    [info({ net_off: true, chosen: true, services: [] }), true]]) {
    const a = await app({ services });
    const done = a.window.runWebInChat("linz museum", { offer });
    await until(() => a.open() || a.searched().length, "the search");
    assert.ok(!a.open(), "a window opened");
    await done;
    assert.deepEqual([a.saved(), a.searched()], [[], ["linz museum"]]);
  }
});

test("once chosen, the window names every service that is on", async () => {
  const a = await app({ services: info({ chosen: true }), netMode: "ask", rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.opened();
  assert.match(a.body.textContent, /Goes to Parallel; if it is busy, to Keenable, Exa or You\.com, then Wikipedia\./);
  a.press("Allow");
  await done;
});

test("/web asks first; Deny searches nothing, Allow searches", async () => {
  const a = await app();
  let done = a.window.runWebInChat("linz museum");
  await a.opened();
  assert.equal(a.body.querySelector("p").textContent,
    "LocaLM will search the web and read the top result pages for:");
  assert.deepEqual(a.searched(), []);
  a.press("Deny");
  await done;
  assert.deepEqual(a.searched(), []);
  assert.equal(card(a, a.events()[0]).querySelector(".search-offer"), null);

  done = a.window.runWebInChat("linz museum");
  await a.opened();
  a.press("Allow");
  await done;
  assert.deepEqual(a.searched(), ["linz museum"]);
});

const entry = (service, label, reason, got_words = true) => ({ service, label, reason, got_words });
const notice = (extra) => ({
  chosen: true, services: ["parallel", "keenable", "exa"], wikipedia: true, answered: "",
  answered_label: "", only_wikipedia: false, asked: [], text: "SERVER TEXT", ...extra,
});
const event = (extra) => ({ kind: "tool", tool: "search", status: "done", query: "vacuum",
                            sources: [{ id: "S1" }], ...extra });

function card(a, ev) {
  const box = a.doc.createElement("div");
  a.window.addToolEventRow(box, ev);
  return box;
}
const offer = (box) => box.querySelector(".search-offer > span").textContent;
const buttons = (box) => [...box.querySelectorAll(".search-offer button")].map((b) => b.textContent);

test("the card names who answered and everyone who got the words, singular and plural", async () => {
  const a = await app({ services: info({ chosen: true }) });
  const one = card(a, event({ notice: notice({
    answered: "keenable", answered_label: "Keenable",
    asked: [entry("parallel", "Parallel", "busy")] }) }));
  assert.equal(offer(one), "Answered by Keenable. Parallel was busy; it got your search words too.");
  const many = card(a, event({ notice: notice({
    answered: "exa", answered_label: "Exa",
    asked: [entry("parallel", "Parallel", "busy"), entry("keenable", "Keenable", "busy"),
            entry("you", "You.com", "bad_key"), entry("tavily", "Tavily", "denied", false)] }) }));
  assert.equal(offer(many), "Answered by Exa. You.com does not accept your key any more. " +
    "Your network settings do not allow Tavily. " +
    "Parallel and Keenable were busy; they got your search words too. " +
    "You.com gave no result; it got your search words too.");
  assert.doesNotMatch(many.textContent, /SERVER TEXT/);
});

test("only Wikipedia: its own badge, the source count, who got the words and Try again", async () => {
  const a = await app({ services: info({ chosen: true }) });
  const box = card(a, event({ notice: notice({
    answered: "wikipedia", answered_label: "Wikipedia", only_wikipedia: true,
    asked: [entry("parallel", "Parallel", "busy"), entry("exa", "Exa", "silent")] }) }));
  assert.equal(box.querySelector(".tool-status").textContent, "only Wikipedia");
  assert.equal(box.querySelector(".tool-card").dataset.status, "skipped");
  assert.equal(box.querySelector(".tool-count").textContent, "1 source");
  assert.match(offer(box), /only Wikipedia was searched\..* Parallel and Exa got your search words\./);
  assert.deepEqual(buttons(box), ["Try again"]);
});

test("an answer that could not be read is not called busy, and can be tried again", async () => {
  const a = await app({ services: info({ chosen: true }) });
  const asked = [entry("keenable", "Keenable", "unreadable")];
  const failed = card(a, event({ status: "failed", notice: notice({ asked }) }));
  assert.equal(offer(failed), "No search service gave a result. Keenable got your search words.");
  assert.deepEqual(buttons(failed), ["Try again"]);
  const wiki = card(a, event({ notice: notice({
    asked, answered: "wikipedia", answered_label: "Wikipedia", only_wikipedia: true }) }));
  assert.equal(offer(wiki), "The results come from Wikipedia only. Keenable got your search words.");
  assert.deepEqual(buttons(wiki), ["Try again"]);
});

test("Wikipedia by choice: Search the web opens the first-time window for the owner and then searches", async () => {
  const a = await app({ services: info({ chosen: true, services: [] }) });
  const box = card(a, event({ notice: notice({
    services: [], answered: "wikipedia", answered_label: "Wikipedia", only_wikipedia: true }) }));
  assert.equal(offer(box), "Only Wikipedia was searched, as you chose.");
  await until(() => buttons(box).length, "the button");
  box.querySelector(".search-offer button").click();
  await a.opened();
  assert.match(a.body.textContent, /go to Parallel/);
  assert.deepEqual(a.searched(), []);
  a.press("Allow");
  await until(() => a.searched().length, "the search");
  assert.deepEqual(a.searched(), ["vacuum"]);
  assert.equal(JSON.stringify(a.saved()), JSON.stringify([ALL]));
});

test("a caller who cannot change the choice gets no button for it", async () => {
  const a = await app({ services: info({ can_change: false }) });
  const box = card(a, event({ notice: notice({
    chosen: false, services: [], answered: "wikipedia", answered_label: "Wikipedia",
    only_wikipedia: true }) }));
  await until(() => /Ask the owner/.test(box.textContent), "the owner line");
  assert.deepEqual(buttons(box), []);
});

test("a failed search keeps its notice and offers Try again", async () => {
  const failed = notice({ asked: [entry("parallel", "Parallel", "busy")] });
  const a = await app({
    services: info({ chosen: true }),
    retrieve: (query) => ({ query, search_status: "failed", search_error: "busy", notice: failed }),
  });
  await a.window.runWebInChat("vacuum");
  assert.deepEqual(a.events()[0].notice, failed);
  const box = card(a, a.events()[0]);
  assert.equal(offer(box), "The search services are busy right now. Try again in a few minutes. " +
    "Parallel got your search words.");
  assert.deepEqual(buttons(box), ["Try again"]);
});
