// SPDX-License-Identifier: AGPL-3.0-or-later
// The list of web search services (app/search-services.js): ticks, order and
// keys in Settings and in its window, the way back to the question it came from,
// the steps for a free key, and the buttons under a search's result.

import { test } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { loadAppWithPages, runScript } from "./harness.mjs";
import { bundleOf, lookupsResponse } from "./web-fixtures.mjs";

const IDS = ["parallel", "keenable", "exa", "you", "tavily", "brave", "wikipedia"];
const service = (id, label, words, extra = {}) => ({
  id, label, words, takes_key: false, needs_key: false, key: "", key_setting: "",
  key_variable: "", key_page: "", ...extra,
});
const keyed = (id, label, words, setting, extra = {}) => service(id, label, words, {
  takes_key: true, key_setting: setting, key_variable: setting.toUpperCase(),
  key_page: `https://${id}.example/keys`, ...extra,
});
const ALL = () => [
  service("parallel", "Parallel", "train"),
  keyed("keenable", "Keenable", "train", "keenable_api_key"),
  keyed("exa", "Exa", "train", "exa_api_key"),
  service("you", "You.com", "train"),
  keyed("tavily", "Tavily", "improve", "tavily_api_key", { needs_key: true }),
  keyed("brave", "Brave", "keep", "brave_search_api_key", { needs_key: true }),
];

const jsonResp = (obj, status = 200) => ({
  ok: status < 400, status, statusText: "status " + status,
  json: async () => obj, text: async () => JSON.stringify(obj),
});
const content = (s) => [
  { choices: [{ delta: { content: s } }] },
  { choices: [{ delta: {}, finish_reason: "stop" }] },
];
const SEARCH = `<tool_call>${JSON.stringify({ name: "web_search", args: { query: "vacuum" } })}</tool_call>`;
const ROWS = [{ title: "T", url: "https://one.example/", snippet: "s", page: "page one" }];

const tick = (ms = 20) => new Promise((r) => setTimeout(r, ms));
async function until(check, what) {
  for (let i = 0; i < 200; i++) {
    if (check()) return;
    await tick();
  }
  assert.fail("timed out waiting for " + what);
}

/** The app over a server that keeps the choice and the keys as the real one does.
 *  *order* is the saved choice, *keys* maps a service id to its key state. */
async function app({ order = [], keys = {}, canChange = true, netMode = "allow", netOff = false,
                     ownAddress = "", keyAnswer = () => jsonResp({ ok: true, reason: "" }),
                     listStatus = 200, webPlugin = null, rounds = [] } = {}) {
  const calls = [];
  const server = { order, keys: { ...keys }, ownAddress, listStatus };
  const answer = () => {
    const all = ALL().map((s) => ({ ...s, key: server.keys[s.id] || "" }));
    const ids = server.order.length ? server.order : ["parallel", "keenable", "exa", "you", "wikipedia"];
    const listed = all.filter((s) => ids.includes(s.id))
      .sort((a, b) => ids.indexOf(a.id) - ids.indexOf(b.id));
    const lacks = (s) => s.needs_key && s.key !== "stored";
    return {
      own_server: !!server.ownAddress, net_off: netOff, chosen: !!server.order.length,
      services: listed.filter((s) => !lacks(s)).map(({ id, label, words }) => ({ id, label, words })),
      needs_key: listed.filter(lacks).map((s) => s.label),
      wikipedia: ids.includes("wikipedia"), can_change: canChange,
      ...(canChange ? { order: server.order, own_address: server.ownAddress, all } : {}),
    };
  };
  const impl = async (url, opts = {}) => {
    const path = String(url);
    let body = null;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { /* not JSON */ }
    calls.push({ url: path, method: opts.method || "GET", body });
    if (path === "/api/web/services") {
      if (server.gate) await server.gate;
      return jsonResp(answer(), server.listStatus);
    }
    if (path === "/api/web/services/key") {
      const r = await keyAnswer(body);
      if ((await r.json()).ok) server.keys[body.service] = "stored";
      return r;
    }
    if (path === "/v1/config" && opts.method === "PATCH") {
      if (server.saveGate) await server.saveGate;
      if (body.web_search_services) server.order = body.web_search_services;
      if ("net_search_url" in body) server.ownAddress = body.net_search_url;
      for (const s of ALL()) if (body[s.key_setting] === "") delete server.keys[s.id];
      return jsonResp({});
    }
    if (path === "/v1/config") return jsonResp({ net_mode: netMode });
    if (path === "/api/capabilities" && webPlugin) return jsonResp({ plugins: [{ name: "web", ...webPlugin }] });
    if (path === "/api/web/lookups") return lookupsResponse(body, impl);
    if (path === "/api/web/retrieve") return jsonResp(bundleOf(body.query, ROWS));
    return jsonResp({});
  };
  const { window } = loadAppWithPages({ fetchImpl: impl });
  window.maybeCompactConversation = async () => {};
  const queue = rounds.slice();
  window.readSSE = async (_r, onData) => {
    for (const d of queue.shift() || content("ok")) onData(JSON.stringify(d));
  };
  const doc = window.document;
  await tick(300);
  for (const id of ["p-speak", "p-memory"]) doc.getElementById(id).checked = false;
  doc.getElementById("p-web").checked = true;
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  window.__testConv = conv;
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;" +
    "modelCache.active = 'm';");
  const modal = doc.getElementById("modal");
  const body = doc.getElementById("modal-body");
  const title = () => doc.getElementById("modal-title").textContent;
  const button = (label, root = body) =>
    [...root.querySelectorAll("button")].find((x) => x.firstChild && x.firstChild.textContent === label);
  const press = (label, root = body) => {
    const b = button(label, root);
    assert.ok(b, "no button " + label);
    b.click();
  };
  const row = (id, root = body) => root.querySelector(`[data-service="${id}"]`);
  const open = () => modal.style.display === "flex";
  return {
    window, doc, conv, calls, server, body, title, button, press, row, open,
    rows: (root = body) => [...root.querySelectorAll("[data-service]")].map((r) => r.dataset.service),
    part: (id, part, root = body) => row(id, root).querySelector(`[data-part="${part}"]`),
    said: (root = body) => [...root.querySelectorAll(".web-ask-say")].map((p) => p.textContent),
    message: (id, root = body) => row(id, root).querySelector(".svc-message").textContent,
    typeKey: (id, key, root = body) => {
      row(id, root).querySelector('input[type="password"]').value = key;
      press("Test", row(id, root));
    },
    showing: (name) => until(() => open() && title() === name, "the window " + name),
    listShown: () => until(() => open() && title() === "Search services" && row("parallel"), "the list"),
    closeX: () => doc.getElementById("modal-close").click(),
    patches: () => calls.filter((c) => c.url === "/v1/config" && c.method === "PATCH").map((c) => c.body),
    keysSent: () => calls.filter((c) => c.url === "/api/web/services/key").map((c) => c.body),
    searched: () => calls.filter((c) => c.url === "/api/web/retrieve").map((c) => c.body.query),
  };
}

const field = (value) => ({
  key: "web_search_services", widget: "list", label: "Search services", help: "",
  options: IDS, default: value, group: "Network",
});
async function settingsList(a, value) {
  const ctrl = a.window.buildSettingControl(field(value));
  a.doc.body.appendChild(ctrl.node);
  await until(() => a.row("parallel", ctrl.node), "the rows");
  return ctrl;
}

test("Settings: an order set in the terminal stays when one tick changes", async () => {
  const order = ["tavily", "you", "parallel", "exa", "wikipedia"];
  const a = await app({ order, keys: { tavily: "stored" } });
  const ctrl = await settingsList(a, order);
  assert.deepEqual([...ctrl.read()], order);
  a.part("exa", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["tavily", "you", "parallel", "wikipedia"]);
  a.part("exa", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], order);
  a.part("keenable", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["tavily", "you", "parallel", "exa", "keenable", "wikipedia"]);
});

test("Settings: without an order of one's own every service keeps its usual place", async () => {
  const a = await app({ order: ["parallel", "exa", "wikipedia"] });
  const ctrl = await settingsList(a, ["parallel", "exa", "wikipedia"]);
  assert.deepEqual(a.rows(ctrl.node), ["parallel", "keenable", "exa", "you", "tavily", "wikipedia", "brave"]);
  a.part("keenable", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["parallel", "keenable", "exa", "wikipedia"]);
});

test("Settings: the arrows change the order, Wikipedia stays last, the edit counts as unsaved", async () => {
  const a = await app({ order: ["parallel", "keenable", "exa", "wikipedia"] });
  const ctrl = await settingsList(a, ["parallel", "keenable", "exa", "wikipedia"]);
  assert.equal(a.window.settingsDirty(), false);
  assert.equal(a.part("parallel", "up", ctrl.node).disabled, true);
  assert.equal(a.part("wikipedia", "up", ctrl.node), null);
  a.part("exa", "up", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["parallel", "exa", "keenable", "wikipedia"]);
  assert.equal(a.window.settingsDirty(), true);
  assert.equal(a.doc.activeElement.closest("[data-service]").dataset.service, "exa");
  a.part("exa", "down", ctrl.node).click();
  assert.equal(a.window.settingsDirty(), false);
  assert.deepEqual(a.patches(), []);
});

test("Settings: the value is there before the rows, and stays when the list cannot be read", async () => {
  const a = await app({ order: ["exa", "wikipedia"], listStatus: 500 });
  const ctrl = a.window.buildSettingControl(field(["exa", "wikipedia"]));
  a.doc.body.appendChild(ctrl.node);
  assert.deepEqual([...ctrl.read()], ["exa", "wikipedia"]);
  ctrl.write(["you", "exa"]);
  assert.deepEqual([...ctrl.read()], ["you", "exa"]);
  await until(() => /could not be read/.test(ctrl.node.textContent), "the message");
  assert.deepEqual([...ctrl.read()], ["you", "exa"]);
  assert.equal(a.rows(ctrl.node).length, 0);
});

for (const [plugin, words] of [
  [{ installed: false, active: false }, /needs the Web plugin, which is not installed/],
  [{ installed: true, active: false }, /needs the Web plugin, which is turned off/],
]) {
  test(`Settings: with the web plugin ${plugin.installed ? "off" : "not installed"} the list names it and opens its page`, async () => {
    const a = await app({ listStatus: 404, webPlugin: plugin });
    const ctrl = a.window.buildSettingControl(field([]));
    a.doc.body.appendChild(ctrl.node);
    await until(() => words.test(ctrl.node.textContent), "the plugin's name");
    assert.doesNotMatch(ctrl.node.textContent, /Try again/);
    const shown = [];
    a.window.showView = (view) => shown.push(view);
    const open = [...ctrl.node.querySelectorAll("button")].find((b) => b.textContent === "Open the Plugins page");
    open.onclick();
    assert.deepEqual(shown, ["plugins"]);
  });
}

test("a service that needs a key is not ticked without one, and its key field opens", async () => {
  const a = await app({ order: ["parallel"] });
  const ctrl = await settingsList(a, ["parallel"]);
  a.part("tavily", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["parallel"]);
  assert.equal(a.part("tavily", "tick", ctrl.node).checked, false);
  assert.equal(a.message("tavily", ctrl.node), "Tavily needs a key first.");
  assert.equal(a.row("tavily", ctrl.node).querySelector("details").open, true);
  assert.equal(a.button("Only this one", a.row("tavily", ctrl.node)), undefined);
});

test("a key file that cannot be read is not taken for a missing key", async () => {
  const a = await app({ order: ["parallel"], keys: { tavily: "unreadable" } });
  const ctrl = await settingsList(a, ["parallel"]);
  a.part("tavily", "tick", ctrl.node).click();
  assert.deepEqual([...ctrl.read()], ["parallel", "tavily"]);
});

test("a key that works puts its service in front; Save switches it on", async () => {
  const a = await app({ order: ["parallel", "wikipedia"] });
  const ctrl = await settingsList(a, ["parallel", "wikipedia"]);
  a.typeKey("tavily", "  secret-1 ", ctrl.node);
  await until(() => ctrl.read()[0] === "tavily", "the tick");
  assert.deepEqual(a.keysSent(), [{ service: "tavily", key: "secret-1" }]);
  assert.equal(a.message("tavily", ctrl.node),
    "Works. The key is stored on this computer. Press Save to use Tavily.");
  assert.match(a.row("tavily", ctrl.node).textContent, /Your key is saved\./);
  assert.ok(!ctrl.node.innerHTML.includes("secret-1"));
  assert.deepEqual([...ctrl.read()], ["tavily", "parallel", "wikipedia"]);
  assert.deepEqual(a.patches(), []);
  assert.equal(a.window.settingsDirty(), true);
});

for (const [reason, text] of [
  ["bad_key", "Tavily does not accept this key. Copy it again from your account."],
  ["used_up", "Your free searches at Tavily are used up."],
  ["denied", "Your network settings do not allow Tavily."],
  ["unreachable", "LocaLM could not reach Tavily. Check your internet connection."],
  ["busy", "Tavily is busy right now. Try again in a few minutes."],
  ["silent", "Tavily is busy right now. Try again in a few minutes."],
]) {
  test(`a key test that ends with ${reason} says so and ticks nothing`, async () => {
    const a = await app({ order: ["parallel"], keyAnswer: () => jsonResp({ ok: false, reason }) });
    const ctrl = await settingsList(a, ["parallel"]);
    a.typeKey("tavily", "k", ctrl.node);
    await until(() => a.message("tavily", ctrl.node), "the answer");
    assert.equal(a.message("tavily", ctrl.node), text);
    assert.deepEqual([...ctrl.read()], ["parallel"]);
  });
}

test("a key that cannot be one, an empty field and network access off are named", async () => {
  const a = await app({ order: ["parallel"], keyAnswer: () => jsonResp({ detail: "x" }, 400) });
  const ctrl = await settingsList(a, ["parallel"]);
  a.typeKey("exa", "", ctrl.node);
  assert.equal(a.message("exa", ctrl.node), "Paste the key first.");
  assert.deepEqual(a.keysSent(), []);
  a.typeKey("exa", "schlüssel", ctrl.node);
  await until(() => /does not accept/.test(a.message("exa", ctrl.node)), "the refusal");

  const off = await app({ order: ["parallel"], netOff: true });
  const other = await settingsList(off, ["parallel"]);
  off.typeKey("exa", "k", other.node);
  await until(() => off.message("exa", other.node), "the answer");
  assert.equal(off.message("exa", other.node), "Network access is off. Switch it on first.");
  assert.deepEqual(off.keysSent(), []);
});

test("a key found in the environment is offered by name and used only on a click", async () => {
  const a = await app({ order: ["parallel"], keys: { tavily: "env" } });
  const ctrl = await settingsList(a, ["parallel"]);
  assert.match(a.row("tavily", ctrl.node).textContent,
    /already has a key for Tavily \(TAVILY_API_KEY\)\. LocaLM uses it only if you say so\./);
  assert.deepEqual(a.keysSent(), []);
  a.press("Use this key", a.row("tavily", ctrl.node));
  await until(() => ctrl.read()[0] === "tavily", "the tick");
  assert.deepEqual(a.keysSent(), [{ service: "tavily", from_environment: true }]);
});

test("Remove deletes the key and unticks a service that needs one", async () => {
  const a = await app({ order: ["tavily", "exa"], keys: { tavily: "stored", exa: "stored" } });
  const ctrl = await settingsList(a, ["tavily", "exa"]);
  a.press("Remove", a.row("tavily", ctrl.node));
  await until(() => !ctrl.read().includes("tavily"), "the untick");
  a.press("Remove", a.row("exa", ctrl.node));
  await until(() => a.patches().length === 2 && !a.button("Remove", ctrl.node), "the second removal");
  assert.deepEqual(a.patches(), [{ tavily_api_key: "" }, { exa_api_key: "" }]);
  assert.deepEqual([...ctrl.read()], ["exa"]);
});

test("the sentences follow the ticks", async () => {
  const a = await app();
  const by = Object.fromEntries(ALL().map((s) => [s.id, s]));
  const lines = (ids, wikipedia) => [...a.window.searchWordsLines(ids.map((i) => by[i]), wikipedia)];
  const go = "Your search words leave this computer and go to ";
  assert.deepEqual(lines([], true), ["Only Wikipedia is searched.", ""]);
  assert.deepEqual(lines(["parallel"], true), [go + "Parallel. If it does not answer: Wikipedia.",
    "This company keeps your search words and may use them to train AI."]);
  assert.deepEqual(lines(["exa"], false), [go + "Exa only, not to Wikipedia.",
    "This company keeps your search words and may use them to train AI."]);
  assert.deepEqual(lines(["exa", "keenable"], false), [go + "Exa. If it does not answer: Keenable.",
    "These companies keep your search words and may use them to train AI. Keenable is for personal use only."]);
  assert.deepEqual(lines(["tavily", "parallel", "you"], true),
    [go + "Tavily. If it does not answer: Parallel or You.com, last Wikipedia.",
      "Parallel and You.com keep your search words and may use them to train AI. " +
      "Tavily keeps your search words and may use them to improve its products."]);
  assert.deepEqual(lines(["brave", "exa"], true), [go + "Brave. If it does not answer: Exa, last Wikipedia.",
    "Exa keeps your search words and may use them to train AI. Brave keeps your search words for up to 90 days."]);
});

test("first question: the list leaves a company out, changes the order, saves and searches", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  a.press("Choose services");
  await a.listShown();
  assert.deepEqual(a.rows(), ["parallel", "keenable", "exa", "you", "tavily", "wikipedia", "brave"]);
  assert.ok(a.row("brave").closest(".svc-advanced"));
  a.part("keenable", "tick").click();
  a.part("exa", "up").click();
  a.part("exa", "up").click();
  assert.deepEqual(a.said(), [
    "Your search words leave this computer and go to Exa. If it does not answer: Parallel or You.com, last Wikipedia.",
    "These companies keep your search words and may use them to train AI."]);
  assert.deepEqual(a.patches(), []);
  a.press("Save and search");
  await done;
  assert.deepEqual(a.patches(), [{ web_search_services: ["exa", "parallel", "you", "wikipedia"] }]);
  assert.deepEqual(a.searched(), ["vacuum"]);
  assert.equal(a.open(), false);
});

test("the x of the list goes back to the question, which still waits and can be denied", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  a.press("Choose services");
  await a.listShown();
  a.part("exa", "only").click();
  await tick(450);
  a.closeX();
  await a.showing("Allow web access?");
  await tick(450);
  assert.deepEqual(a.searched(), []);
  assert.deepEqual(a.patches(), []);
  assert.match(a.said()[0], /go to Parallel\. If it does not answer: Keenable, Exa or You\.com/);
  a.press("Deny");
  await done;
  assert.deepEqual(a.searched(), []);
  a.window.openModal("Another", () => {});
  a.closeX();
  assert.equal(a.open(), false, "the x of a later window must close it");
});

test("Escape in the list goes back too", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  a.press("Choose services");
  await a.listShown();
  a.doc.dispatchEvent(new a.window.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  await a.showing("Allow web access?");
  a.press("Allow");
  await done;
  assert.deepEqual(a.searched(), ["vacuum"]);
});

test("a later question names the new companies after a change, before it can be answered", async () => {
  const a = await app({ order: ["parallel", "exa", "wikipedia"], netMode: "ask", rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  assert.deepEqual(a.said(), ["Goes to Parallel; if it is busy, to Exa, then Wikipedia."]);
  a.press("Choose services");
  await a.listShown();
  a.part("you", "only").click();
  a.press("Save");
  await a.showing("Allow web access?");
  assert.deepEqual(a.said(), ["Goes to You.com."]);
  a.press("Allow");
  await done;
  assert.deepEqual(a.searched(), ["vacuum"]);
});

test("a key saved in the list that is then closed with x leaves its service off", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  a.press("Choose services");
  await a.listShown();
  a.typeKey("tavily", "k");
  await until(() => a.part("tavily", "tick").checked, "the tick");
  a.closeX();
  await a.showing("Allow web access?");
  assert.doesNotMatch(a.said().join(" "), /Tavily/);
  assert.deepEqual(a.patches(), []);
  a.press("Deny");
  await done;
});

const gate = () => {
  let open;
  const wait = new Promise((r) => { open = r; });
  return { wait, open };
};

test("a question that comes later in the same reply names a list changed meanwhile", async () => {
  const a = await app({ order: ["parallel"], netMode: "ask", rounds: [content(SEARCH), content(SEARCH.replace("vacuum", "dust"))] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  assert.deepEqual(a.said(), ["Goes to Parallel."]);
  a.server.order = ["you"];
  a.press("Allow");
  await until(() => a.open() && /You\.com/.test(a.body.textContent), "the second question");
  assert.deepEqual(a.said(), ["Goes to You.com."]);
  a.press("Deny");
  await done;
});

test("a question closed while the list is still being read opens no list", async () => {
  const a = await app({ rounds: [content(SEARCH)] });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  const g = gate();
  a.server.gate = g.wait;
  a.press("Choose services");
  assert.equal(a.button("Allow").disabled, true);
  a.closeX();
  await done;
  g.open();
  await tick(60);
  assert.equal(a.open(), false);
  assert.deepEqual(a.searched(), []);
  assert.deepEqual(a.patches(), []);
});

test("Don't ask again, ticked before the list was opened, still counts", async () => {
  const a = await app({ rounds: [content(SEARCH)], netMode: "ask" });
  const done = a.window.runCompletion(a.conv);
  await a.showing("Allow web access?");
  a.body.querySelector(".web-ask-remember input").checked = true;
  a.press("Choose services");
  await a.listShown();
  a.closeX();
  await a.showing("Allow web access?");
  assert.equal(a.body.querySelector(".web-ask-remember input").checked, true);
  a.press("Choose services");
  await a.listShown();
  a.press("Save and search");
  await done;
  assert.equal(await a.window.confirmWebRequest({ name: "web_search", args: { query: "x" } }, null), true);
  assert.equal(a.open(), false);
});

test("a typed key stays in its field when the test fails or another row changes", async () => {
  const a = await app({ order: ["parallel"], keyAnswer: () => jsonResp({ ok: false, reason: "busy" }) });
  const ctrl = await settingsList(a, ["parallel"]);
  const input = () => a.row("tavily", ctrl.node).querySelector('input[type="password"]');
  input().value = "long-key";
  input().dispatchEvent(new a.window.Event("input"));
  a.part("exa", "tick", ctrl.node).click();
  assert.equal(input().value, "long-key");
  a.press("Test", a.row("tavily", ctrl.node));
  await until(() => a.message("tavily", ctrl.node), "the answer");
  assert.equal(input().value, "long-key");
  assert.equal(a.doc.activeElement, input());
});

test("Settings drawn again during a key test: the new list shows the result", async () => {
  let answer;
  const a = await app({ order: ["parallel"], keyAnswer: () => new Promise((r) => { answer = r; }) });
  const old = await settingsList(a, ["parallel"]);
  a.typeKey("tavily", "k", old.node);
  await until(() => answer, "the test");
  old.node.remove();
  const ctrl = await settingsList(a, ["parallel"]);
  answer(jsonResp({ ok: true, reason: "" }));
  await until(() => ctrl.read()[0] === "tavily", "the tick");
  assert.match(a.message("tavily", ctrl.node), /^Works\./);
  assert.equal(a.window.settingsDirty(), true);
});

test("every sign and key field is named with its service", async () => {
  const a = await app({ order: ["parallel"] });
  const ctrl = await settingsList(a, ["parallel"]);
  assert.equal(a.part("exa", "up", ctrl.node).getAttribute("aria-label"), "Exa: Move up");
  assert.equal(a.part("exa", "only", ctrl.node).getAttribute("aria-label"), "Exa: Only this one");
  assert.equal(a.part("exa", "key", ctrl.node).getAttribute("aria-label"), "Exa: Paste the key here");
});

test("nothing ticked is not saved", async () => {
  const a = await app({ order: ["exa"] });
  await a.window.openServicesWindow();
  await a.listShown();
  a.part("exa", "tick").click();
  a.press("Save");
  assert.match(a.body.textContent, /Tick at least one\./);
  assert.deepEqual(a.patches(), []);
  assert.equal(a.open(), true);
});

test("the own server's address greys the services and is saved with the list", async () => {
  const a = await app({ order: ["exa", "wikipedia"] });
  await a.window.openServicesWindow();
  await a.listShown();
  const input = a.body.querySelector(".svc-own input");
  const type = (v) => { input.value = v; input.dispatchEvent(new a.window.Event("input")); };
  type("http://192.168.1.10:8080");
  assert.deepEqual(a.said(), ["Only your own server is asked."]);
  assert.ok(a.body.querySelector(".svc-rows.off[inert]"));
  type("");
  assert.equal(a.body.querySelector(".svc-rows.off"), null);
  assert.match(a.said()[0], /go to Exa/);
  type("http://192.168.1.10:8080");
  a.press("Save");
  await until(() => !a.open(), "the save");
  assert.deepEqual(a.patches(), [
    { web_search_services: ["exa", "wikipedia"], net_search_url: "http://192.168.1.10:8080" }]);
});

test("a list saved while an own server is set leaves its address alone", async () => {
  const a = await app({ order: ["exa"], ownAddress: "http://192.168.1.10:8080" });
  await a.window.openServicesWindow();
  a.server.listStatus = 500;
  assert.equal(a.body.querySelector(".svc-own input").value, "http://192.168.1.10:8080");
  a.press("Save");
  await until(() => !a.open(), "the save");
  assert.deepEqual(a.patches(), [{ web_search_services: ["exa"] }]);
});

test("a save that fails is shown and the window stays", async () => {
  const a = await app({ order: ["exa"] });
  await a.window.openServicesWindow();
  await a.listShown();
  const real = a.window.fetch;
  a.window.fetch = async (url, opts = {}) =>
    (opts.method === "PATCH" ? jsonResp({ detail: "disk full" }, 500) : real(url, opts));
  a.press("Save");
  await until(() => /Could not save: disk full/.test(a.body.textContent), "the message");
  assert.equal(a.open(), true);
  assert.equal(a.button("Save").disabled, false);
});

const NOTICE = (asked, extra = {}) => ({
  chosen: true, services: ["parallel"], wikipedia: true, answered: "", answered_label: "",
  only_wikipedia: false, asked, text: "", ...extra,
});
const gone = (id, label, reason) => ({ service: id, label, reason, got_words: false });
const BUSY = NOTICE([gone("parallel", "Parallel", "busy")]);
const ANSWERED = { answered: "exa", answered_label: "Exa" };

for (const [what, notice, opts, expected] of [
  ["busy", BUSY, {}, ["Try again", "Add a free key"]],
  ["busy, with a Tavily key", BUSY, { keys: { tavily: "stored" } }, ["Try again", "Choose services"]],
  ["a refused key though another answered", NOTICE([gone("tavily", "Tavily", "bad_key")], ANSWERED), {}, ["Change key"]],
  ["used up though another answered", NOTICE([gone("tavily", "Tavily", "used_up")], ANSWERED), {}, ["Choose services"]],
  ["answered", NOTICE([], ANSWERED), {}, []],
  ["only Wikipedia by choice", NOTICE([], { answered: "wikipedia", only_wikipedia: true }), {}, ["Search the web"]],
  ["no owner rights", BUSY, { canChange: false }, ["Try again"]],
]) {
  test(`buttons under a search's result: ${what}`, async () => {
    const a = await app({ order: ["parallel", "wikipedia"], ...opts });
    const row = a.doc.createElement("div");
    a.window.addToolEventRow(row, { tool: "search", query: "q", status: notice.answered ? "done" : "failed", notice });
    await tick(60);
    assert.deepEqual([...row.querySelectorAll(".search-offer button")].map((b) => b.textContent), expected);
  });
}

test("a search that failed at the own server offers the list", async () => {
  const a = await app({ order: ["exa"], ownAddress: "http://192.168.1.10:8080" });
  const row = a.doc.createElement("div");
  a.window.addToolEventRow(row, { tool: "search", query: "q", status: "failed", error: "no answer" });
  await tick(60);
  assert.ok(row.querySelector(".search-offer + .msg-meta"), "the button stands above the card's copy line");
  a.press("Choose services", row);
  await a.listShown();
  assert.equal(a.body.querySelector(".svc-own input").value, "http://192.168.1.10:8080");
  assert.ok(a.body.querySelector(".svc-rows.off"));
});

test("Change key opens the list at that service", async () => {
  const a = await app({ order: ["tavily"], keys: { tavily: "stored" } });
  const row = a.doc.createElement("div");
  a.window.appendSearchOffer(row, { tool: "search", status: "done",
    notice: NOTICE([gone("tavily", "Tavily", "bad_key")], ANSWERED) });
  await tick(60);
  a.press("Change key", row);
  await a.listShown();
  assert.equal(a.row("tavily").querySelector("details").open, true);
  a.typeKey("tavily", "new");
  await until(() => a.message("tavily"), "the answer");
  assert.equal(a.message("tavily"), "Works. The key is stored on this computer.");
});

test("free key: a key that works puts Tavily first, and Try again repeats the search", async () => {
  const a = await app({ order: ["parallel", "wikipedia"] });
  let repeated = 0;
  await a.window.openFreeKeySteps(() => { repeated += 1; });
  assert.equal(a.title(), "Add a free key");
  const link = a.body.querySelector("a");
  assert.equal(link.href, "https://tavily.example/keys");
  assert.equal(link.rel, "noopener");
  a.press("Test and save");
  assert.match(a.body.textContent, /Paste the key first\./);
  a.body.querySelector('input[type="password"]').value = "k";
  a.press("Test and save");
  await until(() => a.button("Try again"), "the new button");
  assert.deepEqual(a.keysSent(), [{ service: "tavily", key: "k" }]);
  assert.deepEqual(a.patches(), [{ web_search_services: ["tavily", "parallel", "wikipedia"] }]);
  assert.equal(repeated, 0);
  a.press("Try again");
  assert.equal(repeated, 1);
  assert.equal(a.open(), false);
});

test("free key: a window closed during the test saves no choice", async () => {
  let answer;
  const a = await app({ order: ["parallel"], keyAnswer: () => new Promise((r) => { answer = r; }) });
  await a.window.openFreeKeySteps();
  a.body.querySelector('input[type="password"]').value = "k";
  a.press("Test and save");
  await until(() => answer, "the test");
  a.closeX();
  answer(jsonResp({ ok: true, reason: "" }));
  await tick(80);
  assert.deepEqual(a.patches(), []);
  assert.equal(a.open(), false);
});

test("free key: a refused key saves nothing; Other services comes back with x", async () => {
  const a = await app({ order: ["parallel"], keyAnswer: () => jsonResp({ ok: false, reason: "bad_key" }) });
  await a.window.openFreeKeySteps(() => {});
  a.body.querySelector('input[type="password"]').value = "k";
  a.press("Test and save");
  await until(() => /does not accept this key/.test(a.body.textContent), "the refusal");
  assert.deepEqual(a.patches(), []);
  a.press("Other services");
  await a.listShown();
  a.closeX();
  await a.showing("Add a free key");
});

test("coder: the list from the question is saved and the search approved", async () => {
  const a = await app();
  const posted = [];
  const real = a.window.fetch;
  a.window.fetch = async (url, opts = {}) => {
    if (!String(url).endsWith("/confirm")) return real(url, opts);
    posted.push(JSON.parse(opts.body));
    return jsonResp({});
  };
  const session = { info: { id: "sid1" }, confirmCards: new Map() };
  const card = a.window.buildConfirmCard(session, {
    type: "confirm_request", confirm_id: "c1", tool: "web_search", args: { query: "q" }, diff: null, exact: true,
    search_offer: { choice_needed: true, wikipedia: true, services: ALL().slice(0, 4) },
  });
  const feed = a.window.document.createElement("div");
  feed.append(card);
  a.press("Choose services", card);
  await a.listShown();
  a.part("parallel", "tick").click();
  a.closeX();
  assert.deepEqual(posted, []);
  a.press("Choose services", card);
  await a.listShown();
  a.part("parallel", "tick").click();
  a.press("Save and search");
  await until(() => posted.length, "the answer");
  assert.deepEqual(a.patches(), [{ web_search_services: ["keenable", "exa", "you", "wikipedia"] }]);
  assert.deepEqual(posted, [{ confirm_id: "c1", approved: true, always_allow: false, search_choice: "all" }]);
  assert.match(a.said(feed.querySelector(".answer"))[0], /go to Keenable\. If it does not answer: Exa or You\.com, last Wikipedia\./);
});

test("coder: the list closed while it is being saved approves nothing", async () => {
  const a = await app();
  const session = { info: { id: "sid1" }, confirmCards: new Map() };
  const card = a.window.buildConfirmCard(session, {
    type: "confirm_request", confirm_id: "c1", tool: "web_search", args: { query: "q" }, diff: null, exact: true,
    search_offer: { choice_needed: true, wikipedia: true, services: ALL().slice(0, 4) },
  });
  a.press("Choose services", card);
  await a.listShown();
  const g = gate();
  a.server.saveGate = g.wait;
  a.press("Save and search");
  a.closeX();
  g.open();
  await until(() => a.server.order.length, "the save");
  await tick(80);
  assert.equal(a.calls.some((c) => c.url.endsWith("/confirm")), false);
  assert.equal(card.classList.contains("answered"), false);
});

test("coder: a search that failed at the own server offers the list", async () => {
  const a = await app({ order: ["exa"], ownAddress: "http://192.168.1.10:8080" });
  const card = a.window.document.createElement("div");
  a.window.handleCoderEvent({ info: { id: "s1" }, busy: true, confirmCards: new Map(), pendingCards: [], feedEl: card },
    { type: "tool_result", tool: "web_search", call_id: "k1", ok: false, summary: "ERROR", output: "x" });
  await tick(60);
  assert.deepEqual([...card.querySelectorAll(".search-offer button")].map((b) => b.textContent), ["Choose services"]);
});

test("coder: a search's result says who was busy and offers help, a reason never as markup", async () => {
  const a = await app({ order: ["parallel"] });
  const card = a.window.document.createElement("div");
  const s = { info: { id: "s1" }, busy: true, confirmCards: new Map(), pendingCards: [], feedEl: card };
  a.window.handleCoderEvent(s, { type: "tool_result", tool: "web_search", call_id: "k1", ok: false,
    summary: "ERROR", output: "", notice: { ...BUSY, text: "<img src=x>", asked: [gone("parallel", "<b>P</b>", "bad_key")] } });
  await tick(60);
  assert.equal(card.querySelector(".search-offer img, .search-offer b"), null);
  assert.match(card.querySelector(".search-offer").textContent, /<b>P<\/b> does not accept your key any more\./);
  assert.deepEqual([...card.querySelectorAll(".search-offer button")].map((b) => b.textContent), ["Change key"]);
});

const JOBS_JS = join(dirname(fileURLToPath(import.meta.url)), "..", "localm", "plugins", "builtin",
  "jobs", "static", "jobs.js");

/** The Jobs page inside the app *a*; *results* are its first job's runs. */
async function jobsPage(a, results = []) {
  const real = a.window.fetch;
  const made = [];
  const ran = [];
  a.window.fetch = async (url, opts = {}) => {
    const path = String(url);
    if (path === "/api/jobs" && opts.method === "POST") { made.push(JSON.parse(opts.body)); return jsonResp({}); }
    if (path === "/api/jobs") return jsonResp({ jobs: [{ id: "j1", name: "News", task_kind: "chat",
      schedule_kind: "interval", schedule: 3600, when: { kind: "minutes", minutes: 60 }, enabled: true, prompt: "p" }] });
    if (path.endsWith("/run")) { ran.push(path); return jsonResp({ status: "ok" }); }
    if (path.endsWith("/results")) return jsonResp({ results });
    return real(url, opts);
  };
  Object.assign(global, { window: a.window, document: a.doc, fetch: a.window.fetch });
  const mod = await import(pathToFileURL(JOBS_JS).href + `?t=${Date.now()}_${Math.random()}`);
  await mod.register({ toast: () => {}, authHeaders: () => ({}), warnOnModelPick: () => {},
    modelOptionText: (m) => m.name });
  a.window.onViewShown("jobs");
  const view = a.doc.getElementById("view-jobs");
  await until(() => view.querySelector("#jobs-web").textContent, "the line about web search");
  return {
    made, ran, view,
    line: () => view.querySelector("#jobs-web").textContent,
    add: () => {
      view.querySelector("#jobs-name").value = "Digest";
      view.querySelector("#jobs-prompt").value = "What is new?";
      view.querySelector("#jobs-add").click();
    },
  };
}

test("jobs: the form says who gets the words; adding without a choice asks, x adds nothing", async () => {
  const a = await app();
  const page = await jobsPage(a);
  assert.equal(page.line(), "Web search: Only Wikipedia is searched.Choose services");
  page.add();
  await a.showing("Allow web access?");
  assert.equal(a.body.querySelector("p").textContent, "This job may search the web.");
  assert.equal(a.button("Deny"), undefined);
  assert.equal(a.body.querySelector(".web-ask-remember"), null);
  a.closeX();
  await tick(450);
  assert.deepEqual(page.made, []);
  assert.equal(page.view.querySelector("#jobs-name").value, "Digest");
  page.add();
  await a.showing("Allow web access?");
  a.press("Allow");
  await until(() => page.made.length, "the job");
  assert.equal(page.made[0].name, "Digest");
  assert.deepEqual(a.server.order, ["parallel", "keenable", "exa", "you", "wikipedia"]);
  await until(() => /Goes to Parallel/.test(page.line()), "the new line");
});

test("jobs: with a choice, without owner rights or for a coder job nothing is asked", async () => {
  for (const opts of [{ order: ["exa"] }, { canChange: false }]) {
    const a = await app(opts);
    const page = await jobsPage(a);
    page.add();
    await until(() => page.made.length, "the job");
    assert.equal(a.open(), false);
  }
  const a = await app();
  const page = await jobsPage(a);
  const kind = page.view.querySelector("#jobs-task");
  kind.value = "coder";
  kind.dispatchEvent(new a.window.Event("change"));
  await until(() => !page.line(), "no line for a coder job");
  page.add();
  await until(() => page.made.length, "the job");
  assert.equal(a.open(), false);
});

test("jobs: a run says who answered; only the newest has the button, which asks and runs again", async () => {
  const a = await app();
  const only = NOTICE([], { chosen: false, answered: "wikipedia", only_wikipedia: true });
  const run = (...notices) => ({ status: "ok", output: "out", finished: 1700003600, web_search: "text",
    ...(notices.length ? { web_notices: notices } : {}) });
  const page = await jobsPage(a, [run(NOTICE([], ANSWERED), only), run(NOTICE([], ANSWERED)), run()]);
  a.press("Results", page.view);
  await until(() => page.view.querySelectorAll(".job-result .search-offer button").length, "the button");
  const items = [...page.view.querySelectorAll(".job-result")];
  assert.match(items[0].textContent, /Only Wikipedia was searched, because no search service is switched on\./);
  assert.match(items[1].textContent, /Answered by Exa\./);
  assert.equal(items[2].querySelector(".search-offer"), null);
  assert.equal(page.view.querySelectorAll(".job-result .search-offer button").length, 1);
  a.press("Search the web", items[0]);
  await a.showing("Allow web access?");
  assert.deepEqual(page.ran, []);
  a.press("Allow");
  await until(() => page.ran.length, "the run");
});
