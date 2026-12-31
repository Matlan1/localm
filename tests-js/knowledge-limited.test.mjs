// SPDX-License-Identifier: AGPL-3.0-or-later
// The Knowledge page of a key that may only search, one that changes only what it added,
// and one without a limit; and the boxes for these rights in the form of a key.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const ok = (body) => ({ ok: true, status: 200, statusText: "", headers: { get: () => null }, text: async () => "", json: async () => body });
const row = (name, own) => ({ name, own, n_docs: 2, n_chunks: 2, has_vectors: false, corrupt: true, chunks_bad_lines: 1 });
const DOCS = [{ path: "upload:theirs.md", chunks: 1, own: false }, { path: "upload:mine.md", chunks: 1, own: true }];

async function page(knowledge, may = {}) {
  const sent = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    if (opts.method && opts.method !== "GET") sent.push([u, JSON.parse(opts.body || "null")]);
    if (u.endsWith("/api/capabilities")) return ok({ knowledge, plugins: [{ name: "rag", active: true }], core: { chat: true }, may: {}, fs_access: "host" });
    if (u.endsWith("/gone")) return ok({ folders: [], docs: ["D:/a.md", "D:/b.md"], unsure: [] });
    if (u.endsWith("/remove-gone")) return ok({ removed: 1, kept: [] });
    if (u.endsWith("/api/rag/collections/kb")) {
      return ok({ ...row("kb", false), ...may, n_missing: 2, docs: [...DOCS, { path: "D:/a.md", chunks: 1, own: true }, { path: "D:/b.md", chunks: 1, own: false }] });
    }
    if (u.endsWith("/api/rag/collections")) return ok({ collections: [{ ...row("kb", false), ...may }, { ...row("made here", true), ...may }] });
    if (u.endsWith("/api/rag/embedding")) return ok({ status: "ready", model: "m", internal: [], registered: [] });
    return ok({});
  } });
  await settle();
  runScript(win, "refreshPluginCommands();");
  await settle();
  await win.refreshKnowledgePage();
  await settle();
  const $ = (id) => win.document.getElementById(id);
  const labels = (box) => [...box.querySelectorAll("button")].map((b) => b.textContent);
  return { win, $, sent, labels, rows: () => [...win.document.querySelectorAll("#kb-table tbody tr")].map(labels) };
}

const COLLECTION = {
  all: [["Repair", "Add documents", "Compute", "Search", "Info", "Delete"], ["Repair", "Add documents", "Compute", "Search", "Info", "Delete"]],
  add: [["Add documents", "Search", "Info"], ["Add documents", "Search", "Info", "Delete"]],
  search: [["Search", "Info"], ["Search", "Info"]],
};

for (const may of ["all", "add", "search"]) {
  test(`a key that may "${may}" is offered just that`, async () => {
    const p = await page(may);
    const plain = (l) => l.toLowerCase().replace(/[^a-z]/g, "");
    const kinds = (list) => list.map(plain).map((l) => ["repair", "compute", "add", "search", "info", "delete"].find((k) => l.startsWith(k)) ?? l);
    assert.deepEqual(p.rows().map(kinds), COLLECTION[may].map(kinds));
    assert.deepEqual(["kb-embed-card", "kb-rerank-card", "kb-embed-choice", "kb-new"].map((id) => p.$(id).hidden),
      [may !== "all", may !== "all", may !== "all", may === "search"]);
    runScript(p.win, 'kbInfoModal("kb");');
    await settle();
    const removable = [...p.$("modal-body").querySelectorAll(".kb-file button")].map((b) => b.getAttribute("aria-label").split(": ")[1].split(",")[0]);
    assert.deepEqual(removable, { all: ["theirs.md", "mine.md", "a.md", "b.md"], add: ["mine.md", "a.md"], search: [] }[may]);
    const gone = [...p.$("modal-body").querySelectorAll(".kb-folder button")];
    assert.equal(gone.length, may === "search" ? 0 : 1);
    if (!gone.length) return;
    gone[0].click();
    await settle();
    [...p.$("modal-body").querySelectorAll("button"), ...p.win.document.querySelectorAll("#modal button")]
      .find((b) => b.textContent === gone[0].textContent && b !== gone[0]).click();
    await settle();
    assert.deepEqual(p.sent.filter(([u]) => u.endsWith("/remove-gone")).map(([, b]) => b.docs),
      [may === "all" ? ["D:/a.md", "D:/b.md"] : ["D:/a.md"]]);
  });
}

for (const right of ["all", "add"]) {
  test(`a key with "${right}" that may only read a collection is offered only to read it`, async () => {
    const p = await page(right, { may_write: false, dim_mismatch: true });
    assert.deepEqual(p.rows().map((r) => r.map((l) => l.replace(/[^a-z]/gi, "").toLowerCase())), [["search", "info"], ["search", "info"]]);
    assert.equal(p.$("kb-new").hidden, false, "it can still make one of its own");
    assert.doesNotMatch(p.win.document.querySelector("#kb-table .corrupt-badge").title, /Repair/i);
    const drop = new p.win.Event("dragover", { cancelable: true });
    p.win.document.querySelector("#kb-table tbody tr").dispatchEvent(drop);
    assert.equal(drop.defaultPrevented, false, "nothing can be dropped onto it");
    runScript(p.win, 'kbInfoModal("kb");');
    await settle();
    assert.match(p.$("modal-body").textContent, /theirs\.md/);
    assert.deepEqual(p.labels(p.$("modal-body")), []);
    assert.doesNotMatch(p.$("modal-body").textContent, /in its row/, "no word of a button it has not");
  });
}

test("a file saved under another name is told in the log", async () => {
  const p = await page("add");
  const fetchBefore = p.win.fetch;
  const events = [{ type: "saved_as", name: "plan.md", saved: "plan (2).md", taken: true },
    { type: "saved_as", name: "a.env", saved: "a (12ab).env", taken: false },
    { type: "line", text: "done: 2 added" }, { type: "end", status: "done" }];
  const text = events.map((e, i) => `data: ${JSON.stringify({ ...e, seq: i + 1 })}\n\n`).join("");
  p.win.fetch = async (url, opts) => {
    if (String(url).includes("/upload")) return ok({ job_id: "j1" });
    if (String(url).includes("/api/jobs/j1/events")) return new Response(text);
    return fetchBefore(url, opts);
  };
  p.win.__files = [new p.win.File(["bicycles"], "plan.md")];
  runScript(p.win, 'uploadAndIndexFiles("kb", window.__files);');
  await new Promise((r) => setTimeout(r, 300));
  const log = p.$("kb-log").textContent;
  assert.match(log, /plan\.md is there already\. Yours was saved as plan \(2\)\.md\./);
  assert.match(log, /a\.env was saved as a \(12ab\)\.env\./);
  assert.match(log, /done: 2 added/);
});

test("a key that adds uploads from its device, also where the disk of the server is open to it", async () => {
  const p = await page("add");
  p.win.eval("window.__picked = 0; document.addEventListener('click', (e) => { if (e.target.type === 'file') window.__picked++; }, true);");
  runScript(p.win, 'kbAddDocs("kb");');
  await settle();
  assert.equal(p.win.__picked, 1);
});

test("the form of a key has the two smaller rights and says what each may change", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => ok(String(url) === "/v1/keys"
    ? { is_owner: true, presets: [], keys: [{ id: "a", name: "phone", scopes: ["chat", "rag"], can_chat: true }] } : {}) });
  await settle();
  await win.refreshKeysPanel();
  const $ = (id) => win.document.getElementById(id);
  const box = (s) => win.document.querySelector(`.key-scope-cb[value="${s}"]`);
  assert.deepEqual(["rag", "rag:add", "rag:search"].map((s) => box(s).parentElement.textContent.trim()),
    ["Knowledge (RAG)", "Knowledge: search and add", "Knowledge: search only"]);
  assert.equal($("key-knowledge-note").hidden, true);
  assert.equal($("key-coder-note").hidden, true);
  box("coder:full").click();
  assert.equal($("key-coder-note").hidden, false);
  assert.match($("key-coder-note").textContent, /With Coder \(full\) this key can read every file on this computer/);
  box("coder:full").click();
  assert.equal($("key-coder-note").hidden, true);
  win.showKeyChange({ id: "a", name: "phone", scopes: ["chat", "rag:add"] });
  assert.equal($("key-knowledge-note").hidden, false);
  assert.match($("key-knowledge-note").querySelector(".setting-short-text").textContent, /^Only "Knowledge" may change what others added\.$/);
  assert.match($("key-knowledge-note").textContent, /"Knowledge: search and add" changes only what this key added/);
  box("rag:add").click();
  assert.equal($("key-change-ends").hidden, false);
  box("rag").click();
  assert.equal($("key-change-ends").hidden, true, "the wider right includes it");
});

/** The Info window of a collection whose server keeps *access* and answers a change with it. */
async function info(access, refuse) {
  const sent = [];
  let now = access;
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    if (u.endsWith("/api/capabilities")) return ok({ knowledge: "all", plugins: [{ name: "rag", active: true }], core: {}, may: {}, fs_access: "host" });
    if (u.endsWith("/access")) {
      const { who, keys, before } = JSON.parse(opts.body);
      sent.push([opts.method, who, keys]);
      assert.deepEqual(before, now, "the server is told what the page showed");
      if (refuse) return { ...ok(refuse), ok: false, status: 409 };
      const told = now.keys.map((k) => ({ ...k, may: who === "all" ? "write" : who === "keys" && keys[k.id] || null }));
      now = { who: who === "keys" && !Object.keys(keys).length ? "owner" : who, keys: told };
      return ok({ access: now });
    }
    if (u.endsWith("/api/rag/collections/kb")) return ok({ ...row("kb", false), docs: DOCS, access: now });
    if (u.endsWith("/api/rag/collections")) return ok({ collections: [{ ...row("kb", false), access: now }] });
    if (u.endsWith("/api/rag/embedding")) return ok({ status: "ready", model: "m", internal: [], registered: [] });
    return ok({});
  } });
  await settle();
  runScript(win, "refreshPluginCommands();");
  await settle();
  await win.refreshKnowledgePage();
  await settle();
  runScript(win, 'kbInfoModal("kb");');
  await settle();
  const body = win.document.getElementById("modal-body");
  const fields = () => [...body.querySelectorAll(".key-scope")].map((l) => [l.textContent.trim(), l.querySelector("input").checked]);
  const click = async (label) => {
    [...body.querySelectorAll(".key-scope")].find((l) => l.textContent.trim() === label).querySelector("input").click();
    await settle();
  };
  const keyRow = (name) => [...body.querySelectorAll(".kb-access-key")].find((r) => r.querySelector(".key-scope").textContent.trim() === name);
  const beside = (name) => {
    const choice = keyRow(name).querySelector("select");
    return [choice && choice.selectedOptions[0].textContent, keyRow(name).querySelector("span")?.textContent || ""];
  };
  const choose = async (name, may) => {
    const choice = keyRow(name).querySelector("select");
    choice.value = may;
    choice.dispatchEvent(new win.Event("change"));
    await settle();
  };
  return { win, body, sent, fields, click, beside, choose, badge: () => win.document.querySelector("#kb-table .kb-who")?.textContent };
}

const KEYS = [{ id: "1", name: "phone", right: "rag", may: "write" }, { id: "2", name: "laptop", right: "rag", may: "write" }];
const answers = (on) => ["All keys with access to Knowledge", "Only me", "Selected keys only"].map((l, i) => [l, i === on]);

test("the owner chooses who may use a collection, and each click counts", async () => {
  const p = await info({ who: "all", keys: KEYS });
  assert.match(p.body.textContent, /Access to this collection/);
  assert.deepEqual(p.fields(), answers(0));
  assert.equal(p.badge(), undefined);
  await p.click("Selected keys only");
  assert.deepEqual(p.fields(), [...answers(2), ["phone", true], ["laptop", true]], "nobody is shut out by this click");
  assert.equal(p.badge(), "only 2 keys");
  await p.click("phone");
  assert.deepEqual(p.fields(), [...answers(2), ["phone", false], ["laptop", true]]);
  assert.equal(p.badge(), "only 1 key");
  await p.click("Only me");
  assert.deepEqual(p.fields(), answers(1));
  assert.equal(p.badge(), "only me");
  assert.match(p.body.textContent, /This collection stays hidden from all other keys/);
  assert.deepEqual(p.sent, [["PUT", "keys", { 1: "write", 2: "write" }], ["PUT", "keys", { 2: "write" }], ["PUT", "owner", {}]]);
});

test("beside each selected key stands what it may do, and what its own right makes of it", async () => {
  const p = await info({ who: "keys", keys: [...KEYS, { id: "3", name: "tablet", right: "rag:add", may: "write" },
    { id: "4", name: "kitchen", right: "rag:search", may: null }, { id: "5", name: "old kitchen", right: "rag:search", may: "read" },
    { id: "6", name: "radio", right: null, may: "write" }, { id: "7", name: "guest", right: "rag", may: null }] });
  assert.deepEqual(p.beside("phone"), ["read and write", ""]);
  assert.deepEqual(p.beside("tablet"), ["read and write", "changes only what was added with it"]);
  assert.deepEqual(p.beside("old kitchen"), [null, 'only reads: its right is "Knowledge: search only"']);
  assert.deepEqual(p.beside("radio"), [null, "has no access to Knowledge now"]);
  assert.deepEqual(p.beside("guest"), [null, ""], "no choice before it is selected");
  assert.match(p.body.textContent, /Write means add, replace and remove, as far as the key's own right goes\./);
  assert.equal(p.body.querySelector("select").getAttribute("aria-label"), "phone: access");
  await p.choose("phone", "read");
  assert.deepEqual(p.beside("phone"), ["read", ""]);
  await p.choose("tablet", "read");
  assert.deepEqual(p.beside("tablet"), ["read", ""], "it changes nothing there");
  await p.click("guest");
  assert.deepEqual(p.beside("guest"), ["read and write", ""]);
  await p.click("kitchen");
  assert.deepEqual(p.beside("kitchen"), [null, 'only reads: its right is "Knowledge: search only"']);
  const kept = { 1: "read", 2: "write", 3: "read", 5: "read", 6: "write" };
  assert.deepEqual(p.sent.at(-1), ["PUT", "keys", { ...kept, 7: "write", 4: "read" }]);
});

test("a change that did not go through is told, and the page shows what still holds", async () => {
  for (const [refusal, told] of [[{ detail: "Nothing was changed for 'kb'" }, /Not changed: Nothing was changed for 'kb'/],
    [{ reason: "changed_elsewhere", detail: "in English" }, /Not changed: The access was changed elsewhere in the meantime\./]]) {
    const p = await info({ who: "all", keys: KEYS }, refusal);
    await p.click("Only me");
    assert.deepEqual(p.fields(), answers(0));
    assert.equal(p.badge(), undefined);
    assert.match(p.win.document.body.textContent, told);
  }
});

test("without a key there is no question", async () => {
  assert.doesNotMatch((await info(null)).body.textContent, /Access to this/);
});
