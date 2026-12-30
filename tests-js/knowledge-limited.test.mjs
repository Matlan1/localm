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

async function page(knowledge) {
  const sent = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    if (opts.method && opts.method !== "GET") sent.push([u, JSON.parse(opts.body || "null")]);
    if (u.endsWith("/api/capabilities")) return ok({ knowledge, plugins: [{ name: "rag", active: true }], core: { chat: true }, may: {}, fs_access: "host" });
    if (u.endsWith("/gone")) return ok({ folders: [], docs: ["D:/a.md", "D:/b.md"], unsure: [] });
    if (u.endsWith("/remove-gone")) return ok({ removed: 1, kept: [] });
    if (u.endsWith("/api/rag/collections/kb")) {
      return ok({ ...row("kb", false), n_missing: 2, docs: [...DOCS, { path: "D:/a.md", chunks: 1, own: true }, { path: "D:/b.md", chunks: 1, own: false }] });
    }
    if (u.endsWith("/api/rag/collections")) return ok({ collections: [row("kb", false), row("made here", true)] });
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
      const { who, keys } = JSON.parse(opts.body);
      sent.push([opts.method, who, keys]);
      if (refuse) return { ...ok({ detail: refuse }), ok: false, status: 409 };
      const told = now.keys.map((k) => ({ ...k, may: who === "all" || who === "keys" && keys.includes(k.id) }));
      now = { who: who === "keys" && !keys.length ? "owner" : who, keys: told };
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
  return { win, body, sent, fields, click, badge: () => win.document.querySelector("#kb-table .kb-who")?.textContent };
}

const KEYS = [{ id: "1", name: "phone", may: true }, { id: "2", name: "laptop", may: true }];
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
  assert.deepEqual(p.sent, [["PUT", "keys", ["1", "2"]], ["PUT", "keys", ["2"]], ["PUT", "owner", []]]);
});

test("a change that did not go through is told, and the page shows what still holds", async () => {
  const p = await info({ who: "all", keys: KEYS }, "Nothing was changed for 'kb'");
  await p.click("Only me");
  assert.deepEqual(p.fields(), answers(0));
  assert.equal(p.badge(), undefined);
  assert.match(p.win.document.body.textContent, /Not changed: Nothing was changed for 'kb'/);
});

test("without a key there is no question", async () => {
  assert.doesNotMatch((await info(null)).body.textContent, /Access to this/);
});
