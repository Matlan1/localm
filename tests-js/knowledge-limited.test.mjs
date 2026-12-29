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
    assert.deepEqual([p.$("kb-embed-row").hidden, p.$("kb-new").hidden, p.$("kb-embed-choice").hidden],
      [may !== "all", may === "search", may === "search"]);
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
  win.showKeyChange({ id: "a", name: "phone", scopes: ["chat", "rag:add"] });
  assert.equal($("key-knowledge-note").hidden, false);
  assert.match($("key-knowledge-note").textContent, /"Search and add" changes only what this key added/);
  box("rag:add").click();
  assert.equal($("key-change-ends").hidden, false);
  box("rag").click();
  assert.equal($("key-change-ends").hidden, true, "the wider right includes it");
});
