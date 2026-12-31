// SPDX-License-Identifier: AGPL-3.0-or-later
// The list of collections stands on the Knowledge page once, however many redraws overlap: the
// page draws it when it is opened, again when its language has loaded, and after each change.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const settle = async (n = 10) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const ok = (body) => ({ ok: true, status: 200, statusText: "", headers: { get: () => null }, text: async () => "", json: async () => body });
const failed = { ...ok({}), ok: false, status: 500, statusText: "broken" };
const listed = (name) => ok({ collections: [{ name, n_docs: 1, n_chunks: 1, has_vectors: false }] });

/** The page with *n* redraws that wait. A redraw asks for the embedding model first and for the
 *  list once it has that; asks(...) lets the named redraws go on and returns their questions for
 *  the list. The one of the chat's settings comes before that and is not among them. */
async function redraws(n) {
  let racing = false;
  const waiting = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => {
    const u = String(url);
    if (racing && u.endsWith("/api/rag/embedding")) return new Promise((go) => { waiting.push({ go }); });
    if (racing && u.endsWith("/api/rag/collections")) return new Promise((go) => { waiting.push({ go, list: true }); });
    if (u.endsWith("/api/rag/collections")) return listed("before");
    if (u.endsWith("/api/capabilities")) return ok({ knowledge: "all", plugins: [{ name: "rag", active: true }], core: {}, may: {} });
    return ok({ status: "ready", model: "m", internal: [], models: [] });
  } });
  await settle(30);
  await win.refreshKnowledgePage();
  racing = true;
  const runs = Array.from({ length: n }, () => win.refreshKnowledgePage());
  await settle();
  const names = () => [...win.document.querySelectorAll("#kb-table tbody .name")].map((x) => x.textContent);
  return { win, runs, waiting, names, tables: () => win.document.querySelectorAll("#kb-table table").length,
    status: () => win.document.querySelector("#kb-table").textContent };
}

async function asks(page, ...redraws) {
  const waiting = page.waiting.filter((w) => !w.list), before = page.waiting.length;
  for (const i of redraws) waiting[i].go(ok({ status: "ready", model: "m", internal: [] }));
  await settle();
  return page.waiting.slice(before).filter((w) => w.list);
}

test("three redraws at once leave the list there once", async () => {
  const page = await redraws(3);
  const lists = await asks(page, 0, 1, 2);
  assert.ok(lists.length);
  lists.forEach((w) => w.go(listed("now")));
  await Promise.all(page.runs);
  assert.equal(page.tables(), 1);
  assert.deepEqual(page.names(), ["now"]);
});

for (const [what, late] of [["an earlier answer", listed("old")], ["an earlier failure", failed]]) {
  test(`${what} that comes last does not take the place of the latest one`, async () => {
    const page = await redraws(1);
    const [first] = await asks(page, 0);
    const second = page.win.refreshKnowledgePage();
    await settle();
    assert.deepEqual(page.names(), ["before"], "what is there stays until the new list has come");
    (await asks(page, 1))[0].go(listed("new"));
    await second;
    first.go(late);
    await settle();
    assert.equal(page.tables(), 1);
    assert.deepEqual(page.names(), ["new"]);
    assert.doesNotMatch(page.status(), /broken/);
  });
}

test("a failure of the latest one is told in the place of the list", async () => {
  const page = await redraws(1);
  (await asks(page, 0))[0].go(failed);
  await page.runs[0];
  assert.equal(page.tables(), 0);
  assert.match(page.status(), /broken/);
});
