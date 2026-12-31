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

/** The page with *n* redraws that all wait for the list; answer(i, response) lets redraw i go on. */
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

const embedding = (page) => page.waiting.filter((w) => !w.list);
const lists = (page) => page.waiting.filter((w) => w.list);
const ready = ok({ status: "ready", model: "m", internal: [] });

test("three redraws at once leave the list there once", async () => {
  const page = await redraws(3);
  embedding(page).forEach((w) => w.go(ready));
  await settle();
  lists(page).forEach((w) => w.go(listed("now")));
  await Promise.race([Promise.all(page.runs), settle(60)]);
  assert.equal(page.tables(), 1);
  assert.deepEqual(page.names(), ["now"]);
});

for (const [what, late] of [["an earlier answer", listed("old")], ["an earlier failure", failed]]) {
  test(`${what} that comes last does not take the place of the latest one`, async () => {
    const page = await redraws(1);
    embedding(page)[0].go(ready);
    await settle();
    const first = lists(page)[0];
    const second = page.win.refreshKnowledgePage();
    await settle();
    assert.deepEqual(page.names(), ["before"], "what is there stays until the new list has come");
    embedding(page)[1].go(ready);
    await settle();
    lists(page).at(-1).go(listed("new"));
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
  embedding(page)[0].go(ready);
  await settle();
  lists(page)[0].go(failed);
  await page.runs[0];
  assert.equal(page.tables(), 0);
  assert.match(page.status(), /broken/);
});
