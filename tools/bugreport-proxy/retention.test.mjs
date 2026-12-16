// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Tests for the retention sweep of the localm proxy Worker, with an in-memory R2 bucket
// and GitHub stubbed. Run: node --test tools/bugreport-proxy/retention.test.mjs

import { test } from "node:test";
import assert from "node:assert/strict";
import worker from "./worker.js";
import { retentionSweep, GRACE_DAYS, MAX_LOOKUPS } from "./retention.js";
import { makeBucket } from "./r2-stub.mjs";
import { makeD1 } from "./d1-stub.mjs";
import { reserve } from "./quota.js";

const DAY = 86400000;
const NOW = Date.parse("2026-12-20T12:00:00Z");
const key = (i) => i.toString(16).padStart(32, "0");
const iso = (ms) => new Date(ms).toISOString();

function seed(bucket, { rid, issue, keys, createdAgo = 30, missingAgo = null, uploadedAgo = 30 }) {
  for (const k of keys) {
    bucket.store.set(`a/${k}`, {
      bytes: new Uint8Array([1]), httpMetadata: { contentType: "image/png" }, customMetadata: {},
      uploaded: new Date(NOW - uploadedAgo * DAY),
    });
  }
  bucket.store.set(`i/${rid}`, {
    bytes: new Uint8Array(), httpMetadata: {}, uploaded: new Date(NOW - createdAgo * DAY),
    customMetadata: {
      keys: keys.join(","), created: iso(NOW - createdAgo * DAY), issue: issue === null ? "" : String(issue),
      missing_since: missingAgo === null ? "" : iso(NOW - missingAgo * DAY),
    },
  });
}

function github(world) {
  const calls = [];
  const impl = async (url) => {
    const u = String(url);
    calls.push(u);
    if (world.throwOn && world.throwOn(u)) throw new Error("network down");
    if (u.endsWith("/repos/Matlan1/localm")) return new Response("{}", { status: world.repoStatus ?? 200 });
    if (u.includes("/issues?state=closed")) {
      if ((world.listStatus ?? 200) !== 200) return new Response("{}", { status: world.listStatus });
      if (world.closedPages) {
        const p = Number(/[?&]page=(\d+)/.exec(u)[1]);
        return new Response(JSON.stringify(world.closedPages[p - 1] || []), { status: 200 });
      }
      return new Response(JSON.stringify(world.closed || []), { status: 200 });
    }
    if (u.includes("/issues?state=all")) {
      if ((world.allStatus ?? 200) !== 200) return new Response("{}", { status: world.allStatus });
      const page = Number(/[?&]page=(\d+)/.exec(u)[1]);
      return new Response(JSON.stringify((world.allIssues || []).slice((page - 1) * 100, page * 100)), { status: 200 });
    }
    const m = /\/issues\/(\d+)$/.exec(u);
    if (m) {
      const it = (world.issues || {})[m[1]];
      if (!it) return new Response("{}", { status: 404 });
      return new Response(JSON.stringify({ number: Number(m[1]), state: it.state, closed_at: it.closed_at ?? null }), { status: it.status ?? 200 });
    }
    return new Response("{}", { status: 500 });
  };
  return { calls, impl };
}

async function sweep(bucket, world, now = NOW, extra = {}) {
  const gh = github(world);
  const orig = globalThis.fetch;
  globalThis.fetch = gh.impl;
  const origLog = console.log;
  const origError = console.error;
  console.log = () => {};
  console.error = () => {};
  try {
    const status = await retentionSweep({ ATTACHMENTS: bucket, TARGET_REPO: "Matlan1/localm", ...extra }, "tok", now);
    return { status, calls: gh.calls };
  } finally { globalThis.fetch = orig; console.log = origLog; console.error = origError; }
}

const has = (bucket, k) => bucket.store.has(k);

test("grace is 7 days", () => { assert.equal(GRACE_DAYS, 7); });

test("an open issue keeps its pictures and its record", async () => {
  const b = makeBucket();
  seed(b, { rid: "r1", issue: 5, keys: [key(1)] });
  await sweep(b, { issues: { 5: { state: "open" } } });
  assert.ok(has(b, `a/${key(1)}`) && has(b, "i/r1"));
});

test("an issue closed less than 7 days ago keeps its pictures; closed 7 days ago loses them, record last", async () => {
  const b = makeBucket();
  seed(b, { rid: "young", issue: 1, keys: [key(1)] });
  seed(b, { rid: "old", issue: 2, keys: [key(2), key(3)] });
  const world = { closed: [{ number: 1, closed_at: iso(NOW - 6 * DAY) }, { number: 2, closed_at: iso(NOW - 7 * DAY) }] };
  const { status } = await sweep(b, world);
  assert.ok(has(b, `a/${key(1)}`) && has(b, "i/young"));
  assert.ok(!has(b, `a/${key(2)}`) && !has(b, `a/${key(3)}`) && !has(b, "i/old"));
  assert.equal(status.deleted_issues, 1);
  assert.equal(status.deleted_files, 2);
  const deletes = b.calls.filter((c) => c[0] === "delete").map((c) => c[1]);
  assert.equal(deletes.at(-1), "i/old");
});

test("a reopened issue keeps its pictures, and a later close starts the clock again", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 7, keys: [key(1)] });
  await sweep(b, { issues: { 7: { state: "open" } } });
  assert.ok(has(b, `a/${key(1)}`));
  await sweep(b, { issues: { 7: { state: "closed", closed_at: iso(NOW - 2 * DAY) } } });
  assert.ok(has(b, `a/${key(1)}`));
  await sweep(b, { issues: { 7: { state: "closed", closed_at: iso(NOW - 8 * DAY) } } });
  assert.ok(!has(b, `a/${key(1)}`) && !has(b, "i/r"));
});

test("a closed issue found only by a single lookup follows the same grace", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 7, keys: [key(1)] });
  await sweep(b, { issues: { 7: { state: "closed", closed_at: iso(NOW - 6 * DAY) } } });
  assert.ok(has(b, "i/r"));
});

test("state closed with no closed_at, and 403, 429 and 500 answers, delete nothing", async () => {
  const b = makeBucket();
  seed(b, { rid: "a", issue: 1, keys: [key(1)] });
  seed(b, { rid: "b", issue: 2, keys: [key(2)] });
  seed(b, { rid: "c", issue: 3, keys: [key(3)] });
  seed(b, { rid: "d", issue: 4, keys: [key(4)] });
  const world = { issues: {
    1: { state: "closed", closed_at: null }, 2: { status: 403, state: "open" },
    3: { status: 429, state: "open" }, 4: { status: 500, state: "open" } } };
  const { status } = await sweep(b, world);
  assert.equal(b.store.size, 8 + 1, "four records, four pictures and the status object");
  assert.equal(status.deleted_issues, 0);
});

test("the first 404 only marks the record; 404s for 7 days in a row delete; a 200 clears the mark", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 9, keys: [key(1)] });
  await sweep(b, {});
  assert.ok(has(b, `a/${key(1)}`));
  assert.ok(b.store.get("i/r").customMetadata.missing_since);
  await sweep(b, { issues: { 9: { state: "open" } } });
  assert.equal(b.store.get("i/r").customMetadata.missing_since, "");
  const c = makeBucket();
  seed(c, { rid: "r", issue: 9, keys: [key(1)], missingAgo: 8 });
  await sweep(c, {});
  assert.ok(!has(c, `a/${key(1)}`) && !has(c, "i/r"));
  const d = makeBucket();
  seed(d, { rid: "r", issue: 9, keys: [key(1)], missingAgo: 3 });
  await sweep(d, {});
  assert.ok(has(d, `a/${key(1)}`));
});

test("when most lookups return 404 nothing is deleted for a missing issue", async () => {
  const b = makeBucket();
  for (let i = 1; i <= 4; i++) seed(b, { rid: `r${i}`, issue: i, keys: [key(i)], missingAgo: 9 });
  const { status } = await sweep(b, {});
  for (let i = 1; i <= 4; i++) assert.ok(has(b, `a/${key(i)}`));
  assert.equal(status.deleted_issues, 0);
});

test("a repository lookup that fails aborts the run before any deletion and says so", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  const { status } = await sweep(b, { repoStatus: 404, closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] });
  assert.ok(has(b, `a/${key(1)}`));
  assert.match(status.error, /repository lookup returned 404/);
  assert.ok(has(b, "sweep/last.json"));
});

test("when the closed-issue list fails the records are still checked one by one", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  await sweep(b, { listStatus: 500, issues: { 2: { state: "closed", closed_at: iso(NOW - 30 * DAY) } } });
  assert.ok(!has(b, "i/r"));
});

test("at most MAX_LOOKUPS single lookups per run, counted over every external call", async () => {
  const b = makeBucket();
  for (let i = 1; i <= MAX_LOOKUPS + 10; i++) seed(b, { rid: `r${i}`, issue: i, keys: [key(i)] });
  const world = { issues: Object.fromEntries(Array.from({ length: 40 }, (_, i) => [i + 1, { state: "open" }])) };
  const { calls, status } = await sweep(b, world);
  assert.equal(calls.length, 2 + MAX_LOOKUPS);
  assert.ok(calls.length <= 50);
  assert.equal(status.skipped, 10);
});

test("the record listing follows its cursor", async () => {
  const b = makeBucket({ pageSize: 2 });
  for (let i = 1; i <= 5; i++) seed(b, { rid: `r${i}`, issue: i, keys: [key(i)] });
  const closed = Array.from({ length: 5 }, (_, i) => ({ number: i + 1, closed_at: iso(NOW - 10 * DAY) }));
  await sweep(b, { closed });
  assert.equal([...b.store.keys()].filter((k) => k.startsWith("i/")).length, 0);
});

test("a listing failure deletes nothing, orphans included, and the status says why", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  b.store.set(`a/${key(9)}`, { bytes: new Uint8Array([1]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - 40 * DAY) });
  b.failList = true;
  const { status } = await sweep(b, { closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] });
  assert.ok(has(b, `a/${key(1)}`) && has(b, `a/${key(9)}`));
  assert.match(status.error, /listing/);
});

test("a picture no record names is deleted after 2 days and kept before; a recorded one is kept", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)], uploadedAgo: 50 });
  for (const [k, age] of [[key(8), 3], [key(9), 1]]) {
    b.store.set(`a/${k}`, { bytes: new Uint8Array([1]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - age * DAY) });
  }
  await sweep(b, { issues: { 2: { state: "open" } } });
  assert.ok(!has(b, `a/${key(8)}`));
  assert.ok(has(b, `a/${key(9)}`));
  assert.ok(has(b, `a/${key(1)}`));
});

test("a record with no issue number is kept when the issue list cannot be read", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 90, uploadedAgo: 90 });
  const { status } = await sweep(b, { allStatus: 500 });
  assert.ok(has(b, `a/${key(1)}`) && has(b, "i/r"));
  assert.equal(status.skipped, 1);
  assert.equal(status.unlinked_deleted, 0);
});

const linking = (number, k, createdAgo, ext = "png") => ({
  number, created_at: iso(NOW - createdAgo * DAY), body: `text\n\n![shot](https://proxy.example/a/${k}.${ext})`,
});

test("a record with no issue number is given the number of the issue that links its picture", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 3, uploadedAgo: 3 });
  const world = { allIssues: [linking(12, key(2), 1), linking(9, key(1), 3), { number: 4, created_at: iso(NOW - 40 * DAY), body: "old" }], issues: { 9: { state: "open" } } };
  const { status } = await sweep(b, world);
  assert.equal(b.store.get("i/r").customMetadata.issue, "9");
  assert.ok(has(b, `a/${key(1)}`));
  assert.equal(status.healed, 1);
  const later = await sweep(b, { closed: [{ number: 9, closed_at: iso(NOW - 8 * DAY) }] });
  assert.ok(!has(b, `a/${key(1)}`) && !has(b, "i/r"), "once its issue is closed 7 days the pictures go");
  assert.equal(later.status.deleted_issues, 1);
});

test("a text file linked in an issue heals its record and goes 7 days after the issue closes", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 3, uploadedAgo: 3 });
  const world = { allIssues: [linking(9, key(1), 3, "txt")], issues: { 9: { state: "open" } } };
  const { status } = await sweep(b, world);
  assert.equal(b.store.get("i/r").customMetadata.issue, "9");
  assert.equal(status.healed, 1);
  await sweep(b, { closed: [{ number: 9, closed_at: iso(NOW - 8 * DAY) }] });
  assert.ok(!has(b, `a/${key(1)}`) && !has(b, "i/r"), "the text file is deleted with the rest");
});

test("a record no issue links is deleted with its pictures once the issue list covers its age", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 5, uploadedAgo: 5 });
  seed(b, { rid: "keep", issue: null, keys: [key(2)], createdAgo: 5, uploadedAgo: 5 });
  const world = { allIssues: [linking(30, key(2), 1), { number: 20, created_at: iso(NOW - 6 * DAY), body: "no links" }], issues: { 30: { state: "open" } } };
  const { status } = await sweep(b, world);
  assert.ok(!has(b, `a/${key(1)}`) && !has(b, "i/r"));
  assert.ok(has(b, `a/${key(2)}`) && has(b, "i/keep"));
  assert.equal(status.unlinked_deleted, 1);
  assert.equal(status.healed, 1);
});

test("an unnumbered record is kept when the issues read do not reach back to its age", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 30, uploadedAgo: 30 });
  const allIssues = Array.from({ length: 500 }, (_, i) => ({ number: 1000 - i, created_at: iso(NOW - DAY), body: "x" }));
  const { status, calls } = await sweep(b, { allIssues });
  assert.ok(has(b, `a/${key(1)}`) && has(b, "i/r"));
  assert.equal(status.unlinked_deleted, 0);
  assert.equal(calls.filter((c) => c.includes("/issues?state=all")).length, 5);
});

test("an unnumbered record younger than 2 days is left alone and no issue list is read", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 1, uploadedAgo: 1 });
  const { calls } = await sweep(b, { allIssues: [] });
  assert.ok(has(b, "i/r"));
  assert.equal(calls.filter((c) => c.includes("/issues?state=all")).length, 0);
});

test("with more open issues than lookups per run, every issue is looked up within a few days", async () => {
  const b = makeBucket();
  const total = MAX_LOOKUPS * 2 + 10;
  for (let i = 1; i <= total; i++) seed(b, { rid: `r${i}`, issue: i, keys: [key(i)] });
  const world = { issues: Object.fromEntries(Array.from({ length: total }, (_, i) => [i + 1, { state: "open" }])) };
  const seen = new Set();
  for (let day = 0; day < 3; day++) {
    const { calls } = await sweep(b, world, NOW + day * DAY);
    for (const c of calls) { const m = /\/issues\/(\d+)$/.exec(c); if (m) seen.add(Number(m[1])); }
  }
  assert.equal(seen.size, total);
});

test("a failed picture delete keeps the record for the next run", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  b.failOn = (op, k) => op === "delete" && k === `a/${key(1)}`;
  const { status } = await sweep(b, { closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] });
  assert.ok(has(b, "i/r"));
  assert.equal(status.deleted_issues, 0);
  b.failOn = null;
  await sweep(b, { closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] });
  assert.ok(!has(b, "i/r"));
});

test("two sweeps at once finish cleanly", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1), key(2)] });
  const world = { closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] };
  const [one, two] = await Promise.all([sweep(b, world), sweep(b, world)]);
  assert.equal(one.status.error, null);
  assert.equal(two.status.error, null);
  assert.ok(!has(b, "i/r"));
});

test("every run writes sweep/last.json", async () => {
  const b = makeBucket();
  await sweep(b, {});
  const last = JSON.parse(new TextDecoder().decode(b.store.get("sweep/last.json").bytes));
  assert.equal(last.at, iso(NOW));
  assert.equal(last.error, null);
});

test("scheduled registers the sweep with waitUntil and the sweep runs with the issue token", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  const gh = github({ closed: [{ number: 2, closed_at: iso(Date.now() - 30 * DAY) }] });
  const orig = globalThis.fetch;
  globalThis.fetch = gh.impl;
  const pending = [];
  try {
    await worker.scheduled({}, { ATTACHMENTS: b, TARGET_REPO: "Matlan1/localm", GITHUB_TOKEN: "ght" }, { waitUntil: (p) => pending.push(p) });
    assert.equal(pending.length, 1);
    await Promise.all(pending);
  } finally { globalThis.fetch = orig; }
  assert.ok(!has(b, "i/r"));
  assert.ok(has(b, "sweep/last.json"));
});

test("scheduled with no issue token writes the failure to sweep/last.json so the capability answer shows it", async () => {
  const b = makeBucket();
  const origError = console.error;
  console.error = () => {};
  const pending = [];
  try {
    await worker.scheduled({}, { ATTACHMENTS: b, TARGET_REPO: "Matlan1/localm" }, { waitUntil: (p) => pending.push(p) });
    await Promise.all(pending);
  } finally { console.error = origError; }
  const written = JSON.parse(new TextDecoder().decode(b.store.get("sweep/last.json").bytes));
  assert.match(written.error, /no issue token \(status 500\)/);
  assert.ok(Number.isFinite(Date.parse(written.at)));
});

const pendingObject = (b, k, ageDays) => b.store.set(`pending/${k}`, {
  bytes: new Uint8Array([1, 2, 3]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - ageDays * DAY),
});

test("an upload no report claimed is deleted from pending/ after a day and kept before", async () => {
  const b = makeBucket();
  pendingObject(b, key(1), 2);
  pendingObject(b, key(2), 0.5);
  const { status } = await sweep(b, {});
  assert.ok(!has(b, `pending/${key(1)}`));
  assert.ok(has(b, `pending/${key(2)}`));
  assert.equal(status.pending_deleted, 1);
});

test("the sweep recounts the byte counters after it deleted old pending uploads", async () => {
  const b = makeBucket();
  const d1 = makeD1();
  await reserve({ QUOTA: d1 }, { bytes: 3000, pending: 3000 });
  for (let i = 1; i <= 3; i++) {
    b.store.set(`pending/${key(i)}`, { bytes: new Uint8Array(1000), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - 3 * DAY) });
  }
  const { status } = await sweep(b, {}, NOW, { QUOTA: d1 });
  assert.equal(status.pending_deleted, 3);
  const row = d1.db.prepare("SELECT bytes, pending FROM quota").get();
  assert.equal(row.pending, 0);
  assert.equal(row.bytes, 0);
});

test("a picture's pending upload that is still younger than a day is never deleted by the sweep", async () => {
  const b = makeBucket();
  for (let i = 1; i <= 3; i++) pendingObject(b, key(i), 0.9);
  await sweep(b, {});
  assert.equal([...b.store.keys()].filter((k) => k.startsWith("pending/")).length, 3);
});

test("the sweep prunes claims whose lease has run out and keeps live ones", async () => {
  const b = makeBucket();
  const d1 = makeD1();
  d1.db.prepare("INSERT INTO claims (key, until, owner) VALUES (?, ?, ?)").run("old", NOW - 1000, "x");
  d1.db.prepare("INSERT INTO claims (key, until, owner) VALUES (?, ?, ?)").run("live", NOW + 100000, "y");
  await sweep(b, {}, NOW, { QUOTA: d1 });
  assert.deepEqual(d1.db.prepare("SELECT key FROM claims").all().map((r) => r.key), ["live"]);
});

test("closed issues beyond the first 100 are found by the paged closed list without a single lookup", async () => {
  const b = makeBucket();
  seed(b, { rid: "deep", issue: 250, keys: [key(1)] });
  const page1 = Array.from({ length: 100 }, (_, i) => ({ number: 1000 + i, closed_at: iso(NOW - 10 * DAY) }));
  const page2 = [{ number: 250, closed_at: iso(NOW - 9 * DAY) }];
  const { calls } = await sweep(b, { closedPages: [page1, page2] });
  assert.ok(!has(b, "i/deep"));
  assert.equal(calls.filter((c) => /\/issues\/\d+$/.test(c)).length, 0);
});

test("scheduled without a bucket does nothing", async () => {
  const pending = [];
  await worker.scheduled({}, { TARGET_REPO: "Matlan1/localm", GITHUB_TOKEN: "ght" }, { waitUntil: (p) => pending.push(p) });
  await Promise.all(pending);
});

test("the sweep sets the byte counters to what the bucket holds and counts its own operations", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1), key(2)] });
  b.store.set("pending/x", { bytes: new Uint8Array(40), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW) });
  const d1 = makeD1();
  await reserve({ QUOTA: d1 }, { bytes: 9999, pending: 9999 }, NOW);
  const { status } = await sweep(b, { issues: { 2: { state: "open" } } }, NOW, { QUOTA: d1 });
  assert.equal(status.reconciled, true);
  const row = d1.row("2026-12");
  assert.equal(row.bytes, 2 + 40);
  assert.equal(row.pending, 40);
  assert.ok(row.a >= 2, "the listing and the status write are counted as Class A");
});

test("a failing counter does not stop the sweep from deleting, and the status says it did not reconcile", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  const d1 = makeD1();
  d1.failOn = true;
  const { status } = await sweep(b, { closed: [{ number: 2, closed_at: iso(NOW - 30 * DAY) }] }, NOW, { QUOTA: d1 });
  assert.ok(!has(b, "i/r") && !has(b, `a/${key(1)}`));
  assert.equal(status.reconciled, false);
  assert.equal(status.error, null);
});

test("bytes reserved while the sweep lists the bucket are kept by the reconcile", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: 2, keys: [key(1)] });
  const d1 = makeD1();
  await reserve({ QUOTA: d1 }, { bytes: 1000 }, NOW);
  const realList = b.list.bind(b);
  let injected = false;
  b.list = async (opts) => {
    if (!injected) { injected = true; await reserve({ QUOTA: d1 }, { bytes: 300 }, NOW); }
    return realList(opts);
  };
  await sweep(b, { issues: { 2: { state: "open" } } }, NOW, { QUOTA: d1 });
  assert.equal(d1.row("2026-12").bytes, 1 + 300);
});

// -------------------- cleanup that needs no GitHub, batches, completeness --------------------

test("pending uploads, unnamed pictures and expired claims are cleared in one run even when the repository cannot be read", async () => {
  const b = makeBucket();
  const d1 = makeD1();
  d1.db.prepare("INSERT INTO claims (key, until, owner) VALUES (?, ?, ?)").run("old", NOW - 1000, "x");
  for (let i = 1; i <= 2500; i++) pendingObject(b, key(i), 3);
  b.store.set(`a/${key(9000)}`, { bytes: new Uint8Array([1]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - 5 * DAY) });
  const { status } = await sweep(b, { repoStatus: 500 }, NOW, { QUOTA: d1 });
  assert.equal([...b.store.keys()].filter((k) => k.startsWith("pending/")).length, 0);
  assert.ok(!has(b, `a/${key(9000)}`));
  assert.equal(status.pending_deleted, 2500);
  assert.equal(status.orphans_deleted, 1);
  assert.match(status.error, /repository lookup returned 500/);
  assert.equal(d1.db.prepare("SELECT COUNT(*) AS n FROM claims").get().n, 0);
  assert.deepEqual(b.deleteCalls.filter((n) => n > 1).sort((x, y) => y - x), [1000, 1000, 500]);
});

test("a cleanup step that fails does not stop the others, and the status names it", async () => {
  const b = makeBucket();
  pendingObject(b, key(1), 3);
  b.store.set(`a/${key(9000)}`, { bytes: new Uint8Array([1]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - 5 * DAY) });
  b.failOn = (op, k) => op === "delete" && k.startsWith("pending/");
  const { status } = await sweep(b, {});
  assert.ok(has(b, `pending/${key(1)}`));
  assert.ok(!has(b, `a/${key(9000)}`), "the orphan step still ran");
  assert.equal(status.pending_deleted, 0);
  assert.match(status.error, /cleanup failed: pending/);
});

test("an empty answer from the issue list does not make a record unlinked", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 30, uploadedAgo: 30 });
  const { status } = await sweep(b, { allIssues: [] });
  assert.ok(has(b, `a/${key(1)}`) && has(b, "i/r"));
  assert.equal(status.unlinked_deleted, 0);
});

test("a short list that neither reaches back to the record nor ends at issue 1 does not make it unlinked", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 30, uploadedAgo: 30 });
  const { status } = await sweep(b, { allIssues: [{ number: 7, created_at: iso(NOW - DAY), body: "x" }] });
  assert.ok(has(b, "i/r"));
  assert.equal(status.unlinked_deleted, 0);
});

test("a list read down to issue 1 proves nothing older exists, so the record is unlinked", async () => {
  const b = makeBucket();
  seed(b, { rid: "r", issue: null, keys: [key(1)], createdAgo: 30, uploadedAgo: 30 });
  const allIssues = [{ number: 3, created_at: iso(NOW - DAY), body: "x" }, { number: 1, created_at: iso(NOW - DAY), body: "y" }];
  const { status } = await sweep(b, { allIssues });
  assert.ok(!has(b, "i/r") && !has(b, `a/${key(1)}`));
  assert.equal(status.unlinked_deleted, 1);
});

test("unnumbered records are resolved at most MAX_NUMBERLESS a run and the rest follow the next day", async () => {
  const { MAX_NUMBERLESS } = await import("./retention.js");
  const b = makeBucket();
  const total = MAX_NUMBERLESS + 40;
  for (let i = 1; i <= total; i++) seed(b, { rid: `r${i}`, issue: null, keys: [key(i)], createdAgo: 5, uploadedAgo: 5 });
  const allIssues = Array.from({ length: total }, (_, i) => linking(1000 + i, key(i + 1), 1));
  allIssues.push({ number: 5, created_at: iso(NOW - 60 * DAY), body: "old" });
  const open = Object.fromEntries(allIssues.map((it) => [it.number, { state: "open" }]));
  const first = await sweep(b, { allIssues, issues: open });
  assert.ok(first.status.healed > 0 && first.status.healed <= MAX_NUMBERLESS, "bounded by the run's budget");
  let healed = first.status.healed;
  for (let day = 1; day <= 12 && healed < total; day++) {
    const next = await sweep(b, { allIssues, issues: open }, NOW + day * DAY);
    assert.ok(next.status.healed <= MAX_NUMBERLESS);
    healed += next.status.healed;
  }
  assert.equal(healed, total, "the rest follows on the next days");
});

// ------------------- cleanup without GitHub, the run budget, paging -------------------

async function sweepWith(bucket, world, token, { now = NOW, extra = {} } = {}) {
  const gh = github(world);
  const orig = globalThis.fetch;
  globalThis.fetch = gh.impl;
  const origLog = console.log;
  const origError = console.error;
  console.log = () => {};
  console.error = () => {};
  try {
    const status = await retentionSweep({ ATTACHMENTS: bucket, TARGET_REPO: "Matlan1/localm", ...extra }, token, now);
    return { status, calls: gh.calls };
  } finally { globalThis.fetch = orig; console.log = origLog; console.error = origError; }
}

function seedLoose(bucket, name, { uploadedAgo }) {
  bucket.store.set(name, {
    bytes: new Uint8Array([1, 2]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - uploadedAgo * DAY),
  });
}

test("cleanup deletes old unfiled uploads and unnamed pictures although no GitHub token can be had", async () => {
  const b = makeBucket();
  seedLoose(b, `pending/${key(1)}`, { uploadedAgo: 3 });
  seedLoose(b, `pending/${key(2)}`, { uploadedAgo: 0 });
  seedLoose(b, `a/${key(3)}`, { uploadedAgo: 5 });
  const { status, calls } = await sweepWith(b, {}, async () => ({ error: { status: 502 } }));
  assert.ok(!has(b, `pending/${key(1)}`) && has(b, `pending/${key(2)}`));
  assert.ok(!has(b, `a/${key(3)}`));
  assert.equal(status.pending_deleted, 1);
  assert.equal(status.orphans_deleted, 1);
  assert.match(status.error, /no issue token \(status 502\)/);
  assert.deepEqual(calls, [], "no GitHub call was made");
});

test("the scheduled run cleans up although the Worker has no GitHub credentials at all", async () => {
  const b = makeBucket();
  b.store.set(`pending/${key(1)}`, {
    bytes: new Uint8Array([1, 2]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(Date.now() - 3 * DAY),
  });
  const waits = [];
  const orig = console.error;
  console.error = () => {};
  try {
    await worker.scheduled({}, { ATTACHMENTS: b, TARGET_REPO: "Matlan1/localm" }, { waitUntil: (p) => waits.push(p) });
    await Promise.all(waits);
  } finally { console.error = orig; }
  assert.ok(!has(b, `pending/${key(1)}`));
  const last = JSON.parse(new TextDecoder().decode(b.store.get("sweep/last.json").bytes));
  assert.match(last.error, /no issue token/);
});

test("when a record names no pictures the orphan step is skipped and says so, so a listing without metadata deletes nothing", async () => {
  const b = makeBucket();
  seed(b, { rid: "r1", issue: 5, keys: [key(1)] });
  seed(b, { rid: "blank", issue: 6, keys: [] });
  seedLoose(b, `a/${key(9)}`, { uploadedAgo: 9 });
  seedLoose(b, `pending/${key(8)}`, { uploadedAgo: 3 });
  const { status } = await sweep(b, { issues: { 5: { state: "open" }, 6: { state: "open" } } });
  assert.ok(has(b, `a/${key(9)}`), "the unnamed picture stays");
  assert.ok(has(b, `a/${key(1)}`));
  assert.equal(status.orphans_deleted, 0);
  assert.match(status.error, /orphans skipped/);
  assert.ok(!has(b, `pending/${key(8)}`), "the unfiled upload is still cleaned");
});

test("a run makes at most 50 subrequests however much work there is", async () => {
  const b = makeBucket();
  const d1 = makeD1();
  const issues = {};
  for (let i = 0; i < 100; i++) { seed(b, { rid: `o${i}`, issue: 1000 + i, keys: [key(i + 1)], createdAgo: 20 }); issues[1000 + i] = { state: "open" }; }
  const numberless = 120;
  const allIssues = [];
  for (let i = 0; i < numberless; i++) {
    seed(b, { rid: `n${i}`, issue: null, keys: [key(1000 + i)], createdAgo: 5, uploadedAgo: 5 });
    allIssues.push(linking(5000 + i, key(1000 + i), 1));
  }
  allIssues.push({ number: 5, created_at: iso(NOW - 60 * DAY), body: "old" });
  const closedPages = Array.from({ length: 5 }, (_, p) => Array.from({ length: 100 }, (_, i) => ({
    number: 9000 + p * 100 + i, closed_at: iso(NOW - 40 * DAY) })));
  const { status, calls } = await sweepWith(b, { issues, allIssues, closedPages }, "tok", { extra: { QUOTA: d1 } });
  const total = b.calls.length + calls.length + d1.batches + d1.statements;
  assert.ok(total <= 50, `${total} subrequests`);
  assert.ok(status.healed > 0, "work was still done");
  assert.ok(status.skipped > 0, "and the rest was left to the next run");
  assert.equal(status.reconciled, true);
});

test("closed issues' pictures are deleted in one call, before any lookup, and the budget leaves lookups for the rest", async () => {
  const b = makeBucket();
  const closed = [];
  const issues = {};
  for (let i = 0; i < 60; i++) {
    seed(b, { rid: `c${i}`, issue: 2000 + i, keys: [key(i + 1)], createdAgo: 30 });
    closed.push({ number: 2000 + i, closed_at: iso(NOW - 10 * DAY) });
  }
  for (let i = 0; i < 40; i++) { seed(b, { rid: `o${i}`, issue: 3000 + i, keys: [key(500 + i)], createdAgo: 30 }); issues[3000 + i] = { state: "open" }; }
  const { status, calls } = await sweepWith(b, { closed, issues });
  assert.equal(status.deleted_issues, 50, "at most MAX_RECORD_DELETES a run");
  assert.deepEqual(b.deleteCalls, [100], "fifty pictures and fifty records in one call");
  const firstDelete = b.calls.findIndex((c) => c[0] === "delete");
  assert.ok(firstDelete >= 0);
  assert.ok(calls.some((u) => /\/issues\/\d+$/.test(u)), "lookups were still made after the deletion");
  const again = await sweepWith(b, { closed, issues });
  assert.equal(again.status.deleted_issues, 10, "the rest is carried over to the next run");
});

test("a bucket with more pages than a run reads is finished over several runs from a stored cursor", async () => {
  const { MAX_LIST_PAGES } = await import("./retention.js");
  const b = makeBucket({ pageSize: 5 });
  const d1 = makeD1();
  for (let i = 0; i < 40; i++) seed(b, { rid: `r${i}`, issue: 10 + i, keys: [key(i + 1)] });
  seedLoose(b, `a/${key(900)}`, { uploadedAgo: 9 });
  assert.ok(b.store.size > MAX_LIST_PAGES * 5);
  const first = await sweepWith(b, { issues: {} }, "tok", { extra: { QUOTA: d1 } });
  assert.equal(first.status.pass, "continues");
  assert.equal(first.status.reconciled, false);
  assert.ok(b.calls.filter((c) => c[0] === "list").length <= MAX_LIST_PAGES);
  assert.ok(has(b, "sweep/state.json"), "the cursor is stored");
  let last = first;
  for (let run = 0; run < 12 && last.status.pass !== "complete"; run++) {
    last = await sweepWith(b, { issues: {} }, "tok", { extra: { QUOTA: d1 } });
  }
  assert.equal(last.status.pass, "complete");
  assert.equal(last.status.reconciled, true, "the counters are set when the pass ends");
  assert.ok(!has(b, `a/${key(900)}`), "the unnamed picture is deleted once the pass reaches it");
  assert.ok(has(b, `a/${key(1)}`), "a named picture stays");
});

test("with 12,000 objects in the bucket the old uploads are still cleared, in the first run", async () => {
  const b = makeBucket();
  const d1 = makeD1();
  for (let i = 0; i < 12000; i++) b.store.set(`a/${key(100000 + i)}`, {
    bytes: new Uint8Array([1]), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW - 3600000),
  });
  for (let i = 0; i < 30; i++) seedLoose(b, `pending/${key(i + 1)}`, { uploadedAgo: 3 });
  const first = await sweepWith(b, {}, "tok", { extra: { QUOTA: d1 } });
  assert.equal(first.status.pending_deleted, 30, "the old uploads are listed first and deleted");
  assert.equal(first.status.pass, "continues");
  assert.equal(first.status.reconciled, false);
  let last = first;
  for (let run = 0; run < 4 && last.status.pass !== "complete"; run++) {
    last = await sweepWith(b, {}, "tok", { extra: { QUOTA: d1 } });
  }
  assert.equal(last.status.pass, "complete");
  assert.equal(last.status.reconciled, true);
  assert.equal(d1.row("2026-12").bytes >= 12000, true);
});

test("a stored cursor that cannot be read starts the pass again", async () => {
  const b = makeBucket();
  b.store.set("sweep/state.json", { bytes: new TextEncoder().encode("{not json"), httpMetadata: {}, customMetadata: {}, uploaded: new Date(NOW) });
  seed(b, { rid: "r1", issue: 5, keys: [key(1)] });
  const { status } = await sweep(b, { issues: { 5: { state: "open" } } });
  assert.equal(status.pass, "complete");
});
