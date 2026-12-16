// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Tests for the quota of the localm proxy Worker's picture storage: the real SQL runs in an
// in-memory SQLite behind a D1 stand-in. Run: node --test tools/bugreport-proxy/quota.test.mjs

import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_CAPS, FREE_TIER, LEASE_SIZE, capsFrom, meterBucket, periodOf, readCounters, reconcile,
  release, reserve, resetLease, resetStatusCache, spend, status, takeView, SQL_LATEST,
} from "./quota.js";
import { makeD1 } from "./d1-stub.mjs";
import { makeBucket } from "./r2-stub.mjs";

const GB = 1024 ** 3;
const T1 = Date.parse("2026-12-15T12:00:00Z");
const T2 = Date.parse("2027-01-03T12:00:00Z");
const P1 = "2026-12";
const P2 = "2027-01";
const SMALL = {
  QUOTA_CAP_BYTES: "100", QUOTA_CAP_PENDING_BYTES: "50", QUOTA_CAP_CLASS_A: "3",
  QUOTA_CAP_CLASS_B_WRITES: "4", QUOTA_CAP_CLASS_B_VIEWS: "5",
  QUOTA_CAP_DAILY_CLASS_A: "3", QUOTA_CAP_DAILY_VIEWS: "5", QUOTA_CAP_DAILY_CLASS_B_WRITES: "4",
};

beforeEach(() => { resetLease(); resetStatusCache(); });

const envOf = (d1, extra = {}) => ({ QUOTA: d1, ...extra });

test("the default caps are 40% of the free tier and the free tier is the one the docs list", () => {
  assert.equal(FREE_TIER.bytes, 10 * GB);
  assert.equal(FREE_TIER.classA, 1000000);
  assert.equal(FREE_TIER.classB, 10000000);
  assert.equal(DEFAULT_CAPS.bytes, (FREE_TIER.bytes * 4) / 10);
  assert.equal(DEFAULT_CAPS.classA, (FREE_TIER.classA * 4) / 10);
  assert.equal(DEFAULT_CAPS.classBWrites + DEFAULT_CAPS.classBViews, (FREE_TIER.classB * 4) / 10);
  assert.ok(DEFAULT_CAPS.pending <= DEFAULT_CAPS.bytes);
});

test("a reserve against an empty table works and creates the month's row", async () => {
  const d1 = makeD1();
  assert.deepEqual(d1.rows(), []);
  const got = await reserve(envOf(d1), { bytes: 10, a: 1 }, T1);
  assert.deepEqual(got, { ok: true });
  assert.deepEqual(d1.row(P1), { period: P1, bytes: 10, pending: 0, a: 1, bw: 0, bv: 0 });
});

test("each cap refuses on its own, exactly past the cap, and a refusal changes nothing", async () => {
  for (const dim of [{ bytes: 1 }, { pending: 1 }, { a: 1 }, { bw: 1 }, { bv: 1 }]) {
    const d1 = makeD1();
    const env = envOf(d1, SMALL);
    const full = { bytes: 100, pending: 50, a: 3, bw: 4, bv: 5 };
    assert.deepEqual(await reserve(env, full, T1), { ok: true });
    const before = d1.row(P1);
    assert.deepEqual(await reserve(env, dim, T1), { ok: false, reason: "quota" }, JSON.stringify(dim));
    assert.deepEqual(d1.row(P1), before);
  }
});

test("forty concurrent reserves of 1 GB against the 4 GB cap admit exactly four", async () => {
  const d1 = makeD1();
  const env = envOf(d1);
  const results = await Promise.all(Array.from({ length: 40 }, () => reserve(env, { bytes: GB }, T1)));
  assert.equal(results.filter((r) => r.ok).length, 4);
  assert.equal(d1.row(P1).bytes, 4 * GB);
});

test("a read-then-write check over the same stand-in over-admits, so the stand-in can interleave", async () => {
  const d1 = makeD1();
  await reserve(envOf(d1), { bytes: 0 }, T1);
  const naive = async () => {
    const row = await d1.prepare(SQL_LATEST).first();
    if (row.bytes + GB > DEFAULT_CAPS.bytes) return false;
    await d1.prepare("UPDATE quota SET bytes = bytes + ?2 WHERE period = ?1").bind(P1, GB).run();
    return true;
  };
  const results = await Promise.all(Array.from({ length: 40 }, naive));
  assert.ok(results.filter(Boolean).length > 4);
});

test("a new month inherits the stored bytes and starts the operation counters at zero", async () => {
  const d1 = makeD1();
  await reserve(envOf(d1), { bytes: 500, pending: 200, a: 7, bw: 3, bv: 2 }, T1);
  assert.deepEqual(await reserve(envOf(d1), { a: 1 }, T2), { ok: true });
  assert.deepEqual(d1.row(P2), { period: P2, bytes: 500, pending: 200, a: 1, bw: 0, bv: 0 });
  assert.equal(d1.row(P1).a, 7);
  assert.equal(periodOf(T2), P2);
});

test("no binding or a failing D1 refuses as unavailable and never throws", async () => {
  assert.deepEqual(await reserve({}, { bytes: 1 }, T1), { ok: false, reason: "unavailable" });
  const d1 = makeD1();
  d1.failOn = true;
  assert.deepEqual(await reserve(envOf(d1), { bytes: 1 }, T1), { ok: false, reason: "unavailable" });
  await release(envOf(d1), { bytes: 1 });
  await spend(envOf(d1), { a: 1 });
  assert.equal(await readCounters(envOf(d1)), null);
});

test("a cap outside the free tier is ignored and the default used", () => {
  const caps = capsFrom({ QUOTA_CAP_BYTES: String(20 * GB), QUOTA_CAP_CLASS_A: "abc", QUOTA_CAP_CLASS_B_WRITES: "-5" });
  assert.equal(caps.bytes, DEFAULT_CAPS.bytes);
  assert.equal(caps.classA, DEFAULT_CAPS.classA);
  assert.equal(caps.classBWrites, DEFAULT_CAPS.classBWrites);
  const split = capsFrom({ QUOTA_CAP_CLASS_B_WRITES: "9000000", QUOTA_CAP_CLASS_B_VIEWS: "9000000" });
  assert.equal(split.classBWrites + split.classBViews, DEFAULT_CAPS.classBWrites + DEFAULT_CAPS.classBViews);
  assert.equal(capsFrom({ QUOTA_CAP_BYTES: "100", QUOTA_CAP_PENDING_BYTES: "900" }).pending, 100);
  assert.equal(capsFrom({ QUOTA_CAP_BYTES: "5000" }).bytes, 5000);
});

test("release never goes below zero", async () => {
  const d1 = makeD1();
  await reserve(envOf(d1), { bytes: 10, pending: 4 }, T1);
  await release(envOf(d1), { bytes: 100, pending: 100 }, T1);
  assert.equal(d1.row(P1).bytes, 0);
  assert.equal(d1.row(P1).pending, 0);
});

test("spend adds operations already made without a cap check, and the next reserve is refused", async () => {
  const d1 = makeD1();
  const env = envOf(d1, SMALL);
  await spend(env, { a: 10, bw: 1 }, T1);
  assert.equal(d1.row(P1).a, 10);
  assert.deepEqual(await reserve(env, { a: 1 }, T1), { ok: false, reason: "quota" });
});

test("views are leased LEASE_SIZE at a time: one counter write for twenty views, then the cap refuses", async () => {
  const d1 = makeD1();
  const env = envOf(d1, { QUOTA_CAP_CLASS_B_VIEWS: String(LEASE_SIZE) });
  for (let i = 0; i < LEASE_SIZE; i++) assert.deepEqual(await takeView(env, T1), { ok: true });
  assert.equal(d1.batches, 1);
  assert.equal(d1.row(P1).bv, LEASE_SIZE);
  assert.deepEqual(await takeView(env, T1), { ok: false, reason: "quota" });
});

test("status is accepting while the counters are low and not from 90% of any cap or when D1 fails", async () => {
  const d1 = makeD1();
  const env = envOf(d1, SMALL);
  assert.deepEqual(await status(env, T1), { accepting: true, reason: "" });
  for (const [dim, ok] of [[{ bytes: 90 }, false], [{ pending: 45 }, false], [{ a: 3 }, false], [{ bw: 4 }, false], [{ bv: 5 }, false]]) {
    const db = makeD1();
    resetStatusCache();
    await reserve(envOf(db, SMALL), dim, T1);
    assert.equal((await status(envOf(db, SMALL), T1)).accepting, ok, JSON.stringify(dim));
  }
  const broken = makeD1();
  broken.failOn = true;
  resetStatusCache();
  assert.deepEqual(await status(envOf(broken), T1), { accepting: false, reason: "unavailable" });
  resetStatusCache();
  assert.deepEqual(await status({}, T1), { accepting: false, reason: "unavailable" });
});

test("status is cached for a minute", async () => {
  const d1 = makeD1();
  await status(envOf(d1), T1);
  const reads = d1.statements;
  await status(envOf(d1), T1 + 30000);
  assert.equal(d1.statements, reads);
  await status(envOf(d1), T1 + 61000);
  assert.ok(d1.statements > reads);
});

test("a new month's status counts the operations as zero", async () => {
  const d1 = makeD1();
  await reserve(envOf(d1, SMALL), { a: 3 }, T1);
  resetStatusCache();
  assert.equal((await status(envOf(d1, SMALL), T1)).accepting, false);
  resetStatusCache();
  assert.equal((await status(envOf(d1, SMALL), T2)).accepting, true);
});

test("reconcile sets the bytes to the listing but keeps what was reserved while it ran", async () => {
  const d1 = makeD1();
  const env = envOf(d1);
  await reserve(env, { bytes: 1000, pending: 500 }, T1);
  const before = await readCounters(env);
  await reserve(env, { bytes: 100, pending: 100 }, T1);
  assert.equal(await reconcile(env, { bytes: 400, pending: 300 }, before, T1), true);
  assert.equal(d1.row(P1).bytes, 400 + 100);
  assert.equal(d1.row(P1).pending, 300 + 100);
});

test("reconcile corrects a counter that drifted high and seeds a month with no row", async () => {
  const d1 = makeD1();
  const env = envOf(d1);
  await reserve(env, { bytes: 1000, pending: 900 }, T1);
  const before = await readCounters(env);
  await reconcile(env, { bytes: 200, pending: 0 }, before, T2);
  assert.deepEqual(d1.row(P2), { period: P2, bytes: 200, pending: 0, a: 0, bw: 0, bv: 0 });
});

test("meterBucket counts put and list as Class A, get and head as Class B, and delete as free", async () => {
  const bucket = makeBucket();
  const counts = { a: 0, bw: 0, bv: 0 };
  const m = meterBucket(bucket, counts);
  await m.put("x", "data");
  await m.list({ prefix: "" });
  await m.get("x");
  await m.head("x");
  await m.delete("x");
  assert.deepEqual(counts, { a: 2, bw: 2, bv: 0 });
});

test("a refused reserve writes no row, and an accepted one writes the month's row and the day's", async () => {
  const d1 = makeD1();
  const env = envOf(d1, SMALL);
  const changes = () => d1.db.prepare("SELECT total_changes() AS c").get().c;
  await reserve(env, { a: 1 }, T1);
  const afterFirst = changes();
  assert.deepEqual(await reserve(env, { a: 1 }, T1), { ok: true });
  assert.equal(changes() - afterFirst, 2);
  const before = changes();
  assert.deepEqual(await reserve(env, { a: 1000 }, T1), { ok: false, reason: "quota" });
  assert.equal(changes(), before);
});

// ------------------------------- the day's share -------------------------------

const DAY_MS = 86400000;
const totalChanges = (d1) => d1.db.prepare("SELECT total_changes() AS n").get().n;

test("the day's default share is a fiftieth of the Class A cap, a sixtieth of the Class B write cap and a thirtieth of the view cap", () => {
  const caps = capsFrom({});
  assert.equal(caps.dayA, 8000);
  assert.equal(caps.dayBw, 16667);
  assert.equal(caps.dayBv, 100000);
  assert.equal(capsFrom({ QUOTA_CAP_DAILY_CLASS_A: "7" }).dayA, 7);
  assert.equal(capsFrom({ QUOTA_CAP_CLASS_A: "50", QUOTA_CAP_DAILY_CLASS_A: "900" }).dayA, 1, "an override above the month's cap is ignored");
});

test("a day cannot reserve more than its share, a refusal leaves the month alone, and the next day starts again", async () => {
  const d1 = makeD1();
  const env = envOf(d1, { QUOTA_CAP_CLASS_A: "500" });
  assert.deepEqual(await reserve(env, { a: 10 }, T1), { ok: true });
  assert.deepEqual(await reserve(env, { a: 1 }, T1), { ok: false, reason: "quota" });
  assert.equal(d1.row(P1).a, 10, "the refused reserve did not reach the month");
  assert.deepEqual({ ...d1.db.prepare("SELECT a, bv FROM daily").get() }, { a: 10, bv: 0 });
  assert.deepEqual(await reserve(env, { a: 10 }, T1 + DAY_MS), { ok: true });
  assert.equal(d1.row(P1).a, 20);
});

test("a refusal by the month's cap does not add to the day", async () => {
  const d1 = makeD1();
  const env = envOf(d1, SMALL);
  assert.deepEqual(await reserve(env, { a: 2 }, T1), { ok: true });
  assert.deepEqual(await reserve(env, { a: 2 }, T1), { ok: false, reason: "quota" });
  assert.equal(d1.db.prepare("SELECT a FROM daily").get().a, 2);
});

test("views stop at the day's share, so one day cannot spend the month's views", async () => {
  const d1 = makeD1();
  const env = envOf(d1, { QUOTA_CAP_CLASS_B_VIEWS: "6000" });
  assert.equal(capsFrom(env).dayBv, 200);
  let ok = 0;
  for (let i = 0; i < 400; i++) if ((await takeView(env, T1)).ok) ok += 1;
  assert.equal(ok, 200);
  resetLease();
  assert.equal((await takeView(env, T1 + DAY_MS)).ok, true);
});

test("an operation, a read counter or a view lease writes two rows: the month's and the day's", async () => {
  const d1 = makeD1();
  const env = envOf(d1);
  await reserve(env, { a: 1 }, T1);
  const base = totalChanges(d1);
  await reserve(env, { a: 1 }, T1);
  assert.equal(totalChanges(d1) - base, 2);
  const b2 = totalChanges(d1);
  await reserve(env, { bw: 1 }, T1);
  assert.equal(totalChanges(d1) - b2, 2);
});

test("status stops accepting from 90% of the day's share", async () => {
  const d1 = makeD1();
  const env = envOf(d1, { QUOTA_CAP_CLASS_A: "500" });
  await reserve(env, { a: 9 }, T1);
  assert.deepEqual(await status(env, T1), { accepting: false, reason: "quota" });
});

test("read counters have a day's share too, so one replayed key cannot write a row per request all day", async () => {
  const d1 = makeD1();
  const env = envOf(d1, { QUOTA_CAP_CLASS_B_WRITES: "600" });
  assert.equal(capsFrom(env).dayBw, 10);
  assert.deepEqual(await reserve(env, { bw: 10 }, T1), { ok: true });
  assert.deepEqual(await reserve(env, { bw: 1 }, T1), { ok: false, reason: "quota" });
  assert.equal(d1.row(P1).bw, 10, "the refused reserve did not reach the month");
  assert.deepEqual(await reserve(env, { bw: 1 }, T1 + DAY_MS), { ok: true });
  assert.deepEqual(await status(env, T1), { accepting: false, reason: "quota" });
});

test("every table is created without a separate index, so a row write is one row", () => {
  const d1 = makeD1();
  const tables = d1.db.prepare("SELECT name, sql FROM sqlite_master WHERE type = 'table'").all();
  assert.deepEqual(tables.map((t) => t.name).sort(), ["claims", "daily", "keys", "quota"]);
  for (const t of tables) assert.match(t.sql, /WITHOUT ROWID/, t.name);
});
