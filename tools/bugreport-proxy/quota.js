// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Hard limits below the R2 free tier for the picture storage. One D1 table holds the
// counters of the current calendar month (UTC) and a second the operations and views of the
// current day (UTC); every R2 call a picture route makes is reserved here before it is made,
// and a reserve that would pass a month's or a day's limit is refused. No D1 binding, or any
// D1 error, refuses: a Worker without the counter stores nothing.

export const FREE_TIER = { bytes: 10 * 1024 ** 3, classA: 1000000, classB: 10000000 };
export const DEFAULT_CAPS = {
  bytes: 4 * 1024 ** 3,
  pending: 1024 ** 3,
  classA: 400000,
  classBWrites: 1000000,
  classBViews: 3000000,
};
// A day may use at most 1/DAILY_OPS_DIVISOR of the month's Class A cap, 1/DAILY_WRITES_DIVISOR
// of its Class B write cap and 1/DAILY_VIEWS_DIVISOR of the month's view cap, so one day of
// misuse cannot spend a month's budget, and one day's D1 row writes (every reserve writes the
// month's row and the day's) stay under 70% of the 100,000 rows a day of the D1 free plan.
export const DAILY_OPS_DIVISOR = 50;
export const DAILY_WRITES_DIVISOR = 60;
export const DAILY_VIEWS_DIVISOR = 30;
export const LEASE_SIZE = 20;
export const ACCEPTING_FRACTION = 0.9;
const STATUS_TTL_MS = 60000;

export const CLAIM_LEASE_MS = 600000;
// How long the claim of a key whose pending upload could not be deleted is kept: longer than
// the age at which the sweep deletes a pending upload plus the interval between sweeps.
export const CLAIM_KEEP_MS = 4 * 86400000;

export const SCHEMA_SQL =
  "CREATE TABLE IF NOT EXISTS quota (period TEXT PRIMARY KEY, bytes INTEGER NOT NULL, " +
  "pending INTEGER NOT NULL, a INTEGER NOT NULL, bw INTEGER NOT NULL, bv INTEGER NOT NULL) WITHOUT ROWID; " +
  "CREATE TABLE IF NOT EXISTS claims (key TEXT PRIMARY KEY, until INTEGER NOT NULL, owner TEXT NOT NULL) WITHOUT ROWID; " +
  "CREATE TABLE IF NOT EXISTS daily (day TEXT PRIMARY KEY, a INTEGER NOT NULL, bv INTEGER NOT NULL, bw INTEGER NOT NULL) WITHOUT ROWID; " +
  "CREATE TABLE IF NOT EXISTS keys (name TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID";

export const SQL_CLAIM =
  "INSERT INTO claims (key, until, owner) VALUES (?1, ?2, ?3) " +
  "ON CONFLICT(key) DO UPDATE SET until = excluded.until, owner = excluded.owner " +
  "WHERE claims.until < ?4 RETURNING key";
export const SQL_UNCLAIM = "DELETE FROM claims WHERE key = ?1 AND owner = ?2";
export const SQL_PRUNE_CLAIMS = "DELETE FROM claims WHERE until < ?1";
export const SQL_KEEP_CLAIM = "UPDATE claims SET until = ?3 WHERE key = ?1 AND owner = ?2";

export const SQL_INHERIT =
  "INSERT OR IGNORE INTO quota (period, bytes, pending, a, bw, bv) " +
  "SELECT ?1, bytes, pending, 0, 0, 0 FROM quota ORDER BY period DESC LIMIT 1";
export const SQL_SEED = "INSERT OR IGNORE INTO quota (period, bytes, pending, a, bw, bv) VALUES (?1, 0, 0, 0, 0, 0)";
export const SQL_SEED_DAY = "INSERT OR IGNORE INTO daily (day, a, bv, bw) VALUES (?1, 0, 0, 0)";
export const SQL_RESERVE =
  "UPDATE quota SET bytes = bytes + ?2, pending = pending + ?3, a = a + ?4, bw = bw + ?5, bv = bv + ?6 " +
  "WHERE period = ?1 AND bytes + ?2 <= ?7 AND pending + ?3 <= ?8 AND a + ?4 <= ?9 " +
  "AND bw + ?5 <= ?10 AND bv + ?6 <= ?11 " +
  "AND COALESCE((SELECT a + ?4 <= ?12 AND bv + ?6 <= ?13 AND bw + ?5 <= ?15 FROM daily WHERE day = ?14), 1) " +
  "RETURNING bytes";
export const SQL_DAY_ADD =
  "UPDATE daily SET a = a + ?2, bv = bv + ?3, bw = bw + ?4 WHERE day = ?1 AND changes() = 1";
export const SQL_DAY_ROW = "SELECT a, bv, bw FROM daily WHERE day = ?1";
export const SQL_PRUNE_DAILY = "DELETE FROM daily WHERE day < ?1";
export const SQL_SPEND = "UPDATE quota SET a = a + ?2, bw = bw + ?3, bv = bv + ?4 WHERE period = ?1";
export const SQL_RELEASE =
  "UPDATE quota SET bytes = MAX(0, bytes - ?2), pending = MAX(0, pending - ?3) WHERE period = ?1";
export const SQL_LATEST = "SELECT period, bytes, pending, a, bw, bv FROM quota ORDER BY period DESC LIMIT 1";
export const SQL_RECONCILE =
  "UPDATE quota SET bytes = ?2 + MAX(0, bytes - ?3), pending = ?4 + MAX(0, pending - ?5) WHERE period = ?1";

// The period key of *now* (a Date or ms): "YYYY-MM" in UTC.
export function periodOf(now = Date.now()) {
  return new Date(now).toISOString().slice(0, 7);
}

// The day key of *now*: "YYYY-MM-DD" in UTC.
export function dayOf(now = Date.now()) {
  return new Date(now).toISOString().slice(0, 10);
}

// The most one day may reserve under *caps*: { a, bw, bv }.
export function dailyCaps(caps) {
  return { a: caps.dayA, bw: caps.dayBw, bv: caps.dayBv };
}

// The caps in force: each Worker variable, when it is a positive integer inside the free
// tier, else the default. The classB budgets together stay inside the free tier too. The
// day's share of Class A operations (QUOTA_CAP_DAILY_CLASS_A) and of views
// (QUOTA_CAP_DAILY_VIEWS) and of Class B writes (QUOTA_CAP_DAILY_CLASS_B_WRITES) defaults to the
// month's cap divided by DAILY_OPS_DIVISOR, DAILY_VIEWS_DIVISOR and DAILY_WRITES_DIVISOR and is
// never above the month's cap.
export function capsFrom(env) {
  const caps = { ...DEFAULT_CAPS };
  const read = (name, key, max) => {
    const raw = env[name];
    if (raw === undefined || raw === null || raw === "") return;
    const n = Number(raw);
    if (Number.isInteger(n) && n > 0 && n <= max) { caps[key] = n; return; }
    console.error("quota cap ignored, not a positive integer inside the free tier", name);
  };
  read("QUOTA_CAP_BYTES", "bytes", FREE_TIER.bytes);
  read("QUOTA_CAP_PENDING_BYTES", "pending", FREE_TIER.bytes);
  read("QUOTA_CAP_CLASS_A", "classA", FREE_TIER.classA);
  read("QUOTA_CAP_CLASS_B_WRITES", "classBWrites", FREE_TIER.classB);
  read("QUOTA_CAP_CLASS_B_VIEWS", "classBViews", FREE_TIER.classB);
  if (caps.pending > caps.bytes) caps.pending = caps.bytes;
  if (caps.classBWrites + caps.classBViews > FREE_TIER.classB) {
    console.error("quota class B caps together pass the free tier, defaults used");
    caps.classBWrites = DEFAULT_CAPS.classBWrites;
    caps.classBViews = DEFAULT_CAPS.classBViews;
  }
  caps.dayA = Math.ceil(caps.classA / DAILY_OPS_DIVISOR);
  caps.dayBw = Math.ceil(caps.classBWrites / DAILY_WRITES_DIVISOR);
  caps.dayBv = Math.min(caps.classBViews, Math.max(LEASE_SIZE, Math.ceil(caps.classBViews / DAILY_VIEWS_DIVISOR)));
  read("QUOTA_CAP_DAILY_CLASS_A", "dayA", caps.classA);
  read("QUOTA_CAP_DAILY_CLASS_B_WRITES", "dayBw", caps.classBWrites);
  read("QUOTA_CAP_DAILY_VIEWS", "dayBv", caps.classBViews);
  return caps;
}

// Reserves *want* ({bytes, pending, a, bw, bv}, each default 0) against the month's caps and,
// for Class A operations and views, the day's share, atomically: the statements run as one D1
// batch (one transaction). Returns { ok: true }, { ok: false, reason: "quota" } when a cap
// would be passed, or { ok: false, reason: "unavailable" } when there is no binding or D1
// failed. Never throws.
export async function reserve(env, want, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return { ok: false, reason: "unavailable" };
  const w = { bytes: 0, pending: 0, a: 0, bw: 0, bv: 0, ...want };
  const c = capsFrom(env);
  const p = periodOf(now);
  const d = dayOf(now);
  const dc = dailyCaps(c);
  const daily = w.a > 0 || w.bv > 0 || w.bw > 0;
  try {
    const statements = [db.prepare(SQL_INHERIT).bind(p), db.prepare(SQL_SEED).bind(p)];
    if (daily) statements.push(db.prepare(SQL_SEED_DAY).bind(d));
    const at = statements.length;
    statements.push(db.prepare(SQL_RESERVE).bind(p, w.bytes, w.pending, w.a, w.bw, w.bv,
      c.bytes, c.pending, c.classA, c.classBWrites, c.classBViews, dc.a, dc.bv, d, dc.bw));
    if (daily) statements.push(db.prepare(SQL_DAY_ADD).bind(d, w.a, w.bv, w.bw));
    const res = await db.batch(statements);
    const rows = res[at] && res[at].results;
    return Array.isArray(rows) && rows.length === 1 ? { ok: true } : { ok: false, reason: "quota" };
  } catch (e) {
    console.error("quota reserve failed", (e && e.message) || String(e));
    return { ok: false, reason: "unavailable" };
  }
}

// Claims each of *keys* (pending picture keys) for one filing, atomically per key: a key
// another filing holds, within its lease, is not claimed. Returns { ok: true, owner } when
// every key is claimed, { ok: false, reason: "used" } when one is held by another filing, or
// { ok: false, reason: "unavailable" } when there is no binding or D1 failed. A partial claim
// is given back. Never throws.
export async function claimKeys(env, keys, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return { ok: false, reason: "unavailable" };
  const owner = crypto.randomUUID();
  try {
    const res = await db.batch(keys.map((k) => db.prepare(SQL_CLAIM).bind(k, now + CLAIM_LEASE_MS, owner, now)));
    const all = res.every((r) => Array.isArray(r.results) && r.results.length === 1);
    if (all) return { ok: true, owner };
    await unclaimKeys(env, keys, owner);
    return { ok: false, reason: "used" };
  } catch (e) {
    console.error("picture claim failed", (e && e.message) || String(e));
    await unclaimKeys(env, keys, owner);
    return { ok: false, reason: "unavailable" };
  }
}

// Gives back the claims *owner* holds on *keys*. Best effort; never throws.
export async function unclaimKeys(env, keys, owner) {
  const db = env.QUOTA;
  if (!db || !keys.length) return;
  try {
    await db.batch(keys.map((k) => db.prepare(SQL_UNCLAIM).bind(k, owner)));
  } catch (e) {
    console.error("picture unclaim failed", (e && e.message) || String(e));
  }
}

// Extends the claims *owner* holds on *keys* to *until* (ms). Best effort; never throws.
export async function keepClaims(env, keys, owner, until) {
  const db = env.QUOTA;
  if (!db || !keys.length) return;
  try {
    await db.batch(keys.map((k) => db.prepare(SQL_KEEP_CLAIM).bind(k, owner, until)));
  } catch (e) {
    console.error("picture claim extension failed", (e && e.message) || String(e));
  }
}

// Deletes the claims whose lease has run out and the day rows older than two days. Best effort;
// never throws.
export async function pruneClaims(env, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return;
  try {
    await db.batch([
      db.prepare(SQL_PRUNE_CLAIMS).bind(now),
      db.prepare(SQL_PRUNE_DAILY).bind(dayOf(now - 2 * 86400000)),
    ]);
  } catch (e) {
    console.error("claim prune failed", (e && e.message) || String(e));
  }
}

// Gives back bytes reserved but not stored. Best effort; never throws, never below zero.
export async function release(env, give, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return;
  try {
    await db.prepare(SQL_RELEASE).bind(periodOf(now), Math.max(0, give.bytes || 0), Math.max(0, give.pending || 0)).run();
  } catch (e) {
    console.error("quota release failed", (e && e.message) || String(e));
  }
}

// Adds operations already made (the retention sweep's) without checking a cap. Never throws.
export async function spend(env, ops, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return;
  const p = periodOf(now);
  try {
    await db.batch([
      db.prepare(SQL_INHERIT).bind(p),
      db.prepare(SQL_SEED).bind(p),
      db.prepare(SQL_SPEND).bind(p, ops.a || 0, ops.bw || 0, ops.bv || 0),
    ]);
  } catch (e) {
    console.error("quota spend failed", (e && e.message) || String(e));
  }
}

// A bucket whose put and list calls count as Class A and get and head calls as Class B
// into *counts*; delete is free.
export function meterBucket(bucket, counts) {
  const wrap = (fn, key) => (...args) => { counts[key] += 1; return fn.apply(bucket, args); };
  return {
    put: wrap(bucket.put, "a"), list: wrap(bucket.list, "a"),
    get: wrap(bucket.get, "bw"), head: wrap(bucket.head, "bw"),
    delete: (...args) => bucket.delete(...args),
  };
}

const lease = { left: 0, key: null };

// Takes one view (one Class B) from this isolate's lease, reserving LEASE_SIZE more from
// the counter when the lease is empty. A lease lost with its isolate only ever counts more
// than was used. Returns { ok } or { ok: false, reason }.
export async function takeView(env, now = Date.now()) {
  const key = `${periodOf(now)}`;
  if (lease.key !== key) { lease.left = 0; lease.key = key; }
  if (lease.left > 0) { lease.left -= 1; return { ok: true }; }
  const got = await reserve(env, { bv: LEASE_SIZE }, now);
  if (!got.ok) return got;
  lease.left = LEASE_SIZE - 1;
  return { ok: true };
}

export function resetLease() { lease.left = 0; lease.key = null; }

let statusCache = null;

export function resetStatusCache() { statusCache = null; }

// { accepting, reason } for the capability answer: false when the counter cannot be read or
// any cap is at ACCEPTING_FRACTION. Cached for STATUS_TTL_MS in this isolate.
export async function status(env, now = Date.now()) {
  if (statusCache && now - statusCache.at < STATUS_TTL_MS) return statusCache.value;
  let value;
  const db = env.QUOTA;
  if (!db) {
    value = { accepting: false, reason: "unavailable" };
  } else {
    try {
      const row = await db.prepare(SQL_LATEST).first();
      const today = await db.prepare(SQL_DAY_ROW).bind(dayOf(now)).first();
      const c = capsFrom(env);
      const dc = dailyCaps(c);
      const thisMonth = row && row.period === periodOf(now);
      const used = row
        ? { bytes: row.bytes, pending: row.pending, a: thisMonth ? row.a : 0,
            bw: thisMonth ? row.bw : 0, bv: thisMonth ? row.bv : 0 }
        : { bytes: 0, pending: 0, a: 0, bw: 0, bv: 0 };
      const full = used.bytes >= c.bytes * ACCEPTING_FRACTION
        || used.pending >= c.pending * ACCEPTING_FRACTION
        || used.a >= c.classA * ACCEPTING_FRACTION
        || used.bw >= c.classBWrites * ACCEPTING_FRACTION
        || used.bv >= c.classBViews * ACCEPTING_FRACTION
        || (today && (today.a >= dc.a * ACCEPTING_FRACTION || today.bv >= dc.bv * ACCEPTING_FRACTION
          || today.bw >= dc.bw * ACCEPTING_FRACTION));
      value = full ? { accepting: false, reason: "quota" } : { accepting: true, reason: "" };
    } catch (e) {
      console.error("quota status failed", (e && e.message) || String(e));
      value = { accepting: false, reason: "unavailable" };
    }
  }
  statusCache = { at: now, value };
  return value;
}

// Sets the stored and pending byte counters to what the bucket really holds, without ever
// going below bytes reserved while the listing ran: the counters are read first (b0, p0),
// then the bucket is listed, then bytes = listed + max(0, now - b0). *listed* is
// { bytes, pending }. Returns true when written. Never throws.
export async function reconcile(env, listed, before, now = Date.now()) {
  const db = env.QUOTA;
  if (!db) return false;
  const p = periodOf(now);
  try {
    await db.batch([
      db.prepare(SQL_INHERIT).bind(p),
      db.prepare(SQL_SEED).bind(p),
      db.prepare(SQL_RECONCILE).bind(p, listed.bytes, before.bytes, listed.pending, before.pending),
    ]);
    return true;
  } catch (e) {
    console.error("quota reconcile failed", (e && e.message) || String(e));
    return false;
  }
}

// The latest counter row ({ bytes, pending, ... }) or null when unreadable; never throws.
export async function readCounters(env) {
  const db = env.QUOTA;
  if (!db) return null;
  try { return (await db.prepare(SQL_LATEST).first()) || { bytes: 0, pending: 0, a: 0, bw: 0, bv: 0 }; } catch (e) {
    console.error("quota read failed", (e && e.message) || String(e));
    return null;
  }
}
