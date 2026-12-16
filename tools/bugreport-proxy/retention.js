// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Daily sweep that deletes the pictures of closed issues. Records i/<id> (written
// by attachments.js before an issue exists) name the a/ keys of one report in their
// customMetadata: keys, created, issue (number or empty), missing_since.
//
// One run makes at most SUBREQUEST_BUDGET subrequests (every R2, D1 and GitHub call), which fits
// the 50 a Worker may make per invocation on the Workers Free plan. The order is: the bucket
// listing (page by page), the cleanup that needs no GitHub, the GitHub steps, then the
// deletions that end a run. What does not fit is left to the next run.

import { meterBucket, pruneClaims, readCounters, reconcile, spend } from "./quota.js";

export const GRACE_DAYS = 7;
export const ORPHAN_AGE_DAYS = 2;
export const MAX_LOOKUPS = 15;
export const MAX_RECORD_DELETES = 50;
export const MAX_NUMBERLESS = 60;
export const DELETE_BATCH = 1000;
export const MAX_ISSUE_PAGES = 5;
export const MAX_CLOSED_PAGES = 5;
export const PENDING_AGE_DAYS = 1;
// Subrequests one run may make; a Worker on the Workers Free plan may make 50 per invocation.
export const SUBREQUEST_BUDGET = 44;
// Pages of 1000 objects one run lists; a bucket that needs more is not cleaned of orphans or
// reconciled until a run can read all of it.
export const MAX_LIST_PAGES = 10;
const LIST_PAGE = 1000;
// Calls kept back for the end of a run: the deletion of closed issues' pictures, the counter
// reconciliation, the status file and the operation counter.
const END_RESERVE = 5;
const TOKEN_CALLS = 2;
const DAY = 86400000;
const HOUR = 3600000;

class OutOfBudget extends Error {}

class Budget {
  constructor(limit = SUBREQUEST_BUDGET) { this.limit = limit; this.used = 0; }
  // Counts *n* calls; false (and nothing counted) when they do not fit the budget.
  take(n = 1) {
    if (this.used + n > this.limit) return false;
    this.used += n;
    return true;
  }
  // Calls still available before the END_RESERVE.
  left() { return Math.max(0, this.limit - this.used - END_RESERVE); }
  has(n = 1) { return this.left() >= n; }
}

// *bucket* with every call counted in *budget*; a call past the budget throws OutOfBudget.
function limited(bucket, budget) {
  const wrap = (fn) => (...args) => {
    if (!budget.take()) throw new OutOfBudget("run budget used up");
    return fn.apply(bucket, args);
  };
  return { put: wrap(bucket.put), list: wrap(bucket.list), get: wrap(bucket.get), head: wrap(bucket.head), delete: wrap(bucket.delete) };
}

function ghHeaders(token) {
  return {
    "Authorization": `Bearer ${token}`,
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "localm-proxy",
  };
}

function ghGet(token, path, budget) {
  if (!budget.take()) throw new OutOfBudget("run budget used up");
  return fetch(`https://api.github.com${path}`, { method: "GET", headers: ghHeaders(token) });
}

function ageMs(iso, now) {
  const t = Date.parse(iso || "");
  return Number.isFinite(t) ? now - t : null;
}

// Deletes *keys* in calls of at most DELETE_BATCH keys. Returns the keys of the calls that
// succeeded; a call that fails is logged under *what* and its keys are tried again by the next run.
async function deleteKeys(bucket, keys, what, failed) {
  const removed = [];
  for (let i = 0; i < keys.length; i += DELETE_BATCH) {
    const chunk = keys.slice(i, i + DELETE_BATCH);
    try {
      await bucket.delete(chunk);
      removed.push(...chunk);
    } catch (e) {
      if (e instanceof OutOfBudget) throw e;
      failed.push(what);
      console.error(`${what} delete failed`, chunk.length, (e && e.message) || String(e));
    }
  }
  return removed;
}

const KEY_LINK = /\/a\/([0-9a-f]{32})\.(?:png|jpg|txt)\b/g;

// The issue number that links each picture key, read from the newest issues down to one
// created at or before *oldest* (ms), at most *maxPages* pages. complete is true only when the
// list was read back to an item created at or before *oldest*, or down to number 1 (nothing
// older exists); a short or empty answer alone is not proof, so a key found nowhere is then not
// called unlinked.
async function issuesLinkingKeys(env, token, oldest, maxPages, budget) {
  const found = new Map();
  for (let page = 1; page <= maxPages; page++) {
    const res = await ghGet(token, `/repos/${env.TARGET_REPO}/issues?state=all&sort=created&direction=desc&per_page=100&page=${page}`, budget);
    if (!res.ok) return { found, complete: false };
    const arr = await res.json();
    if (!Array.isArray(arr)) return { found, complete: false };
    let reached = false;
    let lowest = Infinity;
    for (const it of arr) {
      const created = Date.parse(it.created_at || "");
      if (Number.isFinite(created) && created <= oldest) reached = true;
      if (Number.isInteger(it.number) && it.number < lowest) lowest = it.number;
      if (it.pull_request) continue;
      for (const m of String(it.body || "").matchAll(KEY_LINK)) found.set(m[1], it.number);
    }
    if (arr.length < 100 && lowest <= 1) reached = true;
    if (reached) return { found, complete: true };
  }
  return { found, complete: false };
}

// Gives a record with no issue number its number from the issue that links its pictures,
// and deletes the record and its pictures when no issue links them. Only records older
// than ORPHAN_AGE_DAYS are looked at, at most MAX_NUMBERLESS a run (newest first, the window
// moving on by a day's worth each day) and at most as many as the run budget allows; when the
// issue list was not read back far enough nothing is deleted.
async function resolveNumberless(env, token, bucket, records, now, status, budget, forget) {
  const all = records.filter((r) => {
    if (r.issue !== null || r.keys.length === 0) return false;
    const age = ageMs(r.created, now);
    return age !== null && age >= ORPHAN_AGE_DAYS * DAY;
  }).sort((a, b) => Date.parse(b.created) - Date.parse(a.created));
  if (!all.length) return;
  const pages = Math.min(MAX_ISSUE_PAGES, Math.floor(budget.left() / 3));
  if (pages < 1) { status.skipped += all.length; return; }
  const from = (Math.floor(now / DAY) * MAX_NUMBERLESS) % all.length;
  const due = [...all.slice(from), ...all.slice(0, from)].slice(0, MAX_NUMBERLESS);
  const oldest = Math.min(...due.map((r) => Date.parse(r.created))) - HOUR;
  let result;
  try {
    result = await issuesLinkingKeys(env, token, oldest, pages, budget);
  } catch (e) {
    if (e instanceof OutOfBudget) return;
    console.error("issue list for unnumbered records failed", (e && e.message) || String(e));
    return;
  }
  for (const r of due) {
    if (!budget.has(1)) { status.skipped += 1; continue; }
    const number = r.keys.map((k) => result.found.get(k)).find((n) => n !== undefined);
    try {
      if (number !== undefined) {
        const meta = { ...r.meta, issue: String(number) };
        await bucket.put(r.name, "", { customMetadata: meta });
        r.meta = meta;
        r.issue = number;
        status.healed += 1;
      } else if (result.complete) {
        if (await deleteRecords(bucket, [r], status, forget)) {
          records.splice(records.indexOf(r), 1);
          status.unlinked_deleted += 1;
        }
      }
    } catch (e) {
      if (e instanceof OutOfBudget) return;
      console.error("unnumbered record update failed", r.name, (e && e.message) || String(e));
    }
  }
}

// Deletes the pictures and the records of *list* together, in calls of at most DELETE_BATCH
// keys. Returns how many records were deleted; a call that fails is logged and its records are
// found again by the next run.
async function deleteRecords(bucket, list, status, onGone) {
  const failed = [];
  const names = list.flatMap((r) => [...r.keys.map((key) => `a/${key}`), r.name]);
  const done = new Set(await deleteKeys(bucket, names, "record", failed));
  let removed = 0;
  for (const r of list) {
    if (done.has(r.name)) {
      removed += 1;
      if (onGone) onGone(r);
      status.deleted_issues += 1;
      status.deleted_files += r.keys.length;
      console.log("retention: deleted pictures of issue", r.issue, r.keys.length);
    } else {
      status.skipped += 1;
    }
  }
  return removed;
}

// Runs one sweep; always writes sweep/last.json. *token* is the installation token, or a
// function that returns { token } or { error: { status } } when the GitHub steps need it. The
// cleanup that needs no GitHub runs first and does not depend on the token. Returns the status
// object it wrote.
export async function retentionSweep(env, token, now = Date.now()) {
  const budget = new Budget();
  const counts = { a: 0, bw: 0, bv: 0 };
  const metered = meterBucket(env.ATTACHMENTS, counts);
  const bucket = limited(metered, budget);
  const work = { ...env, ATTACHMENTS: bucket };
  const getAuth = typeof token === "function" ? token : async () => ({ token });
  const status = {
    at: new Date(now).toISOString(), examined: 0, deleted_issues: 0, deleted_files: 0,
    skipped: 0, orphans_deleted: 0, pending_deleted: 0, healed: 0, unlinked_deleted: 0, reconciled: false, error: null,
    pass: "continues",
  };
  const note = (message) => {
    status.error = [status.error, message].filter(Boolean).join("; ").slice(0, 200);
  };
  budget.take();
  const before = await readCounters(env);
  const held = { bytes: 0, pending: 0, complete: false };
  try {
    await sweep(work, getAuth, now, status, budget, held, note, before);
  } catch (e) {
    if (e instanceof OutOfBudget) {
      note("run budget used up, the rest continues in the next run");
    } else {
      note(String((e && e.message) || e));
      console.error("retention sweep failed", (e && e.stack) || String(e));
    }
  }
  if (before && held.complete) {
    budget.take();
    status.reconciled = await reconcile(env, { bytes: held.bytes, pending: held.pending },
      { bytes: held.b0, pending: before.pending }, now);
  }
  try {
    budget.take();
    await metered.put("sweep/last.json", JSON.stringify(status), { httpMetadata: { contentType: "application/json" } });
  } catch (e) {
    console.error("sweep status write failed", (e && e.message) || String(e));
  }
  budget.take();
  await spend(env, counts, now);
  return status;
}

const STATE_KEY = "sweep/state.json";

// Lists *prefix* page by page from *start*, calling visit(objects) for each page, while
// pages.left allows. Returns { complete, cursor }: complete is false (and cursor says where to
// go on) when the pages of this run ran out first.
async function listPrefix(bucket, prefix, options, pages, start, visit) {
  let cursor = start;
  do {
    if (pages.left <= 0) return { complete: false, cursor };
    pages.left -= 1;
    const page = await bucket.list({ prefix, cursor, limit: LIST_PAGE, ...options });
    visit(page.objects);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return { complete: true, cursor: undefined };
}

// The progress of the pass over a/ that the last run left: { cursor, bytes, b0 } (the next
// listing cursor, the bytes of the a/ objects listed so far, and the byte counter when the pass
// began), or null when there is none or it cannot be read.
async function readState(bucket) {
  try {
    const obj = await bucket.get(STATE_KEY);
    if (!obj || !obj.body) return null;
    const state = JSON.parse(await new Response(obj.body).text());
    return state && typeof state.cursor === "string" && Number.isFinite(state.bytes) && Number.isFinite(state.b0)
      ? state : null;
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    console.error("sweep state unreadable, the pass starts again", (e && e.message) || String(e));
    return null;
  }
}

async function sweep(env, getAuth, now, status, budget, held, note, before) {
  const bucket = env.ATTACHMENTS;
  const failed = [];
  const pages = { left: MAX_LIST_PAGES };
  const old = (o, days) => o.uploaded && now - new Date(o.uploaded).getTime() >= days * DAY;

  const state = await readState(bucket);

  // pending/ first, so abandoned uploads are cleared whatever else the bucket holds.
  const overdue = new Map();
  let pendingBytes = 0;
  let pendingDone = false;
  try {
    pendingDone = (await listPrefix(bucket, "pending/", {}, pages, undefined, (objects) => {
      for (const o of objects) {
        pendingBytes += o.size || 0;
        if (old(o, PENDING_AGE_DAYS)) overdue.set(o.key, o.size || 0);
      }
    })).complete;
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    failed.push("pending listing");
    console.error("pending listing failed", (e && e.message) || String(e));
  }

  // the records, which say which a/ objects are named.
  const records = [];
  const named = new Set();
  let keyless = 0;
  let recordsDone = false;
  try {
    recordsDone = (await listPrefix(bucket, "i/", { include: ["customMetadata"] }, pages, undefined, (objects) => {
      for (const o of objects) {
        const meta = o.customMetadata || {};
        const keys = String(meta.keys || "").split(",").filter((k) => /^[0-9a-f]{32}$/.test(k));
        if (keys.length === 0) keyless += 1;
        for (const k of keys) named.add(k);
        records.push({
          name: o.key, keys,
          issue: /^\d+$/.test(meta.issue || "") ? Number(meta.issue) : null,
          created: meta.created || "",
          missing_since: meta.missing_since || "",
          meta,
        });
      }
    })).complete;
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    failed.push("record listing");
    console.error("record listing failed", (e && e.message) || String(e));
  }
  if (recordsDone && keyless > 0) failed.push("orphans skipped, a record names no pictures");

  // a/ from where the last run stopped; an object is judged only against a complete record list.
  const judge = recordsDone && keyless === 0;
  const aSizes = new Map();
  const stale = [];
  let aBytes = state ? state.bytes : 0;
  const b0 = state ? state.b0 : (before ? before.bytes : 0);
  let aDone = false;
  let aCursor;
  try {
    const listed = await listPrefix(bucket, "a/", {}, pages, state ? state.cursor : undefined, (objects) => {
      for (const o of objects) {
        const key = o.key.slice(2);
        aBytes += o.size || 0;
        aSizes.set(key, { size: o.size || 0 });
        if (judge && old(o, ORPHAN_AGE_DAYS) && !named.has(key)) stale.push(`a/${key}`);
      }
    });
    aDone = listed.complete;
    aCursor = listed.cursor;
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    failed.push("picture listing");
    console.error("picture listing failed", (e && e.message) || String(e));
  }

  let freed = 0;
  let freedPending = 0;
  try {
    const gone = await deleteKeys(bucket, [...overdue.keys()], "pending", failed);
    status.pending_deleted = gone.length;
    for (const key of gone) { freed += overdue.get(key); freedPending += overdue.get(key); }
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    failed.push("pending");
  }
  try {
    const gone = await deleteKeys(bucket, stale, "orphan", failed);
    status.orphans_deleted = gone.length;
    for (const name of gone) freed += aSizes.get(name.slice(2)).size;
  } catch (e) {
    if (e instanceof OutOfBudget) throw e;
    failed.push("orphan");
  }
  if (budget.take()) await pruneClaims(env, now);
  if (failed.length) note(`cleanup failed: ${[...new Set(failed)].join(", ")}`);
  status.pass = pendingDone && recordsDone && aDone ? "complete" : "continues";

  // where the pass over a/ goes on in the next run, or that it finished.
  if (aDone && state) {
    await bucket.put(STATE_KEY, JSON.stringify({ cursor: null }), { httpMetadata: { contentType: "application/json" } });
  } else if (!aDone && aCursor !== undefined) {
    await bucket.put(STATE_KEY, JSON.stringify({ cursor: aCursor, bytes: aBytes, b0 }),
      { httpMetadata: { contentType: "application/json" } });
  }

  if (pendingDone && aDone) {
    held.bytes = Math.max(0, pendingBytes + aBytes - freed);
    held.pending = Math.max(0, pendingBytes - freedPending);
    held.b0 = b0;
    held.complete = true;
  }
  const scan = { records, aSizes };
  await githubSteps(env, getAuth, bucket, records, scan, now, status, budget, held, note);
}

// The steps that need GitHub: closed issues, unnumbered records, lookups of open ones. The
// pictures of the closed issues found first are deleted before any lookup is made, the rest at
// the end.
async function githubSteps(env, getAuth, bucket, records, scan, now, status, budget, held, note) {
  if (!budget.take(TOKEN_CALLS)) throw new OutOfBudget("run budget used up");
  const auth = await getAuth();
  if (auth.error) {
    note(`no issue token (status ${auth.error.status})`);
    return;
  }
  const token = auth.token;
  const repo = await ghGet(token, `/repos/${env.TARGET_REPO}`, budget);
  if (repo.status !== 200) throw new Error(`repository lookup returned ${repo.status}`);

  const closed = new Map();
  for (let page = 1; page <= MAX_CLOSED_PAGES && budget.has(1); page++) {
    const closedList = await ghGet(token, `/repos/${env.TARGET_REPO}/issues?state=closed&sort=updated&direction=desc&per_page=100&page=${page}`, budget);
    if (!closedList.ok) break;
    const arr = await closedList.json();
    if (!Array.isArray(arr)) break;
    for (const it of arr) {
      if (!it.pull_request && it.closed_at) closed.set(it.number, it.closed_at);
    }
    if (arr.length < 100) break;
  }

  const forget = (r) => {
    for (const k of r.keys) {
      const v = scan.aSizes.get(k);
      if (v) held.bytes = Math.max(0, held.bytes - v.size);
    }
  };
  const remove = async (list) => {
    status.skipped += Math.max(0, list.length - MAX_RECORD_DELETES);
    const slice = list.slice(0, MAX_RECORD_DELETES);
    if (slice.length) await deleteRecords(bucket, slice, status, forget);
  };

  await resolveNumberless(env, token, bucket, records, now, status, budget, forget);

  const closedDeletes = [];
  const lookupQueue = [];
  for (const r of records) {
    status.examined += 1;
    if (r.issue === null || r.keys.length === 0) { status.skipped += 1; continue; }
    if (closed.has(r.issue)) {
      const age = ageMs(closed.get(r.issue), now);
      if (age !== null && age >= GRACE_DAYS * DAY) closedDeletes.push(r);
      continue;
    }
    lookupQueue.push(r);
  }
  await remove(closedDeletes);

  const toDelete = [];
  const deleteOnNotFound = [];
  let lookups = 0;
  let notFound = 0;
  const start = lookupQueue.length ? (Math.floor(now / DAY) * MAX_LOOKUPS) % lookupQueue.length : 0;
  for (const r of [...lookupQueue.slice(start), ...lookupQueue.slice(0, start)]) {
    if (lookups >= MAX_LOOKUPS || !budget.has(2)) { status.skipped += 1; continue; }
    lookups += 1;
    let res;
    try { res = await ghGet(token, `/repos/${env.TARGET_REPO}/issues/${r.issue}`, budget); } catch (e) {
      if (e instanceof OutOfBudget) { status.skipped += 1; continue; }
      console.error("issue lookup failed", r.issue, (e && e.message) || String(e));
      status.skipped += 1;
      continue;
    }
    if (res.status === 404) {
      notFound += 1;
      if (!r.missing_since) {
        await bucket.put(r.name, "", { customMetadata: { ...r.meta, missing_since: new Date(now).toISOString() } });
      } else {
        const age = ageMs(r.missing_since, now);
        if (age !== null && age >= GRACE_DAYS * DAY) deleteOnNotFound.push(r);
      }
      continue;
    }
    if (res.status !== 200) { status.skipped += 1; continue; }
    const issue = await res.json();
    if (r.missing_since) {
      await bucket.put(r.name, "", { customMetadata: { ...r.meta, missing_since: "" } });
    }
    if (issue.state === "closed" && issue.closed_at) {
      const age = ageMs(issue.closed_at, now);
      if (age !== null && age >= GRACE_DAYS * DAY) toDelete.push(r);
    }
  }

  const systemic = lookups >= 3 && notFound * 2 > lookups;
  if (systemic) {
    console.error("retention sweep: most lookups returned 404, deleting nothing for missing issues", notFound, lookups);
    status.skipped += deleteOnNotFound.length;
  } else {
    toDelete.push(...deleteOnNotFound);
  }
  await remove(toDelete);
}

// Writes sweep/last.json for a sweep that could not run, so the capability answer shows it.
export async function recordSweepFailure(env, message, now = Date.now()) {
  const status = {
    at: new Date(now).toISOString(), examined: 0, deleted_issues: 0, deleted_files: 0,
    skipped: 0, orphans_deleted: 0, pending_deleted: 0, healed: 0, unlinked_deleted: 0,
    reconciled: false, error: String(message).slice(0, 200),
  };
  try {
    await env.ATTACHMENTS.put("sweep/last.json", JSON.stringify(status), { httpMetadata: { contentType: "application/json" } });
  } catch (e) {
    console.error("sweep status write failed", (e && e.message) || String(e));
  }
  return status;
}
