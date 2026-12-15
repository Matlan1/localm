// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Daily sweep that deletes the pictures of closed issues. Records i/<id> (written
// by attachments.js before an issue exists) name the a/ keys of one report in their
// customMetadata: keys, created, issue (number or empty), missing_since.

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
const DAY = 86400000;
const HOUR = 3600000;

function ghHeaders(token) {
  return {
    "Authorization": `Bearer ${token}`,
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "localm-proxy",
  };
}

function ghGet(token, path) {
  return fetch(`https://api.github.com${path}`, { method: "GET", headers: ghHeaders(token) });
}

async function listAll(bucket, options) {
  const out = [];
  let cursor;
  do {
    const page = await bucket.list({ ...options, cursor });
    out.push(...page.objects);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return out;
}

function ageMs(iso, now) {
  const t = Date.parse(iso || "");
  return Number.isFinite(t) ? now - t : null;
}

async function deleteRecord(bucket, record) {
  if (record.keys.length) await bucket.delete(record.keys.map((key) => `a/${key}`));
  await bucket.delete(record.name);
}

// Deletes *keys* in calls of at most DELETE_BATCH keys. Returns how many were deleted; a call
// that fails is logged under *what* and its keys are tried again by the next run.
async function deleteKeys(bucket, keys, what, failed) {
  let removed = 0;
  for (let i = 0; i < keys.length; i += DELETE_BATCH) {
    const chunk = keys.slice(i, i + DELETE_BATCH);
    try {
      await bucket.delete(chunk);
      removed += chunk.length;
    } catch (e) {
      failed.push(what);
      console.error(`${what} delete failed`, chunk.length, (e && e.message) || String(e));
    }
  }
  return removed;
}

const KEY_LINK = /\/a\/([0-9a-f]{32})\.(?:png|jpg)\b/g;

// The issue number that links each picture key, read from the newest issues down to one
// created at or before *oldest* (ms). complete is true only when the list was read back to
// an item created at or before *oldest*, or down to number 1 (nothing older exists); a short
// or empty answer alone is not proof, so a key found nowhere is then not called unlinked.
async function issuesLinkingKeys(env, token, oldest) {
  const found = new Map();
  for (let page = 1; page <= MAX_ISSUE_PAGES; page++) {
    const res = await ghGet(token, `/repos/${env.TARGET_REPO}/issues?state=all&sort=created&direction=desc&per_page=100&page=${page}`);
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
// moving on by a day's worth each day); when the issue list was not read back far enough
// nothing is deleted.
async function resolveNumberless(env, token, bucket, records, now, status) {
  const all = records.filter((r) => {
    if (r.issue !== null || r.keys.length === 0) return false;
    const age = ageMs(r.created, now);
    return age !== null && age >= ORPHAN_AGE_DAYS * DAY;
  }).sort((a, b) => Date.parse(b.created) - Date.parse(a.created));
  if (!all.length) return;
  const from = (Math.floor(now / DAY) * MAX_NUMBERLESS) % all.length;
  const due = [...all.slice(from), ...all.slice(0, from)].slice(0, MAX_NUMBERLESS);
  const oldest = Math.min(...due.map((r) => Date.parse(r.created))) - HOUR;
  let result;
  try {
    result = await issuesLinkingKeys(env, token, oldest);
  } catch (e) {
    console.error("issue list for unnumbered records failed", (e && e.message) || String(e));
    return;
  }
  for (const r of due) {
    const number = r.keys.map((k) => result.found.get(k)).find((n) => n !== undefined);
    try {
      if (number !== undefined) {
        const meta = { ...r.meta, issue: String(number) };
        await bucket.put(r.name, "", { customMetadata: meta });
        r.meta = meta;
        r.issue = number;
        status.healed += 1;
      } else if (result.complete) {
        await deleteRecord(bucket, r);
        records.splice(records.indexOf(r), 1);
        status.unlinked_deleted += 1;
      }
    } catch (e) {
      console.error("unnumbered record update failed", r.name, (e && e.message) || String(e));
    }
  }
}

// Runs one sweep with the installation token *token*; always writes sweep/last.json.
// Returns the status object it wrote.
export async function retentionSweep(env, token, now = Date.now()) {
  const counts = { a: 0, bw: 0, bv: 0 };
  const bucket = meterBucket(env.ATTACHMENTS, counts);
  const metered = { ...env, ATTACHMENTS: bucket };
  const before = await readCounters(env);
  const status = {
    at: new Date(now).toISOString(), examined: 0, deleted_issues: 0, deleted_files: 0,
    skipped: 0, orphans_deleted: 0, pending_deleted: 0, healed: 0, unlinked_deleted: 0, reconciled: false, error: null,
  };
  try {
    await sweep(metered, token, now, status);
  } catch (e) {
    status.error = [status.error, String((e && e.message) || e)].filter(Boolean).join("; ").slice(0, 200);
    console.error("retention sweep failed", (e && e.stack) || String(e));
  }
  if (before) status.reconciled = await reconcileBytes(env, bucket, before, now);
  try {
    await bucket.put("sweep/last.json", JSON.stringify(status), { httpMetadata: { contentType: "application/json" } });
  } catch (e) {
    console.error("sweep status write failed", (e && e.message) || String(e));
  }
  await spend(env, counts, now);
  return status;
}

// Lists the whole bucket and sets the byte counters to what it holds (see quota.reconcile).
// Returns true when the counters were written; false, logged, when the listing or the
// counter failed.
async function reconcileBytes(env, bucket, before, now) {
  try {
    const all = await listAll(bucket, {});
    let bytes = 0;
    let pending = 0;
    for (const o of all) {
      bytes += o.size || 0;
      if (o.key.startsWith("pending/")) pending += o.size || 0;
    }
    return await reconcile(env, { bytes, pending }, before, now);
  } catch (e) {
    console.error("quota reconcile listing failed", (e && e.message) || String(e));
    return false;
  }
}

async function listRecords(bucket) {
  const objects = await listAll(bucket, { prefix: "i/", include: ["customMetadata"] });
  return objects.map((o) => {
    const meta = o.customMetadata || {};
    return {
      name: o.key,
      keys: String(meta.keys || "").split(",").filter((k) => /^[0-9a-f]{32}$/.test(k)),
      issue: /^\d+$/.test(meta.issue || "") ? Number(meta.issue) : null,
      created: meta.created || "",
      missing_since: meta.missing_since || "",
      meta,
    };
  });
}

// The cleanup that needs no GitHub call: unfiled uploads older than PENDING_AGE_DAYS, a/
// objects no record names older than ORPHAN_AGE_DAYS, and expired claims. Each step has its
// own error handling; every overdue object is deleted in this run. Returns the names of the
// steps that failed.
async function cleanup(env, now, status) {
  const bucket = env.ATTACHMENTS;
  const failed = [];
  try {
    const overdue = (await listAll(bucket, { prefix: "pending/" }))
      .filter((o) => o.uploaded && now - new Date(o.uploaded).getTime() >= PENDING_AGE_DAYS * DAY)
      .map((o) => o.key);
    status.pending_deleted = await deleteKeys(bucket, overdue, "pending", failed);
  } catch (e) {
    failed.push("pending");
    console.error("pending cleanup failed", (e && e.message) || String(e));
  }
  try {
    const records = await listRecords(bucket);
    const named = new Set(records.flatMap((r) => r.keys));
    const stale = (await listAll(bucket, { prefix: "a/" }))
      .filter((o) => o.uploaded && now - new Date(o.uploaded).getTime() >= ORPHAN_AGE_DAYS * DAY
        && !named.has(o.key.slice(2)))
      .map((o) => o.key);
    status.orphans_deleted = await deleteKeys(bucket, stale, "orphan", failed);
  } catch (e) {
    failed.push("orphan");
    console.error("orphan cleanup failed", (e && e.message) || String(e));
  }
  await pruneClaims(env, now);
  return failed;
}

async function sweep(env, token, now, status) {
  const bucket = env.ATTACHMENTS;
  const failed = await cleanup(env, now, status);
  if (failed.length) status.error = `cleanup failed: ${[...new Set(failed)].join(", ")}`;
  const repo = await ghGet(token, `/repos/${env.TARGET_REPO}`);
  if (repo.status !== 200) throw new Error(`repository lookup returned ${repo.status}`);

  const records = await listRecords(bucket);

  const closed = new Map();
  for (let page = 1; page <= MAX_CLOSED_PAGES; page++) {
    const closedList = await ghGet(token, `/repos/${env.TARGET_REPO}/issues?state=closed&sort=updated&direction=desc&per_page=100&page=${page}`);
    if (!closedList.ok) break;
    const arr = await closedList.json();
    if (!Array.isArray(arr)) break;
    for (const it of arr) {
      if (!it.pull_request && it.closed_at) closed.set(it.number, it.closed_at);
    }
    if (arr.length < 100) break;
  }

  const toDelete = [];
  const deleteOnNotFound = [];
  let lookups = 0;
  let notFound = 0;
  await resolveNumberless(env, token, bucket, records, now, status);
  const lookupQueue = [];
  for (const r of records) {
    status.examined += 1;
    if (r.issue === null || r.keys.length === 0) { status.skipped += 1; continue; }
    if (closed.has(r.issue)) {
      const age = ageMs(closed.get(r.issue), now);
      if (age !== null && age >= GRACE_DAYS * DAY) toDelete.push(r);
      continue;
    }
    lookupQueue.push(r);
  }
  const start = lookupQueue.length ? (Math.floor(now / DAY) * MAX_LOOKUPS) % lookupQueue.length : 0;
  for (const r of [...lookupQueue.slice(start), ...lookupQueue.slice(0, start)]) {
    if (lookups >= MAX_LOOKUPS) { status.skipped += 1; continue; }
    lookups += 1;
    let res;
    try { res = await ghGet(token, `/repos/${env.TARGET_REPO}/issues/${r.issue}`); } catch (e) {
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

  for (const r of toDelete.slice(0, MAX_RECORD_DELETES)) {
    try {
      await deleteRecord(bucket, r);
      status.deleted_issues += 1;
      status.deleted_files += r.keys.length;
      console.log("retention: deleted pictures of issue", r.issue, r.keys.length);
    } catch (e) {
      status.skipped += 1;
      console.error("retention delete failed", r.issue, (e && e.message) || String(e));
    }
  }
  status.skipped += Math.max(0, toDelete.length - MAX_RECORD_DELETES);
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
