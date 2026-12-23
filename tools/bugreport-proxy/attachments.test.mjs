// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Tests for the picture storage routes of the localm proxy Worker, with an in-memory
// R2 bucket and GitHub stubbed. Run: node --test tools/bugreport-proxy/attachments.test.mjs

import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import worker from "./worker.js";
import { resetPictureKey, resetSweepCache } from "./attachments.js";
import { resetLease, resetStatusCache } from "./quota.js";
import { makeBucket, makePng, makeJpeg, sha256Hex } from "./r2-stub.mjs";
import { makeD1 } from "./d1-stub.mjs";

beforeEach(() => { resetLease(); resetStatusCache(); resetSweepCache(); resetPictureKey(); });

const SECRET = "s3cret";
const BASE = "https://proxy.example";
const SKELETON = [
  "# localm bug report: it froze", "", "## What I was doing", "chatting", "",
  "## What happened", "it froze", "", "## App state", "- Model: tiny (loaded)", "",
  "## Environment", "- localm: 0.3.3", "",
].join("\n");

function envWith(bucket, extra = {}) {
  return {
    GITHUB_TOKEN: "ght_issue", TARGET_REPO: "Matlan1/localm", SHARED_SECRET: SECRET,
    ATTACHMENTS: bucket, QUOTA: makeD1(), PUBLIC_BASE_URL: BASE, ...extra,
  };
}

function stubFetch(impl) {
  const orig = globalThis.fetch;
  globalThis.fetch = impl;
  return () => { globalThis.fetch = orig; };
}

function uploadRequest(bytes, { mime = "image/png", sha, name = "shot.png", headers = {}, contentLength = true } = {}) {
  const h = {
    "content-type": "application/octet-stream", "x-localm-token": SECRET, "x-localm-mime": mime,
    "x-localm-sha256": sha === undefined ? sha256Hex(bytes) : sha, "x-localm-name": name, ...headers,
  };
  if (contentLength) h["content-length"] = String(bytes.length);
  return new Request(`${BASE}/attachments`, { method: "POST", headers: h, body: bytes });
}

async function upload(env, bytes, opts) {
  const res = await worker.fetch(uploadRequest(bytes, opts), env);
  return { res, body: await res.json() };
}

function reportRequest(payload, headers = {}) {
  return new Request(`${BASE}/`, {
    method: "POST",
    headers: { "content-type": "application/json", "x-localm-token": SECRET, ...headers },
    body: JSON.stringify(payload),
  });
}

function githubOk(seen = []) {
  return async (url, init) => {
    seen.push({ url: String(url), body: init && init.body ? JSON.parse(init.body) : null });
    return new Response(JSON.stringify({ html_url: "https://github.com/Matlan1/localm/issues/9", number: 9 }), { status: 201 });
  };
}

async function uploaded(env, bytes = makePng(), opts) {
  const { body } = await upload(env, bytes, opts);
  assert.match(body.key, /^[0-9a-f]{32}$/);
  return { key: body.key, mime: (opts && opts.mime) || "image/png", sha256: sha256Hex(bytes), name: (opts && opts.name) || "shot.png" };
}

const keysUnder = (bucket, prefix) => [...bucket.store.keys()].filter((k) => k.startsWith(prefix));

// ------------------------------ capability ------------------------------

test("capability: limits and no sweep yet", async () => {
  const env = envWith(makeBucket());
  const res = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), env);
  assert.equal(res.status, 200);
  const body = await res.json();
  assert.equal(body.max_bytes, 4194304);
  assert.equal(body.max_files, 11);
  assert.deepEqual(body.types, ["image/png", "image/jpeg", "text/plain"]);
  assert.equal(body.last_sweep, null);
  assert.equal(body.sweep_age_hours, null);
  assert.equal(body.accepting, true);
  assert.equal(body.reason, "");
});

test("capability: without the bucket, without a shared secret, or with a wrong one it is refused", async () => {
  const noBucket = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }),
    { ...envWith(makeBucket()), ATTACHMENTS: undefined });
  assert.equal(noBucket.status, 503);
  const noSecret = await worker.fetch(new Request(`${BASE}/attachments`), { ...envWith(makeBucket()), SHARED_SECRET: undefined });
  assert.equal(noSecret.status, 503);
  const noQuota = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }),
    { ...envWith(makeBucket()), QUOTA: undefined });
  assert.equal(noQuota.status, 503);
  const wrong = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": "no" } }), envWith(makeBucket()));
  assert.equal(wrong.status, 401);
});

test("capability reports the last sweep and its age", async () => {
  const bucket = makeBucket();
  const at = new Date(Date.now() - 5 * 3600000 - 60000).toISOString();
  await bucket.put("sweep/last.json", JSON.stringify({ at, error: null }));
  const res = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), envWith(bucket));
  const body = await res.json();
  assert.equal(body.last_sweep.at, at);
  assert.equal(body.sweep_age_hours, 5);
});

// -------------------------------- upload --------------------------------

test("upload: stores the picture under pending/ with its metadata and returns a 32 hex key", async () => {
  const bucket = makeBucket();
  const bytes = makePng();
  const { res, body } = await upload(envWith(bucket), bytes);
  assert.equal(res.status, 201);
  assert.match(body.key, /^[0-9a-f]{32}$/);
  assert.equal(body.bytes, bytes.length);
  const stored = bucket.store.get(`pending/${body.key}`);
  assert.deepEqual([...stored.bytes], [...bytes]);
  assert.equal(stored.httpMetadata.contentType, "image/png");
  assert.deepEqual(stored.customMetadata, { name: "shot.png", mime: "image/png", sha256: sha256Hex(bytes) });
});

test("upload: a JPEG is accepted", async () => {
  const { res } = await upload(envWith(makeBucket()), makeJpeg(), { mime: "image/jpeg", name: "p.jpg" });
  assert.equal(res.status, 201);
});

test("upload: wrong secret 401, no secret configured 503, no bucket 503, nothing stored", async () => {
  const bucket = makeBucket();
  const wrong = await upload(envWith(bucket), makePng(), { headers: { "x-localm-token": "no" } });
  assert.equal(wrong.res.status, 401);
  const open = await upload({ ...envWith(bucket), SHARED_SECRET: undefined }, makePng());
  assert.equal(open.res.status, 503);
  const none = await upload({ ...envWith(bucket), ATTACHMENTS: undefined }, makePng());
  assert.equal(none.res.status, 503);
  const noQuota = await upload({ ...envWith(bucket), QUOTA: undefined }, makePng());
  assert.equal(noQuota.res.status, 503);
  assert.equal(bucket.store.size, 0);
});

test("upload: no Content-Length is a 411 and nothing is written", async () => {
  const bucket = makeBucket();
  const { res } = await upload(envWith(bucket), makePng(), { contentLength: false });
  assert.equal(res.status, 411);
  assert.equal(bucket.calls.filter((c) => c[0] === "put").length, 0);
});

test("upload: over the cap is a 413 without reading the body", async () => {
  const bucket = makeBucket();
  const res = await worker.fetch(uploadRequest(makePng(), { contentLength: false, headers: { "content-length": String(4194304 + 1) } }), envWith(bucket));
  assert.equal(res.status, 413);
  assert.equal(bucket.calls.length, 0);
});

test("upload: a type outside the allowlist is a 415, a bad digest header a 400", async () => {
  const bucket = makeBucket();
  assert.equal((await upload(envWith(bucket), makePng(), { mime: "image/svg+xml" })).res.status, 415);
  assert.equal((await upload(envWith(bucket), makePng(), { mime: "text/html" })).res.status, 415);
  assert.equal((await upload(envWith(bucket), makePng(), { sha: "xyz" })).res.status, 400);
  assert.equal(bucket.store.size, 0);
});

test("upload: a checksum mismatch is a 422 (R2 error 10037), not a 500, and leaves nothing", async () => {
  const bucket = makeBucket();
  const { res, body } = await upload(envWith(bucket), makePng(), { sha: "0".repeat(64) });
  assert.equal(res.status, 422);
  assert.match(body.error, /checksum/);
  assert.equal(bucket.store.size, 0);
});

test("upload: any other R2 failure is a 502", async () => {
  const bucket = makeBucket();
  bucket.failOn = (op) => op === "put";
  const { res } = await upload(envWith(bucket), makePng());
  assert.equal(res.status, 502);
});

test("upload: a body that is not a complete picture of its declared type is refused and deleted", async () => {
  const bucket = makeBucket();
  const junk = new Uint8Array(64).fill(1);
  assert.equal((await upload(envWith(bucket), junk)).res.status, 422);
  assert.equal((await upload(envWith(bucket), makePng(), { mime: "image/jpeg" })).res.status, 422);
  const headerOnly = makePng();
  headerOnly.set(new Uint8Array(12).fill(0), headerOnly.length - 12);
  assert.equal((await upload(envWith(bucket), headerOnly)).res.status, 422);
  const tooShort = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  assert.equal((await upload(envWith(bucket), tooShort)).res.status, 422);
  assert.equal(bucket.store.size, 0);
});

test("upload: the limiter is charged once per started megabyte under the att: key, and a refusal stores nothing", async () => {
  const bucket = makeBucket();
  const keys = [];
  const limiter = { limit: async ({ key }) => { keys.push(key); return { success: true }; } };
  const big = makePng(2.5 * 1048576);
  const reports = { limit: async () => assert.fail("a file must not use the report limit") };
  const { res } = await upload(envWith(bucket, { ATTACH_RATE_LIMIT: limiter, RATE_LIMIT: reports }), big,
    { headers: { "cf-connecting-ip": "9.9.9.9" } });
  assert.equal(res.status, 201);
  assert.deepEqual(keys, ["att:9.9.9.9", "att:9.9.9.9", "att:9.9.9.9"]);
  const refusing = { limit: async () => ({ success: false }) };
  const b2 = makeBucket();
  const denied = await upload(envWith(b2, { ATTACH_RATE_LIMIT: refusing }), makePng());
  assert.equal(denied.res.status, 429);
  assert.ok(denied.body.retry_after > 0);
  assert.equal(b2.store.size, 0);
});

test("upload and report: without the file limiter the report limiter charges them", async () => {
  const bucket = makeBucket();
  const keys = [];
  let allow = 3;  // one upload, the report, one filed file
  const reports = { limit: async ({ key }) => { keys.push(key); return { success: allow-- > 0 }; } };
  const env = envWith(bucket, { RATE_LIMIT: reports });
  const entry = await uploaded(env, makePng());
  const seen = [];
  const { res } = await postWithPictures(env, [entry], seen);
  assert.equal(res.status, 201);
  assert.equal(keys.filter((k) => k.startsWith("att:")).length, 2);
  const denied = await upload(env, makePng());
  assert.equal(denied.res.status, 429);
});

// --------------------------- report with pictures -----------------------

async function postWithPictures(env, entries, seen = []) {
  const restore = stubFetch(githubOk(seen));
  try {
    const res = await worker.fetch(reportRequest({ title: "froze", body: SKELETON, attachments: entries }), env);
    return { res, body: await res.json() };
  } finally { restore(); }
}

test("report: pictures are copied to fresh a/ keys, linked after the report text, and recorded with the issue number", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const png = makePng();
  const jpg = makeJpeg();
  const e1 = await uploaded(env, png);
  const e2 = await uploaded(env, jpg, { mime: "image/jpeg", name: "b.jpg" });
  const seen = [];
  const { res } = await postWithPictures(env, [e1, e2], seen);
  assert.equal(res.status, 201);
  const issueBody = seen[0].body.body;
  assert.ok(issueBody.includes(SKELETON.trim()));
  assert.ok(issueBody.indexOf("## Attached files") > issueBody.indexOf("## Environment"));
  assert.ok(issueBody.length <= 65536);
  const links = [...issueBody.matchAll(/^!\[([A-Za-z0-9._-]+)\]\(https:\/\/proxy\.example\/a\/([0-9a-f]{32})\.(png|jpg)\)$/gm)];
  assert.equal(links.length, 2);
  for (const l of links) assert.ok(![e1.key, e2.key].includes(l[2]), "the a/ key is not the pending key");
  const aKeys = keysUnder(bucket, "a/");
  assert.equal(aKeys.length, 2);
  assert.deepEqual([...bucket.store.get(aKeys.find((k) => k.endsWith(links[0][2]))).bytes], [...png]);
  const meta = bucket.store.get(aKeys[0]).customMetadata;
  assert.equal(meta.sha256.length, 64);
  const records = keysUnder(bucket, "i/");
  assert.equal(records.length, 1);
  const rec = bucket.store.get(records[0]).customMetadata;
  assert.equal(rec.issue, "9");
  assert.deepEqual(rec.keys.split(",").sort(), aKeys.map((k) => k.slice(2)).sort());
  assert.equal(keysUnder(bucket, "pending/").length, 0, "a filed report consumes its pending uploads");
});

test("report: a hostile picture name cannot change the markdown", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const e = await uploaded(env, makePng());
  const seen = [];
  const { res } = await postWithPictures(env, [{ ...e, name: "../x](javascript:alert(1))\n# hi" + "y".repeat(300) }], seen);
  assert.equal(res.status, 201);
  const block = seen[0].body.body.split("## Attached files")[1];
  const lines = block.split("\n").filter(Boolean);
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^!\[(?:[A-Za-z0-9.-]|\\_){1,64}\]\(https:\/\/proxy\.example\/a\/[0-9a-f]{32}\.png\)$/);
});

test("report: an unknown, mismatching, duplicated, malformed or excess picture files nothing", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const cases = [
    [{ ...good, key: "a".repeat(32) }],
    [{ ...good, sha256: "b".repeat(64) }],
    [{ ...good, mime: "image/jpeg" }],
    [good, good],
    [{ ...good, key: "../../../etc/passwd" }],
    [{ ...good, key: good.key.toUpperCase() }],
    Array(12).fill(good),
    "not a list",
    [null],
  ];
  for (const entries of cases) {
    const seen = [];
    const before = bucket.store.size;
    const { res, body } = await postWithPictures(env, entries, seen);
    assert.equal(res.status, 422, JSON.stringify(entries).slice(0, 80));
    assert.equal(body.filed, false);
    assert.equal(seen.length, 0, "no GitHub call");
    assert.equal(bucket.store.size, before, "no copy and no record left");
  }
});

test("report: eleven files, the reporter's five and the report's own parts, are filed", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const entries = [];
  for (let i = 0; i < 11; i++) {
    const text = new TextEncoder().encode(`line ${i}\n`);
    entries.push(await uploaded(env, text, { mime: "text/plain", name: `log-${i}.txt` }));
  }
  const seen = [];
  const { res } = await postWithPictures(env, entries, seen);
  assert.equal(res.status, 201);
  assert.equal([...seen[0].body.body.matchAll(/^- \[log-\d+\.txt\]\(/gm)].length, 11);
});

test("report: an empty attachments list is a plain report that never touches storage", async () => {
  const bucket = makeBucket();
  const seen = [];
  const { res } = await postWithPictures(envWith(bucket), [], seen);
  assert.equal(res.status, 201);
  assert.equal(seen[0].body.body, "> Submitted by a localm user through the built-in bug reporter.\n\n" + SKELETON);
  assert.equal(bucket.calls.length, 0);
});

test("report: pictures need the shared secret to be set", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const seen = [];
  const { res } = await postWithPictures({ ...env, SHARED_SECRET: undefined }, [good], seen);
  assert.equal(res.status, 503);
  assert.equal(seen.length, 0);
});

test("report: when GitHub refuses the issue the copies and the record are deleted and pending/ is kept", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const restore = stubFetch(async () => new Response("forbidden", { status: 403 }));
  try {
    const res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env);
    assert.equal(res.status, 502);
  } finally { restore(); }
  assert.equal(keysUnder(bucket, "a/").length, 0);
  assert.equal(keysUnder(bucket, "i/").length, 0);
  assert.equal(keysUnder(bucket, "pending/").length, 1);
});

test("report: when the GitHub call throws the copies and the record are deleted", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const restore = stubFetch(async () => { throw new Error("network down"); });
  const origError = console.error;
  console.error = () => {};
  try {
    const res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env);
    assert.equal(res.status, 500);
  } finally { restore(); console.error = origError; }
  assert.equal(keysUnder(bucket, "a/").length, 0);
  assert.equal(keysUnder(bucket, "i/").length, 0);
});

test("report: a pending key is single-use; a second report naming it is refused, files nothing and deletes nothing of the first", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const first = await postWithPictures(env, [good]);
  assert.equal(first.res.status, 201);
  const aAfterFirst = keysUnder(bucket, "a/");
  const seen = [];
  const second = await postWithPictures(env, [good], seen);
  assert.equal(second.res.status, 422);
  assert.equal(second.body.filed, false);
  assert.equal(seen.length, 0, "no issue is filed for the reused key");
  assert.deepEqual(keysUnder(bucket, "a/"), aAfterFirst);
  assert.equal(keysUnder(bucket, "i/").length, 1);
});

test("report: reusing one pending upload cannot fill the bucket, however many reports name it", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  let filed = 0;
  for (let i = 0; i < 6; i++) {
    const { res } = await postWithPictures(env, [good]);
    if (res.status === 201) filed += 1;
  }
  assert.equal(filed, 1);
  assert.equal(keysUnder(bucket, "a/").length, 1);
});

test("report: two reports filed at once with the same pending key: exactly one is filed", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const restore = stubFetch(githubOk([]));
  let results;
  try {
    results = await Promise.all([1, 2, 3].map(() => worker.fetch(
      reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env)));
  } finally { restore(); }
  assert.deepEqual(results.map((r) => r.status).sort(), [201, 422, 422]);
  assert.equal(keysUnder(bucket, "a/").length, 1);
});

test("report: a refused issue gives the pending key back so the same upload can be filed again", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const restore = stubFetch(async () => new Response("down", { status: 500 }));
  try {
    const first = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env);
    assert.equal(first.status, 502);
  } finally { restore(); }
  assert.equal(keysUnder(bucket, "pending/").length, 1);
  const again = await postWithPictures(env, [good]);
  assert.equal(again.res.status, 201);
});

test("report: filing a report frees the pending bytes in the counters", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const png = makePng();
  const good = await uploaded(env, png);
  const before = env.QUOTA.db.prepare("SELECT bytes, pending FROM quota").get();
  assert.equal(before.pending, png.length);
  const { res } = await postWithPictures(env, [good]);
  assert.equal(res.status, 201);
  const after = env.QUOTA.db.prepare("SELECT bytes, pending FROM quota").get();
  assert.equal(after.pending, 0);
  assert.equal(after.bytes, png.length, "only the a/ copy is stored now");
});

test("report: a claim held by another filing is given up after its lease so a crashed filing does not block the key for good", async () => {
  const { claimKeys, CLAIM_LEASE_MS } = await import("./quota.js");
  const env = envWith(makeBucket());
  const key = "a".repeat(32);
  const t0 = Date.now();
  const first = await claimKeys(env, [key], t0);
  assert.equal(first.ok, true);
  assert.equal((await claimKeys(env, [key], t0 + 1000)).reason, "used");
  assert.equal((await claimKeys(env, [key], t0 + CLAIM_LEASE_MS + 1)).ok, true);
});

test("report: each named picture costs a rate-limit token when the report is filed, and a refusal files nothing", async () => {
  const bucket = makeBucket();
  const taken = [];
  let allow = 100;
  const limiter = { limit: async ({ key }) => { taken.push(key); return { success: allow-- > 0 }; } };
  const env = envWith(bucket, { ATTACH_RATE_LIMIT: limiter });
  const a = await uploaded(env, makePng());
  const b = await uploaded(env, makePng(), { name: "b.png" });
  taken.length = 0;
  const { res } = await postWithPictures(env, [a, b]);
  assert.equal(res.status, 201);
  assert.equal(taken.filter((k) => k.startsWith("att:")).length, 2);
  const c = await uploaded(env, makePng(), { name: "c.png" });
  allow = 0;
  const seen = [];
  const denied = await postWithPictures(env, [c], seen);
  assert.equal(denied.res.status, 429);
  assert.equal(seen.length, 0);
  assert.equal(keysUnder(bucket, "a/").length, 2);
});

test("report: a failed retention record write refuses the report and removes the copies", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  bucket.failOn = (op, key) => op === "put" && key.startsWith("i/");
  const origError = console.error;
  console.error = () => {};
  const seen = [];
  let out;
  try { out = await postWithPictures(env, [good], seen); } finally { console.error = origError; }
  assert.equal(out.res.status, 502);
  assert.equal(seen.length, 0);
  assert.equal(keysUnder(bucket, "a/").length, 0);
});

test("report: a record update that fails after the issue exists still files the report and keeps a numberless record", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  let recordPuts = 0;
  bucket.failOn = (op, key) => op === "put" && key.startsWith("i/") && ++recordPuts > 1;
  const origError = console.error;
  console.error = () => {};
  let out;
  try { out = await postWithPictures(env, [good]); } finally { console.error = origError; }
  assert.equal(out.res.status, 201);
  assert.equal(recordPuts, 4);
  const rec = bucket.store.get(keysUnder(bucket, "i/")[0]);
  assert.equal(rec.customMetadata.issue, "");
  assert.equal(keysUnder(bucket, "a/").length, 1);
});

test("report: a report without attachments reaches GitHub exactly as before", async () => {
  const bucket = makeBucket();
  const seen = [];
  const restore = stubFetch(githubOk(seen));
  try {
    const res = await worker.fetch(reportRequest({ title: "froze", body: SKELETON }), envWith(bucket));
    assert.equal(res.status, 201);
  } finally { restore(); }
  assert.deepEqual(Object.keys(seen[0].body).sort(), ["body", "labels", "title"]);
  assert.equal(seen[0].body.body, "> Submitted by a localm user through the built-in bug reporter.\n\n" + SKELETON);
  assert.equal(bucket.calls.length, 0);
});

// ---------------------------------- serving ------------------------------

async function filedPicture() {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const png = makePng(100);
  const e = await uploaded(env, png);
  await postWithPictures(env, [e]);
  const aKey = keysUnder(bucket, "a/")[0].slice(2);
  return { bucket, env, png, aKey, pendingKey: e.key };
}

test("serve: a filed picture comes back with the fixed headers", async () => {
  const { env, png, aKey } = await filedPicture();
  const res = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), env);
  assert.equal(res.status, 200);
  assert.equal(res.headers.get("content-type"), "image/png");
  assert.equal(res.headers.get("x-content-type-options"), "nosniff");
  assert.equal(res.headers.get("content-security-policy"), "default-src 'none'; sandbox");
  assert.equal(res.headers.get("cache-control"), "public, max-age=86400");
  assert.equal(res.headers.get("accept-ranges"), "bytes");
  assert.ok(res.headers.get("etag"));
  assert.deepEqual([...new Uint8Array(await res.arrayBuffer())], [...png]);
});

test("serve: HEAD has no body, a range gets 206, an unsatisfiable range 416, a matching ETag 304", async () => {
  const { env, png, aKey } = await filedPicture();
  const head = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { method: "HEAD" }), env);
  assert.equal(head.status, 200);
  assert.equal(head.headers.get("content-length"), String(png.length));
  assert.equal((await head.arrayBuffer()).byteLength, 0);
  const part = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { range: "bytes=0-9" } }), env);
  assert.equal(part.status, 206);
  assert.equal(part.headers.get("content-range"), `bytes 0-9/${png.length}`);
  assert.equal((await part.arrayBuffer()).byteLength, 10);
  const bad = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { range: `bytes=${png.length + 5}-` } }), env);
  assert.equal(bad.status, 416);
  assert.equal(bad.headers.get("content-range"), `bytes */${png.length}`);
  const etag = head.headers.get("etag");
  const cached = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { "if-none-match": etag } }), env);
  assert.equal(cached.status, 304);
});

test("serve: pending/ keys, wrong extensions, other prefixes and malformed names are 404", async () => {
  const { bucket, env, aKey, pendingKey } = await filedPicture();
  await bucket.put("sweep/last.json", "{}", { httpMetadata: { contentType: "image/png" } });
  const paths = [`/a/${pendingKey}.png`, `/a/${aKey}.jpg`, `/a/${aKey}`, `/a/${aKey}.svg`, "/a/../sweep/last.json",
    `/a/${"0".repeat(32)}.png`, `/a/${aKey.toUpperCase()}.png`, "/a/"];
  for (const p of paths) {
    const res = await worker.fetch(new Request(`${BASE}${p}`), env);
    assert.equal(res.status, 404, p);
  }
});

test("serve: needs no shared secret, so GitHub's image proxy can fetch it", async () => {
  const { env, aKey } = await filedPicture();
  const res = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), { ...env, SHARED_SECRET: undefined });
  assert.equal(res.status, 200);
});

// --------------------------------- the quota ---------------------------------

const TINY = { QUOTA_CAP_BYTES: "1000", QUOTA_CAP_PENDING_BYTES: "1000", QUOTA_CAP_CLASS_A: "100", QUOTA_CAP_CLASS_B_WRITES: "100", QUOTA_CAP_CLASS_B_VIEWS: "100", QUOTA_CAP_DAILY_CLASS_A: "100", QUOTA_CAP_DAILY_VIEWS: "100" };

test("quota: an upload past the byte cap is a 507 with the reason, the body is never stored, and a text report still files", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket, { ...TINY, QUOTA_CAP_BYTES: "50", QUOTA_CAP_PENDING_BYTES: "50" });
  const { res, body } = await upload(env, makePng(200));
  assert.equal(res.status, 507);
  assert.equal(body.reason, "quota");
  assert.match(body.error, /full/);
  assert.equal(bucket.calls.filter((c) => c[0] === "put").length, 0);
  const seen = [];
  const restore = stubFetch(githubOk(seen));
  try {
    const text = await worker.fetch(reportRequest({ title: "t", body: SKELETON }), env);
    assert.equal(text.status, 201);
  } finally { restore(); }
  assert.equal(seen.length, 1);
});

test("quota: an upload that fails gives its bytes back", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const { res } = await upload(env, makePng(), { sha: "0".repeat(64) });
  assert.equal(res.status, 422);
  const row = env.QUOTA.rows()[0];
  assert.equal(row.bytes, 0);
  assert.equal(row.pending, 0);
  const ok = await upload(env, makePng());
  assert.equal(ok.res.status, 201);
  assert.equal(env.QUOTA.rows()[0].bytes, makePng().length);
  assert.equal(env.QUOTA.rows()[0].a, 2);
});

test("quota: a report with pictures at the cap is a 507, filed false, with no GitHub call, no copy and no record", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const capped = { ...env, QUOTA_CAP_CLASS_A: "1" };
  const seen = [];
  const { res, body } = await postWithPictures(capped, [good], seen);
  assert.equal(res.status, 507);
  assert.equal(body.filed, false);
  assert.equal(body.reason, "quota");
  assert.equal(seen.length, 0);
  assert.equal(keysUnder(bucket, "a/").length, 0);
  assert.equal(keysUnder(bucket, "i/").length, 0);
});

test("quota: a filed report keeps only the real bytes of its copies counted", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const png = makePng();
  const good = await uploaded(env, png);
  assert.equal(env.QUOTA.rows()[0].pending, png.length);
  const { res } = await postWithPictures(env, [good]);
  assert.equal(res.status, 201);
  assert.equal(env.QUOTA.rows()[0].bytes, png.length);
  assert.equal(env.QUOTA.rows()[0].pending, 0);
});

test("quota: a failed filing gives the reserved bytes back", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const before = env.QUOTA.rows()[0].bytes;
  const restore = stubFetch(async () => new Response("down", { status: 500 }));
  try {
    const res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env);
    assert.equal(res.status, 502);
  } finally { restore(); }
  assert.equal(env.QUOTA.rows()[0].bytes, before);
});

test("quota: a throwing counter refuses pictures and leaves text reports, /issues and /update alone", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  env.QUOTA.failOn = true;
  const up = await upload(env, makePng());
  assert.equal(up.res.status, 503);
  assert.equal(up.body.reason, "unavailable");
  const seen = [];
  const withPics = await postWithPictures(env, [good], seen);
  assert.equal(withPics.res.status, 503);
  assert.equal(seen.length, 0);
  const restore = stubFetch(githubOk(seen));
  try {
    const text = await worker.fetch(reportRequest({ title: "t", body: SKELETON }), env);
    assert.equal(text.status, 201);
    const issues = await worker.fetch(new Request(`${BASE}/issues?number=1`, { headers: { "x-localm-token": SECRET } }), env);
    assert.notEqual(issues.status, 500);
  } finally { restore(); }
  const cap = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), env);
  assert.equal((await cap.json()).accepting, false);
});

test("quota: the capability says not accepting from 90% of a cap", async () => {
  const env = envWith(makeBucket(), { QUOTA_CAP_BYTES: "100", QUOTA_CAP_PENDING_BYTES: "100" });
  await upload(env, makePng(70));
  resetStatusCache();
  const res = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), env);
  const body = await res.json();
  assert.equal(body.accepting, false);
  assert.equal(body.reason, "quota");
});

test("quota: serving costs one counted read, and past the view budget it is a 503 that makes no R2 call", async () => {
  const { bucket, env, aKey } = await filedPicture();
  const limited = { ...env, QUOTA_CAP_CLASS_B_VIEWS: "20" };
  resetLease();
  const gets = () => bucket.calls.filter((c) => c[0] === "get" && c[1] === `a/${aKey}`).length;
  const heads = () => bucket.calls.filter((c) => c[0] === "head").length;
  const headsBefore = heads();
  for (let i = 0; i < 20; i++) {
    const res = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), limited);
    assert.equal(res.status, 200);
  }
  assert.equal(gets(), 20);
  assert.equal(heads(), headsBefore, "a view makes no head call");
  const refused = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), limited);
  assert.equal(refused.status, 503);
  assert.ok(refused.headers.get("retry-after"));
  assert.equal(gets(), 20, "no R2 call after the budget");
});

test("quota: a missing key costs exactly one read and a picture of the wrong stored type is a 404 whose body is cancelled", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const { signedKey, resetServeCache } = await import("./attachments.js");
  resetServeCache();
  const missingKey = await signedKey(env);
  const wrongKey = await signedKey(env);
  await bucket.put(`a/${wrongKey}`, new Uint8Array(30), { httpMetadata: { contentType: "image/svg+xml" } });
  let cancelled = false;
  const realGet = bucket.get.bind(bucket);
  bucket.get = async (...args) => {
    const obj = await realGet(...args);
    if (obj && obj.body) {
      const cancel = obj.body.cancel.bind(obj.body);
      obj.body.cancel = async (...a) => { cancelled = true; return cancel(...a); };
    }
    return obj;
  };
  bucket.calls.length = 0;
  assert.equal((await worker.fetch(new Request(`${BASE}/a/${missingKey}.png`), env)).status, 404);
  assert.deepEqual(bucket.calls.filter((c) => c[0] !== "put"), [["get", `a/${missingKey}`]]);
  assert.equal((await worker.fetch(new Request(`${BASE}/a/${wrongKey}.png`), env)).status, 404);
  assert.equal(cancelled, true);
});

test("quota: an unsatisfiable range answers 416 with the object's size", async () => {
  const { env, png, aKey } = await filedPicture();
  const res = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { range: `bytes=${png.length + 9}-` } }), env);
  assert.equal(res.status, 416);
  assert.equal(res.headers.get("content-range"), `bytes */${png.length}`);
});

// ------------------------- operations reserved per step -------------------------

const counters = (env) => env.QUOTA.rows()[0];

test("report: pictures whose keys this Worker never made cost no storage call and no counter", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const made = Array.from({ length: 5 }, (_, i) => ({
    key: String(i).repeat(32), mime: "image/png", sha256: "a".repeat(64), name: "x.png" }));
  const { res, body } = await postWithPictures(env, made);
  assert.equal(res.status, 422);
  assert.equal(body.filed, false);
  assert.deepEqual(bucket.calls, [], "no storage call");
  assert.equal(env.QUOTA.rows().length, 0, "no counter was touched");
});

test("report: a signed key whose upload is gone costs one read, and the filing stops there", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const { signedKey } = await import("./attachments.js");
  const gone = await Promise.all(Array.from({ length: 5 }, async () => ({
    key: await signedKey(env, "p"), mime: "image/png", sha256: "a".repeat(64), name: "x.png" })));
  const { res } = await postWithPictures(env, gone);
  assert.equal(res.status, 422);
  const row = counters(env);
  assert.equal(row.bw, 1, "one head was made and one read counted");
  assert.equal(row.a, 0);
});

test("report: thousands of reports of made-up keys do not lock uploads for the month", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket, { QUOTA_CAP_CLASS_B_WRITES: "40", QUOTA_CAP_CLASS_B_VIEWS: "40", QUOTA_CAP_DAILY_CLASS_B_WRITES: "40" });
  const made = Array.from({ length: 5 }, (_, i) => ({
    key: String(i).repeat(32), mime: "image/png", sha256: "a".repeat(64), name: "x.png" }));
  for (let i = 0; i < 60; i++) {
    const { res } = await postWithPictures(env, made);
    assert.equal(res.status, 422, "each is refused as invalid, never as a full store");
  }
  const { res, body } = await upload(env, makePng());
  assert.equal(res.status, 201, "a real upload still works");
  const filed = await postWithPictures(env, [{ key: body.key, mime: "image/png", sha256: sha256Hex(makePng()), name: "shot.png" }]);
  assert.equal(filed.res.status, 201);
});

test("an a/ key is not accepted as an upload key, and an upload key is not served", async () => {
  const { signedKey, keyIsSigned } = await import("./attachments.js");
  const env = envWith(makeBucket());
  const up = await signedKey(env, "p");
  const a = await signedKey(env, "a");
  assert.equal(await keyIsSigned(env, up, "p"), true);
  assert.equal(await keyIsSigned(env, up, "a"), false);
  assert.equal(await keyIsSigned(env, a, "p"), false);
  const { res, body } = await upload(env, makePng());
  assert.equal(res.status, 201);
  assert.equal(await keyIsSigned(env, body.key, "p"), true);
});

test("report: nine of ten reports filed at once with one key keep only the winner's writes counted", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const before = { ...counters(env) };
  const restore = stubFetch(githubOk());
  let results;
  try {
    results = await Promise.all(Array.from({ length: 10 }, () =>
      worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env)));
  } finally { restore(); }
  assert.equal(results.filter((r) => r.status === 201).length, 1);
  const row = counters(env);
  assert.equal(row.a - before.a, 1 + 2, "one copy, the record and its update; nothing for the nine that lost");
  assert.equal(row.bw - before.bw, 10 + 1, "ten reads for the keys and one for the winner's copy");
});

// ------------------------------- claims at commit -------------------------------

test("report: when a pending upload cannot be deleted its claim is kept past the sweep's age and interval", async () => {
  const { CLAIM_KEEP_MS } = await import("./quota.js");
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  bucket.failOn = (op, k) => op === "delete" && k === `pending/${good.key}`;
  const origError = console.error;
  console.error = () => {};
  let first;
  try { first = await postWithPictures(env, [good]); } finally { console.error = origError; }
  assert.equal(first.res.status, 201);
  const row = env.QUOTA.db.prepare("SELECT until FROM claims WHERE key = ?").get(good.key);
  assert.ok(row.until >= Date.now() + CLAIM_KEEP_MS - 60000, "the claim outlives the pending object's cleanup");
  bucket.failOn = null;
  const again = await postWithPictures(env, [good]);
  assert.equal(again.res.status, 422);
  assert.match(again.body.error, /already used/);
});

test("report: when the pending upload is deleted the claim is given up", async () => {
  const env = envWith(makeBucket());
  const good = await uploaded(env);
  await postWithPictures(env, [good]);
  assert.equal(env.QUOTA.db.prepare("SELECT COUNT(*) AS n FROM claims").get().n, 0);
});

// ------------------------------ signed keys, views ------------------------------

test("serve: a key this Worker did not sign is a 404 with no storage call and no view counted", async () => {
  const { bucket, env, aKey } = await filedPicture();
  const forged = aKey.slice(0, 24) + (aKey.slice(24) === "00000000" ? "00000001" : "00000000");
  bucket.calls.length = 0;
  const before = counters(env).bv;
  for (const k of [forged, "e".repeat(32), "0".repeat(32)]) {
    assert.equal((await worker.fetch(new Request(`${BASE}/a/${k}.png`), env)).status, 404);
  }
  assert.deepEqual(bucket.calls, []);
  assert.equal(counters(env).bv, before);
});

test("serve: a signed key found missing is remembered, so asking again makes no storage call", async () => {
  const { signedKey, resetServeCache } = await import("./attachments.js");
  resetServeCache();
  const bucket = makeBucket();
  const env = envWith(bucket);
  const k = await signedKey(env);
  assert.equal((await worker.fetch(new Request(`${BASE}/a/${k}.png`), env)).status, 404);
  const first = bucket.calls.filter((c) => c[0] === "get").length;
  assert.equal(first, 1);
  assert.equal((await worker.fetch(new Request(`${BASE}/a/${k}.png`), env)).status, 404);
  assert.equal(bucket.calls.filter((c) => c[0] === "get").length, 1);
});

test("serve: one caller asking for one picture too often gets a 429 and a different picture is unaffected", async () => {
  const { bucket, env, aKey } = await filedPicture();
  const other = await uploaded(env, makePng(60));
  await postWithPictures(env, [other]);
  const otherKey = keysUnder(bucket, "a/").map((k) => k.slice(2)).find((k) => k !== aKey);
  const asked = [];
  const limiter = { limit: async ({ key }) => { asked.push(key); return { success: !key.endsWith(aKey) }; } };
  const limited = { ...env, RATE_LIMIT: limiter };
  const ip = { "cf-connecting-ip": "5.6.7.8" };
  const denied = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: ip }), limited);
  assert.equal(denied.status, 429);
  assert.equal(denied.headers.get("retry-after"), "60");
  const fine = await worker.fetch(new Request(`${BASE}/a/${otherKey}.png`, { headers: ip }), limited);
  assert.equal(fine.status, 200);
  assert.deepEqual(asked, [`view:5.6.7.8:${aKey}`, `view:5.6.7.8:${otherKey}`]);
});

test("the Worker makes its own picture key: one row in its database and no secret to set", async () => {
  const env = envWith(makeBucket());
  await uploaded(env);
  const rows = env.QUOTA.db.prepare("SELECT name, value FROM keys").all();
  assert.equal(rows.length, 1);
  assert.match(rows[0].value, /^[0-9a-f]{64}$/);
});

test("two Workers starting at the same time end with one key and accept each other's links", async () => {
  const { signedKey, keyIsSigned, resetPictureKey } = await import("./attachments.js");
  const env = envWith(makeBucket());
  const first = signedKey(env, "p");
  resetPictureKey();
  const second = signedKey(env, "p");
  const [k1, k2] = await Promise.all([first, second]);
  assert.equal(env.QUOTA.db.prepare("SELECT COUNT(*) AS n FROM keys").get().n, 1);
  resetPictureKey();
  assert.equal(await keyIsSigned(env, k1, "p"), true);
  assert.equal(await keyIsSigned(env, k2, "p"), true);
});

test("a second Worker started later accepts the link the first one signed", async () => {
  const { resetPictureKey } = await import("./attachments.js");
  const env = envWith(makeBucket());
  const good = await uploaded(env);
  resetPictureKey();
  const { res } = await postWithPictures(env, [good]);
  assert.equal(res.status, 201, "the new Worker read the same key");
  assert.equal(env.QUOTA.db.prepare("SELECT COUNT(*) AS n FROM keys").get().n, 1);
});

test("with the database down the picture routes answer 503 and store nothing; a text report still goes through", async () => {
  const bucket = makeBucket();
  const d1 = makeD1();
  d1.failOn = true;
  const env = envWith(bucket, { QUOTA: d1 });
  const up = await worker.fetch(uploadRequest(makePng()), env);
  assert.equal(up.status, 503);
  const { res, body } = await postWithPictures(env, [{ key: "a".repeat(32), mime: "image/png", sha256: "b".repeat(64), name: "x.png" }]);
  assert.equal(res.status, 503);
  assert.equal(body.filed, false);
  const served = await worker.fetch(new Request(`${BASE}/a/${"a".repeat(32)}.png`), env);
  assert.equal(served.status, 503);
  assert.equal(bucket.store.size, 0, "nothing was stored");
  const restore = stubFetch(githubOk());
  try {
    const text = await worker.fetch(reportRequest({ title: "t", body: SKELETON }), env);
    assert.equal(text.status, 201);
  } finally { restore(); }
  d1.failOn = null;
  assert.equal(d1.db.prepare("SELECT COUNT(*) AS n FROM keys").get().n, 0, "no key was made under a failure");
});

test("a database without the keys table, or with a stored key that is not 64 hex digits, gives 503", async () => {
  const noTable = envWith(makeBucket(), { QUOTA: makeD1({ schema: false }) });
  assert.equal((await worker.fetch(uploadRequest(makePng()), noTable)).status, 503);
  const { resetPictureKey } = await import("./attachments.js");
  resetPictureKey();
  const bad = envWith(makeBucket());
  bad.QUOTA.db.prepare("INSERT INTO keys (name, value) VALUES ('picture-mac', 'short')").run();
  assert.equal((await worker.fetch(uploadRequest(makePng()), bad)).status, 503);
});

test("a failed first read is not remembered: the next request makes the key and works", async () => {
  const bucket = makeBucket();
  const d1 = makeD1();
  const env = envWith(bucket, { QUOTA: d1 });
  d1.failOn = true;
  assert.equal((await worker.fetch(uploadRequest(makePng()), env)).status, 503);
  d1.failOn = null;
  const { res } = await upload(env, makePng());
  assert.equal(res.status, 201);
  const served = d1.statements;
  await uploaded(env, makePng(61));
  assert.ok(d1.statements - served <= 8, "the key is held in memory, not read again for each request");
});

test("the key is in no response, header, error or log line", async () => {
  const { resetPictureKey } = await import("./attachments.js");
  const logs = [];
  const original = console.error;
  console.error = (...args) => logs.push(args.map(String).join(" "));
  try {
    const d1 = makeD1();
    const real = d1.prepare.bind(d1);
    let boom = true;
    let candidate = null;
    d1.prepare = (sql) => {
      const stmt = real(sql);
      if (boom && /INSERT OR IGNORE INTO keys/.test(sql)) {
        stmt.run = async () => { candidate = stmt.args[1]; throw new Error(`insert failed for ${candidate}`); };
      }
      return stmt;
    };
    const env = envWith(makeBucket(), { QUOTA: d1 });
    const seen = [];
    const take = async (res) => { seen.push(res.status, [...res.headers].join(","), await res.clone().text()); return res; };
    await take(await worker.fetch(uploadRequest(makePng()), env));
    assert.match(candidate, /^[0-9a-f]{64}$/);
    assert.ok(logs.some((l) => l.includes("<key>")), "the failure was logged with the key hidden");
    boom = false;
    resetPictureKey();
    const good = await uploaded(env, makePng(70));
    const restore = stubFetch(githubOk());
    try { await take(await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env)); } finally { restore(); }
    await take(await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), env));
    await take(await worker.fetch(new Request(`${BASE}/a/${good.key}.png`), env));
    const stored = d1.db.prepare("SELECT value FROM keys").get().value;
    assert.match(stored, /^[0-9a-f]{64}$/);
    for (const text of [...seen.map(String), ...logs]) {
      assert.ok(!text.includes(stored) && !text.includes(candidate), "the key is not in any output");
    }
  } finally { console.error = original; }
});

test("the schema file creates the same tables as the schema the Worker is tested with, and the README names it", async () => {
  const { readFileSync } = await import("node:fs");
  const { SCHEMA_SQL } = await import("./quota.js");
  const dir = new URL(".", import.meta.url);
  const norm = (t) => t.replace(/\s+/g, " ").replace(/; ?/g, ";").trim().replace(/;$/, "");
  assert.equal(norm(readFileSync(new URL("schema.sql", dir), "utf8")), norm(SCHEMA_SQL));
  assert.match(readFileSync(new URL("README.md", dir), "utf8"), /d1 execute localm-bugreport-quota --remote --file=schema\.sql/);
});

// --------------------- the day's share, the data centre cache, the issue reply ---------------------

test("serve: the day's share of views refuses past the share and the next day starts again", async () => {
  const { servePicture, resetServeCache } = await import("./attachments.js");
  const { resetLease } = await import("./quota.js");
  resetLease();
  resetServeCache();
  const { env, aKey } = await filedPicture();
  const small = { ...env, QUOTA_CAP_DAILY_VIEWS: "20" };
  const t = Date.now();
  let ok = 0;
  for (let i = 0; i < 25; i++) {
    const res = await servePicture(new Request(`${BASE}/a/${aKey}.png`), small, `${aKey}.png`, t);
    if (res.status === 200) ok += 1; else assert.equal(res.status, 503);
  }
  assert.equal(ok, 20, "one day serves its share and no more");
  const next = await servePicture(new Request(`${BASE}/a/${aKey}.png`), small, `${aKey}.png`, t + 86400000);
  assert.equal(next.status, 200, "the next day has its own share");
  resetLease();
});

test("serve: a repeat view of a plain GET is answered from the data centre cache with no read and no view", async () => {
  const { resetServeCache } = await import("./attachments.js");
  const { resetLease } = await import("./quota.js");
  resetLease();
  resetServeCache();
  const { bucket, env, png, aKey } = await filedPicture();
  const stored = new Map();
  const seen = [];
  globalThis.caches = { default: {
    match: async (req) => { seen.push("match"); const hit = stored.get(req.url); return hit ? hit.clone() : undefined; },
    put: async (req, res) => { seen.push("put"); stored.set(req.url, res); },
  } };
  try {
    const waits = [];
    const ctx = { waitUntil: (p) => waits.push(p) };
    bucket.calls.length = 0;
    const first = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), env, ctx);
    assert.equal(first.status, 200);
    assert.equal(first.headers.get("cache-control"), "public, max-age=86400");
    assert.deepEqual([...new Uint8Array(await first.arrayBuffer())], [...png]);
    await Promise.all(waits);
    assert.deepEqual(seen, ["match", "put"]);
    const reads = bucket.calls.filter((c) => c[0] === "get").length;
    const views = counters(env).bv;
    const second = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), env, ctx);
    assert.equal(second.status, 200);
    assert.deepEqual([...new Uint8Array(await second.arrayBuffer())], [...png]);
    assert.equal(bucket.calls.filter((c) => c[0] === "get").length, reads, "no storage read");
    assert.equal(counters(env).bv, views, "no view counted");
    seen.length = 0;
    const ranged = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { range: "bytes=0-9" } }), env, ctx);
    assert.equal(ranged.status, 206);
    const head = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { method: "HEAD" }), env, ctx);
    assert.equal(head.status, 200);
    assert.deepEqual(seen, [], "a range request and a HEAD never touch the cache");
  } finally { delete globalThis.caches; resetLease(); }
});

test("report: an issue reply that is not JSON still commits the pictures and says the report was filed", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const restore = stubFetch(async () => new Response("<html>created</html>", { status: 201 }));
  let res;
  try {
    res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env);
  } finally { restore(); }
  assert.equal(res.status, 201);
  const body = await res.json();
  assert.equal(body.filed, true);
  assert.equal(body.number, null);
  assert.equal(keysUnder(bucket, "pending/").length, 0, "the pending upload was consumed");
  assert.equal(keysUnder(bucket, "a/").length, 1);
  const record = bucket.store.get(keysUnder(bucket, "i/")[0]);
  assert.equal(record.customMetadata.issue, "");
  const again = await postWithPictures(env, [good]);
  assert.equal(again.res.status, 422, "the same upload cannot file a second issue");
});

test("report: a text report without pictures is filed while the quota database is down", async () => {
  const env = envWith(makeBucket());
  const good = await uploaded(env);
  env.QUOTA.failOn = true;
  const restore = stubFetch(githubOk());
  let res;
  try { res = await worker.fetch(reportRequest({ title: "t", body: SKELETON }), env); } finally { restore(); }
  assert.equal(res.status, 201);
  const withPicture = await postWithPictures(env, [good]);
  assert.equal(withPicture.res.status, 503);
  assert.equal(withPicture.body.filed, false);
});

test("D1 writes stay at 3 rows or fewer per Class A operation, as the README states", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const total = () => env.QUOTA.db.prepare("SELECT total_changes() AS n").get().n;
  const filing = async (n) => {
    const entries = [];
    for (let i = 0; i < n; i++) entries.push(await uploaded(env, makePng(40 + i), { name: `p${i}.png` }));
    return postWithPictures(env, entries);
  };
  assert.equal((await filing(1)).res.status, 201);
  for (const n of [1, 3, 5]) {
    const rowsBefore = total();
    const aBefore = counters(env).a;
    assert.equal((await filing(n)).res.status, 201);
    const rows = total() - rowsBefore;
    const ops = counters(env).a - aBefore;
    assert.ok(ops > 0 && rows / ops <= 3, `${n} pictures: ${rows} rows for ${ops} operations`);
  }
  const rowsBefore = total();
  const aBefore = counters(env).a;
  const origError = console.error;
  console.error = () => {};
  try {
    const { res } = await upload(env, makePng(), { sha: "0".repeat(64) });
    assert.equal(res.status, 422);
  } finally { console.error = origError; }
  assert.ok((total() - rowsBefore) / (counters(env).a - aBefore) <= 3, "a failed upload too");
});

test("one day at every share written out stays under 70% of the 100,000 rows a day of D1 Free", async () => {
  const { capsFrom, dailyCaps, LEASE_SIZE, reserve } = await import("./quota.js");
  const { pictureKey } = await import("./attachments.js");
  const { retentionSweep } = await import("./retention.js");
  const env = envWith(makeBucket());
  const total = () => env.QUOTA.db.prepare("SELECT total_changes() AS n").get().n;
  const rowsOf = async (fn) => { const before = total(); await fn(); return total() - before; };
  const filing = async (n) => {
    const entries = [];
    for (let i = 0; i < n; i++) entries.push(await uploaded(env, makePng(60 + i), { name: `q${i}.png` }));
    return postWithPictures(env, entries);
  };
  const keyRows = await rowsOf(() => pictureKey(env));
  assert.equal(keyRows, 1, "the key is one write, made once");
  await filing(1);
  let perOp = 0;
  for (const n of [1, 3, 5]) {
    const a0 = counters(env).a;
    const rows = await rowsOf(() => filing(n));
    perOp = Math.max(perOp, rows / (counters(env).a - a0));
  }
  await reserve(env, { bw: 1 });
  const perRead = await rowsOf(() => reserve(env, { bw: 1 }));
  await reserve(env, { bv: LEASE_SIZE });
  const perLease = await rowsOf(() => reserve(env, { bv: LEASE_SIZE }));
  const sweepRows = await rowsOf(() => retentionSweep({ ...env, TARGET_REPO: "Matlan1/localm" }, async () => ({ error: { status: 500 } })));
  const day = dailyCaps(capsFrom(env));
  const worst = day.a * perOp + day.bw * perRead + (day.bv / LEASE_SIZE) * perLease + sweepRows + keyRows;
  assert.ok(worst <= 70000, `${worst} rows in one day (${perOp} per operation, ${perRead} per read, ${perLease} per lease, ${sweepRows} for the sweep)`);
  assert.ok(worst > 30000, "the figures are the real ones, not zero");
});

// ------------------- replays, one address over every picture, conditional views -------------------

test("report: replaying one upload key cannot write a counter row per request all day", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket, { QUOTA_CAP_DAILY_CLASS_B_WRITES: "20" });
  const good = await uploaded(env);
  const first = await postWithPictures(env, [good]);
  assert.equal(first.res.status, 201);
  const codes = [];
  for (let i = 0; i < 30; i++) codes.push((await postWithPictures(env, [good])).res.status);
  assert.ok(codes.includes(507), "the day's share of reads ran out");
  assert.ok(codes.indexOf(507) > 0 && codes.slice(0, codes.indexOf(507)).every((c) => c === 422));
  const day = env.QUOTA.db.prepare("SELECT bw FROM daily").get();
  assert.ok(day.bw <= 20, `the day counted ${day.bw} reads`);
});

test("serve: one address asking for many pictures is limited over all of them", async () => {
  const { resetServeCache } = await import("./attachments.js");
  const { resetLease } = await import("./quota.js");
  resetLease();
  resetServeCache();
  const { env, aKey } = await filedPicture();
  const asked = [];
  let allow = 3;
  const limited = { ...env, VIEW_RATE_LIMIT: { limit: async ({ key }) => { asked.push(key); return { success: allow-- > 0 }; } } };
  const ip = { headers: { "cf-connecting-ip": "9.9.9.9" } };
  const codes = [];
  for (let i = 0; i < 5; i++) codes.push((await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, ip), limited)).status);
  assert.deepEqual(codes, [200, 200, 200, 429, 429]);
  assert.equal(new Set(asked).size, 1);
  assert.equal(asked[0], "viewall:9.9.9.9");
  resetLease();
});

test("serve: a conditional GET is answered from the data centre cache with a 304 and no read", async () => {
  const { resetServeCache } = await import("./attachments.js");
  const { resetLease } = await import("./quota.js");
  resetLease();
  resetServeCache();
  const { bucket, env, aKey } = await filedPicture();
  const stored = new Map();
  globalThis.caches = { default: {
    match: async (req) => { const hit = stored.get(req.url); return hit ? hit.clone() : undefined; },
    put: async (req, res) => { stored.set(req.url, res); },
  } };
  try {
    const waits = [];
    const ctx = { waitUntil: (p) => waits.push(p) };
    const first = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`), env, ctx);
    const etag = first.headers.get("etag");
    assert.ok(etag);
    await first.arrayBuffer();
    await Promise.all(waits);
    bucket.calls.length = 0;
    const views = counters(env).bv;
    const same = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { "if-none-match": etag } }), env, ctx);
    assert.equal(same.status, 304);
    const later = await worker.fetch(new Request(`${BASE}/a/${aKey}.png`, { headers: { "if-modified-since": new Date().toUTCString() } }), env, ctx);
    assert.equal(later.status, 200);
    assert.equal(bucket.calls.length, 0, "no storage call");
    assert.equal(counters(env).bv, views, "no view counted");
  } finally { delete globalThis.caches; resetLease(); }
});

test("report: the commit and the rollback of a report's pictures are handed to waitUntil", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const good = await uploaded(env);
  const waits = [];
  const ctx = { waitUntil: (p) => waits.push(p) };
  const restore = stubFetch(githubOk());
  try {
    const res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [good] }), env, ctx);
    assert.equal(res.status, 201);
    assert.equal(waits.length, 1, "the commit");
    await Promise.all(waits);
    waits.length = 0;
    const text = await worker.fetch(reportRequest({ title: "t", body: SKELETON }), env, ctx);
    assert.equal(text.status, 201);
    assert.equal(waits.length, 0, "a text report has nothing to finish");
  } finally { restore(); }
  const other = await uploaded(env, makePng(77), { name: "o.png" });
  const restoreFail = stubFetch(async () => new Response("no", { status: 422 }));
  try {
    const res = await worker.fetch(reportRequest({ title: "t", body: SKELETON, attachments: [other] }), env, ctx);
    assert.equal(res.status, 502);
    assert.equal(waits.length, 1, "the rollback");
  } finally { restoreFail(); }
});

// ------------------------------- text files are linked like pictures -------------------------------

const textBytes = (text) => new TextEncoder().encode(text);
const asText = (name) => ({ mime: "text/plain", name });

test("report: a 300 KB workflow is uploaded and linked; its content and a hash are nowhere in the issue", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const nodes = Array.from({ length: 4000 }, (_, i) => ({ id: i, type: "KSamplerAdvanced", note: "x".repeat(40) }));
  const bytes = textBytes(JSON.stringify({ nodes }, null, 2));
  assert.ok(bytes.length > 300000);
  const entry = await uploaded(env, bytes, asText("workflow.json"));
  const seen = [];
  const { res } = await postWithPictures(env, [entry], seen);
  assert.equal(res.status, 201);
  const issue = seen[0].body.body;
  const link = issue.match(/^- \[workflow\.json\]\(https:\/\/proxy\.example\/a\/([0-9a-f]{32})\.txt\) \((\d+) KB\)$/m);
  assert.ok(link, "one link line with the size");
  assert.equal(Number(link[2]), Math.round(bytes.length / 1024));
  assert.ok(issue.includes("## Attached files"));
  assert.ok(!issue.includes("KSamplerAdvanced"), "no content");
  assert.ok(!issue.includes(entry.sha256) && !/text\/plain|sha256/.test(issue), "no hash and no mime");
  assert.equal(keysUnder(bucket, "pending/").length, 0);
  assert.equal(keysUnder(bucket, "a/").length, 1);
});

test("report: a picture and a text file share one heading, a picture shown and a file linked", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const pic = await uploaded(env, makePng(), { name: "shot.png" });
  const doc = await uploaded(env, textBytes("line one\nline two\n"), asText("run.log"));
  const seen = [];
  const { res } = await postWithPictures(env, [pic, doc], seen);
  assert.equal(res.status, 201);
  const issue = seen[0].body.body;
  assert.equal(issue.split("## Attached files").length, 2, "one heading");
  assert.match(issue, /^!\[shot\.png\]\(https:\/\/proxy\.example\/a\/[0-9a-f]{32}\.png\)$/m);
  assert.match(issue, /^- \[run\.log\]\(https:\/\/proxy\.example\/a\/[0-9a-f]{32}\.txt\) \(1 KB\)$/m);
});

test("report: the size of a large file is shown in MB and a name is escaped for markdown", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const big = await uploaded(env, textBytes("y".repeat(1572864)), asText("_big_[1].log"));
  const seen = [];
  const { res } = await postWithPictures(env, [big], seen);
  assert.equal(res.status, 201);
  assert.match(seen[0].body.body, /^- \[\\_big\\_\\_1\\_\.log\]\(https:\/\/proxy\.example\/a\/[0-9a-f]{32}\.txt\) \(1\.5 MB\)$/m);
});

test("serve: a text file comes back as text/plain, never as a page, whatever its name or content", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const html = "<html><script>alert(1)</script></html>";
  for (const name of ["evil.html", "evil.md", "evil.json"]) {
    const entry = await uploaded(env, textBytes(html), asText(name));
    await postWithPictures(env, [entry]);
  }
  const keys = keysUnder(bucket, "a/").map((k) => k.slice(2));
  assert.equal(keys.length, 3);
  for (const key of keys) {
    const res = await worker.fetch(new Request(`${BASE}/a/${key}.txt`), env);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("content-type"), "text/plain; charset=utf-8");
    assert.equal(res.headers.get("x-content-type-options"), "nosniff");
    assert.match(res.headers.get("content-security-policy"), /sandbox/);
    assert.equal(await res.text(), html);
    for (const wrong of ["png", "jpg", "html", "json", "md"]) {
      assert.equal((await worker.fetch(new Request(`${BASE}/a/${key}.${wrong}`), env)).status, 404, wrong);
    }
  }
});

test("upload: a text file that is not UTF-8 or holds a NUL byte is refused and stored nowhere", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const bad = await upload(env, new Uint8Array([0x66, 0xff, 0xfe, 0x41]), asText("a.log"));
  assert.equal(bad.res.status, 422);
  assert.match(bad.body.error, /UTF-8/);
  const nul = await upload(env, new Uint8Array([0x61, 0x00, 0x62]), asText("b.log"));
  assert.equal(nul.res.status, 422);
  assert.match(nul.body.error, /text file/);
  assert.equal(keysUnder(bucket, "pending/").length, 0);
  const fine = await upload(env, textBytes("héllo wörld\n"), asText("c.log"));
  assert.equal(fine.res.status, 201);
});

test("upload: the capability answer lists the text type beside the picture types", async () => {
  const env = envWith(makeBucket());
  const res = await worker.fetch(new Request(`${BASE}/attachments`, { headers: { "x-localm-token": SECRET } }), env);
  assert.equal(res.status, 200);
  assert.ok((await res.json()).types.includes("text/plain"));
});

test("upload: a text file is stored with a text content type and counted like a picture", async () => {
  const bucket = makeBucket();
  const env = envWith(bucket);
  const bytes = textBytes("plain words\n");
  const entry = await uploaded(env, bytes, asText("w.txt"));
  const stored = bucket.store.get(`pending/${entry.key}`);
  assert.equal(stored.httpMetadata.contentType, "text/plain; charset=utf-8");
  assert.equal(stored.customMetadata.mime, "text/plain");
  const row = counters(env);
  assert.equal(row.a, 1);
  assert.equal(row.bytes, bytes.length);
});
