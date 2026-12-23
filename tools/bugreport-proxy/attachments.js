// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Picture storage for bug reports: upload to R2 under pending/, copy to a/ when a
// report names the picture, serve only a/. Functions return { status, body } replies
// (worker.js turns them into JSON responses) except servePicture, which returns a
// Response.

import {
  reserve, release, takeView, status as quotaStatus, claimKeys, unclaimKeys, keepClaims, CLAIM_KEEP_MS,
} from "./quota.js";

export const ATTACH_MAX_BYTES = 4194304;
export const ATTACH_MAX_FILES = 11;
export const ATTACH_TYPES = { "image/png": "png", "image/jpeg": "jpg", "text/plain": "txt" };

// The Content-Type an object of *mime* is stored and served with: a text file is always
// readable text, never a page.
export function storedType(mime) {
  return mime === "text/plain" ? "text/plain; charset=utf-8" : mime;
}

// The mime of a stored Content-Type, without its parameters.
function mimeOfStored(contentType) {
  return String(contentType || "").split(";")[0].trim().toLowerCase();
}
export const KEY_RE = /^[0-9a-f]{32}$/;
const SHA_RE = /^[0-9a-f]{64}$/;
const MB = 1048576;
const SIGNATURE_BYTES = 16;
const TRAILER_BYTES = 12;
const PNG_HEAD = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const PNG_TAIL = [0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82];
const JPEG_HEAD = [0xff, 0xd8, 0xff];
const JPEG_TAIL = [0xff, 0xd9];

function reply(status, body) { return { status, body }; }

// *text* safe inside the text of a markdown link.
function markdownText(text) {
  return String(text).replace(/[\\`*_\[\]<>~|]/g, "\\$&");
}

// A file size as the issue shows it: "31 KB", "1.2 MB".
function sizeLabel(bytes) {
  return bytes >= MB ? `${(bytes / MB).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

// The refusal for a reserve that was not granted: 507 at a cap, 503 when the counter is unavailable.
function quotaReply(got) {
  return got.reason === "quota"
    ? reply(507, { error: "file storage is full for now", reason: "quota" })
    : reply(503, { error: "file storage is not available right now", reason: "unavailable" });
}

// The 503 and 401 replies shared by every attachment route: null when the storage
// is configured, a shared secret is set and the caller presented it.
export async function attachmentsGate(env, authorized) {
  if (!env.ATTACHMENTS || !env.PUBLIC_BASE_URL || !env.QUOTA) {
    return reply(503, { error: "attachments not configured: set the ATTACHMENTS bucket, the QUOTA database and PUBLIC_BASE_URL" });
  }
  if (!env.SHARED_SECRET) return reply(503, { error: "attachments disabled: set SHARED_SECRET" });
  if (!authorized) return reply(401, { error: "unauthorized" });
  try {
    await pictureKey(env, true);
  } catch (e) {
    if (e instanceof KeyUnavailable) return reply(503, { error: "attachments are not available right now: the key store cannot be read" });
    throw e;
  }
  return null;
}

export function randomKey() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

const KEY_RANDOM_CHARS = 24;
const textEncoder = new TextEncoder();

const SQL_KEY_ADD = "INSERT OR IGNORE INTO keys (name, value) VALUES (?1, ?2)";
const SQL_KEY_GET = "SELECT value FROM keys WHERE name = ?1";
const KEY_NAME = "picture-mac";
const KEY_HEX = /^[0-9a-f]{64}$/;

// Thrown when the key that signs picture keys cannot be read from, or created in, the database.
export class KeyUnavailable extends Error {}

let macKeyCache = null;
let macKeyLoading = null;

// Forgets the key held in memory (a fresh isolate starts without one).
export function resetPictureKey() {
  macKeyCache = null;
  macKeyLoading = null;
}

async function importMac(hex) {
  const raw = Uint8Array.from(hex.match(/../g), (h) => parseInt(h, 16));
  return crypto.subtle.importKey("raw", raw, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
}

// Reads the key row; with *create*, first adds a random one if none exists (INSERT OR IGNORE,
// then the SELECT decides, so Workers starting together end with the same key). null when
// there is no row and *create* is off. Throws KeyUnavailable, with no key in its message or log.
async function readPictureKey(db, create) {
  let candidate = null;
  try {
    if (create) {
      candidate = Array.from(crypto.getRandomValues(new Uint8Array(32)), (b) => b.toString(16).padStart(2, "0")).join("");
      await db.prepare(SQL_KEY_ADD).bind(KEY_NAME, candidate).run();
    }
    const row = await db.prepare(SQL_KEY_GET).bind(KEY_NAME).first();
    if (!row) return null;
    if (!KEY_HEX.test(String(row.value))) throw new Error("the stored key is not 64 hex digits");
    return await importMac(row.value);
  } catch (e) {
    let message = (e && e.message) || String(e);
    if (candidate) message = message.split(candidate).join("<key>");
    console.error("picture key unavailable", message);
    throw new KeyUnavailable("picture key unavailable");
  }
}

// The HMAC key for picture keys: held in memory after the first successful read, never after a
// failure. With *create* it is made on first need; without it null means there is none yet.
export async function pictureKey(env, create = true) {
  if (macKeyCache) return macKeyCache;
  if (!env.QUOTA) throw new KeyUnavailable("no database");
  if (!create) {
    const key = await readPictureKey(env.QUOTA, false);
    if (key) macKeyCache = key;
    return key;
  }
  if (!macKeyLoading) {
    macKeyLoading = readPictureKey(env.QUOTA, true).then((key) => { macKeyCache = key; return key; })
      .finally(() => { macKeyLoading = null; });
  }
  return macKeyLoading;
}

async function macOf(key, random, kind) {
  const sig = await crypto.subtle.sign("HMAC", key, textEncoder.encode(`${kind}:${random}`));
  return Array.from(new Uint8Array(sig).slice(0, 4), (b) => b.toString(16).padStart(2, "0")).join("");
}

// A key of *kind* ("a" for an a/ object, "p" for a pending/ upload): 24 random hex digits
// followed by 8 digits of an HMAC of them under the Worker's own key, so a key this Worker did
// not make, or one of the other kind, is told apart without any storage call.
export async function signedKey(env, kind = "a") {
  const random = randomKey().slice(0, KEY_RANDOM_CHARS);
  return random + await macOf(await pictureKey(env, true), random, kind);
}

// True when *key* (32 hex digits) was made by signedKey of the same *kind* with this Worker's
// key; false when there is no key yet. Throws KeyUnavailable when the key cannot be read.
export async function keyIsSigned(env, key, kind = "a") {
  if (!KEY_RE.test(key)) return false;
  const mac = await pictureKey(env, false);
  if (!mac) return false;
  const want = await macOf(mac, key.slice(0, KEY_RANDOM_CHARS), kind);
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff |= want.charCodeAt(i) ^ key.charCodeAt(KEY_RANDOM_CHARS + i);
  return diff === 0;
}

function safeName(value) {
  return String(value || "").replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 64) || "picture";
}

function startsWith(bytes, prefix) {
  return prefix.every((b, i) => bytes[i] === b);
}

function endsWith(bytes, suffix) {
  const at = bytes.length - suffix.length;
  return at >= 0 && suffix.every((b, i) => bytes[at + i] === b);
}

async function readRange(bucket, key, offset, length) {
  const obj = await bucket.get(key, { range: { offset, length } });
  if (!obj || !obj.body) return null;
  return new Uint8Array(await new Response(obj.body).arrayBuffer());
}

async function quietDelete(bucket, key) {
  try { await bucket.delete(key); } catch (e) {
    console.error("attachment delete failed", key, (e && e.message) || String(e));
  }
}

// A text file is valid when it is UTF-8 without a NUL byte.
async function verifyText(bucket, key, size) {
  const obj = await bucket.get(key);
  if (!obj || !obj.body) return { ok: false, reason: "file could not be read back" };
  const bytes = new Uint8Array(await new Response(obj.body).arrayBuffer());
  if (bytes.length !== size) return { ok: false, reason: "file size does not match" };
  if (bytes.indexOf(0) !== -1) return { ok: false, reason: "not a text file" };
  try {
    new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch (e) {
    return { ok: false, reason: "not a UTF-8 text file" };
  }
  return { ok: true };
}

// { ok: true } when the stored object has the declared size and the signature and
// trailer of its declared type (a picture) or is UTF-8 text without a NUL byte (a text
// file); { ok: false, reason } otherwise.
async function verifyStored(bucket, key, mime, size) {
  const head = await bucket.head(key);
  if (!head) return { ok: false, reason: "file was not stored" };
  if (head.size !== size || head.size > ATTACH_MAX_BYTES) return { ok: false, reason: "file size does not match" };
  if (mime === "text/plain") return verifyText(bucket, key, size);
  if (size < SIGNATURE_BYTES + TRAILER_BYTES) return { ok: false, reason: "not a picture" };
  const first = await readRange(bucket, key, 0, SIGNATURE_BYTES);
  const last = await readRange(bucket, key, size - TRAILER_BYTES, TRAILER_BYTES);
  if (!first || !last) return { ok: false, reason: "picture could not be read back" };
  const png = mime === "image/png";
  const headOk = png ? startsWith(first, PNG_HEAD) : startsWith(first, JPEG_HEAD);
  const tailOk = png ? endsWith(last, PNG_TAIL) : endsWith(last, JPEG_TAIL);
  if (!headOk || !tailOk) return { ok: false, reason: "not a complete " + (png ? "PNG" : "JPEG") + " picture" };
  return { ok: true };
}

let sweepCache = null;

export function resetSweepCache() { sweepCache = null; }

// The newest sweep status written by retention.js, or null when none is readable. Read at
// most once a minute per isolate and counted as a view.
async function readSweepStatus(env, now) {
  if (sweepCache && now - sweepCache.at < 60000) return sweepCache.value;
  const view = await takeView(env, now);
  if (!view.ok) return null;
  let value = null;
  try {
    const obj = await env.ATTACHMENTS.get("sweep/last.json");
    if (obj && obj.body) value = JSON.parse(await new Response(obj.body).text());
  } catch (e) {
    console.error("sweep status unreadable", (e && e.message) || String(e));
  }
  sweepCache = { at: now, value };
  return value;
}

export async function capability(env, authorized, now = Date.now()) {
  const gate = await attachmentsGate(env, authorized);
  if (gate) return gate;
  const last = await readSweepStatus(env, now);
  const quota = await quotaStatus(env, now);
  const at = last ? Date.parse(last.at) : NaN;
  return reply(200, {
    ok: true,
    accepting: quota.accepting,
    reason: quota.reason,
    max_bytes: ATTACH_MAX_BYTES,
    max_files: ATTACH_MAX_FILES,
    types: Object.keys(ATTACH_TYPES),
    last_sweep: last,
    sweep_age_hours: Number.isFinite(at) ? Math.floor((now - at) / 3600000) : null,
  });
}

// Raw-body upload of one picture into pending/<signed key>.
export async function uploadPicture(request, env, authorized) {
  const gate = await attachmentsGate(env, authorized);
  if (gate) return gate;
  const length = request.headers.get("content-length");
  if (length === null || !/^\d+$/.test(length)) return reply(411, { error: "Content-Length required" });
  const size = Number(length);
  if (size === 0) return reply(400, { error: "empty file" });
  if (size > ATTACH_MAX_BYTES) return reply(413, { error: "file too large", max_bytes: ATTACH_MAX_BYTES });
  const mime = request.headers.get("x-localm-mime") || "";
  if (!Object.hasOwn(ATTACH_TYPES, mime)) return reply(415, { error: "unsupported file type" });
  const digest = (request.headers.get("x-localm-sha256") || "").toLowerCase();
  if (!SHA_RE.test(digest)) return reply(400, { error: "X-Localm-Sha256 must be 64 hex digits" });
  const name = safeName(request.headers.get("x-localm-name"));
  const limiter = env.ATTACH_RATE_LIMIT || env.RATE_LIMIT;
  if (limiter) {
    const ip = request.headers.get("cf-connecting-ip") || "unknown";
    for (let i = 0; i < Math.ceil(size / MB); i++) {
      const { success } = await limiter.limit({ key: `att:${ip}` });
      if (!success) return reply(429, { error: "rate limited: too many files from your network, please wait", retry_after: 30 });
    }
  }
  const bucket = env.ATTACHMENTS;
  const got = await reserve(env, { bytes: size, pending: size, a: 1, bw: 3 });
  if (!got.ok) return quotaReply(got);
  const key = await signedKey(env, "p");
  const stored = `pending/${key}`;
  try {
    await bucket.put(stored, request.body, {
      sha256: digest,
      httpMetadata: { contentType: storedType(mime) },
      customMetadata: { name, mime, sha256: digest },
    });
  } catch (e) {
    await quietDelete(bucket, stored);
    await release(env, { bytes: size, pending: size });
    if (/\(10037\)\s*$/.test(String((e && e.message) || ""))) {
      return reply(422, { error: "file checksum does not match" });
    }
    console.error("attachment put failed", (e && e.stack) || String(e));
    return reply(502, { error: "file could not be stored" });
  }
  const check = await verifyStored(bucket, stored, mime, size);
  if (!check.ok) {
    await quietDelete(bucket, stored);
    await release(env, { bytes: size, pending: size });
    return reply(422, { error: check.reason });
  }
  return reply(201, { ok: true, key, bytes: size });
}

class Refused extends Error {
  constructor(message, status = 422) { super(message); this.status = status; }
}

function parseEntries(entries) {
  if (!Array.isArray(entries) || entries.length === 0 || entries.length > ATTACH_MAX_FILES) {
    throw new Refused("attachments must list 1 to " + ATTACH_MAX_FILES + " files");
  }
  const seen = new Set();
  return entries.map((e) => {
    const ok = e && typeof e === "object" && typeof e.key === "string" && KEY_RE.test(e.key)
      && typeof e.mime === "string" && Object.hasOwn(ATTACH_TYPES, e.mime)
      && typeof e.sha256 === "string" && SHA_RE.test(e.sha256.toLowerCase());
    if (!ok) throw new Refused("an attachment entry is not valid");
    if (seen.has(e.key)) throw new Refused("a file is listed twice");
    seen.add(e.key);
    return { key: e.key, mime: e.mime, sha256: e.sha256.toLowerCase(), name: safeName(e.name) };
  });
}

async function writeRecord(bucket, rid, copies, created, issue) {
  await bucket.put(`i/${rid}`, "", {
    customMetadata: { keys: copies.map((c) => c.key).join(","), created, issue: issue === null ? "" : String(issue), missing_since: "" },
  });
}

// Validates the pictures a report names, claims each pending key for this filing (a key is
// used by one report only), reserves the operations and bytes of the copies, copies each to
// a fresh signed a/ key, writes the retention record and returns { block, commit(number),
// rollback() } where block is the markdown to append to the issue body; commit also deletes
// the pending uploads and gives their bytes back. Or { error: { status, body } } (422 for a
// picture that does not match or was already used, 429 past the rate limit, 507 or 503 when
// the quota refuses, 502 for a storage failure; the body of each says filed: false). A key this
// Worker did not sign as an upload is refused before any storage or counter call. Each step
// reserves only the operations it is about to make: one read per head, the writes after every
// key checked out and was claimed. *ip* names the caller for the rate limit.
export async function beginAttachments(entries, env, authorized, ip = "unknown") {
  const gate = await attachmentsGate(env, authorized);
  if (gate) return { error: reply(gate.status, { ...gate.body, filed: false }) };
  const bucket = env.ATTACHMENTS;
  const copies = [];
  const rid = randomKey();
  const created = new Date().toISOString();
  let recordWritten = false;
  let reservedBytes = 0;
  let claim = null;
  let pendingKeys = [];
  let pendingSizes = [];
  const rollback = async () => {
    for (const c of copies) await quietDelete(bucket, `a/${c.key}`);
    if (recordWritten) await quietDelete(bucket, `i/${rid}`);
    if (reservedBytes) await release(env, { bytes: reservedBytes });
    reservedBytes = 0;
    if (claim) await unclaimKeys(env, pendingKeys, claim.owner);
    claim = null;
  };
  let refusal = null;
  try {
    const parsed = parseEntries(entries);
    const n = parsed.length;
    for (const p of parsed) {
      if (!(await keyIsSigned(env, p.key, "p"))) throw new Refused("a file was not uploaded or does not match");
    }
    const limiter = env.ATTACH_RATE_LIMIT || env.RATE_LIMIT;
    if (limiter) {
      for (let i = 0; i < n; i++) {
        const { success } = await limiter.limit({ key: `att:${ip}` });
        if (!success) throw new Refused("rate limited: too many files from your network, please wait", 429);
      }
    }
    let actual = 0;
    for (const p of parsed) {
      const read = await reserve(env, { bw: 1 });
      if (!read.ok) { refusal = read; throw new Refused("quota"); }
      const head = await bucket.head(`pending/${p.key}`);
      const meta = head && head.customMetadata;
      if (!head || !meta || meta.mime !== p.mime || meta.sha256 !== p.sha256 || head.size > ATTACH_MAX_BYTES) {
        throw new Refused("a file was not uploaded or does not match");
      }
      actual += head.size;
      pendingSizes.push(head.size);
    }
    pendingKeys = parsed.map((p) => p.key);
    const claimed = await claimKeys(env, pendingKeys);
    if (!claimed.ok) {
      if (claimed.reason === "used") throw new Refused("a file was already used by another report");
      refusal = claimed;
      throw new Refused("quota");
    }
    claim = claimed;
    const writes = await reserve(env, { bytes: actual, a: n + 2, bw: n });
    if (!writes.ok) { refusal = writes; throw new Refused("quota"); }
    reservedBytes = actual;
    for (const p of parsed) {
      const src = await bucket.get(`pending/${p.key}`);
      if (!src || !src.body) throw new Refused("a file was not uploaded or does not match");
      const finalKey = await signedKey(env);
      const { readable, writable } = new FixedLengthStream(src.size);
      const piping = src.body.pipeTo(writable);
      await Promise.all([
        bucket.put(`a/${finalKey}`, readable, {
          sha256: p.sha256,
          httpMetadata: { contentType: storedType(p.mime) },
          customMetadata: { name: p.name, mime: p.mime, sha256: p.sha256 },
        }),
        piping,
      ]);
      copies.push({ key: finalKey, ext: ATTACH_TYPES[p.mime], name: p.name, mime: p.mime, size: src.size });
    }
    await writeRecord(bucket, rid, copies, created, null);
    recordWritten = true;
  } catch (e) {
    await rollback();
    if (refusal) return { error: { ...quotaReply(refusal), body: { ...quotaReply(refusal).body, filed: false } } };
    if (e instanceof Refused) return { error: reply(e.status, { error: e.message, filed: false }) };
    console.error("attachment copy failed", (e && e.stack) || String(e));
    return { error: reply(502, { error: "files could not be stored", filed: false }) };
  }
  const base = String(env.PUBLIC_BASE_URL).replace(/\/+$/, "");
  const link = (c) => `${base}/a/${c.key}.${c.ext}`;
  const pictures = copies.filter((c) => c.mime !== "text/plain").map((c) => `![${markdownText(c.name)}](${link(c)})`);
  const files = copies.filter((c) => c.mime === "text/plain")
    .map((c) => `- [${markdownText(c.name)}](${link(c)}) (${sizeLabel(c.size)})`);
  const owner = claim.owner;
  return {
    block: "\n\n## Attached files\n\n" + [pictures.join("\n"), files.join("\n")].filter(Boolean).join("\n\n") + "\n",
    rollback,
    async commit(number) {
      const known = Number.isInteger(number) ? number : null;
      for (let attempt = 1; attempt <= 3; attempt++) {
        try { await writeRecord(bucket, rid, copies, created, known); break; } catch (e) {
          console.error("retention record update failed", rid, attempt, (e && e.message) || String(e));
        }
      }
      let freed = 0;
      const deleted = [];
      const kept = [];
      for (let i = 0; i < pendingKeys.length; i++) {
        try {
          await bucket.delete(`pending/${pendingKeys[i]}`);
          freed += pendingSizes[i];
          deleted.push(pendingKeys[i]);
        } catch (e) {
          kept.push(pendingKeys[i]);
          console.error("pending upload delete failed", pendingKeys[i], (e && e.message) || String(e));
        }
      }
      if (freed) await release(env, { bytes: freed, pending: freed });
      await unclaimKeys(env, deleted, owner);
      await keepClaims(env, kept, owner, Date.now() + CLAIM_KEEP_MS);
    },
  };
}

function unavailable(reason) {
  return new Response(JSON.stringify({ error: "pictures are temporarily unavailable", reason }),
    { status: 503, headers: { "Content-Type": "application/json", "Retry-After": "3600" } });
}

const GONE_TTL_MS = 600000;
const GONE_MAX = 2000;
const gone = new Map();

export function resetServeCache() { gone.clear(); }

function rememberGone(key, now) {
  if (gone.size >= GONE_MAX) gone.delete(gone.keys().next().value);
  gone.set(key, now + GONE_TTL_MS);
}

// GET or HEAD /a/<key>.<ext>: one counted read of an object under a/ whose stored type
// matches the extension; pending/ and every other prefix are unreachable. A key this Worker
// did not sign is a 404 with no storage or counter call; a key found missing is remembered
// for ten minutes in this isolate; one caller asking for one picture more often than the
// rate limit allows gets a 429, and so does one address asking for pictures more often than the
// VIEW_RATE_LIMIT binding allows over all pictures. A GET without a Range header is first looked
// up in the Cloudflare cache of the data centre, where a hit (a 304 when its ETag matches
// If-None-Match) costs no read and no view; a full 200 answer from the bucket is stored there
// through *ctx*.waitUntil. 503 while the quota (the
// month's views and the day's share of them) does not allow the read.
export async function servePicture(request, env, file, now = Date.now(), ctx = null) {
  const m = /^([0-9a-f]{32})\.(png|jpg|txt)$/.exec(file);
  const missing = () => new Response("not found", { status: 404 });
  if (!m || !env.ATTACHMENTS) return missing();
  let signed;
  try {
    signed = await keyIsSigned(env, m[1]);
  } catch (e) {
    if (e instanceof KeyUnavailable) return unavailable("unavailable");
    throw e;
  }
  if (!signed) return missing();
  const until = gone.get(m[1]);
  if (until !== undefined) {
    if (until > now) return missing();
    gone.delete(m[1]);
  }
  const cache = request.method === "GET" && !request.headers.has("range") ? edgeCache() : null;
  const cacheKey = cache ? new Request(new URL(`/a/${file}`, request.url).toString(), { method: "GET" }) : null;
  if (cache) {
    try {
      const hit = await cache.match(cacheKey);
      if (hit) return notModified(request, hit) || hit;
    } catch (e) {
      console.error("picture cache read failed", (e && e.message) || String(e));
    }
  }
  const ip = request.headers.get("cf-connecting-ip") || "unknown";
  for (const [limiter, key] of [[env.RATE_LIMIT, `view:${ip}:${m[1]}`], [env.VIEW_RATE_LIMIT, `viewall:${ip}`]]) {
    if (!limiter) continue;
    const { success } = await limiter.limit({ key });
    if (!success) {
      return new Response("too many requests", { status: 429, headers: { "Retry-After": "60" } });
    }
  }
  const view = await takeView(env, now);
  if (!view.ok) return unavailable(view.reason);
  const bucket = env.ATTACHMENTS;
  const stored = `a/${m[1]}`;
  const options = { onlyIf: request.headers };
  if (request.headers.has("range")) options.range = request.headers;
  let obj;
  try { obj = await bucket.get(stored, options); } catch (e) {
    if (/\(10039\)\s*$/.test(String((e && e.message) || ""))) {
      const more = await takeView(env);
      if (!more.ok) return unavailable(more.reason);
      const head = await bucket.head(stored);
      return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${head ? head.size : 0}` } });
    }
    throw e;
  }
  if (!obj) { rememberGone(m[1], now); return missing(); }
  const type = mimeOfStored(obj.httpMetadata && obj.httpMetadata.contentType);
  if (!Object.hasOwn(ATTACH_TYPES, type) || ATTACH_TYPES[type] !== m[2]) {
    if (obj.body) await obj.body.cancel();
    return missing();
  }
  const headers = new Headers({
    "Content-Type": storedType(type),
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
    "Cache-Control": `public, max-age=${PICTURE_MAX_AGE_S}`,
    "Accept-Ranges": "bytes",
  });
  if (obj.httpEtag) headers.set("ETag", obj.httpEtag);
  if (obj.body === undefined) return new Response(null, { status: 304, headers });
  let status = 200;
  let length = obj.size;
  if (obj.range && obj.range.offset !== undefined && (obj.range.offset !== 0 || obj.range.length !== obj.size)) {
    status = 206;
    length = obj.range.length;
    headers.set("Content-Range", `bytes ${obj.range.offset}-${obj.range.offset + length - 1}/${obj.size}`);
  }
  headers.set("Content-Length", String(length));
  const out = new Response(request.method === "HEAD" ? null : obj.body, { status, headers });
  if (cache && status === 200 && !request.headers.has("if-none-match") && ctx && typeof ctx.waitUntil === "function") {
    ctx.waitUntil(cache.put(cacheKey, out.clone()).catch((e) => {
      console.error("picture cache write failed", (e && e.message) || String(e));
    }));
  }
  return out;
}

export const PICTURE_MAX_AGE_S = 86400;

// A 304 for a request whose If-None-Match names the ETag of the cached *hit*, else null.
function notModified(request, hit) {
  const wanted = request.headers.get("if-none-match");
  const etag = hit.headers.get("etag");
  if (!wanted || !etag) return null;
  const same = wanted.split(",").some((t) => t.trim() === "*" || t.trim().replace(/^W\//, "") === etag.replace(/^W\//, ""));
  if (!same) return null;
  const headers = new Headers(hit.headers);
  headers.delete("content-length");
  return new Response(null, { status: 304, headers });
}

// The data centre's cache, or null where the runtime has none.
function edgeCache() {
  return (typeof caches !== "undefined" && caches && caches.default) || null;
}
