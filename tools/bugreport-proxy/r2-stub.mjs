// SPDX-License-Identifier: AGPL-3.0-or-later
//
// In-memory stand-ins for the Workers runtime pieces the picture storage uses: an R2
// bucket (put with a sha256 check that fails the way R2 does, head, get with ranges,
// delete, paged list) and FixedLengthStream.

import { createHash } from "node:crypto";

if (typeof globalThis.FixedLengthStream === "undefined") {
  globalThis.FixedLengthStream = class FixedLengthStream {
    constructor(length) {
      let seen = 0;
      const ts = new TransformStream({
        transform(chunk, controller) { seen += chunk.byteLength; controller.enqueue(chunk); },
        flush() { if (seen !== length) throw new TypeError("FixedLengthStream length mismatch"); },
      });
      this.readable = ts.readable;
      this.writable = ts.writable;
    }
  };
}

export function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

export function makePng(extra = 40, fill = 7) {
  const head = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  const tail = [0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82];
  return new Uint8Array([...head, ...new Uint8Array(extra).fill(fill), ...tail]);
}

export function makeJpeg(extra = 40, fill = 9) {
  return new Uint8Array([0xff, 0xd8, 0xff, ...new Uint8Array(extra).fill(fill), 0xff, 0xd9]);
}

async function toBytes(value) {
  if (value === null || value === undefined) return new Uint8Array();
  if (typeof value === "string") return new TextEncoder().encode(value);
  return new Uint8Array(await new Response(value).arrayBuffer());
}

function parseRange(range, size) {
  if (!range) return null;
  if (typeof range.get === "function") {
    const m = /^bytes=(\d+)-(\d*)$/.exec(range.get("range") || "");
    if (!m) return null;
    const offset = Number(m[1]);
    const end = m[2] === "" ? size - 1 : Math.min(Number(m[2]), size - 1);
    return { offset, length: end - offset + 1 };
  }
  return { offset: range.offset, length: range.length };
}

export function makeBucket({ pageSize = 1000 } = {}) {
  const store = new Map();
  const calls = [];
  const bucket = {
    store, calls, pageSize, failOn: null, failList: false, deleteCalls: [],
    async put(key, value, opts = {}) {
      calls.push(["put", key]);
      if (bucket.failOn && bucket.failOn("put", key)) throw new Error("put failed");
      const bytes = await toBytes(value);
      if (opts.sha256 && sha256Hex(bytes) !== String(opts.sha256).toLowerCase()) {
        throw new Error("put: The SHA-256 checksum you specified did not match what we received. (10037)");
      }
      store.set(key, {
        bytes, httpMetadata: opts.httpMetadata || {}, customMetadata: opts.customMetadata || {},
        uploaded: new Date(bucket.now ? bucket.now() : Date.now()),
      });
      return { key };
    },
    async head(key) {
      calls.push(["head", key]);
      const o = store.get(key);
      return o ? view(key, o) : null;
    },
    async get(key, opts = {}) {
      calls.push(["get", key]);
      if (bucket.failOn && bucket.failOn("get", key)) throw new Error("get failed");
      const o = store.get(key);
      if (!o) return null;
      const out = view(key, o);
      const range = parseRange(opts.range, o.bytes.length);
      if (range && (range.offset >= o.bytes.length || range.length <= 0)) {
        throw new Error("get: The requested range is not satisfiable (10039)");
      }
      const slice = range ? o.bytes.slice(range.offset, range.offset + range.length) : o.bytes;
      if (range) out.range = range;
      const etag = out.httpEtag;
      if (opts.onlyIf && typeof opts.onlyIf.get === "function" && opts.onlyIf.get("if-none-match") === etag) {
        return out;
      }
      out.body = new Response(slice).body;
      return out;
    },
    async delete(key) {
      const keys = Array.isArray(key) ? key : [key];
      if (keys.length > 1000) throw new Error("delete takes at most 1000 keys");
      bucket.deleteCalls.push(keys.length);
      for (const k of keys) calls.push(["delete", k]);
      for (const k of keys) {
        if (bucket.failOn && bucket.failOn("delete", k)) throw new Error("delete failed");
      }
      for (const k of keys) store.delete(k);
    },
    async list({ prefix = "", cursor, include, limit } = {}) {
      calls.push(["list", prefix]);
      if (bucket.failList) throw new Error("list failed");
      const keys = [...store.keys()].filter((k) => k.startsWith(prefix)).sort();
      const start = cursor ? Number(cursor) : 0;
      const size = Math.min(limit || bucket.pageSize, bucket.pageSize);
      const page = keys.slice(start, start + size);
      const next = start + size;
      return {
        objects: page.map((k) => {
          const o = store.get(k);
          const item = { key: k, size: o.bytes.length, uploaded: o.uploaded };
          if (include && include.includes("customMetadata")) item.customMetadata = o.customMetadata;
          return item;
        }),
        truncated: next < keys.length,
        cursor: next < keys.length ? String(next) : undefined,
      };
    },
  };
  return bucket;
}

function view(key, o) {
  return {
    key, size: o.bytes.length, httpMetadata: o.httpMetadata, customMetadata: o.customMetadata,
    httpEtag: `"${sha256Hex(o.bytes).slice(0, 16)}"`, uploaded: o.uploaded,
  };
}
