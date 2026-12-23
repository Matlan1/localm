// SPDX-License-Identifier: AGPL-3.0-or-later
//
// A local stand-in for the deployed proxy, for trying the bug reporter end to end without
// a Cloudflare account: the real worker.js behind a local HTTP server, with in-memory R2 and
// D1 stand-ins and a stubbed GitHub, so no issue is ever filed anywhere. Nothing is
// persisted; stop it with Ctrl+C.
//
//   node tools/bugreport-proxy/local-target.mjs --port 8787 --secret test-token
//
// Point localm at it (config keys bugreport_upload_url and bugreport_upload_token). The
// filed issues and the stored pictures are listed at GET /__filed and GET /__objects.

import http from "node:http";
import worker from "./worker.js";
import { makeBucket } from "./r2-stub.mjs";
import { makeD1 } from "./d1-stub.mjs";

function arg(name, fallback) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : fallback;
}

const port = Number(arg("port", "8787"));
const secret = arg("secret", "test-token");
const origin = `http://127.0.0.1:${port}`;

const bucket = makeBucket();
const quota = makeD1();
const filed = [];
const env = {
  TARGET_REPO: "example/localm", GITHUB_TOKEN: "local-target", SHARED_SECRET: secret,
  ATTACHMENTS: bucket, QUOTA: quota, PUBLIC_BASE_URL: origin,
  RATE_LIMIT: { limit: async () => ({ success: true }) },
  ATTACH_RATE_LIMIT: { limit: async () => ({ success: true }) },
};

const realFetch = globalThis.fetch;
globalThis.fetch = async (url, init = {}) => {
  const u = String(url);
  if (!u.startsWith("https://api.github.com/")) return realFetch(url, init);
  const path = u.slice("https://api.github.com".length);
  if (init.method === "POST" && path === `/repos/${env.TARGET_REPO}/issues`) {
    const issue = JSON.parse(init.body);
    const number = filed.length + 1;
    filed.push({ number, ...issue });
    return new Response(JSON.stringify({ html_url: `https://github.example/issues/${number}`, number }), { status: 201 });
  }
  if (path === `/repos/${env.TARGET_REPO}`) return new Response("{}", { status: 200 });
  if (path.startsWith(`/repos/${env.TARGET_REPO}/issues`)) return new Response("[]", { status: 200 });
  return new Response("{}", { status: 404 });
};

async function toRequest(req) {
  const headers = new Headers();
  for (const [k, v] of Object.entries(req.headers)) if (v !== undefined) headers.set(k, Array.isArray(v) ? v.join(",") : v);
  const body = req.method === "GET" || req.method === "HEAD" ? undefined : await new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
  return new Request(origin + req.url, { method: req.method, headers, body });
}

http.createServer(async (req, res) => {
  try {
    if (req.url === "/__filed") {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify(filed));
      return;
    }
    if (req.url === "/__objects") {
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify([...bucket.store].map(([key, o]) => ({ key, bytes: o.bytes.length, meta: o.customMetadata }))));
      return;
    }
    const out = await worker.fetch(await toRequest(req), env);
    res.statusCode = out.status;
    out.headers.forEach((v, k) => res.setHeader(k, v));
    res.end(Buffer.from(await out.arrayBuffer()));
  } catch (e) {
    res.statusCode = 500;
    console.error(e);
    res.end("The worker failed; the error is on this program's console.");
  }
}).listen(port, "127.0.0.1", () => console.log(`local target on ${origin}  token ${secret}`));
