// SPDX-License-Identifier: AGPL-3.0-or-later
// The Swagger UI files at localm/plugins/gui/static/vendor/, which draw /docs. From
//   npm pack swagger-ui-dist@5.36.0
// (dist.shasum d5805b115efd5406d8d3987096fcf6b31519f590). The hashes are taken over
// CRLF-normalised bytes.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import crypto from "node:crypto";
import { JSDOM } from "jsdom";

const VENDOR = new URL("../localm/plugins/gui/static/vendor/", import.meta.url);

const VENDORED_VERSION = "5.36.0";
const PINNED = {
  "swagger-ui-bundle.js": "sWTFoiU15A2uCMACcWdKZ+Q37BlQmMVfzt+P+sesPIg=",
  "swagger-ui.css": "frn1oSXkvJs/C3GGm2bRo9fFAfly9T1E75HCrmxb2l4=",
};

const read = (name) => fs.readFileSync(new URL(name, VENDOR));

test("the shipped files are the ones of the pinned release", () => {
  for (const [name, pinned] of Object.entries(PINNED)) {
    const lf = Buffer.from(read(name).toString("latin1").replace(/\r\n/g, "\n"), "latin1");
    assert.equal(crypto.createHash("sha256").update(lf).digest("base64"), pinned, name);
  }
  assert.ok(read("swagger-ui-bundle.js").includes(`PACKAGE_VERSION:"${VENDORED_VERSION}"`));
});

test("the shipped files draw a call under its heading, with the key button", async () => {
  const dom = new JSDOM('<!doctype html><body><div id="swagger-ui"></div></body>',
    { runScripts: "dangerously", url: "http://127.0.0.1:8642/docs", pretendToBeVisual: true });
  const { window } = dom;
  try {
    const tag = window.document.createElement("script");
    tag.textContent = read("swagger-ui-bundle.js").toString("utf8");
    window.document.head.appendChild(tag);
    window.SwaggerUIBundle({
      dom_id: "#swagger-ui", validatorUrl: null,
      spec: {
        openapi: "3.1.0", info: { title: "LocaLM", version: "1" },
        paths: { "/v1/models": { get: { tags: ["Models"], responses: { 200: { description: "ok" } } } } },
        components: { securitySchemes: { "API key": { type: "http", scheme: "bearer" } } },
      },
    });
    const drawn = () => window.document.querySelectorAll(".opblock").length;
    for (let i = 0; i < 100 && !drawn(); i++) await new Promise((r) => setTimeout(r, 50));
    assert.equal(drawn(), 1);
    assert.match(window.document.querySelector(".opblock-tag").textContent, /Models/);
    assert.ok(window.document.querySelector(".btn.authorize"));
  } finally {
    window.close();
  }
});
