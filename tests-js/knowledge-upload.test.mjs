// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

// Without host filesystem access, kbAddDocs routes to kbUploadDocs, which reads
// each device file to base64 and POSTs to /api/rag/collections/<name>/upload.

const tick = () => new Promise((r) => setTimeout(r, 0));

function setup(fetchImpl) {
  const { window } = loadAppWithPages({ fetchImpl });
  runScript(window, `
    caps.fsAccess = "none";                    // no host access -> device upload
    streamJob = () => Promise.resolve({ status: "done" });
  `);
  return window;
}

test("non-host add-docs uploads device files to /upload", async () => {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u.includes("/upload"))
      return { ok: true, status: 200, text: async () => "",
               json: async () => ({ job_id: "j1" }) };
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ collections: [], fs_access: "none" }) };
  };
  const window = setup(fetchImpl);
  runScript(window, `
    pickDeviceFiles = () => Promise.resolve([{ name: "notes.md", size: 12 }]);
    fileToB64 = () => Promise.resolve("aGVsbG8=");
  `);
  runScript(window, "kbAddDocs('mycoll');");
  for (let i = 0; i < 8; i++) await tick();

  const up = calls.find((c) => c.url.includes("/upload"));
  assert.ok(up, "an /upload POST was sent");
  const body = JSON.parse(up.opts.body);
  assert.equal(body.files.length, 1);
  assert.equal(body.files[0].filename, "notes.md");
  assert.equal(body.files[0].content_b64, "aGVsbG8=");
  // a non-host caller does not hit the server-path /add
  assert.equal(calls.filter((c) => c.url.endsWith("/add")).length, 0,
    "no server-path /add for a non-host caller");
});

test("oversized device files are skipped, not uploaded", async () => {
  const calls = [];
  const fetchImpl = async (url) => {
    calls.push(String(url));
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ collections: [], fs_access: "none" }) };
  };
  const window = setup(fetchImpl);
  runScript(window, `
    pickDeviceFiles = () => Promise.resolve([{ name: "huge.pdf", size: 31 * 1024 * 1024 }]);
    fileToB64 = () => Promise.resolve("x");
  `);
  runScript(window, "kbAddDocs('mycoll');");
  for (let i = 0; i < 6; i++) await tick();
  assert.equal(calls.filter((c) => c.includes("/upload")).length, 0,
    "a file over the 30 MB cap is not uploaded");
});

test("cancelling the device picker sends no upload", async () => {
  const calls = [];
  const fetchImpl = async (url) => {
    calls.push(String(url));
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ collections: [], fs_access: "none" }) };
  };
  const window = setup(fetchImpl);
  runScript(window, `pickDeviceFiles = () => Promise.resolve([]);`);
  runScript(window, "kbAddDocs('mycoll');");
  for (let i = 0; i < 6; i++) await tick();
  assert.equal(calls.filter((c) => c.includes("/upload")).length, 0,
    "no upload when the picker is dismissed");
});

for (const [press, sent, said] of [["Keep both", "keep", /job/], ["Replace", "replace", /job/],
                                   ["Cancel", null, /Nothing was uploaded\./]]) {
  test(`another text under the name is asked about once: ${press}`, async () => {
    const bodies = [];
    const answer = (status, data) => ({ ok: status < 400, status, text: async () => "", json: async () => data });
    const window = setup(async (url, opts = {}) => {
      if (!String(url).includes("/upload")) return answer(200, { collections: [], fs_access: "none" });
      bodies.push(JSON.parse(opts.body));
      return bodies.at(-1).same_name ? answer(200, { job_id: "j1" })
        : answer(409, { needs_confirm: true, reason: "same_name", names: ["a.txt", "b.txt"], seen: "s1", detail: "no" });
    });
    runScript(window, `
      pickDeviceFiles = () => Promise.resolve([{ name: "a.txt", size: 1 }, { name: "b.txt", size: 1 }]);
      fileToB64 = () => Promise.resolve("aGVsbG8=");
      streamJobToLog = async (id, log) => { log.textContent += id === "j1" ? "job" : ""; return { status: "done" }; };
      kbAddDocs('mycoll');
    `);
    const modal = window.document.getElementById("modal");
    for (let i = 0; i < 20 && modal.style.display === "none"; i++) await tick();
    assert.match(modal.textContent, /2 files are already there/);
    assert.match(modal.textContent, /other texts under these names: a\.txt, b\.txt/);
    [...modal.querySelectorAll("button")].find((b) => b.textContent === press).click();
    for (let i = 0; i < 20; i++) await tick();
    assert.deepEqual(bodies.slice(1).map((b) => [b.same_name, b.seen, b.files.length]), sent ? [[sent, "s1", 2]] : []);
    assert.match(window.document.getElementById("kb-log").textContent, said);
  });
}
