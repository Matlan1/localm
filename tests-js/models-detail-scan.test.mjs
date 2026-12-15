// SPDX-License-Identifier: AGPL-3.0-or-later
// showModelDetail in pages/models.js: the "Integrity scan" row of the model
// detail. It carries the same mark as the list row (drawn even with the Show
// model scan marks setting off, because the user opened the details), the
// label, every detail line and the hint; a finding is the clickable button.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

function detailFetch(detail) {
  return async (url) => {
    if (String(url).includes("/v1/models/")) {
      return { ok: true, status: 200, json: async () => detail, text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

const detailFor = (integrity) => Object.assign({
  id: "m1", object: "model", owned_by: "localm", path: "m1.gguf", source: "local",
  sha256: null, size_bytes: 10, aliases: [], active: false, loaded: false, model_type: "llm",
}, integrity === undefined ? {} : { integrity });

const drain = async () => {
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));
};

const fresh = (extra) => ({ state: "fresh", verdict: "clean", severity: null, findings: [],
  incomplete: [], sampled: [], acknowledged: null, scanned_at: "2026-12-10T10:20:30+00:00", ...extra });

const STATES = {
  missing: [{ state: "missing" }, /not scanned/i, "shield"],
  stale: [{ state: "stale" }, /not scanned/i, "shield"],
  pending: [{ state: "pending" }, /not finished/i, "shield"],
  unreadable: [{ state: "unreadable" }, /unreadable/i, "shieldAlert"],
  clean: [fresh(), /nothing found/i, "shieldCheck"],
  sampled: [fresh({ verdict: "sampled", sampled: ["32 MiB read"] }), /partly checked/i, "shieldHalf"],
  incomplete: [fresh({ verdict: "incomplete", incomplete: ["tensor type 142"] }), /scan incomplete/i, "shieldAlert"],
  kept: [fresh({ verdict: "findings", severity: "high", findings: ["data after the last tensor"], acknowledged: "2026-12-10T00:00:00Z" }),
    /kept as is/i, "shieldAlert"],
};

async function open(window) {
  await window.showModelDetail("m1");
  await drain();
  return window.document.getElementById("modal-body");
}

const scanRow = (body) => [...body.querySelectorAll(".log-entry")]
  .find((r) => /integrity scan/i.test(r.querySelector(".t")?.textContent || ""));

for (const [name, [integrity, text, icon]] of Object.entries(STATES)) {
  test(`detail scan row: ${name} shows its mark, label and hint`, async () => {
    const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(integrity)) });
    const row = scanRow(await open(window));
    assert.ok(row, "the Integrity scan row is there");
    const mark = row.querySelector(".scan-mark");
    assert.ok(mark, "the mark is drawn");
    assert.equal(mark.dataset.iconName, icon);
    assert.match(row.textContent, text);
    assert.ok(row.querySelectorAll(".sub").length >= 1, "the hint line is there");
  });
}

test("detail scan row: every detail line of the scan is listed", async () => {
  const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(
    fresh({ verdict: "incomplete", incomplete: ["tensor type 142 unknown", "second note"] }))) });
  const row = scanRow(await open(window));
  assert.match(row.textContent, /tensor type 142 unknown/);
  assert.match(row.textContent, /second note/);
});

test("detail scan row: a clean model shows when it was scanned", async () => {
  const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(fresh())) });
  assert.match(scanRow(await open(window)).textContent, /Scanned .*2026/);
});

test("detail scan row: marks switched off still show in the detail, a finding is the button", async () => {
  const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(fresh())) });
  window.setShowScanMarks(false);
  assert.ok(scanRow(await open(window)).querySelector(".scan-mark"), "clean mark in the detail with the setting off");
  const w2 = loadAppWithPages({ fetchImpl: detailFetch(detailFor(
    fresh({ verdict: "findings", severity: "high", findings: ["a program follows the last tensor"] }))) }).window;
  const row = scanRow(await open(w2));
  const button = row.querySelector("button.job-state.st-error");
  assert.ok(button && /unsafe file/i.test(button.textContent));
  assert.match(row.textContent, /a program follows the last tensor/);
  const medium = loadAppWithPages({ fetchImpl: detailFetch(detailFor(
    fresh({ verdict: "findings", severity: "medium", findings: ["y"] }))) }).window;
  assert.ok(scanRow(await open(medium)).querySelector("button.job-state.st-warn"));
});

test("detail scan row: a verdict the page does not know is never drawn as clean", async () => {
  const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(fresh({ verdict: "something-new" }))) });
  const row = scanRow(await open(window));
  assert.equal(row.querySelector(".scan-mark").dataset.scanState, "unreadable");
  assert.doesNotMatch(row.textContent, /nothing found/i);
});

test("detail scan row: a model the scan does not cover has no row", async () => {
  const { window } = loadAppWithPages({ fetchImpl: detailFetch(detailFor(undefined)) });
  assert.equal(scanRow(await open(window)), undefined);
});
