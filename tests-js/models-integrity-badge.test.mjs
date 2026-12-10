// SPDX-License-Identifier: AGPL-3.0-or-later
// integrityBadgeFor(m) in pages/models.js: the integrity-scan mark of a model
// row. A finding is loud (red "unsafe file", amber "check file"), and so is a
// scan that could not check everything (amber pill). Every other state (not
// scanned, changed since, not finished, unreadable record, partly checked, kept
// as is, checked with nothing found) is a small dim icon whose tooltip carries
// the text. The "Show model scan marks" setting hides ONLY those icons.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const okFetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => "" });

function load() {
  const { window } = loadAppWithPages({ fetchImpl: okFetch });
  return window;
}

const fresh = (extra) => ({ state: "fresh", verdict: "clean", severity: null, findings: [],
  incomplete: [], sampled: [], acknowledged: null, ...extra });

function classes(b) {
  return b.className.split(/\s+/);
}

const isMark = (b) => classes(b).includes("scan-mark");

const SUBTLE = {
  missing: { state: "missing" },
  stale: { state: "stale" },
  pending: { state: "pending" },
  unreadable: { state: "unreadable" },
  sampled: fresh({ verdict: "sampled", sampled: ["32 MiB read"] }),
  kept: fresh({ verdict: "findings", severity: "high", findings: ["x"], acknowledged: "2026-12-10T00:00:00Z" }),
  clean: fresh(),
};

const TEXT = {
  missing: /not scanned/i, stale: /not scanned/i, pending: /not finished/i,
  unreadable: /unreadable/i, sampled: /partly checked/i, kept: /kept/i, clean: /nothing found/i,
};

test("integrityBadgeFor: an uncovered model has no mark", () => {
  const w = load();
  assert.equal(w.integrityBadgeFor({ name: "m" }), null);
});

test("integrityBadgeFor: every state that is not a finding is a small dim icon with its text in the tooltip", () => {
  const w = load();
  for (const [name, integrity] of Object.entries(SUBTLE)) {
    const b = w.integrityBadgeFor({ name: "m", integrity });
    assert.ok(b, name);
    assert.ok(isMark(b), `${name} is a quiet mark`);
    assert.ok(!classes(b).includes("job-state"), `${name} is not a pill`);
    assert.equal(b.textContent, "", `${name} shows no text`);
    assert.match(b.title, TEXT[name], name);
    assert.match(b.getAttribute("aria-label"), TEXT[name], name);
    assert.ok(b.querySelector("svg"), `${name} has an icon`);
  }
  const sampled = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.sampled });
  assert.match(sampled.title, /32 MiB read/);
  const kept = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.kept });
  assert.match(kept.title, /x/);
});

test("integrityBadgeFor: red only for a high-severity finding, amber for a medium one", () => {
  const w = load();
  const high = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "high", findings: ["x"] }) });
  assert.ok(classes(high).includes("st-error"));
  assert.match(high.textContent, /unsafe file/i);
  const medium = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "medium", findings: ["y"] }) });
  assert.ok(classes(medium).includes("st-warn"));
  assert.match(medium.textContent, /check file/i);
  assert.ok(!classes(medium).includes("st-error"));
  assert.match(medium.title, /y/);
});

test("integrityBadgeFor: an incomplete scan stays an amber pill", () => {
  const w = load();
  const b = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "incomplete", incomplete: ["tensor type 142"] }) });
  assert.ok(classes(b).includes("job-state") && classes(b).includes("st-warn"));
  assert.match(b.textContent, /scan incomplete/i);
  assert.ok(!isMark(b));
});

test("Show model scan marks off: only the small icons go, findings and an incomplete scan stay", () => {
  const w = load();
  w.setShowScanMarks(false);
  for (const [name, integrity] of Object.entries(SUBTLE)) {
    if (name === "kept") continue;
    assert.equal(w.integrityBadgeFor({ name: "m", integrity }), null, `${name} is hidden`);
  }
  assert.equal(w.integrityBadgeFor({ name: "m", integrity: SUBTLE.kept }), null);
  const high = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "high", findings: ["x"] }) });
  assert.ok(high && /unsafe file/i.test(high.textContent));
  const medium = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "medium", findings: ["y"] }) });
  assert.ok(medium && /check file/i.test(medium.textContent));
  const incomplete = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "incomplete", incomplete: ["z"] }) });
  assert.ok(incomplete && /scan incomplete/i.test(incomplete.textContent));
  w.setShowScanMarks(true);
  assert.ok(w.integrityBadgeFor({ name: "m", integrity: SUBTLE.clean }));
});
