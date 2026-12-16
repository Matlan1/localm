// SPDX-License-Identifier: AGPL-3.0-or-later
// integrityBadgeFor(m) in pages/models.js: the integrity-scan mark of a model
// row. A finding is loud (red "unsafe file", amber "check file"). Every other
// state is a small icon whose tooltip carries the text: dim for not scanned,
// changed since, not finished, unreadable record, kept as is and
// checked with nothing found; amber for an incomplete scan (unknown, never
// clean). The "Show model scan marks" setting hides ONLY those icons.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const okFetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => "" });

function load() {
  const { window } = loadAppWithPages({ fetchImpl: okFetch });
  return window;
}

const fresh = (extra) => ({ state: "fresh", verdict: "clean", severity: null, findings: [],
  incomplete: [], acknowledged: null, ...extra });

function classes(b) {
  return b.className.split(/\s+/);
}

const isMark = (b) => classes(b).includes("scan-mark");

const SUBTLE = {
  missing: { state: "missing" },
  stale: { state: "stale" },
  pending: { state: "pending" },
  unreadable: { state: "unreadable" },
  kept: fresh({ verdict: "findings", severity: "high", findings: ["x"], acknowledged: "2026-12-10T00:00:00Z" }),
  clean: fresh(),
  incomplete: fresh({ verdict: "incomplete", incomplete: ["tensor type 142"] }),
};

const TEXT = {
  missing: /not scanned/i, stale: /not scanned/i, pending: /not finished/i,
  unreadable: /unreadable/i, kept: /kept/i, clean: /nothing found/i,
  incomplete: /scan incomplete/i,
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

test("integrityBadgeFor: an incomplete scan is an amber icon that names the problem and never reads as clean", () => {
  const w = load();
  const b = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.incomplete });
  assert.ok(isMark(b));
  assert.ok(classes(b).includes("scan-mark-warn"), "tinted amber");
  assert.match(b.title, /scan incomplete/i);
  assert.match(b.title, /tensor type 142/);
  assert.doesNotMatch(b.title, /nothing found/i);
  const clean = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.clean });
  assert.ok(!classes(clean).includes("scan-mark-warn"));
});

test("Show model scan marks off: only the small icons go, findings stay", () => {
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
  w.setShowScanMarks(true);
  assert.ok(w.integrityBadgeFor({ name: "m", integrity: SUBTLE.clean }));
});

test("integrityBadgeFor: a clean scan that skipped a check lists it and does not claim a full check", () => {
  const w = load();
  const part = w.integrityBadgeFor({ name: "m", integrity: fresh({ not_judged: ["m.gguf: the tensors it uses were not compared"] }) });
  assert.ok(isMark(part));
  assert.match(part.title, /nothing found/i);
  assert.match(part.title, /the tensors it uses were not compared/);
  assert.match(part.title, /were not made for this model/i);
  assert.doesNotMatch(part.title, /checked this model fully/i);
  const full = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.clean });
  assert.match(full.title, /checked this model fully/i);
});
