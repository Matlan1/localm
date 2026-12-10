// SPDX-License-Identifier: AGPL-3.0-or-later
// integrityBadgeFor(m) in pages/models.js: the integrity-scan badge of a model
// row. A never-scanned, changed, unfinished, unreadable or partly checked model
// is marked as such, never like a clean one; red only for a high-severity
// finding, amber for a medium one.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const okFetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => "" });

function badgeFor() {
  const { window } = loadAppWithPages({ fetchImpl: okFetch });
  return window.integrityBadgeFor;
}

const fresh = (extra) => ({ state: "fresh", verdict: "clean", severity: null, findings: [],
  incomplete: [], sampled: [], acknowledged: null, ...extra });

function classes(b) {
  return b.className.split(/\s+/);
}

test("integrityBadgeFor: a fully checked clean model and an uncovered one have no badge", () => {
  const f = badgeFor();
  assert.equal(f({ name: "m", integrity: fresh() }), null);
  assert.equal(f({ name: "m" }), null);
});

test("integrityBadgeFor: never scanned and changed since the scan show 'not scanned'", () => {
  const f = badgeFor();
  for (const state of ["missing", "stale"]) {
    const b = f({ name: "m", integrity: { state } });
    assert.ok(b, state);
    assert.match(b.textContent, /not scanned/i, state);
    assert.ok(classes(b).includes("st-unknown"), state);
  }
});

test("integrityBadgeFor: an unfinished scan and an unreadable record are amber, named", () => {
  const f = badgeFor();
  const pending = f({ name: "m", integrity: { state: "pending" } });
  assert.match(pending.textContent, /not finished/i);
  assert.ok(classes(pending).includes("st-warn"));
  const bad = f({ name: "m", integrity: { state: "unreadable" } });
  assert.match(bad.textContent, /unreadable/i);
  assert.ok(classes(bad).includes("st-warn"));
});

test("integrityBadgeFor: a sampled scan shows 'partly checked' with its notes", () => {
  const f = badgeFor();
  const b = f({ name: "m", integrity: fresh({ verdict: "sampled", sampled: ["32 MiB read"] }) });
  assert.match(b.textContent, /partly checked/i);
  assert.match(b.title, /32 MiB read/);
  assert.ok(!classes(b).includes("st-ok"));
});

test("integrityBadgeFor: red only for a high-severity finding, amber for a medium one", () => {
  const f = badgeFor();
  const high = f({ name: "m", integrity: fresh({ verdict: "findings", severity: "high", findings: ["x"] }) });
  assert.ok(classes(high).includes("st-error"));
  const medium = f({ name: "m", integrity: fresh({ verdict: "findings", severity: "medium", findings: ["y"] }) });
  assert.ok(classes(medium).includes("st-warn"));
  assert.ok(!classes(medium).includes("st-error"));
  assert.match(medium.title, /y/);
});

test("integrityBadgeFor: a kept model shows 'kept', not clean and not red", () => {
  const f = badgeFor();
  const b = f({ name: "m", integrity: fresh({ verdict: "findings", severity: "high", findings: ["x"],
    acknowledged: "2026-12-10T00:00:00Z" }) });
  assert.match(b.textContent, /kept/i);
  assert.ok(classes(b).includes("st-warn"));
});
