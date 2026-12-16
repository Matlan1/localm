// SPDX-License-Identifier: AGPL-3.0-or-later
// integrityBadgeFor(m) in pages/models.js: the integrity-scan mark of a model
// row. A finding is loud (red "unsafe file", amber "check file"). Every other
// state is a small icon whose tooltip carries the text. Each state that says
// something different has its own look (shape and colour): green shield with a
// check for checked with nothing found, dim plain shield for not scanned / not
// finished / kept as is, blue half shield for partly checked, amber alert shield
// for an incomplete scan or an unreadable record (never clean). The "Show model
// scan marks" setting hides ONLY the marks that say "no issue" (clean, not
// scanned, not finished, partly checked); a warning always shows.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadAppWithPages } from "./harness.mjs";

const STATIC = join(dirname(fileURLToPath(import.meta.url)), "..", "localm", "plugins", "gui", "static");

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
  incomplete: fresh({ verdict: "incomplete", incomplete: ["tensor type 142"] }),
};

const TEXT = {
  missing: /not scanned/i, stale: /not scanned/i, pending: /not finished/i,
  unreadable: /unreadable/i, sampled: /partly checked/i, kept: /kept/i, clean: /nothing found/i,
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
    assert.equal(b.tabIndex, 0, `${name} can be reached with the keyboard`);
    assert.ok(b.querySelector("svg"), `${name} has an icon`);
  }
  const sampled = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.sampled });
  assert.match(sampled.title, /32 MiB read/);
  assert.match(sampled.getAttribute("aria-label"), /32 MiB read/, "a screen reader gets the detail lines too");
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

const iconOf = (b) => b.dataset.iconName;
const look = (b) => `${iconOf(b)}|${classes(b).filter((c) => c.startsWith("scan-mark-")).join(",")}`;

test("integrityBadgeFor: a clean model is a green shield with a check, distinct from the grey unscanned one", () => {
  const w = load();
  const clean = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.clean });
  assert.ok(classes(clean).includes("scan-mark-clean"));
  assert.equal(iconOf(clean), "shieldCheck");
  for (const name of ["missing", "stale", "pending"]) {
    const b = w.integrityBadgeFor({ name: "m", integrity: SUBTLE[name] });
    assert.equal(iconOf(b), "shield", name);
    assert.ok(!classes(b).includes("scan-mark-clean"), name);
    assert.ok(!classes(b).includes("scan-mark-warn"), name);
  }
});

test("integrityBadgeFor: clean, unscanned, partly checked, incomplete and kept each look different", () => {
  const w = load();
  const looks = ["clean", "missing", "sampled", "incomplete", "kept"].map(
    (n) => look(w.integrityBadgeFor({ name: "m", integrity: SUBTLE[n] })));
  assert.equal(new Set(looks).size, 5, looks.join(" / "));
  const kept = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.kept });
  assert.ok(classes(kept).includes("scan-mark-kept"), "a kept finding is not the plain unscanned shield");
  const sampled = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.sampled });
  assert.ok(classes(sampled).includes("scan-mark-partial"));
  assert.equal(iconOf(sampled), "shieldHalf");
  const incomplete = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.incomplete });
  assert.equal(iconOf(incomplete), "shieldAlert");
  const unreadable = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.unreadable });
  assert.equal(iconOf(unreadable), "shieldAlert");
  assert.ok(classes(unreadable).includes("scan-mark-warn"));
});

test("integrityBadgeFor: the clean tooltip says what was checked and when", () => {
  const w = load();
  const when = "2026-12-10T10:20:30+00:00";
  const b = w.integrityBadgeFor({ name: "m", integrity: fresh({ scanned_at: when }) });
  assert.match(b.title, /nothing found/i);
  assert.match(b.title, /hidden data/i);
  assert.match(b.title, /chat template/i);
  assert.match(b.title, /2026/);
  const noDate = w.integrityBadgeFor({ name: "m", integrity: fresh({ scanned_at: null }) });
  assert.doesNotMatch(noDate.title, /\{when\}|undefined|Invalid/);
  const partly = w.integrityBadgeFor({ name: "m", integrity: SUBTLE.sampled });
  assert.match(partly.title, /32 MiB read/);
  assert.match(partly.title, /only sampled/i);
});

test("integrityBadgeFor: a verdict the page does not know is never drawn as clean", () => {
  const w = load();
  const b = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "something-new" }) });
  assert.equal(b.dataset.scanState, "unreadable");
  assert.ok(!classes(b).includes("scan-mark-clean"));
  w.setShowScanMarks(false);
  assert.ok(w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "something-new" }) }), "and it still shows with the marks off");
  w.setShowScanMarks(true);
});

test("Show model scan marks off: only the marks that say no issue go; a warning and a finding stay", () => {
  const w = load();
  w.setShowScanMarks(false);
  for (const name of ["missing", "stale", "sampled", "clean"]) {
    assert.equal(w.integrityBadgeFor({ name: "m", integrity: SUBTLE[name] }), null, `${name} is hidden`);
  }
  for (const name of ["pending", "incomplete", "unreadable", "kept"]) {
    const b = w.integrityBadgeFor({ name: "m", integrity: SUBTLE[name] });
    assert.ok(b && isMark(b), `${name} still shows with the marks off`);
    assert.match(b.title, TEXT[name], name);
  }
  const high = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "high", findings: ["x"] }) });
  assert.ok(high && /unsafe file/i.test(high.textContent));
  const medium = w.integrityBadgeFor({ name: "m", integrity: fresh({ verdict: "findings", severity: "medium", findings: ["y"] }) });
  assert.ok(medium && /check file/i.test(medium.textContent));
  w.setShowScanMarks(true);
  for (const name of Object.keys(SUBTLE)) {
    assert.ok(w.integrityBadgeFor({ name: "m", integrity: SUBTLE[name] }), `${name} is back with the marks on`);
  }
});

test("scan mark colours come from the theme tokens, so light and dark are both readable", () => {
  const css = readFileSync(join(STATIC, "style.css"), "utf-8");
  const rule = (sel) => {
    const m = css.match(new RegExp(sel.replace(/[.]/g, "\\.") + "[^{]*\\{([^}]*)\\}"));
    assert.ok(m, `${sel} has a rule`);
    return m[1];
  };
  assert.match(rule(".scan-mark.scan-mark-clean"), /color:\s*var\(--green\)/);
  assert.match(rule(".scan-mark.scan-mark-partial"), /color:\s*var\(--accent\)/);
  assert.match(rule(".scan-mark.scan-mark-warn"), /color:\s*var\(--yellow\)/);
  assert.match(rule(".scan-mark.scan-mark-kept"), /color:\s*var\(--text-dim\)/);
  for (const sel of [".scan-mark", ".scan-mark.scan-mark-clean", ".scan-mark.scan-mark-partial", ".scan-mark.scan-mark-warn", ".scan-mark.scan-mark-kept"]) {
    assert.doesNotMatch(rule(sel), /#[0-9a-f]{3,8}\b|rgb\(/i, `${sel} uses no raw colour`);
  }
});
