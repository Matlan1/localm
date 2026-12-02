// SPDX-License-Identifier: AGPL-3.0-or-later
// docs/gui-design.md rule 3: .btn-danger only adds the red outline, so a button
// that carries it alone has no background, padding or font size of the theme and
// renders as the browser's default white button. Every class string in the GUI
// static code that names btn-danger must also name a base button class.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const root = new URL("../localm/plugins/gui/static/", import.meta.url);

function* files(dir) {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) yield* files(p);
    else if (/\.(js|mjs|html)$/.test(e.name) && !/(vendor|\.min\.)/.test(p)) yield p;
  }
}

/** The class strings in *src* that name btn-danger and lack a base class. */
export function bareDanger(src) {
  const bad = [];
  for (const m of src.matchAll(/(["'])((?:(?!\1)[^\n\\])*?)\1/g)) {
    const lit = m[2];
    if (!/(^|\s)btn-danger(\s|$)/.test(lit)) continue;
    if (/(^|\s)btn-(secondary|primary)(\s|$)/.test(lit)) continue;
    bad.push(lit);
  }
  return bad;
}

test("the checker flags a bare btn-danger and passes the paired forms", () => {
  assert.deepEqual(bareDanger('el("button", "btn-danger", "x")'), ["btn-danger"]);
  assert.deepEqual(bareDanger('class="btn-danger" id="y"'), ["btn-danger"]);
  assert.deepEqual(bareDanger('el("button", "btn-secondary btn-danger", "x")'), []);
  assert.deepEqual(bareDanger('q("#modal-body button.btn-danger")'), []);
});

test("no GUI element carries btn-danger without a base button class", () => {
  const offenders = [];
  for (const f of files(root.pathname.replace(/^\/([A-Za-z]:)/, "$1"))) {
    for (const lit of bareDanger(readFileSync(f, "utf8"))) offenders.push(`${f}: "${lit}"`);
  }
  assert.deepEqual(offenders, []);
});
