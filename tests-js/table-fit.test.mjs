// SPDX-License-Identifier: AGPL-3.0-or-later
// fitTable: a table wrapper steps from the full row to the compact row to one
// card per record only when the table does not fit its own width, and steps
// back when the width grows again. The wrapper is a stub whose content width
// depends on the mode class it carries.

import { test } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const MOD = pathToFileURL(join(ROOT, "localm/plugins/gui/static/app/table-fit.js")).href;

const observers = [];
globalThis.ResizeObserver = class {
  constructor(cb) { this.cb = cb; this.targets = []; observers.push(this); }
  observe(el) { this.targets.push(el); }
  disconnect() { this.targets = []; }
};

const mutationObservers = [];
globalThis.MutationObserver = class {
  constructor(cb) { this.cb = cb; this.targets = []; mutationObservers.push(this); }
  observe(el) { this.targets.push(el); }
  disconnect() { this.targets = []; }
};
const frames = [];
globalThis.requestAnimationFrame = (cb) => { frames.push(cb); return frames.length; };
function runFrames() { while (frames.length) frames.shift()(); }

// A wrapper whose content needs `widths[mode]` px in each mode.
function stubWrapper(clientWidth, widths) {
  const classes = new Set();
  return {
    clientWidth,
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      contains: (c) => classes.has(c),
      toggle: (c, on) => { if (on) classes.add(c); else classes.delete(c); return on; },
    },
    get scrollWidth() {
      const mode = classes.has("fit-stacked") ? "stacked"
        : classes.has("fit-compact") ? "compact" : "full";
      return Math.max(this.clientWidth, widths[mode]);
    },
    classes,
  };
}

function modeOf(w) {
  return w.classes.has("fit-stacked") ? "fit-stacked"
    : w.classes.has("fit-compact") ? "fit-compact" : "full";
}

test("fitMode picks the first mode that fits", async () => {
  const { fitMode } = await import(MOD);
  assert.equal(fitMode(() => true), "full");
  assert.equal(fitMode((m) => m !== "full"), "fit-compact");
  assert.equal(fitMode(() => false), "fit-stacked");
});

test("fitTable keeps the full row when it fits", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(1200, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  assert.equal(modeOf(w), "full");
  assert.ok(w.classes.has("table-fit"), "the wrapper is marked as fitted");
});

test("fitTable hides optional columns before it stacks", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(1000, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  assert.equal(modeOf(w), "fit-compact");
});

test("fitTable stacks the rows when the compact row does not fit", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(700, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  assert.equal(modeOf(w), "fit-stacked");
});

test("fitTable re-fits when the wrapper width changes, both ways", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(700, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  const obs = observers.find((o) => o.targets.includes(w));
  assert.ok(obs, "fitTable observes the wrapper's size");
  w.clientWidth = 1300;
  obs.cb([]);
  runFrames();
  assert.equal(modeOf(w), "full");
  w.clientWidth = 950;
  obs.cb([]);
  runFrames();
  assert.equal(modeOf(w), "fit-compact");
});

test("fitTable never re-fits inside the ResizeObserver callback", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(700, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  runFrames();
  const obs = observers.find((o) => o.targets.includes(w));
  assert.equal(modeOf(w), "fit-stacked");
  w.clientWidth = 1300;
  obs.cb([]);
  assert.equal(modeOf(w), "fit-stacked", "the callback itself leaves the layout alone");
  assert.equal(frames.length, 1, "the callback schedules one re-fit on the next frame");
  runFrames();
  assert.equal(modeOf(w), "full");
});

test("fitTable re-fits once per frame when rows are added", async () => {
  const { fitTable } = await import(MOD);
  const widths = { full: 900, compact: 800, stacked: 600 };
  const w = stubWrapper(1000, widths);
  fitTable(w);
  assert.equal(modeOf(w), "full");
  const mo = mutationObservers.find((o) => o.targets.includes(w));
  assert.ok(mo, "fitTable watches the wrapper's content");
  widths.full = 1400;
  mo.cb([]);
  mo.cb([]);
  assert.equal(frames.length, 1, "two mutations in one frame schedule one re-fit");
  runFrames();
  assert.equal(modeOf(w), "fit-compact");
});

test("fitTable observes a wrapper once however often it is called", async () => {
  const { fitTable } = await import(MOD);
  const w = stubWrapper(1200, { full: 1100, compact: 900, stacked: 600 });
  fitTable(w);
  fitTable(w);
  fitTable(w);
  assert.equal(observers.filter((o) => o.targets.includes(w)).length, 1);
  assert.equal(mutationObservers.filter((o) => o.targets.includes(w)).length, 1);
});

test("fitTable ignores a missing wrapper", async () => {
  const { fitTable } = await import(MOD);
  assert.doesNotThrow(() => fitTable(null));
});
