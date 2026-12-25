// SPDX-License-Identifier: AGPL-3.0-or-later
// Models search-page VRAM caption: vramBasisCaption(totalBytes, gpuInfo) in
// pages/models.js names what the fit-badge VRAM number is - a single GPU, the
// main GPU, or a combined split.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const GIB = 1024 ** 3;
const okFetch = async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => "" });

function caption() {
  const { window } = loadAppWithPages({ fetchImpl: okFetch });
  return window.vramBasisCaption;
}

test("vramBasisCaption: single GPU -> plain 'your N GB VRAM', never 'total'", () => {
  const cap = caption();
  const msg = cap(16 * GIB, { gpus: [{ index: 0, total: 16 * GIB, free: 14 * GIB }], gpu_split_indices: [] });
  assert.match(msg, /your 16 GB VRAM/);
  assert.doesNotMatch(msg, /total VRAM/, "a single-GPU ceiling must not be called the machine total");
  assert.doesNotMatch(msg, /main GPU/, "with one GPU there is no 'main' to distinguish");
});

test("vramBasisCaption: multi-GPU, NO split configured -> combined across every discrete GPU", () => {
  const cap = caption();
  // With no split a load spreads over every discrete GPU, and vram_capacity()
  // returns their combined 32 GB.
  const msg = cap(32 * GIB, {
    gpus: [{ index: 0, total: 16 * GIB, free: 14 * GIB }, { index: 1, total: 16 * GIB, free: 15 * GIB }],
    gpu_split_indices: [],
  });
  assert.match(msg, /your 32 GB VRAM combined across 2 GPUs/);
  assert.doesNotMatch(msg, /main GPU/);
});

for (const [formats, said] of [[["gguf"], "your 16 GB VRAM"], [["gguf", "hf"], "combined across 2 GPUs"]]) {
  test(`a search for ${formats} counts a card the engine cannot use: ${formats.length > 1}`, async () => {
    const gpus = [{ index: 0, total: 16 * GIB }, { index: 1, total: 16 * GIB, left_out: "code" }];
    const { window } = loadAppWithPages({ fetchImpl: async (url) => ({
      ok: true, status: 200, text: async () => "",
      json: async () => (String(url).includes("/api/gpus") ? { gpus, gpu_split_indices: [] }
        : String(url).includes("/api/discover/search")
          ? { results: [], vram: { total: (formats.length > 1 ? 32 : 16) * GIB }, hf_backend_available: true } : {}) }) });
    const $ = (id) => window.document.getElementById(id);
    $("disc-fmt-gguf").checked = true;
    $("disc-fmt-hf").checked = formats.includes("hf");
    $("disc-query").value = "x";
    await window.discoverSearch();
    assert.match($("disc-vram").textContent, new RegExp(said));
  });
}

test("the settings of a GGUF load name no card the engine cannot use", () => {
  const { window } = loadAppWithPages({ fetchImpl: okFetch });
  const gpus = [{ index: 0, total: 16 * GIB }, { index: 1, total: 8 * GIB, left_out: "code" }, { index: 2, total: 16 * GIB }];
  const seen = (gpu_split_indices, main_gpu_index = null) => {
    const info = window.ggufGpuInfo({ gpus, gpu_split_indices, main_gpu_index });
    assert.deepEqual([...info.gpus].map((g) => g.index), [0, 2]);
    return [[...info.gpu_split_indices], info.main_gpu_index];
  };
  assert.deepEqual(seen([1]), [[], null]);
  assert.deepEqual(seen([1, 2], 1), [[2], 0]);
  assert.deepEqual(seen([0, 2], 2), [[0, 2], 2]);
});

test("the files of a repo say which memory their badges mean when a card is left out", async () => {
  const gpus = [{ index: 0, total: 16 * GIB }, { index: 1, total: 16 * GIB, left_out: "code" }];
  const { window } = loadAppWithPages({ fetchImpl: async (url) => ({ ok: true, status: 200, text: async () => "",
    json: async () => (String(url).includes("/api/gpus") ? { gpus, gpu_split_indices: [] }
      : { files: [{ file: "m.gguf", size_bytes: 20 * GIB, fit: "too-big" }], vram: { total: 16 * GIB } }) }) });
  const open = async (cards) => {
    const box = window.document.createElement("div");
    await window.discoverFiles("o/r", box, window.document.createElement("button"), cards, "llm");
    return box.textContent;
  };
  const text = await open(gpus);
  assert.match(text, /your 16 GB VRAM/);
  assert.doesNotMatch(text, /split/i, "no hint to split over the card that is left out");
  assert.doesNotMatch(await open([gpus[0]]), /your 16 GB VRAM/);
});

test("the line above a search counts the card that is left out only with Safetensors", async () => {
  const gpus = [{ index: 0, total: 16 * GIB }, { index: 1, total: 16 * GIB, left_out: "code" }];
  let total = 16 * GIB;
  const { window } = loadAppWithPages({ fetchImpl: async (url) => ({ ok: true, status: 200, text: async () => "",
    json: async () => (String(url).includes("/api/gpus") ? { gpus, gpu_split_indices: [] }
      : { results: [], vram: { total } }) }) });
  const $ = (id) => window.document.getElementById(id);
  $("disc-fmt-hf").checked = false;
  await window.discoverSearch();
  assert.match($("disc-vram").textContent, /your 16 GB VRAM/);
  assert.doesNotMatch($("disc-vram").textContent, /combined/);
  $("disc-fmt-hf").checked = true;
  total = 32 * GIB;
  await window.discoverSearch();
  assert.match($("disc-vram").textContent, /32 GB VRAM combined across 2 GPUs/);
});

test("vramBasisCaption: no split but a main GPU chosen -> that GPU, not combined", () => {
  const cap = caption();
  // vram_capacity() answers for the chosen main GPU then (an HF load runs on it).
  const msg = cap(16 * GIB, {
    gpus: [{ index: 0, total: 16 * GIB }, { index: 1, total: 16 * GIB }],
    gpu_split_indices: [],
    main_gpu_index: 1,
  });
  assert.match(msg, /main GPU's 16 GB/);
  assert.doesNotMatch(msg, /combined/);
});

test("vramBasisCaption: no split, one discrete GPU beside an integrated one -> that GPU alone", () => {
  const cap = caption();
  // llama.cpp leaves the integrated GPU out, so the number is the discrete card's.
  const msg = cap(16 * GIB, {
    gpus: [{ index: 0, total: 2 * GIB, integrated: true }, { index: 1, total: 16 * GIB, integrated: false }],
    gpu_split_indices: [],
  });
  assert.doesNotMatch(msg, /combined/);
});

test("vramBasisCaption: 2-GPU split configured -> 'combined across 2 GPUs'", () => {
  const cap = caption();
  // With a split, vram_capacity() returns the COMBINED total, so the caption
  // says combined - matching what the number actually is.
  const msg = cap(32 * GIB, {
    gpus: [{ index: 0, total: 16 * GIB, free: 14 * GIB }, { index: 1, total: 16 * GIB, free: 15 * GIB }],
    gpu_split_indices: [0, 1],
  });
  assert.match(msg, /your 32 GB VRAM combined across 2 GPUs/);
});

test("vramBasisCaption: split indices that don't map to detected GPUs fall back to main GPU", () => {
  const cap = caption();
  // A stale split (indices point at devices no longer present): vram_capacity()
  // falls back to the single main GPU, so the caption must not claim 'combined'.
  const msg = cap(16 * GIB, {
    gpus: [{ index: 0, total: 16 * GIB, free: 14 * GIB }, { index: 1, total: 16 * GIB, free: 15 * GIB }],
    gpu_split_indices: [5, 6],
  });
  assert.doesNotMatch(msg, /combined/, "an unresolvable split is not a combined total");
  assert.match(msg, /main GPU's 16 GB/);
});

test("vramBasisCaption: duplicate split indices dedup like resolve_gpu_split -> not 'combined'", () => {
  const cap = caption();
  // A hand-edited [0, 0] is not a 2-device split: vram_capacity() dedups via
  // resolve_gpu_split and returns the single main GPU, so the caption must too.
  const msg = cap(16 * GIB, {
    gpus: [{ index: 0, total: 16 * GIB }, { index: 1, total: 16 * GIB }],
    gpu_split_indices: [0, 0],
  });
  assert.doesNotMatch(msg, /combined/, "a duplicated index is one device, not a combined split");
  assert.match(msg, /main GPU's 16 GB/);
});

test("vramBasisCaption: one GPU chosen in gpu_split_indices -> names that GPU, not the main GPU", () => {
  const cap = caption();
  // A 1-entry gpu_split_indices loads a GGUF model on that GPU, and
  // vram_capacity() then reports that GPU's VRAM.
  const msg = cap(24 * GIB, {
    gpus: [{ index: 0, total: 8 * GIB }, { index: 1, total: 24 * GIB }],
    gpu_split_indices: [1],
  });
  assert.match(msg, /24 GB of GPU 1/);
  assert.doesNotMatch(msg, /main GPU/);
  assert.doesNotMatch(msg, /combined/);
});

test("vramBasisCaption: empty/failed gpu info -> plain caption, never crashes", () => {
  const cap = caption();
  assert.match(cap(8 * GIB, { gpus: [], gpu_split_indices: [] }), /your 8 GB VRAM/);
  assert.match(cap(8 * GIB, undefined), /your 8 GB VRAM/, "tolerates missing gpu info");
});

test("vramBasisCaption: cards numbered by the driver files ignore a saved split and main GPU", () => {
  const cap = caption();
  const gpus = [{ index: 0, total: 16 * GIB }, { index: 1, total: 8 * GIB }];
  const msg = cap(16 * GIB, { gpus, gpu_split_indices: [0, 1], main_gpu_index: 1, index_space: "driver" });
  assert.match(msg, /main GPU/);
  assert.doesNotMatch(msg, /combined/);
  const one = cap(16 * GIB, { gpus: [gpus[0]], gpu_split_indices: [3], index_space: "driver" });
  assert.match(one, /your 16 GB VRAM/);
});
