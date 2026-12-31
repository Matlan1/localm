// SPDX-License-Identifier: AGPL-3.0-or-later
// A model too big to fully fit VRAM still loads with a partial or zero GPU
// offload, and /api/models/load reports gpu_layers_offloaded /
// gpu_layers_total / degraded. These tests drive the real
// modelSelect.onchange -> switchModel -> toastLoadResult path and check the
// toast wording and class for each payload shape.
import { test } from "node:test";
import assert from "node:assert/strict";

import { loadApp, runScript } from "./harness.mjs";

function stubLoad(window, body) {
  window.fetch = (url) => {
    const u = String(url);
    if (u.includes("/api/models/load")) {
      return Promise.resolve({
        ok: true, status: 200, json: async () => body, text: async () => "",
      });
    }
    return Promise.resolve({
      ok: true, status: 200, body: null,
      json: async () => ({}), text: async () => "",
    });
  };
}

async function selectAndLoad(window, model) {
  const select = window.document.getElementById("model-select");
  const opt = window.document.createElement("option");
  opt.value = model;
  select.appendChild(opt);
  select.value = model;
  runScript(window, "window.__onchange = modelSelect.onchange;");
  await window.__onchange();
}

test("a fully-offloaded load toasts plain success, no GPU-layer wording", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "small-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false,
  });

  await selectAndLoad(window, "small-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /Model switched to small-model/);
  assert.ok(!/layers on GPU/.test(toastEl.textContent),
    "a full offload does not need to mention layer counts");
  assert.ok(!toastEl.className.includes("error"),
    "a full offload is a plain success, not a warning");
});

test("a partial-offload (silent CPU fallback) load warns with the real layer counts", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "big-model",
    gpu_layers_offloaded: 12, gpu_layers_total: 32, degraded: true,
  });

  await selectAndLoad(window, "big-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /big-model/);
  assert.match(toastEl.textContent, /12\/32 layers on GPU/,
    "must name the real placement, not just say something degraded");
  assert.match(toastEl.textContent, /CPU/i);
  assert.ok(toastEl.className.includes("error"),
    "a silent CPU fallback must not read as a plain success toast");
});

test("a zero-offload (fully CPU) load still warns, not just a full offload", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 0, gpu_layers_total: 32, degraded: true,
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /0\/32 layers on GPU/);
  assert.ok(toastEl.className.includes("error"));
});

test("a backend that cannot report placement (no gpu_layers_* fields) still toasts plain success", async () => {
  // The gpu_layers_* fields are absent entirely, as from the HF backend.
  const { window } = loadApp();
  stubLoad(window, { status: "loaded", model: "hf-model" });

  await selectAndLoad(window, "hf-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /Model switched to hf-model/);
  assert.ok(!toastEl.className.includes("error"));
});

test("a load with MoE experts in system RAM is information naming the expert layers, not a layer split", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "moe-model",
    gpu_layers_offloaded: 48, gpu_layers_total: 48, moe_cpu_layers: 18, degraded: true,
  });

  await selectAndLoad(window, "moe-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /moe-model \(18 of 48 layers keep their experts in system RAM\)/);
  assert.ok(!/48\/48 layers on GPU/.test(toastEl.textContent),
    "every layer is on the GPU, so no layer split is named");
  assert.ok(!/slower/.test(toastEl.textContent), "the planned placement is not a slowdown");
  assert.ok(!toastEl.className.includes("error"), "the planned placement is not a warning");
});

test("a MoE load names how much of the experts each token reads from system RAM", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "moe-model",
    gpu_layers_offloaded: 48, gpu_layers_total: 48, moe_cpu_layers: 18, degraded: true,
    moe_ram_read_bytes: 1610612736,
  });

  await selectAndLoad(window, "moe-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /18 of 48 layers keep their experts in system RAM; each token reads only its active experts there \(about 1\.50 GB\)/);
  assert.ok(!toastEl.className.includes("error"));
});

test("a MoE load that also moved layers to the CPU still warns", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "moe-model",
    gpu_layers_offloaded: 30, gpu_layers_total: 48, moe_cpu_layers: 48, degraded: true,
  });

  await selectAndLoad(window, "moe-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /30\/48 layers on GPU, rest on CPU; 48 of 48 layers keep their experts in system RAM - slower/);
  assert.ok(toastEl.className.includes("error"));
});

test("a model running from disk-backed memory warns even when every layer is on the GPU", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 48, gpu_layers_total: 48, degraded: false,
    use_mmap: "auto", mmap: true, mmap_from_disk: true,
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /Model switched to huge-model \(the model may not fit in available RAM, so llama\.cpp memory-maps the model file: the weights are read from disk when first used and can be dropped again while memory is short, so generation is slower than with the weights in memory\)/);
  assert.ok(toastEl.className.includes("error"),
    "a memory-mapped load is a warning, not a plain success");
});

test("disk-backed memory is named after the placement when the load is also partly on the CPU", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 12, gpu_layers_total: 32, degraded: true,
    use_mmap: "auto", mmap: true, mmap_from_disk: true,
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /12\/32 layers on GPU, rest on CPU - slower; the model may not fit in available RAM, so llama\.cpp memory-maps the model file: the weights are read from disk when first used and can be dropped again while memory is short, so generation is slower than with the weights in memory/);
});

test("CPU layers reading from disk-backed memory name the weights kept in system RAM", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 12, gpu_layers_total: 32, degraded: true,
    use_mmap: "auto", mmap: true, mmap_from_disk: true, mmap_cpu_from_disk: true,
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /12\/32 layers on GPU, rest on CPU - slower; the weights kept in system RAM may not fit in available RAM, so llama\.cpp memory-maps the model file: the weights are read from disk when first used and can be dropped again while memory is short, so generation is slower than with the weights in memory/);
  assert.ok(!/limited by the disk/.test(toastEl.textContent));
  assert.ok(toastEl.className.includes("error"));
});

test("CPU layers reading from disk name both sizes and the ways out", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 10, gpu_layers_total: 48, degraded: true,
    use_mmap: "auto", mmap: true, mmap_from_disk: true, mmap_cpu_from_disk: true,
    mmap_cpu_read_bytes: 58544328960, mmap_ram_available_bytes: 26183057408,
    mmap_headroom_bytes: 2147483648,
    mmap_note: "server text that the toast does not use",
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /10\/48 layers on GPU, rest on CPU - slower; the 54\.5 GB of weights the CPU reads while generating do not fit the 24\.4 GB of available RAM with 2 GB to spare, so llama\.cpp memory-maps the model file: the weights are read from disk when first used and can be dropped again while memory is short, so generation is slower than with the weights in memory\. Free more RAM, use a smaller quant, or put more of the model on the GPU if VRAM allows/);
  assert.ok(!/server text/.test(toastEl.textContent));
  assert.ok(toastEl.className.includes("error"));
});

test("CPU layers reading from disk without the headroom figure fall back to the unsized text", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "huge-model",
    gpu_layers_offloaded: 10, gpu_layers_total: 48, degraded: true,
    use_mmap: "auto", mmap: true, mmap_from_disk: true, mmap_cpu_from_disk: true,
    mmap_cpu_read_bytes: 58544328960, mmap_ram_available_bytes: 26183057408,
  });

  await selectAndLoad(window, "huge-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /the weights kept in system RAM may not fit in available RAM/);
  assert.ok(!/to spare/.test(toastEl.textContent));
});

test("a use_mmap off load larger than available RAM warns with the server's note", async () => {
  const { window } = loadApp();
  const note = "use_mmap is off and this load reads 12.0 GB of weights into system RAM with 3.0 GB available: the load may fail or swap. Set use_mmap to auto to map them from disk instead.";
  stubLoad(window, {
    status: "loaded", model: "big-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false,
    use_mmap: "off", mmap: false, mmap_from_disk: false, mmap_cpu_from_disk: false,
    mmap_ram_short: true, mmap_note: note,
  });

  await selectAndLoad(window, "big-model");

  const toastEl = window.document.getElementById("toast");
  assert.ok(toastEl.textContent.includes(note));
  assert.ok(toastEl.className.includes("error"));
});

test("an auto load read into memory beyond the free RAM warns with the server's note", async () => {
  const { window } = loadApp();
  const note = "this load reads 17.0 GB of weights into memory with 12.0 GB of RAM available: the system moves other programs' memory to disk to make room, so close programs you do not need.";
  stubLoad(window, {
    status: "loaded", model: "big-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false,
    use_mmap: "auto", mmap: false, mmap_from_disk: false, mmap_cpu_from_disk: false,
    mmap_read_beyond_ram: true, mmap_note: note,
  });

  await selectAndLoad(window, "big-model");

  const toastEl = window.document.getElementById("toast");
  assert.ok(toastEl.textContent.includes(note));
  assert.ok(!/disk-backed|runs slower/.test(toastEl.textContent));
});

test("an auto read that failed and was memory-mapped instead says so, not the generic disk note", async () => {
  const { window } = loadApp();
  const note = "reading 17.0 GB of weights into memory failed, so llama.cpp memory-maps the model file.";
  stubLoad(window, {
    status: "loaded", model: "big-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false,
    use_mmap: "auto", mmap: true, mmap_from_disk: true, mmap_cpu_from_disk: false,
    mmap_read_failed: true, mmap_note: note,
  });

  await selectAndLoad(window, "big-model");

  const toastEl = window.document.getElementById("toast");
  assert.ok(toastEl.textContent.includes(note));
  assert.ok(toastEl.className.includes("error"));
});

test("a mapped load that is not from disk toasts plain success", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "small-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false,
    use_mmap: "on", mmap: true, mmap_from_disk: false,
  });

  await selectAndLoad(window, "small-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /Model switched to small-model/);
  assert.ok(!/disk-backed/.test(toastEl.textContent));
  assert.ok(!toastEl.className.includes("error"));
});

test("a superseded load skips the toast entirely, degraded or not", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "superseded", model: "abandoned", by: "newer-model",
    gpu_layers_offloaded: 4, gpu_layers_total: 32, degraded: true,
  });

  await selectAndLoad(window, "abandoned");

  const toastEl = window.document.getElementById("toast");
  assert.equal(toastEl.textContent, "",
    "an abandoned load must not toast anything, even a degraded one");
});

test("a cancelled (not superseded) load also skips the toast, not a false success", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "cancelled", model: "abandoned",
    reason: "the model was unloaded while it was still loading",
  });

  await selectAndLoad(window, "abandoned");

  const toastEl = window.document.getElementById("toast");
  assert.equal(toastEl.textContent, "",
    "a load cancelled for a reason other than supersession must not read as a success");
});

test("a load pushed off the card by another LocaLM says which one holds it", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "big-model",
    gpu_layers_offloaded: 0, gpu_layers_total: 32, degraded: true,
    held_by: { port: 9111, model: "peer-model" },
  });

  await selectAndLoad(window, "big-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /0\/32 layers on GPU, rest on CPU - slower/);
  assert.match(toastEl.textContent,
    /Another LocaLM on this computer holds the graphics card \(port 9111, peer-model\)\./);
});

test("an expert load that another LocaLM pushed off the card names it too", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "moe-model",
    gpu_layers_offloaded: 48, gpu_layers_total: 48, moe_cpu_layers: 48, degraded: true,
    held_by: { port: 9111, model: "peer-model" },
  });

  await selectAndLoad(window, "moe-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent,
    /Another LocaLM on this computer holds the graphics card \(port 9111, peer-model\)\./);
});

test("a load that could not match the chosen card says so, as a warning", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "small-model",
    gpu_layers_offloaded: 32, gpu_layers_total: 32, degraded: false, untold_cards: [1],
  });

  await selectAndLoad(window, "small-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /Model switched to small-model/);
  assert.match(toastEl.textContent, /could not match GPU 1 to a graphics card this time/);
  assert.ok(toastEl.className.includes("error"));
});

test("the warning stays a warning beside an experts-in-RAM load", async () => {
  const { window } = loadApp();
  stubLoad(window, {
    status: "loaded", model: "moe-model", gpu_layers_offloaded: 32, gpu_layers_total: 32,
    degraded: true, moe_cpu_layers: 8, untold_cards: [1],
  });

  await selectAndLoad(window, "moe-model");

  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /could not match GPU 1/);
  assert.ok(toastEl.className.includes("error"));
});
