// SPDX-License-Identifier: AGPL-3.0-or-later
// Every page fills the main area beside the sidebar, and no button, select or
// input leaves its card or sits behind a horizontal scroll at any window width
// from 360 to 2560 px. The tables are filled with routed worst-case rows: every
// action a row can carry, every badge, a long name with no break point.

import { test, expect } from "./_fixtures.mjs";

const LONG = "Mistral-Nemo-Instruct-2407-12B-Thinking-M-Claude-Opus-High-Reasoning.i1-Q6_K";
const NOBREAK = "x".repeat(90);

function model(name, extra = {}) {
  return {
    name, model_id: name, former_names: [], source: "hf:someone/" + name + "-GGUF",
    size_bytes: 12109566624, mtime: 1792681658, active: false, loaded: false,
    model_type: "llm", architecture: "qwen3moe", expert_count: 128, vision: true,
    audio_input: false, context_length: 131072, tool_use: true,
    integrity: { state: "fresh", verdict: "sampled", severity: null, findings: [],
                 incomplete: [], sampled: ["Q8_0 blocks: read 31 MiB of 1.8 GiB"],
                 scanned_at: "2026-12-15T12:21:40Z", acknowledged: null },
    ...extra,
  };
}

const MODELS = {
  active: LONG, show_scan_marks: true,
  models: [
    model(LONG, { active: true, loaded: true, missing: true, last_path: "models/a.gguf",
                  packages: { installable: true, addable: ["flash-attn"] } }),
    model("Qwen3-Coder-30B-A3B-Instruct-Q6_K", { loaded: true }),
    model(NOBREAK),
    model("Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning.i1-Q6_K"),
    model("film-lora", { model_type: "lora", adapter: true, base: LONG, scale: 0.8,
                         expert_count: 0, vision: false }),
    model("Qwen3-Embedding-0.6B-Q8_0", { model_type: "text-encoder", expert_count: 0 }),
    model("aZovyaPhotoreal_v1_45878", { model_type: "diffusion-unet", expert_count: 0 }),
    model("bge-reranker-v2-m3-Q8_0", { model_type: "embedding", reranker: true, expert_count: 0 }),
  ],
};

const COLLECTIONS = {
  collections: [
    { name: "Project handbook with a long collection name " + NOBREAK, n_docs: 1234,
      n_chunks: 56789, has_vectors: false, built_with: "bm25", corrupt: true,
      chunks_bad_lines: 3 },
    { name: "notes", n_docs: 12, n_chunks: 340, has_vectors: true, built_with: "embed" },
  ],
};

const JOBS = {
  jobs: [
    { id: "j1", name: "Nightly re-sync of the project handbook " + NOBREAK, enabled: true,
      last_status: "error", schedule: "0 3 * * *", cron: "0 3 * * *",
      task_kind: "rag", collection: "Project handbook", last_run: 1792681658 },
    { id: "j2", name: "digest", enabled: false, last_status: "ok", interval_s: 3600,
      task_kind: "chat", last_run: 1792681658 },
  ],
};

const INSTANCES = {
  instances: [
    { instance_id: "self", self: true },
    { instance_id: "i1", root_dir: "/srv/localm/instances/" + NOBREAK, mode: "gui",
      address: "http://127.0.0.1:8123", alive: true, same_install: true, pid: 4242 },
    { instance_id: "i2", root_dir: "/srv/other-install", mode: "serve",
      address: "http://127.0.0.1:8124", alive: false, same_install: false, pid: 4343 },
  ],
};

async function routeFixtures(page) {
  await page.route(/\/api\/instances$/, (r) => r.fulfill({ json: INSTANCES }));
  await page.route(/\/api\/models(\?.*)?$/, (r) => r.fulfill({ json: MODELS }));
  await page.route(/\/api\/rag\/collections$/, (r) =>
    r.request().method() === "GET" ? r.fulfill({ json: COLLECTIONS }) : r.continue());
  await page.route(/\/api\/jobs$/, (r) =>
    r.request().method() === "GET" ? r.fulfill({ json: JOBS }) : r.continue());
}

async function show(page, view) {
  await page.evaluate(async (v) => (await import("/app/tabs.js")).showView(v), view);
  if (view === "settings") await page.locator(".settings-filter").fill("instances");
  await page.waitForTimeout(500);
}

// Controls whose box leaves their card, and scrolling boxes (overflow-x auto or
// scroll, including the page and #main) whose content is wider than they are.
async function measure(page, view) {
  return await page.evaluate((v) => {
    const root = document.getElementById("view-" + v);
    const outside = [];
    for (const c of root.querySelectorAll("button, select, input:not([type=hidden])")) {
      const r = c.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) continue;
      const box = (c.closest(".card") || root).getBoundingClientRect();
      if (r.right > box.right + 1 || r.left < box.left - 1) {
        outside.push((c.textContent || c.id || c.tagName).trim().slice(0, 20));
      }
    }
    const scrollers = [];
    for (const e of [document.getElementById("main"), ...root.querySelectorAll("*")]) {
      const ox = getComputedStyle(e).overflowX;
      if ((ox === "auto" || ox === "scroll") && e.clientWidth > 0
          && e.scrollWidth > e.clientWidth + 1) {
        const edge = e.getBoundingClientRect().right;
        let widest = null;
        for (const d of e.querySelectorAll("*")) {
          const r = d.getBoundingClientRect();
          if (r.width > 0 && r.right > edge + 1 && (!widest || r.right > widest.r.right)) widest = { d, r };
        }
        const src = widest ? `${widest.d.tagName}#${widest.d.id}.${String(widest.d.className).slice(0, 30)}` : "?";
        scrollers.push((e.id ? "#" + e.id : e.tagName + "." + e.className) + " +"
          + (e.scrollWidth - e.clientWidth) + " by " + src);
      }
    }
    return { outside, scrollers };
  }, view);
}

test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
});

const TABLE_VIEWS = ["models", "plugins", "knowledge", "jobs", "settings"];
const ALL_VIEWS = ["chat", "coder", "images", "music", "video", "knowledge", "jobs", "models",
                   "plugins", "settings", "browser"];

test("every page fills its column with a small gutter", async ({ page }) => {
  await routeFixtures(page);
  for (const width of [1440, 1920, 2560]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.goto("/?view=models");
    await expect(page.locator("#models-table")).toBeVisible({ timeout: 30_000 });
    for (const view of ["coder", "models", "images", "music", "video", "knowledge",
                        "plugins", "settings", "jobs"]) {
      await show(page, view);
      const gaps = await page.evaluate((v) => {
        let best = null;
        for (const e of document.querySelectorAll(`#view-${v} .page, #view-${v} #coder-setup`)) {
          const r = e.getBoundingClientRect();
          if (r.width > 0 && (!best || r.width > best.r.width)) best = { e, r };
        }
        if (!best) return null;
        const col = best.e.parentElement.getBoundingClientRect();
        return { left: best.r.left - col.left, right: col.right - best.r.right };
      }, view);
      expect(gaps, `${view} has a content box`).not.toBeNull();
      expect(gaps.left, `${view} left gap at ${width}px`).toBeLessThanOrEqual(40);
      expect(gaps.right, `${view} right gap at ${width}px`).toBeLessThanOrEqual(40);
    }
  }
});

test("no control leaves its card on any page at any width", async ({ page }) => {
  test.setTimeout(600_000);
  await routeFixtures(page);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/?view=models");
  await expect(page.locator("#models-table")).toBeVisible({ timeout: 30_000 });

  for (const view of TABLE_VIEWS) {
    await show(page, view);
    await expect(page.locator(`#view-${view} table.data-table tbody tr`).first(),
      `${view} renders table rows to measure`).toBeVisible({ timeout: 30_000 });
  }

  const views = await page.evaluate(() => [...document.querySelectorAll(".view")].map((v) => v.id.slice(5)));
  for (const v of ALL_VIEWS) expect(views, `the ${v} view is built`).toContain(v);
  const failures = [];
  for (const view of views) {
    await show(page, view);
    for (let width = 360; width <= 2560; width += 40) {
      await page.setViewportSize({ width, height: 1000 });
      await page.waitForTimeout(60);
      const m = await measure(page, view);
      if (m.outside.length || m.scrollers.length) {
        failures.push(`${view}@${width}: outside=${m.outside.length} [${m.outside.slice(0, 4).join("|")}]`
          + ` scrollers=[${m.scrollers.join(", ")}]`);
      }
    }
  }
  expect(failures, failures.slice(0, 15).join("\n")).toEqual([]);
});

test("no control leaves its card in any settings section at any width", async ({ page }) => {
  test.setTimeout(600_000);
  await routeFixtures(page);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/?view=settings");
  const links = page.locator("#settings-nav .settings-nav-link");
  await expect(links.first()).toBeVisible({ timeout: 30_000 });
  const count = await links.count();
  expect(count, "settings has sections to sweep").toBeGreaterThan(1);
  const failures = [];
  for (let i = 0; i < count; i++) {
    await page.setViewportSize({ width: 1440, height: 1000 });
    await links.nth(i).click();
    await page.waitForTimeout(400);
    const label = (await links.nth(i).textContent()).trim();
    for (let width = 360; width <= 2560; width += 80) {
      await page.setViewportSize({ width, height: 1000 });
      await page.waitForTimeout(60);
      const m = await measure(page, "settings");
      if (m.outside.length || m.scrollers.length) {
        failures.push(`${label}@${width}: outside=[${m.outside.slice(0, 4).join("|")}]`
          + ` scrollers=[${m.scrollers.join(", ")}]`);
      }
    }
  }
  expect(failures, failures.slice(0, 15).join("\n")).toEqual([]);
});

test("a stacked Models table keeps its sort headers reachable", async ({ page }) => {
  await routeFixtures(page);
  await page.setViewportSize({ width: 900, height: 1000 });
  await page.goto("/?view=models");
  await expect(page.locator("#models-table.fit-stacked")).toBeVisible({ timeout: 30_000 });
  const sortable = page.locator("#models-table th.sortable");
  const visible = await sortable.evaluateAll((ths) => ths.filter((th) => th.getBoundingClientRect().width > 0).length);
  expect(visible, "every sortable header is visible in stacked mode").toBe(await sortable.count());
  await page.locator("#models-table th.sortable", { hasText: /size/i }).click();
  await expect(page.locator("#models-table th.sortable", { hasText: /size/i }))
    .toHaveAttribute("aria-sort", /ascending|descending/);
});

const CODER_BUTTONS = [
  "coder-undo", "coder-files", "coder-controls", "coder-memory",
  "coder-bg", "coder-compact", "coder-export", "coder-log",
  "coder-history", "coder-stop", "coder-end",
];

test("every coder session toolbar button stays reachable at any width", async ({ page }) => {
  test.setTimeout(300_000);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/?view=coder");
  await expect(page.locator("#setup-cwd")).toBeVisible({ timeout: 30_000 });
  await page.evaluate(() => {
    document.getElementById("coder-bar").classList.add("open");
    const opt = document.createElement("option");
    opt.textContent = "invoice-demo (24fd0d)";
    document.getElementById("session-select").appendChild(opt);
    document.getElementById("coder-cwd").textContent = "D:\\projects\\invoice-demo";
    document.getElementById("coder-state").textContent = "idle";
  });
  const failures = [];
  for (let width = 360; width <= 2560; width += 40) {
    await page.setViewportSize({ width, height: 900 });
    await page.waitForTimeout(60);
    const r = await page.evaluate((ids) => {
      const bar = document.getElementById("coder-bar").getBoundingClientRect();
      let measured = 0;
      const bad = [];
      for (const id of ids) {
        const el = document.getElementById(id);
        const b = el.getBoundingClientRect();
        if (b.width === 0 && b.height === 0) continue;
        measured += 1;
        const hit = document.elementFromPoint(Math.round(b.left + b.width / 2), Math.round(b.top + b.height / 2));
        if (b.right > bar.right + 1 || b.left < bar.left - 1 || !hit || !(hit === el || el.contains(hit))) bad.push(id);
      }
      return { measured, bad };
    }, CODER_BUTTONS);
    if (r.measured < CODER_BUTTONS.length - 1 || r.bad.length) {
      failures.push(`${width}: measured=${r.measured} unreachable=[${r.bad.join("|")}]`);
    }
  }
  expect(failures, failures.slice(0, 15).join("\n")).toEqual([]);
});

test("a sidebar dragged to its widest still leaves every control reachable", async ({ page }) => {
  await routeFixtures(page);
  await page.setViewportSize({ width: 1280, height: 1000 });
  await page.goto("/?view=models");
  await expect(page.locator("#models-table")).toBeVisible({ timeout: 30_000 });
  await page.evaluate(() => { document.getElementById("sidebar").style.width = "400px"; });
  const failures = [];
  for (const view of TABLE_VIEWS) {
    await show(page, view);
    const m = await measure(page, view);
    if (m.outside.length || m.scrollers.length) failures.push(`${view}: ${JSON.stringify(m)}`);
  }
  expect(failures, failures.join("\n")).toEqual([]);
});
