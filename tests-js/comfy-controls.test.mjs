// SPDX-License-Identifier: AGPL-3.0-or-later
// The media subsection renders Stop and Restart controls; Stop POSTs
// /v1/comfy/stop.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const SCHEMA = { fields: [
  { key: "comfy_workdir", widget: "folder", label: "ComfyUI folder", help: "",
    group: "Media", owner: "image", default: "/shared" },
]};
const MEDIA = { plugins: [
  { plugin: "image", label: "Image", fields: [
    { key: "workdir", widget: "folder", label: "ComfyUI folder", help: "",
      value: "/shared", is_override: false }] },
]};

function makeFetch(posts) {
  return async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema")
      return { ok: true, status: 200, json: async () => SCHEMA, text: async () => "" };
    if (url === "/v1/media/config" && method === "GET")
      return { ok: true, status: 200, json: async () => MEDIA, text: async () => "" };
    if (url === "/v1/comfy/status")
      return { ok: true, status: 200, json: async () => ({ alive: true, launched_by_localm: true }), text: async () => "" };
    if (url === "/v1/comfy/stop" && method === "POST") {
      posts.push(url);
      return { ok: true, status: 200, json: async () => ({ ok: true, message: "stopped" }), text: async () => "" };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
}

async function render(win) {
  runScript(win, "refreshSettingsPage();");
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
}

test("media subsection renders Stop + Restart controls", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  await render(win);
  const doc = win.document;
  assert.ok(doc.querySelector(".comfy-stop-btn"), "Stop button rendered");
  assert.ok(doc.querySelector(".comfy-restart-btn"), "Restart button rendered");
  // type=button, so they do not submit the settings form.
  assert.equal(doc.querySelector(".comfy-stop-btn").type, "button");
});

test("clicking Stop POSTs /v1/comfy/stop", async () => {
  const posts = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(posts) });
  await render(win);
  win.document.querySelector(".comfy-stop-btn").onclick();
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(posts.includes("/v1/comfy/stop"), "Stop POSTed /v1/comfy/stop");
});

test("Stop on one media card repaints the ComfyUI badge of every media card", async () => {
  const three = { plugins: ["image", "music", "video"].map((plugin) => ({
    plugin, label: plugin, fields: MEDIA.plugins[0].fields })) };
  let alive = true;
  const fetchImpl = async (url, opts = {}) => {
    const method = opts.method || "GET";
    const answer = (j) => ({ ok: true, status: 200, json: async () => j, text: async () => "" });
    if (url === "/v1/config/schema") return answer(SCHEMA);
    if (url === "/v1/media/config" && method === "GET") return answer(three);
    if (url === "/v1/comfy/status") return answer({ alive, launched_by_localm: alive });
    if (url === "/v1/comfy/stop" && method === "POST") {
      alive = false;
      return answer({ ok: true, message: "stopped" });
    }
    return answer({ models: [], active: "", conversations: [], plugins: [] });
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  const doc = win.document;
  const badges = () => [...doc.querySelectorAll(".media-subsection")].map((s) => [
    s.dataset.plugin, s.querySelector(".comfy-status-badge").textContent]);
  assert.deepEqual(badges(), [["image", "ComfyUI: Running"], ["music", "ComfyUI: Running"], ["video", "ComfyUI: Running"]]);
  doc.querySelector('.media-subsection[data-plugin="video"] .comfy-stop-btn').onclick();
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(badges(), [["image", "ComfyUI: Stopped"], ["music", "ComfyUI: Stopped"], ["video", "ComfyUI: Stopped"]]);
  for (const b of doc.querySelectorAll(".comfy-stop-btn, .comfy-restart-btn")) {
    assert.equal(b.style.display, "none", "no card still offers Stop or Restart");
  }
});

test("an older ComfyUI status answer arriving last does not repaint the badge", async () => {
  const base = makeFetch([]);
  let releaseOld;
  let reads = 0;
  const status = (alive) => ({ ok: true, status: 200, json: async () => ({ alive }), text: async () => "" });
  const fetchImpl = async (url, opts = {}) => {
    if (url !== "/v1/comfy/status") return base(url, opts);
    reads += 1;
    if (reads === 2) return new Promise((r) => { releaseOld = () => r(status(true)); });
    return status(reads === 1);
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  runScript(win, "checkComfyStatus(); checkComfyStatus();");
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
  releaseOld();
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
  assert.equal(win.document.querySelector(".comfy-status-badge").textContent, "ComfyUI: Stopped");
});
