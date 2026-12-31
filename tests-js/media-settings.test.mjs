// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

// The schema carries the comfy_* media keys in group "Media". The settings form
// skips the ones annotated media_per_plugin; those are edited per-plugin in the
// Media section via /v1/media/config.
const SCHEMA = {
  fields: [
    { key: "n_ctx", widget: "number", label: "Context window", help: "",
      group: "Engine", owner: "core", min: 512, step: 512, default: 4096 },
    { key: "comfy_workdir", widget: "folder", label: "ComfyUI folder", help: "",
      group: "Media", owner: "image", default: "/shared", media_per_plugin: true },
    { key: "comfy_delete_outputs", widget: "toggle", label: "Remove copy",
      help: "", group: "Media", owner: "image", default: false,
      media_per_plugin: true },
  ],
};

// Resolved per-plugin media config: only image has fast_dequant, and every field
// inherits the shared default (is_override false).
const MEDIA = {
  plugins: [
    { plugin: "image", label: "Image", fields: [
      { key: "workdir", widget: "folder", label: "ComfyUI folder", help: "",
        value: "/shared", is_override: false },
      { key: "delete_outputs", widget: "toggle", label: "Remove ComfyUI copy",
        help: "", value: false, is_override: false },
      { key: "fast_dequant", widget: "toggle", label: "Fast GGUF dequant",
        help: "", value: true, is_override: false },
      { key: "swap_policy", widget: "select", label: "Unload the chat model for pictures, music and video", help: "",
        value: "auto", is_override: false, options: ["auto", "always", "never"] },
    ] },
    { plugin: "music", label: "Music", fields: [
      { key: "workdir", widget: "folder", label: "ComfyUI folder", help: "",
        value: "/shared", is_override: false },
    ] },
    { plugin: "video", label: "Video", fields: [
      { key: "workdir", widget: "folder", label: "ComfyUI folder", help: "",
        value: "/shared", is_override: false },
    ] },
  ],
};

function makeFetch(posts) {
  return async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema") {
      return { ok: true, status: 200, json: async () => SCHEMA, text: async () => "" };
    }
    if (url === "/v1/media/config" && method === "GET") {
      return { ok: true, status: 200, json: async () => MEDIA, text: async () => "" };
    }
    if (url.startsWith("/v1/media/config/") && method === "POST") {
      const name = url.split("/").pop();
      posts.push({ name, body: JSON.parse(opts.body) });
      return { ok: true, status: 200, text: async () => "",
               json: async () => ({ plugin: name, fields: MEDIA.plugins[0].fields }) };
    }
    return {
      ok: true, status: 200, text: async () => "",
      json: async () => ({ models: [], active: "", conversations: [], plugins: [] }),
    };
  };
}

async function render(win) {
  // Lets the one-shot /api/capabilities fetch settle, then pins host access so
  // the host-path fields render.
  await new Promise((r) => setTimeout(r, 0));
  runScript(win, `caps.fsAccess = "host"; refreshSettingsPage();`);
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
}

// The subsection <h4> holds the plugin label as its first text node, followed by
// a ComfyUI status badge <span>, so only the first child node is read.
const headLabel = (s) => {
  const h = s.querySelector(".media-sub-head");
  return (h && h.firstChild ? h.firstChild.textContent : "").trim();
};

test("media config renders one independent subsection per plugin", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  await render(win);
  const doc = win.document;

  // The group=Media schema keys are not rendered in the core form.
  assert.equal(doc.querySelector('[data-key="comfy_workdir"]'), null,
    "comfy_* media keys are skipped from the schema form");

  const media = doc.querySelector("#settings-sec-media");
  assert.ok(media, "a Media section exists");
  const subs = media.querySelectorAll(".media-subsection");
  assert.equal(subs.length, 3, "image/music/video each get a subsection");
  const heads = [...subs].map(headLabel);
  assert.deepEqual(heads, ["Image", "Music", "Video"], "in order, labelled");

  // fast_dequant appears only on the image subsection.
  const imageSub = [...subs].find((s) => headLabel(s) === "Image");
  const musicSub = [...subs].find((s) => headLabel(s) === "Music");
  assert.ok(imageSub.querySelector('[data-key="fast_dequant"]'),
    "image has the fast_dequant control");
  assert.equal(musicSub.querySelector('[data-key="fast_dequant"]'), null,
    "music has no fast_dequant control");

  // Each subsection has its own Save; the Media section is its own top-level group.
  assert.ok(imageSub.querySelector(".media-save"), "image subsection has a Save");
  assert.equal(doc.querySelector("#settings-sec-media").dataset.group, "media",
    "the Media section is its own top-level group");
  const navLabels = [...doc.querySelectorAll("#settings-nav .settings-nav-link")]
    .map((l) => l.textContent);
  assert.ok(navLabels.includes("Media"), "the Media group appears in the settings nav");

  // The three subsections sit in the responsive grid.
  const grid = media.querySelector(".media-settings-grid");
  assert.ok(grid, "the three subsections sit inside a .media-settings-grid container");
  assert.equal(grid.querySelectorAll(".media-subsection").length, 3,
    "all three subsections are inside the grid");
});

test("the subsection headings follow the interface language", async () => {
  const de = JSON.parse(readFileSync(
    new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8"));
  const base = makeFetch([]);
  const { window: win } = loadAppWithPages({
    seedLocalStorage: { "localm.language": "de" },
    fetchImpl: async (url, opts) => (String(url).includes("/i18n/de.json")
      ? { ok: true, status: 200, json: async () => de } : base(url, opts)),
  });
  await render(win);
  const heads = [...win.document.querySelectorAll("#settings-sec-media .media-subsection")]
    .map(headLabel);
  assert.deepEqual(heads, ["Bilder", "Musik", "Video"]);
  assert.ok(de["images.intro"].includes(`> ${heads[0]})`), "images.intro names that heading");
});

test("an old stored dtype is shown, and choosing default is a change Save writes", async () => {
  const options = ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"];
  const media = { plugins: [{ plugin: "video", label: "Video", fields: [
    { key: "float_type", widget: "select", label: "Model weight dtype", help: "",
      value: "fp16", options: [...options, "fp16"], is_override: true },
  ] }] };
  const posts = [];
  const fetchImpl = async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema") {
      return { ok: true, status: 200, json: async () => SCHEMA, text: async () => "" };
    }
    if (url === "/v1/media/config" && method === "GET") {
      return { ok: true, status: 200, json: async () => media, text: async () => "" };
    }
    if (url.startsWith("/v1/media/config/") && method === "POST") {
      posts.push({ name: url.split("/").pop(), body: JSON.parse(opts.body) });
      return { ok: true, status: 200, text: async () => "", json: async () => ({
        plugin: "video",
        fields: [{ ...media.plugins[0].fields[0], value: "default", options }],
      }) };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  const select = () => win.document.querySelector('select[data-key="float_type"]');
  assert.equal(select().value, "fp16", "the page shows what is stored");

  await win.saveMediaPlugin("video");
  assert.deepEqual(posts, [], "an untouched old value is not sent");

  select().value = "default";
  await win.saveMediaPlugin("video");
  assert.deepEqual(posts, [{ name: "video", body: { float_type: "default" } }]);
  for (let i = 0; i < 4; i++) await new Promise((r) => setTimeout(r, 0));
  assert.equal(select().value, "default");
  assert.deepEqual([...select().options].map((o) => o.value), options, "the old value is gone");
});

test("saving a media plugin POSTs only the changed fields", async () => {
  const posts = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(posts) });
  await render(win);
  const doc = win.document;

  const imageSub = [...doc.querySelectorAll(".media-subsection")].find(
    (s) => headLabel(s) === "Image");

  // Override the inherited workdir and toggle delete_outputs; leave fast_dequant
  // and swap_policy at their inherited values.
  imageSub.querySelector('input[data-key="workdir"]').value = "/img/own";
  imageSub.querySelector('input[data-key="delete_outputs"]').checked = true;

  imageSub.querySelector(".media-save").click();
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));

  assert.equal(posts.length, 1, "one POST to the image media config");
  assert.equal(posts[0].name, "image");
  // Compared by value: the parsed body carries the jsdom realm's prototype.
  assert.equal(JSON.stringify(posts[0].body),
    JSON.stringify({ workdir: "/img/own", delete_outputs: true }),
    "only the changed fields are sent (inherited untouched fields are not pinned)");
});

test("R12: saving one media subsection preserves unsaved edits in the others", async () => {
  // Each plugin's POST echoes its own fields back.
  const posts = [];
  const fetchImpl = async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema") {
      return { ok: true, status: 200, json: async () => SCHEMA, text: async () => "" };
    }
    if (url === "/v1/media/config" && method === "GET") {
      return { ok: true, status: 200, json: async () => MEDIA, text: async () => "" };
    }
    if (url.startsWith("/v1/media/config/") && method === "POST") {
      const name = url.split("/").pop();
      posts.push({ name, body: JSON.parse(opts.body) });
      const p = MEDIA.plugins.find((x) => x.plugin === name);
      return { ok: true, status: 200, text: async () => "",
               json: async () => ({ plugin: name, fields: p.fields }) };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  const doc = win.document;
  const sub = (name) => [...doc.querySelectorAll(".media-subsection")]
    .find((s) => s.dataset.plugin === name);

  // Edit the music subsection without saving, then save the image subsection.
  sub("music").querySelector('input[data-key="workdir"]').value = "/music/edited";
  sub("image").querySelector('input[data-key="workdir"]').value = "/image/own";
  sub("image").querySelector(".media-save").click();
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));

  assert.equal(posts.length, 1, "only the image subsection was saved");
  assert.equal(posts[0].name, "image");
  // The music subsection's unsaved edit is still in the DOM.
  assert.equal(sub("music").querySelector('input[data-key="workdir"]').value,
    "/music/edited", "the other subsection's unsaved edit survives the save");
});

test("EXPERIMENTAL comfy_gpu_placement toggle renders in Media and saves via /v1/config", async () => {
  // A schema carrying the experimental placement toggle: a core group=Media
  // toggle that renders in the Media section and saves through PATCH /v1/config.
  const SCHEMA_P = { fields: [
    ...SCHEMA.fields,
    { key: "comfy_gpu_placement", widget: "toggle",
      label: "Split media across GPUs (experimental)",
      help: "Off by default. Puts CLIP+VAE on a second card.",
      group: "Media", owner: "image", default: false, applies: "restart" },
  ] };
  const patches = [];
  const fetchImpl = async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema")
      return { ok: true, status: 200, json: async () => SCHEMA_P, text: async () => "" };
    if (url === "/v1/media/config" && method === "GET")
      return { ok: true, status: 200, json: async () => MEDIA, text: async () => "" };
    if (url === "/v1/config" && method === "PATCH") {
      patches.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  const doc = win.document;

  // The toggle renders inside the Media section, not the flat core form.
  const media = doc.querySelector("#settings-sec-media");
  const toggle = media.querySelector('input[data-key="comfy_gpu_placement"]');
  assert.ok(toggle, "the experimental placement toggle renders in the Media section");
  assert.equal(toggle.type, "checkbox", "it is a checkbox (a TOGGLE widget)");
  assert.equal(toggle.checked, false, "default off");
  // It is a single global control, not part of a per-plugin subsection.
  const box = toggle.closest(".media-comfy-box");
  assert.ok(box, "the toggle sits in a media-comfy box, not a per-plugin subsection");
  assert.ok(/experimental/i.test(box.textContent),
    "the box is labelled experimental so the user knows it is unproven");

  // Turning it on and clicking its Save PATCHes /v1/config with just this key.
  toggle.checked = true;
  const save = box.querySelector("button.btn-primary");
  assert.ok(save, "the experimental box has its own Save");
  save.click();
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1, "one PATCH /v1/config");
  assert.equal(patches[0].comfy_gpu_placement, true,
    "the toggle value reaches the config PATCH");
});

const DOWNLOADS = { key: "comfy_downloads", widget: "select", label: "Downloaded models for your ComfyUI",
  help: "help", group: "Media", owner: "image", default: "comfyui", options: ["localm", "link", "comfyui"] };
const OWN = [{ folder: "D:\\comfy", plugins: ["image", "music", "video"] }];
const ticks = async () => { for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 0)); };

/** The Settings page with the setting of the person's own ComfyUI; *server* has what it answers. */
async function ownComfyPage(server) {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const reply = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });
    if (url === "/v1/config/schema") return reply({ fields: [...SCHEMA.fields, { ...DOWNLOADS, default: server.chosen || "comfyui" }] });
    if (url === "/v1/media/config") return reply({ ...MEDIA, own_comfy: server.own });
    if (String(url).startsWith("/v1/media/config/"))
      return reply({ fields: MEDIA.plugins[0].fields, own_comfy: server.own });
    if (url === "/api/comfy/managed-status")
      return reply({ installed: false, state: "not_installed", managed_active: server.managed });
    if (url === "/v1/config" && opts.method === "PATCH") {
      patches.push(JSON.parse(opts.body));
      return reply(server.answer || {});
    }
    return reply({ models: [], active: "", conversations: [], plugins: [] });
  } });
  await render(win);
  const find = () => win.document.querySelector('#settings-sec-media select[data-key="comfy_downloads"]');
  return { win, patches, find };
}

for (const [answer, said, isError] of [
  [{ comfy_link_added: true }, /from its next start/, false],
  [{ warnings: ["The link could not be removed from D:\\comfy: in use."] }, /removed from D:\\comfy: in use/, true],
]) {
  test(`saving "Downloaded models for your ComfyUI" says ${Object.keys(answer)[0]}`, async () => {
    const { win, patches, find } = await ownComfyPage({ own: OWN, answer });
    const select = find();
    assert.deepEqual([...select.options].map((o) => o.textContent), ["Keep them in LocaLM's folder",
      "Keep them in LocaLM's folder and add a link in this ComfyUI", "Save them into this ComfyUI's models folder"]);
    select.value = "link";
    select.closest(".media-comfy-box").querySelector("button.btn-primary").click();
    await ticks();
    assert.deepEqual(patches, [{ comfy_downloads: "link" }]);
    const toast = win.document.getElementById("toast");
    assert.match(toast.textContent, said);
    assert.equal(toast.className.includes("error"), isError);
  });
}

test("where downloads for the own ComfyUI go stands with its folder, one sentence for the choice", async () => {
  const { win, find } = await ownComfyPage({ own: OWN });
  const box = find().closest(".media-comfy-box");
  assert.match(box.textContent, /My own ComfyUI/);
  assert.match(box.textContent, /Folder: D:\\comfy/);
  const says = () => find().closest("[data-field-key]").querySelector(".setting-help").textContent;
  assert.match(says(), /are in your ComfyUI and stay there/);
  for (const [value, text] of [["localm", /when LocaLM starts it/], ["link", /custom nodes on/]]) {
    find().value = value;
    find().dispatchEvent(new win.Event("change", { bubbles: true }));
    assert.match(says(), text);
  }
});

test("the line under LocaLM's folder says which ComfyUI cannot be told, and stays right", async () => {
  const other = { folder: "E:\\other", plugins: ["image"], can_be_told: true };
  const server = { own: [{ ...OWN[0], can_be_told: false }, other] };
  const { win, find } = await ownComfyPage(server);
  const says = () => find().closest("[data-field-key]").querySelector(".setting-help").textContent;
  assert.match(says(), /are in your ComfyUI and stay there/, "the other choices keep their sentence");
  find().value = "localm";
  find().dispatchEvent(new win.Event("change", { bubbles: true }));
  assert.equal(says(), "LocaLM cannot tell the ComfyUI in D:\\comfy about its folder at the start, so it does not "
    + "find the files. With the link it finds them.");

  // A save elsewhere changes which one that is; the choice not saved yet stays picked.
  const save = async (own) => {
    server.own = own;
    const sub = win.document.querySelector('.media-subsection[data-plugin="image"]');
    const box = sub.querySelector('[data-key="delete_outputs"]');
    box.checked = !box.checked;
    sub.querySelector(".media-save").click();
    await ticks();
    assert.equal(find().value, "localm");
  };
  await save([{ ...OWN[0], can_be_told: true }, { ...other, can_be_told: false }]);
  assert.match(says(), /^LocaLM cannot tell the ComfyUI in E:\\other /);
  assert.doesNotMatch(says(), /D:\\comfy/);
  await save([{ ...OWN[0], can_be_told: true }, other]);
  assert.match(says(), /when LocaLM starts it/);
});

test("for a ComfyUI on another computer neither LocaLM's folder nor the link is said to help", async () => {
  const { win, find } = await ownComfyPage({ own: [{ ...OWN[0], can_be_told: false, elsewhere: true }], chosen: "localm" });
  const says = () => find().closest("[data-field-key]").querySelector(".setting-help").textContent;
  for (const value of ["localm", "link"]) {
    find().value = value;
    find().dispatchEvent(new win.Event("change", { bubbles: true }));
    assert.equal(says(), "The ComfyUI in D:\\comfy runs on another computer and does not find files in LocaLM's folder.");
  }
});

test("the line is right as soon as the page opens with LocaLM's folder chosen", async () => {
  const { find } = await ownComfyPage({ own: [{ ...OWN[0], can_be_told: false }], chosen: "localm" });
  assert.match(find().closest("[data-field-key]").querySelector(".setting-help").textContent,
    /^LocaLM cannot tell the ComfyUI in D:\\comfy /);
});

test("the setting is not there without an own ComfyUI in use, and comes and goes with it", async () => {
  const server = { own: [], managed: true };
  const { win, find } = await ownComfyPage(server);
  assert.equal(find(), null);
  const host = win.document.createElement("div");
  const again = async (own, managed) => {
    Object.assign(server, { own, managed });
    await win.renderManagedComfyPanel(host, {});
    await ticks();
  };
  await again(OWN, false);
  assert.ok(find(), "LocaLM's own ComfyUI was removed");
  await again([], true);
  assert.equal(find(), null, "LocaLM's own ComfyUI is in use again");
});

test("the setting follows a folder saved for one of the three", async () => {
  const server = { own: [] };
  const { win, find } = await ownComfyPage(server);
  server.own = [OWN[0], { folder: "E:\\other", plugins: ["image"] }];
  const sub = win.document.querySelector('.media-subsection[data-plugin="image"]');
  sub.querySelector('[data-key="delete_outputs"]').checked = true;
  sub.querySelector(".media-save").click();
  await ticks();
  assert.match(find().closest(".media-comfy-box").textContent, /Folder for Image: E:\\other/);
});

test("the settings search finds the setting in its box", async () => {
  const { win, find } = await ownComfyPage({ own: OWN });
  const search = win.document.getElementById("settings-filter");
  search.value = "comfy_downloads";
  search.dispatchEvent(new win.Event("input", { bubbles: true }));
  const row = find().closest("[data-field-key]");
  assert.ok(!row.classList.contains("filter-hidden") && !row.classList.contains("view-hidden"));
  assert.ok(row.closest(".settings-section").classList.contains("active"));
});

test("R14: in each media subsection the dropdown renders before the checkboxes", async () => {
  // The server field order: folders and text, then selects, then toggles.
  const ORDERED = { plugins: [{ plugin: "image", label: "Image", fields: [
    { key: "workdir", widget: "folder", label: "Folder", help: "", value: "", is_override: false },
    { key: "swap_policy", widget: "select", label: "Swap", help: "", value: "auto",
      is_override: false, options: ["auto", "always", "never"] },
    { key: "delete_outputs", widget: "toggle", label: "Remove", help: "", value: false, is_override: false },
    { key: "reload_after", widget: "toggle", label: "Reload", help: "", value: false, is_override: false },
  ] }] };
  const fetchImpl = async (url, opts = {}) => {
    if (url === "/v1/config/schema") return { ok: true, status: 200, json: async () => SCHEMA, text: async () => "" };
    if (url === "/v1/media/config" && (opts.method || "GET") === "GET")
      return { ok: true, status: 200, json: async () => ORDERED, text: async () => "" };
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await render(win);
  const imageSub = [...win.document.querySelectorAll(".media-subsection")]
    .find((s) => s.dataset.plugin === "image");
  const controls = [...imageSub.querySelectorAll(".settings-fields [data-key]")];
  const selIdx = controls.findIndex((c) => c.tagName === "SELECT");
  const firstToggle = controls.findIndex((c) => c.type === "checkbox");
  assert.ok(selIdx !== -1 && firstToggle !== -1, "both a dropdown and a checkbox render");
  assert.ok(selIdx < firstToggle, "the dropdown renders before any checkbox");
});
