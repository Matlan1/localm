// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const HELP_NOT_SAVED = /The explanations changed on this page, but the choice could not be saved\./;
const CSS = readFileSync(new URL("../localm/plugins/gui/static/style.css", import.meta.url), "utf-8");

// The Basic | Advanced | Custom views of the Settings page, driven through the real
// buttons of index.html.

const F = (key, group, extra = {}) => ({
  key, widget: "text", label: key.replace(/_/g, " "), help: `Help of ${key}.`,
  group, owner: "core", default: "", ...extra,
});

function fields(view, custom, help = "full") {
  const list = [
    F("binary_dir", "Engine"),
    F("n_ctx", "Engine", { widget: "number", default: 4096 }),
    F("idle_unload_seconds", "Engine", { widget: "number", default: 0 }),
    F("temperature", "Chat", { widget: "number", default: 0.8 }),
    F("chat_system_prompt", "Chat"),
    F("port", "Server", { widget: "number", default: 8642 }),
    F("bind_host", "Server"),
    F("net_mode", "Network", { widget: "select", options: ["off", "ask"], default: "ask" }),
    F("mode", "Privacy", { widget: "select", options: ["privacy", "full"], default: "privacy" }),
    F("update_allow_prerelease", "Updates", { widget: "toggle", default: false }),
    F("voice_stt_language", "Voice"),
    F("memory_enabled", "Privacy", { widget: "toggle", default: true }),
    F("comfy_target", "Media", { widget: "select", options: ["own", "user"], default: "own" }),
  ];
  if (view !== undefined) {
    list.push(F("settings_view", "General", { widget: "hidden", default: view }));
    list.push(F("settings_custom", "General", { widget: "hidden", default: custom || [] }));
    list.push(F("settings_help", "General", { widget: "hidden", default: help }));
  }
  return list;
}

const MEDIA = { plugins: ["image", "music"].map((plugin) => ({
  plugin, label: plugin,
  fields: ["native_steps", "native_cfg"].map((key) => (
    { key, widget: "text", label: key, help: "", value: "", is_override: false })),
})) };

let PATCHES = [];

function makeFetch(page) {
  const { plugins, patchStatus = 200, schemaGate } = page;
  const json = (data, status = 200) => ({
    ok: status < 400, status, statusText: String(status), json: async () => data, text: async () => "",
  });
  return async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/v1/config/schema") {
      const answer = json({ fields: fields(page.view, page.custom, page.help) });
      if (schemaGate) await schemaGate.wait;
      return answer;
    }
    if (url === "/v1/config" && method === "PATCH") {
      const sent = JSON.parse(opts.body);
      PATCHES.push(sent);
      if (patchStatus < 400 && "settings_view" in sent) {
        page.view = sent.settings_view;
        page.custom = sent.settings_custom;
      }
      if (patchStatus < 400 && "settings_help" in sent) page.help = sent.settings_help;
      return json({}, patchStatus);
    }
    if (url === "/v1/media/config") return json(MEDIA);
    if (url.startsWith("/v1/media/config/")) return json({ fields: MEDIA.plugins[0].fields });
    if (url === "/v1/keys") return json({ keys: [], is_owner: page.isOwner !== false, presets: [] });
    if (url === "/api/comfy/managed-status") return json({ installed: false, state: "absent" });
    if (url === "/api/capabilities") {
      return json({ plugins: plugins || [], core: null, fs_access: "host", update_available: true });
    }
    return json({ models: [], active: "", conversations: [], plugins: [] });
  };
}

/** The cards of the page a person sees: active ones that are offered to this user. */
const cards = (doc) => [...doc.querySelectorAll("#settings-content .settings-section.active")]
  .filter((n) => !n.hidden && !n.classList.contains("sec-hidden"));

async function drain(times = 12) {
  for (let i = 0; i < times; i++) await new Promise((r) => setTimeout(r, 0));
}

async function setup(opts = {}) {
  PATCHES = [];
  const { window: win } = loadAppWithPages({
    fetchImpl: makeFetch(opts), seedLocalStorage: opts.seedLocalStorage });
  await drain();
  runScript(win, "refreshSettingsPage();");
  await drain(30);
  const doc = win.document;
  const $ = (id) => doc.getElementById(id);
  const item = (name) => doc.querySelector(`[data-view-item="${name}"]`);
  // Shown: neither it nor anything around it is hidden, and its section is on.
  const shown = (name) => {
    const node = item(name);
    assert.ok(node, `${name} is on the page`);
    for (let n = node; n && n.id !== "settings-content"; n = n.parentElement) {
      if (n.hidden || n.classList.contains("view-hidden") || n.classList.contains("filter-hidden")
          || n.classList.contains("sec-hidden")) return false;
    }
    return node.closest(".settings-section").classList.contains("active");
  };
  const press = (view) => $("settings-views").querySelector(`[data-view="${view}"]`).click();
  const group = (id) => {
    const link = $("settings-nav").querySelector(`[data-target="${id}"]`);
    assert.ok(link, `the row has ${id}`);
    link.click();
  };
  const groups = () => [...$("settings-nav").children].map((b) => b.dataset.target);
  const search = (q) => {
    $("settings-filter").value = q;
    $("settings-filter").dispatchEvent(new win.Event("input", { bubbles: true }));
  };
  const edit = (key, value) => {
    const input = doc.querySelector(`[data-field-key="${key}"] [data-key]`);
    input.value = value;
    input.dispatchEvent(new win.Event("input", { bubbles: true }));
    return input;
  };
  const explain = (length) => {
    $("settings-help").value = length;
    $("settings-help").dispatchEvent(new win.Event("change", { bubbles: true }));
  };
  return { win, doc, $, item, shown, press, group, groups, search, edit, explain };
}

test("every setting of the page has a name of its own", async () => {
  const { doc } = await setup({ view: "advanced" });

  const unnamed = [...doc.querySelectorAll("#settings-content [data-field-key]")]
    .filter((n) => !n.closest("[data-view-item]")).map((n) => n.dataset.fieldKey);
  assert.deepEqual(unnamed, []);
  const names = [...doc.querySelectorAll("[data-view-item]")].map((n) => n.dataset.viewItem);
  assert.deepEqual(names.filter((n, i) => names.indexOf(n) !== i), [], "no name twice");
  assert.deepEqual(names.filter((n) => !/^[a-z]:.{1,200}$/.test(n)), [],
    "every name is one the server accepts");
  const nested = [...doc.querySelectorAll("[data-view-item] [data-view-item]")];
  assert.deepEqual(nested.map((n) => n.dataset.viewItem), [], "no item inside another");
});

test("every card of index.html is an item, holds items, or is a notice", async () => {
  const { doc } = await setup({ view: "advanced" });

  const loose = [...doc.querySelectorAll("#settings-content > .settings-section")]
    .filter((s) => !s.dataset.viewItem && !s.querySelector("[data-view-item]")).map((s) => s.id);
  assert.deepEqual(loose, ["owner-key-downgrade-warning"]);
});

test("Basic shows its settings, keeps the others back and says how many", async () => {
  const { shown, group, groups, $ } = await setup({ view: "basic" });

  assert.ok(shown("s:idle") && !shown("f:idle_unload_seconds"));
  assert.ok(shown("s:style") && !shown("f:temperature"));
  assert.equal(shown("f:n_ctx"), false);
  assert.equal(shown("r:perf-load"), false, "a card without a Basic setting is gone");
  assert.equal(groups().includes("media"), false, "a section with nothing in it is not offered");
  assert.equal($("settings-view-foot").hidden, false);
  assert.match($("settings-view-foot").textContent, /^\d+ more settings here in Advanced/);

  group("system");
  assert.ok(shown("r:theme") && shown("r:language"));
  assert.equal(shown("r:logo-style"), false);
  assert.ok(shown("c:app-update"));
  assert.equal(shown("f:update_allow_prerelease"), false, "a part of a shown card stays back");
});

test("the number of further settings is the number that Advanced adds", async () => {
  const { doc, shown, press, $ } = await setup({ view: "basic" });

  const inModel = () => [...doc.querySelectorAll('[data-group="model"] [data-view-item], [data-group="model"][data-view-item]')]
    .filter((n) => shown(n.dataset.viewItem)).length;
  const before = inModel();
  const said = Number(/\d+/.exec($("settings-view-foot").textContent)[0]);
  press("advanced");
  assert.ok(said > 0);
  assert.equal(inModel() - before, said);
  assert.equal($("settings-view-foot").hidden, true);
});

test("dictation and memory are in Basic only while their plugin is active", async () => {
  const off = await setup({ view: "basic" });
  assert.ok(off.item("f:memory_enabled").classList.contains("view-hidden"));
  assert.ok(off.item("f:voice_stt_language").classList.contains("view-hidden"));

  const on = await setup({ view: "basic",
    plugins: ["voice", "memory"].map((name) => ({ name, active: true, installed: true, enabled: true })) });
  on.group("privacy");
  assert.ok(on.shown("f:memory_enabled"));
  on.group("plugins");
  assert.ok(on.shown("f:voice_stt_language"));
  assert.equal(on.doc.querySelector(".voice-model-setup-box").classList.contains("view-hidden"), false,
    "its model download comes with it");
});

test("a page without a stored view shows everything", async () => {
  const { shown, $ } = await setup({});

  assert.ok(shown("f:n_ctx") && shown("f:binary_dir"));
  assert.equal($("settings-views").querySelector('[aria-pressed="true"]').dataset.view, "advanced");
});

test("switching the view stores it on the server and changes no setting", async () => {
  const { press, shown } = await setup({ view: "basic" });

  press("advanced");
  await drain();
  assert.ok(shown("f:n_ctx"));
  assert.deepEqual(PATCHES, [{ settings_view: "advanced", settings_custom: [] }]);
});

test("a view that could not be saved is said, and stays on the page", async () => {
  const { press, shown, $, explain } = await setup({ view: "basic", patchStatus: 500 });

  press("advanced");
  await drain();
  assert.ok(shown("f:n_ctx"));
  assert.match($("toast").textContent, /The view changed on this page, but it could not be saved/);
  explain("off");
  await drain();
  assert.match($("toast").textContent, HELP_NOT_SAVED);
  assert.equal($("settings-help").value, "off");
});

test("a caller who may not store it keeps the view in this browser", async () => {
  const first = await setup({});
  first.press("basic");
  first.explain("short");
  await drain();
  assert.deepEqual(PATCHES, []);
  const kept = first.win.localStorage.getItem("localm.settingsView");

  const again = await setup({ seedLocalStorage: { "localm.settingsView": kept } });
  assert.equal(again.shown("f:n_ctx"), false);
  assert.ok(again.shown("s:style"));
  assert.equal(again.$("settings-help").value, "short");
});

test("a search finds every setting in every view and marks what is outside it", async () => {
  for (const view of ["basic", "advanced", "custom"]) {
    const { doc, shown, search, item } = await setup({ view, custom: ["f:mode"] });
    const all = [...doc.querySelectorAll("#settings-content [data-field-key]")]
      .filter((n) => n.dataset.viewItem && !n.dataset.simpleFor);
    // A setting is found as itself, or as its simple form where the view has that.
    const form = (key) => view === "basic"
      && doc.querySelector(`[data-simple-for~="${key}"]:not(.filter-hidden)`);
    for (const node of all) {
      const name = node.dataset.viewItem;
      for (const q of [node.dataset.fieldKey, node.querySelector("label").textContent,
        (node.querySelector(".sub") || {}).textContent]) {
        if (!q) continue;
        search(q);
        assert.ok(shown(name) !== !!form(node.dataset.fieldKey), `${view}: "${q}" finds ${name} once`);
      }
    }
    search("n_ctx");
    assert.equal(item("f:n_ctx").classList.contains("view-outside"), view !== "advanced");
    search("");
    assert.equal(shown("f:n_ctx"), view === "advanced", `${view} is back after the search`);
  }
});

test("a link shows its target in every view and leaves the stored view alone", async () => {
  for (const view of ["basic", "custom"]) {
    const { win, shown, item, group } = await setup({ view, custom: ["f:mode"] });

    win.gotoSetting("n_ctx");
    assert.ok(shown("f:n_ctx"), `${view}: the setting shows`);
    assert.equal(shown("f:binary_dir"), false, "and only that one");
    assert.ok(item("f:n_ctx").classList.contains("view-outside"));
    runScript(win, "buildSettingsNav();");
    assert.ok(shown("f:n_ctx"), "it survives a late redraw");

    for (const sec of ["sec-updates", "sec-recent-errors", "sec-bugreport", "keys-card"]) {
      win.gotoSettingsSection(sec);
      assert.ok(win.document.getElementById(sec).classList.contains("active"), `${view}: ${sec}`);
    }
    win.gotoSettingsSection("sec-updates");
    assert.ok(shown("c:runtime"), "a link to a card shows all of it");
    assert.deepEqual(PATCHES, []);

    group("privacy");
    assert.equal(shown("c:runtime"), false, "picking a section ends it");
  }
});

test("a link to a setting inside a card shows the card", async () => {
  const { win, shown, item } = await setup({ view: "basic" });
  const row = win.document.createElement("div");
  row.dataset.fieldKey = "inside";
  item("c:comfy").appendChild(row);

  win.gotoSetting("inside");
  assert.ok(shown("c:comfy"));
});

test("an unsaved edit stays visible in every view until it is saved", async () => {
  const { win, press, shown, edit, item } = await setup({ view: "advanced" });

  edit("n_ctx", "8192");
  press("basic");
  assert.ok(shown("f:n_ctx"), "the edited setting stays");
  assert.ok(item("f:n_ctx").classList.contains("view-outside"));
  assert.equal(shown("f:binary_dir"), false);

  await drain();
  PATCHES = [];
  item("f:n_ctx").closest(".settings-section").querySelector(".settings-section-save").click();
  await drain(30);
  assert.deepEqual(PATCHES, [{ n_ctx: 8192 }]);
  runScript(win, "buildSettingsNav();");
  assert.equal(shown("f:n_ctx"), false, "once saved it follows the view again");
});

test("Custom without a tick says what to do and can start from Basic", async () => {
  const { win, press, shown, $, doc } = await setup({ view: "basic" });

  press("custom");
  assert.match($("settings-view-note").textContent, /Nothing chosen yet/);
  assert.equal(shown("s:style"), false);
  assert.equal(cards(doc).length, 0,
    "no card is left without its settings");
  assert.equal($("settings-view-foot").hidden, true);
  $("settings-view-note").querySelector("button").click();
  assert.equal(doc.activeElement.dataset.view, "custom", "the keyboard focus is not lost");
  await drain();
  assert.ok(shown("s:style") && shown("f:net_mode") && shown("r:theme"));
  const last = PATCHES[PATCHES.length - 1];
  assert.equal(last.settings_view, "custom");
  runScript(win, "window.__basic = [...SETTINGS_BASIC];");
  assert.ok(win.__basic.includes("s:style"));
  assert.deepEqual([...last.settings_custom].sort(), [...win.__basic].sort());
});

test("Edit shows every setting with a tick box, locked, and Done stores the ticks", async () => {
  const { press, shown, item, group, $, win } = await setup({ view: "custom", custom: ["f:mode"] });

  $("settings-view-edit").click();
  assert.ok(shown("f:n_ctx") && shown("f:binary_dir"));
  const tick = item("f:n_ctx").querySelector(":scope > .view-tick");
  assert.equal(tick.checked, false);
  assert.equal(tick.getAttribute("aria-label"), "Show Context window (initial) in Custom");
  const input = item("f:n_ctx").querySelector("[data-key]");
  assert.ok(input.closest("[inert]"), "the setting is locked");

  item("f:n_ctx").click();
  assert.equal(tick.checked, true, "a click anywhere on it ticks it");
  tick.click();
  assert.equal(tick.checked, false, "the box itself works too");
  tick.click();
  assert.match($("settings-view-note").textContent, /2 ticked/);

  group("server");
  item("c:sec-server").querySelector(":scope > .view-tick").click();
  $("settings-view-edit").click();
  await drain();
  assert.deepEqual(PATCHES[PATCHES.length - 1],
    { settings_view: "custom", settings_custom: ["f:mode", "f:n_ctx", "c:sec-server"] });
  assert.ok(shown("f:mode") && shown("f:n_ctx") && shown("c:sec-server"));
  assert.equal(shown("f:binary_dir"), false);
  assert.equal(win.document.querySelectorAll(".view-tick, [data-view-inert], [inert]").length, 0);
  press("basic");
  assert.equal($("settings-view-edit").hidden, true);
});

test("Custom puts its sections on one page in the order of the row", async () => {
  const { doc, groups, $, win } = await setup({ view: "custom",
    custom: ["r:language", "f:n_ctx", "r:perf-pinned-models", "f:net_mode", "m:image:native_steps"] });

  const seen = cards(doc);
  const order = [...doc.querySelectorAll("#settings-content .settings-view-group, #settings-content .settings-section")]
    .filter((n) => n.classList.contains("settings-view-group") || seen.includes(n))
    .map((n) => n.classList.contains("settings-view-group") ? n.dataset.group.toUpperCase() : n.dataset.group);
  assert.deepEqual(order,
    ["MODEL", "model", "model", "SERVER", "server", "MEDIA", "media", "SYSTEM", "system"]);
  assert.deepEqual(groups(), ["model", "server", "media", "system"]);
  const boxes = [...doc.querySelectorAll(".media-subsection")];
  assert.deepEqual(boxes.map((b) => b.classList.contains("view-hidden")), [false, true]);

  // A redraw empties the form: the cards that belong to index.html must survive it.
  runScript(win, "refreshSettingsPage();");
  await drain(30);
  assert.ok($("sec-appearance") && $("sec-performance") && $("sec-logs"));
  assert.deepEqual(cards(doc).map((n) => n.dataset.group), ["model", "model", "server", "media", "system"]);
});

test("a page that could not be loaded keeps the cards of index.html", async () => {
  const { win, $ } = await setup({ view: "custom", custom: ["r:language"] });
  win.fetch = async () => ({ ok: false, status: 503, statusText: "down", json: async () => ({}), text: async () => "" });
  runScript(win, "refreshSettingsPage();");
  await drain(30);
  assert.ok($("sec-appearance") && $("sec-logs"));
});

test("saving one media box keeps the view", async () => {
  const { doc, shown, item } = await setup({ view: "custom", custom: ["m:image:native_steps"] });
  const input = item("m:image:native_steps").querySelector("[data-key]");
  input.value = "12";
  input.dispatchEvent(new doc.defaultView.Event("input", { bubbles: true }));
  item("m:image:native_steps").closest(".media-subsection").querySelector(".media-save").click();
  await drain(30);
  assert.ok(shown("m:image:native_steps"));
  assert.equal(shown("m:image:native_cfg"), false, "the box is drawn again in the view");
  assert.equal(shown("m:music:native_steps"), false);
});

test("the warning about the owner key shows in every view", async () => {
  const { win, doc, $ } = await setup({ view: "basic" });
  $("owner-key-downgrade-warning").hidden = false;
  runScript(win, "buildSettingsNav();");
  doc.querySelector('#settings-nav [data-target="security"]').click();
  assert.ok($("owner-key-downgrade-warning").classList.contains("active"));
});

test("the theme row and the sidebar button change the same theme", async () => {
  const { doc, $, win } = await setup({ view: "basic" });
  const row = $("theme-select");
  assert.equal(row.value, doc.documentElement.dataset.theme);
  row.value = "light";
  row.dispatchEvent(new win.Event("change", { bubbles: true }));
  assert.equal(doc.documentElement.dataset.theme, "light");
  $("theme-toggle").click();
  assert.equal(row.value, "dark");
});

test("a part offered after the page was drawn shows in the view it belongs to", async () => {
  const { shown, $, groups } = await setup({ view: "custom", custom: ["c:app-update"] });
  $("app-update-block").hidden = true;
  await drain();
  assert.equal(groups().includes("system"), false, "nothing to show: no section");

  $("app-parts-block").hidden = false;
  await drain();
  assert.ok(groups().includes("system"));
  assert.ok($("sec-updates").classList.contains("active"));
  $("app-update-block").hidden = false;
  await drain();
  assert.ok(shown("c:app-update"));
});

// jsdom applies the display rules of a style sheet that is in the document.
function withStyles(doc) {
  const style = doc.createElement("style");
  style.textContent = CSS.split("}").map((r) => r + "}")
    .filter((r) => r.includes("setting-") && !r.includes("@media")).join("\n");
  doc.head.appendChild(style);
  return (node) => doc.defaultView.getComputedStyle(node).display !== "none";
}

test("explanations show in full, as one line, or not at all", async () => {
  const { doc, item, $, explain } = await setup({ view: "advanced", help: "short" });
  const visible = withStyles(doc);
  const full = item("f:temperature").querySelector(".setting-help");
  const short = item("f:temperature").querySelector(".setting-short");
  const look = () => [visible(full), visible(short)];
  assert.equal(full.textContent, "Randomness of replies. Lower is more focused; higher is more varied and creative.");
  assert.equal(short.querySelector(".setting-short-text").textContent, "Lower is more focused, higher is more creative.");
  assert.equal($("settings-help").value, "short");
  assert.deepEqual(look(), [false, true]);

  const more = short.querySelector("button");
  more.click();
  assert.deepEqual(look(), [true, true]);
  assert.equal(visible(short.querySelector(".setting-short-text")), false, "the full text replaces the short one");
  assert.equal(more.textContent, "Less");
  assert.equal(more.getAttribute("aria-expanded"), "true");
  more.click();
  assert.deepEqual(look(), [false, true]);

  explain("off");
  assert.deepEqual(look(), [false, false]);
  await drain();
  explain("full");
  assert.deepEqual(look(), [true, false]);
  await drain();
  assert.deepEqual(PATCHES, [{ settings_help: "off" }, { settings_help: "full" }]);
});

test("the search finds a setting by its full text at every length", async () => {
  for (const help of ["off", "short", "full"]) {
    const { shown, search, item } = await setup({ view: "basic", help });
    search("randomness of replies");
    assert.ok(shown("f:temperature"), help);
    search("remembers at first");
    assert.ok(shown("f:n_ctx"), `${help}: the short text counts too`);
    item("f:temperature").querySelector(".setting-help-more").click();
    search("less");
    assert.equal(shown("f:temperature"), false, "the button is not part of the text");
    item("f:n_ctx").querySelector(".setting-help").hidden = true;
    search("remembers at first");
    assert.equal(shown("f:n_ctx"), false, "nor is the short form of a withdrawn text");
  }
});

test("a text without a short form shows in full at Short", async () => {
  const { doc, item } = await setup({ view: "advanced", help: "short" });
  const visible = withStyles(doc);
  const node = item("m:image:native_steps");
  const row = node.ownerDocument.createElement("div");
  doc.defaultView.__row = row;
  runScript(doc.defaultView, "{ const f = el('div', 'sub', 'From a plugin.'); window.__none = shortHelpFor(f, ''); window.__row.append(f); }");
  node.append(row);
  assert.equal(doc.defaultView.__none, null);
  assert.ok(visible(row.firstChild));
});

test("More opens a text while editing without ticking the setting", async () => {
  const { item, $ } = await setup({ view: "custom", custom: ["f:mode"], help: "short" });
  $("settings-view-edit").click();
  const more = item("f:temperature").querySelector(".setting-help-more");
  assert.equal(more.closest("[inert]"), null);
  more.click();
  assert.equal(item("f:temperature").querySelector(":scope > .view-tick").checked, false);
  assert.equal(more.getAttribute("aria-expanded"), "true");
  const nested = item("c:sec-server").appendChild(document_(item).createElement("div"));
  nested.innerHTML = '<button id="inner">x</button><div class="sub setting-short"><button class="setting-help-more">More</button></div>';
  $("settings-view-edit").click();
  $("settings-view-edit").click();
  assert.ok(nested.querySelector("#inner").hasAttribute("inert"), "a control beside a nested text is locked");
  assert.equal(nested.querySelector(".setting-help-more").closest("[inert]"), null);
});

const document_ = (item) => item("f:mode").ownerDocument;

test("the texts on cards follow the length too, and what is about to be sent always shows", async () => {
  const { doc, $, explain } = await setup({ view: "advanced", help: "off" });
  const visible = withStyles(doc);
  const text = (key) => doc.querySelector(`#view-settings .sub[data-i18n="${key}"]`);
  assert.equal(visible(text("settings.changelog.help")), false);
  for (const id of ["bug-review-help", "bug-review-chars"]) {
    assert.equal($(id).classList.contains("setting-help"), false, `${id} is never shortened or hidden`);
  }
  for (const key of ["settings.bug.attach.warning", "settings.bug.sendAnywayHelp"]) {
    assert.ok(text(key), key);
    assert.equal(text(key).classList.contains("setting-help"), false, `${key} is never shortened or hidden`);
  }
  const built = $("settings-sec-media").querySelector(":scope > .setting-help");
  assert.equal(visible(built), false);

  explain("short");
  const short = text("settings.changelog.help").nextElementSibling;
  assert.ok(visible(short));
  assert.equal(short.querySelector(".setting-short-text").textContent, "What changed in each version.");
  assert.equal(short.querySelector("[data-i18n]").dataset.i18n, "settings.changelog.help.short",
    "a language change repaints it");
  assert.ok(visible(built.nextElementSibling));
});

test("the text about the rights of a key opens beside the note for the owner", async () => {
  const { doc, $ } = await setup({ view: "advanced", help: "short", isOwner: false });
  const visible = withStyles(doc);
  assert.ok($("key-owner-note"), "the note shows for a caller who is not the owner");
  assert.equal(visible($("key-scope-note")), false);
  $("key-scope-note-short").querySelector("button").click();
  assert.ok(visible($("key-scope-note")));
  assert.equal(visible($("key-scope-note-short").querySelector(".setting-short-text")), false);
});

test("the short form of a text beside a setting follows that setting", async () => {
  const other = await setup({ view: "custom", custom: ["f:n_ctx", "c:sec-server"], help: "short" });
  const short = other.$("perf-reload-help").nextElementSibling;
  assert.ok(short.classList.contains("setting-short"));
  assert.ok(short.classList.contains("view-hidden"));

  const { win, item, $ } = await setup({ view: "custom", custom: ["r:perf-main-gpu"], help: "short" });
  assert.ok(item("r:perf-main-gpu").hidden, "not offered with one graphics card");
  $("perf-reload-help").hidden = true;
  runScript(win, "buildSettingsNav();");
  assert.equal($("sec-performance").classList.contains("active"), false, "no card with nothing but a short text");
});

test("the short form of a text that is not offered is hidden and not found", async () => {
  const { doc, $, search } = await setup({ view: "advanced", help: "short" });
  const visible = withStyles(doc);
  const full = $("perf-reload-help");
  full.hidden = true;
  assert.equal(visible(full.nextElementSibling), false);
  search("loads the running model again with the saved values");
  assert.equal($("sec-performance").classList.contains("active"), false);
});

test("an answer asked for before a choice does not undo it", async () => {
  const schemaGate = {};
  const { win, press, $, doc } = await setup({ view: "basic", schemaGate });
  let open;
  schemaGate.wait = new Promise((r) => { open = r; });
  runScript(win, "refreshSettingsPage();");
  await drain();
  press("custom");
  $("settings-view-edit").click();
  await drain(30);
  open();
  await drain(30);
  assert.equal($("settings-views").querySelector('[aria-pressed="true"]').dataset.view, "custom");
  assert.equal($("settings-view-edit").textContent, "Done");
  assert.ok(doc.querySelectorAll(".view-tick").length > 0);
});

test("the view can be chosen only once the stored one is known", async () => {
  const schemaGate = {};
  let open;
  schemaGate.wait = new Promise((r) => { open = r; });
  const { press, shown, $ } = await setup({ view: "custom", custom: ["f:mode"], schemaGate });
  assert.ok($("settings-help").disabled, "nor can the length of the explanations");
  press("basic");
  await drain();
  open();
  await drain(30);
  assert.equal($("settings-help").disabled, false);
  assert.deepEqual(PATCHES, [], "the stored ticks were not overwritten");
  assert.equal($("settings-views").querySelector('[data-view="custom"]').getAttribute("aria-pressed"), "true",
    "the stored view is in force");
  assert.ok(shown("f:mode"));
  press("basic");
  await drain();
  assert.deepEqual(PATCHES, [{ settings_view: "basic", settings_custom: ["f:mode"] }]);
});

test("a view changed elsewhere ends the editing on this page", async () => {
  const opts = { view: "custom", custom: ["f:mode"] };
  const { win, $, doc } = await setup(opts);
  $("settings-view-edit").click();
  assert.ok(doc.querySelectorAll(".view-tick").length > 0);
  opts.view = "basic";
  runScript(win, "refreshSettingsPage();");
  await drain(30);
  assert.equal(doc.querySelectorAll(".view-tick").length, 0);
});
