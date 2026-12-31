// SPDX-License-Identifier: AGPL-3.0-or-later
// The Plugins page surfaces a plugin that is missing its pip extras and offers a
// host-side "Install dependencies" button that POSTs the install and streams
// progress over SSE. A remote client (403) is told to install on the host.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

function pluginsPayload() {
  return {
    auto_install_plugin_deps: true,
    plugins: [
      { name: "beta", label: "Beta", builtin: true, installed: true,
        enabled: true, active: true, protected: false, description: "needs pkgs",
        requires: [], missing_requires: [],
        requires_extras: ["fakeextra"], missing_deps: ["x>=1"] },
      { name: "gamma", label: "Gamma", builtin: true, installed: true,
        enabled: true, active: true, protected: false, description: "ready",
        requires: [], missing_requires: [], requires_extras: [], missing_deps: [] },
    ],
  };
}

function sseResp(frames) {
  const enc = new TextEncoder();
  let i = 0;
  return {
    ok: true, status: 200,
    body: { getReader: () => ({
      read: async () => (i < frames.length
        ? { done: false, value: enc.encode(frames[i++]) }
        : { done: true, value: undefined }),
    }) },
  };
}

function okEndFrames() {
  return [
    'data: {"type":"log","line":"resolving..."}\n\n',
    'data: {"type":"log","line":"installed x"}\n\n',
    'data: {"type":"end","ok":true,"installed":["x>=1"],"failed":[],"error":""}\n\n',
  ];
}

function makeFetch(calls, { local = true } = {}) {
  return async (url, _opts = {}) => {
    if (url === "/api/plugins") {
      return { ok: true, status: 200, json: async () => pluginsPayload(), text: async () => "" };
    }
    // The SSE progress stream (GET).
    if (typeof url === "string" && url.includes("/install-deps/events")) {
      calls.push(url);
      return sseResp(okEndFrames());
    }
    // Any plugin action POST (install/enable/install-deps/...): record it.
    if (typeof url === "string" && url.startsWith("/api/plugins/")) {
      calls.push(url);
      if (url.includes("/install-deps")) {
        if (!local) {
          return { ok: false, status: 403, json: async () => ({ detail: "host only" }), text: async () => "" };
        }
        return { ok: true, status: 200, text: async () => "",
                 json: async () => ({ status: "running", name: "beta", missing: ["x>=1"], lines: [] }) };
      }
      return { ok: true, status: 200, text: async () => "",
               json: async () => ({ status: "ok" }) };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [], commands: [] }) };
  };
}

async function renderCatalog(win) {
  runScript(win, "_catalogStaggerMs = 0; caps.networkBind ??= false; renderCatalogPlugins();");
  for (let i = 0; i < 20; i++) {
    await new Promise((r) => setTimeout(r, 0));
    const s = win.document.querySelector(".catalog-status");
    if (s && !/Loading/.test(s.textContent)) break;
  }
}

async function drain(n = 12) {
  for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0));
}

test("catalog flags missing pip extras and offers an Install dependencies button", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  await renderCatalog(win);
  const box = win.document.getElementById("catalog-table");
  assert.match(box.textContent, /needs Python packages: x>=1/, "names the missing package");
  assert.ok(box.querySelector('[data-depsfor="beta"]'), "beta has an Install dependencies button");
  assert.equal(box.querySelector('[data-depsfor="gamma"]'), null,
    "a plugin with no missing deps gets no button");
});

test("clicking Install dependencies POSTs the install and streams the events", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls) });
  await renderCatalog(win);
  const box = win.document.getElementById("catalog-table");
  box.querySelector('[data-depsfor="beta"]').click();
  await drain();
  assert.ok(calls.some((u) => u === "/api/plugins/beta/install-deps"), "started the install");
  assert.ok(calls.some((u) => u.includes("/install-deps/events")), "opened the progress stream");
});

test("a remote client (403) does not open the event stream", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { local: false }) });
  await renderCatalog(win);
  const box = win.document.getElementById("catalog-table");
  box.querySelector('[data-depsfor="beta"]').click();
  await drain();
  assert.ok(calls.some((u) => u === "/api/plugins/beta/install-deps"), "attempted the install");
  assert.equal(calls.some((u) => u.includes("/install-deps/events")), false,
    "no stream after a 403");
});

test("enabling a plugin auto-installs its deps when the setting is on", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls) });
  await renderCatalog(win);
  // Simulate the enable action completing, which should auto-kick the dep install.
  runScript(win, "pluginCatalogAction('enable', 'beta');");
  await drain(16);
  assert.ok(calls.some((u) => u === "/api/plugins/beta/enable"), "enabled the plugin");
  assert.ok(calls.some((u) => u === "/api/plugins/beta/install-deps"),
    "auto-started the dependency install");
});

test("a plugin with packages of its own says their size before anything is downloaded", async () => {
  const calls = [];
  const base = makeFetch(calls);
  const fetchImpl = async (url, opts) => {
    if (url !== "/api/plugins") return base(url, opts);
    const payload = pluginsPayload();
    payload.plugins[0].environment = { download: "4.7 GB", disk: "8.5 GB" };
    return { ok: true, status: 200, json: async () => payload, text: async () => "" };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  await renderCatalog(win);
  const click = async () => {
    win.document.getElementById("catalog-table").querySelector('[data-depsfor="beta"]').click();
    await drain();
  };
  const press = async (label) => {
    [...win.document.querySelectorAll("#modal button")].find((b) => b.textContent === label).click();
    await new Promise((r) => setTimeout(r, 300));
    await drain();
  };
  await click();
  assert.match(win.document.getElementById("modal").textContent, /4\.7 GB.*8\.5 GB/);
  await press("Cancel");
  assert.equal(calls.length, 0, "nothing is started after Cancel");
  await click();
  await press("Download");
  assert.ok(calls.includes("/api/plugins/beta/install-deps"), "Download starts the install");
});

/** The page of a server other devices can reach, seen by somebody with (*packages*) or without the right to install. */
async function shared({ packages = true, container = false, environment = null, extras = ["fakeextra"] } = {}) {
  const calls = [];
  const base = makeFetch(calls);
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts) => {
    if (url === "/api/capabilities") {
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ may: { packages }, network_bind: true, container, plugins: [] }) };
    }
    if (url !== "/api/plugins") return base(url, opts);
    const payload = pluginsPayload();
    Object.assign(payload.plugins[0], { environment, requires_extras: extras });
    return { ok: true, status: 200, json: async () => payload, text: async () => "" };
  } });
  runScript(win, "window.__caps = refreshPluginCommands();");
  await win.__caps;
  await renderCatalog(win);
  return { win, calls, button: () => win.document.querySelector('#catalog-table [data-depsfor="beta"]'),
    asked: () => (win.document.getElementById("modal").style.display === "none" ? "" : win.document.getElementById("modal").textContent),
    press: async (label) => {
      [...win.document.querySelectorAll("#modal button")].find((b) => b.textContent === label).click();
      await new Promise((r) => setTimeout(r, 300));
      await drain();
    } };
}

const installs = (calls) => calls.filter((u) => u.endsWith("/install-deps")).length;

test("while other devices can connect the page asks first, and names the packages and the computer", async () => {
  const p = await shared();
  p.button().click();
  await drain();
  assert.match(p.asked(), /Install packages for beta\?/);
  assert.match(p.asked(), /beta needs these Python packages: x>=1\. LocaLM downloads them and installs them on the computer it runs on\./);
  assert.doesNotMatch(p.asked(), /container/);
  assert.equal(installs(p.calls), 0, "nothing is sent before the answer");
  await p.press("Cancel");
  assert.equal(installs(p.calls), 0, "nor after Cancel");
  p.button().click();
  await drain();
  await p.press("Install");
  assert.equal(installs(p.calls), 1);
});

test("the button says that it installs only from the yes on, with each question", async () => {
  const environment = { download: "4.7 GB", disk: "8.5 GB" };
  for (const [label, networkBind, own] of [["Install", true, null], ["Install", true, environment], ["Download", false, environment]]) {
    const p = await shared({ environment: own });
    runScript(p.win, `caps.networkBind = ${networkBind};`);
    const button = p.button();
    const looks = () => [button.textContent, button.disabled];
    const before = ["Install dependencies", false];
    assert.deepEqual(looks(), before);
    button.click();
    await drain();
    assert.notEqual(p.asked(), "", label);
    assert.deepEqual(looks(), before, "while it asks");
    await p.press("Cancel");
    assert.deepEqual(looks(), before, "after Cancel");

    let during = null;
    const fetchNow = p.win.fetch;
    p.win.fetch = (url, opts) => {
      if (String(url).endsWith("/install-deps")) during = looks();
      return fetchNow(url, opts);
    };
    button.click();
    await drain();
    await p.press(label);
    assert.deepEqual(during, ["Installing…", true], "from the yes on");
    assert.equal(installs(p.calls), 1);
  }
});

test("as long as the page does not know who can connect, it asks", async () => {
  const p = await shared();
  runScript(p.win, "caps.networkBind = null;");
  p.button().click();
  await drain();
  assert.match(p.asked(), /Install packages for beta\?/);
  assert.equal(installs(p.calls), 0);
});

test("a plugin that is turned on asks too before its packages are installed by themselves", async () => {
  const p = await shared();
  runScript(p.win, "pluginCatalogAction('enable', 'beta');");
  await drain(16);
  assert.match(p.asked(), /Install packages for beta\?/);
  assert.equal(installs(p.calls), 0);
  await p.press("Install");
  assert.equal(installs(p.calls), 1);
});

test("without the right there is no button, and nothing starts or asks by itself", async () => {
  const p = await shared({ packages: false });
  assert.equal(p.button(), null);
  assert.match(p.win.document.getElementById("catalog-table").textContent, /needs Python packages: x>=1/);
  runScript(p.win, "pluginCatalogAction('enable', 'beta');");
  await drain(16);
  assert.equal(p.asked(), "");
  assert.equal(installs(p.calls), 0);
});

test("a download of the plugin's own is one question with its size, and a new container keeps it", async () => {
  const environment = { download: "4.7 GB", disk: "8.5 GB" };
  const own = await shared({ environment, extras: [], container: true });
  own.button().click();
  await drain();
  assert.match(own.asked(), /Install packages for beta\?.*4\.7 GB.*8\.5 GB/s);
  assert.doesNotMatch(own.asked(), /container/);
  await own.press("Install");
  assert.equal(installs(own.calls), 1, "asked once");

  const inside = await shared({ container: true });
  inside.button().click();
  await drain();
  assert.match(inside.asked(), /This LocaLM runs in a container\. A new container does not have the packages\./);
});
