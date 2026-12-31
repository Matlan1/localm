// SPDX-License-Identifier: AGPL-3.0-or-later
// The Models page "install packages" control: shown only on a row whose own
// code needs packages localm can add, it lists what would be installed and
// installs nothing unless the user agrees, then installs the plan it showed.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));

function sse(events) {
  const text = events.map((e) => "data: " + JSON.stringify(e) + "\n\n").join("");
  let sent = false;
  return {
    getReader() {
      return {
        read: async () => {
          if (sent) return { done: true };
          sent = true;
          return { done: false, value: new TextEncoder().encode(text) };
        },
      };
    },
  };
}

const PLAN = { plan_id: "p1", modules: ["timm"], packages: ["timm"],
               adds: [{ name: "timm", version: "1.0.30", source: "pypi.org" },
                      { name: "torchvision", version: "0.24.0", source: "pypi.org" }] };

function makeFetch(models, calls, { end = { type: "end", ok: true, installed: ["timm==1.0.30"],
                                            failed: [], error: "" } } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    calls.push({ u, body: opts.body ? JSON.parse(opts.body) : null });
    if (u === "/api/models/packages/plan") {
      return { ok: true, status: 200, json: async () => PLAN };
    }
    if (u === "/api/models/packages/install") {
      return { ok: true, status: 200, json: async () => ({ status: "running", lines: [] }) };
    }
    if (u === "/api/models/packages/install/events") {
      return { ok: true, status: 200,
               body: sse([{ type: "log", line: "Installing: timm 1.0.30" }, end]) };
    }
    if (u === "/api/models" || u.startsWith("/api/models?")) {
      return { ok: true, status: 200, json: async () => ({ models, active: null }) };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

const NEEDS = { name: "kimi", active: false, loaded: false, model_type: "llm", size_bytes: null,
                packages: { missing: ["timm"], addable: ["timm"], installable: true } };
const BLOCKED = { name: "blocked", active: false, loaded: false, model_type: "llm",
                  size_bytes: null,
                  packages: { missing: ["ebfm"], addable: [], installable: false } };
const PLAIN = { name: "plain", active: false, loaded: false, model_type: "llm", size_bytes: 1 };

function rowButton(window, model, label) {
  const row = [...window.document.querySelectorAll("#models-table tbody tr")]
    .find((tr) => tr.textContent.includes(model));
  return row && [...row.querySelectorAll("button")].find((b) => b.textContent === label);
}

function modalButton(window, label) {
  return [...window.document.querySelectorAll("#modal-body button")]
    .find((b) => b.textContent === label);
}

async function open(models, opts) {
  const calls = [];
  const toasts = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(models, calls, opts) });
  window.toast = (msg, isError) => toasts.push({ msg: String(msg), isError: !!isError });
  await window.refreshModelsPage();
  await settle();
  return { window, calls, toasts };
}

test("install packages: shown only where localm can add every missing package", async () => {
  const { window } = await open([NEEDS, BLOCKED, PLAIN]);
  assert.ok(rowButton(window, "kimi", "install packages"));
  assert.equal(rowButton(window, "blocked", "install packages"), undefined);
  assert.equal(rowButton(window, "plain", "install packages"), undefined);
});

test("install packages: cancelling the list installs nothing", async () => {
  const { window, calls } = await open([NEEDS]);
  const clicked = rowButton(window, "kimi", "install packages").onclick();
  await settle(10);
  assert.equal(rowButton(window, "kimi", "install packages")?.disabled, false, "the button is not busy while it asks");
  const body = window.document.getElementById("modal-body").textContent;
  assert.ok(body.includes("timm 1.0.30") && body.includes("torchvision 0.24.0"), body);
  assert.ok(body.includes("from pypi.org"), body);
  modalButton(window, "Cancel").onclick();
  await clicked;
  assert.deepEqual(calls.filter((c) => c.u.startsWith("/api/models/packages")).map((c) => c.u),
                   ["/api/models/packages/plan"]);
});

test("install packages: agreeing installs the plan shown and reports success", async () => {
  const { window, calls, toasts } = await open([NEEDS]);
  const clicked = rowButton(window, "kimi", "install packages").onclick();
  await settle(10);
  modalButton(window, "Install").onclick();
  await clicked;
  const install = calls.find((c) => c.u === "/api/models/packages/install");
  assert.deepEqual(install.body, { plan_id: "p1" });
  assert.deepEqual(calls.find((c) => c.u === "/api/models/packages/plan").body, { model: "kimi" });
  assert.ok(toasts.some((t) => !t.isError && t.msg.includes("'kimi' can now be loaded")),
            JSON.stringify(toasts));
});

test("install packages: a failed install is reported as an error with the reason", async () => {
  const { window, toasts } = await open([NEEDS], {
    end: { type: "end", ok: false, installed: [], failed: [], error: "uv could not install" } });
  const clicked = rowButton(window, "kimi", "install packages").onclick();
  await settle(10);
  modalButton(window, "Install").onclick();
  await clicked;
  assert.ok(toasts.some((t) => t.isError && t.msg.includes("uv could not install")),
            JSON.stringify(toasts));
});

test("install packages: only with the right, and while other devices can connect the list says where they go", async () => {
  const { window } = await open([NEEDS]);
  runScript(window, "setRights({ may: { packages: false } });");
  await window.refreshModelsPage();
  assert.equal(rowButton(window, "kimi", "install packages"), undefined);

  runScript(window, "setRights({ may: { packages: true } }); caps.networkBind = true; caps.container = true;");
  await window.refreshModelsPage();
  const clicked = rowButton(window, "kimi", "install packages").onclick();
  await settle(10);
  const body = window.document.getElementById("modal-body").textContent;
  modalButton(window, "Cancel").onclick();
  await clicked;
  assert.match(body, /LocaLM downloads them and installs them on the computer it runs on\. This LocaLM runs in a container\. A new container does not have the packages\./);
});

// The server's refusals as the page's list has them; tests/test_server_texts_are_swapped_whole.py holds it to the server.
const REFUSALS = JSON.parse(/export const REMEDIES = (\{[\s\S]*?\n\});/.exec(
  readFileSync(new URL("../localm/plugins/gui/static/app/remedies.js", import.meta.url), "utf-8").replace(/\r/g, ""))[1])
  .list.filter((entry) => entry.to === "remedy.noGrammar").flatMap((entry) => entry.says);
const NO_PACKAGE = REFUSALS.find((says) => says.startsWith("The package for grammars"));
const NO_GRAMMAR = REFUSALS.find((says) => says.startsWith("This model cannot constrain"));
const XGRAMMAR = { plan_id: "g1", modules: ["xgrammar"], packages: ["xgrammar"],
                   adds: [{ name: "xgrammar", version: "0.2.9", source: "pypi.org" }] };

/** A chat with a fixed format whose first request is refused for want of the package. */
async function refusedFormat({ rights = { may: { plugins: true, packages: true } }, end, detail = NO_PACKAGE, peers } = {}) {
  const calls = [];
  const packages = makeFetch([PLAIN], calls, end ? { end } : {});
  let asked = 0;
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/api/models/packages/plan") {
      await packages(url, opts);
      return { ok: true, status: 200, json: async () => XGRAMMAR };
    }
    if (String(url) !== "/v1/chat/completions") return packages(url, opts);
    calls.push({ u: String(url), body: JSON.parse(opts.body) });
    const headers = { get: () => null };
    if (!asked++) return { ok: false, status: 400, headers, json: async () => ({ detail }), text: async () => JSON.stringify({ detail }) };
    return { ok: true, status: 200, headers, body: sse([{ choices: [{ delta: { content: "yes" }, finish_reason: "stop" }] }]) };
  } });
  const doc = window.document;
  window.__rights = rights;
  window.__conv = { id: "c1", title: "t", messages: [{ role: "user", content: "yes or no?" }],
    params: { grammar: 'root ::= "yes" | "no"' } };
  window.__peers = peers;
  runScript(window, `setRights(window.__rights); modelCache.active = "plain"; modelCache.peer_routes = window.__peers; chat.conversations = [window.__conv]; chat.activeId = "c1";`);
  for (const id of ["p-speak", "p-memory", "p-web"]) doc.getElementById(id).checked = false;
  await window.runCompletion(window.__conv);
  return { window, doc, calls, conv: window.__conv, offer: doc.querySelector(".media-offer button"),
           sent: () => calls.filter((c) => c.u === "/v1/chat/completions") };
}

test("a fixed format the model cannot keep to: one button installs the package and the answer comes", async () => {
  const { window, doc, calls, conv, offer, sent } = await refusedFormat();
  assert.equal(offer?.textContent, "Install the package");
  assert.equal(doc.querySelector(".media-offer-why").textContent, "This model cannot keep to a grammar at the moment, so nothing was generated. "
    + "Choose a GGUF model: it needs nothing more for it. Or install the package xgrammar: with it, this model can keep to the format, too.");
  offer.click();
  await settle(10);
  const asks = doc.getElementById("modal").textContent;
  assert.match(asks, /'Fixed format for the reply'/);
  assert.match(asks, /a model in Hugging Face format needs xgrammar\./);
  assert.match(asks, /xgrammar 0\.2\.9/);
  modalButton(window, "Install").onclick();
  for (let i = 0; i < 50 && conv.messages.length < 2; i++) await settle(10);
  assert.deepEqual(calls.find((c) => c.u === "/api/models/packages/plan").body, { grammar: true });
  assert.deepEqual(calls.find((c) => c.u === "/api/models/packages/install").body, { plan_id: "g1" });
  assert.equal(sent().length, 2);
  assert.equal(sent()[1].body.grammar, 'root ::= "yes" | "no"');
  assert.equal(conv.messages.at(-1).content, "yes");
  assert.equal(doc.querySelector(".media-offer"), null);
});

test("a fixed format: cancelled or failed, nothing is sent again and the button stays", async () => {
  for (const [label, end] of [["Cancel"], ["Install", { type: "end", ok: false, installed: [], failed: [], error: "no space left" }]]) {
    const { window, doc, offer, sent } = await refusedFormat({ end });
    const clicked = offer.onclick();
    await settle(10);
    modalButton(window, label).onclick();
    await clicked;
    assert.equal(sent().length, 1, label);
    assert.equal(doc.querySelector(".media-offer button").textContent, "Install the package");
    assert.equal(doc.querySelector(".media-offer button").disabled, false);
  }
});

test("a fixed format: who went on meanwhile gets no second answer, but reads that it is installed", async () => {
  for (const meanwhile of ['chat.conversations[0].messages.push({ role: "user", content: "and now?" }); renderChat();',
    "chat.busy = true;", 'chat.conversations.push({ id: "c2", title: "u", messages: [] }); chat.activeId = "c2"; renderChat();']) {
    const { window, doc, offer, sent } = await refusedFormat();
    const clicked = offer.onclick();
    await settle(10);
    runScript(window, meanwhile);
    modalButton(window, "Install").onclick();
    await clicked;
    assert.equal(sent().length, 1, meanwhile);
    assert.match(doc.getElementById("toast").textContent, /^xgrammar is installed\.$/, meanwhile);
  }
});

test("a fixed format: the button is there again after another chat was open, and the answer comes", async () => {
  const { window, doc, offer, conv, sent } = await refusedFormat();
  runScript(window, 'chat.conversations.push({ id: "c2", title: "u", messages: [] }); chat.activeId = "c2"; renderChat();');
  assert.equal(doc.querySelector(".media-offer"), null);
  runScript(window, 'chat.activeId = "c1"; renderChat();');
  assert.equal(doc.querySelector(".media-offer button"), offer);
  const clicked = offer.onclick();
  await settle(10);
  modalButton(window, "Install").onclick();
  await clicked;
  for (let i = 0; i < 50 && conv.messages.length < 2; i++) await settle(10);
  assert.equal(sent().length, 2);
  assert.equal(conv.messages.at(-1).content, "yes");
  assert.equal(doc.querySelector(".media-offer"), null);
});

test("a fixed format: no button without the right, for another refusal, or for a model of another LocaLM", async () => {
  for (const how of [{ rights: { may: { plugins: true, packages: false } } },
    { detail: "the grammar could not be parsed" }, { detail: NO_GRAMMAR }, { peers: { plain: { instance_id: "x" } } }]) {
    assert.equal((await refusedFormat(how)).offer, null, JSON.stringify(how));
  }
});
