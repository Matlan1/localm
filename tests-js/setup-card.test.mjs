// SPDX-License-Identifier: AGPL-3.0-or-later
// The setup for another graphics card on the page (app/setup-card.js): one card above the
// failed loads in Chat and Models, a line in Settings and the words of an answer that failed
// for it, all from GET /api/setup-card.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages } from "./harness.mjs";

const NEEDED = { made_for: "an NVIDIA card", effect: "runs on the processor", torch_for: "",
  parts: [{ part: "runtime", gb: 0.6, backend: "amd-rocm" }, { part: "pytorch", gb: 2 }],
  back_to_automatic: ["main_gpu_index"] };
const state = (extra) => ({ owner: true, judged: true, card: "RX 9070 XT", later: false,
  needed: NEEDED, running: null, ready: [], exchanging: false,
  ends: { replies: 0, coder: 0, jobs: 0 }, last: null, ...extra });

/** The page with the server's answer *s*; `.s` changes it, `.posts` has what was sent. */
async function page(s, posted = { status: "started" }) {
  const out = { s, posts: [], answer: posted, ok: true };
  const reply = (body, ok = true) => ({ ok, status: ok ? 200 : 503, statusText: "",
    json: async () => body, text: async () => JSON.stringify(body), headers: new Map() });
  out.w = loadAppWithPages({ fetchImpl: async (url, init) => {
    if (String(url) !== "/api/setup-card") return reply({ notices: [] });
    if (init?.method !== "POST") return reply(out.s);
    out.posts.push(JSON.parse(init.body));
    out.onPost?.();
    return reply(out.answer, out.ok);
  } }).window;
  await out.w.pollSetupCard();
  out.box = (id = "chat-load-notice") => out.w.document.getElementById(id);
  out.press = async (label, box = out.box()) => {
    [...box.querySelectorAll("button")].find((b) => b.textContent === label).click();
    for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 1));
  };
  return out;
}
const buttons = (box) => [...box.querySelectorAll("button")].map((b) => b.textContent);

test("a card that is not used: why, what the setup costs, and one button", async () => {
  const p = await page(state());
  for (const id of ["chat-load-notice", "models-load-notice"]) {
    const text = p.box(id).textContent;
    assert.equal(p.box(id).hidden, false);
    assert.match(text, /Your RX 9070 XT is not used/);
    assert.match(text, /LocaLM was set up for an NVIDIA card\. Models run on the processor, which is much slower\./);
    assert.match(text, /the runtime for models \(about 0\.6 GB\) and PyTorch for HuggingFace models \(2 GB or more\)\./);
    assert.match(text, /Main GPU goes back to automatic\. Models, chats and all other settings stay\./);
    assert.deepEqual(buttons(p.box(id)), ["Set up for this card", "Not now"]);
  }
  await p.press("Set up for this card");
  await p.press("Not now");
  assert.deepEqual(p.posts, [{}, { later: true }]);
});

test("every other case has its own words", async () => {
  const words = async (extra) => (await page(state({ needed: { ...NEEDED, ...extra } }))).box().textContent;
  assert.match(await words({ made_for: "RX 6000 cards", effect: "models stop at the first answer" }),
    /set up for RX 6000 cards\. Models stop at the first answer\./);
  assert.match(await words({ made_for: "the processor", effect: "" }), /set up for the processor\.Setting it up/);
  const torch = { made_for: "", effect: "", torch_for: "an NVIDIA card", back_to_automatic: [] };
  const hf = await words({ ...torch, parts: [{ part: "pytorch", gb: 2 }] });
  assert.match(hf, /not used by HuggingFace models.*installed PyTorch was made for an NVIDIA card/);
  assert.doesNotMatch(hf, /back to automatic/);
  assert.match(await words({ ...torch, parts: [{ part: "comfyui", gb: 2 }] }), /not used by ComfyUI/);
});

test("every reason the server can give has words on the page", async () => {
  const { w } = await page(state());
  const src = readFileSync(new URL("../localm/card_fit.py", import.meta.url), "utf8");
  const said = [...src.matchAll(/"((?:an?|the|another) [\w ]*(?:cards?|processor)|Intel graphics)"/g)].map((m) => m[1]);
  assert.ok(said.length >= 6, String(said));
  for (const text of new Set(said)) {
    assert.ok(w.hasKey(`setupCard.madeFor.${text.replace(/\W+/g, "_")}`), text);
  }
});

test("while it runs the card says the step and stays still while its lines change", async () => {
  const running = { part: "runtime", number: 1, of: 2, log: "12 of 598 MB" };
  const p = await page(state({ running }));
  const card = p.box().firstChild;
  assert.match(card.textContent, /Step 1 of 2: the runtime for models\. You can go on using LocaLM meanwhile\./);
  assert.deepEqual(buttons(p.box()), []);
  p.s = state({ running: { ...running, log: "300 of 598 MB" } });
  await p.w.pollSetupCard();
  assert.equal(p.box().firstChild, card);
  assert.match(card.textContent, /300 of 598 MB/);
  p.s = state({ ready: ["runtime", "pytorch"] });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /away for a few minutes while it exchanges PyTorch/);
  assert.deepEqual(buttons(p.box()), ["Restart now", "Later"]);
  p.s = state({ ready: ["runtime"], later: true });
  await p.w.pollSetupCard();
  assert.equal(p.box().hidden, true);
});

test("a restart names what it ends and asks first", async () => {
  const p = await page(state({ ready: ["runtime"], ends: { replies: 1, coder: 1, jobs: 2 } }),
    { status: "restarting" });
  assert.match(p.box().textContent, /away for a few seconds/);
  const waits = [];
  Object.defineProperty(p.w, "onServerUnreachable", { value: (o) => waits.push(o) });
  await p.press("Restart now");
  const modal = p.w.document.getElementById("modal");
  assert.match(modal.textContent, /This ends what is running now: a reply, a coding task, 2 jobs\./);
  assert.deepEqual(p.posts, []);
  await p.press("Restart now", modal);
  assert.deepEqual(p.posts, [{ restart: true }]);
  assert.equal(waits.length, 1);
});

test("a failure says what was changed, the reason and offers another try", async () => {
  const last = { status: "failed", when: "prepare", part: "pytorch", code: "other", detail: "No connection to repo.amd.com." };
  const p = await page(state({ last }));
  assert.match(p.box().textContent, /PyTorch for HuggingFace models could not be downloaded\. Nothing was changed.*No connection to repo\.amd\.com\./);
  assert.deepEqual(buttons(p.box()), ["Try again", "Not now"]);
  p.s = state({ last: { ...last, when: "exchange", backend: "amd-rocm" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /could not be exchanged\. The runtime for models is done/);
  p.s = state({ last: { ...last, when: "exchange", backend: "" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /PyTorch for HuggingFace models could not be exchanged\. Everything is as it was/);
  p.s = state({ last: { ...last, when: "exchange", part: "runtime" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /The runtime for models could not be exchanged\. Everything is as it was/);
});

test("parts another program held are still there, and Try again restarts", async () => {
  const p = await page(state({ ready: ["pytorch"], last: { status: "failed", when: "exchange",
    part: "pytorch", code: "held", detail: "python (pid 7)" } }), { status: "nothing" });
  assert.match(p.box().textContent, /could not be exchanged.*python \(pid 7\)/);
  await p.press("Try again");
  assert.deepEqual(p.posts, [{ restart: true }]);
});

test("who may not set it up sees why, and no button", async () => {
  const p = await page(state({ owner: false, ends: null }));
  assert.deepEqual(buttons(p.box()), []);
  const asks = /Only the person who runs this localm can fix this/;
  assert.match(p.box().textContent, asks);
  assert.match(p.box("runtime-setup-card").textContent, asks);
  p.s = state({ owner: false, ends: null, running: { part: "pytorch", number: 2, of: 2, log: "" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /Step 2 of 2/);
  assert.doesNotMatch(p.box().textContent, asks);
});

test("what the card does not show redraws nothing", async () => {
  const p = await page(state());
  const card = p.box().firstChild;
  p.s = state({ ends: { replies: 3, coder: 0, jobs: 1 }, last: { status: "stale" } });
  await p.w.pollSetupCard();
  assert.equal(p.box().firstChild, card);
});

test("a click that fails says why and can be repeated", async () => {
  const p = await page(state());
  p.ok = false;
  p.answer = { detail: "Its log says why." };
  await p.press("Set up for this card");
  assert.match(p.w.document.body.textContent, /The setup did not start: Its log says why\./);
  assert.equal(p.box().querySelector("button").disabled, false);
});

test("a card without a clear name is called graphics card", async () => {
  const p = await page(state({ card: "graphics card" }));
  assert.match(p.box().textContent, /Your graphics card is not used/);
});

test("nothing to say shows nothing, also with a failed load beside it", async () => {
  for (const s of [state({ needed: null }), state({ judged: false }), state({ later: true }), { odd: 1 }]) {
    const p = await page(s);
    assert.equal(p.box().hidden, true, JSON.stringify(s));
  }
  const p = await page(state());
  p.w.applyLoadNotices([{ model: "Big", code: "refused", reason: "ran out of memory", at: 1, owner: true }]);
  assert.equal(p.box().children.length, 2);
  assert.match(p.box().firstChild.textContent, /is not used/);
});

test("Settings keeps the line and the button after Not now", async () => {
  const p = await page(state({ later: true }));
  const line = p.box("runtime-setup-card");
  assert.equal(line.hidden, false);
  assert.match(line.textContent, /Your RX 9070 XT is not used: LocaLM was set up for an NVIDIA card and runs on the processor\./);
  assert.deepEqual(buttons(line), ["Set up for this card"]);
});

test("an answer that failed for the card says so and offers the setup", async () => {
  const p = await page(state({ needed: { ...NEEDED, made_for: "RX 6000 cards", effect: "models stop at the first answer" } }));
  const failed = "[inference error: Native inference fault. Your RX 9070 XT is not used: LocaLM was set up for RX 6000 cards and models stop at the first answer. Set it up for this card: localm setup-card Native fault: Aborted.]";
  const messages = [{ role: "user", content: "hi" }, { role: "assistant", content: failed, failed: true },
    { role: "assistant", content: "[inference error: other]", failed: true }];
  p.w.eval(`chat.conversations = [${JSON.stringify({ id: "c1", title: "t", messages })}]; chat.activeId = "c1"; renderChat();`);
  const rows = [...p.w.document.querySelectorAll("#chat-messages .msg-row")];
  assert.match(rows[1].textContent, /No answer: your RX 9070 XT is not used\. LocaLM was set up for RX 6000 cards, and models stop at the first answer\./);
  assert.doesNotMatch(rows[1].textContent, /inference error|setup-card/);
  assert.ok(buttons(rows[1]).includes("Set up for this card"));
  assert.match(rows[2].textContent, /inference error: other/);
});

test("the page says once that the setup is done", async () => {
  const p = await page(state({ needed: null, last: { status: "done", backend: "amd-rocm" } }));
  const toasts = () => (p.w.document.body.textContent.match(/LocaLM is set up for your RX 9070 XT\./g) || []).length;
  assert.equal(toasts(), 0);
  const done = p.s;
  p.s = state();
  await p.w.pollSetupCard();
  const running = { running: { part: "comfyui", number: 1, of: 1, log: "" } };
  p.onPost = () => { p.s = state(running); };
  await p.press("Set up for this card");
  for (const between of [running, { ready: ["runtime"] }]) {
    p.s = state({ ...between, last: done.last });
    await p.w.pollSetupCard();
    assert.equal(toasts(), 0);
  }
  p.s = done;
  await p.w.pollSetupCard();
  await p.w.pollSetupCard();
  assert.equal(toasts(), 1);
});
