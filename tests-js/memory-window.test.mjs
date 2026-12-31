// SPDX-License-Identifier: AGPL-3.0-or-later
// The memory window: one row per memory, each with its own edit, delete and undo; what is
// typed survives everything that happens meanwhile.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const DAY = 86400;
const now = () => Date.now() / 1000;
const LONG = "Our house at 14 Linden Street: the heating is from 2016 and is serviced every October by Klein. "
  + "The main tap for the water is in the cellar behind the shelf on the left, the one for the garden is beside it. "
  + "The roof was renewed in 2021 and the guarantee runs until 2031. The contract is in the green folder upstairs.";
const item = (id, text, more = {}) => ({ id, text, source: "user", kind: "semantic", importance: 0.8, uses: 0,
  created: now() - 3 * DAY, updated: now(), ...more });
const settle = async (ms = 0) => { for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, ms)); };

/** A page on a stand-in server: *state* is what it holds, *sent* what the page asked for. */
function page(state = {}) {
  const s = { items: [item("a", "I am allergic to nuts."), item("b", "Mia plays football."),
                      item("c", "Works as a nurse.", { source: "synth", created: now() - DAY })],
              corrections: [], writable: true, recall: true, limit: 500, answers: [], refuse: {}, jobs: [], more: {}, ...state };
  const sent = [];
  const reply = (data, status = 200) => ({ ok: status < 400, status, statusText: "", text: async () => "", json: async () => data });
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url), method = (opts.method || "GET").toUpperCase();
    const body = opts.body && typeof opts.body === "string" ? JSON.parse(opts.body) : null;
    if (method !== "GET") sent.push([method, u, body, (opts.headers || {})["X-Localm-Session-Mode"]]);
    if (s.refuse[`${method} ${u}`]) return reply(...s.refuse[`${method} ${u}`]);
    if (u === "/api/memory") return s.down ? reply({}, 404) : reply({ items: s.items.map((i) => ({ ...i })), corrections: s.corrections.slice(),
      writable: s.writable, recall: s.recall, limit: s.limit, ...s.more });
    if (u === "/api/memory/append") {
      const same = s.items.find((i) => i.text === body.text);
      if (!same) s.items.push(item("n" + s.items.length, body.text, { created: now() }));
      return reply({ status: same ? "exists" : "appended", id: (same || s.items.at(-1)).id });
    }
    if (u === "/api/memory/back") {
      const { next, ...back } = body, at = s.items.findIndex((i) => i.id === next);
      s.items.splice(at < 0 ? s.items.length : at, 0, back);
      return reply({ status: "back", item: back });
    }
    if (u === "/api/memory/consolidate") return reply(await s.answers.shift()());
    const suggestion = u.match(/^\/api\/memory\/corrections\/(\w+)\/(accept|reject)$/);
    if (suggestion) {
      const c = s.corrections.find((x) => x.id === suggestion[1]);
      s.corrections = s.corrections.filter((x) => x !== c);
      if (suggestion[2] === "accept") s.items.find((i) => i.id === c.target_id).text = c.proposed_text;
      return reply({ status: "ok" });
    }
    const both = u.match(/^\/api\/memory\/(\w+)\/both$/);
    if (both) {
      const of = s.items.find((i) => i.id === both[1]), past = of.earlier.find((w) => w.text === body.text);
      of.earlier = of.earlier.filter((w) => w !== past);
      s.items.splice(s.items.indexOf(of) + 1, 0, item("s1", past.text, { source: "synth" }));
      return reply({ status: "split", item: s.items.at(-1) });
    }
    const one = u.match(/^\/api\/memory\/(\w+)$/), at = one ? s.items.findIndex((i) => i.id === one[1]) : -1;
    if (one && method === "DELETE") {
      const next = (s.items[at + 1] || {}).id || null;
      return at < 0 ? reply({ status: "absent" }) : reply({ status: "deleted", item: s.items.splice(at, 1)[0], next });
    }
    if (one && method === "PATCH") {
      if (at < 0) return reply({ detail: "No such memory" }, 404);
      if (body.base !== s.items[at].text) return reply({ detail: "changed", changed: { ...s.items[at] } }, 409);
      s.items[at].text = body.text;
      return reply({ status: "saved", item: s.items[at] });
    }
    if (u === "/api/activity") return reply({ operations: s.jobs });
    if (u === "/api/rag/embedding/download") return reply({ job_id: "j1" });
    return reply({});
  } });
  const doc = window.document, root = () => doc.getElementById("modal-body");
  const row = (text) => [...root().querySelectorAll(".mem-row")].find((r) => r.textContent.includes(text));
  const press = async (label, inside = root()) => {
    const b = [...inside.querySelectorAll("button")].find((x) => x.textContent === label);
    assert.ok(b, `a button "${label}"`);
    assert.equal(b.disabled, false, label);
    b.click();
    await settle();
  };
  const type = (text, box = root().querySelector("textarea")) => {
    box.value = text;
    box.dispatchEvent(new window.Event("input"));
    return box;
  };
  return { window, doc, s, sent, root, row, press, type,
    rows: () => [...root().querySelectorAll(".mem-row")].map((r) => (r.querySelector(".mem-text-body") || r.querySelector(".mem-side")).textContent),
    labels: (inside = root()) => [...inside.querySelectorAll("button")].map((b) => b.textContent),
    note: () => root().querySelector(".mem-note").textContent,
    open: async () => { await window.openMemoryModal(); await settle(); },
    shown: () => doc.getElementById("modal").style.display !== "none",
    asked: (path) => sent.filter(([, u]) => u === path) };
}

test("every memory is a row of its own with who it is from and since when", async () => {
  const p = page({ items: [item("a", "I like tea."), item("b", "Works as a nurse.", { source: "synth", created: now() - DAY }),
                           item("c", "Talked about a trip.", { source: "synth", kind: "episodic", created: now() - 20 * DAY }),
                           item("d", "Lives in Bonn.", { source: "import", created: now() - 400 * DAY })] });
  await p.open();
  assert.deepEqual([...p.root().querySelectorAll(".mem-line")].map((l) => l.textContent),
    ["from you, 3 days ago", "learned from a conversation, yesterday", "summary of a conversation, 2 weeks ago", "from an older version, last year"]);
  assert.match(p.root().textContent, /4 memories/);
});

const MUNICH = item("m", "User lives in Munich", { source: "synth", earlier: [{ text: "User lives in Berlin", at: 1 }, { text: "<b>Graz</b>", at: 1 }] });

test("an earlier wording is folded away under its memory", async () => {
  const p = page({ items: [{ ...MUNICH }, item("b", "Mia plays football.", { earlier: [] })] });
  await p.open();
  assert.ok(!p.labels(p.row("Mia plays")).includes("Earlier"));
  const row = () => p.row("User lives in Munich"), fold = () => row().querySelector('[data-act="earlier"]');
  assert.equal(fold().getAttribute("aria-expanded"), "false");
  assert.doesNotMatch(row().textContent, /Berlin/);
  fold().focus();
  await p.press("Earlier", row());
  assert.equal(fold().getAttribute("aria-expanded"), "true");
  assert.equal(p.doc.activeElement, fold());
  assert.deepEqual([...row().querySelectorAll(".mem-earlier-text")].map((e) => e.textContent), ["User lives in Berlin", "<b>Graz</b>"]);
  assert.equal(row().querySelectorAll("b").length, 0);
  await p.press("Earlier", row());
  assert.doesNotMatch(row().textContent, /Berlin/);
});

test("Both are true makes two memories", async () => {
  const p = page({ items: [{ ...MUNICH }] });
  await p.open();
  await p.press("Earlier");
  await p.press("Both are true");
  assert.deepEqual(p.sent, [["POST", "/api/memory/m/both", { text: "User lives in Berlin" }, undefined]]);
  assert.deepEqual(p.rows(), ["User lives in Munich", "User lives in Berlin"]);
  assert.deepEqual([...p.root().querySelectorAll(".mem-earlier-text")].map((e) => e.textContent), ["<b>Graz</b>"]);
  p.s.refuse["POST /api/memory/m/both"] = [{ detail: "Memory is at its cap" }, 413];
  await p.press("Both are true");
  assert.match(p.note(), /the memory is full/);
});

test("in privacy mode the earlier wording can be read and nothing else", async () => {
  const p = page({ items: [{ ...MUNICH }], writable: false });
  await p.open();
  await p.press("Earlier");
  assert.match(p.root().textContent, /User lives in Berlin/);
  assert.ok(!p.labels().includes("Both are true"));
});

test("a suggestion for a memory that was changed meanwhile says that nothing was changed", async () => {
  const p = page({ corrections: [{ id: "k1", action: "update", target_id: "c", target_text: "Works as a nurse.", proposed_text: "Works as a teacher." }] });
  await p.open();
  p.s.refuse["POST /api/memory/corrections/k1/accept"] = [{ detail: "changed" }, 409];
  await p.press("Change");
  assert.deepEqual(p.sent.at(-1).slice(1, 3), ["/api/memory/corrections/k1/accept", { base: "Works as a nurse." }]);
  assert.equal(p.note(), "This memory was changed meanwhile. The suggestion was not applied.");
});

test("the text of a memory is never read as HTML", async () => {
  const p = page({ items: [item("a", "<img src=x onerror=boom()> <b>bold</b>")] });
  await p.open();
  assert.equal(p.root().querySelectorAll("img, .mem-text-body b").length, 0);
  assert.match(p.rows()[0], /<img src=x/);
  await p.press("Delete");
  assert.equal(p.root().querySelectorAll("img").length, 0);
});

test("a long memory shows its beginning, and all of it at a press", async () => {
  const p = page({ items: [item("a", LONG)] });
  await p.open();
  assert.ok(p.root().querySelector(".mem-text-body.cut"));
  assert.match(p.root().querySelector(".mem-line").textContent, new RegExp(`${LONG.length} characters\\.`));
  await p.press("Show all");
  assert.equal(p.root().querySelector(".mem-text-body.cut"), null);
  await p.press("Show less");
  assert.ok(p.root().querySelector(".mem-text-body.cut"));
});

test("editing saves only that memory and leaves it in its place", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  assert.equal(p.doc.activeElement, p.root().querySelector("textarea"));
  p.type("Mia plays chess.");
  await p.press("Save");
  assert.deepEqual(p.sent, [["PATCH", "/api/memory/b", { text: "Mia plays chess.", base: "Mia plays football." }, undefined]]);
  assert.deepEqual(p.rows(), ["I am allergic to nuts.", "Mia plays chess.", "Works as a nurse."]);
});

test("what is typed survives a suggestion, a new memory and learning meanwhile", async () => {
  const p = page({ corrections: [{ id: "k1", action: "update", target_id: "c", target_text: "Works as a nurse.", proposed_text: "Works as a teacher." }],
                   answers: [async () => ({ status: "ok", added: 0 })] });
  await p.open();
  await p.press("Edit", p.row("allergic"));
  const box = p.type("I am allergic to nuts and app");
  p.s.items.push(item("z", "From another window."));
  await p.press("Change");
  await p.press("Learn from conversations now");
  assert.equal(p.root().querySelector("textarea"), box);
  assert.equal(box.value, "I am allergic to nuts and app");
  assert.ok(p.row("From another window.") && p.row("Works as a teacher."));
});

test("Cancel leaves the memory as it was", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  await p.press("Cancel");
  await p.press("Add");
  p.type("I like tea.");
  await p.press("Cancel");
  assert.equal(p.root().querySelector("textarea"), null);
  assert.deepEqual([p.sent, p.rows()[1]], [[], "Mia plays football."]);
});

test("what the server could not do is said", async () => {
  const p = page({ corrections: [{ id: "k1", action: "delete", target_id: "c", target_text: "Works as a nurse.", proposed_text: "" }],
                   refuse: { "DELETE /api/memory/b": [{ detail: "disk" }, 500], "POST /api/memory/corrections/k1/reject": [{ detail: "disk" }, 500],
                             "DELETE /api/memory/a": [{ status: "deleted", item: item("a", "x"), next: "b", suggestions_lost: true }, 200] } });
  await p.open();
  await p.press("Delete", p.row("Mia plays"));
  assert.equal(p.note(), "Not deleted: disk");
  await p.press("Leave as it is");
  assert.equal(p.note(), "Could not update memory: disk");
  await p.press("Delete", p.row("allergic"));
  assert.match(p.note(), /suggested changes was damaged/);
});

/** What the window says above the list, first as it opens, then with "More" pressed. */
async function says(state) {
  const p = page(state);
  await p.open();
  const read = () => [...p.root().querySelectorAll(".mem-intro, .mem-privacy")].map((n) => n.textContent);
  const short = read();
  await p.press("More");
  const all = read();
  await p.press("Less");
  assert.deepEqual(read(), short);
  assert.deepEqual(all.slice(1, -1), short.slice(1));
  return [short, all.at(-1)];
}

test("the window says in one line what it is; the rest stands behind More", async () => {
  const line = "What LocaLM remembers about you. More";
  for (const [learning, learns] of [["logs", /what other programs send/], ["saved", /from your saved chats and coder sessions/],
                                    ["grow_off", /learns nothing by itself now/], ["not_kept", /With this key LocaLM learns nothing/], [undefined, /gets it too\.$/]]) {
    const [short, more] = await says({ more: { learning } });
    assert.deepEqual(short, [line]);
    assert.match(more, /^When one fits your message, the model gets it too\./);
    assert.match(more, learns);
  }
});

test("with the memory off and in privacy mode one short sentence says so", async () => {
  const line = "What LocaLM remembers about you. More", learning = "recall_off";
  assert.deepEqual(await says({ recall: false, more: { learning } }), [[line, '"Memory recall" is off in the settings.'],
    "The model does not get them now, and LocaLM learns nothing new by itself."]);
  assert.deepEqual(await says({ recall: false, writable: false }), [[line, "In privacy mode LocaLM remembers nothing new."],
    "The model does not get them now, and LocaLM learns nothing new by itself."]);
  assert.deepEqual(await says({ writable: false, more: { learning: "privacy" } }), [[line, "In privacy mode LocaLM remembers nothing new."],
    "The model still gets the ones that fit, as you have set it."]);
});

test("a memory deleted elsewhere does not take the typed text along", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  p.s.items = p.s.items.filter((i) => i.id !== "b");
  await p.press("Save");
  assert.match(p.note(), /no longer there. Your text is now in the box for a new memory/);
  assert.equal(p.root().querySelector("textarea").value, "Mia plays chess.");
  await p.press("Save");
  assert.deepEqual(p.asked("/api/memory/append").map(([, , b]) => b.text), ["Mia plays chess."]);
});

test("a memory changed elsewhere meanwhile is not overwritten without a word", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  p.s.items[1].text = "Mia plays the violin.";
  await p.press("Save");
  assert.equal(p.s.items[1].text, "Mia plays the violin.");
  assert.match(p.root().querySelector(".mem-error").textContent, /changed elsewhere meanwhile\. It now says: Mia plays the violin\./);
  assert.equal(p.root().querySelector("textarea").value, "Mia plays chess.");
  await p.press("Save");
  assert.equal(p.s.items[1].text, "Mia plays chess.");
});

test("the box cannot be typed in while it is saved", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  const box = p.type("Mia plays chess.");
  [...p.root().querySelectorAll("button")].find((b) => b.textContent === "Save").click();
  assert.equal(box.readOnly, true);
  await settle();
  assert.equal(p.root().querySelector("textarea"), null);
});

test("a question of the page that comes in between gives the window back as it was", async () => {
  const p = page();
  await p.open();
  await p.press("Delete", p.row("allergic"));
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  p.window.openModal("Search the web?", (body) => { body.textContent = "May I?"; });
  assert.equal(p.root().querySelector("textarea"), null);
  await settle(50);
  assert.equal(p.doc.getElementById("modal-title").textContent, "Search the web?", "not while the question is open");
  p.doc.getElementById("modal").style.display = "none";
  await settle(80);
  assert.equal(p.shown(), true);
  assert.equal(p.root().querySelector("textarea").value, "Mia plays chess.");
  await p.press("Undo");
  assert.equal(p.rows()[0], "I am allergic to nuts.");
});

test("adding goes to the new memory; one that is there already is said", async () => {
  const p = page();
  await p.open();
  await p.press("Add");
  p.type("I like tea.");
  await p.press("Save");
  assert.equal(p.rows().at(-1), "I like tea.");
  assert.ok(p.row("I like tea.").contains(p.doc.activeElement));
  await p.press("Add");
  p.type("I like tea.");
  await p.press("Save");
  assert.equal(p.note(), "This memory is there already.");
});

test("an empty memory has the box open and no offer of a search model", async () => {
  const p = page({ items: [], more: { can_download_embedder: true, embedder_bytes: 25e6 } });
  await p.open();
  assert.match(p.root().textContent, /No memories yet/);
  assert.equal(p.doc.getElementById("mem-offer"), null);
  assert.deepEqual(p.labels(), ["More", "Learn from conversations now", "Save"]);
  assert.equal(p.root().querySelector("textarea").placeholder, "For example: I am allergic to nuts.");
  assert.doesNotMatch(p.root().querySelector(".mem-row").textContent, /allergic|Remember that/);
  p.type("I like tea.");
  await p.press("Save");
  assert.deepEqual(p.rows(), ["I like tea."]);
  assert.ok(p.doc.getElementById("mem-offer"));
});

test("a text over the limit cannot be saved; one that was longer before can be made shorter", async () => {
  const p = page({ limit: 20, items: [item("a", "x".repeat(40))] });
  await p.open();
  const save = () => [...p.root().querySelectorAll("button")].find((b) => b.textContent === "Save");
  await p.press("Edit");
  p.type("y".repeat(41));
  assert.equal(save().disabled, true);
  p.type("y".repeat(39));
  assert.equal(save().disabled, false);
  assert.match(p.root().textContent, /39 of 20 characters/);
  p.type("   ");
  assert.equal(save().disabled, true);
});

test("a refused save keeps the text, says why and puts nothing of it into the recent errors", async () => {
  const long = { detail: "server words", too_long: { chars: 612, limit: 500, begins: "How we write" } };
  for (const [status, data, says] of [[413, long, /612 characters/], [413, { detail: "cap" }, /the memory is full/], [500, { detail: "disk" }, /disk/]]) {
    const p = page({ refuse: { "POST /api/memory/append": [data, status] } });
    await p.open();
    await p.press("Add");
    p.type("How we write reports");
    await p.press("Save");
    assert.equal(p.root().querySelector("textarea").value, "How we write reports");
    assert.match(p.root().querySelector(".mem-error").textContent, says);
    assert.doesNotMatch(JSON.stringify(p.window.recentGuiErrors()), /How we write/);
  }
});

test("a deleted memory leaves a line in its place and comes back as it was", async () => {
  const p = page();
  await p.open();
  const before = p.s.items.map((i) => ({ ...i }));
  await p.press("Delete", p.row("allergic"));
  await p.press("Delete", p.row("Mia plays"));
  assert.deepEqual(p.rows(), ["Deleted: I am allergic to nuts.", "Deleted: Mia plays football.", "Works as a nurse."]);
  assert.equal(p.doc.activeElement.textContent, "Undo");
  await p.press("Undo", p.row("allergic"));
  await p.press("Undo", p.row("Mia plays"));
  assert.deepEqual(p.s.items, before);
  assert.deepEqual(p.asked("/api/memory/back").map(([, , b]) => b.next), ["c", "c"]);
});

test("a second click on Undo or Delete does nothing more", async () => {
  const p = page();
  await p.open();
  const twice = async (label, inside) => {
    const b = [...inside.querySelectorAll("button")].find((x) => x.textContent === label);
    b.click();
    b.click();
    await settle();
  };
  await twice("Delete", p.row("allergic"));
  await p.press("Delete", p.row("Mia plays"));
  await twice("Undo", p.row("allergic"));
  assert.deepEqual(p.sent.map(([m, u]) => m + " " + u), ["DELETE /api/memory/a", "DELETE /api/memory/b", "POST /api/memory/back"]);
  assert.ok(p.row("Deleted: Mia"), "the other deleted one can still come back");
});

test("the way back ends with the window, and a failed one keeps the line", async () => {
  const p = page({ refuse: { "POST /api/memory/back": [{ detail: "cap" }, 413] } });
  await p.open();
  await p.press("Delete", p.row("Mia plays"));
  await p.press("Undo");
  assert.match(p.note(), /could not be put back: the memory is full/);
  assert.ok(p.row("Deleted: Mia"));
  p.doc.getElementById("modal-close").click();
  await p.open();
  assert.equal(p.row("Deleted: Mia"), undefined);
});

test("privacy mode only deletes, and asks first", async () => {
  for (const recall of [false, true]) {
    const p = page({ writable: false, recall, more: { can_download_embedder: true, embedder_bytes: 25e6 } });
    await p.open();
    assert.deepEqual(p.labels(), ["More", "Delete", "Delete", "Delete"]);
    await p.press("Delete", p.row("Mia plays"));
    assert.deepEqual(p.sent, []);
    await p.press("Cancel");
    await p.press("Delete", p.row("Mia plays"));
    await p.press("Delete", p.root().querySelector(".mem-ask"));
    assert.deepEqual(p.sent.map(([m, u]) => m + " " + u), ["DELETE /api/memory/b"]);
    assert.deepEqual(p.rows(), ["I am allergic to nuts.", "Works as a nurse."]);
  }
});

test("privacy mode switched on elsewhere: Delete asks, typed text stays readable", async () => {
  const p = page();
  await p.open();
  await p.press("Add");
  p.type("I like tea.");
  await p.press("Delete", p.row("allergic"));
  p.s.writable = false;
  await p.press("Delete", p.row("Mia plays"));
  assert.deepEqual(p.sent.map(([m, u]) => m + " " + u), ["DELETE /api/memory/a"], "nothing deleted before the answer");
  assert.match(p.root().textContent, /In privacy mode this cannot be undone/);
  assert.equal(p.labels().includes("Undo"), false);
  assert.equal(p.root().querySelector("textarea").value, "I like tea.");
  assert.equal([...p.root().querySelectorAll("button")].find((b) => b.textContent === "Save").disabled, true);
});

test("the focus stays where the person types", async () => {
  const p = page();
  await p.open();
  [...p.row("allergic").querySelectorAll("button")].find((b) => b.textContent === "Delete").click();
  [...p.row("Mia plays").querySelectorAll("button")].find((b) => b.textContent === "Edit").click();
  await settle();
  assert.ok(p.row("Deleted:"));
  assert.equal(p.doc.activeElement, p.root().querySelector("textarea"));
});

test("a page in privacy mode asks the server to treat every request as private", async () => {
  const p = page({ answers: [async () => ({ status: "ok", added: 0 })] });
  await settle();                          // the start of the page reads the mode from the server
  runScript(p.window, "chat.privacy = true;");
  await p.open();
  await p.press("Delete", p.row("Mia plays"));
  assert.deepEqual(p.sent.map((x) => x[3]), ["privacy"]);
});

test("a suggestion stands first under its memory, and each answer is sent", async () => {
  const suggestion = { id: "k1", action: "update", target_id: "c", target_text: "Works as a nurse.", proposed_text: "Works as a teacher." };
  for (const [label, path] of [["Change", "accept"], ["Leave as it is", "reject"]]) {
    const p = page({ corrections: [suggestion] });
    await p.open();
    assert.match(p.root().textContent, /3 memories, 1 suggestion/);
    assert.equal(p.rows()[0], "Works as a nurse.");
    assert.deepEqual([p.root().querySelector(".mem-old").textContent, p.root().querySelector(".mem-new").textContent],
      ["Works as a nurse.", "Works as a teacher."]);
    await p.press(label);
    assert.deepEqual(p.sent.map(([, u]) => u), [`/api/memory/corrections/k1/${path}`]);
    assert.deepEqual(p.rows(), ["I am allergic to nuts.", "Mia plays football.", path === "accept" ? "Works as a teacher." : "Works as a nurse."]);
  }
});

test("editing a memory oneself settles the suggestion", async () => {
  const p = page({ corrections: [{ id: "k1", action: "delete", target_id: "c", target_text: "Works as a nurse.", proposed_text: "" }] });
  await p.open();
  assert.match(p.root().querySelector(".mem-ask").textContent, /no longer true/);
  await p.press("Edit it myself");
  p.type("Worked as a nurse until May.");
  await p.press("Save");
  assert.deepEqual(p.sent.map(([m, u]) => m + " " + u), ["PATCH /api/memory/c", "POST /api/memory/corrections/k1/reject"]);
  assert.equal(p.root().querySelector(".mem-ask"), null);
});

test("a suggestion that was answered elsewhere does not keep the box open", async () => {
  for (const [status, note] of [[404, ""], [500, "Could not update memory: disk"]]) {
    const p = page({ corrections: [{ id: "k1", action: "delete", target_id: "c", target_text: "Works as a nurse.", proposed_text: "" }],
                     refuse: { "POST /api/memory/corrections/k1/reject": [{ detail: "disk" }, status] } });
    await p.open();
    await p.press("Edit it myself");
    p.type("Worked as a nurse.");
    await p.press("Save");
    assert.equal(p.root().querySelector("textarea"), null);
    assert.equal(p.note(), note);
  }
});

test("a suggestion for a long memory shows only the sentences that differ", () => {
  const { window } = page();
  assert.deepEqual([...window.changedPassage(LONG, LONG.replace("until 2031", "until 2035"))],
    ["... The roof was renewed in 2021 and the guarantee runs until 2031. ...", "... The roof was renewed in 2021 and the guarantee runs until 2035. ..."]);
  assert.deepEqual([...window.changedPassage(LONG, LONG.replace(" The contract is in the green folder upstairs.", ""))].at(1), "...");
  assert.deepEqual([...window.changedPassage("short", "shorter")], ["short", "shorter"]);
});

test("closing with unsaved text asks, a second Escape does not throw it away", async () => {
  const p = page();
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  p.doc.getElementById("modal-close").click();
  assert.equal(p.shown(), false, "nothing typed, nothing asked");
  await p.open();
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  p.doc.getElementById("modal-close").click();
  p.doc.dispatchEvent(new p.window.KeyboardEvent("keydown", { key: "Escape" }));
  assert.equal(p.shown(), true);
  assert.equal(p.root().querySelector("textarea").value, "Mia plays chess.");
  await p.press("Keep writing");
  assert.equal(p.doc.getElementById("mem-unsaved"), null);
  p.doc.getElementById("modal-close").click();
  await p.press("Cancel");
  assert.equal(p.doc.getElementById("mem-unsaved"), null, "nothing unsaved is left, so nothing is asked");
  await p.press("Edit", p.row("Mia plays"));
  p.type("Mia plays chess.");
  p.doc.getElementById("modal-close").click();
  await p.press("Discard");
  assert.equal(p.shown(), false);
  assert.deepEqual(p.sent, []);
});

test("a memory that cannot be read claims nothing about it", async () => {
  const p = page({ down: true });
  await p.open();
  assert.equal(p.root().textContent, "The memory could not be read. Close the window and open it again.");
});

/* ---- learning from conversations ---- */

const chatWith = (p, messages, more = {}) => {
  p.window.__CONV__ = { id: "c1", title: "t", updated_at: 1, messages, ...more };
  runScript(p.window, "chat.conversations = [window.__CONV__]; chat.activeId = 'c1';");
  return p.window.__CONV__;
};

test("learning reads part after part and keeps with the chat what was read", async () => {
  const p = page({ answers: [async () => { p.s.items.push(item("x", "Moves to Lisbon.", { source: "synth" })); return { status: "ok", added: 1, read: ["m1", "m2"], more: true }; },
                             async () => ({ status: "ok", added: 1, read: ["m3"], more: false }),
                             async () => ({ status: "ask", reason: "already_read", added: 0 })] });
  const conv = chatWith(p, [{ role: "user", content: "I am moving to Lisbon" }, { role: "assistant", content: "<think>hidden</think>Nice" },
                            { role: "user", content: "web result", origin: "tool" }, { role: "user", content: "a document", tag: "doc" }]);
  await p.open();
  runScript(p.window, "chat.persist = true;");
  await p.press("Learn from conversations now");
  assert.equal(p.note(), "Added 2 new memories.");
  assert.match(p.row("Moves to Lisbon.").textContent, /new, learned from a conversation/);
  const bodies = p.asked("/api/memory/consolidate").map(([, , b]) => b);
  assert.deepEqual(bodies.map((b) => [b.read, b.again]), [[[], false], [["m1", "m2"], false]]);
  assert.deepEqual(bodies[0].messages.map((m) => m.role), ["user", "assistant"]);
  assert.doesNotMatch(JSON.stringify(bodies), /hidden|web result|a document/);
  assert.deepEqual([...p.window.memoryMarks(conv.messages)], ["m1", "m2", "m3"]);
  await settle(80);                        // a changed chat is saved after a moment
  const kept = p.sent.filter(([m, u]) => m === "PUT" && u.includes("/conversations/")).at(-1);
  assert.deepEqual(kept && [...p.window.memoryMarks(kept[2].messages)], ["m1", "m2", "m3"], "the marks are saved with the chat");
  await p.press("Learn from conversations now");
  assert.deepEqual(p.asked("/api/memory/consolidate")[2][2].read, ["m1", "m2", "m3"]);
});

test("with an empty chat the saved ones are read on until nothing is left", async () => {
  const p = page({ answers: [async () => ({ status: "ok", added: 0, more: true }), async () => ({ status: "ok", added: 1, more: true }), async () => ({ status: "ok", added: 0 })] });
  await p.open();
  await p.press("Learn from conversations now");
  assert.equal(p.asked("/api/memory/consolidate").length, 3);
  assert.equal(p.note(), "Added 1 new memory.");
});

test("a changed memory and a suggestion are named, too", async () => {
  const p = page({ answers: [async () => ({ status: "ok", added: 0, updated: 1, deleted: 1, proposed: 1 })] });
  await p.open();
  await p.press("Learn from conversations now");
  assert.equal(p.note(), "Changed 2 memories. There is 1 new suggestion.");
});

test("a window opened again meanwhile shows what was learned", async () => {
  let go;
  const p = page({ answers: [() => new Promise((r) => { go = () => { p.s.items.push(item("x", "Moves to Lisbon.", { source: "synth" })); r({ status: "ok", added: 1 }); }; })] });
  await p.open();
  await p.press("Learn from conversations now");
  p.doc.getElementById("modal-close").click();
  await p.open();
  assert.ok(p.labels().includes("Stop") && !p.labels().includes("Learn from conversations now"), "it still says that it reads");
  go();
  await settle();
  assert.ok(p.row("Moves to Lisbon.").querySelector(".fresh"));
  assert.equal(p.note(), "Added 1 new memory.");
});

test("what was read stays known when a later message is edited, and makes no copy of a chat", () => {
  const { window } = page();
  const conv = { messages: [{ role: "assistant", content: "Hi" }, { role: "user", content: "one" }, { role: "user", content: "two" }] };
  assert.equal(window.addMemoryMarks(conv, ["m1", "m2"]), true);
  assert.equal(window.addMemoryMarks(conv, ["m2"]), false);
  assert.deepEqual([...conv.messages[1].memoryRead], ["m1", "m2"]);
  conv.messages.pop();
  assert.deepEqual([...window.memoryMarks(conv.messages)], ["m1", "m2"]);
  window.__a = [{ role: "user", content: "one", memoryRead: ["m1"] }];
  window.__b = [{ role: "user", content: "one" }];
  runScript(window, "window.__same = bodyPrint({ messages: window.__a }) === bodyPrint({ messages: window.__b });");
  assert.equal(window.__same, true);
});

test("a chat taken over from another device keeps the marks of this one", () => {
  const { window } = page();
  window.__c = { id: "c1", title: "t", updated_at: 1, rev: 1, messages: [{ role: "user", content: "one", memoryRead: ["m1"] }], branches: [] };
  runScript(window, `chat.conversations = [window.__c]; chat.activeId = "c1"; window.__c.sync = syncPoint(window.__c);
    takeStoredCopy(window.__c, { title: "t", rev: 2, updated_at: 2, messages: [{ role: "user", content: "one" }, { role: "user", content: "two" }] }, { body: true });`);
  assert.equal(window.__c.messages.length, 2);
  assert.deepEqual([...window.memoryMarks(window.__c.messages)], ["m1"]);
});

test("the marks stay when earlier messages go into an archive", () => {
  const { window } = page();
  const archived = window.archiveCopy({ role: "user", content: "hello", memoryRead: ["m1"] });
  assert.deepEqual([...window.memoryMarks([{ role: "assistant", content: "summary", compacted: [archived] }, { role: "user", content: "x", memoryRead: ["m2"] }])], ["m1", "m2"]);
});

test("with nothing new it asks before it reads everything again", async () => {
  const p = page({ answers: [async () => ({ status: "ask", added: 0 }), async () => ({ status: "ok", added: 0, read: ["m1"], more: false })] });
  chatWith(p, [{ role: "user", content: "I am moving", memoryRead: ["m1"] }]);
  await p.open();
  await p.press("Learn from conversations now");
  assert.match(p.doc.getElementById("mem-ask-again").textContent, /nothing new in this conversation.*Memories you deleted can come back/);
  await p.press("Cancel");
  assert.equal(p.asked("/api/memory/consolidate").length, 1);
  p.s.answers.unshift(async () => ({ status: "ask", added: 0 }));
  await p.press("Learn from conversations now");
  await p.press("Read once more");
  const last = p.asked("/api/memory/consolidate").at(-1)[2];
  assert.deepEqual([last.again, last.read], [true, []]);
  assert.equal(p.note(), "Nothing new to remember found.");
});

test("what LocaLM learned by itself a moment ago is shown instead of the question", async () => {
  const p = page({ answers: [async () => { p.s.items.push(item("x", "Moves to Lisbon.", { source: "synth" })); return { status: "ask", added: 0 }; }] });
  chatWith(p, [{ role: "user", content: "I am moving to Lisbon" }]);
  await p.open();
  await p.press("Learn from conversations now");
  assert.match(p.note(), /has just learned this by itself/);
  assert.equal(p.doc.getElementById("mem-ask-again"), null);
  assert.ok(p.row("Moves to Lisbon.").querySelector(".fresh"));
});

test("without a loaded model the window says to load one", async () => {
  const p = page({ refuse: { "POST /api/memory/consolidate": [{ detail: "x", no_model: true }, 503] } });
  await p.open();
  await p.press("Learn from conversations now");
  assert.equal(p.note(), "Load a model first, then LocaLM can learn from your conversations.");
});

test("a memory somebody typed elsewhere is not called learned", async () => {
  const p = page({ answers: [async () => { p.s.items.push(item("x", "From another window.")); return { status: "ask", added: 0 }; }] });
  await p.open();
  await p.press("Learn from conversations now");
  assert.equal(p.note(), "");
  assert.match(p.doc.getElementById("mem-ask-again").textContent, /nothing new in your saved conversations/);
});

test("Stop ends the reading after the part that runs, closing the window too", async () => {
  for (const end of ["stop", "close"]) {
    let go;
    const p = page({ answers: [() => new Promise((r) => { go = () => r({ status: "ok", added: 1, read: ["m1"], more: true }); })] });
    chatWith(p, [{ role: "user", content: "I am moving to Lisbon" }]);
    await p.open();
    await p.press("Learn from conversations now");
    assert.equal(p.note(), "Reading your chat...");
    if (end === "stop") await p.press("Stop"); else p.doc.getElementById("modal-close").click();
    go();
    await settle();
    assert.equal(p.asked("/api/memory/consolidate").length, 1);
    const said = end === "close" ? p.doc.getElementById("toast").textContent : p.note();
    assert.match(said, /Added 1 new memory\. Reading was stopped\. The rest is read the next time\./);
  }
});

test("learning says what went wrong", async () => {
  const say = async (answer) => {
    const p = page({ answers: [async () => answer] });
    await p.open();
    await p.press("Learn from conversations now");
    return p.note();
  };
  assert.match(await say({ status: "skipped", reason: "archive", added: 0, archive_failed: true }), /^The memory is over its limit, but nothing was removed/);
  assert.match(await say({ status: "ok", added: 1, archive_failed: true }), /^Added 1 new memory\. The memory is over its limit/);
  assert.match(await say({ status: "ok", added: 0, evicted_user: 4 }), /The memory is full: 4 memories you entered moved/);
  assert.match(await say({ status: "skipped", reason: "privacy", added: 0 }), /privacy mode/);
  const p = page({ refuse: { "POST /api/memory/consolidate": [{ detail: "Load a model first" }, 503] } });
  await p.open();
  await p.press("Learn from conversations now");
  assert.equal(p.note(), "Learning failed: Load a model first");
});

/* ---- the search model ---- */

const OFFER = { can_download_embedder: true, embedder_bytes: 24_808_576 };

/** Replaces the job stream of the page: `job.push(progress)`, `job.end(status, line)`. */
function jobOf(p) {
  const job = {};
  p.window.__job = job;
  runScript(p.window, `streamJob = (id, onLine, onProgress) => { __job.id = id; __job.push = onProgress; __job.line = onLine;
    return new Promise((r) => { __job.done = r; }); }; cancelJob = async (id) => { __job.cancelled = id; };`);
  job.end = async (status, line) => { if (line) job.line(line); job.done({ status }); await settle(); };
  return job;
}
const offer = (p) => (p.doc.getElementById("mem-offer") || { textContent: "" }).textContent;

test("the search model: offered, downloading, stopped, going on, ready", async () => {
  const p = page({ more: { ...OFFER } }), job = jobOf(p);
  await p.open();
  await p.press("Download the search model (25 MB)");
  job.push({ done: 12_000_000, total: 24_808_576 });
  assert.match(offer(p), /12 of 25 MB downloaded/);
  p.doc.getElementById("modal-close").click();
  job.push({ done: 20_000_000, total: 24_808_576 });
  await p.open();
  assert.match(offer(p), /20 of 25 MB downloaded/);
  await p.press("Stop");
  assert.equal(job.cancelled, "j1");
  p.s.more.embedder_partial = 20_000_000;
  await job.end("cancelled");
  assert.match(offer(p), /Stopped at 20 of 25 MB/);
  await p.press("Continue the download");
  p.s.more = {};
  await job.end("done");
  assert.equal(offer(p), "");
  assert.match(p.note(), /search model is ready/);
});

test("the search model: a failed download says why in plain words and can be tried again", async () => {
  for (const [line, says] of [["error: x failed (Max retries exceeded, getaddrinfo failed)", /no connection to huggingface\.co\. LocaLM keeps/],
                              ["error: [Errno 28] No space left on device", /not enough space/], ["error: embedding model 'x' download failed (503 Server Error.); lexical-only", /failed: 503 Server Error\. LocaLM keeps/], ["", /The download failed\. LocaLM keeps/]]) {
    const p = page({ more: { ...OFFER } }), job = jobOf(p);
    await p.open();
    await p.press("Download the search model (25 MB)");
    await job.end("failed", line);
    assert.match(offer(p), says);
    await p.press("Try again");
    assert.equal(p.asked("/api/rag/embedding/download").length, 2);
  }
});

test("the search model: a reason of the server is told without its commands", async () => {
  const p = page({ more: { ...OFFER } }), job = jobOf(p);
  await p.open();
  await p.press("Download the search model (25 MB)");
  await job.end("failed", "error: Network access is off. Turn it on, or turn on \"Allow model downloads while network access is off\", "
    + "in Settings > Server & network; or run: localm config net_mode ask (or: localm config net_allow_model_downloads true)");
  assert.match(offer(p), /Network access is off\. Turn it on, or turn on "Allow model downloads/);
  assert.doesNotMatch(offer(p), /localm config|\.\./);
});

test("the search model: a lost connection is no failure, and only an error line is a reason", async () => {
  const p = page({ more: { ...OFFER } }), job = jobOf(p);
  await p.open();
  await p.press("Download the search model (25 MB)");
  p.s.jobs = [{ id: "j1", kind: "embedding-model-download", status: "running" }];
  await job.end("disconnected", "Downloading the embedding model x: 12 of 25 MB");
  assert.match(offer(p), /The download is starting|of 25 MB downloaded/);
  await job.end("failed", "Downloading the embedding model x: 12 of 25 MB");
  assert.match(offer(p), /The download failed\. LocaLM/);
});

test("the search model: opened again, what the server says counts", async () => {
  const p = page({ more: { ...OFFER } }), job = jobOf(p);
  await p.open();
  await p.press("Download the search model (25 MB)");
  await job.end("failed", "error: x");
  p.doc.getElementById("modal-close").click();
  p.s.more = {};
  await p.open();
  assert.equal(offer(p), "");
});

test("the search model: a download that runs already is found, a stopped one is offered, Not now hides it", async () => {
  const running = page({ more: { ...OFFER }, jobs: [{ id: "j9", kind: "embedding-model-download", status: "running" }] }), job = jobOf(running);
  await running.open();
  assert.equal(job.id, "j9");
  const dismissed = page({ jobs: [{ id: "j8", kind: "embedding-model-download", status: "running" }] });
  jobOf(dismissed);
  await dismissed.open();
  assert.match(offer(dismissed), /The download is starting/, "a running download is shown after Not now, too");
  assert.ok(dismissed.labels().includes("Stop"));
  const p = page({ more: { ...OFFER, embedder_partial: 10_000_000 } });
  await p.open();
  assert.match(offer(p), /Stopped at 10 of 25 MB/);
  await p.press("Not now");
  assert.equal(offer(p), "");
  assert.deepEqual(p.asked("/v1/config").map(([m, , body]) => [m, body]), [["PATCH", { memory_search_offer: false }]]);
});

test("the search model: that Not now could not be kept is said", async () => {
  const p = page({ more: { ...OFFER }, refuse: { "PATCH /v1/config": [{ detail: "no" }, 500] } });
  await p.open();
  await p.press("Not now");
  assert.match(p.note(), /Your choice could not be saved: HTTP 500/);
});

test("the search model: without the Knowledge plugin the window installs it or turns it on, then offers the model", async () => {
  for (const [knowledge, label] of [["install", "Install the Knowledge plugin"], ["enable", "Turn on the Knowledge plugin"]]) {
    const p = page({ more: { can_download_embedder: false, embedder_missing: "bge-small-en-v1.5", knowledge } });
    await p.open();
    assert.match(offer(p), /memories in English by their meaning/);
    p.s.more = { ...OFFER };
    await p.press(label);
    assert.equal(p.asked(`/api/plugins/rag/${knowledge}`).length, 1);
    assert.ok(p.labels().includes("Download the search model (25 MB)"));
  }
  const without = page();
  await without.open();
  assert.equal(offer(without), "");
});
