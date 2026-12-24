import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages } from "./harness.mjs";

// loadApp's startup fetches resolve on a later microtask, so every test here is
// async and awaits a settle tick before it returns.
const settle = () => new Promise((r) => setTimeout(r, 0));

const NOTE = "Sessions in privacy mode are never recorded and never appear here.";

const PAYLOAD = {
  privacy_note: "Privacy-mode sessions are never recorded and never appear here.",
  projects: [
    {
      path: "/work/here", name: "here", available: true, current: true,
      sessions: [
        { id: "aaa111", title: "build a calculator", interrupted_at: null,
          turns: 4, total_tokens: 10, messages: 8, changed_files: 1 },
      ],
    },
    {
      path: "/work/elsewhere", name: "elsewhere", available: true, current: false,
      sessions: [
        { id: "bbb222", title: "write a csv parser", interrupted_at: null,
          turns: 2, total_tokens: 5, messages: 4, changed_files: 0 },
      ],
    },
    {
      path: "/work/vanished", name: "vanished", available: false, current: false,
      sessions: [
        { id: "ccc333", title: "an old experiment", interrupted_at: null,
          turns: 1, total_tokens: 1, messages: 2, changed_files: 0 },
      ],
    },
  ],
};

function boot(payload = PAYLOAD) {
  const posts = [];
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (opts.method && opts.method !== "GET") posts.push({ url: u, opts });
      const body = u.startsWith("/api/coder/dormant") ? payload : {};
      return {
        ok: true, status: 200, json: async () => body, text: async () => "",
        headers: { get: () => null },
      };
    },
  });
  return { window, posts };
}

const rail = (window) => window.document.getElementById("coder-session-list");
const texts = (window) =>
  [...rail(window).querySelectorAll(".coder-rail-head")].map((n) => n.textContent);

test("rail: past sessions from OTHER projects are listed, not only the current one", async () => {
  const { window } = boot();
  await settle();
  await window.refreshDormant();

  assert.deepEqual(texts(window), ["Past sessions here", "Other projects"],
    "with no live session there is no Open group, and both dormant groups render");

  const titles = [...rail(window).querySelectorAll(".coder-session-item .title")]
    .map((n) => n.textContent);
  assert.ok(titles.includes("build a calculator"), "the current project's past session");
  assert.ok(titles.includes("write a csv parser"), "another project's past session");

  const groups = [...rail(window).querySelectorAll(".coder-rail-project summary .title")]
    .map((n) => n.textContent);
  assert.deepEqual(groups, ["elsewhere", "vanished"],
    "other projects are collapsible groups, the current one is not");
});

test("rail: continuing another project's session uses THAT project, not the form's", async () => {
  const { window, posts } = boot();
  await settle();
  // The form points at a different project than the row clicked below.
  window.document.getElementById("setup-cwd").value = "/work/here";
  await window.refreshDormant();

  const row = [...rail(window).querySelectorAll(".coder-session-item.dormant")]
    .find((n) => n.querySelector(".title").textContent === "write a csv parser");
  assert.ok(row, "the other-project row rendered");
  row.onclick();
  await settle();

  const create = posts.find((p) => p.url.startsWith("/api/coder/sessions"));
  assert.ok(create, "clicking a past session starts one");
  const sent = JSON.parse(create.opts.body);
  assert.equal(sent.cwd, "/work/elsewhere",
    "started in the row's own project, not the one in the form");
  assert.equal(sent.resume_checkpoint_id, "bbb222",
    "and continues the session that was clicked");
  assert.equal(sent.resume, true);
});

test("rail: a session whose folder is gone is shown but not offered", async () => {
  const { window, posts } = boot();
  await settle();
  await window.refreshDormant();

  const row = [...rail(window).querySelectorAll(".coder-session-item.dormant")]
    .find((n) => n.querySelector(".title").textContent === "an old experiment");
  assert.ok(row, "the row is present rather than silently dropped");
  assert.ok(row.classList.contains("unavailable"));
  assert.equal(row.onclick, null, "no click handler - it would fail at the server");
  assert.match(row.title, /folder is missing/i, "and it says why");
  assert.equal(posts.length, 0);
});

test("rail: the privacy note is in the language of the page and shows on a NON-empty list", async () => {
  const { window } = boot();
  await settle();
  await window.refreshDormant();

  const note = window.document.getElementById("coder-rail-note");
  assert.equal(note.textContent, NOTE);
  assert.ok(rail(window).querySelectorAll(".coder-session-item").length > 0,
    "this arm must be the NON-empty one - a note that only appears on an empty "
    + "list reads as an excuse for a short list rather than a property");
});

test("rail: a failed dormant fetch leaves what is already shown alone", async () => {
  // The dormant fetch succeeds once, then fails. Assertions read the DOM.
  let fail = false;
  const { window } = loadApp({
    fetchImpl: async (url) => {
      const u = String(url);
      if (u.startsWith("/api/coder/dormant")) {
        if (fail) {
          return { ok: false, status: 500, json: async () => ({}),
                   text: async () => "", headers: { get: () => null } };
        }
        return { ok: true, status: 200, json: async () => PAYLOAD,
                 text: async () => "", headers: { get: () => null } };
      }
      return { ok: true, status: 200, json: async () => ({}), text: async () => "",
               headers: { get: () => null } };
    },
  });
  await settle();
  await window.refreshDormant();
  const before = rail(window).querySelectorAll(".coder-session-item").length;
  assert.ok(before > 0, "precondition: rows are on screen to lose");

  fail = true;
  await window.refreshDormant();

  assert.equal(rail(window).querySelectorAll(".coder-session-item").length, before,
    "a failed refresh must not clear the rail");
  assert.equal(window.document.getElementById("coder-rail-note").textContent,
    NOTE, "and the note stays with the list it describes");
});

test("rail: the side toggle persists the choice and reverts if the save fails", async () => {
  const { window, posts } = boot();
  await settle();
  const view = window.document.getElementById("view-coder");
  window.document.getElementById("coder-rail-flip").onclick();
  await settle();

  assert.equal(view.dataset.rail, "left", "flipped immediately");
  const patch = posts.find((p) => p.url === "/v1/config");
  assert.ok(patch && patch.opts.method === "PATCH", "and persisted");
  assert.equal(JSON.parse(patch.opts.body).coder_rail_side, "left",
    "as the SAME setting the Settings page edits, not a second one");
});

test("rail: a failed side save puts the rail back rather than lying about it", async () => {
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (u === "/v1/config" && opts.method === "PATCH") {
        return { ok: false, status: 500, json: async () => ({}),
                 text: async () => "", headers: { get: () => null } };
      }
      return { ok: true, status: 200, json: async () => ({ projects: [] }),
               text: async () => "", headers: { get: () => null } };
    },
  });
  await settle();
  const view = window.document.getElementById("view-coder");
  window.document.getElementById("coder-rail-flip").onclick();
  await settle();

  assert.equal(view.dataset.rail, undefined,
    "the unsaved flip was undone, so the screen matches what was stored");
});

test("rail: clicking the same dormant row twice reuses the session, not a second one", async () => {
  // Simulates the pre-fix backend too: every POST /api/coder/sessions
  // returns a DIFFERENT id, exactly as observed in the real bug report (six
  // clicks on one row, six different session ids). The fix must stop the
  // SECOND click from ever reaching this POST at all.
  let nextId = 1;
  const posts = [];
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (u === "/api/coder/sessions" && opts.method === "POST") {
        posts.push({ url: u, opts });
        const sent = JSON.parse(opts.body);
        return { ok: true, status: 200,
                 json: async () => ({
                   id: "sess" + nextId++, cwd: sent.cwd, resumed: true, notes: [],
                 }),
                 text: async () => "", headers: { get: () => null } };
      }
      const body = u.startsWith("/api/coder/dormant") ? PAYLOAD : {};
      return { ok: true, status: 200, json: async () => body, text: async () => "",
               headers: { get: () => null } };
    },
  });
  await settle();
  await window.refreshDormant();

  const row = () => [...rail(window).querySelectorAll(".coder-session-item.dormant")]
    .find((n) => n.querySelector(".title").textContent === "build a calculator");
  assert.ok(row(), "precondition: the dormant row is present");

  row().onclick();
  await settle();
  row().onclick();   // the row list is a snapshot - it still shows after being resumed
  await settle();
  row().onclick();
  await settle();

  assert.equal(posts.length, 1,
    `clicking an already-open session must not start another - got ${posts.length} POSTs`);
});

test("rail: a rapid double-click on a dormant row cannot race past the reuse check", async () => {
  // The reuse check above only sees an already-open session once its POST has
  // resolved and registerSession() has run - a click fired before that must
  // still not slip a second POST through.
  let resolvePost;
  const posts = [];
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (u === "/api/coder/sessions" && opts.method === "POST") {
        posts.push({ url: u, opts });
        const sent = JSON.parse(opts.body);
        await new Promise((res) => { resolvePost = res; });
        return { ok: true, status: 200,
                 json: async () => ({ id: "sessA", cwd: sent.cwd, resumed: true, notes: [] }),
                 text: async () => "", headers: { get: () => null } };
      }
      const body = u.startsWith("/api/coder/dormant") ? PAYLOAD : {};
      return { ok: true, status: 200, json: async () => body, text: async () => "",
               headers: { get: () => null } };
    },
  });
  await settle();
  await window.refreshDormant();

  const row = () => [...rail(window).querySelectorAll(".coder-session-item.dormant")]
    .find((n) => n.querySelector(".title").textContent === "build a calculator");
  row().onclick();
  await settle();
  row().onclick();   // fired while the first POST is still in flight
  await settle();
  resolvePost();
  await settle();

  assert.equal(posts.length, 1,
    `a click while the first POST was still in flight must not queue a second one - got ${posts.length}`);
});

test("rail: arriving at the coder view loads past sessions by itself", async () => {
  // loadAppWithPages, not loadApp: `onViewShown` is installed only by
  // pages/dispatch.js.
  const posts = [];
  const { window } = loadAppWithPages({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (opts.method && opts.method !== "GET") posts.push({ url: u, opts });
      const body = u.startsWith("/api/coder/dormant") ? PAYLOAD : {};
      return { ok: true, status: 200, json: async () => body,
               text: async () => "", headers: { get: () => null } };
    },
  });
  await settle();
  // refreshDormant() is not called here: arriving at the view must trigger it.
  window.onViewShown("coder");
  await settle();

  const titles = [...rail(window).querySelectorAll(".coder-session-item .title")]
    .map((n) => n.textContent);
  assert.ok(titles.includes("build a calculator"),
    "opening the coder view must populate the rail without any further input");
});

// Two saved conversations in the SAME project, which is what the folder-only
// match could not tell apart, plus one elsewhere.
const TWO_HERE = {
  privacy_note: "Privacy-mode sessions are never recorded and never appear here.",
  projects: [
    {
      path: "/work/here", name: "here", available: true, current: true,
      sessions: [
        { id: "aaa111", title: "build a calculator", interrupted_at: null,
          turns: 4, total_tokens: 10, messages: 8, changed_files: 1 },
        { id: "aaa222", title: "write the readme", interrupted_at: null,
          turns: 2, total_tokens: 5, messages: 4, changed_files: 0 },
      ],
    },
    {
      path: "/work/elsewhere", name: "elsewhere", available: true, current: false,
      sessions: [
        { id: "bbb222", title: "write a csv parser", interrupted_at: null,
          turns: 2, total_tokens: 5, messages: 4, changed_files: 0 },
      ],
    },
  ],
};

// Like boot(), but the POST answers the way the real server does: reporting
// WHICH saved conversation the new session holds. Without that field the client
// cannot tell one past session from another and every check here is vacuous.
function bootCheckpointAware(payload = TWO_HERE) {
  const posts = [];
  const deletes = [];
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (u === "/api/coder/sessions" && opts.method === "POST") {
        const sent = JSON.parse(opts.body);
        posts.push(sent);
        const cid = sent.resume_checkpoint_id || "fresh0";
        return {
          ok: true, status: 200,
          json: async () => ({
            id: "sess-" + cid, cwd: sent.cwd, checkpoint_id: cid,
            resumed: !!sent.resume, notes: [],
          }),
          text: async () => "", headers: { get: () => null },
        };
      }
      if (opts.method === "DELETE") {
        deletes.push(u);
        return { ok: true, status: 200, json: async () => ({}),
                 text: async () => "", headers: { get: () => null } };
      }
      const body = u.startsWith("/api/coder/dormant") ? payload : {};
      return { ok: true, status: 200, json: async () => body,
               text: async () => "", headers: { get: () => null } };
    },
  });
  return { window, posts, deletes };
}

const dormantTitles = (window) =>
  [...rail(window).querySelectorAll(".coder-session-item.dormant .title")]
    .map((n) => n.textContent);

const rowNamed = (window, title) =>
  [...rail(window).querySelectorAll(".coder-session-item.dormant")]
    .find((n) => n.querySelector(".title").textContent === title);

const modalButton = (window, label) =>
  [...window.document.getElementById("modal").querySelectorAll("button")]
    .find((b) => b.textContent === label);

test("rail: opening a DIFFERENT past session does not silently switch to the open one",
  async () => {
    // The reported bug: with one session open for a folder, clicking another of
    // that folder's past sessions reported "Already open - switched to it" and
    // activated the session already running, never loading the one clicked.
    const { window, posts, deletes } = bootCheckpointAware();
    await settle();
    await window.refreshDormant();

    rowNamed(window, "build a calculator").onclick();
    await settle();
    assert.equal(posts.length, 1);
    assert.equal(posts[0].resume_checkpoint_id, "aaa111");

    await window.refreshDormant();
    const other = rowNamed(window, "write the readme");
    assert.ok(other, "precondition: the other past session is still listed");
    other.onclick();
    await settle();

    // It must NOT have quietly joined the open session, and must NOT have
    // opened a second one behind the user's back either.
    assert.equal(posts.length, 1,
      "clicking a different past session must ask before ending the open one");
    assert.ok(modalButton(window, "End it and continue"),
      "the user must be told a session is already open, not silently switched");

    // Confirming ends the open session and continues the one actually clicked.
    modalButton(window, "End it and continue").click();
    await settle();
    await settle();
    assert.equal(deletes.length, 1, "the open session was not ended");
    assert.equal(posts.length, 2, "the clicked session was not opened");
    assert.equal(posts[1].resume_checkpoint_id, "aaa222",
      "the session that opened is not the one the user clicked");
  });

test("rail: re-clicking the session that is already open still reuses it", async () => {
  // THE LEAK GUARD at the client layer, with checkpoint ids present so the new
  // discrimination is actually exercised (the older reuse test's mock reports
  // no checkpoint id, so it passes through the unable-to-tell path instead).
  const { window, posts } = bootCheckpointAware();
  await settle();
  await window.refreshDormant();

  // Captured BEFORE the first click: the rail drops this row from "Past
  // sessions" the moment the session opens (next test), so the DOM node is no
  // longer findable by rowNamed() afterwards. `handler` simulates the stale
  // row a user's own click still reaches even though the rail has moved on.
  const handler = rowNamed(window, "build a calculator").onclick;
  handler();
  await settle();
  assert.equal(posts.length, 1);

  handler();
  await settle();
  handler();
  await settle();
  assert.equal(posts.length, 1,
    `re-opening the session already running must not start another - got ${posts.length} POSTs`);
  assert.ok(!modalButton(window, "End it and continue"),
    "the same conversation must JOIN the open session, not be offered a swap");
  assert.equal(window.document.getElementById("coder-cwd").textContent, "/work/here",
    "and the open session stays active");
});

test("rail: the session that is open is not also listed as a past session", async () => {
  // A session is checkpointed after every completed task, not only at close, so
  // its checkpoint is on disk while it is still running and the dormant listing
  // returns it like any other - it appeared under both "Open" and "Past
  // sessions here" at the same time.
  const { window } = bootCheckpointAware();
  await settle();
  await window.refreshDormant();
  assert.deepEqual(dormantTitles(window),
    ["build a calculator", "write the readme", "write a csv parser"],
    "precondition: all three start out listed as past sessions");

  rowNamed(window, "build a calculator").onclick();
  await settle();
  await window.refreshDormant();

  assert.ok(texts(window).includes("Open"), "the live session is listed as open");
  assert.deepEqual(dormantTitles(window), ["write the readme", "write a csv parser"],
    "the session that is currently open must not also be offered as a past one");
});

test("rail: an other-project group disappears when its only session is open",
  async () => {
    // The count in the group summary and the group's own presence both have to
    // follow the filter, or an empty "Other projects" group is left behind.
    const { window } = bootCheckpointAware();
    await settle();
    await window.refreshDormant();
    assert.ok(texts(window).includes("Other projects"));

    rowNamed(window, "write a csv parser").onclick();
    await settle();
    await window.refreshDormant();

    assert.ok(!texts(window).includes("Other projects"),
      "an other-project group whose only session is now open must not be shown");
    assert.ok(!dormantTitles(window).includes("write a csv parser"));
  });

// Records every request; a DELETE answers with `deleteStatus` and, on a
// failure, a detail string as the real server does.
function bootDeletable({ deleteStatus = 200, detail = "" } = {}) {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      const method = opts.method || "GET";
      if (method !== "GET") calls.push({ url: u, method, body: opts.body });
      if (method === "DELETE") {
        const ok = deleteStatus < 400;
        return { ok, status: deleteStatus, statusText: ok ? "OK" : "Conflict",
                 json: async () => (ok ? {} : { detail }),
                 text: async () => "", headers: { get: () => null } };
      }
      const body = u.startsWith("/api/coder/dormant") ? PAYLOAD : {};
      return { ok: true, status: 200, json: async () => body,
               text: async () => "", headers: { get: () => null } };
    },
  });
  return { window, calls };
}

const delButton = (node) => node.querySelector("button.coder-rail-del");

test("rail: a past session's delete button is a labelled button on the row", async () => {
  const { window } = bootDeletable();
  await settle();
  await window.refreshDormant();
  for (const row of rail(window).querySelectorAll(".coder-session-item.dormant")) {
    const btn = delButton(row);
    assert.ok(btn, "every past-session row has a delete button, folder missing or not");
    assert.equal(btn.tagName, "BUTTON");
    assert.equal(btn.getAttribute("aria-label"), "Delete this saved session");
  }
});

test("rail: deleting a past session sends its project and id, and does not resume it",
  async () => {
    const { window, calls } = bootDeletable();
    await settle();
    await window.refreshDormant();

    delButton(rowNamed(window, "write a csv parser")).click();
    await settle();
    assert.equal(calls.length, 0, "nothing is sent before the user confirms");
    modalButton(window, "Delete").click();
    await settle();
    await settle();

    assert.ok(!calls.some((c) => c.url.startsWith("/api/coder/sessions")),
      "the click on the delete button reached the row and resumed the session");
    const del = calls.filter((c) => c.method === "DELETE");
    assert.equal(del.length, 1);
    assert.equal(del[0].url, "/api/coder/checkpoints");
    assert.deepEqual(JSON.parse(del[0].body),
      { cwd: "/work/elsewhere", checkpoint_id: "bbb222" },
      "the delete names the row's own project and checkpoint");
  });

test("rail: cancelling the confirmation deletes nothing", async () => {
  const { window, calls } = bootDeletable();
  await settle();
  await window.refreshDormant();
  delButton(rowNamed(window, "build a calculator")).click();
  await settle();
  modalButton(window, "Cancel").click();
  await settle();
  assert.equal(calls.length, 0);
  assert.ok(rowNamed(window, "build a calculator"), "the row is still listed");
});

test("rail: a refused delete shows the server's reason and keeps the row", async () => {
  const detail = "This conversation is open in a live coder session.";
  const { window } = bootDeletable({ deleteStatus: 409, detail });
  await settle();
  await window.refreshDormant();
  delButton(rowNamed(window, "build a calculator")).click();
  await settle();
  modalButton(window, "Delete").click();
  await settle();
  await settle();
  const toastEl = window.document.getElementById("toast");
  assert.match(toastEl.textContent, /open in a live coder session/);
  assert.ok(toastEl.className.includes("error"));
  assert.ok(rowNamed(window, "build a calculator"), "a failed delete must not drop the row");
});

test("rail: removing a project sends its path and does not toggle the group", async () => {
  const { window, calls } = bootDeletable();
  await settle();
  await window.refreshDormant();

  const group = [...rail(window).querySelectorAll(".coder-rail-project")]
    .find((g) => g.querySelector("summary .title").textContent === "vanished");
  assert.ok(group, "precondition: the project group rendered");
  const btn = delButton(group.querySelector("summary"));
  assert.ok(btn, "the project group has a remove button");
  assert.equal(btn.getAttribute("aria-label"), "Remove this project and its saved sessions");
  btn.click();
  await settle();
  assert.equal(group.open, false, "the remove click toggled the group open");
  modalButton(window, "Remove project").click();
  await settle();
  await settle();

  const del = calls.filter((c) => c.method === "DELETE");
  assert.equal(del.length, 1);
  assert.equal(del[0].url, "/api/coder/projects");
  assert.deepEqual(JSON.parse(del[0].body), { path: "/work/vanished" });
});

test("rail: the current project's heading also offers removing it", async () => {
  const { window, calls } = bootDeletable();
  await settle();
  await window.refreshDormant();
  const head = [...rail(window).querySelectorAll(".coder-rail-head")]
    .find((h) => h.textContent === "Past sessions here");
  delButton(head).click();
  await settle();
  modalButton(window, "Remove project").click();
  await settle();
  await settle();
  const del = calls.filter((c) => c.method === "DELETE");
  assert.deepEqual(del.map((c) => [c.url, JSON.parse(c.body)]),
    [["/api/coder/projects", { path: "/work/here" }]]);
});
