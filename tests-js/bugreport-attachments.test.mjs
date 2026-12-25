// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const PNG_URL = "data:image/png;base64,iVBORw0KGgo=";

function reply(body, status = 200) {
  return { ok: status < 400, status, statusText: "x", text: async () => "", json: async () => body };
}

// A fetch stub that plays the server's side of the attachment routes.
function makeFetch(log, { capability, imageSendable = false, textSendable = true, review = null, listed = [], refuseReplace = false, listGate = null } = {}) {
  let n = 0;
  return async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    const body = opts.body ? JSON.parse(opts.body) : null;
    log.push({ url: u, method, body });
    if (u === "/api/bug-report/attachments/capability") {
      return reply(capability || { text: true, images: false, reason: "wait for the server",
        max_files: 5 });
    }
    if (u.startsWith("/api/bug-report/attachments?group=") && method === "GET") {
      if (listGate) await listGate;
      return reply({ files: listed });
    }
    if (u === "/api/bug-report/attachments" && method === "POST") {
      if (body.name.startsWith("bad")) return reply({ detail: "not a type that can be attached" }, 400);
      if (body.replaces && refuseReplace) return reply({ detail: "too many files in this report" }, 400);
      n += 1;
      const image = /\.(png|jpe?g)$/.test(body.name);
      return reply({
        id: "id" + n, name: body.name, kind: image ? "image" : "text",
        mime: image ? "image/png" : "text/plain", bytes: 12, redactions: image ? 0 : 2,
        note: image ? "picture details were removed" : "secret-named values were replaced",
        sendable: image ? imageSendable : textSendable,
        reason: (image ? imageSendable : textSendable) ? "" : "wait for the server",
        preview: image ? PNG_URL : '{"note": "hello"}', sha256: "0".repeat(64),
      });
    }
    if (u.startsWith("/api/bug-report/attachments/") && method === "DELETE") {
      return reply({ dropped: true });
    }
    if (u === "/api/feedback") {
      return reply({ saved: true, filename: "suggestion-x.md", path: "/h/suggestion-x.md",
        maintainer: "o@e.example", ...(review || {}) });
    }
    if (u === "/api/bug-report") {
      return reply({ saved: true, filename: "bug-x.md", path: "/h/bug-x.md", maintainer: "o@e.example",
        ...(review || {}) });
    }
    return reply({ models: [], active: "", conversations: [], plugins: [] });
  };
}

const file = (name, text = "x") => ({
  name, arrayBuffer: async () => new TextEncoder().encode(text).buffer,
});

async function flush() {
  for (let i = 0; i < 4; i++) await new Promise((r) => setTimeout(r, 0));
}

function load(opts) {
  const log = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(log, opts) });
  return { window, doc: window.document, log };
}

const posts = (log) => log.filter((c) => c.url === "/api/bug-report/attachments" && c.method === "POST");

test("a picked file is cleaned by the server and listed with its preview and the warning", async () => {
  const { window, doc, log } = load();
  await flush();
  const input = doc.getElementById("bug-attach-input");
  Object.defineProperty(input, "files", { value: [file("flow.json", '{"a": 1}')], configurable: true });
  input.dispatchEvent(new window.Event("change"));
  await flush();
  assert.equal(posts(log).length, 1);
  assert.equal(posts(log)[0].body.name, "flow.json");
  assert.equal(window.atob(posts(log)[0].body.data_b64), '{"a": 1}');
  const row = doc.querySelector("#bug-attach-list .bug-attach-row");
  assert.ok(row, "a row is listed");
  assert.match(row.textContent, /flow\.json/);
  assert.match(row.textContent, /2 values replaced/);
  assert.match(row.querySelector("pre").textContent, /"note": "hello"/);
  assert.equal(doc.getElementById("bug-attach-warning").hidden, false);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id1"]);
});

test("a pasted picture and a dropped file are staged", async () => {
  const { window, doc, log } = load();
  await flush();
  const card = doc.getElementById("sec-bugreport");
  const paste = new window.Event("paste", { bubbles: true, cancelable: true });
  paste.clipboardData = { files: [file("image.png", "pixels")] };
  card.dispatchEvent(paste);
  await flush();
  const drop = new window.Event("drop", { bubbles: true, cancelable: true });
  drop.dataTransfer = { files: [file("notes.txt", "hello")], types: ["Files"] };
  card.dispatchEvent(drop);
  await flush();
  assert.equal(paste.defaultPrevented, true);
  assert.deepEqual(posts(log).map((c) => c.body.name), ["image.png", "notes.txt"]);
  assert.equal(window.bugAttachmentIds().length, 2);
});

test("a file the server refuses is not listed and the reason is shown", async () => {
  const { window, doc, log } = load();
  await flush();
  await window.stageFiles([file("bad.zip")]);
  await flush();
  assert.equal(posts(log).length, 1);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), []);
  assert.match(doc.body.textContent, /not a type that can be attached/);
});

test("a sixth file is not sent to the server", async () => {
  const { window, log } = load();
  await flush();
  for (let i = 0; i < 6; i++) await window.stageFiles([file(`f${i}.txt`)]);
  assert.equal(posts(log).length, 5);
  assert.equal(window.bugAttachmentIds().length, 5);
});

test("Remove deletes the staged file on the server and drops the row", async () => {
  const { window, doc, log } = load();
  await flush();
  await window.stageFiles([file("a.txt")]);
  doc.querySelector("#bug-attach-list .bug-attach-row .actions button:last-child").click();
  await flush();
  assert.ok(log.some((c) => c.method === "DELETE" && c.url.endsWith("/id1")));
  assert.deepEqual(Array.from(window.bugAttachmentIds()), []);
  assert.equal(doc.querySelectorAll("#bug-attach-list .bug-attach-row").length, 0);
  assert.equal(doc.getElementById("bug-attach-warning").hidden, true);
});

test("Save report sends the staged ids and clears the list once the report is saved", async () => {
  const { window, doc, log } = load();
  await flush();
  await window.stageFiles([file("flow.json")]);
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-send").click();
  await flush();
  const save = log.find((c) => c.url === "/api/bug-report");
  assert.deepEqual(save.body.attachment_ids, ["id1"]);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), []);
  assert.equal(doc.querySelectorAll("#bug-attach-list .bug-attach-row").length, 0);
});

test("a report with no files sends an empty id list", async () => {
  const { doc, log } = load();
  await flush();
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-send").click();
  await flush();
  assert.deepEqual(log.find((c) => c.url === "/api/bug-report").body.attachment_ids, []);
});

test("a picture that cannot be sent yet blocks the save, names the file and stays listed", async () => {
  const { window, doc, log } = load();
  await flush();
  await window.stageFiles([file("shot.png")]);
  const row = doc.querySelector("#bug-attach-list .bug-attach-row");
  assert.match(row.textContent, /Cannot be sent yet: wait for the server/);
  assert.ok(row.querySelector("img.bug-attach-thumb"), "the cleaned picture is shown");
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-send").click();
  await flush();
  assert.equal(log.filter((c) => c.url === "/api/bug-report").length, 0, "nothing was saved");
  assert.match(doc.body.textContent, /Remove the files that cannot be sent yet: shot\.png/);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id1"]);
});

test("a preview that is not a safe picture data URL is never put in an img", async () => {
  const log = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    log.push({ url: u });
    if (u === "/api/bug-report/attachments" && opts.method === "POST") {
      return reply({ id: "x1", name: "evil.png", kind: "image", mime: "image/png", bytes: 3,
        redactions: 0, note: "", sendable: true, reason: "",
        preview: "javascript:alert(1)", sha256: "0".repeat(64) });
    }
    return reply({ models: [], active: "", conversations: [], plugins: [] });
  };
  const { window } = loadAppWithPages({ fetchImpl });
  await flush();
  await window.stageFiles([file("evil.png")]);
  assert.equal(window.document.querySelectorAll("#bug-attach-list img").length, 0);
});

test("black out: the edited picture is staged in place of the old one", async () => {
  const { window, log } = load();
  await flush();
  await window.stageFiles([file("shot.png")]);
  const fills = [];
  const ctx = { drawImage() {}, fillStyle: "", fillRect: (...a) => fills.push(a) };
  const canvas = { width: 0, height: 0, getContext: () => ctx, toDataURL: () => "data:image/png;base64,QUJD" };
  const out = await window.applyBlackout("id1", [{ x: 1, y: 2, w: 30, h: 10 }], {
    loadImage: async () => ({ naturalWidth: 100, naturalHeight: 50 }),
    makeCanvas: () => canvas,
  });
  assert.equal(canvas.width, 100);
  assert.equal(canvas.height, 50);
  assert.deepEqual(fills, [[1, 2, 30, 10]]);
  assert.equal(ctx.fillStyle, "#000");
  const sent = posts(log).at(-1);
  assert.equal(sent.body.name, "shot.png");
  assert.equal(sent.body.data_b64, "QUJD");
  assert.equal(sent.body.replaces, "id1", "the server swaps the old file for the new one in one step");
  assert.equal(log.filter((c) => c.method === "DELETE").length, 0, "no separate delete is made");
  assert.equal(out.id, "id2");
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id2"]);
});

function drawOnPicture(window, doc) {
  window.HTMLElement.prototype.getBoundingClientRect = () => ({ left: 0, top: 0, width: 100, height: 50 });
  const layer = doc.querySelector(".bug-attach-editor-layer");
  const down = new window.Event("pointerdown", { bubbles: true });
  Object.assign(down, { clientX: 0, clientY: 0 });
  layer.dispatchEvent(down);
  const up = new window.Event("pointerup", { bubbles: true });
  Object.assign(up, { clientX: 50, clientY: 20 });
  layer.dispatchEvent(up);
}

test("black out: when the server refuses the copy the old picture stays staged and the editor stays open", async () => {
  const log = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(log, { refuseReplace: true }) });
  const doc = window.document;
  await flush();
  await window.stageFiles([file("shot.png")]);
  const ctx = { drawImage() {}, fillStyle: "", fillRect() {} };
  window.setBlackoutIo({
    loadImage: async () => ({ naturalWidth: 100, naturalHeight: 50 }),
    makeCanvas: () => ({ width: 0, height: 0, getContext: () => ctx, toDataURL: () => "data:image/png;base64,QUJD" }),
  });
  doc.querySelector("#bug-attach-list .bug-attach-row .actions button").click();
  assert.ok(doc.querySelector(".bug-attach-editor"), "the editor opens");
  drawOnPicture(window, doc);
  doc.querySelector(".bug-attach-editor .btn-primary").click();
  await flush();
  assert.ok(doc.querySelector(".bug-attach-editor"), "the editor is still open after a refusal");
  assert.equal(doc.querySelector(".bug-attach-editor .btn-primary").disabled, false);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id1"], "the original is still the staged one");
  assert.match(doc.body.textContent, /too many files in this report/);
});

test("black out: when the copy is accepted the editor closes", async () => {
  const { window, doc } = load();
  await flush();
  await window.stageFiles([file("shot.png")]);
  const ctx = { drawImage() {}, fillStyle: "", fillRect() {} };
  window.setBlackoutIo({
    loadImage: async () => ({ naturalWidth: 100, naturalHeight: 50 }),
    makeCanvas: () => ({ width: 0, height: 0, getContext: () => ctx, toDataURL: () => "data:image/png;base64,QUJD" }),
  });
  doc.querySelector("#bug-attach-list .bug-attach-row .actions button").click();
  drawOnPicture(window, doc);
  doc.querySelector(".bug-attach-editor .btn-primary").click();
  await flush();
  assert.equal(doc.querySelector(".bug-attach-editor"), null);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id2"]);
});

test("after a page reload the files still staged on the server are listed again and can be removed", async () => {
  const listed = [{ id: "kept1", name: "old.txt", kind: "text", mime: "text/plain", bytes: 5, redactions: 0,
    note: "nothing needed replacing", sendable: true, reason: "", preview: "hello", sha256: "1".repeat(64) }];
  const { window, doc, log } = load({ listed });
  await flush();
  assert.deepEqual(Array.from(window.bugAttachmentIds()), [], "nothing is asked while the page loads");
  doc.getElementById("sec-bugreport").dispatchEvent(new window.Event("focusin", { bubbles: true }));
  await flush();
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["kept1"]);
  assert.match(doc.querySelector("#bug-attach-list").textContent, /old\.txt/);
  assert.equal(log.filter((c) => c.url === "/api/bug-report/attachments?group=bug").length, 1);
  doc.querySelector("#bug-attach-list .bug-attach-row .actions button:last-child").click();
  await flush();
  assert.ok(log.some((c) => c.method === "DELETE" && c.url.endsWith("/kept1")));
});

test("the review box shows only the pictures whose line is still in the report text", async () => {
  const { window, doc } = load();
  await flush();
  const area = window.createAttachmentArea("bug", "sec-bugreport");
  const one = { name: "a.png", src: PNG_URL, sha256: "a".repeat(64) };
  const two = { name: "b.png", src: PNG_URL, sha256: "b".repeat(64) };
  area.showReview([one, two]);
  const box = doc.getElementById("bug-review-files");
  assert.equal(box.querySelectorAll("img").length, 2);
  area.refreshReview(`text\n- b.png (image/png, 10 bytes, sha256 ${"b".repeat(64)}, uploaded when the report is sent)\n`);
  assert.deepEqual(Array.from(box.querySelectorAll("img")).map((i) => i.alt), ["b.png"]);
  area.refreshReview("no picture lines left");
  assert.equal(box.hidden, true);
});

test("nothing about a file reaches the console", async () => {
  const { window } = load();
  await flush();
  const seen = [];
  for (const level of ["log", "info", "warn", "error", "debug"]) {
    window.console[level] = (...args) => seen.push(args.map(String).join(" "));
  }
  await window.stageFiles([file("flow.json", "SECRET-FILE-CONTENT"), file("shot.png")]);
  assert.deepEqual(seen.filter((s) => /SECRET-FILE-CONTENT|base64|iVBOR|U0VDUkVU/.test(s)), []);
});

test("loading the card makes no request at all; the staged files are asked for when the card is first used", async () => {
  const { log } = load();
  await flush();
  assert.deepEqual(log.map((c) => c.url).filter((u) => /bug-?report|attachment/i.test(u)), []);
});

test("the hint names the limit of 5 files", async () => {
  const { doc } = load();
  await flush();
  assert.match(doc.getElementById("bug-attach-hint").textContent, /Up to 5 files/);
});

const REVIEW = { report_markdown: "# localm bug report: x", report_sha256: "a".repeat(64),
  files_folder: "/h/bug-x.attachments",
  sections: [{ heading: "# localm bug report: x", text: "", place: "issue", fenced: false }] };

test("the hint and the button of a staged file follow the language of the page", async () => {
  const log = [];
  const base = makeFetch(log);
  const german = { "settings.bug.attach.hint": "Höchstens {max}.", "settings.bug.attach.remove": "Entfernen" };
  const { window } = loadAppWithPages({
    fetchImpl: async (url, opts) => String(url).includes("/i18n/de.json") ? reply(german) : base(url, opts),
  });
  const doc = window.document;
  await flush();
  await stageOn(window, doc, "bug", "a.txt");
  assert.equal(await window.applyLanguage("de"), true);
  for (const card of ["bug", "feedback", "suggestion"]) {
    assert.equal(doc.getElementById(`${card}-attach-hint`).textContent, "Höchstens 5.");
  }
  assert.match(doc.getElementById("bug-attach-list").textContent, /Entfernen/);
});

test("the review step shows the pictures that will be uploaded and the folder note", async () => {
  const { window, doc } = load({ imageSendable: true, review: REVIEW });
  await flush();
  await window.stageFiles([file("shot.png")]);
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-upload").click();
  await flush();
  const box = doc.getElementById("bug-review-files");
  assert.equal(box.hidden, false);
  const imgs = box.querySelectorAll("img");
  assert.equal(imgs.length, 1);
  assert.equal(imgs[0].getAttribute("src"), PNG_URL);
  assert.equal(imgs[0].alt, "shot.png");
  assert.match(box.textContent, /uploaded with the report/);
  assert.match(doc.getElementById("bug-result").textContent, /\/h\/bug-x\.attachments/);
  assert.match(doc.getElementById("bug-result").textContent, /attach them yourself/);
});

test("the review step hides the pictures box when the report has no pictures and again when it is closed", async () => {
  const { window, doc } = load({ imageSendable: true, review: { ...REVIEW, files_folder: undefined } });
  await flush();
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-upload").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-files").hidden, true);
  assert.doesNotMatch(doc.getElementById("bug-result").textContent, /attach them yourself/);
  await window.stageFiles([file("shot.png")]);
  doc.getElementById("bug-upload").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-files").hidden, false);
  doc.getElementById("bug-cancel-send").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-files").hidden, true);
  assert.equal(doc.getElementById("bug-review-files").children.length, 0);
});

test("a picture that is not a safe data URL is never put in the review step", async () => {
  const { window, doc } = load();
  await flush();
  window.showReviewFiles([{ name: "x", src: "javascript:alert(1)" }, { name: "y", src: "https://e.example/p.png" }]);
  const box = doc.getElementById("bug-review-files");
  assert.equal(box.hidden, true);
  assert.equal(box.querySelectorAll("img").length, 0);
});

async function stageOn(window, doc, kind, name, text = "x") {
  const input = doc.getElementById(`${kind}-attach-input`);
  Object.defineProperty(input, "files", { value: [file(name, text)], configurable: true });
  input.dispatchEvent(new window.Event("change"));
  await flush();
}

const saveCalls = (log, url) => log.filter((c) => c.url === url && c.method === "POST");

for (const kind of ["feedback", "suggestion"]) {
  test(`${kind}: a picked file is cleaned by the server and listed in this card only`, async () => {
    const { window, doc, log } = load();
    await flush();
    await stageOn(window, doc, kind, "flow.json", '{"a": 1}');
    assert.equal(posts(log).length, 1);
    const row = doc.querySelector(`#${kind}-attach-list .bug-attach-row`);
    assert.ok(row);
    assert.match(row.textContent, /flow\.json/);
    assert.equal(doc.querySelectorAll("#bug-attach-list .bug-attach-row").length, 0);
    const other = kind === "feedback" ? "suggestion" : "feedback";
    assert.equal(doc.querySelectorAll(`#${other}-attach-list .bug-attach-row`).length, 0);
  });

  test(`${kind}: Save sends the staged ids and clears the list`, async () => {
    const { window, doc, log } = load();
    await flush();
    await stageOn(window, doc, kind, "flow.json");
    doc.getElementById(`${kind}-text`).value = "Please add X";
    doc.getElementById(`${kind}-save`).click();
    await flush();
    const save = saveCalls(log, "/api/feedback")[0];
    assert.deepEqual(save.body.attachment_ids, ["id1"]);
    assert.equal(save.body.kind, kind);
    assert.equal(doc.querySelectorAll(`#${kind}-attach-list .bug-attach-row`).length, 0);
  });

  test(`${kind}: a picture that cannot be sent yet blocks the save and stays listed`, async () => {
    const { window, doc, log } = load();
    await flush();
    await stageOn(window, doc, kind, "shot.png");
    assert.match(doc.querySelector(`#${kind}-attach-list`).textContent, /Cannot be sent yet/);
    doc.getElementById(`${kind}-text`).value = "Please add X";
    doc.getElementById(`${kind}-save`).click();
    await flush();
    assert.equal(saveCalls(log, "/api/feedback").length, 0);
    assert.match(doc.body.textContent, /Remove the files that cannot be sent yet: shot\.png/);
    assert.equal(doc.querySelectorAll(`#${kind}-attach-list .bug-attach-row`).length, 1);
  });

  test(`${kind}: the review step shows the pictures and the folder note, and closing it hides them`, async () => {
    const { window, doc } = load({ imageSendable: true,
      review: { report_markdown: "# Idea", report_sha256: "a".repeat(64), files_folder: "/h/s.attachments" } });
    await flush();
    window.setFeedbackUpload(true);
    await stageOn(window, doc, kind, "shot.png");
    doc.getElementById(`${kind}-text`).value = "Please add X";
    doc.getElementById(`${kind}-upload`).click();
    await flush();
    const box = doc.getElementById(`${kind}-review-files`);
    assert.equal(box.hidden, false);
    assert.equal(box.querySelectorAll("img").length, 1);
    assert.match(doc.getElementById(`${kind}-result`).textContent, /\/h\/s\.attachments/);
    assert.equal(doc.getElementById(`${kind}-attach-pick`).disabled, true, "no new files during review");
    doc.getElementById(`${kind}-cancel`).click();
    await flush();
    assert.equal(box.hidden, true);
    assert.equal(doc.getElementById(`${kind}-attach-pick`).disabled, false);
  });

  test(`${kind}: dropping a file on the card stages it there`, async () => {
    const { window, doc, log } = load();
    await flush();
    const card = doc.getElementById(`sec-${kind}`);
    const ev = new window.Event("drop", { bubbles: true, cancelable: true });
    ev.dataTransfer = { files: [file("flow.json")], types: ["Files"] };
    card.dispatchEvent(ev);
    await flush();
    assert.equal(posts(log).length, 1);
    assert.equal(doc.querySelectorAll(`#${kind}-attach-list .bug-attach-row`).length, 1);
  });
}

test("each card names itself when it stages a file, so the cards do not share limits", async () => {
  const { window, doc, log } = load();
  await flush();
  await window.stageFiles([file("a.json")]);
  await stageOn(window, doc, "feedback", "b.json");
  await stageOn(window, doc, "suggestion", "c.json");
  assert.deepEqual(posts(log).map((c) => c.body.group), ["bug", "feedback", "suggestion"]);
});

test("black out: a picture removed while its blackout is being saved does not come back", async () => {
  const { window, log } = load();
  await flush();
  await window.stageFiles([file("shot.png")]);
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const ctx = { drawImage() {}, fillStyle: "", fillRect() {} };
  const canvas = { width: 0, height: 0, getContext: () => ctx, toDataURL: () => "data:image/png;base64,QUJD" };
  const pending = window.applyBlackout("id1", [{ x: 1, y: 2, w: 30, h: 10 }], {
    loadImage: async () => { await gate; return { naturalWidth: 100, naturalHeight: 50 }; },
    makeCanvas: () => canvas,
  });
  await window.removeBugAttachment("id1");
  release();
  const out = await pending;
  assert.equal(out, null);
  assert.deepEqual(Array.from(window.bugAttachmentIds()), []);
  assert.ok(log.some((c) => c.method === "DELETE" && c.url.endsWith("/id2")), "the copy made for the removed picture is dropped");
});

test("a file removed while the staged list is still loading does not come back", async () => {
  let open;
  const listGate = new Promise((resolve) => { open = resolve; });
  const listed = [{ id: "kept1", name: "old.txt", kind: "text", mime: "text/plain", bytes: 5, redactions: 0,
    note: "", sendable: true, reason: "", preview: "hello", sha256: "1".repeat(64) }];
  const { window, doc } = load({ listed, listGate });
  await flush();
  doc.getElementById("sec-bugreport").dispatchEvent(new window.Event("focusin", { bubbles: true }));
  await flush();
  await window.removeBugAttachment("kept1");
  open();
  await flush();
  assert.deepEqual(Array.from(window.bugAttachmentIds()), []);
  assert.equal(doc.querySelectorAll("#bug-attach-list .bug-attach-row").length, 0);
});

const piclines = (digest, name = "a.png") =>
  `- ${name} (image/png, 10 bytes, sha256 ${digest}, uploaded when the report is sent)`;

test("the review keeps a picture only when its whole line is still in the text, the rule the server applies", async () => {
  const { window, doc } = load();
  await flush();
  const area = window.createAttachmentArea("bug", "sec-bugreport");
  const a = "a".repeat(64);
  const b = "b".repeat(64);
  const c = "c".repeat(64);
  const d = "d".repeat(64);
  const e = "e".repeat(64);
  area.showReview([{ name: "a.png", src: PNG_URL, sha256: a }, { name: "b.png", src: PNG_URL, sha256: b },
    { name: "c.png", src: PNG_URL, sha256: c }, { name: "d.png", src: PNG_URL, sha256: d },
    { name: "e.png", src: PNG_URL, sha256: e }]);
  const text = [piclines(a), `- b.png (image/png, 10 bytes, sha256 ${b}, edited by hand)`,
    `note: sha256 ${c} was here`, `${piclines(d, "d.png")} and more words`].join("\n") + `\u2028${piclines(e, "e.png")}`;
  area.refreshReview(text);
  assert.deepEqual(Array.from(doc.getElementById("bug-review-files").querySelectorAll("img")).map((i) => i.alt),
    ["a.png", "e.png"]);
});

test("the blackout editor closes on Escape and gives the focus back", async () => {
  const { window, doc } = load({ imageSendable: true, capability: { text: true, images: true, max_files: 5 } });
  await flush();
  await window.stageFiles([file("shot.png")]);
  const opener = doc.querySelector("#bug-attach-list .actions button");
  opener.focus();
  opener.click();
  const overlay = doc.querySelector(".bug-attach-editor");
  assert.ok(overlay, "the editor opened");
  assert.equal(doc.activeElement, overlay.querySelector(".btn-primary"), "focus went in");
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal(doc.querySelector(".bug-attach-editor"), null, "Escape closed it");
  assert.equal(doc.activeElement, opener, "focus came back");
  opener.click();
  doc.querySelector(".bug-attach-editor .btn-secondary:last-child").click();
  assert.equal(doc.querySelector(".bug-attach-editor"), null);
  assert.equal(doc.activeElement, opener);
});

test("a picture listed after a reload says it was not checked yet", async () => {
  const listed = [{ id: "p1", name: "shot.png", kind: "image", mime: "image/png", bytes: 5, redactions: 0,
    note: "", sendable: true, checked: false, reason: "", preview: PNG_URL, sha256: "d".repeat(64) }];
  const { window, doc } = load({ listed });
  await flush();
  doc.getElementById("sec-bugreport").dispatchEvent(new window.Event("focusin", { bubbles: true }));
  await flush();
  assert.match(doc.querySelector("#bug-attach-list .bug-attach-row").textContent, /Not checked yet/);
});

test("when a picture cannot be sent one button leaves it out and carries on with what the person pressed", async () => {
  const { window, doc } = load();
  await flush();
  await window.stageFiles([file("shot.png"), file("notes.txt", "hello")]);
  assert.ok(window.bugAttachmentsBlocked());
  let again = 0;
  window.offerBugLeaveOut(() => { again += 1; });
  const go = doc.querySelector("#bug-attach-list .actions .btn-primary");
  assert.ok(go, "the button is offered");
  assert.match(go.textContent, /Leave out/);
  go.click();
  await flush();
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id2"], "only the file that cannot be sent is gone");
  assert.equal(again, 1, "the action is run again");
  assert.equal(doc.querySelector("#bug-attach-list .actions .btn-primary"), null);
});

test("pressing save with a picture that cannot be sent offers the button on the card", async () => {
  const { window, doc } = load();
  await flush();
  await window.stageFiles([file("shot.png")]);
  doc.getElementById("bug-desc").value = "x";
  doc.getElementById("bug-upload").click();
  await flush();
  assert.ok(doc.querySelector("#bug-attach-list .actions .btn-primary"), "the button is on the card");
});

test("the review lists a text file in its cleaned form and keeps it only while its line is in the text", async () => {
  const { window, doc } = load();
  await flush();
  const area = window.createAttachmentArea("bug", "sec-bugreport");
  const d = "d".repeat(64);
  area.showReview([{ name: "run.log", kind: "text", text: "line one\nline two", sha256: d }]);
  const box = doc.getElementById("bug-review-files");
  assert.equal(box.hidden, false);
  const details = box.querySelector("details");
  assert.equal(details.querySelector("summary").textContent, "run.log");
  assert.equal(details.querySelector("pre").textContent, "line one\nline two");
  area.refreshReview(`- run.log (text/plain, 20 bytes, sha256 ${d}, uploaded when the report is sent)`);
  assert.equal(box.querySelectorAll("details").length, 1);
  area.refreshReview("the line was taken out");
  assert.equal(box.hidden, true);
});

test("the staged files for the review are a picture with its data URL and a text file with its cleaned text", async () => {
  const { window } = load({ imageSendable: true, capability: { text: true, images: true, max_files: 5 } });
  await flush();
  await window.stageFiles([file("shot.png"), file("run.log", "x")]);
  const files = window.stagedFiles();
  assert.deepEqual(Array.from(files, (f) => [f.name, f.kind]), [["shot.png", "image"], ["run.log", "text"]]);
  assert.equal(files[0].src, PNG_URL);
  assert.equal(files[1].text, '{"note": "hello"}');
});

test("when the server takes no text files one button leaves them out, as for a picture", async () => {
  const { window, doc } = load({ textSendable: false });
  await flush();
  await window.stageFiles([file("run.log", "x")]);
  assert.ok(window.bugAttachmentsBlocked());
  assert.match(doc.querySelector("#bug-attach-list .bug-attach-row").textContent, /Cannot be sent yet/);
  let again = 0;
  window.offerBugLeaveOut(() => { again += 1; });
  doc.querySelector("#bug-attach-list .actions .btn-primary").click();
  await flush();
  assert.equal(window.bugAttachmentIds().length, 0);
  assert.equal(again, 1);
});
