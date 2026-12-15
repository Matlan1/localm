// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const PNG_URL = "data:image/png;base64,iVBORw0KGgo=";

function reply(body, status = 200) {
  return { ok: status < 400, status, statusText: "x", text: async () => "", json: async () => body };
}

// A fetch stub that plays the server's side of the attachment routes.
function makeFetch(log, { capability, imageSendable = false, review = null } = {}) {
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
    if (u === "/api/bug-report/attachments" && method === "POST") {
      if (body.name.startsWith("bad")) return reply({ detail: "not a type that can be attached" }, 400);
      n += 1;
      const image = /\.(png|jpe?g)$/.test(body.name);
      return reply({
        id: "id" + n, name: body.name, kind: image ? "image" : "text",
        mime: image ? "image/png" : "text/plain", bytes: 12, redactions: image ? 0 : 2,
        note: image ? "picture details were removed" : "secret-named values were replaced",
        sendable: !image || imageSendable, reason: image && !imageSendable ? "wait for the server" : "",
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
  assert.ok(log.some((c) => c.method === "DELETE" && c.url.endsWith("/id1")), "old file dropped");
  assert.equal(out.id, "id2");
  assert.deepEqual(Array.from(window.bugAttachmentIds()), ["id2"]);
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

test("loading the card makes no request, so the bug-report server is not contacted until a file is added", async () => {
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
  pictures_folder: "/h/bug-x.attachments" };

test("the review step shows the pictures that will be uploaded and the folder note", async () => {
  const { window, doc } = load({ imageSendable: true, review: REVIEW });
  await flush();
  await window.stageFiles([file("shot.png")]);
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-upload").click();
  await flush();
  const box = doc.getElementById("bug-review-pictures");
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
  const { window, doc } = load({ imageSendable: true, review: { ...REVIEW, pictures_folder: undefined } });
  await flush();
  doc.getElementById("bug-desc").value = "it froze";
  doc.getElementById("bug-upload").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-pictures").hidden, true);
  assert.doesNotMatch(doc.getElementById("bug-result").textContent, /attach them yourself/);
  await window.stageFiles([file("shot.png")]);
  doc.getElementById("bug-upload").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-pictures").hidden, false);
  doc.getElementById("bug-cancel-send").click();
  await flush();
  assert.equal(doc.getElementById("bug-review-pictures").hidden, true);
  assert.equal(doc.getElementById("bug-review-pictures").children.length, 0);
});

test("a picture that is not a safe data URL is never put in the review step", async () => {
  const { window, doc } = load();
  await flush();
  window.showReviewPictures([{ name: "x", src: "javascript:alert(1)" }, { name: "y", src: "https://e.example/p.png" }]);
  const box = doc.getElementById("bug-review-pictures");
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
      review: { report_markdown: "# Idea", report_sha256: "a".repeat(64), pictures_folder: "/h/s.attachments" } });
    await flush();
    window.setFeedbackUpload(true);
    await stageOn(window, doc, kind, "shot.png");
    doc.getElementById(`${kind}-text`).value = "Please add X";
    doc.getElementById(`${kind}-upload`).click();
    await flush();
    const box = doc.getElementById(`${kind}-review-pictures`);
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
