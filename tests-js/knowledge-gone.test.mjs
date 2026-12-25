// SPDX-License-Identifier: AGPL-3.0-or-later
// The Info window of a Knowledge collection: what is no longer on this computer is listed and
// removed with one button after a question, exactly as listed.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const ok = (body, status = 200) => ({ ok: status < 400, status, statusText: "", text: async () => "", json: async () => body });
const NOTHING = { folders: [], docs: [], unsure: [] };

/** The Info window of "kb", with *answers* to the look, one after another. */
async function info({ answers = [NOTHING], detail = {}, removed = { removed: 1, kept: [] }, status = 200, removeStatus = 200 } = {}) {
  const looks = [], removals = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    if (u.endsWith("/api/rag/collections/kb/gone")) { looks.push(opts.method); return ok(answers[Math.min(looks.length, answers.length) - 1], status); }
    if (u.endsWith("/api/rag/collections/kb/remove-gone")) { removals.push(JSON.parse(opts.body)); return ok(await removed, removeStatus); }
    if (u.endsWith("/api/rag/collections/kb")) return ok({ n_docs: 6, n_chunks: 6, n_roots: 1, docs: [], ...detail });
    if (u.endsWith("/api/rag/collections")) return ok({ collections: [{ name: "kb", n_docs: 6, n_chunks: 6 }] });
    return ok({});
  } });
  await settle();   // the start of the app shows the chat
  win.document.getElementById("view-knowledge").classList.add("active");
  runScript(win, 'kbInfoModal("kb");');
  await settle();
  const body = win.document.getElementById("modal-body");
  const press = async (text) => { [...body.querySelectorAll("button")].find((b) => b.textContent === text).click(); await settle(); };
  return { win, body, press, looks, removals, toast: () => win.document.getElementById("toast").textContent };
}

test("documents whose files are gone are listed and removed with one button after a question", async () => {
  const docs = Array.from({ length: 200 }, (_n, i) => `D:\\boats\\note${i}.txt`);
  const { body, press, looks, removals, toast } = await info({ answers: [{ ...NOTHING, docs }, NOTHING], detail: { n_missing: 200 } });
  assert.match(body.textContent, /200 documents whose files are gone/);
  const list = body.querySelector("details.think-block");
  assert.equal(list.open, false);
  list.open = true;
  await settle();
  assert.equal(list.querySelectorAll(".log-entry").length, 200);
  await press("Remove 200 documents");
  assert.match(body.textContent, /Their text is removed from this collection too\. If the drive is only unplugged/);
  assert.equal(removals.length, 0, "nothing goes before the answer");
  await press("Remove 200 documents");
  assert.deepEqual(removals, [{ docs, folders: [] }]);
  assert.equal(toast(), "Removed");
  assert.equal(looks.length, 2, "the window is drawn again");
  assert.doesNotMatch(body.textContent, /files are gone/);
});

test("cancelling the question removes nothing and comes back to the list", async () => {
  const { body, press, removals } = await info({ answers: [{ ...NOTHING, docs: ["D:\\a.txt"] }] });
  await press("Remove 1 document");
  await press("Cancel");
  assert.equal(removals.length, 0);
  assert.match(body.textContent, /1 document whose file is gone/);
});

test("a folder that is gone goes with its documents, an empty one too, and one that does not answer has no button", async () => {
  const folders = [{ folder: "D:\\boats", docs: ["D:\\boats\\a.txt", "D:\\boats\\b.txt"] }, { folder: "E:\\old", docs: [] }];
  const { body, press, removals } = await info({ answers: [{ folders, docs: [], unsure: ["\\\\server\\share"] }] });
  assert.match(body.textContent, /The folder D:\\boats is gone\. 2 documents came from it\./);
  assert.match(body.textContent, /The folder \\\\server\\share did not answer just now/);
  assert.deepEqual([...body.querySelectorAll(".kb-folder button")].map((b) => b.textContent), ["Remove 2 documents", "Remove the folder"]);
  await press("Remove the folder");
  await press("Remove the folder");
  await press("Remove 2 documents");
  await press("Remove 2 documents");
  assert.deepEqual(removals, [{ docs: [], folders: ["E:\\old"] }, { docs: folders[0].docs, folders: ["D:\\boats"] }]);
});

test("an empty folder is named as empty, asks for its drive and sends only what was gone inside", async () => {
  const empty = [{ folder: "/mnt/usb", docs: ["/mnt/usb/docs/a.txt", "/mnt/usb/docs/b.txt"], folders: ["/mnt/usb/docs"] }];
  const { body, press, removals } = await info({ answers: [{ ...NOTHING, empty }] });
  assert.match(body.textContent, /The folder \/mnt\/usb is empty\. 2 documents came from it\. Is its drive perhaps not connected\?/);
  assert.doesNotMatch(body.textContent, /is gone|are gone/);
  await press("Remove 2 documents");
  assert.match(body.textContent, /If the drive is only unplugged/);
  assert.equal(removals.length, 0);
  await press("Remove 2 documents");
  assert.deepEqual(removals, [{ docs: empty[0].docs, folders: ["/mnt/usb/docs"] }]);
});

test("a drive that is not connected is named once, for its folders and single files, and nothing else", async () => {
  const folders = [{ folder: "E:\\Doku", docs: ["E:\\Doku\\a.txt"] }, { folder: "D:\\boats", docs: ["D:\\boats\\b.txt"] }];
  const { body, press, removals } = await info({ answers: [{ folders, docs: ["E:\\c.txt", "D:\\d.txt"], drives: ["E:\\"], unsure: [] }] });
  assert.deepEqual([...body.querySelectorAll(".kb-folder summary")].map((s) => s.textContent), [
    "The drive E: is not connected. 2 documents came from it.",
    "The folder D:\\boats is gone. 1 document came from it.", "1 document whose file is gone"]);
  await press("Remove 2 documents");
  assert.match(body.textContent, /If the drive is only unplugged/);
  await press("Remove 2 documents");
  assert.deepEqual(removals, [{ docs: ["E:\\Doku\\a.txt", "E:\\c.txt"], folders: ["E:\\Doku"] }]);
});

test("a second press while the first removal runs does nothing", async () => {
  let end;
  const { win, body, press, removals } = await info({ answers: [{ ...NOTHING, docs: ["D:\\a.txt"] }], removed: new Promise((r) => { end = r; }) });
  await press("Remove 1 document");
  await press("Remove 1 document");
  runScript(win, 'kbInfoModal("kb");');
  await settle();
  await press("Remove 1 document");
  assert.doesNotMatch(body.textContent, /Their text is removed/, "no question while the first removal runs");
  end({ removed: 1, kept: [] });
  await settle();
  assert.equal(removals.length, 1);
  await press("Remove 1 document");
  assert.match(body.textContent, /Their text is removed/, "possible again when it has ended");
});

test("the failed sync of a collection whose folders are all gone names the box in the page's words", async () => {
  const { win } = await info();
  const said = win.pageText("Nothing was synced: x (y). If they are gone for good, localm removes them under \"info\" in the row of the collection on the Knowledge page.");
  assert.equal(said, 'Nothing was synced: x (y). If they are gone for good, open "info" in the row of the collection on the Knowledge page. There you can remove them.');
});

test("what is there again stays, and the person is told", async () => {
  const { press, toast } = await info({ answers: [{ ...NOTHING, docs: ["a", "b", "c"] }], removed: { removed: 1, kept: ["a", "b"] } });
  await press("Remove 3 documents");
  await press("Remove 3 documents");
  assert.match(toast(), /^2 entries stay, because they are there again/);
});

test("a removal while a sync runs says so, and nothing opens over another window", async () => {
  const busy = await info({ answers: [{ ...NOTHING, docs: ["a"] }], removed: { detail: "Collection 'kb' is being written by another thread" }, removeStatus: 409 });
  await busy.press("Remove 1 document");
  await busy.press("Remove 1 document");
  assert.match(busy.toast(), /Another run is working on this collection, for example a sync\. Try again when it has ended\./);
  let end;
  const { win, body, press } = await info({ answers: [{ ...NOTHING, docs: ["a"] }], removed: new Promise((r) => { end = r; }) });
  await press("Remove 1 document");
  await press("Remove 1 document");
  runScript(win, 'kbSearchModal("kb");');
  end({ removed: 1, kept: [] });
  await settle();
  assert.ok(body.querySelector(".kb-search-input"), "the search the person opened stays");
});

test("the box does not open over another page when a removal ends there", async () => {
  let end;
  const { win, press, looks, toast } = await info({ answers: [{ ...NOTHING, docs: ["a"] }], removed: new Promise((r) => { end = r; }) });
  await press("Remove 1 document");
  await press("Remove 1 document");
  win.document.getElementById("view-knowledge").classList.remove("active");
  end({ removed: 1, kept: [] });
  await settle();
  assert.equal(win.document.getElementById("modal").style.display, "none");
  assert.equal(looks.length, 1);
  assert.equal(toast(), "Removed");
});

test("a look that fails is said, and a collection without folders and missing files is not looked at", async () => {
  const failed = await info({ answers: [{ detail: "The folder list cannot be read." }], status: 500 });
  assert.match(failed.body.textContent, /The folder list cannot be read\./);
  assert.equal((await info({ detail: { n_roots: 0 } })).looks.length, 0);
});
