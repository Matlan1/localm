// SPDX-License-Identifier: AGPL-3.0-or-later
// Files a Knowledge collection leaves out because they look like keys, passwords or
// certificates: the line after an add, the list in the Info window, and adding them.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const settle = async () => { for (let i = 0; i < 30; i++) await new Promise((r) => setTimeout(r, 0)); };
const ok = (body, status = 200) => ({ ok: status < 400, status, statusText: "", text: async () => "",
                                      json: async () => body });
const key = (n, folder = "D:\\docs") => ({ path: `${folder}\\${n}` });
const DETAIL = { n_docs: 0, n_chunks: 0, n_roots: 1, docs: [],
                 left_out: { keys: [], other: [], removed: [], at: 1_766_545_200, recorded: true } };

/** The app with *detail* as the answer of the Info window. A job ends well and sends
 *  *jobKeys* as the files it left out. `calls` holds the POSTs as [route, body]. */
function setup({ detail = DETAIL, jobKeys = [], add = () => ok({ job_id: "j" }), end = "done" } = {}) {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (opts.method === "DELETE") return ok({ status: "deleted" });
    const route = (String(url).match(/\/api\/rag\/collections\/kb\/([\w-]+)$/) || [])[1];
    if (route && opts.method === "POST") {
      calls.push([route, opts.body ? JSON.parse(opts.body) : null]);
      return add(calls.length);
    }
    if (/\/api\/rag\/collections\/kb$/.test(String(url))) return ok(detail);
    if (/\/api\/rag\/collections$/.test(String(url))) return ok({ collections: [{ name: "kb", n_docs: 1, n_chunks: 1 }] });
    if (String(url).includes("/i18n/de.json")) {
      const text = readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8");
      return { ok: true, status: 200, json: async () => JSON.parse(text), text: async () => text };
    }
    return ok({});
  } });
  win.__job = { keys: jobKeys, end, lines: ["a line"] };
  runScript(win, `
    streamJob = async (id, onLine, onProgress, onFrame, onEvent) => {
      if (onLine) __job.lines.forEach((line) => onLine(line));
      if (onEvent && __job.keys.length) onEvent({ type: "left_out", keys: __job.keys });
      return { status: __job.end };
    };
    fileToB64 = async () => "eA==";
  `);
  const line = win.document.getElementById("kb-left-out");
  const body = win.document.getElementById("modal-body");
  const button = (root, text) => [...root.querySelectorAll("button")].find((b) => b.textContent === text);
  return { win, calls, line, body, button };
}
const addDocs = (win) => runScript(win, `kbRunAdd("kb", ["D:\\\\docs"], true, $("kb-log"));`);
const info = async (win) => { runScript(win, 'kbInfoModal("kb");'); await settle(); };

test("after an add, a line names what was left out and adds all of it", async () => {
  const keys = [key(".env"), key("id_rsa"), { path: "D:\\docs\\b.zip", members: ["a.pem", "b.pem"] }];
  const { win, calls, line, button } = setup({ jobKeys: keys });
  addDocs(win);
  await settle();
  assert.ok(line.childNodes.length);
  assert.equal(line.querySelector("span").textContent,
    "4 files that look like keys, passwords or certificates were left out: .env, id_rsa, b.zip (2 inside)");
  win.__job.keys = [];
  button(line, "Add all 4").click();
  await settle();
  assert.deepEqual(calls[1], ["add", { paths: keys.map((k) => k.path), embed: true, reindex: false,
                                       key_files: true }]);
  assert.equal(calls[0][1].key_files, false);
  assert.equal(line.childNodes.length, 0, "the line goes when nothing is left out any more");
});

test("the line names five files and counts the rest, those inside archives too", async () => {
  const keys = [..."abcdef"].map((c) => key(`${c}.pem`));
  keys.push({ path: "D:\\docs\\z.zip", members: ["1.pem", "2.pem", "3.pem"] });
  const { win, line } = setup({ jobKeys: keys });
  addDocs(win);
  await settle();
  assert.match(line.textContent, /^9 files .*: a\.pem, b\.pem, c\.pem, d\.pem, e\.pem, and 4 more/);
});

test("an add that leaves nothing out, or is refused, shows no line", async () => {
  const { win, line } = setup();
  addDocs(win);
  await settle();
  assert.equal(line.childNodes.length, 0);
});

test("a refused add keeps the line and its buttons", async () => {
  const { win, line, button } = setup({ jobKeys: [key(".env")],
    add: (n) => (n === 1 ? ok({ job_id: "j" }) : ok({ detail: "busy" }, 409)) });
  addDocs(win);
  await settle();
  button(line, "Add it").click();
  await settle();
  assert.ok(line.childNodes.length);
  assert.equal(button(line, "Add it").disabled, false);
});

test("many files go in 50 at a time, and a failed part ends it", async () => {
  const left = { ...DETAIL.left_out, keys: Array.from({ length: 120 }, (_, i) => key(`${i}.pem`)) };
  const start = "Indexing 0.pem, 1.pem, 2.pem, 3.pem, 4.pem, and 115 more into 'kb'…\n";
  for (const [end, parts, said] of [["done", [50, 50, 20], [start, "Indexing finished"]],
                                    ["failed", [50], [start, "Indexing failed"]]]) {
    const { win, calls, body, button } = setup({ detail: { ...DETAIL, left_out: left }, end });
    await info(win);
    runScript(win, "window.__said = []; toast = (text) => { __said.push(text); };");
    button(body, "Add all 120").click();
    await settle();
    await settle();
    assert.deepEqual(calls.map((c) => c[1].paths.length), parts);
    assert.deepEqual([...win.__said], said);
  }
});

test("the Info window lists the files with folder and button, and adds one", async () => {
  const keys = [key(".env"), { path: "D:\\docs\\old\\b.zip", members: ["a.pem", "p.env"] }];
  const docs = [{ path: "D:\\docs\\prod.env", chunks: 1, only_for_owner: "key" },
                { path: "D:\\docs\\k.zip", chunks: 4, only_for_owner: "inside" },
                { path: "D:\\docs\\notes.md", chunks: 2 }];
  const { win, calls, body, button } = setup({
    detail: { ...DETAIL, docs, n_docs: 3, left_out: { ...DETAIL.left_out, keys } } });
  await info(win);
  assert.match(body.textContent, /Left out: 3 files that look like keys, passwords or certificates/);
  const rows = [...body.querySelectorAll(".kb-file")].map((r) => r.textContent);
  assert.deepEqual(rows, [".env D:\\docsAdd", "b.zip: a.pem, p.env D:\\docs\\oldAdd",
    "prod.env D:\\docsfile with credentials, only you can search itRemove",
    "k.zip D:\\docsfiles with credentials inside, only you can search itRemove",
    "notes.md D:\\docs2 passagesRemove"]);
  assert.equal(button(body, "Add").getAttribute("aria-label"), "Add: .env, D:\\docs");
  button(body, "Add").click();
  assert.ok([...body.querySelectorAll(".kb-left button")].every((b) => b.disabled), "the buttons rest");
  await settle();
  assert.deepEqual(calls[0][1].paths, ["D:\\docs\\.env"]);
  assert.equal(button(body, "Add").disabled, false, "the window is drawn again");
});

test("removed files are a box of their own with Add, and an archive goes in without its key files", async () => {
  const removed = ["D:\\docs\\old.md", "D:\\docs\\b.zip"];
  const { win, calls, body, button } = setup({ detail: { ...DETAIL, left_out: { ...DETAIL.left_out, removed } } });
  await info(win);
  assert.match(body.textContent, /Left out for other reasons/);
  const box = body.querySelector("details");
  assert.equal(box.querySelector("summary").textContent, "2 × removed from this collection");
  box.open = true;
  box.dispatchEvent(new win.Event("toggle"));
  assert.deepEqual([...box.querySelectorAll(".kb-file")].map((r) => r.textContent), ["old.md D:\\docsAdd", "b.zip D:\\docsAdd"]);
  button(box, "Add").click();
  await settle();
  assert.deepEqual(calls[0], ["add", { paths: [removed[0]], embed: true, reindex: false, key_files: false }]);
});

test("Remove says that the file stays out, but not of an upload; a key file somebody sent too says so", async () => {
  const docs = [{ path: "D:\\docs\\a.md", chunks: 1, sent_by: 0 }, { path: "upload:b.md", chunks: 1, sent_by: 0 },
                { path: "upload:secrets.json", chunks: 1, only_for_owner: "key", sent_by: 1 },
                { path: "upload:k.zip", chunks: 1, only_for_owner: "inside", sent_by: 2 }];
  const { win, body } = setup({ detail: { ...DETAIL, docs, n_docs: 4 }, add: () => ok({ status: "removed" }) });
  win.__said = [];
  runScript(win, "toast = (text) => __said.push(text);");
  await info(win);
  assert.match(body.textContent, /secrets\.json.*file with credentials, only you and the API key it was uploaded with can search it/);
  assert.match(body.textContent, /k\.zip.*files with credentials inside, only you and the API key it was uploaded with can search it/);
  for (const n of [0, 1]) {
    [...body.querySelectorAll(".kb-file button")][n].click();
    await settle();
  }
  assert.deepEqual(win.__said, ["Removed. The file is left out when its folder is read again.", "Removed"]);
});

test("a file of LocaLM's own says who can search it", async () => {
  const docs = [{ path: "D:\\localm\\home\\chats\\c1.json", chunks: 1, only_for_owner: "localm" }];
  const { win, body } = setup({ detail: { ...DETAIL, docs, n_docs: 1 } });
  await info(win);
  const rows = [...body.querySelectorAll(".kb-file")].map((r) => r.textContent);
  assert.match(rows[0], /c1\.json.*a file of LocaLM's own; only you and the key it belongs to find it/);
});

test("over 20 files fold into a box per folder", async () => {
  const keys = [...Array.from({ length: 19 }, (_, i) => key(`${i}.pem`, "D:\\docs\\ca")),
                key(".env"), key("id_rsa")];
  const { win, calls, body, button } = setup({
    detail: { ...DETAIL, left_out: { ...DETAIL.left_out, keys } } });
  await info(win);
  const boxes = [...body.querySelectorAll(".kb-folder details.think-block")];
  assert.deepEqual(boxes.map((b) => b.textContent), ["D:\\docs\\ca (19)", "D:\\docs (2)"]);
  assert.equal(body.querySelectorAll(".kb-file").length, 0);
  boxes[1].open = true;
  await settle();
  assert.equal(boxes[1].querySelectorAll(".kb-file").length, 2);
  assert.equal(button(body, "Add these 2").getAttribute("aria-label"), "Add these 2: D:\\docs");
  button(body, "Add these 2").click();
  await settle();
  assert.deepEqual(calls[0][1].paths, [key(".env").path, key("id_rsa").path]);
});

test("other reasons are boxes in the page's language; an unknown reason stays as it came", async () => {
  const other = [{ reason: "binary or unsupported format (.gguf)", n: 60, names: ["D:\\docs\\m.gguf"] },
                 { reason: "binary or unsupported format (no extension)", n: 1, names: ["x"] },
                 { reason: "a PNG image under a text name (.txt)", n: 1, names: ["x"] },
                 { reason: ".git folder (not searched)", n: 1, names: ["x"] },
                 { reason: "something new", n: 1, names: ["x"] }];
  const { win, body } = setup({ detail: { ...DETAIL, left_out: { ...DETAIL.left_out, other } } });
  const boxes = () => [...body.querySelectorAll("details.think-block")];
  await info(win);
  assert.deepEqual(boxes().map((b) => b.textContent), ["60 × binary or unsupported format (.gguf)",
    "1 × binary or unsupported format (no extension)", "1 × PNG under a text name (.txt)",
    "1 × .git folder (not searched)", "1 × something new"]);
  boxes()[0].open = true;
  await settle();
  assert.match(boxes()[0].textContent, /m\.ggufand 59 more$/);
  runScript(win, 'window.__p = applyLanguage("de");');
  await win.__p;
  await info(win);
  assert.deepEqual(boxes().map((b) => b.textContent), ["60 × kein Text oder unbekanntes Format (.gguf)",
    "1 × kein Text oder unbekanntes Format (ohne Endung)", "1 × PNG unter dem Namen einer Textdatei (.txt)",
    "1 × Ordner .git (nicht durchsucht)", "1 × something new"]);
});

test("look again is a link beside the date, look now a button without a record", async () => {
  const detail = { ...DETAIL, left_out: { ...DETAIL.left_out } };
  const { win, calls, body, button } = setup({ detail });
  await info(win);
  assert.match(body.querySelector(".kb-looked").textContent, /^Looked at on .*Look again$/);
  assert.ok(!/:\d\d:\d\d/.test(body.querySelector(".kb-looked").textContent), "no seconds");
  assert.equal(button(body, "Look again").className, "kb-link");
  detail.left_out = { ...detail.left_out, recorded: false, at: null };
  button(body, "Look again").click();
  await settle();
  assert.deepEqual(calls, [["look", null]]);
  assert.match(body.querySelector(".kb-looked").textContent, /^What was left out of some folders is not recorded yet\. Look now$/);
  win.__job.end = "failed";
  button(body, "Look now").click();
  await settle();
  assert.match(win.document.getElementById("toast-errors").textContent, /Could not look through the folders: a line/);
  assert.equal(button(body, "Look now").disabled, false);
  win.__job.end = "done";
  win.__job.lines = ["loading...", "skipping D:\\gone: the indexed folder is not available", "done: 0"];
  button(body, "Look now").click();
  await settle();
  assert.match(win.document.getElementById("toast-errors").textContent, /skipping D:\\gone: the indexed folder is not available×$/);
});

test("the line follows the language, a repair, and goes with other work or its collection", async () => {
  const { win, line, button } = setup({ jobKeys: [key(".env")] });
  runScript(win, 'kbRepairCollection("kb");');
  await settle();
  assert.match(line.textContent, /^1 file that looks like a key/);
  runScript(win, 'window.__p = setLanguage("de");');
  await win.__p;
  await settle();
  assert.match(line.textContent, /^1 Datei, die nach Schlüssel, Passwort oder Zertifikat aussieht/);
  runScript(win, 'window.__p = setLanguage("en"); paintLeftOutLine("kb", [{ path: "D:\\\\docs\\\\.env" }]); refreshKnowledgePage();');
  await win.__p;
  await settle();
  button(win.document.getElementById("kb-table"), "delete").click();
  [...win.document.querySelectorAll("#modal-body .btn-danger")][0].click();
  await settle();
  assert.equal(line.childNodes.length, 0);
  runScript(win, 'paintLeftOutLine("kb", [{ path: "D:\\\\docs\\\\.env" }]); downloadReranker(null);');
  assert.equal(line.childNodes.length, 0);
});

test("a key the server sends no list to sees no word about it", async () => {
  const { left_out: _none, ...detail } = DETAIL;
  const { win, body } = setup({ detail: { ...detail, docs: [{ path: "D:\\docs\\notes.md", chunks: 1 }] } });
  await info(win);
  assert.equal(body.querySelector(".kb-left"), null);
  assert.ok(!/left out|\bkeys?\b|Look/i.test(body.textContent), body.textContent);
});

test("an uploaded archive goes up again with its key files", async () => {
  const keys = [{ path: "upload:b.zip", members: ["a.pem"] }];
  const { win, calls, line, button } = setup({ jobKeys: keys });
  runScript(win, 'uploadAndIndexFiles("kb", [{ name: "b.zip", size: 5 }]);');
  await settle();
  assert.equal(calls[0][1].key_files, false);
  win.__job.keys = [];
  button(line, "Add it").click();
  await settle();
  assert.deepEqual(calls[1], ["upload", { files: [{ filename: "b.zip", content_b64: "eA==" }],
                                          embed: true, key_files: true, into: "upload:b.zip" }]);
  assert.equal(line.childNodes.length, 0);
});

for (const [what, chosen, asks] of [["goes up again", [{ name: "b.zip", size: 5 }], false],
  ["is asked for when two files had its name", [{ name: "b.zip", size: 5 }, { name: "b.zip", size: 7 }], true]]) {
  test(`an archive kept beside another ${what}`, async () => {
    const { win, calls, line, body, button } = setup({ jobKeys: [{ path: "upload:b (2).zip", members: ["a.pem"], sent_as: "b.zip" }] });
    runScript(win, `uploadAndIndexFiles("kb", ${JSON.stringify(chosen)}); pickDeviceFiles = async () => [{ name: "b.zip", size: 7 }];`);
    await settle();
    win.__job.keys = [];
    button(line, "Add it").click();
    await settle();
    assert.equal(calls.length, asks ? 1 : 2);
    if (asks) button(body, "Choose file").click();
    await settle();
    assert.deepEqual([calls[1][1].files.length, calls[1][1].into], [1, "upload:b (2).zip"]);
    assert.equal(line.childNodes.length, 0);
  });
}

test("what was not added stays in the line", async () => {
  const keys = [key(".env"), key("id_rsa"), { path: "upload:b.zip", members: ["a.pem"] }];
  const { win, line, body, button } = setup({ jobKeys: keys, detail: { ...DETAIL, left_out: { ...DETAIL.left_out, keys } } });
  addDocs(win);
  await settle();
  win.__job.keys = [];
  await info(win);
  button(body, "Add").click();
  await settle();
  assert.match(line.textContent, /^2 files .*: id_rsa, b\.zip \(1 inside\)Add all 2/);
  runScript(win, "pickDeviceFiles = async () => [];");
  button(line, "Add all 2").click();
  await settle();
  button(body, "Choose file").click();
  await settle();
  assert.match(line.textContent, /^1 file .*: b\.zip \(1 inside\)Add it/);
});

test("an archive kept beside another is asked for under the name of its file", async () => {
  const keys = [{ path: "upload:b (2).zip", members: ["a.pem"], sent_as: "b.zip" }];
  const { win, calls, body, button } = setup({ detail: { ...DETAIL, n_roots: 0, left_out: { ...DETAIL.left_out, keys, at: null } } });
  runScript(win, 'pickDeviceFiles = async () => [{ name: "b.zip", size: 1 }];');
  await info(win);
  button(body, "Add").click();
  await settle();
  assert.match(body.textContent, /Choose b\.zip again/);
  button(body, "Choose file").click();
  await settle();
  assert.deepEqual([calls[0][0], calls[0][1].into, calls[0][1].key_files], ["upload", "upload:b (2).zip", true]);
});

test("the file of another archive is refused in the words of the page, and the list stays", async () => {
  const keys = [{ path: "upload:b (2).zip", members: ["a.pem"], sent_as: "b.zip" }];
  const { win, calls, body, line, button } = setup({
    detail: { ...DETAIL, n_roots: 0, left_out: { ...DETAIL.left_out, keys, at: null } },
    add: () => ok({ reason: "other_document", detail: "in English" }, 409) });
  runScript(win, 'pickDeviceFiles = async () => [{ name: "b.zip", size: 1 }];');
  await info(win);
  button(body, "Add").click();
  await settle();
  button(body, "Choose file").click();
  await settle();
  const said = /This is not the file "b \(2\)\.zip" was made from\. Nothing was added\./;
  assert.match(win.document.getElementById("toast-errors").textContent, said);
  assert.match(win.document.getElementById("kb-log").textContent, said);
  assert.equal(calls.length, 1);
  assert.match(body.textContent, /b \(2\)\.zip/, "the Info window lists it as before");
  assert.equal(line.childNodes.length, 0);
});

test("other uploads name no document", async () => {
  const { win, calls } = setup();
  runScript(win, 'uploadAndIndexFiles("kb", [{ name: "b.zip", size: 5 }]);');
  await settle();
  assert.equal("into" in calls[0][1], false);
});

test("the Info window asks for an uploaded archive", async () => {
  const keys = [{ path: "upload:b.zip", members: ["a.pem"] }];
  const detail = { ...DETAIL, n_roots: 0, left_out: { ...DETAIL.left_out, keys, at: null } };
  const { win, calls, body, button } = setup({ detail });
  const picks = async (name) => {
    runScript(win, `pickDeviceFiles = async () => ${JSON.stringify(name ? [{ name, size: 1 }] : [])};`);
    await info(win);
    assert.equal(body.querySelector(".kb-looked"), null, "no folder to look at");
    button(body, "Add").click();
    await settle();
    assert.match(body.textContent, /LocaLM does not keep uploaded files\. Choose b\.zip again/);
    button(body, "Choose file").click();
    await settle();
  };
  await picks("other.zip");
  assert.deepEqual(calls, []);
  assert.match(win.document.getElementById("toast-errors").textContent, /That is not b\.zip/);
  assert.ok(button(body, "Add"), "the Info window is back");
  await picks("");
  assert.deepEqual(calls, []);
  detail.left_out.keys.push({ path: "upload:c.zip", members: ["c.pem"] });
  await info(win);
  button(body, "Add all 2").click();
  await settle();
  [...body.querySelectorAll("button")].find((b) => b.textContent === "Cancel").click();
  await settle();
  assert.ok(button(body, "Add all 2"), "Cancel ends it, c.zip is not asked for");
  detail.left_out.keys.pop();
  await picks(" b.zip");
  assert.equal(calls[0][0], "upload");
  assert.equal(calls[0][1].key_files, true);
});
