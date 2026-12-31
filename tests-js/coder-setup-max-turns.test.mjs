// SPDX-License-Identifier: AGPL-3.0-or-later
// setup-max-turns renders as an empty field with a placeholder, and is omitted
// from the session POST when blank.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

function makeFetch(calls) {
  return async (url, opts = {}) => {
    const u = String(url);
    if (u === "/api/coder/sessions" && (opts.method || "GET") === "POST") {
      calls.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({ session_id: "s1" }), text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

test("setup-max-turns: index.html carries no hardcoded value, matching its temperature sibling", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const el = win.document.getElementById("setup-max-turns");
  assert.equal(el.value, "", "no solid pre-filled value");
  assert.match(el.placeholder, /default \(40\)/, "the server's real default is named in the placeholder");
});

test("setup-max-turns left blank: the session POST omits max_turns (server applies its own default)", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls) });
  win.document.getElementById("setup-cwd").value = "/tmp/project";
  await win.startCoderSession();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls.length, 1);
  assert.ok(!("max_turns" in calls[0]),
    "max_turns must be OMITTED, not sent as a client-guessed 40");
});

test("setup-max-turns typed: the session POST sends exactly what the user entered", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls) });
  win.document.getElementById("setup-cwd").value = "/tmp/project";
  win.document.getElementById("setup-max-turns").value = "12";
  await win.startCoderSession();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls[0].max_turns, 12);
});

test("a project whose settings cannot be read is named in the page's words, at the start and in the form", async () => {
  const detail = "Project config could not be read: C:\\p\\.localcoder\\config.toml: Unclosed array (at end of document)\n" +
    "Fix the file or remove it, then run again. It is not ignored, because it may set 'always_confirm' or 'mode' and " +
    "starting without them would silently drop protections you configured.";
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/api/coder/sessions" && opts.method === "POST")
      return { ok: false, status: 400, statusText: "Bad Request", json: async () => ({ detail }), text: async () => JSON.stringify({ detail }) };
    return { ok: true, status: 200, text: async () => "", json: async () => (String(url).startsWith("/api/coder/languages")
      ? { authorized: true, detected: [], project: {}, notes: [detail] } : {}) };
  } });
  const doc = win.document;
  doc.getElementById("setup-cwd").value = "/broken";
  await win.startCoderSession();
  await win.refreshLanguages();
  const said = /The project's settings could not be read: C:\\p\\.localcoder\\config\.toml: Unclosed array \(at end of document\)\. Correct or remove the file\./;
  assert.match(doc.getElementById("toast").textContent, said);
  assert.match(doc.getElementById("setup-language-detected").textContent, said);
  assert.doesNotMatch(doc.getElementById("toast").textContent, /silently drop/);
});

test("the form says from how many source files it has a language, in the page's language", async () => {
  const detected = [{ name: "python", version: "", label: "Python", source: "2 source files", files: 2 },
    { name: "go", version: "", label: "Go", source: "1 source file", files: 1 },
    { name: "rust", version: "2021", label: "Rust (edition 2021)", source: "Cargo.toml edition", files: null },
    { name: "java", version: "", label: "Java", source: "source files", files: 0 }];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => ({
    ok: true, status: 200, text: async () => "",
    json: async () => (String(url).startsWith("/api/coder/languages") ? { authorized: true, detected } : {}) }) });
  win.document.getElementById("setup-cwd").value = "/loose";
  await win.refreshLanguages();
  const out = win.document.getElementById("setup-language-detected");
  assert.equal(out.textContent,
    "Detected: Python (2 source files); Go (1 source file); Rust (edition 2021) (Cargo.toml edition); Java (source files).");
});

test("the empty fields of the form show what the project's settings say", async () => {
  const project = { max_turns: 20, temperature: 0.3, seed: 0 };
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => ({
    ok: true, status: 200, text: async () => "",
    json: async () => (String(url).startsWith("/api/coder/languages?cwd=%2Fwith")
      ? { authorized: true, detected: [], project }
      : String(url).startsWith("/api/coder/languages") ? { authorized: true, detected: [], project: {} } : {}) }) });
  const doc = win.document, cwd = doc.getElementById("setup-cwd");
  const shown = () => ["setup-max-turns", "setup-temperature", "setup-seed"].map((id) => doc.getElementById(id).placeholder);
  const before = shown();
  cwd.value = "/with";
  await win.refreshLanguages();
  assert.deepEqual(shown(), ["20 (from the project)", "0.3 (from the project)", "0 (from the project)"]);
  doc.getElementById("setup-max-turns").placeholder = "as the page's language switch leaves it";
  doc.dispatchEvent(new win.CustomEvent("localm:language", { detail: { language: "en" } }));
  assert.equal(shown()[0], "20 (from the project)");
  cwd.value = "/other";
  await win.refreshLanguages();
  assert.deepEqual(shown(), before);
});

test("a program path is sent for no language that takes none", async () => {
  const detected = [{ name: "shell", version: "", label: "Shell", source: "3 source files", files: 3, toolchain: false }];
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/api/coder/sessions" && opts.method === "POST") calls.push(JSON.parse(opts.body));
    return { ok: true, status: 200, text: async () => "",
      json: async () => (String(url).startsWith("/api/coder/languages") ? { authorized: true, detected } : {}) };
  } });
  win.document.getElementById("setup-cwd").value = "/scripts";
  await win.refreshLanguages();
  win.document.getElementById("setup-toolchain").value = "/usr/bin/bash";
  await win.startCoderSession();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].toolchains, undefined);
});
