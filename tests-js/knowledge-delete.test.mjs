// SPDX-License-Identifier: AGPL-3.0-or-later
// What the Knowledge page says after a delete, in the language of the page.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const settle = async () => { for (let i = 0; i < 30; i++) await new Promise((r) => setTimeout(r, 0)); };
const ok = (body, status = 200) => ({ ok: status < 400, status, statusText: "Conflict", headers: { get: () => null },
                                      text: async () => "", json: async () => body });

for (const [what, answer, said, failed] of [
  ["a delete", ok({ status: "deleted", name: "kb" }), /kb/, false],
  ["a delete that left files", ok({ status: "deleted", name: "kb", note: "Not all files could be deleted: kb" }),
   /^Nicht alle Dateien ließen sich löschen: kb$/, true],
  ["a delete while a file is in use", ok({ detail: "Nothing deleted, the file is in use: kb" }, 409),
   /^Nichts wurde gelöscht, die Datei wird benutzt: kb$/, true],
  ["a refusal without words", ok({}, 409), /Conflict$/, true],
]) {
  test(`${what} is said on the page`, async () => {
    const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      if (opts.method === "DELETE") return answer;
      if (u.endsWith("/api/rag/collections")) return ok({ collections: [{ name: "kb", n_docs: 1, n_chunks: 1, has_vectors: false }] });
      if (u.endsWith("/api/capabilities")) return ok({ knowledge: "all", plugins: [{ name: "rag", active: true }], core: {}, may: {} });
      if (u.includes("/i18n/de.json")) {
        const text = readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8");
        return { ok: true, status: 200, json: async () => JSON.parse(text), text: async () => text };
      }
      return ok({ status: "ready", model: "m", internal: [], models: [] });
    } });
    await settle();
    runScript(win, `window.__said = []; toast = (text, bad) => __said.push([text, !!bad]);
      confirmDanger = (title, body, button, go) => go();`);
    runScript(win, 'window.__p = setLanguage("de");');
    await win.__p;
    await win.refreshKnowledgePage();
    await settle();
    win.__said.length = 0;
    win.document.querySelector("#kb-table button.danger").click();
    await settle();
    assert.equal(win.__said.length, 1);
    assert.match(win.__said[0][0], said);
    assert.equal(win.__said[0][1], failed);
  });
}
