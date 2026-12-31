// SPDX-License-Identifier: AGPL-3.0-or-later
// A message of the server that ends with a command says what to do on the page instead,
// in the page's language, wherever it is shown; everything else in it stays as it is.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const staticDir = join(here, "..", "localm", "plugins", "gui", "static");
const catalog = (id) => JSON.parse(readFileSync(join(staticDir, "i18n", `${id}.json`), "utf-8"));
const LANGS = { en: {}, de: catalog("de"), es: catalog("es"), fr: catalog("fr") };
const ALL = { owner: true, settings: true, models: true, plugins: true, packages: true };
const NONE = { owner: false, settings: false, models: false, plugins: false, packages: false };
const COMMAND = /localm (?:[a-z]+-)?(?:setup|pull|add|config|plugin|rerank|list|set|llama|embeddings)\b|pip install|(?:^|\s)--[a-z]/;
const SAMPLE = { version: "0.3.8", backend: "cuda", tag: "latest", plugin: "voice", spec: "owner/repo:file.gguf", name: "my model",
  type: "embedding", any: "x", system: "Linux", count: "12", files: "a.dll, b.dll", path: "D:\\a b\\c.txt", package: "docs", why: "", line: " a (1 lines); b", key: "net_mode", rest: "Send the clip as WAV",
  file: "M\u00fcller 1.gguf", need: "8.5 GB", free: "3.0 GB", have: "12.8",
  family: "GPT-2", format: "EXL2", wanted: "1.7.6", found: "1.8.0" };

async function page(lang = "en", may = ALL, load = loadApp) {
  const { window } = load();
  window.fetch = (url) => Promise.resolve({ ok: true, status: 200, text: async () => "",
    json: async () => LANGS[(/i18n\/(\w+)\.json/.exec(String(url)) || [])[1]] || {} });
  await runScript(window, `window.__p = { applyLanguage, checkText, jobStatusWord, keepReason, pageText, failureText, partsText, scanText, updateText, REMEDIES, setRights, toast, showInlineError,
    streamJob, pageInferenceError, renderChat, chat, t };`);
  if (lang !== "en") await window.__p.applyLanguage(lang);
  window.__p.setRights({ may });
  return window;
}

const CARD_FULL = {
  en: "The graphics card had no free memory left, so the model stopped in the middle of this reply. It loads again with your next message.",
  de: "Der Grafikspeicher war voll, deshalb ist das Modell mitten in dieser Antwort stehen geblieben. Mit Ihrer nächsten Nachricht wird es wieder geladen.",
  es: "La tarjeta gráfica se quedó sin memoria libre, por eso el modelo se detuvo en mitad de esta respuesta. Se vuelve a cargar con tu próximo mensaje.",
  fr: "La carte graphique n'avait plus de mémoire libre, le modèle s'est donc arrêté au milieu de cette réponse. Il se recharge avec votre prochain message.",
};
for (const [lang, said] of Object.entries(CARD_FULL)) {
  test(`${lang}: a reply lost to a full graphics card says so`, async () => {
    const { __p: p } = await page(lang);
    const shown = p.pageInferenceError(`Half an answer\n[inference error: ${CARD_FULL.en}]`);
    assert.equal(shown, `Half an answer\n\n${said}`);
    assert.equal(p.pageInferenceError(`\n[inference error: ${CARD_FULL.en}]`), said);
  });
}

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: a load that was refused for a missing card names the card`, async () => {
    const { __p: p } = await page(lang);
    for (const [key, cards] of [["said.cardMissing", "RTX 4090 (GPU 1)"], ["said.cardsMissing", "RTX 4090 (GPU 1), GPU 2"]]) {
      const text = `Your chosen graphics ${cards.includes(",") ? "cards are" : "card is"} missing: ${cards}. Nothing was started on another card.`;
      const said = lang === "en" ? text : LANGS[lang][key].replace("{any}", cards);
      assert.equal(p.pageText(text), said);
      assert.equal(p.pageInferenceError(`\n[inference error: ${text}]`), `\n[inference error: ${said}]`);
    }
  });
}

for (const [text, notes] of [[CARD_FULL.en, 0], ["the model process died", 1]]) {
  test(`a failed reply says it failed ${notes ? "beside" : "only in"} its own words: ${text.slice(0, 25)}`, async () => {
    const window = await page("de");
    const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" },
      { role: "assistant", failed: true, content: `Half\n[inference error: ${text}]` }] };
    window.__p.chat.conversations = [conv];
    window.__p.chat.activeId = "c1";
    window.__p.renderChat();
    const shown = window.document.getElementById("chat-messages").textContent;
    assert.equal(shown.split("Generierung fehlgeschlagen").length - 1, notes);
    assert.equal(shown.includes("[inference error"), !!notes);
    if (!notes) assert.ok(shown.includes(CARD_FULL.de));
  });
}

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: no ending keeps its command, with and without the rights`, async () => {
    for (const may of [ALL, NONE]) {
      const { __p: p } = await page(lang, may);
      for (const { to, says } of p.REMEDIES.list) {
        for (const ending of says) {
          const written = ending.replace(/\{(\w+)\}/g, (_w, gap) => SAMPLE[gap]);
          const said = p.pageText(`It broke${/^[^\w-]/.test(written) ? "" : ". "}${written}.`).trim();
          assert.ok(!COMMAND.test(said), `${ending} -> ${said}`);
          assert.ok(said.startsWith("It broke"), said);
          assert.ok(!/[{}]|\.\.|undefined/.test(said), said);
          assert.equal(said === "It broke.", to === "", said);
        }
      }
    }
  });
}

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: a sentence that always says the same is said whole`, async () => {
    const { __p: p } = await page(lang);
    const remedy = "Repair it with: localm setup-llama --force";
    for (const { to, says } of p.REMEDIES.starts) {
      for (const start of says.filter((s) => !s.includes("{line}"))) {   // that gap takes the rest of the line
        const written = start.replace(/\{(\w+)\}/g, (_w, gap) => SAMPLE[gap]);
        const said = p.pageText(`${written}. ${remedy}`);
        assert.ok(said.endsWith(` ${p.t("remedy.runtimeReinstall")}`), said);
        assert.ok(!said.includes(written) || p.t(to) === `${start}.`, said);
        assert.ok(!/[{}]|\.\.|^\W|undefined/.test(said), said);
      }
    }
    assert.equal(p.pageText(`Failed to load 'm': The llama.cpp runtime is not installed, so no model can run. ${remedy}`),
      `${p.t("said.notLoaded", { name: "m" }).slice(0, -1)}: ${p.t("said.noRuntime")} ${p.t("remedy.runtimeReinstall")}`);
  });
}

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: the lines of the self-checks and of the model scan have words`, async () => {
    const { __p: p } = await page(lang);
    for (const { to, says } of p.REMEDIES.checks) {
      for (const line of says) {
        const written = line.replace(/\{(\w+)\}/g, (_w, gap) => ({ ...SAMPLE, why: " (x)" })[gap]);
        const said = p.checkText(written);
        assert.ok(said !== written || said === p.t(to), said);
        assert.ok(!COMMAND.test(said) && !/[{}]|\.\.|undefined/.test(said), said);
      }
    }
    assert.equal(p.checkText("nothing found in 12 models. Nothing to do."), `${p.t("check.scanClean", { count: 12 })} ${p.t("check.scanNoWork")}`);
  });
}

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: the reasons of a failed installation have words, and what comes from outside stays`, async () => {
    const { __p: p } = await page(lang);
    for (const { to, says } of p.REMEDIES.reasons) {
      for (const reason of says) {
        const written = reason.replace(/\{(\w+)\}/g, (_w, gap) => ({ ...SAMPLE, tag: "b10355", why: "[Errno 1] z", path: "D:\\a b\\c" })[gap]);
        const said = p.failureText([`${written}: pip exited 1`, "[WinError 5] x"]);
        assert.ok(!said.includes(written) && !/[{}]|undefined/.test(said), `${to}: ${said}`);
        // Which build is set stands last, whatever comes after it.
        assert.ok(said.endsWith(to === "why.pinBack" ? ": pip exited 1." : ": pip exited 1. [WinError 5] x."), said);
      }
    }
    assert.equal(p.failureText(["pip exited 1"]), p.t("why.other", { any: "pip exited 1." }));
    for (const outside of ["it reports 3 errors", "a, b and 3 more"]) {
      assert.equal(p.failureText([outside]), p.t("why.other", { any: `${outside}.` }));
    }
    assert.equal(p.failureText([]), "");
    for (const word of ["failed", "cancelled"]) assert.equal(p.jobStatusWord(word), p.t(`jobLog.status.${word}`));
  });
}

const BUILD_MISSING = [
  "Pinned llama.cpp b1 - setup-llama and localm update will keep this build until you run localm setup-llama --tag default (back to localm's confirmed b13361).",
  "Backend: vulkan  (universal GPU build (AMD/NVIDIA/Intel via the display driver))",
  "Could not verify release asset list; using unverified URL: https://a.b/x.zip",
  "If download fails, pass --from <build dir> or --url <archive>.",
  "Warning: this release asset publishes no checksum, so the download's integrity is not cryptographically verified. Pass --sha256 <hex> to pin one.",
  "Downloading https://a.b/x.zip",
  "  12%  (3 MB)",
  "Provisioning vulkan failed: the server has no file at https://a.b/x.zip (HTTP 404: Not Found): the release tag or the archive named in it does not exist. Retrying will not help: check the tag you asked for against the project's published releases, or run 'localm setup-llama --tag default' for localm's confirmed build. To install without this download, provision from a local build with 'localm setup-llama --from <build-dir>' or '--url <archive-url>'.",
  "If your network blocks or filters this download (common on a corporate network), download the archive yourself through a browser and use --from <extracted-dir>, or point --url at a mirror your network allows. Retry the same command once the cause is fixed: localm setup-llama --backend vulkan",
  "The llama.cpp pin is back to what it was before.",
];

test("the reason of a failed runtime begins at the failure, not at the lines before it", async () => {
  const { __p: p } = await page("de");
  const tail = [];
  for (const line of BUILD_MISSING) p.keepReason(tail, line);
  assert.deepEqual(tail, BUILD_MISSING.slice(-3));
  const said = p.failureText(tail), [first, gone] = [p.t("why.notInstalled"), p.t("why.noFile", { any: "https://a.b/x.zip" })].map((s) => s.replace(/\.$/, ""));
  assert.ok(said.startsWith(`${first}: ${gone}: ${p.t("why.noSuchBuild")}`), said);
  assert.ok(said.endsWith(p.t("why.pinBack")) && !/--|localm |HTTP/.test(said), said);
  const network = p.t("remedy.runtimeNetwork", { backend: "vulkan" });
  assert.ok(!said.includes(network), "the server answered, so the network is not to blame");
  const broken = "Provisioning vulkan failed: the connection was interrupted after 0 of an unknown number of bytes (timed out) - this looks like a dropped or flaky connection, not a blocked download. Retry, or provision from a local build with 'localm setup-llama --from <build-dir>' / '--url <archive-url>'.";
  assert.ok(p.failureText([broken, BUILD_MISSING.at(-2)]).endsWith(network));
  const cut = `Provisioning vulkan failed: download is not a valid zip or tar archive: the response starts like the real archive but cuts off partway through - this looks like a genuinely interrupted transfer (a dropped or throttled connection), not a deliberate block (5 bytes received; 9 expected (Content-Length); final URL: https://a.b/x?sig=${"k".repeat(700)}).`;
  assert.equal(p.failureText([BUILD_MISSING.at(-1), cut, BUILD_MISSING.at(-2)]),
    `${first}: ${p.t("why.damaged").replace(/\.$/, "")}: ${p.t("why.cutOff")} ${p.t("why.pinBack")}`);
  for (const line of BUILD_MISSING) assert.ok(!/--[a-z]/.test(p.pageText(line)), p.pageText(line));
});

test("an error that ends the command gives its own message, without the program's trace and the bug report", async () => {
  const { __p: p } = await page("de");
  const tail = [], missing = "the server has no file at https://a.b/x.zip (HTTP 404: Not Found): the release tag or the archive named in it does not exist. Retrying will not help: check the tag you asked for against the project's published releases. To install without this download, provision from a local build with 'localm setup-llama --from <build-dir>' or '--url <archive-url>'.";
  for (const line of ["    raise LocalmError(", "localm.bugreport.LocalmError: no llama.cpp backend could be provisioned and loaded",
    "Sorry - no llama.cpp backend could be provisioned and loaded.",
    `Reason: none of 3 backends loaded on this machine - hip: not provisioned; vulkan: ${missing}; cpu: ${missing}. You can provide a local build with: localm setup-llama --from <build dir>, or see docs/gpu-setup.md.`,
    "A bug report was saved (edit it before sending): D:\\a\\bug.md", "Send it to the maintainer (a@b.c) by email or Discord."]) p.keepReason(tail, line);
  const said = p.failureText(tail);
  assert.ok(said.startsWith(p.t("why.noneWorks")) && said.endsWith(p.t("why.noSuchBuild")), said);
  assert.ok(said.includes(`hip: ${p.t("why.notDone")}; vulkan: `) && !/LocalmError|Sorry|Reason|bug|\.[;.]/.test(said), said);
});

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: the reasons of a failed update have words, and a roll back that failed says what is left`, async () => {
    const { __p: p } = await page(lang);
    for (const { to, says } of p.REMEDIES.updates) {
      for (const reason of says) {
        const written = reason.replace(/\{(\w+)\}/g, (_w, gap) => ({ ...SAMPLE, why: "was not found", path: "D:\\a b", folder: "D:\\c d" })[gap]);
        const said = p.updateText(`It broke${/^\W/.test(written) ? "" : ". "}${written}`);
        assert.ok(!said.includes(written) && !/[{}]|\.\.|undefined/.test(said), `${to}: ${said}`);
      }
    }
    const said = p.updateText("the rollback did not finish, so the install may be half-restored: rollback incomplete: "
      + "the native runtime could not be restored nor put back: [WinError 5] x; the backup is kept at D:\\a b\\backup");
    const half = [p.t("why.backHalf"), p.t("why.backNeither")].map((s) => s.replace(/\.$/, ""));
    assert.equal(said, `${half[0]}: ${half[1]}: [WinError 5] x. ${p.t("why.backKept", { folder: "D:\\a b\\backup" })}`);
    // The route's own sentence stands in front of the reason.
    const route = "The rollback failed partway, so the install may be half-restored. The backup was kept for manual recovery. Details: ";
    assert.equal(p.updateText(`${route}the rollback did not finish, so the install may be half-restored: x; the backup is kept at D:\\a b\\backup`),
      `${half[0]}: x. ${p.t("why.backKept", { folder: "D:\\a b\\backup" })}`);
    assert.equal(p.updateText(`${route}OSError: [Errno 28] x`), `${p.t("why.backHalfHelp")}: OSError: [Errno 28] x`);
  });
}

const COMMAND_OF = (backend) => `localm setup-llama --backend ${backend} --force`;
const NOTES = [
  ["the venv does not have the dependencies localm 0.3.7 needs: av missing (wants >=12), Pillow 9.0 (wants >=10,<12) (and 3 more)",
    "Pakete, die LocaLM 0.3.7 braucht, fehlen oder haben die falsche Version: av fehlt (nötig: >=12), Pillow 9.0 (nötig: >=10,<12), 3 weitere"],
  ["the stable-diffusion.cpp image runtime is a-1, but localm 0.3.7 pins a-2", "stable-diffusion.cpp hat die Version a-1, zu LocaLM 0.3.7 gehört a-2."],
  ["kept your own uv 0.1 (D:\\a b\\uv.exe); this release pins uv 0.2", "Ihr eigenes uv 0.1 wurde behalten (D:\\a b\\uv.exe). Zu dieser Version von LocaLM gehört uv 0.2."],
  ["the components were not updated: close python.exe (pid 12), then start localm again",
    "Es wurde nichts aktualisiert. Schließen Sie python.exe (pid 12) und starten Sie LocaLM dann neu."],
  ["a note in words the page does not know", "a note in words the page does not know"],
  ["The update to 0.3.8 failed and was undone: x. localm 0.3.7 runs.", "Die Aktualisierung auf 0.3.8 ist fehlgeschlagen, und LocaLM hat sie rückgängig gemacht: x. LocaLM 0.3.7 ist unverändert installiert."],
  ["1 file(s) that were your own (localm/updater.py) are in D:\\LocaLM (x)\\kept.", "Eigene Dateien von Ihnen (localm/updater.py) liegen jetzt in D:\\LocaLM (x)\\kept."],
  ["5 file(s) that were your own (a.py, b/c.py, d.txt, plus 2 more) are in D:\\LocaLM\\kept.", "Eigene Dateien von Ihnen (a.py, b/c.py, d.txt, 2 weitere) liegen jetzt in D:\\LocaLM\\kept."],
  ["3 file(s) that were your own are in D:\\LocaLM\\kept. What the update replaced stays in D:\\LocaLM\\old: [Errno 13] x",
    "Eigene Dateien von Ihnen liegen jetzt in D:\\LocaLM\\kept (3). Die Dateien, die die Aktualisierung ersetzt hat, liegen noch in D:\\LocaLM\\old: [Errno 13] x"],
];

test("what the scan says of one model is in the page's language, and a quote from the model stays", async () => {
  const window = await page("de", ALL, loadAppWithPages);
  const p = window.__p;
  const quote = "'nothing found; two tensors overlap in the data section $& {name}'";
  const lines = [
    ["gguf-metadata-payload", `the metadata value ${quote} starts like a ZIP archive; no loader needs it`,
      `Der Metadaten-Wert ${quote} beginnt wie ein ZIP-Archiv; kein Programm braucht das, um das Modell zu laden`],
    ["gguf-unaligned-tensor", `tensor ${quote} starts at an offset that is not a multiple of the alignment (32); llama.cpp refuses this file`,
      `Der Tensor ${quote} beginnt an einer Stelle, die kein Vielfaches von 32 ist; llama.cpp lehnt diese Datei ab`],
    ["template-conditional-download", `t.jinja: the chat template contains a download command, only when the user's message contains ${quote}`,
      `t.jinja: Die Chat-Vorlage enthält einen Befehl, der etwas herunterlädt, aber nur, wenn Ihre Nachricht ${quote} enthält`],
    ["hf-unread-tensors", "the weight files hold 9 weights the model has no place for, so no loader uses them: a, b and 7 more",
      "Die Gewichtsdateien enthalten Gewichte, für die das Modell keinen Platz hat, deshalb benutzt sie kein Programm (9): a, b und 7 weitere"],
    ["hf-incomplete-layers", "the weight files have 1 place where a layer is missing or incomplete: a lacks svh",
      "In den Gewichtsdateien fehlen Layer oder sind unvollständig (1). Laden Sie das Modell erneut herunter. Betroffen: a lacks svh"],
    ["not checked", "weight files are missing: a.safetensors", "Gewichtsdateien fehlen. Laden Sie das Modell erneut herunter. Es fehlen: a.safetensors"],
    ["not checked", "m.gguf: a sentence nobody has words for", "m.gguf: a sentence nobody has words for"],
    ["gguf-metadata-payload", "the metadata value 'kkk'... (100,000 characters) starts like a ZIP archive; no loader needs it",
      "Der Metadaten-Wert 'kkk'... (100.000 Zeichen) beginnt wie ein ZIP-Archiv; kein Programm braucht das, um das Modell zu laden"],
    ["not checked", "the weight file a named by i.json is missing", "Gewichtsdateien, die i.json nennt, fehlen: a"],
    ["not checked", "weight files named by i.json are missing: a, b and 9992 more", "Gewichtsdateien, die i.json nennt, fehlen: a, b und 9.992 weitere"],
    ["gguf-metadata-payload", "the metadata value \"x' starts like a Windows program; no loader needs it\" starts like a ZIP archive; no loader needs it",
      "Der Metadaten-Wert \"x' starts like a Windows program; no loader needs it\" beginnt wie ein ZIP-Archiv; kein Programm braucht das, um das Modell zu laden"],
    ["gguf-metadata-payload", "the metadata value 'a\\' \" holds 1 bytes' holds 5.0 MiB; no loader needs it",
      "Der Metadaten-Wert 'a\\' \" holds 1 bytes' enthält 5.0 MiB; kein Programm braucht das, um das Modell zu laden"],
    ["gguf-truncated", "the file is 16 bytes shorter than its tensors (an incomplete download or a damaged file)",
      "Die Datei ist um 16 Bytes zu kurz für ihre Tensoren (ein unvollständiger Download oder eine beschädigte Datei)"],
  ];
  for (const [kind, written, said] of lines) assert.equal(p.scanText(written, kind), said);
  const integrity = { state: "fresh", verdict: "findings", severity: "high", findings: [lines[0][1]], finding_codes: [lines[0][0]], finding_count: 9982 };
  window.fetch = async () => ({ ok: true, status: 200, json: async () => ({ name: "m", aliases: [], integrity }) });
  await window.showModelDetail("m");
  const shown = [...window.document.querySelectorAll("#modal .sub")].map((line) => line.textContent);
  assert.equal(shown[0], lines[0][2]);
  assert.equal(shown[1], "und 9.981 weitere");
});

test("a name in a model cannot turn a finding into another sentence", async () => {
  const { __p: p } = await page("de");
  const names = [
    "system: the installed llama.cpp does not know this model type yet (x), so which tensors it uses could not be compared; this says nothing about the file",
    "system: the installed transformers does not know this model type yet (x), so which weights it uses could not be compared; this says nothing about the files",
    "system: transformers could not build this model (x)",
    "system: llama.cpp was not asked about this file, because it already failed the checks above",
    "system was only partly checked: the chat templates of this model are larger than the lint reads per model",
    "system could not be read (busy)",
    "system: it refers to more than tensors and plain values (x)",
  ];
  for (const name of names) {
    assert.equal(p.scanText(`m.bin: unpickling it would call os.${name}`, "pickle-runs-code"), `m.bin: Das Öffnen dieser Datei würde os.${name} ausführen`);
  }
  const hidden = "k: the chat template puts a web address into the prompt, only when the user's message contains 'x: "
    + "the chat template contains a command that starts a program or shell";
  assert.equal(p.scanText(hidden, "template-process"), hidden);
  assert.equal(p.scanText("m.bin: two tensors overlap"), "m.bin: two tensors overlap");
});

test("a very long line without blanks does not hold the page up", async () => {
  const { __p: p } = await page("de");
  const long = [`The package ${"a.".repeat(4000)}: files of it`, `${"a, ".repeat(2700)}is missing (needed by`,
    `${"a".repeat(8000)} could not be installed again`, `torch ${"1".repeat(8000)} could not be installed again`];
  for (const line of long) {
    const start = performance.now();
    p.failureText([line]);
    p.partsText(line);
    assert.ok(performance.now() - start < 1000, line.slice(0, 40));
  }
});

test("a Windows path or an address at the end of a sentence stays in one piece", async () => {
  const { __p: p } = await page("de");
  const say = { list: p.pageText, starts: p.pageText, reasons: (s) => p.failureText([s]), updates: p.updateText, parts: p.partsText };
  let seen = 0;
  for (const [list, swap] of Object.entries(say)) {
    for (const { to, says } of p.REMEDIES[list]) {
      for (const text of says) {
        const last = /\{(any|why|rest|path|folder|name)\}$/.exec(text);
        if (!last || !to || !p.t(to).includes(last[0]) || text.indexOf(last[0]) < last.index) continue;
        for (const place of ["D:\\a b\\c-1", "http://127.0.0.1:8188/x"]) {
          for (const end of ["", ": [Errno 5] y", "; next"]) {
            const before = text.slice(0, last.index).replace(/\{(\w+)\}/g, (_w, gap) => ({ ...SAMPLE, any: "0.3.6" })[gap]);
            const said = swap(`${/^\W/.test(text) ? "It broke" : ""}${before}${place}${end}`);
            assert.ok(said.includes(place), `${to}: ${said}`);
            seen += 1;
          }
        }
      }
    }
  }
  assert.ok(seen > 60, String(seen));
});

test("the card on the installed parts says what differs and what the last update did", async () => {
  const { __p: p } = await page("de");
  for (const [written, said] of NOTES) assert.equal(p.partsText(written), said);
  const choose = p.t("remedy.runtimeBackend", { backend: "vulkan" });
  assert.equal(p.partsText(`kept the vulkan runtime b1: this release's b2 did not work here (x). To try it again: ${COMMAND_OF("vulkan")}`),
    `Die Engine vulkan b1 wurde behalten. Die neuere, b2, funktionierte hier nicht (x). ${choose}`);
  const away = `kept the cuda runtime b1: no graphics card it can use is in this PC now. When the card is back: ${COMMAND_OF("cuda")}`;
  assert.equal(p.partsText(away), p.pageText(away), "this line has its own words");
});

const LOAD = [
  ["Missing OS library: vulkan-1.dll (needed by ggml-vulkan.dll) - install the driver or program that provides it, then retry",
    "Die Ursache: Es fehlt vulkan-1.dll, gebraucht von ggml-vulkan.dll. Installieren Sie den Treiber oder das Programm, zu dem es gehört, und versuchen Sie es noch einmal."],
  ["Missing OS library: vcruntime140.dll, msvcp140.dll (the Microsoft Visual C++ runtime) - Run 'localm setup-llama', which offers to install the Microsoft Visual C++ Redistributable, or install it from Microsoft: https://learn.microsoft.com/x",
    "Die Ursache: Es fehlt vcruntime140.dll, msvcp140.dll. Installieren Sie das Microsoft Visual C++ Redistributable von der Seite von Microsoft: https://learn.microsoft.com/x."],
  ["Cause: it loaded but registered no GPU device (registered: CPU); the GPU driver libraries may be missing",
    "Die Ursache: Die Engine startet, findet aber keine Grafikkarte; vielleicht fehlt der Treiber der Grafikkarte."],
];

test("what the test of a runtime found is said on both cards", async () => {
  const { __p: p } = await page("de");
  for (const [written, said] of LOAD) assert.equal(p.failureText([written]), said);
  assert.equal(p.failureText(["Missing OS library: libgomp.so.1 - on Debian/Ubuntu: sudo apt install libgomp1"]),
    "Die Ursache: libgomp.so.1 fehlt. Installieren Sie das Paket libgomp1 mit der Paketverwaltung Ihres Systems.");
  assert.equal(p.failureText(["Cause: dlopen failed"]), "Die Ursache: dlopen failed.");
  assert.ok(p.partsText("kept the vulkan runtime b1: this release's b2 did not work here (the runtime loaded but could not run a model: x)")
    .endsWith("funktionierte hier nicht (die Engine startet, kann aber kein Modell ausführen: x)."));
  assert.equal(p.partsText("the PyTorch stack was not updated (it still differs: updates the PyTorch stack: torch 2.4 (wants the cu124 build)); the previous versions were put back"),
    "PyTorch wurde nicht aktualisiert (es passt noch nicht: torch 2.4 (nötig: cu124)). Die frühere Version wurde wiederhergestellt.");
  assert.equal(p.partsText("the managed ComfyUI was not updated (localm comfy exited 1); the previous versions were put back"),
    "ComfyUI wurde nicht aktualisiert (LocaLM konnte das nicht abschließen: localm comfy exited 1). Die frühere Version wurde wiederhergestellt.");
  const broken = "The package torch: files of it are lost or changed (a/x.py, b/y.py, c/z.py and 7 more). Install torch 2.11.0+cu130 again.; "
    + "These Python packages are not complete: torch 2.11.0+cu130.";
  const said = "Dateien des Pakets torch fehlen oder sind verändert (a/x.py, b/y.py, c/z.py und 7 weitere). "
    + "Das Setup von LocaLM installiert torch 2.11.0+cu130 noch einmal. Diese Pakete sind unvollständig: torch 2.11.0+cu130.";
  assert.equal(p.partsText(broken), said);
  assert.equal(p.failureText([broken]), said);
});

const SAID = [
  ["CUDA did not load here. Fix the cause and retry with: localm setup-llama --backend cuda --force - or provide your own build with --from <build dir>. See docs/gpu-setup.md.",
    "CUDA did not load here. Once the cause is gone, choose cuda in Settings > System > Updates, under \"Inference runtime\", and install it again."],
  ["No backend loaded. You can provide a local build with: localm setup-llama --from <build dir>, or see docs/gpu-setup.md.",
    "No backend loaded."],
  ["Run localm models for GGUF shortcuts.", ""],
  ["the runtime cannot be downloaded. To repair it: allow network access; then run: localm integrity --repair",
    "the runtime cannot be downloaded. To repair it: allow network access. Then press \"Repair\" in Settings > System > Updates, under \"Integrity\"."],
  ["No managed ComfyUI is installed. Run 'localm comfy setup' first.",
    "No managed ComfyUI is installed. Press \"Set up LocaLM's own ComfyUI\" in Settings > Media."],
  ["Chat persistence is off (privacy mode). Set mode/chat_mode to 'log' or 'full' to enable it.",
    "Chat persistence is off (privacy mode). The person who runs LocaLM can choose \"Keep a log\" or \"Keep everything\" for \"What is kept\" in Settings > Privacy & data."],
  ["No installed model can. Pull one, for example 'localm pull owner/repo'.",
    "LocaLM found no model among yours that can listen to audio. Add a model that supports this on the Models page, under \"Add a model\", for example owner/repo."],
  ["This model cannot accept image input (it is text-only), so the attached image would be ignored. A vision-capable model is already in your library: a-1.5, b. Switch to it (e.g. `localm run a-1.5`, or pick it in the GUI) and attach the image again.",
    "This model cannot look at pictures. You have one that can: a-1.5, b. Switch to it and attach the picture again."],
  ["LLAMA_CPP_LIB=x does not contain llama.dll; ignoring it and falling back to no runtime (none found - run 'localm setup-llama').",
    "LLAMA_CPP_LIB=x does not contain llama.dll; ignoring it. Install the runtime in Settings > System > Updates, under \"Inference runtime\"."],
  ["The llama.cpp runtime is not installed, so no model can run.\nInstall it with:  localm setup-llama",
    "The runtime is not installed, so no model can run.\nInstall the runtime in Settings > System > Updates, under \"Inference runtime\"."],
  ["this llama.cpp runtime exports neither; update it with  localm setup-llama",
    "this llama.cpp runtime exports neither. Update the runtime in Settings > System > Updates, under \"Inference runtime\"."],
  ["Install the runtime for your card with: localm setup-llama --backend hip --force.",
    "Choose hip in Settings > System > Updates, under \"Inference runtime\", and install it."],
  ["needs a VAE (download it with 'localm pull owner/repo:ae.gguf --type vae --sha256 ab'); a text encoder (set it in Settings)",
    "needs a VAE (Add owner/repo:ae.gguf on the Models page, under \"Add a model\"); a text encoder (set it in Settings)"],
  ["'m' is a llm model. Choose an embedding model, or if it is one, run 'localm set-type m embedding' first.",
    "'m' is a llm model. Choose an embedding model. To use it as embedding, choose that in the Type column of m on the Models page."],
  ["The 'x' is over the limit. Change 'MoE' in Settings > Media (or run: localm config comfy_launch_timeout 600). See the log.",
    "The 'x' is over the limit. Change 'MoE' in Settings > Media. See the log."],
  ["Install it with: pip install \"localm[rag]\" (or: pip install pypdf)",
    "Press \"Install dependencies\" beside Knowledge on the Plugins page."],
  ["reading it needs the voice extra (pip install 'localm[voice]'). Send the clip as WAV, or install the extra.",
    "reading it needs the voice extra. Press \"Install dependencies\" beside voice on the Plugins page. Or attach the audio as a WAV file."],
  ["Speech-to-text needs a package. Install it with: pip install \"localm[voice]\" (worker import failed: no module)",
    "Speech-to-text needs a package. Press \"Install dependencies\" beside voice on the Plugins page. No module."],
  ["'m' is a model of unknown type that no chat backend can load. Set its type with 'localm set-type m <type>'.",
    "LocaLM does not know what kind of model m is, so it cannot chat with it. Choose its type in the Type column of m on the Models page."],
  ["  - Keep MoE experts in system RAM:  localm config n_cpu_moe 12\n  - Run on the CPU",
    "  - Keep MoE experts in system RAM. Set \"MoE expert layers on CPU\" to 12 in Settings > Model.\n  - Run on the CPU"],
];

test("the sentences read as a person expects them", async () => {
  const { __p: p } = await page();
  for (const [written, said] of SAID) {
    assert.equal(p.pageText(written), said);
    assert.equal(p.pageText(said), said, "a second swap changes nothing");
  }
});

test("two remedies in one text are both swapped, and a cut ending stays whole", async () => {
  const { __p: p } = await page();
  const one = "Repair it with:  localm setup-llama --force";
  assert.equal(p.pageText(`${one}\n${one}`).match(/Reinstall the runtime/g).length, 2);
  assert.equal(p.pageText("Not started. Install it with:  localm setup-llama\nEmbedding model unavailable. Run 'localm setup-embeddings'."),
    "Not started. Install the runtime in Settings > System > Updates, under \"Inference runtime\".\n"
    + "Embedding model unavailable. Download the embedding model on the Knowledge page.");
  for (const other of ["Repair it with:  localm setup-", "Run 'localm setup-llama --force' after the update for its runtime.", "Repair it with:  localm setup-llama --force --yes",
    "a model named localm pull x", "Install it with: pip install \"numpy\""]) {
    assert.equal(p.pageText(other), other);
  }
});

test("somebody who may not press the button reads the sentence without it", async () => {
  const runtime = "It broke. Repair it with:  localm setup-llama --force";
  const packages = "It needs a package. Install it with: pip install \"localm[voice]\"";
  const none = (await page("en", NONE)).__p;
  assert.equal(none.pageText(runtime), "It broke. Only the person who runs this LocaLM can fix this.");
  assert.equal(none.pageText(packages), "It needs a package. Only the person who runs this LocaLM can fix this.");
  const scoped = (await page("en", { ...NONE, settings: true })).__p;
  assert.match(scoped.pageText(runtime), /Reinstall the runtime in Settings/);
  assert.match(scoped.pageText("Network access is off. Turn it on in Settings > Server & network > Network access, "
    + "or run: localm config net_mode ask."), /off\. Only the person who runs this LocaLM can fix this\.$/);
  const keyless = (await page("en", { ...ALL, packages: false })).__p;
  assert.match(keyless.pageText(packages), /While other devices can reach LocaLM, it installs plugin and model packages only for somebody signed in with the owner key\.$/);
  const scopedAndShared = (await page("en", { ...NONE, plugins: true })).__p;
  assert.match(scopedAndShared.pageText(packages), /Only the person who runs this LocaLM can fix this\.$/);
});

test("a toast, a line under a card, a live log and a sentence with a gap all say it", async () => {
  const window = await page("de");
  const { __p: p } = window;
  const written = "It broke. Repair it with:  localm setup-llama --force";
  const said = `It broke. ${LANGS.de["remedy.runtimeReinstall"]}`;
  p.toast(written, true);
  assert.equal(window.document.getElementById("toast").textContent, said);
  const line = window.document.createElement("div");
  p.showInlineError(line, written);
  assert.equal(line.textContent, said);
  assert.equal(p.t("knowledge.failedPrefix", { message: written }),
    LANGS.de["knowledge.failedPrefix"].replace("{message}", said));
  const events = [{ type: "line", seq: 1, text: written }, { type: "end", seq: 2, status: "done" }];
  const body = new TextEncoder().encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""));
  let sent = false;
  window.fetch = async () => ({ ok: true, status: 200, body: { getReader: () => ({
    read: async () => (sent ? { done: true } : (sent = true, { done: false, value: body })),
    cancel: async () => {}, releaseLock() {} }) } });
  const lines = [];
  await p.streamJob("j", (l) => lines.push(l));
  assert.deepEqual(lines, [said]);
});

test("a refusal for lack of disk space is told in the language of the page", async () => {
  const { __p: p } = await page("de");
  assert.equal(p.pageText("The disk of localm's data folder needs 8.5 GB of free space and has 3.0 GB. Nothing was downloaded."),
    LANGS.de["said.noRoomForPackages"].replace("{need}", "8.5 GB").replace("{free}", "3.0 GB"));
});

test("the refusals of an EXL2 or EXL3 model are told in the language of the page", async () => {
  const { __p: p } = await page("de");
  const family = "This model's family is GPT-2, and LocaLM cannot run it in EXL2 yet.";
  const german = LANGS.de["said.exlFamily"].replace("{family}", "GPT-2").replace("{format}", "EXL2");
  assert.equal(p.pageText(family), german);
  assert.equal(p.pageText(`${family} A GGUF of the same family runs.`), `${german} ${LANGS.de["said.familyAsGguf"]}`);
  assert.equal(p.pageText("EXL2 models run here with ExLlamaV3 1.7.6, and this installation has 1.8.0, so the model was not loaded. EXL3 models are not affected."),
    LANGS.de["said.exl2Version"].replace("{wanted}", "1.7.6").replace("{found}", "1.8.0"));
  assert.equal(p.pageText("This model is quantized with EXL2, and this folder has neither a tokenizer.json nor a tokenizer.model."),
    LANGS.de["said.exl2Tokenizer"]);
  assert.equal(p.pageText("No tokenizer.json built from this folder's tokenizer.model reads text the way the file itself does, so the model was not loaded."),
    LANGS.de["said.exlTokenizerDiffers"]);
  assert.equal(p.pageText("The file added_tokens.json of this model folder cannot be read, so the model was not loaded."),
    LANGS.de["said.exlFileUnreadable"].replace("{any}", "added_tokens.json"));
  assert.equal(p.pageText("This model's folder holds no chat template, so localm can complete text with this model but not chat with it."),
    LANGS.de["said.noChatTemplate"]);
  const older = "This folder has only a tokenizer.model, which needs newer packages of the ExLlama plugin than the ones installed. "
    + "localm plugin install-deps exllama installs them.";
  assert.equal(p.pageText(older), `${LANGS.de["said.exlTokenizerPackages"]} `
    + LANGS.de["remedy.packages"].replace("{plugin}", "exllama"));
  assert.equal(p.pageText("This model file does not fit the model, so it was not loaded. Layer lm_head: q_scale holds torch.int16."),
    `${LANGS.de["said.exlBadFile"]} Layer lm_head: q_scale holds torch.int16.`);
});

test("what keeps the ExLlama packages from a computer is told in the language of the page", async () => {
  const { __p: p } = await page("de");
  const home = "D:\\Müller\\Modelle und Daten";
  assert.equal(p.pageText("needs Windows or Linux with an NVIDIA GPU, which this machine does not have"),
    LANGS.de["said.needsNvidiaPc"]);
  assert.equal(p.pageText("needs an x86-64 computer, which this one is not"), LANGS.de["said.needsX64"]);
  assert.equal(p.pageText(`The path of LocaLM's data folder is too long for the files of this download on this Windows: ${home}`),
    LANGS.de["said.pathTooLong"].replace("{path}", home));
  assert.equal(p.pageText("The path of LocaLM's data folder, of its Python or of the temporary folder has letters the ExLlama "
    + `compiler cannot read: ${home}`), LANGS.de["said.pathLetters"].replace("{path}", home));
});

test("a damaged engine for pictures is told in the language of the page", async () => {
  const { __p: p } = await page("de");
  const files = "ggml-vulkan.dll, stable-diffusion.dll";
  const what = `The native image and video runtime is damaged (missing or incomplete: ${files})`;
  assert.equal(p.pageText(`${what}; localm downloads it again.`),
    `Die Engine für Bilder und Videos ist beschädigt. Fehlend oder unvollständig: ${files}. LocaLM lädt die Engine noch einmal herunter.`);
  assert.equal(p.pageText(`The native image runtime is not available: ${what} and in use, so localm cannot replace it now. Start this job again when the other one has ended.`),
    `${LANGS.de["said.engineMissing"].slice(0, -1)}: ${LANGS.de["said.engineBusy"]}`);
  assert.equal(p.pageText(`The native video runtime is not available: The native image and video runtime is damaged again (missing or incomplete: ${files}), `
    + "although localm had downloaded it again. A virus scanner may have removed the files. After a restart localm tries once more."),
  `${LANGS.de["said.engineMissing"].slice(0, -1)}: ${LANGS.de["said.engineGone"].replace("{files}", files)}`);
  assert.ok(p.pageText(`The native image and video runtime is damaged again (missing or incomplete: ${files}), although localm had downloaded it again. `
    + "A virus scanner may have removed the files. After a restart localm tries once more. Until then localm uses the installed cpu runtime.")
    .startsWith(LANGS.de["said.engineGone"].replace("{files}", files)));
});

test("what the model wrote and what a person typed keep their commands", async () => {
  const window = await page();
  const { __p: p } = window;
  const typed = "Repair it with: localm setup-llama --force";
  assert.equal(p.pageInferenceError(`You can type this. ${typed}`), `You can type this. ${typed}`);
  assert.equal(p.pageInferenceError(`${typed}\n[inference error: It broke. ${typed}]`),
    `${typed}\n[inference error: It broke. Reinstall the runtime in Settings > System > Updates, under "Inference runtime".]`);
  p.toast(p.t("chat.memory.exists", { text: typed }), false, true);
  assert.ok(window.document.getElementById("toast").textContent.includes(typed));
});

test("whole sentences of the server are said whole in the language of the page", async () => {
  const { __p: p } = await page("de");
  for (const [said, key, gaps] of [
    ["Undid edit_file: restored D:\\boat\\a.py (12 lines)", "said.undone", { path: "D:\\boat\\a.py" }],
    ["Undid write_file: deleted D:\\boat\\new.py (file was new)", "said.undone", { path: "D:\\boat\\new.py" }],
    ["Undid edit_file: 3 of 3 file(s) - restored a (1 lines); restored b (2 lines); restored c (3 lines)", "said.undoneFiles", { count: 3 }],
    ["Resumed the interrupted session \u201cBoat\u201d (saved today 10:00, 4 turns). Continue where you left off.", "said.resumed"],
    ["Resumed your last finished session here (saved today 10:00, 4 turns). Your next message continues this conversation.", "said.resumed"],
    ["Waiting for ComfyUI\u2026 (45s)", "said.comfyWaits", { count: 45 }],
    ["ComfyUI not running - launching: D:\\ComfyUI\\run.bat", "said.comfyLaunch", { any: "D:\\ComfyUI\\run.bat" }],
    ["The Whisper 'base' speech model is not downloaded yet, and net_mode=ask does not download automatically. Use the one-time download action "
      + "(or set net_mode=allow); transcription itself runs fully offline afterwards.", "said.whisperMissing", { name: "base" }],
    ["Nothing was changed, because LocaLM could not read or write its files for lessons. Another program may keep one of them open, or the disk may be full. Try again.",
      "said.lessonsKept"],
    ["Nothing was synced: every indexed folder of 'alt' was skipped, so nothing under it was indexed or flagged (D:\\x: the indexed folder is not available "
      + "(deleted, unmounted, or unreadable)). If they are gone for good, localm removes them under \"info\" in the row of the collection on the Knowledge page.",
      "remedy.nothingSynced", { name: "alt" }],
    ["'alt' has nothing to re-sync: no indexed folders and no documents. Index a folder first (localm rag add alt <folder>).", "remedy.nothingToSync", { name: "alt" }],
    ["This task used all 50 turns of its turn limit, so localm ended it. Split it into smaller jobs.", "remedy.turnsUsed", { count: 50 }],
    ["No native video model is set up. The recommended one is wan2.1 (6.3 GB in 3 files): " + ["diffusion-unet", "vae", "text-encoder"].map((type) =>
      `localm pull Comfy-Org/Wan-2.1:split_files/${type}/a_long_name_1.3B_fp16.safetensors --type ${type} --sha256 ${"be531024".repeat(8)}`).join("; ")
      + ". Or set Settings > Media > Video > Native model and its text encoder and VAE.", "remedy.videoModel", { name: "wan2.1" }],
    ["Native music generation is not available: the default ACE-Step text encoder, diffusion, VAE and planner models are not downloaded (3.1 GB): run 'localm setup-music', "
      + "or generate from the Music page, which offers the download", "remedy.musicModels", { any: "3.1 GB" }],
    ["Embedding dimension changed (384 -> 768): collection 'my B\u00fccher' was built with a and its stored vectors cannot be mixed with a different model's. Re-embed it in place "
      + "from the text already stored (no source files needed, nothing deleted):\n    localm rag reembed my B\u00fccher\nor use 'Re-embed' on the Knowledge page. To keep the existing "
      + "index instead, switch the embedding model back with a.", "remedy.nothingAdded"]])
    assert.equal(p.pageText(said), p.t(key, gaps), said);
  const failed = "WARNING: the undo did NOT fully succeed: FAILED to restore a: locked - these files still hold the change.";
  assert.equal(p.pageText(`Undid edit_file: 0 of 1 file(s) - \n${failed}`).replace(/\s+/g, " "),
    `${p.t("said.undoneFiles", { count: 0 })} ${p.t("said.undoneNot", { any: "FAILED to restore a: locked" })}`);
  assert.equal(p.pageText("RuntimeError: m.gguf stores its weights in a format llama.cpp cannot read. Convert it first, either in place or as a copy in LocaLM's models folder: "
    + "click Convert on the model's card on the Models page, or run: localm convert m"), `RuntimeError: ${p.t("remedy.convertFirst", { package: "m.gguf" })}`);
  for (const file of ["M\u00fcller.gguf", "My Model.gguf", "\u00e4\u00f6\u00fc", "D\u00e9j\u00e0 vu 1.0.gguf"]) for (const before of ["", "400: ", "a line\n", "It broke. "])
    assert.equal(p.pageText(`${before}${file} stores its weights in a format llama.cpp cannot read. Convert it first, either in place or as a copy in LocaLM's models folder: `
      + "click Convert on the model's card on the Models page, or run: localm convert m"), before + p.t("remedy.convertFirst", { package: file }));
  const trust = "Review them and trust them with /hooks trust or --trust-hooks";
  for (const [said, key, gaps, before = ""] of [
    ["This workflow needs a file for: Load Image, Bild 2. Give one in the field of that name on the media page, as \"images\" in the API request, or with --input on the command line.",
      "said.needsFile", { any: "Load Image, Bild 2" }],
    ["SHA256 mismatch (before download): --sha256 be531024be531024\u2026 does not match HuggingFace's metadata for a b\u00fc.gguf (0123456789abcdef\u2026). Refusing to download.",
      "said.shaOther", { any: "HuggingFace", name: "a b\u00fc.gguf" }],
    ["SHA256 mismatch! The file already at b\u00fc.gguf (0123456789abcdef\u2026) does not match --sha256 (be531024be531024\u2026). It was left as it is.", "said.shaWrong", { any: "b\u00fc.gguf" }],
    ["--sha256 is not supported for a local directory (D:\\a b): a folder has many files and no single digest to verify. Drop --sha256, or point at a single .gguf file.", "said.shaMany"],
    ["Pull again with --redownload to replace it. To keep it, move it out of this folder first, then pull again.", "said.nameTaken"],
    [`The project settings and files in D:\\p\\.localcoder are not trusted, so they are not used: ${"a long file name; ".repeat(40)}b. ${trust}.`, "said.notTrusted"],
    [`MCP servers 'a', 'b' in D:\\p\\mcp.json are not trusted, so none were started. ${trust} (or the coder's hooks button in the GUI), or remove them from the file.`, "said.notTrusted"],
    ["run_shell was not run: the project's pre_tool_use hooks in D:\\p\\hooks.toml would check it, and they are not trusted, so the check cannot run. The user can tr", "said.notTrustedTool"],
    ["Project memory D:\\p\\LOCALCODER.md is not used: the project is not trusted (/hooks to review and trust it).", "said.notTrusted"],
    ["Note: this looks like a vision-language model, but no vision projector (mmproj) file was found in owner/repo-GGUF. It may not be able to see images - if the projector lives in a "
      + "different repo, pull it explicitly with --mmproj <repo>:<file>.", "said.noAddOn", { name: "owner/repo-GGUF" }],
    ["Note: mmproj 1.gguf came along but is not attached: localm could not tell whether it is M\u00fcller 1.gguf's vision projector. To use it, pass --mmproj D:\\a b\\mmproj 1.gguf when you run the model.",
      "said.noAddOn", { name: "M\u00fcller 1.gguf" }],
    ["memory_file in the project config is not used: the project is not trusted (/hooks to review and trust it); using the default memory file.", "said.notTrusted"],
    ["It broke. a b\u00fc.gguf has changed on Hugging Face. This release of localm pins it at sha256 be53, and the hub now serves 0123. Refusing to download it. Update localm, or accept "
      + "the file the hub serves now with --sha256 0123.", "said.starterChanged", { name: "a b\u00fc.gguf", any: "0123" }, "It broke. "],
    ["--language python@3.13 was given, but C:\\py\\python.exe reports 3.12.4; the coder uses 3.12.4, read from the binary.", "said.versionOther", { any: "python@3.13", version: "3.12.4" }]])
    assert.equal(p.pageText(said), before + p.t(key, gaps), said);
  assert.equal(p.pageText("job_1 kept running; it runs until the localm server stops; stop it sooner with: localm coder jobs stop job_1."), p.t("remedy.stopJob"));
  for (const lang of ["de", "es", "fr"]) assert.notEqual(LANGS[lang]["said.comfyLaunch"], LANGS[lang]["said.comfyStarts"]);
  assert.equal(p.pageText("The native image runtime is not available: the download was refused: Network access is off (net_mode=off)."),
    `${p.t("said.engineMissing").slice(0, -1)}: ${p.t("said.netNoDownload")}`);
});

test("the warning of a model that was not checked yet is in the page's language", async () => {
  const end = "; details: the info button on the Models page";
  for (const [lang, not_yet, now] of [["en", /although it has not been checked/, /although it is being checked/],
    ["de", /noch nicht auf versteckte Inhalte/, /gerade auf versteckte Inhalte/],
    ["es", /todav\u00eda no se ha comprobado/, /ahora mismo se est\u00e1 comprobando/],
    ["fr", /pas encore \u00e9t\u00e9 contr\u00f4l\u00e9/, /\(contenu cach\u00e9\) est en cours/]]) {
    const { __p: p } = await page(lang);
    for (const [why, says] of [["it has not been checked for hidden content yet", not_yet], ["it is being checked for hidden content right now", now]]) {
      const said = p.pageText(`loading model my.model-Q4 although ${why}${end}`);
      assert.match(said, says);
      assert.ok(said.includes("my.model-Q4") && (lang === "en" || !said.includes("although")), said);
    }
  }
});

const ANSWERED = [
  ["Name already taken: my-model", "said.modelNameTaken", { name: "my-model" }],
  ["Model not registered: my-model", "said.noModel", { name: "my-model" }],
  ["'my-model' is not a registered model", "said.noModel", { name: "my-model" }],
  ["Alias failed: [Errno 13] Permission denied", "said.aliasFailed", { why: "[Errno 13] Permission denied" }],
  ["Rename failed: [Errno 13] Permission denied", "said.renameFailed", { why: "[Errno 13] Permission denied" }],
  ["Could not set type for my-model", "said.typeFailed", { name: "my-model" }],
  ["Cannot remove the loaded model 'my-model' - unload it first", "said.removeLoaded", { name: "my-model" }],
  ["Cannot remove 'a' - its file is still loaded as 'b'. Unload it first.", "said.removeHeldAs", { name: "a", key: "b" }],
];

test("an answer of the model routes is said whole in the page's language", async () => {
  for (const lang of Object.keys(LANGS)) {
    const { __p: p } = await page(lang);
    for (const [written, key, gaps] of ANSWERED) {
      const said = p.pageText(written);
      assert.equal(said, p.t(key, gaps), `${lang}: ${written}`);
      assert.equal(p.pageText(said), said, "a second swap changes nothing");
      if (lang !== "en") assert.ok(!said.includes(written), said);
    }
  }
});

test("the reason inside an answer is in the page's language too", async () => {
  const { __p: p } = await page("de");
  assert.equal(p.pageText("Cannot remove 'a' - 'b' is loaded and it has no recorded model file path, so it cannot be ruled out as holding this file. Unload it first."),
    p.t("said.removeMaybeHeld", { name: "a", key: "b", why: p.t("why.holdNoPath") }));
  assert.equal(p.pageText("cannot attach 'l' to 'm': l.gguf was made for the 'llama' architecture but m.gguf is 'qwen2'."),
    p.t("said.adapterCannot", { name: "l", base: "m", why: p.t("why.adapterArch", { name: "l.gguf", adapter: "llama", base: "m.gguf", found: "qwen2" }) }));
  assert.equal(p.pageText("Invalid path: network drives are not allowed"), p.t("said.pathInvalid", { why: p.t("why.netDrive") }));
  const old = "D:\\a b\\m.gguf: This is a GGUF version 1 file, an early format llama.cpp no longer loads. Use a current GGUF (version 3) of the same model.";
  assert.equal(p.pageText(old), p.t("said.pathUnusable", { path: "D:\\a b\\m.gguf", why: p.t("why.ggufOld") }));
});

test("a text that only looks like an answer stays as it is", async () => {
  const { __p: p } = await page("de");
  for (const other of ["Warning: the disk is nearly full", "D:\\a\\m.gguf: a reason nobody has words for", "Name already taken: a\nand more text"]) {
    assert.equal(p.pageText(other), other);
  }
});

test("a refused alias is shown in the page's language", async () => {
  const window = await page("de", ALL, loadAppWithPages);
  const answers = window.fetch;
  window.fetch = (url, opts) => {
    const u = String(url);
    if (u.startsWith("/api/models/alias")) {
      return Promise.resolve({ ok: false, status: 409, json: async () => ({ detail: "Name already taken: other" }), text: async () => "" });
    }
    if (u === "/api/models" || u.startsWith("/api/models?")) {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ models: [{ name: "gemma", model_type: "llm", size_bytes: 1 }], active: null }), text: async () => "" });
    }
    return answers(url, opts);
  };
  await window.refreshModelsPage();
  await new Promise((r) => setTimeout(r, 0));
  await runScript(window, 'promptText = async () => "other";');
  const button = [...window.document.querySelectorAll("#models-table tbody tr button")]
    .find((b) => b.textContent === LANGS.de["models.action.alias"]);
  await button.onclick();
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(window.document.getElementById("toast").textContent, window.__p.t("said.modelNameTaken", { name: "other" }));
});

test("the notes of a rename, a removal line and a conversion reason are in the page's language", async () => {
  const { __p: p } = await page("de");
  assert.equal(p.pageText("Updated 2 saved chat(s) pinned to it"), p.t("said.noteChats", { count: "2" }));
  assert.equal(p.pageText("Updated 1 scheduled job(s) to the new name"), p.t("said.noteJobs", { count: "1" }));
  assert.equal(p.pageText("Updated the settings that named it: default_model"), p.t("said.noteSettings", { keys: "default_model" }));
  assert.equal(p.pageText("Nothing deleted, the file is in use: D:\\a b\\m.gguf"), p.t("said.deleteInUse", { path: "D:\\a b\\m.gguf" }));
  assert.equal(p.pageText("Conversion failed: converting m.gguf needs about 900 MiB free in D:\\m but only 5 MiB is free"),
    p.t("said.convertFailed", { why: p.t("why.convSpace", { file: "m.gguf", need: "900", into: "D:\\m", free: "5" }) }));
});

for (const lang of Object.keys(LANGS)) {
  test(`${lang}: a coder session says that no LocaLM answers with its model any more`, async () => {
    const { __p: p } = await page(lang);
    const text = "'small' does not answer now: it is not loaded in this LocaLM, and no other LocaLM answers with it. Nothing was loaded for this request.";
    const said = p.t("said.notAnswering", { name: "small" });
    assert.ok(said.includes("small") && !said.includes("HTTP"));
    assert.equal(lang === "en" || said !== text, true);
    assert.equal(p.pageText(text), said);
    assert.equal(p.pageText(`CoderServerError: HTTP 409 error from http://127.0.0.1:8642/v1/chat/completions: ${text}`), said);
  });
}
