// SPDX-License-Identifier: AGPL-3.0-or-later
// One word for one thing: the texts of the page use the words of page-words.json.
//
// "words" lists what a thing is, its word in each language and the words not used
// for it (whole words; * stands for any beginning or ending). "quoted" lists what
// may stand in quotation marks without being a name on the page, and "except" the
// keys that may use such a word, the name of a setting in a sentence, or "your" in
// a name, each with its reason.
//
// page-words-open.json lists the findings in older texts: key, language, finding.
// A finding that is not listed is red. A listed one that is gone is no error;
//   PAGE_WORDS_CLEAN=1 node --test tests-js/page-words.test.mjs
// takes those out of the file and never adds one.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { I18N_EN } from "../localm/plugins/gui/static/app/i18n-en.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf-8"));
const { words, quoted, except } = read("page-words.json");
const open = read("page-words-open.json");
// Entries of page-words-open.json. The number only gets smaller.
const OPEN_AT_MOST = 35;
const LANGS = ["en", "de", "es", "fr"];
const CATALOGS = { en: I18N_EN, ...Object.fromEntries(LANGS.slice(1).map((lang) =>
  [lang, read(`../localm/plugins/gui/static/i18n/${lang}.json`)])) };

const LETTER = "\\p{L}\\p{N}_";
const pattern = (entry) => new RegExp(
  (entry.startsWith("*") ? "" : `(?<![${LETTER}-])`)
  + entry.replace(/^\*|\*$/g, "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  + (entry.endsWith("*") ? "" : `(?![${LETTER}])`), "iu");
const NOT = Object.fromEntries(LANGS.map((lang) => [lang, words.flatMap((word) =>
  (word.not?.[lang] || []).map((old) => ({ old, re: pattern(old), word })))]));

// What the terminal knows behind "localm"; anything else is a sentence about LocaLM.
const COMMANDS = "add|bench-mtp|benchmark|bug-report|coder|completion|config|convert|doctor|feedback|gpus|gui|image|"
  + "info|install-packages|integrity|issues|job|key|list|make-launcher|mcp|models|music|plugin|ps|pull|rag|relocate|"
  + "rename|rm|run|scan|search|serve|setup-[a-z]+|speak|status|stop|tls|unload|update|video";
const noCode = (text) => text.replace(/<code>.*?<\/code>|`[^`]*`/g, " ");
/** *text* without what is no sentence of the page: tags, code, gaps, addresses, files, commands, keys
 *  of settings, and one word in brackets, such as the known one behind a new one. */
const plain = (text) => noCode(text).replaceAll("\u2019", "'").replace(/<[^>]+>|\{\w+\}/g, " ")
  .replace(/https?:\S+|owner\/repo\S*|[\w*-]*\.(?:txt|jsonl?|toml|md|py|exe|dll|gguf|safetensors)\b|\b\w*_\w+\b/g, " ")
  .replace(new RegExp(`\\blocalm (?:--\\S+|(?:${COMMANDS})(?![\\w-]))`, "g"), " ")
  .replace(/\([^()\s]{1,24}\)/g, " ");
/** plain() without the names in quotation marks: a name is written as the page shows it. */
const said = (text, lang) => plain(noCode(text).replace(QUOTES[lang], (all, name) => (NAMES[lang].has(bare(name)) ? " " : all)));

const oldWords = (text, lang) => NOT[lang].filter(({ re }) => re.test(said(text, lang)))
  .map(({ old, re, word }) => ({ id: old,
    say: `"${re.exec(said(text, lang))[0]}" is not used, write "${word[lang]}" (${word.is})` }));

// German: Sie. Spanish: tú. French: vous.
const START = "(?:^|[.!?:;] |Bitte |Por favor, |¡)";
const FORM = {
  de: [/(?<!\p{L})(?:du|dich|dir|dein(?:e|en|er|em|es|s)?|euch|euer|eure[nrms]?)(?!\p{L})/iu,
    new RegExp(START + "(?:Lade|Füge|Gib|Starte|Wähle|Öffne|Klicke?|Drücke|Versuche es|Prüfe|Setze|Nutze|Schließe|"
      + "Lösche|Speichere|Installiere|Aktiviere|Ziehe|Tippe|Warte|Lass|Schalte|Trage|Entferne|Beende|Schreibe|"
      + "Sieh|Probiere|Verwende|Lege|Kopiere|Beschreibe|Melde)(?=[ ,.!])", "iu"),
    /, (?:lade|starte|wähle|öffne|klicke|prüfe|warte|versuche|installiere)(?=[ ,.!])/u],
  es: [/(?<!\p{L})ustede?s?(?!\p{L})/iu,
    new RegExp(START + "(?:Elija|Pulse|Haga|Seleccione|Escriba|Introduzca|Compruebe|Inténtelo|Vuelva|Reinicie|"
      + "Libere|Abra|Configure|Instale|Guarde|Añada|Quite|Active|Desactive|Use|Espere|Pida|Ejecute|Revise|"
      + "Consulte)(?=[ ,.!])", "iu")],
  fr: [/(?<!\p{L})(?:tu|toi|tes)(?!\p{L})/iu,
    new RegExp(START + "(?:Choisis|Saisis|Mets|Fais|Clique|Attends|Essaie|Réessaie|Écris|Reviens)(?=[ ,.!])", "iu")],
};
const ADDRESS = { de: "Sie", es: "tú", fr: "vous" };
const wrongForm = (text, lang) => (FORM[lang] || []).map((re) => re.exec(said(text, lang))?.[0].trim())
  .filter(Boolean).map((said) => ({ id: "address", say: `"${said}" is the wrong form of address, write ${ADDRESS[lang]}` }));

const QUOTES = { en: /"([^"]+)"/g, de: /„([^“]+)“/g, es: /«([^»]+)»/g, fr: /«\s([^»]+)\s»/g };
const MARKS = { de: "„...“", es: "«...»", fr: "« ... »" };
const wrongQuotes = (text, lang) => (lang === "en" ? []
  : noCode(text).replace(/<[^>]+>/g, " ").match(/"[^"]*"|(?<!\p{L})'[^']+'(?!\p{L})|“[^”]*”/gu) || [])
  .map((said) => ({ id: "quotes", say: `${said} has the wrong quotation marks, write ${MARKS[lang]}` }));

const bare = (text) => text.replace(/<[^>]+>/g, "").replace(/[….:\s]+$/u, "").trim().toLowerCase();
const NAMES = Object.fromEntries(LANGS.map((lang) =>
  [lang, new Set([...Object.values(CATALOGS[lang]), ...quoted[lang]].map(bare))]));
/** What stands in quotation marks is a name on the page in that language. */
const unknownNames = (text, lang) => [...noCode(text).matchAll(QUOTES[lang])].map((found) => found[1])
  .filter((name) => !/\{\w+\}/.test(name) && !NAMES[lang].has(bare(name)))
  .map((name) => ({ id: `name ${name}`, say: `"${name}" is no name on the page, write it as the page shows it (an example value goes into "quoted" of page-words.json)` }));

const LABELS = Object.fromEntries(LANGS.map((lang) => [lang, Object.entries(CATALOGS[lang])
  .filter(([key, label]) => /^settings\.field\.(?!.*\.link\.).*\.label$/.test(key) && /^\S+ \S+ \S/.test(label))
  .map(([, label]) => label)]));
/** The label of a setting with three words or more stands in quotation marks, except in "Settings > A > B". */
const bareLabels = (text, lang) => {
  const rest = text.replace(QUOTES[lang], " ").replace(/ (?:>|→|›) [^.;:]+/gu, " ");
  return LABELS[lang].filter((label) => rest !== label && rest.includes(` ${label}`) || rest.startsWith(`${label} `))
    .map((label) => ({ id: `label ${label}`, say: `"${label}" is the name of a setting, put it in quotation marks` }));
};

const PLACE = { en: "Settings", de: "Einstellungen", es: "Ajustes", fr: "Paramètres" };
/** Each step of "Settings > A > B" begins with the name of something on the page. */
const wrongPlaces = (text, lang) => {
  const found = plain(text).matchAll(new RegExp(`${PLACE[lang]}(?: [>→›] [^>→›.,;:()“”»]+)+`, "gu"));
  return [...found].flatMap(([place]) => place.split(/ [>→›] /).slice(1))
    .filter((step) => !step.trim().split(" ").some((_, i, all) => NAMES[lang].has(bare(all.slice(0, i + 1).join(" ")))))
    .map((step) => ({ id: `place ${step.trim()}`, say: `"${step.trim()}" is no place in the settings, write it as the page shows it` }));
};

const YOURS = { en: /^your\b/i, de: /^Ihre?[mnrs]?(?!\p{L})/u, es: /^tus?(?!\p{L})/iu, fr: /^(?:votre|vos)(?!\p{L})/iu };
const MINE = { en: "My", de: "Mein/Meine", es: "Mi/Mis", fr: "Mon/Ma/Mes" };
/** The label of a setting, or up to four words before a bracket or colon that are no sentence. */
const isName = (key, text) => /^settings\.field\..*\.label$/.test(key)
  || !/[.!?;]\s*$/.test(text) && text.replace(/ ?\(.*$| ?: .*$/su, "").split(/\s+/).length <= 4;
/** A name of something that belongs to the person says "my"; a sentence says "your". */
const yourName = (key, text, lang) => (YOURS[lang].test(text) && isName(key, text)
  ? [{ id: "yours", say: `"${text}" is a name, begin it with ${MINE[lang]}; "${YOURS[lang].exec(text)[0]}" is for sentences` }] : []);

const wrongProduct = (text, lang) => (/(?<![\w/.-])localm(?!\w|\/|-[a-z]|\.\w)/.test(said(text, lang))
  ? [{ id: "localm", say: '"localm" stands only in commands and paths, write "LocaLM"' }] : []);

const findings = (key, text, lang) => [...(key in except ? [] : [...oldWords(text, lang), ...bareLabels(text, lang), ...yourName(key, text, lang)]),
  ...wrongForm(text, lang), ...wrongQuotes(text, lang), ...unknownNames(text, lang),
  ...wrongPlaces(text, lang), ...wrongProduct(text, lang)];

const FILE = Object.fromEntries(LANGS.map((lang) => [lang, "localm/plugins/gui/static/"
  + (lang === "en" ? "app/i18n-en.js" : `i18n/${lang}.json`)]));
const ALL = LANGS.flatMap((lang) => Object.entries(CATALOGS[lang]).flatMap(([key, text]) =>
  findings(key, text, lang).map((finding) => ({ lang, key, ...finding }))));

if (process.env.PAGE_WORDS_CLEAN) {
  const now = new Set(ALL.map(({ lang, key, id }) => JSON.stringify([key, lang, id])));
  const left = Object.entries(open).map(([key, langs]) => [key, Object.fromEntries(Object.entries(langs)
    .map(([lang, ids]) => [lang, ids.filter((id) => now.has(JSON.stringify([key, lang, id])))])
    .filter(([, ids]) => ids.length))]).filter(([, langs]) => Object.keys(langs).length);
  writeFileSync(new URL("page-words-open.json", import.meta.url), "{\n" + left.map(([key, langs]) =>
    `  ${JSON.stringify(key)}: ${JSON.stringify(langs)}`).join(",\n") + "\n}\n");
}

test("the texts of the page use one word for one thing", () => {
  const wrong = ALL.filter(({ lang, key, id }) => !open[key]?.[lang]?.includes(id))
    .map(({ lang, key, say }) => `${FILE[lang]}  ${key}: ${say}`);
  assert.equal(wrong.length, 0, "\n" + [...new Set(wrong)].join("\n") + "\n(tests-js/page-words.json has the words)");
});

test("the list of older texts gets no new entry", () => {
  const count = Object.values(open).flatMap((langs) => Object.values(langs)).flat().length;
  assert.ok(count <= OPEN_AT_MOST, `page-words-open.json has ${count} entries: correct the text instead of listing it`);
});

test("the names file is whole", () => {
  const things = words.map(({ thing }) => thing);
  assert.deepEqual(things.filter((thing, i) => things.indexOf(thing) !== i), []);
  for (const word of words) {
    for (const part of ["thing", "is", ...LANGS]) assert.ok(word[part]?.trim(), `${word.thing}: ${part}`);
    for (const lang of LANGS) assert.deepEqual(oldWords(word[lang], lang), [], `${word.thing} ${lang}`);
  }
  for (const key of Object.keys(except)) assert.ok(key in CATALOGS.en && except[key].trim(), key);
});

const EXAMPLES = [
  ["de", "Die Laufzeit wird geladen.", /Laufzeit.*Engine/], ["de", "Die Engine wird geladen.", null],
  ["de", "Der Faktor bleibt gleich.", null], ["de", "Das Projektverzeichnis fehlt.", /Ordner/], ["de", "Eine lange Geschichte.", null],
  ["de", "Siehe log.txt im Ordner.", null], ["de", "Zu wenig Speicher (nur VRAM).", /Grafikspeicher/], ["de", "Anteil der Layer (Schichten) auf der Grafikkarte", null],
  ["de", "Lade das Modell neu.", /form of address/], ["de", "Laden Sie das Modell neu.", null],
  ["de", "Das hast du gewählt.", /form of address/],
  ["de", "Wenn das nicht hilft, starte neu.", /form of address/], ["de", "Die Stelle fehlt.", null], ["de", "Bitte warte.", /form of address/], ["de", "Das Plugin ist deinstalliert.", null],
  ["de", "Klicken Sie auf \"Speichern\".", /quotation marks/], ["de", "Klicken Sie auf „Gibt es nicht“.", /no name on the page/],
  ["de", `Klicken Sie auf „${CATALOGS.de["settings.title"]}“.`, null],
  ["de", "Starten Sie localm neu.", /LocaLM/], ["en", "localm is not running.", /LocaLM/], ["en", "Restart localm.", /LocaLM/],
  ["en", "Run localm serve --port 8000 first.", null], ["de", "Die localm-Instanz läuft.", /LocaLM/],
  ["de", "So: <code>{\"a\": 1}</code>", null], ["de", "Mit <code>localm serve</code> starten.", null],
  ["de", "Siehe Einstellungen > Gibt es nicht.", /no place/], ["de", "Siehe Einstellungen > System.", null],
  ["de", `${LABELS.de[0]} ist aus.`, /name of a setting/], ["de", `„${LABELS.de[0]}“ ist aus.`, null],
  ["es", "Elija un modelo.", /form of address/], ["es", "Elige un modelo.", null], ["es", "Pulse 'Guardar'.", /quotation marks/],
  ["es", "El runtime no arranca.", /motor/], ["fr", "Choisis un modèle.", /form of address/], ["fr", "Le ton est neutre.", null],
  ["fr", "Générer un morceau.", null], ["fr", "La portée de la clé.", null],
  ["fr", "Choisissez votre modèle.", null], ["fr", "Le runtime ne démarre pas.", /moteur/],
  ["en", "Session persistence is off.", /kept/],
  ["en", "Your models", /begin it with My/], ["en", "Your key is saved.", null], ["en", "Your {card} is not used", null], ["en", "My models", null],
  ["de", "Ihre Grafikkarte: {card}", /begin it with Mein/], ["de", "Ihre {card} wird nicht genutzt", null], ["de", "Meine Grafikkarte: {card}", null],
  ["es", "Tus datos", /begin it with Mi/], ["es", "Tu {card} no se usa", null], ["fr", "Vos modèles", /begin it with Mon/],
  ["fr", "Votre {card} n'est pas utilisée", null],
];
for (const [lang, text, wrong] of EXAMPLES) {
  test(`${lang} "${text}" ${wrong ? "is found" : "is fine"}`, () => {
    const found = findings("example", text, lang).map(({ say }) => say).join("\n");
    if (wrong) assert.match(found, wrong);
    else assert.equal(found, "");
  });
}
