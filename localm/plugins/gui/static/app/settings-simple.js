// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the simple forms of the Settings page: one choice in words for a setting
   that Advanced shows as numbers, short codes or several fields. */
"use strict";

// --- ES module imports ---
import { el } from "./helpers.js";
import { currentLanguage, t, tOr } from "./i18n.js";
import { shortHelpFor } from "./settings-views.js";

const grouped = (n) => Number(n).toLocaleString(currentLanguage(), { maximumFractionDigits: 4 });

// name     the form is the item `s:<name>` of a view; its texts are settings.simple.<name>.*
// choices  text key -> the value of each field it means; null is the field's shipped default
// also     optional: fields the text of `other` reads; no choice writes them
// now      optional: the choice in force for the values *v*, where comparing is not enough
// other    the text for values *v* that no choice stands for
// The first field of the first choice is the one the form is drawn before.
const SIMPLE_FORMS = [
  {
    name: "context",
    choices: {
      automatic: { n_ctx: null, ctx_auto: null },
      tokens32: { n_ctx: 32768, ctx_auto: null },
      tokens64: { n_ctx: 65536, ctx_auto: null },
    },
    also: ["n_ctx_max"],
    other: (v) => {
      const end = v.ctx_auto || (v.n_ctx_max && v.n_ctx_max <= v.n_ctx) ? "start"
        : v.n_ctx_max ? "startMax" : "startNoMax";
      return t("settings.simple.context." + end, { start: grouped(v.n_ctx), max: grouped(v.n_ctx_max) });
    },
  },
  {
    name: "gpu",
    choices: { automatic: { n_gpu_layers: null, n_gpu_layers_auto: null }, off: { n_gpu_layers: 0 } },
    other: (v) => (v.n_gpu_layers >= 99 ? t("settings.simple.gpu.all")
      : t("settings.simple.gpu.layers", { count: grouped(v.n_gpu_layers) })),
  },
  {
    name: "mtp",
    choices: {
      off: { mtp_enabled: false, spec_source: null },
      on: { mtp_enabled: true, spec_source: null },
    },
    now: (v) => ({ "": v.mtp_enabled ? "on" : "off", off: "off", mtp: "on" })[v.spec_source || ""],
    other: (v) => t("settings.simple.mtp." + v.spec_source),
  },
  {
    name: "idle",
    choices: {
      never: { idle_unload_seconds: 0 }, minutes5: { idle_unload_seconds: 300 },
      minutes15: { idle_unload_seconds: 900 }, hour: { idle_unload_seconds: 3600 },
    },
    other: (v) => t("settings.simple.idle.seconds", { count: grouped(v.idle_unload_seconds) }),
  },
  {
    name: "switch",
    choices: {
      off: { model_autoswitch: "off" }, image: { model_autoswitch: "image" },
      ask: { model_autoswitch: "ask" }, auto: { model_autoswitch: "auto" },
    },
    other: (v) => t("settings.simple.switch." + v.model_autoswitch),
  },
  {
    name: "style",
    choices: {
      precise: { temperature: 0.3 }, balanced: { temperature: 0.8 }, creative: { temperature: 1.1 },
    },
    other: (v) => grouped(v.temperature),
  },
  {
    name: "length",
    choices: { normal: { max_tokens: 4096 }, long: { max_tokens: 16384 }, unlimited: { max_tokens: 0 } },
    other: (v) => t("settings.simple.length.tokens", { count: grouped(v.max_tokens) }),
  },
];

const settingOrDefault = (value, field) => value ?? field.shipped_default ?? null;
/** The value in force for the stored *value*: a stored null switch is off. */
const inForce = (value, field) => (value === null && field.widget === "toggle" ? false
  : settingOrDefault(value, field));

/**
 * Draw the simple form of every setting in *controls* (`{field, node, read, write,
 * shown}` as buildSettingControl returns them) before the control of its first field.
 *
 * A form keeps no value of its own. Choosing writes the fields through their controls,
 * which count as edited and are saved like any other edit, and a change of a field
 * redraws the form. Values no choice stands for show as "As set in Advanced" and stay
 * until another choice is made. The choice that stands for the saved values puts
 * exactly those back. A form with a field that is not in *controls* is left out.
 */
export function addSimpleForms(controls) {
  const byKey = new Map(controls.map((c) => [c.field.key, c]));
  for (const form of SIMPLE_FORMS) {
    const keys = [...new Set(Object.values(form.choices).flatMap(Object.keys))];
    const fields = [...keys, ...(form.also || [])].map((k) => byKey.get(k));
    if (fields.every(Boolean)) drawSimpleForm(form, keys, fields);
  }
}

function drawSimpleForm(form, keys, fields) {
  const text = (part) => t(`settings.simple.${form.name}.${part}`);
  const values = (of) => Object.fromEntries(fields.map((c) => [c.field.key, inForce(of(c), c.field)]));
  const saved = values((c) => c.field.default);
  // An untouched control at its shipped default reads as undefined.
  const current = () => values((c) => {
    const v = c.read();
    return v === undefined ? c.field.default : v;
  });
  const means = (v, choice) => Object.entries(choice)
    .every(([k, want]) => v[k] === settingOrDefault(want, fields[keys.indexOf(k)].field));
  const choiceOf = (v) => (form.now ? form.now(v)
    : Object.keys(form.choices).find((id) => means(v, form.choices[id])));

  const wrap = el("div");
  wrap.dataset.viewItem = "s:" + form.name;
  wrap.dataset.fieldKey = "s:" + form.name;
  wrap.dataset.simpleFor = keys.join(" ");
  const pick = document.createElement("select");
  pick.id = "setting-simple-" + form.name;
  const label = el("label", "", text("label"));
  label.htmlFor = pick.id;
  const help = el("div", "sub", text("help"));
  wrap.append(label, pick, help);
  const short = shortHelpFor(help, tOr(`settings.simple.${form.name}.short`, ""));
  if (short) wrap.append(short);

  const draw = () => {
    const now = current();
    const chosen = choiceOf(now);
    const own = !chosen ? now : !choiceOf(saved) ? saved : null;
    const options = Object.keys(form.choices).map((id) => new Option(text(id), id));
    if (own) options.unshift(new Option(t("settings.simple.asSet", { value: form.other(own) }), ""));
    pick.replaceChildren(...options);
    pick.value = chosen || "";
  };
  pick.addEventListener("change", () => {
    const id = pick.value;
    const back = id === (choiceOf(saved) || "");
    for (const c of fields.slice(0, keys.length)) {
      const want = form.choices[id];
      if (back) c.write(c.shown);
      else if (c.field.key in want) c.write(settingOrDefault(want[c.field.key], c.field));
    }
  });
  for (const c of fields) c.node.addEventListener("change", draw);
  draw();
  fields[0].node.before(wrap);
}
