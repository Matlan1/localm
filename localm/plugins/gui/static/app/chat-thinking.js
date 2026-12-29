// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - thinking in one chat.
 *
 * The list under the message box holds the open chat's choice: "" follows Settings,
 * "on", "off", or "auto" for what the model does by itself. It is stored with the chat's
 * other values (chat.js, CONV_PARAM_FIELDS). A reply that did not go as chosen gets a
 * note, once for each pair of answering model and choice.
 */
"use strict";

// --- ES module imports ---
import { chat, lsSetScoped, pinnedModelName } from "./chat.js";
import { $, safeStorageGet, splitThink } from "./helpers.js";
import { onLanguageReload, t } from "./i18n.js";
import { modelCache, selectedModel } from "./models-sidebar.js";

const TOLD_KEY = "localm.thinkingTold";
// A reasoning block at the start of a reply in marks the page does not draw as one.
const OTHER_THINKING = new RegExp("^\\s*(?:\\[THINK\\].*\\[/THINK\\]|<thought>.*</thought>" +
  "|<\\|START_THINKING\\|>.*<\\|END_THINKING\\|>|\u25c1think\u25b7.*\u25c1/think\u25b7)", "is");
const OTHER_OPENING = /^\s*(?:\[THINK\]|<thought>|<\|START_THINKING\|>|\u25c1think\u25b7)/i;

/** *text* when it is a choice ("on", "off", "auto"), else null. */
export function thinkingChoice(text) {
  return ["on", "off", "auto"].includes(text) ? text : null;
}

/** What the server says was in force for its reply (*r*, a response or an object with the
 *  headers it sent in the stream), or null when it does not say. */
export function parseThinkingHeader(r) {
  const get = r.headers && r.headers.get;
  return thinkingChoice(typeof get === "function" ? r.headers.get("X-Localm-Thinking") : null);
}

/** What Settings says for the model that answers *conv*, or null when another LocaLM
 *  answers for it (its own Settings count) or this server does not say. */
function savedThinking(conv) {
  const model = pinnedModelName(conv) || selectedModel();
  return modelCache.peer_routes?.[model] ? null : thinkingChoice(chat.thinkingDefault);
}

/** Word the first entry of the list for *conv*, with the value of Settings when known. */
export function showSavedThinking(conv) {
  const first = $("p-thinking")?.options[0];
  if (!first) return;
  const saved = savedThinking(conv);
  first.textContent = saved
    ? t("chat.thinking.saved", { value: t(`chat.thinking.value.${saved}`) })
    : t("chat.thinking.savedUnknown");
}

/** Whether a reply came with thinking: its *reasoning* stream, or *text* with a
 *  reasoning block in it. Null when *text* starts with an opening mark that never ends. */
export function hasThinking(reasoning, text) {
  if (reasoning.trim() || splitThink(text).think || OTHER_THINKING.test(text)) return true;
  return OTHER_OPENING.test(text) ? null : false;
}

let _told = null;   // JSON of [model, choice] of the last note, "" for none, null before it is read

/** Set `reply.thinkingNote` when *reply* did not go as *asked* (a choice, or null when
 *  it is not known what was in force), going by *thought* (hasThinking):
 *  "without" for on and no thinking, "anyway" for off and thinking. Not for the pair of
 *  model and choice noted last; a reply that went as asked ends that. *finished* is false
 *  for a reply that did not come to its end, whose thinking may be missing. */
export function noteThinking(reply, asked, thought, finished) {
  if (asked === "on" && !thought && (!finished || thought === null)) return;
  const note = asked === "on" && !thought ? "without" : asked === "off" && thought ? "anyway" : "";
  if (_told === null) _told = chat.privacy ? "" : safeStorageGet(TOLD_KEY) || "";
  const now = note ? JSON.stringify([reply.model || "", asked]) : "";
  if (now === _told) return;
  _told = now;
  lsSetScoped(TOLD_KEY, now);
  if (note) reply.thinkingNote = note;
}

// Another window of this browser wrote what was noted last.
window.addEventListener("storage", (e) => { if (e.key === TOLD_KEY) _told = e.newValue || ""; });

onLanguageReload(() => showSavedThinking(chat.conversations.find((c) => c.id === chat.activeId)));
