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
// Openings of a reasoning block the page does not draw as one.
const OTHER_THINKING = /^\s*(?:\[THINK\]|<thought>|<\|START_THINKING\|>|\u25c1think\u25b7)/i;

/** *text* when it is a choice ("on", "off", "auto"), else null. */
export function thinkingChoice(text) {
  return ["on", "off", "auto"].includes(text) ? text : null;
}

/** What Settings says for the model that answers *conv*, or null when another LocaLM
 *  answers for it (its own Settings count) or this server does not say. */
export function savedThinking(conv) {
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

/** True when a reply came with thinking: its *reasoning* stream, or *text* with a
 *  reasoning block in it. */
export function hasThinking(reasoning, text) {
  return !!(reasoning.trim() || splitThink(text).think || OTHER_THINKING.test(text));
}

let _told = null;   // JSON of [model, choice] of the last note, "" for none, null before it is read

/** Set `reply.thinkingNote` when *reply* did not go as *asked* (a choice, or null):
 *  "without" for on and no thinking, "anyway" for off and thinking. Not for the pair of
 *  model and choice noted last; a reply that went as asked ends that. *finished* is false
 *  for a stopped reply, whose thinking may not have begun. */
export function noteThinking(reply, asked, thought, finished) {
  if (asked === "on" && !thought && !finished) return;
  const note = asked === "on" && !thought ? "without" : asked === "off" && thought ? "anyway" : "";
  if (_told === null) _told = chat.privacy ? "" : safeStorageGet(TOLD_KEY) || "";
  const now = note ? JSON.stringify([reply.model || "", asked]) : "";
  if (now === _told) return;
  _told = now;
  lsSetScoped(TOLD_KEY, now);
  if (note) reply.thinkingNote = note;
}

onLanguageReload(() => showSavedThinking(chat.conversations.find((c) => c.id === chat.activeId)));
