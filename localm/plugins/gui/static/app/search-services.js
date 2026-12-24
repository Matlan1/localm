// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - web search services: the list with ticks, order and keys, the
   window that shows it, the steps for a free key, the sentences that say who
   gets the search words, and the line with buttons under a search's result. */
"use strict";

// --- ES module imports (auto-generated boundary; bodies unchanged) ---
import { webSearchLines } from "./chat.js";
import { $, authHeaders, closeModal, el, openModal, pluginEntry, toast } from "./helpers.js";
import { t, tn } from "./i18n.js";
import { saveWebServices, webNameList, webServices, webServicesKnown } from "./settings-perf.js";

const WIKIPEDIA_ID = "wikipedia";
// The service of the three steps for a free key.
const FREE_KEY_ID = "tavily";
// Shown under "Advanced" while it is not ticked.
const FOLDED_ID = "brave";

/** Two lines for *services* ([{id, label, words}], in the order they are asked)
 *  and *wikipedia* (asked last): where the search words go, and what those
 *  companies do with them ("" for none). */
export function searchWordsLines(services, wikipedia) {
  if (!services.length) return [t("web.services.wikipediaOnly"), ""];
  const [first, ...rest] = services.map((s) => s.label);
  const others = webNameList(rest, "web.services.orList");
  let where = t(rest.length || wikipedia ? "web.services.go" : "web.services.goOnly", { first });
  if (rest.length) {
    where += " " + t(wikipedia ? "web.services.nextThenWikipedia" : "web.services.next", { others });
  } else if (wikipedia) {
    where += " " + t("web.services.nextWikipedia");
  }
  const uses = [];
  const train = services.filter((s) => s.words === "train");
  if (train.length && train.length === services.length) {
    uses.push(t(train.length > 1 ? "web.services.keep" : "web.services.keepOne"));
  } else if (train.length) {
    uses.push(tn("web.services.keepNamed", train.length,
      { names: webNameList(train.map((s) => s.label), "web.services.andList") }));
  }
  if (services.some((s) => s.words === "improve")) uses.push(t("web.services.tavily"));
  if (services.some((s) => s.words === "keep")) uses.push(t("web.services.brave"));
  if (services.some((s) => s.id === "keenable")) uses.push(t("web.services.keenable"));
  return [where, uses.join(" ")];
}

// What a key test says, by the reason the server gives; any other reason reads
// as a busy service.
const KEY_REASONS = {
  bad_key: "web.services.keyWrong", no_key: "web.services.keyWrong",
  used_up: "chat.web.usedUp", denied: "chat.web.notAllowed",
  unreachable: "web.services.keyUnreachable",
};

/** Try a key at *service* (one of the `all` entries of webServices): *body* is
 *  {key} or {from_environment: true}. The server saves a key that works.
 *  Returns {ok, text}. */
async function tryServiceKey(service, body, netOff) {
  const name = { service: service.label };
  if (netOff) return { ok: false, text: t("web.services.netOff") };
  try {
    const r = await fetch("/api/web/services/key", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ service: service.id, ...body }),
    });
    const data = await r.json().catch(() => ({}));
    if (r.ok && data.ok) {
      return { ok: true, text: [t("web.services.keyWorks"), ...(data.warnings || [])].join(" ") };
    }
    if (r.ok) return { ok: false, text: t(KEY_REASONS[data.reason] || "web.services.keyBusy", name) };
    if (r.status === 400) return { ok: false, text: t("web.services.keyWrong", name) };
    return { ok: false, text: t("settings.perf.saveFailedToast", { message: data.detail || r.statusText }) };
  } catch (e) {
    return { ok: false, text: t("settings.perf.saveFailedToast", { message: e.message }) };
  }
}

/** A link to *service*'s key page that looks like a button. */
function keyPageLink(service, label) {
  const a = el("a", "btn-secondary svc-link", label);
  a.href = service.key_page;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

/** The field for a key of the service named *service*. */
function keyInput(service) {
  const input = el("input");
  input.type = "password";
  input.autocomplete = "off";
  input.placeholder = t("web.services.pasteKey");
  input.setAttribute("aria-label", `${service}: ${t("web.services.pasteKey")}`);
  return input;
}

function messageLine(message) {
  const line = el("div", "svc-message" + (message ? (message.ok ? " good" : " bad") : ""),
    message ? message.text : "");
  line.setAttribute("role", "status");
  return line;
}

/** Why the services could not be read: {text, plugins}. *plugins* is true when the web
 *  plugin is off or not installed, so the Plugins page helps and trying again does not. */
async function whyNoServices() {
  const plugin = await pluginEntry("web");
  if (!plugin || plugin.active) return { text: t("web.services.listFailed"), plugins: false };
  return { text: t(plugin.installed ? "web.services.pluginDisabled" : "web.services.pluginMissing"),
           plugins: true };
}

// The list built last: takes the result of a key test whose own list is gone
// from the page (Settings drawn again meanwhile).
let newestList = null;

/** The list of search services as an element: ticks, order, "Only this one",
 *  keys, and under it who gets the search words. *ids* are the ids it may hold,
 *  *value* the ticked ones in order. `read()` and `write(ids)` work at once; the
 *  rows appear when `load()` has read the services from the server. *onChange*
 *  runs after each change of the value by the person. With *ownServer* the list
 *  also has the address of a SearXNG server (`address()`). *focus* is the id
 *  whose key is open from the start. *info* is an answer of webServices to draw
 *  the rows from at once, without `load()`. */
export function buildServicesList(ids, value, { onChange = () => {}, ownServer = false, focus = "",
                                                info = null } = {}) {
  const node = el("div", "svc-list");
  let order = [];
  let on = new Set();
  // whyNoServices, once a read failed.
  let failed = null;
  let openAdvanced = false;
  let address = (ownServer && info && info.own_address) || "";
  const openKeys = new Set(focus ? [focus] : []);
  const messages = new Map();
  // Keys typed and not accepted yet, by service.
  const typed = new Map();

  const set = (v) => {
    const ticked = (Array.isArray(v) ? v : []).filter((id) => ids.includes(id));
    on = new Set(ticked);
    // An order other than that of *ids* comes first, the rest behind it.
    const usual = ticked.every((id, i) => i === 0 || ids.indexOf(ticked[i - 1]) < ids.indexOf(id));
    order = [...new Set([...(usual ? [] : ticked), ...ids])].filter((id) => id !== WIKIPEDIA_ID);
  };
  const read = () => [...order, WIKIPEDIA_ID].filter((id) => on.has(id));
  const lacksKey = (s) => s.needs_key && !["stored", "unreadable"].includes(s.key);

  const load = async () => {
    const got = await webServices();
    failed = got && Array.isArray(got.all) ? null : await whyNoServices();
    if (!failed) info = got;
    draw();
  };

  // Put the keyboard focus on *part* of the row of *id*, on its tick when that
  // part is gone or disabled. Focus outside the list is left where it is.
  const focusPart = (id, part) => {
    const at = node.ownerDocument.activeElement;
    if (at && at !== node.ownerDocument.body && !node.contains(at)) return;
    const box = node.querySelector(`[data-service="${id}"]`);
    const back = box && box.querySelector(`[data-part="${part}"]`);
    if (box) (back && !back.disabled ? back : box.querySelector("input")).focus();
  };

  // Redraw after a change by the person.
  const changed = (id, part) => {
    draw();
    focusPart(id, part);
    onChange();
  };

  // Show how a key test of *s* ended; a key that works ticks its service and
  // puts it in front.
  const settleKey = async (s, result) => {
    messages.set(s.id, result);
    if (!result.ok) {
      draw();
      focusPart(s.id, "key");
      return;
    }
    typed.delete(s.id);
    if (!((info && info.order) || []).includes(s.id)) {
      result.text += " " + t("web.services.pressSave", { service: s.label });
    }
    on.add(s.id);
    order = [s.id, ...order.filter((id) => id !== s.id)];
    await load();
    focusPart(s.id, "tick");
    onChange();
  };

  const tryKey = async (s, body, button) => {
    button.disabled = true;
    const result = await tryServiceKey(s, body, info.net_off);
    await (node.isConnected || !newestList ? settleKey : newestList)(s, result);
  };

  const removeKey = async (s, button) => {
    button.disabled = true;
    try {
      const r = await fetch("/v1/config", {
        method: "PATCH", headers: authHeaders(),
        body: JSON.stringify({ [s.key_setting]: "" }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    } catch (e) {
      messages.set(s.id, { ok: false, text: t("settings.perf.saveFailedToast", { message: e.message }) });
      draw();
      focusPart(s.id, "key");
      return;
    }
    messages.delete(s.id);
    if (s.needs_key) on.delete(s.id);
    await load();
    focusPart(s.id, "key");
    onChange();
  };

  const keyPart = (s) => {
    const box = el("details", "svc-key");
    box.open = openKeys.has(s.id);
    box.ontoggle = () => { box.open ? openKeys.add(s.id) : openKeys.delete(s.id); };
    box.appendChild(el("summary", "", t("web.services.key")));
    if (s.key === "stored") {
      const saved = el("div", "svc-line");
      saved.appendChild(el("span", "", t("web.services.keySaved")));
      const remove = el("button", "btn-secondary", t("web.services.keyRemove"));
      remove.type = "button";
      remove.onclick = () => removeKey(s, remove);
      saved.appendChild(remove);
      box.appendChild(saved);
    } else if (s.key === "env") {
      const found = el("div", "svc-line");
      found.appendChild(el("span", "",
        t("web.services.keyFound", { service: s.label, name: s.key_variable })));
      const use = el("button", "btn-secondary", t("web.services.keyUse"));
      use.type = "button";
      use.onclick = () => tryKey(s, { from_environment: true }, use);
      found.appendChild(use);
      box.appendChild(found);
    }
    const line = el("div", "svc-line");
    const input = keyInput(s.label);
    input.dataset.part = "key";
    input.value = typed.get(s.id) || "";
    input.oninput = () => typed.set(s.id, input.value);
    const test = el("button", "btn-secondary", t("web.services.test"));
    test.type = "button";
    test.onclick = () => {
      const key = input.value.trim();
      if (key) { tryKey(s, { key }, test); return; }
      messages.set(s.id, { ok: false, text: t("web.services.keyEmpty") });
      draw();
      focusPart(s.id, "key");
    };
    input.onkeydown = (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      if (!test.disabled) test.onclick();
    };
    line.append(keyPageLink(s, t("web.services.getKey")), input, test);
    box.appendChild(line);
    return box;
  };

  // A small button of the row of *s*; *label* names it when *text* is a sign.
  const small = (s, part, text, label, onClick) => {
    const b = el("button", "btn-secondary svc-small", text);
    b.type = "button";
    b.dataset.part = part;
    if (label) b.title = label;
    b.setAttribute("aria-label", `${s.label}: ${label || text}`);
    b.onclick = onClick;
    return b;
  };

  const row = (s, shown) => {
    const box = el("div", "svc-row" + (on.has(s.id) ? " on" : ""));
    box.dataset.service = s.id;
    const head = el("div", "svc-head");
    const name = el("label", "svc-name");
    const tick = el("input");
    tick.type = "checkbox";
    tick.checked = on.has(s.id);
    tick.dataset.part = "tick";
    tick.onchange = () => {
      messages.delete(s.id);
      if (!tick.checked) on.delete(s.id);
      else if (!lacksKey(s)) on.add(s.id);
      else {
        messages.set(s.id, { ok: false, text: t("chat.web.noKey", { service: s.label }) });
        openKeys.add(s.id);
      }
      changed(s.id, "tick");
    };
    name.append(tick, el("b", "", s.label), el("span", "svc-about", t("web.services.about." + s.id)));
    head.appendChild(name);
    if (s.id !== WIKIPEDIA_ID) {
      if (!lacksKey(s)) {
        head.appendChild(small(s, "only", t("web.services.only"), "", () => {
          on = new Set([s.id]);
          changed(s.id, "only");
        }));
      }
      const at = shown.indexOf(s.id);
      const move = (step, part, sign, label) => {
        const other = shown[at + step];
        const b = small(s, part, sign, t(label), () => {
          const [i, j] = [order.indexOf(s.id), order.indexOf(other)];
          [order[i], order[j]] = [other, s.id];
          changed(s.id, part);
        });
        b.disabled = other === undefined;
        head.appendChild(b);
      };
      move(-1, "up", "▲", "web.services.up");
      move(1, "down", "▼", "web.services.down");
    }
    box.appendChild(head);
    if (s.takes_key) box.appendChild(keyPart(s));
    box.appendChild(messageLine(messages.get(s.id)));
    return box;
  };

  const says = el("div");
  const say = () => {
    if (address) {
      says.replaceChildren(el("p", "web-ask-say", t("web.services.ownOnly")));
      return;
    }
    const asked = order.filter((id) => on.has(id)).map((id) => info.all.find((s) => s.id === id));
    says.replaceChildren(...searchWordsLines(asked.filter(Boolean), on.has(WIKIPEDIA_ID))
      .filter(Boolean).map((line) => el("p", "web-ask-say", line)));
  };

  const draw = () => {
    if (!info) {
      node.replaceChildren(failed ? el("p", "sub", failed.text) : "");
      if (failed && failed.plugins) {
        const open = el("button", "btn-secondary", t("browser.setup.openPlugins"));
        open.type = "button";
        open.onclick = () => window.showView("plugins");
        node.appendChild(open);
      }
      return;
    }
    const rows = el("div", "svc-rows");
    const rest = () => {
      rows.classList.toggle("off", !!address);
      rows.toggleAttribute("inert", !!address);
    };
    rest();
    const byId = new Map(info.all.map((s) => [s.id, s]));
    const folded = (id) => id === FOLDED_ID && !on.has(id);
    const known = order.filter((id) => byId.has(id));
    const shown = known.filter((id) => !folded(id));
    for (const id of shown) rows.appendChild(row(byId.get(id), shown));
    if (ids.includes(WIKIPEDIA_ID)) rows.appendChild(row({ id: WIKIPEDIA_ID, label: "Wikipedia" }, shown));
    const more = el("details", "svc-advanced");
    more.open = openAdvanced || openKeys.has(FOLDED_ID);
    more.ontoggle = () => { openAdvanced = more.open; };
    more.appendChild(el("summary", "", t("web.services.advanced")));
    for (const id of known.filter(folded)) more.appendChild(row(byId.get(id), [id]));
    if (ownServer) {
      const own = el("label", "svc-own");
      own.append(el("b", "", t("web.services.own")), el("span", "svc-about", t("web.services.ownAbout")));
      const input = el("input");
      input.type = "text";
      input.value = address;
      input.placeholder = "http://192.168.1.10:8080";
      input.oninput = () => {
        address = input.value.trim();
        rest();
        say();
      };
      own.appendChild(input);
      more.appendChild(own);
    }
    say();
    node.replaceChildren(rows, ...(more.children.length > 1 ? [more] : []), says);
  };

  set(value);
  if (info) draw();
  newestList = settleKey;
  return { node, read, load, write: (v) => { set(v); draw(); }, address: () => address };
}

/** Open the window with the list. *first* holds the ids ticked at the start when
 *  no choice is made yet, otherwise the saved choice is shown. *search* says that
 *  saving also starts a search. *focus* opens the key of that service. *back* runs
 *  when the window is left without saving (x, Escape), otherwise it just closes.
 *  *wanted* is asked after the services were read: false opens nothing. After a
 *  save the window closes and *saved* runs, unless the person closed it before. */
export async function openServicesWindow({ first = null, search = !!first, focus = "", back = null,
                                           wanted = () => true, saved = () => {} } = {}) {
  const info = await webServices();
  if (!wanted()) return;
  if (!info || !Array.isArray(info.all)) {
    toast((await whyNoServices()).text, true);
    return;
  }
  let saving = false;
  const list = buildServicesList([...info.all.map((s) => s.id), WIKIPEDIA_ID],
    first || info.order, { ownServer: true, focus, info });
  openModal(t("web.services.title"), (body) => {
    body.appendChild(el("p", "", t("web.services.intro")));
    body.appendChild(list.node);
    const failed = el("p", "modal-warn");
    failed.setAttribute("role", "alert");
    body.appendChild(failed);
    const actions = el("div", "actions web-ask-actions");
    const save = el("button", "btn-primary",
      t(search ? "web.services.saveAndSearch" : "web.services.save"));
    save.onclick = async () => {
      const ids = list.read();
      const address = list.address();
      if (!ids.length && !address) {
        failed.textContent = t("web.services.tickOne");
        return;
      }
      failed.textContent = "";
      saving = save.disabled = true;
      try {
        await saveWebServices(ids, address === (info.own_address || "") ? undefined : address);
      } catch (e) {
        failed.textContent = t("settings.perf.saveFailedToast", { message: e.message });
        saving = save.disabled = false;
        return;
      }
      await webServices();
      if (!body.contains(list.node) || $("modal").style.display === "none") return;
      $("modal").style.display = "none";
      saved();
    };
    actions.appendChild(save);
    body.appendChild(actions);
  }, back && (() => { if (!saving) back(); }));
}

/** Open the three steps for a free key. A key that works is saved and its
 *  service is put in front of the saved choice, in one step with the button.
 *  *again* repeats what failed and gives the window a button for it; without it
 *  the window closes. */
export async function openFreeKeySteps(again = null) {
  const info = await webServices();
  const service = info && (info.all || []).find((s) => s.id === FREE_KEY_ID);
  if (!service) {
    $("modal").style.display = "none";
    toast((await whyNoServices()).text, true);
    return;
  }
  openModal(t("web.freeKey.title"), (body) => {
    const panel = el("div");
    body.appendChild(panel);
    panel.appendChild(el("p", "", t("web.freeKey.intro")));
    const steps = el("ol", "svc-steps");
    const step = (text, ...parts) => {
      const li = el("li");
      li.append(el("span", "", t(text)), ...parts);
      steps.appendChild(li);
    };
    const input = keyInput(service.label);
    step("web.freeKey.step1", keyPageLink(service, t("web.freeKey.open")));
    step("web.freeKey.step2");
    step("web.freeKey.step3", input);
    panel.appendChild(steps);
    let line = messageLine(null);
    panel.appendChild(line);
    const say = (message) => {
      const next = messageLine(message);
      line.replaceWith(next);
      line = next;
    };
    panel.appendChild(el("p", "sub", t("web.freeKey.uses")));
    const actions = el("div", "actions web-ask-actions");
    const other = el("button", "btn-secondary svc-text", t("web.freeKey.other"));
    other.type = "button";
    other.onclick = () => openServicesWindow({ back: () => openFreeKeySteps(again) });
    const save = el("button", "btn-primary", t("web.freeKey.save"));
    save.onclick = async () => {
      const key = input.value.trim();
      if (!key) { say({ ok: false, text: t("web.services.keyEmpty") }); return; }
      save.disabled = true;
      const result = await tryServiceKey(service, { key }, info.net_off);
      // Closed or left meanwhile: a key that works stays saved, its service off.
      if (!panel.isConnected || $("modal").style.display === "none") return;
      if (result.ok) {
        const others = info.order.length ? info.order : [WIKIPEDIA_ID];
        try {
          await saveWebServices([FREE_KEY_ID, ...others.filter((id) => id !== FREE_KEY_ID)]);
          await webServices();
          input.value = "";
        } catch (e) {
          result.ok = false;
          result.text = t("settings.perf.saveFailedToast", { message: e.message });
        }
      }
      save.disabled = false;
      say(result);
      if (!result.ok) return;
      if (!again) { closeModal(); toast(result.text); return; }
      save.textContent = t("chat.web.retry");
      save.onclick = () => { closeModal(); again(); };
    };
    actions.append(other, save);
    panel.appendChild(actions);
  });
}

/** What a person can do about the search with *notice* (SearchNotice), or null
 *  for nothing: {busy, byChoice, badKey (the entry), other}. */
export function searchTrouble(notice) {
  const asked = notice.asked || [];
  const has = (...reasons) => asked.find(
    (a) => a.service !== WIKIPEDIA_ID && reasons.includes(a.reason));
  const trouble = {
    busy: !!has("busy", "silent", "refused", "unreadable") &&
      !!(notice.only_wikipedia ? notice.chosen : !notice.answered),
    byChoice: !!notice.only_wikipedia &&
      (!notice.chosen || !asked.some((a) => a.service !== WIKIPEDIA_ID)),
    badKey: has("bad_key"),
    other: !!has("used_up", "no_key"),
  };
  return Object.values(trouble).some(Boolean) ? trouble : null;
}

/** Append to *row* the lines under the result of the search *ev* (webSearchLines)
 *  and the buttons that help with it. *again(opts)* searches the same question
 *  once more, with {offer: true} after asking which services to use; without it
 *  those buttons are left out. A choice is changed by the owner only; anyone else
 *  is told to ask the owner. */
export function appendSearchOffer(row, ev, again = null) {
  const lines = webSearchLines(ev);
  const ownServerFailed = ev.tool === "search" && ev.status === "failed" && !ev.notice;
  if (!lines.length && !ownServerFailed) return;
  const box = el("div", "search-offer");
  if (lines.length) box.appendChild(el("span", "", lines.join(" ")));
  row.appendChild(box);
  const button = (label, onClick) => {
    const b = el("button", "btn-secondary", t(label));
    b.type = "button";
    b.onclick = onClick;
    box.appendChild(b);
  };
  const trouble = ev.notice ? searchTrouble(ev.notice) : null;
  if (!trouble && !ownServerFailed) return;
  const { busy, byChoice, badKey } = trouble || {};
  if (busy && again) button("chat.web.retry", () => again({}));
  webServicesKnown().then((info) => {
    if (!info || info.own_server !== ownServerFailed) {
      if (!lines.length) box.remove();
      return;
    }
    if (!info.can_change) {
      if (byChoice) box.appendChild(el("span", "", t("web.services.askOwner")));
      if (!lines.length) box.remove();
      return;
    }
    const freeKey = (info.all || []).find((s) => s.id === FREE_KEY_ID);
    if (byChoice && again) button("chat.web.search", () => again({ offer: true }));
    else if (badKey) button("chat.web.changeKey", () => openServicesWindow({ focus: badKey.service }));
    else if (busy && freeKey && freeKey.key !== "stored") {
      button("web.freeKey.title", () => openFreeKeySteps(again && (() => again({}))));
    } else button("web.services.choose", () => openServicesWindow());
  });
}
