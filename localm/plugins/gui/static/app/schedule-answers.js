// SPDX-License-Identifier: AGPL-3.0-or-later
// "When the coder schedules work": whether a job the coder sets up waits for the user.
// The answer for everything is the setting coder_schedules, a folder can have its own.
// It is given on a job's card, in Settings and in the window that starts a session.
import { $, authHeaders, el, toast } from "./helpers.js";
import { t, tn } from "./i18n.js";

const SCHEDULES_URL = "/api/coder/schedule-choices";
const SCHEDULE_CHOICES = ["ask", "risky", "start"];

const scheduleAnswerText = (choice) => t(`settings.field.coderSchedules.option.${choice}`);

async function scheduleRequest(url, method = "GET", body = undefined) {
  const r = await fetch(url, { method, headers: authHeaders(), body: body && JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : r.statusText);
  return data;
}

/** Keep *choice* for *folder*, null drops it; without a folder it is the answer for all. */
const keepScheduleAnswer = (choice, folder) => (folder ? scheduleRequest(SCHEDULES_URL, "PUT", { folder, choice })
  : scheduleRequest("/v1/config", "PATCH", { coder_schedules: choice }));

const answerFor = (folder) => scheduleRequest(`${SCHEDULES_URL}?folder=${encodeURIComponent(folder)}`);

/** What an answer is for: this folder, all folders, or the folder above that is stricter. */
const answerPlace = ({ of }) => (of === "all" ? t("coder.schedule.placeAll")
  : of === "folder" ? t("coder.schedule.placeFolder") : of);

function scheduleSelect(first = "") {
  const select = el("select");
  for (const choice of first ? ["", ...SCHEDULE_CHOICES] : SCHEDULE_CHOICES) {
    const option = el("option", "", choice ? scheduleAnswerText(choice) : first);
    option.value = choice;
    select.appendChild(option);
  }
  return select;
}

/** The question on a job's card whether the coder asks before the next ones. `folder()` is
 *  the job's folder; `saved()` runs after an answer was kept. `show(answer)` draws the
 *  server's answer: open until the user has chosen, then one line. */
export function scheduleQuestion(id, folder, saved) {
  const box = el("details", "think-block sched-next");
  const summary = el("summary");
  const form = el("div");
  const said = el("div", "sub");
  said.setAttribute("aria-live", "polite");
  for (const choice of SCHEDULE_CHOICES) {
    const label = el("label", "sched-answer");
    const radio = el("input");
    Object.assign(radio, { type: "radio", name: `sched-next-${id}`, value: choice });
    label.append(radio, " ", scheduleAnswerText(choice));
    form.appendChild(label);
    if (choice !== "ask") form.appendChild(el("div", "sub", t(`coder.schedule.${choice}Hint`)));
  }
  const row = el("div", "buttons");
  const where = el("select");
  for (const [value, key] of [["folder", "thisFolder"], ["all", "everything"]]) {
    const option = el("option", "", t(`coder.schedule.${key}`));
    option.value = value;
    where.appendChild(option);
  }
  where.setAttribute("aria-label", t("coder.schedule.for"));
  const save = el("button", "btn-secondary", t("coder.schedule.save"));
  let touched = false;
  let first = true;
  save.onclick = async () => {
    save.disabled = true;
    try {
      const all = where.value === "all";
      await keepScheduleAnswer(form.querySelector("input:checked").value, all ? "" : folder());
      touched = false;
      said.textContent = t("coder.schedule.saved");
      const { answer } = all ? await answerFor(folder()) : {};
      if (answer && answer.of !== "all") {
        said.textContent = t(answer.of === "folder" ? "coder.schedule.savedOther" : "coder.schedule.savedAbove",
          { answer: scheduleAnswerText(answer.choice), place: answer.of });
      }
      saved();
    } catch (e) {
      said.textContent = t("coder.schedule.saveFailed", { error: e.message });
    }
    save.disabled = false;
  };
  row.append(el("span", "sub", t("coder.schedule.for")), where, save);
  form.append(row, said);
  form.addEventListener("change", () => { touched = true; });
  box.append(summary, form);
  return { box, show(answer) {
    box.hidden = !answer;
    if (!answer) return;
    summary.textContent = answer.chosen && answer.choice
      ? t("coder.schedule.now", { answer: scheduleAnswerText(answer.choice), place: answerPlace(answer) })
      : t("coder.schedule.question");
    if (first) box.open = !answer.chosen;
    first = false;
    if (touched) return;
    form.querySelector(`input[value="${answer.choice || "ask"}"]`).checked = true;
    where.value = answer.of === "all" && answer.chosen ? "all" : "folder";
  } };
}

let scheduleOfferOff = false;

/** Settings kept "Ask me first": the box below the field offers to turn off what is on. */
export function noteGeneralAnswer(choice) { if (choice) scheduleOfferOff = choice === "ask"; }

/** What Settings shows below the general answer: the jobs of the coder that are on, right
 *  after "Ask me first" was chosen, and the folders with their own answer. */
export function buildScheduleAnswers() {
  const box = el("div", "sched-answers");
  let sent = Promise.resolve();
  // The button that was pressed is gone after a redraw.
  const focus = () => (box.querySelector("summary") || box.parentElement?.querySelector("select"))?.focus();
  const draw = (data) => {
    box.textContent = "";
    if (scheduleOfferOff && data.on) {
      const row = el("div", "buttons sched-on");
      const off = el("button", "btn-secondary", t("settings.schedules.turnOff"));
      const leave = el("button", "btn-secondary", t("settings.schedules.leave"));
      off.onclick = () => change(scheduleRequest(`${SCHEDULES_URL}/turn-off`, "POST"),
        () => { scheduleOfferOff = false; });
      leave.onclick = () => { scheduleOfferOff = false; row.remove(); focus(); };
      row.append(el("span", "", tn("settings.schedules.on", data.on)), off, leave);
      box.appendChild(row);
    }
    if (!data.folders) {
      const discard = el("button", "btn-secondary", t("settings.schedules.discard"));
      discard.onclick = () => change(scheduleRequest(`${SCHEDULES_URL}/discard`, "POST"));
      box.append(el("div", "modal-warn", t("settings.schedules.unreadable")),
        el("div", "sub", t("settings.schedules.discardHint")), discard);
    }
    if (!data.folders?.length) return;
    const list = el("details", "think-block");
    list.open = true;
    list.appendChild(el("summary", "", t("settings.schedules.folders", { count: data.folders.length })));
    for (const { folder, choice, state } of data.folders) {
      const row = el("div", "buttons sched-folder");
      const general = el("button", "btn-secondary", t("settings.schedules.general"));
      general.onclick = () => change(sent.catch(() => {}).then(() => keepScheduleAnswer(null, folder)));
      row.appendChild(el("span", "sched-path", folder));
      if (state === "ok") {
        row.appendChild(folderSelect(folder, choice));
      } else {
        row.appendChild(el("span", "sub", t(`settings.schedules.${state}`)));
      }
      row.appendChild(general);
      list.appendChild(row);
    }
    said.textContent = "";
    box.append(list, said);
  };
  const said = el("div", "sub");
  said.setAttribute("aria-live", "polite");
  // An arrow key changes the select at once. The answer is kept when the person is done:
  // on Enter, on leaving the select, or on a pick with the mouse.
  const folderSelect = (folder, choice) => {
    const select = scheduleSelect();
    let kept = choice;
    let moving = false;
    const save = async () => {
      if (select.value === kept) return;
      const before = kept;
      kept = select.value;
      try {
        await (sent = keepScheduleAnswer(kept, folder));
        said.textContent = t("coder.schedule.saved");
      } catch (e) {
        select.value = kept = before;
        said.textContent = t("coder.schedule.saveFailed", { error: e.message });
      }
    };
    select.value = choice;
    select.setAttribute("aria-label", folder);
    select.onkeydown = (e) => { moving = e.key !== "Enter"; if (!moving) save(); };
    select.onpointerdown = () => { moving = false; };
    select.onchange = () => { if (!moving) save(); };
    select.onblur = save;
    return select;
  };
  const load = () => scheduleRequest(SCHEDULES_URL).then(draw, () => { box.textContent = ""; });
  const change = async (sent, then = () => {}) => {
    try {
      const data = await sent;
      then();
      draw(data);
      focus();
    } catch (e) {
      toast(t("coder.schedule.saveFailed", { error: e.message }), true);
      load();
    }
  };
  load();
  return box;
}

let scheduleShownFor = "";

/** The answer for the folder typed in the window that starts a session. Hidden for whoever
 *  may not give one and while the Jobs plugin is off. */
export async function showFolderAnswer(cwd) {
  const box = $("setup-schedules");
  if (!box) return;
  const picked = $("setup-schedules-answer");
  if (picked && scheduleShownFor === cwd && picked.value !== picked.dataset.shown) return;
  if (scheduleShownFor !== cwd) box.textContent = "";
  scheduleShownFor = cwd;
  let data = null;
  try {
    data = cwd ? await answerFor(cwd) : null;
  } catch { /* not the owner, or no such folder: nothing to choose */ }
  if (scheduleShownFor !== cwd) return;
  box.textContent = "";
  box.hidden = !(data && data.jobs && data.without.choice);
  if (box.hidden) return;
  const { choice, of } = data.without;
  const select = scheduleSelect(t(of === "all" ? "coder.schedule.generalNow" : "coder.schedule.aboveNow",
    { answer: scheduleAnswerText(choice), place: of }));
  select.id = "setup-schedules-answer";
  if (data.answer.replaced) {
    const option = el("option", "", t("settings.schedules.replaced"));
    option.value = "replaced";
    select.prepend(option);
  }
  select.value = data.answer.replaced ? "replaced" : data.answer.of === "folder" ? data.answer.choice : "";
  select.dataset.shown = select.value;
  const label = el("label", "", t("coder.setup.schedulesLabel"));
  label.htmlFor = select.id;
  box.append(label, select);
}

/** Keep what was picked there for *cwd*; an answer nobody changed is not written. */
export async function keepFolderAnswer(cwd) {
  const select = $("setup-schedules-answer");
  if (!select || scheduleShownFor !== cwd || select.value === select.dataset.shown) return;
  try {
    await keepScheduleAnswer(select.value || null, cwd);
    select.dataset.shown = select.value;
  } catch (e) {
    toast(t("coder.schedule.saveFailed", { error: e.message }), true);
  }
}
