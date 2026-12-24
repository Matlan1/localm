// SPDX-License-Identifier: AGPL-3.0-or-later
// The GUI's t() for a plugin module that a test loads without the GUI shell,
// reading the real English catalog, and a pageText() that leaves a text as it is.
import { I18N_EN } from "../localm/plugins/gui/static/app/i18n-en.js";

export function giveCatalog(win) {
  win.t = (key, params) => String(I18N_EN[key] ?? key).replace(
    /\{(\w+)\}/g,
    (whole, name) => (params && Object.hasOwn(params, name) ? String(params[name]) : whole));
  win.pageText ??= (text) => String(text ?? "");
  return win;
}
