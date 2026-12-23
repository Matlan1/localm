// SPDX-License-Identifier: AGPL-3.0-or-later
// Settings > Server & network > Search services: changing a tick keeps the
// order the services are saved in.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const OPTIONS = ["parallel", "keenable", "exa", "you", "tavily", "brave", "wikipedia"];

test("an order set in the terminal stays when one tick changes", () => {
  const { window } = loadAppWithPages();
  const list = (value) => {
    const ctrl = window.buildSettingControl({
      key: "web_search_services", widget: "list", label: "Search services", help: "",
      options: OPTIONS, default: value, group: "Network",
    });
    window.document.body.appendChild(ctrl.node);
    return {
      read: () => [...ctrl.read()],
      changed: () => window.settingControlChanged(ctrl),
      tick: (id) => ctrl.node.querySelector(`input[value="${id}"]`).click(),
    };
  };

  const own = list(["tavily", "you", "parallel", "wikipedia"]);
  assert.equal(own.changed(), false);
  own.tick("you");
  assert.deepEqual(own.read(), ["tavily", "parallel", "wikipedia"]);
  own.tick("you");
  assert.equal(own.changed(), false);
  own.tick("exa");
  own.tick("keenable");
  assert.deepEqual(own.read(), ["tavily", "you", "parallel", "keenable", "exa", "wikipedia"]);

  // The options' own order: a service ticked again goes back to its place.
  const usual = list(["parallel", "exa", "you", "wikipedia"]);
  usual.tick("keenable");
  assert.deepEqual(usual.read(), ["parallel", "keenable", "exa", "you", "wikipedia"]);
  const none = list(null);
  none.tick("wikipedia");
  none.tick("exa");
  assert.deepEqual(none.read(), ["exa", "wikipedia"]);
});
