// SPDX-License-Identifier: AGPL-3.0-or-later
// Every name a page script uses is declared in it or imported. The other tests
// join the scripts into one scope, where a missing import is not noticed.
import { test } from "node:test";
import assert from "node:assert/strict";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ESLint } from "eslint";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

test("the page's scripts import every name they use", async () => {
  const results = await new ESLint({ cwd: ROOT }).lintFiles(
    ["localm/plugins/gui/static/app/**/*.js", "localm/plugins/gui/static/pages/**/*.js"]);
  assert.ok(results.length > 20, `read ${results.length} scripts`);
  const missing = results.flatMap(({ filePath, messages }) => messages
    .filter(({ ruleId, fatal }) => fatal || ruleId === "no-undef")
    .map(({ line, message }) => `${filePath}:${line} ${message}`));
  assert.deepEqual(missing, []);
});
