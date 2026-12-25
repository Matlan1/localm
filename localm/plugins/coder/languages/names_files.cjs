// SPDX-License-Identifier: AGPL-3.0-or-later
// A formatter of ESLint: every file it looked at, with the errors in it, or with the word that it was left out.
"use strict";

module.exports = (results) => results.map((file) => [file.filePath, ...file.messages
  .filter((said) => said.severity === 2 || said.message.startsWith("File ignored"))
  .map((said) => `  ${said.line || 0}:${said.column || 0}  ${said.severity === 2 ? "error" : "warning"}  ${said.message.replace(/\s+/g, " ")}  ${said.ruleId || ""}`.trimEnd())]
  .join("\n")).join("\n\n");
