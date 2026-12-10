// SPDX-License-Identifier: AGPL-3.0-or-later
// A model that ends its reasoning with a </think> it never opened (a Gemma 4
// finetune's <channel|>, scrubbed to a close on a line of its own): the text
// before the close is shown as reasoning, never as the answer, and is never sent
// back to the model. A close within a line, or in code, is text.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const REASONING = "The user wants a winner check. I will patch the file.";
const REPLY = REASONING + "\n</think>\nI added check_winner().";

const plain = (o) => JSON.parse(JSON.stringify(o));

test("a lone close ends the reasoning in the split, the history and the live view", () => {
  const { window: win } = loadApp();
  assert.deepEqual(plain(win.splitThink(REPLY)),
    { think: REASONING, open: false, rest: "\nI added check_winner()." });
  assert.equal(win.stripThink(REPLY), "I added check_winner().");
  assert.equal(win.liveThinkText("", REPLY, true),
    "<think>\n" + REASONING + "\n</think>\nI added check_winner().");
  assert.equal(win.liveThinkText("earlier", REPLY),
    "<think>\nearlier\n" + REASONING + "\n</think>\nI added check_winner().");
});

test("the rendered reply shows the reasoning in its box and no stray tag", () => {
  const { window: win } = loadApp();
  const target = win.document.createElement("div");
  win.document.body.appendChild(target);
  win.renderMarkdown(target, win.liveThinkText("", REPLY, true));
  const box = target.querySelector("details.think-block");
  assert.ok(box, "the reasoning has its box");
  assert.match(box.textContent, /winner check/);
  const answer = target.textContent.replace(box.textContent, "");
  assert.match(answer, /I added check_winner\(\)/);
  assert.doesNotMatch(target.textContent, /<\/think>/);
});

test("a close within a line, in code or after an opener is text", () => {
  const { window: win } = loadApp();
  for (const text of ["End a block with </think> on its own line.",
    "Use `</think>` to end it.", "```\n</think>\n```\nA", "No reasoning here."]) {
    assert.equal(win.splitLoneClose(text), null, text);
    assert.equal(win.stripThink(text), text.trim(), text);
  }
  assert.equal(win.stripThink("<think>\nplan\n</think>\nAnswer."), "Answer.");
});

test("several lone closes leave only the last answer", () => {
  const { window: win } = loadApp();
  const got = win.splitLoneClose("R1\n</think>\nA1\n  </think>\nA2");
  assert.equal(got.rest, "\nA2");
  assert.doesNotMatch(got.think, /<\/think>/);
});
