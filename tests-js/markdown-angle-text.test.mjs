// SPDX-License-Identifier: AGPL-3.0-or-later
// Angle-bracket text such as `<id>` or `List<T>` in a reply survives rendering
// as text, while real inline HTML still renders and DOMPurify stays the last
// gate. Drives the shipped renderMarkdown against the real vendored marked
// and DOMPurify.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { loadApp } from "./harness.mjs";

const VENDOR = new URL("../localm/plugins/gui/static/vendor/", import.meta.url);

function realPipeline() {
  const { window: win } = loadApp();
  for (const f of ["marked.min.js", "purify.min.js"]) {
    const tag = win.document.createElement("script");
    tag.textContent = fs.readFileSync(new URL(f, VENDOR), "utf8");
    win.document.head.appendChild(tag);
  }
  win.marked.setOptions({ breaks: true });
  return win;
}

function render(win, text) {
  const target = win.document.createElement("div");
  win.document.body.appendChild(target);
  win.renderMarkdown(target, text, { document: true });
  return target;
}

test("angle text: the plan card finding keeps <id> in the path", () => {
  const t = render(realPipeline(), "- DELETE /api/habits/<id>/logs removes a log\n- GET /api/habits/<id>");
  assert.match(t.textContent, /DELETE \/api\/habits\/<id>\/logs removes a log/);
  assert.match(t.textContent, /GET \/api\/habits\/<id>/);
});

test("angle text: List<T> and Map<K, V> keep their type arguments", () => {
  const t = render(realPipeline(), "Use List<T> and Map<K, V> here.");
  assert.match(t.textContent, /Use List<T> and Map<K, V> here\./);
});

test("angle text: a closing-style </id> and a line holding only <id> keep their text", () => {
  const t = render(realPipeline(), "a </id> b\n\n<id>\n\nend");
  assert.match(t.textContent, /a <\/id> b/);
  assert.match(t.textContent, /<id>/);
});

test("inline HTML models use still renders as elements", () => {
  const t = render(realPipeline(),
    "line one<br>line two and <kbd>Ctrl</kbd> H<sub>2</sub>O\n\n<details><summary>More</summary>\n\nbody\n\n</details>");
  assert.ok(t.querySelector("br"), "br kept");
  assert.equal(t.querySelector("kbd").textContent, "Ctrl");
  assert.equal(t.querySelector("sub").textContent, "2");
  assert.equal(t.querySelector("details summary").textContent, "More");
  assert.doesNotMatch(t.textContent, /<kbd>|<sub>|<br>|<details>/);
});

test("a script payload is still removed, and never shown as text", () => {
  const win = realPipeline();
  const t = render(win, "before <script>window.__pwn = 1</script> after <img src=x onerror=\"window.__pwn=2\">");
  assert.equal(t.querySelectorAll("script").length, 0);
  assert.doesNotMatch(t.textContent, /__pwn/);
  assert.equal(win.__pwn, undefined);
  const img = t.querySelector("img");
  assert.ok(!img || !img.hasAttribute("onerror"), "onerror stripped");
});

test("an unclosed < stays as marked had it", () => {
  const t = render(realPipeline(), "a < b and 3 <4 and List<T");
  assert.match(t.textContent, /a < b and 3 <4 and List<T/);
});

// Raw HTML whose elements only the parser's context keeps must render exactly
// as the unmodified marked + DOMPurify pipeline renders it.
const CONTEXT_HTML = [
  "<table>\n<tr>\n<td>a</td>\n<td>b</td>\n</tr>\n</table>",
  "<table><thead><tr><th>h</th></tr></thead><tbody><tr><td>a</td></tr></tbody><tfoot><tr><td>f</td></tr></tfoot></table>",
  "<table><caption>cap</caption><colgroup><col><col></colgroup><tr><td>a</td></tr></table>",
  "<dl><dt>term</dt><dd>def</dd></dl>",
  "<ruby>x<rp>(</rp><rt>y</rt><rp>)</rp></ruby>",
  "<select><optgroup label=\"g\"><option>one</option></optgroup></select>",
  "<fieldset><legend>L</legend>body</fieldset>",
  "<video><source src=\"a.mp4\"><track src=\"a.vtt\"></video>",
  "<map name=m><area href=\"#\"></map>",
  "<ul><li>a</li></ul>",
];

for (const src of CONTEXT_HTML) {
  test(`context HTML renders as the sanitiser alone renders it: ${src.slice(0, 40).replace(/\n/g, " ")}`, () => {
    const win = realPipeline();
    const want = win.document.createElement("div");
    want.innerHTML = win.DOMPurify.sanitize(win.marked.parse(src));
    const got = render(win, src).querySelector(".md-main");
    assert.equal(got.innerHTML, want.innerHTML);
    assert.doesNotMatch(got.textContent, /<(tr|td|th|thead|tbody|tfoot|caption|col|colgroup|dt|dd|rt|rp|option|optgroup|legend|source|track|area)\b/);
  });
}

test("a table keeps its cells", () => {
  const t = render(realPipeline(), CONTEXT_HTML[0]);
  assert.equal(t.querySelectorAll("table tr td").length, 2);
});

test("a tag with attributes the sanitiser drops is shown as text, with no element", () => {
  const t = render(realPipeline(), "call <id onclick=x> now");
  assert.equal(t.querySelectorAll("id").length, 0);
  assert.match(t.textContent, /call <id onclick=x> now/);
});

test("a tag inside an attribute value stays as text in the attribute", () => {
  const t = render(realPipeline(), "<a href=\"#\" title=\"<id>\">go</a>");
  const a = t.querySelector("a");
  assert.equal(a.getAttribute("title"), "<id>");
  assert.equal(a.textContent, "go");
});
