# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/page_tests.py: which tests of the page a change needs."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP = "localm/plugins/gui/static/app/"
PAGES = "localm/plugins/gui/static/pages/"
DE = "localm/plugins/gui/static/i18n/de.json"

ENGLISH = """// The English texts.
export const EN = {
  "models.add": "Add a model",
  "models.kind.image": "Image",
  "jobs.left": "{n} jobs left",
  "jobs.long":
    "This one stands on its own line.",
};
"""
MODELS = """import { t } from "../app/i18n.js";
const MODELS_LIMIT = 5;
function kindLabel(kind) {
  return t(`models.kind.${kind}`);
}
export function showModels(rows) {
  $("models-list").textContent = kindLabel(rows[0]);
}
export async function loadModels() {
  const r = await fetch(`/api/models/list?limit=${MODELS_LIMIT}`);
  showModels(await r.json());
}
export function countJobs(n) {
  $("jobs-left").textContent = t("jobs.left", { n });
}
"""
PAGE = """<main id="page">
<ul id="models-list"></ul>
<p id="jobs-left"></p>
<button id="models-add" class="btn" data-i18n="models.add">Add a model</button>
</main>
"""
TESTS = {
    "tests-js/i18n.test.mjs": "", "tests-js/page-words.test.mjs": "",
    "tests-js/models.test.mjs": 'await window.loadModels();',
    "tests-js/list.test.mjs": 'window.showModels(rows); assert.equal(text, "Image");',
    "tests-js/jobs.test.mjs": 'window.countJobs(3); assert.match(text, /3 jobs left/);',
    "tests-js/route.test.mjs": 'if (path === "/api/models/list") return rows;',
    "tests-js/other.test.mjs": 'const kind = "Image"; helper(); assert.equal(a.textContent, "Something else");',
    "tests-js/manifest.test.mjs": 'read("localm/plugins/builtin/jobs/plugin.toml")',
}


@pytest.fixture(scope="module")
def pt():
    spec = importlib.util.spec_from_file_location("page_tests_under_test", REPO_ROOT / "scripts" / "page_tests.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def needs(pt, monkeypatch):
    def run(changes: dict[str, tuple[str, str]], tests=TESTS, rare=0):
        """The tests *changes*, ``{file: (before, after)}``, needs."""
        now = {APP + "i18n-en.js": ENGLISH, PAGES + "models.js": MODELS, pt.PAGE: PAGE,
               **{rel: after for rel, (_, after) in changes.items()}}
        monkeypatch.setattr(pt, "_RARE", rare)
        picked = pt.select(list(changes), tests, lambda rel: changes[rel][0], lambda rel: changes[rel][1],
                           lambda: pt.Page(lambda rel: now.get(rel, ""), [PAGES + "models.js"]))
        return None if picked is None else {Path(test).name.removesuffix(".test.mjs") for test in picked}
    return run


WORDS = {"i18n", "page-words"}


@pytest.mark.parametrize("before,after,also", [
    ('"Add a model"', '"Add one"', set()),
    ('"{n} jobs left"', '"{n} jobs to do"', {"jobs"}),
    ('"Image"', '"Picture"', {"list"}),
    ('"This one stands on its own line."', '"Another text."', set()),
])
def test_a_change_of_words_needs_the_checks_of_the_words_and_the_tests_that_spell_them(needs, before, after, also):
    assert needs({APP + "i18n-en.js": (ENGLISH, ENGLISH.replace(before, after))}) == WORDS | also


def test_a_word_few_tests_spell_belongs_to_them_wherever_the_page_shows_it(needs):
    changed = {APP + "i18n-en.js": (ENGLISH, ENGLISH.replace('"Image"', '"Picture"'))}
    assert needs(changed, rare=2) == WORDS | {"list", "other"}
    assert needs(changed, rare=1) == WORDS | {"list"}


def test_a_word_of_another_language_counts_as_an_english_one(needs):
    before = json.dumps({"jobs.left": "{n} Aufgaben offen"})
    after = json.dumps({"jobs.left": "Noch {n} Aufgaben"})
    tests = {**TESTS, "tests-js/german.test.mjs": "window.countJobs(2); assert.match(text, /2 Aufgaben offen/);"}
    assert needs({DE: (before, after)}, tests) == WORDS | {"german"}


def test_the_text_of_an_element_counts_as_words_and_its_place_as_code(needs, pt):
    assert needs({pt.PAGE: (PAGE, PAGE.replace(">Add a model<", ">Add one<"))}) == WORDS
    tests = {**TESTS, "tests-js/button.test.mjs": 'document.getElementById("models-add").click();'}
    assert "button" in needs({pt.PAGE: (PAGE, PAGE.replace('class="btn"', 'class="btn wide"'))}, tests)


@pytest.mark.parametrize("before,after,expected", [
    ("limit=${", "most=${", {"models", "route"}),                      # the function, and the address it asks
    ('$("jobs-left").textContent', '$("jobs-left").title', {"jobs", "models"}),
    ("return t(`models", "return kind && t(`models", {"models", "list"}),   # no test names it, but its caller
    ("MODELS_LIMIT = 5", "MODELS_LIMIT = 6", {"models"}),
])
def test_a_change_of_code_needs_the_tests_of_what_changed(needs, before, after, expected):
    assert MODELS.count(before) == 1
    assert needs({PAGES + "models.js": (MODELS, MODELS.replace(before, after))}) == expected | {"i18n"}


@pytest.mark.parametrize("made", ['el("button", "wide")', "document.createElement('button')", 'box.querySelector("button")'])
def test_the_tag_of_an_element_is_no_name_of_the_page(needs, pt, made):
    """The page also has a function button; a test that spells the word means the tag as a rule."""
    before = MODELS + "function button(label) {\n  return label;\n}\n"
    tests = {**TESTS, "tests-js/tag.test.mjs": 'box.querySelector("button").click();'}
    after = before.replace("  showModels(await r.json());", f"  showModels(await r.json(), {made});")
    assert before != after
    assert needs({PAGES + "models.js": (before, after)}, tests) == {"models", "i18n"}
    called = before.replace("return label", "return label.trim()")
    assert "tag" in needs({PAGES + "models.js": (before, called)}, tests)


def test_a_class_that_changes_needs_the_tests_that_look_for_it(needs):
    before = MODELS.replace("  showModels(await r.json());", '  showModels(await r.json(), el("button", "wide model-row-del"));')
    tests = {**TESTS, "tests-js/class.test.mjs": 'box.querySelector("button.model-row-del").click();'}
    renamed = before.replace("model-row-del", "model-row-remove")
    assert needs({PAGES + "models.js": (before, renamed)}, tests) == {"models", "i18n", "class"}
    kept = before.replace("wide model", "small model")
    assert needs({PAGES + "models.js": (before, kept)}, tests) == {"models", "i18n"}


def test_a_changed_comment_needs_only_the_test_of_the_script(needs):
    assert needs({PAGES + "models.js": (MODELS, "// Models.\n" + MODELS)}) == {"models", "i18n"}


@pytest.mark.parametrize("rel", ["tests-js/harness.mjs", "package.json", "package-lock.json",
                                 "localm/plugins/gui/static/vendor/marked.min.js"])
def test_what_every_test_depends_on_needs_every_test(needs, rel):
    assert needs({rel: ("a", "b")}) is None


def test_a_new_script_needs_every_test(needs):
    assert needs({PAGES + "new.js": ("", MODELS)}) is None


def test_a_changed_test_a_named_file_and_a_foreign_file(needs):
    assert needs({"tests-js/other.test.mjs": ("a", "b")}) == {"other"}
    assert needs({"localm/plugins/builtin/jobs/plugin.toml": ("a", "b")}) == {"manifest"}
    assert needs({"localm/config.py": ("a", "b")}) == set()


def test_a_python_test_is_about_the_words_it_reads(pt):
    words = pt.words_of(APP + "i18n-en.js", ENGLISH, ENGLISH.replace("Add a model", "Add one"))
    assert words.keys == {"models.add"}
    assert pt.words_a_python_test_reads("tests/test_a.py", 'EN["models.add"]', words)
    assert pt.words_a_python_test_reads("tests/test_a.py", 'EN[f"models.{name}"]', words)
    assert not pt.words_a_python_test_reads("tests/test_a.py", 'EN["jobs.left"]', words)
    every, some = "tests/test_page_texts_name_no_command.py", "tests/test_settings_short_help.py"
    assert pt.words_a_python_test_reads(every, "", words) and not pt.words_a_python_test_reads(some, "", words)


def test_more_than_words_is_not_a_change_of_words(pt):
    rel = APP + "i18n-en.js"
    assert pt.words_of(rel, ENGLISH, ENGLISH + "export const ON = 1;\n") is None
    assert pt.words_of(DE, '{"a": "b"}', '{"a": ') is None
    assert pt.words_of(PAGES + "models.js", "a", "b") is None


def test_every_check_of_words_is_a_test_of_this_checkout(pt):
    assert [rel for rel in (*pt.WORD_CHECKS, *pt.HARNESS, *pt.PYTHON_WORD_CHECKS) if not (REPO_ROOT / rel).is_file()] == []


def test_a_change_of_one_word_of_this_checkout_needs_few_tests(pt):
    """The real page and its real tests."""
    english = (REPO_ROOT / pt.ENGLISH).read_text(encoding="utf-8")
    key, value = re.search(r'"(models\.alias\.toast)": "([^"\\]*\\"\{alias\}\\"[^"]*)"', english).groups()
    changed = english.replace(value, "Quite different", 1)
    tests = {f"tests-js/{path.name}": path.read_text(encoding="utf-8") for path in (REPO_ROOT / "tests-js").glob("*.test.mjs")}
    picked = pt.select([pt.ENGLISH], tests, lambda rel: english, lambda rel: changed, lambda: pt.page_at("HEAD"))
    assert set(pt.WORD_CHECKS) <= picked.keys() and len(picked) < 30, (key, picked)


def test_the_program_writes_the_tests_to_a_file(tmp_path):
    out = tmp_path / "tests.txt"
    done = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "page_tests.py"), "--base", "HEAD", "--out", str(out)],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert out.read_text(encoding="utf-8") == ""


def test_a_test_that_reads_the_source_of_a_changed_file_is_needed(needs):
    tests = {**TESTS, "tests-js/copy-helper.test.mjs": "", "tests-js/source.test.mjs": 'readFileSync(join(PAGES, "models.js"));',
             "tests-js/style.test.mjs": 'readFileSync(join(STATIC, "style.css"));'}
    assert needs({PAGES + "models.js": (MODELS, "// Models.\n" + MODELS)}, tests) == {"models", "source", "copy-helper", "i18n"}
    assert needs({"localm/plugins/gui/static/style.css": ("a", "b")}, tests) == {"style", "copy-helper", "i18n"}


def test_the_words_of_a_language_file_count_when_its_code_changed_too(needs):
    rel = APP + "i18n-en.js"
    changed = ENGLISH.replace("{n} jobs left", "{n} jobs to do") + "export const ON = 1;\n"
    assert needs({rel: (ENGLISH, changed)}) == WORDS | {"jobs"}


@pytest.mark.parametrize("before,after", [('  "models.add"', '  // "models.add"'), ('"Add a model",', '"Add a model"'),
                                          ("// The English texts.", "// English.")])
def test_a_line_taken_out_or_a_lost_comma_needs_the_checks_of_the_words(needs, before, after):
    assert ENGLISH.count(before) == 1
    assert "i18n" in needs({APP + "i18n-en.js": (ENGLISH, ENGLISH.replace(before, after))})


def test_a_function_with_a_short_name_is_followed_too(needs):
    short = MODELS.replace("kindLabel", "k")
    assert needs({PAGES + "models.js": (short, short.replace("return t(`models", "return kind && t(`models"))},
                 {**TESTS, "tests-js/short.test.mjs": "window.k(1);"}) == {"i18n", "models", "short"}


WORKFLOW = "jobs:\n  gui-tests:\n    steps:\n      - run: npm test\n\n      - run: b\n  lint:\n    steps:\n      - run: ruff\n"


def test_the_job_that_runs_the_tests_needs_every_test_and_another_job_none(needs, pt):
    assert needs({pt.WORKFLOW: (WORKFLOW, WORKFLOW.replace("run: b", "run: c"))}) is None
    assert needs({pt.WORKFLOW: (WORKFLOW, WORKFLOW.replace("ruff", "ruff check"))}) == set()
    assert "npm test" in pt._job((REPO_ROOT / pt.WORKFLOW).read_text(encoding="utf-8"))


def test_the_program_writes_that_every_test_is_needed(pt, monkeypatch, tmp_path):
    monkeypatch.setattr(pt, "select", lambda *a: None)
    assert pt.main(["--base", "HEAD", "--out", str(tmp_path / "tests.txt")]) == 0
    assert (tmp_path / "tests.txt").read_text(encoding="utf-8") == "EVERY\n"


def test_a_text_with_its_places_filled_in_belongs_to_the_test_that_spells_it(needs):
    german = json.dumps({"jobs.left": "{n}: fertig"}), json.dumps({"jobs.left": "{n} ist aus"})
    tests = {**TESTS, "tests-js/busy.test.mjs": 'assert.equal(toast.textContent, "Bilder (image): fertig");',
             "tests-js/near.test.mjs": 'assert.equal(toast.textContent, "fertig: alles");'}
    assert needs({DE: german}, tests) == WORDS | {"busy"}


def test_a_change_of_marks_alone_counts(needs):
    tests = {**TESTS, "tests-js/line.test.mjs": "assert.match(text, /stands on its own/);"}
    changed = ENGLISH.replace("This one stands on its own line.", "This one stands on its own line!")
    assert needs({APP + "i18n-en.js": (ENGLISH, changed)}, tests) == WORDS | {"line"}


@pytest.mark.parametrize("read, text", [
    ("_shown", "<0" * 20_000),
    ("_shown", '<p data-i18n="a"' * 20_000),
    ("_catalog", "/*" + "a/*" * 20_000),
    ("_catalog", '"' + '\\"!' * 20_000),
    ("texts_in", '"' + '\\"!' * 20_000),
    ("texts_in", "`" + "\\`!" * 20_000),
    ("_keys", "a-" * 20_000),
])
def test_a_file_made_to_be_slow_is_read_at_once(pt, read, text):
    """The time grows with the length of the file, not with its square."""
    began = time.perf_counter()
    found = getattr(pt, read)(*((text, "x.js") if read == "_catalog" else (text,)))
    if read == "texts_in":
        assert list(found) == []
    assert time.perf_counter() - began < 5


def test_texts_in_quotation_marks_are_found_in_order(pt):
    text = """a = "one"; b = 'two \\'x\\''; // don't
c = `three "four"` + "fi\\"ve" + "open"""
    assert list(pt.texts_in(text)) == ["one", "two \\'x\\'", 'three "four"', 'fi\\"ve']


def test_the_words_of_a_language_file_are_read_past_comments(pt):
    entries, rest = pt._catalog('''/* "no": "entry" */ export const EN = { // "nor": "this"
  "a.b": "one // two",
  "c": /* why */ "three \\"four\\"",
};''', "x.js")
    assert entries == {"a.b": "one // two", "c": 'three "four"'}
    assert rest == "exportconstEN={};"
