#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Select the tests of the page (tests-js/*.test.mjs) that a change needs, from what changed in a file.

    python scripts/page_tests.py --base REF [--head REF] [--why] [--out FILE]

prints one test file per line, or EVERY when the change needs all of them.

A changed file is read against the base and gives the names a test has to spell to be about the change:

  words      A language file (app/i18n-en.js, i18n/*.json) or the text of index.html gives the keys whose words
             changed and the words they had. WORD_CHECKS, which read every word, are added.
  code       A script or index.html gives the functions, constants, element ids, keys and addresses on the changed
             lines and the function around each of them. A name that no test spells gives the functions that use it.
             The test named like the script, the tests that read its source or a style sheet's, and SOURCE_CHECKS
             are added.
  a test     is selected itself; a helper of tests-js/ selects the tests that import it.

A file that every page test depends on (HARNESS), the job of WORKFLOW that runs the tests, a library of vendor/ and a script that is new or gone select every
test.
Stdlib only.
"""

from __future__ import annotations

import argparse
import difflib
import functools
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
STATIC = "localm/plugins/gui/static/"
ENGLISH, PAGE = STATIC + "app/i18n-en.js", STATIC + "index.html"
EVERY = "EVERY"
#: A single word that no more tests than this spell belongs to the tests that spell it.
_RARE = 6
HARNESS = ("tests-js/harness.mjs", "package.json", "package-lock.json")
WORKFLOW = ".github/workflows/ci.yml"
#: The tests that read every word of the page.
WORD_CHECKS = ("tests-js/i18n.test.mjs", "tests-js/page-words.test.mjs")

#: The tests that read the source of every script and style sheet of the page.
SOURCE_CHECKS = ("tests-js/btn-danger-has-base.test.mjs", "tests-js/copy-helper.test.mjs", "tests-js/i18n.test.mjs")
#: The Python tests that read words of the page, each with the start of the keys it reads.
PYTHON_WORD_CHECKS = {
    "tests/test_i18n_language_setting.py": "",
    "tests/test_page_texts_name_no_command.py": "",
    "tests/test_settings_place_names.py": "",
    "tests/test_server_texts_have_a_remedy.py": "remedy.",
    "tests/test_settings_short_help.py": "settings.",
    "tests/test_settings_section_placement.py": "settings.",
}

#: A piece of a language file: a text in quotation marks, a comment, or what stands between them. One that does not end
#: reaches to the end of the file, so no place is read twice.
_PIECE = re.compile(r'(?P<text>"(?:[^"\\]|\\[\s\S])*\\?"?)|(?P<note>//[^\n]*|/\*(?:[^*]|\*(?!/))*(?:\*/)?)|[^"/]+|/')
_OPENED = re.compile(r"(<\w+\b[^<>]*>)([^<]*)")
_KEPT = re.compile(r'\bdata-i18n(?:-rich)?="([^"]+)"')
_TOLD = re.compile(r'\b(title|placeholder|aria-label)="([^"]*)"')
_DEFINED = re.compile(r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\*?|const|let|var|class)\s+([\w$]+)"
                      r"|^\$\(\"([\w-]+)\"\)|^(?:window|document)\.\w+", re.M)
_QUOTE = re.compile("[\"'`]")
#: What stands behind a quotation mark, up to the next one that ends it.
_BEHIND = {'"': re.compile(r'(?:[^"\\\n]|\\.)*'), "'": re.compile(r"(?:[^'\\\n]|\\.)*"), "`": re.compile(r"(?:[^`\\]|\\.)*")}
_IN_REGEX = re.compile(r"(?:^|[(,=:\[!&|?{};])[ \t]*/((?:[^/\\\n*]|\\.)(?:[^/\\\n]|\\.)*)/([a-z]*)", re.M)


#: A tag in a call that makes or looks for an element: the "button" of `el("button", ...)` is no name of the page.
_TAG = re.compile(r"""\b(?:el|createElement|querySelector(?:All)?)\(\s*(["'])[a-z][a-z0-9]*\1""")
#: A text that names classes of an element, or a selector.
_CLASSES = re.compile(r"[.#]?[\w-]+(?:[ .:>#]+[\w-]+)*")
_CLASS = re.compile(r"[A-Za-z]\w*(?:-\w+)+")
_USED = re.compile(r"(?<![\w$.-])[A-Za-z_$][\w$]*(?:-[\w$]+)*")
_KEY = re.compile(r"(?<![\w-])[\w-]+(?:\.[\w-]+)+")
_KEY_START = re.compile(r"[\"'`]((?:[\w-]+\.)+)(?=[\"'`$\{])")
_BUILT = re.compile(r"[`\"]([\w-]+\.(?:[\w-]+\.)*)(?:\$\{|\"\s*\+)")
_ADDRESS = re.compile(r"/(?:api|v1)/[\w-]+(?:/[\w-]+)*")
_SPELLED = re.compile(r"[\w$]+(?:-[\w$]+)*")


def texts_in(text: str):
    """The texts in quotation marks in *text*, in order. A mark that nothing ends is no text, and none of the same kind
    up to where its search ended is one either."""
    at, open_to = 0, dict.fromkeys(_BEHIND, 0)
    while m := _QUOTE.search(text, at):
        at = m.end()
        if m.start() < open_to[m[0]]:
            continue
        end = _BEHIND[m[0]].match(text, at).end()
        if text[end:end + 1] == m[0]:
            yield text[at:end]
            at = end + 1
        else:
            open_to[m[0]] = end


class Words(NamedTuple):
    """The words of a change: the *keys* whose words differ, and *texts*, each ``(key, before, after)``."""
    keys: frozenset[str]
    texts: frozenset[tuple[str, str, str]]


NO_WORDS = Words(frozenset(), frozenset())


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def reader(ref: str, ahead: list[str]):
    """A function that gives the text of a file at *ref*, empty when it is not there; the files *ahead* are read at once."""
    known: dict[str, str] = {}
    if ahead:
        asked = "".join(f"{ref}:{rel}\n" for rel in ahead).encode()
        done = subprocess.run(["git", "cat-file", "--batch"], cwd=REPO, input=asked, capture_output=True, check=True).stdout
        at = 0
        for rel in ahead:
            end = done.index(b"\n", at)
            size = 0 if done[at:end].endswith(b" missing") else int(done[at:end].rsplit(b" ", 1)[1])
            known[rel] = done[end + 1:end + 1 + size].decode("utf-8", "replace")
            at = end + 1 + (size + 1 if size or not done[at:end].endswith(b" missing") else 0)

    def read(rel: str) -> str:
        if rel not in known:
            known.update({rel: reader(ref, [rel])(rel)})
        return known[rel]
    return read


def _catalog(text: str, rel: str) -> tuple[dict[str, str], str]:
    """The entries of a language file and what is left of it without them."""
    if rel.endswith(".json"):
        found = json.loads(text or "{}")
        return {key: value if isinstance(value, str) else json.dumps(value) for key, value in found.items()}, ""
    pieces = [""]
    for m in _PIECE.finditer(text):
        if m["text"]:
            pieces += [m[0], ""]
        elif not m["note"]:
            pieces[-1] += m[0]
    entries, rest, at = {}, [pieces[0]], 1
    while at < len(pieces):
        if pieces[at + 1].strip() == ":" and at + 2 < len(pieces) and len(pieces[at]) > 2:
            entries[json.loads(pieces[at])] = json.loads(pieces[at + 2])
            at += 2
        else:
            rest.append(pieces[at])
        rest.append(pieces[at + 1])
        at += 2
    return entries, re.sub(r"[\s,]+", "", "".join(rest))


def _shown(text: str) -> tuple[dict[str, str], str]:
    """The words of index.html by their place, and the page without them."""
    words: dict[str, str] = {}
    told: dict[str, str] = {}

    def bare(m: re.Match) -> str:
        tag, said = m[1], m[2]
        if "data-i18n" not in tag:
            return m[0]
        if kept := _KEPT.search(tag):
            words[f"{len(words)}:{kept[1]}"] = said.strip()
            said = ""
        for one in _TOLD.finditer(tag):
            told[f"told {len(told)}:{one[1]}"] = one[2]
        return _TOLD.sub(lambda one: f"{one[1]}=", tag) + said
    page = _OPENED.sub(bare, text)
    return words | told, page


def words_in(rel: str, old: str, new: str) -> tuple[Words, bool]:
    """The words that differ between *old* and *new* of the file *rel*, and whether nothing else in it does."""
    if rel == PAGE:
        (before, rest), (after, rest_now) = _shown(old), _shown(new)
        places = [place for place in before if before[place] != after.get(place)] if rest == rest_now else []
        return Words(frozenset(place.split(":", 1)[1] for place in places),
                     frozenset((place.split(":", 1)[1], before[place], after.get(place, "")) for place in places)), rest == rest_now
    if rel != ENGLISH and not (rel.startswith(STATIC + "i18n/") and rel.endswith(".json")):
        return NO_WORDS, False
    try:
        (before, rest), (after, rest_now) = _catalog(old, rel), _catalog(new, rel)
    except ValueError:
        return NO_WORDS, False
    keys = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    return (Words(frozenset(keys), frozenset((key, before.get(key, ""), after.get(key, "")) for key in keys)), rest == rest_now)


def words_of(rel: str, old: str, new: str) -> Words | None:
    """The words that differ between *old* and *new* of the file *rel*, or None when more than words does."""
    words, alone = words_in(rel, old, new)
    return words if alone else None


@functools.cache
def _said(text: str) -> str:
    """The words of *text*, each with a space on both sides, a number as "0"."""
    apart = re.sub(r"(?<=[a-z\u00df-\u00ff])(?=[A-Z])", " ", text)
    return " ".join(["", *re.sub(r"\d+", "0", " ".join(re.findall(r"[^\W\d_]+|\d+", apart))).split(), ""])


@functools.cache
def _compared(text: str) -> tuple[dict[str, set[tuple[str, bool]]], dict[str, set[tuple[str, bool]]]]:
    """The words a test compares with, each with whether capitals count: its texts by every word in them, and the parts that
    have to be in the page as they are by their first word."""
    whole, parts = set(), set()
    text = re.sub(r"^\s*//.*$", "", text, flags=re.M)
    for said in texts_in(text):
        if " " in said.strip() or said[:1].isupper():
            whole.add((_said(said), True))
            parts.add((_said(said), True))
    for m in _IN_REGEX.finditer(text):
        strict = "i" not in m[2]
        plain = re.sub(r"\\([^a-zA-Z\d])", r"\1", m[1])
        whole.add((_said(re.sub(r"\\[a-zA-Z]|[.()\[\]{}|*+?^$]", " ", plain)), strict))
        parts.update((_said(part), strict) for part in re.split(r"\\[a-zA-Z]|\.[*+?]|[()\[\]{}|*+?^$]", m[1]))
    split = {(f" {piece.strip()} ", strict) for part, strict in parts for piece in part.split(" 0 ")}
    texts: dict[str, set[tuple[str, bool]]] = {}
    firsts: dict[str, set[tuple[str, bool]]] = {}
    for said, strict in whole:
        said = said if strict else said.lower()
        for word in said.split():
            texts.setdefault(word, set()).add((said, strict))
    for said, strict in split:
        said = said if strict else said.lower()
        if len(said) > 5:
            firsts.setdefault(said.split()[0], set()).add((said, strict))
    return texts, firsts


@functools.cache
def _keys(text: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """The keys the test *text* spells, and the starts of keys it completes."""
    return frozenset(_KEY.findall(text)), tuple(sorted(set(_KEY_START.findall(text))))


@functools.cache
def _change(before: str, after: str) -> tuple[str, str, frozenset[str], tuple[str, ...]]:
    """The words of both texts (none of the new one when only marks differ), each single one of them, and the pieces of the old text between its places."""
    one, other = _said(before), _said(after)
    other = "" if one == other else other
    pieces = [_said(piece) for piece in re.split(r"\{\w+\}", before)]
    words = {*one.split(), *other.split()}
    return one, other, frozenset(words | {word.lower() for word in words}), tuple(
        piece for piece in pieces if len(piece) > 5 and piece not in other)


@functools.cache
def _filled(before: str) -> tuple[str, re.Pattern[str]] | None:
    """The longest fixed piece of a text with places in it, and the text with anything in each place."""
    pieces = re.split(r"\{\w+\}", before)
    longest = max(pieces, key=len)
    if len(pieces) == 1 or len(re.findall(r"[^\W\d_]", longest)) < 3:
        return None
    return longest, re.compile("[^\"'`\n]+?".join(re.escape(piece) for piece in pieces))


@functools.cache
def _quoted(text: str) -> tuple[str, ...]:
    return tuple(texts_in(text))


def _reads_words(text: str, words: Words, shows, rare=lambda said: False) -> str:
    """Why the test *text* is about *words*, or an empty string. A single word that is not *rare* counts only in a test that
    spells one of the names *shows* gives for its key: the places that show it (None when they are not known)."""
    def counts(said: str, key: str) -> bool:
        return " " in said.strip() or rare(said) or (places := shows(key)) is None or bool(places & _spells(text))
    keys, starts = _keys(text)
    if named := words.keys & keys or {key for key in words.keys if key.startswith(starts)}:
        return f"names {min(named)}"
    texts, firsts = _compared(text)
    for key, before, after in sorted(words.texts):
        one, other, single, pieces = _change(before, after)
        if before and f'"{before}"' in text and (rare(f'"{before}"') or counts(one, key)):
            return f"spells {before!r}"
        filled = _filled(before)
        if filled and filled[0] in text and any(filled[0] in said and filled[1].fullmatch(said) for said in _quoted(text)):
            return f"spells {before!r}"
        for word in single & firsts.keys():
            for part, strict in firsts[word]:
                here, there = (one, other) if strict else (one.lower(), other.lower())
                if (part in here) != (part in there) and counts(part, key):
                    return f"spells {part.strip()!r}"
        for piece in pieces:
            first = piece.split()[0]
            if any((piece if strict else piece.lower()) in said
                   for said, strict in texts.get(first, set()) | texts.get(first.lower(), set())) and counts(piece, key):
                return f"spells {piece.strip()!r}"
    return ""


def words_a_python_test_reads(test: str, text: str, words: Words) -> str:
    """Why the Python test *test*, whose source is *text*, is about *words*, or an empty string."""
    start = PYTHON_WORD_CHECKS.get(test)
    if start is not None and any(key.startswith(start) for key in words.keys):
        return "reads every word" if not start else f"reads every word of {start}*"
    return _reads_words(text, words, lambda key: None)


def _changed_lines(old: str, new: str) -> tuple[set[int], set[int]]:
    """The numbers of the lines that differ, in *old* and in *new*."""
    a, b = old.splitlines(), new.splitlines()
    gone, come = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            gone.update(range(i1, i2))
            come.update(range(j1, j2))
    return gone, come


def _owner(lines: list[str], at: int) -> str:
    """The top-level definition or element the line *at* stands in."""
    for n in range(min(at, len(lines) - 1), -1, -1):
        if found := _DEFINED.match(lines[n]):
            return found[1] or found[2] or ""
    return ""


def code_names(old: str, new: str) -> set[str]:
    """The names on the changed lines of a script or a page, with the definition around each."""
    names: set[str] = set()
    owners: set[str] = set()
    for text, numbers in zip((old, new), _changed_lines(old, new), strict=True):
        lines = text.splitlines()
        for n in numbers:
            line = lines[n].strip()
            if not line or line.startswith(("//", "*", "/*", "<!--", "import ")):
                continue
            owners.add(_owner(lines, n))
            for said in texts_in(_TAG.sub("(", line)):
                names.update(_ADDRESS.findall(said))
                names.update({said, *re.findall(r"[#.]([A-Za-z][\w-]+)", said)} if said[:1] in "#." else {said})
    return {name for name in names if len(name) > 3} | owners - {""}


def class_names(old: str, new: str) -> set[str]:
    """The names with a hyphen in texts of the changed lines of a script that stand only before or only after the change:
    a class that an element got, lost or has under another name."""
    sides = []
    for text, numbers in zip((old, new), _changed_lines(old, new), strict=True):
        lines = text.splitlines()
        sides.append({name for n in numbers for said in texts_in(lines[n]) if _CLASSES.fullmatch(said) for name in _CLASS.findall(said)})
    return sides[0] ^ sides[1]


class Page:
    """The scripts of the page at one commit."""

    def __init__(self, read, scripts: list[str]) -> None:
        self.text = {rel: read(rel) for rel in scripts}
        self.english = _catalog(read(ENGLISH), ENGLISH)[0]
        self._marked = read(PAGE)

    def owns(self, name: str) -> bool:
        """Whether *name* is a definition of the page or an element of index.html."""
        return name in self.definitions or f'id="{name}"' in self._marked

    @functools.cached_property
    def definitions(self) -> dict[str, list[tuple[str, str]]]:
        """``{name: [(script, the text of its definition)]}`` of every top-level definition."""
        found: dict[str, list[tuple[str, str]]] = {}
        for rel, text in self.text.items():
            starts = [(m.start(), m[1] or m[2] or "") for m in _DEFINED.finditer(text)]
            for (at, name), (end, _) in zip(starts, [*starts[1:], (len(text), "")], strict=False):
                if name:
                    found.setdefault(name, []).append((rel, text[at:end]))
        return found

    def showing(self, key: str) -> set[str]:
        """The definitions that name the text *key*, or build its name, and the element of index.html it stands in."""
        found = {name for name, parts in self.definitions.items() for _, part in parts
                 if f'"{key}"' in part or any(key.startswith(m[1]) for m in _BUILT.finditer(part))}
        at = self._marked.find(f'="{key}"')
        ids = re.findall(r'\bid="([^"]+)"', self._marked[:self._marked.find(">", at)]) if at >= 0 else []
        return found | set(ids[-1:])

    @functools.cached_property
    def _users(self) -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for user, parts in self.definitions.items():
            for used in {m[0] for _, part in parts for m in _USED.finditer(part)} - {user}:
                found.setdefault(used, set()).add(user)
        return found

    def callers(self, name: str) -> set[str]:
        """The top-level definitions that use *name*."""
        return self._users.get(name, set())


def page_at(ref: str) -> Page:
    """The Page at *ref*."""
    scripts = [rel for rel in _git("ls-tree", "-r", "--name-only", ref, "--", STATIC, "localm/plugins/builtin").splitlines()
            if rel.endswith(".js") and "/static/" in rel and "/vendor/" not in rel and rel != ENGLISH]
    return Page(reader(ref, [*scripts, ENGLISH, PAGE]), scripts)


@functools.cache
def _spells(text: str) -> frozenset[str]:
    """The names in the test *text*, each as a whole."""
    return frozenset(_SPELLED.findall(text)) | frozenset(_ADDRESS.findall(text))


def _spelled_or_users(names: dict[str, str], page: Page, spelled: frozenset[str]) -> dict[str, str]:
    """*names*, each that no test spells replaced by the definitions of the page that use it, and so on up to a test."""
    found, seen, open_ = {}, set(names), dict(names)
    while open_:
        above: dict[str, str] = {}
        for name, rel in open_.items():
            if name in spelled:
                found[name] = rel
            else:
                above.update({user: rel for user in page.callers(name) if user not in seen})
        seen.update(above)
        open_ = above
    return found


def _job(workflow: str) -> str:
    """The job of *workflow* that runs the tests of the page."""
    found = re.search(r"^  gui-tests:\n(?:(?:    .*)?\n)*", workflow, re.M)
    return found[0] if found else ""


def _naming(rel: str, tests: dict[str, str], but: dict[str, str]) -> dict[str, str]:
    name = Path(rel).name
    return {test: f"names {name}" for test, text in tests.items() if name in text and test not in but}


def select(changed: list[str], tests: dict[str, str], old, new, page) -> dict[str, str] | None:
    """``{test: reason}`` for the tests of the page that *changed* needs, or None for every one of them. *tests* holds the
    text of each test, *old* and *new* read a file before and after the change (empty when it is not there), and *page*
    makes the Page after it."""
    picked: dict[str, str] = {}
    words, names, classes = NO_WORDS, {}, {}
    for rel in changed:
        if rel in HARNESS or (rel == WORKFLOW and _job(old(rel)) != _job(new(rel))):
            return None
        if rel in tests:
            picked[rel] = "changed"
        elif rel.startswith("tests-js/"):
            picked.update(_naming(rel, tests, picked))
        elif rel.startswith(STATIC) or "/static/" in rel:
            before, after = old(rel), new(rel)
            told, alone = words_in(rel, before, after)
            words = Words(words.keys | told.keys, words.texts | told.texts)
            if alone and told.keys:
                continue
            if not before or not after or "/vendor/" in rel:
                return None
            elif rel.endswith((".js", ".html", ".css")):
                picked.update({test: f"reads the source of {Path(rel).name}" for test, text in tests.items() if test not in picked
                               and (test in SOURCE_CHECKS or "readFileSync" in text and Path(rel).name in text)})
                if (named := f"tests-js/{Path(rel).stem}.test.mjs") in tests:
                    picked.setdefault(named, f"is the test of {Path(rel).name}")
                names.update(dict.fromkeys(code_names(before, after), Path(rel).name))
                if rel.endswith(".js"):
                    classes.update(dict.fromkeys(class_names(before, after), Path(rel).name))
            else:
                picked.update(_naming(rel, tests, picked))
        else:
            picked.update(_naming(rel, tests, picked))
    if words.keys:
        picked.update({test: "reads every word" for test in WORD_CHECKS if test in tests and test not in picked})
    now = page() if names or words.keys else None
    spelled = frozenset().union(*map(_spells, tests.values()))

    @functools.cache
    def shows(key: str) -> frozenset[str] | None:
        return frozenset(_spelled_or_users(dict.fromkeys(now.showing(key), key), now, spelled)) or None
    @functools.cache
    def rare(said: str) -> bool:
        if said.startswith('"'):
            return sum(said in text for text in tests.values()) <= _RARE
        return sum(said.strip() in _compared(text)[0] for text in tests.values()) <= _RARE
    if names:
        own = {name: names[name] for name in names if now.owns(name) or _ADDRESS.fullmatch(name)}
        used = {name for name in names if name in now.english}
        words = Words(words.keys | used, words.texts | {(name, now.english[name], "") for name in used})
        names = {**classes, **_spelled_or_users(own, now, spelled)}
    for test, text in tests.items():
        if test in picked:
            continue
        if why := _reads_words(text, words, shows, rare) if words.keys else "":
            picked[test] = why
        elif found := _spells(text) & names.keys():
            one = min(found, key=lambda name: (-len(name), name))
            picked[test] = f"names {one} of {names[one]}"
    return picked


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--out", type=Path, help="also write the tests, or EVERY, to this file")
    ap.add_argument("--why", action="store_true", help="print the reason next to each test")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(newline="\n")

    changed = [rel for rel in _git("diff", "--name-only", "--no-renames", "-z", args.base, args.head).split("\0") if rel]
    names = [rel for rel in _git("ls-tree", "--name-only", args.head, "tests-js/").splitlines() if rel.endswith(".test.mjs")]
    old, new = reader(args.base, changed), reader(args.head, [*changed, *names])
    picked = select(changed, {rel: new(rel) for rel in names}, old, new, lambda: page_at(args.head))
    if args.out:
        args.out.write_text("".join(f"{test}\n" for test in ([EVERY] if picked is None else sorted(picked))),
                            encoding="utf-8", newline="\n")
    if picked is None:
        print(EVERY)
        return 0
    for test in sorted(picked):
        print(f"{test}  # {picked[test]}" if args.why else test)
    print(f"{len(picked)} of {len(names)} tests of the page", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
