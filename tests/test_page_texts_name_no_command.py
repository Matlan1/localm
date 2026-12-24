# SPDX-License-Identifier: AGPL-3.0-or-later
"""No text of the page tells a person to type a command.

Read: the four language catalogs, the markup of index.html and the strings in the
page's scripts. A text names what does the thing on the page (a button, a setting, a
page) instead. The texts that may name a command stand in ALLOWED, each with its reason.
"""

import json
import re
from pathlib import Path

import pytest

from localm.cli import main

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "localm" / "plugins" / "gui" / "static"

#: key: why its text may name a command, a switch or a program of the terminal.
ALLOWED = {
    "settings.field.comfyDisableAutoLaunch.help": "names the switch ComfyUI's own start file has to pass on",
    "coder.memory.addPlaceholder": "an example of a note about a project's own tests",
    "models.bundledCodeNote": "TODO: the server writes the same sentence for the terminal",
    "settings.ownerKey.intro": "TODO: needs a button that signs out every browser",
    "settings.ownerKey.removedRequireAuth": "TODO: needs a question before the key is removed",
}

#: "localm image" and the like in running text: a picture, an update, not a command.
NOUNS = {"image", "music", "video", "update", "job", "status", "plugin", "browser"}

COMMANDS = sorted(name for name in main.commands if not name.startswith("_"))
_WORDS = "|".join(map(re.escape, COMMANDS))
_NOUNS = "|".join(NOUNS)
COMMAND = re.compile(
    rf"(?<!\blet )\blocalm(?:\.exe|\.bat|\.sh)? (?!(?:{_NOUNS})\b(?! -| \w+-))(?:{_WORDS})\b"
    rf"|[`'\">]localm (?:{_WORDS})\b"
    r"|\blocalcoder (?:-|agent\b)"
    r"|(?:^|[\s`'\"(])--[a-z][a-z-]+"
    r"|\b(?:setup(?:-gui)?|install|localm)\.(?:bat|sh)\b"
    r"|\bpip install\b|\bpython3? -m\b|\bhuggingface-cli\b")


def english():
    src = (STATIC / "app" / "i18n-en.js").read_text(encoding="utf-8")
    pairs = re.findall(r'^\s*"([\w.-]+)":\s*("(?:[^"\\]|\\.)*")', src, flags=re.M)
    return {key: json.loads(text) for key, text in pairs}


CATALOGS = {"en": english(), **{p.stem: json.loads(p.read_text(encoding="utf-8"))
                                for p in sorted((STATIC / "i18n").glob("*.json"))}}


@pytest.mark.parametrize("text", [
    "or run: localm pull owner/repo", "Check: `localm bench-spec <model>`.", "via 'localm mcp'",
    "<code>localm gui</code>", "what localcoder --forget-episode takes", "add --redownload",
    'pip install "localm[voice]"', "Re-run setup.bat", "a saved huggingface-cli login",
    "run localm update --repair", "'localm job list'"])
def test_a_command_is_recognised(text):
    assert COMMAND.search(text)


@pytest.mark.parametrize("text", [
    "a localm image", "This localm could not reach it.", "An update of localm may support it.",
    "The localm data folder", "a long - and wide -- list", "The terminal coder",
    "let localm run its own ComfyUI"])
def test_running_text_is_not_a_command(text):
    assert not COMMAND.search(text)


def test_the_catalogs_were_read_whole():
    assert len(CATALOGS["en"]) > 4000
    assert set(CATALOGS) >= {"en", "de", "es", "fr"}
    assert "pull" in COMMANDS and "setup-llama" in COMMANDS


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_no_catalog_text_names_a_command(lang):
    bad = {key: text for key, text in CATALOGS[lang].items()
           if key not in ALLOWED and COMMAND.search(text)}
    assert not bad, f"name the button or the setting instead: {bad}"


def test_every_allowed_text_still_names_one():
    gone = [key for key in ALLOWED if not COMMAND.search(CATALOGS["en"].get(key, ""))]
    assert not gone, f"take these out of ALLOWED: {gone}"


def test_the_markup_of_the_page_names_no_command():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    page = re.sub(r"<!--.*?-->|<script\b.*?</script>|<style\b.*?</style>", "", page, flags=re.S)
    allowed = [re.escape(key) for key in ALLOWED]
    page = re.sub(rf'<(\w+)[^>]*data-i18n(?:-\w+)?="(?:{"|".join(allowed)})"[^>]*>.*?</\1>', "", page, flags=re.S)
    text = " ".join(page.split())
    assert not [text[max(0, m.start() - 60):m.end() + 30] for m in COMMAND.finditer(text)]


def test_no_string_in_the_scripts_of_the_page_names_a_command():
    bad = []
    scripts = [*STATIC.glob("app/*.js"), *STATIC.glob("pages/*.js"),
               *(ROOT / "localm" / "plugins" / "builtin").glob("*/static/*.js")]
    assert len(scripts) > 30
    for path in scripts:
        if path.name == "i18n-en.js":
            continue
        code = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
        for number, line in enumerate(code.splitlines(), 1):
            line = re.sub(r"(^|\s)//.*$", "", line)
            for literal in re.findall(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`", line):
                if re.search(rf"\blocalm (?:{_WORDS})\b|\blocalcoder -|\bpip install\b", literal):
                    bad.append(f"{path.name}: {literal[:120]}")
    assert not bad
