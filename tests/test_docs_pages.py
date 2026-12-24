# SPDX-License-Identifier: AGPL-3.0-or-later
"""README.md and docs/*.md as a reader meets them: every link and heading exists, on GitHub and
on the documentation site; docs/cli.md names every option of every command; every page the
program prints exists; and no paragraph of a user page is longer than ``MAX_WORDS``."""

import re
from pathlib import Path

import click
import pytest

from localm.cli import main

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
MAX_WORDS = 80

_FENCE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[ \t]*$", re.S | re.M)
_HEADING = re.compile(r"^#{1,6} +(.+?) *#*$", re.M)
_LINK = re.compile(r"(?<!!)\[(?:[^\]\[]|\[[^\]]*\])*\]\(([^)\s]+)\)")


def _prose(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", _FENCE.sub("\n\n", text), flags=re.S)


def _plain(heading: str) -> str:
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "")


def github_anchor(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", _plain(heading).lower()).replace(" ", "-")


def site_anchor(heading: str) -> str:
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", _plain(heading)).strip().lower())


def _anchors(path: Path) -> set[str]:
    """The heading anchors of a page that are the same on GitHub and on the site."""
    heads = _HEADING.findall(_prose(path.read_text(encoding="utf-8")))
    return {github_anchor(h) for h in heads if github_anchor(h) == site_anchor(h)}


def broken_links(path: Path, text: str) -> list[str]:
    found = []
    for target in _LINK.findall(_prose(text)):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        page = (path.parent / name).resolve() if name else path
        if not page.exists():
            found.append(f"{path.name}: {target} does not exist")
        elif anchor and page.suffix == ".md" and anchor not in _anchors(page):
            found.append(f"{path.name}: {target} names no heading")
    return found


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_every_link_and_heading_exists(path):
    assert broken_links(path, path.read_text(encoding="utf-8")) == []


def test_a_broken_link_is_reported():
    page = ROOT / "docs" / "index.md"
    assert broken_links(page, "[a](no-such-page.md) [b](cli.md#no-such-heading) [c](cli.md)") == [
        "index.md: no-such-page.md does not exist",
        "index.md: cli.md#no-such-heading names no heading"]


def paragraphs(text: str) -> list[str]:
    """The prose blocks of a page: paragraphs and single list items, without code, tables and
    folded lists (``<details>``)."""
    out, current = [], []
    text = re.sub(r"<details>.*?</details>", "", _prose(text), flags=re.S)
    for line in [*text.splitlines(), ""]:
        starts = re.match(r"\s*([-*+]|\d+\.) ", line)
        skip = not line.strip() or re.match(r"\s*(#{1,6} |\|)", line)
        if (starts or skip) and current:
            out.append(" ".join(current))
            current = []
        if not skip:
            current.append(line.strip())
    return out


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_no_paragraph_is_a_wall_of_text(path):
    long = [f"{len(p.split())} words: {p[:70]}..." for p in paragraphs(
        path.read_text(encoding="utf-8")) if len(p.split()) > MAX_WORDS]
    assert not long, (
        f"{path.name}: split these paragraphs, or make a list or a table "
        f"(at most {MAX_WORDS} words): {long}")


def test_a_long_paragraph_is_found_and_a_table_is_not():
    text = "word " * 81 + "\n\n| " + "cell " * 90 + "|\n\n- " + "item " * 40 + "\n- " + "item " * 50
    assert [len(p.split()) for p in paragraphs(text)] == [81, 41, 51]


def _commands(group: click.Group, prefix: str = "localm"):
    for name, command in sorted(group.commands.items()):
        if command.hidden:
            continue
        yield f"{prefix} {name}", command
        if isinstance(command, click.Group):
            yield from _commands(command, f"{prefix} {name}")


def undocumented_options(text: str, commands) -> list[str]:
    named = set(re.findall(r"(?<![\w-])--?[a-zA-Z][a-z0-9-]*", text))
    return [f"{path} {max(param.opts, key=len)}"
            for path, command in commands for param in command.params
            if isinstance(param, click.Option) and not param.hidden and param.name != "help"
            and not ({o for o in param.opts if o.startswith("--")} or set(param.opts)) & named]


def test_every_option_of_every_command_is_documented():
    text = (ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
    assert undocumented_options(text, _commands(main)) == []


def test_an_undocumented_option_is_reported():
    @click.command()
    @click.option("--no-such-option")
    def made_up(no_such_option):
        """made up"""
    assert undocumented_options("| `--such` |", [("localm x", made_up)]) == ["localm x --no-such-option"]


def test_every_page_the_program_names_exists():
    named = set()
    for folder in ("localm", "installer"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in (".py", ".js", ".json", ".html") and "vendor" not in path.parts:
                named |= set(re.findall(r"docs/[a-z-]+\.md", path.read_text(
                    encoding="utf-8", errors="replace")))
    for name in ("setup.sh", "setup.bat", "install.sh"):
        named |= set(re.findall(r"docs/[a-z-]+\.md", (ROOT / name).read_text(encoding="utf-8")))
    assert len(named) > 5
    assert {n for n in named if not (ROOT / n).is_file()} == set()
