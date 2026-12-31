# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the tests of a PHP or Ruby project are started: Pest, PHPUnit or the ``test`` script of Composer, and RSpec,
minitest or test-unit, by themselves, by Rails or by rake.

Each program is started as the script it is, by php or ruby, with the packages the project has installed."""

from __future__ import annotations

import json
import re
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import languages
from .data_guard import local_path, walk_near
from .languages.getting import comes_from
from .testrunners import NotRunnable, TestPlan, _read, _which
from .toolchains import LanguageContext

_START, _FILES = (str(Path(languages.__file__).with_name(name)) for name in ("bundled.rb", "test_files.rb"))
_GEMFILES = ("Gemfile", "gems.rb")
_PHPUNIT_XML = ("phpunit.xml", "phpunit.dist.xml", "phpunit.xml.dist")
# A task of a Rakefile that runs tests under the name "test".
_RAKE_TEST = re.compile(
    r"\bTestTask\.(?:new|create)\b *+(?:do\b|\{|$|\( *+(?::test\b|[\"']test[\"']|test:|\))|:test\b|[\"']test[\"']|test:)|^ *+(?:multi)?task *+\(? *+(?::test\b|[\"']test[\"']|test:)", re.M)
# Laravel's test settings count only while it finds no cached ones.
_NO_CACHED_SETTINGS = {"APP_CONFIG_CACHE": "bootstrap/cache/localm-no-config.php"}
_FOLDERS_LOOKED_AT = 2000


def _composer_json(cwd: Path) -> dict:
    """The composer.json of *cwd*, empty without one. Raises :class:`NotRunnable` for one that is no JSON object."""
    text = _read(cwd / "composer.json")
    try:
        found = json.loads(text.removeprefix("\ufeff")) if text else {}
    except (ValueError, RecursionError) as e:
        raise NotRunnable(f"composer.json cannot be read ({e}).") from e
    if not isinstance(found, dict):
        raise NotRunnable("composer.json cannot be read (it holds no object).")
    return found


def _part(found: dict, *names: str) -> dict:
    """The object under *names* in *found*, empty when there is none."""
    for name in names:
        value = found.get(name)
        found = value if isinstance(value, dict) else {}
    return found


def _program(cwd: Path, composer: dict, name: str) -> Optional[str]:
    """The program *name* that Composer installed in the project, relative to *cwd*."""
    config = _part(composer, "config")
    vendor = str(config.get("vendor-dir") or "vendor")
    folder = str(config.get("bin-dir") or "{$vendor-dir}/bin").replace("{$vendor-dir}", vendor).rstrip("/")
    for place in (f"{folder}/{name}", *([f"bin/{name}"] if name == "phpunit" else [])):
        if local_path(place, str(cwd)) is not None and (cwd / place).is_file():
            return place
    return None


def _asks_for(composer: dict, *packages: str) -> bool:
    return bool({*_part(composer, "require"), *_part(composer, "require-dev")} & {*packages})


def _has_files(folder: Path, pattern: str) -> bool:
    """Whether a file whose path in *folder* matches *pattern* lies in it or below."""
    named = re.compile(pattern)
    for seen, (_top, _folders, files) in enumerate(walk_near(folder)):
        if seen >= _FOLDERS_LOOKED_AT:
            return False
        if any(named.search(file) for file in files):
            return True
    return False


def _runs(kind: str) -> str:
    return next(tool.runs for tool in languages.TEST_TOOLS if tool.name == kind)


def present(kind: str, cwd: Path) -> bool:
    """Whether the project in *cwd* has tests of the *kind* ``pest``, ``phpunit``, ``composer``, ``rspec`` or ``minitest``."""
    if kind == "rspec":
        return (cwd / ".rspec").is_file() or (cwd / "spec").is_dir() and _has_files(cwd / "spec", _runs(kind))
    if kind == "minitest":
        return (cwd / "test").is_dir() and _has_files(cwd / "test", _runs(kind))
    try:
        composer = _composer_json(cwd)
    except NotRunnable:
        composer = {}
    pest = _asks_for(composer, "pestphp/pest") or _program(cwd, composer, "pest") is not None
    unit = _asks_for(composer, "phpunit/phpunit", "symfony/phpunit-bridge") or _program(cwd, composer, "phpunit") is not None or any(
        (cwd / name).is_file() for name in _PHPUNIT_XML)
    return {"pest": pest, "phpunit": unit and not pest}.get(kind, "test" in _part(composer, "scripts") and not pest and not unit)


def _exe(cwd: Path, ctx: Optional[LanguageContext], language: str, shown: str) -> str:
    """The path of the program php or ruby. Raises :class:`NotRunnable` without one."""
    exe = (ctx.tool(language, language, cwd) if ctx is not None else None) or _which(language, cwd)
    if not exe:
        raise NotRunnable(f"{shown} is not installed ({language} is not on PATH)." + comes_from(language))
    return exe


def php_plan(kind: str, cwd: Path, ctx: Optional[LanguageContext], path: str, picks: tuple[str, ...]) -> TestPlan:
    composer = _composer_json(cwd)
    env = _NO_CACHED_SETTINGS if (cwd / "artisan").is_file() and (cwd / "bootstrap/cache/config.php").is_file() else {}
    if kind == "composer":
        if path:
            raise NotRunnable("Composer's test script takes no path. Run all of it.")
        phar = (cwd / "composer.phar").is_file()
        exe = [_exe(cwd, ctx, "php", "PHP"), "composer.phar"] if phar else [_which("composer", cwd)]
        if not exe[0]:
            raise NotRunnable("Composer is not installed (composer is not on PATH)." + comes_from("composer"))
        return TestPlan(kind, (("test", (*exe, "test", *(["--", *picks] if picks else []))),), env=env, timeout=None)
    php, program = _exe(cwd, ctx, "php", "PHP"), _program(cwd, composer, kind)
    shown = {"pest": "Pest", "phpunit": "PHPUnit"}[kind]
    if program is None:
        raise NotRunnable(f"{shown} is not installed in this project (composer install does it).")
    settings = any((cwd / name).is_file() for name in _PHPUNIT_XML)
    if kind == "pest" and not settings:
        raise NotRunnable("Pest needs a phpunit.xml, and the project has none.")
    where = [path] if path else [] if settings else ["tests"]
    return TestPlan(kind, (("test", (php, program, *where, *picks)),), env=env, timeout=None)


def ruby_plan(kind: str, cwd: Path, ctx: Optional[LanguageContext], path: str, picks: tuple[str, ...]) -> TestPlan:
    ruby = _exe(cwd, ctx, "ruby", "Ruby")
    bundled = any((cwd / name).is_file() for name in _GEMFILES)

    def program(gem: str, name: str) -> list[str]:
        return [ruby, _START, gem, name] if bundled else [ruby, "-S", name]

    other = "minitest" if kind == "rspec" else "rspec"
    note = "" if path or picks or not present(other, cwd) else f"The project has tests of {other} too. They did not run (runner={other} runs them)."
    if kind == "rspec":
        argv = [*program("rspec-core", "rspec"), *([path] if path else [])]
    elif (cwd / "bin/rails").is_file():
        argv = [ruby, "bin/rails", "test", *([path] if path else [])]
    elif not path and not any(word.startswith("-") for word in picks) and _RAKE_TEST.search("\n".join(_read(cwd / name) for name in ("Rakefile", "rakefile", "Rakefile.rb"))):
        argv = [*program("rake", "rake"), "test"]
    else:
        target = cwd / (path or "test")
        if not target.exists() or target.is_file() and not re.search(_runs(kind), path):
            raise NotRunnable(f"{path or 'test'} is no test file and no folder with tests of minitest or test-unit.")
        argv = [ruby, *(["-rbundler/setup"] if bundled else []), _FILES, path or "test"]
    return TestPlan(kind, (("test", (*argv, *picks)),), note=note, timeout=None)


_GEMS = {"rubocop": "rubocop", "standardrb": "standard"}


def linter_start(cwd: Path, ctx: Optional[LanguageContext], program: str) -> Optional[list[str]]:
    """What starts the linter *program* of PHP or Ruby in *cwd*: from the packages of the project, a gem the Gemfile does not name
    from those installed for ruby. None when it is not there, as far as that shows without a start. On Windows RuboCop asks for
    the line ends of Windows by itself: that rule is left out unless the settings of the project name it."""
    gem = _GEMS.get(program)
    try:
        exe = _exe(cwd, ctx, "ruby" if gem else "php", "")
        found = None if gem else _program(cwd, _composer_json(cwd), program)
    except NotRunnable:
        return None
    if not gem:
        return [exe, found] if found else None
    named = any(re.search(rf"(?<![\w-]){gem}(?![\w-])", _read(cwd / name)) for name in (*_GEMFILES, "Gemfile.lock", "gems.locked"))
    own = any("Layout/EndOfLine" in _read(cwd / name) for name in (".rubocop.yml", ".standard.yml"))
    return [*([exe, _START, gem, program] if named else [exe, "-S", program]), *(["--except", "Layout/EndOfLine"] if sys.platform == "win32" and not own else [])]


# How the settings of a linter of PHP name the files and folders it looks at.
_LOOKS_AT = {"phpstan": (r"^[ \t]*paths:[ \t]*\[([^\]]*)\]", r"^[ \t]*paths:[ \t]*\n((?:[ \t]*-[^\n]*\n?)+)"), "phpcs": (r"<file>\s*([^<\s][^<]*)",),
             "psalm": (r"<projectFiles\b[^>]*>((?:(?!<ignoreFiles|</projectFiles>)[\s\S])*)",)}


def left_out(cwd: Path, program: str, file: str) -> bool:
    """Whether the settings of the linter *program* of PHP in *cwd* leave the *file* out: they name what it looks at and not
    this file, or Pint's settings exclude it."""
    linter = next(one for one in languages.LINTERS if one.name == program)
    text = next(filter(None, (_read(cwd / name) for name in linter.files)), "")

    def among(places: Iterable[str]) -> bool:
        named = [re.sub(r"^(?:%\w+%/|\./)|/+$", "", place.strip(" \t\r'\"")).replace("\\", "/") for place in places]
        return any(place in ("", ".") or fnmatch(file, place) or fnmatch(file, f"{place}/*") for place in named)

    if program == "pint":
        try:
            settings = json.loads(text)
        except (ValueError, RecursionError):
            return False
        lists = {key: [str(one) for one in value] for key, value in settings.items() if isinstance(value, list)} if isinstance(settings, dict) else {}
        return among(lists.get("exclude", ())) or among(lists.get("notPath", ())) or any(fnmatch(Path(file).name, name) for name in lists.get("notName", ()))
    found = [held for pattern in _LOOKS_AT.get(program, ()) for held in re.findall(pattern, text, re.M)]
    if program == "phpstan":
        found = [re.sub(r"^\s*-", "", part) for held in found for part in re.split(r"[,\n]", held) if part.strip()]
    elif program == "psalm":
        found = [place for held in found for place in re.findall(r"\bname=[\"']([^\"']+)", held)]
    return bool(found) and not among(found)


PLANS: dict[str, Callable] = {"pest": php_plan, "phpunit": php_plan, "composer": php_plan, "rspec": ruby_plan, "minitest": ruby_plan}
