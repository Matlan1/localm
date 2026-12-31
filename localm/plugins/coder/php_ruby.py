# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the tests of a PHP or Ruby project are started: Pest, PHPUnit or the ``test`` script of Composer, and RSpec,
minitest or test-unit, by themselves, by Rails or by rake.

Each program is started as the script it is, by php or ruby, with the packages the project has installed."""

from __future__ import annotations

import atexit
import json
import re
import shutil
import sys
import tempfile
from fnmatch import fnmatch
from functools import lru_cache
from itertools import takewhile
from pathlib import Path
from posixpath import normpath
from textwrap import dedent
from typing import Callable, Iterable, Optional

from . import languages
from .data_guard import local_path, walk_near
from .languages.getting import comes_from
from .marks import without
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
    the line ends of Windows by itself: that rule is left out unless the settings of the project name it. Raises
    :class:`NotRunnable` for settings with which it does more than look (:func:`_check_rubocop`)."""
    gem = _GEMS.get(program)
    try:
        exe = _exe(cwd, ctx, "ruby" if gem else "php", "")
        found = None if gem else _program(cwd, _composer_json(cwd), program)
    except NotRunnable:
        return None
    if not gem:
        return [exe, found] if found else None
    _check_rubocop(cwd)
    named = any(re.search(rf"(?<![\w-]){gem}(?![\w-])", _read(cwd / name)) for name in (*_GEMFILES, "Gemfile.lock", "gems.locked"))
    own = any("Layout/EndOfLine" in _read(cwd / name) for name in (".rubocop.yml", ".standard.yml"))
    return [*([exe, _START, gem, program] if named else [exe, "-S", program]), *(["--except", "Layout/EndOfLine"] if sys.platform == "win32" and not own else [])]


def _listed(text: str, key: str, inside: str = "") -> list[str]:
    """The values of *key* in the YAML or NEON *text*, at the top or in its part *inside*, without comments and quotes."""
    lines = [line for line in (re.sub(r"(?:^|(?<=\s))#.*", "", line).expandtabs(4).rstrip() for line in text.splitlines()) if line]
    if inside:
        lines = lines[lines.index(f"{inside}:") + 1:] if f"{inside}:" in lines else []
        lines = dedent("\n".join(takewhile(lambda line: line[0] == " ", lines))).splitlines()
    at = next((at for at, line in enumerate(lines) if re.match(rf"{key}\s*:", line)), len(lines))
    first, below = "".join(lines[at:at + 1]).partition(":")[2].strip(), lines[at + 1:]
    if first.startswith("["):
        values = " ".join([first, *below]).partition("]")[0][1:].split(",")
    else:
        values = [first] if first else [line.strip()[1:] for line in takewhile(lambda line: line.lstrip()[:1] == "-", below)]
    return [value.strip(" '\"") for value in values if value.strip()]


# Options in a file .rubocop with which RuboCop writes files or starts a server; letters behind one dash can stand together.
_WRITES = re.compile(r"-[^-cfrsCo]*[aAxo]\S*|--(?:auto-?correct(?:-all)?|safe-auto-correct|fix-layout|disable-uncorrectable|out|auto-gen-config"
                     r"|regenerate-todo|(?:re)?(?:start-)?server)")


def _check_rubocop(cwd: Path) -> None:
    """Raises :class:`NotRunnable` when the settings of RuboCop in *cwd* have it write files, start a server or download other settings."""
    if any(_WRITES.fullmatch(word.partition("=")[0]) for word in _read(cwd / ".rubocop").split()):
        raise NotRunnable("its settings have it write files or start a server")
    left, seen = [cwd / ".rubocop.yml", cwd / ".standard.yml"], set()
    while left:
        if (file := left.pop()) in seen:
            continue
        seen.add(file)
        for name in (value for key in ("inherit_from", "extend_config") for value in _listed(_read(file), key)):
            if re.match(r"https?://", name):
                raise NotRunnable(f"it would have to download its settings from {name}")
            left += [file.parent / name] if local_path(name, str(file.parent)) is not None else []


@lru_cache
def _cache_folder(cwd: Path) -> Path:
    """A folder outside of the project *cwd* that is gone when this process ends."""
    folder = Path(tempfile.mkdtemp(prefix="localm-phpstan-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _settings_file(cwd: Path, program: str) -> Path:
    files = [cwd / name for name in next(one for one in languages.LINTERS if one.name == program).files]
    return next((file for file in files if file.is_file()), files[0])


def phpstan_settings(cwd: Path) -> str:
    """The option with which PHPStan keeps its cache out of the project *cwd*, "" when its settings name no folder for it."""
    own = _settings_file(cwd, "phpstan")
    if not _listed(_read(own), "tmpDir", "parameters"):
        return ""
    made = _cache_folder(cwd) / "phpstan.neon"
    made.write_text(f"includes:\n    - {json.dumps(own.resolve().as_posix())}\nparameters:\n    tmpDir: {json.dumps(made.parent.as_posix())}\n", encoding="utf-8")
    return f"--configuration={made}"


# What Pint leaves out by itself, unless it is given the file by its name.
_PINT_FOLDERS = ("bootstrap/cache", "build", "node_modules", "storage")
_PINT_FILES = ("_ide_helper*.php", ".phpstorm.meta.php")


def left_out(cwd: Path, program: str, file: str) -> str:
    """Why the linter *program* of PHP is not asked about the *file* in *cwd*: its settings name what it looks at and not this file,
    or it excludes it. "" when it is asked, also when the settings name a place that is not clear."""
    text, name = _read(_settings_file(cwd, program)), Path(file).name

    def among(places: Iterable[str]) -> bool:
        named = [normpath(re.sub(r"^%currentWorkingDirectory%/?", "./", place.strip().replace("\\", "/"))) for place in places]
        return any(place.startswith(("..", "/", "%")) or place == "." or fnmatch(file, place) or fnmatch(file, f"{place}/*") for place in named)

    if program == "pint":
        try:
            settings = json.loads(text)
        except (ValueError, RecursionError):
            settings = None
        lists = {key: [str(one) for one in value] for key, value in settings.items() if isinstance(value, list)} if isinstance(settings, dict) else {}
        out = among((*_PINT_FOLDERS, *lists.get("exclude", ()), *lists.get("notPath", ()))) or any(
            fnmatch(name, one) for one in (*_PINT_FILES, *lists.get("notName", ())))
        return "the settings of the project leave it out" if out else "it is a template" if name.endswith(".blade.php") else ""
    text = without(text, "<!--", "-->") if program != "phpstan" else text
    if program == "phpstan":
        found = [f"{Path(other).parent.as_posix()}/{place}" if other else place for other in ("", *_listed(text, "includes"))
                 if not other or local_path(other, str(cwd)) is not None for place in _listed(_read(cwd / other) if other else text, "paths", "parameters")]
    elif program == "psalm":
        found = re.findall(r"\bname=[\"']([^\"']+)", text.partition("<projectFiles")[2].partition("</projectFiles>")[0].partition("<ignoreFiles")[0])
    else:
        found = re.findall(r"<file>([^<]+)", text)
    return "the settings of the project leave it out" if found and not among(found) and program != "php-cs-fixer" else ""


PLANS: dict[str, Callable] = {"pest": php_plan, "phpunit": php_plan, "composer": php_plan, "rspec": ruby_plan, "minitest": ruby_plan}
