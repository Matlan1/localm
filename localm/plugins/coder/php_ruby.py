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
from os.path import relpath
from pathlib import Path
from posixpath import normpath
from textwrap import dedent
from typing import Callable, Optional

from localm.storekit import replace_file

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
    :class:`NotRunnable` for options with which it does more than look (:func:`_writes`)."""
    gem = _GEMS.get(program)
    try:
        exe = _exe(cwd, ctx, "ruby" if gem else "php", "")
        found = None if gem else _program(cwd, _composer_json(cwd), program)
    except NotRunnable:
        return None
    if not gem:
        return [exe, found] if found else None
    if _writes(_read(cwd / ".rubocop")):
        raise NotRunnable("its settings have it write files or start a server")
    named = any(re.search(rf"(?<![\w-]){gem}(?![\w-])", _read(cwd / name)) for name in (*_GEMFILES, "Gemfile.lock", "gems.locked"))
    own = any("Layout/EndOfLine" in _read(cwd / name) for name in (".rubocop.yml", ".standard.yml"))
    return [*([exe, _START, gem, program] if named else [exe, "-S", program]), *(["--except", "Layout/EndOfLine"] if sys.platform == "win32" and not own else [])]


# Options with which RuboCop writes files or starts a server: letters, which can stand together behind one dash, and
# words, which it also takes shortened.
_WRITING_LETTERS = re.compile(r"-[^-cfrsCoaAx]*+[aAxo]")
_WRITING_WORDS = ("--autocorrect-all", "--auto-correct-all", "--safe-auto-correct", "--fix-layout", "--disable-uncorrectable", "--out", "--auto-gen-config",
                  "--regenerate-todo", "--server", "--start-server", "--restart-server")


def _writes(options: str) -> bool:
    """Whether RuboCop writes files or starts a server with the *options* of a file .rubocop."""
    words = [word.strip("\"'").partition("=")[0] for word in options.split()]
    return any(_WRITING_LETTERS.match(word) or len(word) > 3 and word.startswith("--") and word != "--safe" and any(one.startswith(word) for one in _WRITING_WORDS) for word in words)


_ABSOLUTE = re.compile(r"/|[A-Za-z]:")


def _listed(text: str, key: str) -> list[str]:
    """The values of *key*, at the top or under ``parameters``, in the NEON *text*, without comments and quotes."""
    lines = [line for line in (re.sub(r"(?:^|(?<=\s))#.*", "", line).expandtabs(4).rstrip() for line in text.splitlines()) if line]
    if key == "paths":
        start = next((at for at, line in enumerate(lines) if re.match(r"[\"']?parameters\b", line)), len(lines))
        lines = dedent("\n".join(takewhile(lambda line: line[0] == " ", lines[start + 1:]))).splitlines()
    at = next((at for at, line in enumerate(lines) if re.match(rf"[\"']?{key}[\"']?!?\s*:", line)), len(lines))
    first, below = "".join(lines[at:at + 1]).partition(":")[2].strip(), lines[at + 1:]
    if first.startswith("["):
        values = " ".join([first, *below]).partition("]")[0][1:].split(",")
    else:
        values = [first] if first else [line.strip()[1:] for line in takewhile(lambda line: line.lstrip()[:1] == "-", below)]
    return [value.strip(" '\"") for value in values if value.strip()]


def _phpstan_places(cwd: Path, file: Path, seen: set[Path]) -> list[str]:
    """What the settings *file* of PHPStan and those it includes name as its ``paths``, relative to *cwd*. With "." among them
    when a file cannot be read, lies on another drive or is not written line by line."""
    if file in seen:
        return []
    seen.add(file)
    text = _read(file).removeprefix("\ufeff")
    try:
        near = relpath(file.parent, cwd).replace("\\", "/")
    except ValueError:              # on another drive
        return ["."]
    if not text or re.search(r"^[\"']?parameters[\"']?!?[ \t]*:[ \t]*[^\s#]", text, re.MULTILINE):
        return ["."]
    found = [place if "%" in place or _ABSOLUTE.match(place) else f"{near}/{place}" for place in _listed(text, "paths")]
    for other in _listed(text, "includes"):
        found += _phpstan_places(cwd, file.parent / other, seen) if local_path(other, str(file.parent)) is not None else ["."]
    return found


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
    """The option that gives PHPStan the settings of the project *cwd* with a folder for its cache outside of the project."""
    folder, own = _cache_folder(cwd), _settings_file(cwd, "phpstan")
    folder.mkdir(exist_ok=True)
    replace_file(folder / "phpstan.neon", (f"includes:\n    - {json.dumps(own.resolve().as_posix())}\n"
                                           f"parameters:\n    tmpDir: {json.dumps(folder.as_posix())}\n").encode("utf-8"))
    return f"--configuration={folder / 'phpstan.neon'}"


# What Pint leaves out by itself, unless it is given the file by its name.
_LARAVEL_FOLDERS = ("bootstrap/cache", "build", "node_modules", "storage")
_LARAVEL_FILES = ("_ide_helper*.php", ".phpstorm.meta.php")


def _pint_leaves_out(text: str, file: str) -> bool:
    """Whether Pint with the settings *text* leaves the *file* out when it goes through the project."""
    def fits(entry: str, value: str, plain: bool) -> bool:
        """Whether *entry* fits *value*: as a pattern between two equal marks, else as *plain* says."""
        if not (pattern := re.fullmatch(r"([^\w\s\\*?])(.+)\1([imsxuADUn]*)", entry)):
            return plain
        try:
            return bool(re.search(pattern[2], value, re.IGNORECASE if "i" in pattern[3] else 0))
        except re.error:
            return False

    try:
        settings = json.loads(text.removeprefix("\ufeff"))
    except (ValueError, RecursionError):
        settings = None
    lists = {key: [str(one) for one in value] for key, value in settings.items() if isinstance(value, list)} if isinstance(settings, dict) else {}
    folder, name = f"/{Path(file).parent.as_posix()}/", Path(file).name
    return (any(f"/{one.rstrip('/')}/" in folder for one in (*_LARAVEL_FOLDERS, *lists.get("exclude", ())))
            or any(fits(one, file, one in file) for one in lists.get("notPath", ()))
            or any(fits(one, name, fnmatch(name, one)) for one in (*_LARAVEL_FILES, *lists.get("notName", ()))))


def left_out(cwd: Path, program: str, file: str) -> str:
    """Why the linter *program* of PHP is not asked about the *file* in *cwd*: its settings name what it looks at and not this file,
    or it excludes it. "" when it is asked, also when the settings name a place that is not clear."""
    def among(place: str) -> bool:
        place = normpath(re.sub(r"^%currentWorkingDirectory%/?", "./", place.strip().replace("\\", "/")))
        return place == "." or "%" in place or place.startswith("..") or bool(_ABSOLUTE.match(place)) or fnmatch(file, place) or fnmatch(file, f"{place}/*")

    text = _read(_settings_file(cwd, program))
    if program == "pint":
        if file.endswith(".blade.php") and not re.search(r'"Pint\\?/laravel_blade"\s*+:\s*+(?!false\b)', text):
            return "it is a template"
        out = _pint_leaves_out(text, file)
    else:
        text = without(text, "<!--", "-->") if program in ("psalm", "phpcs") else ""
        found = (_phpstan_places(cwd, _settings_file(cwd, program), set()) if program == "phpstan" else re.findall(r"<file>([^<]+)", text) if program == "phpcs"
                 else re.findall(r"\bname=[\"']([^\"']+)", text.partition("<projectFiles")[2].partition("</projectFiles>")[0].partition("<ignoreFiles")[0]))
        out = bool(found) and not any(map(among, found))
    return "the settings of the project leave it out" if out else ""


PLANS: dict[str, Callable] = {"pest": php_plan, "phpunit": php_plan, "composer": php_plan, "rspec": ruby_plan, "minitest": ruby_plan}
