# SPDX-License-Identifier: AGPL-3.0-or-later
"""How each test tool is told to run single tests.

Each function takes the names of tests as the tool prints them (``failure_report.failing_ids``), some also the names of
test classes, and returns the arguments with which the tool runs these, and a few more where it cannot tell them apart."""

import re


def escaped(name: str) -> str:
    """*name* as a regular expression for Go, CMake and JavaScript. Any character fits where it has one that cmd.exe cannot
    be given."""
    return re.sub('["%]', ".", re.sub(r"([][\\.*+?^$|(){}])", r"\\\1", name))


def any_of(names) -> str:
    """The regular expression of a whole name that is one of the patterns *names*."""
    return f"^({'|'.join(dict.fromkeys(names))})$"


def pytest(names: list[str]) -> list[str]:
    """The ids, or words for ``-k`` when one of the names is no id."""
    if all("::" in name or name.endswith(".py") for name in names):
        return names
    # -k takes parts of names, so the run has to name what ran
    return ["-vv", "-k", " or ".join(dict.fromkeys(re.split(r"[\[(]", name.rpartition("::")[2])[0] for name in names))]


def unittest(names: list[str]) -> list[str]:
    """``-k`` with patterns of whole names (printed as ``test (module.Class.test)``); one without ``*`` would pick parts."""
    found = []
    for name in names:
        inside = re.match(r"(\w+) \(([\w.]+)\)", name)
        full = inside.group(2) if inside else name
        if inside and not full.endswith("." + inside.group(1)) and not re.match("setUp|tearDown", name):
            full += "." + inside.group(1)
        found.append(f"[{full[0]}*]{full[1:]}" if "." in full else f"*.{full}")
    return [word for one in dict.fromkeys(found) for pattern in (one, f"{one}.*") for word in ("-k", pattern)]


def cargo(names: list[str]) -> list[str]:
    """Exact names, but parts of names when one has no module or is a doc test, whose name cargo splits at its blanks."""
    words = [re.sub(r"^(?>(.*?) - ).*\(line \d+\)$|^(.*) - should panic$", r"\1\2", name) for name in names]
    exact = all("::" in word for word in words)
    return ["--no-fail-fast", "--", *(["--exact"] if exact else []), *dict.fromkeys(words)]


def go(names: list[str]) -> list[str]:
    """The tests, without the packages go names beside them and without a test whose subtests are named too."""
    tests = [name for name in names if re.match(r"(?:Test|Fuzz|Example)\w*(?:/|$)", name)]
    lowest = [name for name in tests if not any(other.startswith(name + "/") for other in tests)]
    return ["-v", "-run", "|".join("/".join(f"^{escaped(part)}$" for part in name.split("/")) for name in lowest)] if lowest else []


def maven(names: list[str]) -> list[str]:
    """``package.Class#test``. A test of a nested class is printed with or without the name of that class, and Surefire 2
    prints ``test(package.Class)`` or the test alone."""
    found = []
    for name in names:
        name = re.sub(r"^([^.(]+)\(((?:\w+\.)+[\w$]+)\)$", r"\2.\1", name)
        owner, dot, test = re.sub(r"(?<=\w)(?:\([\w., $<>\[\]]*\))?(?:\[\d+\])?$", "", name).rpartition(".")
        test = re.sub(r"[^\w$ -]", "?", test)
        if dot:
            found += [f"{owner}#{test}", *([] if "$" in owner else [f"{owner}$*#{test}"])]
        else:
            found += [*([test] if re.fullmatch(r"\w+", test) else []), *([] if re.fullmatch(r"[A-Z]\w*", test) else [f"#{test}"])]
    return ["-fae", "-Dsurefire.failIfNoSpecifiedTests=false", "-DfailIfNoTests=false", "-Dtest=" + ",".join(dict.fromkeys(found))]


def gradle(names: list[str]) -> list[str]:
    """``Class.test`` for ``Class > test()``; the whole class where the name shown is no method's."""
    found = []
    for name in names:
        parts = re.sub(r"(?<=\S)\[\w+\](?= > |$)", "", name).split(" > ")          # the target of Kotlin Multiplatform
        at = next((i for i, part in enumerate(parts) if i and re.search(r"^\w+$|\([^()]*\)$", part) and (
            i == len(parts) - 1 or parts[i + 1].startswith("["))), None)
        owner, test = ("$".join(parts[:at]), re.sub(r"\([^()]*\)$", "", parts[at])) if at else (parts[0], "")
        found.append(re.sub('["%]', "*", f"{owner}.{test}" if test else owner))
    return ["--continue", *(word for one in dict.fromkeys(found) for word in ("--tests", one))]


def dotnet(names: list[str]) -> list[str]:
    """Tests by their full name, a test without one by its ``Name``, F# names by what is shown."""
    terms = []
    for name in names:
        test = re.sub(r"^(?>(.*?[\w>]) ?\().*\)$", r"\1", name) if re.match(r"[\w.+`<>]+ ?\(", name) else name
        full = re.sub(r"([\\()&|=!~])", r"\\\1", test)
        terms.append(f"FullyQualifiedName={full}" if "." in test else f"Name={full}")
        if re.search(r"\W", test.replace(".", "").replace("+", "")) and '"' not in name:
            terms.append(f"DisplayName={full}")
    return ["--filter", "|".join(dict.fromkeys(terms))]


def ctest(names: list[str]) -> list[str]:
    return ["-R", any_of(map(escaped, names))]


def meson(names: list[str]) -> list[str]:
    """``project:test`` without the suite before it; the name is a file pattern to meson."""
    return [re.sub(r"([][*?])", r"[\1]", test) for name in names if not (test := name.rpartition(" - ")[2]).startswith("-")]


def jest(names: list[str]) -> list[str]:
    tests = [escaped(name.replace(" \u203a ", " ")) for name in names if name != "Test suite failed to run"]
    return ["-t", any_of(tests)] if tests else []


def vitest(names: list[str]) -> list[str]:
    """The files, then the names below them: vitest 5 puts `` > `` between a group and its test, older ones a blank."""
    files, tests = [], []
    for name in names:
        file, _, test = name.partition(" > ") if re.match(r"\S+\.\w+(?: > | \[|$)", name) else ("", "", name)
        files += [file.split(" [")[0]] if file else []
        tests += ["(?: >)? ".join(map(escaped, test.split(" > ")))] if test else []
    return [*dict.fromkeys(files), *(["-t", any_of(tests)] if tests else [])]


def mocha(names: list[str]) -> list[str]:
    """For a hook that failed the tests of its group."""
    hooks = [re.sub(r' ?"(?:before|after) (?:all|each)" hook\b.*$', "\n", name) for name in names]
    return ["-g", any_of(escaped(name.rstrip("\n")) + ".*" * name.endswith("\n") for name in hooks)]


def bun(names: list[str]) -> list[str]:
    return ["-t", any_of(escaped(name.replace(" > ", " ")) for name in names)]


def node(names: list[str]) -> list[str]:
    """A file that failed as a whole is named like a test."""
    files = [name for name in names if re.fullmatch(r"\S+\.[mc]?[jt]sx?", name)]
    tests = [escaped(name) for name in names if name not in files]
    return [*([f"--test-name-pattern={any_of(tests)}"] if tests else []), *files]


def deno(names: list[str]) -> list[str]:
    return ["--filter", f"/{any_of(map(escaped, names))}/"]


def bats(names: list[str]) -> list[str]:
    """One ``-f`` pattern that matches each of the *names* as a whole."""
    return ["-f", f"^({'|'.join(re.sub(r'([][().*+?|^$\\\\{}])', r'\\\\\1', name) for name in names)})$"]


def pester(names: list[str]) -> list[str]:
    """The full names, each as a value of ``-FullNameFilter``."""
    return ["-FullNameFilter", *names]


def rspec(names: list[str]) -> list[str]:
    """``-e`` runs each example whose whole description holds the name."""
    return [word for name in names for word in ("-e", name)]


def _literal(name: str) -> str:
    """*name* as a regular expression of PHP or Ruby between slashes."""
    return re.sub(r"([][/.*+?^$|(){}\\])", r"\\\1", name)


def minitest(names: list[str]) -> list[str]:
    """``Class#test``; test-unit prints ``test(Class)`` and takes the test alone."""
    tests = dict.fromkeys(_literal(re.sub(r"^(?!.*#test_)(.*\S)\([A-Z][\w:]*\)$", r"\1", name)) for name in names)
    return ["--verbose", "-n", f"/^(?:{'|'.join(tests)})$/"]


def phpunit(names: list[str]) -> list[str]:
    """``Class::test``, without the values behind the name of a data set; all tests of a class that failed as a whole."""
    tests = [test + row + "".join(re.findall(r'^(?:#[0-9]+|\".*?\"(?= [(]|$))', values)) for name in names for test, row, values in [name.partition(" with data set ")]]
    words = dict.fromkeys(_literal(test) + ("" if "::" in test else "::.*") for test in tests)
    return ["--filter", f"/^(?:{'|'.join(words)})(?: with data set .*)?$/"]


def pest(names: list[str]) -> list[str]:
    """The last part of ``File > group \u2192 test``, all rows of one with a data set. A test of a class is printed with blanks
    between the words of its name. Pest does not look at capitals. Nothing for a file that failed as a whole."""
    if any(name.endswith(" >") for name in names):
        return []
    tests = [re.split(r" with data ?set ", re.split(r" > |\u2192 ", name)[-1])[0] for name in names]
    words = dict.fromkeys(r"[ _]?".join(re.sub(r"\\/|[@#]", ".", _literal(word)) for word in test.split()) for test in tests if test)
    return ["--filter", f"(?:{'|'.join(words)})(?: with (?:dataset|data set) .*)?$"] if words else []
