"""No pattern of the coder takes time that grows faster than the text it reads.

Each pattern gets hostile texts made from its own parts, in two lengths. A pattern that needs much more than four times as long for
four times the text fails here with its file and line: let a match begin only where a run of letters or blanks begins (a lookbehind),
give nothing back (``*+``), let what stands between a start and an end mark not hold the start mark again, or read marks with
``localm.plugins.coder.marks``."""
from __future__ import annotations

import ast
import dataclasses
import importlib
import re
import re._constants as sc
import re._parser as sp
import time
import warnings
from pathlib import Path

import localm.plugins.coder as coder
from localm.plugins.coder import languages
from localm.plugins.coder.languages import queries

ROOT = Path(coder.__file__).parent
CALLS = ("compile", "search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split")
REPEATS = (sc.MAX_REPEAT, sc.MIN_REPEAT, sc.POSSESSIVE_REPEAT)
SIGNS = "a0 -_.\n/\\\"'<>*(){}[]:;,=!@#$%&|+?~^`\tAzZ9\u2714"
# A text of the code that is a search pattern or a part of one.
LIKE_A_PATTERN = r"\\[sSwWdDb](?![a-z])|\[\^[^\]]+\][*+]|\(\?[:=!<]"

# What may grow, by its file and the start of the pattern: it gets a short piece of a text, is
# looked for only at the start of one, or is a part that never stands alone.
SHORT = (
    ("agent/scope.py", '(?:[^/]+/)*'),
    ("languages/spec.py", '\\s*(?:return|thr'),
    ("left_behind.py", '\\b(?:import|expo'),
    ("patch_overlay.py", '(?:.*/)?'),
    ("predone_checks.py", '\\s*(?>[\\w-]*?foo'),
    ("skills.py", '^([A-Za-z0-9_-]+'),
    ("uses.py", '([\\w$]+)\\s*(?:\\('),
)
# What grows and reads what a program printed, a model wrote or a person typed.
STILL_SLOW = (
    ("agent/execution.py", '\\S*[/\\\\]\\S*|\\S+\\'),
    ("agent/loop.py", '(?:(?:when|once|'),
    ("agent/loop.py", '```[ \\t]*([\\w+.-'),
    ("agent/rights.py", ' -exec (?:grep|c'),
    ("compaction_claims.py", '\\s*\\[(?:claim|no'),
    ("failure_report.py", '^[\\s=]*(\\d+ (?:f'),
    ("failure_report.py", '^\\s*(Tests:.*|Te'),
    ("failure_report.py", '^\\s*FAIL {1,4}(\\'),
    ("failure_report.py", 'Error|Exception|expe'),
    ("failure_report.py", '^(?:\\[ERROR\\] )?(?!T'),
    ("failure_report.py", '^(?:> Task |\\d+ '),
    ("failure_report.py", '^(?:  Failed (\\S'),
    ("languages/c_family.py", '(?:gcc|clang|cc|'),
    ("languages/c_family.py", '(?:g\\+\\+|clang|c'),
    ("languages/jvm.py", '(?:kotlinc-jvm|K'),
    ("languages/linters.py", '^[ \\t]*(?P<file>\\S.*?)\\((?P<line>\\d+),\\d+\\): (?P'),
    ("languages/linters.py", '^(?P<file>\\S.*?)'),
    ("languages/linters.py", '^[ \\t]*(?P<file>\\S.*?)\\((?P<line>\\d+),\\d+\\): err'),
    ("languages/linters.py", '^[ \\t]*(?:\\d+>)?'),
    ("languages/spec.py", '^[ \\t]*(?P<file>'),
    ("languages/testpicks.py", ' ?"(?:before|aft'),
    ("languages/testpicks.py", ' - (?:.*\\(line \\'),
    ("languages/testpicks.py", '(?<=[\\w>]) ?\\((?'),
    ("own_run.py", 'module lookup di'),
    ("own_run.py", 'Entering directo'),
    ("own_run.py", '^(?:.{0,200}: )?'),
    ("own_run.py", '::.* (?:SKIPPED|'),
    ("own_run.py", '(\\w+)\\.\\w+(?:/\\w'),
    ("own_run.py", '^(?:E +)? *File \\"FI'),
    ("own_run.py", '^(?:E +)? *File \\"(?'),
    ("parser.py", '```[ \\t]*(?:json'),
    ("parser.py", '<\\|?tool_call(?:'),
    ("privacy.py", '(?<![<\\d])<<-?[ \\t]*[\\\\\'\\"]?([A-Za-z_]\\w*)[\''),
    ("requirements.py", '^#{1,6}\\s*(.+?)\\'),
    ("requirements.py", '[A-Za-z_]\\w*(?:['),
    ("run_end.py", '(?:[>|#$]|\\d{4}-'),
    ("run_end.py", '(?=\\s*(?:$|[.!?;'),
    ("schedule_rights.py", '(?i)(?:^(?:[-*] '),
    ("schedule_rights.py", '(?:[\\"\'(`]?(?:te'),
    ("schedule_rights.py", '(?:all of )?(?:a'),
    ("schedule_rights.py", '(?=[\\"\'`)]?(?:\\s'),
    ("schedules.py", '(?i)schtasks|\\bc'),
    ("session_tests.py", '(?:-[kmt]|--(?:l'),
    ("session_tests.py", '!+ (?:Interrupte'),
    ("session_tests.py", '\\.py(?:::\\S+)?\\s'),
    ("session_tests.py", '\\u2193.*foo'),
    ("shown_tests.py", '^(?P<pytest>\\S+:'),
    ("shown_tests.py", '^(?P<unittest>\\w+ \\([\\w.]+\\)) \\.\\.\\. (?P<unittest_end>ok|skipped'),
    ("shown_tests.py", '^  (?P<dotnet_en'),
    ("testcalls.py", '\\s*(?:set|export'),
    ("testcalls.py", '^(?:=*\\s*(?:\\d+ [a-z]+, ){0,8}[1-9]\\d* ('),
    ("testcalls.py", '^(?:=*\\s*(?:\\d+ [a-z]+, ){0,8}[1-9]\\d* p'),
    ("testcalls.py", '(\\"[^\\"]*\\"|(?<!'),
    ("testcalls.py", '^(?:&\\s*|[({]\\s*'),
    ("testcalls.py", '[\\"\']?(?:[^\\s\\"\''),
    ("testresults.py", '--- ([\\w.-]+):[\\'),
    ("testresults.py", '^\\S*make.*(?:Err'),
    ("testresults.py", '[\\s(]*(?:cd|push'),
    ("testresults.py", 'No tests matchin'),
    ("testresults.py", ': error (?:CS|FS'),
    ("testresults.py", '\\[.*\\]$'),
    ("toolchains.py", '\\s*-V:(\\S+)\\s+\\*'),
    ("toolchains.py", '(\\d+\\.\\d+(?:\\.\\d'),
    ("tools/files.py", '^(\\s*)(?:async\\s'),
    ("tools/references.py", 'node_modules|sit'),
    ("tools/references.py", '(?i:main|init|se'),
    ("tools/references.py", '(?:(?:export|def'),
    ("tools/shell.py", '\\s+2>&1$'),
    ("tools/shell.py", '[&|]*\\s*@?\\s*(?:'),
)
ALLOWED = (*SHORT, *STILL_SLOW)


def _has(items, sign: str) -> bool:
    for op, av in items:
        if op is sc.LITERAL and ord(sign) == av or op is sc.RANGE and av[0] <= ord(sign) <= av[1]:
            return True
        if op is sc.CATEGORY:
            kind = str(av)
            said = sign.isdigit() if "DIGIT" in kind else sign.isspace() if "SPACE" in kind else sign.isalnum() or sign == "_"
            if said != ("NOT" in kind):
                return True
    return False


def _sign(op, av) -> str:
    """A character that one step of a parsed pattern takes."""
    if op is sc.LITERAL:
        return chr(av)
    if op is sc.NOT_LITERAL:
        return next(sign for sign in SIGNS if ord(sign) != av)
    if op is sc.ANY:
        return "a"
    if op is not sc.IN:
        return ""
    without = av[0][0] is sc.NEGATE
    first = next((chr(v if o is sc.LITERAL else v[0]) for o, v in av if o in (sc.LITERAL, sc.RANGE)), "")
    return next((sign for sign in SIGNS if _has(av[without:], sign) != without), first)


def _sample(tree) -> str:
    """A text the parsed pattern *tree* takes, as far as its lookarounds let it."""
    said = ""
    for op, av in tree:
        if op in REPEATS:
            said += _sample(av[2]) * max(1, av[0])
        elif op is sc.SUBPATTERN:
            said += _sample(av[3])
        elif op is sc.ATOMIC_GROUP:
            said += _sample(av)
        elif op is sc.BRANCH:
            said += _sample(av[1][0])
        elif op not in (sc.ASSERT, sc.ASSERT_NOT, sc.AT, sc.GROUPREF):
            said += _sign(op, av)
    return said


def _hostile(tree, before: str, found: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The beginnings and the parts to repeat of texts in which each repetition of *tree* starts again and again."""
    for op, av in tree:
        if op in REPEATS:
            if av[1] is sc.MAXREPEAT or av[1] > 50:
                body = _sample(av[2]) or "a"
                found |= {(before[-40:], body), ("", before[-40:] + body), ("", body), ("", before[-40:] or body)}
            _hostile(av[2], before, found)
            before += _sample(av[2]) * max(1, av[0]) if av[0] else ""
            found.add((before[-40:], " "))
        elif op is sc.BRANCH:
            for one in av[1]:
                _hostile(one, before, found)
            before += _sample(av[1][0])
        elif op in (sc.SUBPATTERN, sc.ATOMIC_GROUP, sc.ASSERT, sc.ASSERT_NOT):
            inner = av[3] if op is sc.SUBPATTERN else av if op is sc.ATOMIC_GROUP else av[1]
            _hostile(inner, before, found)
            before += _sample(inner) if op in (sc.SUBPATTERN, sc.ATOMIC_GROUP) else ""
        elif op not in (sc.AT, sc.GROUPREF):
            before += _sign(op, av)
    return found


def _value(node: ast.expr, names: dict):
    """The pattern the expression *node* gives, with ``foo`` for what is known only while the coder runs."""
    calls = {getattr(one.func, "attr", getattr(one.func, "id", "")) for one in ast.walk(node) if isinstance(one, ast.Call)}
    if calls <= {"escape", "join", "map", "sorted", "encode", "replace"}:
        try:
            return eval(compile(ast.Expression(node), "pattern", "eval"), dict(names))  # noqa: S307
        except Exception:
            pass
    if isinstance(node, ast.JoinedStr):
        parts = [part.value if isinstance(part, ast.Constant) else _value(part.value, names) for part in node.values]
        return "".join(part if isinstance(part, str) else "foo" for part in parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _value(node.left, names), _value(node.right, names)
        if isinstance(left, bytes) != isinstance(right, bytes):
            left, right = (one if isinstance(one, bytes) else str(one).encode() for one in (left, right))
        return left + right if type(left) is type(right) and isinstance(left, (str, bytes)) else "foo"
    return "foo"


def _local_texts(tree: ast.Module, module: dict) -> dict[int, dict]:
    """For each expression in a function the names of *module* with the texts the function puts together before."""
    known: dict[int, dict] = {}
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = dict(module)
            for node in ast.walk(function):
                known[id(node)] = names
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    said = _value(node.value, names)
                    if isinstance(said, (str, bytes)) and said not in ("foo", b"foo"):
                        names[node.targets[0].id] = said
    return known


def _texts(value, place: str, depth: int = 0):
    """Each text in *value*, a table of the languages, with its place."""
    if isinstance(value, (str, bytes)):
        yield place, value
    elif isinstance(value, dict):
        for key, one in value.items():
            yield from _texts(one, f"{place}.{key}", depth + 1)
    elif isinstance(value, (tuple, list, set, frozenset)) and depth < 5:
        for one in value:
            yield from _texts(one, place, depth + 1)
    elif dataclasses.is_dataclass(value) and depth < 5:
        for field in dataclasses.fields(value):
            yield from _texts(getattr(value, field.name), f"{place}.{field.name}", depth + 1)


def every_pattern() -> dict[tuple, str]:
    """Each pattern of the coder with its flags and how it is looked for at the start of a text ("" when anywhere), and where it stands."""
    sources = {path: path.read_text(encoding="utf-8") for path in sorted(ROOT.rglob("*.py"))}
    used: dict[str, set[str]] = {}
    for text in sources.values():
        for name, how in re.findall(rf"\b(\w+)\.({'|'.join(CALLS[1:])})\b", text):
            used.setdefault(name, set()).add(how)
        for name in re.findall(r"(?:\bmap|\bfilter|\bin)\W+(_?[A-Z][A-Z_]+)\b", text):
            used.setdefault(name, set()).add("search")
    found: dict[tuple, str] = {}

    def add(pattern, flags: int, how: set[str], place: str) -> None:
        if isinstance(pattern, (str, bytes)) and len(pattern) > 1:
            start = "" if not how or how - {"match", "fullmatch"} else "fullmatch" if "fullmatch" in how else "match"
            found.setdefault((pattern, flags & ~re.UNICODE, start), place)

    for path, text in sources.items():
        name = path.relative_to(ROOT).as_posix()
        dotted = ".".join([coder.__name__, *path.relative_to(ROOT).with_suffix("").parts]).removesuffix(".__init__")
        module = vars(importlib.import_module(dotted)) if path.name != "__main__.py" else {}
        tree = ast.parse(text)
        holders = {id(node.value): node.targets[0].id for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        local = _local_texts(tree, module)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args and node.func.attr in CALLS \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ("re", "_re"):
                flags = 0
                for one in ast.walk(ast.Module([ast.Expr(arg) for arg in (*node.args[1:], *(k.value for k in node.keywords))], [])):
                    flags |= getattr(re, one.attr, 0) if isinstance(one, ast.Attribute) and one.attr.isupper() else 0
                how = {node.func.attr} if node.func.attr != "compile" else used.get(holders.get(id(node), ""), set())
                add(_value(node.args[0], local.get(id(node), module)), int(flags), how, f"{name}:{node.lineno}")
        inside = {id(part) for node in ast.walk(tree) if isinstance(node, (ast.JoinedStr, ast.BinOp)) for part in ast.walk(node) if part is not node}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)) and id(node) not in inside:
                said = _value(node, local.get(id(node), module))
                if isinstance(said, (str, bytes)) and re.search(LIKE_A_PATTERN, said if isinstance(said, str) else said.decode("latin-1")) \
                        and not any(said == pattern for pattern, _, _ in found):
                    add(said, int(re.MULTILINE), set(), f"{name}:{node.lineno}")
        for key, value in module.items():
            for one in value.values() if isinstance(value, dict) else value if isinstance(value, (tuple, list)) else (value,):
                for pattern in one if isinstance(one, tuple) else (one,):
                    if isinstance(pattern, re.Pattern) and not any(pattern.pattern == p for p, _, _ in found):
                        add(pattern.pattern, pattern.flags, used.get(key, set()), f"{name}: {key}")
    tables = {"languages": languages.ALL, "linters": languages.LINTERS, "queries": {k: q.gives for k, q in queries.QUERIES.items()}}
    for place, value in _texts(tables, "languages"):
        value = value.replace("@@", "@foo").replace("@", "foo") if "queries" in place and value else value
        if re.search(r"[\\\[(*+]", value if isinstance(value, str) else ""):
            add(value, int(re.MULTILINE), {"match"} if place.endswith("outline") else set(), place)
    return found


def _took(pattern: re.Pattern, at_start: str, text) -> float:
    began = time.perf_counter()
    if at_start:
        getattr(pattern, at_start)(text)
    else:
        for _ in pattern.finditer(text):
            pass
    return time.perf_counter() - began


def _grows(pattern: re.Pattern, at_start: str, text_of) -> bool:
    """Whether *pattern* needs much more than four times as long for four times the text, in each of three tries."""
    size = 300
    while size < 20_000 and _took(pattern, at_start, text_of(size)) < 0.001:
        size *= 2
    if _took(pattern, at_start, text_of(size)) < 0.001:
        return False
    for _ in range(3):
        short = min(_took(pattern, at_start, text_of(size)) for _ in range(3))
        if min(_took(pattern, at_start, text_of(4 * size)) for _ in range(2)) < 9 * short:
            return False
    return True


def slow_text(pattern, flags: int, at_start: str) -> str:
    """The part of a text that, repeated, makes *pattern* slow, "" when none does."""
    raw = isinstance(pattern, bytes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            compiled, tree = re.compile(pattern, flags), sp.parse(pattern.decode("latin-1") if raw else pattern, flags)
        except (re.error, ValueError):
            return ""
    for before, body in sorted(_hostile(tree, "", set())):
        for end in ("", "\n\x00"):
            def text_of(size: int, before=before, body=body, end=end):
                text = before + body * (size // len(body) + 1) + end
                return text.encode("latin-1", "replace") if raw else text
            if not body:
                continue
            short = min(_took(compiled, at_start, text_of(300)) for _ in range(2))
            if _took(compiled, at_start, text_of(2_400)) > max(0.000_1, 13 * short) and _grows(compiled, at_start, text_of):
                return before + body
    return ""


def test_no_pattern_grows_faster_than_its_text():
    slow, left = [], set(ALLOWED)
    for (pattern, flags, at_start), place in every_pattern().items():
        said = str(pattern if isinstance(pattern, str) else pattern.decode("latin-1"))
        key = next((key for key in ALLOWED if place.startswith(key[0]) and said.startswith(key[1])), None)
        if key:
            left.discard(key)
        elif text := slow_text(pattern, flags, at_start):
            slow.append(f"{place}: {said[:100]!r} is slow on many {text!r}")
    assert not slow, "\n".join(slow) + f"\n{__doc__}"
    assert not left, f"no such pattern any more, take it off ALLOWED: {sorted(left)}"
