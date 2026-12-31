# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which names a chat template can look up on the values it handles.

:func:`internal_lookup` reads the template with Jinja's parser; it is never compiled and never
rendered. For every variable the texts the template itself can put there are collected, anywhere
and in any order; a list or dict counts as the texts in it. Text from the chat is not collected,
nor what is joined with it. A whole internal name stays with everything made from it. A lookup is
reported when one of the texts its name can be is a name of Python's or Jinja's internals.
"""
from __future__ import annotations

import html
import itertools
import operator
import re
import unicodedata
from typing import Callable, Optional

from .template_lint import _PYTHON_NAMES

# Python's names but for the comparisons (``__lt__``, ``__ne__``), and those of frames and of Jinja.
_INTERNAL = frozenset(name for name in _PYTHON_NAMES if len(name) > 6) | frozenset(
    "gi_frame gi_code gi_yieldfrom cr_frame cr_code cr_await cr_origin ag_frame ag_code ag_await f_back f_builtins "
    "f_code f_globals f_locals tb_frame tb_next _TemplateReference__context _Namespace__attrs "
    "_context _environment _func _fail_with_undefined_error".split())
# Those that only a macro or a block has.
_OF_MACROS = frozenset("_context _environment _func _fail_with_undefined_error".split())
# Where one can stand in a longer text.
_NAME_RE = re.compile(r"__[A-Za-z]\w*?__|(?<![A-Za-z0-9])(?:(?:gi|cr|ag|tb|f)_[a-z]+|_[A-Zcef]\w+)")
_PIECES = frozenset(name[i:j] for name in _INTERNAL for i in range(len(name)) for j in range(i + 1, len(name) + 1))

_TEXT_MAX = 128       # longest text that is kept
_TEXTS_MAX = 32       # most texts of one value before only parts of internal names are kept
_WAYS_MAX = 512       # most combinations of texts that are worked out; of more, nothing is
_PASSES = 4           # how often the template is read, so how often a loop adds to a text
_TURNS = 3            # how often a loop prints into a text that is kept

_NONE: frozenset = frozenset()
_EMPTY = frozenset([""])

_ESCAPE_RE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{1,3})|N\{([^{}]+)\})")


def _unescaped(found: re.Match) -> str:
    """The letter a Python escape stands for."""
    x, u, big, octal, name = found.groups()
    return unicodedata.lookup(name) if name else chr(int(octal, 8) if octal else int(x or u or big, 16))


_CHANGES: dict = {
    "lower": str.lower, "swapcase": str.swapcase, "casefold": str.casefold, "center": str.center, "ljust": str.ljust,
    "rjust": str.rjust, "reverse": lambda t: t[::-1], "trim": str.strip, "strip": str.strip, "lstrip": str.lstrip,
    "rstrip": str.rstrip, "removeprefix": str.removeprefix, "removesuffix": str.removesuffix,
    "replace": lambda t, a, b, *_: t.replace(a, b), "split": lambda t, a=None, *_: t.split(a),
    "rsplit": lambda t, a=None, *_: t.split(a), "partition": str.partition, "rpartition": str.rpartition,
    "striptags": lambda t: html.unescape(re.sub("<[^>]*>", "", t)),
    "decode": lambda t, *_: _ESCAPE_RE.sub(_unescaped, t)}
_BY_ATTRIBUTE = frozenset("attr map groupby selectattr rejectattr sum sort join unique min max".split())
# What a loop knows of itself that is a number or yes and no.
_COUNTS = frozenset("index index0 revindex revindex0 first last length depth depth0".split())
_PUTTING = frozenset("append extend insert update setdefault".split())
_OPEN_RE = re.compile(r"\{[^{}]*")
_FIELD_RE = re.compile(r"[.\[]\s*([^.\[\]{}!:]+)")
_WIDE_RE = re.compile(r"\d{3,}|\*")
# A place to fill: ``%s``, ``%(name)s``, ``{}``, ``{0}``, ``{name:c}``.
_PERCENT_RE = re.compile(r"%(?:\(\w*\))?([-+ #0-9.]*[hlL]?[a-zA-Z])")
_BRACES_RE = re.compile(r"\{\w*(?::[^{}]*(?:\{\w*\})?[^{}]*)?\}")


class TooMuch(Exception):
    """Reading the template takes more steps than allowed."""


class Budget:
    """The steps that are left for reading the templates of one model."""

    def __init__(self, steps: int) -> None:
        self.left = steps

    def take(self, steps: int) -> None:
        """Use *steps*. Raises :class:`TooMuch` when fewer are left."""
        self.left = max(self.left - steps, -1)
        if self.left < 0:
            raise TooMuch


class _Found(Exception):
    """Ends the reading at the first internal lookup."""


def _is_text(way) -> bool:
    return isinstance(way, str)


class _Reader:
    """Collects the texts of one parsed template until nothing new comes."""

    def __init__(self, nodes, tree, budget: Budget) -> None:
        self.n, self.tree, self.budget = nodes, tree, budget
        self.known: dict = {}
        self.refs: dict = {}
        self.line = 1
        self.changed = False

    def read(self) -> Optional[int]:
        """The line of the first internal lookup, or None."""
        try:
            for _ in range(_PASSES):
                self.changed = False
                self._print(self.tree.body, None)
                if not self.changed:
                    break
        except _Found:
            return self.line
        return None

    # -- texts --------------------------------------------------------- #

    def _all(self, *values: frozenset) -> frozenset:
        """Everything the *values* can be, within the bounds."""
        self.budget.take(sum(map(len, values)) // 4 + 1)
        texts = _NONE.union(*values)
        if len(texts) > _TEXTS_MAX:
            texts = frozenset(t for t in texts if not _is_text(t) or t in _PIECES or "__" in t)
            if len(texts) > 2 * _TEXTS_MAX:
                kept = sorted((t for t in texts if _is_text(t) and "_" in t), key=lambda t: (t not in _INTERNAL, len(t), t))
                texts = frozenset(kept[:2 * _TEXTS_MAX]) | {t for t in texts if type(t) is tuple}
        return texts

    def _made(self, make: Callable, *values: frozenset) -> frozenset:
        """What *make* gives for every combination of *values*, and each whole internal name in them."""
        out: set = {name for v in values for t in v if _is_text(t) and "_" in t for name in _NAME_RE.findall(t)
                    if name in _INTERNAL and (name[:2] == "__" or " " not in t)}
        ways = [[t for t in v if t is None or _is_text(t) or isinstance(t, int)] for v in values]
        count = 1
        for v in ways:
            count *= len(v)
        self.budget.take(sum(map(len, values)) // 4 + (2 * count if count <= _WAYS_MAX else 0))
        for way in itertools.product(*ways) if count <= _WAYS_MAX else ():
            try:
                made = make(*way)
            except (TypeError, ValueError, LookupError, ArithmeticError, AttributeError):
                continue
            out.update(m for m in (made if isinstance(made, (tuple, list)) else (made,))
                       if isinstance(m, str) and len(m) <= _TEXT_MAX or type(m) is int and abs(m) < 1000)
        return self._all(frozenset(out))

    def _joined(self, first: Optional[frozenset], *rest: frozenset) -> Optional[frozenset]:
        for texts in rest if first is not None else ():
            first = self._made(lambda a, b: f"{a}{b}", first or _NONE, texts)
        return first

    def _filled(self, texts: frozenset, args: frozenset, places: Callable, fill: Callable) -> frozenset:
        """*texts* with *args* in every combination in their places; *places* counts those of a text."""
        out = _NONE
        for text in filter(_is_text, texts):
            count = places(text)
            if 0 < count < 7 and not _WIDE_RE.search(text):
                out |= self._made(lambda *ways, text=text: fill(text, ways), *[args] * count)
        return out

    def _put(self, key, texts: frozenset) -> None:
        old = self.known.get(key, _NONE)
        if not texts <= old:
            self.known[key] = self._all(old, texts)
            self.changed = self.changed or self.known[key] != old

    def _judge(self, node, texts: frozenset, base: frozenset) -> None:
        """Ends the reading when one of *texts* is an internal name of what *base* can be."""
        names = _INTERNAL if any(type(t) is tuple for t in base) else _INTERNAL - _OF_MACROS
        if any(isinstance(t, str) and t.strip() in names for t in texts):
            self.line = node.lineno
            raise _Found

    # -- statements ---------------------------------------------------- #

    @staticmethod
    def _name(name: str) -> str:
        return name if name.isascii() else unicodedata.normalize("NFKC", name)

    def _assign(self, target, texts: frozenset) -> None:
        n = self.n
        if isinstance(target, n.Name):
            self._put(self._name(target.name), texts)
        elif isinstance(target, n.NSRef):
            self._put((".", target.attr), texts)
        else:
            for item in target.items:
                self._assign(item, texts)

    def _ref(self, node, params: list) -> frozenset:
        """What stands among the texts for the macro, block or loop *node*."""
        name = ("ref", id(node))
        self.refs[name] = (node, params)
        return frozenset([name])

    def _ended(self, before: Optional[frozenset], *ends: Optional[frozenset]) -> Optional[frozenset]:
        """What can stand printed after one of the *ends*, or *before* without any; None when nobody asks."""
        return None if before is None else self._all(before, *(end for end in ends if end is not None))

    def _printed(self, body) -> frozenset:
        """What the statements *body* can print."""
        return self._print(body, _EMPTY) or _NONE

    def _print(self, body, before: Optional[frozenset]) -> Optional[frozenset]:
        """Reads the statements *body*; what they can have printed after *before*, None when nobody asks."""
        n = self.n
        for s in body:
            kind = type(s)
            if kind is n.Output:
                for part in s.nodes:
                    before = self._joined(before, self._value(part))
            elif kind is n.Assign:
                self._assign(s.target, self._value(s.node))
            elif kind in (n.AssignBlock, n.FilterBlock):
                texts = self._printed(s.body)
                if s.filter is not None:
                    texts = self._filter(s.filter, texts)
                if kind is n.AssignBlock:
                    self._assign(s.target, texts)
                else:
                    before = self._joined(before, texts)
            elif kind is n.If:
                self._value(s.test)
                ends = [self._print(part, before) for part in (s.body, s.elif_, s.else_)]
                before = self._ended(before, *ends)
            elif kind is n.For:
                texts = self._each(self._value(s.iter))
                self._assign(s.target, texts)
                self._put("loop", texts | self._ref(s, [s.target]))
                if s.test is not None:
                    self._value(s.test)
                ends, turn = [self._print(s.else_, before)], before
                for _ in range(_TURNS):
                    more = self._print(s.body, turn)
                    if turn is None or more is None or more <= turn:
                        break
                    turn = self._all(turn, more)
                    if not any(t in _PIECES for t in more - _EMPTY if _is_text(t)):
                        break
                before = self._ended(before, turn, *ends)
            elif kind in (n.Macro, n.CallBlock, n.Block):
                params, defaults = ([], []) if kind is n.Block else (s.args, s.defaults)
                for param, default in zip(params[len(params) - len(defaults):], defaults, strict=True):
                    self._assign(param, self._value(default))
                called = self._name(s.name) if kind is n.Macro else "caller" if kind is n.CallBlock else (".", s.name)
                self._put(called, self._ref(s, params))
                texts = self._printed(s.body)
                self._put(("()", id(s)), texts)
                if kind is not n.Macro:
                    before = self._joined(before, texts if kind is n.Block else self._value(s.call))
            elif kind is n.With:
                for target, value in zip(s.targets, s.values, strict=True):
                    self._assign(target, self._value(value))
                before = self._print(s.body, before)
            else:
                for child in s.iter_child_nodes():
                    if isinstance(child, n.Expr):
                        self._value(child)
                    else:
                        before = self._print([child], before)
        return before

    # -- expressions --------------------------------------------------- #

    def _each(self, texts: frozenset) -> frozenset:
        """What going through *texts* gives: what a list holds, or the characters of a text."""
        return self._all(texts, *map(frozenset, self._cut(texts)))

    @staticmethod
    def _cut(texts: frozenset) -> frozenset:
        """Those of *texts* that are followed when a piece is cut out: short ones and those that hold or
        are a piece of an internal name."""
        return frozenset(t for t in texts if _is_text(t) and "_" in t and (len(t) < 5 or "__" in t or t in _PIECES))

    def _value(self, e) -> frozenset:
        """The texts and numbers *e* can be or hold."""
        self.budget.take(1)
        n, kind = self.n, type(e)
        if kind in (n.Const, n.TemplateData):
            value = e.value if kind is n.Const else e.data
            return self._made(lambda t: t, frozenset([value])) if type(value) in (str, int) else _NONE
        if kind is n.Name:
            return self.known.get(self._name(e.name), _NONE)
        if kind is n.Concat:
            return self._joined(*map(self._value, e.nodes)) or _NONE
        if kind in (n.Add, n.Sub, n.Mul, n.Mod):
            left, right = self._value(e.left), self._value(e.right)
            made = self._filled(left, right, _percents, _percent) if kind is n.Mod else (
                self._made({n.Add: operator.add, n.Sub: operator.sub, n.Mul: _times}[kind], left, right))
            return made if all(map(_is_text, left | right)) and kind is n.Add and not self._holds(e) else self._all(left, right, made)
        if kind is n.Neg:
            return self._made(operator.neg, self._value(e.node))
        if kind is n.Getattr:
            if isinstance(e.node, n.Name) and e.node.name == "loop" and e.attr in _COUNTS:
                return _NONE
            return self._look(e, self._value(e.node), frozenset([e.attr]))
        if kind is n.Getitem:
            base = self._value(e.node)
            if not isinstance(e.arg, n.Slice):
                return self._look(e, base, self._value(e.arg))
            ends = [self._value(x) if x is not None else frozenset([None]) for x in (e.arg.start, e.arg.stop, e.arg.step)]
            return self._all(base, self._made(lambda t, *ends: t[slice(*ends)], self._cut(base), *ends))
        if kind is n.Filter:
            return self._filter(e, _NONE)
        if kind is n.Call:
            return self._call(e)
        parts = [c for child in e.iter_child_nodes() for c in (child.iter_child_nodes() if isinstance(child, n.Helper) else [child])]
        return self._all(*map(self._value, parts))

    def _holds(self, e) -> bool:
        """Whether the sum *e* has a written list in it."""
        n = self.n
        return any(isinstance(side, (n.List, n.Tuple)) or isinstance(side, n.Add) and self._holds(side) for side in (e.left, e.right))

    def _look(self, e, base: frozenset, key: frozenset) -> frozenset:
        """What the lookup of *key* on *base* can give."""
        self._judge(e, key, base)
        if "format" in key or "format_map" in key:
            self._judge(e, frozenset(f for t in base if _is_text(t)
                                     for place in _OPEN_RE.findall(t) for f in _FIELD_RE.findall(place)), base)
        numbers = frozenset(k for k in key if isinstance(k, int))
        return self._all(base, self.known.get("held", _NONE), *(self.known.get((".", k), _NONE) for k in key),
                         self._made(lambda t, i: t[i], self._cut(base), numbers))

    def _arguments(self, e) -> tuple[list, dict, frozenset]:
        """The values by place and by name, and all of them together."""
        args, named = [self._value(a) for a in e.args], {k.key: self._value(k.value) for k in e.kwargs}
        more = [self._value(x) for x in (e.dyn_args, e.dyn_kwargs) if x is not None]
        return args, named, self._all(*args, *named.values(), *more, frozenset(named))

    def _filter(self, e, start: frozenset) -> frozenset:
        """The filter *e*, or a chain of them, on its value; on *start* where it has none, as in a block."""
        if e.name == "join" and isinstance(e.node, (self.n.List, self.n.Tuple)):
            return self._in_order(e.node, self._arguments(e)[2] if e.args or e.kwargs else _EMPTY)
        value = start if e.node is None else self._filter(e.node, start) if isinstance(e.node, self.n.Filter) else self._value(e.node)
        args, _, everything = self._arguments(e)
        if e.name in _BY_ATTRIBUTE:
            named = args[0] if e.name in ("selectattr", "rejectattr") and args else everything
            self._judge(e, frozenset(p for t in named if isinstance(t, str) for p in re.split("[.,]", t)), value)
        if e.name == "map" and args:
            return self._all(value, *(self._changed(name, value, args[1:], everything) for name in args[0] if _is_text(name)))
        return self._changed(e.name, value, args, everything)

    def _in_order(self, listed, between: frozenset) -> frozenset:
        """The written list *listed* joined with *between*, its entries in their order."""
        texts: Optional[frozenset] = None
        for value in map(self._value, listed.items):
            texts = value if texts is None else self._joined(texts, between, value)
        return texts or _NONE

    def _changed(self, name: str, value: frozenset, args: list, everything: frozenset) -> frozenset:
        """*value* after the filter or text method *name*: what is known to be made, *value* and the arguments."""
        made = _NONE
        if name in _CHANGES:
            made = self._made(_CHANGES[name], value, *args)
        elif name == "join":
            texts = value | args[0] if args else value
            made = self._joined(texts, texts, texts) or _NONE
            made |= self._joined(texts, texts) or _NONE
        elif name == "format":
            made = self._filled(value, everything, _percents, _percent)
        elif name == "translate":
            made = self._made(lambda t, a, b: t.replace(chr(a), chr(b)), value, everything, everything)
        elif name in ("list", "first", "last", "random", "batch", "slice"):
            made = self._each(value)
        return self._all(value, everything, made)

    def _call(self, e) -> frozenset:
        n = self.n
        if isinstance(e.node, (n.Getattr, n.Getitem)):
            value = self._value(e.node.node)
            names = frozenset([e.node.attr]) if isinstance(e.node, n.Getattr) else self._value(e.node.arg)
            what = self._look(e.node, value, names)
        else:
            value, names, what = _NONE, _NONE, self._value(e.node)
        args, named, everything = self._arguments(e)
        out = [everything]
        for text in what:
            if text in self.refs:
                self.budget.take(20 + len(everything))
                node, params = self.refs[text]
                for i, param in enumerate(params):
                    given = args[i] if i < len(args) else named.get(getattr(param, "name", ""), _NONE)
                    self._assign(param, self._each(given) if isinstance(node, n.For) else everything if e.dyn_args or e.dyn_kwargs else given)
                self._put("varargs", everything)
                self._put("kwargs", everything)
                out.append(self.known.get(("()", id(node)), _NONE))
        for name in names:
            if name in _PUTTING:
                self._put("held", everything)
            elif name == "join":
                listed = len(e.args) == 1 and isinstance(e.args[0], (n.List, n.Tuple))
                out = [self._in_order(e.args[0], value)] if listed else out + [self._changed("join", everything, [value], everything)]
            elif name == "format":
                out.append(self._filled(value, everything, lambda t: t.count("{"), _braced))
            elif isinstance(name, str):
                out.append(self._changed(name, value, args, everything))
        return self._all(*out)


def _narrow(form: str) -> str:
    """*form*, the way a value is written. Raises ValueError where it asks for a width of three digits or more."""
    if _WIDE_RE.search(form):
        raise ValueError
    return form


def _percents(text: str) -> int:
    return len(_PERCENT_RE.findall(text))


def _percent(text: str, ways: tuple) -> str:
    return _narrow(_PERCENT_RE.sub(r"%\1", text)) % ways


def _braced(text: str, ways: tuple) -> str:
    """*text* with *ways* in its places, one for a place and one for each place inside its format."""
    rest = iter(ways)

    def written(place: re.Match) -> str:
        value, form = next(rest), place.group()[1:-1].partition(":")[2]
        return format(value, _narrow(re.sub(r"\{\w*\}", lambda _: str(next(rest)), form)))

    return _BRACES_RE.sub(written, text)


def _times(a, b) -> str:
    text, count = (a, b) if isinstance(a, str) else (b, a)
    return text * min(count, _TEXT_MAX // max(len(text), 1) + 1)


def _environment():
    """A Jinja environment that parses what chat templates use: ``break``, ``continue``, ``do``
    and the ``generation`` block of Transformers."""
    from jinja2 import Environment, nodes
    from jinja2.ext import Extension, do, loopcontrols

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            return nodes.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True), lineno=line)

    return Environment(extensions=[loopcontrols, do, Generation], autoescape=True), nodes


def internal_lookup(source: str, budget: Budget) -> Optional[int]:
    """The line of a lookup in the chat template *source* that can reach an internal of Python or
    Jinja, None without one. Uses steps of *budget*, also when it raises: :class:`TooMuch` when none
    are left, ImportError without jinja2, and jinja2's TemplateSyntaxError, ValueError, RecursionError
    or MemoryError for a template that cannot be read."""
    env, nodes = _environment()
    return _Reader(nodes, env.parse(source), budget).read()
