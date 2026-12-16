# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map the argument names models commonly use onto a tool's own parameter names,
and explain a call whose arguments still do not fit the tool."""

from __future__ import annotations

import inspect
from typing import Optional

# Canonical parameter name -> names other coding harnesses use for it.
_ALIASES: dict[str, tuple[str, ...]] = {
    "path": ("file_path", "filepath", "file", "filename", "file_name", "target_file"),
    "old": ("old_str", "old_string", "old_text", "old_code", "search", "find", "original"),
    "new": ("new_str", "new_string", "new_text", "new_code", "replace", "replacement"),
    "content": ("contents", "file_content", "file_contents", "text", "code"),
}


# The keys a call object holds its arguments under.
_ENVELOPES = ("args", "arguments", "parameters")


def _params(tool_def) -> dict:
    params = getattr(tool_def, "params", None)
    return params if isinstance(params, dict) else {}


def normalize_args(tool_def, args: dict,
                   beside: Optional[dict] = None) -> tuple[dict, list[tuple[str, str]]]:
    """``(args, renamed)``: *args* with each alias renamed to the canonical name
    the tool declares, and the ``(alias, canonical)`` pairs that were renamed.

    An alias is renamed only when the tool declares the canonical name, does not
    declare the alias itself, and the call does not already carry the canonical
    name. *beside* holds keys the call object carried next to its args; each one
    the tool declares (directly or through an alias) and the args lack is added,
    and the rest are dropped. Neither input is modified.

    An ``args``, ``arguments`` or ``parameters`` object the tool does not
    declare, written among the arguments instead of around them (a call
    object nested one level too deep), gives its keys to the arguments, when
    none of them is also written beside it: no key is lost or overwritten. A
    key written in both stays as sent, so the call is reported as not fitting
    rather than run with one of the two values."""
    params = _params(tool_def)
    out = dict(args)
    for envelope in _ENVELOPES:
        inner = out.get(envelope)
        if (envelope in params or not isinstance(inner, dict)
                or any(k in out for k in inner)):
            continue
        del out[envelope]
        out.update(inner)
    for key, value in (beside or {}).items():
        canonical = key if key in params else next(
            (c for c, aliases in _ALIASES.items()
             if key in aliases and c in params), None)
        if canonical is not None and canonical not in out:
            out[canonical] = value
    renamed: list[tuple[str, str]] = []
    for canonical, aliases in _ALIASES.items():
        if canonical not in params or canonical in out:
            continue
        for alias in aliases:
            if alias in out and alias not in params:
                out[canonical] = out.pop(alias)
                renamed.append((alias, canonical))
                break
    return out, renamed


def bad_args_message(name: str, tool_def, args: dict,
                     tool_format=None) -> Optional[str]:
    """The error for a call whose *args* cannot be bound to the tool's function,
    naming what was sent, what is missing and what is unknown, with an example
    call in *tool_format* (a ``tool_formats.ToolFormat``; json when None);
    ``None`` when the arguments bind.

    Only the model-visible parameters count: a parameter whose name starts with
    an underscore is injected by the agent, never sent by the model."""
    fn = getattr(tool_def, "fn", None)
    if fn is None:
        return None
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    names = [p for p in list(sig.parameters)[1:] if not p.startswith("_")]
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD
                      for p in sig.parameters.values())
    declared = _params(tool_def)
    # A function that takes **kwargs (an MCP or plugin tool) binds whatever is
    # sent, so the required flags of its declared parameters are the check.
    declared_missing = [
        p for p, meta in declared.items()
        if accepts_any and isinstance(meta, dict) and meta.get("required")
        and not p.startswith("_") and p not in args]
    try:
        sig.bind(None, **args)
        if not declared_missing:
            return None
    except TypeError:
        pass
    required = [p for p in names
                if sig.parameters[p].default is inspect.Parameter.empty
                and sig.parameters[p].kind not in (inspect.Parameter.VAR_KEYWORD,
                                                   inspect.Parameter.VAR_POSITIONAL)]
    missing = [p for p in required if p not in args]
    unknown = [] if accepts_any else [k for k in args if k not in sig.parameters]
    if accepts_any:
        missing += [p for p in declared_missing if p not in missing]
        names = [p for p in declared if not p.startswith("_")] or names
        unknown = [k for k in args if declared and k not in declared]
    sent = ", ".join(args) if args else "nothing"
    lines = [f"{name} was not run: its arguments do not fit the tool. You sent: {sent}."]
    if missing:
        lines.append(f"Missing: {', '.join(missing)}.")
    if unknown:
        lines.append(f"Unknown: {', '.join(unknown)}. {name} takes: {', '.join(names)}.")
    if len(missing) == 1 and len(unknown) == 1:
        lines.append(f"You sent `{unknown[0]}`; the tool wants `{missing[0]}`. "
                     "Send it under that name.")
    from localm.inference.tool_formats import JSON
    from .prompts import _example_args
    fmt = tool_format or JSON
    lines.append(f"Every argument goes {fmt.args_place()}, and text written outside the "
                 "call is not passed to the tool. For example:\n"
                 + fmt.example(name, _example_args(name, tool_def)))
    return "\n".join(lines)


def int_args_message(name: str, tool_def, args: dict) -> Optional[str]:
    """One sentence for a call with a value in an ``int`` parameter that ``int()``
    cannot read, saying what the parameter takes; ``None`` when every such value
    is absent, empty or readable."""
    for param, meta in _params(tool_def).items():
        if not isinstance(meta, dict) or meta.get("type") != "int":
            continue
        value = args.get(param)
        if not isinstance(value, str) or not value.strip():
            continue
        try:
            int(value)
        except ValueError:
            shown = repr(value if len(value) <= 40 else value[:40] + "...")
            if param in ("offset", "limit"):
                return (f"{name} was not run: offset takes one whole number (the first "
                        "line) and limit one whole number (how many lines), so "
                        f"{param}={shown} is not accepted.")
            return (f"{name} was not run: {param} takes one whole number, so "
                    f"{shown} is not accepted.")
    return None
