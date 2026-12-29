# SPDX-License-Identifier: AGPL-3.0-or-later
"""The sampler values and the thinking choice saved in Settings, and what a chat of
localm's own makes of them.

Only a caller that asks gets them: a chat request with ``sampler_options``
(``use_saved``), ``localm run`` and scheduled chat jobs. ``Engine.chat_stream``
never adds any."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from localm.inference import samplers
from localm.inference.samplers import MIN_P, Resolution


class SamplerUnsupportedError(ValueError):
    """A sampler of the request that the model or its runtime cannot run; the
    message names the field and what to do."""


def saved_values(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The sampler settings of *cfg* (default: config.json), by name. A stored value
    that is not usable is logged at WARNING and its default taken."""
    if cfg is None:
        from localm.config import load_config
        cfg = load_config()
    out = {}
    for name, default in samplers.SAVED_DEFAULTS.items():
        value = cfg.get(name, default)
        if value is not None:
            try:
                value = samplers.checked(name, value)
            except ValueError as e:
                from localm.debuglog import logger
                logger.warning("%s in config.json %s; the default applies", name, e)
                value = default
        out[name] = default if value is None else value
    return out


# On a reply to localm's own chat: "on", "off" or "auto", what was in force for it.
THINKING_HEADER = "X-Localm-Thinking"


def thinking_word(asked: Optional[bool]) -> str:
    """``chat_stream``'s ``thinking`` value *asked* as the choice it stands for."""
    return "auto" if asked is None else "on" if asked else "off"


def saved_thinking(cfg: Optional[Mapping[str, Any]] = None) -> Optional[bool]:
    """The ``thinking`` setting of *cfg* (default: config.json) as ``chat_stream``
    takes it: True for "on", False for "off", None for "auto". Any other stored value is
    logged at WARNING and counts as "auto"."""
    if cfg is None:
        from localm.config import load_config
        cfg = load_config()
    value = cfg.get("thinking") or "auto"
    if value not in ("auto", "on", "off"):
        from localm.debuglog import logger
        logger.warning("thinking in config.json is %r; each model decides by itself", value)
    return {"on": True, "off": False}.get(value)


def choose(engine, requested: Mapping[str, Any], *, temperature: float,
           truncation: Optional[Mapping[str, Any]] = None, use_saved: bool = False,
           skip_unsupported: bool = False, coding: bool = False,
           strict: bool = False, cfg: Optional[Mapping[str, Any]] = None) -> Resolution:
    """The samplers *engine* answers a request with (``samplers.resolve``).

    With *use_saved* the values of Settings (*cfg*, default: config.json) are added,
    except on a coding request
    (*coding*, or a code model) and on a reply bound to a format (*strict*), where
    they are named as skipped. What the engine cannot run is skipped and named when
    it comes from Settings or with *skip_unsupported*; otherwise
    :class:`SamplerUnsupportedError` is raised. A ``min_p`` of the request is only
    checked with *skip_unsupported*. Raises ``samplers.SamplerConflictError`` for two
    requested ones that cannot run together."""
    saved = saved_values(cfg) if use_saved else None
    barred = None
    if saved is not None:
        from localm.inference.code_sampling import engine_model_id, is_code_model
        if coding or is_code_model(engine_model_id(engine)):
            barred = samplers.CODING
        elif strict:
            barred = samplers.FORMAT

    def come_to(asked: Mapping[str, Any], stored: Optional[Mapping[str, Any]]) -> Resolution:
        plain = samplers.resolve(asked, temperature=temperature, truncation=truncation)
        found = plain if stored is None else samplers.resolve(
            asked, temperature=temperature, truncation=truncation, saved=stored)
        if barred is not None:
            extra = {name: barred for name in found.used if name not in plain.used}
            found = Resolution(plain.values, plain.used, {**plain.skipped, **extra},
                               plain.min_p)
        return _runnable(engine, found, plain, skip_unsupported)

    found = come_to(requested, saved)
    reason = found.skipped.get("mirostat")
    if reason not in (samplers.MODEL, samplers.RUNTIME):
        return found
    # A mirostat the engine cannot run keeps nothing else from being used.
    rest = {k: v for k, v in requested.items() if samplers.family_of(k) != "mirostat"}
    return come_to(rest, None if saved is None else {**saved, "mirostat": 0}).without(
        {"mirostat": reason})


def own_chat(engine, given: Optional[Mapping[str, Any]] = None, *,
             temperature: Optional[float] = None) -> Resolution:
    """The samplers of a reply *engine* gives in localm's own chat outside the server:
    the *given* ones (``min_p`` among them) and those saved in Settings, without what
    the engine cannot run. *temperature* None takes the one in Settings."""
    given = dict(given or {})
    if temperature is None:
        from localm.config import DEFAULT_CONFIG, load_config
        temperature = float(load_config().get("temperature", DEFAULT_CONFIG["temperature"]))
    return choose(engine, {k: v for k, v in given.items() if k != MIN_P},
                  temperature=temperature, truncation={MIN_P: given.get(MIN_P)},
                  use_saved=True, skip_unsupported=True)


def reply_options(engine, given: Optional[Mapping[str, Any]] = None, *,
                  temperature: Optional[float] = None,
                  thinking: Optional[str] = None) -> tuple[dict, Optional[Resolution]]:
    """``(options, found)`` for one reply of *engine* in localm's own chat: the
    arguments of ``chat_stream`` and what they come to (``own_chat``). For a server
    (an ``HttpEngine``, which has a ``sampler_report``) the *given* values are passed
    on, the server adds those of its own Settings, and *found* is None. *thinking* is
    the chat's own choice ("on", "off", or "auto" for what the model does by itself);
    None takes the setting."""
    chosen = {"on": True, "off": False}.get(thinking or "")
    if not hasattr(engine, "sampler_report"):
        found = own_chat(engine, given, temperature=temperature)
        wanted = chosen if thinking else saved_thinking()
        return {**found.options(), **({} if wanted is None else {"thinking": wanted})}, found
    given = dict(given or {})
    min_p = given.pop(MIN_P, None)
    return {"sampler_options": {"use_saved": True, "skip_unsupported": True,
                                **({"saved_thinking": False} if thinking == "auto" else {})},
            **({} if chosen is None else {"thinking": chosen}),
            **({"samplers": given} if given else {}),
            **({} if min_p is None else {MIN_P: min_p})}, None


def _runnable(engine, found: Resolution, plain: Resolution, skip: bool) -> Resolution:
    """*found* without what *engine* cannot run. *plain* is what the request alone
    comes to: unless *skip*, a sampler in it is refused instead."""
    options = dict(found.values)
    if found.min_p is not None and (skip or plain.min_p is None):
        options[MIN_P] = found.min_p
    refused = list(engine.unsupported_sampling(options)) if options else []
    if not refused:
        return found
    left_out = {}
    for name in dict.fromkeys(samplers.family_of(n) or n for n in refused):
        fields = [n for n in refused if (samplers.family_of(n) or n) == name]
        message = engine.sampler_refusal(fields) if name != MIN_P else None
        if not skip and name in plain.used:
            asked = samplers.switches(n for n in refused
                                      if (samplers.family_of(n) or n) in plain.used)
            listed = " and ".join(asked)
            raise SamplerUnsupportedError(engine.sampler_refusal(asked) or (
                f"The model {engine.display_name!r} cannot use {listed}. Leave "
                f"{'it' if len(asked) == 1 else 'them'} out, or choose a GGUF model."))
        by_runtime = message is not None and message == samplers.runtime_refusal(fields)
        left_out[name] = samplers.RUNTIME if by_runtime else samplers.MODEL
    return found.without(left_out)
