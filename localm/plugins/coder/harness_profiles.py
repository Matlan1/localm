# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Per-model harness profiles for the coder agent.

The system prompt already adapts to the model family (prompts.detect_model_family
-> gemma / thinking / small / default). This module extends that idea to the
HARNESS knobs - the numeric/behavioral settings around the loop - so a weak small
model and a long-reasoning model can run with settings tuned to them instead of a
single one-size default.

It tunes generation kwargs only:
  - small models: a steadier ``temperature``.
  - a localm server: ``repeat_penalty`` from the ``coding_repeat_penalty``
    setting (1.0 by default) and ``temperature`` 0.2 (see
    ``backend_gen_defaults``).

No profile sets a reply limit (``max_tokens``): a run has the caller's, else the
server's, and it grows when a reply is cut off (``loop._raise_reply_limit``).

PRECEDENCE: a profile value is only a DEFAULT - an explicit caller value (a CLI
flag or a ``.localcoder/config.toml`` key) always wins.

``agent_gen_overrides`` returns the defaults the Agent fills in on every path
(CLI, GUI, MCP and sub-agents).
"""

from __future__ import annotations

# Keyed by prompts.detect_model_family() output. gemma and default have no
# overrides, so they keep baseline behavior.
_PROFILES: dict = {
    "small":    {"temperature": 0.3},
}

# Generation kwargs filled in on every path.
_AGENT_SAFE_GEN_KEYS = ("temperature",)


# Sampling temperature for code on a localm engine when nothing else sets one.
# See test_localm_server_body_carries_a_low_temperature.
CODE_TEMPERATURE = 0.2

def _family(model_name: str) -> str:
    """The model family for *model_name* ('default' when unknown/empty)."""
    if not model_name:
        return "default"
    from .prompts import detect_model_family
    return detect_model_family(model_name)


def family_profile(model_name: str) -> dict:
    """The full profile override dict for *model_name*'s family ({} if none)."""
    return dict(_PROFILES.get(_family(model_name), {}))


def backend_gen_defaults(backend) -> dict:
    """Sampling defaults for code, filled only for a backend that takes localm's
    sampling extensions (``supports_grammar``): ``repeat_penalty`` from the
    ``coding_repeat_penalty`` setting (``code_sampling.coding_repeat_penalty``,
    1.0 by default) in place of the server's general one (1.1 by default, which
    penalises tokens repeated within the last 64), and ``temperature``
    ``CODE_TEMPERATURE`` in place of the server's chat default (0.8). A model
    family profile and an explicit caller value win over both. Any
    other server is sent nothing it might reject."""
    if getattr(backend, "supports_grammar", False) is True:
        from localm.inference.code_sampling import coding_repeat_penalty
        return {"repeat_penalty": coding_repeat_penalty(), "temperature": CODE_TEMPERATURE}
    return {}


def agent_gen_overrides(model_name: str, backend=None) -> dict:
    """Gen-kwarg defaults the Agent fills in for any path (explicit wins)."""
    prof = family_profile(model_name)
    out = {k: v for k, v in prof.items() if k in _AGENT_SAFE_GEN_KEYS}
    return {**backend_gen_defaults(backend), **out}
