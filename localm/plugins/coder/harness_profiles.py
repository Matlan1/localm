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
  - thinking models: a larger ``max_tokens`` so the answer is not truncated after
    a long <think> scratchpad.

PRECEDENCE: a profile value is only a DEFAULT - an explicit caller value (a CLI
flag or a ``.localcoder/config.toml`` key) always wins.

Two accessors reflect a real asymmetry between the CLI and the GUI:
  - ``agent_gen_overrides`` returns only keys safe to apply in ANY construction
    path (the Agent, used by CLI + GUI + sub-agents). ``max_tokens`` is excluded
    here because the GUI passes no max_tokens by default (it relies on the
    backend default), so filling one could LOWER/truncate it.
  - ``cli_max_tokens`` is applied in the CLI, where a 2048 baseline cap already
    exists, so raising it for thinking models is strictly safe.
"""

from __future__ import annotations

# Keyed by prompts.detect_model_family() output. gemma and default have no
# overrides, so they keep baseline behavior.
_PROFILES: dict = {
    "small":    {"temperature": 0.3},
    "thinking": {"max_tokens": 4096},
}

# Generation kwargs safe to FILL in any path (additive, no truncation risk).
# max_tokens is intentionally NOT here - see the module docstring.
_AGENT_SAFE_GEN_KEYS = ("temperature",)


# Sampling temperature for code on a localm engine when nothing else sets one.
# See test_localm_server_body_carries_a_low_temperature.
CODE_TEMPERATURE = 0.2

# The CLI's prior hardcoded default, kept here so the baseline lives in one place.
CLI_DEFAULT_MAX_TOKENS = 2048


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
    """Gen-kwarg defaults safe to fill in the Agent for any path (explicit wins).

    Excludes ``max_tokens`` (see module docstring) so this never truncates a
    GUI/sub-agent call that relied on the backend's own default.
    """
    prof = family_profile(model_name)
    out = {k: v for k, v in prof.items() if k in _AGENT_SAFE_GEN_KEYS}
    return {**backend_gen_defaults(backend), **out}


def cli_max_tokens(model_name: str, baseline: int = CLI_DEFAULT_MAX_TOKENS) -> int:
    """The CLI's default max_tokens for *model_name* - the family override, or the
    baseline cap. Applied only when the user did not set max_tokens explicitly."""
    val = family_profile(model_name).get("max_tokens")
    return int(val) if val is not None else int(baseline)
