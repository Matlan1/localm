# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validation of the ACE-Step v1 sampling options."""

import json
from pathlib import Path

import pytest

from localm.media.acestep_v1 import V1Error
from localm.media.acestep_v1.options import GUIDANCE_TYPES, SCHEDULERS, SamplerOptions


def test_defaults_are_the_reference_defaults():
    options = SamplerOptions.from_dict({})
    assert (options.steps, options.guidance, options.scheduler, options.guidance_type) == (60, 15.0, "euler", "apg")


def test_none_values_keep_the_defaults_and_known_values_are_taken():
    options = SamplerOptions.from_dict({"steps": None, "scheduler": "heun", "guidance_type": "cfg_star"})
    assert (options.steps, options.scheduler, options.guidance_type) == (60, "heun", "cfg_star")
    assert SamplerOptions.from_dict(options.as_dict()) == options


@pytest.mark.parametrize("bad, word", [
    ({"scheduler": "karras"}, "samplers are euler, heun, pingpong"),
    ({"guidance_type": "dynamic"}, "guidance types are apg, cfg, cfg_star"),
    ({"steps": 0}, "1 to 200"),
    ({"guidance": 0}, "above 0"),
    ({"shift": 0}, "shift"),
    ({"lyrics_strength": 11}, "lyrics strength"),
    ({"guidance_interval": 1.5}, "guidance interval"),
    ({"guidance_decay": -1}, "guidance decay"),
    ({"min_guidance": 101}, "min guidance"),
    ({"omega": 500}, "omega"),
    ({"surprise": 1}, "Unknown"),
])
def test_values_the_reference_cannot_take_are_refused_by_name(bad, word):
    with pytest.raises(V1Error, match=word):
        SamplerOptions.from_dict(bad)


def test_double_condition_needs_both_scales_above_one():
    assert not SamplerOptions(text_guidance=2.0).double_condition
    assert not SamplerOptions(text_guidance=2.0, lyric_guidance=1.0).double_condition
    assert SamplerOptions(text_guidance=2.0, lyric_guidance=3.0).double_condition


def test_the_option_lists_are_the_reference_ones():
    assert SCHEDULERS == ("euler", "heun", "pingpong") and GUIDANCE_TYPES == ("apg", "cfg", "cfg_star")


def test_oss_steps_accept_a_list_or_a_comma_string_and_refuse_nonsense():
    assert SamplerOptions.from_dict({"oss_steps": [10, 20, 60]}).oss_steps == (10, 20, 60)
    assert SamplerOptions.from_dict({"oss_steps": "10, 20,60"}).oss_steps == (10, 20, 60)
    assert SamplerOptions.from_dict({}).oss_steps == ()
    for bad in ("a,b", [0], [1001], list(range(1, 202))):
        with pytest.raises(V1Error):
            SamplerOptions.from_dict({"oss_steps": bad})
    with pytest.raises(V1Error, match="heun"):
        SamplerOptions.from_dict({"oss_steps": [5, 10], "scheduler": "heun"})


_INERT_CASES = json.loads((Path(__file__).resolve().parents[1] / "tests-js" / "fixtures"
                           / "acestep-v1-inert-cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _INERT_CASES, ids=[c["name"] for c in _INERT_CASES])
def test_the_inputs_the_sampler_ignores_are_the_shared_cases(case):
    options = SamplerOptions.from_dict(case["given"])
    assert options.inert_fields(case["given"], case.get("lyrics_blank", False)) == case["inert"]


def test_ignored_values_are_named_with_their_cause_and_never_refused():
    options = SamplerOptions.from_dict({"steps": 20, "oss_steps": [4, 8]})
    notes = options.ignored_notes({"steps": 20, "oss_steps": [4, 8]})
    assert notes == {"steps": "The step count you set has no effect while a step list is set "
                              "(the list decides the steps)."}
    assert options.steps == 20 and options.oss_steps == (4, 8)
    assert options.ignored_notes({"oss_steps": [4, 8]}) == {}


def test_a_default_never_counts_as_a_value_the_user_set():
    options = SamplerOptions(oss_steps=(4, 8), scheduler="pingpong", text_guidance=2.5,
                             lyric_guidance=3.0, erg_lyric=False)
    assert options.ignored_notes({}, lyrics_blank=True) == {}


def test_guidance_helpers_follow_the_reference_switches():
    assert not SamplerOptions(guidance=1.0).guidance_on and SamplerOptions().guidance_on
    assert SamplerOptions(guidance=1.0).guided_span == (0, 0)
    assert SamplerOptions(steps=60).guided_span == (15, 45)
    assert SamplerOptions(steps=60, oss_steps=(10, 20)).schedule_steps == 2


@pytest.mark.parametrize("bad,word", [
    ({"guidance": float("nan")}, "finite"), ({"guidance": float("inf")}, "finite"),
    ({"guidance": 1e9}, "at most 100"), ({"steps": 201}, "1 to 200"), ({"steps": 0}, "1 to 200"),
    ({"shift": float("nan")}, "finite"), ({"omega": float("inf")}, "finite"),
    ({"text_guidance": float("nan")}, "finite"),
])
def test_values_that_would_only_fail_after_the_load_are_refused_up_front(bad, word):
    with pytest.raises(V1Error, match=word):
        SamplerOptions.from_dict(bad)
    SamplerOptions.from_dict({"steps": 200, "guidance": 100})


def test_the_step_limit_is_the_one_every_surface_uses():
    from localm.media.acestep_v1 import constants
    from localm.settings_schema import NATIVE_STEPS_MAX
    assert constants.MAX_STEPS == NATIVE_STEPS_MAX
