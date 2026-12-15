# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validation of the ACE-Step v1 sampling options."""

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
    ({"steps": 0}, "at least one"),
    ({"guidance": 0}, "above zero"),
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
