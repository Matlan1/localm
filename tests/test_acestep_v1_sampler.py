# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 sampler against a transcription of the reference loop."""

import pytest

np = pytest.importorskip("numpy")

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from localm.media.acestep_v1 import V1Cancelled  # noqa: E402
from localm.media.acestep_v1 import constants, sampler  # noqa: E402
from localm.media.acestep_v1.options import SamplerOptions  # noqa: E402


def _reference_loop(velocity_fn, noise, steps, cfg):
    """Verbatim transcription of the reference generate loop (step10 pipeline)."""
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    scheduler.set_timesteps(steps, device=noise.device)
    omega = 0.9 + 0.2 / (1 + np.exp(-1.0))
    latent, momentum = noise, 0
    for i, t in enumerate(scheduler.timesteps):
        guided = steps // 4 <= i < 3 * steps // 4
        velocity = velocity_fn(latent, t, guided)
        if guided:
            pos, neg = velocity.chunk(2)
            axes = (-2, -1)
            momentum = pos.float() - neg.float() - 0.75 * momentum
            norm = torch.linalg.vector_norm(momentum, dim=axes, keepdim=True)
            delta = momentum * (2.5 / norm.clamp_min(2.5))
            unit = torch.nn.functional.normalize(pos.float(), dim=axes)
            delta = delta - (delta * unit).sum(dim=axes, keepdim=True) * unit
            velocity = (pos + (cfg - 1) * delta).to(pos.dtype)
        dt = (scheduler.sigmas[i + 1] - scheduler.sigmas[i]).item()
        delta = velocity.float() * dt
        latent = (latent.float() + delta + (delta - delta.mean()) * float(omega - 1)).to(noise.dtype)
    return latent


def _stub_velocity(latent, t, names):
    base = torch.sin(latent * 3.0) * (float(t) / 1000.0 + 0.25)
    branches = {"cond": base, "text_only": 0.9 * base + 0.02 * torch.sin(latent),
                "null": 0.8 * base + 0.05 * torch.cos(latent)}
    return torch.cat([branches[n] for n in names], dim=0)


def _noise():
    gen = torch.Generator().manual_seed(7)
    return torch.randn(1, 8, 16, 12, generator=gen)


def _opts(**kw):
    return SamplerOptions(**{"steps": 12, **kw})


def test_euler_apg_matches_a_transcription_of_the_reference_loop():
    out = sampler.sample(_stub_velocity, _noise(), _opts())
    want = _reference_loop(lambda l, t, guided: _stub_velocity(l, t, ("cond", "null") if guided else ("cond",)),
                           _noise(), 12, 15.0)
    assert torch.allclose(out, want, atol=1e-6)


def test_latent_frames_for_30_seconds_and_3_seconds():
    assert sampler.latent_frames(30) == (30 * 44100 + 4095) // 4096
    assert sampler.latent_frames(3) == (3 * 44100 + 4095) // 4096
    assert sampler.latent_frames(30) == 323


def test_guidance_window_is_the_middle_half_by_default_and_follows_the_interval():
    assert sampler.guidance_window(60, 0.5) == (15, 45)
    assert sampler.guidance_window(60, 1.0) == (0, 60)
    assert sampler.guidance_window(60, 0.0) == (30, 30)


def test_apg_removes_the_parallel_component():
    pos = torch.randn(1, 8, 16, 12, generator=torch.Generator().manual_seed(1))
    neg = torch.randn(1, 8, 16, 12, generator=torch.Generator().manual_seed(2))
    out, momentum = sampler.apg(pos, neg, 0, 1.0)
    assert torch.allclose(out, pos, atol=1e-6)
    out, momentum = sampler.apg(pos, neg, 0, 15.0)
    unit = torch.nn.functional.normalize(pos.float(), dim=(-2, -1))
    along = ((out - pos).float() * unit).sum(dim=(-2, -1))
    assert along.abs().max() < 1e-4


def test_cfg_is_the_reference_formula():
    pos, neg = torch.randn(1, 4, 4, 4), torch.randn(1, 4, 4, 4)
    assert torch.allclose(sampler.cfg(pos, neg, 3.0), neg + 3.0 * (pos - neg))


def test_cfg_zero_star_follows_the_reference_formula_and_zeroes_the_first_steps():
    pos, neg = torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4)
    alpha = ((pos.view(2, -1) * neg.view(2, -1)).sum(1, keepdim=True)
             / ((neg.view(2, -1) ** 2).sum(1, keepdim=True) + 1e-8)).view(2, 1, 1, 1)
    want = neg * alpha + 4.0 * (pos - neg * alpha)
    assert torch.allclose(sampler.cfg_zero_star(pos, neg, 4.0, 5), want, atol=1e-6)
    assert torch.equal(sampler.cfg_zero_star(pos, neg, 4.0, 1), pos * 0.0)
    assert torch.allclose(sampler.cfg_zero_star(pos, neg, 4.0, 1, use_zero_init=False), want, atol=1e-6)


def test_double_condition_is_the_reference_formula():
    pos, txt, neg = (torch.randn(1, 4, 4, 4) for _ in range(3))
    want = (1 - 2.0) * neg + (2.0 - 3.0) * txt + 3.0 * pos
    assert torch.allclose(sampler.double_condition(pos, neg, txt, 2.0, 3.0), want)


def test_the_guidance_scale_decays_linearly_to_the_minimum_across_the_span():
    options = _opts(guidance=15.0, min_guidance=3.0, guidance_decay=1.0)
    assert sampler.guidance_scale_at(3, 3, 9, options) == 15.0
    assert abs(sampler.guidance_scale_at(8, 3, 9, options) - 3.0) < 1e-9
    assert sampler.guidance_scale_at(5, 3, 9, _opts(guidance_decay=0.0)) == 15.0


@pytest.mark.parametrize("kind", ["cfg", "cfg_star", "apg"])
def test_each_guidance_type_changes_the_result_and_runs_the_guided_span(kind):
    seen = []

    def fn(latent, t, names):
        seen.append(names)
        return _stub_velocity(latent, t, names)

    out = sampler.sample(fn, _noise(), _opts(guidance_type=kind, guidance=4.0))
    assert [n for n in seen if len(n) == 2] == [("cond", "null")] * 6
    base = sampler.sample(_stub_velocity, _noise(), _opts(guidance_type="apg", guidance=4.0))
    assert torch.isfinite(out).all()
    assert (kind == "apg") == torch.allclose(out, base)


@pytest.mark.parametrize("kind", ["heun", "pingpong"])
def test_each_scheduler_runs_and_differs_from_euler(kind):
    gen = torch.Generator().manual_seed(3)
    out = sampler.sample(_stub_velocity, _noise(), _opts(scheduler=kind), generator=gen)
    euler = sampler.sample(_stub_velocity, _noise(), _opts())
    assert torch.isfinite(out).all() and out.shape == euler.shape
    assert not torch.allclose(out, euler, atol=1e-4)


def test_pingpong_is_reproducible_for_one_generator_seed_and_differs_across_seeds():
    def run(seed):
        return sampler.sample(_stub_velocity, _noise(), _opts(scheduler="pingpong"),
                              generator=torch.Generator().manual_seed(seed))

    assert torch.equal(run(5), run(5)) and not torch.equal(run(5), run(6))


def test_heun_evaluates_the_model_twice_per_step_after_the_first():
    calls = []

    def fn(latent, t, names):
        calls.append(names)
        return _stub_velocity(latent, t, names)

    sampler.sample(fn, _noise(), _opts(scheduler="heun", guidance=1.0))
    assert len(calls) == 2 * 12 - 1


def test_double_condition_guidance_uses_three_branches_between_the_guided_steps():
    seen = []

    def fn(latent, t, names):
        seen.append(names)
        return _stub_velocity(latent, t, names)

    sampler.sample(fn, _noise(), _opts(text_guidance=2.0, lyric_guidance=3.0))
    assert seen.count(("cond", "text_only", "null")) == 6 and ("cond", "null") not in seen


def test_guidance_of_zero_or_one_never_runs_the_guided_branch():
    for scale in (0.0, 1.0):
        seen = []
        sampler.sample(lambda l, t, n, seen=seen: seen.append(n) or _stub_velocity(l, t, n), _noise(),
                       _opts(guidance=scale))
        assert set(seen) == {("cond",)}


def test_guidance_interval_selects_the_guided_steps():
    seen = []
    sampler.sample(lambda l, t, n: seen.append(n) or _stub_velocity(l, t, n), _noise(),
                   _opts(guidance_interval=1.0))
    assert all(len(n) == 2 for n in seen)


def test_cancel_between_steps_raises_and_stops_calling_the_model():
    calls = []

    def fn(latent, t, names):
        calls.append(1)
        return _stub_velocity(latent, t, names)

    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 3

    with pytest.raises(V1Cancelled):
        sampler.sample(fn, _noise(), _opts(), cancel_check=cancel)
    assert len(calls) == 3


def test_constants_match_the_reference_defaults():
    assert constants.STEPS == 60 and constants.GUIDANCE == 15.0 and constants.SIGMA_SHIFT == 3.0
    assert abs(constants.OMEGA - (0.9 + 0.2 / (1 + np.exp(-1.0)))) < 1e-12
    defaults = SamplerOptions()
    assert (defaults.omega, defaults.guidance_interval, defaults.min_guidance) == (10.0, 0.5, 3.0)
    assert defaults.scheduler == "euler" and defaults.guidance_type == "apg"
    assert defaults.erg_tag and defaults.erg_lyric and defaults.erg_diffusion


def test_shift_changes_the_schedule():
    default = sampler.sample(_stub_velocity, _noise(), _opts())
    shifted = sampler.sample(_stub_velocity, _noise(), _opts(shift=1.0))
    assert not torch.allclose(default, shifted, atol=1e-3)
    assert torch.equal(default, sampler.sample(_stub_velocity, _noise(), _opts(shift=constants.SIGMA_SHIFT)))


def test_omega_changes_the_step_around_its_mean():
    a = sampler.sample(_stub_velocity, _noise(), _opts(omega=10.0))
    b = sampler.sample(_stub_velocity, _noise(), _opts(omega=0.0))
    assert not torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("kind", ["euler", "pingpong"])
def test_oss_steps_run_exactly_those_steps_of_the_longer_schedule(kind):
    calls = []

    def fn(latent, t, names):
        calls.append(float(t))
        return _stub_velocity(latent, t, names)

    gen = torch.Generator().manual_seed(1)
    out = sampler.sample(fn, _noise(), _opts(scheduler=kind, oss_steps=(4, 8, 12), guidance=1.0), generator=gen)
    full = sampler.make_scheduler(_opts())
    full.set_timesteps(12)
    picked = [float(full.timesteps[n - 1]) / 1000 for n in (4, 8, 12)]
    shift = constants.SIGMA_SHIFT
    want = [1000 * shift * s / (1 + (shift - 1) * s) for s in picked]
    assert calls == pytest.approx(want, rel=1e-3) and len(calls) == 3 and torch.isfinite(out).all()


def test_the_guided_span_follows_the_length_of_the_oss_list():
    seen = []
    sampler.sample(lambda l, t, n: seen.append(n) or _stub_velocity(l, t, n), _noise(),
                   _opts(oss_steps=(2, 4, 6, 8)))
    assert [len(n) for n in seen] == [1, 2, 2, 1]
