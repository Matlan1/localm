# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ACE-Step v1 sampler against a transcription of the reference loop."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from localm.media.acestep_v1 import V1Cancelled  # noqa: E402
from localm.media.acestep_v1 import constants, sampler  # noqa: E402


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


def _stub_velocity(latent, t, guided):
    base = torch.sin(latent * 3.0) * (float(t) / 1000.0 + 0.25)
    if not guided:
        return base
    return torch.cat([base, 0.8 * base + 0.05 * torch.cos(latent)], dim=0)


def _noise():
    gen = torch.Generator().manual_seed(7)
    return torch.randn(1, 8, 16, 12, generator=gen)


def test_sample_matches_a_transcription_of_the_reference_loop():
    out = sampler.sample(_stub_velocity, _noise(), steps=12, cfg=15.0)
    want = _reference_loop(_stub_velocity, _noise(), 12, 15.0)
    assert torch.allclose(out, want, atol=1e-6)


def test_latent_frames_for_30_seconds_and_3_seconds():
    assert sampler.latent_frames(30) == (30 * 44100 + 4095) // 4096
    assert sampler.latent_frames(3) == (3 * 44100 + 4095) // 4096
    assert sampler.latent_frames(30) == 323


def test_guidance_window_is_the_middle_half():
    active = [i for i in range(60) if sampler.guidance_active(i, 60)]
    assert active == list(range(15, 45))


def test_apg_removes_the_parallel_component():
    pos = torch.randn(1, 8, 16, 12, generator=torch.Generator().manual_seed(1))
    neg = torch.randn(1, 8, 16, 12, generator=torch.Generator().manual_seed(2))
    out, momentum = sampler.apg(pos, neg, 0, 1.0)
    assert torch.allclose(out, pos, atol=1e-6)
    out, momentum = sampler.apg(pos, neg, 0, 15.0)
    unit = torch.nn.functional.normalize(pos.float(), dim=(-2, -1))
    along = ((out - pos).float() * unit).sum(dim=(-2, -1))
    assert along.abs().max() < 1e-4


def test_unguided_steps_call_the_model_with_batch_one():
    sizes = []

    def fn(latent, t, guided):
        out = _stub_velocity(latent, t, guided)
        sizes.append((guided, out.shape[0]))
        return out

    sampler.sample(fn, _noise(), steps=8, cfg=5.0)
    assert {g: n for g, n in set(sizes)} == {False: 1, True: 2}
    assert [g for g, _ in sizes] == [False] * 2 + [True] * 4 + [False] * 2


def test_cancel_between_steps_raises_and_stops_calling_the_model():
    calls = []

    def fn(latent, t, guided):
        calls.append(1)
        return _stub_velocity(latent, t, guided)

    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 3

    with pytest.raises(V1Cancelled):
        sampler.sample(fn, _noise(), steps=12, cfg=5.0, cancel_check=cancel)
    assert len(calls) == 3


def test_constants_match_the_reference_defaults():
    assert constants.STEPS == 60 and constants.GUIDANCE == 15.0 and constants.SIGMA_SHIFT == 3.0
    assert abs(constants.OMEGA - (0.9 + 0.2 / (1 + np.exp(-1.0)))) < 1e-12


def test_shift_changes_the_schedule_and_matches_the_scheduler_with_that_shift():
    default = sampler.sample(_stub_velocity, _noise(), steps=12, cfg=15.0)
    shifted = sampler.sample(_stub_velocity, _noise(), steps=12, cfg=15.0, shift=1.0)
    assert not torch.allclose(default, shifted, atol=1e-3)
    explicit = sampler.sample(_stub_velocity, _noise(), steps=12, cfg=15.0, shift=constants.SIGMA_SHIFT)
    assert torch.allclose(default, explicit, atol=0)
