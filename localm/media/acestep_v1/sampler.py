# SPDX-License-Identifier: AGPL-3.0-or-later
"""Flow-matching sampler and guidance of ACE-Step v1."""

from . import V1Cancelled
from .constants import OMEGA, RATE, SIGMA_SHIFT, STRIDE


def latent_frames(duration_s: float) -> int:
    """Latent frames covering *duration_s* seconds of 44.1 kHz audio."""
    return -(-round(duration_s * RATE) // STRIDE)


def guidance_active(i: int, steps: int) -> bool:
    """True for the middle half of the steps, where the guided pass runs."""
    return steps // 4 <= i < 3 * steps // 4


def apg(positive, negative, momentum, scale):
    """Adaptive projected guidance: returns the guided velocity and the new momentum."""
    import torch

    axes = (-2, -1)
    momentum = positive.float() - negative.float() - 0.75 * momentum
    norm = torch.linalg.vector_norm(momentum, dim=axes, keepdim=True)
    delta = momentum * (2.5 / norm.clamp_min(2.5))
    unit = torch.nn.functional.normalize(positive.float(), dim=axes)
    delta = delta - (delta * unit).sum(dim=axes, keepdim=True) * unit
    return (positive + (scale - 1) * delta).to(positive.dtype), momentum


def sample(velocity_fn, noise, steps, cfg, on_step=None, cancel_check=None, shift=SIGMA_SHIFT):
    """Run the flow-matching loop from *noise* and return the final latent.

    ``velocity_fn(latent, timestep, guided)`` returns the velocity: batch one on
    unguided steps, the conditional and unconditional branches stacked on guided
    steps. ``cancel_check()`` returning true raises :class:`V1Cancelled` before the
    next step; ``on_step(done, total)`` is called after each step. *shift* is the
    flow-matching sigma shift of the timestep schedule."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
    scheduler.set_timesteps(steps, device=noise.device)
    latent = noise
    momentum = 0
    for i, t in enumerate(scheduler.timesteps):
        if cancel_check is not None and cancel_check():
            raise V1Cancelled()
        guided = guidance_active(i, steps)
        velocity = velocity_fn(latent, t, guided)
        if guided:
            velocity, momentum = apg(*velocity.chunk(2), momentum, cfg)
        dt = (scheduler.sigmas[i + 1] - scheduler.sigmas[i]).item()
        delta = velocity.float() * dt
        latent = (latent.float() + delta + (delta - delta.mean()) * float(OMEGA - 1)).to(noise.dtype)
        if on_step is not None:
            on_step(i + 1, steps)
    return latent
