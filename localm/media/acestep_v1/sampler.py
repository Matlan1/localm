# SPDX-License-Identifier: AGPL-3.0-or-later
"""Flow-matching sampler and guidance of ACE-Step v1."""

from . import V1Cancelled
from .constants import RATE, STRIDE
from .options import SamplerOptions


def latent_frames(duration_s: float) -> int:
    """Latent frames covering *duration_s* seconds of 44.1 kHz audio."""
    return -(-round(duration_s * RATE) // STRIDE)


def guidance_window(steps: int, interval: float) -> tuple:
    """``(start, end)`` step indices of the guided span: the middle *interval* share of *steps*."""
    return int(steps * ((1 - interval) / 2)), int(steps * (interval / 2 + 0.5))


def guidance_scale_at(i: int, start: int, end: int, options: SamplerOptions) -> float:
    """The guidance scale of step *i* of the guided span ``[start, end)``: the guidance scale,
    falling linearly toward the minimum scale by the decay share across the span."""
    if options.guidance_decay <= 0 or end - start <= 1:
        return options.guidance
    progress = (i - start) / (end - start - 1)
    return options.guidance - (options.guidance - options.min_guidance) * progress * options.guidance_decay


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


def cfg(positive, negative, scale):
    """Classifier-free guidance."""
    return negative + scale * (positive - negative)


def cfg_zero_star(positive, negative, scale, i, zero_steps=1, use_zero_init=True):
    """Classifier-free guidance with the optimised unconditional scale; the first steps
    output zero when *use_zero_init*."""
    import torch

    if i <= zero_steps and use_zero_init:
        return positive * 0.0
    batch = positive.shape[0]
    flat_pos, flat_neg = positive.reshape(batch, -1), negative.reshape(batch, -1)
    alpha = (flat_pos * flat_neg).sum(dim=1, keepdim=True) / ((flat_neg ** 2).sum(dim=1, keepdim=True) + 1e-8)
    alpha = alpha.reshape(batch, 1, 1, 1)
    return negative * alpha + scale * (positive - negative * alpha)


def double_condition(positive, negative, text_only, text_scale, lyric_scale):
    """Guidance from separate text and lyric scales."""
    return (1 - text_scale) * negative + (text_scale - lyric_scale) * text_only + lyric_scale * positive


def make_scheduler(options: SamplerOptions):
    """The vendored reference scheduler for ``options.scheduler``."""
    from .vendor import scheduling_euler, scheduling_heun, scheduling_pingpong

    cls = {"euler": scheduling_euler.FlowMatchEulerDiscreteScheduler,
           "heun": scheduling_heun.FlowMatchHeunDiscreteScheduler,
           "pingpong": scheduling_pingpong.FlowMatchPingPongScheduler}[options.scheduler]
    return cls(num_train_timesteps=1000, shift=options.shift)


def set_schedule(scheduler, options: SamplerOptions, device) -> int:
    """Set *scheduler*'s timesteps from *options*: ``steps`` evenly spaced, or the
    ``oss_steps`` picked from a schedule of ``max(oss_steps)`` steps. Returns the number
    of steps the schedule has."""
    if not options.oss_steps:
        scheduler.set_timesteps(options.steps, device=device)
        return options.steps
    scheduler.set_timesteps(max(options.oss_steps), device=device)
    picked = scheduler.timesteps[[n - 1 for n in options.oss_steps]]
    scheduler.set_timesteps(len(options.oss_steps), device=device,
                            sigmas=(picked / 1000).float().cpu().numpy())
    return len(options.oss_steps)


def sample(velocity_fn, noise, options: SamplerOptions, on_step=None, cancel_check=None,
           generator=None):
    """Run the flow-matching loop from *noise* and return the final latent.

    ``velocity_fn(latent, timestep, branches)`` returns the velocity of each requested
    branch stacked on the batch axis, in the order of *branches*: ``("cond",)`` on
    unguided steps, ``("cond", "null")`` on guided steps, plus ``"text_only"`` between
    them for the double-condition guidance. ``cancel_check()`` returning true raises
    :class:`V1Cancelled` before the next step; ``on_step(done, total)`` is called after
    each step. *generator* feeds the schedulers that add noise."""
    scheduler = make_scheduler(options)
    steps = set_schedule(scheduler, options, noise.device)
    timesteps = scheduler.timesteps
    start, end = guidance_window(steps, options.guidance_interval)
    use_guidance = options.guidance not in (0.0, 1.0)
    double = options.double_condition
    latent = noise
    momentum = 0
    for i, t in enumerate(timesteps):
        if cancel_check is not None and cancel_check():
            raise V1Cancelled()
        if use_guidance and start <= i < end:
            scale = guidance_scale_at(i, start, end, options)
            branches = ("cond", "text_only", "null") if double else ("cond", "null")
            velocity = velocity_fn(latent, t, branches).chunk(len(branches))
            if double:
                guided = double_condition(velocity[0], velocity[2], velocity[1],
                                          options.text_guidance, options.lyric_guidance)
            elif options.guidance_type == "apg":
                guided, momentum = apg(velocity[0], velocity[1], momentum, scale)
            elif options.guidance_type == "cfg":
                guided = cfg(velocity[0], velocity[1], scale)
            else:
                guided = cfg_zero_star(velocity[0], velocity[1], scale, i)
        else:
            guided = velocity_fn(latent, t, ("cond",))
        latent = scheduler.step(model_output=guided, timestep=t, sample=latent, return_dict=False,
                                omega=options.omega, generator=generator)[0].to(noise.dtype)
        if on_step is not None:
            on_step(i + 1, len(timesteps))
    return latent
