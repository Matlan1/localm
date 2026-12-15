# SPDX-License-Identifier: AGPL-3.0-or-later
"""Latent to waveform decode of ACE-Step v1, tiled to a VRAM budget.

Every autoencoder call has the same input width and every vocoder call the same input
width, whatever the song length, so the GPU library tunes each convolution shape once."""

from . import V1Cancelled
from .constants import (DCAE_BYTES_PER_FRAME, DCAE_OVERLAP, HOP, LATENT_SCALE, LATENT_SHIFT,
                        MAX_WINDOW, MEL_PER_FRAME, MEL_SCALE, MEL_SHIFT, MIN_WINDOW, PAD_MODE,
                        VOCODER_CONTEXT, VOCODER_TILE, VRAM_MARGIN, WINDOW_STEP)


def window_frames(free_bytes: int, total_bytes: int, bytes_per_frame: int = DCAE_BYTES_PER_FRAME,
                  margin: float = VRAM_MARGIN, overlap: int = DCAE_OVERLAP) -> int:
    """Latent window of the autoencoder decode: the largest whose call (the window plus
    *overlap* frames of context on each side) keeps the card's total use (already-held
    memory plus the call's working set) within *margin* of *total_bytes*, rounded down to
    a multiple of ``WINDOW_STEP`` and kept between ``MIN_WINDOW`` and ``MAX_WINDOW``. The
    few distinct sizes let the GPU library reuse its per-shape tuning from one song to the
    next."""
    used = total_bytes - free_bytes
    room = int(total_bytes * margin) - used
    fit = ((room // bytes_per_frame) - 2 * overlap) // WINDOW_STEP * WINDOW_STEP
    return max(MIN_WINDOW, min(MAX_WINDOW, fit))


def _check(cancel_check):
    if cancel_check is not None and cancel_check():
        raise V1Cancelled()


def _pad_time(x, left, right):
    import torch.nn.functional as F

    if not left and not right:
        return x
    return F.pad(x, (left, right, 0, 0), mode=PAD_MODE)


def call_plan(total: int, keep: int, context: int) -> list:
    """The calls that cover *total* frames, each as ``(start, lo, hi)``: the call reads
    ``keep + 2 * context`` frames from *start* and its output frames ``lo`` to ``hi`` are the
    ones kept, in order. Every call but a last one shifted back to end at *total* has
    *context* frames on both sides, and a call at either end of the song reads real frames
    up to the song's own edge, so the calls never read past it. A *total* shorter than one
    call is a single call from 0 that reads past the end (the caller pads)."""
    width = keep + 2 * context
    if total <= width:
        return [(0, 0, total)]
    plan = []
    for first in range(0, total, keep):
        last = min(first + keep, total)
        start = min(max(0, first - context), total - width)
        plan.append((start, first - start, last - start))
    return plan


def _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check):
    """Mel frames for *scaled* (1, 8, 16, frames): ``ceil(frames / window)`` calls of width
    ``window + 2 * overlap`` laid out by :func:`call_plan`; a latent shorter than one call
    is padded at its end with ``PAD_MODE`` to the call width."""
    import torch

    frames = scaled.shape[-1]
    width = window + 2 * overlap
    plan = call_plan(frames, window, overlap)
    pieces = []
    for n, (start, lo, hi) in enumerate(plan):
        _check(cancel_check)
        part = scaled[..., start:start + width]
        mel = dcae.decoder(_pad_time(part, 0, width - part.shape[-1]))
        pieces.append(mel[..., lo * MEL_PER_FRAME:hi * MEL_PER_FRAME])
        if on_progress is not None:
            on_progress(n + 1, len(plan))
    return torch.cat(pieces, dim=-1)


def decode(latents, dcae, vocoder, window: int, overlap: int, on_progress=None, cancel_check=None):
    """Decode *latents* (1, 8, 16, frames) to a stereo float32 array (samples, 2) at 44.1 kHz.

    The autoencoder decodes in windows of *window* latent frames, each call seeing
    *overlap* frames of context on both sides, and every call has the same width; the
    context is trimmed from the output, so the result equals the whole decode when
    *overlap* covers the decoder's receptive field. The vocoder runs over tiles of
    ``VOCODER_TILE`` mel frames with ``VOCODER_CONTEXT`` frames of context on both sides,
    every call the same width. A song shorter than one call is padded at its end with
    ``PAD_MODE``. ``cancel_check()`` returning true raises :class:`V1Cancelled` between
    windows and tiles."""
    import numpy as np

    scaled = latents.float() / LATENT_SCALE + LATENT_SHIFT
    mels = _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check)
    mels = (mels * 0.5 + 0.5) * MEL_SCALE + MEL_SHIFT
    total = mels.shape[-1]
    width = VOCODER_TILE + 2 * VOCODER_CONTEXT
    pieces = []
    for start, lo, hi in call_plan(total, VOCODER_TILE, VOCODER_CONTEXT):
        _check(cancel_check)
        part = mels[0, :, :, start:start + width]
        audio = vocoder.decode(_pad_time(part, 0, width - part.shape[-1])).squeeze(1)
        pieces.append(audio[:, lo * HOP:hi * HOP].T.float().cpu().numpy())
    return np.concatenate(pieces)
