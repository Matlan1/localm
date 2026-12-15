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


def _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check):
    """Mel frames for *scaled* (1, 8, 16, frames): ``ceil(frames / window)`` calls of width
    ``window + 2 * overlap``, the ends of the latent padded to fill the first and last call;
    each call's output keeps its middle ``window`` frames."""
    import torch

    frames = scaled.shape[-1]
    count = -(-frames // window)
    padded = _pad_time(scaled, overlap, count * window - frames + overlap)
    keep = window * MEL_PER_FRAME
    pieces = []
    for n in range(count):
        _check(cancel_check)
        mel = dcae.decoder(padded[..., n * window:n * window + window + 2 * overlap])
        left = overlap * MEL_PER_FRAME
        pieces.append(mel[..., left:left + keep])
        if on_progress is not None:
            on_progress(n + 1, count)
    return torch.cat(pieces, dim=-1)[..., :frames * MEL_PER_FRAME]


def decode(latents, dcae, vocoder, window: int, overlap: int, on_progress=None, cancel_check=None):
    """Decode *latents* (1, 8, 16, frames) to a stereo float32 array (samples, 2) at 44.1 kHz.

    The autoencoder decodes in windows of *window* latent frames, each call seeing
    *overlap* frames of context on both sides (the ends of the song padded with
    ``PAD_MODE``), and every call has the same width; the context is trimmed from the
    output, so the result equals the whole decode when *overlap* covers the decoder's
    receptive field. The vocoder runs over tiles of ``VOCODER_TILE`` mel frames with
    ``VOCODER_CONTEXT`` frames of context on both sides, the ends padded the same way and
    every call the same width. ``cancel_check()`` returning true raises
    :class:`V1Cancelled` between windows and tiles."""
    import numpy as np

    scaled = latents.float() / LATENT_SCALE + LATENT_SHIFT
    mels = _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check)
    mels = (mels * 0.5 + 0.5) * MEL_SCALE + MEL_SHIFT
    total = mels.shape[-1]
    count = -(-total // VOCODER_TILE)
    padded = _pad_time(mels, VOCODER_CONTEXT, count * VOCODER_TILE - total + VOCODER_CONTEXT)
    pieces = []
    for n in range(count):
        _check(cancel_check)
        start = n * VOCODER_TILE
        audio = vocoder.decode(padded[0, :, :, start:start + VOCODER_TILE + 2 * VOCODER_CONTEXT]).squeeze(1)
        skip = VOCODER_CONTEXT * HOP
        pieces.append(audio[:, skip:skip + VOCODER_TILE * HOP].T.float().cpu().numpy())
    return np.concatenate(pieces)[:total * HOP]
