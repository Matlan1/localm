# SPDX-License-Identifier: AGPL-3.0-or-later
"""Latent to waveform decode of ACE-Step v1, tiled to a VRAM budget."""

from . import V1Cancelled
from .constants import (DCAE_BYTES_PER_FRAME, HOP, LATENT_SCALE, LATENT_SHIFT, MAX_WINDOW,
                        MEL_PER_FRAME, MEL_SCALE, MEL_SHIFT, MIN_WINDOW, VOCODER_CONTEXT,
                        VOCODER_TILE, VRAM_MARGIN, WINDOW_STEP)


def window_frames(free_bytes: int, total_bytes: int, bytes_per_frame: int = DCAE_BYTES_PER_FRAME,
                  margin: float = VRAM_MARGIN) -> int:
    """Latent window of the autoencoder decode: the largest whose working set keeps the
    card's total use (already-held memory plus the window) within *margin* of
    *total_bytes*, rounded down to a multiple of ``WINDOW_STEP`` and kept between
    ``MIN_WINDOW`` and ``MAX_WINDOW``. The few distinct sizes let the GPU library reuse
    its per-shape tuning from one song to the next."""
    used = total_bytes - free_bytes
    room = int(total_bytes * margin) - used
    fit = (room // bytes_per_frame) // WINDOW_STEP * WINDOW_STEP
    return max(MIN_WINDOW, min(MAX_WINDOW, fit))


def _check(cancel_check):
    if cancel_check is not None and cancel_check():
        raise V1Cancelled()


def _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check):
    import torch

    frames = scaled.shape[-1]
    if frames <= window:
        _check(cancel_check)
        return dcae.decoder(scaled)
    pieces = []
    starts = range(0, frames, window)
    for n, start in enumerate(starts):
        _check(cancel_check)
        a, end = max(0, start - overlap), min(frames, start + window)
        b = min(frames, end + overlap)
        mel = dcae.decoder(scaled[..., a:b])
        left = (start - a) * MEL_PER_FRAME
        pieces.append(mel[..., left:left + (end - start) * MEL_PER_FRAME])
        if on_progress is not None:
            on_progress(n + 1, len(starts))
    return torch.cat(pieces, dim=-1)


def decode(latents, dcae, vocoder, window: int, overlap: int, on_progress=None, cancel_check=None):
    """Decode *latents* (1, 8, 16, frames) to a stereo float32 array (samples, 2) at 44.1 kHz.

    The autoencoder decodes the whole latent when it fits one *window*, else in
    windows that overlap by *overlap* frames on each side; the overlap is trimmed
    from the output, so the result equals the whole decode when *overlap* covers
    the decoder's receptive field. The vocoder runs over tiles of ``VOCODER_TILE``
    mel frames with ``VOCODER_CONTEXT`` frames of context, trimmed. ``cancel_check()``
    returning true raises :class:`V1Cancelled` between windows and tiles."""
    import numpy as np

    scaled = latents.float() / LATENT_SCALE + LATENT_SHIFT
    mels = _dcae_mels(scaled, dcae, window, overlap, on_progress, cancel_check)
    mels = (mels * 0.5 + 0.5) * MEL_SCALE + MEL_SHIFT
    total = mels.shape[-1]
    pieces = []
    for start in range(0, total, VOCODER_TILE):
        _check(cancel_check)
        left = max(0, start - VOCODER_CONTEXT)
        right = min(total, start + VOCODER_TILE + VOCODER_CONTEXT)
        audio = vocoder.decode(mels[0, :, :, left:right]).squeeze(1)
        skip = (start - left) * HOP
        pieces.append(audio[:, skip:skip + VOCODER_TILE * HOP].T.float().cpu().numpy())
    return np.concatenate(pieces)
