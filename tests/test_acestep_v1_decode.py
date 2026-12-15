# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiled decode of ACE-Step v1 latents."""

import pytest

from localm.media.acestep_v1 import V1Cancelled, constants, decode

torch = pytest.importorskip("torch")
F = torch.nn.functional

GIB = 1024 ** 3


def test_window_never_exceeds_the_margin_for_the_measured_per_frame_cost():
    total = 16 * GIB
    for used_gib in (7.7, 8.0, 9.0, 10.0):
        free = total - int(used_gib * GIB)
        window = decode.window_frames(free, total)
        if window > constants.MIN_WINDOW:
            assert int(used_gib * GIB) + window * constants.DCAE_BYTES_PER_FRAME <= constants.VRAM_MARGIN * total
    assert decode.window_frames(total - 15 * GIB, total) == constants.MIN_WINDOW


def test_a_roomier_card_gets_a_larger_window():
    small = decode.window_frames(4.6 * GIB, 16 * GIB)
    large = decode.window_frames(12 * GIB, 16 * GIB)
    assert small == constants.MIN_WINDOW and large == constants.MAX_WINDOW


def test_the_window_is_a_multiple_of_the_step_so_sizes_repeat_between_songs():
    sizes = {decode.window_frames(int(free * GIB), 16 * GIB) for free in (4.7, 5.0, 5.2, 5.5, 6.0, 8.0)}
    assert all(w % constants.WINDOW_STEP == 0 for w in sizes) and len(sizes) <= 2


class _Dcae:
    """Conv over time (radius 2) then 8x upsampling in time and frequency."""

    def __init__(self):
        torch.manual_seed(0)
        self.conv = torch.nn.Conv2d(8, 2, (1, 5), padding=(0, 2))
        self.calls = []

    def decoder(self, x):
        self.calls.append(x.shape[-1])
        y = self.conv(x)
        y = y.repeat_interleave(8, dim=-1)
        return F.interpolate(y, size=(128, y.shape[-1]), mode="nearest")


class _Voc:
    def __init__(self):
        self.calls = []

    def decode(self, mel):
        self.calls.append(mel.shape[-1])
        return mel.mean(dim=1, keepdim=True).repeat_interleave(512, dim=-1)


def _latents(frames):
    return torch.randn(1, 8, 16, frames, generator=torch.Generator().manual_seed(3))


def test_tiled_equals_whole_when_the_overlap_covers_the_receptive_field():
    lat = _latents(120)
    whole = decode.decode(lat, _Dcae(), _Voc(), window=10_000, overlap=0)
    tiled = decode.decode(lat, _Dcae(), _Voc(), window=32, overlap=3)
    assert whole.shape == tiled.shape == (120 * 8 * 512, 2)
    assert abs(whole - tiled).max() < 1e-5


def test_too_small_an_overlap_leaves_a_seam():
    lat = _latents(120)
    whole = decode.decode(lat, _Dcae(), _Voc(), window=10_000, overlap=0)
    seam = decode.decode(lat, _Dcae(), _Voc(), window=32, overlap=0)
    assert abs(whole - seam).max() > 1e-3


def test_whole_decode_is_used_when_the_latent_fits_one_window():
    dcae = _Dcae()
    decode.decode(_latents(40), dcae, _Voc(), window=64, overlap=3)
    assert dcae.calls == [40]


def test_long_input_runs_in_multiple_windows_and_vocoder_tiles_are_bounded():
    dcae, voc = _Dcae(), _Voc()
    decode.decode(_latents(200), dcae, voc, window=64, overlap=3)
    assert len(dcae.calls) > 1 and max(dcae.calls) <= 64 + 2 * 3
    assert max(voc.calls) <= constants.VOCODER_TILE + 2 * constants.VOCODER_CONTEXT


def test_cancel_between_windows_raises():
    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 2

    with pytest.raises(V1Cancelled):
        decode.decode(_latents(200), _Dcae(), _Voc(), window=32, overlap=3, cancel_check=cancel)
