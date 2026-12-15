# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiled decode of ACE-Step v1 latents."""

import pytest

from localm.media.acestep_v1 import V1Cancelled, constants, decode

torch = pytest.importorskip("torch")
F = torch.nn.functional

GIB = 1024 ** 3


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def test_window_never_exceeds_the_margin_for_the_measured_per_frame_cost():
    total = 16 * GIB
    for used_gib in (7.7, 8.0, 9.0, 10.0):
        free = total - int(used_gib * GIB)
        window = decode.window_frames(free, total)
        if window > constants.MIN_WINDOW:
            call = window + 2 * constants.DCAE_OVERLAP
            assert int(used_gib * GIB) + call * constants.DCAE_BYTES_PER_FRAME <= constants.VRAM_MARGIN * total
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


def _whole(lat):
    """The decode of *lat* in one unpadded call."""
    scaled = lat.float() / constants.LATENT_SCALE + constants.LATENT_SHIFT
    mel = _Dcae().decoder(scaled)
    mel = (mel * 0.5 + 0.5) * constants.MEL_SCALE + constants.MEL_SHIFT
    return _Voc().decode(mel[0]).squeeze(1).T.numpy()


def test_tiled_equals_whole_when_the_overlap_covers_the_receptive_field():
    for frames in (120, 150, 217):
        lat = _latents(frames)
        tiled = decode.decode(lat, _Dcae(), _Voc(), window=32, overlap=3)
        assert tiled.shape == (frames * 8 * 512, 2)
        assert abs(_whole(lat) - tiled).max() < 1e-5, frames


def test_the_last_window_reads_real_frames_up_to_the_end_of_the_song():
    lat = _latents(150)
    tiled = decode.decode(lat, _Dcae(), _Voc(), window=64, overlap=3)
    assert abs(_whole(lat) - tiled)[-20_000:].max() < 1e-5


def test_too_small_an_overlap_leaves_a_seam():
    lat = _latents(120)
    seam = decode.decode(lat, _Dcae(), _Voc(), window=32, overlap=0)
    assert abs(_whole(lat) - seam).max() > 1e-3


def _shapes(frames, window=64, overlap=3):
    dcae, voc = _Dcae(), _Voc()
    out = decode.decode(_latents(frames), dcae, voc, window=window, overlap=overlap)
    return set(dcae.calls), set(voc.calls), out


def test_every_call_has_the_same_width_whatever_the_song_length():
    expected = ({64 + 2 * 3}, {constants.VOCODER_TILE + 2 * constants.VOCODER_CONTEXT})
    for frames in (150, 217, 300, 1000):
        dcae_widths, voc_widths, _ = _shapes(frames)
        assert (dcae_widths, voc_widths) == expected, frames


def test_a_song_no_longer_than_one_call_decodes_in_one_call_of_its_own_length():
    for frames in (33, 40, 60, 63):
        dcae_widths, voc_widths, out = _shapes(frames)
        assert dcae_widths == {frames} and voc_widths == {frames * 8}, frames
        assert abs(_whole(_latents(frames)) - out).max() < 1e-6


def test_the_output_is_exactly_the_song_length():
    for frames in (33, 65, 150, 217):
        assert _shapes(frames)[2].shape == (frames * 8 * constants.HOP, 2)


@pytest.mark.parametrize("keep,context", [(64, 32), (96, 32), (448, 32), (5, 2)])
def test_call_plan_keeps_every_frame_once_and_never_reads_past_the_song(keep, context):
    width = keep + 2 * context
    for total in range(1, 4 * width):
        plan = decode.call_plan(total, keep, context)
        covered = []
        for start, lo, hi in plan:
            assert 0 <= lo <= hi <= width
            if total > width:
                assert 0 <= start and start + width <= total
            covered.extend(range(start + lo, start + hi))
        assert covered == list(range(total)), total
        if total > width:
            for start, lo, hi in plan:
                assert lo >= context or start == 0
                assert hi + context <= width or start + width == total


def test_long_input_runs_in_multiple_windows():
    dcae = _Dcae()
    decode.decode(_latents(200), dcae, _Voc(), window=64, overlap=3)
    assert len(dcae.calls) == 4


def test_cancel_between_windows_raises():
    state = {"n": 0}

    def cancel():
        state["n"] += 1
        return state["n"] > 2

    with pytest.raises(V1Cancelled):
        decode.decode(_latents(200), _Dcae(), _Voc(), window=32, overlap=3, cancel_check=cancel)
