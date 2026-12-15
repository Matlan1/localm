# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure parts of the ACE-Step v1 engine: budget, output checks, WAV writing."""

import wave

import numpy as np
import pytest

from localm.media.acestep_v1 import V1BudgetRefused, V1Error, constants, engine

GIB = 1024 ** 3


def test_budget_refusal_names_free_and_needed_vram():
    with pytest.raises(V1BudgetRefused) as e:
        engine.check_budget(3 * GIB, 9 * GIB)
    assert "3.0 GB" in str(e.value) and "9.0 GB" in str(e.value)
    engine.check_budget(9 * GIB, 9 * GIB)


def test_estimate_covers_the_weights_and_the_smallest_decode_call():
    call = constants.MIN_WINDOW + 2 * constants.DCAE_OVERLAP
    assert engine.estimate_bytes(7 * GIB) == (7 * GIB + call * constants.DCAE_BYTES_PER_FRAME
                                              + engine.SAMPLING_ACTIVATIONS_BYTES)


def test_silent_or_non_finite_audio_fails_the_job():
    with pytest.raises(V1Error, match="silent"):
        engine.validate_pcm(np.zeros((100, 2), np.float32))
    bad = np.ones((100, 2), np.float32)
    bad[3, 0] = np.nan
    with pytest.raises(V1Error, match="non-finite"):
        engine.validate_pcm(bad)
    engine.validate_pcm(np.full((100, 2), 0.1, np.float32))


def test_resample_gives_48k_samples_for_the_requested_seconds():
    pytest.importorskip("scipy")
    pcm = np.random.default_rng(0).uniform(-0.5, 0.5, (44100 * 2, 2)).astype(np.float32)
    out = engine.resample_to_output(pcm, 1.5)
    assert out.shape == (72000, 2) and out.dtype == np.float32


def test_write_wav_is_16_bit_stereo_48k_without_a_part_file(tmp_path):
    path = str(tmp_path / "song.wav")
    tone = np.full((4800, 2), 0.25, np.float32)
    engine.write_wav(tone, path)
    with wave.open(path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 2, 48000, 4800)
    assert not (tmp_path / "song.wav.part").exists()


def test_a_failed_write_leaves_neither_file(tmp_path, monkeypatch):
    path = str(tmp_path / "song.wav")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(engine.os, "replace", boom)
    with pytest.raises(OSError):
        engine.write_wav(np.full((10, 2), 0.1, np.float32), path)
    assert list(tmp_path.iterdir()) == []
