# SPDX-License-Identifier: AGPL-3.0-or-later
"""The MP4 the native video backend writes from the runtime's raw frames."""

from __future__ import annotations

import warnings

import pytest

from localm.plugins.builtin.video.backends.native import _write_mp4


@pytest.mark.parametrize("channels, layout", [(1, "mono"), (2, "stereo")])
def test_write_mp4_writes_the_streams_without_a_deprecation(tmp_path, channels, layout):
    av = pytest.importorskip("av")
    pytest.importorskip("PIL")
    width, height, frames, rate = 65, 49, 8, 48000
    samples = rate // 2
    result = {
        "width": width, "height": height, "channel": 3,
        "frames": [bytes([i * 20]) * (width * height * 3) for i in range(frames)],
        "audio": {"sample_rate": rate, "channels": channels,
                  "sample_count": samples,
                  "data": bytes(samples * channels * 4)},
    }
    out = tmp_path / "clip.mp4"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _write_mp4(out, result, 8)

    with av.open(str(out)) as written:
        video = written.streams.video[0].codec_context
        assert (video.name, video.width, video.height, video.pix_fmt) == (
            "h264", 64, 48, "yuv420p")
        audio = written.streams.audio[0].codec_context
        assert (audio.name, audio.layout.name) == ("aac", layout)
    assert b"crf=18.0" in out.read_bytes()
