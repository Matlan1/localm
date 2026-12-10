# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio decoded into short WAV pieces, so a recording of any length is
transcribed one piece at a time. Decoding reads the source as a stream: memory
stays bounded by one piece, whatever the file's size."""

from __future__ import annotations

import importlib.util
import io
import struct
import threading
from pathlib import Path
from typing import Iterator, Optional, Union

SAMPLE_RATE = 16_000
PIECE_SECONDS = 300


class AudioUndecodable(ValueError):
    """The audio could not be decoded. The message says why."""


_load_lock = threading.Lock()
_load_error: Optional[str] = None
_load_tried = False


def can_split() -> bool:
    """Whether PyAV, the decoder ``wav_pieces`` uses, is installed."""
    return importlib.util.find_spec("av") is not None


def decoder_error() -> Optional[str]:
    """None when PyAV imports, else why it does not (for example a missing
    FFmpeg library). The import is tried once per process; a failure is logged
    once at WARNING. Call only when ``can_split`` is True."""
    global _load_error, _load_tried
    with _load_lock:
        if _load_tried:
            return _load_error
        _load_tried = True
        try:
            import av  # noqa: F401
            import av.error  # noqa: F401
        except (ImportError, OSError) as e:
            from localm.debuglog import logger
            _load_error = f"{type(e).__name__}: {e}"
            logger.warning("PyAV is installed but cannot load (%s); audio files "
                           "are not transcribed", _load_error)
        return _load_error


def _wav(pcm: bytes) -> bytes:
    """*pcm* (16-bit mono samples at ``SAMPLE_RATE``) as a WAV file."""
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE,
                                    SAMPLE_RATE * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def wav_pieces(source: Union[Path, bytes], seconds: int = PIECE_SECONDS
               ) -> Iterator[tuple[bytes, float, Optional[float]]]:
    """Decode *source* (a file path or the file's bytes) and yield it as WAV
    pieces of at most *seconds* each: ``(wav bytes, start in seconds, total
    duration in seconds or None when the container does not say)``.

    Requires PyAV (``can_split``). Raises ``AudioUndecodable`` when *source*
    holds no audio stream or cannot be decoded, also after some pieces were
    yielded."""
    import av
    import av.error
    limit = seconds * SAMPLE_RATE * 2
    opened = str(source) if isinstance(source, Path) else io.BytesIO(source)
    try:
        with av.open(opened, mode="r") as container:
            if not container.streams.audio:
                raise AudioUndecodable("the file holds no audio stream")
            stream = container.streams.audio[0]
            total = None
            if stream.duration is not None and stream.time_base is not None:
                total = float(stream.duration * stream.time_base)
            elif container.duration:
                total = container.duration / 1_000_000
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            pcm = bytearray()
            start = 0.0

            def take(frames) -> None:
                for fr in frames:
                    pcm.extend(bytes(fr.planes[0])[:fr.samples * 2])

            for frame in container.decode(stream):
                take(resampler.resample(frame))
                while len(pcm) >= limit:
                    yield _wav(bytes(pcm[:limit])), start, total
                    del pcm[:limit]
                    start += seconds
            take(resampler.resample(None))
            if pcm:
                yield _wav(bytes(pcm)), start, total
    except AudioUndecodable:
        raise
    except (av.error.FFmpegError, ValueError, OSError, EOFError) as e:
        raise AudioUndecodable(f"the audio could not be decoded ({type(e).__name__}: {e})") from e
