# SPDX-License-Identifier: AGPL-3.0-or-later
"""Speech-to-text for the GUI chat: Whisper via faster-whisper (CPU int8).

faster-whisper runs on CPU with int8 quantization and ships as plain wheels, so
no torch is required and it works on the GGUF-only base install. It is
optional:

    pip install "localm[voice]"

The model (config ``voice_stt_model``, default "base") is downloaded from
HuggingFace on FIRST use into localm's OWN data dir (``stt_cache_dir()``), not
the global HuggingFace cache in the user's home profile - that one download is
the only network access; transcription itself is fully local and offline.

That one download is gated by the network policy (netpolicy.network_mode) with
a bypass-ask-respect-off rule:
under ``net_mode=allow`` the first use fetches automatically; under ``ask`` the
fetch needs an explicit one-time authorization (``prefetch_stt_model``); under
``off`` nothing fetches, unless ``net_allow_model_downloads`` exempts an
explicit fetch - off is still the default kill switch. ``net_allow`` and
``net_deny`` bind every fetch (``netpolicy.download_refusal``). The worker enforces
this structurally: it is dispatched with ``local_files_only`` so it CANNOT
download unless the policy decision in this (parent) process said so - and a
cached model always loads with ``local_files_only=True``, so a routine load
never touches the network at all.

Text-to-speech needs no backend at all: the GUI uses Kokoro in the browser
(see the ``tts`` plugin) or the browser's built-in speechSynthesis.

TRANSCRIPTION RUNS IN A SEPARATE PROCESS
----------------------------------------
faster-whisper's native engine (ctranslate2) and the PyAV decoder are C/C++
libraries that, on some inputs and some builds, fault at the C level (an
abort()/access-violation) rather than raising a Python exception. A native
fault cannot be caught by ``try/except``: it terminates the whole interpreter.

So the entire native pipeline (decode -> load -> transcribe) runs in a
dedicated worker process. If it crashes or hangs, only the worker dies; the
server process detects the dead/stuck worker, returns a clean ``VoiceError``,
and respawns the worker for the next request.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import itertools
import os
import queue as _queue
import shutil
import threading
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Callable, Optional, cast

if TYPE_CHECKING:
    from av.container import InputContainer

import multiprocessing as mp

from localm import typedtext

# A transcription exceeding this many seconds is treated as a hung native call:
# the worker is killed and a VoiceError returned. Overridable per install via the
# ``voice_stt_timeout_s`` config key.
_WORKER_TIMEOUT = 120.0

# Fault-injection hook, honoured by the worker only when this environment
# variable is set. Values: "abort" (the default), "exit" (a hard process exit),
# or "hang" (a wedged native call).
_FAULT_ENV = "LOCALM_VOICE_FAULT_FOR_TEST"


class VoiceError(Exception):
    """Transcription failed; the message says why and what to install.

    ``code`` carries the failure CLASS as a stable machine-readable tag (the
    worker's own structured tags - "needs-faster-whisper", "decode",
    "decoder-fault", "empty", "load", "transcribe" - plus the manager-side "spawn", "timeout", "crash",
    "no-speech"), so an HTTP endpoint can pick a status by class instead of
    substring-matching the human message: rewording a message must never flip
    a status code."""

    def __init__(self, message: str, code: str = "") -> None:
        super().__init__(message)
        self.code = code


def stt_available() -> tuple[bool, str]:
    """(available, reason) - lets the GUI grey out the mic button up front
    instead of letting the user record and only then failing.

    Three gates, each with its own honest reason (a blocked prerequisite is
    NEVER silent): the faster-whisper package must be importable, and when the
    configured model is not cached yet the network policy must permit the
    one-time download - automatic only under ``net_mode=allow``; ``ask`` needs
    the explicit download action (``prefetch_stt_model`` via
    POST /api/voice/model/download) and ``off`` blocks absolutely.

    Uses ``find_spec`` (does NOT import the package), so a status check never
    loads the native STT stack into the server process. That stack initialises
    OpenMP, which can abort the whole process on the OMP-runtime collision
    described in the module docstring; it must only ever load in the isolated
    worker. Keeping this import-free (netpolicy/config are stdlib-light; no
    faster-whisper, no huggingface_hub) also keeps the status probe instant."""
    if importlib.util.find_spec("faster_whisper") is None:
        return False, (
            "Speech-to-text needs the faster-whisper package. Install it "
            "with: pip install \"localm[voice]\"  (then restart the server)")
    cached, name = stt_model_cached()
    if cached:
        return True, ""
    from localm.netpolicy import network_mode
    mode = network_mode()
    if mode == "allow":
        return True, ""                          # first use downloads automatically
    return False, _stt_download_blocked_reason(name, mode)


def _stt_download_blocked_reason(name: str, mode: str) -> str:
    from localm.netpolicy import downloads_allowed_when_off
    if mode == "off" and not downloads_allowed_when_off():
        from localm.config import net_off_download_refusal
        return net_off_download_refusal(
            f"the Whisper '{name}' speech model is not downloaded (transcription "
            "itself runs fully offline once it is)")
    return (
        f"The Whisper '{name}' speech model is not downloaded yet, and "
        f"net_mode={mode} does not download automatically. Use the one-time "
        "download action (or set net_mode=allow); transcription itself runs "
        "fully offline afterwards.")


def stt_cache_dir():
    """Where localm keeps the Whisper STT model: inside the data dir (rule 4).

    THE single source of truth for the model's location, used by BOTH the
    ``stt_model_cached`` probe below and the worker's actual download
    (``WhisperModel(download_root=...)``). One function, so the probe cannot drift
    from where the bytes really land - a disagreement would show as a consent prompt
    for a model that is already there, or vice versa.

    Left to itself, faster-whisper downloads into the GLOBAL HuggingFace hub cache
    (``~/.cache/huggingface/hub``, i.e. the user's home profile - up to ~1.5 GB for the
    larger models). The user consents to the DOWNLOAD; they never consented to that
    LOCATION. faster-whisper passes ``download_root`` straight through as
    huggingface_hub's ``cache_dir``, so the on-disk layout is the standard
    ``models--<org>--<repo>/snapshots/<rev>/`` either way - only the root moves."""
    from localm.config import cache_dir
    return cache_dir() / "whisper"


def _stt_repo_for(name: str) -> str:
    """The HuggingFace repo a ``voice_stt_model`` value maps to. ONE helper
    shared by the ``stt_model_cached`` probe and ``prefetch_stt_model``'s
    download, so the two cannot drift: the prefetch fetches exactly the repo
    the probe checks, and a successful prefetch therefore always flips the
    probe to cached (the same one-source-of-truth argument as ``stt_cache_dir``).

    Standard faster-whisper repos follow the Systran/faster-whisper-<name>
    convention - exact for every value the ``voice_stt_model`` SELECT can hold
    (tiny/base/small/medium; the settings schema validates SELECT values against
    their options) - and an explicit "<org>/<repo>" id is used as-is. A few
    exotic aliases (distil-*/turbo), reachable only by hand-editing config.json
    past the schema, map elsewhere upstream and would show as not-cached here;
    the worker stays the source of truth for whether the model actually loads."""
    return name if "/" in name else f"Systran/faster-whisper-{name}"


# Whisper repository -> (commit, sha256 of model.bin). A model of one of these
# repositories is fetched at that commit and its model.bin must hash to that
# digest, else the fetched files are deleted and the load fails.
_STT_PINS: dict[str, tuple[str, str]] = {
    "Systran/faster-whisper-tiny": (
        "d90ca5fe260221311c53c58e660288d3deb8d356",
        "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    "Systran/faster-whisper-base": (
        "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
    "Systran/faster-whisper-small": (
        "536b0662742c02347bc0e980a01041f333bce120",
        "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    "Systran/faster-whisper-medium": (
        "08e178d48790749d25932bbc082711ddcfdfbc4f",
        "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
}

_STT_HUB_ENDPOINT = "https://huggingface.co"


def _stt_pin(name: str) -> Optional[tuple[str, str]]:
    """``(commit, model.bin sha256)`` pinned for the Whisper model *name*, or
    None for a model that is not one of the pinned repositories."""
    return _STT_PINS.get(_stt_repo_for(name))


def _stt_repo_cache_dir(repo: str, cache_root) -> Path:
    return Path(cache_root) / ("models--" + repo.replace("/", "--"))


def _stt_revision(name: str, cache_root, local_files_only: bool) -> Optional[str]:
    """The commit a load of the Whisper model *name* is made at. A download is
    made at the pinned commit. A load from the cache is made at it when the
    pinned snapshot is there, and otherwise at whatever the cache's own default
    reference names (None): a cache filled before the pin existed holds a
    snapshot under another commit, which must keep loading offline."""
    pin = _stt_pin(name)
    if pin is None:
        return None
    if not local_files_only:
        return pin[0]
    snapshot = _stt_repo_cache_dir(_stt_repo_for(name), cache_root) / "snapshots" / pin[0]
    return pin[0] if (snapshot / "model.bin").is_file() else None


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verify_pinned_model(name: str, cache_root) -> Optional[str]:
    """Check the pinned snapshot of the Whisper model *name* in *cache_root*:
    None when its model.bin hashes to the pinned digest (or *name* is not
    pinned), else the reason it does not. A snapshot that fails is removed with
    the rest of the repository's cache, so the next fetch starts clean."""
    pin = _stt_pin(name)
    if pin is None:
        return None
    repo = _stt_repo_for(name)
    repo_dir = _stt_repo_cache_dir(repo, cache_root)
    model_bin = repo_dir / "snapshots" / pin[0] / "model.bin"
    if not model_bin.is_file():
        return (f"Whisper model '{name}' was downloaded but its model.bin file "
                "is missing. Start the download again.")
    actual = _sha256_of(model_bin)
    if actual == pin[1]:
        return None
    leftover = _discard_snapshot(repo_dir, pin[0])
    outcome = ("the downloaded files were deleted." if not leftover else
               "they could not all be deleted (in use?): " + ", ".join(leftover))
    return (f"Whisper model '{name}' failed its integrity check (sha256 {actual[:16]}..., "
            f"expected {pin[1][:16]}...); {outcome}")


def _remove_shared_store_entry(blob: Path, cache_root: Path) -> list[str]:
    """Delete *blob* when it is an entry of the hub's cache-wide shared blob
    store (``<cache_root>/blobs/<2 hex>/<hash>``, the store huggingface_hub 1.x
    links each repository's blob to), together with its reference manifest and
    lock file. A file that is not a store entry is left alone. Returns what could
    not be deleted."""
    store = cache_root / "blobs"
    try:
        real = blob.resolve()
        in_store = ((store / ".huggingface-shared-blobs").is_file()
                    and real.is_file() and real.parent.parent == store.resolve())
    except OSError:
        return [str(blob)]
    if not in_store:
        return []
    leftover = []
    for path in (real, real.with_name(real.name + ".refs"), real.with_name(real.name + ".lock")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            leftover.append(str(path))
    return leftover


def _discard_snapshot(repo_dir: Path, commit: str) -> list[str]:
    """Delete the snapshot *commit* of the hub cache folder *repo_dir*, and the
    file it holds model.bin in, which is an entry of the cache's shared blob store
    when the hub linked it there. The whole folder goes when no other snapshot is
    in it; otherwise the other snapshots stay and the folder's default reference
    is pointed at the newest of them when it named *commit*. Returns what could
    not be deleted."""
    snapshots = repo_dir / "snapshots"
    others = sorted((d for d in snapshots.iterdir() if d.is_dir() and d.name != commit),
                    key=lambda d: d.stat().st_mtime) if snapshots.is_dir() else []
    target = snapshots / commit
    blob = (target / "model.bin").resolve()
    if not others:
        shutil.rmtree(repo_dir, ignore_errors=True)
        leftover = [str(repo_dir)] if repo_dir.exists() else []
        return leftover + _remove_shared_store_entry(blob, repo_dir.parent)
    shutil.rmtree(target, ignore_errors=True)
    leftover = [str(target)] if target.exists() else []
    if blob.is_file() and repo_dir.resolve() in blob.parents:
        try:
            blob.unlink()
        except OSError:
            leftover.append(str(blob))
    else:
        leftover += _remove_shared_store_entry(blob, repo_dir.parent)
    ref = repo_dir / "refs" / "main"
    try:
        if ref.is_file() and ref.read_text(encoding="utf-8").strip() == commit:
            ref.write_text(others[-1].name, encoding="utf-8")
    except OSError:
        leftover.append(str(ref))
    return leftover


def _stt_no_model_bin_reason(name: str, repo: str) -> str:
    """What to tell the user when a fetch of the Whisper model *name* (from
    *repo*) left no model.bin in the cache."""
    if _stt_pin(name) is not None:
        return (f"Whisper model '{name}' was downloaded but its model.bin file "
                "is missing. Start the download again.")
    return (f"Whisper model '{name}' was downloaded from {repo} but has no model.bin "
            "file. Start the download again; if this repeats, the repository is "
            "not a faster-whisper (CTranslate2) model and voice_stt_model needs "
            "another value.")


def stt_model_cached() -> tuple[bool, str]:
    """(cached, model_name) - is the configured Whisper model already in localm's
    own model cache (``stt_cache_dir()``)? First use otherwise downloads it; the GUI
    asks for consent before triggering that one network access.

    Resolved WITHOUT importing huggingface_hub (or faster-whisper): we read the
    documented hub-cache layout directly. The earlier version imported
    ``huggingface_hub`` here, whose heavy transitive import chain (requests,
    fsspec, filelock, tqdm, ...) could take tens of seconds on a cold start and,
    because this runs inside the ``async def`` /api/voice/status handler, froze
    the event loop and stalled the whole first /api/* batch (R24). A direct path
    probe keeps it genuinely instant, matching ``stt_available``."""
    from localm.config import load_config
    name = str(load_config().get("voice_stt_model", "base"))
    return stt_model_cached_as(name), name


def stt_model_cached_as(name: str) -> bool:
    """Is the Whisper model *name* in localm's own model cache? The probe behind
    ``stt_model_cached``, for a caller that has already resolved the model name
    and must keep asking about that same model."""
    if Path(name).expanduser().is_dir():
        return True                             # local model directory
    repo = _stt_repo_for(name)
    # Hub cache layout: <cache>/models--<org>--<repo>/snapshots/<rev>/model.bin.
    # The snapshot entry may be a symlink or a real file; glob matches both.
    try:
        snaps = _stt_repo_cache_dir(repo, stt_cache_dir()) / "snapshots"
        return bool(snaps.is_dir() and any(snaps.glob("*/model.bin")))
    except Exception:
        return False


# Name of the background thread the voice plugin's on_install hook runs
# prefetch_stt_model on, so a caller can find and join that exact thread.
PREFETCH_THREAD_NAME = "localm-voice-prefetch"

# The file set the explicit prefetch pulls, matching faster_whisper's own
# download_model. The worker's lazy download under net_mode=allow still fetches
# anything else it needs.
_STT_ALLOW_PATTERNS = ("config.json", "preprocessor_config.json", "model.bin",
                       "tokenizer.json", "vocabulary.*")


def _no_bar_class() -> type:
    """A huggingface_hub ``tqdm_class`` that draws nothing."""
    from huggingface_hub.utils.tqdm import tqdm as hf_tqdm

    class _NoBar(hf_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

    return _NoBar


def prefetch_stt_model(allow_download: Optional[bool] = None,
                       name: Optional[str] = None,
                       tqdm_class: Optional[type] = None) -> tuple[bool, str]:
    """Fetch the Whisper model *name* (default: the configured one, read once at
    the start) into localm's own cache, gated by the network policy. Returns
    ``(ok, reason)``: ok True when the model is present afterwards (already
    cached counts), reason says why when it is not.

    *tqdm_class* is the class huggingface_hub reports the download's progress
    to; the default draws nothing, so huggingface_hub's own progress bars never
    show.

    The policy rule is bypass-ask-respect-off, with the same parameter shape as
    the embedder's ``_download_known``:

    * ``allow_download=None`` follows net_mode - automatic fetch only under
      "allow";
    * ``allow_download=True`` is an EXPLICIT, ONE-CALL authorization that
      bypasses net_mode="ask". The caller has collected the user's consent (the
      GUI's download action, gated on config:write, or installing the voice
      plugin - itself an explicit user action);
    * net_mode="off" refuses, even with ``allow_download=True``, UNLESS
      ``netpolicy.downloads_allowed_when_off()`` says the owner exempted
      explicit downloads (settings_schema.py's ``net_allow_model_downloads``,
      admin_only, default False - so off is still the default kill switch).

    The authorization is nothing but this function argument - not a config key,
    not module state, not an env var - so a one-time grant dies with this call
    and cannot persist into any other net_mode-gated path.

    Downloads via huggingface_hub directly rather than through the STT worker,
    so it needs no native code and works at plugin-install time BEFORE the
    faster-whisper pip extra is installed, and never holds the worker lock for
    the length of a download. The repo and cache root come from the same helpers
    the cached-probe reads (``_stt_repo_for`` / ``stt_cache_dir``), so a
    successful prefetch flips ``stt_model_cached_as(name)`` to True. Every check
    after the start is made for that same *name*: a change of
    ``voice_stt_model`` while the download runs does not change which model this
    call fetches or verifies.

    NOT import-free (huggingface_hub is a heavy import): call from a job or a
    background thread, never from an async status handler."""
    from localm.debuglog import logger
    if name is None:
        cached, name = stt_model_cached()
    else:
        cached = stt_model_cached_as(name)
    if cached:
        return True, ""
    from localm.netpolicy import (automatic_download_allowed, download_refusal,
                                  downloads_allowed_when_off, network_mode)
    if allow_download is None:
        allow_download = automatic_download_allowed()
    if not allow_download:
        # Expected states (an unset policy, an offline box), not defects: INFO.
        reason = _stt_download_blocked_reason(name, network_mode())
        logger.info(reason)
        return False, reason
    if network_mode() == "off" and not downloads_allowed_when_off():
        reason = _stt_download_blocked_reason(name, "off")
        logger.info(reason)
        return False, reason
    refusal = download_refusal(_STT_HUB_ENDPOINT)
    if refusal:
        reason = f"The Whisper '{name}' speech model was not downloaded: {refusal}"
        logger.info(reason)
        return False, reason
    repo = _stt_repo_for(name)
    root = stt_cache_dir()
    try:
        from huggingface_hub import snapshot_download

        from localm.model_source_credentials import get_hf_token
        from localm.wayout.hub import use_ways
        use_ways()
        root.mkdir(parents=True, exist_ok=True)
        logger.info("downloading Whisper STT model %s (one-time)...", repo)
        pin = _stt_pin(name)
        at_pin: dict[str, Any] = {"revision": pin[0]} if pin else {}
        snapshot_download(repo, cache_dir=str(root),
                          allow_patterns=list(_STT_ALLOW_PATTERNS),
                          endpoint=_STT_HUB_ENDPOINT, token=get_hf_token(),
                          tqdm_class=tqdm_class or _no_bar_class(), **at_pin)
    except Exception as e:
        reason = f"Whisper model '{name}' download failed ({e})"
        logger.warning(reason)
        return False, reason
    # Verify the fetch produced a loadable snapshot: a repo that is not a
    # faster-whisper (CTranslate2) conversion has no model.bin, and
    # snapshot_download still succeeds.
    if not stt_model_cached_as(name):
        reason = _stt_no_model_bin_reason(name, repo)
        logger.warning(reason)
        return False, reason
    integrity = _verify_pinned_model(name, root)
    if integrity is not None:
        logger.warning(integrity)
        return False, integrity
    logger.info("Whisper STT model '%s' is cached; transcription now runs "
                "fully offline.", name)
    return True, ""


# --------------------------------------------------------------------------- #
# Worker side - everything below runs in the isolated child process.
# --------------------------------------------------------------------------- #

def _silence_native_crash_dialogs() -> None:
    """Windows: stop a native fault in this worker from popping a Windows Error
    Reporting dialog. Without this, a real ctranslate2/PyAV access-violation
    could block on a "program stopped working" dialog instead of dying fast; we
    want the worker to terminate immediately so the parent detects it and
    recovers. No-op off Windows."""
    if os.name != "nt":
        return
    try:
        import ctypes
        # SEM_FAILCRITICALERRORS(0x1) | SEM_NOGPFAULTERRORBOX(0x2)
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _fetch_pinned(name: str, cache_root, revision: str) -> str:
    """Download the Whisper model *name* at *revision* with faster-whisper's own
    file selection and return the snapshot directory."""
    from faster_whisper.utils import download_model
    return download_model(name, cache_dir=str(cache_root), revision=revision)


def _load_whisper(model_cls: Callable[..., Any], name: str, download_root, local_files_only: bool,
                  fetch: Callable[[str, Any, str], str] = _fetch_pinned) -> Any:
    """Construct the Whisper model *name* with *model_cls* (faster-whisper's
    WhisperModel). A pinned model that has to be downloaded is fetched at its
    pinned commit and its model.bin is checked before it is loaded; a failed
    check raises. A cached model loads offline, from the pinned snapshot when it
    is there (its model.bin is checked first and a failed check raises) and from
    the cache's default snapshot otherwise (not checked: no digest is known for
    it)."""
    revision = _stt_revision(name, download_root, local_files_only)
    if revision is not None and not local_files_only:
        path = fetch(name, download_root, revision)
        integrity = _verify_pinned_model(name, download_root)
        if integrity is not None:
            raise RuntimeError(integrity)
        return model_cls(path, device="cpu", compute_type="int8")
    if revision is not None:
        integrity = _verify_pinned_model(name, download_root)
        if integrity is not None:
            raise RuntimeError(integrity)
    extra = {"revision": revision} if revision else {}
    return model_cls(name, device="cpu", compute_type="int8",
                     download_root=download_root, local_files_only=local_files_only, **extra)


def _is_media_error(exc: BaseException) -> bool:
    """True when ``exc`` means the recording itself could not be decoded.

    Media errors are PyAV's ``FFmpegError`` family (e.g. ``InvalidDataError``)
    and the ``OSError`` / ``ValueError`` / ``EOFError`` a truncated or odd
    stream raises. Anything else (``TypeError``, ``AttributeError``,
    ``ImportError`` ...) is a fault in the decoder library or its call."""
    try:
        from av.error import FFmpegError
        if isinstance(exc, FFmpegError):
            return True
    except Exception:                            # av missing: fall through to builtins
        pass
    return isinstance(exc, (OSError, ValueError, EOFError))


def _ignore_invalid_frames(frames):
    """Yield *frames*, skipping any frame PyAV reports as invalid data."""
    from av.error import InvalidDataError
    iterator = iter(frames)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            return
        except InvalidDataError:
            continue


def _open_container(source: str | Path | IO[bytes]) -> InputContainer:
    """Open *source* for reading with PyAV. Metadata that is not valid text is
    ignored rather than raised, on the PyAV versions that have the
    ``metadata_errors`` option; newer versions dropped it and need no option."""
    import av
    ignore_metadata_errors: dict[str, Any] = {"metadata_errors": "ignore"}
    try:
        return cast(
            "InputContainer", av.open(source, mode="r", **ignore_metadata_errors))
    except TypeError as e:
        if "metadata_errors" not in str(e):
            raise
        return av.open(source, mode="r")


def decode_audio(source: str | Path | IO[bytes], sampling_rate: int = 16000):
    """Decode an audio file or binary file object to mono float32 samples in
    [-1, 1] at *sampling_rate* Hz, using PyAV.

    Accepts anything PyAV can read. Raises PyAV's ``FFmpegError`` family for a
    recording that cannot be decoded and ``ValueError`` for one with no audio
    stream. Works with every PyAV version localm allows."""
    import gc

    import numpy as np
    from av.audio.resampler import AudioResampler

    resampler = AudioResampler(
        format="s16", layout="mono", rate=sampling_rate)
    pieces = []
    with _open_container(source) as container:
        if not container.streams.audio:
            raise ValueError("the recording has no audio stream")
        frames = _ignore_invalid_frames(container.decode(audio=0))
        for frame in itertools.chain(frames, [None]):
            for resampled in resampler.resample(frame):
                pieces.append(resampled.to_ndarray().reshape(-1))
    del resampler
    gc.collect()
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(pieces).astype(np.float32) / 32768.0


_SELF_TEST_SAMPLES = 4000


def _self_test_child() -> int:
    """Body of the child process behind ``decode_self_test``: decode a short
    generated WAV with ``decode_audio``, print ``ok`` or the failure, and return
    the process exit status."""
    import io
    import math
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 10)))
                               for i in range(_SELF_TEST_SAMPLES)))
    try:
        audio = decode_audio(io.BytesIO(buf.getvalue()))
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
        return 1
    if len(audio) != _SELF_TEST_SAMPLES:
        print(f"decoded {len(audio)} samples, expected {_SELF_TEST_SAMPLES}")
        return 1
    print("ok")
    return 0


def decode_self_test(timeout: float = 60.0) -> tuple[str, str]:
    """Decode a short generated recording with the installed PyAV, in a child
    process so a native fault cannot take the caller down.

    Returns ``(state, detail)``: ``("absent", ...)`` when the voice extra is not
    installed, ``("ok", "PyAV x, faster-whisper y")`` when decoding works,
    ``("timeout", reason)`` when the child did not finish in ``timeout`` seconds
    (decoding was not proven broken, only not proven to work), or
    ``("fail", reason)`` naming the exception or the child's exit code."""
    import importlib.metadata as md
    import subprocess

    if (importlib.util.find_spec("av") is None
            or importlib.util.find_spec("faster_whisper") is None):
        return "absent", "the voice extra (faster-whisper, PyAV) is not installed"
    from localm import selfcmd
    from localm._mp_spawn import describe_exit_code, interpreter_for_localm_children
    code = "import sys; from localm.voice import _self_test_child; sys.exit(_self_test_child())"
    try:
        proc = subprocess.run(selfcmd.code_argv(code, python=interpreter_for_localm_children()),
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", f"decoding a short recording did not finish within {timeout:g}s"
    except OSError as e:
        return "fail", f"could not start the decoder check: {e}"
    out = (proc.stdout or "").strip().splitlines()
    last = out[-1] if out else ""
    if proc.returncode == 0 and last == "ok":
        return "ok", (f"PyAV {md.version('av')}, "
                      f"faster-whisper {md.version('faster-whisper')}")
    if proc.returncode in (0, 1) and last:
        return "fail", last
    return "fail", f"the decoder check exited with {describe_exit_code(proc.returncode)}"


def _decode_or_error(data: bytes, decode_audio):
    """Decode ``data`` with ``decode_audio``; return ``(audio, None)`` or
    ``(None, (tag, detail))`` where tag is "decode" for a bad recording and
    "decoder-fault" for a decoder library/runtime error."""
    import io
    try:
        return decode_audio(io.BytesIO(data)), None
    except Exception as e:
        tag = "decode" if _is_media_error(e) else "decoder-fault"
        return None, (tag, f"{type(e).__name__}: {e}")


def _simulate_fault(mode: str) -> None:
    """Test-only: reproduce a genuine uncatchable native fault on demand.

    Used solely by the crash-containment test (gated behind ``_FAULT_ENV``,
    never set in production) to prove a real native fault in the STT worker is
    contained instead of taking the server down."""
    if mode == "hang":
        while True:                              # a wedged native call
            time.sleep(3600)
    if mode == "exit":
        os._exit(134)                            # vanish with no Python traceback
    # default ("abort"): an uncatchable native abort, the same shape as a
    # ctranslate2 std::terminate. The process dies; no Python except intercepts it.
    os.abort()


def _unknown_language(language) -> str:
    """The refusal sentence for a language code Whisper does not know, or "" when
    the code is acceptable (or empty, or the code list cannot be read)."""
    if not language:
        return ""
    try:
        from faster_whisper.tokenizer import _LANGUAGE_CODES
    except ImportError:
        return ""
    if language in _LANGUAGE_CODES:
        return ""
    return (f"'{language}' is not a language Whisper supports "
            "(use an ISO 639-1 code such as 'en', or omit it to detect it).")


def _transcribe_detailed(model, audio, language, opts) -> tuple[str, dict]:
    """Transcribe ``audio`` and return ``(text, detail)`` where ``detail`` is a
    plain dict of language, duration and per-segment rows (with word rows when
    ``opts["word_timestamps"]``). ``opts`` keys: prompt, temperature,
    word_timestamps; absent keys keep faster-whisper's defaults, and a
    temperature of 0 keeps its default 0-to-1 fallback schedule (a positive value
    fixes the temperature)."""
    kwargs = {"language": language,
              "word_timestamps": bool(opts.get("word_timestamps"))}
    if opts.get("prompt"):
        kwargs["initial_prompt"] = opts["prompt"]
    if opts.get("temperature"):
        kwargs["temperature"] = float(opts["temperature"])
    segments, info = model.transcribe(audio, **kwargs)
    rows = []
    for seg in segments:
        rows.append({
            "id": len(rows), "seek": seg.seek,
            "start": round(float(seg.start), 3), "end": round(float(seg.end), 3),
            "text": seg.text.strip(), "tokens": list(seg.tokens),
            "temperature": (0.0 if seg.temperature is None
                            else float(seg.temperature)),
            "avg_logprob": float(seg.avg_logprob),
            "compression_ratio": float(seg.compression_ratio),
            "no_speech_prob": float(seg.no_speech_prob),
            "words": [{"word": w.word, "start": round(float(w.start), 3),
                       "end": round(float(w.end), 3),
                       "probability": float(w.probability)}
                      for w in (seg.words or [])],
        })
    text = " ".join(r["text"] for r in rows).strip()
    return text, {"language": info.language,
                  "duration": len(audio) / 16000.0, "segments": rows}


def _worker_main(req_q, resp_q, crash_trace_path=None) -> None:
    """Long-lived child: decode + load + transcribe, one request at a time.

    Returns a structured envelope on the response queue so we never depend on
    pickling native exception objects across the process boundary:
        ("ok", text)            - success
        ("error", tag, detail)  - a clean, expected failure (tags below)
    A native crash/hang produces NO envelope; the parent detects the dead/stuck
    worker instead."""
    # faster-whisper pulls in two OpenMP runtimes (ctranslate2 -> Intel
    # libiomp5md, onnxruntime -> LLVM libomp140), and both initialising in one
    # process makes OpenMP abort(). KMP_DUPLICATE_LIB_OK lets the second load.
    # Set before any faster-whisper import so OpenMP reads it at init.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    _silence_native_crash_dialogs()

    from localm._mp_spawn import (ignore_interrupt_signals,
                                   install_parent_death_watchdog)
    from localm.debuglog import arm_child_crash_trace, attach_child_logging, logger
    attach_child_logging()
    arm_child_crash_trace(crash_trace_path, "speech-to-text worker")
    from localm._mp_spawn import prepare_localm_process
    prepare_localm_process("voice worker")
    install_parent_death_watchdog()   # die with the parent even on a hard kill
                                       # (End Task / force-close); daemon=True is
                                       # atexit-gated and does not cover that, so
                                       # else this STT worker outlives the server
                                       # holding its model in VRAM.
    ignore_interrupt_signals()        # a console Ctrl+C reaches every process on
                                       # the console; the parent alone decides when
                                       # this worker stops.

    model = None
    model_name = None
    while True:
        msg = req_q.get()
        if msg is None:                          # shutdown sentinel
            return
        data, name, language, download_root, local_files_only, *rest = msg
        opts = rest[0] if rest else None

        fault = os.environ.get(_FAULT_ENV)
        if fault:
            _simulate_fault(fault)               # test-only; never returns clean

        try:
            from faster_whisper import WhisperModel
        except Exception as e:                   # native lib missing / failed to load
            resp_q.put(("error", "needs-faster-whisper", str(e)))
            continue

        if opts is not None:
            bad = _unknown_language(language)
            if bad:
                resp_q.put(("error", "bad-request", bad))
                continue

        audio, err = _decode_or_error(data, decode_audio)
        if err is not None:
            resp_q.put(("error", err[0], err[1]))
            continue
        if audio is None or len(audio) == 0:
            resp_q.put(("error", "empty", ""))
            continue

        try:
            if model is None or model_name != name:
                # download_root keeps the model inside localm's data dir rather
                # than the global HF cache. Both it and local_files_only are
                # resolved by the parent and sent with the request, so the child
                # cannot download past the parent's network-policy decision.
                model = _load_whisper(WhisperModel, name, download_root, local_files_only)
                model_name = name
                logger.info("whisper model ready: %s", name)
        except Exception as e:
            model = None
            resp_q.put(("error", "load", str(e)))
            continue

        try:
            if opts is None:
                segments, _info = model.transcribe(audio, language=language)
                text = " ".join(s.text.strip() for s in segments).strip()
                detail = None
            else:
                text, detail = _transcribe_detailed(model, audio, language, opts)
        except Exception as e:
            resp_q.put(("error", "transcribe", str(e)))
            continue

        resp_q.put(("ok", text) if detail is None else ("ok", text, detail))


# --------------------------------------------------------------------------- #
# Parent side - worker lifecycle + dispatch.
# --------------------------------------------------------------------------- #

_mgr_lock = threading.Lock()
_proc: Optional[mp.process.BaseProcess] = None
_req_q = None
_resp_q = None
_crash_trace_path = None


def _spawn_worker() -> None:
    """Start a fresh worker. Caller holds ``_mgr_lock``."""
    global _proc, _req_q, _resp_q, _crash_trace_path
    from localm._mp_spawn import ensure_spawn_uses_venv_python
    from localm.bugreport.coredump import worker_crash_trace_path
    ensure_spawn_uses_venv_python()   # a renamed launcher would spawn WinError 2
    ctx = mp.get_context("spawn")               # explicit: identical on every OS
    _req_q = ctx.Queue()
    _resp_q = ctx.Queue()
    _crash_trace_path = worker_crash_trace_path("stt-worker")
    _proc = ctx.Process(
        target=_worker_main, args=(_req_q, _resp_q, _crash_trace_path),
        name="localm-stt-worker", daemon=True)
    _proc.start()


def _kill_worker() -> None:
    """Terminate the worker and drop its queues. Caller holds ``_mgr_lock``."""
    global _proc, _req_q, _resp_q, _crash_trace_path
    p = _proc
    if p is not None:
        from localm.bugreport.coredump import log_worker_crash
        from localm.debuglog import take_child_crash_trace
        log_worker_crash("speech-to-text worker", p)
        try:
            p.terminate()
        except Exception:
            pass
        try:
            p.join(timeout=5)
        except Exception:
            pass
        take_child_crash_trace(_crash_trace_path, "speech-to-text worker")
        _crash_trace_path = None
    for q in (_req_q, _resp_q):
        if q is not None:
            try:
                q.close()
                q.cancel_join_thread()           # do not let a feeder thread block exit
            except Exception:
                pass
    _proc = None
    _req_q = None
    _resp_q = None


def _ensure_worker() -> None:
    """Spawn the worker if it is absent or has died. Caller holds ``_mgr_lock``."""
    if _proc is None or not _proc.is_alive():
        if _proc is not None:                    # reap a dead handle + its queues
            _kill_worker()
        _spawn_worker()


def _run_in_worker(data: bytes, name: str, language, timeout: float, *,
                   local_files_only: bool = True,
                   blocked_reason: Optional[str] = None) -> str:
    """Transcribe ``data`` in the isolated worker and return the text.

    Same contract as ``_run_in_worker_detailed``, and additionally raises
    ``VoiceError`` (code "no-speech") when the recording transcribes to nothing."""
    text, _detail = _run_in_worker_detailed(
        data, name, language, timeout,
        local_files_only=local_files_only, blocked_reason=blocked_reason)
    if not text:
        raise VoiceError("No speech detected in the recording", code="no-speech")
    return text


def _run_in_worker_detailed(data: bytes, name: str, language, timeout: float, *,
                            opts: Optional[dict] = None,
                            local_files_only: bool = True,
                            blocked_reason: Optional[str] = None,
                            ) -> tuple[str, Optional[dict]]:
    """Send one transcription to the isolated worker and wait for its result.

    Returns ``(text, detail)``; ``detail`` is None unless ``opts`` was given, in
    which case it is the segment/word dict ``_transcribe_detailed`` builds, and
    ``opts`` may carry prompt, temperature and word_timestamps. ``text`` is empty
    for a recording with no speech.

    ``local_files_only`` is the caller's network-policy decision (default True:
    never download unless something explicitly said so - the fail-safe
    direction). ``blocked_reason`` carries the policy explanation to attach
    when a download WOULD have been needed: the worker's offline load then
    fails, and that failure is reported as the policy block it really is
    (code "download-blocked"), not as a mysterious load error.

    Raises ``VoiceError`` for every failure mode - a clean worker error, a
    native crash (worker died), or a hang (timeout) - and always leaves a
    healthy worker (or no worker) behind for the next call."""
    with _mgr_lock:
        try:
            _ensure_worker()                     # spawn failures must not escape raw
        except Exception as e:
            _kill_worker()
            raise VoiceError(f"Could not start the speech-to-text worker: {e}",
                             code="spawn") from e
        proc, req_q, resp_q = _proc, _req_q, _resp_q
        try:
            request = (data, name, language, str(stt_cache_dir()),
                       bool(local_files_only))
            req_q.put(request if opts is None else request + (opts,))
        except Exception as e:
            _kill_worker()
            raise VoiceError(f"Could not dispatch transcription to the STT worker: {e}",
                             code="spawn") from e

        deadline = time.monotonic() + timeout
        result = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_worker()                   # kill the hung worker
                raise VoiceError(
                    "Transcription timed out: the speech-to-text engine stopped "
                    "responding and was restarted. The server stayed up - please "
                    "try again, or use a smaller model (localm config "
                    "voice_stt_model tiny).", code="timeout")
            try:
                result = resp_q.get(timeout=min(0.5, remaining))
                break
            except _queue.Empty as exc:
                if not proc.is_alive():          # native crash: worker vanished
                    code = proc.exitcode
                    _kill_worker()
                    raise VoiceError(
                        f"The speech-to-text engine crashed (worker exit {code}) "
                        "on this recording. The server stayed up and STT was "
                        "restarted - please try again.", code="crash") from exc
                continue

    kind = result[0]
    if kind == "ok":
        typedtext.hand_fields(result[1], handed=True)
        return result[1], (result[2] if len(result) > 2 else None)

    tag = result[1]
    detail = result[2] if len(result) > 2 else ""
    if tag == "bad-request":
        raise VoiceError(detail, code=tag)
    if tag == "needs-faster-whisper":
        raise VoiceError(
            "Speech-to-text needs the faster-whisper package. Install it with: "
            f"pip install \"localm[voice]\"  (worker import failed: {detail})",
            code=tag)
    if tag == "decode":
        raise VoiceError(
            f"Could not decode the recording (corrupt or unsupported audio): {detail}",
            code=tag)
    if tag == "decoder-fault":
        raise VoiceError(
            "The audio decoder failed with a library error, not a problem with "
            f"the recording (check the installed PyAV / faster-whisper versions): {detail}",
            code=tag)
    if tag == "empty":
        raise VoiceError("No audio in the recording (it was empty or zero-length).",
                         code=tag)
    if tag == "load":
        if blocked_reason:
            # The load ran offline because the network policy refused the
            # download, so the policy is reported as the cause with the loader
            # detail kept.
            raise VoiceError(f"{blocked_reason} (offline load failed: {detail})",
                             code="download-blocked")
        raise VoiceError(
            f"Could not load Whisper model '{name}': {detail}. The first use "
            "downloads it from HuggingFace - check the network, or set a "
            "different model: localm config voice_stt_model tiny", code=tag)
    if tag == "transcribe":
        raise VoiceError(f"Transcription failed: {detail}", code=tag)
    raise VoiceError("Transcription failed.", code="transcribe")


def _stt_plan(language: Optional[str]) -> dict:
    """Resolve how one transcription runs: the configured model name, language,
    worker timeout, and the network-policy decision for the one-time model
    download (``local_files_only`` / ``blocked_reason``). Raises ``VoiceError``
    (code "needs-faster-whisper") when the speech package is missing, before any
    worker is spawned."""
    if importlib.util.find_spec("faster_whisper") is None:
        raise VoiceError(
            "Speech-to-text needs the faster-whisper package. Install it "
            "with: pip install \"localm[voice]\"", code="needs-faster-whisper")

    from localm.config import load_config
    cfg = load_config()
    name = str(cfg.get("voice_stt_model", "base"))
    lang = language or cfg.get("voice_stt_language") or None
    try:
        timeout = float(cfg.get("voice_stt_timeout_s") or _WORKER_TIMEOUT)
    except (TypeError, ValueError):
        timeout = _WORKER_TIMEOUT

    # Network-policy gate for the one-time model download, decided in the parent;
    # the worker only executes the decision via local_files_only. A cached model
    # loads offline; a missing one downloads under net_mode=allow, or under
    # net_mode=off when downloads are explicitly allowed while off.
    cached = stt_model_cached_as(name)
    local_files_only = True
    blocked_reason = None
    if not cached:
        from localm.netpolicy import download_refusal, downloads_allowed_when_off, network_mode
        mode = network_mode()
        if mode == "allow" or (mode == "off" and downloads_allowed_when_off()):
            refusal = download_refusal(_STT_HUB_ENDPOINT)
            if refusal:
                blocked_reason = f"The Whisper '{name}' speech model was not downloaded: {refusal}"
            else:
                local_files_only = False
        else:
            blocked_reason = _stt_download_blocked_reason(name, mode)
    return {"name": name, "language": lang, "timeout": timeout,
            "local_files_only": local_files_only,
            "blocked_reason": blocked_reason}


def transcribe_bytes(data: bytes, language: Optional[str] = None) -> str:
    """Transcribe an audio blob (webm/ogg/wav/mp3 - anything PyAV decodes).

    The native pipeline (decode -> load -> transcribe) runs in an isolated
    worker process; see the module docstring. The only work done in the server
    process is the pure-Python guards below, so no native code path can fault
    the server."""
    # Reject an empty recording up front (pure Python, no native, no worker
    # spawn): a 0-byte blob (a mic that captured nothing) is a clean client error.
    if not data:
        raise VoiceError("Empty recording (no audio was captured).", code="empty")

    plan = _stt_plan(language)
    return _run_in_worker(data, plan["name"], plan["language"], plan["timeout"],
                          local_files_only=plan["local_files_only"],
                          blocked_reason=plan["blocked_reason"])


def transcribe_detailed(data: bytes, language: Optional[str] = None, *,
                        prompt: Optional[str] = None,
                        temperature: Optional[float] = None,
                        word_timestamps: bool = False) -> dict:
    """Transcribe an audio blob and return ``{"text", "language", "duration",
    "segments"}`` (segments carry timing, token and confidence fields, plus word
    rows when ``word_timestamps``). A recording with no speech returns empty
    text rather than raising. Same isolation and network-policy rules as
    ``transcribe_bytes``; raises ``VoiceError``, with code "bad-request" for an
    unsupported language code."""
    if not data:
        raise VoiceError("Empty recording (no audio was captured).", code="empty")

    plan = _stt_plan(language)
    opts = {"prompt": prompt, "temperature": temperature,
            "word_timestamps": bool(word_timestamps)}
    text, detail = _run_in_worker_detailed(
        data, plan["name"], plan["language"], plan["timeout"], opts=opts,
        local_files_only=plan["local_files_only"],
        blocked_reason=plan["blocked_reason"])
    return {"text": text, **(detail or {})}


def shutdown_stt() -> None:
    """Stop the worker process (best effort). Safe to call when none is running."""
    with _mgr_lock:
        _kill_worker()


def release_for_exit() -> None:
    """End the worker because this process ends, also in the middle of a transcription."""
    mine = _mgr_lock.acquire(timeout=0.5)
    try:
        _kill_worker()
    finally:
        if mine:
            _mgr_lock.release()


# A daemon worker already dies with the parent, but tear it down explicitly at
# interpreter exit so its queue feeder threads never delay shutdown.
atexit.register(shutdown_stt)
