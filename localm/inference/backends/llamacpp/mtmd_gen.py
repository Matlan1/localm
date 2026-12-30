# SPDX-License-Identifier: AGPL-3.0-or-later
"""Speech synthesis with a llama.cpp text-to-speech GGUF through libmtmd.

A text-to-speech GGUF (``general.architecture`` ``qwen3tts``) is a text backbone
plus an mmproj holding the speech stages (speaker encoder, code predictor and
codec decoder). libmtmd's audio-generation helper builds the backbone prompt,
runs those stages and writes the WAV. :class:`SpeechSynthesizer` loads the
backbone in an embeddings-mode context plus the mmproj, samples the backbone's
codebook-0 token for every frame with the sampler chain llama.cpp's
``llama-tts`` uses, and drives the helper one frame at a time so a caller can
report progress and stop between frames.

Nine generation interfaces are bound: the legacy one (builds exporting
``mtmd_gen_inp_default`` but not ``mtmd_gen_state_init``), the state one (builds
exporting ``mtmd_gen_state_init``, whose helper input starts with a ``stream``
flag and whose ``mtmd_gen_audio_process`` takes a generation state), the
state_v2 one (builds also exporting ``mtmd_helper_gen_audio_next_is_text``,
whose helper input adds ``n_past``, ``out_mode`` and ``voice`` and whose
generation input adds the code repetition penalty), the state_v3 one (builds
also exporting ``mtmd_gen_audio_voice_name``, whose helper input drops
``voice`` and whose ``mtmd_gen_audio_info`` adds ``n_voices``), three more
helper input layouts with the state_v3 exports (state_v4 inserts ``temp``
before ``seed``, state_v5 adds ``speed`` and ``loudness`` after ``seed``,
state_v6 adds ``speaker_ref_text`` after ``speaker_ref``), told apart by the
bytes ``mtmd_helper_gen_audio_inp_default`` returns, and the state_v7 one
(builds also exporting ``mtmd_helper_gen_audio_max_frames``: the state_v6 helper
input with ``cfg_scale`` and ``flow_steps`` before ``out_type``,
``n_channels`` in ``mtmd_gen_audio_info`` and the backbone state fields in
``mtmd_gen_inp``) and the state_v8 one (builds also exporting
``mtmd_gen_audio_g2p``: ``mtmd_gen_inp`` with ``speed`` after ``n_feats`` and
``cfg_scale`` at the end). An mtmd exporting none of the markers lays the input
struct out differently and is refused with :class:`SpeechUnavailable`, as is a
state_v3-marker or state_v7-marker mtmd whose default helper input matches no
layout of its marker, or more than one.

Runs inside the isolated speech worker (``localm/inference/_speech_runner.py``),
never in the server process.
"""

from __future__ import annotations

import ctypes
import re
import secrets
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from localm.debuglog import logger
from localm.inference import samplers as sampler_table

from . import _api as api

# mtmd_gen_audio_type values.
PIPELINE_NONE = 0
PIPELINE_QWEN3TTS = 1
PIPELINE_POCKETTTS = 2
PIPELINE_NAMES = {PIPELINE_QWEN3TTS: "qwen3tts", PIPELINE_POCKETTTS: "pockettts"}
SUPPORTED_PIPELINES = frozenset({PIPELINE_QWEN3TTS})

# mtmd_helper_gen_audio_outtype: 16-bit little-endian mono WAV.
_OUTTYPE_WAV = 1

# Frames per second of audio for the supported pipelines.
FRAMES_PER_SECOND = 12.5

# llama-tts's sampling defaults before a model's own general.sampling.* keys
# override them (common_params_sampling plus the TTS example's penalty pair).
_DEFAULT_TOP_K = 40
_DEFAULT_TOP_P = 0.95
_DEFAULT_MIN_P = 0.05
_DEFAULT_TEMP = 0.8
_DEFAULT_PENALTY_REPEAT = 1.05
_DEFAULT_PENALTY_LAST_N = -1

# GGUF sampling keys this module applies, and the ones it does not.
_META_TOP_K = "general.sampling.top_k"
_META_TOP_P = "general.sampling.top_p"
_META_MIN_P = "general.sampling.min_p"
_META_TEMP = "general.sampling.temp"
_META_PENALTY_LAST_N = "general.sampling.penalty_last_n"
_META_PENALTY_REPEAT = "general.sampling.penalty_repeat"
_META_XTC_PROBABILITY = "general.sampling.xtc_probability"
_META_XTC_THRESHOLD = "general.sampling.xtc_threshold"
_META_MIROSTAT = "general.sampling.mirostat"
_META_MIROSTAT_TAU = "general.sampling.mirostat_tau"
_META_MIROSTAT_ETA = "general.sampling.mirostat_eta"
_META_UNAPPLIED = ("general.sampling.sequence",)

DEFAULT_N_CTX = 8192
_N_BATCH = 2048
_N_UBATCH = 512

# Frame budget for one synthesis: a fixed allowance plus frames per text token,
# capped by what the context can hold.
_BUDGET_BASE_FRAMES = 125
_BUDGET_FRAMES_PER_TOKEN = 10
# A text whose context room is below this many frames per token cannot be spoken
# at an ordinary rate and is refused before synthesis starts.
_MIN_FRAMES_PER_TOKEN = 3
# Backbone positions the helper's prompt adds around the text tokens (role
# tokens, codec control tokens, the speaker embedding) plus slack.
_PROMPT_OVERHEAD = 24

# The helper's language codes and the codec language names they stand for.
LANGUAGE_CODES = {
    "zh": "chinese", "en": "english", "de": "german", "it": "italian",
    "pt": "portuguese", "es": "spanish", "ja": "japanese", "ko": "korean",
    "fr": "french", "ru": "russian",
}
_LANGUAGE_NAME_RE = re.compile(r"^[a-z][a-z_]{1,31}$")

_UINT32_MAX = 0xFFFFFFFF
_WAV_HEADER_BYTES = 44

# The largest float32 below 1.0. A top_p below 1.0 makes the projector sort its
# top-k candidates before its random draw. See
# test_the_projector_top_p_makes_it_sort_its_candidates.
_PROJECTOR_TOP_P_CAP = 1.0 - 2.0 ** -24


def projector_top_p(top_p: float) -> float:
    """The top_p handed to the projector's code sampler for a model whose
    top_p is *top_p*: *top_p* itself when, as a float32, it is above 0 and
    below the largest float32 below 1.0, else that largest float32, which
    keeps practically every candidate."""
    if 0.0 < ctypes.c_float(top_p).value < _PROJECTOR_TOP_P_CAP:
        return float(top_p)
    return _PROJECTOR_TOP_P_CAP


class SpeechUnavailable(RuntimeError):
    """The runtime or the model files cannot synthesize speech: an mtmd build
    without the supported generation helper, an mmproj with no speech stages, or
    a pipeline localm does not run."""


class SpeechInputError(ValueError):
    """The request cannot be synthesized as given (unsupported language, a
    reference voice the model cannot use, text that does not fit)."""


class SpeechCancelled(Exception):
    """The caller asked the synthesis to stop; the synthesizer stays usable."""


class SpeechBudgetExceeded(RuntimeError):
    """The model kept generating past the frame budget without ending speech."""


class SpeechStageFailed(RuntimeError):
    """A native generation stage reported failure."""


@dataclass(frozen=True)
class SpeechResult:
    """One finished synthesis: a 16-bit mono WAV file and its facts."""
    wav: bytes
    sample_rate: int
    n_samples: int
    frames: int
    seed: int


class _GenAudioInfo(ctypes.Structure):
    """``mtmd_gen_audio_info`` of the legacy, state and state_v2 interfaces."""
    _fields_ = [("type", ctypes.c_int),
                ("sample_rate", ctypes.c_int32),
                ("model_variant", ctypes.c_char_p)]


class _GenAudioInfoV3(ctypes.Structure):
    """``mtmd_gen_audio_info`` of the state_v3 interface."""
    _fields_ = [("type", ctypes.c_int),
                ("sample_rate", ctypes.c_int32),
                ("model_variant", ctypes.c_char_p),
                ("n_voices", ctypes.c_int32)]


class _GenAudioInfoV7(ctypes.Structure):
    """``mtmd_gen_audio_info`` of the state_v7 interface: the state_v3 info
    with ``n_channels`` after ``sample_rate``."""
    _fields_ = [("type", ctypes.c_int),
                ("sample_rate", ctypes.c_int32),
                ("n_channels", ctypes.c_int32),
                ("model_variant", ctypes.c_char_p),
                ("n_voices", ctypes.c_int32)]


_HELPER_INPUT_FIELDS = [("seq_id", ctypes.c_int32),
                        ("prompt", ctypes.c_char_p),
                        ("prompt_len", ctypes.c_size_t),
                        ("speaker_ref", ctypes.c_void_p),
                        ("lang", ctypes.c_char_p),
                        ("top_k", ctypes.c_int32),
                        ("top_p", ctypes.c_float),
                        ("seed", ctypes.c_uint32),
                        ("out_type", ctypes.c_int)]


class _HelperInputLegacy(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the stateless interface."""
    _fields_ = _HELPER_INPUT_FIELDS


class _HelperInput(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state interface."""
    _fields_ = [("stream", ctypes.c_bool)] + _HELPER_INPUT_FIELDS


class _HelperInputV2(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v2 interface. ``n_past`` 0
    (a new sequence), ``out_mode`` 0 (``MTMD_HELPER_GEN_AUDIO_OUT_AUTO``) and a
    NULL ``voice`` are upstream's defaults and what a zeroed input holds."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("lang", ctypes.c_char_p),
                ("voice", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("out_type", ctypes.c_int)]


class _HelperInputV3(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v3 interface. ``n_past`` 0
    (a new sequence) and ``out_mode`` 0 (``MTMD_HELPER_GEN_AUDIO_OUT_AUTO``) are
    upstream's defaults and what a zeroed input holds."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("lang", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("out_type", ctypes.c_int)]


class _HelperInputV4(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v4 interface: the state_v3
    input with ``temp`` (the audio frame temperature: below 0 the model's
    default, 0 greedy) before ``seed``. A zeroed input holds 0 there, so every
    request sets it to :data:`_HELPER_TEMP_MODEL_DEFAULT`."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("lang", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("out_type", ctypes.c_int)]


class _HelperInputV5(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v5 interface: the state_v4
    input with ``speed`` (relative to the model's own pace, above 0) and
    ``loudness`` (LUFS, 0 the model's own) after ``seed``. The library refuses
    the 0 a zeroed input holds in ``speed``, so every request sets it to
    :data:`_HELPER_SPEED_MODEL_DEFAULT`; 0 is upstream's ``loudness``
    default."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("lang", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("speed", ctypes.c_float),
                ("loudness", ctypes.c_float),
                ("out_type", ctypes.c_int)]


class _HelperInputV6(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v6 interface: the state_v5
    input with ``speaker_ref_text`` (the transcript of ``speaker_ref``; NULL,
    upstream's default) after ``speaker_ref``."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("speaker_ref_text", ctypes.c_char_p),
                ("lang", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("speed", ctypes.c_float),
                ("loudness", ctypes.c_float),
                ("out_type", ctypes.c_int)]


class _HelperInputV7(ctypes.Structure):
    """``mtmd_helper_gen_audio_inp`` of the state_v7 interface: the state_v6
    input with ``cfg_scale`` and ``flow_steps`` before ``out_type``. 0 in
    both is upstream's default (the model's own)."""
    _fields_ = [("stream", ctypes.c_bool),
                ("seq_id", ctypes.c_int32),
                ("prompt", ctypes.c_char_p),
                ("prompt_len", ctypes.c_size_t),
                ("n_past", ctypes.c_int32),
                ("out_mode", ctypes.c_int),
                ("speaker_ref", ctypes.c_void_p),
                ("speaker_ref_text", ctypes.c_char_p),
                ("lang", ctypes.c_char_p),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("speed", ctypes.c_float),
                ("loudness", ctypes.c_float),
                ("cfg_scale", ctypes.c_float),
                ("flow_steps", ctypes.c_int32),
                ("out_type", ctypes.c_int)]


# The helper input's temp for "use the model's default temperature".
_HELPER_TEMP_MODEL_DEFAULT = -1.0
# The helper input's speed for "the model's own pace".
_HELPER_SPEED_MODEL_DEFAULT = 1.0
# The helper input fields whose upstream default is not the 0 a zeroed input
# holds and that localm does not otherwise set, with that default.
_HELPER_INPUT_DEFAULTS = (("temp", _HELPER_TEMP_MODEL_DEFAULT),
                          ("speed", _HELPER_SPEED_MODEL_DEFAULT))


class _HelperInputProbe(ctypes.Structure):
    """A buffer larger than every ``mtmd_helper_gen_audio_inp`` layout, the
    return type ``mtmd_helper_gen_audio_inp_default`` is read through before a
    layout is chosen. The struct is returned through a caller-allocated buffer
    on every 64-bit ABI localm targets, so a larger buffer is safe."""
    _fields_ = [("b", ctypes.c_uint8 * 128)]


class _GenInpLegacy(ctypes.Structure):
    """``mtmd_gen_inp`` of the stateless interface."""
    _fields_ = [("type", ctypes.c_int),
                ("code0", ctypes.c_int32),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("seed", ctypes.c_uint32),
                ("temp", ctypes.c_float),
                ("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t),
                ("state_data", ctypes.c_char_p),
                ("state_size", ctypes.c_size_t)]


class _GenOutLegacy(ctypes.Structure):
    """``mtmd_gen_out`` of the stateless interface."""
    _fields_ = [("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("is_eos", ctypes.c_bool),
                ("audio", ctypes.POINTER(ctypes.c_float)),
                ("n_samples", ctypes.c_size_t),
                ("state_data", ctypes.c_char_p),
                ("state_size", ctypes.c_size_t)]


class _GenInp(ctypes.Structure):
    """``mtmd_gen_inp`` of the state interface."""
    _fields_ = [("type", ctypes.c_int),
                ("code0", ctypes.c_int32),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t)]


class _GenInpV2(ctypes.Structure):
    """``mtmd_gen_inp`` of the state_v2 interface. localm only receives it
    from ``mtmd_gen_inp_default``, so the penalty pair holds the library's
    defaults."""
    _fields_ = [("type", ctypes.c_int),
                ("code0", ctypes.c_int32),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("penalty_repeat", ctypes.c_float),
                ("penalty_last_n", ctypes.c_int32),
                ("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t)]


class _GenInpV7(ctypes.Structure):
    """``mtmd_gen_inp`` of the state_v7 interface: the state_v2 input with the
    backbone state fields and ``n_steps`` at the end. localm only receives it
    from ``mtmd_gen_inp_default``, so those hold the library's defaults."""
    _fields_ = [("type", ctypes.c_int),
                ("code0", ctypes.c_int32),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("penalty_repeat", ctypes.c_float),
                ("penalty_last_n", ctypes.c_int32),
                ("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t),
                ("backbone_state", ctypes.c_void_p),
                ("backbone_state_size", ctypes.c_size_t),
                ("backbone_n_past", ctypes.c_int32),
                ("n_steps", ctypes.c_int32)]


class _GenInpV8(ctypes.Structure):
    """``mtmd_gen_inp`` of the state_v8 interface: the state_v7 input with
    ``speed`` after ``n_feats`` and ``cfg_scale`` at the end. localm only
    receives it from ``mtmd_gen_inp_default``, so both hold the library's
    defaults."""
    _fields_ = [("type", ctypes.c_int),
                ("code0", ctypes.c_int32),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("top_k", ctypes.c_int32),
                ("top_p", ctypes.c_float),
                ("temp", ctypes.c_float),
                ("penalty_repeat", ctypes.c_float),
                ("penalty_last_n", ctypes.c_int32),
                ("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t),
                ("speed", ctypes.c_float),
                ("backbone_state", ctypes.c_void_p),
                ("backbone_state_size", ctypes.c_size_t),
                ("backbone_n_past", ctypes.c_int32),
                ("n_steps", ctypes.c_int32),
                ("cfg_scale", ctypes.c_float)]


class _GenOut(ctypes.Structure):
    """``mtmd_gen_out`` of the state and state_v2 interfaces."""
    _fields_ = [("codes", ctypes.POINTER(ctypes.c_int32)),
                ("n_codes", ctypes.c_size_t),
                ("feats", ctypes.POINTER(ctypes.c_float)),
                ("n_feats", ctypes.c_size_t),
                ("embd", ctypes.POINTER(ctypes.c_float)),
                ("is_eos", ctypes.c_bool),
                ("audio", ctypes.POINTER(ctypes.c_float)),
                ("n_samples", ctypes.c_size_t)]


class _GenStateParams(ctypes.Structure):
    """``mtmd_gen_state_params``."""
    _fields_ = [("seed", ctypes.c_uint32)]


# mtmd_gen_process_type: hidden state to codes.
_GEN_PROCESS_CODE = 0


class _LogitBias(ctypes.Structure):
    _fields_ = [("token", ctypes.c_int32), ("bias", ctypes.c_float)]


_FloatPtr = ctypes.POINTER(ctypes.c_float)

# The speech generation interfaces: "legacy" (stateless, the projector keeps
# the RNG across calls and reseeds when the seed changes), "state" (each
# generation runs on an mtmd_gen_state the helper creates per request from its
# seed), "state_v2" (the state interface with the structs of llama.cpp
# b11941: n_past, out_mode and voice in the helper input, the repetition
# penalty pair in the generation input), "state_v3" (the structs of llama.cpp
# b12061: no voice in the helper input, n_voices in mtmd_gen_audio_info),
# "state_v4" (the structs of llama.cpp b12219: temp before seed in the helper
# input), "state_v5" (b12424: speed and loudness after seed in the helper
# input), "state_v6" (b12452: speaker_ref_text after speaker_ref in the helper
# input), "state_v7" (b12458: cfg_scale and flow_steps before out_type in the
# helper input, n_channels in mtmd_gen_audio_info, the backbone state fields in
# mtmd_gen_inp) and "state_v8" (b12497: speed after n_feats and cfg_scale at the
# end of mtmd_gen_inp). A library has the first interface in _INTERFACE_MARKERS
# whose marker it exports; the v2, v3 and v7 markers are functions added by the
# same upstream changes as the struct fields, the v8 marker is the first
# function declared after the v8 layout. mtmd_gen_inp is read only on the legacy
# interface, so a state_v7 library whose mtmd_gen_inp is already the v8 layout
# (b12479 to b12496) still runs. state_v4, state_v5 and state_v6 added
# no function, so a state_v3-marker library is one of the layouts its
# _HELPER_INPUT_FAMILIES entry lists, chosen by _helper_input_interface.
INTERFACE_LEGACY = "legacy"
INTERFACE_STATE = "state"
INTERFACE_STATE_V2 = "state_v2"
INTERFACE_STATE_V3 = "state_v3"
INTERFACE_STATE_V4 = "state_v4"
INTERFACE_STATE_V5 = "state_v5"
INTERFACE_STATE_V6 = "state_v6"
INTERFACE_STATE_V7 = "state_v7"
INTERFACE_STATE_V8 = "state_v8"
_STATE_V8_MARKER = "mtmd_gen_audio_g2p"
_STATE_V7_MARKER = "mtmd_helper_gen_audio_max_frames"
_STATE_V3_MARKER = "mtmd_gen_audio_voice_name"
_STATE_V2_MARKER = "mtmd_helper_gen_audio_next_is_text"
_STATE_MARKER = "mtmd_gen_state_init"
_LEGACY_MARKER = "mtmd_gen_inp_default"
_INTERFACE_MARKERS = ((_STATE_V8_MARKER, INTERFACE_STATE_V8),
                      (_STATE_V7_MARKER, INTERFACE_STATE_V7),
                      (_STATE_V3_MARKER, INTERFACE_STATE_V3),
                      (_STATE_V2_MARKER, INTERFACE_STATE_V2),
                      (_STATE_MARKER, INTERFACE_STATE),
                      (_LEGACY_MARKER, INTERFACE_LEGACY))

_INTERFACE_STRUCTS = {
    INTERFACE_LEGACY: {
        "mtmd_gen_audio_info": _GenAudioInfo,
        "mtmd_helper_gen_audio_inp": _HelperInputLegacy,
        "mtmd_gen_inp": _GenInpLegacy,
        "mtmd_gen_out": _GenOutLegacy,
    },
    INTERFACE_STATE: {
        "mtmd_gen_audio_info": _GenAudioInfo,
        "mtmd_helper_gen_audio_inp": _HelperInput,
        "mtmd_gen_inp": _GenInp,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V2: {
        "mtmd_gen_audio_info": _GenAudioInfo,
        "mtmd_helper_gen_audio_inp": _HelperInputV2,
        "mtmd_gen_inp": _GenInpV2,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V3: {
        "mtmd_gen_audio_info": _GenAudioInfoV3,
        "mtmd_helper_gen_audio_inp": _HelperInputV3,
        "mtmd_gen_inp": _GenInpV2,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V4: {
        "mtmd_gen_audio_info": _GenAudioInfoV3,
        "mtmd_helper_gen_audio_inp": _HelperInputV4,
        "mtmd_gen_inp": _GenInpV2,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V5: {
        "mtmd_gen_audio_info": _GenAudioInfoV3,
        "mtmd_helper_gen_audio_inp": _HelperInputV5,
        "mtmd_gen_inp": _GenInpV2,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V6: {
        "mtmd_gen_audio_info": _GenAudioInfoV3,
        "mtmd_helper_gen_audio_inp": _HelperInputV6,
        "mtmd_gen_inp": _GenInpV2,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V7: {
        "mtmd_gen_audio_info": _GenAudioInfoV7,
        "mtmd_helper_gen_audio_inp": _HelperInputV7,
        "mtmd_gen_inp": _GenInpV7,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
    INTERFACE_STATE_V8: {
        "mtmd_gen_audio_info": _GenAudioInfoV7,
        "mtmd_helper_gen_audio_inp": _HelperInputV7,
        "mtmd_gen_inp": _GenInpV8,
        "mtmd_gen_out": _GenOut,
        "mtmd_gen_state_params": _GenStateParams,
    },
}

# The helper input layouts a library exporting a marker can have, oldest
# first, told apart by the bytes mtmd_helper_gen_audio_inp_default returns.
_HELPER_INPUT_FAMILIES = {
    INTERFACE_STATE_V3: (INTERFACE_STATE_V3, INTERFACE_STATE_V4,
                         INTERFACE_STATE_V5, INTERFACE_STATE_V6),
    INTERFACE_STATE_V7: (INTERFACE_STATE_V7,),
    INTERFACE_STATE_V8: (INTERFACE_STATE_V8,),
}


def _state_signatures(helper_input, gen_inp,
                      gen_audio_info: type[ctypes.Structure] = _GenAudioInfo) -> dict:
    return {
        "mtmd_gen_audio_get_info": (gen_audio_info, [ctypes.c_void_p]),
        "mtmd_gen_inp_default": (gen_inp, [ctypes.c_void_p]),
        "mtmd_gen_audio_process": (ctypes.c_int32, [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(gen_inp),
            ctypes.POINTER(_GenOut)]),
        "mtmd_gen_state_params_default": (_GenStateParams, []),
        "mtmd_gen_state_init": (ctypes.c_void_p, [ctypes.c_void_p, _GenStateParams]),
        "mtmd_gen_state_free": (None, [ctypes.c_void_p]),
        "mtmd_gen_state_reset": (None, [ctypes.c_void_p]),
        "mtmd_helper_gen_audio_set_input": (ctypes.c_int32, [
            ctypes.c_void_p, ctypes.POINTER(helper_input)]),
    }


def _state_v3_signatures(helper_input, gen_inp: type[ctypes.Structure] = _GenInpV2,
                         gen_audio_info: type[ctypes.Structure] = _GenAudioInfoV3) -> dict:
    return {
        **_state_signatures(helper_input, gen_inp, gen_audio_info),
        "mtmd_helper_gen_audio_next_is_text": (ctypes.c_bool, [ctypes.c_void_p]),
        "mtmd_gen_audio_voice_name": (ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_int32]),
        "mtmd_helper_gen_audio_inp_default": (helper_input, []),
    }


_INTERFACE_SIGNATURES = {
    INTERFACE_LEGACY: {
        "mtmd_gen_audio_get_info": (_GenAudioInfo, [ctypes.c_void_p]),
        "mtmd_gen_inp_default": (_GenInpLegacy, [ctypes.c_void_p]),
        "mtmd_gen_audio_process": (ctypes.c_int32, [
            ctypes.c_void_p, ctypes.POINTER(_GenInpLegacy),
            ctypes.POINTER(_GenOutLegacy)]),
        "mtmd_helper_gen_audio_set_input": (ctypes.c_int32, [
            ctypes.c_void_p, ctypes.POINTER(_HelperInputLegacy)]),
    },
    INTERFACE_STATE: _state_signatures(_HelperInput, _GenInp),
    INTERFACE_STATE_V2: {
        **_state_signatures(_HelperInputV2, _GenInpV2),
        "mtmd_helper_gen_audio_next_is_text": (ctypes.c_bool, [ctypes.c_void_p]),
    },
    INTERFACE_STATE_V3: _state_v3_signatures(_HelperInputV3),
    INTERFACE_STATE_V4: _state_v3_signatures(_HelperInputV4),
    INTERFACE_STATE_V5: _state_v3_signatures(_HelperInputV5),
    INTERFACE_STATE_V6: _state_v3_signatures(_HelperInputV6),
    INTERFACE_STATE_V7: {
        **_state_v3_signatures(_HelperInputV7, _GenInpV7, _GenAudioInfoV7),
        "mtmd_helper_gen_audio_max_frames": (ctypes.c_int32, [ctypes.c_void_p]),
    },
    INTERFACE_STATE_V8: {
        **_state_v3_signatures(_HelperInputV7, _GenInpV8, _GenAudioInfoV7),
        "mtmd_helper_gen_audio_max_frames": (ctypes.c_int32, [ctypes.c_void_p]),
        "mtmd_gen_audio_g2p": (ctypes.c_int32, [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]),
    },
}

_SIGNATURES = {
    "mtmd_support_audio": (ctypes.c_bool, [ctypes.c_void_p]),
    "mtmd_get_audio_sample_rate": (ctypes.c_int, [ctypes.c_void_p]),
    "mtmd_bitmap_init_from_audio": (ctypes.c_void_p, [ctypes.c_size_t, _FloatPtr]),
    "mtmd_bitmap_free": (None, [ctypes.c_void_p]),
    "mtmd_helper_gen_audio_init": (ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
    "mtmd_helper_gen_audio_free": (None, [ctypes.c_void_p]),
    "mtmd_helper_gen_audio_reset": (None, [ctypes.c_void_p]),
    "mtmd_helper_gen_audio_step_prompt": (ctypes.c_int32, [ctypes.c_void_p, ctypes.c_int32]),
    "mtmd_helper_gen_audio_step_gen": (ctypes.c_int32, [
        ctypes.c_void_p, ctypes.c_int32, _FloatPtr,
        ctypes.POINTER(_FloatPtr), ctypes.POINTER(ctypes.c_bool)]),
    "mtmd_helper_gen_audio_get_output": (ctypes.c_int32, [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int64)]),
}


class GenerationApi:
    """The speech generation functions of one loaded mtmd library, each its own
    function object: the signatures declared here never change, or depend on,
    the library's shared attributes that other bindings set.

    :attr:`interface` is :data:`INTERFACE_LEGACY`, :data:`INTERFACE_STATE`,
    :data:`INTERFACE_STATE_V2`, :data:`INTERFACE_STATE_V3`,
    :data:`INTERFACE_STATE_V4`, :data:`INTERFACE_STATE_V5`,
    :data:`INTERFACE_STATE_V6`, :data:`INTERFACE_STATE_V7` or
    :data:`INTERFACE_STATE_V8`;
    :attr:`helper_input` is the
    ``mtmd_helper_gen_audio_inp`` structure of that interface. The
    ``mtmd_gen_state_*`` functions are bound on the state interfaces only."""

    interface: str
    helper_input: type
    mtmd_gen_audio_get_info: Any
    mtmd_gen_inp_default: Any
    mtmd_gen_audio_process: Any
    mtmd_gen_state_params_default: Any
    mtmd_gen_state_init: Any
    mtmd_gen_state_free: Any
    mtmd_gen_state_reset: Any
    mtmd_support_audio: Any
    mtmd_get_audio_sample_rate: Any
    mtmd_bitmap_init_from_audio: Any
    mtmd_bitmap_free: Any
    mtmd_helper_gen_audio_init: Any
    mtmd_helper_gen_audio_free: Any
    mtmd_helper_gen_audio_reset: Any
    mtmd_helper_gen_audio_set_input: Any
    mtmd_helper_gen_audio_step_prompt: Any
    mtmd_helper_gen_audio_step_gen: Any
    mtmd_helper_gen_audio_get_output: Any
    mtmd_helper_gen_audio_next_is_text: Any
    mtmd_gen_audio_voice_name: Any
    mtmd_helper_gen_audio_inp_default: Any
    mtmd_helper_gen_audio_max_frames: Any
    mtmd_gen_audio_g2p: Any


def _default_input_matches(raw: bytes, layout: type[ctypes.Structure]) -> bool:
    """True when *raw*, read as *layout*, holds upstream's defaults in the
    fields that tell the layouts apart: UINT32_MAX (random) in ``seed``, WAV
    in ``out_type`` and, where the layout has it, 1.0 in ``speed``."""
    inp = layout.from_buffer_copy(raw)
    return (inp.seed == _UINT32_MAX and inp.out_type == _OUTTYPE_WAV
            and getattr(inp, "speed", _HELPER_SPEED_MODEL_DEFAULT)
            == _HELPER_SPEED_MODEL_DEFAULT)


def _helper_input_interface(m, marker_interface: str) -> str:
    """The interface of the mtmd library *m*, which exports the marker of
    *marker_interface*: the one layout in its :data:`_HELPER_INPUT_FAMILIES`
    entry whose defaults (see :func:`_default_input_matches`) are in the
    bytes ``mtmd_helper_gen_audio_inp_default`` returns. Where one layout
    keeps ``seed``, ``speed`` or ``out_type``, every other layout of a family
    keeps a field whose default differs.

    Raises :class:`SpeechUnavailable` when *m* lacks that function, or when
    no layout or more than one matches."""
    try:
        fn = m["mtmd_helper_gen_audio_inp_default"]
    except (AttributeError, KeyError) as e:
        raise SpeechUnavailable(
            f"The installed llama.cpp runtime lacks a speech generation "
            f"function ({e}). Install the runtime localm pins with "
            "'localm setup-llama'.") from e
    fn.restype = _HelperInputProbe
    fn.argtypes = []
    raw = bytes(fn().b)
    hits = [interface for interface in _HELPER_INPUT_FAMILIES[marker_interface]
            if _default_input_matches(
                raw, _INTERFACE_STRUCTS[interface]["mtmd_helper_gen_audio_inp"])]
    if len(hits) != 1:
        raise SpeechUnavailable(
            "The installed llama.cpp runtime's speech generation input has a "
            "layout localm does not recognise. Install the runtime localm pins "
            "with 'localm setup-llama'.")
    return hits[0]


_bind_lock = threading.Lock()
_bound: dict[int, tuple] = {}


def bind_generation_api(m) -> GenerationApi:
    """The speech generation functions of the loaded mtmd library *m*, bound
    for the interface it exports: state_v8 when it exports
    ``mtmd_gen_audio_g2p``, else state_v7 when it exports
    ``mtmd_helper_gen_audio_max_frames``, else state_v3, state_v4, state_v5
    or state_v6 when it exports ``mtmd_gen_audio_voice_name``, else state_v2
    when it exports ``mtmd_helper_gen_audio_next_is_text``, else state when it
    exports ``mtmd_gen_state_init``, else legacy when it exports
    ``mtmd_gen_inp_default``. The state_v3, state_v7 and state_v8 markers'
    layouts are confirmed by :func:`_helper_input_interface`.

    Raises :class:`SpeechUnavailable` when *m* exports no marker, lacks a
    function of its interface, or exports the state_v3, state_v7 or state_v8 marker
    with a helper input layout that is not one of that marker's."""
    with _bind_lock:
        cached = _bound.get(id(m))
        if cached is not None and cached[0] is m:
            return cached[1]
        interface = None
        for marker, candidate in _INTERFACE_MARKERS:
            try:
                m[marker]
            except (AttributeError, KeyError):
                continue
            interface = candidate
            break
        if interface is None:
            raise SpeechUnavailable(
                "The installed llama.cpp runtime predates the speech generation "
                "interface localm supports. Install the runtime localm pins with "
                "'localm setup-llama'.")
        if interface in _HELPER_INPUT_FAMILIES:
            interface = _helper_input_interface(m, interface)
        ns = GenerationApi()
        ns.interface = interface
        ns.helper_input = _INTERFACE_STRUCTS[interface]["mtmd_helper_gen_audio_inp"]
        signatures = {**_SIGNATURES, **_INTERFACE_SIGNATURES[interface]}
        try:
            for name, (restype, argtypes) in signatures.items():
                fn = m[name]
                fn.restype = restype
                fn.argtypes = argtypes
                setattr(ns, name, fn)
        except (AttributeError, KeyError) as e:
            raise SpeechUnavailable(
                f"The installed llama.cpp runtime lacks a speech generation "
                f"function ({e}). Install the runtime localm pins with "
                "'localm setup-llama'.") from e
        _bound[id(m)] = (m, ns)
        return ns


@dataclass(frozen=True)
class SamplingParams:
    """The backbone sampler settings for one model."""
    top_k: int
    top_p: float
    min_p: float
    temp: float
    penalty_last_n: int
    penalty_repeat: float
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    mirostat: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1


def _parse_int(raw: Optional[str], default: int) -> int:
    if raw is None:
        return default
    m = re.match(r"\s*[-+]?\d+", raw)
    return int(m.group(0)) if m else default


def _parse_float(raw: Optional[str], default: float) -> float:
    if raw is None:
        return default
    m = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", raw)
    return float(m.group(0)) if m else default


def sampling_params_from_meta(read: Callable[[str], Optional[str]]) -> SamplingParams:
    """The sampler settings llama-tts would use for a model whose GGUF metadata
    is read by *read* (``key -> value string or None``): the TTS defaults,
    overridden by the model's ``general.sampling.*`` keys."""
    off = sampler_table.VALUES
    return SamplingParams(
        top_k=_parse_int(read(_META_TOP_K), _DEFAULT_TOP_K),
        top_p=_parse_float(read(_META_TOP_P), _DEFAULT_TOP_P),
        min_p=_parse_float(read(_META_MIN_P), _DEFAULT_MIN_P),
        temp=_parse_float(read(_META_TEMP), _DEFAULT_TEMP),
        penalty_last_n=_parse_int(read(_META_PENALTY_LAST_N), _DEFAULT_PENALTY_LAST_N),
        penalty_repeat=_parse_float(read(_META_PENALTY_REPEAT), _DEFAULT_PENALTY_REPEAT),
        xtc_probability=_parse_float(read(_META_XTC_PROBABILITY), off["xtc_probability"].default),
        xtc_threshold=_parse_float(read(_META_XTC_THRESHOLD), off["xtc_threshold"].default),
        mirostat=_parse_int(read(_META_MIROSTAT), off["mirostat"].default),
        mirostat_tau=_parse_float(read(_META_MIROSTAT_TAU), off["mirostat_tau"].default),
        mirostat_eta=_parse_float(read(_META_MIROSTAT_ETA), off["mirostat_eta"].default),
    )


def resolve_language(language: Optional[str]) -> Optional[str]:
    """The codec language name for *language* (an ISO 639-1 code from
    :data:`LANGUAGE_CODES` or a language name), or None for the model default.
    Raises :class:`SpeechInputError` for a value that cannot name a language."""
    if language is None or not language.strip():
        return None
    value = language.strip().lower()
    if value in LANGUAGE_CODES:
        return LANGUAGE_CODES[value]
    if not _LANGUAGE_NAME_RE.match(value):
        raise SpeechInputError(
            f"language must be a code such as 'en' or a name such as 'english' "
            f"(got {language[:40]!r}).")
    return value


def frame_budget(n_ctx: int, n_text_tokens: int, *, has_reference: bool) -> int:
    """The most frames one synthesis of *n_text_tokens* text tokens may generate
    in an *n_ctx* context. Raises :class:`SpeechInputError` when the context
    cannot hold the text spoken at an ordinary rate."""
    prompt = n_text_tokens + _PROMPT_OVERHEAD + (1 if has_reference else 0)
    room = n_ctx - prompt
    if room < _MIN_FRAMES_PER_TOKEN * max(1, n_text_tokens):
        raise SpeechInputError(
            f"The text is too long to speak in one request ({n_text_tokens} "
            f"tokens; this model's context holds about "
            f"{max(0, (n_ctx - _PROMPT_OVERHEAD) // (_MIN_FRAMES_PER_TOKEN + 1))}). "
            "Split it into shorter requests.")
    return min(room, _BUDGET_BASE_FRAMES + _BUDGET_FRAMES_PER_TOKEN * n_text_tokens)


def wav_pcm_payload(wav: bytes) -> bytes:
    """The sample bytes of a canonical 44-byte-header PCM WAV (as the helper
    writes it). Raises ValueError for any other layout."""
    if (len(wav) < _WAV_HEADER_BYTES or wav[0:4] != b"RIFF" or wav[8:12] != b"WAVE"
            or wav[12:16] != b"fmt " or wav[36:40] != b"data"):
        raise ValueError("not a canonical PCM WAV")
    (fmt_size,) = struct.unpack_from("<I", wav, 16)
    (data_size,) = struct.unpack_from("<I", wav, 40)
    if fmt_size != 16 or _WAV_HEADER_BYTES + data_size != len(wav):
        raise ValueError("not a canonical PCM WAV")
    return wav[_WAV_HEADER_BYTES:]


class SpeechSynthesizer:
    """A text-to-speech GGUF and its mmproj, loaded for synthesis.

    Not thread-safe: one :meth:`synthesize` at a time. The isolated speech
    worker owns one instance and serves requests in order."""

    def __init__(self, model_path: str, mmproj_path: str, *,
                 n_gpu_layers: int = 0, n_ctx: int = DEFAULT_N_CTX,
                 n_threads: Optional[int] = None, main_gpu: Optional[int] = None,
                 gpu_devices: Optional[list] = None) -> None:
        from .llama import _quiet_stderr
        from .mtmd import MtmdContext, _encode_threads, _load_lib
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.n_ctx = int(n_ctx)
        self._model: Any = None
        self._ctx: Any = None
        self._mtmd: Any = None
        self._helper: Any = None
        self._vocab: Any = None
        self._mem: Any = None
        self._last_gen_seed: Optional[int] = None
        from . import _loader
        binary_dir = _loader.runtime_binary_dir()
        if binary_dir is not None:
            _loader._warn_if_not_bundled(binary_dir)
        with _quiet_stderr():
            self._m = bind_generation_api(_load_lib())
            if not api.has_embeddings_api() or not api.has_memory_api():
                raise SpeechUnavailable(
                    "The installed llama.cpp runtime lacks the embeddings or memory "
                    "interface speech synthesis needs.")
            api.llama_backend_init()
        threads = int(n_threads) if n_threads else _encode_threads()
        mp = api.llama_model_default_params()
        mp.n_gpu_layers = int(n_gpu_layers)
        if n_gpu_layers >= 99:
            from ._structs import set_use_mmap
            set_use_mmap(mp, False)
        from localm.discover import apply_gpu_devices, apply_main_gpu, apply_no_gpu
        projector_gpu = 0
        if n_gpu_layers == 0:
            _devices_keepalive = apply_no_gpu(mp)
        elif gpu_devices:
            _devices_keepalive = apply_gpu_devices(mp, gpu_devices)
            projector_gpu = gpu_devices[0]["slot"]
        elif main_gpu is not None:
            apply_main_gpu(mp, slot=main_gpu)
        else:
            apply_main_gpu(mp)
        try:
            with _quiet_stderr():
                self._model = api.llama_model_load_from_file(model_path, mp)
                if not self._model:
                    raise SpeechUnavailable(
                        f"could not load the speech model {Path(model_path).name}")
                cp = api.llama_context_default_params()
                cp.n_ctx = self.n_ctx
                cp.n_batch = _N_BATCH
                cp.n_ubatch = _N_UBATCH
                cp.n_threads = threads
                cp.n_threads_batch = threads
                cp.embeddings = True
                self._ctx = api.llama_init_from_model(self._model, cp)
                if not self._ctx:
                    raise SpeechUnavailable("could not create the speech model's context")
                self._mtmd = MtmdContext(mmproj_path, self._model,
                                         gpu_index=projector_gpu or int(mp.main_gpu),
                                         use_gpu=int(n_gpu_layers) > 0)
            self._vocab = api.llama_model_get_vocab(self._model)
            self._mem = api.llama_get_memory(self._ctx)
            info = self._m.mtmd_gen_audio_get_info(self._mtmd._ctx)
            self.pipeline = int(info.type)
            self.sample_rate = int(info.sample_rate)
            if self.pipeline == PIPELINE_NONE:
                raise SpeechUnavailable(
                    f"{Path(mmproj_path).name} has no speech generation stages; "
                    "a text-to-speech model needs the mmproj published with it.")
            if self.pipeline not in SUPPORTED_PIPELINES:
                name = PIPELINE_NAMES.get(self.pipeline, str(self.pipeline))
                raise SpeechUnavailable(
                    f"localm does not synthesize speech with {name} models.")
            self.encoder_sample_rate = (
                int(self._m.mtmd_get_audio_sample_rate(self._mtmd._ctx))
                if self._m.mtmd_support_audio(self._mtmd._ctx) else 0)
            self._n_vocab = int(api.llama_vocab_n_tokens(self._vocab))
            self._n_embd = int(api.llama_model_n_embd(self._model))
            self._sampling = sampling_params_from_meta(
                lambda key: api.llama_model_meta_val_str(self._model, key))
            unapplied = [k for k in _META_UNAPPLIED
                         if api.llama_model_meta_val_str(self._model, k) is not None]
            if unapplied:
                logger.warning(
                    "speech model %s declares sampler settings the speech path does "
                    "not apply: %s", Path(model_path).name, ", ".join(unapplied))
            self._suppress = self._read_suppress_tokens()
            from localm.inference import pretokenizer_guard
            self._pre_type = pretokenizer_guard.read_pre_type(self._model, api)
            refusal = pretokenizer_guard.load_refusal(self._pre_type)
            if refusal is not None:
                raise SpeechUnavailable(refusal)
            self._helper = self._new_helper()
        except BaseException:
            self.close()
            raise

    @property
    def sampling(self) -> SamplingParams:
        return self._sampling

    @property
    def projector_on_gpu(self) -> bool:
        return bool(self._mtmd is not None and self._mtmd.on_gpu)

    def _new_helper(self) -> Any:
        helper = self._m.mtmd_helper_gen_audio_init(self._ctx, self._mtmd._ctx)
        if not helper:
            raise SpeechUnavailable("could not create the speech generation helper")
        return helper

    def _read_suppress_tokens(self) -> list[int]:
        lib = api.load_lib()
        fn = getattr(lib, "llama_vocab_get_suppress_tokens", None)
        if fn is None:
            return []
        fn.restype = ctypes.POINTER(ctypes.c_int32)
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        n = ctypes.c_int32(0)
        ptr = fn(self._vocab, ctypes.byref(n))
        if not ptr or n.value <= 0:
            return []
        return [int(ptr[i]) for i in range(n.value)]

    def _tokenize(self, text: str, *, parse_special: bool) -> list[int]:
        raw = text.encode("utf-8")
        cap = len(raw) + 16
        buf = (ctypes.c_int32 * cap)()
        n = api.llama_tokenize(self._vocab, raw, len(raw), buf, cap, False, parse_special)
        if n < 0:
            cap = -n
            buf = (ctypes.c_int32 * cap)()
            n = api.llama_tokenize(self._vocab, raw, len(raw), buf, cap, False, parse_special)
        if n < 0:
            raise SpeechInputError("the text could not be tokenized")
        return list(buf[:n])

    def has_language(self, name: str) -> bool:
        """True when the model's vocabulary has the codec token for language
        *name* (a resolved name such as ``english``)."""
        return len(self._tokenize(f"<|codec_language_{name}|>", parse_special=True)) == 1

    def check_text(self, text: str) -> int:
        """Validate *text* for synthesis and return its token count. Raises
        :class:`SpeechInputError` (or ``PretokenizerUnsafeInputError``) for text
        that is empty, unsafe for the tokenizer, or contains control-token text."""
        from localm.inference import pretokenizer_guard
        if not text.strip():
            raise SpeechInputError("The text to speak is empty.")
        pretokenizer_guard.check_text(self._pre_type, text)
        plain = self._tokenize(text, parse_special=False)
        if self._tokenize(text, parse_special=True) != plain:
            raise SpeechInputError(
                "The text contains one of the model's control-token strings (for "
                "example '<|im_end|>'), which would change the prompt instead of "
                "being spoken. Remove it and try again.")
        return len(plain)

    def _can_run(self, family: str) -> bool:
        """Whether this runtime has the sampler *family* the model asks for; a
        missing one is logged as a warning."""
        if family in api.supported_samplers():
            return True
        logger.warning("speech model %s asks for the %s sampler, which the installed "
                       "llama.cpp runtime does not have; speaking without it",
                       Path(self.model_path).name, family)
        return False

    def _build_chain(self, seed: int) -> Any:
        """The sampler chain llama-tts builds for this model's settings; with
        mirostat that is the token bans, the temperature and mirostat."""
        s = self._sampling
        chain = api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
        if self._suppress:
            fn = api.load_lib().llama_sampler_init_logit_bias
            fn.restype = ctypes.c_void_p
            fn.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(_LogitBias)]
            biases = (_LogitBias * len(self._suppress))(
                *[_LogitBias(t, float("-inf")) for t in self._suppress])
            api.llama_sampler_chain_add(chain, fn(self._n_vocab, len(self._suppress), biases))
        mirostat = s.mirostat in (1, 2) and self._can_run("mirostat")
        if (s.penalty_last_n > 0 and s.penalty_repeat != 1.0 and not mirostat
                and api.has_penalties_sampler()):
            api.llama_sampler_chain_add(chain, api.llama_sampler_init_penalties(
                s.penalty_last_n, s.penalty_repeat, 0.0, 0.0, n_vocab=self._n_vocab))
        if mirostat:
            api.llama_sampler_chain_add(chain, api.llama_sampler_init_temp(s.temp))
            api.llama_sampler_chain_add(chain, (
                api.llama_sampler_init_mirostat_v2(seed, s.mirostat_tau, s.mirostat_eta)
                if s.mirostat == 2 else api.llama_sampler_init_mirostat(
                    self._n_vocab, seed, s.mirostat_tau, s.mirostat_eta)))
            return chain
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_top_k(s.top_k))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_top_p(s.top_p, 0))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_min_p(s.min_p, 0))
        if s.xtc_probability > 0 and s.xtc_threshold <= 0.5 and self._can_run("xtc"):
            api.llama_sampler_chain_add(chain, api.llama_sampler_init_xtc(
                s.xtc_probability, s.xtc_threshold, 0, seed))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_temp(s.temp))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_dist(seed))
        return chain

    def synthesize(self, text: str, *, language: Optional[str] = None,
                   reference: Optional[bytes] = None,
                   seed: Optional[int] = None,
                   on_progress: Optional[Callable[[int], None]] = None,
                   should_stop: Optional[Callable[[], bool]] = None) -> SpeechResult:
        """Speak *text* and return the WAV.

        *language* is a code or name (:func:`resolve_language`); None uses the
        model default. *reference* is mono float32 little-endian samples at
        :attr:`encoder_sample_rate` whose voice the speech imitates. *seed*
        makes the output reproducible; None picks one at random (reported in
        the result). *on_progress* receives the frame count after each frame;
        *should_stop* is polled between frames and raises
        :class:`SpeechCancelled` once it returns True.

        Raises :class:`SpeechInputError`, ``PretokenizerUnsafeInputError``,
        :class:`SpeechCancelled`, :class:`SpeechBudgetExceeded` or
        :class:`SpeechStageFailed`. A projector GPU failure is retried once on
        the CPU; when the projector cannot be reopened there,
        :class:`SpeechUnavailable` is raised and the synthesizer is unusable."""
        if self._helper is None:
            raise SpeechUnavailable("the speech model is closed")
        n_tokens = self.check_text(text)
        lang = resolve_language(language)
        if lang is not None and not self.has_language(lang):
            raise SpeechInputError(f"This model does not speak '{language}'.")
        if reference is not None:
            if not self.encoder_sample_rate:
                raise SpeechInputError(
                    "This model has no speaker encoder, so it cannot imitate a "
                    "reference voice.")
            if len(reference) < 4 or len(reference) % 4:
                raise SpeechInputError("The reference voice recording is empty.")
        budget = frame_budget(self.n_ctx, n_tokens, has_reference=reference is not None)
        if seed is None:
            seed = secrets.randbelow(_UINT32_MAX)
        seed = int(seed) & _UINT32_MAX
        if seed == _UINT32_MAX:
            seed = 0
        from .llama import _stderr_ctx_for_generate
        with _stderr_ctx_for_generate(False)():
            try:
                return self._run(text, lang, reference, seed, budget, on_progress,
                                 should_stop)
            except SpeechStageFailed:
                if not self._mtmd.on_gpu:
                    raise
                if not self._retry_projector_on_cpu():
                    raise SpeechUnavailable(
                        "The speech model's projector failed on the GPU and could not "
                        "be reopened on the CPU; the model is unloaded and loads again "
                        "on the next request.") from None
                return self._run(text, lang, reference, seed, budget, on_progress,
                                 should_stop)

    def _reseed_generation_rng(self, seed: int) -> None:
        """Make the projector's generation RNG start from *seed* on the next
        generation call. On the legacy interface the projector reseeds only
        when the seed differs from the one its previous call used, so a request
        that repeats the previous request's seed first runs one code-generation
        call with another seed. On the state interface the helper seeds a new
        generation state for every request, and this does nothing."""
        if self._m.interface != INTERFACE_LEGACY or self._last_gen_seed != seed:
            return
        m = self._m
        inp = m.mtmd_gen_inp_default(self._mtmd._ctx)
        inp.type = _GEN_PROCESS_CODE
        inp.code0 = 0
        zeros = (ctypes.c_float * self._n_embd)()
        inp.embd = ctypes.cast(zeros, ctypes.POINTER(ctypes.c_float))
        inp.seed = (seed ^ 1) & _UINT32_MAX
        out = _GenOutLegacy()
        self._last_gen_seed = None
        if m.mtmd_gen_audio_process(self._mtmd._ctx, ctypes.byref(inp), ctypes.byref(out)) != 0:
            raise SpeechStageFailed("the speech generator could not be reset")
        self._last_gen_seed = int(inp.seed)

    def _retry_projector_on_cpu(self) -> bool:
        self._m.mtmd_helper_gen_audio_free(self._helper)
        self._helper = None
        self._last_gen_seed = None
        if not self._mtmd.retry_on_cpu():
            return False
        self._helper = self._new_helper()
        return True

    def _run(self, text: str, lang: Optional[str], reference: Optional[bytes],
             seed: int, budget: int, on_progress, should_stop) -> SpeechResult:
        m = self._m
        helper = self._helper
        api.llama_memory_clear(self._mem, True)
        self._reseed_generation_rng(seed)
        chain = self._build_chain(seed)
        bitmap = None
        try:
            if reference is not None:
                n = len(reference) // 4
                samples = (ctypes.c_float * n).from_buffer_copy(reference)
                bitmap = m.mtmd_bitmap_init_from_audio(n, samples)
                if not bitmap:
                    raise SpeechInputError("The reference voice could not be prepared.")
            raw = text.encode("utf-8")
            sp = self._sampling
            inp = m.helper_input(seq_id=0, prompt=raw, prompt_len=len(raw),
                                 speaker_ref=bitmap,
                                 lang=(lang or "").encode("ascii"), top_k=sp.top_k,
                                 top_p=projector_top_p(sp.top_p),
                                 seed=seed, out_type=_OUTTYPE_WAV)
            for field, value in _HELPER_INPUT_DEFAULTS:
                if hasattr(inp, field):
                    setattr(inp, field, value)
            if m.mtmd_helper_gen_audio_set_input(helper, ctypes.byref(inp)) != 0:
                raise SpeechStageFailed("the speech prompt could not be prepared")
            if bitmap is not None:
                m.mtmd_bitmap_free(bitmap)
                bitmap = None
            while True:
                if should_stop is not None and should_stop():
                    raise SpeechCancelled()
                left = m.mtmd_helper_gen_audio_step_prompt(helper, _N_BATCH)
                if left < 0:
                    raise SpeechStageFailed("the speech prompt could not be processed")
                if left == 0:
                    break
            sampled = api.llama_sampler_sample(chain, self._ctx, -1)
            h_state = api.llama_get_embeddings_ith(self._ctx, -1)
            if not h_state:
                raise SpeechStageFailed("the speech model produced no hidden state")
            frames = 0
            stop = ctypes.c_bool(False)
            while not stop.value:
                if should_stop is not None and should_stop():
                    raise SpeechCancelled()
                if frames >= budget:
                    raise SpeechBudgetExceeded(
                        f"The model did not finish speaking within {budget} frames "
                        f"(about {budget / FRAMES_PER_SECOND:.0f} s of audio); it may be "
                        "repeating itself. Try again, or with a different seed.")
                h_next = _FloatPtr()
                if m.mtmd_helper_gen_audio_step_gen(
                        helper, int(sampled), h_state, ctypes.byref(h_next),
                        ctypes.byref(stop)) != 0:
                    raise SpeechStageFailed("a speech generation stage failed")
                if not h_next:
                    break
                frames += 1
                h_state = h_next
                if on_progress is not None:
                    on_progress(frames)
                sampled = api.llama_sampler_sample(chain, self._ctx, -1)
            rate = ctypes.c_int32()
            data = ctypes.c_void_p()
            size = ctypes.c_size_t()
            n_samples = ctypes.c_int64()
            if m.mtmd_helper_gen_audio_get_output(
                    helper, ctypes.byref(rate), ctypes.byref(data), ctypes.byref(size),
                    ctypes.byref(n_samples)) != 0 or not data:
                raise SpeechStageFailed("the speech audio could not be decoded")
            wav = ctypes.string_at(data, size.value)
            return SpeechResult(wav=wav, sample_rate=int(rate.value),
                                n_samples=int(n_samples.value), frames=frames, seed=seed)
        finally:
            self._last_gen_seed = seed
            if bitmap is not None:
                m.mtmd_bitmap_free(bitmap)
            api.llama_sampler_free(chain)
            m.mtmd_helper_gen_audio_reset(helper)
            api.llama_memory_clear(self._mem, True)

    def close(self) -> None:
        """Free the helper, the mmproj, the context and the model. Safe to call
        more than once."""
        if self._helper is not None:
            try:
                self._m.mtmd_helper_gen_audio_free(self._helper)
            finally:
                self._helper = None
        if self._mtmd is not None:
            try:
                self._mtmd.free()
            finally:
                self._mtmd = None
        if self._ctx is not None:
            try:
                api.llama_free(self._ctx)
            finally:
                self._ctx = None
        if self._model is not None:
            try:
                api.llama_model_free(self._model)
            finally:
                self._model = None
