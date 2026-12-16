# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed numbers of the ACE-Step v1 pipeline."""

import math

RATE = 44100
STRIDE = 8 * 512
OUT_RATE = 48000
RESAMPLE_UP = 160
RESAMPLE_DOWN = 147

STEPS = 60
MAX_STEPS = 200
GUIDANCE = 15.0
MAX_GUIDANCE = 100.0
SIGMA_SHIFT = 3.0
OMEGA = 0.9 + 0.2 / (1 + math.exp(-1.0))

LATENT_SCALE = 0.1786
LATENT_SHIFT = -1.9091
MEL_SCALE = 14.0
MEL_SHIFT = -11.0

VOCODER_TILE = 448
VOCODER_CONTEXT = 32
HOP = 512

MIN_DURATION_S = 3.0
MAX_DURATION_S = 240.0
MAX_LYRIC_TOKENS = 4096

DCAE_BYTES_PER_FRAME = 12 * 1024 ** 2
VRAM_MARGIN = 0.70
MIN_WINDOW = 64
MAX_WINDOW = 96
WINDOW_STEP = 32
DCAE_OVERLAP = 64
MEL_PER_FRAME = 8
MIOPEN_FIND_MODE = "FAST"

TRAINING_LANGUAGES = (
    "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv",
    "vi", "ar", "he", "nl", "zh", "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca",
    "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk", "sw", "zu", "lv", "te", "bg",
    "lt", "kk", "is", "ur", "la",
)
