# SPDX-License-Identifier: AGPL-3.0-or-later
"""llama.cpp's refusal of a model file whose quantised tensors do not fit its
weight-scale rules (NVFP4 and FP8 weights need a scale tensor), and the message
localm shows for it. The tensors and their scales are part of the file, so only
a re-converted file loads."""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

# llama.cpp's loader errors for a quantised tensor and its "<tensor>.scale"
# companion. Bounded classes keep a match linear in the text's length.
_MISSING_SCALE_RE = re.compile(
    r"tensor '([^'\r\n]{1,200})' of type (\w{1,32}) requires a weight scale, "
    r"but '[^'\r\n]{1,200}' is missing")
_NO_SCALE_RE = re.compile(
    r"tensor '([^'\r\n]{1,200})' takes no weight scale, so type (\w{1,32}) is not supported")


class ScaleRefusal(NamedTuple):
    """What llama.cpp refused: *missing* is True for a tensor of a type that
    needs a weight scale the file does not have, False for a tensor whose
    stored type cannot be used with a scale at all."""
    tensor: str
    tensor_type: str
    missing: bool


def weight_scale_refusal(reason: str) -> Optional[ScaleRefusal]:
    """The tensor *reason* (a native load error's text) says llama.cpp refused
    for its weight scale, else None."""
    match = _MISSING_SCALE_RE.search(reason)
    if match:
        return ScaleRefusal(match.group(1), match.group(2), True)
    match = _NO_SCALE_RE.search(reason)
    if match:
        return ScaleRefusal(match.group(1), match.group(2), False)
    return None


def refusal_message(file_name: str, refusal: ScaleRefusal, runtime: str) -> str:
    """The text for a model *file_name* that *runtime* (a phrase naming the
    llama.cpp in use) refused for *refusal*: what is wrong with the file and
    that a re-converted file, or another file of the model, is the fix."""
    if refusal.missing:
        what = (f"its {refusal.tensor_type} tensor {refusal.tensor} is stored without "
                f"the weight scale that current llama.cpp releases require for that "
                f"type")
    else:
        what = (f"its tensor {refusal.tensor} is stored as {refusal.tensor_type}, "
                f"which current llama.cpp releases cannot use for that tensor")
    return (f"{file_name} cannot be loaded by {runtime}: {what}. This is a property "
            f"of the model file; localm cannot repair it. Ask the publisher for a "
            f"version re-converted with a current llama.cpp, or use another file "
            f"of the same model (another quantisation).")
