# SPDX-License-Identifier: AGPL-3.0-or-later
"""llama.cpp's refusal of a model file whose quantised tensors do not fit its
weight-scale rules (NVFP4 and FP8 weights need a scale tensor), and the message
localm shows when it stands: localm repairs a missing scale tensor itself
(``model_manager.gguf_scale_repair``), so the message appears only for a file
that repair cannot fix."""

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


def refusal_message(file_name: str, refusal: ScaleRefusal, runtime: str,
                    repair_note: Optional[str] = None) -> str:
    """The text for a model *file_name* that *runtime* (a phrase naming the
    llama.cpp in use) refused for *refusal*: what is wrong with the file and
    what fixes it. *repair_note*, when given, says why localm's own repair of a
    missing scale tensor did not help; without it the text says localm cannot
    repair this refusal."""
    if refusal.missing:
        what = (f"its {refusal.tensor_type} tensor {refusal.tensor} is stored without "
                f"the weight scale that current llama.cpp releases require for that "
                f"type")
    else:
        what = (f"its tensor {refusal.tensor} is stored as {refusal.tensor_type}, "
                f"which current llama.cpp releases cannot use for that tensor")
    repair = (f" {repair_note}." if repair_note
              else " localm cannot repair this.")
    return (f"{file_name} cannot be loaded by {runtime}: {what}.{repair} Ask the "
            f"publisher for a version re-converted with a current llama.cpp, or use "
            f"another file of the same model (another quantisation).")
