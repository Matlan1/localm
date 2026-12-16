"""Tensors a GGUF file holds that the loader does not read.

llama.cpp creates exactly the tensors its architecture defines and refuses a file
whose tensor table has others ("wrong number of tensors"), without naming them. This
module asks the runtime (a metadata-only load in a child process, no weights read)
and, when it refuses for that reason, names the tensors that look unused.
"""
from __future__ import annotations

import re
import subprocess
import sys
from typing import NamedTuple, Optional, Sequence

from ..debuglog import logger

# Seconds a metadata-only load may take before it is abandoned.
DRY_LOAD_TIMEOUT = 120
# Seconds a no-weights model build may take before it is abandoned.
HF_DRY_LOAD_TIMEOUT = 300
# Most tensor names a finding lists.
MAX_LISTED = 20
# Tensors outside ``blk.N.`` that a model of any architecture may hold.
_COMMON_TOP_LEVEL = re.compile(
    r"^(token_embd|output|output_norm|rope_freqs|position_embd|token_types|token_embd_norm|"
    r"per_layer_token_embd|per_layer_model_proj|per_layer_proj_norm|altup_|enc\.|dec\.|"
    r"v\.|a\.|mm\.|dense_|cls|pooler)")
_WRONG_COUNT = re.compile(r"wrong number of tensors; expected (\d+), got (\d+)")
_BLOCK = re.compile(r"^(blk|enc\.blk|dec\.blk)\.(\d+)\.(.+)$")


class LoaderAnswer(NamedTuple):
    """What the runtime said about one file. ``status`` is ``accepted``, ``refused`` or
    ``unavailable`` (the runtime could not be asked); ``expected`` and ``built`` are the
    counts of a "wrong number of tensors" refusal; ``reason`` is the first message of a
    refusal or the reason the runtime could not be asked."""
    status: str
    expected: Optional[int] = None
    built: Optional[int] = None
    reason: str = ""


def ask_loader(path) -> LoaderAnswer:
    """Whether the llama.cpp runtime accepts the GGUF file *path*, from a metadata-only
    load in a child process. Never raises."""
    cmd = [sys.executable, "-m", "localm.inference.backends.llamacpp._dry_load", str(path)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=DRY_LOAD_TIMEOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return LoaderAnswer("unavailable", reason=f"the check could not run ({type(exc).__name__})")
    if done.returncode == 3:
        return LoaderAnswer("unavailable", reason=_first_line(done.stderr, "the llama.cpp runtime is not available"))
    if "RESULT" not in done.stdout:
        return LoaderAnswer("unavailable", reason=f"the check ended without an answer (exit {done.returncode})")
    if '"loaded": true' in done.stdout:
        return LoaderAnswer("accepted")
    match = _WRONG_COUNT.search(done.stderr)
    reason = _refusal_reason(done.stderr)
    if match:
        return LoaderAnswer("refused", int(match.group(1)), int(match.group(2)), reason)
    return LoaderAnswer("refused", reason=reason)


def _first_line(text: str, default: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:200]
    return default


def _refusal_reason(stderr: str) -> str:
    for line in stderr.splitlines():
        if "error loading model" in line or "unknown model architecture" in line:
            return line.split("error loading model:", 1)[-1].strip()[:200]
    return "llama.cpp refused the file"


def unused_candidates(names: Sequence[str]) -> list[str]:
    """The names in *names* that look unused: a per-layer tensor whose name no other
    layer has, or a tensor outside the layout common to every architecture."""
    layers_of: dict[str, set] = {}
    for name in names:
        m = _BLOCK.match(name)
        if m:
            layers_of.setdefault(f"{m.group(1)}.{m.group(3)}", set()).add(int(m.group(2)))
    layer_count = max((len(v) for v in layers_of.values()), default=0)
    out = []
    for name in names:
        m = _BLOCK.match(name)
        if m:
            if layer_count > 1 and len(layers_of[f"{m.group(1)}.{m.group(3)}"]) == 1:
                out.append(name)
        elif not _COMMON_TOP_LEVEL.match(name):
            out.append(name)
    return out


def check_gguf(path, names: Sequence[str], architecture: Optional[str], report, Finding, severity: str) -> None:
    """Add to *report* what the runtime says about the tensors of the GGUF file *path*
    (tensor *names* from its header): a ``gguf-unread-tensors`` finding when it refuses
    the file for holding more tensors than its architecture reads, a ``checked`` line
    when it accepts the file, and a ``not_judged`` line when it cannot say."""
    label = path.name
    answer = ask_loader(path)
    if answer.status == "accepted":
        report.checked.append("llama.cpp accepts the tensor table (no tensor it does not read)")
        return
    if answer.status == "unavailable":
        report.not_judged.append(f"{label}: tensors the loader does not read were not checked "
                                 f"({answer.reason})")
        return
    if answer.expected is not None and answer.built is not None and answer.expected > answer.built:
        extra = answer.expected - answer.built
        found = unused_candidates(names)
        listed = ", ".join(found[:MAX_LISTED]) + (f" and {len(found) - MAX_LISTED} more" if len(found) > MAX_LISTED else "")
        hint = (f"; tensors that look unused: {listed}" if found
                else "; none of the tensor names stands out, so which ones are unused cannot be told")
        report.findings.append(Finding(
            "gguf-unread-tensors", severity,
            f"llama.cpp refuses this file: it holds {extra} more tensor{'s' if extra != 1 else ''} than "
            f"the {architecture or 'model'} architecture reads (the file lists {answer.expected}, the "
            f"loader builds {answer.built}){hint}"))
        return
    logger.debug("unread tensors: %s refused for another reason: %s", label, answer.reason)
    report.not_judged.append(f"{label}: llama.cpp does not load this file ({answer.reason}), so the "
                             "tensors it reads could not be compared with the file's")


class FolderAnswer(NamedTuple):
    """What transformers said about one model folder: ``status`` is ``answered`` (the
    key lists are filled), ``failed`` (the model could not be built, ``reason`` says why)
    or ``unavailable`` (torch or transformers could not be run)."""
    status: str
    unexpected: tuple = ()
    reason: str = ""


def ask_transformers(folder) -> FolderAnswer:
    """The weight names in the model folder *folder* that its transformers model class has
    no parameter for, from a no-weights model build in a child process. Never raises."""
    import json as _json
    cmd = [sys.executable, "-m", "localm.inference.backends._hf_dry_load", str(folder)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                              timeout=HF_DRY_LOAD_TIMEOUT,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return FolderAnswer("unavailable", reason=f"the check could not run ({type(exc).__name__})")
    if done.returncode == 3:
        return FolderAnswer("unavailable", reason=_first_line(done.stderr, "torch or transformers is not installed"))
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("RESULT "):
            try:
                return FolderAnswer("answered", tuple(_json.loads(line[7:]).get("unexpected_keys", [])))
            except ValueError:
                break
        if line.startswith("ERROR "):
            return FolderAnswer("failed", reason=line[6:])
    return FolderAnswer("unavailable", reason=f"the check ended without an answer (exit {done.returncode})")


def check_hf_folder(folder, runs_folder_code: bool, report, Finding, severity: str) -> None:
    """Add to *report* what transformers says about the weights of the model folder *folder*:
    a ``hf-unread-tensors`` finding naming the weights its model class has no parameter for,
    a ``checked`` line when there are none, and a ``not_judged`` line when the folder cannot be
    asked (no ``config.json``, or the folder's own code would have to run)."""
    name = folder.name
    if not (folder / "config.json").is_file():
        report.not_judged.append(f"{name}: no config.json, so the weights its loader reads cannot be named")
        return
    if runs_folder_code:
        report.not_judged.append(f"{name}: its loader is the folder's own code, which the scan does not run, "
                                 "so the weights it reads cannot be named")
        return
    answer = ask_transformers(folder)
    if answer.status == "unavailable":
        report.not_judged.append(f"{name}: weights the loader does not read were not checked ({answer.reason})")
    elif answer.status == "failed":
        report.not_judged.append(f"{name}: transformers could not build this model ({answer.reason}), so the "
                                 "weights it reads could not be named")
    elif answer.unexpected:
        shown = answer.unexpected[:MAX_LISTED]
        more = f" and {len(answer.unexpected) - MAX_LISTED} more" if len(answer.unexpected) > MAX_LISTED else ""
        report.findings.append(Finding(
            "hf-unread-tensors", severity,
            f"the weight files hold {len(answer.unexpected)} weight{'s' if len(answer.unexpected) != 1 else ''} the "
            f"model has no place for and no loader reads: {', '.join(shown)}{more}"))
    else:
        report.checked.append("transformers reads every weight in the files (none is left unused)")
