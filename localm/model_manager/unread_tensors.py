"""Tensors a model file holds that the loader that reads it does not use.

llama.cpp creates exactly the tensors its architecture defines and refuses a GGUF file
whose tensor table has others ("wrong number of tensors"), without naming them.
transformers builds a model without weights and says which weights in the files it has
no parameter for. Both are asked in a child process of their own, so a file that
crashes or hangs a native parser costs the scan, never the server or a loaded model.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from ..debuglog import logger
from . import exl_layout, media_parts
from .gguf import _fmt_bytes, newer_runtime_need
from .template_lint import (SKIP_BAD_LLAMA, SKIP_NO_LLAMA, SKIP_NO_TRANSFORMERS, SKIP_OLD_LLAMA,
                            SKIP_OLD_TRANSFORMERS, SKIP_UNUSED, from_file)

# Seconds a metadata-only load of a GGUF file may take before it is abandoned.
DRY_LOAD_TIMEOUT = 120
# Seconds a no-weights model build may take before it is abandoned.
HF_DRY_LOAD_TIMEOUT = 300
# Largest working set, in bytes, a metadata-only load of a GGUF file may grow to.
DRY_LOAD_MAX_BYTES = 6 << 30
# Largest working set, in bytes, a no-weights model build may grow to.
HF_DRY_LOAD_MAX_BYTES = 8 << 30
# Seconds a stopped child and everything it started may take, together, to end.
STOP_WAIT = 10.0
# Most tensor names a finding lists.
MAX_LISTED = 20
# How a line ends about a model whose loader cannot be asked which weights it uses.
CANNOT_TELL = "whether it holds weights that nothing uses was not checked, localm has no way to tell"
# Hides every GPU from the child: it reads metadata and needs none.
_NO_GPU_ENV = {"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
               "GGML_VK_VISIBLE_DEVICES": "-1", "ONEAPI_DEVICE_SELECTOR": "none"}
# Tensors outside ``blk.N.`` that a model of any architecture may hold.
_COMMON_TOP_LEVEL = re.compile(
    r"^(token_embd|output|output_norm|rope_freqs|position_embd|token_types|token_embd_norm|"
    r"per_layer_token_embd|per_layer_model_proj|per_layer_proj_norm|altup_|enc\.|dec\.|"
    r"v\.|a\.|mm\.|dense_|cls|pooler)")
_WRONG_COUNT = re.compile(r"wrong number of tensors; expected (\d+), got (\d+)")
_UNKNOWN_TYPE = re.compile(r"Unrecognized model|does not recognize this architecture|model type .* not supported",
                           re.IGNORECASE)
_BLOCK = re.compile(r"^(blk|enc\.blk|dec\.blk)\.(\d+)\.(.+)$")


class Ran(NamedTuple):
    """A child process that finished or was stopped: ``code`` is its exit code (None when it
    was stopped), ``stopped`` says why it was ("" when it finished), ``out`` and ``err`` its
    output and ``peak`` the largest working set seen, in bytes."""
    code: Optional[int]
    stopped: str
    out: str
    err: str
    peak: int = 0


def run_bounded(cmd: list, timeout: float, max_bytes: int, env: Optional[dict] = None) -> Ran:
    """Run *cmd* hidden, stopping it and its children when it runs longer than *timeout*
    seconds or its working set (with its children's) passes *max_bytes*. Never raises for the
    child: a command that cannot start gives ``stopped`` naming why."""
    import psutil

    from .. import install_manifest
    with install_manifest.scratch_folder("localm-dry-load-") as scratch:
        out_path, err_path = Path(scratch, "out"), Path(scratch, "err")
        try:
            with open(out_path, "wb") as out, open(err_path, "wb") as err:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                        env={**os.environ, **(env or {})},
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                stopped = _watch(psutil, proc, timeout, max_bytes)
        except OSError as exc:
            return Ran(None, f"the check could not start ({type(exc).__name__})", "", "")
        read = lambda p: p.read_text(encoding="utf-8", errors="replace")  # noqa: E731
        return Ran(None if stopped[0] else proc.returncode, stopped[0], read(out_path), read(err_path), stopped[1])


def _watch(psutil, proc, timeout: float, max_bytes: int) -> tuple:
    """Wait for *proc*; stop its tree when it ran too long or grew too large. Returns ``(why it
    was stopped or "", the largest working set seen)``."""
    deadline = time.monotonic() + timeout
    peak = 0
    try:
        ps = psutil.Process(proc.pid)
    except psutil.Error:
        proc.wait()
        return "", 0
    while proc.poll() is None:
        try:
            used = sum(p.memory_info().rss for p in [ps, *ps.children(recursive=True)])
        except psutil.Error:
            used = 0
        peak = max(peak, used)
        if used > max_bytes:
            _stop(proc)
            return f"it used more than {max_bytes >> 20} MiB of memory", peak
        if time.monotonic() > deadline:
            _stop(proc)
            return f"it took longer than {int(timeout)} seconds", peak
        time.sleep(0.05)
    return "", peak


def _stop(proc) -> None:
    """End *proc* and everything it started and wait for all of it, at most ``STOP_WAIT`` seconds."""
    from .. import install_manifest
    install_manifest.end_child(proc.pid, STOP_WAIT)
    proc.poll()


class LoaderAnswer(NamedTuple):
    """What the llama.cpp runtime said about one file. ``status`` is:

    ``accepted``      it loads the file;
    ``extra``         it refuses the file for holding more tensors than its architecture reads
                      (``expected`` is the file's count, ``built`` the loader's);
    ``unknown_model`` it needs something newer (an architecture, tokenizer or tensor type it does
                      not know), which says nothing about the file;
    ``scale``         it refuses a weight stored without, or unusable with, a weight scale
                      (``scale`` is ``(tensor, type, missing)``), which localm repairs when it loads
                      the file when ``missing`` is true;
    ``unreadable``    it cannot read the file (a refusal for another reason, a crash, a timeout);
    ``unavailable``   it could not be asked (no runtime, or one that cannot load without weights).

    ``reason`` is the first message of a refusal or why it could not be asked."""
    status: str
    expected: Optional[int] = None
    built: Optional[int] = None
    reason: str = ""
    scale: Optional[tuple] = None
    answered: bool = True


def ask_loader(path) -> LoaderAnswer:
    """What the llama.cpp runtime says about the GGUF file *path*, from a metadata-only load in
    a child process of its own with no GPU, a time limit and a memory limit. Never raises."""
    from localm import selfcmd
    cmd = selfcmd.module_argv("localm.inference.backends.llamacpp._dry_load", str(path))
    ran = run_bounded(cmd, DRY_LOAD_TIMEOUT, DRY_LOAD_MAX_BYTES, _NO_GPU_ENV)
    if ran.stopped:
        return LoaderAnswer("unreadable", reason=f"llama.cpp was stopped while reading it: {ran.stopped}",
                            answered=False)
    if ran.code == 3:
        return LoaderAnswer("unavailable", reason=_first_line(ran.err, "the llama.cpp runtime is not available"),
                            answered=False)
    if "RESULT" not in ran.out:
        return LoaderAnswer("unreadable", reason=f"llama.cpp ended without an answer while reading it "
                                                  f"(exit code {ran.code})", answered=False)
    if '"loaded": true' in ran.out:
        return LoaderAnswer("accepted")
    reason = _refusal_reason(ran.err)
    match = _WRONG_COUNT.search(ran.err)
    if match and int(match.group(1)) > int(match.group(2)):
        return LoaderAnswer("extra", int(match.group(1)), int(match.group(2)), reason)
    from .weight_scale import weight_scale_refusal
    needs = newer_runtime_need(ran.err)
    if needs is not None:
        return LoaderAnswer("unknown_model", reason=f"it needs {needs}")
    scale = weight_scale_refusal(ran.err)
    if scale is not None:
        return LoaderAnswer("scale", reason=reason, scale=(scale.tensor, scale.tensor_type, scale.missing))
    return LoaderAnswer("unreadable", reason=reason)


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


# ``loader_identity`` when no llama.cpp runtime resolves.
NO_LLAMA = "llama.cpp none"


def loader_identity() -> str:
    """What the GGUF answers of this module depend on: the llama.cpp runtime the check loads
    (backend, build, and the size and time of its library), as a short string; ``none`` when no
    runtime resolves. A scan stores it, and a different one means the scan is old. Raises OSError
    when the library of the runtime in use cannot be read."""
    from localm.setup_llama import runtime_in_use_identity
    parts = runtime_in_use_identity()
    if parts is None:
        return NO_LLAMA
    return "llama.cpp " + "/".join("-" if p is None else str(p) for p in parts)


# Ends the loader of a record about an EXL folder whose compressed layers were read as such.
EXL_VIEW = " exl-view"


def transformers_identity() -> str:
    """The installed transformers version, which the answers about a model folder depend on."""
    from importlib import metadata
    try:
        return "transformers " + metadata.version("transformers")
    except metadata.PackageNotFoundError:
        return "transformers -"


def _listed(names: Sequence[str]) -> str:
    shown = ", ".join(map(from_file, names[:MAX_LISTED]))
    return shown + (f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else "")


def check_gguf(path, names: Sequence[str], architecture: Optional[str], report, Finding, severity: str,
               label: Optional[str] = None) -> None:
    """Add to *report* what the runtime says about the tensors of the GGUF file *path* (tensor
    *names* from its header). Four answers are kept apart: tensors the loader does not use
    (``gguf-unread-tensors`` finding, naming those that look unused); a model type the installed
    runtime does not know (``not_judged``: it says nothing about the file); a file the runtime
    cannot read (``incomplete``: the scan does not vouch for it); and a file it accepts
    (``checked``). *label* names the model in the report when *path* is a repaired copy of it. Sets
    ``report.loader`` to the runtime's identity."""
    label = label or path.name
    try:
        report.loader = loader_identity()
    except OSError as exc:
        report.skip(SKIP_BAD_LLAMA, f"{label}: tensors the loader does not use were not checked (the llama.cpp "
                    f"runtime could not be identified: {type(exc).__name__})")
        return
    answer = ask_loader(path)
    if answer.status == "accepted":
        report.checked.append("llama.cpp accepts the tensor table (it uses every tensor in the file)")
    elif answer.status == "extra" and answer.expected is not None and answer.built is not None:
        extra = answer.expected - answer.built
        found = unused_candidates(names)
        hint = (f"; the tensors that look unused: {_listed(found)}" if found
                else "; none of the tensor names stands out, so which ones are unused cannot be told")
        report.findings.append(Finding(
            "gguf-unread-tensors", severity,
            f"this file holds {extra} tensor{'s' if extra != 1 else ''} the {from_file(architecture or 'model')} loader does "
            f"not use, so llama.cpp refuses it (the file lists {answer.expected} tensors, the loader builds "
            f"{answer.built}){hint}"))
    elif answer.status == "unknown_model":
        report.skip(SKIP_OLD_LLAMA, f"{label}: the installed llama.cpp does not know this model type yet "
                    f"({answer.reason}), so which tensors it uses could not be compared; this says "
                    "nothing about the file")
    elif answer.status == "scale" and answer.scale is not None:
        _scale_refusal(path, answer.scale, report)
    elif answer.status == "unavailable":
        report.skip(SKIP_NO_LLAMA if report.loader == NO_LLAMA else SKIP_BAD_LLAMA,
                    f"{label}: tensors the loader does not use were not checked ({answer.reason})")
    else:
        logger.debug("unread tensors: %s could not be read: %s", label, answer.reason)
        report.incomplete.append(f"{label}: the loader could not read this file ({answer.reason})")


def _scale_refusal(path, scale: tuple, report) -> None:
    """Add to *report* what a refusal for a missing or unusable weight scale means. localm adds
    the missing scale values itself when it loads the file (``gguf_scale_repair``), so a file the
    repair can fix loads and is not incomplete: the check of its tensors was not made, and the
    record says so. A refusal the repair cannot fix gets the sentence the load shows."""
    from .weight_scale import ScaleRefusal, refusal_message
    from . import gguf_scale_repair
    from .gguf import split_gguf_parts
    tensor, tensor_type, missing = scale
    note = None
    if missing:
        if split_gguf_parts(path.name) is not None:
            note = "localm cannot repair one part of a split model"
        else:
            try:
                lacking = gguf_scale_repair.weights_missing_scale(path)
            except (gguf_scale_repair.ScaleRepairImpossible, OSError) as exc:
                lacking, note = [], f"localm tried to repair it, but {exc}"
            if lacking:
                report.skip(
                    SKIP_UNUSED, f"{path.name}: llama.cpp refuses this file because {len(lacking)} weights have no scale "
                    "tensor; localm adds the missing scale values when it loads the file, so the tensors it "
                    "uses were not compared for this file (they are once a repaired copy exists)")
                return
    report.incomplete.append(refusal_message(path.name, ScaleRefusal(tensor, tensor_type, missing),
                                             "the installed llama.cpp", note))


class FolderAnswer(NamedTuple):
    """What transformers said about one model folder: ``status`` is ``answered`` (the
    ``unexpected`` weights are the answer), ``failed`` (the model could not be built, ``reason``
    says why) or ``unavailable`` (torch or transformers could not be run, or the check was
    stopped)."""
    status: str
    unexpected: tuple = ()
    reason: str = ""
    auxiliary: tuple = ()
    unused: tuple = ()
    unused_bytes: int = 0


def ask_transformers(folder) -> FolderAnswer:
    """The weight names in the model folder *folder* that its transformers model class has no
    parameter for, from a no-weights model build in a child process of its own with no GPU, a time
    limit and a memory limit. Never raises."""
    import json as _json
    from localm import selfcmd
    cmd = selfcmd.module_argv("localm.inference.backends._hf_dry_load", str(folder))
    ran = run_bounded(cmd, HF_DRY_LOAD_TIMEOUT, HF_DRY_LOAD_MAX_BYTES, _NO_GPU_ENV)
    if ran.stopped:
        return FolderAnswer("stopped", reason=f"transformers was stopped while building it: {ran.stopped}")
    if ran.code == 3:
        return FolderAnswer("unavailable", reason=_first_line(ran.err, "torch or transformers is not installed"))
    for line in reversed(ran.out.splitlines()):
        if line.startswith("RESULT "):
            try:
                said = _json.loads(line[7:])
                return FolderAnswer("answered", tuple(said.get("unexpected_keys", [])),
                                    auxiliary=tuple(said.get("auxiliary_keys", [])),
                                    unused=tuple(said.get("unused_keys", [])),
                                    unused_bytes=int(said.get("unused_bytes", 0)))
            except (ValueError, RecursionError):
                break
        if line.startswith("ERROR "):
            return FolderAnswer("failed", reason=line[6:])
    return FolderAnswer("failed", reason=f"transformers ended without an answer (exit code {ran.code})")


def quantization_method(folder) -> str:
    """The ``quant_method`` the model folder *folder* declares in its ``config.json``
    (:func:`.exl_layout.quant_method`); for a folder that declares none, the EXL method its
    weight files hold (:func:`.exl_layout.method_of_tensors`)."""
    import json as _json
    try:
        config = _json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return ""
    return exl_layout.quant_method(config) or exl_layout.method_of_tensors(folder)


def _check_compressed_layers(folder, method: str, report, Finding, severity: str) -> None:
    """Add to *report* a finding naming the compressed layers of the EXL folder *folder* that
    lack a tensor and the layers missing from a list, or ``incomplete`` when a weight file's header cannot be read."""
    try:
        lacking = exl_layout.incomplete_layers(folder, method)
    except ValueError as exc:
        report.incomplete.append(f"{folder.name}: {exc}")
        return
    if lacking:
        count = len(lacking)
        report.findings.append(Finding(
            "hf-incomplete-layers", severity,
            f"the weight files have {count} place{'s' if count != 1 else ''} where a layer is missing or incomplete: "
            f"{_listed(lacking)}"))


def _unused_names(names: Sequence[str], method: str) -> tuple:
    """*names* without the tensors that make up a compressed layer of an EXL *method*."""
    parts = exl_layout.PARTS.get(method, ())
    return tuple(name for name in names if name.rpartition(".")[2] not in parts)


def check_hf_folder(folder, runs_folder_code: bool, report, Finding, severity: str) -> None:
    """Add to *report* what transformers says about the weights of the model folder *folder*: a
    ``hf-unread-tensors`` finding naming the weights its model class has no parameter for, a
    ``checked`` line when there are none, ``not_judged`` when it cannot be asked (no ``config.json``,
    the folder's own code would have to run, transformers is not installed, or a quantized model
    needs hardware or packages the check does not have) and ``incomplete`` when transformers
    fails on another model. Sets ``report.loader`` to the transformers version."""
    name = folder.name
    method = quantization_method(folder)
    exl = method in exl_layout.METHODS
    if exl:
        _check_compressed_layers(folder, method, report, Finding, severity)
    if not (folder / "config.json").is_file():
        report.skip(SKIP_UNUSED, f"{name}: no config.json, so the weights its loader uses cannot be named")
        return
    if runs_folder_code:
        report.skip(SKIP_UNUSED, f"{name}: its loader is the folder's own code, which the scan does not run, "
                    "so the weights it uses cannot be named")
        return
    report.loader = transformers_identity() + (EXL_VIEW if exl else "")
    answer = ask_transformers(folder)
    if exl:
        answer = answer._replace(unexpected=_unused_names(answer.unexpected, method),
                                 auxiliary=_unused_names(answer.auxiliary, method))
    if answer.status == "unavailable":
        report.skip(SKIP_NO_TRANSFORMERS, f"{name}: weights the loader does not use were not checked ({answer.reason})")
    elif answer.status == "stopped":
        report.incomplete.append(f"{name}: {answer.reason}")
    elif answer.status == "failed" and _UNKNOWN_TYPE.search(answer.reason):
        part = media_parts.hf_media_part(folder)
        if part is not None:
            report.skip(SKIP_UNUSED,
                        f"{name} is {media_parts.part_words(part.model_type, part.part_of)}; {CANNOT_TELL}")
        else:
            report.skip(SKIP_OLD_TRANSFORMERS, f"{name}: the installed transformers does not know this model type yet "
                        f"({answer.reason}), so which weights it uses could not be compared; this says "
                        "nothing about the files")
    elif answer.status == "failed" and method:
        report.skip(SKIP_UNUSED, f"{name}: this model is stored quantized ({from_file(method)}) and the installed "
                    "transformers could not build it here without that quantizer's own hardware or "
                    f"packages ({answer.reason}), so which weights it uses could not be compared; "
                    "this says nothing about the files")
    elif answer.status == "failed":
        report.incomplete.append(f"{name}: transformers could not build this model ({answer.reason})")
    elif answer.unexpected:
        count = len(answer.unexpected)
        report.findings.append(Finding(
            "hf-unread-tensors", severity,
            f"the weight files hold {count} weight{'s' if count != 1 else ''} the model has no place for, so no "
            f"loader uses {'them' if count != 1 else 'it'}: {_listed(answer.unexpected)}"))
    elif not (answer.auxiliary or answer.unused):
        report.checked.append("transformers uses every weight in the files beside the compressed layers (none is "
                              "left over)" if exl else "transformers uses every weight in the files (none is left over)")
    if answer.unused:
        count = len(answer.unused)
        report.checked.append(
            f"{count} weight{'s' if count != 1 else ''}, {_fmt_bytes(answer.unused_bytes)}, belong to other "
            f"parts of this model type or are older stored buffers and are not used here: {_listed(answer.unused)}")
    if answer.auxiliary:
        report.skip(SKIP_UNUSED, f"{name}: {len(answer.auxiliary)} weights belong to the extra next-token "
                    "prediction layers the config declares; transformers does not read them, so they "
                    f"were not compared: {_listed(answer.auxiliary)}")
