# SPDX-License-Identifier: AGPL-3.0-or-later
"""Active self-checks, as a callable core no surface owns.

Five ACTIVE probes - checks that go and try the thing rather than read a version
string. This module holds the probes; ``localm/cli/doctor.py`` renders them for
a terminal and ``localm/plugins/gui/routes/doctor.py`` renders them for a
browser, so neither surface has to parse the other's output.

The five:

  llama_lib      a provisioned llama library that EXISTS but is 0 bytes or
                 truncated, plus rocBLAS/hipBLASLt kernel data missing next to
                 a library that loads fine (the silent one - chat works and the
                 crash arrives on the first GEMM)
  native_abi     the struct-layout self-check against the actual DLL
  worker_spawn   a real multiprocessing "spawn" round trip (a plain subprocess
                 probe passes when this is broken)
  venv           a real ``-m venv`` plus a pip-landed check
  hf_backend     torch and transformers import and transformers' lazy classes
                 really resolve (`import transformers` can succeed while every
                 model load dies), in a worker spawned the way a model load
                 spawns one

The narrower reads a surface already has - VRAM, the GPU list, the installed
backend, plugin pip extras, the Python version, package versions - are NOT here.
They have GUI equivalents already, and duplicating them would create a second
source of truth.

NOTHING IN THIS MODULE PRINTS, and nothing here imports click or rich: a caller
renders findings, and a caller that cannot render markup (a JSON route) must not
have to strip it. Findings carry plain text plus the two decorations the
terminal renderer needs (an inline ``note``, indented ``hints``), so the CLI
renders markup and the GUI shows the same sentences without it.

NOTHING HERE IMPORTS TORCH IN THE CALLING PROCESS. ``check_hf_backend`` imports
torch and transformers in a worker spawned the way an HF model load spawns one,
the only place the answer means anything: an import that works in the caller
can fail in that worker (GitHub issue #1989). That also keeps the import out of
a process holding llama.cpp's native runtime, where on this project's Windows +
AMD ROCm build it is the known-doomed DLL-identity conflict (see
VramSizingMixin._free_total_vram_bytes).

A server still runs the set through ``run_report_isolated``, in a child
interpreter: the checks spawn processes and can take minutes, and a terminal
``localm doctor`` run is a fresh process too, which keeps the two answers
comparable.
"""

from __future__ import annotations

import json
import os
import multiprocessing as mp
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

from localm import selfcmd

# Status vocabulary, shared by findings, checks and the aggregate verdict.
OK = "ok"
WARN = "warn"
FAIL = "fail"
SKIPPED = "skipped"
# Only ever the aggregate: the run itself could not be completed, which is a
# different fact from every check passing.
ERROR = "error"

# Worst-first, so the aggregate is a max over this. SKIPPED sits below OK: a
# check that did not run neither drags a clean report down nor lifts a failing
# one up.
_SEVERITY = {SKIPPED: 0, OK: 1, WARN: 2, FAIL: 3, ERROR: 4}

# The prefix ``run_report_isolated`` scans the child's stdout for: one parseable
# line, so nothing else the child prints is mistaken for the result.
JSON_PREFIX = "LOCALM_DIAGNOSTICS:"
# One line per check as the child starts it, so a surface can say which check is
# in flight. A separate prefix from the result, which arrives once at the end.
PROGRESS_PREFIX = "LOCALM_DIAGNOSTICS_PROGRESS:"


@dataclass(frozen=True)
class Finding:
    """One line a check produced.

    ``text`` is a whole sentence in plain prose. ``note`` is a short
    parenthetical the terminal prints dim on the same line (a struct layout, a
    captured reason); ``hints`` are extra lines printed dim underneath. Both are
    kept apart from ``text`` so a non-terminal surface can lay them out its own
    way instead of unpicking markup.
    """

    status: str
    text: str
    note: str = ""
    hints: tuple = ()
    # True for a line that only informs (an acknowledged finding, a partly
    # checked model): its status is OK, and the terminal prints the information
    # symbol rather than the green tick.
    info: bool = False
    # What the page shows in place of ``note`` and ``hints``, whose commands belong to a
    # terminal: ``kind`` (a key of ``_SCAN_LINES`` in settings.js), ``text`` (in place of the
    # line's own) and ``box``, what folds out: ``[{"text": ..., "names": [...]}, ...]``, either
    # key may be missing. A line on one model has ``model`` as well: the ``names``, ``ids`` and
    # ``path`` it had in the registry at the scan; its ``text`` follows "model NAMES: ".
    page: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        out: dict = {"status": self.status, "text": self.text}
        if self.note:
            out["note"] = self.note
        if self.info:
            out["info"] = True
        if self.hints:
            out["hints"] = list(self.hints)
        if self.page:
            out["page"] = self.page
        return out

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        return cls(status=str(d.get("status") or WARN),
                   text=str(d.get("text") or ""),
                   note=str(d.get("note") or ""),
                   hints=tuple(str(h) for h in (d.get("hints") or ())),
                   info=d.get("info") is True,
                   page=dict(d.get("page") or {}))


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict plus every line it produced.

    ``findings`` may be EMPTY: a check that did not run produces no finding
    lines. ``summary`` still says why.
    """

    key: str
    label: str
    status: str
    summary: str
    findings: tuple = field(default_factory=tuple)

    @property
    def healthy(self) -> bool:
        """True only for a clean pass. A warning is not a pass: callers use this
        to decide whether it is safe to load-test the runtime, and a truncated
        library must answer no."""
        return self.status == OK

    def as_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "status": self.status,
                "summary": self.summary,
                "findings": [f.as_dict() for f in self.findings]}

    @classmethod
    def from_dict(cls, d: dict) -> CheckResult:
        return cls(key=str(d.get("key") or ""), label=str(d.get("label") or ""),
                   status=str(d.get("status") or WARN),
                   summary=str(d.get("summary") or ""),
                   findings=tuple(Finding.from_dict(f)
                                  for f in (d.get("findings") or ())))


@dataclass(frozen=True)
class DiagnosticsReport:
    """Every check plus the one-word aggregate a compact surface leads with."""

    checks: tuple = field(default_factory=tuple)
    verdict: str = OK
    # Set only when verdict is ERROR: the run could not be completed, and this
    # says why. The only field that can contradict the checks.
    error: str = ""

    def as_dict(self) -> dict:
        out: dict = {"verdict": self.verdict,
                     "checks": [c.as_dict() for c in self.checks]}
        if self.error:
            out["error"] = self.error
        return out

    @classmethod
    def from_dict(cls, d: dict) -> DiagnosticsReport:
        return cls(checks=tuple(CheckResult.from_dict(c)
                                for c in (d.get("checks") or ())),
                   verdict=str(d.get("verdict") or WARN),
                   error=str(d.get("error") or ""))


def _worst(statuses) -> str:
    """The most severe status present, or SKIPPED when there is nothing."""
    worst = SKIPPED
    for s in statuses:
        if _SEVERITY.get(s, 0) > _SEVERITY.get(worst, 0):
            worst = s
    return worst


def _result(key: str, label: str, findings, *, summary: str = "",
            status: str = "") -> CheckResult:
    """Assemble a CheckResult from its findings.

    The summary defaults to the first finding that carries the check's OWN
    verdict, not simply the first finding: ``check_llama_lib`` reports a green
    "found" line and then the BLAS failures underneath it, so leading with
    findings[0] would hand a compact surface the reassuring half of a failure.
    """
    findings = tuple(findings)
    status = status or _worst(f.status for f in findings)
    if not summary:
        lead = next((f for f in findings if f.status == status),
                    findings[0] if findings else None)
        if lead is not None:
            summary = lead.text + (f" ({lead.note})" if lead.note else "")
    return CheckResult(key=key, label=label, status=status, summary=summary,
                       findings=findings)


# Every bound a single isolated run can spend. The outer deadline has to fit
# around their sum; test_diagnostics_core asserts that arithmetic rather than the
# literals.
PROBE_TIMEOUT_S = 120.0        # the ABI probe's own subprocess
VENV_TIMEOUT_S = 60.0          # `-m venv`
VENV_PIP_TIMEOUT_S = 30.0      # the follow-up `-m pip --version`
SPAWN_REPLY_TIMEOUT_S = 20.0   # waiting for the spawned child's one message
SPAWN_JOIN_TIMEOUT_S = 5.0     # one join of a spawned child: the spawn check
                               # joins twice (once after terminate), the HF
                               # probe up to three times (once more after kill)
HF_PROBE_TIMEOUT_S = 120.0     # the HF probe's worker, start to verdict: its
                               # startup, `import torch` + `import transformers`
                               # and the lazy classes, on a cold filesystem
# Headroom for everything with no timeout of its own: interpreter startup and
# the localm import.
UNBOUNDED_HEADROOM_S = 120.0


# What the opt-in model scan may add to a run without reporting progress. It
# reads every registered model, so the whole scan has no fixed bound: each
# progress report it sends starts this allowance again.
MODEL_SCAN_ALLOWANCE_S = 600.0


def worst_case_run_seconds(scan_models: bool = False, *,
                           self_checks: bool = True) -> float:
    """Every bounded step's ceiling of the self-checks (when *self_checks* is
    true), plus headroom for the unbounded ones, plus the model scan's allowance
    when *scan_models* is true."""
    total = UNBOUNDED_HEADROOM_S
    if scan_models:
        total += MODEL_SCAN_ALLOWANCE_S
    if self_checks:
        total += (PROBE_TIMEOUT_S + VENV_TIMEOUT_S + VENV_PIP_TIMEOUT_S
                  + SPAWN_REPLY_TIMEOUT_S + 2 * SPAWN_JOIN_TIMEOUT_S
                  + HF_PROBE_TIMEOUT_S + 3 * SPAWN_JOIN_TIMEOUT_S)
    return total


def run_probe_subprocess(code: str, prefix: str, *,
                         timeout: float = PROBE_TIMEOUT_S) -> Optional[dict]:
    """Run *code* in a fresh subprocess and parse the one stdout line starting
    with *prefix* as JSON, e.g. ``"GPU_PROBE:{...}"``.

    Returns None on ANY failure (timeout, crash, no matching line). That None is
    load-bearing and callers must keep it distinct from a parsed result: it means
    the probe never reported, which is a different fact from the probe running
    and saying it could not check. See ``check_native_abi``.
    """
    try:
        r = subprocess.run(selfcmd.code_argv(code),
                           capture_output=True, text=True, timeout=timeout)
        line = next((ln for ln in (r.stdout or "").splitlines()
                     if ln.startswith(prefix)), "")
        return json.loads(line[len(prefix):]) if line else None
    except Exception:
        return None


# ------------------------------------------------------------------ #
#  1. The provisioned llama library, and its BLAS kernel data          #
# ------------------------------------------------------------------ #

# A genuine llama.dll/.so is multiple MB. 64 KiB is a generous floor that still
# rejects 0/1-byte stubs and tiny placeholders.
TINY_LIB_BYTES = 64 * 1024

_LIB_LABEL = "llama.cpp library"


def _blas_findings(binary_dir) -> list:
    """Report a ROCm/HIP install whose BLAS kernel data is missing.

    A found-and-loadable llama.dll is NOT the same as a usable install. rocBLAS
    resolves its GPU-arch GEMM kernels at runtime from a data directory next to
    the DLL, so an install can pass every check above with ZERO kernels and then
    hard-crash the native process (uncatchable from Python) the first time a
    workload dispatches through Tensile - the embedder's batch encode.

    That state is reachable two ways, and this catches both: a provision that
    copied the library and dropped its data, and a provision interrupted
    part-way (a locked file on a machine with the runtime open).

    FAIL rather than WARN, because the failure it predicts is a hard process
    crash, and because the remedy is one command."""
    from localm.setup_llama import blas_kernel_problems
    return [Finding(FAIL, f"{p} - GPU matrix ops will crash the native "
                          f"process; re-run 'localm setup-llama --force'")
            for p in blas_kernel_problems(binary_dir)]


_KERNELS_LABEL = "GPU kernels"


def check_gpu_kernels(find_binary_dir: Optional[Callable] = None) -> Optional[CheckResult]:
    """Does the ROCm/HIP runtime localm loads carry GPU kernels for every card
    the HIP runtime reports in this machine that llama.cpp loads models on
    (``_gpu_targets.used_cards``: an integrated GPU only when there is no
    discrete one). An unused integrated GPU without kernels is a hint line under
    OK. When the HIP runtime did not say whether a card is integrated, its
    architecture name decides (``hwdetect.AMD_INTEGRATED_ARCHS``) and a hint line
    says so. None when
    that runtime has no ggml-hip library (another backend, or nothing
    provisioned) or the HIP runtime reports no card.

    A runtime built for another card family (after a GPU swap) loads, lists the
    card as a device, and aborts the process at the first kernel launch ("device
    kernel image is invalid"). FAIL names the cards and the command that installs
    the runtime for them; WARN when the cards could not be read. The library is
    read off the filesystem and the cards are asked in a child interpreter, so
    this check loads nothing itself. *find_binary_dir* as for
    :func:`check_llama_lib`, whose ``LLAMA_CPP_LIB`` rule it follows."""
    if find_binary_dir is None:
        from localm.config import find_binary_dir as _fbd
        find_binary_dir = _fbd
    binary_dir = find_binary_dir()
    override = _llama_cpp_lib_override()
    if override and override[0] is not None:
        binary_dir = override[0]
    if not binary_dir:
        return None
    from localm.inference.backends.llamacpp._gpu_targets import (cards_and_kernels,
                                                                 is_integrated,
                                                                 setup_command,
                                                                 used_cards)
    from localm.card_code import unfit_cards
    from localm.setup_llama import HipLibrariesError, card_family
    try:
        found = cards_and_kernels(Path(binary_dir))
    except (HipLibrariesError, OSError) as e:
        return _result("gpu_kernels", _KERNELS_LABEL, [Finding(
            WARN, f"could not check that the ROCm runtime has kernels for your GPU: {e}")])
    except Exception as e:  # noqa: BLE001 - reported as the warning below
        return _result("gpu_kernels", _KERNELS_LABEL, [Finding(
            WARN, f"could not check that the ROCm runtime has kernels for your GPU: "
                  f"{type(e).__name__}: {e}")])
    if found is None or not found[0]:
        return None
    cards, have = found
    used = used_cards(cards)
    missing = [a for a in used if a not in have]
    if missing:         # one beside a card with kernels is left out of every load
        out = {c.chip for c in unfit_cards(card_family.engine(Path(binary_dir)), ask=True)}
        used, missing = ([a for a in found if a not in out] for found in (used, missing))
    unused = list(dict.fromkeys(c.arch for c in cards
                                if c.arch not in used and c.arch not in have))
    guessed = list(dict.fromkeys(
        f"{c.arch} ({'integrated' if is_integrated(c) else 'discrete'})"
        for c in cards if c.integrated is None))
    hints = [f"{a}: no kernels in this runtime; an integrated GPU, not used for models "
             f"while a discrete GPU is present" for a in unused]
    if guessed:
        hints.append("the HIP runtime did not report which GPUs are integrated; taken from "
                     f"the architecture name: {', '.join(guessed)}")
    if not missing:
        return _result("gpu_kernels", _KERNELS_LABEL, [Finding(
            OK, f"the ROCm runtime has kernels for your GPU ({', '.join(used)})",
            hints=tuple(hints))])
    return _result("gpu_kernels", _KERNELS_LABEL, [Finding(
        FAIL, f"the ROCm runtime has no GPU kernels for your GPU ({', '.join(missing)}); "
              f"it was built for {', '.join(sorted(have))}, so a model load on this GPU "
              f"aborts. Install the runtime for your card with: {setup_command(missing)}",
        hints=tuple(hints[len(unused):]))])


def check_llama_lib(find_binary_dir: Optional[Callable] = None) -> CheckResult:
    """Is a provisioned llama library present, non-empty and complete.

    Existence alone is not health: a zeroed or truncated llama.dll exists but
    cannot load, and a rocBLAS install can ship the library without the kernel
    data it resolves at runtime. Both are read off the filesystem, so this check
    loads nothing and cannot crash.

    ``find_binary_dir`` is injected rather than imported so ``doctor`` can pass
    the accessor it resolved from ``localm.cli`` at call time (which is what
    tests monkeypatch); the default is the real one.

    When ``LLAMA_CPP_LIB`` is set and supplies the library, that folder is the
    one checked, since it is the one localm loads. When it is set but does not
    supply the library, the result carries a warning finding saying it is
    ignored, and its status and summary stay those of the library that is used.
    """
    if find_binary_dir is None:
        from localm.config import find_binary_dir as _fbd
        find_binary_dir = _fbd
    label = _LIB_LABEL
    binary_dir = find_binary_dir()
    override = _llama_cpp_lib_override()
    if override and override[0] is not None:
        binary_dir = override[0]
    override_findings = ([Finding(WARN, override[1])]
                         if override and override[0] is None else [])
    result = _check_lib_in(binary_dir, label)
    if not override_findings:
        return result
    return _result("llama_lib", label, override_findings + list(result.findings),
                   summary=result.summary, status=result.status)


def _llama_cpp_lib_override():
    """``(folder, None)`` when ``LLAMA_CPP_LIB`` supplies the llama library
    (the folder localm loads it from), ``(None, text)`` when it is set but is
    ignored, *text* saying so, or None when it is not set. Never raises."""
    explicit = os.environ.get("LLAMA_CPP_LIB")
    if not explicit:
        return None
    try:
        from localm.setup_llama import runtime_in_use
        use = runtime_in_use()
    except Exception as e:  # noqa: BLE001 - reported as the reason below.
        return None, (f"LLAMA_CPP_LIB={explicit} could not be checked ({e}); "
                      "the folder shown below may not be the one localm loads")
    if use.get("source") == "LLAMA_CPP_LIB" and use.get("dir"):
        return Path(use["dir"]), None
    return None, (f"LLAMA_CPP_LIB={explicit} does not hold the llama library; it is "
                  "ignored and the runtime below is used")


def _check_lib_in(binary_dir, label) -> CheckResult:
    """``check_llama_lib`` for the folder *binary_dir* (None: not found)."""
    if not binary_dir:
        return _result("llama_lib", label, [Finding(
            FAIL, "llama binary dir not found - GGUF backend unavailable")])
    dll_names = ["llama.dll", "llama.so", "libllama.so", "libllama.dylib", "llama"]
    found_dll = next(
        (binary_dir / d for d in dll_names if (binary_dir / d).exists()),
        None,
    )
    if not found_dll:
        files = [f.name for f in binary_dir.iterdir() if f.is_file()][:8]
        return _result("llama_lib", label, [Finding(
            WARN, f"binary dir found ({binary_dir}) but no llama .dll/.so/.dylib - "
                  f"contents: {files}")])
    try:
        size = found_dll.stat().st_size
    except OSError as e:
        return _result("llama_lib", label, [Finding(
            FAIL, f"{found_dll.name} in {binary_dir} cannot be "
                  f"read (corrupt?): {e}")])
    if size == 0:
        return _result("llama_lib", label, [Finding(
            FAIL, f"{found_dll.name} in {binary_dir} is empty "
                  f"(0 bytes) - corrupt; re-run 'localm setup-llama'")])
    if size < TINY_LIB_BYTES:
        return _result("llama_lib", label, [Finding(
            WARN, f"{found_dll.name} found in {binary_dir} but "
                  f"is suspiciously small ({size} bytes, expected multiple MB) "
                  f"- it may be truncated/corrupt")])
    findings = [Finding(OK, f"{found_dll.name} found in {binary_dir}")]
    findings.extend(_blas_findings(binary_dir))
    return _result("llama_lib", label, findings)


# ------------------------------------------------------------------ #
#  2. Native ABI self-check                                            #
# ------------------------------------------------------------------ #

_ABI_PROBE_CODE = (
    "import json;"
    "from localm.inference.backends.llamacpp._abi import abi_report;"
    "v=abi_report();"
    "print('ABI_RESULT:'+json.dumps("
    "{'status':v.status,'detail':v.detail,'failures':v.failures[:3],"
    "'layout':v.layout,'context_layout':v.context_layout}))"
)

_ABI_LABEL = "Native ABI"


def check_native_abi() -> CheckResult:
    """Native ABI self-check (struct layout vs the actual DLL). Runs in a
    SUBPROCESS (like setup-llama's load test) so a broken/incompatible DLL can
    never crash the caller, and so the GPU runtime is loaded out-of-process."""
    # Kept separately from the `or {}` fallback below: None means the probe never
    # ran, which is a different fact from the probe running and reporting that it
    # could not check.
    abi_raw = run_probe_subprocess(_ABI_PROBE_CODE, "ABI_RESULT:")
    abi = abi_raw or {}
    status = abi.get("status", "unchecked")
    # Which of the two llama_model_params layouts was selected: upstream
    # reordered that struct in place at an unchanged size, so this is the only
    # externally visible sign of which runtime generation is installed.
    layout = abi.get("layout") or ""
    context_layout = abi.get("context_layout") or ""
    layout_bits = ", ".join(
        s for s in (f"model params {layout}" if layout else "",
                    f"context params {context_layout}" if context_layout else "")
        if s)
    if status == "ok":
        return _result("native_abi", _ABI_LABEL, [Finding(
            OK, "native ABI: struct layout matches this build",
            note=layout_bits)])
    if status == "mismatch":
        return _result("native_abi", _ABI_LABEL, [Finding(
            FAIL, "native ABI MISMATCH - the runtime's struct "
                  "layout differs from this build; loading is refused to avoid "
                  "memory corruption. Run 'localm setup-llama --force'.",
            hints=tuple(str(f) for f in abi.get("failures", [])))])
    if status == "skipped":
        return _result("native_abi", _ABI_LABEL, [Finding(
            WARN, "native ABI check skipped (LOCALM_SKIP_ABI_CHECK set)")])
    # abi_report() populates detail on every path it can return from, so a
    # hardcoded default reason is reachable only when the probe did not run at
    # all.
    if abi_raw is None:
        detail = ("the ABI probe did not run - it timed out, crashed, or "
                  "printed no result")
    else:
        detail = abi.get("detail") or "no reason reported"
    return _result("native_abi", _ABI_LABEL,
                   [Finding(WARN, "native ABI not verified", note=detail)])


# ------------------------------------------------------------------ #
#  3. The isolated worker process                                      #
# ------------------------------------------------------------------ #

_SPAWN_LABEL = "Worker process spawn"


def _worker_spawn_probe(conn) -> None:
    """Target of the spawn self-check below - runs ONLY in the spawned child.
    Module-level (not a closure): the "spawn" start method re-imports the
    target by its module path + name in the child, which only works for a
    plain top-level function. Does nothing but confirm it started; the point
    is proving the spawn ITSELF works, not anything the child does afterward."""
    from localm._mp_spawn import prepare_localm_process
    prepare_localm_process("doctor spawn probe")
    try:
        conn.send("ok")
    finally:
        conn.close()


# Environment switches that make a worker fail or stop on purpose. Product code
# reads each one; tests set them. See test_every_fault_switch_is_listed.
FAULT_SWITCH_VARIABLES = (
    "LOCALM_GGUF_FAULT_FOR_TEST",
    "LOCALM_GGUF_FORCE_LOAD_CANCEL_FOR_TEST",
    "LOCALM_HF_FAULT_FOR_TEST",
    "LOCALM_EMBEDDER_FAULT_FOR_TEST",
    "LOCALM_SPEECH_FAULT_FOR_TEST",
    "LOCALM_SDCPP_FAULT_FOR_TEST",
    "LOCALM_VOICE_FAULT_FOR_TEST",
)


def fault_switch_findings(environ=None) -> list:
    """One WARN finding per variable of ``FAULT_SWITCH_VARIABLES`` set to a
    non-empty value in *environ* (default ``os.environ``), else an empty
    list."""
    env = os.environ if environ is None else environ
    return [Finding(WARN, f"{name} is set: worker processes started from this "
                          "environment fail on purpose (a switch for localm's own tests)",
                    hints=(f"Remove {name} from the environment and start localm "
                           "again.",))
            for name in FAULT_SWITCH_VARIABLES if env.get(name)]


def check_worker_spawn() -> CheckResult:
    """Verify localm can actually spawn its isolated worker process - the SAME
    ``multiprocessing.get_context("spawn")`` mechanism every GGUF model load and
    the voice/STT engine depend on (see localm/_mp_spawn.py).

    The native-ABI and GPU-probe checks isolate via a PLAIN subprocess
    (``run_probe_subprocess``), a different code path: that proves the native
    library loads and computes correctly, but it does NOT exercise
    multiprocessing's own spawn machinery, which on Windows redirects the
    child's executable under conditions a renamed launcher (LocaLM.exe) can
    break, so every GGUF load fails with "[WinError 2] The system cannot find
    the file specified" while every other check stays green."""
    label = _SPAWN_LABEL
    try:
        from localm._mp_spawn import ensure_spawn_uses_venv_python
        ensure_spawn_uses_venv_python()
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = mp.Pipe(duplex=False)
        proc = ctx.Process(target=_worker_spawn_probe, args=(child_conn,), daemon=True)
    except Exception as e:
        # Setup itself failed (e.g. the fix helper or Pipe() errored) - rarer
        # and genuinely different from a spawn failure, so it gets its own line.
        return _result("worker_spawn", label, [Finding(
            FAIL, f"background worker spawn check errored: {e}"),
            *fault_switch_findings()])

    reply = None
    error_detail = None
    try:
        proc.start()
        got_reply = parent_conn.poll(SPAWN_REPLY_TIMEOUT_S)
        reply = parent_conn.recv() if got_reply else None
        proc.join(SPAWN_JOIN_TIMEOUT_S)
        if proc.is_alive():
            proc.terminate()
            proc.join(SPAWN_JOIN_TIMEOUT_S)
    except Exception as e:
        # proc.start() can raise directly rather than the child ever running.
        # Treated the same as "no reply" so every failure reads as one verdict.
        error_detail = str(e)

    if reply == "ok":
        return _result("worker_spawn", label, [Finding(
            OK, "background worker spawn: OK "
                "(model loads and voice transcription use this)"),
            *fault_switch_findings()])
    detail = f" ({error_detail})" if error_detail else ""
    return _result("worker_spawn", label, [Finding(
        FAIL, f"background worker spawn FAILED{detail} - GGUF "
              "model loads and voice transcription will fail even though the "
              "runtime above checks out"),
        *fault_switch_findings()])


# ------------------------------------------------------------------ #
#  4. Nested venv creation                                             #
# ------------------------------------------------------------------ #

_VENV_LABEL = "Nested venv creation"


def check_venv_creation() -> CheckResult:
    """Verify localm can actually create a nested venv via ``-m venv`` using
    ``real_base_python()`` - the SAME mechanism the managed-ComfyUI installer
    depends on (managed_comfy_fresh.py). Creates and immediately discards a
    throwaway venv under a temp dir; never touches LOCALM_HOME or any real
    install.

    A DIFFERENT code path from the worker-spawn check above (that exercises
    multiprocessing's spawn machinery; this exercises stdlib venv's own
    basename-matching plus its mandatory ensurepip bootstrap), so a managed
    ComfyUI setup failing with "[WinError 2]" is invisible without it.

    Also probes that pip actually landed inside the new venv: ``-m venv`` can
    report success - return code 0, the interpreter file present - while its own
    mandatory ensurepip bootstrap silently failed (a base Python with ensurepip
    stripped, or a broken install). The managed-ComfyUI installer pip-installs
    into a venv it just created with no ``--without-pip`` fallback, so a
    pip-less venv reads as doctor-green right up until provisioning fails deep
    inside with an opaque "No module named pip"."""
    import tempfile
    from pathlib import Path

    from localm._mp_spawn import real_base_python

    label = _VENV_LABEL
    venv_python = real_base_python() or sys.executable
    ok = False
    detail = ""
    pip_ok = True
    pip_detail = ""
    try:
        with tempfile.TemporaryDirectory(prefix="localm-doctor-venv-") as tmp:
            dest = Path(tmp) / "probe-venv"
            r = subprocess.run(
                selfcmd.module_argv("venv", str(dest), python=str(venv_python)),
                capture_output=True, text=True, timeout=VENV_TIMEOUT_S)
            expected = dest / ("Scripts/python.exe" if sys.platform == "win32"
                               else "bin/python3")
            ok = r.returncode == 0 and expected.is_file()
            if not ok:
                tail = (r.stderr or r.stdout or "").strip().splitlines()
                detail = tail[-1] if tail else ""
            else:
                pr = subprocess.run(
                    selfcmd.module_argv("pip", "--version", python=str(expected)),
                    capture_output=True, text=True, timeout=VENV_PIP_TIMEOUT_S)
                pip_ok = pr.returncode == 0
                if not pip_ok:
                    tail = (pr.stderr or pr.stdout or "").strip().splitlines()
                    pip_detail = tail[-1] if tail else ""
    except Exception as e:
        return _result("venv", label, [Finding(
            FAIL, f"venv-creation check errored: {e}")])

    if ok and pip_ok:
        return _result("venv", label, [Finding(
            OK, "venv creation: OK (the managed-ComfyUI installer uses this)")])
    if ok and not pip_ok:
        return _result("venv", label, [Finding(
            FAIL, "venv creation FAILED"
                  + (f" ({pip_detail})" if pip_detail else "")
                  + " - the venv was created but has no working pip; managed ComfyUI "
                    "setup ('localm comfy setup') will fail even though the runtime "
                    "above checks out")])
    return _result("venv", label, [Finding(
        FAIL, "venv creation FAILED"
              + (f" ({detail})" if detail else "")
              + " - managed ComfyUI setup ('localm comfy setup') will fail even "
                "though the runtime above checks out")])


# ------------------------------------------------------------------ #
#  5. The HF (transformers) backend, actually usable                   #
# ------------------------------------------------------------------ #

_HF_LABEL = "HF (transformers) backend"

# What an HF model load imports, in the order it imports them.
_HF_PACKAGES = ("torch", "transformers")

# The lazily imported classes hf.py loads models through. Resolving them is the
# test, not importing transformers; see check_hf_backend.
_HF_LAZY_CLASSES = ("AutoTokenizer", "AutoProcessor", "AutoModelForCausalLM")

# The longest root-cause message the probe sends back. Real ones are a line or
# two; this keeps a pathological one from swamping the report.
_HF_PROBE_MESSAGE_MAX = 1000

# How often the wait for the probe's next message checks whether the worker is
# still alive.
_HF_PROBE_POLL_S = 0.25

# Where every HF-backend finding was established. It is the point of the check:
# a model loads in such a worker, never in the process that runs doctor.
_HF_WHERE = "in a spawned model worker"


def _hf_packages_missing() -> str:
    """Why the HF backend counts as absent, or "" when both of its packages are
    present.

    Looked up, never imported: importing them in this process is what
    ``check_hf_backend`` exists not to do. A package this process already holds
    counts as present, and a None entry in ``sys.modules`` (import blocked)
    counts as absent. A lookup that raises is no evidence of absence, so the
    worker gets to say what is wrong."""
    import importlib.util
    for name in _HF_PACKAGES:
        try:
            found = importlib.util.find_spec(name) is not None
        except Exception:
            found = True
        if not found:
            return (f"{name} is not installed - the HF backend is optional "
                    "(torch + transformers)")
    return ""


def _root_cause(exc: BaseException) -> BaseException:
    """The bottom of *exc*'s ``__cause__``/``__context__`` chain.

    transformers' lazy loader re-raises a failed submodule import as a generic
    ModuleNotFoundError chained onto the real cause, and that can repeat several
    layers deep, so what a caller catches names a wrapper rather than the fault.
    A chain that loops back on itself ends at its last new link."""
    root = exc
    seen = {id(root)}
    while True:
        nxt = root.__cause__ or root.__context__
        if nxt is None or id(nxt) in seen:
            return root
        root = nxt
        seen.add(id(root))


def _hf_backend_probe(conn) -> None:
    """Target of ``check_hf_backend``'s worker - runs ONLY in the spawned child,
    and module-level for the same reason as ``_worker_spawn_probe``.

    Starts the way the real HF worker starts (the shared
    ``_hf_runner.prepare_worker_process``), then does what a model load does
    first: import torch, import transformers, resolve the lazy classes.

    Sends ``("step", name)`` before each step, so a parent that never hears back
    can still say where the worker hung or died, then one verdict: ``("ok",)``
    or ``("error", step, type name, message)`` naming the root cause. Only
    strings cross the pipe: an exception from torch or transformers need not
    survive pickling."""
    import importlib

    step = ""

    def begin(name: str) -> None:
        nonlocal step
        step = name
        conn.send(("step", name))

    try:
        begin("worker startup")
        from localm.inference.backends._hf_runner import prepare_worker_process
        prepare_worker_process()
        begin("import torch")
        importlib.import_module("torch")
        begin("import transformers")
        transformers = importlib.import_module("transformers")
        for name in _HF_LAZY_CLASSES:
            begin(f"transformers.{name}")
            getattr(transformers, name)
    except Exception as e:
        root = _root_cause(e)
        conn.send(("error", step, type(root).__name__,
                   str(root)[:_HF_PROBE_MESSAGE_MAX]))
    else:
        conn.send(("ok",))
    finally:
        conn.close()


def _reap(proc, *, grace: float) -> None:
    """See *proc* gone: *grace* seconds to exit by itself, then terminate, then
    kill, each followed by a bounded join. Never raises: it runs on the way out
    of a check that must still report."""
    try:
        if grace > 0:
            proc.join(grace)
        if proc.is_alive():
            proc.terminate()
            proc.join(SPAWN_JOIN_TIMEOUT_S)
        if proc.is_alive():
            proc.kill()
            proc.join(SPAWN_JOIN_TIMEOUT_S)
    except Exception:
        pass


def _run_hf_backend_probe(timeout: float) -> dict:
    """Run ``_hf_backend_probe`` in a worker spawned the way the HF backend
    spawns its own (``ensure_spawn_uses_venv_python`` and the "spawn" context,
    as in ``HFRunner._spawn``), and say what came of it.

    Returns ``{"outcome": ..., "step": ...}``, where ``step`` is the last step
    the worker announced ("" if none), plus, per outcome:

      ok         nothing more
      error      ``type`` and ``message``: the root cause of the failed step
      died       ``exitcode``: the worker exited without a verdict
      timeout    nothing more: no verdict within *timeout*, and it was killed
      unstarted  ``message``: the worker could not be started

    Waits at most *timeout* for the verdict and then reaps the worker in bounded
    joins, so a hung import costs doctor a bounded wait, never a hang. This
    process holds both ends of the pipe throughout, so a dead worker shows up
    through ``is_alive()`` and never as a read that blocks."""
    import time

    from localm._mp_spawn import ensure_spawn_uses_venv_python

    parent_conn = child_conn = None
    try:
        ensure_spawn_uses_venv_python()
        ctx = mp.get_context("spawn")
        parent_conn, child_conn = mp.Pipe(duplex=False)
        proc = ctx.Process(target=_hf_backend_probe, args=(child_conn,),
                           name="localm-doctor-hf-probe", daemon=True)
        proc.start()
    except Exception as e:
        for conn in (parent_conn, child_conn):
            if conn is not None:
                conn.close()
        return {"outcome": "unstarted", "step": "",
                "message": f"{type(e).__name__}: {e}"}

    step = ""
    verdict = None
    timed_out = False
    deadline = time.monotonic() + timeout
    try:
        while verdict is None:
            wait = min(max(deadline - time.monotonic(), 0.0), _HF_PROBE_POLL_S)
            if parent_conn.poll(wait):
                msg = parent_conn.recv()
                if msg[0] == "step":
                    step = msg[1]
                else:
                    verdict = msg
            elif not proc.is_alive():
                # Whatever it sent before exiting is still in the pipe.
                if not parent_conn.poll():
                    break
            elif time.monotonic() >= deadline:
                timed_out = True
                break
    finally:
        # Only a worker that has answered is left to exit by itself. Any other
        # one, hung or abandoned by an interrupted wait, is stopped at once.
        _reap(proc, grace=SPAWN_JOIN_TIMEOUT_S if verdict is not None else 0.0)
        parent_conn.close()
        child_conn.close()

    if verdict is not None and verdict[0] == "ok":
        return {"outcome": "ok", "step": step}
    if verdict is not None:
        _, step, type_name, message = verdict
        return {"outcome": "error", "step": step, "type": type_name,
                "message": message}
    if timed_out:
        return {"outcome": "timeout", "step": step}
    return {"outcome": "died", "step": step, "exitcode": proc.exitcode}


def _hf_probe_findings(probe: dict, timeout: float) -> list:
    """What ``_run_hf_backend_probe``'s report says about the backend."""
    outcome = probe.get("outcome")
    step = probe.get("step") or ""
    unusable = ("HF backend (transformers) is installed but UNUSABLE - every HF "
                "model load will fail: ")
    if outcome == "ok":
        return [Finding(OK, "HF backend (transformers): AutoTokenizer / "
                            "AutoProcessor / AutoModelForCausalLM load OK",
                        note=_HF_WHERE)]
    if outcome == "error":
        hints = ()
        if step.startswith("import "):
            # Where someone will check next, and where it works (#1989).
            hints = (f"HF models load in a separate worker process, so this can "
                     f"fail even where `{step}` works in a terminal",)
        return [Finding(FAIL, unusable + f"{probe.get('type')}: "
                                          f"{probe.get('message')}",
                        note=f"{step}, {_HF_WHERE}", hints=hints)]
    if outcome == "died":
        from localm._mp_spawn import describe_exit_code
        where = f"during {step}" if step else "while starting"
        return [Finding(FAIL, unusable + f"a spawned model worker died {where} "
                                         f"(exit code "
                                         f"{describe_exit_code(probe.get('exitcode'))})")]
    if outcome == "timeout":
        what = f"get past {step}" if step else "start"
        return [Finding(WARN, "HF backend (transformers) not verified - a "
                              f"spawned model worker did not {what} within "
                              f"{int(timeout)}s and was stopped",
                        hints=("an HF model load may hang at the same point",))]
    return [Finding(FAIL, unusable + "a model worker could not be started "
                                     f"({probe.get('message')})")]


def check_hf_backend(torch_mod: Any = None, transformers_mod: Any = None, *,
                     skip_reason: str = "", resolved: bool = False
                     ) -> CheckResult:
    """Prove the HF (transformers) backend is actually USABLE, not merely
    importable, in the process a model actually loads in.

    ``localm/inference/backends/hf.py`` loads models through
    ``transformers.AutoTokenizer`` / ``AutoProcessor`` / ``AutoModelForCausalLM``,
    which transformers resolves through a LAZY module: ``import transformers``
    only sets up that machinery, and a heavy submodule (e.g. distributed/fsdp)
    is imported for real only on the FIRST attribute access that needs it. So
    ``import transformers`` can succeed - and a package-version line reports a
    clean version - while every one of those classes is dead.

    Concretely: transformers 5.14 hard-imports fsdp on the tokenizer path, which
    needs ``torch._C._distributed_c10d`` - absent from the pinned ROCm/Windows
    torch build - so EVERY HF model load dies at "loading processor..." while a
    package-version check reports both packages OK (see
    tests/test_gpu_extra_pins.py for the version-pin guard this backs up with a
    functional one).

    NOT IN THIS PROCESS. A model loads in an isolated worker (``_hf_runner``),
    which on Windows runs as the BASE interpreter with the venv handed over only
    as ``sys.path`` (see ``localm/_mp_spawn.py``), so an import that works here
    can fail there: an Intel XPU torch imported fine in the server and died in
    every worker with ``[WinError 126]`` (GitHub issue #1989). The imports and
    the class lookups therefore run in a worker spawned the same way and started
    by the same code (``_hf_runner.prepare_worker_process``), with a bounded wait
    and the worker killed past it (``_run_hf_backend_probe``).

    *resolved* says the caller already knows whether the two packages are there,
    and a None handle means absent. ``doctor`` passes the handles its own package
    check produced. They count only as presence: nothing is resolved on them,
    because this process is not where a model loads. A standalone run leaves
    *resolved* False, and presence is looked up without importing anything.

    Produces NO findings when the backend is absent: an optional backend that is
    not installed is not a fault, and the terminal has always stayed silent about
    it. The reason still reaches ``summary`` for a surface that shows a row per
    check."""
    if not resolved and torch_mod is None and transformers_mod is None:
        skip_reason = _hf_packages_missing()
        present = not skip_reason
    else:
        present = torch_mod is not None and transformers_mod is not None
    if not present:
        return CheckResult(
            key="hf_backend", label=_HF_LABEL, status=SKIPPED,
            summary=skip_reason or ("not installed - the HF backend is optional "
                                    "(torch + transformers)"),
            findings=())
    # One read, so the wait and the finding that reports it agree.
    timeout = HF_PROBE_TIMEOUT_S
    try:
        probe = _run_hf_backend_probe(timeout)
    except Exception as e:  # noqa: BLE001 - a check that errors still reports
        return _result("hf_backend", _HF_LABEL, [Finding(
            WARN, "HF backend (transformers) not verified - the check itself "
                  "errored", note=f"{type(e).__name__}: {e}")])
    return _result("hf_backend", _HF_LABEL, _hf_probe_findings(probe, timeout))


# ------------------------------------------------------------------ #
#  6. Model integrity (opt-in)                                         #
# ------------------------------------------------------------------ #

MODEL_SCAN_KEY = "model_integrity"
MODEL_SCAN_LABEL = "Model integrity scan"
# ``Finding.page["kind"]`` of the only line of a scan that could not be made.
SCAN_FAILED = "failed"


def check_model_integrity(on_progress: Optional[Callable] = None, again: str = "") -> CheckResult:
    """Scan every registered model file and folder for hidden
    data and a poisoned chat template (``model_scan.scan_registered``; a stored
    result whose files are unchanged is reused). The lines come worst first: a
    failure per model with a high-severity finding; a warning per model with only
    medium findings, per model whose scan could not check everything, for
    registered models whose files are not there and for a llama.cpp runtime the scan
    could not ask; an information line per model whose findings the user
    acknowledged; one OK line for all models with nothing found, which counts
    those checked only in part; information lines saying which checks those did not
    get, and which registered models are of a kind the scan does not cover.
    *on_progress* is ``scan_registered``'s. With *again*, the name of a model, only that one is
    read, anew under every name of its file; the others are shown by their stored results. Its
    line says ``again`` in the ``model`` of its page, and it has one when nothing was found, too.

    NOT part of ``CHECK_KEYS``: it reads every registered model, so it runs only
    when a caller asks for it (``localm doctor --scan-models``, the GUI's
    "Run model scan")."""
    try:
        from localm.config import load_registry
        from localm.model_manager import model_scan
        fresh = model_scan.scan_registered(model_scan.names_to_scan_again(again), use_stored=False,
                                           on_progress=on_progress) if again else []
        read = {name for names, _path, _rec in fresh for name in names}
        rows = model_scan.scan_registered(use_stored=True, only_stored=bool(again), on_progress=on_progress)
        if again:
            rows = sorted(fresh + [row for row in rows if not read & set(row[0])], key=lambda row: row[0][0])
        registry = load_registry()
        uncovered = model_scan.not_covered()
        missing = model_scan.not_found()
    except Exception as e:  # noqa: BLE001 - a check must not fail the run; surface why.
        return _result(MODEL_SCAN_KEY, MODEL_SCAN_LABEL, [Finding(
            WARN, "could not scan the registered models for hidden data",
            note=f"{type(e).__name__}: {e}", page={
                "kind": SCAN_FAILED,
                "text": f"could not scan the registered models for hidden data ({type(e).__name__}: {e})"})])
    failed: list = []
    warned: list = []
    kept: list = []
    partly: list = []
    unread: list = []
    clean: list = []
    ok = ok_partly = 0
    for names, path, rec in rows:
        if not rec:
            unread.append(names[0])
            continue
        label = ", ".join(names)
        verdict = rec.get("verdict")
        count = rec.get("finding_count", 1)
        model = {"names": list(names), "path": str(path),
                 "ids": [e["id"] for n in names if isinstance(e := registry.get(n), dict) and e.get("id")],
                 **({"again": True} if read & set(names) else {})}
        found = [f.get("message", "") for f in
                 sorted(rec.get("findings") or [], key=lambda f: f.get("severity") != "high")]
        whole = (found + ([f"and {count - len(found)} more"] if count > len(found) else [])
                 + [f"not checked: {model_scan.without_quoted_commands(_without_name(names, path, note))}"
                    for note in rec.get("incomplete") or []])
        if verdict == "findings" and rec.get("acknowledged"):
            text = (f"{_count(count, 'integrity finding')} kept as {'it is' if count == 1 else 'they are'} "
                    f"(acknowledged {rec['acknowledged']})")
            kept.append(Finding(OK, f"model {label}: {text}", note=f"localm scan {names[0]} shows them", info=True,
                                page=_page("kept", model, text, whole)))
        elif verdict == "findings":
            first = (rec.get("findings") or [{}])[0].get("message", "")
            medium = rec.get("severity") == "medium"
            text = f"the integrity scan found {_count(count, 'thing') + ' to check' if medium else _count(count, 'problem')}: "
            line = Finding(WARN if medium else FAIL, f"model {label}: {text}{first}", hints=(f"details and what to do: localm scan {names[0]}; keep it as it "
                     f"is: localm scan {names[0]} --keep-anyway",),
                page=_page("check" if medium else "problem", model, text + (found or [""])[0]
                           + ("; not everything could be checked" if rec.get("incomplete") else ""),
                           whole if len(whole) > 1 else []))
            (warned if medium else failed).append(line)
        elif verdict == "incomplete":
            whole = [_without_name(names, path, note) for note in rec.get("incomplete") or []]
            text = "the integrity scan could not check everything: "
            shown = [model_scan.without_quoted_commands(note) for note in whole]
            why = _why_incomplete(shown)
            warned.append(Finding(
                WARN, f"model {label}: {text}{_why_incomplete(whole)}", hints=(f"details: localm scan {names[0]}",),
                page=_page("incomplete", model, text + why, shown if why != "; ".join(shown) else [])))
        else:
            if "again" not in model:
                ok += 1
                ok_partly += verdict == "partial"
            else:
                text = "nothing found" + (", checked only in part" if verdict == "partial" else "")
                clean.append(Finding(OK, f"model {label}: {text}", page=_page("clean", model, text, [])))
            if verdict == "partial":
                partly.append((names[0], _skipped_checks(names, path, rec)))
    if missing:
        text = f"{_models(len(missing))} not checked, because the files were not found"
        warned.append(Finding(WARN, f"{text}: {', '.join(missing)}", page=_page_names("missing", text, missing)))
    if unread:
        text = f"{_count(len(unread), 'other model')} {'has' if len(unread) == 1 else 'have'} not been checked yet"
        warned.append(Finding(WARN, f"{text}: {', '.join(unread)}", page=_page_names("models", text, unread)))
    others = bool(failed or warned or kept or clean)
    warned += _runtime_not_asked(partly)
    findings = failed + warned + kept + clean
    if ok:
        findings.append(Finding(OK, _nothing_found(ok, ok_partly, others)
                                + ("" if failed or warned or _can_be_helped(partly) else " Nothing to do.")))
    findings += _checks_not_made(partly)
    if uncovered:
        text = (f"{_count(len(uncovered), 'model')} {'is' if len(uncovered) == 1 else 'are'} of a kind the "
                "scan does not check")
        findings.append(Finding(OK, text, note=", ".join(uncovered), info=True,
                                page=_page_names("models", text, uncovered)))
    if not findings:
        findings.append(Finding(
            OK, "model integrity: no registered model has files to scan", info=True))
    return _result(MODEL_SCAN_KEY, MODEL_SCAN_LABEL, findings)


def _page(kind: str, model: dict, text: str, lines: list) -> dict:
    """``Finding.page`` of the line *text* on one *model*; *lines* fold out."""
    return {"kind": kind, "model": model, "text": text, "box": [{"text": line} for line in lines]}


def _page_names(kind: str, text: str, models: list) -> dict:
    """``Finding.page`` of the line *text* on *models*: it names up to ``_NAMED``, more fold out."""
    if len(models) <= _NAMED:
        return {"kind": kind, "text": f"{text}: {', '.join(models)}"}
    return {"kind": kind, "text": text + ".", "box": [{"names": models}]}


def _page_reasons(models: list) -> dict:
    """``Finding.page`` of a line on several *models* (name and reason each): every reason
    folds out once with the names it holds for, the one with the most names first."""
    groups: dict = {}
    for name, reason in models:
        groups.setdefault(reason, []).append(name)
    return {"kind": "models", "box": [{"text": reason, "names": names} for reason, names in
                                      sorted(groups.items(), key=lambda g: -len(g[1]))]}


def _count(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _models(count: int) -> str:
    return _count(count, "model") + (" was" if count == 1 else " were")


def _nothing_found(count: int, partly: int, others: bool) -> str:
    """The line on the *count* models with nothing found, *partly* of them checked only in
    part. *others* says that lines on other models stand above it."""
    models = _count(count, "other model" if others else "model")
    if not partly:
        return f"nothing found in {models}."
    return f"nothing found in {models}, {'' if count == 1 else f'{partly} of them '}checked only in part."


# The longest reason of an unfinished scan the overview shows whole, and how many reasons it names.
_WHY_CHARS = 120
_WHY_SHOWN = 3
# The most models a line on a check that was not made names; more are counted.
_NAMED = 3


def _without_name(names: list, path, note: str) -> str:
    """*note* without the model's own name, or its file's, and the colon in front."""
    own = [f"{n}: " for n in (*names, getattr(path, "name", "")) if n]
    return next((note[len(o):] for o in own if note.startswith(o)), note)


def _why_incomplete(notes: list) -> str:
    """The first ``_WHY_SHOWN`` of *notes*, each as one short sentence: when it is longer than
    ``_WHY_CHARS``, without the parentheses at its end, then cut there. ``localm scan`` shows
    them whole."""
    short = []
    for note in notes[:_WHY_SHOWN]:
        if len(note) > _WHY_CHARS:
            note = _without_last_parentheses(note)
        short.append(note if len(note) <= _WHY_CHARS else note[:_WHY_CHARS].rstrip() + "...")
    more = len(notes) - _WHY_SHOWN
    return "; ".join(short) + (f"; and {more} more" if more > 0 else "")


def _without_last_parentheses(text: str) -> str:
    """*text* without the parentheses, and all in them, that end it; *text* when none do."""
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        depth += (text[i] == ")") - (text[i] == "(")
        if depth <= 0:
            return text[:i].rstrip() if i < len(text) - 1 else text
    return text


def _skipped_checks(names: list, path, rec: dict) -> dict:
    """The ``skipped`` codes of the partly checked model *rec*, each with the reason, which
    leaves out the model's own name and what the line on that check says already."""
    from localm.model_manager import model_scan, template_lint as codes
    from localm.model_manager.unread_tensors import CANNOT_TELL
    notes = rec.get("not_judged") or []
    out: dict = {}
    skipped = rec.get("skipped") or [codes.SKIP_UNUSED] * max(len(notes), 1)
    for code, note in zip(skipped, [*notes, *[""] * len(skipped)], strict=False):
        note = _without_name(names, path, note).removesuffix(f"; {CANNOT_TELL}")
        for own in (*names, getattr(path, "name", "")):
            note = note.removeprefix(f"{own} is ").removeprefix(f"{own} ") if own else note
        note = model_scan.without_quoted_commands(note)
        out[code] = f"{out[code]}; {note}" if out.get(code) else note
    return out


def _runtime_not_asked(partly: list) -> list:
    """A warning when some models did not get a check because this install's llama.cpp runtime is
    missing or could not be used. *partly* has the name and the ``_skipped_checks`` of each
    partly checked model."""
    from localm.model_manager import template_lint as codes
    out = []
    for code, kind, why, hint in (
            (codes.SKIP_NO_LLAMA, "runtime-missing", "is not installed",
             "install it: localm setup-llama; then run the scan again"),
            (codes.SKIP_BAD_LLAMA, "runtime-broken", "could not be used", "what is wrong with it: localm doctor")):
        names = [name for name, skipped in partly if code in skipped]
        if names:
            out.append(Finding(
                WARN, f"{_models(len(names))} not checked for weights that nothing uses, because the "
                      f"llama.cpp runtime {why}", hints=(hint,), page={"kind": kind, "box": [{"names": names}]}))
    return out


def _can_be_helped(partly: list) -> bool:
    """Whether some of *partly* lack a check that a newer llama.cpp, or a working transformers, would make."""
    from localm.model_manager import template_lint as codes
    return any(codes.SKIP_OLD_LLAMA in skipped or codes.SKIP_NO_TRANSFORMERS in skipped for _name, skipped in partly)


def _checks_not_made(partly: list) -> list:
    """The information lines on checks the partly checked models did not get because localm
    cannot make them; on the page the models of each fold out by reason, and the last line's hint
    says how to see them in a terminal, unless all are named. *partly* has the name and the
    ``_skipped_checks`` of each."""
    from localm.model_manager import template_lint as codes
    out = []
    all_named = True

    def _lacking(code: str) -> list:
        return [(name, skipped[code]) for name, skipped in partly if code in skipped]

    if models := _lacking(codes.SKIP_UNUSED):
        all_named = False
        out.append(("checked in part: for image, video and music models, projectors and a few other kinds "
                    "localm cannot tell whether a file holds weights that nothing uses.", models))
    for code, loader, helps in (
            (codes.SKIP_OLD_LLAMA, "llama.cpp", " An update of localm can bring a newer llama.cpp."),
            (codes.SKIP_OLD_TRANSFORMERS, "transformers", "")):
        if models := _lacking(code):
            one = len(models) == 1
            all_named = all_named and len(models) <= _NAMED
            who = (f"{', '.join(name for name, _why in models)} {'was' if one else 'were'}"
                   if len(models) <= _NAMED else _models(len(models)))
            out.append((f"{who} not checked for weights that nothing uses, because the installed {loader} does not "
                        f"support {'it' if one else 'them'} yet.{helps}", models))
    if models := _lacking(codes.SKIP_NO_TRANSFORMERS):
        all_named = False
        out.append((f"{_models(len(models))} not checked for weights that nothing uses, because transformers "
                    "is not installed or could not be used.", [(name, "") for name, _why in models]))
    formats = [(name, sorted(c[len(codes.SKIP_FORMAT):] for c in skipped if c.startswith(codes.SKIP_FORMAT)))
               for name, skipped in partly]
    if models := [(name, ", ".join(own)) for name, own in formats if own]:
        all_named = False
        out.append((f"some weights of {_count(len(models), 'model')} were not searched for hidden data: localm has no "
                    f"check for their format ({', '.join(sorted({f for _name, own in formats for f in own}))}).", models))
    lines = [Finding(OK, text, info=True, page=_page_reasons(models)) for text, models in out]
    if not all_named:
        lines[-1] = replace(lines[-1], hints=("which ones: localm list, column Scan; more about one: localm scan NAME",))
    return lines


# ------------------------------------------------------------------ #
#  The set                                                             #
# ------------------------------------------------------------------ #

# In the order a report reads best: the library first, then what it can be asked,
# then the two process-level probes, then the optional backend. The CLI prints
# them in this order.
CHECK_LABELS = {
    "llama_lib":    _LIB_LABEL,
    "native_abi":   _ABI_LABEL,
    "worker_spawn": _SPAWN_LABEL,
    "venv":         _VENV_LABEL,
    "hf_backend":   _HF_LABEL,
}
CHECK_KEYS = tuple(CHECK_LABELS)


def skipped_native_abi() -> CheckResult:
    """The ABI check's stand-in when there is no healthy library to check.

    Its own named result rather than an omission: a surface that renders one row
    per check must be able to say the row was not run and why, and a missing row
    reads as a check that passed."""
    return CheckResult(
        key="native_abi", label=_ABI_LABEL, status=SKIPPED,
        summary="not checked - there is no healthy llama.cpp library to check "
                "against",
        findings=())


def run_checks(on_check_start: Optional[Callable] = None, *,
               scan_models: bool = False, self_checks: bool = True, scan_again: str = "") -> list:
    """Run all five active checks in THIS process and return their results,
    plus the model integrity scan as a sixth when *scan_models* is true.
    With *self_checks* false the five are not run and the scan is the only
    result. *scan_again* is the *again* of the scan. Raises ValueError when both are off.

    ``check_native_abi`` is skipped, not run, when the library is not healthy:
    load-testing a runtime already known to be truncated tells nobody anything
    and costs a 120s subprocess timeout. That is the same ordering ``doctor``
    has always used.

    *on_check_start*, when given, is called as
    ``(key, label, done, total)`` immediately BEFORE each check, where ``done``
    is how many have actually finished. Reported before rather than after so a
    watching surface can name the check that is currently taking the time, and
    so ``done`` is never a number nothing has earned yet. A callback that raises
    must not cost the caller its report, so it is guarded - but the failure is
    logged rather than swallowed.

    See the module docstring before calling this from a long-lived process: it
    spawns processes and can take minutes.
    """
    if not self_checks and not scan_models:
        raise ValueError("nothing to run: self_checks and scan_models are both off")
    results: list = []
    keys = ((CHECK_KEYS if self_checks else ())
            + ((MODEL_SCAN_KEY,) if scan_models else ()))
    labels = {**CHECK_LABELS, MODEL_SCAN_KEY: MODEL_SCAN_LABEL}
    total = len(keys)

    def _starting(index: int) -> None:
        if on_check_start is None:
            return
        key = keys[index]
        try:
            on_check_start(key, labels[key], len(results), total)
        except Exception as e:  # noqa: BLE001 - progress must never lose a report
            try:
                from localm.debuglog import logger as _dbg
                _dbg.debug("diagnostics: progress callback failed for %s: %r",
                           key, e)
            except Exception:
                pass

    if self_checks:
        _starting(0)
        lib = check_llama_lib()
        results.append(lib)
        _starting(1)
        results.append(check_native_abi() if lib.healthy else skipped_native_abi())
        _starting(2)
        results.append(check_worker_spawn())
        _starting(3)
        results.append(check_venv_creation())
        _starting(4)
        results.append(check_hf_backend())
    if scan_models:
        _starting(len(results))
        said: list = [None]

        def _scanning(name, index, count, done, total_bytes) -> None:
            percent = done * 100 // total_bytes if total_bytes else 100
            label = f"{MODEL_SCAN_LABEL}: {name} ({index}/{count}), {percent // 5 * 5}%"
            if label != said[0] and on_check_start is not None:
                said[0] = label
                try:
                    on_check_start(MODEL_SCAN_KEY, label, len(results), total)
                except Exception:  # noqa: BLE001 - a progress line never costs the scan.
                    pass

        results.append(check_model_integrity(on_progress=_scanning, again=scan_again))
    return results


def verdict(checks) -> str:
    """The aggregate for a surface that leads with one word.

    NOT a claim about the machine as a whole: it aggregates these five checks
    and nothing else, so a caller must say WHICH checks it ran rather than
    render it as "everything is fine"."""
    return _worst(c.status for c in checks) or OK


def build_report(checks) -> DiagnosticsReport:
    checks = tuple(checks)
    return DiagnosticsReport(checks=checks, verdict=verdict(checks))


def run_report(on_check_start: Optional[Callable] = None, *,
               scan_models: bool = False,
               self_checks: bool = True, scan_again: str = "") -> DiagnosticsReport:
    """Run the checks ``run_checks`` selects in THIS process and aggregate."""
    return build_report(run_checks(on_check_start, scan_models=scan_models,
                                   self_checks=self_checks, scan_again=scan_again))


# The child command. ``-c`` rather than ``-m localm.diagnostics``: multiprocessing's
# "spawn" re-imports the parent's __main__ in the child, and with ``-m`` that would
# re-run this module for every spawn the worker-spawn check performs. A ``-c`` main
# has no spec and no __file__, so multiprocessing skips that.
_CHILD_CODE = "import localm.diagnostics as d; d.main_json()"
# The argument of the child that names the model to read anew.
_SCAN_AGAIN = "--scan-again="


def run_report_isolated(*, timeout: Optional[float] = None,
                        on_progress: Optional[Callable] = None,
                        scan_models: bool = False,
                        self_checks: bool = True, scan_again: str = "",
                        on_start: Optional[Callable] = None) -> DiagnosticsReport:
    """Run the checks in a FRESH child interpreter and parse its one JSON line.

    This is what a server surface must use, for two reasons:

      * ``check_venv_creation`` takes up to 90 seconds, and ``check_worker_spawn``
        and ``check_hf_backend`` start processes; none of that belongs on a
        request path.
      * a terminal ``localm doctor`` is itself a fresh process, so this is the
        only way the two surfaces can be expected to agree.

    *scan_models* adds the model integrity scan as a sixth check (the child is
    started with ``--scan-models``). *self_checks* false leaves out the five
    active checks (``--no-self-checks``). *scan_again* names the one model to read anew.
    *on_start* gets the child process.

    *on_progress* is called as ``(key, label, done, total)`` each time the child
    starts a check, so a caller can report which one is in flight rather than
    show two minutes of nothing.

    A child that times out, crashes or prints nothing parseable yields an ERROR
    verdict naming what happened - never an empty report, which would render as
    a clean bill of health.

    Read line by line rather than with ``subprocess.run`` because progress that
    only arrives at the end is not progress. That costs the built-in timeout, so
    a watchdog timer kills the child at the deadline and the read loop ends when
    its stdout closes. NOTE what the kill does NOT reach: the child's own
    grandchildren (the ABI probe, the venv probe). Each of those carries its own
    shorter timeout (120s, 60s, 30s), so they self-terminate rather than leak
    indefinitely. The HF probe's worker also dies with the child, through the
    parent-death watchdog every HF worker installs.
    """
    import threading

    if timeout is None:
        timeout = worst_case_run_seconds(scan_models, self_checks=self_checks)
    try:
        # stderr is merged into stdout rather than given its own pipe: reading one
        # pipe to EOF while the other fills its buffer deadlocks. The result is
        # picked out by prefix, and non-prefixed lines are kept as the tail.
        proc = subprocess.Popen(
            selfcmd.code_argv(_CHILD_CODE)
            + ([] if self_checks else ["--no-self-checks"])
            + (["--scan-models"] if scan_models else [])
            + ([_SCAN_AGAIN + scan_again] if scan_again else []),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as e:
        return DiagnosticsReport(
            checks=(), verdict=ERROR,
            error=f"the diagnostics run could not be started: {e}")

    if on_start is not None:
        on_start(proc)
    timed_out = threading.Event()
    rearmed = False

    def _expire() -> None:
        timed_out.set()
        try:
            proc.kill()
        except Exception:
            pass

    def _arm(seconds: float) -> threading.Timer:
        timer = threading.Timer(seconds, _expire)
        timer.daemon = True
        timer.start()
        return timer

    watchdog = _arm(timeout)

    result_line = ""
    # A bounded tail of whatever else the child said, so a run that produced no
    # result can still be explained without holding an unbounded log in memory.
    tail: list = []
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line.startswith(JSON_PREFIX):
                result_line = line
            elif line.startswith(PROGRESS_PREFIX):
                try:
                    ev = json.loads(line[len(PROGRESS_PREFIX):])
                    if scan_models and ev.get("key") == MODEL_SCAN_KEY:
                        # The scan is still reading: it gets its allowance again.
                        watchdog.cancel()
                        watchdog = _arm(MODEL_SCAN_ALLOWANCE_S)
                        rearmed = True
                    if on_progress is None:
                        continue
                    on_progress(ev.get("key", ""), ev.get("label", ""),
                                int(ev.get("done", 0)), int(ev.get("total", 0)))
                except Exception:
                    # A malformed progress line costs a progress update, never the
                    # report.
                    pass
            elif line.strip():
                tail.append(line.strip())
                if len(tail) > 8:
                    tail.pop(0)
    finally:
        watchdog.cancel()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass

    if timed_out.is_set():
        return DiagnosticsReport(
            checks=(), verdict=ERROR,
            error=(f"the model scan made no progress for {int(MODEL_SCAN_ALLOWANCE_S)}s"
                   if rearmed else
                   f"the diagnostics run did not finish within {int(timeout)}s"))
    if not result_line:
        # Surface what the child actually said, so a run that produced no result
        # is still diagnosable.
        why = tail[-1] if tail else "it printed no result"
        return DiagnosticsReport(
            checks=(), verdict=ERROR,
            error=f"the diagnostics run reported nothing usable (exit "
                  f"{proc.returncode}): {why}")
    try:
        return DiagnosticsReport.from_dict(
            json.loads(result_line[len(JSON_PREFIX):]))
    except Exception as e:
        return DiagnosticsReport(
            checks=(), verdict=ERROR,
            error=f"the diagnostics result could not be read: {e}")


def main_json() -> None:
    """Entry point for the isolated run: progress lines then one result line.

    Any exception becomes an ERROR report rather than a traceback and a silent
    parent, so the caller always gets a verdict it can render.

    ``--scan-models`` among the arguments adds the model integrity scan,
    ``--no-self-checks`` leaves out the five active checks."""
    def _emit(key, label, done, total):
        sys.stdout.write(PROGRESS_PREFIX + json.dumps(
            {"key": key, "label": label, "done": done, "total": total}) + "\n")
        sys.stdout.flush()

    try:
        report = run_report(_emit, scan_models="--scan-models" in sys.argv[1:],
                            self_checks="--no-self-checks" not in sys.argv[1:],
                            scan_again=next((a.removeprefix(_SCAN_AGAIN) for a in sys.argv[1:]
                                             if a.startswith(_SCAN_AGAIN)), ""))
    except Exception as e:  # noqa: BLE001 - the parent must get a verdict, not a crash
        report = DiagnosticsReport(
            checks=(), verdict=ERROR,
            error=f"the diagnostics run raised {type(e).__name__}: {e}")
    sys.stdout.write(JSON_PREFIX + json.dumps(report.as_dict()) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main_json()
