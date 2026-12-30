# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import sys
from typing import Optional

import click

from localm import diagnostics

from ._core import console, main

# ------------------------------------------------------------------ #
#  Doctor                                                              #
# ------------------------------------------------------------------ #

_OK_SYM   = "[green]✓[/green]"
_WARN_SYM = "[yellow]![/yellow]"
_FAIL_SYM = "[red]✗[/red]"

# Neutral info marker for discovery hints that are NOT pass/fail checks.
_HINT_SYM = "[cyan]i[/cyan]"

# Stands in for a package's module in _check_packages' result when the package
# is installed but its import raised: it counts as present for the HF-backend
# worker check, which reports what is wrong with it.
_UNIMPORTABLE = object()


def _import_error_says_absent(name: str, exc: ImportError) -> bool:
    """True when *exc* says the package *name* itself is not installed, not that
    something it needs is missing or broken."""
    return isinstance(exc, ModuleNotFoundError) and exc.name == name


def _import_failure_text(exc: BaseException) -> str:
    """*exc* as one bounded line."""
    return " ".join(f"{type(exc).__name__}: {exc}".split())[:200]


_SYM_FOR = {diagnostics.OK: _OK_SYM,
            diagnostics.WARN: _WARN_SYM,
            diagnostics.FAIL: _FAIL_SYM}

# The failure lines printed by the current ``doctor`` run; ``doctor`` exits 1
# when it is not empty. Filled only by ``_line``.
_failures: list = []


def _line(sym: str, text: str) -> None:
    """Print one status line, ``sym`` then ``text`` (Rich markup, already
    escaped by the caller), and record it when ``sym`` is the failure symbol.
    Every line that can carry ``_FAIL_SYM`` goes through here.
    See test_every_failure_symbol_goes_through_line."""
    if sym == _FAIL_SYM:
        _failures.append(text)
    console.print(f"  {sym}  {text}")


def _render(result) -> None:
    """Print one ``diagnostics.CheckResult``.

    The five ACTIVE probes live in ``localm/diagnostics.py``, which the GUI runs
    directly. Everything terminal-specific stays here - the symbols, the dim
    parenthetical, the seven-space hint indent.

    A result with NO findings prints nothing."""
    from rich.markup import escape

    for f in result.findings:
        # diagnostics.py builds text/note/hints from raw probe output and never
        # escapes; this renderer is where the markup escaping happens.
        note = f" [dim]({escape(f.note)})[/dim]" if f.note else ""
        sym = _HINT_SYM if f.info else _SYM_FOR.get(f.status, _WARN_SYM)
        _line(sym, f"{escape(f.text)}{note}")
        for hint in f.hints:
            console.print(f"       [dim]{escape(hint)}[/dim]")


def _check_python() -> None:
    """Matches pyproject.toml's ``requires-python`` pin exactly: 3.12 only. Any
    older or newer interpreter is not reported as OK."""
    import sys as _sys
    major, minor = _sys.version_info[:2]
    if (major, minor) == (3, 12):
        _line(_OK_SYM, f"Python {major}.{minor}")
    else:
        _line(_FAIL_SYM, f"Python {major}.{minor} - 3.12 required")


def _check_llama_lib(find_binary_dir) -> bool:
    """Print the llama.dll/.so health line(s); return True if a healthy lib is
    present. The probe itself (presence, 0-byte/truncated detection, and the
    rocBLAS/hipBLASLt kernel-data check) is diagnostics.check_llama_lib."""
    result = diagnostics.check_llama_lib(find_binary_dir)
    _render(result)
    return result.healthy


def _check_gpu_kernels(find_binary_dir) -> bool:
    """Print whether the ROCm runtime has kernels for this machine's GPUs, when it
    is a ROCm runtime; return False only when it has none for a card
    (diagnostics.check_gpu_kernels)."""
    result = diagnostics.check_gpu_kernels(find_binary_dir)
    if result is None:
        return True
    _render(result)
    return result.status != diagnostics.FAIL


def _check_native_abi() -> None:
    """Print the native ABI self-check line. The probe is
    diagnostics.check_native_abi, which loads the provisioned runtime in a
    subprocess."""
    _render(diagnostics.check_native_abi())


def _check_worker_spawn() -> None:
    """Print the isolated-worker-spawn line. The probe (a real
    ``multiprocessing.get_context("spawn")`` round trip) is
    diagnostics.check_worker_spawn."""
    _render(diagnostics.check_worker_spawn())


def _check_venv_creation() -> None:
    """Print the nested-venv-creation line. The probe (a real ``-m venv`` plus a
    pip-landed check) is diagnostics.check_venv_creation."""
    _render(diagnostics.check_venv_creation())


def _check_gpu_driver() -> bool:
    """Probe nvidia-smi / rocm-smi; return True if a GPU driver was found.

    ONLY A CLEAN EXIT COUNTS AS A GPU: these tools report a broken driver by
    printing an error and exiting non-zero, so non-empty stdout on a non-zero
    exit is not a GPU.

    A tool that is absent stays silent. A tool that is PRESENT AND FAILING is
    surfaced as a warning naming what it said. Neither counts as a GPU; the
    return value feeds ``smi_or_torch_gpu`` only, and the real verdict comes
    from _check_gpu_verdict's device probe."""
    import subprocess
    from localm import sysprog
    from localm.debuglog import logger as _dbg
    from rich.markup import escape
    for label, tool, args in [
        ("NVIDIA", "nvidia-smi",
         ["--query-gpu=name,memory.total", "--format=csv,noheader"]),
        ("AMD ROCm", "rocm-smi", ["--showproductname"]),
    ]:
        cmd = [tool, *args]
        try:
            r = subprocess.run([sysprog.require(tool), *args],
                               capture_output=True, text=True, timeout=5)
        except FileNotFoundError:
            continue          # not installed
        except Exception as e:
            # A timeout or an OS-level spawn failure is NOT the same as absent:
            # the tool is there and did not answer. Logged, not escalated.
            _dbg.debug("doctor: %s probe (%s) did not complete: %r",
                       label, cmd[0], e)
            continue
        out = (r.stdout or "").strip()
        if r.returncode != 0:
            said = (out or (r.stderr or "").strip() or "no output")
            _dbg.debug("doctor: %s probe (%s) exited %d: %s",
                       label, cmd[0], r.returncode, said)
            # `said` is nvidia-smi/rocm-smi's own stderr/stdout, so it is
            # escaped; `cmd[0]` and `label` are the literals above.
            console.print(
                f"  {_WARN_SYM}  {cmd[0]} is installed but failed "
                f"(exit {r.returncode}): {escape(said.splitlines()[0])}")
            continue
        if out:
            # nvidia-smi prints one line per card, rocm-smi a report. Both are
            # hardware/driver text, so they are escaped.
            for line in out.splitlines() if tool == "nvidia-smi" else out.splitlines()[:1]:
                console.print(f"  {_OK_SYM}  {label} GPU: {escape(line)}")
            return True
    return _check_linux_driver_cards()


def _check_linux_driver_cards() -> bool:
    """On Linux, list the graphics cards whose kernel driver is amdgpu, xe, i915 or
    nvidia, read from the drivers' own files (:mod:`localm.linux_gpus`): name,
    dedicated VRAM when the driver offers it. True when one is listed. Silent
    off Linux and when there is none."""
    import sys
    if not sys.platform.startswith("linux"):
        return False
    from rich.markup import escape

    from localm import discover, linux_gpus
    try:
        cards = linux_gpus.read_cards(nvml=discover._nvml_wanted(), load=False)
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("doctor: the Linux driver files could not be read: %r", e)
        return False
    known = (linux_gpus.DRIVER_AMDGPU, linux_gpus.DRIVER_XE, linux_gpus.DRIVER_I915,
             linux_gpus.DRIVER_NVIDIA)
    found = False
    for c in cards:
        if c.driver not in known:
            continue
        found = True
        gib = 1024 ** 3
        if c.total:
            mem = f", {c.total / gib:.1f} GB VRAM"
        elif c.integrated:
            mem = ", shares system memory"
        else:
            mem = ", VRAM size not offered by the driver"
        console.print(f"  {_OK_SYM}  GPU ({c.driver}): {escape(c.name)}{mem}")
    return found


def _torch_uuid(props) -> Optional[str]:
    """The UUID torch reports in the device properties *props*, as nvidia-smi writes it, or None."""
    card = getattr(props, "uuid", None)
    return f"GPU-{card}" if card else None


def _check_vram_torch() -> bool:
    """Probe torch for GPU/VRAM; return True if torch sees a usable GPU.

    Runs BEFORE the "CPU mode only" verdict is decided: the smi tools can be
    absent while torch still sees a usable GPU (common on ROCm installs without
    rocm-smi on PATH), so torch's view vetoes the CPU-only warning.

    Skips the torch attempt entirely, returning False, once
    ``_loader.native_lib_loaded()`` is True: with llama.cpp's native runtime
    already loaded in this process, a later ``import torch`` on this project's
    Windows + AMD ROCm build hits STATUS_ENTRYPOINT_NOT_FOUND.

    Catches ``Exception``, not only the ``ImportError`` that means "torch is
    not installed": ``doctor()`` calls this with no try/except of its own, so
    any other torch import failure must not escape and truncate every later
    doctor check."""
    torch_gpu_found = False
    from rich.markup import escape

    from localm.inference.backends.llamacpp import _loader
    if _loader.native_lib_loaded():
        from localm.debuglog import logger as _dbg
        _dbg.debug(
            "doctor: skipping the torch VRAM probe - llama.cpp's native "
            "runtime is already loaded in this process, so `import torch` "
            "here is the known-doomed DLL-identity conflict (see "
            "VramSizingMixin._free_total_vram_bytes's docstring); "
            "torch_gpu_found stays False for this supplementary line")
        return torch_gpu_found
    try:
        import torch

        from localm import hwdetect
        from localm.inference.backends._hf_worker import _mps_unavailable_reason
        if torch.cuda.is_available():
            from localm import discover
            from localm.nvidia_look import may_be_opened
            # _GPU_PROBE_CLI_DEADLINE is the cold-init-tolerant deadline,
            # passed explicitly so this call keeps it if the default ever
            # changes. Never raises; [] means no correction is available and
            # the raw readings below stand.
            #
            # return_status=True: without the status, list_gpus() can return a
            # served last-known-good list from an earlier probe when this call
            # times out, is busy or is inconclusive - a stale reading with
            # valid free/free_scope fields, indistinguishable from a fresh one.
            # The status is what makes `untrusted` below correct.
            try:
                _gpus_corrected, _corrected_status = discover.list_gpus(
                    deadline=discover._GPU_PROBE_CLI_DEADLINE, return_status=True)
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("doctor: device-global VRAM correction probe failed "
                           "(%s); showing the raw torch readings", type(e).__name__)
                _gpus_corrected = []
                _corrected_status = discover.GPU_PROBE_INCONCLUSIVE
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                # Driver-level free/total, CORRECTED for cross-process
                # blindness. torch.cuda.mem_get_info's raw "free" is not the
                # whole board's on every platform: on Windows + an AMD ROCm/HIP
                # build it reports total minus THIS process's own allocations
                # and is blind to every other process. discover.list_gpus()
                # applies the device-global correction where one exists and
                # tags what it could not correct.
                free_b = total_b = scope = None
                for g in _gpus_corrected:
                    if g.get("index") == i and g.get("free") is not None:
                        free_b, total_b, scope = g["free"], g.get("total"), g.get("free_scope")
                        break
                corrected = free_b is not None
                allowed = discover._may_open() if torch.cuda.device_count() > 1 else None
                if (free_b is None and allowed is not None and torch.version.cuda
                        and not may_be_opened(i, _torch_uuid(props), allowed)):
                    console.print(f"  {_OK_SYM}  GPU {i}: {escape(props.name)}  "
                                  f"{props.total_memory / 1024**3:.1f} GB total")
                    torch_gpu_found = True
                    continue
                if free_b is None or total_b is None:
                    raw_free, total_b = torch.cuda.mem_get_info(i)
                    free_b = raw_free if free_b is None else free_b
                # Which reading `free_b` is decides whether it can be trusted:
                #   * corrected (a device-global entry was substituted in) -
                #     trustworthy only when that correction was fresh
                #     (status == GPU_PROBE_OK) and device-global, not
                #     PROCESS-scoped.
                #   * uncorrected (the raw, synchronously-fresh
                #     torch.cuda.mem_get_info() value) - trustworthy unless
                #     this platform is blind to other processes' VRAM
                #     (Windows + AMD ROCm/HIP), where the raw reading is always
                #     process-scoped.
                from localm import gpu_usage
                untrusted = (
                    (corrected and (
                        _corrected_status != discover.GPU_PROBE_OK
                        or scope != discover.FREE_SCOPE_DEVICE))
                    or (not corrected and gpu_usage.raw_reading_is_process_scoped())
                )
                # An untrusted free figure is not printed at all: the line
                # shows the total only, with a note in place of the figure.
                if not untrusted:
                    free_s = f"{free_b / 1024**3:.1f} GB free / "
                    note = ""
                else:
                    free_s = ""
                    note = "  [yellow](free VRAM reading unavailable on this platform)[/yellow]"
                # `props.name` is the CUDA/ROCm driver's own device name, so
                # it is escaped.
                console.print(
                    f"  {_OK_SYM}  GPU {i}: {escape(props.name)}  "
                    f"{free_s}{total_b / 1024**3:.1f} GB total"
                    f"{note}"
                )
                torch_gpu_found = True
        elif (mps_reason := _mps_unavailable_reason(torch)) is None:
            console.print(f"  {_OK_SYM}  GPU: Apple GPU (mps), shares the system memory")
            torch_gpu_found = True
        elif hwdetect.on_apple_silicon():
            console.print(f"  {_WARN_SYM}  torch cannot use the Apple GPU: {escape(mps_reason)}")
        else:
            console.print(f"  {_WARN_SYM}  torch available but torch.cuda.is_available() = False")
    except ImportError as e:
        if _import_error_says_absent("torch", e):
            console.print(f"  {_WARN_SYM}  torch not installed - GPU VRAM check skipped")
        else:
            console.print(f"  {_WARN_SYM}  torch is installed but cannot be imported "
                          f"({escape(_import_failure_text(e))}) - GPU VRAM check skipped")
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("doctor: torch GPU/VRAM probe failed with %s (not a plain "
                   "ImportError, possibly the DLL-identity conflict above "
                   "reached some other way); GPU VRAM check skipped for this "
                   "supplementary line - see _check_gpu_verdict for the real "
                   "verdict", type(e).__name__)
        # A dynamically-constructed exception class can carry an arbitrary
        # __name__, so it is escaped.
        console.print(f"  {_WARN_SYM}  torch GPU/VRAM probe failed "
                      f"({escape(type(e).__name__)}) - skipped")
    return torch_gpu_found


# The llama.cpp backends that run inference on the GPU. localm's DEFAULT setup
# provisions one of these on any GPU box (cuda for NVIDIA, amd-rocm or hip for
# AMD, sycl for Intel on Windows, metal on Apple Silicon, vulkan otherwise), or
# the user pins one. None of them needs nvidia-smi/rocm-smi on PATH,
# and torch.cuda is False for all but CUDA/ROCm-torch. "custom" is a
# user-supplied build of unknown class, so it is NOT assumed GPU by name; its
# capability comes from the real device probe instead.
_GPU_BACKENDS = frozenset({"vulkan", "cuda", "sycl", "hip", "metal", "amd-rocm"})

# Run in a FRESH interpreter: the loader mutates the DLL/lib search path and
# pulls in the native GPU runtime, so a broken or mismatched build cannot crash
# doctor, and the probe matches the real run environment. It prints one JSON
# line reporting whether the runtime computes and the exact ggml devices it
# registered.
_GPU_PROBE_CODE = """
import json
from localm.inference.backends.llamacpp import _loader
r = {"loaded": False, "devices": [], "has_gpu": None, "inside": [], "error": ""}
try:
    r["loaded"] = bool(_loader.compute_backends_available())
    r["devices"] = [[n, t] for (n, t) in _loader.compute_devices()]
    r["has_gpu"] = _loader.has_gpu_device()
    r["inside"] = _loader.integrated_gpu_names()
except Exception as e:
    r["error"] = repr(e)
print("GPU_PROBE:" + json.dumps(r))
"""


def _provisioned_backend_name(find_binary_dir) -> Optional[str]:
    """The llama.cpp backend localm has provisioned (read from the runtime dir's
    .localm-backend marker), or None when unprovisioned or unmarked (an old
    install predating the marker, or a hand-placed build)."""
    binary_dir = find_binary_dir()
    if not binary_dir:
        return None
    try:
        from localm.setup_llama import _provisioned_backend
        return _provisioned_backend(binary_dir)
    except Exception:
        return None


def _check_staged_cuda(find_binary_dir) -> None:
    """For a CUDA runtime fetched without a GPU (a container image), say so and
    test it on this machine. Prints nothing for any other runtime."""
    binary_dir = find_binary_dir()
    if not binary_dir:
        return
    from rich.markup import escape
    from localm.setup_llama import check_staged_cuda_runtime, staged_cuda_line
    line = staged_cuda_line(binary_dir)
    if line is None:
        return
    console.print(f"  {_WARN_SYM}  CUDA runtime ({line}) fetched without a GPU")
    console.print("     [dim]it was not load-tested at install; the check below tests it "
                  "on this machine[/dim]")
    ok, lines = check_staged_cuda_runtime(binary_dir)
    sym = _OK_SYM if ok else _FAIL_SYM
    for text in lines:
        _line(sym, escape(text))


def _check_runtime_build(find_binary_dir) -> None:
    """Print WHICH llama.cpp build is provisioned, and whether it is pinned.

    Silent when nothing is provisioned at all. An unrecorded build is stated
    as unrecorded, never guessed."""
    if not find_binary_dir():
        return
    from rich.markup import escape

    try:
        from localm.setup_llama import installed_backend, installed_build, pinned_tag
        from localm.setup_llama.versions import runtime_target
        build = installed_build()
        backend = installed_backend()
        pin = pinned_tag()
        pin_applies = bool(pin) and (
            backend is None or runtime_target(backend, pin=pin)[1] == "pin")
    except Exception as e:
        console.print(f"  {_WARN_SYM}  could not read the llama.cpp build "
                      f"[dim]({escape(str(e))})[/dim]")
        return
    # `build` is the second token of a marker file that is not re-validated on
    # read, and `pin` is validated by pinned_tag()'s own is_safe_tag(); both are
    # escaped.
    if build:
        console.print(f"  {_OK_SYM}  llama.cpp build: {escape(build)}")
        from localm.setup_llama.older_glibc import adapted_for
        if system := adapted_for(find_binary_dir()):
            console.print(f"     [dim]adapted by LocaLM for glibc {escape(system)}[/dim]")
    elif backend == "custom":
        console.print(f"  {_OK_SYM}  llama.cpp build: your own (installed with "
                      "'setup-llama --from' or '--url'); its version is not recorded")
    else:
        console.print(f"  {_WARN_SYM}  llama.cpp build not recorded - this "
                      "install predates build recording")
        console.print("     [dim]'localm setup-llama --force' records it; "
                      "until then a bug report cannot say which build this "
                      "is[/dim]")
    if pin and not pin_applies:
        console.print(f"     [dim]pinned to {escape(pin)}; the pin does not apply to the "
                      f"{escape(str(backend))} backend, whose build comes with this localm "
                      "release[/dim]")
    elif pin and build and pin != build:
        # The pin and the disk disagree: a pin was set but never provisioned
        # through (setup-llama not re-run, or it fell back to another backend).
        console.print(f"  {_WARN_SYM}  pinned to {escape(pin)} but {escape(build)} "
                      "is installed - run 'localm setup-llama --force' to apply "
                      "the pin")
    elif pin:
        console.print(f"     [dim]pinned to {escape(pin)}; 'localm setup-llama "
                      "--tag latest' resumes tracking upstream[/dim]")
    _check_runtime_matches_release(build)


def _check_runtime_matches_release(build) -> None:
    """Warn when the provisioned llama.cpp build is not the one this release
    ships for its backend (and the user chose neither a pin nor "latest"), and
    report a runtime update the last localm update left pending or failed."""
    from rich.markup import escape
    try:
        from localm import setup_llama, updater_runtime
        from localm.setup_llama.versions import runtime_target
        backend = setup_llama.installed_backend()
        pending = updater_runtime.read_pending()
        last = updater_runtime.last_status()
        target, source = (runtime_target(backend, pin=setup_llama.pinned_tag(),
                                          tracking=setup_llama.tracks_latest())
                          if backend else (None, None))
        current = (bool(build) and backend == "amd-rocm" and setup_llama.rocm_build_is_current(
            setup_llama._repo_runtime_lib(), build)) or build == target
    except Exception as e:
        console.print(f"  {_WARN_SYM}  could not compare the llama.cpp build with this "
                      f"release [dim]({escape(str(e))})[/dim]")
        return
    fix = f"localm setup-llama --backend {backend} --force"
    kept = updater_runtime.kept_runtime(setup_llama._repo_runtime_lib()) if backend else None
    if (kept is not None and kept["backend"] == backend and kept["target"] == target
            and kept["kept"] == build and not current):
        console.print(f"  {_WARN_SYM}  kept the {escape(str(backend))} runtime {escape(build)}: "
                      f"this release's {escape(str(target))} "
                      f"{'was not installed' if kept['why'] in updater_runtime.AWAY else 'did not work here'} "
                      f"({escape(updater_runtime.AWAY.get(kept['why'], str(kept['why'])).split(';')[0])})")
        console.print(f"     [dim]to try it again: {escape(fix)}[/dim]")
        return
    if pending is not None:
        console.print(f"  {_WARN_SYM}  the last localm update left the {escape(str(backend))} "
                      f"runtime update to {escape(str(pending.get('target')))} pending; it "
                      f"finishes on the next start of localm, or run '{escape(fix)}'")
    elif source == "release" and build and not current:
        console.print(f"  {_WARN_SYM}  this localm release ships llama.cpp build "
                      f"{escape(str(target))} for {escape(str(backend))}, but {escape(build)} is "
                      f"installed - run '{escape(fix)}'")
    if last and last.get("state") == "failed" and not current:
        console.print(f"     [dim]last runtime update: {escape(str(last.get('note')))}[/dim]")


def _check_backend_choice() -> None:
    """Print the llama.cpp backend localm loads when it is not the provisioned
    one (a binary_dir setting or LLAMA_CPP_LIB points elsewhere), and the
    user's chosen backend when a different one is installed, with the reason.
    Silent when the chosen, installed and loaded backends agree."""
    from rich.markup import escape
    try:
        from localm.setup_llama import backend_choice, runtime_in_use
        use = runtime_in_use()
        choice = backend_choice()
    except Exception as e:
        console.print(f"  {_WARN_SYM}  could not read the backend choice "
                      f"[dim]({escape(str(e))})[/dim]")
        return
    if use["source"] not in (None, "provisioned"):
        what = ("LLAMA_CPP_LIB" if use["source"] == "LLAMA_CPP_LIB"
                else "the binary_dir setting")
        backend = escape(use["backend"] or "unknown backend")
        console.print(f"  {_WARN_SYM}  llama.cpp runtime in use: {backend} from {what}, "
                      "not the provisioned one")
        console.print(f"     [dim]{escape(use['dir'] or '')}[/dim]")
    if choice:
        console.print(f"  {_WARN_SYM}  backend chosen: {escape(choice['requested'])}, "
                      f"but {escape(choice['installed'])} is installed")
        if choice["reason"]:
            console.print(f"     [dim]why: {escape(choice['reason'])}[/dim]")
        console.print(f"     [dim]retry: localm setup-llama --backend "
                      f"{escape(choice['requested'])} --force  -  keep "
                      f"{escape(choice['installed'])}: localm setup-llama --backend "
                      f"{escape(choice['installed'])}[/dim]")
    if use["backend"] == "vulkan":
        from localm import setup_spec
        off = setup_spec.what_keeps_cuda_off()
        if off:
            console.print(f"     [dim]{escape(off)}[/dim]")


def _probe_gpu_devices() -> Optional[dict]:
    """Load the provisioned runtime in a subprocess and enumerate the ggml
    compute devices it registers - the ground truth for whether localm runs
    inference on the GPU. Returns the parsed
    ``{"loaded": bool, "devices": [[name, type], ...], "error": str}`` or None
    when the probe could not run at all. Subprocess-isolated, so a broken GPU
    build never crashes doctor."""
    from .errors import _run_probe_subprocess
    return _run_probe_subprocess(_GPU_PROBE_CODE, "GPU_PROBE:")


def _check_gpu_verdict(find_binary_dir, lib_healthy: bool, smi_or_torch_gpu: bool, *,
                       kernels_ok: bool = True) -> bool:
    """Report GPU capability from what localm will ACTUALLY use for inference,
    not from nvidia-smi / rocm-smi / torch alone, which miss the Vulkan, Metal
    and bundled-ROCm paths.

    Order of truth:
      1) a real load probe of the provisioned runtime - the ggml compute DEVICES
         it registers (a GPU build registers a GPU/ACCEL device beside the CPU);
      2) failing that, the provisioned backend marker (vulkan/cuda/.../metal =>
         GPU, cpu => CPU-only);
      3) failing that, the smi/torch signal already printed above, hedged: a GPU
         they see is positive proof, their silence is not.

    A probe that RAN AND RAISED is none of those: it is a third outcome,
    reported as its own verdict between (2) and (3).

    "CPU mode only" is emitted only for a genuine cpu build, a runtime that
    loads with no GPU device, or a truly indeterminate no-signal case.

    A ROCm runtime without kernels for the card (*kernels_ok* False, the GPU
    kernels line above says so) is reported as not used, before any of these.

    Returns True when the verdict is a GPU used for inference (a GPU device in
    the loaded runtime, or a trusted GPU backend marker), else False."""
    from rich.markup import escape

    backend = _provisioned_backend_name(find_binary_dir)
    if not kernels_ok:
        tag = f" ({escape(backend)})" if backend and backend != "custom" else ""
        console.print(f"  {_WARN_SYM}  GPU: not used for GGUF models{tag} - the runtime has "
                      "no kernels for it")
        console.print("       [dim]see the GPU kernels line above for the command that "
                      "fixes it[/dim]")
        return False
    probe = _probe_gpu_devices() if lib_healthy else None
    loaded = bool(probe.get("loaded")) if probe else False
    devices = (probe.get("devices") or []) if probe else []
    # _GPU_PROBE_CODE captures the exception that stopped it, which separates
    # "the runtime says there is no GPU" from "the runtime could not be asked".
    # str() normalises the JSON-round-tripped value; splitlines()[0] keeps only
    # the first line of a native loader repr, which can carry a whole traceback.
    probe_error = str((probe.get("error") or "") if probe else "").strip()
    if probe_error:
        # Logged here rather than inside the verdict branch below, so a
        # captured reason is never dropped on the paths that return earlier.
        from localm.debuglog import logger as _dbg
        _dbg.debug("doctor: GPU device probe reported an error: %s", probe_error)
    probe_error = probe_error.splitlines()[0] if probe_error else ""

    # Each verdict is a SHORT primary line that a narrow terminal cannot split
    # mid-phrase, with any elaboration on a separate dim hint line. `backend`
    # comes from the same unvalidated marker file as `build` above, so it is
    # escaped once here and every use of `tag` below is already safe.
    tag = f" ({escape(backend)})" if backend and backend != "custom" else ""

    # (1) Ground truth: the runtime loaded and reported its real compute devices.
    if loaded and devices:
        # Count true GPU devices (ggml type GPU). ACCEL devices (BLAS / RPC) are
        # CPU-side or remote accelerators, NOT a GPU, so they must not be labelled
        # "GPU". Graphics inside the processor have a type of their own, told from
        # an ACCEL device by the backend's name (_loader.has_gpu_device).
        gpu = [name for (name, dtype) in devices
               if int(dtype) == _loader_gpu_type()]
        if gpu:
            # escape(): device names come from the native ggml compute-device
            # probe - hardware/driver-reported text (Vulkan/ROCm/CUDA device
            # names), same risk class as nvidia-smi/rocm-smi output.
            console.print(f"  {_OK_SYM}  GPU: {', '.join(escape(g) for g in gpu)}"
                          f"{tag} - used for inference")
            from localm.discover import left_out_sentences
            for line in left_out_sentences():
                console.print(f"  {_WARN_SYM}  {escape(line)}")
            return True
        from localm import hwdetect
        if probe is not None and probe.get("has_gpu"):
            inside = ", ".join(map(escape, probe.get("inside") or []))
            missing = hwdetect.separate_cards(hwdetect.detect())
            if missing:
                console.print(f"  {_WARN_SYM}  GPU: only the graphics inside the processor{tag}")
                console.print(f"     LocaLM does not find {escape(', '.join(missing))}. "
                              "Check its driver.")
            else:
                console.print(f"  {_OK_SYM}  GPU: {inside}{tag} - used for inference")
                console.print("     [dim]Graphics inside the processor; they share the PC's "
                              "memory.[/dim]")
            return True
        console.print(f"  {_WARN_SYM}  GPU: none in the loaded runtime{tag} - CPU mode only")
        if backend == "vulkan" and any(map(hwdetect.label_vendor, hwdetect.detect().other_gpus)):
            console.print("     Vulkan finds no card with Linux' own driver nouveau. Install NVIDIA's "
                          "driver, then LocaLM can use the card.")
        return False

    # (2) No device registry (older build) or the probe could not enumerate:
    #     trust the provisioned backend NAME, but only when the runtime is not
    #     known-broken - it loaded, OR the probe did not run for a benign reason
    #     (a healthy lib that was not load-tested here). A lib flagged as
    #     truncated/corrupt (lib_healthy False) is never reported as a working
    #     GPU from its marker alone.
    marker_trustworthy = loaded or (probe is None and lib_healthy)
    if marker_trustworthy and backend in _GPU_BACKENDS:
        console.print(f"  {_OK_SYM}  GPU: '{escape(backend)}' backend provisioned "
                      "- used for inference")
        return True
    if marker_trustworthy and backend == "cpu":
        console.print(f"  {_WARN_SYM}  GPU: 'cpu' backend provisioned - CPU mode only")
        from localm.hwdetect import detect
        if not detect().driverless:
            console.print("       [dim]run 'localm setup-llama --backend vulkan' to enable GPU[/dim]")
        return False

    # (2b) The probe RAN AND FAILED: not "no GPU" but "could not find out", and
    #      the runtime being unable to load is itself the fault to report. This
    #      branch sits ABOVE the smi_or_torch_gpu early return, so a card those
    #      tools can see plus a runtime that will not load is still named.
    #      No line here points at the debug log: `doctor` takes no --debug flag.
    if probe_error:
        console.print(f"  {_WARN_SYM}  GPU: could not be determined{tag} - the runtime probe failed")
        # `probe_error` is repr(e) of whatever exception the native loader
        # raised, JSON round-tripped out of a subprocess, so it is escaped.
        console.print(f"       [dim]{escape(probe_error)}[/dim]")
        # No provisioning advice here: the runtime IS provisioned, and
        # _check_llama_lib / _check_native_abi have already said what to do
        # about a runtime that will not load.
        console.print("       [dim]the runtime is installed but did not load, so this is not "
                      "a statement about your hardware[/dim]")
        return False

    # (2c) A card smi/torch can see, but no healthy llama.cpp library to use it.
    if not lib_healthy and smi_or_torch_gpu:
        console.print(f"  {_WARN_SYM}  GPU: not used for GGUF models until the llama.cpp "
                      "library above is fixed")
        console.print("       [dim]the card listed above is there; the runtime that "
                      "would use it is missing or broken[/dim]")
        return False

    # (3) No trustworthy runtime signal. A GPU seen by smi/torch is positive
    #     proof (already printed by those checks); their silence is NOT proof
    #     of CPU-only, so the line is hedged.
    if smi_or_torch_gpu:
        return False
    console.print(f"  {_WARN_SYM}  No GPU detected (nvidia-smi / rocm-smi / torch) - CPU mode only")
    console.print("       [dim]those miss Vulkan/Metal/bundled-ROCm GPUs; run "
                  "'localm setup-llama' to provision one[/dim]")
    return False


def _check_processor_cores() -> None:
    """The processor cores a GGUF model gets for the part the processor computes."""
    from localm import cpu_threads
    from localm.config import load_config
    own = cpu_threads.from_config(load_config())
    text = f"Processor cores for models: {own or cpu_threads.automatic()} "
    allowance, allowed = cpu_threads.processor_allowance(), cpu_threads.allowed_processors()
    if own:
        text += "(your setting cpu_threads)"
    elif allowance is not None:
        text += f"(automatic; this container may use {allowance:g} processors)"
    elif allowed < (os.cpu_count() or allowed):
        text += f"(automatic; this process may use {allowed} of {os.cpu_count()} processors)"
    else:
        text += "(automatic)"
    _line(_OK_SYM, text)


def _check_card_fit() -> None:
    """Name the parts of localm that leave a graphics card unused, and the command."""
    from rich.markup import escape

    from localm import card_fit
    fit = card_fit.misfit(asked=True)
    if fit is not None:
        console.print(f"  {_WARN_SYM}  {escape(fit.sentence())}")
        if not fit.driver:
            console.print(f"       [dim]set it up for this card: {card_fit.COMMAND}[/dim]")


def _check_adapter_probe() -> None:
    """Say so when the install-time graphics-adapter detection
    (``hwdetect.detect``) could not run, so setup recommends ``vulkan`` without
    knowing the card. Silent when it ran."""
    from rich.markup import escape
    try:
        from localm import hwdetect
        det = hwdetect.detect()
    except Exception as e:  # noqa: BLE001 - a check must not fail doctor; surface why.
        console.print(f"  {_WARN_SYM}  graphics adapter detection skipped "
                      f"[dim]({escape(str(e))})[/dim]")
        return
    if det.gpu_state != "unknown":
        return
    by_hand = [b for b in hwdetect.prebuilt_backends() if b not in ("vulkan", "cpu")]
    choose = (f"; 'localm setup-llama --backend {by_hand[0]}'"
              + (f" (or {', '.join(by_hand[1:])})" if by_hand[1:] else "")
              + " chooses one by hand") if by_hand else ""
    console.print(f"  {_WARN_SYM}  graphics adapters could not be listed: "
                  f"{escape(det.probe_error or 'the probe did not run')}")
    console.print("       [dim]setup cannot tell which GPU this machine has and recommends the "
                  f"vulkan backend, which runs on the CPU without a usable card{choose}[/dim]")


def _loader_gpu_type() -> int:
    """The ggml GPU device-type value, read from the loader so doctor and the
    runtime never disagree on the enum. Falls back to 1
    (GGML_BACKEND_DEVICE_TYPE_GPU) if the loader cannot be imported."""
    try:
        from localm.inference.backends.llamacpp import _loader
        return int(_loader.GGML_DEV_TYPE_GPU)
    except Exception:
        return 1


def _check_packages() -> dict:
    """Print each package's presence/version line and return the imported
    module objects, keyed by import name, with None where the import failed.

    The returned modules let a caller run a deeper USABILITY check on top of a
    package this function only confirmed is importable."""
    import importlib
    import importlib.metadata as _ilm
    from rich.markup import escape
    packages = [
        ("fastapi",           "FastAPI (HTTP server)"),
        ("uvicorn",           "uvicorn (ASGI server)"),
        ("huggingface_hub",   "huggingface-hub (model downloads)"),
        ("requests",          "requests (HTTP client)"),
        ("rich",              "rich (terminal output)"),
        ("click",             "click (CLI)"),
    ]
    optional_pkgs = [
        ("torch",             "torch (HF backend / GPU info)"),
        ("transformers",      "transformers (HF backend)"),
    ]
    # Import name -> distribution name where they differ (for version lookup).
    _dist_names = {"huggingface_hub": "huggingface-hub"}
    modules: dict = {}
    for mod, label in packages + optional_pkgs:
        # With llama.cpp's native runtime already loaded in this process, a
        # later `import torch` is doomed on this project's Windows + AMD ROCm
        # build, so it is skipped rather than attempted.
        #
        # Narrower than a blanket native_lib_loaded() skip: a torch already
        # resident in sys.modules makes `import torch` here a cache hit rather
        # than a fresh preload, so the conflict cannot occur and the working
        # module handle is kept for _check_hf_backend_usable below.
        if mod == "torch" and "torch" not in sys.modules:
            from localm.inference.backends.llamacpp import _loader
            if _loader.native_lib_loaded():
                from localm.debuglog import logger as _dbg
                _dbg.debug(
                    "doctor: skipping the torch package import - llama.cpp's "
                    "native runtime is already loaded in this process, so "
                    "`import torch` here is the known-doomed DLL-identity "
                    "conflict (see VramSizingMixin._free_total_vram_bytes's "
                    "docstring)")
                modules[mod] = None
                console.print(f"  {_WARN_SYM}  {label} - skipped (native GPU "
                              "runtime already loaded in this process)")
                continue
        try:
            m = importlib.import_module(mod)
            modules[mod] = m
            # Read the version from installed distribution METADATA first,
            # not module.__version__: click removed __version__ in 9.1 and
            # accessing it emits a DeprecationWarning. Fall back to
            # __version__ only for a package whose dist metadata is missing.
            try:
                ver = _ilm.version(_dist_names.get(mod, mod))
            except _ilm.PackageNotFoundError:
                # A lazy module (transformers._LazyModule) raises
                # ModuleNotFoundError from __getattr__ for ANY name it cannot
                # resolve, __version__ included, and getattr()'s default only
                # suppresses AttributeError. Unguarded that would escape into
                # the `except ImportError` below, since ModuleNotFoundError IS
                # an ImportError, and report an importable package as "not
                # installed". The version string is dropped instead.
                try:
                    ver = getattr(m, "__version__", "")
                except Exception:
                    ver = ""
            sym = _OK_SYM
            # `ver` comes from a third-party package's distribution metadata
            # or __version__ attribute, so it is escaped.
            ver_str = f" {escape(ver)}" if ver else ""
        except ImportError as e:
            sym     = _WARN_SYM if (mod, label) in optional_pkgs else _FAIL_SYM
            if _import_error_says_absent(mod, e):
                modules[mod] = None
                ver_str = " - not installed"
            else:
                modules[mod] = _UNIMPORTABLE
                ver_str = (" - installed but cannot be imported "
                           f"({escape(_import_failure_text(e))})")
        except Exception as e:
            # ONLY torch has the DLL-identity conflict above; any other
            # package raising something other than ImportError is re-raised
            # rather than masked.
            if mod != "torch":
                raise
            modules[mod] = None
            from localm.debuglog import logger as _dbg
            _dbg.debug("doctor: torch import failed with %s (not a plain "
                       "ImportError, possibly the DLL-identity conflict "
                       "reached some other way); reported as unavailable for "
                       "this run", type(e).__name__)
            sym = _WARN_SYM
            # An exception class name can be arbitrary, so it is escaped.
            ver_str = f" - import failed ({escape(type(e).__name__)})"
        _line(sym, f"{label}{ver_str}")
    return modules


def _check_hf_backend_usable(torch_mod, transformers_mod) -> None:
    """Print the HF-backend-usable line. The probe is
    diagnostics.check_hf_backend, which imports torch and transformers and
    resolves transformers' LAZY Auto* classes for real in a spawned worker,
    where a model loads, separating "installed" from "usable".

    The two module handles come from ``_check_packages`` above, which has
    already decided whether each is present, so ``resolved=True`` is passed: a
    None means absent and the check stays silent. A present package is imported
    again in the worker: working in this process is no evidence that it works
    there."""
    _render(diagnostics.check_hf_backend(torch_mod, transformers_mod,
                                         resolved=True))


def _check_plugin_deps() -> None:
    """Report enabled plugins whose declared pip extras are not installed, and
    point at the one-shot fix."""
    from rich.markup import escape

    try:
        from localm.plugins.engine import PluginManager
        missing = PluginManager(None).all_missing_deps(enabled_only=True)
    except Exception as e:
        console.print(f"  {_WARN_SYM}  plugin dependency check skipped "
                      f"[dim]({escape(str(e))})[/dim]")
        return
    if not missing:
        console.print(f"  {_OK_SYM}  plugin dependencies: enabled plugins have theirs")
        return
    # `name`/`reqs` come from an installed plugin's own manifest, so they are
    # escaped. Quoted by hand rather than with !r/repr(): repr() applied after
    # escape() re-escapes escape()'s own backslash, and escape() applied to a
    # repr'd string is wrong in the other direction.
    for name, reqs in missing.items():
        console.print(f"  {_WARN_SYM}  plugin '{escape(name)}' is missing: "
                      f"{', '.join(escape(r) for r in reqs)}")
    console.print("       [dim]Install them with:  localm plugin install-deps --all[/dim]")


def _check_voice_decode() -> None:
    """Report whether speech-to-text can decode a recording with the PyAV that
    is installed, by decoding a short generated one. Silent when the voice
    extra is not installed."""
    from rich.markup import escape

    from localm import voice

    state, detail = voice.decode_self_test()
    if state == "absent":
        return
    if state == "ok":
        console.print(f"  {_OK_SYM}  voice: recordings decode ({escape(detail)})")
        return
    if state == "timeout":
        console.print(f"  {_WARN_SYM}  voice: could not tell whether recordings decode: "
                      f"{escape(detail)}")
        console.print("       [dim]The first run after an install can be slow. Run "
                      "[bold]localm doctor[/bold] again; reinstall the voice extra only "
                      "if it reports a failure.[/dim]")
        return
    console.print(f"  {_WARN_SYM}  voice: decoding a recording fails: {escape(detail)}")
    fix = escape('pip install --upgrade --force-reinstall "localm[voice]"')
    console.print("       [dim]Speech-to-text will not work until this is fixed. "
                  f"Reinstall the voice extra:  {fix}[/dim]")


def _check_managed_comfy() -> None:
    """Discovery hint for the opt-in localm-managed ComfyUI.

    Purely informational: it installs nothing and never changes doctor's
    verdict. When no managed instance exists it points at `localm comfy setup`;
    when one IS installed it reports where that lives. The hint is an info
    line, not a warning.

    A probe fault is surfaced as a skipped line rather than muted or escalated
    into a doctor failure.
    """
    from rich.markup import escape

    try:
        from localm.media.managed_comfy import (
            is_managed_comfy_installed,
            managed_comfy_paths,
        )
        installed = is_managed_comfy_installed()
    except Exception as e:  # noqa: BLE001 - a hint must not fail doctor; surface why.
        console.print(f"  {_WARN_SYM}  managed-ComfyUI hint skipped "
                      f"[dim]({escape(str(e))})[/dim]")
        return
    # soft_wrap keeps these copy-pasteable path/command lines from breaking
    # mid-token on a narrow terminal. It affects only these lines.
    if installed:
        # A real filesystem path under LOCALM_HOME, so it is escaped.
        console.print(
            f"  {_OK_SYM}  managed ComfyUI: installed at "
            f"{escape(str(managed_comfy_paths().root))}",
            soft_wrap=True,
        )
    else:
        console.print(
            f"  {_HINT_SYM}  localm can manage its own ComfyUI "
            "(isolated, patched, pinned): run 'localm comfy setup'",
            soft_wrap=True,
        )


def _check_components() -> None:
    """For every provisioned component that is installed (the PyTorch stack,
    the sd.cpp and KoboldCpp runtimes, the managed ComfyUI, the uv inside
    localm), show its installed version against the one this release pins,
    flag one that differs, and report a component update the last localm
    update left pending or failed."""
    from rich.markup import escape
    try:
        from localm import updater, updater_components
        root = updater.repo_root()
        plans = updater_components.plan(root, root)
        pending = updater_components.read_pending()
        last = updater_components.last_status()
    except Exception as e:  # noqa: BLE001 - a check must not fail doctor; surface why.
        console.print(f"  {_WARN_SYM}  could not compare the installed components with this "
                      f"release [dim]({escape(str(e))})[/dim]")
        return
    for p in plans:
        if not p["installed"] and not p["kept"]:
            continue
        label = escape(p["label"])
        current = escape(str(p["current"] or "an unrecorded version"))
        if p["update"]:
            target = escape(str(p["target"]))
            if p["name"] == "pytorch":
                console.print(f"  {_WARN_SYM}  {label}: this release installs {target}, but "
                              f"{current} is installed - {escape(p['note'] or '')}; it updates "
                              "on the next start of localm")
            else:
                console.print(f"  {_WARN_SYM}  {label}: this release pins {target}, but "
                              f"{current} is installed; it updates on the next start of "
                              "localm")
        elif p["kept"]:
            console.print(f"  {_OK_SYM}  {label}: {escape(p['note'] or '')}")
        else:
            console.print(f"  {_OK_SYM}  {label}: {current} (this release's pin)")
        if p["update"] and p.get("stays"):
            console.print(f"     [dim]{escape(p['stays'])}[/dim]")
        if p["note"] and not p["update"] and not p["kept"]:
            console.print(f"     [dim]{escape(p['note'])}[/dim]")
    if pending is not None:
        console.print(f"  {_WARN_SYM}  the last localm update left a component update pending "
                      f"({escape(', '.join(pending.get('components') or []))}); it finishes on "
                      "the next start of localm")
    if last and last.get("state") in ("failed", "waiting"):
        console.print(f"     [dim]last component update: "
                      f"{escape(str(last.get('note')))}[/dim]")


def _check_installed_parts() -> None:
    """Show the installed localm version against the venv's install record of
    localm and the dependencies it declares, and, when any part of the install
    differs from that version (``updater_parts.installed_parts``), list each one
    and the repair command."""
    from rich.markup import escape
    try:
        from localm import updater_parts
        parts = updater_parts.installed_parts(files="now")
    except Exception as e:  # noqa: BLE001 - a check must not fail doctor; surface why.
        console.print(f"  {_WARN_SYM}  could not compare the parts of the install with this "
                      f"version [dim]({escape(str(e))})[/dim]")
        return
    app = escape(str(parts["app"]))
    if (parts["install_record"] is not None and not parts["deps_problems"]
            and not parts["install_record_problem"]):
        console.print(f"  {_OK_SYM}  install record: localm {escape(parts['install_record'])}, "
                      "dependencies satisfied")
        if parts["install_record_matches"] is False:
            console.print(f"     [dim]the record names another version than {app}; it is "
                          "rewritten by the next update that changes the "
                          "dependencies[/dim]")
    if parts["damaged"] and parts["damaged"].get("failed"):
        console.print(f"  {_WARN_SYM}  could not look for packages with lost files: "
                      + escape(parts["damaged"]["failed"]))
    if parts["damaged"] and parts["damaged"]["foreign"]:
        console.print(f"  {_WARN_SYM}  not from LocaLM: files of these packages are missing: "
                      + escape(", ".join(parts["damaged"]["foreign"])))
    if parts["consistent"]:
        return
    console.print(f"  {_WARN_SYM}  parts of this install differ from localm {app}:")
    for line in parts["problems"]:
        console.print(f"       - {escape(line)}")
    console.print("     [dim]repair: localm update --repair (or Settings > System > Updates > "
                  "Installed parts > Repair)[/dim]")


def _check_model_integrity() -> None:
    """Print the model integrity scan (``diagnostics.check_model_integrity``):
    every registered model file and folder, scanned for hidden data and a
    poisoned chat template, with progress for the large ones. Run only by
    ``localm doctor --scan-models``."""
    from localm.model_manager import model_scan
    with model_scan.console_progress() as progress:
        result = diagnostics.check_model_integrity(on_progress=progress)
    _render(result)


@main.command()
@click.option("--scan-models", "scan_models", is_flag=True, default=False,
              help="Also scan every registered model for hidden data and a "
                   "suspicious chat template (the same scan as `localm scan`; "
                   "a stored result whose files are unchanged is reused).")
def doctor(scan_models):
    """Check system requirements and report any issues.

    \b
    Verifies:
      - Python version (3.12 required)
      - llama.dll / llama.so available on PATH or in expected locations
      - The isolated worker process (used by every GGUF model load and the
        voice/STT engine) can actually be spawned - a real subprocess.Popen
        probe passes even when this cannot
      - A nested venv can actually be created via `-m venv` - the same
        mechanism the managed-ComfyUI installer depends on
      - GPU inference capability, from the backend localm actually provisioned
        (Vulkan / Metal / bundled-ROCm / CUDA), not just nvidia-smi/rocm-smi/torch
      - Available VRAM
      - Required Python packages (huggingface-hub, torch, uvicorn, fastapi)
      - The HF (transformers) backend is not just installed but actually
        USABLE - AutoTokenizer/AutoProcessor/AutoModelForCausalLM really load,
        in a worker process started the way a model load starts one
      - Enabled plugins have their pip extras installed
      - Speech-to-text can decode a recording with the installed PyAV (when
        the voice extra is installed)
      - Every part of the install (the venv's install record and dependencies,
        the native runtime, the components) is at the installed localm version
      - With --scan-models: no registered model hides data in its file or
        carries a suspicious chat template (see `localm scan`). Without the
        switch the models are not scanned.
    Also surfaces a one-line discovery hint for the opt-in managed ComfyUI.

    Exits with code 1 when any line is a failure (a red cross); warnings
    leave the exit code at 0.
    """
    # Resolve find_binary_dir from the package at call time so tests that
    # monkeypatch localm.cli.find_binary_dir affect this call site.
    from localm import cli as _cli
    find_binary_dir = _cli.find_binary_dir

    _failures.clear()
    _check_python()
    lib_healthy = _check_llama_lib(find_binary_dir)
    kernels_ok = _check_gpu_kernels(find_binary_dir) if lib_healthy else True
    # Immediately after the lib line and BEFORE the ABI check.
    _check_runtime_build(find_binary_dir)
    _check_backend_choice()
    _check_staged_cuda(find_binary_dir)
    # native ABI self-check only when a healthy lib is present.
    if lib_healthy:
        _check_native_abi()
    _check_worker_spawn()
    _check_venv_creation()
    # smi/torch are SUPPLEMENTARY detail lines, not the verdict: they miss
    # localm's default Vulkan/Metal/bundled-ROCm GPU paths entirely. The
    # verdict is derived from what localm will actually load.
    gpu_found = _check_gpu_driver()
    torch_gpu_found = _check_vram_torch()
    gpu_in_use = _check_gpu_verdict(find_binary_dir, lib_healthy,
                                    gpu_found or torch_gpu_found, kernels_ok=kernels_ok)
    if not gpu_in_use:
        _check_adapter_probe()
    _check_card_fit()
    _check_processor_cores()
    modules = _check_packages()
    _check_hf_backend_usable(modules.get("torch"), modules.get("transformers"))
    _check_plugin_deps()
    _check_voice_decode()
    _check_managed_comfy()
    _check_components()
    _check_installed_parts()
    if scan_models:
        _check_model_integrity()
    if _failures:
        sys.exit(1)
