# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows multiprocessing-spawn fix for the branded LocaLM.exe launcher.

``real_base_python()`` below is also reused by managed_comfy_fresh.py: any code
that needs to hand a subprocess a plain, correctly-self-named interpreter - not
just multiprocessing's own internal spawn - hits the same class of bug for the
same reason. One resolver, reused.

CPython's multiprocessing has a Windows-only optimization (bpo-35797): whenever
it detects the running interpreter differs from ``sys._base_executable`` (its
own definition of "running inside a venv"), a spawned child is launched via
``sys._base_executable`` instead of ``sys.executable`` - see
``multiprocessing/popen_spawn_win32.py``'s ``WINENV`` check. CPython computes
``sys._base_executable`` as ``<base_prefix>/<basename of the running
executable>``; it does not look up what the base install's binary is actually
named.

localm's branded launcher (``localm make-launcher`` ->
``<venv>/localm-app/LocaLM.exe``, see applaunch.py) is a COPY of the base
interpreter renamed to LocaLM.exe. Running under that renamed copy,
``sys._base_executable`` becomes ``<base_prefix>/LocaLM.exe`` - a file that does
not exist (the base install's real file is named python.exe/python3) - so every
``multiprocessing.get_context("spawn")`` child (a GGUF model load, the voice/STT
worker) fails with ``FileNotFoundError: [WinError 2] The system cannot find the
file specified``. The GGUF loader (gguf.py) reports that as a misleading "Native
llama runtime failed to load" error that has nothing to do with the actual
llama.cpp runtime.

DO NOT redirect to the venv's own ``<prefix>/Scripts/python.exe``. That resolves
the FileNotFoundError, but under a uv-managed Python that file is itself a
TRAMPOLINE that re-spawns the real base interpreter as ANOTHER, nested child
process. Windows multiprocessing hands a spawned child its Queue/Lock semaphore
handles via a DIRECT ``DuplicateHandle`` call targeting that child's own process
handle (``Popen.duplicate_for_child``, in ``popen_spawn_win32.py`` - see
``synchronize.py``'s ``SemLock.__getstate__``). That handle is injected into the
TRAMPOLINE's process, not into the base interpreter it then spawns as its own
child, so the real worker process receives a handle that was never duplicated
into ITS OWN table, and its first ``Queue.get()``/``Lock`` use fails with
``OSError: [WinError 6] The handle is invalid``.

The redirect therefore goes straight to the base interpreter
(``<sys.base_prefix>/python.exe``) - a single hop, no nested re-spawn, so the
directly-duplicated handle lands in the same process that actually uses it.
``sys.base_prefix`` is a directory and is unaffected by the renamed-executable
bug above; only ``sys._base_executable`` (which also assumes a basename) is
wrong. Calling this when NOT running under a renamed launcher is a harmless
no-op: it repoints at the interpreter that is already running, one hop earlier.

The cost of the redirect: a worker started this way IS the base interpreter,
not the venv. Its ``sys.prefix``/``sys.exec_prefix`` name the base install and
the venv reaches it only as the ``sys.path`` multiprocessing hands it, so
anything that locates the venv through the interpreter looks in the wrong
place. (CPython's own route to a venv child sets ``__PYVENV_LAUNCHER__`` for
it, but only when multiprocessing launches ``sys._base_executable`` itself,
which this redirect bypasses. Nor does the worker inherit the variable from
its parent: an interpreter clears it from its own environment at startup.)
Below, ``interpreter_for_localm_children`` picks the interpreter for a
worker's own subprocesses and ``add_venv_dll_directories`` registers the
venv's DLL directories for it.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
from pathlib import Path
from typing import Iterator, Optional

# Set inside a worker process once the parent-death watchdog thread is running,
# so a second call in the same process is a no-op.
_parent_death_watchdog_installed = False

# Set once SetErrorMode has been applied in this process. Same per-process
# scoping rationale as the watchdog flag above.
_native_error_dialogs_suppressed = False

# Set once console interrupts have been made harmless in this process. Same
# per-process scoping rationale as the watchdog flag above.
_interrupts_ignored = False

# Set once this process's memory priority has been lowered.
_memory_priority_lowered = False

# The os.add_dll_directory handles add_venv_dll_directories registered in this
# process, keyed by normalised directory. Held for the life of the process:
# closing a handle takes its directory off the search path again.
_venv_dll_directories: dict = {}


# NTSTATUS exit codes a native crash produces on Windows, where there are no
# signals. Only unambiguous, reachable codes are listed.
_NTSTATUS_CRASH_NAMES = {
    0xC0000005: "access violation",
    0xC000001D: "illegal instruction",
    0xC0000094: "integer divide by zero",
    0xC00000FD: "stack overflow",
    0xC0000135: "DLL not found",
    0xC0000139: "entry point not found (a native DLL version conflict)",
    0xC0000374: "heap corruption",
    0xC0000409: "stack buffer overrun (the usual shape of a native abort)",
}


# The exit status Process.terminate() and Task Manager's End Task give a
# Windows process: TerminateProcess(handle, -1), reported unsigned.
_WINDOWS_TERMINATED = 0xFFFFFFFF


# Crash-relevant POSIX signal numbers, resolved without the host's signal enum:
# a code from a POSIX child must be decoded with POSIX numbering, and the Windows
# enum numbers SIGABRT differently and lacks several entries. Only signals whose
# numbers are identical across Linux and the BSD/macOS family are listed. SIGBUS
# is absent (7 on Linux, 10 on macOS) and is left to the host enum.
_POSIX_CRASH_SIGNALS = {
    4: "SIGILL",
    6: "SIGABRT",
    8: "SIGFPE",
    9: "SIGKILL",
    11: "SIGSEGV",
    13: "SIGPIPE",
    15: "SIGTERM",
}


def _posix_signal_name(number: int) -> str:
    """Name POSIX signal *number*, or return the bare number as a string.

    Order matters. The universal table wins first so the answer is the same on
    every platform for the signals that actually kill a native worker; the host
    enum is consulted only on a POSIX host, where it is authoritative for
    everything else (SIGBUS, SIGUSR1, real-time signals) and cannot be wrong
    about its own box."""
    name = _POSIX_CRASH_SIGNALS.get(number)
    if name:
        return name
    if os.name != "nt":
        try:
            import signal
            return signal.Signals(number).name
        except (ValueError, ImportError):
            pass
    return str(number)


def describe_exit_code(code, *, posix: Optional[bool] = None) -> str:
    """Render a dead child's exit *code* so a reader can act on it, e.g.
    ``"-4 (killed by signal SIGILL)"`` instead of ``"-4"``.

    The number is the most discriminating fact available about a native death:
    it separates an illegal instruction from a segfault from an abort, which are
    different families of cause.

    *posix* selects which OS convention the code follows, defaulting to this
    process's own. It is an explicit parameter rather than a bare ``os.name``
    read because the two conventions are mutually exclusive and each is
    unreachable from the other platform, so without it the POSIX branch could
    never be exercised by a test running on Windows.

    Never raises: this decorates an error message on a path that is already
    failing, so an unrecognised code degrades to the bare number.
    """
    if code is None:
        return "unknown"
    if posix is None:
        posix = os.name != "nt"
    try:
        code = int(code)
    except (TypeError, ValueError):
        return str(code)

    if posix:
        # POSIX: multiprocessing reports -N for death by signal N. A non-negative
        # code is an ordinary exit status and is left alone.
        if code < 0:
            return f"{code} (killed by signal {_posix_signal_name(-code)})"
        return str(code)

    # Windows: a negative code is not a signal. Process.terminate() calls
    # TerminateProcess(handle, -1), so -1 must not decode as a signal name.
    unsigned = code & 0xFFFFFFFF
    if unsigned == _WINDOWS_TERMINATED:
        return "-1 (the process was terminated)"
    name = _NTSTATUS_CRASH_NAMES.get(unsigned)
    if name:
        return f"{code} (0x{unsigned:08X}, {name})"
    return str(code)


def death_was_a_native_fault(code, *, trace_captured: bool = False,
                             posix: Optional[bool] = None) -> bool:
    """Whether a dead child's *code* ESTABLISHES that it died from a native
    fault, as opposed to exiting with an ordinary status.

    An uncaught Python exception in a worker exits 1, which is
    multiprocessing's own signature for that case rather than a genuine native
    abort, so it must not be worded as one.

    EVIDENCE USED, strongest first:

    * *trace_captured* - a faulthandler trace exists. DEFINITIVE: faulthandler
      only fires on SIGSEGV/SIGFPE/SIGABRT/SIGBUS/SIGILL, so a trace means a
      native signal, on either platform.
    * a NEGATIVE code under the POSIX convention: death by signal.
    * a Windows NTSTATUS-shaped code recognised as a crash status.

    Everything else answers FALSE, including codes that cannot be classified.
    This is a "has it been ESTABLISHED" predicate, not a guess: a Windows abort
    under an ARMED faulthandler exits 3, which is indistinguishable from an
    ordinary exit 3 on the code alone, and the trace is what settles it - which
    is why *trace_captured* leads rather than being a tiebreak.

    Never raises - it decorates a message on an already-failing path."""
    if trace_captured:
        return True
    if code is None:
        return False
    if posix is None:
        posix = os.name != "nt"
    try:
        code = int(code)
    except (TypeError, ValueError):
        return False
    if posix:
        return code < 0
    return (code & 0xFFFFFFFF) in _NTSTATUS_CRASH_NAMES


def real_base_python() -> Optional[Path]:
    """The real base interpreter directly under ``sys.base_prefix``
    (``<base_prefix>/python.exe``) - a single hop, unaffected by CPython's
    ``sys._base_executable`` (which assumes the base install's binary keeps
    its original basename; wrong once the running exe has been renamed, e.g.
    localm's branded ``LocaLM.exe`` copy - see module docstring and
    ``applaunch._base_interpreter``). Windows-only (the filename is
    hardcoded); returns None off Windows or if no such file exists."""
    if sys.platform != "win32":
        return None
    base_python = Path(sys.base_prefix) / "python.exe"
    return base_python if base_python.is_file() else None


def ensure_spawn_uses_venv_python() -> None:
    """Make ``multiprocessing.get_context("spawn")`` children spawn via the base
    interpreter directly (never a venv trampoline, never a possibly-renamed
    ``sys.executable``) - see module docstring. Windows-only; a no-op elsewhere.
    Best-effort: leaves multiprocessing's default untouched if the expected
    layout is not found - this must never block a normal launch, branded or
    not. Also starts the cleanup of what the child's GPU runtime leaves in the
    temp folder (``comgr_temp.watch``)."""
    from localm import comgr_temp
    comgr_temp.watch()
    base_python = real_base_python()
    if base_python is not None:
        multiprocessing.set_executable(str(base_python))


def interpreter_for_localm_children() -> str:
    """Interpreter path for a PLAIN ``subprocess`` child that must import localm
    and its venv-installed packages (e.g. the VRAM-probe daemon,
    ``Popen([exe, "-m", "localm...."])``).

    ``sys.executable`` is correct for a process launched via the venv (or the
    branded launcher living inside it): the exe sits next to ``pyvenv.cfg``, so
    a child running the same exe re-discovers the venv on its own. It is WRONG
    inside a Windows multiprocessing-spawn worker:
    ``ensure_spawn_uses_venv_python`` above spawns workers via the BASE
    interpreter (see the module docstring), and multiprocessing hands the worker
    the venv's ``sys.path`` as spawn-prep data rather than via the exe - so
    inside the worker ``sys.executable`` is a bare base python whose own
    children get no venv paths at all, and the GGUF worker's VRAM-probe daemon
    can then resolve neither the ``localm-llama-runtime`` wheel nor ``localm``
    itself on a non-dev install, answering ERR on every query.

    Resolution: a process already running inside the venv (``sys.prefix !=
    sys.base_prefix``) keeps ``sys.executable``. Otherwise the venv is found via
    the site-packages entries multiprocessing injected into ``sys.path`` (the
    ancestor holding ``pyvenv.cfg``) and its ``Scripts/python.exe``
    (``bin/python`` elsewhere) is returned. The venv trampoline is safe for
    THESE children: the WinError 6 failure that rules it out for multiprocessing
    workers is specific to mp's cross-process SEMAPHORE handle injection
    (``DuplicateHandle`` into the trampoline, not the real child - see the
    module docstring), while plain stdio pipes are standard handles, which the
    trampoline forwards to its child. Falls back to ``sys.executable`` when no
    venv is found (a system-python setup with localm on ``PYTHONPATH``)."""
    if sys.prefix != sys.base_prefix:
        return sys.executable
    for root in _venv_roots_on_sys_path():
        cand = (root / "Scripts" / "python.exe"
                if sys.platform == "win32" else root / "bin" / "python")
        if cand.is_file():
            return str(cand)
    return sys.executable


def _venv_roots_on_sys_path() -> Iterator[Path]:
    """Each venv root (the directory holding ``pyvenv.cfg``) that a
    ``site-packages`` entry of ``sys.path`` belongs to, in ``sys.path`` order.

    This is how a spawned worker finds the venv it serves: it runs as the base
    interpreter (see the module docstring), so the venv is visible only in the
    ``sys.path`` multiprocessing hands it, never in its own ``sys.prefix``."""
    for entry in sys.path:
        p = Path(entry)
        if p.name.lower() != "site-packages":
            continue
        # Windows: <venv>/Lib/site-packages (2 levels up); POSIX:
        # <venv>/lib/pythonX.Y/site-packages (3 levels up). pyvenv.cfg marks the root.
        for root in list(p.parents)[:3]:
            if (root / "pyvenv.cfg").is_file():
                yield root


def add_venv_dll_directories() -> list[str]:
    """Register the venv's DLL directories in THIS worker, the ones torch
    registers in a process started from the venv. Returns the directories this
    call added.

    torch finds them through the interpreter: on Windows, before loading its own
    DLLs, it registers ``<sys.exec_prefix>/Library/bin`` and
    ``<sys.exec_prefix>/bin`` with ``os.add_dll_directory``. ``Library/bin`` is
    where wheels that ship DLLs as data files install them, and that is the
    whole Intel oneAPI runtime a ``+xpu`` torch depends on (``intel-sycl-rt``'s
    ``sycl*.dll``, ``umf``, ``tcmlib``, the Unified Runtime loader and its
    Level Zero adapter, oneMKL). In a worker, ``sys.exec_prefix`` is the base
    install (see the module docstring), so ``import torch`` on an Intel XPU
    install failed there with ``[WinError 126] ... Error loading
    "...c10_xpu.dll" or one of its dependencies``, while the same import worked
    in the server process (GitHub issue #1989).

    This registers the same two directories under the venv found on
    ``sys.path`` (:func:`_venv_roots_on_sys_path`), and nothing else: ``PATH``
    is left alone, as torch leaves it in a process started from the venv.

    Call at the top of a worker's process-main, before anything imports torch.
    Only the HF worker calls it, through ``_hf_runner.prepare_worker_process``
    (which ``localm doctor``'s HF-backend probe shares): it is the worker that
    runs torch. The GGUF worker in particular keeps its search path as it is,
    because these directories would put the oneAPI runtime an XPU torch
    installs on the search path of the SYCL llama.cpp runtime, which ships its
    own copies of many of the same DLLs (see
    ``discover._torch_gpu_probe_known_doomed``).

    Windows-only. A no-op in a process already running from the venv (torch
    registers these itself there), when no venv is on ``sys.path``, and for a
    directory that does not exist. Idempotent, and never raises: a directory
    that cannot be registered is skipped, and the import then fails as it did
    without this call."""
    if sys.platform != "win32" or sys.prefix != sys.base_prefix:
        return []
    add = getattr(os, "add_dll_directory", None)
    if add is None:
        return []
    try:
        root = next(_venv_roots_on_sys_path(), None)
    except Exception:
        return []   # an unreadable or odd sys.path entry: leave the worker as it was
    if root is None:
        return []
    added = []
    for d in (root / "Library" / "bin", root / "bin"):
        key = os.path.normcase(str(d))
        if key in _venv_dll_directories:
            continue
        try:
            if not d.is_dir():
                continue
            _venv_dll_directories[key] = add(str(d))
        except OSError:
            continue
        added.append(str(d))
    return added


def install_parent_death_watchdog() -> bool:
    """Make THIS spawned worker process die when its parent dies - HOWEVER the
    parent died, including an uncatchable hard kill (Windows TerminateProcess /
    Task Manager "End Task", POSIX SIGKILL) where NO parent-side code runs.

    Call at the very top of a worker's process-main. Returns True if the
    watchdog thread was installed, False if there is nothing to watch (the main
    process) or the mechanism is unavailable.

    Needed even though every worker is spawned ``daemon=True``:
    multiprocessing's daemon-child reclamation is an atexit hook
    (``multiprocessing.util._exit_function``), and atexit never runs under a
    hard kill. Every localm reclamation path (``ModelRunner.shutdown()`` on
    unload, ``embedder.release_for_exit()`` on stop/restart) is parent-side
    Python, which by definition does not run when the parent is force-killed.
    Without this, a force-closed or End-Task'd server leaves its model worker
    alive, holding its model resident in VRAM indefinitely, and the next start
    plans against a card that is mostly full.

    HOW: multiprocessing ALREADY hands a spawned child a waitable parent
    sentinel (Windows: an ``OpenProcess(SYNCHRONIZE)`` handle; POSIX: a dup'd
    pipe fd), exposed as ``multiprocessing.parent_process().join()``, which
    blocks until the parent terminates, signalled by the kernel no matter how
    the parent died. A tiny daemon thread waits on it and, the instant it fires,
    ``os._exit(0)``s.

    ``os._exit``, not ``worker.close()`` or ``sys.exit``: a model's ``close()``
    takes the generation lock that is held during a native decode, so a polite
    close mid-generation would deadlock - and the parent is already gone, so an
    immediate process exit both frees the VRAM and cannot hang. The native
    binding is a ctypes ``CDLL``, which releases the GIL during
    ``llama_decode``, so this thread still gets the GIL to run even while the
    worker is mid-token.

    Fully guarded and idempotent: a no-op in the main process
    (``parent_process()`` is None there) and if anything is unavailable, so it
    can never block a normal worker start."""
    global _parent_death_watchdog_installed
    if _parent_death_watchdog_installed:
        return True
    try:
        parent = multiprocessing.parent_process()
    except Exception:
        return False
    if parent is None:
        return False   # the main process, not a spawned child - nothing to watch

    def _wait_and_die() -> None:
        try:
            parent.join()   # blocks on the kernel sentinel until the parent dies
        except Exception:
            # Could not wait on the parent sentinel: leave the worker running
            # rather than kill one whose parent may still be alive.
            return
        # The parent is gone; exit now so this process (and its VRAM) does not
        # outlive it. os._exit, never a clean shutdown - see the docstring.
        os._exit(0)

    try:
        threading.Thread(target=_wait_and_die, daemon=True,
                         name="localm-parent-death-watch").start()
    except Exception:
        return False
    _parent_death_watchdog_installed = True
    return True


def suppress_native_error_dialogs() -> bool:
    """Stop Windows from popping a blocking modal dialog ("... Entry Point Not
    Found", "... has stopped working") when a native DLL load fails in THIS
    process, so the failure surfaces as an ordinary catchable exception
    instead - matching what every ctypes.CDLL()/load_lib() caller in this
    codebase already assumes and handles (e.g.
    VramSizingMixin._free_total_vram_bytes).

    ctypes wraps a native DLL load in Windows SEH, so a bad DLL DOES raise a
    catchable exception rather than crashing the interpreter, but by default
    Windows' own critical-error handler shows its blocking dialog FIRST, before
    that exception ever reaches Python.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) makes the
    failing call return an error to its caller instead of ever presenting UI.

    Call at the very top of a worker's process-main, alongside
    install_parent_death_watchdog(). A worker process's whole reason to exist is
    running native code, so suppressing the OS's error UI for its entire
    lifetime is correct there, unlike the main process, which stays interactive
    and may want the standard OS UI for genuine hardware issues unrelated to
    this codebase's own native bindings.

    Windows-only; a no-op elsewhere. Idempotent (a second call in the same
    process is a cheap no-op). Best-effort: never raises, so it can never block
    a normal worker start."""
    global _native_error_dialogs_suppressed
    if _native_error_dialogs_suppressed:
        return True
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        SEM_FAILCRITICALERRORS = 0x0001
        SEM_NOGPFAULTERRORBOX = 0x0002
        ctypes.windll.kernel32.SetErrorMode(  # type: ignore[attr-defined]
            SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX)
    except Exception:
        return False
    _native_error_dialogs_suppressed = True
    return True


def ignore_interrupt_signals() -> bool:
    """Make THIS spawned worker deaf to a console interrupt (Ctrl+C, Ctrl+Break).

    Call at the very top of a worker's process-main, alongside
    install_parent_death_watchdog(). Returns True when the worker is now
    ignoring interrupts, False in the main process (which stays interruptible)
    or when the mechanism is unavailable.

    A console interrupt reaches EVERY process on the console, not only the one
    being typed at, so a worker receives interrupts aimed at its parent. The
    parent remains the only thing that stops this worker: its shutdown command
    on unload/stop, or install_parent_death_watchdog.

    No-op in the main process (parent_process() is None there). Idempotent and
    fully guarded: never raises, so it can never block a normal worker start."""
    global _interrupts_ignored
    if _interrupts_ignored:
        return True
    try:
        if multiprocessing.parent_process() is None:
            return False   # the main process, not a spawned child
    except Exception:
        return False

    import signal
    applied = False
    for name in ("SIGINT", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, signal.SIG_IGN)
            applied = True
        except (OSError, ValueError, RuntimeError):
            pass   # absent on this platform, or not this process's main thread
    if sys.platform == "win32":
        # Drop CTRL_C_EVENT at the OS, before the CRT would raise SIGINT.
        try:
            import ctypes
            if ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True):  # type: ignore[attr-defined]
                applied = True
        except Exception:
            pass
    if not applied:
        return False
    _interrupts_ignored = True
    return True


def lower_memory_priority() -> bool:
    """Set THIS process's memory priority to MEMORY_PRIORITY_VERY_LOW
    (``SetProcessInformation`` with ``ProcessMemoryPriority``) for the rest of
    the process's life; processes it starts afterwards inherit it.

    Returns True when the call succeeded, False on another platform or when it
    failed (the Windows error code is then in ``ctypes.get_last_error()``).
    Windows-only. Idempotent. Never raises."""
    global _memory_priority_lowered
    if _memory_priority_lowered:
        return True
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _MemoryPriorityInformation(ctypes.Structure):
            _fields_ = [("MemoryPriority", wintypes.ULONG)]

        process_memory_priority = 0
        memory_priority_very_low = 1
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        info = _MemoryPriorityInformation(memory_priority_very_low)
        ok = kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), process_memory_priority,
            ctypes.byref(info), ctypes.sizeof(info))
    except Exception:
        return False
    if not ok:
        return False
    _memory_priority_lowered = True
    return True


def memory_priority() -> Optional[int]:
    """THIS process's memory priority as ``GetProcessInformation`` with
    ``ProcessMemoryPriority`` reads it (1 is MEMORY_PRIORITY_VERY_LOW, 5
    MEMORY_PRIORITY_NORMAL). None on another platform or when the call fails.
    Windows-only. Never raises."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _MemoryPriorityInformation(ctypes.Structure):
            _fields_ = [("MemoryPriority", wintypes.ULONG)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.GetProcessInformation.restype = wintypes.BOOL
        info = _MemoryPriorityInformation(0)
        if not kernel32.GetProcessInformation(
                kernel32.GetCurrentProcess(), 0, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        return int(info.MemoryPriority)
    except Exception:
        return None


def prepare_localm_process(process: str) -> Optional[int]:
    """What every localm process does first, once its log handlers exist: lower its
    memory priority and log the outcome naming *process*
    (:func:`lower_and_report_memory_priority`, whose value this returns), and put
    ``filetimes.utime`` in the place of ``os.utime``, so a busy disk does not stop
    the other Python threads (:func:`localm.filetimes.install`). Never raises."""
    from localm import filetimes
    filetimes.install()
    return lower_and_report_memory_priority(process)


def lower_and_report_memory_priority(process: str) -> Optional[int]:
    """Lower THIS process's memory priority to MEMORY_PRIORITY_VERY_LOW
    (:func:`lower_memory_priority`), read it back (:func:`memory_priority`)
    and log the outcome once, naming *process*: INFO when the read-back is 1,
    a WARNING otherwise on Windows, a DEBUG line elsewhere (no memory priority
    to set), on the ``localm`` logger. Returns the read-back value. Called through
    :func:`prepare_localm_process`; child processes inherit the priority as well.
    Never raises."""
    import logging
    lowered = lower_memory_priority()
    read_back = memory_priority()
    if sys.platform != "win32":
        level, msg, args = (logging.DEBUG, "%s: no process memory priority on this platform",
                            (process,))
    elif lowered and read_back == 1:
        level, msg, args = (logging.INFO, "%s: memory priority very low (read back %d)",
                            (process, read_back))
    else:
        level, msg, args = (logging.WARNING,
                            "%s: memory priority not lowered (set %s, read back %s); its "
                            "pages are not repurposed before other programs'",
                            (process, "ok" if lowered else f"failed, error {_last_error()}",
                             read_back))
    try:
        logging.getLogger("localm").log(level, msg, *args)
    except Exception:
        pass
    return read_back


def _last_error() -> int:
    """``ctypes.get_last_error()``, 0 when it cannot be read."""
    try:
        import ctypes
        get_last_error = getattr(ctypes, "get_last_error", None)
        return int(get_last_error()) if get_last_error else 0
    except Exception:
        return 0
