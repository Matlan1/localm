# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``localm setup-llama`` click command.
"""

from __future__ import annotations

import contextlib
import datetime
import functools
import hashlib
import io
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Optional

import click
from rich.markup import escape

from localm.debuglog import logger
from localm.setup_llama._common import _net_allowed, _require_network_allowed, console
from localm.setup_llama.assets import _require_backend_here, _require_prebuilt
from localm.setup_llama.pins import _ROCM_BUILD, _ROCM_TAG
from localm.setup_llama.download import ArtifactError
from localm.setup_llama.runtime_dir import (_exit_provisioning_busy, _exit_runtime_in_use,
                                            _read_backend_choice, _record_backend_choice,
                                            _record_provisioned_backend,
                                            ProvisioningBusyError, RuntimeInUseError)
from localm.setup_llama.versions import (_apply_version_request, _pin_note_for_backend,
                                         _record_runtime_history)
from localm.setup_llama.card_family import (CARD_AWAY, current_family, foreign_build, moved_card,
                                          moved_card_note, note_cards, replacement_backend)
from localm.setup_llama.cuda import _ARM64_CUDA_LINES, _CUDA_LINE
from localm.setup_llama.provision import (BUILD_UNUSABLE_EXIT, _provision_with_fallback,
                                          _refuse_other_backend)
from localm.setup_llama.rocm_cpu import installed_cpu_overlay
import localm.setup_llama as _sl
from localm.console import SafeConsole
from localm.setup_llama import load_probe

# The complete set of values --backend accepts, and the ONE place that decides
# it. Public and module-level rather than inline in the click.Choice below,
# because a second surface now offers the same choice: the GUI's runtime route
# validates a caller-supplied backend against this, so a name the CLI accepts
# and the route rejects (or the reverse) is not representable. "auto" is a real
# member, not a sentinel - it is what a bare `setup-llama` resolves through
# _auto_backend, and it is the right default for a first provision.
BACKENDS: tuple[str, ...] = ("auto", "vulkan", "cuda", "sycl", "hip", "cpu",
                               "metal", "amd-rocm")


def _describe_build(folder: Path) -> list:
    """Name, size, date and sha256 of the llama libraries in *folder*; no folder
    path. A file that cannot be read is listed with the reason."""
    lines = []
    for lib in sorted(folder.glob("*llama*")):
        try:
            stat = lib.stat()
            digest = hashlib.sha256(lib.read_bytes()).hexdigest()
            when = datetime.datetime.fromtimestamp(stat.st_mtime).date().isoformat()
            lines.append(f"{lib.name}: {stat.st_size} bytes, {when}, sha256 {digest}")
        except OSError as e:
            lines.append(f"{lib.name}: could not be read ({e.__class__.__name__})")
    return lines


def _without_folder(text: str, folder: str) -> str:
    """*text* with every spelling of *folder* replaced by ``<own-build>``."""
    spellings = set()
    given = [folder] if os.path.isabs(folder) or "/" in folder or "\\" in folder else []
    # A bare relative name ("build") is an ordinary word in the text around it.
    for form in (*given, str(Path(folder).absolute()), str(Path(folder).resolve())):
        spellings.update((form, form.replace("\\", "/"), form.replace("\\", "\\\\")))
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for form in sorted(spellings, key=len, reverse=True):
        if len(form) > 3:
            text = re.sub(re.escape(form), "<own-build>", text, flags=flags)
    return text


def _record_failure(log: str, code, printed: str, own_build: bool, from_dir=None,
                    error: str = "") -> None:
    """Append *printed* (what this command printed), *error*, the last load test's
    whole output and, for a build the user supplied, that build's libraries to
    *log*. A log that cannot be written is said on the console."""
    parts = [printed.strip(), error, load_probe.last_failed_output]
    if own_build:
        folder = Path(from_dir) if from_dir else _sl._repo_runtime_lib()
        parts.append("Own llama.cpp build:\n" + "\n".join(_describe_build(folder)))
    body = "\n\n".join(p for p in parts if p)
    if from_dir:
        body = _without_folder(body, str(from_dir))
    entry = (f"=== setup step: setup-llama\nwhen: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}\n"
             f"exit code: {code}\n\n{body}\n\n")
    try:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8", errors="replace", newline="\n") as out:
            out.write(entry)
    except OSError as e:
        console.print(f"[yellow]This step's output could not be recorded "
                      f"({e.__class__.__name__}).[/yellow]")


def _keeps_failure(command):
    """When $LOCALM_SETUP_FAILURE_LOG names a file (setup sets it), a run that
    fails appends its output there for the problem report."""
    @functools.wraps(command)
    def run(*args, **kwargs):
        log = os.environ.get("LOCALM_SETUP_FAILURE_LOG")
        if not log:
            return command(*args, **kwargs)
        def own_build() -> bool:
            return (bool(kwargs.get("from_dir"))
                    or _sl._provisioned_backend(_sl._repo_runtime_lib()) == "custom")

        # Everything printed is also written unwrapped, so no path is split.
        printed = io.StringIO()
        kept = SafeConsole(file=printed, width=4096, force_terminal=False, highlight=False)
        previous = console.__dict__.get("print")
        show = console.print

        def both(*objects, **options):
            show(*objects, **options)
            kept.print(*objects, **options)

        def failed(code, error: str = "") -> None:
            _record_failure(log, code, printed.getvalue(), own_build(), from_dir, error)

        console.print = both
        from_dir = kwargs.get("from_dir")
        try:
            return command(*args, **kwargs)
        except SystemExit as e:
            if e.code not in (None, 0):
                failed(e.code)
            raise
        except (click.Abort, click.exceptions.Exit):
            raise
        except click.ClickException as e:
            failed(e.exit_code, e.format_message())
            raise
        except Exception:
            failed(1, traceback.format_exc())
            raise
        finally:
            if previous is None:
                del console.__dict__["print"]
            else:
                console.print = previous
    return run


@click.command("setup-llama", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--from", "from_dir", default=None, type=click.Path(exists=True, file_okay=False),
              help="Copy binaries from a local llama.cpp build directory instead of downloading.")
@click.option("--backend", default="auto",
              type=click.Choice(list(BACKENDS), case_sensitive=False),
              help="Which prebuilt to fetch. 'auto' detects your GPU and picks "
                   "the best-performing backend it can run out of the box: cuda "
                   "for NVIDIA on both Windows and Linux (self-contained, falls "
                   "back to vulkan if the driver is too old); the self-contained "
                   "ROCm build for AMD on Windows (RX 6000, 7000, 9000 and the other "
                   "families it is built for); hip for AMD elsewhere "
                   "when a system ROCm 7 or newer is installed; sycl for Intel on "
                   "Windows (self-contained); vulkan for Intel on Linux and for "
                   "AMD without it, and when the GPU cannot be read; cpu if no GPU.")
@click.option("--url", default=None, help="Override with an explicit prebuilt archive URL.")
@click.option("--sha256", "sha256", default=None,
              help="Expected sha256 of the downloaded archive. When given, the "
                   "download is refused unless its digest matches (opt-in "
                   "integrity pin).")
@click.option("--force", is_flag=True, help="Re-provision even if binaries are already present.")
@click.option("--tag", "tag", default=None, metavar="TAG",
              help="Install a specific llama.cpp release (e.g. 'b10355') and PIN "
                   "it, so later setup-llama runs and 'localm update' keep that "
                   "exact build. Two words are special: 'latest' opts in to "
                   "upstream's newest release, which localm has not tested, and "
                   "'default' returns to the build localm ships and confirmed.")
@click.option("--rollback", is_flag=True,
              help="Go back to the previous llama.cpp build recorded for this "
                   "backend and pin it. For when an upstream release turns out to "
                   "be broken on your hardware. See 'localm doctor' for what is "
                   "installed now.")
@click.option("--cuda-line", "cuda_line", default=None,
              type=click.Choice(["cuda-12", "cuda-13"], case_sensitive=False),
              help="With --backend cuda on Linux: fetch the CUDA build and runtime "
                   "libraries of this line without an NVIDIA GPU present, for building "
                   "container images. cuda-12 covers every architecture before "
                   "Blackwell, cuda-13 is for Blackwell and is the only line with an "
                   "ARM64 build. The driver check and the load "
                   "test are skipped, the runtime is recorded as not load-tested, and "
                   "the container's start check tests it on the GPU host.")
@click.option("--keep-choice", "keep_choice", is_flag=True, hidden=True,
              help="Re-provision without changing the recorded backend choice "
                   "(used by 'localm update').")
@click.option("--only", "only", is_flag=True, hidden=True,
              help="Try no other build and no other backend when this one does not "
                   "work (used by 'localm update').")
@click.option("--into", "into", default=None, hidden=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Provision and test in this folder and leave the installed runtime "
                   "as it is (used by 'localm update').")
@click.option("--prove", "prove", default=None, hidden=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Test the runtime in this folder and exit (used by 'localm update').")
@click.option("--ask", "ask", is_flag=True, hidden=True,
              help="Report when the new build is ready and replace the installed one once "
                   "\"go\" was read (used by the page).")
@click.option("--yes", "-y", "assume_yes", is_flag=True,
              help="Non-interactive: accept the recommended action at every prompt "
                   "(e.g. fetch the self-contained CUDA runtime). Used by the "
                   "one-click installer and for scripted setups.")
@_keeps_failure
def main(from_dir: Optional[str], backend: str, url: Optional[str],
         sha256: Optional[str], force: bool, tag: Optional[str],
         rollback: bool, assume_yes: bool, cuda_line: Optional[str] = None,
         keep_choice: bool = False, only: bool = False, into: Optional[Path] = None,
         prove: Optional[Path] = None, ask: bool = False) -> None:
    """Download or copy the native llama.cpp binaries into localm's own venv.

    The chosen backend is load-tested after provisioning. If it cannot load on
    this machine, your pick is NOT changed silently: for a vendor backend
    (cuda/hip/sycl/amd-rocm, e.g. CUDA without a new-enough driver) setup
    explains why and (interactively) offers the universal Vulkan build
    instead, or - in a non-interactive install - falls back with a loud
    warning and tells you how to retry your backend once the cause is fixed.
    vulkan and cpu are themselves the universal builds, so a failure there
    instead names the missing piece and offers a retry, then reports the
    cause and stops rather than silently degrading.

    By default the llama.cpp build this localm release confirmed is installed.
    --tag <tag> pins another exact release, --tag latest tracks upstream's
    newest (untested here), --tag default returns to the confirmed build, and
    --rollback returns to the previous one. The choice sticks across
    'localm update'.

    \b
      localm setup-llama                        # auto-detect GPU, fetch the right prebuilt
      localm setup-llama --backend vulkan       # universal GPU build (any vendor)
      localm setup-llama --backend cuda         # NVIDIA: checks the driver, fetches a
                                                #   self-contained CUDA runtime (no Toolkit)
      localm setup-llama --backend cpu          # no GPU
      localm setup-llama --backend cuda --cuda-line cuda-12   # image build, no GPU
      localm setup-llama --from /path/to/llama.cpp/build/bin
      localm setup-llama --url https://.../llama-...zip
      localm setup-llama --sha256 <hex>         # pin the expected archive digest
      localm setup-llama --tag b10355           # install exactly b10355 and keep it
      localm setup-llama --tag latest           # track upstream's newest (untested here)
      localm setup-llama --tag default          # back to the build localm confirmed
      localm setup-llama --rollback             # back to the previous build
    """
    lib_name = _sl._lib_name()
    target = _sl._repo_runtime_lib()
    _sl.set_vc_unattended(assume_yes)
    if prove is not None:
        _prove(prove)
        return
    if into is not None:
        force = keep_choice = only = True
    if cuda_line:
        cuda_line = cuda_line.lower()
        _require_staging_context(backend, cuda_line, from_dir, url, rollback)
    if not (from_dir or url):
        _require_backend_here(backend.lower())
    if not from_dir and (tag is not None or rollback or force):
        _refuse_when_net_off()
    pin_before = _stored_pin()
    _apply_version_request(tag, rollback, backend, from_dir, url)
    # A version request is inherently a re-provision: the guard below compares
    # BACKENDS, and the whole point here is to change the BUILD while the
    # backend stays the same. Without this an explicit --tag/--rollback on an
    # already-provisioned box would print "Already provisioned" and change
    # nothing, having just moved the pin - the worst outcome available, because
    # the config and the disk would then disagree with no sign of it.
    if tag is not None or rollback:
        force = True
        installed = _sl._provisioned_backend(target)
        # With no backend named, the build change applies to the installed
        # backend when it is one a release provides; otherwise the backend is
        # detected.
        if backend.lower() == "auto" and installed in BACKENDS:
            backend = installed
        # A build change of the installed backend is not a backend choice.
        if backend.lower() in ("auto", installed or ""):
            keep_choice = True
    target.mkdir(parents=True, exist_ok=True)
    if into is None and _settle(target):
        force = True

    if _keeps_existing_install(target, lib_name, backend, force, assume_yes, from_dir,
                               keep_choice):
        return
    if not from_dir:
        _refuse_when_net_off()

    # The provisioning lock: two processes provisioning the same target must not
    # interleave. The new build is fetched and tested in a folder of its own; the
    # installed one is replaced at the end, whole (runtime_dir.put_in_place).
    vc_absent = False
    installed_now: Optional[tuple] = None
    try:
        with _sl._provisioning_lock(target), _restoring_pin(pin_before):
            with _sl.staged_runtime(target, into) as staged:
                if cuda_line:
                    installed_now = _provision_staged_cuda(cuda_line, staged, lib_name, sha256)
                elif from_dir:
                    _provision_from_dir(from_dir, staged, lib_name)
                elif url:
                    _provision_from_url(url, staged, lib_name, sha256)
                else:
                    installed_now = _provision_release(backend, staged, sha256, assume_yes,
                                                       keep_choice=keep_choice, only=only)
                vc_absent = (not cuda_line and _sl.vc_runtime_missing(staged)
                             and not _sl._native_loads_ok()[0])
                if into is None:
                    if ask:
                        _wait_for_go()
                    else:
                        _warn_of_cut_replies(target)
                    _put_in_place(target, staged)
            if into is None:
                if installed_now:
                    _record_runtime_history(*installed_now)
                _refresh_install_record(target)
                if not vc_absent and not cuda_line:
                    _sl._verify()
    except ProvisioningBusyError as e:
        _restore_pin(pin_before)
        _exit_provisioning_busy(e)
    if cuda_line:
        _say_staged_cuda(cuda_line, target)
    if vc_absent:
        _exit_vc_runtime_absent()


@contextlib.contextmanager
def _restoring_pin(before: Optional[str]):
    """Put the llama.cpp pin back (:func:`_restore_pin`) when the block fails."""
    failed = True
    try:
        yield
        failed = False
    except SystemExit as e:
        failed = e.code not in (0, None)
        raise
    finally:
        if failed:
            _restore_pin(before)


def _settle(target: Path) -> bool:
    """Put the runtime in *target* back when a process that was replacing it ended.
    Returns whether it is incomplete for good and has to be installed again. Exits
    non-zero when a program has to end first."""
    import os

    from localm.update_mechanism import steps
    try:
        broken = steps.mend(Path(os.path.realpath(target)).parent)
    except (steps.Failed, *steps.STEP_ERRORS) as e:
        console.print(f"[red]The runtime in {escape(str(target))} could not be put back after "
                      f"an interrupted setup:[/red] {escape(str(e))}")
        sys.exit(1)
    if broken:
        console.print(f"[yellow]The runtime in {escape(str(target))} is incomplete after an "
                      "interrupted setup and is installed again.[/yellow]")
    return broken


def _wait_for_go() -> None:
    """Say that the build is ready (a ``ready`` frame for the job that runs this) and wait for
    "go". Exits when the program that asked ended instead."""
    import json

    from localm.model_manager import PROGRESS_SENTINEL
    print(PROGRESS_SENTINEL + json.dumps({"type": "ready"}), flush=True)
    if sys.stdin.readline().strip() != "go":
        console.print("[yellow]Stopped before the installed runtime was touched.[/yellow]")
        sys.exit(1)


def _warn_of_cut_replies(target: Path) -> None:
    """Say so when a running LocaLM has the runtime in *target* loaded."""
    from localm.setup_llama.runtime_dir import engine_workers
    try:
        running = engine_workers(target)
    except OSError as e:
        logger.warning("could not tell whether a LocaLM uses the runtime: %s", e)
        running = []
    if running:
        console.print("[yellow]A running LocaLM has the runtime loaded: a reply it is writing "
                      "now breaks off.[/yellow]")


def _put_in_place(target: Path, staged: Path) -> None:
    """Replace the runtime in *target* by the one in *staged*
    (``runtime_dir.put_in_place``). Exits non-zero when it cannot be replaced."""
    from localm.update_mechanism import steps
    try:
        _sl.put_in_place(target, staged)
    except (steps.STEP_ERRORS + (steps.Failed,)) as e:
        console.print(f"[red]The new build could not be put in place:[/red] {escape(str(e))}")
        if not getattr(e, "errors", None):
            console.print("[green]The runtime that was installed before is in place.[/green]")
        sys.exit(1)


def _prove(folder: Path) -> None:
    """Test that the runtime in *folder* works on this machine (``--prove``). Exits
    with ``BUILD_UNUSABLE_EXIT`` when it does not, and with 1 when there is none or it
    could not be tested."""
    import os

    from localm.setup_llama.provision import _chosen_backend_loads
    os.environ["LLAMA_CPP_LIB"] = str(folder / _sl._lib_name())
    backend = _sl._provisioned_backend(folder) or "cpu"
    if not (folder / _sl._lib_name()).is_file():
        console.print(f"[red]There is no runtime in {escape(str(folder))}.[/red]")
        sys.exit(1)
    ok, detail = _chosen_backend_loads(backend)
    if not ok:
        console.print(f"[red]The {backend} runtime does not work here:[/red] "
                      f"{escape(str(detail))}")
        sys.exit(BUILD_UNUSABLE_EXIT)
    console.print(f"[green]OK - the {backend} runtime works on this machine.[/green]")


def _exit_vc_runtime_absent() -> None:
    """Exit with :data:`localm.setup_spec.VC_RUNTIME_ABSENT_EXIT`: the runtime is
    in place and recorded, and cannot load until Windows has the Microsoft
    Visual C++ Redistributable (the message saying so is already printed)."""
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    sys.exit(VC_RUNTIME_ABSENT_EXIT)


def _vc_runtime_for_kept_install(target: Path, have: Optional[str]) -> None:
    """Windows, when the installed runtime is kept: when the Microsoft Visual
    C++ runtime it needs is missing, offer it (:func:`localm.setup_llama.offer_vc_runtime`);
    after an install, add the amd-rocm SIMD CPU backend when it is not in place
    and load-test the runtime again. When it is not installed, exits with
    :data:`localm.setup_spec.VC_RUNTIME_ABSENT_EXIT` unless the installed
    runtime loads anyway (an older Visual C++ runtime). Exits 1 when the
    runtime still does not load after an install. Returns when nothing is
    missing or the runtime loads."""
    if not _sl.vc_runtime_missing(target):
        return
    if not _sl.offer_vc_runtime(target):
        if _sl._native_loads_ok()[0]:
            return
        _exit_vc_runtime_absent()
    if have == "amd-rocm" and installed_cpu_overlay(target) is None:
        try:
            with _sl._provisioning_lock(target):
                _sl.install_rocm_simd_cpu(target)
                _record_provisioned_backend(target, "amd-rocm", build=_sl.rocm_build(target))
        except ProvisioningBusyError as e:
            _exit_provisioning_busy(e)
    loaded, detail = _sl._native_loads_ok()
    if not loaded:
        console.print(f"[red]The installed runtime still does not load:[/red] "
                      f"{escape(str(detail))}")
        sys.exit(1)
    console.print("[green]OK - the installed runtime loads on this machine now.[/green]")


def _stored_pin() -> Optional[str]:
    """The raw ``llama_runtime_pin`` config value, or None when it cannot be read."""
    from localm import config
    try:
        return config.load_config().get("llama_runtime_pin")
    except Exception as e:
        logger.debug("could not read llama_runtime_pin: %s", e)
        return None


def _restore_pin(before: Optional[str]) -> None:
    """Put ``llama_runtime_pin`` back to *before* when a failed provision moved it."""
    if _stored_pin() == before:
        return
    from localm import config

    def _put(cfg: dict) -> None:
        if before is None:
            cfg.pop("llama_runtime_pin", None)
        else:
            cfg["llama_runtime_pin"] = before
    try:
        config.update_config(_put)
        console.print("[yellow]The llama.cpp pin is back to what it was before.[/yellow]")
    except Exception as e:
        console.print(f"[red]Could not put the llama.cpp pin back:[/red] {escape(str(e))}")


def _refuse_when_net_off() -> None:
    """Exit non-zero, having changed nothing, when ``net_mode`` is ``off``
    (unless ``net_allow_model_downloads`` exempts downloads)."""
    from localm import netpolicy
    try:
        _require_network_allowed()
    except netpolicy.NetworkPolicyError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)


def _require_staging_context(backend: str, cuda_line: str, from_dir: Optional[str],
                             url: Optional[str], rollback: bool) -> None:
    """Exit non-zero unless --cuda-line is used with --backend cuda on Linux and
    without --from, --url or --rollback, and names a line this CPU architecture
    has a build for. Nothing on disk has been touched when it exits."""
    problem = None
    if backend.lower() != "cuda":
        problem = "--cuda-line needs --backend cuda"
    elif sys.platform != "linux":
        problem = "--cuda-line is only available on Linux"
    elif from_dir or url or rollback:
        problem = "--cuda-line cannot be combined with --from, --url or --rollback"
    elif _sl._machine_arch() == "arm64" and cuda_line not in _ARM64_CUDA_LINES:
        problem = f"--cuda-line {cuda_line} has no ARM64 build (only cuda-13 does)"
    if problem:
        console.print(f"[red]{problem}.[/red]")
        sys.exit(2)


def _provision_staged_cuda(cuda_line: str, target: Path, lib_name: str,
                           sha256: Optional[str]) -> tuple:
    """Fetch the *cuda_line* CUDA build and runtime libraries into *target*
    without testing that they load, and record that they were not tested. Returns
    the backend and build for the runtime history.

    Exits non-zero when the fetch fails or the archive holds no library; it never
    falls back to another backend."""
    console.print(f"[bold yellow]Staging the {cuda_line} CUDA runtime without a GPU.[/bold yellow] "
                  "The NVIDIA driver check and the load test are skipped.")
    _pin_note_for_backend("cuda")
    used_tag: Optional[str] = None
    try:
        used_tag = _sl._replace_target(
            target, lambda staging: _sl._provision_backend("cuda", staging, sha256, True,
                                                           cuda_line))
    except RuntimeInUseError as e:
        _exit_runtime_in_use(e)
    except click.ClickException as e:
        console.print(f"[red]Staging {cuda_line} failed:[/red] {escape(e.message)}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Staging {cuda_line} failed:[/red] {escape(str(e))}")
        sys.exit(1)
    if not (target / lib_name).exists():
        console.print(f"[red]The {cuda_line} archive did not contain {lib_name}.[/red]")
        sys.exit(1)
    _sl._install_runtime_wheel(_sl._runtime_pkg_dir())
    _record_provisioned_backend(target, "cuda", build=used_tag, family=cuda_line)
    _record_backend_choice(target, None)
    try:
        _sl.record_staged_cuda(target, cuda_line)
    except OSError as e:
        console.print(f"[red]Could not record the staged runtime in "
                      f"{escape(str(target))}:[/red] {escape(str(e))}")
        sys.exit(1)
    return "cuda", used_tag


def _say_staged_cuda(cuda_line: str, target: Path) -> None:
    console.print(f"[yellow]Staged the {cuda_line} CUDA runtime in {escape(str(target))}. It has NOT "
                  "been load-tested: a container started from this image tests it on "
                  "the GPU host before serving.[/yellow]")


def _keeps_existing_install(target: Path, lib_name: str, backend: str, force: bool,
                            assume_yes: bool, from_dir: Optional[str] = None,
                            keep_choice: bool = False) -> bool:
    """Whether the runtime already in *target* is kept, which ends the command.
    False means provisioning goes ahead; what it replaces has then been
    printed. *keep_choice* leaves a recorded choice of another backend in place.
    Exits 1 when the kept runtime is the user's own build and does not load."""
    already = (target / lib_name).exists()
    if already and not force:
        # Backend-aware guard: 'auto' means "give me something that works",
        # and something already does, so do not re-download. An EXPLICIT backend
        # is honoured - short-circuit only when we can confirm THAT backend is the
        # one on disk; otherwise (a different recorded backend, or none recorded)
        # fall through and provision what the user asked for. This is what lets
        # `setup-llama --backend cuda` on a box that already has a vulkan/cpu build
        # actually fetch CUDA, instead of keeping the old runtime silently.
        want = backend.lower()
        have = _sl._provisioned_backend(target)
        moved = moved_card(target, have) if want in ("auto", have) else None
        if moved:
            console.print(f"[yellow]Not keeping it: {moved_card_note(have or "", moved)}. "
                          f"Installing the runtime for this GPU.[/yellow]")
        replaced = replacement_backend(have) if want == "auto" else ""
        if replaced:
            console.print(f"[yellow]Not keeping it: the {have} build has no kernels for this "
                          f"GPU. Installing the {replaced} build.[/yellow]")
        if want == "auto" and not moved and not replaced:
            replaced = _fitting_build(have)
            if replaced:
                console.print(f"[yellow]Not keeping it: the {have} build cannot use a graphics "
                              f"card of this PC. Installing the {replaced} build.[/yellow]")
        if not moved and not replaced and (want == "auto" or (have is not None and have == want)):
            # Name the BUILD as well as the backend when it is recorded, so
            # "which llama.cpp is on this box" is answerable without inspecting
            # library filenames.
            build = _sl._provisioned_build(target) if have else None
            label = f" ({have} {build})" if build else (f" ({have})" if have else "")
            console.print(f"[green]Already provisioned[/green]{escape(label)} at {escape(str(target))}")
            newer = _release_build_when_stale(target, have, build)
            if newer:
                console.print(f"[yellow]This release ships build {newer}; the installed "
                              f"build is {build}.[/yellow]")
            if (not assume_yes and _sl._interactive() and _net_allowed()
                    and _sl._confirm(
                        f"Update the runtime to build {newer} now?" if newer
                        else "Do you want to re-download/replace them?",
                        default=bool(newer))):
                force = True
                console.print("[yellow]Replacing existing build...[/yellow]")
            else:
                if want != "auto" and not keep_choice:
                    _accept_installed_backend(target, want)
                else:
                    _print_pending_choice(target)
                _sl._ensure_importable()
                _vc_runtime_for_kept_install(target, have)
                if have == "custom":
                    _prove_own_build()
                return True
        if not from_dir:
            _refuse_when_net_off()
        # Four distinct situations. Two of them need their own wording: the
        # same backend is a RE-DOWNLOAD, not a replacement, and "auto" is not a
        # backend but how one gets chosen.
        if not have:
            console.print(f"[yellow]Replacing unrecorded build with {want}.[/yellow]")
        elif want == "auto":
            console.print(f"[yellow]Replacing {have} build with the "
                          f"auto-detected backend.[/yellow]")
        elif have == want:
            # Three genuinely different events, distinguished rather than all
            # printed as "Re-downloading", which reads as a no-op even when it
            # is an upgrade. The marker carries the installed build tag when it
            # is known (see _provisioned_build), so a real tag-to-tag upgrade
            # says so.
            #
            # The INSTALLED build is recorded for every tag-based backend, not
            # only amd-rocm, so naming it here needs no network
            # call - it is read from the marker. What still cannot be named for
            # free is the build we are about to install: only amd-rocm knows
            # that without a lookup (_ROCM_TAG is a constant), so only amd-rocm
            # gets the "X -> Y" arrow. The others say which build is being
            # replaced and stop there, which is honest rather than guessing.
            #
            # A marker written before tag recording existed still reads back
            # None, and that case keeps its original wording.
            have_build = _sl._provisioned_build(target)
            if (want == "amd-rocm" and have_build and have_build != _ROCM_BUILD
                    and not _sl.rocm_build_is_current(target, have_build)):
                console.print(f"[yellow]Upgrading the {have} build: "
                              f"{have_build} -> {_ROCM_BUILD}.[/yellow]")
            elif have_build:
                console.print(f"[yellow]Re-downloading the {have} build "
                              f"({have_build}).[/yellow]")
            else:
                # NOT named `tag`: that is this command's --tag parameter, and
                # rebinding it here would silently shadow the user's request.
                tag_label = f" ({_ROCM_TAG})" if want == "amd-rocm" else ""
                console.print(
                    f"[yellow]Re-downloading the {have} build{tag_label}.[/yellow]")
        else:
            console.print(f"[yellow]Replacing {have} build with {want}.[/yellow]")
    return False


def _fitting_build(have: Optional[str]) -> str:
    """The backend that replaces the installed *have* build, which finds no device here
    and can use no graphics card of this machine (:func:`foreign_build`), when automatic
    setup picks the same one; else ""."""
    fitting = foreign_build(have)
    if not fitting or fitting == CARD_AWAY or fitting != _sl._auto_backend():
        return ""
    try:
        return "" if _sl._native_gpu_loads_ok()[0] else fitting
    except _sl.LoadTestNotRun:
        return ""


def _prove_own_build() -> None:
    """Load-test the installed build the user supplied. When it does not load, it
    stays installed, the reason and the recommended backend are printed, and the
    command exits 1."""
    from localm import hwdetect
    loaded, detail = _sl._native_loads_ok()
    if loaded:
        console.print("[green]OK - your own build loads on this machine.[/green]")
        return
    console.print(f"[red]Your own build does not load here:[/red] {escape(str(detail))}")
    console.print("[yellow]It stays installed, but no model can load with it. The build "
                  "recommended for this machine: localm setup-llama --backend "
                  f"{hwdetect.recommended_install_backend()}[/yellow]")
    sys.exit(1)


def _accept_installed_backend(target: Path, installed: str) -> None:
    """The user explicitly asked for the backend already installed: drop any
    recorded choice of a different backend, and say so."""
    note_cards(target, installed, chosen=True)
    rec = _read_backend_choice(target)
    if rec and rec["requested"] != installed:
        _record_backend_choice(target, None)
        console.print(f"[green]Keeping {installed}.[/green] Your earlier choice "
                      f"'{rec['requested']}' is no longer recorded.")


def _release_build_when_stale(target: Path, have: Optional[str],
                              build: Optional[str]) -> Optional[str]:
    """The build tag this release pins for *have* when the build recorded in
    *target* differs from it; None when they match, the build is not recorded,
    the release does not pin one, or the pin cannot be read."""
    if not have or not build:
        return None
    try:
        from localm.setup_llama.versions import runtime_target, tracks_latest
        want, source = runtime_target(have, pin=_sl.pinned_tag(),
                                      tracking=tracks_latest())
        if have == "amd-rocm":
            if _sl.rocm_build_is_current(target, build):
                return None
        elif want == build:
            return None
    except Exception:
        return None
    return want if source == "release" and want else None


def _print_pending_choice(target: Path) -> None:
    """Say so when the recorded choice is not the installed backend."""
    rec = _read_backend_choice(target)
    have = _sl._provisioned_backend(target)
    if not rec or not have or rec["requested"] == have:
        return
    why = f": {rec['reason']}" if rec.get("reason") else ""
    console.print(f"[yellow]Your choice '{rec['requested']}' is not in use; {have} is"
                  f"{why}[/yellow]")
    console.print(f"[dim]Retry it: localm setup-llama --backend {rec['requested']} "
                  f"--force  -  or keep {have}: localm setup-llama --backend {have}[/dim]")


class _NoLibrary(Exception):
    """A staged ``--from`` or ``--url`` build holds no runtime library."""


def _provision_from_dir(from_dir: str, target: Path, lib_name: str) -> None:
    """Install the libraries of a local build directory (``--from``)."""
    src = Path(from_dir)
    console.print(f"Copying binaries from [bold]{escape(str(src))}[/bold] ...")
    def _fill(staging: Path) -> int:
        copied = _sl._copy_binaries(src, staging)
        if not (staging / lib_name).exists():
            raise _NoLibrary(lib_name)
        return copied

    try:
        n = _sl._replace_target(target, _fill)
    except RuntimeInUseError as e:
        _exit_runtime_in_use(e)
        return
    except _NoLibrary:
        console.print(f"[red]No {lib_name} found in the source directory.[/red] "
                      f"Point --from at the build output containing {lib_name}. "
                      "The installed runtime was left as it was.")
        sys.exit(1)
    except ArtifactError as e:
        console.print(f"[red]{escape(str(e))}[/red] The installed runtime was left as it was.")
        sys.exit(1)
    console.print(f"[green]Copied {n} file(s)[/green] into "
                  f"{escape(str(_sl._repo_runtime_lib()))}")
    _sl._install_runtime_wheel(_sl._runtime_pkg_dir())
    loaded, detail = _sl._native_loads_ok()
    if loaded:
        console.print("[green]OK - the provided build loads on this machine.[/green]")
        _record_provisioned_backend(target, "custom")
        _record_backend_choice(target, None)
    elif _sl.vc_runtime_missing(target):
        _record_provisioned_backend(target, "custom")
        _record_backend_choice(target, None)
    else:
        # The user pinned this build, so we do NOT fall back - but we must not
        # report success on a library that will not load. Exit non-zero with a
        # clear reason rather than leaving a broken runtime behind.
        console.print(f"[red]Copied, but the library did not load[/red] "
                      f"({escape(str(detail))}) - is it built for this OS/GPU? "
                      "See docs/gpu-setup.md.")
        sys.exit(1)


def _provision_from_url(url: str, target: Path, lib_name: str,
                        sha256: Optional[str]) -> None:
    """Install a prebuilt archive from an explicit URL (``--url``)."""
    if not sha256:
        console.print("[yellow]Warning: Custom URL download is unverified (no --sha256 provided).[/yellow]")
    console.print(f"[dim]Fetching:[/dim] {escape(url)}")
    def _fill(staging: Path) -> None:
        _sl._fetch_and_place(url, staging, sha256)
        if not (staging / lib_name).exists():
            raise _NoLibrary(lib_name)

    try:
        _sl._replace_target(target, _fill)
    except RuntimeInUseError as e:
        # Ahead of the broad handlers below, which would otherwise report a
        # locked file as "Download failed" - a cause the user would go and
        # investigate instead of the one that is true.
        _exit_runtime_in_use(e)
    except _NoLibrary:
        console.print(f"[red]The archive did not contain {lib_name}.[/red] "
                      "Try a different --url or use --from.")
        sys.exit(1)
    except click.exceptions.Abort:
        raise
    except ArtifactError as e:
        console.print(f"[red]Refusing to install:[/red] {escape(str(e))}")
        console.print("Provide a local build with --from instead, or a different "
                      "--url (and --sha256 if you pin one).")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Download failed:[/red] {escape(str(e))}")
        console.print("Provide a local build with --from instead, or a different --url.")
        sys.exit(1)
    _sl._install_runtime_wheel(_sl._runtime_pkg_dir())
    loaded, detail = _sl._native_loads_ok()
    if loaded:
        console.print("[green]OK - the fetched build loads on this machine.[/green]")
        _record_provisioned_backend(target, "custom")
        _record_backend_choice(target, None)
    elif _sl.vc_runtime_missing(target):
        _record_provisioned_backend(target, "custom")
        _record_backend_choice(target, None)
    else:
        # A user-pinned --url: do not fall back, but do not claim success on a
        # library that will not load. Exit non-zero with a clear reason.
        console.print(f"[red]Placed, but the library did not load[/red] "
                      f"({escape(str(detail))}). Is this build right for your OS/GPU? "
                      "See docs/gpu-setup.md.")
        sys.exit(1)


def _refuse_without_prebuilt(chosen: str) -> None:
    """Exit 1, before anything is cleared or downloaded, when *chosen* has no
    prebuilt build for this platform and CPU architecture; the message names the
    backends that have one. Exit :data:`BUILD_UNUSABLE_EXIT` when this system is too old
    for every build; the message names the one it takes. No fallback backend is installed
    in its place."""
    from localm.hwdetect import system_too_old
    if old := system_too_old():
        console.print(f"[red]{escape(old)}[/red] Nothing was downloaded.")
        sys.exit(BUILD_UNUSABLE_EXIT)
    try:
        _require_prebuilt(chosen, _sl._platform_key(), _sl._machine_arch())
    except click.ClickException as e:
        console.print(f"[red]{escape(e.message)}[/red]")
        sys.exit(1)


def _provision_release(backend: str, target: Path, sha256: Optional[str],
                       assume_yes: bool, keep_choice: bool = False,
                       only: bool = False) -> tuple:
    """Install *backend* from its release asset, with the CUDA dialogue, the
    load test and its fallbacks, then record the backend and build, and the
    user's choice when a different backend ended up installed. *keep_choice*
    never removes an existing choice record; it still records *backend* when
    no record exists and a different backend ended up installed. *only*: exits
    instead of installing another backend (``_provision_with_fallback``). Returns the
    backend and build for the runtime history."""
    requested = None if backend == "auto" else backend
    chosen = _sl._auto_backend() if backend == "auto" else backend
    if chosen == "vulkan" and requested is None:
        from localm import setup_spec
        off = setup_spec.what_keeps_cuda_off()
        if off:
            console.print(f"[yellow]{escape(off)}[/yellow]")
    _refuse_without_prebuilt(chosen)
    # warn-once-then-comply: an explicit off-profile choice is the user's to
    # make, but flag a vendor mismatch a single time so a misclick is visible.
    # Also captures the SAME detection for the CUDA dialogue below, so a
    # "no NVIDIA found" fallback can name the vendor that IS actually
    # present and recommend the real match for it, rather than compute it
    # a second time (or not have it at all).
    det = _sl._warn_off_profile(chosen) if backend != "auto" else None
    # CUDA is the visible peak-NVIDIA option: detect the driver, then offer to
    # fetch a self-contained runtime (no Toolkit) or fall back cleanly.
    with_cudart = False
    cuda_line = _CUDA_LINE
    not_used_reason = None
    # NOT platform-gated to win32: nvidia_preflight() and _cuda_setup_dialogue()
    # are both fully platform-neutral (nvidia-smi runs on Linux too, and the
    # dialogue's text/branches reference no OS). Restricting this to win32 was
    # an accident of when Linux CUDA support was added (_provision_backend's
    # Linux cudart branch, _resolve_backend_asset's Linux cuda_line-aware
    # matcher, and _fetch_cuda_runtime_libs already handle cuda_line correctly
    # for Linux and are unit-tested for it - see test_linux_cuda_runtime_
    # provisioning.py) without this call site being revisited, so a real
    # Blackwell (or any cuda-13-line) GPU on Linux silently got the cuda-12
    # line - a build with no kernels for it - and no PyPI cudart runtime
    # fetch, producing a runtime that LOADS (passes the ABI check)
    # but registers zero usable GPU devices ('GPU: none in the
    # loaded runtime (cuda)').
    # Only darwin is excluded - CUDA is not a real path on Apple Silicon.
    if chosen == "cuda" and sys.platform != "darwin":
        # Preflight ONCE and reuse it for both the dialogue and the asset
        # line - a second nvidia-smi call could (rarely) see different
        # hardware and pick a line the dialogue never actually displayed.
        info = _sl.nvidia_preflight()
        cuda_line = info.cuda_line
        chosen, with_cudart, not_used_reason = _sl._cuda_setup_dialogue(
            info, assume_yes, det, explicit=requested is not None, same_major_ok=keep_choice)
        if chosen != "cuda" and not_used_reason is None:
            requested = chosen
        if only and chosen != "cuda":
            _refuse_other_backend("cuda", not_used_reason or f"{chosen} was chosen instead",
                                  BUILD_UNUSABLE_EXIT)
    _pin_note_for_backend(chosen)
    failure: list = []
    result, used_tag = _provision_with_fallback(chosen, target, sha256,
                                                with_cudart, assume_yes,
                                                cuda_line, failure=failure,
                                                explicit=requested is not None,
                                                **({"only": True} if only else {}))
    if failure and not not_used_reason:
        not_used_reason = f"the {chosen} build could not be used here: {failure[0]}"
    # Record the build tag for EVERY backend now, not only amd-rocm. The old
    # restriction rested on "the upstream backends resolve theirs through
    # _latest_tag(), a NETWORK CALL, and recording a version is not worth
    # making one". The premise was that the tag was not in hand; it was -
    # the fetch had already resolved it and simply discarded it.
    # _provision_with_fallback now returns the tag of the attempt that
    # SUCCEEDED, so this costs no additional lookup and, on a fallback,
    # records the build actually installed rather than the one that failed.
    #
    # amd-rocm still supplies its build from the constants, because its build
    # is not resolved from an upstream tag at all (used_tag is None for it):
    # _ROCM_BUILD with the SIMD CPU backend installed over it, else _ROCM_TAG.
    build = _sl.rocm_build(target) if result == "amd-rocm" else used_tag
    _record_provisioned_backend(target, result, build=build,
                                family=(cuda_line if result == "cuda"
                                        else current_family(result)))
    note_cards(target, result, chosen=not keep_choice)
    if keep_choice and _read_backend_choice(target) is not None:
        if not_used_reason:
            console.print(f"[yellow]{result} installed:[/yellow] {escape(not_used_reason)}")
        _print_pending_choice(target)
    elif not (keep_choice and requested == result):
        _settle_backend_choice(target, requested, result, not_used_reason)
    return result, build


def _settle_backend_choice(target: Path, requested: Optional[str], result: str,
                           reason: Optional[str]) -> None:
    """Record or clear the user's backend choice after a provision installed
    *result*. *requested* is the explicit backend asked for (None for auto).
    When it differs from *result*, the choice and *reason* are recorded and the
    user is told; otherwise any earlier record is cleared."""
    if requested is None:
        _record_backend_choice(target, None)
        if reason:
            console.print(f"[yellow]auto chose {result}:[/yellow] {escape(reason)}")
        return
    if requested == result:
        _record_backend_choice(target, None)
        return
    _record_backend_choice(target, requested, reason)
    console.print(f"[bold yellow]Your choice '{requested}' is kept, but '{result}' is "
                  f"what is installed and in use now.[/bold yellow]")
    if reason:
        console.print(f"[yellow]Why:[/yellow] {escape(reason)}")
    console.print(f"[dim]'localm doctor' and Settings show this until it changes. Retry "
                  f"your choice: localm setup-llama --backend {requested} --force  -  or "
                  f"keep {result}: localm setup-llama --backend {result}[/dim]")


def _refresh_install_record(target: Path) -> None:
    """Re-snapshot the provisioned runtime files into the clone's install
    record (``.localm-install.json``), when the clone has one. A failure is
    logged at debug level; uninstall lists unrecorded runtime files anyway."""
    try:
        from localm import install_manifest
        install_manifest.refresh_lib(target)
    except Exception as e:
        logger.debug("could not update the install record for %s: %s", target, e)


def _ensure_importable() -> None:
    try:
        import localm_llama_runtime  # noqa: F401
    except Exception:
        if _sl._install_runtime_wheel(_sl._runtime_pkg_dir()):
            console.print("[green]OK[/green] localm-llama-runtime installed.")
        else:
            # Surface, do not swallow: the runtime is neither importable nor
            # installable, so a later `localm run` will fail. Say so now.
            console.print("[yellow]Warning:[/yellow] localm-llama-runtime is not "
                          "importable and could not be installed. Re-run "
                          "[bold]localm setup-llama[/bold] or check the network/log; "
                          "[bold]localm doctor[/bold] will show what is missing.")


def _warn_if_overridden() -> None:
    """Say so when localm loads a runtime other than the one just provisioned,
    because the binary_dir setting or LLAMA_CPP_LIB points elsewhere."""
    use = _sl.runtime_in_use()
    if use["source"] in (None, "provisioned"):
        return
    what = ("the LLAMA_CPP_LIB environment variable" if use["source"] == "LLAMA_CPP_LIB"
            else "the binary_dir setting")
    backend = f" ({use['backend']})" if use["backend"] else ""
    console.print(f"[bold yellow]localm does not load this runtime:[/bold yellow] {what} "
                  f"points at {escape(str(use['dir']))}{backend}, which is used instead.")
    fix = ("unset LLAMA_CPP_LIB" if use["source"] == "LLAMA_CPP_LIB"
           else "clear 'llama.cpp binary folder' in Settings (binary_dir in config.json)")
    console.print(f"[dim]To use the runtime installed here, {fix}.[/dim]")


def _verify() -> None:
    try:
        from localm.inference.backends.llamacpp._loader import runtime_binary_dir
        d = runtime_binary_dir()
        if d:
            console.print(f"[bold green]Native runtime ready[/bold green] -> {escape(str(d))}")
            console.print("Try it:  [bold]localm run <model>[/bold]")
            _warn_if_overridden()
        else:
            console.print("[yellow]Binaries placed but not yet resolvable - "
                          "restart your shell so the new package is importable.[/yellow]")
    except Exception as e:
        # Surface a verify failure instead of exiting silently after "setup done":
        # a swallowed error here is exactly the "looks fine, actually broken" trap.
        console.print(f"[yellow]Warning:[/yellow] could not verify the native runtime "
                      f"({e}); it may not load. Run [bold]localm doctor[/bold] to check.")
