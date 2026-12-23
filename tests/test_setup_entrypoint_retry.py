# SPDX-License-Identifier: AGPL-3.0-or-later
"""setup.sh's localm-entry-point install/retry block, and localm.sh's own
diagnosis of the same failure mode.

setup.sh retries the `uv pip install` once if `.venv/bin/localm` did not land
(a WSL2/DrvFs quirk where uv reports success but drops exactly one file), then
warns loudly and CONTINUES if it is still missing afterwards, since the rest of
setup does not depend on this entry point. The retry call must be GUARDED: as a
bare command under `set -euo pipefail`, a retry that ERRORS (not just "ran but
did not create the file") kills setup right there, so the loud "STILL missing"
warning a few lines below never prints.

Four branches are covered: present, recovered-by-retry, still-missing-after-
retry, and retry-errors. Extracts and runs ONLY the install/retry block (not the
whole script) against a stub `uv`.

Also covers localm.sh's own diagnosis of this failure mode: it must not report
"No .venv found" when the venv is fine and only the console script is missing.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from tests._bash import bash_env, find_bash

ROOT = Path(__file__).resolve().parents[1]
SETUP_SH = ROOT / "setup.sh"
LOCALM_SH = ROOT / "localm.sh"


def _bash() -> str | None:
    return find_bash()


pytestmark = pytest.mark.skipif(_bash() is None, reason="no bash on PATH")


def _make_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


# ---------------------------------------------------------------------------
# setup.sh: install + retry block
# ---------------------------------------------------------------------------


def _install_block() -> str:
    src = SETUP_SH.read_text(encoding="utf-8")
    start = src.index("# ---- install localm (editable) ----")
    end = src.index("# ---- native llama.cpp runtime wheel", start)
    return src[start:end]


def _heartbeat_functions() -> str:
    # The install block calls heartbeat_start/heartbeat_stop, defined earlier
    # in the real script (near ask()/offer_report()). Extract them the same
    # way _install_block() extracts its own slice, so the synthetic script
    # below has them.
    src = SETUP_SH.read_text(encoding="utf-8")
    start = src.index("HB_SEQ=0")
    stop_def = src.index("heartbeat_stop() {", start)
    end = src.index("\n}\n", stop_def) + len("\n}\n")
    return src[start:end]


def _make_uv_stub(bin_dir: Path) -> None:
    # Records its own call count in a file RELATIVE to cwd (the test sets cwd
    # to tmp_path for the whole run, so both this stub and the extracted
    # setup.sh block agree on where ".venv/bin/localm" and the counter live).
    # Call N's exit code / whether it creates .venv/bin/localm are read from
    # STUB_RC_<N> / STUB_CREATE_<N> env vars, set per-test.
    _make_executable(
        bin_dir / "uv",
        "#!/bin/sh\n"
        'COUNT_FILE=".stub-uv-calls"\n'
        'N=$(cat "$COUNT_FILE" 2>/dev/null || echo 0)\n'
        'N=$((N + 1))\n'
        'echo "$N" > "$COUNT_FILE"\n'
        'eval "RC=\\${STUB_RC_$N:-0}"\n'
        'eval "CREATE=\\${STUB_CREATE_$N:-0}"\n'
        'if [ "$CREATE" = "1" ]; then\n'
        '  mkdir -p .venv/bin\n'
        "  printf '#!/bin/sh\\nexit 0\\n' > .venv/bin/localm\n"
        '  chmod +x .venv/bin/localm\n'
        'fi\n'
        'exit "$RC"\n',
    )


def _run_install_block(tmp_path: Path, *, call_specs: dict[int, tuple[int, bool]],
                       env_extra: dict[str, str] | None = None,
                       ) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _make_uv_stub(bin_dir)
    script = (
        "set -euo pipefail\n"
        'say() { printf "%s\\n" "$*"; }\n'
        # The real script sets EXTRAS earlier (the browser/app-window prompt,
        # further up the file), which the extracted block references via
        # "${EXTRAS}" without setting it itself - under `set -u` above that is
        # otherwise an unbound-variable error before uv is even reached.
        'EXTRAS="coder,voice,monitor"\n'
        # The real script journals each step (see test_setup_sh_journal.py); the
        # extracted block calls the journal helpers, which this synthetic script
        # does not need to exercise.
        'step_begin() { :; }\nstep_done() { :; }\n'
        # The install runs uv through setup.sh's uv_step; here it is uv alone
        # (test_setup_step_retry.py drives the real one).
        'resume_reinstall() { :; }\nuv_step() { shift 2; uv "$@"; }\n'
        + _heartbeat_functions()
        + _install_block()
        # LOCALM_BIN_OK is set at the tail of the extracted block (right before
        # the "native llama.cpp runtime wheel" marker _install_block() cuts at)
        # - echo it so tests can assert it tracks .venv/bin/localm's real
        # presence, not just that the retry/warning text looks right.
        + '\nprintf "COMPLETED LOCALM_BIN_OK=%s\\n" "$LOCALM_BIN_OK"\n'
    )
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env = bash_env(env)
    for n, (rc, creates) in call_specs.items():
        env[f"STUB_RC_{n}"] = str(rc)
        env[f"STUB_CREATE_{n}"] = "1" if creates else "0"
    env.pop("LEFTUPDATE", None)
    env.update(env_extra or {})
    return subprocess.run([_bash(), "-c", script], capture_output=True, text=True,
                          env=env, cwd=str(tmp_path), timeout=15)


def test_present_no_retry_needed(tmp_path):
    result = _run_install_block(tmp_path, call_specs={1: (0, True)})
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "retrying once" not in result.stdout
    assert "STILL missing" not in result.stdout
    assert (tmp_path / ".venv" / "bin" / "localm").exists()
    assert (tmp_path / ".stub-uv-calls").read_text().strip() == "1"
    assert "LOCALM_BIN_OK=1" in result.stdout


def test_recovered_by_retry(tmp_path):
    result = _run_install_block(tmp_path, call_specs={1: (0, False), 2: (0, True)})
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "retrying once" in result.stdout
    assert "STILL missing" not in result.stdout
    assert (tmp_path / ".venv" / "bin" / "localm").exists()
    assert "LOCALM_BIN_OK=1" in result.stdout


def test_still_missing_after_retry_warns_and_continues(tmp_path):
    result = _run_install_block(tmp_path, call_specs={1: (0, False), 2: (0, False)})
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "retrying once" in result.stdout
    assert "STILL missing" in result.stdout
    assert not (tmp_path / ".venv" / "bin" / "localm").exists()
    # LOCALM_BIN_OK must reflect the real, still-missing state: setup-llama,
    # make-launcher and plugin-setup downstream branch on it instead of blindly
    # invoking a binary that was just diagnosed absent.
    assert "LOCALM_BIN_OK=0" in result.stdout


def test_retry_itself_erroring_still_reaches_the_still_missing_warning(tmp_path):
    # The retry call is guarded with `|| true`, so a non-zero exit does not
    # kill the extracted block under `set -euo pipefail`: "COMPLETED" and the
    # still-missing warning both print, and the process exit code is 0.
    result = _run_install_block(tmp_path, call_specs={1: (0, False), 2: (7, False)})
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "retrying once" in result.stdout
    assert "STILL missing" in result.stdout
    assert "LOCALM_BIN_OK=0" in result.stdout


@pytest.mark.parametrize(("left", "rc", "runs"), [("1", 0, True), ("1", 1, False), ("", 0, False)])
@pytest.mark.parametrize("ends", [0, 1])
def test_setup_done_runs_only_after_the_install(tmp_path, left, rc, runs, ends):
    # setup.sh sets LEFTUPDATE=1 when it found the record of an update it could not undo.
    # Its own record is ended once localm is installed into the new .venv, never when the
    # install failed; when that fails, setup says so and goes on. The block also runs with
    # LEFTUPDATE not set at all.
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    _make_executable(tmp_path / ".venv" / "bin" / "python",
                     '#!/bin/sh\n[ "$1" = -m ] && exit 1\necho "$@" >> .stub-python-args\n'
                     f"exit {ends}\n")
    result = _run_install_block(tmp_path, call_specs={1: (rc, rc == 0)},
                                env_extra={"LEFTUPDATE": left} if left else None)
    assert (result.returncode == 0) is (rc == 0), result.stderr
    assert "unbound variable" not in result.stderr
    args = tmp_path / ".stub-python-args"
    assert (args.read_text().strip() if args.exists() else "") == (
        "-I -S localm/update_mechanism setup-done ." if runs else "")
    assert ("Setup goes on" in result.stdout) is (runs and ends == 1)
    if runs:
        assert "COMPLETED" in result.stdout


def test_retry_install_is_guarded_in_source():
    """Static backstop that holds even without bash on PATH: the retry
    install must not be a bare command under `set -euo pipefail`.

    setup.sh builds EXTRAS from a variable (coder,voice,monitor, optionally
    plus desktop) rather than a hardcoded literal, so the source text always
    reads `-e ".[${EXTRAS}]"` at both call sites, never the resolved value.
    """
    block = _install_block()
    needle = "  install_localm_packages uv || true"
    retry_line = block[block.index(needle):].split("\n", 1)[0]
    assert "||" in retry_line, "the retry install must be guarded (e.g. `|| true`)"


# ---------------------------------------------------------------------------
# setup.sh: the backend-provision (setup-llama) block must not attempt to run
# a .venv/bin/localm that was already diagnosed missing above.
#
# Without that skip, the script runs `.venv/bin/localm setup-llama
# --backend ...` even after confirming that binary is missing (BACKEND
# is anything but "own" by default, since REC auto-picks a real backend).
# Bash fails that call with "No such file or directory", the surrounding
# `|| { ...; exit 1; }` catches it, and setup.sh exits 1 on a MISLEADING
# "setup-llama failed" message - contradicting the retry block's own comment
# that "the rest of this script does not depend on the entry point".
# ---------------------------------------------------------------------------


def _provision_block() -> str:
    src = SETUP_SH.read_text(encoding="utf-8")
    start = src.index('if [ "$LOCALM_BIN_OK" != 1 ]; then\n')
    end = src.index("\nfi\n\nstep_done native-runtime\n", start)
    return src[start : end + len("\nfi")]


def _handle_failure_function() -> str:
    # The provision block calls handle_provision_failure(), defined earlier in
    # the real script (right before offer_report()). Extract it the same way
    # _heartbeat_functions() does, so the synthetic script below has it.
    src = SETUP_SH.read_text(encoding="utf-8")
    start = src.index("handle_provision_failure() {")
    end = src.index("\n}\n", start) + len("\n}\n")
    return src[start:end]


def _make_localm_setup_llama_stub(bin_dir: Path, *, rc: int) -> None:
    # Records each invocation's args (one per line) into a counter file
    # relative to cwd, exactly like _make_uv_stub, so a test can assert the
    # binary was never called at all (the skip path) or called exactly once
    # with the expected args (the normal path).
    _make_executable(
        bin_dir / "localm",
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> .stub-localm-calls\n'
        f"exit {rc}\n",
    )


def _run_provision_block(tmp_path: Path, *, localm_bin_ok: bool, backend: str,
                          stub_rc: int = 0, ask_answer: str | None = None,
                          option: str = ""
                          ) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    _make_localm_setup_llama_stub(venv_bin, rc=stub_rc)
    # ask_answer=None: always answer the prompt's own default ($2) - covers
    # both --yes (which short-circuits to the default before ever reaching
    # this stub in the real script) and an interactive user just pressing
    # Enter. A non-None value pins a specific answer regardless of $2, so a
    # test can drive the "declined" branch of a Y-defaulted prompt.
    ask_body = (f'printf "%s" "{ask_answer}"' if ask_answer is not None
               else 'printf "%s" "$2"')
    script = (
        "set -euo pipefail\n"
        'say() { printf "%s\\n" "$*"; }\n'
        f'ask() {{ {ask_body}; }}\n'
        'offer_report() { printf "OFFERED_REPORT detail=%s\\n" "$2"; }\n'
        'RUNTIME_OK=1\n'
        'SL_FORCE=""\n'
        f'SL_OPT="{option}"\n'
        'YES=0\n'
        'SL_BACKENDS="<vulkan|cuda|hip|sycl|cpu>"\n'
        'REC=cuda\n'
        f'LOCALM_BIN_OK={1 if localm_bin_ok else 0}\n'
        f'BACKEND="{backend}"\n'
        + _handle_failure_function()
        + _provision_block()
        + '\nprintf "COMPLETED RUNTIME_OK=%s\\n" "$RUNTIME_OK"\n'
    )
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env = bash_env(env)
    return subprocess.run([_bash(), "-c", script], capture_output=True, text=True,
                          env=env, cwd=str(tmp_path), timeout=15)


def test_provision_skips_without_invoking_localm_when_bin_missing(tmp_path):
    result = _run_provision_block(tmp_path, localm_bin_ok=False, backend="vulkan")
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "Skipped - .venv/bin/localm is missing" in result.stdout
    assert "setup-llama failed" not in result.stdout
    # The decisive assertion: the stub must NEVER have been invoked. Without
    # the skip branch the call falls straight through to
    # `.venv/bin/localm setup-llama --backend vulkan`.
    assert not (tmp_path / ".stub-localm-calls").exists()


def test_provision_skips_without_invoking_localm_when_bin_missing_own_backend(tmp_path):
    # Confirm the missing-binary skip pre-empts the BACKEND=own path too, not
    # just the `else` branch.
    result = _run_provision_block(tmp_path, localm_bin_ok=False, backend="own")
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "Skipped - .venv/bin/localm is missing" in result.stdout
    assert not (tmp_path / ".stub-localm-calls").exists()


def test_provision_runs_normally_when_bin_present(tmp_path):
    # The normal case: the binary is present, so provisioning runs.
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="vulkan", stub_rc=0)
    assert result.returncode == 0, result.stderr
    assert "COMPLETED" in result.stdout
    assert "Skipped - .venv/bin/localm is missing" not in result.stdout
    calls = (tmp_path / ".stub-localm-calls").read_text().strip()
    assert calls == "setup-llama --backend vulkan"


def test_provision_failure_defaults_to_continuing_the_rest_of_setup(tmp_path):
    # A genuine setup-llama failure (binary present, provisioning itself
    # fails) no longer throws the whole install away: the recovery prompt's
    # own default is "continue" (Y), which is also what --yes answers, so
    # setup reaches COMPLETED with RUNTIME_OK now 0 rather than exiting.
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="vulkan", stub_rc=3)
    assert result.returncode == 0, result.stderr
    assert "No model can load until this is fixed" in result.stdout
    assert "OFFERED_REPORT" in result.stdout
    assert "continuing setup without a runtime" in result.stdout
    assert "COMPLETED RUNTIME_OK=0" in result.stdout


@pytest.mark.parametrize("option", ["", "--keep-choice"])
def test_the_retry_after_a_failure_keeps_the_option_of_the_picked_entry(tmp_path, option):
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="vulkan", stub_rc=1,
                                  option=option)
    assert result.returncode == 0, result.stderr
    retry = " ".join([".venv/bin/localm setup-llama --backend vulkan --force", option]).strip()
    assert retry in [ln.strip() for ln in result.stdout.splitlines()], result.stdout


def test_an_own_build_that_does_not_load_ends_with_the_recommended_one(tmp_path):
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="own-build", stub_rc=1)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / ".stub-localm-calls").read_text().split() == ["setup-llama", "--yes"]
    assert "Your own llama.cpp build did not pass the load test. It stays installed." in result.stdout
    assert ".venv/bin/localm setup-llama --backend cuda" in [
        ln.strip() for ln in result.stdout.splitlines()]
    assert "COMPLETED RUNTIME_OK=0" in result.stdout


def test_provision_failure_aborts_when_the_user_declines_to_continue(tmp_path):
    # The other half of the same prompt: an explicit decline still aborts
    # setup loudly, exactly as the old unconditional exit did.
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="vulkan",
                                  stub_rc=3, ask_answer="n")
    assert result.returncode == 1
    assert "Aborted" in result.stdout
    assert "OFFERED_REPORT" in result.stdout
    assert "continuing setup without a runtime" not in result.stdout
    assert "COMPLETED" not in result.stdout


def test_provision_success_never_touches_runtime_ok(tmp_path):
    # The happy path must not print the failure prompt at all, and RUNTIME_OK
    # stays at its initial 1 - handle_provision_failure is never called.
    result = _run_provision_block(tmp_path, localm_bin_ok=True, backend="vulkan", stub_rc=0)
    assert result.returncode == 0, result.stderr
    assert "No model can load until this is fixed" not in result.stdout
    assert "OFFERED_REPORT" not in result.stdout
    assert "COMPLETED RUNTIME_OK=1" in result.stdout


# ---------------------------------------------------------------------------
# localm.sh: must distinguish "no venv" from "venv present, entry point missing"
# ---------------------------------------------------------------------------


def _run_localm_sh(tmp_path: Path, *, venv_python: bool, venv_localm: bool,
                    localm_args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    if venv_python:
        _make_executable(venv_bin / "python", "#!/bin/sh\nexit 0\n")
    if venv_localm:
        _make_executable(venv_bin / "localm", "#!/bin/sh\nprintf 'ok %s\\n' \"$*\"\n")
    script_copy = tmp_path / "localm.sh"
    script_copy.write_text(LOCALM_SH.read_text(encoding="utf-8"), encoding="utf-8")
    script_copy.chmod(script_copy.stat().st_mode | stat.S_IEXEC)
    args = [_bash(), str(script_copy), *(localm_args or [])]
    return subprocess.run(args, capture_output=True, text=True, cwd=str(tmp_path), timeout=15,
                          env=bash_env())


def test_localm_sh_reports_no_venv_when_venv_truly_absent(tmp_path):
    result = _run_localm_sh(tmp_path, venv_python=False, venv_localm=False)
    assert result.returncode == 1
    assert "No .venv found" in result.stderr


def test_localm_sh_distinguishes_missing_entrypoint_from_missing_venv(tmp_path):
    # The venv is fine (python present), only the console script is missing -
    # it must NOT be reported as "No .venv found".
    result = _run_localm_sh(tmp_path, venv_python=True, venv_localm=False)
    assert result.returncode == 1
    assert "No .venv found" not in result.stderr
    assert "entry point is missing" in result.stderr


def test_localm_sh_execs_localm_when_both_present(tmp_path):
    result = _run_localm_sh(tmp_path, venv_python=True, venv_localm=True,
                            localm_args=["gui", "--no-model"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok gui --no-model"
