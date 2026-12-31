#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decide which jobs of .github/workflows/ci.yml a pull request needs.

Run by the `mutation-scope` job before the jobs of JOBS start, so a job that is
not needed is skipped and takes no machine. For each of them, on each system it
runs on, the answer is one of

  run                   the job runs
  not needed            the pull request changes no file the job looks at
  green at <commit>     the job succeeded at that commit of this pull request, no
                        file it looks at differs between there and the head, and
                        it did not fail in a later run

A pull request with the `full-ci` label runs a job again however green it was. When
the earlier runs cannot be read, nothing counts as green.

The Python gate (PLAN) is needed as soon as one changed file is not in NOTHING_READS,
and never counts as green: a pull request of such files alone starts no job behind this
one but merge-policy. A file no list here knows needs the Python gate.

    python scripts/ci_scope.py [--github-output]

prints ``<job>=<JSON list of the systems it runs on>`` for every job, with "-"
written "_", ``ruff=``, ``lock=`` and ``workflows=`` (true when the change has a file
these steps of the Python gate read), and ``decisions=<JSON object {job: {system: answer}}>``, which
scripts/merge_policy.py checks the results against; ``--github-output`` also
appends the lines to the file ``$GITHUB_OUTPUT`` names. The pull request is read
from GITHUB_EVENT_PATH, the API is asked with GITHUB_TOKEN (``actions: read``), and
HEAD is the pull request's merge commit. Exits 1 when the change cannot be read.

Stdlib only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import urllib.error
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import ci_runner_files  # noqa: E402
import tests_since  # noqa: E402

LINUX, WINDOWS = "ubuntu-latest", "windows-latest"
LABEL = "full-ci"
PLAN = "python-pr-gate-plan"
#: The files nothing on a pull request reads but the hygiene check, which the job of this script
#: runs for them: the pictures of the README. One that git tracks as executable is a mistake
#: tests/test_update_launchers.py finds, so it starts the Python gate.
NOTHING_READS = re.compile(r"\.github/images/.*\.(?:png|jpe?g|gif|webp|mp4)$")
#: The files a step of the Python gate reads, by the name of its output.
STEPS = {"ruff": re.compile(r".*\.(?:pyi?|pyw|ipynb)$|pyproject\.toml$|uv\.lock$|\.github/requirements/"),
         "lock": re.compile(r"pyproject\.toml$|uv\.lock$"),
         "workflows": re.compile(r"\.github/workflows/")}
RUN, NOT_NEEDED, GREEN_AT = "run", "not needed", "green at "
#: How many earlier runs of the pull request are searched for a green job.
_RUNS = 12


@dataclass(frozen=True)
class Job:
    """A job of ci.yml: *name* as its check is called, with ``{os}`` for the system,
    the *step* that does its work, and the files it looks at."""

    name: str
    step: str
    files: re.Pattern[str]
    systems: tuple[str, ...] = (LINUX,)
    linux_files: re.Pattern[str] | None = None    # files that count on Linux only
    also: re.Pattern[str] | None = None           # files that only end an earlier green
    labelled: bool = False                        # needed on every pull request with the label

    def looks_at(self, path: str, system: str) -> bool:
        return bool(self.files.match(path) or (
            system == LINUX and self.linux_files and self.linux_files.match(path)))

    def ends_a_green(self, path: str, system: str) -> bool:
        return self.looks_at(path, system) or bool(self.also and self.also.match(path))


JOBS: dict[str, Job] = {
    "gui-tests": Job(
        "GUI tests (jsdom, {os})", "GUI tests (jsdom)",
        re.compile(r"package\.json|package-lock\.json|\.github/workflows/ci\.yml|scripts/ci_scope\.py"),
        systems=(WINDOWS, LINUX),
        linux_files=re.compile(r"localm/plugins/gui/static/|localm/plugins/builtin/[^/]+/static/"
                               r"|localm/plugins/builtin/[^/]+/[^/]+\.(toml|json)$|localm/(card_fit|settings_schema)\.py$"
                               r"|tests-js/|CHANGELOG\.md$"),
        also=re.compile(r"tools/bugreport-proxy/|localm/plugins/gui/static/|localm/plugins/builtin/[^/]+/static/|tests-js/"
                        r"|scripts/page_tests\.py"),
        labelled=True),
    "lint": Job(
        "Lint (ruff)", "Type check (basedpyright, baseline ratchet)",
        re.compile(r"localm/.*\.pyi?$|\.github/(?:requirements/|basedpyright-baseline\.json$)"
                   r"|\.github/workflows/ci\.yml|scripts/ci_scope\.py|pyproject\.toml|uv\.lock"),
        labelled=True),
    "window-tests": Job(
        "Linux app window (real Qt window)", "Downloads and Ctrl+C in the window",
        # The second test starts the whole program and ends it with Ctrl+C: what a start and a stop go through.
        re.compile(r"localm/(?:__init__|__main__|config|debuglog|appface|applaunch|portmux|procs|instances|stdio|selfcmd)\.py"
                   r"|localm/cli/(?:__init__|_core)\.py|localm/plugins/(?:engine|gui/cli)\.py|localm/inference/http_server\.py"
                   r"|tests/test_appface_qt_downloads_window\.py|tests/test_gui_ctrl_c_window\.py|tests/conftest\.py"
                   r"|pyproject\.toml|uv\.lock|\.github/requirements/editable\.txt|\.github/workflows/ci\.yml|scripts/ci_scope\.py"),
        labelled=True),
    "native-decode": Job(
        "native decode ({os}, real GGUF through the slot scheduler)",
        "A real prompt decode survives the abort callback",
        re.compile(r"localm/inference/backends/llamacpp/|localm/inference/backends/gguf\.py"
                   r"|localm/inference/backends/base\.py|tests/test_abort_callback_real_gguf\.py"
                   r"|tests/_real_gguf\.py|pyproject\.toml|uv\.lock|\.github/workflows/ci\.yml|scripts/ci_scope\.py"),
        systems=(WINDOWS, LINUX)),
    "optional-stacks": Job(
        "optional stacks (tests that need torch, transformers, ... must run, not skip)",
        "Run every test file that gates on one of these packages",
        re.compile(r"pyproject\.toml|uv\.lock|\.github/requirements/|\.github/workflows/ci\.yml|scripts/ci_scope\.py"),
        labelled=True),
    "proxy-tests": Job(
        "update proxy tests", "Proxy tests",
        re.compile(r"tools/bugreport-proxy/|tests-js/bugreport-proxy-worker\.test\.mjs|localm/bugreport/assembly\.py"
                   r"|scripts/report_issue\.(py|ps1)|report-issue\.sh|tests/fixtures/bugreport_contract/"
                   r"|\.github/workflows/ci\.yml|scripts/ci_scope\.py")),
    "real-update": Job(
        "real update ({os}, the last release to this build and back)",
        "Update the last release to this build, start it, go back",
        re.compile(r"pyproject\.toml|uv\.lock|hatch_build\.py|runtime/|VERSION"
                   r"|localm/(update_mechanism/|setup_llama/(?!pins\.py$))|localm/(updater\w*|update_package|_apply_update|_finish_update"
                   r"|_update_parent|_version|locked_set|hwdetect|card_fit|pyinstall|setup_spec|install_manifest|uv_tool)\.py"
                   r"|localm/cli/(update_prepare|maintenance)\.py|scripts/real_update\.py|\.github/workflows/ci\.yml"
                   r"|scripts/ci_scope\.py"),
        systems=(WINDOWS, LINUX), labelled=True),
    "voice-stack": Job(
        "voice stack (real decode, newest allowed PyAV and faster-whisper)",
        "Real decode tests (nothing may be skipped)",
        re.compile(r"localm/voice\.py|localm/inference/media\.py|localm/plugins/builtin/voice/"
                   r"|tests/_voice_stack\.py|tests/test_voice_|pyproject\.toml|uv\.lock|\.github/workflows/ci\.yml"
                   r"|scripts/ci_scope\.py")),
}


def needed(changed: list[str], full_ci: bool) -> set[tuple[str, str]]:
    """The ``(job, system)`` pairs a pull request that changes *changed* needs."""
    return {(key, system) for key, job in JOBS.items() for system in job.systems
            if (full_ci and job.labelled) or any(job.looks_at(path, system) for path in changed)}


def _outcome(job: Job, system: str, jobs: list[dict]) -> bool | None:
    """How *job* on *system* ended in the run that *jobs* belong to: True for green
    with its own step run, False for red, None when it did not run to an end."""
    for found in jobs:
        if found.get("name") != job.name.replace("{os}", system):
            continue
        if found.get("conclusion") not in ("success", "skipped", "cancelled", "neutral", None):
            return False
        if found.get("conclusion") == "success" and any(
                step.get("name") == job.step and step.get("conclusion") == "success"
                for step in found.get("steps") or []):
            return True
    return None


def still_green(wanted: set[tuple[str, str]], event: dict, repo: str, api=tests_since._api,
                commits=tests_since._commits, differ=tests_since.narrowed) -> dict[tuple[str, str], str]:
    """``{(job, system): commit}`` of *wanted*: the newest commit of the pull request
    where the job was green and since which no file it looks at changed. A job
    that was red in a later run of the same files is left out."""
    head = event["pull_request"]["head"]["sha"]
    runs = tests_since._runs_by_commit(event, repo, api, None)
    green: dict[tuple[str, str], str] = {}
    red: set[tuple[str, str]] = set()
    read = 0
    for sha in commits(head):
        if sha not in runs:
            continue
        since = [] if sha == head else differ(sha, head)
        open_ = {(key, system) for key, system in wanted - set(green) - red
                 if not any(JOBS[key].ends_a_green(path, system) for path in since)}
        for run in sorted(runs[sha], key=lambda run: run.get("run_number") or 0, reverse=True):
            if not open_ or read >= _RUNS:
                break
            read += 1
            jobs = tests_since._jobs(run, repo, api)
            for key, system in sorted(open_):
                ended = _outcome(JOBS[key], system, jobs)
                if ended is not None:
                    open_.discard((key, system))
                    if ended:
                        green[key, system] = sha
                    else:
                        red.add((key, system))
    return green


def decide(changed: list[str], full_ci: bool, earlier, executable: frozenset[str] = frozenset()) -> dict[str, dict[str, str]]:
    """``{job: {system: answer}}``; *earlier* maps the needed pairs to still_green(), *executable* are the
    files git tracks as programs."""
    wanted = needed(changed, full_ci)
    green = {} if full_ci or not wanted else earlier(wanted)
    gate = RUN if any(not NOTHING_READS.match(path) or path in executable for path in changed) else NOT_NEEDED
    return {PLAN: {LINUX: gate}, **{key: {system: NOT_NEEDED if (key, system) not in wanted
                                          else GREEN_AT + green[key, system] if (key, system) in green else RUN
                                          for system in job.systems} for key, job in JOBS.items()}}


def outputs(decisions: dict[str, dict[str, str]], changed: list[str]) -> list[str]:
    lines = [f"{key.replace('-', '_')}={json.dumps([s for s, answer in systems.items() if answer == RUN])}"
             for key, systems in decisions.items()]
    lines += [f"{step}={json.dumps(any(files.match(path) for path in changed))}" for step, files in STEPS.items()]
    return [*lines, "decisions=" + json.dumps(decisions, separators=(",", ":"))]


def _summary(decisions: dict[str, dict[str, str]]) -> str:
    rows = [f"| {'Python PR gate' if key == PLAN else JOBS[key].name.replace('{os}', system)} | {answer} |"
            for key, systems in decisions.items() for system, answer in systems.items()]
    return "\n".join(["### Jobs this pull request needs", "", "| job | |", "| --- | --- |", *rows, ""])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--github-output", action="store_true", help="also append the lines to $GITHUB_OUTPUT")
    args = ap.parse_args(argv)
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        full_ci = any(label.get("name") == LABEL for label in event["pull_request"].get("labels") or [])
        changed = [path for path in tests_since._git(
            "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD").split("\0") if path]
        executable = frozenset(line.partition("\t")[2] for line in tests_since._git("ls-files", "-s", "-z").split("\0")
                               if line.startswith("100755 "))
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"::error::the change of this pull request cannot be read: {e!r}")
        return 1

    def earlier(wanted):
        try:
            return still_green(wanted, event, os.environ["GITHUB_REPOSITORY"])
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, KeyError,
                subprocess.CalledProcessError) as e:
            print(f"::warning::the earlier runs cannot be read, so every needed job runs: {e!r}")
            return {}
    decisions = decide(changed, full_ci, earlier, executable)
    lines = outputs(decisions, changed)
    print("\n".join(lines))
    if args.github_output:
        ci_runner_files.append(ci_runner_files.OUTPUT, "\n".join(lines) + "\n")
    ci_runner_files.append(ci_runner_files.STEP_SUMMARY, _summary(decisions))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
