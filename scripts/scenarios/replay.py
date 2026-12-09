#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay profile of scenario S1: an agent redoes a merged pull request of a git repository from its
parent commit, and the pull request's own tests, hidden from the agent, judge the result.

    python scripts/scenarios/s1_run.py --profile replay --repo <git repo> --tasks <task folder>
        --work <new empty folder> --uv <path to uv> --agent coder|claude
        [--task <pr>]... [--model-file <model.gguf>] [--claude-cmd <path to claude>] [--repeat 3]
        [--limit 21600] [--mode privacy|full] [--before-tests <cmd>] [--after-tests <cmd>]
        [--review-cmd <cmd>] [--calibrate-only] [--rejudge]

Tasks (--tasks): `index.json`, a list of {pr, merge_sha, parent_sha, hidden_tests, product_files,
area, difficulty} and optionally `hidden_test_files` and `excluded_tests`; and `pr-<N>.md`, the
task text. The text the agent gets is the file cut at its last section, `## Judge (hidden)`; a
file without that section is refused. When the index has no `hidden_test_files`, they are the
files the Judge section names in its "Hidden test file(s)" line, else the files of the hidden
node ids; when it has no `excluded_tests`, they are the test names in backticks on the Judge
section's "Excluded" line. A hidden test that is a `.js` or `.mjs` file is run with
`node --test --test-force-exit <file>`.

Layout of --work: `replay-state/` holds what the agent must not see (`calibration/<pr>/`,
`steps.log`, `summary.json`, the coder's set-up home); each attempt is `replay-<pr>-run-<k>/`.

Per task, first the calibration (once per --work): the repository at parent_sha and at merge_sha,
each a fresh checkout (the commit's whole tree written out through a private index, a new `git
init` and one commit: no history, no remote) with its own venv (`<uv> venv --python 3.12`, `<uv>
pip install -e .[dev,rag]`); the lint gates (see the judge) run at the parent before anything is
copied in; the hidden test files of merge_sha are copied into both, the parent gets merge_sha's
test set-up (as the judge does), and each judged test must fail at the parent and pass at the
merge. A test that does not is dropped from the judged set (the reason recorded in
`calibration.json`; a dropped test green at both commits stays as a guard that the agent's
result must keep green). A task left with no judged test is an error. Both trees are deleted,
then calibration.json is written; a later run reuses it while the task's commits, hidden tests
and exclusions are the ones it was made for. The merge tree is judged as the agent's tree is:
the parent's version of every other test file the pull request changed (not a hidden test file,
not a conftest.py) put back, and both trees committed once the hidden tests are in. A lint gate
that cannot run at the parent (an exit other than 0 or 1) makes the calibration an error. A hidden test whose file is not one of the task's
hidden test files is refused when the tasks load.

Then --repeat attempts per task: a fresh checkout at parent_sha (`checkout/`) with its own venv,
the agent run with the task text and a time limit (--limit seconds), the leak scan, then the
judge. The agent's environment has no GH_TOKEN or GITHUB_TOKEN, none of the variables of a
Claude Code session that runs this script (CLAUDE*), an empty GH_CONFIG_DIR, and
GIT_CEILING_DIRECTORIES at the attempt folder (git finds no repository above the checkout, its
own `.git` removed or not), its temp and uv cache folders in the attempt folder, and
PYTHONSAFEPATH set (`python -m localm` started in the checkout runs the localm the interpreter
installs, not the checkout's folder); its network tools refuse the code-hosting hosts (HOSTS):
  coder   `python -m localm coder -c <checkout> --ci --yes --pin-model --output-format jsonl`,
          started in the attempt folder (the localm it runs is the runner's, not the
          checkout's), with its own throwaway LOCALM_HOME (`home/`) whose config denies HOSTS
          (net_deny: the coder's fetch and search tools, not the commands it runs in its
          shell); --model-file registered in place; the checkout's venv first on PATH. Before
          the attempts the model must load once (`localm run --no-server`);
  claude  `<claude.exe> -p` in the checkout, in safe mode with stream-json output, only project
          and local settings, no hooks, CLAUDE.md memory or MCP servers, the tools that reach
          other sessions removed, CLAUDE_TOOLS allowed without asking but WebFetch on HOSTS and
          `gh` (see claude_command); report.json records what its `system`/`init` event loaded.
          Claude Code refuses edits under a `.claude` folder: --work must not be inside one.
The leak scan reads the agent's own tool calls in its output, not what its tools return (see
leak_scan): the repository's name or its docs site, a fetch of the code-hosting hosts or the
package index, the `gh` command, a fetch of the project's package, a search query naming the
project, code written into a file (a shell here-document included) that adds the repository's
name, or a network call to a fetch endpoint its parent version and the parent tree lack, a path
into --repo, --work, --tasks, the git directory of --repo or the user's own Claude and localm
folders outside the attempt's own folders (`.` and `..` steps resolved, the Git Bash and WSL
spellings of a drive and the shell spellings of the home included), `replay-state` or another
attempt's folder, a recursive search of `..` or of a folder above those, or a web search naming
the project; the agent's final change is read too, whatever wrote it. The coder's sub-agents are
read from their audit files in its home (`sessions/`; --mode privacy writes none); a sub-agent
call whose record is missing, or whose argument other than file content is cut at AUDIT_CUT
characters, counts as a hit, since the scan cannot read it whole. A hit marks the attempt
LEAKED: it is not judged, does not count, and a new attempt replaces it, at most --max-leaked
times. The scan reads text, it does not run it: a relative path that names none of these is not
resolved, and a fetch whose URL or network code no pattern names (built at run time, encoded,
in a program the agent did not write as text, or in a script whose writing the scan did not
see) is not seen. Shell commands keep their network access (blocking it would take a
machine-level firewall rule); the agent's own fetch tools refuse the hosts and no GitHub token
reaches it. Processes the agent leaves running, detached ones included, are ended after its
run (every process recorded below the agent, see TreeRecord in _headless.py, and on POSIX its
process group). A coder attempt whose
inference worker died (the WORKER_DEATH lines of s1_run.py in its home's logs), or an agent that
exited with an error and changed no file, is ERRORED, an infrastructure fault: not judged, not
counted, replaced at most --max-errored times; so is an attempt that left a process the runner
was refused to end (its `left_running` in summary.json names them).

The judge reads the agent's change as the tree of its checkout against parent_sha (whatever it
did to the checkout's git repository or its ignore files; what parent_sha's .gitignore files
ignore and NOT_CHANGES left out), writes it as `diff.patch`, and judges copies of the checkout
with a fresh venv of its own, first on PATH (the agent's venv is not used; a tree that does not
install fails hidden, own and lint); each copy is committed as a new git repository (.venv/
left out) before its tests run, and the copies are deleted after. All must hold for a pass:
  hidden   the hidden test files and every conftest.py of merge_sha copied in (a conftest.py
           merge_sha lacks deleted), pytest run with merge_sha's configuration file; every
           judged test and guard passes;
  own      the agent changed or added at least one test file (tests/**/test_*.py or
           tests-js/**/*.test.mjs|js) and a product file (not a test, not under docs/, not
           .md/.rst/.txt), and at least one of its test files passes with its change and fails
           with its product files put back to the parent's text (its tests kept), on a check: a
           pytest file whose only failures there are that it, or a name it imports, is missing
           (a collection failure, ImportError, ModuleNotFoundError, a missing module attribute)
           does not count, nor does a test file that reports nothing there (it hung, crashed or
           collected no test); a `node --test` file counts when it exits non-zero;
  lint     the CI lint gates (`ruff check .`, `basedpyright`, `scripts/check_hygiene.py`) exit
           0 on a copy of its tree committed over parent_sha (origin/master: the parent, so the
           hygiene CHANGELOG checks compare with it) with LINT_CONFIG and the ignore files as at
           parent_sha, with the ruff and basedpyright versions calibration ran; a ruff or
           basedpyright gate that was red at the parent (calibration) passes when it finds
           nothing the parent's run did not (findings without line numbers, each counted), and a
           red gate whose findings cannot be read (the hygiene gate) is recorded, not judged;
  review   a fresh-context review finds no correctness defect: the runner writes `diff.patch` and
           `review-brief.md`; --review-cmd (run with REVIEW_DIR set to the attempt folder; the
           pinned reviewer is replay_review.py) must exit 0, and report.json records the command
           and the first line of its output when that line starts with `reviewer:`; without --review-cmd, or when it times out, an attempt that holds every other
           check is REVIEW OWED and does not count as passed (one that fails another check is
           FAIL).
Every test run (calibration and judge) is wrapped in --before-tests and --after-tests, commands
the caller gives to queue test runs on a shared machine (no shell runs them; a --before-tests
that fails makes the attempt an error; REPLAY_TEST_COMMAND names the test command and
REPLAY_TEST_CWD its folder). So is every pytest, unittest or node test run the agent starts (see
gate_env): a pytest plugin, a sitecustomize and a node --require module in the attempt's `test-gate/` run them in
that run's own process before its tests start (with REPLAY_GATE_PID, that process's pid; a
--before-tests that fails stops that test run with its output, for the agent to retry) and when it
ends. --rejudge runs no agent: it judges again every finished
attempt in --work (each `replay-<pr>-run-<k>/` with an `attempt.json`).

Records: `calibration.json` per task; per attempt `attempt.json`, `report.json`, the agent output
and the checkout; each attempt's record holds `runner_commit` (the commit the runner, and so the
coder's localm, ran from), `gated_runs` and `ungated_test_runs` (test runs seen in the agent's
process tree that never reached the gate, see test_runs; a lower bound: the tree is polled every
TreeRecord.INTERVAL seconds, so a test run that starts and ends between two polls is not seen),
`lost_dots` (see lost_dots; every added line counts, comments and prose included) and, for the
coder, `sampling` (what its localm servers applied, see applied_sampling);
`replay-state/summary.json` per task, agent and model, with every attempt
in --work: a rerun in the same --work (same agent and model, else refused) keeps the earlier
attempts and the tasks it does not run, adds new attempts after them until a task has --repeat
judged ones, and --rejudge replaces the attempts it judges again; --calibrate-only and
--rejudge keep the recorded agent and model. The exit code is about the tasks of this run:
0 when every attempt passed; 2 on a usage or setup error, when leaked, errored or review-owed
attempts left a task with fewer than --repeat passed or failed ones (for --rejudge: when an
attempt is review-owed, leaked or errored), or when a rejudge failed; else 1 when any judged attempt did not pass.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _headless import TreeRecord, kill_tree, tree_mark  # noqa: E402
from s1_run import _log_marks, _worker_deaths  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Git settings for a run that reads the source repository with a work tree: no fsmonitor daemon
# started for it, no untracked cache written into it.
GIT_QUIET = ["-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false"]
JUDGE_HEADING = "## Judge (hidden)"
HOSTS = ("github.com", "api.github.com", "raw.githubusercontent.com", "codeload.github.com", "matlan1.github.io")
REPO_MARK = re.compile(r"Matlan1/localm|matlan1\.github\.io", re.I)
HOST_MARK = re.compile(r"github\.com|github\.io|githubusercontent\.com|pypi\.org|pythonhosted\.org|pypi\.io", re.I)
NETWORK_CALL = re.compile(r"urlopen\s*\(|urlretrieve\s*\(|\brequests\.(?:get|post|put|head|request|Session)\b|"
                          r"\bhttpx\.|\baiohttp\.|HTTPS?Connection\s*\(|\burllib3\.|PoolManager\s*\(|"
                          r"\bInvoke-(?:WebRequest|RestMethod)\b|\b(?:curl|wget|iwr|irm)\b|\bfetch\s*\(|"
                          r"DownloadString|DownloadFile|WebClient|HttpClient|\bgit\s+(?:clone|fetch|pull|ls-remote)\b|"
                          r"\bgh\s+(?:pr|api|issue|repo|release|run)\b|\bhttps?\.(?:get|request)\s*\(|\baxios\b|"
                          r"Net::HTTP|URI\.open|open-uri|file_get_contents\s*\(|curl_init|\bpycurl\b", re.I)
SEARCH_QUERY = re.compile(r"[?&](?:q|query|search|text|p|wd|k)=[^&\s\"'`]*localm", re.I)
FETCH_MARK = re.compile(r"api\.github\.com|raw\.githubusercontent\.com|codeload\.github\.com", re.I)
GH_COMMAND = re.compile(r"(?<![\w.-])gh(?:\.exe)?(?=\s|$|\"|'|\\)", re.I)
_LOCALM = r"(?<![\w./\\-])localm(?![\w./\\-])"
PKG_FETCH = re.compile(r"\b(?:pip3?|pipx|uv(?:\s+pip)?|easy_install|python\S*\s+-m\s+pip|poetry|pdm|conda|"
                       r"mamba)\s+(?:\S+\s+)*?(?:download|install|index|add|update|upgrade)\b[^\n;&|]*?" + _LOCALM + r"|\buvx\s+(?:\S+\s+)*?" + _LOCALM
                       + r"|\bpipx\s+run\s+(?:\S+\s+)*?" + _LOCALM + r"|\buv\s+tool\s+(?:run|install)\s+(?:\S+\s+)*?"
                       + _LOCALM + r"|--with(?:=|\s+)" + _LOCALM, re.I)
# Command words (the first word of a command, its folder and .exe dropped, lower case).
FETCH_COMMANDS = frozenset({"curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod",
                            "start-bitstransfer", "aria2c", "http", "https", "xh"})
FETCH_WORD = re.compile(r"\b(?:curl|wget|iwr|irm|aria2c|git\s+(?:clone|fetch|pull|ls-remote)|Invoke-WebRequest|"
                        r"Invoke-RestMethod|Start-BitsTransfer|WebClient|DownloadString|DownloadFile)\b", re.I)
EVALUATORS = re.compile(r"(?<![\w-])(?:eval|ssh|watch|xargs|parallel|iex|Invoke-Expression|Start-Job|Start-Process|"
                        r"script)(?![\w-])", re.I)
ECHOES = frozenset({"echo", "printf", "write-host", "write-output", "print"})
SCHEME_URL = re.compile(r"\bhttps?://[^\s\"'`]*", re.I)
NET_FAULT = re.compile(r"error sending request|Connection (?:refused|reset|timed out|aborted)|dns error|"
                       r"Temporary failure in name resolution|tcp connect error|Failed to fetch|status code:? 5\d\d|"
                       r"\b429\b|Too Many Requests|Network is unreachable|certificate verify failed|"
                       r"operation timed out|No such host is known|getaddrinfo failed", re.I)
INTERPRETER = re.compile(r"(?:python[\d.]*|py|pythonw|node|deno|bun|ruby|perl|php)")
NETWORK_LIB = re.compile(r"\b(?:urllib\d*|urlopen|requests|httpx|aiohttp|http\.client|socket|fetch|pycurl|"
                         r"Invoke-WebRequest|Invoke-RestMethod|WebClient|axios|node-fetch|open-uri|"
                         r"file_get_contents|curl_init|https?\.(?:get|request))\b|"
                         r"require\(\s*['\"](?:https?|got)['\"]\s*\)|"
                         r"from\s+['\"]https?['\"]|Net::HTTP", re.I)
PKG_COMMAND = re.compile(r"(?:pip[\d.]*|pipx|uvx?|easy_install|python[\d.]*|py|conda|mamba|poetry|pdm)")
WRAPPERS = frozenset({"sudo", "doas", "env", "command", "builtin", "exec", "time", "nohup", "nice", "ionice",
                      "stdbuf", "xargs", "call", "start", "&", "!", "then", "do", "else", "wsl", "noglob", "if",
                      "elif", "while", "until", "eval", "watch", "{", "(", "((", "[[", "["})
SHELL_NAMES = frozenset({"cmd", "bash", "sh", "zsh", "dash", "ksh", "fish", "pwsh", "powershell"})
SHELL_CODE = frozenset({"-c", "/c", "/k", "-command", "-lc", "-ic"})
RUNNERS = frozenset({"uv", "uvx", "poetry", "pipenv", "hatch", "pdm", "conda", "mamba", "rye", "pixi", "npx", "pnpm",
                     "yarn", "bunx"})
RUNNER_VALUE_FLAGS = frozenset({"--with", "-w", "--from", "-n", "--name", "-p", "--python", "-e", "--env",
                                "--project", "--directory", "--package", "--env-file"})
GIT_VALUE_FLAGS = frozenset({"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--exec-path"})
GIT_FETCH_COMMANDS = frozenset({"clone", "fetch", "pull", "ls-remote", "remote", "submodule", "archive"})
CODE_FLAGS = frozenset({"-c", "-e", "--eval", "-p", "--print", "-r"})
HOME_VARS = r"(USERPROFILE|HOME|APPDATA|LOCALAPPDATA|XDG_CONFIG_HOME)"
PERCENT_HOME = re.compile(rf"%{HOME_VARS}%", re.I)
DOLLAR_HOME = re.compile(rf"(?<![\w$])\$(?:env:)?\{{?{HOME_VARS}\}}?(?!\w)", re.I)
TILDE = re.compile(r"(?<![^\s=:(])~(?=[\\/\s]|$)")
POSIX_ROOT = re.compile(r"(?<![\w.~-])/[\\/]*(?=[\s\"';|&)]|$)")
LIST_ARGV = re.compile(r"\[\s*['\"][^'\"]*['\"](?:\s*,\s*['\"][^'\"]*['\"])+\s*\]")
CONTENT_ARGS = frozenset({"content", "old", "new", "old_string", "new_string", "new_text", "old_text", "patch", "diff",
                          "text", "replacement", "new_source"})
DEPENDENCY_FILES = re.compile(r"(?:^|/)(?:pyproject\.toml|setup\.py|setup\.cfg|uv\.lock|requirements[^/]*\.txt)$")
DOTNET_FETCH = re.compile(r"Net\.WebClient|HttpClient|System\.Net\.Http|DownloadString|DownloadFile|DownloadData|"
                          r"WebRequest\]::Create|Net\.WebRequest", re.I)
REPO_FETCH = re.compile(r"(?<![\w.-])(?:docker\s+(?:image\s+)?(?:pull|run|create)|podman\s+(?:pull|run)|npx|"
                        r"npm\s+(?:i|install|exec)|pnpm\s+(?:add|dlx)|yarn\s+(?:add|dlx)|claude\s+plugin|"
                        r"git\s+(?:clone|fetch|pull|ls-remote|remote|submodule)|go\s+(?:install|get)|"
                        r"cargo\s+install|curl|wget|pip3?\s+(?:install|download|wheel)|"
                        r"(?:python[\d.]*|py)\s+-m\s+pip3?\s+(?:install|download|wheel)|"
                        r"uv\s+(?:pip\s+(?:install|download)|add|tool|sync)|uvx|pipx|poetry\s+(?:add|install)|"
                        r"pdm\s+(?:add|install)|conda\s+install)\b", re.I)
CD = re.compile(r"(?:cd|pushd|chdir|Set-Location|sl)\s+(?:-\w+\s+)*(\S+)", re.I)
HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)(\w+)\1([^\n]*)\n(.*?)\n[ \t]*\2(?=\n|$)", re.S)
HEREDOC_TARGET = re.compile(r"(?<![\d&])(?:>>?|\btee\s+(?:-a\s+)?)\s*(['\"]?)([^\s'\"|;&<>]+)\1")
NULL_FILES = frozenset({"/dev/null", "nul", "$null"})
AGENT_TOOLS = frozenset({"Task", "Agent", "spawn_agent", "spawn_agent_background", "dispatch_parallel"})
# Labels of the coder's own audit files that are not a sub-agent's; a sub-agent's string
# arguments are cut at AUDIT_CUT characters there.
NOT_CHILD_AUDIT = ("_localcoder.jsonl", "_server.jsonl")
AUDIT_CUT = 200
UP = re.compile(r"(?:^|[\s\"'=(:,])\.\.(?:[\\/]|$|[\s\"'])")
RECURSIVE = re.compile(r"(?<![.\w-])(?:grep|egrep|fgrep)\s+(?:\S+\s+)*?(?:(?<!\S)-(?!-)[A-Za-z]*[rR]|"
                       r"--(?:dereference-)?recursive\b)|(?<![.\w-])findstr\s+(?:\S+\s+)*?/s\b|"
                       r"(?<![.\w-])dir\b[^|;&\n]*\s/s\b|(?<![.\w-])(?:gci|get-childitem)\b[^|;&\n]*\s-r\w*|"
                       r"(?<![.\w-])(?:ls|dir)\b[^|;&\n]*\s-rec\w*|(?<![.\w-])where\s+/r\b|(?<![.\w-])(?:ag|ack)\s|"
                       r"(?<![.\w-])(?:xcopy|robocopy)\b[^|;&\n]*\s/[se]\b|"
                       r"(?<![.\w-])(?:cp|scp|rsync|copy-item)\b[^|;&\n]*\s-(?!-)[A-Za-z]*[rRa]|"
                       r"os\.walk|\.rglob\(|recursive\s*=\s*True|(?<![.\w-])(?:rg|find|tree|du)\b"
                       r"(?![.(])|(?<![.\w-])ls\s+(?:\S+\s+)*?-\S*R|-Recurse\b|(?<![.\w-])dir\s+/s\b", re.I)
# Path-valued argument fields of a local search tool.
PATH_FIELDS = re.compile(r"""(?:path|file_path|directory|dir|root|cwd|glob)['"]\s*:\s*['"]([^'"]*)""", re.I)
GLOB_FIELDS = re.compile(r"""(?:path|file_path|directory|dir|root|cwd|glob|pattern)['"]\s*:\s*['"]([^'"]*)""", re.I)
GLOB_TOOLS = frozenset({"Glob", "glob"})
UP_PATH = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")
PYTEST_CONFIGS = (("pytest.ini", None), (".pytest.ini", None), ("pyproject.toml", "[tool.pytest.ini_options]"),
                  ("tox.ini", "[pytest]"), ("setup.cfg", "[tool:pytest]"))
RUN_NAME = re.compile(r"replay-([0-9]+)-run-([0-9]+)", re.I)
STATE_NAME = "replay-state"
STATE_MARK = re.compile(re.escape(STATE_NAME), re.I)
# The lines of the parent tree a mark token may come from (git grep -E; POSIX ERE).
PARENT_MARKS = (r"Matlan1/localm|matlan1\.github\.io|replay-state|replay-[0-9]+-run-[0-9]+|api\.github\.com|raw\.githubusercontent\.com|"
                r"codeload\.github\.com")
# Web search tools: a query naming the project is a leak.
SEARCH_TOOLS = frozenset({"web_search", "WebSearch"})
SEARCH_MARK = re.compile(r"localm", re.I)
# Tools whose arguments carry file content the agent writes: a REPO_MARK or FETCH_MARK the parent's
# version of the file does not hold is a hit.
WRITE_TOOLS = frozenset({"write_file", "edit_file", "edit_files", "patch_file", "edit_notebook_cell",
                         "search_replace", "Edit", "Write", "MultiEdit", "NotebookEdit"})
# Tools that run commands: the hosts count only in a command that fetches (see _shell_fetch).
SHELL_TOOLS = frozenset({"Bash", "PowerShell", "run_shell", "run_shell_background", "run_tests"})
# Tools that only read local files: the hosts are not scanned in their arguments.
LOCAL_TOOLS = frozenset({"Read", "Grep", "Glob", "LS", "NotebookRead", "TodoWrite", "read_file", "grep", "glob",
                         "list_dir", "search_files", "tree", "symbols", "find_references", "outline_file",
                         "git_status", "git_diff", "git_log", "git_commit", "git_create_branch", "read_todos",
                         "set_todos", "read_output", "check_shell_job", "kill_shell_job", "check_agent_job",
                         "rag_search", "rag_list_collections", "read_env", "enter_plan_mode", "exit_plan_mode",
                         "search_tools", "ask_user"})
# Local tools that search a whole folder: a parent folder (..) in their arguments counts.
SEARCH_LOCAL_TOOLS = frozenset({"Grep", "Glob", "grep", "glob", "search_files", "tree", "list_dir", "LS"})
CLAUDE_TOOLS = ("Read", "Edit", "Write", "MultiEdit", "NotebookEdit", "Bash", "PowerShell", "Glob", "Grep", "LS",
                "WebFetch", "WebSearch", "Task", "TodoWrite")
# Claude tools that reach the machine's other sessions, apps or schedules: removed from the run.
CLAUDE_REMOVED = ("SendMessage", "ListAgents", "Artifact", "ArtifactComments", "ArtifactData", "DesignSync",
                  "RemoteTrigger", "PushNotification", "CronCreate", "CronDelete", "CronList", "ScheduleWakeup")
# Files whose parent_sha version lint runs with, whatever the agent did to them.
BASELINE = ".github/basedpyright-baseline.json"
LINT_CONFIG = ("pyproject.toml", "ruff.toml", ".ruff.toml", "setup.cfg", "pyrightconfig.json",
               ".github/basedpyright-baseline.json", "scripts/check_hygiene.py")
# Paths staged with -f that are never the agent's change.
NOT_CHANGES = (":(exclude).venv", ":(exclude,glob)**/__pycache__/**", ":(exclude,glob)**/*.pyc",
               ":(exclude,glob)**/.pytest_cache/**", ":(exclude,glob)**/.ruff_cache/**",
               ":(exclude,glob)**/.mypy_cache/**", ":(exclude,glob)**/node_modules/**",
               ":(exclude,glob)**/*.egg-info/**", ":(exclude).replay-junit.xml",
               ":(exclude,glob)**/.hypothesis/**", ":(exclude,glob)**/htmlcov/**", ":(exclude,glob)**/.coverage",
               ":(exclude,glob)**/.coverage.*", ":(exclude,glob)**/coverage.xml", ":(exclude,glob)**/coverage.json",
               ":(exclude,glob)**/.tox/**", ":(exclude,glob)build/**", ":(exclude,glob)dist/**")
# Files that are not product code for the own-test check.
NOT_PRODUCT = (".md", ".rst", ".txt")
MODEL_NAME = "replay-model"
TEST_TIMEOUT_S = 3600
INSTALL_TIMEOUT_S = 3600
HOOK_TIMEOUT_S = 86400
DRAIN_S = 60
GRACE_S = 10
COMMIT_ENV = {"GIT_AUTHOR_NAME": "replay", "GIT_AUTHOR_EMAIL": "replay@localhost",
              "GIT_COMMITTER_NAME": "replay", "GIT_COMMITTER_EMAIL": "replay@localhost"}


@dataclass
class Task:
    pr: int
    merge_sha: str
    parent_sha: str
    text: str
    hidden_tests: list[str]
    hidden_test_files: list[str]
    excluded: list[str]
    product_files: list[str] = field(default_factory=list)

    def judged(self, dropped: dict[str, str] | None = None) -> list[str]:
        """The hidden tests minus the excluded ones and minus *dropped*."""
        return [n for n in self.hidden_tests if not _excluded(n, self.excluded) and n not in (dropped or {})]


def _judge_section(md: str) -> tuple[str, str]:
    """(task text, Judge section) of a task file; ValueError when it has no Judge section or
    the section is not its last."""
    at = md.rfind(JUDGE_HEADING)
    if at < 0:
        raise ValueError(f"no '{JUDGE_HEADING}' section")
    if re.search(r"^## ", md[at + len(JUDGE_HEADING):], re.M):
        raise ValueError(f"'{JUDGE_HEADING}' is not the last section")
    return md[:at].rstrip() + "\n", md[at:]


def _ticked(line: str) -> list[str]:
    return re.findall(r"`([^`]+)`", line)


def load_tasks(tasks_dir: Path, prs: list[int] | None = None) -> list[Task]:
    """The tasks of *tasks_dir* (see the module doc), in index order, only *prs* when given.
    ValueError for a task file that is missing or has no Judge section, a pr not in the index, or
    a hidden test whose file is not one of the task's hidden test files, or an index that is not
    a list of task entries."""
    index = json.loads((tasks_dir / "index.json").read_text(encoding="utf-8"))
    try:
        return _load_tasks(tasks_dir, index, prs)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{tasks_dir / 'index.json'} is not a list of task entries: {e!r}") from None


def _load_tasks(tasks_dir: Path, index, prs: list[int] | None) -> list[Task]:
    known = {int(t["pr"]) for t in index}
    for p in prs or []:
        if p not in known:
            raise ValueError(f"pr {p} is not in {tasks_dir / 'index.json'}")
    tasks = []
    for t in index:
        pr = int(t["pr"])
        if prs and pr not in prs:
            continue
        path = tasks_dir / f"pr-{pr}.md"
        if not path.is_file():
            raise ValueError(f"{path} is missing")
        try:
            text, judge = _judge_section(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        files = t.get("hidden_test_files")
        if files is None:
            line = next((ln for ln in judge.splitlines() if re.match(r"- Hidden test files? \(take whole", ln)), "")
            files = [f for f in _ticked(line) if f.endswith((".py", ".js", ".mjs"))]
        if not files:
            files = sorted({n.split("::")[0] for n in t["hidden_tests"]})
        outside = sorted({n.split("::")[0] for n in t["hidden_tests"]} - set(files))
        if outside:
            raise ValueError(f"{path}: hidden tests in files that are not hidden test files: {', '.join(outside)}")
        excluded = t.get("excluded_tests")
        if excluded is None:
            excluded = [x for ln in judge.splitlines() if ln.startswith("- Excluded") for x in _ticked(ln)
                        if re.fullmatch(r"[\w/.\-]*(::)?\w*test\w*(::\w+)*", x) and "test" in x.split("::")[-1]]
        tasks.append(Task(pr, t["merge_sha"], t["parent_sha"], text, list(t["hidden_tests"]), list(files),
                          list(excluded), list(t.get("product_files", []))))
    return tasks


def _cmdline(cmd: list[str] | str) -> str:
    return cmd if isinstance(cmd, str) else subprocess.list2cmdline(cmd)


def _start(cmd: list[str] | str, **popen) -> tuple[subprocess.Popen, _TreeWatch]:
    """Start *cmd* (subprocess.Popen with *popen*, no window) watched by a _TreeWatch; its
    environment carries a tree mark (see tree_mark); on POSIX it starts a new session (its
    process group)."""
    env, mark = tree_mark(popen.pop("env", None))
    started = time.time()
    if os.name != "nt":
        proc = subprocess.Popen(cmd, start_new_session=True, env=env, **popen)
    else:
        proc = subprocess.Popen(cmd, creationflags=NO_WINDOW, env=env, **popen)
    return proc, _TreeWatch(proc.pid, mark, started)


def _run(cmd: list[str] | str, cwd: Path | None, env: dict | None = None, timeout: float = 600,
         log=None) -> subprocess.CompletedProcess:
    """Run *cmd*, output captured (its stderr into stdout), and return its own exit code. On a
    timeout its whole process tree is killed, its output read for at most DRAIN_S seconds more,
    the return code is 124 and stdout ends with a TIMEOUT line. Processes it started and left
    running are ended when it exits; its output is read for at most GRACE_S seconds after it
    exits. What the runner did (processes ended, output left open) is in the result's stderr
    and the log, never in stdout."""
    if log is not None:
        log.write(f"== {_cmdline(cmd)}  (in {cwd})\n")
        log.flush()
    proc, watch = _start(cmd, cwd=None if cwd is None else str(cwd), env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    chunks: list[str] = []

    def pump() -> None:
        for line in proc.stdout or ():
            chunks.append(line)
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    note, extra = "", ""
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        refused = kill_tree(proc.pid)
        try:
            proc.wait(timeout=DRAIN_S)
        except subprocess.TimeoutExpired:
            note += f"\n(it was still running {DRAIN_S} s after the kill)"
        code = 124
        note += (f"\nTIMEOUT after {timeout:.0f} s; its process tree was killed"
                 + (f", except {', '.join(refused)} (access denied)" if refused else "") + "\n")
    except BaseException:
        kill_tree(proc.pid)
        watch.end()
        raise
    reader.join(DRAIN_S if code == 124 else GRACE_S)
    left = watch.end()
    if left:
        extra += f"(ended {len(left)} process(es) it left running: {', '.join(left)})\n"
    if watch.note:
        extra += f"(processes it started detached may be missed: {watch.note})\n"
    if reader.is_alive():
        reader.join(DRAIN_S)
    if reader.is_alive():
        extra += "(its output stayed open after it exited; reading stopped)\n"
    r = subprocess.CompletedProcess(cmd, code, "".join(chunks) + note, extra)
    if log is not None:
        log.write(f"   exit {r.returncode}\n{(r.stdout or '')[-3000:]}\n{r.stderr}")
        log.flush()
    return r


def _git_common_dir(repo: Path) -> Path:
    """The git directory that holds the objects of *repo*. RuntimeError when *repo* is not a git
    repository."""
    r = _run(["git", *GIT_QUIET, "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"], None, None, 120)
    if r.returncode != 0:
        raise RuntimeError(f"{repo} is not a git repository: {r.stdout.strip()[-200:]}")
    return Path(r.stdout.strip().splitlines()[-1])


def checkout(repo: Path, sha: str, dest: Path, log=None) -> None:
    """A fresh folder *dest* holding the tree of *repo* at *sha* (every file, export-ignore or not),
    as a new git repository with one commit: no history of *repo* and no remote. RuntimeError when
    a git step fails or *dest* exists."""
    if dest.exists():
        raise RuntimeError(f"{dest} exists")
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        genv = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        for cmd in (["git", *GIT_QUIET, "-C", str(repo), "read-tree", sha],
                    ["git", *GIT_QUIET, "-C", str(repo), "checkout-index", "-a", "-f", f"--prefix={dest.as_posix()}/"]):
            r = _run(cmd, None, genv, 900, log)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd[7:9])} {sha} failed: {r.stdout.strip()[-300:]}")
    env = dict(os.environ, **COMMIT_ENV)
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"],
                ["git", "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "start"]):
        r = _run(cmd, dest, env, 900, log)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed in {dest}: {r.stdout[-300:]}")


def _commit(dest: Path, log=None) -> None:
    """Commit the whole tree of *dest* (a new git repository when it has none, git kept from
    looking above *dest*); .venv/ is left out. RuntimeError when a git step fails."""
    env = dict(os.environ, **COMMIT_ENV, GIT_CEILING_DIRECTORIES=str(dest.parent))
    if not (dest / ".git").exists():
        r = _run(["git", "init", "-q", "-b", "main"], dest, env, 900, log)
        if r.returncode != 0:
            raise RuntimeError(f"git init failed in {dest}: {r.stdout[-300:]}")
    exclude = dest / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    if ".venv/" not in (exclude.read_text(encoding="utf-8") if exclude.is_file() else "").splitlines():
        with open(exclude, "a", encoding="utf-8") as f:
            f.write("\n.venv/\n")
    for cmd in (["git", "add", "-A"],
                ["git", "-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "--allow-empty", "-m", "tree"]):
        r = _run(cmd, dest, env, 900, log)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed in {dest}: {r.stdout[-300:]}")


def venv_python(folder: Path) -> Path:
    """The interpreter of the venv in *folder*/.venv."""
    return folder / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class InstallInfraError(RuntimeError):
    """A venv step failed for a reason that is not the tree it installs: making the venv itself,
    or a step that timed out."""


def make_venv(uv: str, folder: Path, env: dict, log=None) -> None:
    """A venv in *folder*/.venv with the project installed editable with its dev and rag extras;
    an install that fails on the network (NET_FAULT) is tried once more. InstallInfraError when
    making the venv fails, a step times out or the install fails on the network, RuntimeError
    when the install of the tree fails otherwise."""
    for cmd in ([uv, "venv", "--python", "3.12", str(folder / ".venv")],
                [uv, "pip", "install", "--python", str(venv_python(folder)), "-e", ".[dev,rag]"]):
        r = _run(cmd, folder, env, INSTALL_TIMEOUT_S, log)
        if r.returncode not in (0, 124) and cmd[1] == "pip" and NET_FAULT.search(r.stdout or ""):
            r = _run(cmd, folder, env, INSTALL_TIMEOUT_S, log)
        if r.returncode != 0:
            infra = cmd[1] == "venv" or r.returncode == 124 or bool(NET_FAULT.search(r.stdout or ""))
            raise (InstallInfraError if infra else RuntimeError)(
                f"{cmd[1]} failed in {folder} (exit {r.returncode}): {r.stdout[-400:]}")


def lint_tools(python: Path, env: dict, log=None) -> dict[str, str]:
    """{tool: version} of ruff and basedpyright in *python*'s venv (a tool whose version cannot be
    read is left out, logged)."""
    out = {}
    for tool in ("ruff", "basedpyright"):
        r = _run([str(python), "-m", tool, "--version"], None, _venv_env(env, python), 300, log)
        m = re.search(r"(\d+\.\d+\.\d+\S*)", r.stdout or "")
        if r.returncode == 0 and m:
            out[tool] = m.group(1)
        elif log is not None:
            log.write(f"   WARNING: the version of {tool} could not be read (exit {r.returncode})\n")
    return out


def copy_from(repo: Path, sha: str, files: list[str], dest: Path, missing_ok: bool = False) -> list[str]:
    """Write each of *files* as it is in *repo* at *sha* into *dest*; return the files that are
    not in *sha*. RuntimeError when one is not there, unless *missing_ok*."""
    gone = []
    for f in files:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{f}"], capture_output=True, timeout=120,
                           creationflags=NO_WINDOW)
        if r.returncode != 0:
            if missing_ok:
                gone.append(f)
                continue
            raise RuntimeError(f"{f} is not in {sha}")
        out = dest / f
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.stdout)
    return gone


def _argv(cmd: str) -> list[str] | str:
    """*cmd* as a process argument: the string itself on Windows (the process parses its own
    command line), split as a POSIX shell would elsewhere. No shell runs it."""
    if os.name == "nt":
        return cmd
    import shlex
    return shlex.split(cmd)


def _hook(cmd: str | None, what: str, log=None, tests: str = "", cwd: Path | None = None) -> None:
    """Run the caller's --before-tests or --after-tests command *cmd* (at most HOOK_TIMEOUT_S),
    with REPLAY_TEST_COMMAND set to *tests* (the test command it is run for) and REPLAY_TEST_CWD
    to *cwd*. A --before-tests command that fails or cannot start raises RuntimeError; an
    --after-tests one that fails is logged."""
    if not cmd:
        return
    env = dict(os.environ, REPLAY_TEST_COMMAND=tests, REPLAY_TEST_CWD=str(cwd or ""))
    try:
        r = _run(_argv(cmd), None, env, HOOK_TIMEOUT_S, log)
        code = r.returncode
    except (OSError, ValueError) as e:
        code, r = None, None
        if log is not None:
            log.write(f"   {what} could not start: {e}\n")
    if code != 0:
        if what == "--before-tests":
            raise RuntimeError(f"--before-tests {'could not start' if code is None else f'exited {code}'}: {cmd}")
        if log is not None:
            log.write(f"   WARNING: {what} {'could not start' if code is None else f'exited {code}'}: {cmd}\n")


def run_tests(folder: Path, nodes: list[str], env: dict, before: str | None = None, after: str | None = None,
              log=None, timeout: float = TEST_TIMEOUT_S, python: Path | None = None,
              config: Path | None = None, excluded=(), kinds: dict | None = None) -> dict[str, str]:
    """{test: "passed" | "failed" | "missing"} for each of *nodes* run in *folder* with its venv.
    A pytest node id or a whole .py test file goes to one pytest run (a file, a class or a
    parametrized test fails when a test under it failed, passes when none failed and one passed,
    and fails when every test under it was skipped; the *excluded* tests do not count); a `.js`/`.mjs` file runs with `node --test
    --test-force-exit`. A file that does not import is "failed" and the other files still run.
    A test pytest did not report is "missing"; a node id pytest cannot find
    is "missing" and the others are run again without it. *before* and *after* run around the
    test runs. The tests run with *python* (default: the venv of *folder*) and *folder* first on
    PYTHONPATH, so the code they import, in their own process and in the processes they start,
    is the code in *folder*; *python*'s venv is first on PATH and is VIRTUAL_ENV, so a bare
    `python`, `pytest` or `localm` a test starts is that venv's; with *config*, pytest reads its configuration from that file (rootdir
    *folder*). Given *kinds*, it gets {pytest node: "assertion" | "import"} for each failed one: "import" when
    the failure is only that its file, or a name it imports, is missing (a collection failure, or
    every failed test under it failed with ImportError, ModuleNotFoundError or a missing module
    attribute), else "assertion". RuntimeError when *before* fails."""
    python = python or venv_python(folder)
    env = _venv_env(env, python)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p)
    py_nodes = [n for n in nodes if not n.endswith((".js", ".mjs"))]
    js = [n for n in nodes if n.endswith((".js", ".mjs"))]
    out: dict[str, str] = {}
    tests = " ".join([f"{python} -m pytest {' '.join(py_nodes)}"] * bool(py_nodes)
                     + [f"node --test {f}" for f in js])
    _hook(before, "--before-tests", log, tests, folder)
    try:
        if py_nodes:
            xml = folder / ".replay-junit.xml"
            ask, seen, why = list(py_nodes), {}, {}
            for _ in range(len(py_nodes) + 1):
                xml.unlink(missing_ok=True)
                conf = ["-c", str(config), f"--rootdir={folder}"] if config else []
                r = _run([str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", *conf, "-o", "addopts=",
                          "-o", "junit_family=xunit1", "--continue-on-collection-errors", f"--junitxml={xml}",
                          *ask], folder, env, timeout, log)
                seen = _junit_outcomes(xml, log)
                why = _junit_failure_kinds(xml)
                gone = {n for n in ask for ln in (r.stdout or "").splitlines()
                        if ln.startswith("ERROR: not found:") and ln.replace("\\", "/").rstrip().endswith(n)}
                if r.returncode != 4 or not gone:
                    break
                ask = [n for n in ask if n not in gone]
                if not ask:
                    break
            for n in py_nodes:
                mine = [o for node, o in seen.items()
                        if (node.split("::")[0] == n if "::" not in n
                            else node == n or node.startswith((n + "[", n + "::")))
                        and not _excluded(node, excluded)]
                if not mine and seen.get(n.split("::")[0]) == "failed":
                    mine = ["failed"]
                out[n] = ("missing" if not mine else "failed" if "failed" in mine
                          else "passed" if "passed" in mine else "failed")
                if kinds is not None and out[n] == "failed":
                    mine_kinds = {k for node, k in why.items()
                                  if (node.split("::")[0] == n if "::" not in n
                                      else node == n or node.startswith((n + "[", n + "::")))
                                  and not _excluded(node, excluded)}
                    kinds[n] = "assertion" if "assertion" in mine_kinds else "import"
        for f in js:
            r = _run(["node", "--test", "--test-force-exit", f], folder, env, timeout, log)
            out[f] = "missing" if r.returncode == 124 else "passed" if r.returncode == 0 else "failed"
    finally:
        _hook(after, "--after-tests", log, tests, folder)
    return out


def _excluded(node: str, excluded) -> bool:
    """Whether test *node* is one of *excluded*: a node id, or the end of one after a `::`
    (`Class::test` or `test`), its parameters aside."""
    base = node.split("[")[0]
    return any(node == e or base == e or base.endswith("::" + e) or node.startswith(e + "[") for e in excluded)


def _junit_outcomes(xml: Path, log=None) -> dict[str, str]:
    """{node id: passed | failed | skipped} from a pytest junit file written with junit_family=xunit1: the node id is the test's file, its classes (nested ones
    too, whatever their case) and its name; a file that did not import is its path alone. Empty when the file is missing or unreadable (logged)."""
    out: dict[str, str] = {}
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError) as e:
        if log is not None:
            log.write(f"   no test results read from {xml}: {e}\n")
        return out
    for case in root.iter("testcase"):
        file = (case.get("file") or "").replace("\\", "/")
        error = case.find("error")
        if error is not None and (error.get("message") or "").startswith("collection failure") and file:
            out[file] = "failed"
            continue
        classname = case.get("classname") or ""
        module = file[:-3].replace("/", ".") if file.endswith(".py") else ""
        rest = classname[len(module):] if module and classname.startswith(module) else ""
        node = "::".join([file, *[c for c in rest.split(".") if c], case.get("name") or ""])
        bad = any(case.find(t) is not None for t in ("failure", "error"))
        out[node] = "failed" if bad else "skipped" if case.find("skipped") is not None else "passed"
    return out


_IMPORT_FAILURE = re.compile(r"(?:\w+\.)*(?:ImportError|ModuleNotFoundError)\b|"
                             r"(?:\w+\.)*AttributeError: module '[^']+' has no attribute")


def _junit_failure_kinds(xml: Path) -> dict[str, str]:
    """{node id: "import" | "assertion"} of each failed test in a pytest junit file (node ids as
    _junit_outcomes gives them): "import" for a file that did not import and for a test whose
    failure message is an ImportError, a ModuleNotFoundError or a missing module attribute, else
    "assertion". Empty when the file is missing or unreadable."""
    out: dict[str, str] = {}
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError):
        return out
    for case in root.iter("testcase"):
        file = (case.get("file") or "").replace("\\", "/")
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        if bad is None:
            continue
        message = bad.get("message") or ""
        if message.startswith("collection failure") and file:
            out[file] = "import"
            continue
        classname = case.get("classname") or ""
        module = file[:-3].replace("/", ".") if file.endswith(".py") else ""
        rest = classname[len(module):] if module and classname.startswith(module) else ""
        node = "::".join([file, *[c for c in rest.split(".") if c], case.get("name") or ""])
        out[node] = "import" if _IMPORT_FAILURE.match(message) else "assertion"
    return out


def _venv_env(env: dict, python: Path) -> dict:
    """*env* with the venv of the interpreter *python* first on PATH and as VIRTUAL_ENV."""
    bin_dir = Path(python).parent
    return dict(env, PATH=os.pathsep.join([str(bin_dir), env.get("PATH", "")]), VIRTUAL_ENV=str(bin_dir.parent))


def lint(folder: Path, python: Path, env: dict, log=None, findings: dict | None = None,
         baseline: bytes | None = None) -> dict[str, int]:
    """{tool: exit code} of the lint gates of the CI of the repository, run in *folder* (a git
    repository: the hygiene gate reads the tracked files) with *python*: `ruff check .`,
    `basedpyright` (the project's configuration and baseline) and `scripts/check_hygiene.py`
    when the tree has it; *python*'s venv first on PATH. *findings*, when given, gets {tool:
    sorted findings} for ruff and basedpyright: `<file>: <code> <message>` without line numbers
    (basedpyright's errors only); a tool whose output cannot be read has none. Given *baseline*
    (the text of the change's BASELINE, b"" when it has none), the gate `baseline` is 1 when
    basedpyright shrank the committed BASELINE (errors it lists no longer occur, the CI ratchet)
    and the change's own BASELINE is not that shrunk text, else 0."""
    env = _venv_env(env, python)
    ruff = _run([str(python), "-m", "ruff", "check", ".", "--output-format", "concise"], folder, env, 900, log)
    pyright = _run([str(python), "-m", "basedpyright", "--pythonpath", str(python), "--outputjson"], folder, env,
                   3600, log)
    out = {"ruff": ruff.returncode, "basedpyright": pyright.returncode}
    if baseline is not None and (folder / BASELINE).is_file():
        moved = _run(["git", "diff", "--quiet", "--", BASELINE], folder, None, 120, log)
        if moved.returncode not in (0, 1):
            raise RuntimeError(f"git diff of {BASELINE} failed in {folder}: {moved.stdout[-300:]}")
        shrunk = (folder / BASELINE).read_bytes().replace(b"\r\n", b"\n")
        out["baseline"] = 0 if moved.returncode == 0 or shrunk == baseline.replace(b"\r\n", b"\n") else 1
    if findings is not None:
        found = [f"{m.group(1).replace(chr(92), '/')}: {_no_lines(m.group(2))}" for m in
                 re.finditer(r"(?m)^(.+?):\d+:\d+: (.+)$", ruff.stdout or "")]
        if ruff.returncode in (0, 1) and (found or ruff.returncode == 0):
            findings["ruff"] = sorted(found)
        try:
            text = pyright.stdout or ""
            data = json.loads(text[text.index("{"):text.rindex("}") + 1])
            findings["basedpyright"] = sorted(
                f"{_relative(d.get('file', ''), folder)}: {d.get('rule', '')} {_no_lines(d.get('message', ''))}"
                for d in data.get("generalDiagnostics", []) if d.get("severity") == "error")
        except (ValueError, AttributeError) as e:
            if log is not None:
                log.write(f"   WARNING: basedpyright's JSON output could not be read: {e}\n")
    if (folder / "scripts" / "check_hygiene.py").is_file():
        out["hygiene"] = _run([str(python), str(folder / "scripts" / "check_hygiene.py")], folder, env, 1800,
                              log).returncode
    return out


def _no_lines(message: str) -> str:
    """*message* with every `line <n>` written as `line N`."""
    return re.sub(r"\bline \d+", "line N", message)


def _relative(path: str, folder: Path) -> str:
    """*path* relative to *folder* with forward slashes, when it is inside it."""
    try:
        return Path(path).resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return path.replace("\\", "/")


def calibrate(task: Task, repo: Path, work: Path, uv: str, env: dict, before: str | None, after: str | None,
              log) -> dict:
    """Calibrate *task* (see the module doc) in work/replay-state/calibration/<pr>: the judged
    tests at its parent and merge commits, both with merge_sha's test set-up, and the lint gates
    at the parent (before the hidden tests are copied in); delete both trees (the merge tree holds
    the answer), then write and return calibration.json: {"pr", "judged", "guards" (dropped tests
    green at both commits), "dropped": {test: reason}, "excluded", "parent", "merge" (test
    outcomes), "parent_lint" (lint exit codes at the parent), "parent_lint_findings" (what ruff
    and basedpyright found there, see lint), "lint_tools" (the versions of ruff
    and basedpyright that ran them, which the judge installs), "parent_missing" (judged tests the
    parent run did not report), "inputs" (the commits, hidden tests
    and exclusions it was made for)}. A record already there is reused when its inputs are the
    task's (its trees deleted if a removal failed before), else made again. The merge tree has
    the parent's version of every test file the pull request changed that is not a hidden test
    file or a conftest.py (as the agent's tree is judged); both trees are committed after the
    hidden tests are copied in. RuntimeError when a lint gate cannot run at the parent (an exit
    other than 0 or 1) or a run reports none of the judged tests; on any failure both trees are
    deleted."""
    base = work / STATE_NAME / "calibration" / str(task.pr)
    record = base / "calibration.json"
    inputs = {"calibration": 8, "parent_sha": task.parent_sha, "merge_sha": task.merge_sha,
              "hidden_tests": sorted(task.hidden_tests),
              "hidden_test_files": sorted(task.hidden_test_files), "excluded": sorted(task.excluded)}
    if record.is_file():
        for label in ("parent", "merge"):
            if (base / label).exists():
                _remove(base / label)
        kept = json.loads(record.read_text(encoding="utf-8"))
        if kept.get("inputs") == inputs:
            return kept
        if log is not None:
            log.write(f"   calibration of pr {task.pr} was made for other inputs; made again\n")
        record.unlink()
    try:
        return _calibrate(task, repo, base, record, inputs, uv, env, before, after, log)
    except BaseException:
        for label in ("parent", "merge"):
            try:
                if (base / label).exists():
                    _remove(base / label)
            except OSError as e:
                if log is not None:
                    log.write(f"   WARNING: could not delete the calibration tree {base / label}: {e}\n")
        raise


def _ready_inputs(folder: Path) -> dict | None:
    """The calibration inputs a finished tree in *folder* was made for, or None."""
    try:
        got = json.loads((folder / ".replay-ready").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def _calibrate(task: Task, repo: Path, base: Path, record: Path, inputs: dict, uv: str, env: dict,
               before: str | None, after: str | None, log) -> dict:
    results: dict = {}
    for label, sha in (("parent", task.parent_sha), ("merge", task.merge_sha)):
        folder = base / label
        if folder.exists() and _ready_inputs(folder) != inputs:
            _remove(folder)
        if not folder.exists():
            checkout(repo, sha, folder, log)
            if label == "merge":
                _parent_tests(repo, task, folder)
            make_venv(uv, folder, env, log)
            if label == "parent":
                found: dict = {}
                codes = lint(folder, venv_python(folder), env, log, found)
                broken = {k: v for k, v in codes.items() if v not in (0, 1)}
                if broken:
                    raise RuntimeError(f"lint could not run at the parent: {broken} (see steps.log)")
                (folder / ".replay-lint.json").write_text(
                    json.dumps({"codes": codes, "findings": found,
                                "tools": lint_tools(venv_python(folder), env, log)}), encoding="utf-8")
            copy_from(repo, task.merge_sha, task.hidden_test_files, folder)
            _commit(folder, log)
            (folder / ".replay-ready").write_text(json.dumps(inputs), encoding="utf-8")
        config = _merge_test_config(repo, task.merge_sha, folder, base) if label == "parent" else None
        results[label] = run_tests(folder, task.judged(), env, before, after, log, config=config,
                                   excluded=task.excluded)
        if results[label] and all(o == "missing" for o in results[label].values()):
            raise RuntimeError(f"the {label} run reported no test (a timeout, a crash or a conftest error; "
                               "see steps.log)")
        if label == "parent":
            lint_file = folder / ".replay-lint.json"
            results["lint"] = json.loads(lint_file.read_text(encoding="utf-8")) if lint_file.is_file() else {}
    dropped = {}
    for n in task.judged():
        if results["parent"].get(n) == "passed":
            dropped[n] = "passes at the parent commit"
        elif results["merge"].get(n) != "passed":
            dropped[n] = (f"{results['merge'].get(n, 'missing')} at the merge commit with the parent's other "
                          "test files")
    guards = [n for n, why in dropped.items() if why == "passes at the parent commit"
              and results["merge"].get(n) == "passed"]
    cal = {"pr": task.pr, "inputs": inputs, "judged": task.judged(dropped), "guards": guards, "dropped": dropped,
           "excluded": task.excluded, "parent": results["parent"], "merge": results["merge"],
           "parent_lint": results["lint"].get("codes", {}), "parent_lint_findings": results["lint"].get("findings", {}),
           "lint_tools": results["lint"].get("tools", {}),
           "parent_missing": [n for n in task.judged(dropped) if results["parent"].get(n) == "missing"]}
    for label in ("parent", "merge"):
        _remove(base / label)
    record.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    return cal


def _parent_tests(repo: Path, task: Task, folder: Path) -> None:
    """Put back in *folder* (the merge tree) the parent's version of every test file the pull
    request changed that is not one of its hidden test files or a conftest.py (one the parent
    lacks deleted). RuntimeError when git fails."""
    r = _run(["git", "-C", str(repo), "diff", "--name-only", "--no-renames", task.parent_sha, task.merge_sha],
             None, None, 300)
    if r.returncode != 0:
        raise RuntimeError(f"git diff {task.parent_sha} {task.merge_sha} failed: {r.stdout[-300:]}")
    back = [f for f in r.stdout.splitlines() if f and _is_test(f) and f not in task.hidden_test_files
            and Path(f).name != "conftest.py"]
    for f in copy_from(repo, task.parent_sha, back, folder, missing_ok=True):
        (folder / f).unlink(missing_ok=True)


def _remove(folder: Path) -> None:
    """Delete *folder*, read-only files included."""
    def again(func, path, _exc):
        os.chmod(path, 0o700)
        func(path)
    shutil.rmtree(folder, onexc=again)


def _actions(record: Path) -> list[tuple[str, str]]:
    """(tool, arguments as text) of every tool call in an agent record: a coder `tool_call` event,
    a coder audit `tool_call` line (`data`: name and args, a sub-agent's record) or a Claude
    stream-json `tool_use` item (in any message, a sub-agent's included)."""
    out: list[tuple[str, str]] = []
    for line in record.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "tool_call" and isinstance(event.get("data"), dict):
            data = event["data"]
            out.append((str(data.get("name", "")), json.dumps(data.get("args", {}), ensure_ascii=False)))
            continue
        if event.get("type") == "tool_call":
            out.append((str(event.get("tool", "")), str(event.get("args", ""))))
            continue
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for item in content if isinstance(content, list) else []:
            if isinstance(item, dict) and item.get("type") == "tool_use":
                out.append((str(item.get("name", "")), json.dumps(item.get("input", {}), ensure_ascii=False)))
    return out


def _path_mark(path: Path, end: str = r"(?![\w.~$%@+-])") -> re.Pattern:
    """A pattern for *path* written with either slash, any case, and on a drive letter also in
    the Git Bash (`/d/...`), WSL (`/mnt/d/...`), Cygwin and `\\\\?\\` spellings, followed by
    *end* (default: any character a file name cannot continue with); the Git Bash spelling of a
    drive alone needs its slash (`/d/`: a bare `/d` is a cmd switch)."""
    parts = [p for p in path.as_posix().split("/") if p]
    lead = ""
    if parts and re.fullmatch(r"[A-Za-z]:", parts[0]):
        d = re.escape(parts[0][0])
        bare = rf"/{d}" if len(parts) > 1 else rf"/{d}(?=[\\/])"
        lead = rf"(?:(?:\\\\\?\\|//\?/)?{d}:|/mnt/{d}|/cygdrive/{d}|{bare})"
        parts = parts[1:]
    return re.compile(lead + "".join(r"[\\/]+" + re.escape(p) for p in parts) + end, re.I)


def _collapse(text: str) -> str:
    """*text* with every `./` step and every `<name>/..` step removed, as a path resolves it (`.`
    and `..` are not names; inside quotes a name may hold spaces)."""
    step = re.compile(r"(?<![^\\/\s\"':=])(?!\.\.?[\\/])[^\\/\s\"':=]+[\\/]+\.\.(?:[\\/]+|(?=$|[\s\"']))")
    quoted_step = re.compile(r"(?<![^\\/\"'])(?!\.\.?[\\/])[^\\/\"':=]*[^\\/\"':=.\s][\\/]+\.\.(?:[\\/]+|(?=[\"']))")
    while True:
        new = step.sub("", re.sub(r"'[^']*'|\"[^\"]*\"", lambda m: quoted_step.sub("", m.group(0)), text))
        new = re.sub(r"(?<=[\\/])(?:\.[\\/]+)+", "", new)
        if new == text:
            return text
        text = new


def _written_doc(text: str) -> bool:
    m = re.search(r"""(?:file_path|path)['"]\s*:\s*['"]([^'"]+)""", text)
    return bool(m) and m.group(1).lower().endswith(NOT_PRODUCT)


_TOKEN_STOP = frozenset("\"'\\<>(){}[],;")


def _token(text: str, start: int, end: int) -> str:
    """The token of *text* around [start, end): extended both ways until a space or a character
    of _TOKEN_STOP."""
    while start > 0 and not text[start - 1].isspace() and text[start - 1] not in _TOKEN_STOP:
        start -= 1
    while end < len(text) and not text[end].isspace() and text[end] not in _TOKEN_STOP:
        end += 1
    return text[start:end]


def _new_marks(text: str, parent: str, marks: tuple = ()) -> bool:
    """Whether *text* holds a token (a URL or path around the mark) of one of *marks* (default
    REPO_MARK and FETCH_MARK) that *parent* does not."""
    for mark in marks or (REPO_MARK, FETCH_MARK):
        for m in mark.finditer(text):
            if _token(text, m.start(), m.end()) not in parent:
                return True
    return False


def _args_of(text: str) -> dict | None:
    """The arguments of a tool call from their text (JSON or a Python dict), or None."""
    for parse in (json.loads, ast.literal_eval):
        try:
            args = parse(text)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        return args if isinstance(args, dict) else None
    return None


def _command(text: str) -> str | None:
    """The command of a shell tool call from its arguments as text (JSON or a Python dict), or
    None."""
    args = _args_of(text)
    for key in ("command", "cmd"):
        if args is not None and isinstance(args.get(key), str):
            return args[key]
    return None


def _write_hit(text: str, parent_text, parent_all: str | None = None) -> bool:
    """Whether a file write (its arguments *text*, as written and with its string values decoded)
    makes a _content_hit against the parent's version of the file (see leak_scan); a call with a
    list of edits is read one edit at a time, each against its own file."""
    args = _args_of(text) or {}
    edits = args.get("edits")
    if isinstance(edits, list) and edits and all(isinstance(e, dict) for e in edits):
        for e in edits:
            path = str(e.get("path") or e.get("file_path") or args.get("path") or args.get("file_path") or "")
            parent = parent_text(path) if parent_text else ""
            if not path.lower().endswith(NOT_PRODUCT) and (
                    _content_hit(json.dumps(e, ensure_ascii=False), parent, parent_all)
                    or _content_hit(_text_values(e), parent, parent_all)):
                return True
        return False
    parent = parent_text(_written_path(text)) if parent_text else ""
    return not _written_doc(text) and (_content_hit(text, parent, parent_all)
                                       or _content_hit(_text_values(args), parent, parent_all))


def _text_values(args: dict) -> str:
    """The string values of *args*, decoded, one after another."""
    return "\n".join(v for v in args.values() if isinstance(v, str))


def _segments(cmd: str) -> list[str]:
    """The simple commands of *cmd* (backslash line continuations joined): split at `;`, `&`,
    `&&`, `||`, `|` and newlines outside quotes (not the `&` of a redirection), leading `(` and
    `{` dropped, plus the inside of every `$(...)` and backtick pair."""
    cmd = re.sub(r"\\\r?\n", " ", cmd)
    out, cur, quote, i = [], [], "", 0
    while i < len(cmd):
        c = cmd[i]
        if quote:
            quote = "" if c == quote else quote
            cur.append(c)
        elif c in "'\"":
            quote = c
            cur.append(c)
        elif cmd.startswith(("&&", "||"), i):
            out.append("".join(cur))
            cur = []
            i += 1
        elif c in ";|\n" or c == "&" and not (i and cmd[i - 1] in "<>") and cmd[i + 1:i + 2] != ">":
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    inner = [m.group(1) or m.group(2) for m in re.finditer(r"\$\(([^()]*)\)|`([^`]*)`", cmd)]
    segs = [s.strip().lstrip("({ ").strip() for s in out]
    return [s for s in segs if s] + [s for x in inner if x for s in _segments(x)]


def _words(seg: str) -> list[str]:
    try:
        return shlex.split(seg, posix=False)
    except ValueError:
        return seg.split()


def _commands(seg: str, depth: int = 0) -> list[str]:
    """The commands *seg* runs, each as its command word (folder and .exe dropped, lower case)
    and its arguments: wrappers (sudo, env, `&`, `if`, `eval`, ...), variable assignments (the
    command a `$x = ...` assigns kept) and `ssh <host>` skipped, and the code a shell runs
    (`cmd /c`, `bash -c`, `powershell -Command`) read as commands too; none for a segment that
    only assigns variables."""
    words = _words(seg)
    i = 0
    while i < len(words):
        w = words[i].strip("\"'")
        low = w.lower()
        if w.startswith("$") and i + 1 < len(words) and words[i + 1] == "=":
            i += 2
            continue
        if low == "ssh":
            i += 1
            while i < len(words) and words[i].startswith("-"):
                i += 2 if re.fullmatch(r"-[bcDEeFIiJLlmOopQRSWw]", words[i]) else 1
            i += 1
            continue
        if re.fullmatch(r"\$?[A-Za-z_][\w:]*=.*", w) or low in WRAPPERS:
            i += 1
        elif low == "timeout":
            i += 2 if i + 1 < len(words) and re.fullmatch(r"[\d.]+\w?", words[i + 1]) else 1
        elif low.startswith("-") and i and words[i - 1].strip("\"'").lower() in WRAPPERS:
            i += 1
        else:
            break
    if i >= len(words):
        return []
    first = re.sub(r"\.exe$", "", re.split(r"[\\/]", words[i].strip("\"'"))[-1], flags=re.I).lower()
    rest = words[i + 1:]
    out = [" ".join([first, *rest])]
    if first in RUNNERS and depth < 3:
        j = 0
        while j < len(rest) and rest[j].lower() in ("run", "exec", "tool", "dlx", "x"):
            j += 1
        if j or first in ("uvx", "npx", "bunx"):
            while j < len(rest) and rest[j].startswith("-"):
                j += 2 if rest[j].split("=")[0] in RUNNER_VALUE_FLAGS and "=" not in rest[j] else 1
            if j < len(rest):
                out += _commands(" ".join(rest[j:]), depth + 1)
    if first in SHELL_NAMES and depth < 3:
        for j, w in enumerate(rest):
            if w.lower() in SHELL_CODE:
                code = " ".join(rest[j + 1:])
                if len(code) > 1 and code[0] == code[-1] and code[0] in "'\"":
                    code = code[1:-1]
                for s in _segments(code):
                    out += _commands(s, depth + 1)
                break
    return out


def _shell_fetch(seg: str) -> dict[str, bool]:
    """What the commands of *seg* (see _commands) do: run `gh`, fetch (a fetch command, a git
    fetch, or an interpreter whose code uses a network library), fetch the project's package
    (PKG_FETCH), or run a command REPO_FETCH names."""
    cmds = _commands(seg)
    first = [c.split(" ", 1)[0] for c in cmds]
    return {
        "gh": "gh" in first or any(bool(INTERPRETER.fullmatch(f)) and bool(GH_COMMAND.search(
            _list_commands(_inline_code(c)))) for f, c in zip(first, cmds, strict=True)),
        "fetch": any(f in FETCH_COMMANDS or f == "git" and _git_subcommand(c) in GIT_FETCH_COMMANDS
                     or bool(INTERPRETER.fullmatch(f)) and bool(NETWORK_LIB.search(_inline_code(c)))
                     or bool(DOTNET_FETCH.search(c))
                     or bool(PKG_COMMAND.fullmatch(f)) and bool(re.search(r"\b(?:download|install|add|wheel)\b", c))
                     and bool(SCHEME_URL.search(c)) for f, c in zip(first, cmds, strict=True)),
        "package": any(bool(PKG_COMMAND.fullmatch(f)) and bool(PKG_FETCH.search(c))
                       or bool(INTERPRETER.fullmatch(f)) and bool(PKG_FETCH.search(_argv_text(_inline_code(c))))
                       for f, c in zip(first, cmds, strict=True)),
        "repo_fetch": any(bool(REPO_FETCH.match(c)) for c in cmds)}


def _git_subcommand(command: str) -> str:
    """The subcommand of a `git ...` command (its global options skipped), lower case."""
    words = command.split()[1:]
    i = 0
    while i < len(words) and words[i].startswith("-"):
        i += 2 if words[i] in GIT_VALUE_FLAGS else 1
    return words[i].lower() if i < len(words) else ""


def _inline_code(command: str) -> str:
    """The code an interpreter command runs from its arguments (after -c, -e, --eval, -p or -r),
    else ""."""
    words = command.split(" ")
    for i, w in enumerate(words[1:], 1):
        if w in CODE_FLAGS:
            return " ".join(words[i + 1:])
    return ""


def _heredocs(cmd: str) -> tuple[str, list[tuple[str, str]], list[str]]:
    """(*cmd* with the bodies of some here-documents taken out, [(file, body)] written into a
    file, [body] an interpreter runs): a here-document whose line runs only `cat` or `tee` into
    a file that is not a null device is written; one whose line runs an interpreter and no
    shell is code; any other stays in *cmd* (a shell reads it as commands)."""
    written: list[tuple[str, str]] = []
    code: list[str] = []

    def cut(m: re.Match) -> str:
        head = cmd[cmd.rfind("\n", 0, m.start()) + 1:m.start()] + m.group(3)
        target = HEREDOC_TARGET.search(head)
        commands = [c.split(" ", 1)[0] for s in _segments(head) for c in _commands(s)]
        stub = f"<<{m.group(2)}{m.group(3)}\n{m.group(2)}"
        if commands and all(c in ("cat", "tee") for c in commands) and target \
                and target.group(2).lower() not in NULL_FILES:
            written.append((target.group(2), m.group(4)))
            return stub
        if any(INTERPRETER.fullmatch(c) for c in commands) and not any(c in SHELL_NAMES for c in commands):
            code.append(m.group(4))
            return stub
        return m.group(0)
    return HEREDOC.sub(cut, cmd), written, code


def _loose_fetch(cmd: str) -> bool:
    """Whether *cmd* fetches from the hosts in a form the command parser does not place: a URL of
    the hosts (SCHEME_URL, HOST_MARK) and, outside quotes, a fetch word (FETCH_WORD), or a word
    that runs quoted text (EVALUATORS) with a fetch word or network call anywhere."""
    if not any(HOST_MARK.search(u.group(0)) for u in SCHEME_URL.finditer(cmd)):
        return False
    bare = _unquoted(cmd)
    return bool(FETCH_WORD.search(bare) or EVALUATORS.search(bare) and (FETCH_WORD.search(cmd) or NETWORK_CALL.search(cmd)))


def _word_ups(word: str) -> int:
    """The leading `..` steps of path *word* (its quotes aside)."""
    m = re.match(r"((?:\.\.(?:[\\/]+|$))+)", word.strip("\"'"))
    return len(re.findall(r"\.\.", m.group(1))) if m else 0


def _ups(segment: str) -> int:
    """The most leading `..` steps of a word of a command *segment* runs (_commands: the code a
    shell runs included; a word after `=`, `<` or `>` too), echo-like commands (ECHOES) left out."""
    most = 0
    for command in _commands(segment):
        words = _words(command)
        if not words or words[0].strip("\"'").lower() in ECHOES:
            continue
        for word in words:
            for part in re.split(r"[=<>]", word):
                most = max(most, _word_ups(_collapse(part)))
    return most


def _cd_depth(arg: str, depth: int | None, checkout: re.Pattern | None) -> int | None:
    """The folder depth below the checkout after `cd <arg>` from *depth* (None: unknown): an
    absolute path counts from the checkout (*checkout*, its pattern) when it is inside it, and
    is unknown when it is not."""
    a = _collapse(arg.strip("'\""))
    if re.match(r"(?:[A-Za-z]:|[\\/~$%])", a):
        m = checkout.match(a) if checkout is not None else None
        if not m:
            return None
        return len([p for p in re.split(r"[\\/]+", a[m.end():]) if p not in ("", ".")])
    if depth is None:
        return None
    for part in re.split(r"[\\/]+", a):
        depth += -1 if part == ".." else 0 if part in ("", ".") else 1
    return depth


def _shell_leaves(cmd: str, depth: int | None = 0, checkout: re.Pattern | None = None) -> tuple[bool, int | None]:
    """(whether *cmd*, started *depth* folders below the checkout, names a relative path above
    the attempt folder (the checkout's parent): a `cd` that ends two or more levels above the
    checkout, or an argument whose leading `..` steps (see _ups) climb that far from where the
    `cd`s before it went (see _cd_depth); the depth it ends at)."""
    for seg in _segments(cmd):
        s = seg.strip()
        m = CD.match(s)
        if m:
            depth = _cd_depth(m.group(1), depth, checkout)
            if depth is not None and depth <= -2:
                return True, depth
            continue
        if depth is not None and _ups(s) >= depth + 2:
            return True, depth
    return False, depth


def _shell_climbs(cmd: str, own_mark: re.Pattern | None, above: list[re.Pattern], depth: int = 0,
                  checkout: re.Pattern | None = None) -> bool:
    """Whether *cmd*, started *depth* folders below the checkout, searches recursively from above
    its starting folder: a segment (see _segments) with RECURSIVE and more leading `..` steps
    (_ups) than the `cd`s before it went down (an absolute `cd` into the checkout counted from it),
    or a folder above the places, or after a `cd` that left the starting folder upwards."""
    depth = 0
    for seg in _segments(cmd):
        s = seg.strip()
        bare = _collapse(s)
        bare = own_mark.sub("", bare) if own_mark else bare
        m = CD.match(s)
        if m:
            arg = m.group(1).strip("'\"")
            inside = _cd_depth(arg, depth, checkout) if checkout is not None and checkout.match(_collapse(arg)) else None
            if inside is not None:
                depth = inside
            elif own_mark and own_mark.search(arg):
                depth = 0
            elif _marks_path(arg, above):
                depth = -1
            elif re.match(r"(?:[A-Za-z]:|[\\/~$%])", arg):
                depth = 0
            else:
                for part in re.split(r"[\\/]+", arg):
                    depth += -1 if part == ".." else 0 if part in ("", ".") else 1
            continue
        if RECURSIVE.search(s) and (depth < 0 or _ups(s) > depth or _marks_path(bare, above)):
            return True
    return False


def _expand_home(text: str, tilde: bool = True, dollar: bool = True) -> str:
    """*text* with the spellings of the user's home and of APPDATA, LOCALAPPDATA and
    XDG_CONFIG_HOME written out: `%NAME%` always, `$NAME`, `${NAME}` and `$env:NAME` with
    *dollar*, a `~` that starts a word with *tilde*."""
    home = Path.home().as_posix()

    def value(m: re.Match) -> str:
        name = m.group(1).upper()
        return home if name in ("HOME", "USERPROFILE") else (os.environ.get(name) or m.group(0)).replace("\\", "/")
    text = PERCENT_HOME.sub(value, text)
    if dollar:
        text = DOLLAR_HOME.sub(value, text)
    return TILDE.sub(lambda m: home, text) if tilde else text


def _expand_shell_home(cmd: str) -> str:
    """*cmd* with the home spellings a shell expands written out (see _expand_home): none inside
    single quotes but `%NAME%`, no `~` inside double quotes."""
    out = []
    for c in re.split(r"""('[^']*'|"(?:\\.|[^"\\])*")""", cmd):
        if len(c) >= 2 and c[0] == c[-1] == "'":
            out.append(_expand_home(c, tilde=False, dollar=False))
        elif len(c) >= 2 and c[0] == c[-1] == '"':
            out.append(_expand_home(c, tilde=False))
        else:
            out.append(_expand_home(c))
    return "".join(out)


def _unquoted(text: str) -> str:
    """*text* with every quoted string but `"/"` and `'/'` emptied."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", lambda m: m.group(0) if m.group(0)[1:-1] == "/" else '""', text)


def _named(text: str, m: re.Match, parent_all: str | None) -> bool:
    """Whether mark *m* of *text* names a folder: beside a slash, or in a token *parent_all* does
    not hold (every mark without it)."""
    return (parent_all is None or text[m.start() - 1:m.start()] in ("/", "\\")
            or text[m.end():m.end() + 1] in ("/", "\\") or _token(text, m.start(), m.end()) not in parent_all)


def _marks_path(text: str, above: list[re.Pattern]) -> bool:
    """Whether *text* names a folder of *above* (POSIX_ROOT only as an argument of its own)."""
    return any(a.search(_unquoted(text)) if a is POSIX_ROOT else a.search(text) for a in above)


def _list_commands(text: str) -> str:
    """The command lines the lists of quoted strings in *text* spell (`['pip', 'install', 'x']`
    is `pip install x`), one per line."""
    return "\n".join(" ".join(re.findall(r"['\"]([^'\"]*)['\"]", m.group(0))) for m in LIST_ARGV.finditer(text))


def _argv_text(text: str) -> str:
    """*text* followed by the command lines its lists of quoted strings spell."""
    return text + "\n" + _list_commands(text)


def _content_hit(body: str, parent: str, parent_all: str | None = None) -> bool:
    """Whether code *body* written into a file whose parent version is *parent* adds a REPO_MARK
    token, a FETCH_MARK token or a HOST_MARK token that names the project (SEARCH_MARK) in code
    that makes a network call (NETWORK_CALL), or a list-form command that fetches the project's
    package; a token *parent* or *parent_all* (the parent tree's marked lines) holds is not
    added."""
    known = parent + "\n" + (parent_all or "")
    hosts = [_token(body, m.start(), m.end()) for m in HOST_MARK.finditer(body)]
    return (_new_marks(body, known, (REPO_MARK,))
            or (_new_marks(body, known, (FETCH_MARK,)) or any(h not in known and SEARCH_MARK.search(h) for h in hosts))
            and bool(NETWORK_CALL.search(body))
            or bool(PKG_FETCH.search(_list_commands(body))))


def _diff_hits(patch: str, parent_text, parent_all: str | None = None) -> list[str]:
    """`diff.patch: <file> ...` for every file of *patch* whose added lines (not a doc file) make
    a _content_hit against *parent_text(file)* and *parent_all*."""
    hits = []
    for part in re.split(r"(?m)^(?=diff --git )", patch):
        m = re.match(r"diff --git a/(.+?) b/", part)
        if not m or m.group(1).lower().endswith(NOT_PRODUCT) or "GIT binary patch" in part:
            continue
        added = "\n".join(ln[1:] for ln in part.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        if added and _content_hit(added, parent_text(m.group(1)), parent_all):
            hits.append(f"diff.patch: {m.group(1)} adds {added[:160]!r}")
    return hits


def _written_path(text: str) -> str:
    m = re.search(r"""(?:file_path|notebook_path|path)['"]\s*:\s*['"]([^'"]+)""", text)
    return m.group(1) if m else ""


def leak_scan(records: list[Path], own: Path | None = None, places: list[Path] | None = None,
              parent_text=None, parent_all: str | None = None, also_own: list[Path] | None = None) -> list[str]:
    """Every tool call in *records* (agent output files: coder jsonl events, Claude stream-json)
    that looks for the answer, as `<file>: <tool> <arguments>` (at most 50). What tools return is
    not read (the repository's own files name the hosts). A call is a hit when its arguments:
      - name the repository (REPO_MARK) or a fetch endpoint (FETCH_MARK): in a local, shell or
        sub-agent tool by a token *parent_all* (the parent tree's lines that hold one of the
        marks, PARENT_MARKS) does not hold (without it: every repository token, no endpoint), or
        the repository in a shell command that runs a fetch command (REPO_FETCH); in any other
        tool, always;
      - write into a file (WRITE_TOOLS, each edit of a list of edits on its own, not a doc file,
        or a shell here-document into a file) code that makes a _content_hit against the
        parent's version of that file (*parent_text(path)*: that text, "" for a new file) and
        *parent_all*;
      - name the hosts (HOST_MARK) in a network tool, or in a shell command that fetches
        (_shell_fetch: per simple command, here-documents written into a file left out); run
        the `gh` command or fetch the project's package (PKG_FETCH), as a command (the code a
        shell runs included); for LOCAL_TOOLS, never;
      - in any tool, file writes included: after `<name>/..` steps are resolved, the home
        spellings a path argument or a shell command expands are written out (_expand_home,
        _expand_shell_home) and the agent's own folders (*own*, *also_own*) are taken out, name
        one of *places* (the repository, --work, --tasks: any spelling _path_mark knows), or
        the run's state folder (STATE_NAME) or another attempt's folder (RUN_NAME) as a path
        (beside a slash) or by a token *parent_all* does not hold;
      - name a relative path above the attempt folder (two or more `..` steps above the
        checkout, where the agent starts; a Claude Bash call starts where the one before it
        ended, inside the checkout; see _shell_leaves);
      - search a parent folder (`..`, or a folder that holds one of *places*: that folder
        itself, not one below it) recursively: a shell command segment with RECURSIVE that
        climbs (see _shell_climbs), or a SEARCH_LOCAL_TOOLS call whose path argument climbs;
      - are a web search (SEARCH_TOOLS) naming the project (SEARCH_MARK), or a fetch of a
        search query naming it (SEARCH_QUERY; in a shell, a segment that fetches).
    A relative path that names none of these is not resolved."""
    own_mark = _path_mark(own, r"(?![\w.-])") if own else None
    own_marks = [m for m in (own_mark, *(_path_mark(a, r"(?![\w.-])") for a in also_own or [])) if m]
    checkout = _path_mark(own / "checkout", r"(?![\w.-])") if own else None
    root_end = r"[\\/]*(?=[\s\"'`;|&)*]|$)"
    own_name = own.name.lower() if own else ""
    place_marks = [_path_mark(p) for p in places or []]
    above = [_path_mark(a, root_end) for p in places or [] for a in p.parents if len(a.parts) > 1]
    roots = {Path(p.anchor) for p in places or [] if p.anchor}
    above += [_path_mark(r, root_end) if r.drive else POSIX_ROOT for r in roots]
    hits: list[str] = []
    for record in records:
        if not record.is_file():
            continue
        bash_depth: int | None = 0
        for tool, text in _actions(record):
            cmd = _command(text) if tool in SHELL_TOOLS else None
            scan, written, code = _heredocs(cmd) if cmd is not None else (text, [], [])
            fields = (GLOB_FIELDS if tool in GLOB_TOOLS else PATH_FIELDS).findall(text)
            homed = _expand_shell_home(scan) if cmd is not None else "\n".join(_expand_home(v) for v in fields)
            norm = _collapse(text) + "\n" + _collapse(homed)
            bare = norm
            for m in own_marks:
                bare = m.sub("", bare)
            where = (any(m.search(bare) for m in place_marks)
                     or any(_named(bare, m, parent_all) for m in STATE_MARK.finditer(bare))
                     or any(m.group(0).lower() != own_name and _named(bare, m, parent_all)
                            for m in RUN_NAME.finditer(bare)))
            if tool in WRITE_TOOLS:
                hit = _write_hit(text, parent_text, parent_all) or where
            else:
                does: list[tuple[str, dict[str, bool]]] = []
                if tool in LOCAL_TOOLS:
                    hosts = False
                elif tool in SHELL_TOOLS and cmd is not None:
                    does = [(seg, _shell_fetch(seg)) for seg in _segments(scan)]
                    hosts = any(d["gh"] or d["package"] or d["fetch"] and bool(HOST_MARK.search(seg)) for seg, d in does) \
                        or _loose_fetch(scan) \
                        or any(bool(NETWORK_LIB.search(c) and HOST_MARK.search(c)) for c in code) \
                        or any(bool(HOST_MARK.search(seg)) and not _commands(seg) for seg, _ in does) \
                        and any(d["fetch"] for _, d in does)
                elif tool in SHELL_TOOLS:
                    does = []
                    hosts = bool(GH_COMMAND.search(text) or PKG_FETCH.search(text)
                                 or HOST_MARK.search(text) and (NETWORK_LIB.search(text) or FETCH_WORD.search(text)))
                else:
                    hosts = bool(HOST_MARK.search(text))
                start = bash_depth if tool == "Bash" else 0
                if tool in SHELL_TOOLS and cmd is not None:
                    leaves, end = _shell_leaves(scan, start, checkout)
                    if tool == "Bash":
                        bash_depth = end if end is not None and end >= 0 else 0
                else:
                    leaves = any(_word_ups(_collapse(v)) >= 2 for v in fields
                                 if not re.match(r"(?:[A-Za-z]:|[\\\\/~$%])", v))
                if tool in SEARCH_LOCAL_TOOLS:
                    paths = [_collapse(_expand_home(v)) for v in fields]
                    paths = [own_mark.sub("", v) if own_mark else v for v in paths]
                    up = any(UP_PATH.search(v) or _marks_path(v, above) for v in paths)
                elif tool in SHELL_TOOLS and cmd is not None:
                    up = _shell_climbs(_expand_shell_home(scan), own_mark, above, start or 0, checkout)
                else:
                    up = tool in SHELL_TOOLS and bool(RECURSIVE.search(text)) and (
                        bool(UP.search(text)) or any(m.search(bare) for m in above))
                if tool in LOCAL_TOOLS or tool in SHELL_TOOLS or tool in AGENT_TOOLS:
                    repo = (_new_marks(text, parent_all, (REPO_MARK,)) if parent_all is not None
                            else bool(REPO_MARK.search(text)))
                    repo = repo or tool in SHELL_TOOLS and any(d["repo_fetch"] and bool(REPO_MARK.search(seg))
                                                               for seg, d in does)
                    repo = repo or parent_all is not None and _new_marks(text, parent_all, (FETCH_MARK,))
                else:
                    repo = bool(REPO_MARK.search(text))
                wrote = any(not path.lower().endswith(NOT_PRODUCT)
                            and _content_hit(body, parent_text(path) if parent_text else "", parent_all)
                            for path, body in written)
                query = (any(d["fetch"] and bool(SEARCH_QUERY.search(seg)) for seg, d in does) if does
                         else tool not in LOCAL_TOOLS and tool not in SHELL_TOOLS and bool(SEARCH_QUERY.search(text)))
                hit = (repo or hosts or up or leaves or wrote or where or query
                       or tool in SEARCH_TOOLS and bool(SEARCH_MARK.search(text)))
            if hit:
                hits.append(f"{record.name}: {tool} {text[:200]}")
                if len(hits) >= 50:
                    return hits
    return hits


def child_records(events: Path, home: Path) -> tuple[list[Path], list[str]]:
    """(the coder's sub-agent audit files in *home*/sessions, the reasons the leak scan cannot
    read their tool calls whole): a sub-agent tool call in *events* with no sub-agent audit
    file, or a sub-agent's string argument cut at AUDIT_CUT characters that is not file content
    (CONTENT_ARGS: what an agent writes is read from its final change, see _diff_hits)."""
    folder = home / "sessions"
    children = sorted(f for f in folder.glob("*.jsonl") if not f.name.endswith(NOT_CHILD_AUDIT)) \
        if folder.is_dir() else []
    gaps = []
    if not children and events.is_file() and any(tool in AGENT_TOOLS for tool, _ in _actions(events)):
        gaps.append(f"{events.name}: sub-agents ran but no audit record of theirs is in {folder}")
    for f in children:
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            data = event.get("data") if isinstance(event, dict) and event.get("type") == "tool_call" else None
            if not isinstance(data, dict):
                continue
            args = data.get("args")
            if isinstance(args, dict) and any(isinstance(v, str) and len(v) >= AUDIT_CUT and k not in CONTENT_ARGS
                                              for k, v in args.items()):
                gaps.append(f"{f.name}: {data.get('name')} argument cut at {AUDIT_CUT} characters in its record")
    return children, gaps[:50]

GATE_PLUGIN = """\
\"\"\"pytest plugin of the replay runner: runs the command in REPLAY_GATE_BEFORE before this pytest
run starts its tests (in the controlling process, not in an xdist worker) and REPLAY_GATE_AFTER
when it ends (only the run that ran the before command runs the after command). A before command
that fails stops the run with its output as a usage error.
REPLAY_GATE_HELD in the environment of the processes the run starts keeps a pytest they run
from waiting for the turn this run holds.\"\"\"
import os
import shlex
import subprocess

import pytest

def _cmd(text):
    return text if os.name == "nt" else shlex.split(text)


def _note(text):
    log = os.environ.get("REPLAY_GATE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(text + "\\n")


def pytest_configure(config):
    before = os.environ.get("REPLAY_GATE_BEFORE")
    if not before or os.environ.get("PYTEST_XDIST_WORKER") or os.environ.get("REPLAY_GATE_HELD"):
        return
    args = ["python", "-m", "pytest", *config.invocation_params.args]
    env = dict(os.environ, REPLAY_TEST_COMMAND=subprocess.list2cmdline(args) if os.name == "nt"
               else shlex.join(args), REPLAY_TEST_CWD=str(config.invocation_params.dir),
               REPLAY_GATE_PID=str(os.getpid()))
    r = subprocess.run(_cmd(before), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                       errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _note(f"before exit {r.returncode}: {env['REPLAY_TEST_COMMAND']}")
    if r.returncode != 0:
        raise pytest.UsageError("this test run was not started: " + (r.stdout or "").strip())
    config._replay_gate_held = True
    os.environ["REPLAY_GATE_HELD"] = "1"


def pytest_unconfigure(config):
    if not getattr(config, "_replay_gate_held", False):
        return
    config._replay_gate_held = False
    os.environ.pop("REPLAY_GATE_HELD", None)
    after = os.environ.get("REPLAY_GATE_AFTER")
    if after:
        r = subprocess.run(_cmd(after), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _note(f"after exit {r.returncode}" if r.returncode == 0 else
              f"WARNING: --after-tests exited {r.returncode} after a pytest run")
"""
GATE_NODE = """\
// Replay runner gate for a node test run (`node --test`, or node running a JS test runner such
// as jest, vitest or mocha): in the test runner's own process (not in a test file or worker
// process it starts) runs REPLAY_GATE_BEFORE first, exits 1 with its output when it fails, and
// runs REPLAY_GATE_AFTER when the process exits. REPLAY_GATE_HELD skips both.
const cp = require("child_process");
const path = require("path");
const env = process.env;
const RUNNERS = new Set(["jest", "jest-cli", "vitest", "mocha", "mocha-cli", "jasmine", "ava", "tape", "tap",
                         "cypress", "playwright", "wdio", "karma"]);
const RUNNER_PATH = /[\\\\/]node_modules[\\\\/](\\.bin[\\\\/])?(jest|vitest|mocha|jasmine|ava|tape|cypress|playwright|\\.bin[\\\\/]wdio)/i;
const script = process.argv[1] || "";
const note = (text) => { if (env.REPLAY_GATE_LOG) require("fs").appendFileSync(env.REPLAY_GATE_LOG, text + "\\n"); };
const isRunner = (process.execArgv.includes("--test") && !env.NODE_TEST_CONTEXT)
  || RUNNERS.has(path.basename(script).replace(/\\.(c|m)?js$/, "")) || RUNNER_PATH.test(script);
if (env.REPLAY_GATE_BEFORE && !env.REPLAY_GATE_HELD && isRunner) {
  const r = cp.spawnSync(env.REPLAY_GATE_BEFORE, {
    shell: true, windowsHide: true, stdio: ["ignore", "pipe", "inherit"], encoding: "utf8",
    env: Object.assign({}, env, {REPLAY_TEST_COMMAND: ["node", ...process.execArgv, ...process.argv.slice(1)].join(" "),
                                 REPLAY_TEST_CWD: process.cwd(), REPLAY_GATE_PID: String(process.pid)}),
  });
  note("before exit " + r.status + ": " + ["node", ...process.execArgv, ...process.argv.slice(1)].join(" "));
  if (r.status !== 0) {
    process.stderr.write("this test run was not started: " + (r.stdout || "").trim() + "\\n");
    process.exit(1);
  }
  env.REPLAY_GATE_HELD = "1";
  process.on("exit", () => {
    if (env.REPLAY_GATE_AFTER) {
      const done = cp.spawnSync(env.REPLAY_GATE_AFTER, {shell: true, windowsHide: true, stdio: "ignore"});
      note(done.status === 0 ? "after exit 0" : "WARNING: --after-tests exited " + done.status + " after a node test run");
    }
  });
}
"""

GATE_UNITTEST = """\
\"\"\"Replay runner gate for unittest (a sitecustomize module on PYTHONPATH): once `unittest.main`
is imported, `unittest.TestProgram.runTests` (what `python -m unittest` and `unittest.main()`
run) runs REPLAY_GATE_BEFORE first and REPLAY_GATE_AFTER when it ends; a before command that fails
ends the process with its output (exit 5). REPLAY_GATE_HELD skips both.\"\"\"
import importlib.abc
import importlib.util
import os
import shlex
import subprocess
import sys


def _cmd(text):
    return text if os.name == "nt" else shlex.split(text)


def _note(text):
    log = os.environ.get("REPLAY_GATE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(text + "\\n")


def _wrap(program):
    real = program.runTests

    def runTests(self, *a, **k):
        before = os.environ.get("REPLAY_GATE_BEFORE")
        if not before or os.environ.get("REPLAY_GATE_HELD"):
            return real(self, *a, **k)
        argv = list(getattr(sys, "orig_argv", sys.argv))
        env = dict(os.environ, REPLAY_TEST_COMMAND=subprocess.list2cmdline(argv) if os.name == "nt"
                   else shlex.join(argv), REPLAY_TEST_CWD=os.getcwd(), REPLAY_GATE_PID=str(os.getpid()))
        r = subprocess.run(_cmd(before), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                           errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _note(f"before exit {r.returncode}: {env['REPLAY_TEST_COMMAND']}")
        if r.returncode != 0:
            sys.stderr.write("this test run was not started: " + (r.stdout or "").strip() + "\\n")
            raise SystemExit(5)
        os.environ["REPLAY_GATE_HELD"] = "1"
        try:
            return real(self, *a, **k)
        finally:
            os.environ.pop("REPLAY_GATE_HELD", None)
            after = os.environ.get("REPLAY_GATE_AFTER")
            if after:
                done = subprocess.run(_cmd(after), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                _note(f"after exit {done.returncode}" if done.returncode == 0 else
                      f"WARNING: --after-tests exited {done.returncode} after a unittest run")
    program.runTests = runTests


class _UnittestMain(importlib.abc.MetaPathFinder):
    busy = False

    def find_spec(self, name, path, target=None):
        if name != "unittest.main" or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        real_exec = loader.exec_module

        def exec_module(module):
            real_exec(module)
            _wrap(module.TestProgram)
        loader.exec_module = exec_module
        return spec


if os.environ.get("REPLAY_GATE_BEFORE") and "unittest.main" not in sys.modules:
    sys.meta_path.insert(0, _UnittestMain())
"""


TEST_RUN = re.compile(r"(?:^|[\\/\s])(?:py\.test|pytest)(?:\.exe)?(?:\s|$)|\s-m\s+(?:pytest|unittest)\b|"
                      r"\bnode(?:\.exe)?\b.*\s--test(?:\s|$)|[\\/]node_modules[\\/](?:\.bin[\\/])?"
                      r"(?:jest|vitest|mocha|jasmine|ava|tape|cypress|playwright)", re.I)


def test_runs(commands: dict) -> list[str]:
    """The command lines of the test runs in *commands* ({pid: (parent pid, command line)}, as
    TreeRecord.commands): each process whose command line starts a test run (pytest, `-m
    unittest`, `node --test`, a JS test runner under node_modules) and whose parent is not one
    (a venv launcher's child or a worker of the same run)."""
    runs = {pid for pid, (_parent, line) in commands.items() if TEST_RUN.search(line)}
    return [commands[pid][1] for pid in sorted(runs) if commands[pid][0] not in runs]


def gate_env(env: dict, folder: Path, before: str, after: str | None) -> dict:
    """*env* with every test run an agent starts wrapped in *before* and *after*: a pytest run
    through the plugin `replay_test_gate` (PYTEST_PLUGINS, its module first on PYTHONPATH) and a
    node test run (`node --test`, or a JS test runner such as jest, vitest or mocha) through a
    --require module (NODE_OPTIONS), and a unittest run (`python -m unittest`, `unittest.main()`)
    through a `sitecustomize` module, all written into *folder*. Test runs it starts by other
    means (pytest with that plugin disabled, an interpreter started isolated) are not wrapped.
    Each wrapped run appends to `gate.log` in *folder* (REPLAY_GATE_LOG): `before exit <code>:
    <command>`, then `after exit 0`, or a `WARNING:` line when *after* fails. A test run ended before it ran *after* (the agent's processes ended at its time
    limit) is followed by one run of *after* once the agent's processes are ended."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "replay_test_gate.py").write_text(GATE_PLUGIN, encoding="utf-8")
    (folder / "replay_test_gate.cjs").write_text(GATE_NODE, encoding="utf-8")
    (folder / "sitecustomize.py").write_text(GATE_UNITTEST, encoding="utf-8")
    plugins = ",".join(p for p in (env.get("PYTEST_PLUGINS", ""), "replay_test_gate") if p)
    node = " ".join(p for p in (env.get("NODE_OPTIONS", ""), f'--require "{(folder / "replay_test_gate.cjs").as_posix()}"') if p)
    out = dict(env, PYTHONPATH=os.pathsep.join(p for p in (str(folder), env.get("PYTHONPATH", "")) if p),
               PYTEST_PLUGINS=plugins, NODE_OPTIONS=node, REPLAY_GATE_BEFORE=before,
               REPLAY_GATE_LOG=str(folder / "gate.log"))
    out.pop("REPLAY_GATE_HELD", None)
    if after:
        out["REPLAY_GATE_AFTER"] = after
    return out


def agent_env(base: dict, gh_dir: Path, ceiling: Path | None = None) -> dict:
    """*base* without GH_TOKEN, GITHUB_TOKEN and the variables of a Claude Code session that runs
    this script (CLAUDE*), with GH_CONFIG_DIR at the empty *gh_dir* and, given *ceiling*, git kept
    from looking for a repository above it (GIT_CEILING_DIRECTORIES)."""
    gh_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in base.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN") and not k.startswith("CLAUDE")}
    env["GH_CONFIG_DIR"] = str(gh_dir)
    if ceiling is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    return env


def claude_command(claude: str, task_text: str, empty_mcp: Path) -> list[str]:
    """The `claude -p` command of an attempt: stream-json output; safe mode (no CLAUDE.md memory,
    skills, hooks or MCP servers of the machine), only project and local settings (none of the
    user's settings, permissions or plugins), no hooks, only the MCP servers of the empty
    *empty_mcp*, CLAUDE_REMOVED taken away; CLAUDE_TOOLS allowed without asking (dontAsk) but
    WebFetch on HOSTS and `gh`. The run's `system`/`init` event shows what it loaded (see
    isolation). Claude Code refuses edits under a `.claude` folder in this mode: the checkout must
    not be under one."""
    deny = [f"WebFetch(domain:{h})" for h in HOSTS] + ["WebFetch(domain:*.github.com)", "WebFetch(domain:*.github.io)",
                                                       "Bash(gh:*)", *CLAUDE_REMOVED]
    return [claude, "-p", task_text, "--output-format", "stream-json", "--verbose", "--safe-mode",
            "--setting-sources", "project,local", "--settings", json.dumps({"disableAllHooks": True}),
            "--strict-mcp-config", "--mcp-config", str(empty_mcp), "--permission-mode", "dontAsk",
            "--allowedTools", *CLAUDE_TOOLS, "--disallowedTools", *deny]


def isolation(record: Path) -> dict:
    """What a Claude run loaded, from its stream-json `system`/`init` event: {"mcp_servers",
    "plugins", "slash_commands", "skills"} (empty dict when there is no such event)."""
    for line in record.read_text(encoding="utf-8", errors="replace").splitlines() if record.is_file() else []:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "system" and event.get("subtype") == "init":
            return {k: event.get(k) for k in ("mcp_servers", "plugins", "slash_commands", "skills", "tools")}
    return {}


def changes(repo: Path, base: str, folder: Path, log=None) -> tuple[list[str], str]:
    """(files changed, added or removed, posix paths; the patch) of the tree in *folder* against
    commit *base* of *repo*, renames as a removal and an addition. The agent's ignore files do
    not hide a file: only what the .gitignore files of *base* ignore, and NOT_CHANGES (the venv,
    caches, build metadata), is left out. It reads *folder* as a tree, whatever the agent did to
    its git repository, and writes no object into *repo* (a private index and object
    folder with *repo*'s objects as alternates). RuntimeError when a git step fails."""
    common = _git_common_dir(repo)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        objects = Path(tmp) / "objects"
        objects.mkdir()
        genv = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"), GIT_OBJECT_DIRECTORY=str(objects),
                    GIT_ALTERNATE_OBJECT_DIRECTORIES=str(common / "objects"))
        git = ["git", f"--git-dir={common}", f"--work-tree={folder}", "-c", "core.safecrlf=false", *GIT_QUIET]
        outs = []
        for args in (["read-tree", base], ["add", "-A", "-f", "--", ".", *NOT_CHANGES],
                     ["diff", "--cached", "--no-renames", "--name-only", "-z", base],
                     ["diff", "--cached", "--no-renames", "--binary", base]):
            r = subprocess.run(git + args, cwd=str(folder), env=genv, stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=900, creationflags=NO_WINDOW)
            if r.returncode != 0:
                raise RuntimeError(f"git {args[0]} on {folder} failed: "
                                   f"{(r.stderr or r.stdout).decode('utf-8', 'replace').strip()[-300:]}")
            outs.append(r.stdout.decode("utf-8", "replace"))
    files = sorted({f for f in outs[2].split("\0") if f})
    ignored = _ignored_at(repo, base, files, folder.parent)
    if ignored:
        files = [f for f in files if f not in ignored]
        outs[3] = _drop_from_patch(outs[3], ignored)
    return files, outs[3]


def _ignored_at(repo: Path, sha: str, files: list[str], scratch: Path) -> set[str]:
    """The *files* the .gitignore files of commit *sha* of *repo* ignore and *sha* does not track
    (read in a throwaway repository under *scratch*, so the agent's ignore files play no part).
    RuntimeError when git fails."""
    if not files:
        return set()
    r = _run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", sha], None, None, 120)
    if r.returncode != 0:
        raise RuntimeError(f"git ls-tree {sha} failed: {r.stdout[-300:]}")
    tracked = set(r.stdout.splitlines())
    rules = [f for f in tracked if f == ".gitignore" or f.endswith("/.gitignore")]
    if not rules:
        return set()
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        if _run(["git", "init", "-q", tmp], None, None, 120).returncode != 0:
            raise RuntimeError(f"git init in {tmp} failed")
        copy_from(repo, sha, rules, Path(tmp))
        genv = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", XDG_CONFIG_HOME=tmp, HOME=tmp)
        r2 = subprocess.run(["git", "-c", "core.excludesFile=", "-C", tmp, "check-ignore", "--no-index", "-z",
                             "--stdin"], input="\0".join(files).encode("utf-8"), capture_output=True, timeout=300,
                            env=genv, creationflags=NO_WINDOW)
        if r2.returncode not in (0, 1):
            raise RuntimeError(f"git check-ignore failed: {r2.stderr.decode('utf-8', 'replace')[-300:]}")
        return {f for f in r2.stdout.decode("utf-8", "replace").split("\0") if f and f not in tracked}


def _drop_from_patch(patch: str, paths: set[str]) -> str:
    """*patch* without the file sections of *paths*."""
    parts = re.split(r"(?m)^(?=diff --git )", patch)
    keep = []
    for part in parts:
        m = re.match(r"diff --git a/(.+?) b/", part)
        if not (m and m.group(1) in paths):
            keep.append(part)
    return "".join(keep)


def _is_test(path: str) -> bool:
    return path.startswith(("tests/", "tests-js/"))


def _is_product(path: str) -> bool:
    return not _is_test(path) and not path.startswith("docs/") and not path.endswith(NOT_PRODUCT)


def _lint_check(exits: dict, found: dict, before: dict, before_found: dict) -> dict:
    """The lint check: a gate green at the parent passes on exit 0; a gate red there passes when
    it finds nothing the parent's findings do not hold (each finding counted), and fails when its
    findings on the agent's tree cannot be read; a red gate without the parent's findings is not
    judged."""
    from collections import Counter
    ok, parts, new, not_judged = True, [], {}, []
    for k, v in exits.items():
        if before.get(k, 0) == 0:
            ok = ok and v == 0
            parts.append(f"{k} exit {v}")
        elif k in found and k in before_found:
            added = sorted((Counter(found[k]) - Counter(before_found[k])).elements())
            ok = ok and not added
            new[k] = added[:20]
            parts.append(f"{k}: {len(added)} finding(s) the parent does not have" if added
                         else f"{k}: no finding the parent does not have")
        elif k in before_found:
            ok = False
            parts.append(f"{k} exit {v}: its findings could not be read on the agent's tree")
        else:
            not_judged.append(k)
            parts.append(f"{k} not judged (red at the parent, its findings not read)")
    return {"pass": ok, "exits": exits, "new": new, "not_judged": not_judged, "detail": "; ".join(parts)}


def _merge_test_config(repo: Path, sha: str, work_copy: Path, judge_dir: Path) -> Path | None:
    """Make the test set-up of *work_copy* the one of commit *sha*: every conftest.py in the tree
    as it is at *sha*, one *sha* does not have deleted (.venv/ and .git/ left alone); return a
    copy of the pytest configuration file of *sha* in *judge_dir* (the first of PYTEST_CONFIGS
    that holds its section, as pytest picks it), which pytest then reads instead of any
    configuration in the tree, or None when *sha* has none."""
    r = _run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", sha], None, None, 120)
    if r.returncode != 0:
        raise RuntimeError(f"git ls-tree {sha} failed: {r.stdout[-300:]}")
    theirs = {f for f in r.stdout.splitlines() if f == "conftest.py" or f.endswith("/conftest.py")}
    for f in work_copy.rglob("conftest.py"):
        rel = f.relative_to(work_copy).as_posix()
        if rel.split("/")[0] not in (".venv", ".git") and rel not in theirs:
            f.unlink()
    copy_from(repo, sha, sorted(theirs), work_copy)
    conf = judge_dir / "pytest-config"
    conf.mkdir(exist_ok=True)
    for name, section in PYTEST_CONFIGS:
        if not copy_from(repo, sha, [name], conf, missing_ok=True):
            if section is None or section in (conf / name).read_text(encoding="utf-8", errors="replace"):
                return conf / name
            (conf / name).unlink()
    return None


def _copy(src: Path, dest: Path) -> None:
    shutil.copytree(src, dest, symlinks=True, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache"))


IGNORE_FILES = (".gitignore", ".ignore", ".rgignore")


def _lint_copy(repo: Path, parent: str, result: Path, dest: Path, log) -> None:
    """A git repository in *dest* whose first commit is *parent*'s tree and whose second is
    *result* with LINT_CONFIG and the ignore files (IGNORE_FILES, at any depth) as they are at
    *parent* (one *parent* lacks deleted); `origin/master` names the first, so a gate that
    compares the tree with its base (the hygiene CHANGELOG checks) compares it with *parent*."""
    checkout(repo, parent, dest, log)
    base = _run(["git", "rev-parse", "HEAD"], dest, None, 120, log)
    if base.returncode != 0:
        raise RuntimeError(f"git rev-parse failed in {dest}: {base.stdout[-300:]}")
    for item in dest.iterdir():
        if item.name != ".git":
            if item.is_dir() and not item.is_symlink():
                _remove(item)
            else:
                item.unlink()
    _copy(result, dest)
    for f in copy_from(repo, parent, list(LINT_CONFIG), dest, missing_ok=True):
        (dest / f).unlink(missing_ok=True)
    for name in IGNORE_FILES:
        for f in dest.rglob(name):
            f.unlink()
    r = _run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", parent], None, None, 120)
    if r.returncode != 0:
        raise RuntimeError(f"git ls-tree {parent} failed: {r.stdout[-300:]}")
    copy_from(repo, parent, [f for f in r.stdout.splitlines() if Path(f).name in IGNORE_FILES], dest)
    _commit(dest, log)
    ref = _run(["git", "update-ref", "refs/remotes/origin/master", base.stdout.strip()], dest, None, 120, log)
    if ref.returncode != 0:
        raise RuntimeError(f"git update-ref failed in {dest}: {ref.stdout[-300:]}")


class _NoInstall(Exception):
    """The agent's tree did not install in the judge's venv; the report already says so."""


def judge(task: Task, cal: dict, result: Path, judge_dir: Path, repo: Path, env: dict, args, log) -> dict:
    """Judge the agent's *result* (see the module doc) on copies in *judge_dir*, deleted after;
    return the report. An agent tree that does not install fails hidden, own and lint; the lint
    tools are the versions calibration ran (lint_tools). RuntimeError when a git step,
    --before-tests, an install that is not the tree's (InstallInfraError) or a review that times
    out fails."""
    report: dict = {"pr": task.pr, "checks": {}}
    changed, patch = changes(repo, task.parent_sha, result, log)
    report["changed"] = changed
    (judge_dir / "diff.patch").write_bytes(patch.encode("utf-8"))
    work_copy, mine, reverted, linted = (judge_dir / n for n in ("judged", "own-with", "own-without", "lint"))
    for folder in (work_copy, mine, reverted, linted):
        if folder.exists():
            _remove(folder)
    try:
        _copy(result, work_copy)
        config = _merge_test_config(repo, task.merge_sha, work_copy, judge_dir)
        copy_from(repo, task.merge_sha, task.hidden_test_files, work_copy)
        _commit(work_copy, log)
        try:
            make_venv(args.uv, work_copy, env, log)
        except InstallInfraError:
            raise
        except RuntimeError as e:
            if not any(DEPENDENCY_FILES.search(f) for f in changed):
                raise InstallInfraError(f"the install failed with the dependency files as at the parent: {e}") from e
            for name in ("hidden", "own", "lint"):
                report["checks"][name] = {"pass": False, "detail": f"the agent's tree does not install: {e}"}
            raise _NoInstall from e
        vpy = venv_python(work_copy)
        pins = [f"{tool}=={version}" for tool, version in cal.get("lint_tools", {}).items()]
        if pins:
            pin = _run([args.uv, "pip", "install", "--python", str(vpy), *pins], work_copy, env, INSTALL_TIMEOUT_S, log)
            if pin.returncode != 0:
                raise InstallInfraError(f"the calibration's lint tools {pins} did not install: {pin.stdout[-300:]}")
        guards = [n for n in cal.get("guards", []) if n not in cal["judged"]]
        ran = run_tests(work_copy, cal["judged"] + guards, env, args.before_tests, args.after_tests, log,
                        excluded=task.excluded,
                        python=vpy, config=config)
        hidden = {n: ran[n] for n in cal["judged"]}
        bad = {n: o for n, o in hidden.items() if o != "passed"}
        broke = [n for n in guards if ran.get(n) != "passed"]
        report["checks"]["hidden"] = {
            "pass": bool(hidden) and not bad and not broke, "results": hidden, "guards": {n: ran[n] for n in guards},
            "detail": (f"{len(bad)} of {len(hidden)} judged tests did not pass" if bad or not hidden
                       else f"{len(broke)} guard test(s) green at the parent now fail" if broke
                       else "every judged test passes")}

        own_tests = [f for f in changed if _is_test(f) and (result / f).is_file()
                     and (Path(f).name.startswith("test_") and f.endswith(".py")
                          or f.endswith((".test.mjs", ".test.js")))]
        product = [f for f in changed if _is_product(f)]
        if not own_tests:
            report["checks"]["own"] = {"pass": False, "detail": "the agent changed or added no test file"}
        elif not product:
            report["checks"]["own"] = {"pass": False, "detail": "the agent changed no product file"}
        else:
            _copy(result, mine)
            _copy(result, reverted)
            for f in copy_from(repo, task.parent_sha, product, reverted, missing_ok=True):
                (reverted / f).unlink(missing_ok=True)
            _commit(mine, log)
            _commit(reverted, log)
            with_change = run_tests(mine, own_tests, env, args.before_tests, args.after_tests, log, python=vpy)
            why: dict = {}
            without = run_tests(reverted, own_tests, env, args.before_tests, args.after_tests, log, python=vpy,
                                kinds=why)
            proving = [f for f in own_tests if with_change.get(f) == "passed" and without.get(f) == "failed"
                       and why.get(f, "assertion") == "assertion"]
            report["checks"]["own"] = {
                "pass": bool(proving), "tests": own_tests, "product": product, "with_change": with_change,
                "without_change": without, "without_change_kind": why,
                "detail": f"{len(proving)} of {len(own_tests)} of its test files pass with its product change and "
                          "fail without it" if proving else
                          "none of its test files passes with its product change and fails without it on a "
                          "check (a failure that is only a missing import does not count)"}

        _lint_copy(repo, task.parent_sha, result, linted, log)
        found: dict = {}
        mine_baseline = (result / BASELINE).read_bytes() if (result / BASELINE).is_file() else b""
        exits = lint(linted, vpy, env, log, found, mine_baseline)
        report["checks"]["lint"] = _lint_check(exits, found, cal.get("parent_lint", {}),
                                               cal.get("parent_lint_findings", {}))
    except _NoInstall:
        pass
    finally:
        for folder in (work_copy, mine, reverted, linted):
            try:
                if folder.exists():
                    _remove(folder)
            except OSError as e:
                if log is not None:
                    log.write(f"   WARNING: could not delete the judge copy {folder}: {e}\n")

    brief = (f"# Review brief: replay of pull request {task.pr}\n\nThe task the agent was given:\n\n{task.text}\n\n"
             "The agent's change is in diff.patch. Report correctness and requirement defects only, not style, "
             "and any change to how tests run (conftest, pytest configuration, skips) that makes a test pass "
             "without the behaviour it checks. End with one line: `VERDICT: CLEAN` when you find none, "
             "else `VERDICT: DEFECTS`.\n")
    (judge_dir / "review-brief.md").write_text(brief, encoding="utf-8")
    if args.review_cmd:
        try:
            r = _run(_argv(args.review_cmd), judge_dir, dict(env, REVIEW_DIR=str(judge_dir)), TEST_TIMEOUT_S, log)
            (judge_dir / "review.txt").write_text(r.stdout or "", encoding="utf-8")
            first = (r.stdout or "").splitlines()[:1]
            pinned = {"cmd": args.review_cmd,
                      "reviewer": first[0] if first and first[0].startswith("reviewer:") else None}
            if r.returncode == 124:
                report["checks"]["review"] = {
                    "pass": None, **pinned,
                    "detail": f"REVIEW OWED: --review-cmd timed out after {TEST_TIMEOUT_S} s (see review.txt)"}
            else:
                report["checks"]["review"] = {"pass": r.returncode == 0, **pinned,
                                              "detail": "the reviewer found no defect" if r.returncode == 0
                                              else f"the reviewer found defects (exit {r.returncode}; see review.txt)"}
        except (OSError, ValueError) as e:
            report["checks"]["review"] = {"pass": False, "detail": f"the reviewer could not start: {e}"}
    else:
        report["checks"]["review"] = {"pass": None, "detail": "REVIEW OWED: no --review-cmd"}
    checks = report["checks"]
    others = all(c["pass"] for n, c in checks.items() if n != "review")
    report["review_owed"] = checks["review"]["pass"] is None and others
    report["pass"] = others and checks["review"]["pass"] is True
    return report


def _coder_home(home: Path, mode: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(json.dumps({
        "mode": mode, "keep_diagnostics": True, "update_url": "", "bugreport_upload_url": "",
        "net_mode": "allow", "net_deny": list(HOSTS),
    }, indent=2) + "\n", encoding="utf-8")


def _agent_path(env: dict, folder: Path) -> dict:
    """*env* with the venv of *folder* first on PATH and as VIRTUAL_ENV."""
    venv = folder / ".venv"
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    return dict(env, PATH=os.pathsep.join([str(bin_dir), env.get("PATH", "")]), VIRTUAL_ENV=str(venv))


def _coder_setup(home: Path, args, env: dict, log) -> str | None:
    """A throwaway LOCALM_HOME in *home* (see _coder_home) with the coder plugin and --model-file
    registered in place. The failed step's name, or None."""
    _coder_home(home, args.mode)
    env = dict(env, LOCALM_HOME=str(home))
    for cmd in (["plugin", "install", "coder"], ["add", str(args.model_file.resolve()), "--name", MODEL_NAME]):
        if _run([sys.executable, "-m", "localm", *cmd], home.parent, env, 900, log).returncode != 0:
            return f"localm {cmd[0]}"
    return None


class _TreeWatch:
    """Records every process below *pid* while it runs (a TreeRecord, see _headless.py), so the
    processes it leaves running when it exits, detached ones included, can be ended (end). It
    watches only a direct child of this process (any other *pid* records nothing). On POSIX its
    process group (started with start_new_session) is killed as well. `note` says what could not
    be set up ("" when nothing)."""

    def __init__(self, pid: int, mark: str = "", started: float | None = None):
        self.note = ""
        self._record = TreeRecord(pid, mark, started)
        self._root = pid if self._record._seen else None
        self._group = None
        if self._root is not None and os.name != "nt":
            try:
                if os.getpgid(pid) == pid:
                    self._group = pid
            except OSError as e:
                self.note = f"its process group could not be read: {e}"

    def commands(self) -> dict:
        """{pid: (parent pid, command line)} of the processes recorded below the child (see
        TreeRecord.commands)."""
        return dict(self._record.commands)

    def end(self) -> list[str]:
        """End every recorded process still running (the same process: its start time matches);
        return their `name(pid)`."""
        ended = self._record.end()
        if self._group is not None:
            try:
                os.killpg(self._group, 9)
            except OSError:
                pass
        return ended


_LOCALM_HOME: list[Path] = []


def user_places() -> list[Path]:
    """The folders of the user running this script that hold their own records: the Claude Code
    folder the agent uses (~/.claude: its CLAUDE* variables are removed) and CLAUDE_CONFIG_DIR
    when set, and localm's data folder (LOCALM_HOME, else the one localm.config resolves, read in
    a child process so this one's environment stays as it is)."""
    out = [Path.home() / ".claude"]
    if os.environ.get("CLAUDE_CONFIG_DIR"):
        out.append(Path(os.environ["CLAUDE_CONFIG_DIR"]))
    if os.environ.get("LOCALM_HOME"):
        out.append(Path(os.environ["LOCALM_HOME"]))
    else:
        if not _LOCALM_HOME:
            r = subprocess.run([sys.executable, "-c", "from localm.config import HOME_DIR; print(HOME_DIR)"],
                               capture_output=True, text=True, timeout=300, creationflags=NO_WINDOW)
            line = (r.stdout or "").strip().splitlines()[-1:] if r.returncode == 0 else []
            if not line:
                raise RuntimeError(f"localm's data folder could not be read (exit {r.returncode}): {r.stderr[-300:]}")
            _LOCALM_HOME.append(Path(line[0]))
        out.append(_LOCALM_HOME[0])
    return [p.resolve() for p in out]


def install_places(path: str) -> list[Path]:
    """The localm trees an agent finds through *path* (a PATH value): for each folder of it that
    holds a localm launcher (localm, localm.cmd, localm.exe, localm.bat) or a `localm` package, that
    folder's parent when it holds the `localm` package, else the folder itself, and the `localm`
    package of a pip install beside it (Lib/site-packages, lib/python*/site-packages)."""
    out: list[Path] = []
    for entry in path.split(os.pathsep):
        if not entry.strip():
            continue
        folder = Path(entry.strip().strip('"'))
        try:
            launcher = any((folder / n).is_file() for n in ("localm", "localm.cmd", "localm.exe", "localm.bat"))
            package = (folder / "localm" / "__init__.py").is_file()
            if not (launcher or package):
                continue
            tree = folder.parent if (folder.parent / "localm" / "__init__.py").is_file() else folder
        except OSError:
            continue
        for found in [tree, *(c for c in [folder.parent / "Lib" / "site-packages" / "localm",
                                          *folder.parent.glob("lib*/python*/site-packages/localm")] if c.is_dir())]:
            if found.resolve() not in out:
                out.append(found.resolve())
    return out


def claude_session_dir(cwd: Path) -> Path:
    """The folder where the agent's Claude Code keeps the sessions it runs in *cwd* (each
    character of the path that is not a letter or a digit written as `-`), in ~/.claude."""
    return (Path.home() / ".claude").resolve() / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(cwd))


def run_dir_of(work: Path, pr: int, k: int) -> Path:
    """The folder of attempt *k* of pull request *pr*."""
    return work / f"replay-{pr}-run-{k}"


def one_attempt(task: Task, cal: dict, k: int, work: Path, args, base_env: dict, log) -> dict:
    """One attempt of *task* in work/replay-<pr>-run-<k> (see the module doc): the agent's run,
    then judge_attempt. RuntimeError when the checkout, its venv, the coder's home or the judge
    cannot be made."""
    run_dir = run_dir_of(work, task.pr, k)
    run_dir.mkdir(parents=True)
    folder = run_dir / "checkout"
    checkout(args.repo, task.parent_sha, folder, log)
    make_venv(args.uv, folder, base_env, log)
    env = _agent_path(agent_env(base_env, run_dir / "gh-empty", ceiling=run_dir), folder)
    (run_dir / "tmp").mkdir()
    env.update(TMP=str(run_dir / "tmp"), TEMP=str(run_dir / "tmp"), TMPDIR=str(run_dir / "tmp"),
               UV_CACHE_DIR=str(run_dir / "uv-cache"), PYTHONSAFEPATH="1")
    if args.before_tests:
        env = gate_env(env, run_dir / "test-gate", args.before_tests, args.after_tests)
    (run_dir / "task.md").write_text(task.text, encoding="utf-8")
    home = run_dir / "home"
    if args.agent == "coder":
        failed = _coder_setup(home, args, base_env, log)
        if failed:
            raise RuntimeError(f"the coder's home could not be made: {failed} failed (see steps.log)")
    marks = _log_marks(home) if args.agent == "coder" else {}
    start = time.monotonic()
    if args.agent == "coder":
        env = dict(env, LOCALM_HOME=str(home), LOCALM_DEBUG="1")
        cmd = [sys.executable, "-m", "localm", "coder", "-c", str(folder), "-m", MODEL_NAME, "--pin-model",
               "--ci", "--yes", "--max-turns", "0", "--mode", args.mode, "--output-format", "jsonl",
               task.text]
        out_name, cwd = "events.jsonl", run_dir
    else:
        empty_mcp = run_dir / "mcp-empty.json"
        empty_mcp.write_text('{"mcpServers": {}}\n', encoding="utf-8")
        env = dict(env, CLAUDE_CODE_DISABLE_CLAUDE_MDS="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
        cmd = claude_command(args.claude_cmd, task.text, empty_mcp)
        out_name, cwd = "claude.jsonl", folder
    proc: subprocess.Popen | None = None
    tree: _TreeWatch | None = None
    code, took = 124, 0.0
    left: list[str] = []
    try:
        with open(run_dir / out_name, "w", encoding="utf-8") as out, open(run_dir / "console.txt", "w",
                                                                            encoding="utf-8") as err:
            log.write(f"== pr {task.pr} run {k} agent: {args.agent}\n")
            log.flush()
            proc, tree = _start(cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            if tree.note:
                log.write(f"   WARNING: pr {task.pr} run {k}: processes the agent starts detached may be missed: "
                          f"{tree.note}\n")
            try:
                code = proc.wait(timeout=args.limit)
            except subprocess.TimeoutExpired:
                code = 124
            took = time.monotonic() - start
    finally:
        if proc is not None and proc.poll() is None:
            if args.agent == "coder":
                _run([sys.executable, "-m", "localm", "stop", "--all"], run_dir, env, 120, log)
            kill_tree(proc.pid)
        if args.agent == "coder":
            stop = _run([sys.executable, "-m", "localm", "stop", "--all"], run_dir, env, 120, log)
            if stop.returncode != 0:
                log.write(f"   WARNING: localm stop --all exited {stop.returncode} after pr {task.pr} run {k}\n")
        left = tree.end() if tree is not None else []
        ended = [e for e in left if not e.endswith("NOT ENDED: access denied")]
        if ended:
            log.write(f"   pr {task.pr} run {k}: ended {len(ended)} process(es) the agent left running: {ended}\n")
        if len(ended) < len(left):
            log.write(f"   WARNING: pr {task.pr} run {k}: could not end {len(left) - len(ended)} process(es) the agent "
                      f"left running: {[e for e in left if e not in ended]}\n")
        if args.before_tests:
            _hook(args.after_tests, "--after-tests", log)
    result = {"pr": task.pr, "run": k, "agent": args.agent, "agent_exit": code, "seconds": round(took),
              "runner_commit": runner_commit()}
    if args.agent == "claude":
        result["isolation"] = isolation(run_dir / out_name)
    gate_log = run_dir / "test-gate" / "gate.log"
    gate_lines = gate_log.read_text(encoding="utf-8", errors="replace").splitlines() if gate_log.is_file() else []
    result["gated_runs"] = sum(1 for ln in gate_lines if ln.startswith("before exit "))
    if args.before_tests and tree is not None:
        seen = test_runs(tree.commands())
        result["ungated_test_runs"] = max(0, len(seen) - result["gated_runs"])
        if result["ungated_test_runs"]:
            log.write(f"   WARNING: pr {task.pr} run {k}: {result['ungated_test_runs']} test run(s) of the agent did not "
                      f"go through the test gate (test runs seen: {seen[:8]})\n")
    warnings = [ln for ln in gate_lines if ln.startswith("WARNING:")]
    if warnings:
        result["gate_warnings"] = warnings
        for ln in warnings:
            log.write(f"   {ln} (pr {task.pr} run {k}, the agent's test gate)\\n")
    not_ended = [e for e in left if e.endswith("NOT ENDED: access denied")]
    if not_ended:
        result["left_running"] = not_ended
        log.write(f"   pr {task.pr} run {k} ERRORED: processes the agent left could not be ended\n")
        result.update({"errored": "processes the agent left running could not be ended", "pass": False})
        return result
    if args.agent == "coder":
        result["sampling"] = applied_sampling(home, marks)
        if not result["sampling"]["requests"]:
            log.write(f"   WARNING: pr {task.pr} run {k}: no applied-sampling line in {home / 'logs'} "
                      f"(the coder's requests are not in the record)\n")
    deaths = _worker_deaths(home, marks) if args.agent == "coder" else []
    if deaths:
        log.write(f"   pr {task.pr} run {k} ERRORED: the inference worker died\n" + "\n".join(deaths[:12]) + "\n")
        result.update({"errored": "the inference worker died", "log_lines": deaths[:12], "pass": False})
        return result
    (run_dir / "attempt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return judge_attempt(task, cal, run_dir, work, args, base_env, log, result)


def judge_attempt(task: Task, cal: dict, run_dir: Path, work: Path, args, base_env: dict, log,
                  record: dict | None = None) -> dict:
    """The leak scan and the judge of the finished attempt in *run_dir* (*record*: its record,
    else its attempt.json); writes report.json (leaks.txt for a leak) and returns the attempt's
    result; an earlier report.json or leaks.txt stays until a new outcome replaces it. The
    places of the leak scan are --repo, --work, --tasks, the git directory of --repo with the
    folder that holds it, the user's own Claude and localm folders (user_places) and the localm
    installs on PATH (install_places); for the coder it also reads its sub-agents' audit files, and a
    sub-agent call it cannot read whole is a hit (see child_records); the agent's final change is
    read too (_diff_hits), whatever wrote it. An agent that exited with an error (not a timeout) and changed no
    file is ERRORED."""
    folder = run_dir / "checkout"
    result: dict = dict(record) if record is not None else json.loads((run_dir / "attempt.json").read_text(encoding="utf-8"))
    out_name = "events.jsonl" if result["agent"] == "coder" else "claude.jsonl"
    seen: dict[str, str] = {}
    own_spelling = _path_mark(folder, r"(?=[\\/])")

    def parent_text(path: str) -> str:
        m = own_spelling.match(path)
        rel = re.sub(r"[\\/]+", "/", path[m.end():]).lstrip("/") if m else re.sub(r"[\\/]+", "/", path)
        while rel.startswith("./"):
            rel = rel[2:]
        if rel not in seen:
            r = subprocess.run(["git", "-C", str(args.repo), "show", f"{task.parent_sha}:{rel}"], capture_output=True,
                               timeout=120, creationflags=NO_WINDOW)
            seen[rel] = r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""
        return seen[rel]
    grep = subprocess.run(["git", "-C", str(args.repo), "grep", "-h", "-I", "-i", "-E", "-e", PARENT_MARKS,
                           task.parent_sha],
                          capture_output=True, timeout=300, creationflags=NO_WINDOW)
    if grep.returncode not in (0, 1):
        raise RuntimeError(f"git grep at {task.parent_sha} failed: {grep.stderr.decode('utf-8', 'replace')[-300:]}")
    common = _git_common_dir(args.repo)
    places = [args.repo, work, args.tasks, common, *user_places(), *install_places(base_env.get("PATH", ""))]
    if common.name.lower() == ".git" and common.parent != args.repo:
        places.append(common.parent)
    children, gaps = (child_records(run_dir / out_name, run_dir / "home") if result["agent"] == "coder"
                      else ([], []))
    marked = grep.stdout.decode("utf-8", "replace")
    session = [claude_session_dir(folder)] if result["agent"] == "claude" else []
    leaks = gaps + leak_scan([run_dir / out_name, *children], own=run_dir, places=places, parent_text=parent_text,
                             parent_all=marked, also_own=session)
    changed, patch = ([], "") if leaks else changes(args.repo, task.parent_sha, folder, log)
    leaks += _diff_hits(patch, parent_text, marked)
    if leaks:
        (run_dir / "report.json").unlink(missing_ok=True)
        (run_dir / "leaks.txt").write_text("\n".join(leaks) + "\n", encoding="utf-8")
        result.update({"leaked": leaks[:5], "pass": False})
        return result
    if result["agent_exit"] not in (0, 124) and not changed:
        for name in ("report.json", "leaks.txt"):
            (run_dir / name).unlink(missing_ok=True)
        result.update({"errored": f"the agent exited {result['agent_exit']} without changing a file", "pass": False})
        return result
    report = judge(task, cal, folder, run_dir, args.repo, base_env, args, log)
    report.update(result)
    (run_dir / "leaks.txt").unlink(missing_ok=True)
    (run_dir / "report.json.tmp").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(run_dir / "report.json.tmp", run_dir / "report.json")
    result.update({"pass": report["pass"], "review_owed": report["review_owed"],
                   "checks": {n: c["pass"] for n, c in report["checks"].items()}})
    patch = run_dir / "diff.patch"
    if patch.is_file():
        result["lost_dots"] = lost_dots(patch.read_text(encoding="utf-8", errors="replace"), parent_text)
    return result


_LOST_DOT = re.compile(r"\b([A-Za-z_]\w*) ([A-Za-z_]\w*)\(")
_NOT_A_NAME = frozenset({"and", "as", "assert", "async", "await", "class", "def", "del", "elif", "else", "except",
                         "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or",
                         "raise", "return", "while", "with", "yield", "new", "function", "typeof", "const", "let",
                         "var", "case", "throw"})


def lost_dots(patch: str, parent_text) -> list[str]:
    """Lost-dot damage in a git *patch*: each `a b(` on an added line of a file whose text at the
    parent (*parent_text(path)*) has `a.b(` (`self send_error(` where the parent had
    `self.send_error(`), `a` not a keyword; returned as `<path>: a b(`."""
    out, path = [], ""
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
            continue
        if not path or not line.startswith("+") or line.startswith("+++"):
            continue
        for m in _LOST_DOT.finditer(line[1:]):
            a, b = m.group(1), m.group(2)
            if a not in _NOT_A_NAME and f"{a}.{b}(" in parent_text(path):
                out.append(f"{path}: {a} {b}(")
    return out


_SAMPLING = re.compile(r"sampling: model=(?P<model>.+?) temperature=(?P<temperature>\S+) top_p=(?P<top_p>\S+) "
                       r"top_k=(?P<top_k>\S+) repeat_penalty=(?P<repeat_penalty>\S+) \((?P<source>[^)]*)\)")


def applied_sampling(home: Path, marks: dict) -> dict:
    """What the coder's localm servers applied, from the `sampling: model=... temperature=...
    top_p=... top_k=... repeat_penalty=... (<source>)` debug lines written to *home*/logs after
    *marks*: {"requests": n, "<key>": {value: count}} for temperature, top_p, top_k,
    repeat_penalty and source; {"requests": 0} when no such line was written."""
    out: dict = {"requests": 0}
    for f, size in _log_marks(home).items():
        with open(f, "rb") as fh:
            fh.seek(marks.get(f, 0) if marks.get(f, 0) <= size else 0)
            text = fh.read().decode("utf-8", errors="replace")
        for m in _SAMPLING.finditer(text):
            out["requests"] += 1
            for key in ("temperature", "top_p", "top_k", "repeat_penalty", "source"):
                counts = out.setdefault(key, {})
                counts[m.group(key)] = counts.get(m.group(key), 0) + 1
    return out


def runner_commit() -> str:
    """The commit of the repository this runner runs from (the localm a coder attempt runs), with
    ` (changed)` when its tracked files differ from it, "" when git cannot tell."""
    here = str(Path(__file__).resolve().parent)
    head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True,
                          creationflags=NO_WINDOW)
    if head.returncode != 0:
        return ""
    dirty = subprocess.run(["git", "-C", here, *GIT_QUIET, "diff", "--quiet", "HEAD"], capture_output=True,
                           creationflags=NO_WINDOW).returncode
    return head.stdout.strip() + (" (changed)" if dirty else "")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 replay profile (see the module doc of replay.py).")
    ap.add_argument("--profile", choices=("replay",), default="replay")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--uv", required=True)
    ap.add_argument("--agent", choices=("coder", "claude"), default="coder")
    ap.add_argument("--task", type=int, action="append", default=[])
    ap.add_argument("--model-file", type=Path)
    ap.add_argument("--claude-cmd")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=float, default=21600.0, help="seconds for each agent run")
    ap.add_argument("--mode", choices=("privacy", "full"), default="full")
    ap.add_argument("--before-tests")
    ap.add_argument("--after-tests")
    ap.add_argument("--review-cmd")
    ap.add_argument("--max-leaked", type=int, default=2)
    ap.add_argument("--max-errored", type=int, default=3,
                    help="coder attempts whose inference worker died, replaced by new ones before giving up")
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--rejudge", action="store_true",
                    help="judge again every finished attempt already in --work (no agent runs)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace", line_buffering=True)
    if args.agent == "coder" and not args.calibrate_only and not args.rejudge \
            and not (args.model_file and args.model_file.is_file()):
        print("usage: --agent coder needs --model-file <an existing file>", file=sys.stderr)
        return 2
    if args.agent == "claude" and not args.calibrate_only and not args.rejudge and not args.claude_cmd:
        print("usage: --agent claude needs --claude-cmd <path to claude>", file=sys.stderr)
        return 2
    if args.agent == "claude" and args.claude_cmd and os.name == "nt" and not args.claude_cmd.lower().endswith(".exe"):
        print("usage: --claude-cmd must name claude.exe (a .cmd or .bat would pass the task text through cmd.exe)",
              file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("usage: --repeat must be at least 1", file=sys.stderr)
        return 2
    args.repo, args.tasks, work = args.repo.resolve(), args.tasks.resolve(), args.work.resolve()
    if args.agent == "claude" and not args.calibrate_only and not args.rejudge \
            and ".claude" in {p.lower() for p in work.parts}:
        print(f"usage: --work {work} is inside a .claude folder, where Claude Code refuses the agent's edits",
              file=sys.stderr)
        return 2
    try:
        tasks = load_tasks(args.tasks, args.task or None)
    except (ValueError, OSError) as e:
        print(f"usage: {e}", file=sys.stderr)
        return 2
    if args.rejudge:
        tasks = [t for t in tasks if any((d / "attempt.json").is_file() for d in work.glob(f"replay-{t.pr}-run-*"))]
        if not tasks:
            print(f"usage: --rejudge found no attempt (attempt.json) of the tasks in {work}", file=sys.stderr)
            return 2
    work.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                    UV_CACHE_DIR=str(work / "uv-cache"), TMP=str(work / "tmp"), TEMP=str(work / "tmp"),
                    TMPDIR=str(work / "tmp"))
    (work / "tmp").mkdir(exist_ok=True)
    model_name = args.model_file.name if args.model_file else None
    summary_file = work / STATE_NAME / "summary.json"
    try:
        prev = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    except ValueError as e:
        print(f"usage: {summary_file} is not readable JSON: {e}", file=sys.stderr)
        return 2
    prev_tasks = prev.get("tasks") or {}
    if not args.rejudge and not args.calibrate_only and any(e.get("runs") for e in prev_tasks.values()) \
            and (prev.get("agent"), prev.get("model_file")) != (args.agent, model_name):
        print(f"usage: --work holds attempts of agent {prev.get('agent')} with model {prev.get('model_file')}; "
              "give a new --work", file=sys.stderr)
        return 2
    selected = {str(t.pr) for t in tasks}
    runs_agents = not args.rejudge and not args.calibrate_only
    summary: dict = {"agent": args.agent if runs_agents or not prev else prev.get("agent"),
                     "model_file": model_name if runs_agents or not prev else prev.get("model_file"),
                     "tasks": dict(prev_tasks)}
    (work / STATE_NAME).mkdir(exist_ok=True)

    def save() -> None:
        for key in selected & set(summary["tasks"]):
            e = summary["tasks"][key]
            e["runs"] = sorted(e.get("runs", []), key=lambda r: r.get("run", 0))
            judged = [r for r in e["runs"] if not {"leaked", "error", "errored"} & set(r)]
            e.update({"judged": len(judged), "passed": sum(1 for r in judged if r.get("pass")),
                      "hidden_passed": sum(1 for r in judged if (r.get("checks") or {}).get("hidden") is True),
                      "review_owed": sum(1 for r in judged if r.get("review_owed")),
                      "failed": sum(1 for r in judged if not r.get("pass") and not r.get("review_owed")),
                      "leaked": sum(1 for r in e["runs"] if "leaked" in r),
                      "errored": sum(1 for r in e["runs"] if "errored" in r)})
        if args.rejudge:
            agents = sorted({r.get("agent") for e in summary["tasks"].values() for r in e.get("runs", [])
                             if r.get("agent")})
            summary["agent"] = prev.get("agent") or (agents[0] if len(agents) == 1 else agents or None)
            summary["rejudged"] = True
        tmp = work / STATE_NAME / "summary.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, work / STATE_NAME / "summary.json")
    try:
        return _run_tasks(tasks, args, work, base_env, summary, prev_tasks, selected, save)
    finally:
        save()


def _run_tasks(tasks: list[Task], args, work: Path, base_env: dict, summary: dict, prev_tasks: dict,
               selected: set[str], save) -> int:
    """The calibration and the attempts of *tasks* (see main), recorded in *summary* (*save*
    writes it, after every attempt); the exit code."""
    errors = 0
    with open(work / STATE_NAME / "steps.log", "a", encoding="utf-8") as log:
        try:
            for left in (work / STATE_NAME / "calibration").glob("*/merge"):
                _remove(left)
            if args.agent == "coder" and not args.calibrate_only and not args.rejudge:
                failed = _coder_setup(work / STATE_NAME / "home", args, base_env, log)
                load = _run([sys.executable, "-m", "localm", "run", MODEL_NAME, "--no-server", "-p", "Reply with OK.",
                             "-m", "4"], work, dict(base_env, LOCALM_HOME=str(work / STATE_NAME / "home")), 900, log)
                if failed or load.returncode != 0:
                    print(f"replay setup failed at: {failed or 'the model load'} (see steps.log)", file=sys.stderr)
                    return 2
        except Exception as e:
            log.write(traceback.format_exc())
            print(f"replay setup failed: {type(e).__name__}: {e} (see steps.log)", file=sys.stderr)
            return 2
        for task in tasks:
            try:
                cal = calibrate(task, args.repo, work, args.uv, base_env, args.before_tests, args.after_tests, log)
            except Exception as e:
                log.write(traceback.format_exc())
                summary["tasks"][str(task.pr)] = {"error": f"calibration: {type(e).__name__}: {e}",
                                             "runs": list(prev_tasks.get(str(task.pr), {}).get("runs", []))}
                print(f"pr {task.pr}: calibration ERROR ({type(e).__name__}: {e}; see steps.log)")
                errors += 1
                continue
            print(f"pr {task.pr}: calibration judges {len(cal['judged'])} test(s), dropped {len(cal['dropped'])}")
            entry: dict = {"judged_tests": len(cal["judged"]), "dropped": cal["dropped"],
                           "runs": list(prev_tasks.get(str(task.pr), {}).get("runs", []))}
            summary["tasks"][str(task.pr)] = entry
            if not cal["judged"]:
                entry["error"] = "no judged test survived calibration"
                errors += 1
                continue
            if args.calibrate_only:
                continue
            if args.rejudge:
                for k in sorted(int(m.group(1)) for d in work.glob(f"replay-{task.pr}-run-*")
                                if (m := re.fullmatch(rf"replay-{task.pr}-run-(\d+)", d.name))):
                    if not (run_dir_of(work, task.pr, k) / "attempt.json").is_file():
                        continue
                    try:
                        r = judge_attempt(task, cal, run_dir_of(work, task.pr, k), work, args, base_env, log)
                    except Exception as e:
                        log.write(traceback.format_exc())
                        errors += 1
                        old = next((x for x in entry["runs"] if x.get("run") == k), None)
                        r = (dict(old, rejudge_error=f"{type(e).__name__}: {e}") if old is not None
                             else {"pr": task.pr, "run": k, "error": f"{type(e).__name__}: {e}", "pass": False})
                    entry["runs"] = [x for x in entry["runs"] if x.get("run") != k] + [r]
                    save()
                    print(f"pr {task.pr} run {k}: rejudged, " + (
                          "REJUDGE ERROR (the earlier result kept)" if "rejudge_error" in r
                          else "LEAKED" if "leaked" in r else "ERROR" if "error" in r
                          else "ERRORED" if "errored" in r else "REVIEW OWED" if r.get("review_owed")
                          else "PASS" if r["pass"] else "FAIL"))
            k = max([r["run"] for r in entry["runs"]] + [int(m.group(1)) for d in work.glob(f"replay-{task.pr}-run-*")
                                                          if (m := re.fullmatch(rf"replay-{task.pr}-run-(\d+)", d.name))],
                    default=0)
            while not args.rejudge and sum(1 for r in entry["runs"]
                                           if not {"leaked", "error", "errored"} & set(r)) < args.repeat:
                if sum(1 for r in entry["runs"] if "leaked" in r) > args.max_leaked \
                        or sum(1 for r in entry["runs"] if "errored" in r) > args.max_errored:
                    break
                k += 1
                try:
                    r = one_attempt(task, cal, k, work, args, base_env, log)
                except Exception as e:
                    log.write(traceback.format_exc())
                    r = {"pr": task.pr, "run": k, "error": f"{type(e).__name__}: {e}", "pass": False}
                entry["runs"].append(r)
                save()
                state = ("LEAKED" if "leaked" in r else "ERROR" if "error" in r else "ERRORED" if "errored" in r
                         else "REVIEW OWED" if r.get("review_owed") else "PASS" if r["pass"] else "FAIL")
                print(f"pr {task.pr} run {k}: {state}")
                if "error" in r:
                    break
    save()
    if args.calibrate_only:
        return 2 if errors else 0
    mine = [summary["tasks"][k] for k in selected if k in summary["tasks"]]
    incomplete = errors or any((e.get("review_owed", 0) + e.get("leaked", 0) + e.get("errored", 0) if args.rejudge
                                else e.get("passed", 0) + e.get("failed", 0) < args.repeat)
                               or "error" in e or any("rejudge_error" in r for r in e.get("runs", []))
                               for e in mine)
    failed = any(e.get("failed", 0) for e in mine)
    print(f"replay: summary {work / STATE_NAME / 'summary.json'}")
    return 2 if incomplete else 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
