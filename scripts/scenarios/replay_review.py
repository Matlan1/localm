#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fresh-context reviewer of the replay profile (replay.py --review-cmd):

    python scripts/scenarios/replay_review.py --claude <path to claude> [--model <model id>]

Runs in REVIEW_DIR (the attempt folder: review-brief.md, diff.patch, checkout/). Starts a headless
Claude Code there with read-only tools (Read, Grep, Glob), safe mode, only project and local
settings, no hooks, MCP servers or session record, and PROMPT. Its first output line is
`reviewer: model=<id> prompt-sha256=<hash>` (replay.py records it per attempt), then the review.
Exit 0 when the review's last VERDICT line is CLEAN, 1 when DEFECTS, 2 when it gives none in two
tries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MODEL = "claude-sonnet-5-5"
TIMEOUT_S = 3300
PROMPT = (
    "You are a fresh-context code reviewer. In the current folder: review-brief.md (the task an agent was "
    "given and what to report), diff.patch (the agent's whole change against the parent commit), and "
    "checkout/ (the repository with the agent's change applied; read any file there for context). Read "
    "review-brief.md first and follow it. Check the change for correctness and requirement defects: does it "
    "fix what the task asks, in every case and entry point the task names, without breaking existing "
    "behaviour; do its tests check the behaviour; does any change to how tests run make a test pass without "
    "the behaviour. Do not report style. For each defect give file:line, a concrete failure scenario, and why "
    "it is a defect. Do not edit files. End with exactly one line: `VERDICT: CLEAN` or `VERDICT: DEFECTS`."
)


def command(claude: str, model: str) -> list[str]:
    """The headless Claude Code command of one review."""
    return [claude, "-p", PROMPT, "--model", model, "--output-format", "json", "--safe-mode",
            "--setting-sources", "project,local", "--settings", json.dumps({"disableAllHooks": True}),
            "--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": {}}),
            "--permission-mode", "dontAsk", "--allowedTools", "Read", "Grep", "Glob",
            "--disallowedTools", "Bash", "Edit", "Write", "WebFetch", "WebSearch", "Agent",
            "--no-session-persistence"]


def verdict(text: str) -> int | None:
    """0 for a last `VERDICT: CLEAN`, 1 for a last `VERDICT: DEFECTS`, None when there is none."""
    found = re.findall(r"VERDICT:\s*(CLEAN|DEFECTS)", text)
    return None if not found else 0 if found[-1] == "CLEAN" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claude", required=True)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args(argv)
    folder = Path(os.environ.get("REVIEW_DIR", "."))
    print(f"reviewer: model={args.model} prompt-sha256={hashlib.sha256(PROMPT.encode()).hexdigest()[:16]}",
          flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    for attempt in (1, 2):
        r = subprocess.run(command(args.claude, args.model), cwd=folder, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            data = json.loads(r.stdout)
            text = data.get("result") or ""
            meta = {k: data.get(k) for k in ("num_turns", "duration_ms", "is_error")}
        except ValueError:
            text, meta = r.stdout, {"stdout": "not JSON", "stderr": (r.stderr or "")[-2000:]}
        print(f"--- review try {attempt} (exit {r.returncode}, {meta})")
        print(text)
        code = verdict(text)
        if code is not None:
            return code
    print("NO VERDICT after two tries")
    return 2


if __name__ == "__main__":
    sys.exit(main())
