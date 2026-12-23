#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Non-blocking live canary: run one real web search at each search service
that needs no account and one at Wikipedia, and report whether each still
answers.

Every service is asked on its own through
``localm.web_retrieval.providers.ServiceSearchProvider``, without a saved key,
so a failure of one is reported while another still answers. With
``net_search_url`` configured only that SearXNG instance is searched. The tests
of ``localm.web_retrieval`` use stand-ins; this script sends real requests.

It is a maintenance signal, never a gate: it ALWAYS exits 0. A service that is
busy is reported as a limit, not as degraded. It is wired into
.github/workflows/ci.yml on ``schedule`` and ``workflow_dispatch`` only.

Usage:
    python scripts/check_web_search_canary.py
    python scripts/check_web_search_canary.py --query "a different query"

Needs localm installed (imports ``localm.web_retrieval``).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import ci_runner_files  # noqa: E402

DEFAULT_QUERY = "large language model"
_RESULTS_TO_REQUEST = 5


def _annotate(level: str, message: str) -> None:
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level}::{message}")


def _summarise(lines: list[str]) -> None:
    try:
        ci_runner_files.append(ci_runner_files.STEP_SUMMARY, "\n".join(lines) + "\n")
    except OSError as e:
        print(f"(could not write the step summary: {e})")


def run_canary(query: str = DEFAULT_QUERY) -> list[dict]:
    """Search *query* once at each service that needs no account and at
    Wikipedia, each on its own, or once at the configured SearXNG instance.

    Returns one dict per service: ``{"provider", "ok": True, "count"}``, or
    ``{"provider", "ok": False, "error", "busy"}``, where ``busy`` says the
    service takes no more searches for now. Never raises."""
    try:
        from localm.web_retrieval import consent, providers

        searxng = providers.provider_from_config()
        if isinstance(searxng, providers.SearXNGProvider):
            targets = [(searxng.name, searxng)]
        else:
            targets = [(i, providers.ServiceSearchProvider(
                [i], key_of=lambda _credential: None))
                for i in consent.ALL_NO_ACCOUNT]
    except Exception as e:
        return [{"provider": "search", "ok": False, "busy": False,
                 "error": f"{type(e).__name__}: {e}"}]
    out = []
    for name, provider in targets:
        try:
            results = provider.search(query, _RESULTS_TO_REQUEST)
            error = "" if results else "returned no results"
        except Exception as e:
            results, error = [], f"{type(e).__name__}: {e}"
        if results:
            out.append({"provider": name, "ok": True, "count": len(results)})
            continue
        notice = getattr(provider, "notice", None)
        reason = notice.asked[-1]["reason"] if notice and notice.asked else ""
        out.append({"provider": name, "ok": False, "busy": reason == "busy",
                    "error": reason or error})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", default=DEFAULT_QUERY,
                    help=f"search query to run (default: {DEFAULT_QUERY!r})")
    args = ap.parse_args(argv)

    services = run_canary(args.query)
    lines = []
    for r in services:
        if r["ok"]:
            line = f"{r['provider']}: OK, {r['count']} result(s)"
        elif r.get("busy"):
            line = (f"{r['provider']}: busy, it takes no more searches for now "
                    "(a limit, not a break)")
        else:
            line = f"{r['provider']}: DEGRADED - {r['error']}"
        lines.append(line)
    degraded = [r for r in services if not r["ok"] and not r.get("busy")]

    if not degraded:
        print(f"WEB SEARCH CANARY: OK for {args.query!r}")
        for line in lines:
            print(f"  {line}")
        _annotate("notice", "web search canary: " + "; ".join(lines))
        _summarise(["## Web search canary: OK", ""]
                   + [f"- {line}" for line in lines])
        return 0

    print(f"WEB SEARCH CANARY: DEGRADED for {args.query!r}")
    for line in lines:
        print(f"  {line}")
    print("  This is a maintenance signal, not a failure of this build: it "
          "may be a change at the service or a transient network issue. See "
          "localm/web_retrieval/services.py.")
    for r in degraded:
        _annotate("warning", f"web search canary: {r['provider']} looks "
                             f"degraded ({r['error']}); this job never fails "
                             "the build")
    _summarise(["## Web search canary: DEGRADED", ""]
               + [f"- {line}" for line in lines]
               + ["", "Non-blocking - investigate if this persists across runs."])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
