# SPDX-License-Identifier: AGPL-3.0-or-later
"""Temporary: the selection before and after the change, on three real pull requests."""
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True, encoding="utf-8").stdout


def _load(name, path, tree):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    mod.REPO = tree
    return mod


@pytest.mark.parametrize("pull,head,base", [
    (3608, "2906c023527cc52decb98fde925820a909995763", "80066dae8"),
    (3748, "d1d9a7fda2ce4bf7fd823ad02480bb6c81b1a3e0", "9dbf424298c7fb57960e105da8b3b621f5f0a6bc"),
    (3751, "fea4fd611aca514b851afc70a6a58fa40a80a3e5", "d4c061266beefd625c07217f22c14990c45a39fd")])
def test_both_ways_select_the_same(tmp_path, pull, head, base):
    _git("fetch", "--no-tags", "origin", f"refs/pull/{pull}/head")
    tree = tmp_path / "tree"
    _git("worktree", "add", "--detach", str(tree), head)
    before = tmp_path / "before.py"
    before.write_text(_git("show", "2d624243ebdf7145fabf9206d5c33aec365bb796:scripts/affected_tests.py"), encoding="utf-8")
    old, new = _load(f"old_{pull}", before, tree), _load(f"new_{pull}", ROOT / "scripts" / "affected_tests.py", tree)
    changed = sorted(filter(None, _git("diff", "--no-renames", "--name-only", base, head).splitlines()))
    graph, lines, same = new.Graph(), [], True
    for depth in (1, 0):
        answers = []
        for mod in (new, old):
            held, reach, forced, scanned, start = {}, {}, [], set(), time.perf_counter()
            reasons = mod.select(changed, graph, depth=depth, base_ref=base, max_share=0.25, held=held, reach=reach,
                                 forced=forced, scanned=scanned)
            answers.append((reasons, held, reach, forced, scanned))
            lines.append(f"{'new' if mod is new else 'old'} depth {depth}: {time.perf_counter() - start:.1f} s, {len(reasons)} files, "
                         f"{sum(map(len, reasons.values()))} reasons")
        same = same and answers[0] == answers[1] and list(answers[0][0]) == list(answers[1][0])
    pytest.fail(f"PROOF {pull}: {len(changed)} changed, same: {same}; " + "; ".join(lines), pytrace=False)
