# SPDX-License-Identifier: AGPL-3.0-or-later
"""Split the selected tests into duration-balanced shards that run in parallel CI jobs.

Load it with ``python -m pytest -p tests._shard``. Options:

* ``--shard I/N``                 run shard I (1-based) of N. Every selected test is in
                                  exactly one shard.
* ``--shard-durations PATH``      per-test seconds used to balance the shards (default:
                                  ``tests/shard_durations_<platform>.json``). A missing file
                                  weighs every test the same.
* ``--shard-skip PATH``           a JSON list of node ids to leave out before the split (tests
                                  that already passed).
* ``--shard-files PATH``          this shard's part is dealt already: load only the test files
                                  listed in PATH (one per line, seen from the root folder)
                                  out of the folder on the command line, run all of their
                                  tests and split nothing. A line ``file.py::test`` stands
                                  for that test alone. The run fails when a listed file was
                                  not loaded, a loaded one is not listed or a listed test
                                  does not exist. The ids file then also names every test
                                  file pytest loaded.
* ``--shard-ids-out PATH``        write this shard's selected node ids and a digest of the
                                  whole selection as JSON.
* ``--shard-results-out PATH``    write one line ``[node id, "passed"|"failed"]`` as soon as
                                  a test's teardown is over, flushed at once, and a last
                                  line ``{"exit": status}`` when the session ends. Skipped and
                                  expected failures are "passed"; a test still running at an
                                  interrupt or kill has no line.
* ``--shard-durations-out PATH``  write the measured seconds (setup + call + teardown) of
                                  every test this run executed as JSON.

Refreshing the durations: every CI run uploads the artifacts ``shard-durations-windows-latest``
and ``shard-durations-ubuntu-latest``; ``gh run download <run> -n <artifact>`` and copy the file
to ``tests/shard_durations_win32.json`` / ``tests/shard_durations_linux.json``. It holds the
seconds of every test of at least ``KEEP_AT_LEAST`` and, under ``files``, of every test file.

The split is a greedy longest-first assignment over the selection that remains after
``-m`` / ``-k`` deselection, so it depends only on the selection and the durations file.
Each xdist worker computes it on its own; xdist refuses to run when the workers disagree.

Command line, stdlib only:

    python -m tests._shard verify DIR --count N     DIR holds the shards' ids-*.json files
                                                    (--shard-ids-out) and status-*.txt files
                                                    (each shard job's result); with
                                                    --every-file the shards together loaded
                                                    each test file of tests/ exactly once
    python -m tests._shard merge DIR... --out FILE  fold the durations-*.json files
                                                    (--shard-durations-out) of each DIR into
                                                    a durations file
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Iterable, Optional

import pytest

TESTS_DIR = Path(__file__).resolve().parent
UNKNOWN_WEIGHT = 1.0
KEEP_AT_LEAST = 0.25


def default_durations_path() -> Path:
    return TESTS_DIR / f"shard_durations_{sys.platform}.json"


def parse_shard(spec: str) -> tuple[int, int]:
    """``"2/4"`` -> ``(2, 4)``. Raises ValueError unless ``1 <= I <= N``."""
    index_text, sep, count_text = spec.partition("/")
    if not sep:
        raise ValueError(f"--shard takes I/N, got {spec!r}")
    index, count = int(index_text), int(count_text)
    if count < 1 or not 1 <= index <= count:
        raise ValueError(f"--shard needs 1 <= I <= N, got {spec!r}")
    return index, count


def load_durations(path: Optional[Path]) -> tuple[float, dict[str, float]]:
    """``(weight of a test the file does not list, {node id: seconds})``.
    A missing file gives ``(UNKNOWN_WEIGHT, {})``, which balances by test count."""
    if path is None or not path.is_file():
        return UNKNOWN_WEIGHT, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data["default"]), {k: float(v) for k, v in data["tests"].items()}


def assign(node_ids: Iterable[str], default: float, durations: dict[str, float],
           count: int) -> dict[str, int]:
    """Map each node id to a shard index in ``range(count)``: heaviest first onto the
    currently lightest shard, ties broken by node id and shard index."""
    ordered = sorted(set(node_ids), key=lambda n: (-durations.get(n, default), n))
    heap = [(0.0, shard) for shard in range(count)]
    heapq.heapify(heap)
    out: dict[str, int] = {}
    for node_id in ordered:
        load, shard = heapq.heappop(heap)
        out[node_id] = shard
        heapq.heappush(heap, (load + durations.get(node_id, default), shard))
    return out


def every_test_file(tests: Path = TESTS_DIR) -> list[str]:
    """Every file under *tests* that pytest collects tests from by its default
    names, as pytest names it from the folder above."""
    return sorted({p.relative_to(tests.parent).as_posix()
                   for name in ("test_*.py", "*_test.py") for p in tests.rglob(name)})


def verify_every_file(parts: list[dict], tests: Path = TESTS_DIR) -> list[str]:
    """Problems with *parts* as the whole suite: a test file no shard loaded, one that
    two loaded, or one that is not under *tests*."""
    if not all("files" in p for p in parts):
        return ["a shard did not say which test files it loaded"]
    loaded = [path for p in parts for path in p["files"]]
    every = set(every_test_file(tests))
    return ([f"{path} was loaded by no shard" for path in sorted(every - set(loaded))]
            + [f"{path} was loaded by {loaded.count(path)} shards" for path in sorted(set(loaded))
               if loaded.count(path) > 1]
            + [f"{path} is no test file of the suite" for path in sorted(set(loaded) - every)])


def digest(node_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(node_ids))).encode("utf-8")).hexdigest()


def verify_partition(parts: list[dict], count: int) -> list[str]:
    """Problems with ``parts`` (loaded ``--shard-ids-out`` files) as a partition of one
    selection into ``count`` shards. Empty when every selected test ran in exactly one.
    For shards of whole files (``--shard-files``) it says that all shards reported
    and none ran a test of another; that their files are the whole selection is for the
    caller to check against its plan."""
    problems: list[str] = []
    seen_indexes = sorted(p["index"] for p in parts)
    if seen_indexes != list(range(1, count + 1)):
        problems.append(f"expected shards 1..{count}, got {seen_indexes}")
    if {p["count"] for p in parts} != {count}:
        problems.append(f"shards disagree about the shard count: {sorted({p['count'] for p in parts})}")
    whole_files = [p for p in parts if "files" in p]
    if whole_files and len(whole_files) != len(parts):
        problems.append("some shards ran whole files and some a split of single tests")
    if not whole_files:
        if len({(p.get("passed_before"), p.get("passed_sha256")) for p in parts}) > 1:
            problems.append("shards disagree about the tests that passed earlier")
        if len({(p["all_sha256"], p["all_total"]) for p in parts}) != 1:
            problems.append("shards collected different selections")
    owner: dict[str, int] = {}
    for part in parts:
        for node_id in part["selected"]:
            if node_id in owner:
                problems.append(f"{node_id} ran in shards {owner[node_id]} and {part['index']}")
            owner[node_id] = part["index"]
    if parts and not whole_files:
        expected = parts[0]
        if len(owner) != expected["all_total"] or digest(owner) != expected["all_sha256"]:
            problems.append(f"the shards ran {len(owner)} distinct tests, the selection has "
                            f"{expected['all_total']}")
    return problems


def verify_statuses(statuses: dict[int, str], count: int) -> list[str]:
    """Problems with the recorded per-shard job results: a shard that is missing or whose
    job did not end in ``success``."""
    problems = [f"shard {i} recorded no result" for i in range(1, count + 1) if i not in statuses]
    problems += [f"shard {i} ended {result!r}" for i, result in sorted(statuses.items())
                 if result != "success"]
    return problems


def merge_durations(measured: dict[str, float]) -> dict:
    """The durations file for ``measured``: tests under ``KEEP_AT_LEAST`` seconds are folded
    into the ``default`` weight, the rest are listed; ``files`` has the sum of every test
    of each test file."""
    kept = {k: round(v, 2) for k, v in sorted(measured.items()) if v >= KEEP_AT_LEAST}
    small = [v for k, v in measured.items() if v < KEEP_AT_LEAST]
    default = round(sum(small) / len(small), 4) if small else UNKNOWN_WEIGHT
    files: dict[str, float] = {}
    for node_id, seconds in measured.items():
        path = node_id.split("::", 1)[0]
        files[path] = files.get(path, 0.0) + seconds
    return {"default": default, "tests": kept,
            "files": {path: round(seconds, 2) for path, seconds in sorted(files.items())}}


def pytest_addoption(parser):
    group = parser.getgroup("shard", "duration-balanced test shards")
    group.addoption("--shard", default=None, metavar="I/N", help="run shard I of N")
    group.addoption("--shard-durations", default=None, metavar="PATH")
    group.addoption("--shard-ids-out", default=None, metavar="PATH")
    group.addoption("--shard-skip", default=None, metavar="PATH")
    group.addoption("--shard-files", default=None, metavar="PATH")
    group.addoption("--shard-durations-out", default=None, metavar="PATH")
    group.addoption("--shard-results-out", default=None, metavar="PATH")


def _is_worker(config) -> bool:
    return hasattr(config, "workerinput")


def _is_first_process(config) -> bool:
    return getattr(config, "workerinput", {}).get("workerid", "gw0") == "gw0"


#: The listed test files and their listed tests (none: the whole file), and the
#: folders that hold one of them; None without ``--shard-files``.
_listed: Optional[dict[str, set[str]]] = None
_folders: set[str] = set()
#: Each test file pytest loaded, and whether that worked.
_loaded: dict[str, bool] = {}


def read_files(lines: Iterable[str]) -> dict[str, set[str]]:
    """The test files in the *lines* of a ``--shard-files`` list, each with the node
    ids of its listed tests; no ids stand for the whole file."""
    listed: dict[str, set[str]] = {}
    whole = set()
    for line in filter(None, map(str.strip, lines)):
        path, _, test = line.partition("::")
        listed.setdefault(path, set())
        if test:
            listed[path].add(line)
        else:
            whole.add(path)
    return {path: set() if path in whole else tests for path, tests in listed.items()}


def pytest_ignore_collect(collection_path, config):
    if _listed is None:
        return None
    try:
        path = collection_path.relative_to(config.rootpath).as_posix()
    except ValueError:
        return True
    return None if path in (_folders if collection_path.is_dir() else _listed) else True


def pytest_collectreport(report):
    if report.nodeid.endswith(".py"):
        _loaded[report.nodeid] = report.passed


@pytest.hookimpl(specname="pytest_collection_modifyitems", tryfirst=True)
def pytest_keep_the_listed_tests(config, items):
    """Check what was loaded against the list and keep a file's listed tests only.
    pytest calls no hook function whose own name lacks the prefix."""
    if _listed is None:
        return
    problems = [f"{path} is listed and was not loaded" for path in sorted(set(_listed) - set(_loaded))]
    problems += [f"{path} was loaded and is not listed" for path in sorted(set(_loaded) - set(_listed))]
    found: set[str] = set()
    dropped = []
    for item in items:
        path, _, test = item.nodeid.partition("::")
        if not (tests := _listed.get(path)):
            continue
        names = test.partition("[")[0].split("::")
        named = {"::".join([path, *names[:i]]) for i in range(1, len(names) + 1)} & tests
        found |= named
        if not named:
            dropped.append(item)
    problems += [f"{test} is listed and does not exist" for path, tests in sorted(_listed.items())
                 if _loaded.get(path) for test in sorted(tests - found)]
    if problems:
        raise pytest.UsageError("--shard-files: " + "; ".join(problems))
    if dropped:
        gone = set(map(id, dropped))
        items[:] = [item for item in items if id(item) not in gone]
        config.hook.pytest_deselected(items=dropped)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    spec = config.getoption("--shard")
    if spec is None:
        return
    index, count = parse_shard(spec)
    durations_option = config.getoption("--shard-durations")
    path = Path(durations_option) if durations_option else default_durations_path()
    default, durations = load_durations(path)
    skip_path = config.getoption("--shard-skip")
    skip = set(json.loads(Path(skip_path).read_text(encoding="utf-8"))) if skip_path else set()
    passed = [item for item in items if item.nodeid in skip]
    if passed:
        items[:] = [item for item in items if item.nodeid not in skip]
        config.hook.pytest_deselected(items=passed)
    node_ids = [item.nodeid for item in items]
    whole_files = config.getoption("--shard-files") is not None
    owner = (dict.fromkeys(node_ids, index - 1) if whole_files
             else assign(node_ids, default, durations, count))
    kept = [item for item in items if owner[item.nodeid] == index - 1]
    dropped = [item for item in items if owner[item.nodeid] != index - 1]
    items[:] = kept
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    out = config.getoption("--shard-ids-out")
    if out and _is_first_process(config):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        payload = {"index": index, "count": count, "all_total": len(set(node_ids)),
                   "all_sha256": digest(node_ids), "selected": sorted(item.nodeid for item in kept),
                   "passed_before": len(passed), "passed_sha256": digest(item.nodeid for item in passed)}
        if whole_files:
            payload |= {"platform": sys.platform, "files": sorted(_loaded)}
        Path(out).write_text(json.dumps(payload), encoding="utf-8")


_measured: dict[str, float] = {}
_broken: set[str] = set()
_results = None


def pytest_configure(config):
    global _results, _listed
    if (files := config.getoption("--shard-files")) is not None:
        _listed = read_files(Path(files).read_text(encoding="utf-8").splitlines())
        if not _listed:
            raise pytest.UsageError(f"--shard-files: {files} lists no test file")
        # pytest drops a file named beside its folder without a word.
        named = [a for a in config.args if not (config.invocation_params.dir / a.split("::", 1)[0]).is_dir()]
        if named:
            raise pytest.UsageError(f"--shard-files: only folders on the command line, got {', '.join(named)}")
        _folders.update(folder.as_posix() for path in _listed for folder in PurePosixPath(path).parents)
    out = config.getoption("--shard-results-out")
    if out and not _is_worker(config):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        _results = open(out, "w", encoding="utf-8")


def _record(entry) -> None:
    _results.write(json.dumps(entry) + "\n")
    _results.flush()


def pytest_runtest_logreport(report):
    _measured[report.nodeid] = _measured.get(report.nodeid, 0.0) + report.duration
    if _results is None:
        return
    if report.failed:
        _broken.add(report.nodeid)
    # xdist reports a test whose worker crashed with another "when", and nothing after it.
    if report.when == "teardown" or report.when not in ("setup", "call"):
        _record([report.nodeid, "failed" if report.nodeid in _broken else "passed"])


@pytest.hookimpl(wrapper=True)
def pytest_sessionfinish(session):
    global _results
    yield
    out = session.config.getoption("--shard-durations-out")
    if out and not _is_worker(session.config):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(_measured, sort_keys=True), encoding="utf-8")
    if _results is not None:
        _record({"exit": int(session.exitstatus)})
        _results.close()
        _results = None


def _load_dir(directory: Path, pattern: str) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob(pattern))]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests._shard")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="check the shards partition the selection")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--count", type=int, required=True)
    verify.add_argument("--coverage-files", action="store_true",
                        help="also require one coverage-N.dat per shard")
    verify.add_argument("--every-file", action="store_true",
                        help="also require that the shards loaded every test file of tests/ once")
    merge = sub.add_parser("merge", help="fold measured durations into a durations file")
    merge.add_argument("directories", type=Path, nargs="+")
    merge.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        parts = _load_dir(args.directory, "ids-*.json")
        problems = verify_partition(parts, args.count)
        statuses = {int(p.stem.removeprefix("status-")): p.read_text(encoding="utf-8").strip()
                    for p in args.directory.glob("status-*.txt")}
        problems += verify_statuses(statuses, args.count)
        if args.every_file:
            problems += verify_every_file(parts)
        if args.coverage_files:
            problems += [f"shard {i} uploaded no coverage-{i}.dat"
                         for i in range(1, args.count + 1)
                         if not (args.directory / f"coverage-{i}.dat").is_file()]
        for problem in problems:
            print(f"::error::{problem}")
        if problems:
            return 1
        of = parts if "files" in parts[0] else parts[:1]
        total, before = (sum(p.get(key, 0) for p in of) for key in ("all_total", "passed_before"))
        print(f"{args.count} shards ran {total} tests, each exactly once. "
              f"{before} passed earlier + {total} now = {before + total} selected.")
        return 0
    measured: dict[str, float] = {}
    for directory in args.directories:
        for table in _load_dir(directory, "durations-*.json"):
            measured.update(table)
    args.out.write_text(json.dumps(merge_durations(measured), indent=0, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(f"{args.out}: {len(measured)} tests measured")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
