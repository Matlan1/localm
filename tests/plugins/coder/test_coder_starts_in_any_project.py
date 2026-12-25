# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder starts whatever a project folder holds. ``_start_twice`` constructs
the real Agent twice in a session mode that keeps the project map on disk, so the
second start reads the map the first one saved. The other tests cover the reading
of one file and the saved map on their own."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import pytest

from localm.audit import SessionMode
from localm.plugins.coder import indexer
from localm.plugins.coder.indexer import ProjectMap, _extract_call_sites, _extract_symbols

RUST = b"pub fn add(a: i32, b: i32) -> i32 { a + b }\nfn main() { add(1, 2); }\n"
ODD = "caf\udce9"     # the byte E9 in a file name, as Python reads it on Linux


@pytest.fixture
def home(tmp_path, monkeypatch):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home_dir))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home_dir)
    monkeypatch.setattr(cfg, "MODELS_DIR", home_dir / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home_dir / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home_dir / "registry.json")
    return home_dir


@pytest.fixture
def project(home, tmp_path):
    p = tmp_path / "project"
    p.mkdir()
    (p / "good.py").write_text("def good():\n    pass\n", encoding="utf-8")
    return p


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


def _start(cwd: Path):
    """A started coder: (agent, the map as the model gets it)."""
    from localm.plugins.coder.agent import Agent
    agent = Agent(_StubBackend(), cwd=cwd, mode=SessionMode.LOG)
    agent._system_prompt.encode("utf-8")
    return agent, agent._project_map.to_context_string()


def _start_twice(cwd: Path) -> str:
    _agent, first = _start(cwd)
    agent, second = _start(cwd)
    assert agent._project_map.from_cache is True
    for shown in (first, second):
        assert "good.py" in shown and "- good" in shown
        shown.encode("utf-8")
    return second


def _row(shown: str, name: str) -> str:
    rows = [line for line in shown.splitlines() if line.strip().startswith(name)]
    assert len(rows) == 1, shown
    return rows[0]


@contextlib.contextmanager
def _denied(path: Path):
    """*path* exists and the system refuses to open it."""
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.restype = ctypes.c_void_p
        # Read and write access, shared with nobody, an existing file.
        handle = kernel32.CreateFileW(str(path), 0xC0000000, 0, None, 3, 0, None)
        assert handle not in (None, ctypes.c_void_p(-1).value), ctypes.get_last_error()
        try:
            yield
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
        return
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    mode = path.stat().st_mode
    path.chmod(0)
    try:
        yield
    finally:
        path.chmod(mode)


def _link(link: Path, target) -> None:
    try:
        link.symlink_to(target)
    except OSError as e:
        pytest.skip(f"no symbolic links here: {e}")


# ---------------------------------------------------------------------------
#  Rust
# ---------------------------------------------------------------------------

def test_starts_in_a_rust_project(project):
    (project / "main.rs").write_bytes(RUST)
    assert "- add, main" in _row(_start_twice(project), "main.rs")


def test_starts_over_the_map_that_0_3_6_saved_for_a_rust_project(project):
    """The file below is what 0.3.6 wrote for this project: names as pairs. The
    file on disk has not changed since, so nothing else makes the map look again."""
    from localm.plugins.coder.agent.checkpoint import _project_map_path_for
    (project / "main.rs").write_bytes(RUST)
    st, good = (project / "main.rs").stat(), (project / "good.py").stat()
    saved = _project_map_path_for(project)
    saved.parent.mkdir(parents=True)
    saved.write_text(json.dumps({
        "version": 1, "root": str(project), "cached_at": time.time(),
        "truncated": False, "files_capped": False, "walk_capped": False, "unindexed": [],
        "files": [
            {"path": "good.py", "lang": "python", "lines": 2, "symbols": ["good"],
             "mtime": good.st_mtime, "size": good.st_size, "refs": []},
            {"path": "main.rs", "lang": "rust", "lines": 2,
             "symbols": [["add", ""], ["", "main"]],
             "mtime": st.st_mtime, "size": st.st_size, "refs": []},
        ]}), encoding="utf-8")

    agent, shown = _start(project)
    assert agent._project_map.from_cache is False
    assert "- add, main" in _row(shown, "main.rs")
    assert "- add, main" in _row(_start_twice(project), "main.rs")


def test_a_saved_map_with_names_that_are_no_text_is_not_used(tmp_path):
    (tmp_path / "main.rs").write_bytes(RUST)
    cache = tmp_path / ".cache" / "map.json"
    ProjectMap.build(tmp_path, cache_path=cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["files"][0]["symbols"] = [["add", ""], ["", "main"]]
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert ProjectMap.load_cached_and_reconcile(tmp_path, cache) is None


@pytest.mark.parametrize("version", [1, 2])
def test_a_map_saved_by_an_earlier_version_is_not_used(tmp_path, version):
    (tmp_path / "main.rs").write_bytes(RUST)
    cache = tmp_path / ".cache" / "map.json"
    ProjectMap.build(tmp_path, cache_path=cache)
    assert ProjectMap.load_cached_and_reconcile(tmp_path, cache) is not None
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["version"] = version
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert ProjectMap.load_cached_and_reconcile(tmp_path, cache) is None


@pytest.mark.parametrize("line", [
    "fn run() {}", "pub fn run() {}", "async fn run() {}", "pub async fn run() {}",
    "pub(crate) fn run() {}", "pub(in crate::a) fn run() {}", "const fn run() {}",
    "pub unsafe fn run() {}", 'pub unsafe extern "C" fn run() {}', "extern fn run() {}",
])
def test_every_form_of_a_rust_function_is_a_definition_and_no_call(line):
    assert _extract_symbols(line + "\n", "rust") == ["run"]
    assert _extract_call_sites(line + "\n    run();\n", "rust") == [("run", 2)]


@pytest.mark.parametrize("word", ["async", "const", "unsafe", "extern"])
def test_the_rust_pattern_stays_fast_on_a_file_of_keywords(word):
    text = f"{word}\n" * 40_000
    start = time.perf_counter()
    assert _extract_symbols(text, "rust") == []
    assert time.perf_counter() - start < 5


# ---------------------------------------------------------------------------
#  Every language
# ---------------------------------------------------------------------------

SOURCES = {
    ".py": ("async def one():\n    pass\nclass Two:\n    pass\n", ["one", "Two"]),
    ".js": ("export async function one() {}\nclass Two {}\n", ["one", "Two"]),
    ".jsx": ("export const One = () => null\nfunction two() {}\n", ["two", "One"]),
    ".ts": ("export function one() {}\nexport class Two {}\n", ["one", "Two"]),
    ".tsx": ("export function One() {}\nconst two = async () => 1\n", ["One", "two"]),
    ".go": ("func one() {}\nfunc (s *Srv) Two() {}\n", ["one", "Two"]),
    ".rs": ("fn one() {}\npub async fn two() {}\n", ["one", "two"]),
    ".java": ("class A {\n  public void one() {}\n  static int two() {}\n}\n", ["one", "two"]),
    ".cs": ("class A {\n  public void One() {}\n  static bool Two() {}\n}\n", ["One", "Two"]),
    ".cpp": ("class One {};\nint two() { return 1; }\n", ["One"]),
    ".c": ("int one(void) { return 1; }\n", []),
    ".rb": ("def one\nend\nclass Two\nend\n", ["one", "Two"]),
    ".php": ("<?php\nfunction one() {}\nclass Two {}\n", ["one", "Two"]),
    ".swift": ("func one() {}\nclass Two {}\n", ["one", "Two"]),
    ".kt": ("fun one() {}\nclass Two\n", ["Two"]),
    ".lua": ("function one() end\n", ["one"]),
    ".sh": ("function one() { :; }\ntwo() { :; }\n", ["one"]),
    ".bash": ("function one() { :; }\n", ["one"]),
    ".pyi": ("def one() -> None: ...\nclass Two: ...\n", ["one", "Two"]),
    ".mjs": ("export function one() {}\n", ["one"]),
    ".cjs": ("function one() {}\n", ["one"]),
    ".mts": ("export class One {}\n", ["One"]),
    ".cts": ("function one() {}\n", ["one"]),
    ".h": ("int one(void);\n", []),
    ".cc": ("class One {};\n", ["One"]),
    ".cxx": ("class One {};\n", ["One"]),
    ".hpp": ("class One {};\n", ["One"]),
    ".hh": ("class One {};\n", ["One"]),
    ".hxx": ("class One {};\n", ["One"]),
    ".kts": ("class One\n", ["One"]),
    ".fs": ("let one x = x\n", []),
    ".rake": ("def one\nend\n", ["one"]),
    ".gemspec": ("def one\nend\n", ["one"]),
    ".scala": ("class One\n", ["One"]),
}


def test_there_is_a_source_for_every_language_the_map_knows():
    assert set(SOURCES) == set(indexer._SYMBOL_LANGS)


@pytest.mark.parametrize("ext", sorted(SOURCES))
def test_a_file_of_every_language_gets_its_line(tmp_path, ext):
    text, names = SOURCES[ext]
    (tmp_path / f"file{ext}").write_text(text, encoding="utf-8")
    pm = ProjectMap.build(tmp_path)
    assert pm.files[0].symbols == names
    row = _row(pm.to_context_string(), f"file{ext}")
    assert "(not read)" not in row
    assert all(name in row for name in names)


# ---------------------------------------------------------------------------
#  One file at fault costs one line
# ---------------------------------------------------------------------------

def test_a_file_our_own_code_fails_on_costs_only_its_names(project, monkeypatch, caplog):
    """The extractor returns pairs instead of names."""
    (project / "main.rs").write_bytes(RUST)
    with monkeypatch.context() as broken:
        broken.setattr(indexer, "_extract_symbols_rust", lambda text: re.findall(
            r"^pub\s+fn\s+(\w+)|^fn\s+(\w+)", text, re.MULTILINE))
        for _start_number in (1, 2):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="localm"):
                _agent, shown = _start(project)
            assert "main.rs (not read)" in _row(shown, "main.rs")
            assert "- good" in _row(shown, "good.py")
            said = [r.getMessage() for r in caplog.records if "project map" in r.getMessage()]
            assert len(said) == 1 and "'main.rs'" in said[0] and "TypeError" in said[0]
    # The next start with the extractor repaired finds the names again.
    assert "- add, main" in _row(_start(project)[1], "main.rs")


def test_a_file_nobody_may_read_is_listed_by_name(project, caplog):
    secret = project / "locked.py"
    secret.write_text("def hidden():\n    pass\n", encoding="utf-8")
    with _denied(secret), caplog.at_level(logging.DEBUG, logger="localm"):
        assert "locked.py (not read)" in _row(_start_twice(project), "locked.py")
        said = [r for r in caplog.records if "'locked.py' could not be read" in r.getMessage()]
        assert said and all(r.levelno == logging.DEBUG for r in said)
    assert "- hidden" in _row(_start_twice(project), "locked.py")


@pytest.mark.skipif(sys.platform == "win32", reason="needs a folder without rights")
def test_a_folder_nobody_may_open_is_named_in_the_log(project, caplog):
    folder = project / "closed"
    folder.mkdir()
    with _denied(folder), caplog.at_level(logging.DEBUG, logger="localm"):
        _start_twice(project)
    assert any("folder" in r.getMessage() and "closed" in r.getMessage()
               and "could not be opened" in r.getMessage() for r in caplog.records)


def test_a_folder_that_became_a_file_takes_its_files_along(project):
    folder = project / "part"
    folder.mkdir()
    (folder / "gone.py").write_text("def gone():\n    pass\n", encoding="utf-8")
    assert "gone.py" in _start(project)[1]
    (folder / "gone.py").unlink()
    folder.rmdir()
    folder.write_text("now a file\n", encoding="utf-8")
    assert "gone.py" not in _start_twice(project)


# ---------------------------------------------------------------------------
#  .gitignore
# ---------------------------------------------------------------------------

def test_starts_with_a_gitignore_nobody_may_read(project, caplog):
    ignore = project / ".gitignore"
    ignore.write_text("*.log\n", encoding="utf-8")
    with _denied(ignore):
        for _start_number in (1, 2):
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="localm"):
                _agent, shown = _start(project)
            assert "- good" in _row(shown, "good.py")
            assert len([r for r in caplog.records if ".gitignore" in r.getMessage()]) == 1


def test_starts_with_a_folder_named_gitignore(project):
    (project / ".gitignore").mkdir()
    _start_twice(project)


# ---------------------------------------------------------------------------
#  Links, pipes and names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["loop.py", "loopfolder"])
def test_starts_with_a_link_that_points_to_itself(project, name):
    _link(project / name, name)
    assert name not in _start_twice(project)


def test_a_link_out_of_the_project_stays_out_on_the_second_start(project, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("def outside_name():\n    pass\n", encoding="utf-8")
    _start(project)
    _link(project / "link.py", outside)
    shown = _start_twice(project)
    assert "link.py" not in shown and "outside_name" not in shown


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("name", ["pipe", ".gitignore"])
def test_a_named_pipe_does_not_hold_up_the_start(project, name):
    import signal

    class _Waiting(BaseException):
        """No ``except Exception`` or ``except OSError`` in the product catches it."""

    def _too_long(*_args):
        raise _Waiting("the coder waits for the pipe")

    _start(project)
    os.mkfifo(project / name)
    before = signal.signal(signal.SIGALRM, _too_long)
    signal.alarm(20)
    try:
        shown = _start_twice(project)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
    assert not any(line.strip().startswith("pipe") for line in shown.splitlines())


def test_starts_with_a_file_name_that_is_not_valid_text(project):
    try:
        (project / f"{ODD}.py").write_text("def odd():\n    pass\n", encoding="utf-8")
    except OSError as e:
        pytest.skip(f"this file system refuses the name: {e}")
    assert "- odd" in _row(_start_twice(project), "caf?.py")


def test_starts_in_a_folder_whose_name_is_not_valid_text(home, tmp_path):
    folder = tmp_path / ODD
    try:
        folder.mkdir()
    except OSError as e:
        pytest.skip(f"this file system refuses the name: {e}")
    (folder / "good.py").write_text("def good():\n    pass\n", encoding="utf-8")
    _start_twice(folder)
    from localm.plugins.coder.episodes import EpisodeStore
    EpisodeStore(folder)


def test_a_valid_folder_name_keeps_its_saved_files(tmp_path):
    """The two names a project's saved files go by, computed the way 0.3.6 did."""
    import hashlib
    from localm.plugins.coder.agent.checkpoint import _project_digest
    from localm.plugins.coder.episodes import _key_for
    folder = tmp_path / "proj\u00e9"
    folder.mkdir()
    full = str(folder.resolve())
    assert _project_digest(folder) == hashlib.sha256(
        os.path.normcase(full).encode("utf-8")).hexdigest()[:16]
    assert _key_for(folder) == hashlib.sha1(full.encode("utf-8")).hexdigest()[:16]
