# SPDX-License-Identifier: AGPL-3.0-or-later
"""A GPU load keeps the weights it holds in system RAM in the GPU backend's
pinned host buffer unless the user turns on gguf_unpin_host_weights or the
load's pin plan pins less than all of them (pin_expert_layers). The only localm
code that names no_host is the llama_model_params layout and the opt-in path
(backend -> worker -> LlamaCpp); the backend never sets no_host from RAM, mmap
or a VRAM budget."""

import ast
from pathlib import Path

import localm

ROOT = Path(localm.__file__).parent
BACKENDS = ROOT / "inference" / "backends"
LAYOUT = BACKENDS / "llamacpp" / "_structs.py"
LLAMA = BACKENDS / "llamacpp" / "llama.py"
WORKER = BACKENDS / "llamacpp" / "_worker.py"
RUNNER = BACKENDS / "llamacpp" / "_runner.py"
GGUF = BACKENDS / "gguf.py"
OPT_IN_PATH = {LAYOUT, LLAMA, WORKER, RUNNER, GGUF}
SETTING = "gguf_unpin_host_weights"
AUTOMATIC_INPUTS = ("ram", "mmap", "budget", "available", "vram", "free", "headroom", "margin")


def _naming_files():
    return {p for p in ROOT.rglob("*.py")
            if "no_host" in p.read_text(encoding="utf-8", errors="replace")}


def test_only_the_layout_and_the_opt_in_path_name_no_host():
    found = sorted(str(p.relative_to(ROOT)) for p in _naming_files() - OPT_IN_PATH)
    assert found == []


def test_the_layout_still_declares_the_field():
    assert "no_host" in LAYOUT.read_text(encoding="utf-8")


def _if_tests_enclosing_no_host(path):
    """The test expression of every `if` whose body names no_host."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tests = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and any(
                "no_host" in ast.unparse(stmt) for stmt in node.body):
            tests.append(ast.unparse(node.test))
    return tests


def test_the_backend_sets_no_host_only_from_the_setting():
    tests = _if_tests_enclosing_no_host(GGUF)
    assert tests, "gguf.py no longer passes no_host to the worker"
    for test in tests:
        assert SETTING in test, test
        assert not any(word in test.lower() for word in AUTOMATIC_INPUTS), test


def test_the_worker_and_llamacpp_set_no_host_only_from_their_argument():
    for path in (WORKER, LLAMA):
        for test in _if_tests_enclosing_no_host(path):
            assert test in {"self.no_host", "no_host", "hasattr(mp, 'no_host')",
                            "no_host or pin_expert_layers is not None",
                            "n_cpu_moe > 0"}, (path.name, test)


def test_no_host_is_assigned_only_from_the_argument_or_true_under_the_flag():
    for path in OPT_IN_PATH - {LAYOUT}:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "no_host":
                    assigned = (path.name, ast.unparse(node))
                    assert assigned in {(WORKER.name, "self.no_host = bool(no_host)"),
                                        (LLAMA.name, "mp.no_host = True")}, assigned
