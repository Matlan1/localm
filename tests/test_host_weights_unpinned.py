# SPDX-License-Identifier: AGPL-3.0-or-later
"""On Windows, a GPU load that reads its weights into memory keeps the weights
it holds in system RAM in plain memory (llama_model_params.no_host), not in the
GPU backend's pinned host buffer, which counts toward the process's non-local
video memory budget and cannot be paged. Every other load keeps the runtime's
default."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.llamacpp import llama as llama_mod
from localm.inference.backends.llamacpp.llama import LlamaCpp


def _no_host(monkeypatch, platform, n_gpu_layers, use_mmap):
    monkeypatch.setattr(sys, "platform", platform)
    seen = {}
    api = MagicMock()
    api.llama_model_default_params.return_value = SimpleNamespace(
        main_gpu=0, n_gpu_layers=0, use_mmap=True, devices=None, split_mode=1,
        tensor_split=None, no_host=False)
    api.llama_context_default_params.return_value = MagicMock()

    def load(path, mp):
        seen["no_host"] = mp.no_host
        seen["use_mmap"] = mp.use_mmap
        return None
    api.llama_model_load_from_file.side_effect = load
    with patch.object(llama_mod, "api", api), \
            patch("localm.discover.apply_main_gpu"), \
            patch("localm.discover.apply_gpu_split", return_value=None), \
            patch("localm.discover.apply_gpu_devices", return_value=None), \
            pytest.raises(RuntimeError, match="Failed to load model"):
        LlamaCpp("m.gguf", n_ctx=512, n_gpu_layers=n_gpu_layers, use_mmap=use_mmap, verbose=True)
    return seen


def test_a_windows_gpu_load_read_into_memory_keeps_host_weights_unpinned(monkeypatch):
    seen = _no_host(monkeypatch, "win32", 99, False)
    assert seen == {"no_host": True, "use_mmap": False}


@pytest.mark.parametrize("platform,n_gpu_layers,use_mmap", [
    ("win32", 99, None), ("win32", 99, True), ("win32", 0, False), ("linux", 99, False)])
def test_every_other_load_keeps_the_runtime_default(monkeypatch, platform, n_gpu_layers,
                                                    use_mmap):
    assert _no_host(monkeypatch, platform, n_gpu_layers, use_mmap)["no_host"] is False
