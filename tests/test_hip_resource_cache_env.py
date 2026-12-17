"""The GGUF worker sets GPU_RESOURCE_CACHE_SIZE=0 for the HIP runtime on
Windows before the runtime loads, keeps a user's own value, and leaves other
backends and platforms alone."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._worker import (
    HIP_RESOURCE_CACHE_ENV,
    GgufWorker,
    set_hip_runtime_env,
)


class _Dir:
    def __init__(self, names):
        self._names = names

    def glob(self, pattern):
        from fnmatch import fnmatch
        from pathlib import PurePath
        return [PurePath(n) for n in self._names if fnmatch(n, pattern)]


def _clear_with_restore(monkeypatch):
    """Removes the variable for the test; ``monkeypatch.undo`` then puts back
    its state from before, also removing it when it was absent and the test
    set it."""
    monkeypatch.setenv(HIP_RESOURCE_CACHE_ENV, "x")
    monkeypatch.delenv(HIP_RESOURCE_CACHE_ENV)


@pytest.fixture
def hip_windows(monkeypatch):
    _clear_with_restore(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: _Dir(["ggml-base.dll", "ggml-hip.dll"]))
    return monkeypatch


def test_the_hip_runtime_on_windows_gets_its_resource_cache_switched_off(hip_windows):
    import os
    assert set_hip_runtime_env() is True
    assert os.environ[HIP_RESOURCE_CACHE_ENV] == "0"


def test_a_value_the_user_set_is_kept(hip_windows):
    import os
    hip_windows.setenv(HIP_RESOURCE_CACHE_ENV, "512")
    assert set_hip_runtime_env() is False
    assert os.environ[HIP_RESOURCE_CACHE_ENV] == "512"


def test_another_backend_is_left_alone(hip_windows):
    import os
    hip_windows.setattr(_loader, "runtime_binary_dir", lambda: _Dir(["ggml-base.dll", "ggml-vulkan.dll"]))
    assert set_hip_runtime_env() is False
    assert HIP_RESOURCE_CACHE_ENV not in os.environ


def test_other_platforms_are_left_alone(hip_windows):
    import os
    hip_windows.setattr(sys, "platform", "linux")
    assert set_hip_runtime_env() is False
    assert HIP_RESOURCE_CACHE_ENV not in os.environ


def test_nothing_is_set_once_the_runtime_is_loaded(hip_windows):
    import os
    hip_windows.setattr(_loader, "_loaded_lib", object())
    assert set_hip_runtime_env() is False
    assert HIP_RESOURCE_CACHE_ENV not in os.environ


def test_a_failing_backend_check_sets_nothing_and_does_not_raise(hip_windows):
    import os

    def boom():
        raise OSError("no runtime dir")
    hip_windows.setattr(_loader, "runtime_binary_dir", boom)
    assert set_hip_runtime_env() is False
    assert HIP_RESOURCE_CACHE_ENV not in os.environ


def test_the_worker_load_sets_it_before_the_runtime_loads(hip_windows, tmp_path):
    import os

    # The load imports this submodule after the package is replaced below, which
    # finds it only when it is already imported.
    import localm.inference.backends.llamacpp._mapped_pages  # noqa: F401
    seen = []
    w = GgufWorker(model_path=str(tmp_path / "m.gguf"), mmproj_path=None, n_ctx=4096,
                   n_gpu_layers=99, n_ctx_max=None, n_ctx_grow=4096, cancel_event=None)
    fake = MagicMock()
    fake.LlamaCpp.side_effect = RuntimeError("stop after load_lib")
    with patch("localm.inference.backends.llamacpp._loader.load_lib",
               side_effect=lambda: seen.append(os.environ.get(HIP_RESOURCE_CACHE_ENV))), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}), \
         pytest.raises(RuntimeError, match="stop after load_lib"):
        w.load()
    assert seen == ["0"]


def test_an_empty_value_the_user_set_is_kept(hip_windows):
    import os
    hip_windows.setenv(HIP_RESOURCE_CACHE_ENV, "")
    assert set_hip_runtime_env() is False
    assert os.environ[HIP_RESOURCE_CACHE_ENV] == ""


def test_no_resolved_runtime_folder_sets_nothing(hip_windows):
    import os
    hip_windows.setattr(_loader, "runtime_binary_dir", lambda: None)
    assert set_hip_runtime_env() is False
    assert HIP_RESOURCE_CACHE_ENV not in os.environ


def test_a_real_runtime_folder_with_the_hip_library_is_recognised(hip_windows, tmp_path):
    import os
    for name in ("ggml-base.dll", "ggml-hip.dll", "llama.dll"):
        (tmp_path / name).write_bytes(b"")
    hip_windows.setattr(_loader, "runtime_binary_dir", lambda: tmp_path)
    assert set_hip_runtime_env() is True
    assert os.environ[HIP_RESOURCE_CACHE_ENV] == "0"


def test_the_fixture_removes_a_value_the_code_under_test_set():
    import os
    saved = os.environ.pop(HIP_RESOURCE_CACHE_ENV, None)
    try:
        mp = pytest.MonkeyPatch()
        _clear_with_restore(mp)
        os.environ[HIP_RESOURCE_CACHE_ENV] = "0"
        mp.undo()
        assert HIP_RESOURCE_CACHE_ENV not in os.environ
    finally:
        if saved is not None:
            os.environ[HIP_RESOURCE_CACHE_ENV] = saved
