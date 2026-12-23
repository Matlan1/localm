# SPDX-License-Identifier: AGPL-3.0-or-later
"""``LLAMA_CPP_LIB`` names the llama library or the folder it is in, whatever the
folder is called."""
import pytest

import localm.setup_llama as sl
from localm import config, runtime_location
from localm.inference.backends.llamacpp import _loader

FOLDERS = ["llama", "llama-b13361-bin-win-cuda-12.4-x64", "v1.2", ".hidden", "build.dll"]


@pytest.fixture
def env(monkeypatch):
    """No other runtime, nothing loaded and no warning given yet; sets the variable."""
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {})
    monkeypatch.setattr(runtime_location, "provisioned_lib_dir", lambda: None)
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_warned_explicit_lib", False)
    monkeypatch.setattr(_loader, "_last_explicit_lib_warning", None)
    return lambda path: monkeypatch.setenv("LLAMA_CPP_LIB", str(path))


def _library(folder, name=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name or _loader.lib_filename())
    path.write_bytes(b"")
    return path


@pytest.mark.parametrize("name", FOLDERS)
def test_the_folder_of_the_library_is_found(env, tmp_path, name):
    folder = _library(tmp_path / name).parent
    env(folder)
    assert _loader.runtime_binary_dir() == folder
    assert _loader.last_runtime_resolution_warning() is None


@pytest.mark.parametrize("name", FOLDERS)
def test_the_library_itself_is_found(env, tmp_path, name):
    library = _library(tmp_path / name)
    env(library)
    assert _loader.runtime_binary_dir() == library.parent
    assert _loader.last_runtime_resolution_warning() is None


@pytest.mark.parametrize("name, exists", [
    ("libllama.so.0", True), ("whatever.so", False), ("Other.DLL", False)])
def test_another_file_beside_the_library_names_its_folder(env, tmp_path, name, exists):
    folder = _library(tmp_path / "llama").parent
    env(_library(folder, name) if exists else folder / name)
    assert _loader.runtime_binary_dir() == folder


@pytest.mark.parametrize("name", FOLDERS)
def test_a_library_above_the_named_folder_is_not_used(env, tmp_path, monkeypatch, name):
    _library(tmp_path)
    folder = tmp_path / name
    folder.mkdir()
    env(folder)

    def loads(where):
        raise AssertionError(f"loads the library in {where}")

    monkeypatch.setattr(_loader, "_warn_if_not_bundled", loads)
    assert _loader.runtime_binary_dir() is None
    assert str(folder) in _loader.last_runtime_resolution_warning()
    with pytest.raises(RuntimeError, match="Cannot find"):
        _loader.load_lib()


@pytest.mark.parametrize("name", FOLDERS)
def test_the_runtime_in_use_is_the_one_the_variable_names(env, tmp_path, monkeypatch, name):
    folder = _library(tmp_path / name).parent
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: tmp_path / "installed")
    env(folder)
    use = sl.runtime_in_use()
    assert (use["dir"], use["source"]) == (str(folder), "LLAMA_CPP_LIB")
