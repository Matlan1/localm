# SPDX-License-Identifier: AGPL-3.0-or-later
"""The C++ headers localm gives the AMD HIP runtime compiler on Windows.

MIOpen compiles some kernels at run time with hipRTC; their sources include
<type_traits>, <utility>, <limits> and <initializer_list>, which the compiler
finds on Windows only in a Visual Studio installation. localm.config puts
localm/hiprtc_include on CPLUS_INCLUDE_PATH of every localm process (Windows
only), and user_command_env takes it out again for the user's own commands.
The hipRTC tests compile for real with the ROCm SDK's hiprtc DLL and skip where
that SDK is not installed."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from localm import config, hiprtc_std

_VAR = hiprtc_std.ENV_VAR
_MARK = hiprtc_std.MARKER
_DIR = str(hiprtc_std.HEADER_DIR)


def _norm(p) -> str:
    return os.path.normcase(os.path.normpath(str(p)))


def test_the_header_folder_ships_every_header():
    assert hiprtc_std.header_dir_problem() is None
    assert sorted(p.name for p in hiprtc_std.HEADER_DIR.iterdir()) == sorted(hiprtc_std.HEADERS)


@pytest.mark.parametrize("name", hiprtc_std.HEADERS)
def test_each_header_uses_a_reachable_real_header_before_its_own(name):
    text = (hiprtc_std.HEADER_DIR / name).read_text(encoding="utf-8")
    code = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("//")]
    assert code[:3] == ["#pragma once", f"#if __has_include_next(<{name}>)", f"#include_next <{name}>"]
    assert code[3] == "#else" and code[-1] == "#endif"
    assert text.isascii()


def test_windows_appends_the_folder_and_records_it():
    env = hiprtc_std.contained_env({"KEEP": "1"}, platform="win32")
    assert env == {"KEEP": "1", _VAR: _DIR, _MARK: _DIR}


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_platforms_are_left_unchanged(platform):
    assert hiprtc_std.contained_env({"KEEP": "1"}, platform=platform) == {"KEEP": "1"}
    assert hiprtc_std.contained_env({_VAR: "/mine"}, platform=platform) == {_VAR: "/mine"}


@pytest.mark.parametrize("mine", [r"C:\mine", r"C:\a;C:\b", "C:\\mine;"])
def test_a_user_value_stays_in_front(mine):
    env = hiprtc_std.contained_env({_VAR: mine}, platform="win32")
    assert env[_VAR].startswith(mine)
    assert env[_VAR].split(";")[-1] == _DIR
    assert env[_VAR].count(_DIR) == 1
    assert env[_MARK] == _DIR


def test_applying_twice_adds_the_folder_once():
    once = hiprtc_std.contained_env({}, platform="win32")
    assert hiprtc_std.contained_env(once, platform="win32") == once


def test_another_installs_entry_is_replaced_not_kept():
    other = r"C:\other\localm\hiprtc_include"
    env = hiprtc_std.contained_env({_VAR: rf"C:\mine;{other}", _MARK: other}, platform="win32")
    assert env == {_VAR: rf"C:\mine;{_DIR}", _MARK: _DIR}


def test_a_missing_header_leaves_the_environment_alone_and_warns(tmp_path, capsys):
    for name in hiprtc_std.HEADERS[:-1]:
        (tmp_path / name).write_text("#pragma once\n", encoding="utf-8")
    hiprtc_std._warned.clear()
    env = hiprtc_std.contained_env({"KEEP": "1"}, platform="win32", folder=tmp_path)
    assert env == {"KEEP": "1"}
    err = capsys.readouterr().err
    assert "WARNING" in err and hiprtc_std.HEADERS[-1] in err


def test_a_folder_with_the_list_separator_is_not_used(tmp_path, capsys):
    folder = tmp_path / "a;b"
    folder.mkdir()
    for name in hiprtc_std.HEADERS:
        (folder / name).write_text("#pragma once\n", encoding="utf-8")
    hiprtc_std._warned.clear()
    assert hiprtc_std.contained_env({}, platform="win32", folder=folder) == {}
    assert "';'" in capsys.readouterr().err


@pytest.mark.parametrize("base, expected", [
    ({_VAR: _DIR, _MARK: _DIR, "KEEP": "1"}, {"KEEP": "1"}),
    ({_VAR: rf"C:\mine;{_DIR}", _MARK: _DIR}, {_VAR: r"C:\mine"}),
    ({_VAR: r"C:\mine", _MARK: _DIR}, {_VAR: r"C:\mine"}),
    ({_VAR: r"C:\mine"}, {_VAR: r"C:\mine"}),
    ({_MARK: _DIR}, {}),
])
def test_without_removes_only_what_localm_added(base, expected):
    assert hiprtc_std.without(dict(base)) == expected


def test_a_users_own_command_never_sees_the_folder(monkeypatch):
    for key, value in hiprtc_std.contained_env({_VAR: r"C:\mine"}, platform="win32").items():
        if key in (_VAR, _MARK):
            monkeypatch.setenv(key, value)
    env = config.user_command_env()
    assert _MARK not in env
    assert env[_VAR] == r"C:\mine"
    monkeypatch.setenv(_VAR, _DIR)
    assert _VAR not in config.user_command_env()


def test_a_coder_shell_command_runs_without_the_folder(monkeypatch, tmp_path):
    from localm.plugins.coder.tools import base as tools_base
    for key, value in hiprtc_std.contained_env({}, platform="win32").items():
        if key in (_VAR, _MARK):
            monkeypatch.setenv(key, value)
    code = f"import json, os; print(json.dumps([os.environ.get({_VAR!r}), os.environ.get({_MARK!r})]))"
    result = tools_base.run_subprocess([sys.executable, "-c", code], tmp_path, timeout=60)
    assert result.ok, (result.stdout, result.stderr, result.error)
    assert json.loads(str(result.stdout)) == [None, None]


def test_importing_localm_config_applies_it_to_the_process_and_its_children(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in (_VAR, _MARK)}
    env.update({"LOCALM_HOME": str(tmp_path / "data"),
                "PYTHONPATH": str(Path(config.__file__).resolve().parents[1])})
    child = f"import os; print(os.environ.get({_VAR!r}))"
    code = ("import localm.config, subprocess, sys\n"
            f"r = subprocess.run([sys.executable, '-c', {child!r}], capture_output=True, text=True)\n"
            "print(r.stdout.strip())\n")
    proc = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    if sys.platform == "win32":
        assert _norm(proc.stdout.strip()) == _norm(_DIR)
    else:
        assert proc.stdout.strip() == "None"


def _hiprtc_dll() -> Path | None:
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is None or not spec.submodule_search_locations:
        return None
    found = sorted((Path(list(spec.submodule_search_locations)[0]) / "bin").glob("hiprtc0*.dll"))
    return found[0] if found else None


_COMPILE = textwrap.dedent("""
    import ctypes, os, sys
    dll, src = sys.argv[1], open(sys.argv[2]).read()
    os.add_dll_directory(os.path.dirname(dll))
    rtc = ctypes.CDLL(dll)
    prog = ctypes.c_void_p()
    assert rtc.hiprtcCreateProgram(ctypes.byref(prog), src.encode(), b"k.cpp", 0, None, None) == 0
    opts = (ctypes.c_char_p * 1)(b"--offload-arch=gfx1100")
    rc = rtc.hiprtcCompileProgram(prog, 1, opts)
    n = ctypes.c_size_t()
    rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value + 1)
    rtc.hiprtcGetProgramLog(prog, log)
    print(rc)
    print(log.value.decode(errors="replace"))
""")

_KERNEL = textwrap.dedent("""
    #include <type_traits>
    #include <utility>
    #include <limits>
    #include <initializer_list>
    struct S { int a; float b; };
    template <class T> constexpr T&& fw(T&& t) { return std::forward<T>(t); }
    static_assert(std::is_same_v<std::conditional_t<true, int, float>, int>, "");
    static_assert(std::is_trivially_copyable_v<S> && std::is_pointer_v<int* const>, "");
    static_assert(std::is_same_v<std::remove_cv_t<const volatile int>, int>, "");
    static_assert(std::is_signed_v<int> && std::is_unsigned_v<unsigned> && !std::is_signed_v<S>, "");
    static_assert(std::is_same_v<std::decay_t<const int[3]>, const int*>, "");
    static_assert(std::numeric_limits<int>::max() == 2147483647, "");
    static_assert(std::numeric_limits<int>::min() == -2147483647 - 1, "");
    static_assert(std::numeric_limits<long long>::max() == 9223372036854775807LL, "");
    static_assert(std::numeric_limits<unsigned char>::max() == 255, "");
    static_assert(std::numeric_limits<float>::lowest() < -3.0e38f, "");
    static_assert(std::is_same_v<std::make_index_sequence<3>, std::index_sequence<0, 1, 2>>, "");
    extern "C" __global__ void k(int* p, float* f) {
        std::initializer_list<int> il = {1, 2, 3, 4};
        int s = 0;
        for (int v : il) s += v;
        int a = 5, b = 6;
        std::swap(a, b);
        p[0] = s + fw(a) + int(il.size());
        f[0] = std::numeric_limits<float>::infinity();
    }
""")


def _compile(tmp_path: Path, source: str, include_path: str | None) -> tuple[int, str]:
    dll = _hiprtc_dll()
    if dll is None or sys.platform != "win32":
        pytest.skip("the ROCm SDK hipRTC DLL (rocm-sdk-core, Windows) is not installed")
    (tmp_path / "k.cpp").write_text(source, encoding="utf-8")
    (tmp_path / "c.py").write_text(_COMPILE, encoding="utf-8")
    (tmp_path / "t").mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in (_VAR, _MARK, "INCLUDE", "CPATH")}
    env.update({"TEMP": str(tmp_path / "t"), "TMP": str(tmp_path / "t")})
    if include_path is not None:
        env[_VAR] = include_path
    proc = subprocess.run([sys.executable, "-I", str(tmp_path / "c.py"), str(dll), str(tmp_path / "k.cpp")],
                          env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    rc, _, log = proc.stdout.partition("\n")
    return int(rc), log


@pytest.mark.skipif(sys.platform != "win32", reason="hipRTC on Windows")
def test_hiprtc_cannot_find_the_cpp_library_without_the_folder(tmp_path):
    rc, log = _compile(tmp_path, _KERNEL, None)
    if rc == 0:
        pytest.skip("this machine's hipRTC reaches a C++ library of its own (Visual Studio)")
    assert re.search(r"'type_traits' file not found", log), log


@pytest.mark.skipif(sys.platform != "win32", reason="hipRTC on Windows")
def test_hiprtc_compiles_the_headers_device_kernels_use_with_the_folder(tmp_path):
    env = hiprtc_std.contained_env({}, platform="win32")
    rc, log = _compile(tmp_path, _KERNEL, env[_VAR])
    assert rc == 0, log


@pytest.mark.skipif(sys.platform != "win32", reason="hipRTC on Windows")
@pytest.mark.parametrize("order", ["ours_first", "real_first"])
def test_a_reachable_real_header_wins_over_the_folder(tmp_path, order):
    real = tmp_path / "real"
    real.mkdir()
    for name in hiprtc_std.HEADERS:
        (real / name).write_text(f"#pragma once\n#define REAL_{name.upper()} 1\n", encoding="utf-8")
    probe = "".join(f"#include <{n}>\n#if !REAL_{n.upper()}\n#error {n}\n#endif\n" for n in hiprtc_std.HEADERS)
    probe += 'extern "C" __global__ void k(int* p) { p[0] = 1; }\n'
    dirs = [_DIR, str(real)] if order == "ours_first" else [str(real), _DIR]
    rc, log = _compile(tmp_path, probe, ";".join(dirs))
    assert rc == 0, log
