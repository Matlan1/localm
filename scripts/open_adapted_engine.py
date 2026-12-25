# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opens the engines localm adapted to this older Linux, one library after the other.

    python scripts/open_adapted_engine.py text      # the Vulkan build of llama.cpp, fetched here
    python scripts/open_adapted_engine.py pictures  # the installed stable-diffusion.cpp runtimes

Run by .github/workflows/older-linux.yml. Exit 1 when a library was not adapted or does not
open, or when writing to the C++ streams does not crash without them being set up although a
library is recorded to need that."""

from __future__ import annotations

import ctypes
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def open_all(folder: Path, parts: list, set_up: bool) -> None:
    from localm import elf_deps
    if not set_up:
        elf_deps._streams.append(None)              # as if they were set up already
    elf_deps.open_cxx_library(folder)
    for part in parts:
        ctypes.CDLL(str(folder / f"lib{part}.so"), mode=ctypes.RTLD_GLOBAL)
        print(f"  {part} opened", flush=True)
    cxx = ctypes.CDLL("libstdc++.so.6")
    cout = ctypes.addressof(ctypes.c_char.in_dll(cxx, "_ZSt4cout"))
    write = cxx._ZStlsISt11char_traitsIcEERSt13basic_ostreamIcT_ES5_PKc      # cout << text
    write.argtypes, write.restype = [ctypes.c_void_p, ctypes.c_char_p], ctypes.c_void_p
    cxx._ZNSo5flushEv.argtypes = [ctypes.c_void_p]
    write(cout, b"  written through std::cout\n")
    cxx._ZNSo5flushEv(cout)


def check(folder: Path, parts: list) -> bool:
    """Whether every one of *parts* in *folder* opens in a process of its own."""
    from localm import elf_deps
    record = json.loads((folder / elf_deps.ADAPTED).read_text(encoding="utf-8"))
    print(f"{folder.name}: adapted for glibc {record['glibc']}, {len(record['files'])} files, "
          f"C++ streams: {record['streams']}", flush=True)

    def run(*how: str) -> int:
        return subprocess.run([sys.executable, __file__, "--open", str(folder), *how, *parts]).returncode
    good = run() == 0
    if record["streams"]:
        ended = run("--not-set-up")
        print(f"  without the streams set up it ends with {ended}")
        good = good and ended == -signal.SIGSEGV
    return good


def main(argv: list) -> int:
    if argv[0] == "--open":
        folder, rest = Path(argv[1]), argv[2:]
        open_all(folder, [p for p in rest if p != "--not-set-up"], "--not-set-up" not in rest)
        return 0
    if argv[0] == "text":
        from localm import setup_llama
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "vulkan"
            folder.mkdir()
            setup_llama._provision_backend("vulkan", folder, None, False)
            setup_llama._bundle_missing_native_deps(folder)
            return 0 if check(folder, ["ggml-base", "ggml-rpc", "ggml-vulkan"]) else 1
    from localm import elf_deps
    from localm.media.sdcpp import runtime
    found = [d for d in sorted(runtime.runtimes_root().iterdir()) if (d / elf_deps.ADAPTED).is_file()]
    return 0 if found and all([check(d, ["stable-diffusion"]) for d in found]) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
