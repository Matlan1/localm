# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which builds the list of setup holds on each platform.

Every setup variant shows the rows of ``setup_spec.backend_rows``: each backend
setup-llama has a build of for that OS and CPU architecture, then "own",
numbered without gaps.
"""

from __future__ import annotations

import pytest

from localm import hwdetect, setup_spec


def _entries(monkeypatch, plat, arch):
    monkeypatch.setattr(hwdetect.sys, "platform", plat)
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
    return [r for r in setup_spec.backend_rows(hwdetect.Detection()) if r.key]


@pytest.mark.parametrize("plat, arch, offered", [
    ("linux", "x64", ["vulkan", "cuda", "hip", "sycl", "cpu"]),
    ("linux", "arm64", ["vulkan", "cuda", "cpu"]),
    ("linux", "s390x", ["cpu"]),
    ("win32", "x64", ["vulkan", "cuda", "hip", "amd-rocm", "sycl", "cpu"]),
    ("win32", "arm64", ["vulkan", "cuda", "cpu"]),
    ("darwin", "arm64", ["metal", "cpu"]),
    ("darwin", "x64", ["cpu"]),
])
def test_each_platform_lists_only_the_backends_it_has_a_build_of(monkeypatch, plat, arch, offered):
    rows = _entries(monkeypatch, plat, arch)
    assert sorted(r.key for r in rows[:-1]) == sorted(offered) and rows[-1].key == "own"
    assert [r.number for r in rows] == [str(i) for i in range(1, len(rows) + 1)]
    assert setup_spec.backend_hint(plat, arch) == "|".join(offered)


def test_a_platform_with_no_build_has_a_placeholder_hint(monkeypatch):
    assert setup_spec.backend_hint("linux", "riscv64") == "backend"
    assert [r.key for r in _entries(monkeypatch, "linux", "riscv64")] == ["own"]
