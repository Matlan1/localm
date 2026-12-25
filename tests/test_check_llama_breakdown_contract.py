# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/check_llama_breakdown_contract.py: which differences between the planned
and the real compute buffers it lets pass."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_llama_breakdown_contract.py"
_spec = importlib.util.spec_from_file_location("check_llama_breakdown_contract", _PATH)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

MIB = 1024 ** 2


WIDE = check.embedding_block(4096, 2048)


def _problems(real, planned, block=WIDE):
    return check.compute_problems({k: int(v * MIB) for k, v in real.items()},
                                  {k: int(v * MIB) for k, v in planned.items()}, block)


@pytest.mark.parametrize("real, planned, block", [
    ({"Vulkan0": 544.06, "Vulkan_Host": 160.08}, {"Vulkan0": 544.06, "Vulkan_Host": 160.08}, WIDE),
    ({"Vulkan0": 320.0, "Vulkan_Host": 192.08}, {"Vulkan0": 416.06, "Vulkan_Host": 160.08}, WIDE),
    ({"Vulkan0": 80.0, "Vulkan_Host": 56.08}, {"Vulkan0": 112.06, "Vulkan_Host": 48.08},
     check.embedding_block(1024, 2048)),
    ({"MTL0": 0.63, "CPU": 9.77}, {"MTL0": 0.75, "CPU": 9.64}, check.embedding_block(64, 512)),
])
def test_an_exact_plan_and_the_mixed_rows_counted_on_the_device_pass(real, planned, block):
    assert _problems(real, planned, block) == []


@pytest.mark.parametrize("real, planned, said", [
    ({"Vulkan0": 320.0}, {"Vulkan0": 319.0}, "Vulkan0"),
    ({"Vulkan0": 320.0}, {"Vulkan0": 417.0}, "Vulkan0"),
    ({"Vulkan0": 320.0}, {}, "Vulkan0"),
    ({"Vulkan_Host": 192.0}, {"Vulkan_Host": 193.0}, "Vulkan_Host"),
    ({"Vulkan_Host": 192.0}, {"Vulkan_Host": 159.0}, "Vulkan_Host"),
    ({"CPU": 192.0}, {"CPU": 193.0}, "CPU"),
])
def test_any_other_difference_is_a_problem(real, planned, said):
    found = _problems(real, planned)
    assert len(found) == 1 and found[0].startswith(f"{said} compute: real creation ")
