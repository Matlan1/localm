# SPDX-License-Identifier: AGPL-3.0-or-later
"""A ComfyUI that localm starts sees the chosen GPUs and no other one.

ComfyUI core ships per-component GPU PLACEMENT - `SelectModelDevice` /
`SelectCLIPDevice` / `SelectVAEDevice` (`comfy_extras/nodes_multigpu.py`) - over the
cards it sees, so of several chosen cards all stay visible, the preferred one first.

The swap gate (`vram.decide_media_swap`) reads COMBINED free VRAM across the split; the
loader must agree about which card leads, or a 4 GB job "fits" in 2x4 GB combined, the
chat model is kept, and the media model OOMs on one 4 GB card.
"""

from __future__ import annotations

import pytest

import localm.config as cfg
from localm.media import managed_comfy as mc


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Throwaway LOCALM_HOME wired through both the lazy home_dir() and the
    import-frozen config module attrs, so load_config() and managed_comfy path
    resolution agree on the same tmp dir."""
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


def _fake_gpus(monkeypatch, *specs):
    """Patch list_gpus() to report the given (index, free_bytes) devices.

    Patched at its definition site in localm.discover so every caller
    (resolve_gpu_split's validation, the device chooser) sees the same fake box.

    Also pins non-Vulkan so resolve_gpu_split's membership validation actually runs,
    regardless of what native backend is provisioned in the ambient environment: on
    Vulkan, list_gpus() cannot see Vulkan-only devices, so resolve_gpu_split passes
    the configured indices through UNCHECKED.
    """
    import localm.discover as disc
    gpus = [{"index": i, "name": f"fake{i}", "free": free, "total": free * 2}
            for i, free in specs]
    monkeypatch.setattr(disc, "list_gpus", lambda **kw: list(gpus))
    monkeypatch.setattr(disc, "_native_gpu_index_space_is_opaque", lambda: False)
    return gpus


GB = 1024 ** 3


def _flag(cmd: str, name: str):
    """The value passed to --<name> in a launch command, or None."""
    parts = cmd.split()
    for i, p in enumerate(parts):
        if p == f"--{name}":
            return parts[i + 1] if i + 1 < len(parts) else ""
        if p.startswith(f"--{name}="):
            return p.split("=", 1)[1]
    return None


def _visible(monkeypatch):
    """CUDA_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES of the ComfyUI process."""
    from localm.media import comfy_client
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("localm.card_code.nvidia_ids", lambda: {})
    env = comfy_client.comfy_child_env()
    return env.get("CUDA_VISIBLE_DEVICES"), env.get("HIP_VISIBLE_DEVICES")


@pytest.mark.parametrize("config, visible", [
    # Card 1 has more free VRAM, so of the chosen two it leads.
    ({"gpu_split_indices": [0, 1], "gpu_split_ratios": [0.5, 0.5]}, "1,0"),
    ({"main_gpu_index": 1}, "1"),
    ({"gpu_split_indices": [2]}, "2"),
    ({}, None),
])
@pytest.mark.parametrize("target", ["own", "external"])
def test_comfyui_sees_the_chosen_cards_the_preferred_one_first(home, monkeypatch, config, visible, target):
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB), (2, 5 * GB))
    cfg.save_config({**config, "comfy_target": target})
    assert _visible(monkeypatch) == (visible, visible)


@pytest.mark.parametrize("config", [{}, {"gpu_split_indices": [0, 1]}, {"main_gpu_index": 1}])
def test_the_launch_command_names_no_card(home, monkeypatch, config):
    """ComfyUI rewrites CUDA_VISIBLE_DEVICES for --default-device and --cuda-device, which
    would undo the environment."""
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB))
    cfg.save_config(config)
    cmd = mc.managed_comfy_launch_cmd()
    assert _flag(cmd, "default-device") is None and _flag(cmd, "cuda-device") is None


def test_launch_cmd_still_targets_the_managed_venv_and_port(home, monkeypatch):
    """Guard the parts of the launch command the device flag must not disturb."""
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB))
    cfg.save_config({"gpu_split_indices": [0, 1]})

    cmd = mc.managed_comfy_launch_cmd()

    assert "main.py" in cmd
    assert "--listen 127.0.0.1" in cmd
    assert f"--port {mc.MANAGED_COMFY_PORT}" in cmd


@pytest.mark.parametrize("config", [{}, {"gpu_split_indices": [0, 1]}])
def test_launch_cmd_always_disables_comfy_metadata_embedding(home, monkeypatch, config):
    """With or without a device choice, the managed instance is launched with
    --disable-metadata, so its save nodes never embed the prompt/workflow into
    the images, audio and video they write."""
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB))
    cfg.save_config(config)

    assert "--disable-metadata" in mc.managed_comfy_launch_cmd().split()


# --------------------------------------------------------------------------- #
#  INDEX SPACE: never leak a Vulkan-space index into a torch decision.         #
# --------------------------------------------------------------------------- #

def test_split_with_no_torch_visible_device_names_nothing(home, monkeypatch):
    """A split whose indices torch cannot see must name NO device.

    resolve_gpu_split() passes indices through UNVALIDATED on the `vulkan` llama.cpp
    build, because list_gpus() is structurally blind to Vulkan-only devices. Those
    indices live in ggml-vulkan's index space. Media is torch (ComfyUI), so handing one
    of them to ComfyUI as a CUDA/HIP id would point it at the WRONG CARD. Returning None
    (ComfyUI keeps its own default) is the only honest answer.
    """
    import localm.discover as disc
    # A box where torch sees ONLY device 0, but a split names 3 and 4 (as a Vulkan-only
    # split legitimately can). Vulkan pass-through is ON, so resolve_gpu_split does not
    # drop them.
    gpus = [{"index": 0, "name": "fake0", "free": 8 * GB, "total": 16 * GB}]
    monkeypatch.setattr(disc, "list_gpus", lambda **kw: list(gpus))
    monkeypatch.setattr(disc, "_native_backend_has_vulkan", lambda: True)
    cfg.save_config({"gpu_split_indices": [3, 4], "gpu_split_ratios": [0.5, 0.5]})

    assert disc.resolve_preferred_device() is None, (
        "a Vulkan-space index must never be emitted as a torch/CUDA device id")
    assert _visible(monkeypatch) == (None, None)


# --------------------------------------------------------------------------- #
#  THE INDEX-SPACE GATE: gpu:N is a POSITION in the order we impose.           #
# --------------------------------------------------------------------------- #

def test_gpu_option_is_a_position_in_the_order_we_impose(home, monkeypatch):
    """gpu:N maps through visible_device_order(), NOT through our own device ids.

    ComfyUI's get_gpu_device_options (model_management.py:246-257) emits
    `gpu:{i} for i in range(len(get_all_torch_devices()))`, and get_all_torch_devices
    enumerates torch AFTER the reorder we impose. So on a box where card 1 is preferred,
    the visible order is [1, 0] and therefore:
        our device 1 -> gpu:0   (it LEADS, so it is torch index 0)
        our device 0 -> gpu:1
    Getting this backwards puts a component on the wrong card and STILL RENDERS:
    a silent wrong answer.
    """
    import localm.discover as disc
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB))
    cfg.save_config({"gpu_split_indices": [0, 1], "gpu_split_ratios": [0.5, 0.5]})

    assert disc.visible_device_order() == [1, 0], "card 1 has more free VRAM, so it leads"
    assert disc.comfy_gpu_option(1) == "gpu:0", (
        "our card 1 leads the visible order, so ComfyUI sees it at position 0")
    assert disc.comfy_gpu_option(0) == "gpu:1", (
        "our card 0 is second in the visible order, so ComfyUI sees it at position 1")


def test_gpu_option_none_for_unknown_or_unconfigured(home, monkeypatch):
    """NEGATIVE-TEST: never guess a position."""
    import localm.discover as disc
    _fake_gpus(monkeypatch, (0, 2 * GB), (1, 7 * GB))
    cfg.save_config({"gpu_split_indices": [0, 1]})
    assert disc.comfy_gpu_option(7) is None, "a device not in the order has no position"

    cfg.save_config({})
    assert disc.comfy_gpu_option(0) is None, (
        "nothing configured means no order is imposed, so no gpu:N can be named")
