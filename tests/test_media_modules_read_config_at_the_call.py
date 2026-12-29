"""The managed-ComfyUI modules ask localm.config at each call, so a replaced
config function is seen and none of them keeps one from import time."""

from __future__ import annotations

import importlib

import pytest

from localm import config

MODULES = ["localm.media.managed_comfy", "localm.media.managed_comfy_fresh",
           "localm.media.managed_comfy_provision", "localm.media.managed_comfy_update"]


@pytest.mark.parametrize("name", MODULES)
def test_no_config_function_is_copied_at_import(name):
    module = importlib.import_module(name)
    copied = [key for key, value in vars(module).items()
              if value is config.load_config or value is config.home_dir]
    assert not copied, copied


def test_a_config_replaced_after_import_is_the_one_read(monkeypatch, tmp_path):
    from localm.media import managed_comfy
    monkeypatch.setattr(config, "home_dir", lambda: tmp_path)
    assert managed_comfy.managed_comfy_paths().root.parent == tmp_path
