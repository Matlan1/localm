# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line, and what an update prepares with it, start without the web server's
packages."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = {"fastapi", "starlette", "opentelemetry"}
#: Packages from outside that have no ``__init__.py``: one that holds DLLs only.
NO_INIT = {"pywin32_system32"}
_LOADED = """
import importlib, json, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
top = {n: m for n, m in list(sys.modules.items()) if "." not in n}
print(json.dumps([sorted(top), sorted(n for n, m in top.items()
      if getattr(m, "__path__", None) is not None and not getattr(m, "__file__", None))]))
"""
PREPARING = ("localm.cli", "localm.cli.update_prepare", "localm.updater", "localm.updater_components",
             "localm.updater_runtime")
ENGINES = ("localm.setup_llama.cli", "localm.inference.backends.llamacpp.llama", "localm.model_manager.pull",
           "localm.media.sdcpp.runtime", "localm.media.koboldcpp.runtime", "localm.media.managed_comfy_update",
           "localm.browser.provision")


@pytest.mark.parametrize("modules", [PREPARING, (*PREPARING, *ENGINES)], ids=["preparing", "with the engines"])
def test_the_command_line_loads_no_web_server_and_no_package_without_an_init(tmp_path, modules):
    done = subprocess.run([sys.executable, "-c", _LOADED, *modules], cwd=REPO, capture_output=True, text=True,
                          env={**os.environ, "LOCALM_HOME": str(tmp_path)}, timeout=120)
    assert done.returncode == 0, done.stderr
    loaded, without = json.loads(done.stdout.splitlines()[-1])
    assert "click" in loaded
    assert WEB & set(loaded) == set()
    assert set(without) - NO_INIT == set()
