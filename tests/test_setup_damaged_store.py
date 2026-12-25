# SPDX-License-Identifier: AGPL-3.0-or-later
"""Setup's repair with the real uv and an environment whose files are the ones in uv's store: a
package damaged in place is damaged in the store as well."""

from __future__ import annotations

import subprocess
import sys

import pytest

from localm import updater_components
from tests import test_update_steps_packages as steps_world
from tests._update_mechanism import REPO

world = steps_world.world
INFO = "alpha-1.0.dist-info"


@pytest.mark.parametrize("file, content", [
    ("alpha/v1.py", b""), (f"{INFO}/METADATA", b""), (f"{INFO}/RECORD", b"\0" * 300)])
def test_setup_downloads_a_damaged_package_again_and_says_so(world, tmp_path, file, content):
    world.env["UV_LINK_MODE"] = "hardlink"
    root = steps_world._install(world, tmp_path)
    site = updater_components.site_packages(root / ".venv")
    good = (site / "alpha/v1.py").read_bytes()
    assert (site / "alpha/v1.py").stat().st_nlink > 1
    (site / file).write_bytes(content)
    done = subprocess.run(
        [sys.executable, "-I", "-S", str(REPO / "scripts/setup_failure.py"), "run", "--log", str(root / "log"),
         "--step", "Installing LocaLM", "--", world.uv, "sync", "--frozen", "--inexact", "--no-config",
         "--no-install-project"],
        cwd=root, env={**world.env, "LOCALM_SETUP_REPAIR": "1"}, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.stdout, done.stderr)
    assert "Files of these packages are missing or damaged, so they are downloaded again: alpha\n" in done.stdout
    assert (site / "alpha/v1.py").read_bytes() == good
    assert (site / INFO / "METADATA").stat().st_size and b"\0" not in (site / INFO / "RECORD").read_bytes()
