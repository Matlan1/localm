# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm switches off what huggingface_hub and hf-xet report to Hugging Face."""

import json
import os
import subprocess
import sys

import pytest

from localm import config

_SWITCHES = ("HF_HUB_DISABLE_TELEMETRY", "DISABLE_TELEMETRY", "DO_NOT_TRACK")
_PROBE = """
import json, os
import localm.config
from huggingface_hub import constants
print(json.dumps({"off": constants.HF_HUB_DISABLE_TELEMETRY,
                  "env": {k: os.environ.get(k) for k in %r}}))
""" % (_SWITCHES,)


def _child(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items()
           if k not in _SWITCHES and k != config._HF_REPORTS_MARKER}
    env.update(LOCALM_HOME=str(tmp_path / "home"), **extra)
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_hub_library_finds_its_reports_switched_off(tmp_path):
    assert _child(tmp_path)["off"] is True


@pytest.mark.parametrize("name", _SWITCHES)
def test_a_switch_the_user_set_is_left_alone(tmp_path, name):
    seen = _child(tmp_path, **{name: "0"})
    assert seen["env"] == {**dict.fromkeys(_SWITCHES), name: "0"}
    assert seen["off"] is False


def test_a_command_the_user_runs_does_not_see_localms_switch(monkeypatch):
    for name in (*_SWITCHES, config._HF_REPORTS_MARKER):
        monkeypatch.delenv(name, raising=False)
    config.switch_hf_reports_off()
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert not {*_SWITCHES, config._HF_REPORTS_MARKER} & set(config.user_command_env())


def test_a_command_the_user_runs_keeps_the_users_own_switch(monkeypatch):
    for name in (*_SWITCHES, config._HF_REPORTS_MARKER):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    config.switch_hf_reports_off()
    assert config.user_command_env()["HF_HUB_DISABLE_TELEMETRY"] == "1"
