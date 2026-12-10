# SPDX-License-Identifier: AGPL-3.0-or-later
"""
_confirm_timeout() (localm/plugins/coder/sessions.py) reads the
"coder_confirm_timeout" config key: 0, the default, means an approval card
waits until it is answered, and a positive value is the seconds before it is
rejected.

"Wait" must reach `threading.Event.wait` as timeout=None: wait(timeout=0) is a
non-blocking poll, not an indefinite wait.
"""

from localm.config import DEFAULT_CONFIG
from localm.plugins.coder.sessions import _confirm_timeout


def test_the_default_waits_for_an_answer(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: dict(DEFAULT_CONFIG))
    assert _confirm_timeout() is None


def test_unset_waits_for_an_answer(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    assert _confirm_timeout() is None


def test_configured_zero_means_wait_forever(monkeypatch):
    # None, not 0.0, so Event.wait(timeout=...) blocks indefinitely.
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"coder_confirm_timeout": 0})
    assert _confirm_timeout() is None


def test_configured_positive_value_is_used_verbatim(monkeypatch):
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"coder_confirm_timeout": 30})
    assert _confirm_timeout() == 30.0


def test_a_value_that_is_not_a_number_waits(monkeypatch):
    monkeypatch.setattr("localm.config.load_config",
                        lambda: {"coder_confirm_timeout": "soon"})
    assert _confirm_timeout() is None


def test_config_load_failure_waits(monkeypatch):
    def _boom():
        raise RuntimeError("config unreadable")
    monkeypatch.setattr("localm.config.load_config", _boom)
    assert _confirm_timeout() is None
