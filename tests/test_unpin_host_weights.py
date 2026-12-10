# SPDX-License-Identifier: AGPL-3.0-or-later
"""gguf_unpin_host_weights: off (the default) leaves llama_model_params.no_host
unset, so the GPU backend pins the weights it holds in system RAM; on, the
setting travels from the config through the backend and the worker to the
native params, and the load logs it."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from localm.config import DEFAULT_CONFIG
from tests.test_gguf_worker import _StubLlm, _worker
from tests.test_mmap_decision import (GIB, LAYOUTS, _backend, _dense_model,
                                      _load, _load_params, _ram)

KEY = "gguf_unpin_host_weights"


class TestSetting:
    def test_the_default_is_off(self):
        assert DEFAULT_CONFIG[KEY] is False

    def test_the_schema_offers_a_toggle_for_the_next_load(self):
        from localm.settings_schema import CORE_FIELDS, Applies, Widget
        field = next(f for f in CORE_FIELDS if f.key == KEY)
        assert field.widget == Widget.TOGGLE
        assert field.applies == Applies.NEXT_LOAD
        assert "several times slower" in field.help

    def test_it_is_in_the_load_fingerprint_keys(self):
        from localm.inference.routing_latch import LOAD_CONFIG_KEYS
        assert KEY in LOAD_CONFIG_KEYS

    def test_it_is_in_the_bug_report_config_keys(self):
        from localm.bugreport import _SAFE_CONFIG_KEYS
        assert KEY in _SAFE_CONFIG_KEYS


class TestBackendToWorker:
    def _params(self, tmp_path, cfg_value, gpu_layers=99):
        b = _backend(_dense_model(tmp_path))
        b.effective_gpu_layers = gpu_layers
        cfg = dict(DEFAULT_CONFIG)
        if cfg_value is not None:
            cfg[KEY] = cfg_value
        with _ram(64 * GIB, 32 * GIB), patch("localm.config.load_config", return_value=cfg):
            return _load(b, None)

    def test_off_sends_nothing(self, tmp_path):
        assert "no_host" not in self._params(tmp_path, False)

    def test_absent_sends_nothing(self, tmp_path):
        assert "no_host" not in self._params(tmp_path, None)

    def test_on_sends_no_host(self, tmp_path):
        assert self._params(tmp_path, True)["no_host"] is True

    @pytest.mark.parametrize("junk", ["true", 1, "yes"])
    def test_only_a_real_true_counts(self, tmp_path, junk):
        assert "no_host" not in self._params(tmp_path, junk)

    def test_a_cpu_only_load_sends_nothing(self, tmp_path):
        assert "no_host" not in self._params(tmp_path, True, gpu_layers=0)


class TestWorkerToLlamaCpp:
    def _kwargs(self, tmp_path, **overrides):
        w = _worker(str(tmp_path / "m.gguf"), **overrides)
        fake = MagicMock()
        fake.LlamaCpp.return_value = _StubLlm()
        with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
             patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
            w.load()
        return fake.LlamaCpp.call_args[1]

    def test_default_hands_no_no_host(self, tmp_path):
        assert "no_host" not in self._kwargs(tmp_path)

    def test_on_hands_no_host(self, tmp_path):
        assert self._kwargs(tmp_path, no_host=True)["no_host"] is True


class TestNativeParams:
    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_default_leaves_no_host_unset(self, monkeypatch, cls):
        mp = _load_params(monkeypatch, cls, n_gpu_layers=99)
        assert mp.no_host is False

    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_on_sets_no_host(self, monkeypatch, cls):
        mp = _load_params(monkeypatch, cls, n_gpu_layers=99, no_host=True)
        assert mp.no_host is True

    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_on_logs_at_info(self, monkeypatch, cls):
        with patch("localm.debuglog.logger") as log:
            _load_params(monkeypatch, cls, n_gpu_layers=99, no_host=True)
        assert any("unpinned" in str(c.args[0]) for c in log.info.call_args_list)

    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_off_logs_nothing_about_it(self, monkeypatch, cls):
        with patch("localm.debuglog.logger") as log:
            _load_params(monkeypatch, cls, n_gpu_layers=99)
        assert not any("unpinned" in str(c.args[0]) for c in log.info.call_args_list)
