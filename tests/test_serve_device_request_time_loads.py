# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm serve --device cpu`` (and --ctx, --gpu-layers) must reach a model
loaded LATER over the API, not only the startup model. Until the first
switch_engine call the server's engine factory was the default one, which carried
none of the command-line options, so an HF model requested through the API loaded
on the GPU although the user named the CPU."""

import contextlib
import json

import pytest
from click.testing import CliRunner


@pytest.fixture
def registry(tmp_path, monkeypatch):
    hf = tmp_path / "tiny-hf"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    (hf / "model.safetensors").write_bytes(b"\x00" * 16)
    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 64)
    reg = {
        "tiny-hf": {"path": str(hf), "source": "local", "model_type": "llm"},
        "tiny-gguf": {"path": str(gguf), "source": "local", "model_type": "llm"},
    }
    monkeypatch.setattr("localm.model_manager.load_registry", lambda: dict(reg))
    monkeypatch.setattr("localm.config.load_registry", lambda: dict(reg))
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    return reg


def _serve_and_load(monkeypatch, names, args):
    """Start `localm gui` with *args* (the server itself is stubbed), then build
    each of *names* the way a request-time load does: through the server's own
    engine factory. Returns {name: Engine}."""
    from localm.inference import http_server as hs
    monkeypatch.setattr("localm.winconsole.disable_quickedit", lambda: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: "/proj")
    monkeypatch.setattr("localm.instances.find_attachable", lambda *a, **k: None)
    built = {}

    def _run_server(*a, **k):
        for n in names:
            built[n] = hs._engine_factory(n)

    monkeypatch.setattr("localm.portmux.run_server", _run_server)
    # restored after the test: the launcher installs a process-global factory
    monkeypatch.setattr(hs, "_engine_factory", hs._engine_factory)
    from localm.plugins.gui import cli as guicli
    result = CliRunner().invoke(
        guicli.main, ["--no-model", "--no-browser", "--no-tls", "--new", "--isolated", *args])
    assert result.exit_code == 0, result.output
    assert set(built) == set(names), result.output
    return built


def test_request_time_hf_load_honours_device_cpu(registry, monkeypatch):
    built = _serve_and_load(monkeypatch, ["tiny-hf"], ["--device", "cpu"])
    assert built["tiny-hf"]._backend._device == "cpu"


def test_request_time_load_carries_ctx_and_gpu_layers(registry, monkeypatch):
    captured = {}

    class _Spy:
        def __init__(self, *a, **kw):
            captured.update(kw)
            self.display_name = "x"

    monkeypatch.setattr("localm.inference.engine.Engine", _Spy)
    _serve_and_load(monkeypatch, ["tiny-gguf"],
                    ["--device", "cpu", "--ctx", "2048", "--gpu-layers", "7"])
    assert (captured["device"], captured["n_ctx"], captured["n_gpu_layers"]) == ("cpu", 2048, 7)


def _mounted_app(hs):
    app = hs.create_app(None)
    for k, v in dict(instance_id="i", instance_token="t", instance_mode="api",
                     instance_port=8642, instance_scheme="http",
                     bind_host="127.0.0.1").items():
        setattr(app.state, k, v)
    assert hs.mount_gui_surface(app) is True
    return app


def _switch(app, name):
    import asyncio
    loop = asyncio.new_event_loop()
    try:
        with contextlib.suppress(Exception):   # the stub factory stops the load
            loop.run_until_complete(app.state.switch_model(name))
    finally:
        loop.close()


def test_mounted_gui_switch_uses_the_apps_launcher_factory(registry, monkeypatch):
    """A mounted GUI's switch builds with the factory the launcher gave the app,
    whatever stub another test left in the process-global factory."""
    from localm.inference import http_server as hs
    seen = []

    def _stub_global(name):
        raise AssertionError("the process-global factory must not be used")

    def _launcher(name):
        seen.append(name)
        raise RuntimeError("stop")

    monkeypatch.setattr(hs, "_engine_factory", _stub_global)
    app = hs.create_app(None)
    app.state.engine_factory = _launcher
    for k, v in dict(instance_id="i", instance_token="t", instance_mode="api",
                     instance_port=8642, instance_scheme="http",
                     bind_host="127.0.0.1").items():
        setattr(app.state, k, v)
    assert hs.mount_gui_surface(app) is True
    _switch(app, "tiny-hf")
    assert seen == ["tiny-hf"]


def test_mounted_gui_switch_without_a_launcher_uses_the_default_factory(registry, monkeypatch):
    from localm.inference import http_server as hs
    seen = []

    def _stub_global(name):
        raise AssertionError("the process-global factory must not be used")

    monkeypatch.setattr(hs, "_engine_factory", _stub_global)
    monkeypatch.setattr(hs, "_default_engine_factory",
                        lambda n: seen.append(n) or (_ for _ in ()).throw(RuntimeError("stop")))
    _switch(_mounted_app(hs), "tiny-hf")
    assert seen == ["tiny-hf"]


def test_build_app_gives_the_app_the_launcher_factory(registry, monkeypatch):
    from localm.inference import http_server as hs
    from localm.plugins.gui import cli as guicli
    monkeypatch.setattr(hs, "_engine_factory", hs._engine_factory)
    monkeypatch.setattr(hs, "_factory_device", None)

    def make(name):
        return None

    plan = guicli._BindPlan(host="127.0.0.1", from_config=False)
    plan.port, plan.self_host = 8642, "127.0.0.1"
    app = guicli._build_app(None, make, plan, api_mode=True, device="cuda:1")
    assert app.state.engine_factory is make and hs._engine_factory is make
    assert hs._factory_device == "cuda:1"


class TestGgufDeviceCpu:
    def _backend_kwargs(self, monkeypatch, registry, **kw):
        captured = {}

        class _Spy:
            def __init__(self, *a, **k):
                captured.update(k)

        monkeypatch.setattr("localm.inference.backends.gguf.GgufBackend", _Spy)
        from localm.inference.engine import create_backend
        create_backend(registry["tiny-gguf"]["path"], **kw)
        return captured

    def test_device_cpu_means_no_offload(self, registry, monkeypatch):
        assert self._backend_kwargs(monkeypatch, registry, device="cpu")["n_gpu_layers"] == 0

    def test_explicit_gpu_layers_are_not_overridden(self, registry, monkeypatch):
        assert self._backend_kwargs(
            monkeypatch, registry, device="cpu", n_gpu_layers=5)["n_gpu_layers"] == 5

    def test_other_devices_leave_the_config_default(self, registry, monkeypatch):
        from localm.config import load_config
        assert (self._backend_kwargs(monkeypatch, registry, device="cuda:0")["n_gpu_layers"]
                == load_config()["n_gpu_layers"])
