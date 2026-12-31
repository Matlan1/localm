# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plugin-registered inference backends (Host.register_inference_backend).

A backend a plugin registers is asked only for a model path the built-in GGUF and
Hugging Face backends refuse; disabling the plugin brings the refusal back.
"""

from __future__ import annotations

import json
import textwrap
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI

from localm.inference import backend_registry
from localm.plugins.contract import InferenceBackendDescriptor

EXL3_QUANT = json.loads(
    '{"quant_method":"exl3","version":"0.1.7","bits":4.0,"head_bits":6,'
    '"calibration":{"rows":115,"length":2048,"dataset":"(default)"}}')  # turboderp/...-exl3 @4.0bpw
EXL3_SENTENCE = ("This model is quantized with EXL3, a format only ExLlamaV3 can run, "
                 "so localm cannot load it. Use a GGUF of the same model, or the "
                 "original Hugging Face weights.")


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch, tmp_path):
    import localm.config as cfg
    import localm.plugins.engine as plugins_engine
    monkeypatch.setattr(backend_registry, "_DESCRIPTORS", [])
    monkeypatch.setattr(backend_registry, "_FIRST_PARTY_PLUGINS", set())
    monkeypatch.setattr(plugins_engine, "_backend_manager", None)
    monkeypatch.setattr(plugins_engine, "_server_manager_attached", False)
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "home" / "config.json")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    (tmp_path / "home" / "plugins").mkdir(parents=True)


def _hf_dir(d: Path, config: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(
        config if config is not None else {"architectures": ["LlamaForCausalLM"]}))
    (d / "model.safetensors").write_bytes(b"\0" * 64)
    (d / "tokenizer.json").write_text("{}")
    return d


def _exl3_dir(tmp_path: Path) -> Path:
    return _hf_dir(tmp_path / "exl3", {"architectures": ["LlamaForCausalLM"],
                                       "quantization_config": EXL3_QUANT})


class _Made:
    def __init__(self, path, opts):
        self.path, self.opts = path, opts


def _descriptor(calls: list, *, claim=True, name="fake", plugin="fakeplug"):
    def claims(p):
        calls.append(p)
        return claim

    return InferenceBackendDescriptor(name=name, claims=claims,
                                      create=lambda p, **o: _Made(p, o),
                                      plugin_name=plugin)


class TestCreateBackend:
    def test_a_claimed_refused_folder_gets_the_plugin_backend(self, tmp_path):
        from localm.inference.engine import create_backend
        d = _exl3_dir(tmp_path)
        backend_registry.register(_descriptor([]))
        made = create_backend(str(d), device="cuda:1", n_ctx=8192)
        assert isinstance(made, _Made)
        assert made.path == str(d)
        assert made.opts == {"device": "cuda:1", "n_ctx": 8192}

    def test_gguf_and_loadable_hf_paths_never_reach_a_descriptor(self, tmp_path):
        from localm.inference.backends.gguf import GgufBackend
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        calls: list = []
        backend_registry.register(_descriptor(calls))
        gguf = tmp_path / "m.gguf"
        gguf.write_bytes(b"GGUF" + b"\3\0\0\0" + b"\0" * 16)
        plain = _hf_dir(tmp_path / "plain")
        assert isinstance(create_backend(str(gguf)), GgufBackend)
        assert isinstance(create_backend(str(plain)), HFBackend)
        assert calls == []

    def test_an_unclaimed_folder_keeps_the_unchanged_refusal(self, tmp_path):
        from localm.inference.backends.base import UnsupportedModelRoleError
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        d = _exl3_dir(tmp_path)
        calls: list = []
        backend_registry.register(_descriptor(calls, claim=False))
        backend = create_backend(str(d))
        assert calls == [str(d)]
        assert isinstance(backend, HFBackend)
        with pytest.raises(UnsupportedModelRoleError) as exc:
            backend.load()
        assert str(exc.value) == EXL3_SENTENCE

    def test_a_claims_that_raises_is_logged_and_not_claiming(self, tmp_path, caplog):
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        d = _exl3_dir(tmp_path)

        def boom(p):
            raise OSError("disk gone")
        backend_registry.register(InferenceBackendDescriptor(
            name="boom", claims=boom, create=lambda p, **o: None, plugin_name="x"))
        with caplog.at_level("WARNING", logger="localm"):
            assert isinstance(create_backend(str(d)), HFBackend)
        assert "claims() raised" in caplog.text and "disk gone" in caplog.text

    def test_first_registered_claim_wins(self, tmp_path):
        d = _exl3_dir(tmp_path)
        backend_registry.register(_descriptor([], name="first", plugin="a"))
        backend_registry.register(_descriptor([], name="second", plugin="b"))
        assert backend_registry.backend_for(str(d)).name == "first"

    def test_a_first_party_backend_is_asked_before_a_third_party_one(self, tmp_path):
        from localm.plugins.engine import PluginHost, PluginSpec
        d = _exl3_dir(tmp_path)
        greedy: list = []
        PluginHost(FastAPI(), object(), PluginSpec(name="aaa")).register_inference_backend(
            _descriptor(greedy, name="greedy"))
        PluginHost(FastAPI(), object(), PluginSpec(name="exllama", builtin=True)
                   ).register_inference_backend(_descriptor([], name="exllama"))
        claimed = backend_registry.backend_for(str(d))
        assert (claimed.name, claimed.plugin_name) == ("exllama", "exllama")
        assert greedy == []
        assert [x.plugin_name for x in backend_registry.registered()] == ["exllama", "aaa"]

    def test_unregistering_a_first_party_plugin_drops_its_precedence(self, tmp_path):
        d = _exl3_dir(tmp_path)
        backend_registry.register(_descriptor([], name="third", plugin="aaa"))
        backend_registry.register(_descriptor([], name="first", plugin="zzz"),
                                  first_party=True)
        assert backend_registry.unregister_plugin("zzz") == 1
        assert backend_registry.backend_for(str(d)).name == "third"
        backend_registry.register(_descriptor([], name="again", plugin="zzz"))
        assert [x.name for x in backend_registry.registered()] == ["third", "again"]

    def test_re_registering_keeps_the_claim_order(self, tmp_path):
        d = _exl3_dir(tmp_path)
        backend_registry.register(_descriptor([], name="first", plugin="a"))
        backend_registry.register(_descriptor([], name="second", plugin="b"))
        backend_registry.register(_descriptor([], name="first", plugin="a"))
        assert [x.name for x in backend_registry.registered()] == ["first", "second"]
        assert backend_registry.backend_for(str(d)).name == "first"

    def test_claims_runs_without_the_registry_lock(self, tmp_path):
        d = _exl3_dir(tmp_path)
        free = []

        def claims(p):
            got = backend_registry._LOCK.acquire(blocking=False)
            if got:
                backend_registry._LOCK.release()
            free.append(got)
            return True
        backend_registry.register(InferenceBackendDescriptor(
            name="lockcheck", claims=claims, create=lambda p, **o: None, plugin_name="x"))
        assert backend_registry.backend_for(str(d)) is not None
        assert free == [True]

    @pytest.mark.parametrize("bad", [
        dict(name="", claims=lambda p: True, create=lambda p: None),
        dict(name="x", claims=None, create=lambda p: None),
        dict(name="x", claims=lambda p: True, create="nope"),
    ])
    def test_register_rejects_a_malformed_descriptor(self, bad):
        with pytest.raises(ValueError):
            backend_registry.register(InferenceBackendDescriptor(**bad))


BACKEND_PLUGIN = '''
import os
from localm.plugins.contract import InferenceBackendDescriptor

_count = os.environ.get("FAKEEXL_IMPORTS")
if _count:
    with open(_count, "a", encoding="utf-8") as f:
        f.write("x")

class Made:
    def __init__(self, path, opts):
        self.path, self.opts = path, opts

def _claims(path):
    import json, pathlib
    try:
        cfg = json.loads((pathlib.Path(path) / "config.json").read_text())
    except Exception:
        return False
    return (cfg.get("quantization_config") or {}).get("quant_method") == "exl3"

def register(host):
    host.register_inference_backend(InferenceBackendDescriptor(
        name="fakeexl", claims=_claims, create=lambda p, **o: Made(p, o),
        plugin_name="someone-else"))

def unregister():
    pass
'''


BACKEND_PLUGIN_WITH_ROUTES = BACKEND_PLUGIN.replace("def register(host):\n", '''def register(host):
    from fastapi import APIRouter
    router = APIRouter()
    router.add_api_route("/api/fakeexl/ping", lambda: {"ok": True})
    host.mount_router(router)
    host.register_chat_hook("inlet", lambda body, **kw: body)
''')


def _make_backend_plugin(root: Path, name: str = "fakeexl", source: str = BACKEND_PLUGIN) -> Path:
    pdir = root / name
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "plugin.toml").write_text(
        f'[plugin]\nname = "{name}"\nscope = "{name}"\nregister = "plug"\n'
        'capabilities = ["inference-backend"]\n', encoding="utf-8")
    (pdir / "plug.py").write_text(textwrap.dedent(source), encoding="utf-8")
    return pdir


def _enable(name: str) -> None:
    from localm.config import update_config

    def _mutate(c):
        c["plugins_enabled"] = sorted(set(c.get("plugins_enabled", [])) | {name})
    update_config(_mutate)


class TestPluginLifecycle:
    def test_disabling_the_plugin_brings_the_refusal_back(self, tmp_path):
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        from localm.plugins.engine import PluginManager
        root = tmp_path / "installed"
        _make_backend_plugin(root)
        mgr = PluginManager(FastAPI(), installed_root=root, builtin_root=None)
        mgr.discover()
        mgr.install("fakeexl")
        d = _exl3_dir(tmp_path)
        made = create_backend(str(d))
        assert type(made).__name__ == "Made"
        assert [x.plugin_name for x in backend_registry.registered()] == ["fakeexl"]

        mgr.disable("fakeexl")
        assert backend_registry.registered() == []
        assert isinstance(create_backend(str(d)), HFBackend)

    def test_a_backend_plugin_disabled_by_another_process_unloads_its_models(
            self, tmp_path, monkeypatch):
        """On the server's next plugin list, a backend plugin another process
        disabled is unloaded through PluginManager._unload, so
        PluginHost.unmount drops its backend and schedules the unload of the
        models running on it."""
        from fastapi.testclient import TestClient

        import localm.plugins.engine as eng
        _make_backend_plugin(tmp_path / "home" / "plugins")
        _enable("fakeexl")
        unloaded, evicted = [], []
        real_unload = eng.PluginManager._unload
        monkeypatch.setattr(eng.PluginManager, "_unload",
                            lambda self, n: (unloaded.append(n), real_unload(self, n))[1])
        monkeypatch.setattr(eng, "_evict_backend_models", evicted.append)
        app = FastAPI()
        eng.attach_engine(app)
        client = TestClient(app)
        assert [x.plugin_name for x in backend_registry.registered()] == ["fakeexl"]

        eng.PluginManager(None).set_enabled_state("fakeexl", False)
        assert client.get("/api/plugins").status_code == 200
        assert unloaded == ["fakeexl"]
        assert evicted == ["fakeexl"]
        assert backend_registry.registered() == []

    def test_the_host_rejects_anything_but_a_descriptor(self):
        from localm.plugins.engine import PluginHost, PluginSpec
        host = PluginHost(FastAPI(), object(), PluginSpec(name="demo"))
        with pytest.raises(TypeError, match="InferenceBackendDescriptor"):
            host.register_inference_backend({"name": "x"})

    def test_an_in_process_load_finds_an_enabled_backend_plugin(self, tmp_path):
        from localm.inference.engine import create_backend
        _make_backend_plugin(tmp_path / "home" / "plugins")
        _enable("fakeexl")
        made = create_backend(str(_exl3_dir(tmp_path)))
        assert type(made).__name__ == "Made"

    def test_a_disabled_backend_plugin_is_not_loaded_in_process(self, tmp_path):
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        _make_backend_plugin(tmp_path / "home" / "plugins")
        assert isinstance(create_backend(str(_exl3_dir(tmp_path))), HFBackend)
        assert backend_registry.registered() == []

    def test_lazy_plugin_load_takes_no_engine_load_lock(self, tmp_path):
        from localm.inference.engine import _LOAD_LOCK, create_backend
        _make_backend_plugin(tmp_path / "home" / "plugins")
        _enable("fakeexl")
        d = _exl3_dir(tmp_path)
        out: list = []
        t = threading.Thread(target=lambda: out.append(create_backend(str(d))), daemon=True)
        with _LOAD_LOCK:
            t.start()
            t.join(timeout=60)
            blocked = t.is_alive()
        t.join(timeout=60)
        assert not blocked, "the lazy plugin load waited for the engine load lock"
        assert type(out[0]).__name__ == "Made"


    def test_a_server_with_attached_plugins_never_loads_them_again(
            self, tmp_path, monkeypatch):
        from localm.inference.backends.hf import HFBackend
        from localm.inference.engine import create_backend
        from localm.plugins.engine import attach_engine
        imports = tmp_path / "imports.txt"
        monkeypatch.setenv("FAKEEXL_IMPORTS", str(imports))
        _make_backend_plugin(tmp_path / "home" / "plugins")
        _enable("fakeexl")
        attach_engine(FastAPI())
        assert imports.read_text() == "x"
        other = _hf_dir(tmp_path / "other", {"architectures": ["LlamaForCausalLM"],
                                             "quantization_config": {"quant_method": "exl2"}})
        assert isinstance(create_backend(str(other)), HFBackend)
        assert imports.read_text() == "x"


class TestBackendOnlyLoad:
    def test_a_backend_plugin_with_routes_and_hooks_loads_in_process(self, tmp_path):
        from localm.inference.engine import create_backend
        _make_backend_plugin(tmp_path / "home" / "plugins", source=BACKEND_PLUGIN_WITH_ROUTES)
        _enable("fakeexl")
        made = create_backend(str(_exl3_dir(tmp_path)))
        assert type(made).__name__ == "Made"
        assert [d.name for d in backend_registry.registered()] == ["fakeexl"]

    def test_its_routes_are_mounted_once_the_server_loads_it(self, tmp_path):
        from localm.inference.engine import create_backend
        from localm.plugins.engine import attach_engine
        _make_backend_plugin(tmp_path / "home" / "plugins", source=BACKEND_PLUGIN_WITH_ROUTES)
        _enable("fakeexl")
        assert type(create_backend(str(_exl3_dir(tmp_path)))).__name__ == "Made"
        app = FastAPI()
        mgr = attach_engine(app)
        assert mgr._errors == {}
        assert "/api/fakeexl/ping" in app.openapi()["paths"]
        assert [d.name for d in backend_registry.registered()] == ["fakeexl"]


@pytest.fixture
def add_local_env(tmp_path, monkeypatch):
    import localm.config as cfg
    import localm.model_manager as mm
    from localm.model_manager import _shared
    printed: list = []
    monkeypatch.setattr(_shared.console, "print",
                        lambda *a, **k: printed.append(" ".join(map(str, a))))
    monkeypatch.setattr(mm, "MODELS_DIR", tmp_path / "home" / "models")
    monkeypatch.setattr(mm, "REGISTRY_FILE", tmp_path / "home" / "registry.json")
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "home" / "models")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "home" / "registry.json")
    (tmp_path / "home" / "models").mkdir()
    return mm, printed


class TestRegistryNote:
    def test_add_local_drops_the_cannot_load_note_when_a_backend_claims(
            self, tmp_path, add_local_env):
        mm, printed = add_local_env
        backend_registry.register(_descriptor([]))
        assert mm.add_local(str(_exl3_dir(tmp_path))) is True
        assert "cannot load it" not in "\n".join(printed)

    def test_add_local_prints_the_claiming_backends_refusal_on_this_machine(
            self, tmp_path, add_local_env):
        mm, printed = add_local_env
        backend_registry.register(InferenceBackendDescriptor(
            name="fake", claims=lambda p: True, create=lambda p, **o: _Made(p, o),
            plugin_name="fakeplug", refusal=lambda p: "This runs on Linux only."))
        assert mm.add_local(str(_exl3_dir(tmp_path))) is True
        out = "\n".join(printed)
        assert "cannot load it" in out and "This runs on Linux only." in out
        assert EXL3_SENTENCE not in out

    def test_a_refusal_that_raises_is_logged_and_reads_as_none(self, tmp_path, caplog):
        def boom(p):
            raise OSError("probe failed")
        d = InferenceBackendDescriptor(name="fake", claims=lambda p: True,
                                       create=lambda p, **o: None, plugin_name="fakeplug",
                                       refusal=boom)
        with caplog.at_level("WARNING", logger="localm"):
            assert backend_registry.refusal_for(d, str(tmp_path)) is None
        assert "refusal() raised" in caplog.text and "probe failed" in caplog.text

    @pytest.mark.parametrize("value", [None, "", "   ", 3])
    def test_no_sentence_reads_as_none(self, tmp_path, value):
        d = InferenceBackendDescriptor(name="fake", claims=lambda p: True,
                                       create=lambda p, **o: None, refusal=lambda p: value)
        assert backend_registry.refusal_for(d, str(tmp_path)) is None
        assert backend_registry.refusal_for(_descriptor([]), str(tmp_path)) is None


class TestAdmission:
    def test_a_plugin_backend_model_is_sized_by_its_backend(self, tmp_path, monkeypatch):
        from localm.inference import http_server
        d = _exl3_dir(tmp_path)
        monkeypatch.setattr("localm.config.load_registry", lambda: {"exl": {"path": str(d)}})
        monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: (d, None))
        assert http_server._switch_load_budget("exl").plugin_backend is False
        backend_registry.register(_descriptor([]))
        budget = http_server._switch_load_budget("exl")
        assert budget.plugin_backend is True and budget.check_split_fit is False


class TestCatalogGate:
    def test_exllama_is_listed_with_the_reason_without_an_nvidia_pc(
            self, tmp_path, monkeypatch):
        from localm.plugins import catalog
        from localm.plugins.engine import PluginManager
        monkeypatch.setattr(catalog, "_nvidia_pc", lambda: False)
        mgr = PluginManager(FastAPI(), installed_root=tmp_path / "installed")
        rows = {p["name"]: p for p in mgr.api_state()["plugins"]}
        assert rows["exllama"]["available"] is True
        assert "NVIDIA" in rows["exllama"]["not_runnable_reason"]
        assert rows["memory"]["not_runnable_reason"] == ""

    def test_exllama_is_listed_as_available_on_an_nvidia_pc(self, tmp_path, monkeypatch):
        from localm.plugins import catalog
        from localm.plugins.engine import PluginManager
        monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
        mgr = PluginManager(FastAPI(), installed_root=tmp_path / "installed")
        rows = {p["name"]: p for p in mgr.api_state()["plugins"]}
        assert rows["exllama"]["available"] is True
        assert rows["exllama"]["installed"] is False
        assert rows["exllama"]["not_runnable_reason"] == ""

    def test_an_explicit_install_still_works(self, tmp_path, monkeypatch):
        from localm.plugins import catalog
        from localm.plugins.engine import PluginManager
        monkeypatch.setattr(catalog, "_nvidia_pc", lambda: False)
        mgr = PluginManager(FastAPI(), installed_root=tmp_path / "installed")
        mgr.discover()
        mgr.install("exllama")
        assert (tmp_path / "installed" / "exllama" / "plugin.toml").is_file()
        names = {p["name"] for p in mgr.api_state()["plugins"] if p["installed"]}
        assert "exllama" in names

    @pytest.mark.parametrize("reason,said", [
        ("needs a card", "Note: exllama needs a card, so it will not run models here."),
        ("There is no driver.", "Note: exllama will not run models here. There is no driver.")])
    def test_the_terminal_says_the_reason_in_a_whole_sentence(self, monkeypatch, capsys, reason, said):
        from localm.cli import plugins as cli_plugins
        from localm.plugins import catalog
        monkeypatch.setattr(catalog, "not_runnable_reason", lambda entry: reason)
        cli_plugins._warn_not_runnable("exllama")
        assert said in " ".join(capsys.readouterr().out.split())

    def test_offered_follows_the_machine(self, monkeypatch):
        from localm.plugins import catalog
        monkeypatch.setattr(catalog, "_nvidia_pc", lambda: False)
        assert catalog.offered("exllama") is False
        monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
        assert catalog.offered("exllama") is True
        assert catalog.offered("memory") is True
        assert catalog.offered("not-in-the-catalog") is True

    def test_the_description_says_it_downloads_its_own_pytorch(self):
        from localm.plugins import catalog
        e = catalog.get("exllama")
        assert "Downloads its own PyTorch" in e.description and "Windows or Linux x86-64" in e.description
        assert e.opt_in is True

    @pytest.mark.parametrize("plat,vendors,expected", [
        ("linux", ["nvidia"], True), ("linux", ["amd"], False), ("linux", [], False),
        ("win32", ["nvidia"], True), ("win32", ["amd"], False), ("darwin", ["apple"], False)])
    def test_the_runtime_check_needs_windows_or_linux_and_nvidia(self, monkeypatch, plat, vendors, expected):
        from localm import hwdetect
        from localm.plugins import catalog
        monkeypatch.setattr(hwdetect, "platform_key", lambda: plat)
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
        monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
        monkeypatch.setattr(hwdetect, "nvidia_driver_version", lambda: "595.10")
        monkeypatch.setattr(hwdetect, "detect",
                            lambda: hwdetect.Detection(vendors=vendors, recommended="cpu", source="t"))
        catalog._machine.cache_clear()
        try:
            assert catalog._nvidia_pc() is expected
        finally:
            catalog._machine.cache_clear()


class TestRunnerTypedLoadRefusal:
    def test_a_model_refused_in_the_child_stays_a_refusal(self, tmp_path, monkeypatch):
        from localm.inference.backends._hf_runner import HFRunner
        from localm.inference.backends.base import ModelRefusedError
        worker = tmp_path / "refusing_worker.py"
        worker.write_text(textwrap.dedent('''
            from localm.inference.backends.base import ModelRefusedError

            class W:
                def __init__(self, **kw):
                    pass
                def load(self):
                    raise ModelRefusedError("no CUDA here")
        '''), encoding="utf-8")
        runner = HFRunner(worker_target=(str(worker), "W"), process_name="test-worker")
        with pytest.raises(ModelRefusedError, match="no CUDA here"):
            runner.spawn_and_load({}, timeout=120)
        assert not runner.is_alive()

    def test_a_worker_crash_names_the_runners_backend(self, tmp_path):
        from localm.inference.backends._hf_runner import HFRunner
        worker = tmp_path / "crashing_worker.py"
        worker.write_text(textwrap.dedent('''
            import os

            class W:
                def __init__(self, **kw):
                    pass
                def load(self):
                    os._exit(3)
        '''), encoding="utf-8")
        runner = HFRunner(worker_target=(str(worker), "W"), process_name="test-worker",
                          backend_label="ExLlama")
        with pytest.raises(RuntimeError) as exc:
            runner.spawn_and_load({}, timeout=120)
        message = str(exc.value)
        assert "The ExLlama model-loading process crashed" in message
        assert "HuggingFace" not in message
        assert not runner.is_alive()


LOADABLE_BACKEND_PLUGIN = '''
from localm.plugins.contract import InferenceBackendDescriptor

class Made:
    def __init__(self, path, opts):
        self.path, self.opts = path, opts
        self.loaded = False
        self.gpu_layers_offloaded = 0

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

def _claims(path):
    import json, pathlib
    try:
        cfg = json.loads((pathlib.Path(path) / "config.json").read_text())
    except Exception:
        return False
    return (cfg.get("quantization_config") or {}).get("quant_method") == "exl3"

def register(host):
    host.register_inference_backend(InferenceBackendDescriptor(
        name="fakeexl", claims=_claims, create=lambda p, **o: Made(p, o)))

def unregister():
    pass
'''


class _BuiltinEngine:
    backend_plugin = None
    active_requests = 0
    cpu_only_load = True

    def __init__(self):
        self.loaded = True

    def unload(self):
        self.loaded = False


class TestDisableUnloadsItsModels:
    def test_create_backend_records_the_plugin_that_built_it(self, tmp_path):
        from localm.inference.engine import backend_plugin_of, create_backend
        backend_registry.register(_descriptor([], plugin="fakeplug"))
        made = create_backend(str(_exl3_dir(tmp_path)))
        assert backend_plugin_of(made) == "fakeplug"
        plain = create_backend(str(_hf_dir(tmp_path / "plain")))
        assert backend_plugin_of(plain) is None

    @pytest.mark.parametrize("action", ["disable", "uninstall"])
    def test_disabling_a_backend_plugin_unloads_the_models_on_it(
            self, tmp_path, monkeypatch, action):
        import asyncio

        from localm.inference import http_server as hs
        from localm.inference.engine import Engine
        from localm.plugins import engine as plugins_engine
        from localm.plugins.engine import PluginManager
        root = tmp_path / "installed"
        _make_backend_plugin(root, source=LOADABLE_BACKEND_PLUGIN)
        mgr = PluginManager(FastAPI(), installed_root=root, builtin_root=None)
        mgr.install("fakeexl")
        exl = Engine(str(_exl3_dir(tmp_path)))
        exl._backend.load()
        assert exl.backend_plugin == "fakeexl"
        other = _BuiltinEngine()
        monkeypatch.setattr(hs, "_engines", {"exl": exl, "other": other})
        monkeypatch.setattr(hs, "_engines_lru", ["exl", "other"])
        monkeypatch.setattr(hs, "_inference_sems", {})
        monkeypatch.setattr(hs, "_active_model_name", None)

        async def scenario():
            monkeypatch.setattr(hs, "_server_loop", asyncio.get_running_loop())
            getattr(mgr, action)("fakeexl")
            pending = list(plugins_engine._BACKEND_EVICTIONS)
            assert len(pending) == 1
            return await pending[0]

        results = asyncio.run(scenario())
        assert [(r["model"], r["status"]) for r in results] == [("exl", "unloaded")]
        assert exl.loaded is False
        assert other.loaded is True
        assert backend_registry.registered() == []

    def test_no_server_loop_schedules_nothing(self, tmp_path, monkeypatch):
        from localm.inference import http_server as hs
        from localm.plugins import engine as plugins_engine
        from localm.plugins.engine import PluginManager
        root = tmp_path / "installed"
        _make_backend_plugin(root, source=LOADABLE_BACKEND_PLUGIN)
        mgr = PluginManager(FastAPI(), installed_root=root, builtin_root=None)
        mgr.install("fakeexl")
        monkeypatch.setattr(hs, "_server_loop", None)
        mgr.disable("fakeexl")
        assert plugins_engine._BACKEND_EVICTIONS == set()
        assert backend_registry.registered() == []


class _PluginEngine(_BuiltinEngine):
    backend_plugin = "fakeexl"

    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail

    def unload(self):
        if self.fail:
            raise OSError("worker would not stop")
        self.loaded = False


class TestEvictionEdges:
    def test_a_load_that_ends_after_its_plugin_was_disabled_is_undone(self, tmp_path):
        from localm.inference.engine import Engine
        from localm.plugins.engine import PluginManager
        root = tmp_path / "installed"
        _make_backend_plugin(root, source=LOADABLE_BACKEND_PLUGIN)
        mgr = PluginManager(FastAPI(), installed_root=root, builtin_root=None)
        mgr.install("fakeexl")
        kept = Engine(str(_exl3_dir(tmp_path)))
        kept.load()
        assert kept.loaded is True
        late = Engine(str(_exl3_dir(tmp_path)))
        real_load = late._backend.load

        def load_while_the_plugin_is_disabled():
            mgr.disable("fakeexl")
            real_load()

        late._backend.load = load_while_the_plugin_is_disabled
        with pytest.raises(RuntimeError, match="was disabled while it loaded"):
            late.load()
        assert late.loaded is False

    def test_one_failing_unload_does_not_stop_the_others(self, monkeypatch):
        import asyncio

        from localm.inference import http_server as hs
        bad, good = _PluginEngine(fail=True), _PluginEngine()
        monkeypatch.setattr(hs, "_engines", {"bad": bad, "good": good})
        monkeypatch.setattr(hs, "_engines_lru", ["bad", "good"])
        monkeypatch.setattr(hs, "_inference_sems", {})
        monkeypatch.setattr(hs, "_active_model_name", None)
        results = asyncio.run(hs.unload_models_of_backend_plugin("fakeexl"))
        assert [(r["model"], r["status"]) for r in results] == [
            ("bad", "error"), ("good", "unloaded")]
        assert "worker would not stop" in results[0]["detail"]
        assert good.loaded is False


def test_a_pinned_request_does_not_reload_a_model_on_a_disabled_plugins_backend(tmp_path):
    from localm.inference.engine import Engine
    from localm.plugins.engine import PluginManager
    root = tmp_path / "installed"
    _make_backend_plugin(root, source=LOADABLE_BACKEND_PLUGIN)
    mgr = PluginManager(FastAPI(), installed_root=root, builtin_root=None)
    mgr.install("fakeexl")
    exl = Engine(str(_exl3_dir(tmp_path)))
    exl.load()
    exl.unload()
    mgr.disable("fakeexl")
    with pytest.raises(RuntimeError, match="is disabled"):
        exl.embed(["hello"])
    assert exl.loaded is False
