# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the localm MCP server plugin (plugins/mcpserver)."""

import contextlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.mcpserver.server import (
    EngineCache,
    MCPStdioServer,
    build_tools,
)
from tests.conftest import probe_double


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)


# A UNC path at a non-routable RFC5737 documentation address (TEST-NET-1), so
# even a total failure of the fix cannot dial a real host.
_UNC = r"\\192.0.2.1\share"
_UNC_FWD = "//192.0.2.1/share"
_DEVICE = r"\\.\PhysicalDrive0"


def _is_unc_or_device(s: str) -> bool:
    """Kept identical to pathsafe.is_unc_or_device_path's forbidden-prefix
    check: judged by Windows rules on every host, not gated on os.name - the
    client-supplied strings these guards cover (pull_model's `repo`,
    run_coder_task's `cwd`, generate_image's `output_path`) are refused
    unconditionally, unlike the local-path (`reject_unsafe_path_string`)
    policy which only checks `//` on Windows."""
    return s[:2] in ("\\\\", "//", "\\/", "/\\")


def _unc_calls(seen) -> list:
    """Filter, don't assert `seen == []`: an unrelated legitimate fs call on
    an ordinary path (made elsewhere during setup or the handler's own logic)
    must not fail a test whose claim is only about the malicious string."""
    return [s for s in seen if _is_unc_or_device(s)]


def _install_fs_spy(monkeypatch, method_name):
    """Record every path string that reaches Path.<method_name>(), and
    hard-fail the call when the string is UNC/device syntax. Same discipline
    as test_admin_fs_routes.py's fs_spy: assert on the absence of the syscall,
    not merely on the returned message, since the defect is the syscall (an
    SMB dial that auto-authenticates), not the response body."""
    seen: list = []
    real = getattr(Path, method_name)

    def spy(self, *a, **kw):
        s = str(self)
        seen.append(s)
        if _is_unc_or_device(s):
            raise AssertionError(
                f"Path.{method_name}() reached the filesystem with a UNC/device "
                f"string: {s!r} - this is the SMB dial (and the net-NTLMv2 "
                "leak), which happens before any status code is chosen")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, method_name, spy)
    return seen


@pytest.fixture
def exists_spy(monkeypatch):
    """pull_model's only fs sink on the UNC-rejection path."""
    return _install_fs_spy(monkeypatch, "exists")


def _stub_engine_factory(model_name):
    engine = MagicMock()
    engine.display_name = model_name
    engine.chat_stream.side_effect = lambda messages, **kw: iter(
        [f"reply-from-{model_name}"])
    engine.embed.return_value = [[0.1, 0.2]]
    # Mirror the real Engine's victim-safety attributes. A bare MagicMock
    # answers every getattr with a truthy Mock, so an idle stub would read as
    # "serving 1 request, mid-unload" to the eviction policy and never be
    # evictable.
    engine.active_requests = 0
    engine.unloading = False
    return engine


GB = 1024 ** 3


def _counting_factory():
    """Engine factory that records every load, so thrash is measurable."""
    loads = []

    def factory(model_name):
        loads.append(model_name)
        return _stub_engine_factory(model_name)

    factory.loads = loads
    return factory


def _resident_cache(default_model="m"):
    return EngineCache(default_model, engine_factory=_counting_factory())


def _fits(free_gb=20):
    """Probe context: fresh reading, plenty of free VRAM."""
    from localm.discover import GPU_PROBE_OK
    return patch("localm.discover.vram_capacity",
                 return_value=({"free": int(free_gb * GB), "total": 24 * GB},
                               GPU_PROBE_OK))


def _too_tight(free_gb=2):
    """Probe context: fresh reading, not enough room for another model."""
    from localm.discover import GPU_PROBE_OK
    return patch("localm.discover.vram_capacity",
                 return_value=({"free": int(free_gb * GB), "total": 24 * GB},
                               GPU_PROBE_OK))


def _probe_inconclusive(free_gb=20):
    """Probe context: the number looks huge but the reading was NOT taken."""
    from localm.discover import GPU_PROBE_TIMEOUT
    return patch("localm.discover.vram_capacity",
                 return_value=({"free": int(free_gb * GB), "total": 24 * GB},
                               GPU_PROBE_TIMEOUT))


def _unmeasurable():
    """Probe context: the box cannot report free VRAM at all."""
    from localm.discover import GPU_PROBE_OK
    return patch("localm.discover.vram_capacity",
                 return_value=({"total": 24 * GB}, GPU_PROBE_OK))


def _sized(gb=4):
    """Every model reports the same known footprint."""
    return patch.object(EngineCache, "_model_required_bytes",
                        lambda self, name: int(gb * GB))


def _no_vram_wait():
    """
    Neutralize the eviction path's before/after VRAM reading.

    _vram_free_reading() calls discover.vram_capacity() too, so a test that
    scripts the ADMIT probe (an iterator, or a raising side_effect) would
    otherwise have that same double consumed/hit by the unload wait as well.
    before=None makes wait_for_vram_release a documented no-op. The unload
    wait's own honesty rules have dedicated tests above.
    """
    return patch("localm.vram._vram_free_reading",
                 return_value=(None, False, None))


def _cfg(**over):
    """Patch load_config with just the residency keys the policy reads."""
    cfg = {"max_resident_models": None, "pinned_models": None}
    cfg.update(over)
    return patch("localm.config.load_config", return_value=cfg)


def _server(default_model="stub-model", enable_images=True):
    engines = EngineCache(default_model=default_model,
                          engine_factory=_stub_engine_factory)
    if default_model:
        engines.get(default_model)
    return MCPStdioServer(build_tools(engines, enable_images=enable_images)), engines


def _req(server, method, params=None, mid=1):
    return server.handle(
        {"jsonrpc": "2.0", "id": mid, "method": method,
         "params": params or {}})


class TestProtocol:
    def test_initialize(self):
        server, _ = _server()
        resp = _req(server, "initialize")
        assert resp["result"]["serverInfo"]["name"] == "localm"
        assert resp["result"]["capabilities"] == {"tools": {}}

    def test_notification_gets_no_reply(self):
        server, _ = _server()
        assert server.handle(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    def test_ping(self):
        server, _ = _server()
        assert _req(server, "ping")["result"] == {}

    def test_unknown_method_errors(self):
        server, _ = _server()
        resp = _req(server, "no/such/method")
        assert resp["error"]["code"] == -32601

    def test_tools_list_includes_all(self):
        server, _ = _server()
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        expected = {
            "chat", "list_models", "system_stats", "search_models",
            "list_model_files", "pull_model", "embed", "generate_image",
            "setup_embeddings", "remove_model", "run_doctor", "list_plugins",
            "install_plugin", "enable_plugin", "disable_plugin", "uninstall_plugin",
            "server_activity", "rerank"
        }
        assert names == expected

    def test_no_images_flag_hides_tool(self):
        server, _ = _server(enable_images=False)
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        assert "generate_image" not in names


class TestToolAnnotations:
    """MCP tool annotations. Confirmation for destructive tools belongs at the
    CLIENT, so the server DECLARES intent via the standard MCP annotations
    (destructiveHint / readOnlyHint) in tools/list. Without them an MCP client
    has no signal that remove_model / uninstall_plugin delete files."""

    def _annotations_by_name(self, server):
        return {t["name"]: t.get("annotations")
                for t in _req(server, "tools/list")["result"]["tools"]}

    def test_destructive_tools_declare_destructive_hint(self):
        """The primary oracle: the two file-deleting tools carry
        annotations.destructiveHint == true with a human-readable title. Fails
        on pre-fix master, where tools/list emits no annotations at all."""
        server, _ = _server()
        ann = self._annotations_by_name(server)
        for name in ("remove_model", "uninstall_plugin"):
            assert ann[name] is not None, f"{name} advertises no annotations"
            assert ann[name]["destructiveHint"] is True, f"{name} not destructiveHint"
            assert ann[name].get("title"), f"{name} has no human title"

    def test_read_only_tools_declare_read_only_hint(self):
        server, _ = _server()
        ann = self._annotations_by_name(server)
        for name in ("list_models", "list_plugins", "list_model_files",
                     "search_models", "system_stats", "run_doctor"):
            assert ann[name] is not None, f"{name} advertises no annotations"
            assert ann[name]["readOnlyHint"] is True, f"{name} not readOnlyHint"

    def test_destructive_tools_are_not_marked_read_only(self):
        """Negative guard: a destructive tool must never also claim readOnlyHint
        (readOnlyHint true would tell the client destructiveHint is meaningless)."""
        server, _ = _server()
        ann = self._annotations_by_name(server)
        for name in ("remove_model", "uninstall_plugin"):
            assert ann[name].get("readOnlyHint") is not True

    def test_plain_tools_have_no_annotations_key_leaked(self):
        """A tool with no annotations (e.g. chat) must not carry an empty/None
        annotations field - the key is present only when there is a hint."""
        server, _ = _server()
        entries = {t["name"]: t for t in _req(server, "tools/list")["result"]["tools"]}
        assert "annotations" not in entries["chat"]


class TestToolCalls:
    def test_chat_returns_model_output(self):
        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "chat", "arguments": {"prompt": "hi"}})
        result = resp["result"]
        assert result["isError"] is False
        assert result["content"][0]["text"] == "reply-from-stub-model"

    def test_chat_model_override(self):
        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "chat",
                     "arguments": {"prompt": "hi", "model": "other-model"}})
        assert resp["result"]["content"][0]["text"] == "reply-from-other-model"

    def test_chat_missing_prompt_is_error(self):
        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "chat", "arguments": {}})
        assert resp["result"]["isError"] is True

    def test_embed_returns_vectors(self):
        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "embed", "arguments": {"texts": ["a"]}})
        assert json.loads(resp["result"]["content"][0]["text"]) == [[0.1, 0.2]]

    def test_unknown_tool_is_jsonrpc_error(self):
        server, _ = _server()
        resp = _req(server, "tools/call", {"name": "nope", "arguments": {}})
        assert resp["error"]["code"] == -32602

    @pytest.mark.parametrize("name", [["chat"], {"chat": 1}, None, 7, 1.5, True, ""],
                             ids=["list", "dict", "none", "int", "float", "bool", "empty"])
    def test_a_tool_name_that_is_not_a_known_string_is_invalid_params(self, name):
        server, _ = _server()
        resp = _req(server, "tools/call", {"name": name, "arguments": {}})
        assert resp["error"]["code"] == -32602
        assert resp["id"] == 1

    def test_a_missing_tool_name_is_invalid_params(self):
        server, _ = _server()
        resp = _req(server, "tools/call", {"arguments": {}})
        assert resp["error"]["code"] == -32602

    @pytest.mark.parametrize("params", [[1], "chat", 5, True])
    def test_params_that_are_not_an_object_are_invalid_params(self, params):
        server, _ = _server()
        resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                              "params": params})
        assert resp["error"]["code"] == -32602

    @pytest.mark.parametrize("meta", [["x"], {"progressToken": ["x"]}, {"progressToken": {}},
                                      "tok", 3])
    def test_a_malformed_meta_does_not_fail_the_call(self, meta):
        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "chat", "arguments": {"prompt": "hi"}, "_meta": meta})
        assert resp["result"]["isError"] is False

    def test_handler_crash_becomes_tool_error_not_protocol_error(self):
        server, engines = _server()
        server.tools["chat"]["handler"] = MagicMock(side_effect=RuntimeError("boom"))
        resp = _req(server, "tools/call",
                    {"name": "chat", "arguments": {"prompt": "x"}})
        assert "error" not in resp
        assert resp["result"]["isError"] is True
        assert "boom" in resp["result"]["content"][0]["text"]

    def test_list_models_reads_registry(self):
        server, _ = _server()
        with patch("localm.config.load_registry",
                   return_value={"m1": {"path": "x", "source": "local"}}):
            resp = _req(server, "tools/call",
                        {"name": "list_models", "arguments": {}})
        assert "m1" in resp["result"]["content"][0]["text"]

    def test_list_models_survives_malformed_entries(self):
        # One malformed entry does not blank or crash the whole MCP listing: the
        # good model still lists and each bad entry is shown as corrupt.
        server, _ = _server()
        bad_reg = {
            "good": {"path": "x", "source": "local"},
            "bad_str": "oops",
            "bad_null": None,
            "bad_nopath": {"source": "local"},
        }
        with patch("localm.config.load_registry", return_value=bad_reg):
            resp = _req(server, "tools/call",
                        {"name": "list_models", "arguments": {}})
        text = resp["result"]["content"][0]["text"]
        assert resp["result"].get("isError") in (None, False)
        assert "good" in text
        assert text.count("corrupt") == 3


class TestEngineCache:
    def test_same_model_reuses_engine(self):
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        assert cache.get(None) is cache.get(None)

    def test_model_switch_unloads_previous(self):
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        first = cache.get("a")
        second = cache.get("b")
        assert first is not second
        first.unload.assert_called_once()

    def test_model_switch_waits_for_vram_release(self):
        """A model switch must poll for the previous model's VRAM to actually
        free before loading the next one (TDR-hang guard, shared with the
        /v1/models/unload endpoint's own use of wait_for_vram_release)."""
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        cache.get("a")
        with patch("localm.discover.vram_info", return_value={"free": 1_000_000_000}), \
             patch("localm.vram.wait_for_vram_release",
                   return_value=(True, 2_000_000_000)) as mock_wait:
            cache.get("b")
        mock_wait.assert_called_once()
        assert mock_wait.call_args.kwargs["before_bytes"] == 1_000_000_000

    def test_vram_unmeasurable_does_not_block_switch(self):
        """When VRAM cannot be read at all (no GPU/torch), the wait is a no-op -
        matches wait_for_vram_release's own before_bytes=None contract."""
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        cache.get("a")
        with patch("localm.discover.vram_info", return_value={}):
            second = cache.get("b")   # must not hang/raise
        assert second is not None

    def test_switch_release_detected_via_combined_split_capacity(self):
        """The switch's before/after free-VRAM delta must be measured against
        discover.vram_capacity() (combined split capacity), not just the single
        main GPU: a model that frees VRAM mostly on a NON-main split device must
        still be detected as released within the real (not mocked)
        wait_for_vram_release poll."""
        from localm.config import load_config as real_load_config
        base_cfg = real_load_config()
        GB = 1024 ** 3
        states = iter([
            # before: GPU0 (main) 10GB free, GPU1 5GB free -> combined 15GB
            [{"index": 0, "name": "A", "total": 16 * GB, "free": 10 * GB},
             {"index": 1, "name": "B", "total": 16 * GB, "free": 5 * GB}],
            # after: freed mostly on GPU1 - GPU0 unchanged, GPU1 +10GB free
            [{"index": 0, "name": "A", "total": 16 * GB, "free": 10 * GB},
             {"index": 1, "name": "B", "total": 16 * GB, "free": 15 * GB}],
        ])
        last = []

        def _list_gpus():
            nonlocal last
            last = next(states, last)
            return last

        logged = []
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        cache.get("a")
        with patch("localm.discover.list_gpus", side_effect=_list_gpus), \
             patch("localm.discover.settle_gpu_choice"), \
             patch("localm.config.load_config",
                   return_value={**base_cfg, "gpu_split_indices": [0, 1]}), \
             patch("localm.plugins.mcpserver.server._log", logged.append):
            second = cache.get("b")
        assert second is not None
        assert not any("did not rise" in m for m in logged), (
            "combined split free must show a rise (detected quickly, no "
            f"timeout warning) even though the single main GPU (10GB -> "
            f"10GB) alone never would: {logged}")

    def test_process_scoped_no_rise_logs_could_not_confirm_not_did_not_rise(self):
        """On a Windows/AMD process-scoped reading, the model-switch VRAM check
        must NOT log the false 'did not rise'. The reading is blind to the
        previous model's VRAM (it lives in an isolated worker), so a no-rise
        there proves nothing."""
        from localm.config import load_config as real_load_config
        from localm.discover import GPU_PROBE_OK
        GB = 1024 ** 3
        base_cfg = real_load_config()

        def _list_gpus(*, deadline=None, return_status=False):
            served = [{"index": 0, "name": "A", "total": 16 * GB, "free": 10 * GB,
                       "free_scope": "process"}]
            return (served, GPU_PROBE_OK) if return_status else served

        logged = []
        cache = EngineCache("m", engine_factory=_stub_engine_factory)
        cache.get("a")
        with patch("localm.discover.list_gpus", side_effect=_list_gpus), \
             patch("localm.config.load_config",
                   return_value={k: v for k, v in base_cfg.items()
                                 if k != "gpu_split_indices"}), \
             patch("localm.vram.wait_for_vram_release", return_value=(False, 10 * GB)), \
             patch("localm.plugins.mcpserver.server._log", logged.append):
            second = cache.get("b")
        assert second is not None
        assert any("could not confirm" in m for m in logged), (
            f"a fresh but process-scoped no-rise must be reported as unconfirmable: {logged}")
        assert not any("did not rise" in m for m in logged), (
            f"logged a false 'did not rise' on a blind process-scoped reading: {logged}")

    def test_shutdown_unloads_every_resident_engine(self):
        """N resident means N to free: unloading only the most recent one would
        leave the rest holding VRAM past process exit."""
        cache = _resident_cache()
        with _fits(), _sized():
            a, b = cache.get("a"), cache.get("b")
        assert cache.resident == ["a", "b"]
        cache.unload_all()
        a.unload.assert_called_once()
        b.unload.assert_called_once()
        assert cache.resident == []
        assert cache._engine is None

    def test_shutdown_reports_a_failed_unload_instead_of_swallowing_it(self):
        """A native free that failed is what leaves VRAM pinned after exit, so
        shutdown must report it rather than staying silent."""
        cache = _resident_cache()
        with _fits(), _sized():
            a = cache.get("a")
            cache.get("b")
        a.unload.side_effect = RuntimeError("native free blew up")
        logged = []
        with patch("localm.plugins.mcpserver.server._log", logged.append):
            cache.unload_all()          # must not raise
        assert any("failed to unload a at shutdown" in m for m in logged), logged
        assert cache.resident == []

    def test_no_default_falls_back_to_first_registered(self):
        cache = EngineCache(None, engine_factory=_stub_engine_factory)
        with patch("localm.config.load_registry",
                   return_value={"zeta": {}, "alpha": {}}):
            assert cache.resolve_model(None) == "alpha"

    def test_no_default_skips_a_speech_to_text_model(self):
        reg = {"Qwen3-ASR-0.6B": {"model_type": "llm", "path": "asr/Qwen3-ASR-0.6B.gguf"},
               "qwen2.5-7b-instruct": {"model_type": "llm", "path": "q/qwen2.5-7b-instruct.gguf"}}
        assert sorted(reg)[0] == "Qwen3-ASR-0.6B"
        cache = EngineCache(None, engine_factory=_stub_engine_factory)
        with patch("localm.config.load_registry", return_value=reg):
            assert cache.resolve_model(None) == "qwen2.5-7b-instruct"

    def test_no_default_uses_a_speech_to_text_model_when_it_is_the_only_one(self):
        reg = {"Qwen3-ASR-0.6B": {"model_type": "llm", "path": "asr/Qwen3-ASR-0.6B.gguf"}}
        cache = EngineCache(None, engine_factory=_stub_engine_factory)
        with patch("localm.config.load_registry", return_value=reg):
            assert cache.resolve_model(None) == "Qwen3-ASR-0.6B"

    def test_empty_registry_raises_helpfully(self):
        cache = EngineCache(None, engine_factory=_stub_engine_factory)
        with patch("localm.config.load_registry", return_value={}):
            with pytest.raises(ValueError, match="localm pull"):
                cache.resolve_model(None)


class TestEngineCacheMultiResidency:
    """
    Parity with the HTTP server: a second model that provably fits loads
    ALONGSIDE the first instead of evicting it.
    """

    def test_both_models_stay_resident_when_they_fit(self):
        """THE parity case: measurable, sufficient free VRAM -> zero eviction."""
        cache = _resident_cache()
        with _fits(free_gb=20), _sized(gb=4), _cfg():
            a = cache.get("a")
            b = cache.get("b")
        assert a is not b
        a.unload.assert_not_called()
        assert cache.resident == ["a", "b"]
        assert cache._engines["a"] is a and cache._engines["b"] is b

    def test_resident_model_is_returned_without_reloading(self):
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
            cache.get("b")
            assert cache.get("a") is a
        assert cache._factory.loads == ["a", "b"]

    def test_alternating_requests_do_not_thrash(self):
        """A,B,A,B,A,B on a box with room must load each model exactly once."""
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            for _ in range(3):
                cache.get("a")
                cache.get("b")
        assert cache._factory.loads == ["a", "b"], (
            f"thrashed: {cache._factory.loads}")
        assert cache.resident == ["a", "b"]

    def test_reusing_a_resident_model_updates_recency(self):
        """LRU order decides the victim, so a reuse must count as a use."""
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            cache.get("a")
            cache.get("b")
            cache.get("a")                     # 'a' is now MRU, 'b' the LRU
        assert cache.resident == ["b", "a"]

    def test_second_model_that_does_not_fit_evicts_the_lru_peer(self):
        cache = _resident_cache()
        with _fits(free_gb=20), _sized(gb=4), _cfg():
            a = cache.get("a")
        with _too_tight(free_gb=2), _sized(gb=4), _cfg():
            b = cache.get("b")
        a.unload.assert_called_once()
        assert cache.resident == ["b"]
        assert cache._engines["b"] is b

    @pytest.mark.parametrize("need_gb,resident", [(8, ["b"]), (6, ["a", "b"])])
    def test_the_backend_full_offload_need_decides_whether_the_lru_peer_goes(
            self, need_gb, resident):
        cache = _resident_cache()
        with _fits(free_gb=20), _sized(gb=4), _cfg():
            a = cache.get("a")
        with _fits(free_gb=7), _no_vram_wait(), _sized(gb=4), _cfg(),                 patch.object(EngineCache, "_backend_need_bytes",
                             lambda self, name: need_gb * GB):
            cache.get("b")
        assert cache.resident == resident
        assert a.unload.call_count == (0 if "a" in resident else 1)

    def test_backend_need_reads_the_registered_models_backend(self):
        from types import SimpleNamespace
        cache = _resident_cache()
        sized = SimpleNamespace(full_offload_vram_bytes=lambda: 9 * GB)
        with patch("localm.model_manager.get_model_info",
                   return_value=("models/b.gguf", "b")),                 patch("localm.inference.engine.create_backend",
                      return_value=sized) as made:
            assert cache._backend_need_bytes("b") == 9 * GB
        made.assert_called_once_with("models/b.gguf", mmproj_path=None)

    def test_backend_need_sizes_the_load_with_its_projector(self):
        from types import SimpleNamespace
        cache = _resident_cache()
        sized = SimpleNamespace(full_offload_vram_bytes=lambda: 9 * GB)
        with patch("localm.model_manager.get_model_info",
                   return_value=("models/b.gguf", "b")), \
                patch("localm.model_manager.get_model_mmproj",
                      return_value="models/mmproj-b.gguf"), \
                patch("localm.inference.engine.create_backend",
                      return_value=sized) as made:
            assert cache._backend_need_bytes("b") == 9 * GB
        made.assert_called_once_with("models/b.gguf", mmproj_path="models/mmproj-b.gguf")

    @pytest.mark.parametrize("backend,info", [
        (object(), ("models/b", "b")),
        (None, None),
    ])
    def test_backend_need_is_unknown_without_a_sizing_backend(self, backend, info):
        cache = _resident_cache()
        with patch("localm.model_manager.get_model_info", return_value=info),                 patch("localm.inference.engine.create_backend",
                      return_value=backend) as made:
            assert cache._backend_need_bytes("b") is None
        assert made.call_count == (0 if info is None else 1)

    def test_backend_need_is_unknown_when_sizing_fails(self):
        cache = _resident_cache()
        with patch("localm.model_manager.get_model_info",
                   return_value=("models/b.gguf", "b")),                 patch("localm.inference.engine.create_backend",
                      side_effect=ValueError("bad file")):
            assert cache._backend_need_bytes("b") is None

    def test_eviction_picks_the_lru_and_leaves_the_rest_resident(self):
        cache = _resident_cache()
        with _fits(free_gb=20), _sized(gb=4), _cfg():
            a, b = cache.get("a"), cache.get("b")
        # Room for one more only after something goes: free rises as each
        # victim is freed, so the loop stops after the first eviction.
        frees = iter([2 * GB, 20 * GB])
        from localm.discover import GPU_PROBE_OK
        with patch("localm.discover.vram_capacity",
                   side_effect=lambda *a_, **k: ({"free": next(frees),
                                                  "total": 24 * GB},
                                                 GPU_PROBE_OK)), \
             _no_vram_wait(), _sized(gb=4), _cfg():
            cache.get("c")
        a.unload.assert_called_once()          # 'a' was least recently used
        b.unload.assert_not_called()           # 'b' survives
        assert cache.resident == ["b", "c"]

    def test_eviction_never_targets_the_requested_model(self):
        """Reloading a resident model must never free the model itself."""
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        with _too_tight(), _sized(), _cfg():
            again = cache.get("a")
        assert again is a
        a.unload.assert_not_called()
        assert cache._factory.loads == ["a"]

    def test_a_busy_engine_is_not_evicted(self, monkeypatch):
        import localm.plugins.mcpserver.server as srv
        # 'a' never frees, so the room wait runs to its bound; keep it short.
        monkeypatch.setattr(srv, "BUSY_POLL_SECONDS", 0.01)
        monkeypatch.setattr(srv, "BUSY_WAIT_SECONDS", 0.05)
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a, b = cache.get("a"), cache.get("b")
        a.active_requests = 1                  # 'a' is mid-generation
        with _too_tight(), _sized(), _cfg(), _no_vram_wait(), \
                pytest.raises(srv.ModelBusyError, match="a is still serving"):
            cache.get("c")
        a.unload.assert_not_called()
        b.unload.assert_called_once()
        # Refused, not stacked: 'c' was never built.
        assert cache._factory.loads == ["a", "b"]
        assert cache.resident == ["a"]

    def test_room_wait_lets_a_serving_resident_free_itself(self, monkeypatch):
        """The only candidate is serving a request: the load WAITS for it to
        finish, then evicts it, instead of loading on top of it."""
        import threading
        import localm.plugins.mcpserver.server as srv
        monkeypatch.setattr(srv, "BUSY_POLL_SECONDS", 0.01)
        monkeypatch.setattr(srv, "BUSY_WAIT_SECONDS", 5.0)
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        a.active_requests = 1
        polls = []
        real_fits = srv.EngineCache._fits_alongside

        def counting_fits(self, name, required):
            polls.append(name)
            return real_fits(self, name, required)

        monkeypatch.setattr(srv.EngineCache, "_fits_alongside", counting_fits)
        logged = []

        def log(message):
            logged.append(message)
            # 'a' finishes its request only once the load is waiting for it.
            if "waiting for ['a']" in message:
                threading.Timer(0.05, lambda: setattr(a, "active_requests", 0)).start()

        with _too_tight(), _sized(), _cfg(), _no_vram_wait(), \
             patch.object(srv, "_log", log):
            cache.get("b")
        a.unload.assert_called_once()
        assert cache.resident == ["b"]
        # One probe for the wait, not one per poll: the resident set does not
        # change while a busy peer is merely being waited for.
        assert polls == ["b"], polls
        assert any("waiting for ['a']" in m for m in logged), logged
        assert not any("loading it anyway" in m for m in logged), logged

    def test_room_wait_gives_up_after_the_bound_and_refuses(self, monkeypatch):
        """Past the bound the load is REFUSED, never stacked on the busy peer:
        a wrong permit here is a native OOM, a refusal is a retry."""
        import localm.plugins.mcpserver.server as srv
        monkeypatch.setattr(srv, "BUSY_POLL_SECONDS", 0.01)
        monkeypatch.setattr(srv, "BUSY_WAIT_SECONDS", 0.05)
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        a.active_requests = 1
        logged = []
        with _too_tight(), _sized(), _cfg(), _no_vram_wait(), \
             patch.object(srv, "_log", logged.append), \
             pytest.raises(srv.ModelBusyError) as excinfo:
            cache.get("b")
        a.unload.assert_not_called()
        assert cache.resident == ["a"]
        assert cache._factory.loads == ["a"]
        assert "still serving" in str(excinfo.value)
        assert not any("loading it anyway" in m for m in logged), logged

    def test_room_wait_is_bounded_by_wall_clock_including_the_probe(self, monkeypatch):
        """The bound counts elapsed time, probe included, and the probe is not
        repeated on every poll of a busy peer."""
        import time
        import localm.plugins.mcpserver.server as srv
        monkeypatch.setattr(srv, "BUSY_POLL_SECONDS", 0.01)
        monkeypatch.setattr(srv, "BUSY_WAIT_SECONDS", 0.3)
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        a.active_requests = 1
        probes = []

        def slow_fits(self, name, required):
            probes.append(time.monotonic())
            time.sleep(0.2)
            return False

        monkeypatch.setattr(srv.EngineCache, "_fits_alongside", slow_fits)
        t0 = time.monotonic()
        with _sized(), _cfg(), _no_vram_wait(), pytest.raises(srv.ModelBusyError):
            cache.get("b")
        elapsed = time.monotonic() - t0
        assert len(probes) == 1, probes
        assert elapsed < 1.5, f"the wait ran past its bound: {elapsed:.2f}s"
        assert cache.resident == ["a"]

    def test_a_pin_that_lands_before_the_eviction_keeps_the_engine(self, monkeypatch):
        """The residency check and the pin are one operation: an eviction that
        loses the race to a pin leaves the engine alone (and resident), and a
        pin that loses to the eviction is refused."""
        from localm.inference import residency
        import localm.plugins.mcpserver.server as srv
        monkeypatch.setattr(srv, "BUSY_POLL_SECONDS", 0.01)
        monkeypatch.setattr(srv, "BUSY_WAIT_SECONDS", 0.05)
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        # Arm 1: the pin lands first.
        assert residency.try_pin_engine(a, check=lambda: cache.is_resident("a", a))
        assert cache._evict("a", loading="b") is False
        a.unload.assert_not_called()
        assert cache.resident == ["a"]
        residency.unpin_engine(a)
        # Arm 2: the eviction lands first.
        with _no_vram_wait():
            assert cache._evict("a", loading="b") is True
        a.unload.assert_called_once()
        assert cache.resident == []
        assert a.unloading is True
        assert residency.try_pin_engine(a, check=lambda: cache.is_resident("a", a)) is False
        assert a.active_requests == 0

    def test_unmeasurable_vram_falls_back_to_single_resident(self):
        """A box that cannot report free VRAM must behave exactly as before:
        never stack on an unknown, best-effort single-resident."""
        cache = _resident_cache()
        with _unmeasurable(), _sized(), _cfg():
            a = cache.get("a")
            cache.get("b")
        a.unload.assert_called_once()
        assert cache.resident == ["b"]

    def test_inconclusive_probe_falls_back_to_single_resident(self):
        """A stale/timed-out reading that happens to look huge must not admit a
        stacked load - that is the direction that OOMs the driver."""
        cache = _resident_cache()
        with _probe_inconclusive(free_gb=100), _sized(gb=1), _cfg():
            a = cache.get("a")
            cache.get("b")
        a.unload.assert_called_once()
        assert cache.resident == ["b"]

    def test_unknown_footprint_falls_back_to_single_resident(self):
        """An unregistered/unreadable model cannot be proven to fit, so it gets
        the card to itself rather than being assumed free."""
        cache = _resident_cache()
        with _fits(free_gb=100), _cfg(), \
             patch.object(EngineCache, "_model_required_bytes",
                          lambda self, name: None):
            a = cache.get("a")
            cache.get("b")
        a.unload.assert_called_once()

    def test_resident_but_unloaded_engine_still_goes_through_the_vram_gate(self):
        """A constructed-but-unloaded engine holds NO VRAM, so the free-VRAM
        probe cannot see it. Handing it straight back would let the caller's
        chat_stream() load it on top of whatever else is resident with no gate
        at all - a permit-direction hole. pull_model reaches exactly this state:
        it calls get() and nothing else. http_server's fast path carries the
        same `.loaded` check for the same reason."""
        def unloaded_factory(name):
            e = _stub_engine_factory(name)
            e.loaded = False
            return e

        cache = EngineCache("m", engine_factory=unloaded_factory)
        with _fits(), _sized(), _cfg():
            first = cache.get("a")          # pull_model-style: never loaded
        probed = []
        real = EngineCache._fits_alongside
        with _fits(), _sized(), _cfg(), \
             patch.object(EngineCache, "_fits_alongside",
                          lambda self, n, r: (probed.append(n), real(self, n, r))[1]):
            again = cache.get("a")
        assert again is first, "the pulled engine must be reused, not replaced"
        assert probed == ["a"], (
            f"an unloaded resident engine skipped the VRAM gate: probed={probed}")

    def test_loaded_resident_engine_skips_the_gate(self):
        """Guard on the test above: a genuinely loaded model must still be the
        cheap fast path, with no probe at all."""
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            cache.get("a")
        probed = []
        real = EngineCache._fits_alongside
        with _cfg(), patch.object(EngineCache, "_fits_alongside",
                                  lambda self, n, r: (probed.append(n),
                                                      real(self, n, r))[1]):
            cache.get("a")
        assert probed == [], f"a loaded resident model was re-probed: {probed}"

    def test_a_failed_probe_is_not_read_as_headroom(self):
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            a = cache.get("a")
        logged = []
        with patch("localm.discover.vram_capacity",
                   side_effect=RuntimeError("driver wedged")), \
             _no_vram_wait(), _sized(), _cfg(), \
             patch("localm.plugins.mcpserver.server._log", logged.append):
            cache.get("b")
        a.unload.assert_called_once()
        assert any("VRAM probe failed" in m for m in logged), logged


class TestResidencyKnobs:
    def test_cap_forces_eviction_even_when_vram_fits(self):
        """The point of the knob: 'keep at most N', regardless of headroom."""
        cache = _resident_cache()
        with _fits(free_gb=100), _sized(gb=1), _cfg(max_resident_models=1):
            a = cache.get("a")
            cache.get("b")
        a.unload.assert_called_once()
        assert cache.resident == ["b"]

    def test_cap_of_two_keeps_two_and_evicts_the_third(self):
        cache = _resident_cache()
        with _fits(free_gb=100), _sized(gb=1), _cfg(max_resident_models=2):
            a, b = cache.get("a"), cache.get("b")
            assert cache.resident == ["a", "b"]
            cache.get("c")
        a.unload.assert_called_once()
        b.unload.assert_not_called()
        assert cache.resident == ["b", "c"]

    def test_default_config_does_not_cap(self):
        """Defaults must reproduce the unknobbed policy exactly."""
        cache = _resident_cache()
        with _fits(free_gb=100), _sized(gb=1), _cfg():
            cache.get("a")
            cache.get("b")
            cache.get("c")
        assert cache.resident == ["a", "b", "c"]

    def test_pinned_model_is_never_the_victim(self):
        cache = _resident_cache()
        with _fits(), _sized(), _cfg(pinned_models=["a"]):
            a, b = cache.get("a"), cache.get("b")
        with _too_tight(), _sized(), _cfg(pinned_models=["a"]):
            cache.get("c")
        a.unload.assert_not_called()           # pinned, though least recent
        b.unload.assert_called_once()
        assert "a" in cache.resident

    def test_pin_plus_cap_keeps_the_pinned_pair_resident(self):
        """The user-facing ask: 'keep these two', not LRU roulette."""
        cache = _resident_cache()
        knobs = dict(max_resident_models=2, pinned_models=["a", "b"])
        with _fits(free_gb=100), _sized(gb=1), _cfg(**knobs):
            a, b = cache.get("a"), cache.get("b")
            cache.get("c")                     # over cap, but both peers pinned
        a.unload.assert_not_called()
        b.unload.assert_not_called()
        assert set(cache.resident) == {"a", "b", "c"}

    def test_unevictable_load_says_the_policy_was_missed(self):
        """When pins leave nothing evictable the load still proceeds (a stdio
        tool call has no useful 'try later'), but it must SAY the cap was
        missed rather than pretend it held."""
        cache = _resident_cache()
        knobs = dict(max_resident_models=1, pinned_models=["a"])
        logged = []
        with _fits(free_gb=100), _sized(gb=1), _cfg(**knobs), \
             patch("localm.plugins.mcpserver.server._log", logged.append):
            cache.get("a")
            cache.get("b")
        assert any("resident cap" in m and "loading it anyway" in m
                   for m in logged), logged
        assert set(cache.resident) == {"a", "b"}

    def test_invalid_cap_is_ignored_not_coerced(self):
        cache = _resident_cache()
        with _fits(free_gb=100), _sized(gb=1), _cfg(max_resident_models=0):
            cache.get("a")
            cache.get("b")
        assert cache.resident == ["a", "b"]     # ignored, not treated as 1


class TestEngineCacheBackCompat:
    """_engine/_loaded_name predate multi-residency and stay as MRU views."""

    def test_engine_and_loaded_name_track_the_most_recent_model(self):
        cache = _resident_cache()
        with _fits(), _sized(), _cfg():
            cache.get("a")
            b = cache.get("b")
            assert cache._engine is b
            assert cache._loaded_name == "b"
            a = cache.get("a")
            assert cache._engine is a
            assert cache._loaded_name == "a"

    def test_empty_cache_reports_no_engine(self):
        cache = _resident_cache()
        assert cache._engine is None
        assert cache._loaded_name is None


class TestStdioLoop:
    def test_full_round_trip(self):
        """Feed a complete client session through the stdio loop."""
        server, _ = _server()
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {}}),
            json.dumps({"jsonrpc": "2.0",
                        "method": "notifications/initialized"}),
            "this is not json",   # answered with a parse error, not a crash
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                        "params": {"name": "chat",
                                   "arguments": {"prompt": "hello"}}}),
        ]
        stdin = io.StringIO("\n".join(lines) + "\n")
        stdout = io.StringIO()
        server.run_stdio(stdin=stdin, stdout=stdout)

        responses = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert len(responses) == 3          # init + parse error + call; notification silent
        assert responses[0]["id"] == 1
        assert responses[1]["id"] is None and responses[1]["error"]["code"] == -32700
        assert responses[2]["id"] == 2
        assert responses[2]["result"]["content"][0]["text"] == "reply-from-stub-model"

    @pytest.mark.parametrize("name", [["run_coder_task"], {"run_coder_task": 1}, None, 7,
                                      1.5, True],
                             ids=["list", "dict", "none", "int", "float", "bool"])
    def test_a_tool_name_that_is_not_a_string_is_answered_and_the_loop_keeps_serving(self, name):
        server, _ = _server()
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        ]
        stdout = io.StringIO()
        server.run_stdio(stdin=io.StringIO("\n".join(lines) + "\n"), stdout=stdout)
        responses = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert [r["id"] for r in responses] == [1, 2]
        assert responses[0]["error"]["code"] == -32602
        assert responses[1]["result"] == {}

    def test_a_batch_with_a_non_string_tool_name_is_answered_per_member(self):
        server, _ = _server()
        batch = [{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                  "params": {"name": ["x"]}},
                 {"jsonrpc": "2.0", "id": 2, "method": "ping"}]
        stdout = io.StringIO()
        server.run_stdio(stdin=io.StringIO(json.dumps(batch) + "\n"), stdout=stdout)
        replies = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert replies[0]["error"]["code"] == -32602 and replies[1]["result"] == {}

    def test_stdout_is_pure_jsonrpc(self):
        """Every stdout line must parse as JSON - no log contamination."""
        server, _ = _server()
        stdin = io.StringIO(json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n")
        stdout = io.StringIO()
        server.run_stdio(stdin=stdin, stdout=stdout)
        for line in stdout.getvalue().splitlines():
            json.loads(line)   # raises if anything non-JSON leaked


class TestClientServerIntegration:
    def test_own_client_can_drive_own_server(self, tmp_path):
        """localcoder's MCP client talks to localm's MCP server in-process
        logic via subprocess - the two halves must interoperate."""
        import sys
        import textwrap
        bridge = tmp_path / "bridge.py"
        bridge.write_text(textwrap.dedent("""\
            from unittest.mock import MagicMock
            from localm.plugins.mcpserver.server import (
                EngineCache, MCPStdioServer, build_tools)

            def factory(name):
                e = MagicMock()
                e.chat_stream.side_effect = lambda m, **k: iter(["pong"])
                return e

            engines = EngineCache("stub", engine_factory=factory)
            MCPStdioServer(build_tools(engines, enable_images=False)).run_stdio()
        """), encoding="utf-8")

        from localm.plugins.coder.mcp import MCPServer
        client = MCPServer("self", sys.executable, [str(bridge)])
        try:
            client.start()
            expected = {
                "chat", "list_models", "system_stats", "search_models",
                "list_model_files", "pull_model", "embed",
                "setup_embeddings", "remove_model", "run_doctor", "list_plugins",
                "install_plugin", "enable_plugin", "disable_plugin",
                "uninstall_plugin", "server_activity", "rerank",
            }
            assert {t["name"] for t in client.tools} == expected
            res = client.call_tool("chat", {"prompt": "ping"})
            assert res.ok
            assert res.output == "pong"
        finally:
            client.stop()


class TestMcpCliGate:
    """The MCP server became an optional plugin (Phase 3): `localm mcp` refuses to
    serve unless the mcp plugin is enabled, but --print-config always works."""

    @pytest.fixture
    def cfg_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        import localm.config as _cfg
        monkeypatch.setattr(_cfg, "HOME_DIR", tmp_path)
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(_cfg, "CONFIG_FILE", tmp_path / "config.json")
        monkeypatch.setattr(_cfg, "REGISTRY_FILE", tmp_path / "registry.json")
        return _cfg

    def test_refuses_when_not_installed(self, cfg_env):
        from click.testing import CliRunner
        from localm.plugins.mcpserver.cli import main
        result = CliRunner().invoke(main, [])
        assert result.exit_code == 1
        assert "not active" in result.output.lower()
        assert "localm plugin install mcp" in result.output

    def test_print_config_works_when_not_installed(self, cfg_env):
        from click.testing import CliRunner
        from localm.plugins.mcpserver.cli import main
        result = CliRunner().invoke(main, ["--print-config"])
        assert result.exit_code == 0
        assert "mcpServers" in result.output
        assert "localm plugin install mcp" in result.output

    def test_serves_when_installed(self, cfg_env, monkeypatch):
        from click.testing import CliRunner
        from localm.plugins.engine import PluginManager
        PluginManager(None).set_installed_state("mcp", True)   # copy store->installed + enable
        called = {}
        import localm.plugins.mcpserver.server as server
        monkeypatch.setattr(server, "serve_stdio",
                            lambda **k: called.setdefault("ok", True))
        from localm.plugins.mcpserver.cli import main
        result = CliRunner().invoke(main, [])
        assert result.exit_code == 0
        assert called.get("ok") is True

    def test_installed_but_disabled_refuses(self, cfg_env):
        """Installed-but-disabled (the two-axis case) must NOT serve."""
        from click.testing import CliRunner
        from localm.plugins.engine import PluginManager
        mgr = PluginManager(None)
        mgr.set_installed_state("mcp", True)
        mgr.set_enabled_state("mcp", False)                   # installed, disabled
        from localm.plugins.mcpserver.cli import main
        result = CliRunner().invoke(main, [])
        assert result.exit_code == 1
        assert "not active" in result.output.lower()

    def test_mcp_plugin_available_not_installed_by_default(self, cfg_env):
        from localm.plugins.engine import PluginManager
        state = {p["name"]: p for p in PluginManager(None).api_state()["plugins"]}
        assert "mcp" in state                   # in the available catalog
        assert state["mcp"]["installed"] is False
        assert state["mcp"]["available"] is True
        assert state["mcp"]["scope"] == "mcp"

    def test_print_config_uses_os_correct_path(self, cfg_env, monkeypatch):
        """FAC-14: the Claude Desktop path must match the OS, not hardcode %APPDATA%.

        Drives all three OS branches by patching sys.platform (cli.py reads it at
        call time), so the test proves the fix regardless of the host platform -
        the previous version only asserted the host's own branch, which on
        Windows matched the pre-fix hardcoded %APPDATA% too (a weak guard)."""
        import sys
        from click.testing import CliRunner
        from localm.plugins.mcpserver.cli import main
        cases = {
            "win32": "%APPDATA%\\Claude\\claude_desktop_config.json",
            "darwin": "Library/Application Support/Claude/claude_desktop_config.json",
            "linux": "/.config/Claude/claude_desktop_config.json",
        }
        for plat, expected in cases.items():
            monkeypatch.setattr(sys, "platform", plat)
            out = CliRunner().invoke(main, ["--print-config"]).output
            assert expected in out, f"{plat}: expected {expected!r} in output"
        # the macOS path must NOT be the windows one
        monkeypatch.setattr(sys, "platform", "darwin")
        assert "%APPDATA%" not in CliRunner().invoke(main, ["--print-config"]).output


# --------------------------------------------------------------------------- #
#  Robustness: a malformed JSON-RPC payload must not crash the stdio loop      #
# --------------------------------------------------------------------------- #

class TestStdioRobustness:
    def test_batch_array_is_handled_not_crashed(self):
        """A JSON-RPC batch array must be processed element by element."""
        server, _ = _server()
        batch = json.dumps([
            {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        ])
        stdout = io.StringIO()
        server.run_stdio(stdin=io.StringIO(batch + "\n"), stdout=stdout)
        ids = {json.loads(l)["id"] for l in stdout.getvalue().splitlines()}
        assert ids == {1, 2}

    def test_scalar_and_null_lines_do_not_crash(self):
        """A bare scalar / null parses but is not a request object."""
        server, _ = _server()
        stdout = io.StringIO()
        server.run_stdio(stdin=io.StringIO('123\n"hi"\ntrue\nnull\n'), stdout=stdout)
        responses = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert len(responses) == 4
        assert all(r["error"]["code"] == -32600 for r in responses)

    @pytest.mark.parametrize("line", [
        pytest.param("{not json", id="malformed"),
        pytest.param("9" * 4301, id="integer_past_the_conversion_limit"),
        pytest.param('{"jsonrpc": "2.0", "id": ' + "9" * 4301 + ', "method": "ping"}',
                     id="id_past_the_conversion_limit"),
        pytest.param("[" * 10000, id="array_nested_10000_deep"),
        pytest.param('{"a":' * 10000, id="object_nested_10000_deep")])
    def test_an_unparseable_line_gets_a_parse_error_reply_and_the_server_keeps_serving(self, line):
        server, _ = _server()
        stdout = io.StringIO()
        ping = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "ping"})
        server.run_stdio(stdin=io.StringIO(line + "\n" + ping + "\n"), stdout=stdout)
        replies = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert replies[0] == {"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32700,
                                        "message": "Parse error: the line is not valid JSON"}}
        assert replies[1] == {"jsonrpc": "2.0", "id": 5, "result": {}}
        assert len(replies) == 2

    def test_a_4300_digit_id_is_still_answered(self):
        server, _ = _server()
        stdout = io.StringIO()
        big = int("9" * 4300)
        server.run_stdio(stdin=io.StringIO(
            '{"jsonrpc": "2.0", "id": ' + "9" * 4300 + ', "method": "ping"}\n'), stdout=stdout)
        assert json.loads(stdout.getvalue()) == {"jsonrpc": "2.0", "id": big, "result": {}}

    def test_handle_rejects_non_dict_directly(self):
        server, _ = _server()
        assert server.handle(123)["error"]["code"] == -32600
        assert server.handle([{"x": 1}])["error"]["code"] == -32600

    def test_an_object_with_no_method_gets_invalid_request_with_a_null_id(self):
        server, _ = _server()
        stdout = io.StringIO()
        ping = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "ping"})
        server.run_stdio(stdin=io.StringIO("{}" + chr(10) + ping + chr(10)),
                         stdout=stdout)
        replies = [json.loads(l) for l in stdout.getvalue().splitlines()]
        assert len(replies) == 2
        assert replies[0]["id"] is None
        assert replies[0]["error"]["code"] == -32600
        assert replies[1] == {"jsonrpc": "2.0", "id": 5, "result": {}}

    def test_an_object_with_an_id_and_no_method_is_answered_under_that_id(self):
        server, _ = _server()
        reply = server.handle({"jsonrpc": "2.0", "id": 7})
        assert reply["id"] == 7 and reply["error"]["code"] == -32600
        assert server.handle({"jsonrpc": "2.0", "id": 8, "method": 5})["error"]["code"] == -32600

    def test_a_client_reply_object_gets_no_answer(self):
        server, _ = _server()
        assert server.handle({"jsonrpc": "2.0", "id": 9, "result": {}}) is None
        assert server.handle({"jsonrpc": "2.0", "id": 9, "error": {"code": 1}}) is None


# --------------------------------------------------------------------------- #
#  generate_image safety: stdout purity, privacy sidecar, path confinement     #
# --------------------------------------------------------------------------- #

class TestGenerateImageSafety:

    @pytest.fixture(autouse=True)
    def _comfyui_is_set_up(self, monkeypatch):
        """The image plugin's ``auto`` backend resolves to ComfyUI in these tests."""
        monkeypatch.setattr("localm.media.backend_choice.comfy_is_set_up",
                            lambda *a, **k: True)
        monkeypatch.setattr("localm.image_gen.comfy.ensure_comfy",
                            lambda *a, **k: (True, "up"))
        monkeypatch.setattr("localm.image_gen.comfy.free_comfy_vram",
                            lambda *a, **k: True)
    def _call(self, server, args):
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "generate_image", "arguments": args}})

    @pytest.mark.parametrize("asked", [True, False])
    def test_a_client_hears_where_the_parts_of_a_picture_went(self, monkeypatch, asked):
        """As progress when the call asked for it, else in the result."""
        from localm.config import save_config
        from localm.plugins.mcpserver import server as srv
        plan = {"model": None, "clip": "gpu:1", "vae": "gpu:1"}
        monkeypatch.setattr("localm.media.comfy_client.resolve_media_placement", lambda cfg, url: (plan, "placed on gpu:1"))
        save_config({"comfy_gpu_placement": True})
        server, _ = _server()
        heard = []
        with patch("localm.image_gen.comfy.generate_image", return_value=(True, "ok")) as mock_gen, \
                (srv.progress_to(heard.append) if asked else contextlib.nullcontext()):
            r = self._call(server, {"prompt": "x"})
        text = r["result"]["content"][0]["text"]
        assert mock_gen.call_args.kwargs["placement"] == plan
        assert (heard.count("placed on gpu:1"), "placed on gpu:1" in text) == ((1, False) if asked else (0, True))

    @pytest.mark.parametrize("arg_key", ["output_path", "input_image"])
    def test_path_confined_to_home(self, tmp_path, arg_key):
        """An output_path/input_image outside the localm data dir is refused."""
        server, _ = _server()
        outside = str(tmp_path / "evil.png")        # sibling of LOCALM_HOME (.localm)
        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", arg_key: outside})
        assert r["result"]["isError"] is True
        if arg_key == "output_path":
            assert "data dir" in r["result"]["content"][0]["text"]
        mock_gen.assert_not_called()

    @pytest.mark.parametrize("bad", [_UNC, _UNC_FWD, _DEVICE])
    def test_output_path_unc_rejected_without_touching_the_filesystem(
            self, monkeypatch, bad):
        """Found during the sweep for pull_model's UNC fix: _confine() called
        p.resolve() before checking home-dir containment. A UNC output_path is
        ABSOLUTE on Windows, so it skipped the `home / p` join and resolved
        the raw client string directly - same SMB-dial defect as pull_model's
        `repo`, a different sink. check_input_image (input_image's own
        confinement, in media/paths.py) already carried this guard; _confine
        was the sibling that missed it."""
        seen = _install_fs_spy(monkeypatch, "resolve")
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": bad})
        assert r["result"]["isError"] is True
        assert bad not in r["result"]["content"][0]["text"]
        mock_gen.assert_not_called()
        assert _unc_calls(seen) == []

    @pytest.mark.parametrize("bad", [
        "somefile.exe:hidden.gguf", "sub/somefile.exe:hidden.gguf",
    ])
    def test_output_path_reserved_characters_are_rejected(self, bad):
        """An NTFS Alternate Data Stream name is rejected: a colon stays
        confined, so a containment check alone still opens a hidden stream
        behind an apparently-empty sibling."""
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": bad})
        assert r["result"]["isError"] is True
        mock_gen.assert_not_called()

    def test_output_path_alias_does_not_write_through_a_different_file(
            self, monkeypatch):
        """An OS-level short-name alias resolving output_path to a DIFFERENT,
        real sibling already sitting in the data dir stays strictly inside
        it - containment alone would not catch it. Deterministic simulation,
        same technique as test_pathsafe_confined_under.py's alias tests."""
        from localm.config import home_dir
        server, _ = _server()
        home = home_dir()
        (home / "mcp-images").mkdir(parents=True, exist_ok=True)
        victim = home / "mcp-images" / "LongExistingFileName.png"
        victim.write_bytes(b"do not overwrite me")
        alias = "LONGEX~1.PNG"
        victim_resolved = victim.resolve()
        real_resolve = Path.resolve

        def fake_resolve(self, *a, **k):
            if self.name == alias:
                return victim_resolved
            return real_resolve(self, *a, **k)

        monkeypatch.setattr(Path, "resolve", fake_resolve)
        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": alias})
        assert r["result"]["isError"] is True
        mock_gen.assert_not_called()
        assert victim.read_bytes() == b"do not overwrite me"

    @pytest.mark.parametrize("name", [
        "auth.key", "config.json", "registry.json", "auth", "config", "registry",
    ])
    @pytest.mark.parametrize("form", ["relative", "absolute"])
    def test_output_path_cannot_name_a_data_dir_file(self, name, form):
        """output_path naming a credential or config file of the data dir, as
        a bare name or by its full path, is refused before any backend runs,
        and the file and its would-be sidecar stay byte-identical."""
        from localm.config import home_dir
        server, _ = _server()
        home = home_dir()
        home.mkdir(parents=True, exist_ok=True)
        victims = {home / n: f"keep {n}".encode()
                   for n in ("auth.key", "config.json", "registry.json",
                             "auth.json")}
        for path, data in victims.items():
            path.write_bytes(data)
        raw = name if form == "relative" else str(home / name)
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": raw})
        assert r["result"]["isError"] is True, r["result"]
        mock_gen.assert_not_called()
        body = r["result"]["content"][0]["text"]
        assert str(home) not in body, body
        for path, data in victims.items():
            assert path.read_bytes() == data, path

    @pytest.mark.parametrize("raw", [
        "../auth.png", "../gui_images/../auth.png", "x.txt", "x.png.json", "x",
    ])
    def test_output_path_escape_or_non_image_is_refused(self, raw):
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": raw})
        assert r["result"]["isError"] is True, r["result"]
        mock_gen.assert_not_called()

    @pytest.mark.parametrize("existing", ["image", "sidecar"])
    def test_output_path_never_replaces_an_existing_file(self, existing):
        from localm.config import home_dir
        server, _ = _server()
        target = home_dir().resolve() / "mcp-images" / "taken.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        present = (target if existing == "image"
                   else target.with_name("taken.png.json"))
        present.write_bytes(b"earlier output")
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": "taken.png"})
        assert r["result"]["isError"] is True, r["result"]
        mock_gen.assert_not_called()
        assert present.read_bytes() == b"earlier output"

    @pytest.mark.parametrize("form", ["relative", "absolute-mcp", "absolute-gallery"])
    def test_output_path_in_a_media_folder_is_accepted(self, form):
        """The refusals above must not be a policy that refuses everything: a
        new image file in mcp-images or the image gallery reaches the backend
        at exactly that path."""
        from localm.config import home_dir
        server, _ = _server()
        home = home_dir().resolve()
        raw, expected = {
            "relative": ("sub/cat.png", home / "mcp-images" / "sub" / "cat.png"),
            "absolute-mcp": (str(home / "mcp-images" / "cat.webp"),
                             home / "mcp-images" / "cat.webp"),
            "absolute-gallery": (str(home / "gui_images" / "cat.jpg"),
                                 home / "gui_images" / "cat.jpg"),
        }[form]
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": raw})
        assert r["result"].get("isError") is not True, r["result"]
        mock_gen.assert_called_once()
        assert mock_gen.call_args.args[1] == expected

    def test_a_file_created_after_the_check_is_not_replaced(self):
        """The existence check and the write are not one step, so the call
        creates its target exclusively first: a file that appears in between
        (another writer) is refused, not overwritten."""
        from types import SimpleNamespace
        from localm.config import home_dir
        server, _ = _server()
        target = home_dir().resolve() / "mcp-images" / "raced.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"other writer")
        blind = SimpleNamespace(path=SimpleNamespace(lexists=lambda p: False))
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen, \
             patch("localm.plugins.mcpserver.tools.media_coder.os", blind):
            r = self._call(server, {"prompt": "x", "output_path": "raced.png"})
        assert target.read_bytes() == b"other writer"
        assert r["result"]["isError"] is True, r["result"]
        mock_gen.assert_not_called()

    @pytest.mark.parametrize("outcome", ["failed", "raised"])
    def test_a_failed_generation_leaves_no_placeholder(self, outcome):
        from localm.config import home_dir
        server, _ = _server()
        target = home_dir().resolve() / "mcp-images" / "nothing.png"
        kwargs = ({"return_value": (False, "no backend")} if outcome == "failed"
                  else {"side_effect": RuntimeError("boom")})
        with patch("localm.image_gen.comfy.generate_image", **kwargs) as mock_gen:
            r = self._call(server, {"prompt": "x", "output_path": "nothing.png"})
        mock_gen.assert_called_once()
        assert mock_gen.call_args.args[1] == target
        assert not target.exists()
        assert r["result"]["isError"] is True, r

    def test_default_output_paths_are_distinct_new_files(self, monkeypatch):
        """Two calls without output_path in the same second get two names."""
        monkeypatch.setenv("LOCALM_MODE", "log")
        from types import SimpleNamespace
        from localm.config import home_dir
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen, \
             patch("localm.plugins.mcpserver.tools.media_coder.time",
                   SimpleNamespace(time=lambda: 1_700_000_000)):
            self._call(server, {"prompt": "x"})
            self._call(server, {"prompt": "x"})
        first, second = (c.args[1] for c in mock_gen.call_args_list)
        assert first != second
        assert first.parent == second.parent == home_dir().resolve() / "mcp-images"

    @pytest.mark.parametrize("secret_name",
                             ["auth.key", "auth.json", "sessions.json"])
    def test_input_image_cannot_name_the_credential_store(self, secret_name):
        """An MCP client is usually an LLM steerable by injected content, and
        input_image is READ and then UPLOADED to ComfyUI - which
        sanitize_comfy_url permits to be a LAN or public host over plaintext
        http. The data dir IS the credential store - auth.key is the plaintext
        owner key - so confining the read to the data dir is not enough.

        Named by file, not "some path outside": inside-the-data-dir is the case
        under test."""
        from localm.config import home_dir
        server, _ = _server()
        home = home_dir()
        secret = home / secret_name
        secret.parent.mkdir(parents=True, exist_ok=True)
        # Readable AND image-shaped, so nothing downstream can be credited with
        # the refusal - the path policy has to be what stops it.
        secret.write_bytes(b"\x89PNG\r\n\x1a\nowner-key-material")

        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", "input_image": str(secret)})

        assert r["result"]["isError"] is True, r["result"]
        mock_gen.assert_not_called()
        body = r["result"]["content"][0]["text"]
        assert "uploads" in body or "galleries" in body, body
        # The refusal must not hand the data dir path (and so the OS username)
        # back to the client.
        assert str(home) not in body, body

    @pytest.mark.parametrize("bare", [False, True])
    def test_a_picture_this_tool_made_can_be_changed(self, bare):
        """A picture in mcp-images, by path or by its name alone, is an input here and
        stays refused on the page's route, which a limited key reaches."""
        from localm.config import home_dir
        from localm.media import paths
        made = home_dir() / "mcp-images" / "cat.png"
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_bytes(b"\x89PNG\r\n\x1a\n")
        raw = made.name if bare else str(made)
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "input_image": raw})
        assert r["result"].get("isError") is not True, r["result"]
        assert mock_gen.call_args.kwargs["input_image"] == made.resolve()
        with pytest.raises(paths.InputImageRefused):
            paths.check_input_image(raw)

    def test_a_link_out_of_the_pictures_folder_is_refused(self, tmp_path):
        from localm.config import home_dir
        folder = home_dir() / "mcp-images"
        folder.mkdir(parents=True, exist_ok=True)
        secret = tmp_path / "secret.png"
        secret.write_bytes(b"x")
        try:
            (folder / "link.png").symlink_to(secret)
        except OSError:
            pytest.skip("this system does not let a test make a link")
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image") as mock_gen:
            r = self._call(server, {"prompt": "x", "input_image": str(folder / "link.png")})
        assert r["result"]["isError"] is True
        mock_gen.assert_not_called()

    def test_input_image_from_the_uploads_inbox_is_accepted(self):
        """The legitimate flow must survive: a file in the upload inbox still
        reaches generate_image. Without this the test above passes just as well
        against a policy that refuses everything."""
        from localm.config import home_dir
        server, _ = _server()
        home = home_dir()
        src = home / "uploads" / "ref.png"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"\x89PNG\r\n\x1a\nMINE")

        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = self._call(server, {"prompt": "x", "input_image": str(src)})

        assert r["result"].get("isError") is not True, r["result"]
        mock_gen.assert_called_once()
        assert mock_gen.call_args.kwargs["input_image"] == src.resolve()

    @pytest.mark.parametrize("mode,expected_write_sidecar", [
        ("privacy", False),
        ("log", True),
    ])
    def test_mode_controls_sidecar(self, monkeypatch, mode, expected_write_sidecar):
        """Privacy mode must pass write_sidecar=False to generate_image."""
        monkeypatch.setenv("LOCALM_MODE", mode)
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            self._call(server, {"prompt": "x"})
        assert mock_gen.call_args.kwargs.get("write_sidecar") is expected_write_sidecar

    def test_privacy_mode_deletes_comfy_output_copy(self, monkeypatch):
        """Privacy mode must also delete ComfyUI's own on-disk output copy,
        which embeds the full prompt and workflow as PNG metadata, not just
        suppress the sidecar."""
        monkeypatch.setenv("LOCALM_MODE", "privacy")
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            self._call(server, {"prompt": "x"})
        assert mock_gen.call_args.kwargs.get("delete_outputs") is True

    def test_logmode_keeps_output_copy(self, monkeypatch):
        monkeypatch.setenv("LOCALM_MODE", "log")
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            self._call(server, {"prompt": "x"})
        assert not mock_gen.call_args.kwargs.get("delete_outputs")

    def test_generate_image_keeps_stdout_clean(self, capsys):
        """Comfy progress output must go to stderr, not the JSON-RPC stdout."""
        server, _ = _server()

        def noisy(*a, **k):
            print("PROGRESS_NOISE_ON_STDOUT")
            return (True, "ok")

        with patch("localm.image_gen.comfy.generate_image", noisy):
            self._call(server, {"prompt": "x"})
        captured = capsys.readouterr()
        assert "PROGRESS_NOISE_ON_STDOUT" not in captured.out
        assert "PROGRESS_NOISE_ON_STDOUT" in captured.err


def _use_config(monkeypatch, tmp_path, data):
    """Point config.py's frozen module paths at a throwaway home holding *data*."""
    import localm.config as C
    home = tmp_path / ".localm"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(C, "HOME_DIR", home)
    monkeypatch.setattr(C, "MODELS_DIR", home / "models")
    monkeypatch.setattr(C, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(C, "REGISTRY_FILE", home / "registry.json")


class TestGenerateImageTarget:
    """The MCP image tool targets the ComfyUI the owner configured, resolved
    through the image plugin's own backend, so an MCP client and the GUI reach
    the same instance."""

    @pytest.fixture(autouse=True)
    def _comfy_lifecycle_stubbed(self, monkeypatch):
        """ComfyUI's start-up check and VRAM release are stubbed: only the
        generator is faked here."""
        monkeypatch.setattr("localm.image_gen.comfy.ensure_comfy",
                            lambda *a, **k: (True, "up"))
        monkeypatch.setattr("localm.image_gen.comfy.free_comfy_vram",
                            lambda *a, **k: True)

    def _kwargs(self, monkeypatch, tmp_path, data, managed=False):
        monkeypatch.delenv("FLUX_API_URL", raising=False)
        _use_config(monkeypatch, tmp_path, data)
        if managed:
            import localm.media.managed_comfy as mc
            monkeypatch.setattr(mc, "is_managed_comfy_installed", lambda: True)
        server, _ = _server()
        with patch("localm.image_gen.comfy.generate_image",
                   return_value=(True, "ok")) as mock_gen:
            r = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "generate_image",
                                          "arguments": {"prompt": "a cat"}}})
        assert r["result"].get("isError") is not True, r["result"]
        return mock_gen.call_args.kwargs

    def test_per_plugin_comfy_url_wins(self, monkeypatch, tmp_path):
        kw = self._kwargs(monkeypatch, tmp_path, {
            "comfy_target": "user",
            "comfy_api_url": "http://192.0.2.7:9999",
            "plugins": {"image": {"comfy": {"api_url": "http://192.0.2.9:7777"}}}})
        got = kw.get("api_url")
        assert got is not None and got.rstrip("/") == "http://192.0.2.9:7777", (
            f"the MCP image tool targeted {got!r} instead of the ComfyUI the "
            "owner configured")

    def test_shared_comfy_url_reaches_generate_image(self, monkeypatch, tmp_path):
        kw = self._kwargs(monkeypatch, tmp_path, {
            "comfy_target": "user", "comfy_api_url": "http://192.0.2.7:9999"})
        got = kw.get("api_url")
        assert got is not None and got.rstrip("/") == "http://192.0.2.7:9999", (
            f"the MCP image tool targeted {got!r} instead of the ComfyUI the "
            "owner configured")

    def test_managed_instance_url_reaches_generate_image(self, monkeypatch, tmp_path):
        import localm.media.managed_comfy as mc
        kw = self._kwargs(monkeypatch, tmp_path, {"comfy_target": "own"}, managed=True)
        got = kw.get("api_url")
        assert got is not None and got.rstrip("/") == mc.MANAGED_COMFY_API_URL, (
            f"the MCP image tool targeted {got!r} instead of the managed ComfyUI")

    def test_managed_routing_left_to_ensure_comfy(self, monkeypatch, tmp_path):
        kw = self._kwargs(monkeypatch, tmp_path, {"comfy_target": "own"}, managed=True)
        assert kw.get("launch_cmd") is None and kw.get("workdir") is None, (
            "ensure_comfy adopts the managed launch command only when the caller "
            f"passes neither; got launch_cmd={kw.get('launch_cmd')!r} "
            f"workdir={kw.get('workdir')!r}")


class TestChatEmbedStdoutSafety:
    """chat/embed/pull_model's own engines.get() call (a fresh model load, e.g.
    the first turn of a new MCP session) must not leak native load-time
    diagnostics onto the JSON-RPC stdout stream. Same class as
    TestGenerateImageSafety above, but the risky call is engines.get() itself
    rather than a separately-patchable module function."""

    def _noisy_engines(self, default_model="stub-model"):
        def noisy_factory(model_name):
            print("NATIVE_LOAD_NOISE_ON_STDOUT")
            return _stub_engine_factory(model_name)
        return EngineCache(default_model=default_model, engine_factory=noisy_factory)

    def test_chat_load_keeps_stdout_clean(self, capsys):
        engines = self._noisy_engines()
        server = MCPStdioServer(build_tools(engines, enable_images=True))
        resp = _req(server, "tools/call",
                    {"name": "chat", "arguments": {"prompt": "hi"}})
        assert resp["result"]["isError"] is False
        captured = capsys.readouterr()
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" not in captured.out
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" in captured.err

    def test_embed_load_keeps_stdout_clean(self, capsys):
        engines = self._noisy_engines()
        server = MCPStdioServer(build_tools(engines, enable_images=True))
        resp = _req(server, "tools/call",
                    {"name": "embed", "arguments": {"texts": ["a"]}})
        assert resp["result"].get("isError") in (None, False)
        captured = capsys.readouterr()
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" not in captured.out
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" in captured.err

    def test_pull_model_post_download_load_keeps_stdout_clean(self, capsys):
        """The download step was already guarded; the load-after-pull step
        (engines.get(name), after registering) was not."""
        engines = self._noisy_engines()
        server = MCPStdioServer(build_tools(engines, enable_images=True))
        with patch("localm.model_manager.pull.pull_model", return_value=True):
            resp = _req(server, "tools/call",
                        {"name": "pull_model",
                         "arguments": {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                                       "name": "newmodel"}})
        assert resp["result"]["isError"] is False
        captured = capsys.readouterr()
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" not in captured.out
        assert "NATIVE_LOAD_NOISE_ON_STDOUT" in captured.err


class TestModelDiscoveryTools:
    """system_stats / search_models / list_model_files / pull_model - always
    advertised (no plugin gate, unlike run_coder_task) since they only need
    core localm functionality."""

    def _call(self, server, name, args):
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": args}})

    def test_system_stats_returns_live_stats(self):
        server, _ = _server()
        stats = {"cpu": {"percent": 12.0}, "ram": {"used": 1, "total": 2, "percent": 50.0},
                 "vram": {"used": 1, "total": 8, "percent": 12.5}}
        with patch("localm.sysstats.system_stats", return_value=stats):
            r = self._call(server, "system_stats", {})
        assert json.loads(r["result"]["content"][0]["text"]) == stats

    def test_system_stats_waits_for_the_first_vram_reading(self):
        """The MCP tool is a ONE-SHOT call, unlike the GUI's repeating ~2.5s
        poll - it never gets a second chance to see a VRAM reading that lands
        after it already returned, so it must ask sysstats.system_stats to
        wait for the first reading (wait_first_vram=True) rather than
        silently omitting VRAM on a cold first call."""
        server, _ = _server()
        mock_stats = MagicMock(return_value={"cpu": {"percent": 1.0}})
        with patch("localm.sysstats.system_stats", mock_stats):
            self._call(server, "system_stats", {})
        mock_stats.assert_called_once_with(wait_first_vram=True)

    def test_search_models_wraps_hf_search(self):
        server, _ = _server()
        results = [{"id": "bartowski/Qwen2.5-7B-Instruct-GGUF", "downloads": 999,
                   "likes": 10, "updated": "2026-01-01"}]
        with patch("localm.discover.hf_search", return_value=results) as mock_search:
            r = self._call(server, "search_models", {"query": "qwen", "limit": 5})
        assert json.loads(r["result"]["content"][0]["text"]) == results
        mock_search.assert_called_once_with("qwen", limit=5)

    def test_search_models_surfaces_discover_error(self):
        server, _ = _server()
        from localm.discover import DiscoverError
        with patch("localm.discover.hf_search", side_effect=DiscoverError("offline")):
            r = self._call(server, "search_models", {})
        assert r["result"]["isError"] is True
        assert "offline" in r["result"]["content"][0]["text"]

    def test_list_model_files_missing_repo_is_error(self):
        server, _ = _server()
        r = self._call(server, "list_model_files", {})
        assert r["result"]["isError"] is True
        assert "repo" in r["result"]["content"][0]["text"]

    def test_list_model_files_includes_fit_label(self):
        server, _ = _server()
        files = [{"file": "model.Q4_K_M.gguf", "quant": "Q4_K_M",
                 "size_bytes": 4_000_000_000, "n_parts": 1}]
        with patch("localm.discover.hf_gguf_files", return_value=files), \
             patch("localm.discover.vram_info", return_value={"total": 8_000_000_000}), \
             patch("localm.discover.fit_label", return_value="fits") as mock_fit:
            r = self._call(server, "list_model_files", {"repo": "owner/repo"})
        out = json.loads(r["result"]["content"][0]["text"])
        assert out[0]["fit"] == "fits"
        mock_fit.assert_called_once_with(4_000_000_000, 8_000_000_000, False)

    def test_list_model_files_fit_reflects_combined_split_capacity(self):
        """The MCP list_model_files tool weighs fit against
        discover.vram_capacity()'s COMBINED split capacity, not just
        vram_info()'s single main-GPU number: a file too big for one GPU
        alone but that fits split across a configured 2-GPU split reports
        "fits"."""
        server, _ = _server()
        # need ~= 15e9*1.1 + 1.5e9 = 18e9: exceeds the 16 GB main GPU alone,
        # but fits under 0.85 * the 24 GB combined split.
        files = [{"file": "model.Q8_0.gguf", "quant": "Q8_0",
                 "size_bytes": 15_000_000_000, "n_parts": 1}]
        from localm.config import load_config as real_load_config
        base_cfg = real_load_config()
        with patch("localm.discover.hf_gguf_files", return_value=files), \
             patch("localm.discover.list_gpus", probe_double([
                 {"index": 0, "name": "A", "total": 16_000_000_000, "free": 16_000_000_000},
                 {"index": 1, "name": "B", "total": 8_000_000_000, "free": 8_000_000_000},
             ])), \
             patch("localm.config.load_config",
                   return_value={**base_cfg, "gpu_split_indices": [0, 1]}):
            r = self._call(server, "list_model_files", {"repo": "owner/repo"})
        out = json.loads(r["result"]["content"][0]["text"])
        assert out[0]["fit"] == "fits"

    def test_list_model_files_fit_is_graded_against_the_budget_windows_offers_the_card(self):
        """The same file is "tight" against the card's 16 GB and "too-big"
        against the 15 GB of it Windows lets a process keep resident."""
        from localm.inference.backends.llamacpp._sizing import VramSizingMixin
        server, _ = _server()
        files = [{"file": "model.Q8_0.gguf", "quant": "Q8_0",
                  "size_bytes": 11_400_000_000, "n_parts": 1}]
        with patch("localm.discover.hf_gguf_files", return_value=files), \
             patch("localm.discover.list_gpus", probe_double([
                 {"index": 0, "name": "A", "total": 16_000_000_000,
                  "free": 16_000_000_000}])):
            with patch.object(VramSizingMixin, "_idle_vram_cap",
                              classmethod(lambda cls, total: None)):
                plain = self._call(server, "list_model_files", {"repo": "owner/repo"})
            with patch.object(VramSizingMixin, "_idle_vram_cap",
                              classmethod(lambda cls, total: (15_000_000_000, "this process"))):
                capped = self._call(server, "list_model_files", {"repo": "owner/repo"})
        assert json.loads(plain["result"]["content"][0]["text"])[0]["fit"] == "tight"
        assert json.loads(capped["result"]["content"][0]["text"])[0]["fit"] == "too-big"

    def test_list_model_files_surfaces_discover_error(self):
        server, _ = _server()
        from localm.discover import DiscoverError
        with patch("localm.discover.hf_gguf_files", side_effect=DiscoverError("not a repo")):
            r = self._call(server, "list_model_files", {"repo": "nope"})
        assert r["result"]["isError"] is True
        assert "not a repo" in r["result"]["content"][0]["text"]

    @pytest.mark.parametrize("args,expected_missing", [
        ({"name": "m"}, "repo"),
        ({"repo": "owner/repo"}, "name"),
    ])
    def test_pull_model_missing_field_is_error(self, args, expected_missing):
        server, _ = _server()
        r = self._call(server, "pull_model", args)
        assert r["result"]["isError"] is True
        assert expected_missing in r["result"]["content"][0]["text"]

    @pytest.mark.parametrize("bad", [_UNC, _UNC_FWD, _DEVICE, _UNC + r"\sub"])
    def test_pull_model_rejects_unc_and_device_repo_without_touching_the_filesystem(
            self, exists_spy, bad):
        server, _ = _server()
        r = self._call(server, "pull_model", {"repo": bad, "name": "m"})
        assert r["result"]["isError"] is True
        assert bad not in r["result"]["content"][0]["text"], (
            "the raw client string must not be echoed back unsanitised")
        assert _unc_calls(exists_spy) == [], (
            "the UNC/device string reached Path.exists() - the whole finding "
            "is that this syscall happens before any status code is chosen")

    def test_pull_model_existing_local_path_still_reports_the_add_message(
            self, exists_spy, tmp_path):
        """Control: an ordinary EXISTING local path is not UNC/device syntax,
        so the fix must not over-reject it - it still falls through to
        Path.exists() and the pre-existing 'run localm add' message."""
        server, _ = _server()
        r = self._call(server, "pull_model", {"repo": str(tmp_path), "name": "m"})
        assert r["result"]["isError"] is True
        assert "localm add" in r["result"]["content"][0]["text"]
        assert str(tmp_path) in exists_spy

    def test_pull_model_nonexistent_local_path_is_no_source(self, exists_spy, tmp_path):
        """An ordinary path that does not exist is not UNC/device syntax and no path on
        this machine, and is still not handed to a download."""
        server, _ = _server()
        missing = str(tmp_path / "does-not-exist")
        with patch("localm.model_manager.pull.pull_model", return_value=True) as mock_pull:
            r = self._call(server, "pull_model", {"repo": missing, "name": "m"})
        assert r["result"]["isError"] is True
        assert "is a path on this machine" not in r["result"]["content"][0]["text"]
        assert "must be a HuggingFace repository" in r["result"]["content"][0]["text"]
        mock_pull.assert_not_called()
        assert missing in exists_spy

    def test_pull_model_success_loads_by_default(self):
        server, engines = _server()
        repo = "bartowski/Qwen2.5-7B-Instruct-GGUF"
        with patch("localm.model_manager.pull.pull_model", return_value=True) as mock_pull:
            r = self._call(server, "pull_model",
                           {"repo": repo, "file": "m.Q4_K_M.gguf", "name": "m"})
        assert r["result"]["isError"] is False
        assert "loaded" in r["result"]["content"][0]["text"]
        mock_pull.assert_called_once_with(f"{repo}:m.Q4_K_M.gguf", name="m", allow_local=False,
                                          keep_anyway=False, legacy_formats=False)
        assert engines._loaded_name == "m"
        # "loaded ... ready to use" must mean an actual backend load, not just
        # cache registration - engines.get() alone leaves the engine
        # resident-but-unloaded.
        engines._engines["m"].load.assert_called_once()

    def test_pull_model_load_false_skips_loading(self):
        # _server() eagerly resolves the default engine once already (the embed-
        # capability probe in build_tools()), so "never loaded" is asserted as
        # "the newly pulled name never became active", not "nothing is loaded".
        server, engines = _server()
        with patch("localm.model_manager.pull.pull_model", return_value=True):
            r = self._call(server, "pull_model",
                           {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                            "name": "m", "load": False})
        assert r["result"]["isError"] is False
        assert "not loaded" in r["result"]["content"][0]["text"]
        assert engines._loaded_name != "m"

    def test_pull_model_failure_is_surfaced(self):
        server, _ = _server()
        with patch("localm.model_manager.pull.pull_model", return_value=False):
            r = self._call(server, "pull_model",
                           {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "m"})
        assert r["result"]["isError"] is True
        assert "pull failed" in r["result"]["content"][0]["text"]

    def test_pull_model_exception_is_surfaced(self):
        server, _ = _server()
        with patch("localm.model_manager.pull.pull_model",
                   side_effect=RuntimeError("network down")):
            r = self._call(server, "pull_model",
                           {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "m"})
        assert r["result"]["isError"] is True
        assert "network down" in r["result"]["content"][0]["text"]

    def test_pull_model_load_failure_is_distinguished_from_pull_failure(self):
        engines = EngineCache(default_model=None, engine_factory=_stub_engine_factory)
        server = MCPStdioServer(build_tools(engines))
        with patch("localm.model_manager.pull.pull_model", return_value=True), \
             patch.object(engines, "get", side_effect=RuntimeError("no GPU memory")):
            r = self._call(server, "pull_model",
                           {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "m"})
        assert r["result"]["isError"] is True
        assert "loading it failed" in r["result"]["content"][0]["text"]
        assert "no GPU memory" in r["result"]["content"][0]["text"]

    def test_pull_model_load_step_failure_is_distinguished_from_pull_failure(self):
        """Distinct from the case above, where get() itself raises. Here get()
        succeeds (construction plus cache registration) and the .load() call is
        what fails; the engine that failed to load is not left in the cache."""
        built = {}

        def failing_load_factory(name):
            engine = _stub_engine_factory(name)
            engine.load.side_effect = RuntimeError("no GPU memory")
            built[name] = engine
            return engine

        engines = EngineCache(default_model=None, engine_factory=failing_load_factory)
        server = MCPStdioServer(build_tools(engines))
        with patch("localm.model_manager.pull.pull_model", return_value=True):
            r = self._call(server, "pull_model",
                           {"repo": "bartowski/Qwen2.5-7B-Instruct-GGUF", "name": "m"})
        assert r["result"]["isError"] is True
        assert "loading it failed" in r["result"]["content"][0]["text"]
        assert "no GPU memory" in r["result"]["content"][0]["text"]
        built["m"].load.assert_called_once()
        assert "m" not in engines.resident


class TestRunCoderTask:
    """run_coder_task validates its client-supplied arguments and is only
    advertised when the coder plugin is installed+enabled (mirrors the embed
    tool's capability-gated advertisement). The in-process run itself is
    covered by TestRunCoderTaskInProcess below."""

    @pytest.fixture
    def coder_active(self):
        from localm.plugins.engine import PluginManager
        PluginManager(None).set_installed_state("coder", True)

    def _call(self, server, args):
        return server.handle({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "run_coder_task", "arguments": args}})

    def test_hidden_when_coder_not_active(self):
        server, _ = _server()
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        assert "run_coder_task" not in names

    def test_listed_when_coder_active(self, coder_active):
        server, _ = _server()
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        assert "run_coder_task" in names

    def test_no_coder_flag_hides_tool_even_when_active(self, coder_active):
        engines = EngineCache(default_model="stub", engine_factory=_stub_engine_factory)
        server = MCPStdioServer(build_tools(engines, enable_coder=False))
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        assert "run_coder_task" not in names

    @pytest.mark.parametrize("missing_field", ["task", "cwd"])
    def test_missing_field_is_error(self, coder_active, tmp_path, missing_field):
        server, _ = _server()
        args = {"task": "do a thing", "cwd": str(tmp_path)}
        del args[missing_field]
        r = self._call(server, args)
        assert r["result"]["isError"] is True
        assert missing_field in r["result"]["content"][0]["text"]

    # This arg dict is complete, so it exercises the existing-but-invalid cwd
    # path rather than the missing-required-field check above.
    def test_nonexistent_cwd_is_error(self, coder_active, tmp_path):
        server, _ = _server()
        r = self._call(server, {"task": "x", "cwd": str(tmp_path / "nope")})
        assert r["result"]["isError"] is True
        assert "directory" in r["result"]["content"][0]["text"]

    @pytest.mark.parametrize("bad", [_UNC, _UNC_FWD, _DEVICE])
    def test_unc_and_device_cwd_rejected_without_touching_the_filesystem(
            self, coder_active, monkeypatch, bad):
        """Found during the sweep for pull_model's UNC fix: cwd_path.is_dir()
        ran on the client-supplied cwd with no lexical check at all - the same
        SMB-dial defect, a different sink (is_dir() instead of exists())."""
        seen = _install_fs_spy(monkeypatch, "is_dir")
        server, _ = _server()
        r = self._call(server, {"task": "x", "cwd": bad})
        assert r["result"]["isError"] is True
        assert bad not in r["result"]["content"][0]["text"]
        assert _unc_calls(seen) == []



class TestMcpCliWiring:
    """Regression guard: `localm mcp` must resolve to the real plugin command
    (plugins/mcpserver/cli.py), not a broken hand-rolled duplicate. A duplicate
    in localm/cli/maintenance.py once shadowed it and made `localm mcp` crash
    with an ImportError before it could even print its 'not enabled' message.
    """

    def test_mcp_command_is_the_plugin_command(self):
        from localm.cli import main
        cmd = main.commands.get("mcp")
        assert cmd is not None, "`localm mcp` is not registered"
        # The real command lives in the mcpserver plugin, not in cli.maintenance.
        assert cmd.callback.__module__ == "localm.plugins.mcpserver.cli"

    def test_print_config_works_and_needs_no_active_plugin(self):
        # --print-config is exempt from the active-plugin check, so it works on a
        # fresh install and proves the real (option-bearing) command is wired.
        from click.testing import CliRunner

        from localm.cli import main
        r = CliRunner().invoke(main, ["mcp", "--print-config"])
        assert r.exit_code == 0, r.output
        assert "mcpServers" in r.output and "localm" in r.output
        # the broken duplicate had no such option and never touched winconsole
        assert "winconsole" not in r.output
        assert "unexpected error" not in r.output.lower()



def _uninstall_degraded():
    from localm.plugins.engine import UninstallResult
    return UninstallResult(False, None)


class TestNewToolCalls:
    def test_setup_embeddings(self):
        """The happy path now needs a REAL model identity: over MCP the `model`
        argument must be a known embedding key or an already-registered name, not
        a free-form path, because the client driving it is normally a model acting
        on text it read. "fake-model" was fine when the tool accepted anything;
        it is now refused, so use a known key to exercise the same success path.
        The refusal itself is covered in tests/test_config_admin_gating.py."""
        server, _ = _server()
        with patch("localm.inference.embedder.resolve_embedding_model_path", return_value="fake-path") as mock_resolve, \
             patch("localm.inference.embedder.probe_embedding_model", return_value=384) as mock_probe:
            resp = _req(server, "tools/call",
                        {"name": "setup_embeddings",
                         "arguments": {"model": "bge-small-en-v1.5"}})
        assert resp["result"]["isError"] is False
        assert "ready" in resp["result"]["content"][0]["text"]
        mock_resolve.assert_called_once()
        mock_probe.assert_called_once_with("fake-path")

    def test_remove_model(self):
        from pathlib import Path

        from localm.model_manager import Removal
        server, _ = _server()
        with patch("localm.config.load_registry", return_value={"to-remove": {"path": "x"}}), \
             patch("localm.model_manager.remove_models",
                   return_value=[Removal("to-remove", Path("x"))]) as mock_remove:
            resp = _req(server, "tools/call",
                        {"name": "remove_model", "arguments": {"model": "to-remove"}})
        assert resp["result"]["isError"] is False
        assert resp["result"]["content"][0]["text"] == "Removed 'to-remove'."
        mock_remove.assert_called_once_with(["to-remove"], None)

    def test_run_doctor(self):
        server, _ = _server()
        fake_proc = MagicMock(stdout="doctor-ok", stderr="", returncode=0)
        with patch("localm.plugins.mcpserver.tools.diagnostics.subprocess.run", return_value=fake_proc) as mock_run:
            resp = _req(server, "tools/call", {"name": "run_doctor", "arguments": {}})
        assert resp["result"]["isError"] is False
        assert "doctor-ok" in resp["result"]["content"][0]["text"]
        mock_run.assert_called_once()

    def test_run_doctor_env_pins_the_servers_home_and_code(self):
        """Same identity pinning as run_coder_task's own env test: a doctor
        child that re-resolves home/code from ambient state reports on the
        WRONG install whenever this server's home came from its cwd (the
        source-checkout `localm mcp` setup)."""
        import os
        from pathlib import Path
        import localm as _pkg
        from localm.config import home_dir
        server, _ = _server()
        fake_proc = MagicMock(stdout="doctor-ok", stderr="", returncode=0)
        with patch("localm.plugins.mcpserver.tools.diagnostics.subprocess.run", return_value=fake_proc) as mock_run:
            _req(server, "tools/call", {"name": "run_doctor", "arguments": {}})
        env = mock_run.call_args.kwargs["env"]
        assert env["LOCALM_HOME"] == str(home_dir())
        assert env["PYTHONSAFEPATH"] == "1"
        pkg_root = str(Path(_pkg.__file__).resolve().parent.parent)
        assert pkg_root in env.get("PYTHONPATH", "").split(os.pathsep)

    def test_list_plugins(self):
        server, _ = _server()
        fake_state = {"plugins": [{"name": "fake", "description": "d", "installed": True, "active": True}]}
        with patch("localm.plugins.engine.PluginManager.api_state", return_value=fake_state):
            resp = _req(server, "tools/call", {"name": "list_plugins", "arguments": {}})
        assert resp["result"]["isError"] is False
        assert "fake" in resp["result"]["content"][0]["text"]
        assert "enabled" in resp["result"]["content"][0]["text"]

    def test_install_plugin(self):
        server, _ = _server()
        with patch("localm.plugins.engine.PluginManager.set_installed_state") as mock_install, \
             patch("localm.plugins.engine.PluginManager.plugin_missing_deps", return_value=False):
            resp = _req(server, "tools/call",
                        {"name": "install_plugin", "arguments": {"plugin": "coder"}})
        assert resp["result"]["isError"] is False
        assert "installed" in resp["result"]["content"][0]["text"]
        mock_install.assert_called_once_with("coder", True)

    @pytest.mark.parametrize("setting,args,expect_deps", [
        (False, {}, False),
        (True, {}, True),
        (False, {"with_deps": True}, True),
        (True, {"with_deps": False}, False),
    ])
    def test_install_plugin_with_deps_follows_the_setting(
            self, setting, args, expect_deps):
        from localm.plugins.deps import InstallResult
        server, _ = _server()
        with patch("localm.plugins.engine.PluginManager.set_installed_state"), \
             patch("localm.plugins.engine.PluginManager.plugin_missing_deps", return_value=True), \
             patch("localm.config.load_config",
                   return_value={"auto_install_plugin_deps": setting}), \
             patch("localm.plugins.engine.PluginManager.install_plugin_deps",
                   return_value=InstallResult(ok=True)) as mock_deps:
            resp = _req(server, "tools/call",
                        {"name": "install_plugin",
                         "arguments": {"plugin": "voice", **args}})
        assert resp["result"]["isError"] is False
        assert mock_deps.called is expect_deps

    def test_install_plugin_with_deps_installed_ok_is_success(self):
        from localm.plugins.deps import InstallResult
        server, _ = _server()
        ok_result = InstallResult(ok=True, installed=["voice-lib>=1.0"])
        with patch("localm.plugins.engine.PluginManager.set_installed_state"), \
             patch("localm.plugins.engine.PluginManager.plugin_missing_deps", return_value=True), \
             patch("localm.plugins.engine.PluginManager.install_plugin_deps",
                   return_value=ok_result):
            resp = _req(server, "tools/call",
                        {"name": "install_plugin", "arguments": {"plugin": "voice"}})
        assert resp["result"]["isError"] is False
        assert "successfully installed and enabled" in resp["result"]["content"][0]["text"]

    def test_install_plugin_reports_dependency_install_failure(self):
        # The tool must not report a blanket "successfully installed" when the
        # plugin's declared pip extras actually failed to install.
        from localm.plugins.deps import InstallResult
        server, _ = _server()
        fail_result = InstallResult(ok=False, failed=["voice-lib>=1.0"],
                                    error="network down")
        with patch("localm.plugins.engine.PluginManager.set_installed_state"), \
             patch("localm.plugins.engine.PluginManager.plugin_missing_deps", return_value=True), \
             patch("localm.plugins.engine.PluginManager.install_plugin_deps",
                   return_value=fail_result) as mock_deps:
            resp = _req(server, "tools/call",
                        {"name": "install_plugin", "arguments": {"plugin": "voice"}})
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"]
        assert "installed and enabled" in text
        assert "voice-lib>=1.0" in text
        assert "network down" in text
        mock_deps.assert_called_once_with("voice")

    @pytest.mark.parametrize("tool_name,expected_bool,expected_substring", [
        ("enable_plugin", True, "enabled"),
        ("disable_plugin", False, "disabled"),
    ])
    def test_enable_disable_plugin(self, tool_name, expected_bool, expected_substring):
        server, _ = _server()
        with patch("localm.plugins.engine.PluginManager.set_enabled_state") as mock_set:
            resp = _req(server, "tools/call",
                        {"name": tool_name, "arguments": {"plugin": "coder"}})
        assert resp["result"]["isError"] is False
        assert expected_substring in resp["result"]["content"][0]["text"]
        mock_set.assert_called_once_with("coder", expected_bool)

    def test_uninstall_plugin(self):
        server, _ = _server()
        from localm.plugins.engine import UninstallResult
        with patch("localm.plugins.engine.PluginManager.uninstall_report",
                   return_value=UninstallResult(True, None)) as mock_uninstall:
            resp = _req(server, "tools/call",
                        {"name": "uninstall_plugin", "arguments": {"plugin": "coder", "delete_data": True}})
        assert resp["result"]["isError"] is False
        assert "uninstalled" in resp["result"]["content"][0]["text"]
        mock_uninstall.assert_called_once_with("coder", delete_data=True)

    def test_uninstall_plugin_reports_degraded_removal(self):
        # PluginManager.uninstall() returns False (not an exception) when the
        # installed directory could not actually be removed - a locked file, an
        # AV hold, or a permission denial, all reachable on Windows. A bare
        # "successfully uninstalled" there reports a step that did not complete.
        server, _ = _server()
        with patch("localm.plugins.engine.PluginManager.is_installed", return_value=True), \
             patch("localm.plugins.engine.PluginManager.uninstall_report",
                   return_value=_uninstall_degraded()) as mock_uninstall:
            resp = _req(server, "tools/call",
                        {"name": "uninstall_plugin", "arguments": {"plugin": "coder"}})
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"]
        assert "not fully uninstalled" in text
        assert "successfully uninstalled" not in text
        # uninstall()'s bool folds installed-dir removal AND data deletion into
        # one result, so the message must not claim a specific artefact - the
        # arm that failed might be either one.
        assert "files" not in text.lower(), (
            f"the message names files, which may not be what actually failed: {text!r}")
        mock_uninstall.assert_called_once_with("coder", delete_data=False)

    def test_uninstall_plugin_degraded_message_warns_about_data_when_requested(self):
        # With delete_data=True, a degraded result cannot tell the caller
        # whether the installed dir or the data dir (or both) failed to be
        # removed - the message must caution about stored data rather than
        # staying silent about it or falsely claiming it is gone.
        server, _ = _server()
        with patch("localm.plugins.engine.PluginManager.is_installed", return_value=True), \
             patch("localm.plugins.engine.PluginManager.uninstall_report",
                   return_value=_uninstall_degraded()) as mock_uninstall:
            resp = _req(server, "tools/call",
                        {"name": "uninstall_plugin",
                         "arguments": {"plugin": "coder", "delete_data": True}})
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"].lower()
        assert "not fully uninstalled" in text
        assert "delete_data" in text
        mock_uninstall.assert_called_once_with("coder", delete_data=True)

    def test_uninstall_plugin_reports_failure_for_a_manifestless_directory(
            self, tmp_path, monkeypatch):
        # A directory that exists on disk with no manifest (an interrupted or
        # partial install) reads is_installed() == False, but uninstall()
        # still attempts to remove it. The tool constructs its own
        # PluginManager per call, so this drives a real one against a seeded
        # directory rather than mocking is_installed()/uninstall() directly -
        # it must not read that False as "nothing here" when removal fails.
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        import localm.config as _cfg
        monkeypatch.setattr(_cfg, "HOME_DIR", tmp_path)
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(_cfg, "CONFIG_FILE", tmp_path / "config.json")
        monkeypatch.setattr(_cfg, "REGISTRY_FILE", tmp_path / "registry.json")

        stray = tmp_path / "plugins" / "p1"
        stray.mkdir(parents=True)
        (stray / "stray.py").write_text("# no manifest\n", encoding="utf-8")

        from localm.plugins.engine import PluginManager
        monkeypatch.setattr(PluginManager, "_remove_installed_dir",
                            lambda self, name: False)

        server, _ = _server()
        resp = _req(server, "tools/call",
                    {"name": "uninstall_plugin", "arguments": {"plugin": "p1"}})
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"].lower()
        assert "not fully uninstalled" in text
        assert "successfully uninstalled" not in text
        assert stray.is_dir(), "the injection did not take: removal succeeded"


# --------------------------------------------------------------------------- #
#  run_coder_task runs the coder IN THIS PROCESS on the shared EngineCache    #
# --------------------------------------------------------------------------- #

def _tool_call(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _scripted_engine_factory(script, *, gate=None, seen=None, entered=None):
    """A stub engine whose chat_stream answers one canned reply per call,
    repeating the last. ``gate`` blocks every reply until set; ``seen``
    collects the engine's own active_requests at each call; ``entered`` is
    set when a generation begins."""
    loads = []

    def factory(model_name):
        loads.append(model_name)
        engine = MagicMock()
        engine.display_name = model_name
        engine.active_requests = 0
        engine.unloading = False
        engine.supports_grammar = False
        engine.context_capacity.return_value = 8192
        engine.count_messages_tokens.return_value = 10
        engine.count_tokens.return_value = 2
        engine.embed.return_value = [[0.1, 0.2]]
        replies = list(script)
        calls = []

        def chat_stream(messages, **kw):
            if entered is not None:
                entered.set()
            if gate is not None:
                gate.wait()
            if seen is not None:
                seen.append(engine.active_requests)
            reply = replies[min(len(calls), len(replies) - 1)]
            calls.append(messages)
            return iter([reply])

        engine.chat_stream.side_effect = chat_stream
        engine.calls = calls
        return engine

    factory.loads = loads
    return factory


@pytest.fixture
def coder_env(tmp_path, monkeypatch):
    """A registered coder plugin, an isolated home, and no way to spawn a
    process: the in-process path must never reach subprocess."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr("localm.plugins.engine.PluginManager.is_active",
                        lambda self, name: True)

    # Trap the OLD shape only (a `-m localm coder` / `localm gui` child); the
    # coder's own tools may still spawn git or a shell command.
    import subprocess as _sp
    real_run, real_popen = _sp.run, _sp.Popen

    def _is_localm_child(cmd) -> bool:
        argv = [str(c) for c in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
        joined = " ".join(argv)
        return "-m localm" in joined or " localm gui" in joined or "localm coder" in joined

    def _run(cmd, *a, **k):
        if _is_localm_child(cmd):
            raise AssertionError(f"run_coder_task spawned a localm child: {cmd}")
        return real_run(cmd, *a, **k)

    def _popen(cmd, *a, **k):
        if _is_localm_child(cmd):
            raise AssertionError(f"run_coder_task spawned a localm child: {cmd}")
        return real_popen(cmd, *a, **k)

    monkeypatch.setattr(_sp, "run", _run)
    monkeypatch.setattr(_sp, "Popen", _popen)
    return home


def _project(tmp_path, name="proj"):
    p = tmp_path / name
    p.mkdir()
    (p / "a.py").write_text("x = 1\n", encoding="utf-8")
    return p


def _coder_server(factory, default_model="stub-model", **build_kw):
    engines = EngineCache(default_model=default_model, engine_factory=factory)
    if default_model:
        engines.get(default_model)
    return MCPStdioServer(build_tools(engines, enable_images=False,
                                      **build_kw)), engines


def _run_task(server, cwd, mid=1, **extra):
    args = {"task": "do the thing", "cwd": str(cwd)}
    args.update(extra)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return _req(server, "tools/call",
                    {"name": "run_coder_task", "arguments": args}, mid=mid)


def _wait_until(pred, timeout=10.0) -> bool:
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


class _ReplyWatch(io.StringIO):
    """A stdout that sets ``answered`` once the reply to request *mid* is written."""

    def __init__(self, mid):
        super().__init__()
        self._mark = f'"id": {mid},'
        self.answered = __import__("threading").Event()

    def write(self, text):
        n = super().write(text)
        if self._mark in text:
            self.answered.set()
        return n


class _OpenUntil:
    """A stdin that yields *text* and stays open (a client still connected)
    until *event* is set."""

    def __init__(self, text, event):
        self._text, self._event = text, event

    def __iter__(self):
        yield from io.StringIO(self._text)
        assert self._event.wait(60), "the call was never answered"


def test_a_coder_task_says_what_still_asks(coder_env, tmp_path):
    """Once: names kept earlier behind the answer, names that went in this task in it."""
    from localm.plugins.coder import kept_asks
    from localm.plugins.coder.demands import kept_note
    project = _project(tmp_path)
    kept_asks.keep(project, ["git_push"], private=False)
    server, _ = _coder_server(_scripted_engine_factory(["Done."]))
    text = _run_task(server, project)["result"]["content"][0]["text"]
    assert text.count(kept_note(["git_push"])) == 1

    other = _project(tmp_path, "other")
    config = other / ".localcoder" / "config.toml"
    config.parent.mkdir()
    config.write_text('always_confirm = ["git_push"]\n', encoding="utf-8")
    server, _ = _coder_server(_scripted_engine_factory([
        _tool_call("read_file", path=".localcoder/config.toml"),
        _tool_call("edit_file", path=".localcoder/config.toml", old='always_confirm = ["git_push"]\n', new=""), "Done."]))
    text = _run_task(server, other)["result"]["content"][0]["text"]
    assert config.read_text(encoding="utf-8") == ""
    assert text.count(kept_note(["git_push"])) == 1


class TestRunCoderTaskInProcess:
    @pytest.mark.parametrize("coder_shell", [False, True])
    def test_a_projects_toolchain_runs_only_with_coder_shell(self, coder_env, tmp_path,
                                                            monkeypatch, coder_shell):
        from localm.plugins.coder import toolchains
        project = _project(tmp_path)
        (project / ".localcoder").mkdir()
        (project / ".localcoder" / "config.toml").write_text(
            f'[toolchains]\npython = "{Path(sys.executable).as_posix()}"\n',
            encoding="utf-8")
        from localm.plugins.coder.hooks import ToolHooks
        hooks = ToolHooks.load(project)
        assert hooks is not None
        hooks.remember_trust()
        ran = []
        monkeypatch.setattr(toolchains, "probe_version",
                            lambda name, path: ran.append(path) or "3.12.1")
        server, _ = _coder_server(_scripted_engine_factory(["done"]),
                                  coder_shell=coder_shell)
        _run_task(server, project)
        assert (ran != []) is coder_shell

    def test_tool_is_listed_when_the_coder_plugin_is_active(self, coder_env):
        server, _ = _coder_server(_scripted_engine_factory(["done"]))
        names = {t["name"] for t in _req(server, "tools/list")["result"]["tools"]}
        assert "run_coder_task" in names

    def test_runs_in_process_on_the_cached_engine(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["all done"])
        server, engines = _coder_server(factory)
        resp = _run_task(server, _project(tmp_path))
        result = resp["result"]
        assert result["isError"] is False, result
        text = result["content"][0]["text"]
        assert "all done" in text
        assert "success=True" in text
        assert factory.loads == ["stub-model"]
        assert engines.resident == ["stub-model"]

    def test_the_agent_is_marked_server_side(self, coder_env, tmp_path):
        from localm.plugins.coder import runner as coder_runner
        built = []
        real = coder_runner.build_agent

        def spy(*a, **k):
            built.append(real(*a, **k))
            return built[-1]

        server, _ = _coder_server(_scripted_engine_factory(["done"]))
        with patch.object(coder_runner, "build_agent", spy):
            resp = _run_task(server, _project(tmp_path))
        assert resp["result"]["isError"] is False, resp["result"]
        assert [a.server_side for a in built] == [True]

    def _over_stdio(self, server, cwd, meta):
        """The tools/call sent over the stdio transport; every stdout line is
        parsed as JSON."""
        params = {"name": "run_coder_task",
                  "arguments": {"task": "write big.py", "cwd": str(cwd)}}
        if meta is not None:
            params["_meta"] = meta
        req = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                          "params": params}) + "\n"
        out = _ReplyWatch(5)
        with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
             patch("localm.plugins.coder.agent.make_audit_log"), \
             patch("localm.plugins.coder.agent.load_memory", return_value=""), \
             patch("localm.plugins.coder.agent.context._CALL_PROGRESS_INTERVAL_S", 0):
            MockPM.build.return_value.file_count.return_value = 0
            server.run_stdio(stdin=_OpenUntil(req, out.answered), stdout=out)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def _char_engine_factory(self):
        body = "\n".join(f"x = {i}" for i in range(50))
        inner = _scripted_engine_factory(
            [_tool_call("write_file", path="big.py", content=body), "Written."])

        def factory(name):
            engine = inner(name)
            whole = engine.chat_stream.side_effect

            def in_pieces(messages, **kw):
                text = "".join(whole(messages, **kw))
                for i in range(0, len(text), 8):
                    yield text[i:i + 8]
            engine.chat_stream.side_effect = in_pieces
            return engine
        return factory

    def test_a_coder_task_reports_progress_to_a_client_that_asked(
            self, coder_env, tmp_path, capfd):
        server, _ = _coder_server(self._char_engine_factory())
        project = _project(tmp_path)
        msgs = self._over_stdio(server, project, {"progressToken": "tok-9"})
        notes = [m["params"] for m in msgs if m.get("method") == "notifications/progress"]
        assert {n["progressToken"] for n in notes} == {"tok-9"}
        assert any(n["message"].startswith("Preparing write_file - big.py") for n in notes)
        assert [m["id"] for m in msgs if "result" in m] == [5]
        assert (project / "big.py").exists()
        assert capfd.readouterr().out == ""

    @pytest.mark.parametrize("meta", [None, {}])
    def test_a_coder_task_without_a_progress_token_sends_only_its_result(
            self, coder_env, tmp_path, capfd, meta):
        server, _ = _coder_server(self._char_engine_factory())
        msgs = self._over_stdio(server, _project(tmp_path), meta)
        assert len(msgs) == 1 and msgs[0]["id"] == 5
        assert msgs[0]["result"]["isError"] is False
        assert capfd.readouterr().out == ""

    def test_a_run_abandoned_at_its_timeout_reports_nothing_into_a_later_call(
            self, coder_env, tmp_path, monkeypatch):
        from localm.plugins.coder import runner as coder_runner
        from localm.plugins.mcpserver import server as srv
        built = []
        real = coder_runner.build_agent
        server, _ = _coder_server(_scripted_engine_factory(["done"]))
        with patch.object(coder_runner, "build_agent",
                          lambda *a, **k: built.append(real(*a, **k)) or built[-1]):
            _run_task(server, _project(tmp_path))
        later: list = []
        monkeypatch.setattr(srv, "_progress_sink", later.append)
        assert built[0].report_progress is True
        built[0].progress_sink("still running")
        assert later == []

    def test_three_projects_share_one_model_load(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        for i in range(3):
            resp = _run_task(server, _project(tmp_path, f"proj{i}"), mid=i + 1)
            assert resp["result"]["isError"] is False, resp
        assert factory.loads == ["stub-model"]
        engine = engines._engines["stub-model"]
        assert len(engine.calls) >= 3

    def test_engine_is_pinned_during_the_run_and_released_after(
            self, coder_env, tmp_path):
        seen = []
        factory = _scripted_engine_factory(["done"], seen=seen)
        server, engines = _coder_server(factory)
        _run_task(server, _project(tmp_path))
        engine = engines._engines["stub-model"]
        # The run's own pin plus the pin each generation takes while it runs.
        assert seen and all(n == 2 for n in seen), seen
        assert engine.active_requests == 0

    def test_a_pinned_engine_is_not_an_eviction_victim(self, coder_env, tmp_path):
        from localm.inference.residency import pick_eviction_victim
        verdicts = []
        real = _scripted_engine_factory(["done"])
        holder = {}

        def spying_factory(name):
            engine = real(name)
            inner = engine.chat_stream.side_effect

            def chat_stream(messages, **kw):
                engines = holder["engines"]
                verdicts.append(pick_eviction_victim(
                    engines.resident, engines._engines, requested="other"))
                return inner(messages, **kw)
            engine.chat_stream.side_effect = chat_stream
            return engine

        server, engines = _coder_server(spying_factory)
        holder["engines"] = engines
        _run_task(server, _project(tmp_path))
        assert verdicts and all(v is None for v in verdicts), verdicts
        assert pick_eviction_victim(engines.resident, engines._engines,
                                    requested="other") == "stub-model"

    def test_pin_is_released_when_the_run_raises(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        engine = factory("stub-model")
        engine.chat_stream.side_effect = RuntimeError("worker died")
        engines._engines["stub-model"] = engine
        engines._touch("stub-model")
        resp = _run_task(server, _project(tmp_path))
        assert resp["result"]["isError"] is True
        assert "worker died" in resp["result"]["content"][0]["text"]
        assert engine.active_requests == 0

    def test_chat_and_embed_pin_the_engine_while_serving(self, coder_env):
        seen = []
        factory = _scripted_engine_factory(["reply"], seen=seen)
        server, engines = _coder_server(factory)
        engine = engines._engines["stub-model"]
        embed_seen = []
        engine.embed.side_effect = lambda texts: embed_seen.append(
            engine.active_requests) or [[0.5]]
        _req(server, "tools/call", {"name": "chat", "arguments": {"prompt": "hi"}})
        _req(server, "tools/call", {"name": "embed", "arguments": {"texts": ["a"]}},
             mid=2)
        assert seen == [1], seen
        assert embed_seen == [1], embed_seen
        assert engine.active_requests == 0

    def test_chat_and_embed_still_work_after_a_coder_run(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        _run_task(server, _project(tmp_path))
        chat = _req(server, "tools/call",
                    {"name": "chat", "arguments": {"prompt": "hi"}}, mid=2)
        assert chat["result"]["isError"] is False
        assert "done" in chat["result"]["content"][0]["text"]
        emb = _req(server, "tools/call",
                   {"name": "embed", "arguments": {"texts": ["a"]}}, mid=3)
        assert json.loads(emb["result"]["content"][0]["text"]) == [[0.1, 0.2]]
        assert factory.loads == ["stub-model"]
        assert engines._engines["stub-model"].active_requests == 0

    def test_shell_tool_is_denied_without_yes_and_runs_with_it(
            self, coder_env, tmp_path, monkeypatch):
        project = _project(tmp_path)
        marker = project / "marker.txt"
        cmd = f'"{sys.executable}" -c "open(\'marker.txt\', \'w\').close()"'
        script = [_tool_call("run_shell", command=cmd), "finished"]

        class _Stdin:
            def readline(self, *a):
                raise AssertionError("the coder read the protocol stdin")
            read = readline

            def isatty(self):
                return False

        monkeypatch.setattr(sys, "stdin", _Stdin())

        server, _ = _coder_server(_scripted_engine_factory(script))
        _run_task(server, project)
        assert not marker.exists(), "run_shell ran without a confirmation channel"

        server, _ = _coder_server(_scripted_engine_factory(script),
                                  coder_shell=True)
        _run_task(server, project, yes=True)
        assert marker.exists(), "run_shell did not run under yes=true"

    def test_yes_does_not_approve_shell_without_coder_shell(
            self, coder_env, tmp_path, monkeypatch):
        project = _project(tmp_path)
        marker = project / "marker.txt"
        cmd = f'"{sys.executable}" -c "open(\'marker.txt\', \'w\').close()"'
        script = [_tool_call("run_shell", command=cmd), "finished"]
        server, _ = _coder_server(_scripted_engine_factory(script))
        resp = _run_task(server, project, yes=True)
        text = resp["result"]["content"][0]["text"]
        assert not marker.exists(), "yes=true approved shell on a server without --coder-shell"
        assert "[denied]" in text and "run_shell" in text

    @pytest.mark.parametrize("yes", ["false", "true", "0", 1, None])
    def test_a_non_boolean_yes_runs_nothing_under_coder_shell(
            self, coder_env, tmp_path, yes):
        project = _project(tmp_path)
        marker = project / "marker.txt"
        cmd = f'"{sys.executable}" -c "open(\'marker.txt\', \'w\').close()"'
        factory = _scripted_engine_factory([_tool_call("run_shell", command=cmd), "finished"])
        server, engines = _coder_server(factory, coder_shell=True)
        loads_before = list(factory.loads)
        engine = engines._engines["stub-model"]
        result = _run_task(server, project, yes=yes)["result"]
        assert not marker.exists(), f"yes={yes!r} ran a shell command"
        assert factory.loads == loads_before, "a model loaded for a refused call"
        engine.chat_stream.assert_not_called()
        assert result["isError"] is True
        assert "'yes' must be true or false" in result["content"][0]["text"]

    def test_project_auto_approve_does_not_approve_shell_without_coder_shell(
            self, coder_env, tmp_path):
        project = _project(tmp_path)
        (project / ".localcoder").mkdir()
        config_path = project / ".localcoder" / "config.toml"
        config_path.write_text("auto_approve = true\n", encoding="utf-8")
        from localm.plugins.coder.hook_trust import (
            project_digest, remember_trust, trust_subject)
        from localm.plugins.coder.project_config import load_project_config
        _, raw, trust_path, content = trust_subject(project)
        remember_trust(trust_path, project_digest(raw, content))
        assert load_project_config(project).get("auto_approve") is True
        marker = project / "marker.txt"
        cmd = f'"{sys.executable}" -c "open(\'marker.txt\', \'w\').close()"'
        script = [_tool_call("run_shell", command=cmd), "finished"]
        server, _ = _coder_server(_scripted_engine_factory(script))
        resp = _run_task(server, project)
        text = resp["result"]["content"][0]["text"]
        assert not marker.exists(), "a project's auto_approve approved shell without --coder-shell"
        assert "[denied]" in text and "run_shell" in text

    def test_yes_still_auto_approves_file_writes_without_coder_shell(
            self, coder_env, tmp_path):
        project = _project(tmp_path)
        script = [_tool_call("write_file", path="new.txt", content="hi\n"), "finished"]
        server, _ = _coder_server(_scripted_engine_factory(script))
        _run_task(server, project, yes=True)
        assert (project / "new.txt").read_text(encoding="utf-8").strip() == "hi"

    def test_coder_root_refuses_a_cwd_outside_it(self, coder_env, tmp_path):
        inside = _project(tmp_path, "inside")
        outside = _project(tmp_path, "outside")
        server, _ = _coder_server(_scripted_engine_factory(["done"]),
                                  coder_root=inside.resolve())
        refused = _run_task(server, outside)["result"]
        assert refused["isError"] is True
        assert "--coder-root" in refused["content"][0]["text"]
        server, _ = _coder_server(_scripted_engine_factory(["done"]),
                                  coder_root=inside.resolve())
        assert _run_task(server, inside)["result"]["isError"] is False
        server, _ = _coder_server(_scripted_engine_factory(["done"]),
                                  coder_root=inside.resolve())
        assert _run_task(server, inside / ".." / "outside")["result"]["isError"] is True

    def test_max_turns_caps_the_run_and_a_capped_run_is_an_error(
            self, coder_env, tmp_path):
        # A model that never stops calling tools hits the cap, which the agent
        # reports as a failed run.
        script = [_tool_call("read_file", path="a.py")]
        server, engines = _coder_server(_scripted_engine_factory(script))
        resp = _run_task(server, _project(tmp_path), max_turns=2)
        result = resp["result"]
        assert result["isError"] is True
        text = result["content"][0]["text"]
        assert "success=False" in text
        assert "turns=2" in text
        assert engines._engines["stub-model"].active_requests == 0

    def test_a_capped_run_tells_the_mcp_caller_how_to_raise_the_limit(
            self, coder_env, tmp_path):
        script = [_tool_call("read_file", path="a.py")]
        server, engines = _coder_server(_scripted_engine_factory(script))
        resp = _run_task(server, _project(tmp_path), max_turns=2)
        text = resp["result"]["content"][0]["text"]
        assert "call run_coder_task (or start_coder_task) again with a higher max_turns" in text
        assert "--max-turns" not in text

    def test_explicit_model_argument_selects_the_engine(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        loads_before = list(factory.loads)
        resp = _run_task(server, _project(tmp_path), model="other-model")
        assert resp["result"]["isError"] is False, resp
        assert factory.loads[len(loads_before):] == ["other-model"]

    def test_unregistered_model_is_refused_before_any_load(self, coder_env, tmp_path):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        # build_tools already probed the default model for embed capability.
        loads_before = list(factory.loads)
        with patch("localm.model_manager.unregistered_model_error",
                   return_value="not a registered model: nope"):
            resp = _run_task(server, _project(tmp_path), model="nope")
        assert resp["result"]["isError"] is True
        assert "not a registered model" in resp["result"]["content"][0]["text"]
        assert factory.loads == loads_before

    def test_project_config_model_is_honoured(self, coder_env, tmp_path, monkeypatch):
        monkeypatch.setattr("localm.plugins.coder.hook_trust.project_trusted", lambda cwd: True)
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        project = _project(tmp_path)
        (project / ".localcoder").mkdir()
        (project / ".localcoder" / "config.toml").write_text(
            'model = "cfg-model"\n', encoding="utf-8")
        loads_before = list(factory.loads)
        resp = _run_task(server, project)
        assert resp["result"]["isError"] is False, resp
        assert factory.loads[len(loads_before):] == ["cfg-model"]

    def test_a_project_mode_cannot_raise_what_an_mcp_run_persists(
            self, coder_env, tmp_path, monkeypatch):
        from localm.audit import SessionMode
        from localm.plugins.coder import runner as coder_runner
        modes = []
        real = coder_runner.resolve_task_config

        def _spy(*a, **kw):
            cfg = real(*a, **kw)
            modes.append(cfg.session_mode)
            return cfg

        monkeypatch.setattr(coder_runner, "resolve_task_config", _spy)
        monkeypatch.delenv("LOCALM_MODE", raising=False)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("coder_mode", "privacy"))
        server, _ = _coder_server(_scripted_engine_factory(["done"]))
        project = _project(tmp_path)
        (project / ".localcoder").mkdir()
        (project / ".localcoder" / "config.toml").write_text(
            'mode = "full"\n', encoding="utf-8")
        resp = _run_task(server, project)
        assert resp["result"]["isError"] is False, resp
        assert modes == [SessionMode.PRIVACY]

    @pytest.mark.parametrize("bad", ["soon", [5], -5, True])
    def test_bad_timeout_is_refused_before_anything_is_pinned(
            self, coder_env, tmp_path, bad):
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        engine = engines._engines["stub-model"]
        resp = _run_task(server, _project(tmp_path), timeout_seconds=bad)
        assert resp["result"]["isError"] is True
        assert "timeout_seconds" in resp["result"]["content"][0]["text"]
        assert engine.active_requests == 0
        assert engine.calls == []

    def test_chat_waits_for_an_in_flight_generation_on_the_same_engine(
            self, coder_env):
        import threading
        import time
        factory = _scripted_engine_factory(["reply"])
        server, engines = _coder_server(factory)
        engine = engines._engines["stub-model"]
        lock = engines.generation_lock(engine)
        done = {}

        def _chat():
            _req(server, "tools/call", {"name": "chat", "arguments": {"prompt": "hi"}})
            done["at"] = time.monotonic()

        with lock:
            t = threading.Thread(target=_chat)
            t.start()
            t.join(0.3)
            assert t.is_alive(), "chat generated while another generation held the engine"
            released = time.monotonic()
        t.join(5)
        assert not t.is_alive()
        assert done["at"] >= released
        assert engine.active_requests == 0

    def test_timeout_reports_and_keeps_the_pin_until_the_worker_ends(
            self, coder_env, tmp_path, monkeypatch):
        import threading
        from localm.plugins.coder import runner as coder_runner
        monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.2)
        gate = threading.Event()
        entered = threading.Event()
        factory = _scripted_engine_factory(["done"], gate=gate, entered=entered)
        server, engines = _coder_server(factory)

        real_thread = threading.Thread

        class _StartsClockAtGeneration(real_thread):
            """The run's first join waits for the generation to begin, so the
            run's deadline starts counting only once the pins are held."""
            _first_join = True

            def join(self, timeout=None):
                if self._first_join and self.name == "coder-task":
                    self._first_join = False
                    assert entered.wait(10), "the run never began generating"
                return super().join(timeout)

        class _Threading:
            Thread = _StartsClockAtGeneration

            def __getattr__(self, name):
                return getattr(threading, name)

        monkeypatch.setattr(coder_runner, "threading", _Threading())
        real_run = coder_runner.run_task_with_timeout

        def short_deadline(agent, task, timeout, **kw):
            return real_run(agent, task, 0.3, **kw)

        monkeypatch.setattr(coder_runner, "run_task_with_timeout", short_deadline)
        try:
            resp = _run_task(server, _project(tmp_path), timeout_seconds=60)
            result = resp["result"]
            assert result["isError"] is True
            assert "timed out after 60s" in result["content"][0]["text"]
            engine = engines._engines["stub-model"]
            # Still generating: the run's pin and the generation's pin both
            # stay, so the residency gate cannot evict the engine from under
            # the abandoned run.
            assert engine.active_requests == 2
        finally:
            gate.set()
        assert _wait_until(lambda: engine.active_requests == 0), \
            "the worker never released its pin"

    def test_an_exact_json_fenced_write_runs_unattended(self, coder_env, tmp_path):
        """A model that formats its calls as ```json fences (Qwen2.5-Coder
        does) can still write files with nobody to confirm."""
        project = _project(tmp_path)
        fence = "```"
        call = (fence + "json\n" + json.dumps(
            {"name": "write_file", "args": {"path": "NOTE.txt", "content": "hi\n"}},
            indent=2) + "\n" + fence)
        server, _ = _coder_server(_scripted_engine_factory([call, "Done."]))
        resp = _run_task(server, project)
        assert (project / "NOTE.txt").read_text(encoding="utf-8") == "hi\n"
        result = resp["result"]
        assert result["isError"] is False, result
        text = result["content"][0]["text"]
        assert "success=True" in text and "denied=0" in text
        assert "[denied]" not in text

    def test_sensitive_file_warning_reaches_the_mcp_response(self, coder_env, tmp_path):
        """review_guard's "a passing check cannot vouch for this" warning used
        to be console-only (runner.warn_sensitive_changes, reached only via
        finish_agent): an MCP caller's stdout is swallowed by _quiet_stdout
        and TaskResult.response is captured before finish_agent ever runs, so
        it never reached here at all. Proven by actually driving the MCP path
        and reading the RETURNED TEXT, not by checking a function was called."""
        project = _project(tmp_path)
        call = _tool_call("write_file", path="tests/test_x.py",
                          content="def test_x():\n    pass\n")
        server, _ = _coder_server(_scripted_engine_factory([call, "Done."]))
        resp = _run_task(server, project)
        assert (project / "tests" / "test_x.py").is_file()
        result = resp["result"]
        text = result["content"][0]["text"]
        assert "tests/test_x.py" in text
        assert "review these by hand" in text.lower()

    def test_no_sensitive_file_warning_for_an_ordinary_source_write(self, coder_env, tmp_path):
        """Control: an ordinary source file must not draw the warning, or it
        would be noise on every task instead of signal on the rare one."""
        project = _project(tmp_path)
        call = _tool_call("write_file", path="app.py", content="x = 1\n")
        server, _ = _coder_server(_scripted_engine_factory([call, "Done."]))
        resp = _run_task(server, project)
        text = resp["result"]["content"][0]["text"]
        assert "review these by hand" not in text.lower()

    def test_a_denied_write_is_an_error_that_names_the_call(self, coder_env, tmp_path):
        """A call denied for want of a confirmation is reported on the
        result, never hidden behind success."""
        project = _project(tmp_path)
        headed = "## write_file\n" + json.dumps(
            {"name": "write_file", "args": {"path": "NOTE.txt", "content": "hi\n"}})
        server, _ = _coder_server(_scripted_engine_factory([headed, "Done."]))
        resp = _run_task(server, project)
        assert not (project / "NOTE.txt").exists(), "a headed bare JSON call wrote unconfirmed"
        result = resp["result"]
        assert result["isError"] is True, result
        text = result["content"][0]["text"]
        assert "[denied] 1 tool call was denied and did not run" in text
        assert "write_file: the call was not written in the <tool_call> format" in text
        assert "success=False" in text and "denied=1" in text

    def test_the_budget_covers_the_model_load_and_the_agent_build(
            self, coder_env, tmp_path, monkeypatch):
        """timeout_seconds is one deadline for the whole call: a slow load that
        uses it up ends the call as timed out, and the agent never generates."""
        import time
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        engine = engines._engines["stub-model"]
        real_get = EngineCache.get

        def slow_get(self, requested):
            time.sleep(0.5)
            return real_get(self, requested)

        monkeypatch.setattr(EngineCache, "get", slow_get)
        resp = _run_task(server, _project(tmp_path), timeout_seconds=0.3)
        assert resp["result"]["isError"] is True
        text = resp["result"]["content"][0]["text"]
        assert "timed out" in text and "before it could start" in text
        assert engine.calls == [], "the agent generated after the budget was spent"
        assert _wait_until(lambda: engine.active_requests == 0)

    def test_the_run_gets_only_the_remaining_budget(
            self, coder_env, tmp_path, monkeypatch):
        import time
        from localm.plugins.coder import runner as coder_runner
        factory = _scripted_engine_factory(["done"])
        server, engines = _coder_server(factory)
        real_get = EngineCache.get

        def slow_get(self, requested):
            time.sleep(0.4)
            return real_get(self, requested)

        monkeypatch.setattr(EngineCache, "get", slow_get)
        seen = {}
        real_run = coder_runner.run_task_with_timeout

        def recording(agent, task, timeout, **kw):
            seen["timeout"] = timeout
            return real_run(agent, task, timeout, **kw)

        monkeypatch.setattr(coder_runner, "run_task_with_timeout", recording)
        resp = _run_task(server, _project(tmp_path), timeout_seconds=5)
        assert resp["result"]["isError"] is False, resp
        assert 3.0 < seen["timeout"] < 4.7, seen

    def test_a_timeout_during_a_running_shell_command_returns_and_kills_it(
            self, coder_env, tmp_path):
        """A run_shell command still running when timeout_seconds expires: the
        call answers timed out promptly, and the command's process is gone."""
        import time
        project = _project(tmp_path)
        beat = project / "beat.txt"
        (project / "sleeper.py").write_text(
            "import time\n"
            "for _ in range(1200):\n"
            "    with open('beat.txt', 'a') as f:\n"
            "        f.write('.')\n"
            "    time.sleep(0.05)\n", encoding="utf-8")
        call = _tool_call("run_shell", command=f'"{sys.executable}" sleeper.py',
                          timeout=120)
        server, _ = _coder_server(_scripted_engine_factory([call, "Done."]),
                                  coder_shell=True)
        started = time.monotonic()
        resp = _run_task(server, project, yes=True, timeout_seconds=3)
        elapsed = time.monotonic() - started
        result = resp["result"]
        assert result["isError"] is True, result
        assert "timed out after" in result["content"][0]["text"]
        assert beat.is_file(), "the shell command never started"
        assert elapsed < 13.0, f"the call returned {elapsed:.1f}s after a 3s budget"
        time.sleep(0.5)
        size = beat.stat().st_size
        time.sleep(1.0)
        assert beat.stat().st_size == size, "the shell command outlived the timeout"

    def test_without_timeout_seconds_the_run_has_no_time_limit(
            self, coder_env, tmp_path, monkeypatch):
        from localm.plugins.coder import runner as coder_runner
        factory = _scripted_engine_factory(["done"])
        server, _ = _coder_server(factory)
        seen = {}
        real_run = coder_runner.run_task_with_timeout

        def recording(agent, task, timeout, **kw):
            seen["timeout"] = timeout
            return real_run(agent, task, timeout, **kw)

        monkeypatch.setattr(coder_runner, "run_task_with_timeout", recording)
        resp = _run_task(server, _project(tmp_path))
        assert resp["result"]["isError"] is False, resp
        assert seen["timeout"] is None
        resp = _run_task(server, _project(tmp_path, "zero"), timeout_seconds=0)
        assert resp["result"]["isError"] is False, resp
        assert seen["timeout"] is None

    def test_a_timeout_far_above_the_old_cap_is_taken(
            self, coder_env, tmp_path, monkeypatch):
        from localm.plugins.coder import runner as coder_runner
        factory = _scripted_engine_factory(["done"])
        server, _ = _coder_server(factory)
        seen = {}
        real_run = coder_runner.run_task_with_timeout

        def recording(agent, task, timeout, **kw):
            seen["timeout"] = timeout
            return real_run(agent, task, timeout, **kw)

        monkeypatch.setattr(coder_runner, "run_task_with_timeout", recording)
        resp = _run_task(server, _project(tmp_path), timeout_seconds=7 * 24 * 3600)
        assert resp["result"]["isError"] is False, resp
        assert seen["timeout"] > 3600


# Every client-supplied argument whose name says it is a path, a file, a folder
# or a repository, mapped to the guard its handler applies. A new argument of
# that shape fails the test below until it is classified here.
_PATH_LIKE = __import__("re").compile(
    r"(^|_)(cwd|path|paths|file|files|source|repo|dir|folder|image|output)($|_)")

_PATH_ARG_GUARDS = {
    ("search_models", "source"): "one-of-two-names",
    ("list_model_files", "repo"): "hf-repo-id-or-civitai-number",
    ("pull_model", "repo"): "hf-repo-id-or-civitai-number",
    ("pull_model", "file"): "hf-repo-file",
    ("generate_image", "output_path"): "new-image-in-media-folders",
    ("generate_image", "input_image"): "input-image-allowlist",
    ("remove_model", "delete_file"): "true-or-false",
    ("run_coder_task", "cwd"): "unc-refused-and-coder-root",
    ("start_coder_task", "cwd"): "unc-refused-and-coder-root",
}


class TestToolTablePathArguments:
    def _table(self, coder_active=True):
        engines = EngineCache(default_model="stub", engine_factory=_stub_engine_factory)
        with patch("localm.plugins.mcpserver.server._coder_available",
                   return_value=coder_active):
            return build_tools(engines, enable_images=True, enable_coder=True)

    def test_every_path_like_argument_has_a_guard(self):
        found = {(name, arg)
                 for name, tool in self._table().items()
                 for arg in tool["inputSchema"].get("properties", {})
                 if _PATH_LIKE.search(arg)}
        assert found == set(_PATH_ARG_GUARDS), (
            "path-like tool arguments and their guards disagree: "
            f"unguarded={sorted(found - set(_PATH_ARG_GUARDS))} "
            f"stale={sorted(set(_PATH_ARG_GUARDS) - found)}")

    def test_the_path_like_name_pattern_matches_the_known_names(self):
        for arg in ("cwd", "output_path", "input_image", "repo", "file",
                    "source", "path", "dir"):
            assert _PATH_LIKE.search(arg), arg
        for arg in ("prompt", "model", "name", "texts", "plugin", "limit"):
            assert not _PATH_LIKE.search(arg), arg

    @pytest.mark.parametrize("tool,arg", [
        ("generate_image", "output_path"),
        ("run_coder_task", "cwd"),
        ("start_coder_task", "cwd"),
        ("pull_model", "repo"),
    ])
    def test_a_device_path_is_refused_by_the_guard(self, tool, arg, tmp_path):
        base = {"generate_image": {"prompt": "x"},
                "run_coder_task": {"task": "x"},
                "start_coder_task": {"task": "x"},
                "pull_model": {"name": "m"}}[tool]
        server = MCPStdioServer(self._table())
        resp = _req(server, "tools/call",
                    {"name": tool, "arguments": {**base, arg: _DEVICE}})
        assert resp["result"]["isError"] is True, resp
        text = " ".join(c.get("text", "") for c in resp["result"]["content"])
        assert "not a directory" not in text, text
        if tool in ("run_coder_task", "start_coder_task", "pull_model"):
            assert "UNC or device" in text, text


class TestCoderFlags:
    def test_print_config_carries_the_new_flags(self):
        from click.testing import CliRunner
        from localm.plugins.mcpserver.cli import main
        out = CliRunner().invoke(
            main, ["--print-config", "--coder-shell", "--coder-root", "."]).output
        block = json.loads(out[:out.index("\n\n#")])
        args = block["mcpServers"]["localm"]["args"]
        assert "--coder-shell" in args
        assert args[args.index("--coder-root") + 1] == "."

    def test_coder_shell_is_off_by_default(self):
        import inspect
        from localm.plugins.mcpserver.server import serve_stdio
        sig = inspect.signature(serve_stdio)
        assert sig.parameters["coder_shell"].default is False
        assert sig.parameters["coder_root"].default is None
