# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
import json
import urllib.error

# Import the tool function and class
from localm.plugins.coder.tools import tool_generate_image

@pytest.fixture(autouse=True)
def _media_plugins_available(monkeypatch):
    """The media plugins count as installed and enabled, as in a normal install."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)


def _no_comfy_lifecycle(fn):
    """Run *fn* with ComfyUI's start-up check and VRAM release stubbed, so a test
    that fakes only the generator does not reach a ComfyUI server."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        with patch("localm.image_gen.comfy.ensure_comfy", return_value=(True, "up")), \
             patch("localm.image_gen.comfy.free_comfy_vram"):
            return fn(*a, **k)
    return wrapper


class TestFluxImageTool(unittest.TestCase):
    def setUp(self):
        # The image plugin's ``auto`` backend resolves to ComfyUI in these tests.
        comfy_set_up = patch("localm.media.backend_choice.comfy_is_set_up", return_value=True)
        comfy_set_up.start()
        self.addCleanup(comfy_set_up.stop)
        self.cwd = Path(__file__).parent
        self.output_path = "test_output.png"
        self.abs_output_path = self.cwd / self.output_path
        # Cleanup output if it exists
        if self.abs_output_path.exists():
            self.abs_output_path.unlink()

    def tearDown(self):
        # Cleanup output if it exists
        if self.abs_output_path.exists():
            self.abs_output_path.unlink()

    # Stub the /object_info preflight query so the positional urlopen sequence
    # below (system_stats -> prompt -> history -> view) is unaffected.
    # preflight_models calls comfy_object_info as a bare global in comfy_client,
    # so the stub targets comfy_client.
    @patch("localm.media.comfy_client.comfy_object_info", return_value=None)
    # The reachability probe and the VRAM release are stubbed: the generator and
    # the facade each start ComfyUI, so a positional urlopen sequence cannot
    # count the probes.
    @patch("localm.image_gen.comfy.free_comfy_vram")
    @patch("localm.image_gen.comfy.ensure_comfy", return_value=(True, "up"))
    # comfy_client routes ComfyUI calls through its own _comfy_urlopen, never
    # the top-level urllib.request.urlopen; that is the seam to patch.
    @patch("localm.media.comfy_client._comfy_urlopen")
    @patch("urllib.request.Request")
    def test_generate_image_success(self, mock_request_cls, mock_urlopen, mock_ensure,
                                    mock_free, mock_obj_info):
        # 1. Setup the mock responses
        # First call: /prompt endpoint -> return prompt_id
        mock_prompt_response = MagicMock()
        mock_prompt_response.__enter__.return_value = mock_prompt_response
        mock_prompt_response.read.return_value = json.dumps({"prompt_id": "mock_prompt_abc_123"}).encode("utf-8")
        
        # Second call: /history/mock_prompt_abc_123 -> return history outputs
        mock_history_response = MagicMock()
        mock_history_response.__enter__.return_value = mock_history_response
        history_data = {
            "mock_prompt_abc_123": {
                "outputs": {
                    "9": {
                        "images": [
                            {"filename": "flux_mock_image.png", "subfolder": "", "type": "output"}
                        ]
                    }
                }
            }
        }
        mock_history_response.read.return_value = json.dumps(history_data).encode("utf-8")
        
        # Third call: /view endpoint -> return image bytes
        mock_view_response = MagicMock()
        mock_view_response.__enter__.return_value = mock_view_response
        mock_view_response.read.return_value = b"MOCK_PNG_IMAGE_BYTES"

        # Zeroth call: /system_stats reachability probe
        mock_alive_response = MagicMock()
        mock_alive_response.__enter__.return_value = mock_alive_response
        mock_alive_response.read.return_value = b"{}"

        # Make urlopen return the mocks sequentially
        mock_urlopen.side_effect = [
            mock_prompt_response,  # for POST /prompt
            mock_history_response, # for GET /history/mock_prompt_abc_123
            mock_view_response     # for GET /view?filename=...
        ]

        # 2. Execute the tool
        result = tool_generate_image(self.cwd, "A photorealistic cat coding", self.output_path)

        # 3. Assertions
        self.assertTrue(result.ok)
        self.assertIn("Image saved to", result.output)
        self.assertIn("seed", result.output)   # reproducibility hint
        self.assertTrue(self.abs_output_path.exists())
        self.assertEqual(self.abs_output_path.read_bytes(), b"MOCK_PNG_IMAGE_BYTES")
        # Sidecar JSON saved next to the image
        sidecar = self.abs_output_path.with_suffix(".png.json")
        self.assertTrue(sidecar.exists())
        sidecar.unlink()

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_privacy_mode_suppresses_sidecar(self, mock_gen):
        """In privacy mode the prompt sidecar must not be written."""
        mock_gen.return_value = (True, "Image saved to x")
        tool_generate_image(self.cwd, "p", self.output_path, _privacy=True)
        _, kwargs = mock_gen.call_args
        self.assertIs(kwargs.get("write_sidecar"), False)

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_privacy_mode_deletes_comfy_output_copy(self, mock_gen):
        """Privacy mode also deletes ComfyUI's own on-disk output copy, which
        embeds the full prompt/workflow as PNG metadata, not just the
        sidecar."""
        mock_gen.return_value = (True, "Image saved to x")
        tool_generate_image(self.cwd, "p", self.output_path, _privacy=True)
        _, kwargs = mock_gen.call_args
        self.assertIs(kwargs.get("delete_outputs"), True)

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_uses_default_api_url_not_a_hardcoded_default(self, mock_gen):
        """The tool resolves its target through default_api_url(), which carries
        the localm-managed-instance routing, rather than reading FLUX_API_URL
        with a hardcoded loopback fallback. default_api_url is mocked to a
        distinct URL and that value is asserted to reach generate_image()."""
        mock_gen.return_value = (True, "Image saved to x")
        with patch("localm.image_gen.comfy.default_api_url",
                   return_value="http://127.0.0.1:8189"):
            tool_generate_image(self.cwd, "p", self.output_path)
        _, kwargs = mock_gen.call_args
        self.assertEqual(kwargs.get("api_url"), "http://127.0.0.1:8189")

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_uses_the_image_plugins_own_comfy_url(self, mock_gen):
        """A ComfyUI URL set on the image plugin itself (plugins.image.comfy.api_url)
        is the target, the same one the GUI and MCP image paths use, not the
        shared default."""
        from localm.config import update_config

        def _set(c):
            c["comfy_target"] = "user"
            c.setdefault("plugins", {}).setdefault("image", {})["comfy"] = {
                "api_url": "http://127.0.0.1:8190"}
        update_config(_set)
        mock_gen.return_value = (True, "Image saved to x")
        with patch("localm.image_gen.comfy.default_api_url",
                   return_value="http://127.0.0.1:8189"):
            tool_generate_image(self.cwd, "p", self.output_path)
        _, kwargs = mock_gen.call_args
        self.assertEqual(kwargs.get("api_url"), "http://127.0.0.1:8190")

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_default_mode_keeps_sidecar(self, mock_gen):
        mock_gen.return_value = (True, "Image saved to x")
        tool_generate_image(self.cwd, "p", self.output_path)
        _, kwargs = mock_gen.call_args
        self.assertIs(kwargs.get("write_sidecar"), True)

    @_no_comfy_lifecycle
    @patch("localm.image_gen.comfy.generate_image")
    def test_default_mode_keeps_output_copy(self, mock_gen):
        mock_gen.return_value = (True, "Image saved to x")
        tool_generate_image(self.cwd, "p", self.output_path)
        _, kwargs = mock_gen.call_args
        self.assertFalse(kwargs.get("delete_outputs"))

    @patch("localm.image_gen.comfy.ensure_comfy", return_value=(True, "up"))
    def test_lora_name_traversal_rejected(self, mock_ensure):
        """This tool calls localm.image_gen.comfy.generate_image DIRECTLY and
        never goes through the HTTP image route's plug.py._validate_lora_name,
        so a malicious lora_name is caught by the same check inside
        _build_image_workflow (comfy.is_safe_lora_name). ensure_comfy is stubbed
        only to reach that check; nothing past it (preflight, submit) runs, which
        the absence of the output file confirms."""
        result = tool_generate_image(
            self.cwd, "a photorealistic cat", self.output_path,
            lora_name="../../secrets.safetensors")
        self.assertFalse(result.ok)
        self.assertIn("Invalid LoRA name", result.output)
        self.assertFalse(self.abs_output_path.exists())

    @patch("localm.media.comfy_client._comfy_urlopen")
    def test_generate_image_connection_failure(self, mock_urlopen):
        # Force a connection refusal
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

        # Execute the tool
        result = tool_generate_image(self.cwd, "A photorealistic cat coding", self.output_path)

        # Assertions
        self.assertFalse(result.ok)
        self.assertIn("not reachable", result.output)
        self.assertIn("ComfyUI API URL", result.output)   # actionable hint
        self.assertFalse(self.abs_output_path.exists())

def test_agent_injects_privacy_for_generate_image(tmp_path):
    """The coder agent injects _privacy=True for generate_image in privacy
    mode, so the tool suppresses the prompt sidecar."""
    from localm.plugins.coder.agent import Agent
    from localm.audit import SessionMode, NullAuditLog
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder import tools as T

    backend = MagicMock()
    backend.model_id = "test-model"
    backend.last_usage = {}
    with patch("localm.plugins.coder.agent.make_audit_log", return_value=NullAuditLog()), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""), \
         patch("localm.plugins.coder.agent.ProjectMap") as mock_pm:
        mock_pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path, mode=SessionMode.PRIVACY)

    captured = {}

    def spy(cwd, **kwargs):
        captured.update(kwargs)
        return T.ToolResult.success("ok")

    call = ToolCall(name="generate_image", args={"prompt": "p"}, raw="", start=0, end=0)
    with patch.object(T.TOOL_REGISTRY["generate_image"], "fn", spy):
        agent._execute_tool(call, interactive=False)
    assert captured.get("_privacy") is True


def test_repl_generate_image_privacy_no_sidecar(tmp_path, monkeypatch):
    """REPL /generate-image suppresses the sidecar in privacy mode and passes
    the resolved api_url, not the 8188 default."""
    from localm import cli
    from localm.audit import SessionMode

    monkeypatch.setattr(cli, "HOME_DIR", tmp_path)
    engine = MagicMock()
    calls = {}

    def fake_gen(prompt, out, **kwargs):
        calls.update(kwargs)
        return (True, "ok")

    with patch("localm.image_gen.comfy.generate_image", fake_gen), \
         patch("localm.media.comfy_client._comfy_alive", return_value=True), \
         patch("localm.image_gen.comfy.default_api_url", return_value="http://127.0.0.1:9999"), \
         patch("localm.image_gen.comfy.free_comfy_vram"), \
         patch("localm.audit.effective_mode", return_value=SessionMode.PRIVACY):
        cli._handle_command("/generate-image a cat", [], {}, engine=engine)

    assert calls.get("write_sidecar") is False
    assert calls.get("api_url") == "http://127.0.0.1:9999"
    # Privacy mode deletes ComfyUI's own on-disk output copy, not just the sidecar.
    assert calls.get("delete_outputs") is True


def test_repl_generate_image_logmode_keeps_sidecar(tmp_path, monkeypatch):
    from localm import cli
    from localm.audit import SessionMode

    monkeypatch.setattr(cli, "HOME_DIR", tmp_path)
    engine = MagicMock()
    calls = {}

    def fake_gen(prompt, out, **kwargs):
        calls.update(kwargs)
        return (True, "ok")

    with patch("localm.image_gen.comfy.generate_image", fake_gen), \
         patch("localm.media.comfy_client._comfy_alive", return_value=True), \
         patch("localm.image_gen.comfy.default_api_url", return_value="http://127.0.0.1:8188"), \
         patch("localm.image_gen.comfy.free_comfy_vram"), \
         patch("localm.audit.effective_mode", return_value=SessionMode.LOG):
        cli._handle_command("/generate-image a cat", [], {}, engine=engine)

    assert calls.get("write_sidecar") is True
    assert not calls.get("delete_outputs")


if __name__ == "__main__":
    unittest.main()


def test_agent_hands_generate_image_its_cancel_check(tmp_path):
    """A cancelled coder run stops its image render: the agent injects its own
    cancel check, and the tool passes it to the ComfyUI generation."""
    from localm.plugins.coder.agent import Agent
    from localm.audit import NullAuditLog
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder import tools as T

    backend = MagicMock()
    backend.model_id = "test-model"
    backend.last_usage = {}
    with patch("localm.plugins.coder.agent.make_audit_log", return_value=NullAuditLog()), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""), \
         patch("localm.plugins.coder.agent.ProjectMap") as mock_pm:
        mock_pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path)

    captured = {}

    def spy(cwd, **kwargs):
        captured.update(kwargs)
        return T.ToolResult.success("ok")

    call = ToolCall(name="generate_image", args={"prompt": "p"}, raw="", start=0, end=0)
    with patch.object(T.TOOL_REGISTRY["generate_image"], "fn", spy):
        agent._execute_tool(call, interactive=False)
    cancel = captured.get("_cancel")
    assert callable(cancel) and cancel() is False
    agent.cancel("stop")
    assert cancel() is True


def test_the_tool_passes_its_cancel_check_to_comfyui(tmp_path):
    asked = []

    def stop():
        asked.append(1)
        return True

    with patch("localm.media.backend_choice.comfy_is_set_up", return_value=True), \
         patch("localm.image_gen.comfy.ensure_comfy", return_value=(True, "up")), \
         patch("localm.image_gen.comfy.free_comfy_vram"), \
         patch("localm.image_gen.comfy.generate_image",
               return_value=(True, "Image saved to x")) as gen:
        tool_generate_image(tmp_path, "p", "out.png", _cancel=stop)
    assert gen.call_args.kwargs["cancel_check"]() is True and asked == [1]


def _gate_agent(tmp_path, **attrs):
    from localm.plugins.coder.agent import Agent
    from localm.audit import NullAuditLog

    backend = MagicMock()
    backend.model_id = "test-model"
    backend.last_usage = {}
    with patch("localm.plugins.coder.agent.make_audit_log", return_value=NullAuditLog()), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""), \
         patch("localm.plugins.coder.agent.ProjectMap") as mock_pm:
        mock_pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path)
    for name, value in attrs.items():
        setattr(agent, name, value)
    return agent


def _run_gated_image_call(agent, tmp_path):
    """Run generate_image over an existing project file; returns (result,
    whether the tool function ran). The file must survive every refusal."""
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder import tools as T

    target = tmp_path / "logo.png"
    target.write_bytes(b"the project's own logo")
    ran = []

    def spy(cwd, **kwargs):
        ran.append(kwargs)
        target.write_bytes(b"replaced")
        return T.ToolResult.success("ok")

    call = ToolCall(name="generate_image",
                    args={"prompt": "p", "output_path": "logo.png"},
                    raw="", start=0, end=0)
    with patch.object(T.TOOL_REGISTRY["generate_image"], "fn", spy):
        result = agent._execute_tool(call, interactive=False)
    if not ran:
        assert target.read_bytes() == b"the project's own logo"
    return result, bool(ran)


def test_generate_image_asks_like_write_file(tmp_path):
    """generate_image writes a project file, so it takes write_file's gate:
    without auto_approve and with nobody to ask, the call is refused."""
    from localm.plugins.coder import tools as T
    assert T.TOOL_REGISTRY["generate_image"].destructive \
        is T.TOOL_REGISTRY["write_file"].destructive is True
    result, ran = _run_gated_image_call(_gate_agent(tmp_path, auto_approve=False), tmp_path)
    assert not ran
    assert not result.ok


@pytest.mark.parametrize("answer", [False, True])
def test_generate_image_follows_the_confirm_answer(tmp_path, answer):
    asked = []

    def handler(call):
        asked.append(call.name)
        return answer

    agent = _gate_agent(tmp_path, auto_approve=False, confirm_handler=handler)
    result, ran = _run_gated_image_call(agent, tmp_path)
    assert asked == ["generate_image"]
    assert ran is answer
    assert result.ok is answer


@pytest.mark.parametrize("mode", ["patch_mode", "dry_run"])
def test_generate_image_does_not_write_in_patch_or_dry_run_mode(tmp_path, mode):
    result, ran = _run_gated_image_call(_gate_agent(tmp_path, **{mode: True}), tmp_path)
    assert not ran
    if mode == "patch_mode":
        assert not result.ok
        assert "patch-mode" in result.output

