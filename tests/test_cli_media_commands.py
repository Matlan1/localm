# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm image` / `localm music` / `localm video` (localm/cli/media.py) privacy
parity with the GUI/API plugin routes: privacy mode folds into BOTH
write_sidecar (prompt sidecar suppressed) AND delete_outputs (ComfyUI's own
on-disk output copy, which embeds the full prompt/workflow as PNG metadata per
localm/image_gen/comfy.py, plus any img2img source image, is removed).
"""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from localm.audit import SessionMode
from localm.cli import main


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)



@pytest.fixture(autouse=True)
def _comfyui_is_set_up(monkeypatch):
    """The image plugin's ``auto`` backend resolves to ComfyUI in these tests."""
    monkeypatch.setattr("localm.media.backend_choice.comfy_is_set_up",
                        lambda *a, **k: True)
    monkeypatch.setattr("localm.image_gen.comfy.ensure_comfy",
                        lambda *a, **k: (True, "up"))
    monkeypatch.setattr("localm.image_gen.comfy.free_comfy_vram",
                        lambda *a, **k: True)


def _invoke(args, generate_target, *, mode, default_api_url_target,
           extra_patches=()):
    """Invoke `localm <args>` with the generator patched, returning the kwargs
    it was called with (list, since the func can be called more than once -
    e.g. image_cmd's retry path) plus the click Result."""
    calls = []

    def fake_gen(*a, **kwargs):
        calls.append(kwargs)
        return (True, "ok")

    with ExitStack() as stack:
        stack.enter_context(patch(generate_target, fake_gen))
        stack.enter_context(patch(default_api_url_target,
                                  return_value="http://127.0.0.1:9999"))
        stack.enter_context(patch("localm.audit.effective_mode", return_value=mode))
        for p in extra_patches:
            stack.enter_context(p)
        result = CliRunner().invoke(main, [*args, "-o", "out.bin"])
    return calls, result


class TestImageCmdPrivacy:
    def test_privacy_mode_deletes_outputs(self):
        calls, result = _invoke(
            ["image", "a cat"],
            "localm.image_gen.comfy.generate_image",
            mode=SessionMode.PRIVACY,
            default_api_url_target="localm.image_gen.comfy.default_api_url",
            extra_patches=[patch("localm.image_gen.comfy.free_comfy_vram")],
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is False
        assert calls[0].get("delete_outputs") is True

    def test_log_mode_keeps_outputs(self):
        calls, result = _invoke(
            ["image", "a cat"],
            "localm.image_gen.comfy.generate_image",
            mode=SessionMode.LOG,
            default_api_url_target="localm.image_gen.comfy.default_api_url",
            extra_patches=[patch("localm.image_gen.comfy.free_comfy_vram")],
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is True
        assert not calls[0].get("delete_outputs")

    def test_retry_path_also_deletes_outputs_in_privacy_mode(self):
        """image_cmd builds the retry call as a SEPARATE lambda from the
        initial call, unlike music/video, which reuse one closure. Forces the
        retry path and asserts the same privacy handling there."""
        calls = []

        def fake_gen(*a, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return (False, "boom")
            return (True, "ok on retry")

        def fake_retry_helper(message, api_url, retry):
            return retry()

        with patch("localm.image_gen.comfy.generate_image", fake_gen), \
             patch("localm.image_gen.comfy.default_api_url",
                   return_value="http://127.0.0.1:9999"), \
             patch("localm.image_gen.comfy.free_comfy_vram"), \
             patch("localm.audit.effective_mode", return_value=SessionMode.PRIVACY), \
             patch("localm.cli.media._maybe_apply_func_shim_and_retry",
                   fake_retry_helper):
            result = CliRunner().invoke(main, ["image", "a cat", "-o", "out.png"])
        assert result.exit_code == 0, result.output
        assert len(calls) == 2
        assert calls[0].get("delete_outputs") is True
        assert calls[1].get("delete_outputs") is True


class TestMusicCmdPrivacy:
    def test_privacy_mode_deletes_outputs(self):
        calls, result = _invoke(
            ["music", "synthwave"],
            "localm.music_gen.generate_music",
            mode=SessionMode.PRIVACY,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is False
        assert calls[0].get("delete_outputs") is True

    def test_log_mode_keeps_outputs(self):
        calls, result = _invoke(
            ["music", "synthwave"],
            "localm.music_gen.generate_music",
            mode=SessionMode.LOG,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is True
        assert not calls[0].get("delete_outputs")


class TestVideoCmdPrivacy:
    def test_privacy_mode_deletes_outputs(self):
        calls, result = _invoke(
            ["video", "a cat surfing"],
            "localm.video_gen.generate_video",
            mode=SessionMode.PRIVACY,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is False
        assert calls[0].get("delete_outputs") is True

    def test_log_mode_keeps_outputs(self):
        calls, result = _invoke(
            ["video", "a cat surfing"],
            "localm.video_gen.generate_video",
            mode=SessionMode.LOG,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0].get("write_sidecar") is True
        assert not calls[0].get("delete_outputs")


class TestVideoCmdWorkflowInputs:
    def test_end_image_inputs_and_fields_reach_the_generator(self, tmp_path):
        start, end, style = (tmp_path / n for n in ("s.png", "e.png", "st.png"))
        for f in (start, end, style):
            f.write_bytes(b"\x89PNG\r\n\x1a\n")
        calls, result = _invoke(
            ["video", "a fox", "--image", str(start), "--end-image", str(end),
             "--input", f"Style ref={style}", "--set", "6.shift=7.5", "--set", "8.text=hi there"],
            "localm.video_gen.generate_video",
            mode=SessionMode.LOG,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 0, result.output
        (kw,) = calls
        assert kw["input_image"] == start
        assert kw["images"] == {"Style ref": style, "end_image": end}
        assert kw["workflow_inputs"] == {"6": {"shift": 7.5}, "8": {"text": "hi there"}}
        assert kw["owner"] is True

    def test_a_named_file_and_an_input_for_the_same_key_exit_2(self, tmp_path):
        end = tmp_path / "e.png"
        end.write_bytes(b"\x89PNG\r\n\x1a\n")
        calls, result = _invoke(
            ["video", "a fox", "--end-image", str(end), "--input", f"end_image={end}"],
            "localm.video_gen.generate_video",
            mode=SessionMode.LOG,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 2, result.output
        assert "Two files" in result.output and calls == []

    @pytest.mark.parametrize("args, word", [
        (["--input", "no-equals"], "KEY=FILE"),
        (["--input", "x=missing.png"], "file not found"),
        (["--set", "6shift=1"], "NODE.INPUT=VALUE"),
    ])
    def test_malformed_options_exit_2(self, args, word):
        calls, result = _invoke(
            ["video", "a fox", *args],
            "localm.video_gen.generate_video",
            mode=SessionMode.LOG,
            default_api_url_target="localm.media.comfy_client.default_api_url",
        )
        assert result.exit_code == 2
        assert word in result.output
        assert calls == []


class TestNativeVideoEndImage:
    @staticmethod
    def _native():
        from types import SimpleNamespace
        return SimpleNamespace(supports=lambda s, name: name == "SUPPORTS_JOB_OPTIONS")

    def test_the_end_image_goes_to_the_native_backend(self, tmp_path):
        from localm.cli.media import _workflow_kwargs
        end = tmp_path / "e.png"
        end.write_bytes(b"\x89PNG\r\n\x1a\n")
        out = _workflow_kwargs(self._native(), {}, (), (), {"end_image": str(end)},
                               native_keys=("end_image",))
        assert out == {"end_image": end}

    @pytest.mark.parametrize("inputs, sets", [(("Style=__F__",), ()), ((), ("6.shift=8",))])
    def test_other_inputs_and_fields_are_refused_natively(self, tmp_path, inputs, sets):
        from localm.cli.media import _workflow_kwargs
        f = tmp_path / "st.png"
        f.write_bytes(b"\x89PNG\r\n\x1a\n")
        inputs = tuple(i.replace("__F__", str(f)) for i in inputs)
        with pytest.raises(SystemExit) as exc:
            _workflow_kwargs(self._native(), {}, inputs, sets, {"end_image": None},
                             native_keys=("end_image",))
        assert exc.value.code == 2
