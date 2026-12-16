# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stable-diffusion.cpp binding: option objects filled by key, opaque
tensors, the key and name check and the commit check ``verify_abi`` runs before
any option crosses the FFI boundary, and the ggml backend registration. The
library is ``tests._sdcpp_fake.FakeSdLib``."""

from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path

import pytest

from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import pins, sampling
from tests._sdcpp_fake import FakeSdLib


def _rgb(w=4, h=2, c=3, fill=9):
    return {"width": w, "height": h, "channel": c, "data": bytes([fill]) * (w * h * c)}


# --------------------------------------------------------------------------- #
#  Options                                                                    #
# --------------------------------------------------------------------------- #

def test_an_option_is_set_through_the_setter_its_key_names():
    lib = FakeSdLib()
    with b.Options(lib, b.IMG) as opts:
        opts.set("prompt", "a fox")
        opts.set("width", 64)
        opts.set("strength", 0.5)
        opts.set("hires.enabled", True)
        opts.set("loras", [{"path": "/y/a.safetensors", "multiplier": 0.5, "is_high_noise": True}])
        values = dict(lib.options[opts.ptr]["values"])
    assert values == {"prompt": "a fox", "width": 64, "strength": 0.5, "hires.enabled": True,
                      "loras": [{"path": "/y/a.safetensors", "multiplier": 0.5,
                                 "is_high_noise": True}]}
    assert opts.ptr is None and len(lib.freed_options) == 1


def test_options_are_freed_once_on_exit_and_free_is_idempotent():
    lib = FakeSdLib()
    opts = b.Options(lib, b.CTX)
    handle = opts.ptr
    opts.free()
    opts.free()
    assert lib.freed_options == [handle]
    assert opts.ptr is None


@pytest.mark.parametrize("purpose,key", [
    (b.CTX, "prompt"),
    (b.IMG, "model_path"),
    (b.IMG, "video_frames"),
    (b.VID, "mask_image"),
    (b.UPSCALE, "tile_size"),
])
def test_a_key_of_another_purpose_is_refused_before_the_library_sees_it(purpose, key):
    lib = FakeSdLib()
    with b.Options(lib, purpose) as opts:
        with pytest.raises(KeyError, match="is not a"):
            opts.set(key, 1)
        assert lib.options[opts.ptr]["values"] == {}


def test_a_key_the_binding_does_not_list_is_refused():
    with b.Options(FakeSdLib(), b.IMG) as opts:
        with pytest.raises(KeyError):
            opts.set("no_such_key", 1)


def test_a_value_the_library_refuses_raises_with_the_librarys_own_text():
    lib = FakeSdLib(refused={("sample.scheduler", "karras")}, last_error="")
    with b.Options(lib, b.IMG) as opts:
        with pytest.raises(b.SdOptionError) as got:
            opts.set("sample.scheduler", "karras")
    assert got.value.key == "sample.scheduler"
    assert got.value.status == b.SD_STATUS_INVALID_ARGUMENT
    assert str(got.value) == "sample.scheduler: invalid parameter value"
    assert isinstance(got.value, ValueError)


def test_a_refusal_without_library_text_names_the_key_and_status():
    class Silent(FakeSdLib):
        def sd_opt_set_int(self, h, k, v):
            return b.SD_STATUS_OUT_OF_RANGE

    with b.Options(Silent(), b.IMG) as opts:
        with pytest.raises(b.SdOptionError) as got:
            opts.set("seed", 3)
    assert got.value.status == b.SD_STATUS_OUT_OF_RANGE
    assert "'seed'" in str(got.value) and f"status {b.SD_STATUS_OUT_OF_RANGE}" in str(got.value)


def test_a_refused_set_leaves_no_value_on_the_object():
    lib = FakeSdLib(refused={("sample.method", "euler")})
    with b.Options(lib, b.IMG) as opts:
        with pytest.raises(b.SdOptionError):
            opts.set("sample.method", "euler")
        opts.set("sample.method", "heun")
        assert lib.options[opts.ptr]["values"] == {"sample.method": "heun"}


def test_embeddings_and_tensor_lists_reach_the_library():
    lib = FakeSdLib()
    t1, t2 = lib.new_image(2, 2, 3), lib.new_image(2, 2, 3)
    with b.Options(lib, b.CTX) as ctx_opts:
        ctx_opts.set("embeddings", [("EasyNegative", "/m/e.safetensors")])
        assert lib.options[ctx_opts.ptr]["values"]["embeddings"] == [
            ("EasyNegative", "/m/e.safetensors")]
    with b.Options(lib, b.IMG) as img_opts:
        img_opts.set("ref_images", [t1, t2])
        assert len(lib.options[img_opts.ptr]["values"]["ref_images"]) == 2


# --------------------------------------------------------------------------- #
#  Tensors                                                                    #
# --------------------------------------------------------------------------- #

def test_an_image_becomes_a_u8_tensor_of_channel_width_height():
    lib = FakeSdLib()
    t = b.image_tensor(lib, _rgb(4, 2, 3, fill=9))
    tensor = lib.tensors[t]
    assert tensor.type == b.SD_TENSOR_U8
    assert tensor.shape == (3, 4, 2)
    assert bytes(tensor.buf)[:tensor.size] == bytes([9]) * 24


@pytest.mark.parametrize("img,channels", [
    ({"width": 4, "height": 2, "channel": 3, "data": b"\0" * 23}, (1, 3, 4)),
    ({"width": 4, "height": 2, "channel": 3, "data": b"\0" * 25}, (1, 3, 4)),
    (_rgb(4, 2, 3), (1,)),
    (_rgb(4, 2, 2), (1, 3, 4)),
    ({"width": 0, "height": 2, "channel": 3, "data": b""}, (1, 3, 4)),
])
def test_an_image_buffer_that_does_not_match_its_size_or_channels_is_refused(img, channels):
    lib = FakeSdLib()
    with pytest.raises(ValueError, match="does not match its size"):
        b.image_tensor(lib, img, channels)
    assert lib.tensors == {}


def test_a_tensor_the_library_refuses_raises_with_its_text():
    class Refusing(FakeSdLib):
        def sd_tensor_create(self, *args):
            self.error = "tensor too large"
            return 0

    with pytest.raises(b.SdOptionError, match="tensor too large") as got:
        b.image_tensor(Refusing(), _rgb())
    assert got.value.key == "image"


def test_a_u8_rank_3_tensor_reads_back_as_an_image():
    lib = FakeSdLib()
    t = lib.new_image(5, 3, 3, fill=200)
    assert b.tensor_image(lib, t) == {"width": 5, "height": 3, "channel": 3,
                                      "data": bytes([200]) * 45}


@pytest.mark.parametrize("make", [
    lambda lib: 0,
    lambda lib: lib.new_tensor(b.SD_TENSOR_F32, (3, 4, 2), bytes(96)),
    lambda lib: lib.new_tensor(b.SD_TENSOR_U8, (4, 2), bytes(8)),
    lambda lib: lib.new_tensor(b.SD_TENSOR_U8, (3, 4, 2, 1), bytes(24)),
])
def test_tensor_image_gives_none_for_a_wrong_type_or_rank(make):
    lib = FakeSdLib()
    assert b.tensor_image(lib, make(lib)) is None


def test_tensor_image_gives_none_when_the_byte_size_does_not_match_the_shape():
    lib = FakeSdLib()
    assert b.tensor_image(lib, lib.new_tensor(b.SD_TENSOR_U8, (3, 4, 2), bytes(20))) is None


def test_an_f32_rank_2_tensor_reads_back_as_samples():
    lib = FakeSdLib()
    data = bytes((ctypes.c_float * 6)(*range(6)))
    t = lib.new_tensor(b.SD_TENSOR_F32, (2, 3), data)
    channels, count, raw = b.tensor_samples(lib, t)
    assert (channels, count) == (2, 3)
    assert raw == data


@pytest.mark.parametrize("make", [
    lambda lib: 0,
    lambda lib: lib.new_tensor(b.SD_TENSOR_U8, (2, 3), bytes(6)),
    lambda lib: lib.new_tensor(b.SD_TENSOR_F32, (2, 3, 1), bytes(24)),
    lambda lib: lib.new_tensor(b.SD_TENSOR_F32, (2, 3), bytes(20)),
])
def test_tensor_samples_gives_none_for_a_wrong_type_rank_or_size(make):
    lib = FakeSdLib()
    assert b.tensor_samples(lib, make(lib)) is None


# --------------------------------------------------------------------------- #
#  canny                                                                      #
# --------------------------------------------------------------------------- #

def test_canny_runs_the_librarys_image_canny_and_frees_everything_it_made():
    lib = FakeSdLib()
    out = b.canny(lib, 0x77, _rgb(4, 2, 3, fill=10))
    assert out == {"width": 4, "height": 2, "channel": 3, "data": bytes([245]) * 24}
    assert b"image::canny" in lib.dgl_sources[0]
    assert len(lib.freed_tensors) == 1
    assert len(lib.freed_results) == 1


def test_canny_takes_only_rgb_images():
    with pytest.raises(ValueError):
        b.canny(FakeSdLib(), 0x77, _rgb(4, 2, 1))


def test_a_failed_canny_run_is_an_error_naming_the_librarys_text():
    class Failing(FakeSdLib):
        def sd_dgl_run(self, *args):
            self.error = "bad op"
            return b.SD_STATUS_GENERATION_FAILED

    lib = Failing()
    with pytest.raises(RuntimeError, match="canny preprocessing failed: bad op"):
        b.canny(lib, 0x77, _rgb())
    assert len(lib.freed_tensors) == 1


# --------------------------------------------------------------------------- #
#  check_keys and verify_abi                                                  #
# --------------------------------------------------------------------------- #

def test_a_library_that_knows_every_key_and_name_passes_the_check():
    lib = FakeSdLib()
    assert b.check_keys(lib) == []
    b.verify_abi(lib)
    assert len(lib.freed_options) == len(b._CREATORS)


def test_every_key_localm_sets_is_checked_on_every_purpose_it_is_set_on():
    seen: list = []

    class Recording(FakeSdLib):
        def sd_opt_unset(self, h, k):
            seen.append((self.options[h]["purpose"], k.decode()))
            return super().sd_opt_unset(h, k)

    b.check_keys(Recording())
    assert set(seen) == {(p, k) for k, (_kind, purposes) in b.KEYS.items() for p in purposes}


def test_check_keys_lists_a_key_the_library_does_not_know():
    bad = b.check_keys(FakeSdLib(unknown_keys={"hires.upscale_tile_size"}))
    assert bad == [f"img.hires.upscale_tile_size (status {b.SD_STATUS_UNKNOWN_KEY})"]


def test_check_keys_lists_the_purpose_of_a_key_known_only_for_others():
    class OnlyImage(FakeSdLib):
        def sd_opt_unset(self, h, k):
            if k == b"fps" and self.options[h]["purpose"] == b.VID:
                return b.SD_STATUS_UNSUPPORTED
            return super().sd_opt_unset(h, k)

    assert b.check_keys(OnlyImage()) == [f"vid.fps (status {b.SD_STATUS_UNSUPPORTED})"]


@pytest.mark.parametrize("key,names", [
    ("sample.method", sampling.SAMPLE_METHODS),
    ("sample.scheduler", sampling.SCHEDULERS),
    ("hires.upscaler", tuple(sampling.HIRES_UPSCALER_LIBRARY_NAMES.values())),
])
def test_check_keys_lists_a_name_the_library_refuses(key, names):
    lib = FakeSdLib(refused={(key, names[-1])})
    assert b.check_keys(lib) == [f"{key}={names[-1]}"]


def test_check_keys_checks_every_sampler_scheduler_and_upscaler_name():
    seen: list = []

    class Recording(FakeSdLib):
        def sd_opt_set_string(self, h, k, v):
            seen.append((k.decode(), v.decode()))
            return super().sd_opt_set_string(h, k, v)

    b.check_keys(Recording())
    assert set(seen) == (
        {("sample.method", n) for n in sampling.SAMPLE_METHODS}
        | {("sample.scheduler", n) for n in sampling.SCHEDULERS}
        | {("hires.upscaler", n) for n in sampling.HIRES_UPSCALER_LIBRARY_NAMES.values()})


def test_a_refused_sampler_is_refused_with_the_abi_check():
    lib = FakeSdLib(refused={("sample.method", "euler_a")})
    with pytest.raises(b.AbiMismatch, match="sample.method=euler_a") as got:
        b.verify_abi(lib)
    assert "localm setup-sdcpp --force" in str(got.value)


def test_a_missing_key_is_refused_with_the_abi_check():
    with pytest.raises(b.AbiMismatch, match=r"does not accept options localm sets .*vae_path"):
        b.verify_abi(FakeSdLib(unknown_keys={"vae_path"}))


def test_the_abi_error_lists_at_most_eight_problems():
    lib = FakeSdLib(unknown_keys=set(b.KEYS))
    with pytest.raises(b.AbiMismatch) as got:
        b.verify_abi(lib)
    assert str(got.value).count("(status") == 8 and " ..." in str(got.value)


@pytest.mark.parametrize("commit", [b"deadbee", b"", None, pins.COMMIT[:4].encode()])
def test_a_different_commit_is_refused(commit):
    with pytest.raises(b.AbiMismatch, match=f"localm binds commit {pins.COMMIT[:7]}"):
        b.verify_abi(FakeSdLib(commit=commit))


def test_a_commit_is_accepted_when_it_is_a_prefix_of_the_pinned_one_in_any_case():
    b.verify_abi(FakeSdLib(commit=pins.COMMIT[:12].upper().encode() + b"\n"))


def test_the_commit_is_checked_before_any_option_object_is_made():
    lib = FakeSdLib(commit=b"deadbee")
    with pytest.raises(b.AbiMismatch):
        b.verify_abi(lib)
    assert lib.options == {}


# The structs sd.cpp's header still declares, as it declares them.
_HEADER_STRUCTS = """
typedef struct sd_tensor_t sd_tensor_t;
typedef struct {
    uint32_t sample_rate;
    const sd_tensor_t* data;
} sd_audio_t;
typedef struct {
    const char* name;
    const char* path;
} sd_embedding_t;
typedef struct {
    bool is_high_noise;
    float multiplier;
    const char* path;
} sd_lora_t;
typedef struct {
    int frame_count;
    const sd_tensor_t* const* frames;
} sd_progress_frames_t;
typedef struct {
    int sample_pass;
    float step_seconds;
    sd_progress_frames_t denoised;
    sd_progress_frames_t noisy;
} sd_sampling_progress_t;
typedef struct {
    uint64_t bytes_processed;
    float elapsed_seconds;
} sd_loading_progress_t;
typedef struct {
    const char* stage;
    const char* detail;
    const char* unit;
    int64_t completed;
    int64_t total;
    const void* stage_data;
} sd_generation_progress_t;
typedef struct {
    const char* mode;
    int interval;
    bool denoised;
    bool noisy;
} sd_preview_options_t;
typedef struct {
    bool console_progress;
    sd_preview_options_t preview;
} sd_progress_options_t;
"""


def _confirm_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "confirm_sdcpp_runtime.py"
    spec = importlib.util.spec_from_file_location("_confirm_sdcpp_for_binding", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_bound_structs_match_the_header_declarations_field_for_field():
    cf = _confirm_script()
    header = cf.parse_header_structs(_HEADER_STRUCTS)
    bound = {k: v for k, v in cf.binding_structs(b).items() if k in header}
    assert set(bound) == set(header)
    assert cf.compare_layout(header, bound) == []


def test_a_lora_struct_has_the_c_layout():
    ptr = ctypes.sizeof(ctypes.c_void_p)
    assert b.sd_lora_t.is_high_noise.offset == 0
    assert b.sd_lora_t.multiplier.offset == 4
    assert b.sd_lora_t.path.offset == 8
    assert ctypes.sizeof(b.sd_lora_t) == 8 + ptr


def test_the_progress_callback_signature_matches_the_header():
    assert b.SD_PROGRESS_CB._argtypes_ == (ctypes.POINTER(b.sd_generation_progress_t),
                                           ctypes.c_void_p)
    assert b.SD_LOG_CB._argtypes_ == (ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
    assert b.PREVIEW_PROJ == b"proj" and b.PREVIEW_NONE is None


def test_the_progress_registration_is_declared_with_the_header_signature():
    from unittest.mock import MagicMock
    lib = MagicMock()
    b._declare(lib)
    fn = lib.sd_ctx_set_progress_callback
    assert fn.argtypes == [ctypes.c_void_p, b.SD_PROGRESS_CB, ctypes.c_void_p,
                           ctypes.POINTER(b.sd_progress_options_t)]
    assert fn.restype is ctypes.c_int


def test_a_runtime_lacking_a_bound_function_is_refused_with_the_reinstall_hint(
        monkeypatch, tmp_path):
    class _Lib:
        def __getattr__(self, name):
            if name == "sd_opt_set_loras":
                raise AttributeError(f"function '{name}' not found")
            fn = type("_Fn", (), {"restype": None, "argtypes": None})()
            object.__setattr__(self, name, fn)
            return fn

    lib = _Lib()
    monkeypatch.setattr(b.ctypes, "CDLL", lambda path, mode=0: lib)
    monkeypatch.setattr(b, "_register_backends", lambda lib, d: None)
    monkeypatch.setattr(b, "_add_dll_dir", lambda d: None)
    with pytest.raises(b.AbiMismatch) as ei:
        b.load_library(tmp_path)
    assert "sd_opt_set_loras" in str(ei.value)
    assert "localm setup-sdcpp --force" in str(ei.value)


def test_the_pinned_commit_matches_the_tag():
    assert pins.TAG.endswith(pins.COMMIT[:7])


class _FakeGgmlLib:
    """A loaded library exposing ggml's backend registry functions."""

    def __init__(self, devices=0):
        self.devices = devices
        self.loaded_from = []

        def dev_count():
            return self.devices

        def load_all_from_path(path):
            self.loaded_from.append(path)
            self.devices += 1

        self.ggml_backend_dev_count = dev_count
        self.ggml_backend_load_all_from_path = load_all_from_path


def _no_cdll(path, mode=0):
    raise AssertionError(f"loaded {path} by path")


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_backends_register_through_the_main_library_handle(tmp_path, monkeypatch, platform):
    for name in ("libggml.so", "libggml.so.0", "libggml.dylib"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(b.sys, "platform", platform)
    monkeypatch.setattr(b.ctypes, "CDLL", _no_cdll)
    lib = _FakeGgmlLib()
    b._register_backends(lib, tmp_path)
    assert lib.loaded_from == [str(tmp_path).encode("utf-8")]
    assert lib.devices == 1


def test_windows_registers_through_ggml_dll_beside_the_library(tmp_path, monkeypatch):
    (tmp_path / "ggml.dll").write_bytes(b"")
    ggml = _FakeGgmlLib()
    opened = []

    def cdll(path, mode=0):
        opened.append(path)
        return ggml

    monkeypatch.setattr(b.sys, "platform", "win32")
    monkeypatch.setattr(b.ctypes, "CDLL", cdll)
    lib = _FakeGgmlLib()
    b._register_backends(lib, tmp_path)
    assert opened == [str(tmp_path / "ggml.dll")]
    assert ggml.loaded_from == [str(tmp_path).encode("utf-8")]
    assert lib.loaded_from == []


def test_windows_without_ggml_dll_registers_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(b.sys, "platform", "win32")
    monkeypatch.setattr(b.ctypes, "CDLL", _no_cdll)
    lib = _FakeGgmlLib()
    b._register_backends(lib, tmp_path)
    assert lib.loaded_from == []


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_backends_already_registered_are_not_loaded_again(tmp_path, monkeypatch, platform):
    (tmp_path / "ggml.dll").write_bytes(b"")
    lib = _FakeGgmlLib(devices=1)
    monkeypatch.setattr(b.sys, "platform", platform)
    monkeypatch.setattr(b.ctypes, "CDLL", lambda path, mode=0: lib)
    b._register_backends(lib, tmp_path)
    assert lib.loaded_from == []


@pytest.mark.integration
def test_a_real_runtime_passes_the_abi_check():
    """Set LOCALM_SDCPP_TEST_RUNTIME to an installed runtime directory. The
    library is loaded in a worker process, never in the test process."""
    d = os.environ.get("LOCALM_SDCPP_TEST_RUNTIME")
    if not d:
        pytest.skip("LOCALM_SDCPP_TEST_RUNTIME is not set")
    from localm.media.sdcpp.runner import SdRunner
    info = SdRunner().probe(Path(d))
    assert info["commit"] == pins.COMMIT[:7]
    assert info["devices"]
