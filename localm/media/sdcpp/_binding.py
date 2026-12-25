# SPDX-License-Identifier: AGPL-3.0-or-later
"""ctypes binding of stable-diffusion.cpp's C API (``include/stable-diffusion.h``)
at the commit pinned in ``pins.py``.

Imported and loaded ONLY inside the sd.cpp worker process (``_child.py``). The
runtime's ``stable-diffusion`` library imports ``ggml`` and ``ggml-base`` by
name, the same module names as llama.cpp's own ggml, so the two runtimes must
never be loaded into one process.

The library takes its settings as opaque option objects filled through typed
setters by key (``KEYS``), media as opaque tensors, and returns opaque results.
The structs here mirror the few public structs the header still declares.
``verify_abi`` checks the commit and every key localm sets against the loaded
library before any option crosses the FFI boundary.
"""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import (POINTER, Structure, Union, c_bool, c_char_p, c_double, c_float, c_int,
                    c_int32, c_int64, c_size_t, c_uint8, c_uint32, c_uint64, c_void_p)
from pathlib import Path
from typing import Any, Optional

from . import pins, sampling

_enum = c_int

# sd_status_t
SD_STATUS_OK = 0
SD_STATUS_INVALID_ARGUMENT = 1
SD_STATUS_UNKNOWN_KEY = 2
SD_STATUS_TYPE_MISMATCH = 3
SD_STATUS_OUT_OF_RANGE = 4
SD_STATUS_UNSUPPORTED = 5
SD_STATUS_OUT_OF_MEMORY = 6
SD_STATUS_LOAD_FAILED = 7
SD_STATUS_GENERATION_FAILED = 8
SD_STATUS_BUSY = 9
SD_STATUS_CANCELLED = 10

# enum sd_cancel_mode_t
SD_CANCEL_ALL = 0
SD_CANCEL_NEW_LATENTS = 1
SD_CANCEL_RESET = 2

# enum sd_log_level_t
SD_LOG_DEBUG, SD_LOG_VERBOSE, SD_LOG_INFO, SD_LOG_WARN, SD_LOG_ERROR = range(5)

# sd_tensor_type_t
SD_TENSOR_U8 = 1
SD_TENSOR_F32 = 4

# sd_result_kind_t
SD_RESULT_IMAGE = 1
SD_RESULT_VIDEO = 2

# sd_dgl_input_kind_t
SD_DGL_INPUT_TENSOR = 0

# Preview modes of sd_preview_options_t.mode.
PREVIEW_NONE = None
PREVIEW_PROJ = b"proj"


class sd_embedding_t(Structure):
    _fields_ = [("name", c_char_p), ("path", c_char_p)]


class sd_lora_t(Structure):
    _fields_ = [
        ("is_high_noise", c_bool),
        ("multiplier", c_float),
        ("path", c_char_p),
    ]


class sd_audio_t(Structure):
    _fields_ = [("sample_rate", c_uint32), ("data", c_void_p)]


class sd_progress_frames_t(Structure):
    _fields_ = [("frame_count", c_int), ("frames", POINTER(c_void_p))]


class sd_sampling_progress_t(Structure):
    _fields_ = [
        ("sample_pass", c_int),
        ("step_seconds", c_float),
        ("denoised", sd_progress_frames_t),
        ("noisy", sd_progress_frames_t),
    ]


class sd_loading_progress_t(Structure):
    _fields_ = [("bytes_processed", c_uint64), ("elapsed_seconds", c_float)]


class sd_generation_progress_t(Structure):
    _fields_ = [
        ("stage", c_char_p),
        ("detail", c_char_p),
        ("unit", c_char_p),
        ("completed", c_int64),
        ("total", c_int64),
        ("stage_data", c_void_p),
    ]


class sd_preview_options_t(Structure):
    _fields_ = [
        ("mode", c_char_p),
        ("interval", c_int),
        ("denoised", c_bool),
        ("noisy", c_bool),
    ]


class sd_progress_options_t(Structure):
    _fields_ = [("console_progress", c_bool), ("preview", sd_preview_options_t)]


class _SdDglInputBytes(Structure):
    _fields_ = [("data", c_void_p), ("size", c_size_t)]


class _SdDglInputValue(Union):
    _fields_ = [("tensor", c_void_p), ("bytes", _SdDglInputBytes), ("string", c_char_p)]


class sd_dgl_input_t(Structure):
    _fields_ = [("name", c_char_p), ("kind", _enum), ("value", _SdDglInputValue)]


# The anonymous aggregates nested in a header struct, as the binding names them:
# binding name -> (header struct, member name).
NESTED_AGGREGATES = {
    "_SdDglInputBytes": ("sd_dgl_input_t", "value.bytes"),
    "_SdDglInputValue": ("sd_dgl_input_t", "value"),
}

SD_LOG_CB = ctypes.CFUNCTYPE(None, c_int, c_char_p, c_void_p)
SD_PROGRESS_CB = ctypes.CFUNCTYPE(None, POINTER(sd_generation_progress_t), c_void_p)

# The header's callback typedefs these function types bind.
CALLBACKS = {"sd_log_cb_t": SD_LOG_CB, "sd_generation_progress_cb_t": SD_PROGRESS_CB}


#: The words ``verify_abi`` refuses a library with when it lacks an option key or
#: name localm sets; ``scripts/confirm_sdcpp_runtime.py`` matches them.
ABI_MISMATCH_TEXT = "does not accept options localm sets"


class AbiMismatch(RuntimeError):
    """The loaded library's commit, functions or option keys are not the ones bound here."""


class SdOptionError(ValueError):
    """The library refused an option value. ``key`` names the option, ``status``
    is the library's ``sd_status_t``."""

    def __init__(self, key: str, status: int, detail: str):
        super().__init__(detail or f"stable-diffusion.cpp refused option {key!r} (status {status})")
        self.key = key
        self.status = status


def lib_filename() -> str:
    """The stable-diffusion library filename for this platform."""
    if sys.platform == "win32":
        return "stable-diffusion.dll"
    if sys.platform == "darwin":
        return "libstable-diffusion.dylib"
    return "libstable-diffusion.so"


# Every library function this module calls: (name, restype, argtypes).
_FUNCTIONS = (
    ("sd_set_log_callback", None, (SD_LOG_CB, c_void_p, c_bool)),
    ("sd_ctx_set_progress_callback", _enum,
     (c_void_p, SD_PROGRESS_CB, c_void_p, POINTER(sd_progress_options_t))),
    ("sd_upscaler_set_progress_callback", _enum,
     (c_void_p, SD_PROGRESS_CB, c_void_p, POINTER(sd_progress_options_t))),
    ("sd_get_last_error", c_char_p, ()),
    ("sd_commit", c_char_p, ()),
    ("sd_version", c_char_p, ()),
    ("sd_get_system_info", c_char_p, ()),
    ("sd_list_devices", c_size_t, (c_char_p, c_size_t)),
    ("sd_device_memory", c_bool, (c_char_p, POINTER(c_size_t), POINTER(c_size_t))),
    ("sd_ctx_opt_create", c_void_p, ()),
    ("sd_img_gen_opt_create", c_void_p, ()),
    ("sd_vid_gen_opt_create", c_void_p, ()),
    ("sd_upscaler_opt_create", c_void_p, ()),
    ("sd_upscale_opt_create", c_void_p, ()),
    ("sd_opt_free", None, (c_void_p,)),
    ("sd_opt_set_bool", _enum, (c_void_p, c_char_p, c_bool)),
    ("sd_opt_set_int", _enum, (c_void_p, c_char_p, c_int64)),
    ("sd_opt_set_float", _enum, (c_void_p, c_char_p, c_double)),
    ("sd_opt_set_string", _enum, (c_void_p, c_char_p, c_char_p)),
    ("sd_opt_set_tensor", _enum, (c_void_p, c_char_p, c_void_p)),
    ("sd_opt_set_tensors", _enum, (c_void_p, c_char_p, POINTER(c_void_p), c_size_t)),
    ("sd_opt_set_loras", _enum, (c_void_p, c_char_p, POINTER(sd_lora_t), c_size_t)),
    ("sd_opt_set_embeddings", _enum, (c_void_p, c_char_p, POINTER(sd_embedding_t), c_size_t)),
    ("sd_opt_unset", _enum, (c_void_p, c_char_p)),
    ("sd_tensor_create", c_void_p, (c_int32, c_size_t, POINTER(c_int64), c_void_p, c_size_t)),
    ("sd_tensor_free", None, (c_void_p,)),
    ("sd_tensor_type", c_int32, (c_void_p,)),
    ("sd_tensor_rank", c_size_t, (c_void_p,)),
    ("sd_tensor_dim", c_int64, (c_void_p, c_size_t)),
    ("sd_tensor_byte_size", c_size_t, (c_void_p,)),
    ("sd_tensor_data", c_void_p, (c_void_p,)),
    ("sd_ctx_create", _enum, (c_void_p, POINTER(c_void_p))),
    ("sd_ctx_free", None, (c_void_p,)),
    ("sd_ctx_get_dgl_ctx", c_void_p, (c_void_p,)),
    ("sd_get_model_version_name", c_char_p, (c_void_p,)),
    ("sd_ctx_supports_image_generation", c_bool, (c_void_p,)),
    ("sd_ctx_supports_video_generation", c_bool, (c_void_p,)),
    ("sd_generate_image", _enum, (c_void_p, c_void_p, POINTER(c_void_p))),
    ("sd_generate_video", _enum, (c_void_p, c_void_p, POINTER(c_void_p))),
    ("sd_cancel_generation", None, (c_void_p, _enum)),
    ("sd_result_get_image_count", c_size_t, (c_void_p,)),
    ("sd_result_get_image", c_void_p, (c_void_p, c_size_t)),
    ("sd_result_get_audio", POINTER(sd_audio_t), (c_void_p,)),
    ("sd_result_get_fps", c_int, (c_void_p,)),
    ("sd_result_free", None, (c_void_p,)),
    ("sd_upscaler_create", _enum, (c_void_p, POINTER(c_void_p))),
    ("sd_upscaler_free", None, (c_void_p,)),
    ("sd_upscale", _enum, (c_void_p, c_void_p, POINTER(c_void_p))),
    ("sd_upscaler_probe_scale", c_int, (c_char_p,)),
    ("sd_dgl_run", _enum, (c_void_p, c_char_p, POINTER(sd_dgl_input_t), c_size_t,
                           POINTER(c_void_p))),
    ("sd_dgl_result_root", c_void_p, (c_void_p,)),
    ("sd_dgl_value_tensor", c_void_p, (c_void_p,)),
    ("sd_dgl_result_free", None, (c_void_p,)),
)

# Option purposes: which constructor an option object comes from.
CTX, IMG, VID, UPSCALER, UPSCALE = "ctx", "img", "vid", "upscaler", "upscale"
_CREATORS = {CTX: "sd_ctx_opt_create", IMG: "sd_img_gen_opt_create",
             VID: "sd_vid_gen_opt_create", UPSCALER: "sd_upscaler_opt_create",
             UPSCALE: "sd_upscale_opt_create"}

# Every option key localm sets: key -> (setter type, purposes it is set on).
KEYS: dict[str, tuple[str, tuple[str, ...]]] = {
    **{k: ("string", (CTX,)) for k in (
        "model_path", "clip_l_path", "clip_g_path", "clip_vision_path", "t5xxl_path",
        "llm_path", "llm_vision_path", "diffusion_model_path",
        "high_noise_diffusion_model_path", "vae_path", "taesd_path", "control_net_path",
        "backend", "params_backend", "max_vram", "tokenizer", "flash_attn_mode")},
    **{k: ("bool", (CTX,)) for k in (
        "flash_attn", "diffusion_flash_attn", "enable_mmap", "vae_conv_direct",
        "force_sdxl_vae_conv_scale", "diffusion_conv_direct", "auto_fit", "batched_cfg")},
    "n_threads": ("int", (CTX,)),
    "embeddings": ("embeddings", (CTX,)),
    "prompt": ("string", (IMG, VID)),
    "negative_prompt": ("string", (IMG, VID)),
    "width": ("int", (IMG, VID)),
    "height": ("int", (IMG, VID)),
    "seed": ("int", (IMG, VID)),
    "clip_skip": ("int", (IMG, VID)),
    "strength": ("float", (IMG, VID)),
    "loras": ("loras", (IMG, VID)),
    "init_image": ("tensor", (IMG, VID)),
    "sample.steps": ("int", (IMG, VID)),
    "sample.guidance.txt_cfg": ("float", (IMG, VID)),
    "sample.method": ("string", (IMG, VID)),
    "sample.scheduler": ("string", (IMG, VID)),
    "vae_tiling.enabled": ("bool", (IMG, VID)),
    "vae_tiling.tile_size_w": ("int", (IMG, VID)),
    "vae_tiling.tile_size_h": ("int", (IMG, VID)),
    "batch_count": ("int", (IMG,)),
    "mask_image": ("tensor", (IMG,)),
    "ref_images": ("tensors", (IMG,)),
    "control_image": ("tensor", (IMG,)),
    "control_strength": ("float", (IMG,)),
    "sample.guidance.distilled_guidance": ("float", (IMG,)),
    "hires.enabled": ("bool", (IMG,)),
    "hires.upscaler": ("string", (IMG,)),
    "hires.model_path": ("string", (IMG,)),
    "hires.scale": ("float", (IMG,)),
    "hires.steps": ("int", (IMG,)),
    "hires.denoising_strength": ("float", (IMG,)),
    "hires.upscale_tile_size": ("int", (IMG,)),
    "video_frames": ("int", (VID,)),
    "fps": ("int", (VID,)),
    "sample.flow_shift": ("float", (VID,)),
    "moe_boundary": ("float", (VID,)),
    "high_noise_sample.steps": ("int", (VID,)),
    "end_image": ("tensor", (VID,)),
    "tile_size": ("int", (UPSCALER,)),
    "image": ("tensor", (UPSCALE,)),
}
KEYS["model_path"] = ("string", (CTX, UPSCALER))

_CANNY_SOURCE = (b"fn main(image) {\n"
                 b"    return image::canny(image, high_threshold = 0.08, low_threshold = 0.08, "
                 b"weak = 0.8, strong = 1)\n"
                 b"}\n")


def _declare(lib: ctypes.CDLL) -> None:
    """Set argtypes/restype for every function in ``_FUNCTIONS``. Raises
    ``AttributeError`` when the library lacks one."""
    for name, restype, argtypes in _FUNCTIONS:
        f = getattr(lib, name)
        f.restype = restype
        f.argtypes = list(argtypes)


def _add_dll_dir(directory: Path) -> None:
    """Make *directory* resolvable for the library's transitive imports."""
    if sys.platform == "win32":
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
        add = getattr(os, "add_dll_directory", None)
        if add is not None:
            try:
                add(str(directory))
            except OSError:
                pass
    else:
        os.environ["LD_LIBRARY_PATH"] = (
            str(directory) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))


def _register_backends(lib, runtime_dir: Path) -> None:
    """Register the runtime's ggml compute backends from *runtime_dir* for the
    loaded stable-diffusion library *lib*.

    A split build (``ggml`` beside the main library, backends as loadable
    modules) is registered with ``ggml_backend_load_all_from_path`` on that
    directory: the library's own default search looks beside the host
    executable, which here is the Python interpreter. A monolithic build
    registers its backends when it loads, so nothing is done when a device is
    already registered.

    On Windows the functions come from ``ggml.dll`` beside the library. Elsewhere
    they are looked up through *lib*'s own handle, which also searches the
    libraries it links, so registration reaches the ggml copy *lib* uses; a ggml
    loaded by another path is a separate copy with its own backend registry.
    See test_backends_register_through_the_main_library_handle."""
    if sys.platform == "win32":
        ggml_path = runtime_dir / "ggml.dll"
        if not ggml_path.exists():
            return
        ggml = ctypes.CDLL(str(ggml_path), mode=0)
    else:
        ggml = lib
    count = getattr(ggml, "ggml_backend_dev_count", None)
    if count is not None:
        count.restype = c_size_t
        if int(count()) > 0:
            return
    load_from = getattr(ggml, "ggml_backend_load_all_from_path", None)
    if load_from is None:
        return
    load_from.restype = None
    load_from.argtypes = [c_char_p]
    load_from(str(runtime_dir).encode("utf-8"))


def load_library(runtime_dir: Path, extra_dll_dirs: Optional[list] = None) -> ctypes.CDLL:
    """Load the stable-diffusion library from *runtime_dir*, register its ggml
    backends, declare its functions and run :func:`verify_abi`.

    *extra_dll_dirs*: further directories for transitive imports (the ROCm
    build's hipBLAS/rocBLAS). Raises ``OSError`` when the library or one of its
    imports cannot be loaded, and :class:`AbiMismatch` when it lacks a function
    in ``_FUNCTIONS`` or :func:`verify_abi` refuses it."""
    runtime_dir = Path(runtime_dir)
    from localm import comgr_temp, elf_deps
    comgr_temp.register_if_hip(runtime_dir)
    elf_deps.open_cxx_library(runtime_dir)
    _add_dll_dir(runtime_dir)
    for d in extra_dll_dirs or []:
        _add_dll_dir(Path(d))
    if extra_dll_dirs:
        from localm import rocm_paths
        from localm.debuglog import logger
        for why in elf_deps.open_libraries(runtime_dir, rocm_paths.rocm_runtime_dirs()):
            logger.warning("sdcpp runtime: a library of ROCm did not open: %s", why)
    mode = 0 if sys.platform == "win32" else ctypes.RTLD_GLOBAL
    lib = ctypes.CDLL(str(runtime_dir / lib_filename()), mode=mode)
    _register_backends(lib, runtime_dir)
    try:
        _declare(lib)
    except AttributeError as e:
        raise AbiMismatch(
            f"stable-diffusion.cpp runtime in {runtime_dir} lacks a function localm binds "
            f"({e}). Reinstall it with 'localm setup-sdcpp --force'.") from e
    verify_abi(lib)
    return lib


def last_error(lib) -> str:
    """The library's diagnostic for the calling thread's last failed call, or ''."""
    return (lib.sd_get_last_error() or b"").decode("utf-8", "replace").strip()


class Options:
    """One option object of purpose *purpose* (``CTX``, ``IMG``, ``VID``,
    ``UPSCALER`` or ``UPSCALE``), filled through :meth:`set`. Use as a context
    manager or call :meth:`free`. Tensors passed to :meth:`set` are retained by
    the library; the caller may free its own handles afterwards. Not thread-safe."""

    def __init__(self, lib, purpose: str):
        self.lib = lib
        self.purpose = purpose
        self.ptr = getattr(lib, _CREATORS[purpose])()
        if not self.ptr:
            raise MemoryError(f"stable-diffusion.cpp could not create {purpose} options")

    def __enter__(self) -> Options:
        return self

    def __exit__(self, *_exc) -> None:
        self.free()

    def free(self) -> None:
        """Release the option object. Idempotent."""
        if self.ptr:
            self.lib.sd_opt_free(self.ptr)
            self.ptr = None

    def set(self, key: str, value) -> None:
        """Set *key* to *value* through the setter ``KEYS`` names for it.
        *value*: a str, bool, int or float; a tensor handle for ``tensor``; a
        list of tensor handles for ``tensors``; a list of ``{"path", "multiplier",
        "is_high_noise"}`` for ``loras``; a list of ``(name, path)`` for
        ``embeddings``. Raises ``KeyError`` for a key not in ``KEYS`` or not of
        this purpose, and :class:`SdOptionError` when the library refuses it."""
        kind, purposes = KEYS[key]
        if self.purpose not in purposes:
            raise KeyError(f"{key} is not a {self.purpose} option")
        lib, k = self.lib, key.encode("ascii")
        if kind == "string":
            status = lib.sd_opt_set_string(self.ptr, k, str(value).encode("utf-8"))
        elif kind == "bool":
            status = lib.sd_opt_set_bool(self.ptr, k, bool(value))
        elif kind == "int":
            status = lib.sd_opt_set_int(self.ptr, k, int(value))
        elif kind == "float":
            status = lib.sd_opt_set_float(self.ptr, k, float(value))
        elif kind == "tensor":
            status = lib.sd_opt_set_tensor(self.ptr, k, value)
        elif kind == "tensors":
            arr = (c_void_p * len(value))(*value)
            status = lib.sd_opt_set_tensors(self.ptr, k, arr, len(value))
        elif kind == "loras":
            arr = (sd_lora_t * len(value))()
            names = []
            for i, lora in enumerate(value):
                names.append(str(lora["path"]).encode("utf-8"))
                arr[i].path = names[-1]
                arr[i].multiplier = float(lora.get("multiplier", 1.0))
                arr[i].is_high_noise = bool(lora.get("is_high_noise", False))
            status = lib.sd_opt_set_loras(self.ptr, k, arr, len(value))
        elif kind == "embeddings":
            arr = (sd_embedding_t * len(value))()
            names = []
            for i, (name, path) in enumerate(value):
                names += [str(name).encode("utf-8"), str(path).encode("utf-8")]
                arr[i].name, arr[i].path = names[-2], names[-1]
            status = lib.sd_opt_set_embeddings(self.ptr, k, arr, len(value))
        else:
            raise KeyError(f"{key} has an unknown setter type {kind}")
        if status != SD_STATUS_OK:
            raise SdOptionError(key, int(status), last_error(lib))


def image_tensor(lib, img: dict, channels=(1, 3, 4)) -> int:
    """A new U8 tensor ``[channel, width, height]`` holding *img*
    (``{"width", "height", "channel", "data"}``, interleaved 8-bit pixels). The
    caller frees it with ``sd_tensor_free``. Raises ``ValueError`` when the data
    does not match the size or the channel count is not one of *channels*, and
    :class:`SdOptionError` when the library refuses it."""
    w, h, c, data = int(img["width"]), int(img["height"]), int(img["channel"]), img["data"]
    if c not in channels or w < 1 or h < 1 or len(data) != w * h * c:
        raise ValueError("an input image buffer does not match its size")
    shape = (c_int64 * 3)(c, w, h)
    buf = (c_uint8 * len(data)).from_buffer_copy(data)
    t = lib.sd_tensor_create(SD_TENSOR_U8, 3, shape, buf, len(data))
    if not t:
        raise SdOptionError("image", SD_STATUS_INVALID_ARGUMENT, last_error(lib))
    return t


def tensor_image(lib, tensor) -> Optional[dict]:
    """``{"width", "height", "channel", "data"}`` copied from U8 image tensor
    *tensor* (``[channel, width, height]``), or None when it is not one."""
    if not tensor or lib.sd_tensor_type(tensor) != SD_TENSOR_U8 or lib.sd_tensor_rank(tensor) != 3:
        return None
    c, w, h = (int(lib.sd_tensor_dim(tensor, i)) for i in range(3))
    size = int(lib.sd_tensor_byte_size(tensor))
    data = lib.sd_tensor_data(tensor)
    if c < 1 or w < 1 or h < 1 or size != c * w * h or not data:
        return None
    return {"width": w, "height": h, "channel": c, "data": ctypes.string_at(data, size)}


def tensor_samples(lib, tensor) -> Optional[tuple[int, int, bytes]]:
    """``(channels, sample_count, little-endian float32 bytes)`` of F32 audio
    tensor *tensor* (``[channels, samples]``), or None when it is not one."""
    if not tensor or lib.sd_tensor_type(tensor) != SD_TENSOR_F32 or lib.sd_tensor_rank(tensor) != 2:
        return None
    c, n = int(lib.sd_tensor_dim(tensor, 0)), int(lib.sd_tensor_dim(tensor, 1))
    size = int(lib.sd_tensor_byte_size(tensor))
    data = lib.sd_tensor_data(tensor)
    if c < 1 or n < 1 or size != c * n * 4 or not data:
        return None
    return c, n, ctypes.string_at(data, size)


def canny(lib, dgl_ctx, img: dict) -> dict:
    """*img* (RGB) turned into its canny edge map by the library's DGL
    ``image::canny`` on *dgl_ctx*, with the thresholds the former
    ``canny=true`` preprocessing rule used. Raises ``RuntimeError`` when the
    run fails."""
    t = image_tensor(lib, img, (3,))
    result = c_void_p()
    try:
        inp = sd_dgl_input_t()
        inp.name = b"image"
        inp.kind = SD_DGL_INPUT_TENSOR
        inp.value.tensor = t
        status = lib.sd_dgl_run(dgl_ctx, _CANNY_SOURCE, ctypes.byref(inp), 1,
                                ctypes.byref(result))
    finally:
        lib.sd_tensor_free(t)
    try:
        if status != SD_STATUS_OK or not result:
            raise RuntimeError(f"canny preprocessing failed: {last_error(lib) or status}")
        out = tensor_image(lib, lib.sd_dgl_value_tensor(lib.sd_dgl_result_root(result)))
        if out is None:
            raise RuntimeError("canny preprocessing returned no image")
        return out
    finally:
        if result:
            lib.sd_dgl_result_free(result)


def check_keys(lib) -> list[str]:
    """Every ``KEYS`` entry the library does not know for one of its purposes,
    and every ``sampling`` sampler or scheduler name it refuses. Empty when all
    match. Hires upscaler names are not checked here: the library's setter
    takes any string for ``hires.upscaler`` and refuses an unknown one only
    when a generation starts. Sets nothing on a live object: keys are checked with ``sd_opt_unset``
    on fresh option objects, names on a throwaway image option object."""
    bad: list[str] = []
    objs = {p: Options(lib, p) for p in _CREATORS}
    try:
        for key, (_kind, purposes) in KEYS.items():
            for p in purposes:
                status = lib.sd_opt_unset(objs[p].ptr, key.encode("ascii"))
                if status != SD_STATUS_OK:
                    bad.append(f"{p}.{key} (status {status})")
        img = objs[IMG].ptr
        for key, names in (("sample.method", sampling.SAMPLE_METHODS),
                           ("sample.scheduler", sampling.SCHEDULERS)):
            for name in names:
                if lib.sd_opt_set_string(img, key.encode("ascii"), name.encode()) != SD_STATUS_OK:
                    bad.append(f"{key}={name}")
    finally:
        for o in objs.values():
            o.free()
    return bad


def verify_abi(lib) -> None:
    """Refuse a library that is not the pinned commit or does not know every
    option key and sampler and scheduler name localm sets (``check_keys``).
    Raises :class:`AbiMismatch` naming what differs."""
    raw = lib.sd_commit()
    commit = (raw or b"").decode("utf-8", "replace").strip().lower()
    if len(commit) < 7 or not pins.COMMIT.startswith(commit):
        raise AbiMismatch(
            f"stable-diffusion.cpp runtime is commit {commit or '(unknown)'}, but localm "
            f"binds commit {pins.COMMIT[:7]} ({pins.TAG}). Reinstall it with "
            "'localm setup-sdcpp --force'.")
    bad = check_keys(lib)
    if bad:
        raise AbiMismatch(
            f"stable-diffusion.cpp {ABI_MISMATCH_TEXT} "
            f"({', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}). Reinstall it with "
            "'localm setup-sdcpp --force'.")


def list_devices(lib) -> list[tuple[str, str]]:
    """``(name, description)`` for every ggml device the runtime can use."""
    need = int(lib.sd_list_devices(None, 0))
    if need <= 0:
        return []
    buf = ctypes.create_string_buffer(need + 1)
    lib.sd_list_devices(buf, need + 1)
    out = []
    for line in buf.value.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        name, _, desc = line.partition("\t")
        out.append((name.strip(), desc.strip()))
    return out


class _GgmlInitParams(Structure):
    _fields_ = [("mem_size", c_size_t), ("mem_buffer", c_void_p), ("no_alloc", c_bool)]


_GGML_TYPE_F32 = 0
_TENSOR_PROBE_STEP = 64 * 1024 ** 2
TENSOR_PROBE_CEILING = 1024 ** 4


def _ggml_handles(lib, runtime_dir: Path) -> list:
    """The loaded libraries that may export the ggml C API for *lib*: on Windows
    ``ggml-base.dll`` and ``ggml.dll`` beside it (when present), elsewhere *lib*
    itself (its handle also searches the libraries it links)."""
    if sys.platform != "win32":
        return [lib]
    out = []
    for name in ("ggml-base.dll", "ggml.dll"):
        path = Path(runtime_dir) / name
        if path.exists():
            out.append(ctypes.CDLL(str(path), mode=0))
    return out


def _ggml_fn(handles, name, restype, *argtypes):
    for h in handles:
        f = getattr(h, name, None)
        if f is not None:
            f.restype = restype
            f.argtypes = list(argtypes)
            return f
    return None


def max_tensor_bytes(lib, runtime_dir: Path, device_name: str) -> Optional[int]:
    """The largest F32 tensor, in bytes, the ggml device *device_name* accepts
    as an op's input and output, rounded down to ``_TENSOR_PROBE_STEP``.
    ``TENSOR_PROBE_CEILING`` when it accepts one that large. None when the
    runtime does not export the ggml functions the probe needs, the device is
    not registered, or it refuses even ``_TENSOR_PROBE_STEP``. Asks
    ``ggml_backend_dev_supports_op`` about a scale of a 1-D tensor; allocates
    no device memory. Call after :func:`load_library`."""
    handles = _ggml_handles(lib, runtime_dir)
    init = _ggml_fn(handles, "ggml_init", c_void_p, _GgmlInitParams)
    free = _ggml_fn(handles, "ggml_free", None, c_void_p)
    new_1d = _ggml_fn(handles, "ggml_new_tensor_1d", c_void_p, c_void_p, _enum, c_int64)
    scale = _ggml_fn(handles, "ggml_scale", c_void_p, c_void_p, c_void_p, c_float)
    by_name = _ggml_fn(handles, "ggml_backend_dev_by_name", c_void_p, c_char_p)
    supports = _ggml_fn(handles, "ggml_backend_dev_supports_op", c_bool, c_void_p, c_void_p)
    if (init is None or free is None or new_1d is None or scale is None or by_name is None
            or supports is None):
        return None
    dev = by_name(device_name.encode("utf-8"))
    if not dev:
        return None

    def accepts(nbytes: int) -> bool:
        ctx = init(_GgmlInitParams(64 * 1024, None, True))
        if not ctx:
            raise RuntimeError("ggml_init failed")
        try:
            t = new_1d(ctx, _GGML_TYPE_F32, nbytes // 4)
            op = scale(ctx, t, 1.0)
            return bool(supports(dev, op))
        finally:
            free(ctx)

    if not accepts(_TENSOR_PROBE_STEP):
        return None
    if accepts(TENSOR_PROBE_CEILING):
        return TENSOR_PROBE_CEILING
    lo, hi = 1, TENSOR_PROBE_CEILING // _TENSOR_PROBE_STEP
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if accepts(mid * _TENSOR_PROBE_STEP):
            lo = mid
        else:
            hi = mid
    return lo * _TENSOR_PROBE_STEP


_GGML_TYPE_F16 = 1
_GGML_PREC_F32 = 10
_ATTENTION_PROBE_HEADS = 12
_ATTENTION_PROBE_HEAD_DIM = 128
_ATTENTION_PROBE_FIRST_TOKENS = 512
_ATTENTION_PROBE_MAX_TOKENS = 8192
_ATTENTION_PROBE_MIN_SECONDS = 0.1


def attention_flops(tokens: int, dim: int) -> int:
    """Floating point operations of one unmasked self-attention over *tokens*
    tokens of hidden size *dim* (heads times head size): ``4 * tokens**2 *
    dim``, the count ggml-vulkan gives a FLASH_ATTN_EXT node."""
    return 4 * int(tokens) * int(tokens) * int(dim)


_GGML_DEVICE_TYPE_GPU = 1
_GGML_DEVICE_TYPE_IGPU = 2
_GGML_DEVICE_TYPES = {0: "cpu", 1: "gpu", 2: "igpu", 3: "accel", 4: "meta"}


class _GgmlDevCaps(Structure):
    _fields_ = [("async_", c_bool), ("host_buffer", c_bool), ("buffer_from_host_ptr", c_bool),
                ("events", c_bool), ("mmap_support", c_bool)]


class _GgmlDevProps(Structure):
    _fields_ = [("name", c_char_p), ("description", c_char_p), ("memory_free", c_size_t),
                ("memory_total", c_size_t), ("type", _enum), ("device_id", c_char_p),
                ("caps", _GgmlDevCaps)]


# The structs above that mirror ggml's headers, not stable-diffusion.h:
# binding name -> (ggml header file, C struct name).
GGML_STRUCTS = {
    "_GgmlInitParams": ("ggml.h", "ggml_init_params"),
    "_GgmlDevCaps": ("ggml-backend.h", "ggml_backend_dev_caps"),
    "_GgmlDevProps": ("ggml-backend.h", "ggml_backend_dev_props"),
}


def device_props(lib, runtime_dir: Path) -> list[dict]:
    """``{"name", "description", "type", "device_id"}`` for every ggml device,
    from ``ggml_backend_dev_get_props``: *type* is ``"cpu"``, ``"gpu"``,
    ``"igpu"``, ``"accel"`` or ``"meta"``; *device_id* the lower-case PCI bus id
    (``"0000:2d:00.0"``) or None. Empty when the runtime does not export the
    functions. Call after :func:`load_library`."""
    handles = _ggml_handles(lib, runtime_dir)
    count = _ggml_fn(handles, "ggml_backend_dev_count", c_size_t)
    get = _ggml_fn(handles, "ggml_backend_dev_get", c_void_p, c_size_t)
    props_fn = _ggml_fn(handles, "ggml_backend_dev_get_props", None, c_void_p,
                        POINTER(_GgmlDevProps))
    if count is None or get is None or props_fn is None:
        return []
    out = []
    for i in range(count()):
        dev = get(i)
        if not dev:
            continue
        props = _GgmlDevProps()
        props_fn(dev, ctypes.byref(props))
        out.append({
            "name": (props.name or b"").decode("utf-8", "replace"),
            "description": (props.description or b"").decode("utf-8", "replace"),
            "type": _GGML_DEVICE_TYPES.get(int(props.type)),
            "device_id": (props.device_id.decode("ascii", "replace").lower()
                          if props.device_id else None),
        })
    return out


def device_free_bytes(lib, device_name: str) -> Optional[int]:
    """Free memory of ggml device *device_name* in bytes as the library reports it
    (``sd_device_memory``), or None when it does not know the device or reports
    no figure."""
    free, total = c_size_t(0), c_size_t(0)
    if not lib.sd_device_memory(device_name.encode("utf-8"), ctypes.byref(free),
                                ctypes.byref(total)):
        return None
    return int(free.value) if total.value else None


def _typed_devices(lib, runtime_dir: Path) -> list[tuple[str, int]]:
    """``(name, ggml device type)`` of every device: from the ggml device
    functions, else (a runtime that exports none) every non-CPU device
    ``sd_list_devices`` names, as a discrete GPU."""
    handles = _ggml_handles(lib, runtime_dir)
    count = _ggml_fn(handles, "ggml_backend_dev_count", c_size_t)
    get = _ggml_fn(handles, "ggml_backend_dev_get", c_void_p, c_size_t)
    kind = _ggml_fn(handles, "ggml_backend_dev_type", _enum, c_void_p)
    name = _ggml_fn(handles, "ggml_backend_dev_name", c_char_p, c_void_p)
    if count is None or get is None or kind is None or name is None:
        return [(n, _GGML_DEVICE_TYPE_GPU) for n, _desc in list_devices(lib)
                if n.upper() != "CPU"]
    out = []
    for i in range(count()):
        dev = get(i)
        if dev:
            out.append(((name(dev) or b"").decode("utf-8", "replace"), int(kind(dev))))
    return out


def default_device(lib, runtime_dir: Path) -> Optional[str]:
    """The name of the device the library runs a model on when no backend is
    set: the discrete GPU with the most free memory (``device_free_bytes``),
    else the integrated GPU with the most, as the library's own main-device
    choice does; when no GPU reports free memory, the first discrete GPU, else
    the first integrated one. None when there is no GPU. Call after
    :func:`load_library`."""
    devices = [(n, t) for n, t in _typed_devices(lib, runtime_dir) if n]
    for wanted in (_GGML_DEVICE_TYPE_GPU, _GGML_DEVICE_TYPE_IGPU):
        best, best_free = None, 0
        for n, t in devices:
            free = device_free_bytes(lib, n) if t == wanted else None
            if free and free > best_free:
                best, best_free = n, free
        if best is not None:
            return best
    for wanted in (_GGML_DEVICE_TYPE_GPU, _GGML_DEVICE_TYPE_IGPU):
        for n, t in devices:
            if t == wanted:
                return n
    return None


def attention_rate(lib, runtime_dir: Path, device_name: str,
                   head_dim: int = _ATTENTION_PROBE_HEAD_DIM) -> Optional[float]:
    """Flash attention throughput of ggml device *device_name*, in floating
    point operations per second: the fastest of two timed runs of one
    FLASH_ATTN_EXT op (F32 queries, F16 keys and values, F32 accumulation, head
    size *head_dim*, the attention the diffusion models run). The token count starts
    at ``_ATTENTION_PROBE_FIRST_TOKENS`` and doubles until one op takes
    ``_ATTENTION_PROBE_MIN_SECONDS`` or the count reaches
    ``_ATTENTION_PROBE_MAX_TOKENS``, so no single op runs much past a few
    tenths of a second. None when the runtime does not export the ggml
    functions the probe needs, the device is not registered, or it does not
    support the op. Raises RuntimeError when the device cannot run it. Call
    after :func:`load_library`."""
    import time
    handles = _ggml_handles(lib, runtime_dir)
    found = {name: _ggml_fn(handles, name, restype, *argtypes) for name, restype, argtypes in (
        ("ggml_init", c_void_p, (_GgmlInitParams,)),
        ("ggml_free", None, (c_void_p,)),
        ("ggml_new_tensor_3d", c_void_p, (c_void_p, _enum, c_int64, c_int64, c_int64)),
        ("ggml_flash_attn_ext", c_void_p,
         (c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_float, c_float, c_float)),
        ("ggml_prec_set_acc", c_bool, (c_void_p, _enum)),
        ("ggml_new_graph", c_void_p, (c_void_p,)),
        ("ggml_build_forward_expand", None, (c_void_p, c_void_p)),
        ("ggml_backend_dev_by_name", c_void_p, (c_char_p,)),
        ("ggml_backend_dev_supports_op", c_bool, (c_void_p, c_void_p)),
        ("ggml_backend_dev_init", c_void_p, (c_void_p, c_char_p)),
        ("ggml_backend_free", None, (c_void_p,)),
        ("ggml_backend_alloc_ctx_tensors", c_void_p, (c_void_p, c_void_p)),
        ("ggml_backend_buffer_clear", None, (c_void_p, c_uint8)),
        ("ggml_backend_buffer_free", None, (c_void_p,)),
        ("ggml_backend_graph_compute", _enum, (c_void_p, c_void_p)),
    )}
    if any(f is None for f in found.values()):
        return None
    fn: dict[str, Any] = found
    dev = fn["ggml_backend_dev_by_name"](device_name.encode("utf-8"))
    if not dev:
        return None
    backend = fn["ggml_backend_dev_init"](dev, None)
    if not backend:
        raise RuntimeError(f"ggml could not start device {device_name}")
    heads, head_dim = _ATTENTION_PROBE_HEADS, int(head_dim)
    try:
        tokens = _ATTENTION_PROBE_FIRST_TOKENS
        while True:
            ctx = fn["ggml_init"](_GgmlInitParams(1024 * 1024, None, True))
            if not ctx:
                raise RuntimeError("ggml_init failed")
            buf = None
            try:
                q = fn["ggml_new_tensor_3d"](ctx, _GGML_TYPE_F32, head_dim, tokens, heads)
                k = fn["ggml_new_tensor_3d"](ctx, _GGML_TYPE_F16, head_dim, tokens, heads)
                v = fn["ggml_new_tensor_3d"](ctx, _GGML_TYPE_F16, head_dim, tokens, heads)
                op = fn["ggml_flash_attn_ext"](ctx, q, k, v, None, head_dim ** -0.5, 0.0, 0.0)
                fn["ggml_prec_set_acc"](op, _GGML_PREC_F32)
                if not fn["ggml_backend_dev_supports_op"](dev, op):
                    return None
                graph = fn["ggml_new_graph"](ctx)
                fn["ggml_build_forward_expand"](graph, op)
                buf = fn["ggml_backend_alloc_ctx_tensors"](ctx, backend)
                if not buf:
                    raise RuntimeError(f"could not allocate the attention probe on {device_name}")
                fn["ggml_backend_buffer_clear"](buf, 0)
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    status = fn["ggml_backend_graph_compute"](backend, graph)
                    times.append(time.perf_counter() - t0)
                    if status != 0:
                        raise RuntimeError(
                            f"the attention probe failed on {device_name} (ggml status {status})")
            finally:
                if buf:
                    fn["ggml_backend_buffer_free"](buf)
                fn["ggml_free"](ctx)
            best = max(min(times[1:]), 1e-9)
            if best >= _ATTENTION_PROBE_MIN_SECONDS or tokens * 2 > _ATTENTION_PROBE_MAX_TOKENS:
                return attention_flops(tokens, heads * head_dim) / best
            tokens *= 2
    finally:
        fn["ggml_backend_free"](backend)
