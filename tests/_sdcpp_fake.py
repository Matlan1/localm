# SPDX-License-Identifier: AGPL-3.0-or-later
"""An in-process stand-in for stable-diffusion.cpp's C API, as the media worker
(``localm.media.sdcpp._child``) and its binding call it: opaque option objects
filled through typed setters, opaque tensors, opaque results, a per-context
progress callback, and the DGL run the canny preprocessing uses.

It records what the worker set (``FakeSdLib.last_options``), what it freed, and
lets a test script what a generation returns (``images``, ``audio``, ``fps``,
``status``) and which progress events it emits (``events``)."""

from __future__ import annotations

import ctypes
import itertools
from typing import Any, Callable, Optional

from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import pins

_ids = itertools.count(0x1000, 0x10)


class _Tensor:
    def __init__(self, type_: int, shape: tuple, data: bytes):
        self.type = type_
        self.shape = tuple(int(d) for d in shape)
        self.buf = (ctypes.c_uint8 * max(1, len(data))).from_buffer_copy(data or b"\0")
        self.size = len(data)


class _Result:
    def __init__(self, images: list, audio: Optional[tuple], fps: int):
        self.images = images
        self.audio = audio
        self.fps = fps


def _h(handle) -> int:
    """A handle the worker passes, as an int (it may pass a ``c_void_p``)."""
    return int(handle.value) if isinstance(handle, ctypes.c_void_p) else int(handle)


def _image_bytes(w: int, h: int, c: int, value: int) -> bytes:
    return bytes([value]) * (w * h * c)


def progress_event(stage: str, completed: int, total: int, *, frames=(), step_seconds=0.25,
                   detail: bool = True):
    """A ``sd_generation_progress_t`` of *stage* and a pointer to it, as the
    library hands a progress callback. A ``sampling`` event carries
    ``stage_data`` with *step_seconds* and, as its denoised preview frames, the
    tensor handles *frames*. Returns ``(pointer, keepalive)``: keep the second
    alive while the pointer is used."""
    ev = b.sd_generation_progress_t()
    ev.stage = stage.encode()
    ev.completed, ev.total = completed, total
    keep: list = [ev]
    if stage == "sampling" and detail:
        sp = b.sd_sampling_progress_t()
        sp.sample_pass, sp.step_seconds = 1, step_seconds
        if frames:
            arr = (ctypes.c_void_p * len(frames))(*frames)
            sp.denoised.frame_count = len(frames)
            sp.denoised.frames = ctypes.cast(arr, ctypes.POINTER(ctypes.c_void_p))
            keep.append(arr)
        keep.append(sp)
        ev.stage_data = ctypes.addressof(sp)
    return ctypes.pointer(ev), keep


class FakeSdLib:
    """The library. *images*: ``(width, height, channel, fill value)`` per
    returned image or frame. *status*: what ``sd_generate_*`` returns.
    *null_result*: return no result handle. *audio*: float samples of a mono
    soundtrack. *events*: ``(stage, completed, total)`` progress events a
    generation emits, before it returns. *on_generate*: called at the start of
    each generation. *commit*: what ``sd_commit`` returns (the pinned commit by
    default). *unknown_keys*: option keys the library does not know. *refused*:
    ``(key, value)`` string options it refuses."""

    def __init__(self, *, images=((8, 4, 3, 7),), status: int = b.SD_STATUS_OK,
                 null_result: bool = False, audio=None, fps: int = 0,
                 events=(), on_generate: Optional[Callable[[], None]] = None,
                 version: str = "SD 1.x", image: bool = True, video: bool = False,
                 upscale_scale: int = 2, last_error: str = "",
                 commit: Optional[bytes] = pins.COMMIT[:7].encode(),
                 unknown_keys=(), refused=()):
        self.images = list(images)
        self.status = status
        self.null_result = null_result
        self.audio = audio
        self.fps = fps
        self.events = list(events)
        self.on_generate = on_generate
        self.version = version
        self.image = image
        self.video = video
        self.upscale_scale = upscale_scale
        self.error = last_error
        self.commit = commit
        self.unknown_keys = set(unknown_keys)
        self.refused = set(refused)
        self.options: dict[int, dict] = {}
        self.tensors: dict[int, _Tensor] = {}
        self.results: dict[int, _Result] = {}
        self.last_options: dict = {}
        self.ctx_options: dict = {}
        self.freed_results: list[int] = []
        self.freed_tensors: list[int] = []
        self.freed_options: list[int] = []
        self.cancel_modes: list[int] = []
        self.progress: dict[Any, tuple] = {}
        self.progress_registrations: list[dict] = []
        self.dgl_sources: list[bytes] = []
        self.generated: list[str] = []
        self._keep: list = []

    # -- diagnostics and build info
    def sd_get_last_error(self):
        return self.error.encode()

    def sd_commit(self):
        return self.commit

    def sd_version(self):
        return b"fake"

    def sd_get_system_info(self):
        return b"fake"

    def sd_list_devices(self, buf, size):
        text = b"CPU\tFake CPU"
        if buf is not None and size:
            ctypes.memmove(buf, text, min(len(text), size - 1))
        return len(text)

    def sd_device_memory(self, name, free, total):
        return False

    def sd_set_log_callback(self, cb, data, use_output_thread):
        self.log_cb = cb

    # -- options
    def _create(self, purpose):
        h = next(_ids)
        self.options[h] = {"purpose": purpose, "values": {}}
        return h

    def sd_ctx_opt_create(self):
        return self._create(b.CTX)

    def sd_img_gen_opt_create(self):
        return self._create(b.IMG)

    def sd_vid_gen_opt_create(self):
        return self._create(b.VID)

    def sd_upscaler_opt_create(self):
        return self._create(b.UPSCALER)

    def sd_upscale_opt_create(self):
        return self._create(b.UPSCALE)

    def sd_opt_free(self, h):
        self.freed_options.append(h)

    def _set(self, h, key, value):
        key = key.decode() if isinstance(key, bytes) else key
        spec = None if key in self.unknown_keys else b.KEYS.get(key)
        purpose = self.options[h]["purpose"]
        if spec is None:
            self.error = f"{key}: unknown parameter"
            return b.SD_STATUS_UNKNOWN_KEY
        if purpose not in spec[1]:
            self.error = f"{key}: parameter does not apply to this option object"
            return b.SD_STATUS_UNSUPPORTED
        self.options[h]["values"][key] = value
        return b.SD_STATUS_OK

    def sd_opt_set_bool(self, h, k, v):
        return self._set(h, k, bool(v))

    def sd_opt_set_int(self, h, k, v):
        return self._set(h, k, _h(v))

    def sd_opt_set_float(self, h, k, v):
        return self._set(h, k, float(v))

    def sd_opt_set_string(self, h, k, v):
        key = k.decode()
        if (key, v.decode()) in self.refused:
            self.error = f"{key}: invalid parameter value"
            return b.SD_STATUS_INVALID_ARGUMENT
        if key == "sample.method" and v.decode() not in b.sampling.SAMPLE_METHODS + ("auto",):
            self.error = f"{key}: invalid parameter value"
            return b.SD_STATUS_INVALID_ARGUMENT
        return self._set(h, k, v.decode())

    def sd_opt_set_tensor(self, h, k, t):
        return self._set(h, k, self.tensors[_h(t)])

    def sd_opt_set_tensors(self, h, k, arr, n):
        return self._set(h, k, [self.tensors[int(arr[i])] for i in range(n)])

    def sd_opt_set_loras(self, h, k, arr, n):
        return self._set(h, k, [{"path": arr[i].path.decode(), "multiplier": arr[i].multiplier,
                                 "is_high_noise": arr[i].is_high_noise} for i in range(n)])

    def sd_opt_set_embeddings(self, h, k, arr, n):
        return self._set(h, k, [(arr[i].name.decode(), arr[i].path.decode()) for i in range(n)])

    def sd_opt_unset(self, h, k):
        key = k.decode()
        spec = None if key in self.unknown_keys else b.KEYS.get(key)
        if spec is None:
            return b.SD_STATUS_UNKNOWN_KEY
        if self.options[h]["purpose"] not in spec[1]:
            return b.SD_STATUS_UNSUPPORTED
        self.options[h]["values"].pop(key, None)
        return b.SD_STATUS_OK

    # -- tensors
    def sd_tensor_create(self, type_, rank, shape, data, size):
        dims = tuple(shape[i] for i in range(rank))
        h = next(_ids)
        self.tensors[h] = _Tensor(type_, dims, ctypes.string_at(data, size))
        return h

    def _new_image(self, w, h, c, data: bytes) -> int:
        t = next(_ids)
        self.tensors[t] = _Tensor(b.SD_TENSOR_U8, (c, w, h), data)
        return t

    def new_image(self, w: int, h: int, c: int, fill: int = 0) -> int:
        """A U8 image tensor ``[c, w, h]`` filled with *fill*; its handle."""
        return self._new_image(w, h, c, _image_bytes(w, h, c, fill))

    def new_tensor(self, type_: int, shape: tuple, data: bytes = b"") -> int:
        """A tensor of any type and shape; its handle."""
        t = next(_ids)
        self.tensors[t] = _Tensor(type_, shape, data)
        return t

    def sd_tensor_free(self, t):
        self.freed_tensors.append(_h(t))

    def sd_tensor_type(self, t):
        return self.tensors[_h(t)].type

    def sd_tensor_rank(self, t):
        return len(self.tensors[_h(t)].shape)

    def sd_tensor_dim(self, t, i):
        return self.tensors[_h(t)].shape[i]

    def sd_tensor_byte_size(self, t):
        return self.tensors[_h(t)].size

    def sd_tensor_data(self, t):
        return ctypes.addressof(self.tensors[_h(t)].buf)

    # -- context
    def sd_ctx_create(self, opt, out):
        self.ctx_options = dict(self.options[opt]["values"])
        if self.status == b.SD_STATUS_LOAD_FAILED:
            return self.status
        out._obj.value = next(_ids)
        return b.SD_STATUS_OK

    def sd_ctx_free(self, ctx):
        self.freed_ctx = ctx

    def sd_ctx_get_dgl_ctx(self, ctx):
        return 0x77

    def sd_get_model_version_name(self, ctx):
        return self.version.encode()

    def sd_ctx_supports_image_generation(self, ctx):
        return self.image

    def sd_ctx_supports_video_generation(self, ctx):
        return self.video

    def sd_ctx_set_progress_callback(self, ctx, cb, data, opts):
        o = opts._obj if opts is not None else None
        reg = {"cb": cb, "preview": (o.preview.mode.decode() if o and o.preview.mode else None),
               "interval": o.preview.interval if o else 0,
               "denoised": bool(o.preview.denoised) if o else False}
        self.progress[ctx] = (cb, reg)
        self.progress_registrations.append(reg)
        return b.SD_STATUS_OK

    def sd_upscaler_set_progress_callback(self, up, cb, data, opts):
        self.progress[_h(up)] = (cb, {})
        return b.SD_STATUS_OK

    def sd_cancel_generation(self, ctx, mode):
        self.cancel_modes.append(mode)

    def _emit(self, key):
        cb = self.progress.get(key, (None, {}))[0]
        if cb is None:
            return
        for stage, completed, total in self.events:
            ev = b.sd_generation_progress_t()
            ev.stage = stage.encode()
            ev.completed, ev.total = completed, total
            if stage == "sampling":
                sp = b.sd_sampling_progress_t()
                sp.sample_pass, sp.step_seconds = 1, 0.25
                reg = self.progress[key][1]
                if reg.get("preview") and completed and completed % max(1, reg["interval"]) == 0:
                    frame = self._new_image(4, 2, 3, _image_bytes(4, 2, 3, completed))
                    arr = (ctypes.c_void_p * 1)(frame)
                    self._keep.append(arr)
                    sp.denoised.frame_count = 1
                    sp.denoised.frames = ctypes.cast(arr, ctypes.POINTER(ctypes.c_void_p))
                self._keep.append(sp)
                ev.stage_data = ctypes.addressof(sp)
            cb(ctypes.pointer(ev), None)

    def _generate(self, kind, ctx, opt, out):
        self.last_options = dict(self.options[opt]["values"])
        self.generated.append(kind)
        if self.on_generate is not None:
            self.on_generate()
        self._emit(ctx)
        if self.null_result:
            return self.status if self.status != b.SD_STATUS_OK else b.SD_STATUS_GENERATION_FAILED
        images = [self._new_image(w, h, c, _image_bytes(w, h, c, v)) for w, h, c, v in self.images]
        audio = None
        if self.audio is not None:
            data = (ctypes.c_float * len(self.audio))(*self.audio)
            t = next(_ids)
            self.tensors[t] = _Tensor(b.SD_TENSOR_F32, (1, len(self.audio)), bytes(data))
            audio = t
        r = next(_ids)
        self.results[r] = _Result(images, audio, self.fps)
        out._obj.value = r
        return self.status

    def sd_generate_image(self, ctx, opt, out):
        return self._generate("image", ctx, opt, out)

    def sd_generate_video(self, ctx, opt, out):
        return self._generate("video", ctx, opt, out)

    # -- results
    def sd_result_get_image_count(self, r):
        return len(self.results[_h(r)].images)

    def sd_result_get_image(self, r, i):
        return self.results[_h(r)].images[i]

    def sd_result_get_audio(self, r):
        res = self.results[_h(r)]
        if res.audio is None:
            return None
        a = b.sd_audio_t(48000, res.audio)
        self._keep.append(a)
        return ctypes.pointer(a)

    def sd_result_get_fps(self, r):
        return self.results[_h(r)].fps

    def sd_result_free(self, r):
        self.freed_results.append(_h(r))

    # -- upscaler
    def sd_upscaler_probe_scale(self, path):
        return self.upscale_scale

    def sd_upscaler_create(self, opt, out):
        self.upscaler_options = dict(self.options[opt]["values"])
        if self.status == b.SD_STATUS_LOAD_FAILED:
            return self.status
        out._obj.value = next(_ids)
        return b.SD_STATUS_OK

    def sd_upscaler_free(self, up):
        self.freed_upscaler = True

    def sd_upscale(self, up, opt, out):
        self.last_options = dict(self.options[opt]["values"])
        if self.null_result:
            return b.SD_STATUS_GENERATION_FAILED
        images = [self._new_image(w, h, c, _image_bytes(w, h, c, v)) for w, h, c, v in self.images]
        r = next(_ids)
        self.results[r] = _Result(images, None, 0)
        out._obj.value = r
        return self.status

    # -- DGL (the canny preprocessing)
    def sd_dgl_run(self, dgl, source, inputs, count, out):
        self.dgl_sources.append(source)
        src = self.tensors[int(inputs._obj.value.tensor)]
        c, w, h = src.shape
        edges = bytes(255 - x for x in bytes(src.buf)[:src.size])
        r = next(_ids)
        self.results[r] = _Result([self._new_image(w, h, c, edges)], None, 0)
        out._obj.value = r
        return b.SD_STATUS_OK

    def sd_dgl_result_root(self, r):
        return _h(r)

    def sd_dgl_value_tensor(self, v):
        return self.results[_h(v)].images[0]

    def sd_dgl_result_free(self, r):
        self.freed_results.append(_h(r))
