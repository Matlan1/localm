# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stable-diffusion.cpp generation the runtime refuses to run within the
``max_vram`` budget of its load: the worker recognises the refusal from the
library's out-of-memory status on a budgeted load, the runner raises
``SdBudgetRefused``, and the image and video backends load the model once more
without the budget and generate."""

from __future__ import annotations

import queue
import threading

import pytest

from localm import discover
from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import _child, shared
from localm.media.sdcpp import budget as sd_budget
from localm.media.sdcpp import runtime as sd_runtime
from localm.media.sdcpp.logrelay import RecoveredWarnings
from localm.media.sdcpp.runner import SdBudgetRefused, SdRunner, SdWorkerError
from localm.plugins.builtin.image.backends import native as image_native
from localm.plugins.builtin.video.backends import native as video_native
from tests._sdcpp_fake import FakeSdLib


@pytest.fixture(autouse=True)
def _reference_box(monkeypatch):
    from tests.test_sdcpp_gpu_reset_limit import pin_rx6900xt
    pin_rx6900xt(monkeypatch)


GIB = 1024 ** 3

GRAPH_FAILED = "diffusion graph allocation failed --- execution_engine.cpp:1030"
COMPUTE_FAILED = ("diffusion compute failed: ggml_status_alloc_failed "
                  "--- execution_engine.cpp:510")

REFUSED_LINES = [(b.SD_LOG_ERROR, GRAPH_FAILED), (b.SD_LOG_ERROR, COMPUTE_FAILED)]


@pytest.fixture
def worker(monkeypatch):
    def use(lib, *, budgeted):
        for name, value in (("lib", lib), ("ctx", 1234), ("redact", ()), ("paths", ()),
                            ("last_errors", []), ("budgeted", budgeted), ("progress_cb", None),
                            ("header_facts", {}), ("ctx_fields", {}), ("compute_names", ()),
                            ("flash_auto_by_name", {}), ("sampled", False)):
            monkeypatch.setattr(_child._State, name, value)
        return lib
    return use


REQUEST = {"prompt": "a fox", "width": 64, "height": 32, "steps": 2}


def test_out_of_memory_on_a_budgeted_load_is_a_budget_refusal_with_the_librarys_text(worker):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True,
                     last_error="out of device memory"), budgeted=True)
    with pytest.raises(_child._BudgetRefused, match="out of device memory"):
        _child._do_generate_image(dict(REQUEST), threading.Event())


@pytest.mark.parametrize("make", [_child._do_generate_image, _child._do_generate_video])
def test_a_refusal_is_recognised_for_images_and_for_video(worker, make):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True), budgeted=True)
    with pytest.raises(_child._BudgetRefused):
        make({**REQUEST, "video_frames": 3}, threading.Event())


def test_out_of_memory_without_a_budget_is_a_plain_failure(worker):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True), budgeted=False)
    with pytest.raises(RuntimeError) as got:
        _child._do_generate_image(dict(REQUEST), threading.Event())
    assert not isinstance(got.value, _child._BudgetRefused)


@pytest.mark.parametrize("status", [b.SD_STATUS_GENERATION_FAILED, b.SD_STATUS_LOAD_FAILED,
                                    b.SD_STATUS_UNSUPPORTED])
def test_a_failure_other_than_out_of_memory_on_a_budgeted_load_is_a_plain_failure(worker,
                                                                                   status):
    worker(FakeSdLib(status=status, null_result=True), budgeted=True)
    with pytest.raises(RuntimeError) as got:
        _child._do_generate_image(dict(REQUEST), threading.Event())
    assert not isinstance(got.value, _child._BudgetRefused)


def test_log_lines_alone_do_not_make_a_failure_a_budget_refusal(worker):
    log_cb, _progress = _child._make_callbacks(queue.Queue())

    def log_the_refusal_lines():
        for level, text in REFUSED_LINES:
            log_cb(level, text.encode("utf-8"), None)

    worker(FakeSdLib(status=b.SD_STATUS_GENERATION_FAILED, null_result=True,
                     on_generate=log_the_refusal_lines), budgeted=True)
    with pytest.raises(RuntimeError) as got:
        _child._do_generate_image(dict(REQUEST), threading.Event())
    assert not isinstance(got.value, _child._BudgetRefused)
    assert "diffusion compute failed" in str(got.value)


def test_a_cancel_wins_over_an_out_of_memory_status(worker):
    cancel = threading.Event()
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True, on_generate=cancel.set),
           budgeted=True)
    assert _child._do_generate_image(dict(REQUEST), cancel) == (
        "cancelled", "Generation cancelled.")


@pytest.mark.parametrize("fields,budgeted", [({"model_path": "m.gguf", "max_vram": "0.25"}, True),
                                             ({"model_path": "m.gguf"}, False),
                                             ({"model_path": "m.gguf", "max_vram": ""}, False)])
def test_a_load_is_budgeted_exactly_when_it_sets_max_vram(worker, monkeypatch, fields, budgeted):
    lib = worker(FakeSdLib(), budgeted=not budgeted)
    monkeypatch.setattr(_child._State, "ctx", None)
    monkeypatch.setattr(_child._State, "model_desc", "")
    _child._do_load({"ctx": fields})
    assert _child._State.budgeted is budgeted
    assert lib.ctx_options.get("max_vram") == (fields["max_vram"] if fields.get("max_vram")
                                               else None)


def _run_worker_main(monkeypatch, commands):
    from localm import _mp_spawn, debuglog
    for name in ("install_parent_death_watchdog", "ignore_interrupt_signals",
                 "suppress_native_error_dialogs"):
        monkeypatch.setattr(_mp_spawn, name, lambda: None)
    monkeypatch.setattr(debuglog, "attach_child_logging", lambda: None)
    monkeypatch.setattr(_child, "_use_c_ctype_locale", lambda: None)
    monkeypatch.setattr(_child._State, "progress_cb", None)
    monkeypatch.setattr(_child._State, "native_path", None)
    monkeypatch.delenv(_child._FAULT_ENV, raising=False)
    req_q, resp_q = queue.Queue(), queue.Queue()
    for command in commands:
        req_q.put(command)
    req_q.put(None)
    _child.worker_main(req_q, resp_q, threading.Event())
    return [resp_q.get_nowait() for _ in range(resp_q.qsize())]


def test_the_worker_replies_budget_refused_for_a_refused_generation(monkeypatch):
    def refused(payload, cancel_event):
        raise _child._BudgetRefused("stable-diffusion.cpp generation failed: x")
    monkeypatch.setattr(_child, "_do_generate_image", refused)
    replies = _run_worker_main(monkeypatch, [("generate_image", {})])
    assert replies == [("budget_refused", "stable-diffusion.cpp generation failed: x")]


def test_the_worker_replies_budget_refused_for_an_out_of_memory_status(worker, monkeypatch):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True,
                     last_error="out of device memory"), budgeted=True)
    replies = _run_worker_main(monkeypatch, [("generate_image", dict(REQUEST))])
    assert [r[0] for r in replies] == ["budget_refused"]
    assert "out of device memory" in replies[0][1]


class _Proc:
    def is_alive(self):
        return True


def test_the_runner_raises_budget_refused_for_that_reply():
    r = SdRunner()
    r._proc, r._resp_q, r._cancel = _Proc(), queue.Queue(), threading.Event()
    r._resp_q.put(("budget_refused", "generation failed: x"))
    with pytest.raises(SdBudgetRefused, match="generation failed: x") as info:
        r._wait("generate_image", 5)
    assert isinstance(info.value, SdWorkerError)


# --------------------------------------------------------------------------- #
#  backends                                                                   #
# --------------------------------------------------------------------------- #

class _Runner:
    """A worker that refuses every generation of a load with a ``max_vram``
    budget, as the runtime does when a segment does not fit it."""

    def __init__(self, video=False, refuse_budgeted=True):
        self.video = video
        self.refuse_budgeted = refuse_budgeted
        self.loaded_key = None
        self.loaded_ctx = None
        self.alive = False
        self.pid = 1
        self.loads, self.generates, self.shutdowns = [], [], 0

    def is_alive(self):
        return self.alive

    card = None

    def choose(self, runtime_dir):
        self.shutdown()

    def stop_for_reload(self):
        self.shutdown()

    def held(self):
        return None

    def ensure_loaded(self, key, runtime_dir, ctx, **kw):
        info = {"version": "Flux", "image": True, "video": self.video}
        if self.alive and key == self.loaded_key:
            return info
        self.loads.append((key, dict(ctx)))
        self.loaded_key, self.loaded_ctx, self.alive = key, dict(ctx), True
        return info

    def _refuse(self, params, on_event):
        self.generates.append((params, dict(self.loaded_ctx)))
        if self.refuse_budgeted and self.loaded_ctx.get("max_vram"):
            for level, text in REFUSED_LINES:
                on_event(("log", level, text.split(" --- ")[0]))
            raise SdBudgetRefused("stable-diffusion.cpp generation failed: diffusion model "
                                  "compute failed")

    def generate_image(self, params, *, on_event=None, cancel_check=None, timeout=None):
        self._refuse(params, on_event)
        w, h = params["width"], params["height"]
        return {"width": w, "height": h, "channel": 3, "data": bytes([9, 9, 9]) * (w * h),
                "seed": params["seed"]}

    def attention_rate(self, runtime_dir, head_dim=128, timeout=None, devices=None):
        return 1e15

    def generate_video(self, params, *, on_event=None, cancel_check=None, timeout=None):
        self._refuse(params, on_event)
        w, h = params["width"], params["height"]
        return {"width": w, "height": h, "channel": 3,
                "frames": [bytes([9, 9, 9]) * (w * h)] * params["video_frames"],
                "fps": params["fps"], "audio": None, "seed": params["seed"]}

    def shutdown(self, grace=5.0):
        self.shutdowns += 1
        self.alive = False
        self.loaded_key = self.loaded_ctx = None


def _gpu(free):
    return {"index": 0, "name": "AMD Radeon RX 6900 XT", "free": free, "total": 16 * GIB,
            "free_scope": discover.FREE_SCOPE_DEVICE}


@pytest.fixture
def media_env(tmp_path, monkeypatch):
    runner = _Runner()
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    backend = {"name": "vulkan", "platform": "win32"}
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend=backend["name"], path=tmp_path / "rt"))
    monkeypatch.setattr(sd_budget, "_platform", lambda: backend["platform"])
    monkeypatch.setattr(discover, "list_gpus",
                        lambda **kw: ([_gpu(int(0.6 * GIB))], discover.GPU_PROBE_OK))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    s = {"backend": "native", "native": {"model": str(model)}}
    return runner, s, backend


def test_a_refused_budget_reloads_without_it_and_saves_the_image(media_env, tmp_path):
    runner, s, _backend = media_env
    said = []
    out = tmp_path / "a.png"
    ok, msg = image_native.generate(s, "p", out, write_sidecar=False, width=64, height=64,
                                    on_progress=said.append)
    assert out.is_file() and out.stat().st_size > 0
    assert ok, msg
    (key1, ctx1), (key2, ctx2) = runner.loads
    assert ctx1["max_vram"] == "0.25"
    assert "max_vram" not in ctx2
    assert key1 == key2
    assert {k: v for k, v in ctx1.items() if k != "max_vram"} == ctx2
    assert [c.get("max_vram") for _p, c in runner.generates] == ["0.25", None]
    assert sd_budget.UNBUDGETED_RETRY in said
    assert not [line for line in said if line.startswith("stable-diffusion.cpp:")]


def test_the_next_job_keeps_the_model_loaded_without_the_budget(media_env, tmp_path):
    runner, s, _backend = media_env
    for name in ("a.png", "b.png"):
        ok, msg = image_native.generate(s, "p", tmp_path / name, write_sidecar=False,
                                        width=64, height=64)
        assert ok, msg
    assert len(runner.loads) == 2
    assert [c.get("max_vram") for _p, c in runner.generates] == ["0.25", None, None]


def test_every_image_of_a_batch_runs_after_the_retry(media_env, tmp_path):
    runner, s, _backend = media_env
    ok, msg = image_native.generate(s, "p", tmp_path / "a.png", write_sidecar=False,
                                    width=64, height=64, batch=3)
    assert ok, msg
    assert len(runner.loads) == 2
    assert [c.get("max_vram") for _p, c in runner.generates] == ["0.25", None, None, None]


def test_a_refusal_of_a_load_without_a_budget_is_reported_not_retried(media_env, tmp_path,
                                                                      monkeypatch):
    runner, s, backend = media_env
    backend["platform"] = "linux"
    monkeypatch.setattr(runner, "refuse_budgeted", False)

    def always(params, *, on_event=None, cancel_check=None, timeout=None):
        runner.generates.append((params, dict(runner.loaded_ctx)))
        raise SdBudgetRefused("stable-diffusion.cpp generation failed: diffusion model "
                              "compute failed")
    monkeypatch.setattr(runner, "generate_image", always)
    said = []
    out = tmp_path / "a.png"
    ok, msg = image_native.generate(s, "p", out, write_sidecar=False, width=64, height=64,
                                    on_progress=said.append)
    assert not out.exists()
    assert not ok
    assert "diffusion model compute failed" in msg
    assert len(runner.loads) == 1 and len(runner.generates) == 1
    assert sd_budget.UNBUDGETED_RETRY not in said


def test_a_refused_video_budget_reloads_without_it(tmp_path, monkeypatch):
    runner = _Runner(video=True)
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend="vulkan", path=tmp_path / "rt"))
    monkeypatch.setattr(sd_budget, "_platform", lambda: "win32")
    monkeypatch.setattr(discover, "list_gpus",
                        lambda **kw: ([_gpu(int(0.6 * GIB))], discover.GPU_PROBE_OK))
    files = {}
    for k in ("dit", "t5", "vae"):
        files[k] = tmp_path / f"{k}.gguf"
        files[k].write_bytes(b"w")
    s = {"backend": "native", "native": {"model": str(files["dit"]), "t5xxl": str(files["t5"]),
                                         "vae": str(files["vae"])}}
    from localm.media import backend_choice, comfy_client
    monkeypatch.delenv("FLUX_API_URL", raising=False)
    monkeypatch.setattr(backend_choice, "managed_comfy_active", lambda cfg=None: False)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda api_url=None: False)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda url, timeout=3.0: False)
    monkeypatch.setattr(video_native, "_pyav_problem", lambda: None)
    said = []
    out = tmp_path / "v.mp4"
    video_native.generate(s, "p", out, write_sidecar=False, seconds=0.1, fps=8,
                          width=64, height=64, on_progress=said.append)
    assert [c.get("max_vram") for _p, c in runner.generates] == ["0.25", None]
    (_k1, ctx1), (_k2, ctx2) = runner.loads
    assert ctx1["max_vram"] == "0.25" and "max_vram" not in ctx2
    assert sd_budget.UNBUDGETED_RETRY in said


# --------------------------------------------------------------------------- #
#  job log lines                                                              #
# --------------------------------------------------------------------------- #

def _relayed(lines, retry):
    said = []
    relay = RecoveredWarnings(said.append)
    for _level, text in lines:
        relay.line(text.split(" --- ")[0])
    if retry:
        relay.budget_retry()
    relay.flush()
    return said


def test_a_retried_refusal_leaves_no_raw_lines():
    assert _relayed(REFUSED_LINES, retry=True) == []


def test_a_refusal_that_is_not_retried_shows_every_line_in_order():
    said = _relayed(REFUSED_LINES, retry=False)
    assert said == [f"stable-diffusion.cpp: {t.split(' --- ')[0]}" for _l, t in REFUSED_LINES]


def test_a_failed_batched_pass_is_still_shown():
    said = _relayed([(b.SD_LOG_ERROR, "batched diffusion compute failed: ggml_status_failed "
                                      "--- execution_engine.cpp:510")], retry=False)
    assert said == ["stable-diffusion.cpp: batched diffusion compute failed: ggml_status_failed"]


def _progress(phase, step, steps, secs=0.0):
    return ("progress", {"phase": phase, "step": step, "steps": steps, "secs": secs})


STREAMED_JOB = ([_progress("loading", 0, 3), _progress("loading", 3, 3)]
                + [e for n in (1, 2) for e in (_progress("sampling", n, 2, 5.0),
                                              _progress("loading", 0, 4),
                                              _progress("loading", 4, 4))]
                + [_progress("decoding", 0, 1), _progress("decoding", 1, 1)])


@pytest.mark.parametrize("module", [image_native, video_native], ids=["image", "video"])
def test_weights_streamed_in_per_step_add_no_load_lines(module):
    said = []
    relay = module._event_relay(said.append)
    for event in STREAMED_JOB:
        relay(event)
    loads = [i for i, line in enumerate(said) if line.startswith("Loading weights")]
    steps = [i for i, line in enumerate(said) if line.startswith("Step ")]
    assert len(steps) == 2
    assert loads and all(i < steps[0] for i in loads)
    assert any(line.startswith("Decoding") for line in said[steps[-1]:])


def test_a_cancel_after_the_refusal_loads_nothing_more(media_env, tmp_path):
    runner, s, _backend = media_env
    refused = []
    orig = runner._refuse

    def refuse_then_note(params, on_event):
        try:
            orig(params, on_event)
        except SdBudgetRefused:
            refused.append(True)
            raise
    runner._refuse = refuse_then_note
    ok, msg = image_native.generate(s, "p", tmp_path / "a.png", write_sidecar=False,
                                    width=64, height=64, cancel_check=lambda: bool(refused))
    assert not (tmp_path / "a.png").exists()
    assert not ok and msg == "Cancelled."
    assert len(runner.loads) == 1 and len(runner.generates) == 1


def test_a_refusal_reply_to_a_cancelled_request_is_a_cancel():
    from localm.media.sdcpp.runner import SdCancelled
    r = SdRunner()
    r._proc, r._resp_q, r._cancel = _Proc(), queue.Queue(), threading.Event()
    r._resp_q.put(("budget_refused", "generation failed: x"))
    with pytest.raises(SdCancelled):
        r._wait("generate_image", 5, cancel_check=lambda: True)


@pytest.mark.parametrize("module", [image_native, video_native], ids=["image", "video"])
def test_lines_held_before_the_refused_attempt_are_still_shown(module):
    said = []
    relay = module._event_relay(said.append)
    earlier = "vae decode compute failed"
    relay(("log", b.SD_LOG_ERROR, earlier))
    relay.begin_attempt()
    for level, text in REFUSED_LINES:
        relay(("log", level, text.split(" --- ")[0]))
    relay.budget_retry()
    relay.flush()
    assert said == [f"stable-diffusion.cpp: {earlier}"]


@pytest.mark.parametrize("module", [image_native, video_native], ids=["image", "video"])
def test_the_reload_after_a_refusal_shows_its_progress(module):
    said = []
    relay = module._event_relay(said.append)
    relay(_progress("sampling", 1, 4, 5.0))
    relay.budget_retry()
    relay(_progress("loading", 0, 3))
    assert said[-1] == "Loading weights..."
