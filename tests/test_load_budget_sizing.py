# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load is sized against the Windows video memory budget read now less the
margin learned for the model, and only once a margin was learned; the margin
is kept per model file and GPU in vram_margins.json, recalled at load, capped
at a quarter of the GPU's video memory, and learned from a worker that died
before a reply."""

import logging
import sys
from types import SimpleNamespace

import pytest

from localm import gpu_usage
from localm.inference import vram_margins
from localm.inference.backends.base import WorkerDiedError
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _sizing as sizing

GIB = 1024 ** 3
MIB = 1024 ** 2
_REAL_ADAPTER_BUDGET = gpu_usage.adapter_vram_budget


def _backend(tmp_path, **kw):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    kw.setdefault("n_gpu_layers", 99)
    return GgufBackend(str(f), n_ctx=4096, **kw)


def test_without_a_learned_margin_free_vram_is_left_as_master_sizes_it(tmp_path,
                                                                     monkeypatch):
    asked = []
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget",
                        lambda total=None: asked.append(total) or 15 * GIB)
    assert _backend(tmp_path)._free_within_budget(16 * GIB) == 16 * GIB
    assert asked == []


def test_free_vram_is_lowered_to_the_adapter_budget_less_a_learned_margin(tmp_path,
                                                                          monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    b = _backend(tmp_path, vram_margin=GIB)
    assert b._free_within_budget(16 * GIB) == 14 * GIB
    assert b._free_within_budget(10 * GIB) == 10 * GIB


def test_the_margin_starts_at_zero():
    assert sizing.VRAM_MARGIN_BYTES == 0


def test_sizing_reads_the_budget_now_not_a_lower_one_read_before(tmp_path, monkeypatch):
    budgets = iter([13 * GIB, 15 * GIB])
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: next(budgets))
    b = _backend(tmp_path, vram_margin=GIB)
    assert b._free_within_budget(16 * GIB) == 12 * GIB
    assert b._free_within_budget(16 * GIB) == 14 * GIB


def test_no_budget_known_leaves_free_vram(tmp_path):
    assert _backend(tmp_path, vram_margin=GIB)._free_within_budget(16 * GIB) == 16 * GIB


def test_the_auto_budget_sizes_against_the_lowered_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    b = _backend(tmp_path, vram_margin=GIB)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 1))
    monkeypatch.setattr(b, "_free_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    assert b._auto_gpu_layers_budget().free == 14 * GIB


def test_the_worker_report_carries_no_lowest_budget():
    from tests.test_gguf_worker import _worker
    w = _worker("m.gguf")
    w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=4096, _offload_kqv=True,
                             memory_pushed_out=0, pushed_out_reading=None)
    w.effective_gpu_layers = 0
    assert "vram_budget_low" not in w.live_context


def _reload_args(monkeypatch, backend):
    from localm.inference import engine as engine_mod
    seen = {}

    class _Built(Exception):
        pass

    def _create(path, **args):
        seen.update(args)
        raise _Built()
    monkeypatch.setattr(engine_mod, "create_backend", _create)
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.model_path = "m.gguf"
    e._backend_args = {"n_ctx": 4096}
    e._backend_fresh = False
    e._backend = backend
    with pytest.raises(_Built):
        e._load_locked()
    return seen


def test_a_reload_carries_the_margin_only_when_no_gpu_is_named_to_keep_it(monkeypatch):
    named = SimpleNamespace(vram_margin=GIB, _vram_gpu_name="Card")
    assert "vram_margin" not in _reload_args(monkeypatch, named)
    unnamed = SimpleNamespace(vram_margin=GIB, _vram_gpu_name=None)
    assert _reload_args(monkeypatch, unnamed)["vram_margin"] == GIB


def _adapters(monkeypatch, *readings):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", _REAL_ADAPTER_BUDGET)
    monkeypatch.setattr(gpu_usage.sys, "platform", "win32")
    monkeypatch.setattr(gpu_usage, "_dxgi_adapters", lambda group: list(readings))


def test_one_adapter_gives_its_budget(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget() == 15 * GIB
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_beside_an_integrated_gpu_the_adapter_matching_the_device_is_taken(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2, "iGPU"), (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_several_adapters_without_the_device_total_give_none(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2, "iGPU"), (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget() is None


def test_two_matching_cards_give_the_lower_budget(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"), (14 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 14 * GIB


def test_no_adapter_matching_the_device_gives_none(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget(8 * GIB) is None


def test_the_auto_budget_passes_the_device_total(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget",
                        lambda total=None: asked.append(total) or None)
    b = _backend(tmp_path, vram_margin=GIB)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 1))
    monkeypatch.setattr(b, "_free_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    b._auto_gpu_layers_budget()
    assert asked == [16 * GIB]


def _partial(b, held):
    from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
    b._sizing_margin_held = held
    b._vram_holder_hint = lambda: "another program uses VRAM."
    return b._auto_gpu_layers_cause(_AutoLayerBudget(30, int(13.5 * GIB), 16 * GIB,
                                                     13 * GIB, 1 * GIB, 0, 1))[0]


def test_a_partial_offload_a_learned_margin_caused_names_the_margin(tmp_path):
    cause = _partial(_backend(tmp_path, vram_margin=int(1.5 * GIB)), int(1.5 * GIB))
    assert "keeps 1.5 GB free below the Windows video memory budget" in cause
    assert "vram_margins.json" in cause and "resets it" in cause
    assert "another program" not in cause


def test_without_the_margin_the_cause_is_other_programs_as_before(tmp_path):
    cause = _partial(_backend(tmp_path), 0)
    assert "another program" in cause and "budget" not in cause


def test_the_lowering_is_logged_at_info(tmp_path, monkeypatch, caplog):
    import logging
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    with caplog.at_level(logging.INFO, logger="localm"):
        _backend(tmp_path, vram_margin=int(1.5 * GIB))._free_within_budget(16 * GIB)
    assert [r for r in caplog.records
            if r.levelno == logging.INFO and "keeps 1.50 GB free below" in r.getMessage()]


def _gpu(monkeypatch, tmp_path, name="Card A", total=16 * GIB):
    monkeypatch.setattr(vram_margins, "margins_path", lambda: tmp_path / "vram_margins.json")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_usage, "adapter_name", lambda total=None: name)
    monkeypatch.setattr(GgufBackend, "_total_vram_bytes", lambda self: total)


def test_a_learned_margin_is_kept_and_recalled_per_model_file_and_gpu(tmp_path, monkeypatch):
    _gpu(monkeypatch, tmp_path)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    assert b.vram_margin is None
    b._keep_vram_margin({"vram_margin": 2 * GIB})
    fresh = _backend(tmp_path)
    fresh._recall_vram_margin()
    assert fresh.vram_margin == 2 * GIB
    monkeypatch.setattr(gpu_usage, "adapter_name", lambda total=None: "Card B")
    other_gpu = _backend(tmp_path)
    other_gpu._recall_vram_margin()
    assert other_gpu.vram_margin is None


def test_a_recall_is_logged_at_info_with_the_file_and_how_to_reset(tmp_path, monkeypatch,
                                                                   caplog):
    _gpu(monkeypatch, tmp_path)
    first = _backend(tmp_path)
    first._recall_vram_margin()
    first._keep_vram_margin({"vram_margin": 2 * GIB})
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="localm"):
        _backend(tmp_path)._recall_vram_margin()
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO
             and r.getMessage().startswith("gguf: keeping")
             and "learned from a push-out" in r.getMessage()]
    assert lines and str(tmp_path / "vram_margins.json") in lines[0]
    assert "delete that file to reset" in lines[0]


def test_deleting_the_file_resets_a_loaded_backends_margin_at_its_next_load(tmp_path,
                                                                            monkeypatch):
    _gpu(monkeypatch, tmp_path)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    b._keep_vram_margin({"vram_margin": 2 * GIB})
    (tmp_path / "vram_margins.json").unlink()
    b._recall_vram_margin()
    assert b.vram_margin is None


def test_the_load_recalls_the_margin_before_it_sizes_the_layers(tmp_path, monkeypatch):
    b = _backend(tmp_path)
    order = []

    class _Stop(Exception):
        pass
    monkeypatch.setattr(GgufBackend, "_recall_vram_margin",
                        lambda self: order.append("recall"))

    def _layers(self):
        order.append("layers")
        raise _Stop()
    monkeypatch.setattr(GgufBackend, "_effective_gpu_layers", _layers)
    monkeypatch.setattr(GgufBackend, "_check_adapters", lambda self: None)
    monkeypatch.setattr(GgufBackend, "_set_parallel_copies", lambda self, n: None)
    import localm.model_manager as mm
    monkeypatch.setattr(mm, "gguf_is_mmproj", lambda p: False)
    monkeypatch.setattr(mm, "gguf_adapter_chat_refusal", lambda p: None)
    monkeypatch.setattr(mm, "gguf_pretokenizer", lambda p: None)
    with pytest.raises(_Stop):
        b.load()
    assert order == ["recall", "layers"]


@pytest.mark.parametrize("platform,layers", [("win32", 0), ("linux", 99)])
def test_a_cpu_only_or_non_windows_load_reads_no_total_vram(tmp_path, monkeypatch,
                                                            platform, layers):
    monkeypatch.setattr(sys, "platform", platform)
    probed = []
    monkeypatch.setattr(GgufBackend, "_total_vram_bytes",
                        lambda self: probed.append(1) or 16 * GIB)
    b = _backend(tmp_path, n_gpu_layers=layers, vram_margin=GIB)
    b._recall_vram_margin()
    assert probed == [] and b.vram_margin == GIB


def test_a_recalled_margin_is_capped_at_a_quarter_of_the_gpu_with_a_warning(tmp_path,
                                                                             monkeypatch,
                                                                             caplog):
    _gpu(monkeypatch, tmp_path, total=16 * GIB)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    vram_margins.remember(str(model), "Card A", 6 * GIB)
    b = _backend(tmp_path)
    with caplog.at_level(logging.INFO, logger="localm"):
        b._recall_vram_margin()
    assert b.vram_margin == 4 * GIB
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "capped at 4.00 GB" in r.getMessage()]


def test_a_learned_margin_is_capped_at_a_quarter_of_the_gpu(tmp_path, monkeypatch):
    _gpu(monkeypatch, tmp_path, total=16 * GIB)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    b._keep_vram_margin({"vram_margin": 9 * GIB})
    assert b.vram_margin == 4 * GIB
    assert vram_margins.recall(b.model_path, "Card A") == 4 * GIB


def test_the_worker_caps_what_it_learns(caplog):
    from tests.test_gguf_worker import _worker
    w = _worker("m.gguf", vram_margin_cap=4 * GIB)
    w._llm = SimpleNamespace(pushed_out_events=1, pushed_out_last=9 * GIB)
    w._last_vram_fit = None
    with caplog.at_level(logging.INFO, logger="localm"):
        assert w._vram_margin() == 4 * GIB
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "capped at 4.00 GB" in r.getMessage()]


GROW = 4096 * 64 * 1024
NO_ROOM = 14 * GIB - GROW // 2


def _died(tmp_path, monkeypatch, before_reply, fault_text="", **live):
    """A backend whose worker died with *fault_text* in its trace after a
    report whose budget room (vram_usage NO_ROOM by default) is half a grow
    step."""
    _gpu(monkeypatch, tmp_path)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    b.effective_ctx_max = 32768
    b.live_context = {"n_ctx": 8192, "kv_in_vram": True, "vram_budget": 14 * GIB,
                      "vram_usage": NO_ROOM, "kv_per_token": 64 * 1024, "ctx_grow": 4096,
                      **live}

    class _Runner:
        last_done = None

        def chat_stream(self, **kw):
            raise WorkerDiedError("Native inference fault", before_reply=before_reply,
                                  exit_reason="3221225477 (0xC0000005)", fault_text=fault_text)
            yield ""

        def shutdown(self, grace=0):
            pass
    b._runner = _Runner()
    monkeypatch.setattr(b, "unload", lambda: setattr(b, "_runner", None))
    with pytest.raises(WorkerDiedError):
        list(b.chat_stream([{"role": "user", "content": "hi"}]))
    return b


def test_a_death_after_a_grow_that_did_not_fit_learns_and_keeps_the_margin(tmp_path,
                                                                            monkeypatch,
                                                                            caplog):
    b = _died(tmp_path, monkeypatch, before_reply=True)
    expected = sizing.VRAM_MARGIN_STEP_BYTES
    assert b.vram_margin == expected
    assert vram_margins.recall_entry(b.model_path, "Card A") == (
        expected, vram_margins.DEATH_AFTER_GROW)
    restarted = _backend(tmp_path)
    with caplog.at_level(logging.INFO, logger="localm"):
        restarted._recall_vram_margin()
    assert [r for r in caplog.records if r.levelno == logging.INFO
            and "learned from a worker death after a grow that did not fit" in r.getMessage()]
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 14 * GIB)
    assert restarted._free_within_budget(16 * GIB) == 14 * GIB - expected
    assert _backend(tmp_path)._free_within_budget(16 * GIB) == 16 * GIB


def test_a_death_with_a_gpu_memory_fault_learns_with_room_left(tmp_path, monkeypatch):
    b = _died(tmp_path, monkeypatch, True, fault_text="ggml: hipErrorOutOfMemory: out of memory",
              vram_usage=13 * GIB)
    expected = 14 * GIB - 13 * GIB - GROW + sizing.VRAM_MARGIN_STEP_BYTES
    assert b.vram_margin == expected
    assert vram_margins.recall_entry(b.model_path, "Card A") == (
        expected, vram_margins.DEATH_GPU_FAULT)


def test_a_death_unrelated_to_video_memory_learns_nothing_and_says_so(tmp_path, monkeypatch,
                                                                      caplog):
    with caplog.at_level(logging.INFO, logger="localm"):
        b = _died(tmp_path, monkeypatch, True, fault_text="Fatal Python error: Aborted",
                  vram_usage=13 * GIB)
    assert b.vram_margin is None
    assert vram_margins.recall(b.model_path, "Card A") is None
    assert [r for r in caplog.records if r.levelno == logging.INFO
            and "no sign of a video memory fault" in r.getMessage()
            and "0xC0000005" in r.getMessage()]


@pytest.mark.parametrize("before_reply,live", [
    (False, {}),
    (True, {"kv_in_vram": False}),
    (True, {"n_ctx": 32768}),
    (True, {"vram_budget": None}),
], ids=["mid-reply", "kv-in-ram", "window-at-its-ceiling", "no-budget-reading"])
def test_a_death_no_grow_could_cause_teaches_no_margin(tmp_path, monkeypatch, before_reply,
                                                       live):
    b = _died(tmp_path, monkeypatch, before_reply, **live)
    assert b.vram_margin is None
    assert vram_margins.recall(b.model_path, "Card A") is None


def test_a_death_whose_grow_passed_the_budget_learns_one_step(tmp_path, monkeypatch):
    b = _died(tmp_path, monkeypatch, True, vram_usage=14 * GIB)
    assert b.vram_margin == sizing.VRAM_MARGIN_STEP_BYTES


def test_a_margin_the_file_could_not_keep_is_carried_into_the_reload(tmp_path, monkeypatch):
    _gpu(monkeypatch, tmp_path)
    monkeypatch.setattr(vram_margins, "remember", lambda *a: False)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    b._keep_vram_margin({"vram_margin": 2 * GIB})
    assert b._vram_margin_saved is False
    args = _reload_args(monkeypatch, b)
    assert args["vram_margin"] == 2 * GIB
    reloaded = _backend(tmp_path, vram_margin=args["vram_margin"])
    reloaded._recall_vram_margin()
    assert reloaded.vram_margin == 2 * GIB


def test_a_kept_margin_is_not_carried_so_deleting_the_file_resets_it(tmp_path, monkeypatch):
    _gpu(monkeypatch, tmp_path)
    b = _backend(tmp_path)
    b._recall_vram_margin()
    b._keep_vram_margin({"vram_margin": 2 * GIB})
    assert b._vram_margin_saved is True
    assert "vram_margin" not in _reload_args(monkeypatch, b)


def test_a_crash_log_names_the_capped_margin(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="localm"):
        b = _died(tmp_path, monkeypatch, True, fault_text="DXGI_ERROR_DEVICE_REMOVED",
                  vram_usage=4 * GIB)
    assert b.vram_margin == 4 * GIB
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "keeping 4.00 GB free below the budget" in r.getMessage()]


def test_a_corrupt_file_is_kept_aside_with_a_warning_and_not_overwritten(tmp_path,
                                                                         monkeypatch,
                                                                         caplog):
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    bad = '{"Card|other.gguf|1": {"margin": 1},}'
    path.write_text(bad, encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="localm"):
        assert vram_margins.recall(str(model), "Card") is None
    aside = list(tmp_path.glob("vram_margins.json.corrupt-*"))
    assert len(aside) == 1 and aside[0].read_text(encoding="utf-8") == bad
    assert not path.exists()
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "not a valid margins file" in r.getMessage()]
    assert vram_margins.remember(str(model), "Card", GIB) is True
    assert vram_margins.recall(str(model), "Card") == GIB


@pytest.mark.parametrize("text", ["[1, 2]", '"x"', "[" * 200000 + "]" * 200000],
                         ids=["list", "string", "deep"])
def test_a_file_that_is_not_an_object_is_kept_aside(tmp_path, monkeypatch, text):
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    (tmp_path / "m.gguf").write_bytes(b"\0" * 4096)
    path.write_text(text, encoding="utf-8")
    assert vram_margins.recall(str(tmp_path / "m.gguf"), "Card") is None
    assert len(list(tmp_path.glob("vram_margins.json.corrupt-*"))) == 1


def test_an_unreadable_file_is_neither_applied_nor_overwritten(tmp_path, monkeypatch, caplog):
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    path.write_text("{}", encoding="utf-8")
    real = type(path).read_text

    def _locked(self, *a, **k):
        if self == path:
            raise PermissionError("in use")
        return real(self, *a, **k)
    monkeypatch.setattr(type(path), "read_text", _locked)
    with caplog.at_level(logging.INFO, logger="localm"):
        assert vram_margins.remember(str(model), "Card", GIB) is False
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "could not be read" in r.getMessage()]


@pytest.mark.parametrize("margin", [True, -5, "1", None])
def test_a_hand_edited_margin_that_is_not_a_positive_int_is_ignored(tmp_path, monkeypatch,
                                                                    margin):
    import json
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    key = vram_margins.margin_key(str(model), "Card")
    path.write_text(json.dumps({key: {"margin": margin}}), encoding="utf-8")
    assert vram_margins.recall(str(model), "Card") is None


def test_a_smaller_margin_does_not_replace_a_kept_one_and_deleting_the_file_resets(tmp_path,
                                                                                    monkeypatch):
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    assert vram_margins.remember(str(model), "Card", 2 * GIB) is True
    assert vram_margins.remember(str(model), "Card", GIB) is False
    assert vram_margins.recall(str(model), "Card") == 2 * GIB
    path.unlink()
    assert vram_margins.recall(str(model), "Card") is None


def test_no_gpu_name_keeps_nothing(tmp_path, monkeypatch):
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    assert vram_margins.remember(str(tmp_path / "m.gguf"), None, GIB) is False
    assert not path.exists()


def test_the_unnamed_gpu_latch_is_set_by_a_say_1():
    from localm.inference.backends import gguf
    assert gguf._no_adapter_said is False
    gguf._say_no_adapter_name(None)
    assert gguf._no_adapter_said is True


def test_the_unnamed_gpu_latch_starts_unsaid_in_the_next_test_2():
    from localm.inference.backends import gguf
    assert gguf._no_adapter_said is False


def test_an_unnamed_gpu_is_said_once_at_info(tmp_path, monkeypatch, caplog):
    from localm.inference.backends import gguf
    _gpu(monkeypatch, tmp_path, name=None)
    monkeypatch.setattr(gguf, "_no_adapter_said", False)
    with caplog.at_level(logging.INFO, logger="localm"):
        _backend(tmp_path)._recall_vram_margin()
        _backend(tmp_path)._recall_vram_margin()
    said = [r for r in caplog.records if r.levelno == logging.INFO
            and "could not be named" in r.getMessage()]
    assert len(said) == 1
    assert "16.0 GB" in said[0].getMessage() and "not kept across restarts" in said[0].getMessage()
