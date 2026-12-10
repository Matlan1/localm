"""A GPU load whose routed experts kept in system RAM do not fit the available
RAM reads them into plain memory (when the machine can still commit them)
instead of memory-mapping the model file, and pins expert layers only when
they fit available RAM with the headroom."""
import ctypes
import sys
from unittest.mock import patch

import pytest

from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._sizing import (
    HOST_RAM_HEADROOM_BYTES, PIN_COMMIT_BUFFER_BYTES, MmapDecision, PinPlan, decide_use_mmap,
    describe_pin_plan,
    plan_pinning)

GiB = 1024 ** 3


# --------------------------------------------------------------------------- #
#  decide_use_mmap                                                             #
# --------------------------------------------------------------------------- #

def test_full_offload_short_of_ram_reads_when_the_commit_room_holds_it():
    d = decide_use_mmap("auto", True, 12 * GiB, 32 * GiB, 12 * GiB, None, 30 * GiB)
    assert (d.use_mmap, d.reason) == (False, "fits_commit")
    assert d.commit_available == 30 * GiB


def test_full_offload_beyond_the_commit_room_keeps_the_runtime_default():
    d = decide_use_mmap("auto", True, 12 * GiB, 32 * GiB, 12 * GiB, None,
                        12 * GiB + HOST_RAM_HEADROOM_BYTES - 1)
    assert (d.use_mmap, d.reason) == (None, "exceeds_ram")


def test_an_unknown_commit_room_keeps_the_runtime_default():
    d = decide_use_mmap("auto", True, 12 * GiB, 32 * GiB, 12 * GiB, None, None)
    assert (d.use_mmap, d.reason) == (None, "exceeds_ram")


def test_fitting_ram_still_reads_as_fits_ram():
    d = decide_use_mmap("auto", True, 12 * GiB, 32 * GiB, 14 * GiB, None, 40 * GiB)
    assert (d.use_mmap, d.reason) == (False, "fits_ram")


def test_a_partial_offload_is_not_moved_off_the_mapping_by_the_commit_room():
    d = decide_use_mmap("auto", False, 12 * GiB, 32 * GiB, 12 * GiB, None, 40 * GiB)
    assert d.use_mmap is None


@pytest.mark.parametrize("setting, expected", [("on", True), ("off", False)])
def test_a_forced_setting_is_kept(setting, expected):
    d = decide_use_mmap(setting, True, 12 * GiB, 32 * GiB, 12 * GiB, None, 40 * GiB)
    assert d.use_mmap is expected


# --------------------------------------------------------------------------- #
#  plan_pinning: pin only what the commit charge leaves under the limit        #
# --------------------------------------------------------------------------- #

LIMIT = 32 * GiB
EXPERTS = {layer: 1 * GiB for layer in range(10)}


def _room(charge):
    return LIMIT - PIN_COMMIT_BUFFER_BYTES - charge


def test_everything_fitting_the_room_keeps_the_runtime_default_pinning():
    charge = 10 * GiB
    plan = plan_pinning(_room(charge), EXPERTS, 10, charge, LIMIT)
    assert plan == PinPlan(None, _room(charge), _room(charge), charge, LIMIT)


def test_one_byte_over_the_room_pins_by_layer():
    charge = 10 * GiB
    host = _room(charge) + 1
    plan = plan_pinning(host, EXPERTS, 10, charge, LIMIT)
    assert plan.pinned_layers == 10
    assert plan.pinned_bytes == 10 * GiB


@pytest.mark.parametrize("room_gib, layers", [(0, 0), (1, 1), (3.5, 3), (9.99, 9)])
def test_expert_layers_are_pinned_in_order_while_they_fit(room_gib, layers):
    charge = LIMIT - PIN_COMMIT_BUFFER_BYTES - int(room_gib * GiB)
    plan = plan_pinning(12 * GiB, EXPERTS, 10, charge, LIMIT)
    assert plan.pinned_layers == layers
    assert plan.pinned_bytes == layers * GiB


def test_a_commit_charge_above_physical_ram_pins_nothing():
    plan = plan_pinning(12 * GiB, EXPERTS, 10, 58 * GiB, LIMIT)
    assert plan.pinned_layers == 0 and plan.pinned_bytes == 0


def test_only_the_layers_kept_in_ram_are_counted():
    charge = LIMIT - PIN_COMMIT_BUFFER_BYTES - 20 * GiB
    plan = plan_pinning(30 * GiB, EXPERTS, 4, charge, LIMIT)
    assert plan.pinned_layers == 4 and plan.pinned_bytes == 4 * GiB


def test_a_dense_model_that_does_not_fit_pins_nothing():
    charge = LIMIT - PIN_COMMIT_BUFFER_BYTES - 1 * GiB
    plan = plan_pinning(2 * GiB, {}, 0, charge, LIMIT)
    assert plan.pinned_layers == 0 and plan.pinned_bytes == 0


@pytest.mark.parametrize("host, charge, limit", [(None, 1, LIMIT), (GiB, None, LIMIT),
                                                (GiB, 1, None)])
def test_an_unknown_figure_gives_no_plan(host, charge, phys):
    assert plan_pinning(host, EXPERTS, 10, charge, phys) is None


def test_the_plan_line_names_the_figures():
    line = describe_pin_plan(PinPlan(3, 12 * GiB, 3 * GiB, 25 * GiB, LIMIT))
    assert "3.0 GB pinned" in line and "3 layers" in line and "9.0 GB" in line
    assert "commit charge 25.0 GB" in line and "commit limit without page files 32.0 GB" in line
    assert "250 MB buffer" in line
    assert "all 12.0 GB" in describe_pin_plan(PinPlan(None, 12 * GiB, 12 * GiB, 5 * GiB, LIMIT))


# --------------------------------------------------------------------------- #
#  the backend's decision reads the commit room                                #
# --------------------------------------------------------------------------- #

def _backend(tmp_path):
    from localm.inference.backends.gguf import GgufBackend
    model = tmp_path / "model.gguf"
    model.write_bytes(b"\0" * 4096)
    return GgufBackend(str(model), n_gpu_layers=99, n_ctx=512, use_mmap="auto")


def test_resolve_use_mmap_reads_the_commit_room(tmp_path):
    b = _backend(tmp_path)
    with patch.object(type(b), "_layers_reach_a_gpu", return_value=True), \
         patch.object(type(b), "_mmap_byte_counts", return_value=(12 * GiB, 12 * GiB, True)), \
         patch.object(type(b), "_ram_reading", return_value=(32 * GiB, 12 * GiB)), \
         patch.object(type(b), "_commit_reading", return_value=30 * GiB) as commit:
        d = b._resolve_use_mmap(99, None)
    assert commit.call_count == 1
    assert (d.use_mmap, d.reason) == (False, "fits_commit")


def test_predict_placement_does_not_report_disk_reads_for_a_read_load(tmp_path):
    b = _backend(tmp_path)
    budget = type("B", (), {"layers": 99, "moe_cpu_layers": 27})()
    with patch.object(type(b), "_gpu_split_configured", return_value=False), \
         patch.object(type(b), "_model_bytes", return_value=25 * GiB), \
         patch.object(type(b), "_auto_gpu_layers_budget", return_value=budget), \
         patch.object(type(b), "configured_gpu_layers", return_value=None), \
         patch.object(type(b), "_mmap_byte_counts", return_value=(12 * GiB, 12 * GiB, True)), \
         patch.object(type(b), "_commit_reading", return_value=30 * GiB):
        p = b.predict_placement(free_vram=14 * GiB, total_vram=16 * GiB,
                                ram_available=12 * GiB, ram_total=32 * GiB)
    assert p["mmap"] == "fits_commit"
    assert p["reads_from_disk"] is False


# --------------------------------------------------------------------------- #
#  every load, reloads and expert moves included, sends the rule to the worker  #
# --------------------------------------------------------------------------- #

READ = MmapDecision(False, "fits_commit", 12 * GiB, 32 * GiB, 12 * GiB)


@pytest.mark.parametrize("charge, n_cpu_moe, expected", [
    (5 * GiB, 10, None),
    (LIMIT - PIN_COMMIT_BUFFER_BYTES - 3 * GiB, 10, 3),
    (58 * GiB, 10, 0),
    (58 * GiB, 0, 0),
])
def test_a_read_load_sends_the_plan_to_the_worker(tmp_path, charge, n_cpu_moe, expected):
    sent, info = _sent_params(tmp_path, READ, n_cpu_moe, charge=charge)
    assert sent.get("pin_expert_layers") == expected
    assert "no_host" not in sent
    assert any(line.startswith("pinning: ") for line in info)


@pytest.mark.parametrize("decision", [
    MmapDecision(None, "exceeds_ram", 12 * GiB, 32 * GiB, 9 * GiB),
    MmapDecision(None, "partial_offload", 12 * GiB, 32 * GiB, 9 * GiB),
    MmapDecision(True, "user_on"),
])
def test_a_mapped_load_gets_no_plan(tmp_path, decision):
    sent, info = _sent_params(tmp_path, decision, 10, charge=58 * GiB)
    assert "pin_expert_layers" not in sent and "no_host" not in sent
    assert not any(line.startswith("pinning: ") for line in info)


def test_the_unpin_setting_overrides_the_plan(tmp_path):
    sent, info = _sent_params(tmp_path, READ, 10, charge=5 * GiB, unpin=True)
    assert sent["no_host"] is True and "pin_expert_layers" not in sent


def test_a_cpu_only_load_gets_no_plan(tmp_path):
    sent, info = _sent_params(tmp_path, READ, 0, charge=58 * GiB, gpu_layers=0)
    assert "pin_expert_layers" not in sent and "no_host" not in sent


def _sent_params(tmp_path, decision, n_cpu_moe, charge, unpin=None, gpu_layers=99):
    from localm.config import DEFAULT_CONFIG
    from localm.inference.backends.gguf import GgufBackend
    b = _backend(tmp_path)
    b.effective_gpu_layers = gpu_layers
    sent = {}
    info = []
    cfg = dict(DEFAULT_CONFIG)
    if unpin is not None:
        cfg["gguf_unpin_host_weights"] = unpin

    def _spawn(self, params, **kwargs):
        sent.update(params)
        return {"n_layers": 48, "kv_bytes_per_token": 0, "supports_images": False}

    with patch("localm.discover.list_gpus", return_value=([], "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner.spawn_and_load", _spawn), \
         patch.object(GgufBackend, "_resolve_use_mmap", return_value=decision), \
         patch.object(GgufBackend, "_load_n_cpu_moe", return_value=n_cpu_moe), \
         patch.object(GgufBackend, "_moe_expert_bytes_by_layer", return_value=EXPERTS), \
         patch.object(GgufBackend, "_commit_charge_reading", return_value=(charge, LIMIT)), \
         patch.object(GgufBackend, "_print_mmap_note", lambda self: None), \
         patch("localm.debuglog.logger.info", side_effect=lambda m, *a: info.append(m % a if a else m)), \
         patch("localm.config.load_config", return_value=cfg):
        b._load_native()
    return sent, info


@pytest.mark.parametrize("pinned", [0, 7])
def test_the_worker_hands_the_pinned_layer_count_to_llamacpp(tmp_path, pinned):
    from unittest.mock import MagicMock
    from tests.test_gguf_worker import _StubLlm, _worker
    w = _worker(str(tmp_path / "m.gguf"), n_cpu_moe=27, pin_expert_layers=pinned)
    fake = MagicMock()
    fake.LlamaCpp.return_value = _StubLlm()
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
        w.load()
    kwargs = fake.LlamaCpp.call_args[1]
    assert kwargs["pin_expert_layers"] == pinned
    assert kwargs["n_cpu_moe"] == 27


def test_the_worker_hands_no_pinned_layer_count_when_none_was_sent(tmp_path):
    from unittest.mock import MagicMock
    from tests.test_gguf_worker import _StubLlm, _worker
    w = _worker(str(tmp_path / "m.gguf"), n_cpu_moe=27)
    fake = MagicMock()
    fake.LlamaCpp.return_value = _StubLlm()
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
        w.load()
    assert "pin_expert_layers" not in fake.LlamaCpp.call_args[1]


# --------------------------------------------------------------------------- #
#  the override array                                                          #
# --------------------------------------------------------------------------- #

def _moe_gguf(tmp_path):
    from tests.test_moe_cpu_placement import T_STRING, T_UINT32, _gguf
    return _gguf(tmp_path / "moe.gguf", [
        ("general.architecture", T_STRING, "olmoe"),
        ("olmoe.expert_count", T_UINT32, 64),
    ])


def _overrides(mp, n):
    from localm.inference.backends.llamacpp._structs import LlamaModelTensorBuftOverride
    array = ctypes.cast(mp.tensor_buft_overrides, ctypes.POINTER(LlamaModelTensorBuftOverride))
    return [array[i].buft for i in range(n)], array[n].pattern


@pytest.mark.parametrize("pinned, expected", [
    (2, [0xF00D, 0xF00D, 0xBEEF, 0xBEEF]),
    (0, [0xBEEF] * 4),
    (9, [0xF00D] * 4),
    (None, [0xBEEF] * 4),
])
def test_the_first_pinned_layers_go_to_the_gpu_host_buffer(tmp_path, monkeypatch, pinned,
                                                           expected):
    from localm.inference.backends.llamacpp import llama as llama_mod
    from localm.inference.backends.llamacpp._structs import LlamaModelParamsV3 as LlamaModelParams
    monkeypatch.setattr("localm.inference.backends.llamacpp._loader.cpu_buffer_type",
                        lambda: 0xBEEF)
    asked = []
    monkeypatch.setattr("localm.inference.backends.llamacpp._loader.gpu_host_buffer_type",
                        lambda devices=None: asked.append(devices) or 0xF00D)
    mp = LlamaModelParams()
    mp.devices = 0x1234
    keep, skip = llama_mod._apply_cpu_moe(mp, 4, str(_moe_gguf(tmp_path)), pinned)
    assert asked in ([], [0x1234])
    assert keep is not None and skip is None
    bufts, end = _overrides(mp, 4)
    assert bufts == expected
    assert end is None


def test_without_a_gpu_host_buffer_every_layer_goes_to_plain_memory(tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp import llama as llama_mod
    from localm.inference.backends.llamacpp._structs import LlamaModelParamsV3 as LlamaModelParams
    monkeypatch.setattr("localm.inference.backends.llamacpp._loader.cpu_buffer_type",
                        lambda: 0xBEEF)
    monkeypatch.setattr("localm.inference.backends.llamacpp._loader.gpu_host_buffer_type",
                        lambda devices=None: None)
    mp = LlamaModelParams()
    with patch("localm.debuglog.logger.warning") as warn:
        llama_mod._apply_cpu_moe(mp, 3, str(_moe_gguf(tmp_path)), 3)
    assert _overrides(mp, 3)[0] == [0xBEEF] * 3
    assert warn.call_count == 1 and "plain memory" in warn.call_args[0][0]


class _FakeGgml:
    """ggml device accessors over *devices*: (type, host buffer type or 0)."""

    def __init__(self, devices):
        self.devices = devices

    def sym(self, _handles, name):
        def dev_count():
            return len(self.devices)

        def dev_get(i):
            return 0x100 + i

        def dev_type(dev):
            return self.devices[dev - 0x100][0]

        def host(dev):
            return self.devices[dev - 0x100][1]

        return {"ggml_backend_dev_count": dev_count, "ggml_backend_dev_get": dev_get,
                "ggml_backend_dev_type": dev_type,
                "ggml_backend_dev_host_buffer_type": host}.get(name)


@pytest.mark.parametrize("devices, expected", [
    ([(0, 0), (1, 0xA), (1, 0xB)], 0xA),
    ([(0, 0), (2, 0xC), (1, 0xA)], 0xA),
    ([(0, 0), (2, 0xC)], 0xC),
    ([(0, 0), (1, 0), (1, 0xB)], 0xB),
    ([(0, 0)], None),
])
def test_the_host_buffer_type_follows_llamacpps_default_device_list(monkeypatch, devices,
                                                                    expected):
    from localm.inference.backends.llamacpp import _loader
    fake = _FakeGgml(devices)
    monkeypatch.setattr(_loader, "load_lib", lambda: None)
    monkeypatch.setattr(_loader, "_ggml_dev_handles", lambda: [])
    monkeypatch.setattr(_loader, "_ggml_sym", fake.sym)
    assert _loader.gpu_host_buffer_type(None) == expected


def test_the_host_buffer_type_follows_the_loads_own_device_list(monkeypatch):
    from localm.inference.backends.llamacpp import _loader
    fake = _FakeGgml([(0, 0), (1, 0xA), (1, 0xB)])
    monkeypatch.setattr(_loader, "load_lib", lambda: None)
    monkeypatch.setattr(_loader, "_ggml_dev_handles", lambda: [])
    monkeypatch.setattr(_loader, "_ggml_sym", fake.sym)
    listed = (ctypes.c_void_p * 2)(0x102, None)
    assert _loader.gpu_host_buffer_type(ctypes.addressof(listed)) == 0xB


# --------------------------------------------------------------------------- #
#  the commit room reading                                                     #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(sys.platform != "win32", reason="GlobalMemoryStatusEx")
def test_commit_available_is_the_avail_page_file_field():
    from localm import sysstats
    status = sysstats._windows_memory_status()
    assert status is not None
    got = sysstats.commit_available()
    assert got is not None and got > 0
    assert abs(got - int(status.ullAvailPageFile)) < 4 * GiB


def test_commit_available_off_windows_is_available_ram_plus_free_swap(monkeypatch):
    from localm import sysstats
    monkeypatch.setattr(sysstats.sys, "platform", "linux")

    class _Vm:
        available = 5 * GiB

    class _Sw:
        free = 3 * GiB

    import psutil
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Vm())
    monkeypatch.setattr(psutil, "swap_memory", lambda: _Sw())
    assert sysstats.commit_available() == 8 * GiB


def test_commit_available_never_raises(monkeypatch):
    from localm import sysstats
    monkeypatch.setattr(sysstats.sys, "platform", "linux")
    import psutil

    def _boom():
        raise OSError("no")

    monkeypatch.setattr(psutil, "virtual_memory", _boom)
    assert sysstats.commit_available() is None


def test_the_sizing_module_reads_the_commit_room_through_sysstats_on_windows(monkeypatch):
    monkeypatch.setattr("localm.sysstats.commit_available", lambda: 7 * GiB)
    monkeypatch.setattr(_sizing.sys, "platform", "win32")
    assert _sizing.commit_reading() == 7 * GiB


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_elsewhere_there_is_no_commit_room_so_a_short_load_stays_mapped(monkeypatch, platform):
    monkeypatch.setattr("localm.sysstats.commit_available", lambda: 64 * GiB)
    monkeypatch.setattr(_sizing.sys, "platform", platform)
    assert _sizing.commit_reading() is None


# --------------------------------------------------------------------------- #
#  a load that still maps the file says so                                     #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("reason", ["exceeds_ram", "cpu_exceeds_ram"])
def test_a_mapped_load_beyond_the_commit_room_logs_that_the_desktop_may_stall(reason):
    from localm.inference.backends.gguf import GgufBackend
    d = MmapDecision(None, reason, 40 * GiB, 32 * GiB, 12 * GiB, None, 20 * GiB)
    with patch("localm.debuglog.logger.info") as info:
        line = GgufBackend._note_mapped_load_may_stall(d)
    assert "memory-mapped" in line and "desktop may stall" in line
    assert "40.0 GB" in line and "12.0 GB" in line and "20.0 GB" in line
    info.assert_called_once_with(line)


@pytest.mark.parametrize("decision", [
    MmapDecision(False, "fits_commit", 12 * GiB, 32 * GiB, 12 * GiB, None, 30 * GiB),
    MmapDecision(False, "fits_ram", 12 * GiB, 32 * GiB, 20 * GiB),
    MmapDecision(None, "exceeds_ram", 12 * GiB, 32 * GiB, 9 * GiB, None, None),
    MmapDecision(None, "partial_offload", 12 * GiB, 32 * GiB, 9 * GiB, None, 20 * GiB),
    MmapDecision(True, "user_on"),
])
def test_other_loads_log_no_stall_line(decision):
    from localm.inference.backends.gguf import GgufBackend
    with patch("localm.debuglog.logger.info") as info:
        assert GgufBackend._note_mapped_load_may_stall(decision) == ""
    info.assert_not_called()


# --------------------------------------------------------------------------- #
#  LlamaCpp: what reaches the expert overrides                                 #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("kwargs, pinned, no_host, extra_bufts", [
    ({"no_host": True}, 0, True, True),
    ({"pin_expert_layers": 5}, 5, True, False),
    ({"pin_expert_layers": 0}, 0, True, False),
    ({}, None, False, True),
])
def test_llamacpp_hands_the_override_its_pinned_layer_count(monkeypatch, kwargs, pinned,
                                                            no_host, extra_bufts):
    from localm.inference.backends.llamacpp import _structs
    from localm.inference.backends.llamacpp import llama as llama_mod
    from tests.test_mmap_decision import _load_params
    seen = []

    def _apply(mp, n_layers, model_path, pinned_layers=None):
        seen.append((n_layers, pinned_layers, mp.no_host, mp.use_extra_bufts))
        return None, None

    monkeypatch.setattr(llama_mod, "_apply_cpu_moe", _apply)
    _load_params(monkeypatch, _structs.LlamaModelParamsV3, n_gpu_layers=99, n_cpu_moe=7,
                 **kwargs)
    assert seen == [(7, pinned, no_host, extra_bufts)]


@pytest.mark.parametrize("cls_name", ["LlamaModelParamsV1", "LlamaModelParamsV2",
                                      "LlamaModelParamsV3"])
def test_a_dense_plan_that_pins_nothing_sets_no_host_and_clears_extra_buffers(monkeypatch,
                                                                              cls_name):
    from localm.inference.backends.llamacpp import _structs
    from tests.test_mmap_decision import _load_params
    mp = _load_params(monkeypatch, getattr(_structs, cls_name), n_gpu_layers=99,
                      pin_expert_layers=0)
    assert mp.no_host is True and mp.use_extra_bufts is False


# --------------------------------------------------------------------------- #
#  the commit limit without page files                                        #
# --------------------------------------------------------------------------- #

class _Status:
    def __init__(self, total_page_file, avail_page_file):
        self.ullTotalPageFile = total_page_file
        self.ullAvailPageFile = avail_page_file


def _plan_on(monkeypatch, page_files, charge, ram_limit=32 * GiB):
    """The pin plan for a 12 GB expert load on a Windows machine whose commit
    limit without page files is *ram_limit*, with *page_files* bytes of page
    file and *charge* bytes committed."""
    import localm.sysstats as ss
    total = ram_limit + page_files
    monkeypatch.setattr(ss.sys, "platform", "win32")
    monkeypatch.setattr(ss, "_windows_memory_status", lambda: _Status(total, total - charge))
    monkeypatch.setattr(ss, "_windows_page_file_bytes", lambda: page_files)
    got_charge, limit = ss.commit_charge()
    assert (got_charge, limit) == (charge, ram_limit)
    return plan_pinning(12 * GiB, {layer: GiB for layer in range(12)}, 12, got_charge, limit)


@pytest.mark.parametrize("charge", [5 * GiB, 19 * GiB, 25 * GiB, 31 * GiB])
def test_the_same_commit_charge_pins_the_same_with_or_without_a_page_file(monkeypatch, charge):
    with_page_file = _plan_on(monkeypatch, 32 * GiB, charge)
    without = _plan_on(monkeypatch, 0, charge)
    assert with_page_file == without


def test_the_buffer_is_the_only_margin_below_the_limit(monkeypatch):
    exact = 32 * GiB - PIN_COMMIT_BUFFER_BYTES - 12 * GiB
    assert _plan_on(monkeypatch, 32 * GiB, exact).pinned_layers is None
    assert _plan_on(monkeypatch, 32 * GiB, exact + 1).pinned_layers == 11


def test_an_unreadable_page_file_size_gives_no_reading(monkeypatch):
    import localm.sysstats as ss
    monkeypatch.setattr(ss.sys, "platform", "win32")
    monkeypatch.setattr(ss, "_windows_memory_status", lambda: _Status(64 * GiB, 30 * GiB))
    monkeypatch.setattr(ss, "_windows_page_file_bytes", lambda: None)
    assert ss.commit_charge() == (None, None)


@pytest.mark.skipif(sys.platform != "win32", reason="GlobalMemoryStatusEx")
def test_the_live_limit_is_the_commit_limit_less_the_page_files():
    import localm.sysstats as ss
    status = ss._windows_memory_status()
    page_files = ss._windows_page_file_bytes()
    charge, limit = ss.commit_charge()
    assert page_files is not None and page_files >= 0
    assert limit == int(status.ullTotalPageFile) - page_files
    assert 0 < limit <= int(status.ullTotalPhys)
    assert charge > 0
