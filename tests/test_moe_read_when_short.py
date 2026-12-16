"""A GPU load whose routed experts kept in system RAM do not fit the available
RAM reads them into plain memory (when the machine can still commit them)
instead of memory-mapping the model file. On Windows the worker keeps those
weights pinned only while the commit charge plus them stays under the commit
limit without page files less a 250 MB buffer, read after its runtime loaded."""
import ctypes
import logging
import sys
from unittest.mock import patch

import pytest

from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._sizing import (
    HOST_RAM_HEADROOM_BYTES, PIN_COMMIT_BUFFER_BYTES, MmapDecision, decide_use_mmap,
    pin_host_weights)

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
#  pin_host_weights: pin only under the commit limit without page files       #
# --------------------------------------------------------------------------- #

LIMIT = 32 * GiB


def test_weights_that_fit_under_the_limit_less_the_buffer_stay_pinned():
    charge = LIMIT - PIN_COMMIT_BUFFER_BYTES - 12 * GiB
    pin, line = pin_host_weights(12 * GiB, charge, LIMIT)
    assert pin is True and line.startswith("pinning: pinned (")


def test_one_byte_over_is_not_pinned():
    charge = LIMIT - PIN_COMMIT_BUFFER_BYTES - 12 * GiB + 1
    pin, line = pin_host_weights(12 * GiB, charge, LIMIT)
    assert pin is False and line.startswith("pinning: normal memory, not pinned (")


def test_a_charge_above_the_limit_pins_nothing():
    assert pin_host_weights(1, 40 * GiB, LIMIT)[0] is False


@pytest.mark.parametrize("host, charge, limit, named", [
    (None, 1, LIMIT, "the weights held in system RAM"),
    (GiB, None, LIMIT, "the commit charge"),
    (GiB, 1, None, "the commit limit without page files")])
def test_an_unknown_figure_gives_no_decision_and_names_it(host, charge, limit, named):
    pin, line = pin_host_weights(host, charge, limit)
    assert pin is None
    assert f"cannot read {named}" in line and "stay in normal memory" in line


def test_the_line_names_the_figures():
    line = pin_host_weights(12 * GiB, 25 * GiB, LIMIT)[1]
    assert "12.0 GB of weights held in system RAM" in line
    assert "commit charge 25.0 GB" in line
    assert "commit limit without page files 32.0 GB" in line and "250 MB buffer" in line


def test_the_buffer_is_250_mib():
    assert PIN_COMMIT_BUFFER_BYTES == 250 * 1024 ** 2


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
#  the backend asks the worker to check, on Windows, for read GPU loads        #
# --------------------------------------------------------------------------- #

READ = MmapDecision(False, "fits_commit", 12 * GiB, 32 * GiB, 12 * GiB)


def test_a_read_gpu_load_on_windows_sends_the_check_and_its_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    sent = _sent_params(tmp_path, READ)
    assert sent["pin_check"] is True and sent["pin_host_bytes"] == 12 * GiB
    assert "no_host" not in sent


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_elsewhere_a_read_load_keeps_the_runtime_default_pinning(tmp_path, monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    sent = _sent_params(tmp_path, READ)
    assert "pin_check" not in sent and "no_host" not in sent


@pytest.mark.parametrize("decision", [
    MmapDecision(None, "exceeds_ram", 12 * GiB, 32 * GiB, 9 * GiB),
    MmapDecision(None, "partial_offload", 12 * GiB, 32 * GiB, 9 * GiB),
    MmapDecision(True, "user_on"),
])
def test_a_mapped_load_sends_no_check(tmp_path, monkeypatch, decision):
    monkeypatch.setattr(sys, "platform", "win32")
    sent = _sent_params(tmp_path, decision)
    assert "pin_check" not in sent and "no_host" not in sent


def test_the_unpin_setting_overrides_the_check(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    sent = _sent_params(tmp_path, READ, unpin=True)
    assert sent["no_host"] is True and "pin_check" not in sent


def test_a_cpu_only_load_sends_no_check(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    sent = _sent_params(tmp_path, READ, gpu_layers=0)
    assert "pin_check" not in sent and "no_host" not in sent


def _sent_params(tmp_path, decision, unpin=None, gpu_layers=99):
    from localm.config import DEFAULT_CONFIG
    from localm.inference.backends.gguf import GgufBackend
    b = _backend(tmp_path)
    b.effective_gpu_layers = gpu_layers
    sent = {}
    cfg = dict(DEFAULT_CONFIG)
    if unpin is not None:
        cfg["gguf_unpin_host_weights"] = unpin

    def _spawn(self, params, **kwargs):
        sent.update(params)
        return {"n_layers": 48, "kv_bytes_per_token": 0, "supports_images": False}

    with patch("localm.discover.list_gpus", return_value=([], "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner.spawn_and_load", _spawn), \
         patch.object(GgufBackend, "_resolve_use_mmap", return_value=decision), \
         patch.object(GgufBackend, "_load_n_cpu_moe", return_value=10), \
         patch.object(GgufBackend, "_print_mmap_note", lambda self: None), \
         patch("localm.config.load_config", return_value=cfg):
        b._load_native()
    return sent


def test_the_worker_hands_the_check_to_llamacpp(tmp_path):
    from unittest.mock import MagicMock
    from tests.test_gguf_worker import _StubLlm, _worker
    w = _worker(str(tmp_path / "m.gguf"), n_cpu_moe=27, pin_check=True, pin_host_bytes=12 * GiB)
    fake = MagicMock()
    fake.LlamaCpp.return_value = _StubLlm()
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
        w.load()
    kwargs = fake.LlamaCpp.call_args[1]
    assert (kwargs["pin_check"], kwargs["pin_host_bytes"]) == (True, 12 * GiB)


def test_the_worker_hands_no_check_when_none_was_sent(tmp_path):
    from unittest.mock import MagicMock
    from tests.test_gguf_worker import _StubLlm, _worker
    w = _worker(str(tmp_path / "m.gguf"), n_cpu_moe=27)
    fake = MagicMock()
    fake.LlamaCpp.return_value = _StubLlm()
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
        w.load()
    assert "pin_check" not in fake.LlamaCpp.call_args[1]


# --------------------------------------------------------------------------- #
#  LlamaCpp decides after its runtime loaded, and writes it into the params    #
# --------------------------------------------------------------------------- #

def _params_with_reading(monkeypatch, reading, events=None, cls=None, **kw):
    """The params LlamaCpp hands llama_model_load_from_file for *kw* when the
    commit reading is *reading*; *events* collects "runtime loaded" and
    "commit read" in the order they happen."""
    from localm.inference.backends.llamacpp import _structs
    from localm.inference.backends.llamacpp import llama as llama_mod
    from tests.test_mmap_decision import _native_default
    events = [] if events is None else events
    seen = []

    def _read():
        events.append("commit read")
        return reading

    monkeypatch.setattr(_sizing, "commit_charge_reading", _read)
    monkeypatch.setattr(llama_mod.api, "llama_backend_init",
                        lambda: events.append("runtime loaded"))
    monkeypatch.setattr(llama_mod.api, "llama_model_default_params",
                        lambda: _native_default(cls or _structs.LlamaModelParamsV3))
    monkeypatch.setattr(llama_mod.api, "llama_model_load_from_file",
                        lambda path, params: seen.append(params))
    kw.setdefault("n_gpu_layers", 99)
    with patch("localm.discover.apply_main_gpu", lambda mp, **_k: None), \
         patch("localm.discover.apply_gpu_split", lambda mp, ratios_override=None: None):
        with pytest.raises(RuntimeError, match="Failed to load model"):
            llama_mod.LlamaCpp("m.gguf", n_ctx=64, verbose=False, **kw)
    (mp,) = seen
    return mp


def test_weights_that_fit_stay_pinned(monkeypatch):
    mp = _params_with_reading(monkeypatch, (5 * GiB, LIMIT), pin_check=True,
                              pin_host_bytes=12 * GiB)
    assert mp.no_host is False and mp.use_extra_bufts is True


@pytest.mark.parametrize("cls_name", ["LlamaModelParamsV1", "LlamaModelParamsV2",
                                      "LlamaModelParamsV3"])
def test_weights_that_do_not_fit_go_to_the_plain_cpu_buffer(monkeypatch, cls_name):
    from localm.inference.backends.llamacpp import _structs
    mp = _params_with_reading(monkeypatch, (25 * GiB, LIMIT), pin_check=True,
                              pin_host_bytes=12 * GiB, cls=getattr(_structs, cls_name))
    assert mp.no_host is True and mp.use_extra_bufts is False


def test_an_unreadable_commit_figure_loads_unpinned_with_a_warning(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="localm"):
        mp = _params_with_reading(monkeypatch, (None, None), pin_check=True,
                                  pin_host_bytes=12 * GiB)
    assert mp.no_host is True and mp.use_extra_bufts is False
    assert any(r.levelno == logging.WARNING and "pinning: cannot read the commit charge" in
               r.getMessage() for r in caplog.records)


def test_without_the_check_the_runtime_default_pinning_stays(monkeypatch):
    mp = _params_with_reading(monkeypatch, (58 * GiB, LIMIT))
    assert mp.no_host is False and mp.use_extra_bufts is True


def test_the_commit_charge_is_read_after_the_runtime_loaded(monkeypatch):
    events = []
    _params_with_reading(monkeypatch, (5 * GiB, LIMIT), events=events, pin_check=True,
                         pin_host_bytes=12 * GiB)
    assert events == ["runtime loaded", "commit read"]


def test_the_unpin_setting_skips_the_check(monkeypatch):
    events = []
    mp = _params_with_reading(monkeypatch, (5 * GiB, LIMIT), events=events, no_host=True,
                              pin_check=True, pin_host_bytes=12 * GiB)
    assert mp.no_host is True and "commit read" not in events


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
        total = 16 * GiB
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


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_the_sizing_module_reads_the_commit_room_through_sysstats(monkeypatch, platform):
    monkeypatch.setattr("localm.sysstats.commit_available", lambda: 7 * GiB)
    monkeypatch.setattr(_sizing.sys, "platform", platform)
    assert _sizing.commit_reading() == 7 * GiB


def test_on_macos_there_is_no_commit_room_so_a_short_load_stays_mapped(monkeypatch):
    monkeypatch.setattr("localm.sysstats.commit_available", lambda: 64 * GiB)
    monkeypatch.setattr(_sizing.sys, "platform", "darwin")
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
#  the commit limit without page files                                        #
# --------------------------------------------------------------------------- #

class _Status:
    def __init__(self, total_page_file, avail_page_file):
        self.ullTotalPageFile = total_page_file
        self.ullAvailPageFile = avail_page_file


def _pin_on(monkeypatch, page_files, charge, ram_limit=32 * GiB):
    """Whether a 12 GB host load stays pinned on a Windows machine whose commit
    limit without page files is *ram_limit*, with *page_files* bytes of page
    file and *charge* bytes committed, through ``sysstats.commit_charge``."""
    import localm.sysstats as ss
    total = ram_limit + page_files
    monkeypatch.setattr(ss.sys, "platform", "win32")
    monkeypatch.setattr(ss, "_windows_memory_status", lambda: _Status(total, total - charge))
    monkeypatch.setattr(ss, "_windows_page_file_bytes", lambda: page_files)
    got_charge, limit = ss.commit_charge()
    assert (got_charge, limit) == (charge, ram_limit)
    return pin_host_weights(12 * GiB, got_charge, limit)[0]


@pytest.mark.parametrize("charge", [5 * GiB, 19 * GiB, 20 * GiB, 25 * GiB, 31 * GiB])
def test_the_same_commit_charge_pins_the_same_with_or_without_a_page_file(monkeypatch, charge):
    assert _pin_on(monkeypatch, 32 * GiB, charge) == _pin_on(monkeypatch, 0, charge)


def test_the_buffer_is_the_only_margin_below_the_limit(monkeypatch):
    exact = 32 * GiB - PIN_COMMIT_BUFFER_BYTES - 12 * GiB
    assert _pin_on(monkeypatch, 32 * GiB, exact) is True
    assert _pin_on(monkeypatch, 32 * GiB, exact + 1) is False


def _entries(*sizes):
    """A SYSTEM_PAGEFILE_INFORMATION buffer with one entry per page count in
    *sizes*, chained by NextEntryOffset, and its length in bytes."""
    import localm.sysstats as ss
    entry = ss.page_file_information_type()
    step = ctypes.sizeof(entry) + 32
    buf = ctypes.create_string_buffer(max(1, step * len(sizes)))
    for i, pages in enumerate(sizes):
        e = entry.from_buffer(buf, i * step)
        e.NextEntryOffset = step if i + 1 < len(sizes) else 0
        e.TotalSize = pages
    return buf, step * len(sizes), entry


def test_no_page_file_reads_as_zero_bytes():
    import localm.sysstats as ss
    buf, length, entry = _entries()
    assert ss._page_file_pages(buf, length, entry) == 0


def test_every_page_file_is_summed():
    import localm.sysstats as ss
    buf, length, entry = _entries(1000, 234, 5)
    assert ss._page_file_pages(buf, length, entry) == 1239


def test_a_machine_without_a_page_file_reads_its_full_commit_limit(monkeypatch):
    import localm.sysstats as ss
    monkeypatch.setattr(ss.sys, "platform", "win32")
    monkeypatch.setattr(ss, "_windows_memory_status", lambda: _Status(32 * GiB, 20 * GiB))
    monkeypatch.setattr(ss, "_windows_page_file_bytes", lambda: 0)
    assert ss.commit_charge() == (12 * GiB, 32 * GiB)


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


def test_weights_beyond_the_room_without_a_page_file_but_within_the_real_room_are_read(
        tmp_path, monkeypatch):
    import localm.sysstats as ss
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ss, "_windows_memory_status", lambda: _Status(64 * GiB, 20 * GiB))
    monkeypatch.setattr(ss, "_windows_page_file_bytes", lambda: 32 * GiB)
    charge, limit = ss.commit_charge()
    assert limit - charge < 12 * GiB
    b = _backend(tmp_path)
    with patch.object(type(b), "_layers_reach_a_gpu", return_value=True), \
         patch.object(type(b), "_mmap_byte_counts", return_value=(12 * GiB, 12 * GiB, True)), \
         patch.object(type(b), "_ram_reading", return_value=(32 * GiB, 8 * GiB)):
        d = b._resolve_use_mmap(99, None)
    assert (d.use_mmap, d.reason, d.commit_available) == (False, "fits_commit", 20 * GiB)
    assert pin_host_weights(d.host_bytes, charge, limit)[0] is False
