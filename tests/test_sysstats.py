# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm.sysstats._vram() - the GUI hardware-monitor's VRAM line.

Every VRAM-reading function here is multi/split-GPU aware, including this
status-bar widget."""

import os
import sys
import threading

import pytest
import time
import types
from collections import namedtuple
from unittest.mock import patch

from localm import sysstats
from localm.discover import FREE_SCOPE_DEVICE, GPU_PROBE_OK
from localm.sysstats import _clamped_field_deltas, _CpuMeter, _cpu_ram, _vram

_REAL_QUICK_VRAM = sysstats._quick_vram   # conftest stubs the module attribute per test


GB = 1024 ** 3

# Fabricated psutil.cpu_times() ntuples. The meter only reads sum(), .idle, and
# (where present) .iowait/.guest/.guest_nice, so these two shapes exercise a
# Windows box (idle only) and a Linux box (iowait + guest fields).
WinTimes = namedtuple("WinTimes", ["user", "system", "idle", "interrupt", "dpc"])
LinuxTimes = namedtuple(
    "LinuxTimes",
    ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal",
     "guest", "guest_nice"])


def _linux(user=0, nice=0, system=0, idle=0, iowait=0, irq=0, softirq=0,
           steal=0, guest=0, guest_nice=0):
    return LinuxTimes(user, nice, system, idle, iowait, irq, softirq, steal,
                      guest, guest_nice)


def _status_aware(value, status=GPU_PROBE_OK):
    """A faithful double of vram_info()/vram_capacity()'s real two-shape
    contract: the bare value by default, ``(value, status)`` when
    return_status=True - mirrors tests/test_vram_reading_honesty.py's
    _list_gpus_double. A plain return_value cannot express this."""
    def _inner(*args, return_status=False, **kwargs):
        return (value, status) if return_status else value
    return _inner


# --- VRAM capacity/used reading ------------------------------------------- #
# _vram() always returns immediately with the last completed reading (or {}
# before the first one lands); the actual discover.vram_capacity() call runs on
# its own single-flighted background thread, throttled to
# _VRAM_REFRESH_INTERVAL_S. Every test below that exercises a freshly-patched
# probe must WAIT for that background thread to land before reading the result,
# the same idiom the _gpu_util tests further down use.

def _reset_vram_cache(monkeypatch):
    monkeypatch.setattr(sysstats, "_vram_last", None)
    monkeypatch.setattr(sysstats, "_vram_last_at", None)
    monkeypatch.setattr(sysstats, "_vram_inflight", False)
    monkeypatch.setattr(sysstats, "_vram_ready", threading.Event())
    # Keeps _compute_vram()'s per-device native fallback a no-op for these
    # aggregate-only tests. See TestPerDeviceVramAnyBackend below for the tests
    # that exercise that fallback deliberately, with their own fake data.
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: [])


# Seconds to wait for the background VRAM probe to land. Overridden by
# LOCALM_TEST_VRAM_POLL_DEADLINE; tests/test_gui.py imports it.
_VRAM_POLL_DEADLINE_ENV = "LOCALM_TEST_VRAM_POLL_DEADLINE"
try:
    VRAM_POLL_DEADLINE = max(0.5, float(os.environ.get(_VRAM_POLL_DEADLINE_ENV, "5")))
except ValueError:
    VRAM_POLL_DEADLINE = 5.0


def _wait_for_vram_cache(timeout=VRAM_POLL_DEADLINE):
    """Poll until the background probe has landed at least once (_vram_last
    moves off its None "never asked yet" sentinel)."""
    deadline = time.monotonic() + timeout
    while sysstats._vram_last is None and time.monotonic() < deadline:
        time.sleep(0.01)


def test_reports_single_gpu_when_no_split_configured(monkeypatch):
    _reset_vram_cache(monkeypatch)
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}
    with patch("localm.discover.vram_info", side_effect=_status_aware(info)):
        assert _vram() == {}, "probe just started in the background, nothing cached yet"
        _wait_for_vram_cache()
        out = _vram()
    assert out == {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}


def test_reports_combined_capacity_with_a_configured_split(monkeypatch):
    """With a configured 2-GPU split, the status bar must
    show the COMBINED total/used, not just the single main GPU's - it now
    goes through discover.vram_capacity(), not vram_info() directly."""
    _reset_vram_cache(monkeypatch)
    from localm.config import load_config as real_load_config
    base_cfg = real_load_config()
    gpus = [
        {"index": 0, "name": "A", "total": 16 * GB, "free": 4 * GB,
         "free_scope": FREE_SCOPE_DEVICE},
        {"index": 1, "name": "B", "total": 8 * GB, "free": 8 * GB,
         "free_scope": FREE_SCOPE_DEVICE},
    ]
    with patch("localm.discover.list_gpus", side_effect=_status_aware(gpus)), \
         patch("localm.config.load_config",
               return_value={**base_cfg, "gpu_split_indices": [0, 1]}):
        assert _vram() == {}
        _wait_for_vram_cache()
        out = _vram()
    assert out["vram"]["total"] == 24 * GB       # 16+8 combined, not 16 alone
    assert out["vram"]["used"] == 12 * GB        # (16-4)+(8-8) combined
    assert out["vram"]["percent"] == 50.0


def test_empty_when_unmeasurable(monkeypatch):
    _reset_vram_cache(monkeypatch)
    with patch("localm.discover.vram_info", side_effect=_status_aware({})):
        assert _vram() == {}
        _wait_for_vram_cache()
        assert _vram() == {}
    # A CONFIRMED empty reading ({}) must still be distinguishable, in the
    # cache itself, from "never asked yet" (None) - see _vram_probe.
    assert sysstats._vram_last == {}


def test_percent_omitted_when_free_unknown(monkeypatch):
    """The registry-fallback tier reports total only (no per-process free
    reading available), so 'used'/'percent' must be omitted, not fabricated
    as 0% used."""
    _reset_vram_cache(monkeypatch)
    with patch("localm.discover.vram_info",
               side_effect=_status_aware({"total": 16 * GB})):
        assert _vram() == {}
        _wait_for_vram_cache()
        out = _vram()
    assert out == {"vram": {"total": 16 * GB}}


def test_exception_from_discover_is_swallowed_not_raised(monkeypatch):
    """_vram() must never raise - a probe failure just omits the section
    (matches the module's own documented 'NEVER raises' contract). And the
    failure must NOT be cached as a CONFIRMED empty reading: _vram_last must
    stay None ("could not look"), never collapse to {} ("looked, found
    nothing") - see _vram_probe's docstring."""
    _reset_vram_cache(monkeypatch)
    with patch("localm.discover.vram_capacity", side_effect=RuntimeError("boom")):
        assert _vram() == {}
        deadline = time.monotonic() + 2
        while sysstats._vram_inflight and time.monotonic() < deadline:
            time.sleep(0.01)
    assert sysstats._vram_last is None, (
        "a failed probe attempt was cached as a confirmed-empty reading")


def test_vram_probe_never_blocks_the_polling_thread(monkeypatch):
    """A slow/wedged torch probe must never park the calling (poll) thread,
    and concurrent polls while one probe is in flight must not start a
    second vram_capacity() call (single-flight)."""
    _reset_vram_cache(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    calls = []
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}

    def _hanging_vram_capacity(*args, return_status=False, **kwargs):
        calls.append(1)
        entered.set()
        release.wait(5)   # simulate a slow/cold-init/wedged driver
        return (info, GPU_PROBE_OK) if return_status else info

    with patch("localm.discover.vram_capacity", side_effect=_hanging_vram_capacity):
        t0 = time.monotonic()
        first = _vram()
        elapsed = time.monotonic() - t0

        assert first == {}, "no reading has ever landed yet -> omitted, not fabricated"
        assert elapsed < 0.5, (
            f"_vram() blocked the calling thread for {elapsed:.2f}s on a "
            "hanging vram_capacity() call - the exact regression this fixes")
        assert entered.wait(2), "background probe never started"

        try:
            for _ in range(5):
                t0 = time.monotonic()
                out = _vram()
                assert time.monotonic() - t0 < 0.5
                assert out == {}
            assert len(calls) == 1, (
                f"expected exactly one in-flight probe, vram_capacity was "
                f"invoked {len(calls)} times - polls are stacking again")
        finally:
            release.set()

        _wait_for_vram_cache()
        assert _vram() == {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}


def test_vram_probe_invoked_once_across_n_stats_calls_within_cache_window(monkeypatch):
    """Across many stats calls inside one cache window, the expensive
    vram_capacity() probe must fire exactly ONCE. Asserted from OUTSIDE via a
    plain call-count list, never by raising inside the code under test:
    defensive code in this path catches broadly and would swallow an in-body
    assertion."""
    _reset_vram_cache(monkeypatch)
    calls = []
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}

    def _counting_vram_capacity(*args, return_status=False, **kwargs):
        calls.append(1)
        return (info, GPU_PROBE_OK) if return_status else info

    with patch("localm.discover.vram_capacity", side_effect=_counting_vram_capacity):
        _vram()
        _wait_for_vram_cache()
        expected = {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}
        for _ in range(10):
            assert _vram() == expected
    assert len(calls) == 1, (
        f"expected exactly one probe across 10 stats calls within the cache "
        f"window, vram_capacity was invoked {len(calls)} times - every stats "
        f"poll is spawning its own probe again")


def test_vram_probe_failure_does_not_overwrite_a_cached_good_reading(monkeypatch):
    """A probe failure must not be cached as a successful empty result. Once a
    good reading is cached, a LATER probe attempt that raises must leave the
    cache exactly as it was: "could not look" and "nothing there" need
    different handling."""
    _reset_vram_cache(monkeypatch)
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}
    with patch("localm.discover.vram_info", side_effect=_status_aware(info)):
        _vram()
        _wait_for_vram_cache()
    good = {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}
    assert sysstats._vram_last == good

    # Force the cache stale so the NEXT _vram() call starts a fresh probe,
    # and make THAT probe fail outright.
    monkeypatch.setattr(sysstats, "_vram_last_at", 0.0)
    monkeypatch.setattr(sysstats, "_vram_full_at", None)
    with patch("localm.discover.vram_capacity", side_effect=RuntimeError("boom")):
        assert _vram() == good, "must keep serving the last-known-good reading"
        deadline = time.monotonic() + 2
        while sysstats._vram_inflight and time.monotonic() < deadline:
            time.sleep(0.01)

    assert sysstats._vram_last == good, (
        "a failed probe attempt overwrote a previously-good cached reading "
        "with an empty one")


def test_wait_first_blocks_until_the_probe_lands(monkeypatch):
    """A ONE-SHOT caller (wait_first=True, what the MCP system_stats tool
    passes) never gets a second poll to pick up a reading that lands later,
    so it must actually BLOCK for a real reading on a cold first call rather
    than getting the {} a repeating-poll caller (the GUI) correctly accepts."""
    _reset_vram_cache(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}

    def _slow_vram_capacity(*args, return_status=False, **kwargs):
        entered.set()
        release.wait(5)
        return (info, GPU_PROBE_OK) if return_status else info

    with patch("localm.discover.vram_capacity", side_effect=_slow_vram_capacity):
        result = {}
        caller_returned = threading.Event()

        def _call():
            result["out"] = _vram(wait_first=True)
            caller_returned.set()

        t = threading.Thread(target=_call, daemon=True)
        t.start()
        try:
            assert entered.wait(2), "background probe never started"
            assert not caller_returned.wait(0.3), (
                "_vram(wait_first=True) returned before the probe landed - "
                "it must block for a real reading, not report {} on a cold "
                "first call the way the non-waiting default does")
        finally:
            release.set()
        assert caller_returned.wait(5), "caller never returned after release"

    assert result["out"] == {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}


def test_wait_first_gives_up_at_the_probe_deadline_not_forever(monkeypatch):
    """A probe that never lands (a genuinely wedged driver) must not hang
    wait_first indefinitely - it gives up at the bounded probe deadline and
    reports the honest {}, same as every other omission in this module."""
    _reset_vram_cache(monkeypatch)
    monkeypatch.setattr("localm.discover._GPU_PROBE_DEADLINE", 0.1)
    release = threading.Event()

    def _hanging(*args, return_status=False, **kwargs):
        release.wait(5)
        return ({}, GPU_PROBE_OK) if return_status else {}

    try:
        with patch("localm.discover.vram_capacity", side_effect=_hanging):
            t0 = time.monotonic()
            out = _vram(wait_first=True)
            elapsed = time.monotonic() - t0
    finally:
        release.set()

    assert out == {}
    # BOTH bounds matter: a no-op that ignored wait_first and returned {}
    # instantly would also satisfy "elapsed < 2.0". The lower bound proves it
    # genuinely blocked close to the patched deadline (0.1s plus the 1.0s margin
    # _vram adds) before giving up.
    assert elapsed > 0.9, (
        f"wait_first returned after only {elapsed:.2f}s - it must actually "
        f"wait close to the probe deadline before giving up, not bail out "
        f"immediately (that would be indistinguishable from wait_first "
        f"being ignored entirely)")
    assert elapsed < 2.0, (
        f"wait_first blocked for {elapsed:.2f}s - it must give up at the "
        f"probe deadline (0.1s here, plus margin), not hang indefinitely "
        f"on a wedged driver")


def test_stale_probe_write_discarded_after_epoch_reset(monkeypatch):
    """A probe abandoned mid-flight (its caller moved on without waiting for
    it) must not be able to write its reading into a LATER caller's cache.

    This is the race that let tests/test_gui.py::TestStatsVramTrust
    intermittently read a real GPU's VRAM total instead of its mock: a probe
    started by an earlier, unmocked call can still be running when a later
    test resets the cache and starts its own mocked probe, and an unguarded
    write lets whichever probe finishes last win regardless of which one the
    later test actually asked for.

    Simulates the hazard directly rather than relying on real hardware
    timing: drive _vram_probe() on an explicit thread this test can JOIN (so
    the assertion runs only once the probe has genuinely finished, never on a
    timing guess), block it mid-flight, call _reset_vram_probe_cache() (what
    every test's autouse conftest fixture does) while it is still running,
    then release it and confirm its stale reading never lands."""
    _reset_vram_cache(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    stale_info = {"total": 999 * GB, "free": 1 * GB, "free_scope": FREE_SCOPE_DEVICE}

    def _slow_stale_probe(*args, return_status=False, **kwargs):
        entered.set()
        release.wait(5)
        return (stale_info, GPU_PROBE_OK) if return_status else stale_info

    my_epoch = sysstats._vram_probe_epoch
    with patch("localm.discover.vram_capacity", side_effect=_slow_stale_probe):
        t = threading.Thread(target=sysstats._vram_probe, args=(my_epoch,),
                             name="test-stale-vram-probe", daemon=True)
        t.start()
        try:
            assert entered.wait(2), "probe never started"
            sysstats._reset_vram_probe_cache()
        finally:
            release.set()
        t.join(5)
        assert not t.is_alive(), "stale probe thread never finished"

    assert sysstats._vram_last is None, (
        "a probe retired by _reset_vram_probe_cache still wrote its stale "
        "reading into the cache - the epoch guard did not fence it out")


def test_vram_never_raises_and_unlatches_when_thread_creation_fails(monkeypatch):
    """If the OS cannot spawn the probe thread at all (e.g. thread exhaustion),
    _vram() must still never raise AND must reset the in-flight guard so a
    later call can retry - otherwise a single failed spawn would wedge every
    future poll into believing a probe is permanently running. Mirrors
    _gpu_util's handling of the same failure below."""
    _reset_vram_cache(monkeypatch)

    def _broken_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _broken_start)

    result = _vram()   # must not raise

    assert result == {}
    assert sysstats._vram_inflight is False, (
        "a failed thread spawn left _vram_inflight stuck True - no later "
        "call could ever retry")


class _TorchTripwire(types.ModuleType):
    """Stands in for ``torch`` in ``sys.modules`` and records every non-dunder
    attribute read."""

    def __init__(self):
        super().__init__("torch")
        self.touched = []

    def __getattr__(self, name):
        if not name.startswith("__"):
            self.touched.append(name)
        raise AttributeError(name)


def test_an_empty_device_list_never_consults_torch(monkeypatch):
    """With every source mocked and no per-device entries, computing the reading
    reaches the scope tagging with an empty list and does not consult torch."""
    from localm import discover
    _reset_vram_cache(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    tripwire = _TorchTripwire()
    monkeypatch.setitem(sys.modules, "torch", tripwire)
    tagged = []
    real_tag = discover._apply_device_global_free
    monkeypatch.setattr(discover, "_apply_device_global_free",
                        lambda gpus: (tagged.append(list(gpus)), real_tag(gpus))[1])
    assert discover.last_known_gpus() == []
    info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}
    with patch("localm.discover.vram_info", side_effect=_status_aware(info)):
        out = sysstats._compute_vram()
    assert out == {"vram": {"total": 16 * GB, "used": 12 * GB, "percent": 75.0}}
    assert tagged == [[]]
    assert tripwire.touched == []


# --- CPU-utilisation meter ------------------------------------------------ #
# psutil.cpu_percent(interval=None) reports a fabricated first reading (0 on an
# idle box, up to 100 on a busy-starting one) because it has no prior sample.
# _CpuMeter keeps its OWN previous snapshot and derives the percent over a real
# window, reporting the first (baseline-less) reading as None so the caller omits
# the CPU field.

def test_first_reading_is_none_no_baseline():
    """The very first poll has no prior snapshot, so it must return None (caller
    omits CPU this once) - never a fabricated 0 or 100."""
    m = _CpuMeter()
    assert m.percent(WinTimes(0, 0, 0, 0, 0), now=1000.0) is None


def test_second_reading_is_the_real_percent_over_the_window():
    """With a baseline, the percent is busy_delta/total_delta over the interval:
    30 busy ticks out of 100 total -> 30%."""
    m = _CpuMeter()
    assert m.percent(WinTimes(0, 0, 0, 0, 0), now=1000.0) is None
    # busy = total - idle = 100 - 70 = 30; total_delta 100, busy_delta 30 -> 30%.
    assert m.percent(WinTimes(30, 0, 70, 0, 0), now=1001.0) == 30.0


def test_iowait_counts_as_idle_not_busy():
    """iowait is a wait, not work: it must be folded into idle (matches psutil),
    so user=40 with iowait=20 and idle=40 over a 100-tick window reads 40%."""
    m = _CpuMeter()
    assert m.percent(_linux(), now=0.0) is None
    assert m.percent(_linux(user=40, idle=40, iowait=20), now=1.0) == 40.0


def test_guest_time_is_not_double_counted():
    """On Linux guest time is already inside user/nice, so the total must subtract
    it (matches psutil._cpu_tot_time). user=50 (all guest) + idle=50: total folds
    to 100, busy 50 -> 50%, not the 33% a naive sum(150) would give."""
    m = _CpuMeter()
    assert m.percent(_linux(), now=0.0) is None
    assert m.percent(_linux(user=50, idle=50, guest=50), now=1.0) == 50.0


def test_window_shorter_than_min_interval_reuses_last_and_keeps_baseline():
    """A poll closer than _MIN_INTERVAL is too short a window to trust: it returns
    the last value AND does not advance the baseline, so the next real poll still
    measures from the older sample."""
    m = _CpuMeter()
    assert m.percent(WinTimes(0, 0, 0, 0, 0), now=101.0) is None      # baseline
    assert m.percent(WinTimes(30, 0, 70, 0, 0), now=102.0) == 30.0    # 1s window
    # 0.05s later: too soon -> reuse 30.0, do NOT record this snapshot as baseline.
    assert m.percent(WinTimes(90, 0, 110, 0, 0), now=102.05) == 30.0
    # Next real poll measures from the 102.0 baseline (busy 30 / total 100), not
    # the skipped 102.05 one: busy_delta 80 / total_delta 200 -> 40%.
    assert m.percent(WinTimes(110, 0, 190, 0, 0), now=103.0) == 40.0


def test_percent_clamped_to_100():
    """A busy_delta exceeding total_delta (should not happen physically, but guard
    it) clamps to 100 rather than exceeding it."""
    m = _CpuMeter()
    assert m.percent(WinTimes(0, 0, 100, 0, 0), now=0.0) is None
    # busy_delta 20 / total_delta 10 -> 200% -> clamped to 100.
    assert m.percent(WinTimes(20, 0, 90, 0, 0), now=1.0) == 100.0


def test_percent_never_negative():
    """A negative busy_delta (unphysical, but guard it) floors at 0, not below."""
    m = _CpuMeter()
    assert m.percent(WinTimes(50, 0, 50, 0, 0), now=0.0) is None
    assert m.percent(WinTimes(40, 0, 160, 0, 0), now=1.0) == 0.0


def test_regressing_field_is_clamped_not_left_to_corrupt_the_percent():
    """A field that goes BACKWARD between two samples (a documented Windows/Linux
    kernel-counter quirk, e.g. Windows `interrupt`)
    must be trimmed to a zero delta for that field alone, exactly like psutil's own
    _cpu_times_deltas - not left to pull down the aggregate total/busy computed by
    subtracting whole-snapshot sums. WinTimes = (user, system, idle, interrupt, dpc).
    interrupt regresses 50 -> 30 (delta -20) while every other field advances."""
    m = _CpuMeter()
    assert m.percent(WinTimes(100, 100, 1000, 50, 50), now=0.0) is None
    # Clamped per-field deltas: user +0, system +40, idle +60, interrupt clamped
    # to 0 (was -20), dpc +0 -> total_delta=100, busy_delta (total-idle)=40 ->
    # 40%.
    assert m.percent(WinTimes(100, 140, 1060, 30, 50), now=1.0) == 40.0


def test_clamped_field_deltas_matches_psutil_behavior_on_a_monotonic_sample():
    """Sanity check on the ordinary (non-regressing) case: every field simply
    advances, so the clamp is a no-op and the delta is the plain subtraction."""
    d = _clamped_field_deltas(WinTimes(10, 20, 30, 5, 5), WinTimes(15, 25, 45, 10, 5))
    assert d == WinTimes(5, 5, 15, 5, 0)


def test_zero_total_delta_reuses_last_not_divide_by_zero():
    """Identical cpu_times a full second later (no ticks advanced) must keep the
    last value, never divide by zero or fabricate a 0."""
    m = _CpuMeter()
    assert m.percent(WinTimes(0, 0, 0, 0, 0), now=0.0) is None
    assert m.percent(WinTimes(30, 0, 70, 0, 0), now=1.0) == 30.0
    assert m.percent(WinTimes(30, 0, 70, 0, 0), now=2.0) == 30.0   # no advance


class _StubMeter:
    """Feeds _cpu_ram a scripted sequence of meter readings (None then a number)
    so the wiring can be checked without a real psutil or a wall-clock delay."""
    def __init__(self, seq):
        self._seq, self._i = list(seq), 0

    def percent(self, times, now):
        v = self._seq[min(self._i, len(self._seq) - 1)]
        self._i += 1
        return v


def _fake_psutil():
    return types.SimpleNamespace(
        cpu_times=lambda: WinTimes(0, 0, 0, 0, 0),
        virtual_memory=lambda: types.SimpleNamespace(
            total=8 * GB, available=4 * GB, percent=50.0),
    )


def test_cpu_ram_omits_cpu_until_baseline_then_includes_it(monkeypatch):
    """_cpu_ram must drop the CPU field while the meter has no baseline (None) and
    include it once a real percent is available - RAM is unaffected throughout."""
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil())
    monkeypatch.setattr(sysstats, "_cpu_meter", _StubMeter([None, 42.0]))

    first = _cpu_ram()
    assert "cpu" not in first                       # no baseline -> omitted, not faked
    assert first["ram"]["percent"] == 50.0          # RAM still reported

    second = _cpu_ram()
    assert second["cpu"] == {"percent": 42.0}       # real reading now shown
    assert second["ram"]["percent"] == 50.0


def test_cpu_ram_returns_empty_without_psutil(monkeypatch):
    """No psutil (the [monitor] extra absent) -> the whole CPU/RAM section is
    simply absent, never an exception."""
    monkeypatch.setitem(sys.modules, "psutil", None)   # import psutil -> raises
    assert _cpu_ram() == {}


# --- GPU-utilisation probe ------------------------------------------------ #
# _gpu_util() always returns immediately with the last completed reading (or {}
# before the first one lands); the nvidia-smi subprocess runs on its own
# single-flighted background thread, matching the CPU%/VRAM "omit rather than
# fabricate" convention used elsewhere in this module.

def _reset_gpu_util_cache(monkeypatch):
    monkeypatch.setattr(sysstats, "_gpu_util_last", None)
    monkeypatch.setattr(sysstats, "_gpu_util_last_at", None)
    monkeypatch.setattr(sysstats, "_gpu_util_inflight", False)


def test_gpu_util_probe_never_blocks_the_polling_thread(monkeypatch):
    """A hanging/slow nvidia-smi must never park the calling (poll) thread,
    and concurrent polls while one probe is in flight must not spawn a second
    nvidia-smi (single-flight)."""
    _reset_gpu_util_cache(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    calls = []

    class _Proc:
        returncode = 0
        stdout = "42\n"

    def _hanging_run(*args, **kwargs):
        calls.append(1)
        entered.set()
        release.wait(5)   # simulate a slow/wedged nvidia-smi
        return _Proc()

    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.run", _hanging_run)

    t0 = time.monotonic()
    first = sysstats._gpu_util()
    elapsed = time.monotonic() - t0

    assert first == {}, "no reading has ever landed yet -> omitted, not fabricated"
    assert elapsed < 0.5, (
        f"_gpu_util() blocked the calling thread for {elapsed:.2f}s on a "
        "hanging nvidia-smi - the old per-poll inline subprocess.run regression")
    assert entered.wait(2), "background probe never started"

    try:
        # Further polls while the probe is still hanging must ALSO return
        # instantly, and must NOT start a second concurrent nvidia-smi.
        for _ in range(5):
            t0 = time.monotonic()
            out = sysstats._gpu_util()
            assert time.monotonic() - t0 < 0.5
            assert out == {}
        assert len(calls) == 1, (
            f"expected exactly one in-flight probe, subprocess.run was "
            f"invoked {len(calls)} times - polls are stacking again")
    finally:
        release.set()

    deadline = time.monotonic() + 2
    while sysstats._gpu_util_last is None and time.monotonic() < deadline:
        time.sleep(0.01)

    assert sysstats._gpu_util() == {"gpu": {"percent": 42.0}}


def test_gpu_util_reports_percent_once_probe_lands(monkeypatch):
    _reset_gpu_util_cache(monkeypatch)

    class _Proc:
        returncode = 0
        stdout = "17.5\n"

    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: _Proc())

    assert sysstats._gpu_util() == {}   # first call: probe just started, no reading yet

    deadline = time.monotonic() + 2
    while sysstats._gpu_util_last is None and time.monotonic() < deadline:
        time.sleep(0.01)

    assert sysstats._gpu_util() == {"gpu": {"percent": 17.5}}


def test_gpu_util_omits_field_when_nvidia_smi_absent(monkeypatch):
    """AMD/Intel box (no nvidia-smi): the field stays omitted, never a
    fabricated 0%, the missing binary never raises, and a FAILED attempt is
    throttled by the same refresh window as a successful one - otherwise a
    GPU-less box would spawn a new probe thread on every single poll
    forever, since a reading that never succeeds would never look 'fresh'."""
    _reset_gpu_util_cache(monkeypatch)
    calls = []

    def _missing(*args, **kwargs):
        calls.append(1)
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.run", _missing)

    assert sysstats._gpu_util() == {}
    deadline = time.monotonic() + 1
    while sysstats._gpu_util_inflight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(calls) == 1

    for _ in range(10):
        assert sysstats._gpu_util() == {}
    assert len(calls) == 1, (
        f"expected the failed attempt to be throttled by the refresh window, "
        f"subprocess.run was invoked {len(calls)} times")


def test_gpu_util_does_not_reprobe_within_the_refresh_window(monkeypatch):
    """A fresh-enough cached reading must be served without spawning another
    nvidia-smi call - otherwise every single poll would still shell out."""
    _reset_gpu_util_cache(monkeypatch)
    calls = []

    class _Proc:
        returncode = 0
        stdout = "5\n"

    def _run(*args, **kwargs):
        calls.append(1)
        return _Proc()

    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.run", _run)

    sysstats._gpu_util()
    deadline = time.monotonic() + 2
    while sysstats._gpu_util_last is None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(calls) == 1

    # Polling again immediately (well inside the refresh window) must reuse
    # the cached reading rather than shelling out again.
    for _ in range(10):
        assert sysstats._gpu_util() == {"gpu": {"percent": 5.0}}
    assert len(calls) == 1


def test_gpu_util_never_raises_and_unlatches_when_thread_creation_fails(monkeypatch):
    """If the OS cannot spawn the probe thread at all (e.g. thread exhaustion),
    _gpu_util() must still never raise (this module's own documented contract)
    AND must reset the in-flight guard so a later call can retry - otherwise a
    single failed spawn would wedge every future poll into believing a probe is
    permanently running. Mirrors discover.py's list_gpus() handling of the same
    failure."""
    _reset_gpu_util_cache(monkeypatch)

    def _broken_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _broken_start)

    result = sysstats._gpu_util()   # must not raise

    assert result == {}
    assert sysstats._gpu_util_inflight is False, (
        "a failed thread spawn left _gpu_util_inflight stuck True - no later "
        "call could ever retry")


class TestPerDeviceVram:
    """The per-card VRAM breakdown.

    On a multi-GPU board ``vram_capacity`` either sums a configured split (a
    full card and an empty one average into one number) or, with no split
    configured, falls back to the single main GPU and does not represent the
    other cards at all. Neither answers "how full is card 1".
    """

    _GIB = 1024 ** 3

    def _fake(self, free0, free1):
        return [
            {"index": 0, "name": "RTX 4090", "total": 24 * self._GIB, "free": free0,
             "free_scope": "device"},
            {"index": 1, "name": "RTX 3090", "total": 24 * self._GIB, "free": free1,
             "free_scope": "device"},
        ]

    def _compute(self, monkeypatch, devices, *, trusted=True):
        from localm import discover, sysstats
        monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: devices)
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 48 * self._GIB, "free": 26 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: trusted)
        return sysstats._compute_vram()["vram"]

    def test_each_card_reports_its_own_used_total(self, monkeypatch):
        v = self._compute(monkeypatch, self._fake(4 * self._GIB, 22 * self._GIB))
        assert [d["index"] for d in v["devices"]] == [0, 1]
        # The aggregate reads 22/48 (46%, comfortable) while card 0 is at 20/24
        # (83%, nearly full). Both are visible, not just the mean.
        assert v["used"] == 22 * self._GIB
        assert v["devices"][0]["used"] == 20 * self._GIB
        assert v["devices"][1]["used"] == 2 * self._GIB
        assert v["devices"][0]["percent"] > 80 > v["devices"][1]["percent"]

    def test_an_untrusted_reading_reports_total_only_per_card(self, monkeypatch):
        # Same contract the aggregate honours: a stale or process-scoped `free`
        # overstates what is available, so a per-card figure that cannot be
        # trusted is omitted rather than reported.
        v = self._compute(monkeypatch, self._fake(4 * self._GIB, 22 * self._GIB),
                          trusted=False)
        for d in v["devices"]:
            assert d["total"] == 24 * self._GIB
            assert "used" not in d and "percent" not in d

    def test_a_single_card_sends_no_breakdown(self, monkeypatch):
        # `devices` is only sent when it says something the aggregate does not,
        # so a one-card board keeps the payload it always had.
        one = [{"index": 0, "name": "RTX 4090", "total": 24 * self._GIB,
                "free": 4 * self._GIB, "free_scope": "device"}]
        assert "devices" not in self._compute(monkeypatch, one)

    def test_a_failing_probe_never_costs_the_aggregate(self, monkeypatch):
        # The enrichment failing is visible as a MISSING BREAKDOWN, never as a
        # missing readout and never as a silenced aggregate.
        def boom(*a, **k):
            raise RuntimeError("driver wedged")
        from localm import discover, sysstats
        monkeypatch.setattr(discover, "last_known_gpus", boom)
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 48 * self._GIB, "free": 26 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
        v = sysstats._compute_vram()["vram"]
        assert v["total"] == 48 * self._GIB and v["used"] == 22 * self._GIB
        assert "devices" not in v


class TestPerDeviceVramAnyBackend:
    """The per-card breakdown must not be NVIDIA/ROCm-only.

    ``list_gpus`` enumerates via torch.cuda or nvidia-smi and never the Vulkan
    loader, so on a vulkan build (how Intel Arc and many AMD boards run) it is
    structurally blind to the very devices the readout is about. The ggml
    runtime's own registry is the fallback.
    """

    _GIB = 1024 ** 3

    def test_falls_back_to_the_native_registry_when_torch_and_smi_see_nothing(
            self, monkeypatch):
        from localm import discover, sysstats
        from localm.inference.backends.llamacpp import _loader
        # The vulkan-build shape: the torch/nvidia-smi source is EMPTY, not wrong.
        monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: [])
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 32 * self._GIB, "free": 8 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
        monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: [
            {"index": 0, "name": "Vulkan0", "total": 16 * self._GIB, "free": 2 * self._GIB},
            {"index": 1, "name": "Vulkan1", "total": 16 * self._GIB, "free": 6 * self._GIB},
        ])
        # The registry tags no scope, so stand in for the correction pass rather
        # than touching real hardware.
        def _tag(gpus):
            for g in gpus:
                g["free_scope"] = "device"
        monkeypatch.setattr(discover, "_apply_device_global_free", _tag)
        v = sysstats._compute_vram()["vram"]
        assert [d["index"] for d in v["devices"]] == [0, 1]
        assert v["devices"][0]["used"] == 14 * self._GIB
        assert v["devices"][1]["used"] == 10 * self._GIB

    def test_the_torch_source_still_wins_when_it_has_devices(self, monkeypatch):
        # last_known_gpus costs nothing (vram_capacity just probed), so the
        # isolated registry read stays the fallback and does not displace a
        # working reading.
        from localm import discover, sysstats
        from localm.inference.backends.llamacpp import _loader
        monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: [
            {"index": 0, "name": "RTX 4090", "total": 24 * self._GIB,
             "free": 4 * self._GIB, "free_scope": "device"},
            {"index": 1, "name": "RTX 3090", "total": 24 * self._GIB,
             "free": 22 * self._GIB, "free_scope": "device"},
        ])
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 48 * self._GIB, "free": 26 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
        def boom():
            raise AssertionError("device inventory must not be consulted here")
        monkeypatch.setattr(_loader, "gpu_devices_isolated", boom)
        v = sysstats._compute_vram()["vram"]
        assert [d["name"] for d in v["devices"]] == ["RTX 4090", "RTX 3090"]

    def test_the_fallback_never_loads_the_native_runtime_in_process(
            self, monkeypatch):
        from unittest import mock
        from localm import discover, sysstats
        from localm.inference.backends.llamacpp import _loader
        monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: [])
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 32 * self._GIB, "free": 8 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
        isolated = mock.MagicMock(return_value=[
            {"index": 0, "name": "Vulkan0", "total": 16 * self._GIB, "free": 2 * self._GIB},
            {"index": 1, "name": "Vulkan1", "total": 16 * self._GIB, "free": 6 * self._GIB},
        ])
        in_process = mock.MagicMock(return_value=[])
        monkeypatch.setattr(_loader, "gpu_devices_isolated", isolated)
        monkeypatch.setattr(_loader, "native_device_inventory", in_process)
        monkeypatch.setattr(discover, "_apply_device_global_free", lambda gpus: None)
        v = sysstats._compute_vram()["vram"]
        in_process.assert_not_called()
        isolated.assert_called_once_with()
        assert [d["index"] for d in v["devices"]] == [0, 1]

    def test_an_unreadable_isolated_registry_leaves_the_aggregate_alone(
            self, monkeypatch):
        from localm import discover, sysstats
        from localm.inference.backends.llamacpp import _loader
        monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: [])
        monkeypatch.setattr(
            discover, "vram_capacity",
            lambda *a, **k: ({"total": 32 * self._GIB, "free": 8 * self._GIB}, None))
        monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
        monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: None)
        v = sysstats._compute_vram()["vram"]
        assert v["total"] == 32 * self._GIB and v["used"] == 24 * self._GIB
        assert "devices" not in v


def test_a_process_scoped_card_reports_total_only(monkeypatch):
    """On Windows + AMD the raw driver `free` counts only the CALLING process,
    so a probe holding no VRAM reports almost the whole card as available. A
    process-scoped card therefore reports total only, never a used figure.
    """
    GB = 1024 ** 3
    from localm import discover, sysstats
    monkeypatch.setattr(discover, "last_known_gpus", lambda *a, **k: [
        {"index": 0, "name": "RX 6900 XT", "total": 16 * GB, "free": 15 * GB,
         "free_scope": "process"},
        {"index": 1, "name": "RX 6900 XT", "total": 16 * GB, "free": 15 * GB,
         "free_scope": "device"},
    ])
    monkeypatch.setattr(discover, "vram_capacity",
                        lambda *a, **k: ({"total": 32 * GB, "free": 30 * GB}, None))
    monkeypatch.setattr(sysstats, "_vram_reading_trusted", lambda *a, **k: True)
    devs = sysstats._compute_vram()["vram"]["devices"]
    # Card 0's reading is known blind: total only, no fabricated used/percent.
    assert "used" not in devs[0] and "percent" not in devs[0]
    assert devs[0]["total"] == 16 * GB
    # Card 1's is device-global on the same board, so it still reports in full -
    # the gate is PER CARD, not all-or-nothing.
    assert devs[1]["used"] == 1 * GB


@pytest.fixture(autouse=True)
def _no_wddm_fallback(monkeypatch):
    """Keep the WDDM utilisation fallback OUT of every test that is about the
    nvidia-smi probe path.

    Those tests assert `_gpu_util() == {}` to mean "the nvidia reading has not
    landed, so nothing is fabricated". With a second source live, that empty
    dict would be a statement about the whole machine instead - on a Windows box
    with any GPU the fallback returns a real number.

    The tests that ARE about the fallback stub it back on explicitly.
    """
    from localm import gpu_usage
    monkeypatch.setattr(gpu_usage, "adapter_utilisation", lambda: {})
    # The AMD source is stubbed too: it answers from the card's own sensor with
    # no rate-counter warmup, so it returns a real percentage on the first call
    # and every nvidia-probe test would otherwise assert against live hardware.
    # Tests that ARE about the AMD path stub it back on.
    monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: None)


class TestVendorNeutralGpuUtilisation:
    """GPU load must not be an NVIDIA-only metric.

    Windows publishes GPU load for every vendor through the counters Task
    Manager itself reads, so an AMD or Intel board reports a real figure rather
    than an omitted field.
    """

    def test_falls_back_to_the_wddm_counter_when_nvidia_smi_has_nothing(
            self, monkeypatch):
        from localm import gpu_usage, sysstats
        monkeypatch.setattr(sysstats, "_gpu_util_last", None, raising=False)
        monkeypatch.setattr(sysstats, "_gpu_util_last_t", 0.0, raising=False)
        # Two adapters, as a real board reports: the busiest one is the compute card.
        monkeypatch.setattr(gpu_usage, "adapter_utilisation",
                            lambda: {"0x0_0xA": 7.1, "0x0_0xB": 0.0})
        assert sysstats._gpu_util() == {"gpu": {"percent": 7.1}}

    def test_omits_the_field_rather_than_fabricating_zero(self, monkeypatch):
        # adapter_utilisation returns {} on its first ever call: a rate counter
        # has nothing to rate against yet.
        from localm import gpu_usage, sysstats
        monkeypatch.setattr(sysstats, "_gpu_util_last", None, raising=False)
        monkeypatch.setattr(sysstats, "_gpu_util_last_t", 0.0, raising=False)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation", lambda: {})
        assert sysstats._gpu_util() == {}

    def test_a_broken_counter_never_breaks_the_readout(self, monkeypatch):
        from localm import gpu_usage, sysstats
        monkeypatch.setattr(sysstats, "_gpu_util_last", None, raising=False)
        monkeypatch.setattr(sysstats, "_gpu_util_last_t", 0.0, raising=False)
        def boom():
            raise OSError("PDH exploded")
        monkeypatch.setattr(gpu_usage, "adapter_utilisation", boom)
        assert sysstats._gpu_util() == {}


class TestAdapterUtilisationAggregation:
    def test_busiest_engine_not_the_sum_across_engines(self):
        """Summing engine types double-counts concurrent work and exceeds 100%.

        Task Manager reports the busiest engine, and so does this readout.
        """
        from localm.gpu_usage import _luid_of
        # The LUID pair identifies the ADAPTER; pid and engine index do not, which
        # is what lets a multi-card board be reported per card.
        a = _luid_of("pid_1234_luid_0x00000000_0x0000C3F1_phys_0_eng_0_engtype_3D")
        b = _luid_of("pid_9999_luid_0x00000000_0x0000C3F1_phys_0_eng_3_engtype_Copy")
        c = _luid_of("pid_1234_luid_0x00000000_0x0000D107_phys_0_eng_0_engtype_3D")
        assert a == b, "same adapter, different process and engine"
        assert a != c, "different adapter"
        assert _luid_of("no_luid_here") is None


from localm import gpu_usage as _gpu_usage_for_capture
from tests._comgr_watcher import watching_stopped_at_teardown


@pytest.fixture(autouse=True)
def _comgr_watcher_stopped(monkeypatch):
    yield from watching_stopped_at_teardown(monkeypatch)


# Captured at IMPORT time, before the autouse _no_wddm_fallback fixture can
# replace it, so the tests that exercise the real function are not shadowed by
# the stub.
_REAL_AMD_ACTIVITY = _gpu_usage_for_capture.amd_whole_gpu_activity


class TestAmdWholeGpuActivity:
    """The AMD readout must be WHOLE-GPU load, not whichever engine is busiest.

    The WDDM ``GPU Engine`` max-over-engine-types fold does not track the card:
    it can report the same few percent whether the card is parked or boosted,
    because that number can come from an unrelated process's video encoder. The
    card's own sensor tracks core clock closely.

    The fold is UNRELIABLE, not dead - under a synthetic pure-compute load it
    does read 93-100%.
    """

    @staticmethod
    def _fake_adl(monkeypatch, *, adapters, sensors, activity_rc=0, legacy=None,
                  seen_isize=None):
        """Fake ADL whose calls write through ctypes byref, as the real DLL does.

        *adapters*: list of (bus, device, function, present, vendor_id).
        *sensors*:  {adapter_index: {sensor_index: (supported, value)}}.
        *legacy*:   {export_name: (rc, activity_percent)} for the pre-PMLog
                    Overdrive entry points. An export absent from this mapping is
                    absent from the fake DLL, exactly as on a driver that does not
                    have it. Every OTHER int field of the returned struct is
                    filled with a distinct in-range percentage, so reading the
                    wrong field yields a plausible WRONG number rather than an
                    obvious error.
        *seen_isize*: optional list; each ADLPMActivity iSize the caller set
                    before the call is appended to it.
        """
        from localm import gpu_usage

        class _FakeDll:
            def ADL2_Adapter_NumberOfAdapters_Get(self, _ctx, ref):
                ref._obj.value = len(adapters)
                return 0

            def ADL2_Adapter_AdapterInfo_Get(self, _ctx, ref, _size):
                for i, (bus, dev, fn, present, vendor) in enumerate(adapters):
                    a = ref._obj[i]
                    a.iAdapterIndex = i
                    a.iBusNumber, a.iDeviceNumber, a.iFunctionNumber = bus, dev, fn
                    a.iPresent, a.iVendorID = present, vendor
                return 0

            def ADL2_New_QueryPMLogData_Get(self, _ctx, idx, ref):
                if activity_rc != 0:
                    return activity_rc
                for si, (sup, val) in sensors.get(idx, {}).items():
                    ref._obj.sensors[si].supported = sup
                    ref._obj.sensors[si].value = val
                return 0

        # AMD's own header names the activity field per struct. Stated here
        # independently of gpu_usage's mapping, so a wrong mapping fails.
        activity_field = {
            "ADL2_OverdriveN_PerformanceStatus_Get": "iGPUActivityPercent",
            "ADL2_Overdrive6_CurrentStatus_Get": "iActivityPercent",
            "ADL2_Overdrive5_CurrentActivity_Get": "iActivityPercent",
        }

        def _make_legacy(export, rc, value):
            def _call(_ctx, _idx, ref):
                obj = ref._obj
                if export == "ADL2_Overdrive5_CurrentActivity_Get"                         and seen_isize is not None:
                    seen_isize.append(obj.iSize)
                for i, (name, _t) in enumerate(obj._fields_):
                    setattr(obj, name, 7 + i)
                if rc == 0:
                    setattr(obj, activity_field[export], value)
                return rc
            return _call

        dll = _FakeDll()
        for export, (rc, value) in (legacy or {}).items():
            setattr(dll, export, _make_legacy(export, rc, value))

        monkeypatch.setattr(gpu_usage, "_adl_open",
                            lambda: {"dll": dll, "ctx": None})
        # Undo the autouse stub: these tests ARE the AMD path.
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity",
                            _REAL_AMD_ACTIVITY)

    _ONE_CARD = [(45, 0, 0, 1, 1002)]

    def test_reports_the_cards_own_activity_sensor(self, monkeypatch):
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {19: (1, 73)}})
        assert gpu_usage._adl_activity_by_bus() == {45: 73.0}
        assert gpu_usage.amd_whole_gpu_activity() == 73.0

    def test_reads_sensor_19_and_not_a_neighbour(self, monkeypatch):
        """A wrong sensor index returns a plausible 0-100 number rather than an
        error, so it would be a SILENT wrong answer. Neighbouring slots are
        populated with values that would be obviously wrong if picked up."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {18: (1, 11), 19: (1, 73), 20: (1, 22)}})
        assert gpu_usage.amd_whole_gpu_activity() == 73.0

    def test_an_unsupported_sensor_yields_no_reading_not_zero_percent(
            self, monkeypatch):
        """An unsupported sensor yields NO reading, never 0%: a card reported
        IDLE on a measurement that never happened is a failed reading presented
        as a successful one."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {19: (0, 0)}})
        assert gpu_usage._adl_activity_by_bus() == {}
        assert gpu_usage.amd_whole_gpu_activity() is None

    def test_an_out_of_range_value_is_refused(self, monkeypatch):
        """Outside 0-100 means we are not reading the sensor we think we are -
        a wrong index or a struct-layout drift. Publishing it would turn an ABI
        bug into a confident wrong number on the status bar."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {19: (1, 4294967295)}})
        assert gpu_usage._adl_activity_by_bus() == {}
        assert gpu_usage.amd_whole_gpu_activity() is None

    def test_logical_adapters_of_one_card_are_deduped(self, monkeypatch):
        """ADL reports several logical adapters per physical card (7 for the one
        measured here). Without the PCI-triple dedupe one card is counted many
        times."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch,
                       adapters=[(45, 0, 0, 1, 1002)] * 4,
                       sensors={i: {19: (1, 55)} for i in range(4)})
        assert gpu_usage._adl_activity_by_bus() == {45: 55.0}

    def test_non_amd_and_absent_adapters_are_skipped(self, monkeypatch):
        from localm import gpu_usage
        self._fake_adl(
            monkeypatch,
            adapters=[(1, 0, 0, 1, 4318),     # NVIDIA vendor id, present
                      (2, 0, 0, 0, 1002),     # AMD but NOT present
                      (45, 0, 0, 1, 1002)],   # the real one
            sensors={i: {19: (1, 41)} for i in range(3)})
        assert gpu_usage._adl_activity_by_bus() == {45: 41.0}

    def test_busiest_card_wins_on_a_multi_gpu_box(self, monkeypatch):
        from localm import gpu_usage
        self._fake_adl(monkeypatch,
                       adapters=[(45, 0, 0, 1, 1002), (67, 0, 0, 1, 1002)],
                       sensors={0: {19: (1, 12)}, 1: {19: (1, 88)}})
        assert gpu_usage.amd_whole_gpu_activity() == 88.0

    def test_adl_unavailable_is_not_an_idle_card(self, monkeypatch):
        from localm import gpu_usage
        monkeypatch.setattr(gpu_usage, "_adl_open", lambda: {})
        assert gpu_usage._adl_activity_by_bus() == {}
        assert gpu_usage.amd_whole_gpu_activity() is None

    def test_a_failing_adl_call_never_breaks_the_readout(self, monkeypatch):
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8)   # ADL_ERR_NOT_SUPPORTED
        assert gpu_usage._adl_activity_by_bus() == {}


class TestAmdActivityLegacySecondLine(TestAmdWholeGpuActivity):
    """A board PMLog cannot answer for must still get a WHOLE-GPU figure.

    PMLog (Overdrive 8) is unsupported on older drivers and pre-Overdrive-8
    boards, and can also be refused for one call. Without a second AMD source
    the readout falls all the way to the WDDM ``GPU Engine`` fold, which on this
    vendor can report an unrelated process's video encoder while the card's
    compute engine is saturated.

    The pre-PMLog Overdrive activity APIs report the same whole-GPU quantity, so
    they are tried before that fallback is reached.
    """

    _ODN = "ADL2_OverdriveN_PerformanceStatus_Get"
    _OD6 = "ADL2_Overdrive6_CurrentStatus_Get"
    _OD5 = "ADL2_Overdrive5_CurrentActivity_Get"

    def test_legacy_answers_when_pmlog_is_unsupported(self, monkeypatch):
        """PMLog refuses, a legacy Overdrive query answers, and the figure
        published is the legacy one rather than nothing."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8,                    # ADL_ERR_NOT_SUPPORTED
                       legacy={self._ODN: (0, 64)})
        assert gpu_usage._adl_activity_by_bus() == {45: 64.0}
        assert gpu_usage.amd_whole_gpu_activity() == 64.0

    def test_legacy_answers_when_the_pmlog_sensor_is_not_published(
            self, monkeypatch):
        """A board whose PMLog call succeeds but does not publish sensor 19 is
        the same "PMLog cannot answer" case as an outright failure."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {19: (0, 0)}},
                       legacy={self._OD6: (0, 37)})
        assert gpu_usage.amd_whole_gpu_activity() == 37.0

    def test_each_legacy_struct_reads_its_own_activity_field(self, monkeypatch):
        """Each struct has a different layout and a different activity field.
        Every other int field carries a distinct in-range decoy, so reading the
        wrong offset returns a plausible wrong percentage, not an error."""
        from localm import gpu_usage
        for export, expected in ((self._ODN, 81), (self._OD6, 82), (self._OD5, 83)):
            self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                           activity_rc=-8, legacy={export: (0, expected)})
            assert gpu_usage.amd_whole_gpu_activity() == float(expected), export

    def test_overdrive5_is_called_with_its_size_field_set(self, monkeypatch):
        """ADLPMActivity carries its own size and ADL requires it set before the
        call; leaving it zero is a rejected call on a real driver."""
        import ctypes
        from localm import gpu_usage
        seen = []
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8, legacy={self._OD5: (0, 12)},
                       seen_isize=seen)
        assert gpu_usage.amd_whole_gpu_activity() == 12.0
        assert seen == [ctypes.sizeof(gpu_usage._ADLPMActivity)], seen

    def test_pmlog_still_wins_when_it_answers(self, monkeypatch):
        """The second line must never hijack a board PMLog already serves. The
        legacy source is wired to a different number so a swap is visible."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD,
                       sensors={0: {19: (1, 73)}},
                       legacy={self._ODN: (0, 5)})
        assert gpu_usage.amd_whole_gpu_activity() == 73.0

    def test_a_refusing_legacy_source_defers_to_the_next(self, monkeypatch):
        """An unsupported entry point is skipped, not treated as 0%."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8,
                       legacy={self._ODN: (-8, 0), self._OD6: (-8, 0),
                               self._OD5: (0, 46)})
        assert gpu_usage.amd_whole_gpu_activity() == 46.0

    def test_an_absent_export_is_skipped(self, monkeypatch):
        """An older atiadlxx.dll need not export every one of these. A missing
        export must not abandon the ones it does have."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8, legacy={self._OD5: (0, 29)})
        assert not hasattr(gpu_usage._adl_open()["dll"], self._ODN)
        assert gpu_usage.amd_whole_gpu_activity() == 29.0

    def test_an_out_of_range_legacy_value_is_refused(self, monkeypatch):
        """A wrong struct layout marshals garbage silently. Outside 0-100 the
        reading is refused rather than published, exactly as for PMLog."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8, legacy={self._ODN: (0, 4294967295)})
        assert gpu_usage._adl_activity_by_bus() == {}
        assert gpu_usage.amd_whole_gpu_activity() is None

    def test_no_source_answering_is_not_an_idle_card(self, monkeypatch):
        """Both lines failing yields None, never 0%: a card reported IDLE on a
        measurement that never happened is a failed reading dressed as a good
        one. This is what leaves the WDDM fold as the last resort."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8,
                       legacy={self._ODN: (-8, 0), self._OD6: (-8, 0),
                               self._OD5: (-1, 0)})
        assert gpu_usage._adl_activity_by_bus() == {}
        assert gpu_usage.amd_whole_gpu_activity() is None

    def test_a_raising_legacy_call_never_breaks_the_readout(self, monkeypatch):
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8, legacy={self._OD6: (0, 51)})
        dll = gpu_usage._adl_open()["dll"]

        def _boom(_ctx, _idx, _ref):
            raise OSError("driver went away")

        setattr(dll, self._ODN, _boom)
        assert gpu_usage.amd_whole_gpu_activity() == 51.0

    def test_mixed_board_reads_each_card_through_its_own_source(self, monkeypatch):
        """Per ADAPTER, not per box: one modern card and one old one in the same
        machine must both report, each through whichever source answers it."""
        from localm import gpu_usage
        self._fake_adl(monkeypatch,
                       adapters=[(45, 0, 0, 1, 1002), (67, 0, 0, 1, 1002)],
                       sensors={0: {19: (1, 22)}},      # only adapter 0 has PMLog
                       legacy={self._ODN: (0, 90)})
        assert gpu_usage._adl_activity_by_bus() == {45: 22.0, 67: 90.0}
        assert gpu_usage.amd_whole_gpu_activity() == 90.0

    def test_the_answering_source_is_named_in_the_debug_log(self, monkeypatch,
                                                            caplog):
        """Which ADL path answered has to be recoverable from a bug report."""
        import logging
        from localm import gpu_usage
        self._fake_adl(monkeypatch, adapters=self._ONE_CARD, sensors={},
                       activity_rc=-8, legacy={self._OD6: (0, 44)})
        with caplog.at_level(logging.DEBUG, logger="localm"):
            assert gpu_usage.amd_whole_gpu_activity() == 44.0
        assert any(self._OD6 in r.getMessage() and "45" in r.getMessage()
                   for r in caplog.records), [r.getMessage() for r in caplog.records]


class TestGpuUtilLegacyKeepsTheWddmFoldLast:
    """The WDDM fold stays the LAST resort, and only for boards no AMD source
    could answer."""

    @staticmethod
    def _cold(monkeypatch):
        from localm import sysstats
        monkeypatch.setattr(sysstats, "_gpu_util_last", None)
        monkeypatch.setattr(sysstats, "_gpu_util_last_at", None)
        monkeypatch.setattr(sysstats, "_gpu_util_inflight", True)

    def test_an_amd_reading_is_published_without_touching_the_wddm_fold(
            self, monkeypatch):
        from localm import gpu_usage, sysstats

        def _never():
            raise AssertionError("adapter_utilisation must not be reached when "
                                 "an AMD source answered")

        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: 64.0)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation", _never)
        assert sysstats._gpu_util() == {"gpu": {"percent": 64.0}}

    def test_the_wddm_fold_is_still_reached_when_no_amd_source_answers(
            self, monkeypatch):
        """The regression guard for the fallback itself: it must not be orphaned
        by the new chain, or Intel and non-AMD Windows boards lose their only
        device-global source."""
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: None)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation", lambda: {"L1": 31.0})
        assert sysstats._gpu_util() == {"gpu": {"percent": 31.0}}


class TestGpuUtilSourceOrder:
    """nvidia-smi, then the card's own AMD sensor, then the vendor-neutral fold."""

    @staticmethod
    def _cold(monkeypatch):
        from localm import sysstats
        monkeypatch.setattr(sysstats, "_gpu_util_last", None, raising=False)
        monkeypatch.setattr(sysstats, "_gpu_util_last_t", 0.0, raising=False)

    def test_amd_sensor_beats_the_wddm_fold(self, monkeypatch):
        """THE REGRESSION GUARD. With both sources answering, the fold is the one
        that was reporting another process's video encoder as GPU load, so it
        must not win. Fires on the pre-fix code, which had no AMD branch at all
        and returned the fold's 7.1%."""
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: 99.0)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation",
                            lambda: {"0x0_0xA": 7.1})
        assert sysstats._gpu_util() == {"gpu": {"percent": 99.0}}

    def test_falls_back_to_the_fold_when_there_is_no_amd_sensor(self, monkeypatch):
        """Intel and any other Windows board: ADL does not exist there, and the
        vendor-neutral counter is the only device-global source localm has."""
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: None)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation",
                            lambda: {"0x0_0xA": 7.1, "0x0_0xB": 0.0})
        assert sysstats._gpu_util() == {"gpu": {"percent": 7.1}}

    def test_a_zero_reading_from_the_card_is_reported_not_discarded(
            self, monkeypatch):
        """0.0 is a real measurement of an idle card (measured: 20W, 5MHz core).
        A falsy check here would silently drop it into the fallback path and
        report the fold's number instead of the truth."""
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: 0.0)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation",
                            lambda: {"0x0_0xA": 7.1})
        assert sysstats._gpu_util() == {"gpu": {"percent": 0.0}}

    def test_a_broken_amd_source_falls_through_rather_than_breaking(
            self, monkeypatch):
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)

        def boom():
            raise OSError("ADL exploded")
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", boom)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation",
                            lambda: {"0x0_0xA": 7.1})
        assert sysstats._gpu_util() == {"gpu": {"percent": 7.1}}

    def test_neither_source_fabricates_a_zero(self, monkeypatch):
        from localm import gpu_usage, sysstats
        self._cold(monkeypatch)
        monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: None)
        monkeypatch.setattr(gpu_usage, "adapter_utilisation", lambda: {})
        assert sysstats._gpu_util() == {}


class TestQuickFirstReading:
    """The torch-free first reading (registry total + ADL/PDH used) that the
    status bar shows while the full probe is still starting."""

    def _win(self, monkeypatch, entry, used):
        from localm import discover, gpu_usage
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(discover, "_windows_largest_adapter_registry_entry",
                            lambda: entry)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes",
                            lambda gpus: used)

    def test_unambiguous_adapter_gives_total_used_percent(self, monkeypatch):
        self._win(monkeypatch, {"index": 0, "name": "AMD", "total": 16 * GB},
                  {0: 4 * GB})
        assert _REAL_QUICK_VRAM() == {"total": 16 * GB, "used": 4 * GB,
                                      "percent": 25.0}

    def test_a_pairing_that_would_be_a_guess_gives_nothing(self, monkeypatch):
        self._win(monkeypatch, {"index": 0, "name": "AMD", "total": 16 * GB}, {})
        assert _REAL_QUICK_VRAM() == {}

    def test_no_adapter_gives_nothing(self, monkeypatch):
        self._win(monkeypatch, None, {})
        assert _REAL_QUICK_VRAM() == {}

    def test_used_is_clamped_to_the_total(self, monkeypatch):
        self._win(monkeypatch, {"index": 0, "name": "AMD", "total": 16 * GB},
                  {0: 20 * GB})
        assert _REAL_QUICK_VRAM()["used"] == 16 * GB

    def test_other_platforms_give_nothing(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        assert _REAL_QUICK_VRAM() == {}


class TestFirstReadingIsServedBeforeTheFullProbeLands:
    def _hold_the_full_probe(self, monkeypatch):
        _reset_vram_cache(monkeypatch)
        monkeypatch.setattr(sysstats, "_vram_last_is_seed", False)
        monkeypatch.setattr(sysstats, "_quick_vram", lambda: {
            "total": 16 * GB, "used": 4 * GB, "percent": 25.0})
        entered, release = threading.Event(), threading.Event()
        holder = {"result": {"vram": {"total": 16 * GB, "used": 5 * GB,
                                      "percent": 31.2}}}

        def _full():
            entered.set()
            release.wait(10)
            return holder["result"]
        monkeypatch.setattr(sysstats, "_compute_vram", _full)
        return entered, release, holder

    def test_seed_is_visible_while_the_full_probe_is_still_running(
            self, monkeypatch):
        entered, release, _ = self._hold_the_full_probe(monkeypatch)
        try:
            _vram()                                    # starts the probe
            assert entered.wait(VRAM_POLL_DEADLINE)
            assert _vram() == {"vram": {"total": 16 * GB, "used": 4 * GB,
                                        "percent": 25.0}}
        finally:
            release.set()

    def test_the_full_reading_replaces_the_seed(self, monkeypatch):
        entered, release, _ = self._hold_the_full_probe(monkeypatch)
        _vram()
        assert entered.wait(VRAM_POLL_DEADLINE)
        release.set()
        assert sysstats._vram_ready.wait(VRAM_POLL_DEADLINE)
        assert _vram()["vram"]["used"] == 5 * GB
        assert sysstats._vram_last_is_seed is False

    def test_a_probe_that_found_nothing_keeps_the_total_but_not_the_seeds_used(
            self, monkeypatch):
        """Nothing refreshes the seed's used figure once the first full attempt
        has ended, so it must not stay on screen as if it were live."""
        entered, release, holder = self._hold_the_full_probe(monkeypatch)
        holder["result"] = {}
        _vram()
        assert entered.wait(VRAM_POLL_DEADLINE)
        release.set()
        assert sysstats._vram_ready.wait(VRAM_POLL_DEADLINE)
        assert _vram() == {"vram": {"total": 16 * GB}}
        assert sysstats._vram_last_is_seed is False

    def test_a_probe_that_raised_keeps_the_total_but_not_the_seeds_used(
            self, monkeypatch):
        _reset_vram_cache(monkeypatch)
        monkeypatch.setattr(sysstats, "_vram_last_is_seed", False)
        monkeypatch.setattr(sysstats, "_quick_vram", lambda: {
            "total": 16 * GB, "used": 4 * GB, "percent": 25.0})

        def _boom():
            raise RuntimeError("driver exploded")
        monkeypatch.setattr(sysstats, "_compute_vram", _boom)
        _vram()
        assert sysstats._vram_ready.wait(VRAM_POLL_DEADLINE)
        assert _vram() == {"vram": {"total": 16 * GB}}

    def test_a_confirmed_empty_reading_without_a_seed_is_still_recorded(
            self, monkeypatch):
        _reset_vram_cache(monkeypatch)
        monkeypatch.setattr(sysstats, "_vram_last_is_seed", False)
        monkeypatch.setattr(sysstats, "_compute_vram", lambda: {})
        _vram()
        assert sysstats._vram_ready.wait(VRAM_POLL_DEADLINE)
        assert sysstats._vram_last == {}


def test_the_stats_probe_joins_an_inflight_gpu_probe(monkeypatch):
    """A BUSY answer is never trusted, so without joining, the figure would drop
    to total-only for a whole refresh interval whenever another caller (the
    model-load sizing) held the probe first."""
    seen = {}

    def _capacity(*args, return_status=False, wait_for_inflight=False, **kw):
        seen["wait_for_inflight"] = wait_for_inflight
        info = {"total": 16 * GB, "free": 4 * GB, "free_scope": FREE_SCOPE_DEVICE}
        return (info, GPU_PROBE_OK) if return_status else info

    monkeypatch.setattr("localm.discover.vram_capacity", _capacity)
    monkeypatch.setattr("localm.discover.last_known_gpus", lambda: [])
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: [])
    assert sysstats._compute_vram()["vram"]["used"] == 12 * GB
    assert seen["wait_for_inflight"] is True


class TestCachedStats:
    def test_serves_cpu_ram_now_and_the_last_gpu_readings_without_probing(
            self, monkeypatch):
        monkeypatch.setattr(sysstats, "_vram_last",
                            {"vram": {"total": 16 * GB}})
        monkeypatch.setattr(sysstats, "_gpu_util_last", 12.5)

        def _no(*a, **k):
            raise AssertionError("cached_stats started a probe")
        monkeypatch.setattr(sysstats, "_vram", _no)
        monkeypatch.setattr(sysstats, "_gpu_util", _no)
        monkeypatch.setattr(sysstats, "_cpu_ram", lambda: {
            "ram": {"used": 1, "total": 2, "percent": 50.0}})
        assert sysstats.cached_stats() == {
            "ram": {"used": 1, "total": 2, "percent": 50.0},
            "vram": {"total": 16 * GB}, "gpu": {"percent": 12.5}}

    def test_omits_what_has_not_landed_and_never_raises(self, monkeypatch):
        monkeypatch.setattr(sysstats, "_vram_last", None)
        monkeypatch.setattr(sysstats, "_gpu_util_last", None)

        def _boom():
            raise RuntimeError("psutil exploded")
        monkeypatch.setattr(sysstats, "_cpu_ram", _boom)
        assert sysstats.cached_stats() == {}


def test_prewarm_starts_every_probe_and_survives_a_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(sysstats, "_cpu_ram", lambda: calls.append("cpu"))

    def _boom(*a, **k):
        calls.append("vram")
        raise RuntimeError("x")
    monkeypatch.setattr(sysstats, "_vram", _boom)
    monkeypatch.setattr(sysstats, "_gpu_util", lambda: calls.append("gpu"))
    sysstats.prewarm()
    assert calls == ["cpu", "vram", "gpu"]


class TestNvidiaSmiUsedByBus:
    """The nvidia-smi source of the meter's torch-free refresh, run against a
    real stand-in executable."""

    def _smi(self, monkeypatch, tmp_path, stdout, rc=0):
        from localm import sysprog
        body = tmp_path / "answer.txt"
        body.write_text(stdout, encoding="utf-8")
        if sys.platform == "win32":
            exe = tmp_path / "nvidia-smi.cmd"
            exe.write_text(f'@echo off\r\ntype "{body}"\r\nexit /b {rc}\r\n',
                           encoding="utf-8")
        else:
            exe = tmp_path / "nvidia-smi"
            exe.write_text(f'#!/bin/sh\ncat "{body}"\nexit {rc}\n', encoding="utf-8")
            exe.chmod(0o755)
        monkeypatch.setattr(sysprog, "find", lambda name: str(exe))

    def test_every_board_is_keyed_by_its_pci_bus_with_total_and_used(
            self, monkeypatch, tmp_path):
        self._smi(monkeypatch, tmp_path,
                  "00000000:01:00.0, 24564, 20000\n0000:2D:00.0, 8192, 8192\n")
        assert sysstats._nvidia_smi_used_by_bus() == {
            1: (24564 * 1024 ** 2, 4564 * 1024 ** 2),
            0x2D: (8192 * 1024 ** 2, 0)}

    def test_a_malformed_line_does_not_hide_the_others(self, monkeypatch, tmp_path):
        self._smi(monkeypatch, tmp_path,
                  "garbage\n00000000:01:00.0, [N/A], 1\n00000000:03:00.0, 100, 40\n")
        assert sysstats._nvidia_smi_used_by_bus() == {
            3: (100 * 1024 ** 2, 60 * 1024 ** 2)}

    def test_a_failing_nvidia_smi_answers_nothing(self, monkeypatch, tmp_path):
        self._smi(monkeypatch, tmp_path, "00000000:01:00.0, 100, 40\n", rc=9)
        assert sysstats._nvidia_smi_used_by_bus() == {}

    def test_no_nvidia_smi_answers_nothing(self, monkeypatch):
        from localm import sysprog
        monkeypatch.setattr(sysprog, "find", lambda name: None)
        assert sysstats._nvidia_smi_used_by_bus() == {}


_METER_STUB_TORCH = '''
import os
with open(os.environ["PROBE_COUNT_FILE"], "a", encoding="utf-8") as _fh:
    _fh.write("import\\n")
_N = int(os.environ.get("PROBE_STUB_DEVICES", "1"))


class _Props:
    def __init__(self, i):
        self.pci_bus_id = 3 + i
        self.is_integrated = 0


class _Cuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_count():
        return _N

    @staticmethod
    def mem_get_info(i):
        return (int(os.environ.get("PROBE_STUB_FREE_GIB", "6")) * 2**30, 8 * 2**30)

    @staticmethod
    def get_device_name(i):
        return "STUB GPU %d" % i

    @staticmethod
    def get_device_properties(i):
        return _Props(i)


cuda = _Cuda()
'''


class TestMeterTorchSpawns:
    """The meter's refresh must not start a torch child process every round.

    The real probe child (``python -m localm._torch_gpu_probe``) runs against a
    stub ``torch`` that records each import, so a spawn is counted, not inferred."""

    def _meter(self, monkeypatch, tmp_path, *, used=2 * GB):
        import pathlib

        from localm import discover, gpu_usage
        stub_dir = tmp_path / "stub"
        stub_dir.mkdir()
        (stub_dir / "torch.py").write_text(_METER_STUB_TORCH, encoding="utf-8")
        repo = str(pathlib.Path(discover.__file__).resolve().parent.parent)
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(stub_dir), repo]))
        self.count_file = tmp_path / "imports.txt"
        monkeypatch.setenv("PROBE_COUNT_FILE", str(self.count_file))
        monkeypatch.setenv("PROBE_STUB_DEVICES", "1")
        monkeypatch.setattr(discover, "_torch_gpu_probe_known_doomed", lambda: False)
        monkeypatch.setattr(discover, "_torch_is_resident", lambda: False)
        from localm import sysprog
        monkeypatch.setattr(sysprog, "find", lambda name: None)
        from localm.inference.backends.llamacpp import _loader
        monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: [])
        self.used = {"bytes": used}
        monkeypatch.setattr(gpu_usage, "raw_reading_is_process_scoped", lambda: False)
        monkeypatch.setattr(
            gpu_usage, "device_global_used_bytes",
            lambda gpus: {g["index"]: self.used["bytes"] for g in gpus})
        self.now = [1000.0]
        clock = self.now

        class _Clock:
            def __getattr__(self, name):
                return getattr(time, name)

            @staticmethod
            def monotonic():
                return clock[0]
        monkeypatch.setattr(sysstats, "time", _Clock())

    def _round(self, seconds=10.0):
        """One meter refresh *seconds* after the previous one."""
        self.now[0] += seconds
        sysstats._vram_probe(sysstats._vram_probe_epoch)
        return sysstats._vram_last

    def _spawns(self):
        if not self.count_file.exists():
            return 0
        return len(self.count_file.read_text(encoding="utf-8").splitlines())

    def test_eight_rounds_start_one_torch_child_and_still_follow_usage(
            self, monkeypatch, tmp_path):
        self._meter(monkeypatch, tmp_path)
        first = self._round()
        assert first == {"vram": {"total": 8 * GB, "used": 2 * GB, "percent": 25.0}}
        seen = []
        for used in (3, 4, 5, 6, 7, 1, 2):
            self.used["bytes"] = used * GB
            seen.append(self._round()["vram"]["used"])
        assert seen == [u * GB for u in (3, 4, 5, 6, 7, 1, 2)]
        assert self._spawns() == 1

    def test_the_device_list_is_read_again_after_the_topology_interval(
            self, monkeypatch, tmp_path):
        self._meter(monkeypatch, tmp_path)
        assert "devices" not in self._round()["vram"]
        monkeypatch.setenv("PROBE_STUB_DEVICES", "2")
        before = self._round(sysstats._VRAM_TOPOLOGY_INTERVAL_S - 20)["vram"]
        assert "devices" not in before
        assert self._spawns() == 1
        grown = self._round(20)["vram"]
        assert self._spawns() == 2
        assert [d["index"] for d in grown["devices"]] == [0, 1]
        assert grown["total"] == 16 * GB

    def test_a_device_without_a_torch_free_source_waits_for_the_uncovered_interval(
            self, monkeypatch, tmp_path):
        from localm import gpu_usage
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
        monkeypatch.setattr(sysstats, "_nvidia_smi_used_by_bus", lambda: {})
        first = self._round()
        assert self._spawns() == 1
        rounds_inside = int(sysstats._VRAM_UNCOVERED_INTERVAL_S // 10) - 1
        for _ in range(rounds_inside):
            assert self._round() == first
        assert self._spawns() == 1
        self._round()
        assert self._spawns() == 2

    def test_a_probe_another_caller_took_reaches_an_uncovered_meter_at_once(
            self, monkeypatch, tmp_path):
        from localm import discover, gpu_usage
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
        monkeypatch.setattr(sysstats, "_nvidia_smi_used_by_bus", lambda: {})
        first = self._round()
        assert first["vram"]["used"] == 2 * GB
        assert self._round() == first

        monkeypatch.setenv("PROBE_STUB_FREE_GIB", "2")
        discover.list_gpus(return_status=True, wait_for_inflight=True)
        assert self._spawns() == 2, "the other caller's probe"

        after = self._round()
        assert after["vram"]["used"] == 6 * GB
        assert self._round() == after
        assert self._spawns() == 2, "the meter started no probe of its own"

    def test_an_uncovered_meter_keeps_its_reading_after_an_unchanged_probe(
            self, monkeypatch, tmp_path):
        from localm import discover, gpu_usage
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
        monkeypatch.setattr(sysstats, "_nvidia_smi_used_by_bus", lambda: {})
        first = self._round()
        shape = []
        real = sysstats._cheap_vram
        monkeypatch.setattr(sysstats, "_cheap_vram",
                            lambda fresh: shape.append(fresh) or real(fresh))

        discover.list_gpus(return_status=True, wait_for_inflight=True)

        assert self._round() == first
        assert shape == []

    def test_nvidia_smi_covers_a_device_the_windows_sources_do_not(
            self, monkeypatch, tmp_path):
        from localm import gpu_usage
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
        board = {"used": 3 * GB}
        monkeypatch.setattr(sysstats, "_nvidia_smi_used_by_bus",
                            lambda: {3: (8 * GB, board["used"])})
        assert self._round()["vram"]["used"] == 2 * GB, "the first reading is the probe's"
        assert self._round()["vram"]["used"] == 3 * GB
        board["used"] = 6 * GB
        assert self._round()["vram"]["used"] == 6 * GB
        assert self._round()["vram"]["used"] == 6 * GB
        assert self._spawns() == 1

    def test_a_torch_already_in_this_process_is_asked_every_round(
            self, monkeypatch, tmp_path):
        from localm import discover
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(discover, "_torch_is_resident", lambda: True)
        monkeypatch.setattr(
            discover, "_torch_gpus_resident_bounded",
            lambda: [{"index": 0, "name": "G", "total": 8 * GB, "free": 6 * GB}])
        full = []
        real = sysstats._compute_vram
        monkeypatch.setattr(sysstats, "_compute_vram",
                            lambda: (full.append(1), real())[1])
        for _ in range(4):
            self._round()
        assert len(full) == 4
        assert self._spawns() == 0

    def test_a_box_with_no_torch_device_still_follows_usage_without_torch(
            self, monkeypatch, tmp_path):
        from localm import discover
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setenv("PROBE_STUB_DEVICES", "0")
        monkeypatch.setattr(
            discover, "_windows_largest_adapter_registry_entry",
            lambda: {"index": 0, "name": "AMD Radeon", "total": 16 * GB})
        assert self._round()["vram"]["used"] == 2 * GB
        seen = []
        for used in (3, 9, 1):
            self.used["bytes"] = used * GB
            seen.append(self._round()["vram"]["used"])
        assert seen == [3 * GB, 9 * GB, 1 * GB]
        assert self._spawns() == 1

    def test_a_card_with_no_source_at_all_keeps_the_meter_on_the_old_reading(
            self, monkeypatch, tmp_path):
        from localm import gpu_usage
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
        monkeypatch.setattr(sysstats, "_nvidia_smi_used_by_bus", lambda: {})
        self._round()
        devices = [{"index": 0, "name": "G", "total": 8 * GB, "free": 6 * GB,
                    "free_scope": FREE_SCOPE_DEVICE}]
        assert sysstats._fresh_device_readings(devices) is None
        two = devices + [{"index": 1, "name": "H", "total": 8 * GB, "free": 6 * GB,
                          "free_scope": FREE_SCOPE_DEVICE, "pci_bus_id": 4}]
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes",
                            lambda gpus: {0: 1 * GB})
        assert sysstats._fresh_device_readings(two) is None, (
            "a device no source re-read was passed off as current")

    def test_a_reading_that_was_not_ok_is_asked_for_again_next_round(
            self, monkeypatch, tmp_path):
        from localm.discover import GPU_PROBE_TIMEOUT
        self._meter(monkeypatch, tmp_path)
        monkeypatch.setattr("localm.discover.vram_capacity",
                            _status_aware({"total": 8 * GB}, GPU_PROBE_TIMEOUT))
        calls = []
        real = sysstats._compute_vram
        monkeypatch.setattr(sysstats, "_compute_vram",
                            lambda: (calls.append(1), real())[1])
        for _ in range(3):
            self._round()
        assert sysstats._vram_full_at is None
        assert len(calls) == 3
