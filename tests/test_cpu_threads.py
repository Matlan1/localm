# SPDX-License-Identifier: AGPL-3.0-or-later
"""The number of processor cores a GGUF model gets: the fast real cores this process
may use, at most what a container allows, or the ``cpu_threads`` setting; and that it
reaches every llama.cpp context, the picture encoder and speech."""

from __future__ import annotations

import os
import struct
import sys
from unittest.mock import MagicMock, patch

import pytest

from localm import cgroup, cpu_threads, sysstats
from localm import settings_schema as ss
from localm.config import DEFAULT_CONFIG
from localm.cpu_threads import Cores


@pytest.fixture(autouse=True)
def _unconfigured(monkeypatch):
    monkeypatch.setattr(cpu_threads, "_setting", None)
    cpu_threads._say_unreadable.cache_clear()


def _pc(monkeypatch, cores, processors, allowance=None):
    monkeypatch.setattr(cpu_threads, "usable_cores", lambda: cores)
    monkeypatch.setattr(cpu_threads, "allowed_processors", lambda: processors)
    monkeypatch.setattr(cpu_threads, "processor_allowance", lambda: allowance)
    monkeypatch.setattr(os, "cpu_count", lambda: processors)


@pytest.mark.parametrize("cores, processors, allowance, number", [
    (Cores(6, 6), 12, None, 6),
    (Cores(8, 8), 16, None, 8),
    (Cores(8, 8), 8, None, 8),
    (Cores(8, 24), 32, None, 8),        # 8 fast, 16 slow
    (Cores(2, 10), 12, None, 4),        # 2 fast, 8 slow
    (Cores(1, 3), 4, None, 3),
    (Cores(2, 2), 4, None, 2),
    (Cores(1, 1), 1, None, 1),
    (Cores(24, 24), 48, 10.2, 10),      # a container
    (Cores(6, 6), 12, 2.5, 2),
    (Cores(6, 6), 12, 0.5, 1),
    (Cores(6, 6), 12, 64.0, 6),
    (None, 12, None, 6),                # the cores cannot be read
    (None, 4, None, 4),
    (None, 2, None, 2),
    (None, 12, 2.5, 2),
    (Cores(700, 700), 1400, None, 512),
])
def test_the_automatic_number(monkeypatch, cores, processors, allowance, number):
    _pc(monkeypatch, cores, processors, allowance)
    assert cpu_threads.automatic() == number


def test_cores_that_cannot_be_read_are_logged_once(monkeypatch, caplog):
    _pc(monkeypatch, None, 12)
    with caplog.at_level("WARNING", logger="localm"):
        cpu_threads.automatic(), cpu_threads.automatic()
    assert caplog.text.count("12 logical processors") == 1


def test_a_system_that_refuses_the_question_stops_no_load(monkeypatch, tmp_path):
    def refuse(*a):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", refuse, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(cpu_threads, "_CPU_DIR", tmp_path / NO_FILE)
    monkeypatch.setattr(cpu_threads, "processor_allowance", lambda: None)
    assert cpu_threads.allowed_processors() == 12
    assert (cpu_threads.automatic(), cpu_threads.encoder_threads()) == (6, 11)


@pytest.mark.parametrize("error", [OSError("no"), AttributeError("no")])
def test_a_windows_that_does_not_answer_stops_no_load(monkeypatch, error):
    def refuse():
        raise error
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(cpu_threads, "_windows_mask", refuse)
    monkeypatch.setattr(cpu_threads, "_windows_cores", refuse)
    assert (cpu_threads.automatic(), cpu_threads.encoder_threads()) == (6, 11)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="this system holds no process to processors")
def test_a_process_held_to_one_processor_gets_one():
    before = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(before)})
        assert (cpu_threads.allowed_processors(), cpu_threads.automatic()) == (1, 1)
    finally:
        os.sched_setaffinity(0, before)


def test_this_machine_answers():
    cores = cpu_threads.usable_cores()
    assert cores is not None
    assert 1 <= cores.fast <= cores.real <= (os.cpu_count() or 1)
    assert 1 <= cpu_threads.automatic() <= cpu_threads.limit()


# ---- Linux ----

def _topology(root, pairs, capacity=None):
    """``pairs``: one tuple of processor numbers for each real core."""
    for core in pairs:
        for n in core:
            d = root / f"cpu{n}" / "topology"
            d.mkdir(parents=True)
            (d / "thread_siblings_list").write_text(",".join(map(str, core)) + "\n")
            if capacity:
                (root / f"cpu{n}" / "cpu_capacity").write_text(f"{capacity[n]}\n")
    (root / "cpufreq").mkdir()
    return root


NO_FILE = "no-such-file"


def test_linux_counts_real_cores(tmp_path):
    root = _topology(tmp_path / "cpu", [(n, n + 6) for n in range(6)])
    got = cpu_threads._linux_cores(root, tmp_path / NO_FILE, set(range(12)), "x86_64")
    assert got == Cores(6, 6)


@pytest.mark.parametrize("allowed, real", [({0, 1, 2}, 3), ({0, 6, 1, 7}, 2), (None, 6)])
def test_linux_counts_only_the_cores_the_process_may_use(tmp_path, allowed, real):
    root = _topology(tmp_path / "cpu", [(n, n + 6) for n in range(6)])
    got = cpu_threads._linux_cores(root, tmp_path / NO_FILE, allowed, "x86_64")
    assert got == Cores(real, real)


def test_linux_takes_the_fast_cores_of_an_intel_with_two_kinds(tmp_path):
    root = _topology(tmp_path / "cpu", [(0, 1), (2, 3), (4,), (5,), (6,), (7,)])
    fast = tmp_path / "cpus"
    fast.write_text("0-3\n")
    assert cpu_threads._linux_cores(root, fast, set(range(8)), "x86_64") == Cores(2, 6)
    # Held to the slow cores only, those count.
    assert cpu_threads._linux_cores(root, fast, {4, 5}, "x86_64") == Cores(2, 2)


def test_linux_takes_the_fast_cores_of_an_arm_with_two_kinds(tmp_path):
    root = _topology(tmp_path / "cpu", [(n,) for n in range(8)],
                     {n: 1024 if n == 7 else 800 if n > 3 else 400 for n in range(8)})
    got = cpu_threads._linux_cores(root, tmp_path / NO_FILE, set(range(8)), "aarch64")
    assert got == Cores(4, 8)


def test_linux_without_a_topology_does_not_guess(tmp_path):
    (tmp_path / "cpu0").mkdir()
    assert cpu_threads._linux_cores(tmp_path, tmp_path / NO_FILE, {0}, "x86_64") is None


# ---- Windows ----

def _core(speed, *places):
    body = struct.pack("<BB20xH", 0, speed, len(places))
    body += b"".join(struct.pack("<QH6x", mask, group) for group, mask in places)
    return struct.pack("<II", 0, 8 + len(body)) + body


def _windows(*cores):
    return b"".join(cores)


INTEL, AMD = "Intel64 Family 6 Model 183, GenuineIntel", "AMD64 Family 26, AuthenticAMD"


def test_windows_counts_real_cores():
    raw = _windows(*(_core(0, (0, 0b11 << (2 * n))) for n in range(6)))
    assert cpu_threads._count_windows_cores(raw, 0xFFF, AMD) == Cores(6, 6)
    assert cpu_threads._count_windows_cores(raw, 0b1111, AMD) == Cores(2, 2)


@pytest.mark.parametrize("maker, fast", [(INTEL, 2), (AMD, 6)])
def test_windows_with_two_kinds_of_cores(maker, fast):
    raw = _windows(_core(1, (0, 0b11)), _core(1, (0, 0b1100)),
                   *(_core(0, (0, 1 << n)) for n in range(4, 8)))
    assert cpu_threads._count_windows_cores(raw, 0xFF, maker) == Cores(fast, 6)


def test_windows_with_more_than_one_group_counts_all():
    raw = _windows(*(_core(0, (group, 1 << n)) for group in (0, 1) for n in range(64)))
    assert cpu_threads._count_windows_cores(raw, None, INTEL) == Cores(128, 128)


def test_a_broken_windows_record_is_no_answer(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cpu_threads, "_windows_cores",
                        lambda: cpu_threads._count_windows_cores(bytes(40), None, INTEL))
    assert cpu_threads.usable_cores() is None


# ---- Mac ----

@pytest.mark.parametrize("answers, cores", [
    ({"hw.physicalcpu": 8, "hw.perflevel0.physicalcpu": 4}, Cores(4, 8)),
    ({"hw.physicalcpu": 6}, Cores(6, 6)),
    ({}, None),
])
def test_mac(answers, cores):
    assert cpu_threads._mac_cores(answers.get) == cores


# ---- containers ----

def _files(root, files):
    for name, text in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="ascii")


@pytest.mark.parametrize("entry, files, allowed", [
    ("0::/", {"cpu.max": "1020000 100000"}, 10.2),
    ("0::/", {"cpu.max": "max 100000"}, None),
    ("0::/", {}, None),
    ("0::/a/b", {"a/cpu.max": "200000 100000", "a/b/cpu.max": "400000 100000"}, 2.0),
    ("4:cpu:/x", {"cpu/x/cpu.cfs_quota_us": "250000", "cpu/x/cpu.cfs_period_us": "100000"}, 2.5),
    ("4:cpu,cpuacct:/x", {"cpu,cpuacct/x/cpu.cfs_quota_us": "50000",
                          "cpu,cpuacct/x/cpu.cfs_period_us": "100000"}, 0.5),
    ("4:cpuacct,cpu:/", {"cpuacct,cpu/cpu.cfs_quota_us": "300000",
                         "cpuacct,cpu/cpu.cfs_period_us": "100000"}, 3.0),
    ("4:cpu:/", {"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, None),
    ("5:cpuset:/", {"cpuset/cpu.cfs_quota_us": "100000",
                    "cpuset/cpu.cfs_period_us": "100000"}, None),
])
def test_a_containers_processor_allowance(tmp_path, entry, files, allowed):
    root, proc = tmp_path / "cgroup", tmp_path / "self"
    root.mkdir()
    proc.write_text(entry + "\n")
    _files(root, files)
    assert cgroup.processors(root, proc) == allowed


def test_group_files_that_cannot_be_read_are_no_limit(tmp_path, monkeypatch):
    proc = tmp_path / "self"
    proc.write_text("0::/\n4:cpu:/\n")
    (tmp_path / "cpu.max").write_bytes(b"\xff\xfe 100000")
    (tmp_path / "cpu").mkdir()
    (tmp_path / "cpu" / "cpu.cfs_quota_us").write_bytes(b"\xff")

    def refuse(self):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(type(tmp_path), "is_dir", refuse)
    assert cgroup.processors(tmp_path, proc) is None


def test_the_memory_limit_is_still_found_beside_it(tmp_path):
    proc = tmp_path / "self"
    proc.write_text("4:cpu,cpuacct:/x\n9:memory:/x\n")
    _files(tmp_path, {"memory/x/memory.limit_in_bytes": "1000"})
    assert sysstats._cgroup_memory(tmp_path, proc)[0] == 1000


# ---- the setting ----

def test_it_is_automatic_by_default():
    assert DEFAULT_CONFIG["cpu_threads"] == 0


def test_the_schema_takes_a_number_and_refuses_a_negative_one():
    assert ss.validate_update({"cpu_threads": 4})["cpu_threads"] == 4
    for bad in (-1, 513):
        with pytest.raises(ValueError):
            ss.validate_update({"cpu_threads": bad})


def test_a_change_is_part_of_the_load_and_of_a_bug_report():
    from localm.bugreport import _SAFE_CONFIG_KEYS
    from localm.inference.routing_latch import LOAD_CONFIG_KEYS
    assert "cpu_threads" in LOAD_CONFIG_KEYS and "cpu_threads" in _SAFE_CONFIG_KEYS


@pytest.mark.parametrize("raw, number", [(4, 4), ("6", 6), (None, 0), (-3, 0), ("many", 0), (9999, 512)])
def test_the_stored_value_is_read(raw, number):
    assert cpu_threads.from_config({"cpu_threads": raw}) == number


def test_the_users_number_is_used_as_it_is(monkeypatch):
    _pc(monkeypatch, Cores(6, 6), 12, 2.5)
    assert cpu_threads.configure(20) == 20
    assert (cpu_threads.context_threads(), cpu_threads.encoder_threads()) == (20, 20)


def test_pictures_and_speech_keep_all_but_one_within_the_limit(monkeypatch):
    _pc(monkeypatch, Cores(6, 6), 12)
    cpu_threads.configure(0)
    assert (cpu_threads.context_threads(), cpu_threads.encoder_threads()) == (6, 11)
    _pc(monkeypatch, Cores(24, 24), 48, 10.2)
    assert cpu_threads.encoder_threads() == 10


# ---- it reaches the engine ----

def _default_params(monkeypatch):
    from localm.inference.backends.llamacpp import _api, _structs
    made = _structs.LlamaContextParamsV7()
    made.n_threads = made.n_threads_batch = 4
    monkeypatch.setattr(_api, "_context_params_class", lambda: _structs.LlamaContextParamsV7)
    monkeypatch.setattr(_api, "_bind", lambda name, *types: lambda *a: made)
    got = _api.llama_context_default_params()
    return got.n_threads, got.n_threads_batch


def test_every_context_gets_the_number(monkeypatch):
    _pc(monkeypatch, Cores(6, 6), 12)
    assert _default_params(monkeypatch) == (4, 4)
    cpu_threads.configure(0)
    assert _default_params(monkeypatch) == (6, 6)
    cpu_threads.configure(3)
    assert _default_params(monkeypatch) == (3, 3)


def test_the_picture_encoder_takes_it_from_here(monkeypatch):
    from localm.inference.backends.llamacpp import mtmd
    monkeypatch.setattr(cpu_threads, "encoder_threads", lambda: 7)
    assert mtmd._encode_threads() == 7


def test_create_backend_reads_the_setting(tmp_path):
    from localm.inference import engine
    f = tmp_path / "m.gguf"
    f.write_bytes(b"GGUF" + b"\0" * 64)
    with patch.object(engine, "load_config", return_value=dict(DEFAULT_CONFIG, cpu_threads=5)):
        assert engine.create_backend(str(f)).cpu_threads == 5


@pytest.mark.parametrize("own, sent", [(5, 5), (0, None)])
def test_the_backend_sends_the_users_number_to_the_worker(tmp_path, own, sent):
    from localm.inference.backends.gguf import GgufBackend
    from tests.test_kv_bytes_from_gguf import _gguf, _shape
    b = GgufBackend(str(_gguf(tmp_path / "m.gguf", _shape("llama", 32, 4096, 32, 8))),
                    cpu_threads=own)
    with patch("localm.config.load_config", return_value=dict(DEFAULT_CONFIG)), \
         patch("localm.discover.list_gpus", return_value=([], "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner."
               "spawn_and_load", return_value={}) as spawn:
        b.effective_gpu_layers = 0
        b._load_native()
    assert spawn.call_args[0][0].get("cpu_threads") == sent


@pytest.mark.parametrize("own, number", [(5, 5), (0, 6)])
def test_the_chat_worker_uses_it_before_the_model_is_made(tmp_path, monkeypatch, own, number):
    from tests.test_gguf_worker import _StubLlm, _worker
    _pc(monkeypatch, Cores(6, 6), 12)
    seen = []
    fake = MagicMock()
    fake.LlamaCpp.side_effect = lambda **k: seen.append(cpu_threads.context_threads()) or _StubLlm()
    w = _worker(str(tmp_path / "m.gguf"), cpu_threads=own)
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
         patch.dict(sys.modules, {"localm.inference.backends.llamacpp": fake}):
        w.load()
    assert seen == [number]


class _Queue:
    def __init__(self, *items):
        self.items, self.got = list(items), []

    def get(self, timeout=None):
        return self.items.pop(0)

    def put(self, item):
        self.got.append(item)


@pytest.mark.parametrize("own, number", [(5, 5), (None, 6)])
def test_the_search_models_worker_uses_it(monkeypatch, own, number):
    from localm.inference import _embedder_runner, embedder
    _pc(monkeypatch, Cores(6, 6), 12)
    seen = []

    class _Embedder:
        dim, declared_pooling, pooling_type, n_ctx = 8, 1, 1, 512

        def __init__(self, model_path):
            seen.append(cpu_threads.context_threads())

        def close(self):
            pass

    monkeypatch.setattr(embedder, "GGUFEmbedder", _Embedder)
    monkeypatch.setattr("localm._mp_spawn.prepare_localm_process", lambda *a: None)
    monkeypatch.setattr("localm._mp_spawn.install_parent_death_watchdog", lambda: None)
    monkeypatch.setattr("localm._mp_spawn.ignore_interrupt_signals", lambda: None)
    monkeypatch.setattr("localm.debuglog.attach_child_logging", lambda: None)
    params = {"model_path": "m.gguf"} if own is None else {"model_path": "m.gguf", "cpu_threads": own}
    out = _Queue()
    _embedder_runner._runner_main(_Queue(("load", params), ("shutdown",)), out)
    assert out.got[0][0] == "ok", out.got
    assert seen == [number]


@pytest.mark.parametrize("own, sent", [(5, 5), (0, None)])
def test_the_server_sends_the_users_number_to_the_search_model(monkeypatch, own, sent):
    from localm.inference import _embedder_runner, embedder
    loads = []

    class _Runner:
        def spawn_and_load(self, params, timeout=None):
            loads.append(params)
            return {"dim": 5, "n_ctx": 512}

    monkeypatch.setattr(_embedder_runner, "EmbedderRunner", _Runner)
    monkeypatch.setattr("localm.config.load_config", lambda: dict(DEFAULT_CONFIG, cpu_threads=own))
    monkeypatch.setattr(embedder.IsolatedEmbedder, "_check_vram", lambda self: None)
    embedder.IsolatedEmbedder("model.gguf", n_gpu_layers=0)
    assert loads[0].get("cpu_threads") == sent


def test_the_speech_worker_uses_it(monkeypatch):
    from localm.inference import _speech_runner
    from localm.inference.backends.llamacpp import mtmd, mtmd_gen
    _pc(monkeypatch, Cores(6, 6), 12)
    seen = []

    def synth(**params):
        seen.append((sorted(params), mtmd._encode_threads()))
        return MagicMock(sample_rate=24000)

    monkeypatch.setattr(mtmd_gen, "SpeechSynthesizer", synth)
    monkeypatch.setattr("localm._mp_spawn.prepare_localm_process", lambda *a: None)
    monkeypatch.setattr("localm._mp_spawn.install_parent_death_watchdog", lambda: None)
    monkeypatch.setattr("localm._mp_spawn.ignore_interrupt_signals", lambda: None)
    monkeypatch.setattr("localm.debuglog.attach_child_logging", lambda: None)
    out = _Queue()
    _speech_runner._runner_main(
        _Queue(("load", {"model_path": "m.gguf", "cpu_threads": 3}), ("shutdown",)), out, None)
    assert out.got[0][0] == "ok", out.got
    assert seen == [(["model_path"], 3)]


def test_the_server_sends_the_users_number_to_speech(monkeypatch):
    from localm.inference import _speech_runner, speech
    sent = []

    class _Runner:
        def spawn_and_load(self, params):
            sent.append(params)
            return {"sample_rate": 1, "encoder_sample_rate": 0, "projector_on_gpu": False}

    monkeypatch.setattr(_speech_runner, "SpeechRunner", _Runner)
    monkeypatch.setattr("localm.config.load_config", lambda: dict(DEFAULT_CONFIG, cpu_threads=5))
    speech.SpeechEngine(MagicMock(path="m.gguf", mmproj="p.gguf"), n_gpu_layers=0)
    assert sent[0]["cpu_threads"] == 5


@pytest.mark.parametrize("own, allowance, has, line", [
    (0, None, 12, "Processor cores for models: 6 (automatic)"),
    (0, 2.5, 12, "Processor cores for models: 2 (automatic; this container may use 2.5 processors)"),
    (0, None, 16, "Processor cores for models: 6 (automatic; this process may use 12 of 16 processors)"),
    (5, None, 12, "Processor cores for models: 5 (your setting cpu_threads)"),
])
def test_doctor_names_the_number(monkeypatch, own, allowance, has, line):
    import importlib
    doctor = importlib.import_module("localm.cli.doctor")
    _pc(monkeypatch, Cores(6, 6), 12, allowance)
    monkeypatch.setattr(os, "cpu_count", lambda: has)
    monkeypatch.setattr("localm.config.load_config", lambda: dict(DEFAULT_CONFIG, cpu_threads=own))
    said = []
    monkeypatch.setattr(doctor, "_line", lambda sym, text: said.append(text))
    doctor._check_processor_cores()
    assert said == [line]
