# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure parts of the ACE-Step v1 engine: budget, output checks, WAV writing."""

import wave

import pytest

from localm.media.acestep_v1 import V1BudgetRefused, V1Error, constants, engine

np = pytest.importorskip("numpy")

GIB = 1024 ** 3


def test_budget_refusal_names_free_and_needed_vram():
    with pytest.raises(V1BudgetRefused) as e:
        engine.check_budget(3 * GIB, 9 * GIB)
    assert "3.0 GB" in str(e.value) and "9.0 GB" in str(e.value)
    engine.check_budget(9 * GIB, 9 * GIB)


def test_estimate_covers_the_weights_and_the_smallest_decode_call():
    call = constants.MIN_WINDOW + 2 * constants.DCAE_OVERLAP
    assert engine.estimate_bytes(7 * GIB) == (7 * GIB + call * constants.DCAE_BYTES_PER_FRAME
                                              + engine.SAMPLING_ACTIVATIONS_BYTES)


def test_silent_or_non_finite_audio_fails_the_job():
    with pytest.raises(V1Error, match="silent"):
        engine.validate_pcm(np.zeros((100, 2), np.float32))
    bad = np.ones((100, 2), np.float32)
    bad[3, 0] = np.nan
    with pytest.raises(V1Error, match="non-finite"):
        engine.validate_pcm(bad)
    engine.validate_pcm(np.full((100, 2), 0.1, np.float32))


def test_resample_gives_48k_samples_for_the_requested_seconds():
    pytest.importorskip("scipy")
    pcm = np.random.default_rng(0).uniform(-0.5, 0.5, (44100 * 2, 2)).astype(np.float32)
    out = engine.resample_to_output(pcm, 1.5)
    assert out.shape == (72000, 2) and out.dtype == np.float32


def test_write_wav_is_16_bit_stereo_48k_without_a_part_file(tmp_path):
    path = str(tmp_path / "song.wav")
    tone = np.full((4800, 2), 0.25, np.float32)
    engine.write_wav(tone, path)
    with wave.open(path, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 2, 48000, 4800)
    assert not (tmp_path / "song.wav.part").exists()


def test_a_failed_write_leaves_neither_file(tmp_path, monkeypatch):
    path = str(tmp_path / "song.wav")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(engine.os, "replace", boom)
    with pytest.raises(OSError):
        engine.write_wav(np.full((10, 2), 0.1, np.float32), path)
    assert list(tmp_path.iterdir()) == []


def test_host_memory_refusal_names_both_sizes_and_an_unreadable_commit_passes():
    with pytest.raises(V1BudgetRefused) as e:
        engine.check_host_memory(3 * GIB, 18 * GIB)
    assert "18.0 GB" in str(e.value) and "3.0 GB" in str(e.value) and "CPU" in str(e.value)
    engine.check_host_memory(18 * GIB, 18 * GIB)
    engine.check_host_memory(None, 18 * GIB)


def test_cpu_window_follows_the_committable_memory():
    assert engine.cpu_window(None) == constants.MIN_WINDOW
    assert engine.cpu_window(1 * GIB) == constants.MIN_WINDOW
    assert engine.cpu_window(64 * GIB) == constants.MAX_WINDOW


def test_float32_bytes_counts_the_four_components_from_the_header(tmp_path):
    import json
    import struct

    pytest.importorskip("safetensors")
    from localm.media.acestep_v1 import weights
    tensors = {weights.DIT_PREFIX + "a": [10], weights.UMT5_PREFIX + "b": [5, 2],
               weights.DCAE_PREFIX + "c": [3], weights.VOCODER_PREFIX + "d": [4], "other.x": [1000]}
    header, offset = {"__metadata__": {}}, 0
    for name, shape in tensors.items():
        size = 2 * int(np.prod(shape))
        header[name] = {"dtype": "F16", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path = tmp_path / "v1.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    assert weights.float32_bytes(str(path)) == (10 + 10 + 3 + 4) * 4


@pytest.fixture
def cpu_run(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from localm.media.acestep_v1 import weights
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded = []

    def load(path, device, dtype):
        loaded.append((device, dtype))
        raise RuntimeError("stop after the load")

    monkeypatch.setattr(weights, "load_components", load)
    monkeypatch.setattr(weights, "import_runtime", lambda: None)
    monkeypatch.setattr(engine, "warm_math", lambda torch: None)
    monkeypatch.setattr(engine, "process_bytes", lambda: 3 * GIB)
    monkeypatch.setattr(engine, "ram_available", lambda: None)
    events = []
    payload = {"model_path": str(tmp_path / "v1.safetensors"), "tags": "x", "lyrics": "", "duration": 3.0,
               "seed": 1, "out_path": str(tmp_path / "o.wav"), "options": {}, "needed_bytes": 0}

    def run(*, commit, weights_bytes, cache=None):
        monkeypatch.setattr(weights, "float32_bytes", lambda path: weights_bytes)
        return engine.run(dict(payload, commit_bytes=commit), {} if cache is None else cache,
                          lambda kind, data: events.append((kind, data)), lambda: False)

    return run, events, loaded


def test_a_cpu_run_the_machine_cannot_hold_is_refused_before_the_weights_load(cpu_run):
    run, events, loaded = cpu_run
    with pytest.raises(V1BudgetRefused, match="system memory"):
        run(commit=2 * GIB, weights_bytes=14 * GIB)
    assert loaded == [] and events == []


def test_a_cpu_run_counts_what_the_worker_already_holds_against_the_commit_room(cpu_run):
    run, events, loaded = cpu_run
    needed = engine.estimate_bytes(14 * GIB + 3 * GIB)
    with pytest.raises(V1BudgetRefused, match=f"{needed / GIB:.1f} GB"):
        run(commit=needed - 3 * GIB - 1, weights_bytes=14 * GIB)
    assert loaded == []
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=needed - 3 * GIB, weights_bytes=14 * GIB)


def test_a_cpu_run_that_needs_more_than_the_free_ram_says_both_figures(cpu_run, monkeypatch):
    run, events, loaded = cpu_run
    monkeypatch.setattr(engine, "ram_available", lambda: 5 * GIB)
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=64 * GIB, weights_bytes=14 * GIB)
    notes = [data for kind, data in events if kind == "log"]
    needed = engine.estimate_bytes(14 * GIB + 3 * GIB)
    assert any("Only 5.0 GB" in n and f"{needed / GIB:.1f} GB" in n and "page file" in n for n in notes), notes


def test_a_cpu_run_with_enough_free_ram_adds_no_paging_note(cpu_run, monkeypatch):
    run, events, loaded = cpu_run
    monkeypatch.setattr(engine, "ram_available", lambda: 64 * GIB)
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=64 * GIB, weights_bytes=14 * GIB)
    assert not any("page file" in data for kind, data in events if kind == "log")


def test_process_bytes_reads_the_memory_this_process_holds():
    assert engine.process_bytes() > 10 * 1024 * 1024


def test_warm_math_runs_a_matrix_multiply_and_an_attention_call():
    torch = pytest.importorskip("torch")
    calls = []
    real_matmul, real_sdpa = torch.matmul, torch.nn.functional.scaled_dot_product_attention
    torch.matmul = lambda *a, **k: calls.append("matmul") or real_matmul(*a, **k)
    torch.nn.functional.scaled_dot_product_attention = \
        lambda *a, **k: calls.append("attention") or real_sdpa(*a, **k)
    try:
        engine.warm_math(torch)
    finally:
        torch.matmul, torch.nn.functional.scaled_dot_product_attention = real_matmul, real_sdpa
    assert calls == ["matmul", "attention"]


def test_a_cpu_run_announces_the_fallback_and_the_memory_it_needs(cpu_run):
    run, events, loaded = cpu_run
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=64 * GIB, weights_bytes=14 * GIB)
    assert loaded and loaded[0][0] == "cpu"
    notes = [data for kind, data in events if kind == "log"]
    assert any("runs on the CPU because" in n and "GB of system memory" in n for n in notes), notes


def test_cpu_reason_tells_a_build_without_gpu_support_from_a_gpu_that_cannot_be_seen():
    import types
    no_gpu_build = types.SimpleNamespace(version=types.SimpleNamespace(cuda=None, hip=None))
    gpu_build = types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.4", hip=None))
    assert "neither CUDA nor ROCm" in engine.cpu_reason(no_gpu_build)
    assert "cannot see a GPU" in engine.cpu_reason(gpu_build)


def test_a_cpu_run_names_its_reason_in_the_announcement(cpu_run):
    run, events, _loaded = cpu_run
    with pytest.raises(RuntimeError):
        run(commit=64 * GIB, weights_bytes=GIB)
    assert any("because " in n and ("neither CUDA nor ROCm" in n or "cannot see a GPU" in n)
               for kind, n in events if kind == "log"), events


def test_tags_past_the_token_limit_are_detected_by_the_truncating_tokenizer():
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {f"w{i}": i for i in range(5)} | {"[UNK]": 5}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(256)
    assert not tok.encode("w1 w2 w3").overflowing
    assert tok.encode(" ".join(["w1"] * 300)).overflowing


def test_a_cpu_run_frees_another_checkpoint_before_it_measures(cpu_run, monkeypatch):
    run, _events, loaded = cpu_run
    cache = {"key": ("other.safetensors", "cpu", "x"), "components": object()}
    monkeypatch.setattr(engine, "process_bytes", lambda: 20 * GIB if cache else 3 * GIB)
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=1 * GIB, weights_bytes=14 * GIB, cache=cache)
    assert loaded and cache == {}


def test_a_cpu_run_with_unreadable_memory_figures_runs_and_says_what_was_not_checked(cpu_run, monkeypatch):
    run, events, loaded = cpu_run
    monkeypatch.setattr(engine, "process_bytes", lambda: None)
    with pytest.raises(RuntimeError, match="stop after the load"):
        run(commit=None, weights_bytes=14 * GIB)
    notes = [data for kind, data in events if kind == "log"]
    assert loaded and any("memory check was not run" in n for n in notes), notes
    assert any("counts the weights and the decode only" in n for n in notes), notes


def test_a_denied_memory_read_is_none_and_not_an_error(monkeypatch):
    psutil = pytest.importorskip("psutil")

    def denied(*a, **k):
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, "Process", denied)
    monkeypatch.setattr(psutil, "virtual_memory", denied)
    assert engine.process_bytes() is None and engine.ram_available() is None
