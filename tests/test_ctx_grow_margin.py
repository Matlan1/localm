# SPDX-License-Identifier: AGPL-3.0-or-later
"""On Linux a growing context leaves each GPU a margin of free VRAM for what
llama.cpp takes itself while it decodes; on Windows and macOS it may take all of
the free VRAM. The gate, each GPU of a split and the context window of a model
on one GPU use the one rule (``grow_fits``)."""

import logging
import sys
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _sizing
from tests.test_ctx_grow_free_vram_gate import _backend, _free, _with_compute
from tests.test_ctx_live_ceiling import PER_TOKEN, _worker
from tests.test_ctx_live_ceiling import ram  # noqa: F401  (a fixture)
from tests.test_split_grow_per_card import _cards, _inside_the_worker, _Llm  # noqa: F401  (a fixture)
from tests.test_split_grow_per_card import _worker as _split_worker

MIB = 1024 ** 2
MARGIN = 128 * MIB
SHIPPED = _sizing.ENGINE_DECODE_BYTES


def _on(monkeypatch, platform):
    """Make the sizing module alone run as on *platform*, with a margin of 128 MiB."""
    monkeypatch.setattr(_sizing, "sys", SimpleNamespace(platform=platform, modules=sys.modules))
    monkeypatch.setattr(_sizing, "ENGINE_DECODE_BYTES", MARGIN)


@pytest.fixture
def linux(monkeypatch):
    _on(monkeypatch, "linux")


@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.setattr(_sizing.VramSizingMixin, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
    return _backend(tmp_path, per_token=1000)


@pytest.mark.parametrize("experts, width", [
    (1, 12288),      # a dense 9B, its feed-forward width
    (8, 2048),       # a 30B with 8 experts per token
    (8, 7168),       # the widest: 671B with 8 experts per token
])
def test_the_margin_holds_the_scratch_of_the_widest_batch(experts, width):
    """llama.cpp's scratch for one full batch (2048 tokens of *width* values per expert
    used, 36 bytes per 32 values) and 56 MiB of kernels and compute graphs."""
    assert 2048 * experts * width * 36 // 32 + 56 * MIB <= SHIPPED < 256 * MIB


@pytest.mark.parametrize("platform, margin", [("linux", MARGIN), ("win32", 0), ("darwin", 0)])
def test_the_rule_leaves_the_margin_on_linux_only(monkeypatch, platform, margin):
    _on(monkeypatch, platform)
    assert _sizing.grow_fits(100, 100 + margin)
    assert not _sizing.grow_fits(101, 100 + margin)


def test_a_growth_that_takes_nothing_fits_a_full_card(linux):
    assert _sizing.grow_fits(0, 0) and _sizing.grow_fits(-5, 0)


def test_the_gate_leaves_the_margin(linux, gate, monkeypatch):
    kv = 4096 * 1000
    _free(monkeypatch, kv + MARGIN - 1)
    assert gate._check_context_fit(8192, current_ctx=4096, hint=False) is False
    _free(monkeypatch, kv + MARGIN)
    assert gate._check_context_fit(8192, current_ctx=4096, hint=False) is True


def test_the_compute_buffer_growth_does_not_come_out_of_the_margin(linux, gate, monkeypatch):
    gate._llm = _with_compute(live=1_000_000, measured={8192: 1_600_000})
    _free(monkeypatch, 4096 * 1000 + 600_000 + MARGIN - 1)
    assert gate._check_context_fit(8192, current_ctx=4096, hint=False) is False
    _free(monkeypatch, 4096 * 1000 + 600_000 + MARGIN)
    assert gate._check_context_fit(8192, current_ctx=4096, hint=False) is True


def test_a_shrink_on_a_full_card_stays_in_vram(linux, gate, monkeypatch):
    _free(monkeypatch, 0)
    assert gate._check_context_fit(4096, current_ctx=8192, hint=False) is True


def test_the_log_names_the_margin_when_it_decides(linux, gate, monkeypatch, caplog):
    _free(monkeypatch, 4096 * 1000)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert gate._check_context_fit(8192, current_ctx=4096) is False
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("ctx-grow fit:"))
    warned = next(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert f"charge=4096000 margin={MARGIN} " in line and line.endswith("-> KV in system RAM")
    assert "need 0.00 GB + 0.12 GB kept free for the engine > 0.00 GB free" in warned


def test_the_warning_leaves_the_margin_out_when_the_growth_alone_is_too_large(
        linux, gate, monkeypatch, caplog):
    _free(monkeypatch, 1000)
    with caplog.at_level(logging.WARNING, logger="localm"):
        gate._check_context_fit(8192, current_ctx=4096)
    assert "need 0.00 GB > 0.00 GB free" in caplog.text


def test_every_gpu_of_a_split_keeps_the_margin(linux, monkeypatch, caplog):
    # 4096 -> 16384 cells adds 768 MiB of KV cache on each GPU.
    _cards(monkeypatch, [8000, 768 + 127])
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert _split_worker(_Llm())._check_context_fit(16384, current_ctx=4096) is False
    assert "on ROCm1 (need 0.75 GB + 0.12 GB kept free for the engine" in caplog.text
    _cards(monkeypatch, [768 + 128, 768 + 128])
    assert _split_worker(_Llm())._check_context_fit(16384, current_ctx=4096) is True


@pytest.mark.parametrize("compute", [0, 50_000])
def test_the_window_ends_where_the_gate_ends(ram, linux, tmp_path, compute):  # noqa: F811
    """The window of a card that is filling up with little RAM: the gate accepts all of it
    and refuses the next step, and the margin is still free once it is taken."""
    free = 512 * MIB
    ram["available"], ram["vram"] = 0, free
    w = _worker(tmp_path, n_ctx=8192, window=65536, measure_compute_buffer=lambda n: n * compute,
                compute_buffer_bytes=lambda: 0)
    window = w.live_context["ctx_ceiling"]
    assert window > 8192
    assert (window - 8192) * (PER_TOKEN + compute) + MARGIN <= free
    assert w._check_context_fit(window, current_ctx=8192, hint=False) is True
    if not compute:
        assert w._check_context_fit(window + 1024, current_ctx=8192, hint=False) is False


def test_a_card_with_less_than_the_margin_free_keeps_the_live_window(ram, linux, tmp_path):  # noqa: F811
    ram["available"], ram["vram"] = 0, MARGIN - 1
    assert _worker(tmp_path, n_ctx=8192, window=65536).live_context["ctx_ceiling"] == 8192
