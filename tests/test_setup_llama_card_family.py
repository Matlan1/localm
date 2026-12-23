# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime marker records the card family a build was chosen for, and a
runtime built for another family is replaced rather than kept.

Covers the marker format (``for=<family>``), the shared comparison
(``card_family.moved_card``), the command line's keep decision
(``cli._keeps_existing_install``) and the updater's plan.
"""

from __future__ import annotations

import pytest

from localm.setup_llama import (
    _BACKEND_MARKER,
    _provisioned_backend,
    _provisioned_build,
    _provisioned_family,
    _record_provisioned_backend,
    card_family,
    cli,
)

LIB = "llama.dll"


def _raw(target, text):
    target.mkdir(parents=True, exist_ok=True)
    (target / _BACKEND_MARKER).write_text(text, encoding="utf-8")
    return target


def _installed(target, marker):
    _raw(target, marker)
    (target / LIB).write_text("x", encoding="utf-8")
    return target


@pytest.fixture
def card(monkeypatch):
    """The family the machine's card needs; set ``card.now``."""
    class _Card:
        now = "gfx120x"

    c = _Card()
    monkeypatch.setattr(card_family, "current_family", lambda backend: c.now)
    return c


# --------------------------------------------------------------------------- #
#  The marker format.                                                         #
# --------------------------------------------------------------------------- #

def test_family_is_recorded_beside_backend_and_build(tmp_path):
    _record_provisioned_backend(tmp_path, "amd-rocm", build="b1", family="gfx103x")
    assert (tmp_path / _BACKEND_MARKER).read_text(encoding="utf-8") == "amd-rocm b1 for=gfx103x\n"
    assert _provisioned_backend(tmp_path) == "amd-rocm"
    assert _provisioned_build(tmp_path) == "b1"
    assert _provisioned_family(tmp_path) == "gfx103x"


def test_family_without_a_build_is_not_read_as_the_build(tmp_path):
    _record_provisioned_backend(tmp_path, "hip", family="gfx110x")
    assert _provisioned_build(tmp_path) is None
    assert _provisioned_family(tmp_path) == "gfx110x"


def test_an_old_marker_has_no_family(tmp_path):
    _raw(tmp_path, "amd-rocm b1\n")
    assert _provisioned_family(tmp_path) is None
    assert _provisioned_build(tmp_path) == "b1"


def test_a_rewrite_for_the_same_backend_keeps_the_family(tmp_path):
    _record_provisioned_backend(tmp_path, "amd-rocm", build="b1", family="gfx103x")
    _record_provisioned_backend(tmp_path, "amd-rocm", build="b1+cpu")
    assert _provisioned_family(tmp_path) == "gfx103x"


def test_a_rewrite_for_another_backend_drops_the_family(tmp_path):
    _record_provisioned_backend(tmp_path, "amd-rocm", build="b1", family="gfx103x")
    _record_provisioned_backend(tmp_path, "vulkan", build="b2")
    assert _provisioned_family(tmp_path) is None


# --------------------------------------------------------------------------- #
#  The shared comparison.                                                     #
# --------------------------------------------------------------------------- #

def test_a_recorded_other_family_is_a_moved_card(tmp_path, card):
    _installed(tmp_path, "amd-rocm b1 for=gfx103x\n")
    assert card_family.moved_card(tmp_path, "amd-rocm") == ("gfx103x", "gfx120x")


def test_the_same_family_is_kept(tmp_path, card):
    _installed(tmp_path, "amd-rocm b1 for=gfx120x\n")
    assert card_family.moved_card(tmp_path, "amd-rocm") is None


def test_a_backend_that_does_not_depend_on_the_card_is_never_moved(tmp_path, card):
    _installed(tmp_path, "vulkan b1 for=gfx103x\n")
    assert card_family.moved_card(tmp_path, "vulkan") is None


def test_an_unreadable_card_keeps_the_install(tmp_path, card):
    card.now = ""
    _installed(tmp_path, "amd-rocm b1 for=gfx103x\n")
    assert card_family.moved_card(tmp_path, "amd-rocm") is None


def test_an_old_amd_marker_is_answered_from_the_kernel_targets(tmp_path, card, monkeypatch):
    _installed(tmp_path, "amd-rocm b1\n")
    monkeypatch.setattr(card_family, "runtime_kernel_targets", lambda d: {"gfx1030"})
    moved = card_family.moved_card(tmp_path, "amd-rocm")
    assert moved is not None and moved[1] == "gfx120x" and moved[0] != "gfx120x"
    monkeypatch.setattr(card_family, "runtime_kernel_targets",
                        lambda d: {"gfx1030", "gfx1201"})
    assert card_family.moved_card(tmp_path, "amd-rocm") is None


def test_an_old_amd_marker_with_unreadable_files_is_kept(tmp_path, card, monkeypatch):
    _installed(tmp_path, "amd-rocm b1\n")
    monkeypatch.setattr(card_family, "runtime_kernel_targets", lambda d: None)
    assert card_family.moved_card(tmp_path, "amd-rocm") is None


def test_an_old_cuda_marker_is_answered_from_the_cudart_library(tmp_path, card):
    card.now = "cuda-13"
    _installed(tmp_path, "cuda b1\n")
    (tmp_path / "cudart64_12.dll").write_text("x", encoding="utf-8")
    assert card_family.moved_card(tmp_path, "cuda") == ("cuda-12", "cuda-13")
    (tmp_path / "cudart64_13.dll").write_text("x", encoding="utf-8")
    assert card_family.moved_card(tmp_path, "cuda") is None


def test_a_recorded_cuda_line_is_compared(tmp_path, card):
    card.now = "cuda-13"
    _installed(tmp_path, "cuda b1 for=cuda-12\n")
    assert card_family.moved_card(tmp_path, "cuda") == ("cuda-12", "cuda-13")


# --------------------------------------------------------------------------- #
#  The command line.                                                          #
# --------------------------------------------------------------------------- #

def _keeps(target, backend="auto"):
    return cli._keeps_existing_install(target, LIB, backend, False, True)


@pytest.fixture
def kept_path_quiet(monkeypatch):
    monkeypatch.setattr(cli, "_vc_runtime_for_kept_install", lambda *a, **k: None)
    monkeypatch.setattr(cli._sl, "_ensure_importable", lambda: None)
    monkeypatch.setattr(cli, "_release_build_when_stale", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_refuse_when_net_off", lambda: None)


def test_a_runtime_for_another_family_is_reprovisioned(tmp_path, card, kept_path_quiet, capsys):
    _installed(tmp_path, "amd-rocm b1 for=gfx103x\n")
    assert _keeps(tmp_path) is False
    out = capsys.readouterr().out
    assert "Already provisioned" not in out
    assert "made for RX 6000 cards" in " ".join(out.split())
    assert "needs the one for RX 9000 cards" in " ".join(out.split())


def test_a_runtime_for_the_same_family_is_kept(tmp_path, card, kept_path_quiet, capsys):
    _installed(tmp_path, "amd-rocm b1 for=gfx120x\n")
    assert _keeps(tmp_path) is True
    assert "Already provisioned" in capsys.readouterr().out


def test_an_old_marker_of_the_same_card_is_kept(tmp_path, card, kept_path_quiet, capsys):
    _installed(tmp_path, "vulkan b1\n")
    assert _keeps(tmp_path) is True


def test_a_different_explicit_backend_is_not_reported_as_a_moved_card(
        tmp_path, card, kept_path_quiet, capsys):
    _installed(tmp_path, "amd-rocm b1 for=gfx103x\n")
    assert _keeps(tmp_path, "vulkan") is False
    assert "built for" not in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  The updater.                                                               #
# --------------------------------------------------------------------------- #

def test_the_updater_plan_reprovisions_a_moved_card(tmp_path, card, monkeypatch):
    from localm import updater_runtime as ur
    from localm.setup_llama import versions
    lib = tmp_path / "lib"
    _installed(lib, "amd-rocm b1 for=gfx103x\n")
    monkeypatch.setattr(ur, "runtime_lib", lambda root: lib)
    monkeypatch.setattr(ur, "staged_pins", lambda root: {"rocm_build": "b9", "pinned_tag": "b9"})
    monkeypatch.setattr(versions, "runtime_target", lambda *a, **k: ("b9", "release"))
    plan = ur.plan(tmp_path, tmp_path)
    assert plan["reprovision"] is True
    assert "made for RX 6000 cards" in plan["note"]
