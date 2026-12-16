# SPDX-License-Identifier: AGPL-3.0-or-later
"""The margin below the Windows video memory budget a backend holds is handed
to the backend built for a reload and to the factory's GGUF backend, and only
ever rises."""

from types import SimpleNamespace

from localm.inference.backends.gguf import GgufBackend

MIB = 1024 ** 2


def test_a_reload_keeps_the_margin_the_old_backend_learned(monkeypatch):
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
    e._backend = SimpleNamespace(vram_margin=2300 * MIB)
    try:
        e._load_locked()
    except _Built:
        pass
    assert seen["vram_margin"] == 2300 * MIB


def test_the_factory_hands_the_margin_to_a_gguf_backend(tmp_path):
    from localm.inference.engine import create_backend
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = create_backend(str(f), vram_margin=2300 * MIB)
    assert isinstance(b, GgufBackend) and b.vram_margin == 2300 * MIB


def test_the_backend_keeps_the_largest_margin_raised(tmp_path, monkeypatch):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=4096)
    from localm.inference import vram_margins
    monkeypatch.setattr(vram_margins, "remember", lambda *a: True)
    assert b.vram_margin is None
    b._raise_vram_margin(2000 * MIB)
    b._raise_vram_margin(1600 * MIB)
    assert b.vram_margin == 2000 * MIB
