# SPDX-License-Identifier: AGPL-3.0-or-later
"""The scheduled-jobs VRAM gate must not swallow failures silently.

runner._load_engine wrapping its whole live-engine-reuse + VRAM-gate block in a
bare `try/except Exception: pass` mutes the cause entirely. Falling through to a
fresh load when the gate cannot run is a legitimate best-effort path, but the
cause has to be surfaced - a log line is the right altitude, not silence, and
not a hard failure either.
"""

from localm.plugins.builtin.jobs import runner


class LiveEngine:
    loaded = True
    display_name = "already-loaded-other"

    def unload(self):
        pass


class FreshEngine:
    def __init__(self, path, display_name=None):
        self.display_name = display_name

    def preflight(self):
        pass

    def load(self):
        pass


def test_vram_gate_failure_is_logged_not_swallowed(monkeypatch):
    import localm.inference.http_server as hs
    monkeypatch.setattr(hs, "_engine", LiveEngine())

    # Make the VRAM probe inside the gate raise, so the block fails.
    def boom():
        raise RuntimeError("vram probe unavailable")
    monkeypatch.setattr("localm.discover.vram_capacity_joined", boom)
    monkeypatch.setattr("localm.model_manager.get_model_info",
                        lambda n: ("wanted-model.gguf", "wanted-model"))
    monkeypatch.setattr("localm.inference.engine.Engine", FreshEngine)

    calls = []
    from localm.debuglog import logger as dbg
    monkeypatch.setattr(dbg, "debug", lambda *a, **k: calls.append(a))

    eng, reused = runner._load_engine("wanted-model")

    assert isinstance(eng, FreshEngine) and reused is False
    assert calls, "the swallowed VRAM-gate failure must be logged, not silently passed"
    joined = " ".join(str(a) for a in calls).lower()
    assert "vram" in joined or "gate" in joined or "reuse" in joined
