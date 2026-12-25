# SPDX-License-Identifier: AGPL-3.0-or-later
"""Permission-gated, NON-PERSISTENT network-policy override for the two
prerequisite model downloads (the embedding model and the Whisper STT model).

The properties pinned here, most important first:

1. net_mode=off is the DEFAULT floor: even the explicit allow_download=True
   authorization refuses under off, on every surface (voice prefetch, the voice
   download route, the embedding download route), UNLESS the owner has set
   net_allow_model_downloads (admin_only, default False - see
   test_off_but_downloads_allowed_bypasses and
   test_embedder_off_but_downloads_allowed_bypasses below). The bypass rule is
   bypass-ASK-respect-OFF, never bypass-both - net_allow_model_downloads is the
   one deliberate, explicit exception to "never bypass-both".
2. The one-time authorization cannot persist BY CONSTRUCTION: the whole
   download flow leaves config.json byte-identical and never calls
   update_config. Asserted on the DATA (the file, the spy) before any status
   code.
3. bypass-ask: allow_download=True downloads under net_mode=ask, while the
   IMPLICIT paths do not - the transcribe worker is dispatched with
   local_files_only=True whenever the policy did not authorize a download, so
   the child process is structurally unable to fetch.
4. The block reason is always surfaced (stt_available / voice_status reason,
   the can_download flags), never a silent degrade.
5. The bypass is scope-gated on config:write - the same scope that could
   change net_mode itself; a key without it gets a 403 and no download.
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import huggingface_hub

from localm import voice
from tests._net_config import set_config

OWNER_KEY = "owner-admin-key-f1-net-override"

_REAL_FIND_SPEC = importlib.util.find_spec


def _fake_faster_whisper_present(monkeypatch):
    """Pretend the faster-whisper package is importable WITHOUT importing it
    (CI installs [dev,rag], not [voice], so the real find_spec answers None
    there and these policy tests would silently test the wrong branch)."""
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a, **kw: (object() if name == "faster_whisper"
                                else _REAL_FIND_SPEC(name, *a, **kw)))


def _voice_cfg(monkeypatch, tmp_path, net_mode: str, model: str = "base"):
    """Isolated home + a controlled config for the pure voice-policy tests."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    set_config(monkeypatch, lambda: {"voice_stt_model": model, "net_mode": net_mode})


_FAKE_MODEL_BYTES = b"\x00"


@pytest.fixture(autouse=True)
def _public_addresses_need_no_dns(monkeypatch):
    """check_url resolves the host; these tests run with no network."""
    monkeypatch.setattr("localm.netpolicy._check_public_address", lambda host: None)


@pytest.fixture(autouse=True)
def _pin_whisper_to_fake_bytes(monkeypatch):
    """The Whisper models are pinned to the sha256 of the real model.bin; these
    tests lay down fake bytes, so pin each to the digest of those."""
    import hashlib
    digest = hashlib.sha256(_FAKE_MODEL_BYTES).hexdigest()
    monkeypatch.setattr(voice, "_STT_PINS", {
        repo: (commit, digest) for repo, (commit, _) in voice._STT_PINS.items()})


def _lay_whisper_snapshot(name: str = "base") -> None:
    """Materialise the cached-model layout the probe (and the worker) read, at
    the pinned commit. Reads stt_cache_dir() live, so it follows the test's
    LOCALM_HOME."""
    commit = voice._STT_PINS[f"Systran/faster-whisper-{name}"][0]
    snap = (voice.stt_cache_dir()
            / f"models--Systran--faster-whisper-{name}" / "snapshots" / commit)
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model.bin").write_bytes(_FAKE_MODEL_BYTES)


def _snapshot_spy(monkeypatch, *, create: bool = False):
    """Replace huggingface_hub.snapshot_download with a recorder. With
    ``create`` it also lays down the snapshot, so the post-download honesty
    check in prefetch_stt_model sees a real model.bin."""
    calls = []

    def _fake(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if create:
            name = repo_id.split("/", 1)[1].replace("faster-whisper-", "")
            _lay_whisper_snapshot(name)
        return "unused"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake)
    return calls


# --------------------------------------------------------------------------- #
#  1. prefetch_stt_model: bypass-ask-respect-off, one call = one authorization #
# --------------------------------------------------------------------------- #

def _pin_known_models_to_fake_bytes(monkeypatch, content=b"GGUF"):
    """The known embedding models are pinned to the sha256 of the real file; these
    tests download fake bytes, so pin each to the digest of *content*."""
    import hashlib

    from localm.inference import embedder
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(embedder, "_EMBEDDING_PINS", {
        key: (revision, digest) for key, (revision, _) in embedder._EMBEDDING_PINS.items()})


class TestPrefetchPolicy:
    def test_off_beats_explicit_consent(self, monkeypatch, tmp_path):
        """THE property: net_mode=off refuses even allow_download=True, by
        DEFAULT. If this ever goes green while the spy recorded a call, either
        the kill switch has an unintended bypass, or net_allow_model_downloads
        leaked into this config - _voice_cfg's dict never sets it, so .get(...,
        False) must resolve False here."""
        _voice_cfg(monkeypatch, tmp_path, "off")
        calls = _snapshot_spy(monkeypatch)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert calls == [], "off must mean NO network call, even authorized"
        assert ok is False
        assert "net_mode=off" in reason

    def test_off_but_downloads_allowed_bypasses(self, monkeypatch, tmp_path):
        """net_allow_model_downloads exempts an explicit prefetch from the off
        floor. Asserted on the spy (a real call happened), the same discipline
        as its sibling above."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        set_config(monkeypatch, lambda: {"voice_stt_model": "base", "net_mode": "off",
                     "net_allow_model_downloads": True})
        calls = _snapshot_spy(monkeypatch, create=True)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert len(calls) == 1, "the override must let the real download through"
        assert (ok, reason) == (True, "")

    def test_ask_without_consent_refuses_with_reason(self, monkeypatch, tmp_path):
        _voice_cfg(monkeypatch, tmp_path, "ask")
        calls = _snapshot_spy(monkeypatch)
        ok, reason = voice.prefetch_stt_model()          # policy default
        assert calls == []
        assert ok is False
        assert "net_mode=ask" in reason and "download" in reason.lower()

    def test_ask_with_consent_downloads_once(self, monkeypatch, tmp_path):
        _voice_cfg(monkeypatch, tmp_path, "ask")
        calls = _snapshot_spy(monkeypatch, create=True)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert len(calls) == 1
        repo, kwargs = calls[0]
        assert repo == "Systran/faster-whisper-base"
        # containment: the download lands in localm's own cache dir.
        assert kwargs.get("cache_dir") == str(voice.stt_cache_dir())
        assert (ok, reason) == (True, "")
        assert voice.stt_model_cached() == (True, "base")

    def test_allow_auto_downloads_without_consent(self, monkeypatch, tmp_path):
        _voice_cfg(monkeypatch, tmp_path, "allow")
        calls = _snapshot_spy(monkeypatch, create=True)
        ok, _ = voice.prefetch_stt_model()               # policy default
        assert len(calls) == 1
        assert ok is True

    def test_already_cached_never_touches_the_network(self, monkeypatch, tmp_path):
        _voice_cfg(monkeypatch, tmp_path, "off")
        _lay_whisper_snapshot()
        calls = _snapshot_spy(monkeypatch)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert calls == []
        assert (ok, reason) == (True, "")

    def test_fetch_without_a_model_bin_reports_failure(self, monkeypatch, tmp_path):
        """Rule 5: a download that 'succeeded' without producing a loadable
        snapshot must not report success."""
        _voice_cfg(monkeypatch, tmp_path, "allow")
        calls = _snapshot_spy(monkeypatch, create=False)   # fetches nothing
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert len(calls) == 1
        assert ok is False
        assert "model.bin" in reason

    def test_authorization_never_reaches_config(self, monkeypatch, tmp_path):
        """Non-persistable BY CONSTRUCTION: the whole prefetch path never calls
        update_config, and the config file's bytes are untouched."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps(
            {"voice_stt_model": "base", "net_mode": "ask"}), encoding="utf-8")
        monkeypatch.setattr(_cfg, "CONFIG_FILE", cfg_file)
        writes = []
        monkeypatch.setattr(_cfg, "update_config",
                            lambda *a, **kw: writes.append(a))
        before = cfg_file.read_bytes()
        _snapshot_spy(monkeypatch, create=True)
        ok, _ = voice.prefetch_stt_model(allow_download=True)
        assert cfg_file.read_bytes() == before, \
            "the one-time authorization leaked into config.json"
        assert writes == [], "the prefetch path must never call update_config"
        assert ok is True


# --------------------------------------------------------------------------- #
#  2. stt_available surfaces the real reason                                   #
# --------------------------------------------------------------------------- #

class TestSttAvailableReasons:
    def test_cached_is_available(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "off")
        _lay_whisper_snapshot()
        assert voice.stt_available() == (True, "")

    def test_uncached_allow_is_available(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "allow")
        assert voice.stt_available() == (True, "")

    def test_uncached_ask_reports_the_policy(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "ask")
        ok, reason = voice.stt_available()
        assert ok is False
        assert "net_mode=ask" in reason
        assert "base" in reason                     # names the model

    def test_uncached_off_reports_the_kill_switch(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "off")
        ok, reason = voice.stt_available()
        assert ok is False
        assert "net_mode=off" in reason

    def test_missing_package_still_reported_first(self, monkeypatch, tmp_path):
        _voice_cfg(monkeypatch, tmp_path, "allow")
        monkeypatch.setattr(
            importlib.util, "find_spec",
            lambda name, *a, **kw: (None if name == "faster_whisper"
                                    else _REAL_FIND_SPEC(name, *a, **kw)))
        ok, reason = voice.stt_available()
        assert ok is False
        assert "faster-whisper" in reason


# --------------------------------------------------------------------------- #
#  3. transcribe dispatch: the worker executes the parent's policy decision    #
# --------------------------------------------------------------------------- #

class TestTranscribeDispatchPolicy:
    def _capture_dispatch(self, monkeypatch, response=("ok", "hello")):
        sent = []

        class _FakeQ:
            def put(self, msg):
                sent.append(msg)

            def get(self, timeout=None):
                return response

        monkeypatch.setattr(voice, "_ensure_worker", lambda: None)
        monkeypatch.setattr(voice, "_proc",
                            types.SimpleNamespace(is_alive=lambda: True))
        monkeypatch.setattr(voice, "_req_q", _FakeQ())
        monkeypatch.setattr(voice, "_resp_q", _FakeQ())
        return sent

    def test_uncached_ask_dispatches_offline_only(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "ask")
        sent = self._capture_dispatch(monkeypatch)
        assert voice.transcribe_bytes(b"blob") == "hello"
        assert sent[0][4] is True, \
            "ask must dispatch local_files_only=True (no download in the child)"

    def test_uncached_allow_dispatches_with_download(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "allow")
        sent = self._capture_dispatch(monkeypatch)
        voice.transcribe_bytes(b"blob")
        assert sent[0][4] is False, \
            "allow is the one mode where first use may download"

    def test_cached_loads_offline_even_under_allow(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "allow")
        _lay_whisper_snapshot()
        sent = self._capture_dispatch(monkeypatch)
        voice.transcribe_bytes(b"blob")
        assert sent[0][4] is True, \
            "a cached model must load with no network access at all"

    def test_blocked_load_failure_reports_the_policy(self, monkeypatch, tmp_path):
        """When the policy refused the download and the offline load then
        fails, the error is the POLICY reason (code download-blocked), not a
        mysterious loader message."""
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "ask")
        self._capture_dispatch(monkeypatch,
                               response=("error", "load", "no local snapshot"))
        with pytest.raises(voice.VoiceError) as ei:
            voice.transcribe_bytes(b"blob")
        assert ei.value.code == "download-blocked"
        assert "net_mode=ask" in str(ei.value)
        assert "no local snapshot" in str(ei.value)   # loader detail kept

    def test_allow_load_failure_stays_a_load_error(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        _voice_cfg(monkeypatch, tmp_path, "allow")
        self._capture_dispatch(monkeypatch,
                               response=("error", "load", "corrupt file"))
        with pytest.raises(voice.VoiceError) as ei:
            voice.transcribe_bytes(b"blob")
        assert ei.value.code == "load"


# --------------------------------------------------------------------------- #
#  App fixtures for the route-level tests (real auth, real keys)               #
# --------------------------------------------------------------------------- #

def _isolated_home(tmp_path, monkeypatch):
    import localm.config as cfg
    home = tmp_path / ".localm"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    (home / "config.json").write_text(
        json.dumps({"net_mode": "ask"}), encoding="utf-8")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    return home


def _join_prefetch_threads():
    for t in threading.enumerate():
        if t.name == voice.PREFETCH_THREAD_NAME:
            t.join(timeout=10)


@pytest.fixture
def voice_client(tmp_path, monkeypatch):
    """The voice plugin on a real auth-enforcing app: an owner key plus a
    voice-only key and a voice+config:write key. install() fires on_install,
    whose prefetch is stubbed and whose thread is JOINED before yielding, so it
    cannot outlive the monkeypatch scope (see the voice_app fixture note in
    test_gui.py)."""
    home = _isolated_home(tmp_path, monkeypatch)
    import localm.voice as _voice
    hook_calls = []
    hook_names = []
    monkeypatch.setattr(
        _voice, "prefetch_stt_model",
        lambda allow_download=None, name=None, tqdm_class=None: (
            hook_calls.append(allow_download)
            or hook_names.append(name)
            or (False, "stubbed")))
    from localm import auth
    voice_only = auth.create_key("mic", ["voice"], allow_privileged=True)["key"]
    voice_writer = auth.create_key(
        "micadmin", ["voice", "config:write"], allow_privileged=True)["key"]
    from localm.inference.http_server import create_app
    app = create_app(None)
    from localm.plugins.engine import PluginManager
    PluginManager(app, external_root=tmp_path / "noplugins").install("voice")
    _join_prefetch_threads()
    with TestClient(app) as c:
        yield types.SimpleNamespace(c=c, home=home, voice_only=voice_only,
                                    voice_writer=voice_writer,
                                    hook_calls=hook_calls, hook_names=hook_names,
                                    app=app)


def _hdr(key):
    return {"Authorization": f"Bearer {key}"}


def _wait_job(app, job_id, timeout=30.0):
    job = app.state.jobs.get(job_id)
    assert job is not None
    deadline = time.monotonic() + timeout
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    return job


# --------------------------------------------------------------------------- #
#  4. voice routes                                                             #
# --------------------------------------------------------------------------- #

class TestVoiceRoutes:
    def test_on_install_prefetches_with_one_time_consent(self, voice_client):
        """Installing the plugin is the user's explicit action: the hook runs
        prefetch with allow_download=True (bypass-ask), exactly once, on the
        named background thread the fixture joined."""
        assert voice_client.hook_calls == [True]

    def test_status_reports_reason_and_can_download(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get("/api/voice/status",
                                  headers=_hdr(OWNER_KEY)).json()
        assert body["available"] is False
        assert "net_mode=ask" in body["reason"]
        assert body["model_cached"] is False
        assert body["can_download"] is True          # owner may authorize

    def test_status_withholds_download_offer_without_scope(self, voice_client,
                                                           monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get(
            "/api/voice/status", headers=_hdr(voice_client.voice_only)).json()
        assert body["available"] is False
        assert body["can_download"] is False

    def test_status_offers_download_to_config_write_key(self, voice_client,
                                                        monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get(
            "/api/voice/status", headers=_hdr(voice_client.voice_writer)).json()
        assert body["can_download"] is True

    def test_status_never_offers_download_under_off(self, voice_client,
                                                    monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        body = voice_client.c.get("/api/voice/status",
                                  headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is False
        assert "net_mode=off" in body["reason"]

    def test_status_offers_download_under_off_when_downloads_allowed(
            self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        update_config(lambda c: c.__setitem__("net_allow_model_downloads", True))
        body = voice_client.c.get("/api/voice/status",
                                  headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is True

    def test_download_route_403_without_config_write(self, voice_client):
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(voice_client.voice_only))
        assert r.status_code == 403
        assert "config:write" in r.text

    def test_download_route_409_under_off_even_for_owner(self, voice_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(OWNER_KEY))
        assert r.status_code == 409
        assert "net_mode=off" in r.text

    def test_download_route_200_under_off_when_downloads_allowed(self, voice_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        update_config(lambda c: c.__setitem__("net_allow_model_downloads", True))
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(OWNER_KEY))
        assert r.status_code == 200, r.text

    def test_download_route_runs_one_authorized_job_persists_nothing(
            self, voice_client):
        cfg_file = voice_client.home / "config.json"
        before = cfg_file.read_bytes()
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(voice_client.voice_writer))
        assert r.status_code == 200, r.text
        job = _wait_job(voice_client.app, r.json()["job_id"])
        # hook_calls[0] is the on_install prefetch; the route adds exactly one
        # more explicit (allow_download=True) authorization.
        assert voice_client.hook_calls == [True, True]
        assert cfg_file.read_bytes() == before, \
            "the download flow must leave config.json byte-identical"
        # The EFFECTIVE mode, not the raw file: config persistence stores only
        # the delta from defaults (_user_delta), so "ask" - the default - never
        # appears as a literal key.
        from localm.config import load_config
        assert load_config()["net_mode"] == "ask"
        # The stubbed prefetch reports failure, so the job status is "failed".
        assert job.status == "failed"

    def test_download_route_job_fetches_the_model_named_at_the_request(
            self, voice_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("voice_stt_model", "small"))
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(OWNER_KEY))
        assert r.status_code == 200, r.text
        assert r.json()["model"] == "small"
        _wait_job(voice_client.app, r.json()["job_id"])
        assert voice_client.hook_names[-1] == "small"

    def test_download_route_short_circuits_when_cached(self, voice_client,
                                                       monkeypatch):
        import localm.voice as _voice
        monkeypatch.setattr(_voice, "stt_model_cached", lambda: (True, "base"))
        r = voice_client.c.post("/api/voice/model/download",
                                headers=_hdr(OWNER_KEY))
        assert r.status_code == 200
        assert r.json()["status"] == "already_cached"


# --------------------------------------------------------------------------- #
#  5. embedding routes                                                         #
# --------------------------------------------------------------------------- #

@pytest.fixture
def rag_client(tmp_path, monkeypatch):
    """The rag plugin on a real auth-enforcing app (mirrors rag_app_env in
    test_config_admin_gating.py) plus a rag-only and a rag+config:write key."""
    home = _isolated_home(tmp_path, monkeypatch)
    from localm import auth
    rag_only = auth.create_key("ragbot", ["rag"], allow_privileged=True)["key"]
    rag_writer = auth.create_key(
        "ragadmin", ["rag", "config:write"], allow_privileged=True)["key"]
    from localm.inference.embedder import reset_embedder
    reset_embedder()
    from localm.inference.http_server import create_app
    app = create_app(None)
    from localm.plugins.engine import PluginManager
    PluginManager(app, external_root=tmp_path / "noplugins").install("rag")
    with TestClient(app) as c:
        yield types.SimpleNamespace(c=c, home=home, rag_only=rag_only,
                                    rag_writer=rag_writer, app=app)
    reset_embedder()


class TestEmbeddingRoutes:
    def test_status_reports_can_download(self, rag_client):
        body = rag_client.c.get("/api/rag/embedding",
                                headers=_hdr(OWNER_KEY)).json()
        assert body["installed"] is False
        assert body["can_download"] is True

    def test_status_withholds_download_offer_without_scope(self, rag_client):
        body = rag_client.c.get("/api/rag/embedding",
                                headers=_hdr(rag_client.rag_only)).json()
        assert body["installed"] is False
        assert body["can_download"] is False

    def test_status_never_offers_download_under_off(self, rag_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        body = rag_client.c.get("/api/rag/embedding",
                                headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is False

    def test_status_offers_download_under_off_when_downloads_allowed(self, rag_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        update_config(lambda c: c.__setitem__("net_allow_model_downloads", True))
        body = rag_client.c.get("/api/rag/embedding",
                                headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is True

    def test_download_route_403_without_config_write(self, rag_client):
        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(rag_client.rag_only))
        assert r.status_code == 403
        assert "config:write" in r.text

    def test_download_route_409_under_off_even_for_owner(self, rag_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(OWNER_KEY))
        assert r.status_code == 409
        assert "net_mode=off" in r.text

    def test_download_route_200_under_off_when_downloads_allowed(
            self, rag_client, monkeypatch):
        """The route's own redundant pre-check (ahead of resolve_embedding_
        model_path's inner one) honours the override too."""
        from localm.inference.embedder import (
            DEFAULT_EMBEDDING_MODEL, KNOWN_EMBEDDING_MODELS, _embeddings_dir)
        _repo, filename = KNOWN_EMBEDDING_MODELS[DEFAULT_EMBEDDING_MODEL]
        dest = _embeddings_dir() / filename
        fetched = []

        def _fake_hf_download(repo, fname, local_dir=None, **kw):
            fetched.append((repo, fname))
            target = (dest.parent if local_dir is None else Path(local_dir)) / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return str(target)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
        _pin_known_models_to_fake_bytes(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        update_config(lambda c: c.__setitem__("net_allow_model_downloads", True))
        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(rag_client.rag_writer))
        assert r.status_code == 200, r.text
        job = _wait_job(rag_client.app, r.json()["job_id"])
        assert fetched == [(_repo, filename)]
        assert job.status == "done"

    def test_a_second_press_gets_the_running_download_and_a_late_stop_leaves_it_done(
            self, rag_client, monkeypatch):
        import threading
        go_on = threading.Event()

        def _slow_hf_download(_repo, fname, local_dir=None, **kw):
            assert go_on.wait(30)
            target = Path(local_dir) / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return str(target)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _slow_hf_download)
        _pin_known_models_to_fake_bytes(monkeypatch)

        def press(key):
            r = rag_client.c.post("/api/rag/embedding/download", headers=_hdr(key))
            assert r.status_code == 200, r.text
            return r.json()["job_id"]
        try:
            first = press(rag_client.rag_writer)
            assert press(rag_client.rag_writer) == first
            assert press(OWNER_KEY) != first
            rag_client.app.state.jobs.get(first).cancel()
        finally:
            go_on.set()
        assert _wait_job(rag_client.app, first).status in ("cancelled", "done")
        jobs = rag_client.app.state.jobs
        deadline = time.time() + 30
        while jobs.get(first).finished_at is None and time.time() < deadline:
            time.sleep(0.01)
        assert jobs.get(first).status == "done"

    def test_download_route_409_for_non_internal_model(self, rag_client):
        from localm.config import update_config
        update_config(lambda c: c.__setitem__(
            "embedding_model", str(rag_client.home / "x.gguf")))
        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(OWNER_KEY))
        assert r.status_code == 409
        assert "internal" in r.text

    def test_download_route_fetches_under_ask_persists_nothing(
            self, rag_client, monkeypatch):
        """End to end under net_mode=ask: the explicit route fetches the model
        (config:write key), and NOTHING lands in config - the file is
        byte-identical and net_mode is still ask."""
        from localm.inference.embedder import (
            DEFAULT_EMBEDDING_MODEL, KNOWN_EMBEDDING_MODELS, _embeddings_dir)
        _repo, filename = KNOWN_EMBEDDING_MODELS[DEFAULT_EMBEDDING_MODEL]
        dest = _embeddings_dir() / filename
        fetched = []

        def _fake_hf_download(repo, fname, local_dir=None, **kw):
            fetched.append((repo, fname))
            target = (dest.parent if local_dir is None else Path(local_dir)) / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return str(target)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
        _pin_known_models_to_fake_bytes(monkeypatch)
        cfg_file = rag_client.home / "config.json"
        before = cfg_file.read_bytes()

        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(rag_client.rag_writer))
        assert r.status_code == 200, r.text
        job = _wait_job(rag_client.app, r.json()["job_id"])
        assert dest.is_file(), "the model must actually land on disk"
        assert fetched == [(_repo, filename)]
        assert cfg_file.read_bytes() == before, \
            "the download flow must leave config.json byte-identical"
        # Effective value, not the raw file key - "ask" is the default, and the
        # config store persists only the delta from defaults.
        from localm.config import load_config
        assert load_config()["net_mode"] == "ask"
        assert job.status == "done"
        # And the status flips without any config change:
        body = rag_client.c.get("/api/rag/embedding",
                                headers=_hdr(OWNER_KEY)).json()
        assert body["installed"] is True
        assert body["can_download"] is False

    def test_embedder_off_beats_explicit_consent_at_the_inner_layer(
            self, tmp_path, monkeypatch):
        """The embedder-side twin of the voice off-floor test, pinned at
        _download_known itself: allow_download=True (the explicit consent the
        download route AND the existing change-model route pass) still refuses
        under net_mode=off, by DEFAULT. This inner layer is what keeps the
        floor in place even if a future route forgets its own off pre-check;
        net_allow_model_downloads (see the sibling test below) is the one
        deliberate way past it."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        set_config(monkeypatch, lambda: {"net_mode": "off"})
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        from localm.inference import embedder as emb
        emb.reset_embedder()
        fetched = []
        monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                            lambda *a, **kw: fetched.append(a))
        try:
            path = emb.resolve_embedding_model_path(allow_download=True)
            assert fetched == [], "off must mean NO network call, even authorized"
            assert path is None
            assert "network is off" in (emb.last_error() or "")
        finally:
            emb.reset_embedder()

    def test_embedder_off_but_downloads_allowed_bypasses(self, tmp_path, monkeypatch):
        """net_allow_model_downloads exempts an explicit embedding-model fetch
        from the off floor, at the same inner layer the test above pins."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        set_config(monkeypatch, lambda: {"net_mode": "off", "net_allow_model_downloads": True})
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        from localm.inference import embedder as emb
        emb.reset_embedder()
        fetched = []

        def _fake_download(repo, filename, local_dir=None, **kw):
            fetched.append((repo, filename))
            target = Path(local_dir) / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return str(target)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
        _pin_known_models_to_fake_bytes(monkeypatch)
        try:
            path = emb.resolve_embedding_model_path(allow_download=True)
            assert len(fetched) == 1, "the override must let the real fetch through"
            assert path is not None and Path(path).is_file()
        finally:
            emb.reset_embedder()

    def test_lazy_resolve_fetches_the_pinned_model_only_under_allow(self, tmp_path, monkeypatch):
        """The lazy resolve that memory and RAG use downloads nothing under
        net_mode=ask (the default) and, under allow, downloads the missing known
        embedding model on first use."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        from localm.inference import embedder as emb
        repo, filename = emb.KNOWN_EMBEDDING_MODELS[emb.DEFAULT_EMBEDDING_MODEL]
        fetched = []

        def _fake_hf_download(repo_id, fname, local_dir=None, **kw):
            fetched.append((repo_id, fname))
            target = Path(local_dir) / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"GGUF")
            return str(target)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_hf_download)
        _pin_known_models_to_fake_bytes(monkeypatch)
        try:
            set_config(monkeypatch, lambda: {"net_mode": "ask"})
            emb.reset_embedder()
            assert emb.resolve_embedding_model_path() is None
            assert fetched == []

            set_config(monkeypatch, lambda: {"net_mode": "allow"})
            emb.reset_embedder()
            got = emb.resolve_embedding_model_path()
            assert fetched == [(repo, filename)]
            assert got is not None and Path(got).name == filename and Path(got).is_file()
        finally:
            emb.reset_embedder()

    def test_off_refuses_and_a_probe_only_reports_not_present(self, tmp_path, monkeypatch):
        """net_mode=off still refuses the lazy fetch with its own reason; a
        filesystem-only probe (allow_download=False) under ask records only that
        the model is not present yet and downloads nothing."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        from localm.inference import embedder as emb
        fetched = []
        monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                            lambda *a, **k: fetched.append(a) or None)
        try:
            set_config(monkeypatch, lambda: {"net_mode": "off"})
            emb.reset_embedder()
            assert emb.resolve_embedding_model_path() is None
            off_reason = emb.last_error()
            assert off_reason is not None and "net_mode=off" in off_reason

            set_config(monkeypatch, lambda: {"net_mode": "ask"})
            emb.reset_embedder()
            assert emb.resolve_embedding_model_path(allow_download=False) is None
            assert "not auto-downloading (net_mode=ask)" in (emb.last_error() or "")
            assert fetched == []
        finally:
            emb.reset_embedder()

    def test_first_use_under_off_does_not_use_up_the_download_attempt(
            self, tmp_path, monkeypatch):
        """get_embedder() under net_mode=off only checks the disk; after a switch
        to allow the next call still makes its one first-use download attempt."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        from localm.inference import embedder as emb
        calls = []
        monkeypatch.setattr(emb, "resolve_embedding_model_path",
                            lambda allow_download=None, **k: calls.append(allow_download))
        try:
            set_config(monkeypatch, lambda: {"net_mode": "off"})
            emb.reset_embedder()
            assert emb.get_embedder() is None
            assert calls == [False]

            calls.clear()
            set_config(monkeypatch, lambda: {"net_mode": "allow"})
            assert emb.get_embedder() is None
            assert calls == [False, None]
        finally:
            emb.reset_embedder()

    def test_a_probe_keeps_the_off_reason_and_a_failed_download_reason(
            self, tmp_path, monkeypatch):
        """A filesystem-only probe under net_mode=off records off's own reason,
        and under allow it leaves the reason of a failed first-use download in
        place."""
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        import localm.config as _cfg
        monkeypatch.setattr(_cfg, "MODELS_DIR", tmp_path / "models")
        from localm.inference import embedder as emb
        fetched = []
        monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                            lambda *a, **k: fetched.append(a) or None)
        try:
            set_config(monkeypatch, lambda: {"net_mode": "off"})
            emb.reset_embedder()
            assert emb.resolve_embedding_model_path(allow_download=False) is None
            assert "net_mode=off" in (emb.last_error() or "")

            set_config(monkeypatch, lambda: {"net_mode": "allow"})
            emb.reset_embedder()
            failed = "embedding model download failed: connection refused"
            monkeypatch.setattr(emb, "_TRIED_DOWNLOAD", True)
            monkeypatch.setattr(emb, "_LAST_ERROR", failed)
            assert emb.resolve_embedding_model_path(allow_download=False) is None
            assert emb.last_error() == failed
            assert fetched == []
        finally:
            emb.reset_embedder()

    def test_download_route_short_circuits_when_installed(self, rag_client,
                                                          monkeypatch):
        from localm.inference.embedder import (
            DEFAULT_EMBEDDING_MODEL, KNOWN_EMBEDDING_MODELS, _embeddings_dir)
        _repo, filename = KNOWN_EMBEDDING_MODELS[DEFAULT_EMBEDDING_MODEL]
        dest = _embeddings_dir() / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"GGUF")
        r = rag_client.c.post("/api/rag/embedding/download",
                              headers=_hdr(OWNER_KEY))
        assert r.status_code == 200
        assert r.json()["status"] == "already_installed"


# --------------------------------------------------------------------------- #
#  6. GET /api/memory's can_download_embedder must never advertise an action  #
#     the rag PLUGIN's own mount-level gate would refuse                     #
# --------------------------------------------------------------------------- #

class TestMemoryEmbedderDownloadHint:
    def test_withheld_when_rag_not_installed(self, tmp_path, monkeypatch):
        """rag is a SEPARATE, optional plugin from memory (no `requires` link
        between them). With only memory installed, POST
        /api/rag/embedding/download does not exist at all - the hint must not
        offer an action that would 404."""
        _isolated_home(tmp_path, monkeypatch)
        from localm.inference.embedder import reset_embedder
        reset_embedder()
        from localm.inference.http_server import create_app
        app = create_app(None)
        from localm.plugins.engine import PluginManager
        PluginManager(app, external_root=tmp_path / "noplugins").install("memory")
        try:
            with TestClient(app) as c:
                body = c.get("/api/memory", headers=_hdr(OWNER_KEY)).json()
                assert body["can_download_embedder"] is False
                assert body["embedder_model"] is None
                assert body["embedder_missing"] == "bge-small-en-v1.5"
                # Confirm the premise the hint must respect: the route is
                # genuinely absent, not merely unauthorized.
                r = c.post("/api/rag/embedding/download", headers=_hdr(OWNER_KEY))
                assert r.status_code == 404
        finally:
            reset_embedder()

    def test_withheld_without_the_rag_scope(self, tmp_path, monkeypatch):
        """rag installed, but a key scoped to memory+config:write (no "rag")
        hits the download route's MOUNT-level scope gate (require_scope("rag"),
        checked before the route's own config:write check ever runs) and 403s
        regardless of holding config:write. The hint must not offer this key
        an action it cannot take; an owner/rag-scoped caller is unaffected."""
        _isolated_home(tmp_path, monkeypatch)
        from localm.inference.embedder import reset_embedder
        reset_embedder()
        from localm import auth
        mem_writer = auth.create_key(
            "memadmin", ["memory", "config:write"], allow_privileged=True)["key"]
        from localm.inference.http_server import create_app
        app = create_app(None)
        from localm.plugins.engine import PluginManager
        pm = PluginManager(app, external_root=tmp_path / "noplugins")
        pm.install("memory")
        pm.install("rag")
        try:
            with TestClient(app) as c:
                body = c.get("/api/memory", headers=_hdr(mem_writer)).json()
                assert body["can_download_embedder"] is False
                assert body["embedder_model"] is None
                assert body["embedder_missing"] is None
                # Confirm the premise: this exact key really is refused there.
                r = c.post("/api/rag/embedding/download", headers=_hdr(mem_writer))
                assert r.status_code == 403
                # The owner key, which passes every scope gate, still gets it.
                owner_body = c.get("/api/memory", headers=_hdr(OWNER_KEY)).json()
                assert owner_body["can_download_embedder"] is True
                assert owner_body["embedder_model"]
        finally:
            reset_embedder()


# --------------------------------------------------------------------------- #
#  net_allow and net_deny bind the speech and embedding model downloads        #
# --------------------------------------------------------------------------- #

class TestDomainListsBindDownloads:
    @staticmethod
    def _cfg(monkeypatch, tmp_path, **lists):
        monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
        monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
        set_config(monkeypatch, lambda: {"voice_stt_model": "base", "net_mode": "allow", **lists})

    @staticmethod
    def _embedding_spy(monkeypatch):
        calls = []

        def _fake(*a, **k):
            calls.append((a, k))
            raise AssertionError("the download must not start")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake)
        return calls

    @pytest.mark.parametrize("lists,needle", [
        ({"net_deny": ["huggingface.co"]}, "net_deny"),
        ({"net_allow": ["example.com"]}, "net_allow"),
    ])
    def test_whisper_download_is_refused(self, monkeypatch, tmp_path, lists, needle):
        self._cfg(monkeypatch, tmp_path, **lists)
        calls = _snapshot_spy(monkeypatch)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert calls == [], "the list must stop the network call"
        assert ok is False
        assert needle in reason

    @pytest.mark.parametrize("lists,needle", [
        ({"net_deny": ["huggingface.co"]}, "net_deny"),
        ({"net_allow": ["example.com"]}, "net_allow"),
    ])
    def test_embedding_download_is_refused_and_reported(self, monkeypatch, tmp_path, lists, needle):
        from localm.inference import embedder
        self._cfg(monkeypatch, tmp_path, **lists)
        calls = self._embedding_spy(monkeypatch)
        got = embedder._download_known("bge", "org/repo", "m.gguf", tmp_path / "m.gguf", True)
        assert got is None
        assert calls == [], "the list must stop the network call"
        assert needle in (embedder.last_error() or "")

    def test_first_use_transcription_may_not_download_either(self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        self._cfg(monkeypatch, tmp_path, net_deny=["huggingface.co"])
        plan = voice._stt_plan(None)
        assert plan["local_files_only"] is True, "the worker would download past the list"
        assert "net_deny" in plan["blocked_reason"]

    def test_first_use_transcription_downloads_when_the_list_names_the_host(
            self, monkeypatch, tmp_path):
        _fake_faster_whisper_present(monkeypatch)
        self._cfg(monkeypatch, tmp_path, net_allow=["huggingface.co"])
        plan = voice._stt_plan(None)
        assert plan["local_files_only"] is False
        assert plan["blocked_reason"] is None

    def test_status_greys_the_mic_when_the_list_refuses_first_use(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "allow"))
        update_config(lambda c: c.__setitem__("net_deny", ["huggingface.co"]))
        body = voice_client.c.get("/api/voice/status", headers=_hdr(OWNER_KEY)).json()
        assert body["available"] is False
        assert "net_deny" in body["reason"]

    def test_a_list_naming_the_host_allows_the_download(self, monkeypatch, tmp_path):
        self._cfg(monkeypatch, tmp_path, net_allow=["huggingface.co"])
        calls = _snapshot_spy(monkeypatch, create=True)
        ok, reason = voice.prefetch_stt_model(allow_download=True)
        assert len(calls) == 1
        assert (ok, reason) == (True, "")

    def test_a_cached_model_never_consults_the_lists(self, monkeypatch, tmp_path):
        self._cfg(monkeypatch, tmp_path, net_deny=["huggingface.co"])
        _lay_whisper_snapshot()
        assert voice.prefetch_stt_model(allow_download=True) == (True, "")

    def test_status_withholds_the_offer_and_names_the_list(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_deny", ["huggingface.co"]))
        body = voice_client.c.get("/api/voice/status", headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is False
        assert "net_deny" in body["download_blocked"]

    @pytest.mark.parametrize("config", [
        {"net_deny": ["huggingface.co"]},
        {"net_allow": ["example.com"]},
    ], ids=["denied", "not_allowed"])
    def test_the_mic_reason_offers_no_download_a_list_refuses(
            self, voice_client, monkeypatch, config):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.update(config))
        body = voice_client.c.get("/api/voice/status", headers=_hdr(OWNER_KEY)).json()
        assert body["available"] is False and body["can_download"] is False
        assert body["reason"] == body["download_blocked"] != ""
        assert "one-time download" not in body["reason"]

    def test_the_mic_reason_under_net_mode_off_keeps_its_own_text(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        from localm.config import update_config
        update_config(lambda c: c.__setitem__("net_mode", "off"))
        body = voice_client.c.get("/api/voice/status", headers=_hdr(OWNER_KEY)).json()
        assert body["available"] is False and body["can_download"] is False
        assert "net_mode=off" in body["download_blocked"]
        assert "Allow model downloads" in body["reason"]
        assert "one-time download" not in body["reason"]

    def test_the_mic_reason_offers_no_download_the_scope_refuses(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get(
            "/api/voice/status", headers=_hdr(voice_client.voice_only)).json()
        assert body["available"] is False and body["can_download"] is False
        assert "config:write" in body["reason"]
        assert "one-time download" not in body["reason"]

    def test_the_mic_reason_still_offers_a_download_the_caller_can_make(
            self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get("/api/voice/status", headers=_hdr(OWNER_KEY)).json()
        assert body["can_download"] is True
        assert "one-time download" in body["reason"]

    def test_status_names_the_missing_scope(self, voice_client, monkeypatch):
        _fake_faster_whisper_present(monkeypatch)
        body = voice_client.c.get(
            "/api/voice/status", headers=_hdr(voice_client.voice_only)).json()
        assert body["can_download"] is False
        assert "config:write" in body["download_blocked"]

    def test_a_check_that_errors_is_a_refusal(self, monkeypatch):
        from localm import netpolicy

        def boom(*a, **k):
            raise RuntimeError("no config")

        monkeypatch.setattr(netpolicy, "check_url", boom)
        assert "could not be checked" in netpolicy.download_refusal("https://huggingface.co")
