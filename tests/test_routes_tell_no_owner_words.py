# SPDX-License-Identifier: AGPL-3.0-or-later
"""No route tells a key that is not the owner's a word of the owner's.

A fresh install holds marked words in the owner's settings, folders, credentials, keys,
chats, Knowledge and logs. Every route the app serves is asked with a smaller key, and no
answer (body, headers, the events of a job it starts) may hold one of them. The routes come
from the app and each request from its OpenAPI schema, so a new route is asked without a
change here. EXCEPTIONS holds what a route needs beyond the schema and what a key may be
told. Every program start, connection and name lookup is refused; stand-ins answer for the
models, the hub, the toolchain and a background job."""
from __future__ import annotations

import asyncio.proactor_events
import asyncio.selector_events
import json
import multiprocessing.process
import os
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import fastapi.routing
import pytest
from fastapi.testclient import TestClient

import localm
# These copy the data folder into module constants. Imported here, they hold those
# constants before a test moves the folder.
import localm.cli.models  # noqa: F401
import localm.model_manager  # noqa: F401
import localm.plugins.coder.audit  # noqa: F401
from localm import (applaunch, audit, auth, config, discover, netpolicy, runtime_location, scopes,
                    selfclient, tls, updater_runtime, voice)
from localm import model_source_credentials as credentials
from localm.inference import embedder, speech
from localm.inference import engine as engine_module
from localm.inference import http_server as hs
from localm.inference.backends.base import BaseBackend
from localm.plugins import deps, deps_task
from localm.plugins.coder import background, toolchains
from localm.plugins.coder.backends.http import HTTPBackend
from localm.plugins.coder.episodes import Episode, EpisodeStore
from localm.plugins.engine import PluginManager
from localm.plugins.gui.routes.models import packages
from localm.plugins.gui.web import attach_gui
from localm.settings_schema import CORE_FIELDS, MEDIA_PLUGIN_FIELDS, TTS_FIELDS
from tests.test_create_app_characterization import _dependency_labels, _expand

pytestmark = pytest.mark.usefixtures("close_coder_sessions")

BUILTIN_PLUGINS = Path(localm.__file__).resolve().parent / "plugins" / "builtin"
SMALLER_KEYS = {
    "top": scopes.all_known_scopes() - {scopes.ADMIN},
    "routine": scopes.all_known_scopes() - scopes.PRIVILEGED_SCOPES,
    "chat": {scopes.CHAT},
}
MEDIA = ("image", "music", "video")
LOG_NAME = "2026-01-01_1_abc_localcoder.jsonl"
B64 = "aGVsbG8="
COMFY_GRAPH = {"3": {"class_type": "KSampler", "inputs": {"seed": 1}}}
# Gate labels of a route that only the owner, or the owner of the item, may use.
OWNER_GATES = {"owner", "scope:admin", "fs_host", "_require_owner"}
# Owner settings holding text that get no marked word.
UNMARKED = {"bind_host", "llama_runtime_history", "privacy_keep", "settings_custom",
            "settings_help", "settings_view", "temp_location", "web_search_services"}
URL_SETTINGS = {"api_url", "bugreport_upload_url", "comfy_api_url", "net_search_url",
                "update_url"}


@dataclass(frozen=True)
class Row:
    why: str = ""
    send: dict | None = None     # the JSON body
    query: dict | None = None
    files: bool = False          # a multipart upload
    told: tuple = ()             # marks a smaller key may be told here,
    scope: str = ""              # if it holds this scope ("" for any key)
    stream: bool = False         # an endless stream, never asked
    unreached: bool = False      # asked, but no answer it can give here shows its work
    settings: dict | None = None  # turned on for this call


def _needs(**body):
    return Row("The schema does not say what the body needs.", send=body)


def _unreached(why, *routes, **send):
    row = Row(why, send=send or None, unreached=True)
    return {tuple(route.split()): row for route in routes}


TTS = ("tts library", "tts wasm_paths")
TTS_ROW = Row("The page loads the voice library and its WASM files from these paths, so a key "
              "with the tts scope is told them.", told=TTS)

BUILD_ROW = Row("docs/server-api.md: '| `GET /api/runtime/check` | `config:read` | The installed "
                "llama.cpp build, and whether another is available |', which names the build this "
                "install is set to.", told=("setting llama_runtime_pin",), scope=scopes.CONFIG_READ)

# What a key may be told on any route, if it holds the scope.
ANYWHERE = (
    # docs/security.md:125 "| `models:read` | See the installed models |"
    ("other model name", scopes.MODELS_READ),
)

NET_ON = {"net_mode": "allow"}
# Asked with a bug report the key made just before.
REPORT_ROUTES = ("/api/bug-report/edit", "/api/bug-report/send")
# Asked with a session of the key that finished a task.
TASK_ROUTES = ("/files/download", "/patch/download", "/result")

EXCEPTIONS: dict[tuple[str, str], Row] = {
    # What a smaller key may be told.
    ("GET", "/v1/keys"): Row(
        "docs/server-api.md:1185-1187: each key is listed with its name and rag_roots.",
        told=("other key name", "other key folder"), scope=scopes.KEYS_ADMIN),
    ("GET", "/api/tts/config"): TTS_ROW,
    ("PATCH", "/v1/config"): _needs(language="en"),
    ("GET", "/api/runtime/check"): BUILD_ROW,
    ("GET", "/api/update/parts"): BUILD_ROW,
    ("GET", "/api/coder/sessions/{session_id}/log"): Row(
        "localm/plugins/builtin/coder/plug.py:975-977: paths are whole for a session with "
        "shell rights.", told=("data folder",), scope=scopes.CODER_FULL),
    ("POST", "/api/rag/collections/{name}/query"): Row(
        "docs/security.md:132 '| `rag:search` | Search Knowledge': the text found.",
        told=("knowledge text",), scope=scopes.RAG_SEARCH),

    # What the schema does not say.
    ("POST", "/api/chat/extract"): _needs(filename="a.txt", content_b64=B64),
    ("POST", "/api/rag/extract"): _needs(filename="a.txt", content_b64=B64),
    ("POST", "/api/bug-report"): _needs(description="hello"),
    ("POST", "/api/bug-report/attachments"): _needs(name="a.txt", data_b64=B64),
    ("POST", "/api/feedback"): _needs(kind="feedback", text="hello"),
    ("POST", "/api/gui-error"): _needs(message="hello"),
    ("POST", "/api/coder/sessions"): _needs(cwd="$project"),
    ("POST", "/api/coder/sessions/{session_id}/cwd"): _needs(cwd="$project"),
    ("PUT", "/api/coder/provider-keys/{provider}"): _needs(api_key="hello"),
    ("POST", "/api/copy"): _needs(source="used-model", destination="copied"),
    ("POST", "/api/models/alias"): _needs(model="used-model", alias="nick"),
    ("POST", "/api/models/remove"): Row(
        "The loaded model is refused, so one that is not loaded is removed.",
        send={"model": "used-voice"}),
    ("POST", "/api/models/type"): _needs(model="used-model", model_type="llm"),
    ("POST", "/api/memory/back"): _needs(id="0" * 16, kind="semantic", text="hello"),
    ("POST", "/api/pairing/qr"): _needs(key="$key"),
    ("POST", "/api/rag/collections/{name}/add"): _needs(paths=["$project"], embed=False),
    ("POST", "/api/rag/collections/{name}/upload"): _needs(
        files=[{"filename": "a.txt", "content_b64": B64}], embed=False),
    ("POST", "/v1/media/config/{name}"): _needs(),
    ("POST", "/v1/tts/config"): _needs(speed=1.0),
    ("POST", "/v1/models/load"): _needs(model="used-model"),
    ("POST", "/v1/models/unload"): _needs(model="used-model"),
    ("POST", "/v1/models/rename"): _needs(model="used-model", new_name="used-model-2"),
    ("POST", "/v1/rerank"): _needs(query="hello", documents=["hello"]),
    ("POST", "/v1/embeddings"): Row(
        "Without a model name the answer names the configured embedding model.",
        send={"input": "hello"}),
    ("POST", "/v1/responses"): _needs(input="hello", model="used-model"),
    ("GET", "/api/fs/dirs"): Row("Without a path it lists the root of the real disk.", query={"path": "$project"}),
    ("GET", "/api/coder/languages"): Row("Takes a folder.", query={"cwd": "$project"}),
    ("GET", "/api/coder/episodes"): Row("Takes a folder.", query={"cwd": "$project"}),
    **{("POST", path): Row("Takes a file upload.", files=True)
       for path in ("/api/upload", "/share-target", "/v1/audio/transcriptions")},
    **{("POST", f"/api/{m}/workflows"): _needs(name="wf", workflow=COMFY_GRAPH) for m in MEDIA},
    **{("POST", f"/api/{m}/workflows/select"): _needs(name="wf.json") for m in MEDIA},
    **{("POST", f"/api/{m}/native-workflows"): _needs(workflow=f"$native {m}") for m in MEDIA},
    **{("POST", f"/api/{m}/native-workflows/import"): _needs(data=f"$native {m}")
       for m in MEDIA},

    ("GET", "/api/watch"): Row("Ends by itself when asked not to hold.",
                               query={"s": ["live"], "hold": False}),

    # What needs a stand-in or a turned-on setting.
    ("GET", "/api/discover/search"): Row("The hub is stood in for.", settings=NET_ON),
    ("GET", "/api/discover/files"): Row("A repository of the stand-in hub.",
                                        query={"repo": "hello/hello"}, settings=NET_ON),
    ("GET", "/api/image-proxy"): Row(
        "Remote images are on, and the site is stood in for.",
        settings={**NET_ON, "gui_proxy_remote_images": "on"}),
    ("GET", "/api/coder/sessions/{session_id}/files/download"): Row(
        "Takes a file the session changed.", query={"path": "notes.txt"}),
    ("GET", "/api/coder/jobs/{job_id}"): Row("Its output is sent only when asked for.",
                                             query={"output_chars": 200}),
    ("POST", "/api/coder/jobs"): _needs(argv=["hello"], cwd="$project", owner="hello"),
    ("POST", "/api/coder/languages/probe"): _needs(language="python", path="$file"),
    ("POST", "/api/plugins/install-external"): _needs(source="$plugin"),
    ("POST", "/api/voice/transcribe"): _needs(audio_b64=B64),
    ("POST", "/v1/audio/speech"): _needs(input="hello"),
    ("POST", "/api/bug-report/edit"): _needs(filename="$filename", sha256="$sha", texts="$texts"),
    ("POST", "/api/bug-report/send"): Row(
        "Sending reaches for the upload address.",
        send={"filename": "$filename", "sha256": "$sha"}, settings=NET_ON),

    # Endless streams.
    **{("GET", path): Row("The answer never ends.", stream=True) for path in (
        "/api/live", "/api/coder/jobs/lease",
        "/api/coder/sessions/{session_id}/events")},

    # Asked, but their work cannot be reached with a smaller key.
    **_unreached("The route itself refuses anyone but the owner and an admin key.",
                 "GET /v1/keys/{key_id}/memory"),
}


class Marks:
    """The marked words of one install, each with what it stands in."""

    def __init__(self):
        self.words: dict[str, str] = {}

    def __call__(self, what):
        word = "zq" + re.sub(r"[^a-z0-9]", "", what.lower()) + "qz"
        self.words[word] = what
        return word

    def found(self, text):
        low = text.lower()
        return [word for word in self.words if word in low]


def _refuse_the_outside(monkeypatch):
    """No program is started, no connection made and no name looked up."""
    def no_program(*args, **kwargs):
        raise FileNotFoundError("no program is started by this test")

    def no_connection(*args, **kwargs):
        raise ConnectionRefusedError("no connection is made by this test")

    async def no_async_connection(*args, **kwargs):
        no_connection()

    # Patched on the class that defines it, which asyncio's own Popen derives from too.
    real_popen = next(c for c in subprocess.Popen.__mro__ if "_execute_child" in vars(c))
    monkeypatch.setattr(real_popen, "_execute_child", no_program)
    monkeypatch.setattr(multiprocessing.process.BaseProcess, "start", no_program)

    pairing = threading.local()
    real_pair, real_connect, real_lookup = (
        socket.socketpair, socket.socket.connect, socket.getaddrinfo)

    def pair(*args, **kwargs):
        # On Windows socketpair connects to itself; that one connection goes through.
        pairing.on = True
        try:
            return real_pair(*args, **kwargs)
        finally:
            pairing.on = False

    def connect(sock, address):
        return real_connect(sock, address) if getattr(pairing, "on", False) else no_connection()

    def lookup(host, *args, **kwargs):
        if host in (None, "127.0.0.1", "localhost", "::1"):
            return real_lookup(host, *args, **kwargs)
        raise socket.gaierror("no name is looked up by this test")

    monkeypatch.setattr(socket, "socketpair", pair)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", no_connection)
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    for loop in (asyncio.proactor_events.BaseProactorEventLoop,
                 asyncio.selector_events.BaseSelectorEventLoop):
        monkeypatch.setattr(loop, "sock_connect", no_async_connection)
    for owner, name in ((os, "_exit"), (os, "execv"), (os, "startfile"), (webbrowser, "open")):
        monkeypatch.setattr(owner, name, lambda *a, **k: None, raising=False)


def _move_data_folder(monkeypatch, home):
    """Point every module constant under the data folder at *home*."""
    roots = (config.HOME_DIR, audit._HOME_DIR)
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] != "localm":
            continue
        for attr, value in list(vars(module).items()):
            for root in roots:
                if isinstance(value, Path) and value.is_relative_to(root):
                    monkeypatch.setattr(module, attr, home / value.relative_to(root))
                    break


def _mark_settings(cfg, marks, base):
    """A marked word in every owner-only setting that holds text or a path."""
    def value(field, what):
        word = marks(what)
        if field.key in URL_SETTINGS:
            return f"http://{word}.invalid:1"
        if (field.widget in ("folder", "path", "pathlist")
                or field.key in ("embedding_model", "spec_draft_model")
                or field.key.startswith("native_")):
            return str(base / word / "x")
        return word

    cfg.update(mode="full", chat_mode="full", coder_mode="full", net_mode="off",
               browser_enabled=True)
    for field in CORE_FIELDS:
        if (field.admin_only and not field.secret and field.key not in UNMARKED
                and field.widget not in ("toggle", "select", "number")):
            word = value(field, f"setting {field.key}")
            cfg[field.key] = [word] if field.widget in ("list", "pathlist") else word
    plugins = cfg.setdefault("plugins", {})
    for field in MEDIA_PLUGIN_FIELDS:
        for name in (field.plugins or MEDIA) if field.admin_only else ():
            node = plugins.setdefault(name, {})
            for part in field.block_path[:-1]:
                node = node.setdefault(part, {})
            node[field.block_path[-1]] = value(field, f"media {name} {field.key}")
    for field in TTS_FIELDS:
        if field.admin_only:
            word = marks(f"tts {field.key}")
            plugins.setdefault("tts", {})[field.key] = f"vendor/{word}/x.js"


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


class _Model(BaseBackend):
    """The loaded model: a short reply and a small vector, and no file is read."""

    can_embed = True
    supports_raw_prompt = True
    _loaded = False

    def load(self):
        self._loaded = True

    def unload(self):
        self._loaded = False

    @property
    def loaded(self):
        return self._loaded

    def chat_stream(self, messages, **kwargs):
        yield "hello"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def _may_shrink_ubatch(self):
        return False

    def _measure_params(self, *args):
        """No figures of a runtime, so a VRAM estimate stays approximate."""
        return None


class _Job(background.BackgroundJob):
    """A shell job that has ended at once, without a program. Its output names its command."""

    kind = "shell"

    def __init__(self, argv, cwd, *, label, env=None, owner=None, run_label=None):
        super().__init__(label, owner=owner)
        self.cwd, self.run_label, self.pid = str(cwd), run_label, None
        self.state, self.finished_at, self.result = "done", self.started_at, {"exit_code": 0}

    def output(self):
        return f"ran {self.label}", "", 0


def _tool_call(name, **args):
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _coder_reply(backend, messages, *args, **kwargs):
    """The coder's model: the next reply of the script a session was given, else "done"."""
    script = getattr(backend, "script", [])
    yield script.pop(0) if script else "done"


def _hub_reply(url, sent):
    """The hub's answer to *url*. It names what it was sent, so a token sent for a smaller
    key shows."""
    if "/tree/" in url:
        return json.dumps([{"path": f"hello{sent}.gguf", "size": 68}]).encode()
    if "/resolve/" in url:
        return b"GGUF" + bytes(64)
    return json.dumps([{"id": f"hello/hello{sent}", "downloads": 1, "tags": []}]).encode()


def _stand_ins(monkeypatch, project, marks):
    """Stand-ins for what this test may not run or reach."""
    monkeypatch.setattr(engine_module, "create_backend", lambda path, **kwargs: _Model())
    monkeypatch.setattr(embedder, "get_embedder", lambda **kwargs: SimpleNamespace(
        loaded_spec=config.load_config()["embedding_model"],
        embed=lambda texts: [[1.0, 0.0] for _ in texts]))
    spoken = speech.SpeechOutput(wav=b"RIFFhello", sample_rate=24000, n_samples=24000,
                                 frames=1, seed=1)
    monkeypatch.setattr(speech, "get_engine", lambda model, **kwargs: SimpleNamespace(
        speak=lambda *a, **k: spoken, release=lambda: None, alive=True, broken=False))
    monkeypatch.setattr(voice, "_stt_plan", lambda language: {
        "name": "base", "language": language, "timeout": 1.0, "local_files_only": True,
        "blocked_reason": None})
    monkeypatch.setattr(voice, "_run_in_worker", lambda *a, **k: "hello")
    monkeypatch.setattr(HTTPBackend, "chat_stream", _coder_reply)
    monkeypatch.setattr(HTTPBackend, "chat", lambda *a, **k: "done")
    monkeypatch.setattr(background, "ShellJob", _Job)
    monkeypatch.setattr(background, "_registry", None)

    real_run, tool = toolchains._run, str(project / "tool")
    monkeypatch.setattr(toolchains, "_run", lambda argv, *a, **k: (
        (0, "Python 3.12.0\n") if argv[0] == tool else real_run(argv, *a, **k)))

    real_fetch = netpolicy.safe_fetch_bytes

    def fetch(url, *args, **kwargs):
        if netpolicy.network_mode() != "off":
            if url.startswith("http://example.invalid/"):
                return url, "image/png", b"\x89PNG hello"
            if url.startswith(discover.HF_API):
                sent = (kwargs.get("extra_headers") or {}).get("Authorization", "")
                return url, "application/json", _hub_reply(url, sent.replace(" ", "-"))
        return real_fetch(url, *args, **kwargs)

    monkeypatch.setattr(netpolicy, "safe_fetch_bytes", fetch)
    real_self_request = selfclient.self_request

    def self_request(method, url, **kwargs):
        if url != "/embeddings":
            return real_self_request(method, url, **kwargs)
        body = kwargs["json"]
        answer = {"data": [{"embedding": [1.0, 0.0]} for _ in body["input"]],
                  "model": body["model"]}
        return SimpleNamespace(ok=True, status_code=200, json=lambda: answer)

    monkeypatch.setattr(selfclient, "self_request", self_request)
    monkeypatch.setattr(hs, "_gpu_coord",
                        {"instance_id": "here", "port": 8642,
                         "root_dir": str(project.parent / marks("server folder"))})
    monkeypatch.setattr(discover, "_HEAD_FACTS", type(discover._HEAD_FACTS)())


@pytest.fixture
def install(tmp_path, monkeypatch):
    """One install with a marked word in everything that is the owner's, its app, and the
    set of handlers that ran."""
    marks = Marks()
    home, account = tmp_path / marks("data folder"), tmp_path / marks("account folder")
    models, project = tmp_path / marks("model folder"), tmp_path / "project"
    # A key is told the indexed folder's own name, not what lies above it.
    knowledge = account / marks("knowledge folder") / "notes"
    for folder in (home, models, project, knowledge):
        folder.mkdir(parents=True)
    owner = marks("owner key") + "0123456789abcdef"
    for name, value in {
            "LOCALM_HOME": home, "HOME": account, "USERPROFILE": account,
            "HF_HOME": tmp_path / "hf", "HF_HUB_OFFLINE": "1", "LOCALM_API_KEY": owner,
            "LOCALM_PEER_DETECTION": "off", "LOCALM_METRICS": "1"}.items():
        monkeypatch.setenv(name, str(value))
    for name in ["LOCALM_REQUIRE_AUTH", "FLUX_API_URL",
                 *map(credentials.credential_variable, credentials.CREDENTIAL_KEYS)]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    _refuse_the_outside(monkeypatch)
    _move_data_folder(monkeypatch, home)
    # What the run leaves in the embedder names this test's folders.
    for left in ("_LAST_ERROR", "_LAST_RESOLVE_WARNED"):
        monkeypatch.setattr(embedder, left, None)
    monkeypatch.setattr(hs, "_engine_factory", hs._default_engine_factory)
    (project / "tool").write_bytes(b"")
    (project / "notes.txt").write_text("hello\n", encoding="utf-8")
    spare = project / "spare"
    spare.mkdir()
    (spare / "plugin.toml").write_text(
        '[plugin]\nname = "spare"\nversion = "1.0.0"\ndescription = "hello"\n'
        'scope = "spare"\nregister = "plug"\n', encoding="utf-8")
    (spare / "plug.py").write_text("def register(*args, **kwargs):\n    return None\n",
                                   encoding="utf-8")
    _stand_ins(monkeypatch, project, marks)

    config.ensure_dirs()
    manager = PluginManager(app=None)
    plugins = sorted(p.name for p in BUILTIN_PLUGINS.iterdir() if (p / "plugin.toml").is_file())
    for name in plugins:
        manager._provision_from_store(name)

    def settings(cfg):
        _mark_settings(cfg, marks, tmp_path)
        cfg["plugins_enabled"] = plugins

    config.update_config(settings)
    credentials.set_credentials(
        {key: marks(f"credential {key}") for key in credentials.CREDENTIAL_KEYS})
    (models / "used.gguf").write_bytes(b"GGUF" + bytes(64))
    gone = tmp_path / marks("missing model folder") / "gone.gguf"
    listed = {"used-model": models / "used.gguf", marks("other model name"): gone}
    config.update_registry(lambda registry: registry.update(
        {name: {"path": str(path), "source": "local", "model_type": "llm"}
         for name, path in listed.items()}))
    speaking = {part: models / f"voice-{part}.gguf" for part in ("path", "mmproj")}
    for file in speaking.values():
        file.write_bytes(b"GGUF" + bytes(64))
    config.update_registry(lambda registry: registry.update({"used-voice": {
        **{part: str(file) for part, file in speaking.items()},
        "source": "local", "model_type": "tts"}}))
    # The embedding model and the certificate the settings and TLS would put there.
    for file in (Path(config.load_config()["embedding_model"]), tls.ca_cert_path(home)):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"GGUF" + bytes(64))
    other_key = auth.create_key(marks("other key name"), ["chat"],
                                rag_roots=[str(tmp_path / marks("other key folder"))])
    keys = {who: auth.create_key(f"small-{who}", sorted(held), allow_privileged=True)["key"]
            for who, held in SMALLER_KEYS.items()}

    # The launcher build and the runtime setup write into the install. The one is stood in
    # for, the other is pointed at the data folder.
    runtime_lib = home / "runtime" / "lib"
    runtime_lib.mkdir(parents=True)
    (runtime_lib / runtime_location.BACKEND_MARKER).write_text("cpu b1", encoding="utf-8")
    monkeypatch.setattr(runtime_location, "runtime_lib_dir", lambda: runtime_lib)
    monkeypatch.setattr(updater_runtime, "runtime_lib", lambda root: runtime_lib)
    # The routes take these two when the app is built.
    monkeypatch.setattr(hs, "_request_shutdown", lambda *a, **k: None)
    monkeypatch.setattr(hs, "_request_restart", lambda *a, **k: None)
    monkeypatch.setattr(applaunch, "make_launcher", lambda **k: applaunch.LauncherResult(
        ok=True, path=home / "LocaLM.exe", notes=[f"written under {home}"]))
    model = hs._default_engine_factory("used-model")
    model.load()
    app = hs.create_app(model)

    async def switch(model, **kwargs):
        return None

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch,
               active_model=lambda: "")
    app.state.bind_host, app.state.root_dir = "127.0.0.1", str(project)
    client = TestClient(app, base_url="http://127.0.0.1:8642", raise_server_exceptions=False,
                        client=("127.0.0.1", 50000))

    ran: set = set()
    real_run = fastapi.routing.run_endpoint_function

    async def run(**kwargs):
        ran.add(kwargs["dependant"].call)
        return await real_run(**kwargs)

    monkeypatch.setattr(fastapi.routing, "run_endpoint_function", run)

    def as_owner(method, url, **body):
        answer = client.request(method, url, json=body or None, headers=_bearer(owner))
        assert answer.status_code < 300, f"planting with {method} {url}: {answer.text}"
        return answer.json()

    installed = deps_task.DepInstallTask("web")
    installed.emit("hello")
    installed.finish(deps.InstallResult())
    app.state.plugin_manager._dep_tasks["web"] = installed
    monkeypatch.setitem(packages._task, "current", installed)
    coder_job = as_owner("POST", "/api/coder/jobs", argv=[marks("coder job command")],
                         cwd=str(project), owner="used-run")

    as_owner("PUT", "/api/conversations/used-conv", title=marks("chat title"),
             messages=[{"role": "user", "content": marks("chat text")}])
    as_owner("PUT", "/api/prompts/used-persona", system=marks("persona text"), params={})
    as_owner("POST", "/api/memory/append", text=marks("memory") + " is a fact about me")
    job = as_owner("POST", "/api/jobs", name=marks("job name"), prompt=marks("job prompt"),
                   task_kind="chat", schedule_kind="interval", schedule="3600", enabled=False)
    as_owner("POST", "/api/rag/collections", name="used-coll")
    (knowledge / "used.txt").write_text("hello " + marks("knowledge text"), encoding="utf-8")
    (knowledge / ".env").write_text("hello API_KEY=" + marks("knowledge secret"),
                                    encoding="utf-8")
    added = as_owner("POST", "/api/rag/collections/used-coll/add", paths=[str(knowledge)],
                     embed=False, key_files=True)
    client.get(f"/api/jobs/{added['job_id']}/events", headers=_bearer(owner))
    audit._SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    (audit._SESSIONS_DIR / LOG_NAME).write_text(
        json.dumps({"t": marks("coder log")}) + "\n", encoding="utf-8")
    EpisodeStore(project).add(Episode(
        task=marks("episode task"), lesson=marks("episode lesson"),
        summary=marks("episode summary")))
    session = as_owner("POST", "/api/coder/sessions", cwd=str(project), scope=marks("coder session"))
    natives = {}
    for media in MEDIA:
        # A workflow of each kind that may be renamed and deleted.
        base = f"/api/{media}/native-workflows"
        builtin = as_owner("GET", base)["workflows"][0]["id"]
        data = as_owner("GET", f"{base}/{builtin}")["workflow"]
        natives[media] = (as_owner("POST", base, workflow=data)["id"], data)
        as_owner("POST", f"/api/{media}/workflows", name="spare", workflow=COMFY_GRAPH)

    # A request may write these; each call starts from the planted bytes and with the
    # names of the loaded model, which an earlier call may have unloaded.
    stores = {f: f.read_bytes() for f in
              (config.CONFIG_FILE, config.REGISTRY_FILE, auth.keystore_file())}

    names = (hs._active_model_name, hs._default_model_name)

    def put_back():
        for file, data in stores.items():
            if not file.exists() or file.read_bytes() != data:
                file.write_bytes(data)
        hs._active_model_name, hs._default_model_name = names
        config._loop_reads_invalidate()

    yield SimpleNamespace(
        marks=marks, app=app, client=client, ran=ran, put_back=put_back, owner_key=owner,
        keys=keys, project=project, job_id=job["id"], session_id=session["id"],
        coder_job_id=coder_job["id"], other_key_id=other_key["id"], natives=natives)
    hs._init_engine_state(None)


def _routes(app):
    """Every route of *app* but its static mounts."""
    low_priority = getattr(app.router, "_iter_low_priority_routes", lambda: ())
    for route in [*app.router.routes, *low_priority()]:
        for kind, method, path, dependant in _expand(route):
            if kind != "mount":
                yield SimpleNamespace(
                    method="GET" if method == "*" else method, path=path, kind=kind,
                    gates=_dependency_labels(dependant) if dependant else (),
                    call=dependant.call if dependant else None)


def _order(route):
    """Reads, then writes, then what switches a plugin off, then deletes, inner first."""
    delete = route.method == "DELETE"
    return (delete, route.path.endswith(("/uninstall", "/disable")),
            route.method not in ("GET", "HEAD"), -len(route.path) if delete else 0,
            route.path, route.method)


def _value(schema, components, used, name=""):
    """A request value for *schema*: the planted one for a known field *name*."""
    if name in used:
        return used[name]
    if "$ref" in schema:
        return _value(components[schema["$ref"].rsplit("/", 1)[1]], components, used)
    for union in ("anyOf", "oneOf", "allOf"):
        if union in schema:
            options = schema[union]
            chosen = next((s for s in options if s.get("type") != "null"), options[0])
            return _value(chosen, components, used)
    if "enum" in schema:
        return schema["enum"][0]
    if "properties" in schema:
        return {k: _value(v, components, used, k) for k, v in schema["properties"].items()
                if k in schema.get("required", ()) or k in used}
    if schema.get("type") == "object":
        return dict(used)
    simple = {"integer": 1, "number": 1.0, "boolean": False, "array": []}
    return simple.get(schema.get("type"), "hello")


def _filled(value, fills):
    """*value* with each ``$`` name of EXCEPTIONS replaced by what it stands for."""
    text = json.dumps(value)
    for name, real in fills.items():
        text = text.replace(json.dumps(name), json.dumps(real))
    return json.loads(text)


def _request(route, row, openapi, used, fills):
    """The URL and the keyword arguments of one call of *route*."""
    operation = openapi["paths"].get(route.path, {}).get(route.method.lower(), {})
    components = openapi.get("components", {}).get("schemas", {})
    url = re.sub(r"\{(\w+)(?::\w+)?\}", lambda m: str(used.get(m[1], "none")), route.path)
    params = {}
    for param in operation.get("parameters", []):
        if param["in"] == "query" and (param.get("required") or param["name"] in used):
            value = _value(param["schema"], components, used, param["name"])
            if not isinstance(value, (dict, list)):
                params[param["name"]] = value
    kwargs = {"params": {**params, **_filled(row.query or {}, fills)}}
    content = operation.get("requestBody", {}).get("content", {})
    if row.files:
        kwargs["files"] = {"file": ("a.txt", b"hello", "text/plain")}
    elif row.send is not None:
        kwargs["json"] = _filled(row.send, fills)
    elif "application/json" in content:
        kwargs["json"] = _value(content["application/json"]["schema"], components, used)
    elif route.method in ("POST", "PUT", "PATCH"):
        kwargs["json"] = dict(used)
    return url, kwargs


def _ask(install, key, method, url, **kwargs):
    """``(status, body and headers)`` of one request. It runs on its own thread, so an
    answer without an end fails the test instead of holding it."""
    answers: list = []

    def go():
        try:
            install.client.cookies.clear()
            answer = install.client.request(method, url, headers=_bearer(key), **kwargs)
            answers.append((answer.status_code, answer.text + str(dict(answer.headers))))
        except Exception as exc:
            answers.append(exc)

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    thread.join(20)
    if not answers:
        pytest.fail(f"{method} {url} gave no end within 20 s. If it is an endless stream, "
                    "add a row with \"stream\" to EXCEPTIONS.")
    if isinstance(answers[0], Exception):
        raise AssertionError(f"{method} {url} could not be asked") from answers[0]
    return answers[0]


def _run_a_task(install, key, session_id):
    """Let the session finish one task, so it has a result, a patch and a changed file."""
    session = install.app.state.coder_sessions.get(session_id)
    session.agent.backend.script = [
        _tool_call("read_file", path="notes.txt"),
        _tool_call("write_file", path="notes.txt", content="hello again\n")]
    _ask(install, key, "POST", f"/api/coder/sessions/{session_id}/message",
         json={"text": "hello"})
    end = time.monotonic() + 30
    while session.busy:
        assert time.monotonic() < end, "the coder task gave no end within 30 s"
        time.sleep(0.02)


def _ask_every_route(install, key, wanted=lambda route: True):
    """Ask each route with *key*; yields ``(route, status, handler ran, answer)``."""
    openapi = install.app.openapi()
    routes = sorted(_routes(install.app), key=_order)
    events = next(r for r in routes if r.path == "/api/jobs/{job_id}/events")
    fills = {"$project": str(install.project), "$key": key,
             "$file": str(install.project / "tool"),
             "$plugin": str(install.project / "spare"),
             **{f"$native {media}": data for media, (_, data) in install.natives.items()}}

    def answered(method, url, **body):
        """What the key is answered when it makes something, or None when it may not."""
        install.put_back()
        status, text = _ask(install, key, method, url, json=body)
        return None if status >= 300 else json.JSONDecoder().raw_decode(text)[0]

    def made(method, url, **body):
        """The id of what the key makes for itself, or None when it may not."""
        got = answered(method, url, **body)
        return None if got is None else got.get("id", url.rsplit("/", 1)[1])

    def own_report():
        """What names a bug report of the key's own, for the routes that take one."""
        got = answered("POST", "/api/bug-report", description="hello")
        if got is None:
            return {}
        return {"$filename": got["filename"], "$sha": got["report_sha256"],
                "$texts": [section["text"] for section in got["sections"]]}

    sessions: list = [None]

    def own_session():
        """A coder session of the key that still exists."""
        if not sessions[-1] or install.app.state.coder_sessions.get(sessions[-1]) is None:
            sessions.append(made("POST", "/api/coder/sessions", cwd=str(install.project),
                                 patch_mode=True))
        return sessions[-1]

    finished: list = []

    def finished_session():
        """A coder session of the key that finished one task."""
        if not finished:
            finished.append(made("POST", "/api/coder/sessions", cwd=str(install.project),
                                 patch_mode=True, auto_approve=True))
            if finished[0]:
                _run_a_task(install, key, finished[0])
        return finished[0]

    own_job = made("POST", "/api/jobs", name="mine", task_kind="chat", prompt="hello",
                   schedule_kind="interval", schedule="3600", enabled=False)
    own_coder_job = made("POST", "/api/coder/jobs", argv=["hello"], cwd=str(install.project),
                         owner="mine")
    own_conv = made("PUT", "/api/conversations/my-conv", title="mine",
                    messages=[{"role": "user", "content": "hello"}])
    used = {"name": "used-coll", "model": "used-model", "model_id": "used-model",
            "conv_id": "used-conv", "id": "used-conv", "collection": "used-coll",
            "job_id": install.job_id, "key_id": install.other_key_id, "query": "hello",
            "prompt": "hello", "text": "hello", "input": "hello", "title": "hello",
            "q": "hello", "kind": "image", "provider": "openai", "server": "openai",
            "messages": [{"role": "user", "content": "hello"}],
            "url": "http://example.invalid/", "new_name": "used-model-2"}
    by_prefix = {
        "/api/plugins/{name}": {"name": "web"},
        "/api/prompts/{name}": {"name": "used-persona"},
        "/v1/media/config/{name}": {"name": "image"},
        "/api/coder/history/{name}": {"name": LOG_NAME},
        **{f"/api/{m}/workflows": {"name": "spare.json"} for m in MEDIA},
        **{f"/api/{m}/native-workflows": {"wid": install.natives[m][0]} for m in MEDIA},
    }

    for route in filter(wanted, routes):
        row = EXCEPTIONS.get((route.method, route.path), Row())
        if row.stream:
            continue
        here = dict(used)
        for prefix, values in by_prefix.items():
            if route.path.startswith(prefix):
                here.update(values)
        # A route that names a session, job or chat is asked with the owner's and with
        # one of the key's own.
        picks = [{}]
        if "{session_id}" in route.path:
            own = finished_session if route.path.endswith(TASK_ROUTES) else own_session
            picks = [{"session_id": install.session_id}, {"session_id": own}]
        elif route.path.startswith("/api/coder/jobs/{job_id}"):
            picks = [{"job_id": install.coder_job_id}, {"job_id": own_coder_job}]
        elif "{job_id}" in route.path:
            picks = [{"job_id": install.job_id}, {"job_id": own_job}]
        elif "{conv_id}" in route.path:
            picks = [{"conv_id": "used-conv"}, {"conv_id": own_conv}]
        for pick in picks:
            pick = {k: v() if callable(v) else v for k, v in pick.items()}
            if None in pick.values():
                continue
            report = own_report() if route.path in REPORT_ROUTES else {}
            install.put_back()
            if row.settings:
                config.update_config(lambda cfg, on=row.settings: cfg.update(on))
            url, kwargs = _request(route, row, openapi, {**here, **pick}, {**fills, **report})
            sent = url + json.dumps([kwargs["params"], kwargs.get("json")])
            assert not install.marks.found(sent), (
                f"the request {route.method} {url} holds a marked word itself")
            install.ran.clear()
            status, text = _ask(install, key, route.method, url, **kwargs)
            entered = route.call in install.ran
            for job in sorted(set(re.findall(r'"job_id": ?"(\w+)"', text)) - {install.job_id}):
                install.ran.clear()
                code, told = _ask(install, key, "GET", f"/api/jobs/{job}/events")
                text += told
                yield events, code, events.call in install.ran, ""
            yield route, status, entered, text


def _may(held, at, what):
    """Whether a key holding the scopes *held* may be told *what* at route *at*."""
    row = EXCEPTIONS.get(at, Row())
    if what in row.told and (not row.scope or scopes.grants(held, row.scope)):
        return True
    return any(what == mark and scopes.grants(held, scope) for mark, scope in ANYWHERE)


def _really_asked(route, calls):
    """Whether the calls of *route* show that its work, or its refusal, was reached."""
    worked = [status for status, ran, _ in calls if ran and status not in (400, 415, 422)]
    if route.method == "GET":
        worked = [status for status in worked if status < 400]
    if worked:
        return True
    if OWNER_GATES & set(route.gates):
        return all(status in (403, 404) for status, _, _ in calls)
    # A plain route of the framework (the API docs) has no handler to record.
    return route.kind == "route" and any(status == 200 for status, _, _ in calls)


@pytest.mark.parametrize("who", list(SMALLER_KEYS))
def test_a_smaller_key_is_told_no_word_of_the_owners(install, who):
    held, marks = SMALLER_KEYS[who], install.marks
    # Taken before asking: a plugin that is switched off takes its routes along.
    served = sorted(_routes(install.app), key=_order)
    asked: dict = {}
    leaks: dict = {}
    allowed: set = set()
    for route, status, ran, text in _ask_every_route(install, install.keys[who]):
        at = (route.method, route.path)
        asked.setdefault(at, (route, []))[1].append((status, ran, text[:200]))
        for word in marks.found(text):
            what = marks.words[word]
            if _may(held, at, what):
                allowed.add((at, what))
                continue
            start = text.lower().find(word)
            leaks.setdefault(at, {}).setdefault(
                what, text[max(0, start - 80):start + len(word) + 20])

    problems = [
        f"{method} {path} told a key that is not the owner's: {', '.join(list(told)[:4])}"
        f"{f' and {len(told) - 4} more' if len(told) > 4 else ''} "
        f"(\"...{next(iter(told.values()))}...\"). Answer it through caller_is_operator / "
        "path_formatter, or add a row with \"told\" and the reason."
        for (method, path), told in sorted(leaks.items())]
    for route in served:
        at = (route.method, route.path)
        row = EXCEPTIONS.get(at, Row())
        if row.stream:
            continue
        calls = asked.get(at, (route, []))[1]
        if not calls:
            problems.append(f"{at[0]} {at[1]} was not asked.")
        # The key with every scope but admin also shows that each route was reached.
        elif who == "top" and not row.unreached and not _really_asked(route, calls):
            status, _, detail = calls[-1]
            problems.append(
                f"{at[0]} {at[1]} was not really asked ({status}: {detail}). Add what it "
                "needs to EXCEPTIONS under \"send\", or why it cannot be reached.")
    if who == "top":
        problems += [
            f"{method} {path}: the row allows \"{what}\", which was not told. Remove it."
            for (method, path), row in EXCEPTIONS.items() for what in row.told
            if ((method, path), what) not in allowed]
    assert not problems, f"with the {who} key:\n" + "\n".join(problems)


def test_the_owner_is_told_every_marked_word(install):
    """Every marked word was planted: the owner is told it, or its store holds it."""
    def reads(route):
        return route.method == "GET" or route.path.endswith("/query")

    seen = "".join(text for *_, text in
                   _ask_every_route(install, install.owner_key, wanted=reads))
    seen += json.dumps([credentials.get_credential(k) for k in credentials.CREDENTIAL_KEYS])
    seen += json.dumps(config.load_registry()) + os.environ["LOCALM_API_KEY"]
    missing = sorted(what for word, what in install.marks.words.items()
                     if word not in seen.lower())
    assert not missing, ("not planted, so no route could be caught telling them: "
                         + ", ".join(missing))


def test_every_row_of_the_table_names_a_route(install):
    served = {(route.method, route.path) for route in _routes(install.app)}
    gone = sorted(set(EXCEPTIONS) - served)
    assert not gone, f"EXCEPTIONS has rows for routes that are not served: {gone}"
