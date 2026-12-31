# Architecture

How LocaLM is built, for people who want to change it or write for it. To set up a checkout and check a change, see
[Development](https://github.com/Matlan1/localm/blob/master/docs/development.md). To write a plugin, see [Plugins](plugins.md).

## The parts

LocaLM has a small core, which loads models and serves them, and plugins for everything above plain chat. The terminal, the web page
and the HTTP API all use the same core.

```
 terminal            web page            other programs         MCP clients
 localm/cli/         plugins/gui/        OpenAI, Anthropic,     plugins/mcpserver/
     |                   |               Ollama API                  |
     |                   v                   v                       |
     |            HTTP server: inference/http_server.py, routes/     |
     |              |                 |                              |
     |              |          plugins: plugins/engine.py            |
     v              v                                                v
   +-------------------- Engine: inference/engine.py ------------------+
   |  GgufBackend            HFBackend             backend of a plugin |
   |  llama.cpp by ctypes    Transformers          (EXL2, EXL3)        |
   +-------- each model runs in a child process of its own ------------+
```

| Folder or file in `localm/` | What it does |
|---|---|
| `cli/` | The `localm` command |
| `inference/` | Engine, backends, HTTP server, routing between models, compaction |
| `inference/backends/llamacpp/` | The [llama.cpp binding](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md) |
| `model_manager/` | Model registry, downloads, scan, conversion |
| `setup_llama/` | Downloads and checks the llama.cpp build |
| `plugins/` | Plugin engine, the built-in plugins, the web page (`gui/`), the coding agent (`coder/`), the MCP server |
| `media/`, `image_gen/`, `video_gen/`, `music_gen/` | Images, video and music, native or through ComfyUI |
| `rag/`, `memory/`, `web_retrieval/`, `voice.py` | Document search, memory, web search, speech to text |
| `auth.py`, `scopes.py`, `sessions.py`, `tls.py`, `netpolicy.py`, `pathsafe.py` | Keys, permissions, logins, certificates, outgoing connections, file access |
| `config.py`, `settings_schema.py`, `storekit.py` | Settings, their description for the settings page, safe file writes |

Which part may import which is declared in [layering.toml](https://github.com/Matlan1/localm/blob/master/docs/layering.toml) and
checked in CI.

## What happens to a chat request

1. The request passes the security middleware and reaches a route in `inference/routes/`.
2. `inference/capability_routing.py` checks whether the model can answer the request. It may pick another one, but only if the
   request does not insist on a model.
3. Inlet hooks of plugins may change the messages. Memory works this way.
4. If the conversation leaves too little room for a reply, older turns are summarised.
5. The request waits for a free place in the gate of its model (`InferenceGate`).
6. `Engine.chat_stream()` runs in a thread. The backend passes the work to the child process that holds the model.
7. The text goes back through the stop-string filter, the marker filter and the stream hooks, and out as server-sent events.

`localm run` normally sends its chat to a server that it starts in the background. With `--no-server` it uses `Engine` directly, and
chat hooks do not run.

## Engine and backends

`create_backend()` in `inference/engine.py` picks the backend from the path of the model:

| Path | Backend |
|---|---|
| A `.gguf` file, or an Ollama `sha256-...` file | `GgufBackend` |
| A folder with `config.json` and weights, a tokenizer or an adapter | `HFBackend` |
| Something both refuse | The first plugin backend that claims it |

`Engine` offers `chat_stream`, `embed` and `count_tokens`. If something unloaded the model, for example image generation that needed
the video memory, the next request loads it again.

### Models run in child processes

A driver fault in CUDA or ROCm can end a whole process, and Python cannot catch it. A hanging PyTorch call cannot be interrupted. So
a model never runs inside the server process:

| Worker | Started by | Holds |
|---|---|---|
| `llamacpp/_worker.py` | `llamacpp/_runner.py` | A GGUF model for its whole life: load, generate, unload |
| `_hf_worker.py` | `_hf_runner.py` | A Transformers model and its tokenizer |
| Embedding and reranking worker | `inference/_embedder_runner.py` | The embedding model, or a GGUF reranker |
| Speech worker | `inference/_speech_runner.py` | A text-to-speech GGUF |

When a worker dies, the request fails with an error and the next one starts a new worker. `GgufBackend` and `HFBackend` in the
server are thin proxies.

Some checks run before a worker starts:

- **GGUF files:** incomplete, damaged or unsuitable files are refused.
- **GGUF memory:** by default as many layers go on the GPU as fit, and the rest runs on the CPU. If the number of layers is fixed and
  the load could not fit even on an empty card, it is refused. If other programs hold the memory, you get a warning and the load goes
  on. The check is skipped with no GPU layers or when free memory cannot be read.
- **Transformers:** custom code the user has not trusted, unsupported folder formats, dangerous tokenizer patterns, weight files
  outside the folder, and a wrong device name. The worker plans the video memory itself.

### GGUF models

`GgufBackend` uses `LlamaCpp`, a ctypes binding to the llama.cpp library. `llama-cpp-python` is not used.

- **Context window:** starts at `n_ctx` and grows in steps of `n_ctx_grow`. With `ctx_auto` (on by default) the upper limit comes
  from the free memory. With it off, the limit is `n_ctx_max`.
- **Prefix reuse:** tokens that a request shares with an earlier one stay in the KV cache, and only the rest is computed.
- **Parallel slots:** one model answers several requests in the same batch. `parallel_slots` is `auto` by default, which means up to
  four.
- **Drafting:** a draft head of the model (MTP), repeated text (n-gram) or a smaller model proposes tokens, and the loaded model
  checks them. Off by default.
- **Output filters:** stop strings end a reply, and leaked control markers are removed (`localm/textnorm.py`).

The [binding page](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md) describes how these work.

### Hugging Face models

`HFBackend` runs model folders with `transformers`, including models that read images and audio. It uses the first device that is
available: CUDA (also AMD cards with a ROCm PyTorch), Intel XPU, Apple MPS, then the CPU.

`backends/awq.py` adds its own loader for 4-bit AWQ checkpoints to `transformers`, so they need no extra compiled package. Replies
end at the same markers as with GGUF models; the rule is in `backends/base.py`.

### Backends from plugins

A plugin can run model formats the two built-in backends refuse. It registers an `InferenceBackendDescriptor`, and
`inference/backend_registry.py` keeps the list. First-party plugins are asked before third-party ones. The `exllama` plugin (EXL2 and EXL3
models on Windows and Linux with an NVIDIA card) works this way. See [Plugins](plugins.md) for the interface.

### Embeddings, reranking and speech

GGUF chat models give no embeddings. `inference/embedder.py` loads a small embedding model of its own beside the chat model, used by
document search, memory and `/v1/embeddings`. `inference/reranker.py` scores documents with a reranker, and `inference/speech.py`
speaks text.

## HTTP server

`inference/http_server.py` holds the shared state: loaded models, their gates and the background services. Its `create_app()` is the
boot order, and the steps live in `inference/app_assembly/`:

1. Loaded models and the session log
2. The FastAPI app
3. Exception handlers and `app.state`
4. Middleware: CORS, origin check, refusal without a key on a network address, security headers, Host header check, request limits,
   metrics if enabled
5. The route groups
6. The plugins, last, so that chat works even if a plugin fails

The order of the middleware matters: each one wraps those added before it. `tests/test_create_app_characterization.py` and
`tests/test_app_assembly.py` fail if it changes.

The routes are in the `inference/routes/` modules (chat, models, config, keys, session, admin, system, gpu, peer_routing) and the
`ollama`, `anthropic` and `responses` compatibility surfaces. `plugins/engine.py` adds the routes that manage plugins.
[HTTP API](server-api.md) describes them all.

### Admission

Each loaded model has its own gate. Two loaded models can answer at the same time, and a GGUF model answers as many requests at once
as it has slots. Loading and unloading wait until the replies of that model are finished.

`inference/residency.py` decides whether another model fits beside the loaded ones and which one to unload if not. The HTTP server
and the MCP server share it.

### Routing to a model that can answer

`inference/capability_routing.py` compares what a request needs (images, audio, tools, reasoning, a long context) with what the
model can do. It only plans; the caller loads the model. A model named in a request is never replaced, unless the request also says
`"pin_model": false`.

The setting `model_autoswitch` decides how far it goes. The default, `image`, moves a request only when it holds an image or a sound
clip that the current model cannot read. `localm run`, the MCP server and scheduled jobs use the same planner.
[HTTP API](server-api.md) has the other modes.

### Another LocaLM on the same computer

Servers on one computer find each other through `localm/gpu_registry.py`. If another one has the wanted model loaded, the user can
accept its offer and give its API key. `peer_routing.py` then forwards requests for that model to it. This server's chat hooks and
session log do not run for forwarded requests. A restart ends the forwarding.

## Compaction

`inference/compact.py` replaces older turns of a long conversation with a summary written by the model.

- **When:** `localm run` and the web page do it at 70% of the context limit. The server does it when less than 2048 tokens or 10% of
  the window, whichever is larger, is left for the reply.
- **What stays:** the system prompt, normally the last four messages or more, and the latest request, word for word.
- **Long histories:** they are summarised in up to eight passes. If the model returns no summary, short excerpts take its place.
- **Repeated requests:** the server keeps summaries in memory, so a client that sends the same history again gets the same summary.
  They are not written to disk.

The context window grows first. The limit above is the size it may grow to. The coding agent has a compaction of its own in
`plugins/coder/agent/`.

## Plugins

`PluginManager` in `localm/plugins/engine.py` finds, loads, enables and disables plugins while the server runs. A plugin is a folder
with a `plugin.toml` and a Python module that has `register(host)` and `unregister()`.

| Place | Contents |
|---|---|
| `localm/plugins/builtin/` | The built-in plugins, read-only |
| `<data dir>/plugins/` | One folder per installed plugin |

Installing a built-in plugin writes only its manifest and a marker to the data folder; the code stays in the package. A third-party
plugin is copied there in full. A plugin is active when it is installed and listed in the setting `plugins_enabled`. Chat is always
active.

Three packages sit beside the built-in plugins. `plugins/coder/` holds the code behind the `coder` plugin, and
`plugins/mcpserver/` the code behind the `mcp` plugin. `plugins/gui/` is the web page, which `attach_gui` adds to the server; it is
not a plugin.

`plugins/contract.py` defines what a plugin sees: the manifest (`PluginSpec`, `Surface`) and the `Host` object. Through `Host` a
plugin adds routes, pages, settings, chat hooks, model roles and backends.

- The routes of a plugin must start with `/api/` or `/v1/` and are open only to keys with the scope of the plugin.
- A plugin made for another `api_version`, or one that fails to load, is skipped with an error. The server keeps running.
- The scope limits the callers of a plugin, not the plugin itself. Third-party plugins run unsandboxed in-process, so install only
  code you trust.

## Media

The image, video and music plugins make media in one of two ways:

- **Native:** `media/sdcpp/` runs stable-diffusion.cpp for images and video. `media/acestep_v1/` and `media/koboldcpp/` make music.
  Each works in a separate process.
- **ComfyUI:** `media/comfy_client.py` talks to a ComfyUI server, either the user's or one that LocaLM installs
  (`media/managed_comfy.py`).

## Debug log

`localm/debuglog.py` implements `--debug`. All processes of a run write to one file in `<data dir>/logs/`; its path is passed on in
`LOCALM_DEBUG`. The output of llama.cpp goes into the same file, so the reason for a crash is kept. Chat text is logged only when
the session mode allows it. [Privacy](privacy.md) has the details.
