# Write a plugin

A LocaLM plugin is a folder with a manifest (`plugin.toml`) and a Python file. It can change chat messages and add web routes, a
page or settings. It can also give the coding agent a tool, or run a model format that LocaLM does not know.

This page is for people who write plugins. To install or remove one, see [Plugins](using-plugins.md).

- [The smallest plugin](#the-smallest-plugin)
- [Add a page and a route](#add-a-page-and-a-route)
- [`plugin.toml` reference](#plugintoml-reference)
- [The Python module](#the-python-module) and [the host API](#the-host-api)
- [Settings](#settings)
- [A tool for the coding agent](#a-tool-for-the-coding-agent)
- [Chat hooks](#chat-hooks)
- [Model roles](#model-roles) and [inference backends](#inference-backends)
- [Dependencies](#dependencies)
- [Before you ship a plugin (checklist)](#before-you-ship-a-plugin-checklist)

## The smallest plugin

This plugin makes the chat answer in one sentence. Make a folder `brief` with two files.

`brief/plugin.toml`:

```toml
[plugin]
name = "brief"
version = "1.0.0"
description = "Short answers in chat."
register = "plug"
```

`brief/plug.py`:

```python
NOTE = "Answer in one sentence."


def add_note(messages, ctx):
    if ctx.state.get("client_id") != "chat":
        return messages    # leave the coding agent and other programs alone
    for message in messages:
        if message["role"] == "system" and isinstance(message["content"], str):
            message["content"] += "\n\n" + NOTE
            return messages
    messages.insert(0, {"role": "system", "content": NOTE})
    return messages


def register(host):
    host.register_chat_hook("inlet", add_note)


def unregister():
    pass
```

Install it, confirm, then reload the page and ask something in chat:

```bash
localm plugin install ./brief
```

The command copies the folder to `<data dir>/plugins/brief/` and switches the plugin on. To try a change, install it again with
`--force`, then switch the plugin off and on under **Plugins**, or restart LocaLM.

If a plugin does not load, the **External plugins** card on that page shows it as failed.

Third-party plugins run unsandboxed in-process, so install only code you trust. A plugin can do everything your user account can do.

## Add a page and a route

This plugin adds an entry to the navigation. Its page shows a greeting that comes from Python. The folder has three files:

```
hello/
  plugin.toml
  plug.py
  static/hello.js
```

`plugin.toml`:

```toml
[plugin]
name = "hello"
version = "1.0.0"
description = "Says hello."
register = "plug"

[surface]
tab_id = "hello"
label = "Hello"
icon = "book"
assets_dir = "static"
client_entry = "hello.js"
```

`plug.py`:

```python
from fastapi import APIRouter

router = APIRouter()


@router.get("/api/hello/greeting")
def greeting():
    return {"message": "Hello from Python"}


def register(host):
    host.mount_router(router)


def unregister():
    pass
```

`static/hello.js` builds the page. The element id must be `view-` followed by the `tab_id`:

```js
export function register(ctx) {
  const view = document.createElement("section");
  view.id = "view-hello";
  view.className = "view";
  view.innerHTML = '<div class="page"><h2>Hello</h2><p></p></div>';
  document.getElementById("main").appendChild(view);

  fetch("/api/hello/greeting", { headers: ctx.authHeaders() })
    .then((reply) => reply.json())
    .then((data) => { view.querySelector("p").textContent = data.message; });
}
```

The page imports `client_entry` when it loads and calls its `register(ctx)`. A plugin can ship a script without a tab. `ctx` has:

| Member | What it does |
|---|---|
| `authHeaders()` | Headers that a request to LocaLM needs |
| `toast(text, isError)` | Shows a short message |
| `registerTTS(provider)`, `voicesChanged()` | Add a speech engine for reading replies aloud, and refresh the voice list |
| `fitTable(element)` | Fits a wide table into the page |
| `modelOptionText(model, tail)`, `warnOnModelPick(name)` | Label a model in a list, and show its warning when it is picked |

Files in `assets_dir` are served at `/plugins/<name>/` to anybody who can reach the server, without a key. Keep secrets behind an
`/api/` route.

## `plugin.toml` reference

Only `name` is required.

```toml
[plugin]
name = "myplugin"             # letters, digits, "_" and "-"; not starting with a digit
version = "1.0.0"
api_version = 1               # the plugin interface it is written for; 1 is the current one
description = "What it does"
scope = "myplugin"            # permission a key needs for its routes (default: the name)
register = "plug"             # module with register(host) (default "plugin"); "module:function" also works
requires = ["rag"]            # plugins that must be installed first
requires_extras = ["voice"]   # extras of localm it needs, see Dependencies
capabilities = []             # ["inference-backend"] if it runs a model format, see Inference backends
data_subdir = "notes"         # folder name for its data, see host.data_dir()
protected = false             # these three work only for plugins that ship with localm
default_enabled = false
cli = "module:command"

[surface]                     # optional: what it adds to the page
tab_id = "mytab"              # leave out for a plugin without a page
label = "My plugin"
icon = "book"                 # one of a fixed set: chat, code, image, music, video, book, clock, web; anything else falls back to a general icon
group = "studio"              # "studio" (with Images, Music, Video) or "coder"; leave out for an entry of its own
assets_dir = "static"         # folder with browser files
client_entry = "myplugin.js"  # script in that folder, loaded by the page
settings_group = "My plugin"  # heading of its settings (default: the name)
```

A plugin with a tool for the coding agent also has a `[tools]` table and sometimes `entry`, see
[A tool for the coding agent](#a-tool-for-the-coding-agent).

An unknown or misspelled key is ignored with a warning. A wrong `api_version` keeps the plugin from loading.

These names are taken:

- plugins that ship with LocaLM: `chat`, `coder`, `browser`, `image`, `music`, `video`, `rag`, `web`, `memory`, `voice`, `tts`,
  `mcp`, `jobs`, `exllama`
- the commands `pull`, `run`, `serve`, `list`, `remove`, `info`, `config`, `doctor`, `plugin`, `imagine`, `alias`, `completion`,
  `gui`, `benchmark`

A `scope` may not be one that LocaLM or another installed plugin uses.

The folder may not contain symbolic links or junctions.

## The Python module

`register(host)` runs each time the plugin is loaded: at server start, and when somebody switches it on. Attach everything through
`host`. LocaLM removes it again when the plugin is switched off, without a restart.

Import other files of your plugin with a dot: `from . import helper`. A plain `import helper` does not find them.

| Function | When it runs |
|---|---|
| `register(host)` | The plugin is loaded. Required. |
| `unregister()` | The plugin is unloaded. Clean up what `host` does not know about. |
| `on_install()` | After every install. A text it returns is shown to the person installing. |
| `on_first_use()` | Once, the first time the plugin is loaded. |
| `on_uninstall(delete_data=False)` | Before an uninstall on the Plugins page or over HTTP, if the plugin is loaded. `localm plugin uninstall` does not run it. |

If `on_install` raises an error, the plugin stays installed, the person sees the error, and `localm plugin install` ends with exit
code 1. It is skipped while a plugin named in `requires` is missing. To run it again, install your plugin again with `--force`.

`on_install` can run in two places. During an install on the Plugins page it runs on the server's event loop, so move slow work to a
thread. In `localm plugin install` it runs without the server and without `register()`, and the process ends soon after, so finish
the work before you return.

## The host API

What you attach:

| Method | What it does |
|---|---|
| `mount_router(router)` | Adds a FastAPI `APIRouter`. See the rules below. |
| `mount_static(directory, *, url_prefix="")` | Serves another folder of the plugin at `/plugins/<name>/` or your prefix. `assets_dir` is served without this call. |
| `register_tab(surface)` | Replaces what `[surface]` says while the plugin is loaded. Takes a `Surface` from `localm.plugins.contract`. |
| `add_settings(fields)` | Adds [settings](#settings). |
| `register_chat_hook(phase, fn, *, priority=0)` | Adds a [chat hook](#chat-hooks). |
| `register_model_role(descriptor)` | Declares a [model role](#model-roles). |
| `register_inference_backend(descriptor)` | Adds an [inference backend](#inference-backends). |
| `on_startup(callback)` | Runs `callback()` once the server's event loop is running. |
| `track(stop)` | Runs `stop()` when the plugin is unloaded. Use it to end a thread or timer. |

What you can use:

| Method | What it does |
|---|---|
| `plugin_config()` | The plugin's own settings, as a dict |
| `save_plugin_config(cfg=...)` | Replaces all of them with the dict you give |
| `set_global_config(request, key, value)` | Changes a LocaLM setting. `PermissionError` if only the owner may change it and the caller is not the owner; `ValueError` for an unknown key or a bad value. |
| `data_dir()` | The plugin's data folder as a `Path`, created when missing: `<data dir>/plugin-data/<name>/<data_subdir>`. Needs `data_subdir` in the manifest. |
| `engine()` | The engine that runs the current model |
| `driving_engine(engine=None)` | Context manager for a generation. It keeps the model from being unloaded meanwhile. Raises an `HTTPException` (503) if the model is already being unloaded. |
| `caller_is_owner(request)` | Whether the caller is the owner. Without any API key, everybody is. |
| `caller_principal(request)` | A stable id for the caller's key, or `None` without keys. Store it with what the caller creates. |
| `caller_owns(request, owner)` | Whether the caller may use something that `owner` (a stored id) created |
| `browse_dirs(path, request)` | Folders in `path`, for a folder picker. `PermissionError` if the caller has no access to the host's files. |
| `audit(event, data)` | Writes a line to the debug log |

Keep files in `data_dir()`. An uninstall that also deletes the plugin's data removes that folder and nothing else.

### Routes and permissions

- A path must start with `/api/` or `/v1/`. Use `/api/<plugin>/`.
- A path that LocaLM or another plugin already answers keeps the plugin from loading.
- With API keys set up, a caller needs a key with the plugin's `scope`. The owner's key always works. You can create a key for the
  scope once the plugin is installed. The plugin's page appears only for callers with such a key.
- Without API keys, requests must carry the token of the running server, which `ctx.authHeaders()` adds.

## Settings

Fields added with `add_settings` appear in **Settings** under **Plugins**, and in `localm plugin config <name>` while LocaLM is
running:

```python
from localm.plugins.contract import PluginSettingField
from localm.settings_schema import Widget


def register(host):
    host.add_settings([
        PluginSettingField("api_key", Widget.SECRET, "API key",
                           "Used to call the weather service.", admin_only=True),
        PluginSettingField("max_results", Widget.NUMBER, "Max results",
                           "Results per query.", default=5, min=1, max=50),
    ])
```

Read them with `host.plugin_config()`. It contains only what the user has set, so repeat the default:

```python
limit = int(host.plugin_config().get("max_results") or 5)
```

- You can use the widgets `TEXT`, `TEXTAREA`, `NUMBER`, `TOGGLE`, `SELECT` (needs `options`), `PATH`, `FOLDER`, `SECRET` and
  `LIST`.
- A `NUMBER` arrives as a decimal number, `8.0` for 8. Convert it if you need a whole one.
- `admin_only=True` hides a field from everybody but the owner. Use it for secrets, commands, addresses and script URLs.
- The value of a `SECRET` field is never sent to the page. `GET /v1/config`, its schema route and `localm info` leave it
  out too, for the owner as well. While a plugin is not loaded, LocaLM does not know which of its values are secret and
  shows none of its settings there.
- Changing settings needs the `config:write` permission. A key that may only use the plugin cannot change them.
- An empty value sets a field back to its default. A `TOGGLE` takes only true or false.

## A tool for the coding agent

A plugin can give the [coding agent](coder.md) a tool. This one needs no `register`. `plugin.toml`:

```toml
[plugin]
name = "wordcount"
version = "1.0.0"
description = "Counts words in a file."
entry = "tools"

[tools]
exports = ["count_words"]
```

`tools.py`:

```python
from pathlib import Path


def count_words(cwd, path):
    text = (Path(cwd) / path).read_text(encoding="utf-8")
    return f"{path} has {len(text.split())} words"


count_words.tool_description = "Count the words in a file."
count_words.tool_params = {
    "path": {"type": "string", "description": "File in the project", "required": True},
}
```

The first argument is the project folder. The rest arrive by name, as described in `tool_params`. The agent sees the tool as
`plugin_wordcount_count_words`.

- `exports` lists the functions. They are looked up in the `entry` module, or in the `register` module if there is no `entry`. A
  plugin with `register` can export tools too.
- The agent asks before every call, also with automatic approval on.
- A session opened with a shared `coder` key, or a scheduled job without shell access, gets no plugin tools.
- If the text comes from outside, such as a web page, return
  `ToolResult(ok=True, output=text, untrusted_output=True)` from `localm.plugins.coder.tools`. The agent then treats it as data and
  not as instructions.

## Chat hooks

A chat hook changes a message on its way to the model or the reply on its way back. [The smallest plugin](#the-smallest-plugin)
has one that adds an instruction.

| Phase | Function | When |
|---|---|---|
| `inlet` | `fn(messages, ctx)` returns messages | Before the model gets them |
| `stream` | `fn(token, ctx)` returns text | For each piece of a streamed reply. Must not be `async`. |
| `outlet` | `fn(text, messages, ctx)` returns text | On the finished reply. In a streamed reply the client already has the text, so this changes only what is recorded. |

`inlet` and `outlet` may be `async`. A hook that returns `None` changes nothing, except what it changed in `messages` itself. Hooks
with a lower `priority` run first.

A reasoning model writes its reasoning between `<think>` and `</think>`, and `stream` and `outlet` hooks get that text too. Leave
the two tags as they are, or the reasoning shows up in the answer.

Warning: hooks are transforms, not controls. A hook that raises an error is skipped and the chat goes on. Do not use one to enforce a
privacy or security rule.

### What a hook knows

| `ctx` field | Content |
|---|---|
| `model_id` | Name of the model |
| `stream` | Whether the reply is streamed |
| `request_id` | Id of this turn |
| `state` | A dict shared by the hooks of one turn. It starts with `client_id`, `capacity` (context size) and `thinking`. |
| `outcome` | In an outlet: `success`, or `length` when the reply hit its limit. An outlet does not run after an error. |
| `principal`, `scopes` | Id and permissions of the caller's key; empty without keys |
| `on_status` | In an inlet: a function that shows progress to a waiting client, or `None` |

`ctx.state["client_id"]` is `chat` for LocaLM's own chat and `coder` for the coding agent. Other programs usually send none. Check it
if your hook should leave their messages alone.

### Where hooks run

Hooks run for `/v1/chat/completions` and the routes built on it: `/v1/messages`, `/v1/responses`, and Ollama's `/api/chat` and
`/api/generate`. For `/v1/completions`, and for `/api/generate` with `raw`, only `stream` and `outlet` run.

They do not run for:

- `localm run --no-server`
- a chat turn forwarded to a peer (another LocaLM that has the model loaded; its own hooks run)
- scheduled chat and memory jobs (a scheduled coding job does run them)
- the MCP chat tool
- the coding agent's calls to a model in its own process
- background generation

## Model roles

A plugin that runs its own model pipeline can say which kinds of model it needs:

```python
from localm.plugins.contract import ModelRoleDescriptor


def register(host):
    host.register_model_role(ModelRoleDescriptor(
        role_id="poster-unet", label="Diffusion model", model_type="diffusion-unet"))
    host.register_model_role(ModelRoleDescriptor(
        role_id="poster-vae", label="VAE", model_type="vae", required=False))
```

`model_type` is one of the types LocaLM records for each model, see [managing models](managing-models.md). An unknown type raises an
error. `description` is optional.

`GET /api/models/roles` lists the roles of all active plugins. A role reserves and loads nothing, and it does not limit what a user
can pick.

## Inference backends

A plugin can run a model format that LocaLM does not load itself. The bundled
[exllama plugin](https://github.com/Matlan1/localm/tree/master/localm/plugins/builtin/exllama) does this for EXL2 and EXL3 models.

```python
from localm.plugins.contract import InferenceBackendDescriptor


def register(host):
    host.register_inference_backend(InferenceBackendDescriptor(
        name="mybackend", label="My runtime", claims=claims, create=create))
```

| Field | What it is |
|---|---|
| `claims(model_path)` | Returns `True` if the backend runs this file or folder. Keep it fast: read one small file at most. |
| `create(model_path, **opts)` | Returns the backend, not yet loaded: a subclass of `BaseBackend` from `localm.inference.backends.base`. `opts` has `device` and `n_ctx`; both can be `None`. |
| `refusal(model_path)` | Optional. Returns a sentence that says why this computer cannot run the model, or `None`. `localm add` shows it. |

Also do this:

- Put `capabilities = ["inference-backend"]` in the manifest. Without it, `localm run --no-server` does not find the backend.
- Run the model in a process of its own. `HFRunner(worker_target=(file, class_name))` from
  `localm.inference.backends._hf_runner` starts your worker class in one and handles crashes, cancelling and time limits. The worker
  file must not use relative imports.
- Return the video memory a load needs from `full_offload_vram_bytes()`. LocaLM uses it to decide which models to unload first.
- Raise `ModelRefusedError` in `load()` to show the user a reason.

LocaLM's own backends come first. A GGUF file, or a Hugging Face folder that LocaLM loads, never reaches a plugin. If several plugins
claim a model, the first one gets it, and plugins that ship with LocaLM are asked before others.

When the plugin is switched off, the server unloads the models that run on it. A scheduled job that is already running keeps its
model until it ends.

## Dependencies

`requires` names other plugins. If one is missing, your plugin is installed but left off. Once the missing one is installed, turn
yours on under **Plugins** or with `localm plugin enable NAME`. Uninstalling a plugin switches off the plugins that require it.

`requires_extras` names [extras of LocaLM](install.md#extras). They are not installed together with a plugin from a folder. Your
users install them with one more command:

```bash
localm plugin install-deps myplugin
```

For any other Python package, tell your users how to install it into LocaLM's Python environment. You can also ship it in
your folder and import it with `from . import NAME`. That does not work for a package that imports itself by its own name.

## What you save

In [privacy mode](privacy.md), which is the default, LocaLM keeps no traces of a chat. A plugin has to follow that itself. Check the
mode before you write anything that comes from a conversation:

```python
from localm.audit import SessionMode, effective_mode

if effective_mode("chat") != SessionMode.PRIVACY:
    save_history()
```

A plugin's settings are in the `plugins` part of `config.json` and are kept in every mode.

## Before you ship a plugin (checklist)

- The manifest loads without a warning, and `api_version` is 1.
- Every route goes through `host.mount_router`, under `/api/<plugin>/`.
- No secret is in `assets_dir`, and fields with secrets or commands are `admin_only`.
- Switching the plugin off and on works without a restart, and no thread keeps running.
- In privacy mode it writes nothing that comes from a conversation.
- No path, model name or key of your own computer is in the code.
- Anything it sends over the network is described in its README.

For a plugin inside the LocaLM repository, also follow
[CONTRIBUTING.md](https://github.com/Matlan1/localm/blob/master/.github/CONTRIBUTING.md).
