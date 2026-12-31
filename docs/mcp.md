# MCP

MCP (Model Context Protocol) lets AI programs use tools from other programs. LocaLM works in both directions:

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

- [Claude Desktop](#claude-desktop), [Claude Code](#claude-code) and [other MCP programs](#other-mcp-programs) can chat with your
  local models, make images and hand over coding tasks.
- [The coding agent](#give-the-coding-agent-more-tools) can use tools of other MCP servers.

Your models run on your computer. What a tool returns goes to the program that called it. With Claude Desktop or Claude Code, that
text is sent to Anthropic.

## Claude Desktop

1. Install the plugin:

   ```bash
   localm plugin install mcp
   ```

2. Print the settings Claude Desktop needs:

   ```bash
   localm mcp --print-config
   ```

   It prints a block like this, with the paths of your install:

   ```json
   {
     "mcpServers": {
       "localm": {
         "command": "/path/to/localm/python",
         "args": ["-P", "-m", "localm", "mcp"]
       }
     }
   }
   ```

3. In Claude Desktop, open the settings, then **Developer** and **Edit Config**. Paste the block into `claude_desktop_config.json`. If the file already
   has `mcpServers`, add only the `localm` part to it.
4. Quit Claude Desktop and start it again.
5. Ask: "Which models do I have in localm?"

If the terminal does not find `localm`, use `localm.bat` (Windows) or `./localm.sh` (Linux, macOS) in the LocaLM folder.

You do not have to start LocaLM yourself. Claude Desktop starts and stops it. A model is loaded when a tool first needs one.

## Claude Code

Install the LocaLM plugin, then add this repository as a marketplace and install the Claude Code plugin from it:

```bash
localm plugin install mcp
claude plugin marketplace add Matlan1/localm
claude plugin install localm@localm
```

This adds the tools and a skill that tells Claude when to use them. It needs the `localm` command on your PATH. If you do not have
that, use the command that `localm mcp --print-config` prints instead:

```bash
claude mcp add --scope user localm -- /path/to/localm/python -P -m localm mcp
```

If the block has an `env` part, add it as well, for example `-e LOCALM_HOME=/path/to/data` after `localm`.

## Other MCP programs

Any program that can start an MCP server over stdio works. Give it the `command`, `args` and `env` from
`localm mcp --print-config`. LocaLM opens no network port for MCP.

## The tools

"Reads" marks tools that change nothing, "deletes" the two that delete something. LocaLM tells the program about both, so that it can
ask you first. LocaLM itself does not ask.

### Chat and search

| Tool | What it does | |
|---|---|---|
| `chat` | Sends `prompt` to a local model. Optional: `model`, `system`, `images` (files up to 20 MiB, or `data:` URIs), `temperature`, `max_tokens`, `seed`. | |
| `embed` | Turns texts into vectors. Needs an embedding model: `setup_embeddings` downloads one. | |
| `rerank` | Sorts `documents` by how well they fit `query`; `top_n` limits the list. Needs a reranker model. | |
| `memory_recall` | Searches what LocaLM remembers about you. Needs the [memory plugin](memory.md). | reads |
| `memory_append` | Saves a fact about you, marked as unverified. Needs the memory plugin and `--memory-write`. | |

The two memory tools refuse in privacy mode, which is the default. Set **What is kept** or **Saved from chats** to
**Keep a log** or **Keep everything** to use them.

### Coding tasks and images

| Tool | What it does | |
|---|---|---|
| `run_coder_task` | Gives a whole task to the [coding agent](coder.md) and waits for the result. Needs the coder plugin. | |
| `start_coder_task` | Starts the same task and returns its id at once | |
| `coder_task_status` | Progress or result of a started task, or a list of all. `wait_seconds` waits for the end. | reads |
| `cancel_coder_task` | Stops a started task | |
| `generate_image` | Makes an image from `prompt`, optionally from an `input_image`. Needs the [image plugin](native-image.md). Returns the path of the file. | |

### Models

| Tool | What it does | |
|---|---|---|
| `list_models` | Your models with size and source | reads |
| `search_models` | Searches Hugging Face for GGUF models. `source: civitai` searches CivitAI for picture models and their parts. | reads |
| `list_model_files` | The files of a repository, and whether each fits your graphics card, or the files of a CivitAI version | reads |
| `pull_model` | Downloads a model and adds it under `name`. A chat model is loaded too, unless the call says `load: false`. | |
| `setup_embeddings` | Downloads the embedding model for `embed`, memory and document search, and adds it to your list. | |
| `remove_model` | Takes a model off the list and deletes its file if it is in LocaLM's own models folder or in that of its ComfyUI. `delete_file` also deletes one in a shared folder. | deletes |

`pull_model` takes any Hugging Face repository (`owner/name`) and any CivitAI version (`civitai:VERSION`). CivitAI files in older formats,
such as `.ckpt`, need `legacy_formats: true`, because they can run code when they are loaded. LocaLM checks such a file before it adds it,
and leaves it out when it finds something. If the
[model scan](models.md) finds something or cannot check everything, any other model is added but not loaded. `keep_anyway: true`
adds or loads it all the same.

### LocaLM itself

| Tool | What it does | |
|---|---|---|
| `server_activity` | What a running server of this install is doing, such as downloads | reads |
| `system_stats` | Load of processor, memory and graphics card | reads |
| `run_doctor` | The report of `localm doctor`; `scan_models: true` also scans your models | reads |
| `list_plugins` | LocaLM's [plugins](using-plugins.md) and which are on | reads |
| `install_plugin` | Installs a plugin that ships with LocaLM and turns it on. `with_deps: false` leaves out its Python packages. | |
| `enable_plugin` | Turns an installed plugin on | |
| `disable_plugin` | Turns it off | |
| `uninstall_plugin` | Removes a plugin, with `delete_data` also its data | deletes |

The list of tools is made when the server starts. After you install a plugin, restart the MCP program to see
the new tools.

## Options

Add an option to `localm mcp --print-config` and the printed block contains it, for example `localm mcp --print-config --no-images`.

| Option | What it does | Default |
|---|---|---|
| `--model NAME` | Model for calls that name none | `LOCALM_MODEL`, else the first chat model in your list |
| `--no-images` | Leaves out `generate_image` | |
| `--no-coder` | Leaves out the four coder tools | |
| `--no-memory` | Leaves out the memory tools | |
| `--memory-write` | Adds `memory_append` | off |
| `--coder-shell` | Lets a coding task run commands when the call says `yes: true` | off |
| `--coder-root DIR` | Coding tasks may only work in this folder or below | any folder |
| `--share-loaded-models` | Uses a model that a running LocaLM has already loaded, which saves video memory | off |
| `--print-config` | Prints the settings block and exits | |

### Which model answers

A call that names a `model` gets that model. Otherwise the default model answers. If the call has an image that it cannot read, an
installed model that can read it answers, and the result says so.

With **Model autoswitch** (`model_autoswitch`) on **Whenever the model lacks something** (`auto`), this also
happens for a coding task when the default model cannot use tools, and for a conversation longer than it supports.

With `--share-loaded-models`, LocaLM looks for other LocaLM servers of your user account on this computer. It uses one from another
install only if that has no API key. It never uses one that would record more of the chat than your own settings allow.

## Coding tasks

`run_coder_task` and `start_coder_task` need `task` and `cwd`, the project folder. The agent changes files there without asking,
because nobody is there to answer.

- **Commands:** it cannot run shell commands or tests, unless you start the server with `--coder-shell` and the call has `yes: true`.
- **Web:** with **Network access** on **Ask first**, its web and browser tools are refused. Set **Network tools in unattended coder runs** to
  **Allow** to permit them.
- **Length:** `max_turns` limits the number of steps (default 40, `0` for no limit). There is no time limit unless the call has
  `timeout_seconds`.
- **Language:** `language` sets the version, such as `python@3.13`. `toolchains` names the interpreter or compiler and needs
  `--coder-shell`.

Many programs give up on a tool call after a while, often 60 seconds. Use `start_coder_task` there and ask `coder_task_status` for the
result. The task runs on until it ends or the MCP server stops. The results of the last 50 tasks are kept until then.

## Images

`generate_image` uses the backend you chose for the [image plugin](native-image.md). In privacy mode the image is deleted when the MCP
server stops, unless you keep media in [privacy mode](privacy.md) or the call has an `output_path`.

Optional: `negative_prompt`, `seed`, `guidance`, and for a change to an existing picture `input_image` with `denoise` (how much to
change, 0 to 1). The input picture must be in `uploads`, `gui_images` or `mcp-images` in
your data folder, so you can change a picture this tool just made.

`output_path` must be a new `.png`, `.jpg`, `.jpeg` or `.webp` file. A relative path goes into `mcp-images` in your data folder. An
absolute path must be inside `mcp-images` or `gui_images` there.

## What uses the internet

- `search_models` and `list_model_files` ask Hugging Face or CivitAI.
- `pull_model` and `setup_embeddings` download models. With **Network access** on **Allow**, `embed` and `memory_recall` also download the
  embedding model if it is missing.
- `install_plugin` installs Python packages, and for `voice` also a speech model.
- `generate_image` downloads its runtime on first use. With a ComfyUI on another computer, the prompt and the input image go there.
- A coding task can use the web, see [above](#coding-tasks).

[Network access](network.md) explains the switch that turns most of this off, and what it does not cover.

## Give the coding agent more tools

The [coding agent](coder.md) can start MCP servers and use their tools. List them in `.localcoder/config.toml` in your project:

```toml
[mcp.servers.time]
command = "uvx"
args = ["mcp-server-time"]
```

Then start the agent:

```bash
localm coder
```

It shows the servers and asks whether to run them. Answer `y` for this session, or `a` for always. The tools are now called
`mcp_time_...`, after the name in the config file. After you answered `a`, `localm coder doctor` checks each server and counts its
tools.

If you have a block for Claude Desktop, each entry of `mcpServers` becomes one `[mcp.servers.NAME]` table with the same `command`,
`args` and `env`.

| Key | What it does | Default |
|---|---|---|
| `command` | Program to start: a name on your PATH or a path | required |
| `args` | List of arguments | none |
| `env` | Extra environment variables, for example `env = { API_KEY = "KEY" }` | none |
| `trusted` | `true`: its tools run without asking | `false` |
| `startup_timeout` | Seconds to start and list its tools | 60 |
| `tool_timeout` | Seconds one call may take | 120 |

### Trust

Warning: an MCP server is a program that runs with your user account, your files and your environment variables. Use only servers you
trust.

There are two separate decisions:

1. **May the server start?** A project you downloaded can bring its own servers. None starts until you
   [trust the project](coder.md). If its config changes, you are asked again. A script the server runs can change without that, so
   read it too.
2. **May its tools run without asking?** By default the agent asks before every call, also with `--yes`. A run that cannot ask refuses
   the call. `trusted = true` turns the question off for all tools of that server.

The agent is told to treat what a server returns as information and not as instructions, also with `trusted = true`.

A session opened with a shared `coder` key, or a scheduled job without shell access, starts no MCP servers.

### On Windows

- `npx` and other `.cmd` or `.bat` files work as `command`.
- For a script, `command` is the interpreter: `command = "node"` and `args = ["server.js"]`.
- For a program in the project folder, write its full path: `command = "C:\\path\\to\\project\\server.exe"`.

## Problems

| Problem | What to do |
|---|---|
| No LocaLM tools in Claude Desktop | Run `localm plugin status`: `mcp` must be on. Print the block again and compare it with the config file. Quit Claude Desktop completely and start it. |
| One tool is missing | Its plugin is off or an option hides it, see [the tools](#the-tools). Restart the MCP program after a change. |
| "The image plugin is not installed" or similar | `localm plugin install image`. The message of `generate_image` names what else is missing. |
| ComfyUI is on another address | `localm config comfy_api_url http://HOST:8188` |
| The agent says a server's command was not found | Use the full path as `command`. |
| A server fails to start | The warning contains the last lines the server printed. Run its command yourself in a terminal: a working server waits silently. |
| A server is too slow to start | The first `npx` or `uvx` run downloads the package. Raise `startup_timeout`. |
| A server's tools are missing | Trust the project (`/hooks` in a session shows the state), then check with `localm coder doctor`. |

If a server crashes, the agent says so and starts it again at the next call.
