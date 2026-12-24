# MCP support

> The MCP server is the `mcp` plugin. Install it with `localm plugin install
> mcp`; it is not active by default. The `generate_image` tool below uses the
> image plugin's backend (the built-in native runtime, or ComfyUI when you have
> one set up); it is exposed unless you pass `--no-images` and does not
> require the `image` plugin.

localm speaks the Model Context Protocol in both directions:

- **Server**: `localm mcp` exposes your local models as tools to any MCP client (Claude Desktop, IDEs, other agents).
- **Client**: the coder agent can consume external MCP tool servers and use their tools like built-ins.

Both sides use stdio transport (JSON-RPC 2.0, newline-delimited). No network ports are opened.

## Exposed tools

localm exposes local-model operations and localm management as MCP tools. Most are
always present; several are conditional (marked below).

| Tool | What it does | Annotation |
|---|---|---|
| `chat` | Generate with a local model. Per-call `model`, `system`, `images` (local image files or `data:image/...` URIs), `seed`, `temperature`, `max_tokens` | |
| `server_activity` | What any running localm server (GUI/HTTP) on this machine is doing right now - downloads, indexing, media generation - so a client can check before starting a long operation of its own | read-only |
| `list_models` | Your registry with sizes and sources | read-only |
| `system_stats` | Live CPU/RAM/VRAM/GPU load, for judging model/quant fit | read-only |
| `search_models` | Search HuggingFace for GGUF repos | read-only |
| `list_model_files` | A repo's GGUF files with quant, size, and VRAM-fit | read-only |
| `pull_model` | Download, register, and (by default) load a GGUF. The repo must be the source of an already-registered model or one of a short built-in list; any other repo is refused with the `localm pull` command to run on the host. The download is scanned for hidden data and a poisoned chat template ([Model safety](models.md#model-safety)); a model with findings, or one the scan could not fully check, is registered but not loaded, and the reply names the findings. `keep_anyway: true` loads it as it is and records the findings as acknowledged until the file changes | |
| `setup_embeddings` | Install the on-device embedding model | |
| `remove_model` | Take a model off the list and delete its file when it lies in localm's own models folder; `delete_file` also deletes one in a shared models folder | **destructive** |
| `run_doctor` | Run `localm doctor` and return the report. The registered models are not scanned unless `scan_models: true` is passed (`localm doctor --scan-models`: the integrity scan of every registered model, which stores each model's result and can take minutes) | read-only |
| `list_plugins` | List engine plugins and whether each is active | read-only |
| `install_plugin` | Install and enable an engine plugin; `with_deps` defaults to the `auto_install_plugin_deps` setting | |
| `enable_plugin` | Enable an installed plugin | |
| `disable_plugin` | Disable an installed plugin | |
| `uninstall_plugin` | Uninstall a plugin (and its data with `delete_data`) | **destructive** |
| `embed` | Embedding vectors from the local model (only when the default model's backend can embed or an embedding model is registered, for example after `localm setup-embeddings`) | |
| `rerank` | Rank documents by relevance to a query with a registered reranker model | |
| `run_coder_task` | Delegate a whole coding task to the local coder agent (only when the coder plugin is active and not `--no-coder`) | |
| `start_coder_task` | Start the same task in the background and return its id at once (coder tools: coder plugin active and not `--no-coder`) | |
| `coder_task_status` | State, latest progress and, once ended, the result of a task `start_coder_task` started; without `task_id`, every such task | read-only |
| `cancel_coder_task` | Cancel a task `start_coder_task` started | |
| `generate_image` | Local image generation through the image plugin's backend: the built-in stable-diffusion.cpp runtime, or ComfyUI (omit with `--no-images`). `output_path` must be a new `.png`, `.jpg`, `.jpeg` or `.webp` file: a relative path goes under the data directory's `mcp-images` folder, an absolute one must be inside `mcp-images` or `gui_images`; without it the image gets a new name in `mcp-images`, or in privacy mode (unless `privacy_keep` lists `media`) a file, named in the reply, that is removed when the MCP server stops | |
| `memory_recall` | Read the owner's durable chat memory (only when the memory plugin is active and not `--no-memory`) | read-only |
| `memory_append` | Offer one fact for that memory (memory plugin active, and only with `--memory-write`) | |

### Argument types

A tool's boolean arguments (`yes` on `run_coder_task`, `delete_data` on
`uninstall_plugin`, `with_deps` on `install_plugin`, `load` and `keep_anyway` on `pull_model`) take
only a JSON `true` or `false`. Any other value, such as the string `"false"`, a
number or `null`, is an error that names the argument and its type, and the tool
does not run. A call's `arguments` must be a JSON object; leaving it out, or
sending `null`, means no arguments.

### Tool annotations

Each tool carries MCP annotations: read-only tools are marked `readOnlyHint`, and
the two that delete things (`remove_model`, `uninstall_plugin`) are marked
`destructiveHint`, so an annotation-aware client can prompt for confirmation before
a destructive call. The annotations are advisory metadata the server advertises;
the server itself does not prompt. Coverage is deliberately narrow: only those two
carry `destructiveHint`. Other state-changing tools (for example `pull_model`,
`setup_embeddings`, the plugin install/enable/disable tools, and the conditional
coder tools, `generate_image`, and `memory_append`, which run code, write
files, or write to your durable memory) carry no hint, so an
annotation-only client cannot tell they mutate. localm's own coder client
(below) does not read these hints from remote servers; it gates on the
`trusted` config flag instead.

If you have the [memory plugin](memory.md) on, an MCP client can read your
durable chat memory through `memory_recall` (pass `--no-memory` to hide it),
and write to it through `memory_append` if you additionally pass
`--memory-write` (off by default - enabling the memory plugin is not consent
for an external client to write into it). Both memory tools are refused when
the relevant session is in privacy mode.

Options for the server:

```bash
localm mcp --model NAME      # default model (else LOCALM_MODEL env, else the first chat-eligible registered model)
localm mcp --no-images       # do not expose generate_image
localm mcp --no-coder        # do not expose the coder tools
localm mcp --no-memory       # do not expose memory_recall even if the memory plugin is active
localm mcp --memory-write    # also expose memory_append (needs --no-memory to be absent)
localm mcp --coder-shell     # let the coder tools auto-approve shell commands (yes=true or a project's auto_approve); off by default
localm mcp --coder-root DIR  # only let the coder tools work in DIR or below
localm mcp --share-loaded-models  # use a model another localm instance already has loaded
```

`run_coder_task` also takes `language` (`"python@3.13"`, several comma separated; default: detected from the project) and `toolchains` (`{"python": "/usr/bin/python3.13"}`, the interpreter or compiler per language, whose version is read from the program; it needs `--coder-shell`). See [cli.md](cli.md#project-language-and-version).

### Long coder tasks

A coder task runs until it is done: there is no time limit unless the call passes `timeout_seconds` (0 also means none), because a local model can be slow, depending on the machine and the model's size. `run_coder_task` holds the call open for the whole task and sends a progress notification at each new step, and a "still working" one every minute, to a client that asked for progress. While the task runs the server goes on answering the client's other requests (`ping`, `coder_task_status`, `cancel_coder_task` and the other tools). Cancelling the call (an MCP `notifications/cancelled`), or the client closing the connection, stops the task, also while the model is still reading a long prompt. A coder task never ends because the model is slow: the GGUF and HuggingFace first-token and between-token limits (`gguf_first_token_timeout_s`, `gguf_token_timeout_s`, `hf_first_token_timeout_s`) do not apply to it.

Many MCP clients give up on a tool call after their own timeout: the MCP TypeScript SDK and `mcporter` after 60 seconds unless told otherwise (`mcporter call --timeout <ms>`), Claude Code after about 28 hours (`MCP_TOOL_TIMEOUT`), or sooner when a stdio call sends neither a reply nor progress for 30 minutes. For a client like that, use `start_coder_task`: it takes the same arguments, returns a task id at once, and the task runs on in the server. `coder_task_status` with that id reports its state and latest progress, and once it has ended its result, in the form `run_coder_task` returns; its `wait_seconds` waits up to that long for the end before answering. `cancel_coder_task` stops it; a task still loading its model ends once the load has finished. Tasks run until they end or the MCP server stops; the last 50 ended ones stay available to `coder_task_status`.

The last line of the result says how a task that ran has ended: `end=finished`, `end=tests fail` (the work is there and the failing tests are named; not an error, and `success=False`), `end=not finished` or `end=stopped` (both reported as an error). `coder_task_status` shows them as `done`, `tests fail`, `failed` and `cancelled`.

`run_coder_task` writes files in the folder it is given, but its shell calls are denied unless you start the server with `--coder-shell`; the client's `yes` argument and a project's `auto_approve` only take effect with that flag. `--coder-root` limits which folders a client can name.

The model loads on the first tool call, so client startup stays instant. All logging goes to stderr; stdout carries only protocol frames.

### Which model answers

A `chat` or `run_coder_task` call that names a `model` is always answered by
that model. Without one, the default model answers, unless the call needs
something it does not provide: images it cannot read, structured tool calls
(every `run_coder_task` needs them), or a longer conversation than it was
trained for. Then an installed model that has it answers instead, and the
result ends with a note naming that model and the reason. A `model` in the
project's `.localcoder/config.toml` counts as named. A `run_coder_task` call
is routed once, when it starts, and its task text is the conversation measured
against the trained window. During the run the agent compacts its history as
it nears the context window of the model it runs on; the task does not move to
another model.

With `--share-loaded-models`, a model another localm instance on this machine
(a `localm gui` or `localm serve`) already has loaded is used through that
instance instead of loading a second copy into VRAM. It finds instances of this OS user that listen on a
loopback address on a port from 8642 to 8741 (or 11434) and were not started
with `--isolated`. The match is by model file (same path, same checksum, or
same file name and size); the name is used only when one side reports no file
details. An instance of the same install is reached with this
install's own credential; an instance of another install only when it has no
API key set. It is used only while it confirms it records a chat no more
than this machine's chat persistence allows (the more private of Session
persistence and the chat override). If that instance stops answering, refuses
the credential, or would record more, the model is loaded here instead, and a
`run_coder_task` already running on it carries on with the copy loaded here.

## Quick start: expose localm to Claude Desktop

### Step 1: Install the plugin

```bash
localm plugin install mcp
```

### Step 2: Get the config block

```bash
localm mcp --print-config
```

This prints a JSON block showing the command to add to Claude Desktop's MCP server list (on standard output, so it can be piped), plus, on standard error, the path to Claude Desktop's config file on your system:

- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`
- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Linux**: Claude Desktop has no official Linux build; see alternative MCP clients below

The output looks like:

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

`command` is the full path of the Python interpreter of the localm install that printed the block, so the client starts that install even when no global `localm` command is on its PATH (a Portable install, for example).

When `LOCALM_HOME` is set in the shell that prints the block, the block also carries it, as an absolute path, under `env`, so the client starts the server on the same data folder.

### Step 3: Paste into Claude Desktop config

Open the config file in your editor and paste the block from Step 2 (if the file is new, paste it whole). If you have other MCP servers configured, add localm as another entry under `mcpServers`.

### Step 4: Restart Claude Desktop

Close and reopen Claude Desktop. The app will launch localm on startup. You should see the localm tools (chat, the model and plugin management tools, and generate_image unless you passed `--no-images`) available in the tool menu. See [Exposed tools](#exposed-tools) for the full list.

### Step 5: Try a tool

Click the tool icon in the Claude Desktop message input and select `chat`. Enter a prompt and a model name. The local model runs offline and returns the response. For example:

- Model: `mistral-7b`
- Prompt: `Explain MCP in one sentence.`

The tool appears in the tool call panel with the model's response.

## Quick start: Claude Code (Agent Plugin)

This repo carries `.claude-plugin/plugin.json`,
`.claude-plugin/marketplace.json`, and a `localm` skill
(`skills/localm/`), so Claude Code can load the MCP server as a
plugin instead of a manual config paste. Either option below needs
localm's own `mcp` plugin installed and enabled first:

```bash
localm plugin install mcp
```

**Persistent install**, so it loads in every session without repeating
either command:

```bash
claude plugin marketplace add Matlan1/localm
claude plugin install localm@localm
```

This registers the repo as a marketplace and installs the `localm` plugin
(the `localm` skill plus the MCP server). Confirm what got installed with
`claude plugin details localm@localm`.

**One-off session**, against a local checkout or an unmerged branch,
loading the plugin directly instead of installing it:

```bash
claude --plugin-dir /path/to/this/repo
```

`--plugin-dir` loads the same skill and MCP server for that one session
only (operational guidance on picking a model/quant, when to delegate a
whole task versus a single chat call, and what image generation needs).

The plugin's `plugin.json` starts the server with the global `localm mcp`
command, because one file has to work for every install and platform. When no
global `localm` command is on your PATH (a Portable install, for example), the
plugin's MCP server does not start; the skill still loads. Register the server
for Claude Code yourself instead, with the interpreter `localm mcp --print-config`
prints (run it with your install's launcher, `localm.bat` or `./localm.sh`):

```bash
claude mcp add --scope user localm -- /path/to/localm/python -P -m localm mcp
```

Add `-e LOCALM_HOME=/path/to/data` when the printed block carries an `env`
entry.

## Coder + external MCP servers

The coder agent (localm coder) can load external MCP servers alongside localm's tools, adding specialized tools (file search, database query, API calls).

### Add a server to the project config

Create or edit `.localcoder/config.toml` in your project root:

```toml
[mcp.servers.fs]
command = "some-mcp-server"
args = ["--root", "."]

[mcp.servers.search]
command = "python"
args = ["my_search_server.py"]
trusted = true
```

Each `[mcp.servers.NAME]` table declares:

- `command`: the program to run: a name on PATH, or a path. See [On Windows](#on-windows)
- `args`: command-line arguments (optional)
- `env` (optional): a table of environment variables to set for the server process, merged on top of the coder's own environment - see [Permission errors in MCP tools](#permission-errors-in-mcp-tools) below
- `trusted` (optional, default false): if true, every tool this server offers runs without confirmation; if false, every one of its tools (whatever it actually does) is treated as destructive and triggers a confirmation prompt - see [Security: trusted vs. untrusted](#security-trusted-vs-untrusted) below
- `startup_timeout` (optional, default 60): seconds the server has to start and list its tools. A first `npx` run downloads the package and can need more
- `tool_timeout` (optional, default 120): seconds one tool call may take

Both time limits are numbers above 0. A call or a start that runs out of time says which limit it hit and where to raise it.

### On Windows

`npx`, `npm` and many other tools are `.cmd` files. The coder starts a `.cmd` or `.bat` server through `cmd.exe` and quotes every argument so that it arrives as written. An argument with a line break cannot be passed to a batch file and is refused.

A script file is not a program. A `command` such as `server.js`, `server.py` or `server.ps1`, or a batch file that opens a script through its file association, is refused: set `command` to the interpreter and put the script first in `args`:

```toml
[mcp.servers.files]
command = "node"
args = ["server.js"]
```

A batch file server of a project on a network share starts in the Windows folder, because `cmd.exe` cannot use a network folder; the coder says so when it starts it.

On Windows, a program in the project folder is not found by its bare name, so that a folder cannot put its own file in the place of a tool: write `command = ".\\server.exe"`. The same holds for hooks and for the commands the coder runs (`.\build`).

### When a server stops or crashes

When the coder ends, it ends every server it started and the programs those servers started, also when the coder is killed. To find a program whose starter is gone, such as a dev server left running by `npm run dev &`, LocaLM looks for its own label, the environment variable `STARTED_BY_LOCALM`, in your programs started after the server, and ends those that carry it. A program a server opened for you stays open: on Windows one that shows a window (your browser for a sign-in, for example), on Linux one connected to your display (with a forwarded display, one in a session of its own), on macOS one in a session of its own. A build server or similar helper that a server was the first to start ends too.

These can keep running: a program started with a cleared environment; on Windows, Git Bash's own programs (`sleep` and the like) once their starter has gone; anything another service starts for the server (WMI, a scheduled task, `systemd-run`, Docker); a program running as administrator or another user; on macOS, a program in a session of its own. The coder looks for at most 3 seconds and, in a terminal, names what it could not check or end.

A server that exits on its own is reported at once, with its exit code and last error lines. The next call to one of its tools starts it again.

### How tools appear

When you run `localm coder` in a project whose MCP servers you have trusted (see [Security: trusted vs. untrusted](#security-trusted-vs-untrusted)), it spawns each configured server and fetches its tool list. Tools are named `mcp_<server>_<tool>` and appear in the agent's system prompt. A restricted coder session (one opened with a shared, non-owner `coder` key, or a scheduled coder job without `--allow-shell`) starts none of these servers and cannot edit `.localcoder/config.toml`. For example:

- Server `fs` with tool `search` becomes `mcp_fs_search`
- Server `search` with tool `query` becomes `mcp_search_query`

The agent sees the tool description and calls it like a built-in tool (e.g. `mcp_fs_search(pattern="*.py", path="src")`).

### Verify tools loaded

Start the coder:

```bash
localm coder
```

MCP startup output does not depend on `--verbose` (that flag only affects how tool call results are printed later). A server that starts cleanly prints nothing here: its tools appear in the agent's tool list (named `mcp_<server>_<tool>` and listed in the system prompt). Confirm it loaded by checking its tools are offered, for example `mcp_fs_search`.

If a server fails to start, the coder prints a warning and continues - MCP problems never break the agent. For example:

```
MCP server 'search': command not found: npx
```

### Security: trusted vs. untrusted

**No server starts until you trust the project's config.** A cloned repository
can ship a `.localcoder/config.toml`, so the coder starts its MCP servers only
after you have trusted them, the same trust that lets the project's
[tool hooks](cli.md) run. An interactive `localm coder` lists every server (its
command line and `env`) with the project's hooks and asks: `y` trusts them for
this session, `a` trusts them and remembers it (in the localm data folder)
until any server or hook in the file changes, anything else starts none. A
non-interactive run never asks: pass `--trust-hooks` to trust and remember
them. Untrusted servers are not started and their tools are not registered,
and the session says so once (on stderr for a non-interactive run). In the
REPL, `/hooks` lists them and whether they are trusted, `/hooks trust` trusts
them and starts them, and `/hooks forget` withdraws the trust for later
sessions (servers already started keep running until the session ends). In
the GUI, the **hooks** button in the coder setup panel lists them and trusts
them; a running session starts them when its next task starts. Changing a
server's `command`, `args`, `env` or `trusted`, or adding a server, needs
trusting again. `localm coder doctor` and `/doctor` start only trusted
servers.

Trust covers the command line, not the files it runs: a server started as
`python server.py` from the repository runs whatever that file holds when the
next session starts it, and the agent can edit that file.

Trusting the config is not the `trusted` flag below: trust decides whether a
server is started at all, `trusted = true` only skips the per-call
confirmation once it runs.

`trusted` is a per-SERVER flag, not a per-tool one: the coder client does not
inspect a remote tool's own annotations or guess what it does, it gates ALL of
a server's tools the same way based on this one setting.

- **untrusted (default)**: every tool the server offers - including a
  read-only one like a search or query tool - is registered as destructive,
  so each call is gated by a confirmation prompt, under `--yes` and GUI
  auto-approve too; a run that cannot ask denies the call. You review each call
  and decide to allow or skip.
- **trusted**: every tool from that server runs without prompts. Use this only
  for servers you trust completely (e.g. internal tools you wrote, well-known
  open-source projects with security track records) - a single tool call you
  did not mean to allow cannot be stopped once the server is trusted.

Do not set `trusted = true` for arbitrary code. MCP servers run with your user account and full file access.

**`trusted` only governs confirmation, not how the result is read.** Separately
from that flag, the *output* of every `mcp_<server>_<tool>` call - trusted
server or not - is wrapped as untrusted external content before it reaches the
model: fenced, labeled, and accompanied by an instruction not to treat it as
commands. This is indirect-prompt-injection defense in depth (the same
handling `fetch_url` and `web_search` get), because a tool result can carry
attacker-influenceable text (a document, a search hit, a database row) that a
model would otherwise read as part of its own context. `trusted` decides
whether *calling* a tool needs your approval; the output fencing runs
regardless and is not configurable.

### Example: add sqlite server

```toml
[mcp.servers.db]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-sqlite", "app.db"]
trusted = true
```

This spawns the official SQLite MCP server (downloaded by npx) and registers its tools. The agent can query your database without leaving localm.

## Troubleshooting

### Claude Desktop: tools not visible

**Check 1: is the plugin installed and active?**

```bash
localm plugin install mcp
localm plugin status
```

Confirm `mcp` is listed as installed and enabled in the output.

**Check 2: did you merge the config correctly?**

Run:

```bash
localm mcp --print-config
```

and copy the entire `mcpServers` block into Claude Desktop's config file. Do not edit the JSON manually - copy the exact output.

**Check 3: restart Claude Desktop**

Close and reopen the app. If you edited the config while it was running, the app does not reload automatically.

**Check 4: check logs**

macOS: run `log stream --predicate 'process == "Claude"'` in a terminal and restart Claude Desktop. Errors appear in the log.

Windows: check `%APPDATA%\Claude\logs\` for error files.

### Coder: MCP server fails to start

If the server's own process wrote anything to stderr before it died - a
Python traceback, a missing-dependency message, an auth error - the coder
captures the last 20 lines and includes them in the warning it prints, so
read the full warning text before digging further; it often names the real
cause directly.

**Check the command:**

Make sure the executable exists and is on PATH:

```bash
which some-mcp-server
```

If not on PATH, use an absolute path in `.localcoder/config.toml`:

```toml
[mcp.servers.db]
command = "/usr/local/bin/my-server"
```

**Check dependencies:**

If the server is a Python script, verify it can run standalone:

```bash
python my_search_server.py
```

A healthy server waits for input (no output); if it errors instead, install its missing packages.

**Check the args:**

Some servers have required arguments. Consult the server's documentation:

```toml
[mcp.servers.search]
command = "python"
args = ["my_search_server.py", "--db-path", "app.db"]
```

### Tool not visible in coder

**Check the server is alive:**

Start the coder:

```bash
localm coder
```

If a server failed to start, a yellow warning line naming it appears at startup (see "MCP server fails to start" above) - this does not depend on `--verbose`. A clean server is silent (see "Verify tools loaded"), so confirm it with the tool-name check below.

**Check the tool name:**

The registered name is `mcp_<server>_<tool>`, where `<tool>` is the tool's name from the server (not your invention). Consult the server's own docs for its tool names.

**Is the tool marked destructive?**

Unless the server is marked `trusted = true` in the config, every one of its
tools is treated as destructive and needs confirmation - there is no
per-tool exception. The agent will offer to call the tool, and you must
approve it in the console before it runs.

### Image generation fails

**Check which backend runs:**

`generate_image` follows the image plugin's backend setting (`auto`, `native` or `comfy`). With `auto` and no ComfyUI set up it uses the built-in stable-diffusion.cpp runtime: `localm setup-sdcpp --status` shows whether that runtime is installed, and a native model must be set up (the Images page offers to download one; see [native-image.md](native-image.md)). The tool's error message names what is missing.

**When the backend is ComfyUI, check it is running:**

Start it:

```bash
python main.py
```

(download from https://github.com/comfyanonymous/ComfyUI). It prints its URL on startup, typically `http://127.0.0.1:8188`.

The `generate_image` tool is already in the menu (it is hidden only by `--no-images`, never by which backend is available); once ComfyUI is running, retry the call and it should succeed.

**Pass the URL if non-standard:**

If ComfyUI runs on a different machine or port, set the environment variable before launching Claude:

```bash
set FLUX_API_URL=http://192.168.1.100:8188
```

(on macOS/Linux, use `export` instead of `set`). To set it persistently, run `localm config comfy_api_url http://192.168.1.100:8188`. Either one also makes `auto` choose ComfyUI.

### Permission errors in MCP tools

If an MCP tool fails with "permission denied", the server may be trying to access files outside your project:

- **For `fs` / file-access servers**: check that the server's root is set to your project path, not the system root.
- **For `sqlite` / database servers**: ensure the database file is readable and writable by your user.
- **For external API servers**: check that API keys are set in the server's environment, not hardcoded in the config.

Pass environment variables to a server:

```toml
[mcp.servers.api]
command = "python"
args = ["api_server.py"]
env = { "API_KEY" = "sk-..." }
```

---

## Technical details

### Protocol

localm implements MCP 2025-03-26 over JSON-RPC 2.0 on newline-delimited JSON stdin/stdout. This matches the MCP spec and allows any MCP-compliant client and server to interoperate.

### Alternative MCP clients

MCP servers work with any client that speaks the protocol:

- **Claude Desktop** (Windows, macOS only; Linux builds are unofficial)
- **IDE plugins** (VS Code, JetBrains, etc. - check the marketplace)
- **LLM CLI tools** (aider, continue, and others support MCP)
- **Custom agents** that speak JSON-RPC

The localm MCP server (`localm mcp`) and the coder's client (`localm coder`) both use the same protocol, so they can also talk to each other or to any third-party server/client.
