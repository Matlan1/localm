---
name: localm
description: >
  Operational guidance for localm's MCP tools: offline chat, model search and
  download, checking capacity before loading a model, delegating a whole
  coding task instead of one-shot chat calls, and what image generation
  needs. Load this before calling any localm tool for the first time in a
  session, or when choosing between localm's tools for a task.
---

# localm

localm runs AI models on this computer and offers them as MCP tools: chat, embeddings, model search and download, diagnostics, coding
tasks and image generation.

## Which tools are there

The list depends on how the server was started and which localm plugins are on. Check what this session offers before you plan with a
tool.

| Tool | Offered when |
|---|---|
| `run_coder_task`, `start_coder_task`, `coder_task_status`, `cancel_coder_task` | The `coder` plugin is on, no `--no-coder` |
| `generate_image` | No `--no-images`. Calls also need the `image` plugin. |
| `embed` | An embedding model is registered (the user runs `localm setup-embeddings` in a terminal; the tool `setup_embeddings` does not register it), or the default model can embed |
| `memory_recall` | The `memory` plugin is on, no `--no-memory` |
| `memory_append` | Also needs `--memory-write` |

The other tools are always there. The list is made when the server starts. After a plugin is installed or turned on, its tools appear
only when the user reconnects this MCP server.

`memory_recall` and `memory_append` refuse in privacy mode, which is localm's default. The user has to change the mode.

## Before you load or download a model

1. Call `server_activity`. It shows what a running localm server of this install is doing, so that you do not start a second download
   or image.
2. Call `system_stats` to see how much video memory is free.
3. Find a model with `search_models`, then call `list_model_files` for its repository. Each file has a fit: `fits`, `tight`,
   `too-big`, or `experts-in-ram` (a mixture-of-experts model whose experts go to main memory). It is measured against the total video
   memory.
4. Take a smaller quant if memory is tight. localm unloads another model by itself when it needs the room.

`pull_model` accepts only a repository that a registered model came from, `bartowski/Qwen2.5-7B-Instruct-GGUF` and
`TheBloke/Mixtral-8x7B-v0.1-GGUF`. For any other, ask the user to run `localm pull <repo>:<file>`. The refusal contains the command.

If the reply says that the scan found something in the model, tell the user. Do not set `keep_anyway` on your own.

## `chat` or `run_coder_task`

- `chat` is one prompt and one answer. Use it for a question, a summary or a rewrite. It reads images, but no other files, and changes
  nothing.
- `run_coder_task` gives a whole coding task to localm's own agent and waits for the result. Use it for a piece of work you can
  describe completely.
- `rerank` sorts documents by how well they fit a query. It needs a registered reranker model.

`run_coder_task` needs `task` and `cwd`, the project folder. The agent edits files there without asking.

- It can run shell commands and tests only if the server was started with `--coder-shell` and the call has `yes: true`. Otherwise these
  are refused, and the result names them.
- `max_turns` limits the steps (default 40, 0 for no limit). There is no time limit unless you pass `timeout_seconds`. A local model
  can be slow.
- If the task may take longer than your own tool timeout, call `start_coder_task` with the same arguments. Then ask
  `coder_task_status` with `wait_seconds` below your timeout until it has the result. `cancel_coder_task` stops it.

The result ends with how the task ended. `end=tests fail` means the work is there but tests fail: ask for them to be fixed, do not start
over.

## `generate_image`

It uses the backend of the `image` plugin: the built-in one or ComfyUI. If the plugin is missing, call `install_plugin` with `image`.
Other errors say what is missing.

The reply contains the path of the file and the seed. Pass the seed again to repeat the image or vary it. In privacy mode, a file
without an `output_path` is deleted when the MCP server stops.

The address of ComfyUI is a setting of localm (`comfy_api_url`), not an argument.

## localm's own plugins

`install_plugin`, `enable_plugin`, `disable_plugin`, `uninstall_plugin` and `list_plugins` manage the plugins of localm, such as
`coder`, `rag` and `memory`. They have nothing to do with Claude Code plugins.

## Tools that delete

There is no undo, so ask the user first.

- `remove_model` takes a model off the list and deletes its file if it is in localm's own models folder. `delete_file: true` also
  deletes a file in a shared folder.
- `uninstall_plugin` removes a plugin and, with `delete_data`, its data.

## What uses the internet

Models run offline. These tools can use the network:

- `search_models` and `list_model_files` ask Hugging Face.
- `pull_model` and `setup_embeddings` download models.
- `embed` and `memory_recall` download the embedding model if it is missing and localm's network access (`net_mode`) is `allow`.
- `install_plugin` installs Python packages, unless `with_deps` is false. For `voice` it also downloads a speech model.
- `generate_image` downloads its runtime on first use. With ComfyUI, the prompt and `input_image` go to the ComfyUI address, which can be
  another computer.
- `run_coder_task` has web tools. They are refused when `net_mode` is `off`, and by default also when it is `ask`.

## More

`docs/mcp.md` has the table of all tools and the server's options. `docs/cli.md` has the commands.
