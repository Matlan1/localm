# Command reference

Every `localm` command with its options. `localm COMMAND --help` (or `-h`) prints the same list in the terminal, and
`localm --version` prints the installed version.

If your terminal does not find `localm`, run `.\localm.bat` (Windows) or `./localm.sh` (Linux, macOS) in the LocaLM folder.

## All commands

**[Run and serve](#core-commands)**

| Command | What it does |
|---|---|
| [`localm run`](#localm-run) | Chat with a model in the terminal, or get one answer |
| [`localm gui`](#localm-gui) | Start the web page |
| [`localm serve`](#localm-serve) | Start the API server without the page |
| [`localm status`](#localm-status) | Show the server of this folder and what it is doing |
| [`localm ps`](#localm-ps) | List the running servers |
| [`localm cancel`](#localm-cancel) | Cancel a download or another operation of a server |
| [`localm stop`](#localm-stop) | Stop a server |

**[Models](#models)**

| Command | What it does |
|---|---|
| [`localm models`](#localm-models) | List the starter models |
| [`localm search`](#localm-search) | Search Hugging Face or CivitAI |
| [`localm pull`](#localm-pull) | Download a model |
| [`localm add`](#localm-add) | Add a model that is already on your disk |
| [`localm list`](#localm-list) | List your models |
| [`localm rename`](#localm-rename), [`localm alias`](#localm-alias) | Rename a model, or give it a second name |
| [`localm rm`](#localm-rm) | Remove models |
| [`localm unload`](#localm-unload) | Free the memory of loaded models |
| [`localm relocate`](#localm-relocate) | Give the new place of a file you moved |
| [`localm set-type`](#localm-set-type) | Correct the type of a model |
| [`localm attach-mmproj`](#localm-attach-mmproj) | Connect a vision or audio file to a model |
| [`localm adapter`](#localm-adapter) | Attach LoRA adapters |
| [`localm scan`](#localm-scan) | Check models for hidden data |
| [`localm convert`](#localm-convert) | Convert a format that llama.cpp cannot read |
| [`localm install-packages`](#localm-install-packages) | Install the Python packages a model's own code needs |
| [`localm rerank`](#localm-rerank), [`localm speak`](#localm-speak) | Sort texts by relevance, turn text into speech |
| [`localm benchmark`](#localm-benchmark) | Measure the speed of a model |
| [`localm bench-mtp`](#localm-bench-mtp-and-localm-bench-spec), [`localm bench-spec`](#localm-bench-mtp-and-localm-bench-spec), [`localm spec-drafts`](#localm-spec-drafts) | Find out if drafting makes a model faster |

**[Images, music and video](#images-music-and-video)**

| Command | What it does |
|---|---|
| [`localm image`](#localm-image), [`localm music`](#localm-music), [`localm video`](#localm-video) | Make an image, a song or a clip |
| [`localm comfy`](#localm-comfy) | Set up, start and stop ComfyUI |
| [`localm comfy workflow`](#localm-comfy-workflow) | Manage your ComfyUI workflows |

**[Knowledge, memory and jobs](#knowledge-memory-and-jobs)**

| Command | What it does |
|---|---|
| [`localm rag`](#localm-rag) | Index documents and search them |
| [`localm memory`](#localm-memory) | See and change what LocaLM remembers about you |
| [`localm job`](#localm-job) | Manage scheduled jobs |

**Coding agent, plugins, keys and settings**

| Command | What it does |
|---|---|
| [`localm coder`](#localm-coder) | Start the coding agent |
| [`localm coder jobs`](#localm-coder-jobs) | Manage background commands of the agent |
| [`localm plugin`](#localm-plugin) | Install, turn on and set up plugins |
| [`localm mcp`](#localm-mcp) | Let MCP programs use LocaLM |
| [`localm key`](#localm-key) | Manage API keys |
| [`localm tls`](#localm-tls) | Replace the certificate authority |
| [`localm config`](#localm-config) | Change a setting |
| [`localm info`](#localm-info) | Show folders and settings |

**[Setup, updates and help](#setup-and-diagnostics)**

| Command | What it does |
|---|---|
| [`localm doctor`](#localm-doctor) | Check the installation |
| [`localm gpus`](#localm-gpus) | List the graphics cards |
| [`localm setup-llama`](#localm-setup-llama) | Install or change the llama.cpp build |
| [`localm setup-card`](#localm-setup-card) | Set LocaLM up for a new graphics card |
| [`localm setup-sdcpp`](#localm-setup-sdcpp), [`localm setup-music`](#localm-setup-music) | Install the engines for images, video and music |
| [`localm setup-embeddings`](#localm-setup-embeddings) | Install the model for searching by meaning |
| [`localm setup-browser`](#localm-setup-browser) | Download the browser for the coding agent |
| [`localm make-launcher`](#localm-make-launcher) | Build the `LocaLM` program |
| [`localm update`](#localm-update) | Update, go back, repair |
| [`localm integrity`](#localm-integrity) | Compare the program files with the release |
| [`localm bug-report`](#localm-bug-report), [`localm feedback`](#localm-feedback), [`localm issues`](#localm-issues) | Report a problem, send an idea, see the answer |
| [`localm completion`](#localm-completion) | Set up the Tab key |

## Good to know

**Names in capitals** stand for your own values. An empty **Default** in a table means that the option is off or has no value.

**Model names.** `MODEL` is a name from `localm list`. `run`, `gui`, `serve`, `benchmark`, `bench-mtp`, `bench-spec` and
`spec-drafts` also take the short name of a starter model you downloaded, such as `llama3.2-3b`.

**One server per folder.** A server belongs to the folder it was started in. In a project, that is the folder with `.git` or
`.localcoder`. Commands such as `run`, `status`, `stop`, `unload` and `comfy` use the server of the folder you are in.

To reach another server with `unload`, `cancel`, `rename`, `comfy` or `plugin config`, set `LOCALM_URL` to its address, and
`LOCALM_API_KEY` if it needs a key.

**Exit codes.** 0 means success, 1 that something failed, and 2 usually that an option or argument was wrong. Other codes are named at
the command.

## Core commands

### localm run

Opens a chat with a model, or prints one answer.

```bash
localm run llama3.2-3b
localm run llama3.2-3b --prompt "Explain what a hash table is in two sentences."
echo "Translate 'good morning' into Japanese." | localm run llama3.2-3b
localm run gemma3-4b --image photo.jpg --prompt "Describe this picture."
```

The model can also be a path to a `.gguf` file or a Hugging Face model folder.

| Option | What it does | Default |
|---|---|---|
| `-p`, `--prompt TEXT` | Answers this and exits | opens a chat |
| `-s`, `--system TEXT` | System prompt | the one in your settings |
| `-m`, `--max-tokens N` | Longest answer in tokens | `max_tokens` (4096) |
| `-t`, `--temperature N` | Randomness | `temperature` (0.8) |
| `--sampler NAME[=VALUE]` | Turns on an [optional sampler](server-api.md#optional-samplers), such as `dry` against repetition. `NAME=off` turns off a saved one. Repeatable. | |
| `--thinking CHOICE` | Whether the model thinks first: `on`, `off`, or `auto` for what it does by itself | the setting **Thinking** |
| `--image FILE` | Adds a picture. Repeatable. | |
| `--audio FILE` | Adds a recording. Formats other than WAV need the voice plugin's packages. Repeatable. | |
| `-c`, `--ctx N` | Context window in tokens (GGUF) | automatic |
| `-g`, `--gpu-layers N` | Layers on the graphics card (GGUF). `0` uses only the processor, `99` puts on what fits. | `n_gpu_layers` (99) |
| `--mmproj FILE` | Vision or audio file of the model | the one that belongs to it |
| `--device DEVICE` | `auto`, `cpu`, `cuda`, `cuda:1`, `xpu` or `mps`, for Hugging Face models. For GGUF, `cpu` turns the graphics card off. | `auto` |
| `--pin-model` | Always answers with this model | |
| `--no-server` | Loads the model in this process | uses a server |
| `--mode MODE` | What is saved: `privacy`, `log` or `full` ([privacy](privacy.md)) | your settings (`privacy`) |
| `--debug` | Writes a [debug log](troubleshooting.md#logs) | |

- `run` uses the server of this folder. If there is none, it starts one in the background, which stays after you leave.
  [`localm stop`](#localm-stop) ends it.
- If the server has another model loaded, or none, it switches to yours. With `--ctx`, `--gpu-layers`, `--mmproj` or `--device` it
  does not: `run` then loads your model itself, beside the server's.
- If the server already has your model loaded, these four options are not used, and `run` tells you so. Add `--no-server` to use them.
- If your model cannot read a picture or recording, another installed model may answer that message. A line then says which one.
  `--pin-model` prevents this. The setting `model_autoswitch` changes when it happens.
- The background server keeps the `--mode` you gave.
- A reply that only repeats itself is ended, and a line under it says so. See [the chat page](gui.md#chat).
- The names for `--sampler` are `dry`, `xtc`, `min_p`, `dynatemp`, `typical`, `top_n_sigma`, `mirostat` and `adaptive`. Type
  `/sampler` in the chat to see what each one does.

#### Chat commands

Type these in the chat:

| Command | What it does |
|---|---|
| `/help` | Lists the commands |
| `/exit` | Leaves. `exit`, `quit`, `q` and `bye` work too. |
| `/clear` | Empties the conversation and keeps the system prompt |
| `/compact` | Summarises older messages to free room |
| `/system TEXT` | Sets the system prompt |
| `/image FILE` | Adds a picture to your next message |
| `/images` | Lists the pictures waiting to be sent |
| `/save [FILE]` | Saves the conversation as JSON in the current folder (`chat.json`) |
| `/temp N` | Temperature, 0 to 2 |
| `/tokens N` | Longest answer in tokens |
| `/thinking [CHOICE]` | Shows whether the model thinks first, or sets it: `on`, `off` or `auto` |
| `/sampler [NAME[=VALUE]]` | Shows the optional samplers, or switches one |
| `/generate-image TEXT` | Makes an image |
| `/generate-music TAGS` | Makes music |
| `/generate-video TEXT` | Makes a video clip |
| `/save-media [FILE]` | Saves the last generated file in the current folder. Needed in privacy mode, where it is deleted when you leave. |

Ctrl+C stops an answer. At the prompt it leaves the chat.

### localm gui

Starts the [web page](gui.md) and opens it.

```bash
localm gui
localm gui llama3.2-3b
localm gui --no-model --no-browser
localm gui -H 0.0.0.0                  # for other devices in your network
```

| Option | What it does | Default |
|---|---|---|
| `-H`, `--host ADDRESS` | Address to listen on. `0.0.0.0` opens it to your network. | `bind_host` (this computer only) |
| `-p`, `--port PORT` | Port. If you name one and it is taken, the start fails. | `port` (8642), or the next free one |
| `-c`, `--ctx N` | Context window in tokens | automatic |
| `-g`, `--gpu-layers N` | Layers on the graphics card | `n_gpu_layers` (99) |
| `--mmproj FILE` | Vision file of the model | the one that belongs to it |
| `--device DEVICE` | Device for all models of this server, as in [`localm run`](#localm-run) | `auto` |
| `--no-model` | Starts without a model | |
| `--pull MODEL` | Opens the Models page and starts this download | |
| `--no-browser` | Does not open the page | |
| `--api-mode` | Only the API, without the page | |
| `--project FOLDER` | The folder this server belongs to | the current project |
| `--new` | Starts another server even if this folder has one | |
| `--isolated` | Starts a server that other commands do not find. It prints the ID you need to stop it. | |
| `--mode MODE` | What is saved, for everything this server does: `privacy`, `log` or `full` | your settings |
| `--debug` | Writes a [debug log](troubleshooting.md#logs) | |
| `--keep-diagnostics` | Keeps logs for bug reports in privacy mode too, without chat text | |
| `--qr` | Prints a QR code with the address for a phone. Needs `-H`. | |
| `--no-tls` | Uses HTTP in the network. Your key is then sent unencrypted. | HTTPS |
| `--tls-cert FILE`, `--tls-key FILE` | [Your own certificate](tls.md) (PEM). Give both. | LocaLM's own |
| `--insecure` | Listens on the network without an API key | |

- Without a model name, it loads **Model at start** from Settings > Model. If you have set none, it starts without a model, and you
  load one on the page. If the one you set was removed, its file is missing or it cannot chat, LocaLM says so and starts without a
  model, too.
- To set it in a terminal: `localm config start_model MODEL`. `:last` stands for the chat model that was loaded last, also one you
  named only once, as in `localm gui MODEL` or `localm run MODEL`. `:none` starts without one again.
- If this folder has a server already, `gui` opens that one, and switches the model if you name another. It refuses `--pull`, `--qr`,
  `--insecure`, the HTTPS options, and a different address or `--mode`.
- `--ctx`, `--gpu-layers`, `--mmproj`, `--device`, `--debug` and `--keep-diagnostics` do not change a server that is already running.
  Stop it first, or add `--new` to start a second one.
- Listening on the network needs an [API key](#localm-key) of at least 8 characters.

Warning: with `--insecure`, everyone who can reach the port can use your models. Settings and the coding agent stay closed until there
is a key, also in the page on this computer. See [security](security.md).

### localm serve

Starts the [API server](server-api.md) without the page. [Connect other programs](connect-apps.md) shows how to use it.

```bash
localm serve llama3.2-3b
localm serve --no-model
localm serve llama3.2-3b --port 8650 --ctx 8192
```

It takes all options of [`localm gui`](#localm-gui) except `--no-browser`, `--pull`, `--api-mode`, `--keep-diagnostics` and `--qr`.
The notes there apply too.

`gui` and `serve` run until you press Ctrl+C or run `localm stop`.

### localm status

Shows the server of this folder: its address, version, and running downloads, media jobs and other operations with their IDs.

```bash
localm status
localm status --project PATH
```

| Option | What it does | Default |
|---|---|---|
| `--project FOLDER` | Looks at this folder | the current one |

### localm ps

Lists the running servers with ID, address and folder, except those started with `--isolated`. It has no options.

```bash
localm ps
```

### localm cancel

Cancels one operation of the server. The ID comes from `localm status`; its first characters are enough.

```bash
localm cancel ID
```

If the operation is the run of a scheduled job, only this run ends. The job keeps its schedule.

### localm stop

Stops a server.

```bash
localm stop            # the server of this folder
localm stop ID         # the one with this ID from localm ps
localm stop --all
```

| Option | What it does | Default |
|---|---|---|
| `--all` | Stops every server, except those started with `--isolated` | |
| `--timeout SECONDS` | How long to wait before the process is ended by force | 10 |

- If several servers belong to this folder, `stop` lists them. Give the ID of one.
- If the app window is still saving a file, you are asked whether to wait.

## Models

[Managing models](managing-models.md) explains these commands with examples for the page too.

### localm models

Lists the starter models with their short names and sizes. It has no options.

```bash
localm models
```

### localm search

Searches for models. Without a search word it lists the most downloaded ones.

```bash
localm search qwen2.5 7b instruct
localm search bartowski/Qwen2.5-7B-Instruct-GGUF --files
localm search --source civitai detail tweaker
```

| Option | What it does | Default |
|---|---|---|
| `-n`, `--limit N` | Number of results | 10 |
| `--files` | Lists the files of one repository and how they fit your graphics card, or the files of one CivitAI version number | |
| `--source SOURCE` | `hf` (Hugging Face) or `civitai` | `hf` |
| `--nsfw` | CivitAI: also shows NSFW results. Those depicting minors are always left out. | |
| `--legacy-formats` | CivitAI, with `--files`: also lists old file formats that can contain code | |

### localm pull

Downloads a model and adds it to your list.

```bash
localm pull llama3.2-3b
localm pull bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf --name qwen
localm pull Qwen/Qwen3-0.6B                      # a whole repository
localm pull civitai:135867                       # a CivitAI version
```

`OWNER/REPO@REVISION` takes a branch, tag or commit. An `https://` address works too.

| Option | What it does | Default |
|---|---|---|
| `-n`, `--name NAME` | Name in your list | from the file or repository |
| `--type TYPE` | [Type](#localm-set-type) of the model | `auto` |
| `--mmproj FILE` | Also downloads this vision or audio file. Use `OWNER/REPO:FILE` if it is in another repository. | found by itself |
| `--sha256 HASH` | Deletes the download if its checksum is different. For single files. | |
| `--redownload` | Downloads again and replaces the file once the new one is complete | |
| `--store copy`, `--store move` | For a path on your disk: copies or moves it into the models folder | stays in place |
| `--keep-anyway` | Keeps a model in which the [scan](#localm-scan) found something, without asking | asks |
| `--legacy-formats` | CivitAI: also downloads a file in an [old format](managing-models.md#civitai) that can contain code | refused |
| `--list-interrupted` | Lists downloads that stopped early | |
| `--resume [ID]` | Continues one of them | the only one, or asks |
| `--delete-interrupted ID` | Deletes its data | |
| `--dismiss-interrupted ID` | Stops offering it and keeps its data | |

- Models with terms to accept need a token: `localm config hf_token`.
- With [network access](network.md) set to `off`, downloads are refused unless `net_allow_model_downloads` is on.

### localm add

Adds a model from your disk. The file stays where it is.

```bash
localm add PATH --name mymodel
localm add ~/models                     # every model in the folder
localm add ~/.ollama                    # the models of Ollama
localm add PATH --store copy
```

| Option | What it does | Default |
|---|---|---|
| `-n`, `--name NAME` | Name in your list | from the file |
| `--type TYPE` | [Type](#localm-set-type) of the model | `auto` |
| `--store copy`, `--store move` | Copies or moves it into the models folder first | stays in place |
| `--mmproj FILE` | Vision or audio file on your disk that belongs to it | |
| `--on-duplicate ANSWER` | If you have the model already: `ask`, `alias`, `copy`, `move`, `register` or `skip` | `ask` |
| `--fast` | Finds duplicates by file size only | compares the content |
| `--no-hash` | Does not compare the content | |
| `--keep-anyway` | Adds a model in which the [scan](#localm-scan) found something, without asking | asks |

Without a terminal, `ask` skips a duplicate and exits with 1. [Managing models](managing-models.md) lists the programs whose model
folders it can read.

### localm list

Lists your models. It also adds files you put into the models folder yourself, marks missing ones, and says how many new models
are not checked for hidden data yet.

```bash
localm list
localm list --type embedding
```

| Option | What it does | Default |
|---|---|---|
| `--type TYPE` | Shows only this [type](#localm-set-type) | all |

### localm rename

Gives a model a new name. Settings, jobs and chats keep using it. The old name stops working.

```bash
localm rename OLD_NAME NEW_NAME
```

### localm alias

Adds a second name for the same file.

```bash
localm alias MODEL NEW_NAME
```

### localm rm

Removes models from the list. It says first which files will be deleted, and asks.

```bash
localm rm MODEL
localm rm MODEL1 MODEL2 -y
```

| Option | What it does | Default |
|---|---|---|
| `-y`, `--yes` | Does not ask | asks |
| `--delete-files` | Also deletes files in a models folder that you share with other programs | keeps them |

- Files in LocaLM's own models folder, and in the `comfyui-models` folder of its ComfyUI, are deleted with their last name. Files you added from elsewhere stay.
- If a running server has the model loaded and its file would be deleted, nothing is removed. [Unload](#localm-unload) it first.
- `localm config confirm_remove false` turns the question off for good.

### localm unload

Frees the memory of the models that the server of this folder has loaded.

```bash
localm unload               # all models
localm unload MODEL
```

| Option | What it does |
|---|---|
| `--force` | Also unloads a model that is answering. The answer is cut off. |

Without `--force`, a busy model stays loaded, and the command exits with 1 if nothing else could be unloaded.

### localm relocate

Tells LocaLM where a model is after you moved its file. The name stays.

```bash
localm relocate MODEL NEW_PATH
```

The new path must be a `.gguf` file or a Hugging Face model folder.

### localm set-type

Corrects the type of a model. It decides what the model is offered for.

```bash
localm set-type MODEL llm
```

The types are `llm`, `embedding`, `tts`, `decision`, `mmproj`, `lora`, `diffusion-unet`, `text-encoder`, `vae`, `vocoder`,
`planner`, `upscaler`, `controlnet`, `textual-inversion`, `segmentation` and `unknown`. [Supported models](models.md) explains them.
A model of the type `unknown` runs if you name it, but is never picked by itself.

### localm attach-mmproj

Connects a vision or audio file on your disk to a GGUF model. It replaces the one connected before.

```bash
localm attach-mmproj MODEL PATH_TO_MMPROJ
```

### localm adapter

Applies [LoRA adapters](model-tuning.md) in GGUF format to a chat model.

```bash
localm add my-lora.gguf -n my-lora
localm adapter attach my-lora MODEL --scale 0.8
localm adapter list
localm adapter detach my-lora
```

| Option of `attach` | What it does | Default |
|---|---|---|
| `--scale N` | Strength. A negative number subtracts the adapter. | 1.0 |

An adapter belongs to one model. A change applies the next time that model loads.

### localm scan

Checks models for hidden data and dangerous chat templates. LocaLM also does this after each download.

```bash
localm scan                 # all models
localm scan MODEL -v
localm scan MODEL --sanitize
```

| Option | What it does |
|---|---|
| `-v`, `--verbose` | Lists every check |
| `--json` | Prints the result as JSON |
| `--keep-anyway` | Accepts the findings of this model until its file changes |
| `--sanitize` | Writes a cleaned copy of a single-file GGUF as `NAME.sanitized.gguf` into LocaLM's models folder and adds it to the list |
| `--chat-template-file FILE` | With `--sanitize`: puts this chat template into the copy |
| `--drop-chat-template` | With `--sanitize`: leaves the chat template out of the copy |

- If the chat template is suspicious, `--sanitize` needs one of the last two options.
- Exit code 1 means that something was found or could not be checked.
- A clean result is no guarantee. See [model safety](models.md#model-safety).

### localm convert

Converts PrismML's ternary models, which some llama.cpp builds cannot read. The weights keep their values.

```bash
localm convert MODEL --copy
```

| Option | What it does | Default |
|---|---|---|
| `--copy` | Writes a second file into LocaLM's models folder and adds it to the list | asks |
| `--in-place` | Replaces the file | asks |

### localm install-packages

Installs Python packages that the code of a Hugging Face model needs. Only packages from a list reviewed by LocaLM are installed.

```bash
localm install-packages MODEL
localm install-packages --list
```

| Option | What it does | Default |
|---|---|---|
| `-y`, `--yes` | Installs without asking | asks |
| `--list` | Shows what was added so far | |

The setting `hf_trust_remote_code` must be on. Warning: it lets code from the model do everything your user account can do. Turn it on
only for models from a source you trust.

### localm rerank

Sorts texts by how well they answer a question. It needs a reranker model.

```bash
localm rerank "what is a panda?" "The giant panda is a bear." "Paris is a city."
localm rerank "what is a panda?" --file documents.txt --top-n 5
```

| Option | What it does | Default |
|---|---|---|
| `--model MODEL` | The reranker | the only one installed |
| `--file FILE` | Reads more texts from a file, one per line | |
| `--top-n N` | Shows only the best N | all |
| `--json` | Prints the result as JSON | |

### localm speak

Turns text into a WAV file. It needs a [speech model](managing-models.md).

```bash
localm speak "Hello there." -o hello.wav
localm speak --file chapter.txt -o chapter.wav --language en
localm speak "Hello there." -o hello.wav --voice-file my-voice.wav
```

| Option | What it does | Default |
|---|---|---|
| `-o`, `--output FILE` | The WAV file to write. Required. | |
| `--file FILE` | Reads the text from a file | |
| `--model MODEL` | The speech model | the only one installed |
| `--voice NAME` | A recording saved as `NAME.wav` in the `voices` folder of the [data folder](data.md) | `default` |
| `--voice-file FILE` | Imitates the voice in this WAV recording, at most 30 seconds long | |
| `--language NAME` | For example `en` or `english` | the model's own |
| `--seed N` | Repeats a result. The seed used is always printed. | random |
| `--list-voices` | Lists the voices and shows their folder | |

### localm benchmark

Measures how long a model needs to the first token, and how many tokens per second it writes.

```bash
localm benchmark MODEL
localm benchmark MODEL --prompts 512,4096 --gen-tokens 256
```

| Option | What it does | Default |
|---|---|---|
| `-n`, `--gen-tokens N` | Tokens to write per run | 128 |
| `--prompts LIST` | Prompt sizes to test, in tokens | `64,512,2048` |
| `-c`, `--ctx N` | Context window | automatic |
| `-g`, `--gpu-layers N` | Layers on the graphics card | `n_gpu_layers` (99) |

The command loads the model itself. Run `localm unload` first so that the memory is free.

### localm bench-mtp and localm bench-spec

Load a model with and without [drafting](model-tuning.md) and say which was faster. Your settings do not change.

```bash
localm bench-mtp MODEL
localm bench-spec MODEL
localm bench-spec MODEL --source draft --draft-model SMALL_MODEL
```

`bench-mtp` tests the model's own Multi-Token Prediction head. `bench-spec` can test every kind of drafting.

| Option | What it does | Default |
|---|---|---|
| `-s`, `--source SOURCE` | `bench-spec` only: `ngram`, `mtp` or `draft` | `ngram` |
| `-m`, `--draft-model MODEL` | `bench-spec` only: the small model for `draft` | `spec_draft_model` |
| `-n`, `--gen-tokens N` | Tokens to write per prompt | 160 |
| `--rounds N` | How often to measure, 1 to 5 | 2 for `bench-mtp`, 3 for `bench-spec` |
| `-d`, `--draft-tokens N` | Tokens guessed per step: 1 to 3 for MTP, otherwise 1 to 16 | your settings |
| `-c`, `--ctx N` | Context window | automatic |
| `-g`, `--gpu-layers N` | Layers on the graphics card | `n_gpu_layers` (99) |

### localm spec-drafts

Lists which of your models can draft for this one. It has no options.

```bash
localm spec-drafts MODEL
```

## Images, music and video

These commands need their plugin, for example `localm plugin install image`. They use the built-in engine, or ComfyUI if you set one
up. The engine is installed with the first use. The models are not: the command names the download you need.

- **Privacy mode** (the default) keeps nothing by itself. Without `-o` you are asked whether to save the result, and a script has to
  give `-o`. `localm config privacy_keep media` always keeps results.
- **Ctrl+C** stops the job.

### localm image

Makes an image from a description. See [make images](native-image.md).

```bash
localm image "a red fox in snow, photographic" -o fox.png
localm image "make it look like sunset" --image photo.png --denoise 0.6
```

| Option | What it does | Default |
|---|---|---|
| `-o`, `--out FILE` | The PNG file to write | `image_DATE_TIME.png` here |
| `--size WIDTHxHEIGHT` | 64 to 2048 per side, in multiples of 8 | the model's own |
| `--negative TEXT` | What to keep out | |
| `--guidance N` | How closely FLUX models follow the prompt | the model's own |
| `--cfg N` | The same for other models | the model's own |
| `--seed N` | Repeats a result | random |
| `--image FILE` | Starts from this picture | |
| `--denoise N` | With `--image`: 0 keeps the picture, 1 replaces it | 0.75 |
| `--lora NAME` | Applies this LoRA | |
| `--input KEY=FILE`, `--set NODE.INPUT=VALUE` | [ComfyUI only](#options-for-comfyui-workflows) | |

With ComfyUI, `--guidance`, `--cfg` and `--lora` [work a little differently](flux-setup.md).

### localm music

Makes a song from style tags. See [make music](native-music.md).

```bash
localm music "lofi, piano, calm" -o calm.wav
localm music "folk ballad, acoustic guitar" --lyrics song.txt -d 180
```

| Option | What it does | Default |
|---|---|---|
| `-o`, `--out FILE` | The file to write: `.wav` with the built-in engine | `music_DATE_TIME.wav` here, `.flac` with ComfyUI |
| `--lyrics FILE` | Lyrics, with marks such as `[verse]` and `[chorus]` | instrumental |
| `-d`, `--duration SECONDS` | 1 to 3600 | 120 |
| `--seed N` | Repeats a result | random |
| `--steps N` | Steps | 8 with a turbo model, 50 with a base or SFT model, 60 with ACE-Step v1, 50 with ComfyUI |
| `--cfg N` | How closely to follow the tags | the model's own |
| `--shift N` | How the steps are spread | the model's own |

These are for the built-in engine:

| Option | What it does | Default |
|---|---|---|
| `--diffusion-model MODEL` | Uses this model for the song | the one in your settings |
| `--variant VARIANT` | `turbo` or `base`, for an ACE-Step 1.5 `.safetensors` model without `config.json` | |

These are for ACE-Step v1 models. [Make music](native-music.md) explains them.

| Option | What it does | Default |
|---|---|---|
| `--sampler NAME` | `euler`, `heun` or `pingpong` | `euler` |
| `--lyrics-strength N` | Weight of the lyrics, 0 to 10 | 1 |
| `--guidance-type TYPE` | `apg`, `cfg` or `cfg_star` | `apg` |
| `--guidance-interval N` | Share of the steps that use guidance | 0.5 |
| `--guidance-decay N` | How far guidance falls, 0 to 1 | 0 |
| `--min-guidance N` | Lowest guidance when it falls | 3 |
| `--text-guidance N`, `--lyric-guidance N` | Separate guidance for tags and lyrics. Set both, above 1. | |
| `--omega N` | Omega scale | 10 |
| `--step-list LIST` | Runs only these steps, such as `15,30,45,60` | |
| `--no-erg-tag`, `--no-erg-lyric`, `--no-erg-diffusion` | Turn off the weakened comparison pass for tags, lyrics or attention | |

These are for an ACE-Step 1.5 workflow in ComfyUI. The built-in engine refuses them.

| Option | What it does |
|---|---|
| `--bpm N` | Tempo, 10 to 300 |
| `--key KEY` | Key, such as `"C major"` |
| `--time-signature N` | Beats per bar: 2, 3, 4 or 6 |
| `--language CODE` | Language of the singing, such as `en` |
| `--reference-audio FILE` | Recording for the workflow's audio input |
| `--input KEY=FILE`, `--set NODE.INPUT=VALUE` | [See below](#options-for-comfyui-workflows) |

### localm video

Makes a short clip. See [make videos](video.md).

```bash
localm video "a red fox running through snow, tracking shot" -o fox.mp4
localm video "waves rolling in at dusk" --image beach.png -d 5
```

| Option | What it does | Default |
|---|---|---|
| `-o`, `--out FILE` | The MP4 file to write | `video_DATE_TIME.mp4` here |
| `-d`, `--duration SECONDS` | 0.1 to 20 | 5 |
| `--fps N` | Frames per second | the model's or the workflow's own |
| `--width N`, `--height N` | Size in multiples of 16 | the model's own |
| `--negative TEXT` | What to avoid | blur, watermarks and similar |
| `--image FILE` | First frame | |
| `--end-image FILE` | Last frame | |
| `--seed N` | Repeats a result | random |
| `--steps N` | Steps | 30 |
| `--cfg N` | How closely to follow the prompt | the model's own |
| `--input KEY=FILE`, `--set NODE.INPUT=VALUE` | [ComfyUI only](#options-for-comfyui-workflows) | |

### Options for ComfyUI workflows

`localm image`, `music` and `video` can fill in fields of [your own workflow](flux-setup.md). Both options can be repeated:

```bash
localm video "a dancer" --input "Pose ref=pose.png" --set 6.shift=8 -o dancer.mp4
```

- `--input KEY=FILE` gives a file to an input. `KEY` is the title or number of the node, or `start_image` or `end_image`.
- `--set NODE.INPUT=VALUE` sets any other field.

### localm comfy

Manages [LocaLM's own ComfyUI](managed-comfyui.md), and starts and stops the one in use.

```bash
localm comfy setup
localm comfy status
localm comfy stop
```

| Command | What it does |
|---|---|
| `setup` | Installs it: a copy of your ComfyUI if you have one, otherwise a new one |
| `status` | Shows whether it is installed, which ComfyUI is used, and whether it runs |
| `start` | Starts ComfyUI without a job |
| `stop` | Stops the current job and frees the graphics card |
| `restart` | Stops ComfyUI and starts it again |
| `update` | Updates it to the version for this LocaLM |
| `remove` | Deletes it, after asking |

| Option | For | What it does | Default |
|---|---|---|---|
| `--copy-custom-nodes`, `--no-custom-nodes` | `setup` | Copies the custom nodes of your ComfyUI, or leaves them out | asks |
| `--ping`, `--no-ping` | `status` | Whether to contact ComfyUI | `--ping` |
| `--media NAME` | `start` | Uses the settings of `image`, `music` or `video` | the first one installed |
| `--reinstall-requirements` | `update` | Also updates its Python packages, which can be several GB | |
| `--commit ID` | `update` | Moves to this ComfyUI commit | the version for this LocaLM |
| `--models` | `remove` | Also deletes the `comfyui-models` folder, with the models downloaded for your own ComfyUI | keeps it |
| `-y`, `--yes` | `remove` | Does not ask | asks |

- `start` and `restart` need a running LocaLM server.
- A ComfyUI that you started yourself keeps running after `stop` and `restart`. Only its job ends.

### localm comfy workflow

Manages the workflows that images, music and videos are made with. `MEDIA` is `image`, `music` or `video`.

```bash
localm comfy workflow add image my_flux.json --use
localm comfy workflow list image
localm comfy workflow use image --clear
```

| Command | What it does |
|---|---|
| `list MEDIA` | Lists the workflows and shows the active one |
| `add MEDIA FILE` | Stores a workflow that ComfyUI saved in the API format |
| `use MEDIA NAME` | Makes it the active one |
| `rm MEDIA NAME` | Deletes it. The active one cannot be deleted. |

| Option | For | What it does | Default |
|---|---|---|---|
| `--name NAME` | `add` | File name to store it under | the file's own |
| `--use` | `add` | Also makes it the active one | |
| `--clear` | `use` | Goes back to the workflow that comes with LocaLM | |
| `-y`, `--yes` | `rm` | Does not ask | asks |

## Knowledge, memory and jobs

### localm rag

Indexes documents into collections and searches them. See [Knowledge](rag.md). The commands work without the plugin.

```bash
localm rag add manuals ~/Documents/manuals
localm rag query manuals "how do I replace the toner"
localm rag resync manuals
```

| Command | What it does |
|---|---|
| `add NAME PATH...` | Indexes files and folders. Creates the collection if needed. |
| `list` | Lists the collections |
| `docs NAME` | Lists the documents of a collection |
| `query NAME TEXT` | Shows the excerpts that fit best |
| `access NAME` | Shows which API keys may use a collection. `--everyone`, `--only-me` or `--key KEYNAME read` or `write` (repeatable) [changes it](rag.md#access-to-a-collection). |
| `resync NAME` | Looks through the indexed folders for new and changed files |
| `repair NAME` | Reads and indexes every file again |
| `reembed NAME` | Computes the vectors again after a change of the embedding model. Needs a running server. |
| `rm-doc NAME PATH` | Removes one document from the index |
| `rm NAME` | Deletes a collection, after asking. Your files stay. |

| Option | For | What it does | Default |
|---|---|---|---|
| `--embed` | `add`, `query`, `resync`, `repair` | Also uses the embedding model, to search by meaning. Needs a running server. | words only |
| `--url ADDRESS` | the same, `reembed` | Address of that server | found by itself |
| `--force` | `add` | Indexes unchanged files again | skips them |
| `--key-files` | `add` | Also adds files that look like keys or passwords | leaves them out |
| `--left-out` | `docs` | Lists what was not indexed, and why | |
| `-k N` | `query` | Number of excerpts | 4 |
| `--relevant-only` | `query` | Leaves out weak matches, as the chat does | |
| `--context TEXT` | `query` | With `--relevant-only`: the message before, for a question that refers to it | |
| `--rerank`, `--no-rerank` | `query` | Whether to sort with a [reranker](rag.md) | on if one is installed |
| `--prune-missing` | `resync` | Removes documents whose file is gone | marks them |
| `-y`, `--yes` | `add`, `repair`, `reembed`, `rm` | Does not ask | asks |

Warning: `repair`, or `add --force`, without `--embed` removes the vectors of the documents it indexes again. You are asked first. A
script keeps the vectors, unless you add `-y`.

### localm memory

Shows and changes what LocaLM remembers about you. See [memory](memory.md). The commands work without the plugin.

```bash
localm memory list
localm memory add "I prefer metric units."
localm memory forget ID
```

| Command | What it does |
|---|---|
| `list` | Lists all facts with their IDs |
| `show ID` | Shows one fact in full |
| `add TEXT` | Saves a fact |
| `forget ID` | Deletes a fact for good |
| `forgotten` | Lists facts that LocaLM dropped by itself |
| `restore ID` | Brings one of those back |
| `corrections` | Lists changes that LocaLM suggests |
| `accept ID`, `reject ID` | Applies a suggested change, or discards it |
| `clear` | Deletes everything for good |

| Option | For | What it does | Default |
|---|---|---|---|
| `--all` | `list` | Shows every field | |
| `--json` | `list`, `corrections` | Prints JSON | |
| `--kind KIND` | `add` | `semantic` for a lasting fact, `episodic` for something that happened | `semantic` |
| `--importance N` | `add` | Weight when LocaLM picks facts, 0 to 1 | 0.8 |
| `-y`, `--yes` | `forget`, `clear` | Does not ask | asks |

In privacy mode, the default, `add`, `restore`, `accept` and `reject` are refused and `corrections` lists nothing.

### localm job

Runs prompts, coding tasks and re-syncs on a schedule. See [scheduled jobs](jobs.md).

```bash
localm job add briefing --cron "0 9 * * 1-5" --prompt "Summarise this morning's technology news."
localm job add sync-docs --rag --collection manuals --cron "0 3 * * *"
localm job list
```

| Command | What it does |
|---|---|
| `add NAME` | Creates a job |
| `list` | Lists the jobs with their IDs |
| `show ID` | Shows everything about a job |
| `run ID` | Runs it once now |
| `stop ID` | Ends the current run. The schedule stays. |
| `results ID` | Shows past results, newest first |
| `enable ID`, `disable ID` | Turns the schedule on or off |
| `remove ID` | Deletes the job and its results |
| `answers` | Shows whether jobs the coding agent sets up [wait for you](jobs.md#how-much-the-coder-may-schedule-on-its-own), for all folders and for each folder with its own answer |

Options of `add`:

| Option | What it does | Default |
|---|---|---|
| `--prompt TEXT` | What to do. Required for chat and coding jobs. | |
| `--every SECONDS` | Interval | 3600 |
| `--cron "..."` | Fixed times, as a cron expression with five fields. Not with `--every`. | |
| `--model MODEL` | Model to use | the active one |
| `--coder` | Makes it a coding job. Needs `--cwd`. | chat |
| `--cwd FOLDER` | Project folder of a coding job | |
| `--scope GLOB` | Limits a coding job's file tools to matching paths | the whole project |
| `--allow-shell` | Lets a coding job run commands | |
| `--allow-web` | With `--allow-shell`: the job uses the web without asking and goes on working after it has read a page. See the [warning](jobs.md#coding-jobs). | |
| `--rag` | Re-syncs a Knowledge collection. Needs `--collection`. | |
| `--collection NAME` | The collection for `--rag` | |
| `--memory` | Collects facts from recent chats into the memory | |
| `--disabled` | Creates the job without starting its schedule | |

`--coder`, `--rag` and `--memory` exclude each other. Without one of them, the job is a chat prompt.

Options of `results`:

| Option | What it does | Default |
|---|---|---|
| `--limit N` | Shows at most N results | all |
| `--offset N` | Skips the newest N | 0 |

Option of `answers`: `--forget FOLDER` drops the answer of that folder, and it follows the general one then.

- Jobs run by themselves only while `localm gui` or `localm serve` is running and the jobs plugin is installed.
- `run` exits with 3 if the tests of a coding job fail, and with 130 if the run was stopped.

## Coding agent

### localm coder

Starts the [coding agent](coder.md) in the current folder. It needs the plugin: `localm plugin install coder`. `localcoder` is the same
command.

```bash
localm coder --model MODEL
localm coder "add type hints to utils.py" --model MODEL
localm coder "make the tests pass" --model MODEL --until "pytest -x"
localm coder doctor --model MODEL
```

With a task it works on that and exits. `localm coder doctor` checks the model server, tools, Git and MCP servers.

Warning: a single task changes files without asking. With `--yes` or `--ci` it also runs commands without asking.

Model and server:

| Option | What it does | Default |
|---|---|---|
| `-m`, `--model MODEL` | Model | `LOCALCODER_MODEL` or the project's |
| `--pin-model` | Always uses this model, even if another one fits a request better | |
| `--online` | Uses OpenAI, which costs money and sends your code there | |
| `--anthropic` | The same with Anthropic | |
| `-u`, `--url ADDRESS` | Another OpenAI-compatible server | `LOCALCODER_URL` or LocaLM |
| `-k`, `--api-key KEY` | Key for that server | `LOCALM_API_KEY`, or LocaLM's own |
| `--native-tools` | Uses that server's own format for tool calls. A LocaLM server ignores it. | on for OpenAI and Anthropic |
| `-p`, `--port PORT` | Port if it starts a LocaLM server | first free from 8642 |
| `--no-server` | Does not start a server | |
| `--new` | Starts a server of its own | uses the running one |

Task and limits:

| Option | What it does | Default |
|---|---|---|
| `-c`, `--cwd FOLDER` | Project folder | the current one |
| `--scope GLOB` | Limits the file tools to matching paths. Commands are not limited. | the whole project |
| `--system TEXT` | Instructions for this run | `.localcoder/system.md`, once the project is trusted |
| `--language NAME@VERSION` | Language of the project, such as `python@3.13`. Repeatable. | detected |
| `--toolchain NAME=PATH` | Interpreter or compiler to use. Repeatable. | detected |
| `--max-turns N` | Steps per task, `0` for no limit | 40 |
| `--max-tokens N` | Longest answer of the model | the server's |
| `--temperature N` | Randomness | the server's |
| `--seed N` | Repeats the same random choices. The output can still differ. Not with OpenAI or Anthropic. | random |
| `-r`, `--resume [ID]` | Continues a saved session. Write a task before this option. | the last one |
| `--mode MODE` | What is saved: `privacy`, `log` or `full` | the project's or your settings (`full`) |

Approvals and checks:

| Option | What it does | Default |
|---|---|---|
| `-y`, `--yes` | Approves changes and commands, with [these exceptions](coder.md#when-it-does-not-ask) | asks |
| `--interactive-confirm` | With `--yes`: still asks before anything that runs code | |
| `--allow-network` | Lets a run nobody watches use the web and `git push` | refused |
| `--trust-hooks` | [Trusts the project](coder.md#trust-a-project) and its hooks, settings, MCP servers and links to other computers as they are now | asks |
| `--verify COMMAND` | In a session: command that must succeed before a turn with changes ends. For a single task use `--until`. | detected |
| `--no-verify` | In a session: runs no such check | |
| `--until COMMAND` | Repeats a single task until this command succeeds | |
| `--goal-max-iters N` | How often `--until` tries, 1 to 50 | 5 |
| `--dry-run` | Changes and runs nothing | |
| `--run-nothing` | Changes files, but [starts no command and no test](coder.md#run-nothing). Not with `--until` | |
| `--estimate` | Prints a plan and the rough effort, then exits | |
| `--patch-mode FILE` | Writes the edits to a patch file. `-` prints them. | |

Scripts and output:

| Option | What it does | Default |
|---|---|---|
| `--ci` | Like `--yes`, but never asks and uses no colours. Web tools and `git push` still need `--allow-network`. | |
| `--output-format FORMAT` | `text`, `json` or `jsonl` | `text` |
| `--verbose` | Prints full tool output | |

Lessons from earlier sessions. Each option does its work and exits:

| Option | What it does |
|---|---|
| `--episodes` | Lists the lessons of this project |
| `--forget-episode ID` | Drops one. It can be restored. |
| `--episodes-archive` | Lists dropped ones |
| `--restore-episode ID` | Brings one back |
| `--consolidate-episodes` | Lets the model merge related ones. Needs a model. The originals can be restored. |
| `--forget-episodes` | Deletes all of them for good |

Exit codes: 0 finished, 1 not finished, 2 wrong options, or with `--ci` could not start, 3 tests fail. The options for lessons end
with 1 when there is no lesson with that ID, and with 3 when the files for lessons could not be read or written.

### localm coder jobs

Manages background commands that the agent started, such as a development server.

```bash
localm coder jobs
localm coder jobs log ID
localm coder jobs stop ID
```

| Command | What it does |
|---|---|
| `list` | Lists them. This is also what happens without a command. |
| `log ID` | Shows the end of the output |
| `keep ID` | Keeps a job until the server stops |
| `unkeep ID` | Lets it stop with its session |
| `stop ID` | Stops it and everything it started |
| `clear` | Removes ended jobs from the list |

| Option | For | What it does | Default |
|---|---|---|---|
| `--port PORT` | all | Uses the server on this port | all servers |
| `--json` | `list` | Prints JSON | |
| `-n`, `--lines N` | `log` | Number of lines | 50 |
| `--all-kept` | `stop` | Stops all kept jobs | |
| `--all` | `stop` | Stops all jobs | |

## Plugins

### localm plugin

Manages [plugins](using-plugins.md).

```bash
localm plugin status
localm plugin install image
localm plugin setup --defaults         # coder, rag, web and tts, without questions (also: --all)
localm plugin config tts voice af_heart
```

| Command | What it does |
|---|---|
| `status` | Lists the plugins, installed or not |
| `install NAME` | Installs a plugin and turns it on. A path installs a plugin folder from somebody else. |
| `enable NAME`, `disable NAME` | Turns an installed plugin on or off |
| `uninstall NAME` | Removes it and keeps its data |
| `setup` | Lets you choose several |
| `install-deps [NAME]` | Installs missing Python packages. Without a name it only lists them. |
| `config NAME [KEY] [VALUE]` | Shows or changes the plugin's own settings. `""` goes back to the default (in Windows PowerShell 5.1, `'""'`). |
| `refresh [NAME]` | Deletes plugin code that an old LocaLM copied into the data folder |

| Option | For | What it does | Default |
|---|---|---|---|
| `--with-deps`, `--no-deps` | `install`, `enable`, `setup` | Whether to install the Python packages too | `auto_install_plugin_deps` (on) |
| `--force` | `install` | Replaces a plugin installed from a folder | |
| `-y`, `--yes` | `install` | Does not ask before installing from a folder | asks |
| `--delete-data` | `uninstall` | Also deletes the plugin's data | keeps it |
| `--plugins LIST` | `setup` | Installs these, separated by commas | asks |
| `--defaults` | `setup` | Installs the recommended ones | asks |
| `--all` | `setup` | Installs all except `exllama` | asks |
| `--all` | `install-deps` | Installs what is missing for every plugin that is on | |

- Warning: a plugin from somebody else can do everything your user account can do. Install only code you trust.
- `config` works without a server for `image`, `music`, `video` and `tts`. Other plugins need a running one.
- If the web page is open, reload it to see the change. A running `localm serve` has to be restarted.

### localm mcp

Runs LocaLM as an [MCP server](mcp.md). The MCP program starts it, so you only need the settings block for that program:

```bash
localm plugin install mcp
localm mcp --print-config
```

| Option | What it does | Default |
|---|---|---|
| `--print-config` | Prints the settings block and exits | |
| `-m`, `--model MODEL` | Model for calls that name none | `LOCALM_MODEL`, or the first chat model |
| `--no-images` | Leaves out the image tool | |
| `--no-coder` | Leaves out the coding tools | |
| `--no-memory` | Leaves out the memory tools | |
| `--memory-write` | Lets the program save facts to your memory | |
| `--coder-shell` | Lets coding tasks run commands if the call asks for it | refused |
| `--coder-root FOLDER` | Limits coding tasks to this folder | any folder |
| `--share-loaded-models` | Uses a model that a running LocaLM has loaded already | loads its own |

## Keys and certificates

### localm key

Manages the API keys. [Security](security.md) explains when you need one and what each scope allows.

```bash
localm key generate
localm key create laptop --scope chat --scope models:read
localm key create guest --scope chat --expires-in 86400
localm key list
```

| Command | What it does |
|---|---|
| `show` | Shows the owner key, shortened, or says that there is none |
| `generate` | Makes a new owner key and prints it once |
| `set KEY` | Sets your own owner key: at least 8 letters, digits, `-` or `_` |
| `recover` | Makes a new owner key after you lost it, and signs out all browsers. Other keys keep working. |
| `create NAME` | Makes a key with limited rights and prints it once |
| `list` | Lists these keys with their IDs, and whether they can chat |
| `chat ID on`, `chat ID off` | Lets a key chat, or stops it. Its phone or browser stays signed in. |
| `change ID` | Changes the name, the rights, the expiry or the memory of a key. Its phone or browser stays signed in. |
| `rm ID` | Revokes one |
| `clear` | Removes all keys |

| Option | For | What it does | Default |
|---|---|---|---|
| `--reveal` | `show` | Shows the whole key | |
| `-s`, `--scope SCOPE` | `create`, `change` | A right to give. Repeatable, required for `create`. With `change` these replace all rights the key has. | |
| `--expires-in SECONDS` | `create`, `change` | How long the key works from now on | for ever |
| `--never-expires` | `change` | Lets the key work for ever | |
| `--name NAME` | `change` | Its new name | |
| `--fs-access ACCESS` | `create`, `change` | `none`, or `host` for all files of this computer | `none` |
| `--rag-root FOLDER` | `create`, `change` | The key may add files to Knowledge only from [this folder](rag.md#per-key-folder-scoping). Repeatable. With `change` these replace the ones the key has. | no own limit |
| `--general-folders` | `change` | No folders of its own for Knowledge any more | |
| `--allow-privileged` | `create`, `change` | Permits privileged scopes | refused |
| `--allow-owner-provider-keys` | `create`, `change` | Lets the coding agent of this key use your OpenAI and Anthropic keys, at your cost | |
| `--no-owner-provider-keys` | `change` | Takes that away again | |
| `--memory WHOSE` | `create`, `change` | `own` gives the key a [memory](memory.md) of its own. `owner` lets it use yours, for example for your own phone. | `own` |
| `-y`, `--yes` | `rm`, `clear` | Does not ask | asks |

- Privileged scopes (`admin`, `keys:admin`, `plugins:admin`, `config:write`, `coder:full`) are refused by `key create` unless you add
  `--allow-privileged`. They give control over LocaLM.
- When `key change` takes a right other than `chat` from a key, or lets it reach less than before, what runs under it ends: its coder sessions, jobs and open answers.
- After you remove the last key, LocaLM is open again to every program on this computer. A server open to the network then
  refuses every request until you set a key. Removing the last key always asks, and needs a terminal.
- The variable `LOCALM_API_KEY` wins over the saved owner key.

### localm tls

Makes a new certificate authority for [HTTPS](tls.md), for example if its key has leaked.

```bash
localm tls regenerate-ca
```

| Option | What it does | Default |
|---|---|---|
| `-y`, `--yes` | Does not ask | asks |

Every phone and computer that trusted the old certificate has to trust the new one. Restart LocaLM afterwards. The old files are kept.

## Settings

### localm config

Changes a setting. [Settings](settings.md) lists all of them.

```bash
localm config temperature 0.7
localm config pinned_models MODEL1,MODEL2
localm config hf_token                      # asks for the value without showing it
localm config hf_token ""                   # removes it
```

- You can leave out the value for `hf_token`, `civitai_api_key`, `openai_api_key`, `anthropic_api_key`, `tavily_api_key`,
  `exa_api_key`, `keenable_api_key` and `brave_search_api_key`. A key you type at the question does not end up in the shell history.
- Windows PowerShell 5.1 drops an empty `""`. Write `'""'` there.
- For `coder_openai_model` and `coder_anthropic_model`, leaving it out shows the available models.
- An unknown setting or a wrong value is refused.
- Settings of a single plugin are changed with [`localm plugin config`](#localm-plugin).

### localm info

Shows where models, settings and the llama.cpp files are, and all current settings. Saved tokens and keys are not listed.
Of the settings of a plugin other than picture, music, video and speech only its name is shown. It has no options.

```bash
localm info
```

## Setup and diagnostics

### localm doctor

Checks Python, the llama.cpp build, the graphics card, its memory, packages and plugins, and suggests a fix for what it finds.

```bash
localm doctor
```

| Option | What it does | Default |
|---|---|---|
| `--scan-models` | Also [scans](#localm-scan) all models | off |

The exit code is 1 if a check failed. Warnings do not count.

### localm gpus

Lists the graphics cards with their number and memory, and shows which ones your settings choose. It has no options.

```bash
localm gpus
```

You need the numbers for [several graphics cards](model-tuning.md).

### localm setup-llama

Installs the llama.cpp build that runs GGUF models, or changes it. See [graphics cards](gpu-setup.md).

```bash
localm setup-llama                       # finds the right build
localm setup-llama --backend vulkan      # works with most cards
localm setup-llama --rollback            # back to the build before
```

| Option | What it does | Default |
|---|---|---|
| `--backend NAME` | `auto`, `vulkan`, `cuda` (NVIDIA), `amd-rocm` or `hip` (AMD), `sycl` (Intel), `metal` (Mac) or `cpu` | `auto` |
| `--tag VERSION` | Installs this llama.cpp version, such as `b10355`, and keeps it. `latest` follows the newest, `default` goes back to LocaLM's own. | the version you chose before, otherwise LocaLM's own |
| `--rollback` | Goes back to the previous version and keeps it | |
| `--force` | Installs again even if it is there | |
| `-y`, `--yes` | Takes the recommended answer to every question | asks |
| `--from FOLDER` | Copies your own llama.cpp build from this folder | |
| `--url ADDRESS` | Downloads the build from this address | |
| `--sha256 HASH` | Refuses the download if its checksum is different | |
| `--cuda-line LINE` | Linux, with `--backend cuda`: `cuda-12` or `cuda-13`, for building a container image without a card. This build is not tested. | |

- A build is tested before it replaces the installed one. If it does not work on your computer, you are offered another one. If
  it came from `--from` or `--url`, the installed one stays instead.
- You do not have to unload anything first. Replies that are running are finished first, and after 10 minutes they are
  stopped. A model that answers in `localm run` or `localm mcp` loads again at its next message.

### localm setup-card

Sets LocaLM up again after you changed the graphics card. It shows what it will do and asks. See
[after a change of the graphics card](gpu-setup.md#after-a-change-of-the-graphics-card).

```bash
localm setup-card
```

| Option | What it does | Default |
|---|---|---|
| `-y`, `--yes` | Does not ask | asks |
| `--later` | Changes nothing and stops the reminders until the hardware changes again | |

### localm setup-sdcpp

Installs the engine for [images](native-image.md) and [videos](video.md). Otherwise that happens with the first use.

```bash
localm setup-sdcpp
localm setup-sdcpp --status
```

| Option | What it does | Default |
|---|---|---|
| `--backend NAME` | `auto`, `cpu`, `vulkan`, `cuda` (Windows), `rocm` or `metal` | `auto` |
| `--force` | Installs again | |
| `--status` | Shows what is installed and exits | |
| `-y`, `--yes` | Asks nothing | asks |

### localm setup-music

Installs the engine and the models for [music](native-music.md), then makes a short test track.

```bash
localm setup-music
localm setup-music --status
```

| Option | What it does | Default |
|---|---|---|
| `--backend NAME` | `auto`, `cuda`, `vulkan`, `cpu` or `metal` | `auto` |
| `--no-models` | Leaves out the models (3.3 GB) | |
| `--no-test` | Makes no test track | |
| `--force` | Installs the engine again and tries failed backends again | |
| `--status` | Shows what is installed and exits | |

### localm setup-embeddings

Installs a small model that lets [Knowledge](rag.md) and [memory](memory.md) search by meaning.

```bash
localm setup-embeddings
```

| Option | What it does | Default |
|---|---|---|
| `--model MODEL` | A known name, one of your models, or a path to a GGUF file. It is saved as your setting. | `embedding_model` (`bge-small-en-v1.5`) |
| `-y`, `--yes` | Does not ask before a change that affects your collections | asks |

After you change the model, run `localm rag reembed NAME` for each collection. It needs a running server.

### localm setup-browser

Downloads the browser for the [browser plugin](network.md#the-browser-plugin). If you have it, an update of LocaLM brings the
version that belongs to it.

```bash
localm setup-browser
```

| Option | What it does |
|---|---|
| `--force` | Installs it again. If this fails, no browser is left. |

### localm make-launcher

Builds the [`LocaLM` program](native-app.md) for Windows and Linux. Setup does this for you; with pip, run it once.

```bash
localm make-launcher
```

| Option | What it does |
|---|---|
| `--force` | Builds it again, for example after a Python update |
| `--quiet` | Prints only problems |

## Updates and reports

### localm update

Updates LocaLM, goes back to an earlier version, or repairs the installation. See [updating](updating.md).

```bash
localm update --check
localm update
localm update --rollback
```

| Option | What it does | Default |
|---|---|---|
| `--check` | Only says whether there is an update | |
| `--list` | Lists all versions | |
| `--to VERSION` | Installs this version, newer or older | the newest |
| `--rollback` | Goes back to the version before the last update | |
| `--repair` | Repairs packages, the llama.cpp build and other parts | |
| `-y`, `--yes` | Does not ask | asks |
| `--allow-unverified` | With `--to` and `-y`: installs a version even if its signature is not valid | refused |
| `--remove-old-backup` | Deletes a backup that an old LocaLM version left | |

- An update restarts running servers and ends open chats and commands. It asks first. With `-y` it stops if a chat or command is
  open.
- The exit code is 1 if LocaLM could not check for updates.
- For pip and Docker, see [how to update them](updating.md).

### localm integrity

Compares the program files with the installed release.

```bash
localm integrity
localm integrity --repair
localm integrity --keep PATH
```

| Option | What it does | Default |
|---|---|---|
| `--full` | Reads every file | only files whose size or time changed |
| `--repair` | Downloads the release and restores the changed files, or only those you name | |
| `--keep` | Accepts your changes to all files, or to those you name | |

The exit code is 1 while files differ, and in a Git clone or pip install, which cannot be checked.

### localm bug-report

Writes a report that you can read and edit, and offers to send it. You need no GitHub account.
[What a report contains](privacy.md) is listed on the privacy page.

```bash
localm bug-report
localm bug-report -m "Opened the Models page" -w "It stayed empty" --attach screenshot.png
```

| Option | What it does | Default |
|---|---|---|
| `-m`, `--message TEXT` | What you were doing | asks |
| `-e`, `--expected TEXT` | What you expected | asks |
| `-w`, `--happened TEXT` | What happened | asks |
| `--attach FILE` | Adds a picture or text file. Repeatable, up to 5. | |
| `--no-log` | Leaves out the end of the debug log, and what a failed update's package installer printed | added if there is one |
| `-s`, `--send` | Sends it at once | asks |
| `--send-anyway` | Sends it at once, even if network access is off | |

In a script, give at least `-m` or `-w`. A report that is sent becomes a public GitHub issue. If LocaLM does not start, see
[report a problem](troubleshooting.md#report-a-problem).

### localm feedback

Sends an opinion or idea. It contains only your text, the LocaLM version and your files, and becomes a public GitHub issue.

```bash
localm feedback -m "Let me sort models by size." --suggestion
```

| Option | What it does | Default |
|---|---|---|
| `-m`, `--message TEXT` | Your text | asks |
| `--suggestion` | Marks it as an idea for a feature | feedback |
| `--attach FILE` | Adds a picture or text file. Repeatable, up to 5. | |
| `-s`, `--send` | Sends it at once | asks |
| `--send-anyway` | Sends it at once, even if network access is off | |

### localm issues

Shows the reports you sent and whether they are answered. With a number it shows that issue. It has no options.

```bash
localm issues
localm issues 123
```

## Shell completion

### localm completion

Prints the lines that make the Tab key complete commands, options and model names.

In PowerShell, add them to your profile. The first line creates its folder if there is none:

```powershell
New-Item -ItemType Directory -Force (Split-Path $PROFILE) | Out-Null
Add-Content $PROFILE (localm completion powershell) -Encoding utf8
```

For `bash`, `zsh` and `fish`, the output says which file the line belongs in:

```bash
localm completion bash
```

Then open a new terminal.
