# CLI Reference

This page documents the full localm command-line interface. For a quick introduction, see the [README](https://github.com/Matlan1/localm/blob/master/README.md#cli-reference).

## Core commands

```bash
localm run MODEL [opts]          # chat or single prompt
localm gui [MODEL] [opts]        # browser GUI (chat + coder + plugin tabs)
localm serve [MODEL] [opts]      # OpenAI-compatible server
localm benchmark MODEL [opts]    # TTFT and tok/s at increasing prompt sizes
localm coder [TASK] [opts]       # AI coding agent (coder plugin)
localm job ... [opts]            # scheduled recurring jobs (jobs plugin)
localm mcp [opts]                # MCP stdio server (mcp plugin)
localm doctor                    # check Python, llama.dll, GPU driver, VRAM, packages
localm info                      # paths + current config
localm setup-llama [opts]        # provision native llama.cpp binaries
localm setup-card [opts]         # after a change of the graphics card: set localm up for the new one
localm setup-music [opts]        # install native music generation (ACE-Step 1.5 through KoboldCpp)
localm setup-sdcpp [opts]        # install the native image runtime (stable-diffusion.cpp)
localm setup-browser [opts]      # download Chromium for the automated browser
localm --version                 # print the installed version
```

`-h` works as `--help` on every command.

`--debug` on `gui`, `serve`, and `run` writes a log to `<data dir>/logs/` with request timing and the native llama.cpp stderr stream (including crash abort reasons). Outside privacy mode it also writes the raw model output, before marker scrubbing, to that log; the reply you see is always scrubbed.

### Running models

```bash
localm run mymodel --prompt "What is 42?"
localm run mymodel --system "You are terse." --prompt "How does TCP work?"
echo "Translate 'hello' to Japanese." | localm run mymodel
localm run mymodel                        # interactive chat
localm run mymodel --max-tokens 256       # max tokens to generate
localm run mymodel --temperature 0.5      # sampling temperature
localm run mymodel --sampler dry          # stop a model that repeats itself
localm run mymodel --ctx 8192             # context window (GGUF only)
localm run mymodel --gpu-layers 99        # GPU layers (GGUF only; 99=all)
localm run mymodel --image photo.jpg --prompt "Describe this image."
localm run asr-model --audio clip.wav --prompt "Transcribe this."
localm run mymodel --debug                # write debug log
localm run mymodel --mode privacy         # privacy/log/full persistence mode
localm run mymodel --pin-model            # always answer with mymodel
localm run mymodel --mmproj mmproj-model-f16.gguf --image photo.jpg   # explicit vision projector (GGUF)
localm run hf-model --device cpu          # device override (cuda / cpu); on a GGUF, cpu means no GPU offload
localm run mymodel --no-server            # load the model in this process
```

By default `run` attaches to the localm server already serving the current directory, so no second copy of the model is loaded. When none is running it starts one in the background (`localm gui --no-browser --api-mode`), which keeps running after `run` exits; `localm stop` ends it. If that server is not up within about 20 seconds, `run` says so and loads MODEL in its own process as well, while the background server keeps starting. `--ctx`, `--gpu-layers`, `--mmproj` and `--device` apply when `run` loads the model or starts the server; attached to a server that is already running they are not applied, and `run` names the ones it did not apply. The same model named by its path or by another registered name for the same file is not a different model. If that server holds a different model, or has no model loaded, `run` switches it to MODEL (as loading a model on the GUI's Models page does) and says so. When the server cannot switch (MODEL is a path that is not registered, or the load fails), or when `--ctx`, `--gpu-layers`, `--mmproj` or `--device` was given and the server would load MODEL without them, `run` says why and loads MODEL in its own process instead.

A message mymodel cannot handle - an image it cannot read, or a conversation
that has outgrown the context window it was trained for - is answered by an
installed model that can, followed by a line naming that model and why.
`--pin-model` keeps every message on mymodel instead. Loaded in this process
(`--no-server`), the other model is swapped in for those messages and
mymodel is loaded again afterwards. A message with an image the answering
model cannot read or decode is withdrawn entirely, text included, with a
note printed to say so, so later messages are not refused for it.

`--sampler NAME[=VALUE]` (repeatable), or `/sampler` in the chat, switches on an
optional sampler: `dry` (stops repeated phrases), `xtc` (less predictable wording),
`min_p`, `dynatemp`, `typical`, `top_n_sigma`, `mirostat` or `adaptive`. `dry` alone
starts with working values, `dry_multiplier=1.2` sets one of them, and `dry=off`
switches it off. `min_p=off` is no cut at all; with nothing set or saved a GGUF model uses 0.05.
`/sampler` shows what is on and why something was not used. To keep a sampler on,
save its values, for example `localm config dry_multiplier 0.8`: they count in this
app's chat, `localm run` and chat jobs, not in the coder, for code models, or for
other programs. What each value means is in
[Optional samplers](server-api.md#optional-samplers).

MODEL can be a registered name or a direct path:

```bash
localm run gemma4-12b
localm run D:\models\llama3.gguf
localm run D:\hf-models\gemma-3-4b-it
```

### GUI

```bash
localm gui                       # the model set to load at the start, else the first registered one; opens browser (or the app window with the desktop extra, see native-app.md)
localm gui mymodel               # or name one
localm gui --no-model            # open model-less, straight to the Models page
localm gui --no-browser          # start the server, open the URL yourself
localm gui --pull <spec>         # start a download immediately
localm gui -H 0.0.0.0            # bind to all interfaces (requires auth key)
localm gui --qr                  # [PoC] scannable QR of LAN URL for phones (needs a network bind)
localm gui -p 8650               # explicit port (must be free, else errors)
localm gui -c 8192 -g 99         # context window, GPU layers
localm gui --mode log            # privacy | log | full for every surface of this server (the coder's own default is full)
localm gui --keep-diagnostics    # keep diagnostics (hang trace, debug log) even in privacy mode
localm gui --project D:\path\to\project   # project root that keys this instance
localm gui --new                 # start a fresh server instead of attaching to the running one
localm gui --isolated            # private server invisible to discovery (implies --new); stop it with `localm stop <id>`, the id it prints at startup
localm gui --api-mode            # API only, no Web GUI; "/" redirects to the API docs at /docs
localm gui --mmproj mmproj.gguf --device cuda:0   # projector file, explicit device
```

Chat, the coder agent, model management, and any enabled plugin tabs in one page. The model preloads in the background so the first reply is fast. See [docs/gui.md](gui.md) for details.

Without a MODEL, `gui` and `serve` load the one set in Settings > Model > Model at start (`localm config start_model mymodel`; `:none` starts without a model, an empty value takes the first registered chat model). It follows a rename. When it is gone, the first one is loaded, and the console and the page say so. The start menu shows it when it opens and starts what it shows. A server that is running keeps its model, and a chat by double click, which needs a model, takes the first one for `:none`.

A second `localm gui` for the same project attaches to the server already running instead of starting another (`--new` or `--isolated` start one). A second `localm gui MODEL` whose MODEL is not the one the server holds switches that server to MODEL, the same way `localm run` does; if the server cannot load it, `gui` says why, opens the server as it is and exits 1. `--ctx`, `--gpu-layers`, `--mmproj` and `--device` are not applied to a running server, which loads models with its own settings; `gui` names the ones it did not apply. An attach cannot change the running server's address, transport or session mode, so a second `localm gui` with another `--port` or `--host`, a `--mode` other than the one the server records in, or `--pull`, `--insecure`, `--no-tls`, `--tls-cert`, `--tls-key` or `--qr` exits 1 and lists what it could not apply; drop the option or add `--new`. A second `localm serve` behaves the same way. `gui` and `serve` run in the foreground until Ctrl+C.

Past loopback, built-in TLS is on by default: `--no-tls` serves plain HTTP, and `--tls-cert FILE --tls-key FILE` use your own PEM certificate instead of localm's local-CA one. Without an API key, a bind past loopback is refused unless `--insecure` is passed (see [Configuration](#configuration)).

### Server (OpenAI-compatible API)

```bash
localm serve mymodel
localm serve --no-model                     # start with nothing loaded; load a model later over the API
localm serve mymodel --port 8650            # explicit port (must be free, else errors)
localm serve mymodel --ctx 8192             # context window
localm serve mymodel --gpu-layers 99        # GPU layers
localm serve mymodel -H 0.0.0.0              # bind to all interfaces
localm serve mymodel --debug                # debug logging
localm serve mymodel --mode log             # privacy | log | full for every surface (the coder's own default is full)
localm serve mymodel --new                  # start another server even if one already serves this project
```

`serve` takes the same `--project`, `--isolated`, `--insecure`, `--no-tls`, `--tls-cert`, `--tls-key`, `--mmproj` and `--device` options as `gui` (see above), serves the API only, and opens no browser. When a server is already serving the project, `serve` reports it and starts nothing unless `--new` is passed.

localm owns the port range 8642-8741: the default is 8642, and when no `--port` is given the server bumps to the next free port in that range automatically if it is taken. An explicit `--port` is different - it must be free, or startup errors rather than moving you onto another port. Use it with any OpenAI client - set `base_url="http://localhost:8642/v1"` and `api_key="localm"`.

The streaming usage block adds `ttft_ms` and `tokens_per_sec`. See [docs/server-api.md](server-api.md) for the full API surface, including scope-gated management endpoints.

### Benchmark

```bash
localm benchmark mymodel                           # TTFT is the full prefill of each prompt (prompt cache off, one untimed warm-up)
localm benchmark mymodel --gen-tokens 256         # tokens per run (default 128)
localm benchmark mymodel --prompts "64,512,2048"  # prompt sizes to test
localm benchmark mymodel --ctx 8192               # context window
localm benchmark mymodel --gpu-layers 99          # GPU layers
```

Runs a fixed prompt padded to each requested size, streams tokens, and reports time to first token, tokens per second, and total time.

```bash
localm bench-mtp mymodel
localm bench-mtp mymodel --gen-tokens 256   # tokens per round (default 160)
localm bench-mtp mymodel --rounds 3         # measurements to average (default 2)
localm bench-mtp mymodel --ctx 8192 --gpu-layers 99
localm bench-mtp mymodel --draft-tokens 3   # draft tokens per step for the MTP runs (1-3)
```

Loads the model twice per round, once with Multi-Token Prediction off and once on, and reports which was faster, how many drafted tokens the model accepted, and whether the replies were identical to MTP off. Nothing is written to your config; the settings are left as they were.

```bash
localm bench-spec mymodel                    # n-gram drafting vs none
localm bench-spec mymodel --source mtp       # MTP vs none
localm bench-spec mymodel --source draft --draft-model small   # a draft model vs none
localm bench-spec mymodel --draft-tokens 4   # draft tokens per step for the "on" runs (MTP 1-3, otherwise 1-16)
localm spec-drafts mymodel                   # downloaded models that can draft for mymodel
```

Same comparison for any draft source (`--source ngram`, the default, `mtp`, or `draft` with `--draft-model`, which defaults to the `spec_draft_model` setting), over the MTP prompts plus a rewrite that repeats its input, and it also reports whether a greedy reply matched. For `ngram` and `draft` it prints the step costs measured at load and the step times seen per draft length. Takes the same `--gen-tokens`, `--rounds` (1-5; default 3 here, 2 for `bench-mtp`), `--ctx` and `--gpu-layers` options. Nothing is written to your config. `spec-drafts` reads each downloaded GGUF's metadata, loads nothing, and lists the causal chat models that share the model's vocabulary, smallest first.

---

## Model management

### Download models

```bash
# Specific GGUF from any HF repo (split files are handled automatically)
localm pull owner/repo:model-Q4_K_M.gguf

# Full HuggingFace model directory (transformers format)
localm pull owner/repo

# A branch, tag or commit instead of the default branch: owner/repo@revision
# (or owner/repo@revision:file for one file). The revision may contain "/"
# (refs/pr/3). It must exist, or nothing is downloaded.
localm pull owner/repo@4.0bpw --name myquant
localm pull owner/repo@v1.0:model-Q4_K_M.gguf

# Direct URL, with optional integrity check
localm pull https://example.com/m.gguf --sha256 <hash>

# Alias for the downloaded model
localm pull owner/repo --name myalias

# Force a fresh download even if an identical model is already registered or the
# file is already there
localm pull owner/repo:model-Q4_K_M.gguf --redownload

# Download an mmproj vision projector alongside the main model
localm pull owner/repo:model-Q4_K_M.gguf --mmproj mmproj-model-f16.gguf

# Set the model type explicitly instead of relying on auto-detection
localm pull owner/repo:model-Q4_K_M.gguf --type llm
```

A pull at a revision downloads every file at the commit the revision pointed at when the pull started, records the revision and that commit on the registry entry (`localm list` shows `hf:owner/repo@revision`), and names a full-repo folder `<repo>-<revision>` unless you pass `--name`, so two revisions of one repo are two models. Its vision projector is not looked up automatically (the default branch's may not match); name one with `--mmproj owner/repo:file.gguf`. A file from a folder of a repository (`owner/repo:folder/file`) keeps that folder, as `<owner>__<repo>/folder/file` in the models folder, when its name is one every Hugging Face model folder uses (`model.safetensors`, `diffusion_pytorch_model.safetensors`, `config.json`, `tokenizer.json` and the like) or when its name in the models folder already holds another file; such a file is registered under the folder's name (its weights) or `<folder>-<file>` (any other file), so two same-named files from two folders both stay, each with its own entry. A single file otherwise keeps its repo file name, so two revisions of the same file cannot both sit in the models folder: a pull refuses to replace a file that another pull registered (another repo, or another revision of this one), so remove that one first. A file that is already in the models folder counts as the one you pull only when that can be shown: its SHA256 is the one Hugging Face publishes or the one you pass with `--sha256`, or localm's registry records that it was downloaded from there. Any other file is left as it is and the pull stops with the steps to go on. `--redownload` fetches files that are already there again and replaces them once the new ones are complete and verified. It refuses a file that a model from another source uses, as its own file, as a part of a split GGUF or as its projector, and a full repository whose file list cannot be read; a file of that name that no model uses is replaced. A download that stops or fails leaves the old files as they were; the files of a split GGUF or of a repository are put in place together at the very end, and when localm is killed in that moment, the next `localm list`, start or pull puts the old ones back. When it cannot, because another program uses one of them or a file was put at its name meanwhile, every file is kept, the log names them, and no pull replaces or deletes anything there until it worked. Files a repository ships under `.cache` or under names that start with `.localm-` are not downloaded. A file that appears under the name, or changes, while the download runs is never replaced; a projector then gets the next numbered name. A download gets its own name only after it was verified, so one that is stopped before that is never listed as a model. A folder that holds an unfinished download of one revision is likewise never completed with another; pull with a different `--name`, or delete the folder. Duplicate downloads are detected by path and SHA256. When you add something already registered, localm offers alias / copy / move / register / skip; a pull of something you already have offers alias / download anyway / skip before it downloads (a URL download that turns out to match a registered file offers to alias it and delete the new copy), instead of silently duplicating gigabytes. Two downloads to the same destination (from the CLI, the GUI, or both) are serialised rather than allowed to interleave their bytes into one file; starting a download that is already running is refused up front, and one interrupted by a crash resumes instead of restarting.

### Interrupted downloads

Every download (Hugging Face file or repo, direct URL, CivitAI) is recorded under `<data dir>/pending-pulls/` while it runs: the model spec and options, the repository and revision, the source URLs, the expected size and digest, and where its partial data is. The record is removed when the download finishes. A download that stops before it finishes (Ctrl+C, a closed window, a crash, a stopped server) keeps its record while partial data is on disk, so it can be continued later with its original options:

```bash
localm pull --list-interrupted               # what stopped, from where, how much is saved
localm pull --resume                         # continue the only one (or pick one at a prompt)
localm pull --resume <id>                    # continue a specific one
localm pull --delete-interrupted <id>        # delete its partial data and record
localm pull --dismiss-interrupted <id>       # stop offering it; its data is kept
```

At a terminal, `localm pull <spec>` first offers each other interrupted download (resume it now, delete its data, hide it, or skip); without a terminal it prints one line, and `localm list` names how many there are. A download still running in another process is never offered or deleted; one counts as stopped only when its process is gone. `--delete-interrupted` refuses a full-model folder that already holds the complete, unregistered model (resume it to register it, or dismiss the entry). Resuming is a download, so it follows `net_mode` like any pull. Before resuming, the source is checked: if the file changed (another etag or size, or a repo at another commit), the saved data cannot be continued, nothing is downloaded, and you are told to delete it and pull again. `--list-interrupted` also lists partial files from older versions that no record claims, with an id `--delete-interrupted` accepts. The records hold model source details only, never chat content, and are written in every session mode, privacy included.

### Search HuggingFace

```bash
localm search qwen2.5 7b instruct            # find GGUF repos
localm search bartowski/Qwen2.5-7B-GGUF --files  # quants + sizes + VRAM fit
localm search qwen2.5 -n 25                  # up to 25 results (default 10)
```

An empty query lists the most downloaded repos.

### Search and pull from CivitAI

CivitAI is a second, independent model source for checkpoints, LoRAs, VAEs,
and textual inversions used by the media plugins - core CLI, no plugin
required.

```bash
localm search --source civitai detail tweaker        # search CivitAI instead of HF
localm search --source civitai --files 135867         # a version's downloadable files
localm search --source civitai <query> --nsfw          # include NSFW results (off by default)
localm search --source civitai --files <id> --legacy-formats  # include older, riskier file formats

localm pull civitai:<versionId>              # download a specific model version
localm pull civitai:<versionId>:<fileId>     # a specific file within that version
```

Content flagged as depicting a minor is always excluded, regardless of
`--nsfw`. `--mmproj` and an explicit destination directory do not apply to a
CivitAI pull: the downloaded file is verified against CivitAI's own checksum
and, when a ComfyUI is set up, placed automatically in its matching `models/<type>`
folder (checkpoints, loras, embeddings, vae, controlnet, or upscale_models) -
the managed ComfyUI's folder if one is active, otherwise your configured
`comfy_workdir`. With neither configured, the file goes into localm's own
models folder (`<data dir>/models`).

Versions of one CivitAI model often share a filename. A file already in that
folder is reused only when it is shown to be the requested version's: its
SHA256 matches CivitAI's (or the one you pass with `--sha256`), or, when
CivitAI lists no SHA256, localm's registry records it as that version and its
size matches the size CivitAI lists, when it lists one. Any other file is left
untouched and the pull stops with the steps to replace it. `--redownload` replaces a file only once no model
registered from another source points at it.

An optional CivitAI API token, and a matching one for HuggingFace, raise rate
limits and reach gated or login-required models on search and download.
Neither is required - both sources keep working anonymously with nothing
set.

```bash
localm config civitai_api_key <key>          # or the CIVITAI_API_KEY env var
localm config hf_token <token>               # or the HF_TOKEN env var
```

A stored value (via `localm config`, or Settings > Model > Model Library &
Sources) takes precedence over the matching env var. `localm config
civitai_api_key ""` (a blank value) clears the stored token; in Settings,
leaving the box blank and saving leaves the existing token alone - use the
field's **Clear** button to remove it. Neither is ever echoed back by `localm
info` or `localm config`.

### Web search services and keys

```bash
localm config web_search_services no-account   # every service that needs no account, then Wikipedia
localm config web_search_services wikipedia    # only Wikipedia
localm config web_search_services ""           # no choice made
localm config tavily_api_key                   # asks for the key without showing it
localm config exa_api_key ""                   # removes a saved key
```

The other keys are `keenable_api_key` and `brave_search_api_key`. A search uses
the saved key only, not one from an environment variable. What the services are,
what they do with your search words and what a scheduled job searches before you
choose is in [network.md](network.md#the-search-services).

### Register existing models

```bash
localm add D:\models\mymodel.gguf
localm add D:\models\my-hf-model --name mymodel
localm add D:\ollama\manifests\registry.ollama.ai\library\<model>
localm add D:\models\mymodel.gguf --on-duplicate alias   # ask|alias|copy|move|register|skip
localm add D:\models\bulk-dir --fast                     # dedup on file size, skip the SHA256 hash
localm add D:\models\mymodel.gguf --type embedding       # set the type instead of auto-detecting it
localm alias mymodel short                   # second name for the same file
localm rename mymodel newname                # rename it outright (unlike alias, the old name stops working)
```

`add` takes a model file, a HuggingFace model directory, or a folder of models (every GGUF and safetensors model inside is registered). It also reads where other tools keep models: the Hugging Face hub cache, an Ollama model store, Jan's data folder, GPT4All's download folder (finished GGUF files only), and a `.llamafile` (its model is unpacked into `<data dir>/models`). `--type` takes the values listed under [Model type](#model-type) (default `auto`).

`localm rename` changes the name you see and type, and nothing else: the file stays where it is, and settings, jobs, pinned chats, Knowledge collections, adapters and media workflows keep pointing at the same model, because each model has an ID that never changes. Only an empty name or one another model has is refused. The old name stops working where a name is typed or sent (`localm run`, the API). A `model` setting in a project's `.localcoder/config.toml` is a stored name, like a model in your settings, so it follows the rename and `localm coder` uses the model under its new name; a name that matches no model, now or before, is refused plainly. When a localm server is serving the current directory it performs the rename, so a loaded model keeps serving under its new name.

Duplicate detection is two-tier: the resolved path first, then the file's SHA256 against digests already in the registry. A file is read for its hash only when a registered file has the same size (the registered one is hashed then too, if it has no digest yet), so adding a folder of different models registers each at once without reading it; large files that are read hash off the main thread with a progress bar. `--fast` skips the hash and dedups on file size alone; `--no-hash` disables content-level dedup entirely. `--on-duplicate` picks the answer non-interactively instead of prompting (default `ask`). With no terminal to ask at, `ask` skips the file (exit 1; a registration the GUI starts from its Add button answers as a terminal's default does and adds the name as an alias), unless you gave a `--type` that differs from the type detected for the file or from a type it is already registered with: then the new name becomes an alias of the registered file with that type (a name already registered for the file just takes the type), and the same holds for `localm pull --type` with no terminal, such as a script.

By default `add` (and `pull` with a local path) registers the file where it already is - nothing is copied or moved. Pass `--store copy` or `--store move` to bring it into `<data dir>/models` first and register it from there instead, so it's managed exactly like a pulled model:

```bash
localm add D:\models\mymodel.gguf --store copy   # duplicate into <data dir>/models, keep the original
localm add D:\models\mymodel.gguf --store move   # relocate into <data dir>/models
```

`--store` moves/copies a split GGUF's every part and a sibling mmproj vision-projector file together with the model, so multi-part loading and vision capability survive the move. It refuses (no changes made) if a different file already occupies that name in `<data dir>/models`, if there isn't enough free disk space, or if a copy's SHA256 doesn't match the original afterward. A copy of a model folder leaves out `.cache` and names that start with `.localm-`. A byte-identical model that is already registered is asked about first: when the answer is to skip or alias it, or it is registered under the same name, the file stays where it is. A name that another import or download is using is refused until that is done. A file that is already registered where it is keeps its name and entry, which then point into `<data dir>/models`. If the registration fails or is interrupted, every file is put back where it was.

To pair a model with a projector (mmproj) GGUF that is already on disk, such as the speech stages file of a text-to-speech model or a vision projector in a folder that holds several, name it when adding the model or attach it to a model that is already registered:

```bash
localm add D:\models\tts-model.gguf --mmproj D:\models\mmproj-tts-model.gguf
localm attach-mmproj mymodel D:\models\mmproj-model-f16.gguf
```

`attach-mmproj` records the projector without loading the model and replaces any projector recorded before. It applies only to a single-file GGUF chat or speech model, and the projector must be a local GGUF whose own metadata marks it as a projector; otherwise nothing is written and it exits 1.

### Packages a model's own code needs

A Hugging Face model with `hf_trust_remote_code` on runs Python from its own folder, and that code can import a package localm does not include. localm refuses such a model when you add it and before a load starts, and names the package. When it is one localm can add on this machine (timm, open_clip, torchaudio, and flash-linear-attention on Linux), add it here or with **install packages** on the Models page:

```bash
localm install-packages mymodel          # lists what would be installed, then asks
localm install-packages mymodel --yes    # installs without asking (the list is still printed)
localm install-packages --list           # the packages added for models in this install
```

Only packages on a list localm has reviewed are installed, each from the project that list names, never a project guessed from what a model's code imports. Every installed package stays at its version and only ready-built packages are used; when that is impossible nothing is installed and the message says why. Packages that must be compiled from source are not installed. After installing, localm imports them in a new process and removes what it added if that fails. They live in localm's own environment, so uninstalling localm removes them; running setup again may too, and the model then offers the install again.

### Model type

Every registered model has a type, detected deterministically from the file
itself, never from fuzzy tag matching: a GGUF or Ollama blob is classified from
its own metadata (an adapter signal makes it `lora`, a vision-projector signal
makes it `mmproj`, an embedding/pooling signal makes it `embedding`, an encoder-only
T5 or UMT5 file without pooling metadata (the text encoder of an image or video
model) makes it `text-encoder`, otherwise it is an `llm`); a HuggingFace directory
is read from its `config.json` architectures (or `adapter_config.json` for a
`lora`), and a diffusers part of an image, video or music model (transformer,
autoencoder, vocoder, text encoder) takes its part type and, for ACE-Step, says
which model it belongs to. Anything without a hard
signal is left as `unknown` rather than guessed. The types are `llm`, `mmproj`, `diffusion-unet`,
`text-encoder`, `vae`, `vocoder`, `planner`, `lora`, `embedding`, `tts`, `upscaler`,
`controlnet`, `textual-inversion`, `segmentation`, `decision`, and `unknown`.

An `unknown` model still runs when you name it explicitly (`localm run NAME`, or an
API request naming it), but is never auto-picked as the default chat model. Neither
is an `embedding`, `tts`, `decision` or component model (`mmproj`, `diffusion-unet`, `text-encoder`,
`vae`, `vocoder`, `planner`, `lora`, `upscaler`, `controlnet`, `textual-inversion`, `segmentation`), so a diffusion checkpoint
or a text encoder cannot get loaded as if it were a chat model.
A `decision` model (Perplexity pplx-decider, Bespoke Nimble, JEV) answers typed questions with
option probabilities instead of writing text, so it is kept out of chat.

Correct a misdetected or `unknown` type at any time:

```bash
localm set-type MODEL llm        # types: llm mmproj diffusion-unet text-encoder vae vocoder planner lora embedding tts upscaler controlnet textual-inversion segmentation decision unknown
```

Registering a lone `.safetensors` file scans its parent directory: if that folder
is a real HuggingFace model (config plus weights and tokenizer), the folder is
registered; otherwise the file is rejected with an "incomplete model" message
rather than added as a half-model. The exception is an image or video model file
(a diffusion model, text encoder, VAE or LoRA recognised from its tensor layout,
or named with `--type`), which registers on its own as that type.

### Rerankers

A reranker scores each of several documents against a query, so a search result list can be
reordered by relevance. A GGUF cross-encoder such as bge-reranker-v2-m3, or a decoder reranker
such as Qwen3-Reranker, registers as type `embedding` and is recognised as a reranker from the
classification head in its own header. Rank documents with it from the command line, the
server's `POST /v1/rerank` or the MCP `rerank` tool; `/v1/embeddings` refuses it.

```bash
localm add bge-reranker-v2-m3-Q8_0.gguf -n bge-reranker
localm rerank "what is a panda?" "The giant panda is a bear." "Paris is a city." --model bge-reranker
localm rerank "what is a panda?" --file documents.txt --top-n 5 --json
```

`--model` can be left out when exactly one reranker is registered. A higher score is more
relevant; the scale depends on the model (bge returns an unbounded score, Qwen3-Reranker the
probability of "yes"). Only the best `--top-n` are shown. The model runs in this process; a
document longer than the model's window is cut to fit and marked.

### Speech

A text-to-speech GGUF (Qwen3-TTS) registers as type `tts` and needs its mmproj, which
`localm pull` fetches from the same repository. `localm speak` writes a WAV file:

```bash
localm pull ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF:Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf
localm speak "Hello there." -o hello.wav
localm speak --file chapter.txt -o chapter.wav --seed 7 --language en
localm speak "Hello there." -o hello.wav --voice-file my-voice.wav   # imitate a recording
localm speak --list-voices
```

`-o/--output` is required (except with `--list-voices`). `--model` can be left out when exactly one speech model is registered. A named `--voice`
is a WAV recording saved as `<name>.wav` in the `voices` folder of the data directory;
`--voice-file` takes a WAV recording of at most 30 seconds instead (not together with a named `--voice`). The
model runs in this process; a status line shows how much audio has been made, and Ctrl+C
stops it. The seed is printed so a result can be reproduced. The server's
`POST /v1/audio/speech` does the same.

### LoRA adapters

A GGUF LoRA adapter (a `.gguf` whose header says `general.type = adapter`, as made by
llama.cpp's `convert_lora_to_gguf.py`) registers as type `lora` and cannot be run on its
own. Attach it to a registered GGUF chat model and it is applied every time that model loads:

```bash
localm add my-lora.gguf -n my-lora
localm adapter attach my-lora qwen3-0.6b --scale 0.8   # refused if the architectures differ
localm run qwen3-0.6b                                  # runs with the adapter applied
localm adapter list                                    # adapters and what they are attached to
localm adapter detach my-lora
```

An adapter belongs to one base; attaching it again moves it. Several adapters can be attached
to one base and are applied together, each at its own scale (a negative scale subtracts it).
A change applies the next time the base loads, so unload a model that is already running
(`localm unload BASE`). Adapters need a llama runtime that exports the LoRA functions and a GGUF
base model; they are not supported for HuggingFace-format models.

### List and remove

```bash
localm list [--type TYPE]       # registered models (with the state of each model's integrity scan), optionally filtered by type
localm models                   # available shortcuts
localm rm MODEL... [--yes]      # one or several; says for each whether its file goes
localm rm MODEL --delete-files  # also delete it in a shared models folder
localm relocate MODEL NEW_PATH  # re-point a moved model and its aliases to the new file
localm unload [MODEL] [--force] # free VRAM on the running server: all models, or just one
```

`localm rm` deletes a model's file when its last name goes and the file lies in localm's own models folder; a model registered in place only leaves the list. The question names each file and says whether it is deleted. A model goes with all its files or not at all: when another program has one open, nothing is deleted.

**Whose the models folder is.** `<data dir>/models` is localm's own, and so is what you put into it. It is *shared* when localm was installed into a data folder that already held files of yours or of another program, or when `models` was a link or already had files then. In a shared folder localm lists what it finds, also what lies directly in the data folder, keeps its own downloads in `models/localm`, and only takes other models off the list unless you pass `--delete-files`. A model taken off the list there stays off; `localm add <file>` or **Put back** on the Models page lists it again. When you move your own `models` folder to another drive later and put a link in its place, nothing changes for the models localm has or downloads; what another program puts there counts as shared. An install from before 0.3.7 keeps working as it did.

When the removal would delete the file, it also refuses while a running localm server that uses this data directory (whichever folder it serves) still has that file loaded - checked regardless of `--yes`, before the confirmation prompt, since this one-shot process shares no memory with a server and has to ask over HTTP; a server it cannot reach counts as "cannot rule it out", not as a green light. `localm unload` talks to the server serving the current directory (or `LOCALM_URL`); with no argument it unloads every model that is not busy with a request and stops the image, video and music runtimes no job is using; a model still busy after a short wait is left loaded and named in the output (exit code 1 when nothing could be unloaded for that reason). A named model that is still busy after the wait is left loaded and the command exits 1. `--force` stops the requests running on a busy model (the reply being written is cut off) and unloads it. A named model that is not loaded is a no-op.

### Convert a model llama.cpp cannot read

```bash
localm convert MODEL --copy       # write a converted copy beside the file and register it
localm convert MODEL --in-place   # replace the file, once the new one is written and checked
localm convert MODEL              # asks which
```

PrismML's ternary GGUF types (PQ2_0, PTQ1_0, PQ1_0) are converted into Q2_0 with the same weight values. `localm run` asks before it converts; a server does not convert. See [models.md](models.md#weight-formats-llamacpp-cannot-read).

### Scan models for hidden data and poisoned chat templates

```bash
localm scan                     # every registered model
localm scan MODEL|PATH [-v] [--json]
localm scan MODEL --sanitize [--chat-template-file FILE | --drop-chat-template]
localm scan MODEL --keep-anyway # keep a flagged model as it is
```

A downloaded GGUF can carry more than weights: data after the last tensor, data in the alignment padding or in the weights themselves, and a chat template that makes the model print a command for you to run or tells a tool-using agent to download and run a script. `localm scan` checks every GGUF part for those hiding places, checks that every byte of a safetensors file belongs to a tensor, checks a PyTorch checkpoint (`.pth`, `.pt`, `.ckpt`, `pytorch_model*.bin`) without unpickling it for code it would run and data outside its members, and lints every chat template (in the GGUF, or a Hugging Face folder's `tokenizer_config.json` and `chat_template.jinja`) for commands, downloads, file access, decompression and injected directives, including directives that only appear when a message contains a trigger phrase. It never samples: it reads the tensors of every type it can judge in full and shows how far it is in large models, so a first scan of a big library takes a while; `localm doctor --scan-models` reuses a result while the file is unchanged. It runs on its own after `localm pull` and `localm add`, and `localm doctor --scan-models` reports every registered model (a plain `localm doctor` does not scan the models).

A scan that cannot check everything (for example a tensor type this localm does not know) says so and is never reported as clean. Types it reads but has no rule for (PrismML's own formats until a sample from their quantizer exists, and Q8_1 and Q8_K) are listed as not checked, and the model then reads as partly checked rather than checked. So does every model whose loader cannot be asked which weights it uses: image, video and music models and their parts, projectors, adapters and single `.safetensors` and `.pth` files. Exit code 1 means a finding or an incomplete scan. Nothing is changed unless you pass `--sanitize`, which writes `<name>.sanitized.gguf` beside the file: the same weights, nothing after the last tensor, zeroed padding, hidden Q8_0 data cleared. When the chat template is suspicious, the copy takes the reviewed template you pass with `--chat-template-file` (for example the original model's), or none with `--drop-chat-template`. Register the copy with `localm add` and remove the old entry with `localm rm`.

It is your file and your call: `--keep-anyway` keeps a flagged model as it is. The findings are then shown as kept (acknowledged), never as clean, and flagged again when the file changes or a new kind of finding appears. `localm pull` and `localm add` ask at a terminal whether to keep a flagged model as it is, and take `--keep-anyway` to answer yes without asking; the GUI's model list offers Keep anyway on the badge. Over MCP, `pull_model` reports the findings and does not load a flagged model, or one whose scan could not check everything, unless you pass `keep_anyway: true`, which records the same acknowledgement for findings. That is the only place a scan result stops a load: `localm run`, `localm serve` and the GUI load any registered model you pick, and when its scan found something you did not acknowledge, could not check everything or did not finish, the load prints and logs a warning that names the model and the problem.

A model that was never scanned or changed since its scan is marked not scanned, and a scan that was interrupted is run again by the next `localm scan` or `localm doctor --scan-models`.

The scan finds what known attacks use, not everything a determined author could hide. In the weights it flags what no quantizer writes: NaN weights, a scale that is not a number, a ternary code an encoder never emits, and Q8_0 data behind a zero scale that does not look like real quantized weights (`--sanitize` clears every such Q8_0 block either way). Content behind a zero scale in the other formats is counted and listed as not judged, because quantizers write it for weights too small for their scale and for experts the calibration never reached, and nothing in such a block tells that from hidden data. It cannot see data stored in the low bits of weights that still count, in a sub-block whose scale is small but not zero. A tensor the model never reads is flagged when the loader can say so: for a GGUF model, llama.cpp is asked (it refuses a file with more tensors than its architecture reads, and the scan then names the tensors that look unused); for a Hugging Face folder, transformers builds the model without weights and reports the weights it has no place for. That takes a few seconds per folder. A projector or adapter GGUF, a part of an image, video or music model, a single `.safetensors` or checkpoint file, a model whose own code would have to run, a quantized model the check cannot build, a model type the installed runtime does not know yet and a file localm repairs while loading are listed as not judged with the reason, and the model list shows which checks were not made. A file the runtime cannot read at all makes the scan incomplete. For a Hugging Face model folder it lists the Python and compiled files, `auto_map` entries and `custom_generate` folders the folder ships, and reports them as a finding only when that code would run (the setting that allows model-bundled custom code is on and the model does not run on a native class). The template lint matches text after folding fullwidth and compatibility letters to plain ones and removing zero-width characters, and it reads at most 256 KiB of each template and 16 templates per model (a longer template is itself flagged, and what was not read is reported as not checked). Every Unicode default-ignorable character (zero-width characters, joiners, Hangul fillers, variation selectors) and every format character is removed before matching, and a template that holds any is flagged. It can still be avoided by a template that builds its text at render time: letters from other scripts that look Latin, pieces joined in a different order than they appear, the `reverse` filter or a slice applied to a variable rather than a string, or other string filters and methods. See [Model safety](models.md#model-safety).

---

## Media generation

These are core CLI commands, not plugin installs. The GUI Media pages and the `/generate-*` chat commands belong to the media plugins. See [docs/flux-setup.md](flux-setup.md) and [docs/video.md](video.md) for ComfyUI model setup.

```bash
localm image "A cat on a sunny beach"
localm image "a lighthouse at dusk" --size 768x512
localm music "lofi, jazzy, mellow" --lyrics song.txt -d 180
localm video "a fox runs through snow" --duration 5
```

Options (all optional): `localm image` takes `--negative`, `--guidance`, `--cfg`, `--seed`, `--image PATH` (image-to-image) with `--denoise`, `--lora`, `--size WIDTHxHEIGHT` and `-o/--out` (default `./image_<timestamp>.png`). `localm music` takes `--lyrics FILE`, `-d/--duration` seconds (1 to 3600, default 120), `-o/--out` (default `./music_<timestamp>.wav` natively, `.flac` with ComfyUI), `--seed`, `--steps` and `--cfg`; with an ACE-Step v1 model (the all-in-one checkpoint or its transformer, whose other parts are found as [native-music.md](native-music.md) describes) it also takes `--diffusion-model NAME` (which also takes an ACE-Step 1.5 diffusion model, GGUF or `.safetensors`; `--variant turbo|base` says which one a `.safetensors` without its `config.json` is), `--shift`, `--sampler` (euler, heun, pingpong), `--lyrics-strength`, `--guidance-type` (apg, cfg, cfg_star), `--omega`, `--guidance-interval`, `--guidance-decay`, `--min-guidance`, `--text-guidance`, `--lyric-guidance`, `--no-erg-tag`, `--no-erg-lyric`, `--no-erg-diffusion` and `--step-list` (see [native-music.md](native-music.md)); `--diffusion-model` and the ACE-Step v1 flags apply to the built-in backend and are refused, naming the Settings > Media > Music backend, when the music backend is ComfyUI, and a flag whose value the sampler would ignore under the others (for example `--steps` with `--step-list`) is named in the output instead of stopping the job. `localm video` takes `--negative`, `-d/--duration` seconds (0.1 to 20, default 5), `--fps` (default 24), `--width`, `--height`, `--image PATH` (image-to-video), `--end-image PATH` (the last frame, for a first-last-frame workflow), `-o/--out` (default `./video_<timestamp>.mp4`), `--seed`, `--steps` (default 30) and `--cfg`. With ComfyUI all three also take `--input KEY=FILE` (a file for one of the workflow's own inputs: its title, its node id, or `start_image` / `end_image`) and `--set NODE.INPUT=VALUE` (any field of the workflow, read as JSON when it parses; an option of the command that sets the same input wins, and the output names the field it replaced); both repeat, a file given twice for one key is refused, and the built-in backend refuses them by name. `localm music` with an ACE-Step 1.5 ComfyUI workflow also takes `--bpm`, `--key`, `--time-signature`, `--language` and `--reference-audio`. See `localm <command> --help` for each default.

In privacy mode (the default) nothing is kept unless you save it: with `-o` the file is written there; without it you are asked whether to save the result (and for another path when it cannot be saved there), and with nobody at the terminal the command stops before generating and asks for `-o`. `localm config privacy_keep media` keeps generated media in privacy mode too. In `localm run`, `/generate-image`, `/generate-music` and `/generate-video` hold their result until the chat ends and `/save-media [file]` copies the newest one into the current folder. See [docs/privacy.md](privacy.md).

`localm image`, `localm video` and `localm music` need no ComfyUI: with nothing set up
they use the built-in native backends (stable-diffusion.cpp for images and video, ACE-Step
1.5 on KoboldCpp for music), which install their runtimes on first use
([docs/video.md](video.md)). `localm setup-sdcpp` and `localm setup-music` (under Setup and
diagnostics) install them ahead of time; `localm setup-music` also downloads the default
music models, which a generation never downloads by itself. Full guides:
[docs/native-image.md](native-image.md), [docs/native-music.md](native-music.md).

### localm's own ComfyUI (optional)

localm can run its own managed ComfyUI instead of depending on your install, so it
can pin a known-good version and carry fixes. Off by default; your own ComfyUI is
never modified. Full guide: [docs/managed-comfyui.md](managed-comfyui.md).

```bash
localm comfy setup                 # provision it (copies your ComfyUI, or a fresh hardware-matched install)
                                    # media routes to it right away (comfy_target defaults to "own")
localm comfy status                # is one installed, which ComfyUI is targeted, and is it running
localm comfy update                # advance to the shipped pinned version, re-apply localm's patches
localm comfy remove [--models] [-y]   # delete it (keeps the managed models unless --models; -y skips the confirmation)
```

`localm comfy setup` takes `--copy-custom-nodes` / `--no-custom-nodes` (copy path
only; you are asked when custom nodes are present). `localm comfy update` takes
`--reinstall-requirements` and, for testing, `--commit <sha>`.

### Starting and stopping ComfyUI

These drive whichever ComfyUI localm targets - the managed one or your own.

```bash
localm comfy status                # ...including whether it is running, and whether localm launched it
localm comfy status --no-ping      # skip the liveness check (offline and instant)
localm comfy start                 # start it without running a generation
localm comfy start --media music   # start it with the music plugin's own ComfyUI settings
localm comfy stop                  # abort the render, clear the queue, free its VRAM
localm comfy restart               # stop it, then launch a fresh one
```

`start` and `restart` need a running localm server (`localm gui` or `localm serve`; they exit 1 without one), because the
handle on a ComfyUI localm launched belongs to the process that launched it.
`stop` also works without a server: localm records each ComfyUI it launches in
its data folder, so `localm comfy stop` can end the one `localm image`,
`localm music` or `localm video` started and left running, after checking that
the recorded process (its pid, start time, program and command line) is still
that ComfyUI. `localm comfy stop` never kills a ComfyUI you
started yourself: it aborts the render and frees the VRAM, and says so rather
than implying the process is gone. When that ComfyUI does not accept the abort, `stop` says so and exits 1. `localm comfy restart` does the same to a
ComfyUI you started yourself and launches nothing; it relaunches only one localm
started, or starts one when none is running. A cold start compiles GPU kernels and can take
minutes, so `start` and `restart` wait for the configured `comfy_launch_timeout`. `localm comfy status` also works without a server, but then reports whether localm launched the running ComfyUI as unknown.

Pressing Ctrl-C during `localm image` / `localm music` / `localm video` tells
ComfyUI to abort that render and free its VRAM. A ComfyUI those commands
started keeps running for the next one, and they say so; `localm comfy stop`
ends it.

Whether localm targets the managed instance is decided by one setting,
`comfy_target` (`own` by default, or `user` to force your own ComfyUI) - localm
uses the managed instance only when it is `own` AND an instance is installed;
otherwise it uses your own ComfyUI.

### ComfyUI workflows

Each media plugin can generate with an uploaded ComfyUI workflow (in ComfyUI:
Save > API format) instead of the shipped default - the same picker the GUI's
Image/Music/Video pages expose. This governs `localm image`/`music`/`video`
too, not just the GUI, and works fully offline (no running server needed).

```bash
localm comfy workflow list image                    # uploaded workflows, and which is active
localm comfy workflow add image my_flux.json --use   # upload, and select it
localm comfy workflow use image my_flux.json         # select an already-uploaded one
localm comfy workflow use image --clear              # back to the shipped default
localm comfy workflow rm image my_flux.json          # delete (refuses the active one; -y skips the confirmation)
localm comfy workflow add image my_flux.json --name flux2.json   # store it under another filename
```

The media argument is `image`, `music` or `video`.

`localm plugin config <name> workflow <file>` reaches the same selection - it
is what `add --use`/`use` write to - but only `workflow list` shows what is
actually uploaded.

---

## Knowledge (RAG)

```bash
localm rag add NAME PATH... [--embed] [--force] [-y] [--key-files]   # index files/folders into a collection
                                 # (--force without --embed asks before dropping a collection's embeddings;
                                 # with no embedder reachable it stops, exit 1, and drops nothing)
                                 # (prints a count of skipped files and runtime folders, by reason;
                                 # exits 1 when a file failed or a file named on the command line
                                 # was not added, 0 when files found in a folder were only skipped)
                                 # (files in a folder or an archive that look like keys, passwords or
                                 # certificates are left out and listed; --key-files adds them)
localm rag list                  # collections with doc/chunk counts
localm rag docs NAME [--left-out]  # list a collection's documents: path, chunks, status
                                 # (--left-out: what its folders hold that it does not, and why)
localm rag query NAME "text" [--embed] [-k N] [--relevant-only] [--context "previous message"] [--rerank|--no-rerank]   # show the top matching excerpts (-k: how many, default 4)
                                 # (--relevant-only: only those over the chat's relevance floor;
                                 # --context: the previous chat message, searched together with a
                                 # "text" that refers back to it, with --relevant-only;
                                 # --rerank/--no-rerank: re-score the best hits with an installed
                                 # reranker; default is the rag_rerank setting)
localm rag resync NAME [--embed] [--prune-missing]  # re-walk the indexed folders: pick up new and
                                 # changed files, flag ones that have vanished
localm rag repair NAME [--embed] [-y]  # re-index every known document from scratch
localm rag reembed NAME [-y]     # recompute vectors with the current embedding model, without re-reading source files
localm rag rm-doc NAME PATH      # remove one document from the index (file kept)
localm rag rm NAME [--yes]       # delete a collection (index only, files kept)
```

CLI indexing is lexical-only (BM25) by default, with no engine involved; pass
`--embed` to `add`/`query`/`resync`/`repair` to also compute embeddings via a
running localm server (`--url` to point at a non-default one, also on `reembed`),
matching the GUI's hybrid retrieval; `add` and `query` fall back to lexical-only
when no server is reachable. `repair` without `--embed` on a collection that has embeddings drops
them for every re-indexed document, so it asks first (`-y` accepts the drop); with
nobody to answer (a script, cron) it keeps the embeddings by recomputing them.

`resync` is the incremental one to run regularly (`--prune-missing` to also drop
entries whose file is gone; off by default so an unplugged drive cannot delete
your index). Put it on a schedule with
`localm job add sync-docs --rag --collection NAME --cron "0 3 * * *"` - see
[docs/jobs.md](jobs.md#keeping-an-indexed-folder-current).

A named API key's whole RAG reach - indexing, querying, and every other
collection route - can be confined to specific folders with `localm key
create NAME --scope rag --rag-root DIR` (repeatable) - see
[API keys](#api-keys) and [docs/rag.md](rag.md#per-key-folder-scoping).

The `localm rag` commands work on their own; enable the rag plugin for the Knowledge page and for grounding chat replies in a collection. PDF parsing is built in. See [docs/rag.md](rag.md) for retrieval design.

---

## Scheduled jobs

```bash
localm job add NAME --prompt "..." [--cron "0 9 * * 1-5" | --every SECONDS]   # neither: every 3600 seconds
localm job add NAME --prompt "..." --disabled      # create it disabled until `job enable`
localm job add NAME --prompt "..." --coder --cwd DIR --scope "tests/**"
localm job add NAME --memory --every 21600         # synthesise memory facts, no prompt needed
localm job add NAME --rag --collection COLL --cron "0 3 * * *"   # keep a Knowledge collection current
localm job list                  # id, name, schedule, state, last status
localm job show JOB_ID           # full definition: schedule, prompt, cwd/scope, allow_shell
localm job run JOB_ID            # run once now, record the result (in the running server if there is one)
localm job results JOB_ID [--limit N] [--offset N]  # past run results, newest first
localm job enable JOB_ID
localm job disable JOB_ID
localm job remove JOB_ID         # delete the job and its results
```

`--cron` and `--every` are mutually exclusive, as are `--coder`, `--memory` and `--rag`; `--rag` needs `--collection`. A job's `--model NAME` picks a specific registered model to run it with (chat
and coder jobs; otherwise the server's active model, unless the job needs
something it lacks, in which case an installed model that has it runs it
instead), and a coder job needs `--allow-shell` to run unrestricted (off by
default: read plus confined edits, no shell, no network).

The `localm job` CLI, the Jobs GUI tab, and the plugin's `/api/jobs` routes share one on-disk store. The scheduler only ticks while a `localm gui`/`localm serve` (with the jobs plugin active) is up. See [docs/jobs.md](jobs.md).

---

## Memory

```bash
localm memory list [--all] [--json]        # what localm has remembered about you
localm memory show ID                      # one fact in full, with its provenance
localm memory add "fact" [--kind semantic|episodic] [--importance F]
localm memory forget ID [-y]               # delete one fact (not recoverable)
localm memory forgotten                    # facts localm archived on its own
localm memory restore ID                   # bring an archived fact back
localm memory corrections [--json]         # proposals consolidation left for review
localm memory accept ID | reject ID        # resolve one proposal
localm memory clear [-y]                   # erase everything, archive included (not recoverable)
```

Reads and writes the same store the app and the `memory` plugin's chat recall
use, and works whether or not that plugin is installed - the plugin only adds
the automatic recall-on-chat and background consolidation hooks. `add`,
`restore`, `accept` and `reject` write to the store, so they refuse in the
default `privacy` mode (set `mode` or `chat_mode` to `log` or `full` first), and
`corrections` lists nothing there (it prints why and exits 0). `forgotten` lists
the archive, which is filled when the record cap evicts a fact or an accepted
correction replaces one; `forget` is a hard delete that never reaches it. See
[docs/memory.md](memory.md).

---

## Configuration

```bash
localm config temperature 0.7
localm config dry_multiplier 0.8          # DRY in this app's own chats
localm config n_gpu_layers 99
localm config n_ctx 8192
localm config port 8650
localm config confirm_remove false
localm config comfy_launch_cmd "D:\path\to\comfyui.bat"
localm config autoprune_missing_models true
localm config language de                        # interface language: en (default), de, es or fr
```

`localm config KEY VALUE` always sets a value; `localm info` prints the current ones, except that a token, key or password shows only as `(set)` or `(not set)`. Config lives at `<data dir>/config.json` and only known keys are settable (both the CLI and the GUI validate against the schema). Only the settings you actually changed are stored in the file. Set `require_auth true` (or `LOCALM_REQUIRE_AUTH=1`) to fail closed: requests are then refused whenever no key is configured, for example after the last key is removed (`localm config require_auth true` is itself refused while no key exists, since that would lock you out; the environment variable is not); `localm gui` and `localm serve` refuse to bind past loopback unless an API key of at least 8 characters is set (exit 2; `--insecure` overrides it, and a bind address set in Settings falls back to loopback with a warning instead), and a running one whose last key is removed refuses requests until a key is set; `cors_origins` widens CORS (locked to localhost by default); `allowed_hosts` (or `LOCALM_ALLOWED_HOSTS`, comma-separated) adds host names the server answers to, for a reverse proxy or your own DNS name (by default only its own names and addresses; `"*"` turns the DNS-rebinding check off). See the [API keys](#api-keys) section and [security.md](security.md) for the auth and scope model, and [docs/tls.md](tls.md) for LAN serving.

### Dynamic context window

The context window starts at `n_ctx` (default 4096; a value you save is held to the length each model was trained for; `--ctx` is not, nor is `n_ctx_max` with `ctx_auto` off) and grows automatically when a conversation outgrows it, in `n_ctx_grow` steps (default 4096), up to `n_ctx_max` (default 16384). Small windows load fast; long chats get room when they need it; the ceiling keeps VRAM use predictable.

```bash
localm config n_ctx_max 32768    # raise the ceiling
localm config n_ctx_grow 8192    # grow in bigger steps (fewer rebuilds)
localm config ctx_auto false     # use the fixed n_ctx_max ceiling instead of memory sizing
```

`ctx_auto` is **on by default**: the ceiling is what the machine can hold. At load it is the window whose KV cache fits the memory the load puts it in (free VRAM when every layer is on the GPU, free system RAM for a CPU-only load (`-g 0`, or a runtime with no GPU backend), both for a partial offload), or, when larger, the window whose whole KV cache fits free system RAM, up to the model's trained window; `n_ctx_max` is not used. The ceiling is checked again after every reply and whenever a prompt passes it, so memory freed or taken later moves it. A conversation grows its context in place, without reloading the model: past what VRAM holds the KV cache moves to system RAM and replies run slower (the chat says so). When a conversation reaches the ceiling it is compacted; when even that is impossible you get a clear error instead of an out-of-memory crash. An explicit `-c/--ctx` larger than the ceiling always wins.

When the memory it needs cannot be measured (for example free VRAM on a GPU runtime that cannot read it), `ctx_auto` falls back to a fixed 16384-token ceiling (set `ctx_auto false` and raise `n_ctx_max` to change it).

`ctx_reserve` (default 16384) is the window a load is planned for, at most 65536. A Mixture-of-Experts model sized automatically keeps more of its experts in system RAM so this window's KV cache stays on the GPU; any other model keeps its layers. A request that declares a window with `min_context` or `context_reserve` plans the next load for it; a loaded model is not reloaded for it and grows in place. The coding agent declares 32768 tokens. A long chat that compaction can bring inside the ceiling is compacted and the model stays loaded.

```bash
localm config ctx_reserve 32768  # keep a 32k window on every load
```

Long chats compact automatically before they collide with the ceiling. See [docs/architecture.md](architecture.md) for the compaction and VRAM-sizing details.

### Unloading other models to make room

`unload_for_room` decides what a model switch does when the new model needs video memory other models hold: `always` (the default) unloads this instance's idle models, `ask` asks first and names them (only a model switch you make is asked; any other load, such as an API request that names another model, behaves as `never`), `never` keeps them loaded and gives the new model the video memory that is left. A switch that does not fit under `never` offers to load beside them, slower, or to unload them for this load only. A model of another localm instance is unloaded only after you confirm a switch.

A model switch also asks before it loads a model whose weights the CPU reads while generating (layers on the CPU, or a Mixture-of-Experts model's experts kept in system RAM) do not fit the free system RAM with 2 GiB to spare, the same threshold `use_mmap` auto uses. The question gives the free and needed RAM and names another localm instance that already has the same model loaded, which you can use instead of loading a second copy. Confirming loads it anyway, and generation then reads those weights from disk. A load that is not a model switch you make, such as an API request that names another model, is not asked and keeps the warning it prints when the load runs.

### Multi-GPU: picking the main device

On a multi-GPU system a GGUF model is spread over every GPU by default (see the next section); the main GPU is where an HF (transformers) model loads, where a GGUF model's vision projector goes and where native music starts (KoboldCpp's CUDA or Vulkan build). `localm gpus` lists every detected device (index, name, VRAM) and marks the configured one:

```bash
localm gpus                        # list detected GPUs
localm config main_gpu_index 1     # make device 1 the main GPU
```

The GUI has the same control: Settings > Model > Live tuning (apply now) shows a "Main GPU" dropdown once more than one GPU is detected. An index that no longer matches a currently-detected device falls back to device 0 with a logged warning rather than silently loading onto the wrong card. For a GGUF model placed over two or more GPUs, the vision projector then goes on the GPU of that placement with the most memory left, without a warning.

`localm gpus` omits the free-VRAM figure (printing a note instead) rather than show a number it cannot stand behind, when the reading is process-scoped or otherwise untrusted for the platform - notably AMD ROCm/HIP on Windows.

### Mixture-of-Experts: reducing VRAM footprint

When a Mixture-of-Experts model does not fit in VRAM and GPU layers are
auto-sized (`n_gpu_layers_auto`, with `n_gpu_layers` left at 99, the
defaults), localm keeps the routed experts of as few layers as needed in system
RAM with every layer on the GPU, before it moves any whole layer to the CPU
(on several GPUs, checking each card's own share). The load output names the choice and how much
expert data each generated token reads from RAM, which bounds the speed:

```
  moe placement: every layer on the GPU; the routed experts of 18 of 48 layers stay in system RAM (Mixture-of-Experts) - ...
  moe speed: 18 of 48 layers keep their experts in system RAM; ...
```

`n_cpu_moe` sets it yourself: the expert weights of the first N layers stay in
system RAM while the rest runs on the GPU.

```bash
localm config n_cpu_moe 16        # keep 16 layers' worth of experts on CPU
localm config n_cpu_moe 0         # automatic, only when the model does not fit - the default
```

A value above 0, or an explicit `n_gpu_layers`, is used as given. No effect on
a normal (dense) model. The Settings page has the same field ("MoE expert
layers on CPU"). See
[docs/gpu-setup.md](gpu-setup.md#mixture-of-experts-reducing-vram-footprint)
for measured numbers.

`moe_cache_mib` gives the experts kept in system RAM a cache in VRAM: the most
used ones stay on the GPU instead of being copied there again for every batch.
It applies only when those experts are read into memory, not memory-mapped
(`use_mmap` auto does that when they fit in available RAM), and the VRAM is set
aside for any model with experts. It is off by default (0) and experimental in
llama.cpp.

```bash
localm config moe_cache_mib 3072  # a 3 GB expert cache
localm config moe_cache_mib 0     # off - the default
```

### KV cache type: more context in the same VRAM

`kv_cache_type` sets the element type of the KV cache (the per-token memory the
context window uses).

```bash
localm config kv_cache_type f16    # llama.cpp's default - the default
localm config kv_cache_type q8_0   # about half the KV memory, about 1.9x the context
```

`q8_0` stores 34 bytes per 32 values instead of 64, so the automatic context
ceiling (`ctx_auto`) and the VRAM estimate grow by about 1.9x for the same free
VRAM; decoding is slightly slower. It needs flash attention, which
llama.cpp turns on by itself; a model or runtime that cannot use it fails to
load and the error names `kv_cache_type`. Applies at the next model load. The
Settings page has the same field ("KV cache type").

### Memory-mapping: models larger than system RAM

`use_mmap` controls whether the model file is memory-mapped, so only the pages a
run touches are resident instead of the whole model being read into RAM first.

```bash
localm config use_mmap auto       # localm decides - the default
localm config use_mmap on         # always memory-map
localm config use_mmap off        # always read the whole model into memory first
```

With `auto` and every layer on the GPU (`n_gpu_layers` left at 99; a smaller
count is treated as a partial offload even when it covers every layer), localm reads the weights that stay in
system RAM (the token embeddings, and any MoE experts kept off the GPU) into
memory when they fit available RAM with 2 GiB to spare (inside a container,
its memory limit counts). When they do not fit available RAM but fit what the
machine can still commit with 2 GiB to spare (on Windows RAM plus free page file,
on Linux available memory plus free swap, inside a container only its own memory
limit and the swap it may use; macOS has no such figure) and fit physical RAM, they are
read into plain memory instead of mapping the file, so loading does not stall
the desktop. A read beyond the RAM that is free says so before the load starts
(the system moves other programs' memory to disk to make room), and a read that
fails for lack of memory is run again with the file memory-mapped and the load
says that too. A table the runtime keeps mapped either way is not counted. How much of what is read is pinned is described in
[docs/gpu-setup.md](gpu-setup.md#unpinned-host-weights-when-loading-a-large-model-freezes-the-desktop).
When even the page file cannot hold them, the model is memory-mapped as before; the
desktop may stall for several seconds while such a load reads the file, the
debug log says so, and the load output says:

```
  mmap on: the model may not fit in available RAM, so llama.cpp memory-maps the model file: the weights are read from disk when first used and can be dropped again while memory is short, so generation is slower than with the weights in memory
```

Reads then come from disk until the pages are cached, and a page can be dropped
again while memory is short. (When MoE experts kept in system RAM or a draft model on the
CPU are part of it and the weights the CPU reads while generating do not fit
either, the warning described below is printed before the load instead of this
line.) A model split between GPU and CPU, a load on a machine with
no GPU, and a load where available RAM cannot be read use llama.cpp's own
default instead, which memory-maps the file wherever the device supports it.
Such a load stays memory-mapped whatever the RAM. On Windows a mapped file is requested from the disk in
64 MB pieces, so the server and other programs keep getting the disk while it loads.
When the weights the CPU reads
while generating (its CPU layers, plus a draft model placed on the CPU; the
embedding tables, of which a token reads one row, are not counted, except the
token embeddings when the output layer runs on the CPU and shares them) do not
fit available RAM with 2 GiB to spare, a warning before the load names both sizes
and says the CPU reads them from disk, so generation speed is limited by the
disk, and how to avoid it: free more RAM, use a smaller quant, or put more of the
model on the GPU if VRAM allows. Nothing is said when they fit. `on` and `off` are used as given and the load output names
them (`mmap on` / `mmap off`); with `off`, a load whose weights do not fit
available RAM warns before it starts that it may fail or swap. The setting applies to the loaded model on its
next load; the Settings page has the same field ("Memory-map model files").

### Multi-GPU: splitting one model across several cards

A model too large for any single card's VRAM can load using the combined VRAM of 2 or more GPUs, instead of picking just one:

```bash
localm gpus                              # (split) marks any device in the split
localm config gpu_split_indices 0,1      # split the model across devices 0 and 1
localm config gpu_split_indices 3,1,0    # GPU 3 gets the first layers, then GPU 1, then GPU 0
localm config gpu_split_ratios 3,1       # optional: PIN device 0 to three times device 1's share
localm config gpu_split_indices 1        # GGUF chat model: load on device 1 only
localm config gpu_split_indices ""       # clear it - llama.cpp spreads a GGUF model over every GPU again
```

How much of a GGUF model lands on each card is planned at load time from every card's free VRAM: each card gets a run of layers that fits its free memory, counting the layers' weights, their share of the context (KV cache) and about 1.5 GB per card for llama.cpp's working buffers (`vram_overhead_mb`); the cards are filled in the order `gpu_split_indices` lists them (by GPU number when it is blank) whenever localm plans the load (when it cannot, the log says so and llama.cpp uses its own device order), the output layer goes on the last card that holds a layer, and a card that cannot hold anything useful is left out. localm then tells llama.cpp exactly which cards to use and how many layers each takes, so llama.cpp sets nothing up on cards outside the plan. The load output prints the plan (`gpu split: GPU 0 (...): 12 layers, 6.6 of 14.9 GB free; ...`). When the model does not fit, the routed experts of a Mixture-of-Experts model move to system RAM first, then whole layers move to the CPU. Set `gpu_split_ratios` only to pin the shares yourself; the plan then follows your ratios (with automatic GPU layers, fewer layers go on the GPUs when a card would be over its free memory; with a fixed `n_gpu_layers`, the plan says which card is short).

GGUF models use llama.cpp's native layer-split; HF (transformers) models use accelerate's `device_map="auto"` restricted to just the listed devices (every GPU when none are listed), filled in the listed order, with `vram_overhead_mb` left free on each GPU for generation. A single entry loads a GGUF chat model on that device alone, when localm can match the device to llama.cpp's own device list (otherwise llama.cpp's default split is kept and the reason is logged), and loads an HF model on that device with any overflow on the CPU. A longer list with fewer than 2 currently-detected devices (a stale index, or only one still present) drops the split with a logged warning - it never crashes a load. For a GGUF load localm matches each card to llama.cpp's own device list by its PCI bus, so the cards you chose are the ones llama.cpp uses even when it numbers them in another order; when the two lists cannot be matched, llama.cpp's default split is kept and a warning says why. On a CUDA or ROCm build with an integrated GPU beside a discrete one, the integrated GPU is listed, and llama.cpp does not use it. A split or single entry that names an integrated GPU llama.cpp leaves out refuses the GGUF load with a message saying so. On the `vulkan` or `sycl` runtime build the indices are not translated (torch and nvidia-smi cannot see or number Vulkan-only or SYCL-only devices); they are checked against the runtime's own device list, and a number it does not list is left out with a warning. There the numbers mean that backend's own device order, which is exactly what the GUI's selectors list on that build. The GUI has the same control: Settings > Model > Live tuning (apply now) shows "Split across GPUs" checkboxes next to the Main GPU dropdown (one ticked GPU loads a GGUF model on that GPU only, two or more are filled in the order you tick them, none ticked uses every discrete GPU), and the model search results hint when a model would fit split across your GPUs but not on the largest one alone.

### Keeping more than one model loaded

localm already keeps several models resident at once when they fit: loading a
second model does **not** evict the first if a live free-VRAM reading shows it
fits alongside (for a GGUF model the backend sized, its own figure for the
load; otherwise the estimated need plus a 1 GB headroom; and, with a split
configured, enough room on every split device). Only when it does not fit is a
resident model evicted, least-recently-used first. A model that is currently
generating is waited for; if it stays busy, a model switch asks before it stops
that reply. When the free-VRAM reading stays inconclusive after the idle models
are unloaded and the reading is retried, the HTTP server refuses the load (503)
and the MCP server loads the model alone, rather than stacking models until the
driver runs out; on the HTTP server with `unload_for_room never` (or `ask`, for
a load that is not a model switch) such a load goes beside the others. The rest
applies to the HTTP server (`localm serve` / `localm gui`) and the MCP server
(`localm mcp`); the MCP server does not read `unload_for_room`.

Two optional knobs override that arithmetic when you would rather decide
yourself:

```bash
localm config max_resident_models 2         # keep at most 2 models loaded at once
localm config max_resident_models 1         # strict single-resident (evict on every switch)
localm config pinned_models tiny-a,tiny-b   # never evict these to make room
localm config max_resident_models ""        # clear the cap - back to free-VRAM arithmetic
localm config pinned_models ""              # clear every pin
```

Both are off by default, so behavior is unchanged unless you set them. The cap
bounds how many models stay loaded regardless of how much headroom there is
(on the HTTP server while `unload_for_room` is `always`, the default; there, with
`ask` or `never`, a model that fits is loaded beside the others over the cap; the
MCP server always applies the cap);
pinning protects named models from being chosen as the eviction victim (it never
loads a model on its own). If pins leave nothing that can be evicted, the load
still goes ahead and the missed policy is logged rather than silently dropped.

**Note:** the native 2-device split load path is verified end to end (real device enumeration, a lopsided configured ratio honored in the per-layer placement, coherent inference across the split) against two genuinely distinct Vulkan devices, and the ratio/index validation and parameter wiring are unit-tested. Not yet verified on real multi-GPU hardware: VRAM pressure and out-of-memory behavior across cards (the second test device is a software one backed by system RAM), and the amd-rocm (HIP) multi-device path. Report an issue if a split load misbehaves.

---

## API keys

localm's HTTP surface is protected by a bearer key. Manage the owner key and mint named, scope-limited keys from the CLI:

```bash
localm key show [--reveal]      # show the active owner key (masked, or full with --reveal), or that no key is set: "open mode", or locked by require_auth
localm key generate             # generate a random owner key, persist it, print it once
localm key set KEY              # persist a specific owner key you provide (8+ characters: letters, digits, - and _)
localm key clear [-y]           # remove every key, return to open mode (-y skips the confirmation, except for the last key, which needs a terminal and always asks)
localm key create NAME --scope chat --scope rag   # mint a named key limited to those scopes (--scope/-s is required)
localm key create NAME -s rag --fs-access host --rag-root D:\docs --expires-in 86400
localm key create NAME -s coder:full --allow-privileged --allow-owner-provider-keys   # may use your Claude and OpenAI keys
localm key list                 # list named keys (metadata only, never the secret)
localm key rm KEY_ID [-y]       # revoke a named key by ID (-y skips the confirmation; the last key needs a terminal and always asks)
localm key recover              # recover owner access after a lockout (run locally on the server machine): mints a new owner key, signs out browser sessions, leaves named keys working
```

The owner key can also be set outside these commands: the `LOCALM_API_KEY` env var, or a `<data dir>/auth.key` file.

Removing the last key (`key clear`, or `key rm` of the only key with no owner key set) returns the server to open mode, so it is refused unless it runs at an interactive terminal: piped input exits 1 and changes nothing, and the confirmation is asked even with `-y`. A server bound past loopback without `--insecure` refuses every request except `/health` and `/whoami` while it has no key, until a key is set again.

`key create` takes three optional confinements beyond `--scope`/`-s`, each narrowing what the key can do below what the owner can:

- `--fs-access [none|host]` - host filesystem reach for the coder/file tools. Defaults to `none` (device-upload-only); `host` grants the whole server disk, same as the owner.
- `--rag-root DIR` (repeatable) - confines the key's whole RAG reach (indexing and every other collection route) to exactly these folders instead of the global folder policy. Omit for no per-key restriction. See [docs/rag.md](rag.md#per-key-folder-scoping).
- `--expires-in SECONDS` - the key stops working this many seconds after creation. Omitted means it never expires.

A scope is one of localm's own or the scope of an installed plugin; any other is refused and nothing is minted, so install a third-party plugin before making a key for it.

`--allow-owner-provider-keys` lets the key's coder sessions and jobs use your Claude and OpenAI keys, billed to you, when its holder has not saved one. It is off unless given and cannot be changed later.

Privileged scopes (`config:write`, `plugins:admin`, `keys:admin`, `admin`, `coder:full`) are refused by `key create` unless you pass `--allow-privileged`; an owner-authenticated `POST /v1/keys` API call can mint them too. See [security.md](security.md) for the auth and scope model, and [docs/tls.md](tls.md) for serving over a LAN.

---

## The local CA

On a network bind localm serves HTTPS with a certificate from its own local CA in `<data dir>/tls` (see [docs/tls.md](tls.md)). To replace that CA on purpose (it is damaged, or its key may have leaked):

```bash
localm tls regenerate-ca        # asks first
localm tls regenerate-ca --yes  # does not ask
```

The old `ca.crt` and `ca.key` are kept in an `old-ca-<date>` folder in `<data dir>/tls`. Every device that trusted the old CA must trust the new one (open `https://<this computer>:<port>/localm-ca.crt` on it); a running localm uses the new CA after it restarts. localm never replaces a damaged or unreadable CA on its own: a network bind names the problem and this command.

---

## Shell completion

```bash
localm completion powershell   # also: bash, zsh, fish
```

In bash/zsh/fish, model names complete for the MODEL argument of the model commands and for the `--model` option of `rerank`, `speak` and `coder` (not for `job add --model`, `mcp -m` or `setup-embeddings --model`). PowerShell completes the same commands, options and model names, and quotes a model name that contains a space.

---

## Plugins

```bash
localm plugin status            # what is installed and which installs are active
localm plugin install NAME      # copy NAME from the store and enable it (or a path to a plugin folder; --force overwrites an existing install from a folder)
localm plugin enable NAME       # enable an already-installed plugin
localm plugin disable NAME      # disable but keep it installed
localm plugin uninstall NAME    # remove it (add --delete-data to drop its data)
localm plugin refresh [NAME]    # re-sync installed first-party plugin(s) with the bundled store
localm plugin setup             # pick a starter set interactively
localm plugin setup --defaults  # coder, rag, web and tts, no prompt (also: --all, or --plugins a,b)
localm plugin install-deps NAME # install a plugin's pip extras on this host
localm plugin install-deps --all  # fill in missing extras for every enabled plugin
localm plugin install-deps      # no NAME: only list what is missing
localm plugin config NAME       # show one plugin's own settings and their values
localm plugin config NAME KEY   # show one setting
localm plugin config NAME KEY VALUE   # set it (a blank VALUE clears the override)
```

`plugin config` edits the per-plugin settings blocks the GUI edits under
Settings. `localm config` cannot reach them: it writes top-level keys, while
these live under a plugin of their own.

```bash
localm plugin config image workdir /srv/comfy   # for image only, not music/video
localm plugin config video float_type fp8_e4m3fn
localm plugin config music use_config_from image  # reuse image's backend settings
localm plugin config image workflow mine.json     # pick an uploaded workflow
localm plugin config tts voice af_heart
```

`image`, `music`, `video` and `tts` work offline, and each can hold its own
value for a field instead of sharing the global `comfy_*` default. Any other
plugin declares its settings as it loads, so listing or setting those needs a
running localm (found the way `localm status` finds it, or set `LOCALM_URL`).

The store names are `coder`, `browser`, `image`, `music`, `video`, `rag`, `web`, `memory`, `voice`, `tts`, `jobs`, and `mcp` (plus the protected `chat`). On Linux with an NVIDIA GPU the store also offers the opt-in `exllama` (EXL2 and EXL3 models); `plugin setup --all` leaves it out, so install it by name. Plugins with heavy Python dependencies carry them in a pip extra, installed on the host by default (the `auto_install_plugin_deps` setting; `--no-deps` to skip, `--with-deps` to force, on `install`, `enable` and `setup`, or `localm plugin install-deps` later). Installing from the CLI runs the plugin's install step too (installing `voice` downloads its Whisper speech model once, unless network access is off) and otherwise changes configuration only: a running GUI server picks up the plugin's HTTP routes and tabs the next time the GUI reads the plugin list (reload the page), with no restart; stdio plugins like mcp take effect on the next `localm mcp`. See [docs/plugins.md](plugins.md).

Third-party plugins are folders containing a `plugin.toml` manifest and Python files. Install from a local path with `localm plugin install <path>` (the same command takes a store name or a directory); installation is a local directory copy, made offline; if the plugin defines an install step (`on_install`), that runs once afterwards, and what it does is up to the plugin. See [docs/plugins.md](plugins.md) for the full authoring contract.

---

## Coding agent

```bash
localm coder --model mymodel              # interactive session in the current repo
localm coder "fix the failing test"       # single task
localcoder --model mymodel                # same thing, standalone entry point
localm coder --model mymodel --pin-model  # always answer with mymodel
localm coder --system "always run pytest before finishing"   # custom instructions for this run
localm coder "make the suite pass" --until "pytest -x"       # one-shot, verified by exit code
localm coder --model mymodel --verify "pytest -x"            # interactive, same check per turn
localm coder --model mymodel --seed 1234                     # reproducible sampling
localm coder "add type hints" --cwd D:\path\to\repo --scope "src/**/*.py"   # other directory, confined file access
localm coder "review this" --online --model gpt-6.3-astra    # OpenAI (--anthropic for Anthropic); key: see below
localm coder --url http://localhost:11434/v1 --model llama3.2 --no-server   # any OpenAI-compatible server
localm coder "fix the bug" --ci --output-format json         # CI: auto-approve, no colors; exit 0 finished, 1 not finished (max turns), 2 startup error, 3 tests fail
localm coder "fix the bug" --yes --output-format jsonl     # unattended: the agent's events on stdout, one JSON object per line
localm coder doctor --model mymodel                       # check the model server, context window, tool calls, git, verify command and MCP servers
```

`--anthropic` and `--online` need that company's API key. Save it once, or set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (without either, the coder asks for a key for that run when started at a terminal, and otherwise ends):

```bash
localm config anthropic_api_key              # asks for the key without showing it
localm config openai_api_key                 # the same for OpenAI
localm config openai_api_key ""              # removes the saved key
```

The key is kept in the data folder's `model_source_credentials.json`, limited to your account (localm warns when the folder cannot do that), and also set or removed in Settings > Plugins > Coder. A saved key is used instead of the environment variable. `localm coder doctor` says which of the two is in use. The key is never shown again, and it is sent only to that company's own address.

With these two providers the coder speaks their own tool format (Anthropic's Messages API, OpenAI's Responses API) and sends the model's reasoning back to it between steps.

- Which model: `--model`, else `LOCALCODER_MODEL` or the project's `model` when your key has it, else the remembered one, else `claude-opus-5-6` or `gpt-6.3-astra` (the first model your key lists when it lacks that one). `--model` applies to that run only.
- `/model` in an interactive session lists the models your key offers; `/model 2` or `/model <name>` switches and remembers the pick (in privacy mode the pick lasts for that session). The remembered models are the settings `coder_anthropic_model` and `coder_openai_model`, also in Settings > Plugins > Coder; `localm config coder_anthropic_model` without a value lists the models and asks which one to save.
- A model name is checked with the provider before the first task, on `/model` and when saved in Settings. One your key does not have stops there with the closest names (for a remembered model that is gone, an interactive start instead lists the models and asks which to use); when the provider cannot be asked, a line says so and the name is used.
- Only the settings you set are sent. A setting the model refuses is left out, and the coder says so.
- When earlier messages change (compaction, `/forget`, `/cd`, `/reindex`, a trust change), the conversation is sent again as text and the model's earlier reasoning is not carried over.
- In a project that is not trusted, `LOCALCODER.md` reaches these models as a tool result, not as part of their instructions.
- Tool results are not shortened after they are sent; Claude clears old ones itself when the window fills, and a compaction summarises the session.

`localm coder` and `localcoder` refuse to run (exit 1) until the coder plugin is installed and enabled: `localm plugin install coder`. The rest of the options:

- `-m/--model` (or `LOCALCODER_MODEL`), `-u/--url` (or `LOCALCODER_URL`), `-k/--api-key` (default `localm`, or `LOCALM_API_KEY`; a `require_auth` server needs the real key), `-p/--port` for the auto-started server (first free in 8642-8741), `-c/--cwd`.
- `--no-server` starts no server; `--new` starts a dedicated one instead of attaching to the one already running for the project. When no server runs for the project but another localm of the same home runs for a different folder and already has the requested model loaded, `coder` offers to use that copy instead of loading a second one: it names the folder and port, and Yes is the default. Answering No loads its own copy; `--new` never asks. In a run with no terminal (a one-shot TASK with piped output, `--ci`, `--output-format json|jsonl`) it uses that copy without asking. The attach reads the other instance's model list, never switches or unloads its model, asks it for no larger context window than a request needs, and sends that instance's credential only after the answer; the files and tools stay in this run's own project folder. Attached to that server while it holds another model, `coder` switches it to `--model` and says so; if the server cannot load it, `coder` says why and its requests still name the model, so the server tries again on the first one.
- `--max-turns` (the turn limit per task: default 40, 0 for no limit) and `--max-tokens` may also come from `.localcoder/config.toml`; `--temperature`. Without `--max-tokens` a reply may use all the room the context window leaves on a localm server, whatever its `max_tokens` setting; on another server it has that server's limit, which grows when a reply is cut off in the middle of a call or an answer. A limit you set is kept. The coder asks a localm server, one reached with `--url` included, for the repeat penalty of the Coding repeat penalty setting (`coding_repeat_penalty`, 1.0 by default: no penalty, because code repeats tokens by nature); set `repeat_penalty = <positive number>` in `.localcoder/config.toml` to use another value for one project (a value that is not a positive number is ignored with a warning). The general Repeat penalty setting does not apply to the coder. A task that has used all its turns asks you whether to give it more turns: always in an interactive session (also with `--yes`, which approves tool calls, not turns), and in a one-shot TASK at a terminal unless it runs with `--yes` (or `auto_approve = true` in `.localcoder/config.toml`), `--ci` or json/jsonl output. Answer Enter for as many turns again, a number, 0 for no limit, or `n` to stop; the GUI coder asks the same on a card. A stopped task, or one nobody could ask, gets one closing account from the model of what is done and what is not; a task you stopped counts as stopped by you, and one nobody could ask ends as not finished and says how to raise the limit. `--verbose` prints the tools' output, in a one-shot run on stderr (the first 40 lines of each).
- `-y/--yes` auto-approves destructive tool calls (when the model writes calls outside the `<tool_call>` format it is asked about each one whether it meant it to run: a call it meant counts as written in the format, a call it calls an example does not run, and without a clear answer the call is asked about, or denied in an unattended run; a call that stands only in the model's reasoning, or that localm also finds, in a notation it reads, in text the user did not write, such as a file or a tool result, is asked about or denied, and a refused one is not asked about again in that task; a call the model rewrites from another notation, and a call it writes in the `<tool_call>` format or as a reply that is nothing but the call, are not matched against such text), `--interactive-confirm` (with `--yes` or `auto_approve`) still asks before every tool that runs code (`run_shell`, `run_shell_background`, `run_tests`, an untrusted MCP server's tools), `--dry-run` runs without executing destructive or code-running tools.
- `--allow-network` lets an unattended run (a TASK, nobody to confirm) use `fetch_url`, `web_search`, the browser tools and `git_push` without asking while `net_mode` is `ask`; without it they are denied, unless the `coder_unattended_network` setting is `allow` (`localm config coder_unattended_network allow`, or Settings > Plugins > Coder). It covers that run only. `net_mode` `off` still refuses them, and an interactive session still asks.
- A one-shot TASK exits 0 when it finished, 3 when its work is done and tests fail (also when `--until` ran tests and they still fail), and 1 when it did not finish (the turn limit, a circuit breaker, a tool call denied for want of `--yes`, an `--until` command that is no test run and still fails); for 1 and 3 it prints one line on stderr saying how it ended and how to continue. A run you stopped yourself exits 0. `--resume` with a value that cannot be a session id (a task typed right after the flag) exits 2 before anything starts.
- `--estimate` plans only and exits (it needs a TASK, and refuses without one before it attaches to a server); `--patch-mode FILE` captures all file writes as a unified diff written to FILE (`-` for stdout); `--native-tools` uses the OpenAI-compatible tools API (automatic for `--online` and `--anthropic`).
- `--mode privacy|log|full` (default: the project's `.localcoder/config.toml` `mode`, then the `coder_mode` or `mode` setting, else `full`; see [docs/privacy.md](privacy.md)); `--output-format text|json|jsonl` for non-interactive runs; `-r/--resume [ID]` resumes the last saved session or the one named by ID. A run that ended normally is kept as a finished session, so `localm coder "also add X" --resume` continues that conversation (the next message goes into it), and an interrupted run resumes where it stopped; `/sessions` marks each as finished or interrupted. A project keeps its five most recent finished sessions (a session open in the GUI is never removed), and interrupted ones stay until resumed or deleted. A run without `--resume` always starts a new conversation. In `privacy` mode nothing is saved, so there is nothing to resume.
- `--output-format jsonl` writes each agent event (`tool_call`, `tool_result`, `token`, `turn`, `info`, ...) to stdout as one JSON object per line as it happens (a sub-agent's events too, each with an `"agent"` key naming it: `"reviewer"`, or `"reviewer/helper"` for a sub-agent of a sub-agent), then a closing `{"type": "final", "success", "end", "response", "turns", "total_tokens", "denied"}` line (`end` is `finished`, `tests fail`, `not finished` or `stopped`; `success` is true for `finished` only; `--output-format json` has the same fields); everything else the CLI prints goes to stderr, and so it does for `--output-format json`, whose stdout is exactly the one result document. `jsonl` needs a TASK.
- `--language NAME[@VERSION]` sets the project's language and version (`python@3.13`, `cpp@20`, `java@17`, `rust@2021`; repeatable for a mixed project) and `--toolchain LANG=PATH` the interpreter or compiler to use for one (`python=/usr/bin/python3.13`; repeatable). See [Project language and version](#project-language-and-version) below.
- `localm coder doctor` (also `/doctor` in a session) checks the model server is reachable and accepts the key, which tool-call protocol the session uses (native tools API, or XML calls the server holds to a grammar once a call opens), the context window against the repo map, the git state, whether the verify command resolves, the project config, and that each configured MCP server starts. It starts no server of its own; it attaches to the one running for the project or to `--url`/`--port`. Exit 1 when a check fails. `--output-format json|jsonl` for scripts.

Every request the agent makes needs structured tool calls. When `--model`
names a model whose chat template cannot format them and an installed model
can, localm answers with that one instead; `--pin-model` keeps the named
model. In the GUI coder, a session started without choosing a model follows
the model selected in the sidebar the same way, while a session given a
model is pinned to it.

The agent auto-starts `localm serve` when needed and plans with tool calls: reading and searching the project, writing and patching files, running the shell and the test suite, git, web fetch and search, image generation, Knowledge-collection search, background jobs, and delegating to sub-agents. Plus any MCP server tools, plugin-exported tools, and Agent Skills available in that project. The full list is in [Built-in tools](#built-in-tools) below. It asks before destructive actions, is told part way through a long task to say what blocks it instead of guessing, asks you for more turns when a task reaches its turn limit (`--max-turns`, default 40; 0 for no limit), and verifies its own code changes before answering. It keeps its sessions by default (full mode: a checkpoint for `--resume`, an audit log, a transcript and lessons for the project); `--mode privacy`, the `coder_mode` setting or the project's `.localcoder/config.toml` keeps a session private.

### Built-in tools

The agent ships 49 built-in tools. "Confirms" means the agent stops and asks
before running it by default; "Restricted" means a shared, non-owner session may
use it at all. The GUI coder has the same set except `ask_user`, which only the
terminal offers; its plan-mode tools work through the plan card (see [gui.md](gui.md)).

| Tool | What it does | Confirms | Restricted |
|---|---|---|---|
| `read_file` | Read a file, truncating large ones (re-read a region with offset) | no | yes |
| `list_dir` | List a directory | no | yes |
| `tree` | Recursive tree with sizes, skipping noise dirs | no | yes |
| `search_files` | Find files matching a glob | no | yes |
| `grep` | Regex search over file contents, skipping noise dirs | no | yes |
| `outline_file` | List a source file's classes, functions and methods with exact line spans (Python parsed exactly; other languages by pattern, labelled approximate) | no | yes |
| `find_references` | Find call sites of a symbol across the indexed project (best-effort, regex-based) | no | yes |
| `git_status` | Working-tree status | no | yes |
| `git_diff` | Unstaged diff, or staged with `staged=true` | no | yes |
| `git_log` | Recent commits, oneline | no | yes |
| `read_todos` | Read back the task list written with `set_todos` | no | yes |
| `set_todos` | Record the session task list (replaces the previous one) | no | yes |
| `ask_user` | Ask the user a question, optionally with numbered options (REPL only) | no | no |
| `enter_plan_mode` | Switch to plan mode: only read-only tools run until a plan is approved | no | no |
| `exit_plan_mode` | Present the plan for approval and leave plan mode when approved | no | no |
| `search_tools` | Return the full usage of tools the prompt lists by name only | no | no |
| `read_output` | Read back a tool output that was too long to show in full, by line range or regex | no | yes |
| `write_file` | Write a new file or replace a whole one. It does not run when it would drop lines the model does not have in its context, or would leave a much shorter file without `allow_shrink`. When a reply ends in the middle of it, the finished lines are kept and the model sends only the rest, with `start_line` where it is not clear which line it continues | yes | yes |
| `edit_file` | Replace the first occurrence of exact text | yes | yes |
| `edit_files` | Apply the same exact-string edit across several files, all-or-nothing | yes | yes |
| `edit_notebook_cell` | Replace one cell's source in a `.ipynb` | yes | yes |
| `patch_file` | Apply a unified diff, more reliable than `edit_file` for multi-hunk | yes | yes |
| `search_replace` | Regex search and replace across many files | yes | yes |
| `read_env` | Read `.env` and environment, with secret-looking values masked | no | no |
| `run_tests` | Run the detected suite (pytest, unittest, cargo, go, npm/yarn, Maven, Gradle, dotnet, CMake/ctest, meson, make) | yes | no |
| `run_shell` | Execute a shell command | yes | no |
| `run_shell_background` | Start a shell command in the background, returning a job id (see "Background jobs" below) | yes | no |
| `check_shell_job` | Check a background shell job's state, the addresses it listens on, whether you kept it, and its output | no | no |
| `kill_shell_job` | Stop a background job and its process tree; for a background sub-agent's job, the sub-agent runs no further tool call and ends after its current reply | yes | no |
| `git_commit` | Stage and commit (without `files`, every change, new untracked files included; localm's own session files in `.localcoder` are never committed) | yes | no |
| `git_create_branch` | Create a branch, optionally checking it out | yes | no |
| `git_push` | Push the current branch; a branch with no upstream is pushed with `--set-upstream` and the result says so | yes | no |
| `spawn_agent` | Spawn a sub-agent for a sub-task and return its result | yes | no |
| `spawn_agent_background` | Start a sub-agent in the background, returning a job id | yes | no |
| `check_agent_job` | Check a background sub-agent's state and result | no | no |
| `dispatch_parallel` | Run up to 2 sub-tasks at once, each in its own git worktree | yes | no |
| `fetch_url` | Fetch a URL and return its text, HTML stripped | see below | no |
| `web_search` | Search the web, returning titles, URLs and snippets | see below | no |
| `generate_image` | Generate or refine an image with the local pipeline (skipped under `--dry-run`, refused under `--patch-mode`) | yes | no |
| `rag_list_collections` | List indexed Knowledge collections and their stats | no | no |
| `rag_search` | Search a named Knowledge collection for excerpts | yes | no |
| `browser_navigate` | Open a URL in the automated browser (browser plugin) | see below | no |
| `browser_click` | Click a CSS selector | see below | no |
| `browser_fill` | Type into a form field | see below | no |
| `browser_read` | Read the visible page text | no | no |
| `browser_screenshot` | Save a PNG of the current page into the project (skipped under `--dry-run`, refused under `--patch-mode`) | yes | no |
| `browser_console` | Read the page's console messages | no | no |
| `browser_network` | List requests the page made and any the network policy refused | no | no |
| `browser_close` | Close the browser session | no | no |

To keep the prompt short, the system prompt documents the everyday tools in full and lists
the less frequent ones (the git commit, branch and push tools, background shell jobs and
sub-agents, `dispatch_parallel`, `edit_notebook_cell`, `read_env`, `generate_image`, the
Knowledge and `browser_*` tools, and every MCP and plugin tool) by name and one line. The
agent calls `search_tools` for a tool's arguments before its first use. With `--native-tools`
the prompt lists every tool in one line, since the tools API carries the arguments, and a
listed-only tool is declared to the API once `search_tools` has returned it. A small model
(the phi family and `tiny` models) still sees every tool in its one-line list.

The eight `browser_*` tools appear only when the `browser` plugin is
installed and enabled, and are always unavailable to a restricted session -
"a restricted session never browses" is a deliberate exclusion, not an
oversight. See [network.md](network.md#the-browser-plugin).

Things the table cannot express, and each of them matters:

- **`fetch_url`, `web_search`, and `browser_navigate`/`browser_click`/`browser_fill`
  follow the network policy, not this column.** They confirm when `net_mode` is
  `ask` (the default), auto-approve included, and run without asking when it is
  `allow`; the first `web_search` asks in both while no search services are chosen
  ([network.md](network.md#choosing-the-services)). An unattended run, which cannot confirm, denies them under `ask` unless
  `--allow-network` or the `coder_unattended_network` setting allows them (`git_push`
  too). `git_push` is refused when `net_mode` is `off`, and it refuses a remote or branch that begins
  with `-`. See [network.md](network.md).
- **Tools that run code ask even when writes do not.** `run_shell`,
  `run_shell_background`, `run_tests` and an untrusted MCP server's tools run code
  the project controls (a test suite runs the project's own test files). A one-shot
  `localm coder "TASK"` without `--yes` denies them, `--interactive-confirm` asks
  before each, and an untrusted MCP server's tools ask before every call even under
  `--yes`. `generate_image` writes a file and asks exactly like `write_file`.
- **Untrusted content re-arms confirmation.** Once the session has read a web page,
  a search result, an MCP tool's output or a skill, every destructive, network or
  code-running tool asks again until your next message, even with writes
  auto-approved; an unattended run without `--yes` denies them.
- **Restricted sessions are allowlisted, not denylisted.** A newly added tool is
  unavailable to a shared session until it is explicitly added, so this column
  fails closed rather than open.
- **LocaLM's own data.** A tool call that reaches LocaLM's key, settings or
  scheduled-job files, or changes a key or a setting with `localm key` or
  `localm config`, needs your approval of that exact call, even with writes
  auto-approved, and is denied when nobody can be asked. A command that does it
  another way, such as from a script file, changes nothing: LocaLM refuses it and
  tells the coder to run the plain command, for which you are asked. In a terminal
  window the coder opened, LocaLM asks you there. A program that works around this on
  purpose is not stopped. A restricted session is refused and not asked.
- **A restricted session stays in its project folder.** Its file and git tools
  see that folder only, also when it lies inside a larger repository.
- **A restricted session leaves the project's coder configuration alone.** It
  starts no MCP server, loads no plugin tools or skills, and its write tools refuse
  any path inside a `.localcoder` directory, at any depth. A `search_replace`
  sweep skips matching files there and lists them in its result.
- **The `--scope` glob confines file tools only.** `run_shell` and `run_tests`
  start a process, which a path check cannot bound, so a command can still reach
  outside the scope. Disable those tools for a hard boundary.

**Programs in the project folder (Windows).** A command, a hook or an MCP entry that the coder
runs does not find a program in the project folder by its bare name; write `.\name`.

**Background jobs.** A job `run_shell_background` starts (a dev server, a watcher)
stops when the run ends, unless you keep it. When a terminal session is attached to
a localm server on this machine, the server runs its jobs, so a kept job runs on
after `localm coder` exits, until the server stops; without a server (`--online`,
`--anthropic`, another `--url`, an older localm) the jobs run in the coder process
and always stop with it. When a job starts listening on a port, the coder asks
after the turn (or when the run ends): keep it until localm stops, stop it when the
run ends (the default), or stop it now, for that job, the rest of the session, or
always in this project. The `coder_background_servers` setting (`ask`, `keep` or
`stop`) answers instead of asking; a session's or project's own answer wins over it.
A run nobody watches (a one-shot TASK without a terminal, `--ci`, `--output-format
json`, MCP `run_coder_task`, a scheduled job) is never asked: with `ask` its jobs
stop with the run. The agent is told the address and your answer, and starting the
same command in the same folder again returns the running job. At most
`coder_background_jobs_per_run` (4) jobs run per run or session and
`coder_background_jobs_per_server` (12) per server. Every job stops when the localm
server stops, and after a crash the server's crash watchdog stops them. Ctrl+C during
a turn in the interactive session stops that session's jobs that are not kept and
names the kept ones. At the start of a session the agent is told which jobs other runs
left running in its folder, with their addresses, so it does not start a second copy.
The agent stopping a kept job, or another run's, needs your approval of that exact
call, also with `--yes`, and is refused in a run nobody watches.

`localm coder jobs` lists the background jobs on every localm server of this home on
this machine, kept ones first, with their address, the run that started them and
their state. `localm coder jobs stop <id>` stops one and its process tree (`stop
--all-kept` every kept job, `stop --all` every job), `keep <id>` keeps one until the
server stops, `unkeep <id>` lets it stop with its run, `log <id> [-n LINES]` prints
the last lines of its output (read from at most its last 64,000 characters; the
server keeps the newest 256,000 characters of each stream), and `clear` takes the jobs that have ended out of the list. `--port` picks
one server when several run, and `list --json` prints the list as JSON. A stop that
fails, and a server that cannot be asked, exit 1. In the interactive session `/bg
stop|keep|unkeep <id>` does the same, and the GUI's Background jobs dialog shows the
session's jobs and the kept ones with Keep running, Let it stop with its run, and
Stop; a job that opens a port shows the same buttons in the session.

**Verification by exit code.** The agent's own "I am done" is not evidence, so localm
judges a change by running a command and reading its exit code - the harness runs it,
not the model, which is what makes it un-gameable. For a one-shot task that is
`--until "pytest -x"`: the task is retried (up to `--goal-max-iters`, default 5) until
the command exits 0, and a run that never gets there exits non-zero rather than
claiming success. Interactive sessions (the REPL and the GUI coder) run the same check
at the moment the agent would otherwise finish a turn that changed files. The command
defaults to the project's obvious one - `cargo test`, `go test ./...`, `npm test` when
package.json defines a test script, Maven, Gradle, `dotnet test`, CMake/ctest or meson
with a configured build folder, `make test`, or pytest when the project has a pytest
setup -
and only when that runner is actually installed: a Rust project on a machine without
cargo gets no check rather than one that can only fail. A project with no detectable
check simply runs without one. If the command cannot be started at all, that is
reported as "could not run - nothing was actually verified", which is neither a pass
nor a failure charged to the agent; a command that runs and fails is retried as
normal, including when it fails because something it calls is missing. Override it with
`--verify COMMAND`, a `verify = "..."` key in `.localcoder/config.toml`, or `/verify`
mid-session; turn it off with `--no-verify` or `/verify off`. When the check keeps
failing, the agent is told (and told not to edit the check to force a pass); when the
attempts run out or change nothing, the answer names the check that fails and the task
does not count as finished. A check has no time limit. One that prints nothing and uses
no processor for 600 seconds is ended, and Stop ends a running one. An ended check gave
no answer, which is not a failure: the agent is told so once, and the check runs again if
the agent then changes something; otherwise the task ends as not finished and the answer
says that the check did not finish. Sessions
opened with a shared, scoped key never run a verify command - those sessions have no
process execution at all. In the GUI the same three controls sit in the coder setup
form: a verification command, a fix-attempt cap, and a skip-verification toggle.

A detected check, the project's own tests and its linters are programs from the
project, so an interactive session asks once per folder before it runs them, right
after the first approved change. `a` and `n` are kept for this folder, `y` counts for
the session, and Enter means not now. The answer covers checks that are added later. A
no holds with `--yes` too, and the agent is then not asked to run the tests itself;
`/verify ask` takes an answer back. There is no question for a command you typed
(`--verify`, `/verify <command>`, `/goal <command>`), for a `verify` key in the
folder's own trusted `.localcoder/config.toml`, with `--yes`, or for a ruff that is
installed on the PC and not in the project. When the session asks about the project's
`.localcoder` files anyway, that question lists the checks too and its answer covers
both. A session fed from a pipe has nobody to ask, so it runs no detected check: name
it with `--verify`, or pass `--yes`. `/cd` counts as another folder: the check is
detected again, and a typed check and goal mode end.

**Plan mode and questions.** `/plan` in the REPL switches plan mode on, or off when it is
already on (`/plan on` and `/plan off` set it outright); the agent can enter it itself
through its `enter_plan_mode` tool. In plan mode only read-only tools run - reading,
searching, git status/diff/log, the task list - and every tool that writes a file, runs
a command, uses the network or starts a sub-agent is refused by the harness, whatever
the model emits. Background jobs started before plan mode keep running. When the agent
has a plan it presents it with `exit_plan_mode`, and you answer `y` (approve; plan mode
ends and edits ask as they did before), `a` (approve and auto-run: for the rest of that
task gated tools run without asking, except what the shell safety gate or an
always-confirm setting holds back, a loosely written call the model did not confirm and a call
that reaches localm's own data folder, and the project's verification check runs before the
task finishes, detected when none is set; while the failing tests change the agent
keeps fixing, up to 8 rounds or 20 minutes, and when the same tests keep failing, or
the rounds or the time run out, the task is reported as not verified), or `n` or any text (the agent stays in plan mode and gets
your feedback). A plan written as an ordinary reply never reaches that prompt, so the
agent is told twice to present it with `exit_plan_mode`, and the task then ends as not
finished. `/plan off` leaves plan mode without a plan. The agent can also ask you
a question with `ask_user`, offering numbered options or taking a typed answer. `ask_user`
is a terminal feature: the GUI coder and one-shot tasks do not offer it. Plan mode is in the
terminal and on the GUI Coder page, where the plan arrives on a card (see [gui.md](gui.md));
one-shot tasks do not offer it.

### Project language and version

The coder detects each project's languages and versions from its own files and says
them to the model on the line after the working directory ("Project language: Python
3.14 (pyproject.toml requires-python >=3.14). Write code this version accepts."). It
reads, without running anything: a project virtual environment's `pyvenv.cfg`,
`.python-version`, `requires-python` (pyproject.toml, setup.cfg, setup.py), `pom.xml`,
`build.gradle(.kts)`, `CMakeLists.txt`, `meson.build`, a Makefile's or
`compile_commands.json`'s `-std=`, `*.csproj`/`*.fsproj`, `package.json` (`engines`,
TypeScript), `tsconfig.json`, `.nvmrc`, `go.mod` and `Cargo.toml` (`edition`). A
folder with no such signal gets no language line. Several languages are listed with
the one with the most source files first.

In a project with parts that have their own project files (`frontend/package.json`,
`services/api/pyproject.toml`, `native/CMakeLists.txt`), each file gets the language
and version of the nearest project file above it. A `requirements.txt`,
`.python-version`, `Makefile`, `tsconfig.json`, `.nvmrc` or `compile_commands.json`
refines the project it sits in, and makes a folder a part only when no project file is
above it. A part takes the languages and versions it does not declare itself from the
project around it. The session's first message lists the
parts ("Project parts: frontend/ TypeScript 5.6 (target ES2022, Node 22); services/api/
Python 3.14 or newer."), and the first `read_file`, `write_file` or edit of a file in a
part whose languages differ from the project folder's ends with a short note such as
`[frontend/: TypeScript 5.6 (target ES2022, Node 22)]` (naming only what differs), once per part until the
conversation is compacted. A file with no build file above it gets no language. The
syntax check uses the file's own version, and `run_tests path=frontend` runs that
part's runner in that folder.

Set it yourself with `--language` (CLI), the Language field in the GUI coder setup
form, the `language` parameter of the MCP `run_coder_task` tool, or `language =
"python@3.13"` (a list for several) in `.localcoder/config.toml`. One part can be
corrected on its own: `--language frontend/=typescript@5.6`, the GUI's field for that
part (it shows what was detected there), `frontend/=typescript@5.6` over MCP, or a
`[language]` table keyed by folder (`"." = "python@3.13"`, `frontend =
"typescript@5.6"`). A folder's choice wins over the project-wide one, which wins over
detection. The version is free text: the coder ships no version table.

The interpreter or compiler comes from this machine: the Windows `py` launcher, PATH,
the Pythons uv manages, and Pythons installed into localm's home folder. A program
inside the project folder is never picked up or run by itself (a Python on PATH there
is not even asked its version), and PATH is searched only in its absolute folders,
never the current folder; the same holds for the build tools `run_tests` and the
verify check run (cargo, go, npm, yarn, cmake, ctest, meson, mvn, gradle, dotnet, make),
except the project's own `mvnw` or `gradlew` wrapper, which is its pinned build tool. A
PATH folder that is a link or junction into the project counts as inside it, and so does
one that cannot be resolved. When such a program is not on PATH outside the project,
`run_tests` says it is not installed and runs nothing. The `mvnw` and `gradlew` wrappers
are project code, trusted like the project's tests that `run_tests` runs anyway: they run
wherever `run_tests` is allowed, and a restricted session, which has no `run_tests`, never
runs them. Name one with `--toolchain
LANG=PATH` (or `FOLDER/LANG=PATH` for one part, such as `frontend/node=...`), the GUI's interpreter field (it shows the version it reads), the MCP
`toolchains` parameter (needs the server's `--coder-shell`; without it an MCP task runs
no toolchain program at all, so a project's `[toolchains]` table is not used and `.py`
files are checked with localm's own Python or tree-sitter), or a `[toolchains]` table
in `.localcoder/config.toml` (`python = "/usr/bin/python3.13"`, or a
`[toolchains.frontend]` table for one part), which is used only
once the project is trusted and otherwise reported as ignored. A restricted session
runs none of them. The version is always read from the program itself; a path that
does not run or reports another language stops the session from starting, with the
reason. For Python the interpreter's version is the version the code is checked
against. A compiler or runtime is named beside the language version and never
replaces it: the model is told `C++17, compiler g++ 13.2.0`, and a C++ standard, Rust
edition or TypeScript version still comes from the project or `--language`.

**Syntax check by version.** After a write or edit, and when a `.py` file is read,
Python code is checked by an interpreter of the project's version (a long-lived
checker process started with `-I -S`, which compiles the text in memory and runs
nothing of the project), or in-process when that is localm's own Python version. Only
that check, and the JSON and TOML checks, can refuse an edit that breaks a file which
parsed before. When no interpreter of the project's version is installed, the result
says so, the tree-sitter parser and then localm's own Python give a note that never
asks for working code to be rewritten (an edit that neither of them can parse is still
refused, and so is one that both parse but localm's own compiler rejects, such as
`return` outside a function), and an interactive `localm coder` (or the
GUI's Install button) offers to install that Python with uv into localm's home folder,
only with your yes and only when the network setting allows downloads (uv runs with its
cache in that folder, without its own configuration files, links or registry entries,
so nothing is written elsewhere). Java, C, C++,
C#, TypeScript, JavaScript, Go, Rust, Kotlin, PHP, Ruby, Swift and Scala files get a note from the tree-sitter parser
(`gofmt -e` and `rustfmt` when installed). For Java, C and C++ whose release or standard is known and whose compiler is installed, the file is also compiled without building anything (`javac --release N`, `g++` or `clang++ -fsyntax-only`) and a note names what only the project's own version rejects, such as a `record` in a Java 8 project or C++20 syntax in a C++17 one. Such a note never refuses a change, because
tree-sitter knows only the newest grammar and can mistake macros for errors. When
tree-sitter cannot be loaded, the log says so with what stops working, `localm coder
doctor` shows it on its `syntax` line, and a Python note that could not use it says
the change was not refused.

**Test runners.** `run_tests` (and the verification check) tries, in order: Cargo, Go,
npm/yarn (a `package.json` with a `test` script), Maven (`mvnw` first, then `mvn -B -ntp
test`), Gradle (`gradlew` first, then `gradle test`), `dotnet test`, pytest for a Python
project (a pyproject.toml, setup.py, setup.cfg, tox.ini, pytest.ini, conftest.py or
Pipfile, or `test_*.py` files under `tests/`), then CMake (the project's
`CMakePresets.json` test preset; an existing build folder of the project, which is
built and tested and never reconfigured or overwritten; or `cmake -S . -B build` when
there is no `build` folder, said in the result), meson, and a Makefile `test` or
`check` target. A runner that is not installed passes on to the next; a `package.json`
without a `test` script, or loose `.py` files, are used only when nothing else fits. A
language you set puts its runners first. A project where none is recognised gets that
answer instead of a pytest run. The verification check never configures a new build
folder itself. Build-tool runs may take 600 seconds; pick part of the
tests with the runner's own option in `extra_args` (`-Dtest=Name`, `--tests Name`,
`--filter Name`, `-R regex`). `extra_args` reach the runner literally, also when it is
a `.cmd` or `.bat` script on Windows. For Go, `path` is a folder or a `_test.go` file; for
Cargo it is a file in `tests/`, or the name of a test. A run in which no test ran is
never reported as passed: the result says that no test ran and why, and it is an error
when a `path` or `extra_args` matched nothing. When the verification check found nothing
to run, the task still ends normally, the answer says so, and the changed files stay
listed as not tested; a check you set yourself and `--until` go by the exit code. In a
multi-module build, `run_tests path=<folder>`
for a module (a folder with its own `pom.xml`, `build.gradle` or `CMakeLists.txt` under
the root's) runs only that module from the root build: `mvn -pl <folder> -am` (which
also builds and tests the modules it depends on), `gradle <project>:test` (the project
path the root `settings.gradle` gives that folder, also through `projectDir`), or ctest
in that folder of the root's build folder. Such a module is not a separate part of the
project. A folder whose build file no build file above it lists as a module (no
`<module>`, no `settings.gradle` include, no `add_subdirectory` that leads to it, with
`${CMAKE_CURRENT_SOURCE_DIR}` and variables set in the same file expanded) gets an
answer naming that file instead of a run. When a settings file or `CMakeLists.txt` names
its modules in code that cannot be read as text (an `include` of a variable, a
`projectDir` outside the project, a variable set in another file), every folder is
accepted.

**Lint after an edit.** When `ruff` is on your PATH (an activated virtualenv puts it
there), a `write_file`, `edit_file`, `edit_files` or `patch_file` on a Python file runs
`ruff check --select F,E9` on it and appends up to 10 findings (unused imports,
undefined names, syntax-level errors) to the tool result, so the agent fixes them in the
same turn. Nothing is installed: with no ruff on PATH the result is unchanged. A ruff
inside the project folder is never run unless its directory is on your PATH, and a
restricted (shared-key) session never runs it. The run is capped at 5 seconds and a
timeout or a ruff failure is reported in the result rather than skipped silently, and
after two in a row the pass stops for that project until the coder restarts. Your
project's ruff configuration (excludes, ignores) still applies. Turn it off with
`diagnostics = false` in `.localcoder/config.toml`.

**Self-review.** An optional reviewer model reads the cumulative diff before the agent
declares a task done and looks for blocking problems - correctness bugs, security holes,
broken or missing functionality, or a check weakened just to make it pass. Off by
default; turn it on with `coder_review` in Settings and it runs automatically, once per
task, feeding any blocking issue back for one more fix pass. The reviewer can be the
agent's own model (the default, same-model self-review), a second small model loaded on
CPU (`coder_reviewer = "local"`), a cloud model (`"openai"`/`"anthropic"`), or a second
OpenAI-compatible server (a URL) - set with `coder_reviewer` / `coder_reviewer_model`. A
network reviewer (cloud, or a non-loopback URL) is skipped in privacy mode, or when the
network policy refuses it (`net_mode` off, `net_deny` / `net_allow`, or a LAN address while
`net_allow_private` is off), falling back to the same-model reviewer with a warning; a restricted session runs no reviewer at all,
regardless of `coder_reviewer`. Ask for a second opinion on demand, at any point in a
REPL session and independent of the `coder_review` setting, with `/review`.

**Reproducible runs.** `--seed N` pins the sampler's RNG, so the same seed with the same
model, prompt and settings repeats the same random choices. Measured bit-for-bit on one AMD
gfx1030 box with the bundled llama.cpp runtime and Qwen2.5-Coder-7B Q6_K: 5/5 identical
responses at `temperature 0.8` with a seed, 5/5 *different* without one, and identical
again after a full model reload. That is one hardware and software combination, not a
guarantee: different GPUs, backends, llama.cpp builds, or concurrent load were not
measured, a GGUF reply can also depend on the requests the model answered before it
(see the prompt cache note in [server-api.md](server-api.md#behaviour-notes)), and
`--anthropic` ignores the flag because the Anthropic API has no seed parameter.

**When the session compacts.** The agent compacts on its own, in the terminal as well
as in unattended runs, when the next request would take more than the model's context
window less the server's reply reserve and 256 tokens, and brings it down to about half
the window (less on a small one: about a quarter at 4096 tokens). It counts the prompt
with the model's own tokenizer through the server (`/v1/messages/count_tokens`); when the
server cannot count exactly, the agent says so once and estimates the size instead. First it drops the output of older tool calls from the context (a file
read, a command's output), keeping a short note of which tool ran on what; the model runs
the tool again when it needs that output. Only when that is not enough does it summarise
older turns. Your current request is kept word for word in the summary; earlier messages you wrote
are listed word for word as far as space allows (each up to 1200 characters, the first
and the most recent ones first), and the summary says how many were left out. A
localm server reports its window; so does a llama-server. With any other server (Ollama,
LM Studio) the agent assumes the `n_ctx` of your localm config (4096 by default), so set
`n_ctx` to the window that server runs. Whatever the window, a request the server refuses
as too long is compacted and sent again once. When even a compacted session does not
fit, it says once that the window is too small.

**Compaction keeps the working state.** When a long session is compacted (`/compact`,
or automatically near the context limit), older turns become a summary of facts, and the
summary message ends with a block the summariser never rewrites: the files this session
changed with their added and removed line counts (new, deleted, or created then
deleted), the verification command and its last result, the code files written since
the last test run, and the durable notes described next. It is rebuilt from what the
session actually recorded every time it compacts. Before summarising, the agent asks the
model for durable notes from the turns about to be condensed (decisions and their
reasons, constraints you stated, commands that worked, pitfalls and their fixes). The
newest 20 notes are carried word for word into later summaries (older ones are left out
first when the block runs out of room, and the block says so) and survive a resume. In `log` and
`full` mode, with episodic memory on (`coder_episodic_memory`, the default), they are
also saved as one lesson in episodic memory, so a later session can
recall them; in privacy mode, in a restricted session, and for a sub-agent they stay in
the session only and nothing is written to disk. Turn the note pass off for a project
with `compaction_flush = false` in `.localcoder/config.toml`.

**Episodic memory.** The agent keeps a per-project log of lessons learned across sessions. Manage it without starting a session:

```bash
localm coder --episodes                    # list stored lessons and exit
localm coder --episodes-archive            # list dropped (merged/evicted/forgotten) lessons and exit (3 when the archive could not be read)
localm coder --forget-episode ID           # drop one lesson (archived, recoverable) and exit (1 when no such id)
localm coder --forget-episodes             # erase ALL episodic memory for this project and exit
localm coder --restore-episode ID          # bring an archived lesson back into recall and exit (1 when no such id, 3 when the archive could not be read)
localm coder --consolidate-episodes        # ask the model to merge related lessons (opt-in, manual only)
```

The GUI offers all of this under **lessons** in the coder setup panel: a stored and a
dropped tab, per-lesson forget and restore, an erase-everything button behind a
confirmation, and consolidate - ids included, so what you read there stays actionable
from a terminal. The GUI also carries web forms of `--estimate` (the **estimate** button under the
composer), `--patch-mode` (a setup toggle plus a **patch** download), `--native-tools` (a
setup toggle, which reports back when the server cannot honour it) and
`--output-format json` (the **export** dialog's result-JSON option).

Give the agent standing guidance (conventions, style, constraints) with a `.localcoder/system.md` file in the repo - it is injected into the system prompt under "## User Instructions" for every session in that project once the project is trusted (`--trust-hooks`; an untrusted project's file is not used, and the session says so). The `--system TEXT` flag overrides the file for a single run. This is separate from `LOCALCODER.md`, the project-memory file, which holds facts **you** add with `/remember` and drop with `/forget`; the agent does not write it itself (its own close-time reflection is stored in the localm data dir, not in your repo).

A `memory_file = "docs/notes.md"` key in `.localcoder/config.toml` makes that one file the project memory instead of `LOCALCODER.md` and `.localcoder/memory.md`. The path is relative to the project folder (the one holding `.localcoder`) and must stay inside it: an absolute path, a `..`, or a link that leads outside is refused with a warning and the default files are used. Like `auto_approve`, `verify` and `model`, it takes effect only once the project is trusted. A restricted (scoped-key) session cannot change the file.

When a session starts, after `/cd` and when the project's trust changes, a line says that the model is given the project notes: `Project notes: LOCALCODER.md is given to the model.` (on stderr in a one-shot run). In a folder that has something to trust and is not trusted, the line ends with `as information only`: the notes are then marked for the model as information, never as instructions. A folder that has only `LOCALCODER.md` has nothing to trust, so its notes are not marked. The GUI shows the same line in the session.

Both files are injected into every system prompt, so both are capped at 3000 characters each to leave room for the repo map and the conversation. Going over is not silent: the agent prints which file was over budget and by how much, and the prompt itself carries a note saying the file was cut. Normal-sized files are injected verbatim.

**Tool hooks.** Run your own commands before and after the agent's tool calls, declared in
`.localcoder/config.toml`:

```toml
[[hooks.pre_tool_use]]
matcher = "write_file|edit_file|patch_file"   # regex on the whole tool name; "*" = every tool
command = "python scripts/guard.py"           # a string runs in the shell, a list runs as-is
timeout = 30                                  # seconds, default 60, at most 600

[[hooks.post_tool_use]]
matcher = "write_file|edit_file|patch_file"
command = ["ruff", "check", "--quiet", "."]
```

Each hook reads one JSON object on stdin: `event`, `tool`, `args`, `cwd` and `project_dir`,
plus `ok`, `output` and `output_truncated` for a `post_tool_use` hook. It runs in the
folder that holds `.localcoder/`, with `LOCALM_CODER_HOOK_EVENT`, `LOCALM_CODER_TOOL` and
`LOCALM_CODER_PROJECT_DIR` set. A `pre_tool_use` hook that exits 0 lets the call run;
exit 2 blocks it and its stderr is the reason the agent is given. Any other result (another
exit code, a timeout, a command that cannot start) also blocks the call, and so does an
invalid `pre_tool_use` entry or an unknown event name under `[hooks]`, until it is fixed. A
`post_tool_use` hook that exits 2 adds
its stderr to the tool result the agent sees (a linter's complaints, for example); any
other failure is shown to you as a warning. Pre hooks run before the confirmation prompt,
so a call a hook blocks is never offered for approval, and they do not run for a call
`--dry-run` or `--patch-mode` skips. The JSON is ASCII-only (other characters arrive as
`\uXXXX` escapes), so a hook can read it whatever its console encoding.

A cloned repository can ship hooks, so a project's hooks run only after you trust them.
A session started at a terminal, a one-shot task included, lists them and asks: `y` trusts
them for this session, `a` trusts them and remembers it (in the localm data folder) until
any hook in the file changes, and anything else leaves them off. A run without a terminal,
with `--ci` or with `--output-format json` never asks: pass `--trust-hooks` to
trust and remember them. Untrusted hooks never run: a tool call an untrusted
`pre_tool_use` hook would check is refused, because the check cannot run, and untrusted
`post_tool_use` hooks are skipped, with a warning either way. In the REPL,
`/hooks` lists them and whether they run, `/hooks trust` trusts and remembers them, and
`/hooks forget` withdraws the trust. In the GUI the **hooks** button in the coder setup
panel shows the same list and trusts or untrusts them; a running session picks up trust
granted or withdrawn there at the next tool call a hook applies to, unless it was
answered at its own terminal (`y`, a refusal, or `/hooks forget`), which it keeps. After `/cd`, the new folder's hooks
apply, with their own trust.

The same trust covers the project's MCP servers (`[mcp.servers.<name>]`, see
[docs/mcp.md](mcp.md)): the prompt lists them with the hooks, and none is started until the
file is trusted. `--trust-hooks`, `/hooks trust` and the GUI button trust both, and changing
a server's command, arguments or environment needs trusting again. A session keeps the MCP
servers of the folder it started in: after `/cd` into another project, trusting its servers
and remembering it (`a`, `--trust-hooks` or `/hooks trust`) starts them in the next session.

Trust covers the hook commands, not the scripts they run, and the agent can edit those
scripts. So when file writes run without confirmation but `run_shell` does not (a one-shot
`localm coder "TASK"` without `--yes`, `run_shell` in `always_confirm`, or a file write
allowed for the session with `a` at a prompt or "always allow" in the GUI), every hook run
needs the same confirmation `run_shell` would, and a run that cannot ask refuses it; if
`run_shell` is disabled in such a session, its hooks do not run at all. `run_tests`
follows the same rule. The project's own checks (the verification command, its tests and
linters) do so where `run_shell` is asked about every time or disabled; otherwise you
answer once per folder (see "Verification by exit code" above). When several read-only calls
run at once, their hooks count toward that batch's two-minute limit. Sub-agents run under
the same hooks, in their own working tree; a restricted session (a shared `coder` key, a
scheduled job without `--allow-shell`) never runs hooks.

---

## MCP server

```bash
localm mcp --print-config     # JSON block for Claude Desktop and friends
localm mcp                    # run as an MCP server over stdio (launched by the client)
localm mcp --no-images        # do not expose generate_image
localm mcp --no-coder         # do not expose the coder tools (run_coder_task, start_coder_task, coder_task_status, cancel_coder_task)
localm mcp --no-memory        # do not expose memory_recall
localm mcp --memory-write     # also expose memory_append (off by default; both memory tools refuse in privacy mode)
localm mcp -m mymodel         # default model for chat/embed tools (default: LOCALM_MODEL env, else first registered)
localm mcp --share-loaded-models   # answer chat with a model another localm instance here has loaded, instead of loading a second copy
```

`localm mcp` refuses to serve (exit 1) until the mcp plugin is installed and enabled (`localm plugin install mcp`); `--print-config` works without it.

Exposes your local models and localm management (chat, model and plugin management, diagnostics, and more) to Claude Desktop and other MCP clients, with tool annotations so a client can confirm destructive calls. See [docs/mcp.md](mcp.md) for the full tool list and both directions: localm as an MCP server, and the coder consuming external MCP tool servers.

---

## Setup and diagnostics

```bash
localm setup-llama                       # auto-detect the GPU, fetch the right backend
localm setup-llama --backend vulkan      # any GPU (AMD/NVIDIA/Intel), no vendor toolkit
localm setup-llama --backend cuda        # NVIDIA  /  --backend amd-rocm (AMD)  /  --backend cpu  /  also: hip, sycl, metal
localm setup-llama --from <build-dir>    # or copy your own llama.cpp build
localm setup-llama --url <archive-url> --sha256 <hex>   # explicit prebuilt archive, optionally pinned to a digest
localm setup-llama --tag b10355          # install and pin an exact llama.cpp release (--tag latest: upstream's newest, untested here; --tag default: the confirmed build)
localm setup-llama --rollback            # back to the previous llama.cpp build
localm setup-llama --force -y            # re-provision even if present; -y accepts the recommended action at every prompt
localm setup-llama --backend cuda --cuda-line cuda-12   # Linux: CUDA runtime without a GPU, for building images
localm setup-card                        # after a change of the graphics card: shows what does not use it, asks, and sets it up (--yes: without asking; --later: not now)
localm setup-sdcpp                       # install the native image runtime (stable-diffusion.cpp), auto-picking the build
localm setup-sdcpp --backend vulkan      # or cpu / cuda (Windows) / rocm / metal
localm setup-sdcpp --status              # which builds are installed, and their devices (--force reinstalls)
localm setup-music                       # install native music: the KoboldCpp runtime, the default ACE-Step 1.5 models, a test track
localm setup-music --backend vulkan      # or cpu / cuda / metal
localm setup-music --status              # installed builds, which backends worked, the default models
localm setup-music --no-models --no-test # runtime only, no default models, no test track (--force reinstalls)
localm setup-embeddings                  # install the on-device embedding model (semantic memory + RAG)
localm setup-browser                     # download Chromium for the automated browser (coder tool)
localm setup-browser --force             # reinstall even if already present

localm make-launcher                     # build the native LocaLM app launcher (see docs/native-app.md)
localm make-launcher --force             # rebuild it (use after a Python upgrade); --quiet reports only problems

localm doctor                            # check Python, llama.dll, GPU driver, VRAM, packages
localm doctor --scan-models              # the same, plus the integrity scan of every registered model
localm info                              # models dir, registry file, config file, native binaries dir, install mode, temp dir, and the full config
localm memory list                       # what localm has remembered about you (see docs/memory.md)
localm status                            # show the localm server serving this directory, and what it is doing
localm status --project D:\path\to\dir   # check that directory instead of the current one
localm ps                                # list running localm servers (per-directory instances)
localm cancel <id>                       # cancel one operation that server is running (id from `status`)
localm stop                              # stop the server serving this directory
localm stop <id>                         # stop one instance by id (or an id prefix, as shown by `ps`, or printed by an isolated server when it starts)
localm stop --all                        # stop every running localm instance
```

`localm doctor` exits with code 1 when any line is a failure (a red cross) and with code 0 otherwise; warnings alone leave it at 0, so a script can run `localm doctor` and test its exit code.

`localm doctor` does not scan the registered models. `--scan-models` adds the integrity scan of every registered GGUF model and Hugging Face model folder (the scan `localm scan` runs; a stored result whose files are unchanged is reused): a serious finding is a failure line, a lesser one a warning, and a scan that could not check everything a warning. The lines that need attention come first, whatever the models are called. Then one line counts the models with nothing found and says how many of them were checked only in part, and the lines after it say what was not checked; `localm list` (column Scan) shows which models those are, and `localm scan NAME` says why for one. A registered model whose file is not there and a llama.cpp runtime that is missing or cannot be used each get a warning too. To only scan the models, without the other checks, use `localm scan`, the Run model scan button in Settings > System > Diagnostics, or `POST /api/doctor/run` with `{"scan_models": true, "self_checks": false}`; without `self_checks`, `{"scan_models": true}` runs the self-checks and then the scan.

`--cuda-line cuda-12|cuda-13` (Linux, with `--backend cuda`) fetches the CUDA build and runtime libraries of that line on a machine with no NVIDIA GPU, which is how the `cuda` and `cuda13` Docker images are built (see [docs/docker.md](docker.md)). The driver check and the load test are skipped, the runtime is recorded as not load-tested, and `localm doctor` tests it on the machine it runs on. A failed fetch exits with an error; it never falls back to another backend.

`localm run` (when no server is serving the directory) and `localm coder` start a background server that keeps running after the command exits (on Windows it starts with no console window); `localm gui` and `localm serve` run in the foreground until Ctrl+C, with or without the app window. On Linux, while the app window is still saving a file, Ctrl+C names it and localm stops once it is saved; a second press at least a second later quits anyway. A save that fails leaves localm running. Once Ctrl+C is stopping localm, another press at least a second later ends it within a few seconds. `localm stop` ends any of them - it asks the server to shut down cleanly (model unloaded, same as the GUI's Settings page), and force-ends the process if it does not confirm within `--timeout` seconds (default 10, and up to 12 more while the server ends a private image, music or video generation, which it says in its reply). While the server's app window is still saving a file, `localm stop` asks at the terminal whether to wait for it or quit anyway; run without a terminal it waits for the file up to `--timeout`, then cancels it and stops. A save that fails while waiting leaves the server running.

`localm status` lists what that server is working on right now - a model pull, a RAG re-embed, a media generation - with each operation's id. `localm cancel <id>` stops one of them (a unique id prefix is enough); a pull's download is ended, and an in-process job stops at its next checkpoint. A scheduled job's run is listed while the server executes it, under its own operation id: cancelling it stops that run and leaves the job and its schedule, which `localm job` manages. A chat reply in progress is not listed either. A server started with `localm serve` reports its activity the same as one started with `localm gui`. When several servers serve the directory (`--new`), `status` names them all and commands attach to the one started first; `localm stop` without an id then lists them and stops none.

`localm setup-embeddings` fetches a small on-device embedding model (default `bge-small-en-v1.5`) so semantic memory and RAG retrieval work without a lexical-only fallback; pass `--model` to choose a known key, a registered model, or a GGUF path (a reranker, a registered model of another type, or a GGUF file whose header marks it as a chat or other model is refused, as by `localm config embedding_model`). Switching to a different model than the one currently configured reports which existing Knowledge collections have embeddings and asks you to confirm before it happens (`-y`/`--yes` skips the confirmation) - see [docs/rag.md](rag.md#how-retrieval-works-and-why-its-lexical-first).

`localm setup-browser` downloads the Chromium build that the automated browser tool drives (the coder's browser tool, and anything else built on `localm.browser`). The `browser` pip extra installs the playwright driver only; this fetches the separate, version-pinned Chromium binary it needs. Respects the network policy and is refused under `net_mode=off` unless `net_allow_model_downloads` exempts it, same as any other explicit download; does nothing on the network when Chromium is already installed. The GUI offers the same download as a Download browser button on the Browser tab and under Settings > Server & network. `--force` reinstalls even if present - note that playwright removes the existing build before redownloading, so a failed `--force` run can leave no Chromium installed at all.

See [docs/gpu-setup.md](gpu-setup.md) for the full GPU setup guide.

---

## Updates and reporting

```bash
localm update                   # check for and apply a newer localm build (you always initiate it)
localm update --check           # only report whether an update is available; do not apply
localm update -y                # apply without the confirmation prompt
localm update --rollback        # go back to the version the last update replaced (installs it again)
localm update --list            # list every release you can install
localm update --to 0.3.0        # install that release, older or newer than yours
localm update --to 0.3.0 -y --allow-unverified   # non-interactive, even if its signature does not verify
localm update --repair          # bring the dependencies, native runtime and components to the installed version
localm update --remove-old-backup     # remove an older localm's update backup that is not provably this install's
localm integrity                # list the files that differ from the installed release
localm integrity --keep [PATH...]     # keep your changed files: they are no longer reported
localm integrity --repair [PATH...]   # write the differing files again from the signed release (and the native runtime)
localm bug-report -m "..."      # generate an editable bug report and offer to send it to the maintainer
localm bug-report -m "what I did" -e "what I expected" -w "what happened" --send   # non-interactive, send immediately
localm bug-report -m "..." --attach workflow.json --attach settings.yaml   # attach up to 5 text, JSON, YAML, log, Markdown or CSV files
localm feedback -m "..."        # write feedback and offer to send it to the maintainer (--suggestion for a suggestion)
localm feedback -m "..." --attach screenshot.png   # attach up to 5 pictures or text files
localm issues [NUMBER]          # list the reports this install filed, or show one by number
```

`update` and `update --check` exit 1 when they could not check for updates, also when no update endpoint is configured (`update_url` and `bugreport_upload_url` both empty), so a script can tell that from "up to date". `issues` exits 1 when the tracker is not configured.

`bug-report` asks three questions (what you were doing, what you expected, what actually happened; Enter skips one) when run in a terminal without `-m`/`-e`/`-w`, and needs at least `-m` or `-w`. It attaches the tail of the running localm server's own debug log when one exists (the most recently started server of this data folder that has one; with no such server, this command's own log), with `--no-log` to leave it out, never chat content, and never the log of a run that has ended. With `--send`, a report that could not be sent exits 1, including one refused because Network access is off. `--send-anyway` sends at once as `--send` does, also while Network access is off: one connection to the bug-report server for this report only, with the setting left off. At the menu, a send refused because Network access is off asks whether to send that report anyway (no is the default). Two reports saved in the same second get separate files. `--attach FILE` (repeatable, up to 5) keeps a JSON, YAML, log, text, Markdown or CSV file, after replacing secret-named values, personal paths and email addresses in it, in a folder beside the saved report (listed in the report by name, size and digest, never inline), uploads it with the report when you send it and links it in the issue, and prints what was done to each file; only obvious secrets are removed, so read the cleaned files in that folder before the report is sent. A file may be 1 MB as you attach it and 4 MB once cleaned. `feedback --attach` takes the same files. A picture has its hidden details removed; every file, picture or text, is saved in a folder beside the report (its name ending `.attachments`, kept after the report is sent until you delete the folder; on Linux and macOS only you can read it, on Windows it keeps the rights of the `bug-reports` folder it is in and localm changes none), and is uploaded to the bug-report server when the report is sent and linked in the issue. A report that lists a file which is not saved with it is not sent, and when a report with files cannot be saved, nothing is sent. `issues` is read-only and needs the bug-report proxy to be configured; `issues NUMBER` shows any issue of the tracker and says when this install did not file it.

`feedback` saves your text (`-m`, or asked for in a terminal) with the localm version and nothing else, and offers to send it the way `bug-report` does, with the same `--send` and `--send-anyway`. With `--suggestion` it is sent as a suggestion.

Updates are signed: localm verifies an Ed25519 signature from its release key
before applying anything, and refuses a build that is not newer. The keys are
pinned in its own source and can be replaced by a signed update.
See [security.md](security.md) for the update trust model. The GUI Models page
has an "Update now" button for the same flow. While an update started there runs, a small
window shows its progress and, when another program holds a file of localm or a process
does not end, asks you to close it with Try again and Cancel; a question nobody answers
within 30 minutes counts as Cancel. It closes itself at the end. Where no window can be
shown (no desktop), the update goes on without it.

`--to VERSION` installs the release you name, including an older one. It says when
that is a downgrade and asks first; before a downgrade it copies your settings, model
registry, coder sessions, memory and plugins to `updates/data-before-<version>-<date>-<time>-<8 hex>/`
in the data directory (a folder only your user account can read; on a drive without
permissions, such as FAT or exFAT, it says so and the copy is as readable as the data
directory), and `localm update --rollback` returns to the version you had.
That copy is not restored automatically; to restore it, stop localm and copy its files
back into the data directory.
The build must be the version you named. When its signature does not verify (for
example a release from before 0.3.0, signed with a retired key), localm says why and
installs it only if you confirm; with `-y`, add `--allow-unverified`. A version you go
back to this way can still update to newer releases. A release that ships no update
program of its own (0.3.4b4 and earlier) is installed by the update program of the
version you have: its files and Python packages during the update. From 0.3.2 on, that
release brings its native runtime and components to what it pins when it starts; 0.3.1
and earlier leave them as they are, and the update says so: run `localm setup-llama
--force` after it for the llama.cpp runtime, and that release's setup for the rest.
Settings > System > Updates > Choose a
version does the same in the GUI.

An update and `--rollback` move every part of the install together: the code, the
packages in its environment (localm's own install record included), the native
runtime and the components. When a step fails, every part is put back to the version
you had. `localm doctor` and Settings > System > Updates list any part that differs from the
installed version (for example after an older version's own rollback), and
`localm update --repair` or Settings > System > Updates > Repair brings each one to it.

`localm integrity` compares localm's files with the list of the installed release (the list every signed release carries). It reads a file in full only when its size or time changed since the last check (`--full` reads every file), names each file that differs or is missing, and exits 1 while one does. `--keep` records those files (or the PATHS you name) as yours: they are listed apart and no longer reported, until a release changes them. `--repair` downloads the signed build of the installed version, checks its signature, and writes exactly those files from it, with the execute permission the build gives them. The native runtime is compared with the list written when it was installed, by size and time (in full with `--full`). When files of it differ, `--repair` without PATHS (and Settings > System > Updates > Integrity > Repair) installs it again with setup-llama, the installed backend and build, as an update does, and compares it in full again; the runtime that was there stays in place when that fails. It says why and what to run instead when it cannot: network access is off, the runtime is a build you installed yourself (`--from`/`--url`) or does not record its backend, an update is in progress, or a program (a localm with a model loaded, for one) uses it. A server checks at every start, in the background shortly after it is up, unless Settings > System > Updates > Check integrity at startup is off; then nothing is read at startup. Show a notice when files differ decides whether a difference is announced. A bug report says how many files differ, never which.

When a start cannot load localm's list of running processes (`localm/procs.py`), it does not stop. Every start, by any launcher, command, MCP client or script, writes back the damaged file the error names and `localm/procs.py` from the signed build of the installed version, as `--repair` does, and when the error is a Python package that is not installed it runs the repair of Settings > System > Updates > Installed parts; then it records the process and says in one line on the console (stderr) what it repaired. Each network wait of that repair lasts at most 15 seconds. When it cannot repair it (a git clone, no update server set, network access off, a download or signature failure, an update in progress), the start goes on without the list, a warning on the console and in the debug log names the error, the reason and what repairs it (`localm integrity --repair <file>`, or `localm update --repair` and Installed parts > Repair for a missing package), and a command that needs the list stops with that error until it is repaired. Both repair commands run without it.

`rollback.bat` / `rollback.sh` and the automatic rollback after a failed health check
have to work when localm itself cannot start, so they put back the code, the packages
and the native runtime only. They say when an update also replaced ComfyUI or the uv
inside localm; those return to that version's pins the next time localm starts with an
internet connection.

When an older localm (0.3.2 to 0.3.4b4) installed this version with its own updater, the
first start afterwards checks the update: every file is the one the release states, the
packages are this version's, and this version starts and answers. While the older
version's update watchdog runs, that watchdog checks the last part, and the update is
complete once it has ended. When the checks pass, the backup the older updater kept is
deleted once that watchdog has ended, if it is provably this install's backup from that
update, and `rollback.bat` / `rollback.sh` no longer put it back. localm 0.3.2 keeps no
such proof, so its backup stays: Settings > System > Updates shows it with its size and a
Remove button, and `localm update --remove-old-backup` removes it, once no update or
watchdog of this install runs (it asks first; `-y` skips the question). When the checks fail,
the previous version is put back from that backup, and localm says why on the console
(stderr) and, for a day, in the previous version's Settings > System > Updates (localm
0.3.3 to 0.3.4b4 list it under the last runtime and component updates); then the previous
version starts by itself with the same command and arguments, in the same console, once it
answers its version (when it does not, localm says so and how to repair it). While the
older version's update watchdog judges a server, that watchdog puts the previous version
back: one of localm 0.3.4b3 or b4 then starts it itself, and after one of an earlier
version localm waits for it to end and starts the same command again. Another command
that starts in that time (not `localm gui` or `localm serve`) says to run it again once
the watchdog has put the previous version back, since its console is back at the prompt
by then. A put-back that
could not run is tried again at the next start. A backup that is not provably this
install's is left alone, `rollback.bat` / `rollback.sh` do not put it back either, and
localm says how to repair the install instead, on the console and in Settings > System >
Updates. `localm mcp` does not run the checks; the next other start does.

When an update was interrupted in a way that left files of two versions, the next start of
localm, by any launcher, command, MCP client or script, first puts the previous version
back (or ends an update that was done) and says so; a start while an update runs waits for
it. When a program holds a file it names that program: at a terminal it asks whether to try
again, otherwise localm does not start. `rollback.bat` / `rollback.sh` and setup do the same
without starting localm. When the update cannot be undone (one of its old files is lost,
its record is damaged), localm does not start on a mix: run setup in that folder. When the
files there are not those of one release, setup says so too; then unzip a localm release
over the folder and run setup (chats, settings and models stay). Setup makes a new Python
environment, and localm starts again once that is done. `setup --uninstall` always works. A
release unzipped over an update that was interrupted is not undone: it is the install.

`localm bug-report` needs a working localm. When localm will not start at all (a
failed install, a broken venv, setup itself failing), use the standalone reporter
instead: double-click `report-issue.bat` (Windows) or run `bash report-issue.sh`
(Linux/macOS) from the clone. It shows you exactly what will be sent, files an
account-less GitHub issue via the same proxy (no GitHub login), and works with no
Python or a broken install. The `setup.bat` / `setup.sh` failure paths and the
launcher's "Report a problem" button both open it for you. This standalone
reporter needs a git clone of the repo; if you installed via `pip install localm`
and it will not start at all, there is no bundled recovery script - file an
[Issue](https://github.com/Matlan1/localm/issues) directly instead.

Updates are always user-initiated: localm never updates itself in the background.
