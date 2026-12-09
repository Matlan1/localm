# The localm web GUI

`localm gui` starts an inference server and opens a browser interface. No build step, no Node, no network dependency - the frontend is plain HTML/JS served by the same FastAPI process, with vendored libraries for markdown rendering and syntax highlighting.

Only three tabs are always present, outside the plugin system: **Chat** (the protected plugin #0), **Models**, and **Settings** - plus **Plugins** itself, the page that makes everything else appear. Every other tab - the image, music, and video studios, coder, Knowledge (RAG), Jobs, and so on - is contributed by a plugin and appears only when that plugin is installed and enabled. See [plugins.md](plugins.md) to learn more.

## Getting started

```bash
localm gui              # launch with the first registered model
localm gui mymodel      # launch with a named model
localm gui --no-browser # start the server only, no browser tab or app window
localm gui -p 8650      # explicit port (must be free, else startup errors)
localm gui --pull bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf
```

1. **Launch.** Running `localm gui` starts the server and opens the GUI at http://127.0.0.1:8642 (or your configured port) - in its own app window if you installed that option, otherwise your default browser. See [native-app.md](native-app.md).
2. **Pick a model.** If a chat model is already registered, it loads in the background so the first reply is instant. Otherwise, land on the Models page to download or import one. You can also use `--pull <spec>` to begin downloading a HuggingFace model immediately with progress shown on the Models page.
3. **Type and reply.** Once a model is loaded, click in the composer and start typing. The model replies with streaming text, markdown rendering, and syntax highlighting on code blocks. Use `/` to see available commands and access slash features like `/web` (search and cite sources) and `/generate-image` (requires the image plugin).

**On your phone.** The GUI is a PWA: open your server's address on a phone and tap "Add to Home screen" to use localm as an installable app. See [phone.md](phone.md) for same-Wi-Fi and remote (Tailscale) setup.

**Starting with no models.** On a fresh install, `localm gui` still opens and lands on the Models page so you can pull or import a first model from the browser. The engine starts once you load one.

**Interrupted downloads.** A model download that stopped before it finished (localm was closed, the server stopped or crashed, or a download was paused) is shown on the Models page in an **Interrupted downloads** card, and counted in the Activity indicator, with the model, the address it came from and how much is saved. **Resume** continues it from the saved data with the options it was started with, in the Add a model card's progress display; if the model changed at its source since, you are asked whether to download it again from the start. **Delete** removes its saved data after confirming the size. **Dismiss** hides it and keeps its data; a link on the card shows dismissed downloads again. Partial files left by older versions, which have no record, are listed for deleting. The same list is available at a terminal with `localm pull --list-interrupted` (see [cli.md](cli.md#interrupted-downloads)).

## Chat

Ask questions and have conversations with the model. The model can access documents, search the web, and remember facts across sessions (with the memory plugin - see [memory.md](memory.md)).

**Basic features:**
- Model selector in the sidebar switches between registered models. Switching unloads the old one and loads the new one. When another localm instance on this machine already has the model you pick loaded, localm offers to use that copy instead of loading a second one (asking for that instance's API key only if it has one), naming that instance's project folder when you are the local operator. The Coder page offers the same before it would unload that copy to load its own; "Use it" starts the session in its own project folder with nothing loaded or unloaded, and the Start session button shows the model loading while the server answers. "Load here instead" loads your own copy, Cancel loads nothing, and a refused key is said in the same dialog so you can try again. The model stays selected, also across a reload of the page, for as long as that instance keeps answering.
- Under the model status the sidebar lists the native image, video and music runtimes a finished job left loaded, and whether a job is using each; **Unload media runtimes** stops the ones no job is using.
- When the server restarts on the same port, an open page reconnects by itself. When it has to reload and Settings holds unsaved changes, it asks first in the page: save and reload, discard and reload, or stay.
- A message the selected model cannot handle is answered by an installed model that can: an attached image it cannot read, web access with a model that cannot emit structured tool calls, or a conversation that has outgrown the window it was trained for (instead of being compacted). The reply names the model that answered, with a note saying why. **Pin this chat to** in the parameters drawer keeps a conversation on one model whatever it needs; a pinned chat that sends an image its model cannot read gets the image removed with an explanation.
- Streaming responses with markdown and syntax highlighting. Copy buttons on all messages and code blocks.
- Parameters drawer (click the settings icon) controls temperature and system prompt per conversation, plus web access, memory, and knowledge toggles. A conversation's own system prompt and sampling values are saved with it, so in `log` and `full` mode another browser that opens it gets them too. Top-p, top-k, repeat penalty, max tokens, seed, and a GBNF grammar box sit behind an **Advanced** fold so the drawer leads with what you actually touch; it opens itself if a persona or a restored setting fills one of those fields in.
- Search box (in the sidebar) filters chats by title and message content; hover to pin-to-top or move-to-folder. `/pin` and `/folder <name>` do the same from the composer.
- Branching: regenerating a reply keeps the old one as a variant. Editing a message forks the conversation instead of deleting what followed. A control in the message meta shows which branch you are viewing. Until an edit is sent, a row where it will go keeps the arrows back to the earlier version. Edit and revert put the message's text, pictures and audio clips back in the message box, and ask first when the box holds something you have not sent.
- Each chat has its own message box: what you typed, attached or queued in one chat stays with it when you open another. Outside privacy mode it also survives a reload and a server restart (it is kept in this browser's storage); a queued message then waits until you send something, and one that may have been sent already waits until you say so.
- A reply containing a self-contained HTML or SVG block gets a canvas button that renders it in a sandboxed frame with no network access and no access to the app; an artifact that tries to load another page in the frame is closed, and Re-render shows it again. On by default; Settings > Model can turn it off entirely or restrict it to owner sessions (see Settings below).
- Session persistence follows your session mode: `privacy` (default, memory only, vanishes on reload), `log` (conversations saved to `chats/` and an audit trail to `sessions/` in the data directory, survives reloads and server restarts), `full` (log plus markdown transcript). The page you were on is restored after reload (except in privacy mode). Switching to `log` or `full` while the page is open does not save the conversations held under privacy mode: they stay in that tab only and are shown in italics. Switching to `privacy` does not delete conversations or session records saved before; the sidebar says how many saved chats are still on disk. When two tabs or browsers change the same conversation at the same time, both versions are kept (the second one to save becomes a copy), and a conversation deleted in one does not come back from another.

**Commands:** Type `/` to open the command menu.
- `/web <query>` - search the web and answer with cited sources (requires the web plugin; see network.md).
- `/generate-image <prompt>` - generate an image inline (image plugin required) with the model picked on the Images page; `/generate-video` and `/generate-music` likewise use the Video and Music pages' picks.
- `/remember <fact>` - save a fact to your long-term memory so the model recalls it in later chats (requires the memory plugin).
- `/memory` - view or edit remembered facts in the memory manager.
- `/persona <name>` - apply a saved persona (system prompt + sampling values).
- `/clear` - clear this chat.
- `/compact` - compact old turns to free context.
- `/export` - download the conversation as markdown.
- `/rename <title>` - rename this chat.
- `/new` - start a new chat.
- `/system` - edit the system prompt.

**Documents:** Click the paperclip to attach PDFs, docx, text, and code files alongside images. They are converted to text in memory (nothing written to disk) and shown as a dimmed "Doc" message the model reads before your question.

**Knowledge:** Pick an indexed collection in the parameters drawer and every question is answered against the most relevant excerpts, cited as `[1]` (file + line). Collections are managed on the Knowledge page - see [rag.md](rag.md).

**Web access:** The "Web access" checkbox in the parameters drawer lets the model search and read pages on its own, mid-conversation (bounded rounds; every request and result is shown as a dimmed "Web" message). With no saved choice it follows the network policy: on under `ask` (each request is approved first) and `allow`, off under `off`; with it off, chat is fully offline. Both `/web` and the toggle run through the server's network policy - see [network.md](network.md).

**Remote images in replies:** A reply that links an image (`![alt](https://...)`) cannot load it by default - showing one is off. Turn "Show remote images in replies" on or to "ask" under Settings &rsaquo; Server & network &rsaquo; Outbound access; either way this machine fetches the image server-side, so the remote site sees this machine's address, never your browser. On "ask" (the middle setting), the first image from a given site in a conversation prompts you to allow or refuse it; your answer is remembered for that site in that conversation only, never written to disk. Closing the question with x or Escape is not an answer: nothing loads and nothing is remembered, the next image from that site asks again, and the note in place of the image has an Ask again button.

**Voice:**
- **Input:** The microphone button records from your device and transcribes locally with Whisper (needs `pip install "localm[voice]"`). The Whisper model is fetched exactly once (installing the voice plugin prefetches it), then everything is offline. That one fetch follows the network policy: under `net_mode=allow` it happens automatically on first use; under `ask` the mic is greyed out with the reason and offers a one-time download (needs the same permission that governs the network policy; nothing is written to settings); under `off` it is blocked entirely. Recordings are processed in memory, never written to disk.
- **Output:** The speaker button reads the reply aloud. By default this uses the browser's built-in `speechSynthesis` voices (no setup). Install and enable the tts plugin to upgrade to neural Kokoro voices synthesised entirely in the browser (the ~86 MB model is cached client-side, so no text leaves the machine). Voices are grouped by language and each carries a letter grade (e.g. "Heart (en-us, Female, A)") rating that voice's training data, not a version - explained inline in Settings.
- **Which voice:** Settings &rsaquo; Plugins &rsaquo; Text-to-speech plugin holds the server-side defaults every browser starts from (default voice, speaking speed, voice model, and an Advanced box for compute device and model precision). The **voice model** picker offers the shipped default plus a verified alternate with word-level timestamps, with a "Custom" option that still accepts any other Kokoro-compatible HuggingFace repo id. The Voice picker in the chat parameters drawer is a **this-browser** override: it changes what you hear here without changing the default for anyone else. When your browser has its own pick, the Settings section says so and offers to clear it.

**Memory and personas:**
- `/remember <fact>` saves a durable fact to your memory store (via the memory plugin); the **Memory** checkbox in the drawer recalls the relevant facts into the system prompt each turn, and memory also grows on its own as you chat. Memory needs `log` or `full` mode: in privacy mode (the default) nothing is written and, unless you opt into read-only privacy recall, nothing is recalled. A memory chip on the reply shows what was recalled. See [memory.md](memory.md).
- Personas save the current system prompt and sampling values under a name (drawer → save), then apply them with `/persona <name>` or pick from the drawer select. Stored in `prompts.json` in the data directory.

**Usage and context:** The line under the composer shows total tokens, time to first token, and tokens per second for the last reply. The sidebar also shows the model picker and, in `log` or `full` mode, a note that chat history is saved on this machine.

## Coder

Coder is a plugin: this tab and its routes appear only when the coder plugin is installed and enabled.

Pair with an AI agent on code tasks. Point it at a project directory and give it a goal - the agent reads files, writes code, runs tests, searches, and can call any MCP tools configured for that project.

**Start a session:** Pick a project directory in the setup form, click **Start session**, and describe the task in the composer. The agent gets the same tools as the terminal version: reading and searching the project, writing and patching files, shell and tests, git, web fetch and search, image generation, Knowledge-collection search, background jobs, and sub-agent delegation, plus any MCP server tools, plugin-exported tools, and Agent Skills available in that project. The full list, including which tools ask before running, is in [cli.md](cli.md#built-in-tools). A session opened with a shared, non-owner key is restricted to a read-and-confined-edit subset: no shell, no git writes, no sub-agents, no MCP server, plugin or skill tools, and no writes inside the project's `.localcoder` folder.

**Common workflows:**
- **Build a feature:** "Add a login form to pages/auth.tsx that validates email and password" - the agent writes components, runs tests, and shows you diffs before applying changes.
- **Debug a crash:** "The API returns 500 on POST /users. Debug and fix it" - the agent reads logs, traces code, and proposes a fix.
- **Refactor:** "Replace all lodash imports with es6 equivalents" - the agent reads files, edits them, and runs tests to verify.
- **Add tests:** "Write test coverage for the billing module" - the agent reads code and writes comprehensive tests.

**What you see in the feed:**
- The agent's reasoning streams live.
- Every tool call shows its arguments and result (diffs for file writes). Click to expand; the result line shows the outcome and execution time.
- Destructive actions (file writes, shell commands) pause and show an approval card with a unified diff. Approve, reject, or tick **always allow <tool> this session**. An approval waits until you answer it, however long you are away; stopping or closing the session rejects it. To have unanswered approvals rejected after a while instead, set `localm config coder_confirm_timeout <seconds>` (0, the default, waits). Enable **auto-approve** at session start if you trust the task, or use **dry run** to preview without touching anything.
- You can type while the agent works: a message sent mid-task is queued and shown as *Queued*, injected at the next turn boundary as a steering note ("skip the tests", "add logging").
- Usage line shows tokens, turn number, and how full the model's context window is.

**Session management:**
- Multiple sessions run side by side; the dropdown switches between them. Reload reattaches to running sessions.
- **Files** button lists every file changed, with per-file cumulative diffs (original to current).
- **Undo** reverts the last file write. **Compact** frees context. **Export** offers the feed as markdown, or the last finished task's result as JSON (the same payload `localcoder --output-format json` prints). **Log** shows the JSONL audit trail (with a filter box).
- **Patch** appears for a patch-mode session and downloads the diff it captured. Reading it never consumes it, so you can take it as often as you like.
- **Estimate** (under the composer) plans the task you have typed without running it: one turn, no tools, nothing written, and the plan does not enter the conversation. Same as `localcoder --estimate`.
- **Plan mode** (the switch beside Estimate; the terminal's `/plan`) makes the agent investigate with read-only tools only and present a plan before anything is written. The plan arrives on a card in the feed. **Approve plan** ends plan mode and the agent carries the plan out, with edits asking as they did before. **Approve and auto-run** also lets the rest of that task run its tools without asking (the shell safety gate and always-confirm tools still ask) and runs the project's verification check before the task finishes. **Send back** keeps plan mode on and hands the agent the note you typed in the box on the card (optional). A plan approval is never made automatic by "always allow". The switch follows the agent when it enters or leaves plan mode itself, and a session resumed from a saved conversation keeps it.
- **History** button lists audit logs from earlier log/full-mode sessions (surviving server restarts) and opens them in the log viewer.
- **Stop** halts the agent at the next safe point. **End session** terminates it. Sessions survive a page reload and keep showing their outcome.

**Setup:** The setup form accepts a model (switches the engine), max turns, temperature, a scope glob that confines file tools, custom instructions, and the toggles below. Session persistence follows the coder's mode: `full` (the default when no setting names a mode: audit trail, markdown transcript and a checkpoint that Continue last session resumes), `log` (JSONL audit trail and the checkpoint), `privacy` (nothing saved; choose it here, with Settings > Privacy & data > Coder persistence override, or in the project's `.localcoder/config.toml`).

- **Verification command** is the exit-code oracle: the harness runs it before a turn that changed files may finish and reads its exit code, so the agent cannot declare a success the check disagrees with. Leave it blank to use the project's detected check, set **verification fix attempts** to bound the retries, or tick **skip verification** to run none. This is the same oracle `localcoder --until` uses for a one-shot task.
- **Patch mode** captures every file write as a unified diff instead of applying it; nothing is written to disk and the **patch** button downloads the result.
- **Seed** pins the sampler's RNG, so the same seed with the same model, prompt and settings repeats the same random choices; a GGUF reply can still depend on what the model answered before (see the prompt cache note in [server-api.md](server-api.md#behaviour-notes)). Leave it blank for a fresh random seed each run.
- **Still confirm shell commands** only bites alongside auto-approve, which is what it carves an exception out of: file writes go through unattended while shell commands still stop for you. Same as `localcoder --interactive-confirm`.
- **Native tools API** asks the model server for the OpenAI-compatible `tools` protocol. localm's own server does not implement it and says so when you tick this; it uses grammar-constrained tool calls instead, which give the same guarantee.
- **Lessons** manages the episodic-memory lessons stored for the directory in the form. It has two tabs: **stored** (what the coder currently recalls) and **dropped** (what it has let go of, which can be brought back). Each lesson can be forgotten, each dropped one restored, and the whole set can be **erased** - that last one takes the recoverable copies too and cannot be undone, so it asks first. **Consolidate** asks the model to merge related lessons into one; it is opt-in and manual, every original is archived so a bad merge is reversible, and it tells you how many groups it left alone. Ids are shown because they are what `localcoder --forget-episode` and `--restore-episode` take.

**Continue last session:** after you pick a project directory, the setup form offers **Continue last session** when that project has a saved conversation. It continues a run that finished (your next message goes into the same conversation) as well as one that was interrupted, and the feed says which kind it restored. A project keeps its five most recent finished sessions; one open in the GUI is never removed. Privacy-mode sessions are never saved, so they cannot be continued.

**In-session commands:** Type `/` to open the coder command menu: `/undo`, `/files`, `/model`, `/compact`, `/export`, `/log`, `/stop`, `/end`, `/help`.

**Circuit breaker:** When the agent is stuck in a loop (a tool that fails 4 times in a row, many failed calls in a row, the same reply over and over, or one change to a file that keeps failing while the file stays as it was) it is first told it is looping and how to change course. If the loop goes on after that note, the agent stops with a circuit-breaker message instead of burning turns; the conversation stays intact so you can adjust and continue. A run of actions you rejected stops it at once. Reading a file again that has not changed returns a short note (with its open syntax error, if it has one) instead of the whole file. A tool that plan mode refuses never ran, so it does not count as a failure; when the model asks for the same refused tool 4 times in one run, the agent stops with a message that says so.

## Other pages

Of the pages below, **Models**, **Plugins**, and **Settings** are part of the core shell. The **Images**, **Music**, **Video**, **Knowledge**, **Jobs**, and **Browser** tabs are each contributed by a plugin and appear only when installed and enabled. Coder and Browser share one collapsible "Agent" group in the sidebar, the way the media tabs already do.

**Models:** Search HuggingFace or CivitAI for models - a source picker switches the whole search card between the two (empty query shows most downloaded for HuggingFace; format and type checkboxes narrow it). HuggingFace results show architecture family, parameter count, and a MoE badge, plus a "fits your VRAM" badge (compared against total VRAM; torch is not needed where a driver tool or the system reports the total: an NVIDIA GPU, or any GPU on Windows) - per quantization for a GGUF repo (expand it to see every file), for the whole repo for an HF one. CivitAI results show its own commercial-use, derivatives, and credit permissions instead of an SPDX license string (CivitAI does not use one) and each file's CivitAI safety-scan status; NSFW and legacy-format results are opt-in toggles, off by default, matching the CLI. A **curated shortcuts** dropdown fills in a known-good small model (the list is built in, so it shows with network access off; the download itself still needs network access or the downloads-only allowance); a **sha256** field verifies a single-file pull; a vision-projector (mmproj) picker offers a matching file alongside a GGUF pull; **register in place / copy into library / move into library** controls how a local folder or file is added.

**Browser:** Shows the page live as the coding agent drives it, and lists any address the network policy refused, along with the reason. A "Watch the agent" button appears on a coder session that has a browser page open. Off by default - see [network.md](network.md#the-browser-plugin) for what it can reach and [cli.md](cli.md#built-in-tools) for the tools themselves.

Registered models are tabbed by type - **All, LLMs, Embedding, Diffusion, Encoders, VAEs, LoRAs, Other** (Other catches every type without a tab of its own: vision projectors, speech, upscaler, ControlNet and similar component models, and anything localm could not classify) - each tab showing its count. "show other types here" merges the Other-tab models into All; "group by type" breaks the list into one section per type instead of one flat table. Switch the active engine (the "use" button shows "loading…" for the duration), reload the running model with its saved settings (the **reload** button on its row, which also appears on a loaded model whose adapter change is waiting for a reload and then keeps the active model as it is; a model that is busy answering is not reloaded without asking: declining leaves it loaded, confirming stops the reply and reloads), add aliases or rename outright, inspect file name, source, hash, size and aliases, change a model's recorded type inline, remove a model, or **unload all** loaded models at once. A model whose file went missing shows a "missing" badge and a **relocate** button that points the registry entry at the file's new location, without losing its aliases or hash. Sort by column (Name, Role, Source, Size, Modified - remembered across reloads). Search is lazy - no network request until you ask.

**Images:** Generate with the built-in native backend (see [native-image.md](native-image.md)), or drive your local ComfyUI FLUX pipeline; the default setting, `auto`, uses ComfyUI when one is set up or answering and the native backend otherwise. Prompt, negative prompt and, on the ComfyUI backend, an optional LoRA (picked from what is installed in your ComfyUI) up front; seed, guidance, img2img denoise and the LoRA's separate model and CLIP strengths sit behind an **Advanced** fold. History grid with metadata from sidecar files. On the ComfyUI backend, if ComfyUI is not running the job tells you how to start it, or starts it automatically if `comfy_launch_cmd` is set in the config; when the chat model had to be unloaded to make room, ComfyUI releases its models after generation and the chat model reloads for instant replies (turn off reloading the chat model after generation to keep ComfyUI loaded instead).

**Music:** Generate tracks with the built-in native ACE-Step backend (see [native-music.md](native-music.md)), or with a local ComfyUI ACE-Step workflow (the default, `auto`, picks ComfyUI when one is set up or answering) - style tags and optional lyrics ([verse]/[chorus] markers) up front, track length in seconds, and an **Advanced** fold for seed/steps/CFG. History with inline playback, move-to-folder, and delete. `/generate-music <tags>` in chat generates a default-length instrumental inline. Use `localm music "tags" --lyrics song.txt -d 180` from the terminal.

**Video:** Generate short clips with the built-in native backend, or with a local ComfyUI Wan 2.2 workflow (the default, `auto`, picks ComfyUI when one is set up or answering) - prompt, negative, duration (snapped to the model's frame rule; ~5 s is native), fps and optional start image (image-to-video) up front, with resolution and seed/steps/CFG behind an **Advanced** fold. Same VRAM handover as images. History with inline playback. `/generate-video <prompt>` in chat generates a ~5 s clip inline. Use `localm video "prompt"` from the terminal. Video is the slowest generator - see [docs/video.md](video.md) for model setup and timing expectations.

**Knowledge:** Create document collections, index files or folders with live progress, inspect/remove indexed documents, test-search a collection, and delete collections (index only - originals untouched). Collections show `hybrid` when embeddings are available, `BM25` otherwise. Manage collections from chat too - see [rag.md](rag.md).

**Jobs:** Schedule a chat prompt, a coder task, or a knowledge-collection re-sync to run on a schedule - every N hours, a daily or weekly time, or a custom interval in seconds or 5-field cron expression. Jobs list as a table with their schedule and last-run status; **Run now**, **Enable/Disable**, **Results** (browse past runs), and **Delete** per row. A scheduled coder job runs restricted (no shell) unless the owner key or a key with the `coder:full` scope opted it into full shell access - that opt-in is not in the form; it is `localm job add --allow-shell` or the `allow_shell` field of the jobs API. An in-app scheduler runs due jobs while the GUI or server is up. Manage jobs from the terminal with `localm job` - see [jobs.md](jobs.md).

**Plugins:** Browse the bundled store, install a plugin, then enable or disable it - all at runtime, no server restart. Installing copies the plugin into the installed folder; enabling mounts its routes, static assets, and tab onto the live app (disabling removes them). This page makes every plugin-contributed surface appear or disappear. See [plugins.md](plugins.md) for authoring.

**Settings:** Edit the server config and manage the running server - see [Settings](#settings) below. Light/dark theme toggle lives in the sidebar.

## Settings

Everything here is stored in `config.json` in the data directory; each section saves on its own, and a search box at the top matches a term against every section at once, whichever tab it lives under. Sections are grouped into seven tabs:

- **Model:** engine tuning (context size, GPU layers, timeouts), generation defaults (system prompt, sampling, and the preview-canvas toggles - on, and open to every session, by default; see Chat above), a **Model Library & Sources** card for optional HuggingFace and CivitAI API tokens (raise rate limits, reach gated models - neither required; blank the box and save to leave a stored token alone, use its **Clear** button to remove it; see [cli.md](cli.md#search-and-pull-from-civitai)), model-library import depth, and embeddings (with a "warm up now" button). A **Live tuning** card applies without a restart: GPU layers and context window for the model that is currently loaded, which GPU a model loads onto, splitting a model across two or more GPUs (with an optional relative-weight input per checked GPU, so one card can take a larger share than another), a cap on how many models may stay resident at once, and model names pinned against eviction. Most engine values apply on the next model load: **Save and reload model** beside Save in the Runtime & GPU section saves and then reloads the running model, and **Reload model** in the Live tuning card reloads it with the values that save immediately; both appear only while a model is loaded, and a plain save never reloads. An **Avatars** card sets your display name (shown next to your own messages instead of "You") and a small icon next to each chat turn: your own icon, a default model icon, and per-model overrides - each icon either a short emoji/glyph or a small uploaded image (downscaled and stored as a data URI client-side - it never becomes a URL, so nothing here makes a network request). With nothing set, a reply gets a deterministic monogram derived from the model's name.
- **Server & network:** bind address, port, TLS (a built-in certificate by default, or your own PEM pair; off serves plain HTTP), CORS origins, and the mDNS name your LAN uses to find this server. Binding past loopback without a strong API key is refused and the server stays on 127.0.0.1 - only the CLI's `--insecure` flag overrides that, with no Settings equivalent. Separate cards restart or shut down the server, list every other `localm gui`/`localm serve` running on this machine and stop one, and show the addresses (plus a pairing QR) to open on a phone - see [phone.md](phone.md). The Outbound access card's "Show remote images in replies" controls whether a model-linked image in a chat reply loads (see Chat above).
- **Security:** require an API key, mint a scope-limited key for another device or person (shown as a QR to scan, no typing - a `coder` key is read-and-confined-edit only, `coder (full)` and `admin` are owner-only), and roll, set, or remove the **owner key**, the one credential with full access (rolling it signs no browser out: browsers already signed in stay signed in, other devices need the new key to sign in again, and `localm key recover` on the server machine signs everyone out; removing it asks first, also deletes every named key, signs every browser out and returns the server to open mode; on a server bound past loopback it is refused while it is the last key).
- **Plugins:** per-plugin settings - coder, Knowledge, voice, text-to-speech, and anything a third-party plugin adds via `host.add_settings()`.
- **Media:** shared and per-generator settings for Images/Music/Video - localm's own managed ComfyUI install, or one you already run.
- **Privacy & data:** session persistence mode, memory settings, and a button to delete every stored conversation.
- **System:** appearance (sidebar logo style, an **interface language** picker - English, German, Spanish or French, saved on the server so it follows the instance to every browser that connects, same as `localm config language de` - and a chat background image), a **General** card with the temporary files location, a **Desktop app** card with the window mode (see [native-app.md](native-app.md)), recent errors, reporting a bug, the changelog, exporting logs, and uploading files into the server's `uploads` folder, plus Updates and Diagnostics below.

**Updates** covers everything that changes what is installed: a new localm build and rolling back to the previous one, rebuilding the native launcher (after a Python upgrade, for instance), and the **inference runtime** - install a llama.cpp backend on a machine that has none yet, switch backends, pin an exact release tag, or roll back to the previous build. You always start it. A runtime build that does not load here is removed and the runtime installed before it is put back, its pin included. A step of a localm update that fails puts everything back, and after the restart the server is checked: if it does not come back within a minute and a half, the previous build is restored automatically (Updates can also roll back by hand).

**Diagnostics** runs the same five active self-checks `localm doctor` performs in a terminal - the llama.cpp library, the native ABI, spawning the worker process every model load needs, creating a nested venv, and the HF/transformers backend - in an isolated process so a check cannot crash the running server. About half a minute; nothing is installed or changed. Each check reports its own status pill; the aggregate verdict is scoped to these five checks, not a claim about the whole machine.

## Math rendering

Chat output renders LaTeX math offline via vendored KaTeX: `$inline$`, `$$display$$`, `\(...\)`, and `\[...\]`. Code blocks are excluded so source code with dollar signs is never mangled.

## Debug mode

```bash
localm gui --debug      # also available on serve and run
```

Debug mode writes a timestamped log to `<data dir>/logs/` containing every HTTP request with timing, and captures the native llama.cpp stderr stream (model loading details, KV cache messages, and crash abort reasons). Chat output always has internal model markers stripped - thinking-channel tags like `<|channel|>analysis` and reserved placeholder tokens that some finetunings emit. In debug mode the raw, unscrubbed text is also written to the debug log so model behaviour can be analysed, except in privacy mode, where chat content is never written to disk.

If the server dies mid-generation, the native abort message at the end of that file says why.

## Security notes

- The server binds to 127.0.0.1 by default. CORS is locked to `localhost`/`127.0.0.1` origins, so a genuinely remote website you visit gets no CORS access at all and cannot call your API from browser JS. Another program ALSO running on localhost (a dev server, an npm postinstall page) is treated as trusted for CORS purposes, since it is on the same machine - it can use the OpenAI-compatible inference API (`/v1/chat/completions` and friends stay deliberately cross-origin callable for local apps) and unauthenticated reads (`/v1/models`, `/health`) by design, but it cannot drive any state-changing route or read management/metadata endpoints (keys, config, host stats, the filesystem browser) without a real API key - in open mode, the per-process shell token those need is gated on the SAME same-origin/allowlist check as writes, so a token seen in the page's own HTML cannot be replayed from another origin either.
- The server answers only to its own names: `localhost` and loopback addresses, plus, on a network bind, its IP addresses, host name, mDNS and Tailscale names and certificate names. A request for any other name gets `400`, which stops a web page on a DNS-rebound domain from reaching it. To reach localm through a reverse proxy that forwards its own host name, or through your own DNS name, add that name to `allowed_hosts` in Settings > Server & network and restart. See [security.md](security.md#host-header-check-dns-rebinding).
- If an API key is set, the window `localm gui` opens is signed in automatically; any other browser is asked for the key once. Either way the browser holds only an HttpOnly session cookie, so the key itself is never kept in browser-readable storage (localStorage or JS).
- Binding past loopback (e.g. `-H 0.0.0.0`) without an API key is refused: localm exits rather than expose the unauthenticated coder agent to the network. Set `LOCALM_API_KEY` (8 characters or more) or run `localm key generate` first, or pass `--insecure` to override on a trusted, isolated network. On a network bind, traffic is TLS-encrypted by default (a built-in local-CA certificate). Even so, do not expose the GUI to a network you do not trust: the coder agent can write files and run shell commands on this machine.
- The same network bind, TLS on/off, and owner-key changes are also reachable from the GUI itself, in Settings, for a browser signed in with the owner key or another key with the `admin` scope (or any browser on this computer while no key is set) - no terminal needed. See [Settings](#settings).

## How it fits together

```
browser (static JS)
   |  /v1/chat/completions      streaming chat
   |  /api/models               registry + engine switching
   |  /api/plugins              install / enable / disable; client-asset list
   |  /api/coder/sessions/*     session lifecycle, SSE events, approvals (coder plugin)
   v
localm FastAPI server -- Engine (GGUF/HF) -- your GPU
            |-- PluginManager (mounts each active plugin's routes + static assets)
            L-- coder Agent (per session, in-process thread; coder plugin)
```

The coder agent talks to the model through the server's own OpenAI-compatible endpoint, so chat and agent share one engine and its admission: a GGUF model answers both at once up to its parallel slots, and queues the rest.

The plugin engine ties the rest together. At startup, and again whenever you install, enable, or disable a plugin from the Plugins page, the **PluginManager** mounts each active plugin's API routes (scope-gated) and static assets onto the live FastAPI app, and unmounts them on disable - no server restart. This is how a client-asset plugin like **tts** can add behaviour (its Kokoro voice provider and voice picker) without contributing a tab. See [architecture.md](architecture.md) and [plugins.md](plugins.md) for how plugins load their client-side JS.
