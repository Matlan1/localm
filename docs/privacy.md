# Privacy

What LocaLM saves on your disk, what leaves your computer, and how to change both.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

- [The short answer](#the-short-answer)
- [Session modes](#1-session-modes): what is saved about your chats and coding sessions
- [What privacy mode does not cover](#what-privacy-mode-does-not-cover)
- [Diagnostics](#2-diagnostics): logs and crash traces
- [Bug reports](#3-bug-reports-and-feedback)
- [Update checks](#4-update-checks-network-policy-not-a-persistence-mode)
- [Delete what is saved](#delete-what-is-saved)

## The short answer

Models run on your computer. This is what LocaLM saves if you change nothing:

| What | Saved? |
|---|---|
| Chats | No. A chat exists only in the open page and is gone when you reload it. |
| Requests from other programs to the API | No |
| Sessions of the coding agent | **Yes**, so that you can continue them |
| Images, music and video you generate | Until LocaLM stops. Save the ones you want to keep. |
| Scheduled jobs, Knowledge, uploads, saved prompts | Yes, always |

To keep your chats, set **Settings > Privacy & data > What is kept** to **Keep a log** or **Keep everything**. To keep
nothing from the coding agent either, set **Saved from the coder** to **Keep nothing**.

### What leaves your computer

| What is sent | When | To whom |
|---|---|---|
| Search words, addresses of pages | A web search or page read. In chats and coding sessions you are asked first by default. | The [search services](#web-search) and the sites |
| Your prompts, code and tool output | You choose an online model, or a model server or reviewer on another machine, for the coding agent | That company or server |
| Your prompt and input files | You set up a ComfyUI on another machine | That machine |
| Model names and search words, and your token for that site if there is one. For downloads from Hugging Face this can be a login you made there with another program, such as `hf auth login`. | You look for a model or download one. If the vision file of a downloaded model is missing, LocaLM fetches it without asking. | Hugging Face, CivitAI, or the address you gave |
| Your LocaLM version | [Update checks](#4-update-checks-network-policy-not-a-persistence-mode), while the page is open | LocaLM's update server |
| The report you wrote and reviewed | You [send a bug report or feedback](#3-bug-reports-and-feedback) | LocaLM's bug-report server. It becomes a public GitHub issue. |
| The numbers of reports you sent | You press **Refresh** in **Settings > System > Sent reports**, or run `localm issues` | LocaLM's bug-report server |
| Plain downloads | LocaLM fetches a part it needs, such as the llama.cpp build. On Windows, setup asks before it downloads Microsoft's Visual C++ installer. | Mostly GitHub, PyPI, Hugging Face, and the servers of PyTorch, AMD and Microsoft |

Each server also sees your IP address and the time.

Hugging Face's download library can send Hugging Face a report after a large transfer: your system, the size and the outcome,
not the name of the model. LocaLM switches these reports off. To send them, set `HF_HUB_DISABLE_TELEMETRY=0` yourself.

Session modes control your disk. They do not make requests invisible to your network or to the server that is asked. To stay
offline, set **Settings > Server & network > Network access** to **Off**. [Internet access](network.md) explains what off still allows.

## 1. Session modes

The mode decides what LocaLM writes on its own. Folders are inside the [data folder](data.md).

| Mode | What is saved |
|---|---|
| **Keep nothing** (`privacy`) | Nothing from your conversations: no chat history, no log, no transcript, no new [memory](memory.md). See the [exceptions](#what-privacy-mode-does-not-cover). |
| **Keep a log** (`log`) | Chats in `chats/`. A log in `sessions/` with one line per message, reply and tool step; a message or a reply is cut at 2,000 characters, a text of a tool step at 200, and the log says how long such a text was. Generated images, music and video, each with a `.json` file that holds the prompt. |
| **Keep everything** (`full`) | The same as `log`, plus a readable Markdown transcript of each session. |

A reply in a chat on the page that breaks off, for example when you press Stop, is in the log and the transcript as far as it came,
marked `stopped`. The log of a coding session holds such a reply without the mark.

The defaults:

- `privacy` for the chat page, `localm run`, the server and its API, generated media, and the MCP server's own tools.
- `full` for the coding agent, wherever it runs: terminal, Coder page, scheduled jobs, and the MCP tool `run_coder_task`.

In privacy mode, the facts already in memory are not used either, unless you turn on **Allow memory recall in privacy mode**.

### Change the mode

In **Settings > Privacy & data**, or in a terminal:

```bash
localm config mode full            # everything, the coding agent included
localm config chat_mode full       # only chats
localm config coder_mode privacy   # only the coding agent
localm gui --mode privacy          # only this start; also for serve, run and coder
```

The launcher has the same choices under **Privacy**. It saves only the boxes you pick.

If several settings name a mode, the first in this list counts:

1. `--mode`, or the environment variable `LOCALM_MODE`
2. `mode` in the project's `.localcoder/config.toml` (coding agent only)
3. `chat_mode` or `coder_mode`
4. `mode`
5. The default

On the Coder page, the choice in the setup form counts for that session instead of `--mode`, and a project whose `mode` keeps less
counts over both.

The coding agent stays in `full` until you set one of the first four. If LocaLM cannot read its settings, it uses `privacy`.

A change does not move anything:

- Chats and logs saved earlier stay on disk when you switch to `privacy`. The sidebar says how many saved chats there are.
- Chats held under `privacy` are not saved when you switch to `log` or `full`. They stay in that page, and messages you add to them
  are still handled in privacy mode. With a [limited key](#which-mode-applies-to-a-request), the server records them by `mode`.
- When the page reloads itself after LocaLM restarted into another version, it first hands what only that tab holds (chats held under
  `privacy` and typed text) to the restarted server, which keeps it in memory only, never on disk, until the reloaded page has it back, at
  most five minutes.
- A coding session keeps the mode it started with.

### What privacy mode does not cover

Privacy mode stops what LocaLM would save on its own. Things you ask it to keep are saved in every mode:

| What | Where |
|---|---|
| Scheduled jobs, and each run with its prompt and full reply | `jobs/jobs.json`, `jobs/results/` |
| Documents you index in [Knowledge](rag.md) | `rag/` |
| Prompts you save as a persona | `prompts.json`; for other keys in `chats/_principals/` |
| Files you upload for a model or tool | `uploads/` |
| Files the coding agent creates or changes, pictures included | Your project |
| An unfinished model download: source, options, sizes, and paths of the partial files | `pending-pulls/`, until it finishes or is deleted |
| What you export, `--debug` logs, and bug reports you write | Where you save them, `logs/`, `bug-reports/` |

In privacy mode, a file you attach to a single message is read in memory and not saved. In `log` and `full` mode it is saved with the
chat.

A job the coding agent sets up in a private session is saved only when you turn it on. Its runs keep no session log or transcript.

Warning: privacy mode alone does not mean that nothing is left on the disk. A scheduled job, an indexed document or an upload stays
until you [delete it](#delete-what-is-saved).

### Files LocaLM keeps for itself

LocaLM needs these files in every mode. It writes no prompt, reply or generated content into them. They can show that LocaLM ran,
when, and with which models.

| File or folder | Contents |
|---|---|
| `config.json`, `registry.json`, `auth.*`, `sessions.json`, `model_source_credentials.json`, `tls/` | Settings, model list, keys, browser sign-ins, certificates. While **Model at start** is "The last one loaded", the settings hold the name of that model; choosing something else removes it. |
| `model_meta.json`, `runtime_breakdowns.json`, `vram_margins.json` | Size and memory needs of models you loaded. Deleting `vram_margins.json` resets the learned video memory margins. |
| `activity/` | Work that is running, such as a download, and the id of the key that started it. In privacy mode the entry goes when the work ends, unless **Keep diagnostics** is on. |
| `run/` | The running server, locks, during a restart the name of the loaded model, and the address and job id of a running [private ComfyUI job](#when-comfyui-makes-the-media) |
| `cache/` | Downloads, compiled code for your graphics card, converted music models |
| `coder-hook-trust.json`, `coder-job-choices.json`, `coder-schedule-choices.json`, `coder-test-choices.json` | Which projects you trust, your answers about background jobs and about jobs the coding agent schedules, and which tests run in a project, with the folders they are for |
| `launcher.json` | Your last choices in the launcher window, with the model and the project folder for the coding agent |
| `gallery_index/` | Which key made each kept image, song or video |
| `comfy-launched-*.json`, `comfy-launch-*.log` | For a ComfyUI that LocaLM started: its address, process and command line, and, outside privacy mode, everything it prints |
| `app-window/` | The [app window's](native-app.md) sign-in, page storage and web cache |
| `updates/`; `.localm-update/` in the LocaLM folder | State of an update or repair. Error messages in it can name folders on your computer. After an update that failed while installing packages, it holds what the package installer printed. |
| `.localm-run/` and the runtime folder in the LocaLM folder | Which LocaLM processes run, and which graphics cards you have |
| `.localm-setup-failure.log` in the LocaLM folder | The output of a setup step that failed, which can name folders on your computer. `report-issue` puts it in its report. A setup in which every step worked at the first try deletes it. |
| `found-scan.json` | While a model found in a folder is being checked, its path and the process that checks it |
| `models-folder.json` | Whether the models folder is shared, your answer for deleting its files, the models you took off the list, notes on LocaLM's own model files, and the paths this data folder has had, so that its files stay yours alone in [Knowledge](rag.md) after a move. Such a path can hold your user name. |
| `envs/` | A plugin's own Python packages, and tokenizer files built for ExLlama models |

LocaLM does not control what ComfyUI and its custom nodes print, so `comfy-launch-*.log` can contain parts of a prompt. In privacy
mode LocaLM therefore keeps no such file, unless **Keep diagnostics** is on: the output goes to a file without a name, and the system
frees it when ComfyUI and LocaLM have ended.

When LocaLM next starts ComfyUI or sends it a picture, song or video in privacy mode, it deletes the files from earlier starts. Outside
privacy mode the next start of that ComfyUI overwrites the file.

The browser plugin uses a temporary browser profile in the system's temp folder. LocaLM deletes it when the browser closes. After a
crash, a folder named `localm-browser-*` can stay there.

On a drive that Linux opens through a helper program such as `exfat-fuse`, the file with ComfyUI's output keeps a hidden name
(`.fuse_hidden...`) in privacy mode until ComfyUI and LocaLM have ended.

### What the coding agent keeps

Outside privacy mode:

| What | Where |
|---|---|
| Log of the session. An answer you typed to a question of the agent stands in it as you typed it, also a password. | `sessions/` |
| The session itself, to continue it. It includes what the Coder page showed: your messages, the replies, and each step with its output and the lines of files it changed. With an online model, this includes what was sent and received. | `checkpoints/`, the last 5 finished ones per project |
| Lessons from earlier sessions, if **Coder learns from earlier sessions** is on. Until a lesson is made, the task, changes and errors it is made from. | `coder/episodes/`, `coder/pending_lessons/` |
| A map of the project's files | `checkpoints/` |
| The list of projects you worked in. **Remember projects you have coded in** turns it off. | `coder-projects.json` |
| Finished lines of a file whose writing was cut off | `coder/kept/`, until the file is written. Leftovers older than 7 days are deleted the next time a write is cut off. You can delete the folder yourself. |
| What you typed in the terminal session | `.localcoder/repl_history` in the project |
| Transcript, in `full` only | `.localcoder/sessions/` in the project |

In privacy mode none of these are written, and:

- The agent uses a model on another computer only if you typed `--online`, `--anthropic` or `--url`. A warning names the server. An
  address from a setting or from `LOCALCODER_URL` is refused.
- On exit, the commands that start the agent are removed from the history of PowerShell on Windows, bash and zsh: `localcoder`,
  `localm coder` and `python -m localm coder`, also with a path, an ending such as `.bat` or `.sh`, and with `sudo` or `NAME=value` in
  front. A file that cannot be cleaned is reported. An open bash or zsh writes its list when it closes. This session's command then
  goes with the next privacy session.
- This also holds for a command that ends early, such as one refused for its options, `localm coder doctor`, `--episodes` or `--help`.
  `localm coder jobs` stays there until the next private session.
- When a task you typed on the command line may still stand in one of these files, LocaLM names the file. Examples are an alias, and
  a task of several lines from an earlier session: bash without `HISTTIMEFORMAT` does not mark where such a command ends. It also looks into the history of fish, and of PowerShell on Linux and macOS, but changes nothing there. Remove it yourself.
- What you type is also kept out of Python's own input history. `localm run` does the same.

LocaLM cannot remove what the operating system records about started programs.

In every mode, LocaLM ends programs that the agent's [MCP servers](mcp.md#give-the-coding-agent-more-tools) and
[commands](coder.md#background-jobs) left running. To find them, it reads the environment variable `STARTED_BY_LOCALM` of your
programs that started after those servers and commands.
Nothing it reads is kept.

### Which mode applies to a request

- The chat page and `localm run` save chats by the chat mode. A coding session saves by its own mode.
- The server also keeps its own log. For chat and the coding agent it uses the more private of `mode` and their own mode. With
  `chat_mode = privacy`, chats stay out of it even if `mode` is `full`.
- Requests from other programs follow `mode`.
- `--mode` and `LOCALM_MODE` stand for all three: `mode`, `chat_mode` and `coder_mode`.
- What LocaLM remembers about you follows the chat mode. [Memory](memory.md#privacy) has the details.
- The chat and coder modes count only for you, the owner. With a [limited key](security.md) the server logs everything by `mode`, the
  chat page included.

### What your browser keeps

In `log` and `full` mode the browser stores a copy of recent chats, and what you typed or attached but did not send.

- The copy belongs to one LocaLM install and one key. Another key does not see it.
- Signing out, or signing in with another key, removes the old copy. If the server stops accepting your key, the page drops what it
  holds. What the browser stored before stays until the next sign-in.
- When you delete a chat, its id goes into `chats/deleted-ids.txt`, so that another browser does not save it again. The id contains
  the start time, and no title or text. The newest 5,000 to 10,000 ids are kept.

In privacy mode the browser stores no chats, and the page empties what an earlier mode left. If the browser refuses that, the page
says so and tries again.

The page asks the server for the mode before it stores anything. If there is no answer within 4 seconds, the last known mode counts.

Files you share from a phone wait on the server until the page has taken them: in `share_inbox/`, or in memory in privacy mode. Files
that were not taken expire after 15 minutes. They are deleted at the next share or the next start.

### Generated images, music and video

In privacy mode a result is not kept unless you save it.

- It is stored in `run/private-media/`, readable by your user account only. No prompt file or other record is written,
  and the browser is told not to store it.
- Until LocaLM stops you can view, download, move, rename and reuse it. **Remove all now** deletes these results at once.
- If you use several keys, only the key that made a result and the owner can see it.
- When LocaLM stops, it cancels private generations and deletes the folder. After a crash, the next start deletes it.
- A file that another program has open is tried again at the next start.

Warning: the files are deleted, not overwritten. Recovery tools may find them on the disk.

To keep a result, download it, move it into a History folder, or name a file with `-o`. Without `-o`, `localm image`, `music` and
`video` ask whether to save. If nobody can answer, they stop before generating. In privacy mode `POST /v1/images/generations` returns
the image and keeps none, also with **Keep in privacy mode** on.

To keep all generated media in privacy mode, tick **Keep in privacy mode** in **Settings > Privacy & data**, or run:

```bash
localm config privacy_keep media
localm config privacy_keep ""      # off again
```

Only the owner can change this. The prompt is still not saved beside the file.

If you switch the mode:

- Media you made earlier is not touched.
- On the page and through the API, the mode counts at the moment the result is written. Commands, the MCP tool and the coding agent
  decide when the generation starts.
- Media made from a chat follows the chat mode. With `chat_mode` on `log` or `full` and `mode` on `privacy`, it is kept without its
  prompt.

### When ComfyUI makes the media

For a private job, LocaLM also removes the output, preview and input files and the history entry from ComfyUI. It does this after a
failure or a cancel too. It deletes only files that ComfyUI lists for that job and whose content matches.

This can fail or be incomplete:

- If an output file cannot be removed, the job fails with "Output withheld" and the reason. Anything else that stays is named in the
  job's output.
- LocaLM waits at most 12 seconds when it stops. What ComfyUI writes later stays in its folders.
- After a crash of LocaLM, the job, its files and its history entry can stay in ComfyUI until you clear them. The same can happen when
  LocaLM stops before ComfyUI has ended the job. The page tells you at the next start. The terminal commands do not.
- Logs of ComfyUI, and files that a custom node saves without listing them, are outside LocaLM's control.
- With **Keep in privacy mode** on, only the output file and history entry of a finished job are removed.

### When another LocaLM answers

A chat can be answered by another LocaLM on this computer that already has the model loaded, if you accept that.

- Unless you record in `full` mode, the other LocaLM must first confirm that it records no more than yours. Otherwise nothing is sent,
  and a message says why.
- If you reach it with a key other than its owner key, it records in its own mode. A change of that mode during a running request is
  not noticed.
- `localm coder` can use a model that another server of the same data folder has loaded. That server records the session at most in
  the session's own mode.

## 2. Diagnostics

Diagnostics are technical logs that help to find the cause of a crash or freeze.

| What | Privacy mode | `log` and `full` |
|---|---|---|
| Freeze trace, `logs/hang_*.log` | Only with **Keep diagnostics** | Yes |
| Crash trace and the server's last activity (at most 128 KB), in `run/`. The activity file is deleted at a normal stop. | Only with **Keep diagnostics** | Yes |
| Recent activity before a restart, `logs/pre_restart.log` | Only with **Keep diagnostics** | Yes |
| A bug report saved after an unexpected error, `bug-reports/` | Only with **Keep diagnostics**. Otherwise a terminal command asks (default: no), and a server saves nothing. | Yes |
| Debug log, `logs/localm_*.log` | Only with `--debug` or **Keep diagnostics** | The same |
| Management log | No | Yes |

Saving a report does not send it. See [bug reports](#3-bug-reports-and-feedback).

If you switch to privacy mode while the server runs, the file with the last activity is deleted. A model that is already loaded
keeps the crash trace it started with. A private request on a server in `log` or `full` mode leaves no diagnostics of its own
unless **Keep diagnostics** is on.

The freeze trace stops as soon as you switch to privacy mode, and what is already in the file stays. After you switch back it is
written again if the server started in `log` or `full` mode, else from the next start. With `LOCALM_HANG_WATCHDOG=1` it is written
in every mode.

### Keep diagnostics in privacy mode

In privacy mode, a crash leaves nothing that a bug report could contain. To change that, turn on **Settings > Privacy & data > Keep
diagnostics for bug reports**. It is off by default. For one start only:

```bash
localm gui --keep-diagnostics
```

For `serve` and `run`, set the environment variable `LOCALM_KEEP_DIAGNOSTICS=1`. `localm run --no-server` writes a debug log only with
`--debug`. The debug log changes at the next server start, the crash trace when a model is loaded the next time. The freeze trace
starts at the next server start and stops at once; what LocaLM writes into its file when it finds itself frozen follows a change at
once. The rest changes at once.

### What is in these files

- Places in the program code where each thread was. The values it worked with are not included.
- Names of models, runtimes, and the kind and progress of running jobs.
- Requests as method and path, such as `POST /v1/chat/completions`, without query string and body.
- Memory use of the computer and the graphics card, and whether the desktop responded.
- After a crash on Windows, the module and offset from the Windows event log. On Linux, up to 40 calls from the system's crash
  record, without command line, user name or computer name.

A small helper process reads where the server's threads are while it is frozen. It sends nothing and ends with the server. LocaLM
writes no memory dumps.

To control only the freeze trace, set `LOCALM_HANG_WATCHDOG` to `0` (off) or `1` (on in every mode, with more detail).

### Chat text in the debug log

In privacy mode, your messages and the model's replies are not written to the debug log, even with `--debug` or **Keep diagnostics**.

- It is enough that one of chat, server or coding agent is in privacy mode. If LocaLM cannot tell the mode, it leaves the text out.
- This also holds for a private session of the owner on a server that runs in `log` or `full` mode. While that request is answered,
  the text of all other chats is left out too.
- If chat, server and coding agent are all in `log` or `full`, the debug log contains your prompts and the replies.

An error message can name a file you attached or a site that was contacted. The browser plugin logs only the host name of a page. The
full address follows only in a debug log outside privacy mode.

Errors shown on the page also go to the server's log, without home folders, keys, email addresses and machine names. **Recent errors**
in Settings is kept in the browser's storage in `log` and `full` mode, and only until you reload in privacy mode.

### The management log

In `log` and `full` mode, `logs/management.jsonl` records changes to API keys, settings, plugins and the version, and refused
sign-ins. A line has the time and, depending on the event, the id of a key, the names of changed settings, or a plugin's name and
version. It has no key, no setting's value and no chat text.

For a refused sign-in, the log shows only whether it came from this computer. The file holds up to 1 MB, and
one older file is kept. If it cannot be written, a warning goes to the server's log.

### Diagnostic addresses

- `GET /metrics` gives counts and timings for monitoring. It is off by default and contains no prompt, reply, model name or path. See the
  [HTTP API](server-api.md).
- `GET /debug/stacks` shows where the server's threads are. It answers only on a server that listens on this computer alone. It needs
  the owner key or a key with full file access. If no key is set, it needs the page's own token. Folder paths are shortened.

## 3. Bug reports and feedback

You can report a problem in three ways:

- **Settings > System > Report a bug**
- `localm bug-report` in a terminal
- `report-issue.bat` or `./report-issue.sh` in the LocaLM folder, if LocaLM does not start. A pip install does not have them; open an
  [issue](https://github.com/Matlan1/localm/issues) instead.

A report you send becomes a **public GitHub issue**. What is removed from it is the same in every session mode.

### When it is sent

- **On the page:** you see the whole report and can change or empty each part. Nothing is sent before you press **Send this report**.
- **`localm bug-report`:** saves the report, prints its path so that you can edit it, and asks. `--send` and `--send-anyway` send at once without asking.
- **`report-issue`:** shows the report and asks. Only `y` sends it; with Enter it stays on your computer. `--yes` and `--send-anyway`
  send without asking. Without a terminal and without one of them, nothing is sent. On a new install without saved settings, `--yes`
  still asks, and without a terminal it sends nothing. On Linux and macOS without Python it asks unless
  you give `--send-anyway`, and it needs `perl` to clean the report.

If Network access is off, nothing is sent unless you choose to send this one report anyway: **Send anyway** on the page (owner only),
the question in the terminal (default: no), or `--send-anyway`. The setting stays off. If `report-issue` cannot read the setting, it
asks first, and the default is no.

### What it contains

- What you wrote. These fields are only cleaned of the personal data listed below.
- Your system, graphics card, LocaLM version, versions of important packages, and the runtime libraries.
- The name of the loaded model, the session mode and the enabled plugins.
- The folder of LocaLM and the data folder.
- A fixed list of settings, such as port, context size and network access. It includes some you typed yourself, such as the ComfyUI
  address and start command, and your search server. Your API key is never included.
- Recent activity, error details, and freeze lists.
- The debug log, if there is one, up to 4 million characters.
- If the last update failed while installing packages, what the package installer (uv) printed. It is left out where the debug
  log is.

The issue text holds up to 60,000 characters. The rest, the freeze lists and the log go with it as public files. If the server cannot
take or store files, the whole report goes into the issue when it fits and you attached no files. Otherwise nothing is sent.

### What is removed

| Removed | Not removed |
|---|---|
| Your home folder and the account name in it, such as `C:\Users\NAME` | The same name elsewhere, for example in `D:\NAME\localm` |
| Passwords and tokens in addresses, in the lines `Authorization`, `X-Api-Key`, `Auth-Token`, `password:`, `Cookie:`, `X-Subscription-Token` and `Ocp-Apim-Subscription-Key`, after `--api-key`, and in settings written as `name=value` or JSON; bearer tokens; `sk-` keys; your saved OpenAI, Anthropic and search keys | A secret in a plain sentence; a saved key shorter than 8 characters |
| Email addresses | The maintainer's address |
| Machine names in network paths, in `.local`, `.lan` and similar names, and this computer's name | A computer name made of letters only, such as `server`, where it stands in a sentence |
| Chat text in the log | In a log from an older version, chat text is recognised by its wording only |
| In log and error lines, words you typed and text a model wrote. They become `<typed text>`. | Names of models, files, LoRAs and voices; words LocaLM uses itself; words that were in the log before you typed them |

`report-issue` does not replace typed words. It leaves out the log lines with chat text, or the whole log if it cannot tell them apart.

Read a report before you send it. LocaLM recognises patterns, not every secret.

### Files you attach

You can attach up to 5 files, 8 MB together: PNG, JPEG, GIF or WebP pictures up to 5 MB, and text, JSON, YAML, log, Markdown or CSV
files up to 1 MB. They become public with the issue.

Text files are cleaned of everything in the table above, and of:

- private key blocks;
- values whose name says that they are secret, such as `password`, `token`, `api_key`, `cookie` or `DB_PASSWORD`, including
  command-line options and address parameters;
- tokens with a known form: JWT, GitHub, GitLab, AWS key ids, Slack, Discord, Google, Stripe, Hugging Face, npm and DigitalOcean.

Warning: any other secret is not recognised, so read each file before you send it.

Pictures lose their hidden details, such as location and camera. What they show stays: use **Black out parts** on the page to cover
anything private. A file that cannot be cleaned is refused.

Where the files go:

- On your computer they are kept beside the saved report, in a folder whose name ends in `.attachments`. It stays after sending; delete
  it yourself. On Linux and macOS only you can read it. On Windows it has the rights of the folder it is in.
- On the server they are deleted 7 days after the issue closes. Copies can stay longer in browsers, in
  GitHub's image cache, and for up to a day in the server's own cache.
- They are not part of an email. If you send a report by email, attach them yourself.

When you add a file, LocaLM asks the bug-report server whether it takes that kind of file. This request contains nothing from the
report. It is not made if Network access is off.

### Feedback and suggestions

Use **Feedback** or **Suggestion** in **Settings > System**, or `localm feedback`. This sends only your text, the LocaLM version, the
kind of message and the files you attach. No log, model name or setting is included. Cleaning, review and Network access work as for a
bug report, and the text becomes a public issue too.

LocaLM remembers the numbers and titles of the last 100 reports you sent in `bug-reports/filed-issues.json`, in privacy mode only
until it stops.
**Refresh** in **Settings > System > Sent reports** and `localm issues` ask the bug-report server for the state of each one. If Network
access is off, they do not ask.

## 4. Update checks (network policy, not a persistence mode)

LocaLM asks its update server whether there is a newer version:

- at most every 6 hours per browser, while the page is open. A browser that blocks storage checks at every load.
- when you press **Check for updates**, or run `localm update`.

A server without an open page does not check.

The request contains your LocaLM version, the program name, and whether you want prereleases. It also carries a token, which is the
same for everyone unless you set your own. It contains no chat text, no settings and no id of your install. The server sees your IP
address and the time.

The check runs without asking when **Network access** is on **Ask first** or **Allow**. When it is off, the check is blocked and says so. Two
settings, both off by default, make exceptions:

- **Check for updates even when network access is off**, in **Settings > System > Updates**, allows only the update check and download.
- `net_allow_model_downloads`, for the owner only, allows [downloads you start yourself](network.md), not update checks.

The list of allowed and blocked sites does not apply to update checks.

To turn the checks off for good, clear the server's address. This also turns off sending bug reports and feedback:

```bash
localm config update_url ""
localm config bugreport_upload_url ""
```

## Web search

A web search sends the search words to other companies, or only to your own search server if you set one. Until you choose the
services, the chat asks before its first search. Scheduled jobs and the HTTP API use only Wikipedia until then.

Some services keep the words. Parallel, Keenable, Exa and You.com may use them to train AI. Tavily may use them to improve its
products. Brave keeps them for up to 90 days. Privacy mode does not change this. [The search services](network.md#the-search-services)
shows how to choose.

## Delete what is saved

LocaLM does not delete session logs, transcripts or job results on its own.

| What | How |
|---|---|
| One chat | **Delete conversation** in the sidebar |
| All chats of your key | **Settings > Privacy & data > My data > Delete all conversations** |
| Session logs and transcripts | Delete the files in `sessions/`. The coding agent's transcripts are in `.localcoder/sessions/` of each project. |
| A coding session | The delete button in its entry on the Coder page. The log in `sessions/` and the transcript in the project stay. |
| Lessons of the coding agent | `localm coder --forget-episodes` in the project folder. This also deletes the unfinished ones in `coder/pending_lessons/`. Only the time of the deletion is kept. |
| Your memory | `localm memory clear`. The memory of other API keys stays, see [Delete everything](memory.md#delete-everything). |
| Images, music, video | **Delete** in the History of their page |
| Images made through [MCP](mcp.md) | Delete the files in `mcp-images/`, and in `gui_images/` those a program put there by a full path |
| A job and its results | `localm job remove JOB` |
| A Knowledge collection | `localm rag rm COLLECTION`. Your own files stay. |
| An uploaded file | **Settings > System > Upload files > Remove** |
| A saved prompt | Press **parameters** in the chat, choose the persona, then **delete** |
| Logs and saved reports | Delete the files in `logs/` and `bug-reports/` |

Deleting chats in privacy mode clears only the browser. To delete chats that an earlier mode saved, switch to `log` or `full` first.
You can also stop LocaLM and delete the `.json` files in `chats/`. The folder `chats/_principals/` holds the chats and saved prompts of
other keys.

To remove everything, see [uninstall](updating.md#uninstall).
