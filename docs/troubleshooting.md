# Troubleshooting

Find what you see below. If you are not sure where to start, let LocaLM check itself:

```bash
localm doctor
```

It tests Python, the llama.cpp build, your graphics card and the installed parts. A line that reports a problem usually names the
command that fixes it. On the page, use **Settings > System > Diagnostics > Run diagnostics**.

If you do not find a setting named here, switch the Settings page to **Advanced** at the top.

If the terminal does not find `localm`, use `.\localm.bat` (Windows) or `./localm.sh` (Linux, macOS) in the LocaLM folder.

- [LocaLM does not start](#localm-does-not-start)
- [The page does not work](#the-page-does-not-work)
- [The graphics card is not used](#the-graphics-card-is-not-used)
- [A model does not load](#a-model-does-not-load)
- [Replies are slow](#replies-are-slow)
- [Replies stop early or are refused](#replies-stop-early-or-are-refused)
- [Downloads fail](#downloads-fail)
- [Keys and refused requests](#keys-and-refused-requests)
- [A phone or another computer cannot connect](#a-phone-or-another-computer-cannot-connect)
- [Plugins and the microphone](#plugins-and-the-microphone)
- [Logs](#logs)
- [Automatic restart](#automatic-restart)
- [Report a problem](#report-a-problem)

## LocaLM does not start

| What you see | What to do |
|---|---|
| `No .venv found in ...` | Setup did not finish. Run it again: `setup.bat`, or `bash setup.sh`. |
| `The .venv exists but its localm CLI entry point is missing` | Run setup again and choose **Install again / repair**. |
| The launcher says it needs Tk | Install the package it names, or start without the launcher: `localm gui`. |
| `Port ... is already in use` | Leave out `-p`, and LocaLM takes the next free port. Or choose another with `-p`. |
| `A localm server is already running for ...` | End it with `localm stop`, or start a second one with `--new`. |
| `Model not found: ...` | Check the name with `localm list`. |
| `Waiting for the data folder ...` | The drive or share with your data is not connected. LocaLM starts as soon as it is there. A folder you delete, move or rename yourself on a connected drive is not waited for. To start with a new, empty folder instead, delete `.localm-data-seen` in the LocaLM folder. |
| It stopped working after an update | See [updating](updating.md). |

A start that nobody typed (a restart, an update, a shortcut, a service) comes up even when a setting or file is broken, and
the top of the page says what it does without: your certificate, the start model, the address, the port, the model list or a
plugin. A typed command answers a mistake in it at once.

A start that fails because a file of LocaLM or a package is damaged or missing is repaired:

- LocaLM puts the release's file back, from a copy it keeps in the LocaLM folder or from the signed build of your version,
  and reinstalls the package. Then it starts again.
- The replaced files are kept in `updates/replaced/` in the [data folder](data.md).
- A file you changed yourself stays. It is replaced only when it is what is broken; where the start still fails, LocaLM
  asks at the console before it replaces your other changed files.
- Without internet, a start that needs a download tries again every minute. With the network setting off, nothing is
  downloaded.
- This needs one successful start of your version first, and works in an install made from a release, not in a git clone,
  a pip install or the container image.

To see which servers are running:

```bash
localm ps
localm stop --all
```

## The page does not work

| What you see | What to do |
|---|---|
| The browser says it cannot connect, or that the site refused the connection | LocaLM is not running, or it uses another port. Start it from its shortcut or menu entry, which opens the right address. `localm ps` lists the running servers with their addresses. |
| A blank page | Allow JavaScript for this address, and turn off a content blocker for it. |
| "Can't reach the LocaLM server" | If it does not reconnect by itself, start LocaLM and reload the page. |
| "LocaLM was shut down" | Start LocaLM again, then reload the page. |
| "page out of date - reload to reconnect" | The server restarted. Reload the page. |
| "LocaLM could not read its config.json" | Copy `config.json.bak` over `config.json` in the [data folder](data.md), then restart LocaLM. |

## The graphics card is not used

`localm doctor` has a line that starts with `GPU:`. It should end with `used for inference`. On a computer without a
graphics card, `CPU mode only` is right.

| What you see | What to do |
|---|---|
| `Your ... is not used: LocaLM was set up for ...` | You changed the card. Press **Set up for this card** in Chat or Models, or run `localm setup-card`. |
| `GPU: none in the loaded runtime (cpu)` or `GPU: 'cpu' backend provisioned` | The build for the processor is installed. Run `localm setup-llama --force`. |
| `GPU: none in the loaded runtime` with another name in the brackets | Update the graphics driver, then run `localm setup-llama --force`. |
| `GPU: not used for GGUF models` | The line above or below it names the cause and the command. |
| `GPU: could not be determined` | The installed build does not load. Run `localm setup-llama --force`. |

If the card still is not used, try the build that works with most cards:

```bash
localm setup-llama --backend vulkan
```

[Graphics cards](gpu-setup.md) explains which build fits which card. Hugging Face models that are not GGUF need
[PyTorch for your card](gpu-setup.md#huggingface-transformers-pytorch).

## A model does not load

| What you see | What to do |
|---|---|
| `The llama.cpp runtime is not installed` | `localm setup-llama` |
| `The llama.cpp runtime could not be started`, or `Native llama runtime failed to load` | `localm setup-llama --force` |
| The Microsoft Visual C++ Redistributable is missing (Windows) | Run `localm setup-llama`. It offers to install it. |
| `the model is newer than the runtime` | [Update LocaLM](updating.md). |
| `llama.cpp could not load this model` | The file may be damaged. Remove the model and download it again. |
| `the context did not fit` | Choose a smaller context window under **Settings > Model**. |
| The whole desktop freezes while a large model loads | Turn on **Prevent freezing while large models load** under **Settings > Model**. Long prompts are then read more slowly. See [model tuning](model-tuning.md). |

### "does not fit" when you load a model

On the page, LocaLM asks before it loads a model that is too large for the free memory. You can load it anyway, but replies are
slower. To make it fit:

- Unload other models with `localm unload`, or on the Models page.
- Close games and other programs that use the graphics card.
- Download a smaller file of the same model, for example `Q4_K_M` in place of `Q8_0`.

[Model tuning](model-tuning.md) has more ways to fit a large model.

## Replies are slow

The first reply after a start takes longer because the model has to load.

Without a graphics card, every reply is slow, because the processor does all the work. Use a small model such as `llama3.2-1b`. With
a [Knowledge](rag.md) collection, the first word takes longer, because the model reads the excerpts first.

With a graphics card, part of the model probably runs on the processor if every reply is slow.

| What you see | What to do |
|---|---|
| "runs partly from disk or the CPU" | Use a smaller model or file, or free video memory. |
| "The KV cache of this ... context is kept in system RAM" | The conversation takes more video memory than is free. Start a new chat, or close programs that use the card. |
| "Windows moved ... MB of the model's GPU memory to system RAM" | Another program needs the card. LocaLM reloads the model; close the other program if it keeps happening. |
| No message, and the computer has a graphics card | Check [that the card is used](#the-graphics-card-is-not-used). |

## Replies stop early or are refused

| What you see | What to do |
|---|---|
| "stopped at the length limit" | Reply "continue", or raise **Max tokens per reply** in the parameters of the chat. If that field is empty, raise **Max tokens per reply** under **Settings > Model** (0 means no limit). |
| "cut off - the reply stream ended before the model finished" | Reply "continue". |
| "generation failed" | Ask again. If it repeats, look in the [log](#logs). |
| `Prompt (... tokens) exceeds ...` | Start a new chat or shorten your message. If the message names **Context window (max)**, you can raise that setting. |

## Downloads fail

| What you see | What to do |
|---|---|
| The download stopped | Press **Resume** under **Interrupted downloads** on the Models page, or run `localm pull --resume`. See [interrupted downloads](managing-models.md#interrupted-downloads). |
| `Not enough disk space` | Free space, or remove a model with `localm rm MODEL`. |
| `... is gated` | Accept the model's terms on its Hugging Face page and save your token, as shown below. |
| `... was not found on Hugging Face, or needs a token` | Check the name. A private model needs your token. |
| `Network access is off` | Run `localm config net_mode ask`, or turn on **Allow model downloads while network access is off** under **Settings > Server & network**. |

This asks for your Hugging Face token without showing it. You can also enter it under **Settings > Model**.

```bash
localm config hf_token
```

## Keys and refused requests

**You lost the key.** Make a new owner key on the computer that runs LocaLM. The old owner key stops working and browsers have to
sign in again. Other keys stay valid.

```bash
localm key recover
```

| Answer | What to do |
|---|---|
| 401 `Invalid or missing API key` | Send the key as `Authorization: Bearer KEY`. |
| 401 `No API key is set and this server is reachable from the network` | Run `localm key generate`. |
| 403 `Key lacks required scope: ...` | Use a key that has this scope. See [security](security.md). |
| 403 `Cross-origin request refused` | Add the address of the web page to **CORS origins** under **Settings > Server & network**, then restart LocaLM. |
| 403 `This key does not have host filesystem access` | Use the owner key, or let the key do it: `localm key change KEY_ID --fs-access host`. |
| 400 `Host not allowed: ...` | Add the name to **Allowed host names** under **Settings > Server & network**, then restart LocaLM. |

If `LOCALM_API_KEY` is set in the environment, it is the owner key and any saved one is ignored.

## A phone or another computer cannot connect

By default only the computer that runs LocaLM can reach it. To open it to your network, set a key and listen on all addresses:

```bash
localm key generate
localm gui -H 0.0.0.0
```

Use one of the addresses it prints. They start with `https://`.

| What you see | What to do |
|---|---|
| `Refusing to start: binding past loopback without auth` | Run `localm key generate` first. |
| `The configured bind address ... was not applied` | The message names the reason. Often the key is missing or shorter than 8 characters. |
| A certificate warning | Press **Install certificate** on the key screen. Firefox needs it in its own certificate list. See [TLS](tls.md). |
| No connection at all | Check that both devices are in the same network and that the firewall lets LocaLM through. |

[Use LocaLM on your phone](phone.md) goes through all the steps.

## Plugins and the microphone

| What you see | What to do |
|---|---|
| Images, Video, Music, Coder or Knowledge is not in the sidebar | Install or enable it on the **Plugins** page. The groups **Studio** and **Agent** can also be folded in. |
| `/... needs the ... plugin` | Install or enable that plugin on the **Plugins** page. |
| A plugin says packages are missing | Press **Install dependencies** on the **Plugins** page, or run `localm plugin install-deps NAME`. |
| The microphone button is grey | Click it to see why. The Voice plugin may be off, or its speech model not downloaded yet. |
| "Microphone unavailable" | Allow the microphone for this address in the browser and in the system settings. |
| "This browser does not support audio recording" | Open the page through `https://` or on the computer itself. Browsers block the microphone on plain `http://`. |

## Logs

To see what the server did last, choose **View logs** in the menu of the tray icon (Windows) or in the status window (Linux).

LocaLM writes a detailed log only when you ask for it. Start it in debug mode, or tick **Debug mode** in the launcher:

```bash
localm gui --debug
```

`localm serve` and `localm run` accept `--debug` too. If the server ends in the middle of a reply, the last lines of the log
usually name the reason.

The files are in `logs/` in the [data folder](data.md):

| File | Contents |
|---|---|
| `localm_DATE_TIME_PID.log` | The debug log: requests with their times, model loading, errors |
| `hang_DATE_TIME_PID.log` | What the server was doing when it froze. Not written in privacy mode, unless you keep diagnostics (below). |
| `launcher.log` | Errors of the launcher |

To get them from the page, press **Export logs to a folder** under **Settings > System > Logs**. **Recent errors** on the same page lists
the last five messages.

With privacy mode on, the debug log contains no chat text. If chat, server and coder all use another mode, it also contains your
messages and the model's replies.

To keep freeze and crash records in privacy mode as well, turn on **Keep diagnostics for bug reports** under
**Settings > Privacy & data**. It also writes the debug log at every start. [Privacy](privacy.md) lists what is kept.

## Automatic restart

A running server that freezes or crashes starts again by itself.

| Case | What happens | Turn it off |
|---|---|---|
| The server is frozen for 60 seconds | It restarts, at most 3 times in 30 minutes. | `LOCALM_HANG_RECOVERY=off`. With `surface` it only reports the freeze. |
| The server process crashed | It is started again, at most 4 times in 5 minutes. Not if it crashed within 20 seconds of its start. | `LOCALM_CRASH_WATCHDOG=off` |

These are environment variables: set them before you start LocaLM. `LOCALM_HANG_RESTART_SECS` changes the 60 seconds; the
minimum is 15.

After a crash, a pip install does not start again by itself. In Docker, use a restart policy such as
`--restart unless-stopped`.

## Report a problem

LocaLM can send a report without a GitHub account. It becomes a public issue on GitHub, so read it before you send it.

- **On the page:** open **Settings > System > Report a bug**, describe the problem, and press **Send to maintainer**. You see the
  whole text and can change it. It is sent when you press **Send this report**.
- **In a terminal:** `localm bug-report` asks what happened, saves the report and asks whether to send it.
- **When LocaLM does not start:** run `.\report-issue.bat` or `./report-issue.sh` in the LocaLM folder, or press
  **Report a problem** in the launcher. It shows the report and asks. Only `y` sends it; Enter saves it on your computer.
- **With pip, when LocaLM does not start:** try `localm bug-report` first. If that does not run either,
  [open an issue](https://github.com/Matlan1/localm/issues/new/choose). This needs a GitHub account.

LocaLM adds your hardware, versions, some settings, the model name and recent log lines. It leaves out your keys and chat text.
Do not write anything private into the description. [Privacy](privacy.md) lists what is included and what is removed.

If you can repeat the problem, start LocaLM with `--debug` and repeat it before you make the report. The report then includes the
log.

For ideas and praise, use `localm feedback`. For questions, use
[Discussions](https://github.com/Matlan1/localm/discussions). Report security problems
[privately](https://github.com/Matlan1/localm/security/advisories/new).
