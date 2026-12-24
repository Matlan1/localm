# First steps

From a finished [install](install.md) to the first answer.

## 1. Start LocaLM

- **Windows:** the LocaLM shortcut, or `localm-launcher.bat` in the LocaLM folder.
- **Linux:** LocaLM in the application menu, or `./localm-launcher.sh`.
- **macOS:** `./localm-launcher.sh`.
- **pip:** run `localm gui`.

With pip, the page opens directly. Otherwise a small window opens first, the launcher. Leave **Web GUI** selected and press
**Launch**. The page opens at <http://127.0.0.1:8642>. If that port is taken, LocaLM uses the next free one and shows the address.

If you chose "Straight to the GUI" during setup, the page opens without the launcher.

## 2. Get a model

With no model installed, the page opens on **Models**. Under **Add a model**, pick a name from **Curated shortcuts** and press
**Add**:

| Name | Download | Good for |
|---|---|---|
| `llama3.2-1b` | 0.8 GB | Trying it out, old computers |
| `llama3.2-3b` | 2 GB | A computer without a graphics card, or 6 GB of video memory |
| `gemma3-4b` | 3.3 GB | 8 GB of video memory. It also reads pictures. |
| `qwen2.5-7b` | 4.7 GB | 12 GB of video memory (8 GB is tight) |
| `gemma3-12b` | 8.2 GB | 16 GB of video memory (12 GB is tight). It also reads pictures. |
| `qwen2.5-14b` | 9 GB | 16 GB of video memory |

A bigger model gives better answers and needs more memory. One that does not fit in video memory still runs, but slower,
because the rest is worked out by the processor.

You can also search Hugging Face on the same page. A mark on each file says whether it fits your graphics card. In file names, a
part such as `Q4_K_M` or `Q8_0` is the compression: a lower number is smaller and loses some quality. `Q4_K_M` is a good start.

[Managing models](cli.md#model-management) has the rest.

## 3. Ask something

Open **Chat** and choose the model in the sidebar. When it is loaded, type your question and press Enter.

Type `/` to see the commands. The paperclip attaches files. [The web page](gui.md) explains every part of the interface.

## The same in a terminal

```bash
localm pull llama3.2-3b
localm run llama3.2-3b
```

`localm run` opens a chat. Type `/help` for its commands and `/exit` to leave. For a single answer:

```bash
localm run llama3.2-3b --prompt "Explain what a hash table is in two sentences."
```

If the terminal does not find `localm`, use `.\localm.bat` (Windows) or `./localm.sh` (Linux, macOS) in the LocaLM folder.

The short names from the table work with `pull` and `run`. Other commands need the full name that `localm list` shows.

`localm run` leaves a server running in the background, which makes the next start faster. `localm stop` in the same folder ends it,
and `localm stop --all` ends every LocaLM server.

## Use it from another program

While LocaLM is running, OpenAI-compatible programs can use this address:

```text
http://127.0.0.1:8642/v1
```

[Connect other programs](server-api.md) has examples.

## Turn on more

Open **Plugins** to add images, video, music, memory or scheduled jobs, and the coding agent and Knowledge if setup did not add
them. Most plugins add their own page. In a terminal, `localm plugin setup` offers the same choice.

## Where to go next

- [The coding agent](cli.md#coding-agent)
- [Chat with your documents](rag.md)
- [Make images](native-image.md)
- [Use LocaLM on your phone](phone.md)
- [When something does not work](troubleshooting.md)
