# Plugins

A plugin adds a feature to LocaLM, for example the coding agent or image generation. Chat, your models, the settings and the API
server are always there. The features below are plugins you turn on when you want them. Setup suggests four: Coder, Knowledge, web
search and read aloud.

## Plugins that come with LocaLM

| Plugin | What it adds | Page |
|---|---|---|
| `coder` | The coding agent: **Coder** page and `localm coder` | [The coding agent](coder.md) |
| `rag` | **Knowledge**: chat with your documents | [Knowledge](rag.md) |
| `web` | Web search and reading web pages in chat | [Internet access](network.md) |
| `memory` | LocaLM remembers facts about you between chats | [Memory](memory.md) |
| `jobs` | Tasks that run on a schedule | [Scheduled jobs](jobs.md) |
| `image` | Images from a description | [Images](native-image.md) |
| `video` | Short videos | [Video](video.md) |
| `music` | Music, with or without singing | [Music](native-music.md) |
| `voice` | The microphone button: speak instead of typing | [The web page](gui.md) |
| `tts` | Natural voices for reading replies aloud | [The web page](gui.md) |
| `browser` | A web browser the coding agent can control | [The browser plugin](network.md#the-browser-plugin) |
| `mcp` | Lets other programs, such as Claude Desktop, use your models | [MCP](mcp.md) |
| `exllama` | EXL2 and EXL3 models. On Windows and Linux (x86-64), only with an NVIDIA card (GTX 16 or RTX 20 series or newer) and NVIDIA driver 580 or newer. Installing it downloads its own PyTorch: 2.2 GB on Windows (3.4 GB on disk), 3.1 GB on Linux (5.6 GB on disk). | [Supported models](models.md) |

`chat` is also a plugin, but you cannot turn it off or remove it.

## Install a plugin

Open **Plugins** and press **Install** on the plugin's row. It is turned on right away, and its page appears in the sidebar if it has
one.

In a terminal:

```bash
localm plugin status
localm plugin install image
```

`localm plugin status` lists what is installed, what is on, and what you can add. To choose several at once:

```bash
localm plugin setup
localm plugin setup --defaults
localm plugin setup --plugins image,music
localm plugin setup --all
```

Without an option it asks. `--defaults` installs `coder`, `rag`, `web` and `tts`. `--all` installs everything except `exllama`.

Some plugins need one more step:

- **Images, video and music:** you also need a model. The page of each feature says which one.
- **Voice:** the install downloads a speech recognition model.
- **Browser:** in Settings > Server & network, press **Download browser** (or run `localm setup-browser`) and turn on **Let the model
  drive a web browser**.
- **Memory:** it does not save anything in privacy mode, which is the default. See [memory](memory.md).

### Python packages

LocaLM installs the Python packages a plugin needs along with it. If that failed, the plugin's row says what is missing. Press
**Install dependencies**, or run:

```bash
localm plugin install-deps voice
localm plugin install-deps --all
```

If LocaLM is open to other devices on your network, the page asks before it installs the Python packages of a plugin or a model, and
does so only for somebody signed in with the owner key. They are installed on the computer LocaLM runs on.

To install a plugin without its packages, add `--no-deps`. The setting for all plugins is **Auto-install plugin dependencies** (Advanced view).

## Turn off or remove a plugin

```bash
localm plugin disable image
localm plugin enable image
localm plugin uninstall image
```

A plugin that is off stays installed and keeps its settings. The page has the same buttons: **Disable**, **Enable** and
**Uninstall**. A plugin from somebody else has **remove** in place of **Uninstall**. You do not need **Refresh**: it clears leftovers
of an older version, and LocaLM does that itself when it starts.

Uninstalling keeps what the plugin stored, for example your images. The terminal can delete that as well.

Warning: this deletes the plugin's data at once, without asking. For `image` that is every picture in the gallery.

```bash
localm plugin uninstall image --delete-data
```

## Change the settings of a plugin

| Plugin | Where in Settings |
|---|---|
| Coder, Knowledge, voice, read aloud, plugins from others | Plugins |
| Images, video, music | Media |
| Memory | Privacy & data |
| Web search, browser | Server & network |

In a terminal, `localm plugin config` shows and changes the settings of images, video, music and read aloud:

```bash
localm plugin config tts
localm plugin config tts voice af_heart
localm plugin config tts voice ""
```

The first line lists the settings and the last one goes back to the default. For a plugin from somebody else, LocaLM has to be
running. All other settings are changed with `localm config`; see [settings](settings.md).

## Plugins from others

Warning: a plugin from somebody else runs inside LocaLM without any protection. It can do everything your user account can do, such as
read your files and use the network. Install only code you trust.

Such a plugin is a folder with a file named `plugin.toml`. Download it, then enter the folder under **External plugins** on the
**Plugins** page, or run:

```bash
localm plugin install PATH_TO_FOLDER
```

- LocaLM copies the folder into its data folder and turns the plugin on. The terminal asks first; the page does not.
- LocaLM does not install the Python packages it needs. Follow the instructions of its author.
- To replace it with a newer version, add `--force` and restart LocaLM.

To write a plugin yourself, see [writing plugins](plugins.md).

## When a restart is needed

| You did this | Then |
|---|---|
| Installed, enabled or disabled a plugin on the page | Nothing |
| Did the same in a terminal while the page is open | Reload the page |
| Did the same in a terminal while only `localm serve` runs | Restart the server |
| Changed the `mcp` plugin | Restart the program that uses it |
| Replaced a plugin with `--force` | Restart LocaLM |

Updating LocaLM also updates the plugins that come with it.
