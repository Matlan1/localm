<p align="center">
  <img src=".github/images/logo.svg" width="300" alt="LocaLM">
</p>

<p align="center"><b>Run AI models on your own computer: chat, a coding agent, images, music, video, and your own documents.</b></p>

<p align="center">
  <img src="https://img.shields.io/github/v/release/Matlan1/localm?label=release" alt="Latest release">
  <img src="https://img.shields.io/badge/license-AGPL%20v3-blue" alt="License: AGPL v3">
  <img src="https://img.shields.io/badge/python-3.12-blue" alt="Python 3.12">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey" alt="Platform: Windows | Linux">
</p>

LocaLM is a program that downloads AI models and runs them on your computer. You use it in the browser or in a terminal. Other
programs can use the models through an OpenAI, Anthropic or Ollama compatible API, or through MCP.

It runs on Windows and Linux with AMD, NVIDIA and Intel graphics, or without a graphics card. macOS is experimental.

<p align="center">
  <a href=".github/images/chat.png"><img src=".github/images/chat.png" width="560" alt="LocaLM chat: a streaming reply with markdown and syntax-highlighted code"></a>
</p>

## Install

**Windows:** download `localm-<version>.zip` from the [latest release](https://github.com/Matlan1/localm/releases/latest),
unpack it into a folder of its own, and double-click `setup-gui.bat`. LocaLM stays in that folder.

**Linux and macOS:**

```bash
curl -fsSL https://raw.githubusercontent.com/Matlan1/localm/master/install.sh | bash
```

Setup finds your graphics card, installs the matching build, and brings its own Python. The [install guide](docs/install.md)
also covers `pip install localm`, Docker, and installing by hand.

## First steps

Start LocaLM from its shortcut or menu entry, pick a model on the Models page, and chat. In a terminal it is three commands:

```bash
localm pull llama3.2-3b      # download a small starter model, about 2 GB
localm run llama3.2-3b       # chat in the terminal
localm gui                   # or open the browser interface
```

If your terminal does not find `localm`, run `.\localm.bat` (Windows) or `./localm.sh` (Linux, macOS) in the LocaLM folder.
[First steps](docs/quickstart.md) goes through it slowly, including which model fits your computer.

## What it does

- **[Chat](docs/gui.md)** with streaming replies, attached files, pictures, and saved personas.
- **[Coding agent](docs/coder.md)** that edits files, runs your tests, and shows you every change.
- **[Images](docs/native-image.md), [video](docs/video.md) and [music](docs/native-music.md)** without extra software, or
  through ComfyUI.
- **[Knowledge](docs/rag.md):** ask questions about your own documents and get answers with sources.
- **[Memory](docs/memory.md):** it remembers facts about you between chats, if you turn it on.
- **[Scheduled jobs](docs/jobs.md)** that run a prompt every hour or every morning.
- **[Voice](docs/gui.md):** speak instead of typing, and have replies read aloud.
- **[Models](docs/models.md):** GGUF files and Hugging Face models.
- **[Server](docs/connect-apps.md)** with an OpenAI, Anthropic and Ollama compatible API.
- **[MCP](docs/mcp.md):** use your models from Claude Desktop or Claude Code, and add tools to the coding agent.
- **[Your phone](docs/phone.md)** as a second screen, over your own network.

Chat, the server and phone access are always there. The rest are [plugins](docs/using-plugins.md): setup suggests a few, and you add
the others when you want them. The page is available in English, German, Spanish and French.

<p align="center">
  <a href=".github/images/coder.png"><img src=".github/images/coder.png" width="410" alt="The coding agent shows its plan and a change to a file, and waits for your approval"></a>
  <a href=".github/images/models.png"><img src=".github/images/models.png" width="410" alt="The Models page with registered models, colored by type"></a>
</p>

## What goes online

Models run on your computer. LocaLM goes online to download what you ask for and what a feature you use needs, and to look for
updates while its page is open.

In a chat, you are asked before a model searches the web. Scheduled jobs and programs that use the API can search without
asking. `localm config net_mode off` turns network access off, with
[a few exceptions](docs/network.md#what-the-policy-does-not-govern).

If you choose a cloud model for the coding agent, your code goes to that company. See [privacy](docs/privacy.md) for what is
saved and sent.

## Documentation

- [Install](docs/install.md), [first steps](docs/quickstart.md), [graphics cards](docs/gpu-setup.md),
  [troubleshooting](docs/troubleshooting.md)
- [All commands](docs/cli.md), [all settings](docs/settings.md), [HTTP API](docs/server-api.md)
- [Update or uninstall](docs/updating.md), [your data and backups](docs/data.md)
- [All pages](docs/index.md), also as a [website with search](https://matlan1.github.io/localm/)

## Getting help

- **Questions and feedback:** [Discussions](https://github.com/Matlan1/localm/discussions).
- **Bugs:** open an [issue](https://github.com/Matlan1/localm/issues/new/choose).
- **No GitHub account, or LocaLM does not start:** double-click `report-issue.bat` (Windows) or run `bash report-issue.sh`
  in the LocaLM folder. With pip, run `localm bug-report`. You see the report before it is sent, and it becomes a public issue.
- **Security problems:** follow [SECURITY.md](SECURITY.md) and do not open a public issue.

## Contributing

Fixes, translations and ideas are welcome. Start with [CONTRIBUTING.md](https://github.com/Matlan1/localm/blob/master/.github/CONTRIBUTING.md).

## License

LocaLM is free software under the [GNU Affero General Public License, version 3 or later](LICENSE) (`AGPL-3.0-or-later`). If you
pass it on, or run a changed version as a network service, you must offer its users the complete source code under the same license.
