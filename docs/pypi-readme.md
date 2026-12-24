# LocaLM

Run AI models on your own computer. LocaLM downloads open models and runs them on your graphics card or processor. You use it in
your browser, in a terminal, or from other programs through an OpenAI, Anthropic or Ollama compatible API.

- Chat with files and pictures
- A coding agent that edits files and runs your tests
- Images, video and music
- Questions about your own documents
- An MCP server, and MCP tools for the coding agent

It runs on Windows and Linux with AMD, NVIDIA and Intel graphics, or without a graphics card. macOS is experimental.

## Install

You need Python 3.12. Other versions do not work.

First choose a folder for your data. Without `LOCALM_HOME`, models and chats are stored inside the Python environment and are
deleted with it.

```bash
export LOCALM_HOME=~/localm-data                   # Linux, macOS: add this line to your shell profile
```

```powershell
setx LOCALM_HOME "$env:USERPROFILE\localm-data"    # Windows: then open a new terminal
```

Then install LocaLM and the llama.cpp build for your graphics card:

```bash
pip install localm
localm setup-llama
```

`setup-llama` finds your card and picks the build. To choose one yourself, see
[graphics cards](https://github.com/Matlan1/localm/blob/master/docs/gpu-setup.md).

## First steps

```bash
localm pull llama3.2-3b      # download a small starter model, about 2 GB
localm run llama3.2-3b       # chat in the terminal
localm gui                   # or open the page in your browser
```

Only chat is active at first. `localm plugin setup` adds the coding agent, images, music, video and more.

If something does not work, `localm doctor` shows what is missing.

## Network

LocaLM sends your chats nowhere unless you use an online service. In the chat and the coding agent, web access asks first.
Scheduled jobs and programs that use the API do not ask.

While the page is open, LocaLM checks for a new version every few hours. This sends the version number and no chat content. To
block web access, downloads and the update check:

```bash
localm config net_mode off
```

Details: [update checks](https://github.com/Matlan1/localm/blob/master/docs/privacy.md#4-update-checks-network-policy-not-a-persistence-mode)
and [internet access](https://github.com/Matlan1/localm/blob/master/docs/network.md).

## Update

```bash
pip install --upgrade localm
```

## Without pip

The installer on GitHub brings its own Python, keeps everything in one folder, and adds a launcher window. See the
[install guide](https://github.com/Matlan1/localm/blob/master/docs/install.md).

## Help and source

- [Documentation](https://github.com/Matlan1/localm/blob/master/docs/index.md)
- [Troubleshooting](https://github.com/Matlan1/localm/blob/master/docs/troubleshooting.md)
- [Issues](https://github.com/Matlan1/localm/issues) and [Discussions](https://github.com/Matlan1/localm/discussions)
- [Source code](https://github.com/Matlan1/localm)

License: AGPL-3.0-or-later.
