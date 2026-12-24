# LocaLM documentation

LocaLM runs AI models on your own computer: chat, a coding agent, images, music, video, and questions about your own documents.

New here? [Install it](install.md), then take the [first steps](quickstart.md).

## Get started

- [Install](install.md): Windows, Linux, macOS, pip, by hand
- [First steps](quickstart.md): start it, get a model, ask something
- [Linux and macOS](linux-setup.md) and [Docker](docker.md)
- [Graphics cards](gpu-setup.md): which build, and how to check that it is used
- [Your data](data.md): where it is, back it up, move it
- [Update, roll back, uninstall](updating.md)
- [Troubleshooting](troubleshooting.md): when something does not work

## Use LocaLM

- [The web page](gui.md): chat, models, settings, and the pages of the plugins
- [The coding agent](cli.md#coding-agent) and [agent skills](skills.md)
- [Managing models](cli.md#model-management) and [which models run](models.md)
- [Model tuning](model-tuning.md): longer conversations, bigger models, several graphics cards
- [Knowledge](rag.md): chat with your documents
- [Memory](memory.md): facts it remembers between chats
- [Scheduled jobs](jobs.md)
- [Plugins](plugins.md): add and remove features
- [Internet access and web search](network.md)
- [Privacy](privacy.md): what is saved and what is sent

## Images, video and music

- [Images](native-image.md), [video](video.md), [music](native-music.md)
- [Saved workflows](native-workflows.md)
- With ComfyUI: [LocaLM's own](managed-comfyui.md) or [yours](flux-setup.md)

## Other devices

- [Your phone](phone.md)
- [An address by name](naming.md) and [the app window](native-app.md)
- [HTTPS and reverse proxies](tls.md)
- [Security](security.md): keys, scopes, and what to do before you open it to others

## Connect other programs

- [Connect other programs](server-api.md): the address, the key, examples
- [HTTP API](server-api.md), [Ollama API](ollama-api.md), [every route](api-reference.md)
- [MCP](mcp.md): use LocaLM from Claude Desktop, or give the coder more tools

## Look something up

- [All commands](cli.md)
- [All settings and environment variables](cli.md#configuration)

## Extend LocaLM

- [Write a plugin](plugins.md) and [plugins from other programs](plugin-interop.md)
- [How LocaLM is built](architecture.md),
  [the llama.cpp binding](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md),
  [the design of the page](https://github.com/Matlan1/localm/blob/master/docs/gui-design.md)
- [Work on LocaLM itself](https://github.com/Matlan1/localm/blob/master/docs/development.md)

Source, releases and issues are on [GitHub](https://github.com/Matlan1/localm). Questions go to
[Discussions](https://github.com/Matlan1/localm/discussions).
