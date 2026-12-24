# Plugins from other programs

LocaLM cannot load plugins made for other programs, such as Open WebUI or text-generation-webui. Skills and MCP servers work as they
are.

| You have | In LocaLM |
|---|---|
| An agent skill (a folder with `SKILL.md`) | [Copy the folder](#agent-skills) |
| An MCP server | [Add it to your project](#mcp-servers) |
| A LocaLM plugin from somebody else | [Install it from its folder](using-plugins.md) |
| A plugin for another chat program | [Rewrite it](#rewrite-a-plugin) as a LocaLM plugin |
| A program that uses the OpenAI, Anthropic or Ollama API | [Connect it](connect-apps.md) to LocaLM |

## Agent skills

A skill made for Claude or another agent works in LocaLM's [coding agent](coder.md). Copy its folder to one of these places:

- `<data dir>/skills/` for all projects ([where that is](data.md))
- `.localcoder/skills/` in a project, for that project only. The agent uses it after you trust the project.

The agent finds it the next time it starts. Read a skill before you use it, because it tells the agent what to do. More in
[Skills](skills.md).

## MCP servers

The coding agent can start MCP servers made for Claude Desktop and other programs. If the other program uses this:

```json
{
  "mcpServers": {
    "time": { "command": "uvx", "args": ["mcp-server-time"] }
  }
}
```

write this into `.localcoder/config.toml` in your project:

```toml
[mcp.servers.time]
command = "uvx"
args = ["mcp-server-time"]
```

[MCP](mcp.md) explains what the agent asks before it starts one.

## Rewrite a plugin

Small plugins are often quick to rewrite, because the parts have counterparts. [Write a plugin](plugins.md) describes each of them.

| Open WebUI | LocaLM |
|---|---|
| Filter: `inlet`, `stream`, `outlet` | [Chat hooks](plugins.md) with the same names. They get the messages or the text, not a `body`. |
| `Valves` | `host.add_settings` |
| `UserValves` | None. Settings are the same for all users. |
| Tool | A tool for the coding agent, or an MCP server. Chat has no tools from plugins. |
| Pipe (a model made of code) | None for chat. An inference backend runs model files only. |
| Action (a button under a message) | None |

| text-generation-webui | LocaLM |
|---|---|
| `input_modifier`, `chat_input_modifier`, `history_modifier` | Chat hook `inlet` |
| `output_modifier` | Chat hook `stream`, or `outlet` for replies that are not streamed |
| `params` | `host.add_settings` |
| `ui`, `custom_css`, `custom_js` (Gradio) | A page with your own JavaScript |
| `logits_processor_modifier`, `tokenizer_modifier` | None |

Check the license of a plugin before you publish a rewritten version.
