# Agent skills

A skill is a folder with instructions for one kind of task, such as "fill in our PDF forms". The [coding agent](coder.md) can
look up your skills and loads the instructions only when a task needs them. LocaLM reads the `SKILL.md` format that Claude and other
agents use.

LocaLM comes without skills. Write your own, or copy one from somebody else.

## Add a skill

Put the skill's folder in one of these places:

| Place | Used in |
|---|---|
| `skills/` in LocaLM's [data folder](data.md) | Every project |
| `.localcoder/skills/` in a project | That project only, after you [trust the project](coder.md) |

If both have a skill of the same name, the one in the project is used. If you add or change a skill in a project, you are asked to
trust the project again. `localm info` shows where the data folder is.

Start a new session. To check that the agent found the skill, ask "Which skills do you have?". If the agent does not use a skill by
itself, name it in your message. To remove a skill, delete its folder.

Warning: a skill can tell the agent to run commands. Read one from somebody else before you use it, scripts included.

## Write a skill

A skill needs a file `SKILL.md`. Other files are optional:

```text
skills/
  pdf-fill/
    SKILL.md
    fill.py
    template.json
```

`SKILL.md` starts with a short header, then come the instructions:

```markdown
---
name: pdf-fill
description: Fill a PDF form from a JSON file of field values.
allowed-tools: read_file, run_shell
---

To fill a PDF form:

1. Read `template.json` in this skill for the field names.
2. Run `python fill.py --in form.pdf --data values.json` with the full path of this skill's folder.
3. Tell the user where the finished file is.
```

| Field | What it does |
|---|---|
| `name` | 1 to 64 letters, digits, `_`, `.` or `-`, starting with a letter or digit. Without it, the folder name is used. |
| `description` | Tells the agent when to use the skill. Optional, but the agent chooses by it. |
| `allowed-tools` | The only tools the agent may use with this skill, separated by commas. Without it, all tools stay available. |

Write each field on one line. The [list of tools](coder.md#built-in-tools) has the names for `allowed-tools`.

## How the agent uses it

With at least one skill, the agent has two more tools: `list_skills` shows names and descriptions, and `use_skill` loads the
instructions or a file from the skill's folder. Scripts run with the normal `run_shell` tool.

The usual [questions before an action](coder.md) apply. Once a skill is loaded, you are asked again about tools you allowed before,
until your next message, and can then [allow them also after such text](coder.md#when-it-asks-for-another-reason). In a single task (`localm coder "TASK"`) nobody can answer, so file changes and commands are then denied. `--yes`,
`--ci` and a trusted `auto_approve` turn this off.

### What allowed-tools limits

From the moment the instructions are loaded until your next message, every other tool is refused.

- A second skill can narrow the list further, never widen it.
- Sub-agents get the same limit.
- `--yes` does not lift it.
- Loading skills, looking up tools, asking you a question and plan mode always work.

## Limits

- The instruction body is cut at 64,000 characters, a bundled file at 200,000.
- A skill is skipped if it has no `SKILL.md`, an invalid name, or is a link to another place.
- Someone who uses your server with a key that has the `coder` scope but not `coder:full` gets no skills.
