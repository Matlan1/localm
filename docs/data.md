# Your data

LocaLM keeps models, chats, settings and keys in one folder, the data folder. `localm info` shows where it is.

## Where the folder is

| Install | Data folder |
|---|---|
| Setup, recommended answer | `home` inside the LocaLM folder |
| Setup, custom path | The path you gave. It is stored in `localm-home.cfg` in the LocaLM folder. |
| pip | What `LOCALM_HOME` says. Without it, a `home` folder inside the Python environment. |
| Docker | The `/data` volume |

`LOCALM_HOME` overrides all of these.

Some things are stored elsewhere:

- Models you added with `localm add` stay where they are.
- The coding agent keeps a `.localcoder` folder in each project it works in, and `LOCALCODER.md` if you use project memory.
- Your own ComfyUI keeps its models and files itself.
- In privacy mode, chats exist only in the open page. In the other modes your browser also keeps a copy of recent chats.

## What is in it

| Folder or file | Contents |
|---|---|
| `models/`, `registry.json` | Downloaded models and the list of all models |
| `config.json` | Your settings |
| `chats/`, `sessions/`, `prompts.json` | Saved conversations, session logs, saved prompts |
| `memory/`, `rag/`, `jobs/` | Memory, Knowledge collections, scheduled jobs |
| `checkpoints/`, `coder/` | Saved sessions and lessons of the coding agent |
| `gui_images/`, `gui_video/`, `gui_music/`, `mcp-images/` | What you generated |
| `uploads/`, `share_inbox/`, `voices/`, `workflows/`, `skills/`, `plugins/` | Files, voices, workflows, skills and plugins you added |
| `comfyui/`, `comfyui-models/` | LocaLM's own ComfyUI, and models downloaded for it or for yours |
| `localm_model_paths.yaml`, `comfy-own.json` | The model folders your own ComfyUI is told about, where LocaLM put a link to them, and which ComfyUI it started with them |
| `updates/` | Copies of your data from before a downgrade |
| `auth.key`, `auth.json`, `sessions.json`, `model_source_credentials.json`, `tls/` | Keys, sign-ins and certificates. Keep them private. |
| `logs/`, `bug-reports/` | Logs and saved reports |
| `cache/`, `runtimes/`, `tmp/` | Downloads and engines LocaLM can fetch again |

To free space, stop LocaLM and delete `cache/`, `tmp/` and old files in `logs/`. Remove models with `localm rm NAME`, or on the
Models page.

[Privacy](privacy.md) says which of these are written in which mode.

## Back up

```bash
localm stop --all
```

Then copy the data folder. You can leave out `cache/`, `runtimes/`, `tmp/` and `run/`. The copy contains your keys, so keep it as
safe as the original.

To restore it, stop LocaLM and copy the folder back to the same place. For another place, follow the next section.

## Move to another drive or computer

LocaLM stores the full path of every model. After a move, each path has to be corrected once. This is not needed if the new
location has exactly the same path.

1. Run `localm list` and note the model names. Then run `localm stop --all`.
2. Copy the data folder to its new place.
3. Point LocaLM at it: write the new path as the only line of `localm-home.cfg` in the LocaLM folder (create the file if it is not
   there), or set `LOCALM_HOME`.
4. Before you start LocaLM, correct each model:

   ```bash
   localm relocate MODEL NEW_PATH
   ```

5. If a model reads pictures, attach its vision file again:

   ```bash
   localm attach-mmproj MODEL PATH_TO_MMPROJ
   ```

6. Start LocaLM and check with `localm list`.

On another computer, install LocaLM there first. Its graphics card may need another build: run `localm setup-llama`.

`localm relocate` does not work for single `.safetensors` files, which are models for images, video and music. Take each one off the
list and add it again from its new place:

```bash
localm rm MODEL
localm add NEW_PATH
```

## Keep models on another drive

You can leave a model where it is and add it to the list:

```bash
localm add PATH_TO_MODEL
```

If you move the file later, use `localm relocate MODEL NEW_PATH`.

## Delete everything

Uninstalling keeps your data unless you say otherwise. See [uninstall](updating.md#uninstall).
