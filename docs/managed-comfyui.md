# LocaLM's own ComfyUI

localm can install and look after a ComfyUI of its own. You get a version that localm works with, and any ComfyUI you already have is not
touched.

You do not need it for a first image: [images](native-image.md), [videos](video.md) and [music](native-music.md) work without ComfyUI.
Install it if you want ComfyUI workflows. To connect a ComfyUI that you manage yourself, see [use your own ComfyUI](flux-setup.md).

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Set it up

You need a plugin that uses it, and space for several GB:

```bash
localm plugin install image      # or music, or video
localm comfy setup
```

Or open Settings > Media and press **Set up LocaLM's own ComfyUI**.

Setup downloads ComfyUI, PyTorch for your graphics card and the add-on for GGUF models. This can take a while. On a computer without a
graphics card it works too, but is too slow for the FLUX image workflow.

After that, images, music and videos use this ComfyUI. The next job starts it. The models are not included. When you press **Generate**,
the page offers to download the missing ones.

### If you already have a ComfyUI

If `comfy_workdir` points to a ComfyUI with its own `venv`, setup makes a copy of that one instead. The copy has the same version and
Python packages. It asks whether to copy your add-ons (custom nodes). You can answer in advance:

```bash
localm comfy setup --copy-custom-nodes
localm comfy setup --no-custom-nodes
```

From the Settings page, add-ons are never copied.

If setup says that it cannot replicate a package, that package is not publicly available. Clear the folder and run setup again. You then
get a new installation instead of a copy:

```bash
localm config comfy_workdir ""
localm comfy setup
```

If you set a folder for one plugin, clear that too, in Settings > Media or with `localm plugin config image workdir ""`.

## Choose which ComfyUI is used

```bash
localm config comfy_target user     # always your own
localm config comfy_target own      # localm's own, if it is installed (default)
```

On the page, this is **ComfyUI to use** in Settings > Media. It counts from the next job. The settings of both are kept.

localm's own runs at `http://127.0.0.1:8189`, and yours normally at port 8188, so both can run at the same time. It accepts
connections from this computer only.

## Models

Models are shared, not copied. localm's own ComfyUI sees the files in:

- `comfyui-models` in the [data folder](data.md)
- the `models` folder of your own ComfyUI, if `comfy_workdir` is set, and the folders in its `extra_model_paths.yaml`. A portable
  ComfyUI has both in its `ComfyUI` folder. If the folder you set also has a `models` folder of its own, those models count too.
- the folders of models that you added to localm, if ComfyUI can use their type

It reads this list when it starts. If you add a model while it runs, restart it with `localm comfy restart`.

To use a model that ComfyUI has in localm too, open **Models** and look under "Add a model":

| Button | Which folder it looks in |
|---|---|
| **Re-scan ComfyUI folder** | The models of the ComfyUI in use |
| **Import from ComfyUI...** | A ComfyUI folder you choose |

If that folder has a `ComfyUI` folder in it and a `models` folder beside that one, localm looks in both.

## Start, stop and check

localm starts ComfyUI by itself when a job needs it. These commands work for localm's own and for yours, whichever is in use:

```bash
localm comfy status       # what is installed, which one is used, and whether it runs
localm comfy start        # start it without a job
localm comfy stop         # stop the current job and free the graphics card
localm comfy restart
```

- `start` and `restart` need a running localm (`localm gui` or `localm serve`). The others do not.
- `stop` ends a ComfyUI that localm started. One that you started yourself keeps running. Only its job is stopped.
- `localm comfy start --media music` uses the ComfyUI settings of the music plugin.
- `localm comfy status --no-ping` does not contact ComfyUI.

## Update it

When you [update localm](updating.md), its ComfyUI is updated to the version that the new localm was made for. A copy of your own
ComfyUI, and a version you picked with `--commit`, stay as they are.

To do it by hand, press **Update** in Settings > Media, or run:

```bash
localm comfy update
```

| Option | What it does |
|---|---|
| `--reinstall-requirements` | Also updates its Python packages. This can download several GB. |
| `--commit ID` | Moves to this ComfyUI commit instead |

If an update fails, the previous version is put back. If a setup was interrupted, Settings > Media shows **Repair**, which starts it
again.

### AMD card and Intel graphics in one computer

ComfyUI may have been set up with the PyTorch for Intel, which cannot use the AMD card. `localm comfy status` says so. To switch, which
downloads several GB, run:

```bash
localm comfy update --reinstall-requirements
```

## Remove it

```bash
localm comfy remove              # keeps the models
localm comfy remove --models     # also deletes the comfyui-models folder
```

`comfyui-models` also holds what you [downloaded for your own ComfyUI](flux-setup.md#where-downloaded-models-go). With `--models`,
the command names those files before it asks.

This deletes the whole `comfyui` folder in the data folder, after asking, with the results and custom nodes in it. Images,
music and videos then use your own ComfyUI if you have one set up, or localm's built-in engines.
