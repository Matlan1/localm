# Use your own ComfyUI

localm can make images, music and videos through a ComfyUI that you already have. You keep your ComfyUI, its models and its
workflows, and use them from localm's pages, terminal and chat.

You do not need this page to get started: [images](native-image.md), [videos](video.md) and [music](native-music.md) also work without
ComfyUI. If you want ComfyUI but do not have one, let localm [install its own](managed-comfyui.md).

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Connect it

1. Install the plugin for what you want to make:

   ```bash
   localm plugin install image      # or music, or video
   ```

2. Tell localm where your ComfyUI folder is, so it can start ComfyUI when it is needed:

   ```bash
   localm config comfy_workdir "PATH/TO/ComfyUI"
   ```

3. Make an image:

   ```bash
   localm image "a red fox in snow, photographic" -o fox.png
   ```

If ComfyUI is already running at `http://127.0.0.1:8188`, step 2 is not needed. On the page, you set the folder in Settings > Media,
separately for images, music and video.

If you also installed localm's own ComfyUI, switch back to yours with `localm config comfy_target user`.

### How localm starts ComfyUI

In the ComfyUI folder, localm looks for a start script: `launch-comfyui`, `comfyui`, `run_nvidia_gpu`, `run_amd_gpu`, `run_cpu` or
`run`, ending in `.bat` on Windows and `.sh` elsewhere. If there is none, it runs `main.py` with the folder's own `venv` or `.venv`.

To use another command, give the full command line. A path to `main.py` alone does not work:

```bash
localm config comfy_launch_cmd "/path/to/ComfyUI/venv/bin/python /path/to/ComfyUI/main.py"
```

```powershell
localm config comfy_launch_cmd "D:\path\to\launch-comfyui.bat"
```

A ComfyUI that localm started keeps running for the next job. `localm comfy stop` ends it. localm never ends a ComfyUI that you started
yourself.

### ComfyUI on another address

```bash
localm config comfy_api_url http://127.0.0.1:8190
```

localm uses the address set for the image, music or video plugin, then `comfy_api_url`, then the `FLUX_API_URL` environment variable,
then `http://127.0.0.1:8188`.

Warning: if ComfyUI runs on another computer, your prompts and input pictures are sent there. With an `http://` address they are not
encrypted.

## Install ComfyUI

Skip this if you have one. [Stability Matrix](https://lykos.ai/) can install and update it for you.

By hand, start with these commands. On Debian and Ubuntu, install the package `python3-venv` first.

```bash
git clone https://github.com/Comfy-Org/ComfyUI
cd ComfyUI
python3 -m venv venv
```

Install PyTorch for your graphics card before anything else, or you may get a version that does not use the card. Pick one line. On a
Mac, skip this step.

```bash
# NVIDIA up to the RTX 40 series
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# NVIDIA RTX 50 series
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# Intel Arc and other recent Intel graphics
venv/bin/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/xpu

# AMD on Linux
venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
```

For AMD on Windows, the packages depend on the card. It is easier to let localm [install ComfyUI](managed-comfyui.md), which picks them.
By hand, take the command with `LIBRARIES` and `INDEX` from [graphics cards](gpu-setup.md#huggingface-transformers-pytorch), start it
with `venv\Scripts\pip install`, and leave out `-p .venv` and everything after `INDEX`.

Then install the rest:

```bash
venv/bin/pip install -r requirements.txt
git clone https://github.com/city96/ComfyUI-GGUF custom_nodes/ComfyUI-GGUF
venv/bin/pip install -r custom_nodes/ComfyUI-GGUF/requirements.txt
```

On Windows, use `python` instead of `python3` and `venv\Scripts\pip` instead of `venv/bin/pip`.

ComfyUI-GGUF is an add-on that reads GGUF models. localm's image workflow needs it.

### Models for images

localm's image workflow uses FLUX.1 dev. The files take 18 GB:

| File | Folder in ComfyUI |
|---|---|
| `flux1-dev-Q8_0.gguf` | `models/unet` |
| `clip_l.safetensors` | `models/clip` |
| `t5xxl_fp8_e4m3fn.safetensors` | `models/clip` |
| `ae.safetensors` | `models/vae` |

You can leave them out. When you press **Generate**, the page offers to download missing files into the right folder.
[Videos](video.md) and [music](native-music.md) list their own files.

## Use your own workflow

localm brings one workflow each for images, music and videos. To use another:

1. In ComfyUI, save the workflow in the API format.
2. On the Images, Music or Video page, in the **Workflow** card, choose the file and press **Upload + use**.

Or in a terminal, with `image`, `music` or `video`:

```bash
localm comfy workflow add image my_flux.json --use    # store it and use it
localm comfy workflow list image                      # which ones there are, and which is used
localm comfy workflow use image --clear               # back to the one localm brings
```

The choice also applies to `localm image`, `localm music`, `localm video` and the chat.

The workflow needs a sampler node. From there localm finds the prompt, seed, steps, CFG and size by itself, however the nodes are
numbered.

### Other inputs of a workflow

If a workflow takes more pictures, sounds or videos, the page lists them under **Workflow inputs**. **Add field** shows any other
setting of the workflow, such as a shift or a frame count. In a terminal, use `--input` for files and `--set` for settings:

```bash
localm video "a dancer" --input "Pose ref=pose.png" --set 6.shift=8 -o dancer.mp4
```

`Pose ref` is the title of the node that loads the file. `6.shift` is the field `shift` of node 6. Both options can be repeated.

### Choose the model files

Under **Models**, the Workflow card has a list for each model file that the workflow loads. It also says when a file is not installed in
ComfyUI. This needs a running ComfyUI. **Launch ComfyUI** on the same card starts it.

## Settings

`localm config KEY VALUE` sets a value for images, music and video together. To set one for a single plugin, for example another folder
for music, run `localm plugin config music workdir PATH`.

In Settings > Media, you set these for images, music and video separately. An empty field uses the shared value. Only **ComfyUI to use**,
the launch timeout, **Suppress ComfyUI's web page on launch**, **Split media across GPUs** and **Downloaded models for your ComfyUI**
apply to all three there. The last one is in the box **My own ComfyUI**, which is there while your own ComfyUI is in use.

| Setting | Key | Default |
|---|---|---|
| ComfyUI to use | `comfy_target` | `own`: localm's own, once it is installed. `user`: always yours. |
| ComfyUI folder | `comfy_workdir` | - |
| ComfyUI launch command | `comfy_launch_cmd` | Found in the folder |
| ComfyUI API URL | `comfy_api_url` | `http://127.0.0.1:8188` |
| ComfyUI launch timeout (s) | `comfy_launch_timeout` | 300 |
| Suppress ComfyUI's web page on launch | `comfy_disable_auto_launch` | Off |
| Remove ComfyUI's copy after generating | `comfy_delete_outputs` | Off. Always on in privacy mode. |
| ComfyUI output folder | `comfy_output_dir` | `output` in the ComfyUI folder |
| Fast GGUF dequant (fp16) | `comfy_fast_dequant` | On. Speeds up GGUF models of the FLUX type. |
| Model weight dtype, for music and video | `comfy_float_type` | The workflow's own. The `fp8` choices need less memory. No effect on GGUF models. |
| Split media across GPUs (experimental) | `comfy_gpu_placement` | Off. Puts text encoder and VAE on a second card. |
| Downloaded models for your ComfyUI | `comfy_downloads` | `localm`: in localm's folder. See [below](#where-downloaded-models-go). |

The folder, command and address are not used while localm's own ComfyUI is installed and in use. The environment variable
`FLUX_API_URL` still is: if it is set, localm uses that address in place of its own ComfyUI.

## Where downloaded models go

When you download a model from CivitAI, or one that a workflow needs, for your own ComfyUI, the setting **Downloaded models for your
ComfyUI** in Settings > Media decides where it goes. In a terminal it is `localm config comfy_downloads VALUE`.

| Value | Where the file goes | When your ComfyUI lists it |
|---|---|---|
| `localm` (default) | `comfyui-models` in the [data folder](data.md) | When localm started ComfyUI and could tell it about the folder |
| `link` | The same folder | However you start ComfyUI, from its next start |
| `comfyui` | The `models` folder of your ComfyUI | Always |

- **`localm`:** when localm starts ComfyUI, it adds `--extra-model-paths-config` with a file that names its folders. It does so only if
  the start command runs `main.py` with Python, or a script that passes its arguments on to `main.py` (`%*` in a `.bat` file, `"$@"` in
  a `.sh` file). The start script that localm itself can create does; the `run_nvidia_gpu.bat` of the portable ComfyUI does not.

  If localm cannot tell your ComfyUI, it says so under the choice and when you save the setting. If you start ComfyUI yourself, it does
  not find the files. Until localm has started it once, localm says that after each download.
- **`link`:** localm puts a small folder, `localm_model_paths`, into `custom_nodes` of your ComfyUI. ComfyUI reads localm's folders
  through it at every start, unless custom nodes are switched off. Another choice, another ComfyUI folder or uninstalling localm
  removes it again. If it cannot be written, or your ComfyUI folder is on the network, the setting is not saved and localm says why.

A ComfyUI on another computer cannot read localm's folder, neither with `localm` nor with `link`. For it, localm offers no link, and only
`comfyui` helps.

With `localm`, if your ComfyUI would not find a file, localm asks before the download, on the page and in a terminal: add the link, save
into ComfyUI, or download it all the same. The first two change the setting for later downloads too.

A download that nobody watches, in a script or through MCP, goes to localm's folder and says that ComfyUI does not
find it. With an API key that is not the owner's, the page offers only the download, and asks nothing about a file that is there already.

A file that your ComfyUI has already, in the folder for its type or anywhere below it, is not downloaded again. localm compares its
checksum. If CivitAI lists none, name and size have to match, and localm says so and does not add the file to the model list.

If only localm's folder has the file, localm says so and offers the link or a second download into your ComfyUI. If you cancel, it stays
as it is. With `comfyui` it is downloaded into your ComfyUI without a question. localm copies no file between
the two folders. What a workflow download puts into localm's folder is on the model list, so you can see and remove it there.

With `localm` or `link`, ComfyUI also gets the folders of the models you added to localm yourself, as they were when localm last
started it or you last changed these settings. Files that are already in your ComfyUI stay there.

If the folder you set has ComfyUI in a `ComfyUI` folder, as the portable package does, downloads go to the `models` folder in there,
the one ComfyUI always lists. A `models` folder beside it stays as it is, and localm still finds the models in it.

A model from CivitAI goes to the ComfyUI that images use. All of this is about your own ComfyUI, not
[localm's own](managed-comfyui.md).

## Copies that ComfyUI keeps

ComfyUI saves its own copy of everything it makes. Normally localm leaves that copy alone.

In privacy mode, or with **Remove ComfyUI's copy after generating** on, localm removes it, along with the input picture. For this it must
know the output folder. If yours is not `output` inside the ComfyUI folder, set `comfy_output_dir`.

If a copy cannot be removed in privacy mode, the job fails with "Output withheld" and localm keeps no file. See [privacy](privacy.md).

## Image options with ComfyUI

The options of [`localm image`](native-image.md) work here too, with these differences for the workflow localm brings:

- **CFG** only counts together with a negative prompt. Its default is then 3.5.
- **Guidance** always counts. Its default is 3.5.
- **LoRA** takes the file name of one LoRA in ComfyUI's `loras` folder.
- An input image sets the size of the result. `--size` together with `--image` is refused.
- Steps, clip skip, sampler, scheduler, batch count, hires fix, masks, reference images, ControlNet, embeddings and **Upscale** are not
  available. Set such things in the workflow.

## Use it from a program

`POST /api/imagine`, `POST /api/music` and `POST /api/video` take these fields for ComfyUI:

| Field | Value |
|---|---|
| `images` | Up to 8 files: `{"Pose ref": "FILE"}`. The key is the title or number of the loader node, or `start_image` or `end_image`. |
| `workflow_inputs` | Up to 64 settings: `{"6": {"shift": 8}}`. The first key is the number of the node. |
| `model_overrides` | Model files: `{"12": {"unet_name": "FILE"}}` |
| `lora_name` | Images only: the file name of a LoRA in ComfyUI's `loras` folder |
| `lora_strength_model`, `lora_strength_clip` | Images only: its strengths. Defaults 1 and 0.5. |

- Files must be ones you uploaded or made with localm.
- If a field sets the same thing as a normal option, such as `steps`, the normal option wins.
- `GET /api/imagine/comfy-inputs`, `/api/music/comfy-inputs` and `/api/video/comfy-inputs` list what the workflow takes.

With a key that is not the owner's, `workflow_inputs` takes prompt text and the usual size and sampling settings. Model files, paths
and on/off switches are refused.

## If it does not work

| What you see | What to do |
|---|---|
| "ComfyUI is not reachable" | Set `comfy_workdir`, or start ComfyUI yourself and check the address |
| ComfyUI does not come up in time | The first start can take minutes. Raise `comfy_launch_timeout`. The message shows the last lines of ComfyUI's output. |
| "ComfyUI accepted the request but returned no prompt_id" | Look at ComfyUI's own window. Usually a model file is missing or ComfyUI is too old for the workflow. |
| "ComfyUI rejected the workflow" | The message names the node. Usually a model file is missing. |
| A music job fails with `__func__` in the message | Update ComfyUI, or turn on `comfy_func_shim`, which works around the fault in a ComfyUI that localm starts |
| A job stops after 30 minutes (images, music) or 60 minutes (video) | That is the limit. Use fewer steps or a shorter clip. |
