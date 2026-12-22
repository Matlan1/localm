# Video generation

localm generates short video clips (MP4, h264) with one of two backends: its built-in native backend (stable-diffusion.cpp, see [Native backend](#native-backend-no-comfyui)) or the same local ComfyUI server it uses for images and music, described in the rest of this page. The committed workflow template runs the public **Wan 2.2 TI2V 5B** stack - text-to-video by default, image-to-video when you provide a start picture. With ComfyUI on this machine (the default `http://127.0.0.1:8188`), nothing leaves it and the one-time model download is the only network access. If you point `comfy_api_url` at another host, every request goes there over plain HTTP: the prompt, the negative prompt and any start picture.

## What you get

Four surfaces: the **Video page** in the GUI, the `localm video` **CLI**, the `/generate-video` **chat** command, and the `POST /api/video` HTTP **API**. See [Usage](#usage) below for each. Generated clips are stored in the localm data directory at `gui_video/`; in privacy mode they are held only while localm runs (see [Privacy](#privacy)).

## Native backend (no ComfyUI)

Video can also run on localm's built-in native backend, the same stable-diffusion.cpp
worker that generates images (see [native-image.md](native-image.md)). Settings > Media > Video >
**Generation backend** picks `auto` (ComfyUI when it is set up, otherwise native),
`native` or `comfy`; the Video page, `POST /api/video`, `localm video` and the chat
`/generate-video` command all follow it.

The recommended native model is **Wan2.1 T2V 1.3B**, which needs three files (about
6.3 GB in total):

```bash
localm pull Comfy-Org/Wan-2.1:split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors --type diffusion-unet
localm pull Comfy-Org/Wan-2.1:split_files/vae/wan_2.1_vae.safetensors --type vae
localm pull city96/umt5-xxl-encoder-gguf:umt5-xxl-encoder-Q4_K_M.gguf --type text-encoder
```

With nothing set up yet, Generate on the Video page offers to download the three files.
With those registered and **Native model** left blank, the native backend uses them with
their recommended settings (832x480, 30 steps, CFG 6, flow shift 3). Any video model
stable-diffusion.cpp supports can be picked instead, in the **Model** dropdown on the Video
page or as **Native model** in Settings. A Wan model is recognised from the file and gets its
umt5-xxl text encoder, its VAE and, for image-to-video, the clip_vision_h encoder from your
registered models; **Native T5-XXL text encoder**, **Native VAE** and **Native CLIP vision
encoder** (or the page's dropdowns) override the pick, and a missing part is offered as a
download. These part fields also replace the matching part of the recommended set when
**Native model** is blank. Registered LoRAs can be added with a strength each.
A start image needs an image-to-video model (Wan I2V, FLF2V or TI2V); a text-to-video model
such as the recommended one refuses it with a reason rather than ignoring it. An end image
(the clip's last frame: the End image field, `end_image` in the API, `--end-image` on the
command line) is used by Wan 2.1 FLF2V and I2V, Wan 2.2 I2V A14B, Hunyuan Video, LTX-AV and
MiniMax-H3, and by Wan 2.2 TI2V 5B together with a start image; any other model refuses it
by name.

A Wan 2.2 A14B model comes as two halves, high noise and low noise. Set the low-noise half
as **Native model** and the high-noise half as **Native high-noise model**: the high-noise
half runs the first steps and the low-noise half takes over below the noise level set in
**Native high-noise boundary** (blank uses stable-diffusion.cpp's 0.875). **High-noise steps**
(under Advanced on the Video page, `high_noise_steps` in the API) sets instead how many of the
steps the high-noise half runs, the way a ComfyUI workflow splits them between its two samplers;
when both are set the step count decides, and the job output says which one did. Both files must be
halves of the same model, or the job is refused with both names; a single half runs alone
with a note. The two halves look alike to localm, so the slot decides which runs first; when
their file names say the opposite halves, the model preview and the job output note that they
look swapped. stable-diffusion.cpp loads the high-noise half only from a file with plain
weight names, such as the Wan 2.2 A14B GGUF files; a ComfyUI-style file whose weights are
named `model.diffusion_model....` is refused with that reason (it works with the ComfyUI
backend).

Measured on a 16 GB RX 6900 XT with the ROCm runtime: Wan2.1 T2V 1.3B at 832x480, 33
frames (2 s at 16 fps) and 30 steps took about 9 s per step and 7 minutes in total,
including loading the model and decoding the frames. The Vulkan runtime on the same card
took about 165 s per step at that size (small clips such as 480x272 run at a few seconds
per step), so prefer the ROCm or CUDA runtime for video where one is available; **Native
runtime** `auto` already picks it.
On Windows a native video load gets the same free-VRAM budget as a native image load, and
the same retry without it when the budget is too small to run the model (see
[Native image](native-image.md)), so VRAM other programs hold no longer slows it down
silently.

Frame counts are snapped to 4k+1 like the ComfyUI path; the native backend makes at most
241 frames per clip and refuses a longer request with a reason. Width and height must
be multiples of 16, from 64 to 1920. The clip is written as H.264 MP4 with PyAV (installed
with the `voice` extra, which the installers include); a model that also returns audio
gets an AAC track. Progress shows each sampling step, Stop cancels a running
load or generation, and the chat model is unloaded and reloaded around the job as for
native images. Model paths are owner-only settings; network and device paths are
refused. Workflow model picks and per-component GPU placement are ComfyUI-only and are
refused by the native backend with a reason.

## Expect slow render times - timing examples

Video is the **slowest and most VRAM-hungry generator** in localm. Unlike ACE-Step music (arbitrary length), a video model attends over all frames at once, so VRAM and time grow with frame count.

**Measured on a 16 GB RDNA2 card (RX 6900 XT, native ROCm, no flash attention), not independently re-verified since:**

- **1 second at 1280x704, 20 steps: ~7.5 minutes end to end** (~13.5 s per sampler step + ~3 minutes of model loading). Queue this when you can step away. Note: the current template default is **30** steps (`localm/video_gen/comfy.py`'s `generate_video`), not 20 - at the same per-step cost this scales to roughly ~10 minutes for 1 second at the default step count, but that number is arithmetic from the measurement above, not a fresh benchmark.
- A full 5 s clip at 30 steps (the default) is an **hours-scale job** on this class of hardware - consider batch-generating multiple variations overnight or on a faster GPU.
- Sampling cost grows super-linearly with frame count; 8+ second clips lose coherence and should be treated as experimental.

The default poll timeout is 60 minutes; very long/large clips on slow cards can exceed it. In the Python API, pass a larger `max_poll_seconds` to adjust. Shorter clips always finish faster.

## Specifications

**~5 seconds is the native clip length** (121 frames at 24 fps). Quality is best there. Longer clips (the API accepts up to 20 s) cost VRAM and time linearly and lose coherence.

**Wan requires a 4k+1 frame count.** The requested duration is snapped to the nearest valid count automatically. At 24 fps:
- 1 s = 25 frames
- 3 s = 73 frames
- 5 s = 121 frames (native)
- 10 s = 241 frames

**Render at the native resolution (1280x704).** The 5B was trained at 720p. Resolution is not a speed dial - well below native, output collapses into washed-out smears rather than a "faster preview". Iterate by shortening the clip and lowering steps instead, then re-render the keeper at full length with the same `--seed`. Width and height are free integers (any multiple of 16 works and nothing is enforced); these are illustrative, not a fixed preset list:

- **1280x704** (recommended - native)
- 1024x576 (not recommended - quality drops sharply)
- 768x432 (mush)

## Model files

The template expects the public Comfy-Org repackaged files (ComfyUI v0.3.46+ has the Wan 2.2 nodes built in). Download from `https://huggingface.co/Comfy-Org/Wan-2.2` into ComfyUI's model directories:

| File | ComfyUI directory |
|---|---|
| `wan2.2_ti2v_5B_fp16.safetensors` (~10 GB) | `models/diffusion_models/` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (~6 GB) | `models/text_encoders/` |
| `wan2.2_vae.safetensors` (~1.4 GB) | `models/vae/` |

In the GUI you do not have to fetch these by hand: when you press Generate and one is missing, localm offers to download it into the right folder.

The fp16 encoder (`umt5_xxl_fp16.safetensors`, ~11 GB) also works but uses more VRAM; prefer the fp8_scaled file. A different encoder filename needs a custom workflow (see [Using your own workflow](#using-your-own-workflow), below).

## Usage

### GUI

The **Video** page has the full form (prompt, negative, duration, fps, resolution, seed, steps, CFG, optional start and end image), a streamed job log, an inline player, and a history with play, move-to-folder, and delete actions. The End image field is for first-last-frame workflows; it is disabled with a note when the active workflow has no end image input, and on the native backend until it supports one. While ComfyUI cannot be asked and the workflow file alone does not show such an input, the field stays usable and says that ComfyUI must run to know. With ComfyUI, a **Workflow inputs** panel lists every other image, audio or video input of the active workflow by its title and what it feeds, and **Add field** picks any other setting of the workflow (a shift, a sampler, a frame count) to show and change; the fields you add are kept for that workflow.

### Chat

`/generate-video <prompt>` generates a default ~5 s clip inline and attaches a player to the conversation.

### CLI

```bash
localm video "a red fox running through fresh snow, low tracking shot"
localm video "waves rolling in at dusk" --image beach.png        # image-to-video
localm video "day turns to night" --image day.png --end-image night.png   # first and last frame
localm video "a dancer" --input "Pose ref=pose.png" --set 6.shift=8      # a workflow's own input and field
localm video "city timelapse" -d 1 --steps 20 --seed 7   # quick iteration (~7 min)
localm video "gentle ocean waves" --width 1280 --height 704      # explicit resolution
localm video "a fox running, camera tracking low" --cfg 6.0      # follow the prompt harder
```

See the [CLI Reference](cli.md) for the full command syntax and options.

### API

`POST /api/video` accepts prompt, negative_prompt, seconds, fps, width, height, seed, steps, cfg, input_image and end_image (and, for the native backend, `high_noise_steps`: how many of the steps the high-noise model of a two-model job runs), and returns a job id. `loras` (`[{"name", "strength", "stage"}]`, registered LoRAs) work on both backends: with ComfyUI each gets a LoRA loader after the workflow's diffusion model loader, and ComfyUI must list the LoRA file (the managed ComfyUI lists every registered LoRA). `stage` (`both`, the default, `high` or `low`) picks the model of a two-model Wan 2.2 A14B job a LoRA goes to: in a ComfyUI workflow the first sampler's model is the high-noise one and the last sampler's the low-noise one, natively the Native high-noise model and the native model; a one-model job refuses `high` and `low`. The Video page shows the LoRA rows, each with its stage, on both backends. With ComfyUI it also takes `images` (a file for any of the workflow's own inputs, keyed by the input's title, its node id, or `start_image` / `end_image`) and `workflow_inputs` (`{"<node id>": {"<input>": value}}`, checked against ComfyUI's own node list). Where a request option and a workflow field set the same input (the frame count, steps, the seed), the request option wins and the job output names the field it replaced; the workflow's prompt fields are set with prompt and negative_prompt, not as fields. A key without owner rights may set only these fields: a width, height, frame count, batch, step count, duration or frame rate within the request's own limits (or the workflow's own larger value); a seed, CFG, denoise, shift, guidance or strength; a sampler or scheduler choice; and a text encoder's prompt text. Every other field is the owner's. File paths must be in the uploads folder or a media gallery. `GET /api/video/comfy-inputs` lists the active workflow's inputs and fields. With `?live=0` it answers from the workflow file alone, without asking ComfyUI, and `fields` is null.

```bash
# Start a generation (returns job_id)
curl -X POST http://127.0.0.1:8642/api/video \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox running", "seconds": 5, "steps": 30}'

# Stream job progress
curl http://127.0.0.1:8642/api/jobs/{job_id}/events

# List all generated clips
curl http://127.0.0.1:8642/api/video/history

# Download a clip
curl -O http://127.0.0.1:8642/api/video/file/{name}

# Delete a clip (and sidecar metadata)
curl -X DELETE http://127.0.0.1:8642/api/video/file/{name}

# Move a clip to a folder
curl -X POST http://127.0.0.1:8642/api/video/file/{name}/move \
  -H "Content-Type: application/json" \
  -d '{"dest": "/path/to/folder"}'
```

Prompt tip: **motion verbs matter**. "a fox" tends to produce a near-static shot; "a fox running, camera tracking low" produces motion.

## Retrieving results

Generated clips are stored at `<data dir>/gui_video/` as MP4 files, each with an optional `.json` sidecar (see [Privacy](#privacy)).

**Via the GUI Video page:** the history shows all clips with their metadata, and you can play, download, move to a folder, or delete them inline.

**Via the API:** `GET /api/video/history` lists clips as JSON with filenames, metadata, file sizes, and modification times; `GET /api/video/file/{name}` serves the clip. The newest 100 clips are kept in the history.

**Via the CLI:** generated clips are saved to your specified output path (or `video_<timestamp>.mp4` by default in the current directory; in privacy mode you are asked first) and are not moved to `gui_video/`.

## VRAM handover

**On the GUI Video page, the `/generate-video` chat command, and a direct `POST /api/video` call** (all three go through the same background job): the chat model is unloaded before the workflow is queued, and once the job finishes - whether it succeeded, failed, or was cancelled - ComfyUI is asked to release its models (`/free`) and the chat model reloads.

**The `localm video` CLI does not do this on its own.** It talks to ComfyUI directly and has no server to hand the chat model back to unless you set the `LOCALM_URL` environment variable to a running localm server, as its address (`http://127.0.0.1:8642`) or its API base (`http://127.0.0.1:8642/v1`). The command authenticates with an API key it can read (`LOCALM_API_KEY`, or the key saved in the same data folder), or, for a server with no API key started from the same data folder, with that server's own instance token when `LOCALM_URL` uses the address the server registered (for example `127.0.0.1`, not `localhost`). When the server refuses or cannot be reached, the command prints one line naming the reason (for example `HTTP 403`) and generates with the chat model still loaded. Without a working `LOCALM_URL`, `localm video` never unloads or reloads anything, and a co-running chat model stays resident in VRAM alongside ComfyUI's.

If ComfyUI is not running, the job tells you how to start it - or starts it automatically when `comfy_launch_cmd` is set in the config. Interrupting a CLI generation with Ctrl-C tells ComfyUI to abort the render and free its VRAM instead of leaving it running.

## Using your own workflow

The **Workflow** card on the Video page is the current way to do this: export your graph from ComfyUI (Save -> API format), upload it there, and select it - or keep the built-in default. The same is available from the CLI, and works fully offline:

```bash
localm comfy workflow add video my_wan.json --use   # upload and select it
localm comfy workflow list video                    # see what is uploaded and active
localm comfy workflow use video --clear             # back to the built-in default
```

Either way, uploaded workflows are stored per-plugin under the localm data directory (`workflows/video/`), which models you run stays private, and the choice survives a self-update (the `localm/` package directory is whole-tree-replaced on update; the data directory is not). Whatever is selected governs `localm video` too, not just the GUI.

Parameters are injected by role, so node ids do not matter. The graph needs a sampler (`KSampler`, `KSamplerAdvanced` or `SamplerCustom*`). localm follows it back to the text encoders through conditioning nodes such as `WanFirstLastFrameToVideo`, `WanImageToVideo`, ControlNet and guider nodes, and writes the prompt and negative prompt there; steps, CFG and seed go to every sampler of a multi-stage chain (a two-stage Wan 2.2 workflow keeps its hand-over step, scaled to the new step count); frames, width and height go to the latent node; fps to `CreateVideo`. Each image, audio or video loader of the workflow gets its own file: the start and end images go to the loaders that feed `start_image` and `end_image`, directly or through a resize node, and any other loader is filled by its title from the Workflow inputs panel, `images` or `--input`. A loader left on ComfyUI's sample file (`example.png`) is refused with its name instead of running on the sample picture. The Settings model weight dtype applies to a `UNETLoader`; a workflow that loads its model another way (a GGUF loader) keeps its own precision, and the job says so.

The older `wan_workflow_local.json` file dropped next to `localm/video_gen/wan_workflow.json` still works for a from-source checkout (it is gitignored) but is superseded by the Workflow card above: on first load, any existing override there is migrated into the new per-plugin store automatically, keeping it selected and preserving your current setup. There is no equivalent path inside a `pip install localm` (no reachable `localm/video_gen/` folder to write into) - use the Workflow card above instead.

## Picking models per slot

The Video page shows a **Models** panel for the active workflow: one dropdown per
model file the workflow uses, labeled by the role it fills (diffusion model,
text encoder, VAE) rather than the raw ComfyUI field name. A slot whose file is
not installed in ComfyUI is called out, and a model of that kind you already have
registered in localm but ComfyUI is not offering gets a note saying where to move
it. With ComfyUI unreachable the panel falls back to listing what the workflow
needs and which of your registered models could fill each slot, instead of going
blank.

## Privacy

In privacy mode (the default) no `<clip>.mp4.json` sidecar is written. The prompt that ComfyUI embeds in the clip's own metadata is stripped in every mode, so the sidecar is the only file that records it. The clip itself is not kept either, unless `privacy_keep` lists `media`: it can be played, downloaded and moved while localm runs and is then removed ([docs/privacy.md](privacy.md), "Generated images, music and video"). Privacy mode also forces removal of ComfyUI's own on-disk copy of the clip (and any uploaded image-to-video source) - but that removal needs localm to be able to locate ComfyUI's output folder (localm's own ComfyUI's `output` folder when that is the one in use, else the `comfy_output_dir` setting, or a derived `<comfy_workdir>/output`), and it deletes a file only when its content is what the job produced; otherwise the clip is withheld ("Output withheld") and localm keeps no file of it, instead of silently claiming the copy was removed. Outside privacy mode, the same cleanup is opt-in via the `comfy_delete_outputs` setting (default off, so ComfyUI's own gallery keeps its copy). In `log`/`full` modes the sidecar records prompt, seed, and settings so a clip can be reproduced (`seed` is also shown in the success message either way).

## Troubleshooting

**"returned no prompt_id"** - almost always missing model files (check the ComfyUI console) or a ComfyUI older than v0.3.46 (no Wan 2.2 nodes). Make sure the three model files are present in ComfyUI's model directories and readable.

**Washed-out, smeared, unrecognisable output** - the resolution is below native 1280x704 and/or you have too few steps. Render at native with 20+ steps and shorten the clip to save time instead (see [Specifications](#specifications)).

**Out of VRAM during sampling** - shorten the clip (fewer frames) or close other GPU users. Don't drop resolution below native to save memory - quality collapses (see above). If you have a card with 8-12 GB VRAM, consider starting with 3 s clips and 20 steps.

**"Ran out of memory when regular VAE decoding"** in the ComfyUI console - normal on 16 GB at 720p; ComfyUI automatically retries with tiled decoding and the clip comes out fine. If it keeps failing, the clip is too long for your VRAM; shorten it or reduce steps.

**Static output** - add explicit motion verbs to the prompt (see the prompt tip above). Raise CFG slightly (5.0 to 6.0) to make the model follow the prompt harder; at very high CFG (8+) output becomes erratic.

**Job times out** - the default poll timeout is 60 minutes (see the timing section). Generate shorter clips, or in the Python API pass a larger `max_poll_seconds` (e.g. `max_poll_seconds=7200` for 2 hours).

**ComfyUI does not start** - check that `comfy_workdir` points at your ComfyUI folder (localm then runs the launcher script it finds there, or `main.py` with the folder's own `venv/`), or set `comfy_launch_cmd` to a full command line, e.g. `/path/to/ComfyUI/venv/bin/python /path/to/ComfyUI/main.py`. The GUI and CLI both auto-launch when configured. You can also start ComfyUI manually via `python main.py` in the ComfyUI directory; it prints its URL (default http://127.0.0.1:8188). Make sure the URL matches what localm expects in the config. To avoid managing ComfyUI yourself, you can let localm run its own managed instance instead (see [managed-comfyui.md](managed-comfyui.md)).
