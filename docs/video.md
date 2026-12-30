# Make videos

LocaLM makes short video clips (MP4) from text or from a picture. Video is the slowest thing it can make. A clip takes minutes to hours
even on a graphics card, so start with short ones.

It uses its own engine, [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), or ComfyUI.

## Your first clip

Video is a plugin that you install once. On the **Plugins** page, install **video**, or run:

```bash
localm plugin install video
```

Then open **Video**, type a prompt, set **Duration** to 2, and press **Generate**. localm offers to download the
models it needs.

In a terminal, download the three files first:

```bash
localm pull Comfy-Org/Wan-2.1:split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors --type diffusion-unet
localm pull Comfy-Org/Wan-2.1:split_files/vae/wan_2.1_vae.safetensors --type vae
localm pull city96/umt5-xxl-encoder-gguf:umt5-xxl-encoder-Q4_K_M.gguf --type text-encoder
localm video "a red fox running through snow, tracking shot" -d 2 -o fox.mp4
```

In a chat, on the page or in `localm run`, type `/generate-video` and the prompt. This makes a 5 second clip.

### What is downloaded

The starter model is Wan 2.1 1.3B, which makes 832x480 clips from text. Its three files take about 6.3 GB. The first clip also
downloads the engine, unless you already have it from [images](native-image.md): 20 MB to 1 GB, depending on your graphics card.

## Get a good clip

- **Describe the motion.** "a fox" often gives a still picture. "a fox running, camera tracking low" gives movement.
- **Keep the model's resolution.** Quality drops sharply below it. To save time, make the clip shorter or use fewer steps.
- **Leave FPS empty.** localm then uses the frame rate the model is made for: 16 for Wan 2.1 and Wan 2.2 A14B, 24 for Wan 2.2 5B and
  HunyuanVideo. With another rate, movement looks too fast or too slow.
- **Try short, then long.** Work out the prompt with short clips before you make the long one.
- **Prefer ROCm or CUDA to Vulkan.** With Vulkan, localm refuses clips that would keep the card busy for too long at a time.

## Options

| On the page | `localm video` | What it does | Default |
|---|---|---|---|
| Prompt | the text | Subject, motion, camera, light | - |
| Negative prompt | `--negative` | What to avoid | Blur, watermarks and similar, for the starter model and ComfyUI |
| Duration | `-d` | 0.1 to 20 seconds | 5 |
| FPS | `--fps` | Frames per second, up to 60 | The model's own; with ComfyUI the workflow's own |
| Width, Height | `--width`, `--height` | Multiples of 16. Built-in engine: 64 to 1920. | The model's own |
| Start image | `--image` | The first frame | - |
| End image | `--end-image` | The last frame | - |
| Seed | `--seed` | The same seed and settings give the same clip | Random |
| Steps | `--steps` | 1 to 200 | 30 |
| CFG | `--cfg` | How closely to follow the prompt | The model's own |
| LoRAs | - | Up to 8 installed LoRAs, each with a strength | - |
| Sampler, Scheduler, Flow shift | - | Built-in engine only | The model's own |

Video models need 5, 9, 13 and so on frames (a multiple of 4, plus 1), so localm rounds the length. The built-in engine makes at most
241 frames per clip, which is 10 seconds at 24 FPS or 15 at 16.

**Enhance prompt** asks your chat model to add motion and camera wording to a short idea.

## Start or end with a picture

```bash
localm video "waves rolling in at dusk" --image beach.png -o beach.mp4
localm video "day turns to night" --image day.png --end-image night.png -o day.mp4
```

The starter model makes clips from text only, and refuses both pictures.

- A start image needs an image-to-video model, such as Wan 2.1 I2V, Wan 2.2 I2V A14B or Wan 2.2 TI2V 5B.
- An end image works with Wan 2.1 I2V and FLF2V, Wan 2.2 I2V A14B, Hunyuan Video, LTX-AV and MiniMax-H3.
- Wan 2.2 TI2V 5B takes an end image only together with a start image.

On the page, enter the file name of a picture you made on the Images page, or of one you uploaded under Settings > System > Upload
files. It is resized to the size of the clip.

## Use another model

Download a video model as `.gguf` or `.safetensors`, then pick it under **Model** on the Video page:

```bash
localm pull OWNER/REPO:FILE --type diffusion-unet
```

localm finds the text encoder, VAE and vision encoder for Wan models among your installed models and offers missing ones as a
download. The chat on the page uses the model you picked there. For `localm video` and the chat in `localm run`, set it as the default:

```bash
localm plugin config video native_model NAME
```

### Wan 2.2 A14B: two files

This model comes in two halves, high noise and low noise. In Settings > Media > Video, set:

| Setting | Key | Value |
|---|---|---|
| Native model | `native_model` | The low-noise half |
| Native high-noise model | `native_high_noise_model` | The high-noise half |
| Native high-noise boundary | `native_moe_boundary` | When the low-noise half takes over. Empty means 0.875. |

To switch after a number of steps instead, set **High-noise steps** under **Advanced** on the page. A LoRA can be applied to one half
only, with the selector beside it.

Use GGUF files, such as those in `QuantStack/Wan2.2-I2V-A14B-GGUF`. The built-in engine cannot read a high-noise half made for ComfyUI.

## Where your clips go

| Started from | Kept in |
|---|---|
| The Video page, a chat | **History** on the Video page (`gui_video` in the [data folder](data.md)) |
| `localm video` | The file you name with `-o`, otherwise `video_<date>_<time>_<random>.mp4` in the current folder |

In privacy mode, the default, clips are not kept. The page lists them below the result instead of in **History** and deletes them
when localm stops, so download or move the ones you want. `localm video` without `-o` asks whether to save the result. See [privacy](privacy.md).

In the other modes, a `.json` file with the prompt and settings is saved next to each clip.

## With ComfyUI

localm uses ComfyUI if you have one set up. [Make images](native-image.md) explains how it decides and how to choose. The setting for
video is **Generation backend** (Advanced view) in Settings > Media > Video.

The ComfyUI workflow uses Wan 2.2 TI2V 5B, which takes text, or a start picture and text. It makes 1280x704 clips at 24 FPS, and 5
seconds is its natural length. The Video page offers to download missing files into the right folder:

| File | Size | Folder in ComfyUI |
|---|---|---|
| `wan2.2_ti2v_5B_fp16.safetensors` | 10 GB | `models/diffusion_models` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.7 GB | `models/text_encoders` |
| `wan2.2_vae.safetensors` | 1.4 GB | `models/vae` |

To use other files or your own workflow, see [use your own ComfyUI](flux-setup.md).

## Settings

In Settings > Media > Video, or with `localm plugin config video KEY VALUE`:

| Setting | Key | Default |
|---|---|---|
| Generation backend | `backend` | `auto` |
| Native model | `native_model` | Wan 2.1 1.3B, once downloaded |
| Native runtime | `native_runtime` | `auto`. Also `cpu`, `vulkan`, `cuda`, `rocm`, `metal`. |
| Native sampling steps, CFG scale, flow shift, sampler | `native_steps`, `native_cfg_scale`, `native_flow_shift`, `native_sample_method` | The model's own |
| Native VAE and encoders | `native_vae`, `native_t5xxl`, `native_llm`, `native_clip_vision` | Picked from your models |

[Make images](native-image.md) explains the engine builds and how the chat model makes room on the graphics card.

## Use it from a program

```bash
curl http://127.0.0.1:8642/api/video \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox running, tracking shot", "seconds": 2}'
```

This starts a job and returns its id. The routes always need a [key](security.md) with the `video` scope, on this computer too.
`localm key generate` makes one that has every scope.

| Request | What it does |
|---|---|
| `GET /api/jobs/{job_id}/events` | Follow the job |
| `GET /api/video/history` | List your newest 100 clips |
| `GET /api/video/file/{name}` | Get a clip. `DELETE` removes it. |
| `POST /api/video/file/{name}/move`, `/rename` | `{"dest": "FOLDER"}`, `{"new_name": "NAME"}` |

Fields of `POST /api/video`, all optional except `prompt`:

| Field | Value |
|---|---|
| `prompt`, `negative_prompt` | Text |
| `seconds`, `fps`, `width`, `height`, `seed`, `steps`, `cfg` | Numbers, as in [Options](#options) |
| `input_image`, `end_image` | Path of an uploaded or generated picture |
| `loras` | Up to 8: `[{"name": "NAME", "strength": 0.8, "stage": "both"}]`. `stage` is `high` or `low` for one half of a two-file model. |
| `sample_method`, `scheduler`, `flow_shift`, `high_noise_steps` | Built-in engine only |
| `native_models` | Models for this clip: `model`, `high_noise_model`, `t5xxl`, `llm`, `clip_vision`, `vae` |
| `images`, `workflow_inputs`, `model_overrides` | For [ComfyUI workflows](flux-setup.md) |

## If a clip fails

| What you see | What to do |
|---|---|
| Smeared, washed-out picture | Go back to the model's own resolution and steps |
| Hardly any movement | Describe the motion, and raise CFG a little |
| Out of memory | Make the clip shorter, and close other programs that use the graphics card |
| "Writing the video needs PyAV" | You installed localm with pip. Run `pip install "localm[voice]"`. |
| A ComfyUI job stops after 60 minutes | That is the limit. Make the clip shorter or use fewer steps. |
| ComfyUI does not start | See [use your own ComfyUI](flux-setup.md) |
