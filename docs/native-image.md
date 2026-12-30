# Make images

LocaLM makes images from text on your own computer. It brings its own image engine,
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), so you need no other program. If you already use
ComfyUI, it can [use that instead](#built-in-engine-or-comfyui).

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Your first image

Images are a plugin that you install once. On the **Plugins** page, install **image**, or run:

```bash
localm plugin install image
```

Then open **Images**, type a prompt and press **Generate**. If you have no image model yet, localm offers to download a small one.

In a terminal, download that model first:

```bash
localm pull Green-Sky/SD-Turbo-GGUF:sd_turbo-f16-q8_0.gguf --type diffusion-unet
localm image "a red fox in snow, photographic" -o fox.png
```

In a chat, on the page or in `localm run`, type `/generate-image a red fox in snow`.

### What is downloaded

| Download | Size | When |
|---|---|---|
| SD-Turbo, the starter model | 2 GB | When you accept the offer or pull it |
| The engine for the processor, Vulkan or a Mac | 20 to 50 MB | With your first image |
| The engine for AMD (ROCm) | about 300 MB | With your first image |
| The engine for NVIDIA (CUDA) | about 1 GB | With your first image |

SD-Turbo is quick and makes 512x512 images. For better pictures, [pick a larger model](#use-a-better-model).

To install the engine ahead of time, or to see which one you have:

```bash
localm setup-sdcpp
localm setup-sdcpp --status
```

## Where your images go

| Started from | Kept in |
|---|---|
| The Images page, a chat | **History** on the Images page (`gui_images` in the [data folder](data.md)) |
| `localm image` | The file you name with `-o`, otherwise `image_<date>_<time>_<random>.png` in the current folder |

In privacy mode, the default, images are not kept. The page lists them below the result instead of in **History** and deletes them
when localm stops, so download or move the ones you want. `localm image` without `-o` asks whether to save the result. In `localm run`, `/save-media` keeps the last one.

To keep generated images, music and videos in privacy mode too:

```bash
localm config privacy_keep media
```

[Privacy](privacy.md) has the details. In the other modes, a `.json` file with the prompt and settings is saved next to each image.

## Use a better model

The easiest way is a ready-made workflow. On the Images page, under **Workflow**, choose **FLUX.1 schnell** and press **Apply**.
localm offers to download the four files it needs, about 12 GB together. [Saved workflows](native-workflows.md) explains that card.

You can also download any model in the table below, as `.gguf` or `.safetensors`:

```bash
localm pull OWNER/REPO:FILE --type diffusion-unet
```

Then pick it under **Model** on the Images page. The chat on the page uses this choice too. For `localm image` and the chat in
`localm run`, set it as the default:

```bash
localm plugin config image native_model NAME
```

Most of these files hold only the image model itself. It also needs text encoders, which read the prompt, and a VAE, which produces
the final picture. localm picks fitting ones from your installed models and offers most missing ones as a download. A full checkpoint
has them built in.

| Model family | Also needs | Steps | CFG | Size |
|---|---|---|---|---|
| Stable Diffusion 1.x | CLIP-L, VAE | 25 | 7 | 512x512 |
| Stable Diffusion 2.x | OpenCLIP-H, VAE | 25 | 7 | 768x768 |
| SDXL | CLIP-L, CLIP-G, VAE | 25 (SDXL-Turbo: 4) | 6 (SDXL-Turbo: 1) | 1024x1024 (SDXL-Turbo: 512x512) |
| SD3 | CLIP-L, CLIP-G, T5-XXL, VAE | 28 (3.5 Large Turbo: 4) | 4.5 (3.5 Large Turbo: 1) | 1024x1024 |
| FLUX.1 | CLIP-L, T5-XXL, VAE | 20 (schnell: 4) | 1 | 1024x1024 |
| FLUX.2 | LLM, VAE | 28 (klein: 4, klein base: 50) | 1 (klein base: 4) | 1024x1024 |
| Chroma | T5-XXL, VAE | 26 | 4 | 1024x1024 |
| Qwen-Image | LLM (Qwen2.5-VL 7B), VAE | 20 | 2.5 | 1024x1024 |
| [Qwen-Image 2.1](#qwen-image-21) | LLM (Qwen3-VL 8B), VAE | 40 | 6 | 1024x1024 |
| Z-Image | LLM (Qwen3 4B), VAE | 28 (Turbo and other versions: 9) | 4 (Turbo and other versions: 1) | 1024x1024 |
| Ovis-Image | LLM, VAE | 20 | 5 | 1024x1024 |
| Anima | LLM, VAE | 30 | 4 | 1024x1024 |
| ERNIE-Image | LLM, VAE | 20 (Turbo: 8) | 4 (Turbo: 1) | 1024x1024 |

Steps, CFG and size are what localm uses when you set nothing. Some fast and full models can only be told apart by the name of the
file, so keep the name you downloaded it under. A Lightning or Hyper model with a number of steps in its name gets that many steps
at CFG 1.

### Qwen-Image 2.1

The parts of the older Qwen-Image do not fit this model. After you pick a Qwen-Image 2.1 file, such as one from
`leejet/Qwen-Image-2.1-GGUF`, localm offers the first two parts. The third is only needed to edit pictures.

```bash
localm pull Qwen/Qwen3-VL-8B-Instruct-GGUF:Qwen3VL-8B-Instruct-Q4_K_M.gguf --type text-encoder
localm pull Comfy-Org/Qwen-Image-2.1:vae/qwen_image_2.1_vae_bf16.safetensors --type vae
localm pull Qwen/Qwen3-VL-8B-Instruct-GGUF:mmproj-Qwen3VL-8B-Instruct-F16.gguf --type mmproj
```

## Options

Leave a field empty to use the model's own value. Most are under **Advanced** on the page.

| On the page | `localm image` | What it does |
|---|---|---|
| Negative prompt | `--negative` | What to keep out of the image. No effect at CFG 1. |
| CFG | `--cfg` | How closely to follow the prompt. Above 1, each step takes about twice as long. |
| Guidance | `--guidance` | The same idea for FLUX models. |
| Size | `--size 768x512` | 64 to 2048 pixels per side, in multiples of 8 |
| Seed | `--seed` | The same seed and settings give the same image. Random by default. |
| Input image | `--image` | Start from this picture |
| Denoise | `--denoise` | With an input image: 0 keeps it, 1 replaces it. Default 0.75. |
| LoRAs | `--lora NAME` | Up to 8 installed LoRAs, each with a strength. The command takes one. |
| Steps | - | 1 to 200 |
| Clip skip | - | 1 to 12 |
| Batch count | - | 1 to 16 images in one go, each with the next seed |
| Sampler, Scheduler | - | The method used for the steps |
| Hires fix | - | See [larger images](#make-an-image-larger) |

If CFG is 1 and you want a negative prompt, set CFG to about 3.

In the terminal, `--image` takes any picture. On the page, the input image must be one that localm made or that you uploaded: press
**use as input** in **History**, or upload a file under Settings > System > Upload files and enter its name.

**Enhance prompt** asks your chat model to turn a short idea into a full prompt that suits the image model. **Undo** brings yours back.

## Change a picture

These are on the Images page, under the input image. They need the built-in engine, except for the plain input image.

| To do this | Use | Works with |
|---|---|---|
| Make a variation of a picture | The input image, with a lower **Denoise** for smaller changes | Every model |
| Repaint a part (inpaint) | **Paint mask**: paint the part white. **Load image file** opens a picture from your disk. | Every model |
| Extend the picture (outpaint) | **Paint mask**, then **Extend canvas** | Every model |
| Edit by describing the change | **Reference images**, up to 4 | FLUX.1 Kontext, FLUX.2, Qwen-Image, Z-Image, Anima, instruct-pix2pix |
| Follow the outlines or pose of a picture | **ControlNet**, with a control image | Stable Diffusion 1.x, 2.x, SDXL |
| Use a trained word or style | **Embeddings**; its trigger word must be in the prompt or the negative prompt | Stable Diffusion 1.x, 2.x, SDXL |

ControlNet can turn a photo into outlines first: choose **edge map (canny)**. Its strength is 0.9 unless you change it.

ControlNets, embeddings and LoRAs must be installed with the right type:

```bash
localm pull OWNER/REPO:FILE --type controlnet      # or textual-inversion, or lora
```

For Qwen-Image editing, also install the vision file (`mmproj`) that belongs to its text encoder. Without it, Qwen-Image follows the
reference less closely, and Qwen-Image 2.1 refuses the job.

## Make an image larger

**Hires fix** makes the image, enlarges it and refines it in a second pass. Turn it on under **Advanced**. Empty fields use
values that suit the model:

| Field | Default | Range |
|---|---|---|
| Hires upscaler | Lanczos | Lanczos, nearest, six latent methods, or an upscaler model |
| Hires scale | 2 for 512-pixel models, 1.5 for larger ones | 1 to 4, at most 4096 pixels per side |
| Hires steps | The same as the image | 0 to 150 |
| Hires denoise | 0.35, or 0.55 with a latent method | 0.05 to 1 |

**Upscale** enlarges an image you already have. Open it in **History**. It needs an upscaler model, such as a RealESRGAN file:

```bash
localm pull OWNER/REPO:FILE --type upscaler
```

## Repeat or share the settings

- **reuse settings** on an image in History fills the form with its settings.
- **Import parameters from image** reads them from a file: the `.json` next to a localm image, or a PNG made with A1111, Forge or
  ComfyUI. A message names what could not be applied.

Images from localm carry no hidden data by default, so a shared file does not reveal your prompt. To store the prompt and settings
inside each PNG and import them from there, turn on **Embed generation parameters in the PNG** in Settings > Media > Image. This never
happens in privacy mode.

## Built-in engine or ComfyUI

**Generation backend** in Settings > Media > Image decides which engine is used. **Video** has the same setting, and **Music** calls
it **Music backend**.

| Value | What is used |
|---|---|
| `auto` (default) | ComfyUI if you have one set up, otherwise the built-in engine |
| `native` | Always the built-in engine |
| `comfy` | Always ComfyUI |

`auto` counts ComfyUI as set up if one of these is true:

- [localm's own ComfyUI](managed-comfyui.md) is installed and in use.
- A ComfyUI address, launch command or folder is in the settings, or `FLUX_API_URL` is set.
- A ComfyUI answers at the usual address, `http://127.0.0.1:8188`.

The choice applies to the page, the terminal, the chat, the API, the coding agent and MCP. The log of each job says which engine ran.
With `native` or `comfy`, a job that cannot run there fails with the reason.

```bash
localm plugin config image backend native
```

[Use your own ComfyUI](flux-setup.md) covers the other side.

### Which build of the engine

localm picks the build for your card. To choose another, set **Native runtime** (`native_runtime`).

| Graphics card | Windows | Linux |
|---|---|---|
| NVIDIA, GTX 10 series or newer | CUDA | Vulkan |
| AMD, RX 5000 or newer (Linux: also Vega) | ROCm or Vulkan | ROCm or Vulkan |
| Intel, and older cards | Vulkan | Vulkan |
| None | Processor | Processor |

Macs with Apple Silicon use Metal. There is no build for Intel Macs or for ARM computers with Windows or Linux.

ROCm needs libraries that come with [PyTorch for AMD](gpu-setup.md#huggingface-transformers-pytorch) or a system ROCm. If they are
missing, localm uses Vulkan. ROCm is worth the setup for large images: with Vulkan, the largest possible size can be lower.

## Memory and speed

The image model and your chat model share the graphics card. Two settings decide what happens. Images, video and music each have their
own, in Settings > Media or with `localm plugin config image KEY VALUE`:

| Setting | Key | Values |
|---|---|---|
| **Unload the chat model for pictures, music and video** | `swap_policy` | `auto` (default): unload the chat model only if the image model does not fit beside it. `always`: always unload it. `never`: leave it loaded. |
| **Reload chat model after generating** | `reload_after` | On (default): the chat model comes back after each job. Off: the image model stays loaded, which is faster for many images in a row. |

The image model is unloaded after 10 minutes without a job.

Close games and other programs that use video memory. A model that does not fit runs partly from normal memory, which is slower.

`localm image`, `localm music` and `localm video` do not touch the chat model of a running server. To let them unload it, set its
address. If the server needs a key, set `LOCALM_API_KEY` too.

```bash
export LOCALM_URL=http://127.0.0.1:8642          # Windows: $env:LOCALM_URL = "http://127.0.0.1:8642"
```

## Settings

In Settings > Media > Image, or with `localm plugin config image KEY VALUE`:

| Setting | Key | Default |
|---|---|---|
| Generation backend | `backend` | `auto` |
| Native model | `native_model` | SD-Turbo, once downloaded |
| Native runtime | `native_runtime` | `auto`. Also `cpu`, `vulkan`, `cuda`, `rocm`, `metal`. |
| Native sampling steps, CFG scale, sampler | `native_steps`, `native_cfg_scale`, `native_sample_method` | The model's own |
| Native VAE and text encoders | `native_vae`, `native_clip_l`, `native_clip_g`, `native_t5xxl`, `native_llm` | Picked from your models |
| Embed generation parameters in the PNG | `native_embed_params` | Off |

A model is given as its name in localm or as a file path. Network paths are refused. Only the owner can see or change the model
settings.

## Use it from a program

Programs written for OpenAI can use [`POST /v1/images/generations`](server-api.md). As long as you have made no key, it works without
one.

`POST /api/imagine` offers every option of the page. It starts a job and returns its id:

```bash
curl http://127.0.0.1:8642/api/imagine \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox in snow", "size": "768x512", "seed": 7}'
```

This and the routes below always need a [key](security.md) with the `image` scope, on this computer too. `localm key generate` makes one
that has every scope. As soon as a key exists, your other programs need one as well.

| Request | What it does |
|---|---|
| `GET /api/jobs/{job_id}/events` | Follow the job. The event of type `image` has the file name. |
| `GET /api/imagine/file/{name}` | Get the image. `DELETE` removes it. |
| `POST /api/imagine/file/{name}/upscale` | Enlarge it: `{"upscaler": "NAME"}` |
| `POST /api/imagine/file/{name}/move`, `/rename` | `{"dest": "FOLDER"}`, `{"new_name": "NAME"}` |
| `GET /api/imagine/history` | List your images |

Fields of `POST /api/imagine`, all optional except `prompt`:

| Field | Value |
|---|---|
| `prompt`, `negative_prompt` | Text |
| `size` | `"768x512"` |
| `seed`, `steps`, `cfg`, `guidance`, `clip_skip`, `denoise` | Numbers, as in [Options](#options) |
| `batch` | 1 to 16 |
| `sample_method`, `scheduler` | A name such as `euler`, `dpm++2m`, `karras`. A wrong name returns the full list. |
| `input_image` | Path of an uploaded or generated file |
| `input_image_data` | The input image itself, as a data URL. Use one of the two. |
| `mask` | Data URL. White is repainted, black is kept. |
| `ref_images` | Up to 4 data URLs |
| `control` | `{"model": "NAME", "image": "DATA URL", "strength": 0.9, "preprocess": "none"}`, or `"canny"` |
| `embeddings` | Up to 16 installed names |
| `loras` | Built-in engine only. Up to 8: `[{"name": "NAME", "strength": 0.8}]`, strength -4 to 4 |
| `native_models` | Models for this job: `{"model": "NAME", "vae": "NAME"}`. Other keys: `clip_l`, `clip_g`, `t5xxl`, `llm`, `llm_vision`. |
| `hires` | `{}` for the suggested values, or `upscaler`, `model`, `scale`, `steps`, `denoise` |
| `images`, `workflow_inputs`, `model_overrides`, `lora_name` | For [ComfyUI](flux-setup.md) |

Images are sent as PNG, JPEG or WebP, 8 to 4096 pixels per side.

## Limits

- An input image is resized to the size you ask for, which can distort it. Without a size it keeps its own, up to 2048 pixels per side.
- A LoRA made for another model family is refused.
- Many options, such as steps, batch count, hires fix and masks, do not work with ComfyUI.
  [Use your own ComfyUI](flux-setup.md) lists them.
- localm does not filter what is generated. Keep that in mind if children or a team use it.
- An image for **Upscale** can have up to 4096 pixels per side.
- The project has tested the engine on Windows with an AMD card and on the processor. The CUDA, Metal and Linux builds are untested.
