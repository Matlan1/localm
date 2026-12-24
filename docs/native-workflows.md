# Saved workflows

A workflow saves which models and settings make an image, video or song, so you can use them again or on another computer. This page is
about workflows for localm's built-in engines. For ComfyUI's own, see [use your own ComfyUI](flux-setup.md).

You find them in the **Workflow** card on the Images, Video and Music pages. The card belongs to the engine that is in use, so it shows
ComfyUI workflows while ComfyUI is. The terminal commands do not use saved workflows. They take the models from Settings.

## Use a workflow

Choose one and press **Apply**. It fills in the models and settings on the page. localm offers each model you do not have as a
download, with its size and where it comes from.

If you skip the main model, **Generate** stops until you download it or pick another one.

These are built in:

| Page | Workflow | Download |
|---|---|---|
| Images | SD-Turbo (fast, 512 px) | 2 GB |
| Images | FLUX.1 schnell (Q4_K_S), 4 steps | 12 GB |
| Images | FLUX.1 dev (Q4_K_S), 20 steps | 12 GB. The two FLUX workflows share 5.5 GB. |
| Video | Wan 2.1 text to video 1.3B | 6.3 GB |
| Music | ACE-Step 1.5 turbo | 3.3 GB |

## Save your own

1. Set up the page the way you want it.
2. Press **Save current as...** and give it a name.

**Rename**, **Delete** and **Export** work on workflows you saved. To change a built-in one, apply it, then save it under a new name.

**Export** writes a `.json` file. If localm knows where a model can be downloaded, the file says so, and another computer can fetch it.
**Import...** reads such a file.

Your workflows are stored in the [data folder](data.md), in `workflows/image/native`, `workflows/video/native` and
`workflows/music/native`.

## Import a ComfyUI workflow

**Import...** also reads ComfyUI workflows, both the normal saved file and the API format. A report then lists what was taken over, which
nodes localm cannot use, and which values were not kept.

What is taken over:

| From ComfyUI | Becomes |
|---|---|
| Model, text encoder, vision encoder and VAE loaders, also the GGUF ones | The models |
| LoRA loaders | The LoRAs and their strength. A separate CLIP strength is not kept. |
| Samplers | Steps, CFG, sampler, scheduler, seed |
| Empty image, video and audio nodes | Size and length |
| Prompt, guidance and shift nodes | Prompts, guidance, flow shift |
| Start and end image loaders | A note to pick the pictures on the page |

- If localm does not know a model file, it can search for it on Hugging Face. It does so only when you ask for it in the download window.
- A video workflow with a high-noise and a low-noise model keeps both. If their samplers have different settings, the first one counts.
- A music workflow keeps its settings and prompts, but not its model files.
- Nodes without a counterpart are left out, so the result can differ from ComfyUI.

To run a ComfyUI workflow exactly as it is, [use ComfyUI](flux-setup.md).

## File format

You only need this to write a workflow by hand or with a program.

```json
{
  "format": "localm-native-workflow",
  "version": 1,
  "media": "image",
  "name": "FLUX.1 schnell",
  "models": {
    "model": {
      "name": "flux1-schnell-Q4_K_S",
      "source": {
        "repo": "city96/FLUX.1-schnell-gguf",
        "file": "flux1-schnell-Q4_K_S.gguf",
        "model_type": "diffusion-unet"
      }
    },
    "vae": {"name": "ae"}
  },
  "loras": [{"name": "my-style", "strength": 0.8}],
  "params": {"steps": 4, "cfg": 1.0, "width": 1024, "height": 1024}
}
```

- A model `name` is its name in localm. A model you leave out is picked automatically.
- `source` is optional. It names a `.safetensors`, `.sft` or `.gguf` file on Hugging Face. It can also have a `sha256` of 64
  characters, which the download must match, and `size_bytes`.
- A workflow can have up to 8 LoRAs, with a strength from -4 to 4. Music has none.

| | Image | Video | Music |
|---|---|---|---|
| `models` | `model`, `clip_l`, `clip_g`, `t5xxl`, `llm`, `llm_vision`, `vae` | `model`, `high_noise_model`, `t5xxl`, `llm`, `clip_vision`, `vae` | `dit`, `text_encoder`, `vae`, `lm`, `vocoder` |
| `params` | `prompt`, `negative_prompt`, `seed`, `steps`, `cfg`, `sample_method`, `scheduler`, `width`, `height`, `guidance`, `clip_skip` | The same without the last two, and `seconds`, `fps`, `flow_shift`, `high_noise_steps` | `tags`, `lyrics`, `duration_seconds`, `seed`, `steps`, `cfg`, `shift` |
| Also | - | `inputs`: `["start_image", "end_image"]`, and `"stage": "high"` or `"low"` on a LoRA | - |

## Use it from a program

The paths start with `/api/image/native-workflows`, `/api/video/native-workflows` or `/api/music/native-workflows`. They always need a
[key](security.md) with the scope `image`, `video` or `music`.

| Request | What it does |
|---|---|
| `GET` | List the workflows |
| `POST` with `{"workflow": {...}}` | Save one. Add `"id"` to replace a saved one. |
| `GET /{id}`, `DELETE /{id}` | Get or delete one |
| `POST /{id}/rename` with `{"name": "NAME"}` | Rename it |
| `POST /import` with `{"data": {...}, "name": "NAME"}` | Import a localm or ComfyUI workflow and return the report |
| `POST /{id}/resolve` | Return what a generate request needs, and the `missing` models with their downloads |

To run a workflow, use what `resolve` returned in a request to [`POST /api/imagine`](native-image.md),
[`POST /api/video`](video.md) or [`POST /api/music`](native-music.md):

- Send `native_models` and `loras` as they are.
- Send each entry of `params` as a field of its own. For images, turn `width` and `height` into one field: `"size": "1024x1024"`.
- `inputs` names the pictures a video needs. Send them as `input_image` (start) and `end_image`.
