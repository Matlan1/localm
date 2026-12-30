# Make music

LocaLM makes songs from a description, with or without lyrics, on your own computer. It uses the ACE-Step models, on its own engine
([KoboldCpp](https://github.com/LostRuins/koboldcpp)) or on ComfyUI.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Your first song

Music is a plugin that you install once. On the **Plugins** page, install **music**, or run:

```bash
localm plugin install music
```

Then open **Music**, enter some style tags and press **Generate**. localm offers to download the models it needs, about 3 GB.

In a terminal, set up the engine and the models first. This ends with a 5 second test track:

```bash
localm setup-music
localm music "synthwave, 80s, 120 bpm, dreamy" -d 60 -o song.wav
```

In a chat, on the page or in `localm run`, type `/generate-music` and the style tags.

### What is downloaded

| Download | Size | When |
|---|---|---|
| The ACE-Step 1.5 models (four files) | 3.3 GB | With `localm setup-music`, or when you accept the offer on the page |
| The engine for AMD, Intel or the processor | about 90 MB on Windows, 110 MB on Linux | With setup or your first song |
| The engine for NVIDIA (CUDA) | about 660 MB | With setup or your first song |
| The engine for Macs with Apple Silicon | about 70 MB | With setup or your first song |

`localm setup-music --status` shows what is installed.

## Where your songs go

| Started from | Kept in |
|---|---|
| The Music page, a chat | **History** on the Music page (`gui_music` in the [data folder](data.md)) |
| `localm music` | The file you name with `-o`, otherwise `music_<date>_<time>_<random>.wav` in the current folder |

In privacy mode, the default, songs are not kept. The page lists them below the result instead of in **History** and deletes them
when localm stops, so download or move the ones you want. `localm music` without `-o` asks whether to save the result. See [privacy](privacy.md).

Songs are stereo WAV files without hidden data. ComfyUI makes FLAC files. In the other modes, a `.json` file with the tags,
lyrics and settings is saved next to each song.

## Lyrics

Without lyrics you get an instrumental. On the page, type them under the style tags. In a terminal, give a text file:

```text
[verse]
Neon lights across the bay
[chorus]
We drive until the day
```

```bash
localm music "folk ballad, acoustic guitar, female vocals" --lyrics song.txt -d 180 -o ballad.wav
```

## Options

| On the page | `localm music` | What it does | Default |
|---|---|---|---|
| Style tags | the text | Genre, mood, instruments, tempo, voice | - |
| Lyrics | `--lyrics FILE` | Text with `[verse]` and `[chorus]` marks | Instrumental |
| Duration | `-d` | 1 to 3600 seconds | 120 |
| Seed | `--seed` | The same seed and settings give the same song | Random |
| Steps | `--steps` | 1 to 200. ACE-Step 1.5 uses at most 100. | 8 with a turbo model, 50 with a base or SFT model |
| CFG | `--cfg` | How closely to follow the tags. No effect with the turbo model you start with. | 1 with a turbo model, 7 with a base or SFT model |
| Shift | `--shift` | Changes how the steps are spread | 3 |

Songs can come out a few seconds shorter than you ask. A planner chooses tempo, key and structure first, and it also decides where
the song ends.

The planner can be turned off in `config.json` by setting `plugins.music.native.plan` to `false`. The length is then exact, but
the music can end early and leave near-silence.

**Enhance prompt** asks your chat model to turn a short idea into style tags.

## Settings

In Settings > Media > Music, or with `localm plugin config music KEY VALUE`:

| Setting | Key | Default |
|---|---|---|
| Music backend | `backend` | `auto`: ComfyUI if you have one set up, otherwise the built-in engine. Or `native`, `comfy`. |
| Native runtime | `native_runtime` | `auto`. Also `cuda`, `vulkan`, `cpu`, `metal`. |
| Native diffusion model | `native_dit` | The downloaded one |
| Native text encoder, VAE, planner | `native_text_encoder`, `native_vae`, `native_lm` | The downloaded ones |
| Native 1.5 variant, vocoder | `native_variant`, `native_vocoder` | See [other models](#other-models) |

[Make images](native-image.md) explains how `auto` decides, and how the chat model makes room on the graphics card.

`auto` uses CUDA for NVIDIA, Metal on a Mac, Vulkan for other cards, and the processor if there is no card. If one does not start or
returns a broken track, localm tries Vulkan and then the processor. `localm setup-music --force` downloads the engine again and
makes localm try the failed ones again.

To save video memory, set `plugins.music.native.lowvram` to `true` in `config.json`. The models then leave the graphics card between
the stages of a song.

## Other models

Pick another model under **Diffusion model (DiT)** on the Music page. The chat there uses it too. For one song in the terminal:

```bash
localm music "jazz trio, brushed drums" --diffusion-model NAME -o jazz.wav
```

### ACE-Step 1.5 as safetensors

localm converts the model once, with the first song, and reuses the result. The disk needs room for a second copy. The copy lies in
`cache/acestep15` in the data folder and is deleted when you remove the model.

If the model has no `config.json`, choose its variant: `--variant turbo`, or `--variant base` for base and SFT models. On the page
the field is called **Variant**.

A copy with BF16, F16 or F32 weights works. Scaled FP8 files do not.

Base and SFT models take longer than turbo models, because they need 50 steps instead of 8. localm sees in the file which kind it is.

### ACE-Step v1

ACE-Step v1 needs [PyTorch and the Hugging Face packages](gpu-setup.md#huggingface-transformers-pytorch). The all-in-one file is the
simplest way (7.7 GB):

```bash
localm pull Comfy-Org/ACE-Step:all_in_one/ace_step_v1_3.5b.safetensors --type diffusion-unet
```

The separate files of `ACE-Music/ACE-Step-v1-3.5B` work too. Pick the transformer as the diffusion model. localm looks for the text
encoder, VAE and vocoder in the same folder and among your models, and offers the missing ones as a download.

- Songs are 3 to 240 seconds long.
- Lyrics can have up to 4096 tokens. Style tags are cut after 256 tokens.
- Without a card that PyTorch can use, it runs on the processor. That is much slower and needs a lot of memory. localm says how much
  before it starts.

It has more options, on the page under **Advanced** and in the terminal:

| Option | What it does | Default |
|---|---|---|
| `--steps`, `--cfg`, `--shift` | As above | 60, 15, 3 |
| `--sampler` | `euler`, `heun` or `pingpong` | `euler` |
| `--lyrics-strength` | Weight of the lyrics, 0 to 10 | 1 |
| `--guidance-type` | `apg`, `cfg` or `cfg_star` | `apg` |
| `--guidance-interval` | Share of the steps, in the middle, that use guidance | 0.5 |
| `--guidance-decay`, `--min-guidance` | How far guidance falls from step to step (0 to 1), and its lowest value | 0, 3 |
| `--text-guidance`, `--lyric-guidance` | Separate guidance for tags and lyrics. Set both above 1. | Off |
| `--omega` | Omega scale, -100 to 100 | 10 |
| `--step-list` | Run only these steps, such as `15,30,45,60`. Not with `heun`. | Off |
| `--no-erg-tag`, `--no-erg-lyric`, `--no-erg-diffusion` | Turn off the weakened comparison pass for tags, lyrics or attention | On |

If a value has no effect together with your other values, the job says so.

## With ComfyUI

With **Music backend** on ComfyUI, localm uses its ACE-Step v1 workflow (50 steps, CFG 5) or [one of yours](flux-setup.md). It needs
the same all-in-one file, which the Music page offers to download.

For an ACE-Step 1.5 workflow these options are added: `--bpm`, `--key "C major"`, `--time-signature`, `--language en` and
`--reference-audio FILE`. The built-in engine refuses them.

## Use it from a program

```bash
curl http://127.0.0.1:8642/api/music \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"tags": "lofi, piano, calm", "duration_seconds": 60}'
```

This starts a job and returns its id. The routes always need a [key](security.md) with the `music` scope, on this computer too.
`localm key generate` makes one that has every scope.

| Request | What it does |
|---|---|
| `GET /api/jobs/{job_id}/events` | Follow the job |
| `GET /api/music/history` | List your songs |
| `GET /api/music/file/{name}` | Get a song. `DELETE` removes it. |
| `POST /api/music/file/{name}/move`, `/rename` | `{"dest": "FOLDER"}`, `{"new_name": "NAME"}` |

Fields of `POST /api/music`, all optional except `tags`:

| Field | Value |
|---|---|
| `tags`, `lyrics` | Text |
| `duration_seconds`, `seed`, `steps`, `cfg`, `shift` | Numbers, as in [Options](#options) |
| `native_models` | Models for this song: `dit`, `text_encoder`, `vae`, `lm`, `vocoder`, and `variant` |
| `lyrics_strength`, `sampler_name` | ACE-Step v1 and ComfyUI |
| `acestep_v1` | ACE-Step v1: `guidance_type`, `omega`, `guidance_interval`, `guidance_decay`, `min_guidance`, `text_guidance`, `lyric_guidance`, `erg_tag`, `erg_lyric`, `erg_diffusion`, `oss_steps` |
| `scheduler`, `bpm`, `keyscale`, `timesignature`, `language`, `reference_audio` | ComfyUI only |
| `images`, `workflow_inputs`, `model_overrides` | For [ComfyUI workflows](flux-setup.md) |

## If a song fails

| What you see | What to do |
|---|---|
| "the track came back broken" | Try other style tags, or set **Native runtime** to `cpu` |
| Missing Python packages with ACE-Step v1 | Install [PyTorch and the Hugging Face packages](gpu-setup.md#huggingface-transformers-pytorch) |
| The song is refused because an option applies to ComfyUI only | Leave that field empty, or switch the backend |

The project has tested the engine on Windows with an AMD card and on the processor. The CUDA and Mac builds are untested.
