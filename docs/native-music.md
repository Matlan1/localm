# Native music generation

localm generates music without ComfyUI through its built-in native backend, which runs
[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) on
[KoboldCpp](https://github.com/LostRuins/koboldcpp) (AGPL-3.0), whose music engine is
built on [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp) (MIT). It runs in a
separate process, needs no Python ML stack, and works on CPU and on CUDA, Vulkan and
Metal GPUs. (ACE-Step v1 checkpoints run on localm's own PyTorch worker instead and need
the packages listed below.)

## Which backend runs

Settings > Media > Music > **Music backend** (config `plugins.music.backend`):

| Value | Behaviour |
|---|---|
| `auto` (default) | ComfyUI when it is set up (localm's managed ComfyUI is installed, `comfy_target` is `user`, `FLUX_API_URL` is set, a ComfyUI address, launcher or folder is configured, or a ComfyUI answers at the configured address), otherwise native. The job log says which one ran and why. |
| `native` | Always the native backend. |
| `comfy` | Always ComfyUI. |

An explicit choice is never swapped for the other backend: if it cannot run, the
generation fails and says why. The choice applies everywhere music is generated: the
Music page, the chat `/music` and `/generate-music` commands, `POST /api/music` and
`localm music`.

## First use

```bash
localm setup-music                  # runtime + default models + a 5 second test track
localm setup-music --backend vulkan # or cpu, cuda, metal
localm setup-music --status
```

1. **Runtime.** A pinned KoboldCpp release goes into `<data dir>/runtimes/koboldcpp/`:
   about 90 MB (Windows) or 105 MB (Linux) for the Vulkan/CPU build, about 625 MB for the
   CUDA build, about 70 MB on Apple Silicon. The download goes through the network policy like a model pull, and
   its size and sha256 are checked before it is ever run. `auto` picks CUDA for NVIDIA,
   Metal on Apple Silicon, CPU when no GPU is found, and Vulkan otherwise (AMD and Intel
   GPUs included); a backend that does not start falls back to Vulkan, then CPU, and
   says so. A generation installs the runtime itself when it is missing.

2. **Models.** The default set (about 3 GB) comes from
   `Serveurperso/ACE-Step-1.5-GGUF`: the planner (`acestep-5Hz-lm-0.6B`), the text encoder
   (`Qwen3-Embedding-0.6B`), the turbo diffusion model (Q4_K_M; the larger Q8_0 file can be
   set as the native diffusion model in the music settings) and the VAE. `localm setup-music`
   downloads it; on the Music page, Generate offers each missing file. A generation never
   downloads models by itself.

## Settings

| Setting | Meaning |
|---|---|
| Native runtime | `auto`, `cuda`, `vulkan`, `cpu`, `metal`. |
| Native diffusion model, text encoder, VAE, planner | Registered model name or file path; each must be that ACE-Step component. Blank: the default. |

In `config.json`, `plugins.music.native.plan` (default `true`) turns the planner off and
`plugins.music.native.lowvram` (default `false`) keeps the models out of VRAM between the
stages of a generation.

Paths and model names are owner-only settings. Network (UNC) and device paths are refused.

## What it does and does not do

- Two engines. ACE-Step 1.5 runs from its four GGUF parts (planner, text encoder, diffusion
  model, VAE) on the pinned KoboldCpp. An ACE-Step 1.5 diffusion model stored as
  `.safetensors` (the official `acestep-v15-*` folder with its `model.safetensors`, ComfyUI's
  split diffusion model, or the diffusion part of ComfyUI's all-in-one file) is offered too:
  the first song converts it once into the GGUF the runtime loads, with every tensor kept in
  its stored precision, and later songs reuse the file in `<data dir>/media/acestep15/`. The
  conversion is announced in the job's log, stops on Stop, checks first that the disk has
  room for a second copy of the weights, and removes what it wrote when it fails. The
  converted file is localm's: it lives in `<data dir>/cache/acestep15/`, is removed with
  the saved data, and is removed when its model is deleted (`localm rm --delete-files`, the
  Models page), when a model stored elsewhere leaves the list, or when its file changes. Its configuration is the `config.json` beside the
  file; without one, the tensors must match an official model size (hidden size, decoder
  layers, attention heads, MLP width; a file that matches none is named on the page with
  the facts that differ), and you choose whether it is a turbo or a base (or SFT) model,
  since the steps and guidance depend on it: the Music page shows a Variant field
  preselected from the file name, `localm music` takes `--variant turbo|base`, the API
  `native_models.variant`, and Settings > Media > Music a default. The silence latent it
  needs is the `silence_latent.pt` beside the file (read as data, never run), else the one
  in a registered ACE-Step 1.5 diffusion model GGUF, else the official 3.8 MB file from
  `ACE-Music/Ace-Step1.5` (pinned revision and sha256), downloaded. The text
  encoder, VAE and planner stay the GGUF parts. A file that cannot be converted is listed on
  the Music page with the exact reason. An ACE-Step v1 all-in-one checkpoint such as
  `ace_step_v1_3.5b.safetensors` (the single-file ComfyUI checkpoint) runs on localm's own
  PyTorch worker, with no ComfyUI: pick it as the diffusion model on the Music page (it holds
  its own text encoder, DCAE and vocoder, so those slots grey out), with `--diffusion-model`
  on `localm music`, or as the diffusion model in Settings. It needs PyTorch and the
  Hugging Face packages, as [gpu-setup.md](gpu-setup.md) describes under "HuggingFace
  Transformers (PyTorch)"; a missing package (protobuf always, py3langid when the lyrics
  have words, pypinyin for Chinese lyrics) is named before anything loads and before a chat
  model is unloaded. ACE-Step v1 also runs from its separate parts as the
  `ACE-Step/ACE-Step-v1-3.5B` repository lays them out: pick the transformer
  (`ace_step_transformer`, as a folder or its file) as the diffusion model, and its UMT5 text
  encoder (`umt5-base` with its `tokenizer.json`), DCAE (`music_dcae_f8c8`) and vocoder
  (`music_vocoder`) are taken from the Text encoder, VAE and Vocoder slots, else from the
  folder the transformer sits in, else from the registered models. The weights load as they
  are stored. A part that is not found is named on the page and in the job, which offers
  that part's official files from `ACE-Music/ACE-Step-v1-3.5B` (pinned revision and sha256)
  as a download; they land together in the models folder, where the transformer finds them. Lyrics longer than 4096 tokens and values the model cannot take (a
  non-finite or out-of-range guidance scale, more than 200 steps) are refused at the start
  too. Tags beyond 256 tokens are cut, and the job and the track's details say so.
- ACE-Step v1 songs run from 3 to 240 seconds, with no planner. Leave the lyrics empty for an
  instrumental: localm then asks the model with its own `[inst]` tag. The worker decodes the audio
  in windows of 64 to 96 latent frames sized to the free VRAM (the peak stays within 70% of
  the card), stays loaded between songs, and exits after 10 minutes without one, on Stop, or
  with localm. The first song of a new length is slower: the GPU library tunes each new
  window shape once.
- ACE-Step v1 inputs, each on the Music page (Advanced fold), in the API (`acestep_v1`
  object, `sampler_name`, `shift`, `lyrics_strength`) and on `localm music`: sampler (euler,
  heun, pingpong), guidance type (apg, cfg, cfg_star), shift, omega, guidance interval and
  decay with a minimum scale, double-condition text and lyric scales, lyrics strength, three
  switches that turn off the weakened unconditional branches, and a step list that runs
  chosen steps of a longer schedule (euler and pingpong). Default 60 steps and guidance 15.
  The ComfyUI sigma scheduler names have no meaning for ACE-Step v1 and are refused. A value
  the sampler would ignore under the others you set (the step count with a step list, omega
  with pingpong, the guidance scale, type, decay and minimum with text and lyric guidance,
  the lyrics strength without lyrics, and the like) does not stop the job: the page greys
  its control with the reason, and the job's log, its answer and the track's details name
  each one.
- Without a usable GPU (an installed PyTorch with neither CUDA nor ROCm support, which
  includes Apple and Intel XPU builds, or one that sees no GPU) ACE-Step v1 runs on the
  CPU in float32: it needs about 21 GB of memory the machine can still
  commit (the weights, the libraries and the math library's working memory, counted before
  anything loads), is far slower, keeps a loaded chat model loaded, and says which of the
  two cases it is before it starts. It is refused up front, naming both figures, when the
  machine cannot hold it. When the free RAM is less than it needs, the job log says so
  with both figures: the rest goes through the page file and the song takes longer still.
  A job is stopped only after an hour without any progress report.
- Style tags, optional lyrics, duration, seed, steps, CFG and shift. ComfyUI-only inputs
  (workflow model picks, sampler and scheduler for ACE-Step 1.5, lyrics strength for 1.5)
  are refused with a reason rather than ignored. Per-component GPU placement applies to ComfyUI only; with it turned
  on, a native job says so and loads each model on one GPU.
- A track that comes back broken (no sound, or stuck at full scale, which some GPUs produce
  for some prompts) is never saved. For ACE-Step 1.5, with the runtime on `auto` the job
  generates it again on the next backend, ending on the CPU, and says so; with an explicit
  runtime the job fails and suggests the CPU runtime. An ACE-Step v1 job that comes back
  broken fails with the reason and is not retried.
- The planner picks tempo, key and structure first and ends the song itself, so a track
  usually comes out up to a few seconds shorter than requested; the job says by how much.
  Without the planner the length is exact, but the music often ends early and the rest is
  near-silence.
- Progress (loading, planning, generating, with a heartbeat while a stage runs) streams to
  the job log and the CLI. Stop ends a generation by stopping the runtime.
- The chat model is unloaded first when the music models need the VRAM (Media VRAM swap
  setting) and reloaded afterwards. The runtime keeps its models loaded between
  generations and exits after 10 minutes without one, when VRAM is handed back, or with
  localm. It listens only on 127.0.0.1, with a fresh key each start.
- The track is a 48 kHz stereo WAV with no embedded metadata. A `.json` sidecar with the
  tags, lyrics and settings is written next to it except in privacy mode.

## Tested hardware

Tested on Windows with an AMD Radeon RX 6900 XT (Vulkan) and on CPU, and the Linux runtime
install under WSL. The NVIDIA CUDA and macOS builds come from the same release but have not
been tested on real hardware by the localm project.
