# Model tuning

LocaLM sets a model up by itself: it puts as much as fits on the graphics card and lets the context grow with the chat. Use this
page when a model does not fit, is slow, or forgets too much.

| You want | Go to |
|---|---|
| The model to remember longer chats | [Context window](#context-window) |
| To run a model that is too big for the card | [Layers on the graphics card](#layers-on-the-graphics-card) |
| To run a big Mixture-of-Experts model | [Mixture-of-Experts](#mixture-of-experts-models) |
| More context in the same video memory | [KV cache type](#kv-cache-type) |
| To run a model that is bigger than your RAM | [Memory-mapping](#memory-mapping) |
| To choose which graphics cards a model uses | [Several graphics cards](#several-graphics-cards) |
| Two models loaded at the same time | [Several models](#keep-several-models-loaded) |
| Video memory back for something else | [Unload models](#unload-models) |
| Faster answers | [Drafting](#faster-answers-by-drafting) |
| To apply a LoRA | [LoRA adapters](#lora-adapters) |

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## How to change a setting

In the page, open **Settings > Model**. New installs show the Basic view, which has only the most important settings. Choose
**Advanced** at the top of the page to see all of them. In a terminal, use the name in code font:

```bash
localm config n_ctx 32768
```

In the page, press the save button at the end of the section. Most changes then apply the next time a model loads. If a model is
loaded, **Save and reload model** next to it uses them at once. In a terminal, run `localm unload` and send the next message.

The settings are for GGUF models, unless a section says otherwise.

**Live tuning** also shows how much video memory the running model needs with the values you enter, and whether that fits.

## Context window

The context window is how much of a chat the model has in view: your messages, its answers and attached files. It is counted in
tokens. 32,000 tokens are about 80 pages.

A model starts with 4096 tokens. When a chat needs more, the window grows without a new load, up to what your memory holds and
the model was made for. In a long chat, this happens in turn:

1. When the window no longer fits in video memory, it moves to normal memory. Answers get slower, and the chat says so.
2. When it cannot grow any more, LocaLM summarizes the older messages and keeps the latest ones word for word. `/compact` in a
   chat does the same at any time.
3. If the text is still too long, you get an error with the size. Shorten the message or start a new chat.

### Start with a bigger window

This saves the growing, but takes the memory as soon as the model loads. If the model then no longer fits on the card, it gets
much slower.

In the Basic view, set **Context size**. In a terminal:

```bash
localm config n_ctx 32768                    # for every model
localm run llama3.2-3b --no-server -c 32768  # for one session
```

### All context settings

These are in the Advanced view. **Context size** in the Basic view sets the first one.

| Setting | Key | Default | What it does |
|---|---|---|---|
| **Context window (initial)** | `n_ctx` | 4096 | Tokens at the start. A saved value is held to what the model was trained for. |
| **Auto-size context from VRAM** | `ctx_auto` | on | The limit is what free video memory and RAM hold. |
| **Context window (max)** | `n_ctx_max` | 16384 | The limit when auto-size is off. 0 is no limit. |
| **Context growth step** | `n_ctx_grow` | 4096 | How many tokens are added at a time. |
| **Context window (minimum)** | `ctx_reserve` | 16384 | Every model keeps at least this much usable, in normal memory if needed. Counts up to 65536, and up to what the model was made for. |

If LocaLM cannot read how much memory is free, the limit is 16384 tokens. To raise it:

```bash
localm config ctx_auto false
localm config n_ctx_max 32768
```

The coding agent asks for 32,768 tokens by itself.

## Layers on the graphics card

A model consists of layers. If not all of them fit in video memory, LocaLM puts as many on the card as fit and runs the rest on
the processor. The model works, but each layer on the processor slows it down.

When a model is only partly on the card, try these in order:

1. Close programs that use the graphics card, and [unload other models](#unload-models).
2. Download a smaller version of the model, for example `Q4_K_M` in place of `Q8_0`.
3. Go back to a smaller context window if you raised it.
4. Set the [KV cache type](#kv-cache-type) to `q8_0`.

To keep part of the card free for something else, set the number of layers yourself:

```bash
localm config n_gpu_layers 20                # 20 layers on the card, the rest on the processor
localm config n_gpu_layers 0                 # do not use the card
localm config n_gpu_layers 99                # automatic, the default
localm run llama3.2-3b --no-server -g 20     # for one session
```

| Setting | Key | Default | What it does |
|---|---|---|---|
| **Graphics card** (Basic view) | `n_gpu_layers` | Automatic | **Do not use it** runs models on the processor. |
| **GPU layers (next load)** | `n_gpu_layers` | 99 | 99 puts on what fits, 999 always puts on all, other numbers are used as given. |
| **Auto-size GPU layers from VRAM** | `n_gpu_layers_auto` | on | If off, 99 also means all layers, and a model that does not fit is slow or fails to load. |
| **VRAM kept free (MB)** | `vram_overhead_mb` | 1500 | Video memory kept back for the calculation itself. |

Warning: a lower **VRAM kept free** can crash the model or hang the graphics driver.

A model that reads images has a second part, the projector, which also takes video memory. Set the environment variable
`LOCALM_MTMD_CPU=1` before you start LocaLM to keep it on the processor. Reading images is then much slower.

## Mixture-of-Experts models

In a Mixture-of-Experts (MoE) model, each token uses only a few of many "experts". The experts are most of the file. They can
stay in normal memory while the rest runs on the card, which is faster than moving whole layers to the processor.

LocaLM does this by itself when such a model does not fit. With one graphics card it also tries to keep room for a context of
32,768 tokens, unless you set `n_ctx` or `ctx_reserve`. The message after loading says how many layers have their experts in
normal memory.

The more experts are in normal memory, the more its speed limits the answers. To choose the number yourself:

```bash
localm config n_cpu_moe 16    # the experts of 16 layers stay in normal memory
localm config n_cpu_moe 0     # automatic, the default
```

| Setting (Advanced view) | Key | Default | What it does |
|---|---|---|---|
| **MoE expert layers on CPU** | `n_cpu_moe` | 0 (automatic) | A higher number frees video memory and is slower. No effect on other models. |
| **MoE expert GPU cache (MB)** | `moe_cache_mib` | 0 (off) | Keeps the most used experts on the card. Takes this much video memory from the context. |

The cache only works if the experts are in memory and not [read from disk](#memory-mapping).

## Processor cores

What does not fit on the graphics card is computed by the processor. LocaLM uses the fast cores of your PC for it; without a
graphics card that is the whole model. To choose the number yourself:

```bash
localm config cpu_threads 4    # four cores
localm config cpu_threads 0    # automatic, the default
```

In the page it is **Processor cores for models** (Advanced view). Fewer cores leave more of the PC free. More cores than the
processor has make answers slower, and so do two models that work on it at the same time, because each takes that many cores.
The number holds from the next load of a model. `localm doctor` shows it. In a container the automatic number is at most what the
container may use.

Reading a picture and speaking with a GGUF voice model use nearly the whole processor when the setting is automatic. A number of
your own holds for them too.

## KV cache type

The KV cache is the memory the context window takes. Storing it in a smaller format fits about 1.9 times the context into the
same video memory. Answers come slightly slower.

```bash
localm config kv_cache_type q8_0    # smaller
localm config kv_cache_type f16     # the default
```

In the page it is **KV cache type** (Advanced view). A few models cannot use `q8_0`. They then fail to load, and the error names
this setting.

## Memory-mapping

With memory-mapping, a model is not read into memory as a whole. The system reads the parts it needs from the disk and drops
them again when memory is short. This lets you run a model that is bigger than your RAM, but it is slow, because answers wait
for the disk.

The setting is **Memory-map model files** (`use_mmap`, Advanced view):

| Value | What it does |
|---|---|
| `auto` (default) | If the whole model is on the card, what stays in normal memory is read in as long as it fits. If it does not, or if part of the model runs on the processor, the file is mapped. |
| `on` | Always maps the file. |
| `off` | Always reads the whole model into memory. If RAM is short, loading can fail or slow the computer down. |

LocaLM warns you when a model has to read from the disk while it answers. Close other programs or use a smaller version of the
model. If you switch models in the page and the new one does not fit in free RAM, you are asked first.

## Several graphics cards

A GGUF model is spread over all separate graphics cards by itself, by how much free memory each one has. That
also lets you run a model that is too big for one card. Graphics built into the processor are left out if there is a separate card.

To use only some of your cards, look up their numbers and list them:

```bash
localm gpus
localm config gpu_split_indices 1       # only card 1
localm config gpu_split_indices 0,1     # only cards 0 and 1, card 0 gets the first layers
localm config gpu_split_ratios 3,1      # optional: card 0 gets three times as much as card 1
```

To go back to automatic:

```bash
localm config gpu_split_indices ""
localm config gpu_split_ratios ""
```

The search model, a reranker and the speech model use the cards you listed too, else the main card below, else every card.

Some things run on a single card: the part of a chat model that reads images, pictures, video and music. With several cards listed, LocaLM takes
the one of them with the most free memory. A ComfyUI that LocaLM starts sees only the cards you chose. To use a single card for everything:

```bash
localm config main_gpu_index 1
```

Every model then uses this card only, and the processor for what does not fit; EXL2 and EXL3 models need all of their room on it.
Without a choice chat models are spread over all cards by what each has free.

In the page, both are under **Settings > Model > Live tuning (apply now)** (Advanced view) as **Main GPU** and **Split across
GPUs**. They appear when the computer has more than one card.

- Use the numbers the page or `localm gpus` shows. Both show those of the installed build.
- Cards can get other numbers when you move or replace one. LocaLM keeps the card you chose, changes its number and tells you. To
  keep the number instead: `localm config gpu_choice_follows number`, or **When graphics cards change places** on the page.
- `gpu_split_indices` and `gpu_split_ratios` count for Hugging Face, EXL2 and EXL3 models too, and go before `main_gpu_index`. A layer is never cut in two, so the parts of a small model can lie further from the ratios.
- **Automatic** in the page, or `localm config main_gpu_index ""`, takes the choice back.
- A changed choice counts from the next answer, search or picture on. What runs is not cut.
- If one of several chosen cards is missing, LocaLM goes on with the others and tells you. If every chosen card is missing, nothing starts
  on another card: the page offers another one or all.

## Keep several models loaded

LocaLM keeps the models you use loaded side by side as long as they fit in video memory. When a new one does not fit, it unloads
the one that was not used for the longest time. If you switch models while that one is still answering, you are asked first.

| Setting (Advanced view) | Key | Default | What it does |
|---|---|---|---|
| **Unload other models to make room** | `unload_for_room` | `always` | `always` unloads idle models. `never` keeps them and loads the new model with the memory that is left, which is slower. `ask` asks before it unloads. |
| **Max resident models** | `max_resident_models` | no limit | The most chat models kept loaded. Needs `always` above. |
| **Pinned models** | `pinned_models` | none | Models that are never unloaded to make room. |

If you switch models yourself and the new one does not fit, `never` asks too. If another program requests the model, `ask` acts
like `never`.

**Max resident models** and **Pinned models** are under **Live tuning**. In the commands on this page, MODEL is a name that
`localm list` shows:

```bash
localm config max_resident_models 1             # one model at a time
localm config pinned_models MODEL1,MODEL2       # never unload these to make room
localm config max_resident_models ""            # no limit again
```

If another LocaLM on the same computer holds the video memory, its model is only unloaded after you agreed.

One loaded model can answer up to four requests at once. They share its context window. **Parallel requests**
(`parallel_slots`, Advanced view) changes the number, from 1 to 16. It is lowered to one that divides the batch size, so in
practice you get 1, 2, 4, 8 or 16.

## Unload models

In the page, press **unload** next to a model on the **Models** page, or **Unload all**. In a terminal:

```bash
localm unload               # all models that are not busy, and idle image, video and music engines
localm unload MODEL         # one model
localm unload MODEL --force # also if it is answering; the answer is cut off
```

LocaLM can also do it when a model was not used for a while. In the Basic view this is **Free the memory when idle**. It is off by
default. In a terminal, give the time in seconds:

```bash
localm config idle_unload_seconds 900    # after 15 minutes
localm config idle_unload_seconds 0      # never, the default
```

The next message loads the model again.

## Faster answers by drafting

With drafting, something fast guesses the next few words and the model only checks them. If most guesses are right, answers come
faster. If not, they come slower. This depends on the model, your computer and the kind of text, so measure it first.

Drafting is off by default. There are three ways to draft:

| Source | Where the guesses come from | When to try it |
|---|---|---|
| `mtp` | The model's own Multi-Token Prediction head | The model has one. Some DeepSeek, GLM and Qwen models do. |
| `ngram` | Text that appeared earlier in the chat | Rewriting or editing text and code. Needs no extra memory. |
| `draft` | A second, smaller model | You have a small model of the same family and memory for both. |

### Measure it

These commands load the model with and without drafting and tell you which was faster. They change no settings. Unload other
models first, so that the memory is free.

```bash
localm unload
localm bench-mtp MODEL                                         # the model's own head
localm bench-spec MODEL                                        # earlier text (ngram)
localm spec-drafts MODEL                                       # which of your models can draft for this one
localm bench-spec MODEL --source draft --draft-model SMALL     # a smaller model
```

`bench-mtp` also tells you if the model has no such head. Drafting pays off most when the whole model is on the graphics card.

### Turn it on

For MTP, turn on **Faster replies (MTP)** in the Basic view, or:

```bash
localm config mtp_enabled true
```

To draft from earlier text:

```bash
localm config spec_source ngram
```

To draft with a smaller model, here SMALL:

```bash
localm config spec_draft_model SMALL
localm config spec_source draft
```

While `spec_source` is set, `mtp_enabled` has no effect. To clear it:

```bash
localm config spec_source ""
```

| Setting (Advanced view) | Key | Default | What it does |
|---|---|---|---|
| **Multi-Token Prediction (MTP)** | `mtp_enabled` | off | Uses the model's own head. |
| **MTP draft tokens** | `mtp_draft_tokens` | 1 | Tokens guessed per step, 1 to 3. |
| **Drafts** | `spec_source` | follows MTP | `mtp`, `ngram`, `draft` or `off`. Goes before the MTP switch. |
| **Draft tokens per step** | `spec_draft_tokens` | 8 | For `ngram` and `draft`, 1 to 16. |
| **Draft model** | `spec_draft_model` | none | The small model for `draft`. |

- LocaLM keeps measuring while it answers and pauses drafting when it is slower.
- A model that drafts answers one request at a time.
- A draft model that does not fit on the card beside the main model runs on the processor.

## LoRA adapters

A LoRA adapter is a small file that changes how a model writes, for example its style. LocaLM applies adapters in the GGUF format
to GGUF chat models. For adapters for images, see [native images](native-image.md).

Add the file, attach it to a model, and use that model as usual:

```bash
localm add my-lora.gguf -n my-lora
localm adapter attach my-lora MODEL --scale 0.8
localm run MODEL
```

In the page, press **attach** next to the adapter on the **Models** page.

- The adapter must be made for this kind of model. Otherwise LocaLM refuses it and says which one it needs.
- `--scale` sets how strong it is. The default is 1. A negative number does the opposite of the adapter.
- You can attach several adapters to one model. Each adapter belongs to one model, and attaching it again moves it.
- A change applies the next time the model loads.

```bash
localm adapter list
localm adapter detach my-lora
```

An adapter that is not a `.gguf` file has to be converted first with `convert_lora_to_gguf.py` from llama.cpp.

## The desktop freezes while a model loads

This can happen on Windows with a big model that is partly in normal memory. The graphics driver locks that part in RAM, and
Windows moves other programs to the disk. LocaLM only allows this while enough RAM is left. If the desktop still freezes, turn it
off:

```bash
localm config gguf_unpin_host_weights true
```

In the page it is **Prevent freezing while large models load** (Advanced view), off by default. Reading a long prompt then takes several times
as long. The speed of the answer itself stays the same.
