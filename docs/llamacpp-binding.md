# The llama.cpp binding

`localm/inference/backends/llamacpp/` calls the llama.cpp library directly from Python with ctypes. There is no compiler step and no
`llama-cpp-python`. This page is for people who change the binding or move LocaLM to a newer llama.cpp.

- To install or choose a llama.cpp build, see [Graphics cards](gpu-setup.md).
- For the settings mentioned here, see [Model tuning](model-tuning.md).
- For the place of the binding in the whole program, see [Architecture](architecture.md).

## Map

```
GgufBackend (backends/gguf.py)           in the server: checks, sizing, proxy
  _runner.py                             starts the child process, passes messages
    _worker.py: GgufWorker               in the child process
      llama.py: LlamaCpp                 load, prompt, generate
        _api.py                          one Python function per C function
          _structs.py, _abi.py           struct layouts and their check
            _loader.py                   finds and loads the library
```

A driver fault in a llama.cpp call can end the process. Only the child process holds a model, so the server survives.

### Library and API

| File | What it does |
|---|---|
| `_loader.py` | Finds the library, loads what it depends on, then loads it |
| `_structs.py` | ctypes definitions of the C structs |
| `_abi.py` | Checks that the loaded library uses a struct layout LocaLM knows |
| `_api.py` | Low-level bindings of the C functions |
| `_symbols.py` | Finds functions that are exported under a C++ name |
| `_logtap.py` | Receives the llama.cpp log and reads the size of the compute buffers from it |

### Model and replies

| File | What it does |
|---|---|
| `__init__.py` | Exports `LlamaCpp` |
| `llama.py` | `LlamaCpp`: loading, context, prompt, sampling, generation |
| `_slots.py` | `SlotScheduler`: several replies at once in one context |
| `_chat_formats.py` | Prompts for chat templates that llama.cpp does not render or renders differently |
| `_logprobs.py` | Log probabilities of the chosen tokens |
| `_diffusion.py` | Generation with diffusion language models (Dream, LLaDA, LLaDA-MoE, RND1) |
| `mtmd.py` | Image and audio input through `libmtmd` |
| `mtmd_gen.py` | Speech output through `libmtmd` |

### Drafting

| File | What it does |
|---|---|
| `_drafting.py` | The `DraftSource` interface and the choice of the draft length |
| `_ngram.py` | Drafts from repeated text |
| `_draftmodel.py` | Drafts from a smaller model, and the check that both share a vocabulary |
| `_stepcosts.py` | Measured cost of a step and the draft length that pays most |

### Processes

| File | What it does |
|---|---|
| `_runner.py` | Starts the child process, sends requests, reports a crash as an error |
| `_worker.py` | `GgufWorker`, which holds the model in the child process |
| `_vram_probe.py` | A small process that asks the runtime about video memory |
| `_dry_load.py` | A process that asks the runtime whether it accepts a file, without reading weights |

### Memory and placement

| File | What it does |
|---|---|
| `_sizing.py` | How many layers and how much context fit |
| `_split_fit.py` | Whether llama.cpp's own split over several GPUs fits |
| `_gpu_plan.py` | Which GPU gets which layers |
| `_vulkan_copy.py` | How much video memory the Vulkan runtime's copy of one layer of the context takes |
| `_measured.py` | The video memory a load needs, read from the runtime and kept for the next load |
| `_disturbed.py` | Whether something took graphics memory while a model was loading, and what of LocaLM was on the cards beside it |
| `_breakdown.py` | Reads the memory use of a context per device |
| `_alloc_guard.py` | Refuses a context that would not fit in the video memory left |
| `_budget_drop.py` | Notices when Windows moved a loaded model out of video memory |
| `_weight_pieces.py` | Windows, CUDA and ROCm: loads weights in pieces of at most 1 GiB |
| `_prefetch_pieces.py` | Windows: reads a memory-mapped file ahead in pieces of 64 MiB, so other programs can use the disk |
| `_mapped_pages.py` | Windows: releases the pages that a memory-mapped load read |
| `_gpu_targets.py` | Names the graphics card when the ROCm build has no code for it |

## DLL Loading

`load_lib()` takes the first of these folders that contains the library:

1. `LLAMA_CPP_LIB`, the path of the library or of its folder
2. The setting `binary_dir`
3. The runtime that `localm setup-llama` installed into LocaLM's environment

The library is `llama.dll` on Windows, `libllama.so` on Linux and `libllama.dylib` on macOS. If there is none, `load_lib()` raises,
and `GgufBackend` adds the advice to run `localm setup-llama`.

It then does the following, once per process:

1. Add the folder, and for AMD the ROCm libraries, to the library search path.
2. On Linux, keep only the CPU backend that suits this processor. The variants export the same names and would mix.
3. Load the `ggml` libraries in the folder in order of dependency, for example `ggml-base`, `ggml-cpu`, `ggml-hip`, `ggml`.
4. Load the llama.cpp library and register its compute backends.
5. Check the struct layouts.

## Struct layouts

llama.cpp takes two structs by value: `llama_model_params` for loading a model and `llama_context_params` for creating a context. It
often adds fields to them without a new library version. A wrong layout writes values into the wrong fields or damages memory.

The binding deals with both kinds of change:

- **A field added at the end** is harmless. The Python structs are larger than the C ones. Each call starts from the library's
  `*_default_params()` and changes only the fields it knows.
- **A field inserted or moved in the middle** needs a Python class of its own. There is one class per layout, and `_abi.py` picks
  the right one when the library is loaded.

There is no class called only `LlamaModelParams` or `LlamaContextParams`. Use `_api.llama_model_default_params()` and
`_api.llama_context_default_params()`, which return the right one. Fields have the same name in every layout that has them.

### Layouts of `llama_model_params`

| Class | llama.cpp builds | Size | Change |
|---|---|---|---|
| `LlamaModelParamsV1` | up to b10103 | 72 | |
| `LlamaModelParamsV2` | b10105 to b10649 | 72 | `load_mode` replaces `use_mmap`, `use_mlock` and `use_direct_io`; `main_gpu` moves |
| `LlamaModelParamsV3` | from b10653 | 80 | `lazy_mode` inserted after `load_mode` |

| Field | V1 | V2 | V3 |
|---|---|---|---|
| `devices` | 0 | 0 | 0 |
| `tensor_buft_overrides` | 8 | 8 | 8 |
| `n_gpu_layers` | 16 | 16 | 16 |
| `split_mode` | 20 | 20 | 20 |
| `load_mode` | | 24 | 24 |
| `lazy_mode` | | | 28 |
| `main_gpu` | 24 | 28 | 32 |
| `tensor_split` | 32 | 32 | 40 |
| `progress_callback` | 40 | 40 | 48 |
| `kv_overrides` | 56 | 56 | 64 |
| `vocab_only` and the other flags | 64 | 64 | 72 |

To turn memory-mapping on or off, use `_structs.set_use_mmap()`. It works with every layout.

### Layouts of `llama_context_params`

| Class | llama.cpp builds | Size | Inserted field |
|---|---|---|---|
| `LlamaContextParamsV1` | up to b10354 | 152 or 160 | |
| `LlamaContextParamsV2` | b10355 to b11479 | 160 | `n_outputs_max_per_seq` |
| `LlamaContextParamsV3` | b11480 to b12190 | 168 | `moe_cache_size` |
| `LlamaContextParamsV4` | b12191 to b13574 | 176 | `moe_cache_cpu_share` |
| `LlamaContextParamsV5` | b13576 to b13732 | 184 | `kv_offload_dir` |
| `LlamaContextParamsV6` | b13733 to b13757 | 192 | `type_act` |
| `LlamaContextParamsV7` | from b13758 | 200 | `moe_cache_host_size` |

| Field | V1 | V2 | V3 | V4 | V5 | V6 | V7 |
|---|---|---|---|---|---|---|---|
| `n_ctx` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `n_batch` | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| `n_outputs_max_per_seq` | | 24 | 24 | 24 | 24 | 24 | 24 |
| `n_threads` | 24 | 28 | 28 | 28 | 28 | 28 | 28 |
| `ctx_type` | 32 | 36 | 36 | 36 | 36 | 36 | 36 |
| `rope_scaling_type` | 36 | 40 | 40 | 40 | 40 | 40 | 40 |
| `flash_attn_type` | 48 | 52 | 52 | 52 | 52 | 52 | 52 |
| `type_k` | 104 | 104 | 104 | 104 | 104 | 104 | 104 |
| `type_act` | | | | | | 112 | 112 |
| `moe_cache_size` | | | 112 | 112 | 112 | 120 | 120 |
| `moe_cache_cpu_share` | | | | 120 | 120 | 128 | 128 |
| `moe_cache_host_size` | | | | | | | 136 |
| `kv_offload_dir` | | | | | 128 | 136 | 144 |
| `abort_callback` | 112 | 112 | 120 | 128 | 136 | 144 | 152 |
| `embeddings` and the other flags | 128 | 128 | 136 | 144 | 152 | 160 | 168 |
| `samplers` | 136 | 136 | 144 | 152 | 160 | 168 | 176 |
| `ctx_other` | 152 | 152 | 160 | 168 | 176 | 184 | 192 |

LocaLM leaves `type_act` and `moe_cache_host_size` at the library's own default, which is off.

Two smaller structs have one layout each: `llama_batch` (56 bytes) and `llama_chat_message` (16 bytes).

### Two kinds of build numbers

Most builds come from `ggml-org/llama.cpp`. The AMD build for Windows comes from `lemonade-sdk/llamacpp-rocm`, which counts its own
builds. Its numbers also exist upstream, for other builds, so always name the project with a number. The numbers in the tables above
are upstream ones.

On x86_64 Linux, the CUDA build for the GTX 16, RTX 20, 30 and 40 series comes from `hybridgroup/llama-cpp-builder`, which uses the
upstream numbers. The one for the other NVIDIA cards comes from upstream.

The pinned builds are `_PINNED_TAG` and `_ROCM_TAG` in `localm/setup_llama/pins.py`.

## Layout check

`verify_abi()` in `_abi.py` runs in `load_lib()`, before any struct is passed by value. It needs no model and no GPU.

**Picking the layout.** It reads the bytes that the two `*_default_params()` functions return and compares them with the known
defaults of each layout. For the model parameters, the presence of the `llama_load_mode_*` functions also separates V1 from the
rest.

**Checking it.** It then reads the defaults through the chosen classes. The library is refused with `AbiMismatch` if, for example:

- `rope_scaling_type`, `pooling_type` or `attention_type` is not -1,
- a callback or sampler pointer is not empty,
- `split_mode` or `load_mode` has a value that does not exist,
- the window and batch sizes make no sense together.

Defaults that merely changed are noted in the log and in `localm doctor`, and the library loads. If the check itself cannot run, the
library loads too. `LOCALM_SKIP_ABI_CHECK=1` turns the check off. The layout is still chosen then.

### Check against the llama.cpp source

`scripts/check_llama_abi.py` compares the binding with a real `llama.h`:

```bash
python scripts/check_llama_abi.py                 # one llama.cpp version per known layout
python scripts/check_llama_abi.py --ref latest    # the newest llama.cpp release
python scripts/check_llama_abi.py --header PATH   # a header on disk
```

| It finds | Result |
|---|---|
| A field that moved | Fails |
| A field added at the end | Note |
| An enum value that changed its meaning | Fails |
| A new enum value | Note; see the warning below |
| A bound function with other arguments | Fails |
| A bound function that is gone | Fails; a note only if LocaLM asks for it first and the pinned build lacks it too |
| A changed speech interface in `libmtmd` | Fails |

Warning: a header does not show default values. A new enum value can become the default and then be refused by the layout check,
although this script passes. So when it reports a new value, add it to the binding and check what a real build returns.

CI runs the script against the newest release every week, and after a merge that touches the binding or `localm/setup_llama/`.

## Move to a newer llama.cpp

For the upstream builds:

1. Compare the headers: `python scripts/check_llama_abi.py --ref TAG`.
2. If a field moved, add a layout: a class in `_structs.py`, its detection in `_abi.py`, and an entry in `LLAMA_ABI_REFS` in the
   script. If the model parameters changed, look at `set_use_mmap()` too. Then update the tables on this page.
3. If there is a new enum value, add it to the module that owns the enum and to `_ENUM_BINDINGS` in the script.
4. Check that the build loads and answers:
   `python scripts/confirm_llama_runtime.py --tag TAG --backend cpu --backend vulkan --require-gpu --receipt confirm.json`.
   On a Windows computer with an AMD card, add `--also-measure hip`.
5. In `_PIN_CONFIRMATION` in `localm/setup_llama/pins.py`, mark exactly the backends that passed as `load + generate, measured`. The
   next step refuses if this table and the receipt differ.
6. Change the pin: `python scripts/bump_llama_pin.py --tag TAG --receipt confirm.json --write`. Without `--write` it only shows the
   change. It updates the checksums and the list of models with a draft head, and prints what is left to do.

For the AMD build on Windows, use `scripts/confirm_rocm_runtime.py` and `scripts/bump_rocm_pin.py` in the same way.

## API functions

`_api.py` binds a function the first time it is called. Functions that older builds lack have a check next to them, so callers can
ask first:

| Check | What it covers |
|---|---|
| `has_memory_api()` | Removing tokens from the KV cache, needed to reuse a prefix |
| `has_batch_ext_api()` | The newer batch functions; `llama_decode` and `llama_encode` use them when they exist |
| `has_embeddings_api()` | Embeddings |
| `has_rerank_api()` | Reranking |
| `has_encoder_api()`, `has_encode()` | Encoder-decoder models |
| `has_diffusion_api()` | Diffusion language models |
| `has_lora_api()` | LoRA adapters |
| `has_lazy_grammar()` | A grammar that starts at a trigger |
| `has_rejection_sampling()` | Checking a grammar beside the sampler chain |
| `has_penalties_sampler()`, `supported_samplers()` | Penalties for speech output, and the optional samplers |
| `has_backend_sampling()` | Sampling inside `llama_decode` |
| `mtp_hidden_state_available()` | Draft heads |
| `has_model_meta_api()`, `has_kv_head_api()`, `has_hybrid_api()` | Facts about the model |

`LlamaCpp` and `GgufBackend` give no embeddings. `localm/inference/embedder.py` uses the same bindings with an embedding model of
its own.

## The `LlamaCpp` class

```python
from localm.inference.backends.llamacpp import LlamaCpp

llm = LlamaCpp("/path/to/model.gguf", n_ctx=4096, n_gpu_layers=99)
messages = [{"role": "user", "content": "Hello"}]
for chunk in llm.create_chat_completion(messages, stream=True):
    print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)
llm.close()
```

In LocaLM only `GgufWorker` creates it. `n_threads=None` keeps the default of llama.cpp. `n_parallel` sets the number of slots. If a
projector file (`mmproj_path`) cannot be loaded, the model works with text only.

### Prompt

1. The chat template comes from the GGUF file.
2. Templates of Gemma 4, harmony (gpt-oss) and Qwen 4 are rendered in `_chat_formats.py`.
3. Every other template goes to `llama_chat_apply_template()`.
4. If there is no template, or llama.cpp does not know it, ChatML is used.

If the finished prompt already starts with a begin-of-text marker, none is added.

### Prompt cache

A prompt is computed in batches of at most 2048 tokens, because a larger batch than the context was created for ends the process.
What happens to the tokens already in the cache depends on the case:

| Case | What happens |
|---|---|
| Normal model | The part shared with an earlier request stays, and only the rest is computed |
| Model with a sliding window (Gemma, gpt-oss) | The same. llama.cpp before b13791 can lose old tokens of the window. If one is missing, the whole request is computed again |
| Model with recurrent layers, whose cache cannot drop single tokens | The cache goes back to a saved state inside the shared part (up to three are kept), or starts empty |
| The request needs a larger context | A larger context is created. The old cache is copied into it if most of it is still useful and system RAM allows |

If the KV cache of a larger context does not fit in video memory, it goes into system RAM. An image is never split when the shared
part is cut.

Results can differ slightly with the batch size, because the library uses other code for other sizes. So a reply can depend on
earlier requests, even at temperature 0.

### Sampler chain

```
[DRY] > [top-n-sigma] > top-k > [typical] > top-p > min-p > [XTC] > temperature > pick
```

The stages in brackets are added only when a request uses them. The last stage is a random pick or adaptive-p. At temperature 0,
greedy sampling replaces everything after DRY. With mirostat, the chain is DRY, temperature, mirostat.

- Penalties look at the last 64 tokens. LocaLM applies them itself, in front of the chain: it changes the logits of these tokens for
  the pick and puts them back. The stage of llama.cpp looks up every token of the vocabulary.
- `llama_sampler_sample()` already accepts the token. Do not call `llama_sampler_accept()` after it: the grammar would advance
  twice, which ends the process.
- The arguments of DRY changed within ggml 0.18.1. For that version, and for a build of the user's own, a DRY request is refused.
- A request that needs a missing sampler is refused.

### Grammar

A grammar stands beside the chain. The chain picks a token, and the grammar checks it. Only if it refuses the token is the whole
vocabulary masked and a new one picked. This is much cheaper than masking for every token.

With adaptive-p, or if the build lacks `has_rejection_sampling()`, the grammar is the first stage of the chain instead and masks the
vocabulary for every token.

With `grammar_lazy` and `grammar_triggers`, the grammar starts only when the text matches a trigger. If the build cannot do that, or
the triggers are missing, the request is refused.

### End of a reply

Many models end a turn with a marker that their file does not declare as an end token. `STOP_STRINGS` in `backends/base.py` lists
these markers for all backends:

- A marker that is one token in the vocabulary ends the reply as a token.
- Any other marker is searched for in the text, but only if the chat template contains it. Without a template, all of them are
  searched for.
- For harmony (gpt-oss), `<|end|>` is not in the list, because it ends one message of a reply.

The filter holds back the last characters of the text, because a marker can arrive in pieces.

After that, `scrub_stream()` in `localm/textnorm.py` removes leaked control markers. The debug log keeps the unfiltered text only if
the session mode allows chat text in it.

## Parallel slots

With `n_parallel` above 1, the context holds several sequences in one KV cache of `n_ctx` cells, so more slots need no more cache
memory. Models with recurrent layers need a little more for each slot. `SlotScheduler` runs one thread that makes all native calls.
Each step computes the next token of every running reply, and parts of waiting prompts, in one batch of at most 2048 tokens. Each
reply has its own sampler and grammar.

- Each slot keeps the tokens of its last request. A new request gets the free slot whose last prompt it continues, so several
  conversations stay in the cache.
- A reply reserves the length of its prompt, its token limit and 64 cells. Without a limit it reserves 512 cells at a time.
- If the cells are not enough, the cache of idle slots is given up first. Then the context grows, normally only if the larger cache
  fits in video memory. Otherwise the request waits its turn.
- If a combined batch fails, each sequence is tried alone, so only the faulty reply ends.
- A request with an image waits for the running replies and then has the model to itself.

The setting `parallel_slots` allows 1 to 16; `auto` uses up to 4. The number is lowered until it divides the batch size. With a
batch of 2048 tokens that leaves 1, 2, 4, 8 or 16.

The model keeps one slot if it is an encoder-decoder or diffusion model, if drafting is on, or if the build cannot manage several
sequences.

Replies computed together can differ slightly from the same replies computed alone, even at temperature 0. What one reply says does
not change another.

## Drafting

Drafting guesses several tokens cheaply and lets the model check them in one batch. The matching tokens are kept, and the first
wrong one is replaced by the model's own choice.

- The check uses the sampler of the request, so temperature, penalties and grammars work as usual.
- A batch of several tokens can round differently from single steps. If two tokens are almost equally likely, the reply can differ
  from the one without drafting.
- A request with an image or audio is answered without drafting.

The setting `spec_source` picks the source: `off`, `mtp`, `ngram` or `draft`. If it is not set, `mtp_enabled` decides between `mtp`
and `off`. All sources implement `DraftSource`.

### Draft head (`mtp`)

Some models have an extra head that predicts further tokens. `LlamaCpp` runs it in a second context, which needs video memory for
its own cache. `mtp_draft_tokens` allows 1 to 3 tokens per step (default 1).

It works only if all of this is true:

- The model has a draft head, and llama.cpp can run it for this architecture. The build is asked with `llama_model_has_mtp`. For a
  build without that function, `has_mtp_graph` in `_api.py` decides from the architecture, the number of draft layers and the build.
- The build passes on the hidden state of the model. Some builds export that function only under a C++ name; `_symbols.py` finds it.
- The cache can drop rejected tokens. A model with recurrent layers keeps extra copies of its state for this.

`_DraftPacer` compares steps with and without drafting while a reply runs. If drafting is slower, it pauses for 32 steps, then
longer, up to 256, and tries again.

### Repeated text (`ngram`)

This source looks for the last 3 to 5 tokens earlier in the conversation and proposes what followed them. It needs no second model
and no video memory. It pays when text repeats, for example when the model rewrites a file. `spec_draft_tokens` limits a proposal
(default 8, at most 16).

It remembers how often its proposals were right, and holds back the kinds that are often wrong.

### Smaller model (`draft`)

`spec_draft_model` names a smaller GGUF. It must use the same vocabulary as the main model and must not have recurrent layers. It
runs on the GPU if it fits there beside the main model, otherwise on the CPU. It never takes layers away from the main model.
`localm spec-drafts MODEL` lists the downloaded models that fit.

### How long a draft is

For `ngram` and `draft`, LocaLM measures at load how long steps of different sizes take. If drafting could not pay even with good
proposals, it is turned off for this model. Otherwise each step uses the length with the most expected tokens per second, based on
those times and on how many drafts were accepted lately. It corrects the times while replies run.

For models with recurrent layers a draft has at most 4 tokens.

### Why it does not draft

`mtp_status` and the status of the other sources say why drafting is off. The API returns the reason in `usage.mtp` and
`usage.speculation`; see [HTTP API](server-api.md).

| Status | Meaning |
|---|---|
| `disabled` | Turned off |
| `encoder-decoder`, `diffusion-model` | This kind of model never drafts |
| `no-mtp-metadata`, `unknown-architecture`, `no-mtp-graph:...`, `native-refused` | The model has no draft head, or llama.cpp cannot run it |
| `no-metadata-api`, `no-hidden-state-api`, `no-ctx-type-field`, `hidden-state-refused` | The llama.cpp build cannot run a draft head this way |
| `context-refused`, `draft-context-refused` | The second context could not be created |
| `rewind-unsupported`, `draft-rewind-unsupported` | The cache cannot drop rejected tokens |
| `draft-context-full` | The conversation has outgrown the context of the draft head |
| `ngram-cannot-pay`, `draft-cannot-pay` | Slower than without drafting |
| `draft-model-missing`, `draft-not-gguf`, `draft-load-failed` | The draft model cannot be loaded |
| `draft-unsupported-role`, `draft-vocab-mismatch` | The draft model does not suit this model |
| `error:...`, `draft-error:...`, `draft-prefill-error:...`, `draft-prefill-failed:...`, `draft-trim-error:...` | Drafting failed while it was set up or run |

To measure whether drafting pays on your computer, run `localm bench-mtp MODEL` or `localm bench-spec MODEL`.
