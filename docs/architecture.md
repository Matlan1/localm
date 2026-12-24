# Architecture

## Overview

localm core is a model loader plus a plugin engine. The CLI is a thin shell
over a pluggable inference backend, and everything above bare chat is a
plugin. The core design rule: the CLI knows nothing about inference;
inference knows nothing about CLI. They communicate through `Engine`, with
a few narrow, deliberate exceptions (`localm/cli/doctor.py` imports
the llama.cpp loader directly for GPU-probe diagnostics; `localm/cli/chat.py`
and `localm/cli/_core.py` import the backend exception types from
`inference/backends/base.py`; `localm/cli/chat.py` also reads capability
routing and compaction constants from `inference/`; `localm/cli/models.py`
imports `describe_gpu_placement` and `resolve_spec_draft_model` from
`inference/engine.py` and the private llama.cpp modules `_drafting` and
`_draftmodel`; `localm/cli/speak.py` imports `inference/speech.py`, the backend
exception types and `inference/backends/llamacpp/mtmd_gen.py`;
`localm/cli/rerank.py` imports `inference/reranker.py` and the backend
exception types; `localm/cli/maintenance.py` imports the private names
`_nonlocal_spec_reason`, `_EMBEDDING_PINS` and `_embeddings_dir` from
`inference/embedder.py`;
`localm/cli/rag.py` imports the default embedding model name from
`inference/embedder.py`). CHAT
is the protected, preinstalled plugin (#0); coder, browser, image, music,
video, rag, web, memory, voice (Whisper STT), tts (Kokoro in-browser TTS),
jobs (scheduled tasks), mcp, and the opt-in exllama inference backend
(NVIDIA, Linux) are all plugins layered on top.

```
CLI (localm/cli/)                  Plugin engine (localm/plugins/)
  └── Engine (inference/engine.py)   ├── engine.py    PluginManager
        ├── GgufBackend              ├── contract.py  Host / Surface / PluginSpec
        │     └── LlamaCpp (ctypes)  ├── catalog.py   first-party catalog
        └── HFBackend                ├── builtin/     store (read-only)
              └── HF Transformers     └── <data dir>/plugins/  installed
                    (+ native AWQ)
```

## Layering

[layering.toml](https://github.com/Matlan1/localm/blob/master/docs/layering.toml) declares the package's tiers, top to bottom,
and places every top-level unit under `localm/` in exactly one of them. The
rule is small: a module-level import may target only a unit in a lower tier;
units that share a tier are peers and never import each other at module
level; the package root (`localm/__init__.py`: the version, the update gate
and the record of the running process) sits below every tier and imports only
`procs`, its repair `procs_repair` and the debug log `debuglog`, which import
nothing of localm at module level. Only import statements that run at module import
time are covered: a function-local import (how a genuine import cycle is
broken), an `importlib` call, and a plugin loaded under its own module name
are outside it, and so are tests and scripts.

`scripts/check_hygiene.py` enforces the map in CI, and on every commit once
the pre-commit hook is installed (`python scripts/check_hygiene.py --install-hook`). It
also fails on a unit the map does not place, on a placed unit that no longer
exists, and on a unit placed twice, so the map cannot rot silently. There is
no allow-list: a tier carries exactly `name`, `role` and `units`, and any
other key is rejected. A new module goes in the lowest tier whose role fits
and that sits above everything the module imports at module level; moving an
existing unit between tiers is a design change and the pull request says why.

## Removing or renaming a config key or a response field

A test can depend on a name that never contains the one being removed.
Dropping the config key `managed_comfy_enabled` also dropped the `enabled`
field from `/api/comfy/managed-status`, and a test asserting
`body["enabled"]` kept failing while a search for the key found nothing.
Two tools cover that gap.

`scripts/check_hygiene.py` (check 10) reads every route whose handler
builds its JSON response from dict literals, and every test that reads a
top-level key from that route's response, and fails when the key is one the
handler cannot produce. It runs in CI's hygiene gate, before any test runs, and on every commit once
the pre-commit hook is installed. It does not see a handler
whose response comes from another module, a model class, a file or stream,
or a non-literal merge (that shape is open and not judged); a nested key; a
key read through a helper or a fixture rather than a `.json()` call in the
test function itself; or a GUI script reading the response.

`scripts/affected_tests.py` prints the test files a change affects: the
changed tests, every test importing a changed module, every test naming a
route path a changed module registers (or a module that imports a changed
one, since a request to the route runs the request models and helpers its
module imports), and every test naming a changed module or file. It reads the change from git (the branch's diff from
`origin/master` plus uncommitted work) and prints one path per line, so the
selection substitutes straight into a pytest command:

    pytest $(python scripts/affected_tests.py) -m "not integration"

`--why` prints the reason next to each file, `--files` takes an explicit
list instead of git, and `--depth 1` also follows the modules that import a
changed one. When following them would take the selection past a quarter of
the suite, the importer that the most test files import (a hub such as the
app factory or the config module) is left out, then the next, until the
selection fits; the narrow paths to the change stay in, and stderr names
each importer left out. The substitution above can never hand pytest an empty or a
whole-suite argument list: when nothing is affected the script prints
`tests/NO_TEST_FILE_IS_AFFECTED`; when the selection exceeds a quarter of
the suite it prints `tests/SELECTION_TOO_WIDE_FOR_A_TARGETED_RUN_SEE_STDERR`
and exits 3 (the change touches a module most tests import, and no targeted
run stands in for the suite there; `--list-wide` prints the selection
anyway); when the script itself fails it prints
`tests/AFFECTED_TESTS_FAILED_SEE_STDERR` and exits 1. None of those paths
exists, so pytest stops with "file or directory not found".

CI runs that selection on every pull request without the `full-ci` label.
The `python-pr-gate-plan` job in `.github/workflows/ci.yml`
(`scripts/run_affected_tests.py --plan-out`) computes the `--depth 1`
selection once, on ubuntu, after the lockfile check, the hygiene gate and
ruff. It never runs the whole suite: when the depth-1 selection is wider than
a quarter of the suite it runs the depth-0 selection instead, and a depth-0
selection that is still wider (a change to a module most tests import) runs
in full, with the job summary saying so. It fails when the selection is every
test file (a dependency-lock change, or a `tests/conftest.py` change that is
not a fixture, helper or constant the selector can follow), when a depth-0
retry selects nothing or fails, when the selector fails, prints nothing, names
a path that is not an existing test file, or cannot resolve the base ref it
diffs from. A change that fails the gate that way needs the two-platform
matrix with coverage, which runs on a PR carrying the `full-ci` label in place
of the gate.

Some test files read the source tree itself, for example to find every place
that starts a process. When a change selects such a file only for that
(`_TREE_SCANNERS` in `scripts/affected_tests.py`), just its tests that can read
the tree run, and a file listed in `_TEXT_SCANS`, whose scans compare nothing
but text, runs them on Linux only. The other tests of such a file follow the
same distance rule as any test file: one that reaches the change only through
more import steps than `--depth` follows does not run on the pull request, only
in the nightly and full runs.

The plan splits the selection into shards: one per 75 selected test files,
at most 5. For each platform it deals the test files to the shards, evenly by
the seconds in `tests/shard_durations_*.json`, and `python-pr-gate-shard` runs
each shard on ubuntu-latest and on windows-latest with its own files only, so a
wide selection runs in parallel and a test that skips on Linux (`skipif` not win32)
runs on every pull request that selects it. A change that selects no test
file runs no shard.
`python-pr-gate` (the Linux shards) and `python-pr-gate-windows` (the Windows
shards) are the verdicts: each fails unless the plan job succeeded and either
nothing was selected and no shard ran, or every shard of its platform
reported success and every selected test ran in exactly one shard.

The nightly and full runs (`test-shard`) split the whole suite over five jobs
per platform the same way: each job loads and runs only its own test files
(pytest gets the `tests` folder and `--shard-files` of `tests/_shard.py` the
list, since pytest reads the whole folder again for every file named to it), and
the `test` job fails unless the five together loaded every test file exactly
once.

`merge-policy` (`scripts/merge_policy.py`) is the one check that sums the
others up. It runs on every pull request once `python-pr-gate`,
`python-pr-gate-windows`, `lint`, `gui-tests`, `test`, `mutation-scope` and
`mutation-test` have finished,
whatever their results, and it is never skipped on a pull request, so a
needed job that was skipped or failed cannot read as a pass. It passes when
`lint` and `mutation-scope` succeeded, `mutation-test` succeeded when
`mutation-scope` selected any mutation shard (and otherwise did not fail when
it ran; skipped is neutral then) and, on a PR without the `full-ci` label,
`python-pr-gate` and `python-pr-gate-windows` succeeded and the change is not
a release (`VERSION` unchanged); on a PR with the label, when the `test` matrix and `gui-tests`
succeeded. `gui-tests` runs on both hosts on a pull request that
carries the label; without it, on both hosts when the change touches the GUI,
its tests, or a file they read (a built-in plugin's `static/` folder or
manifest, `localm/settings_schema.py`), and on the Linux host only when
`CHANGELOG.md` is the only such file. The two-platform matrix runs at release, not on
an ordinary pull request: a release PR without the label fails
`merge-policy` with the label named, and every other PR merges on the four
cheap jobs. Adding the label to an open PR leaves the earlier unlabelled
run's `merge-policy` in place next to the new one; the newest check run of
that name is the verdict. The summary also lists the matrix categories the
change touches, for the release run to know what it covers: the trust
boundary (`auth`, `scopes`, `tls`, `bindhost`, `netlisten`, `portmux`,
`netpolicy`, `netpin`, `pathsafe`, `config`), the plugin engine and contract
(`localm/plugins/*.py`), inference, the workers and the native binding
(`localm/inference/` except `routes/`, `_mp_spawn`, `_torch_gpu_probe`,
`setup_llama`, `runtime/`), packaging and the installers, and the CI
workflows and gates. None of those blocks a merge; the list lives in
`scripts/merge_policy.py`.

`master` is protected by a repository ruleset (`.github/rulesets/master.json`, applied with `gh api repos/<owner>/<repo>/rulesets`): no force-push, no deletion, and every change arrives through a pull request whose `merge-policy` check has passed (CodeQL is not a required check). No approving review is required. Only a `pull_request` run reports a check named `merge-policy`, so the skipped run the narrow `push` trigger creates on the same commit cannot stand in for it.

Scheduled runs on master. The nightly cron (00:07 UTC) runs `test`,
`gui-tests`, `optional-stacks`, `lint`, `voice-stack` and `proxy-tests`. The weekly cron (Monday 00:07 UTC)
runs those and, only on that cron, every mutation shard and the gate, `abi-check`,
`web-search-canary` and the two pin-currency checks. A
weekly-only job's `if:` tests `github.event.schedule == '7 0 * * 1'` or a
weekly night run;
`tests/test_ci_schedule_split.py` evaluates every job's `if:` under each
trigger.

`.github/workflows/nightly.yml` starts the night's runs just after 00:01 UTC:
it waits in environments that hold only a wait timer (`wait-720-min` down to
`wait-45-min`, set in the repository's settings) and then dispatches `ci.yml`,
CodeQL, Fuzz, the macOS smoke and, on Tuesdays, the wheel smoke with their
`nightly` input. Their crons are the fallback: `scripts/schedule_gate.py` lets
one run of a workflow do a night's work.

`.github/workflows/macos-smoke.yml` installs localm on an Apple Silicon runner
with `setup.sh --yes`, then checks `localm doctor`, that the backend
auto-pick is Metal, that `localm serve --no-model` answers `/v1/models`, that a
tiny GGUF model loads and generates on the CPU, and a small test selection. It
runs nightly, on a dispatch, and on pull requests that touch `localm/hwdetect*`,
`localm/instances.py`, `localm/sysprog.py`, `localm/updater.py`,
`localm/uv_tool.py`, `localm/setup_llama/`, `localm/inference/backends/`,
`setup.sh` or the workflow file. It is not a required check: it is not in `merge-policy`'s `needs`.

`mutation-test` is the mutation-testing gate for the trust boundary: the
eight modules in `[tool.mutmut] only_mutate` (`pyproject.toml`).
`mutation-scope` (`scripts/mutation_scope.py`) picks the shards a run needs:
every module on the weekly schedule and on a dispatch; on a pull request
carrying the `mutation-test` label, the modules its diff touches (a changed
module, a changed test file that exercises one per
`scripts/mutation_test_map.json`, a test helper or fixture such a file names,
or every module when the gate itself, the `[tool.mutmut]` table, a
`mutation-*` job or `tests/conftest.py` and what it imports changed). A pull
request without the label runs no shard; its notice names the modules it
touches. Each selected module runs as one `mutation-run` shard, or as several
parts for a module listed in `scripts/mutation_parts.py` (`auth` and `config`,
five each). A shard runs mutmut (`scripts/mutmut_run.py run "<pattern>"`,
`localm.<module>.*` for a whole module, under a random `PYTHONHASHSEED` it
prints first) and uploads its result file; `mutation-test` merges them and runs
`scripts/check_mutation_floors.py --modules` on the selected modules against the committed baseline
`scripts/mutation_baseline.json`. The baseline records every mutant's
disposition - `killed`, `survived` (a known gap, counted against the score),
`{"equivalent": "<reason>"}` (excluded, never silently) or
`{"unstable": "<reason>"}` (an outcome that differs between runs of the same
source and tests: excluded and never a regression) - plus a per-module
score floor and the `controls`: concrete mutants, at least one per
security-decision class (a weakened scope check, an authorization fallback
flipped to allow, a skipped SSRF redirect re-validation, a widened
net_mode=off exemption, a path-confinement bypass, a loopback classifier
that accepts an unparseable host, an empty, unknown or expired key accepted, a
cache-containment variable dropped for a child process, certificate
verification switched off or inverted, a server given a certificate serving
plain HTTP), that must stay killed. The gate fails on
a score below its floor, a mutant recorded as killed that now survives (a
weakened test or a nondeterministic outcome; the message names the re-run
that tells them apart), a mutant with no disposition
(new, or in a function whose code changed; a docstring, comment or formatting
edit does not count), a control not killed or
recorded as unstable, an incomplete run, or a test-file edge mutmut's stats
recorded that `scripts/mutation_test_map.json` lacks. Modules that did not
run keep their committed baseline. The job uploads a proposed baseline and
map (`mutation-baseline-proposed`, floors ratcheted up, equivalent and
unstable entries kept, no map edge dropped) so a
changed function's new mutants can be classified and committed without a
local run; mutmut itself runs on Linux only. A labelled pull request whose
shards ran cannot merge without a green `mutation-test`. `mutation-scope` fails
when it cannot compute the diff or read the map, and `merge-policy` fails
with it. The two decision classes that
live in the app assembly (`localm/inference/app_assembly/security.py` and
`diagnostics.py`) rather than a mutated module - an unsafe route exempted from
the origin gate, and `bind_host` replaced by the peer address - are pinned by
`tests/test_trust_boundary_controls.py`.

So before removing or renaming a config key, a route, or a response field:
search for the old name and for every field name the route derives from
it, run the hygiene check, and run the affected selection.

## Engine

`Engine` auto-detects the backend from the model path (`.gguf` file or
Ollama `sha256-*` blob to `GgufBackend`, directory with `config.json` to
`HFBackend`), exposes `chat_stream(messages, ...)`, `embed(texts)`, and
`count_tokens(text)`, and reloads the backend transparently when something
unloaded it (e.g. image generation borrowing the VRAM).

## Model loading isolation

Both backends run the real model - and every native call it makes - inside a
disposable child process, never in the server process itself:

- **GGUF** (`llamacpp/_worker.py`'s `GgufWorker`, spawned by `_runner.py`):
  `llama_model_load_from_file` and every later native call (context growth,
  token-by-token decode) can hard-abort the whole process on a native
  CUDA/HIP driver failure, which no Python `try`/`except` can catch. The
  model's entire lifecycle - load, generate, grammar-check, unload - runs in
  the child, so a native abort kills only that child; the parent reports it
  as a clean, catchable error and reloads fresh on the next request.
- **HF Transformers** (`_hf_worker.py`'s `HFWorker`, spawned by
  `_hf_runner.py`): the tokenizer, `model.generate()` and a torch forward
  pass are equally uninterruptible from Python, so a hang there would
  otherwise burn a slot in the server's shared thread pool permanently.
  Isolating it is what makes such a hang killable without restarting the
  server.

`GgufBackend`/`HFBackend` are thin parent-side proxies. `GgufBackend` runs a
preflight VRAM check in the parent before a child is even spawned, so a load
that can never fit fails fast without paying a process-spawn cost.
`HFBackend` has no such preflight; it does two other parent-side checks
(custom-code trust, tokenizer regex safety) and leaves VRAM budgeting to the
spawned child, during `device_map` construction.

## GgufBackend and the ctypes binding

`GgufBackend` wraps `LlamaCpp`, a pure-ctypes binding to the native llama.cpp
library (`llama.dll` on Windows, `libllama.so` on Linux, `libllama.dylib` on
macOS; no llama-cpp-python). Key behaviour:

- **Dynamic context window**: contexts start at `n_ctx` and are rebuilt
  larger in `n_ctx_grow` steps, capped at `n_ctx_max`; `ctx_auto` sizes the
  cap at load from the free memory the KV cache lands in (VRAM for the
  layers on the GPU, system RAM for the layers on the CPU). Prefill is always chunked (at most 2048 tokens per decode).
- **KV prefix reuse**: between calls the common token prefix with the
  previous request stays in the KV cache (llama_memory_* API, probed at
  runtime); only the new suffix is prefilled.
- **Parallel slots (continuous batching)**: with `parallel_slots` above 1 the
  context holds that many sequences in one unified KV cache and a scheduler
  thread in the worker decodes every running reply in one batch per step, each
  sampled with its own sampler (so a grammar binds only its own reply) and each
  keeping its own cached prefix. See [llamacpp-binding.md](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md).
- **Sampler chain**: grammar (GBNF), repetition penalty, top-k, top-p,
  min-p, temperature, dist; greedy when temperature is 0. A request can add DRY,
  top-n-sigma, typical, XTC, dynamic temperature, adaptive-p or mirostat.
- **Multi-Token Prediction (MTP) speculative decoding**: a model trained
  with its own next-n draft head can draft tokens and verify them in one
  batch through a dedicated draft context, instead of a separate draft model. Off
  by default (`mtp_enabled`) and engages only where the runtime can build
  and feed a real draft head for that model; see
  [llamacpp-binding.md](https://github.com/Matlan1/localm/blob/master/docs/llamacpp-binding.md) for the mechanism.
- **N-gram (prompt lookup) speculative decoding**: any model can draft the
  tokens that followed the same few tokens earlier in the conversation and
  verify them the same way, with no second model and no extra VRAM. Off by
  default (`spec_source`); `localm bench-spec` measures whether it pays.
- **Draft-model speculative decoding**: a smaller model sharing the loaded
  model's vocabulary (`spec_draft_model`) drafts on its own context, split over
  the loaded model's GPUs when it fits beside it and on the CPU otherwise, and
  the loaded model verifies the drafts the same way. Its costs are measured at
  load and each step drafts the length that pays best. Off by default
  (`spec_source` `draft`); `localm spec-drafts` lists the downloaded models that
  fit.
- **Output filtering**: a stop-string filter handles end-of-turn sequences
  split across tokens; an internal-marker scrubber (`localm/textnorm.py`)
  strips thinking-channel tags and leaked chat-template control tokens some
  finetunes emit as text. Chat output is always scrubbed; debug mode
  additionally logs the raw, unscrubbed text.
- **VRAM pre-flight**: free VRAM is checked against model size before load.
  If the model could never fit even on an empty card, load is refused
  outright; if something else is merely using the VRAM, it is a warning and
  the load continues.
- No fallback by design: if the DLL cannot be loaded, `load()` raises a clear
  error pointing at `localm setup-llama`.

## HFBackend and native AWQ

`HFBackend` drives HuggingFace `transformers` (`AutoModelForCausalLM` /
`AutoProcessor`) for model directories `GgufBackend` cannot load - anything
without a `.gguf` file, including multimodal checkpoints such as
Gemma4UnifiedForConditionalGeneration (text + image + audio). GPU use goes
through `torch.cuda`, which maps to ROCm on AMD systems running PyTorch+ROCm.
A reply ends at the model's own role and turn markers by the GGUF backend's
rule (`backends/base.py`): as a token where the marker is one token of the
vocabulary, as text only where the chat template contains it. The reply text
leaves out the model's special tokens except its turn openers and the
markers of a Kimi tool-call section, which `textnorm` reads: a turn opener
inside an open tool call leaves that call unfinished, and a Kimi section
becomes the reply's `<tool_call>` blocks.

`localm/inference/backends/awq.py` registers a native AWQ (Activation-aware
Weight Quantization) quantizer into `transformers`' own
`AUTO_QUANTIZER_MAPPING` the first time the HF worker imports
`transformers`. A HuggingFace AWQ 4-bit checkpoint (`quantization_config`
naming `"awq"` in its `config.json`) then loads and runs through the normal
`from_pretrained` path with no extra flag - `NativeAWQLinear` dequantizes
each packed 4-bit layer on the fly during the forward pass. This works
across Windows ROCm, Linux ROCm, NVIDIA CUDA, Intel XPU and CPU without
external compiled dependencies (gptqmodel, autoawq, torchao), which either
do not build on Windows ROCm or are not installed by default. Multimodal and
hybrid-attention layers that AWQ checkpoints leave unquantized (vision
towers, projectors, some hybrid-attention sublayers) are skipped and kept in
their original precision.

## Plugin-supplied inference backends

A plugin can offer a backend for model files or folders the built-in GGUF and
Hugging Face backends refuse. It calls `Host.register_inference_backend` with
an `InferenceBackendDescriptor` (`claims`, `create`, optional `refusal`) and
declares `capabilities = ["inference-backend"]` in its manifest.
`inference/backend_registry.py` holds the registered descriptors;
`engine.create_backend` asks the built-ins first, then the descriptors in
registration order, and the first whose `claims` returns True builds the
backend. The descriptor is dropped when the plugin is disabled or uninstalled.
The `exllama` store plugin (EXL2 and EXL3 models, NVIDIA GPU, Linux) is the one
first-party user.

## HTTP server

`inference/http_server.py` builds the FastAPI app (`create_app(engine)`) and
holds the shared inference state; the route handlers themselves live in
`inference/routes/` modules (chat, models, config, keys, session, admin,
system, gpu, peer_routing, plus the `ollama`, `anthropic` and `responses`
compatibility surfaces). The plugin management API is mounted separately, by
`localm/plugins/engine.py`. `create_app()` reads as the boot order: it
resets the engine registry and opens the session audit (module globals that
`http_server` owns, as does the lifespan that starts the background services),
then calls the stateless steps in `inference/app_assembly/`: exception
handlers, `app.state`, the kernel diagnostics routes, the security middleware
(CORS, the origin and shell-token gate, the CSP headers, the docs guard), the
transport middleware, the metrics middleware and `/metrics` route (only when
`metrics_enabled` or `LOCALM_METRICS` is on), the route groups and, last, the
plugin engine. The
middleware order is load-bearing and pinned by
`tests/test_create_app_characterization.py` and `tests/test_app_assembly.py`.
The synchronous `engine.chat_stream()` runs in a thread; tokens cross into
the event loop via `call_soon_threadsafe` and stream out as SSE. Admission is per loaded model (an `InferenceGate` per
display name), not global - two concurrently loaded models can generate at
once, and one GGUF model generates up to its `parallel_slots` replies at once
while loads and unloads of it wait for them and run alone. Endpoints are documented in
[server-api.md](server-api.md).

`inference/capability_routing.py` decides, for a chat request that is not
pinned, whether the model that would answer can actually serve it (vision,
tool use, reasoning, context length) and picks an installed chat model that
can when it cannot; `http_server.plan_capability_route()` builds the
request's `CapabilityNeeds` and `routes/chat.py` applies the decision, loading
a routed model with `get_engine(..., activate=False)` so it does not become
the model unnamed requests resolve to. The same planner serves the clients
that choose a model themselves: `cli/chat.py`'s `_TurnRouter` for `localm
run`, the MCP server's `EngineCache.route`, and the jobs runner's
`_served_engine`. `peer_routing.py` forwards a chat request straight to
another localm instance on this machine that already has the model loaded,
matched by model file through the loaded-model list each running instance
reports to `gpu_registry`'s live peer detection, after verifying the forward target resolves to loopback.

## Conversation compaction

`inference/compact.py` summarises older chat turns through the model when a
conversation reaches 70% of the context ceiling, keeping the system prompt
and the last four messages or more verbatim. The kept tail starts at a
message the user wrote where one is available (not a tool event or tool
result); when the only such message is among the last three, the tail starts
there and is shorter than four; the latest request is carried verbatim into the summary when it falls
outside the tail, and roles keep alternating.
Each summary request, prompt and reply budget together, is sized to fit the
context window when the window is known and leaves room for one; removed
turns that do not fit one request are summarised in rolling passes, oldest
first, each pass carrying the summary so far. Passes are capped at eight:
past that, turns are excerpted more briefly, and if they still do not fit,
the oldest and newest passes are kept and the count of turns left out between
them is noted.
The summary is written with the model's reasoning channel off; when it still
comes back empty, the bridge carries a bounded digest of excerpts from the
removed turns instead, and compaction never raises. Used by `localm run`
interactive chat and by the server before a chat request that nearly fills
the context; a client disconnect stops the server's summary generation.
A loaded model's context grows in place, without a reload, up to the ceiling
the model computes from the free VRAM and system RAM; before a prompt that
passes the reported ceiling the server asks the model to compute it again from
the memory available now. Only a conversation past that ceiling is compacted.
A reload to grow the window is a last resort, made at most once per model and
logged as a defect.
The server compacts down to half the window, keeping as many recent messages
as fit, and keeps each summary in memory per engine, keyed by a hash of the
messages it covers: a later request that resends the same conversation gets
the same summary back with no model call while it fits, and once it no longer
fits only the messages after the summarised part are summarised, continuing
from the stored summary. Nothing of this cache is written to disk. The
GUI (itself a plugin surface now) implements the same protocol client-side.
The coder agent has its own GBNF-structured compaction in the
`localm/plugins/coder/agent/` package, which also carries the current request
verbatim into its summary.

## Plugin engine

Everything above bare chat is a plugin, managed by `PluginManager` in
`localm/plugins/engine.py`. A plugin ships a `plugin.toml` manifest
(`[plugin]` + `[surface]` tables) plus a module exporting `register(host)`
and `unregister()`.

**Two locations.** The *store* is `localm/plugins/builtin/` (the bundled,
read-only first-party plugins listed above). *Installed* plugins live under
`<data dir>/plugins/`. Installing copies a plugin from the store into the
installed location. Three first-party packages sit outside the store:
`localm/plugins/coder/` (the coder agent that the `coder` store plugin
imports), `localm/plugins/mcpserver/` (the MCP server behind the `mcp` store
plugin) and `localm/plugins/gui/` (the web GUI, attached to the server by
`attach_gui` and not a plugin).

**States.** A plugin is *active* only when it is both installed (present under
`<data dir>/plugins/`) and enabled (listed in `config["plugins_enabled"]`); the
store also tracks what is *available* (in the catalog but not yet installed).
By default only chat is active. See [plugins.md](plugins.md) for the full model.

**Chat is plugin #0.** CHAT is protected and preinstalled; it cannot be
disabled or uninstalled.

**Contract.** `localm/plugins/contract.py` defines the contract a plugin
sees: the dataclasses `Surface` and `PluginSpec` (manifest shape),
`ModelRoleDescriptor`, `InferenceBackendDescriptor` and `PluginSettingField`, and the `Host` protocol (the
API the engine hands to `register`). The host exposes `mount_router`,
`mount_static`, `add_settings`, `register_tab`, `plugin_config`,
`save_plugin_config`, `engine`, `audit`, `browse_dirs`, `track`, `register_model_role`,
`register_inference_backend`, `register_chat_hook` and the caller checks
`caller_is_owner`, `caller_principal` and `caller_owns`; the concrete `PluginHost` adds
`driving_engine` and `on_startup`. `catalog.py` holds the static first-party catalog.

**Lifecycle.** `PluginManager` discovers installed plugins, then
`load_enabled` mounts each active plugin at runtime through `PluginHost`
(`mount_router` for FastAPI routes, `mount_static` for assets). Enable and
disable toggle the config entry; install copies store -> installed (and
enables), uninstall removes the installed directory. Mounting and unmounting
happen at runtime without restarting the server.

**api_version gating.** Each manifest declares the contract version it
targets; the engine refuses to load a plugin whose `api_version` it does not
support, surfacing an error rather than crashing.

**Capability scopes.** Every plugin declares a capability scope, and the HTTP
routes it mounts are gated to that scope and must sit under `/api/` or `/v1/`.
The scope gates those routes only. Third-party plugins run unsandboxed
in-process, so install only code you trust. Chat hooks are transforms, not
controls (see [plugins.md](plugins.md)).

See [plugins.md](plugins.md) for the full authoring guide. A broken plugin
warns and is skipped, never crashing the host.

## Debug mode

`debuglog.py` implements `--debug`: a shared log file under
`<data dir>/logs/` (path carried in `LOCALM_DEBUG` so child processes append
to the same file), HTTP request timing, and redirection of the native
llama.cpp stderr into the log so crash abort reasons are captured instead
of suppressed.

## Protocol

`inference/protocol.py` defines Pydantic v2 models for the OpenAI wire
format: `ChatRequest`, `CompletionRequest`, `EmbeddingRequest`, `Message`
(string or multipart content), `ChatChunk`/`ChatResponse`, and `UsageInfo`
including `ttft_ms` and `tokens_per_sec`.
