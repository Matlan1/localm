# GPU Setup

## Choosing a backend (`setup-llama --backend`)

The installer detects your GPU and provisions the matching llama.cpp backend; you
can also do it (or change it) directly:

```bash
localm setup-llama                      # auto-detect
localm setup-llama --backend vulkan     # any GPU
localm setup-llama --backend cuda       # NVIDIA
localm setup-llama --backend amd-rocm   # AMD, self-contained (Windows only)
localm setup-llama --backend hip        # AMD, upstream ROCm build (Linux: needs a system ROCm 7 or newer)
localm setup-llama --backend sycl       # Intel
localm setup-llama --backend metal      # Apple Silicon (macOS only)
localm setup-llama --backend cpu        # no GPU
localm setup-llama --from <build dir>   # your own llama.cpp build
```

See the table below for what each backend needs and when to pick it.

| Backend | Runs on | Notes |
|---|---|---|
| `vulkan` | any AMD / NVIDIA / Intel GPU | the universal fallback - only the normal display driver, no CUDA/ROCm/oneAPI toolkit; auto-picked for Intel on Linux, for AMD on Linux without ROCm 7 or newer, for an AMD chip neither `amd-rocm` nor `hip` has, for Intel graphics before the 11th generation, and when the graphics card could not be read (it then runs on the CPU if there is no usable card) |
| `cuda` | NVIDIA | auto-picked on every OS; setup fetches the CUDA runtime for you (no Toolkit) on both Windows and Linux, then load-tests and offers vulkan/cpu if it cannot load |
| `amd-rocm` | AMD RX 6000/7000/9000, Radeon PRO W6000/W7000, Radeon AI PRO R9700, Radeon 8060S/890M/860M/780M, Instinct MI100/MI200 (gfx103X/110X/1150/1151/1152/1153/117X/120X/908/90a), Windows only | self-contained ROCm build matched to your card's family (bundles its runtime, no toolkit needed); auto-picked on Windows for those cards; on Linux use `hip` or `--from` instead |
| `hip` | AMD RX 5000/6000/7000/9000, Radeon 610M to 890M and 8060S, Instinct MI100 and newer on Linux | upstream ROCm build; on Windows setup also fetches the ROCm libraries it links (hipBLAS, rocBLAS and their kernels for your GPU) from AMD's own packages, so no HIP SDK install is needed; on Linux it needs a system ROCm 7 or newer; auto-picked on Windows for an AMD chip that `hip` has and no `amd-rocm` build does, and on Linux when a system ROCm 7 or newer is installed and the build has the chip |
| `sycl` | Intel GPU (Arc/Battlemage, or an 11th-gen+ Core integrated GPU) | self-contained on Windows (bundles the oneAPI runtime) and auto-picked there; needs a system oneAPI install on Linux, so it stays opt-in there |
| `metal` | Apple Silicon | auto-picked on Apple Silicon (Intel Macs get `cpu`); experimental, Metal inference unverified - see the note below |
| `cpu` | no GPU | always works |

Binaries come from official [llama.cpp](https://github.com/ggml-org/llama.cpp)
releases (AMD uses a self-contained build); the loader auto-detects the GPU at
runtime.

setup fetches the build for the CPU architecture of localm's own Python:
an Intel Mac gets the macOS x64 build and Apple Silicon the arm64 one. llama.cpp
publishes no macOS x64 build after b13171, so an Intel Mac installs llama.cpp b13170
while other machines install the newer release this localm pins. It publishes no Linux
ROCm build after b13468 either, so `hip` on Linux installs llama.cpp b13361. On ARM64
Linux and ARM64 Windows, `cpu`, `vulkan` and `cuda` have a build, and `cuda` is
for Blackwell-class and newer GPUs only (upstream builds ARM64 CUDA on the 13.x
line only), so an older NVIDIA GPU there is set up with `vulkan`. On ARM64 Linux
the CUDA build and its runtime bundle both come from upstream's release. A backend with no build for the machine's architecture is
refused with the list of backends that have one. Any other architecture (s390x
has `cpu` only) needs your own build: `localm setup-llama --from <build dir>`. **macOS/Metal is experimental and its inference is unverified - treat it as best-effort.**
CI on an Apple Silicon runner checks the install, the Metal auto-pick, `localm
doctor`, a server with no model, and a tiny model loading and generating on the
CPU (0 GPU layers); it does not run Metal inference. If inference fails or hangs
on macOS, run on the CPU with `localm config n_gpu_layers 0` (or `-g 0` on
`localm run` / `localm serve`). `--backend cpu` does not do this on Apple
Silicon: it installs the same arm64 build as `metal`.

Before anything is kept installed, setup **load-tests** the library - and that
load includes localm's own ABI check: does this exact build's struct layout and
enum values still match what localm's native bindings expect (an upstream release
has broken this before without changing the visible API). A build that fails is
never left installed: for a vendor backend (cuda/hip/sycl/amd-rocm) setup
explains why and offers the universal Vulkan build instead; `vulkan`/`cpu` are
themselves the universal builds, so a failure there instead names the missing
piece and offers a retry, then - if you decline or it still fails - lets the
rest of setup continue so you can provision a runtime later instead.

**On Linux**, every `cpu`/`vulkan` build upstream publishes links against the
system's OpenMP runtime (`libgomp.so.1`) but does not ship it, so a bare/minimal
distribution image can be missing it. setup bundles a copy automatically (the
same way manylinux Python wheels do), so this normally never comes up. If a
load still fails naming a *different* missing `.so`, that is a genuine system
dependency - e.g. `libvulkan1` (or your GPU vendor's Vulkan ICD) for the
`vulkan` build - install the named package and retry.

## Managing the runtime after install: pin, switch, or roll back

Once a backend is provisioned, `setup-llama` can also change or revert it in
place:

```bash
localm setup-llama --tag b10355     # install exactly this llama.cpp release and pin it
localm setup-llama --tag latest     # track upstream's newest release (untested by localm)
localm setup-llama --tag default    # back to the build localm ships and confirmed
localm setup-llama --rollback       # back to the previous build recorded for this backend
localm setup-llama --backend cuda   # switch backend on a machine that already has one
```

By default you get the newest upstream release localm has confirmed works
(`default`); an upstream release that turns out broken on your hardware is exactly
what `--rollback` is for. Both `--tag` and `--rollback` stick, including across
`localm update`. When an update brings a build that does not load on your machine, the
update keeps the build you had (as long as that one still loads), finishes everything
else, and `localm doctor` names the kept build, why, and the command to try the new one
again. `localm doctor` shows which build is installed and whether it is
pinned. With no `--backend`, `--tag` and `--rollback` act on the installed backend
when it is one localm provides; over a build of your own (`--from` or `--url`),
`--tag` installs the detected backend and `--rollback` is refused. The `amd-rocm`
backend takes neither: its build is fixed by the localm release, so a pin does not
change it and `--rollback` is refused. Naming the backend that is already
installed, with no `--tag`, keeps it; in a terminal it asks whether to download it
again (or, when this release ships a newer build, whether to update to it), and
`--force` re-downloads without asking.

The same actions are in the GUI under **Settings -> System -> Updates -> Inference
runtime**: a **Check for runtime update** button (compares what is installed
against what `setup-llama` would install right now, without downloading
anything), an **Update runtime** button once a change is available (pick a
different backend or an exact build first, or leave both blank to just refresh the
current one), and a **Roll back** button that appears whenever an earlier build is
on record for the installed backend. This is also how a GUI-only user installs a
runtime for the first time on a machine that has none, or switches backend,
without touching a terminal.

## After a change of the graphics card

When localm was set up for other hardware and your card is not used because of it, it
says so: `localm run` and the coder before your next question or at the end, `localm serve` and
`localm gui` at every start (on the console and in the log), and `localm doctor`. For
example: "Your RX 9070 XT is not used: LocaLM was set up for an NVIDIA card and runs on
the processor." Then:

```bash
localm setup-card           # shows what it will do and how much it downloads, then asks
localm setup-card --yes     # without asking
localm setup-card --later   # not now: quiet until the card or an installed part changes
```

It replaces the llama.cpp runtime, localm's PyTorch, the PyTorch of the managed ComfyUI
and the engine for pictures and videos, each only where it was made for other hardware,
and puts a saved Main GPU or GPU split back to automatic. PyTorch that is in use is
replaced when localm is started the next time. A PyTorch you installed yourself stays.

localm does not download another runtime for a new card by itself when it starts.
`localm update` names it before it asks, when the update exchanges the runtime for your
card.

localm stays quiet when a card is only unplugged and no other card is left (unless
models would stop on the AMD graphics inside the processor), when the graphics cards
could not be read, for a llama.cpp build of your own (ComfyUI's PyTorch is still looked
at), in the container image, on macOS, and when GPU layers is
set to 0. If you chose the `cpu` backend while a card was in the PC, that is kept without
a word.

## AMD (ROCm / HIP)

localm uses the native llama.cpp HIP (ROCm) build for AMD GPUs (`llama.dll` on Windows, `libllama.so` on Linux). No Python GPU packages are needed for GGUF inference: only the prebuilt native libraries.

`--backend amd-rocm` reads your card's chip (for example `gfx1201`) from the
HIP runtime the AMD display driver installs, or from the card's name when that
cannot be read, and fetches the matching self-contained build automatically:
gfx103X for RX 6000 and Radeon PRO W6000, gfx110X for RX 7000, Radeon PRO W7000
and the Radeon 780M/760M/740M, gfx120X for RX 9000 and Radeon AI PRO R9700,
gfx1151, gfx1150 and gfx1152 for the Radeon 8060S, 890M and 860M, and the
gfx1153, gfx117X (gfx1170 and gfx1171), gfx908 and gfx90a builds for those chips. Setup recommends it for those
cards, also beside Intel graphics. This is Windows only; on Linux use `--backend hip` (needs a
system ROCm 7 or newer) instead.

Setup lists the builds for the card it finds: first the ones that run on this PC, with the
recommended one marked, then the ones for other hardware and what they need. Every entry can be
picked. When setup runs again, the installed build comes first as long as it can use your card. A
backend you chose earlier that could not be used then is offered first instead. The entries are
marked "installed", "your earlier choice" and "recommended".

On Windows, a card whose chip no `amd-rocm` build contains, but whose kernels AMD
publishes for the upstream `hip` build, gets `hip`: the RX 5000 series (gfx1010,
gfx1011, gfx1012) and the RDNA2 chips gfx1033, gfx1035 and gfx1036 (Steam Deck,
Radeon 680M, 660M, 610M). Setup fetches the ROCm libraries it needs, so no
toolkit is needed; if the build cannot be completed or does not load, setup
installs vulkan and says so. A chip that neither build has gets vulkan. An
update of an install that records `amd-rocm` on such a chip moves it to `hip`;
running `localm setup-llama --backend amd-rocm` yourself keeps what you asked
for. The choice by chip rests on the GPU targets in the published builds; it has
not been run on those chips.

That build's own CPU backend uses no SIMD instructions, so setup also installs
the AVX2/AVX-512 CPU backend from the same llama.cpp commit (the variant this
CPU supports best) over it. Work that runs on the CPU, such as Mixture-of-Experts
weights kept in system RAM, runs about twice as fast with it. An install made
before this shows a runtime update; `localm setup-llama --backend amd-rocm
--force` applies it.

### gfx1030 (RX 6000 series: Navi21)

The layout below is illustrative for the gfx103X build specifically - RX 7000
(gfx110X) and RX 9000 (gfx120X) follow the same shape with their own DLL set,
fetched the same way.

Required DLLs (load order matters):

```
ggml-base.dll
ggml-cpu.dll
ggml-hip.dll        ← GPU compute via ROCm HIP
ggml.dll
llama.dll
```

The DLL directory is auto-detected. To use a custom location:

```bash
set LLAMA_CPP_LIB=D:\path\to\llama.dll
localm run mymodel --prompt "hello"
```

Or set it permanently in your shell profile.

### Building from source (optional)

If you want to build `llama.dll` yourself from the llama.cpp source:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j8
```

Output: `build\bin\Release\llama.dll` and sibling `ggml*.dll` files.

> `-DGPU_TARGETS=gfx1030` targets RX 6000 (RDNA2). For another AMD GPU set it to
> your card's gfx arch (e.g. `gfx1100` for RX 7000 / RDNA3). On Linux,
> `localm setup-llama --backend hip` downloads upstream's prebuilt ROCm build,
> which loads against the ROCm/HIP runtime installed on the system (it does not
> bundle one); to use a build you compiled, run `localm setup-llama --from
> <build dir>`.

### Verify GPU is being used

Run with a 13B+ model and watch VRAM usage in Task Manager or `rocm-smi`.  
Started with `--debug`, localm writes the runtime's start-up lines to the debug
log (`<data dir>/logs/`). They begin with:

```
ggml_cuda_init: found 1 ROCm devices (Total VRAM: 16368 MiB):
```

followed by one `Device N:` line per GPU, naming the card and its architecture
(`gfx1030` for an RX 6000).

To limit GPU layers (partial offload):
```bash
localm run mymodel --gpu-layers 20 --prompt "hello"
```

## NVIDIA (CUDA)

The installer recommends **`cuda`** for NVIDIA on **both Windows and Linux**
(self-contained - see below). The universal alternative is
`localm setup-llama --backend vulkan` (runs on the NVIDIA GPU through the
normal driver, no CUDA toolkit) if you would rather skip the runtime download.

On **Windows** this is a guided, self-contained path: setup checks your
driver, then fetches BOTH the CUDA `llama` build and the matching `cudart`
runtime bundle from the same llama.cpp release, so **you do not need to
install the CUDA Toolkit** (the driver must support CUDA >= 12.4 for most GPUs;
`nvidia-smi` prints the version it supports). Setup also
detects your GPU's own architecture and picks the CUDA asset line it actually
needs: NVIDIA Blackwell (RTX 50-series and datacenter B100/B200) automatically
gets the newer 13.x line - which needs a newer driver in turn (CUDA >= 13.5) -
since the 12.x build has no kernels for Blackwell; every earlier architecture
stays on the 12.x line. Setup checks your driver against whichever line your
GPU needs and, if it is too old, says so and installs Vulkan only if you agree
(declining changes nothing); after updating a driver, re-run
`localm setup-llama --backend cuda --force`. When no NVIDIA GPU is found, setup
asks whether to continue with CUDA; a non-interactive run (`--yes`, the Settings
page) installs CUDA as asked and lets the load test decide.

**On Linux**, `--backend cuda` is self-contained the same way: on x86_64
setup fetches the CUDA build
from an actively-maintained third-party builder, plus the CUDA runtime
libraries (cudart, cuBLAS) as separate small downloads - again, no CUDA
Toolkit install needed, and the same Blackwell-aware asset-line pick applies.
Real-hardware field testing (NVIDIA RTX PRO 4000 Blackwell) confirmed CUDA
works and outperforms Vulkan on Linux too, so it is now the default
recommendation there, the same as Windows.

After provisioning, setup **load-tests** the library exactly as `localm run`
will, on every platform. If the CUDA build cannot load on your machine,
setup says why and offers the universal Vulkan build (declining stops setup so
you can fix the cause; a non-interactive run falls back to Vulkan, then CPU,
with a warning), so setup never leaves you with a silently broken runtime. A
CUDA build that loads but cannot use the GPU (it would run on the CPU) counts as
not loading.

Whenever another backend is installed in place of the one you chose, your choice
is kept on record with the reason: `localm doctor` and Settings > System > Updates >
Inference runtime show "you chose cuda, vulkan is installed" with why, and offer
to retry your choice or keep what is installed. `localm update` keeps that record.
To keep the installed backend from the terminal, ask for it by name:
`localm setup-llama --backend vulkan`.

If the **llama.cpp binary folder** setting (`binary_dir`) or the `LLAMA_CPP_LIB`
environment variable points at another build, localm loads that build instead of
the one setup installed; setup, `localm doctor` and Settings say so.

> `--sha256 <hex>` pins the **CUDA build** archive only; the cudart runtime
> bundle (Windows) or the CUDA runtime libraries (Linux) are verified by their
> own separately published checksums instead.

## Intel (Arc / integrated Xe, UHD)

`localm setup-llama --backend sycl` is the installer's default on **Windows**:
it is self-contained (bundles the whole oneAPI/Level-Zero runtime - only the
Intel GPU driver is needed) and often faster than Vulkan; if it cannot load,
setup offers the Vulkan build instead. SYCL works on integrated GPUs too
(11th-gen Core / Tiger Lake and newer, including the built-in Arc iGPU on
Meteor Lake and Lunar Lake), not only discrete Arc/Battlemage cards - though
an iGPU with fewer than 80 execution units will likely be too slow to be
worth it, and needs enough system RAM available as GPU-shared memory to hold
the model.

On **Linux**, the default stays `--backend vulkan` (no toolkit) instead: the
Linux SYCL build needs a separate system oneAPI install most users will not
have, so it is opt-in there (`--backend sycl`) rather than automatic.

## CPU-only

Provision the CPU build with `localm setup-llama --backend cpu`. On Windows the
HIP/CUDA DLL is then absent and the DLL load order becomes:

```
ggml-base.dll → ggml-cpu.dll → ggml.dll → llama.dll
```

Set `--gpu-layers 0` to disable GPU offloading:

```bash
localm run mymodel --gpu-layers 0 --prompt "hello"
```

## Multiple GPUs: splitting a model across cards

With more than one GPU, a model too large for one card can be split across
several. This applies to `n_gpu_layers`/GGUF loading, not to media generation
(ComfyUI drives its own GPU placement separately).

```bash
localm config main_gpu_index 0          # which device to load onto (blank = device 0)
localm config gpu_split_indices 0,1     # which devices to split across (one = a GGUF chat model on only that device)
localm config gpu_split_ratios 3,1      # relative weight per device, same order/length
```

Left blank, `gpu_split_indices` spreads a model over every discrete GPU, by GPU
number; set it to choose which cards and the order they are filled in (`3,1,0`
puts the first layers on GPU 3, then GPU 1, then GPU 0), and `gpu_split_ratios`
to pin the relative share of each instead of letting localm size it. The indices are the ones `localm gpus` and the
GUI list. Before a GGUF load localm matches each card to llama.cpp's own device
list by its PCI bus, so the cards you chose are the ones llama.cpp uses, even
when llama.cpp numbers them in another order.

For a GGUF load over two or more GPUs localm plans the placement per card: each
card gets a run of layers that fits its free memory, counting the layers'
weights, their share of the context (KV cache), and about 1.5 GB per card for
llama.cpp's working buffers (`vram_overhead_mb`). The cards are filled in the
order above, and the output layer goes on the last card that holds a layer; when
localm cannot plan the load (the log says why), llama.cpp uses its own device
order instead. A card that cannot hold anything useful, or that you did
not tick, is left out and llama.cpp does not touch it. When the model does not fit
on the chosen cards, the routed experts of a Mixture-of-Experts model move to
system RAM first, then whole layers move to the CPU. The console prints the plan,
for example:

```
  gpu split: GPU 0 (RTX 4060 Ti): 12 layers, 6.6 of 14.9 GB free; GPU 1 (RTX 3090): 20 layers, 10.1 of 23.1 GB free; ...; GPU 4 (RTX 3050): 2 layers + output, 3.1 of 5.4 GB free
```

The automatic context window grows only as far as the fullest card allows. With
`gpu_split_ratios` set, the layers follow your ratios: with automatic GPU layers,
fewer layers go on the GPUs when a card would be over its free memory; with a
fixed `n_gpu_layers`, the plan says which card is short.

A computer with an integrated GPU alongside a discrete one lists the integrated
GPU too, and llama.cpp does not use it then: a split that names it is refused with
a message saying so. On the `vulkan` or `sycl` build the indices are llama.cpp's
own device order.

In the GUI, the same controls live in Settings' Live Tuning card as a **Main
GPU** selector and a "Split across GPUs" checkbox row (populated from the
detected device list), with a ratio-weight input beside each checked device for
`gpu_split_ratios`. Ticking one GPU loads a model on that GPU only; the ticked
cards are filled in the order you tick them, shown as the load order under the
boxes (untick and tick a card again to move it to the end); leaving every box
unticked uses every discrete GPU. The Models page compares models
against the VRAM of the GPUs a load would use.

## Mixture-of-Experts: reducing VRAM footprint

A Mixture-of-Experts (MoE) model's expert layers can be kept in system RAM
instead of VRAM, so it fits in far less GPU memory. When such a model does not
fit and GPU layers are auto-sized (the default), localm does this by itself: it
keeps the routed experts of as few layers as needed in system RAM and every
layer on the GPU, and only moves whole layers to the CPU when even that does
not fit. On several GPUs it checks that each card can hold its own share. To
choose it yourself:

```bash
localm config n_cpu_moe 16        # keep 16 layers' worth of experts on system RAM
localm config n_cpu_moe 0         # automatic, only when the model does not fit - the default
```

A value above 0, or an explicit `n_gpu_layers`, is used as given.

Generation speed is then bounded by system RAM bandwidth: each token reads the
selected experts of every layer kept in RAM, and the load output prints that
amount. Measured on Qwen3-30B-A3B Q4_K_M (18.6 GB) with 12.8 GB free on a 16 GB
card: automatic placement kept the experts of 18 of 48 layers in RAM and
generated at 26 tokens/s, against 19 tokens/s when whole layers were moved to
the CPU instead. A model that activates large experts (for example 2 of 8
experts of several billion parameters each) reads far more per token and is
slow from RAM by design. Has no effect on a normal (dense) model, and says so
instead of silently doing nothing. The Settings page has the same field ("MoE
expert layers on CPU").

## KV cache type: more context in the same VRAM

When the weights take most of the card, the context window is what runs short.
`kv_cache_type q8_0` stores the KV cache at 1.0625 bytes per value instead of
f16's 2, so about 1.9x the context fits in the VRAM that is left:

```bash
localm config kv_cache_type q8_0   # opt in
localm config kv_cache_type f16    # the default
```

The automatic context ceiling (`ctx_auto`), the GPU-layer sizing and the
Settings VRAM estimate all charge the KV cache at the chosen size. Decoding is
slightly slower. A quantised KV cache needs flash attention: llama.cpp turns
it on by itself, and a model or runtime that cannot use it refuses the context,
so the load fails with an error that names the setting rather than falling back
to f16. Applies at the next model load.

## Memory-mapping: models larger than system RAM

A model whose weights do not fit in system RAM can still load when the file is
memory-mapped: only the pages a run touches are resident, and the rest are read
from disk on demand. `use_mmap` chooses:

```bash
localm config use_mmap auto       # localm decides - the default
localm config use_mmap on         # always memory-map
localm config use_mmap off        # always read the whole model into memory first
```

With `auto` and every layer on the GPU, localm reads the weights that stay in
system RAM (the token embeddings, and any MoE experts kept off the GPU) into
memory when they fit available RAM with 2 GiB to spare (inside a container, its
memory limit counts), and memory-maps the model when they do not. The load
output, the GUI load toast and the load response (`mmap`, `mmap_from_disk`)
then say the model is memory-mapped, so its weights are read from disk when first
used and generation is slower than with them in memory. A
model split between GPU and CPU, a machine with no GPU, and a load where
available RAM cannot be read use llama.cpp's own default, which memory-maps the
file wherever the device supports it. On Windows a mapped file is requested from the disk in
64 MB pieces, so the server and other programs keep getting the disk while it loads.
When the weights the CPU reads while
generating (its CPU layers, plus a draft model placed on the CPU; the embedding
tables, of which a token reads one row, are not counted, except the token
embeddings when the output layer runs on the CPU and shares them) do not fit
available RAM with 2 GiB to spare, the load warns before it starts that the CPU
reads them from disk when first used and generation is slower than with them in
memory, with both sizes, the 2 GiB kept free and the ways out (free more RAM, a smaller quant, more of the model on the GPU if
VRAM allows); the GUI load toast and the load response (`mmap_cpu_from_disk`,
`mmap_note`) carry the same warning. `on` and `off` are used as given; with `off`, a load whose
weights do not fit available RAM warns before it starts that it may fail or
swap, and the GUI load toast and the load response (`mmap_ram_short`,
`mmap_note`) carry the same warning; an `auto` load that reads its weights into
memory beyond the RAM that is free carries it as `mmap_read_beyond_ram`, and one
whose read failed and was memory-mapped instead as `mmap_read_failed`. The
Settings page has the same field ("Memory-map model files").

## Unpinned host weights: when loading a large model freezes the desktop

On Windows, a GPU model's weights that stay in system RAM (MoE experts kept off
the GPU, the token embeddings) and are read into memory stay in the GPU driver's
pinned host memory, which is llama.cpp's default, only as far as pinning would
succeed on the same machine without a page file. Once the model's runtime has
loaded, localm keeps them pinned only while the machine's commit charge plus those
weights stays under the commit limit without page files (the commit limit less the
size of every page file) less a 250 MB buffer; otherwise all of them go to normal
memory, which Windows can page out instead of other programs. The decision and its
figures are logged at INFO level as a `pinning:` line; when a figure cannot be
read, the weights go to normal memory and the line is a warning. A model
memory-mapped from disk is not pinned, and on Linux and macOS llama.cpp's default
is kept.

Every localm process, and every localm process it starts, also runs at the lowest
memory priority Windows has (very low), so when RAM runs short Windows takes
localm's memory before the desktop's and other programs'. Each process logs it
once at INFO level as `memory priority very low`, or a warning when it could not be
set. A browser or file viewer localm opens for you runs at normal memory priority.
Linux and macOS have no per-process memory priority, so nothing is set there.

Pinned memory is locked in RAM, so a large amount of it can make Windows page
other programs out, which can freeze the desktop for seconds while a large model
loads. `gguf_unpin_host_weights` turns pinning off altogether:

```bash
localm config gguf_unpin_host_weights true    # unpinned
localm config gguf_unpin_host_weights false   # pinned - the default
```

Turn it on only if loading a large model freezes the desktop. It avoids the
pinning that causes that paging; it does not cure a freeze with another cause, and
how much it shortens a freeze on a given machine is not measured.

The cost: prompt processing of such a model is several times slower. Measured on
a 16 GB Radeon RX 9070 XT, reading a 2,000-token prompt took 2 to 3 times as long
for Qwen3-Coder-30B-A3B (Q6_K, experts in system RAM: about 1,500 tokens a second
pinned, 450 to 780 unpinned) and about 20 times as long for a dense 14B model
with half its layers on the CPU (about 700 tokens a second, then about 33). A
model whose host weights are memory-mapped, as that dense model's were, is not
pinned in the first place, so there the setting only costs. Generating tokens is
not slower. The setting changes nothing for a model fully on the GPU or a
CPU-only load, and applies at the next model load. A load that runs unpinned says
so in the log at INFO level.

## Vision projector (image understanding) placement

Loading an image runs the vision projector (mtmd) on the GPU by default,
falling back to CPU only if the GPU attempt genuinely fails (logging why).
Set `LOCALM_MTMD_CPU=1` to force the old CPU-only behaviour:

```bash
set LOCALM_MTMD_CPU=1
localm run myvisionmodel --image photo.jpg --prompt "Describe this image."
```

## How a GPU load is sized

Before a model loads, localm asks the llama.cpp runtime what the load needs in
video memory: the weights that go on the GPU, the KV cache and recurrent state of
the layers that are on it, and the compute buffers. The runtime reports them
without allocating anything (the model is opened without reading its weights), so
`n_gpu_layers_auto` and the Mixture-of-Experts placement count what the load will
hold instead of an estimate. A load asks the runtime once or a few times; the answers
are kept per model file, runtime build and settings (in `runtime_breakdowns.json` of
the data folder), so the same load is not asked about twice. When the runtime
cannot answer, the load is sized from an estimate and the log says why.

On Windows the video memory a program can keep resident on a card is the budget the
system offers it, which is less than the card's total (about 15 of 16 GB on one
16 GB card). Free video memory is counted against that budget, and a context whose
buffers do not fit it is created with its KV cache in system RAM, where Windows
would otherwise place a buffer that does not fit in shared system memory without an
error. The badges next to files you can download are graded against the same budget
and are estimates from the file size; the exact figure is read when a model loads.

For a Mixture-of-Experts model whose context window you did not set (no `n_ctx` or
`ctx_reserve` in the config and no window given with the load), localm keeps a few
more layers' experts in system RAM so that 32,768 tokens of context fit in video
memory (the model's own maximum when that is smaller). The context still starts
small and grows; only the room is kept, and generation is a few percent slower for
it. A window you set is planned exactly as set, and other models are placed as
before. The load prints how many layers keep their experts in RAM and the window it
keeps room for.

## GPU load in the GUI

The live GPU stats localm shows (VRAM and load percent) work on AMD and Intel
now, not only NVIDIA: NVIDIA reads `nvidia-smi`; AMD reads the driver's own ADL
sensor for whole-card load (so it is not fooled by ROCm/HIP compute, which does
not show up on the generic Windows GPU-engine counters); everything else on
Windows falls back to those generic counters. VRAM readings are corrected the
same way, since AMD's own driver query under-reports free VRAM by only counting
what the current process itself has allocated.

### Where the figures come from on Linux

On Linux every figure of the status bar (CPU, RAM, GPU load, VRAM), of `localm
gpus`, `localm doctor`, the bug report and the MCP `system_stats` tool is read
from the graphics driver's own files. That needs no PyTorch, no root and no
helper program, and it works whether torch is missing, built for another
vendor or not answering. Each card is paired by its PCI address. All figures
are the whole card's, counting every program that uses it.

| Card | VRAM total and used | GPU load |
|---|---|---|
| AMD (`amdgpu`) | `mem_info_vram_total`, `mem_info_vram_used` | `gpu_busy_percent` |
| Intel (`xe`, `i915`) | the driver's memory-region query on the render node (`/dev/dri/renderD*`) | the time the GPU was not idle: `gtidle/idle_residency_ms` (xe), `rc6_residency_ms` (i915) |
| NVIDIA | `nvidia-smi`; without it NVML (`libnvidia-ml.so.1`, shipped with the driver) | `nvidia-smi`; without it NVML |

What the drivers do not offer is left out, never guessed:

- **Intel `i915` shows the total VRAM only.** The driver hands out used VRAM
  only to a process with `CAP_PERFMON`.
- **Intel cards without dedicated VRAM** (integrated graphics) have no VRAM
  figure: they use system memory. Their load is still shown.
- **A user who may not open the render node** (`/dev/dri/renderD*`, group
  `render`) gets no Intel VRAM figure; the debug log says so once.
- **AMD integrated graphics (APUs)** are recognised by the driver's own flag, read
  from the render node (`/dev/dri/renderD*`). Their memory is the part reserved in
  the BIOS plus the system memory the GPU can map (`mem_info_gtt_total`), which is
  what the Vulkan runtime counts; the reserved part alone is never used as the
  card's size. An APU beside a discrete AMD card is listed after it, and the status
  bar, the fit badges and the GPU choice use the discrete card.
- **If the render node cannot be opened**, an AMD card cannot be told from an APU by
  the flag. A card that has `mem_busy_percent` (the kernel hides it on an APU) is
  taken as a discrete card; one without it gets no memory figure, because its VRAM
  file could be only the small reserved part. The debug log says which, once. Add
  the user to the `render` group to get the figure.
- **The Intel load is "not idle", not "busy engines".** Per-engine busy needs
  root.
- **The open-source `nouveau` driver** offers no VRAM or load file; the card is
  listed without figures.
- **A card that is asleep** (runtime power management) is shown as idle and its
  files are not read where reading would wake it. A card localm has never read is
  woken once to learn its memory, and a card that sleeps keeps its last figures.
- **A card with runtime power management is read slowly on purpose.** Every read
  of an awake card counts as use and delays its sleep by the autosuspend delay, so
  localm reads such a card (typically a laptop's graphics card) no more often than
  that delay plus a second; the status bar shows the last figure in between.
  Memory figures that cost nothing to read are read every time.

With two or more cards the status bar shows one row per card, with the load of
that card. Without a torch reading the cards are ordered by VRAM, largest first,
which is the order `localm gpus` shows; these numbers are not the device numbers
of torch or llama.cpp. Settings > Model locks the GPU pickers while the cards are
read this way, and a saved GPU choice is not matched to these cards: the status bar
and the fit checks then use the card with the most VRAM.

A reading that fails once keeps the last good figure for a minute; one that
stays gone is dropped and the debug log says why. CPU and RAM come from
`/proc/stat` and `/proc/meminfo` when `psutil` is not installed, and RAM follows
a memory limit set on a container.

## HuggingFace Transformers (PyTorch)

GGUF inference needs no PyTorch - this section is only for HF-format models. The
installer auto-detects your GPU and installs the matching torch wheels. To do it
by hand, use the line for your hardware - if you are not sure which NVIDIA line
applies, ask localm's own detector rather than guessing. The commands below use
`.venv` because that is what the self-contained installers create and use `uv`
specifically (not plain `pip`) because `--torch-backend` is a `uv`-only feature
that routes only the PyTorch-family packages to that wheel index, leaving every
other dependency (including `setuptools`) on the normal PyPI index - `pip
install --index-url ...` would replace PyPI outright and can fail to resolve a
plain dependency the vendor index does not carry. If you installed with `pip
install localm` there is no `.venv` to point at - drop `-p .venv` and run the
same `uv pip install torch torchvision --torch-backend=...` in whatever
environment `localm` is already installed into (`uv` itself is a separate,
optional tool - `pip install uv` first if you do not already have it). If setup
put uv inside the clone (the Portable choice), run it as `./.uv/uv` (Windows:
`.uv\uv.exe`) unless it is on your PATH.

`.venv/bin/python -m localm.hwdetect torch-args cuda` (Windows:
`.venv\Scripts\python -m localm.hwdetect torch-args cuda`) prints the exact
`uv pip install` arguments for the card actually in this machine.

```bash
# NVIDIA (CUDA), pre-Blackwell (most cards shipped before 2026), any OS:
uv pip install -p .venv torch torchvision --torch-backend=cu126

# NVIDIA (CUDA), Blackwell and newer (RTX 50-series, RTX PRO Blackwell,
# B100/B200) - the cu126 wheels above carry no kernels for these and PyTorch
# would silently run CPU-only:
uv pip install -p .venv torch torchvision --torch-backend=cu130

# Intel (Arc / Xe), any OS - the wheels carry the oneAPI runtime:
uv pip install -p .venv torch torchvision --torch-backend=xpu

# AMD on Windows, RX 6000 / RDNA2 (gfx103X) - localm's bundled self-contained build.
# Needs a source checkout: the wheels come from AMD's package index, which only
# the checkout's uv configuration names (a plain `pip install "localm[gpu]"`
# cannot find them).
uv pip install -p .venv -e ".[gpu]"

# AMD, every other family in the table below, Windows or Linux - AMD's ROCm
# wheels of the card's family, from that family's index alone. LIBRARIES and
# INDEX come from the table; --reinstall-package replaces the build of another
# family (they share one version number), for example after a card swap:
uv pip install -p .venv torch==2.11.0+rocm7.13.0 torchvision==0.26.0+rocm7.13.0 \
    rocm==7.13.0 rocm-sdk-core==7.13.0 LIBRARIES --index-url INDEX --no-config \
    --reinstall-package=torch --reinstall-package=torchvision \
    --reinstall-package=rocm --reinstall-package=rocm-sdk-core

# AMD on Linux, a card of no family below - upstream ROCm wheels:
uv pip install -p .venv torch torchvision --torch-backend=rocm7.2

# Apple Silicon Mac - PyPI's build runs on the Apple GPU (MPS):
uv pip install -p .venv torch torchvision

# CPU (any machine):
uv pip install -p .venv torch torchvision --torch-backend=cpu
```

On Apple Silicon, HF models load on the Apple GPU (`mps`) when no `--device` is
given (or with `--device mps`): in bfloat16 on macOS 14 and newer, in float16
on older macOS, with `PYTORCH_ENABLE_MPS_FALLBACK=1` so an operation MPS lacks
runs on the CPU instead of failing (set it to `0` yourself to turn that off).
When PyTorch cannot use the Apple GPU, the load says why and runs on the CPU.

| Cards (chip) | LIBRARIES | INDEX | Platforms |
|---|---|---|---|
| RX 7000, Radeon PRO W7000, Radeon 780M/760M/740M (gfx1100-gfx1103) | `rocm-sdk-libraries-gfx110x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx110X-all/` | Windows, Linux |
| RX 9000, Radeon AI PRO R9700 (gfx1200, gfx1201) | `rocm-sdk-libraries-gfx120x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx120X-all/` | Windows, Linux |
| Radeon 8060S/8050S/8040S (gfx1151) | `rocm-sdk-libraries-gfx1151==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1151/` | Windows, Linux |
| Radeon 890M/880M (gfx1150) | `rocm-sdk-libraries-gfx1150==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1150/` | Windows, Linux |
| Radeon 860M/840M (gfx1152) | `rocm-sdk-libraries-gfx1152==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx1152/` | Windows, Linux |
| RX 6000 on Linux (gfx1030-gfx1036) | `rocm-sdk-libraries-gfx103x-all==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx103X-all/` | Linux |
| Instinct MI200 (gfx90a) | `rocm-sdk-libraries-gfx90a==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx90a/` | Linux |
| Instinct MI100 (gfx908) | `rocm-sdk-libraries-gfx908==7.13.0` | `--index-url https://repo.amd.com/rocm/whl/gfx908/` | Linux |

`.venv/bin/python -m localm.hwdetect torch-args amd-rocm` (Windows:
`.venv\Scripts\python -m localm.hwdetect torch-args amd-rocm`) prints the full line
for the card in this machine.

Setup then adds transformers and the other packages HF models need (einops,
tiktoken and more), held to the PyTorch just installed; by hand, after any line
above except `-e ".[gpu]"` (which already includes them):

```bash
.venv/bin/python -m localm.hwdetect torch-pins --out .venv/localm-torch-pins.txt
uv pip install -p .venv -e ".[hf]" -c .venv/localm-torch-pins.txt
.venv/bin/python -m localm.hwdetect torch-coupled --out .venv/localm-torch-coupled.txt
uv pip install -p .venv -r .venv/localm-torch-coupled.txt -c .venv/localm-torch-pins.txt
```

The last two add timm and open_clip_torch, which image and CLIP models need, held to the same PyTorch.

On Windows the first command starts with `.venv\Scripts\python`. The second one
needs a source checkout; in a `pip install localm` environment it is
`uv pip install "localm[hf]"`.

The `[gpu]` extra is the gfx103X (RX 6000) self-contained build (Windows, Python
3.12) - on other AMD cards use the family wheels above. AMD ROCm on Windows is a recent **public
preview**, so expect rough edges there. GPU is selected automatically; override
with `--device cuda` / `--device xpu` / `--device cpu`.

On AMD (ROCm), loading an HF model also picks the fastest rocBLAS kernel for each of
its one-token matrix products (PyTorch TunableOp). The first load of a model on a
card spends a few seconds on this; the results are kept in
`<data dir>/cache/rocm-gemm-tuning/` and reused on later loads until torch or ROCm
changes. Setting `PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED=1` also considers hipBLASLt
kernels, which some cards (RX 6000) do not have.

## When something goes wrong

If setup or a run fails, localm tells you what broke and why, and (for an
unexpected error) offers to save a prefilled, editable bug report you can read
before anything is sent. You can also create one any time:

```bash
localm bug-report -m "short description of the problem"
```

It collects a hardware/backend snapshot plus an allowlisted, scrubbed subset of
config (context sizing, ports, media URLs, privacy mode) - never the whole
config, and never your API key, environment variables, secrets, or chat/transcript
content. The report is saved under your data dir (`bug-reports/`); you can edit
it, then send it with `localm bug-report --send` (no GitHub account needed),
email it to the maintainer, or send the file however you like.
