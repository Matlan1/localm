# Managing models

This page shows how to find, download, add, rename and remove models, on the **Models** page or in a terminal. For a first model,
see [first steps](quickstart.md). For what LocaLM can run, see [supported models](models.md).

- [Download a model](#download-a-model)
- [Find a model](#find-a-model)
- [CivitAI](#civitai)
- [Interrupted downloads](#interrupted-downloads)
- [Add models you already have](#add-models-you-already-have)
- [Rename a model or give it a second name](#rename-a-model-or-give-it-a-second-name)
- [Correct the type of a model](#correct-the-type-of-a-model)
- [Vision files](#vision-files)
- [Rerankers](#rerankers) and [speech models](#speech-models)
- [Models that bring their own code](#models-that-bring-their-own-code)
- [Convert a model llama.cpp cannot read](#convert-a-model-llamacpp-cannot-read)
- [Check models for hidden data](#check-models-for-hidden-data)
- [Remove models](#remove-models)

## Download a model

LocaLM knows some starter models by a short name. `localm models` lists them with their size.

```bash
localm models
localm pull llama3.2-3b
```

After a download in the terminal, `localm list` shows the full name, here `Llama-3.2-3B-Instruct-Q4_K_M`. `localm run`, `gui`,
`serve` and the speed tests also take the short name. All other commands, the coding agent and other programs need the full one.

On the **Models** page, choose one from **Quick start** in the **Add a model** card and press **Add**.

Any other model is named by where it comes from. This works in the terminal and in the text box of **Add a model**:

| You want | Write |
|---|---|
| One file from Hugging Face | `bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf` |
| A whole Hugging Face repository | `Qwen/Qwen3-0.6B` |
| A branch, tag or commit | `turboderp/Qwen3-0.6B-exl3@4.0bpw`, or `OWNER/REPO@REVISION:FILE` |
| A file from the web | `https://example.com/model.gguf` |
| A CivitAI version | `civitai:135867` ([more](#civitai)) |

```bash
localm pull bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf --name qwen
```

- A model split into several files is downloaded completely if you name one of its parts.
- A whole repository means every file in it. GGUF repositories often hold the same model in many sizes, so name one file there.
- Language models that are not GGUF need [PyTorch](gpu-setup.md#huggingface-transformers-pytorch) to run.
- Files go to the `models` folder in your [data folder](data.md). If a ComfyUI is set up, a CivitAI file
  goes to the `comfyui-models` folder beside it, or, with a ComfyUI of your own, [where you chose](flux-setup.md#where-downloaded-models-go).
- LocaLM compares a file from Hugging Face with the checksum published there, and says so if there is none.

Two useful options are `--name`, which sets the name in LocaLM, and `--sha256`, which refuses a single file with another checksum.
The [command reference](cli.md#localm-pull) lists all options.

On the page, **Add a model** has fields for the name and the SHA256. A list of vision files appears when you choose a file from a
repository that has some.

### Models that need an account

Some models can only be downloaded after you accept their terms. Do that on huggingface.co, then save a token:

```bash
localm config hf_token
```

The command asks for the token without showing it. On the page, the field is **Hugging Face API token** under Settings > Model >
Model Library & Sources. If nothing is saved, LocaLM uses the environment variable `HF_TOKEN`.

### If a file is already there

- If you already have the same file, LocaLM asks whether to give it a second name, download it anyway, or skip. The page adds the
  second name without asking, and a script skips.
- If another file has that name in the `models` folder, the download stops and leaves it alone. The message says what to do.

### If downloads are refused

If **Network access** is off, LocaLM refuses to download models. To allow only the downloads you start yourself:

```bash
localm config net_allow_model_downloads true
```

[Internet access](network.md) explains the setting.

## Find a model

On the page, use **Find models**. An empty search shows the most downloaded ones. **Types** and **Format** narrow the results.

- For a GGUF repository, press **files**, then **choose** next to the file you want.
- For a Safetensors repository, press **choose all**.

Both fill in the **Add a model** card. Press **Add** there to start the download.

In a terminal, `localm search` finds GGUF repositories on Hugging Face:

```bash
localm search qwen2.5 7b instruct
localm search bartowski/Qwen2.5-7B-Instruct-GGUF --files
```

The first command lists 10 repositories; `-n 25` lists more. The second lists the files with their size.

A mark tells you how a file fits your graphics card. It is an estimate from the file size.

| Mark | Meaning |
|---|---|
| fits your VRAM (in a terminal `fits`) | The model runs on the graphics card. |
| tight fit (in a terminal `tight`) | It should fit, with little video memory left. |
| runs partly on the processor (in a terminal `needs partial CPU offload`) | It runs, but slower, because the processor does part of the work. |
| partly in system RAM (in a terminal `some experts in system RAM`) | The same for a mixture-of-experts model. It loses less speed. |

A model larger than your video memory and RAM together is read from disk while it runs, which is very slow.
[Model tuning](model-tuning.md) shows how to run models that do not fit.

## CivitAI

CivitAI has checkpoints, LoRAs, VAEs, embeddings, ControlNets and upscalers for making images. On the **Models** page, switch the
source next to the search box to **CivitAI**. In a terminal, search first, then use the version number from the result:

```bash
localm search --source civitai detail tweaker
localm search --source civitai --files 135867
localm pull civitai:135867
```

If a version has several files, pick one by its number: `localm pull civitai:135867:99264`.

- The file goes into the matching folder of your ComfyUI if one is set up, otherwise into the `models` folder.
- Results marked NSFW are hidden. `--nsfw`, or the **NSFW** box, shows them. Models flagged as depicting a minor are always
  excluded.
- `--legacy-formats`, or the **Legacy formats** box, also lists files in older formats. These can run code when they are loaded.
  To download one, choose it there and confirm, or add `--legacy-formats` to `localm pull`. LocaLM checks it before it goes into
  your models. A file with a finding, or one it cannot check to the end, stays out until you delete it or keep it anyway. Only the
  owner can download these files on the page.
- Some models need an account. Save a key with `localm config civitai_api_key`, or in Settings > Model > Model Library & Sources.

## Interrupted downloads

LocaLM remembers a download that stopped before it was finished, for example because the window was closed. It appears on the
**Models** page under **Interrupted downloads**:

- **Resume** continues from what is already saved.
- **Delete** removes the saved part.
- **Dismiss** hides the entry and keeps the saved part.

While a download runs, **Pause** keeps what is there and **Cancel** deletes it.

In a terminal:

```bash
localm pull --list-interrupted
localm pull --resume
localm pull --resume ID
localm pull --delete-interrupted ID
localm pull --dismiss-interrupted ID
```

`--resume` without an ID continues the only one, or asks which. If the model changed at its source in the meantime, it cannot be
continued. Delete the saved part and download it again.

## Add models you already have

`localm add` puts a model on the list and leaves the file where it is:

```bash
localm add PATH_TO_MODEL.gguf --name mymodel
localm add PATH_TO_FOLDER
```

On the page, paste the path into **Add a model** or press **Browse**.

If you name a folder, LocaLM adds every model in it and in two levels of subfolders. To search deeper, raise **Folder import
depth** under Settings > Model > Model Library & Sources, or run `localm config import_max_depth 5`. The folder itself counts as
one level, so the default is 3.

A `.safetensors` language model needs its whole folder, with `config.json` and the tokenizer. Image and video models can be single
files.

### From another program

LocaLM reads the model folders of these programs:

| Program | Example |
|---|---|
| Ollama | `localm add ~/.ollama` |
| Jan | `localm add` with Jan's data folder, on Linux `~/.local/share/Jan/data` |
| Hugging Face cache | `localm add ~/.cache/huggingface` |
| LM Studio, GPT4All | `localm add` with the folder that holds the models |
| llamafile | `localm add model.llamafile` copies the model out of it into the `models` folder |
| ComfyUI, StabilityMatrix | **Import from ComfyUI** on the **Models** page |

The models stay in the other program's folder. If you delete one there, it is gone in LocaLM too.

### Copy or move into the LocaLM folder

```bash
localm add PATH_TO_MODEL.gguf --store copy
localm add PATH_TO_MODEL.gguf --store move
```

On the page, choose **Copy into the models folder** or **Move into the models folder** in place of **Leave it in place**. The vision file next to a
model comes along.

You can also put GGUF files and Hugging Face folders into the `models` folder yourself. LocaLM finds them at the next start or
`localm list`, but does not [scan](#check-models-for-hidden-data) them. Add a single image or video model file with `localm add`.

### Duplicates

If the model is already on the list, the page adds a second name for it. In a terminal, LocaLM asks what to do. In a script,
answer with `--on-duplicate`:

| Answer | Result |
|---|---|
| `alias` | A second name for the file you have |
| `copy`, `move` | The file goes into the `models` folder |
| `register` | A separate entry |
| `skip` | Nothing changes. This is what happens without a terminal. |

LocaLM compares files of the same size by their content, which takes time for large ones. `--fast` compares only the size, and
`--no-hash` does not compare the content at all.

### After you moved a file

A model whose file is gone is marked **missing**. Press **relocate** on its row, or run:

```bash
localm relocate MODEL NEW_PATH
```

This works for `.gguf` files and Hugging Face folders. Second names for the same file follow.

## Rename a model or give it a second name

```bash
localm rename qwen daily
localm alias daily small-qwen
```

- `rename` replaces the name. Settings, jobs, pinned chats and Knowledge collections keep using the model. The old name stops
  working, also for programs that ask the server for it.
- `alias` adds a name for the same file.

Names can have letters, digits, dots, hyphens and underscores. Any other character becomes a hyphen. On the page, use **rename**
and **alias** on the model's row.

## Correct the type of a model

The type decides what a model is offered for. A model with the wrong type can be missing from the chat list. LocaLM reads the type
from the file and sets `unknown` if the file does not say.

Change it in the **Type** column on the **Models** page, or with:

```bash
localm set-type MODEL llm
```

| Type | For |
|---|---|
| `llm` | Chat |
| `embedding` | Embedding models and rerankers |
| `mmproj` | Vision or audio files that belong to a chat model |
| `tts` | Text to speech |
| `lora` | LoRA adapters |

[Supported models](models.md#model-types) lists all types. An `unknown` model still runs if you name it, but LocaLM does not pick
it by itself.

`localm list --type embedding` shows the models of one type.

## Vision files

A GGUF model that reads pictures needs a second file, the projector. Its name usually contains `mmproj`.

`localm pull` downloads it along with the model if it is in the same repository. It does not do this if you ask for a certain
`@REVISION`. When LocaLM later fetches the missing file for a model that lies outside its models folder, it saves it in the
models folder, not beside the model. If the file is somewhere else, name it:

```bash
localm pull OWNER/REPO:MODEL.gguf --mmproj OWNER/OTHER-REPO:MMPROJ.gguf
```

If both files are on your disk in the same folder, LocaLM usually pairs them by itself. Otherwise connect them:

```bash
localm attach-mmproj MODEL PATH_TO_MMPROJ
```

A model that can read pictures has the mark **reads images** on the **Models** page.

## Rerankers

A reranker sorts texts by how well they answer a question. [Knowledge](rag.md) can use one to improve its search. To use one
yourself, download it and rank some texts:

```bash
localm pull gpustack/bge-reranker-v2-m3-GGUF:bge-reranker-v2-m3-Q8_0.gguf --name reranker
localm rerank "what is a panda?" "The giant panda is a bear." "Paris is a city."
localm rerank "what is a panda?" --file documents.txt --top-n 5
```

`--file` reads one text per line, and `--json` prints the result as JSON. A higher score is a better match. If you have several
rerankers, choose one with `--model`. Programs use [`POST /v1/rerank`](server-api.md).

## Speech models

`localm speak` turns text into a WAV file. Download a speech model first:

```bash
localm pull ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF:Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf
localm speak "Hello there." -o hello.wav
```

To imitate a voice, add `--voice-file` with a WAV recording of at most 30 seconds. If you have several speech models, name one with
`--model`. The [command reference](cli.md#localm-speak) lists all options.

The speaker button in chat works without such a model. It uses the voices of your browser, or the
[Text-to-speech plugin](using-plugins.md).

## Models that bring their own code

Some Hugging Face models contain Python code. LocaLM does not run it unless you turn on **Allow model-bundled custom code** (Advanced view)
(`hf_trust_remote_code`). This code can do anything your user account can do. Turn it on only for models from a source you trust.

If the code needs a Python package that is missing, LocaLM names it. Press **install packages** on the model's row, or run:

```bash
localm install-packages MODEL
```

You see the list before anything is installed. LocaLM installs only packages it has on a reviewed list: timm, open_clip, torchaudio,
xgrammar and, on Linux, flash-linear-attention. `localm install-packages --list` shows what was added.

## Convert a model llama.cpp cannot read

PrismML's ternary models, for example Ternary Bonsai, use a format that some llama.cpp builds cannot read. LocaLM then asks how to
convert the model. The weights keep their exact values.

```bash
localm convert MODEL --copy
localm convert MODEL --in-place
```

`--copy` writes a second file into LocaLM's models folder and adds it to the list. `--in-place` replaces your file after the new one is written and checked. Both
need free disk space for a second copy of the model. On the page, press **Convert** on the model's row.
[More about these formats](models.md#weight-formats-llamacpp-cannot-read).

## Check models for hidden data

LocaLM scans a model when you download it, or add it with **Add a model** or `localm add`. New files you put into the `models`
folder yourself, and new models from the ComfyUI import, are scanned while LocaLM is open, one after another. It does this
while no chat model loads or answers. You can use a model before its scan is done. To scan now,
or to scan again:

```bash
localm scan
localm scan MODEL
```

If a model is marked **unsafe file**, remove it and get it from a publisher you trust. Do not run a command that it suggests.
[Model safety](models.md#model-safety) explains the marks, what the scan can find, and how to keep a model anyway.

## Remove models

Press **remove** on a model's row, or tick several and press **Remove selected**. In a terminal:

```bash
localm rm MODEL
```

LocaLM first says for each file whether it is deleted:

- A file in LocaLM's own `models` folder, or in the `comfyui-models` folder of its ComfyUI, is deleted with the last name that uses it.
- A file you added from another place stays. Only the entry goes.

Some models need a step more:

- The model you are using now has no **remove** button. Press **use** on another model first, or remove it in a terminal.
- A file that a running LocaLM has loaded is not removed. Free it with `localm unload MODEL`.
- The vision file of a model is an entry of its own. Remove it too if no other model needs it.

`-y` skips the question. `localm config confirm_remove false` turns it off for good.

### If other programs use the same models folder

The `models` folder counts as shared if, when LocaLM was installed, it was a link or already had files in it, or the data folder held
files that are not LocaLM's. LocaLM then keeps its own downloads in `models/localm`. It lists the other models too, but does not
delete them when you remove them. To delete such a file:

```bash
localm rm MODEL --delete-files
```

On the page, tick **Also delete the file from disk**. If you only took a model off the list, **Put back** below the list brings it
back.

An install from before 0.3.7 whose `models` folder was a link counts that folder as LocaLM's own. LocaLM notes where the link
leads when this version first finds it connected. If the link leads to another folder later, the models found there are treated
like a shared folder's, and LocaLM deletes them only when you say so.

In such a folder, as in any folder that became a link later,
LocaLM also leaves an unfinished download that it did not start. A download that needs the same file name does not start.
