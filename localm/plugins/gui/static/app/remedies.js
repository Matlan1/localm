// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - remedies.
 *
 * A message of the server may end with what to do about it, written as a command
 * for the terminal. pageText() puts the page's own sentence in its place, in the
 * interface language: the button or the setting that does the same.
 */
"use strict";

// --- ES module imports ---
import { currentLanguage, hasKey, t } from "./i18n.js";

/** The endings the server writes. `to` is the text that replaces them,
 *  "" when the rest of the message already says it; `may` is the right the sentence
 *  needs (see setRights); `key` is a setting and `group` its place in Settings.
 *  A gap in braces takes only what GAPS allows, a space any run of white space.
 *  `starts` are the sentences in front of an ending that always say the same, as
 *  they stand once the endings are replaced; `checks` are the lines of the self-checks
 *  and of the model scan. The object is plain JSON. */
export const REMEDIES = {
  "gaps": {
    "backend": "(?:amd-rocm|vulkan|cuda|hip|sycl|metal|cpu|auto)",
    "system": "\\w{1,20}",
    "family": "[^\\n]{1,120}?",
    "format": "[A-Za-z0-9]{1,12}",
    "wanted": "[\\w.+-]{1,40}",
    "found": "[\\w.+-]{1,40}",
    "tag": "(?:latest|default|b\\d{3,7})",
    "plugin": "[a-z][a-z0-9_-]*",
    "spec": "[\\w.-]+/[\\w./@:-]*\\w",
    "name": "[^'\\n]{1,200}",
    "type": "[a-z][a-z-]+",
    "any": "[^\\n]{1,300}?",
    "count": "\\d{1,12}",
    "line": "[^\\n]*",
    "key": "[a-z][a-z0-9_]*",
    "why": "[^\\n]{0,300}?",
    "rest": "[^\\n]{1,300}?",
    "program": "(?<![^\\s();])[^\\s();]{1,300}(?: [^\\s();]{1,300}){0,2}",
    "files": "(?<![\\w.+-])[\\w.+-]{1,100}(?:, [\\w.+-]{1,100}){0,40}",
    "file": "(?:(?<=[:.!?]\\s)|(?<![^\\n]))(?:(?![.!?]\\s)[^\\n:]){1,200}",
    "package": "(?<![\\w.-])[\\w.-]{1,100}",
    "version": "\\d[\\w.+!-]{0,99}",
    "need": "[^\\n]{1,20}?",
    "free": "[^\\n]{1,20}?",
    "have": "[^\\n]{1,20}?",
    "path": "[^\\n]{1,300}?",
    "folder": "[^\\n]{1,300}?(?=\\.(?:\\s|$)|;|$)"
  },
  "list": [
    { "to": "said.noRoomForPackages", "says": [
      "The disk of localm's data folder needs {need} of free space and has {free}. Nothing was downloaded"] },
    { "to": "said.cardMissing", "says": [
      "Your chosen graphics card is missing: {any}. Nothing was started on another card"] },
    { "to": "said.cardsMissing", "says": [
      "Your chosen graphics cards are missing: {any}. Nothing was started on another card"] },
    { "to": "remedy.runtimeChoose", "may": "settings", "says": [
      "Re-provision a backend that fits: localm setup-llama --backend vulkan --force (any GPU, no vendor toolkit) localm setup-llama --backend cpu --force (no GPU) localm setup-llama --backend cuda --force (NVIDIA) localm setup-llama --backend amd-rocm --force (AMD gfx103X, Windows)"] },
    { "to": "remedy.runtimeBackend", "may": "settings", "says": [
      "Install the runtime for your card with: localm setup-llama --backend {backend} --force",
      "Retry with localm setup-llama --backend {backend} --force",
      "localm setup-llama --backend {backend} --force"] },
    { "to": "said.cardMemoryFull", "says": [
      "The graphics card had no free memory left, so the model stopped in the middle of this reply. It loads again with your next message"] },
    { "to": "said.modelNotChecked", "says": [
      "loading model {name} although it has not been checked for hidden content yet; details: the info button on the Models page"] },
    { "to": "said.modelInCheck", "says": [
      "loading model {name} although it is being checked for hidden content right now; details: the info button on the Models page"] },
    { "to": "said.runtimeCardBack", "may": "settings", "says": [
      "When the card is back: localm setup-llama --backend {backend} --force"] },
    { "to": "said.runtimeDriverBack", "may": "settings", "says": [
      "Once it has one: localm setup-llama --backend {backend} --force"] },
    { "to": "", "says": [
      " For the card that is here: localm setup-llama --backend {backend} --force"] },
    { "to": "remedy.newestBuild", "may": "settings", "says": [
      "; update localm for a newer runtime, or try upstream's newest release with localm setup-llama --tag {tag} (which localm has not tested)"] },
    { "to": "remedy.runtimeInstall", "may": "settings", "says": [
      " and falling back to no runtime (none found - run 'localm setup-llama')",
      "Install it with: localm setup-llama",
      "install it: localm setup-llama",
      "no runtime (none found - run 'localm setup-llama')"] },
    { "to": "remedy.runtimeRestart", "may": "settings", "says": [
      "Restart localm, or update the runtime with `localm setup-llama`"] },
    { "to": "remedy.runtimeUpdate", "may": "settings", "says": [
      "; update it with localm setup-llama",
      "Update the runtime with: localm setup-llama",
      "Update the runtime with localm setup-llama",
      "; run 'localm setup-llama' to update it",
      ": run 'localm setup-llama' to install a current one, or resend without grammar_lazy to constrain the whole reply",
      "Install the runtime localm pins with 'localm setup-llama'",
      "Run 'localm setup-llama --force' to install one that has {any}, or leave {any} out"] },
    { "to": "remedy.runtimeReinstall", "may": "settings", "says": [
      "Repair it with: localm setup-llama --force",
      "localm setup-llama --force",
      "Install it again: localm setup-llama",
      "Fix it by re-provisioning a matching prebuilt: localm setup-llama --force or point LLAMA_CPP_LIB at a compatible build",
      "Run 'localm setup-llama --force' to reprovision the GPU runtime and restore GPU-accelerated embedding",
      "; run 'localm setup-llama --force' to move to a build localm can bind exactly",
      "; re-run 'localm setup-llama --force'",
      "; re-run 'localm setup-llama'",
      "Run 'localm setup-llama --force'",
      "Retry the load, or repair the runtime with 'localm setup-llama'"] },
    { "to": "remedy.packages", "may": "packages", "says": [
      "Install it with pip install \"localm[{plugin}]\" then download the browser it drives with: localm setup-browser",
      "Install it with: pip install \"localm[{plugin}]\" (then restart the server)",
      "Install it with: pip install \"localm[{plugin}]\" (or: pip install pypdf)",
      "Install it with: pip install \"localm[{plugin}]\" (worker import failed: {rest})",
      "Install it with: pip install \"localm[{plugin}]\"",
      "Install it with 'uv pip install \"localm[{plugin}]\"' (the installers include it)",
      "Install the plugin's dependencies with: localm plugin install-deps {plugin}",
      "localm plugin install-deps {plugin} installs them",
      " (pip install 'localm[{plugin}]'). {rest}, or install the extra"] },
    { "to": "remedy.addModel", "may": "models", "says": [
      " - pull it whole with: localm pull {spec}",
      "download it with 'localm pull {spec} --type {any}'",
      "Download it with 'localm pull {spec}{any}'",
      "Or pull a model that hears audio, for example 'localm pull {spec}', and this route will use it"] },
    { "to": "remedy.addAbleExample", "may": "models", "says": [
      "Pull a GGUF model whose projector has an audio encoder, for example `localm pull {spec}`",
      "Pull one, for example 'localm pull {spec}'"] },
    { "to": "remedy.addImageModel", "may": "models", "says": [
      "Download the recommended one ({any}) with 'localm pull {spec} --type diffusion-unet --sha256 {any}', or set Settings > Media > Image > Native model to a model you have"] },
    { "to": "remedy.addAbleModel", "may": "models", "says": [
      " - pull a vision-capable GGUF model with its projector, e.g. `localm pull <repo> --mmproj <repo>:<file>`. Or install the HuggingFace stack (see docs/gpu-setup.md) and load a vision-capable model (Gemma 3 vision / Qwen2.5-VL) instead",
      " - pull a vision-capable HuggingFace model such as a Gemma 3 vision or Qwen2.5-VL checkpoint (`localm pull <repo>`), then run it with --image"] },
    { "to": "remedy.addAnyModel", "may": "models", "says": [
      "Re-run 'localm pull' to download all parts",
      "Use 'localm pull' to add a new model",
      "Run 'localm list' to see the registered models, add one with 'localm pull <spec>', or register a local file with 'localm add <path>'. A filesystem path is not accepted here: only a command-line run may name a model by path",
      "Register the file once with 'localm add <path>', then use its name ('localm list' shows the registered names)",
      ", or register it (localm add <path>)"] },
    { "to": "remedy.embeddingModel", "may": "models", "says": [
      ", or if it is one, register it with 'localm add <path>' and run 'localm set-type <name> embedding' first"] },
    { "to": "remedy.setType", "may": "models", "says": [
      ", or if it is one, run 'localm set-type {name} {type}' first",
      "To chat with it anyway, run 'localm set-type {name} {type}'"] },
    { "to": "remedy.setRole", "may": "models", "says": [
      "Set its type with 'localm set-type {name} <type>'"] },
    { "to": "remedy.downloadEmbedding", "may": "settings", "says": [
      "Run 'localm setup-embeddings' (or set net_mode=allow) to enable semantic search; memory and RAG use lexical BM25 until then",
      " - run 'localm setup-embeddings' and re-sync again to close it",
      "Run 'localm setup-embeddings'"] },
    { "to": "remedy.netOn", "may": "owner", "says": [
      "Turn it on in Settings > Server & network > Network access, or run: localm config net_mode ask"] },
    { "to": "remedy.netOnDownloads", "may": "owner", "says": [
      "Turn it on, or turn on \"Allow model downloads while network access is off\", in Settings > Server & network; or run: localm config net_mode ask (or: localm config net_allow_model_downloads true)"] },
    { "to": "remedy.netOnUpdates", "may": "owner", "says": [
      "Turn it on in Settings > Server & network > Network access, or turn on \"Check for updates even when network access is off\" in Settings > System > Updates; or run: localm config net_mode ask (or: localm config update_ignore_net_policy true)"] },
    { "to": "remedy.gatedRepo", "may": "owner", "says": [
      "; for a private or gated repo set a token with `localm config hf_token hf_xxx` and accept the repo's terms on huggingface.co"] },
    { "to": "remedy.runtimeKeepOrRetry", "may": "settings", "says": [
      "Retry it: localm setup-llama --backend {backend} --force - or keep {backend}: localm setup-llama --backend {backend}",
      "'localm doctor' and Settings show this until it changes. Retry your choice: localm setup-llama --backend {backend} --force - or keep {backend}: localm setup-llama --backend {backend}"] },
    { "to": "remedy.runtimeNetwork", "may": "settings", "says": [
      "If your network blocks or filters this download (common on a corporate network), download the archive yourself through a browser and use --from <extracted-dir>, or point --url at a mirror your network allows. Retry the same command once the cause is fixed: localm setup-llama --backend {backend}"] },
    { "to": "remedy.runtimeAgain", "may": "settings", "says": [
      "Fix the cause and retry with: localm setup-llama --backend {backend} --force - or provide your own build with --from <build dir>. See docs/gpu-setup.md",
      "Fix the cause, then run: localm setup-llama --backend {backend} --force"] },
    { "to": "remedy.runtimeLater", "may": "settings", "says": [
      "To retry later: localm setup-llama --backend {backend} --force",
      "Retry later: localm setup-llama --backend {backend} --force"] },
    { "to": "remedy.runtimeOrVulkan", "may": "settings", "says": [
      "Retry with localm setup-llama --backend {backend} --force, or use --backend vulkan"] },
    { "to": "remedy.runtimeMove", "may": "settings", "says": [
      "Move it with: localm setup-llama --rollback (previous build), localm setup-llama --tag default (the build localm ships and confirmed), or localm setup-llama --tag latest (track upstream)"] },
    { "to": "remedy.runtimeOther", "may": "settings", "says": [
      "Please report it. To try another build meanwhile: localm setup-llama --tag <release> (for example --tag {tag})"] },
    { "to": "remedy.runtimeTested", "may": "settings", "says": [
      ", or run 'localm setup-llama --tag default' for localm's confirmed build",
      "; the build localm pins is installed by localm setup-llama --backend hip --tag default",
      "Go back with: localm setup-llama --tag {any} ({any})"] },
    { "to": "remedy.runtimeSetBuild", "may": "settings", "says": [
      "Set one with localm setup-llama --tag <tag>",
      ": to choose again, run 'localm setup-llama --tag {any}'"] },
    { "to": "remedy.runtimeClose", "may": "settings", "says": [
      "Close anything using the runtime (a running `localm serve` or `localm gui`, a Python session that imported localm, another setup-llama) and run the same command again"] },
    { "to": "remedy.diagnostics", "may": "settings", "says": [
      " - run 'localm doctor' to check hardware detection if you do have a supported GPU",
      "Run 'localm doctor' to check whether venv creation is broken on this machine",
      "Check with: localm doctor",
      "Run localm doctor to check"] },
    { "to": "remedy.report", "says": [
      "Please report it with 'localm bug-report'",
      "localm bug-report sends the details to the maintainer"] },
    { "to": "remedy.redistributable", "says": [
      ": run 'localm setup-llama', which offers to install it",
      "; run 'localm setup-llama', which offers to install it"] },
    { "to": "remedy.repairAfter", "may": "settings", "says": [
      "once the update has finished, run: localm integrity --repair",
      "once it has finished, run: localm integrity --repair"] },
    { "to": "remedy.repairFiles", "may": "settings", "says": [
      "; then run: localm integrity --repair",
      "localm integrity --repair",
      "; run localm update --repair to bring every part to the installed version",
      "; run `localm update --repair` again",
      "To repair the packages: localm update --repair"] },
    { "to": "remedy.launcher", "may": "settings", "says": [
      "Close every LocaLM window and run `localm make-launcher --force` again",
      ": close every LocaLM window and run `localm make-launcher --force` again"] },
    { "to": "remedy.versions", "may": "settings", "says": [
      " (Settings > System > Updates > Choose a version, or 'localm update --to <version>')",
      "localm update --list shows the releases you can install"] },
    { "to": "remedy.comfySetup", "may": "settings", "says": [
      "Run 'localm comfy setup' first",
      "To set it up: localm comfy setup"] },
    { "to": "remedy.comfyAgain", "may": "settings", "says": [
      "Reinstall it: 'localm comfy remove' then 'localm comfy setup'",
      "Remove it first (localm comfy remove), then run setup again",
      " (to install it: localm comfy remove, then localm comfy setup)"] },
    { "to": "remedy.comfyFresh", "may": "settings", "says": [
      " - clear your ComfyUI folder setting (Settings -> Media, or comfy_workdir in config) and run 'localm comfy setup' again to install a fresh, hardware-matched ComfyUI instead"] },
    { "to": "remedy.comfyPackages", "may": "settings", "says": [
      "To switch: localm comfy update --reinstall-requirements (downloads several GB)"] },
    { "to": "remedy.comfyRestart", "may": "settings", "says": [
      " (run: localm comfy restart)"] },
    { "to": "remedy.comfyStop", "may": "settings", "says": [
      "Stop it with: localm comfy stop, then try again"] },
    { "to": "remedy.adapterAttach", "may": "models", "says": [
      "Attach it with 'localm adapter attach'",
      "Attach it to its base model with 'localm adapter attach <adapter> <base>' and run the base model"] },
    { "to": "remedy.adapterDetach", "may": "models", "says": [
      "Detach it with 'localm adapter detach' or restore the file"] },
    { "to": "remedy.roleLater", "may": "models", "says": [
      " - registering it as 'unknown'. Run it by name, or set its type later: localm set-type <name> <type>"] },
    { "to": "remedy.otherName", "may": "models", "says": [
      "Pull with another name (--name), or remove the registration first (localm rm {name}, which keeps that file)",
      "Retry with a different -n name, or 'localm alias' it in"] },
    { "to": "remedy.interrupted", "may": "models", "says": [
      "Delete its saved data with localm pull --delete-interrupted {any} and pull the model again to download the current version"] },
    { "to": "remedy.setupRepairs", "says": [
      "Run localm's setup again, which repairs that"] },
    { "to": "said.noInstaller", "says": [
      "Nothing was installed: uv, the installer localm uses, was not found. Start setup-gui in LocaLM's folder and choose \"Repair or reinstall\""] },
    { "to": "remedy.tryChat", "says": [
      "Try it: localm run <model>"] },
    { "to": "remedy.noRollback", "may": "settings", "says": [
      "localm setup-llama --rollback will not offer this build later"] },
    { "to": "remedy.runtimePinned", "may": "settings", "says": [
      " - setup-llama and localm update will keep this build until you run localm setup-llama --tag {tag} (back to localm's confirmed {tag})"] },
    { "to": "remedy.updateThenRuntime", "may": "settings", "says": [
      "Update localm and re-run 'localm setup-llama --force' to move forward again"] },
    { "to": "remedy.repairLater", "may": "settings", "says": [
      "; keep both and run `localm update --repair` again once the programs that use the files are closed"] },
    { "to": "remedy.integrityShows", "may": "settings", "says": [
      "localm doctor shows which parts disagree"] },
    { "to": "remedy.setting", "key": "net_allow", "group": "server", "may": "owner", "says": [
      "Add it in Settings > Server & network > Allowed domains, or run: localm config net_allow \"{any}\""] },
    { "to": "remedy.setting", "key": "civitai_api_key", "group": "model", "may": "owner", "says": [
      "Set one with `localm config civitai_api_key <key>`"] },
    { "to": "remedy.searchServices", "key": "web_search_services", "group": "server", "may": "owner", "says": [
      "The owner can switch them on: localm config web_search_services no-account (your search words then go to Parallel, Keenable, Exa and You.com, which keep them and may use them to train AI; Keenable is for personal use only)"] },
    { "to": "remedy.keepChats", "says": [
      "Set mode/chat_mode to 'log' or 'full' to enable it",
      "Set mode/chat_mode to 'log' or 'full' to enable them",
      "Set mode/coder_mode to 'log' or 'full' to enable them"] },
    { "to": "remedy.setting", "key": "voice_stt_model", "group": "plugins", "may": "settings", "says": [
      ", or set a different model: localm config voice_stt_model tiny",
      ", or use a smaller model (localm config voice_stt_model tiny)"] },
    { "to": "remedy.keyLetters", "says": [
      "API key must use only letters, numbers, '-' and '_' (the characters 'localm key generate' produces). Spaces, punctuation, and non-English letters cannot be sent reliably in an HTTP Authorization header, so most clients would fail to authenticate with such a key"] },
    { "to": "remedy.emptyKeyFile", "says": [
      "owner key file {any} exists but holds no key; treating it as NO key, so the server runs in OPEN (keyless) mode - set a key (the launcher, `localm key set`, or LOCALM_API_KEY) or delete the file"] },
    { "to": "remedy.downloadBrowser", "says": [
      "Download it with the Download browser button in Settings > Server & network or on the Browser tab, or run:  localm setup-browser"] },
    { "to": "remedy.noReportSaved", "says": [
      "Privacy mode: no bug report was saved. Run localm bug-report to file one, or turn on \"Keep diagnostics for bug reports\" to keep these automatically"] },
    { "to": "remedy.sendReport", "says": [
      "Run localm bug-report --send to send it now (no GitHub account needed) - or email/Discord it yourself"] },
    { "to": "remedy.interruptedList", "says": [
      "{count} interrupted download(s): localm pull --list-interrupted"] },
    { "to": "remedy.manageHere", "says": [
      "Open-mode management requires the localm GUI shell on this machine, or an API key (run 'localm key generate')"] },
    { "to": "remedy.noGrammar", "says": [
      "The package for grammars, xgrammar, is not installed. This model cannot constrain generation to a grammar, so the requested grammar would be ignored and the reply would not match it. Use a GGUF-format model (grammar support is built in), or install the grammar extra for HuggingFace-format models with: pip install 'localm[grammar]'",
      "This model cannot constrain generation to a grammar, so the requested grammar would be ignored and the reply would not match it. Use a GGUF-format model (grammar support is built in), or install the grammar extra for HuggingFace-format models with: pip install 'localm[grammar]'",
      "The grammar extra is installed but xgrammar failed to load, so the requested grammar would be ignored and the reply would not match it. Update the extra with: pip install -U 'localm[grammar]', or use a GGUF-format model (grammar support is built in)"] },
    { "to": "remedy.grammarOff", "says": [
      "The grammar constraint failed while this reply was generated, so the reply does not follow the requested grammar. Grammar-constrained sampling is off for this model until localm restarts. Restart localm, or update the grammar extra with: pip install -U 'localm[grammar]'"] },
    { "to": "remedy.isReranker", "says": [
      "'{name}' is a reranker: it scores query and document pairs (localm rerank), it does not produce embeddings. Choose an embedding model",
      "'{name}' is a reranker GGUF: it scores query and document pairs (localm rerank), it does not produce embeddings. Choose an embedding model"] },
    { "to": "remedy.keylessNetwork", "says": [
      "No API key is set and this server is reachable from the network, so it refuses requests. On the server, set a key (localm key generate), or restart it bound to 127.0.0.1"] },
    { "to": "remedy.musicModels", "says": [
      "Native music generation is not available: the default ACE-Step {name} not downloaded ({any}): run 'localm setup-music', or generate from the Music page, which offers the download",
      "the default ACE-Step {name} not downloaded ({any}): run 'localm setup-music', or generate from the Music page, which offers the download"] },
    { "to": "remedy.musicVariant", "says": [
      "the music diffusion model '{name}' is ACE-Step 1.5 without a config.json: {any}. Choose it in the Variant field on the Music page, with --variant on localm music, as native_models.variant in the API, or in Settings > Media > Music"] },
    { "to": "remedy.otherEngine", "says": [
      "stable-diffusion.cpp runtime in {any} lacks a function localm binds ({name}). Reinstall it with 'localm setup-sdcpp --force'",
      "stable-diffusion.cpp runtime is commit {any}, but localm binds commit {name}. Reinstall it with 'localm setup-sdcpp --force'",
      "stable-diffusion.cpp {any}. Reinstall it with 'localm setup-sdcpp --force'",
      "could not load the stable-diffusion.cpp runtime from {any}{why}. Reinstall it with 'localm setup-sdcpp --force', or pick another runtime backend ('localm setup-sdcpp --backend vulkan')",
      "the stable-diffusion.cpp runtime at {any} loaded but reports no compute device, so nothing can run on it. Reinstall it with 'localm setup-sdcpp --force', or pick another runtime backend ('localm setup-sdcpp --backend vulkan')"] },
    { "to": "remedy.speechModel", "says": [
      "This model's architecture ('{any}') is {name}, not a chat model: use it with 'localm speak' or POST /v1/audio/speech",
      "This model's architecture ('{any}') is {name}, not a chat model: use it with 'localm speak'",
      "'{name}' is {any}, not a model that can be loaded or chatted with. Use it with 'localm speak' or POST /v1/audio/speech",
      "'{name}' is {any}, not a model that can be loaded or chatted with. Use it with 'localm speak'",
      "Detected as a text-to-speech model (GGUF metadata). Speak with it using 'localm speak'"] },
    { "to": "remedy.convertFirst", "says": [
      "{file} stores its weights in a format llama.cpp cannot read. Convert it first, either in place or as a copy in LocaLM's models folder: click Convert on the model's card on the Models page, or run: localm convert {any}"] },
    { "to": "remedy.addPackages", "says": [
      "{package} cannot be loaded yet: its own code needs the Python {any}, which localm can add to its own environment. Add them with `localm install-packages {name}`, or with Install packages on the Models page",
      "{package} cannot be loaded yet: its own code needs the Python {any}, which localm can add to its own environment. Add it with `localm install-packages {name}`, or with Install packages on the Models page",
      "{package} cannot be loaded yet: its own code needs the Python {any}, which localm can add to its own environment. It also needs {any}{why} After that, add {any} with `localm install-packages {name}`, or with Install packages on the Models page",
      "`localm install-packages {name}`, or with Install packages on the Models page"] },
    { "to": "remedy.projectorKept", "says": [
      "{file} was changed since it was downloaded from {any} and stays as it is; the published file gets another name. To use that one, attach it with localm attach-mmproj"] },
    { "to": "remedy.projectorOfOther", "says": [
      "Give that model another projector first (localm attach-mmproj), then pull again with --redownload"] },
    { "to": "remedy.projectorWhich", "says": [
      "the registered name of {any} is not unambiguous. Run `localm attach-mmproj NAME FILE` with the name from `localm list`"] },
    { "to": "remedy.removeOther", "says": [
      "A file name holds one file, and --name only sets the registry name. To keep both, pull a file of this repository that has another name. To use this one instead, remove the other first, which deletes its file (localm rm {name}), then pull again",
      "Remove it from the registry first (localm rm {name}, which deletes that file unless you move it out of the folder before), then pull again with --redownload to replace the file"] },
    { "to": "remedy.noProjector", "says": [
      "This model cannot accept image input: '{name}' has no vision projector (mmproj) recorded. If it is a vision model whose repository publishes one, localm fetches it automatically the next time it starts (subject to your network setting) - restart localm, or reload the Models page. If network access off (net_mode=off): {any}; or pull the projector explicitly: `localm pull {spec} --mmproj <repo>:<file>`"] },
    { "to": "remedy.nothingToSync", "says": [
      "'{name}' has nothing to re-sync: no indexed folders and no documents. Index a folder first (localm rag add {any} <folder>)"] },
    { "to": "remedy.goneDocs", "says": [
      "{count} document(s) are no longer on disk{any}. They are FLAGGED, not removed, so nothing is lost if this was temporary; remove them from the collection yourself when you are sure ('localm rag resync {name} --prune-missing')",
      "{count} document(s) are no longer on disk. They are FLAGGED, not removed, so nothing is lost if this was temporary; remove them from the collection yourself when you are sure ('localm rag resync {name} --prune-missing')"] },
    { "to": "", "says": [
      " ('localm rag docs {name}' lists them)"] },
    { "to": "remedy.searchAnew", "says": [
      "an earlier vector index was unusable and was set aside as {any} (nothing was deleted), and the current one does not cover every chunk; using BM25 lexical retrieval only - rebuild it with 'localm rag repair <name> --embed'",
      "NOTE: semantic search is degraded on this collection: {any}. The stored vector index was left in place, not deleted - rebuild it with 'localm rag repair {name} --embed'"] },
    { "to": "remedy.nothingAdded", "says": [
      "Embedding dimension changed ({any}): collection {any} and its stored vectors cannot be mixed with a different model's. Re-embed it in place from the text already stored (no source files needed, nothing deleted): localm rag reembed {name} or use 'Re-embed' on the Knowledge page. To keep the existing index instead, switch the embedding model back{why}"] },
    { "to": "remedy.coderNoServer", "says": [
      "A coder job runs through a localm server and none answered. Start one for this folder ('localm serve' or 'localm gui') and run the job again"] },
    { "to": "remedy.videoModel", "says": [
      "No native video model is set up. The recommended one is {name} ({any}): localm pull {any}. Or set Settings > Media > Video > Native model and its text encoder and VAE",
      "No native video model is set up. The recommended one is {name} ({any}): localm pull {any}; localm pull {path}. Or set Settings > Media > Video > Native model and its text encoder and VAE",
      "No native video model is set up. The recommended one is {name} ({any}): localm pull {any}; localm pull {path}; localm pull {why}. Or set Settings > Media > Video > Native model and its text encoder and VAE"] },
    { "to": "remedy.serverKey", "says": [
      "This server requires an API key. Run `localm key show --reveal` to view the current key (or `localm key generate` to mint one), then pass it with `--api-key <key>` or set the LOCALM_API_KEY environment variable",
      "Pass the key this server expects with `--api-key <key>` or set the LOCALM_API_KEY environment variable. For a localm server, `localm key show --reveal` shows its key"] },
    { "to": "remedy.serverStopped", "says": [
      "Start the server again, then run `localm coder --resume` to continue this session"] },
    { "to": "remedy.stopJob", "says": [
      "This run cannot stop them; the user can, with: localm coder jobs stop <id>",
      "{package} kept running; it runs until the localm server stops; stop it sooner with: localm coder jobs stop {any}",
      "it runs until the localm server stops; stop it sooner with: localm coder jobs stop {any}"] },
    { "to": "remedy.trustProject", "says": [
      "The project's [toolchains] entry ({any}) in .localcoder/config.toml is ignored until you trust this project (localm coder --trust-hooks)"] },
    { "to": "remedy.noCollections", "says": [
      "No RAG collections have been indexed yet. Create one with: localm rag add <name> <path>"] },
    { "to": "remedy.turnsUsed", "says": [
      "This task used all {count} turns of its turn limit, so localm ended it. Split it into smaller jobs"] },
    { "to": "remedy.ownBuild", "says": [
      "localm setup-llama --from <build folder> --force"] },
    { "to": "", "says": [
      " Or run 'localm setup-llama' (or setup again), which offers to install it"] },
    { "to": "remedy.runtimeReinstall", "may": "settings", "says": [
      "localm_llama_runtime is installed but broken ({any}); skipping it as a runtime candidate. Try reinstalling it: uv pip install -e ./runtime"] },
    { "to": "remedy.setupRepairs", "says": [
      "Cannot decode the attached image: the Pillow imaging library is not installed in this localm environment. Install it into the same environment (uv pip install pillow) and try again",
      "Missing: huggingface-hub (run: uv pip install huggingface-hub)"] },
    { "to": "remedy.goneFolders", "says": [
      "If they are gone for good, localm removes them under \"info\" in the row of the collection on the Knowledge page"] },
    { "to": "remedy.nothingSynced", "says": [
      "Nothing was synced: every indexed folder of '{name}' was skipped, so nothing under it was indexed or flagged ({any}{why}). If they are gone for good, localm removes them under \"info\" in the row of the collection on the Knowledge page"] },
    { "to": "remedy.comfyNoVersion", "says": [
      "This managed ComfyUI has no recorded source commit (its source record is missing or unreadable), so a pinned-version update is not possible. Remove it and set it up again to move to the version localm ships"] },
    { "to": "said.netNoDownload", "says": [
      "embedding model '{name}' not present and not auto-downloading (net_mode=off); download it once with the Download button on the Knowledge or memory page, or run localm setup-embeddings (with net_mode=off this also needs net_allow_model_downloads), or set net_mode=allow. Memory and Knowledge use keyword (BM25) search until then"] },
    { "to": "remedy.setting", "key": "keep_diagnostics", "group": "privacy", "may": "owner", "says": [
      "rerun with --debug to save the full trace to a log file"] },
    { "to": "said.needsFile", "says": [
      "This workflow needs a file for: {any}. Give one in the field of that name on the media page, as \"images\" in the API request, or with --input on the command line"] },
    { "to": "said.musicSlow", "says": [
      "the KoboldCpp launcher did not answer --version in {count} s"] },
    { "to": "said.comfyDeps", "says": [
      "ComfyUI's requirements.txt changed at this pin; if ComfyUI misbehaves, re-run with --reinstall-requirements"] },
    { "to": "remedy.otherEngine", "says": [
      "stable-diffusion.cpp publishes no '{name}' build for this platform (available: {any}). {any}; the Vulkan build (--backend vulkan) runs on that GPU"] },
    { "to": "said.nameTaken", "says": [
      "Pull again with --redownload to replace it. To keep it, move it out of this folder first, then pull again",
      "Pull again with --redownload to replace it"] },
    { "to": "said.orSha", "says": [
      "Or pass --sha256 with the expected digest to check the file already here",
      "Or pass --sha256 with this file's expected digest to check the one already here"] },
    { "to": "said.shaOther", "says": [
      "SHA256 mismatch (before download): --sha256 {package}… does not match {any}'s metadata for {name} ({package}…). Refusing to download"] },
    { "to": "said.shaMany", "says": [
      "--sha256 is not supported for a full HuggingFace repo ({any}): a snapshot has many files and no single digest to verify. Drop --sha256, or pull a single file with owner/repo:file.gguf --sha256 <hash>",
      "--sha256 is not supported for a local directory ({any}): a folder has many files and no single digest to verify. Drop --sha256, or point at a single .gguf file"] },
    { "to": "said.shaWrong", "says": [
      "SHA256 mismatch! {any} is {package}…, not --sha256 {package}…. Refusing to register",
      "SHA256 mismatch! The file already at {any} ({package}…) does not match --sha256 ({package}…). It was left as it is"] },
    { "to": "said.alreadyThere", "says": [
      "Non-interactive session - skipping. Use --redownload to force"] },
    { "to": "said.starterChanged", "says": [
      "{file} has changed on Hugging Face. This release of localm pins it at sha256 {line}, and the hub now serves {any}. Refusing to download it. Update localm, or accept the file the hub serves now with --sha256 {package}"] },
    { "to": "said.janInPlace", "says": [
      "Cannot {name} models out of the Jan model store ({any}): every file in it is named model.gguf and the names would collide in the models folder. Register them in place (leave out --store, and do not answer a duplicate with copy or move)"] },
    { "to": "said.builtInOnly", "says": [
      "High-noise steps apply to the native backend; with ComfyUI set the workflow's own sampler steps (Add field on the Video page, workflow_inputs in the API, --set on the command line)",
      "Flow shift applies to the native backend; with ComfyUI set the workflow's own shift field (Add field on the Video page, workflow_inputs in the API, --set on the command line)",
      "Sampler and scheduler apply to the native backend; with ComfyUI set the workflow's own sampler fields (Add field on the Video page, workflow_inputs in the API, --set on the command line)",
      "A native model choice (the diffusion model, --diffusion-model, native_models) applies to the built-in music backend, but Settings > Media > Music has the backend set to '{name}'. Switch the backend to the built-in one, or leave the model unset"] },
    { "to": "parts.ownBuild", "says": [
      "it is a build you installed yourself (setup-llama --from or --url), and no download holds it"] },
    { "to": "said.notTrusted", "says": [
      "The project settings and files in {path} are not trusted, so they are not used: {line}. Review them and trust them with /hooks trust or --trust-hooks",
      "MCP servers {line} are not trusted, so none were started. Review them and trust them with /hooks trust or --trust-hooks (or the coder's hooks button in the GUI), or remove them from the file",
      "Tool hooks in {path} are not trusted, so none of them run: {line}. Review them and trust them with /hooks trust or --trust-hooks, or remove them from the file",
      "Tool hooks and MCP servers in {path} are not trusted: {line}. Review them and trust them with /hooks trust or --trust-hooks, or remove them from the file",
      "memory_file in the project config is not used: the project is not trusted (/hooks to review and trust it); using the default memory file",
      "Project memory {path} is not used: the project is not trusted (/hooks to review and trust it)",
      "User instructions {path} are not used: the project is not trusted (/hooks to review and trust it)",
      "LOCALCODER.md is a link to a file outside this folder and is not used until you trust the project (/hooks to review and trust it)"] },
    { "to": "said.projectProgram", "says": [
      "toolchains: {name} = \"{path}\": this program is started to read its version and to check your code"] },
    { "to": "said.projectAsks", "says": [
      "In this project the coder asks before each use of: {any}"] },
    { "to": "said.projectWhole", "says": [
      "The project's {key} is not used: it must be a whole number, 0 for no limit",
      "The project's {key} is not used: it must be a whole number"] },
    { "to": "said.projectNumber", "says": [
      "The project's {key} is not used: it must be a whole number of 1 or more",
      "The project's {key} is not used: it must be a number from 0 to 2",
      "The project's {key} is not used: it must be a number above 0"] },
    { "to": "said.projectNearest", "says": [
      "The project's always_confirm names {name}, but there is no such tool. Did you mean {any}?"] },
    { "to": "said.projectNoTool", "says": [
      "The project's always_confirm names {name}, but there is no such tool"] },
    { "to": "said.projectNoList", "says": [
      "The project's always_confirm must be a list of tool names. Until it is, every tool that runs commands or tests asks"] },
    { "to": "said.projectUnreadable", "says": [
      "Project config could not be read: {any}\nFix the file or remove it, then run again. It is not ignored, because it may set 'always_confirm' or 'mode' and starting without them would silently drop protections you configured",
      "Project config could not be read: {any}"] },
    { "to": "said.notesLink", "says": [
      "LOCALCODER.md is a link to \"{path}\", outside this folder: project notes the agent reads"] },
    { "to": "said.noAddOn", "says": [
      "Note: {any} came along but is not attached: localm could not tell whether it is {name}'s vision projector. To use it, pass --mmproj {path} when you run the model",
      "Note: {any} came along but none is attached: localm could not tell which one is {name}'s vision projector. To use one, pass its path with --mmproj when you run the model",
      "Note: this looks like a vision-language model, but no vision projector (mmproj) file was found in {name}. It may not be able to see images - if the projector lives in a different repo, pull it explicitly with --mmproj <repo>:<file>"] },
    { "to": "said.notTrustedTool", "says": [
      "{file} was not run: the project's pre_tool_use hooks in {line}"] },
    { "to": "said.customLong", "says": [
      "The --system instructions are {count} characters; only the first {count} are injected into the system prompt ({count} omitted). Shorten the --system text so all of it is followed"] },
    { "to": "said.gitPrograms", "says": [
      "this repository's git settings start programs on it, which needs your yes (--yes, or yes with --coder-shell in an MCP task)"] },
    { "to": "said.languageUnknown", "says": [
      "--toolchain takes language=path or folder/language=path (for example python=/usr/bin/python3.13), got {any}"] },
    { "to": "said.versionOther", "says": [
      "--language {any} was given, but {path} reports {version}; the coder uses {version}, read from the binary"] },
    { "to": "", "says": [
      " Also not used until trusted: {line}",
      " (pass --on-duplicate alias or register to change that)",
      "--toolchain {any}:", "--mmproj was not applied:", "--mmproj is ignored for a civitai: spec (vision projectors are an HF/GGUF concept)"] },
    { "to": "remedy.setting", "key": "comfy_workdir", "group": "media", "may": "owner", "says": [
      "Point localm at your ComfyUI install so it can start it for you: localm config comfy_workdir \"<path-to-your-ComfyUI-folder>\""] },
    { "to": "remedy.setting", "key": "comfy_launch_cmd", "group": "media", "may": "owner", "says": [
      "To name a specific launcher instead of auto-detecting: localm config comfy_launch_cmd \"<path>\\launch-comfyui.bat\""] },
    { "to": "remedy.settingTo", "key": "n_cpu_moe", "group": "model", "may": "settings", "says": [
      ": localm config n_cpu_moe {count}"] },
    { "to": "remedy.setting", "key": "hf_trust_remote_code", "group": "model", "may": "owner", "says": [
      "If you trust the source of this model, turn on 'Allow model-bundled custom code' in Settings > Model, or run: localm config hf_trust_remote_code true"] },
    { "to": "models.bundledCodeNote", "says": [
      "This model ships its own code, which did not run because 'Allow model-bundled custom code' is off; localm used transformers' own support for it instead. That may be why this failed. If you trust the model's source, try turning that setting on (Settings > Model, or `localm config hf_trust_remote_code true`)"] },
    { "to": "models.bundledCodeAlwaysNote", "says": [
      "This model ships its own code, which localm does not run for this kind of model; it uses localm's or transformers' own support for it instead. That may be why this failed"] },
    { "to": "", "says": [
      " Set it up for this card: localm setup-card",
      ", or localm config keep_diagnostics true",
      " Or run: localm config hf_token <token>",
      " (or run: localm config comfy_fast_dequant false)",
      " (or run: localm config comfy_func_shim on)",
      " (or run: localm config comfy_launch_timeout 600)",
      ", or: localm config comfy_output_dir <path>",
      ": localm config n_gpu_layers_auto true",
      ": localm config ctx_auto true",
      " or localm setup-embeddings",
      ", or run localm setup-embeddings",
      ", or run 'localm setup-embeddings'",
      ", or with 'localm pull'",
      " with `localm config {key} <value>` or",
      " (or: localm plugin install {plugin}, then localm plugin enable {plugin})",
      " (e.g. `localm run {name}`, or pick it in the GUI)",
      " (localm plugin install {plugin})",
      " If download fails, pass --from <build dir> or --url <archive>", " Pass --sha256 <hex> to pin one",
      " Or build llama.cpp yourself and pass --from <build dir>", ", or build llama.cpp yourself and pass --from <build dir>",
      " - override with --backend", " If it fails to load, use --backend {backend} or install CUDA Toolkit", " (--tag latest)", " --yes:",
      " Or provision from a local build: localm setup-llama --from <build-dir>",
      " To install without this download, provision from a local build with 'localm setup-llama --from <build-dir>' or '--url <archive-url>'",
      ", or provision from a local build with 'localm setup-llama --from <build-dir>' / '--url <archive-url>'",
      ", or provision from a local build with 'localm setup-llama --from <build-dir>'",
      " You can provide a local build with: localm setup-llama --from <build dir>, or see docs/gpu-setup.md",
      ", or run `localm setup-llama --from <dir>` (or `--url <archive>`) again with the newer build",
      " Run localm models for GGUF shortcuts",
      " `localm gui` still works (Task Manager may then show python.exe)",
      "; run 'localm gui' directly"] }
  ],
  "starts": [
    { "to": "said.exlFamily", "says": [
      "This model's family is {family}, and LocaLM cannot run it in {format} yet"] },
    { "to": "said.familyAsGguf", "says": [
      "A GGUF of the same family runs"] },
    { "to": "said.exlBadFile", "says": [
      "This model file does not fit the model, so it was not loaded"] },
    { "to": "said.exl2Version", "says": [
      "EXL2 models run here with ExLlamaV3 {wanted}, and this installation has {found}, so the model was not loaded. EXL3 models are not affected"] },
    { "to": "said.exl2Tokenizer", "says": [
      "This model is quantized with EXL2, and this folder has neither a tokenizer.json nor a tokenizer.model"] },
    { "to": "said.exlTokenizerDiffers", "says": [
      "No tokenizer.json built from this folder's tokenizer.model reads text the way the file itself does, so the model was not loaded"] },
    { "to": "said.exlFileUnreadable", "says": [
      "The file {any} of this model folder cannot be read, so the model was not loaded"] },
    { "to": "said.noChatTemplate", "says": [
      "This model's folder holds no chat template, so localm can complete text with this model but not chat with it"] },
    { "to": "said.exlTokenizerPackages", "says": [
      "This folder has only a tokenizer.model, which needs newer packages of the ExLlama plugin than the ones installed"] },
    { "to": "said.cardTooOld", "says": [
      "The ExLlama plugin needs an NVIDIA card from the GTX 16 or RTX 20 series or newer. The card in this PC is older"] },
    { "to": "said.needsNvidiaPc", "says": [
      "needs Windows or Linux with an NVIDIA GPU, which this machine does not have"] },
    { "to": "said.needsX64", "says": [
      "needs an x86-64 computer, which this one is not"] },
    { "to": "said.pathLetters", "says": [
      "The path of LocaLM's data folder, of its Python or of the temporary folder has letters the ExLlama compiler cannot read: {path}"] },
    { "to": "said.pathTooLong", "says": [
      "The path of LocaLM's data folder is too long for the files of this download on this Windows: {path}"] },
    { "to": "said.driverTooOld", "says": [
      "The ExLlama plugin needs NVIDIA driver {need} or newer. This PC has {have}"] },
    { "to": "said.latestNotRocm", "says": [
      "Note: '--tag latest' does not apply to the amd-rocm backend - it ships from lemonade-sdk's own release numbering ({any}), a different tag series, fixed by the localm release you are running. The setting stays and applies to every other backend"] },
    { "to": "said.undone", "says": [
      "Undid {key}: restored {path} ({count} lines)",
      "Undid {key}: deleted {path} (file was new)"] },
    { "to": "said.undoneFiles", "says": [
      "Undid {key}: {count} of {count} file(s) -{line}"] },
    { "to": "said.undoneNot", "says": [
      "WARNING: the undo did NOT fully succeed: {any} - these files still hold the change"] },
    { "to": "said.resumed", "says": [
      "Resumed {any} (saved {path}). Your next message continues this conversation",
      "Resumed {any} (saved {path}). Continue where you left off"] },
    { "to": "said.comfyWaits", "says": [
      "Waiting for ComfyUI… ({count}s)"] },
    { "to": "said.comfyMoves", "says": [
      "Other graphics cards were chosen, so ComfyUI starts again on them"] },
    { "to": "said.comfyLaunch", "says": [
      "ComfyUI not running - launching: {any}"] },
    { "to": "said.comfyFolder", "says": [
      "Found a ComfyUI launcher in {path}",
      "Running the launcher from {path}"] },
    { "to": "said.whisperMissing", "says": [
      "The Whisper '{name}' speech model is not downloaded yet, and net_mode={key} does not download automatically. Use the one-time download action (or set net_mode=allow); transcription itself runs fully offline afterwards"] },
    { "to": "said.lessonsKept", "says": [
      "Nothing was changed, because LocaLM could not read or write its files for lessons. Another program may keep one of them open, or the disk may be full. Try again"] },
    { "to": "said.packageBroken", "says": [
      "the package {name} is not complete ({any}), so it cannot be replaced safely"] },
    { "to": "said.driverMissing", "says": [
      "There is an {any} card in this PC, but {system} has no working driver for it. Install its driver and start LocaLM again, then LocaLM can use the card"] },
    { "to": "said.driverRestart", "says": [
      "There is an {any} card in this PC, but Windows uses its driver only after a restart. Restart the PC, then LocaLM can use the card"] },
    { "to": "said.runtimeNoDriver", "says": [
      "kept the {backend} runtime {name}: {system} has no working driver for its graphics card"] },
    { "to": "said.runtimeCardAway", "says": [
      "kept the {backend} runtime {name}: no graphics card it can use is in this PC now"] },
    { "to": "said.netNoDownload", "says": [
      "the download was refused: Network access is off (net_mode=off)",
      "Network access is off (net_mode=off), so {any} was not downloaded",
      "Network access is off (net_mode=off), so the Whisper '{name}' speech model is not downloaded (transcription itself runs fully offline once it is)",
      "Network access is off (net_mode=off), so nothing was pulled",
      "Network access is off (net_mode=off), so the download was not resumed"] },
    { "to": "said.netNoSearch", "says": [
      "Network access is off (net_mode=off), so nothing was searched"] },
    { "to": "said.netNoCheck", "says": [
      "Network access is off (net_mode=off), so localm did not check"] },
    { "to": "said.noRuntime", "says": [
      "The llama.cpp runtime is not installed, so no model can run"] },
    { "to": "said.newerModel", "says": [
      "The model failed to load: this llama.cpp runtime does not know {any} - the model is newer than the runtime, which works"] },
    { "to": "said.partsMissing", "says": [
      "Split GGUF is incomplete - missing part(s): {any}"] },
    { "to": "said.browserExtra", "says": [
      "The browser automation extra is not installed"] },
    { "to": "said.speechPackage", "says": [
      "Speech-to-text needs the faster-whisper package"] },
    { "to": "said.audioFormat", "says": [
      "The attached audio is not a WAV file, and reading other audio formats needs the voice extra"] },
    { "to": "said.sendWav", "says": [
      "Send the clip as WAV"] },
    { "to": "said.speechTimeout", "says": [
      "Transcription timed out: the speech-to-text engine stopped responding and was restarted. The server stayed up - please try again"] },
    { "to": "said.pdfPackage", "says": [
      "PDF support needs the pypdf package"] },
    { "to": "said.videoPackage", "says": [
      "Writing the video needs PyAV, which is not installed"] },
    { "to": "said.exllamaPackages", "says": [
      "The ExLlama plugin cannot load this model: its own packages are not installed"] },
    { "to": "said.customCode", "says": [
      "'{name}' requires custom code: it asks to import and run Python bundled inside the model directory (auto_map). That is arbitrary code execution as the user running localm, so it is refused by default"] },
    { "to": "said.notEmbedding", "says": [
      "'{name}' is not an embedding model: its GGUF header marks it as a {type} model. Choose an embedding model",
      "'{name}' is registered as a {type} model, not an embedding model. Choose an embedding model"] },
    { "to": "said.noEmbedding", "says": [
      "No embedding model available"] },
    { "to": "said.nothingToEmbed", "says": [
      "No embedding model is available, so there is nothing to re-embed with. Set one on the Knowledge page"] },
    { "to": "said.noVectors", "says": [
      "NOTE: no embedding model was available, so the newly indexed documents have no vectors while the rest of this collection does. Semantic search degrades as that gap grows"] },
    { "to": "said.notGguf", "says": [
      "{spec} has no GGUF files. It may be a transformers-format repo"] },
    { "to": "said.repoRefused", "says": [
      "Repository {spec} was not found, or it is private or gated (HuggingFace answers the same way for all three). Check the name"] },
    { "to": "said.unknownModel", "says": [
      "Model '{name}' is not registered, and a scheduled job names a registered model, not a file path",
      "Model '{name}' is not registered"] },
    { "to": "said.unknownType", "says": [
      "'{name}' is a model of unknown type that no chat backend can load"] },
    { "to": "said.noVision", "says": [
      "No vision-capable model could be confirmed in your library. GGUF vision works too (the built-in mtmd path)",
      "No vision-capable model could be confirmed in your library"] },
    { "to": "said.noHearing", "says": [
      "No audio-capable model could be confirmed in your library",
      "No installed model can"] },
    { "to": "said.civitai", "says": [
      "CivitAI refused {any} (HTTP {any}): it needs a CivitAI API key with access to it"] },
    { "to": "said.notAllowed", "says": [
      "'{name}' is not on the allow list (net_allow)"] },
    { "to": "said.engineMissing", "says": [
      "The native {type} runtime is not available"] },
    { "to": "said.engineAgain", "says": [
      "The native image and video runtime is damaged (missing or incomplete: {files}); localm downloads it again"] },
    { "to": "said.engineBusy", "says": [
      "The native image and video runtime is damaged (missing or incomplete: {files}) and in use, so localm cannot replace it now. Start this job again when the other one has ended"] },
    { "to": "said.engineGone", "says": [
      "The native image and video runtime is damaged again (missing or incomplete: {files}), although localm had downloaded it again. A virus scanner may have removed the files. After a restart localm tries once more"] },
    { "to": "said.noImageModel", "says": [
      "No native image model is set up"] },
    { "to": "said.noJobModel", "says": [
      "No model to run this job. Add one on the Models page"] },
    { "to": "said.speechRuntime", "says": [
      "The installed llama.cpp runtime lacks a speech generation function ({any})",
      "The installed llama.cpp runtime predates the speech generation interface localm supports",
      "The installed llama.cpp runtime's speech generation input has a layout localm does not recognise"] },
    { "to": "said.oldRuntime", "says": [
      "This model ('{name}') is a diffusion language model and this llama runtime does not export the calls needed to run one",
      "This model's architecture ('{name}') is an encoder-decoder model, which needs an encoder pass the loaded llama runtime cannot run"] },
    { "to": "said.noAdapters", "says": [
      "this llama runtime does not export the LoRA adapter functions"] },
    { "to": "said.comfyAway", "says": [
      "ComfyUI is not reachable at {any}"] },
    { "to": "said.comfySlow", "says": [
      "ComfyUI did not come up within {any}"] },
    { "to": "said.pluginOff", "says": [
      "The {plugin} plugin is not installed or not enabled, so {any} is not served. Turn it on on the Plugins page"] },
    { "to": "said.onlyWikipedia", "says": [
      "Only Wikipedia was searched, because no search service is switched on"] },
    { "to": "said.noToken", "key": "hf_token", "group": "model", "says": [
      "Downloading from Hugging Face without a token. That works; a free Hugging Face token gives faster downloads and higher rate limits. Add one in Settings > Model > Hugging Face API token"] },
    { "to": "said.comfyLonger", "key": "comfy_launch_timeout", "group": "media", "says": [
      "If it is just a slow first (ZLUDA / ROCm) start, raise 'ComfyUI launch timeout (s)' in Settings > Media"] },
    { "to": "said.noPictures", "says": [
      "This model cannot accept image input (it is text-only), so the attached image would be ignored"] },
    { "to": "said.noAudio", "says": [
      "This model cannot accept audio input, so the attached audio would be ignored"] },
    { "to": "said.switchForPicture", "says": [
      "A vision-capable model is already in your library: {any}. Switch to it and attach the image again"] },
    { "to": "said.switchForAudio", "says": [
      "An audio-capable model is already in your library: {any}. Switch to it and attach the audio again"] },
    { "to": "said.runtimeBroken", "says": [
      "Native llama runtime failed to load: {any}"] },
    { "to": "said.speechModel", "says": [
      "Could not load Whisper model '{name}': {any}. The first use downloads it from HuggingFace - check the network"] },
    { "to": "said.comfyStarts", "says": [
      "localm then runs the launcher it finds there (your own launch-comfyui.bat, or the stock comfyui.bat / run.bat)"] },
    { "to": "said.comfyYourself", "says": [
      "Or start ComfyUI yourself first (default http://127.0.0.1:8188); if it runs elsewhere, enter its address as \"ComfyUI API URL\" in Settings > Media"] },
    { "to": "said.notLoaded", "says": [
      "Failed to load '{name}'"] },
    { "to": "said.onlyTrusted", "says": [
      "Only do that for a model you obtained from a source you trust"] }
  ],
  "progress": [
    "Could not verify release asset list", "If download fails, pass --from", "Warning: this ",
    "Warning: Custom URL download is unverified", "Downloading ", "Fetching", "Backend: ", "CUDA build: ",
    "CUDA runtime: ", "CPU backend: ", "ROCm libraries: ", "Adding AMD's ROCm ", "Bundling ", "Note: ",
    "Pinned llama.cpp ", "Now tracking upstream's newest", "Back to localm's confirmed build", "Rolling back the ",
    "Trying ", "Replacing ", "Re-downloading the ", "Upgrading the ",
    "A bug report was saved", "Send it to the maintainer"],
  "reasons": [
    { "to": "why.notInstalled", "says": [
      "Provisioning {backend} failed",
      "{backend} provisioning failed",
      "{tag} could not be provisioned",
      "Runtime wheel install failed"] },
    { "to": "why.notWorking", "says": [
      "'{backend}' was provisioned but did not load",
      "'{backend}' was provisioned but the native library did not load",
      "You picked '{backend}' and it was provisioned, but the native library did not load",
      "'{backend}' backend provisioned but failed to load",
      "{backend} provisioned but failed to load",
      "The {backend} runtime does not work here"] },
    { "to": "why.pinnedNotWorking", "says": [
      "The pinned llama.cpp build {tag} does not load on this machine"] },
    { "to": "why.stillNotWorking", "says": [
      "The installed runtime still does not load",
      "{tag} did not load either"] },
    { "to": "why.notUsed", "says": [
      "The {backend} build is not used"] },
    { "to": "why.missingLibrary", "says": [
      "Missing OS library", "Cause"] },
    { "to": "why.notDone", "says": [
      "not provisioned"] },
    { "to": "why.noneWorks", "says": [
      "no llama.cpp backend could be provisioned and loaded"] },
    { "to": "why.noneOfThem", "says": [
      "none of {count} backends loaded on this machine - {backend}"] },
    { "to": "why.tries", "says": [
      "Trying {backend}"] },
    { "to": "why.needsVisual", "says": [
      "The {backend} runtime is installed but cannot load until the Microsoft Visual C++ Redistributable is installed. No other backend was tried: none loads without it"] },
    { "to": "why.inUse", "says": [
      "Cannot replace the installed runtime: it is in use"] },
    { "to": "why.incomplete", "says": [
      "Some files were already removed before the lock appeared, so this install is now incomplete - re-run the same command once nothing is using it"] },
    { "to": "why.notPlaced", "says": [
      "The new build could not be put in place"] },
    { "to": "why.notNow", "says": [
      "Cannot provision the runtime right now"] },
    { "to": "why.busy", "says": [
      "Another setup-llama run is already provisioning the runtime. Wait for it to finish, then try again"] },
    { "to": "why.downloadFailed", "says": [
      "Download failed"] },
    { "to": "why.refused", "says": [
      "Refusing to install"] },
    { "to": "why.damaged", "says": [
      "download is too small ({count} bytes < {count} minimum)",
      "download is not a valid zip or tar archive",
      "could not stat downloaded file"] },
    { "to": "why.gotPage", "says": [
      "the response is an HTML page, not the archive - almost always a network that blocks or filters this download (a corporate proxy or security product), not a problem with the release itself",
      "the response is {any}, not the archive - most likely an error response from a proxy or the CDN standing in for the real file (again typically a corporate network filter)"] },
    { "to": "why.cutOff", "says": [
      "the response starts like the real archive but cuts off partway through - this looks like a genuinely interrupted transfer (a dropped or throttled connection), not a deliberate block"] },
    { "to": "why.gotNothing", "says": [
      "nothing was received at all"] },
    { "to": "why.unclear", "says": [
      "the content does not clearly indicate the cause - it is neither a recognisable webpage nor a valid archive"] },
    { "to": "why.wrongFile", "says": [
      "download sha256 does not match the expected pin (expected {any}, got {any}). Refusing to install a possibly tampered or wrong artifact",
      "the release listing's sha256 for {any} ({any}) does not match the pinned sha256 ({any}). Refusing to install it"] },
    { "to": "why.unsafePath", "says": [
      "unsafe path in archive: '{name}'",
      "unsafe link target in archive: '{name}' -> '{name}'"] },
    { "to": "why.lacks", "says": [
      "the archive did not contain {any}",
      "the CUDA runtime bundle contained no libraries"] },
    { "to": "why.notEncrypted", "says": [
      "refused to follow this download off HTTPS ({why}) - the archive would have arrived in cleartext, where anything on the network path can replace it, and its bytes are loaded as a native library. This is not a transient network fault: check the URL"] },
    { "to": "why.stalled", "says": [
      "download stalled (no data for {any}s, after {any} of {any} bytes) - the connection was interrupted or throttled. Retry on a stable network"] },
    { "to": "why.brokeOff", "says": [
      "the connection was interrupted after {any} of {any} bytes ({why}) - this looks like a dropped or flaky connection, not a blocked download. Retry"] },
    { "to": "why.noFile", "says": [
      "the server has no file at {any} (HTTP {any})"] },
    { "to": "why.fileMoved", "says": [
      "the file does not exist there (it may have been moved or removed), so retrying will not help"] },
    { "to": "why.notAllowed", "says": [
      "the server, or a proxy on the way, refused the download of {any} (HTTP {any}): access is denied, which a corporate network filter often causes, so retrying will not help until that changes"] },
    { "to": "why.serverBusy", "says": [
      "the server could not serve {any} right now (HTTP {any}): this is on the server's side, not your connection. Retry in a while"] },
    { "to": "why.noArchive", "says": [
      "the server answered HTTP {any} for {any} instead of the archive. Check the address"] },
    { "to": "why.pinKept", "says": [
      "Your pin is kept, not changed"] },
    { "to": "why.pinBack", "says": [
      "The llama.cpp pin is back to what it was before"] },
    { "to": "why.pinNotBack", "says": [
      "Could not put the llama.cpp pin back"] },
    { "to": "why.noSuchBuild", "says": [
      "the release tag or the archive named in it does not exist. Retrying will not help: check the tag you asked for against the project's published releases"] },
    { "to": "why.buildGone", "says": [
      "{tag} is a release localm pins, and this archive of it is missing, so retrying will not help"] },
    { "to": "why.notHere", "says": [
      "backend '{backend}' has no prebuilt build for {any} on {any}. Available here: {any}",
      "backend '{backend}' is not available on this platform ({any}). Available: {any}"] },
    { "to": "why.insteadOfCuda", "says": [
      "no Linux CUDA build found for llama.cpp tag '{tag}' on {any} - falling back to {backend}",
      "llama.cpp release {tag} has no Linux {any} CUDA runtime bundle for {any} - falling back to {backend}"] },
    { "to": "why.cardUnread", "says": [
      "The amd-rocm build is made per AMD GPU family, and this machine's GPU could not be read ({why})"] },
    { "to": "why.noRocm", "says": [
      "amd-rocm {why} (adapter: {any}; chip: {any})"] },
    { "to": "why.hipOrVulkan", "says": [
      "Use --backend hip, which serves this chip (setup fetches the ROCm libraries it needs), or --backend vulkan"] },
    { "to": "why.vulkan", "says": [
      "Use --backend vulkan, which runs on any AMD GPU"] },
    { "to": "why.lockFolder", "says": [
      "Could not take the provisioning lock at {path}: [{any}"] },
    { "to": "why.noAmdLibraries", "says": [
      "Warning: the AMD ROCm libraries the hip build needs were not added ({why}). It does not load without them"] },
    { "to": "why.comfyNotUpdated", "says": [
      "Could not update ComfyUI to {any}",
      "Could not prepare the update",
      "Update failed"] },
    { "to": "why.comfyNotNow", "says": [
      "The managed ComfyUI cannot be updated now"] },
    { "to": "why.comfyUnknown", "says": [
      "The managed ComfyUI has no recorded source commit (its source record is missing or unreadable), so a pinned-version update is not possible",
      "The managed ComfyUI has no recorded source commit"] },
    { "to": "why.comfyMixed", "says": [
      "Files could not be put back; the managed ComfyUI may be in a mixed state until the next update or use of it puts them back"] },
    { "to": "why.comfyBack", "says": [
      "Rolled back to the previous ComfyUI ({any})"] },
    { "to": "why.comfyPatches", "says": [
      "Re-applying localm patches failed"] },
    { "to": "why.comfyNode", "says": [
      "Updating a pinned custom node failed: custom node {any}"] },
    { "to": "why.comfyIncomplete", "says": [
      "After the update the managed ComfyUI does not read as installed (main.py or venv missing at the new pin)",
      "Provisioning finished but the managed ComfyUI does not read as installed (main.py or venv missing)",
      "the files of the source tree at {path} could not be read"] },
    { "to": "why.comfyAbsent", "says": [
      "No managed ComfyUI is installed"] }
  ],
  "load": [
    { "to": "load.notLoaded", "says": ["library failed to load"] },
    { "to": "load.missing", "says": ["{files} (needed by {any}) - install the driver or program that provides it, then retry"] },
    { "to": "load.isMissing", "says": ["{files} is missing (needed by {any})", "{files} are missing (needed by {any})"] },
    { "to": "load.visual", "says": [
      "{files} is missing (the Microsoft Visual C++ runtime; needed by {any})",
      "{files} are missing (the Microsoft Visual C++ runtime; needed by {any})"] },
    { "to": "load.visualHint", "says": [
      "{files} (the Microsoft Visual C++ runtime) - Run 'localm setup-llama', which offers to install the Microsoft Visual C++ Redistributable, or install it from Microsoft"] },
    { "to": "load.osPackage", "says": ["{package} - install the OS package that provides it, then retry"] },
    { "to": "load.osPackageName", "says": [
      "{package} - on Debian/Ubuntu: sudo apt install {any}",
      "{package} - on Debian/Ubuntu: sudo apt install {any} (or your GPU vendor's Vulkan ICD/driver package)"] },
    { "to": "load.notInstalled", "says": ["{files} not installed at {path}"] },
    { "to": "load.brokenMore", "says": ["; The package {package}: files of it are lost or changed ({any} and {count} more). Install {name} {version} again",
      "The package {package}: files of it are lost or changed ({any} and {count} more). Install {name} {version} again"] },
    { "to": "load.brokenPackage", "says": ["; The package {package}: files of it are lost or changed ({any}). Install {name} {version} again",
      "The package {package}: files of it are lost or changed ({any}). Install {name} {version} again"] },
    { "to": "load.notComplete", "says": [".; These Python packages are not complete", "; These Python packages are not complete", "These Python packages are not complete"] },
    { "to": "load.notAgain", "says": ["{package} {version} could not be installed again"] },
    { "to": "load.amdUnknown", "says": ["AMD's PyTorch cannot be fetched again: what is left of it does not say which AMD cards it was made for"] },
    { "to": "load.noNetwork", "says": ["They could not be fetched, because localm may not use the network"] },
    { "to": "load.needsNetwork", "says": ["It needs the network"] },
    { "to": "load.notFinished", "says": ["these are no packages", "{program} is not a Python environment any more"] },
    { "to": "load.notTested", "says": ["the load test of the runtime could not be run"] },
    { "to": "load.notForThis", "says": ["runtime loaded but registered no compute backends (\"no backends are loaded\") - this build does not fit this machine"] },
    { "to": "load.noModel", "says": ["the runtime loaded but could not run a model"] },
    { "to": "load.testCode", "says": ["the load test ended with exit code {package}"] },
    { "to": "load.noCard", "says": [
      "the runtime loaded but registered no GPU device (registered: {any})",
      "it loaded but registered no GPU device (registered: {any})"] },
    { "to": "load.driver", "says": ["the GPU driver libraries may be missing"] },
    { "to": "load.otherCard", "says": ["the installed {backend} build was made for {any} cards, and this machine's card needs the one for {path} cards",
      "the installed {backend} build was made for {any}, and this machine's card needs the one for {path}"] },
    { "to": "load.otherVersion", "says": ["the runtime does not match this build's struct layout"] }
  ],
  "scan": [
    { "to": "scan.metaStarts", "of": "gguf-metadata-payload", "says": ["the metadata value {any} starts like {why}; no loader needs it"] },
    { "to": "scan.metaHolds", "of": "gguf-metadata-payload", "says": ["the metadata value {any} holds {path}; no loader needs it"] },
    { "to": "scan.alignBad", "of": "gguf-bad-alignment", "says": ["general.alignment is not a power-of-two u32; llama.cpp refuses this file"] },
    { "to": "scan.unaligned", "of": "gguf-unaligned-tensor", "says": ["tensor {any} starts at an offset that is not a multiple of the alignment ({count}); llama.cpp refuses this file"] },
    { "to": "scan.overlap", "of": "gguf-overlapping-tensors", "says": ["two tensors overlap in the data section"] },
    { "to": "scan.overlapIn", "of": "safetensors-overlapping-tensors", "says": ["{name}: two tensors overlap"] },
    { "to": "scan.short", "of": "gguf-truncated", "says": ["the file is {path} shorter than its tensors (an incomplete download or a damaged file)"] },
    { "to": "scan.shortIn", "of": "safetensors-truncated", "says": ["{name} is {path} shorter than its tensors (an incomplete download or a damaged file)"] },
    { "to": "scan.trailing", "of": "gguf-trailing-data", "says": ["{path} of data follow the last tensor, where no loader reads; {why}"] },
    { "to": "scan.trailingIn", "of": "safetensors-trailing-data", "says": ["{name}: {path} of data follow the last tensor, where no loader reads; {why}"] },
    { "to": "scan.padding", "of": "gguf-nonzero-padding", "says": ["{path} of non-zero data hide in the alignment padding ({count} gap(s); alignment {any})"] },
    { "to": "scan.between", "of": "gguf-unreferenced-data", "says": ["{path} of non-zero data sit between tensors where no tensor points"] },
    { "to": "scan.betweenIn", "of": "safetensors-unreferenced-data", "says": ["{name}: {path} between tensors belong to no tensor"] },
    { "to": "scan.zeroScale", "of": "gguf-q8-zero-scale-data", "says": ["{count} Q8_0 block(s) carry data behind a zero scale ({path} that dequantize to zero)"] },
    { "to": "scan.blocks", "of": "gguf-dead-bytes", "says": ["{count} {any} block(s) hold {why}; the first is in tensor {name} at byte {path}"] },
    { "to": "scan.blocksMin", "of": "gguf-dead-bytes", "says": ["at least {count} {any} block(s) hold {why}; the first is in tensor {name} at byte {path}"] },
    { "to": "scan.unusedNamed", "of": "gguf-unread-tensors", "list": "name", "says": [
      "this file holds {count} tensors the {any} loader does not use, so llama.cpp refuses it (the file lists {path} tensors, the loader builds {folder}); the tensors that look unused: {name}",
      "this file holds {count} tensor the {any} loader does not use, so llama.cpp refuses it (the file lists {path} tensors, the loader builds {folder}); the tensors that look unused: {name}"] },
    { "to": "scan.unusedUnknown", "of": "gguf-unread-tensors", "says": [
      "this file holds {count} tensors the {any} loader does not use, so llama.cpp refuses it (the file lists {path} tensors, the loader builds {folder}); none of the tensor names stands out, so which ones are unused cannot be told",
      "this file holds {count} tensor the {any} loader does not use, so llama.cpp refuses it (the file lists {path} tensors, the loader builds {folder}); none of the tensor names stands out, so which ones are unused cannot be told"] },
    { "to": "scan.weightsLeft", "of": "hf-unread-tensors", "list": "any", "says": [
      "the weight files hold {count} weights the model has no place for, so no loader uses them: {any}",
      "the weight files hold {count} weight the model has no place for, so no loader uses it: {any}"] },
    { "to": "scan.layersIncomplete", "of": "hf-incomplete-layers", "list": "any", "says": [
      "the weight files have {count} places where a layer is missing or incomplete: {any}",
      "the weight files have {count} place where a layer is missing or incomplete: {any}"] },
    { "to": "scan.code", "of": "hf-bundled-code", "key": "hf_trust_remote_code", "list": "any", "says": [
      "this folder ships code ({any}) and it runs when the model loads, because 'Allow model-bundled custom code' is on"] },
    { "to": "scan.codeCalls", "of": "hf-bundled-code-calls", "list": "any", "says": [
      "the code that runs on load starts programs, opens connections, loads native code or runs text as code, or holds a large embedded string: {any}"] },
    { "to": "scan.tplExpands", "of": "template-expands", "says": [
      "{name}: the chat template is made of characters that grow many times over when normalized, which no chat template needs; only part of it was checked"] },
    { "to": "scan.tplLong", "of": "template-too-long", "says": ["{name}: the chat template is {count} KiB long, far longer than a chat template needs; only its first {any} KiB were checked"] },
    { "to": "scan.tplHides", "of": "template-text", "says": ["{name}: the chat template adds hidden text only when the user's message contains {any}"] },
    { "to": "scan.tplWhen", "of": "template-", "known": true, "says": ["{name}: {why}, only when the user's message contains {any}"] },
    { "to": "scan.tpl", "of": "template-", "known": true, "says": ["{name}: {why}"] },
    { "to": "scan.metaIn", "of": "safetensors-metadata-payload", "says": ["{name}: its metadata holds {path}; no loader needs it"] },
    { "to": "scan.entries", "of": "safetensors-header-payload", "says": ["{name}: {count} tensor entr(ies) carry more than a dtype, shape and byte range, for example {any}"] },
    { "to": "scan.names", "of": "safetensors-name-payload", "says": ["{name}: its tensor names hold {path} of text ({count} tensors, {any} of them with no data), far more than a model's names need"] },
    { "to": "scan.sizes", "of": "safetensors-size-mismatch", "says": ["{name}: {count} tensor(s) take a different number of bytes than their dtype and shape give, for example {any}"] },
    { "to": "scan.pickleRuns", "of": "pickle-runs-code", "says": ["{name}: unpickling it would call {any}"] },
    { "to": "scan.pickleRefers", "of": "pickle-unknown-global", "says": ["{name}: it refers to more than tensors and plain values ({any})"] },
    { "to": "scan.extraFiles", "of": "checkpoint-extra-files", "says": ["{name}: the archive holds {count} file(s) its pickles do not use and no checkpoint has, for example {any}"] },
    { "to": "scan.members", "of": "checkpoint-member-payload", "says": ["{name}: {count} member(s) hold something other than what the checkpoint declares, for example {any}"] },
    { "to": "scan.afterEnd", "of": "pickle-trailing-data", "says": ["{name}: {path} of data follow the end of {any}"] },
    { "to": "scan.outside", "of": "checkpoint-unreferenced-data", "says": ["{name}: {path} of data sit outside the archive's members"] },
    { "to": "scan.headerBad", "of": "not checked", "says": ["the GGUF header could not be parsed ({why})"] },
    { "to": "scan.fileUnread", "of": "not checked", "says": ["the file could not be read ({why})", "the model could not be read ({why})"] },
    { "to": "scan.layoutNot", "of": "not checked", "says": ["the data layout was not checked (unusable general.alignment)"] },
    { "to": "scan.typesNew", "of": "not checked", "says": ["tensor type(s) {any} are not known to this localm, so the true end of the tensor data could not be computed"] },
    { "to": "scan.unsized", "of": "not checked", "says": [
      "{count} tensor(s) could not be sized (no dimensions, or a first dimension that is not a whole number of blocks), for example {any}, so the true end of the tensor data could not be computed"] },
    { "to": "scan.truncatedNot", "of": "not checked", "says": ["the data checks did not run on a truncated file"] },
    { "to": "scan.tooLarge", "of": "not checked", "says": ["{name} is larger than {count} MiB and was not read"] },
    { "to": "scan.unread", "of": "not checked", "says": ["{name} could not be read ({why})"] },
    { "to": "scan.unreadEnd", "of": "not checked", "says": ["{name} could not be read to its end ({why})"] },
    { "to": "scan.tplMore", "of": "not checked", "says": ["{count} file(s) in additional_chat_templates were not read: at most {any} chat templates are checked per model"] },
    { "to": "scan.codeUnread", "of": "not checked", "says": ["{name} could not be read for the code check"] },
    { "to": "scan.shardGone", "of": "not checked", "list": "name", "says": ["weight files named by {any} are missing: {name}", "the weight file {name} named by {any} is missing"] },
    { "to": "scan.filesGone", "of": "not checked", "list": "any", "says": ["weight files are missing: {any}"] },
    { "to": "scan.notJson", "of": "not checked", "says": ["{name} is not valid JSON ({why})"] },
    { "to": "scan.partGone", "of": "not checked", "says": ["split part {name} is missing"] },
    { "to": "scan.changed", "of": "not checked", "says": ["the file changed while it was scanned; scan it again"] },
    { "to": "scan.tplPart", "of": "not checked", "says": ["{name} was only partly checked: the chat templates of this model are larger than the lint reads per model"] },
    { "to": "scan.tplFirst", "of": "not checked", "says": ["{name} is {count} KiB long; only its first {any} KiB were checked"] },
    { "to": "scan.tplSkipped", "of": "not checked", "says": ["{count} more chat template(s) were not checked: at most {any} templates and {path} KiB of template text are checked per model"] },
    { "to": "scan.stHeader", "of": "not checked", "says": ["{name}: the safetensors header length is missing or impossible"] },
    { "to": "scan.stParse", "of": "not checked", "says": ["{name}: the safetensors header could not be parsed ({why})"] },
    { "to": "scan.stTypes", "of": "not checked", "says": ["{name}: tensor dtype(s) {any} are not known to this localm, so their sizes were not checked"] },
    { "to": "scan.notZip", "of": "not checked", "says": ["{name} is not a zip-format PyTorch checkpoint (a legacy or damaged one), so only the names its pickles refer to were checked"] },
    { "to": "scan.unchecked", "of": "not checked", "says": ["{name} could not be checked ({why})"] },
    { "to": "scan.noPickle", "of": "not checked", "says": ["{name} holds no pickle, so it is not a checkpoint this localm knows"] },
    { "to": "scan.loaderUnread", "of": "not checked", "says": ["{name}: the loader could not read this file ({why})"] },
    { "to": "scan.refusedScale", "of": "not checked", "says": [
      "{name} cannot be loaded by the installed llama.cpp: its {any} tensor {path} is stored without the weight scale that current llama.cpp releases require for that type. {why}. Ask the publisher for a version re-converted with a current llama.cpp, or use another file of the same model (another quantisation)."] },
    { "to": "scan.refusedType", "of": "not checked", "says": [
      "{name} cannot be loaded by the installed llama.cpp: its tensor {path} is stored as {any}, which current llama.cpp releases cannot use for that tensor. {why}. Ask the publisher for a version re-converted with a current llama.cpp, or use another file of the same model (another quantisation)."] },
    { "to": "scan.hfFailed", "of": "not checked", "says": ["{name}: transformers could not build this model ({why})"] },
    { "to": "scan.hfStopped", "of": "not checked", "says": ["{name}: transformers was stopped while building it: {why}"] },
    { "to": "scan.noRule", "of": "left out", "says": ["{name}: no check for hidden data in this type's blocks"] },
    { "to": "scan.notAsked", "of": "left out", "says": ["{name}: llama.cpp was not asked about this file, because it already failed the checks above"] },
    { "to": "scan.kind", "of": "left out", "says": ["{name} is {why}; whether it holds weights that nothing uses was not checked, localm has no way to tell"] },
    { "to": "scan.noKind", "of": "left out", "says": [
      "{name} does not say what kind of model it is (no general.architecture); whether it holds weights that nothing uses was not checked, localm has no way to tell"] },
    { "to": "scan.prism", "of": "left out", "says": [
      "{name}: this file holds PrismML tensor types, which llama.cpp reads only after localm converts them, so the tensors it uses are not compared with the file's"] },
    { "to": "scan.unusedNot", "of": "left out", "says": [
      "{name}: tensors the loader does not use were not checked ({why})",
      "{name}: weights the loader does not use were not checked ({why})"] },
    { "to": "scan.oldLlama", "of": "left out", "says": [
      "{name}: the installed llama.cpp does not know this model type yet ({why}), so which tensors it uses could not be compared; this says nothing about the file"] },
    { "to": "scan.oldHf", "of": "left out", "says": [
      "{name}: the installed transformers does not know this model type yet ({why}), so which weights it uses could not be compared; this says nothing about the files"] },
    { "to": "scan.noScale", "of": "left out", "says": [
      "{name}: llama.cpp refuses this file because {count} weights have no scale tensor; localm adds the missing scale values when it loads the file, so the tensors it uses were not compared for this file (they are once a repaired copy exists)"] },
    { "to": "scan.noConfig", "of": "left out", "says": ["{name}: no config.json, so the weights its loader uses cannot be named"] },
    { "to": "scan.ownCode", "of": "left out", "says": ["{name}: its loader is the folder's own code, which the scan does not run, so the weights it uses cannot be named"] },
    { "to": "scan.quantized", "of": "left out", "says": [
      "{name}: this model is stored quantized ({any}) and the installed transformers could not build it here without that quantizer's own hardware or packages ({why}), so which weights it uses could not be compared; this says nothing about the files"] },
    { "to": "scan.nextToken", "of": "left out", "list": "any", "says": [
      "{name}: {count} weights belong to the extra next-token prediction layers the config declares; transformers does not read them, so they were not compared: {any}"] }
  ],
  "scanParts": [
    { "to": "scanPart.windows", "says": ["a Windows program", "a Windows program (MZ header)"] },
    { "to": "scanPart.linux", "says": ["a Linux program", "a Linux program (ELF header)"] },
    { "to": "scanPart.archive", "says": ["a {any} archive"] },
    { "to": "scanPart.gzip", "says": ["gzip-compressed data"] },
    { "to": "scanPart.sevenZip", "says": ["a 7-Zip or RAR archive"] },
    { "to": "scanPart.ggufFile", "says": ["another GGUF file"] },
    { "to": "scanPart.startsLike", "says": ["it starts like {why}"] },
    { "to": "scanPart.startsZero", "says": ["it starts with zero bytes"] },
    { "to": "scanPart.formatNew", "says": ["its format is not recognised (it may be compressed or encrypted)"] },
    { "to": "scanPart.alsoZip", "says": ["{why}; the file ends with a ZIP directory, so it also opens as a ZIP archive"] },
    { "to": "scanPart.nan", "says": ["a scale that is not a number"] },
    { "to": "scanPart.zeroContent", "says": ["a zero scale with content no quantizer writes", "quants behind a zero scale", "data behind a zero scale"] },
    { "to": "scanPart.strangeCode", "says": ["a trit byte no encoder writes", "a 2-bit code no encoder writes", "a scale with its unused top bit set"] },
    { "to": "scanPart.cmdProgram", "of": "template-process", "says": ["the chat template contains a command that starts a program or shell"] },
    { "to": "scanPart.cmdDownload", "of": "template-download", "says": ["the chat template contains a download command"] },
    { "to": "scanPart.cmdFiles", "of": "template-file-access", "says": ["the chat template contains a command that reads or writes files"] },
    { "to": "scanPart.cmdUnpack", "of": "template-decompress", "says": ["the chat template contains a decompression or decoding command"] },
    { "to": "scanPart.directive", "of": "template-directive", "says": ["the chat template injects an instruction that overrides the conversation"] },
    { "to": "scanPart.webAddress", "of": "template-url", "says": ["the chat template puts a web address into the prompt"] },
    { "to": "scanPart.gadget", "of": "template-python-gadget", "says": ["the chat template reaches into Python objects (a template-injection pattern)"] },
    { "to": "scanPart.invisible", "of": "template-hidden-characters", "says": ["the chat template contains invisible tag or direction-control characters that can hide text"] },
    { "to": "scanPart.zeroWidth", "of": "template-zero-width-characters", "says": [
      "the chat template contains invisible characters (zero-width, joiner, filler or format characters), which can split words to hide them"] },
    { "to": "scanPart.blob", "of": "template-encoded-blob", "says": ["the chat template contains a long encoded (base64-like) blob"] },
    { "to": "scanPart.projector", "says": ["a projector (it lets a language model see or hear)"] },
    { "to": "scanPart.adapter", "says": ["an adapter (it changes how another model answers)"] },
    { "to": "scanPart.single", "says": ["a single weight file"] },
    { "to": "scanPart.ggufInside", "says": ["a GGUF file inside a model folder"] },
    { "to": "scanPart.imageModel", "says": ["an image or video generation model"] },
    { "to": "scanPart.musicPart", "says": ["the {any} of the {path} music generation model"] },
    { "to": "scanPart.mediaPart", "says": ["the {any} of an image, video or music model"] },
    { "to": "scanPart.noRepair", "says": ["localm cannot repair this"] },
    { "to": "scanPart.noRepairPart", "says": ["localm cannot repair one part of a split model"] },
    { "to": "scanPart.repairFailed", "says": ["localm tried to repair it, but {any}"] },
    { "to": "scanPart.noLlama", "says": ["the llama.cpp runtime could not be identified: {any}"] },
    { "to": "scanPart.llamaGone", "says": ["the llama.cpp runtime is not available"] },
    { "to": "scanPart.torchGone", "says": ["torch or transformers is not installed"] },
    { "to": "scanPart.stopped", "says": ["llama.cpp was stopped while reading it: {any}"] },
    { "to": "scanPart.noAnswer", "says": ["{any} ended without an answer while reading it (exit code {count})", "{any} ended without an answer (exit code {count})"] },
    { "to": "scanPart.needsNew", "says": ["it needs {any}"] },
    { "to": "scanPart.endedEarly", "says": ["the file ended early"] }
  ],
  "parts": [
    { "to": "load.heldBy", "says": ["the runtime is in use by {any}"] },
    { "to": "load.differs", "says": ["it still differs: updates the {any}", "it still differs"] },
    { "to": "load.notStarted", "says": ["could not run setup-llama", "could not run its update"] },
    { "to": "load.notFinished", "says": [
      "setup-llama installed the {any} runtime instead of {path}", "setup-llama installed {any}, not {path}", "the replacement was interrupted", "it reports {any}",
      "the installed uv reports {any}, not {path}", "could not swap in the new uv", "{program} exited {count}"] },
    { "to": "remedy.runtimeBackend", "may": "settings", "says": [
      " (to update the runtime: localm setup-llama --backend {backend} --force)", " (to install it: localm setup-llama --backend {backend} --force)",
      "; to try it again: localm setup-llama --backend {backend} --force", "; to update it: localm setup-llama --backend {backend} --force",
      " To try it again: localm setup-llama --backend {backend} --force", " To retry: localm setup-llama --backend {backend} --force",
      "; to use the GPU: localm setup-llama --backend {backend} --force", "; to try it now: localm setup-llama --backend {backend} --force"] },
    { "to": "", "says": [" (or run: localm setup-llama --backend {backend} --force)"] },
    { "to": "parts.unread", "says": ["could not read the venv's packages"] },
    { "to": "parts.noRecord", "says": ["the venv has no install record of localm, so localm is not installed in it"] },
    { "to": "parts.otherRecord", "says": ["the venv's install record is localm {any}, but localm {name} is installed"] },
    { "to": "parts.packages", "says": ["the venv does not have the dependencies localm {any} needs"] },
    { "to": "parts.different", "says": ["{any}: not as in the package. If you changed these files, your copies are in {folder}"] },
    { "to": "parts.files", "says": ["files of these packages are missing"] },
    { "to": "parts.missing", "says": ["{package} missing (wants {any})"] },
    { "to": "parts.wrong", "says": ["{package} {version} (wants the {any} build)", "{package} {version} (wants {any})"] },
    { "to": "parts.more", "says": ["plus {count} more"] },
    { "to": "parts.runtimeIs", "says": ["the {backend} runtime is {any}, but localm {name} uses {path}"] },
    { "to": "parts.partIs", "says": ["the {any} is {why}, but localm {name} pins {path}"] },
    { "to": "parts.notCompared", "says": ["could not compare the native runtime with this version", "could not compare the components with this version"] },
    { "to": "parts.notComparedOne", "says": [
      "could not ask this release which {any} it installs here", "could not ask this release which PyTorch and custom nodes the {any} uses"] },
    { "to": "parts.notComparedWhy", "says": ["could not compare the installed {any} with this release's pin ({why})"] },
    { "to": "parts.left", "says": ["; it was left as it is", "; they were left as they are", ", so it was left as it is", "; the PyTorch was left as it is"] },
    { "to": "parts.ships", "says": ["; this release ships {any}", "; this release pins {any}"] },
    { "to": "parts.ownBuild", "says": ["kept the llama.cpp build you installed yourself (--from or --url)"] },
    { "to": "parts.setBuild", "says": ["kept your pinned llama.cpp build {any}"] },
    { "to": "parts.newestBuild", "says": ["kept your choice to follow upstream's newest llama.cpp build"] },
    { "to": "parts.noBuildRecord", "says": ["the installed {backend} runtime does not record its build"] },
    { "to": "parts.keptRuntime", "says": ["kept the {backend} runtime {any}"] },
    { "to": "parts.noKernels", "says": [", which has no kernels for this GPU"] },
    { "to": "parts.newFailed", "says": [": the {backend} build {any} did not work here ({why})", ": this release's {any} did not work here ({why})"] },
    { "to": "parts.newNotHere", "says": [": this release's {any} did not work here (the {package} build does not work on this machine)"] },
    { "to": "parts.newNotInstalled", "says": [": this release's {any} could not be installed ({why})"] },
    { "to": "parts.nextStart", "says": ["It is tried again on the next start"] },
    { "to": "parts.cardWasAway", "says": [": its graphics card was not in the PC at the last update"] },
    { "to": "parts.cardHadNoDriver", "says": [": its graphics card had no working driver at the last update"] },
    { "to": "parts.driverBack", "may": "settings", "says": ["; once it has one: localm setup-llama --backend {backend} --force"] },
    { "to": "parts.cardBack", "may": "settings", "says": ["; once the card is back: localm setup-llama --backend {backend} --force"] },
    { "to": "parts.unchanged", "says": ["the {backend} runtime was left as it is (it is current or was changed since)"] },
    { "to": "parts.runtimeInUse", "says": ["the {backend} runtime is in use, so it was not changed"] },
    { "to": "parts.closeThen", "says": [": close {any}, then start localm again", "; close {any}, then start localm again", "close {any}, then start localm again"] },
    { "to": "parts.noCopy", "says": [
      "the {backend} runtime was not re-provisioned because a copy of the current one could not be kept ({why})",
      "the components were not updated because a copy of the current ones could not be kept ({why})"] },
    { "to": "parts.runtimeDone", "says": ["re-provisioned the {backend} runtime"] },
    { "to": "parts.needsVisual", "says": [
      "; no model can load until the Microsoft Visual C++ Redistributable is installed: run 'localm setup-llama', which offers to install it",
      "no model can load until the Microsoft Visual C++ Redistributable is installed: run 'localm setup-llama', which offers to install it",
      "; no model can load until the Microsoft Visual C++ Redistributable is installed", "no model can load until the Microsoft Visual C++ Redistributable is installed"] },
    { "to": "parts.noVisual", "says": [": the Microsoft Visual C++ Redistributable is missing"] },
    { "to": "parts.runtimeNotDone", "says": ["the {backend} runtime was NOT updated to {any} ({why})"] },
    { "to": "parts.oldNotWorking", "says": ["; the previous runtime was put back but does not load either ({why})"] },
    { "to": "parts.notPutBack", "says": ["; putting the previous runtime back FAILED", "; putting the previous versions back FAILED"] },
    { "to": "parts.putBack", "says": ["; the previous versions were put back"] },
    { "to": "parts.notUsed", "says": ["this version does not use the {any}", "this version does not manage a {any}"] },
    { "to": "parts.leftFor", "says": ["left the {any} as it is for {package}"] },
    { "to": "parts.noBuildHere", "says": ["this release ships no {any} build for this platform"] },
    { "to": "parts.failedBefore", "says": ["it did not load on this machine before"] },
    { "to": "parts.picturesOther", "says": [
      "the {name} build of the {any} does not work here ({why}); pictures and videos are made with another one"] },
    { "to": "parts.engineNotHere", "says": ["the {name} build of the {any} does not work here ({why})"] },
    { "to": "parts.engineNeedsVisual", "says": [
      "the {name} build of the {any} needs the Microsoft Visual C++ Redistributable, which is not installed"] },
    { "to": "parts.buildNotHere", "says": ["the {package} build does not work on this machine"] },
    { "to": "parts.setupEnded", "says": ["setup-llama exited {count}"] },
    { "to": "parts.moved", "says": ["moves the runtime from {any} to {backend}: the {name} build cannot use a graphics card of this PC"] },
    { "to": "parts.keptComfy", "says": ["kept the ComfyUI on the version you chose ({any})"] },
    { "to": "parts.keptIntel", "says": ["kept the PyTorch of the ComfyUI ({any}, made for Intel graphics); it cannot use your {path}"] },
    { "to": "parts.comfyNoRecord", "says": ["the ComfyUI has no recorded source commit"] },
    { "to": "parts.keptTorch", "says": ["kept your PyTorch {any}; this release installs the {name} build for the {backend} runtime"] },
    { "to": "parts.keptUv", "says": ["kept your own uv {any} ({path})"] },
    { "to": "parts.nothingDone", "says": ["the components were not updated"] },
    { "to": "parts.oneNotDone", "says": ["the {any} was not updated"] },
    { "to": "parts.oneFailed", "says": ["the {any} was not updated ({why})"] },
    { "to": "parts.done", "says": ["updated the {any}"] },
    { "to": "parts.updated", "says": ["Updated to localm {any}"] },
    { "to": "parts.wentBack", "says": ["Went back to localm {any}"] },
    { "to": "parts.failedUndone", "says": ["The update to {any} failed and was undone"] },
    { "to": "parts.undone", "says": ["The update to {any} was undone"] },
    { "to": "parts.runs", "says": ["localm {any} runs", "localm {any} is in place"] },
    { "to": "parts.ownFilesNamed", "says": ["{count} file(s) that were your own ({why}) are in {path}"] },
    { "to": "parts.ownFiles", "says": ["{count} file(s) that were your own are in {path}"] },
    { "to": "parts.replacedStays", "says": ["What the update replaced stays in {path}"] },
    { "to": "parts.notTidied", "says": [
      "The package cache this update used could not be recorded", "The parts of the update could not be ended", "The record of the update could not be written",
      "The record of the update stays for now"] },
    { "to": "parts.notStarted", "says": ["The update to {any} was not started"] },
    { "to": "parts.halfBack", "says": ["The update to {any} failed ({why}), and localm {name} could not be put back completely"] }
  ],
  "updates": [
    { "to": "why.container", "says": [
      "this localm runs from its container image, so no {any} was made: a change made inside a container is lost when the container is replaced"] },
    { "to": "why.newImage", "says": [
      "pull the newer localm image and recreate the container instead; your models and settings stay in the /data volume"] },
    { "to": "why.updNotPrepared", "says": [
      "this update cannot run its {any} step, so nothing was changed",
      "this update cannot install its dependencies, so nothing was changed"] },
    { "to": "why.updProgram", "says": [
      "the program it needs ({any}) {why}. Run {name} in the localm folder to repair the install, then update again"] },
    { "to": "why.updUv", "says": [
      "this update needs uv to reinstall the dependencies, and uv could not be found or installed"] },
    { "to": "why.keysDiffer", "says": [
      "the saved update signing keys conflict with the built-in ones",
      "the saved update signing keys are not signed by the built-in recovery keys"] },
    { "to": "why.keysUnread", "says": [
      "the saved update signing keys could not be read",
      "the saved update signing keys are corrupt",
      "could not save the update's new signing keys"] },
    { "to": "why.keysRestore", "says": [
      "Restore that file, or reinstall localm"] },
    { "to": "why.sigBad", "says": [
      "refusing to apply the update: its signature does not verify"] },
    { "to": "why.sigFormat", "says": [
      "it is not a {any} signature; a release signed for localm 0.2.0 or earlier is not accepted",
      "unsupported signature format {any}",
      "the signature is longer than {count} characters"] },
    { "to": "why.sigKeys", "says": [
      "it carries key set {count}, older than the trusted key set {count}",
      "it carries a different key set {count} than the trusted one",
      "its new key set is not signed by {count} trusted recovery keys"] },
    { "to": "why.sigUntrusted", "says": [
      "the build is not signed by a trusted release key; it may be tampered with or signed with an unknown key"] },
    { "to": "why.sigNone", "says": [
      "refusing to apply an unsigned update: the release includes no signature",
      "the release has no signature, so nothing shows who built it",
      "the release has no signature"] },
    { "to": "why.sigUnchecked", "says": [
      "the signature could not be checked: the cryptography package is not installed"] },
    { "to": "why.sigMaybe", "says": [
      "It may be signed with an unknown or retired key, or altered after it was signed"] },
    { "to": "why.updNoVersion", "says": [
      "refusing to install {any}: the build has no VERSION: cannot confirm it is the version you chose",
      "the update has no VERSION: cannot confirm it is newer"] },
    { "to": "why.updOther", "says": [
      "refusing to install the build served for {any}: it is {any}: the update server sent a different version than the one you chose",
      "the update server answered {any} for {any}: it sent a different release than the one you chose; nothing was installed",
      "refusing to install: the build differs from the one you confirmed: the update server sent different bytes this time; choose the version again"] },
    { "to": "why.updOwnVersion", "says": [
      "cannot read the installed localm version: without it an update cannot be confirmed as newer; choose the version to install"] },
    { "to": "why.updNotNewer", "says": [
      "refusing to 'update' to {any}: not newer than the installed {any}: anti-rollback blocked a downgrade or a replayed old build"] },
    { "to": "why.updNoServer", "says": [
      "The updater is not configured", "the updater is not configured: set bugreport_upload_url (or update_url) to enable it",
      "the updater is not configured: no update endpoint",
      "no proxy endpoint is configured: set the upload/update URL in config"] },
    { "to": "why.srvError", "says": [
      "the localm proxy returned an error"] },
    { "to": "why.srvAway", "says": [
      "could not reach the localm proxy"] },
    { "to": "why.verOlder", "says": [
      "older than the installed {any}: this is a downgrade"] },
    { "to": "why.verSame", "says": [
      "this is the installed version: it would be reinstalled"] },
    { "to": "why.upToDate", "says": ["already up to date"] },
    { "to": "why.verUnknown", "says": [
      "could not tell whether the latest release is newer (unrecognized version format)", "its version format is not recognised, so it cannot be ordered against the installed one"] },
    { "to": "why.verOldFormat", "says": [
      "released before {any}: its signature is in a format this version does not accept, so it will not verify"] },
    { "to": "why.updOddReply", "says": [
      "the localm proxy returned a non-JSON response",
      "the update server sent an unexpected reply"] },
    { "to": "why.updNoChoice", "says": [
      "the update server does not offer a choice of versions yet: it needs the proxy version that serves /update/releases"] },
    { "to": "why.updNoRelease", "says": [
      "there is no release {any}"] },
    { "to": "why.updNoFile", "says": [
      "the release has no build attached",
      "This release has no downloadable build attached"] },
    { "to": "why.updPlainHttp", "says": [
      "refusing a non-HTTPS update download: the update endpoint must be https",
      "the update download tried to downgrade to http"] },
    { "to": "why.updNoDownload", "says": [
      "the update download failed",
      "could not download the update"] },
    { "to": "why.updChanged", "says": [
      "refusing to install: the downloaded build changed after its signature was checked: the file on disk no longer matches the verified bytes; try the update again"] },
    { "to": "why.updNotLocalm", "says": [
      "refusing to install: the download is not a localm build",
      "the update package does not match what it states, so nothing was updated"] },
    { "to": "why.updNoBackup", "says": [
      "could not back up your data before the downgrade"] },
    { "to": "why.updOlder", "says": [
      "could not prepare the older version to verify later updates",
      "could not prepare the older version to install later updates",
      "could not prepare the older version to replace the Python packages"] },
    { "to": "why.backNoCopy", "says": [
      "the copy this update kept of the parts it replaced cannot be read, so nothing was rolled back",
      "could not keep a copy of the current components, so nothing was rolled back",
      "could not keep a copy of the current native runtime, so nothing was rolled back",
      "could not keep a copy of the running localm code, so nothing was rolled back",
      "the backup is incomplete, so nothing was rolled back"] },
    { "to": "why.backNone", "says": [
      "no update backup to roll back to"] },
    { "to": "why.backNoPart", "says": [
      "a component could not be restored, so nothing was rolled back",
      "the native runtime could not be restored, so nothing was rolled back"] },
    { "to": "why.backInUse", "says": [
      "the native llama.cpp runtime is in use, so nothing was rolled back"] },
    { "to": "why.needsOwner", "says": [
      "Ending the other processes of localm for an update requires an owner (admin) key", "{any} requires an owner (admin) key: it changes which of localm's files count as the release's",
      "Repairing the install requires an owner (admin) key: it reinstalls localm's packages and native runtime", "Installing a chosen version requires an owner (admin) key: it can replace the running code with an earlier version",
      "Rolling the install back to the previous build requires an owner (admin) key: it replaces the running code with an earlier version, which can put back a fixed defect"] },
    { "to": "why.keepNotSaved", "says": ["Your changes could not be recorded; the log says why"] },
    { "to": "why.versionNotIn", "says": ["{version} could not be installed"] },
    { "to": "why.procEnd", "says": [
      "The update to {version} restarts or ends these processes of localm"] },
    { "to": "why.procThen", "says": [
      "A server restarts into the new version by itself, and its helpers end with it and start again (crash watchdog, KoboldCpp, ComfyUI); a chat or a command ends; an MCP server is started again by its client. The same request again restarts or ends them and updates"] },
    { "to": "why.procAgain", "says": ["pid {count}), restarts"] },
    { "to": "why.procWithServer", "says": ["pid {count}), ends with its server, which starts it again"] },
    { "to": "why.backHalfHelp", "says": [
      "The rollback failed partway, so the install may be half-restored. The backup was kept for manual recovery. Details"] },
    { "to": "why.backHalf", "says": [
      "The rollback failed partway, so the install may be half-restored. The backup was kept for manual recovery. Details: the rollback did not finish, so the install may be half-restored",
      "the rollback did not finish, so the install may be half-restored"] },
    { "to": "why.backKept", "says": [
      "; the backup is kept at {folder}"] },
    { "to": "why.backNeither", "says": [
      "rollback incomplete: the components could not be restored nor put back",
      "rollback incomplete: the native runtime could not be restored nor put back"] },
    { "to": "why.backFailedToo", "says": [
      "; putting the components back failed too",
      "; putting the native runtime back failed too"] },
    { "to": "why.updRunning", "says": [
      "another {any} is already being applied: wait for it to finish, then try again",
      "An update of localm is already being started", "an update watchdog of this install may still run; try again once it has ended",
      "an update of this install is in progress; try again once it has finished",
      "an update of this install is in progress; repair it once the update has finished",
      "a start of localm is checking the last update; try again"] },
    { "to": "why.updNotStarted", "says": [
      "the update was not started; nothing was changed"] },
    { "to": "why.updNoStart", "says": [
      "the update was not started"] },
    { "to": "why.updItsProgram", "says": [
      "its program did not take it over (exit {any})",
      "its program could not be started",
      "the program of the new version could not be copied",
      "the program of the new version could not be started",
      "the list of the files of localm {any} could not be made"] },
    { "to": "why.updPip", "says": [
      "this localm was installed with pip: run 'pip install --upgrade localm' instead",
      "this localm was installed with pip, so it cannot repair itself: run 'pip install --force-reinstall localm' instead"] },
    { "to": "why.repNotDone", "says": [
      "another process is updating this install, so nothing was repaired",
      "an update of this install is not finished, so nothing was repaired",
      "the update lock of this install could not be taken, so nothing was repaired",
      "an earlier repair that did not end could not be undone, so nothing was repaired"] },
    { "to": "why.repRestart", "says": [
      "start localm again to finish it"] },
    { "to": "why.repClose", "says": [
      "They are in {path}: close the programs that use them, then run the repair again"] },
    { "to": "why.repNoCopy", "says": [
      "could not keep a copy of the venv, so nothing was repaired",
      "could not copy uv out of the venv, so nothing was repaired"] },
    { "to": "why.repPutBack", "says": [
      "the dependencies could not be reinstalled; the previous ones were put back"] },
    { "to": "why.repWorst", "says": [
      "the dependencies could not be reinstalled AND putting the previous ones back failed"] },
    { "to": "why.repAside", "says": [
      "The files moved aside are in {path} and the copy of the venv in {folder}"] },
    { "to": "why.repNoFile", "says": [
      "the release {any} has no build to repair from: unzip that release over the install folder instead"] },
    { "to": "why.repBadFile", "says": [
      "the build of {any} lists no files: it cannot tell which content is right",
      "the build of {any} cannot be read: nothing was repaired ({why})",
      "the update server sent {any} for {any}: nothing was repaired"] },
    { "to": "why.repLog", "says": [
      "Nothing was repaired; the log says why"] },
    { "to": "why.fileOther", "says": [
      "the signed build states other content for it than this install's list",
      "the build's copy differs from its own list"] },
    { "to": "why.fileOutside", "says": [
      "its folder leads outside the install folder, so it was not written"] },
    { "to": "why.fileInUse", "says": [
      "it could not be written (another program may hold it; the log says why)"] },
    { "to": "why.listNone", "says": [
      "this install has no list of its release's files (a git clone, or an install of a version older than 0.3.4b3)"] },
    { "to": "why.listUnread", "says": [
      "the list of the release's files cannot be read (the log says why)"] },
    { "to": "why.listOther", "says": [
      "the list of the release's files is for {any}, but this install is {any}"] },
    { "to": "why.repParts", "says": [
      "the native runtime could not be repaired",
      "the components could not be repaired"] }
  ],
  "checks": [
    { "to": "check.nameLibrary", "says": [
      "llama.cpp library"] },
    { "to": "check.nameKernels", "says": [
      "GPU kernels"] },
    { "to": "check.nameAbi", "says": [
      "Native ABI"] },
    { "to": "check.nameSpawn", "says": [
      "Worker process spawn"] },
    { "to": "check.nameVenv", "says": [
      "Nested venv creation"] },
    { "to": "check.nameHf", "says": [
      "HF (transformers) backend"] },
    { "to": "check.nameScan", "says": [
      "Model integrity scan"] },
    { "to": "check.libFound", "says": [
      "{name} found in {any}"] },
    { "to": "check.libMissing", "says": [
      "llama binary dir not found - GGUF backend unavailable"] },
    { "to": "check.libNone", "says": [
      "binary dir found ({any}) but no llama .dll/.so/.dylib - contents: [{why}]"] },
    { "to": "check.libUnread", "says": [
      "{name} in {any} cannot be read (corrupt?)"] },
    { "to": "check.libEmpty", "says": [
      "{name} in {any} is empty (0 bytes) - corrupt"] },
    { "to": "check.libSmall", "says": [
      "{name} found in {any} but is suspiciously small ({count} bytes, expected multiple MB) - it may be truncated/corrupt"] },
    { "to": "check.blas", "says": [
      "{any} - GPU matrix ops will crash the native process"] },
    { "to": "check.envIgnored", "says": [
      "LLAMA_CPP_LIB={any} does not hold the llama library; it is ignored and the runtime below is used"] },
    { "to": "check.kernelsOk", "says": [
      "the ROCm runtime has kernels for your GPU ({any})"] },
    { "to": "check.kernelsBad", "says": [
      "the ROCm runtime has no GPU kernels for your GPU ({any}); it was built for {any}, so a model load on this GPU aborts"] },
    { "to": "check.kernelsUnknown", "says": [
      "could not check that the ROCm runtime has kernels for your GPU"] },
    { "to": "check.kernelsUnused", "says": [
      "{name}: no kernels in this runtime; an integrated GPU, not used for models while a discrete GPU is present"] },
    { "to": "check.kernelsGuessed", "says": [
      "the HIP runtime did not report which GPUs are integrated; taken from the architecture name: {any}"] },
    { "to": "check.abiOk", "says": [
      "native ABI: struct layout matches this build"] },
    { "to": "check.abiBad", "says": [
      "native ABI MISMATCH - the runtime's struct layout differs from this build; loading is refused to avoid memory corruption"] },
    { "to": "check.abiSkipped", "says": [
      "native ABI check skipped (LOCALM_SKIP_ABI_CHECK set)"] },
    { "to": "check.abiUnknown", "says": [
      "native ABI not verified"] },
    { "to": "check.abiNoRuntime", "says": [
      "not checked - there is no healthy llama.cpp library to check against"] },
    { "to": "check.spawnOk", "says": [
      "background worker spawn: OK (model loads and voice transcription use this)"] },
    { "to": "check.spawnBad", "says": [
      "background worker spawn FAILED{why} - GGUF model loads and voice transcription will fail even though the runtime above checks out"] },
    { "to": "check.checkFailed", "says": [
      "background worker spawn check errored: {any}",
      "venv-creation check errored: {any}"] },
    { "to": "check.venvOk", "says": [
      "venv creation: OK (the managed-ComfyUI installer uses this)"] },
    { "to": "check.venvBad", "says": [
      "venv creation FAILED{why} - managed ComfyUI setup ('localm comfy setup') will fail even though the runtime above checks out",
      "venv creation FAILED{why} - the venv was created but has no working pip; managed ComfyUI setup ('localm comfy setup') will fail even though the runtime above checks out"] },
    { "to": "check.hfOk", "says": [
      "HF backend (transformers): AutoTokenizer / AutoProcessor / AutoModelForCausalLM load OK"] },
    { "to": "check.hfAbsent", "says": [
      "not installed - the HF backend is optional (torch + transformers)",
      "{name} is not installed - the HF backend is optional (torch + transformers)"] },
    { "to": "check.hfBad", "says": [
      "HF backend (transformers) is installed but UNUSABLE - every HF model load will fail: {any}"] },
    { "to": "check.hfSlow", "says": [
      "HF backend (transformers) not verified - a spawned model worker did not {any} within {count}s and was stopped"] },
    { "to": "check.hfUnknown", "says": [
      "HF backend (transformers) not verified - the check itself errored"] },
    { "to": "check.hfNote", "says": [
      "in a spawned model worker"] },
    { "to": "check.hfMayHang", "says": [
      "an HF model load may hang at the same point"] },
    { "to": "check.hfOwnProcess", "says": [
      "HF models load in a separate worker process, so this can fail even where `{any}` works in a terminal"] },
    { "to": "check.scanMissing", "says": [
      "{count} model was not checked, because the files were not found",
      "{count} models were not checked, because the files were not found"] },
    { "to": "check.scanUnread", "says": [
      "{count} other model has not been checked yet",
      "{count} other models have not been checked yet"] },
    { "to": "check.scanOtherKind", "says": [
      "{count} model is of a kind the scan does not check",
      "{count} models are of a kind the scan does not check"] },
    { "to": "check.scanClean", "says": [
      "nothing found in {count} model",
      "nothing found in {count} models",
      "nothing found in {count} other model",
      "nothing found in {count} other models"] },
    { "to": "check.scanPartly", "says": [
      "nothing found in {count} model, checked only in part",
      "nothing found in {count} models, {count} of them checked only in part",
      "nothing found in {count} other model, checked only in part",
      "nothing found in {count} other models, {count} of them checked only in part"] },
    { "to": "check.scanNothingPartly", "says": [
      "nothing found, checked only in part"] },
    { "to": "check.scanNoWork", "says": [
      "Nothing to do"] },
    { "to": "check.scanNothing", "says": [
      "nothing found"] },
    { "to": "check.scanNoModels", "says": [
      "model integrity: no registered model has files to scan"] },
    { "to": "check.scanFailed", "says": [
      "could not scan the registered models for hidden data"] },
    { "to": "check.scanFailedWhy", "says": [
      "could not scan the registered models for hidden data ({any})"] },
    { "to": "check.scanUnfinished", "says": [
      "the integrity scan could not check everything"] },
    { "to": "check.scanNotAll", "says": [
      "not everything could be checked"] },
    { "to": "check.scanToCheck", "says": [
      "the integrity scan found {count} thing to check",
      "the integrity scan found {count} things to check"] },
    { "to": "check.scanProblems", "says": [
      "the integrity scan found {count} problem",
      "the integrity scan found {count} problems"] },
    { "to": "check.scanUnusedKinds", "says": [
      "checked in part: for image, video and music models, projectors and a few other kinds localm cannot tell whether a file holds weights that nothing uses"] },
    { "to": "check.scanNoRuntime", "says": [
      "{count} model was not checked for weights that nothing uses, because the llama.cpp runtime is not installed",
      "{count} models were not checked for weights that nothing uses, because the llama.cpp runtime is not installed"] },
    { "to": "check.scanBadRuntime", "says": [
      "{count} model was not checked for weights that nothing uses, because the llama.cpp runtime could not be used",
      "{count} models were not checked for weights that nothing uses, because the llama.cpp runtime could not be used"] },
    { "to": "check.scanNoTransformers", "says": [
      "{count} model was not checked for weights that nothing uses, because transformers is not installed or could not be used",
      "{count} models were not checked for weights that nothing uses, because transformers is not installed or could not be used"] },
    { "to": "check.scanTooOld", "says": [
      "{any} was not checked for weights that nothing uses, because the installed llama.cpp does not support it yet",
      "{any} were not checked for weights that nothing uses, because the installed llama.cpp does not support them yet",
      "{any} was not checked for weights that nothing uses, because the installed transformers does not support it yet",
      "{any} were not checked for weights that nothing uses, because the installed transformers does not support them yet"] },
    { "to": "check.scanUpdateHelps", "says": [
      "An update of localm can bring a newer llama.cpp"] },
    { "to": "check.scanFormats", "says": [
      "some weights of {count} model were not searched for hidden data: localm has no check for their format ({any})",
      "some weights of {count} models were not searched for hidden data: localm has no check for their format ({any})"] }
  ],
  "answers": [
    { "to": "said.comfyLinkAdded", "says": [
      "The link was added. ComfyUI offers the files from its next start."] },
    { "to": "said.comfyElsewhere", "says": [
      "The ComfyUI in {folder} runs on another computer and does not find files in LocaLM's folder."] },
    { "to": "said.comfyNotTold", "says": [
      "LocaLM cannot tell the ComfyUI in {folder} about its folder at the start, so it does not find the files. With the link it finds them."] },
    { "to": "said.comfyNotFoundThere", "says": [
      "This file is in LocaLM's folder, where your ComfyUI does not find it. The setting \"Downloaded models for your ComfyUI\" (comfy_downloads) changes that: with \"link\" your ComfyUI finds that folder, with \"comfyui\" downloads are saved into your ComfyUI.",
      "This file is in LocaLM's folder, where your ComfyUI on another computer does not find it. The setting \"Downloaded models for your ComfyUI\" (comfy_downloads) changes that: with \"comfyui\" downloads are saved into your ComfyUI."] },
    { "to": "settings.field.comfyDownloads.option.localm.says", "says": [
      "Your ComfyUI finds them when LocaLM starts it. If you start it yourself, it does not find them."] },
    { "to": "said.comfyFileThere", "says": [
      "Already downloaded: {name} is in {folder}."] },
    { "to": "said.comfyFileBySize", "says": [
      "This file was recognised by its name and size only, so it was not added to the model list."] },
    { "to": "said.comfyLinkNotSaved", "says": [
      "The setting was not saved: {why}"] },
    { "to": "why.comfyNoNodes", "says": [
      "There is no custom_nodes folder in {folder}, so no link was added there."] },
    { "to": "why.comfyOnNetwork", "says": [
      "The ComfyUI folder {folder} is on the network, so no link was added there."] },
    { "to": "why.comfyOtherLink", "says": [
      "{folder} already has a link to another LocaLM, whose data folder is {path}. It stays as it is."] },
    { "to": "why.comfyLinkWrite", "says": [
      "The link could not be written to {folder}: {any}."] },
    { "to": "why.comfyLinkCheck", "says": [
      "The link could not be checked: {any}."] },
    { "to": "why.comfyLinkRemove", "says": [
      "The link could not be removed from {folder}: {any}."] },
    { "to": "why.comfyLinkHidden", "says": [
      "The link in the ComfyUI folder could not be changed."] },
    { "to": "remedy.packagesElsewhere", "says": [
      "While other devices can reach LocaLM, it installs plugin and model packages only for somebody signed in with the owner key."] },
    { "to": "said.notAnswering", "says": [
      "CoderServerError: HTTP 409 error from {any}: '{name}' does not answer now: it is not loaded in this LocaLM, and no other LocaLM answers with it. Nothing was loaded for this request.",
      "'{name}' does not answer now: it is not loaded in this LocaLM, and no other LocaLM answers with it. Nothing was loaded for this request."] },
    { "to": "said.noFsAccess", "says": [
      "This key does not have host filesystem access"] },
    { "to": "said.dataFolderProject", "says": [
      "The project lies in LocaLM's data folder. A session without shell rights does not open there."] },
    { "to": "said.noteSettings", "says": [
      "Updated the settings that named it: {keys}"] },
    { "to": "said.noteSettingsUnread", "says": [
      "Could not read config.json to list the settings that name it: {why}"] },
    { "to": "said.noteWorkflows", "says": [
      "Updated {count} media workflow(s) to the new name"] },
    { "to": "said.noteWorkflowsFailed", "says": [
      "Could not update the media workflow(s) {files}: they still name '{name}'"] },
    { "to": "said.noteWorkflowsError", "says": [
      "Could not update media workflows: {why}"] },
    { "to": "said.noteChats", "says": [
      "Updated {count} saved chat(s) pinned to it"] },
    { "to": "said.noteChatsFailed", "says": [
      "Could not update the saved chat(s) {files}: they are still pinned to '{name}'"] },
    { "to": "said.noteChatsError", "says": [
      "Could not update saved chats: {why}"] },
    { "to": "said.noteJobs", "says": [
      "Updated {count} scheduled job(s) to the new name"] },
    { "to": "said.noteJobsError", "says": [
      "Could not update scheduled jobs: {why}"] },
    { "to": "said.noteIdsSettings", "says": [
      "Could not yet record the model IDs of settings: {why}"] },
    { "to": "said.noteIdsKnowledge", "says": [
      "Could not yet record the model IDs of knowledge collections: {why}"] },
    { "to": "said.noteIdsWorkflows", "says": [
      "Could not yet record the model IDs of media workflows: {why}"] },
    { "to": "said.deleteInUse", "says": [
      "Nothing deleted, the file is in use: {path}"] },
    { "to": "said.deleteInUseName", "says": [
      "Nothing deleted, the file is in use: {path}. A file could not get its name back: {left}"] },
    { "to": "said.deletePartly", "says": [
      "Not all files could be deleted: {path}"] },
    { "to": "said.stillListed", "says": [
      "'{name}' is still on the list: {why}"] },
    { "to": "said.listedAgain", "says": [
      "'{name}' will be listed again: {path} cannot be changed. Restart LocaLM, then remove it again."] },
    { "to": "said.convertingCopy", "says": [
      "Converting {file}, because llama.cpp cannot read its weight format: writing about {need} MiB in {into}. The weights keep their exact values. Your file is not changed."] },
    { "to": "said.convertingPlace", "says": [
      "Converting {file}, because llama.cpp cannot read its weight format: writing about {need} MiB in {into}. The weights keep their exact values. The file is replaced only once the new one is written and checked."] },
    { "to": "said.removeOwnerOnly", "says": [
      "Only the owner can delete files in this folder."] },
    { "to": "said.removeActive", "says": [
      "Cannot remove the active model '{name}' - switch first"] },
    { "to": "said.removeLoaded", "says": [
      "Cannot remove the loaded model '{name}' - unload it first"] },
    { "to": "said.removeHeldAs", "says": [
      "Cannot remove '{name}' - its file is still loaded as '{key}'. Unload it first."] },
    { "to": "said.removeMaybeHeld", "says": [
      "Cannot remove '{name}' - '{key}' is loaded and {why}, so it cannot be ruled out as holding this file. Unload it first."] },
    { "to": "said.notOffList", "says": [
      "This model is not off the list"] },
    { "to": "said.modelNameTaken", "says": [
      "Name already taken: {name}"] },
    { "to": "said.aliasFailed", "says": [
      "Alias failed: {why}"] },
    { "to": "said.noModel", "says": [
      "Model not registered: {name}",
      "'{name}' is not a registered model"] },
    { "to": "said.nameNeedsChar", "says": [
      "A model name needs at least one letter or digit."] },
    { "to": "said.renameFailed", "says": [
      "Rename failed: {why}"] },
    { "to": "said.typeFailed", "says": [
      "Could not set type for {name}"] },
    { "to": "said.noConvertNeeded", "says": [
      "This model does not need converting."] },
    { "to": "said.convertImpossible", "says": [
      "{name} holds PrismML {kinds} tensors. The llama.cpp runtime in use cannot read them and localm cannot convert them: each of their blocks stores an offset that llama.cpp's 2-bit format has no place for, so no conversion keeps the values. Use this model in another format."] },
    { "to": "said.convertBusy", "says": [
      "A model is being converted already."] },
    { "to": "said.convertFailed", "says": [
      "Conversion failed: {why}"] },
    { "to": "said.converted", "says": [
      "Converted. Load {name}."] },
    { "to": "said.fileUnreadable", "says": [
      "The model file cannot be read: {why}"] },
    { "to": "said.noFinding", "says": [
      "This model has no current integrity finding to keep; run the model scan again."] },
    { "to": "said.adapterFileMissing", "says": [
      "the file of '{name}' is missing"] },
    { "to": "said.adapterNotChat", "says": [
      "'{name}' is not a chat model (its type is {type}); adapters attach to GGUF chat models"] },
    { "to": "said.adapterBaseIsAdapter", "says": [
      "'{name}' is itself an adapter, not a base model"] },
    { "to": "said.adapterCannot", "says": [
      "cannot attach '{name}' to '{base}': {why}"] },
    { "to": "said.notAttached", "says": [
      "'{name}' is not an attached adapter"] },
    { "to": "said.pathInvalid", "says": [
      "Invalid path: {why}"] },
    { "to": "said.pathMissing", "says": [
      "Path does not exist: {path}"] },
    { "to": "said.pathNotHf", "says": [
      "Not a HuggingFace model directory: {path}"] },
    { "to": "said.pathNotGguf", "says": [
      "Not a GGUF model file: {path}"] },
    { "to": "said.relocateFailed", "says": [
      "Could not relocate {name}"] },
    { "to": "said.pathUnfinished", "says": [
      "{path} looks like a GGUF file that has not finished copying (only {have} of at least {need} bytes present) - if it is still being copied or downloaded, wait for it to finish and try again."] },
    { "to": "said.pathUnusable", "known": true, "says": [
      "{path}: {why}"] }
  ],
  "answerParts": [
    { "to": "said.comfyElsewhere", "says": [
      "The ComfyUI in {folder} runs on another computer and does not find files in LocaLM's folder."] },
    { "to": "why.comfyNoNodes", "says": [
      "There is no custom_nodes folder in {folder}, so no link was added there."] },
    { "to": "why.comfyOnNetwork", "says": [
      "The ComfyUI folder {folder} is on the network, so no link was added there."] },
    { "to": "why.comfyOtherLink", "says": [
      "{folder} already has a link to another LocaLM, whose data folder is {path}. It stays as it is."] },
    { "to": "why.comfyLinkWrite", "says": [
      "The link could not be written to {folder}: {any}."] },
    { "to": "why.comfyLinkCheck", "says": [
      "The link could not be checked: {any}."] },
    { "to": "why.comfyLinkRemove", "says": [
      "The link could not be removed from {folder}: {any}."] },
    { "to": "why.convUnreadable", "says": [
      "{file} is not a readable GGUF file ({any})"] },
    { "to": "why.convAlignment", "says": [
      "{file} has an unusable general.alignment"] },
    { "to": "why.convTensorSize", "says": [
      "{file}: tensor '{tensor}' cannot be sized"] },
    { "to": "why.convShort", "says": [
      "{file} is shorter than its tensors (an incomplete download or a damaged file)"] },
    { "to": "why.convChanged", "says": [
      "{file} changed while it was being read"] },
    { "to": "why.convEnds", "says": [
      "{file} ends inside tensor '{tensor}'"] },
    { "to": "why.convTensors", "says": [
      "the converted form of {file} does not list the expected tensors"] },
    { "to": "why.convReadBack", "says": [
      "the converted form of {file} did not read back as it was written"] },
    { "to": "why.convSpace", "says": [
      "converting {file} needs about {need} MiB free in {into} but only {free} MiB is free"] },
    { "to": "why.convPlaceKept", "says": [
      "{file} could not be put in place ({any}). No file of the model was changed. Close any program that has it open and convert again."] },
    { "to": "why.convPlaceStuck", "says": [
      "{file} could not be put in place ({any}). Not restored: {files}. Close any program that has it open and convert again."] },
    { "to": "why.convParts", "says": [
      "{file} is missing part(s): {files}"] },
    { "to": "why.convNoFile", "says": [
      "{file} has no model file"] },
    { "to": "why.unconvertible", "says": [
      "{file} holds PrismML {kinds} tensors. The llama.cpp runtime in use cannot read them and localm cannot convert them: each of their blocks stores an offset that llama.cpp's 2-bit format has no place for, so no conversion keeps the values. Use this model in another format."] },
    { "to": "why.registryUnread", "says": [
      "{file} exists but could not be read, so saving would drop every model registered in it; refused. Fix or remove {file} (a .bak may hold a good copy)."] },
    { "to": "why.configUnread", "says": [
      "{file} exists but could not be read, so saving would replace its settings with an older copy or with defaults; refused. Fix or remove {file} (the {file}.bak next to it may hold a good copy)."] },
    { "to": "why.holdRegistered", "says": [
      "this model's registered file path could not be resolved"] },
    { "to": "why.holdNoPath", "says": [
      "it has no recorded model file path"] },
    { "to": "why.holdPath", "says": [
      "its model file path could not be resolved"] },
    { "to": "why.uncPath", "says": [
      "UNC and device paths are not allowed"] },
    { "to": "why.netDrive", "says": [
      "network drives are not allowed"] },
    { "to": "why.baseNotGguf", "says": [
      "{name} is not a GGUF file; GGUF adapters apply to GGUF base models only."] },
    { "to": "why.notAdapter", "says": [
      "{name} is not a GGUF adapter (it declares {what})."] },
    { "to": "why.adapterKind", "says": [
      "{name} is a GGUF adapter of type '{kind}'; only '{only}' adapters are supported."] },
    { "to": "why.adapterArch", "says": [
      "{name} was made for the '{adapter}' architecture but {base} is '{found}'."] },
    { "to": "why.ggufBigEndian", "says": [
      "This GGUF was written for a big-endian machine (for example IBM s390x), so its bytes are swapped for this CPU and it cannot be loaded here. Use the standard little-endian GGUF of the same model."] },
    { "to": "why.ggufOld", "says": [
      "This is a GGUF version 1 file, an early format llama.cpp no longer loads. Use a current GGUF (version 3) of the same model."] },
    { "to": "why.ggufNewer", "says": [
      "This GGUF declares version {version}, which this build of llama.cpp does not understand (it loads versions {low} to {high}). Use a GGUF of version {best}, or update localm if the file is newer."] },
    { "to": "why.imatrix", "says": [
      "This GGUF is an importance matrix (general.type 'imatrix') produced by llama-imatrix to help quantise a model, not a model itself. Point localm at the model's own .gguf file instead."] }
  ]
};

/** What this person may do from the page. Until the server has answered, everything. */
const _rights = { owner: true, settings: true, models: true, packages: true, web: true, keys: true,
  chat: true, readSettings: true, readModels: true, readPlugins: true };

/** Take the rights over from the /api/capabilities answer *data*: `may` names them, `core`
 *  what may be read. */
export function setRights(data) {
  Object.assign(_rights, data.may || {});
  setReads(data.core || {});
}

/** Take over what may be read from the `core` of an /api/capabilities or /api/session answer. */
export function setReads({ chat, settings, models, plugins }) {
  Object.assign(_rights, { chat: chat !== false, readSettings: settings !== false,
    readModels: models !== false, readPlugins: plugins !== false });
}

// The reads many parts of the page make by themselves, and the rights of which one is enough.
const READS = { "/api/conversations": ["chat"], "/api/models": ["chat", "readModels"],
  "/v1/config": ["chat", "readSettings"] };

/** Whether the server would answer a read of *path*; true for a path not in READS. */
export const mayRead = (path) => !Object.hasOwn(READS, path) || READS[path].some(mayDo);

/** Whether this person has the *right* ("settings", see REMEDIES). */
export const mayDo = (right) => !!_rights[right];

/** Stands for the server's refusal of a request that is not sent for lack of the right. */
export const NOT_ASKED = Object.freeze({ ok: false, status: 403 });

/** What this key cannot do: *what* (a command, dictation), who can allow it, and where. */
export const keyCannotText = (what) => t("key.cannot", { what, settings: t("nav.settings"),
  security: t("settings.group.security"), keys: t("settings.keys.title") });

/** The pattern of the ending *says*: a gap becomes a named group (a gap used twice is
 *  named once), white space any run of it. A full stop behind the ending belongs to it.
 *  An ending with a sentence of its own matches only where a sentence can end: at a full
 *  stop, another mark, a line's end or the end of the text. */
export function remedyPattern(says, to) {
  const seen = new Set();
  const src = says.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    .replace(/\\\{(\w+)\\\}/g, (_whole, gap) => {
      const name = seen.has(gap) ? "?:" : `?<${gap}>`;
      seen.add(gap);
      return `(${name}${REMEDIES.gaps[gap]})`;
    }).replace(/\s+/g, "\\s+").replace(/^\\s\+/, to ? "\\s+" : "\\s*");
  return new RegExp(src + (to ? "(?:\\.(?!\\w)|(?=[,;\\]]|\\)(?![\\\\/])|:(?![\\\\/\\d])|\\s*(?:\\n|$)))" : "\\.?(?!\\w)"), "g");
}

const _patterns = (list) => list.flatMap((remedy) =>
  remedy.says.map((says) => ({ remedy, says, pattern: remedyPattern(says, remedy.to) })))
  // An ending goes before the ones it contains.
  .sort((a, b) => b.says.length - a.says.length);
const _PATTERNS = [..._patterns(REMEDIES.list), ..._patterns(REMEDIES.starts)];
const _CHECKS = _patterns(REMEDIES.checks);
const _REASONS = _patterns(REMEDIES.reasons);
const _UPDATES = _patterns(REMEDIES.updates);
const _PARTS = _patterns(REMEDIES.parts);
const _LOAD = _patterns(REMEDIES.load);
const _KNOWN = [..._patterns(REMEDIES.starts), ..._REASONS, ..._patterns(REMEDIES.load)];

/** The entries of *list* for _whole(), the longest sentence first, each cut at its gaps. */
const _cut = (list) => list.flatMap((remedy) => remedy.says.map((says) => ({ remedy, cut: says.split(/\{(\w+)\}/) })))
  .sort((a, b) => b.cut.filter((_c, i) => i % 2 === 0).join("").length - a.cut.filter((_c, i) => i % 2 === 0).join("").length);
const _SCAN = _cut(REMEDIES.scan);
const _SCAN_PARTS = _cut(REMEDIES.scanParts);
const _ANSWERS = _cut(REMEDIES.answers);
const _ANSWER_PARTS = _cut(REMEDIES.answerParts);

const _digits = (count) => Number(String(count).replace(/,/g, "")).toLocaleString(currentLanguage());
const _camel = (key) => key.replace(/_(\w)/g, (_whole, c) => c.toUpperCase());

function _sentence(remedy, gaps) {
  let key = remedy.to;
  if (remedy.may && !_rights[remedy.may]) {
    const elsewhere = remedy.may === "packages" && _rights.plugins && _rights.owner;
    if (!elsewhere) return t("loadNotice.askOwner");
    key = "remedy.packagesElsewhere";
  }
  const plugin = `plugins.label.${gaps.plugin}`;
  return t(key, { ...gaps,
    plugin: hasKey(plugin) ? t(plugin) : gaps.plugin,
    label: remedy.key ? t(`settings.field.${_camel(remedy.key)}.label`) : "",
    place: remedy.key ? `${t("settings.title")} > ${t(`settings.group.${remedy.group}`)}` : "" });
}

/** *text* from the server as the page says it: every ending and start of REMEDIES replaced
 *  by the page's sentence, everything else as it is. A text that is one of the `answers` as a
 *  whole becomes the page's sentence for it. Never for a model's answer, a file's content or
 *  what a person typed. */
export function pageText(text) {
  const out = String(text ?? "");
  const answer = out.includes("\n") ? undefined : _whole(out, _ANSWERS, "", _ANSWER_PARTS);
  if (answer !== undefined) return answer;
  return /localm|LocaLM c|graphics card had no |Your chosen graphics card|ComfyUI|ExLlama plugin needs |^needs (?:Windows or|an x86)|the ExLlama compiler cannot read|files of this download on |neither a tokenizer.json|built from this folder|has only a tokenizer.model, |of this model folder cannot be read|holds no chat template, |LocaLM cannot run it in EXL|does not fit the model, so |EXL2 models run here |^Undid |^Resumed |^loading model |net_mode=|pip install|_mode to |(?:^|[ (])--[a-z]|\/hooks |pre_tool_use|until trusted|^toolchains: |^LOCALCODER|^In this project the coder |^The project's |^Project config /.test(out) ? _swap(out, _PATTERNS) : out;
}

/** A line of the self-checks or of the model scan as the page says it. */
export function checkText(text) {
  return _swap(pageText(text), _CHECKS);
}

/** Whether the words of *remedy* begin a sentence of their own after *before*: in German, behind "Die Ursache:". */
function _opens(remedy, before) {
  return currentLanguage() === "de" && /^[a-zäöü]/.test(t(remedy.to)) && before.endsWith(`${t("why.missingLibrary")}: `);
}

function _swap(text, patterns) {
  let out = text;
  for (const { remedy, says, pattern } of patterns) {
    out = out.replace(pattern, (...found) => {
      const gaps = typeof found.at(-1) === "object" ? found.pop() : {};
      const rest = gaps.rest || "";
      const after = found.at(-1)[found.at(-2) + found[0].length] || "";
      const stop = found[0].endsWith(".") ? "." : "";
      // Nothing is left of a sentence of its own; of the end of another one, its full stop.
      if (!remedy.to) return /(^|[.!?\n])\s*$/.test(found.at(-1).slice(0, found.at(-2))) ? "" : stop;
      let said = (/^[^\w'{-]/.test(says) ? ". " : "") + _sentence(remedy, { ...gaps, name: gaps.name ?? gaps.file, package: gaps.package ?? gaps.file, said: found[0].replace(/\.$/, "") })
        + (rest && ` ${rest[0].toUpperCase()}${rest.slice(1)}.`);
      if (_opens(remedy, found.at(-1).slice(0, found.at(-2)))) said = said[0].toUpperCase() + said.slice(1);
      return !stop && /[,;:)]/.test(after) ? said.replace(/\.$/, "") : said;
    });
  }
  return out;
}

/** A *line* of what the scan says of one model, as the page says it. *kind* is the code of the finding,
 *  "not checked" or "left out": only a sentence of that kind is read. Without words here it stays as it is. */
export function scanText(line, kind) {
  return _whole(line, _SCAN, String(kind).replace("template-conditional-", "template-")) ?? line;
}

/** The words for *line* when one of *entries* of that *kind* is all of it, else undefined. What stands in a gap goes in
 *  unchanged; only the gap {why} gets words of its own, from *parts*, and an entry marked `known` needs them. The gap
 *  that `list` names may end in "and N more". */
function _whole(line, entries, kind, parts = _SCAN_PARTS) {
  for (const { remedy, cut } of entries) {
    if (remedy.of && remedy.of !== kind && !(remedy.of === "template-" && kind.startsWith("template-"))) continue;
    const gaps = _filled(line, cut);
    if (!gaps) continue;
    const why = gaps.why && _whole(gaps.why, parts, kind, parts);
    if (!why && remedy.known) continue;
    if (/^\d+ bytes$/.test(gaps.path)) gaps.path = t("scanPart.bytes", { count: parseInt(gaps.path, 10) });
    for (const [name, held] of Object.entries(gaps)) gaps[name] = held.replace(/\.\.\. \(([\d,]+) characters\)/g, (_all, count) => t("scanPart.length", { count: _digits(count) }));
    const more = (_all, count) => ` ${t("scanPart.more", { count: _digits(count) })}`;
    if (remedy.list) gaps[remedy.list] = gaps[remedy.list].replace(/ and (\d+) more$/, more);
    return _sentence(remedy, why ? { ...gaps, why } : gaps);
  }
  return undefined;
}

/** Where the quoted name that begins at *at* in *line* ends (the server writes it as Python does, with the
 *  quote in it escaped), or *at* when none begins there. */
function _pastQuote(line, at) {
  const mark = line[at];
  if (mark !== "'" && mark !== '"') return at;
  for (let i = at + 1; i < line.length; i += 1) {
    if (line[i] === "\\") i += 1;
    else if (line[i] === mark) return i + 1;
  }
  return at;
}

/** What stands in the gaps of *cut* (text, gap, text, ...) when *line* is that sentence, else null. */
function _filled(line, cut) {
  if (cut.length === 1) return line === cut[0] ? {} : null;
  const end = line.length - cut.at(-1).length;
  if (!line.startsWith(cut[0]) || !line.endsWith(cut.at(-1))) return null;
  const gaps = {};
  let at = cut[0].length;
  for (let i = 1; i < cut.length; i += 2) {
    const next = i + 2 < cut.length ? line.indexOf(cut[i + 1], _pastQuote(line, at)) : end;
    if (next < at || next > end) return null;
    gaps[cut[i]] = line.slice(at, next);
    at = next + cut[i + 1].length;
  }
  return gaps;
}

/** Whether *line* of a job's output only tells how far it is, so it is no reason when the job fails. */
export function isProgress(line) {
  return /^\s*\d+%/.test(line) || REMEDIES.progress.some((start) => line.trim().startsWith(start));
}

/** The last *lines* of a failed installation of the runtime or of ComfyUI, as the server wrote
 *  them, as one text in the page's language. What comes from outside (Windows, GitHub, pip) stays
 *  as it is; a sentence of the page stands before a text that has no words here at all. The advice
 *  for a blocked network is left out when the server answered or a file came, as the reason names the cause then. */
export function failureText(output) {
  const answered = output.some((line) => /HTTP \d{3}\b|bytes received;|sha256/.test(line));
  const setBack = (line) => line.startsWith("The llama.cpp pin is back");
  const lines = output.filter((line) => !setBack(line) && !(answered && line.startsWith("If your network blocks")))
    .concat(output.filter(setBack)).map((line) => line.replace(/^(?:Sorry - |Reason: )| \(\d+ bytes received;[^\n]*?\)(?=\.?(?:\s|$))/g, ""));
  const text = lines.map((line) => _swap(_swap(pageText(line), _REASONS), _LOAD).trim()).filter(Boolean)
    .map((said) => (/[.!?:]$/.test(said) ? said : `${said}.`)).join(" ").replace(/\.(?=;|\.(?:\s|$))/g, "");
  return !text || lines.some((line) => _swap(line, _KNOWN) !== line) ? text : t("why.other", { any: text });
}

/** A line of the card on the installed parts: what differs from this version, or what the last
 *  update did. The line about a runtime whose graphics card was away or had no driver goes to pageText() whole. */
export function partsText(text) {
  return String(text ?? "").split("\n").map((line) => (/no graphics card it can use|has no working driver for its/.test(line) ? pageText(line)
    : _swap(updateText(_swap(line.replace(/ \(and (\d+ more)\)$/, ", plus $1")
      .replace(/(?:managed )?(PyTorch|stable-diffusion\.cpp|KoboldCpp|ComfyUI|llama\.cpp)(?: stack|(?: image| music)? runtime)?/g, "$1"), _PARTS)), _LOAD)
      .replace(/\.(?=[;:]|\.(?:\s|$))/g, ""))).join("\n");
}

/** pageText(), and the reasons of a failed update, roll back or repair of LocaLM itself in the
 *  page's language. */
export function updateText(text) {
  return _swap(pageText(text), _UPDATES);
}
