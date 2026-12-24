// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - remedies.
 *
 * A message of the server may end with what to do about it, written as a command
 * for the terminal. pageText() puts the page's own sentence in its place, in the
 * interface language: the button or the setting that does the same.
 */
"use strict";

// --- ES module imports ---
import { hasKey, t } from "./i18n.js";

/** The endings the server writes. `to` is the text that replaces them,
 *  "" when the rest of the message already says it; `may` is the right the sentence
 *  needs (see setRights); `key` is a setting and `group` its place in Settings.
 *  A gap in braces takes only what GAPS allows, a space any run of white space.
 *  The object is plain JSON. */
export const REMEDIES = {
  "gaps": {
    "backend": "(?:amd-rocm|vulkan|cuda|hip|sycl|metal|cpu|auto)",
    "tag": "(?:latest|default|b\\d{3,7})",
    "plugin": "[a-z][a-z0-9_-]*",
    "spec": "[\\w.-]+/[\\w./@:-]*\\w",
    "name": "[^'\\n]{1,200}",
    "type": "[a-z][a-z-]+",
    "any": "[^\\n]{1,300}?",
    "count": "\\d+",
    "key": "[a-z][a-z0-9_]*",
    "rest": "[^\\n]{1,300}?"
  },
  "list": [
    { "to": "remedy.runtimeChoose", "may": "settings", "says": [
      "Re-provision a backend that fits: localm setup-llama --backend vulkan --force (any GPU, no vendor toolkit) localm setup-llama --backend cpu --force (no GPU) localm setup-llama --backend cuda --force (NVIDIA) localm setup-llama --backend amd-rocm --force (AMD gfx103X, Windows)"] },
    { "to": "remedy.runtimeBackend", "may": "settings", "says": [
      "Install the runtime for your card with: localm setup-llama --backend {backend} --force"] },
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
      " (pip install 'localm[{plugin}]'). {rest}, or install the extra"] },
    { "to": "remedy.addModel", "may": "models", "says": [
      " - pull it whole with: localm pull {spec}",
      "Download the recommended one ({any}) with 'localm pull {spec} --type diffusion-unet --sha256 {any}'",
      "download it with 'localm pull {spec} --type {any}'",
      "Download it with 'localm pull {spec}{any}'",
      "Pull a GGUF model whose projector has an audio encoder, for example `localm pull {spec}`",
      "Pull one, for example 'localm pull {spec}'",
      "Or pull a model that hears audio, for example 'localm pull {spec}', and this route will use it"] },
    { "to": "remedy.addAnyModel", "may": "models", "says": [
      "Re-run 'localm pull' to download all parts",
      "Use 'localm pull' to add a new model",
      " - pull a vision-capable GGUF model with its projector, e.g. `localm pull <repo> --mmproj <repo>:<file>`. Or install the HuggingFace stack (see docs/gpu-setup.md) and load a vision-capable model (Gemma 3 vision / Qwen2.5-VL) instead",
      " - pull a vision-capable HuggingFace model such as a Gemma 3 vision or Qwen2.5-VL checkpoint (`localm pull <repo>`), then run it with --image",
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
      "Run 'localm setup-embeddings' (or set net_mode=allow) to enable semantic search",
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
    { "to": "remedy.setting", "key": "net_allow", "group": "server", "may": "owner", "says": [
      "Add it in Settings > Server & network > Allowed domains, or run: localm config net_allow \"{any}\""] },
    { "to": "remedy.setting", "key": "civitai_api_key", "group": "model", "may": "owner", "says": [
      "Set one with `localm config civitai_api_key <key>`"] },
    { "to": "remedy.setting", "key": "web_search_services", "group": "server", "may": "owner", "says": [
      "The owner can switch them on: localm config web_search_services no-account ({rest})"] },
    { "to": "remedy.setting", "key": "voice_stt_model", "group": "plugins", "may": "settings", "says": [
      ", or set a different model: localm config voice_stt_model tiny",
      ", or use a smaller model (localm config voice_stt_model tiny)"] },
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
<<<<<<< HEAD
      " Set it up for this card: localm setup-card",
=======
>>>>>>> origin/master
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
      " (localm plugin install {plugin})"] }
  ]
};

/** What this person may do from the page. Until the server has answered, everything. */
const _rights = { owner: true, settings: true, models: true, packages: true };

/** Take the rights over from the /api/capabilities answer *data*: `may` names them,
 *  and packages are installed from the page only while no other device can reach it. */
export function setRights(data) {
  Object.assign(_rights, data.may || {});
  _rights.packages = !!_rights.plugins && data.network_bind !== true;
}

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
    }).replace(/\s+/g, "\\s+");
  return new RegExp(src + (to ? "(?:\\.(?!\\w)|(?=[,;:)\\]]|\\s*(?:\\n|$)))" : "\\.?(?!\\w)"), "g");
}

const _PATTERNS = REMEDIES.list.flatMap((remedy) =>
  remedy.says.map((says) => ({ remedy, says, pattern: remedyPattern(says, remedy.to) })))
  // An ending goes before the ones it contains.
  .sort((a, b) => b.says.length - a.says.length);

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

/** *text* from the server as the page says it: every ending of REMEDIES replaced by the
 *  page's sentence, everything else as it is. Never for a model's answer, a file's
 *  content or what a person typed. */
export function pageText(text) {
  let out = String(text ?? "");
  if (!/localm|pip install/.test(out)) return out;
  for (const { remedy, says, pattern } of _PATTERNS) {
    out = out.replace(pattern, (...found) => {
      const gaps = typeof found.at(-1) === "object" ? found.pop() : {};
      const rest = gaps.rest || "";
      const after = found.at(-1)[found.at(-2) + found[0].length] || "";
      const stop = found[0].endsWith(".") ? "." : "";
      if (!remedy.to) return stop;
      const said = (/^\W/.test(says) ? ". " : "") + _sentence(remedy, gaps)
        + (rest && ` ${rest[0].toUpperCase()}${rest.slice(1)}.`);
      return !stop && /[,;:)]/.test(after) ? said.replace(/\.$/, "") : said;
    });
  }
  return out;
}
