# SPDX-License-Identifier: AGPL-3.0-or-later
"""ExLlama worker: runs ONLY inside the isolated child process core's
``_hf_runner`` spawns for ``backend.ExllamaBackend``.

Imported from its file under a private module name, so it uses absolute
imports only. EXL2 and EXL3 folders load through ExLlamaV3; the files beside this one add
what it does not have for EXL2. The prompt is rendered and tokenised with the folder's Hugging Face
tokenizer and chat template, the same path the HF backend uses.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Iterator, Optional

from localm.debuglog import logger

AS_GGUF = " A GGUF of the same family runs."
# Families neither ExLlamaV3 nor families.py has: the name shown, and whether llama.cpp runs a
# GGUF of it.
OTHER_FAMILIES = {
    "GPT2LMHeadModel": ("GPT-2", True),
    "GPTBigCodeForCausalLM": ("GPTBigCode", True),
    "InternLM2ForCausalLM": ("InternLM2", True),
    "Starcoder2ForCausalLM": ("StarCoder2", True),
    "DbrxForCausalLM": ("DBRX", True),
    "Qwen2VLForConditionalGeneration": ("Qwen2-VL", True),
    "GemmoeForCausalLM": ("Gemmoe", False),
}

# Bytes kept free on a card, as ExLlamaV3 does itself.
_CARD_RESERVE = 1024 ** 3 // 2

NO_CUDA_MESSAGE = (
    "ExLlama needs an NVIDIA GPU with CUDA, and the PyTorch in this environment "
    "{why}. Use a GGUF of the same model, or the original Hugging Face weights.")


def _stop_token_ids(model_path: str, tokenizer) -> list[int]:
    """End-of-sequence ids: the tokenizer's, plus every ``eos_token_id`` in
    ``config.json`` and ``generation_config.json`` (an int or a list), plus
    the stop strings every backend uses that are one token of this
    vocabulary (a role header or a turn marker, split by the Hugging Face
    backend's own rule). A stop string that is several tokens is not applied
    here, and that is logged."""
    ids: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    for name in ("config.json", "generation_config.json"):
        try:
            data = json.loads((Path(model_path) / name).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(data, dict):
            continue
        for source in (data, data.get("text_config")):
            value = source.get("eos_token_id") if isinstance(source, dict) else None
            for item in (value if isinstance(value, list) else [value]):
                if isinstance(item, int) and not isinstance(item, bool):
                    ids.add(item)
    from localm.inference.backends._hf_worker import _reply_stops
    stop_ids, text_stops = _reply_stops(tokenizer, None, set(ids))
    if text_stops:
        logger.debug("exllama worker: text stops %s are not applied", sorted(text_stops))
    return sorted(ids | stop_ids)


def _template_messages(messages: list[dict]) -> list[dict]:
    """*messages* for the chat template: list content keeps its text parts;
    any other part raises UnsupportedInputError."""
    from localm.inference.backends.base import UnsupportedInputError
    out = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type", "text") != "text":
                    raise UnsupportedInputError(
                        "EXL2 and EXL3 models in localm take text only; this "
                        f"message carries a {part.get('type')!r} part.")
                # Templates name a part's text "text" or "content".
                text = part.get("text", "")
                parts.append({"type": "text", "text": text, "content": text})
            out.append({**msg, "content": parts})
        else:
            out.append(msg)
    return out


def _beside(name: str):
    """The module ``name.py`` of the folder this file is in, imported once per process."""
    import importlib.util
    import sys
    full = f"_localm_exllama_{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, Path(__file__).resolve().with_name(f"{name}.py"))
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import the ExLlama plugin's {name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[full]
            raise
    return sys.modules[full]


def _require_family(model_path: str, known, added: dict, format_name: str) -> None:
    """Raise ModelRefusedError, naming the family, when the ``config.json`` of *model_path*
    names an architecture that is not in *known*, or a text model of another kind than the
    family of *added* (``families.FAMILIES``) reads. Passes a folder whose config names no
    single architecture."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        (name,) = config["architectures"]
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return

    def refusal(family: str, gguf: bool):
        from localm.inference.backends.base import ModelRefusedError
        shown = format_name.upper()
        sentence = f"This model's family is {family}, and LocaLM cannot run it in {shown} yet."
        return ModelRefusedError(sentence + (AS_GGUF if gguf else ""))

    if name not in known:
        raise refusal(*OTHER_FAMILIES.get(name, (name, False)))
    family, text = added.get(name), config.get("text_config")
    if family and family.text_types and isinstance(text, dict):
        kind = text.get("model_type")
        if kind not in family.text_types:
            raise refusal(f"Llava with a {kind} text model", False)


def _drop_dynamic_rope(config) -> None:
    """Take rope scaling of the type "dynamic" out of the ExLlamaV3 *config*, which has no such type. It
    changes nothing up to ``max_position_embeddings``, which ``backend.cache_tokens_for`` keeps the
    context to."""
    rope = getattr(config, "rope_settings", None)
    scaling = getattr(rope, "rope_scaling", None) or {}
    if rope is not None and scaling.get("rope_type", scaling.get("type")) == "dynamic":
        rope.rope_scaling = None


class _V3Runtime:
    """ExLlamaV3, with what the plugin adds to it for EXL2 folders."""

    def load(self, model_path: str, cache_tokens: int, device: Optional[str], fmt: str = "exl3",
             tokenizer_folder: Optional[str] = None, room: Optional[list] = None,
             shares: Optional[list] = None, numbers: Optional[list] = None) -> None:
        """Load the model on *device*, else over the cards: *room* the bytes each has to give, *shares*
        the typed proportion and *numbers* what each is called, all from :meth:`ExllamaWorker._cards_now`."""
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.architecture.architectures import get_architectures
        added = {}
        if fmt == "exl2":
            _beside("exl2_layer").add_exl2(_beside("exl2_file"), _beside("exl2_kernel"))
            families = _beside("families")
            families.add_families()
            added = families.FAMILIES
        _require_family(model_path, get_architectures(), added, fmt)
        self.config = Config.from_directory(model_path)
        _drop_dynamic_rope(self.config)
        self.model = Model.from_config(self.config)
        self.cache = Cache(self.model, max_num_tokens=cache_tokens)
        if device:
            self.model.load(device=device)
        elif room:
            self._load_in_parts(self.model, room, shares, numbers or [])
        else:
            self.model.load()
        model_folder = getattr(self.config, "directory", None)
        if tokenizer_folder and tokenizer_folder != model_path:
            # ExLlamaV3 reads its tokenizer files from config.directory.
            self.config.directory = tokenizer_folder
        try:
            self.tokenizer = Tokenizer.from_config(self.config)
        finally:
            self.config.directory = model_folder
        self.generator = Generator(model=self.model, cache=self.cache, tokenizer=self.tokenizer)

    def _load_in_parts(self, model, room: list, shares: Optional[list], numbers: list) -> None:
        """Load *model* over the cards, each with its share (:mod:`card_parts`); as ExLlamaV3 divides it
        itself where that does not go or its last card has too little room to compute then. What is not as
        the typed shares say is logged."""
        import torch
        parts = _beside("card_parts")
        cards, short, why = parts.plan(model, self.config.stc, room, shares)
        if shares and why:
            logger.warning("exllama worker: gpu_split_ratios are not applied: %s", why)
        elif shares and short:
            logger.warning("exllama worker: gpu_split_ratios are not applied exactly: %s without room for its part "
                           "gets what fits", " and ".join(f"GPU {numbers[i] if i < len(numbers) else i}" for i in short))
        if cards is None:
            model.load()
            return
        try:
            with parts.Borders(model, cards, torch.cuda.OutOfMemoryError):
                model.load(use_per_device=[have / 1024 ** 3 for have in room])
        except RuntimeError as e:
            if not isinstance(e, torch.cuda.OutOfMemoryError) and "Insufficient VRAM" not in str(e):
                raise
            logger.warning("exllama worker: the model does not fit with these parts (%s); ExLlamaV3 divides it "
                           "itself", e)
            model.unload()
            torch.cuda.empty_cache()
            model.load()
            return
        if parts.went_elsewhere(model, cards):
            logger.warning("exllama worker: a GPU was full before its part of the model was on it; the rest went on "
                           "the next one")

    def job(self, input_ids, max_new_tokens: int, sampling: dict, seed, stop: list):
        from exllamav3 import Job
        from exllamav3.generator.sampler import ComboSampler
        sampler = ComboSampler(
            rep_p=sampling["repeat_penalty"], pres_p=sampling["presence_penalty"],
            freq_p=sampling["frequency_penalty"], temperature=sampling["temperature"],
            min_p=sampling["min_p"], top_k=sampling["top_k"], top_p=sampling["top_p"])
        return Job(input_ids=input_ids, max_new_tokens=max_new_tokens, sampler=sampler,
                   seed=seed, stop_conditions=stop)

    def unload(self) -> None:
        model = getattr(self, "model", None)
        if model is not None:
            model.unload()
        self.generator = self.cache = self.model = None


class ExllamaWorker:
    """One EXL2 or EXL3 model on the GPU, driven by ``_hf_runner``'s dispatch
    loop. Not thread-safe; the runner serialises every call."""

    supports_images = False
    processor_error: Optional[str] = None
    can_embed = False

    def __init__(self, model_path: str, cache_tokens: int,
                 device: Optional[str] = None, packages: Optional[str] = None,
                 fmt: str = "exl3", cards: Optional[list] = None, cards_env: Optional[dict] = None) -> None:
        if fmt not in ("exl2", "exl3"):
            raise ValueError(f"unknown ExLlama format {fmt!r}")
        self.fmt = fmt
        self.model_path = model_path
        self.cache_tokens = int(cache_tokens)
        # "auto" is LocaLM's word for no chosen device; ExLlamaV3 takes only a device or none.
        self.device = None if device == "auto" else device
        self.packages = packages
        # The chosen cards, and what shows them to this process (card_use.enter).
        self.cards, self.cards_env = cards or [], cards_env
        self.context_capacity: Optional[int] = None
        self.resolved_device: Optional[str] = None
        self.load_notes: list[str] = []
        self.last_finish_reason = "stop"
        self._runtime = None
        self._tokenizer = None
        self._stop_ids: list[int] = []

    def load(self) -> None:
        """Show this process the chosen cards only, ready the plugin's own packages (``packages``, a
        folder) where given, check for a CUDA device, then load the tokenizer and the weights.
        Raises ModelRefusedError when PyTorch has no CUDA device (a CPU or ROCm
        build, or no NVIDIA driver)."""
        from localm import card_use
        card_use.enter(self.cards_env)
        if self.packages:
            _beside("envsetup").prepare(self.packages)
        import torch

        from localm.inference.backends.base import ModelRefusedError
        if getattr(torch.version, "hip", None):
            raise ModelRefusedError(NO_CUDA_MESSAGE.format(why="is a ROCm build"))
        if not torch.cuda.is_available():
            raise ModelRefusedError(NO_CUDA_MESSAGE.format(why="sees no CUDA device"))
        from transformers import AutoTokenizer
        folder = Path(self.model_path)
        tokenizer_folder = self.model_path
        if not (folder / "tokenizer.json").is_file() and (folder / "tokenizer.model").is_file():
            tokenizer_folder = _beside("spm_tokenizer").built_folder(self.model_path)
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_folder, trust_remote_code=False)
        from localm.inference.backends._hf_worker import _template_of_last_resort
        _template_of_last_resort(self._tokenizer, self.model_path)
        self._stop_ids = _stop_token_ids(self.model_path, self._tokenizer)
        runtime = _V3Runtime()
        runtime.load(self.model_path, self.cache_tokens, self.device, self.fmt, tokenizer_folder,
                     *self._cards_now(torch))
        self._runtime = runtime
        self.context_capacity = self.cache_tokens
        count = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(count)]
        self.resolved_device = self.device or (
            f"cuda ({', '.join(names)})" if names else "cuda")

    def _cards_now(self, torch) -> tuple[Optional[list], Optional[list], list]:
        """``(the bytes each visible card has to give, the typed shares or None, the number of each card)``.
        ``(None, None, [])``, for a load on one card or as ExLlamaV3 fills them itself, with a device given,
        with one card and when the free memory of a card cannot be read."""
        count = torch.cuda.device_count()
        if self.device or count < 2:
            return None, None, []
        cards = self.cards if len(self.cards) == count else []
        shares = [c.get("share") for c in cards]
        try:
            room = [max(0, int(torch.cuda.mem_get_info(i)[0]) - _CARD_RESERVE) for i in range(count)]
        except Exception as e:  # noqa: BLE001
            logger.warning("exllama worker: the free memory of a GPU could not be read (%s: %s); the GPUs "
                           "are filled one after another", type(e).__name__, e)
            return None, None, []
        return room, ([s for s in shares if s] if shares and all(shares) else None), [c.get("index") for c in cards]

    def unload(self) -> None:
        """Free the model and the cache."""
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.unload()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception as e:
            logger.debug("exllama worker: empty_cache failed: %s", e)

    @property
    def loaded(self) -> bool:
        return self._runtime is not None

    def _loaded_tokenizer(self):
        """The loaded tokenizer. Raises RuntimeError before :meth:`load`."""
        if self._tokenizer is None:
            raise RuntimeError("Model not loaded - call load() first")
        return self._tokenizer

    def _render(self, template_messages: list[dict], thinking: Optional[bool]):
        """``(text, prompt, template_kwargs)`` for *template_messages*: the
        template's rendering and the prompt to tokenise."""
        from localm.inference.backends._hf_worker import (
            _chat_template_text, _require_chat_template)
        from localm.inference.backends.base import thinking_prompt
        tokenizer = self._loaded_tokenizer()
        _require_chat_template(tokenizer)
        template_kwargs = {} if thinking is None else {"enable_thinking": thinking}
        text = tokenizer.apply_chat_template(
            template_messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
        prompt = thinking_prompt(text, _chat_template_text(tokenizer), thinking)
        return text, prompt, template_kwargs

    def count_tokens(self, text: str) -> int:
        """Token count of *text* with the model's tokenizer, or the chars/4
        estimate (logged at debug) when the tokenizer fails."""
        try:
            return max(1, len(self._loaded_tokenizer().encode(text, add_special_tokens=False)))
        except Exception as e:
            logger.debug("exllama worker: tokenizer.encode failed (%s); using the "
                         "chars/4 estimate", type(e).__name__)
            return max(1, len(text) // 4)

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """Token count of *messages* rendered with the chat template, or an
        estimate (logged at debug) when they cannot be rendered: no chat
        template, or a part the model cannot take. The reply itself then
        refuses with the typed error."""
        try:
            template_messages = _template_messages(messages)
            text, prompt, kwargs = self._render(template_messages, None)
            from localm.inference.backends._hf_worker import _tokenize_prompt
            ids = _tokenize_prompt(self._tokenizer, template_messages, text, "cpu",
                                   template_kwargs=kwargs, prompt=prompt)["input_ids"]
            return int(ids.shape[-1])
        except Exception as e:
            logger.debug("exllama worker: chat-template token count failed (%s); "
                         "using an estimate", type(e).__name__)
        pieces: list[str] = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, str):
                pieces.append(content)
            elif isinstance(content, list):
                pieces.extend(str(p.get("text", "")) for p in content if p.get("type") == "text")
        return max(1, len(" ".join(pieces)) // 4)

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("EXL2 and EXL3 models do not produce embeddings in localm")

    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        seed: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        grammar: Optional[str] = None,
        raw_prompt: Optional[str] = None,
        **_unused,
    ) -> Iterator[str]:
        """Yield the reply's text pieces; with *raw_prompt*, the continuation of
        that text tokenised as given with the tokenizer's own special tokens and
        no chat template (*messages* and *thinking* are then not read). Sets
        :attr:`last_finish_reason` to
        "length" when ``max_tokens`` ran out and "stop" otherwise, a cancel
        through *cancel_event* included. Raises ContextCapacityExceededError
        when the prompt leaves no room in the cache."""
        from localm.inference.backends._hf_worker import (
            _resolve_max_new_tokens,
            _tokenize_prompt,
        )
        from localm.inference.backends.base import (
            ContextCapacityExceededError,
            GrammarUnsupportedError,
            reply_opener_of,
        )
        if grammar:
            raise GrammarUnsupportedError(
                "Grammar-constrained output is not available for EXL2 or EXL3 models.")
        if self._runtime is None:
            raise RuntimeError("Model not loaded - call load() first")
        self.last_finish_reason = "stop"
        opener = ""   # the open <think> the prompt ends with
        if raw_prompt is not None:
            input_ids = self._loaded_tokenizer()(
                raw_prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
            if int(input_ids.shape[-1]) == 0:
                from localm.inference.backends.base import (
                    EMPTY_RAW_PROMPT_MESSAGE, UnsupportedInputError)
                raise UnsupportedInputError(EMPTY_RAW_PROMPT_MESSAGE)
        else:
            template_messages = _template_messages(messages)
            text, prompt, kwargs = self._render(template_messages, thinking)
            opener = reply_opener_of(prompt)
            input_ids = _tokenize_prompt(self._tokenizer, template_messages, text, "cpu",
                                         template_kwargs=kwargs,
                                         prompt=prompt)["input_ids"]
        n_prompt = int(input_ids.shape[-1])
        room = self.cache_tokens - n_prompt
        if room < 1:
            raise ContextCapacityExceededError(
                f"The prompt is {n_prompt} tokens and this model's context holds "
                f"{self.cache_tokens}, which leaves no room for a reply. Shorten the "
                "conversation or raise the context size.")
        max_new = min(_resolve_max_new_tokens(max_tokens, self.cache_tokens, n_prompt), room)
        sampling = {
            "temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k),
            "min_p": float(min_p or 0.0), "repeat_penalty": float(repeat_penalty or 1.0),
            "presence_penalty": float(presence_penalty or 0.0),
            "frequency_penalty": float(frequency_penalty or 0.0),
        }
        if on_status is not None:
            try:
                from localm.inference.protocol import PROCESSING_PROMPT_STATUS
                on_status(PROCESSING_PROMPT_STATUS)
            except Exception:
                logger.debug("exllama worker: on_status raised (ignored)", exc_info=True)
        runtime = self._runtime
        job = runtime.job(input_ids, max_new, sampling, seed, self._stop_ids)
        generator = runtime.generator
        if generator is None:
            raise RuntimeError("Model not loaded - call load() first")
        generator.enqueue(job)
        finished = False
        try:
            while generator.num_remaining_jobs():
                if cancel_event is not None and cancel_event.is_set():
                    break
                for result in generator.iterate():
                    if result.get("stage") != "streaming":
                        continue
                    piece = result.get("text")
                    if piece:
                        yield opener + piece
                        opener = ""
                    if result.get("eos"):
                        finished = True
                        if result.get("eos_reason") == "max_new_tokens":
                            self.last_finish_reason = "length"
        finally:
            if not finished:
                generator.cancel(job)
