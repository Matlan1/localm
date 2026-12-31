# SPDX-License-Identifier: AGPL-3.0-or-later
"""HuggingFace Transformers native worker - supports text-only and multimodal
models. Runs ONLY inside the isolated child process spawned by
``_hf_runner.py`` (see that module's docstring): every native call here
(tokenizer regex, `model.generate()`, a torch forward pass) is
uninterruptible from Python, so the process boundary is what makes a hang or
a native abort containable without taking the server down with it - the same
arrangement as ``backends/llamacpp/_worker.py``'s ``GgufWorker`` and
``embedder.py``'s ``GGUFEmbedder``.

This class does NOT inherit ``BaseBackend``; only the parent-side proxy in
``hf.py`` is handed to a caller expecting that public contract (mirroring
``GgufWorker``, likewise a plain class alongside its ``VramSizingMixin``).

Tested with:
  - Gemma4UnifiedForConditionalGeneration (text + image + audio)
  - AutoModelForCausalLM (text only)
  - Any model with apply_chat_template support

GPU: uses torch.cuda (which maps to ROCm on AMD systems with PyTorch+ROCm).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence

from localm.debuglog import logger


def _invalid_config_errors() -> tuple:
    """The exception types transformers raises for a model configuration whose
    values fail validation: ``ValueError`` and, where huggingface_hub provides
    it, ``StrictDataclassError`` (not a ``ValueError``)."""
    try:
        from huggingface_hub.errors import StrictDataclassError
    except ImportError:
        return (ValueError,)
    return (ValueError, StrictDataclassError)


def _load_text_tokenizer(tr, model_path, trust_remote_code: bool):
    """Load the plain tokenizer of *model_path* with transformers module *tr*.

    Raises ``ModelRefusedError`` when that fails with a ``ValueError`` or a
    ``StrictDataclassError``. The headline says the configuration is not valid
    only when ``AutoConfig`` itself rejects the model's ``config.json``; any
    other such failure (no tokenizer files, an unresolvable tokenizer class, a
    SentencePiece or tiktoken file whose package is missing) is headlined as a
    tokenizer failure. Both carry the original error text."""
    from localm.inference.backends.base import ModelRefusedError
    from localm.inference.backends.llamacpp._runner import shorten_long_digits

    def _flat(err: BaseException) -> str:
        return " ".join(shorten_long_digits(str(err)).split())

    name = Path(model_path).name
    try:
        with _filter_docstring_leak():
            return tr.AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=trust_remote_code)
    except _invalid_config_errors() as tok_err:
        config_err: BaseException | None = None
        if _is_strict_dataclass_error(tok_err):
            config_err = tok_err
        else:
            try:
                tr.AutoConfig.from_pretrained(
                    model_path, trust_remote_code=trust_remote_code)
            except _invalid_config_errors() as e:
                config_err = e
            except Exception as e:
                logger.debug("hf load: config probe after a tokenizer failure raised "
                             "%s: %s", type(e).__name__, e)
        if config_err is not None:
            raise ModelRefusedError(
                f"{name} cannot be loaded: its configuration is not valid. "
                + _flat(config_err)) from tok_err
        raise ModelRefusedError(
            f"{name} cannot be loaded: its tokenizer could not be loaded. "
            + _flat(tok_err)) from tok_err


def _is_strict_dataclass_error(err: BaseException) -> bool:
    """True for huggingface_hub's ``StrictDataclassError`` (a validation failure
    of a strict dataclass such as a model config)."""
    try:
        from huggingface_hub.errors import StrictDataclassError
    except ImportError:
        return False
    return isinstance(err, StrictDataclassError)


# The cards of this load (``discover.torch_cards``) when this process sees only them, in their
# order: a card's position here is its torch number in this process. None otherwise.
_CARDS: Optional[list] = None


def _parse_torch_build(version_py: str) -> Optional[str]:
    """``"hip"`` or ``"cuda"`` from the text of torch's ``version.py``: hip when
    its ``hip`` value is set, cuda when its ``cuda`` value is set; None
    otherwise."""
    import re
    values = {}
    for key in ("hip", "cuda"):
        m = re.search(rf"^{key}\s*(?::[^=\n]*)?=\s*(.+?)\s*$", version_py, re.MULTILINE)
        values[key] = m.group(1) if m else None
    if values["hip"] not in (None, "None"):
        return "hip"
    if values["cuda"] not in (None, "None"):
        return "cuda"
    return None


def _torch_build() -> Optional[str]:
    """``"hip"`` or ``"cuda"``: the build of the torch this process would
    import, read from its ``version.py`` without importing torch; None when
    that file cannot be read or names neither."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("torch")
        locations = list(spec.submodule_search_locations or []) if spec else []
        if not locations:
            return None
        return _parse_torch_build((Path(locations[0]) / "version.py").read_text(
            encoding="utf-8", errors="replace"))
    except Exception as e:
        logger.debug("hf worker: torch build not read (%s: %s)", type(e).__name__, e)
        return None


def _show_cards(cards: Optional[list], env: Optional[dict]) -> None:
    """Make this process see only *cards* (``discover.torch_cards``) through *env*, numbered from 0 in
    their order. Raises RuntimeError when torch is imported already. Does nothing without *env*."""
    global _CARDS
    if not cards or not env:
        return
    from localm import card_use
    card_use.enter(env)
    _CARDS = list(cards)


# Quantizers of transformers that take a tenth off every max_memory they are given (adjust_max_memory).
_SHRINKING_QUANTIZERS = frozenset({"bitsandbytes", "quanto", "torchao", "bitnet"})
_LAYER = re.compile(r"^(?:[^.]+\.)*?\d+(?=\.)")


def _quantizer(model_path: str) -> Optional[str]:
    """The quantization method of *model_path*'s ``config.json``, ``"bitsandbytes"`` for a configuration
    that names none, None for a model that is not quantized."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        settings = config.get("quantization_config")
    except (OSError, ValueError, AttributeError, RecursionError):
        return None
    if not isinstance(settings, dict):
        return None
    return str(settings.get("quant_method") or "bitsandbytes").strip().lower()


def _weight_sizes(model_path: str, native_fp8: bool = False) -> tuple[int, int, int]:
    """``(all, the largest piece, the largest layer)`` of the bytes the weights of *model_path* take on a GPU,
    a piece being one layer or a tensor outside the layers. Floating-point tensors count as bfloat16, those of an FP8
    checkpoint that stays FP8 (*native_fp8*) and of any other quantized one as they are stored.
    ``(0, 0, 0)`` when they cannot be sized."""
    import math
    from localm.inference.backends import _hf_fp8
    method = _quantizer(model_path)
    stored = native_fp8 or method not in (None, _hf_fp8.FP8_QUANT_METHOD, "compressed-tensors")
    pieces: dict = {}
    layers: set = set()
    try:
        for path in _hf_fp8.weight_files(model_path):
            for name, info in _hf_fp8._safetensors_header(path).items():
                if name == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                size = end - begin if stored else math.prod(info["shape"]) * _hf_fp8._INT_ITEMSIZE.get(
                    str(info["dtype"]), _hf_fp8.BF16_BYTES)
                layer = _LAYER.match(name)
                key = layer.group() if layer else name
                pieces[key] = pieces.get(key, 0) + size
                if layer:
                    layers.add(key)
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as e:
        logger.debug("hf load: the weights of %s could not be sized: %s", model_path, e)
        return 0, 0, 0
    total, largest = sum(pieces.values()), max(pieces.values(), default=0)
    one = max((pieces[key] for key in layers), default=0)
    if method == "compressed-tensors":
        whole = _hf_fp8.compressed_expanded_bytes(model_path, _hf_fp8.BF16_BYTES) or 0
        return (whole, largest * whole // total, one * whole // total) if total else (whole, 0, 0)
    return total, largest, one


def _require_torch():
    try:
        import torch
        return torch
    except ImportError:
        # logger.error, not console.print: this runs inside the isolated
        # child process (see the module docstring), whose stdout is not the
        # server's own console. The raise below carries this message back to
        # the parent as the RPC error envelope.
        logger.error("torch not installed. 'python -m localm.hwdetect torch-args <backend>' "
                     "prints the install arguments for this GPU (docs/gpu-setup.md)")
        raise


def _trust_remote_code_enabled() -> bool:
    """Whether transformers may import and execute a model directory's own .py.

    Config-driven and DEFAULT OFF (config key ``hf_trust_remote_code``,
    owner-only to set). When on, loading a model directory executes whatever
    Python that directory ships, via its ``auto_map``.

    A second copy of this function lives in the PARENT proxy (``hf.py``), used
    by ``_check_custom_code_allowed`` there: the REFUSAL decision runs in the
    parent, before a child is ever spawned, while this class needs the same
    boolean for the ``trust_remote_code=`` kwarg every ``from_pretrained`` call
    below takes. Two independent copies, not one cross-import.
    """
    try:
        from localm.config import load_config
        return bool(load_config().get("hf_trust_remote_code", False))
    except Exception as e:
        # Fail CLOSED: an unreadable config is never read as permission to
        # execute a model's bundled code. Logged rather than silent.
        logger.debug("hf: could not read hf_trust_remote_code, assuming off: %s", e)
        return False


def _silence_upstream_docstring_leak(tr) -> None:
    # Wrap transformers.utils.auto_docstring to intercept stdout print() leaks, including those from the decorator the parameterized form returns. See test_silence_upstream_docstring_leak_intercepts_print.
    try:
        orig = getattr(getattr(tr, "utils", None), "auto_docstring", None)
        if orig is None or getattr(orig, "_silent_wrapped", False):
            return

        def _call_silenced(fn, *args, **kwargs):
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                return fn(*args, **kwargs)
            finally:
                sys.stdout = old_stdout

        def _silent_auto_docstring(*args, **kwargs):
            result = _call_silenced(orig, *args, **kwargs)
            if args or not callable(result):
                return result

            def _silent_decorator(*dargs, **dkwargs):
                return _call_silenced(result, *dargs, **dkwargs)

            return _silent_decorator

        _silent_auto_docstring._silent_wrapped = True
        tr.utils.auto_docstring = _silent_auto_docstring
    except Exception:
        pass


class _DocstringLeakFilter:
    # Filter out upstream transformers @auto_docstring print() leak lines. See test_filter_docstring_leak_drops_upstream_errors.

    def __init__(self, target):
        self._target = target

    def write(self, s: str) -> int:
        if "is part of" in s and "but not documented" in s:
            return len(s)
        return self._target.write(s)

    def flush(self) -> None:
        self._target.flush()

    def fileno(self):
        return getattr(self._target, "fileno", lambda: 1)()

    def isatty(self) -> bool:
        return bool(getattr(self._target, "isatty", lambda: False)())

    def __getattr__(self, name: str):
        if name == "_target":
            raise AttributeError(name)
        return getattr(self._target, name)


@contextlib.contextmanager
def _filter_docstring_leak():
    # Temporarily filter stdout writes matching the @auto_docstring lint error. See test_filter_docstring_leak_drops_upstream_errors.
    old = sys.stdout
    sys.stdout = _DocstringLeakFilter(old)
    try:
        yield
    finally:
        sys.stdout = old


class _OffloadBufferAdvisoryFilter(logging.Filter):
    # Drops the accelerate advisory that asks for offload_buffers=True.

    def filter(self, record: logging.LogRecord) -> bool:
        return "offload_buffers=True" not in record.getMessage()


@contextlib.contextmanager
def _suppress_offload_buffer_advisory():
    # Drops the transformers advisory that recommends offload_buffers=True for the duration of the block. See test_infer_auto_device_map_advisory_is_suppressed_during_load.
    lg = logging.getLogger("transformers.integrations.accelerate")
    flt = _OffloadBufferAdvisoryFilter()
    lg.addFilter(flt)
    try:
        yield
    finally:
        lg.removeFilter(flt)


def _build_load_kwargs(tr, device_map_kwargs: dict, dtype, trust_remote_code: bool) -> dict:
    """Build kwargs for from_pretrained: ``dtype`` on transformers >= 4.56.0,
    ``torch_dtype`` below it, plus ``offload_buffers=True`` and
    ``use_kernels=False`` (transformers 5.25 and newer replace layers by
    kernels from the Hub without it)."""
    kwargs = {
        **device_map_kwargs,
        "trust_remote_code": trust_remote_code,
        "offload_buffers": True,
        "use_kernels": False,
    }
    try:
        from packaging.version import Version
        use_dtype = Version(tr.__version__) >= Version("4.56.0")
    except Exception:
        use_dtype = hasattr(tr, "__version__") and int(tr.__version__.split(".")[0]) >= 5
    if use_dtype:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    return kwargs


def _plan_fp8(model_path: str, torch, device: str, device_map_kwargs: dict):
    """The FP8 load plan for *model_path* (``_hf_fp8.plan_load``), or None for
    a model that is not an FP8 checkpoint. A native plan reopens the Hub
    kernel gate, and puts huggingface_hub offline when the network policy
    refuses the Hub. Call before transformers is imported."""
    from localm.inference.backends import _hf_fp8, _hf_hub_gate
    plan = _hf_fp8.plan_load(model_path, torch, device, device_map_kwargs,
                             hub_fetch_refusal=_hf_hub_gate.hub_fetch_refusal)
    if plan is not None and plan.native:
        _hf_hub_gate.open_hub_kernels()
        if plan.offline:
            _hf_hub_gate.set_hub_offline()
    if plan is not None:
        logger.debug("hf load: fp8 plan native=%s offline=%s reason=%s",
                     plan.native, plan.offline, plan.reason)
    return plan


FP8_KERNEL_REPO = "kernels-community/finegrained-fp8"

# The kernel version transformers requests, and the commit of FP8_KERNEL_REPO
# that version points at. The kernel is fetched at that commit; a transformers
# that requests another version gets no native FP8 kernel until this is moved.
FP8_KERNEL_VERSION = 4
FP8_KERNEL_REVISION = "74154fb9fd5fd4ca01708e2748f4c055f728957a"


def _fp8_kernel_cached() -> bool:
    """Whether the pinned commit of the kernel is in the Hub cache."""
    try:
        from huggingface_hub import constants
        name = "kernels--" + FP8_KERNEL_REPO.replace("/", "--")
        return (Path(constants.HF_HUB_CACHE) / name / "snapshots" / FP8_KERNEL_REVISION).is_dir()
    except Exception as e:
        logger.debug("hf load: could not look for the cached finegrained-fp8 kernel: %s", e)
        return False


def _set_fp8_kernel_request(pinned: bool) -> Optional[str]:
    """Make transformers request the finegrained-fp8 kernel at the pinned commit
    (*pinned*) or as the kernel version that commit belongs to. None when the
    request was set, else why it was not (transformers requests something else)."""
    try:
        from transformers.integrations.hub_kernels import _HUB_KERNEL_MAPPING
        requests: dict[str, Any] = _HUB_KERNEL_MAPPING  # type: ignore[assignment]
        entry = requests["finegrained-fp8"]
        if (entry.get("repo_id") != FP8_KERNEL_REPO
                or entry.get("version", FP8_KERNEL_VERSION) != FP8_KERNEL_VERSION):
            return (f"transformers requests {entry!r}, not version {FP8_KERNEL_VERSION} of "
                    f"{FP8_KERNEL_REPO}, which is the one localm pins")
        requests["finegrained-fp8"] = (
            {"repo_id": FP8_KERNEL_REPO, "revision": FP8_KERNEL_REVISION} if pinned
            else {"repo_id": FP8_KERNEL_REPO, "version": FP8_KERNEL_VERSION})
    except Exception as e:
        return f"transformers does not expose the finegrained-fp8 kernel request ({type(e).__name__}: {e})"
    return None


def _try_fp8_kernel() -> Optional[str]:
    """Load the finegrained-fp8 kernel through transformers. None on success,
    else "ExcType: message"."""
    try:
        from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel
        load_finegrained_fp8_kernel()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def _load_fp8_kernel(model_path: str, plan):
    """Load the finegrained-fp8 Hub kernel for a native *plan*, at the commit
    ``FP8_KERNEL_REVISION``.

    An offline plan whose Hub cache lacks that commit loads the cached kernel
    version instead, as does an online plan whose fetch fails and whose cache
    lacks it (the plan becomes ``offline``). After an online load, records the
    kernel version's commit in the Hub cache
    (``_hf_hub_gate.record_kernel_version_ref``) so a later offline load finds
    it. Returns *plan*, or a bf16-expansion plan naming the error when the
    kernel cannot load or transformers requests another kernel version."""
    from localm.inference.backends import _hf_fp8, _hf_hub_gate
    unpinnable = _set_fp8_kernel_request(pinned=not plan.offline or _fp8_kernel_cached())
    if unpinnable is not None:
        logger.warning("hf load: the finegrained-fp8 kernel is not loaded (%s); expanding "
                       "the FP8 weights to bf16", unpinnable)
        return _hf_fp8.expanded_plan(
            model_path, f"the finegrained-fp8 kernel could not be pinned ({unpinnable})")
    error = _try_fp8_kernel()
    if error is not None and not plan.offline:
        logger.debug("hf load: finegrained-fp8 fetch failed (%s); trying the local cache",
                     error)
        _hf_hub_gate.set_hub_offline()
        unpinned = not _fp8_kernel_cached()
        if unpinned:
            _set_fp8_kernel_request(pinned=False)
        if _try_fp8_kernel() is None:
            plan.offline = True
            error = None
            if unpinned:
                logger.warning("hf load: loaded the cached finegrained-fp8 kernel version %s, "
                               "which is not the pinned commit", FP8_KERNEL_VERSION)
    if error is not None:
        logger.warning("hf load: the finegrained-fp8 kernel could not be loaded "
                       "(%s); expanding the FP8 weights to bf16", error)
        return _hf_fp8.expanded_plan(
            model_path, f"the finegrained-fp8 kernel could not be loaded ({error})")
    if not plan.offline:
        try:
            _hf_hub_gate.record_kernel_version_ref(FP8_KERNEL_REPO, FP8_KERNEL_VERSION,
                                                   FP8_KERNEL_REVISION)
        except Exception as e:
            logger.debug("hf load: could not record the finegrained-fp8 kernel "
                         "version for offline use: %s", e)
    return plan


def _open_gate_for_quant_method(model_path: str) -> Optional[tuple]:
    """For a checkpoint whose quantization method needs a Hub kernel
    (``_hf_hub_gate.HUB_KERNEL_QUANT_METHODS``), reopen the Hub kernel gate when
    the network policy allows the Hub, else keep it closed. Returns
    ``(method, refusal)`` when the gate stays closed for such a checkpoint,
    else None. Call before transformers is imported."""
    from localm.inference.backends import _hf_fp8, _hf_hub_gate
    method = _hf_fp8.quant_method(model_path)
    if method not in _hf_hub_gate.HUB_KERNEL_QUANT_METHODS:
        return None
    refusal = _hf_hub_gate.hub_fetch_refusal()
    if refusal is None:
        _hf_hub_gate.open_hub_kernels()
        logger.debug("hf load: %s checkpoint, Hub kernels allowed", method)
        return None
    logger.debug("hf load: %s checkpoint, Hub kernels stay blocked (%s)", method, refusal)
    return method, refusal


_OFFSET_POSITION_MODELS = frozenset(
    {"roberta", "xlm-roberta", "xlm-roberta-xl", "camembert", "longformer", "xmod"})
_RERANK_CHARS_PER_TOKEN = 32
_RERANK_WINDOW_CEILING = 2048

_QWEN3_RERANK_ARCHITECTURE = "Qwen3ForSequenceClassification"
_QWEN3_RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based "
    "on the Query and the Instruct provided. Note that the answer can only be "
    '"yes" or "no".<|im_end|>\n<|im_start|>user\n')
_QWEN3_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_QWEN3_RERANK_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query")


def qwen3_rerank_head(query: str) -> str:
    """The text of a Qwen3 sequence-classification reranker prompt up to the
    document: system prefix, instruction and query. The prompt is this, the
    document, then ``_QWEN3_RERANK_SUFFIX``."""
    return (f"{_QWEN3_RERANK_PREFIX}<Instruct>: {_QWEN3_RERANK_INSTRUCTION}\n"
            f"<Query>: {query}\n<Document>: ")


def _head_label_names(model) -> list[str]:
    """The names of the sequence-classification head's outputs, in output order,
    when it has more than one; [] for a single-score head or when the model
    declares none."""
    config = getattr(model, "config", None)
    id2label = getattr(config, "id2label", None)
    count = getattr(config, "num_labels", 0)
    if not isinstance(id2label, dict) or not isinstance(count, int) or count < 2:
        return []
    return [str(id2label.get(i, id2label.get(str(i), ""))) for i in range(count)]


def _is_compressed_tensors(model_path: str) -> bool:
    """Whether the checkpoint's config.json declares ``quant_method`` as
    ``compressed-tensors``."""
    from localm.inference.backends._hf_fp8 import quant_method
    return quant_method(model_path) == "compressed-tensors"


def _define_missing_distributed_work(torch) -> None:
    """Define an empty ``distributed.Work`` class on a torch built without
    ``torch.distributed``; the compressed-tensors package names it when it is
    imported. No effect when distributed is available or ``Work`` exists. See
    test_compressed_tensors_loads_without_torch_distributed."""
    dist = getattr(torch, "distributed", None)
    if dist is None or dist.is_available() or hasattr(dist, "Work"):
        return
    dist.Work = type("Work", (), {})


def _cast_floating_weights(model, dtype) -> None:
    """Cast *model* to *dtype* when any floating-point parameter has another
    dtype. See test_an_nvfp4_checkpoint_runs_at_the_cpu_load_dtype."""
    if any(p.is_floating_point() and p.dtype != dtype for p in model.parameters()):
        model.to(dtype)


def _hub_kernel_blocked_message(model_path: str, blocked: tuple) -> str:
    from localm.inference.backends._hf_fp8 import one_line
    method, refusal = blocked
    return (f"'{Path(model_path).name}' uses {method} quantization, which needs a "
            "kernel downloaded from the Hugging Face Hub, and the network policy does "
            f"not allow the download: {one_line(refusal)}")


def _param_dtype_label(model) -> str:
    """"<dtype> (about N bytes per parameter)" for the model's first
    floating-point parameter, or "full precision" when it cannot be read."""
    try:
        dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
        return (f"{str(dtype).removeprefix('torch.')} "
                f"(about {int(dtype.itemsize)} bytes per parameter)")
    except Exception as e:
        logger.debug("hf load: could not read the parameter dtype: %s", e)
        return "full precision"


def _dequantized_note(model, method: Optional[str], blocked: Optional[tuple]) -> Optional[str]:
    """A load-output line when transformers expanded a *method*-quantized
    checkpoint (one of ``_hf_hub_gate.HUB_KERNEL_QUANT_METHODS``) to full
    precision, which it reports with ``model.is_quantized`` False after load;
    else None."""
    from localm.inference.backends import _hf_hub_gate
    if method not in _hf_hub_gate.HUB_KERNEL_QUANT_METHODS:
        return None
    if getattr(model, "is_quantized", None) is not False:
        return None
    note = f"{method.upper()} weights expanded to {_param_dtype_label(model)}"
    if blocked is not None:
        from localm.inference.backends._hf_fp8 import one_line
        note += f"; the Hub kernel it needs is blocked: {one_line(blocked[1])}"
    return note


def _refuse_fp8_too_big(model_path: str, plan, torch, device: str,
                        device_map_kwargs: dict) -> None:
    """Raise RuntimeError when the bf16-expanded weights of *plan* exceed the
    memory the load can use (``_hf_fp8.memory_budget``). Returns when either
    figure cannot be read."""
    from localm.inference.backends import _hf_fp8
    if not plan.expanded_bytes:
        return
    budget = _hf_fp8.memory_budget(torch, device, device_map_kwargs)
    logger.debug("hf load: fp8 expanded=%s budget=%s", plan.expanded_bytes, budget)
    if budget is not None and plan.expanded_bytes > budget:
        raise RuntimeError(_hf_fp8.too_big_message(model_path, plan, budget))


def _refuse_compressed_too_big(model_path: str, torch, dtype, device: str,
                               device_map_kwargs: dict) -> None:
    """Raise RuntimeError when the weights of the compressed-tensors checkpoint
    at *model_path*, expanded to *dtype*, exceed the memory the load can use
    (``_hf_fp8.memory_budget``). Returns when either figure cannot be read."""
    from localm.inference.backends import _hf_fp8
    value_bytes = int(torch.empty((), dtype=dtype).element_size())
    needed = _hf_fp8.compressed_expanded_bytes(model_path, value_bytes)
    if not needed:
        return
    budget = _hf_fp8.memory_budget(torch, device, device_map_kwargs)
    logger.debug("hf load: compressed-tensors expanded=%s budget=%s", needed, budget)
    if budget is not None and needed > budget:
        label = f"{str(dtype).removeprefix('torch.')} (about {value_bytes} bytes per parameter)"
        raise RuntimeError(_hf_fp8.compressed_too_big_message(model_path, needed, budget, label))


def _require_transformers():
    try:
        import transformers
        _silence_upstream_docstring_leak(transformers)
        from localm.inference.backends.awq import register_native_awq_quantizer
        register_native_awq_quantizer()
        return transformers
    except ImportError:
        # logger.error, not console.print - see _require_torch's identical note.
        logger.error("transformers not installed. Install it with the PyTorch stack for this "
                     "GPU: see docs/gpu-setup.md")
        raise


def _cuda_device_map(torch, config: Optional[dict] = None, model_path: Optional[str] = None,
                     fp8_expanded: bool = False) -> dict:
    """Build the ``device_map`` (+ optional ``max_memory``) load kwargs for a
    CUDA load, honouring ``gpu_split_indices`` / ``main_gpu_index`` the same
    way the GGUF backend's native params do (see
    ``discover.apply_gpu_split`` / ``discover.apply_main_gpu``):

    - 2+ valid ``gpu_split_indices`` -> ``"auto"`` sharded ONLY across those
      devices. Any GPU id absent from ``max_memory`` is excluded from
      accelerate's auto-shard.
    - a 1-entry ``gpu_split_indices`` naming a detected device
      (``discover.single_gpu_index``), else a valid ``main_gpu_index`` ->
      ``"auto"`` confined to that ONE device by the same technique (its id is
      the only GPU in ``max_memory``).
    - when the worker sees only the chosen GPUs (``_show_cards``), positions 0..N-1
      stand for them in their order.
    - neither configured -> ``"auto"`` across every visible discrete device,
      each given a budget (plain ``"auto"`` when fewer than two devices can be
      read).

    With *model_path* the devices of a multi-device placement are filled one after another
    (``"sequential"``), each up to its share: ``gpu_split_ratios``, without them what it has free
    (``card_use.divide``). ``"auto"`` with the free memory of each stays where the weights cannot be
    sized or the shares cannot hold them, and for a quantized checkpoint without ``gpu_split_ratios``.
    *fp8_expanded*: the weights of an FP8 checkpoint count as bf16 even where it could stay FP8.

    A device in a multi-device placement keeps ``vram_overhead_mb`` free (the
    per-device reserve the GGUF backend charges, for the KV cache and the
    activations of generation); a one-device placement keeps 0.5 GB.

    Every ``max_memory`` built here also carries a ``"cpu"`` budget: passing a
    max_memory at all suppresses the one accelerate would otherwise build for
    itself (``accelerate.utils.get_max_memory()`` populates a "cpu" entry from
    ``psutil.virtual_memory().available`` ONLY when the caller passes no dict).
    Without it, weights that do not fit the chosen GPU(s) are mapped to "disk",
    which needs an ``offload_folder`` and errors without one. With it, the
    overflow spills to CPU exactly as plain "auto" does.
    """
    from localm.config import load_config
    from localm.discover import (resolve_gpu_split, resolve_main_gpu_index,
                                 single_gpu_index)
    from localm.inference.backends import _hf_fp8
    cfg = config if config is not None else load_config()

    headroom = int(0.5e9)   # kept free on the one device of a one-device placement
    from localm.vram import VRAM_OVERHEAD_BYTES
    split_headroom = VRAM_OVERHEAD_BYTES
    raw_overhead = cfg.get("vram_overhead_mb")
    if isinstance(raw_overhead, (int, str)) and not isinstance(raw_overhead, bool):
        try:
            split_headroom = int(raw_overhead) * 1024 ** 2
        except ValueError:
            logger.warning("vram_overhead_mb is not a number (%r); each GPU keeps "
                           "the default %.1f GB free", raw_overhead,
                           VRAM_OVERHEAD_BYTES / 1024 ** 3)

    def _free_minus_headroom(idx: int, keep: int = headroom,
                             setting: str = "gpu_split_indices") -> Optional[int]:
        try:
            free, _total = torch.cuda.mem_get_info(idx)
        except Exception as e:
            logger.warning("%s: free VRAM of device %s could not be read (%s: %s); "
                           "it is left out of the split", setting, idx,
                           type(e).__name__, e)
            return None
        return max(0, int(free) - keep)

    def _cpu_budget() -> int:
        """Mirrors accelerate's own default for the "cpu" entry."""
        import psutil
        return int(psutil.virtual_memory().available)

    def _divided(budgets: dict, shares: dict) -> dict:
        """The placement over the devices of *budgets* (bytes each has to give)."""
        order = list(budgets)
        typed = [shares.get(i) for i in order]
        given: Optional[list] = [s for s in typed if s] if all(typed) else None
        caps, need = None, 0
        method = _quantizer(model_path) if model_path else None
        if model_path and (method is None or given):
            native = (not fp8_expanded and method == _hf_fp8.FP8_QUANT_METHOD
                      and _hf_fp8.native_blocker(torch, "cuda", order) is None
                      and _hf_fp8.triton_blocker() is None)
            need, largest, layer = _weight_sizes(model_path, native)
            kept = 0.9 if method in _SHRINKING_QUANTIZERS else 1.0
            from localm.card_use import divide
            caps = divide(need, [int(budgets[i] * kept) for i in order], given, 2 * largest, layer)
            caps = caps and [int(cap / kept) for cap in caps]
        if caps is None and given:
            logger.warning("gpu_split_ratios are not applied to this model: %s", "a GPU has not the room "
                           "for its part" if need else "its weights could not be sized")
        return {"device_map": "auto" if caps is None else "sequential",
                "max_memory": {**(budgets if caps is None else dict(zip(order, caps, strict=True))),
                               "cpu": _cpu_budget()}}

    if _CARDS:
        pairs = [(i, c.get("share")) for i, c in enumerate(_CARDS)] if len(_CARDS) > 1 else []
    else:
        pairs = resolve_gpu_split(cfg.get("gpu_split_indices"), cfg.get("gpu_split_ratios"))
    typed_shares = dict(pairs) if _CARDS or cfg.get("gpu_split_ratios") else {}
    if len(pairs) >= 2:
        max_memory: dict = {}
        for idx, _ratio in pairs:
            budget = _free_minus_headroom(idx, split_headroom)
            if budget is None:
                continue   # one device failing to report never blocks the rest
            max_memory[idx] = budget
        if len(max_memory) >= 2:
            return _divided(max_memory, typed_shares)
        logger.warning(
            "gpu_split_indices is configured but free VRAM could not be read "
            "for enough devices (only %s usable); falling back to the "
            "default device_map", sorted(max_memory))

    if _CARDS and len(_CARDS) > 1:
        return {"device_map": "auto"}      # over the chosen GPUs, the only ones here
    single = 0 if _CARDS else single_gpu_index(cfg.get("gpu_split_indices"))
    if single is not None or cfg.get("main_gpu_index") is not None:
        idx = (single if single is not None
               else resolve_main_gpu_index(cfg.get("main_gpu_index")))
        setting = "gpu_split_indices" if single is not None else "main_gpu_index"
        budget = _free_minus_headroom(idx)
        if budget is None:
            # No readable free VRAM means no budget to build, so there is no way
            # to express "this device, with CPU overflow". The explicit selection
            # is honoured by pinning, and reported: this is the one path with no
            # CPU fallback, so an oversized model here still OOMs.
            logger.warning(
                "%s names device %s but its free VRAM could not be read; pinning "
                "the whole model to that device. A model larger than its free "
                "VRAM will fail to load rather than offloading to CPU.",
                setting, idx)
            return {"device_map": {"": idx}}
        return {"device_map": "auto",
                "max_memory": {idx: budget, "cpu": _cpu_budget()}}

    try:
        count = int(torch.cuda.device_count())
    except Exception as e:
        logger.debug("device_map: the CUDA device count could not be read (%s)",
                     type(e).__name__)
        count = 0
    if count >= 2:
        from localm._torch_gpu_probe import integrated_flag
        max_memory = {}
        for idx in range(count):
            if integrated_flag(torch, idx) is True:
                continue
            budget = _free_minus_headroom(idx, split_headroom, "device_map")
            if budget is not None:
                max_memory[idx] = budget
        if len(max_memory) >= 2:
            return _divided(max_memory, {})
    return {"device_map": "auto"}


def _refuse_missing_weights(info: dict) -> None:
    """Raise RuntimeError when transformers' own class found weights absent from the
    checkpoint, which it would otherwise run on random values."""
    missing = sorted(info.get("missing_keys") or [])
    if missing:
        raise RuntimeError(f"transformers' own class for this model does not match its weights: {len(missing)} "
                           f"weights are missing, such as {missing[0]}")


@contextlib.contextmanager
def _quiet_load_report(quiet: bool):
    """With *quiet*, hold back transformers' load report for the block: it lists every
    weight the on-demand experts leave to be read later as unexpected."""
    if not quiet:
        yield
        return
    from transformers.utils import logging as tr_logging
    level = tr_logging.get_verbosity()
    tr_logging.set_verbosity_error()
    try:
        yield
    finally:
        tr_logging.set_verbosity(level)


def _on_demand_experts_device(torch, model_path: str, device: str, device_map_kwargs: dict):
    """The device (a GPU index, or "cpu") for a load whose experts are read on demand, or None
    for a load placed the usual way. Only a load on the CPU or on one GPU qualifies, for a
    model :func:`_hf_on_demand_experts.worth_using` accepts."""
    from localm.inference.backends import _hf_on_demand_experts
    if device == "cpu":
        import psutil
        return "cpu" if _hf_on_demand_experts.worth_using(model_path, int(psutil.virtual_memory().available)) else None
    if device != "cuda":
        return None
    budget = device_map_kwargs.get("max_memory")
    pinned = device_map_kwargs.get("device_map")
    if isinstance(pinned, dict) and isinstance(pinned.get(""), int):
        gpus = [pinned[""]]
    else:
        gpus = sorted(i for i in budget if isinstance(i, int)) if isinstance(budget, dict) else [0]
    if len(gpus) != 1:
        return None
    try:
        free = int(torch.cuda.mem_get_info(gpus[0])[0])
    except Exception as e:
        logger.debug("hf load: could not read free video memory: %s", e)
        return None
    return gpus[0] if _hf_on_demand_experts.worth_using(model_path, free) else None


def _safetensors_bytes(model_path: str) -> int:
    """Total size of the ``.safetensors`` files directly in *model_path*; 0 when there are
    none or the folder cannot be read."""
    try:
        return sum(f.stat().st_size for f in Path(model_path).glob("*.safetensors"))
    except OSError:
        return 0


def _cpu_device_map(model_path: str) -> tuple[dict, bool]:
    """``(device_map kwargs, keep the checkpoint's dtype)`` for a CPU load. The whole model
    goes to system RAM unless its ``.safetensors`` files, at the float32 a CPU load uses,
    need more than 90% of the available RAM; then placement is automatic with 80% of it as
    the budget, the rest stays on disk in the model's own files, and the load keeps the
    checkpoint's dtype so those files are read as they are."""
    import psutil
    available = int(psutil.virtual_memory().available)
    if _safetensors_bytes(model_path) * 2 <= available * 0.9:
        return {"device_map": "cpu"}, False
    return {"device_map": "auto", "max_memory": {"cpu": int(available * 0.8)}}, True


_DEVICE_TYPES = ("cuda", "xpu", "mps", "cpu")
_DEVICE_ALIASES = {"metal": "mps"}


def _device_choice(override: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    """``(device type, device index)`` an explicit device names: ``cuda``, ``cuda:N``,
    ``xpu``, ``xpu:N``, ``mps`` (also spelled ``metal``) or ``cpu``. ``(None, None)``
    for no device or ``auto``. Raises ModelRefusedError naming the accepted values for
    any other text."""
    from .base import ModelRefusedError
    text = (override or "").strip().lower()
    if text in ("", "auto"):
        return None, None
    kind, sep, index = text.partition(":")
    kind = _DEVICE_ALIASES.get(kind, kind)
    if kind not in _DEVICE_TYPES or (sep and not index.isdigit()) or (sep and kind in ("mps", "cpu")):
        raise ModelRefusedError(f"unknown device {override!r}: use auto, cpu, cuda, cuda:N, xpu, xpu:N or mps")
    return kind, (int(index) if sep else None)


def _mps_backend(torch):
    """``torch.backends.mps``, or None on a PyTorch that has none."""
    return getattr(getattr(torch, "backends", None), "mps", None)


def _mps_unavailable_reason(torch) -> Optional[str]:
    """None when PyTorch can run on the Apple GPU (MPS), else why it cannot."""
    mps = _mps_backend(torch)
    if mps is None or not mps.is_built():
        return "this PyTorch build has no Apple GPU (MPS) support"
    if not mps.is_available():
        return "PyTorch reports the Apple GPU (MPS) as not available on this machine"
    return None


def _auto_device(torch, override: Optional[str] = None) -> str:
    """Pick the HF inference device type: the type an explicit *override* names (see
    :func:`_device_choice`), else the best available GPU, else CPU. CUDA (which also
    covers AMD ROCm via PyTorch) is preferred, then Intel XPU (torch.xpu), then the
    Apple GPU (MPS). torch.xpu is absent on older PyTorch, hence the getattr guard.
    Pure + torch-injected so it is testable without a GPU."""
    kind, _index = _device_choice(override)
    if kind:
        return kind
    if torch.cuda.is_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    if _mps_unavailable_reason(torch) is None:
        return "mps"
    return "cpu"


def _resolve_device(torch, override: Optional[str]) -> tuple[str, Optional[int], list]:
    """``(device type, device index, load notes)`` of a load asked for *override*.
    A load on the Apple GPU sets ``PYTORCH_ENABLE_MPS_FALLBACK=1`` unless the
    environment already sets it, so an operation MPS lacks runs on the CPU; an
    explicit ``mps`` that PyTorch cannot use raises ModelRefusedError with the reason.
    An automatic pick that lands on the CPU of an Apple Silicon Mac logs a WARNING
    and returns a note naming why the Apple GPU is not used."""
    from localm import hwdetect
    chosen, index = _device_choice(override)
    device = _auto_device(torch, override)
    notes: list = []
    if device == "mps":
        reason = _mps_unavailable_reason(torch)
        if reason:
            from .base import ModelRefusedError
            raise ModelRefusedError(f"cannot load on the Apple GPU (mps): {reason}")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        logger.debug("hf load: PYTORCH_ENABLE_MPS_FALLBACK=%s", os.environ["PYTORCH_ENABLE_MPS_FALLBACK"])
    elif device == "cpu" and chosen is None and hwdetect.on_apple_silicon():
        reason = _mps_unavailable_reason(torch)
        if reason:
            logger.warning("hf load: the Apple GPU is not used (%s); the model runs on the CPU", reason)
            notes.append(f"the Apple GPU is not used ({reason}); the model runs on the CPU")
    return device, index, notes


def _placement(torch, model_path: str, device: str, index: Optional[int]) -> tuple[dict, bool]:
    """``(device_map kwargs, keep the checkpoint's dtype)`` of a load on *device*:
    an explicit CUDA index pins the whole model to that GPU; CUDA otherwise follows
    :func:`_cuda_device_map`, the CPU :func:`_cpu_device_map`; the Apple GPU loads
    straight onto ``mps``; XPU loads on the CPU and is moved after the load."""
    if device == "cuda" and index is not None:
        return {"device_map": {"": index}}, False
    if device == "cuda":
        return _cuda_device_map(torch, model_path=model_path), False
    if device == "cpu":
        return _cpu_device_map(model_path)
    if device == "mps":
        return {"device_map": "mps"}, False
    return {"device_map": "cpu"}, False


def _mps_runs_bfloat16(torch) -> bool:
    """Whether MPS runs bfloat16: on macOS 14 or newer, the test transformers and
    accelerate apply (``torch.backends.mps.is_macos_or_newer(14, 0)``). False when
    the PyTorch build cannot say."""
    check = getattr(_mps_backend(torch), "is_macos_or_newer", None)
    if check is None:
        logger.debug("hf load: this PyTorch cannot report the macOS version; using float16 on MPS")
        return False
    try:
        return bool(check(14, 0))
    except Exception as e:
        logger.debug("hf load: the macOS version check failed (%s); using float16 on MPS", e)
        return False


def _load_dtype(torch, device: str):
    """The weight dtype of a load on *device*: bfloat16 on CUDA and XPU; on MPS
    bfloat16 where it runs it, else float16; float32 on the CPU."""
    if device in ("cuda", "xpu"):
        return torch.bfloat16
    if device == "mps":
        return torch.bfloat16 if _mps_runs_bfloat16(torch) else torch.float16
    return torch.float32


def _bitmask_backend(device_type: str) -> Literal["torch_native", "cpu"]:
    """The ``xgrammar.apply_token_bitmask_inplace`` backend for logits on
    *device_type*: ``"torch_native"`` (plain torch tensor ops on the GPU) for
    ``"cuda"`` logits, which covers AMD ROCm, and ``"cpu"`` (xgrammar's bundled
    native kernel) for everything else: CPU logits in place, any other device's
    logits on a CPU copy made by ``_XgrammarProcessor``. Neither compiles code at run time, so masking needs no C compiler,
    Triton build or CUDA toolkit on the host. See
    test_bitmask_backend_never_needs_a_compiler."""
    return "torch_native" if device_type == "cuda" else "cpu"


class _XgrammarProcessor:
    """Duck-typed transformers LogitsProcessor that masks every token *compiled*
    (an ``xgrammar.CompiledGrammar``) does not allow at the current parse position.

    Same token protocol as ``xgrammar.contrib.hf.LogitsProcessor``: the first call
    only fills the mask, every later call first feeds the previously sampled token
    to each row's matcher. The mask is applied through ``_bitmask_backend``: in
    place for CPU and ``"cuda"`` logits, on a CPU copy moved back to the device for
    any other device. Raises RuntimeError when the batch size changes between
    calls or a sampled token is rejected by the grammar. Single use: build a fresh
    one per generate() call.
    """

    def __init__(self, compiled):
        self.compiled = compiled
        self._matchers: Optional[list] = None
        self._bitmask: Any = None
        self._prefilled = False

    def __call__(self, input_ids, scores):
        import xgrammar as xgr
        batch = input_ids.shape[0]
        if self._matchers is None:
            self._matchers = [xgr.GrammarMatcher(self.compiled) for _ in range(batch)]
            self._bitmask = xgr.allocate_token_bitmask(
                batch, self.compiled.tokenizer_info.vocab_size)
        elif batch != len(self._matchers):
            raise RuntimeError(f"batch size changed from {len(self._matchers)} to {batch} "
                               "during grammar-constrained generation")
        if self._prefilled:
            for i, matcher in enumerate(self._matchers):
                if not matcher.is_terminated():
                    token = int(input_ids[i, -1])
                    if not matcher.accept_token(token):
                        raise RuntimeError(f"sampled token {token} was rejected by the grammar")
        self._prefilled = True
        for i, matcher in enumerate(self._matchers):
            if not matcher.is_terminated():
                matcher.fill_next_token_bitmask(self._bitmask, i)
        device_type = scores.device.type
        backend = _bitmask_backend(device_type)
        if device_type in ("cpu", "cuda"):
            xgr.apply_token_bitmask_inplace(scores, self._bitmask.to(scores.device),
                                            backend=backend)
            return scores
        cpu_scores = scores.to("cpu")
        xgr.apply_token_bitmask_inplace(cpu_scores, self._bitmask, backend=backend)
        return cpu_scores.to(scores.device)


class _SafeGrammarProcessor:
    """Wrap a grammar LogitsProcessor so a RUNTIME failure during generation
    (for example a sampled token the grammar matcher rejects) degrades to
    unconstrained decoding instead of raising inside the generate()
    thread - which crashes the thread and hangs the HTTP request indefinitely.

    The first exception from any logits call is caught, warned about once, and
    logits pass through unchanged for the rest of the generation; ``failed``
    reports it.
    """

    def __init__(self, inner):
        self._inner = inner
        self._failed = False

    @property
    def compiled(self):
        """The wrapped processor's ``xgrammar.CompiledGrammar``."""
        return self._inner.compiled

    @property
    def failed(self) -> bool:
        """True once the constraint was dropped for the rest of this generation."""
        return self._failed

    def __call__(self, input_ids, scores):
        if self._failed:
            return scores
        try:
            return self._inner(input_ids, scores)
        except Exception as e:
            # logger.warning, not console.print: this runs inside the isolated
            # child process (see this module's docstring), whose stdout is not
            # guaranteed to share the parent's encoding. The debug log is UTF-8
            # regardless.
            logger.warning(
                "grammar constraint disabled mid-generation (%s: %s); "
                "continuing without constraint", type(e).__name__, e)
            self._failed = True
            return scores


def _eos_token_ids(model, tokenizer) -> set:
    """The end-of-sequence token id(s) transformers' own default stopping
    criteria would halt generation on for *model* - see ``EosTokenCriteria``
    / ``_get_stopping_criteria`` in transformers/generation/utils.py, which
    reads ``generation_config.eos_token_id`` (an int, a list, or unset).
    Reads the SAME source of truth rather than re-deriving it. Falls back to
    the tokenizer's own ``eos_token_id`` for a checkpoint whose
    generation_config leaves it unset."""
    raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if raw is None:
        raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        return set()
    if isinstance(raw, (list, tuple, set)):
        return {int(x) for x in raw}
    return {int(raw)}


CHAT_TEMPLATE_MISSING_MESSAGE = (
    "This model's folder holds no chat template, so localm can complete text with "
    "this model but not chat with it.")


CHAT_TEMPLATE_NO_DEFAULT_MESSAGE = (
    "This model defines several named chat templates but none is called "
    "'default', so localm cannot choose one to turn a conversation into a "
    "prompt for it.")


def _template_of_last_resort(tokenizer, model_path) -> None:
    """Give *tokenizer* the template of the folder's ``chat_template.json`` when it has none;
    transformers reads that file for processors only."""
    if tokenizer is None or getattr(tokenizer, "chat_template", None):
        return
    from localm.model_manager.capabilities import _json_chat_template
    template = _json_chat_template(Path(model_path) / "chat_template.json")
    if template is not None:
        tokenizer.chat_template = template


def _has_usable_template(obj) -> bool:
    """Whether *obj*'s ``chat_template`` is a non-empty string, or a dict with a
    non-empty ``default`` entry (the one ``apply_chat_template`` picks when
    given no name)."""
    template = getattr(obj, "chat_template", None)
    if isinstance(template, dict):
        return bool(template.get("default"))
    return bool(template)


def _require_chat_template(*templated) -> None:
    """Raise :class:`ChatTemplateMissingError` unless one of *templated* (a
    tokenizer or processor) carries a usable ``chat_template``: a non-empty
    string, or a dict with a ``default`` entry.

    Raised before ``apply_chat_template``, which would otherwise raise a bare
    ``ValueError`` that the worker loop treats as a native fault and dies on.
    """
    if any(_has_usable_template(obj) for obj in templated):
        return
    from .base import ChatTemplateMissingError
    if any(getattr(obj, "chat_template", None) for obj in templated):
        raise ChatTemplateMissingError(CHAT_TEMPLATE_NO_DEFAULT_MESSAGE)
    raise ChatTemplateMissingError(CHAT_TEMPLATE_MISSING_MESSAGE)


def _processor_fallback_template(processor, tokenizer) -> Optional[str]:
    """The chat template to render a multimodal prompt with through *processor*:
    None when the processor carries a usable template of its own, else the
    tokenizer's (its ``default`` entry when it is a dict of named templates).

    Raises :class:`ChatTemplateMissingError` when neither carries one.
    ``ProcessorMixin.apply_chat_template`` reads only the processor's own
    template, so a tokenizer-only template has to be passed to it explicitly."""
    _require_chat_template(processor, tokenizer)
    if _has_usable_template(processor):
        return None
    template = tokenizer.chat_template
    return template["default"] if isinstance(template, dict) else template


def _render_processor_prompt(processor, template_messages, *,
                             add_generation_prompt: bool = True,
                             chat_template: Optional[str] = None,
                             thinking: Optional[bool] = None) -> str:
    """The prompt text *processor* renders for *template_messages* (not tokenized),
    with *chat_template* in place of the processor's own when given. *thinking* goes to
    a template that names ``enable_thinking``, and to ``thinking_prompt``.

    Passes a non-empty ``processor_kwargs`` (unused while ``tokenize`` is False),
    so SmolVLM's ``apply_chat_template`` keeps its default frame-sampling
    arguments out of ``**kwargs``. See test_render_logs_no_kwargs_warning."""
    from .base import thinking_prompt
    extra: dict = {} if chat_template is None else {"chat_template": chat_template}
    template = chat_template or _chat_template_text(processor)
    if thinking is not None and "enable_thinking" in (template or ""):
        extra["enable_thinking"] = thinking
    text = processor.apply_chat_template(
        template_messages, processor_kwargs={"add_special_tokens": False},
        tokenize=False, add_generation_prompt=add_generation_prompt, **extra)
    return thinking_prompt(text, template, thinking)


def _require_media_placeholders(processor, text: str, n_images: int,
                                n_audios: int) -> None:
    """Raise :class:`UnsupportedInputError` when the rendered prompt *text*
    holds fewer of *processor*'s ``image_token`` (``audio_token``) placeholders
    than *n_images* (*n_audios*). A processor that names no such token is not
    checked."""
    from .base import UnsupportedInputError
    for attr, count in (("image_token", n_images), ("audio_token", n_audios)):
        token = getattr(processor, attr, None)
        if count and isinstance(token, str) and token and text.count(token) < count:
            raise UnsupportedInputError(TOKENIZER_TEMPLATE_MEDIA_MESSAGE.format(
                f"the prompt has {text.count(token)} {token} placeholder(s) "
                f"for {count} attached item(s)"))


TOKENIZER_TEMPLATE_MEDIA_MESSAGE = (
    "This model's processor has no chat template of its own, and the chat "
    "template its tokenizer carries could not lay out the attached media: {}")


def _untrusted_prompt_ranges(tokenizer, template_messages, text,
                             template_kwargs=None):
    """Untrusted character ranges of the rendered prompt *text*, which was
    rendered with *template_kwargs* passed to ``apply_chat_template``.

    Empty when no message carries an annotation (the common case, which costs no
    extra render) and also when the ranges cannot be located exactly, in which
    case the caller tokenises exactly as it did before this seam existed and a
    warning records that only the text-level defang applied.
    """
    from localm.textguard import (
        content_spans_via_sentinels, map_untrusted_ranges, untrusted_spans_of,
    )

    per_message = [untrusted_spans_of(m.get("content")) for m in template_messages]
    if not any(per_message):
        return ()
    contents = [m.get("content") for m in template_messages]
    if not all(isinstance(c, str) for c in contents):
        from localm.debuglog import logger
        logger.warning(
            "textguard: a message carries structured (non-text) content, so the "
            "untrusted spans of this conversation cannot be located; they are "
            "tokenised with special-token parsing ON and only the text-level "
            "defang applies to this request")
        return ()

    def render(sentinels):
        probe = [dict(m, content=s) for m, s in zip(template_messages, sentinels, strict=True)]
        return tokenizer.apply_chat_template(
            probe, tokenize=False, add_generation_prompt=True,
            **(template_kwargs or {}))

    spans = content_spans_via_sentinels([str(c) for c in contents], render, text)
    if spans is None:
        from localm.debuglog import logger
        logger.warning(
            "textguard: could not locate message content in the rendered prompt, "
            "so untrusted spans are tokenised with special-token parsing ON; "
            "only the text-level defang applies to this request")
        return ()
    return map_untrusted_ranges(spans, per_message)


def _segment_token_ids(tokenizer, text, ranges):
    """Token ids of *text*, each trust segment tokenised on its own with special
    tokens, and the words the chat template uses as marks (``textguard.whole_marks``),
    split inside the untrusted ranges only."""
    from localm.textguard import cut_marks, split_by_trust, whole_marks

    def ids_of(piece, split):
        return tokenizer(piece, add_special_tokens=False, split_special_tokens=split)["input_ids"]

    marks = whole_marks(
        _chat_template_text(tokenizer), lambda word: ids_of(word, True),
        lambda ids: tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)) if ranges else ()
    ids = []
    for segment, is_untrusted in split_by_trust(text, ranges):
        for piece in cut_marks(segment, marks) if is_untrusted else [segment]:
            if piece:
                ids.extend(ids_of(piece, bool(is_untrusted)))
    return ids


def _tokenize_prompt(tokenizer, template_messages, text, device, *,
                     template_kwargs=None, prompt=None):
    """Tokenise *prompt* (default *text*), splitting special tokens inside
    untrusted spans only. The spans are located in *text*, the template's
    rendering with *template_kwargs*; *prompt* must equal *text* up to the
    end of the last message content.

    ``split_special_tokens=True`` makes a control token spelled inside untrusted
    content tokenise as ordinary text instead of the real special id. Trusted
    segments, the chat template's own role markers included, keep the default so
    the template still parses.

    SCOPE: the knob covers added tokens registered with ``special=True``, which
    is how chat templates register their role markers. One registered with
    ``special=False`` (``<think>`` in Qwen's models) is cut in two there when the
    chat template uses it; any other resolves to its own id. See
    test_the_knob_covers_special_added_tokens_only.

    ``add_special_tokens=False`` throughout: the template already emitted the
    model's BOS, exactly as on the single-call path.
    """
    final = text if prompt is None else prompt
    plain = lambda: tokenizer(                                    # noqa: E731
        final, return_tensors="pt", add_special_tokens=False).to(device)

    ranges = _untrusted_prompt_ranges(
        tokenizer, template_messages, text, template_kwargs)
    if not ranges:
        return plain()

    try:
        import torch
        ids = _segment_token_ids(tokenizer, final, ranges)
        if not ids:
            return plain()
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {
            "input_ids": input_ids.to(device),
            "attention_mask": torch.ones_like(input_ids).to(device),
        }
    except Exception as e:
        from localm.debuglog import logger
        logger.warning(
            "textguard: per-span tokenisation failed (%s), falling back to a "
            "single call with special-token parsing ON; only the text-level "
            "defang applies to this request", e)
        return plain()


def _resolve_max_new_tokens(max_tokens: int, context_capacity: Optional[int],
                             n_prompt: Optional[int]) -> int:
    """Translate ``max_tokens`` into the ``max_new_tokens`` transformers'
    ``generate()`` will accept.

    ``max_tokens<=0`` is this codebase's "unlimited" sentinel (see the GGUF
    backend's ``LlamaCpp._fit_generation_budget``), but ``generate()`` itself
    raises ``ValueError`` for a non-positive ``max_new_tokens`` - there is no
    equivalent sentinel on the transformers side. A positive ``max_tokens``
    passes through unchanged. Unlimited resolves to the room left in the
    context window (``context_capacity - n_prompt``, floored at 1) when both
    are known, else a fixed fallback (``DEFAULT_CONFIG["max_tokens"]``).
    """
    if max_tokens > 0:
        return max_tokens
    if context_capacity and n_prompt is not None:
        return max(1, context_capacity - n_prompt)
    from localm.config import DEFAULT_CONFIG
    return DEFAULT_CONFIG["max_tokens"]


class _FinishReasonObserver:
    """Installed as one of ``model.generate()``'s ``stopping_criteria`` to
    record WHY generation ended, without influencing the decision itself -
    the actual stop is still made by transformers' own built-in
    ``EosTokenCriteria``/``MaxLengthCriteria`` (``__call__`` below always
    returns "never stop"). Mirrors the native GGUF worker's EOG-vs-budget
    distinction (``backends/llamacpp/llama.py``'s ``_generate``: an
    end-of-generation token always wins over the length budget - "length"
    is reported only when the budget ran out with no EOG ever produced).

    In transformers' ``_sample`` loop (generation/utils.py) a new token is
    appended to ``input_ids`` via ``torch.cat`` BEFORE ``stopping_criteria``
    is called, so ``input_ids`` already includes it on every call: the delta
    from the length seen on the FIRST call is exactly the count of new tokens
    generated so far, for both decoder-only and encoder-decoder ``input_ids``
    conventions, with no need to know the prompt length in advance.
    """

    def __init__(self, eos_token_ids: set) -> None:
        self._eos_token_ids = eos_token_ids
        self._baseline_len: Optional[int] = None
        self.generated = 0
        self.ended_on_eos = False

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        seq_len = input_ids.shape[-1]
        if self._baseline_len is None:
            self._baseline_len = seq_len - 1
        self.generated = seq_len - self._baseline_len
        self.ended_on_eos = int(input_ids[0, -1]) in self._eos_token_ids
        # Never itself vote to stop - a torch.BoolTensor of shape
        # (batch_size,), matching StoppingCriteriaList's `is_done |
        # criteria(...)` contract (see MaxLengthCriteria/EosTokenCriteria's
        # own return shape in transformers/generation/stopping_criteria.py).
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class _StopTokenizer:
    """A transformers tokenizer as ``base.split_stop_strings`` and
    ``base.model_stop_strings`` read one: ``encode`` parses the vocabulary's
    added tokens and adds no special tokens, and a token ends generation when
    it is one of *eos_ids*."""

    def __init__(self, tokenizer, eos_ids: set) -> None:
        self._tokenizer = tokenizer
        self._eos_ids = eos_ids

    def encode(self, text: str, add_bos: bool = False) -> list:
        return list(self._tokenizer.encode(text, add_special_tokens=add_bos))

    def is_eog(self, token: int) -> bool:
        return token in self._eos_ids


def _chat_template_text(*owners) -> Optional[str]:
    """Every chat template of *owners* (a tokenizer, a processor) as one text,
    named templates included; None when none of them has one."""
    texts: list[str] = []
    for owner in owners:
        template = getattr(owner, "chat_template", None)
        if isinstance(template, str):
            texts.append(template)
        elif isinstance(template, dict):
            texts.extend(t for t in template.values() if isinstance(t, str))
    return "\n".join(texts) if texts else None


def _reply_stops(tokenizer, processor, eos_ids: set) -> tuple[frozenset, frozenset]:
    """``(stop_token_ids, text_stops)`` of a model: the stop strings every
    backend uses (``base.STOP_STRINGS``), split by the GGUF backend's own rule
    (``base.split_stop_strings``) against this tokenizer and chat template."""
    from .base import model_stop_strings, split_stop_strings
    stop_tok = _StopTokenizer(tokenizer, eos_ids)
    return split_stop_strings(stop_tok, model_stop_strings(stop_tok),
                              _chat_template_text(tokenizer, processor))


def _decode_drops(tokenizer) -> Optional[frozenset]:
    """The special token ids a reply's text leaves out: every special token of
    the vocabulary but the turn openers (``textnorm.TURN_OPENERS``) and the
    markers of a Kimi tool-call section (``textnorm.KIMI_CALL_MARKERS``) and the think
    tags, which stay in the text for textnorm, as the GGUF backend's text keeps them. None when
    the tokenizer's special tokens cannot be read (logged); the reply then
    leaves every special token out."""
    from localm.textnorm import KIMI_CALL_MARKERS, TURN_OPENERS
    try:
        special = {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or [])}
        for i, token in dict(getattr(tokenizer, "added_tokens_decoder", None) or {}).items():
            if getattr(token, "special", False):
                special.add(int(i))
        keep = set()
        for marker in (*TURN_OPENERS, *KIMI_CALL_MARKERS, "<think>", "</think>"):
            ids = list(tokenizer.encode(marker, add_special_tokens=False))
            if len(ids) == 1 and int(ids[0]) in special:
                keep.add(int(ids[0]))
    except Exception as exc:
        logger.warning("hf chat: the tokenizer's special tokens could not be read (%s: %s); "
                       "the reply text leaves every special token out, turn openers included",
                       type(exc).__name__, exc)
        return None
    return frozenset(special - keep)


class _StopTokenCriteria:
    """Duck-typed transformers StoppingCriteria (see :class:`_CancelCriteria`)
    that ends generation once the newest token is one of *stop_ids*."""

    def __init__(self, stop_ids: frozenset) -> None:
        self._stop_ids = stop_ids

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        last = input_ids[:, -1].tolist()
        return torch.tensor([int(t) in self._stop_ids for t in last],
                            dtype=torch.bool, device=input_ids.device)


class _StopTokenStreamer:
    """The streamer generate() writes to: passes the prompt (its first
    ``put``) to *inner* whole, then every generated token up to, not including,
    the first of *stop_ids*, and nothing after it, leaving out the tokens in
    *drop_ids*."""

    def __init__(self, inner, stop_ids: frozenset, drop_ids: frozenset = frozenset()) -> None:
        self._inner = inner
        self._stop_ids = stop_ids
        self._drop_ids = drop_ids
        self._prompt = True
        self._stopped = False

    def put(self, value) -> None:
        if self._prompt:
            self._prompt = False
            self._inner.put(value)
            return
        if self._stopped:
            return
        flat = value[0] if len(value.shape) > 1 else value
        tokens = [int(t) for t in flat.tolist()]
        kept: list[int] = []
        for token in tokens:
            if token in self._stop_ids:
                self._stopped = True
                break
            if token not in self._drop_ids:
                kept.append(token)
        if kept == tokens:
            self._inner.put(value)
        elif kept:
            self._inner.put(flat.new_tensor(kept))

    def end(self) -> None:
        self._inner.end()


def _penalty_offset(model, prompt_len: int) -> int:
    """How many leading ids of what transformers hands a logits processor are
    not generated text: the *prompt_len* prompt ids for a decoder-only model,
    the one decoder start token for an encoder-decoder model."""
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        return 1
    return prompt_len


def _penalty_processor(prompt_len: int, presence: Optional[float],
                       frequency: Optional[float]):
    """A logits processor applying OpenAI's presence and frequency penalties to
    the tokens generated after the first *prompt_len* ids the processor sees
    (the prompt for a decoder-only model; 1, the decoder start token, for an
    encoder-decoder model), or ``None`` when both are unset or zero: each
    token's logit drops by *frequency* times its count so far plus *presence*
    once it has appeared."""
    presence = presence or 0.0
    frequency = frequency or 0.0
    if presence == 0.0 and frequency == 0.0:
        return None
    import torch

    class _PresenceFrequencyPenalty:
        def __call__(self, input_ids, scores):
            generated = input_ids[:, prompt_len:]
            if generated.shape[-1] == 0:
                return scores
            counts = torch.zeros_like(scores).scatter_add_(
                1, generated, torch.ones_like(generated, dtype=scores.dtype))
            return scores - counts * frequency - (counts > 0).to(scores.dtype) * presence

    return _PresenceFrequencyPenalty()


def _grammar_processor(grammar: Optional[str], tokenizer, model):
    """Build an xgrammar LogitsProcessor that masks any token which would violate
    *grammar* at the current parse position (so output is structurally valid by
    construction, not by post-hoc repair).

    *grammar* is a GBNF/EBNF string with a ``root`` rule - see
    ``localm.inference.gbnf`` for ready-made JSON / tool-call grammars.

    Returns a one-element ``LogitsProcessorList``, or ``None`` when no grammar was
    requested at all. It NEVER returns ``None`` to mean "I gave up on the
    grammar": a grammar that cannot be applied RAISES.

    Both raises are marshalled back as CLEAN refusals by ``_hf_runner``'s tagged
    error envelope, so neither kills the worker or leaves the model in an unknown
    state. A FRESH processor is built per call because the matcher is stateful.
    """
    from .base import (
        GRAMMAR_LOAD_FAILED_MESSAGE,
        GRAMMAR_UNSUPPORTED_MESSAGE,
        GrammarUnsupportedError,
        InvalidGrammarError,
    )
    if not grammar:
        return None
    try:
        import xgrammar as xgr
        from transformers import LogitsProcessorList
    except ImportError as exc:
        # Normally unreachable: HFBackend.supports_grammar is False without the
        # extra, so the up-front check in the chat routes already refused this
        # request. Reaching it anyway means the parent's check was bypassed or
        # the install changed under a live worker, and the same error that check
        # would have raised is raised here.
        raise GrammarUnsupportedError(GRAMMAR_UNSUPPORTED_MESSAGE) from exc
    except Exception as e:
        # Installed but not loadable, e.g. its native bindings refuse to load.
        logger.warning("xgrammar is installed but failed to load: %s: %s",
                       type(e).__name__, e)
        raise GrammarUnsupportedError(GRAMMAR_LOAD_FAILED_MESSAGE) from e
    try:
        vocab = getattr(getattr(model, "config", None), "vocab_size", None)
        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab)
        compiled = xgr.GrammarCompiler(info).compile_grammar(grammar)
        return LogitsProcessorList([_SafeGrammarProcessor(_XgrammarProcessor(compiled))])
    except Exception as e:   # malformed grammar, tokenizer mismatch, etc.
        # Mirrors the GGUF backend: llama.py raises InvalidGrammarError when the
        # native GBNF parser rejects a grammar (a NULL sampler), which the route
        # turns into a 400 naming the grammar as the thing to fix. A grammar
        # xgrammar cannot compile gets the same answer.
        raise InvalidGrammarError(
            f"grammar could not be compiled ({type(e).__name__}: {e})") from e


def _grammar_takes(processors, text: str) -> bool:
    """Whether a reply under the grammar of *processors* (``_grammar_processor``) may
    start with *text*."""
    import xgrammar as xgr
    return xgr.GrammarMatcher(processors[0].compiled).accept_string(text)


_DECODER_STACK_NAMES = ("layers", "h", "blocks", "layer")

# Module names of image and audio encoders inside a multimodal model.
_TOWER_NAMES = frozenset({
    "visual", "vision", "vision_tower", "vision_model", "vision_encoder",
    "image_encoder", "audio", "audio_tower", "audio_model", "audio_encoder"})


def _longest_stack(module, *, skip_towers: bool) -> Optional[Sequence]:
    """The longest ``ModuleList`` in *module* named as in ``_DECODER_STACK_NAMES``
    with more than one entry, leaving out those inside a ``_TOWER_NAMES`` module
    when *skip_towers* is set, or None."""
    best = None
    try:
        modules = module.named_modules()
    except Exception:
        return None
    for name, mod in modules:
        parts = name.split(".")
        if (parts[-1] in _DECODER_STACK_NAMES
                and type(mod).__name__ == "ModuleList" and len(mod) > 1
                and not (skip_towers and _TOWER_NAMES.intersection(parts))
                and (best is None or len(mod) > len(best))):
            best = mod
    return best


def _decoder_layers(model) -> Optional[Sequence]:
    """The text decoder's layer stack in *model*, or None when it has none.

    For a decoder-only model the stack is searched first inside
    ``model.get_decoder()`` (the language model of a vision-language model).
    Otherwise, or when that finds none, it is the longest ``ModuleList`` named
    ``layers``, ``h``, ``blocks`` or ``layer`` outside an image or audio encoder,
    and last the longest such list anywhere in *model*."""
    config = getattr(model, "config", None)
    get_decoder = getattr(model, "get_decoder", None)
    if callable(get_decoder) and not getattr(config, "is_encoder_decoder", False):
        try:
            decoder = get_decoder()
        except Exception as e:
            logger.debug("prefill progress: get_decoder() failed (%s); searching "
                         "the whole model for its layer stack", e)
            decoder = None
        if decoder is not None:
            stack = _longest_stack(decoder, skip_towers=True)
            if stack is not None:
                return stack
    stack = _longest_stack(model, skip_towers=True)
    return stack if stack is not None else _longest_stack(model, skip_towers=False)


class _PrefillLayerProgress:
    """Sends ``prefill_layers_status`` through *on_status* while the prompt passes
    through *layers*, at most once per *interval* seconds, counting from
    construction. Each status is progress for the parent's first-token limit.
    A prompt of *tokens* tokens that is read *at_once* tokens at a time passes the
    stack once per step, and is reported in tokens (``prefill_progress_status``).
    Reports only the prompt: nothing is sent once the last layer has run in its
    last step, or after ``close()``. Hooks every layer at
    construction; ``close()`` removes the hooks and is idempotent. A status
    callback that raises is logged at debug and ignored."""

    def __init__(self, on_status: Callable[[str], None], layers: Sequence,
                 interval: float, clock: Callable[[], float] = time.monotonic,
                 tokens: int = 0, at_once: Optional[int] = None) -> None:
        self._tokens = tokens
        self._steps = max(1, -(-tokens // at_once)) if isinstance(at_once, int) else 1
        self._steps_done = 0
        self._on_status = on_status
        self._total = len(layers)
        self._interval = interval
        self._clock = clock
        self._last = clock()
        self._done = False
        self._handles = [layer.register_forward_hook(self._hook_for(i + 1))
                         for i, layer in enumerate(layers)]

    def _hook_for(self, done: int):
        def hook(_module, _inputs, _output) -> None:
            if self._done:
                return
            passed = self._steps_done * self._total + done
            if done == self._total:
                self._steps_done += 1
                if self._steps_done >= self._steps:
                    self._done = True
                    return
            now = self._clock()
            if now - self._last < self._interval:
                return
            self._last = now
            from localm.inference.protocol import prefill_layers_status, prefill_progress_status
            try:
                self._on_status(prefill_layers_status(done, self._total) if self._steps == 1 else
                                prefill_progress_status(self._tokens * passed // (self._steps * self._total),
                                                        self._tokens))
            except Exception:
                logger.debug("prefill progress status callback raised (ignored)",
                             exc_info=True)
        return hook

    def close(self) -> None:
        self._done = True
        handles, self._handles = self._handles, []
        for h in handles:
            h.remove()


class _CancelCriteria:
    """Duck-typed transformers StoppingCriteria that polls a shared
    threading.Event for a real, cooperative mid-stream cancel - the same idea
    as GgufBackend's ctrl_q relay into llama.cpp's native progress-callback
    hook, built on the hook transformers actually exposes instead.

    transformers' decode loop (generation/utils.py) calls every
    StoppingCriteria in ``stopping_criteria=`` once per generated token, right
    after that token is pushed onto the streamer
    (``unfinished_sequences = unfinished_sequences & ~stopping_criteria(...)``),
    so setting *cancel_event* stops generation within one extra token rather
    than waiting for max_new_tokens or a full process kill. See
    _hf_runner.py's module docstring for how the event gets set from a
    parent-process disconnect.

    Does NOT subclass ``transformers.StoppingCriteria``, which would force
    ``from transformers import StoppingCriteria`` at MODULE IMPORT time - the
    eager transformers/torch import this file avoids everywhere else (see
    ``_declared_generative``'s docstring). ``StoppingCriteriaList.__call__``
    and ``_merge_criteria_processor_list`` call/compare criteria purely by duck
    typing (``criteria(input_ids, scores, **kwargs)`` / ``type(custom) is
    type(default)``); the only ``isinstance(..., StoppingCriteria)`` in the
    generate() path selects a warning message's wording for a type COLLISION
    with a built-in criterion, which this class's unique type never triggers.
    Mirrors ``_SafeGrammarProcessor`` above, which duck-types
    ``LogitsProcessor``.

    __call__ must return a torch.BoolTensor of shape (batch_size,) -
    StoppingCriteriaList.__call__ ORs every criterion's result together
    (``is_done = is_done | criteria(...)``), so a plain Python bool would
    break under that ``|``.
    """

    def __init__(self, cancel_event: threading.Event):
        self._cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        stop = self._cancel_event.is_set()
        return torch.full((input_ids.shape[0],), stop, dtype=torch.bool,
                          device=input_ids.device)


# Shown when audio is attached to a model whose processor has no audio
# capability.
def _prompt_length(input_ids) -> int:
    """The token count of the last row of *input_ids* (a tensor, or nested
    lists of token ids); 0 when it is None or has no rows."""
    if input_ids is None:
        return 0
    shape = getattr(input_ids, "shape", None)
    if shape is not None:
        return int(shape[-1])
    row = input_ids[-1] if len(input_ids) else []
    return len(row) if isinstance(row, (list, tuple)) else len(input_ids)


class _TextStopCriteria:
    """Duck-typed transformers StoppingCriteria (see :class:`_CancelCriteria`)
    that ends generation at the token that completes one of *text_stops* in
    the reply: the last tokens generated after the *prompt_len* prompt tokens
    are decoded with *tokenizer*, special tokens kept, and checked on the
    generation thread at every token. A hit sets *stopped*; a *stopped* set
    elsewhere (the reply stream's own text check) also ends generation.
    Returns a torch.BoolTensor of shape (batch_size,)."""

    def __init__(self, tokenizer, text_stops, prompt_len: int,
                 stopped: threading.Event):
        self._tokenizer = tokenizer
        self._stops = tuple(text_stops)
        self._start = int(prompt_len)
        self._tail = max(len(stop) for stop in self._stops) + 8
        self._stopped = stopped

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        if not self._stopped.is_set():
            tail = input_ids[0, self._start:][-self._tail:].tolist()
            text = self._tokenizer.decode(tail, skip_special_tokens=False)
            if any(stop in text for stop in self._stops):
                self._stopped.set()
        return torch.full((input_ids.shape[0],), self._stopped.is_set(), dtype=torch.bool,
                          device=input_ids.device)


_AUDIO_UNSUPPORTED_MESSAGE = (
    "This model cannot accept audio input, so the attached clip would be "
    "ignored. Load a HuggingFace-format model whose processor exposes a "
    "feature_extractor or audio_processor."
)


def _messages_contain_audio(messages: list[dict]) -> bool:
    """True if any message carries an ``input_audio`` content part."""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    return True
    return False


def _audio_processor_sampling_rate(processor) -> Optional[int]:
    """The sample rate *processor* expects its audio input at, read from
    either attribute shape a transformers audio processor exposes it under
    (``feature_extractor`` or ``audio_processor``), or None when neither
    exposes one."""
    for attr in ("feature_extractor", "audio_processor"):
        extractor = getattr(processor, attr, None)
        rate = getattr(extractor, "sampling_rate", None)
        if isinstance(rate, int) and rate > 0:
            return rate
    return None


def _build_audio_process_kwargs(processor, audios: list[tuple]) -> tuple[dict, bool]:
    """``(kwargs, rate_verified)`` for passing *audios* (a list of
    ``(waveform, sample_rate)`` pairs) to *processor*'s ``__call__``.

    ``kwargs`` carries ``audio=`` (a single waveform, or a list of waveforms
    for several clips) and ``sampling_rate=`` - never the tuple shape
    :func:`localm.inference.media.decode_audio` returns. ``rate_verified`` is
    True only when the model's own expected rate was read and matched the
    clips.

    Raises :class:`AudioInputError`
    (``localm.inference.backends.base``) when several clips carry different
    sample rates, or when the model's expected rate is known and does not
    match theirs.
    """
    from .base import AudioInputError
    rates = {sr for _audio, sr in audios}
    if len(rates) > 1:
        raise AudioInputError(
            "Several audio clips were attached at different sample rates "
            f"({sorted(rates)} Hz); localm cannot mix sample rates in one "
            "request. Resend the clips at a single, matching sample rate.")
    clip_rate = next(iter(rates))
    expected_rate = _audio_processor_sampling_rate(processor)
    if expected_rate is not None and expected_rate != clip_rate:
        raise AudioInputError(
            f"The attached audio is {clip_rate} Hz, but this model expects "
            f"{expected_rate} Hz. localm does not resample audio; resend the "
            "clip at the model's sample rate.")
    if expected_rate is None:
        logger.debug(
            "hf worker: could not read this model's expected audio sample "
            "rate from its processor; passing the clip's own rate (%s Hz) "
            "through unverified", clip_rate)
    waveforms = [audio for audio, _sr in audios]
    audio_value = waveforms[0] if len(waveforms) == 1 else waveforms
    return {"audio": audio_value, "sampling_rate": clip_rate}, expected_rate is not None


# Inner multimodal model classes whose forward() takes image features only from
# ``get_image_features(...)``: ``pooler_output``, plus ``deepstack_features`` on
# Qwen3-VL. Only these get a vision feature cache.
_VISION_CACHE_MODEL_CLASSES = frozenset({
    "Gemma3Model",
    "Gemma4Model",
    "Idefics3Model",
    "LlavaModel",
    "Qwen2VLModel",
    "Qwen2_5_VLModel",
    "Qwen3VLModel",
    "SmolVLMModel",
})

# get_image_features output fields kept per image and joined per request.
_VISION_FEATURE_FIELDS = ("pooler_output", "deepstack_features")

# Most images whose vision features are kept at once.
_VISION_CACHE_MAX_IMAGES = 16

# Processor outputs that describe the text, not an image.
_TEXT_PROCESSOR_KEYS = frozenset({
    "input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids",
})


def _image_content_key(image) -> Optional[str]:
    """sha256 hex digest of a PIL image's mode, size and pixel bytes, or None
    when *image* is not a PIL-like image."""
    try:
        mode = image.mode
        width, height = image.size
        data = image.tobytes()
    except Exception:
        return None
    digest = hashlib.sha256()
    digest.update(f"{mode}:{width}x{height}:".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()


def _join_image_features(entries: list[dict]) -> dict:
    """Join per-image feature entries (field name to value) in request order.

    ``pooler_output``: tensors are concatenated along dim 0; tuples/lists are
    joined into one tuple. ``deepstack_features`` (a list with one tensor per
    layer): each layer's tensors are concatenated along dim 0. A field is
    returned only when every entry has it.
    """
    import torch
    joined: dict = {}
    pooled = [e["pooler_output"] for e in entries]
    if all(isinstance(p, (tuple, list)) for p in pooled):
        joined["pooler_output"] = tuple(t for p in pooled for t in p)
    else:
        joined["pooler_output"] = torch.cat(list(pooled), dim=0)
    if all("deepstack_features" in e for e in entries):
        joined["deepstack_features"] = [
            torch.cat(list(layer), dim=0)
            for layer in zip(*(e["deepstack_features"] for e in entries), strict=True)]
    return joined


class _VisionFeatureCache:
    """Per-image vision features for the current conversation, served through
    the inner multimodal model's ``get_image_features``.

    Installed over that method as an instance attribute. While a request is
    armed (:meth:`arm`), the next call returns the features of the request's
    images in order: cached images are not encoded again; the rest are encoded
    one image at a time by the original method from that image's own processor
    output, then cached. Unarmed calls go straight to the original method.

    Holds at most ``max_images`` entries (least recently used dropped first).
    Not thread-safe: the worker runs one ``chat_stream`` at a time.
    """

    def __init__(self, inner, max_images: int = _VISION_CACHE_MAX_IMAGES) -> None:
        self._inner = inner
        self._original = inner.get_image_features
        self._signature = inspect.signature(self._original)
        self._max_images = max_images
        self._features: OrderedDict[str, object] = OrderedDict()
        self._armed: Optional[tuple] = None
        self.last_encoded = 0
        self._installed = self._installed_method()
        inner.get_image_features = self._installed

    def __len__(self) -> int:
        return len(self._features)

    def __contains__(self, key: str) -> bool:
        return key in self._features

    def missing(self, keys: Sequence[str]) -> list[str]:
        """The distinct keys in *keys* with no cached features, in order."""
        out: list[str] = []
        for key in keys:
            if key not in self._features and key not in out:
                out.append(key)
        return out

    def retain(self, keys: Sequence[str]) -> None:
        """Drop every cached image whose key is not in *keys*."""
        wanted = set(keys)
        for key in [k for k in self._features if k not in wanted]:
            del self._features[key]

    def arm(self, keys: Sequence[str], image_inputs: Mapping[str, Mapping],
            pixel_shape: tuple[int, ...]) -> None:
        """Serve the next ``get_image_features`` call from the cache.

        *keys* are the request's image keys in prompt order, *image_inputs*
        maps each uncached key to that image's own processor output (on the
        model's device), and *pixel_shape* is the shape of the request's full
        ``pixel_values``. A call whose ``pixel_values`` has another shape is
        passed to the original method instead.
        """
        self._armed = (list(keys), dict(image_inputs), tuple(pixel_shape))
        self.last_encoded = 0

    def disarm(self) -> None:
        self._armed = None

    def clear(self) -> None:
        self._features.clear()
        self._armed = None

    def uninstall(self) -> None:
        """Empty the cache and restore the inner model's own
        ``get_image_features``."""
        self.clear()
        if vars(self._inner).get("get_image_features") is self._installed:
            del self._inner.get_image_features

    def _installed_method(self):
        """The callable installed over ``get_image_features``: forwards to
        :meth:`_get_image_features` and reports the original method's
        signature, which transformers' ``generate`` reads to choose the
        arguments it passes and then removes from the model call."""
        def get_image_features(*args, **kwargs):
            return self._get_image_features(*args, **kwargs)
        get_image_features.__signature__ = self._signature
        return get_image_features

    def _call_kwargs(self, args, kwargs) -> dict:
        bound = self._signature.bind(*args, **kwargs)
        call: dict = {}
        for name, value in bound.arguments.items():
            if self._signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                call.update(value)
            else:
                call[name] = value
        return call

    def _trim(self) -> None:
        while len(self._features) > self._max_images:
            self._features.popitem(last=False)

    def _get_image_features(self, *args, **kwargs):
        armed, self._armed = self._armed, None
        if armed is None:
            return self._original(*args, **kwargs)
        keys, image_inputs, pixel_shape = armed
        call = self._call_kwargs(args, kwargs)
        pixel_values = call.get("pixel_values")
        if pixel_values is None or tuple(pixel_values.shape) != pixel_shape:
            logger.warning(
                "hf vision cache: get_image_features received pixel_values of "
                "shape %s, expected %s; encoding every image of this request",
                None if pixel_values is None else tuple(pixel_values.shape), pixel_shape)
            self.last_encoded = len(keys)
            return self._original(*args, **kwargs)

        import torch

        per_image_names = [n for n, v in call.items() if torch.is_tensor(v)]
        for key in self.missing(keys):
            inputs = image_inputs.get(key)
            absent = [n for n in per_image_names if inputs is None or n not in inputs]
            if absent:
                logger.warning(
                    "hf vision cache: no per-image value for %s; encoding every "
                    "image of this request", ", ".join(absent))
                self.last_encoded = len(keys)
                return self._original(*args, **kwargs)

        entries = []
        for key in keys:
            entry = self._features.get(key)
            if entry is None:
                single = dict(call)
                for name in per_image_names:
                    single[name] = image_inputs[key][name]
                single["return_dict"] = True
                result = self._original(**single)
                entry = {f: getattr(result, f) for f in _VISION_FEATURE_FIELDS
                         if getattr(result, f, None) is not None}
                self._features[key] = entry
                self.last_encoded += 1
            self._features.move_to_end(key)
            entries.append(entry)
        self._trim()
        from transformers.modeling_outputs import BaseModelOutputWithPooling
        joined = _join_image_features(entries)
        output = BaseModelOutputWithPooling(pooler_output=joined.pop("pooler_output"))
        for name, value in joined.items():
            setattr(output, name, value)
        return output


def _install_vision_feature_cache(model) -> Optional[_VisionFeatureCache]:
    """A :class:`_VisionFeatureCache` over *model*'s inner multimodal model
    when its class is in ``_VISION_CACHE_MODEL_CLASSES``, else None."""
    for inner in (getattr(model, "model", None), model):
        if inner is None or type(inner).__name__ not in _VISION_CACHE_MODEL_CLASSES:
            continue
        if callable(getattr(inner, "get_image_features", None)):
            return _VisionFeatureCache(inner)
    logger.debug("hf load: no vision feature cache for %s; every image is "
                 "encoded on every turn", type(model).__name__)
    return None


# transformers' naming convention for a GENERATIVE task head. A checkpoint whose
# declared architecture ends in one of these generates text; anything else (the
# bare ``*Model`` encoders: BertModel, XLMRobertaModel, NomicBertModel,
# T5EncoderModel, DistilBertModel, MPNetModel) is an encoder that embeds.
# Matched by name rather than by importing transformers - see
# HFWorker._declared_generative.
_GENERATIVE_ARCH_SUFFIXES = (
    "ForCausalLM",
    "LMHeadModel",
    "ForConditionalGeneration",
    "ForSeq2SeqLM",
    "ForImageTextToText",
    "ForVision2Seq",
)


class HFWorker:
    """
    Loads any HuggingFace-format model directory. Runs only inside the
    isolated child process - see this module's docstring.

    Multimodal detection is automatic and per-capability: if the loaded
    processor exposes an ``image_processor``, images are handled; if it
    exposes a ``feature_extractor`` or ``audio_processor``, audio is handled.
    A message part whose media type the loaded model does not support raises
    ``UnsupportedInputError`` instead of being dropped.
    """

    # An HF checkpoint may ship an image processor; whether this instance can
    # actually see images is only known after load() (see supports_images).
    can_be_multimodal = True

    def __init__(self, model_path: str, device: Optional[str] = None,
                 task: str = "chat", cards: Optional[list] = None,
                 cards_env: Optional[dict] = None) -> None:
        self.model_path = str(Path(model_path).resolve())
        self._device = device      # None = auto-detect
        # The chosen cards and what shows them to this process (_show_cards).
        self._cards, self._cards_env = cards, cards_env
        # "chat" for every ordinary model; "rerank" loads the checkpoint's
        # sequence-classification head for rerank() instead.
        self.task = task
        # Names of the classification head's outputs when it has several.
        self.rerank_labels: list[str] = []
        # True for a Qwen3 sequence-classification reranker, which scores a
        # templated prompt rather than a tokenizer sentence pair.
        self._qwen3_rerank = False
        self._model = None
        self._processor = None     # AutoProcessor (multimodal)
        self._tokenizer = None     # AutoTokenizer fallback
        # (stop_token_ids, text_stops, special ids the reply text leaves out) of
        # the loaded model, read on its first reply.
        self._stops: Optional[tuple[frozenset, frozenset, Optional[frozenset]]] = None
        self._is_multimodal = False
        self._supports_image = False
        self._supports_audio = False
        # "ExcType: message" when AutoProcessor failed and the model fell back
        # to its tokenizer; None when the processor loaded or none exists.
        self.processor_error: Optional[str] = None
        self._loaded = False
        # Post-transformer stages of a sentence-transformers folder (None for any
        # other model) and the Dense weights already read for them.
        self._st_plan = None
        self._st_cache: dict = {}
        self._vision_cache: Optional[_VisionFeatureCache] = None
        # The RESOLVED device ("cuda"/"xpu"/"mps"/"cpu", with ":N" for an explicit index), set once load() picks
        # one - None beforehand ("auto" was requested and not decided yet).
        # Reported back to the parent proxy for its post-load status line
        # (the child cannot print it directly - see load()'s own note).
        self.resolved_device: Optional[str] = None
        # Maximum context capacity extracted from model config at load time.
        self.context_capacity: Optional[int] = None
        # How the last load handled an FP8 checkpoint; None for any other model.
        self.fp8_plan = None
        # One-line notes about the last load for the load output.
        self.load_notes: list[str] = []
        self._expert_store = None
        # Why the most recent chat_stream() call ended - "stop" (EOS) or
        # "length" (max_tokens exhausted first). Mirrors GgufWorker's
        # identical attribute; recomputed for real by chat_stream() below.
        self.last_finish_reason = "stop"

    @property
    def supports_images(self) -> bool:
        """True once a processor with image support has been detected at
        load time."""
        return self._supports_image

    # ------------------------------------------------------------------ #
    #  Load / unload                                                       #
    # ------------------------------------------------------------------ #

    def load(self) -> None:
        # The custom-code refusal (_check_custom_code_allowed) and the
        # tokenizer.json ReDoS gate (validate_tokenizer_json) both run in the
        # PARENT, BEFORE this class is ever constructed - see hf.py's load().
        # This method only needs the boolean for the trust_remote_code= kwarg
        # below.
        from localm.inference.backends.hf import (_config_model_type, runs_without_its_own_code,
                                                  uses_transformers_classes)
        without_own_code = runs_without_its_own_code(self.model_path)
        transformers_classes = uses_transformers_classes(self.model_path)
        trust_remote_code = _trust_remote_code_enabled() and not transformers_classes
        _show_cards(self._cards, self._cards_env)
        torch = _require_torch()
        from localm.model_manager import folder_code
        if transformers_classes:
            own_module = folder_code.LOCALM_OWN_TYPES.get(_config_model_type(self.model_path) or "")
            if own_module is not None:
                import importlib
                importlib.import_module(own_module).register()
        from localm.inference.backends import _st_plan
        self._st_plan = (_st_plan.load_plan(self.model_path)
                         if self.task == "chat" else None)

        device, index, self.load_notes = _resolve_device(torch, self._device)
        self.resolved_device = device if index is None else f"{device}:{index}"
        dtype = _load_dtype(torch, device)
        device_map_kwargs, keep_checkpoint_dtype = _placement(torch, self.model_path, device, index)
        on_demand_device = _on_demand_experts_device(torch, self.model_path, device, device_map_kwargs)
        if on_demand_device is not None:
            device_map_kwargs = {"device_map": {"": on_demand_device}}
            keep_checkpoint_dtype = True
        kernel_note = None
        if transformers_classes:
            from localm.inference.backends._hf_linear_attention import choose_kernels
            kernel_note = choose_kernels(torch, device)

        # Runs before transformers first checks for the kernels package (the
        # check is cached): a native FP8 plan, or a Hub-kernel quantization the
        # network policy allows, reopens the Hub kernel gate. See
        # test_native_fp8_plan_loads_the_kernel_through_the_reopened_gate.
        fp8 = _plan_fp8(self.model_path, torch, device, device_map_kwargs)
        hub_blocked = (_open_gate_for_quant_method(self.model_path)
                       if fp8 is None else None)
        tr = _require_transformers()
        if fp8 is not None and fp8.native:
            fp8 = _load_fp8_kernel(self.model_path, fp8)
        if fp8 is not None and not fp8.native:
            if device != "mps":
                dtype = torch.bfloat16
            if device_map_kwargs["device_map"] == "sequential":
                device_map_kwargs = _cuda_device_map(torch, model_path=self.model_path, fp8_expanded=True)
            _refuse_fp8_too_big(self.model_path, fp8, torch, device, device_map_kwargs)
        if fp8 is None and _is_compressed_tensors(self.model_path):
            _refuse_compressed_too_big(self.model_path, torch, dtype, device,
                                       device_map_kwargs)
        self.fp8_plan = fp8
        if kernel_note:
            self.load_notes.append(kernel_note)
        if without_own_code:
            self.load_notes.append("this model's own code did not run ('Allow model-bundled custom code' is off); "
                                   "using transformers' own support for it")
        elif transformers_classes:
            if _config_model_type(self.model_path) in folder_code.LOCALM_OWN_TYPES:
                self.load_notes.append("localm runs this model with its own code; the folder's code is not used, "
                                       "whatever 'Allow model-bundled custom code' says")
            else:
                self.load_notes.append("this model's own code does not run; using transformers' own support for it")
        if fp8 is not None:
            from localm.inference.backends._hf_fp8 import describe
            self.load_notes.append(describe(fp8))

        # logger.debug throughout load(), never console.print: this runs
        # inside the isolated child process (see this module's docstring),
        # whose stdout inherits whatever codepage the spawn gave it rather
        # than the parent's own console configuration. The debug log is UTF-8
        # regardless. User-facing status ("Model loaded", the final
        # device/vram summary) is printed by the PARENT proxy (hf.py's
        # HFBackend.load()) from this method's returned/cached metadata,
        # mirroring GgufBackend's own load().
        logger.debug("hf load: device=%s", device)
        if device == "cuda":
            dm = device_map_kwargs["device_map"]
            if isinstance(dm, dict):   # pinned to one explicit device: {"": idx}
                idx = dm[""]
                logger.debug("hf load: gpu=%s (pinned, device %d)",
                            torch.cuda.get_device_name(idx), idx)
            elif "max_memory" in device_map_kwargs:
                # Only the int keys are GPUs - max_memory also carries a "cpu"
                # overflow budget (see _cuda_device_map), which is neither a
                # device to name nor sortable against an int.
                gpus = sorted(i for i in device_map_kwargs["max_memory"]
                              if isinstance(i, int))
                names = ", ".join(
                    f"{_CARDS[i]['index'] if _CARDS and i < len(_CARDS) else i}:"
                    f"{torch.cuda.get_device_name(i)}" for i in gpus)
                where = f"split across {names}" if len(gpus) > 1 else names
                logger.debug("hf load: gpu=%s (overflow to CPU if needed)", where)
            else:
                logger.debug("hf load: gpu=%s", torch.cuda.get_device_name(0))
        elif device == "xpu":
            try:
                logger.debug("hf load: gpu=%s", torch.xpu.get_device_name(0))
            except Exception:
                pass
        elif device == "mps":
            logger.debug("hf load: gpu=Apple GPU (mps)")
        logger.debug("hf load: dtype=%s", dtype)

        # --- Processor / tokenizer ---
        logger.debug("hf load: loading processor")
        try:
            with _filter_docstring_leak():
                self._processor = tr.AutoProcessor.from_pretrained(
                    self.model_path, trust_remote_code=trust_remote_code
                )
            # A processor that wraps only a tokenizer is not "multimodal"
            has_image = hasattr(self._processor, "image_processor")
            has_audio = hasattr(self._processor, "feature_extractor") or hasattr(
                self._processor, "audio_processor"
            )
            self._is_multimodal = has_image or has_audio
            self._supports_image = has_image
            self._supports_audio = has_audio
            self._tokenizer = getattr(self._processor, "tokenizer", self._processor)
        except Exception as e:
            # Fall back to plain tokenizer. Expected for text-only models (no
            # processor to load), but a logged failure here may mean a genuine
            # multimodal model lost its image/audio capability, so it is
            # surfaced rather than swallowed.
            from localm.inference.backends.llamacpp._runner import shorten_long_digits
            shown = shorten_long_digits(f"{type(e).__name__}: {e}")
            logger.warning(
                "processor load failed (%s); falling back to text-only tokenizer", shown)
            self._processor = None
            self.processor_error = shown
            self._tokenizer = _load_text_tokenizer(tr, self.model_path, trust_remote_code)
        _template_of_last_resort(self._tokenizer, self.model_path)

        # --- Model ---
        logger.debug("hf load: loading weights")
        load_kwargs = _build_load_kwargs(
            tr,
            device_map_kwargs=device_map_kwargs,
            dtype=("auto" if keep_checkpoint_dtype and fp8 is None
                   and not _is_compressed_tensors(self.model_path) else dtype),
            trust_remote_code=trust_remote_code,
        )
        if on_demand_device is not None:
            from localm.inference.backends import _hf_on_demand_experts
            _hf_on_demand_experts.prepare()
        if fp8 is not None and not fp8.native:
            load_kwargs["quantization_config"] = tr.FineGrainedFP8Config(dequantize=True)
        elif fp8 is None and _is_compressed_tensors(self.model_path):
            _define_missing_distributed_work(torch)
            load_kwargs["quantization_config"] = tr.CompressedTensorsConfig(dequantize=True)

        # Try Auto classes in order: multimodal (vision/audio + text), then
        # encoder-decoder, then causal LM (text-only), then generic fallback.
        # getattr-with-default skips a class that this transformers version does
        # not expose (the names drift between major releases) instead of raising.
        errors: list[str] = []
        classes = (
            "AutoModelForImageTextToText",   # modern multimodal, transformers 5+
            "AutoModelForSeq2SeqLM",         # encoder-decoder
            "AutoModelForCausalLM",          # text-only decoder
            "AutoModel",                     # generic fallback
        )
        if self._st_plan is not None:
            classes = ("AutoModel",)         # a sentence-transformers encoder
        if self.task == "rerank":
            classes = ("AutoModelForSequenceClassification",)
        for cls_name in classes:
            cls = getattr(tr, cls_name, None)
            if cls is None:
                continue
            try:
                with _filter_docstring_leak(), _suppress_offload_buffer_advisory(), \
                        _quiet_load_report(on_demand_device is not None):
                    if transformers_classes:
                        model, info = cls.from_pretrained(self.model_path, output_loading_info=True, **load_kwargs)
                        _refuse_missing_weights(info)
                        self._model = model
                    else:
                        self._model = cls.from_pretrained(self.model_path, **load_kwargs)
                logger.debug("hf load: class=%s", cls_name)
                break
            except (ValueError, OSError, RuntimeError, KeyError) as e:
                # Record why each class was rejected so the final error names
                # the actual failures instead of a bare "could not load".
                errors.append(f"{cls_name}: {type(e).__name__}: {e}")
                continue
            except ImportError as e:
                if hub_blocked is None or "kernels" not in str(e):
                    raise
                raise RuntimeError(
                    _hub_kernel_blocked_message(self.model_path, hub_blocked)) from e

        if self._model is None:
            detail = "; tried: " + "; ".join(errors) if errors else ""
            raise RuntimeError(f"Could not load model from {self.model_path}{detail}")

        if on_demand_device is not None:
            from localm.inference.backends import _hf_on_demand_experts
            target = "cpu" if device == "cpu" else f"cuda:{on_demand_device}"
            budget, margin = _hf_on_demand_experts.free_bytes(device, gpu=on_demand_device if isinstance(on_demand_device, int) else 0)
            self._expert_store = _hf_on_demand_experts.attach(
                self._model, self.model_path, target, budget, margin)
            self.load_notes.append(
                f"larger than this machine's memory: the routed experts stay on disk and are read as needed, so "
                f"replies are slow; up to {budget / 1024 ** 3:.1f} GB of them stay in "
                f"{'RAM' if device == 'cpu' else 'video memory'}. A GGUF of this model may fit better.")

        if fp8 is None:
            from localm.inference.backends._hf_fp8 import quant_method
            note = _dequantized_note(self._model, quant_method(self.model_path), hub_blocked)
            if note:
                self.load_notes.append(note)
            if _is_compressed_tensors(self.model_path):
                _cast_floating_weights(self._model, dtype)
                self.load_notes.append(
                    f"compressed-tensors weights expanded to {_param_dtype_label(self._model)}")

        if device == "xpu":
            # The model loaded on CPU (device_map "cpu" above); move it to the Intel
            # GPU explicitly. device_map="auto" is unreliable on consumer Arc (many
            # parts do not implement the free-memory query accelerate needs), so the
            # whole model is placed with .to("xpu") rather than auto-sharded.
            # A single-device "cpu" map attaches no accelerate hook, so this .to()
            # moves the whole model.
            try:
                self._model = self._model.to("xpu" if index is None else f"xpu:{index}")
            except Exception as e:
                raise RuntimeError(
                    f"loaded the model but could not place it on the Intel GPU (xpu): "
                    f"{e}. Check the Intel GPU driver and that torch was installed from "
                    "the xpu wheel index.") from e

        if device == "cuda":
            from localm.config import cache_dir
            from localm.inference.backends._hf_gemm_tuning import (
                RESULTS_DIR_NAME, tune_decode_gemms)
            tune_decode_gemms(torch, self._model, cache_dir() / RESULTS_DIR_NAME)

        self._loaded = True
        self._vision_cache = (_install_vision_feature_cache(self._model)
                              if self._supports_image else None)
        if self.task == "rerank":
            self.rerank_labels = _head_label_names(self._model)
            architectures = getattr(getattr(self._model, "config", None), "architectures", None)
            self._qwen3_rerank = (isinstance(architectures, (list, tuple))
                                  and _QWEN3_RERANK_ARCHITECTURE in architectures)

        config = getattr(self._model, "config", None)
        self.context_capacity = None
        if config is not None:
            max_pos = (
                getattr(config, "max_position_embeddings", None) or
                getattr(config, "seq_length", None) or
                getattr(config, "max_sequence_length", None) or
                getattr(config, "n_positions", None)
            )
            if isinstance(max_pos, int) and max_pos > 0:
                self.context_capacity = max_pos

        # VRAM usage after load - debug log only (see the note at the top of
        # this method). The final "Model loaded" user-facing line (with its
        # device/vram summary) is printed by the PARENT proxy after this method
        # returns successfully - see hf.py.
        if device == "cuda":
            try:
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1024**3
                    reserved  = torch.cuda.memory_reserved(i)  / 1024**3
                    logger.debug("hf load: vram device %d = %.2f GB allocated / "
                                "%.2f GB reserved", i, allocated, reserved)
            except Exception as e:
                # VRAM readout is cosmetic; a failure here must not fail the
                # load, but surface it under --debug so a broken stat is visible.
                logger.debug("could not read VRAM after load (%s)", type(e).__name__)
        elif device == "xpu":
            try:
                allocated = torch.xpu.memory_allocated() / 1024**3
                reserved  = torch.xpu.memory_reserved()  / 1024**3
                logger.debug("hf load: vram (xpu) = %.2f GB allocated / "
                            "%.2f GB reserved", allocated, reserved)
            except Exception as e:
                # Some consumer Arc parts do not implement the memory query; cosmetic.
                logger.debug("could not read XPU VRAM after load (%s)", type(e).__name__)
        elif device == "mps":
            try:
                logger.debug("hf load: memory (mps) = %.2f GB allocated / %.2f GB held by the driver",
                             torch.mps.current_allocated_memory() / 1024**3,
                             torch.mps.driver_allocated_memory() / 1024**3)
            except Exception as e:
                logger.debug("could not read MPS memory after load (%s)", type(e).__name__)

    def unload(self) -> None:
        import gc
        if self._vision_cache is not None:
            self._vision_cache.uninstall()
        self._vision_cache = None
        self._model = None
        if self._expert_store is not None:
            self._expert_store.close()
            self._expert_store = None
        self._processor = None
        self._tokenizer = None
        self._stops = None
        self._loaded = False
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception as e:
            # Best-effort cache release; log under --debug so a failed reclaim
            # (cache may not be cleared) is discoverable without failing unload.
            logger.debug("empty_cache failed (%s); cache may not be cleared", type(e).__name__)
        try:
            import torch
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and xpu.is_available():
                xpu.empty_cache()
        except Exception as e:
            logger.debug("xpu empty_cache failed (%s); cache may not be cleared", type(e).__name__)
        try:
            import torch
            if _mps_unavailable_reason(torch) is None:
                torch.mps.empty_cache()
        except Exception as e:
            logger.debug("mps empty_cache failed (%s); cache may not be cleared", type(e).__name__)

    @property
    def loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------ #
    #  Tokenisation                                                        #
    # ------------------------------------------------------------------ #

    def count_tokens(self, text: str) -> int:
        """Return exact token count using the loaded HF tokenizer."""
        if self._tokenizer is not None:
            try:
                ids = self._tokenizer.encode(text, add_special_tokens=False)
                return max(1, len(ids))
            except Exception as e:
                # Surface the failure under --debug: the return below is then a
                # chars/4 ESTIMATE, not an exact count, and context-budgeting
                # downstream is trusting an approximation.
                logger.debug(
                    "tokenizer.encode failed (%s); using heuristic estimate",
                    type(e).__name__,
                )
        return max(1, len(text) // 4)

    def count_messages_tokens_exact(self, messages: list[dict]) -> int:
        """Return the token count of the structured messages formatted with the
        HF tokenizer/processor's chat template. Raises when no tokenizer is
        loaded or the template or tokenizer fails: it never estimates."""
        if self._tokenizer is None:
            raise RuntimeError("no tokenizer is loaded")
        template_messages = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    ptype = part.get("type", "text")
                    if ptype == "text":
                        parts.append({"type": "text", "text": part.get("text", "")})
                    elif ptype == "image_url" and self._supports_image:
                        parts.append({"type": "image"})
                    elif ptype == "input_audio" and self._supports_audio:
                        parts.append({"type": "audio"})
                template_messages.append({"role": msg.get("role", "user"), "content": parts})
            else:
                template_messages.append(msg)

        if self._processor and self._is_multimodal:
            text = _render_processor_prompt(
                self._processor, template_messages,
                chat_template=_processor_fallback_template(
                    self._processor, self._tokenizer))
        else:
            text = self._tokenizer.apply_chat_template(
                template_messages, tokenize=False, add_generation_prompt=True
            )
        ranges = _untrusted_prompt_ranges(
            self._tokenizer, template_messages, text)
        if ranges:
            return len(_segment_token_ids(self._tokenizer, text, ranges))
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """Return the token count of the structured messages formatted with the
        HF tokenizer/processor's chat template, or the chars/4 estimate of
        their text when no tokenizer is loaded or the template or tokenizer
        fails (logged at DEBUG)."""
        if self._tokenizer is not None:
            try:
                return self.count_messages_tokens_exact(messages)
            except Exception as e:
                logger.debug(
                    "chat-template token count failed (%s); using heuristic estimate",
                    type(e).__name__,
                )
        text = " ".join(
            m.get("content") if isinstance(m.get("content"), str)
            else " ".join(p.get("text", "") for p in (m.get("content") or [])
                          if p.get("type") == "text")
            for m in messages
        )
        return self.count_tokens(text)

    # ------------------------------------------------------------------ #
    #  Embeddings                                                          #
    # ------------------------------------------------------------------ #

    def _single_image_inputs(self, images: list, keys: list[str],
                             wanted: list[str], device) -> dict[str, Mapping]:
        """Each image in *wanted* (keys into *keys*/*images*) processed on its
        own, as the processor output of a one-image user turn, moved to
        *device*. Text-only outputs are left out."""
        text = _render_processor_prompt(
            self._processor, [{"role": "user", "content": [{"type": "image"}]}],
            add_generation_prompt=False,
            chat_template=_processor_fallback_template(self._processor, self._tokenizer))
        out: dict[str, Mapping] = {}
        for key in wanted:
            image = images[keys.index(key)]
            batch = self._processor(text=text, images=[image], return_tensors="pt",
                                    add_special_tokens=False).to(device)
            out[key] = {k: v for k, v in batch.items() if k not in _TEXT_PROCESSOR_KEYS}
        return out

    def _declared_generative(self) -> Optional[bool]:
        """Whether the CHECKPOINT declares a generative architecture, or None when
        it declares none.

        The checkpoint's own ``config.architectures`` is the signal, NOT the
        class ``load()`` happened to pick. ``load()`` tries
        ``AutoModelForCausalLM`` BEFORE ``AutoModel``, and transformers registers
        the pure-encoder families in ``MODEL_FOR_CAUSAL_LM_MAPPING_NAMES``
        (bert -> BertLMHeadModel, roberta -> RobertaForCausalLM, xlm-roberta,
        electra), so an embedding checkpoint declaring ``["BertModel"]``
        (bge-small, all-MiniLM, e5, bge-m3) loads as ``BertLMHeadModel`` and
        answers ``can_generate()`` True while being an encoder that embeds.

        Matched on transformers' task-head NAMING convention rather than by
        resolving the class: resolving would mean importing transformers here,
        and that import pulls in torch, whose ROCm init
        (``rocm_sdk.preload_libraries``) fails with ``OSError: [WinError 127]``
        in any process that already loaded the bundled llama.dll.
        """
        archs = getattr(getattr(self._model, "config", None), "architectures", None)
        if not archs:
            return None
        return any(str(a).endswith(_GENERATIVE_ARCH_SUFFIXES) for a in archs)

    @property
    def can_embed(self) -> bool:
        """True only when the LOADED model is a GENUINE embedding model.

        Unlike GgufBackend's fixed ``can_embed = False``, an HF checkpoint may be
        either: a sentence-transformer or a plain encoder (a real embedder, which
        ``embed()`` below serves well), or a chat decoder (which it does not).

        Mean-pooling a chat decoder's last hidden states returns healthy,
        non-zero, plausible-looking vectors that nevertheless cannot separate
        related from unrelated text: a decoder's max UNRELATED cosine can exceed
        its min RELATED cosine, so no threshold splits the two. That is decoder
        anisotropy (no contrastive training objective), not a pooling artifact -
        LAST-token pooling scores worse still.

        Unloaded -> True ("unknown, load to find out"): the capability is only
        knowable once the weights are in, and answering False here would stop
        routes/chat.py from ever loading a genuine HF embedding model. The
        parent-side proxy re-checks this once, right after load, and caches it
        (see hf.py); Engine.embed cannot re-check it live, since this class runs
        in a child process.
        """
        model = self._model
        if model is None:
            return True                      # unknown until loaded; the load decides
        if hasattr(model, "encode") or self._st_plan is not None:
            return True                      # sentence-transformer: purpose-built
        declared = self._declared_generative()
        if declared is not None:
            return not declared              # the checkpoint's own word (see above)
        # Nothing declared and nothing resolvable: fall back to what the loaded
        # class says about itself. Weaker (it is the signal the encoder families
        # defeat above), but with no declared architecture it is the only
        # evidence there is.
        can_generate = getattr(model, "can_generate", None)
        if not callable(can_generate):
            # Not a transformers PreTrainedModel (or a version without the API):
            # absence of proof is not proof of an embedder, so the dedicated
            # embedder is preferred over pooling what may be a chat decoder.
            logger.debug(
                "HF model %s declares no architecture and exposes no "
                "can_generate(); treating it as NOT an embedding model",
                type(model).__name__)
            return False
        try:
            return not can_generate()
        except Exception as e:
            logger.debug(
                "HF model %s: can_generate() raised (%s: %s); treating it as NOT "
                "an embedding model", type(model).__name__, type(e).__name__, e)
            return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Return embedding vectors: the pooling, Dense and Normalize stages of a
        sentence-transformers folder when it has them, else mean-pooling of the
        last hidden states.

        Works for any AutoModel-style ENCODER that outputs hidden states; for
        dedicated sentence-transformer models that expose `.encode()`, that
        method is preferred. Callers must gate on ``can_embed`` above: this is
        NOT a valid embedding path for a chat decoder.
        """
        import torch
        tokenizer = self._tokenizer
        model = self._model

        if tokenizer is None or model is None:
            raise RuntimeError("Model not loaded - call load() first")

        # Sentence-transformer style models (e.g. nomic-embed, bge)
        if hasattr(model, "encode"):
            vecs = model.encode(texts, convert_to_tensor=False)
            return [v.tolist() for v in vecs]

        embeddings: list[list[float]] = []
        plan = self._st_plan
        max_length = 512
        if plan is not None:
            max_length = plan.max_seq_length
            positions = self._usable_positions()
            if positions:
                max_length = min(max_length, positions)
        model.train(False)
        with torch.no_grad():
            for text in texts:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                ).to(model.device)
                out = model(**enc, output_hidden_states=True)
                hidden = out.hidden_states[-1]          # (1, seq, dim)
                if plan is not None:
                    from localm.inference.backends import _st_plan
                    vec = _st_plan.apply_plan(
                        torch, plan, hidden, enc["attention_mask"], self._st_cache)
                else:
                    # Mean-pool the last hidden state over non-padding tokens
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    vec = (hidden * mask).sum(1) / mask.sum(1)
                embeddings.append(vec[0].cpu().tolist())
        return embeddings

    def _usable_positions(self) -> Optional[int]:
        """The most tokens the model's position table holds (less the two positions
        a RoBERTa-style model reserves), or None when the model declares none."""
        if not self.context_capacity:
            return None
        config = getattr(self._model, "config", None)
        reserved = 2 if getattr(config, "model_type", "") in _OFFSET_POSITION_MODELS else 0
        return self.context_capacity - reserved

    def _rerank_window(self) -> int:
        """The most tokens one query and document pair may take: the smallest of
        the tokenizer's maximum length, the model's position table (less the two
        positions a RoBERTa-style model reserves) and ``_RERANK_WINDOW_CEILING``,
        the window the GGUF reranker also caps at."""
        config = getattr(self._model, "config", None)
        limits = []
        declared = getattr(self._tokenizer, "model_max_length", None)
        if isinstance(declared, int) and 0 < declared < 1_000_000:
            limits.append(declared)
        positions = getattr(config, "max_position_embeddings", None)
        if isinstance(positions, int) and positions > 0:
            reserved = 2 if getattr(config, "model_type", "") in _OFFSET_POSITION_MODELS else 0
            limits.append(positions - reserved)
        return max(8, min([*limits, _RERANK_WINDOW_CEILING]))

    def rerank(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Score each ``(query, document)`` pair with the classification head
        (aligned 1:1 with *pairs*).

        Each result is ``{"scores": [...], "tokens": N, "truncated": bool}``: the
        head's raw outputs in label order, the pair's token count, and whether
        its document was cut to fit the window. The score a ranking uses is
        ``scores[0]``. Raises ``RerankInputError`` for a query that leaves no room
        for a document, and RuntimeError when the model was not loaded for
        reranking."""
        import torch
        from .base import RerankInputError
        tokenizer, model = self._tokenizer, self._model
        if tokenizer is None or model is None:
            raise RuntimeError("Model not loaded - call load() first")
        if self.task != "rerank":
            raise RuntimeError("this model was not loaded for reranking")
        window = self._rerank_window()
        reach = window * _RERANK_CHARS_PER_TOKEN
        model.train(False)
        results = []
        with torch.no_grad():
            for query, document in pairs:
                if len(query) > reach:
                    raise RerankInputError(
                        f"the query is {len(query)} characters, far beyond this model's "
                        f"{window}-token window; shorten the query")
                if self._qwen3_rerank:
                    results.append(self._score_qwen3_pair(
                        tokenizer, model, query, document, window, reach))
                    continue
                clipped = document[:reach]
                full = tokenizer(query, clipped, truncation=False)["input_ids"]
                truncated = len(clipped) < len(document) or len(full) > window
                if len(full) > window:
                    overhead = tokenizer.num_special_tokens_to_add(pair=True)
                    query_tokens = len(tokenizer(query, add_special_tokens=False)["input_ids"])
                    if query_tokens + overhead >= window:
                        raise RerankInputError(
                            f"the query takes {query_tokens + overhead} tokens, which leaves "
                            f"no room for a document in this model's {window}-token window; "
                            "shorten the query")
                enc = tokenizer(query, clipped, truncation="only_second",
                                max_length=window, return_tensors="pt").to(model.device)
                logits = model(**enc).logits[0].float().cpu().tolist()
                results.append({"scores": logits, "tokens": int(enc["input_ids"].shape[1]),
                                "truncated": bool(truncated)})
        return results

    def _score_qwen3_pair(self, tokenizer, model, query: str, document: str,
                          window: int, reach: int) -> dict:
        """Score one pair with a Qwen3 sequence-classification reranker, which was
        trained on the templated prompt of :func:`qwen3_rerank_head`. A pair past
        *window* tokens is cut in the document; a query that leaves no room for
        one raises ``RerankInputError``."""
        import torch
        from .base import RerankInputError
        head = qwen3_rerank_head(query)
        clipped = document[:reach]
        truncated = len(clipped) < len(document)

        def encode(body: str) -> list[int]:
            return tokenizer(head + body + _QWEN3_RERANK_SUFFIX,
                             add_special_tokens=False)["input_ids"]

        ids = encode(clipped)
        if len(ids) > window:
            truncated = True
            fixed = len(encode(""))
            if fixed >= window:
                raise RerankInputError(
                    f"the query takes {fixed} tokens, which leaves no room for a "
                    f"document in this model's {window}-token window; shorten the query")
            doc_ids = tokenizer(clipped, add_special_tokens=False)["input_ids"][:window - fixed]
            while True:
                ids = encode(tokenizer.decode(doc_ids))
                if len(ids) <= window or not doc_ids:
                    break
                doc_ids = doc_ids[:-max(1, len(ids) - window)]
        input_ids = torch.tensor([ids], device=model.device)
        logits = model(input_ids=input_ids,
                       attention_mask=torch.ones_like(input_ids)).logits[0].float().cpu().tolist()
        return {"scores": logits, "tokens": len(ids), "truncated": bool(truncated)}

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        grammar: Optional[str] = None,   # GBNF/EBNF; masks output via xgrammar ([grammar] extra)
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        raw_prompt: Optional[str] = None,
        typical_p: Optional[float] = None,
    ) -> Iterator[str]:
        # *raw_prompt*: the whole prompt, tokenised as given with the tokenizer's
        # own special tokens and no chat template; *messages* and *thinking* are
        # then not read.
        # xgrammar has no trigger/lazy mode, and a lazy request must not silently
        # become a STRICT constraint either (a strict grammar stalls thinking
        # models). Both remaining options - drop it, or enforce it strictly - give
        # the caller something other than what it asked for, so this REFUSES.
        #
        # Normally unreachable: HFBackend refuses lazy in validate_grammar (a
        # clean 400 before either response is committed) AND again in chat_stream
        # before the runner is touched. This is the third line of defence, for a
        # caller driving HFWorker directly; _hf_runner marshals it back as a clean
        # refusal rather than a worker-killing fault.
        if grammar and grammar_lazy:
            from .base import GRAMMAR_LAZY_UNSUPPORTED_MESSAGE, GrammarUnsupportedError
            raise GrammarUnsupportedError(GRAMMAR_LAZY_UNSUPPORTED_MESSAGE)
        # Refuse a media type this checkpoint's processor does not support
        # instead of silently dropping it (a processor without that
        # capability would otherwise ignore the media and answer from the
        # text alone). Checked before importing transformers so it fails
        # fast and clearly.
        from .base import (
            EMPTY_RAW_PROMPT_MESSAGE,
            UnsupportedInputError,
            image_unsupported_message,
            messages_contain_image,
            reply_opener_of,
            thinking_prompt,
        )
        if messages_contain_image(messages) and not self._supports_image:
            raise UnsupportedInputError(
                image_unsupported_message(self.processor_error))
        if _messages_contain_audio(messages) and not self._supports_audio:
            raise UnsupportedInputError(_AUDIO_UNSUPPORTED_MESSAGE)
        if raw_prompt is not None:
            messages = [{"role": "user", "content": raw_prompt}]

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None:
            raise RuntimeError("Model not loaded - call load() first")

        from transformers import (
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        # --- Extract and decode media, rebuild messages for the chat template ---
        from localm.inference.media import ImageBudget
        image_budget = ImageBudget()
        images = []
        audios = []
        template_messages = []

        for msg in messages:
            if isinstance(msg.get("content"), list):
                parts = []
                for part in msg["content"]:
                    ptype = part.get("type", "text")
                    if ptype == "text":
                        parts.append({"type": "text", "text": part["text"]})
                    elif ptype == "image_url" and self._supports_image:
                        from localm.inference.media import decode_image_url
                        img = decode_image_url(part["image_url"]["url"],
                                               budget=image_budget,
                                               cancelled=cancel_event.is_set if cancel_event else None)
                        images.append(img)
                        parts.append({"type": "image"})
                    elif ptype == "input_audio" and self._supports_audio:
                        from localm.inference.media import decode_audio
                        audio, sr = decode_audio(
                            part["input_audio"]["data"],
                            part["input_audio"].get("format", "wav"),
                        )
                        audios.append((audio, sr))
                        parts.append({"type": "audio"})
                    # else: drop unsupported media on text-only models
                template_messages.append({"role": msg["role"], "content": parts})
            else:
                template_messages.append(msg)

        vision_cache = getattr(self, "_vision_cache", None)
        image_keys: Optional[list[str]] = None
        vision_plan: Optional[tuple] = None
        if vision_cache is not None:
            vision_cache.disarm()
            keys = [_image_content_key(img) for img in images]
            if images and all(keys):
                image_keys = keys
                vision_cache.retain(image_keys)
            else:
                vision_cache.clear()

        # --- Tokenize / process ---
        rendered = ""   # the prompt the chat template wrote
        if raw_prompt is not None:
            inputs = tokenizer(raw_prompt, return_tensors="pt").to(model.device)
            if int(inputs["input_ids"].shape[-1]) == 0:
                raise UnsupportedInputError(EMPTY_RAW_PROMPT_MESSAGE)
        elif self._processor and (images or audios):
            # Full multimodal path
            fallback_template = _processor_fallback_template(self._processor, tokenizer)
            try:
                text = _render_processor_prompt(self._processor, template_messages,
                                                chat_template=fallback_template,
                                                thinking=thinking)
            except Exception as e:
                if fallback_template is None:
                    raise
                raise UnsupportedInputError(
                    TOKENIZER_TEMPLATE_MEDIA_MESSAGE.format(f"{type(e).__name__}: {e}")) from e
            rendered = text
            if fallback_template is not None:
                _require_media_placeholders(self._processor, text, len(images), len(audios))
            # add_special_tokens=False: the template already emitted the model's
            # BOS, so re-tokenizing with the default would prepend a SECOND one
            # (see the text-path note below). Standard processors forward this to
            # their tokenizer.
            process_kwargs = {"text": text, "return_tensors": "pt",
                              "add_special_tokens": False}
            if images:
                process_kwargs["images"] = images
            audio_rate_verified = True
            if audios:
                audio_kwargs, audio_rate_verified = _build_audio_process_kwargs(
                    self._processor, audios)
                process_kwargs.update(audio_kwargs)
            to_encode = (vision_cache.missing(image_keys)
                          if image_keys is not None else images)
            if to_encode and on_status:
                try:
                    on_status("Encoding image...")
                except Exception:
                    logger.debug("chat_stream on_status callback raised (ignored)", exc_info=True)
            image_inputs: dict[str, Mapping] = {}
            if image_keys is not None and to_encode:
                try:
                    image_inputs = self._single_image_inputs(
                        images, image_keys, to_encode, model.device)
                except Exception as e:
                    logger.warning(
                        "hf vision cache: could not process the images one at "
                        "a time (%s: %s); encoding every image of this request",
                        type(e).__name__, e)
                    image_keys = None
            try:
                inputs = self._processor(**process_kwargs).to(model.device)
            except ValueError as e:
                if fallback_template is not None:
                    raise UnsupportedInputError(
                        TOKENIZER_TEMPLATE_MEDIA_MESSAGE.format(e)) from e
                if audios and not audio_rate_verified:
                    from .base import AudioInputError
                    raise AudioInputError(
                        f"The attached audio was refused by the model's own "
                        f"processor ({e}). Its expected sample rate could not "
                        "be read in advance to check it.") from e
                raise
            pixel_values = inputs.get("pixel_values")
            if image_keys is not None and pixel_values is not None:
                vision_plan = (image_keys, image_inputs, tuple(pixel_values.shape))
        else:
            # Text-only path (even if processor exists, no media was provided)
            _require_chat_template(tokenizer)
            template_kwargs = {} if thinking is None else {"enable_thinking": thinking}
            text = tokenizer.apply_chat_template(
                template_messages, tokenize=False, add_generation_prompt=True,
                **template_kwargs,
            )
            prompt = thinking_prompt(text, _chat_template_text(tokenizer), thinking)
            rendered = prompt
            # add_special_tokens=False: the chat template already emits the
            # model's BOS (Gemma <bos>, Llama-3 <|begin_of_text|>, Mistral <s>),
            # so re-tokenizing with the tokenizer default would prepend a SECOND
            # BOS and degrade coherence. This matches what apply_chat_template(
            # tokenize=True) does internally; templates that emit no BOS
            # (ChatML/Qwen) are for models that take no standalone BOS, so
            # suppressing it here is correct for them too.
            inputs = _tokenize_prompt(
                tokenizer, template_messages, text, model.device,
                template_kwargs=template_kwargs, prompt=prompt)

        # Check prompt token length against context capacity before generate
        input_ids = inputs.get("input_ids")
        n_prompt = None
        if input_ids is not None and self.context_capacity:
            n_prompt = int(input_ids.shape[-1])
            if n_prompt > self.context_capacity:
                from .base import ContextCapacityExceededError
                raise ContextCapacityExceededError(
                    f"Conversation ({n_prompt} tokens) has outgrown the maximum "
                    f"context window (context_capacity={self.context_capacity})."
                )

        effective_max_new_tokens = _resolve_max_new_tokens(
            max_tokens, self.context_capacity, n_prompt)

        eos_ids = _eos_token_ids(model, tokenizer)
        stops = getattr(self, "_stops", None)
        if stops is None:
            stops = self._stops = (*_reply_stops(tokenizer, self._processor, eos_ids),
                                   _decode_drops(tokenizer))
        stop_ids, text_stops, drop_ids = stops

        # --- Streaming generation ---
        # With drop_ids the streamer decodes special tokens and the stop streamer
        # below leaves out all but the turn openers.
        streamer = TextIteratorStreamer(
            tokenizer, skip_special_tokens=drop_ids is None, skip_prompt=True
        )

        if seed is not None:
            import torch as _torch
            _torch.manual_seed(seed)

        self.last_finish_reason = "stop"
        self.grammar_dropped = False
        finish_observer = _FinishReasonObserver(eos_ids | stop_ids)
        criteria = StoppingCriteriaList([finish_observer])
        if stop_ids:
            criteria.append(_StopTokenCriteria(stop_ids))
        # Set when a text stop ends the reply; generate() stops at the token that completes it.
        text_stopped = threading.Event()
        if text_stops:
            criteria.append(_TextStopCriteria(
                tokenizer, text_stops, _prompt_length(inputs.get("input_ids")), text_stopped))

        gen_kwargs: dict = {
            **inputs,
            "streamer": _StopTokenStreamer(streamer, stop_ids, drop_ids or frozenset()),
            "max_new_tokens": effective_max_new_tokens,
            "repetition_penalty": repeat_penalty,
            "stopping_criteria": criteria,
        }
        if temperature > 0:
            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            if min_p is not None:
                gen_kwargs["min_p"] = min_p
            if typical_p is not None:
                gen_kwargs["typical_p"] = typical_p
        else:
            gen_kwargs["do_sample"] = False

        # Grammar-constrained decoding (optional [grammar] extra). When a grammar
        # is supplied, xgrammar masks tokens that would break it; sampling/greedy
        # then picks only from the still-legal tokens. Raises if xgrammar is
        # absent or the grammar does not compile.
        lp = _grammar_processor(grammar, tokenizer, model)
        opener = reply_opener_of(rendered, grammar, lambda _g, text: _grammar_takes(lp, text))
        grammar_guard = next((p for p in (lp or []) if isinstance(p, _SafeGrammarProcessor)),
                             None)
        penalty = None
        if presence_penalty or frequency_penalty:
            penalty = _penalty_processor(
                _penalty_offset(model, inputs["input_ids"].shape[-1]),
                presence_penalty, frequency_penalty)
        if penalty is not None:
            from transformers import LogitsProcessorList
            lp = LogitsProcessorList([penalty, *(lp or [])])
        if lp is not None:
            gen_kwargs["logits_processor"] = lp

        # Cooperative mid-stream cancel (optional): a disconnect relayed from
        # the parent sets *cancel_event*, and _CancelCriteria makes
        # generate()'s own decode loop see it and stop within one extra
        # token - see _hf_runner.py's module docstring for the full
        # mechanism. cancel_event=None (the default, e.g. any direct or
        # standalone caller) leaves generation unconstrained.
        # APPENDED to gen_kwargs["stopping_criteria"] (already carrying
        # finish_observer, added unconditionally above) rather than replacing
        # it: StoppingCriteriaList evaluates every criterion it holds
        # (StoppingCriteriaList.__call__ ORs them together), so both the
        # finish-reason observer and the cancel check run on every decode
        # step.
        if cancel_event is not None:
            gen_kwargs["stopping_criteria"].append(_CancelCriteria(cancel_event))

        generation_errors: list[Exception] = []

        def _run_generate() -> None:
            try:
                model.generate(**gen_kwargs)
            except Exception as exc:
                generation_errors.append(exc)
            finally:
                # Always unblocks the streamer loop below via StopIteration,
                # even when generate() raised before reaching its own normal
                # end() call. Safe to call more than once.
                streamer.end()

        if on_status:
            try:
                on_status("Processing prompt...")
            except Exception:
                logger.debug("chat_stream on_status callback raised (ignored)", exc_info=True)

        if vision_plan is not None:
            vision_cache.arm(*vision_plan)
        prefill_progress = None
        layers = _decoder_layers(model) if on_status is not None else None
        if on_status is not None and layers is not None:
            from localm.inference.protocol import PREFILL_PROGRESS_INTERVAL_S
            prefill_progress = _PrefillLayerProgress(
                on_status, layers, PREFILL_PROGRESS_INTERVAL_S, tokens=inputs["input_ids"].shape[-1],
                at_once=getattr(getattr(model, "generation_config", None), "prefill_chunk_size", None))
        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        def _generated() -> Iterator[str]:
            first_token = True
            for token_text in streamer:
                if first_token:
                    first_token = False
                    if prefill_progress is not None:
                        prefill_progress.close()
                    if on_status:
                        try:
                            on_status("Generating response...")
                        except Exception:
                            logger.debug("chat_stream on_status callback raised (ignored)", exc_info=True)
                    token_text = opener + token_text
                yield token_text

        pieces = _generated()
        if text_stops:
            from .base import filtered_stream
            pieces = filtered_stream(pieces, text_stops, on_stop=text_stopped.set)
        try:
            yield from pieces
            thread.join()
        finally:
            if prefill_progress is not None:
                prefill_progress.close()
            if vision_cache is not None:
                vision_cache.disarm()
        if vision_plan is not None:
            logger.debug("hf vision: %d image(s), %d encoded, %d from cache",
                         len(image_keys), vision_cache.last_encoded,
                         len(image_keys) - vision_cache.last_encoded)
        if generation_errors:
            raise generation_errors[0]
        # EOS wins over the length budget whenever both are true at once
        # (mirrors llama.py's _generate - see _FinishReasonObserver above);
        # "length" only when the budget ran out with no EOS ever produced.
        self.grammar_dropped = bool(grammar_guard is not None and grammar_guard.failed)
        if finish_observer.ended_on_eos or text_stopped.is_set():
            self.last_finish_reason = "stop"
        elif finish_observer.generated >= effective_max_new_tokens:
            self.last_finish_reason = "length"
        else:
            self.last_finish_reason = "stop"
