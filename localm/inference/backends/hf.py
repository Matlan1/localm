# SPDX-License-Identifier: AGPL-3.0-or-later
"""HuggingFace Transformers backend - parent-side proxy.

Drives an isolated child process (see ``_hf_runner.py``'s module docstring)
that owns one real ``HFWorker`` (``_hf_worker.py``) for its whole lifetime -
this class never imports torch/transformers or touches a model handle
itself. Mirrors ``backends/gguf.py``'s ``GgufBackend``. Every HF native call
(tokenizer regex, a torch forward pass, ``model.generate()``) is
uninterruptible from Python, so a hang in this process would burn a slot in
the server's shared thread pool PERMANENTLY (see ``_hf_runner.py``'s module
docstring for the full mechanism). Isolating it is what makes a hang killable
without a restart.

``create_backend()`` (``engine.py``) needs no changes: this class keeps the
import path, class name and constructor signature that function expects - the
whole ``BaseBackend`` public contract is preserved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, Optional

from localm.console import console
from localm.debuglog import logger

from ._hf_runner import (
    EMBED_MAX_CHARS_DEFAULT,
    EMBED_MAX_TEXTS_DEFAULT,
    EMBED_TIMEOUT_DEFAULT,
    FIRST_TOKEN_TIMEOUT_DEFAULT,
    LOAD_TIMEOUT_DEFAULT,
    HFRunner,
    RunnerBusy,
)
from .base import (
    BaseBackend,
    CustomCodeRefusedError,
    EmbedBatchTooLargeError,
    ModelRefusedError,
    UnsupportedInputError,
    UnsupportedModelRoleError,
    image_unsupported_message,
    messages_contain_image,
)


def _trust_remote_code_enabled() -> bool:
    """Whether transformers may import and execute a model directory's own .py.

    Config-driven and DEFAULT OFF (config key ``hf_trust_remote_code``,
    owner-only to set) - see ``_check_custom_code_allowed`` below for the full
    contract. A second, independent copy of this exact function lives in
    ``_hf_worker.py``, needed there for the ``trust_remote_code=`` kwarg every
    ``from_pretrained`` call takes; see that copy's docstring for the
    duplication contract between the parent and child modules."""
    try:
        from localm.config import load_config
        return bool(load_config().get("hf_trust_remote_code", False))
    except Exception as e:
        # Fail CLOSED: an unreadable config is not permission to execute a model's
        # bundled code. Logged rather than silent.
        logger.debug("hf: could not read hf_trust_remote_code, assuming off: %s", e)
        return False


def _declares_custom_code(model_path: str) -> bool:
    """True when this model directory asks transformers to run its own Python.

    That is what an ``auto_map`` entry means: a class is loaded from a .py inside
    the directory. Read from the on-disk JSON only - nothing is imported here.
    """
    import json
    p = Path(model_path)
    if not p.is_dir():
        return False
    # Every file transformers consults for auto_map. preprocessor_config.json
    # (with the pre) is the one AutoProcessor reads.
    for fname in ("config.json", "tokenizer_config.json",
                  "preprocessor_config.json", "processor_config.json",
                  "video_preprocessor_config.json"):
        f = p / fname
        if not f.is_file():
            continue
        try:
            # Any non-empty auto_map counts, including the legacy list/tuple form
            # transformers still accepts.
            if json.loads(f.read_text(encoding="utf-8")).get("auto_map"):
                return True
        except Exception as e:
            # A malformed or unreadable file is evidence neither of safety nor of
            # custom code; the real load fails on it later with a better message.
            # Logged rather than decided silently.
            logger.debug("hf: could not parse %s while checking for custom "
                         "code: %s", f, e)
    return False


def _has_transformers_support(model_path: str) -> bool:
    """True when the installed transformers ships its own classes for the ``model_type``
    in the folder's ``config.json``. Reads files only; nothing is imported."""
    import importlib.util
    import json
    try:
        config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        model_type = config.get("model_type")
        spec = importlib.util.find_spec("transformers")
    except (OSError, ValueError, ImportError, AttributeError, RecursionError) as e:
        logger.debug("hf: could not check for transformers' own support of %s: %s", model_path, e)
        return False
    if not isinstance(model_type, str) or not model_type or spec is None or not spec.origin:
        return False
    name = model_type.replace("-", "_")
    if not name.isidentifier():
        return False
    return (Path(spec.origin).parent / "models" / name / f"configuration_{name}.py").is_file()


# Model types whose bundled code targets an older transformers and whose classes in
# transformers load the same checkpoint: they use those whatever hf_trust_remote_code says.
_TRANSFORMERS_FIRST = frozenset({"kimi_linear"})


def _config_model_type(model_path: str):
    import json
    try:
        return json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError, AttributeError, RecursionError) as e:
        logger.debug("hf: could not read the model_type of %s: %s", model_path, e)
        return None


def uses_transformers_classes(model_path: str) -> bool:
    """True when a folder that ships its own code loads on the classes of the installed
    transformers instead: :func:`runs_without_its_own_code`, or a model type listed in
    :data:`_TRANSFORMERS_FIRST`."""
    if not _declares_custom_code(model_path) or not _has_transformers_support(model_path):
        return False
    return not _trust_remote_code_enabled() or _config_model_type(model_path) in _TRANSFORMERS_FIRST


def runs_without_its_own_code(model_path: str) -> bool:
    """True when :func:`uses_transformers_classes` holds only because ``hf_trust_remote_code``
    is off, so turning the setting on would run the folder's code."""
    return (uses_transformers_classes(model_path) and not _trust_remote_code_enabled()
            and _config_model_type(model_path) not in _TRANSFORMERS_FIRST)


BUNDLED_CODE_NOTE = ("This model ships its own code, which did not run because 'Allow model-bundled custom "
                     "code' is off; localm used transformers' own support for it instead. That may be why this "
                     "failed. If you trust the model's source, try turning that setting on "
                     "(Settings > Model, or `localm config hf_trust_remote_code true`).")


BUNDLED_CODE_ALWAYS_NOTE = ("This model ships its own code, which localm does not run for this kind of model; it uses "
                            "transformers' own support for it instead. That may be why this failed.")


def with_bundled_code_note(model_path: str, err: Exception) -> Exception:
    """*err*, with a note added to its message when the failed model ran on transformers'
    classes instead of its own code: :data:`BUNDLED_CODE_NOTE` when the setting would change
    that (:func:`runs_without_its_own_code`), else :data:`BUNDLED_CODE_ALWAYS_NOTE`. Otherwise
    *err* itself. A failure for lack of memory has nothing to do with the code and is
    returned as it is."""
    text = str(err)
    if BUNDLED_CODE_NOTE in text or BUNDLED_CODE_ALWAYS_NOTE in text or "out of memory" in text.lower():
        return err
    if not uses_transformers_classes(model_path):
        return err
    note = BUNDLED_CODE_NOTE if runs_without_its_own_code(model_path) else BUNDLED_CODE_ALWAYS_NOTE
    try:
        noted = type(err)(f"{text} {note}")
    except TypeError:
        noted = RuntimeError(f"{text} {note}")
    noted.__cause__ = err
    return noted


def _check_custom_code_allowed(model_path: str) -> None:
    """Refuse, with an actionable message, a model that needs custom code when
    ``hf_trust_remote_code`` is off. No-op for an ordinary model, and for a model the
    installed transformers has its own classes for (:func:`runs_without_its_own_code`).

    Called at the TOP of load(), BEFORE spawning a child, so a refused model
    never pays the cost of spawning one. It needs no torch/transformers and
    nothing only the child can see, so it runs in the PARENT - the same
    placement as ``validate_tokenizer_json`` right below it in ``load()``. A
    torch-less GGUF-only build refuses identically.
    """
    if not _declares_custom_code(model_path):
        return
    if _trust_remote_code_enabled() or _has_transformers_support(model_path):
        return
    raise CustomCodeRefusedError(
        f"'{Path(model_path).name}' requires custom code: it asks to import and "
        "run Python bundled inside the model directory (auto_map). That is "
        "arbitrary code execution as the user running localm, so it is refused by "
        "default.\n"
        "If you trust the source of this model, turn on 'Allow model-bundled "
        "custom code' in Settings > Model, or run:\n"
        "  localm config hf_trust_remote_code true\n"
        "Only do that for a model you obtained from a source you trust.")


def _without_pip_advice(model_path: str, err: RuntimeError) -> RuntimeError:
    """*err* itself, or the load failure it reports re-worded for a localm user
    when it is a missing-package ImportError or tells the reader to run pip.
    An ImportError is always returned as a :class:`ModelRefusedError`, never a
    bare ``RuntimeError`` that the CLI reports as an unexpected error."""
    from localm.model_manager.missing_packages import (
        IMPORT_ERROR,
        rewrite_import_error,
        strip_pip_instructions,
    )
    name = Path(model_path).name
    text = str(err)
    sentence = rewrite_import_error(name, text, model_path)
    if sentence is not None:
        return ModelRefusedError(sentence)
    stripped = strip_pip_instructions(text)
    if stripped == " ".join(text.split()):
        return err
    if IMPORT_ERROR.search(text):
        return ModelRefusedError(f"{name} cannot be loaded: its own code stopped on an import "
                                 f"it needs. {stripped}")
    return type(err)(stripped)


def _check_format_supported(model_path: str) -> None:
    """Refuse a model folder in a format this backend cannot load (MLX-quantized
    weights, or a quantization only another runtime runs), with a sentence naming
    the format and an alternative. No-op for any other folder.

    Runs in the parent before a child is spawned and needs no torch or
    transformers."""
    from localm.model_manager.unsupported import hf_folder_refusal
    refusal = hf_folder_refusal(Path(model_path))
    if refusal is not None:
        raise UnsupportedModelRoleError(refusal)


def _load_notes(notes) -> list[str]:
    """The ``load_notes`` of the worker's load response as one-line strings;
    [] when absent or not a list."""
    if not isinstance(notes, list):
        return []
    from ._hf_fp8 import one_line
    return [one_line(n) for n in notes if isinstance(n, str) and n.strip()]


# Pairs sent to the worker in one rerank call, so each call stays inside its timeout.
_RERANK_PAIRS_PER_CALL = 16


class HFBackend(BaseBackend):
    """
    Parent-side handle to a HuggingFace-format model loaded in an isolated
    child process.

    Multimodal detection is automatic and per-capability: if the loaded
    processor exposes an ``image_processor``, images are handled; if it
    exposes a ``feature_extractor`` or ``audio_processor``, audio is handled.
    A message part whose media type the loaded model does not support is
    refused with a clear error instead of being dropped.
    """

    # An HF checkpoint may ship an image processor; whether this instance can
    # actually see images is only known after load().
    can_be_multimodal = True

    def __init__(self, model_path: str, device: Optional[str] = None,
                 task: str = "chat") -> None:
        self.model_path = str(Path(model_path).resolve())
        self._device = device      # None = auto-detect
        # The device the last load ran on ("cpu", "cuda", ...), or None.
        self.loaded_device: Optional[str] = None
        # "chat" for every ordinary model; "rerank" loads the checkpoint's
        # sequence-classification head so rerank() can score pairs.
        self._task = task
        # Head output names when the reranker's head has several; set by load().
        self.rerank_labels: list[str] = []
        # The isolated worker process holding the real model. None until load()
        # succeeds.
        self._runner: Optional[HFRunner] = None
        self._loaded = False
        # Cached from the child's load response; the real HFWorker lives in the
        # child and cannot be read live.
        self._supports_images = False
        self._supports_audio = False
        self._processor_error: Optional[str] = None
        self.effective_ctx_max: Optional[int] = None
        self.n_ctx_max: Optional[int] = None
        # Unloaded means True (unknown, load to find out). Unlike supports_images,
        # this is not gated on current liveness once known.
        self._can_embed = True

    @property
    def loaded(self) -> bool:
        """A backend whose isolated worker is GONE is not loaded, whatever
        ``_loaded`` says - mirrors ``GgufBackend.loaded`` exactly: the worker
        can die out from under this object on a timeout or a crash without any
        exception ever reaching a caller that would clear ``_loaded`` (a killed
        ``chat_stream`` generator raises ``GeneratorExit``, not a catchable
        error). Reporting the truth here is what makes
        ``Engine.chat_stream``/``Engine.embed``'s ``if not
        self._backend.loaded: self._backend.load()`` auto-reload actually fire,
        instead of calling straight into a dead runner."""
        if not self._loaded:
            return False
        is_alive = getattr(self._runner, "is_alive", None)
        return True if is_alive is None else bool(is_alive())

    @property
    def streams_waiting(self) -> int:
        """Generations queued behind one already running on the worker; 0 when
        the model is unloaded."""
        runner = self._runner
        return runner.streams_waiting if runner is not None else 0

    @property
    def supports_images(self) -> bool:
        """True once loaded with a working multimodal processor.

        Cached from the child's load response (self._supports_images): the real
        HFWorker instance lives in the isolated worker process, not here. Gated
        on ``loaded`` (a live worker check, mirroring
        ``GgufBackend.supports_images``), so a dead worker reports no vision
        rather than a stale cached True. The caller (routes/chat.py) reloads and
        rechecks when `not engine.loaded and engine.can_be_multimodal`, so this
        never strands a genuinely multimodal model and costs at most one extra
        reload."""
        return bool(self.loaded and self._supports_images)

    @property
    def supports_audio(self) -> bool:
        """True once loaded with a processor that takes audio, cached from the
        child's load response and gated on ``loaded`` like
        :attr:`supports_images`."""
        return bool(self.loaded and self._supports_audio)

    @property
    def can_embed(self) -> bool:
        """True only when the LOADED model is a GENUINE embedding model (an
        architectural fact about the checkpoint, computed once by the child
        right after load - see HFWorker.can_embed).

        NOT gated on current liveness, unlike supports_images above. The
        architectural fact does not change when the worker dies, so the cached
        value stays valid across a crash, and Engine.embed()'s own
        `not self._backend.loaded` check is what triggers the reload. Gating
        this on liveness would report False at Engine.embed()'s FIRST check -
        before the reload attempt ever runs - and permanently reroute a
        confirmed HF embedder to the dedicated on-device embedder."""
        return self._can_embed

    def unsupported_sampling(self, options: dict) -> list:
        """None: transformers applies min_p, and the worker adds a logits
        processor for the presence and frequency penalties."""
        return []

    @property
    def supports_raw_prompt(self) -> bool:
        """True: the text tokenizer takes a raw prompt."""
        return True

    @property
    def supports_grammar(self) -> bool:
        """True only when xgrammar (the optional ``[grammar]`` extra) is
        installed, because that package IS this backend's grammar support.

        Without it ``_grammar_processor`` in the worker logs a warning and
        returns no logits processor, so generation runs UNCONSTRAINED while the
        caller still gets a normal 200. Reporting True here regardless of the
        extra would hide that silent degrade behind an honest-looking capability
        flag.

        NOT gated on ``loaded``, unlike ``supports_images`` above: this is a
        fact about the INSTALL, not about the checkpoint or the worker, and the
        up-front request check in the chat routes runs before a model is
        necessarily loaded. Gating it on liveness would refuse a grammar request
        that the backend can serve perfectly well after the auto-reload.

        ``find_spec`` rather than a real import: importing xgrammar pulls in
        torch and costs seconds, and this runs on the event loop for every
        grammar request. The worker child runs the same interpreter out of the
        same environment, so importability here predicts importability there.
        """
        if getattr(self, "_grammar_unsupported", False):
            return False
        import importlib.util
        try:
            return importlib.util.find_spec("xgrammar") is not None
        except (ImportError, ValueError):
            # A broken or partial install: the parent package is missing or the
            # module has no spec. The child's own import would fail too.
            return False

    def validate_grammar(self, grammar: Optional[str], *, lazy: bool = False) -> None:
        """Refuse a LAZY grammar up front; defer everything else to the base.

        xgrammar - which IS this backend's grammar support, see
        :attr:`supports_grammar` - has no lazy/trigger mode at all. Its compiled
        matcher masks logits from the first token or not at all, so there is
        nothing to feed a trigger pattern to. That is a static fact about the
        library, not about the checkpoint, the install or the worker, so it is
        knowable HERE, in the parent, with no probe and no side effect - which is
        what the GGUF backend cannot do for its own lazy support (see
        ``BaseBackend.validate_grammar``).

        Without this refusal the worker drops the grammar and generates
        UNCONSTRAINED text behind a DEBUG line, so a caller that asked for
        constrained output gets a normal 200 it cannot tell from a
        grammar-conformant answer. Raising here happens before a byte of either
        the streaming or the non-streaming response is committed, so both paths
        get the identical status and the identical reason.

        NOT folded into the ``supports_grammar`` denial in the base: this backend
        may well support plain grammar (with the extra installed), and telling the
        caller to install an extra they already have would send them to fix the
        wrong thing. ``GRAMMAR_LAZY_UNSUPPORTED_MESSAGE`` names the lazy mode and
        offers the two recoveries that actually apply.
        """
        from .base import GRAMMAR_LAZY_UNSUPPORTED_MESSAGE, GrammarUnsupportedError
        super().validate_grammar(grammar, lazy=lazy)
        if grammar and lazy:
            raise GrammarUnsupportedError(GRAMMAR_LAZY_UNSUPPORTED_MESSAGE)

    # ------------------------------------------------------------------ #
    #  Load / unload                                                       #
    # ------------------------------------------------------------------ #

    def preflight(self) -> None:
        """The refusals decided before a worker is spawned: custom code the user has not
        trusted (auto_map), a folder format this backend cannot load (MLX, EXL2/EXL3,
        OpenVINO), a tokenizer.json regex pattern that fails the Oniguruma safety probe,
        a shard index whose weight_map points outside the model directory, and a device
        override that names no device."""
        _check_custom_code_allowed(self.model_path)
        _check_format_supported(self.model_path)
        from localm.inference.hf_tokenizer_safety import validate_tokenizer_json
        validate_tokenizer_json(self.model_path)
        from localm.inference.hf_shard_index_safety import validate_shard_index
        validate_shard_index(self.model_path)
        from ._hf_worker import _device_choice
        _device_choice(self._device)

    def load(self) -> None:
        self.preflight()

        self._runner = HFRunner()
        params = {"model_path": self.model_path, "device": self._device}
        if self._task != "chat":
            params["task"] = self._task
        if self._device in (None, "cuda"):
            from localm.discover import hf_gpu_order
            order = hf_gpu_order()
            if order:
                params["gpu_order"] = order
        try:
            meta = self._runner.spawn_and_load(params, timeout=self._load_timeout_seconds())
        except RuntimeError as e:
            plain = with_bundled_code_note(self.model_path, _without_pip_advice(self.model_path, e))
            if plain is e:
                raise
            raise plain from e
        self.rerank_labels = [str(n) for n in (meta.get("rerank_labels") or [])]
        device_name = meta.get("device")
        self.loaded_device = device_name if isinstance(device_name, str) else None
        self._supports_images = bool(meta.get("supports_images"))
        self._supports_audio = bool(meta.get("supports_audio"))
        self._processor_error = meta.get("processor_error")
        self._can_embed = bool(meta.get("can_embed", True))
        self.effective_ctx_max = meta.get("context_capacity")
        self.n_ctx_max = self.effective_ctx_max
        self._loaded = True
        logger.info("hf model ready: %s", Path(self.model_path).name)
        # Printed in the parent, not the child: the child's stdout inherits the
        # codepage the spawn gave it rather than the parent's console
        # configuration, and a rich/Unicode console.print from the child raises
        # UnicodeEncodeError.
        mm_note = " (multimodal)" if self._supports_images else ""
        device = meta.get("device") or "?"
        from rich.markup import escape
        for note in _load_notes(meta.get("load_notes")):
            console.print(f"[dim]  {escape(note)}[/dim]")
        console.print(f"[green]✓[/green] Model loaded{mm_note} (device: {device})")

    @staticmethod
    def _load_timeout_seconds() -> float:
        """Model-load timeout, from config (``hf_load_timeout_s``) or the
        generous built-in default. Mirrors ``GgufBackend._load_timeout_seconds``
        exactly: a stalled load has no safe "unmeasurable" fallback, so this
        always raises rather than silently reporting not-loaded. Configurable
        because HF loads read full-precision safetensors from disk (no
        quantized-mmap fast path), so a large checkpoint on slow storage can
        legitimately need longer than the built-in default."""
        from localm.config import load_config
        raw = load_config().get("hf_load_timeout_s")
        try:
            return float(raw or LOAD_TIMEOUT_DEFAULT)
        except (TypeError, ValueError):
            # A present-but-unparseable value is a misconfiguration, distinct from
            # the benign missing/empty case (None or 0 uses the default above).
            logger.warning("hf_load_timeout_s is set but not a valid number "
                           "(%r); using the default %.0fs", raw, LOAD_TIMEOUT_DEFAULT)
            return LOAD_TIMEOUT_DEFAULT

    @staticmethod
    def _first_token_timeout_seconds() -> float:
        """How long to wait for a reply's FIRST token
        (``hf_first_token_timeout_s``), as ``GgufBackend`` reads its own:
        ``math.inf`` for 0 or inside a ``base.no_stall_limits`` block."""
        from localm.inference.backends.base import stall_limit_seconds
        return stall_limit_seconds("hf_first_token_timeout_s", FIRST_TOKEN_TIMEOUT_DEFAULT)

    @staticmethod
    def _token_timeout_seconds() -> float:
        """The wait for each later token: ``math.inf`` inside a
        ``base.no_stall_limits`` block, else the runner's fixed ceiling."""
        import math

        from localm.inference.backends.base import stall_limits_apply

        from ._hf_runner import _STREAM_CHUNK_TIMEOUT
        return _STREAM_CHUNK_TIMEOUT if stall_limits_apply() else math.inf

    @staticmethod
    def _embed_timeout_seconds() -> float:
        """Bounded wait for one embed() RPC, from config
        (``hf_embed_timeout_s``) or the generous built-in default - see
        ``_hf_runner.EMBED_TIMEOUT_DEFAULT`` for why this is sized
        independently from both the GGUF simple-RPC bound and the dedicated
        embedder's own timeout."""
        from localm.config import load_config
        raw = load_config().get("hf_embed_timeout_s")
        try:
            return float(raw or EMBED_TIMEOUT_DEFAULT)
        except (TypeError, ValueError):
            logger.warning("hf_embed_timeout_s is set but not a valid number "
                           "(%r); using the default %.0fs", raw, EMBED_TIMEOUT_DEFAULT)
            return EMBED_TIMEOUT_DEFAULT

    @staticmethod
    def _embed_max_texts() -> int:
        """Max texts accepted in one embed() call, from config
        (``hf_embed_max_texts``) or the built-in default - see
        ``_hf_runner.EMBED_MAX_TEXTS_DEFAULT``."""
        from localm.config import load_config
        raw = load_config().get("hf_embed_max_texts")
        try:
            return int(raw or EMBED_MAX_TEXTS_DEFAULT)
        except (TypeError, ValueError):
            logger.warning("hf_embed_max_texts is set but not a valid number "
                           "(%r); using the default %d", raw, EMBED_MAX_TEXTS_DEFAULT)
            return EMBED_MAX_TEXTS_DEFAULT

    @staticmethod
    def _embed_max_chars() -> int:
        """Max total characters, summed across every text, accepted in one
        embed() call, from config (``hf_embed_max_chars``) or the built-in
        default - see ``_hf_runner.EMBED_MAX_CHARS_DEFAULT`` for why this
        exists."""
        from localm.config import load_config
        raw = load_config().get("hf_embed_max_chars")
        try:
            return int(raw or EMBED_MAX_CHARS_DEFAULT)
        except (TypeError, ValueError):
            logger.warning("hf_embed_max_chars is set but not a valid number "
                           "(%r); using the default %d", raw, EMBED_MAX_CHARS_DEFAULT)
            return EMBED_MAX_CHARS_DEFAULT

    def unload(self) -> None:
        # Ask the isolated worker to close cleanly, killing it if it does not exit
        # promptly. A no-op when the worker already crashed or was never spawned.
        if self._runner is not None:
            try:
                self._runner.shutdown()
            except Exception as e:
                # Teardown is best-effort: log a correlatable line and drop the
                # reference below rather than escalating to a hard failure.
                logger.debug("hf worker shutdown failed (%s); its process "
                             "may not be fully torn down", type(e).__name__)
        self._runner = None
        self._loaded = False

    # ------------------------------------------------------------------ #
    #  Tokenisation                                                        #
    # ------------------------------------------------------------------ #

    def count_tokens(self, text: str) -> int:
        """Return exact token count using the loaded model's tokenizer (an
        RPC to the isolated worker), or the chars/4 heuristic when the
        worker is busy streaming or the model is not loaded yet. Mirrors
        ``GgufBackend.count_tokens`` exactly."""
        if self.loaded and self._runner is not None:
            try:
                return self._runner.count_tokens(text)
            except RunnerBusy:
                logger.debug("hf count_tokens: worker busy with a live "
                             "stream; using the chars/4 estimate")
        return max(1, len(text) // 4)

    def count_messages_tokens_exact(self, messages: list[dict]) -> Optional[int]:
        """The token count of *messages* formatted with the tokenizer's chat
        template by the worker, queued behind a live generation when the worker
        is busy. None when the model is not loaded or the request fails
        (logged at DEBUG)."""
        if not (self.loaded and self._runner is not None):
            return None
        try:
            return self._runner.count_messages_tokens(messages, wait=True)
        except Exception as e:
            logger.debug("hf count_messages_tokens_exact failed (%s: %s)",
                         type(e).__name__, e)
            return None

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """Return exact token count of the structured messages formatted
        with the HF tokenizer/processor's chat template (an RPC), or the
        base heuristic when the worker is busy or not loaded. Mirrors
        ``GgufBackend.count_messages_tokens``'s shape."""
        if self.loaded and self._runner is not None:
            try:
                return self._runner.count_messages_tokens(messages)
            except RunnerBusy:
                logger.debug("hf count_messages_tokens: worker busy with a "
                             "live stream; using the base heuristic")
        return super().count_messages_tokens(messages)

    # ------------------------------------------------------------------ #
    #  Embeddings                                                          #
    # ------------------------------------------------------------------ #

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Return embedding vectors for *texts* via the isolated worker.
        Callers must gate on ``can_embed`` above: this is NOT a valid
        embedding path for a chat decoder (see HFWorker.embed's docstring) -
        Engine.embed routes those to the dedicated on-device embedder instead.
        """
        if self._runner is None or not self.loaded:
            raise RuntimeError("Model not loaded - call load() first")
        # Checked before the batch reaches self._runner, so a rejected request
        # never crosses into the isolated worker process. This is the only caller
        # of HFRunner.embed() in production, so it is the single enforcement point.
        max_texts = self._embed_max_texts()
        if len(texts) > max_texts:
            raise EmbedBatchTooLargeError(
                f"Too many texts in one /v1/embeddings request: {len(texts)} "
                f"(max {max_texts}). Split the batch across multiple requests.")
        max_chars = self._embed_max_chars()
        total_chars = sum(len(t) for t in texts)
        if total_chars > max_chars:
            raise EmbedBatchTooLargeError(
                f"/v1/embeddings request too large: {total_chars} characters "
                f"across {len(texts)} texts (max {max_chars}). Split the "
                f"batch across multiple requests.")
        return self._runner.embed(texts, timeout=self._embed_timeout_seconds())

    def rerank(self, pairs: list) -> list[dict]:
        """Score ``(query, document)`` pairs via the isolated worker. Each result
        is ``{"scores": [...], "tokens": N, "truncated": bool}`` (see
        ``HFWorker.rerank``). Requires a backend built with ``task="rerank"``."""
        if self._task != "rerank":
            raise RuntimeError("this backend was not loaded for reranking")
        if self._runner is None or not self.loaded:
            raise RuntimeError("Model not loaded - call load() first")
        out: list[dict] = []
        for start in range(0, len(pairs), _RERANK_PAIRS_PER_CALL):
            chunk = list(pairs[start:start + _RERANK_PAIRS_PER_CALL])
            out.extend(self._runner.rerank(chunk, timeout=self._embed_timeout_seconds()))
        return out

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
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        cache_prompt: bool = True,
        raw_prompt: Optional[str] = None,
    ) -> Iterator[str]:
        # This backend keeps no prompt cache, so cache_prompt changes nothing.
        # Checked before the loaded-state gate below and before touching
        # self._runner, so any caller gets a clean UnsupportedInputError for an
        # image against a text-only model rather than a not-loaded error.
        # supports_images is False whenever not self.loaded, so this fires pre-load
        # too.
        if messages_contain_image(messages) and not self.supports_images:
            raise UnsupportedInputError(
                image_unsupported_message(self._processor_error))
        # The same check for a LAZY grammar this backend cannot apply: xgrammar has
        # no trigger mode, so the worker would otherwise generate UNCONSTRAINED
        # text. Placed before the loaded-state gate and the runner, so any caller is
        # refused, including one that skipped the routes' up-front
        # validate_grammar and one whose model is not loaded yet.
        if grammar and grammar_lazy:
            from .base import GRAMMAR_LAZY_UNSUPPORTED_MESSAGE, GrammarUnsupportedError
            raise GrammarUnsupportedError(GRAMMAR_LAZY_UNSUPPORTED_MESSAGE)
        if grammar and getattr(self, "_grammar_unsupported", False):
            from .base import GrammarUnsupportedError
            raise GrammarUnsupportedError(
                "grammar constraints failed at generation time for this model "
                "(the xgrammar runtime raised), so a grammar request is refused")
        if self._runner is None or not self.loaded:
            raise RuntimeError("Model not loaded - call load() first")
        # The isolated worker computes a real finish_reason and reports it in the
        # done envelope, which HFRunner.chat_stream caches as
        # self._runner.last_done.
        self.last_finish_reason = "stop"
        extra: dict = {"thinking": thinking} if thinking is not None else {}
        for key, value in (("min_p", min_p), ("presence_penalty", presence_penalty),
                           ("frequency_penalty", frequency_penalty)):
            if value is not None:
                extra[key] = value
        if raw_prompt is not None:
            extra["raw_prompt"] = raw_prompt
        try:
            yield from self._runner.chat_stream(
                first_chunk_timeout=self._first_token_timeout_seconds(),
                chunk_timeout=self._token_timeout_seconds(),
                on_status=on_status,
                **extra,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                grammar=grammar,
                grammar_lazy=grammar_lazy,
                grammar_triggers=grammar_triggers,
                seed=seed,
            )
        except RuntimeError as e:
            noted = with_bundled_code_note(self.model_path, e)
            if noted is e:
                raise
            raise noted from e
        done = getattr(self._runner, "last_done", None) or {}
        self.last_finish_reason = done.get("finish_reason", "stop")
        if done.get("grammar_unsupported") and not getattr(self, "_grammar_unsupported", False):
            self._grammar_unsupported = True
            logger.warning("the grammar constraint failed during generation; this "
                           "reply is reported as failed and later grammar requests "
                           "to this model are refused")
            console.print(
                "[yellow]grammar constraints failed at generation time for this "
                "model (the xgrammar runtime raised); this reply is reported as "
                "failed and later grammar requests are refused.[/yellow]")
            if grammar:
                from .base import GRAMMAR_FAILED_THIS_REPLY_HF_MESSAGE, GrammarUnsupportedError
                raise GrammarUnsupportedError(GRAMMAR_FAILED_THIS_REPLY_HF_MESSAGE)
