# SPDX-License-Identifier: AGPL-3.0-or-later
"""
High-level LlamaCpp class - a pure-Python / ctypes replacement for the
llama-cpp-python ``Llama`` class.

Implements only the subset used by GgufBackend:
    llm = LlamaCpp(model_path, n_ctx=4096, n_gpu_layers=99, verbose=False)
    for chunk in llm.create_chat_completion(messages, max_tokens=1024,
                                             temperature=0.8, stream=True):
        token = chunk["choices"][0]["delta"]["content"]
"""

from __future__ import annotations

import codecs
import collections
import contextlib
import ctypes
import functools
import math
import os
import re
import statistics
import tempfile
import threading
import time
import uuid
from typing import (Any, Callable, Generator, Iterable, Iterator, Optional,
                    Sequence)

from localm.native_stdio import CapturedNativeStdio as _CapturedStdio  # noqa: F401
from localm.native_stdio import capture_native_stdio as _capture_stdio  # noqa: F401
from localm.inference import pretokenizer_guard
from localm.inference import samplers as sampler_table
from localm.inference.backends.base import ContextCapacityExceededError, PerThread
# Stop strings supplement llama_vocab_is_eog(); one definition for every backend.
from localm.inference.backends.base import STOP_STRINGS as _STOP_STRINGS
from localm.inference.backends.base import filtered_stream as _filtered_stream
from localm.inference.backends.base import (
    model_stop_strings, reply_opener_of, split_stop_strings, thinking_prompt)
from localm.kv_cache import (
    apply_kv_cache_type, context_refused_note, ggml_type_id, kv_bytes_for_type,
    refusal_status,
)
from localm.textguard import (
    content_spans_via_sentinels, cut_marks, map_untrusted_ranges, split_by_trust,
    untrusted_spans_of, whole_marks,
)

from . import _alloc_guard
from . import _api as api
from . import _diffusion
from . import _logtap
from ._chat_formats import render_known_family
from ._drafting import (
    SPEC_DRAFT, SPEC_MTP, SPEC_NGRAM, SPEC_OFF, DraftSource, MtpSource, counted_source,
    resolve_spec_source)
from ._ngram import NgramSource, ngram_draft_cap, ngram_rs_seq
from ._slots import CHECKPOINT_TAIL, CHECKPOINTS_MAX
from ._structs import (
    llama_token, LlamaChatMessage, LlamaBatch, LlamaModelTensorBuftOverride,
    set_use_mmap)


# Held by _quiet_stderr for its whole block, and by generation's
# dedup_native_stderr only while it redirects or restores fd 2. Lock order: a
# LlamaCpp's _gen_lock is taken before _stderr_lock, never after; no block that
# holds it contains a yield; it is not reentrant, so neither scope is entered
# inside a _quiet_stderr block. See
# test_close_during_a_suspended_grammar_generation_does_not_deadlock and
# test_abandoning_a_generation_during_close_restores_fd2_in_order.
_stderr_lock = threading.Lock()
_devnull_fd: Optional[int] = None

# Surfaced (as InvalidGrammarError) when the native GBNF parser rejects a grammar.
_INVALID_GRAMMAR_MSG = "invalid GBNF grammar (the native parser could not parse it)"


@contextlib.contextmanager
def _quiet_stderr(to_log: bool = True):
    """
    Redirect fd 2 (stderr) away from the terminal for the duration of the block.

    llama.cpp writes model-loading noise (create_tensor, llama_kv_cache,
    sched_reserve, …) directly via fprintf(stderr, …), bypassing Python's
    logging system entirely.  The only reliable way to silence it is to
    redirect the file descriptor at the OS level.

    In debug mode the stream goes into the debug log file instead of
    /dev/null - native abort messages (the reason for a hard crash) land
    there, which is the difference between a diagnosable crash and a
    silent one. With *to_log* False the stream goes to /dev/null even in
    debug mode, for a block whose native output can carry chat content.
    """
    global _devnull_fd
    with _stderr_lock:
        from localm.debuglog import native_stderr_target
        target_fd = native_stderr_target() if to_log else None
        should_close = False
        if target_fd is None:
            if _devnull_fd is None:
                _devnull_fd = os.open(os.devnull, os.O_WRONLY)
            target_fd = _devnull_fd
        else:
            should_close = True
        saved_fd = os.dup(2)
        os.dup2(target_fd, 2)
        if should_close:
            os.close(target_fd)
        try:
            yield
        finally:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)


def _without_grammar(output: str, grammar: str) -> str:
    """The grammar parser's *output* without the grammar source and without the
    piece of it an error message quotes: the message keeps its own words, and
    every other line stays."""
    source = grammar.replace("\r\n", "\n")
    start = output.find("error parsing grammar: ")
    if start >= 0:
        start += len("error parsing grammar: ")
        echoed = output.find("\n\n" + source, start)
        end = len(output) if echoed < 0 else echoed + 2 + len(source)
        what = re.split(r" at |['\"\n]", output[start:end], maxsplit=1)[0]
        output = output[:start] + what + output[end:]
    return output.replace(source, "<grammar>") if source else output


@contextlib.contextmanager
def _grammar_parse_stderr(grammar: str):
    """Context manager around a native parse of *grammar*: the parser's stderr
    (its error and the whole grammar source) is kept off the terminal. It is
    discarded unless ``debug_content_enabled()``; then the whole output is
    written as chat content (``debuglog.log_content``) and everything in it but
    the grammar text also reaches the debug log as it came. Takes
    ``_stderr_lock`` for the block."""
    from localm.debuglog import (debug_content_enabled, log_content,
                                 native_stderr_target)
    if not debug_content_enabled():
        with _quiet_stderr(to_log=False):
            yield
        return
    output = ""
    with _stderr_lock:
        with _capture_stderr(to_log=False) as captured:
            try:
                yield
            finally:
                output = captured._read()
    if not output.strip():
        return
    log_content("native grammar parser output:\n%s", output.strip())
    target = native_stderr_target()
    if target is not None:
        try:
            os.write(target, _without_grammar(output, grammar).encode("utf-8", "replace"))
        finally:
            os.close(target)


def _stderr_ctx_for_generate(verbose: bool):
    """Return the context manager used to wrap generation stderr:
    nullcontext when verbose is True, otherwise dedup_native_stderr with
    _stderr_lock as its swap lock, with or without a grammar."""
    if verbose:
        return contextlib.nullcontext
    from localm.debuglog import dedup_native_stderr
    return functools.partial(dedup_native_stderr, swap_lock=_stderr_lock)


# llama.cpp's own load-time report of where each backend's share of the model's
# weights ended up, e.g. "load_tensors:        ROCm0 model buffer size =   3.35 MiB"
# or "load_tensors:    ROCm_Host model buffer size =   3.20 MiB". This is the ONLY
# place that per-backend split is ever reported - llama.h exposes no API for it
# (no buffer/tensor-size introspection function is bound in _api.py, and none
# exists to bind), it is a printf inside llama.cpp's own model-loading code.
#
# The backend-name group must stay [A-Za-z0-9_]+, never \S+: this text comes from
# captured native stderr, which a hostile GGUF could in principle influence (an
# embedded string surfacing near a "load_tensors:" line), and \S+ is
# polynomial-time on adversarial input - a string with many "load_tensors:"
# restart points each failing to complete lets \S+ backtrack across the whole
# remaining text at every one. Every real backend name (ROCm0, ROCm_Host, CUDA0,
# CUDA_Host, Vulkan0, Metal, CPU, CPU_Mapped, ...) is plain
# alphanumeric/underscore, which shares no characters with "load_tensors:" (the
# colon) or the literal " model buffer size" (the leading space) that follows, so
# the class has a clean boundary and a failed attempt terminates immediately with
# no backtracking.
_MODEL_BUFFER_RE = re.compile(
    r"load_tensors:\s*([A-Za-z0-9_]+) model buffer size\s*=\s*([\d.]+)\s*MiB")

# llama.cpp's load-time report of how it reads the weights: "(load_mode = mmap)"
# on builds with the load_mode enum (builds that resolve AUTO print mmap or none
# instead), "(mmap = true)" on older ones. The value classes share no character
# with the closing ")", so a failed match ends without backtracking.
_LOAD_MODE_RE = re.compile(r"\(load_mode = ([a-z+]+)\)|\(mmap = (true|false)\)")
_MAPPED_LOAD_MODES = {"mmap": True, "mmap+mlock": True, "none": False,
                      "mlock": False, "dio": False}
_MMAP_UNSUPPORTED_TEXT = "mmap is not supported on this platform"


class _CapturedStderr:
    """Holder yielded by _capture_stderr; .tail() reads the captured native text."""

    def __init__(self, path: str) -> None:
        self._path = path

    def _read(self) -> str:
        try:
            with open(self._path, encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""

    def tail(self, max_chars: int = 1500) -> str:
        # Best-effort read of the captured native stderr (the OOM / no-backends /
        # bad-quant reason); never raise from a diagnostics helper.
        text = self._read().strip()
        return text[-max_chars:] if len(text) > max_chars else text

    def failure_detail(self, max_chars: int = 1500) -> str:
        """The captured native text of a failed model load, at most *max_chars*:
        the loader's own error lines (``error loading model`` and ``failed to
        load model``, the last three) first, then the last whole lines that
        came before them (the end of the last line when that alone is too long).
        Best-effort: "" when nothing was captured."""
        lines = [ln.strip() for ln in self._read().splitlines() if ln.strip()]
        cause = [ln for ln in lines
                 if "error loading model" in ln or "failed to load model" in ln]
        head = "\n".join(cause[-3:])[-max_chars:]
        room = max_chars - len(head) - 1
        context: list = []
        for ln in reversed([ln for ln in lines if ln not in cause]):
            if room < len(ln) + 1:
                if not context and room > 1:
                    context.append(ln[-(room - 1):])
                break
            context.append(ln)
            room -= len(ln) + 1
        return "\n".join(([head] if head else []) + context[::-1])

    def model_buffers(self) -> list:
        """Every ``load_tensors: <backend> model buffer size = N MiB`` line from
        the captured native load log, as ``[{"backend", "mib", "is_ram"}, ...]``.

        ``is_ram`` classifies llama.cpp/ggml's own backend naming: a bare "CPU"
        or "CPU_*" buffer, or any GPU backend's "*_Host" pinned-transfer buffer,
        is system RAM; a plain device name (ROCm0, CUDA0, Vulkan0, Metal, ...) is
        that device's VRAM. Best-effort: [] on any read failure, or when this
        llama.cpp build's output does not match (a future format change) - a
        caller must treat an empty list as "not reported", never as "0 bytes
        everywhere"."""
        out = []
        for m in _MODEL_BUFFER_RE.finditer(self._read()):
            name = m.group(1)
            out.append({
                "backend": name,
                "mib": float(m.group(2)),
                "is_ram": name == "CPU" or name.startswith("CPU_")
                          or name.endswith("_Host"),
            })
        return out

    def projector_notices(self) -> dict:
        """What the captured native projector load reported about itself:
        ``cpu`` (True when mtmd logged ``using CPU backend``) and
        ``min_tokens`` (the number from an ``--image-min-tokens N`` advice with
        N from 1 to 16384, else None)."""
        text = self._read()
        advised = _IMAGE_MIN_TOKENS_ADVICE.search(text)
        tokens = int(advised.group(1)) if advised else 0
        return {"cpu": "using CPU backend" in text,
                "min_tokens": tokens if 1 <= tokens <= 16384 else None}

    def mapped(self) -> Optional[bool]:
        """Whether the captured native load memory-mapped the model file: False
        when the log says mmap is not supported on this platform; else the
        last ``(load_mode = X)`` / ``(mmap = X)`` report when it names a mode
        (``auto`` names none); else True when a ``CPU_Mapped`` model buffer
        was reported; else None (not reported)."""
        text = self._read()
        if _MMAP_UNSUPPORTED_TEXT in text:
            return False
        reported = None
        for m in _LOAD_MODE_RE.finditer(text):
            if m.group(1) is not None:
                reported = _MAPPED_LOAD_MODES.get(m.group(1), reported)
            else:
                reported = m.group(2) == "true"
        if reported is not None:
            return reported
        if any(b["backend"] == "CPU_Mapped" for b in self.model_buffers()):
            return True
        return None


_IMAGE_MIN_TOKENS_ADVICE = re.compile(r"--image-min-tokens (\d{1,6})\b")


def _runtime_has_gpu_device() -> bool:
    """True when the runtime registers a non-CPU ggml device; when the device
    registry cannot be read, the runtime's own ``llama_supports_gpu_offload``
    answer."""
    from . import _loader
    present = _loader.has_gpu_device()
    if present is None:
        return api.llama_supports_gpu_offload()
    return present


def _apply_projector_notices(mt, notices: dict) -> None:
    """Act on what llama.cpp reported while loading the projector *mt*
    (``_CapturedStderr.projector_notices``): a warning when it encodes images on
    the CPU although the GPU was requested (*mt* is then marked as not on the
    GPU; the warning is skipped when the runtime registers no GPU device), and the minimum image tokens it advised, which *mt* is rebuilt with
    (:meth:`MtmdContext.apply_min_image_tokens`); a warning when the runtime's
    params layout does not allow that."""
    from localm.debuglog import logger
    if notices.get("cpu") and getattr(mt, "on_gpu", False):
        mt.on_gpu = False
        if _runtime_has_gpu_device():
            logger.warning(
                "mtmd: llama.cpp placed the vision projector on the CPU (CLIP using CPU "
                "backend) although the GPU was requested, so image encoding is much "
                "slower on large images.")
    tokens = notices.get("min_tokens")
    if not tokens:
        return
    if mt.apply_min_image_tokens(tokens):
        logger.info("mtmd: the vision projector now uses at least %d image tokens, as "
                    "llama.cpp requires for it", tokens)
    else:
        logger.warning(
            "mtmd: llama.cpp requires at least %d image tokens for this projector, but "
            "this runtime's parameter layout is not recognised, so localm could not "
            "apply it; locating things in images may be less accurate.", tokens)


_ADAPTER_LOG_LINE = re.compile(r"lora|adapter|fail|error|incorrect|mismatch", re.I)


def _adapter_failure_detail(log: str) -> str:
    """The lines of the native *log* that explain an adapter load failure: those
    naming the adapter, a failure or an error, else the last lines of the log.
    At most six lines."""
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    relevant = [line for line in lines if _ADAPTER_LOG_LINE.search(line)]
    return "\n".join((relevant or lines)[-6:])


@contextlib.contextmanager
def _capture_stderr(to_log: bool = True):
    """
    Redirect fd 2 (native stderr) into a temp file for the duration of the block
    so the load report is retainable even when chat output must stay clean:
    the failure reason (OOM / no-backends / bad-quant) on a NULL return, and the
    per-backend weight placement (see _MODEL_BUFFER_RE) on success.

    The temp file is removed when the block exits, so a caller that wants
    .tail()/.model_buffers() MUST read them from inside the ``with`` block, not
    after it - reading after exit silently returns "" / [].

    When debug mode is on and *to_log* is True, the full captured text is ALSO
    appended to the debug log before removal, matching _quiet_stderr's "debug mode sees the native
    stream" contract at its other call sites - this capture is the one span
    _quiet_stderr does not cover (see its docstring), so without this the load's
    own native report would be invisible even under LOCALM_DEBUG=1.
    """
    fd, path = tempfile.mkstemp(prefix="localm_load_", suffix=".log")
    saved_fd = os.dup(2)
    os.dup2(fd, 2)
    os.close(fd)
    try:
        yield _CapturedStderr(path)
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        from localm.debuglog import native_stderr_target
        target_fd = native_stderr_target() if to_log else None
        if target_fd is not None:
            try:
                with open(path, "rb") as src:
                    os.write(target_fd, src.read())
            except OSError:
                pass
            finally:
                os.close(target_fd)
        with contextlib.suppress(OSError):
            os.unlink(path)


# LLAMA_VOCAB_TYPE_BPE from llama.h
_VOCAB_TYPE_BPE = 2

# LLAMA_DEFAULT_SEED from llama.h
_DEFAULT_SEED = 0xFFFF_FFFF


def _make_chunk_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:12]


class _Tokenizer:
    """Thin wrapper for the vocab / tokenisation layer."""

    # The texts check() cuts input at; empty until a load reads them.
    _separators: tuple = ()
    _separators_untrusted: tuple = ()
    # Whether a text may be tokenised in chunks; False until a load decides.
    _chunkable: bool = False
    # Words of the chat template that stay one token without special-token parsing.
    _marks: tuple[str, ...] = ()

    def use_context(self, ctx_ptr: Any) -> None:
        """Tokenise against the context *ctx_ptr* from now on."""
        self._ctx = ctx_ptr

    def __init__(self, model_ptr: int, ctx_ptr: int) -> None:
        self._vocab = api.llama_model_get_vocab(model_ptr)
        self._ctx   = ctx_ptr
        # Read once per load, not per encode: the value cannot change while the
        # model is loaded, and encode() runs on every request.
        self._pre_type = pretokenizer_guard.read_pre_type(model_ptr, api)
        # Texts llama.cpp cuts the input at before the pre-tokenizer runs, read
        # only for a pre-tokenizer the guard bounds.
        if pretokenizer_guard.policy_for(self._pre_type) is not None:
            self._separators, self._separators_untrusted = (
                pretokenizer_guard.read_separators(self._vocab, api))
        # Cutting a text needs the special tokens known: without them a cut
        # could land beside one.
        self._chunkable = (
            pretokenizer_guard.can_split(self._pre_type)
            and bool(self._separators)
            and self._tokens_join_across_cuts(model_ptr))
        self._marks = self._read_marks(model_ptr)
        hazard = pretokenizer_guard.hazard_note(self._pre_type)
        if hazard is not None:
            from localm.debuglog import logger
            if self._chunkable:
                logger.info(
                    "tokenizer: this model declares tokenizer.ggml.pre=%r, whose "
                    "pre-tokenizer regex %s. Longer text is tokenised in parts.",
                    self._pre_type, hazard)
            else:
                logger.warning(
                    "tokenizer: this model declares tokenizer.ggml.pre=%r, whose "
                    "pre-tokenizer regex %s. Such input will be refused rather "
                    "than tokenised.", self._pre_type, hazard)

    def _read_marks(self, model_ptr) -> tuple[str, ...]:
        """``textguard.whole_marks`` of this model; none, logged, when they cannot be read."""
        try:
            return whole_marks(
                api.llama_model_chat_template(model_ptr) or "",
                lambda text: self._encode_segment(text, False, False),
                lambda ids: b"".join(map(self.token_to_piece_bytes, ids)).decode("utf-8", errors="replace"))
        except Exception as exc:
            from localm.debuglog import logger
            logger.warning(
                "tokenizer: the marks of this model could not be read (%s: %s); one in a "
                "file or a web page reaches the model as a mark", type(exc).__name__, exc)
            return ()

    def _tokens_join_across_cuts(self, model_ptr) -> bool:
        """True when tokenizing a text in consecutive chunks and joining the
        tokens gives the whole text's tokens: a BPE vocabulary that adds no end
        token and no space or metaspace at the start of each call. Anything else
        keeps the unchunked path."""
        try:
            if api.llama_vocab_type(self._vocab) != _VOCAB_TYPE_BPE:
                return False
            if api.llama_vocab_get_add_eos(self._vocab) is not False:
                return False
            if not api.has_model_meta_api():
                return False
            prefix = api.llama_model_meta_val_str(model_ptr, "tokenizer.ggml.add_space_prefix")
            scheme = api.llama_model_meta_val_str(
                model_ptr, "tokenizer.ggml.metaspace_prepend_scheme")
            return prefix in (None, "", "false") and scheme in (None, "", "never")
        except Exception as exc:
            from localm.debuglog import logger
            logger.warning(
                "tokenizer: could not tell whether long text can be tokenised in "
                "parts (%s: %s); it will be refused instead", type(exc).__name__, exc)
            return False

    def encode(self, text: str, add_bos: bool = True, untrusted_ranges=()) -> list[int]:
        """Tokenise *text*, parsing control tokens everywhere except untrusted ranges.

        *untrusted_ranges* are ``(start, end)`` character offsets into *text*
        holding content that came from outside. Those are tokenised with
        ``parse_special=False``, so a control token spelled inside them stays
        ordinary text and cannot forge a role boundary. Everything else, the
        chat template's own role markers included, keeps ``parse_special=True``.

        The native tokenizer keeps a user-defined token (``<think>`` and
        ``<tool_call>`` in Qwen's models) whole even then. Those the chat template
        uses (``_marks``) are cut in two there, so they are ordinary text too.

        With no ranges this issues the single call it always did, unless the
        model's pre-tokenizer cannot take the text in one piece: then the text is
        tokenised in chunks (see :meth:`_plan`) and the tokens joined.
        """
        plan = self._plan(text, untrusted_ranges)
        if not untrusted_ranges and len(plan) == 1:
            return self._encode_segment(text, add_bos, True)

        tokens: list[int] = []
        want_bos = add_bos
        for segment, parse_special in plan:
            if not segment:
                continue
            tokens.extend(self._encode_segment(segment, want_bos, parse_special))
            want_bos = False
        if want_bos and add_bos:
            return self._encode_segment(text, add_bos, True)
        return tokens

    def _plan(self, text: str, untrusted_ranges=()) -> list[tuple[str, bool]]:
        """``(chunk, parse_special)`` pairs to tokenize in order for *text*,
        each trust segment cut by :func:`pretokenizer_guard.plan_chunks` into
        chunks that join to the same tokens. Raises
        ``PretokenizerUnsafeInputError`` when a chunk is one the pre-tokenizer
        must not see."""
        if not untrusted_ranges:
            return [(c, True) for c in pretokenizer_guard.plan_chunks(
                self._pre_type, text, self._separators, chunkable=self._chunkable)]
        plan: list[tuple[str, bool]] = []
        for segment, is_untrusted in split_by_trust(text, untrusted_ranges):
            if not segment:
                continue
            seps = self._separators_untrusted if is_untrusted else self._separators
            for piece in cut_marks(segment, self._marks) if is_untrusted else [segment]:
                plan.extend((c, not is_untrusted) for c in pretokenizer_guard.plan_chunks(
                    self._pre_type, piece, seps, chunkable=self._chunkable))
        return plan

    def check(self, text: str, untrusted_ranges=()) -> None:
        """Raise ``PretokenizerUnsafeInputError`` when a piece of *text* that
        :meth:`encode` would hand the pre-tokenizer is one it must not see.
        Each trust segment is tokenized on its own, and is cut at the special
        tokens its ``parse_special`` setting lets llama.cpp recognise."""
        if pretokenizer_guard.policy_for(self._pre_type) is None:
            return
        if not untrusted_ranges:
            pretokenizer_guard.check_parts(self._pre_type, text, self._separators)
            return
        for segment, is_untrusted in split_by_trust(text, untrusted_ranges):
            if segment:
                pretokenizer_guard.check_parts(
                    self._pre_type, segment,
                    self._separators_untrusted if is_untrusted else self._separators)

    def _encode_segment(self, text: str, add_special: bool, parse_special: bool) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        # First call: find required size (returns negative if buffer too small)
        n_max = len(raw) + 128
        buf = (llama_token * n_max)()
        n = api.llama_tokenize(
            self._vocab, raw, len(raw), buf, n_max,
            add_special=add_special, parse_special=parse_special,
        )
        if n < 0:
            # buffer too small - reallocate and retry
            n_max = -n + 64
            buf = (llama_token * n_max)()
            n = api.llama_tokenize(
                self._vocab, raw, len(raw), buf, n_max,
                add_special=add_special, parse_special=parse_special,
            )
        if n < 0:
            raise RuntimeError(f"Tokenisation failed (returned {n})")
        return [buf[i] for i in range(n)]

    def token_to_piece_bytes(self, token: int) -> bytes:
        """Raw UTF-8 bytes of a single token, UNDECODED. A multibyte character
        can straddle two tokens, so callers that stream or join multiple tokens
        must accumulate bytes and decode the run as a whole (see ``detokenize``
        and ``_utf8_pieces``); decoding each token's bytes in isolation produces
        U+FFFD replacement characters at the split."""
        buf = ctypes.create_string_buffer(256)
        n = api.llama_token_to_piece(self._vocab, token, buf, 256, 0, True)
        if n < 0:
            buf = ctypes.create_string_buffer(-n + 4)
            n = api.llama_token_to_piece(self._vocab, token, buf, len(buf), 0, True)
            if n < 0:
                # The retry buffer is sized from the first call's answer, so a
                # correct runtime cannot land here; a still-negative n means the
                # decode genuinely failed. Slicing buf.raw[:n] with a negative n
                # would silently return garbage bytes instead.
                raise RuntimeError(
                    f"llama_token_to_piece failed for token {token} (returned {n})"
                )
        return buf.raw[:n]

    def token_to_piece(self, token: int) -> str:
        """Single token decoded to text. Safe for whole tokens; for multi-token
        runs use ``detokenize``/``_utf8_pieces`` so a character split across a
        token boundary is not mangled."""
        return self.token_to_piece_bytes(token).decode("utf-8", errors="replace")

    def is_eog(self, token: int) -> bool:
        return api.llama_vocab_is_eog(self._vocab, token)


def _until_stop_token(tokens: Iterator[int], stop_ids: frozenset) -> Iterator[int]:
    """*tokens* up to, not including, the first id in *stop_ids*."""
    for t in tokens:
        if t in stop_ids:
            return
        yield t


def _extract_text(content) -> str:
    """Return the plain-text portion of a message content field; "" for None."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "")
            for p in content
            if p.get("type") == "text"
        )
    return str(content)


def _format_chatml(messages: list[dict]) -> str:
    """Render messages as a ChatML-formatted prompt string (fallback)."""
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = _extract_text(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


_ENCODER_ROLE_LABELS = {"user": "User", "assistant": "Assistant", "tool": "Tool"}


def _encoder_message_text(message: dict) -> str:
    """The text an encoder-decoder prompt takes from one message: its text
    parts (``_extract_text``), "" for absent or None content."""
    return _extract_text(message.get("content") or "")


def _flatten_for_encoder(messages: list[dict]) -> str:
    """The single text an encoder-decoder model (T5) reads for *messages*.

    Such a model has no chat template. Each message becomes one line, in
    message order, and the lines are joined with a newline:

    * a system message: its text;
    * when the messages hold exactly one non-system message and it is a user
      message: that message's text, unchanged;
    * otherwise each non-system message: ``"<Label>: <text>"``, the label being
      ``User``, ``Assistant``, ``Tool``, or the role name capitalised, followed
      by a last line ``"Assistant:"``.

    Only the text parts of a content list are read.
    """
    turns = [m for m in messages if m.get("role", "user") != "system"]
    labelled = not (len(turns) == 1 and turns[0].get("role", "user") == "user")
    lines = []
    for message in messages:
        role = message.get("role", "user")
        text = _encoder_message_text(message)
        if role == "system" or not labelled:
            lines.append(text)
        else:
            label = _ENCODER_ROLE_LABELS.get(role, str(role).capitalize())
            lines.append(f"{label}: {text}")
    if labelled:
        lines.append(f"{_ENCODER_ROLE_LABELS['assistant']}:")
    return "\n".join(lines)


def _encoder_untrusted_ranges(messages: list[dict], prompt: str) -> tuple[tuple[int, int], ...]:
    """Untrusted character ranges of *prompt*, the ``_flatten_for_encoder``
    text of *messages*, in prompt coordinates. Empty when no message carries
    an annotation, and when the contents cannot be located exactly (logged)."""
    per_message = [untrusted_spans_of(m.get("content")) for m in messages]
    if not any(per_message):
        return ()
    contents = [_encoder_message_text(m) for m in messages]

    def render(sentinels):
        return _flatten_for_encoder(
            [dict(m, content=s) for m, s in zip(messages, sentinels, strict=True)])

    spans = content_spans_via_sentinels(contents, render, prompt)
    if spans is None:
        from localm.debuglog import logger
        logger.warning(
            "textguard: could not locate message content in the encoder prompt, "
            "so untrusted spans are tokenised with special-token parsing ON; "
            "only the text-level defang applies to this request")
        return ()
    return map_untrusted_ranges(spans, per_message)


def _warn_chatml_fallback(reason: str) -> None:
    """Log that a model's own chat template could not be used and generic ChatML
    was substituted.

    ``llama_chat_apply_template`` is not a real Jinja engine - it pattern-matches
    the model's template string against a fixed list of about 54 hardcoded
    signatures in llama.cpp's own ``llm_chat_apply_template`` and returns -1 for
    anything it does not recognize. A model whose real dialect is not among those
    - most non-mainstream VLMs, e.g. moondream2 - falls back to generic ChatML,
    feeding chat AND vision requests alike an out-of-distribution prompt the model
    was never fine-tuned on, which shows up as degenerate or hallucinated output.
    Surfacing it does not fix that model's output quality (the real fix is routing
    through llama.cpp's own full chat-template engine), but it stops the mismatch
    from being invisible."""
    from localm.debuglog import logger
    logger.warning(
        "chat template not recognized by llama.cpp's built-in matcher (%s) - "
        "falling back to a generic ChatML prompt this model may not "
        "understand; chat and vision output quality may be degraded", reason)


def _apply_model_template(model_ptr: ctypes.c_void_p, messages: list[dict],
                          thinking: Optional[bool] = None) -> tuple[str, Optional[str]]:
    """
    Format *messages* using the model's own embedded Jinja chat template.

    A template of a family listed in ``_chat_formats`` (Gemma 4, harmony,
    Qwen 4) is rendered by :func:`render_known_family`, with *thinking* (False:
    reply without reasoning, None: the template's default); any other goes
    through llama.cpp's ``llama_chat_apply_template``, which takes no
    *thinking*.

    Falls back to :func:`_format_chatml` if:
    * The model has no embedded template (``llama_model_chat_template`` returns None).
    * The template call fails for any reason.

    Returns ``(prompt, fallback_reason)``. *fallback_reason* is ``None`` on a
    normal templated render, or the reason ChatML was substituted instead
    (already passed to :func:`_warn_chatml_fallback` for the debug log). This
    function runs inside the isolated worker process and must never
    console.print (see check_hygiene.py's child-process list) - a caller that
    reaches a real generation request is responsible for propagating the
    reason to a channel visible without ``--debug`` once it is back in the
    parent process; see GgufBackend's ``_chatml_fallback`` latch in gguf.py.
    """
    prompt, reason = _render_template(model_ptr, messages, thinking)
    if reason:
        _warn_chatml_fallback(reason)
    return prompt, reason


def _render_template(model_ptr: ctypes.c_void_p, messages: list[dict],
                     thinking: Optional[bool] = None) -> tuple[str, Optional[str]]:
    """Render *messages* exactly as :func:`_apply_model_template` does, without logging.

    Returns ``(prompt, fallback_reason)``. Split out so the untrusted-span probe
    can render a second, sentinel-carrying message list without emitting a
    duplicate chat-template warning for the same request.
    """
    tmpl_str = api.llama_model_chat_template(model_ptr)
    if not tmpl_str:
        reason = "model has no embedded chat template"
        return _format_chatml(messages), reason

    # Families llama.cpp's built-in matcher does not recognise are rendered here.
    known = render_known_family(tmpl_str, [
        (_extract_text(m.get("role", "user")), _extract_text(m.get("content", "")))
        for m in messages], thinking)
    if known is not None:
        return known, None

    tmpl_bytes = tmpl_str.encode()

    # Build C-array of llama_chat_message structs
    n = len(messages)
    chat_arr = (LlamaChatMessage * n)()
    for i, msg in enumerate(messages):
        chat_arr[i].role    = _extract_text(msg.get("role", "user")).encode()
        chat_arr[i].content = _extract_text(msg.get("content", "")).encode()

    # First call with a small buffer to get the required size
    buf_size = sum(len(_extract_text(m.get("content", ""))) for m in messages) * 3 + 512
    buf = ctypes.create_string_buffer(buf_size)
    needed = api.llama_chat_apply_template(tmpl_bytes, chat_arr, n, True, buf, buf_size)

    if needed <= 0:
        # Template not supported (< 0) or it rendered nothing (== 0): an empty
        # prompt would silently generate from thin air - fall back
        reason = "embedded template not recognized/rendered nothing"
        return _format_chatml(messages), reason

    if needed > buf_size:
        # Reallocate and retry
        buf = ctypes.create_string_buffer(needed + 64)
        needed = api.llama_chat_apply_template(tmpl_bytes, chat_arr, n, True, buf, len(buf))
        if needed <= 0:
            # Same guard as above: a failed or empty render falls back
            reason = "embedded template not recognized/rendered nothing"
            return _format_chatml(messages), reason

    return buf.raw[:needed].decode("utf-8", errors="replace"), None


def _content_spans_in_prompt(
    model_ptr: ctypes.c_void_p,
    messages: list[dict],
    prompt: str,
    fallback_reason: Optional[str],
    thinking: Optional[bool] = None,
) -> Optional[list[tuple[int, int, int]]]:
    """Character ranges in *prompt* holding each message's content, or ``None``.

    Renders *messages* a second time, with the *thinking* *prompt* was rendered
    with, and every content replaced by a unique
    sentinel, then substitutes the real contents back into that skeleton and
    requires the result to equal *prompt*. The ranges are only returned when
    that equality holds, so a template that escapes, reorders, drops or
    duplicates content yields ``None`` rather than a wrong offset. Nothing is
    searched for inside the rendered output. A template that trims a content's
    surrounding whitespace (the built-in llama3 and gemma formatters) is
    located with the trimmed text; each item carries the number of leading
    characters stripped, see ``textguard.content_spans_via_sentinels``.
    """
    contents = [_extract_text(m.get("content", "")) for m in messages]

    def render(sentinels):
        probe = [dict(m, content=s) for m, s in zip(messages, sentinels, strict=True)]
        skeleton, probe_reason = _render_template(model_ptr, probe, thinking)
        if probe_reason != fallback_reason:
            return None
        return skeleton

    return content_spans_via_sentinels(contents, render, prompt)


def _untrusted_prompt_ranges(
    model_ptr: ctypes.c_void_p,
    messages: list[dict],
    prompt: str,
    fallback_reason: Optional[str],
    thinking: Optional[bool] = None,
) -> tuple[tuple[int, int], ...]:
    """Untrusted character ranges of *prompt*, in prompt coordinates.
    *thinking* is the setting *prompt* was rendered with.

    Empty when no message carries an annotation (the common case, which costs no
    extra render) and also when the spans cannot be located exactly, in which
    case the caller tokenises exactly as it did before this seam existed and a
    warning records that the stronger defence did not apply.
    """
    per_message = [untrusted_spans_of(m.get("content")) for m in messages]
    if not any(per_message):
        return ()

    spans = _content_spans_in_prompt(model_ptr, messages, prompt, fallback_reason, thinking)
    if spans is None:
        from localm.debuglog import logger
        logger.warning(
            "textguard: could not locate message content in the rendered prompt, "
            "so untrusted spans are tokenised with special-token parsing ON; "
            "only the text-level defang applies to this request")
        return ()

    return map_untrusted_ranges(spans, per_message)


# UTF-8-safe token-bytes -> text stream: a multibyte character is often emitted
# across two or more tokens, so its bytes straddle a token boundary. Decoding each
# token in isolation yields U+FFFD at the split (mid-word mojibake); an
# incremental decoder buffers an incomplete trailing sequence until the next
# token's bytes complete it.

def _after(first: str | Callable[[], str], pieces: Iterator[str],
           logprob_sink: Optional[list] = None) -> Iterator[str]:
    """*first* (when not empty), then every piece of *pieces*. A callable
    *first* is called after the first piece of *pieces* is taken (a generator
    that renders its prompt before its first piece has then rendered it).
    With *logprob_sink*, a record ``(first's bytes, None, ())`` is put at its
    start before *first* is yielded, ahead of the records of the tokens taken
    so far, so the records spell the text yielded."""
    if not callable(first):
        it, head, text = iter(pieces), None, first
    else:
        it = iter(pieces)
        head = next(it, None)
        text = first()
    if text:
        if logprob_sink is not None:
            logprob_sink.insert(0, (text.encode("utf-8"), None, ()))
        yield text
    if head is not None:
        yield head
    yield from it


def _utf8_pieces(token_bytes: Iterator[bytes]) -> Iterator[str]:
    """Decode a stream of per-token byte pieces into text, never splitting a
    multibyte UTF-8 character across a token boundary. A character whose bytes
    are not yet complete is held back until the following token supplies the
    rest; a genuinely truncated tail at end-of-stream surfaces as U+FFFD via the
    final flush rather than being silently dropped."""
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    for b in token_bytes:
        out = dec.decode(b)
        if out:
            yield out
    tail = dec.decode(b"", final=True)
    if tail:
        yield tail


# Internal-marker scrubbing: some finetunes emit training-format control markers
# as plain text - harmony channel tags (<|channel|>analysis ... <|message|>), the
# Gemma 4 turn/tool dialect (<|turn>model ... <turn|>, <|tool_call> ... <tool_call|>,
# <|"|> quote tokens), reserved vocab placeholders (<unused7>). These are model
# internals, not content, so chat output is ALWAYS scrubbed; debug mode
# (LOCALM_DEBUG) also writes the raw unscrubbed text to the debug log. Thinking-
# channel markers are not dropped but normalised to canonical <think> ... </think>.

# Marker scrubbing now lives in a shared module so every backend normalises the
# same way and the engine can apply it once for all of them. It is re-imported
# here (under the original private names) for the GGUF decode pipeline below; a
# second pass at the engine layer is idempotent.
from localm.textnorm import scrub_stream as _scrub_stream  # noqa: E402


# Suffix tokens are prefilled in chunks of this size (matches n_batch ceiling)
_PREFILL_CHUNK = 2048

# n_batch and n_ubatch of the MTP draft context, and the chunk size the draft
# cache is refilled in. Must stay above _MTP_QUEUED_ROWS_MAX + 1, the most rows
# one draft decode carries outside a refill.
_MTP_DRAFT_BATCH = 64

# Coarse decode-progress heartbeat: every N generated tokens, never per token
# (a per-token line would flood the shared debug log and the bug-report
# digest's benign-record budget - see debuglog.py's ring-buffer docstring).
# Logged at DEBUG, not INFO - unlike the boundary markers (prefill start/
# complete, decode entered, complete/aborted), this one recurs every N tokens
# for the life of a generation, and the always-on ring buffer is a fixed 400
# records shared with everything else the server logs; an INFO line here
# would be spent forever, evicting unrelated diagnostics. It still reaches
# the shared debug-log file once --debug is on. 50 gives several checkpoints
# even on a short reply while keeping a stalled or crashed generation
# localized to within ~50 tokens of decode time.
_DECODE_PROGRESS_INTERVAL = 50

# Draft tokens one MTP speculation step may propose, and the default.
MTP_DRAFT_TOKENS_MAX = 3
MTP_DRAFT_TOKENS_DEFAULT = 1


def mtp_rs_seq(default_n_rs_seq, draft_tokens) -> int:
    """The ``n_rs_seq`` an MTP-enabled context is created with: the runtime's
    own default, but at least 2 and at least the (clamped) draft-token count."""
    draft_max = max(1, min(int(draft_tokens), MTP_DRAFT_TOKENS_MAX))
    return max(int(default_n_rs_seq or 0), 2, draft_max)

# Accepted tokens queued for the draft cache before they are decoded on their own.
_MTP_QUEUED_ROWS_MAX = 32


# Speculation status of a diffusion language model, which never drafts.
_DIFFUSION_SPEC_STATUS = "diffusion-model"


class _DiffusionStopped(Exception):
    """The model is being unloaded under a running diffusion generation."""


def _ends_quietly_when_exclusive_cancelled(generator_method):
    """Wrap a generator method that enters ``SlotScheduler.exclusive``: when
    that wait is cancelled by the stream stop check, the method ends with no
    output and ``last_finish_reason`` "stop"."""
    from ._slots import ExclusiveCancelled

    @functools.wraps(generator_method)
    def wrapper(self, *args, **kwargs):
        try:
            yield from generator_method(self, *args, **kwargs)
        except ExclusiveCancelled:
            self.last_finish_reason = "stop"
    return wrapper


def _greedy_chain():
    """A sampler chain holding one greedy sampler; it reuses its candidate
    buffer from one sample to the next."""
    params = api.llama_sampler_chain_default_params()
    params.no_perf = True
    chain = api.llama_sampler_chain_init(params)
    api.llama_sampler_chain_add(chain, api.llama_sampler_init_greedy())
    return chain


class _DraftPacer:
    """Keeps MTP speculation on only while it is measured to cost less time per
    emitted token than decoding one token at a time.

    One per loaded model. ``record`` takes the seconds a step took and the
    tokens it made available; the last ``window`` speculative and plain steps
    are kept. The cost per token of speculating is the median seconds of a
    speculative step divided by the mean tokens one made available, and of
    plain decoding the median seconds of a plain step, so a single slow step
    does not decide anything and every accepted draft counts. While
    speculating, one step in every ``probe_every`` (every ``bootstrap_every``
    until there are ``min_samples`` plain figures) runs plain so the plain
    figure stays current. Each plain figure recorded while speculation costs
    at most ``clear_margin`` of the plain cost per token doubles that interval,
    up to ``max_probe_every``; any other plain figure sets it back to
    ``probe_every``. When both sides have ``min_samples`` figures and
    speculation is the slower one, ``speculate`` answers False for the next
    ``pause_steps`` steps, doubling on each consecutive pause up to
    ``max_pause_steps``; speculation is measured afresh after a pause.
    """

    def __init__(self, probe_every: int = 24, bootstrap_every: int = 3,
                 min_samples: int = 6, window: int = 16, pause_steps: int = 32,
                 max_pause_steps: int = 256, max_probe_every: int = 96,
                 clear_margin: float = 0.85) -> None:
        self.probe_every = probe_every
        self.max_probe_every = max(probe_every, max_probe_every)
        self.clear_margin = clear_margin
        self._probe_now = probe_every
        self.bootstrap_every = bootstrap_every
        self.min_samples = min_samples
        self.first_pause = pause_steps
        self.max_pause_steps = max_pause_steps
        self._spec = collections.deque(maxlen=window)         # seconds per speculative step
        self._spec_tokens = collections.deque(maxlen=window)  # tokens each one made available
        self._plain = collections.deque(maxlen=window)        # seconds per plain step
        self.pauses = 0
        self._since_plain = 0
        self._pause_left = 0
        self._pause_len = pause_steps

    @property
    def spec_cost(self) -> Optional[float]:
        """Seconds per token of recent speculative steps (median step time over
        mean tokens per step), or None."""
        if not self._spec:
            return None
        return statistics.median(self._spec) / statistics.fmean(self._spec_tokens)

    @property
    def plain_cost(self) -> Optional[float]:
        """Median seconds of recent plain one-token steps, or None."""
        return statistics.median(self._plain) if self._plain else None

    @property
    def n_spec(self) -> int:
        return len(self._spec)

    @property
    def n_plain(self) -> int:
        return len(self._plain)

    @property
    def paused(self) -> bool:
        """True while speculation is paused for being the slower path."""
        return self._pause_left > 0

    def speculate(self) -> bool:
        """Whether the next step should draft; consumes one paused step."""
        if self._pause_left > 0:
            self._pause_left -= 1
            if self._pause_left == 0:
                self._spec.clear()
                self._spec_tokens.clear()
            return False
        every = (self.bootstrap_every if self.n_plain < self.min_samples
                 else self._probe_now)
        if self._since_plain >= every - 1:
            self._since_plain = 0
            return False
        self._since_plain += 1
        return True

    def record(self, speculative: bool, seconds: float, tokens: int) -> None:
        """Account one step: *seconds* spent, *tokens* made available."""
        seconds = max(0.0, seconds)
        if speculative:
            self._spec.append(seconds)
            self._spec_tokens.append(max(1, tokens))
        else:
            self._plain.append(seconds / max(1, tokens))
            if self.n_spec >= self.min_samples and self.n_plain >= self.min_samples:
                spec, plain = self.spec_cost, self.plain_cost
                clear = (spec is not None and plain is not None
                         and spec <= plain * self.clear_margin)
                self._probe_now = (min(2 * self._probe_now, self.max_probe_every)
                                   if clear else self.probe_every)
        if (speculative and self.n_spec >= self.min_samples
                and self.n_plain >= self.min_samples):
            if self.spec_cost > self.plain_cost:
                self._probe_now = self.probe_every
                self._pause_left = self._pause_len
                self._pause_len = min(self._pause_len * 2, self.max_pause_steps)
                self.pauses += 1
            else:
                self._pause_len = self.first_pause


def _address(ptr) -> Optional[int]:
    """The integer address behind a ctypes pointer or array, or None for NULL."""
    if ptr is None:
        return None
    if isinstance(ptr, ctypes.Array):
        return ctypes.addressof(ptr)
    return ctypes.cast(ptr, ctypes.c_void_p).value or None


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    """Length of the longest common prefix of two token lists."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class _StateCheckpoint:
    """The recurrent part of one sequence's state after decoding ``tokens``."""

    __slots__ = ("tokens", "data")

    def __init__(self, tokens: list[int], data) -> None:
        self.tokens = tokens
        self.data = data


def newest_checkpoint(checkpoints: Iterable[_StateCheckpoint], prompt: list[int],
                      prefix: int) -> Optional[_StateCheckpoint]:
    """The checkpoint holding the most tokens, at most *prefix*, that are the
    start of *prompt*; None when there is none."""
    best = None
    for ck in checkpoints:
        n = len(ck.tokens)
        if 0 < n <= prefix and ck.tokens == prompt[:n] and (
                best is None or n > len(best.tokens)):
            best = ck
    return best


# A min_p that takes out only tokens whose probability is 0 or next to it, after an
# earlier stage ruled them out or a low temperature: typical and mirostat 1 compute
# the logarithm of every token's probability. See
# test_ruled_out_words_do_not_upset_typical_and_mirostat.
_NO_CHANCE = 1e-30


def _build_sampler(
    vocab: ctypes.c_void_p,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    min_p: float = 0.05,
    repeat_penalty: float = 1.0,
    seed: int = _DEFAULT_SEED,
    grammar: Optional[str] = None,
    grammar_lazy: bool = False,
    grammar_triggers: Optional[list[str]] = None,
    penalty_freq: float = 0.0,
    penalty_present: float = 0.0,
    samplers: Optional[dict[str, Any]] = None,
    history: Sequence[int] = (),
    window: int = 0,
) -> Any:
    """
    Construct a sampler chain:
        [DRY] → [top_n_sigma] → top_k → [typical] → top_p → min_p
        → [XTC] → temperature (plain or dynamic) → dist (or adaptive-p)
    With mirostat it is [DRY] → temperature → mirostat. Tokens with
    no chance at all are taken out ahead of typical and of mirostat.

    With *grammar* the result is a :class:`_GrammarSampler` holding that chain
    and the grammar sampler beside it; without one it is the bare chain. Sample
    either with :func:`_sample_token` and free it with :func:`_free_sampler`.
    On a runtime without :func:`_api.has_rejection_sampling`, and with
    adaptive-p, the grammar sampler is the chain's first stage instead and the
    bare chain is returned.
    With a penalty (``repeat_penalty != 1.0``, *penalty_freq*, *penalty_present*) it comes
    inside a :class:`_PenalizedSampler`: without one, models prone to looping repeat the
    same marker lines until max_tokens. For temperature ≤ 0 greedy sampling replaces the
    stochastic stages; penalties and DRY stay.

    Parameters
    ----------
    vocab:
        Vocabulary pointer from ``llama_model_get_vocab()``.  Required when
        *grammar* is provided; unused otherwise.
    grammar:
        GBNF grammar string.  When supplied, only token sequences that match
        this grammar at the current parse position are eligible for sampling.
        Pass ``None`` (the default) to skip grammar-constrained sampling.
    grammar_lazy:
        With *grammar_triggers*, generation stays UNCONSTRAINED until the
        output matches a trigger pattern; the grammar enforces from there
        (text-or-tool). When the runtime lacks the lazy export, or no
        triggers are given, the request is REFUSED with
        :class:`GrammarUnsupportedError` - a lazy request must never silently
        become a strict constraint (a strict grammar stalls thinking models),
        and it must never silently become NO constraint either (the caller is
        told the reply matches a grammar it was never sampled against).
    samplers:
        The optional samplers in use, as ``samplers.Resolution.values``: every
        value of each family in it. None or empty adds no stage. A family this
        runtime cannot run raises :class:`UnsupportedInputError`.
    history:
        The prompt's token ids. Without a grammar, DRY counts the last of them
        as said before.
    window:
        The context window in tokens, the most DRY looks back over.
    """
    from localm.inference.backends.base import (
        GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE,
        GRAMMAR_LAZY_RUNTIME_OLD_MESSAGE,
        GrammarUnsupportedError,
        InvalidGrammarError,
        UnsupportedInputError,
    )

    chain_params = api.llama_sampler_chain_default_params()
    chain_params.no_perf = True
    chain = api.llama_sampler_chain_init(chain_params)

    # Grammar sampler masks logits before any scoring stage touches them.
    # llama_sampler_init_grammar[_lazy_patterns] returns NULL (ctypes -> None) when
    # the native GBNF parser rejects the grammar. Adding that NULL to the chain
    # NULL-derefs at sample time (a native access violation): the GGUF backend
    # CATCHES that fault and latches _grammar_unsupported, silently stripping
    # grammar from EVERY later request (valid ones too) until reload - one bad
    # grammar poisoned the whole feature for all clients. So check the return and
    # raise a typed error the request path can turn into a clean 400, instead of
    # letting a malformed grammar reach the crash-and-latch path.
    if grammar and grammar_lazy:
        if grammar_triggers and api.has_lazy_grammar():
            with _grammar_parse_stderr(grammar):
                gsampler = api.llama_sampler_init_grammar_lazy_patterns(
                    vocab, grammar.encode(), b"root",
                    [t.encode() for t in grammar_triggers],
                )
            if gsampler is None:
                api.llama_sampler_free(chain)
                raise InvalidGrammarError(_INVALID_GRAMMAR_MSG)
        else:
            # REFUSE, do not drop. Dropping the grammar here would answer the
            # request with a normal 200 of unconstrained text that the caller had
            # every reason to believe was grammar-conformant - and the coder acts
            # on that reply by parsing it for tool calls. A typed refusal costs
            # the caller one clean 400 naming what to do instead
            # (http_server.py's _BACKEND_ERROR_STATUS maps
            # GrammarUnsupportedError -> 400; _runner.py carries the type across
            # the worker IPC as a tagged envelope so it does not degrade into the
            # worker-faulted RuntimeError that would evict the loaded model).
            #
            # Two DISTINCT messages because the two recoveries are opposite: the
            # caller fixes a missing trigger list by sending one, and can only fix
            # a build without the native export by dropping grammar_lazy. Reusing
            # one string here would also mis-latch the coder's session-wide
            # lazy-grammar disable - see GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE.
            #
            # `not grammar_triggers` is checked FIRST, mirroring the short-circuit
            # in the `if` above: with no triggers, has_lazy_grammar() was never
            # called, so this branch does not know whether the export exists and
            # must not imply one. A caller who is BOTH missing triggers AND on an
            # old build therefore learns it in two steps.
            #
            # Free the chain first, exactly like the two InvalidGrammarError arms:
            # nothing else owns it yet, so raising past it would leak the native
            # allocation on every refusal.
            api.llama_sampler_free(chain)
            raise GrammarUnsupportedError(
                GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE if not grammar_triggers
                else GRAMMAR_LAZY_RUNTIME_OLD_MESSAGE)
    elif grammar:
        with _grammar_parse_stderr(grammar):
            gsampler = api.llama_sampler_init_grammar(vocab, grammar.encode(), b"root")
        if gsampler is None:
            api.llama_sampler_free(chain)
            raise InvalidGrammarError(_INVALID_GRAMMAR_MSG)
    else:
        gsampler = None
    extra = samplers or {}
    # An adaptive-p sampler restarts its random numbers in a clone, and a grammar
    # beside the chain clones the chain for every token. See
    # test_adaptive_p_under_a_grammar_goes_on_with_its_random_numbers.
    beside = (gsampler is not None and api.has_rejection_sampling()
              and "adaptive_target" not in extra)
    if gsampler is not None and not beside:
        if not api.has_rejection_sampling():
            from localm.debuglog import logger
            logger.info("sampler: this llama build lacks %s; the grammar masks every "
                        "candidate token at each step",
                        ", ".join(api._REJECTION_SAMPLING_SYMBOLS))
        api.llama_sampler_chain_add(chain, gsampler)

    def _refuse(exc: Exception) -> Exception:
        api.llama_sampler_free(chain)
        if beside and gsampler is not None:
            api.llama_sampler_free(gsampler)
        return exc

    if extra:
        missing = [name for name in extra
                   if sampler_table.family_of(name) not in api.supported_samplers()]
        if missing:
            raise _refuse(UnsupportedInputError(sampler_table.runtime_refusal(missing)))

    repeat_active = bool(repeat_penalty) and repeat_penalty != 1.0
    penalized = repeat_active or penalty_freq != 0.0 or penalty_present != 0.0

    if "dry_multiplier" in extra:
        api.llama_sampler_chain_add(
            chain, _dry_sampler(vocab, extra, () if grammar else history, window))

    if temperature <= 0.0:
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_greedy())
    elif "mirostat" in extra:
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_temp(temperature))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_min_p(_NO_CHANCE, 1))
        tau, eta = extra["mirostat_tau"], extra["mirostat_eta"]
        api.llama_sampler_chain_add(chain, (
            api.llama_sampler_init_mirostat_v2(seed, tau, eta) if extra["mirostat"] == 2
            else api.llama_sampler_init_mirostat(
                api.llama_vocab_n_tokens(vocab), seed, tau, eta)))
    else:
        if "top_n_sigma" in extra:
            api.llama_sampler_chain_add(
                chain, api.llama_sampler_init_top_n_sigma(extra["top_n_sigma"]))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_top_k(top_k))
        if "typical_p" in extra:
            api.llama_sampler_chain_add(chain, api.llama_sampler_init_min_p(_NO_CHANCE, 1))
            api.llama_sampler_chain_add(
                chain, api.llama_sampler_init_typical(extra["typical_p"], 1))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_top_p(top_p, 1))
        api.llama_sampler_chain_add(chain, api.llama_sampler_init_min_p(min_p, 1))
        if "xtc_probability" in extra:
            api.llama_sampler_chain_add(chain, api.llama_sampler_init_xtc(
                extra["xtc_probability"], extra["xtc_threshold"], 1, seed))
        api.llama_sampler_chain_add(chain, (
            api.llama_sampler_init_temp_ext(temperature, extra["dynatemp_range"],
                                            extra["dynatemp_exponent"])
            if "dynatemp_range" in extra else api.llama_sampler_init_temp(temperature)))
        api.llama_sampler_chain_add(chain, (
            api.llama_sampler_init_adaptive_p(extra["adaptive_target"],
                                              extra["adaptive_decay"], seed)
            if "adaptive_target" in extra else api.llama_sampler_init_dist(seed)))

    sampler = _GrammarSampler(chain, gsampler) if beside else chain
    if penalized:
        return _PenalizedSampler(sampler, repeat_penalty if repeat_active else 1.0,
                                 penalty_freq, penalty_present)
    return sampler


class _PenalizedSampler:
    """The repetition, frequency and presence penalty in front of *inner*, a sampler chain or
    a :class:`_GrammarSampler`, on the last ``LAST`` tokens it picked. Gives the numbers of
    llama.cpp's own penalties stage, which looks up every token of the vocabulary: only the
    entries of the counted tokens in the logits row are changed for the pick, and put back
    after it. Owns *inner*; free with :func:`_free_sampler`. Not thread-safe."""

    __slots__ = ("inner", "_repeat", "_freq", "_present", "_last", "_counts")
    LAST = 64

    def __init__(self, inner: Any, repeat: float, freq: float, present: float) -> None:
        self.inner = inner
        self._repeat, self._freq, self._present = _f32(repeat) or 1e-45, _f32(freq), _f32(present)
        self._last: collections.deque = collections.deque()
        self._counts: collections.Counter = collections.Counter()

    def _penalized(self, logit: float, count: int) -> float:
        logit = _f32(logit * self._repeat if logit <= 0 else logit / self._repeat)
        return logit - _f32(_f32(count * self._freq) + self._present)

    def sample(self, ctx: Any, idx: int) -> int:
        """Sample and accept the next token from logits row *idx* of *ctx*."""
        row = api.llama_get_logits_ith(ctx, idx)
        before = [(token, row[token]) for token in self._counts]
        try:
            for token, logit in before:
                row[token] = self._penalized(logit, self._counts[token])
            picked = _sample_token(self.inner, ctx, idx)
        finally:
            for token, logit in before:
                row[token] = logit
        self._last.append(picked)
        self._counts[picked] += 1
        if len(self._last) > self.LAST:
            oldest = self._last.popleft()
            self._counts[oldest] -= 1
            if not self._counts[oldest]:
                del self._counts[oldest]
        return picked


def _f32(value: float) -> float:
    """*value* rounded to the 32-bit number llama.cpp computes with."""
    return ctypes.c_float(value).value


def _dry_sampler(vocab: Any, values: dict[str, Any], history: Sequence[int],
                 window: int) -> Any:
    """The DRY stage for *values* (the ``dry_*`` fields), told the last tokens of
    *history*. It looks back over at most *window* tokens, and over all of them
    for ``samplers.WHOLE_WINDOW``."""
    last_n = values["dry_penalty_last_n"]
    if last_n < 0 or last_n > window:
        last_n = window
    dry = api.llama_sampler_init_dry(
        vocab, values["dry_multiplier"], values["dry_base"], values["dry_allowed_length"],
        last_n, list(values["dry_sequence_breakers"]), window)
    for token in history[-last_n:] if last_n else ():
        api.llama_sampler_accept(dry, token)
    return dry


class _GrammarSampler:
    """A sampler chain with a grammar sampler kept beside it, sampled the way
    llama.cpp's own server samples a grammar request: the chain picks a token
    from the unmasked logits, the grammar checks that one token, and only a
    token the grammar refuses makes the grammar mask the whole vocabulary
    before the chain picks again from the same logits row.

    A lazy grammar that has not triggered accepts every token, as it does as a
    chain stage. Every returned token was accepted once by the chain and once
    by the grammar; a refused token reaches neither (the chain resumes from a
    clone taken before the pick). Owns both native samplers; free with
    :meth:`free`. Not thread-safe."""

    __slots__ = ("chain", "grammar", "_one", "_arr")

    def __init__(self, chain: Any, grammar: Any) -> None:
        from ._structs import LlamaTokenData, LlamaTokenDataArray
        self.chain = chain
        self.grammar = grammar
        self._one = LlamaTokenData()
        self._arr = LlamaTokenDataArray()

    def allows(self, token: int) -> bool:
        """Whether the grammar, in its current state, admits *token* next."""
        one, arr = self._one, self._arr
        one.id, one.logit, one.p = token, 1.0, 0.0
        arr.data = ctypes.pointer(one)
        arr.size, arr.selected, arr.sorted = 1, -1, False
        api.llama_sampler_apply(self.grammar, ctypes.byref(arr))
        return one.logit != float("-inf")

    def sample(self, ctx: Any, idx: int) -> int:
        """Sample and accept the next token from logits row *idx* of *ctx*.
        Raises what the native calls raise (OSError for a native fault)."""
        before = api.llama_sampler_clone(self.chain)
        try:
            token = api.llama_sampler_sample(self.chain, ctx, idx)
            if self.allows(token):
                api.llama_sampler_accept(self.grammar, token)
                return token
            params = api.llama_sampler_chain_default_params()
            params.no_perf = True
            masked = api.llama_sampler_chain_init(params)
            try:
                api.llama_sampler_chain_add(masked, self.grammar)
                api.llama_sampler_chain_add(masked, before)
                token = api.llama_sampler_sample(masked, ctx, idx)
            finally:
                # Detach both before the free; an index the chain does not hold returns NULL.
                api.llama_sampler_chain_remove(masked, 1)
                api.llama_sampler_chain_remove(masked, 0)
                api.llama_sampler_free(masked)
            self.chain, before = before, self.chain
            return token
        finally:
            api.llama_sampler_free(before)

    def free(self) -> None:
        try:
            api.llama_sampler_free(self.chain)
        finally:
            api.llama_sampler_free(self.grammar)


# Settled video memory readings: readings this far apart until the last
# _SETTLE_AGREE are within _SETTLE_BYTES of each other, at most _SETTLE_TRIES.
_SETTLE_AGREE = 3
_SETTLE_TRIES = 8
_SETTLE_GAP_S = 0.15
_SETTLE_BYTES = 64 * 1024 ** 2


def _settled(read, value, unsettled=min):
    """The latest of ``_SETTLE_AGREE`` readings in a row of *read* () whose
    *value* (reading -> int or None) are all within ``_SETTLE_BYTES`` of each
    other, reading ``_SETTLE_GAP_S`` apart, at most ``_SETTLE_TRIES`` times.
    A reading whose value is None is returned at once. When none settle, the
    reading *unsettled* (``min`` or ``max``) picks by value, logged at
    DEBUG."""
    import time
    seen = []
    while True:
        got = read()
        v = value(got)
        if v is None:
            return got
        seen.append((v, got))
        last = [s[0] for s in seen[-_SETTLE_AGREE:]]
        if len(last) == _SETTLE_AGREE and max(last) - min(last) <= _SETTLE_BYTES:
            return got
        if len(seen) >= _SETTLE_TRIES:
            from localm.debuglog import logger as _dbg
            _dbg.debug("video memory reading did not settle in %d readings (%s); taking "
                       "the %s", len(seen), ", ".join(str(s[0]) for s in seen),
                       unsettled.__name__)
            return unsettled(seen, key=lambda s: s[0])[1]
        time.sleep(_SETTLE_GAP_S)


def _paged_gpu_bytes(unsettled=min):
    """This process's video memory in shared system memory, without pinned
    host memory (``gpu_usage.process_paged_vram``, a ``PagedVram`` whose
    ``paged`` is None with the reason in ``why`` when it cannot be read),
    read settled (:func:`_settled` on ``paged``, *unsettled* choosing when
    it does not settle), or None on platforms other than Windows. Takes
    ``(_SETTLE_AGREE - 1) * _SETTLE_GAP_S`` or more when ``paged`` is read."""
    import sys
    if sys.platform != "win32":
        return None
    from localm.gpu_usage import process_paged_vram
    return _settled(process_paged_vram, lambda r: r.paged, unsettled)


def _other_processes_vram(unsettled=min) -> Optional[int]:
    """VRAM every other process holds on this process's adapters
    (``gpu_usage.other_processes_vram``), read settled (:func:`_settled`,
    *unsettled* choosing when it does not settle), or None when it cannot be
    read."""
    from localm.gpu_usage import other_processes_vram
    return _settled(other_processes_vram, lambda r: r, unsettled)



def _sample_token(sampler: Any, ctx: Any, idx: int) -> int:
    """Sample and accept the next token with a :func:`_build_sampler` result."""
    if isinstance(sampler, (_GrammarSampler, _PenalizedSampler)):
        return sampler.sample(ctx, idx)
    return api.llama_sampler_sample(sampler, ctx, idx)


def _free_sampler(sampler: Any) -> None:
    """Free a :func:`_build_sampler` result."""
    if isinstance(sampler, _PenalizedSampler):
        sampler = sampler.inner
    if isinstance(sampler, _GrammarSampler):
        sampler.free()
    else:
        api.llama_sampler_free(sampler)


# The exact, user-facing text for each way _apply_cpu_moe can decline to
# apply the override - a SINGLE source of truth read by both the (debug-log)
# caller inside the isolated child and the PARENT, which is the only process
# allowed to render it. Keyed by the same short reason string _apply_cpu_moe
# returns, so the parent-side renderer cannot drift from the child-side log line
# describing the identical fact.
MOE_SKIP_MESSAGES = {
    "no_experts": (
        "[yellow]  n_cpu_moe:[/yellow] this model has no experts (it is not a "
        "Mixture-of-Experts model), so the setting does nothing here. Loading "
        "normally."),
    "buffer_unresolved": (
        "[yellow]  n_cpu_moe:[/yellow] the CPU buffer type could not be "
        "resolved from this llama runtime, so MoE experts were NOT moved to "
        "system RAM. Loading normally instead."),
}


def _pin_check(host_bytes: Optional[int]) -> bool:
    """Whether a load that keeps *host_bytes* of weights in system RAM may leave
    all of them pinned, from the commit charge and the commit limit without
    page files read now (``_sizing.pin_host_weights``). Logs the ``pinning:``
    line at INFO, or at WARNING when a figure cannot be read, and then returns
    False. llama.cpp allocates a load's weight buffers in buffer-type name
    order (``ctx_key_comparator`` in llama-model-loader.h), so the plain CPU
    buffer is committed before the GPU's pinned host buffer."""
    from localm.debuglog import logger as _dbg
    from ._sizing import commit_charge_reading, pin_host_weights
    charge, limit = commit_charge_reading()
    pin, line = pin_host_weights(host_bytes, charge, limit)
    if pin is None:
        _dbg.warning(line)
        return False
    _dbg.info(line)
    return pin


def _unpin_host_weights(mp) -> None:
    """Put the weights a load keeps in system RAM in the plain CPU buffer:
    ``mp.no_host`` set and ``mp.use_extra_bufts`` cleared. A WARNING when the
    build has no ``no_host`` field, and the weights stay pinned."""
    if hasattr(mp, "no_host"):
        mp.no_host = True
        mp.use_extra_bufts = False
        return
    from localm.debuglog import logger as _dbg
    _dbg.warning("this llama.cpp build has no no_host load parameter; "
                 "weights held in system RAM stay pinned")


def _runtime_name() -> str:
    """The folder name of the llama.cpp runtime in use, or ``"unknown runtime"``."""
    from ._loader import runtime_binary_dir
    try:
        found = runtime_binary_dir()
    except Exception:
        found = None
    return found.name if found is not None else "unknown runtime"


def _probe_model_params(mp):
    """A copy of the load parameters *mp* for a metadata-only handle of the same
    model (``no_alloc``, no weights read, no progress callback), which keeps the
    load's devices, tensor split and expert placement; None when *mp* is not a
    native parameter struct."""
    if not isinstance(mp, ctypes.Structure):
        return None
    probe = type(mp).from_buffer_copy(mp)
    probe.no_alloc = True
    probe.progress_callback = None
    set_use_mmap(probe, False)
    return probe


def _apply_cpu_moe(mp, n_layers: int, model_path: str):
    """Keep the first *n_layers* layers' EXPERT weights in system RAM: in the
    GPU's pinned host buffer, llama.cpp's default, or in the plain CPU buffer
    when ``mp.no_host`` is set.

    Points ``mp.tensor_buft_overrides`` at a NULL-terminated override array and
    returns ``(keepalive, skip_reason)``: *keepalive* is the ``(array,
    patterns)`` pair that must stay alive across
    ``llama_model_load_from_file`` (ctypes does not own those strings), or
    ``None`` if the override could not be applied; *skip_reason* is ``None``
    on success, or a key into ``MOE_SKIP_MESSAGES`` naming why not.

    Runs inside the ISOLATED WORKER CHILD (this whole class is loaded only
    there - see the module docstring). A child must NEVER ``console.print``:
    its stdout is not the server's own console, and a call here garbles the
    parent's Rich spinner output mid-line. *This function only reports the
    FACT* - via ``skip_reason``, carried out through
    ``LlamaCpp.moe_skip_reason`` and ``GgufWorker.load()``'s returned metadata,
    the same channel this feature uses for the placement report (see
    ``GgufBackend._load_native()``, which renders
    ``MOE_SKIP_MESSAGES[skip_reason]`` from the PARENT). It still logs locally
    (``_dbg.info``/``.warning``) for the debug log.

    A skip is LOUD, never silent: the user asked for a specific placement, and
    quietly loading with a DIFFERENT one would report success for something that
    did not happen. The load still proceeds, because a normal load is a working
    load - the user just has to be TOLD it happened, and only the parent can
    tell them without garbling its own output."""
    from ._loader import cpu_buffer_type
    from localm.debuglog import logger as _dbg
    # The FUSED per-layer expert weights, as llama.cpp's converters name them:
    # blk.<i>.ffn_gate_exps / ffn_down_exps / ffn_up_exps. Only these move. The
    # router (ffn_gate_inp) and any SHARED expert stay wherever the layer
    # assignment put them: they are read for EVERY token and they are tiny, so
    # moving them to system RAM would cost per-token bandwidth for almost no
    # VRAM back.
    #
    # SINGLE SOURCE OF TRUTH, imported rather than redefined here: the VRAM
    # preflight (llamacpp/_sizing.py, via model_manager.gguf.gguf_moe_pinned_
    # expert_bytes) needs to know EXACTLY which tensors this pins, before the
    # load, to charge them correctly - a second, independently-maintained copy
    # of this pattern could silently disagree with what actually gets pinned
    # here.
    # A dense model has no expert tensors, so every pattern below would match
    # nothing and the setting would silently do nothing. Say so instead: a
    # control that appears to apply but cannot is a silent no-op.
    from localm.model_manager.gguf import (
        _MOE_TENSOR_PREFIX, _MOE_TENSOR_SUFFIX, gguf_expert_count)
    from pathlib import Path as _Path
    if gguf_expert_count(_Path(model_path)) == 0:
        _dbg.info("n_cpu_moe=%d ignored: %s reports no experts",
                  n_layers, model_path)
        return None, "no_experts"

    buft = cpu_buffer_type()
    if not buft:
        _dbg.warning("n_cpu_moe=%d requested but cpu_buffer_type() returned None; "
                     "loading without a tensor placement override", n_layers)
        return None, "buffer_unresolved"

    patterns = [(_MOE_TENSOR_PREFIX + str(i) + _MOE_TENSOR_SUFFIX).encode("ascii")
                for i in range(n_layers)]
    array = (LlamaModelTensorBuftOverride * (len(patterns) + 1))()
    for i, pattern in enumerate(patterns):
        array[i].pattern = pattern
        array[i].buft = buft
    # NULL-pattern sentinel: how the native side finds the end of the array.
    array[len(patterns)].pattern = None
    array[len(patterns)].buft = None
    mp.tensor_buft_overrides = ctypes.cast(array, ctypes.c_void_p)
    if getattr(mp, "no_host", False):
        _dbg.info("n_cpu_moe=%d: expert weights of layers 0-%d in system RAM, not pinned",
                  n_layers, n_layers - 1)
    else:
        _dbg.info("n_cpu_moe=%d: expert weights of layers 0-%d pinned to system RAM",
                  n_layers, n_layers - 1)
    return (array, patterns), None


class PrefillStopped(Exception):
    """A prompt decode stopped because the stop check of
    :meth:`LlamaCpp.stopping_decodes` asked it to."""


def _draft_layers_usable(model_path) -> bool:
    """False when the header of *model_path* declares draft layers the llama.cpp build in use
    has no MTP graph for (``_api.has_mtp_graph``)."""
    from pathlib import Path
    from localm.model_manager.gguf import gguf_nextn_predict_layers
    arch, layers = gguf_nextn_predict_layers(Path(model_path))
    return layers < 1 or bool(api.has_mtp_graph(arch, layers))


class LlamaCpp:
    """
    In-process GGUF inference backed by the native llama.dll.

    This is a drop-in replacement for ``llama_cpp.Llama`` for the subset of
    the API used by :class:`~localm.inference.backends.gguf.GgufBackend`.
    """

    # Class-level so it exists on instances built with object.__new__ (the test
    # helpers) as well as through __init__. Cleared the first time a rejected
    # draft's KV cell cannot be removed; speculation needs that rewind, so it
    # stays off for the rest of the model's life.
    _mtp_usable = True
    _mtp_ctx_ptr = None          # the MTP draft context, None until created
    _kv_cache_type: Optional[str] = None   # KV cache element type, None = f16
    _mtp_ctx_capacity = 0        # the draft context's own n_ctx, 0 until created
    _mtp_wants_h = False         # True once both contexts expose the next-n state
    mtp_active_this_call = False # whether THIS generation actually speculated
    mtp_call_status = ""         # why THIS generation stopped speculating, "" if it did not
    _mtp_draft_stale = False     # the draft cache missed tokens the main cache holds
    _mtp_draft_max = 1           # draft tokens one speculation step may propose
    _mtp_drafting = False        # THIS generation is still proposing drafts
    _mtp_backend_chain = None    # sampler chain attached to the draft context, or None
    mtp_drafted = 0              # draft tokens THIS generation sent to verification
    prompt_reused = 0            # prompt tokens the last single-sequence prefill kept in the KV cache
    moe_cache_bytes = 0          # VRAM every context gives the MoE expert cache, 0 when off
    _checkpoints_wanted: Optional[bool] = None   # lazy, see _state_checkpoints_wanted
    _checkpoints: Sequence[_StateCheckpoint] = ()   # state checkpoints of sequence 0, newest last
    mtp_accepted = 0             # how many of those the target model accepted
    mtp_steps = 0                # verification batches THIS generation decoded
    mtp_paused_steps = 0         # steps THIS generation ran plain because drafting was slower
    mtp_skipped = ""             # why THIS generation could not draft at all: "image" or ""
    _adapter_specs: Sequence[tuple[str, float]] = ()   # (path, scale) of each LoRA adapter this model loads
    _adapter_handles: Sequence[Any] = ()   # native handles of the loaded adapters, in the same order
    applied_adapters: Sequence[dict] = ()  # {"path", "scale"} of each adapter applied to the context
    is_encoder_decoder = False   # the model runs llama_encode before decoding (T5)
    encoder_input_limit = 0      # most tokens one llama_encode call takes, 0 unless encoder-decoder
    _draft_pacer = None          # _DraftPacer for this model, created on first use
    _source = None               # the DraftSource for this model, created on first use
    _spec_source_name = SPEC_MTP # the configured draft source: off, mtp, ngram or draft
    _spec_draft_max = 0          # draft tokens per step of an ngram or draft source, else 0
    _clock = staticmethod(time.perf_counter)
    _draft_pos = 0               # the draft cache holds positions [0, _draft_pos)
    _queued_tokens: tuple[int, ...] = ()  # tokens at _draft_pos.. not yet in the draft cache
    _queued_h = None             # their hidden-state rows, one per queued token
    _n_threads = None
    _pending_h = None            # the hidden state the next draft will read
    _pending_h_pos = -1          # the position whose hidden state _pending_h holds
    _h_buf = None                # reusable copy target for it
    _n_embd = 0                  # floats per next-n hidden-state row (n_embd_nextn)
    # The prompt the image path last evaluated into the KV cache, one
    # (key, n_pos) pair per unit: a text token id with n_pos 1, or a media
    # chunk's key with its n_pos. The reply decoded after it is not recorded.
    # None when the KV cache does not start with such a prompt.
    _vision_kv: Optional[list[tuple[object, int]]] = None
    # Diffusion language model state, set by _detect_diffusion() at load.
    is_diffusion = False
    architecture: Optional[str] = None
    _diffusion_mask = _diffusion.LLAMA_TOKEN_NULL
    _diffusion_shift_logits = True
    _diffusion_capacity = 0
    _diffusion_steps: Optional[int] = None
    _diffusion_max_tokens: Optional[int] = None
    # Parallel slots: the SlotScheduler decoding text replies together, or None
    # when the model runs one reply at a time (n_parallel 1).
    _slots = None
    n_parallel = 1               # sequences the context holds
    parallel_note = ""           # why fewer slots than requested, "" when none

    # Why the last generation ended: "stop", "length" or "error". With parallel
    # slots, the one that last ran on the calling thread.
    last_finish_reason = PerThread("stop", when=lambda llm: llm._slots is not None)

    @property
    def _cached_tokens(self) -> list[int]:
        """Tokens the text path holds in the KV cache.

        Assigning it also drops the image path's record (``_vision_kv``)."""
        return self._text_kv_tokens

    @_cached_tokens.setter
    def _cached_tokens(self, tokens: list[int]) -> None:
        self._text_kv_tokens = tokens
        self._vision_kv = None

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 99,
        verbose: bool = False,
        seed: int = _DEFAULT_SEED,
        n_threads: Optional[int] = None,
        n_ctx_max: Optional[int] = None,
        n_ctx_grow: int = 4096,
        mmproj_path: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        vram_check: Optional[Callable[[int, int], Optional[bool]]] = None,
        ram_check: Optional[Callable[[int, bool, int, int, bool], str]] = None,
        gpu_split_ratios: Optional[list] = None,
        n_cpu_moe: int = 0,
        mtp_enabled: bool = False,
        main_gpu: Optional[int] = None,
        gpu_devices: Optional[list] = None,
        mtp_draft_tokens: int = MTP_DRAFT_TOKENS_DEFAULT,
        spec_source: Optional[str] = None,
        spec_draft_tokens: Optional[int] = None,
        spec_draft_model: Optional[str] = None,
        spec_draft_gpu: bool = True,
        use_mmap: Optional[bool] = None,
        adapters: Optional[list[tuple[str, float]]] = None,
        diffusion_steps: Optional[int] = None,
        diffusion_max_tokens: Optional[int] = None,
        n_parallel: int = 1,
        kv_cache_type: Optional[str] = None,
        moe_cache_size: int = 0,
        no_host: bool = False,
        pin_check: bool = False,
        pin_host_bytes: Optional[int] = None,
        metadata_only: bool = False,
        n_ubatch: int = 0,
        **_ignored,
    ) -> None:
        self._n_ctx       = n_ctx
        # Most tokens of one micro batch of the main context; 0 = its n_batch.
        self._n_ubatch    = int(n_ubatch or 0)
        # Element type of every KV cache this model's contexts hold: a
        # localm.kv_cache.KV_CACHE_TYPES value, None for llama.cpp's default (f16).
        if kv_cache_type is not None:
            ggml_type_id(kv_cache_type)
        self._kv_cache_type = kv_cache_type
        self._diffusion_steps = diffusion_steps
        self._diffusion_max_tokens = diffusion_max_tokens
        # spec_source names the draft source (off, mtp, ngram, draft); None
        # follows mtp_enabled. MTP is enabled exactly when the source is mtp.
        # spec_draft_model is the draft GGUF's path for the draft source;
        # spec_draft_gpu False loads it on the CPU.
        self._spec_source_name = resolve_spec_source(spec_source, mtp_enabled)
        self._mtp_enabled = self._spec_source_name == SPEC_MTP
        self._main_gpu_arg = main_gpu
        self._gpu_split_ratios_arg = gpu_split_ratios
        self._adapter_specs = [(str(p), float(s)) for p, s in (adapters or [])]
        self._adapter_handles = []
        self.applied_adapters = []
        self._mtp_draft_max = max(1, min(int(mtp_draft_tokens), MTP_DRAFT_TOKENS_MAX))
        self._n_threads = n_threads
        # Optional preflight consulted by _prefill_fresh_context() before
        # (re)creating a BIGGER context (conversation growth, not just the
        # initial load already guarded by the caller's own preflight). Called
        # with (target_n_ctx, current_ctx_capacity); returns True to keep the KV
        # cache in VRAM, False to place it in system RAM (a degrade, never an
        # abort), or None when VRAM is unmeasurable (keep the default). None (the
        # attribute) = no check (only a NULL-pointer check on the result after).
        self._vram_check  = vram_check
        # Asked by every context recreate before the live context is freed, with
        # (target_n_ctx, offload_kqv, carried_tokens, current_ctx, current_offload_kqv):
        # "fits", "fits_without_carry" (recreate without carrying the cache) or
        # "no" (refused with ContextCapacityExceededError). None = not asked.
        self._ram_check   = ram_check
        # Dynamic context window: starts at n_ctx, grows in n_ctx_grow steps
        # up to n_ctx_max when a conversation outgrows it. None/0 = unlimited
        # (the pre-dynamic behaviour: grow exactly as far as needed).
        # An explicitly requested base larger than the ceiling wins - the
        # user asked for it, the cap only governs automatic growth.
        self._n_ctx_max   = max(n_ctx_max, n_ctx) if n_ctx_max else None
        self._n_ctx_grow  = max(256, n_ctx_grow)
        self._seed        = seed
        self._verbose     = verbose
        # Bytes of the device compute buffers llama.cpp logged for the live
        # context (None until one was parsed), and the measured buffers of
        # contexts not yet created, by cells (measure_compute_buffer).
        self._compute_bytes: Optional[int] = None
        self._compute_measured: Optional[dict] = {}
        self._compute_unparsed_warned = False
        self._model_ptr   = None   # type: ignore[assignment]
        self._ctx_ptr     = None   # type: ignore[assignment]
        self._mtp_ctx_ptr = None   # Multi-Token Prediction draft context
        self.supports_mtp = False  # True when MTP heads and draft context are active
        self.mtp_status   = "not-initialised"  # short token: why MTP is or is not active
        self._mtp_usable = True
        self._mtp_wants_h = False   # True once both contexts expose the next-n state
        self._pending_h   = None    # the hidden state the next draft will read
        self._pending_h_pos = -1    # the position whose hidden state _pending_h holds
        self._h_buf       = None    # reusable copy target for it
        self._n_embd      = 0
        self._draft_pos   = 0       # the draft cache holds positions [0, _draft_pos)
        self._queued_tokens = []    # tokens at _draft_pos.. not yet in the draft cache
        self._mmproj_path = mmproj_path
        self._model_path  = model_path
        self._mtmd        = None   # MtmdContext (vision) when an mmproj is loaded
        self._tokenizer   = None   # type: ignore[assignment]
        # Serialize native calls (prefill/decode/free) against unload. Without
        # this, an unload on another thread can llama_free the context between
        # the generator's None-check and its next native call - a use-after-
        # free that crashes the GPU driver. The decode loop holds _gen_lock
        # around each native step; close()/_free_native take it too, after
        # setting _stop so an in-flight generation bails at its next step.
        # Lock order: _gen_lock before the module-level _stderr_lock, and
        # before the slot scheduler's _cond (_slots.SlotScheduler).
        # _gen_lock is held around native calls, never across a yield.
        self._gen_lock    = threading.RLock()
        self._stop        = threading.Event()
        self._inference_lock = threading.Lock()
        # Persistent KV cache bookkeeping (prefix reuse across calls)
        self._cached_tokens: list[int] = []   # tokens currently in the KV cache
        self._ctx_capacity  = n_ctx           # n_ctx of the live context
        # Where the live context's KV cache actually lives: True = VRAM (offload_kqv),
        # False = system RAM (a prior grow found VRAM too tight). The initial context
        # below is created with offload_kqv=True. _prefill_fresh_context updates this,
        # and GgufBackend._check_context_fit reads it so a further grow charges the KV
        # correctly (full target vs net delta) - otherwise a RAM-resident KV would be
        # under-charged and wrongly flipped back to VRAM, overflowing and aborting.
        self._offload_kqv   = True
        # Cells of a context created with the KV cache in system RAM after the
        # previous one held it in VRAM, until take_kv_ram_notice() reads it.
        self._kv_ram_notice: Optional[int] = None
        self._kv_supported: Optional[bool] = None   # lazy llama_memory_* probe
        self._checkpoints_wanted = None
        self._checkpoints = []
        # Non-None once _apply_model_template has had to substitute a generic
        # ChatML prompt because this model's own embedded template could not
        # be used (RAG-VISION-1). Sticky for the life of this instance - the
        # underlying template never changes for a loaded model. Read by
        # GgufWorker (via the "done" envelope) so the PARENT process can
        # surface the degrade once, outside --debug (see gguf.py).
        self.chat_template_fallback_reason: Optional[str] = None

        # --- load model ---
        mp = api.llama_model_default_params()
        mp.n_gpu_layers = n_gpu_layers
        if hasattr(mp, "load_mtp") and self._mtp_enabled:
            mp.load_mtp = _draft_layers_usable(model_path)
        # no_host keeps weights held in system RAM out of the GPU backend's
        # pinned host buffer; unset (False) is llama.cpp's default, pinned.
        if no_host:
            from localm.debuglog import logger
            if hasattr(mp, "no_host"):
                mp.no_host = True
                logger.info("Loading with host weights unpinned "
                            "(gguf_unpin_host_weights is on)")
            else:
                logger.warning("gguf_unpin_host_weights is on but this llama.cpp "
                               "build has no no_host load parameter; weights stay pinned")
        # use_mmap True or False forces that load mode; None keeps the build's
        # default (mmap on every device that supports it).
        if use_mmap is not None:
            # Newer builds replaced use_mmap/use_mlock/use_direct_io with a
            # single load_mode enum at a DIFFERENT offset; set_use_mmap writes
            # whichever this build has. Assigning mp.use_mmap directly would
            # land in check_tensors on those builds - same size, no error.
            set_use_mmap(mp, bool(use_mmap))
        # Multi-GPU: honour the configured main_gpu_index (validated against
        # the devices actually visible right now), or the parent's main_gpu in
        # llama.cpp's device numbering when given; leaves the native default
        # (device 0) untouched when unset. See discover.apply_main_gpu.
        from localm.discover import apply_gpu_devices, apply_gpu_split, apply_main_gpu
        # n_gpu_layers 0: an empty device list, so neither the model nor its
        # contexts get a GPU backend and llama.cpp's op offload cannot send a
        # prompt batch's matmuls to a GPU. The vision projector and a draft
        # model stay on the CPU too. See test_a_cpu_only_load_gets_no_gpu_device.
        self._cpu_only = n_gpu_layers == 0
        self._gpu_devices_arg = (list(gpu_devices) if gpu_devices and not self._cpu_only
                                 else None)
        _no_devices = (ctypes.c_void_p * 1)(None)
        if self._cpu_only:
            mp.devices = ctypes.cast(_no_devices, ctypes.c_void_p).value
            _tensor_split_keepalive = None
            self._main_gpu_index = 0
        elif self._gpu_devices_arg:
            # The parent's placement over 2+ GPUs: exactly those devices, in
            # its order, with its layer counts. The returned arrays must stay
            # alive through llama_model_load_from_file below.
            _tensor_split_keepalive = apply_gpu_devices(mp, self._gpu_devices_arg)
            # The vision projector goes on main_gpu (a slot in llama.cpp's
            # device list) when the parent gives one, else on the last device.
            self._main_gpu_index = int(main_gpu if main_gpu is not None
                                       else self._gpu_devices_arg[-1]["slot"])
        else:
            if main_gpu is not None:
                apply_main_gpu(mp, slot=main_gpu)
            else:
                apply_main_gpu(mp)
            # Multi-GPU tensor-split: spreads the model across 2+ configured
            # devices when gpu_split_indices is set, or loads it on the one device
            # a 1-entry ratios mapping from the parent names (see
            # discover.apply_gpu_split).
            # gpu_split_ratios carries the PARENT's already-resolved effective
            # ratios (auto free-VRAM-proportional distribution,
            # discover.resolve_auto_split_ratios) into this isolated worker, which
            # must not probe for them itself - see that function's docstring.
            # The returned buffer must stay alive through llama_model_load_from_file
            # below - it is read once at load time, not held as a live pointer.
            _tensor_split_keepalive = apply_gpu_split(
                mp, ratios_override=gpu_split_ratios)
            # Read AFTER apply_gpu_split, which is what makes this value meaningful:
            # it forces main_gpu inside the configured split set (substituting the
            # first split device, with a warning, when the configured main_gpu_index
            # is not one of them). So this is the load's RESOLVED primary device, not
            # the raw config value. The vision projector follows it (below) so it does
            # not land on a card the user's split excludes.
            self._main_gpu_index = int(mp.main_gpu)

        # MoE expert placement (opt-in, n_cpu_moe > 0): keep the EXPERT weights of
        # the first N layers in system RAM while everything else follows the normal
        # layer assignment. This is llama.cpp's own --n-cpu-moe, driven through
        # llama_model_params.tensor_buft_overrides.
        #
        # It buys VRAM FOOTPRINT, not throughput. On a 64-expert/8-active MoE at
        # MATCHED VRAM it is throughput-neutral, but it reaches a given speed in
        # far less VRAM. Sparsity already applies under layer offload too (a
        # CPU-resident layer's experts are still only 8-of-64 read per token), so
        # the throughput is a wash and this stays default-off: a footprint dial,
        # not a free speed-up.
        #
        # The array must stay alive across llama_model_load_from_file - it is read
        # at load time, exactly like tensor_split above - and every `pattern` bytes
        # object with it, hence keeping the list, not just the array.
        self._moe_override_keepalive = None
        # Why the override did not apply (a key into MOE_SKIP_MESSAGES), or
        # None on success / when n_cpu_moe was never requested - carried out
        # to the parent (GgufWorker.load()'s returned metadata), which is the
        # only process allowed to render it. See _apply_cpu_moe's own
        # docstring for why this cannot be a console.print here. The CALL
        # itself moved below, inside the merged native-call scope - see that
        # scope's own comment for why.
        self.moe_skip_reason: Optional[str] = None

        # Preemptive model switching: wire llama.cpp's native load-progress
        # callback so a load can be ABORTED mid-flight. The callback returns false
        # once `cancel_event` is set, at which point llama_model_load_from_file
        # stops and returns NULL - so a model the user has already switched away
        # from does not run its (slow) load to completion. Keep the CFUNCTYPE
        # object alive on self for the whole load span; ctypes would otherwise GC
        # it and the native side would call freed memory. The callback must NEVER
        # raise: a Python exception inside a ctypes callback is reported as a
        # false return, which would abort a load we did not mean to cancel - so it
        # is fully guarded and defaults to "continue" (return True).
        self._cancel_event = cancel_event
        self._load_progress_cb = None   # keep-alive ref for the native callback
        from ._mapped_pages import load_releaser
        from ._structs import get_use_mlock
        releaser = load_releaser(model_path, use_mmap=use_mmap, gpu_layers=n_gpu_layers,
                                 mlock=get_use_mlock(mp))
        self.load_releaser = releaser
        if cancel_event is not None or releaser is not None:
            # _progress is DISCARDED: it looks like a ready-made load percentage
            # and it is not one. The VALUE is well-behaved - 0.0 -> 1.0, strictly
            # increasing - but the TIMING is unusable, because the count is
            # per-TENSOR, not per-unit-time: the same number of calls fires for a
            # 0.5B and a 7B regardless of whether the load took one second or
            # thirteen, and most of a load elapses BEFORE the first call. Rendering
            # it as a bar would sit dead for most of the wait and then flash
            # 0->100%, claiming what it does not know. If load progress is wanted,
            # report a PHASE over _runner.py's non-terminal "progress" envelope; a
            # percentage is only meaningful INSIDE the tensor-upload phase and must
            # be labelled as such.
            @ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_float, ctypes.c_void_p)
            def _load_progress(progress, _user_data, _ev=cancel_event, _rel=releaser):
                try:
                    if _rel is not None:
                        _rel.step(float(progress))
                    return _ev is None or not _ev.is_set()
                except Exception:
                    return True
            self._load_progress_cb = _load_progress
            mp.progress_callback = ctypes.cast(_load_progress, ctypes.c_void_p)

        # ONE CONTIGUOUS scope for the whole native-call span, from backend init
        # through the model load. A separate _quiet_stderr() scope around
        # llama_backend_init() would leave a gap over this span's Python-only
        # setup (GPU split/main_gpu, and _apply_cpu_moe) where fd 2 is back to
        # whatever the CHILD inherited from the PARENT at spawn, i.e. the SAME
        # terminal the parent's Rich load spinner renders to. With one scope,
        # nothing between llama_backend_init() and llama_model_load_from_file()
        # can reach fd 2 unredirected. Including the Python-only setup calls is
        # safe - none of them writes to fd 2 (apply_main_gpu/apply_gpu_split's
        # only native call, llama_max_devices(), is a compile-time-constant
        # getter, not a device probe).
        #
        # THAT ALONE IS NOT ENOUGH, so suppress_console_mirror() is paired with
        # it below. _apply_cpu_moe's own _dbg.info/.warning calls go through
        # Python's logging module, not fd 2, and in debug mode debuglog.py's
        # console mirror is BY DESIGN immune to this exact fd-2 redirect (see
        # _stable_console_stream), so it writes straight to the terminal from
        # this child process, invisible to the parent's Rich Live region,
        # desyncing its cursor bookkeeping and stranding an orphaned spinner
        # frame on screen. Widening this redirect scope can never cover that:
        # the mirror survives an fd-2 redirect by design, so it needs its OWN,
        # separate gate every time this scope is touched.
        #
        # Capture (not just quiet) for the whole span, non-verbose only, so a
        # NULL return still carries its cause (OOM / no-backends / bad-quant),
        # and a successful return still carries llama.cpp's own load_tensors
        # report of where each backend's share of the weights actually landed
        # (the only source for that - see _MODEL_BUFFER_RE). Both reads happen
        # INSIDE the ``with`` block - _capture_stderr unlinks its temp file the
        # moment the block exits, so reading after exit silently returns ""
        # / [] (see that function's docstring). Verbose mode leaves this
        # untouched (nullcontext, captured=None; mirror also left alone): the
        # native stream already reaches terminal/debug directly, and there is
        # nothing captured to parse.
        from localm.debuglog import suppress_console_mirror
        _load_ctx = _capture_stderr if not verbose else contextlib.nullcontext
        _mirror_ctx = suppress_console_mirror if not verbose else contextlib.nullcontext
        self.weight_placement: list = []
        # Whether the load memory-mapped the weights, from the native load log
        # (_CapturedStderr.mapped); None when not reported or not captured.
        self.mmap_mapped: Optional[bool] = None
        _load_failure_detail = ""
        with _mirror_ctx(), _load_ctx() as captured:
            _logtap.install()
            api.llama_backend_init()
            from ._mapped_pages import file_backed_resident_bytes
            self.resident_before_weights = file_backed_resident_bytes()
            if pin_check and not no_host and not _pin_check(pin_host_bytes):
                _unpin_host_weights(mp)
            if n_cpu_moe > 0:
                self._moe_override_keepalive, self.moe_skip_reason = _apply_cpu_moe(
                    mp, n_cpu_moe, model_path)
            if metadata_only:
                mp.no_alloc = True
                set_use_mmap(mp, False)
            self._probe_params = _probe_model_params(mp)
            self._probe_path = model_path
            self._probe_keepalive = _tensor_split_keepalive
            from ._weight_pieces import weight_pieces
            with weight_pieces():
                self._model_ptr = api.llama_model_load_from_file(model_path, mp)
            if captured is not None:
                if self._model_ptr:
                    self.weight_placement = captured.model_buffers()
                    self.mmap_mapped = captured.mapped()
                else:
                    _load_failure_detail = captured.failure_detail()
        if self._model_ptr:
            self.moe_cache_bytes = self._resolve_moe_cache(moe_cache_size, n_cpu_moe)
        if not self._model_ptr:
            # A NULL return when we asked to cancel is an ABORT, not a failure:
            # the load was superseded by a newer model selection. Report it as
            # such so the caller does not surface it as a load error.
            if cancel_event is not None and cancel_event.is_set():
                from localm.inference.backends.base import ModelLoadCancelled
                raise ModelLoadCancelled(
                    f"Model load aborted (superseded): {model_path}")
            hint = ("" if _load_failure_detail
                    else " (run with LOCALM_DEBUG=1 for the native load log)")
            suffix = f"\n{_load_failure_detail}" if _load_failure_detail else ""
            raise RuntimeError(
                f"Failed to load model: {model_path}{hint}{suffix}")

        # Refuse a model whose declared pre-tokenizer cannot hold a
        # conversation, before a context is allocated for it.
        refusal = pretokenizer_guard.load_refusal(
            pretokenizer_guard.read_pre_type(self._model_ptr, api))
        if refusal is not None:
            api.llama_model_free(self._model_ptr)
            self._model_ptr = None
            raise pretokenizer_guard.PretokenizerUnusableModelError(refusal)

        try:
            self.is_encoder_decoder = self._detect_encoder_decoder()
            self._detect_diffusion()
        except Exception:
            api.llama_model_free(self._model_ptr)
            self._model_ptr = None
            raise
        if self.is_encoder_decoder or self.is_diffusion:
            # No draft source runs on an encoder-decoder or a diffusion
            # model, and nothing below may decode on its context.
            self._spec_source_name = SPEC_OFF
            self._mtp_enabled = False

        if self._adapter_specs:
            self._load_adapters(verbose)

        # Model's true transformer layer count, read once here from the loaded
        # model. This is the only place it is currently EXPOSED, which is NOT the
        # same as the only place it is knowable: model_manager/gguf.py parses the
        # header before any load, and gguf_kv_bytes_per_token already reads
        # <arch>.block_count off it, consuming the value for KV arithmetic instead
        # of surfacing it. The GGUF backend caches this one (localm.model_meta) so
        # later loads and the GUI VRAM estimate can size a partial GPU offload
        # precisely; the clamp note below reuses it.
        self.n_layers: Optional[int] = None
        try:
            actual = api.llama_model_n_layer(self._model_ptr)
            if actual and actual > 0:
                self.n_layers = int(actual)
        except Exception:
            pass  # introspection is best-effort; never block a successful load

        # Architecture-accurate KV-cache size PER TOKEN, in bytes, read once here
        # from the model's attention shape (see _read_kv_bytes_per_token). This is
        # what a full-context KV cache costs per token in VRAM; the grow-time
        # decision (GgufBackend._check_context_fit, which reads this attribute) uses
        # it instead of a file-size heuristic that under-counted wide-KV models by
        # ~2.6x.
        self.kv_bytes_per_token: int = (
            0 if self.is_diffusion
            else kv_bytes_for_type(self._read_kv_bytes_per_token(), self._kv_cache_type))

        # llama.cpp already offloads min(n_gpu_layers, actual), so an over-large
        # value is harmless - but silently clamping a SPECIFIC number is
        # confusing, so surface a message. 99 = "offload all", so skip it.
        if 0 < n_gpu_layers < 99 and self.n_layers and n_gpu_layers > self.n_layers:
            from localm.debuglog import logger
            logger.info(
                "n_gpu_layers=%d exceeds the model's %d layers; "
                "offloading all %d (the extra has no effect)",
                n_gpu_layers, self.n_layers, self.n_layers)

        # Decode rates are judged only when every layer and the output layer are
        # on a GPU, no expert tensors were kept on the CPU, and the load placed
        # weights in VRAM (or did not report where it placed them).
        self._decode_judged = (
            (n_gpu_layers < 0 or (self.n_layers is not None and n_gpu_layers > self.n_layers))
            and self._moe_override_keepalive is None
            and (not self.weight_placement
                 or any(not b.get("is_ram") for b in self.weight_placement)))

        self._residency_watch = True
        self._prime_residency_counters()

        self.n_parallel, self.parallel_note = self._resolve_parallel(n_parallel, n_ctx)

        # --- create context ---
        cp = api.llama_context_default_params()
        cp.n_ctx             = n_ctx
        cp.n_batch           = min(n_ctx, 2048)
        cp.n_ubatch          = min(cp.n_batch, self._n_ubatch or cp.n_batch)
        cp.offload_kqv       = True
        self._apply_parallel_params(cp)
        # Speculation writes a draft token into the cache and takes it back out
        # when the target rejects it. A recurrent cache cannot be truncated at
        # all UNLESS it is keeping per-token state snapshots, and it keeps none
        # by default, so a rejected draft leaves the sequence unrewindable and
        # every later batch is refused. Rolling back r positions needs r
        # snapshots, and a step that proposes k drafts can reject all k.
        # Costs nothing on a model with no recurrent layers.
        # See test_recurrent_rollback_is_requested_when_mtp_is_enabled.
        self._apply_initial_spec_params(cp, spec_draft_tokens)
        cp.flash_attn_type   = -1  # keep default (unspecified)
        apply_kv_cache_type(cp, self._kv_cache_type)
        self._apply_moe_cache(cp)
        if n_threads is not None:
            cp.n_threads       = n_threads
            cp.n_threads_batch = n_threads

        # A separate, later native call than the merged load scope above (it
        # needs the just-loaded self._model_ptr) - kept on plain _quiet_stderr,
        # not the mirror-gated/capture scope: nothing runs here that logs via
        # the isolated child's console mirror, so there is no equivalent gap
        # to close, and there is nothing to capture/parse from this call.
        _ctx = _quiet_stderr if not verbose else contextlib.nullcontext
        with _ctx():
            with (_alloc_guard.suspended() if metadata_only else contextlib.nullcontext()):
                self._ctx_ptr = self._init_context(self._model_ptr, cp)
            if self._ctx_ptr and self.is_diffusion:
                api.llama_set_causal_attn(self._ctx_ptr, False)
        if self._ctx_ptr:
            self._place_kv(cp.n_ctx, True)
        if not self._ctx_ptr:
            self._free_adapters()
            api.llama_model_free(self._model_ptr)
            self._model_ptr = None
            note = context_refused_note(self._kv_cache_type)
            if note:
                raise RuntimeError("Failed to create llama context." + note)
            raise RuntimeError("Failed to create llama context")
        if metadata_only:
            # The handle allocated nothing: it serves memory measurements only.
            self._probe_ptr = self._model_ptr
            return
        if self._adapter_handles:
            try:
                with _ctx():
                    self._apply_adapters(self._ctx_ptr)
            except Exception:
                api.llama_free(self._ctx_ptr)
                self._ctx_ptr = None
                self._free_adapters()
                api.llama_model_free(self._model_ptr)
                self._model_ptr = None
                raise
        if self.is_encoder_decoder:
            self.encoder_input_limit = self._read_encoder_input_limit(cp)
        if self.is_diffusion:
            self._diffusion_capacity = self._read_diffusion_capacity()

        # Multi-Token Prediction (MTP) draft context initialization
        if self.is_encoder_decoder:
            self.mtp_status = "encoder-decoder"
        elif self.is_diffusion:
            self.mtp_status = _DIFFUSION_SPEC_STATUS
        elif not self._mtp_enabled:
            self.mtp_status = "disabled"
        else:
            try:
                eligible, self.mtp_status = api.llama_model_mtp_support(self._model_ptr)
                if eligible and not self._cache_can_drop_a_speculative_token():
                    # Ask before allocating a draft context this model can never
                    # use: speculation needs to take a rejected token back out.
                    self.mtp_status = "rewind-unsupported"
                    self._mtp_usable = False
                    eligible = False
                if eligible and not api.mtp_hidden_state_available():
                    # Without this the draft head reads only the token embedding,
                    # and its drafts cost more per token than they save. Refusing
                    # is the better answer than drafting badly.
                    self.mtp_status = "no-hidden-state-api"
                    eligible = False
                if eligible:
                    failure = self._create_mtp_context(n_ctx, True, n_threads, _ctx)
                    if failure:
                        self.mtp_status = failure
                    else:
                        self.supports_mtp = True
            except Exception as exc:
                self._mtp_ctx_ptr = None
                self.supports_mtp = False
                self.mtp_status = f"error:{type(exc).__name__}"
        from localm.debuglog import logger as _mtp_log
        _mtp_log.info("MTP: active=%s status=%s", self.supports_mtp, self.mtp_status)
        if counted_source(self._spec_source_name):
            self._set_up_spec_source(spec_draft_model, n_threads, verbose, spec_draft_gpu)

        self._tokenizer = _Tokenizer(self._model_ptr, self._ctx_ptr)
        self._stop_token_ids, self._stop_strings = split_stop_strings(
            self._tokenizer, model_stop_strings(self._tokenizer),
            api.llama_model_chat_template(self._model_ptr))
        if self.n_parallel > 1:
            from ._slots import LlamaSlotOps, SlotScheduler
            self._draft_source()
            self._slots = SlotScheduler(LlamaSlotOps(self), self.n_parallel)
        slot_note = self.parallel_note or (
            self._one_slot_reason() if self.n_parallel == 1 else "")
        _mtp_log.info("parallel slots: %d%s", self.n_parallel,
                      " (%s)" % slot_note if slot_note else "")

        # Optional in-process vision (C1): load the mmproj via mtmd so image
        # messages can be answered. Best-effort - any failure (no mtmd.dll, an
        # incompatible mmproj) leaves the model text-only rather than breaking it.
        if mmproj_path and self.is_encoder_decoder:
            _mtp_log.warning(
                "vision: an encoder-decoder model reads text only, so the "
                "projector %s was not loaded", os.path.basename(mmproj_path))
        elif mmproj_path and self.is_diffusion:
            _mtp_log.warning(
                "vision: a diffusion language model reads text only, so the "
                "projector %s was not loaded", os.path.basename(mmproj_path))
        elif mmproj_path:
            self._load_mmproj(mmproj_path, verbose)

    def _detect_diffusion(self) -> None:
        """Set ``is_diffusion``, ``architecture`` and the diffusion settings the
        loaded model declares (mask token, ``diffusion.shift_logits``).

        Raises RuntimeError when the runtime lacks the calls the sampler needs,
        and UnsupportedModelRoleError for a diffusion model whose vocabulary
        declares no mask token."""
        from localm.model_manager.gguf import gguf_is_diffusion_architecture
        model = self._model_ptr
        if model is None:
            return
        arch = None
        if api.has_model_meta_api():
            arch = api.llama_model_meta_val_str(model, "general.architecture")
        if not isinstance(arch, str):
            arch = None
        self.architecture = arch
        self.is_diffusion = (api.llama_model_is_diffusion(model) is True
                             or gguf_is_diffusion_architecture(arch))
        if not self.is_diffusion:
            return
        if not api.has_diffusion_api():
            raise RuntimeError(
                f"This model ('{arch}') is a diffusion language model and this llama "
                "runtime does not export the calls needed to run one. Update the "
                "runtime with: localm setup-llama")
        vocab = api.llama_model_get_vocab(model)
        self._diffusion_mask = api.llama_vocab_mask(vocab)
        if self._diffusion_mask == _diffusion.LLAMA_TOKEN_NULL:
            from localm.inference.backends.base import UnsupportedModelRoleError
            raise UnsupportedModelRoleError(
                f"This diffusion language model ('{arch}') declares no mask token, "
                "so it cannot be run.")
        shift = None
        if api.has_model_meta_api():
            shift = api.llama_model_meta_val_str(model, "diffusion.shift_logits")
        self._diffusion_shift_logits = True if shift is None else shift == "true"

    def _read_diffusion_capacity(self) -> int:
        """The most tokens (prompt plus reply canvas) one diffusion decode may
        hold: the context's micro-batch, bounded by the trained context."""
        ctx, model = self._ctx_ptr, self._model_ptr
        if ctx is None or model is None:
            return 0
        capacity = int(api.llama_n_ubatch(ctx) or 0)
        try:
            trained = int(api.llama_model_n_ctx_train(model))
        except Exception:
            trained = 0
        return min(capacity, trained) if trained > 0 else capacity

    def _load_mmproj(self, mmproj_path: str, verbose: bool) -> None:
        """Load *mmproj_path* via mtmd and set self._mtmd, or leave it None on
        any failure. Pulled out of __init__ (same reasoning as
        _stderr_ctx_for_generate above) so the wrap is directly unit-testable
        without a real native model.

        Wrapped in the SAME mirror+capture scope as the main model load in
        __init__: MtmdContext.__init__ makes several native calls of its own
        (mtmd_init_from_file for the CLIP/vision projector, then the
        mtmd_tokenize-based ABI probe in _detect_input_text_class) and none of
        them were ever redirected, so the projector's tensor-by-tensor load
        report and the ABI probe's raw text payload both landed on the real
        console unfiltered. _capture_stderr also means a failure still carries
        its native reason instead of losing it: MtmdContext.__init__ RAISES
        rather than returning NULL (unlike the main model load in __init__), so
        the detail is grabbed INSIDE the ``with`` block, before its temp file
        is unlinked on exit (see _capture_stderr's own docstring)."""
        from localm.debuglog import suppress_console_mirror
        _mtmd_load_ctx = _capture_stderr if not verbose else contextlib.nullcontext
        _mtmd_mirror_ctx = suppress_console_mirror if not verbose else contextlib.nullcontext
        _mtmd_detail = ""
        try:
            with _mtmd_mirror_ctx(), _mtmd_load_ctx() as captured:
                try:
                    from .mtmd import MtmdContext, compatible_mmproj_path
                    # getattr, not self._main_gpu_index: this method is unit-tested
                    # directly against instances that never ran __init__ (see this
                    # docstring's note on why it was pulled out), and 0 is exactly
                    # the "leave clip's own default alone" value.
                    mt = MtmdContext(
                        compatible_mmproj_path(mmproj_path), self._model_ptr,
                        gpu_index=getattr(self, "_main_gpu_index", 0),
                        use_gpu=not getattr(self, "_cpu_only", False))
                    if captured is not None:
                        _apply_projector_notices(mt, captured.projector_notices())
                except Exception:
                    if captured is not None:
                        _mtmd_detail = captured.tail()
                    raise
            if mt.supports_vision or mt.supports_audio:
                self._mtmd = mt
            else:
                mt.free()
                from localm.debuglog import logger
                logger.warning(
                    "mmproj %s has neither a vision nor an audio encoder this "
                    "runtime can use; model stays text-only",
                    os.path.basename(mmproj_path))
        except Exception as exc:
            from localm.debuglog import logger
            suffix = f"\n{_mtmd_detail}" if _mtmd_detail else ""
            # WARNING, not debug: a vision model that silently drops to
            # text-only is a real capability loss the user asked for and did not
            # get - it must reach a level they will actually see, not only
            # LOCALM_DEBUG=1.
            logger.warning(
                "mmproj load failed (%s); model stays text-only%s", exc, suffix)
            self._mtmd = None

    def _load_adapters(self, verbose: bool) -> None:
        """Load every LoRA adapter in ``self._adapter_specs`` for the loaded model.

        On any failure frees what was loaded and the model, then raises
        :class:`AdapterLoadError` naming the adapter and the reason (the native
        loader's own log text when it refused the file)."""
        from localm.debuglog import suppress_console_mirror
        from localm.inference.backends.base import AdapterLoadError
        _capture = _capture_stderr if not verbose else contextlib.nullcontext
        _mirror = suppress_console_mirror if not verbose else contextlib.nullcontext
        model = self._model_ptr
        if model is None:
            return
        failure = ""
        try:
            if not api.has_lora_api():
                failure = ("this llama runtime does not export the LoRA adapter "
                           "functions; run 'localm setup-llama' to update it")
            else:
                for path, _scale in self._adapter_specs:
                    detail = ""
                    with _mirror(), _capture() as captured:
                        handle = api.llama_adapter_lora_init(model, path)
                        if handle is None and captured is not None:
                            detail = _adapter_failure_detail(captured.tail())
                    if handle is None:
                        failure = (f"the llama runtime refused LoRA adapter "
                                   f"{os.path.basename(path)}"
                                   + (f":\n{detail}" if detail else
                                      " (run with LOCALM_DEBUG=1 for the native log)"))
                        break
                    self._adapter_handles = [*self._adapter_handles, handle]
        except Exception as exc:
            failure = f"loading LoRA adapters failed: {exc}"
        if failure:
            self._free_adapters()
            api.llama_model_free(model)
            self._model_ptr = None
            raise AdapterLoadError(failure)

    def _apply_adapters(self, ctx) -> None:
        """Make the loaded adapters active on *ctx* with their scales.

        Called after every creation of the main context. Raises
        :class:`AdapterLoadError` when the native call reports failure."""
        from localm.inference.backends.base import AdapterLoadError
        if not self._adapter_handles:
            return
        rc = api.llama_set_adapters_lora(
            ctx, list(self._adapter_handles), [s for _p, s in self._adapter_specs])
        if rc != 0:
            raise AdapterLoadError(
                f"the llama runtime could not apply the LoRA adapters (code {rc})")
        self.applied_adapters = [{"path": p, "scale": s} for p, s in self._adapter_specs]

    def _free_adapters(self) -> None:
        """Free every loaded adapter. Call after the contexts using them are
        freed and before the model is."""
        handles, self._adapter_handles = list(self._adapter_handles), []
        self.applied_adapters = []
        for handle in handles:
            try:
                api.llama_adapter_lora_free(handle)
            except Exception as exc:
                from localm.debuglog import logger as _dbg
                _dbg.debug("freeing a LoRA adapter raised %s", type(exc).__name__)

    def _read_kv_bytes_per_token(self) -> int:
        """Architecture-accurate KV-cache size PER TOKEN in bytes, from the loaded
        model's attention shape, or 0 when it cannot be determined (a stripped DLL
        without the head accessors, or unreadable metadata) so callers fall back to
        the size-class estimate.

        K and V cache = n_layers x n_head_kv x head_dim, times 2 (K and V) and
        times 2 bytes/element (the f16 KV cache, llama.cpp's default type_k/type_v).
        head_dim = n_embd / n_head. n_head_kv (fewer than n_head under grouped-query
        attention) is exactly why the true KV cost is smaller than a naive n_head
        estimate - and why estimating it from file size alone is unreliable.

        REFUSES on a hybrid/recurrent stack. That formula assumes every layer holds
        a KV cache, which is false for Qwen3-Next, Granite 4 H, LFM2, Jamba and the
        rest, where most layers keep a FIXED-size recurrent state instead and cost
        no per-token KV at all. The exported llama_model_n_head_kv reports LAYER 0
        only (upstream n_head_kv() defaults il=0), so there is nothing here to sum
        over - and answering anyway over-charges by the ratio of attending layers
        to all layers. Returning 0 hands the question to the caller's next source,
        the GGUF header probe, which CAN read the exact per-layer array.

        An encoder-decoder model is sized by ``_decoder_kv_bytes_per_token``
        when its metadata states the head width."""
        try:
            if self.n_layers and api.has_kv_head_api():
                if api.has_hybrid_api() and (
                        api.llama_model_is_hybrid(self._model_ptr)
                        or api.llama_model_is_recurrent(self._model_ptr)):
                    return 0
                n_embd    = int(api.llama_model_n_embd(self._model_ptr))
                n_head    = int(api.llama_model_n_head(self._model_ptr))
                n_head_kv = int(api.llama_model_n_head_kv(self._model_ptr))
                if n_embd > 0 and n_head > 0 and n_head_kv > 0:
                    if self.is_encoder_decoder:
                        decoder_kv = self._decoder_kv_bytes_per_token(n_head_kv)
                        if decoder_kv:
                            return decoder_kv
                    stated = self._stated_kv_head_width()
                    if stated:
                        return self.n_layers * n_head_kv * stated * 2
                    head_dim = n_embd // n_head
                    return self.n_layers * n_head_kv * head_dim * 2 * 2
        except Exception as exc:
            # A genuine failure here (NOT the expected has_kv_head_api-False path,
            # which skips the block and returns 0 cleanly) silently drops back to
            # the under-counting size heuristic - which can re-enable the very
            # Vulkan crash this figure exists to avoid. Logged so that regression
            # is discoverable rather than invisible: surface, then degrade.
            from localm.debuglog import logger as _dbg
            _dbg.debug("kv_bytes_per_token computation failed (%s); falling back to "
                       "the size-class estimate", type(exc).__name__)
        return 0

    def _architecture(self) -> Optional[str]:
        """The loaded model's general.architecture, or None when no model is
        loaded, this build cannot read metadata, or the key is absent."""
        model = self._model_ptr
        if model is None or not api.has_model_meta_api():
            return None
        return api.llama_model_meta_val_str(model, "general.architecture")

    def _meta_int(self, key: str) -> int:
        """The loaded model's metadata value under *key* as a positive int, or 0
        when it is absent, unreadable or not a positive integer, or when no
        model is loaded."""
        model = self._model_ptr
        if model is None or not api.has_model_meta_api():
            return 0
        raw = api.llama_model_meta_val_str(model, key)
        try:
            value = int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    def _stated_kv_head_width(self) -> int:
        """``key_length + value_length`` from the loaded model's metadata, or 0
        when it does not state both. Several architectures set a head width
        that is not ``n_embd / n_head`` (Nanbeige4.2, Gemma 3), and the cache
        is sized by the stated one."""
        arch = self._architecture()
        if not arch:
            return 0
        k_len = self._meta_int(f"{arch}.attention.key_length")
        v_len = self._meta_int(f"{arch}.attention.value_length")
        return k_len + v_len if k_len and v_len else 0

    def _decoder_kv_bytes_per_token(self, n_head_kv: int) -> int:
        """f16 KV-cache bytes per token of an encoder-decoder model's decoder
        stack: ``<arch>.decoder_block_count`` layers (defaulting to n_layers) x
        *n_head_kv* x (``key_length`` + ``value_length``) x 2 bytes. 0 when the
        metadata does not state both head widths."""
        arch = self._architecture()
        if not arch:
            return 0
        k_len = self._meta_int(f"{arch}.attention.key_length")
        v_len = self._meta_int(f"{arch}.attention.value_length")
        if not (k_len and v_len):
            return 0
        layers = self._meta_int(f"{arch}.decoder_block_count") or self.n_layers or 0
        return layers * n_head_kv * (k_len + v_len) * 2

    def _detect_encoder_decoder(self) -> bool:
        """True when the loaded model has both an encoder and a decoder stack
        (T5); False for every other model, an encoder-only one included.

        Raises RuntimeError when this build does not export the encoder API and
        the model's architecture is an encoder-decoder one, since such a model
        cannot generate without an encoder pass."""
        model = self._model_ptr
        if model is None:
            return False
        if api.has_encoder_api():
            return (api.llama_model_has_encoder(model)
                    and api.llama_model_has_decoder(model))
        arch = self._architecture()
        from localm.model_manager.gguf import _GGUF_ENCODER_DECODER_ARCHITECTURES
        if arch in _GGUF_ENCODER_DECODER_ARCHITECTURES:
            raise RuntimeError(
                f"This model's architecture ('{arch}') is an encoder-decoder "
                "model, which needs an encoder pass the loaded llama runtime "
                "cannot run. Update the runtime with  "
                "localm setup-llama")
        return False

    def _read_encoder_input_limit(self, cp) -> int:
        """Most tokens one ``llama_encode`` call takes on the live context: its
        n_ubatch as llama.cpp reports it, or, on a build without that accessor,
        *cp*'s n_ubatch clamped as llama.cpp clamps it (to n_batch, itself
        clamped to n_ctx)."""
        ctx = self._ctx_ptr
        native = api.llama_n_ubatch(ctx) if ctx is not None else None
        if native:
            return int(native)
        return int(min(cp.n_ubatch, cp.n_batch, cp.n_ctx))

    @property
    def supports_images(self) -> bool:
        """True when an mmproj is loaded and the projector supports vision."""
        mt = getattr(self, "_mtmd", None)
        return mt is not None and bool(getattr(mt, "supports_vision", True))

    @property
    def supports_audio(self) -> bool:
        """True when an mmproj is loaded and the projector supports audio input."""
        mt = getattr(self, "_mtmd", None)
        return mt is not None and bool(getattr(mt, "supports_audio", False))

    def close(self) -> None:
        """Release GPU/CPU memory held by this instance.

        Signals any in-flight generation to stop, then frees under _gen_lock
        so the free can never land between a generator's stop-check and its
        next native call (which would be a use-after-free GPU crash). With
        parallel slots, the slot scheduler is closed first (its replies end with
        a RuntimeError and it frees their samplers), outside _gen_lock."""
        self._stop.set()
        slots = self._slots
        if slots is not None:
            slots.close()
        with self._gen_lock:
            self._cached_tokens = []
            if not (self._ctx_ptr or self._model_ptr):
                return
            # Suppress the ROCm lazy-buffer verification chatter the native
            # destructors write to stderr ("~llama_context: ... compute buffer
            # size ... matches expectation") - internal noise, not user output.
            try:
                _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
                with _ctx():
                    self._free_native()
            except Exception:
                # Interpreter shutdown can break the fd redirection - free anyway
                self._free_native()

    def _free_native(self) -> None:
        source = getattr(self, "_source", None)
        if source is not None:
            try:
                source.close()
            except Exception as exc:
                from localm.debuglog import logger as _dbg
                _dbg.warning("freeing the draft source raised %s", type(exc).__name__)
        if getattr(self, "_mtmd", None) is not None:
            self._mtmd.free()
            self._mtmd = None
        if getattr(self, "_mtp_ctx_ptr", None) is not None:
            try:
                api.llama_free(self._mtp_ctx_ptr)
            except Exception:
                pass
            self._mtp_ctx_ptr = None
        self._free_backend_draft_sampler()
        if self._ctx_ptr:
            api.llama_free(self._ctx_ptr)
            self._ctx_ptr = None
        self._free_adapters()
        if self._probe_ptr and self._probe_ptr != self._model_ptr:
            api.llama_model_free(self._probe_ptr)
        self._probe_ptr = None
        self._probe_params = None
        if self._model_ptr:
            api.llama_model_free(self._model_ptr)
            self._model_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # Tokenisation (public helpers used by tests / introspection)

    def tokenize(self, text: str, add_bos: bool = True,
                 untrusted_ranges=()) -> list[int]:
        return self._tokenizer.encode(text, add_bos=add_bos,
                                      untrusted_ranges=untrusted_ranges)

    def detokenize(self, tokens: Iterable[int]) -> str:
        # Join the raw token bytes first, then decode once, so a multibyte
        # character that straddles a token boundary is not split into U+FFFD.
        # Per-token decode would mangle exactly those boundaries.
        raw = b"".join(self._tokenizer.token_to_piece_bytes(t) for t in tokens)
        return raw.decode("utf-8", errors="replace")

    def check_grammar(self, grammar: str) -> None:
        """Raise :class:`InvalidGrammarError` if *grammar* is not a parseable GBNF
        string, WITHOUT running any generation. A cheap native parse:
        ``llama_sampler_init_grammar`` returns NULL for a malformed grammar. Lets
        the request path reject a bad grammar with a clean 400 up front instead of
        letting it reach the sample-time NULL-deref (which the GGUF backend catches
        by latching the silent _grammar_unsupported degrade). No-op for an empty
        grammar or when the model is not loaded (no vocab to parse against)."""
        from localm.inference.backends.base import InvalidGrammarError

        if not grammar or not self._model_ptr:
            return
        # The native parser prints its error and the whole grammar source to
        # stderr on rejection. It is kept off the terminal, and reaches the debug
        # log only when debug_content_enabled() allows chat content there.
        with _grammar_parse_stderr(grammar):
            sampler = api.llama_sampler_init_grammar(
                self._tokenizer._vocab, grammar.encode(), b"root")
        if sampler is None:
            raise InvalidGrammarError(_INVALID_GRAMMAR_MSG)
        _free_sampler(sampler)

    def _grammar_takes(self, grammar: str, text: str) -> bool:
        """Whether a reply under *grammar* may start with *text*. False for a grammar
        the native parser rejects."""
        tokenizer = self._loaded_tokenizer()
        with _grammar_parse_stderr(grammar):
            sampler = api.llama_sampler_init_grammar(
                tokenizer._vocab, grammar.encode(), b"root")
        if sampler is None:
            return False
        try:
            held = _GrammarSampler(None, sampler)
            for token in tokenizer.encode(text, add_bos=False):
                if not held.allows(token):
                    return False
                api.llama_sampler_accept(sampler, token)
            return True
        finally:
            _free_sampler(sampler)

    def _create_batch(self, tokens: list[int], start_pos: int, logits_at_last_only: bool = True) -> LlamaBatch:
        n = len(tokens)
        batch = api.llama_batch_init(n, 0, 1)
        batch.n_tokens = n
        
        # cast pointers
        token_ptr = ctypes.cast(batch.token, ctypes.POINTER(llama_token))

        pos_ptr = ctypes.cast(batch.pos, ctypes.POINTER(ctypes.c_int32))
        n_seq_id_ptr = ctypes.cast(batch.n_seq_id, ctypes.POINTER(ctypes.c_int32))
        seq_id_ptr = ctypes.cast(batch.seq_id, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)))
        logits_ptr = ctypes.cast(batch.logits, ctypes.POINTER(ctypes.c_int8))
        
        for idx, tok in enumerate(tokens):
            token_ptr[idx] = tok
            pos_ptr[idx] = start_pos + idx
            n_seq_id_ptr[idx] = 1
            seq_id_ptr[idx][0] = 0
            if logits_at_last_only:
                logits_ptr[idx] = 1 if idx == n - 1 else 0
            else:
                logits_ptr[idx] = 1
                
        return batch

    @_ends_quietly_when_exclusive_cancelled
    def _generate(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        sampling: Optional[dict] = None,
        logprobs: Optional[int] = None,
        cache_prompt: bool = True,
    ) -> Iterator[int]:
        """
        Yield generated token ids one at a time. *sampling* holds extra
        :func:`_build_sampler` keywords (``min_p``, ``penalty_freq``,
        ``penalty_present``, ``samplers``). With *logprobs* every id is a
        :class:`._logprobs.ScoredToken` carrying that many alternatives.

        KV cache strategy: when this llama.cpp build exports the
        llama_memory_* API and the request fits in the live context, the
        common token prefix shared with the previous call is kept in the KV
        cache and only the new suffix is prefilled (fast follow-up turns in
        a chat).  Otherwise the context is recreated from scratch - the
        behaviour of older builds without KV-management functions.

        With ``cache_prompt=False`` nothing is kept: the KV cache is emptied
        and the whole prompt is prefilled from position 0.

        A model with parallel slots generates through ``_generate_slots``,
        except with ``cache_prompt=False``: the reply then runs on sequence 0
        inside the slot scheduler's exclusive section, so it starts once the
        replies in flight have ended and shares no decode with another reply.
        *on_status* receives the waiting status while it waits.
        """
        if self._slots is not None:
            if cache_prompt:
                yield from self._generate_slots(
                    prompt_tokens, max_new_tokens, temperature, top_k, top_p,
                    repeat_penalty, grammar=grammar, grammar_lazy=grammar_lazy,
                    grammar_triggers=grammar_triggers, seed=seed, on_status=on_status,
                    sampling=sampling, logprobs=logprobs)
                return
            from localm.inference.backends.base import (
                WAITING_FOR_MODEL_STATUS, stream_stop_requested)
            exclusive = self._slots.exclusive(
                on_wait=(lambda: on_status(WAITING_FOR_MODEL_STATUS)) if on_status else None,
                stop_requested=stream_stop_requested)
        else:
            exclusive = contextlib.nullcontext()
        with exclusive, self._inference_lock, self._prefill_progress_to(on_status):
            if not self._model_ptr:
                raise RuntimeError("Model not loaded")

            n_prompt = len(prompt_tokens)
            if n_prompt == 0:
                return

            if on_status:
                on_status("Processing prompt...")

            # Dynamic window: shrink the generation budget to fit under the
            # ceiling rather than blowing past it; fail clearly when even a
            # minimal reply cannot fit any more.
            budget_cut = self._budget_cut(n_prompt, max_new_tokens)
            max_new_tokens = self._fit_generation_budget(n_prompt, max_new_tokens)

            _ctx = _stderr_ctx_for_generate(self._verbose)

            # If unlimited (<= 0), allocate a modest chunk up front and grow later
            initial_budget = max_new_tokens if max_new_tokens > 0 else 512
            needed = n_prompt + initial_budget + 64
            # Cells the whole reply needs, for a reply with a budget.
            full_needed = needed if max_new_tokens > 0 else None

            # BOUNDARY LOGGING: between "model loaded" and either a token or a
            # corpse, this worker would otherwise emit nothing at any level, so a
            # native crash mid-generation could not be placed in prefill vs
            # decode. INFO, following discover.py's resolve_auto_split_ratios
            # precedent (the always-on ring buffer is INFO+, so a bug report shows
            # what was decided) - though here that only reaches a bug report once
            # --debug is on, since this method runs inside the isolated worker
            # process and the parent's ring buffer is process-local. Per-token
            # detail never lands here - see _DECODE_PROGRESS_INTERVAL.
            from localm.debuglog import logger
            logger.info("gguf generate: prefill starting, %d prompt token(s)", n_prompt)
            from localm.inference.backends.base import published_stream_stop_check
            prefill_stop = published_stream_stop_check()
            _t0 = time.monotonic()
            tokens_generated = 0
            in_decode = False
            # Both handles are freed in the finally below, which is reachable
            # before either is bound: the _stop check right after the lock, and
            # any raise out of prefill, both exit early. Binding one inside the
            # try loses the real error to an UnboundLocalError.
            sampler = None
            scorer = None
            source = None
            # Carries a rejected speculation's replacement token into the next
            # loop iteration; set only by the reject branch below.
            pending_token = None
            pending_emit = None
            # Native seconds and count of the main decode steps, and the sum of
            # their positions, for _note_decode_rate.
            rate_steps = 0
            rate_s = 0.0
            rate_depth = 0
            rate_ok = grammar is None and logprobs is None
            failed = False
            try:
                # One contiguous suppression scope covering context work and
                # prefill. The ROCm lazy-buffer verification messages fire
                # asynchronously after llama_init_from_model returns but before
                # the first llama_decode completes, so separate windows leave a
                # gap. Prefill (re)creates/decodes into the context, so it must
                # hold the lock against a concurrent unload too.
                with self._gen_lock:
                    if self._stop.is_set():
                        return
                    if full_needed is not None:
                        needed = self._step_reserve(
                            full_needed, n_prompt + self.RESERVE_STEP + self.RESERVE_PAD)
                    reuse = self._can_reuse_kv(needed)
                    with _ctx(), self.stopping_decodes(prefill_stop):
                        if reuse and self._rightsize_context(prompt_tokens, needed,
                                                             keep_prefix=cache_prompt):
                            reuse = False
                        elif reuse:
                            self._prefill_with_reuse(prompt_tokens, keep_prefix=cache_prompt)
                        else:
                            self._prefill_fresh_context(
                                prompt_tokens, needed,
                                ram_fallback=full_needed is not None and needed < full_needed,
                                keep_prefix=cache_prompt)

                logger.info("gguf generate: prefill complete in %.2fs (kv_reuse=%s, %d of %d "
                            "prompt token(s) reused)", time.monotonic() - _t0,
                            bool((reuse and cache_prompt) or self.prompt_reused),
                            self.prompt_reused, n_prompt)

                # Build sampler
                sampler = _build_sampler(
                    vocab=self._tokenizer._vocab,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    # A per-request seed (when provided) overrides the instance default
                    # so temperature>0 sampling is reproducible; masked to uint32 to match
                    # llama_sampler_init_dist's c_uint32 binding.
                    seed=self._seed if seed is None else (seed & 0xFFFFFFFF),
                    grammar=grammar,
                    grammar_lazy=grammar_lazy,
                    grammar_triggers=grammar_triggers,
                    history=prompt_tokens,
                    window=self._whole_window(),
                    **(sampling or {}),
                )
                scorer = self._logprob_scorer(logprobs)
                # A draft source never hands its proposals to the request's
                # sampler: every emitted token, with or without a grammar in that
                # sampler, is one the sampler itself sampled from a verification
                # or decode row, in emission order.
                # See test_a_grammar_reply_drafts_and_its_sampler_sees_only_emitted_tokens.
                source = self._draft_source()
                self.mtp_skipped = ""
                self.mtp_active_this_call = False
                self.mtp_call_status = ""
                self.mtp_drafted = 0
                self.mtp_accepted = 0
                self.mtp_steps = 0
                self.mtp_paused_steps = 0
                if source.begin_call() and self._draft_pacer is None:
                    self._draft_pacer = _DraftPacer()
                pacer = self._draft_pacer
                clock = self._clock
                # The step whose cost is still being measured: (start, drafted,
                # tokens it makes available, drafts verified or None, timed for
                # the pacer); its time ends when the next token is in hand and
                # excludes time spent in the consumer.
                step = None
                consumer_s = 0.0
                pos = n_prompt
                # Why generation ended, read by callers as self.last_finish_reason.
                # Default "stop" - it must cover every early exit (EOG token, a
                # stop-string match in _filtered_stream abandoning this generator,
                # client abort). Only a genuinely exhausted token budget is "length".
                self.last_finish_reason = "stop"
                in_decode = True
                logger.info("gguf generate: entering decode loop")
                self._say_kv_ram(on_status)
                if on_status:
                    on_status("Generating response...")
                _decode_t0 = time.monotonic()
                # ONE contiguous _ctx() scope for the whole streaming loop, not
                # re-entered per native call: dedup_native_stderr() spins up a
                # background reader thread, so re-entering it per-token would
                # both reset its dedup state every time (defeating grouping
                # across tokens) and pay thread-creation cost per token. The
                # native calls below run unwrapped inside this single scope,
                # and so does the yield: dedup_native_stderr holds _stderr_lock
                # only while it redirects or restores fd 2.
                with _ctx():
                    while max_new_tokens <= 0 or tokens_generated < max_new_tokens:
                        # --- locked native region 1: sample the next token ---
                        with self._gen_lock:
                            if self._stop.is_set() or self._ctx_ptr is None:
                                # The context was freed (unload) while we were
                                # generating. Stop cleanly instead of passing NULL
                                # into the native library, which crashes the driver.
                                self.last_finish_reason = "error"
                                break
                            sample_t0 = clock()
                            # llama_sampler_sample() already ACCEPTS the sampled token
                            # into every stateful sampler in the chain (documented
                            # upstream as "sample and accept"). A second explicit
                            # accept here advanced the grammar parser twice per token,
                            # emptying its parse stacks and throwing std::runtime_error
                            # across the C ABI (WinError 0xe06d7363) - the "grammar
                            # sampler fault" that kept grammar enforcement dormant. It
                            # also double-counted tokens in the repetition-penalty
                            # window. Do NOT re-add an accept after sample.
                            #
                            # A pending token was already sampled from *sampler*
                            # by the rejected speculation below, so re-sampling
                            # here would both discard it and read a logits row
                            # that no longer matches the KV cache.
                            if pending_token is not None:
                                token, pending_token = pending_token, None
                                emit, pending_emit = pending_emit, None
                            else:
                                token = _sample_token(sampler, self._ctx_ptr, -1)
                                emit = None
                            eog = self._tokenizer.is_eog(token)
                            if emit is None:
                                emit = (token if scorer is None or eog
                                        else scorer.score(self._ctx_ptr, -1, token))
                            if rate_steps:
                                rate_s += clock() - sample_t0

                        if step is not None:
                            step_s = clock() - step[0] - consumer_s
                            if step[4] and pacer is not None:
                                pacer.record(step[1], step_s, step[2])
                            source.on_step_seconds(step[3], step_s)
                            step = None

                        # Stop when the model signals end-of-generation via the vocabulary
                        if eog:
                            break   # last_finish_reason stays "stop"

                        yield emit   # consumer runs here; an unload can interleave
                        tokens_generated += 1

                        # Coarse heartbeat, OUTSIDE the lock above (never add
                        # work to a native-call-holding region). DEBUG, not
                        # INFO: the file-side ring-buffer precedent this whole
                        # scheme follows (discover.py) is explicit that INFO is
                        # for a decision made once per call, not a recurring
                        # tick - the always-on ring buffer holds 400 records
                        # SHARED across everything the server logs, and an
                        # INFO line here is spent on every generation forever.
                        # Only the phase BOUNDARIES (prefill start/complete,
                        # decode entered, complete/aborted - roughly four per
                        # generation) are affordable at that level; this one
                        # still reaches the shared debug-log file once --debug
                        # is on, which is where a stalled-vs-hung decode is
                        # actually diagnosed.
                        if (tokens_generated
                                and tokens_generated % _DECODE_PROGRESS_INTERVAL == 0):
                            logger.debug(
                                "gguf generate: decode progress, %d token(s) in %.2fs",
                                tokens_generated, time.monotonic() - _decode_t0)

                        if max_new_tokens > 0 and tokens_generated >= max_new_tokens:
                            # The while/else below only runs when the loop exits by
                            # CONDITION, and this break skips it, so last_finish_reason
                            # is set here too. Callers read it to tell a reply that ran
                            # out of budget from one the model chose to end.
                            self.last_finish_reason = "length"
                            self._say_budget_cut(on_status, tokens_generated, max_new_tokens,
                                                 budget_cut)
                            # Final token budget reached, update KV cache bookkeeping
                            with self._gen_lock:
                                if not (self._stop.is_set() or self._ctx_ptr is None):
                                    batch = self._create_batch([token], pos, logits_at_last_only=True)
                                    try:
                                        decoded = api.llama_decode(self._ctx_ptr, batch) == 0
                                        self._cached_tokens.append(token)
                                        pos += 1
                                        if decoded:
                                            source.after_single_token(token, pos - 1)
                                    except Exception as exc:
                                        from localm.debuglog import logger as _dbg
                                        _dbg.debug("gguf generate: final-token bookkeeping raised %s",
                                                   type(exc).__name__)
                                    finally:
                                        if batch is not None:
                                            api.llama_batch_free(batch)
                            break

                        # --- Speculative drafting (while the source drafts) ---
                        drafts: list[int] = []
                        accepted: list[int] = []
                        emits: list[int] = []
                        timed = speculate = verify_ok = observed = grew = False
                        if source.drafting():
                            observed = source.observes_steps
                            if pacer.paused:
                                timed = True
                                pacer.speculate()
                                source.on_paused_step()
                            elif source.ready(pos):
                                n_max = source.budget(
                                    pos, max_new_tokens - tokens_generated
                                    if max_new_tokens > 0 else None)
                                if n_max > 0:
                                    timed = True
                                    speculate = pacer.speculate()
                            step_t0 = clock()
                            consumer_s = 0.0
                            if speculate:
                                with self._gen_lock:
                                    if not (self._stop.is_set() or self._ctx_ptr is None):
                                        try:
                                            drafts = source.propose(token, pos, n_max)
                                        except Exception as exc:
                                            drafts = []
                                            source.stop_this_call(
                                                "draft-decode-error:%s" % type(exc).__name__)

                        if drafts:
                            # One main decode verifies [token, d1..dk]. Row i holds
                            # the target's continuation after the token at pos + i.
                            with self._gen_lock:
                                if self._stop.is_set() or self._ctx_ptr is None:
                                    self.last_finish_reason = "error"
                                    break
                                verify_t0 = clock()
                                batch = self._create_batch([token] + drafts, pos, logits_at_last_only=False)
                                try:
                                    ret = api.llama_decode(self._ctx_ptr, batch)
                                    if ret == 0:
                                        # Each verification sample goes through the
                                        # REQUEST's sampler, which accepts what it
                                        # returns, and every token sampled here is
                                        # emitted: the matching drafts below, the
                                        # first mismatching token as pending_token.
                                        replacement = None
                                        verify_s = 0.0
                                        for i, draft in enumerate(drafts):
                                            verified = _sample_token(sampler, self._ctx_ptr, i)
                                            if i == 0:
                                                verify_s = clock() - verify_t0
                                            emits.append(
                                                verified if scorer is None
                                                else scorer.score(self._ctx_ptr, i, verified))
                                            if verified != draft:
                                                replacement = verified
                                                break
                                            accepted.append(draft)
                                        n_acc = len(accepted)
                                        verify_ok = True
                                        source.on_verify(len(drafts), n_acc)
                                        removed = True
                                        if n_acc < len(drafts):
                                            # Rejected drafts leave the main cache.
                                            removed = api.llama_kv_cache_seq_rm(
                                                self._ctx_ptr, 0, pos + n_acc + 1, -1)
                                        source.after_verify(accepted, pos)
                                        self._cached_tokens.extend([token] + accepted)
                                        rate_steps += 1
                                        rate_s += verify_s
                                        rate_depth += pos
                                        pos += n_acc + 1
                                        if not removed:
                                            rate_ok = False
                                            # The rejected cells are still in the
                                            # cache and llama.cpp refuses every later
                                            # batch as having inconsistent sequence
                                            # positions. Rebuild from the tokens
                                            # emitted so far and stop speculating.
                                            # See test_a_stuck_draft_cell_disables_mtp_and_keeps_generating.
                                            source.rewind_unsupported()
                                            if not self._rebuild_kv_after_stuck_draft():
                                                self.last_finish_reason = "error"
                                                self._cached_tokens = []
                                                break
                                        if replacement is not None:
                                            # The target's own token for the first
                                            # rejected position, emitted at the loop
                                            # head without a second sample.
                                            pending_token = replacement
                                            pending_emit = emits[-1]
                                    else:
                                        # Decode failed, fall back to single token
                                        rate_ok = False
                                        api.llama_batch_free(batch)
                                        batch = self._create_batch([token], pos, logits_at_last_only=True)
                                        ret = api.llama_decode(self._ctx_ptr, batch)
                                        if ret == 0:
                                            source.after_single_token(token, pos)
                                            self._cached_tokens.append(token)
                                            pos += 1
                                        else:
                                            self.last_finish_reason = "error"
                                            self._cached_tokens = []
                                            break
                                finally:
                                    if batch is not None:
                                        api.llama_batch_free(batch)
                            if timed:
                                step = (step_t0, True, 1 + len(accepted),
                                        len(drafts) if verify_ok else None, True)
                            for draft in emits[:len(accepted)]:
                                yield_t0 = clock()
                                yield draft
                                consumer_s += clock() - yield_t0
                                tokens_generated += 1
                            continue
                        else:
                            # --- locked native region 2: feed single token back ---
                            with self._gen_lock:
                                if self._stop.is_set() or self._ctx_ptr is None:
                                    self.last_finish_reason = "error"
                                    break
                                decode_t0 = clock()
                                batch = self._create_batch([token], pos, logits_at_last_only=True)
                                try:
                                    ret = api.llama_decode(self._ctx_ptr, batch)
                                    if ret != 0:
                                        # KV cache full or error.
                                        # Attempt mid-generation context growth if there is headroom.
                                        current_needed = pos + 512
                                        stepped = (full_needed is not None
                                                   and self._target_ctx(full_needed)
                                                   > self._ctx_capacity)
                                        if stepped and full_needed is not None:
                                            current_needed = self._step_reserve(
                                                full_needed, current_needed)
                                        target = self._target_ctx(current_needed)
                                        if target > self._ctx_capacity:
                                            grew = True
                                            # We can grow! Re-prefill the context. Free the
                                            # old batch (its layout matches the OLD context)
                                            # BEFORE the re-prefill, because
                                            # _prefill_fresh_context can raise (NULL context,
                                            # a decode failure, an unload) and the native
                                            # batch must not leak if it does. AUDIT: a
                                            # llama_batch_init allocation is freed only by
                                            # llama_batch_free.
                                            api.llama_batch_free(batch)
                                            batch = None
                                            prompt_and_gen = self._cached_tokens.copy()
                                            try:
                                                self._prefill_fresh_context(
                                                    prompt_and_gen, current_needed,
                                                    ram_fallback=stepped)
                                            except ContextCapacityExceededError as exc:
                                                logger.info("gguf context: the reply ends here, "
                                                            "the context cannot grow: %s", exc)
                                                self._say_window_short(
                                                    on_status, self._target_ctx(current_needed))
                                            else:
                                                self._say_kv_ram(on_status)
                                                # Retry decode on the newly grown context.
                                                batch = self._create_batch([token], pos, logits_at_last_only=True)
                                                ret = api.llama_decode(self._ctx_ptr, batch)
                                        elif self._ctx_ceiling_by_memory:
                                            self._say_window_short(on_status, current_needed)

                                        if ret != 0:
                                            # The reply was cut short and we cannot grow further.
                                            # The cache bookkeeping has diverged from native KV
                                            # state, so invalidate it.
                                            self.last_finish_reason = "length"
                                            self._cached_tokens = []
                                            break
                                    source.after_single_token(token, pos)
                                    self._cached_tokens.append(token)
                                    if grew:
                                        rate_ok = False
                                    else:
                                        rate_steps += 1
                                        rate_s += clock() - decode_t0
                                        rate_depth += pos
                                    pos += 1
                                    if timed or observed:
                                        step = (step_t0, speculate and not source.free_miss, 1,
                                                None if grew or (speculate and not source.free_miss)
                                                else 0, timed)
                                finally:
                                    # Always release the native batch - including when
                                    # _prefill_fresh_context above raises mid-growth.
                                    if batch is not None:
                                        api.llama_batch_free(batch)
                    else:
                        # Budget exhausted without the model finishing its turn
                        self.last_finish_reason = "length"
                        self._say_budget_cut(on_status, tokens_generated, max_new_tokens,
                                             budget_cut)
                    with self._gen_lock:
                        if not (self._stop.is_set() or self._ctx_ptr is None):
                            source.finish()
                logger.info(
                    "gguf generate: complete, %d token(s) in %.2fs, finish_reason=%s",
                    tokens_generated, time.monotonic() - _decode_t0, self.last_finish_reason)
            except GeneratorExit:
                logger.info(
                    "gguf generate: aborted (cancelled) during %s, %d token(s) generated",
                    "decode" if in_decode else "prefill", tokens_generated)
                raise
            except PrefillStopped as e:
                logger.info("gguf generate: stopped by the caller during prefill after "
                            "%.2fs (%s)", time.monotonic() - _t0, e)
                self.last_finish_reason = "stop"
                return
            except Exception:
                failed = True
                logger.info(
                    "gguf generate: aborted (exception) during %s, %d token(s) generated",
                    "decode" if in_decode else "prefill", tokens_generated)
                raise
            finally:
                if (rate_ok and rate_steps and not failed
                        and self.last_finish_reason != "error"):
                    with self._gen_lock:
                        if not self._stop.is_set():
                            self._note_decode_rate(rate_steps, rate_s,
                                                   rate_depth / rate_steps)
                if sampler is not None:
                    _free_sampler(sampler)
                if scorer is not None:
                    scorer.close()
                if source is not None:
                    source.end_call()

    def encoder_tokens(self, messages: list[dict]) -> list[int]:
        """The encoder input of an encoder-decoder model for *messages*.

        The ``_flatten_for_encoder`` text, tokenized with control tokens parsed
        everywhere except inside untrusted spans, with the vocabulary's BOS
        prepended when it asks for one and its EOS appended unless it says not
        to (a T5 vocabulary: EOS appended, no BOS)."""
        tokenizer = self._loaded_tokenizer()
        prompt = _flatten_for_encoder(messages)
        ranges = _encoder_untrusted_ranges(messages, prompt)
        tokens = tokenizer.encode(prompt, add_bos=False, untrusted_ranges=ranges)
        vocab = tokenizer._vocab
        if api.llama_vocab_get_add_bos(vocab):
            bos = api.llama_vocab_bos(vocab)
            if bos != api.LLAMA_TOKEN_NULL:
                tokens.insert(0, bos)
        if api.llama_vocab_get_add_eos(vocab) is not False:
            eos = api.llama_vocab_eos(vocab)
            if eos != api.LLAMA_TOKEN_NULL:
                tokens.append(eos)
        return tokens

    def _clear_decoder_memory(self) -> None:
        """Empty the KV cache before an encoder-decoder request: llama_memory_clear
        when this build has the memory API, else a fresh context of the same
        size. Caller holds _gen_lock."""
        self._cached_tokens = []
        ctx = self._ctx_ptr
        if ctx is not None and self._memory_api_available():
            api.llama_memory_clear(api.llama_get_memory(ctx), True)
            return
        self._prefill_fresh_context([], self._ctx_capacity)

    def _loaded_tokenizer(self) -> _Tokenizer:
        """The loaded model's tokenizer. Raises RuntimeError when no model is
        loaded."""
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise RuntimeError("Model not loaded")
        return tokenizer

    def _logprob_scorer(self, logprobs: Optional[int]):
        """A :class:`._logprobs.LogprobScorer` reporting *logprobs* alternatives
        per token for the loaded model, or None when *logprobs* is None. The
        caller closes it."""
        if logprobs is None:
            return None
        from ._logprobs import LogprobScorer
        n_vocab = int(api.llama_vocab_n_tokens(self._loaded_tokenizer()._vocab))
        return LogprobScorer(api, n_vocab, logprobs)

    def _decoder_start_token(self) -> int:
        """The token an encoder-decoder model's decoder starts from: the model's
        declared decoder-start token, else its BOS. Raises RuntimeError when the
        model declares neither."""
        model = self._model_ptr
        if model is None:
            raise RuntimeError("Model not loaded")
        token = api.llama_model_decoder_start_token(model)
        if token == api.LLAMA_TOKEN_NULL:
            token = api.llama_vocab_bos(self._loaded_tokenizer()._vocab)
        if token == api.LLAMA_TOKEN_NULL:
            raise RuntimeError(
                "This encoder-decoder model declares neither a decoder start "
                "token nor a BOS token, so its decoder has nothing to start from.")
        return int(token)

    def _generate_encoder_decoder(
        self,
        messages: list[dict],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        sampling: Optional[dict] = None,
        logprobs: Optional[int] = None,
    ) -> Iterator[int]:
        """Yield the token ids an encoder-decoder model (T5) generates for
        *messages*, one at a time.

        Every call starts from nothing: the KV cache is cleared, the whole
        ``encoder_tokens(messages)`` input is encoded by one ``llama_encode``
        call, and the decoder starts from ``_decoder_start_token()`` at
        position 0. No state carries over between calls, so no prefix is reused
        and no draft source runs.

        The reply stops at an end-of-generation token, after *max_new_tokens*
        tokens when that is positive, and after the context's n_ctx tokens
        (decoder positions) in any case; the last two set
        ``last_finish_reason`` to "length".

        Raises ContextCapacityExceededError, before any native call, when the
        encoder input is longer than ``encoder_input_limit``; RuntimeError when
        the model is not loaded or ``llama_encode`` or the first decoder step
        fails.
        """
        from localm.debuglog import logger
        from localm.inference.backends.base import ContextCapacityExceededError

        with self._inference_lock:
            if not self._model_ptr:
                raise RuntimeError("Model not loaded")
            tokenizer = self._loaded_tokenizer()
            if on_status:
                on_status("Processing prompt...")
            enc_tokens = self.encoder_tokens(messages)
            n_enc = len(enc_tokens)
            if n_enc > self.encoder_input_limit:
                raise ContextCapacityExceededError(
                    f"This prompt is {n_enc} tokens, and this encoder-decoder "
                    f"model reads at most {self.encoder_input_limit} tokens of "
                    f"prompt in one pass. Shorten the message or start a new chat.")
            budget = self._ctx_capacity
            if max_new_tokens > 0:
                budget = min(budget, max_new_tokens)

            self.mtp_skipped = ""
            self.mtp_active_this_call = False
            self.mtp_call_status = ""
            self.mtp_drafted = 0
            self.mtp_accepted = 0
            self.mtp_steps = 0
            self.mtp_paused_steps = 0
            self.last_finish_reason = "stop"

            _ctx = _stderr_ctx_for_generate(self._verbose)
            logger.info("gguf generate: encoding %d prompt token(s)", n_enc)
            _t0 = time.monotonic()
            tokens_generated = 0
            in_decode = False
            sampler = None
            scorer = None
            try:
                with self._gen_lock:
                    if self._stop.is_set() or self._ctx_ptr is None:
                        self.last_finish_reason = "error"
                        return
                    with _ctx():
                        self._clear_decoder_memory()
                        enc_arr = (llama_token * n_enc)(*enc_tokens)
                        ret = api.llama_encode(
                            self._ctx_ptr, api.llama_batch_get_one(enc_arr, n_enc))
                    if ret != 0:
                        raise RuntimeError(f"llama_encode failed (code {ret})")
                    token = self._decoder_start_token()
                logger.info("gguf generate: encode complete in %.2fs",
                            time.monotonic() - _t0)

                sampler = _build_sampler(
                    vocab=tokenizer._vocab,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    seed=self._seed if seed is None else (seed & 0xFFFFFFFF),
                    grammar=grammar,
                    grammar_lazy=grammar_lazy,
                    grammar_triggers=grammar_triggers,
                    window=self._whole_window(),
                    **(sampling or {}),
                )
                scorer = self._logprob_scorer(logprobs)
                in_decode = True
                self._say_kv_ram(on_status)
                if on_status:
                    on_status("Generating response...")
                _decode_t0 = time.monotonic()
                pos = 0
                with _ctx():
                    while True:
                        with self._gen_lock:
                            if self._stop.is_set() or self._ctx_ptr is None:
                                self.last_finish_reason = "error"
                                break
                            batch = self._create_batch([token], pos, logits_at_last_only=True)
                            try:
                                ret = api.llama_decode(self._ctx_ptr, batch)
                            finally:
                                api.llama_batch_free(batch)
                            if ret != 0:
                                if pos == 0:
                                    raise RuntimeError(
                                        f"llama_decode failed on the decoder start token (code {ret})")
                                logger.warning(
                                    "gguf generate: decoder step failed at position %d "
                                    "(code %d); ending the reply", pos, ret)
                                self.last_finish_reason = "error"
                                break
                            pos += 1
                            token = _sample_token(sampler, self._ctx_ptr, -1)
                            eog = tokenizer.is_eog(token)
                            emit = (token if scorer is None or eog
                                    else scorer.score(self._ctx_ptr, -1, token))
                        if eog:
                            break
                        yield emit
                        tokens_generated += 1
                        if (tokens_generated
                                and tokens_generated % _DECODE_PROGRESS_INTERVAL == 0):
                            logger.debug(
                                "gguf generate: decode progress, %d token(s) in %.2fs",
                                tokens_generated, time.monotonic() - _decode_t0)
                        if tokens_generated >= budget:
                            self.last_finish_reason = "length"
                            break
                logger.info(
                    "gguf generate: complete, %d token(s) in %.2fs, finish_reason=%s",
                    tokens_generated, time.monotonic() - _decode_t0, self.last_finish_reason)
            except GeneratorExit:
                logger.info(
                    "gguf generate: aborted (cancelled) during %s, %d token(s) generated",
                    "decode" if in_decode else "encode", tokens_generated)
                raise
            except Exception:
                logger.info(
                    "gguf generate: aborted (exception) during %s, %d token(s) generated",
                    "decode" if in_decode else "encode", tokens_generated)
                raise
            finally:
                if sampler is not None:
                    _free_sampler(sampler)
                if scorer is not None:
                    scorer.close()

    def _generate_diffusion(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        seed: Optional[int] = None,
        grammar: Optional[str] = None,
        on_status: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Iterator[int]:
        """Yield a diffusion model's reply tokens, all of them after the canvas
        is fully denoised (a diffusion model has no token stream).

        While denoising, *on_status* receives ``"Denoising reply (N%)..."`` at
        every 10% of the steps. *should_stop* is polled before every step; a
        True return ends the generation with nothing yielded. The reply ends at
        the first end-of-generation token and is cut to *max_new_tokens*
        (``last_finish_reason`` "stop", or "length" when no end token appeared
        or the cut applied). Repetition penalty does not apply.

        Raises GrammarUnsupportedError when *grammar* is set, and
        ContextCapacityExceededError when the prompt leaves too little of the
        diffusion window for a reply; both before any native call."""
        from localm.debuglog import logger
        from localm.inference.backends.base import (
            GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE, ContextCapacityExceededError,
            GrammarUnsupportedError)
        if grammar:
            raise GrammarUnsupportedError(GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE)
        with self._inference_lock:
            if not self._model_ptr:
                raise RuntimeError("Model not loaded")
            self.last_finish_reason = "stop"
            n_input = len(prompt_tokens)
            if n_input == 0:
                return
            try:
                params = _diffusion.resolve_params(
                    architecture=self.architecture, n_input=n_input,
                    max_tokens=(max_new_tokens if max_new_tokens > 0
                                else _diffusion.DEFAULT_MAX_TOKENS),
                    canvas_tokens=self._diffusion_max_tokens,
                    steps=self._diffusion_steps,
                    capacity=self._diffusion_capacity,
                    mask_token_id=self._diffusion_mask,
                    shift_logits=self._diffusion_shift_logits,
                    temperature=temperature, top_k=top_k, top_p=top_p,
                    seed=self._seed if seed is None else seed)
            except _diffusion.DiffusionConfigError as exc:
                raise ContextCapacityExceededError(
                    f"{exc}. Start a new chat or shorten the message.") from exc
            params.validate(n_input)
            reply_total = max(1, _diffusion.reply_steps(params, n_input))
            logger.info(
                "gguf diffusion: %d prompt token(s), canvas %d, %d step(s), "
                "algorithm %d, schedule %d", n_input, params.max_length - n_input,
                params.steps, params.algorithm, params.schedule)

            last_tenth = [-1]

            def _on_step(step: int, _total: int, _canvas: list[int]) -> bool:
                if self._stop.is_set() or (should_stop is not None and should_stop()):
                    return False
                if on_status is not None:
                    tenth = min(10, step * 10 // reply_total)
                    if tenth != last_tenth[0]:
                        last_tenth[0] = tenth
                        on_status(f"Denoising reply ({tenth * 10}%)...")
                return True

            @contextlib.contextmanager
            def _guard():
                with self._gen_lock:
                    if self._stop.is_set() or self._ctx_ptr is None:
                        raise _DiffusionStopped()
                    yield

            native = None
            _ctx = _stderr_ctx_for_generate(self._verbose)
            _t0 = time.monotonic()
            try:
                with self._gen_lock:
                    tokenizer = self._tokenizer
                    if self._stop.is_set() or self._ctx_ptr is None or tokenizer is None:
                        self.last_finish_reason = "error"
                        return
                    native = _diffusion.NativeCanvas(
                        api, self._ctx_ptr, tokenizer._vocab,
                        api.llama_vocab_n_tokens(tokenizer._vocab),
                        params, _guard)
                with _ctx():
                    canvas = _diffusion.denoise(native, prompt_tokens, params, _on_step)
            except _DiffusionStopped:
                self.last_finish_reason = "error"
                return
            finally:
                if native is not None:
                    with self._gen_lock:
                        native.close()
            if canvas is None:
                logger.info("gguf diffusion: stopped before the reply was complete")
                self.last_finish_reason = "error" if self._stop.is_set() else "stop"
                return
            stops = getattr(self, "_stop_strings", _STOP_STRINGS)
            stop_ids = getattr(self, "_stop_token_ids", frozenset())

            def _ends_reply(token: int) -> bool:
                if tokenizer.is_eog(token) or token in stop_ids:
                    return True
                piece = tokenizer.token_to_piece_bytes(token)
                return piece.decode("utf-8", "replace") in stops

            reply, ended = _diffusion.reply_tokens(
                canvas, n_input, params.mask_token_id, _ends_reply)
            if max_new_tokens > 0 and len(reply) > max_new_tokens:
                reply = reply[:max_new_tokens]
                ended = False
            self.last_finish_reason = "stop" if ended else "length"
            logger.info("gguf diffusion: %d reply token(s) in %.2fs (finish=%s)",
                        len(reply), time.monotonic() - _t0, self.last_finish_reason)
        yield from reply

    @staticmethod
    def _messages_with_markers(messages: list[dict], marker: str,
                               audio_rate: int = 0, should_stop=None):
        """Return (text_messages, media): a copy of *messages* where each image
        and audio content part is replaced by *marker* in the text, plus the
        decoded media in marker order: an image as ``(w, h, rgb_bytes)``, an
        ``input_audio`` part as an ``AudioClip`` of mono samples at *audio_rate*
        Hz. The templated text_messages carry the marker so mtmd_tokenize can
        splice each item in at its place.

        Raises ``AudioInputError`` for an audio part when *audio_rate* is 0 and
        for a clip that cannot be decoded, ``VisionInputError`` for an image that
        cannot be decoded or fetched, and ``AudioDecodeCancelled`` once *should_stop* returns True
        while an audio clip decodes."""
        from localm.inference.backends.base import (
            AUDIO_UNSUPPORTED_MESSAGE, AudioInputError, UnsupportedInputError, VisionInputError)
        from localm.inference.media import (
            ImageBudget, decode_audio_clip, decode_image_url)
        from localm.netpolicy import NetworkPolicyError

        from .mtmd import AudioClip
        out: list[dict] = []
        media: list = []
        budget = ImageBudget()
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out.append(msg)
                continue
            parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    try:
                        pil = decode_image_url(url, budget=budget, cancelled=should_stop).convert("RGB")
                    except UnsupportedInputError:
                        raise
                    except NetworkPolicyError as e:
                        raise VisionInputError(
                            f"The attached image could not be fetched: {e}") from e
                    except Exception as e:
                        raise VisionInputError(
                            f"The attached image could not be read: "
                            f"{type(e).__name__}: {str(e)[:200]}") from e
                    media.append((pil.width, pil.height, pil.tobytes()))
                    parts.append(marker)
                elif part.get("type") == "input_audio":
                    if not audio_rate:
                        raise AudioInputError(AUDIO_UNSUPPORTED_MESSAGE)
                    spec = part.get("input_audio") or {}
                    samples = decode_audio_clip(
                        spec.get("data", ""), spec.get("format", "wav"), audio_rate,
                        should_stop=should_stop)
                    media.append(AudioClip(samples.tobytes(), len(samples)))
                    parts.append(marker)
                elif part.get("type") == "text":
                    parts.append(part.get("text", ""))
            new_msg = dict(msg)
            new_msg["content"] = "\n".join(p for p in parts if p)
            out.append(new_msg)
        return out, media

    @_ends_quietly_when_exclusive_cancelled
    def _generate_image(
        self,
        messages: list[dict],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        sampling: Optional[dict] = None,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        logprobs: Optional[int] = None,
        cache_prompt: bool = True,
        thinking: Optional[bool] = None,
        opener_box: Optional[list] = None,
        size_box: Optional[list] = None,
    ) -> Iterator[int]:
        """Yield generated token ids for a chat whose prompt includes image(s)
        or audio clip(s). *thinking* is passed to the chat template renderer
        (``_apply_model_template``) and to ``thinking_prompt``; *opener_box*,
        when given, gets the rendered prompt's ``reply_opener_of`` appended
        before the first token is yielded, and *size_box* the prompt's token
        count before the context is sized for it.

        The media+text prompt is evaluated into the KV cache by
        :meth:`_prefill_vision`, which keeps the part of the cache an earlier
        image turn left that still matches (nothing with ``cache_prompt=False``:
        the cache is emptied first); sampling then continues exactly like
        the text loop, with the same grammar handling. The text path's
        KV record (``_cached_tokens``) is left empty, so the next text turn
        prefills from scratch.

        BOUNDARY LOGGING: same scheme as _generate (prefill start/complete,
        decode entered, complete/aborted with phase and token count). The
        "vision" tag on every line distinguishes it from _generate's in a shared
        debug log.

        Structural note: unlike _generate's single contiguous scope, this
        method's _ctx()/dedup_native_stderr usage is re-entered per native call
        - see the comment at that call site before restructuring it.

        While the model and its projector are loaded, the images and audio
        clips are decoded before the model is taken, so other replies keep
        running meanwhile; a stop published with
        ``stream_stop_check`` during an audio decode ends the call with no
        output and ``last_finish_reason`` "stop". A model with parallel slots
        then runs the rest inside the slot scheduler's exclusive section: it
        starts once the text replies in flight have ended, and no new one
        starts until it is done."""
        from localm.inference.backends.base import stream_stop_requested
        from localm.inference.media import AudioDecodeCancelled
        mtmd = getattr(self, "_mtmd", None)
        decoded = None
        if self._model_ptr and mtmd is not None:
            try:
                decoded = self._messages_with_markers(
                    messages, mtmd.marker, getattr(mtmd, "audio_sample_rate", 0),
                    should_stop=stream_stop_requested)
            except AudioDecodeCancelled:
                self.last_finish_reason = "stop"
                return
        if self._slots is not None:
            from localm.inference.backends.base import WAITING_FOR_MODEL_STATUS
            exclusive = self._slots.exclusive(
                on_wait=(lambda: on_status(WAITING_FOR_MODEL_STATUS)) if on_status else None,
                stop_requested=stream_stop_requested)
        else:
            exclusive = contextlib.nullcontext()
        with exclusive, self._inference_lock, self._prefill_progress_to(on_status):
            if (not self._model_ptr or getattr(self, "_mtmd", None) is None
                    or decoded is None):
                raise RuntimeError("vision is not available on this model")
            text_messages, images = decoded

            from localm.debuglog import logger
            # A media turn never speculates: this loop has no draft context, and
            # upstream's own driver skips media batches for the same reason - the
            # draft head reads its hidden state from a batch's embd slot and
            # media embeddings arrive in that same slot.
            from localm.inference.backends.base import (
                messages_contain_audio, messages_contain_image)
            skip_reason = ("audio" if messages_contain_audio(messages)
                           and not messages_contain_image(messages) else "image")
            self.mtp_skipped = (skip_reason if self._mtp_ctx_ptr is not None and self._mtp_usable
                                else "")
            self.mtp_active_this_call = False
            self.mtp_call_status = ""
            self.mtp_drafted = 0
            self.mtp_accepted = 0
            self.mtp_steps = 0
            self.mtp_paused_steps = 0
            self._draft_source().skip_call(skip_reason)
            logger.info("gguf generate (vision): prefill starting")
            _t0 = time.monotonic()
            tokens_generated = 0
            in_decode = False
            sampler = None
            scorer = None
            try:
                prompt, fallback_reason = _apply_model_template(
                    self._model_ptr, text_messages, thinking)
                if fallback_reason:
                    self.chat_template_fallback_reason = fallback_reason
                if thinking is not None:
                    prompt = thinking_prompt(
                        prompt, api.llama_model_chat_template(self._model_ptr), thinking)
                if opener_box is not None:
                    opener_box.append(reply_opener_of(
                        prompt, None if grammar_lazy else grammar, self._grammar_takes))
                bos_markers = ("<bos>", "<s>", "﻿")
                add_special = not any(prompt.startswith(m) for m in bos_markers)
                # mtmd_tokenize runs the same pre-tokenizer over the text parts
                # of this prompt, so the vision path needs the same check the
                # text path gets in _Tokenizer.encode.
                self._loaded_tokenizer().check(prompt)

                # Stays on _quiet_stderr rather than _generate()'s
                # dedup_native_stderr: below, _ctx() is entered once for the mtmd
                # prefill AND AGAIN INSIDE THE PER-TOKEN LOOP (the llama_decode
                # call further down), never hoisted to one contiguous scope the
                # way _generate() is. dedup_native_stderr spins up a background
                # reader thread per entry, so re-entering it per token would both
                # reset its dedup grouping on every token (defeating it) and pay
                # real thread-creation cost per token, which is the anti-pattern
                # dedup_native_stderr's own docstring warns against. Widening this
                # path needs the same per-call-not-per-token restructuring
                # _generate() has.
                _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
                with self._gen_lock:
                    if self._stop.is_set() or self._ctx_ptr is None:
                        return
                    with _ctx():
                        vprompt = self._mtmd.tokenize(prompt, images, add_special=add_special)
                        try:
                            # Sizes the context from the tokenized prompt before
                            # any evaluation; a prompt over n_ctx_max raises
                            # ContextCapacityExceededError here.
                            n_prompt = vprompt.n_tokens
                            if size_box is not None:
                                size_box.append(n_prompt)
                            budget_cut = self._budget_cut(n_prompt, max_new_tokens)
                            max_new_tokens = self._fit_generation_budget(n_prompt, max_new_tokens)
                            encoded_before = self._mtmd.encode_count
                            self.last_finish_reason = "stop"
                            # If unlimited (<= 0), reserve the same modest chunk
                            # _generate does rather than sizing for a runaway reply.
                            initial_budget = max_new_tokens if max_new_tokens > 0 else 512
                            needed = n_prompt + initial_budget + 64
                            from .mtmd import MtmdGpuEncodeFailed
                            if not cache_prompt:
                                self._vision_kv = None
                            try:
                                pos, reused = self._prefill_vision(vprompt, needed, on_status)
                            except MtmdGpuEncodeFailed:
                                # One CPU retry per model load: retry_on_cpu()
                                # returns False once the projector is on the CPU.
                                # The retry re-tokenizes and evaluates from an
                                # empty KV cache.
                                if not self._mtmd.retry_on_cpu():
                                    raise
                                if on_status:
                                    from localm.inference.backends.base import (
                                        AUDIO_CPU_FALLBACK_STATUS, VISION_CPU_FALLBACK_STATUS)
                                    kinds = {c.kind for c in vprompt.chunks
                                             if c.tokens is None}
                                    on_status(AUDIO_CPU_FALLBACK_STATUS
                                              if kinds == {"audio"}
                                              else VISION_CPU_FALLBACK_STATUS)
                                vprompt.free()
                                vprompt = self._mtmd.tokenize(
                                    prompt, images, add_special=add_special)
                                self._vision_kv = None
                                pos, reused = self._prefill_vision(vprompt, needed)
                            encoded = self._mtmd.encode_count - encoded_before
                            text_tokens = [t for c in vprompt.chunks for t in c.tokens or ()]
                        finally:
                            vprompt.free()

                n_audio = sum(1 for m in images if not isinstance(m, tuple))
                logger.info(
                    "gguf generate (vision): prefill complete in %.2fs, "
                    "%d image(s), %d audio clip(s), %d media chunk(s) encoded, "
                    "%d of %d position(s) reused", time.monotonic() - _t0,
                    len(images) - n_audio, n_audio, encoded, reused, pos)
                self._say_kv_ram(on_status)
                if on_status:
                    on_status("Generating response...")

                sampler = _build_sampler(
                    vocab=self._tokenizer._vocab,
                    temperature=temperature, top_k=top_k, top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    seed=self._seed if seed is None else (seed & 0xFFFFFFFF),
                    grammar=grammar,
                    grammar_lazy=grammar_lazy,
                    grammar_triggers=grammar_triggers,
                    history=text_tokens,
                    window=self._whole_window(),
                    **(sampling or {}),
                )
                scorer = self._logprob_scorer(logprobs)
                in_decode = True
                logger.info("gguf generate (vision): entering decode loop")
                _decode_t0 = time.monotonic()
                # max_new_tokens <= 0 is this codebase's "unlimited" sentinel
                # (see _generate's identical while condition, and
                # _fit_generation_budget's docstring) - a `for _ in
                # range(max_new_tokens)` loop treats 0/negative as "generate
                # nothing" instead, which used to make a vision reply end
                # silently with zero tokens whenever max_tokens was set to
                # unlimited.
                while max_new_tokens <= 0 or tokens_generated < max_new_tokens:
                    with self._gen_lock:
                        if self._stop.is_set() or self._ctx_ptr is None:
                            self.last_finish_reason = "error"
                            break
                        # No explicit accept: llama_sampler_sample() accepts
                        # internally (see the note in _generate).
                        token = _sample_token(sampler, self._ctx_ptr, -1)
                        eog = self._tokenizer.is_eog(token)
                        emit = (token if scorer is None or eog
                                else scorer.score(self._ctx_ptr, -1, token))
                    if eog:
                        break
                    yield emit
                    with self._gen_lock:
                        if self._stop.is_set() or self._ctx_ptr is None:
                            self.last_finish_reason = "error"
                            break
                        batch = self._create_batch([token], pos, logits_at_last_only=True)
                        with _ctx():
                            ret = api.llama_decode(self._ctx_ptr, batch)
                        if ret != 0:
                            self.last_finish_reason = "length"
                            self._vision_kv = None
                            api.llama_batch_free(batch)
                            break
                        api.llama_batch_free(batch)
                        pos += 1
                        tokens_generated += 1
                    # Coarse heartbeat - DEBUG not INFO, see _DECODE_PROGRESS_INTERVAL.
                    if (tokens_generated
                            and tokens_generated % _DECODE_PROGRESS_INTERVAL == 0):
                        logger.debug(
                            "gguf generate (vision): decode progress, %d "
                            "token(s) in %.2fs",
                            tokens_generated, time.monotonic() - _decode_t0)
                    if max_new_tokens > 0 and tokens_generated >= max_new_tokens:
                        self.last_finish_reason = "length"
                        self._say_budget_cut(on_status, tokens_generated, max_new_tokens,
                                             budget_cut)
                        break
                logger.info(
                    "gguf generate (vision): complete, %d token(s) in %.2fs, "
                    "finish_reason=%s", tokens_generated,
                    time.monotonic() - _decode_t0, self.last_finish_reason)
            except GeneratorExit:
                logger.info(
                    "gguf generate (vision): aborted (cancelled) during %s, "
                    "%d token(s) generated",
                    "decode" if in_decode else "prefill", tokens_generated)
                raise
            except Exception:
                logger.info(
                    "gguf generate (vision): aborted (exception) during %s, "
                    "%d token(s) generated",
                    "decode" if in_decode else "prefill", tokens_generated)
                raise
            finally:
                if sampler is not None:
                    _free_sampler(sampler)
                if scorer is not None:
                    scorer.close()

    def _prefill_vision(self, vprompt, needed: int,
                        on_status: Optional[Callable[[str], None]] = None) -> tuple[int, int]:
        """Evaluate the tokenized image prompt *vprompt* (an ``MtmdPrompt``) into
        the KV cache and return ``(n_past, reused)``.

        Keeps the longest prefix of the cache that ``_vision_kv`` shows matches
        *vprompt* (text tokens by id, media chunks by key), stopping at least one
        token or image short of the whole prompt, and evaluates only the rest; *reused* is the
        number of positions kept. Nothing is kept when the context has to grow to
        *needed* tokens, when ``_can_reuse_kv`` refuses, when there is no record,
        or when the cache cannot drop its tail. Media chunks go through
        ``MtmdContext.eval_media_chunk``, so an image whose embeddings are cached
        is not encoded again, and the cache then keeps only this prompt's images.

        Through *on_status* it emits ``"Processing prompt..."`` when nothing has
        to be encoded; otherwise ``"Encoding image (GPU)..."`` (or audio, or CPU,
        for the first chunk to encode) before the evaluation starts, again before
        each further encode, and ``"Processing prompt..."`` while each encoded
        chunk is decoded. A status equal to the one before it is not repeated. Raises ``MtmdGpuEncodeFailed`` or
        ``VisionInputError`` when evaluation fails, leaving ``_vision_kv`` None.
        Caller must hold ``_gen_lock``."""
        from localm.inference.backends.base import VisionInputError

        units: list[tuple[object, int]] = []
        starts: list[int] = []
        for chunk in vprompt.chunks:
            starts.append(len(units))
            if chunk.tokens is not None:
                units.extend((tok, 1) for tok in chunk.tokens)
            else:
                key = chunk.key if chunk.key is not None else object()
                units.append((key, chunk.n_pos))

        keep = 0
        if needed > self._ctx_capacity:
            self._prefill_fresh_context([], needed)
        elif self._can_reuse_kv(needed) and self._rightsize_context([], needed):
            pass
        elif self._vision_kv is not None and self._can_reuse_kv(needed):
            keep = min(_common_prefix_len(self._vision_kv, units), len(units) - 1)
            if keep > 0:
                keep_pos = sum(n_pos for _, n_pos in units[:keep])
                mem = api.llama_get_memory(self._ctx_ptr)
                if not self._go_back(mem, 0, keep_pos):
                    keep = 0
            if keep <= 0:
                keep = 0
                self._reset_kv_for_image()
        else:
            self._reset_kv_for_image()
        self._vision_kv = None

        say: Optional[Callable[[str], None]] = None
        if on_status:
            said: list[Optional[str]] = [None]

            def say_once(text: str) -> None:
                if text != said[0]:
                    said[0] = text
                    on_status(text)
            say = say_once
            encoding = [
                chunk.kind for chunk, start in zip(vprompt.chunks, starts, strict=True)
                if chunk.tokens is None and start >= keep
                and not self._mtmd.has_embedding(chunk.key)]
            if not encoding:
                say_once("Processing prompt...")
            else:
                noun = "audio" if encoding[0] == "audio" else "image"
                where = "GPU" if getattr(self._mtmd, "on_gpu", False) else "CPU"
                say_once(f"Encoding {noun} ({where})...")

        n_ctx = api.llama_n_ctx(self._ctx_ptr)
        n_batch = min(n_ctx, 2048) if n_ctx else 512
        reused = sum(n_pos for _, n_pos in units[:keep])
        pos = reused
        for chunk, start in zip(vprompt.chunks, starts, strict=True):
            if chunk.tokens is not None:
                rest = chunk.tokens[min(max(keep - start, 0), len(chunk.tokens)):]
                if rest:
                    pos = self._decode_vision_text(rest, pos, n_batch)
            elif start >= keep:
                pos = self._mtmd.eval_media_chunk(self._ctx_ptr, chunk, pos, n_batch,
                                                  on_status=say)
        if pos <= 0 or (n_ctx and pos > n_ctx):
            raise VisionInputError(
                f"the image prompt ended at an implausible position "
                f"(n_past={pos}, context size={n_ctx}) - refusing to generate "
                f"from a likely-corrupted KV state")
        self._vision_kv = units
        self._mtmd.retain_embeddings(
            chunk.key for chunk in vprompt.chunks if chunk.key is not None)
        return pos, reused

    def _decode_vision_text(self, tokens, pos: int, n_batch: int) -> int:
        """Decode the prompt *tokens* at positions starting at *pos*, *n_batch* at
        a time, and return the position after them. A failed decode raises
        ``MtmdGpuEncodeFailed`` while the projector is on the GPU, else
        ``VisionInputError``."""
        from localm.inference.backends.base import VisionInputError

        from .mtmd import MtmdGpuEncodeFailed
        for i in range(0, len(tokens), n_batch):
            piece = list(tokens[i:i + n_batch])
            batch = self._create_batch(piece, pos, logits_at_last_only=True)
            try:
                ret = api.llama_decode(self._ctx_ptr, batch)
            finally:
                api.llama_batch_free(batch)
            if ret != 0:
                exc = MtmdGpuEncodeFailed if self._mtmd.on_gpu else VisionInputError
                raise exc(f"the image prompt could not be evaluated "
                          f"(llama_decode rc={ret})")
            pos += len(piece)
        return pos

    def _fit_generation_budget(self, n_prompt: int, max_new_tokens: int) -> int:
        """
        Clamp the generation budget so prompt + reply fits under n_ctx_max.

        Raises ContextCapacityExceededError when the prompt alone leaves no usable room -
        the conversation has genuinely outgrown the configured ceiling.
        """
        if not self._n_ctx_max:
            return max_new_tokens
        room = self._n_ctx_max - n_prompt - 64
        if room < 32:
            from localm.inference.backends.base import ContextCapacityExceededError
            raise ContextCapacityExceededError(
                f"Conversation ({n_prompt} tokens) has outgrown the model's "
                f"{self._n_ctx_max}-token context window. Start a new chat or "
                f"shorten the conversation."
            )
        return min(max_new_tokens, room)

    @property
    def sampler_families(self) -> tuple[str, ...]:
        """The optional sampler families this runtime can run."""
        return api.supported_samplers()

    def _whole_window(self) -> int:
        """The most tokens a conversation can come to in this model's context."""
        return max(int(self._n_ctx_max or 0), int(self._ctx_capacity or 0))

    def _budget_cut(self, n_prompt: int, max_new_tokens: int) -> int:
        """The context a reply of *max_new_tokens* tokens to a prompt of
        *n_prompt* tokens wanted when :meth:`_fit_generation_budget` lowers its
        budget to the ceiling (``n_prompt + max_new_tokens + 64``), else 0.
        Reads state only."""
        if not self._n_ctx_max or max_new_tokens <= 0:
            return 0
        room = self._n_ctx_max - n_prompt - 64
        return n_prompt + max_new_tokens + 64 if 0 < room < max_new_tokens else 0

    def _say_budget_cut(self, on_status: Optional[Callable[[Any], None]],
                        generated: int, budget: int, cut: int) -> None:
        """Send *on_status* ``protocol.window_short_status`` when a reply ends
        having made *generated* >= *budget* > 0 tokens of a budget the ceiling
        lowered (*cut*, the context the whole budget wanted, from
        :meth:`_budget_cut`; 0 for none) while memory sets that ceiling
        (``_ctx_ceiling_by_memory``)."""
        if budget > 0 and generated >= budget and cut and self._ctx_ceiling_by_memory:
            self._say_window_short(on_status, cut)

    def _target_ctx(self, needed: int) -> int:
        """
        Context size to create for a request needing *needed* tokens:
        grow in n_ctx_grow steps (avoids a rebuild on every turn), never
        below the configured base, capped at n_ctx_max when one is set.
        """
        grow = self._n_ctx_grow
        target = ((needed + grow - 1) // grow) * grow
        target = max(self._n_ctx, target)
        if self._n_ctx_max:
            # _fit_generation_budget guarantees needed <= n_ctx_max here
            target = min(target, self._n_ctx_max)
        return target

    # Whether the context ceiling (_n_ctx_max) is set by the memory available
    # rather than by the model's trained window or a fixed n_ctx_max.
    _ctx_ceiling_by_memory = False

    # Seconds after a failed check before a KV cache kept in system RAM is
    # checked against free VRAM again.
    _KV_PROMOTE_RETRY_S = 20.0
    _kv_promote_after = 0.0

    # A reply is judged slow when its main decode steps per second fall under
    # this share of the rate expected at its KV depth and placement.
    _DECODE_SLOW_RATIO = 0.4
    # Fewest main decode steps a reply needs before its rate is judged.
    _DECODE_MIN_STEPS = 32
    # Depth offset of the expected-rate bound in _note_decode_rate.
    _DECODE_DEPTH_SLACK = 2048
    # Seconds after a refresh before the next one, doubling per refresh up to
    # the maximum, back to the base after a reply at the expected rate.
    _DECODE_REFRESH_BACKOFF_S = 60.0
    _DECODE_REFRESH_BACKOFF_MAX_S = 960.0
    _decode_judged = True                    # set at load, see __init__
    _decode_samples: Optional[dict] = None   # (kv in vram, depth bucket) -> (rate, depth)
    _decode_refresh: Optional[tuple[float, float]] = None  # (rate, expected) of the slow reply
    _decode_refresh_after = 0.0              # no refresh is marked before this time.monotonic()
    _decode_refresh_at: Optional[float] = None  # time.monotonic() of the last refresh
    _decode_refresh_backoff = 60.0

    # Shared system memory a process fully on a GPU may hold before
    # _note_residency reports it: at least _RESIDENCY_SHARED_MIN bytes and at
    # least _RESIDENCY_SHARED_RATIO of the process's dedicated VRAM.
    _RESIDENCY_SHARED_MIN = 1536 * 1024 ** 2
    _RESIDENCY_SHARED_RATIO = 0.15
    # Seconds between two residency checks while no context is recreated.
    _RESIDENCY_RECHECK_S = 60.0
    _residency_watch = False           # set by __init__; read by _note_residency
    _residency_check_after = 0.0       # time.monotonic(); due at the next request
    _residency_reported = False        # the current over-threshold spell was logged
    _residency_unavailable_said = False

    def _prime_residency_counters(self) -> Optional[threading.Thread]:
        """On Windows, for a load ``_note_residency`` checks, open this
        process's ``GPU Process Memory`` query on a daemon thread so the
        first check does not pay the one-time PDH setup. Returns the started
        thread, or None when nothing is checked. Never raises."""
        import sys
        if sys.platform != "win32" or not self._decode_judged:
            return None
        from localm import gpu_usage
        try:
            t = threading.Thread(target=gpu_usage.process_gpu_memory,
                                 name="localm-residency-prime", daemon=True)
            t.start()
        except RuntimeError:
            return None   # the first check opens the query instead. See test_a_failed_prime_still_checks
        return t

    def _note_residency(self) -> None:
        """On Windows, log at INFO when this process holds at least
        ``_RESIDENCY_SHARED_MIN`` bytes and ``_RESIDENCY_SHARED_RATIO`` of its
        dedicated VRAM of video memory in shared system memory
        (``gpu_usage.process_paged_vram``, which leaves pinned host memory
        out), once per spell: the next line follows only after a reading under
        that threshold, which is logged at INFO too. The line names this
        process's own video memory budget as the cause when its DXGI usage is
        over that budget, else other programs' VRAM use.

        Reads at most once per ``_RESIDENCY_RECHECK_S`` seconds, and at the
        first call after a load or a context recreate. Does nothing on other
        platforms, for an instance ``__init__`` did not build, while
        ``_decode_judged`` is False, or while the KV cache is in system RAM.
        The first reading that cannot be taken is logged at INFO with the
        reason; such a reading reports nothing.
        Never raises. Caller holds ``_gen_lock``."""
        import sys
        if (sys.platform != "win32" or not self._residency_watch or not self._decode_judged
                or not self._ctx_ptr or self._offload_kqv is False):
            return
        now = time.monotonic()
        if now < self._residency_check_after:
            return
        self._residency_check_after = now + self._RESIDENCY_RECHECK_S
        from localm import gpu_usage
        from localm.debuglog import logger
        reading = gpu_usage.process_paged_vram()
        if reading.paged is None:
            if not self._residency_unavailable_said:
                self._residency_unavailable_said = True
                logger.info("gguf model: whether Windows holds this model's GPU memory in "
                            "shared system memory is not checked: %s", reading.why)
            return
        dedicated, shared = reading.dedicated, reading.paged
        over = (shared >= self._RESIDENCY_SHARED_MIN
                and shared >= self._RESIDENCY_SHARED_RATIO * dedicated)
        if over and not self._residency_reported:
            self._residency_reported = True
            if reading.usage > reading.budget:
                cause = (". This model needs more than the %.2f GB of VRAM Windows lets "
                         "this process keep resident; a shorter conversation or a lower "
                         "n_ctx_max keeps it in VRAM" % (reading.budget / 1024 ** 3))
            else:
                cause = " until other programs release VRAM and Windows moves it back"
            logger.info("gguf model: Windows holds %.2f GB of this model's GPU memory in "
                        "shared system memory (%.2f GB in VRAM), so replies run slower%s",
                        shared / 1024 ** 3, dedicated / 1024 ** 3, cause)
        elif not over and self._residency_reported:
            self._residency_reported = False
            logger.info("gguf model: Windows moved this model's GPU memory back to VRAM "
                        "(%.2f GB in VRAM, %.2f GB in shared system memory)",
                        dedicated / 1024 ** 3, shared / 1024 ** 3)

    def _note_decode_rate(self, steps: int, seconds: float, depth: float) -> None:
        """Record a finished reply that ran *steps* main decode steps in
        *seconds* of native time at a mean KV depth of *depth* cells, with the
        live context's KV placement.

        The expected rate at *depth* is the largest
        ``rate * min(1, (d + _DECODE_DEPTH_SLACK) / (depth + _DECODE_DEPTH_SLACK))``
        over the replies recorded at this placement (one per power-of-two depth
        bucket, the fastest), a lower bound on a healthy rate while a step costs
        ``a + b * depth`` with ``a >= _DECODE_DEPTH_SLACK * b``. A reply under
        ``_DECODE_SLOW_RATIO`` of it marks the context for a refresh at the next
        ``_rightsize_plan`` unless a refresh ran less than the backoff ago.
        Replies with fewer than ``_DECODE_MIN_STEPS`` steps are ignored, and
        every reply is ignored on platforms other than Windows and when
        ``_decode_judged`` is False (a load not fully on a GPU). Caller holds
        ``_gen_lock``."""
        import sys
        if (sys.platform != "win32" or not self._decode_judged
                or steps < self._DECODE_MIN_STEPS
                or seconds <= 0 or not self._ctx_ptr):
            return
        rate = steps / seconds
        depth = max(0.0, float(depth))
        placement = self._offload_kqv is not False
        samples = self._decode_samples
        if samples is None:
            samples = self._decode_samples = {}
        slack = self._DECODE_DEPTH_SLACK
        expected = max((r * min(1.0, (d + slack) / (depth + slack))
                        for (p, _b), (r, d) in samples.items() if p == placement),
                       default=0.0)
        if (expected and rate < self._DECODE_SLOW_RATIO * expected
                and self._decode_refresh is None
                and time.monotonic() >= self._decode_refresh_after):
            self._decode_refresh = (rate, expected)
        key = (placement, int(depth).bit_length())
        best = samples.get(key)
        if best is None or rate > best[0]:
            samples[key] = (rate, depth)

    def _consume_decode_refresh(self) -> None:
        """Make the residency check due at the next ``_note_residency`` because
        the context is being recreated. When a decode-rate refresh is pending,
        clear it and start the backoff before the next one:
        ``_DECODE_REFRESH_BACKOFF_S`` when the last refresh was longer than
        ``_DECODE_REFRESH_BACKOFF_MAX_S`` ago (or there was none), else double
        the last backoff, at most ``_DECODE_REFRESH_BACKOFF_MAX_S``. Caller
        holds ``_gen_lock``."""
        self._residency_check_after = 0.0
        if self._decode_refresh is None:
            return
        self._decode_refresh = None
        now = time.monotonic()
        last = self._decode_refresh_at
        if last is None or now - last > self._DECODE_REFRESH_BACKOFF_MAX_S:
            backoff = self._DECODE_REFRESH_BACKOFF_S
        else:
            backoff = min(self._decode_refresh_backoff * 2, self._DECODE_REFRESH_BACKOFF_MAX_S)
        self._decode_refresh_backoff = backoff
        self._decode_refresh_at = now
        self._decode_refresh_after = now + backoff

    def _rightsize_plan(self, needed: int, others: int = 0) -> Optional[tuple[int, bool]]:
        """``(n_ctx, offload_kqv)`` for a context to recreate before a request
        of *needed* cells that the live context can already hold, or None to
        keep the live context. *others* counts the cells other sequences'
        caches hold.

        Shrinks to ``_target_ctx(needed + others)`` when that is at most half
        the live capacity, with the KV cache in VRAM unless ``_vram_check``
        answers False. Otherwise, when the live KV cache is in system RAM,
        moves it to VRAM at the same size once ``_vram_check`` answers True,
        or else at ``_target_ctx(needed + others)`` when that is smaller and
        ``_vram_check`` answers True for it; the check is not asked again for
        ``_KV_PROMOTE_RETRY_S`` seconds after it is asked. Otherwise, when
        ``_note_decode_rate`` marked the context for a refresh, recreates it at
        the same size and KV placement. Runs ``_note_residency`` first whenever
        the live context holds *needed*.
        Caller holds ``_gen_lock``. ``_vram_check`` may raise."""
        if not self._ctx_ptr or needed > self._ctx_capacity:
            return None
        self._note_residency()
        capacity = self._ctx_capacity
        target = self._target_ctx(needed + max(0, others))
        shrink = target <= capacity // 2
        promote = self._offload_kqv is False
        refresh = self._decode_refresh is not None
        if not (shrink or promote or refresh):
            return None
        check = getattr(self, "_vram_check", None)
        if not shrink:
            now = time.monotonic()
            if promote and check is not None and now >= self._kv_promote_after:
                self._kv_promote_after = now + self._KV_PROMOTE_RETRY_S
                if target >= capacity:
                    if check(capacity, capacity) is True:
                        return capacity, True
                elif check(capacity, capacity, hint=False) is True:
                    return capacity, True
                elif check(target, capacity, hint=False) is True:
                    return target, True
            if refresh:
                return capacity, self._offload_kqv is not False
            return None
        decision = check(target, capacity) if check is not None else None
        return target, decision is not False

    # Cells a budgeted reply reserves at first when its whole budget would put
    # the KV cache in system RAM or past the OS video memory budget
    # (``_step_reserve``), grown as the reply runs.
    RESERVE_STEP = 512
    RESERVE_PAD = 64

    def _step_reserve(self, needed: int, step: int, others: int = 0) -> int:
        """The cells to reserve now for a reply that needs at most *needed*:
        *step* when a context sized for *needed* would keep its KV cache in
        system RAM (``_vram_check`` answers False, which includes a growth past
        the OS video memory budget) while one sized for *step* keeps it in VRAM;
        else *needed*.

        When the live context holds *needed*, *others* counts the cells other
        sequences' caches hold (as in ``_rightsize_plan``), the answer is
        *needed* without asking ``_vram_check`` while its KV cache is in VRAM
        or while the promotion check is held off (``_kv_promote_after``).
        Asks ``_vram_check`` with ``hint=False``, at most twice, *step* first.
        Never asks when the two sizes round to the same context. Never
        raises: a raising check answers *needed*, logged at INFO. Caller holds
        ``_gen_lock``."""
        check = getattr(self, "_vram_check", None)
        if step >= needed or check is None:
            return needed
        capacity = self._ctx_capacity if self._ctx_ptr else 0
        if self._ctx_ptr and needed <= capacity:
            if self._offload_kqv is not False or time.monotonic() < self._kv_promote_after:
                return needed
            extra = max(0, others)
        else:
            extra = 0
        small = self._target_ctx(step + extra)
        full = self._target_ctx(needed + extra)
        if small >= full:
            return needed
        try:
            if check(small, capacity, hint=False) is not True:
                return needed
            if check(full, capacity, hint=False) is not False:
                return needed
        except Exception as exc:
            from localm.debuglog import logger
            logger.info("gguf context: reserving the whole reply, the VRAM check raised %s",
                        type(exc).__name__)
            return needed
        from localm.debuglog import logger
        logger.info("gguf context: reserving %d of %d cells, a %d-token context keeps the "
                    "KV cache resident in VRAM where a %d-token one would not", step, needed,
                    small, full)
        return step

    def _log_rightsize(self, n_ctx: int, offload_kqv: bool) -> None:
        """Log at INFO that the live context is replaced by one of *n_ctx*
        cells with its KV cache in VRAM (*offload_kqv*) or system RAM; for a
        refresh at the same size and placement, with the slow reply's rate."""
        from localm.debuglog import logger
        slow = self._decode_refresh
        if (slow is not None and n_ctx == self._ctx_capacity
                and offload_kqv == (self._offload_kqv is not False)):
            logger.info("gguf context: recreating the %d-token context (KV cache in %s): "
                        "the last reply decoded at %.1f steps/s where %.1f was expected",
                        n_ctx, "VRAM" if offload_kqv else "system RAM", slow[0], slow[1])
            return
        logger.info("gguf context: replacing the %d-token context (KV cache in %s) "
                    "with a %d-token one (KV cache in %s)", self._ctx_capacity,
                    "VRAM" if self._offload_kqv else "system RAM", n_ctx,
                    "VRAM" if offload_kqv else "system RAM")

    def _rightsize_context(self, prompt_tokens: list[int], needed: int,
                           keep_prefix: bool = True) -> bool:
        """Recreate the live context per ``_rightsize_plan(needed)`` and
        prefill *prompt_tokens* into it. True when the context was replaced,
        False when the live one is kept (no plan, or ``_vram_check`` raised,
        logged at INFO). When a plan with the KV cache in VRAM cannot create
        its context, the same size is created with the KV cache in system RAM
        instead (``ram_fallback``). Raises what ``_prefill_fresh_context``
        raises otherwise. Caller holds ``_gen_lock``."""
        from localm.debuglog import logger
        try:
            plan = self._rightsize_plan(needed)
        except Exception as exc:
            logger.info("gguf context: keeping the live context, the VRAM check "
                        "raised %s", type(exc).__name__)
            return False
        if plan is None:
            return False
        self._log_rightsize(*plan)
        self._prefill_fresh_context(prompt_tokens, needed, plan, ram_fallback=True,
                                    keep_prefix=keep_prefix)
        return True

    def _one_slot_reason(self) -> str:
        """Why this model always answers one request at a time, "" when it does
        not."""
        if self.is_encoder_decoder:
            return "encoder-decoder models answer one request at a time"
        if self.is_diffusion:
            return "diffusion models answer one request at a time"
        if self._spec_source_name != SPEC_OFF:
            return "speculative drafting is on"
        return ""

    def _resolve_parallel(self, requested: int, n_ctx: int) -> tuple[int, str]:
        """The sequences this model's context holds for *requested* slots, and
        why it holds fewer ("" when it does not).

        One slot for an encoder-decoder or diffusion model, a model with a draft
        source, or a runtime without the llama_memory_* API. Otherwise at most
        *requested*, lowered until it divides the context's ``n_ubatch``."""
        try:
            want = int(requested)
        except (TypeError, ValueError):
            want = 1
        if want <= 1:
            return 1, ""
        reason = self._one_slot_reason()
        if reason:
            return 1, reason
        if not self._memory_api_available():
            return 1, "this llama.cpp runtime cannot manage separate sequences"
        n_ubatch = min(n_ctx, getattr(self, "_n_ubatch", 0) or 2048)
        slots = want
        while slots > 1 and n_ubatch % slots:
            slots -= 1
        if slots < want:
            return slots, "the batch size %d is not a multiple of %d" % (n_ubatch, want)
        return slots, ""

    def _apply_parallel_params(self, cp) -> None:
        """Give context params *cp* one unified KV cache shared by
        ``n_parallel`` sequences. Leaves *cp* untouched for one slot."""
        if self.n_parallel > 1:
            cp.n_seq_max = self.n_parallel
            cp.kv_unified = True

    # Growth of this process's video memory in shared system memory
    # (_paged_gpu_bytes) over a context rebuild past which the new context
    # counts as having pushed memory out of VRAM.
    _KV_SPILL_BYTES = 512 * 1024 ** 2
    # Set once an unmeasurable spill check was logged (_spill_moved).
    _spill_unmeasured_said = False
    # True while the live context was made with the KV cache in system RAM
    # after the video memory guard refused it in VRAM (_init_context).
    _kv_downgraded = False
    # Bytes of the live context the guard knowingly let be created outside video
    # memory (_init_context).
    _born_outside = 0
    # _born_outside of the context that was live when the worker's budget watch
    # read this process's shared GPU memory after the load; None when not read.
    _born_outside_at_baseline: Optional[int] = None

    # True when the native runtime ships no GPU backend; set by GgufWorker.load.
    runtime_has_no_gpu = False

    def _ram_refusal(self, target: int, offload_kqv: bool) -> ContextCapacityExceededError:
        """The error for a context of *target* cells that ``_ram_check``
        answers "no" for. Its text puts the KV cache in VRAM only with
        *offload_kqv*, a layer on a GPU and a runtime with a GPU backend."""
        in_vram = offload_kqv and not (getattr(self, "_cpu_only", False)
                                       or self.runtime_has_no_gpu)
        current = int(self._ctx_capacity) if self._ctx_ptr else 0
        return ContextCapacityExceededError(
            f"A {target:,}-token context with the KV cache in "
            f"{'VRAM' if in_vram else 'system RAM'} does not fit the available "
            f"system RAM; the {current:,}-token context is kept.")

    def _recreate_slots_context(self, target: int, offload_kqv: bool) -> None:
        """Replace the context with an empty one of *target* cells for the slot
        scheduler. Caller holds ``_gen_lock``. Raises
        ContextCapacityExceededError, with the live context kept and emptied
        (:meth:`_clear_live_memory`), when ``_ram_check`` answers "no", and with
        an empty context of the previous size and KV placement created again
        when the new context cannot be created; RuntimeError when the previous
        one cannot be created again either; the model then has no context
        until the next recreate.

        With *offload_kqv* on Windows, a new context after which this
        process's video memory in shared system memory
        (:func:`_paged_gpu_bytes`, :meth:`_spill_moved`) is more than
        ``_KV_SPILL_BYTES`` above its reading before the old context was freed
        is logged at INFO and left as it is: Windows moved part of the model's
        memory to shared GPU memory, and replies run somewhat slower. Bytes of
        the new context the video memory guard let be created outside video
        memory are not counted as moved."""
        model = self._model_ptr
        if not model:
            raise RuntimeError("Model not loaded")
        ram_check = getattr(self, "_ram_check", None)
        if ram_check is not None:
            current = int(self._ctx_capacity) if self._ctx_ptr else 0
            if ram_check(target, offload_kqv, 0, current,
                         self._offload_kqv is not False) == "no":
                self._clear_live_memory()
                raise self._ram_refusal(target, offload_kqv)
        self._consume_decode_refresh()
        before = _paged_gpu_bytes() if offload_kqv else None
        previous = int(self._ctx_capacity) if self._ctx_ptr else 0
        previous_kqv = self._offload_kqv is not False
        try:
            self._new_slots_context(model, target, offload_kqv)
        except Exception as refused:
            if not previous or self._ctx_ptr:
                raise
            try:
                self._new_slots_context(model, previous, previous_kqv)
            except Exception:
                raise refused from None
            self._ctx_capacity = previous
            self._place_kv(previous, previous_kqv)
            raise ContextCapacityExceededError(
                f"Not enough memory to create a {target:,}-token context; the "
                f"{previous:,}-token context is kept.") from refused
        after = _paged_gpu_bytes() if before is not None else None
        moved = max(0, self._spill_moved(target, before, after) - self._born_outside)
        if moved > self._KV_SPILL_BYTES:
            from localm.debuglog import logger as _dbg
            _dbg.info("gguf slots: creating the %d-token context moved %d MiB of this "
                      "process's GPU memory to shared GPU memory in system RAM; it is left "
                      "there, and replies run somewhat slower than with all of it in VRAM",
                      target, moved // 1024 ** 2)
        self._ctx_capacity = target
        self._place_kv(target, offload_kqv)

    def _spill_moved(self, target: int, before, after) -> int:
        """Bytes the creation of the *target*-cell context moved to shared
        system memory: *after* less *before* (``gpu_usage.PagedVram``
        readings, or None when none was taken) when both were measured, else
        0. A creation that could not be checked is logged at INFO: the first
        one whose readings were both unmeasurable (``_spill_unmeasured_said``,
        with the reason), and every one where only one of the two readings
        was measured."""
        if before is None or after is None:
            return 0
        if before.paged is not None and after.paged is not None:
            return after.paged - before.paged
        from localm.debuglog import logger as _dbg
        if before.paged is None and after.paged is None:
            if not self._spill_unmeasured_said:
                self._spill_unmeasured_said = True
                _dbg.info("gguf slots: a new context is not checked for memory Windows "
                          "moves out of VRAM: %s", before.why)
            return 0
        _dbg.info("gguf slots: the %d-token context is not checked for memory Windows "
                  "moved out of VRAM: %s", target,
                  ("the reading before it was measured and the one after was not (%s)"
                   % after.why) if after.paged is None else
                  ("the reading before it was not measured (%s) and the one after was"
                   % before.why))
        return 0

    def _main_context_params(self, target: int, offload_kqv: bool, rollback: bool = False):
        """The ``llama_context_params`` of the main context of *target* cells:
        one micro-batch holds a whole prefill batch unless the load was given a
        smaller ``n_ubatch``, *offload_kqv* False puts
        the KV cache in system RAM, plus the parallel-slot, KV cache type, MoE
        cache and thread settings of this load, and with *rollback* the
        recurrent-state snapshots the configured draft source keeps."""
        cp = api.llama_context_default_params()
        cp.n_ctx = target
        cp.n_batch = min(target, 2048)
        cp.n_ubatch = min(cp.n_batch, getattr(self, "_n_ubatch", 0) or cp.n_batch)
        cp.offload_kqv = offload_kqv
        apply_kv_cache_type(cp, self._kv_cache_type)
        self._apply_moe_cache(cp)
        if self._n_threads is not None:
            cp.n_threads = self._n_threads
            cp.n_threads_batch = self._n_threads
        self._apply_parallel_params(cp)
        if rollback and self._spec_rollback_wanted() and hasattr(cp, "n_rs_seq"):
            cp.n_rs_seq = self._spec_rollback_snapshots(cp)
        return cp

    def measure_compute_buffer(self, n_ctx: int) -> Optional[int]:
        """The device compute buffer bytes llama.cpp reserves for a main context
        of *n_ctx* cells with the KV cache in VRAM, before such a context is
        created: it creates one on a second handle of this model loaded without
        allocating or reading its weights (``no_alloc``), frees it, and returns
        the compute buffer it logged (``_logtap.compute_since``). The handle is
        made on the first call and freed with the model; a size already measured
        is returned from memory. None when no handle can be made or the creation
        logged no device compute buffer."""
        n_ctx = int(n_ctx)
        if self._compute_measured is None:
            self._compute_measured = {}
        if n_ctx in self._compute_measured:
            return self._compute_measured[n_ctx]
        probe = self._probe_model()
        if probe is None:
            return None
        cp = self._main_context_params(n_ctx, True, rollback=True)
        _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
        with _ctx():
            position = _logtap.mark()
            with _alloc_guard.suspended():
                ctx = api.llama_init_from_model(probe, cp)
            if ctx:
                api.llama_free(ctx)
        found = _logtap.compute_since(position) if ctx else None
        if found is not None:
            self._compute_measured[n_ctx] = found
            while len(self._compute_measured) > self._COMPUTE_MEASURED_KEPT:
                del self._compute_measured[next(iter(self._compute_measured))]
        return found

    def measure_breakdown(self, n_ctx: int):
        """The per-device memory breakdown (``_breakdown.BreakdownRead``) of a
        main context of *n_ctx* cells with the KV cache on the device, before
        such a context is created: model, KV cache and recurrent state, and
        compute buffer bytes per buffer type, read from a context created on
        the metadata-only handle (:meth:`measure_compute_buffer`) and freed
        again. The result is kept per *n_ctx*, the last
        ``_COMPUTE_MEASURED_KEPT`` of them. ``figures`` is None, with the
        reason in ``why``, when no handle can be made, the context cannot be
        created or a check of the read failed; a failed check is logged once
        per reason at WARNING."""
        from . import _breakdown
        n_ctx = int(n_ctx)
        if self._breakdown_measured is None:
            self._breakdown_measured = {}
        if n_ctx in self._breakdown_measured:
            return self._breakdown_measured[n_ctx]
        probe = self._probe_model()
        if probe is None:
            return _breakdown.BreakdownRead(None, "no metadata-only handle of this model")
        cp = self._main_context_params(n_ctx, True, rollback=True)
        _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
        with _ctx():
            result = self._breakdown_of(probe, cp, "the %d-cell context" % n_ctx)
        if result is None:
            return _breakdown.BreakdownRead(None, "the %d-cell context could not be created" % n_ctx)
        if result.figures is None and result.why not in self._breakdown_refusals:
            self._breakdown_refusals.add(result.why)
            from localm.debuglog import logger
            logger.warning("llama.cpp (%s): the memory a context needs is not read from the "
                           "runtime: %s", _runtime_name(), result.why)
        self._breakdown_measured[n_ctx] = result
        while len(self._breakdown_measured) > self._COMPUTE_MEASURED_KEPT:
            del self._breakdown_measured[next(iter(self._breakdown_measured))]
        return result

    @staticmethod
    def _breakdown_of(model, cp, what: str):
        """The checked memory breakdown (``_breakdown.BreakdownRead``) of a
        context made from *model* (a ``no_alloc`` handle) with *cp* and freed
        again, or None when that context (*what*, named in the DEBUG log) cannot
        be created."""
        from . import _breakdown
        position = _logtap.mark()
        with _alloc_guard.suspended():
            ctx = api.llama_init_from_model(model, cp)
        if not ctx:
            from localm.debuglog import logger
            logger.debug("llama.cpp: %s could not be created on a metadata-only handle", what)
            return None
        try:
            return _breakdown.read_breakdown(ctx, logged_compute=_logtap.lines_since(position))
        finally:
            api.llama_free(ctx)

    def draft_breakdown(self, n_ctx: int) -> Optional[dict]:
        """``{buffer type name: (context bytes, compute bytes)}`` that the draft
        contexts of this load (the MTP draft context, a draft model on the GPU)
        hold at *n_ctx* cells with their KV cache on the device, read from
        contexts created on metadata-only handles and freed again; {} when no
        draft context takes video memory, None when one that does cannot be
        read. Kept per *n_ctx*, the last ``_COMPUTE_MEASURED_KEPT`` of them.
        Never raises."""
        n_ctx = int(n_ctx)
        if self._draft_breakdown_measured is None:
            self._draft_breakdown_measured = {}
        source: Any = getattr(self, "_source", None)
        read: Any = getattr(source, "breakdown", None)
        mtp = bool(getattr(self, "_mtp_ctx_ptr", None))
        drafting = callable(read) and bool(source.loaded and source.on_gpu)
        key = (n_ctx, mtp, drafting)
        if key in self._draft_breakdown_measured:
            return self._draft_breakdown_measured[key]
        try:
            reads = []
            _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
            if mtp:
                probe = self._probe_model()
                if probe is None:
                    return None
                with _ctx():
                    reads.append(self._breakdown_of(
                        probe, self._mtp_context_params(n_ctx, True),
                        "the %d-cell MTP draft context" % n_ctx))
            if drafting:
                with _ctx():
                    reads.append(read(n_ctx))
            totals: dict = {}
            for got in reads:
                if got is None or got.figures is None:
                    return None
                for name, (_model, context, compute) in got.figures.items():
                    held = totals.get(name, (0, 0))
                    totals[name] = (held[0] + int(context), held[1] + int(compute))
        except Exception as exc:
            from localm.debuglog import logger
            logger.debug("draft context breakdown not read (%s)", type(exc).__name__)
            return None
        self._draft_breakdown_measured[key] = totals
        while len(self._draft_breakdown_measured) > self._COMPUTE_MEASURED_KEPT:
            del self._draft_breakdown_measured[next(iter(self._draft_breakdown_measured))]
        return totals

    def live_compute_by_buffer(self) -> Optional[dict]:
        """``{buffer type name: bytes}`` of the compute buffers the live
        context and the live draft contexts hold now on each device, or None
        when one of them cannot be read. Must not run while another thread
        decodes on them. Never raises."""
        from . import _breakdown
        contexts = [self._ctx_ptr, getattr(self, "_mtp_ctx_ptr", None),
                    getattr(getattr(self, "_source", None), "_ctx", None)]
        totals: dict = {}
        for ctx in contexts:
            if not ctx:
                continue
            held = _breakdown.read_live_compute_by_buffer(ctx)
            if held is None:
                return None
            for name, size in held.items():
                totals[name] = totals.get(name, 0) + size
        return totals

    # Most compute buffer sizes measure_compute_buffer keeps, the oldest dropped first.
    _COMPUTE_MEASURED_KEPT = 32

    @staticmethod
    def padded_cells(n_ctx: int) -> int:
        """The cells llama.cpp creates for a context asked at *n_ctx* tokens."""
        return (int(n_ctx) + 255) // 256 * 256

    def compute_buffer_estimate(self, n_ctx: int) -> Optional[int]:
        """The compute buffer bytes for a main context of *n_ctx* cells from
        the sizes :meth:`measure_compute_buffer` measured so far, without
        creating a context (:meth:`_along_measured`)."""
        return self._along_measured(dict(self._compute_measured or {}), n_ctx)

    def context_bytes_estimate(self, n_ctx: int) -> Optional[int]:
        """The device KV cache and recurrent state bytes of a main context of
        *n_ctx* cells from the breakdowns :meth:`measure_breakdown` read so
        far, without creating a context (:meth:`_along_measured`)."""
        from . import _measured
        sizes = {n: _measured.device_figures(read.figures).context
                 for n, read in dict(self._breakdown_measured or {}).items()
                 if read.figures is not None}
        return self._along_measured(sizes, n_ctx)

    def _along_measured(self, measured: dict, n_ctx: int) -> Optional[int]:
        """The bytes for *n_ctx* cells from *measured* (bytes per context
        size), sizes compared as :meth:`padded_cells`: the measured figure for
        that cell count, else the straight line through the two measured cell
        counts nearest to it, rounded up and at least the larger of the two
        when it lies above both. None with fewer than two measured cell
        counts."""
        cells = {self.padded_cells(n): size for n, size in measured.items()}
        at = self.padded_cells(n_ctx)
        if at in cells:
            return cells[at]
        if len(cells) < 2:
            return None
        (a, fa), (b, fb) = sorted(sorted(cells.items(), key=lambda kv: abs(kv[0] - at))[:2])
        value = fa + (fb - fa) * (at - a) / (b - a)
        if at > b:
            value = max(value, fb)
        return int(math.ceil(value))

    def _probe_model(self):
        """The ``no_alloc`` handle of this model (:meth:`measure_compute_buffer`),
        loaded with this load's device and expert placement; None when the load
        recorded no parameters or the handle cannot be made. Failure to make it
        is logged once at WARNING."""
        if self._probe_ptr:
            return self._probe_ptr
        params, self._probe_params = self._probe_params, None
        path = self._probe_path
        if params is None or path is None:
            return None
        _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
        with _ctx():
            self._probe_ptr = api.llama_model_load_from_file(path, params)
        if not self._probe_ptr:
            from localm.debuglog import logger
            logger.warning("llama.cpp could not load a metadata-only handle of this model, "
                           "so the compute buffer of a larger context is not measured "
                           "before it is created.")
        return self._probe_ptr

    _compute_bytes = None
    _probe_ptr = None
    _probe_params = None
    _probe_path = None
    _probe_keepalive = None
    _compute_measured = None
    _breakdown_measured = None
    _draft_breakdown_measured = None
    _breakdown_refusals: set = set()
    _compute_unparsed_warned = False

    def _log_grow_outcome(self, n_ctx: int) -> None:
        """At DEBUG, ask the context gate's owner (``_vram_check``'s object) to
        log the free VRAM now beside the prediction of the check that decided
        this context (``log_grow_outcome``). Does nothing when DEBUG is off or
        the owner has no such method; never raises."""
        try:
            from localm.debuglog import logger as _dbg
            if not _dbg.isEnabledFor(10):
                return
            owner = getattr(getattr(self, "_vram_check", None), "__self__", None)
            log = getattr(owner, "log_grow_outcome", None)
            if callable(log):
                log(n_ctx)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("ctx-grow outcome not logged (%s)", type(exc).__name__)

    def _init_context(self, model, cp, ram_holds_kv=None):
        """``llama_init_from_model(model, cp)`` for the main context, recording
        the compute buffer llama.cpp logs for it (``compute_buffer_bytes``). A
        creation that logged no parsable line leaves the previous figure and
        warns once per load. When the video memory guard refuses the creation
        with the KV cache in VRAM, it is made again with the KV cache in system
        RAM (``cp.offload_kqv`` becomes False, ``_kv_downgraded`` True) and the
        placement :meth:`_place_kv` records is that of the context made. With
        *ram_holds_kv*, a callable asked only after such a refusal, a False
        answer leaves the creation refused (NULL)."""
        marks = []

        def create(params):
            marks.append(_logtap.mark())
            return api.llama_init_from_model(model, params)
        ctx, in_ram = _alloc_guard.create_with_ram_retry(create, cp, ram_holds_kv)
        self._kv_downgraded = in_ram
        self._born_outside = _alloc_guard.born_outside
        if ctx:
            self._record_compute(marks[-1])
        return ctx

    def _record_compute(self, position: int) -> None:
        """Record the device compute buffer logged since *position*. A context
        whose compute buffers are all in host memory (a CPU-only runtime or
        placement) has none and is logged at DEBUG; a creation that logged no
        parsable compute-buffer line at all warns once per load."""
        found = _logtap.compute_since(position)
        self._compute_bytes = found
        if found is not None:
            return
        from localm.debuglog import logger
        host_lines = _logtap.lines_since(position)
        if host_lines:
            logger.debug(
                "llama.cpp (%s) put every compute buffer of the context in host "
                "memory (%s); no device compute buffer to predict.", _runtime_name(),
                ", ".join(f"{name} {size}" for name, size in host_lines))
            return
        if not self._compute_unparsed_warned:
            self._compute_unparsed_warned = True
            logger.warning(
                "llama.cpp (%s) logged no compute buffer size for the context it "
                "created, so the compute buffer of a larger context is not predicted for "
                "this model.", _runtime_name())

    def compute_buffer_bytes(self) -> Optional[int]:
        """The device compute buffer bytes llama.cpp logged for the live
        context; None when that creation logged none."""
        return self._compute_bytes

    def compute_buffer_released(self) -> int:
        """Bytes of the live context's device compute buffer that llama.cpp
        released for the graph in hand and takes back at a larger batch: its
        logged size (:meth:`compute_buffer_bytes`) less what it holds now
        (``_breakdown.read_live_compute``), at least 0; 0 when either cannot
        be read. Must not run while
        another thread decodes on the live context (the context-growth gate
        runs on the decoding thread). Never raises."""
        from . import _breakdown
        logged = self._compute_bytes
        held = (_breakdown.read_live_compute(self._ctx_ptr)
                if self._ctx_ptr and isinstance(logged, int) else None)
        return max(0, int(logged) - int(held)) if isinstance(held, int) and logged else 0

    @_alloc_guard.replaces_context
    def _new_slots_context(self, model, target: int, offload_kqv: bool) -> None:
        """Free the live context and create an empty one of *target* cells for
        the slot scheduler. Raises RuntimeError when it cannot be created; the
        model then has no context."""
        if self._ctx_ptr:
            api.llama_free(self._ctx_ptr)
            self._ctx_ptr = None
        self._cached_tokens = []
        cp = self._main_context_params(target, offload_kqv)
        _ctx = _quiet_stderr if not self._verbose else contextlib.nullcontext
        with _ctx():
            self._ctx_ptr = self._init_context(model, cp)
            if self._kv_downgraded:
                offload_kqv = False
            if self._ctx_ptr:
                try:
                    self._apply_adapters(self._ctx_ptr)
                except Exception:
                    api.llama_free(self._ctx_ptr)
                    self._ctx_ptr = None
                    raise
        if not self._ctx_ptr:
            where = ("with the KV cache in VRAM" if offload_kqv
                     else "even with the KV cache in system RAM")
            raise RuntimeError(
                f"Not enough memory to create a {target:,}-token context, {where}. "
                f"Start a new chat, lower n_ctx_max, or free some memory."
                + context_refused_note(self._kv_cache_type))

    def _place_kv(self, n_ctx: int, offload_kqv: bool) -> None:
        """Record the KV placement of a new context of *n_ctx* cells. A
        context with the KV cache in system RAM whose predecessor held it in
        VRAM leaves *n_ctx* for :meth:`take_kv_ram_notice`; one in VRAM clears
        it. A context :meth:`_init_context` made with the KV cache in system RAM
        after a refusal is recorded as such whatever *offload_kqv* says."""
        if getattr(self, "_kv_downgraded", False):
            offload_kqv = False
        if not offload_kqv and self._offload_kqv is not False:
            self._kv_ram_notice = n_ctx
        elif offload_kqv:
            self._kv_ram_notice = None
        self._offload_kqv = offload_kqv
        self.copied_cells = 0

    # Cells of the longest conversation read by a batch of at least
    # copying_batch tokens since the live context was created.
    copied_cells = 0
    # _vulkan_copy.copying_batch of the loaded model; set by the worker after a load.
    copying_batch = 256
    # Whether the runtime copies a layer of the KV cache for such a batch
    # (VramSizingMixin._engine_copy_per_token); set by the worker after a load.
    engine_copies = False

    def note_batch(self, cells: int, tokens: int) -> None:
        """Count a decoded batch of *tokens* tokens of one conversation that
        then holds *cells* cells (:attr:`copied_cells`)."""
        if tokens >= self.copying_batch:
            self.copied_cells = max(self.copied_cells, int(cells))

    def take_kv_ram_notice(self) -> Optional[int]:
        """The cells of the context that last moved the KV cache from VRAM to
        system RAM, once: None after it was read, or when no such move
        happened since."""
        notice, self._kv_ram_notice = self._kv_ram_notice, None
        return notice

    def _say_kv_ram(self, on_status: Optional[Callable[[Any], None]]) -> None:
        """Send *on_status* ``protocol.kv_in_ram_status`` when
        :meth:`take_kv_ram_notice` has a move to report."""
        notice = self.take_kv_ram_notice()
        if notice is not None and on_status is not None:
            from localm.inference import protocol
            on_status(protocol.kv_in_ram_status(notice))

    def _say_window_short(self, on_status: Optional[Callable[[Any], None]],
                          wanted: int) -> None:
        """Send *on_status* ``protocol.window_short_status`` for the live
        context's size and *wanted* tokens, when a reply ends because its
        context cannot grow: a growth was refused, or the ceiling it reached is
        set by memory (``_ctx_ceiling_by_memory``)."""
        if on_status is not None:
            from localm.inference import protocol
            on_status(protocol.window_short_status(int(self._ctx_capacity), int(wanted)))

    def _generate_slots(
        self,
        prompt_tokens: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repeat_penalty: float,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        sampling: Optional[dict] = None,
        logprobs: Optional[int] = None,
    ) -> Iterator[int]:
        """``_generate`` for a model with parallel slots: the reply decodes on
        the slot scheduler beside other replies. Same statuses, budget clamp,
        typed errors and ``last_finish_reason`` values as ``_generate``. A stop
        published with ``stream_stop_check`` on this thread cancels the reply
        while it waits or decodes."""
        slots = self._slots
        if not self._model_ptr or slots is None:
            raise RuntimeError("Model not loaded")
        n_prompt = len(prompt_tokens)
        if n_prompt == 0:
            return
        if on_status:
            on_status("Processing prompt...")
        budget_cut = self._budget_cut(n_prompt, max_new_tokens)
        max_new_tokens = self._fit_generation_budget(n_prompt, max_new_tokens)
        sampler = _build_sampler(
            vocab=self._loaded_tokenizer()._vocab,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            seed=self._seed if seed is None else (seed & 0xFFFFFFFF),
            grammar=grammar,
            grammar_lazy=grammar_lazy,
            grammar_triggers=grammar_triggers,
            history=prompt_tokens,
            window=self._whole_window(),
            **(sampling or {}),
        )
        try:
            scorer = self._logprob_scorer(logprobs)
        except BaseException:
            _free_sampler(sampler)
            raise
        from localm.debuglog import logger
        from localm.inference.backends.base import stream_stop_requested
        self.last_finish_reason = "stop"
        try:
            stream = slots.submit(prompt_tokens, max_new_tokens, sampler,
                                        on_status=on_status,
                                        stop_requested=stream_stop_requested,
                                        scorer=scorer,
                                        timed=grammar is None and logprobs is None)
        except BaseException:
            _free_sampler(sampler)
            if scorer is not None:
                scorer.close()
            raise
        logger.info("gguf generate (slots): queued, %d prompt token(s)", n_prompt)
        tokens_generated = 0
        _t0 = time.monotonic()
        try:
            for token in stream:
                yield token
                tokens_generated += 1
            self.last_finish_reason = stream.finish_reason
            if stream.finish_reason == "length":
                self._say_budget_cut(on_status, tokens_generated, max_new_tokens, budget_cut)
            logger.info("gguf generate (slots): complete, %d token(s) in %.2fs, "
                        "finish_reason=%s", tokens_generated, time.monotonic() - _t0,
                        stream.finish_reason)
        except GeneratorExit:
            logger.info("gguf generate (slots): aborted (cancelled), %d token(s) "
                        "generated", tokens_generated)
            raise
        except Exception:
            self.last_finish_reason = "error"
            logger.info("gguf generate (slots): aborted (exception), %d token(s) "
                        "generated", tokens_generated)
            raise
        finally:
            stream.close()

    def _clear_live_memory(self) -> None:
        """Empty every sequence of the live context's memory and forget the
        cached tokens; the context itself is kept. Without the memory API or a
        live context only the cached tokens are forgotten. Caller holds
        ``_gen_lock``."""
        self._cached_tokens = []
        self._checkpoints = []
        if self._ctx_ptr and self._memory_api_available():
            api.llama_memory_clear(api.llama_get_memory(self._ctx_ptr), True)

    def _memory_api_available(self) -> bool:
        """Probe once for the llama_memory_* function family."""
        if self._kv_supported is None:
            try:
                self._kv_supported = api.has_memory_api()
            except Exception:
                self._kv_supported = False
        return self._kv_supported

    def _can_reuse_kv(self, needed_tokens: int) -> bool:
        """True when the live context and its KV cache can serve this call."""
        if (
            self._ctx_ptr is None
            or needed_tokens > self._ctx_capacity
            or not self._memory_api_available()
        ):
            return False
        return True

    def _go_back(self, mem, seq: int, keep: int) -> bool:
        """Drop the positions of sequence *seq* from *keep* on. False when the
        memory cannot, or, with the cache unchanged, when
        :meth:`_window_reaches` says positions before *keep* are missing; the
        caller then reads the prompt again."""
        if not self._window_reaches(mem, seq, keep):
            return False
        return bool(api.llama_memory_seq_rm(mem, seq, keep, -1))

    def _window_reaches(self, mem, seq: int, keep: int) -> bool:
        """Whether the cache of sequence *seq* holds every position a sliding
        window of the model's size can read when position *keep* is decoded
        next. llama.cpp before b13791 leaves the positions outside the window
        out of a copied state and gives their cells to other sequences. True
        without a sliding window, with recurrent layers (not asked: their first
        held position is that of the recurrent state), and when the runtime
        cannot say. A False is logged at INFO. Never raises."""
        from localm.debuglog import logger
        model = self._model_ptr
        try:
            if model is None or not api.has_window_api():
                return True
            window = int(api.llama_model_n_swa(model))
            if window <= 0 or self._model_has_recurrent_layers() is True:
                return True
            held_from = int(api.llama_memory_seq_pos_min(mem, seq))
        except Exception as exc:
            logger.info("gguf cache: reading the sliding window raised %s", type(exc).__name__)
            return True
        first = max(0, keep - window + 1)
        if held_from <= first:
            return True
        logger.info("gguf cache: sequence %d holds the window's positions from %d on, going "
                    "back to %d reads from %d; reading the prompt again",
                    seq, held_from, keep, first)
        return False

    def _cache_can_drop_a_speculative_token(self) -> bool:
        """Whether the main cache can drop one trailing position.

        Speculation writes a draft token into the cache and removes it again
        when the target rejects it. A hybrid or recurrent cache cannot be
        truncated at all - measured on qwen35, where removal succeeds only for
        the whole sequence - so speculation there ends every rejection in a full
        rebuild. Asking two tokens' worth of question at load costs far less
        than discovering it mid-reply.

        Answers True when the probe itself cannot run: an unanswered question is
        not evidence of inability, and the rejection path handles the failure.
        """
        try:
            mem = api.llama_get_memory(self._ctx_ptr)
            if not mem:
                return True
            batch = self._create_batch([0, 0], 0, logits_at_last_only=True)
            try:
                if api.llama_decode(self._ctx_ptr, batch) != 0:
                    return True
            finally:
                api.llama_batch_free(batch)
            can = bool(api.llama_memory_seq_rm(mem, 0, 1, -1))
            api.llama_memory_clear(mem, True)
            return can
        except Exception:
            return True

    def _capture_h(self, row: int, pos: int) -> bool:
        """Copy the main context's next-n hidden state for batch row *row*, the
        token at *pos*, into _pending_h.

        The MTP head at a position consumes the hidden state from the position
        before it, so the draft that follows this decode needs the state this
        decode just produced. The pointer llama.cpp returns is into its own
        buffer and is overwritten by the next decode, hence the copy.
        """
        if not self._mtp_wants_h:
            return False
        ptr = api.llama_get_embeddings_nextn_ith(self._ctx_ptr, row)
        if not ptr:
            self._pending_h = None
            self._pending_h_pos = -1
            return False
        if self._h_buf is None:
            self._h_buf = (ctypes.c_float * self._n_embd)()
        ctypes.memmove(self._h_buf, ptr, self._n_embd * ctypes.sizeof(ctypes.c_float))
        self._pending_h = self._h_buf
        self._pending_h_pos = pos
        return True

    def _pending_h_addr(self, pos: int) -> Optional[int]:
        """The address of the hidden state for position pos - 1, or None when
        there is none (pos 0) or _pending_h holds some other position's."""
        if pos <= 0 or self._pending_h is None or self._pending_h_pos != pos - 1:
            return None
        return _address(self._pending_h)

    def _main_h_rows(self, n: int) -> list[Optional[int]]:
        """Addresses of the main context's next-n rows 0..n-1 of the last batch."""
        return api.llama_get_embeddings_nextn_rows(self._ctx_ptr, 0, n)

    def _decode_draft(self, tokens: list[int], pos0: int,
                      h_rows: list[Optional[int]], output_last: bool = True) -> int:
        """Decode *tokens* at positions pos0.. into the draft context.

        Row i carries the hidden state at address ``h_rows[i]``, or zeros for
        None. Only the last row produces an output, and only when *output_last*.
        ``llama_batch_init`` allocates token OR embd, never both, so embd comes
        from the library and the token array is attached here; the original
        pointer is restored before the batch is freed. Returns llama_decode's
        result.
        """
        n = len(tokens)
        row = self._n_embd * ctypes.sizeof(ctypes.c_float)
        batch = api.llama_batch_init(n, self._n_embd, 1)
        original_token = batch.token
        holder = (llama_token * n)(*tokens)
        try:
            batch.token = ctypes.cast(holder, ctypes.c_void_p)
            batch.n_tokens = n
            pos_p = ctypes.cast(batch.pos, ctypes.POINTER(ctypes.c_int32))
            n_seq_p = ctypes.cast(batch.n_seq_id, ctypes.POINTER(ctypes.c_int32))
            seq_p = ctypes.cast(batch.seq_id, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)))
            logits_p = ctypes.cast(batch.logits, ctypes.POINTER(ctypes.c_int8))
            embd = ctypes.cast(batch.embd, ctypes.c_void_p).value
            for i in range(n):
                pos_p[i] = pos0 + i
                n_seq_p[i] = 1
                seq_p[i][0] = 0
                logits_p[i] = 1 if (output_last and i == n - 1) else 0
                src = h_rows[i]
                if src:
                    ctypes.memmove(embd + i * row, src, row)
                else:
                    ctypes.memset(embd + i * row, 0, row)
            return api.llama_decode(self._mtp_ctx_ptr, batch)
        finally:
            batch.token = original_token
            api.llama_batch_free(batch)

    def _draft_tracking(self) -> bool:
        """Whether the draft cache is being kept in step with the main cache."""
        return (self._mtp_ctx_ptr is not None and self._mtp_usable
                and self._mtp_wants_h and not self._mtp_draft_stale)

    def _queued_row_addrs(self) -> list[int]:
        """Addresses of the queued hidden-state rows, in queue order."""
        row = self._n_embd * ctypes.sizeof(ctypes.c_float)
        base = ctypes.addressof(self._queued_h) if self._queued_h is not None else 0
        return [base + i * row for i in range(len(self._queued_tokens))]

    def _queue_draft_rows(self, tokens: list[int], h_rows: list[Optional[int]]) -> bool:
        """Queue *tokens*, the positions right after what the draft cache holds,
        with their hidden-state rows for the next draft decode.

        The rows are copied, since they point into buffers the next decode
        overwrites. A full queue is decoded on its own first. Returns False when
        that decode fails, which stops drafting for this call.
        """
        if len(self._queued_tokens) + len(tokens) > _MTP_QUEUED_ROWS_MAX:
            if not self._flush_queued_rows():
                return False
        if self._queued_h is None:
            self._queued_h = (ctypes.c_float * (self._n_embd * _MTP_QUEUED_ROWS_MAX))()
        queued = list(self._queued_tokens)
        row = self._n_embd * ctypes.sizeof(ctypes.c_float)
        base = ctypes.addressof(self._queued_h)
        for token, src in zip(tokens, h_rows, strict=True):
            dst = base + len(queued) * row
            if src:
                ctypes.memmove(dst, src, row)
            else:
                ctypes.memset(dst, 0, row)
            queued.append(token)
        self._queued_tokens = queued
        return True

    def _flush_queued_rows(self) -> bool:
        """Decode the queued rows into the draft cache, with no output.

        Returns False, and stops drafting for this call, when the decode fails.
        """
        n = len(self._queued_tokens)
        if not n:
            return True
        try:
            ret = self._decode_draft(list(self._queued_tokens), self._draft_pos,
                                     self._queued_row_addrs(), output_last=False)
        except Exception as exc:
            self._stop_drafting_this_call("draft-catchup-error:%s" % type(exc).__name__)
            return False
        if ret != 0:
            self._stop_drafting_this_call("draft-catchup-failed:%d" % ret)
            return False
        self._draft_pos += n
        self._queued_tokens = []
        return True

    def _finish_draft_tracking(self) -> None:
        """At the end of a generation, decode the queued rows so the draft cache
        holds everything the main cache does."""
        if (self._draft_tracking() and self._queued_tokens
                and self._draft_pos + len(self._queued_tokens) == len(self._cached_tokens)):
            self._flush_queued_rows()

    def _after_main_token(self, token: int, pos: int) -> None:
        """Record a token the main context just decoded alone at *pos*.

        Queues it for the draft cache, paired with the hidden state of the
        position before it, unless a draft step already put it there, and keeps
        its own hidden state for the next draft. While the pacer has drafting
        paused in a call that drafts, nothing is recorded; the first token after
        the pause first flushes the rows queued before it and mirrors the
        skipped positions, the first of them with the hidden state held from
        before the pause and the rest with zeros. A failing mirror, or a draft
        cache that is past *pos* by more than one token, stops drafting for this
        call.
        """
        pacer = self._draft_pacer
        if pacer is not None and pacer.paused and self._mtp_drafting:
            return
        if self._draft_tracking():
            covered = self._draft_pos + len(self._queued_tokens)
            if covered < pos and self._flush_queued_rows():
                self._prefill_mtp(self._cached_tokens[covered:pos], covered, mid_reply=True)
                covered = self._draft_pos
            if covered == pos:
                self._queue_draft_rows([token], [self._pending_h_addr(pos)])
            elif covered != pos + 1 and self._draft_tracking():
                self._stop_drafting_this_call("draft-out-of-step")
        self._capture_h(0, pos)

    def _after_verify(self, accepted: list[int], pos: int) -> None:
        """Record a verification batch decoded at *pos* of which the drafts in
        *accepted* were kept.

        Accepted draft j, at pos + j, is queued for the draft cache with the
        hidden state of verification row j - 1, and row ``len(accepted)``
        becomes the state the next draft reads.
        """
        n = len(accepted)
        if n and self._draft_tracking():
            self._queue_draft_rows(accepted, self._main_h_rows(n))
        self._capture_h(n, pos + n)

    def _draft_source(self) -> DraftSource:
        """The draft source the decode loop drives for this model: an
        NgramSource when the configured source is ngram, else the MtpSource,
        which drafts only when an MTP draft context exists."""
        if self._source is None:
            if self._spec_source_name == SPEC_NGRAM:
                self._source = NgramSource(self, self._spec_draft_max or 1)
            elif self._spec_source_name == SPEC_DRAFT:
                from ._draftmodel import DraftModelSource
                self._source = DraftModelSource(self, None, self._spec_draft_max or 1)
            else:
                self._source = MtpSource(self)
        return self._source

    def speculation_report(self) -> dict:
        """The configured draft source as ``source`` plus its
        ``DraftSource.report()``: the model's speculation state and the
        figures of the reply that finished last."""
        return {"source": self._spec_source_name, **self._draft_source().report()}

    def _spec_rollback_wanted(self) -> bool:
        """Whether contexts keep recurrent-state snapshots for rejected drafts:
        True while the configured source drafts (mtp, ngram or draft)."""
        return counted_source(self._spec_source_name) or self._mtp_enabled

    def _spec_rollback_snapshots(self, cp) -> int:
        """Recurrent-state snapshots a context keeps so a step whose drafts are
        all rejected can still be rolled back, for the configured source."""
        if counted_source(self._spec_source_name):
            return ngram_rs_seq(getattr(cp, "n_rs_seq", 0), self._spec_draft_max)
        return self._mtp_rollback_snapshots(cp)

    def _apply_initial_spec_params(self, cp, spec_draft_tokens: Optional[int]) -> None:
        """Set the draft cap of an ngram or draft source for the loaded model,
        then the recurrent snapshots the first context keeps for the source."""
        if counted_source(self._spec_source_name):
            from ._draftmodel import DRAFT_MODEL_DRAFT_TOKENS_DEFAULT
            from ._ngram import NGRAM_DRAFT_TOKENS_DEFAULT
            self._spec_draft_max = ngram_draft_cap(
                spec_draft_tokens, self._model_has_recurrent_layers() is not False,
                default=(NGRAM_DRAFT_TOKENS_DEFAULT if self._spec_source_name == SPEC_NGRAM
                         else DRAFT_MODEL_DRAFT_TOKENS_DEFAULT))
        if self._spec_rollback_wanted() and hasattr(cp, "n_rs_seq"):
            cp.n_rs_seq = self._spec_rollback_snapshots(cp)

    def _set_up_spec_source(self, spec_draft_model: Optional[str],
                            n_threads: Optional[int], verbose: bool,
                            spec_draft_gpu: bool) -> None:
        """Create the ngram or draft source for the loaded model. The main
        cache is probed first; when it cannot drop a rejected draft the source
        is created unusable with status "rewind-unsupported" and no draft
        model is loaded. Otherwise the draft source loads its draft model
        (``_load_draft_model``), and the step costs of either source are
        measured (``_measure_step_costs``). A draft model that cannot beat
        plain decoding at an acceptance of ``DRAFT_GATE_ACCEPTANCE`` is freed
        with status "draft-cannot-pay"; an n-gram source that cannot beat it
        at ``ACCEPTANCE_PROBE_P`` is turned off with status
        "ngram-cannot-pay"."""
        from localm.debuglog import logger

        from ._drafting import CountedSource
        from ._draftmodel import DRAFT_MODEL_UNMEASURED_TOKENS, DraftModelSource
        from ._stepcosts import ACCEPTANCE_PROBE_P, DRAFT_GATE_ACCEPTANCE
        can_drop = self._cache_can_drop_a_speculative_token()
        draft = self._spec_source_name == SPEC_DRAFT
        if draft and can_drop:
            self._load_draft_model(spec_draft_model, n_threads, verbose,
                                   on_gpu=spec_draft_gpu and not getattr(self, "_cpu_only", False))
        source = self._draft_source()
        if not isinstance(source, CountedSource):
            return
        loaded = not draft or (isinstance(source, DraftModelSource) and source.loaded)
        if can_drop and source.usable and loaded:
            gate_p = DRAFT_GATE_ACCEPTANCE if draft else ACCEPTANCE_PROBE_P
            quiet = _quiet_stderr if not verbose else contextlib.nullcontext
            with quiet():
                costs = self._measure_step_costs(source)
                pays = costs is None or costs.can_pay(source.draft_max, gate_p)
                if draft and not pays:
                    source.close()
            if costs is None:
                logger.info("%s: step costs could not be measured; drafting at most "
                            "%d tokens per step", source.label,
                            min(source.draft_max, DRAFT_MODEL_UNMEASURED_TOKENS)
                            if draft else source.draft_max)
            else:
                source.costs = costs
                logger.info("%s: step costs %s", source.label, costs.report())
                if not pays:
                    source.disable("%s-cannot-pay" % source.name)
        if source.usable and not can_drop:
            source.usable = False
            source.status = "rewind-unsupported"
        logger.info("%s: status=%s draft_max=%d", source.label,
                    source.status, self._spec_draft_max)

    def _time_decode(self, ctx, prefix: list[int], tokens: list[int],
                     all_logits: bool, warm: int, reps: int) -> float:
        """Median seconds of decoding *tokens* after *prefix* on *ctx*, over
        *reps* timed decodes after *warm* untimed ones. Each decode is waited
        for by reading its last logits row and then removed from the cache.
        Leaves the cache empty. Raises RuntimeError when a decode fails."""
        mem = api.llama_get_memory(ctx)
        times: list[float] = []

        def decode(toks: list[int], start: int, every_row: bool) -> None:
            batch = self._create_batch(toks, start, logits_at_last_only=not every_row)
            try:
                if api.llama_decode(ctx, batch) != 0:
                    raise RuntimeError("decode failed")
            finally:
                api.llama_batch_free(batch)

        api.llama_memory_clear(mem, True)
        decode(prefix, 0, False)
        start = len(prefix)
        try:
            for i in range(warm + reps):
                t0 = self._clock()
                decode(tokens, start, all_logits)
                api.llama_get_logits_ith(ctx, -1)
                if i >= warm:
                    times.append(self._clock() - t0)
                if not api.llama_memory_seq_rm(mem, 0, start, -1):
                    api.llama_memory_clear(mem, True)
                    decode(prefix, 0, False)
        finally:
            api.llama_memory_clear(mem, True)
        return statistics.median(times)

    def _measure_step_costs(self, source):
        """The ``_stepcosts.StepCosts`` of this load for *source*: the target's
        one-token decode and its verification batches up to
        ``source.draft_max + 1`` tokens, with the sizes and repetitions
        ``measure_plan`` sets from a first one-token decode, and for a
        draft-model source the draft model's one-token and batched decodes;
        each after a short prefix of tokens spread over the vocabulary, the
        draft model's within the smaller of the two vocabularies. The main
        cache and any draft cache are left empty. None when a decode fails, a
        target figure is not above 0, or a vocabulary probed has fewer than 256
        tokens."""
        from localm.debuglog import logger

        from ._stepcosts import StepCosts, measure_plan
        draft_ctx = source._ctx if source.name == SPEC_DRAFT else None
        try:
            model = self._model_ptr
            if model is None:
                return None
            vocab = api.llama_model_get_vocab(model)
            n_vocab = int(api.llama_vocab_n_tokens(vocab))
            if n_vocab < 256:
                return None

            def spread(n: int, offset: int, size: int = n_vocab) -> list[int]:
                return [16 + (offset + 7919 * i) % (size - 32) for i in range(n)]

            prefix = spread(32, 1)
            probe = self._time_decode(self._ctx_ptr, prefix, spread(1, 5), False, 1, 1)
            warm, reps, sizes = measure_plan(probe, source.draft_max + 1)
            target = self._time_decode(self._ctx_ptr, prefix, spread(1, 5), False, warm, reps)
            verify = {n: self._time_decode(self._ctx_ptr, prefix, spread(n, 5), True, warm, reps)
                      for n in sizes}
            draft = draft_prefill = 0.0
            if draft_ctx is not None:
                draft_vocab = api.llama_model_get_vocab(source._model)
                size = min(n_vocab, int(api.llama_vocab_n_tokens(draft_vocab)))
                if size < 256:
                    return None
                draft_prefix = spread(32, 1, size)
                draft = self._time_decode(draft_ctx, draft_prefix, spread(1, 5, size),
                                          False, 3, 5)
                batch = 64
                draft_prefill = self._time_decode(draft_ctx, draft_prefix,
                                                  spread(batch, 9, size), False, 1, 3) / batch
                source._reset_cache()
            if min([target, *verify.values()]) <= 0.0:
                return None
            return StepCosts(target=target, verify=verify, draft=draft,
                             draft_prefill=draft_prefill)
        except Exception as exc:
            logger.debug("%s: step-cost measurement failed (%s)", source.label,
                         type(exc).__name__)
            if draft_ctx is not None:
                source._reset_cache()
            return None

    def _load_draft_model(self, path: Optional[str], n_threads: Optional[int],
                          verbose: bool, on_gpu: bool = True) -> None:
        """Load the draft GGUF at *path* and attach a DraftModelSource drafting
        with it on its own context: on the GPU split over the same devices as
        the target (the same ``main_gpu`` and ``gpu_split_ratios`` through
        ``discover.apply_main_gpu`` and ``apply_gpu_split``), or, when *on_gpu*
        is False, with an empty device list so neither the model nor its
        context allocates GPU memory, which sets the source's status to
        "ok-cpu".

        Any failure leaves the model working without drafting, with the
        source's status naming why: "draft-model-missing", "draft-not-gguf"
        (a path that is not a GGUF file, such as a HuggingFace directory),
        "draft-unsupported-role", "draft-rewind-unsupported" or
        "draft-vocab-mismatch" when the GGUF metadata already shows it
        (``draft_metadata_refusal``; nothing is loaded), "draft-load-failed",
        "draft-vocab-mismatch" or "draft-rewind-unsupported" from the loaded
        model, "draft-context-refused", or "draft-error:<exception type>" for
        any other exception. A load the cancel event stopped frees everything
        this instance loaded and raises ModelLoadCancelled. Unless *verbose*,
        llama.cpp's output while the draft context is created or anything is
        freed goes where ``_quiet_stderr`` sends it."""
        from localm.debuglog import logger
        from localm.inference.backends.base import ModelLoadCancelled
        quiet = _quiet_stderr if not verbose else contextlib.nullcontext

        from ._draftmodel import DraftModelSource, is_gguf_file
        source = DraftModelSource(self, None, self._spec_draft_max or 1, n_threads,
                                  on_gpu=on_gpu)
        self._source = source
        if not path or not os.path.exists(path):
            source.disable("draft-model-missing")
            return
        if not is_gguf_file(path):
            source.disable("draft-not-gguf")
            return
        from ._draftmodel import native_vocab_view
        try:
            target_vocab = native_vocab_view(api, self._model_ptr)
            self._attach_draft_model(source, path, verbose, on_gpu, target_vocab)
        except ModelLoadCancelled:
            with quiet():
                self._free_native()
            raise
        except Exception as exc:
            logger.warning("draft model %s could not be set up (%s: %s)",
                           os.path.basename(path), type(exc).__name__, exc)
            with quiet():
                source.close()
            source.disable("draft-error:%s" % type(exc).__name__)

    def _attach_draft_model(self, source, path: str, verbose: bool, on_gpu: bool,
                            target_vocab) -> None:
        """Load the draft GGUF at *path* into *source* and create its context,
        or disable *source* with the status ``_load_draft_model`` names.
        *target_vocab* is the loaded model's ``native_vocab_view``. Makes no
        native call on the loaded model. Raises ModelLoadCancelled, freeing
        nothing, when the cancel event stopped the draft load."""
        from localm.debuglog import logger
        quiet = _quiet_stderr if not verbose else contextlib.nullcontext

        from ._draftmodel import draft_metadata_refusal, draft_vocab_mismatch, native_vocab_view
        refusal = draft_metadata_refusal(getattr(self, "_model_path", None), path)
        if refusal is not None:
            status, detail = refusal
            logger.warning("draft model %s cannot draft: %s", os.path.basename(path), detail)
            source.disable(status)
            return
        mp = api.llama_model_default_params()
        mp.n_gpu_layers = 99 if on_gpu else 0
        _tensor_split_keepalive = None
        _no_devices = (ctypes.c_void_p * 1)(None)
        if not on_gpu:
            mp.devices = ctypes.cast(_no_devices, ctypes.c_void_p).value
        elif placed_devices := getattr(self, "_gpu_devices_arg", None):
            from localm.discover import apply_gpu_devices
            _tensor_split_keepalive = apply_gpu_devices(mp, placed_devices)
        else:
            from localm.discover import apply_gpu_split, apply_main_gpu
            if self._main_gpu_arg is not None:
                apply_main_gpu(mp, slot=self._main_gpu_arg)
            else:
                apply_main_gpu(mp)
            _tensor_split_keepalive = apply_gpu_split(
                mp, ratios_override=self._gpu_split_ratios_arg)
        set_use_mmap(mp, False)
        if self._load_progress_cb is not None:
            mp.progress_callback = ctypes.cast(self._load_progress_cb, ctypes.c_void_p)
        _load_ctx = _capture_stderr if not verbose else contextlib.nullcontext
        detail = ""
        from ._weight_pieces import weight_pieces
        with _load_ctx() as captured, weight_pieces():
            model = api.llama_model_load_from_file(path, mp)
            if captured is not None and not model:
                detail = captured.tail()
        if not model:
            if self._cancel_event is not None and self._cancel_event.is_set():
                from localm.inference.backends.base import ModelLoadCancelled
                raise ModelLoadCancelled(f"Model load aborted (superseded): {path}")
            logger.warning("draft model failed to load: %s %s", os.path.basename(path), detail)
            source.disable("draft-load-failed")
            return
        source._model = model
        source.set_probe(_probe_model_params(mp) if on_gpu else None, path,
                         _tensor_split_keepalive)
        mismatch = draft_vocab_mismatch(target_vocab, native_vocab_view(api, model))
        if mismatch:
            logger.warning("draft model %s does not share this model's vocabulary (%s)",
                           os.path.basename(path), mismatch)
            with quiet():
                source.close()
            source.disable("draft-vocab-mismatch")
            return
        try:
            draft_recurrent = api.has_hybrid_api() and (
                api.llama_model_is_recurrent(model) or api.llama_model_is_hybrid(model))
        except Exception:
            draft_recurrent = True
        if draft_recurrent:
            with quiet():
                source.close()
            source.disable("draft-rewind-unsupported")
            return
        with quiet():
            failure = source.create_context(self._ctx_capacity, self._offload_kqv)
            if failure:
                source.close()
        if failure:
            source.disable(failure)
        elif not on_gpu:
            source.status = "ok-cpu"

    def _model_has_recurrent_layers(self) -> Optional[bool]:
        """Whether the loaded model has recurrent layers (fully recurrent or
        hybrid); None when the runtime cannot say. A caller sizing recurrent
        snapshots treats None as recurrent, which the VRAM estimate also
        assumes."""
        try:
            if not api.has_hybrid_api():
                return None
            return bool(api.llama_model_is_recurrent(self._model_ptr)
                        or api.llama_model_is_hybrid(self._model_ptr))
        except Exception as exc:
            from localm.debuglog import logger
            logger.debug("recurrent-layer probe failed (%s); capping n-gram "
                         "drafts as for a recurrent model", type(exc).__name__)
            return None

    def _mtp_draft_budget(self, pos: int, tokens_left: Optional[int]) -> int:
        """How many drafts the step at *pos* may propose: the configured count,
        capped by the tokens left in the reply (None for no limit) and by room
        in both caches for the verification batch."""
        n = self._mtp_draft_max
        if tokens_left is not None:
            n = min(n, tokens_left)
        room = self._ctx_capacity - pos - 1
        if self._mtp_ctx_capacity:
            room = min(room, self._mtp_ctx_capacity - pos - 1)
        return max(0, min(n, room))

    def _mtp_rollback_snapshots(self, cp) -> int:
        """Recurrent-state snapshots a context needs so a step whose drafts are
        all rejected can still be rolled back."""
        return mtp_rs_seq(getattr(cp, "n_rs_seq", 0), self._mtp_draft_max)

    def _propose_drafts(self, token: int, pos: int, n_max: int, draft_sampler) -> list[int]:
        """Propose up to *n_max* tokens to follow *token* at *pos*.

        One draft decode carries the queued rows and *token* paired with the
        hidden state of pos - 1; each further draft is decoded with the draft
        head's own next-n row. Drafting stops at an end-of-generation token,
        which is never proposed. The draft cache ends holding positions up to
        and including *pos*. Caller holds _gen_lock. A failure stops drafting
        for this call and returns [].
        """
        if self._draft_pos + len(self._queued_tokens) != pos:
            self._stop_drafting_this_call("draft-out-of-step")
            return []
        tokens = list(self._queued_tokens) + [token]
        h_rows = self._queued_row_addrs() + [self._pending_h_addr(pos)]
        ret = self._decode_draft(tokens, self._draft_pos, h_rows)
        if ret != 0:
            self._stop_drafting_this_call("draft-decode-failed:%d" % ret)
            return []
        self._draft_pos = pos + 1
        self._queued_tokens = []
        drafts: list[int] = []
        row = len(tokens) - 1
        extended = False
        while True:
            draft = api.llama_sampler_sample(draft_sampler, self._mtp_ctx_ptr, row)
            if self._tokenizer.is_eog(draft):
                break
            drafts.append(draft)
            if len(drafts) >= n_max:
                break
            h = _address(api.llama_get_embeddings_nextn_ith(self._mtp_ctx_ptr, row))
            if h is None:
                break
            ret = self._decode_draft([draft], pos + len(drafts), [h])
            extended = True
            if ret != 0:
                self._stop_drafting_this_call("draft-decode-failed:%d" % ret)
                return []
            row = 0
        if extended and not api.llama_memory_seq_rm(
                api.llama_get_memory(self._mtp_ctx_ptr), 0, pos + 1, -1):
            self._stop_drafting_this_call("draft-trim-failed")
            return []
        return drafts

    def _create_mtp_context(self, n_ctx: int, offload_kqv: bool = True,
                            n_threads: Optional[int] = None, quiet=None) -> str:
        """Create the MTP draft context at *n_ctx* tokens and wire the hidden-state
        exchange between it and the main context.

        The draft context is sized like the main one, so a position the main
        context can hold is one the draft context can hold. Returns "" on
        success, otherwise the status naming why no draft context exists:
        "no-mtp-graph" (also when no model is loaded), "no-ctx-type-field",
        "context-refused" or "hidden-state-refused". "context-refused" carries a
        ``:kv_cache_type=<type>`` suffix when the KV cache type is quantised.
        """
        model = self._model_ptr
        if model is None or not api.llama_model_mtp_support(model)[0]:
            return "no-mtp-graph"
        cp_mtp = self._mtp_context_params(n_ctx, offload_kqv, n_threads)
        if cp_mtp is None:
            # Without ctx_type this build cannot be ASKED for an MTP context, so
            # llama_init_from_model would hand back a second ordinary decoder
            # with its own uncharged KV cache.
            return "no-ctx-type-field"
        if quiet is None:
            quiet = contextlib.nullcontext
        with quiet():
            self._mtp_ctx_ptr, _ = _alloc_guard.create_with_ram_retry(
                lambda params: api.llama_init_from_model(model, params), cp_mtp)
        if not self._mtp_ctx_ptr:
            self._mtp_ctx_ptr = None
            self._mtp_ctx_capacity = 0
            return refusal_status("context-refused", self._kv_cache_type)
        self._mtp_ctx_capacity = cp_mtp.n_ctx
        self._n_embd = int(api.llama_model_n_embd_nextn(model))
        # The target exposes its hidden state; the draft consumes it masked. Both
        # must take, or the head is starved and drafting is worse than not
        # drafting.
        exposed = api.llama_set_embeddings_nextn(self._ctx_ptr, True, False)
        consumed = api.llama_set_embeddings_nextn(self._mtp_ctx_ptr, True, True)
        self._mtp_wants_h = bool(exposed and consumed and self._n_embd > 0)
        if not self._mtp_wants_h:
            api.llama_free(self._mtp_ctx_ptr)
            self._mtp_ctx_ptr = None
            self._mtp_ctx_capacity = 0
            return "hidden-state-refused"
        self._draft_pos = 0
        self._queued_tokens = []
        self._attach_backend_draft_sampler()
        return ""

    def _mtp_context_params(self, n_ctx: int, offload_kqv: bool,
                            n_threads: Optional[int] = None):
        """The parameters of an MTP draft context of *n_ctx* cells, or None when
        the loaded model cannot build one or the runtime's parameters have no
        ``ctx_type`` field."""
        model = self._model_ptr
        if model is None or not api.llama_model_mtp_support(model)[0]:
            return None
        cp = api.llama_context_default_params()
        if not hasattr(cp, "ctx_type"):
            return None
        from ._structs import LLAMA_CONTEXT_TYPE_MTP
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        cp.n_ctx = n_ctx
        cp.n_batch = min(n_ctx, _MTP_DRAFT_BATCH)
        cp.n_ubatch = cp.n_batch
        cp.offload_kqv = offload_kqv
        apply_kv_cache_type(cp, self._kv_cache_type)
        if n_threads is not None:
            cp.n_threads = n_threads
            cp.n_threads_batch = n_threads
        return cp

    def _attach_backend_draft_sampler(self) -> None:
        """Have the draft context pick its greedy draft inside llama_decode.

        The chain is attached to sequence 0 of the draft context and freed with
        it. A runtime that cannot run it on the backend keeps sampling drafts on
        the CPU, which gives the same tokens.
        """
        self._mtp_backend_chain = None
        if not api.has_backend_sampling():
            return
        chain = _greedy_chain()
        if api.llama_set_sampler(self._mtp_ctx_ptr, 0, chain):
            self._mtp_backend_chain = chain
            return
        api.llama_sampler_free(chain)
        from localm.debuglog import logger as _dbg
        _dbg.debug("MTP: the draft sampler runs on the CPU (backend sampling refused)")

    def _free_backend_draft_sampler(self) -> None:
        """Free the draft context's backend sampler chain; call after freeing the context."""
        chain = self._mtp_backend_chain
        self._mtp_backend_chain = None
        if chain is not None:
            api.llama_sampler_free(chain)

    @_alloc_guard.replaces_context
    def _rebuild_mtp_context(self, n_ctx: int, offload_kqv: bool) -> None:
        """Replace the draft context with one sized to the freshly created main
        context, which starts with an empty KV cache like the draft one.

        Called right after the main context is recreated and before anything is
        decoded into it, so the main context exposes its hidden state from its
        first decode. A draft context that cannot be recreated stops
        speculation for the model with the status naming why.
        """
        if self._mtp_ctx_ptr is not None:
            api.llama_free(self._mtp_ctx_ptr)
            self._mtp_ctx_ptr = None
        self._free_backend_draft_sampler()
        self._mtp_ctx_capacity = 0
        self._mtp_draft_stale = False
        self._draft_pos = 0
        self._queued_tokens = []
        failure = self._create_mtp_context(n_ctx, offload_kqv, self._n_threads)
        if failure:
            self._disable_mtp(failure, "the draft context could not be recreated "
                                       "at %d tokens (%s)" % (n_ctx, failure))

    def _stop_drafting_this_call(self, status: str) -> None:
        """Stop speculating for the rest of this generation and record why.

        The model keeps its speculation capability: the next request drafts
        again. The draft cache may now miss tokens the main cache holds, so the
        next prefill refills it from the whole prompt.
        """
        self.mtp_active_this_call = False
        self._mtp_drafting = False
        self.mtp_call_status = status
        self._mtp_draft_stale = True
        self._queued_tokens = []
        from localm.debuglog import logger as _dbg
        _dbg.info("MTP: speculation stopped for this reply - %s", status)

    def _disable_mtp(self, status: str, detail: str) -> None:
        """Turn speculation off for the rest of this model's life, and say why."""
        self._mtp_usable = False
        self.supports_mtp = False
        self.mtp_status = status
        from localm.debuglog import logger as _dbg
        _dbg.info("MTP: speculation disabled - %s", detail)

    def _prefill_mtp(self, tokens: list[int], base_pos: int,
                     h_rows: Optional[list[Optional[int]]] = None,
                     mid_reply: bool = False) -> None:
        """Mirror prefilled *tokens*, at base_pos.., into the MTP draft cache.

        Token i is paired with the hidden state at ``h_rows[i]``, which belongs
        to the position before it. Without *h_rows* the first token gets the
        held state for base_pos - 1 when there is one and every other token gets
        zeros. No row produces an output. On success the draft cache holds
        positions up to base_pos + len(tokens).

        The draft context is recreated at the main context's size whenever the
        main one is, so a position the main cache holds fits the draft cache. A
        prompt that still would not fit stops speculation here rather than
        paying a failing decode per token. A draft decode that fails leaves the
        draft cache out of step with the main one, which is the same dead end;
        with *mid_reply* it stops drafting for this call only, and the next
        prefill refills the draft cache.
        """
        if not tokens:
            return
        cap = self._mtp_ctx_capacity
        if cap and base_pos + len(tokens) > cap:
            self._disable_mtp(
                "draft-context-full",
                "the conversation outgrew the %d-token draft context" % cap)
            return
        if h_rows is None:
            h_rows = [self._pending_h_addr(base_pos)] + [None] * (len(tokens) - 1)
        for i in range(0, len(tokens), _MTP_DRAFT_BATCH):
            piece = tokens[i:i + _MTP_DRAFT_BATCH]
            try:
                ret = self._decode_draft(piece, base_pos + i,
                                         h_rows[i:i + _MTP_DRAFT_BATCH], output_last=False)
            except Exception as exc:
                if mid_reply:
                    self._stop_drafting_this_call("draft-catchup-error:%s" % type(exc).__name__)
                else:
                    self._disable_mtp("draft-prefill-error:%s" % type(exc).__name__,
                                      "the draft prefill raised %s" % type(exc).__name__)
                return
            if ret != 0:
                if mid_reply:
                    self._stop_drafting_this_call("draft-catchup-failed:%d" % ret)
                else:
                    self._disable_mtp("draft-prefill-failed:%d" % ret,
                                      "the draft prefill returned %d" % ret)
                return
            self._draft_pos = base_pos + i + len(piece)

    def _after_prefill_chunk(self, chunk: list[int], base: int) -> None:
        """Pair a main prefill chunk just decoded at *base* with its hidden states.

        Mirrors the chunk into the draft cache, each token paired with the
        hidden state of the position before it, and keeps the chunk's last row
        for the first draft.
        """
        n = len(chunk)
        if not n or not self._mtp_wants_h:
            return
        if self._draft_tracking() and self._draft_pos == base:
            rows = [self._pending_h_addr(base)] + (self._main_h_rows(n - 1) if n > 1 else [])
            self._prefill_mtp(chunk, base, rows)
        self._capture_h(n - 1, base + n - 1)

    def _sync_draft_cache(self, prefix: int, tokens: list[int]) -> None:
        """Make the draft cache hold exactly tokens[:prefix] before a suffix
        prefill.

        Keeps what it already shares with the main cache and drops the rest; a
        stale draft cache is cleared. Positions the main cache keeps but the
        draft cache lacks are mirrored without hidden states, since the main
        context does not decode them again. A draft cache whose state cannot be
        established stops speculation for the model.
        """
        self._queued_tokens = []
        if self._pending_h_pos >= prefix:
            self._pending_h_pos = -1
        if self._mtp_ctx_ptr is None or not self._mtp_usable:
            return
        keep = 0 if self._mtp_draft_stale else min(prefix, self._draft_pos)
        self._mtp_draft_stale = False
        try:
            mem_mtp = api.llama_get_memory(self._mtp_ctx_ptr)
            if keep == 0:
                api.llama_memory_clear(mem_mtp, True)
            elif not api.llama_memory_seq_rm(mem_mtp, 0, keep, -1):
                api.llama_memory_clear(mem_mtp, True)
                keep = 0
        except Exception as exc:
            self._disable_mtp(
                "draft-trim-error:%s" % type(exc).__name__,
                "trimming the draft cache raised %s" % type(exc).__name__)
            return
        self._draft_pos = keep
        if keep < prefix:
            self._prefill_mtp(tokens[keep:prefix], keep)

    def _rebuild_kv_after_stuck_draft(self) -> bool:
        """Re-decode the emitted tokens into a cleared main KV cache.

        Called when a rejected draft token could not be removed from the cache,
        which leaves a cell at the position the next batch wants to write.
        ``_cached_tokens`` holds exactly the tokens already emitted, so decoding
        them from position 0 restores the state the caller's ``pos`` describes.
        Returns False when the rebuild itself fails.
        """
        tokens = list(self._cached_tokens)
        try:
            api.llama_memory_clear(api.llama_get_memory(self._ctx_ptr), True)
            for i in range(0, len(tokens), _PREFILL_CHUNK):
                batch = self._create_batch(tokens[i:i + _PREFILL_CHUNK], i,
                                           logits_at_last_only=True)
                try:
                    if api.llama_decode(self._ctx_ptr, batch) != 0:
                        return False
                finally:
                    api.llama_batch_free(batch)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("MTP: KV rebuild after a stuck draft cell failed (%s)",
                       type(exc).__name__)
            return False
        return True

    def _prefill_with_reuse(self, prompt_tokens: list[int], keep_prefix: bool = True,
                            rewind: bool = True) -> None:
        """
        Prefill keeping the common prefix with the previous call in the KV
        cache: remove diverging cached tokens, decode only the new suffix.
        With *keep_prefix* False the cache is emptied and the whole prompt is
        decoded from position 0. With *rewind* False, cached positions are
        never removed from inside the recurrent state (a state just loaded has
        no rollback snapshots): the cache resumes from a state checkpoint or
        starts over.
        """
        self._vision_kv = None
        mem = api.llama_get_memory(self._ctx_ptr)

        prefix = _common_prefix_len(self._cached_tokens, prompt_tokens) if keep_prefix else 0
        # The model must decode at least the final prompt token so the
        # logits for sampling position -1 are fresh.
        if prefix == len(prompt_tokens):
            prefix -= 1

        # Drop cached tokens past the common prefix. The empty-bookkeeping case
        # (``not self._cached_tokens``) is NOT redundant with ``prefix < len(...)``:
        # an image turn (_generate_image never appends its tokens) and a mid-generate
        # decode failure both leave the NATIVE KV populated while _cached_tokens is [].
        # Without this branch the guard is 0 < 0 (False), the wipe is skipped, and the
        # new prompt decodes onto stale KV at shifted positions (U-1: "sees earlier
        # text out of order"). A zero prefix clears the memory outright instead of
        # removing a range: recurrent state cannot be partially rewound,
        # so a range removal can leave it stale.
        if prefix == 0:
            api.llama_memory_clear(mem, True)
        elif prefix < len(self._cached_tokens) or not self._cached_tokens:
            if not (rewind and self._go_back(mem, 0, prefix)):
                # Partial removal unsupported (recurrent state): resume from the
                # newest state checkpoint inside the shared prefix, else start over.
                prefix = self._restore_checkpoint(mem, prompt_tokens, prefix)
                if prefix == 0:
                    api.llama_memory_clear(mem, True)
        self._drop_checkpoints_after(prefix)
        self.prompt_reused = prefix
        # The suffix below is mirrored into the draft cache at prefix + i, so the
        # draft cache has to end at prefix too.
        self._sync_draft_cache(prefix, prompt_tokens)

        ret = self._decode_prompt(prompt_tokens, prefix, _PREFILL_CHUNK)
        if ret != 0:
            # If partial reuse failed (e.g. a recurrent state conflict),
            # perform a full clean prefill from position 0
            self._cached_tokens = []
            self._checkpoints = []
            self.prompt_reused = 0
            api.llama_memory_clear(mem, True)
            self._sync_draft_cache(0, prompt_tokens)
            if prefix == 0:
                raise RuntimeError(f"llama_decode failed during prefill (code {ret})")
            full_ret = self._decode_prompt(prompt_tokens, 0, _PREFILL_CHUNK)
            if full_ret != 0:
                raise RuntimeError(f"llama_decode failed during prefill (code {full_ret})")

        self._cached_tokens = list(prompt_tokens)

    def _prefill_stopped(self, done: int, total: int):
        """Drop the prompt cache and raise :class:`PrefillStopped` for a
        prompt decode stopped after *done* of *total* tokens."""
        self._cached_tokens = []
        self._checkpoints = []
        raise PrefillStopped(f"prompt decode stopped at token {done} of {total}")

    # The stop check of the prompt decodes running under stopping_decodes.
    _decode_stop: Optional[Callable[[], bool]] = None
    _abort_fn = None
    _abort_check_failed = False

    @contextlib.contextmanager
    def stopping_decodes(self, check: Optional[Callable[[], bool]]):
        """Within the block, a prompt decode on this model stops once *check*
        returns True (see :meth:`_decode_prompt` and :meth:`abortable_decode`).
        *check* None changes nothing. Caller holds ``_gen_lock``."""
        if check is None:
            yield
            return
        previous = self._decode_stop
        self._decode_stop = check
        try:
            yield
        finally:
            self._decode_stop = previous

    @contextlib.contextmanager
    def abortable_decode(self):
        """Within the block, a ``llama_decode`` on the live context stops early
        (returns 2) once the check of :meth:`stopping_decodes` returns True:
        llama.cpp's abort callback is installed on the context for the block
        and removed after it. On the CPU backend it is asked between graph
        nodes; a GPU backend finishes the batch it is computing. Nothing is
        installed when no check is set or the runtime lacks the callback.
        Caller holds ``_gen_lock``."""
        ctx = self._ctx_ptr
        if self._decode_stop is None or not ctx:
            yield
            return
        if self._abort_fn is None:
            self._abort_fn = api.LLAMA_ABORT_CALLBACK(self._abort_requested)
        installed = api.llama_set_abort_callback(ctx, self._abort_fn)
        try:
            yield
        finally:
            if installed:
                api.llama_set_abort_callback(ctx, None)

    def _abort_requested(self, _data) -> bool:
        """The native abort callback: the check of :meth:`stopping_decodes`.
        Never raises."""
        check = self._decode_stop
        return check is not None and self._stop_check_says_stop(check)

    def _stop_check_says_stop(self, check: Callable[[], bool]) -> bool:
        """*check*(), read as False when it raises (logged at WARNING once per
        model). Never raises."""
        try:
            return bool(check())
        except Exception:
            if not self._abort_check_failed:
                self._abort_check_failed = True
                from localm.debuglog import logger
                logger.warning("gguf: a decode stop check raised; it is read as "
                               "not stopping", exc_info=True)
            return False

    CHECKPOINT_TAIL = CHECKPOINT_TAIL
    # Called with (tokens done, prompt tokens) after each prompt batch
    # _decode_prompt finishes, while _prefill_progress_to is active.
    _prefill_progress: Optional[Callable[[int, int], None]] = None
    CHECKPOINTS_MAX = CHECKPOINTS_MAX

    def _resolve_moe_cache(self, requested: int, n_cpu_moe: int) -> int:
        """The bytes of MoE expert cache this model's contexts get: *requested*
        when the routed experts of *n_cpu_moe* layers were placed in system RAM
        and the load did not memory-map them, else 0 (logged at INFO with the
        reason)."""
        requested = max(0, int(requested or 0))
        if requested == 0:
            return 0
        from localm.debuglog import logger
        if n_cpu_moe <= 0 or self.moe_skip_reason is not None:
            logger.info("moe cache: off, no expert weights are kept in system RAM")
            return 0
        if self.mmap_mapped is not False:
            logger.info("moe cache: off, the expert weights in system RAM are %s",
                        "memory-mapped" if self.mmap_mapped else "possibly memory-mapped")
            return 0
        logger.info("moe cache: %d MiB of VRAM for the experts kept in system RAM",
                    requested >> 20)
        return requested

    def _apply_moe_cache(self, cp) -> None:
        """Give context params *cp* the MoE expert cache (``moe_cache_bytes``).
        A runtime whose context params have no ``moe_cache_size`` field gets
        none, logged at WARNING once, and the cache stays off."""
        if self.moe_cache_bytes <= 0:
            return
        if not hasattr(cp, "moe_cache_size"):
            from localm.debuglog import logger
            logger.warning("moe_cache_mib is set but this llama.cpp runtime has no MoE "
                           "expert cache; it stays off")
            self.moe_cache_bytes = 0
            return
        cp.moe_cache_size = self.moe_cache_bytes

    def _state_checkpoints_wanted(self) -> bool:
        """Whether prefill takes state checkpoints: the model has recurrent
        layers (whose cache cannot drop a range of positions) and the runtime
        exports the llama_state_seq_*_ext functions. Probed once; False when
        either cannot be told."""
        if self._checkpoints_wanted is None:
            try:
                self._checkpoints_wanted = bool(
                    self._memory_api_available() and api.has_state_seq_ext_api() is True
                    and self._model_has_recurrent_layers() is True)
            except Exception:
                self._checkpoints_wanted = False
        return self._checkpoints_wanted

    def _decode_prompt(self, prompt_tokens: list[int], start: int, step: int) -> int:
        """Decode ``prompt_tokens[start:]`` at positions start.. in chunks of
        at most *step* tokens. When state checkpoints are wanted, a chunk
        boundary is placed ``CHECKPOINT_TAIL`` tokens before the end and a
        checkpoint is taken there. Returns 0, or the first failing
        ``llama_decode`` code (the KV cache then holds a partial prompt).
        Raises RuntimeError when the model is unloaded partway, and
        :class:`PrefillStopped` once the stop check of
        :meth:`stopping_decodes` returns True, before a chunk or during one;
        the prompt cache is then dropped."""
        n = len(prompt_tokens)
        cut = n - self.CHECKPOINT_TAIL
        if not (start < cut and self._state_checkpoints_wanted()):
            cut = -1
        check = self._decode_stop
        i = start
        while i < n:
            if self._ctx_ptr is None:
                self._cached_tokens = []
                raise RuntimeError(
                    "Model was unloaded during prefill - request aborted."
                )
            if check is not None and self._stop_check_says_stop(check):
                self._prefill_stopped(i, n)
            end = min(i + step, n)
            if i < cut < end:
                end = cut
            chunk = prompt_tokens[i:end]
            batch = self._create_batch(chunk, i, logits_at_last_only=True)
            try:
                with self.abortable_decode():
                    ret = api.llama_decode(self._ctx_ptr, batch)
            finally:
                api.llama_batch_free(batch)
            if ret != 0:
                if check is not None and self._stop_check_says_stop(check):
                    self._prefill_stopped(i, n)
                return ret
            self.note_batch(end, len(chunk))
            self._after_prefill_chunk(chunk, i)
            if end == cut:
                self._save_checkpoint(prompt_tokens[:cut])
            i = end
            if self._prefill_progress is not None:
                self._prefill_progress(i, n)
        return 0

    @contextlib.contextmanager
    def _prefill_progress_to(self, on_status: Optional[Callable[[str], None]]):
        """While active, a prompt batch _decode_prompt finishes before the last
        one reports ``protocol.prefill_progress_status`` through *on_status*, at
        most once per ``protocol.PREFILL_PROGRESS_INTERVAL_S`` seconds. Each report also counts as the worker's sign of life for the
        first-token deadline (``_runner.FIRST_TOKEN_TIMEOUT_DEFAULT``)."""
        if on_status is None:
            yield
            return
        from localm.inference import protocol
        last = [time.monotonic()]

        def report(done: int, total: int) -> None:
            now = time.monotonic()
            if done >= total or now - last[0] < protocol.PREFILL_PROGRESS_INTERVAL_S:
                return
            last[0] = now
            on_status(protocol.prefill_progress_status(done, total))

        previous = self._prefill_progress
        self._prefill_progress = report
        try:
            yield
        finally:
            self._prefill_progress = previous

    def _read_seq_state(self, seq: int, flags: int, limit: Optional[int] = None):
        """Copy sequence *seq*'s state with *flags* (``llama_state_seq_flags``)
        into a new ctypes byte array and return it; None when it is empty,
        larger than *limit* bytes, or cannot be read (logged at INFO). Never
        raises."""
        from localm.debuglog import logger
        ctx = self._ctx_ptr
        if ctx is None:
            return None
        try:
            size = api.llama_state_seq_get_size_ext(ctx, seq, flags)
            if size <= 0:
                return None
            if limit is not None and size > limit:
                logger.info("gguf state: sequence %d state of %d MiB is over the "
                            "%d MiB available for a copy", seq, size >> 20, limit >> 20)
                return None
            buf = (ctypes.c_uint8 * size)()
            got = api.llama_state_seq_get_data_ext(ctx, buf, size, seq, flags)
        except Exception as exc:
            logger.info("gguf state: reading sequence %d raised %s", seq, type(exc).__name__)
            return None
        if got != size:
            logger.info("gguf state: reading sequence %d returned %d of %d bytes",
                        seq, got, size)
            return None
        return buf

    def _write_seq_state(self, seq: int, data, flags: int) -> bool:
        """Load *data* from ``_read_seq_state`` into sequence *seq*. False when
        the runtime refuses it (logged at INFO). Never raises."""
        from localm.debuglog import logger
        ctx = self._ctx_ptr
        if ctx is None:
            return False
        try:
            ok = api.llama_state_seq_set_data_ext(ctx, data, len(data), seq, flags) == len(data)
        except Exception as exc:
            logger.info("gguf state: loading sequence %d raised %s", seq, type(exc).__name__)
            return False
        if not ok:
            logger.info("gguf state: sequence %d did not take a %d-byte state", seq, len(data))
        return ok

    def _save_checkpoint(self, tokens: list[int]) -> None:
        """Keep the recurrent part of sequence 0's state, which holds exactly
        *tokens*, as the newest checkpoint; the oldest is dropped past
        ``CHECKPOINTS_MAX``. A state that cannot be read is not kept. Never
        raises."""
        buf = self._read_seq_state(0, api.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        if buf is None:
            return
        self._checkpoints = [c for c in self._checkpoints if len(c.tokens) != len(tokens)]
        self._checkpoints.append(_StateCheckpoint(list(tokens), buf))
        del self._checkpoints[:-self.CHECKPOINTS_MAX]

    def _restore_checkpoint(self, mem, prompt_tokens: list[int], prefix: int) -> int:
        """Put sequence 0 back to the newest checkpoint whose tokens are a
        prefix of ``prompt_tokens[:prefix]``: restore its recurrent state and
        drop every cached position from its end on. Returns the number of
        tokens the cache then holds, or 0 when no checkpoint applies or the
        restore fails (the caller clears the cache). Never raises."""
        from localm.debuglog import logger
        best = newest_checkpoint(self._checkpoints, prompt_tokens, prefix)
        if best is None:
            return 0
        n = len(best.tokens)
        ok = self._write_seq_state(0, best.data, api.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
        if ok:
            try:
                ok = bool(api.llama_memory_seq_rm(mem, 0, n, -1))
            except Exception as exc:
                logger.info("gguf prefill: trimming to the state checkpoint at %d tokens "
                            "raised %s", n, type(exc).__name__)
                ok = False
        if not ok:
            logger.info("gguf prefill: the state checkpoint at %d tokens could not be "
                        "restored; prefilling the whole prompt", n)
            self._checkpoints = []
            return 0
        return n

    def _drop_checkpoints_after(self, prefix: int) -> None:
        """Forget the checkpoints holding more than *prefix* tokens: the cache
        no longer holds their tokens past *prefix*."""
        self._checkpoints = [c for c in self._checkpoints if len(c.tokens) <= prefix]

    @_alloc_guard.replaces_context
    def _prefill_fresh_context(self, prompt_tokens: list[int], needed: int,
                               plan: Optional[tuple[int, bool]] = None,
                               ram_fallback: bool = False,
                               keep_prefix: bool = True) -> None:
        """Recreate the context and prefill the prompt into it.

        With *keep_prefix*, the live cache is first copied to host memory and
        loaded into the new context when it shares at least half its tokens
        with *prompt_tokens* (``_snapshot_cache``), and only the rest is
        prefilled; otherwise the new context starts empty.

        *plan*, when given, is the ``(n_ctx, offload_kqv)`` to create, already
        decided by ``_rightsize_plan``; ``_vram_check`` is then not consulted.
        With *ram_fallback*, a context that cannot be created with the KV cache
        in VRAM is created again at the same size with it in system RAM.

        Before the live context is freed, ``self._ram_check`` (when set) is
        asked whether available system RAM holds the new context, the host copy
        of the cache included: "no" raises ContextCapacityExceededError with the
        live context and its cache untouched, "fits_without_carry" recreates
        without carrying the cache, and a *ram_fallback* the RAM cannot hold is
        not attempted.

        When the new context cannot be created (with the KV cache in system
        RAM too, when *ram_fallback* tried it), or its creation or the adapters
        on it raise, the previous context is created
        again at its size and KV placement, with the adapters and the draft
        context, and the carried cache is loaded into it
        (:meth:`_reopen_context`); ContextCapacityExceededError is raised then.
        RuntimeError (or the exception the creation raised) is raised only
        when the previous context cannot be created again either; the model
        then has no context.

        Otherwise consults ``self._vram_check`` (when set) with the target n_ctx BEFORE
        freeing the live context, so a refusal leaves the old, still-working
        context and its cache intact instead of destroying it first and only
        then discovering the bigger replacement cannot fit. This is the same
        "will it fit" question the caller's own preflight already answered for
        the INITIAL load; growth (e.g. the very first prompt, since a request
        needing more than the base n_ctx forces a grow here) got no such check
        until this hook - only a NULL-pointer check on the result, after the
        native call already ran.
        """
        target = self._target_ctx(needed)
        offload_kqv = True
        decision = "planned" if plan is not None else None
        verdict = None
        vram_check = getattr(self, "_vram_check", None)
        if plan is not None:
            target, offload_kqv = plan
        elif vram_check is not None:
            # Ask WHERE this context's KV cache must live. The check reads
            # self._offload_kqv (the CURRENT placement) to charge correctly: the net
            # growth when the old KV is in VRAM and reclaimed by the free below, or the
            # full target when the old KV is already in system RAM (nothing to reclaim).
            # If it does not fit VRAM, keep the FULL window but put the KV cache in
            # system RAM (slower) rather than shrinking the window or refusing - a
            # degrade, not an abort, so a model that can run always runs.
            decision = vram_check(target, self._ctx_capacity)
            if decision is False:
                offload_kqv = False

        keep_prefix = keep_prefix and bool(self._ctx_ptr)
        ram_check = getattr(self, "_ram_check", None)
        if ram_check is not None:
            current = int(self._ctx_capacity) if self._ctx_ptr else 0
            current_kqv = self._offload_kqv is not False
            carry = len(self._cached_tokens) if keep_prefix else 0
            verdict = ram_check(target, offload_kqv, carry, current, current_kqv)
            if offload_kqv and ram_fallback and verdict != "no":
                fallback = ram_check(target, False, carry, current, current_kqv)
                if fallback == "no":
                    ram_fallback = False
                elif fallback == "fits_without_carry":
                    verdict = "fits_without_carry"
            if verdict == "no":
                raise self._ram_refusal(target, offload_kqv)
            if verdict == "fits_without_carry":
                from localm.debuglog import logger
                logger.info("gguf context: the available system RAM does not hold a copy of "
                            "the %d-token cache beside a %d-token context; prefilling the "
                            "whole prompt", carry, target)
                keep_prefix = False

        from localm.debuglog import logger as _log
        _log.info("gguf context: replacing the %d-token context with a %d-token one: VRAM "
                  "check %s, KV cache in %s, RAM check %s, RAM fallback %s",
                  int(self._ctx_capacity) if self._ctx_ptr else 0, target, decision,
                  "VRAM" if offload_kqv else "system RAM", verdict,
                  "allowed" if offload_kqv and ram_fallback else "not used")
        carried = (self._snapshot_cache(prompt_tokens, target)
                   if keep_prefix else None)
        previous = int(self._ctx_capacity) if self._ctx_ptr else 0
        previous_kqv = self._offload_kqv is not False
        self._consume_decode_refresh()
        self._debug_vram_stage("before free", target)
        if self._ctx_ptr:
            api.llama_free(self._ctx_ptr)
            self._ctx_ptr = None
        self._debug_vram_stage("after free", target)
        self._cached_tokens = []
        self._checkpoints = []
        self.prompt_reused = 0
        self._pending_h_pos = -1
        had_draft_context = self._mtp_ctx_ptr is not None
        if had_draft_context:
            api.llama_free(self._mtp_ctx_ptr)
            self._mtp_ctx_ptr = None
            self._free_backend_draft_sampler()
            self._mtp_ctx_capacity = 0

        cp = self._main_context_params(target, offload_kqv)
        # The grown context must keep the rollback snapshots too, or speculation
        # stops working the moment a conversation outgrows its first context.
        if self._spec_rollback_wanted() and hasattr(cp, "n_rs_seq"):
            cp.n_rs_seq = self._spec_rollback_snapshots(cp)

        failure: Optional[BaseException] = None
        model = self._model_ptr

        def ram_holds_kv() -> bool:
            return ram_check is None or ram_check(target, False, 0, 0, True) != "no"
        try:
            self._ctx_ptr = self._init_context(model, cp, ram_holds_kv)
            if self._kv_downgraded:
                offload_kqv = False
        except Exception as exc:
            failure = exc
            self._ctx_ptr = None
        try:
            if not self._ctx_ptr and offload_kqv and ram_fallback and model is not None:
                from localm.debuglog import logger
                logger.info("gguf context: a %d-token context with the KV cache in VRAM could "
                            "not be created (%s), keeping the KV cache in system RAM", target,
                            type(failure).__name__ if failure is not None else "refused")
                offload_kqv = False
                cp.offload_kqv = False
                failure = None
                self._ctx_ptr = self._init_context(model, cp)
            if self._ctx_ptr and self.is_diffusion:
                api.llama_set_causal_attn(self._ctx_ptr, False)
            if self._ctx_ptr:
                self._apply_adapters(self._ctx_ptr)
        except Exception as exc:
            failure = exc
            if self._ctx_ptr:
                api.llama_free(self._ctx_ptr)
                self._ctx_ptr = None
        if not self._ctx_ptr:
            where = ("even with the KV cache in system RAM"
                     if not offload_kqv else "with the KV cache in VRAM")
            if previous and self._reopen_context(previous, previous_kqv, carried,
                                                 had_draft_context):
                if failure is not None:
                    raise ContextCapacityExceededError(
                        f"A {target:,}-token context could not be created "
                        f"({type(failure).__name__}: {failure}); the {previous:,}-token "
                        f"context is kept."
                        + context_refused_note(self._kv_cache_type)) from failure
                raise ContextCapacityExceededError(
                    f"Not enough memory to create a {target:,}-token context, {where}; "
                    f"the {previous:,}-token context is kept."
                    + context_refused_note(self._kv_cache_type))
            if had_draft_context:
                self._disable_mtp("context-refused",
                                  "the main context could not be recreated at %d tokens" % target)
            if failure is not None:
                raise failure
            raise RuntimeError(
                f"Not enough memory to create a {target:,}-token context, {where}. "
                f"Start a new chat, lower n_ctx_max, or free some memory."
                + context_refused_note(self._kv_cache_type)
            )
        self._ctx_capacity = cp.n_ctx
        self._place_kv(cp.n_ctx, offload_kqv)
        self._debug_vram_stage("after create", cp.n_ctx)
        self._log_grow_outcome(cp.n_ctx)
        # Update the tokenizer's ctx reference
        self._tokenizer._ctx = self._ctx_ptr
        if had_draft_context and self._mtp_usable:
            self._rebuild_mtp_context(cp.n_ctx, offload_kqv)

        # Prefill in n_batch-sized chunks. A single llama_decode call with
        # more tokens than n_batch does not return an error - it aborts the
        # whole process inside the native library. Long chat histories
        # (prompt > 2048 tokens) land here whenever the context is recreated.
        if carried is not None and self._restore_cache(carried):
            self._prefill_with_reuse(
                prompt_tokens, rewind=self._model_has_recurrent_layers() is False)
            return

        ret = self._decode_prompt(prompt_tokens, 0, cp.n_batch)
        if ret != 0:
            self._cached_tokens = []
            self._checkpoints = []
            raise RuntimeError(f"llama_decode failed during prefill (code {ret})")

        self._cached_tokens = list(prompt_tokens)
        self._debug_vram_stage("after prefill", cp.n_ctx)

    def _reopen_context(self, n_ctx: int, offload_kqv: bool, carried,
                        draft: bool) -> bool:
        """Create the main context again at *n_ctx* cells with the KV cache
        placed by *offload_kqv*, after a larger replacement could not be
        created: the adapters applied, the draft context rebuilt when *draft*
        and MTP is usable, and *carried* (a ``_snapshot_cache`` copy, or None)
        loaded into it (:meth:`_restore_cache`), except for a model with
        recurrent layers that drafts: a loaded state has no rollback snapshots,
        so its cache stays empty. False, with no context, when
        it cannot be created or the adapters fail (logged at WARNING). Never
        raises."""
        from localm.debuglog import logger
        cp = self._main_context_params(n_ctx, offload_kqv)
        if self._spec_rollback_wanted() and hasattr(cp, "n_rs_seq"):
            cp.n_rs_seq = self._spec_rollback_snapshots(cp)
        try:
            ctx = self._init_context(self._model_ptr, cp)
        except Exception as exc:
            logger.warning("gguf context: the %d-token context could not be created again "
                           "(%s)", n_ctx, type(exc).__name__)
            return False
        if not ctx:
            logger.warning("gguf context: the %d-token context could not be created again",
                           n_ctx)
            return False
        try:
            if self.is_diffusion:
                api.llama_set_causal_attn(ctx, False)
            self._apply_adapters(ctx)
        except Exception as exc:
            api.llama_free(ctx)
            logger.warning("gguf context: the %d-token context was created again but its "
                           "adapters failed (%s)", n_ctx, type(exc).__name__)
            return False
        self._ctx_ptr = ctx
        self._ctx_capacity = cp.n_ctx
        self._place_kv(cp.n_ctx, offload_kqv)
        if self._tokenizer is not None:
            self._tokenizer.use_context(self._ctx_ptr)
        if draft and self._mtp_usable:
            self._rebuild_mtp_context(cp.n_ctx, offload_kqv)
        if carried is not None and not (
                self._spec_rollback_wanted()
                and self._model_has_recurrent_layers() is not False):
            self._restore_cache(carried)
        logger.info("gguf context: kept the %d-token context; the larger one did not fit",
                    cp.n_ctx)
        return True

    def _debug_vram_stage(self, stage: str, n_ctx: int) -> None:
        """Log this process's Windows video memory budget and usage at DEBUG as
        ``vram stage: <stage> n_ctx=... budget=... usage=...``. Does nothing
        unless DEBUG is enabled; never raises."""
        try:
            from localm.debuglog import logger as _dbg
            if not _dbg.isEnabledFor(10):
                return
            from localm.gpu_usage import process_vram_budget
            reading = process_vram_budget()
            _dbg.debug("vram stage: %s n_ctx=%d budget=%s usage=%s", stage, n_ctx,
                       reading[0] if reading else None, reading[1] if reading else None)
        except Exception:
            return

    def _snapshot_cache(self, prompt_tokens: list[int], target: int):
        """Copy sequence 0's whole state (KV cache and recurrent state) to host
        memory before the live context is replaced by one of *target* cells,
        when at least half the cached tokens are a prefix of *prompt_tokens*,
        the cache fits *target*, and the copy fits :meth:`_state_copy_limit`.
        Returns
        ``(tokens, data, checkpoints)`` or None. Never raises; a skip for RAM
        or a failed read is logged at INFO."""
        from localm.debuglog import logger
        tokens = list(self._cached_tokens)
        if (not tokens or len(tokens) > target or self._vision_kv is not None
                or 2 * _common_prefix_len(tokens, prompt_tokens) < len(tokens)):
            return None
        try:
            if not (self._memory_api_available() and api.has_state_seq_ext_api() is True):
                return None
        except Exception as exc:
            logger.info("gguf context: probing the state API raised %s", type(exc).__name__)
            return None
        limit = self._state_copy_limit()
        if limit is None:
            logger.info("gguf context: not carrying the %d-token cache into the new "
                        "context, the available system RAM is unknown", len(tokens))
            return None
        buf = self._read_seq_state(0, 0, limit)
        if buf is None:
            return None
        return tokens, buf, list(self._checkpoints)

    @staticmethod
    def _state_copy_limit() -> Optional[int]:
        """Bytes a host copy of KV state may take: the available system RAM
        less ``_sizing.CTX_RAM_MARGIN_BYTES``, at least 0; None when the
        available RAM cannot be read."""
        from localm.inference.backends.llamacpp._sizing import CTX_RAM_MARGIN_BYTES
        from localm.sysstats import system_ram
        _total, available = system_ram()
        return None if available is None else max(0, int(available) - CTX_RAM_MARGIN_BYTES)

    def _restore_cache(self, carried) -> bool:
        """Load a ``_snapshot_cache`` copy into the new live context's
        sequence 0 and take back its tokens and state checkpoints. False, with
        the cache emptied, when the load fails (logged at INFO). Never
        raises."""
        from localm.debuglog import logger
        tokens, buf, checkpoints = carried
        if not self._write_seq_state(0, buf, 0):
            logger.info("gguf context: the carried %d-token cache could not be loaded; "
                        "prefilling the whole prompt", len(tokens))
            ctx = self._ctx_ptr
            try:
                if ctx is not None:
                    api.llama_memory_clear(api.llama_get_memory(ctx), True)
            except Exception as exc:
                logger.info("gguf context: clearing the cache raised %s", type(exc).__name__)
            return False
        self._cached_tokens = tokens
        self._checkpoints = checkpoints
        return True

    def _reset_kv_for_image(self) -> None:
        """Empty the KV cache (and the MTP draft cache) so an image prefill can
        start at position 0 on a REUSED context. Uses the memory API when
        present, else recreates an empty context (older builds)."""
        self._cached_tokens = []
        self._pending_h_pos = -1
        self._queued_tokens = []
        if self._memory_api_available():
            try:
                mem = api.llama_get_memory(self._ctx_ptr)
                api.llama_memory_clear(mem, True)
                if self._mtp_ctx_ptr is not None and self._mtp_usable:
                    try:
                        mem_mtp = api.llama_get_memory(self._mtp_ctx_ptr)
                        api.llama_memory_clear(mem_mtp, True)
                        self._draft_pos = 0
                    except Exception as exc:
                        # The next text prefill clears a stale draft cache again.
                        self._mtp_draft_stale = True
                        from localm.debuglog import logger as _dbg
                        _dbg.info("MTP: clearing the draft cache for an image turn raised %s",
                                  type(exc).__name__)
                return
            except Exception:
                pass
        self._prefill_fresh_context([], self._ctx_capacity)   # empty, same size

    # Public API compatible with llama-cpp-python

    def create_chat_completion(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        stream: bool = False,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        logprobs: Optional[int] = None,
        logprob_sink: Optional[list] = None,
        cache_prompt: bool = True,
        raw_prompt: Optional[str] = None,
        samplers: Optional[dict] = None,
        **_ignored,
    ):
        """
        Generate a chat completion.

        With ``stream=True`` yields dicts matching the llama-cpp-python
        streaming format:
            {"choices": [{"delta": {"content": "<token>"}}]}

        With ``stream=False`` returns a single completion dict.

        ``thinking`` False or True starts the reply as ``thinking_prompt`` says.

        An encoder-decoder model generates through
        ``_generate_encoder_decoder``; ``thinking`` does not apply to it and is
        ignored.

        A diffusion language model answers through ``_generate_diffusion``,
        which polls *should_stop* between denoising steps, and refuses
        *samplers* and a non-zero *min_p*, *presence_penalty* or
        *frequency_penalty* with :class:`UnsupportedInputError`.

        *samplers* holds the optional samplers in use
        (``samplers.Resolution.values``).

        With *logprobs* (0 to ``MAX_TOP_LOGPROBS``) and *logprob_sink* (a list),
        every generated token is scored against the logits row it was sampled
        from, and ``(token_bytes, logprob, ((alt_bytes, alt_logprob), ...))`` is
        appended to *logprob_sink* before that token's text is produced, with
        *logprobs* alternatives per token. Pass both or neither. A diffusion
        language model refuses *logprobs* with :class:`UnsupportedInputError`.

        ``cache_prompt=False`` keeps no prefix of an earlier prompt in the KV
        cache: the reply is computed from a full prefill into an emptied cache,
        alone (see :meth:`_generate`). Encoder-decoder and diffusion models never
        keep one.

        *raw_prompt*, when given, is the whole prompt: it is tokenised as given
        (control tokens parsed, the vocabulary's BOS added when it asks for one),
        with no chat template, no reasoning-channel edit and no media; *messages*
        and *thinking* are then not read. An encoder-decoder model reads it as its
        encoder input.
        """
        if (logprobs is None) != (logprob_sink is None):
            raise ValueError("logprobs and logprob_sink must be passed together")
        if logprobs is not None and self.is_diffusion:
            from localm.inference.backends.base import UnsupportedInputError
            raise UnsupportedInputError(
                "logprobs cannot be returned by a diffusion language model")
        sampling: dict = {}
        if min_p is not None:
            sampling["min_p"] = min_p
        if presence_penalty is not None:
            sampling["penalty_present"] = presence_penalty
        if frequency_penalty is not None:
            sampling["penalty_freq"] = frequency_penalty
        if self.is_diffusion and any(value != 0 for value in sampling.values()):
            from localm.inference.backends.base import UnsupportedInputError
            raise UnsupportedInputError(
                "min_p, presence_penalty and frequency_penalty cannot be applied "
                "by a diffusion language model")
        if samplers:
            if self.is_diffusion:
                from localm.inference.backends.base import UnsupportedInputError
                raise UnsupportedInputError(
                    f"{', '.join(samplers)} cannot be applied by a diffusion language model")
            sampling["samplers"] = samplers
        if raw_prompt is not None:
            messages = [{"role": "user", "content": raw_prompt}]
        if self.is_encoder_decoder:
            return self._completion_result(self._generate_encoder_decoder(
                messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                grammar=grammar,
                grammar_lazy=grammar_lazy,
                grammar_triggers=grammar_triggers,
                seed=seed,
                on_status=on_status,
                sampling=sampling,
                logprobs=logprobs,
            ), stream, logprob_sink)

        reply_opener: str | Callable[[], str] = ""
        vision_opener: list[str] = []
        if raw_prompt is not None:
            going_to_vision = False
            tokens = self._loaded_tokenizer().encode(
                raw_prompt,
                add_bos=not raw_prompt.startswith(("<bos>", "<s>", "\ufeff")))
            if not tokens:
                from localm.inference.backends.base import (
                    EMPTY_RAW_PROMPT_MESSAGE, UnsupportedInputError)
                raise UnsupportedInputError(EMPTY_RAW_PROMPT_MESSAGE)
        else:
            # Use the model's embedded chat template when available (Gemma, Llama3,
            # Mistral, etc.) so we don't force ChatML on every model.
            prompt, fallback_reason = _apply_model_template(self._model_ptr, messages, thinking)
            if fallback_reason:
                self.chat_template_fallback_reason = fallback_reason

            # If the template already encodes a BOS marker (e.g. Gemma's "<bos>"),
            # parse_special=True (used inside encode) will convert it to the BOS
            # token, so we must NOT also ask for add_special=True to avoid doubling.
            # Otherwise keep add_bos=True so the tokenizer prepends BOS normally.
            bos_markers = ("<bos>", "<s>", "﻿")
            add_bos = not any(prompt.startswith(m) for m in bos_markers)
            from localm.inference.backends.base import (
                AUDIO_UNSUPPORTED_MESSAGE, AudioInputError, messages_contain_audio,
                messages_contain_image)
            has_audio = messages_contain_audio(messages)
            if has_audio and not self.supports_audio:
                raise AudioInputError(AUDIO_UNSUPPORTED_MESSAGE)
            going_to_vision = (getattr(self, "_mtmd", None) is not None
                               and (has_audio or messages_contain_image(messages)))
            if going_to_vision:
                untrusted_ranges = ()
                if any(untrusted_spans_of(m.get("content")) for m in messages):
                    from localm.debuglog import logger
                    logger.warning(
                        "textguard: this request takes the vision path, which "
                        "tokenises the whole prompt through mtmd in one call, so "
                        "untrusted spans keep special-token parsing ON; only the "
                        "text-level defang applies to this request")
            else:
                untrusted_ranges = _untrusted_prompt_ranges(
                    self._model_ptr, messages, prompt, fallback_reason, thinking)
            if thinking is not None and not going_to_vision:
                prompt = thinking_prompt(
                    prompt, api.llama_model_chat_template(self._model_ptr), thinking)
            if not going_to_vision:
                reply_opener = reply_opener_of(
                    prompt, None if grammar_lazy else grammar, self._grammar_takes)
            tokens = self._tokenizer.encode(
                prompt, add_bos=add_bos, untrusted_ranges=untrusted_ranges)

        if self.is_diffusion:
            gen = self._generate_diffusion(
                tokens,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                grammar=grammar,
                on_status=on_status,
                should_stop=should_stop,
            )
        elif going_to_vision:
            # Image present + an mmproj is loaded: evaluate the image+text via mtmd
            # instead of the text-only prefill. The text path below is untouched.
            sizes: list[int] = []
            start = functools.partial(
                self._generate_image,
                messages,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                on_status=on_status,
                sampling=sampling,
                grammar=grammar,
                grammar_lazy=grammar_lazy,
                grammar_triggers=grammar_triggers,
                logprobs=logprobs,
                cache_prompt=cache_prompt,
                thinking=thinking,
                opener_box=vision_opener,
                size_box=sizes,
            )
            gen = self._within_memory(start, max_tokens, lambda: sizes[-1] if sizes else 0,
                                      False, on_status)
        else:
            start = functools.partial(
                self._generate,
                tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                grammar=grammar,
                grammar_lazy=grammar_lazy,
                grammar_triggers=grammar_triggers,
                seed=seed,
                on_status=on_status,
                sampling=sampling,
                logprobs=logprobs,
                cache_prompt=cache_prompt,
            )
            gen = self._within_memory(start, max_tokens, lambda: len(tokens),
                                      raw_prompt is not None, on_status)

        if going_to_vision:
            reply_opener = lambda: vision_opener[0] if vision_opener else ""  # noqa: E731
        return self._completion_result(gen, stream, logprob_sink, reply_opener)

    def _within_memory(self, start: Callable[..., Iterator[int]], limit: int,
                       prompt_size: Callable[[], int], raw: bool,
                       on_status: Optional[Callable[[str], None]]) -> Iterator[int]:
        """The tokens of ``start(max_new_tokens=limit)``. When that raises
        ContextCapacityExceededError before its first token, it is started again
        with the limit cut to each context of :meth:`_sizes_after_refusal` in
        turn, and the last refusal is raised once none is left. *prompt_size*
        gives the prompt's tokens, read after the refusal; *raw* is True for a
        prompt that nobody can shorten. *on_status* gets ``window_short`` when
        the reply reaches a cut limit."""
        contexts: Optional[Iterator[int]] = None
        ask, wanted, made, n_prompt = limit, 0, 0, 0
        while True:
            gen = start(max_new_tokens=ask)
            try:
                for token in gen:
                    made += 1
                    yield token
                break
            except ContextCapacityExceededError as exc:
                if made:
                    raise
                refused = exc
            finally:
                close = getattr(gen, "close", None)
                if close is not None:
                    close()
            if contexts is None:
                n_prompt = prompt_size()
                wanted = self._target_ctx(
                    n_prompt + (limit if limit > 0 else self.RESERVE_STEP) + self.RESERVE_PAD)
                contexts = self._sizes_after_refusal(n_prompt, wanted, raw)
            size = next(contexts, None)
            if size is None:
                raise refused
            room = size - n_prompt - self.RESERVE_PAD
            ask = min(limit, room) if limit > 0 else room
            from localm.debuglog import logger
            logger.info("gguf context: %s The reply goes on within %d tokens, its limit "
                        "cut to %d", refused, size, ask)
        if contexts is not None and made >= ask and (ask < limit or limit <= 0):
            self._say_window_short(on_status, wanted)

    def _sizes_after_refusal(self, n_prompt: int, refused: int, raw: bool) -> Iterator[int]:
        """The contexts to try for a prompt of *n_prompt* tokens after one of
        *refused* cells was refused: one between the live context and *refused*
        that memory holds (:meth:`_memory_holds`), then the live context. The
        first asked for is half of *refused*, or, when that is too small, the
        middle between it and *refused* and so on; then half of that one and so
        on; each rounded by :meth:`_target_ctx`. Only sizes that leave enough
        room for a reply: ``compact.reply_reserve``, at most half the size, or
        32 tokens for a *raw* prompt."""
        from localm.inference.compact import reply_reserve

        def enough(size: int) -> bool:
            least = 32 if raw else min(reply_reserve(size), size // 2)
            return size - n_prompt - self.RESERVE_PAD >= least

        if n_prompt <= 0:
            return
        size = self._target_ctx(refused // 2)
        while size < refused and not enough(size):
            size = self._target_ctx((size + refused + 1) // 2)
        while self._ctx_capacity < size < refused and enough(size):
            if self._memory_holds(size):
                yield size
                break
            refused, size = size, self._target_ctx(size // 2)
        if self._ctx_ptr and enough(self._ctx_capacity):
            yield self._ctx_capacity

    def _memory_holds(self, n_ctx: int) -> bool:
        """Whether ``_ram_check`` allows a context of *n_ctx* cells with its KV
        cache where ``_vram_check`` puts it (system RAM on False, else VRAM).
        False when a check raises (logged at INFO)."""
        with self._gen_lock:
            live = self._ctx_capacity if self._ctx_ptr else 0
            check = getattr(self, "_vram_check", None)
            try:
                in_vram = check is None or check(n_ctx, live, hint=False) is not False
                return (self._ram_check is None
                        or self._ram_check(n_ctx, in_vram, 0, live,
                                           self._offload_kqv is not False) != "no")
            except Exception as exc:
                from localm.debuglog import logger
                logger.info("gguf context: %d tokens not tried, a memory check raised %s",
                            n_ctx, type(exc).__name__)
                return False

    def _completion_result(self, gen: Iterator[int], stream: bool,
                           logprob_sink: Optional[list] = None,
                           reply_opener: str | Callable[[], str] = ""):
        """The ``create_chat_completion`` result for the token generator *gen*:
        the streaming chunk generator when *stream*, else the whole completion
        dict. With *logprob_sink*, each token's record is appended to it as the
        token passes (see :func:`._logprobs.tap_records`). *reply_opener* is
        text the reply starts with that the prompt wrote (``reply_opener_of``),
        put before the generated text, or a function returning it, called once
        the first generated piece is in (see ``_after``)."""
        if logprob_sink is not None:
            from ._logprobs import tap_records
            gen = tap_records(gen, self._loaded_tokenizer().token_to_piece_bytes,
                              logprob_sink)
        if stream:
            return self._stream_chunks(gen, reply_opener, logprob_sink)
        else:
            full_text = "".join(self._decode_stream(gen, reply_opener, logprob_sink))
            return {
                "id": _make_chunk_id(),
                "object": "chat.completion",
                "created": int(time.time()),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_text},
                        "finish_reason": getattr(self, "last_finish_reason", "stop"),
                    }
                ],
            }

    def _decode_stream(self, gen: Iterator[int],
                       reply_opener: str | Callable[[], str] = "",
                       logprob_sink: Optional[list] = None) -> Iterator[str]:
        """Token-ID stream → text stream: stop-string filter, then marker
        scrub.  Chat output is always scrubbed; in debug mode the raw pre-scrub
        text is additionally written to the debug log - EXCEPT in privacy mode,
        where chat content is never persisted (debug_content_enabled).
        *reply_opener* (the open ``<think>`` a prompt ended with) is the first
        text, ahead of the generated text and not in the logged raw output;
        with *logprob_sink* it gets a record of its own there (``_after``)."""
        from localm.debuglog import debug_content_enabled, log_content
        # Decode token BYTES through one UTF-8-safe stream so a character split
        # across a token boundary is reassembled, not turned into U+FFFD.
        stop_ids = getattr(self, "_stop_token_ids", frozenset())
        if stop_ids:
            gen = _until_stop_token(gen, stop_ids)
        raw = _utf8_pieces(self._tokenizer.token_to_piece_bytes(t) for t in gen)
        stops = getattr(self, "_stop_strings", _STOP_STRINGS)
        if debug_content_enabled():
            captured: list = []

            def _tee(pieces):
                for p in pieces:
                    captured.append(p)
                    yield p

            try:
                yield from _scrub_stream(_filtered_stream(
                    _after(reply_opener, _tee(raw), logprob_sink), stops))
            finally:
                if captured:
                    log_content("raw model output:\n%s", "".join(captured))
        else:
            yield from _scrub_stream(_filtered_stream(
                _after(reply_opener, raw, logprob_sink), stops))

    def _stream_chunks(self, gen: Iterator[int],
                       reply_opener: str | Callable[[], str] = "",
                       logprob_sink: Optional[list] = None) -> Generator:
        chunk_id = _make_chunk_id()
        created  = int(time.time())
        for text in self._decode_stream(gen, reply_opener, logprob_sink):
            yield {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
            }
        # final chunk with finish_reason ("length" = max_tokens budget ran out)
        yield {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "choices": [{"index": 0, "delta": {},
                         "finish_reason": getattr(self, "last_finish_reason", "stop")}],
        }
