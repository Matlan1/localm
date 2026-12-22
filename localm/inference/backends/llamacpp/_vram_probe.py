# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone entry point: a long-lived DAEMON that answers the native ggml
backend's VRAM-view query on request, so a native abort inside the query can
never take down the caller.

llama.cpp's own CUDA/HIP error-check macro treats ANY driver-level failure from
the underlying hipMemGetInfo/cudaMemGetInfo call as unrecoverable and calls
abort() in C - a hard process crash no Python try/except can catch.

The daemon pays its cold-start cost (importing localm's llama.cpp binding and
loading the ggml/HIP runtime DLL) ONCE per process lifetime, or once per crash,
since a crash here only kills THIS daemon and the caller respawns a fresh one on
the next query; every query after the first is a plain newline-delimited pipe
round-trip.

Protocol (newline-delimited, line-buffered, over stdin/stdout): the caller
writes one line per request and reads one reply line. A "devices" line asks
for the native device inventory (see _loader.native_device_inventory, with the
Vulkan readings corrected by _card_usage.count_every_process) and is
answered with its one-line JSON, or an ERR reply when it cannot be taken; a
"budgets" line asks for the DXGI video memory reading of each hardware adapter
(``[[budget, usage, dedicated, name, luid], ...]``, usage being this daemon's) and is
answered with its one-line JSON, or an ERR reply; a "breakdown <json>" line asks for
the memory contexts of given sizes would hold for the load its ``params`` describe
(``GgufWorker.measure_breakdowns``) and is answered with its one-line JSON, or an ERR
reply; ANY
other line is the legacy memory request, answered with "<free_bytes>
<total_bytes>" (corrected the same way, " uncounted" added when a Vulkan figure
could not be) on success or an ERR reply on failure (load_lib() never ran/
failed, or the query itself failed). An ERR reply is the literal "ERR",
optionally followed by " <cause>" when the daemon knows WHY (its own
load_lib() failed at startup): stderr is discarded by the caller, so the
protocol line is the only channel that carries the reason into the caller's
debug log. Callers match on the "ERR" prefix, never equality. After each reply
the daemon waits for the next request. Exits cleanly when stdin hits EOF (the
caller closed the pipe, e.g. on normal exit OR because the OS closed all its
handles on a forceful kill - either way this process does not outlive its
caller). If a query aborts the process outright, the OS itself closes the pipes,
which the caller's next read observes as EOF/broken-pipe and treats as
"unmeasurable" - it may then respawn a fresh daemon for the next query.

Invoked as `python -m localm.inference.backends.llamacpp._vram_probe` by
loader.gpu_memory_isolated().
"""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Optional


def _opaque_tokens() -> Optional[bool]:
    """Whether the loaded llama.cpp keeps a token named in a token rule out of
    every character rule, asked of the runtime itself with a vocabulary-only load
    of a few-kilobyte model. ``None`` when the check cannot tell: the model does
    not load, or a character rule does not take the token's own text even when no
    token rule names it. ``False`` on a build whose grammar parser refuses token
    rules."""
    import tempfile
    from pathlib import Path

    from localm.inference.backends.llamacpp import _api as api
    from localm.inference.backends.llamacpp._structs import (
        LlamaTokenData, LlamaTokenDataArray, llama_token)
    from localm.setup_llama import tiny_model

    byte_a = 3 + ord("a")
    with tempfile.TemporaryDirectory(prefix="localm-grammar-probe-") as folder:
        model_path = tiny_model.write(Path(folder) / "probe.gguf")
        api.llama_backend_init()
        params = api.llama_model_default_params()
        params.vocab_only = True
        no_devices = (ctypes.c_void_p * 1)(None)
        params.devices = ctypes.cast(no_devices, ctypes.c_void_p).value
        model = api.llama_model_load_from_file(str(model_path), params)
        if not model:
            return None
        try:
            vocab = api.llama_model_get_vocab(model)

            def takes(grammar: str):
                sampler = api.llama_sampler_init_grammar(vocab, grammar.encode(), b"root")
                if not sampler:
                    return None
                data = (LlamaTokenData * 1)()
                data[0].id, data[0].logit, data[0].p = llama_token(byte_a), 0.0, 0.0
                arr = LlamaTokenDataArray(ctypes.cast(data, ctypes.POINTER(LlamaTokenData)),
                                          1, -1, False)
                api.llama_sampler_apply(sampler, ctypes.byref(arr))
                api.llama_sampler_free(sampler)
                return not math.isinf(arr.data[0].logit)

            if takes('root ::= "a" "b"') is not True:
                return None
            named = takes(f'root ::= "a" "b" | "c" <[{byte_a}]>')
            return False if named is None else not named
        finally:
            api.llama_model_free(model)


# The model handle the last "breakdown" request loaded, kept for the next one
# of the same model and settings: ``(key, worker)``.
_held: Optional[tuple] = None


def _release_held() -> None:
    """Free the model handle kept for the next "breakdown" request."""
    global _held
    held, _held = _held, None
    if held is not None:
        held[1].close()


def _measure_breakdowns(params: dict, n_ctxs: list, stamp=None) -> dict:
    """``GgufWorker.measure_breakdowns`` for *params* on a handle of the model
    kept from the last request when *stamp* (the model file's identity, as the
    caller read it) and every setting but the context size are the same, else
    on a new one (the old one is freed first)."""
    global _held
    import json

    from localm.inference.backends.llamacpp._worker import GgufWorker
    shape = {k: v for k, v in params.items() if k not in ("n_ctx", "n_ctx_max")}
    key = json.dumps([shape, stamp], sort_keys=True)
    if _held is None or _held[0] != key:
        _release_held()
        _held = (key, GgufWorker(**params))
    return _held[1].measure_breakdowns(n_ctxs, keep=True)


def _device_inventory(loader) -> Optional[list]:
    """``loader.native_device_inventory()`` with the Vulkan readings corrected
    for what every process holds (``_card_usage.count_every_process``)."""
    from localm.inference.backends.llamacpp._card_usage import count_every_process
    devs = loader.native_device_inventory()
    return None if devs is None else count_every_process(devs)


def _memory_reply(loader) -> Optional[str]:
    """The reply to a memory request: "<free_bytes> <total_bytes>", with
    " uncounted" added when a Vulkan figure could not be corrected for what
    every process holds, or None when ``loader.gpu_memory()`` cannot answer."""
    mem = loader.gpu_memory()
    if mem is None:
        return None
    free, total = int(mem[0]), int(mem[1])
    note = ""
    who = loader.single_gpu_identity() if sys.platform == "win32" else None
    if who:
        from localm.inference.backends.llamacpp._card_usage import count_every_process
        one = count_every_process([{"name": who[0], "description": who[1],
                                    "free": free, "total": total}])[0]
        free = int(one["free"])
        if one.get("counted") is False:
            note = " uncounted"
    return f"{free} {total}{note}"


def main() -> int:
    from localm._mp_spawn import suppress_native_error_dialogs
    suppress_native_error_dialogs()   # a native DLL failure loading llama.dll
                                       # here must degrade to a catchable
                                       # exception (-> "ERR"), never a blocking
                                       # modal dialog on this disposable daemon.

    import json

    from localm import updater_runtime

    # While an update is about to replace the runtime, answer without loading it.
    if updater_runtime.replacing_runtime_now():
        for _line in sys.stdin:
            print("ERR an update is replacing the runtime", flush=True)
        return 0

    from localm.inference.backends.llamacpp import _loader

    # When load_lib() itself failed, every query below answers ERR, and the
    # startup failure is remembered and carried in the ERR reply on a SINGLE
    # line - the protocol is one line per reply.
    load_err = ""
    loaded_identity = ""
    try:
        _loader.load_lib()
        loaded_identity = _loader.runtime_identity()
    except Exception as e:
        load_err = " ".join(f"load_lib failed: {e!r}"[:300].split())

    def _err_reply() -> str:
        return f"ERR {load_err}" if load_err else "ERR"

    for line in sys.stdin:
        if line.strip() == "opaque":
            try:
                verdict = None if load_err else _opaque_tokens()
                cause = "the check could not tell"
            except Exception as e:
                verdict = None
                cause = " ".join(f"opaque check failed: {e!r}"[:300].split())
            if verdict is None:
                print(_err_reply() if load_err else f"ERR {cause}", flush=True)
            else:
                print(f"{'1' if verdict else '0'} {loaded_identity}", flush=True)
            continue
        if line.strip() == "budgets":
            # The video memory budget, this process's usage and the dedicated
            # memory of each hardware adapter (gpu_usage._dxgi_adapters): read
            # from DXGI alone, without loading the runtime.
            try:
                from localm import gpu_usage
                adapters = gpu_usage._dxgi_adapters(
                    gpu_usage._DXGI_MEMORY_SEGMENT_GROUP_LOCAL, True)
                reply = json.dumps([list(a) for a in adapters])
            except Exception as e:
                reply = "ERR " + " ".join(f"budgets failed: {e!r}"[:300].split())
            print(reply, flush=True)
            continue
        if line.startswith("breakdown "):
            # The memory a context of each asked size would hold for a load,
            # from a handle of the model loaded without allocating anything.
            # A failure answers ERR with its cause; a native abort ends this
            # daemon and the caller starts a fresh one.
            if load_err:
                print(_err_reply(), flush=True)
                continue
            try:
                request = json.loads(line[len("breakdown "):])
                reply = json.dumps(_measure_breakdowns(request["params"], request["n_ctxs"],
                                                       request.get("stamp")))
            except Exception as e:
                reply = "ERR " + " ".join(f"breakdown failed: {type(e).__name__}: {e}".split())[:900]
            print(reply, flush=True)
            continue
        if line.strip() == "devices":
            # Native device inventory: the vulkan build's selectors need the
            # ggml registry's own index space. Same per-query posture as the
            # memory reply: a failure answers ERR, the daemon stays alive.
            try:
                devs = _device_inventory(_loader)
            except Exception:
                devs = None
            print(_err_reply() if devs is None else json.dumps(devs), flush=True)
            continue
        try:
            reply = _memory_reply(_loader)
        except Exception:
            reply = None
        print(_err_reply() if reply is None else reply, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
