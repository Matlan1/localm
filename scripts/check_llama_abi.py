#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-check localm's ctypes struct layouts against an upstream ``llama.h``.

This is a VERIFIER, not a generator. It parses the by-value structs localm passes
across the FFI boundary (``llama_model_params``, ``llama_context_params``) plus
``llama_batch`` out of a real ``llama.h``, computes each field's byte offset under
natural 64-bit alignment, and diffs those offsets against
``localm.inference.backends.llamacpp._structs``. It is the tripwire to run when
bumping the bundled llama.cpp build: a mid-struct REORDER or insertion (the
dangerous, memory-corrupting kind of drift) makes a named field's offset move and
this exits non-zero; a purely trailing field ADDITION is reported as a note (it
is absorbed safely by the structs' reserved pad and the default_params round-trip,
but is worth naming).

IT ALSO CHECKS ENUM DOMAINS, WHICH IS A SEPARATE QUESTION FROM LAYOUT. An
offset check reads WHERE a field sits and is blind to WHICH VALUES are legal in
it: a new enum member can become a function's default return without moving any
field by a byte.

The two enum outcomes are DISTINCT:

  * a NEW member appearing upstream is ADDITIVE. Reported loudly, exit code
    unchanged. It only becomes dangerous when it becomes the DEFAULT, which a
    header cannot show - see ``_check_enum``.
  * a CHANGED VALUE for a member localm already binds is the corrupting class.
    Hard fail.

IT ALSO CHECKS THE LIBMTMD SPEECH GENERATION BINDING (``mtmd_gen.py``) against
``tools/mtmd/mtmd.h`` and ``tools/mtmd/mtmd-helper.h`` at the same ref: the
interface is read from the headers (``mtmd_gen_audio_g2p`` declared =
state_v8, else ``mtmd_helper_gen_audio_max_frames`` declared = state_v7,
else ``mtmd_gen_audio_voice_name`` declared = state_v3, state_v4, state_v5 or state_v6 by the fields of ``mtmd_helper_gen_audio_inp``,
else ``mtmd_helper_gen_audio_next_is_text`` declared = state_v2,
else ``mtmd_gen_state_init`` declared = state, else legacy), every struct localm allocates must match field for field with the
same total size, and every function localm binds must take as many arguments as
localm declares, with the same structs passed or returned by value.

IT ALSO CHECKS THAT EVERY FUNCTION LOCALM BINDS IS STILL DECLARED, read from
localm's own source (``bound_functions``) and from ``llama.h``, the mtmd headers
and the ggml headers at the pinned release and at ``--ref``: a function localm
calls unconditionally that a header no longer declares fails, as does one the
pinned headers declare that ``--ref`` dropped. A function upstream marks
DEPRECATED fails too when localm calls it unconditionally, since upstream
removes those in bulk, and is reported when localm probes for it first.

IT ALSO CHECKS THE GGML BUFFER TYPE LAYOUT that ``_weight_pieces.py`` writes into
(``struct ggml_backend_buffer_type`` and its ``iface``, from
``ggml/src/ggml-backend-impl.h``) at the pin and at ``--ref``: the same fields
in the same order, each a pointer or the embedded iface.

IT ALSO CHECKS THE SIGNATURES localm gives the ``llama.h`` functions it binds in
``_api.py`` (``bound_signatures``): the number of arguments, and the size and kind
of each type and of the return type, against the prototypes of the same headers.

WHAT IT CANNOT SEE: an enum outside ``_ENUM_BINDINGS``, a default value, a change
of meaning behind an unchanged declaration, and a binding whose types are computed
at call time (the by-value params structs, which the layout check covers).

It complements the runtime guard ``_abi.verify_abi`` (which validates whatever DLL
is actually loaded on a user's machine) and the CI load test: this one catches
header-level drift before a build is even shipped.

Usage:
    python scripts/check_llama_abi.py                 # fetch the pinned ref's header
    python scripts/check_llama_abi.py --ref b9740     # a specific tag/commit/branch
    python scripts/check_llama_abi.py --header path/to/llama.h   # a local header

Stdlib only (urllib + re + ctypes), so it runs anywhere without extra installs.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import re
import sys
import urllib.request
from pathlib import Path
from typing import NamedTuple

# One upstream ref per llama_model_params layout localm binds, plus one for each
# llama_context_params layout from V3 on. The default run checks all eight.
LLAMA_ABI_REFS = {
    "v1": "b9870",    # pre-reorder: use_mmap/use_direct_io/use_mlock, main_gpu@24
    "v2": "b10360",   # post-reorder: load_mode@24, main_gpu@28, load_mtp
    "v3": "b10905",   # lazy_mode@28 inserted (b10653; named lazy_mode from b10679)
    "ctx_v3": "b11505",  # context_params moe_cache_size@112 inserted (b11480)
    "ctx_v4": "b12191",  # context_params moe_cache_cpu_share@120 inserted (b12191)
    "ctx_v5": "b13576",  # context_params kv_offload_dir@128 inserted (b13576)
    "ctx_v6": "b13733",  # context_params type_act@112 inserted (b13733)
    "ctx_v7": "b13758",  # context_params moe_cache_host_size@136 inserted (b13758)
}
LLAMA_ABI_REF = LLAMA_ABI_REFS["v3"]
_REPO = "ggml-org/llama.cpp"

# One upstream ref per libmtmd speech generation interface localm binds
# (localm.inference.backends.llamacpp.mtmd_gen). The default run checks all nine.
MTMD_SPEECH_REFS = {
    "legacy": "b11757",    # stateless: seed and state_data in mtmd_gen_inp/out
    "state": "b11908",     # mtmd_gen_state, 4-argument mtmd_gen_audio_process
    "state_v2": "b11941",  # n_past/out_mode/voice in the helper input, penalty pair in mtmd_gen_inp
    "state_v3": "b12061",  # no voice in the helper input, n_voices in mtmd_gen_audio_info
    "state_v4": "b12219",  # temp before seed in the helper input
    "state_v5": "b12424",  # speed and loudness after seed in the helper input
    "state_v6": "b12452",  # speaker_ref_text after speaker_ref in the helper input
    "state_v7": "b12458",  # cfg_scale/flow_steps, n_channels, backbone state in mtmd_gen_inp
    "state_v8": "b12497",  # speed and cfg_scale in mtmd_gen_inp, marker mtmd_gen_audio_g2p
}
_MTMD_HEADERS = ("tools/mtmd/mtmd.h", "tools/mtmd/mtmd-helper.h")

# Structs passed by value or read field-by-field.
_STRUCTS = ("llama_model_params", "llama_context_params", "llama_batch")


class _EnumBinding(NamedTuple):
    """One upstream enum whose DOMAIN localm binds, and where it binds it.

    The member VALUES are never restated here - they are read live out of the
    localm module named below. This registry records only WHERE localm's copy
    lives, so the verifier reads the same constants the runtime does.
    """
    c_enum: str      # the enum type's name in llama.h
    module: str      # the localm module holding the bound constants
    prefix: str      # localm-side constant prefix; the suffix is the member name
    c_prefix: str    # upstream member prefix, prepended to that same suffix
    members: tuple   # member suffixes localm binds, named rather than guessed
    gate: tuple      # (struct, field) that must exist for this enum to be expected


# Modules listed here must import cleanly with no side effect. Member suffixes
# are named explicitly rather than scanned by prefix; the `others` cross-check in
# _check_enum catches a binding this list omits.
_ENUM_BINDINGS = (
    _EnumBinding(
        c_enum="llama_load_mode",
        module="localm.inference.backends.llamacpp._structs",
        prefix="LLAMA_LOAD_MODE_",
        c_prefix="LLAMA_LOAD_MODE_",
        members=("AUTO", "NONE", "MMAP", "MLOCK", "MMAP_MLOCK", "DIRECT_IO"),
        gate=("llama_model_params", "load_mode"),
    ),
    _EnumBinding(
        c_enum="llama_lazy_mode",
        module="localm.inference.backends.llamacpp._structs",
        prefix="LLAMA_LAZY_MODE_",
        c_prefix="LLAMA_LAZY_MODE_",
        members=("OFF", "AUTO", "ON"),
        gate=("llama_model_params", "lazy_mode"),
    ),
    _EnumBinding(
        c_enum="llama_pooling_type",
        module="localm.inference.embedder",
        prefix="_POOLING_",
        c_prefix="LLAMA_POOLING_TYPE_",
        members=("UNSPECIFIED", "NONE", "MEAN", "CLS", "LAST", "RANK"),
        gate=("llama_context_params", "pooling_type"),
    ),
    _EnumBinding(
        c_enum="llama_context_type",
        module="localm.inference.backends.llamacpp._structs",
        prefix="LLAMA_CONTEXT_TYPE_",
        c_prefix="LLAMA_CONTEXT_TYPE_",
        members=("DEFAULT", "MTP"),
        gate=("llama_context_params", "ctx_type"),
    ),
)


# --------------------------------------------------------------------------- #
#  Header acquisition
# --------------------------------------------------------------------------- #

def _resolve_ref(ref: str) -> str:
    """Resolve ``latest`` to the newest upstream release tag with an uploaded
    build (for CI drift checks); any other value is used as-is. Falls back to
    the pin if the lookup fails or finds nothing usable.

    Goes through check_llama_pin.upstream_tags() rather than GitHub's own
    ``releases/latest`` endpoint: that endpoint resolves to the newest
    non-prerelease release, and upstream flags every real build release
    prerelease=true, so it returns a semver pointer tag with no per-platform
    assets instead of the newest build."""
    if ref != "latest":
        return ref
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_llama_pin
    tags, err = check_llama_pin.upstream_tags()
    if tags:
        return tags[0]
    pin = check_llama_pin.pinned_tag()
    print(f"  (could not resolve latest tag ({err or 'none found'}), using "
          f"the pin {pin})", file=sys.stderr)
    return pin


def _fetch_header(ref: str) -> str:
    """Fetch llama.h for *ref*, trying the modern include/ path then the old root."""
    last_err = None
    for path in ("include/llama.h", "llama.h"):
        url = f"https://raw.githubusercontent.com/{_REPO}/{ref}/{path}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "localm-abi-check"})
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.status == 200:
                    return r.read().decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise SystemExit(f"could not fetch llama.h for ref {ref!r}: {last_err}")


# --------------------------------------------------------------------------- #
#  Minimal C struct parsing (enough for these POD structs)
# --------------------------------------------------------------------------- #

def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _extract_block_body(header: str, keyword: str, name: str):
    """Brace body of ``<keyword> <name> { ... }``, or None if there is no such block.

    Requiring a ``{`` is what keeps this off the many non-definition mentions of
    the same name - ``enum llama_load_mode load_mode;`` inside a struct, and
    ``llama_load_mode_from_str(...)`` in a prototype, both match the name and
    neither is a definition.
    """
    m = re.search(keyword + r"\s+" + re.escape(name) + r"\s*\{", header)
    if not m:
        return None
    i = m.end()
    depth = 1
    start = i
    while i < len(header) and depth:
        if header[i] == "{":
            depth += 1
        elif header[i] == "}":
            depth -= 1
        i += 1
    return header[start:i - 1]


def _extract_struct_body(header: str, name: str) -> str:
    """Return the brace body of ``struct <name> { ... }`` from *header*."""
    body = _extract_block_body(header, "struct", name)
    if body is None:
        raise SystemExit(f"struct {name} not found in header")
    return body


def _field_size(decl: str) -> int:
    """Size in bytes of a field whose declaration (type up to the name) is *decl*."""
    d = decl.strip()
    if "*" in d:
        return 8                                  # any pointer
    # Function-pointer typedefs are declared without a '*' but are 8 bytes.
    if "callback" in d:
        return 8
    if re.search(r"\b(llama_seq_id|llama_token|llama_pos)\b", d):
        return 4
    if re.search(r"\b(int64_t|uint64_t|size_t)\b", d):
        return 8
    if re.search(r"\b(bool|int8_t|uint8_t|char)\b", d):
        return 1
    if re.search(r"\b(int16_t|uint16_t)\b", d):
        return 2
    # int32_t / uint32_t / float / int / unsigned / any enum -> 4
    if re.search(r"\b(int32_t|uint32_t|float|int|unsigned|enum)\b", d):
        return 4
    # Unknown scalar type: assume pointer-width and flag it.
    print(f"  ! unknown type, assuming 8 bytes: {d!r}", file=sys.stderr)
    return 8


def _parse_field_decls(body: str):
    """[(name, type text)] for each ';'-terminated field declaration in *body*."""
    decls = []
    for raw in _strip_comments(body).split(";"):
        decl = raw.strip()
        if not decl:
            continue
        names = re.findall(r"[A-Za-z_]\w*", decl)
        if not names:
            continue
        name = names[-1]
        decls.append((name, decl[: decl.rfind(name)]))
    return decls


def _parse_fields(body: str):
    """[(name, size)] for each ';'-terminated field declaration in *body*."""
    return [(name, _field_size(type_part)) for name, type_part in _parse_field_decls(body)]


def _layout(fields):
    """Compute (name, offset, size) per field under natural alignment, + total."""
    out = []
    off = 0
    max_align = 1
    for name, size in fields:
        align = size if size in (1, 2, 4, 8) else 8
        max_align = max(max_align, align)
        if off % align:
            off += align - (off % align)
        out.append((name, off, size))
        off += size
    if off % max_align:
        off += max_align - (off % max_align)
    return out, off


# --------------------------------------------------------------------------- #
#  localm side (ctypes introspection)
# --------------------------------------------------------------------------- #

def _header_model_params_layout(header: str) -> str:
    """Which llama_model_params layout a header carries: 'v1', 'v2' or 'v3'.

    Keyed on the fields that define each split rather than on a version
    number, so an arbitrary --ref or --header is classified by what it
    actually says. 'v3' matches the b10679+ spelling ``lazy_mode`` and the
    b10653..b10678 spelling ``tensor_read_lazy`` alike; the struct check then
    reports the latter as a missing field, which is a NAME difference."""
    body = _strip_comments(_extract_struct_body(header, "llama_model_params"))
    if re.search(r"\blazy_mode\b|\btensor_read_lazy\b", body):
        return "v3"
    return "v2" if re.search(r"\bload_mode\b", body) else "v1"


def _header_context_params_layout(header: str) -> str:
    """Which llama_context_params layout a header carries: 'v1' to 'v7'.

    Independent axis from the model_params split above (see _structs' module
    docstring). 'v7' is keyed on moe_cache_host_size (inserted after
    moe_cache_cpu_share at upstream b13758), 'v6' on type_act (inserted after
    type_v at upstream b13733), 'v5' on kv_offload_dir (inserted after
    moe_cache_cpu_share at upstream b13576), 'v4' on moe_cache_cpu_share (inserted after
    moe_cache_size at upstream b12191), 'v3' on moe_cache_size (inserted after
    type_v at upstream b11480), 'v2' on n_outputs_max_per_seq (inserted directly
    before n_threads sometime between lemonade b1307 and b10360)."""
    body = _strip_comments(_extract_struct_body(header, "llama_context_params"))
    if re.search(r"\bmoe_cache_host_size\b", body):
        return "v7"
    if re.search(r"\btype_act\b", body):
        return "v6"
    if re.search(r"\bkv_offload_dir\b", body):
        return "v5"
    if re.search(r"\bmoe_cache_cpu_share\b", body):
        return "v4"
    if re.search(r"\bmoe_cache_size\b", body):
        return "v3"
    return "v2" if re.search(r"\bn_outputs_max_per_seq\b", body) else "v1"


def _ensure_localm_importable() -> None:
    """Put the repo root on sys.path so ``localm`` imports from THIS checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _localm_layout(struct_name: str, layout: str):
    """name -> (offset, size) for localm's ctypes struct of the C *struct_name*."""
    import ctypes

    _ensure_localm_importable()
    from localm.inference.backends.llamacpp import _structs as S

    if struct_name == "llama_batch":
        cls = S.LlamaBatch
    else:
        cls = {
            "llama_model_params": {"v1": S.LlamaModelParamsV1,
                                   "v2": S.LlamaModelParamsV2,
                                   "v3": S.LlamaModelParamsV3},
            "llama_context_params": {"v1": S.LlamaContextParamsV1,
                                     "v2": S.LlamaContextParamsV2,
                                     "v3": S.LlamaContextParamsV3,
                                     "v4": S.LlamaContextParamsV4,
                                     "v5": S.LlamaContextParamsV5,
                                     "v6": S.LlamaContextParamsV6,
                                     "v7": S.LlamaContextParamsV7},
        }[struct_name][layout]
    out = {}
    for fname, ftype in cls._fields_:
        out[fname] = (getattr(cls, fname).offset, ctypes.sizeof(ftype))
    return out, ctypes.sizeof(cls)


# --------------------------------------------------------------------------- #
#  Enum domain (WHICH VALUES are legal, as opposed to WHERE the field sits)
# --------------------------------------------------------------------------- #

def _parse_enum_members(body: str):
    """({member: value}, {members whose value could not be read}) for an enum body.

    C enumerators may omit ``= N`` and take previous+1. An unreadable value
    therefore poisons every implicit member after it, so the running counter is
    dropped rather than guessed - a guessed value would be indistinguishable
    from a read one and could manufacture a false FAIL or a false ok.
    """
    members = {}
    unreadable = set()
    nxt = 0
    for raw in _strip_comments(body).split(","):
        item = raw.strip()
        if not item:
            continue
        name, eq, val = item.partition("=")
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            print(f"  ! unparseable enumerator, skipping: {item!r}", file=sys.stderr)
            unreadable.add(name)
            nxt = None
            continue
        if eq:
            try:
                nxt = int(val.strip(), 0)
            except ValueError:
                print(f"  ! non-literal enumerator value, cannot verify: {item!r}",
                      file=sys.stderr)
                unreadable.add(name)
                nxt = None
                continue
        elif nxt is None:
            unreadable.add(name)
            continue
        members[name] = nxt
        nxt += 1
    return members, unreadable


def _localm_enum_binding(binding: _EnumBinding):
    """({member suffix: value}, {suffixes the module names but this registry does not}).

    Values are read live out of the localm module, never restated in the
    registry, so this verifier compares against the same constants the runtime
    uses rather than against a copy that can drift from them.
    """
    _ensure_localm_importable()
    mod = importlib.import_module(binding.module)
    bound = {}
    for suffix in binding.members:
        val = getattr(mod, binding.prefix + suffix, None)
        # bool is an int subclass and never an enumerator; None means the named
        # constant is gone. Neither goes into `bound`.
        if isinstance(val, bool) or not isinstance(val, int):
            continue
        bound[suffix] = val
    missing = [s for s in binding.members if s not in bound]

    # Everything else under the same prefix.
    others = {}
    for attr in dir(mod):
        if not attr.startswith(binding.prefix):
            continue
        suffix = attr[len(binding.prefix):]
        if suffix in bound or suffix in binding.members:
            continue
        val = getattr(mod, attr)
        if isinstance(val, bool) or not isinstance(val, int):
            continue
        others[suffix] = val
    return bound, missing, others


def _check_enum(binding: _EnumBinding, header: str, additive: list) -> int:
    """Diff one bound enum's DOMAIN against *header*; return the problem count.

    Additive findings are APPENDED to *additive* instead of counted: a new
    upstream enumerator is safe on its own. A changed value for a name localm
    already binds IS counted - localm would be passing or accepting a number
    that no longer carries the meaning it binds.
    """
    gate_struct, gate_field = binding.gate
    struct_body = _extract_block_body(header, "struct", gate_struct)
    gated_in = struct_body is not None and re.search(
        r"\b" + re.escape(gate_field) + r"\b", _strip_comments(struct_body))
    body = _extract_block_body(header, "enum", binding.c_enum)

    if not gated_in:
        print(f"  skip  {binding.c_enum}: this header has no "
              f"{gate_struct}.{gate_field}, so it predates the enum")
        return 0
    if body is None:
        print(f"  FAIL  enum {binding.c_enum} not found, yet {gate_struct}."
              f"{gate_field} IS present - renamed upstream, or this parse broke. "
              "Either way the domain is UNVERIFIED, which is not the same as ok.")
        return 1

    upstream, unreadable = _parse_enum_members(body)
    if not upstream and not unreadable:
        print(f"  FAIL  enum {binding.c_enum} parsed to ZERO members - an empty "
              "parse reads exactly like a clean check, so it fails instead.")
        return 1
    bound, missing, others = _localm_enum_binding(binding)
    problems = 0
    if missing:
        print(f"  FAIL  {binding.module} no longer defines "
              f"{', '.join(binding.prefix + s for s in missing)} - the constants "
              "this registry names have moved or been renamed, so those members "
              "were NOT compared against anything.")
        problems += len(missing)
    if not bound:
        return problems or 1

    bound_c_names = set()
    for suffix, lm_val in sorted(bound.items(), key=lambda kv: kv[1]):
        cname = binding.c_prefix + suffix
        bound_c_names.add(cname)
        if cname in unreadable:
            print(f"  FAIL  {cname}: localm binds {lm_val}, upstream's value could "
                  "not be read from the header (see the ! line above)")
            problems += 1
        elif cname not in upstream:
            print(f"  NOTE  {cname}: localm binds {lm_val}, absent from this header "
                  "(it predates the member, or upstream removed it)")
        elif upstream[cname] != lm_val:
            print(f"  FAIL  {cname}: localm binds {lm_val}, upstream says "
                  f"{upstream[cname]} - a value localm passes or accepts has "
                  "changed meaning")
            problems += 1
        else:
            print(f"  ok    {cname:34s} = {lm_val}")

    # A constant localm defines under the same prefix that upstream also defines
    # as a member of this enum is a binding this registry omits.
    for suffix, lm_val in sorted(others.items(), key=lambda kv: kv[1]):
        cname = binding.c_prefix + suffix
        if cname in upstream or cname in unreadable:
            print(f"  FAIL  {binding.prefix}{suffix} = {lm_val} is a real "
                  f"{binding.c_enum} member upstream but is missing from this "
                  "script's _ENUM_BINDINGS, so its value went unchecked.")
            problems += 1

    for cname, up_val in sorted(upstream.items(), key=lambda kv: kv[1]):
        if cname not in bound_c_names:
            print(f"  NEW   {cname} = {up_val} (upstream defines it, localm does not "
                  "bind it)")
            additive.append(f"{binding.c_enum}.{cname} = {up_val}")
    return problems


# --------------------------------------------------------------------------- #
#  Diff
# --------------------------------------------------------------------------- #

def _check(struct_name: str, header: str, model_layout: str, context_layout: str) -> int:
    body = _extract_struct_body(header, struct_name)
    upstream, up_size = _layout(_parse_fields(body))
    # _localm_layout ignores the layout argument for llama_batch.
    layout = context_layout if struct_name == "llama_context_params" else model_layout
    localm, lm_size = _localm_layout(struct_name, layout)

    print(f"\n=== {struct_name} ===")
    print(f"  upstream native size: {up_size}   localm allocated size: {lm_size}")
    problems = 0
    last_named = max((o + s for _, o, s in upstream), default=0)

    for name, off, size in upstream:
        if name not in localm:
            if off >= _localm_last_named(localm):
                print(f"  NOTE  upstream field {name!r} at offset {off} is trailing and "
                      "not named in localm (absorbed by the reserved pad; consider naming it)")
            else:
                print(f"  FAIL  upstream field {name!r} at offset {off} missing in localm "
                      "(mid-struct - shifts the offsets of later fields)")
                problems += 1
            continue
        lm_off, lm_size_f = localm[name]
        if lm_off != off:
            print(f"  FAIL  {name}: upstream offset {off} != localm offset {lm_off}")
            problems += 1
        elif lm_size_f != size:
            print(f"  FAIL  {name}: upstream size {size} != localm size {lm_size_f} "
                  f"(offset {off})")
            problems += 1
        else:
            print(f"  ok    {name:30s} offset {off:3d} size {size}")

    if lm_size < last_named:
        print(f"  FAIL  localm struct ({lm_size}B) is SMALLER than upstream's named "
              f"fields ({last_named}B) - would under-allocate and read past the buffer")
        problems += 1
    return problems


def _localm_last_named(localm) -> int:
    """End offset of localm's last NON-reserved/pad named field."""
    end = 0
    for name, (off, size) in localm.items():
        if name.startswith("_pad") or name == "_reserved":
            continue
        end = max(end, off + size)
    return end


# --------------------------------------------------------------------------- #
#  libmtmd speech generation (structs localm allocates, prototypes it binds)
# --------------------------------------------------------------------------- #

def _fetch_mtmd_headers(ref: str) -> str:
    """mtmd.h followed by mtmd-helper.h at *ref*."""
    parts = []
    for path in _MTMD_HEADERS:
        url = f"https://raw.githubusercontent.com/{_REPO}/{ref}/{path}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "localm-abi-check"})
            with urllib.request.urlopen(req, timeout=20) as r:
                parts.append(r.read().decode("utf-8", errors="replace"))
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"could not fetch {path} for ref {ref!r}: {e}") from e
    return "\n".join(parts)


def _header_speech_interface(mtmd_text: str):
    """Which speech generation interface mtmd headers declare: the first
    interface in ``mtmd_gen._INTERFACE_MARKERS`` (the runtime's own table)
    whose marker function the headers declare, None when they declare none.
    A marker with several layouts in ``mtmd_gen._HELPER_INPUT_FAMILIES`` is
    the layout whose helper input has the fields ``mtmd_helper_gen_audio_inp``
    declares, else the one sharing most of them, the newer on a tie: the
    header-side reading of what the runtime tells apart by the bytes
    ``mtmd_helper_gen_audio_inp_default`` returns."""
    _ensure_localm_importable()
    from localm.inference.backends.llamacpp import mtmd_gen as G

    text = _strip_comments(mtmd_text)
    for marker, interface in G._INTERFACE_MARKERS:
        if _prototype(text, marker) is None:
            continue
        family = G._HELPER_INPUT_FAMILIES.get(interface, (interface,))
        body = _extract_block_body(text, "struct", "mtmd_helper_gen_audio_inp")
        if len(family) == 1 or body is None:
            return family[-1]
        declared = set(dict(_parse_field_decls(body)))

        def fields(candidate):
            cls = G._INTERFACE_STRUCTS[candidate]["mtmd_helper_gen_audio_inp"]
            return {name for name, _t in cls._fields_}

        for candidate in family:
            if fields(candidate) == declared:
                return candidate
        return max(reversed(family), key=lambda c: len(fields(c) & declared))
    return None


def _prototype(text: str, name: str, macro: str = "MTMD_API"):
    """(return type, [parameter declarations]) of the *macro* prototype of
    *name* in comment-stripped *text*, or None when it is not declared."""
    m = re.search(macro + r"\s+([^;{}()]*?)\b" + re.escape(name) + r"\s*\(", text)
    if not m:
        return None
    i = m.end()
    depth = 1
    start = i
    while i < len(text) and depth:
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
        i += 1
    params = [p.strip() for p in text[start:i - 1].split(",")]
    if params in ([""], ["void"]):
        params = []
    return m.group(1).strip(), params


_C_QUALIFIERS = {"const", "struct", "enum", "unsigned", "signed"}


def _c_type(decl: str, *, named: bool):
    """(base type name, pointer depth) of a C declaration; *named* drops the
    trailing parameter name."""
    stars = decl.count("*")
    words = [w for w in re.findall(r"[A-Za-z_]\w*", decl) if w not in _C_QUALIFIERS]
    if named and len(words) > 1:
        words = words[:-1]
    return (words[-1] if words else ""), stars


def _ctype_mismatch(base: str, stars: int, bound, structs) -> str:
    """Why the ctypes type *bound* cannot stand for the C type *base* with
    *stars* pointer levels, or "" when it can. A pointer to a struct localm
    binds must point at localm's class for it; any other pointer may be bound
    as ``c_void_p``; a scalar must have the C type's size and float-ness."""
    import ctypes

    if stars:
        if bound is ctypes.c_void_p:
            return "" if base not in structs else f"is c_void_p, not POINTER({base})"
        if bound is ctypes.c_char_p:
            return "" if stars == 1 and base == "char" else "is c_char_p"
        target = getattr(bound, "_type_", None)
        if not isinstance(bound, type) or not issubclass(bound, ctypes._Pointer):
            return f"is {getattr(bound, '__name__', bound)}, not a pointer"
        return _ctype_mismatch(base, stars - 1, target, structs)
    if base == "void":
        return "" if bound is None else f"returns {bound.__name__}, not void"
    if base in structs:
        return "" if bound is structs[base] else (
            f"is {getattr(bound, '__name__', bound)}, not {structs[base].__name__}")
    if (bound is None or bound in (ctypes.c_void_p, ctypes.c_char_p)
            or not hasattr(bound, "_type_") or isinstance(bound._type_, type)):
        return f"is {getattr(bound, '__name__', bound)}, not a scalar"
    size = _field_size(base)
    if ctypes.sizeof(bound) != size:
        return f"is {bound.__name__} ({ctypes.sizeof(bound)} bytes), not {size} bytes"
    if (base in ("float", "double")) != (bound in (ctypes.c_float, ctypes.c_double)):
        return f"is {bound.__name__}, float-ness differs"
    return ""


def _localm_speech_binding(interface: str):
    """(C struct name -> ctypes class, function name -> (restype, argtypes))
    localm binds for the speech *interface*."""
    _ensure_localm_importable()
    from localm.inference.backends.llamacpp import mtmd_gen as G

    structs = G._INTERFACE_STRUCTS[interface]
    signatures = {**G._SIGNATURES, **G._INTERFACE_SIGNATURES[interface]}
    return structs, signatures


def _check_speech_struct(name: str, text: str, cls, structs) -> int:
    """Every upstream field of struct *name* at localm's offset and size and of
    a ctypes type that can stand for its C type (see :func:`_ctype_mismatch`;
    an enum is an int), and the same total size: localm allocates these
    structs, so a trailing field is a failure too."""
    import ctypes

    body = _extract_block_body(text, "struct", name)
    print(f"\n=== {name} ===")
    if body is None:
        print(f"  FAIL  struct {name} not found in the mtmd headers")
        return 1
    upstream, up_size = _layout(_parse_fields(body))
    localm = [(f, getattr(cls, f).offset, ctypes.sizeof(t)) for f, t in cls._fields_]
    problems = 0
    if [u[0] for u in upstream] != [f[0] for f in localm]:
        print(f"  FAIL  fields differ: upstream {[u[0] for u in upstream]} != localm "
              f"{[f[0] for f in localm]}")
        problems += 1
    lm = {f: (o, s) for f, o, s in localm}
    decls = dict(_parse_field_decls(body))
    bound_types = dict(cls._fields_)
    for fname, off, size in upstream:
        if fname not in lm:
            continue
        if lm[fname] != (off, size):
            print(f"  FAIL  {fname}: upstream offset {off} size {size} != localm "
                  f"offset {lm[fname][0]} size {lm[fname][1]}")
            problems += 1
            continue
        base, stars = _c_type(decls[fname], named=False)
        if re.search(r"\benum\b", decls[fname]):
            base = "int"
        why = _ctype_mismatch(base, stars, bound_types[fname], structs)
        if why:
            print(f"  FAIL  {name}.{fname}: upstream {decls[fname].strip()!r} is bound "
                  f"wrongly: {why}")
            problems += 1
        else:
            print(f"  ok    {fname:30s} offset {off:3d} size {size}")
    if ctypes.sizeof(cls) != up_size:
        print(f"  FAIL  size: upstream {up_size} != localm {ctypes.sizeof(cls)}")
        problems += 1
    return problems


def _check_speech_function(name: str, text: str, restype, argtypes, structs) -> int:
    """The prototype of *name* has as many parameters as localm's *argtypes*,
    and the return type and every parameter type match localm's ctypes types
    (see :func:`_ctype_mismatch`)."""
    proto = _prototype(text, name)
    if proto is None:
        print(f"  FAIL  {name}: not declared in the mtmd headers")
        return 1
    ret, params = proto
    problems = 0
    if len(params) != len(argtypes):
        print(f"  FAIL  {name}: upstream takes {len(params)} argument(s) "
              f"({', '.join(params) or 'void'}), localm declares {len(argtypes)}")
        problems += 1
    pairs = [(ret, restype, False)] + [
        (p, a, True) for p, a in zip(params, argtypes, strict=False)]
    for decl, bound, named in pairs:
        why = _ctype_mismatch(*_c_type(decl, named=named), bound, structs)
        if why:
            print(f"  FAIL  {name}: upstream {decl!r} is bound wrongly: {why}")
            problems += 1
    if not problems:
        print(f"  ok    {name}({len(params)})")
    return problems


def check_speech(mtmd_text: str, label: str, seen: set) -> int:
    """Diff localm's speech generation binding against mtmd headers; the
    interface is read from the headers. Adds the interface to *seen*."""
    interface = _header_speech_interface(mtmd_text)
    print(f"\n############ Checking localm's speech binding against {label} "
          f"[interface: {interface}] ############")
    if interface is None:
        print("  FAIL  no speech generation interface localm binds is declared "
              "(none of mtmd_gen_audio_g2p, mtmd_helper_gen_audio_max_frames, "
              "mtmd_gen_audio_voice_name, "
              "mtmd_helper_gen_audio_next_is_text, mtmd_gen_state_init "
              "or mtmd_gen_inp_default); speech is refused on this runtime")
        return 1
    seen.add(interface)
    text = _strip_comments(mtmd_text)
    structs, signatures = _localm_speech_binding(interface)
    problems = 0
    for cname, cls in structs.items():
        problems += _check_speech_struct(cname, text, cls, structs)
    print("\n=== speech generation prototypes ===")
    for fname, (restype, argtypes) in signatures.items():
        problems += _check_speech_function(fname, text, restype, argtypes, structs)
    return problems


# --------------------------------------------------------------------------- #
#  Bound functions (every native function localm calls must still be declared)
# --------------------------------------------------------------------------- #

# Header groups, keyed by the function-name prefix they declare.
_FUNCTION_HEADERS = {
    "llama": ("include/llama.h",),
    "mtmd": _MTMD_HEADERS,
    "ggml": ("ggml/include/ggml.h", "ggml/include/ggml-backend.h"),
}
_NATIVE_NAME = re.compile(r"^(llama|mtmd|ggml)_[a-z0-9_]+$")
_API_MACRO = re.compile(r"\b(LLAMA_API|MTMD_API|GGML_API|GGML_BACKEND_API)\b")

# Calls that take a native function name and fail without it, and calls that
# take one and answer "absent" instead. getattr is a probe only with a default.
_BIND_CALLS = frozenset({"_bind", "_read_raw", "getattr"})
_PROBE_CALLS = frozenset({"hasattr", "_has_symbol", "_ggml_sym", "_sym",
                          "_resolve_staging"})
# Python modules whose attributes share the C names; their attributes (also when
# held as an attribute, such as self._api) are not bindings.
_PYTHON_ALIASES = frozenset({"api", "_api"})
# Packages whose tuples of native names are probe lists, and whose attribute
# reads (lib.llama_x) are bindings; elsewhere an attribute that looks like a
# native name is an ordinary field.
_PROBE_LIST_DIRS = (("localm", "inference", "backends", "llamacpp"),)
# A different native library with its own headers.
_SKIP_DIRS = (("localm", "media"),)


class BoundFunction(NamedTuple):
    """A native function localm references, where, and whether a missing one
    fails a call (some binding of it sits in a function that does not probe for
    it first)."""
    name: str
    required: bool
    sites: tuple


def _under(parts: tuple, prefix: tuple) -> bool:
    return parts[:len(prefix)] == prefix


def _scopes(tree) -> dict:
    """node -> the innermost function definition containing it, or *tree*."""
    import ast

    scope_of: dict = {}
    stack = [(tree, tree)]
    while stack:
        node, scope = stack.pop()
        for child in ast.iter_child_nodes(node):
            inner = (child if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                     else scope)
            scope_of[child] = inner
            stack.append((child, inner))
    return scope_of


def _native_references(tree, probe_lists: bool):
    """(name, node, is_bind) for every native function name *tree* binds or
    probes; when *probe_lists*, tuples of names count as probes and attributes
    read off a loaded library count as bindings."""
    import ast

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            fname = (func.id if isinstance(func, ast.Name)
                     else func.attr if isinstance(func, ast.Attribute) else None)
            if fname not in _BIND_CALLS and fname not in _PROBE_CALLS:
                continue
            is_bind = fname in _BIND_CALLS and not (
                fname == "getattr" and len(node.args) > 2)
            for arg in node.args:
                if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and _NATIVE_NAME.match(arg.value)):
                    yield arg.value, node, is_bind
        elif (probe_lists and isinstance(node, ast.Attribute)
                and _NATIVE_NAME.match(node.attr)):
            base = node.value
            if not ((isinstance(base, ast.Name) and base.id in _PYTHON_ALIASES)
                    or (isinstance(base, ast.Attribute) and base.attr in _PYTHON_ALIASES)):
                yield node.attr, node, True
        elif probe_lists and isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for elt in node.elts:
                if (isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        and _NATIVE_NAME.match(elt.value)):
                    yield elt.value, elt, False


def bound_functions(root: Path) -> dict:
    """name -> BoundFunction for every llama/mtmd/ggml function the localm
    package under *root* binds or probes, read from its source: string
    arguments of the binding helpers and of hasattr/getattr, attributes read
    off a loaded library, and (inside the llama.cpp backend) tuples of names
    used as probe lists. A binding is guarded when the function containing it
    (or the module, at top level) also probes that name."""
    import ast

    sites: dict = {}
    binds: dict = {}     # name -> scopes holding a binding
    probes: dict = {}    # name -> scopes holding a probe
    for path in sorted((root / "localm").rglob("*.py")):
        parts = path.relative_to(root).parts
        if any(_under(parts, d) for d in _SKIP_DIRS):
            continue
        rel = "/".join(parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        scope_of = _scopes(tree)
        probe_lists = any(_under(parts, d) for d in _PROBE_LIST_DIRS)
        for name, node, is_bind in _native_references(tree, probe_lists):
            sites.setdefault(name, []).append(f"{rel}:{node.lineno}")
            key = (rel, getattr(scope_of[node], "lineno", 0))
            (binds if is_bind else probes).setdefault(name, set()).add(key)
    return {name: BoundFunction(name, bool(binds.get(name, set()) - probes.get(name, set())),
                                tuple(where))
            for name, where in sites.items()}


def declared_functions(text: str) -> dict:
    """name -> True when deprecated, for every function a header *text*
    declares with an API export macro."""
    text = re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", "", _strip_comments(text), flags=re.M)
    text = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', text)
    out: dict = {}
    for m in re.finditer(r"\b((?:llama|mtmd|ggml)_[A-Za-z0-9_]*)\s*\(", text):
        start = max(text.rfind(c, 0, m.start()) for c in ";{}") + 1
        statement = text[start:m.start()]
        outside = re.sub(r"\b\w*DEPRECATED\(", "", statement, count=1)
        if not _API_MACRO.search(statement) or outside.count("(") != outside.count(")"):
            continue
        out[m.group(1)] = out.get(m.group(1), False) or "DEPRECATED" in statement
    return out


def _fetch_function_headers(ref: str) -> dict:
    """prefix -> concatenated header text at *ref* for each _FUNCTION_HEADERS group."""
    out = {}
    for prefix, paths in _FUNCTION_HEADERS.items():
        parts = []
        for path in paths:
            url = f"https://raw.githubusercontent.com/{_REPO}/{ref}/{path}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "localm-abi-check"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    parts.append(r.read().decode("utf-8", errors="replace"))
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"could not fetch {path} for ref {ref!r}: {e}") from e
        out[prefix] = "\n".join(parts)
    return out


def check_functions(bound: dict, headers: dict, label: str,
                    pinned: dict | None = None, deprecated: list | None = None) -> int:
    """Check every function in *bound* against *headers* (prefix -> header text;
    a prefix with no text is not checked). A FAIL for a required function the
    headers do not declare, for one they declare DEPRECATED (upstream's notice
    that it will be removed, after which every call to it fails), and for any
    function the *pinned* headers declare that these no longer do. A NOTE for a
    probed function the headers do not declare, and for a probed one declared
    DEPRECATED. Every deprecated one is also appended to *deprecated* as
    "name (label)"."""
    print(f"\n############ Checking the functions localm binds against {label} "
          "############")
    declared = {p: declared_functions(t) for p, t in headers.items() if t}
    was_declared = ({p: declared_functions(t) for p, t in pinned.items() if t}
                    if pinned else {})
    problems = 0
    checked = 0
    for name in sorted(bound):
        fn = bound[name]
        prefix = name.split("_", 1)[0]
        if prefix not in declared:
            continue
        checked += 1
        where = ", ".join(fn.sites[:3]) + (" ..." if len(fn.sites) > 3 else "")
        if name in declared[prefix]:
            if declared[prefix][name]:
                if deprecated is not None:
                    deprecated.append(f"{name} ({label})")
                if fn.required:
                    print(f"  FAIL  {name} is DEPRECATED upstream and localm calls it "
                          f"with no fallback; once it is removed every call fails ({where})")
                    problems += 1
                else:
                    print(f"  NOTE  {name} is DEPRECATED upstream and will be removed; "
                          f"localm probes for it first ({where})")
            continue
        if fn.required:
            print(f"  FAIL  {name} is not declared; every load that reaches it raises "
                  f"AttributeError ({where})")
            problems += 1
        elif name in was_declared.get(prefix, {}):
            print(f"  FAIL  {name} was declared at the pin and is gone; what it "
                  f"gates turns off without an error ({where})")
            problems += 1
        else:
            print(f"  NOTE  {name} is probed for and not declared here ({where})")
    print(f"  {checked} function(s) checked, {problems} problem(s)")
    if not checked:
        print("  FAIL  no bound function was checked: the scan or the headers are empty")
        problems += 1
    return problems


_SIGNATURE_MODULE = "localm.inference.backends.llamacpp._api"


def _static_type(node, names: dict):
    """The ctypes type the expression *node* names: None, a module-level name of
    *names*, an attribute of one, or ``ctypes.POINTER`` of such a type. Raises
    LookupError for any other expression."""
    import ast
    import ctypes

    if isinstance(node, ast.Constant) and node.value is None:
        return None
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Attribute):
        owner = _static_type(node.value, names)
        if not hasattr(owner, node.attr):
            raise LookupError(node.attr)
        return getattr(owner, node.attr)
    if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "POINTER"
            and len(node.args) == 1):
        return ctypes.POINTER(_static_type(node.args[0], names))
    raise LookupError(type(node).__name__)


def bound_signatures(module_name: str = _SIGNATURE_MODULE) -> dict:
    """name -> [(restype, argtypes, line)] for every ``_bind("name", restype,
    *argtypes)`` call in *module_name* whose types are its module-level names or
    ``ctypes.POINTER`` of them. A call that computes a type is left out."""
    import ast

    _ensure_localm_importable()
    module = importlib.import_module(module_name)
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    out: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_bind"
                and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant)):
            continue
        try:
            types = [_static_type(a, vars(module)) for a in node.args[1:]]
        except LookupError:
            continue
        out.setdefault(node.args[0].value, []).append((types[0], types[1:], node.lineno))
    return out


def _localm_structs() -> dict:
    """C struct name -> localm's ctypes class for it, for every class of
    ``_structs`` named after its struct (``LlamaBatch`` = ``llama_batch``)."""
    import ctypes

    _ensure_localm_importable()
    from localm.inference.backends.llamacpp import _structs as S
    return {re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower(): cls
            for name, cls in vars(S).items()
            if isinstance(cls, type) and issubclass(cls, ctypes.Structure)}


def _declared_type(decl: str, text: str, *, named: bool):
    """(base type name, pointer depth) of the declaration *decl*, with an enum
    as ``int`` and a typedef of *text* followed to what it names; None for a
    function pointer."""
    if re.search(r"\benum\b", decl):
        return "int", decl.count("*")
    base, stars = _c_type(decl, named=named)
    if "[" in decl:
        stars += 1
    for _ in range(4):
        if re.search(r"\(\s*\*\s*" + re.escape(base) + r"\s*\)", text):
            return None
        m = re.search(r"\btypedef\s+([^;{}()]*?)\b" + re.escape(base) + r"\s*;", text)
        if m is None:
            break
        inner, extra = _c_type(m.group(1), named=False)
        if inner == base or not inner:
            break
        base, stars = inner, stars + extra
    if base == "callback" or base.endswith("_callback"):
        return None
    return base, stars


def _signature_problems(text: str, proto, restype, argtypes, structs) -> list:
    """What differs between a C prototype and a ctypes signature."""
    import ctypes

    ret, params = proto
    if len(params) != len(argtypes):
        return [f"takes {len(params)} argument(s) ({', '.join(params) or 'void'}), "
                f"localm declares {len(argtypes)}"]
    out = []
    for decl, bound, named in [(ret, restype, False)] + [
            (p, a, True) for p, a in zip(params, argtypes, strict=True)]:
        declared = _declared_type(decl, text, named=named)
        if declared is None:
            why = "" if bound is ctypes.c_void_p or hasattr(bound, "_flags_") else (
                f"is {getattr(bound, '__name__', bound)}, not a function pointer")
        else:
            why = _ctype_mismatch(*declared, bound, structs)
        if why:
            out.append(f"{decl!r} is bound wrongly: {why}")
    return out


def check_signatures(signatures: dict, llama_text: str, label: str) -> int:
    """Check every entry of *signatures* (see :func:`bound_signatures`) that
    *llama_text* declares: at least one of the signatures localm binds a name
    with must match the prototype."""
    print(f"\n############ Checking the signatures localm binds against {label} "
          "############")
    text = _strip_comments(llama_text)
    structs = _localm_structs()
    checked = problems = 0
    for name in sorted(signatures):
        proto = _prototype(text, name, r"\bLLAMA_API\b")
        if proto is None:
            continue
        checked += 1
        found = [(line, _signature_problems(text, proto, r, a, structs))
                 for r, a, line in signatures[name]]
        if any(not p for _line, p in found):
            continue
        problems += 1
        for line, lines in found:
            for why in lines:
                print(f"  FAIL  {name} (_api.py:{line}): {why}")
    print(f"  {checked} signature(s) checked, {problems} problem(s)")
    if not checked:
        print("  FAIL  no signature was checked: the scan or the header is empty")
        problems += 1
    return problems


_GGML_IMPL_HEADER = "ggml/src/ggml-backend-impl.h"
# (upstream struct, localm ctypes class in llamacpp._weight_pieces)
_BUFFER_TYPE_STRUCTS = (
    ("ggml_backend_buffer_type_i", "BufferTypeIface"),
    ("ggml_backend_buffer_type", "BufferType"),
)


def _fetch_ggml_impl_header(ref: str) -> str:
    """ggml/src/ggml-backend-impl.h at *ref*."""
    url = f"https://raw.githubusercontent.com/{_REPO}/{ref}/{_GGML_IMPL_HEADER}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "localm-abi-check"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"could not fetch {_GGML_IMPL_HEADER} for ref {ref!r}: {e}") from e


def _buffer_type_fields(body: str):
    """[(name, kind)] per field of a ggml buffer type struct body, in order.

    *kind* is ``"pointer"`` for a function pointer, a pointer or a ``ggml_*_t``
    handle typedef, ``"struct <name>"`` for an embedded struct, else the type text.
    """
    fields = []
    for raw in _strip_comments(body).split(";"):
        decl = " ".join(raw.split())
        if not decl:
            continue
        fn = re.search(r"\(\s*\*\s*(\w+)\s*\)", decl)
        if fn:
            fields.append((fn.group(1), "pointer"))
            continue
        name = re.findall(r"[A-Za-z_]\w*", decl)[-1]
        type_text = decl[: decl.rfind(name)].strip()
        if "*" in type_text or re.fullmatch(r"ggml_\w+_t", type_text):
            fields.append((name, "pointer"))
        else:
            fields.append((name, type_text))
    return fields


def check_buffer_type(text: str, label: str) -> int:
    """Compare ``_weight_pieces.BufferTypeIface`` / ``BufferType`` with the
    ggml buffer type structs in *text* (ggml-backend-impl.h). Every localm field
    is a pointer or the embedded iface, so the same names in the same order with
    the same kinds is the same layout. Returns the number of mismatches."""
    _ensure_localm_importable()
    from localm.inference.backends.llamacpp import _weight_pieces as W
    print(f"\n=== ggml buffer type layout ({label}) ===")
    bad = 0
    for c_name, py_name in _BUFFER_TYPE_STRUCTS:
        body = _extract_block_body(text, "struct", c_name)
        if body is None:
            print(f"  FAIL struct {c_name} not found")
            bad += 1
            continue
        upstream = _buffer_type_fields(body)
        ours = []
        for fname, ftype in getattr(W, py_name)._fields_:
            if isinstance(ftype, type) and issubclass(ftype, ctypes.Structure):
                c_struct = {py: c for c, py in _BUFFER_TYPE_STRUCTS}[ftype.__name__]
                ours.append((fname, f"struct {c_struct}"))
            else:
                ours.append((fname, "pointer"))
        if upstream != ours:
            print(f"  FAIL struct {c_name}: upstream {upstream}, localm {py_name} {ours}")
            bad += 1
        else:
            print(f"  ok   struct {c_name}: {len(ours)} fields")
    return bad


def _check_buffer_type_layout(args) -> int:
    """The buffer type layout check at the pin and, with --ref, at that ref too."""
    if args.header:
        print("\n=== ggml buffer type layout: not checked with --header ===")
        return 0
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_llama_pin
    refs = [check_llama_pin.pinned_tag()]
    if args.ref:
        ref = _resolve_ref(args.ref)
        if ref not in refs:
            refs.append(ref)
    return sum(check_buffer_type(_fetch_ggml_impl_header(r), f"{_REPO}@{r}") for r in refs)


def _check_bound_functions(args, deprecated: list) -> int:
    """The bound-function check for one run: against the local headers given
    (only the groups given), or else against the pinned release and, with
    --ref, that ref too, which must keep everything the pin declares."""
    bound = bound_functions(Path(__file__).resolve().parent.parent)
    signatures = bound_signatures()
    if args.header:
        headers = {"llama": Path(args.header).read_text(encoding="utf-8", errors="replace")}
        if args.mtmd_header:
            headers["mtmd"] = "\n".join(
                Path(h).read_text(encoding="utf-8", errors="replace")
                for h in args.mtmd_header)
        return (check_functions(bound, headers, args.header, deprecated=deprecated)
                + check_signatures(signatures, headers["llama"], args.header))
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_llama_pin
    pin = check_llama_pin.pinned_tag()
    pinned = _fetch_function_headers(pin)
    total = check_functions(bound, pinned, f"{_REPO}@{pin} (the pin)",
                            deprecated=deprecated)
    total += check_signatures(signatures, pinned["llama"], f"{_REPO}@{pin} (the pin)")
    if args.ref:
        ref = _resolve_ref(args.ref)
        if ref != pin:
            headers = _fetch_function_headers(ref)
            total += check_functions(bound, headers, f"{_REPO}@{ref}", pinned, deprecated)
            total += check_signatures(signatures, headers["llama"], f"{_REPO}@{ref}")
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default=None,
                    help="upstream tag/commit/branch, or 'latest' to resolve the "
                         "newest release. Default: check ALL pinned refs, "
                         f"{LLAMA_ABI_REFS['v1']} (pre-reorder), "
                         f"{LLAMA_ABI_REFS['v2']} (post-reorder) and "
                         f"{LLAMA_ABI_REFS['v3']} (lazy_mode inserted) and "
                         f"{LLAMA_ABI_REFS['ctx_v3']} (context_params "
                         "moe_cache_size inserted) and "
                         f"{LLAMA_ABI_REFS['ctx_v4']} (context_params "
                         "moe_cache_cpu_share inserted) and "
                         f"{LLAMA_ABI_REFS['ctx_v5']} (context_params "
                         "kv_offload_dir inserted) and "
                         f"{LLAMA_ABI_REFS['ctx_v6']} (context_params "
                         "type_act inserted) and "
                         f"{LLAMA_ABI_REFS['ctx_v7']} (context_params "
                         "moe_cache_host_size inserted), since localm binds "
                         "every layout of each params struct.")
    ap.add_argument("--header", default=None,
                    help="path to a local llama.h instead of fetching")
    ap.add_argument("--mtmd-header", action="append", default=None,
                    help="path to a local mtmd.h or mtmd-helper.h (give both); "
                         "with --header, the speech binding is checked only "
                         "when these are given")
    args = ap.parse_args()

    headers = []   # (label, header text)
    if args.header:
        headers.append((args.header,
                        Path(args.header).read_text(encoding="utf-8", errors="replace")))
    elif args.ref:
        ref = _resolve_ref(args.ref)
        headers.append((f"{_REPO}@{ref}", _fetch_header(ref)))
    else:
        for want, ref in LLAMA_ABI_REFS.items():
            headers.append((f"{_REPO}@{ref} (expect {want})", _fetch_header(ref)))

    total = 0
    seen_layouts = set()
    seen_context_layouts = set()
    additive = []
    for label, header in headers:
        layout = _header_model_params_layout(header)
        context_layout = _header_context_params_layout(header)
        seen_layouts.add(layout)
        seen_context_layouts.add(context_layout)
        print(f"\n############ Checking localm structs against {label} "
              f"[llama_model_params layout: {layout}, "
              f"llama_context_params layout: {context_layout}] ############")
        for s in _STRUCTS:
            total += _check(s, header, layout, context_layout)
        print("\n=== enum domains ===")
        for binding in _ENUM_BINDINGS:
            total += _check_enum(binding, header, additive)

    speech = []   # (label, mtmd.h + mtmd-helper.h text)
    if args.mtmd_header:
        speech.append((", ".join(args.mtmd_header), "\n".join(
            Path(h).read_text(encoding="utf-8", errors="replace")
            for h in args.mtmd_header)))
    elif args.header:
        pass
    elif args.ref:
        ref = _resolve_ref(args.ref)
        speech.append((f"{_REPO}@{ref}", _fetch_mtmd_headers(ref)))
    else:
        for want, ref in MTMD_SPEECH_REFS.items():
            speech.append((f"{_REPO}@{ref} (expect {want})", _fetch_mtmd_headers(ref)))
    seen_speech = set()
    for label, text in speech:
        total += check_speech(text, label, seen_speech)
    deprecated: list = []
    total += _check_bound_functions(args, deprecated)
    total += _check_buffer_type_layout(args)
    if (not args.header and not args.ref and not args.mtmd_header
            and seen_speech != set(MTMD_SPEECH_REFS)):
        print(f"\nFAIL: expected to check every speech generation interface, only "
              f"saw {sorted(seen_speech)} - the refs in MTMD_SPEECH_REFS no longer "
              f"cover all {len(MTMD_SPEECH_REFS)}.")
        total += 1

    # Both layout axes must have been exercised.
    if not args.header and not args.ref and seen_layouts != {"v1", "v2", "v3"}:
        print(f"\nFAIL: expected to check all three model_params layouts, only "
              f"saw {sorted(seen_layouts)} - the pinned refs in LLAMA_ABI_REFS no "
              "longer cover the model_params reorder and the lazy_mode insertion.")
        total += 1
    if (not args.header and not args.ref
            and seen_context_layouts != {"v1", "v2", "v3", "v4", "v5", "v6", "v7"}):
        print(f"\nFAIL: expected to check all seven context_params layouts, only "
              f"saw {sorted(seen_context_layouts)} - the pinned refs in "
              "LLAMA_ABI_REFS no longer cover the n_outputs_max_per_seq, "
              "moe_cache_size, moe_cache_cpu_share, kv_offload_dir, type_act and "
              "moe_cache_host_size insertions.")
        total += 1

    if additive:
        print(f"\nNEW UPSTREAM ENUM MEMBER(S) localm does not bind ({len(additive)}):")
        for item in sorted(set(additive)):
            print(f"  - {item}")
        print("  Additive on its own, so this does NOT fail the check. It turns "
              "dangerous when upstream makes the new member the DEFAULT, and a "
              "header cannot show that:\n"
              "  b10373 added LLAMA_LOAD_MODE_AUTO = -1 AND made "
              "llama_model_default_params() return it, so every build from then on "
              "was refused.\n"
              "  So on seeing this: bind the member, then re-probe a real build's "
              "llama_*_default_params() rather than reading the header alone.")

    if deprecated:
        print(f"\nDEPRECATED UPSTREAM function(s) localm binds ({len(deprecated)}):")
        for item in deprecated:
            print(f"  - {item}")
        print("  A function localm calls with no fallback fails the check above; "
              "one it probes for first is noted. Move each to its replacement "
              "before upstream removes it.")

    print()
    if total:
        print(f"ABI CHECK FAILED: {total} mismatch(es). A mid-struct reorder/insert "
              "corrupts memory, a changed enum value silently redefines what a "
              "field means, and a function that is no longer declared fails every "
              "call - update _structs.py (and _abi anchors), the speech binding in "
              "mtmd_gen.py or the function binding in _api.py to match, then "
              "re-probe a real build.")
        return 1
    print(f"ABI check passed: localm's named fields match upstream offsets "
          f"for layout(s) {sorted(seen_layouts)}, every enum member localm "
          f"binds still has its upstream value, and every function localm "
          f"binds is still declared, with the signature localm gives it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
