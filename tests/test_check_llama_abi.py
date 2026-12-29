# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for scripts/check_llama_abi.py (the header-diff ABI verifier).

No network: the headers are embedded. Proves the verifier (a) agrees that
localm's named fields match the current upstream layout, (b) FAILS on a
mid-struct insertion, and (c) computes natural-alignment offsets correctly.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_llama_abi.py"
_spec = importlib.util.spec_from_file_location("check_llama_abi", _PATH)
abichk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(abichk)


# The structs as defined by upstream llama.cpp before the llama_model_params
# reorder - localm's V1 layout.
_GOOD_HEADER = """
struct llama_model_params {
    ggml_backend_dev_t * devices;
    const struct llama_model_tensor_buft_override * tensor_buft_overrides;
    int32_t n_gpu_layers;
    enum llama_split_mode split_mode;
    int32_t main_gpu;
    const float * tensor_split;
    llama_progress_callback progress_callback;
    void * progress_callback_user_data;
    const struct llama_model_kv_override * kv_overrides;
    bool vocab_only;
    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
};
struct llama_context_params {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;
    uint32_t n_outputs_max;
    int32_t n_threads;
    int32_t n_threads_batch;
    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;
    enum llama_attention_type attention_type;
    enum llama_flash_attn_type flash_attn_type;
    float rope_freq_base;
    float rope_freq_scale;
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    uint32_t yarn_orig_ctx;
    float defrag_thold;
    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
    enum ggml_type type_k;
    enum ggml_type type_v;
    ggml_abort_callback abort_callback;
    void * abort_callback_data;
    bool embeddings;
    bool offload_kqv;
    bool no_perf;
    bool op_offload;
    bool swa_full;
    bool kv_unified;
    struct llama_sampler_seq_config * samplers;
    size_t n_samplers;
    struct llama_context * ctx_other;
};
struct llama_batch {
    int32_t n_tokens;
    llama_token * token;
    float * embd;
    llama_pos * pos;
    int32_t * n_seq_id;
    llama_seq_id ** seq_id;
    int8_t * logits;
};
"""

# The same header after upstream's in-place reorder of llama_model_params -
# localm's V2 layout. Still 72 bytes: load_mode is inserted at offset 24 and
# replaces three booleans, so only an OFFSET check sees the change.
_GOOD_HEADER_V2 = _GOOD_HEADER.replace(
    """    enum llama_split_mode split_mode;
    int32_t main_gpu;""",
    """    enum llama_split_mode split_mode;
    enum llama_load_mode load_mode;
    int32_t main_gpu;""",
).replace(
    """    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;""",
    """    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
    bool load_mtp;""",
)

# The header after upstream inserted lazy_mode directly after load_mode
# (b10653, spelled tensor_read_lazy until b10679) - localm's V3 layout. The
# native struct grows from 72 to 80 bytes and every field from main_gpu on
# moves 4 bytes later.
_GOOD_HEADER_V3 = _GOOD_HEADER_V2.replace(
    """    enum llama_load_mode load_mode;
    int32_t main_gpu;""",
    """    enum llama_load_mode load_mode;
    enum llama_lazy_mode lazy_mode;
    int32_t main_gpu;""",
)

# The same insertion under its b10653..b10678 spelling.
_GOOD_HEADER_V3_OLD_NAME = _GOOD_HEADER_V3.replace(
    "    enum llama_lazy_mode lazy_mode;\n",
    "    enum llama_tensor_read_lazy tensor_read_lazy;\n",
)

# A mid-struct insertion that shifts every later field.
_BAD_HEADER = _GOOD_HEADER.replace(
    "    uint32_t n_ctx;\n",
    "    uint32_t n_ctx;\n    int32_t injected_evil_field;\n",
)

# _GOOD_HEADER / _GOOD_HEADER_V2 both carry a context_params WITHOUT
# n_outputs_max_per_seq (context_params v1); they vary only the model_params half.
# This is context_params AFTER upstream's insertion - localm's context_params V2
# layout. Built off _GOOD_HEADER (model_params v1); the two axes are independent.
_GOOD_HEADER_CTX_V2 = _GOOD_HEADER.replace(
    "    uint32_t n_outputs_max;\n",
    "    uint32_t n_outputs_max;\n    uint32_t n_outputs_max_per_seq;\n",
)

# context_params after upstream b11480 inserted moe_cache_size directly after
# type_v - localm's context_params V3 layout. Native size 160 -> 168.
_GOOD_HEADER_CTX_V3 = _GOOD_HEADER_CTX_V2.replace(
    "    enum ggml_type type_v;\n",
    "    enum ggml_type type_v;\n    size_t moe_cache_size;\n",
)

# context_params after upstream b12191 inserted moe_cache_cpu_share directly
# after moe_cache_size - localm's context_params V4 layout. Native size
# 168 -> 176.
_GOOD_HEADER_CTX_V4 = _GOOD_HEADER_CTX_V3.replace(
    "    size_t moe_cache_size;\n",
    "    size_t moe_cache_size;\n    float  moe_cache_cpu_share;\n",
)


# The same struct with kv_offload_dir inserted after moe_cache_cpu_share -
# localm's context_params V5 layout. Native size 176 -> 184.
_GOOD_HEADER_CTX_V5 = _GOOD_HEADER_CTX_V4.replace(
    "    float  moe_cache_cpu_share;\n",
    "    float  moe_cache_cpu_share;\n    const char * kv_offload_dir;\n",
)


# type_act after type_v (V6, native size 192), then moe_cache_host_size after
# moe_cache_cpu_share as well (V7, native size 200).
_GOOD_HEADER_CTX_V6 = _GOOD_HEADER_CTX_V5.replace(
    "    enum ggml_type type_v;\n",
    "    enum ggml_type type_v;\n    enum ggml_type type_act;\n",
)
_GOOD_HEADER_CTX_V7 = _GOOD_HEADER_CTX_V6.replace(
    "    float  moe_cache_cpu_share;\n",
    "    float  moe_cache_cpu_share;\n    size_t moe_cache_host_size;\n",
)


@pytest.mark.parametrize("header, layout, older, size, field", [
    (_GOOD_HEADER_CTX_V6, "v6", "v5", 192, "type_act                       offset 112 size 4"),
    (_GOOD_HEADER_CTX_V7, "v7", "v6", 200, "moe_cache_host_size            offset 136 size 8")])
def test_context_params_v6_and_v7_headers_match_their_own_class_only(
        capsys, header, layout, older, size, field):
    assert abichk._header_context_params_layout(header) == layout
    assert abichk._check("llama_context_params", header, "v1", layout) == 0
    out = capsys.readouterr().out
    assert f"upstream native size: {size}" in out and field in out
    assert abichk._check("llama_context_params", header, "v1", older) > 0


def test_context_params_v5_header_matches_the_v5_class_and_not_the_v4_one(capsys):
    assert abichk._header_context_params_layout(_GOOD_HEADER_CTX_V5) == "v5"
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V5, "v1", "v5") == 0
    out = capsys.readouterr().out
    assert "upstream native size: 184" in out
    assert "kv_offload_dir                 offset 128 size 8" in out
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V5, "v1", "v4") > 0
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V4, "v1", "v5") > 0


def test_embedded_headers_are_the_three_real_layouts():
    """Guards the fixtures themselves: if the V2 or V3 edit above stopped
    producing a genuinely different llama_model_params, every test below would
    silently check an earlier layout twice and still pass."""
    assert abichk._header_model_params_layout(_GOOD_HEADER) == "v1"
    assert abichk._header_model_params_layout(_GOOD_HEADER_V2) == "v2"
    assert abichk._header_model_params_layout(_GOOD_HEADER_V3) == "v3"
    assert abichk._header_model_params_layout(_GOOD_HEADER_V3_OLD_NAME) == "v3"
    assert _GOOD_HEADER_V3 != _GOOD_HEADER_V2
    assert _GOOD_HEADER_V3_OLD_NAME != _GOOD_HEADER_V3
    assert abichk._header_context_params_layout(_GOOD_HEADER) == "v1"
    assert abichk._header_context_params_layout(_GOOD_HEADER_CTX_V2) == "v2"
    assert abichk._header_context_params_layout(_GOOD_HEADER_CTX_V3) == "v3"
    assert abichk._header_context_params_layout(_GOOD_HEADER_CTX_V4) == "v4"
    assert _GOOD_HEADER_CTX_V3 != _GOOD_HEADER_CTX_V2
    assert _GOOD_HEADER_CTX_V4 != _GOOD_HEADER_CTX_V3


@pytest.mark.parametrize("struct", ["llama_model_params", "llama_context_params", "llama_batch"])
@pytest.mark.parametrize("header,layout", [
    (_GOOD_HEADER, "v1"), (_GOOD_HEADER_V2, "v2"), (_GOOD_HEADER_V3, "v3")])
def test_verifier_passes_on_matching_header(struct, header, layout):
    # All three fixtures are context_params v1; the model_params axis under
    # test varies via `layout`, independent of context.
    assert abichk._check(struct, header, layout, "v1") == 0


def test_verifier_passes_on_matching_context_params_header():
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V2, "v1", "v2") == 0


def test_v3_header_under_its_old_field_name_is_a_name_difference(capsys):
    """b10653..b10678 spell the inserted field tensor_read_lazy. The header is
    classified v3 (offsets match) and the diff reports exactly that one field
    as missing by NAME, nothing else."""
    assert abichk._check("llama_model_params", _GOOD_HEADER_V3_OLD_NAME, "v3", "v1") == 1
    out = capsys.readouterr().out
    assert "tensor_read_lazy" in out
    assert "main_gpu: upstream offset" not in out


@pytest.mark.parametrize("header,layout", [
    (_GOOD_HEADER, "v1"), (_GOOD_HEADER_V2, "v2"), (_GOOD_HEADER_V3, "v3")])
def test_verifier_fails_on_midstruct_insertion(header, layout):
    # The injected field shifts n_batch onward -> many offset mismatches.
    # model_layout is irrelevant here (_check ignores it for
    # llama_context_params), context_layout is "v1" since these fixtures are.
    bad = header.replace(
        "    uint32_t n_ctx;\n",
        "    uint32_t n_ctx;\n    int32_t injected_evil_field;\n")
    assert abichk._check("llama_context_params", bad, layout, "v1") > 0


def test_verifier_fails_when_the_wrong_model_params_layout_is_selected():
    """The upgrade's core hazard, as the offline verifier sees it: a V2 header
    checked against the V1 class (what a stale binding does) must FAIL, and vice
    versa. If either direction passed, the two-layout split would be cosmetic."""
    assert abichk._check("llama_model_params", _GOOD_HEADER_V2, "v1", "v1") > 0
    assert abichk._check("llama_model_params", _GOOD_HEADER, "v2", "v1") > 0
    # And the newer split: a V3 header against the V2 class is what the
    # binding did before lazy_mode was taught, and vice versa.
    assert abichk._check("llama_model_params", _GOOD_HEADER_V3, "v2", "v1") > 0
    assert abichk._check("llama_model_params", _GOOD_HEADER_V3, "v1", "v1") > 0
    assert abichk._check("llama_model_params", _GOOD_HEADER_V2, "v3", "v1") > 0


def test_verifier_fails_when_the_wrong_context_params_layout_is_selected():
    """Same hazard, the newer axis: a context_params v2 header checked against
    the v1 class (or vice versa) must FAIL - this is the exact check that
    would have caught the n_outputs_max_per_seq insertion before it ever
    reached a user, had the verifier been run against a current header."""
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V2, "v1", "v1") > 0
    assert abichk._check("llama_context_params", _GOOD_HEADER, "v1", "v2") > 0


def test_context_params_v3_header_matches_the_v3_class_field_for_field(capsys):
    """Every upstream field of the moe_cache_size header resolves to the same
    offset and size in LlamaContextParamsV3, including the 8-byte shift of
    everything from abort_callback on."""
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V3, "v1", "v3") == 0
    out = capsys.readouterr().out
    assert "upstream native size: 168" in out
    for line in ("moe_cache_size                 offset 112 size 8",
                 "abort_callback                 offset 120 size 8",
                 "embeddings                     offset 136 size 1",
                 "samplers                       offset 144 size 8",
                 "ctx_other                      offset 160 size 8"):
        assert line in out, line


def test_context_params_v2_and_v3_are_not_interchangeable():
    """A moe_cache_size header against the V2 class is what the binding did
    before V3 existed; it must fail, and so must the reverse."""
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V3, "v1", "v2") > 0
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V2, "v1", "v3") > 0


def test_context_params_v4_header_matches_the_v4_class_field_for_field(capsys):
    """Every upstream field of the moe_cache_cpu_share header resolves to the
    same offset and size in LlamaContextParamsV4, including the further 8-byte
    shift (the float plus its alignment pad) of everything from abort_callback
    on."""
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V4, "v1", "v4") == 0
    out = capsys.readouterr().out
    assert "upstream native size: 176" in out
    for line in ("moe_cache_size                 offset 112 size 8",
                 "moe_cache_cpu_share            offset 120 size 4",
                 "abort_callback                 offset 128 size 8",
                 "abort_callback_data            offset 136 size 8",
                 "embeddings                     offset 144 size 1",
                 "samplers                       offset 152 size 8",
                 "ctx_other                      offset 168 size 8"):
        assert line in out, line


def test_context_params_v3_and_v4_are_not_interchangeable(capsys):
    """A moe_cache_cpu_share header against the V3 class is what the binding
    did before V4 existed; it must fail, and so must the reverse."""
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V4, "v1", "v3") > 0
    out = capsys.readouterr().out
    assert "upstream field 'moe_cache_cpu_share' at offset 120 missing in localm" in out
    assert "abort_callback: upstream offset 128 != localm offset 120" in out
    assert abichk._check("llama_context_params", _GOOD_HEADER_CTX_V3, "v1", "v4") > 0
    assert "abort_callback: upstream offset 120 != localm offset 128" in (
        capsys.readouterr().out)


def test_pinned_refs_cover_every_context_params_layout():
    """The default run must reach a moe_cache_size and a moe_cache_cpu_share
    header, or the seen_context_layouts gate in main() fails every run."""
    assert "ctx_v3" in abichk.LLAMA_ABI_REFS
    assert "ctx_v4" in abichk.LLAMA_ABI_REFS
    assert "ctx_v5" in abichk.LLAMA_ABI_REFS
    assert "ctx_v6" in abichk.LLAMA_ABI_REFS
    assert "ctx_v7" in abichk.LLAMA_ABI_REFS


def test_layout_natural_alignment():
    fields = abichk._parse_fields("uint32_t a; uint64_t b; bool c;")
    layout, size = abichk._layout(fields)
    assert layout == [("a", 0, 4), ("b", 8, 8), ("c", 16, 1)]
    assert size == 24   # aligned up to the 8-byte max alignment


def test_field_sizes():
    assert abichk._field_size("int32_t ") == 4
    assert abichk._field_size("enum llama_pooling_type ") == 4
    assert abichk._field_size("size_t ") == 8
    assert abichk._field_size("void * ") == 8
    assert abichk._field_size("ggml_abort_callback ") == 8   # fn-pointer typedef
    assert abichk._field_size("bool ") == 1
    assert abichk._field_size("struct llama_context * ") == 8


# --------------------------------------------------------------------------- #
#  Enum DOMAIN checking
#
#  A layout check reads WHERE a field sits and is structurally blind to WHICH
#  VALUES are legal in it. These tests pin the detector for that class.
#
#  Everything below is driven off a SYNTHESISED header, never a real upstream tag.
# --------------------------------------------------------------------------- #

# Every llama_pooling_type member localm binds is present here, so this
# fixture's clean state produces ZERO additive notes, and the additive
# assertions below can name the injected member exactly.
_ENUM_BLOCKS = """
enum llama_load_mode {
    LLAMA_LOAD_MODE_AUTO       = -1,
    LLAMA_LOAD_MODE_NONE       = 0,
    LLAMA_LOAD_MODE_MMAP       = 1,
    LLAMA_LOAD_MODE_MLOCK      = 2,
    LLAMA_LOAD_MODE_MMAP_MLOCK = 3,
    LLAMA_LOAD_MODE_DIRECT_IO  = 4,
};
enum llama_pooling_type {
    LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
    LLAMA_POOLING_TYPE_NONE = 0,
    LLAMA_POOLING_TYPE_MEAN = 1,
    LLAMA_POOLING_TYPE_CLS  = 2,
    LLAMA_POOLING_TYPE_LAST = 3,
    LLAMA_POOLING_TYPE_RANK = 4,
};
enum llama_lazy_mode {
    LLAMA_LAZY_MODE_OFF  = 0,
    LLAMA_LAZY_MODE_AUTO = 1,
    LLAMA_LAZY_MODE_ON   = 2,
};
"""

# _GOOD_HEADER_V2 carries llama_model_params.load_mode and (via _GOOD_HEADER)
# llama_context_params.pooling_type, which are two of the gate fields; it has
# no lazy_mode, so the llama_lazy_mode binding is skipped against it.
_ENUM_HEADER = _GOOD_HEADER_V2 + _ENUM_BLOCKS

# _GOOD_HEADER_V3 adds the third gate field, llama_model_params.lazy_mode.
_ENUM_HEADER_V3 = _GOOD_HEADER_V3 + _ENUM_BLOCKS

# upstream CHANGES the value of a lazy-mode member localm binds. Corrupting.
_ENUM_LAZY_CHANGED = _ENUM_HEADER_V3.replace(
    "    LLAMA_LAZY_MODE_AUTO = 1,\n",
    "    LLAMA_LAZY_MODE_AUTO = 5,\n")

# (a) upstream ADDS a member localm does not bind. Additive.
_ENUM_ADDED = _ENUM_HEADER.replace(
    "    LLAMA_LOAD_MODE_DIRECT_IO  = 4,\n",
    "    LLAMA_LOAD_MODE_DIRECT_IO  = 4,\n    LLAMA_LOAD_MODE_TELEPORT   = 5,\n")

# (b) upstream CHANGES the value of a member localm already binds. Corrupting.
_ENUM_CHANGED = _ENUM_HEADER.replace(
    "    LLAMA_LOAD_MODE_MMAP       = 1,\n",
    "    LLAMA_LOAD_MODE_MMAP       = 7,\n")

# The header as it stood at the v2 pin b10360, which predates AUTO while localm
# binds it. This must NOT fail.
_ENUM_NO_AUTO = _ENUM_HEADER.replace(
    "    LLAMA_LOAD_MODE_AUTO       = -1,\n", "")

_LOAD_MODE = next(b for b in abichk._ENUM_BINDINGS if b.c_enum == "llama_load_mode")
_POOLING = next(b for b in abichk._ENUM_BINDINGS if b.c_enum == "llama_pooling_type")
_LAZY_MODE = next(b for b in abichk._ENUM_BINDINGS if b.c_enum == "llama_lazy_mode")


def _run_enum(binding, header):
    """(problem count, additive notes) for one binding against one header."""
    notes = []
    return abichk._check_enum(binding, header, notes), notes


def test_enum_fixture_edits_actually_took():
    """Guards the FAULT INJECTORS, not the code. str.replace silently no-ops on a
    pattern that does not match, and a fault that never fired is indistinguishable
    from a checker that correctly found nothing to report: both give a green run.
    Every test below is worthless if these strings are equal."""
    assert _ENUM_ADDED != _ENUM_HEADER
    assert _ENUM_CHANGED != _ENUM_HEADER
    assert _ENUM_NO_AUTO != _ENUM_HEADER
    assert "LLAMA_LOAD_MODE_TELEPORT" in _ENUM_ADDED
    assert "LLAMA_LOAD_MODE_MMAP       = 7" in _ENUM_CHANGED
    assert "LLAMA_LOAD_MODE_AUTO" not in _ENUM_NO_AUTO
    # The clean fixture produces no additive notes of its own.
    assert _run_enum(_LOAD_MODE, _ENUM_HEADER) == (0, [])


def test_added_member_and_changed_value_are_distinct_outcomes():
    """THE ORACLE. Collapsing these two into one outcome is the defect, not the
    fix: hard-failing on an addition trains people to widen localm's accept-sets
    to silence the gate, which destroys the misaligned-read tripwire that reads
    them; passing a changed value through lets a number quietly change meaning."""
    added_problems, added_notes = _run_enum(_LOAD_MODE, _ENUM_ADDED)
    changed_problems, changed_notes = _run_enum(_LOAD_MODE, _ENUM_CHANGED)

    # Additive: reported loudly, exit outcome unchanged.
    assert added_problems == 0
    assert added_notes == ["llama_load_mode.LLAMA_LOAD_MODE_TELEPORT = 5"]

    # Changed value for a bound name: hard fail, and NOT routed to the quiet
    # additive channel.
    assert changed_problems > 0
    assert changed_notes == []

    # The two inputs must not produce the same exit outcome.
    assert (added_problems > 0) != (changed_problems > 0)


def test_changed_value_names_both_numbers(capsys):
    """A bare "mismatch" sends the reader to the header to work out which side
    moved. The report has to carry both values to be actionable."""
    _run_enum(_LOAD_MODE, _ENUM_CHANGED)
    out = capsys.readouterr().out
    assert "LLAMA_LOAD_MODE_MMAP" in out
    assert "localm binds 1" in out and "upstream says 7" in out


def test_header_predating_a_bound_member_is_a_note_not_a_failure():
    """localm binds AUTO = -1 and the pinned ref predates that member, so the
    check reports a note rather than failing."""
    problems, notes = _run_enum(_LOAD_MODE, _ENUM_NO_AUTO)
    assert problems == 0
    assert notes == []      # not additive either: localm binds it, upstream lacks it


def test_enum_absent_with_its_field_absent_is_skipped():
    """_GOOD_HEADER is pre-reorder: no llama_model_params.load_mode and no
    llama_load_mode. That header predates the feature and is not drift."""
    assert _run_enum(_LOAD_MODE, _GOOD_HEADER) == (0, [])


def test_lazy_mode_enum_domain_is_checked_only_where_the_field_exists():
    """The V3 gate: against a V3 header the three bound members are compared
    and pass; against a V2 header (no lazy_mode field) the binding is skipped
    as predating the feature, even though the enum block is present; and a
    changed value for a bound member is the corrupting class."""
    assert _ENUM_LAZY_CHANGED != _ENUM_HEADER_V3
    assert _run_enum(_LAZY_MODE, _ENUM_HEADER_V3) == (0, [])
    assert _run_enum(_LAZY_MODE, _ENUM_HEADER) == (0, [])
    problems, notes = _run_enum(_LAZY_MODE, _ENUM_LAZY_CHANGED)
    assert problems > 0
    assert notes == []
    # The b10653..b10678 spelling has no lazy_mode field either: skipped, so
    # its differently-named enumerators are never compared against ours.
    assert _run_enum(_LAZY_MODE, _GOOD_HEADER_V3_OLD_NAME + _ENUM_BLOCKS) == (0, [])


def test_enum_absent_while_its_field_is_present_fails():
    """The discriminator a bare absence check cannot make. _GOOD_HEADER_V2 has
    "enum llama_load_mode load_mode;" in the struct but no enum definition, so
    the domain is UNVERIFIED, which must not read the same as verified."""
    problems, notes = _run_enum(_LOAD_MODE, _GOOD_HEADER_V2)
    assert problems > 0
    assert notes == []


def test_a_localm_policy_constant_is_not_reported_as_a_binding():
    """embedder._POOLING_DEFAULT is localm's own choice of MEAN, not an upstream
    enumerator. An earlier prefix-scanning version of the registry reported
    "localm binds LLAMA_POOLING_TYPE_DEFAULT", which is simply false. A verifier
    that invents a binding is worse than one with a narrower reach."""
    problems, notes = _run_enum(_POOLING, _ENUM_HEADER)
    assert problems == 0
    assert notes == []


def test_registry_names_constants_that_still_exist():
    """If someone renames a constant in localm, the registry stops comparing it
    and every remaining member still reads "ok" - a check that quietly shrank."""
    for binding in abichk._ENUM_BINDINGS:
        bound, missing, _ = abichk._localm_enum_binding(binding)
        assert missing == [], f"{binding.c_enum}: {binding.module} lost {missing}"
        assert bound, f"{binding.c_enum}: nothing bound"


def test_registry_that_forgot_a_real_member_fails():
    """The self-audit that keeps the explicit member list from going stale: a
    constant localm defines under the prefix, which upstream also defines as a
    member of this enum, is a binding the registry forgot."""
    stale = _LOAD_MODE._replace(
        members=tuple(m for m in _LOAD_MODE.members if m != "MMAP"))
    problems, _ = _run_enum(stale, _ENUM_HEADER)
    assert problems > 0


def test_registry_missing_constant_fails_rather_than_silently_shrinking():
    bogus = _LOAD_MODE._replace(members=_LOAD_MODE.members + ("NO_SUCH_MEMBER",))
    problems, _ = _run_enum(bogus, _ENUM_HEADER)
    assert problems > 0


def test_parse_enum_members_implicit_and_explicit():
    members, unreadable = abichk._parse_enum_members("A, B, C")
    assert members == {"A": 0, "B": 1, "C": 2} and not unreadable
    members, unreadable = abichk._parse_enum_members("A = 5, B, C = -1, D")
    assert members == {"A": 5, "B": 6, "C": -1, "D": 0} and not unreadable
    members, _ = abichk._parse_enum_members("A = 0x10, B")
    assert members == {"A": 16, "B": 17}
    members, _ = abichk._parse_enum_members("A = -1, B = 0, C = 1,")
    assert members == {"A": -1, "B": 0, "C": 1}     # trailing comma


def test_parse_enum_members_does_not_guess_after_an_unreadable_value():
    """A non-literal value poisons every implicit member after it. Guessing one
    would be indistinguishable from a read one and could manufacture a false ok
    on the exact comparison this file exists to make."""
    members, unreadable = abichk._parse_enum_members("A = SOME_MACRO, B, C = 9")
    assert "A" in unreadable and "B" in unreadable
    assert "A" not in members and "B" not in members
    assert members == {"C": 9}      # an explicit value after the poison still reads


def test_comments_do_not_leak_into_enum_values():
    members, unreadable = abichk._parse_enum_members(
        "A = 0, // memory map the model\n    B = 1, /* both */\n")
    assert members == {"A": 0, "B": 1} and not unreadable


# --------------------------------------------------------------------------- #
#  _resolve_ref: "latest" through check_llama_pin, not releases/latest         #
# --------------------------------------------------------------------------- #

@pytest.fixture
def pin_module():
    """scripts/check_llama_pin imported the same way _resolve_ref imports it,
    so monkeypatching an attribute on it is visible to the code under test."""
    import sys
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_llama_pin
    return check_llama_pin


def test_resolve_ref_passes_through_a_non_latest_ref():
    assert abichk._resolve_ref("b12345") == "b12345"


def test_resolve_ref_latest_takes_the_newest_upstream_tag(pin_module, monkeypatch):
    monkeypatch.setattr(pin_module, "upstream_tags", lambda: (["b99999", "b99998"], ""))
    assert abichk._resolve_ref("latest") == "b99999"


def test_resolve_ref_latest_falls_back_to_the_pin_when_nothing_is_usable(
        pin_module, monkeypatch, capsys):
    monkeypatch.setattr(pin_module, "upstream_tags", lambda: ([], "boom"))
    assert abichk._resolve_ref("latest") == pin_module.pinned_tag()
    assert abichk._resolve_ref("latest") != abichk.LLAMA_ABI_REF
    assert "boom" in capsys.readouterr().err


# libmtmd speech generation: excerpts of upstream mtmd.h and mtmd-helper.h at
# b11928 (state interface), b11941 (state_v2 interface), b12061 (state_v3
# interface) and b11757 (legacy interface).
_MTMD_SPEECH_COMMON = """
struct mtmd_gen_audio_info {
    enum mtmd_gen_audio_type type;
    int32_t sample_rate; // in Hz
    const char * model_variant;
};
MTMD_API struct mtmd_gen_audio_info mtmd_gen_audio_get_info(const mtmd_context * ctx);
MTMD_API bool mtmd_support_audio(const mtmd_context * ctx);
MTMD_API int mtmd_get_audio_sample_rate(const mtmd_context * ctx);
MTMD_API mtmd_bitmap * mtmd_bitmap_init_from_audio(size_t n_samples, const float * data);
MTMD_API void mtmd_bitmap_free (mtmd_bitmap * bitmap);
MTMD_API mtmd_helper_gen_audio * mtmd_helper_gen_audio_init(
                                    struct llama_context * lctx,
                                    struct mtmd_context * mctx);
MTMD_API void mtmd_helper_gen_audio_free(mtmd_helper_gen_audio * ctx);
MTMD_API void mtmd_helper_gen_audio_reset(mtmd_helper_gen_audio * ctx);
MTMD_API int32_t mtmd_helper_gen_audio_step_prompt(
                        mtmd_helper_gen_audio * ctx,
                        int32_t n_batch);
MTMD_API int32_t mtmd_helper_gen_audio_step_gen(
                        mtmd_helper_gen_audio * ctx,
                        llama_token sampled,
                        const float *  h_state_in,
                        const float ** h_state_out,
                        bool * out_stop);
MTMD_API int32_t mtmd_helper_gen_audio_get_output(
                        mtmd_helper_gen_audio * ctx,
                        int32_t * out_sample_rate,
                        const char ** out_data,
                        size_t * out_data_len,
                        int64_t * out_n_samples);
MTMD_API int32_t mtmd_helper_gen_audio_set_input(
                        mtmd_helper_gen_audio * ctx,
                        const struct mtmd_helper_gen_audio_inp * inp);
MTMD_API struct mtmd_gen_inp mtmd_gen_inp_default(const mtmd_context * ctx);
"""

_MTMD_STATE = _MTMD_SPEECH_COMMON + """
struct mtmd_helper_gen_audio_inp {
    bool stream; // if true, output() must be called after each step_gen()
    llama_seq_id seq_id;
    const char * prompt;
    size_t       prompt_len;
    mtmd_bitmap * speaker_ref; // optional, can be NULL
    const char * lang; // optional, can be NULL
    int32_t  top_k;
    float    top_p;
    uint32_t seed; // UINT32_MAX for random (default: random)
    enum mtmd_helper_gen_audio_outtype out_type;
};
struct mtmd_gen_inp {
    enum mtmd_gen_process_type type;
    int32_t code0;
    float * embd;
    int32_t top_k;
    float   top_p;
    float   temp;
    int32_t * codes;
    size_t    n_codes;
    const float * feats;
    size_t        n_feats;
};
struct mtmd_gen_out {
    const int32_t * codes;
    size_t          n_codes;
    const float * feats;
    size_t        n_feats;
    const float * embd;
    bool is_eos;
    const float * audio;
    size_t        n_samples;
};
struct mtmd_gen_state_params {
    uint32_t seed; // UINT32_MAX for random
};
MTMD_API struct mtmd_gen_state_params mtmd_gen_state_params_default(void);
MTMD_API mtmd_gen_state * mtmd_gen_state_init(mtmd_context * ctx, struct mtmd_gen_state_params params);
MTMD_API void             mtmd_gen_state_free(mtmd_gen_state * state);
MTMD_API void             mtmd_gen_state_reset(mtmd_gen_state * state);
MTMD_API int32_t mtmd_gen_audio_process(mtmd_context * ctx,
                                mtmd_gen_state * state,
                                const struct mtmd_gen_inp * inp,
                                struct mtmd_gen_out * out);
"""

_V2_HELPER_INPUT = """struct mtmd_helper_gen_audio_inp {
    bool stream; // if true, output() must be called after each step_gen()
    llama_seq_id seq_id;
    const char * prompt;
    size_t       prompt_len;
    int32_t n_past;
    enum mtmd_helper_gen_audio_out_mode out_mode; // n_past > 0 only (default: auto)
    mtmd_bitmap * speaker_ref; // optional, can be NULL
    const char * lang; // optional, can be NULL
    const char * voice; // optional, can be NULL, model-dependent
    int32_t  top_k;
    float    top_p;
    uint32_t seed; // UINT32_MAX for random (default: random)
    enum mtmd_helper_gen_audio_outtype out_type;
};
"""

_V2_GEN_INPUT = """struct mtmd_gen_inp {
    enum mtmd_gen_process_type type;
    int32_t code0;
    float * embd;
    int32_t top_k;
    float   top_p;
    float   temp;
    float   penalty_repeat; // repetition penalty of the sampled codes, <= 1 is off
    int32_t penalty_last_n; // frames the repetition penalty looks back on
    int32_t * codes;
    size_t    n_codes;
    const float * feats;
    size_t        n_feats;
};
"""


def _state_v2_headers() -> str:
    helper = _MTMD_STATE[_MTMD_STATE.index("struct mtmd_helper_gen_audio_inp {"):]
    helper = helper[:helper.index("};\n") + 3]
    gen = _MTMD_STATE[_MTMD_STATE.index("struct mtmd_gen_inp {"):]
    gen = gen[:gen.index("};\n") + 3]
    text = _MTMD_STATE.replace(helper, _V2_HELPER_INPUT).replace(gen, _V2_GEN_INPUT)
    assert text.count("int32_t n_past;") == 1 and text.count("penalty_last_n;") == 1
    return text + (
        "MTMD_API bool mtmd_helper_gen_audio_next_is_text(mtmd_helper_gen_audio * ctx);\n")


_MTMD_STATE_V2 = _state_v2_headers()

_V3_AUDIO_INFO = """struct mtmd_gen_audio_info {
    enum mtmd_gen_audio_type type;
    int32_t sample_rate; // in Hz
    const char * model_variant;
    int32_t n_voices; // predefined voices, see mtmd_gen_audio_voice_name()
};
"""

_V3_VOICE_LINE = "    const char * voice; // optional, can be NULL, model-dependent\n"


def _state_v3_headers() -> str:
    info = _MTMD_STATE_V2[_MTMD_STATE_V2.index("struct mtmd_gen_audio_info {"):]
    info = info[:info.index("};\n") + 3]
    assert _V3_VOICE_LINE in _MTMD_STATE_V2
    text = _MTMD_STATE_V2.replace(info, _V3_AUDIO_INFO).replace(_V3_VOICE_LINE, "")
    assert text.count("n_voices") == 1 and "voice;" not in text
    return text + (
        "MTMD_API const char * mtmd_gen_audio_voice_name(const mtmd_context * ctx, int32_t idx);\n"
        "MTMD_API mtmd_bitmap * mtmd_gen_audio_get_voice(const mtmd_context * ctx, const char * name);\n"
        "MTMD_API struct mtmd_helper_gen_audio_inp mtmd_helper_gen_audio_inp_default(void);\n")


_MTMD_STATE_V3 = _state_v3_headers()

_V4_SEED_LINE = "    uint32_t seed; // UINT32_MAX for random (default: random)\n"
_V4_TEMP_LINE = ("    float    temp; // audio frame temperature if the model supports it, "
                 "< 0 = model default, 0 = greedy\n")


def _state_v4_headers() -> str:
    """The b12219 change: temp inserted before seed in the helper input, no
    new function."""
    assert _MTMD_STATE_V3.count(_V4_SEED_LINE) == 1
    text = _MTMD_STATE_V3.replace(_V4_SEED_LINE, _V4_TEMP_LINE + _V4_SEED_LINE)
    assert text.count("float    temp;") == 1
    return text


_MTMD_STATE_V4 = _state_v4_headers()

_V5_DELIVERY_LINES = (
    "    float speed;    // speaking speed relative to a typical pace, > 0 "
    "(default: 1.0 = the model's own pace)\n"
    "    float loudness; // target loudness in LUFS, < 0 "
    "(default: 0.0 = the model's own loudness)\n")


def _state_v5_headers() -> str:
    """The b12424 change: speed and loudness after seed in the helper input,
    no new function."""
    text = _MTMD_STATE_V4.replace(_V4_SEED_LINE, _V4_SEED_LINE + _V5_DELIVERY_LINES)
    assert text.count("float speed;") == 1
    return text


_MTMD_STATE_V5 = _state_v5_headers()

_V6_SPEAKER_REF_LINE = "    mtmd_bitmap * speaker_ref; // optional, can be NULL\n"
_V6_SPEAKER_REF_TEXT_LINE = (
    "    const char * speaker_ref_text; // optional, can be NULL: transcript of "
    "speaker_ref\n")


def _state_v6_headers() -> str:
    """The b12452 change: speaker_ref_text after speaker_ref in the helper
    input, no new function."""
    assert _MTMD_STATE_V5.count(_V6_SPEAKER_REF_LINE) == 1
    text = _MTMD_STATE_V5.replace(_V6_SPEAKER_REF_LINE,
                                  _V6_SPEAKER_REF_LINE + _V6_SPEAKER_REF_TEXT_LINE)
    assert text.count("speaker_ref_text;") == 1
    return text


_MTMD_STATE_V6 = _state_v6_headers()

_V7_OUT_TYPE_LINE = "    enum mtmd_helper_gen_audio_outtype out_type;\n"
_V7_GUIDANCE_LINES = ("    float cfg_scale;\n"
                      "    int32_t flow_steps;\n")
_V7_SAMPLE_RATE_LINE = "    int32_t sample_rate; // in Hz\n"
_V7_N_CHANNELS_LINE = "    int32_t n_channels;  // 1 = mono, 2 = stereo\n"
_V7_GEN_INPUT = _V2_GEN_INPUT.replace("    size_t        n_feats;\n};\n", """\
    size_t        n_feats;
    const uint8_t * backbone_state;
    size_t          backbone_state_size;
    int32_t         backbone_n_past;
    int32_t n_steps;
};
""")


def _state_v7_headers() -> str:
    """The b12458 change: cfg_scale and flow_steps before out_type in the
    helper input, n_channels after sample_rate in mtmd_gen_audio_info, the
    backbone state fields and n_steps at the end of mtmd_gen_inp, and the new
    function mtmd_helper_gen_audio_max_frames."""
    assert _MTMD_STATE_V6.count(_V7_OUT_TYPE_LINE) == 1
    assert _MTMD_STATE_V6.count(_V7_SAMPLE_RATE_LINE) == 1
    assert _MTMD_STATE_V6.count(_V2_GEN_INPUT) == 1 and _V7_GEN_INPUT != _V2_GEN_INPUT
    text = (_MTMD_STATE_V6
            .replace(_V7_OUT_TYPE_LINE, _V7_GUIDANCE_LINES + _V7_OUT_TYPE_LINE)
            .replace(_V7_SAMPLE_RATE_LINE, _V7_SAMPLE_RATE_LINE + _V7_N_CHANNELS_LINE)
            .replace(_V2_GEN_INPUT, _V7_GEN_INPUT))
    return text + (
        "MTMD_API int32_t mtmd_helper_gen_audio_max_frames("
        "const mtmd_helper_gen_audio * ctx);\n")


_MTMD_STATE_V7 = _state_v7_headers()

_V8_GEN_INPUT = _V7_GEN_INPUT.replace(
    "    size_t        n_feats;\n    const uint8_t * backbone_state;\n",
    "    size_t        n_feats;\n    float speed;\n    const uint8_t * backbone_state;\n"
).replace("    int32_t n_steps;\n};\n", "    int32_t n_steps;\n    float cfg_scale;\n};\n")


def _state_v8_headers() -> str:
    """The b12494 and b12479 changes in the layout the b12497 headers declare:
    speed after n_feats and cfg_scale at the end of mtmd_gen_inp, and the new
    function mtmd_gen_audio_g2p."""
    assert _MTMD_STATE_V7.count(_V7_GEN_INPUT) == 1 and _V8_GEN_INPUT != _V7_GEN_INPUT
    assert "float speed;" in _V8_GEN_INPUT and "float cfg_scale;" in _V8_GEN_INPUT
    return _MTMD_STATE_V7.replace(_V7_GEN_INPUT, _V8_GEN_INPUT) + (
        "MTMD_API int32_t mtmd_gen_audio_g2p(const mtmd_context * ctx, "
        "const char * word, char * buf, size_t buf_size);\n")


_MTMD_STATE_V8 = _state_v8_headers()

_MTMD_LEGACY = _MTMD_SPEECH_COMMON + """
struct mtmd_helper_gen_audio_inp {
    llama_seq_id seq_id;
    const char * prompt;
    size_t       prompt_len;
    mtmd_bitmap * speaker_ref; // optional, can be NULL
    const char * lang; // optional, can be NULL
    int32_t  top_k;
    float    top_p;
    uint32_t seed; // UINT32_MAX for random (default: random)
    enum mtmd_helper_gen_audio_outtype out_type;
};
struct mtmd_gen_inp {
    enum mtmd_gen_process_type type;
    int32_t code0;
    float * embd;
    int32_t top_k;
    float   top_p;
    uint32_t seed; // UINT32_MAX for random
    float    temp;
    int32_t * codes;
    size_t    n_codes;
    const float * feats;
    size_t        n_feats;
    const char * state_data;
    size_t       state_size;
};
struct mtmd_gen_out {
    const int32_t * codes;
    size_t          n_codes;
    const float * feats;
    size_t        n_feats;
    const float * embd;
    bool is_eos;
    const float * audio;
    size_t        n_samples;
    const char * state_data;
    size_t       state_size;
};
MTMD_API int32_t mtmd_gen_audio_process(mtmd_context * ctx,
                                const struct mtmd_gen_inp * inp,
                                struct mtmd_gen_out * out);
"""


_SPEECH_FIXTURES = [(_MTMD_STATE, "state"),
                    (_MTMD_STATE_V2, "state_v2"),
                    (_MTMD_STATE_V3, "state_v3"),
                    (_MTMD_STATE_V4, "state_v4"),
                    (_MTMD_STATE_V5, "state_v5"),
                    (_MTMD_STATE_V6, "state_v6"),
                    (_MTMD_STATE_V7, "state_v7"),
                    (_MTMD_STATE_V8, "state_v8"),
                    (_MTMD_LEGACY, "legacy")]


@pytest.mark.parametrize("text, interface", _SPEECH_FIXTURES)
def test_speech_binding_matches_each_interface(text, interface, capsys):
    seen = set()
    assert abichk.check_speech(text, "fixture", seen) == 0
    assert seen == {interface}
    out = capsys.readouterr().out
    assert f"[interface: {interface}]" in out and "FAIL" not in out


@pytest.mark.parametrize("text, interface", _SPEECH_FIXTURES)
def test_the_headers_are_classified_by_their_interface_marker(text, interface):
    assert abichk._header_speech_interface(text) == interface


def test_the_fixtures_cover_every_speech_interface():
    assert {i for _t, i in _SPEECH_FIXTURES} == set(abichk.MTMD_SPEECH_REFS)


@pytest.mark.parametrize("bound, text, want", [
    ("state_v4", _MTMD_STATE_V5, "FAIL  size: upstream 80 != localm 72"),
    ("state_v5", _MTMD_STATE_V4, "FAIL  size: upstream 72 != localm 80"),
    ("state_v5", _MTMD_STATE_V6, "FAIL  lang: upstream offset 48 size 8 != localm offset 40"),
    ("state_v6", _MTMD_STATE_V5, "FAIL  size: upstream 80 != localm 88"),
    ("state_v6", _MTMD_STATE_V7, "FAIL  out_type: upstream offset 88 size 4 != localm offset 80"),
    ("state_v7", _MTMD_STATE_V6, "FAIL  size: upstream 88 != localm 96"),
    ("state_v7", _MTMD_STATE_V8, "FAIL  size: upstream 112 != localm 96"),
    ("state_v7", _MTMD_STATE_V8,
     "FAIL  backbone_state: upstream offset 80 size 8 != localm offset 72 size 8"),
])
def test_each_delivery_binding_fails_against_its_neighbours_headers(
        bound, text, want, monkeypatch, capsys):
    binding = abichk._localm_speech_binding(bound)
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: binding)
    assert abichk.check_speech(text, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out and want in out


def test_the_state_v7_audio_info_and_gen_input_are_checked(monkeypatch, capsys):
    v6 = abichk._localm_speech_binding("state_v6")
    v7_signatures = abichk._localm_speech_binding("state_v7")[1]
    monkeypatch.setattr(abichk, "_localm_speech_binding",
                        lambda interface: (v6[0], v7_signatures))
    assert abichk.check_speech(_MTMD_STATE_V7, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  size: upstream 32 != localm 24" in out
    assert "FAIL  size: upstream 96 != localm 72" in out


def test_the_state_v8_gen_input_is_checked(monkeypatch, capsys):
    v7 = abichk._localm_speech_binding("state_v7")
    v8_signatures = abichk._localm_speech_binding("state_v8")[1]
    monkeypatch.setattr(abichk, "_localm_speech_binding",
                        lambda interface: (v7[0], v8_signatures))
    assert abichk.check_speech(_MTMD_STATE_V8, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  size: upstream 112 != localm 96" in out


def test_an_unknown_field_in_a_state_v3_family_helper_input_fails(capsys):
    anchor = _V6_SPEAKER_REF_TEXT_LINE
    grown = _MTMD_STATE_V6.replace(anchor, anchor + "    const char * style;\n")
    assert grown != _MTMD_STATE_V6
    assert abichk._header_speech_interface(grown) == "state_v6"
    assert abichk.check_speech(grown, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out and "style" in out


def test_the_state_binding_fails_against_the_state_v2_headers(monkeypatch, capsys):
    state = abichk._localm_speech_binding("state")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: state)
    assert abichk.check_speech(_MTMD_STATE_V2, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 72 != localm 56" in out


def test_the_state_v2_binding_fails_against_the_state_headers(monkeypatch, capsys):
    v2 = abichk._localm_speech_binding("state_v2")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: v2)
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 56 != localm 72" in out


@pytest.mark.parametrize("field, line", [
    ("voice", "    const char * voice; // optional, can be NULL, model-dependent\n"),
    ("n_past", "    int32_t n_past;\n"),
    ("penalty_last_n",
     "    int32_t penalty_last_n; // frames the repetition penalty looks back on\n"),
])
def test_a_state_v2_field_removed_upstream_fails(field, line, capsys):
    assert line in _MTMD_STATE_V2
    shrunk = _MTMD_STATE_V2.replace(line, "")
    assert abichk.check_speech(shrunk, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out and field in out


def test_a_state_v2_field_moved_upstream_fails(capsys):
    repeat = "    float   penalty_repeat; // repetition penalty of the sampled codes, <= 1 is off\n"
    last_n = "    int32_t penalty_last_n; // frames the repetition penalty looks back on\n"
    assert repeat + last_n in _MTMD_STATE_V2
    swapped = _MTMD_STATE_V2.replace(repeat + last_n, last_n + repeat)
    assert abichk.check_speech(swapped, "fixture", set()) > 0
    assert "FAIL  fields differ" in capsys.readouterr().out


def test_the_state_v2_binding_fails_against_the_state_v3_headers(monkeypatch, capsys):
    v2 = abichk._localm_speech_binding("state_v2")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: v2)
    assert abichk.check_speech(_MTMD_STATE_V3, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 64 != localm 72" in out
    assert "FAIL  size: upstream 24 != localm 16" in out


def test_the_state_v3_binding_fails_against_the_state_v2_headers(monkeypatch, capsys):
    v3 = abichk._localm_speech_binding("state_v3")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: v3)
    assert abichk.check_speech(_MTMD_STATE_V2, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 72 != localm 64" in out
    assert "FAIL  size: upstream 16 != localm 24" in out


@pytest.mark.parametrize("field, line", [
    ("n_voices", "    int32_t n_voices; // predefined voices, see mtmd_gen_audio_voice_name()\n"),
    ("n_past", "    int32_t n_past;\n"),
])
def test_a_state_v3_field_removed_upstream_fails(field, line, capsys):
    assert line in _MTMD_STATE_V3
    shrunk = _MTMD_STATE_V3.replace(line, "")
    assert abichk.check_speech(shrunk, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out and field in out


def test_the_state_v3_binding_fails_against_the_state_v4_headers(monkeypatch, capsys):
    v3 = abichk._localm_speech_binding("state_v3")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: v3)
    assert abichk.check_speech(_MTMD_STATE_V4, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 72 != localm 64" in out


def test_the_state_v4_binding_fails_against_the_state_v3_headers(monkeypatch, capsys):
    v4 = abichk._localm_speech_binding("state_v4")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: v4)
    assert abichk.check_speech(_MTMD_STATE_V3, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  size: upstream 64 != localm 72" in out


def test_the_state_v4_temp_must_sit_before_the_seed(capsys):
    moved = _MTMD_STATE_V4.replace(_V4_TEMP_LINE + _V4_SEED_LINE,
                                   _V4_SEED_LINE + _V4_TEMP_LINE)
    assert moved != _MTMD_STATE_V4
    assert abichk.check_speech(moved, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out
    assert "FAIL  temp: upstream offset 60" in out


def test_a_voice_field_back_in_the_state_v3_helper_input_fails(capsys):
    anchor = "    const char * lang; // optional, can be NULL\n    int32_t  top_k;\n"
    assert anchor in _MTMD_STATE_V3
    regrown = _MTMD_STATE_V3.replace(anchor, anchor.replace(
        "    int32_t  top_k;\n", _V3_VOICE_LINE + "    int32_t  top_k;\n"))
    assert regrown != _MTMD_STATE_V3
    assert abichk.check_speech(regrown, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "FAIL  fields differ" in out and "voice" in out


def test_the_legacy_binding_fails_against_the_state_headers(monkeypatch, capsys):
    legacy = abichk._localm_speech_binding("legacy")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: legacy)
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "mtmd_gen_audio_process: upstream takes 4 argument(s)" in out
    assert "localm declares 3" in out
    assert "FAIL  fields differ" in out


def test_a_field_appended_upstream_fails(capsys):
    grown = _MTMD_STATE.replace(
        "    enum mtmd_helper_gen_audio_outtype out_type;\n",
        "    enum mtmd_helper_gen_audio_outtype out_type;\n    int32_t window;\n")
    assert grown != _MTMD_STATE
    assert abichk.check_speech(grown, "fixture", set()) > 0
    out = capsys.readouterr().out
    assert "size: upstream 64 != localm 56" in out


@pytest.mark.parametrize("text", [_MTMD_STATE, _MTMD_LEGACY])
def test_a_same_width_field_type_change_in_the_helper_input_fails(text, capsys):
    retyped = text.replace("    int32_t  top_k;\n", "    float    top_k;\n")
    assert retyped != text
    assert abichk.check_speech(retyped, "fixture", set()) == 1
    out = capsys.readouterr().out
    assert "FAIL  mtmd_helper_gen_audio_inp.top_k: upstream" in out
    assert "float-ness differs" in out


@pytest.mark.parametrize("text", [_MTMD_STATE, _MTMD_LEGACY])
def test_a_same_width_field_type_change_in_the_gen_input_fails(text, capsys):
    retyped = text.replace("    int32_t top_k;\n", "    float   top_k;\n")
    assert retyped != text
    assert abichk.check_speech(retyped, "fixture", set()) == 1
    out = capsys.readouterr().out
    assert "FAIL  mtmd_gen_inp.top_k: upstream" in out
    assert "float-ness differs" in out


def test_a_pointer_field_retargeted_upstream_fails(capsys):
    retyped = _MTMD_STATE.replace(
        "    const float * feats;\n    size_t        n_feats;\n};\nstruct mtmd_gen_out",
        "    const int32_t * feats;\n    size_t        n_feats;\n};\nstruct mtmd_gen_out")
    assert retyped != _MTMD_STATE
    assert abichk.check_speech(retyped, "fixture", set()) == 1
    assert "FAIL  mtmd_gen_inp.feats: upstream" in capsys.readouterr().out


def test_a_scalar_field_bound_as_a_pointer_fails(capsys):
    retyped = _MTMD_STATE.replace("    size_t       prompt_len;\n",
                                  "    size_t *     prompt_len;\n")
    assert retyped != _MTMD_STATE
    assert abichk.check_speech(retyped, "fixture", set()) == 1
    assert "FAIL  mtmd_helper_gen_audio_inp.prompt_len: upstream" in capsys.readouterr().out


def test_a_struct_passed_by_value_must_be_the_bound_one(monkeypatch, capsys):
    import ctypes
    structs, signatures = abichk._localm_speech_binding("state")
    signatures = dict(signatures)
    signatures["mtmd_gen_state_init"] = (ctypes.c_void_p,
                                         [ctypes.c_void_p, ctypes.c_uint32])
    monkeypatch.setattr(abichk, "_localm_speech_binding",
                        lambda interface: (structs, signatures))
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "mtmd_gen_state_init: upstream 'struct mtmd_gen_state_params params'" in (
        capsys.readouterr().out)


def test_a_removed_function_fails(capsys):
    gone = _MTMD_STATE.replace(
        "MTMD_API void             mtmd_gen_state_reset(mtmd_gen_state * state);\n", "")
    assert gone != _MTMD_STATE
    assert abichk.check_speech(gone, "fixture", set()) == 1
    assert "mtmd_gen_state_reset: not declared" in capsys.readouterr().out


def test_headers_without_a_speech_interface_fail(capsys):
    seen = set()
    assert abichk.check_speech("struct mtmd_bitmap;\n", "fixture", seen) == 1
    assert seen == set()
    assert "no speech generation interface" in capsys.readouterr().out


def test_speech_refs_cover_every_interface_localm_binds():
    from localm.inference.backends.llamacpp import mtmd_gen as G
    assert set(abichk.MTMD_SPEECH_REFS) == set(G._INTERFACE_STRUCTS)


def test_prototype_parameters():
    text = abichk._strip_comments(_MTMD_STATE)
    assert abichk._prototype(text, "mtmd_gen_state_params_default") == (
        "struct mtmd_gen_state_params", [])
    ret, params = abichk._prototype(text, "mtmd_helper_gen_audio_step_gen")
    assert ret == "int32_t" and len(params) == 5
    assert abichk._prototype(text, "mtmd_gen_nonexistent") is None


def _rebind(monkeypatch, interface, name, restype=None, argtypes=None):
    structs, signatures = abichk._localm_speech_binding(interface)
    signatures = dict(signatures)
    old_restype, old_argtypes = signatures[name]
    signatures[name] = (old_restype if restype is None else restype,
                        old_argtypes if argtypes is None else argtypes)
    monkeypatch.setattr(abichk, "_localm_speech_binding",
                        lambda i: (structs, signatures))


def test_a_pointer_to_the_other_interface_struct_fails(monkeypatch, capsys):
    import ctypes
    from localm.inference.backends.llamacpp import mtmd_gen as G
    _rebind(monkeypatch, "state", "mtmd_helper_gen_audio_set_input",
            argtypes=[ctypes.c_void_p, ctypes.POINTER(G._HelperInputLegacy)])
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "not _HelperInput" in capsys.readouterr().out


def test_a_scalar_of_the_wrong_width_fails(monkeypatch, capsys):
    import ctypes
    _rebind(monkeypatch, "state", "mtmd_helper_gen_audio_step_prompt",
            argtypes=[ctypes.c_void_p, ctypes.c_int64])
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "int32_t n_batch" in capsys.readouterr().out


def test_a_wrong_return_type_fails(monkeypatch, capsys):
    import ctypes
    _rebind(monkeypatch, "state", "mtmd_helper_gen_audio_step_prompt",
            restype=ctypes.c_void_p)
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "mtmd_helper_gen_audio_step_prompt: upstream 'int32_t'" in (
        capsys.readouterr().out)


def test_a_float_bound_as_an_int_fails(monkeypatch, capsys):
    import ctypes
    _rebind(monkeypatch, "state", "mtmd_bitmap_init_from_audio",
            argtypes=[ctypes.c_size_t, ctypes.POINTER(ctypes.c_int32)])
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "float-ness differs" in capsys.readouterr().out


def test_a_void_function_bound_with_a_result_fails(monkeypatch, capsys):
    import ctypes
    _rebind(monkeypatch, "state", "mtmd_gen_state_free", restype=ctypes.c_int)
    assert abichk.check_speech(_MTMD_STATE, "fixture", set()) == 1
    assert "not void" in capsys.readouterr().out


@pytest.fixture
def offline_main(monkeypatch):
    """main() with the llama.h half stubbed: every pinned ref passes and the
    layouts it reports cover every layout, so only the speech half decides."""
    layouts = iter(["v1", "v2", *["v3"] * 6] * 4)
    ctx_layouts = iter(["v1", "v2", "v2", "v3", "v4", "v5", "v6", "v7"] * 4)
    monkeypatch.setattr(abichk, "_fetch_header", lambda ref: "")
    monkeypatch.setattr(abichk, "_header_model_params_layout", lambda h: next(layouts))
    monkeypatch.setattr(abichk, "_header_context_params_layout",
                        lambda h: next(ctx_layouts))
    monkeypatch.setattr(abichk, "_check", lambda *a: 0)
    monkeypatch.setattr(abichk, "_check_enum", lambda *a: 0)
    monkeypatch.setattr(abichk, "_check_bound_functions", lambda *a: 0)
    monkeypatch.setattr(abichk, "_check_buffer_type_layout", lambda args: 0)
    fetched = []

    def run(argv, headers):
        def fetch(ref):
            fetched.append(ref)
            return headers[ref]
        monkeypatch.setattr(abichk, "_fetch_mtmd_headers", fetch)
        monkeypatch.setattr("sys.argv", ["check_llama_abi.py", *argv])
        return abichk.main()
    run.fetched = fetched
    return run


def test_the_default_run_checks_every_speech_interface(offline_main):
    refs = abichk.MTMD_SPEECH_REFS
    assert offline_main([], {refs[i]: text for text, i in _SPEECH_FIXTURES}) == 0
    assert sorted(offline_main.fetched) == sorted(refs.values())


def test_the_default_run_fails_when_an_interface_goes_unchecked(offline_main, capsys):
    refs = abichk.MTMD_SPEECH_REFS
    headers = {refs[i]: text for text, i in _SPEECH_FIXTURES}
    headers[refs["legacy"]] = _MTMD_STATE
    assert offline_main([], headers) == 1
    assert "expected to check every speech generation interface" in (
        capsys.readouterr().out)


def test_a_ref_run_checks_the_speech_binding_at_that_ref(offline_main, monkeypatch,
                                                         capsys):
    legacy = abichk._localm_speech_binding("legacy")
    monkeypatch.setattr(abichk, "_localm_speech_binding", lambda interface: legacy)
    assert offline_main(["--ref", "b99999"], {"b99999": _MTMD_STATE}) == 1
    assert offline_main.fetched == ["b99999"]
    assert "upstream takes 4 argument(s)" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  Bound functions                                                             #
# --------------------------------------------------------------------------- #

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Every function upstream b12347 removed from llama.h (8ca5a8008b, "llama : prune").
_REMOVED_AT_B12347 = frozenset({
    "llama_load_model_from_file", "llama_free_model", "llama_new_context_with_model",
    "llama_n_ctx_train", "llama_n_embd", "llama_n_layer", "llama_n_head", "llama_n_vocab",
    "llama_get_state_size", "llama_copy_state_data", "llama_set_state_data",
    "llama_load_session_file", "llama_save_session_file", "llama_set_warmup",
    "llama_token_get_text", "llama_token_get_score", "llama_token_get_attr",
    "llama_token_is_eog", "llama_token_is_control", "llama_token_bos", "llama_token_eos",
    "llama_token_eot", "llama_token_cls", "llama_token_sep", "llama_token_nl",
    "llama_token_pad", "llama_add_bos_token", "llama_add_eos_token",
    "llama_token_fim_pre", "llama_token_fim_suf", "llama_token_fim_mid",
    "llama_token_fim_pad", "llama_token_fim_rep", "llama_token_fim_sep",
    "llama_vocab_cls", "llama_sampler_init_grammar_lazy",
})

_LLAMA_H_FUNCTIONS = """
#define LLAMA_API __declspec(dllimport)
#define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
extern "C" {
    typedef bool (*llama_progress_callback)(float progress, void * user_data);
    struct llama_model_params {
        llama_progress_callback progress_callback;
    };
    // LLAMA_API void llama_only_in_a_comment(void);
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);
    LLAMA_API void llama_model_free(struct llama_model * model);
    #if defined(LLAMA_SHARED)
    #    define LLAMA_EXPORT LLAMA_API
    #endif
    #define LLAMA_HELPER(x) llama_from_a_macro(x)
    DEPRECATED(LLAMA_API int32_t llama_decode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_vocab_n_tokens() instead");
    LLAMA_API DEPRECATED(size_t llama_get_state_size(struct llama_context * ctx),
        "use llama_state_get_size instead");
    LLAMA_API int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab);
    LLAMA_ATTRIBUTE_FORMAT(2, 3)
    LLAMA_API void llama_formatted(int level, const char * fmt, ...);
}
"""


def _bound(**names):
    """BoundFunction map from name=required."""
    return {n: abichk.BoundFunction(n, req, (f"localm/x.py:{i}",))
            for i, (n, req) in enumerate(names.items(), 1)}


def test_declared_functions_reads_prototypes_and_deprecations():
    declared = abichk.declared_functions(_LLAMA_H_FUNCTIONS)
    assert declared == {
        "llama_model_load_from_file": False,
        "llama_model_free": False,
        "llama_decode": True,
        "llama_get_state_size": True,
        "llama_vocab_n_tokens": False,
        "llama_vocab_bos": False,
        "llama_formatted": False,
    }


def test_a_bound_function_the_headers_lack_fails(capsys):
    bound = _bound(llama_model_load_from_file=True, llama_load_model_from_file=True)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture") == 1
    out = capsys.readouterr().out
    assert "FAIL  llama_load_model_from_file is not declared" in out
    assert "llama_model_load_from_file is not declared" not in out


def test_every_function_declared_passes():
    bound = _bound(llama_model_load_from_file=True, llama_model_free=True,
                   llama_vocab_n_tokens=True)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture") == 0


def test_a_probed_function_the_headers_lack_is_a_note(capsys):
    bound = _bound(llama_model_free=True, llama_model_has_mtp=False)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture") == 0
    assert "NOTE  llama_model_has_mtp is probed for" in capsys.readouterr().out


def test_a_probed_function_the_pin_declared_and_the_ref_lost_fails(capsys):
    bound = _bound(llama_model_free=True, llama_vocab_bos=False)
    later = _LLAMA_H_FUNCTIONS.replace(
        "LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab);", "")
    assert later != _LLAMA_H_FUNCTIONS
    assert abichk.check_functions(bound, {"llama": later}, "later",
                                  {"llama": _LLAMA_H_FUNCTIONS}) == 1
    assert "FAIL  llama_vocab_bos was declared at the pin and is gone" in (
        capsys.readouterr().out)


def test_a_deprecated_function_localm_calls_unconditionally_fails(capsys):
    deprecated = []
    bound = _bound(llama_decode=True)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture",
                                  deprecated=deprecated) == 1
    assert deprecated == ["llama_decode (fixture)"]
    assert "FAIL  llama_decode is DEPRECATED upstream" in capsys.readouterr().out


def test_a_deprecated_function_localm_probes_for_is_noted_and_collected(capsys):
    deprecated = []
    bound = _bound(llama_decode=False)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture",
                                  deprecated=deprecated) == 0
    assert deprecated == ["llama_decode (fixture)"]
    assert "NOTE  llama_decode is DEPRECATED upstream" in capsys.readouterr().out


def test_a_group_without_headers_is_not_checked():
    bound = _bound(llama_model_free=True, mtmd_init_from_file=True)
    assert abichk.check_functions(bound, {"llama": _LLAMA_H_FUNCTIONS}, "fixture") == 0


def test_nothing_checked_fails(capsys):
    assert abichk.check_functions(_bound(mtmd_init_from_file=True),
                                  {"llama": _LLAMA_H_FUNCTIONS}, "fixture") == 1
    assert "no bound function was checked" in capsys.readouterr().out


def test_the_scan_finds_the_bindings_localm_makes():
    bound = abichk.bound_functions(_REPO_ROOT)
    for name in ("llama_model_load_from_file", "llama_model_free",
                 "llama_init_from_model", "llama_vocab_n_tokens",
                 "llama_vocab_bos", "llama_vocab_eos", "mtmd_init_from_file",
                 "mtmd_helper_gen_audio_init", "mtmd_support_audio",
                 "llama_model_default_params"):
        assert bound[name].required, name
    for name in ("llama_model_has_mtp", "llama_kv_cache_seq_rm", "ggml_backend_dev_count",
                 "llama_set_embeddings_nextn", "llama_decode", "llama_encode",
                 "llama_batch_ext_init", "llama_process"):
        assert not bound[name].required, name
    assert not any(site.startswith("localm/media/")
                   for f in bound.values() for site in f.sites)


def test_a_binding_is_guarded_only_by_a_probe_in_its_own_function(tmp_path):
    pkg = tmp_path / "localm"
    pkg.mkdir()
    (pkg / "binding.py").write_text(
        "def available(lib):\n"
        "    return hasattr(lib, 'llama_a') and hasattr(lib, 'llama_b')\n"
        "\n"
        "def a(lib):\n"
        "    return _bind('llama_a')\n"
        "\n"
        "def b(lib):\n"
        "    if hasattr(lib, 'llama_b'):\n"
        "        return _bind('llama_b')\n"
        "    return None\n", encoding="utf-8")
    bound = abichk.bound_functions(tmp_path)
    assert bound["llama_a"].required
    assert not bound["llama_b"].required


def test_a_name_in_a_deprecation_hint_is_not_a_declaration():
    declared = abichk.declared_functions(
        'DEPRECATED(MTMD_API int32_t mtmd_encode(void * ctx), "use mtmd_encode_chunk() instead");\n'
        "MTMD_API int32_t mtmd_encode_chunk(void * ctx);\n")
    assert declared == {"mtmd_encode": True, "mtmd_encode_chunk": False}


# Upstream b12470 marks these DEPRECATED (replacements llama_batch_ext_* and
# llama_process); localm may still bind the ones it falls back to, but only
# behind a probe, so their removal cannot fail a load.
_DEPRECATED_AT_B12470 = frozenset({
    "llama_decode", "llama_encode", "llama_batch_init", "llama_batch_get_one",
    "llama_batch_free"})


def test_localm_calls_none_of_the_b12470_deprecations_unconditionally():
    bound = abichk.bound_functions(_REPO_ROOT)
    assert sorted(n for n in _DEPRECATED_AT_B12470 & set(bound) if bound[n].required) == []


def test_a_field_named_like_a_native_function_outside_the_backend_is_not_a_binding(tmp_path):
    pkg = tmp_path / "localm" / "model_manager"
    pkg.mkdir(parents=True)
    (pkg / "gguf.py").write_text(
        "class Info:\n"
        "    ggml_type = 0\n"
        "\n"
        "def size(info):\n"
        "    return info.ggml_type\n", encoding="utf-8")
    assert "ggml_type" not in abichk.bound_functions(tmp_path)


def test_an_attribute_of_a_held_api_module_is_not_a_binding(tmp_path):
    pkg = tmp_path / "localm" / "inference" / "backends" / "llamacpp"
    pkg.mkdir(parents=True)
    (pkg / "user.py").write_text(
        "def run(self, lib):\n"
        "    self._api.llama_batch_free(None)\n"
        "    return lib.llama_raw_call()\n", encoding="utf-8")
    bound = abichk.bound_functions(tmp_path)
    assert "llama_batch_free" not in bound
    assert bound["llama_raw_call"].required


def test_every_native_name_called_through_the_api_module_is_checked_or_a_python_helper():
    import ast

    backend = ("localm", "inference", "backends", "llamacpp")
    bound = abichk.bound_functions(_REPO_ROOT)
    api_tree = ast.parse((_REPO_ROOT.joinpath(*backend) / "_api.py").read_text(encoding="utf-8"))
    helpers = {n.name for n in ast.walk(api_tree) if isinstance(n, ast.FunctionDef)}
    called = set()
    for path in (_REPO_ROOT / "localm").rglob("*.py"):
        parts = path.relative_to(_REPO_ROOT).parts
        if parts[:len(backend)] == backend or parts[:2] == ("localm", "media"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Attribute) and abichk._NATIVE_NAME.match(node.attr)
                    and ast.unparse(node.value).split(".")[-1] in abichk._PYTHON_ALIASES):
                called.add(node.attr)
    assert called, "no api.<native name> call found outside the backend package"
    assert sorted(n for n in called if n not in bound and n not in helpers) == []


def test_localm_binds_none_of_the_functions_upstream_pruned():
    bound = abichk.bound_functions(_REPO_ROOT)
    assert sorted(_REMOVED_AT_B12347 & set(bound)) == []


def test_the_real_bindings_fail_against_a_header_missing_one(capsys):
    bound = abichk.bound_functions(_REPO_ROOT)
    required = sorted(n for n, f in bound.items() if f.required and n.startswith("llama_"))
    header = "".join(f"LLAMA_API void {n}(void);\n" for n in required[1:])
    assert abichk.check_functions(bound, {"llama": header}, "fixture") == 1
    assert f"FAIL  {required[0]} is not declared" in capsys.readouterr().out


@pytest.fixture
def offline_functions(monkeypatch):
    """main() with the struct, enum and speech halves stubbed, so the bound
    function check decides; *headers* maps ref -> llama.h text."""
    layouts = iter(["v1", "v2", *["v3"] * 6] * 4)
    ctx_layouts = iter(["v1", "v2", "v2", "v3", "v4", "v5", "v6", "v7"] * 4)
    monkeypatch.setattr(abichk, "_fetch_header", lambda ref: "")
    monkeypatch.setattr(abichk, "_header_model_params_layout", lambda h: next(layouts))
    monkeypatch.setattr(abichk, "_header_context_params_layout",
                        lambda h: next(ctx_layouts))
    monkeypatch.setattr(abichk, "_check", lambda *a: 0)
    monkeypatch.setattr(abichk, "_check_enum", lambda *a: 0)
    monkeypatch.setattr(abichk, "_fetch_mtmd_headers", lambda ref: "")
    monkeypatch.setattr(abichk, "check_speech",
                        lambda text, label, seen: seen.update(abichk.MTMD_SPEECH_REFS) or 0)
    monkeypatch.setattr(abichk, "bound_functions",
                        lambda root: _bound(llama_model_free=True, llama_vocab_bos=False))
    monkeypatch.setattr(abichk, "_check_buffer_type_layout", lambda args: 0)
    fetched = []

    def run(argv, headers):
        def fetch(ref):
            fetched.append(ref)
            return {"llama": headers[ref]}
        monkeypatch.setattr(abichk, "_fetch_function_headers", fetch)
        monkeypatch.setattr("sys.argv", ["check_llama_abi.py", *argv])
        return abichk.main()
    run.fetched = fetched
    return run


def _pin():
    import sys
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    import check_llama_pin
    return check_llama_pin.pinned_tag()


def test_the_default_run_checks_functions_at_the_pin(offline_functions, capsys):
    pin = _pin()
    assert offline_functions([], {pin: _LLAMA_H_FUNCTIONS}) == 0
    assert offline_functions.fetched == [pin]
    gone = _LLAMA_H_FUNCTIONS.replace("llama_model_free", "llama_model_freed")
    assert offline_functions([], {pin: gone}) == 1
    assert "FAIL  llama_model_free is not declared" in capsys.readouterr().out


def test_a_ref_run_checks_functions_at_the_ref_against_the_pin(offline_functions,
                                                                 capsys):
    pin = _pin()
    later = _LLAMA_H_FUNCTIONS.replace(
        "LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab);", "")
    assert offline_functions(["--ref", "b99999"],
                             {pin: _LLAMA_H_FUNCTIONS, "b99999": later}) == 1
    assert offline_functions.fetched == [pin, "b99999"]
    assert "llama_vocab_bos was declared at the pin and is gone" in (
        capsys.readouterr().out)


class TestBoundFunctionsAreExportedByTheRuntime:
    """Every function localm requires is exported by the provisioned runtime
    (the pinned build in the native ABI drift job)."""

    def test_every_required_llama_function_is_exported(self):
        from tests._real_gguf import require_native_runtime
        require_native_runtime()
        from localm.inference.backends.llamacpp._loader import load_lib
        lib = load_lib()
        bound = abichk.bound_functions(_REPO_ROOT)
        missing = sorted(n for n, f in bound.items()
                         if f.required and n.startswith("llama_") and not hasattr(lib, n))
        assert missing == []

    def test_the_runtime_runs_batches_through_the_extended_batch_api(self):
        from tests._real_gguf import require_native_runtime
        require_native_runtime()
        from localm.inference.backends.llamacpp import _api
        assert _api.has_batch_ext_api()

    def test_every_required_mtmd_function_is_exported(self):
        from tests._real_gguf import require_native_runtime
        require_native_runtime()
        from localm.inference.backends.llamacpp.mtmd import _load_lib
        lib = _load_lib()
        bound = abichk.bound_functions(_REPO_ROOT)
        missing = sorted(n for n, f in bound.items()
                         if f.required and n.startswith("mtmd_") and not hasattr(lib, n))
        assert missing == []


_SIGNATURE_HEADER = """
typedef struct llama_memory_i * llama_memory_t;
typedef bool (*llama_progress_callback)(float progress, void * user_data);
typedef int32_t llama_token;
typedef uint32_t llama_state_seq_flags;
typedef struct llama_batch { int32_t n_tokens; } llama_batch;
LLAMA_API bool llama_is_eog(const struct llama_vocab * vocab, llama_token token);
LLAMA_API llama_memory_t llama_get_memory(const struct llama_context * ctx);
LLAMA_API enum llama_vocab_type llama_vocab_kind(const struct llama_vocab * vocab);
LLAMA_API void llama_set_flags(struct llama_context * ctx, llama_state_seq_flags flags);
LLAMA_API int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch);
LLAMA_API void llama_on_progress(llama_progress_callback cb);
LLAMA_API int32_t llama_bias(llama_token biases[], size_t n);
"""


def _signature_result(name, restype, *argtypes):
    return abichk.check_signatures({name: [(restype, list(argtypes), 1)]},
                                   _SIGNATURE_HEADER, "fixture")


def test_a_matching_signature_passes():
    import ctypes as c
    from localm.inference.backends.llamacpp._structs import LlamaBatch
    for name, restype, *argtypes in (
            ("llama_is_eog", c.c_bool, c.c_void_p, c.c_int32),
            ("llama_get_memory", c.c_void_p, c.c_void_p),
            ("llama_vocab_kind", c.c_int, c.c_void_p),
            ("llama_set_flags", None, c.c_void_p, c.c_uint32),
            ("llama_decode", c.c_int32, c.c_void_p, LlamaBatch),
            ("llama_on_progress", None, c.c_void_p),
            ("llama_bias", c.c_int32, c.POINTER(c.c_int32), c.c_size_t)):
        assert _signature_result(name, restype, *argtypes) == 0, name


def test_a_changed_signature_fails(capsys):
    import ctypes as c
    for name, restype, *argtypes in (
            ("llama_is_eog", c.c_bool, c.c_void_p),
            ("llama_is_eog", c.c_bool, c.c_void_p, c.c_int64),
            ("llama_is_eog", c.c_int32, c.c_void_p, c.c_int32),
            ("llama_is_eog", c.c_bool, c.c_int32, c.c_int32),
            ("llama_is_eog", c.c_bool, c.c_void_p, c.c_float),
            ("llama_get_memory", c.c_uint32, c.c_void_p),
            ("llama_set_flags", None, c.c_void_p, c.c_uint64),
            ("llama_decode", c.c_int32, c.c_void_p, c.c_void_p),
            ("llama_on_progress", None, c.c_int32),
            ("llama_bias", c.c_int32, c.c_int32, c.c_size_t)):
        assert _signature_result(name, restype, *argtypes) == 1, (name, restype, argtypes)
    assert "FAIL" in capsys.readouterr().out


def test_one_matching_binding_of_a_name_is_enough():
    import ctypes as c
    old = (c.c_bool, [c.c_void_p], 1)
    new = (c.c_bool, [c.c_void_p, c.c_int32], 2)
    assert abichk.check_signatures({"llama_is_eog": [old, new]}, _SIGNATURE_HEADER, "x") == 0
    assert abichk.check_signatures({"llama_is_eog": [old]}, _SIGNATURE_HEADER, "x") == 1


def test_a_header_that_declares_none_of_the_bindings_fails():
    import ctypes as c
    assert abichk.check_signatures(
        {"llama_gone": [(c.c_bool, [], 1)]}, _SIGNATURE_HEADER, "x") == 1


def test_the_scan_reads_the_signatures_localm_binds():
    import ctypes as c
    found = abichk.bound_signatures()
    assert len(found) > 60
    assert [(r, a) for r, a, _line in found["llama_n_ctx"]] == [(c.c_uint32, [c.c_void_p])]
    assert "llama_model_default_params" not in found, "its return type is computed"


def test_the_context_type_values_are_checked(capsys):
    binding = next(b for b in abichk._ENUM_BINDINGS if b.c_enum == "llama_context_type")
    header = ("struct llama_context_params { enum llama_context_type ctx_type; };\n"
              "enum llama_context_type { LLAMA_CONTEXT_TYPE_DEFAULT = 0, "
              "LLAMA_CONTEXT_TYPE_MTP = %d };\n")
    assert abichk._check_enum(binding, header % 1, []) == 0
    assert abichk._check_enum(binding, header % 2, []) == 1
    assert "LLAMA_CONTEXT_TYPE_MTP" in capsys.readouterr().out


_GGML_IMPL = """
    struct ggml_backend_buffer_type_i {
        const char *          (*get_name)      (ggml_backend_buffer_type_t buft);
        // allocate a buffer of this type
        ggml_backend_buffer_t (*alloc_buffer)  (ggml_backend_buffer_type_t buft, size_t size);
        ggml_backend_buffer_t (*alloc_buffer_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        size_t                (*get_alignment) (ggml_backend_buffer_type_t buft);
        size_t                (*get_max_size)  (ggml_backend_buffer_type_t buft);
        size_t                (*get_alloc_size)(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
        size_t                (*get_alloc_size_n)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
        bool                  (*is_host)       (ggml_backend_buffer_type_t buft);
    };

    struct ggml_backend_buffer_type {
        struct ggml_backend_buffer_type_i  iface;
        ggml_backend_dev_t device;
        void * context;
    };
"""


def test_the_buffer_type_layout_matches_the_upstream_structs():
    assert abichk.check_buffer_type(_GGML_IMPL, "fixture") == 0


@pytest.mark.parametrize("old, new", [
    ("(*get_max_size)  (", "(*get_max_bytes) ("),
    ("    ggml_backend_dev_t device;", "    int flags;\n    ggml_backend_dev_t device;"),
    ("        bool                  (*is_host)       (ggml_backend_buffer_type_t buft);\n",
     ""),
])
def test_a_moved_renamed_or_dropped_buffer_type_field_fails(old, new, capsys):
    changed = _GGML_IMPL.replace(old, new)
    assert changed != _GGML_IMPL
    assert abichk.check_buffer_type(changed, "fixture") == 1
    assert "FAIL struct ggml_backend_buffer_type" in capsys.readouterr().out


def test_the_buffer_type_layout_is_checked_at_the_pin_and_the_ref(monkeypatch):
    from types import SimpleNamespace
    fetched = []
    monkeypatch.setattr(abichk, "_fetch_ggml_impl_header",
                        lambda ref: fetched.append(ref) or _GGML_IMPL)
    monkeypatch.setattr(abichk, "_resolve_ref", lambda ref: ref)
    assert abichk._check_buffer_type_layout(SimpleNamespace(header=None, ref="b99999")) == 0
    assert fetched == [_pin(), "b99999"]
    fetched.clear()
    monkeypatch.setattr(abichk, "_fetch_ggml_impl_header",
                        lambda ref: fetched.append(ref) or _GGML_IMPL.replace(
                            "void * context;", "void * context; int extra;"))
    assert abichk._check_buffer_type_layout(SimpleNamespace(header=None, ref=None)) == 1
    assert fetched == [_pin()]
