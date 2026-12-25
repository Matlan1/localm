# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers on the real llama.cpp library, through localm's own
binding and chain (``_api`` and ``llama._build_sampler``).

A child process loads a vocabulary-only GGUF with one token per byte and runs
every case; the expected numbers of XTC, typical, top-n-sigma and DRY are those
of llama.cpp's own tests/test-sampling.cpp. Skipped when the native runtime is
not provisioned."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tests.test_tool_format_grammar_real import _byte_vocab_gguf, _oracle_env

pytestmark = pytest.mark.real_gguf

_CHILD = r'''
import ctypes, json, math, random, sys
from localm.inference import samplers as S
from localm.inference.backends.llamacpp import _api as api, llama as L
from localm.inference.backends.llamacpp._structs import LlamaTokenData, LlamaTokenDataArray

api.llama_backend_init()
params = api.llama_model_default_params()
params.vocab_only = True
model = api.llama_model_load_from_file(sys.argv[1], params)
assert model, "vocabulary-only load failed"
vocab = api.llama_model_get_vocab(model)
N = api.llama_vocab_n_tokens(vocab)


def candidates(weights):
    data = (LlamaTokenData * len(weights))(
        *[LlamaTokenData(i, math.log(w) if w else -math.inf, w) for i, w in enumerate(weights)])
    arr = LlamaTokenDataArray(ctypes.cast(data, ctypes.POINTER(LlamaTokenData)),
                              len(weights), -1, False)
    arr._data = data
    return arr


def shares(sampler, weights):
    """{token: share} after *sampler* ran over *weights*."""
    arr = candidates(weights)
    api.llama_sampler_apply(sampler, ctypes.byref(arr))
    left = [(arr.data[i].id, arr.data[i].logit) for i in range(arr.size)]
    top = max(x for _, x in left)
    total = sum(math.exp(x - top) for _, x in left)
    return {str(i): math.exp(x - top) / total for i, x in left}


def told(sampler, tokens):
    for t in tokens:
        api.llama_sampler_accept(sampler, t)
    return sampler


def sample(chain, weights, idx):
    """llama_sampler_sample over fixed logits: apply, pick, accept."""
    arr = candidates(weights)
    api.llama_sampler_apply(chain, ctypes.byref(arr))
    token = arr.data[arr.selected].id
    api.llama_sampler_accept(chain, token)
    return token


api.llama_sampler_sample = sample


def draws(n, weights, history=(), window=4096, temperature=1.0, grammar=None, **fields):
    found = S.resolve(fields, temperature=temperature)
    chain = L._build_sampler(
        vocab, temperature=temperature, top_k=0, top_p=1.0, min_p=0.0, seed=7,
        grammar=grammar, samplers=found.values or None, history=history, window=window)
    return [L._sample_token(chain, weights, 0) for _ in range(n)]


def surprise(tokens, weights):
    return sum(-math.log2(weights[t] / sum(weights)) for t in tokens) / len(tokens)


def dry(last, multiplier, allowed, last_n, breakers=(), base=1.1):
    return told(api.llama_sampler_init_dry(vocab, multiplier, base, allowed, last_n,
                                           list(breakers), 4096), last)


out = {"families": list(api.supported_samplers())}
out["xtc"] = [shares(api.llama_sampler_init_xtc(0.99, t, 0, 0), [.4, .3, .2, .1])
              for t in (0.09, 0.19, 0.29, 0.39)]
out["typical"] = [shares(api.llama_sampler_init_typical(0.5, 1), w)
                  for w in ([.97, .01, .01, .01], [.4, .2, .2, .2])]
out["sigma"] = [shares(api.llama_sampler_init_top_n_sigma(n), [.1, .2, .3, .4])
                for n in (1.0, 0.0, 3.0)]
out["dynatemp"] = [shares(api.llama_sampler_init_temp_ext(t, d, 1.0), w) for t, d, w in (
    (1.0, 0.0, [.1, .2, .3, .4]), (1.0, 0.5, [.97, .01, .01, .01]),
    (1.0, 0.5, [.4, .3, .2, .1]))]
out["dry"] = [
    shares(dry([0, 1], 1.0, 2, 4), [.25] * 4),
    shares(dry([0, 1, 2, 0, 1], 1.0, 2, 5), [.25] * 4),
    shares(dry([0, 1, 2, 0, 1], 2.0, 2, 5), [.2] * 5),
    shares(dry([0, 1, 2, 3, 4, 0, 1], 1.0, 4, 7), [.2] * 5)]
colon, a, b, c = ord(":"), ord("a"), ord("b"), ord("c")
flat = [1.0 / N] * N
out["breaker"] = [shares(dry([a, b, colon, c, a, b], 1.0, 2, 6, br), flat)[str(colon)] * N
                  for br in ((), (":",))]

zipf = [1.0 / (i + 1) for i in range(N)]
out["surprise"] = {
    "plain": surprise(draws(600, zipf), zipf),
    "mirostat 2, tau 2": surprise(draws(600, zipf, mirostat=2, mirostat_tau=2.0), zipf),
    "mirostat 2, tau 6": surprise(draws(600, zipf, mirostat=2, mirostat_tau=6.0), zipf),
    "mirostat 1, tau 2": surprise(draws(600, zipf, mirostat=1, mirostat_tau=2.0), zipf)}
near = [0.5, 0.3] + [0.2 / (N - 2)] * (N - 2)
out["adaptive"] = [draws(300, near).count(1), draws(300, near, adaptive_target=0.3).count(1)]

first = [0.0] * N
first[c], first[a] = 0.51, 0.49
loop = [a, b, c, a, b, c, a, b]
out["greedy"] = {
    "nothing": draws(1, first, temperature=0.0),
    "told the prompt": draws(1, first, history=loop, temperature=0.0, dry_multiplier=0.8),
    "whole window": draws(1, first, history=loop, temperature=0.0, dry_multiplier=0.8,
                          dry_penalty_last_n=-1),
    "huge look-back": draws(1, first, history=loop, temperature=0.0, dry_multiplier=0.8,
                            dry_penalty_last_n=2000000000),
    "one token of window": draws(1, first, history=loop, window=1, temperature=0.0,
                                 dry_multiplier=0.8, dry_penalty_last_n=-1),
    "under a grammar": draws(1, first, history=loop, temperature=0.0, dry_multiplier=0.8,
                             grammar='root ::= [a-z]*')}
letters = 'root ::= [a-z]*'
# One word at .3, six at .1, thirty far behind: sigma leaves the first seven,
# and typical on those seven alone leaves out the likeliest and one more.
steps = [.3] + [.1] * 6 + [.0033] * 30 + [0] * (N - 37)
out["sigma and typical"] = sorted(set(draws(300, steps, top_n_sigma=1.0, typical_p=0.5)))
uneven = [1.0 / (i % 50 + 1) for i in range(N)]
out["mirostat under a grammar"] = [
    len(set(draws(80, uneven, grammar=letters, mirostat=v))) for v in (1, 2)]
# Five words of nearly the same likelihood far ahead of a long tail.
ahead = [math.exp(-0.02 * i) if i < 5 else math.exp(-12 - 0.01 * i) for i in range(N)]
out["mirostat at a low temperature"] = [
    len(set(draws(80, ahead, temperature=0.1, mirostat=v))) for v in (1, 2)]
out["grammar"] = {name: draws(60, flat, grammar=letters, **fields) for name, fields in (
    ("none", {}), ("adaptive", {"adaptive_target": 0.5}), ("mirostat", {"mirostat": 2}),
    ("xtc", {"xtc_probability": 0.5}), ("dry", {"dry_multiplier": 0.8}))}
same = [draws(40, zipf), draws(40, zipf, dry_multiplier=0.0, xtc_probability=0.0,
                               typical_p=1.0, mirostat=0, adaptive_target=-1.0)]
out["off is off"] = same


def pick(chain, rows, idx):
    """llama_sampler_sample over the logits row *idx* of *rows*."""
    data = (LlamaTokenData * N)(*[LlamaTokenData(i, x, 0.0) for i, x in enumerate(rows[idx])])
    arr = LlamaTokenDataArray(ctypes.cast(data, ctypes.POINTER(LlamaTokenData)), N, -1, False)
    api.llama_sampler_apply(chain, ctypes.byref(arr))
    token = arr.data[arr.selected].id
    api.llama_sampler_accept(chain, token)
    return token


api.llama_sampler_sample = pick
api.llama_get_logits_ith = lambda rows, idx: rows[idx]
noise = random.Random(3)
rows = [(ctypes.c_float * N)(*[noise.gauss(0, 2) for _ in range(N)]) for _ in range(3)]
untouched = [bytes(r) for r in rows]
out["penalties"] = []
for repeat, freq, present in ((1.1, 0, 0), (0.8, 0, 0), (1.0, 0.5, 0), (1.0, 0, 0.7), (1.3, 0.3, 0.2),
                              (1.7, -0.4, 1.9)):
    for temperature, bound, extra in ((0.0, None, {}), (0.8, None, {}), (0.8, letters, {}),
                                      (0.8, None, {"dry_multiplier": 0.8})):
        def build(**kw):
            return L._build_sampler(vocab, temperature=temperature, seed=7, grammar=bound,
                                    samplers=S.resolve(extra, temperature=temperature).values or None,
                                    window=4096, **kw)
        ours = build(repeat_penalty=repeat, penalty_freq=freq, penalty_present=present)
        theirs, beside = build(), None
        if bound:
            theirs, beside = theirs.chain, theirs.grammar
        own = api.llama_sampler_init_penalties(64, repeat, freq, present, n_vocab=N)
        whole = api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
        api.llama_sampler_chain_add(whole, own)
        api.llama_sampler_chain_add(whole, theirs)
        theirs = L._GrammarSampler(whole, beside) if bound else whole
        out["penalties"].append([[L._sample_token(s, rows, i % 3) for i in range(200)]
                                 for s in (ours, theirs)])
        L._free_sampler(ours)
        L._free_sampler(theirs)
out["rows untouched"] = [bytes(r) for r in rows] == untouched
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    from tests._real_gguf import require_native_runtime
    require_native_runtime()
    model = tmp_path_factory.mktemp("bytevocab") / "bytes.gguf"
    model.write_bytes(_byte_vocab_gguf())
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(model)], capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=_oracle_env(), timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


_DECODED = r"""
import json, sys
from localm.inference.backends.llamacpp import _api as api, llama as L

api.llama_backend_init()
params = api.llama_model_default_params()
params.n_gpu_layers = 0
model = api.llama_model_load_from_file(sys.argv[1], params)
vocab = api.llama_model_get_vocab(model)


def reply(temperature, ours, **penalties):
    params = api.llama_context_default_params()
    params.n_ctx = 512
    ctx = api.llama_init_from_model(model, params)
    sampler = L._build_sampler(vocab, temperature=temperature, seed=7, **(penalties if ours else {}))
    if penalties and not ours:
        whole = api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
        api.llama_sampler_chain_add(whole, api.llama_sampler_init_penalties(
            64, *penalties.values(), n_vocab=api.llama_vocab_n_tokens(vocab)))
        api.llama_sampler_chain_add(whole, sampler)
        sampler = whole
    said, tokens = [], [1, 5, 9]
    for turn in range(40):
        batch = L.LlamaCpp._create_batch(None, tokens, 3 * turn, logits_at_last_only=False)
        assert api.llama_decode(ctx, batch) == 0
        api.llama_batch_free(batch)
        tokens = [L._sample_token(sampler, ctx, row) for row in (0, 1, 2)]
        said += tokens
    L._free_sampler(sampler)
    api.llama_free(ctx)
    return said


print(json.dumps([[reply(t, ours, **p) for ours, p in (
    (True, dict(repeat_penalty=1.5, penalty_freq=0.1, penalty_present=0.3)),
    (False, dict(repeat_penalty=1.5, penalty_freq=0.1, penalty_present=0.3)), (True, {}))] for t in (0.0, 0.8)]))
"""


def test_a_decoded_reply_has_the_words_of_llama_cpps_own_penalties(tmp_path):
    """A model of a few kilobytes on the processor, three outputs per step."""
    from localm.setup_llama import tiny_model
    from tests._real_gguf import require_native_runtime
    require_native_runtime()
    proc = subprocess.run(
        [sys.executable, "-c", _DECODED, str(tiny_model.write(tmp_path / "tiny.gguf"))], capture_output=True,
        text=True, encoding="utf-8", errors="replace", env=_oracle_env(), timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert proc.returncode == 0, proc.stderr[-3000:]
    for ours, theirs, without in json.loads(proc.stdout.strip().splitlines()[-1]):
        assert ours == theirs and ours != without


def _close(got: dict, expected: list):
    """*got* ({token: share}) holds the shares *expected*, in any order."""
    assert sorted(got.values()) == pytest.approx(sorted(expected), abs=1e-4)


def test_the_runtime_localm_installs_runs_every_family(ran):
    from localm.inference.samplers import FAMILIES
    assert set(ran["families"]) == set(FAMILIES)


def test_xtc_takes_out_the_likely_words(ran):
    for got, expected in zip(ran["xtc"], (
            [1.0], [2 / 3, 1 / 3], [.5, 1 / 3, 1 / 6], [.4, .3, .2, .1]), strict=True):
        _close(got, expected)


def test_typical_keeps_words_of_ordinary_likelihood(ran):
    _close(ran["typical"][0], [1.0])
    _close(ran["typical"][1], [1 / 3] * 3)


def test_top_n_sigma_keeps_the_front_runners(ran):
    _close(ran["sigma"][0], [0.0, 0.0, 0.428571, 0.571429])
    _close(ran["sigma"][1], [.1, .2, .3, .4])
    _close(ran["sigma"][2], [.1, .2, .3, .4])


def test_dynamic_temperature_is_bolder_where_the_model_is_unsure(ran):
    plain, sure, unsure = ran["dynatemp"]
    _close(plain, [.1, .2, .3, .4])
    assert sure["0"] > 0.99
    assert unsure["0"] < 0.39 and unsure["3"] > 0.11


def test_dry_matches_llama_cpp(ran):
    short, repeat, strong, allowed = ran["dry"]
    _close(short, [.25] * 4)
    _close(repeat, [0.296923] * 3 + [0.109232])
    assert repeat["2"] == pytest.approx(0.109232, abs=1e-4)
    _close(strong, [0.241818] * 4 + [0.032727])
    _close(allowed, [.2] * 5)


def test_dry_does_not_count_across_a_breaker(ran):
    without, with_breaker = ran["breaker"]
    assert without < 0.7
    assert with_breaker == pytest.approx(1.0, abs=0.01)


def test_mirostat_holds_the_surprise_it_is_told(ran):
    got = ran["surprise"]
    assert got["mirostat 2, tau 2"] < got["plain"] - 1
    assert got["mirostat 1, tau 2"] < got["plain"] - 1
    assert got["mirostat 2, tau 6"] > got["mirostat 2, tau 2"] + 1


def test_adaptive_p_prefers_words_of_the_likelihood_it_is_told(ran):
    plain, adaptive = ran["adaptive"]
    assert adaptive > plain * 1.5


def test_dry_is_told_the_prompt_and_works_at_temperature_0(ran):
    a, c = ord("a"), ord("c")
    got = ran["greedy"]
    assert got["nothing"] == [c]
    assert got["told the prompt"] == got["whole window"] == got["huge look-back"] == [a]
    assert got["one token of window"] == [c]


def test_a_reply_bound_to_a_grammar_may_copy_from_the_prompt(ran):
    assert ran["greedy"]["under a grammar"] == [ord("c")]


def test_adaptive_p_under_a_grammar_goes_on_with_its_random_numbers(ran):
    assert len(set(ran["grammar"]["adaptive"])) >= 15


def test_every_family_keeps_to_the_grammar(ran):
    ab, end = 256, 259
    for name, tokens in ran["grammar"].items():
        assert all(ord("a") <= t <= ord("z") or t in (ab, end) for t in tokens), name
        assert len(set(tokens)) >= 10, name


def test_ruled_out_words_do_not_upset_typical_and_mirostat(ran):
    kept = ran["sigma and typical"]
    assert 0 not in kept and len(kept) == 5 and max(kept) <= 6
    one, two = ran["mirostat under a grammar"]
    assert one >= 10 and two >= 10
    assert ran["mirostat at a low temperature"] == [5, 5]


def test_the_penalties_pick_the_words_llama_cpps_own_stage_picks(ran):
    """Greedy, seeded, under a grammar and with DRY, on rows of several outputs; the row is as
    it was afterwards."""
    assert len(ran["penalties"]) == 24
    for ours, theirs in ran["penalties"]:
        assert ours == theirs and len(set(ours)) > 2
    assert ran["rows untouched"]


def test_off_values_change_nothing(ran):
    plain, off = ran["off is off"]
    assert plain == off
