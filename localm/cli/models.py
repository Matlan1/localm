# SPDX-License-Identifier: AGPL-3.0-or-later
import contextlib
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import click

from .. import config as localm_config
from ..config import (ConfigLockTimeout, HOME_DIR, MODELS_DIR, find_binary_dir,
                      registry_lock_busy, update_config)
from ..model_manager import (
    list_models, MODEL_TYPES, pull_model, relocate_model,
    plan_removal, remove_models, set_model_type, show_shortcuts, sync_models_dir,
)
from ..model_manager.registry import get_operator_model_info, operator_model_name
from ..console import show_url
from ._core import (console, main, _complete_model_name,
                    no_server_message, report_server_failure,
                    running_server, server_call)
from ..bindhost import is_own_address, self_connect_host, url_host
from ..debuglog import logger
from ..loopback_http import direct
from ..selfclient import read_activity


# ------------------------------------------------------------------ #
#  benchmark                                                           #
# ------------------------------------------------------------------ #

@main.command()
@click.argument("model", shell_complete=_complete_model_name)
@click.option("-n", "--gen-tokens", default=128, show_default=True,
              help="Tokens to generate per run.")
@click.option("--prompts", default="64,512,2048", show_default=True,
              help="Comma-separated approximate prompt sizes in tokens.")
@click.option("-c", "--ctx",        default=None, type=int)
@click.option("-g", "--gpu-layers", default=None, type=click.IntRange(0, 1000))
def benchmark(model, gen_tokens, prompts, ctx, gpu_layers):
    """Measure TTFT and generation throughput at increasing prompt lengths.

    Runs a fixed prompt padded to each requested size, streams GEN_TOKENS
    tokens, and reports time to first token, tokens per second, and total
    time. Results depend on your hardware, quantisation, and context size.
    """
    import time as _time

    from rich.markup import escape

    # A registered name or a path on disk (`localm bench <path>`).
    model = operator_model_name(model)
    info = get_operator_model_info(model)
    if info is None:
        console.print(f"[red]Model not found:[/red] {escape(model)}")
        sys.exit(1)
    model_path, _hint = info

    try:
        sizes = [int(s) for s in prompts.split(",") if s.strip()]
    except ValueError:
        console.print(f"[red]Invalid --prompts:[/red] {escape(prompts)}")
        sys.exit(1)
    if not sizes or any(n <= 0 for n in sizes):
        console.print("[red]--prompts needs one or more prompt sizes above 0, "
                      "for example 64,512,2048.[/red]")
        sys.exit(1)

    from ..inference.engine import Engine
    engine = Engine(str(model_path), n_ctx=ctx, n_gpu_layers=gpu_layers,
                    display_name=model)
    console.print(f"Loading [cyan]{escape(model)}[/cyan]…")
    engine.load()

    pad_block = (
        "The quick brown fox jumps over the lazy dog while the river keeps "
        "flowing through the quiet valley under a pale morning sky. "
    )
    question = "\n\nReply with a short story continuing the text above."

    rows = []
    try:
        for _ in engine.chat_stream(
            [{"role": "user", "content": "Hi"}], max_tokens=1,
            temperature=0.0, cache_prompt=False,
        ):
            pass
        for target in sizes:
            # Build a prompt of roughly `target` tokens using the real tokenizer
            padding = pad_block
            while engine.count_tokens(padding) < target:
                padding += pad_block
            prompt = padding + question
            prompt_tokens = engine.count_tokens(prompt)

            console.print(f"  prompt ≈ {prompt_tokens} tok … ", end="")
            start = _time.perf_counter()
            first_at = None
            pieces = []
            for piece in engine.chat_stream(
                [{"role": "user", "content": prompt}],
                max_tokens=gen_tokens, temperature=0.0, cache_prompt=False,
            ):
                if first_at is None:
                    first_at = _time.perf_counter()
                pieces.append(piece)
            elapsed = _time.perf_counter() - start
            # A streamed piece can hold several tokens or part of one: the
            # reply text is counted with the model's own tokenizer.
            reply = "".join(pieces)
            generated = engine.count_tokens(reply) if reply else 0

            ttft_ms = (first_at - start) * 1000 if first_at else float("nan")
            gen_time = elapsed - (first_at - start) if first_at else elapsed
            tps = generated / gen_time if gen_time > 0 and generated else 0.0
            console.print("done")
            rows.append((prompt_tokens, generated, ttft_ms, tps, elapsed))
    finally:
        engine.unload()

    from rich.table import Table
    table = Table(title=f"benchmark - {escape(model)}")
    table.add_column("prompt tok", justify="right")
    table.add_column("gen tok", justify="right")
    table.add_column("TTFT ms", justify="right")
    table.add_column("tok/s", justify="right")
    table.add_column("total s", justify="right")
    for prompt_tokens, generated, ttft_ms, tps, elapsed in rows:
        table.add_row(
            str(prompt_tokens), str(generated),
            f"{ttft_ms:.0f}", f"{tps:.1f}", f"{elapsed:.1f}",
        )
    console.print(table)
    console.print("[dim]TTFT is the time to the first token, including "
                  "prefill of the whole prompt (the prompt cache is off and "
                  "one warm-up run is not timed); tok/s measures pure "
                  "generation after the first token.[/dim]")


def _draft_reason(status) -> str:
    """The reason sentence for a draft-source status code; any other status
    is shown as it is."""
    status = str(status)
    if status.startswith("draft-") or status == "rewind-unsupported":
        from ..inference.backends.llamacpp._draftmodel import draft_status_message
        return draft_status_message(status)
    return status


# Prompts the MTP comparison generates from. Draft acceptance varies by the kind
# of text being written, so a single prompt would measure one workload and
# report it as the model's answer.
_MTP_PROBE_PROMPTS = (
    "Write a short paragraph about a cat exploring a garden.",
    "Write a Python function that returns the longest increasing subsequence "
    "of a list of integers. Include a docstring.",
    "Explain in a few sentences why the sky appears blue.",
)

# Sampling for the comparison. Deliberately NOT greedy: at temperature 0 the
# draft and the target both sample greedily, drafts are accepted far more often
# than in ordinary use, and the measured speedup comes out too high.
_MTP_PROBE_SAMPLING: dict[str, Any] = dict(temperature=0.8, top_p=0.95, top_k=40,
                                          repeat_penalty=1.1)
_MTP_PROBE_SEED = 20260901


def _mtp_probe_arm(model_path, display, mtp_enabled, gen_tokens, ctx,
                   gpu_layers, draft_tokens=None):
    """Load *model_path* with MTP forced on or off and return
    ``(decode rates, supports_mtp, mtp_status, gpu_placement, (drafted,
    accepted), texts)``: the draft tokens sent to verification and kept over
    every prompt, and the generated text per prompt in prompt order."""
    import time as _time

    from ..inference.engine import Engine

    engine = Engine(str(model_path), n_ctx=ctx, n_gpu_layers=gpu_layers,
                    display_name=display, mtp_enabled=mtp_enabled,
                    mtp_draft_tokens=draft_tokens)
    engine.load()
    rates = []
    texts = []
    drafted = accepted = 0
    try:
        # A discarded generation absorbs one-off native warm-up, which would
        # otherwise land entirely on whichever arm ran first.
        for _ in engine.chat_stream([{"role": "user", "content": "Say hello."}],
                                    max_tokens=8, seed=_MTP_PROBE_SEED,
                                    **_MTP_PROBE_SAMPLING):
            pass
        for prompt in _MTP_PROBE_PROMPTS:
            first_at = None
            generated = 0
            pieces = []
            for piece in engine.chat_stream(
                    [{"role": "user", "content": prompt}],
                    max_tokens=gen_tokens, seed=_MTP_PROBE_SEED,
                    **_MTP_PROBE_SAMPLING):
                if first_at is None:
                    first_at = _time.perf_counter()
                generated += 1
                pieces.append(piece)
            texts.append("".join(pieces))
            usage = engine.mtp_usage() or {}
            drafted += int(usage.get("drafted") or 0)
            accepted += int(usage.get("accepted") or 0)
            if first_at is None or generated < 2:
                continue
            decode_s = _time.perf_counter() - first_at
            if decode_s > 0:
                rates.append((generated - 1) / decode_s)
        backend = getattr(engine, "_backend", None)
        return (rates, bool(getattr(backend, "supports_mtp", False)),
                getattr(backend, "last_mtp_status", None),
                engine.gpu_placement, (drafted, accepted), texts)
    finally:
        engine.unload()


# A prompt whose answer mostly repeats text the prompt already holds, the kind
# of work (rewriting a file, quoting a passage) n-gram drafting is built for.
_SPEC_REPEAT_PROMPT = (
    "Here is a Python function:\n\n"
    "def total_price(items, tax_rate):\n"
    "    subtotal = 0\n"
    "    for item in items:\n"
    "        subtotal += item.price * item.quantity\n"
    "    tax = subtotal * tax_rate\n"
    "    return subtotal + tax\n\n"
    "Rename `subtotal` to `net_total` everywhere and output the complete "
    "function in a code block. Change nothing else.")
_SPEC_PROBE_PROMPTS = _MTP_PROBE_PROMPTS + (_SPEC_REPEAT_PROMPT,)
_SPEC_PROBE_KINDS = ("prose", "code", "explanation", "rewrite")

# The label bench output uses for each draft source.
_SPEC_LABELS = {"mtp": "MTP", "ngram": "N-gram drafting", "draft": "Draft model"}


def _spec_source_overriding(source):
    """The Drafts setting when it names a source other than
    *source* (an explicit source takes precedence over the MTP toggle), else
    None."""
    from ..inference.backends.llamacpp._drafting import SPEC_SOURCES
    value = str(localm_config.load_config().get("spec_source") or "").strip().lower()
    return value if value in SPEC_SOURCES and value != source else None


def _spec_probe_arm(model_path, display, source, gen_tokens, ctx, gpu_layers,
                    draft_tokens=None, draft_model=None):
    """Load *model_path* with draft source *source* ("off", "mtp", "ngram" or
    "draft", with *draft_model*)
    and return ``(decode rates, usable, status, gpu_placement, (drafted,
    accepted), texts, greedy_text, per_prompt)``: ``usable`` is False when the
    source cannot draft on this model (``status`` says why), ``texts`` is the
    seeded reply per prompt in prompt order, ``greedy_text`` a temperature-0
    reply to the repetition prompt, and ``per_prompt`` one ``(rate or None,
    drafted, accepted)`` per prompt in prompt order."""
    import time as _time

    from ..inference.engine import Engine

    kw = {}
    if source == "mtp" and draft_tokens is not None:
        kw["mtp_draft_tokens"] = draft_tokens
    if source in ("ngram", "draft") and draft_tokens is not None:
        kw["spec_draft_tokens"] = draft_tokens
    if source == "draft":
        kw["spec_draft_model"] = draft_model
    engine = Engine(str(model_path), n_ctx=ctx, n_gpu_layers=gpu_layers,
                    display_name=display, spec_source=source, **kw)
    engine.load()
    rates = []
    texts = []
    drafted = accepted = 0
    try:
        for _ in engine.chat_stream([{"role": "user", "content": "Say hello."}],
                                    max_tokens=8, seed=_MTP_PROBE_SEED,
                                    **_MTP_PROBE_SAMPLING):
            pass
        usage = engine.speculation_usage() or {}
        status = usage.get("reason")
        usable = source == "off" or usage.get("state") not in (None, "unavailable")
        if source == "draft" and engine.draft_model_status() == "ok-cpu":
            console.print("[yellow]The draft model runs on the CPU (the model "
                          "runs on the CPU, or the draft model does not fit in "
                          "VRAM beside it).[/yellow]")
        if source in ("draft", "ngram"):
            costs = engine.draft_step_costs()
            if costs:
                verify = ", ".join("%s: %.1f" % (n, ms)
                                   for n, ms in sorted(costs.get("verify_ms", {}).items(),
                                                       key=lambda kv: int(kv[0])))
                draft_ms = (f", draft {costs.get('draft_ms', 0):.1f}"
                            if source == "draft" else "")
                console.print(f"[dim]Measured step ms: model {costs.get('target_ms', 0):.1f}, "
                              f"checking n tokens {{{verify}}}{draft_ms}[/dim]")
        if not usable:
            return ([], False, status, engine.gpu_placement, (0, 0), [], "", [])
        per_prompt = []
        for prompt in _SPEC_PROBE_PROMPTS:
            first_at = None
            generated = 0
            pieces = []
            for piece in engine.chat_stream(
                    [{"role": "user", "content": prompt}],
                    max_tokens=gen_tokens, seed=_MTP_PROBE_SEED,
                    **_MTP_PROBE_SAMPLING):
                if first_at is None:
                    first_at = _time.perf_counter()
                generated += 1
                pieces.append(piece)
            texts.append("".join(pieces))
            usage = engine.speculation_usage() or {}
            p_drafted = int(usage.get("drafted") or 0)
            p_accepted = int(usage.get("accepted") or 0)
            drafted += p_drafted
            accepted += p_accepted
            rate = None
            if first_at is not None and generated >= 2:
                decode_s = _time.perf_counter() - first_at
                if decode_s > 0:
                    rate = (generated - 1) / decode_s
                    rates.append(rate)
            per_prompt.append((rate, p_drafted, p_accepted))
        greedy = "".join(engine.chat_stream(
            [{"role": "user", "content": _SPEC_REPEAT_PROMPT}],
            max_tokens=gen_tokens, seed=_MTP_PROBE_SEED, temperature=0.0,
            top_p=1.0, top_k=1, repeat_penalty=1.0))
        if source in ("draft", "ngram"):
            observed = (engine.draft_step_costs() or {}).get("observed_ms") or {}
            if observed:
                shown = ", ".join("%s: %.1f" % (k, ms) for k, ms in
                                  sorted(observed.items(), key=lambda kv: int(kv[0])))
                console.print(f"[dim]Step ms seen by drafts per step: {{{shown}}}[/dim]")
        return (rates, True, status, engine.gpu_placement, (drafted, accepted),
                texts, greedy, per_prompt)
    finally:
        engine.unload()


def _run_spec_bench(model, label, arm, rounds, kinds=None):
    """Run *rounds* paired off/on measurements with ``arm(enabled)`` (the
    _mtp_probe_arm result shape, optionally with a greedy text and per-prompt
    figures appended) and print the comparison and the verdict for *label*;
    with *kinds* (one name per prompt) also a table per prompt. Writes no
    config."""
    import statistics as _stats

    from rich.markup import escape

    off_rates, on_rates = [], []
    placement = None
    drafted = accepted = 0
    texts_off, texts_on = [], []
    greedy_off, greedy_on = [], []
    per_off, per_on = [], []
    for rnd in range(rounds):
        for enabled in (False, True):
            console.print(f"  round {rnd + 1}, {label} "
                          f"{'on' if enabled else 'off'} … ", end="")
            try:
                result = arm(enabled)
            except Exception as e:
                console.print()
                console.print(f"[red]Run failed:[/red] {escape(str(e))}")
                sys.exit(1)
            rates, sup, st, plc, counts, texts = result[:6]
            greedy = result[6] if len(result) > 6 else None
            per_prompt = result[7] if len(result) > 7 else []
            console.print("done")
            placement = plc or placement
            if enabled:
                drafted += counts[0]
                accepted += counts[1]
                texts_on += texts
                on_rates += rates
                if greedy is not None:
                    greedy_on.append(greedy)
                per_on.append(per_prompt)
                if not sup:
                    if label == "MTP":
                        console.print(
                            f"\n[yellow]{escape(model)} has no usable MTP draft "
                            f"head[/yellow]"
                            + (f" ({escape(str(st))})" if st else "")
                            + ".\nMTP would stay inactive for this model, so the "
                              "setting makes no difference to it.")
                    else:
                        console.print(
                            f"\n[yellow]{label} cannot run on "
                            f"{escape(model)}[/yellow]"
                            + (f" ({escape(_draft_reason(st))})" if st else "")
                            + ".\nThe setting would make no difference to it.")
                    return
            else:
                texts_off += texts
                off_rates += rates
                if greedy is not None:
                    greedy_off.append(greedy)
                per_off.append(per_prompt)

    if not off_rates or not on_rates:
        console.print("[red]Not enough generated tokens to time.[/red] "
                      "Try a larger --gen-tokens.")
        sys.exit(1)

    off_med = _stats.median(off_rates)
    on_med = _stats.median(on_rates)
    ratio = on_med / off_med if off_med > 0 else 0.0

    from rich.table import Table
    table = Table(title=f"{label} comparison - {escape(model)}")
    table.add_column(label, justify="left")
    table.add_column("decode tok/s", justify="right")
    table.add_column("spread", justify="right")
    for name, vals in (("off", off_rates), ("on", on_rates)):
        table.add_row(name, f"{_stats.median(vals):.1f}",
                      f"{min(vals):.1f} - {max(vals):.1f}")
    console.print(table)
    if kinds:
        _print_per_prompt(label, kinds, per_off, per_on)
    if drafted:
        console.print(f"Drafts accepted: {accepted} of {drafted} "
                      f"({100.0 * accepted / drafted:.0f}%).")
    else:
        console.print(f"[yellow]No draft tokens were verified in the {label} "
                      "runs.[/yellow]")
    same = sum(1 for a, b in zip(texts_off, texts_on, strict=False) if a == b)
    pairs = min(len(texts_off), len(texts_on))
    if pairs:
        if same == pairs:
            console.print(f"Output identical to {label} off: {same} of {pairs} replies.")
        else:
            console.print(
                f"[yellow]Output differs from {label} off in {pairs - same} of "
                f"{pairs} replies.[/yellow] {label} checks several tokens in one "
                "batch, whose arithmetic can round slightly differently, so "
                "where two tokens are almost equally likely the reply can take "
                "the other one. It is still the same model's reply; with more "
                "draft tokens this happens more often.")
    greedy_pairs = min(len(greedy_off), len(greedy_on))
    if greedy_pairs:
        greedy_same = sum(1 for a, b in zip(greedy_off, greedy_on, strict=False) if a == b)
        console.print(f"Greedy replies matched: {greedy_same} of {greedy_pairs}.")

    # 3% either way is inside the run-to-run spread seen on an idle machine, so
    # a smaller difference is reported as no difference rather than a winner.
    if ratio >= 1.03:
        overriding = _spec_source_overriding("mtp") if label == "MTP" else None
        if overriding:
            how = (f"Drafts is set to [cyan]{overriding}[/cyan], which "
                   "takes precedence over the MTP toggle. Set it to mtp (or \"Like the MTP switch\") "
                   "in Settings > Model > Drafts, or set "
                   "[cyan]spec_source[/cyan].")
        elif label == "MTP":
            how = ("Turn it on in Settings > Model > Multi-Token Prediction (MTP), or "
                   "set [cyan]mtp_enabled[/cyan] to true.")
        else:
            how = ("Choose it in Settings > Model > Drafts, or set "
                   "[cyan]spec_source[/cyan].")
        console.print(
            f"[green]{label} is {ratio:.2f}x faster for this model[/green] "
            f"({on_med:.1f} vs {off_med:.1f} tok/s).\n" + how)
    elif ratio <= 0.97:
        console.print(
            f"[yellow]{label} is slower for this model[/yellow] "
            f"({on_med:.1f} vs {off_med:.1f} tok/s, {ratio:.2f}x). "
            "Leave it off.")
        if placement and placement.get("degraded"):
            from localm.inference.engine import describe_gpu_placement
            console.print(
                f"[dim]This load has {describe_gpu_placement(placement)}. "
                "Speculation pays when checking two tokens costs about what "
                "checking one costs, which stops holding once weights run on "
                "the CPU. Fitting the whole model on the GPU, or a smaller "
                "quantisation, changes this answer.[/dim]")
    else:
        console.print(
            f"[dim]No meaningful difference for this model "
            f"({on_med:.1f} vs {off_med:.1f} tok/s, {ratio:.2f}x).[/dim]")
    console.print("[dim]Measured on this machine only. Another model, "
                  "quantisation, or GPU can give the opposite answer, and a "
                  "busy machine skews the result - close other heavy work "
                  "before trusting a close call.[/dim]")


def _print_per_prompt(label, kinds, per_off, per_on):
    """Print the median decode rate of each prompt with *label* off and on, the
    ratio, and the share of drafted tokens accepted, from per-round lists of
    ``(rate or None, drafted, accepted)`` per prompt."""
    import statistics as _stats

    from rich.table import Table
    table = Table(title="per prompt")
    for col in ("prompt", "off tok/s", "on tok/s", "ratio", "accepted"):
        table.add_column(col, justify="left" if col == "prompt" else "right")
    for i, kind in enumerate(kinds):
        off = [r[i][0] for r in per_off if len(r) > i and r[i][0]]
        on = [r[i][0] for r in per_on if len(r) > i and r[i][0]]
        dr = sum(r[i][1] for r in per_on if len(r) > i)
        ac = sum(r[i][2] for r in per_on if len(r) > i)
        if not off or not on:
            table.add_row(kind, "-", "-", "-", "-")
            continue
        off_m, on_m = _stats.median(off), _stats.median(on)
        table.add_row(kind, f"{off_m:.1f}", f"{on_m:.1f}", f"{on_m / off_m:.2f}x",
                      f"{100.0 * ac / dr:.0f}%" if dr else "-")
    console.print(table)
    console.print(f"[dim]{label} pays most where the reply repeats text it was "
                  "given (the rewrite prompt). Judge it by the prompt closest to "
                  "your own work.[/dim]")


@main.command()
@click.argument("model", shell_complete=_complete_model_name)
@click.option("-n", "--gen-tokens", default=160, show_default=True,
              help="Tokens to generate per prompt.")
@click.option("--rounds", default=2, show_default=True,
              type=click.IntRange(1, 5),
              help="Times to repeat the paired measurement.")
@click.option("-c", "--ctx",        default=None, type=int)
@click.option("-g", "--gpu-layers", default=None, type=click.IntRange(0, 1000))
@click.option("-d", "--draft-tokens", default=None, type=click.IntRange(1, 3),
              help="Draft tokens per MTP step for the 'on' runs "
                   "(default: the mtp_draft_tokens setting).")
def bench_mtp(model, gen_tokens, rounds, ctx, gpu_layers, draft_tokens):
    """Measure whether Multi-Token Prediction makes MODEL faster on this machine.

    Loads MODEL twice per round, once with MTP off and once with MTP on, and
    generates the same prompts through each. Reports the decode throughput of
    both, which setting won, how many drafted tokens the model accepted, and
    whether MTP changed the generated text.

    Whether speculation pays depends on the model, the quantisation, how much
    of it fits on the GPU, and the speed of this specific machine, so it is
    measured here rather than predicted. Nothing is written to your config:
    the MTP setting is left exactly as it was. Like
    ``localm bench-spec --source mtp``, but with only the first three of its four
    prompts (no rewrite prompt) and --rounds defaulting to 2 rather than 3.
    """
    from rich.markup import escape

    model = operator_model_name(model)
    info = get_operator_model_info(model)
    if info is None:
        console.print(f"[red]Model not found:[/red] {escape(model)}")
        sys.exit(1)
    model_path, _hint = info

    console.print(f"Comparing MTP on/off for [cyan]{escape(model)}[/cyan] "
                  f"({rounds} round(s), {len(_MTP_PROBE_PROMPTS)} prompts each)…")
    _run_spec_bench(
        model, "MTP",
        lambda enabled: _mtp_probe_arm(
            model_path, model, enabled, gen_tokens, ctx, gpu_layers,
            draft_tokens=draft_tokens if enabled else None),
        rounds)


@main.command("bench-spec")
@click.argument("model", shell_complete=_complete_model_name)
@click.option("-s", "--source", default="ngram", show_default=True,
              type=click.Choice(["ngram", "mtp", "draft"]),
              help="Draft source to compare against no speculation.")
@click.option("-m", "--draft-model", default=None, shell_complete=_complete_model_name,
              help="Draft model for --source draft (default: the "
                   "spec_draft_model setting).")
@click.option("-n", "--gen-tokens", default=160, show_default=True,
              help="Tokens to generate per prompt.")
@click.option("--rounds", default=3, show_default=True,
              type=click.IntRange(1, 5),
              help="Times to repeat the paired measurement.")
@click.option("-c", "--ctx",        default=None, type=int)
@click.option("-g", "--gpu-layers", default=None, type=click.IntRange(0, 1000))
@click.option("-d", "--draft-tokens", default=None, type=click.IntRange(1, 16),
              help="Draft tokens per step for the 'on' runs (MTP: 1-3, default "
                   "mtp_draft_tokens; n-gram and draft model: 1-16, default "
                   "spec_draft_tokens).")
def bench_spec(model, source, draft_model, gen_tokens, rounds, ctx, gpu_layers,
               draft_tokens):
    """Measure whether speculative drafting makes MODEL faster on this machine.

    Loads MODEL twice per round, once with no speculation and once with the
    draft SOURCE (ngram: drafts from repeats of earlier text in the prompt and
    reply; mtp: the model's own MTP head; draft: a smaller model, --draft-model),
    and generates the same prompts
    through each, one of them a rewrite that repeats its input. Reports the
    decode throughput of both, which won, how many drafted tokens were
    accepted, whether the replies differ, and whether a greedy reply matched.

    Nothing is written to your config.
    """
    from rich.markup import escape

    if source == "mtp" and draft_tokens is not None and draft_tokens > 3:
        raise click.BadParameter("MTP takes 1-3 draft tokens", param_hint="--draft-tokens")
    model = operator_model_name(model)
    info = get_operator_model_info(model)
    if info is None:
        console.print(f"[red]Model not found:[/red] {escape(model)}")
        sys.exit(1)
    model_path, _hint = info
    draft_path = None
    if source == "draft":
        from ..inference.engine import resolve_spec_draft_model
        cfg = localm_config.load_config()
        draft_path = resolve_spec_draft_model(cfg, draft_model)
        draft_name = str(draft_model if draft_model is not None
                         else cfg.get("spec_draft_model") or "").strip()
        if not draft_path and draft_name:
            console.print(f"[red]Draft model not found:[/red] {escape(draft_name)}")
            sys.exit(1)
        if not draft_path:
            console.print("[red]No draft model:[/red] pass --draft-model or set "
                          "spec_draft_model. `localm spec-drafts "
                          f"{escape(model)}` lists the ones that fit.")
            sys.exit(1)
    label = _SPEC_LABELS[source]
    console.print(f"Comparing {label} on/off for [cyan]{escape(model)}[/cyan] "
                  f"({rounds} round(s), {len(_SPEC_PROBE_PROMPTS)} prompts each)…")
    from ..model_manager.gguf import gguf_expert_counts
    n_expert, n_used = gguf_expert_counts(Path(model_path))
    if n_expert:
        console.print(f"[dim]Mixture of experts: {n_used} of {n_expert} experts "
                      "per token[/dim]")
    _run_spec_bench(
        model, label,
        lambda enabled: _spec_probe_arm(
            model_path, model, source if enabled else "off", gen_tokens, ctx,
            gpu_layers, draft_tokens=draft_tokens if enabled else None,
            draft_model=draft_path if enabled else None),
        rounds, kinds=_SPEC_PROBE_KINDS)


def _gguf_cut_short(path) -> bool:
    """True when *path* declares tensors and is shorter than where its last
    tensor's data begins. False for a file that declares none, and when the
    header cannot be parsed (no signal)."""
    import struct

    from ..model_manager.gguf import _gguf_declared_min_size, gguf_file_bytes
    try:
        with open(path, "rb") as f:
            head = f.read(16)
        if len(head) < 16 or struct.unpack("<Q", head[8:16])[0] == 0:
            return False
    except OSError:
        return False
    declared_min = _gguf_declared_min_size(path)
    return declared_min is not None and (gguf_file_bytes(path) or 0) < declared_min


@main.command("spec-drafts")
@click.argument("model", shell_complete=_complete_model_name)
def spec_drafts(model):
    """List downloaded GGUF models that can be MODEL's draft model.

    A draft model must be a causal chat model and share MODEL's vocabulary:
    the same tokenizer type, the same BOS/EOS handling, sizes at most 128
    tokens apart and the same token text. Read from each file's metadata;
    nothing is loaded. Smaller files are listed first, since a draft only pays
    when it runs much faster than MODEL.
    """
    from rich.markup import escape

    from ..inference.backends.llamacpp._draftmodel import (
        draft_role_refusal, draft_vocab_mismatch, gguf_vocab_view)
    from localm.model_manager import load_registry
    from ..model_manager.gguf import gguf_file_bytes, gguf_vocab_signature

    model = operator_model_name(model)
    info = get_operator_model_info(model)
    if info is None:
        console.print(f"[red]Model not found:[/red] {escape(model)}")
        sys.exit(1)
    target_path = Path(info[0])
    target_sig = gguf_vocab_signature(target_path)
    if target_sig is None:
        console.print(f"[red]{escape(model)} is not a GGUF with a vocabulary localm "
                      "can read.[/red]")
        sys.exit(1)
    target = gguf_vocab_view(target_sig)
    target_size = gguf_file_bytes(target_path) or 1
    fits = []
    for name, entry in sorted(load_registry().items()):
        path = Path(str(entry.get("path") or "")) if isinstance(entry, dict) else None
        if (path is None or path.suffix.lower() != ".gguf" or not path.is_file()
                or path.resolve() == target_path.resolve()
                or entry.get("model_type", "llm") != "llm"):
            continue
        if _gguf_cut_short(path):
            continue
        sig = gguf_vocab_signature(path)
        if sig is None or draft_vocab_mismatch(target, gguf_vocab_view(sig)) is not None:
            continue
        if draft_role_refusal(path) is not None:
            continue
        fits.append((gguf_file_bytes(path), name))
    if not fits:
        console.print(f"No downloaded causal chat model shares {escape(model)}'s vocabulary. "
                      "A smaller model of the same family usually does.")
        return
    from rich.table import Table
    table = Table(title=f"draft models for {escape(model)}")
    table.add_column("model")
    table.add_column("size", justify="right")
    table.add_column("of target", justify="right")
    for size, name in sorted(fits):
        table.add_row(escape(name), f"{size / 1024 ** 3:.2f} GB",
                      f"{100.0 * size / target_size:.0f}%")
    console.print(table)
    console.print("[dim]Use one with: localm config spec_source draft, and "
                  "localm config spec_draft_model <name>. Check it pays with "
                  "localm bench-spec <model> --source draft --draft-model <name>.[/dim]")


# ------------------------------------------------------------------ #
#  Model management                                                    #
# ------------------------------------------------------------------ #

@main.command()
@click.argument("model_spec", required=False)
@click.option("-n", "--name", default=None, help="Alias for the downloaded model.")
@click.option("--sha256", default=None, metavar="HASH",
              help="Expected SHA256 hex digest (direct-URL, HF single-GGUF and CivitAI pulls; "
                   "refused for full-repo snapshots). Download is deleted on mismatch.")
@click.option("--redownload", is_flag=True,
              help="Download even when an identical model is already registered or the "
                   "file is already there; it is replaced once the new one is complete "
                   "and verified. Refused while a model from another source uses that file.")
@click.option("--mmproj", default=None, metavar="FILE",
              help="Download an associated mmproj file alongside the main model.")
@click.option("--type", default="auto",
              type=click.Choice(["auto", *sorted(MODEL_TYPES)], case_sensitive=False),
              help="Model type/role.")
@click.option("--type-hint", "type_hint", is_flag=True, hidden=True,
              help="Internal: --type is a suggestion from a search result, not "
                   "the user's choice, so the registry sync may still correct it.")
@click.option("--store", default=None,
              type=click.Choice(["copy", "move"], case_sensitive=False),
              help="For a local PATH (not a HF/URL spec): bring the file/dir into "
                   "<data dir>/models before registering it, instead of registering "
                   "it in place at its original location.")
@click.option("--comfy-dest-dir", default=None, hidden=True,
              type=click.Path(file_okay=False, path_type=Path),
              help="Internal: route a single-file HF pull to this directory "
                   "instead of <data dir>/models (used by the GUI's ComfyUI "
                   "missing-model download flow).")
@click.option("--comfy-plugin", default=None, hidden=True,
              help="Internal: with --comfy-dest-dir, the media plugin whose ComfyUI "
                   "the file is for; one that ComfyUI has already is not downloaded.")
@click.option("--remote-only", "remote_only", is_flag=True, hidden=True,
              help="Internal: treat MODEL_SPEC as a remote spec even when it "
                   "names a file or folder on this machine.")
@click.option("--register/--no-register", default=True, hidden=True,
              help="Internal: whether to add the download to localm's own "
                   "model registry (off for a file routed into the models folder "
                   "of a ComfyUI of your own).")
@click.option("--list-interrupted", "list_interrupted", is_flag=True,
              help="List downloads that stopped before finishing (and partial "
                   "files no download claims), then exit.")
@click.option("--resume", "resume", is_flag=True,
              help="Continue an interrupted download with its original options. "
                   "MODEL_SPEC is then the download's id from --list-interrupted "
                   "(omit it when there is only one).")
@click.option("--delete-interrupted", "delete_id", default=None, metavar="ID",
              help="Delete the partial data of the interrupted download (or "
                   "orphan partial file) ID, then exit.")
@click.option("--dismiss-interrupted", "dismiss_id", default=None, metavar="ID",
              help="Stop offering the interrupted download ID; its files are "
                   "kept and --list-interrupted still shows it.")
@click.option("--keep-anyway", "keep_anyway", is_flag=True,
              help="If the integrity scan finds hidden data or a suspicious chat "
                   "template, keep the model as it is without asking; the finding is "
                   "acknowledged until the file changes.")
@click.option("--legacy-formats", "legacy_formats", is_flag=True,
              help="(civitai: only) also download a file in an older format, such as .ckpt. "
                   "Such a file can run code when it is loaded; it is checked before it "
                   "goes into your models.")
def pull(model_spec, name, sha256, redownload, mmproj, type, type_hint, store,
         comfy_dest_dir, comfy_plugin, register, remote_only, list_interrupted, resume, delete_id,
         dismiss_id, keep_anyway, legacy_formats):
    """Download a model from HuggingFace, CivitAI, or a URL.

    \b
    Full HF model (transformers format, for multimodal / HF-native models):
      localm pull google/gemma-3-4b-it

    \b
    A branch, tag or commit instead of the default branch (append @revision to
    the repo; the revision is recorded and shown by `localm list`):
      localm pull turboderp/Qwen3-0.6B-exl3@4.0bpw --name exl3
      localm pull owner/repo@v1.0:model-Q4_K_M.gguf

    \b
    Single GGUF file (quantized, lighter, works with GGUF backend):
      localm pull llama3.2-3b
      localm pull bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf

    \b
    CivitAI model VERSION id (checkpoints/LoRAs/VAEs for image generation;
    find one with `localm search --source civitai`). Lands in
    <data dir>/comfyui-models, or in <data dir>/models when no ComfyUI is set up.
    If your own ComfyUI would not find it there, you are asked where it goes (the
    setting comfy_downloads):
      localm pull civitai:135867
      localm pull civitai:135867:99264

    \b
    Direct URL:
      localm pull https://example.com/model.gguf

    \b
    A local path already on disk (--store brings it into <data dir>/models):
      localm pull D:\\models\\mymodel.gguf --store copy

    \b
    A download that stopped before finishing (Ctrl+C, a closed window, a
    crash, a restart) is remembered with its exact source and options:
      localm pull --list-interrupted
      localm pull --resume [ID]
      localm pull --delete-interrupted ID
      localm pull --dismiss-interrupted ID

    Models are stored in <data dir>/models/ and registered automatically.
    """
    if list_interrupted:
        _print_interrupted(include_dismissed=True)
        return
    if delete_id or dismiss_id:
        _act_on_interrupted(delete_id, dismiss_id)
        return
    if resume:
        rec = _pick_interrupted(model_spec)
        if rec is None:
            sys.exit(1)
        rc = _resume_interrupted(rec, keep_anyway)
    else:
        if not model_spec:
            raise click.UsageError("Missing argument 'MODEL_SPEC'.")
        if os.environ.get("LOCALM_PROGRESS_JSON") != "1":
            _offer_interrupted(model_spec, name)
        rc = _run_pull(model_spec, name, sha256, redownload, mmproj, type, store,
                       comfy_dest_dir, register, type_hint, remote_only=remote_only,
                       keep_anyway=keep_anyway, legacy_formats=legacy_formats,
                       comfy_plugin=comfy_plugin)
    if rc:
        sys.exit(rc)


def _run_pull(model_spec, name, sha256, redownload, mmproj, type, store,
              comfy_dest_dir, register, type_hint=False, remote_only=False,
              keep_anyway=False, legacy_formats=False, comfy_plugin=None) -> int:
    """Run one pull as ``localm pull`` does; returns its exit code (0, 1, or
    130 when Ctrl+C stopped it)."""
    from ..model_manager.pull import forget_stopped_download
    forget_stopped_download()
    try:
        ok = pull_model(model_spec, name, expected_sha256=sha256, redownload=redownload,
                        mmproj_spec=mmproj, model_type=type, store=store,
                        dest_dir=comfy_dest_dir, register=register,
                        type_is_hint=type_hint, allow_local=not remote_only,
                        keep_anyway=keep_anyway,
                        **({"legacy_formats": True} if legacy_formats else {}),
                        **({"comfy_plugin": comfy_plugin} if comfy_plugin else {}))
    except KeyboardInterrupt:
        click.echo("\n" + _stopped_pull_message(), err=True)
        return 130
    return 0 if ok else 1


def _interrupted_line(r: dict) -> str:
    """One escaped console line describing the interrupted download view *r*."""
    from rich.markup import escape

    from ..model_manager._transfer import format_size
    have = format_size(r["bytes_on_disk"])
    of = f" of {format_size(r['expected_size'])}" if r.get("expected_size") else ""
    name = f" as {escape(str(r['name']))}" if r.get("name") else ""
    hidden = " [dim](dismissed)[/dim]" if r.get("dismissed") else ""
    return (f"[cyan]{r['id'][:8]}[/cyan]  [bold]{escape(str(r['spec']))}[/bold]{name}"
            f"  {have}{of} on disk{hidden}")


def _print_interrupted(include_dismissed: bool) -> None:
    """Print the interrupted downloads and orphan partial files."""
    from rich.markup import escape

    from ..model_manager import pending_pulls
    from ..model_manager._transfer import format_size
    recs = pending_pulls.list_interrupted(include_dismissed=include_dismissed)
    orphans = pending_pulls.list_orphans()
    if not recs and not orphans:
        console.print("No interrupted downloads.")
        return
    for r in recs:
        console.print(_interrupted_line(r))
        for u in r["urls"]:
            console.print(f"          [dim]{escape(u)}[/dim]")
        for line in r.get("held") or []:
            console.print(f"          [yellow]the check kept it out: {escape(line)}[/yellow]")
        if r.get("invalid"):
            console.print("          [yellow]it names a place that is not a download folder "
                          "of localm; nothing there is touched[/yellow]")
        if not r["resumable"]:
            console.print("          [yellow]cannot be resumed; delete or dismiss it[/yellow]")
    if recs:
        console.print("[dim]localm pull --resume <id> | --delete-interrupted <id> | "
                      "--dismiss-interrupted <id>[/dim]")
    if orphans:
        console.print("Partial files no download claims:")
        for o in orphans:
            console.print(f"[cyan]{o['id']}[/cyan]  {escape(o['file'])}  "
                          f"{format_size(o['size'])}")
        console.print("[dim]localm pull --delete-interrupted <id>[/dim]")


def _find_interrupted(key: str, include_dismissed: bool = True) -> Optional[dict]:
    """The interrupted download whose id is or starts with *key* (at least 4
    characters), or None with the reason printed."""
    from rich.markup import escape

    from ..model_manager import pending_pulls
    recs = pending_pulls.list_interrupted(include_dismissed=include_dismissed)
    hits = [r for r in recs if len(key) >= 4 and r["id"].startswith(key.lower())]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        console.print(f"[red]No interrupted download with id {escape(key)}.[/red] "
                      "See localm pull --list-interrupted.")
    else:
        console.print(f"[red]{escape(key)} matches {len(hits)} downloads;[/red] "
                      "give more of the id.")
    return None


def _pick_interrupted(key: Optional[str]) -> Optional[dict]:
    """The download --resume names: by id, the only one, or one the user
    picks at a terminal."""
    from ..model_manager import pending_pulls
    from ..model_manager.registry import can_prompt
    if key:
        return _find_interrupted(key)
    recs = pending_pulls.list_interrupted()
    if not recs:
        console.print("No interrupted downloads to resume.")
        return None
    if len(recs) == 1:
        return recs[0]
    for i, r in enumerate(recs, 1):
        console.print(f"{i}. " + _interrupted_line(r))
    if not can_prompt():
        console.print("[red]Several interrupted downloads;[/red] name one: "
                      "localm pull --resume <id>")
        return None
    n = click.prompt("Resume which", type=click.IntRange(1, len(recs)))
    return recs[n - 1]


def _resume_interrupted(r: dict, keep_anyway: bool = False) -> int:
    """Check the source of the interrupted download view *r* and run it
    again with its options; returns the exit code. *keep_anyway* as in ``localm pull``."""
    from rich.markup import escape

    from localm.netpolicy import NetworkPolicyError

    from ..model_manager import pending_pulls
    try:
        rec = pending_pulls.get_interrupted(r["id"])
    except pending_pulls.UnknownPull:
        console.print("[red]That download is no longer recorded.[/red]")
        return 1
    except Exception as e:
        console.print(f"[red]Cannot resume:[/red] {escape(str(e))}")
        return 1
    if not pending_pulls.resumable(rec):
        console.print("[red]This download cannot be resumed;[/red] delete or "
                      "dismiss it, or pull it again.")
        return 1
    from localm.netpolicy import downloads_allowed_when_off, network_mode
    if network_mode() == "off" and not downloads_allowed_when_off():
        from localm.config import net_off_download_refusal
        from localm.console import markup_safe
        console.print("[red]" + markup_safe(net_off_download_refusal(
            "the download was not resumed")) + "[/red]")
        return 1
    try:
        check = pending_pulls.check_upstream(rec)
    except NetworkPolicyError as e:
        console.print(f"[red]Network policy refused the check:[/red] {escape(str(e))}")
        return 1
    if check["changed"]:
        console.print(f"[red]Cannot resume {escape(str(rec['request']['spec']))}:[/red] "
                      f"{escape(check['detail'])}. Delete its saved data with "
                      f"localm pull --delete-interrupted {rec['id'][:8]} and pull "
                      "the model again to download the current version.")
        return 1
    if check.get("refused"):
        console.print(f"[red]Cannot resume {escape(str(rec['request']['spec']))}:[/red] "
                      f"network policy refuses Hugging Face ({escape(check['detail'])}). "
                      "Nothing was downloaded.")
        return 1
    if check["changed"] is None:
        console.print(f"[yellow]Note:[/yellow] {escape(check['detail'])}; the "
                      "download checks each file again before continuing.")
    req = rec["request"]
    console.print(f"Resuming [bold]{escape(str(req['spec']))}[/bold]")
    return _run_pull(req["spec"], req.get("name"), req.get("sha256"),
                     bool(req.get("redownload")), req.get("mmproj"),
                     req.get("type") or "auto", None,
                     Path(req["dest_dir"]) if req.get("dest_dir") else None,
                     req.get("register") is not False, bool(req.get("type_is_hint")),
                     keep_anyway=keep_anyway, legacy_formats=bool(req.get("legacy_formats")),
                     comfy_plugin=req.get("comfy_plugin"))


def _delete_one(key: str) -> bool:
    """Delete the interrupted download (or orphan partial file) *key*,
    printing the outcome; False when nothing was deleted."""
    from rich.markup import escape

    from ..model_manager import pending_pulls
    from ..model_manager._transfer import format_size
    from ..model_manager.pull import PullInFlight
    try:
        if key.startswith("orphan-"):
            freed = pending_pulls.delete_orphan(key)
            what = "the partial file"
        else:
            r = _find_interrupted(key)
            if r is None:
                return False
            freed = pending_pulls.delete_interrupted(r["id"])
            what = escape(str(r["spec"]))
    except pending_pulls.UnknownPull:
        console.print(f"[red]Nothing to delete for {escape(key)}.[/red]")
        return False
    except (PullInFlight, pending_pulls.DownloadComplete) as e:
        console.print(f"[red]Not deleted:[/red] {escape(str(e))}")
        return False
    except OSError as e:
        console.print(f"[red]Not fully deleted:[/red] {escape(str(e))}")
        return False
    console.print(f"Deleted the partial data of {what} ({format_size(freed)} freed).")
    return True


def _dismiss_one(key: str) -> bool:
    """Dismiss the interrupted download *key*; False when it was not."""
    from rich.markup import escape

    from ..model_manager import pending_pulls
    from ..model_manager.pull import PullInFlight
    r = _find_interrupted(key)
    if r is None:
        return False
    try:
        pending_pulls.set_dismissed(r["id"], True)
    except (pending_pulls.UnknownPull, PullInFlight, OSError) as e:
        console.print(f"[red]Not dismissed:[/red] {escape(str(e))}")
        return False
    console.print(f"Dismissed {escape(str(r['spec']))}; its files are kept.")
    return True


def _act_on_interrupted(delete_id: Optional[str], dismiss_id: Optional[str]) -> None:
    """Handle --delete-interrupted / --dismiss-interrupted; exits 1 when one
    of them did nothing."""
    ok = True
    if dismiss_id:
        ok = _dismiss_one(dismiss_id) and ok
    if delete_id:
        ok = _delete_one(delete_id) and ok
    if not ok:
        sys.exit(1)


def _offer_interrupted(model_spec: str, name: Optional[str]) -> None:
    """At a terminal, offer each interrupted download other than *model_spec*
    for resuming, deleting or dismissing; elsewhere print one line. Exits 130
    when Ctrl+C stops a prompt or a resumed download."""
    from ..model_manager import pending_pulls
    from ..model_manager._transfer import format_size
    from ..model_manager.registry import can_prompt
    try:
        recs = [r for r in pending_pulls.list_interrupted()
                if not (r["spec"] == model_spec and (r["name"] or None) == (name or None))]
    except Exception as e:
        logger.warning("could not read the interrupted downloads: %s", e)
        return
    if not recs:
        return
    if not can_prompt():
        console.print(f"[dim]{len(recs)} interrupted download(s): "
                      "localm pull --list-interrupted[/dim]")
        return
    for r in recs:
        console.print("Interrupted download: " + _interrupted_line(r))
        choices = ["r", "d", "h", "s"] if r["resumable"] else ["d", "h", "s"]
        label = (("[r]esume it now  " if r["resumable"] else "")
                 + f"[d]elete its data ({format_size(r['bytes_on_disk'])})  [h]ide it  [s]kip")
        try:
            choice = click.prompt(f"  {label}", type=click.Choice(choices, case_sensitive=False),
                                  default="s", show_choices=False).lower()
        except (click.exceptions.Abort, KeyboardInterrupt):
            click.echo("", err=True)
            sys.exit(130)
        if choice == "r":
            if _resume_interrupted(r) == 130:
                sys.exit(130)
        elif choice == "d":
            _delete_one(r["id"])
        elif choice == "h":
            _dismiss_one(r["id"])




def _stopped_pull_message() -> str:
    """The line printed when Ctrl+C stops ``localm pull``: the bytes the
    stopped download left on disk, measured after it stopped, and how to
    continue."""
    from ..model_manager._transfer import format_size
    from ..model_manager.pull import stopped_download
    stopped = stopped_download()
    if stopped is None:
        return "Download stopped; run the same command again to continue."
    saved, total = stopped
    if saved <= 0:
        return ("Download stopped before anything was saved to disk. Run the "
                "same command again to start it again.")
    of_total = f" of {format_size(total)}" if total else ""
    return (f"Download stopped. {format_size(saved)}{of_total} is saved to disk; "
            "run the same command again to continue from there.")


@main.command("search")
@click.argument("query", nargs=-1)
@click.option("-n", "--limit", default=10, show_default=True, help="Max repos/models.")
@click.option("--files", "list_files", is_flag=True,
              help="Treat QUERY as one repo id (--source hf) or one model "
                   "VERSION id (--source civitai) and list its downloadable "
                   "files.")
@click.option("--source", default="hf", show_default=True,
              type=click.Choice(["hf", "civitai"], case_sensitive=False),
              help="Which model source to search.")
@click.option("--nsfw", is_flag=True,
              help="(--source civitai only) include NSFW results. Off by "
                   "default; a minor-flagged result is excluded either way.")
@click.option("--legacy-formats", "legacy_formats", is_flag=True,
              help="(--source civitai, with --files) also list legacy "
                   "PickleTensor/unknown-format files, hidden by default.")
def search_cmd(query, limit, list_files, source, nsfw, legacy_formats):
    """Search HuggingFace or CivitAI for models (empty query = most downloaded).

    \b
    Examples:
      localm search qwen2.5 7b instruct
      localm search bartowski/Qwen2.5-7B-Instruct-GGUF --files
      localm search --source civitai detail tweaker
      localm search --source civitai --files 135867
    """
    from localm.console import SafeConsole as Console
    from rich.markup import escape

    console = Console()
    text = " ".join(query).strip()
    if source.lower() == "civitai":
        _search_civitai(console, text, limit, list_files, nsfw, legacy_formats)
        return

    from ..discover import (DiscoverError, fit_label, hf_gguf_files,
                           hf_search, vram_capacity_joined)
    try:
        if list_files:
            if not text:
                console.print("[red]--files needs a repo id, e.g. "
                              "owner/repo[/red]")
                sys.exit(1)
            total = vram_capacity_joined(llama=True)[0].get("total")
            from localm.inference.backends.llamacpp._sizing import VramSizingMixin
            card_total, total = total or 0, VramSizingMixin.fit_ceiling(total)
            if total:
                # vram_capacity() sums across a configured 2+ GPU split;
                # otherwise it is the single main GPU's ceiling, so a one-GPU
                # number is not labelled a machine total. The label is gated on
                # the DETECTED split device count, not the raw config length: a
                # stale index or a GGUF-only box leaves a 2-entry split
                # resolving to one device.
                from ..discover import llama_settings, split_device_count
                n_split = split_device_count(llama_settings())
                basis = (f"{total / 1024**3:.0f} GB combined across your "
                         f"{n_split}-GPU split"
                         if n_split >= 2
                         else f"your main GPU's {card_total / 1024**3:.0f} GB"
                         + (f", of which Windows lets a program keep "
                            f"{total / 1024**3:.0f} GB resident"
                            if total < card_total else ""))
                console.print(f"[dim]fit vs {basis} (an estimate from the file size: "
                              "weights + ~3.3 GB overhead; the exact figure is measured "
                              "when a model is loaded)[/dim]")
            for f in hf_gguf_files(text):
                fit = fit_label(f.get("vram_bytes", f["size_bytes"]), total,
                                f.get("moe", False))
                badge = {"fits": "[green]fits[/green]",
                         "tight": "[yellow]tight[/yellow]",
                         "too-big": "[red]needs partial CPU offload[/red]",
                         "experts-in-ram": "[yellow]some experts in system RAM[/yellow]",
                         }.get(fit, "")
                badge = {"mmproj": "[dim]vision projector[/dim]",
                         "draft": "[dim]draft head for speculative decoding[/dim]",
                         }.get(f.get("role", "model"), badge)
                parts = f" ({f['n_parts']} parts)" if f["n_parts"] > 1 else ""
                # quant/file are parsed from a remote repo's own filenames
                # (hf_gguf_files), so they are escaped.
                console.print(
                    f"  [cyan]{escape(f['quant'] or '?'):10}[/cyan] "
                    f"{f['size_bytes'] / 1024**3:6.1f} GB{parts}  {badge}  "
                    f"[dim]{escape(f['file'])}[/dim]")
            console.print(f"\n[dim]pull one:  localm pull {escape(text)}:<file>[/dim]")
        else:
            results = hf_search(text, limit=limit)
            if not results:
                console.print("[dim](no GGUF repos found)[/dim]")
                return
            for r in results:
                # r['id']: a remote HF repo id, not restricted to a safe charset.
                console.print(f"[cyan]{escape(r['id'])}[/cyan]  "
                              f"[dim]⬇ {r['downloads']:,}  ♥ {r['likes']:,}[/dim]")
            console.print("\n[dim]list quants:  localm search <repo> "
                          "--files[/dim]")
    except DiscoverError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)


def _search_civitai(console, text, limit, list_files, nsfw, legacy_formats):
    """The --source civitai half of search_cmd, split out to keep that
    command's HF-shaped body unchanged."""
    from rich.markup import escape

    from ..model_manager.sources import (
        ModelSourceError, civitai_list_files, civitai_search)
    try:
        if list_files:
            if not text:
                console.print("[red]--files needs a CivitAI model VERSION id, "
                              "e.g. localm search --source civitai --files "
                              "135867[/red]")
                sys.exit(1)
            files = civitai_list_files(text, include_legacy_formats=legacy_formats)
            if not files:
                console.print("[dim](no downloadable files - retry with "
                              "--legacy-formats if you expect one of the "
                              "riskier formats)[/dim]")
                return
            for f in files:
                fmt = (f.get("metadata") or {}).get("format") or "?"
                size_kb = f.get("sizeKB") or 0
                scan = f.get("virusScanResult") or "?"
                # name/fmt/scan come from CivitAI's own file metadata.
                console.print(
                    f"  [cyan]{escape(str(f.get('id')))}[/cyan]  "
                    f"{size_kb / 1024**2:6.2f} GB  [dim]{escape(fmt)}[/dim]  "
                    f"scan:{escape(scan)}  {escape(f.get('name', '?'))}")
            console.print(f"\n[dim]pull one:  localm pull civitai:{escape(text)}"
                          f"[/dim]")
        else:
            result = civitai_search(text, limit=limit, nsfw=nsfw)
            items = result["items"]
            if not items:
                console.print("[dim](no CivitAI models found)[/dim]")
                return
            for it in items:
                versions = it.get("modelVersions") or []
                latest = versions[0].get("id") if versions else None
                stats = it.get("stats") or {}
                # name/type/creator come from CivitAI's own model metadata.
                console.print(
                    f"[cyan]{escape(str(it.get('name', '?')))}[/cyan] "
                    f"[dim]({escape(str(it.get('type', '?')))})[/dim]  "
                    f"⬇ {stats.get('downloadCount', 0):,}  "
                    f"[dim]version:{escape(str(latest))}[/dim]")
            console.print("\n[dim]list files:  localm search --source civitai "
                          "--files <version>[/dim]")
    except ModelSourceError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)




def _list_unsynced_notice() -> None:
    console.print("[yellow]Another localm process is writing the model registry; "
                  "listing without syncing the models folder.[/yellow]")


@main.command("list")
@click.option("--type", default=None,
              type=click.Choice(sorted(MODEL_TYPES), case_sensitive=False),
              help="Filter models by type.")
def list_cmd(type):
    """List registered models (auto-detecting changes in the models folder)."""
    result = None
    if registry_lock_busy():
        _list_unsynced_notice()
    else:
        try:
            result = sync_models_dir()
        except ConfigLockTimeout:
            _list_unsynced_notice()
    if result is not None and result.changed:
        bits = []
        if result.added:
            bits.append(f"{result.added} new")
        if result.flagged:
            bits.append(f"{result.flagged} missing")
        if result.restored:
            bits.append(f"{result.restored} restored")
        if result.pruned:
            bits.append(f"{result.pruned} pruned")
        if result.retyped:
            bits.append(f"{result.retyped} retyped")
        if bits:
            console.print(f"[dim]Models folder synced: {', '.join(bits)}.[/dim]")
    if result is not None and result.note:
        # note is built from registry model names plus fixed counts and
        # literal text, and is escaped.
        from rich.markup import escape
        console.print(f"[yellow]{escape(result.note)}[/yellow]")
    list_models(type_filter=type)
    from ..model_manager import found_scan, pending_pulls
    from localm.config import load_registry as _load_registry
    new = len(found_scan.waiting(_load_registry()))
    if new:
        console.print(f"[dim]{new} new model{'' if new == 1 else 's'} not checked for hidden content "
                      "yet. LocaLM does it while it is open; to do it now: localm scan[/dim]")
    try:
        n = len(pending_pulls.list_interrupted())
    except Exception as e:
        logger.warning("could not read the interrupted downloads: %s", e)
        n = 0
    if n:
        console.print(f"[yellow]{n} interrupted download(s)[/yellow] - see: "
                      "localm pull --list-interrupted")


@main.command("relocate")
@click.argument("model", shell_complete=_complete_model_name)
@click.argument("new_path", type=click.Path())
def relocate_cmd(model, new_path):
    """Re-point a registered MODEL to NEW_PATH after you MOVED its file.

    An externally-referenced model (one whose file lives outside <data dir>/models)
    shows as 'missing' when you move it. Instead of re-adding it under a new name,
    relocate re-points the existing registry entry - keeping its name, source, and
    any aliases. NEW_PATH must be a real .gguf file or a HuggingFace model dir.
    """
    import sys
    if not relocate_model(model, str(new_path)):
        sys.exit(1)


@main.command("set-type")
@click.argument("model", shell_complete=_complete_model_name)
@click.argument("model_type",
                type=click.Choice(sorted(MODEL_TYPES), case_sensitive=False))
def set_type_cmd(model, model_type):
    """Change a registered MODEL's type to MODEL_TYPE.

    Type is not frozen at registration: an ambiguous import (registered as
    'unknown') or a mis-detected model is corrected here. A model set to 'unknown'
    stays runnable by name but is not auto-loaded as the default chat model.

    \b
    Example:
      localm set-type my-model llm
    """
    if not set_model_type(model, model_type.lower()):
        sys.exit(1)




@main.command()
@click.argument("models", metavar="MODEL...", nargs=-1, required=True,
                shell_complete=_complete_model_name)
@click.option("-y", "--yes", is_flag=True, help="Skip confirmation.")
@click.option("--delete-files", "delete_file", flag_value="yes",
              help="Also delete files in a shared models folder.")
@click.option("--keep-files", "delete_file", flag_value="no", hidden=True,
              help="Internal: delete no file.")
def rm(models, yes, delete_file):
    """Remove models from the list, and their files from localm's own folder.

    The question says for each model whether its file is deleted. Disable it
    permanently with: localm config confirm_remove false

    Refuses when a running localm server still has the model's file loaded,
    whether or not --yes was passed - this one-shot process shares no memory
    with a server, so it has nothing of its own to check and asks over HTTP.
    """
    from rich.markup import escape

    from localm.config import load_registry
    from ..selfclient import remote_hold_reason

    names = list(dict.fromkeys(models))
    delete = {"yes": True, "no": False}.get(delete_file)
    reg = load_registry()
    missing = [n for n in names if n not in reg]
    if missing:
        console.print(f"[red]Not found:[/red] {escape(', '.join(missing))}")
        sys.exit(1)
    for name in names:
        reason = remote_hold_reason(name, names, delete)
        if reason is not None:
            console.print(
                f"[red]Refusing to remove '{escape(name)}':[/red] "
                f"{escape(reason)}. Removing it could delete the model "
                f"file while it is in use. Unload it there (or stop that "
                f"server), then try again.")
            sys.exit(1)

    if not yes and localm_config.load_config().get("confirm_remove", True):
        plan = plan_removal(names, delete, reg)
        if len(plan) == 1:
            question = (f"Remove '{names[0]}'? {plan[0].text()}." if plan[0].path
                        else f"Remove corrupt registry entry '{names[0]}'?")
        else:
            plan.sort(key=lambda m: not m.deletes)
            question = "\n".join([f"Remove {len(plan)} models?",
                                  *(f"  {m.name}: {m.text()}" for m in plan)]) + "\n"
        click.confirm(f"{question} Continue?", abort=True)
    done = remove_models(names, delete)
    for item in done:
        console.print(escape(item.result()), style="red" if item.error else None,
                      soft_wrap=True)
    _prune_music_conversions()
    if any(item.error for item in done):
        sys.exit(1)


def _prune_music_conversions() -> None:
    """Remove the ACE-Step 1.5 conversions whose source is no longer registered."""
    from rich.markup import escape
    from localm.config import load_registry
    from localm.media.koboldcpp import convert15
    registered = [str(e.get("path")) for e in load_registry().values()
                  if isinstance(e, dict) and e.get("path")]
    for path in convert15.prune(registered):
        if path.suffix == ".gguf":
            console.print(f"[dim]Removed its converted copy {escape(path.name)}.[/dim]")




@main.command()
@click.argument("path")
@click.option("-n", "--name", default=None, help="Name to register the model as.")
@click.option("--no-hash", is_flag=True,
              help="Skip SHA256 computation (disables content-level duplicate detection).")
@click.option("--fast", is_flag=True,
              help="Skip the full-file SHA256 and dedup on file size only. "
                   "Faster for known-unique bulk imports; size matching is a "
                   "weaker (stat-only) duplicate check than the content hash.")
@click.option("--on-duplicate", default="ask",
              type=click.Choice(["ask", "alias", "copy", "move", "register", "skip"]),
              help="What to do when the model is already registered (default: ask).")
@click.option("--type", default="auto",
              type=click.Choice(["auto", *sorted(MODEL_TYPES)], case_sensitive=False),
              help="Model type/role. Default 'auto' detects it from hard metadata "
                   "(GGUF architecture/pooling signal, HF config.json architectures).")
@click.option("--store", default=None,
              type=click.Choice(["copy", "move"], case_sensitive=False),
              help="Bring PATH into <data dir>/models before registering it, "
                   "instead of registering it in place at its original location. "
                   "'copy' leaves the original untouched; 'move' relocates it.")
@click.option("--mmproj", default=None, metavar="FILE",
              help="A projector (mmproj) GGUF on disk to attach to the model, "
                   "e.g. the speech stages of a text-to-speech model.")
@click.option("--keep-anyway", "keep_anyway", is_flag=True,
              help="If the integrity scan finds hidden data or a suspicious chat "
                   "template, add the model as it is without asking; the finding is "
                   "acknowledged until the file changes.")
def add(path, name, no_hash, fast, on_duplicate, type, store, mmproj, keep_anyway):
    """Register a local model file, a HuggingFace model directory, or a folder of them.

    Also reads where other tools keep models: the Hugging Face hub cache, an Ollama
    model store, the Jan app's data folder, GPT4All's download folder (finished GGUF
    files only), and a .llamafile (its model is unpacked into the models folder).

    Duplicate detection is two-tier: the resolved path is checked first,
    then the file's SHA256 against digests stored in the registry. For large
    files that hash runs off the main thread with a live progress bar; pass
    --fast to skip it and dedup on size alone.

    \b
    Examples:
      localm add D:\\models\\mymodel.gguf
      localm add D:\\models\\gemma.gguf --name gemma4-12b
      localm add D:\\models\\gemma.gguf -n g2 --on-duplicate alias
      localm add D:\\models\\bulk-dir --fast
      localm add D:\\models\\lmstudio   # every GGUF and safetensors model inside
      localm add D:\\models\\mymodel.gguf --store copy   # copy into <data dir>/models
      localm add D:\\models\\mymodel.gguf --store move   # move into <data dir>/models
      localm add ~/.cache/huggingface   # the Hugging Face cache, in place
      localm add ~/.ollama              # every GGUF model in Ollama's store
      localm add ~/.local/share/Jan/data   # every model in Jan's store, projectors attached
      localm add D:\\models\\tiny.llamafile   # unpacks the model into <data dir>/models
    """
    # Resolve add_local from the package at call time so tests that monkeypatch
    # localm.cli.add_local affect this call site.
    from localm import cli as _cli
    add_local = _cli.add_local
    model_type = None if type == "auto" else type
    from ..model_manager import model_scan
    snapshot = model_scan.registry_snapshot()
    added = add_local(path, name, on_duplicate=on_duplicate,
                      no_hash=no_hash, fast=fast, model_type=model_type, store=store)
    model_scan.scan_after_change(snapshot, keep_anyway=keep_anyway)
    if not added:
        sys.exit(1)
    if mmproj:
        from rich.markup import escape

        from ..model_manager import attach_mmproj_after_add
        ok, message = attach_mmproj_after_add(path, name, mmproj)
        console.print(f"[green]{escape(message)}[/green]" if ok
                      else f"[red]--mmproj was not applied:[/red] {escape(message)}")
        if not ok:
            sys.exit(1)


def _convert_with_progress(name: str, path: Path, mode: str) -> tuple[str, Path]:
    """Convert the model *name* at *path* (a registered name, or a path on disk)
    in *mode*, showing how far it is; ``(name, path)`` of the model to load.
    Exits 1 when it cannot be converted."""
    from rich.markup import escape
    from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

    from ..model_manager import gguf_repack
    from ..model_manager.convert import convert_path_to_copy, convert_registered
    from localm.config import load_registry
    from ..model_manager.registry import get_model_path

    try:
        with Progress(TextColumn("[dim]{task.description}[/dim]"), BarColumn(),
                      TaskProgressColumn(), transient=True, console=console) as bar:
            task = bar.add_task(f"Converting {escape(path.name)}", total=None)

            def _progress(done: int, total: int) -> None:
                bar.update(task, completed=done, total=total)

            def _say(line: str) -> None:
                console.print(line, markup=False, highlight=False)

            if name in load_registry():
                result = convert_registered(name, mode, announce=_say, progress=_progress)
                converted = get_model_path(result) or path
            elif mode == "in_place":
                converted = gguf_repack.convert_in_place(path, announce=_say, progress=_progress)
                result = str(converted)
            else:
                result, converted = convert_path_to_copy(path, announce=_say, progress=_progress)
    except (gguf_repack.ConversionImpossible, OSError) as exc:
        console.print(f"[red]{escape(path.name)} was not converted:[/red] {escape(str(exc))}")
        sys.exit(1)
    console.print(f"[green]✓[/green] Converted. The model to load is "
                  f"[cyan]{escape(result)}[/cyan].")
    return result, converted


def _ask_how_to_convert() -> Optional[str]:
    """``copy``, ``in_place`` or None (leave it), asked at the terminal."""
    answer = click.prompt(
        "Convert it? 'copy' keeps your file and writes a converted one into LocaLM's models folder, "
        "'in-place' replaces your file, 'no' leaves it",
        type=click.Choice(["copy", "in-place", "no"]), default="no")
    return None if answer == "no" else answer.replace("-", "_")


def offer_conversion(name: str, path: Path) -> tuple[str, Path]:
    """``(name, path)`` of the model to load for *name* at *path*. A model whose
    weight types llama.cpp cannot read is converted the way the user picks at
    the terminal; without a terminal, or when they say no, this exits 1 with how
    to convert it."""
    from rich.markup import escape

    import localm.model_manager as _mm

    from ..model_manager import gguf_repack

    if path.suffix.lower() != ".gguf":
        return name, path
    reason = gguf_repack.unconvertible_message(path, name)
    if reason:
        console.print(f"[red]{escape(reason)}[/red]")
        sys.exit(1)
    if not gguf_repack.needs_conversion(path):
        return name, path
    console.print(f"[yellow]{escape(gguf_repack.needs_conversion_message(path, name))}[/yellow]")
    mode = _ask_how_to_convert() if _mm.can_prompt() else None
    if mode is None:
        sys.exit(1)
    return _convert_with_progress(name, path, mode)


@main.command("convert")
@click.argument("model", shell_complete=_complete_model_name)
@click.option("--in-place", "mode", flag_value="in_place",
              help="Replace the model's file with the converted one.")
@click.option("--copy", "mode", flag_value="copy",
              help="Write a converted copy into LocaLM's models folder and add it to the list.")
def convert_cmd(model, mode):
    """Convert a model whose weight format llama.cpp cannot read (PrismML's
    ternary GGUF types) into Q2_0, weight for weight.

    Without --in-place or --copy you are asked which.

    \b
    Examples:
      localm convert ternary-bonsai --copy
      localm convert ternary-bonsai --in-place
    """
    from rich.markup import escape

    import localm.model_manager as _mm

    from ..model_manager import gguf_repack
    from ..model_manager.registry import get_model_path

    path = get_model_path(model)
    if path is None and Path(model).expanduser().is_file():
        path = Path(model).expanduser()
    if path is None:
        console.print(f"[red]No registered model or file named {escape(model)}.[/red]")
        sys.exit(2)
    reason = gguf_repack.unconvertible_message(path, model)
    if reason:
        console.print(f"[red]{escape(reason)}[/red]")
        sys.exit(1)
    if not gguf_repack.needs_conversion(path):
        console.print(f"{escape(model)} does not need converting: llama.cpp reads it as it is.")
        return
    if mode is None:
        if not _mm.can_prompt():
            console.print("[red]Say how: --copy or --in-place.[/red]")
            sys.exit(2)
        mode = _ask_how_to_convert()
        if mode is None:
            return
    _convert_with_progress(model, path, mode)


@main.command("scan")
@click.argument("target", required=False, shell_complete=_complete_model_name)
@click.option("--sanitize", is_flag=True,
              help="Write a cleaned copy of the GGUF into LocaLM's models folder and add it to "
                   "the list: nothing after the last tensor, "
                   "zeroed padding, hidden Q8_0 data cleared (the weights stay the same).")
@click.option("--chat-template-file", default=None, metavar="FILE",
              type=click.Path(exists=True, dir_okay=False),
              help="With --sanitize: a reviewed chat template to put in the copy in place of "
                   "the file's own.")
@click.option("--drop-chat-template", is_flag=True,
              help="With --sanitize: leave the file's chat template out of the copy.")
@click.option("--keep-anyway", "keep_anyway", is_flag=True,
              help="Keep TARGET as it is despite its findings: they are acknowledged "
                   "and no longer flagged until the file changes.")
@click.option("--json", "as_json", is_flag=True, help="Print the results as JSON.")
@click.option("-v", "--verbose", is_flag=True, help="List every check that ran.")
@click.option("--found", "found", is_flag=True, hidden=True,
              help="Internal: check TARGET, a model found in a folder, for a running server.")
def scan_cmd(target, sanitize, chat_template_file, drop_chat_template, keep_anyway,
             as_json, verbose, found):
    """Scan models for hidden data and a poisoned chat template.

    TARGET is a registered model name or a path; without it every registered
    model is scanned. Checks a GGUF
    for data after the last tensor, non-zero alignment padding and data hidden
    behind zero-scale Q8_0 blocks, a safetensors file for bytes no tensor owns,
    a PyTorch checkpoint for pickled code and stray data, and lints
    every chat template (GGUF metadata, or a Hugging Face folder's
    tokenizer_config.json and chat_template.jinja) for commands, downloads, file
    access, decompression and injected directives. Nothing is changed unless
    --sanitize is given, and then a new file is written and added to the list. --keep-anyway
    keeps a registered model with findings as it is: they are shown as
    acknowledged, not as clean, until the file changes.

    Exits 1 when a scan finds a problem that is not acknowledged or could not
    check everything; with --sanitize, exits 0 when the copy was written and
    scans clean, else 1.

    \b
    Examples:
      localm scan
      localm scan qwen3-8b
      localm scan qwen3-8b --sanitize --chat-template-file reviewed.jinja
    """
    import json as _json

    from rich.markup import escape

    from ..model_manager import model_scan
    from ..model_manager.registry import get_model_path

    if found:
        from ..model_manager import found_scan
        if target:
            found_scan.check_one(target)
        return
    if (chat_template_file or drop_chat_template) and not sanitize:
        console.print("[red]--chat-template-file and --drop-chat-template go with --sanitize.[/red]")
        sys.exit(2)
    if chat_template_file and drop_chat_template:
        console.print("[red]Give --chat-template-file or --drop-chat-template, not both.[/red]")
        sys.exit(2)
    if keep_anyway and (sanitize or not target):
        console.print("[red]--keep-anyway needs one registered model and goes without "
                      "--sanitize.[/red]")
        sys.exit(2)
    results: list = []
    path_only = None
    names = None
    if target:
        reg_path = get_model_path(target)
        if reg_path is not None:
            names = [target]
        elif keep_anyway:
            console.print(f"[red]--keep-anyway needs a registered model name; "
                          f"{escape(target)} is not one.[/red]")
            sys.exit(2)
        elif Path(target).expanduser().exists():
            path_only = Path(target).expanduser()
        else:
            console.print(f"[red]No registered model or path named {escape(target)}.[/red]")
            sys.exit(2)

    def _shown(name, path, report, record):
        results.append((name, path, report, record))
        if not as_json:
            model_scan.print_report(name, record, report=report, verbose=verbose,
                                    is_gguf=not Path(path).is_dir(),
                                    can_keep=path_only is None)

    if path_only is not None:
        if not model_scan.scannable(path_only):
            console.print(f"[red]{escape(str(path_only))} is not a model file or folder the "
                          "scan can check.[/red]")
            sys.exit(2)
        with _scan_progress(as_json) as progress:
            report = model_scan.scan_model_path(
                path_only, progress=None if progress is None else
                lambda done, total: progress(path_only.name, 1, 1, done, total))
        _shown(str(path_only), path_only,
               report, model_scan.result_record(report, model_scan.file_stamp(path_only)))
    else:
        with _scan_progress(as_json) as progress:
            rows = model_scan.scan_registered(names, use_stored=False, on_progress=progress,
                                              on_result=None if keep_anyway else _shown)
        if keep_anyway:
            for entry_names, path, rec in rows:
                if rec.get("verdict") == "findings" and not rec.get("acknowledged"):
                    if model_scan.offer_keep_anyway(entry_names, path, rec, True):
                        rec = {**rec, "acknowledged": True}
                results.append((entry_names[0], path, None, rec))
                if not as_json and rec.get("verdict") != "findings":
                    model_scan.print_report(entry_names[0], rec, verbose=verbose,
                                            is_gguf=not Path(path).is_dir())
        if names and not results:
            console.print(f"[red]{escape(target)} holds nothing the scan can check.[/red]")
            sys.exit(2)
    if as_json:
        click.echo(_json.dumps([{"name": n, "path": str(p), **rec}
                                for n, p, _r, rec in results], indent=2))
    elif not target:
        bad = [name for name, _p, _r, rec in results if _needs_attention(rec)]
        says = "none needs attention" if not bad else (
            f"{len(bad)} need{'s' if len(bad) == 1 else ''} attention: {', '.join(bad)}")
        console.print(f"[dim]{len(results)} model{'' if len(results) == 1 else 's'} scanned; [/dim]"
                      + (f"[yellow]{escape(says)}[/yellow]" if bad else f"[dim]{says}[/dim]"))
        missing = model_scan.not_found()
        if missing:
            console.print(f"[yellow]![/yellow] not checked, because the files were not found: "
                          f"{escape(', '.join(missing))}")
    failed = any(_needs_attention(rec) for *_x, rec in results)
    if sanitize:
        if len(results) != 1:
            console.print("[red]--sanitize needs one model: name it.[/red]")
            sys.exit(2)
        name, path, report, _rec = results[0]
        failed = not _sanitize_copy(name, Path(path), report, chat_template_file,
                                    drop_chat_template)
    if failed:
        sys.exit(1)


def _scan_progress(as_json: bool):
    """The scan's progress display, or a context yielding None for ``--json``,
    whose output holds nothing but the JSON."""
    from ..model_manager import model_scan

    return contextlib.nullcontext(None) if as_json else model_scan.console_progress()


def _needs_attention(rec: dict) -> bool:
    """True for a scan result with unacknowledged findings or an incomplete scan."""
    verdict = rec.get("verdict")
    return verdict == "incomplete" or (verdict == "findings" and not rec.get("acknowledged"))


def _sanitize_copy(name: str, src: Path, report, chat_template_file: Optional[str],
                   drop_chat_template: bool) -> bool:
    """Write and check the sanitized copy of the GGUF *src* for ``localm scan
    --sanitize``; *report* is its scan. Returns True when the copy was written and
    its own scan finds nothing, printing every step and every failure."""
    import shutil

    from rich.markup import escape

    from ..model_manager import model_scan
    from ..model_manager.gguf import _starts_with_gguf_magic, split_gguf_parts

    if src.is_dir() or split_gguf_parts(src.name) or not _starts_with_gguf_magic(src):
        console.print("[red]--sanitize writes single-file GGUF models only; this model is a "
                      "folder, a split GGUF or another kind of file.[/red]")
        return False
    template_hit = any(f.code.startswith("template-") for f in report.findings)
    if template_hit and not (chat_template_file or drop_chat_template):
        console.print("[red]The chat template of this model is suspicious, so the copy will not "
                      "keep it.[/red] Pass --chat-template-file FILE with a reviewed template "
                      "(for example the original model's), or --drop-chat-template.")
        return False
    template = None
    if chat_template_file:
        try:
            template = Path(chat_template_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            console.print(f"[red]Could not read {escape(chat_template_file)}:[/red] "
                          f"{escape(str(exc))}")
            return False
    from ..model_manager import convert, registry
    import localm.model_manager as _mm

    replace_template = bool(chat_template_file or drop_chat_template)
    try:
        _mm.ensure_dirs()
        folder = registry.writable_folder(src)
        free = shutil.disk_usage(folder).free
        if free < src.stat().st_size + (256 << 20):
            console.print(f"[red]Not enough free space in {escape(str(folder))} for the "
                          "copy.[/red]")
            return False
        console.print(f"Writing a cleaned copy into {escape(str(folder))} ...")
        dst = convert.write_sanitized_copy(src, template, replace_template)
        copy_name = convert.register_copy(
            src, dst, "sanitized", name,
            drop=convert.TEMPLATE_KEYS if replace_template else ())
    except (OSError, ValueError) as exc:
        console.print(f"[red]The sanitized copy was not written:[/red] {escape(str(exc))}")
        return False
    checked: list = []
    model_scan.scan_registered([copy_name], use_stored=False,
                               on_result=lambda _n, _p, found, rec: checked.append((found, rec)))
    found, record = checked[0]
    model_scan.print_report(dst.name, record, report=found)
    if record["verdict"] not in ("clean", "partial"):
        console.print(f"[red]The copy did not scan clean; it is on the list as "
                      f"{escape(copy_name)} for inspection, at {escape(str(dst))}.[/red]")
        return False
    console.print(f"[green]✓[/green] Sanitized copy: {escape(str(dst))}\n"
                  f"  on the list as: {escape(copy_name)}\n"
                  f"  remove the old: localm rm {escape(name)}")
    return True


@main.command("attach-mmproj")
@click.argument("model", shell_complete=_complete_model_name)
@click.argument("mmproj")
def attach_mmproj_cmd(model, mmproj):
    """Attach a projector (mmproj) GGUF on disk to a registered model.

    Records the projector without loading the model, replacing any projector
    recorded before. Use it to pair a text-to-speech model with the speech
    stages file, or a vision model with its projector, when the two files are
    already on disk and sit in a folder with several projectors.

    \b
    Example:
      localm attach-mmproj Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
    """
    from rich.markup import escape

    from ..model_manager import attach_mmproj
    ok, message = attach_mmproj(model, mmproj)
    console.print(f"[green]{escape(message)}[/green]" if ok else f"[red]{escape(message)}[/red]")
    if not ok:
        sys.exit(1)




@main.command("install-packages")
@click.argument("model", required=False, shell_complete=_complete_model_name)
@click.option("-y", "--yes", is_flag=True,
              help="Install without asking (the list is still printed).")
@click.option("--list", "list_added", is_flag=True,
              help="List the packages added for models so far, and stop.")
def install_packages_cmd(model, yes, list_added):
    """Add the Python packages a Hugging Face model's own code needs to localm.

    MODEL is a registered model name, or the folder of one. Only packages localm
    has reviewed are added, from the project localm names for each, as ready-built
    wheels, without changing any package localm already has. The packages and
    versions to be installed are listed before anything is downloaded, and nothing
    is installed unless you agree.

    \b
    Examples:
      localm install-packages Kimi-Linear-48B-A3B-Instruct
      localm install-packages D:\\models\\some-model --yes
      localm install-packages --list
    """
    from localm.model_manager import model_packages as mpk
    from localm.model_manager.missing_packages import refusal_for
    from rich.markup import escape
    if list_added:
        added = mpk.recorded()
        if not added:
            console.print("No packages have been added for models in this install.")
        for e in added:
            console.print(f"  {escape(str(e.get('project')))} {escape(str(e.get('version')))}"
                          f"  [dim]for {escape(', '.join(e.get('for_modules') or []))}, "
                          f"{escape(str(e.get('installed', '')))}[/dim]")
        return
    if not model:
        raise click.UsageError("Name a model, or pass --list.")
    folder = mpk.model_folder(model)
    if folder is None:
        console.print(f"[red]{escape(model)} is not a registered Hugging Face model folder.[/red]")
        sys.exit(1)
    state = mpk.folder_state(folder)
    if not state.trusted:
        console.print(f"{escape(folder.name)} runs code from its own folder, which localm only "
                      "does with hf_trust_remote_code on, so its packages are not checked. "
                      "Turn it on with:  localm config hf_trust_remote_code true")
        sys.exit(1)
    if not state.missing:
        console.print(f"{escape(folder.name)} needs no packages this install lacks.")
        return
    if state.shipped or state.blocked:
        console.print(f"[yellow]{escape(refusal_for(folder.name, state.missing))}[/yellow]")
        sys.exit(1)
    console.print("Working out what to install...")
    try:
        plan = mpk.plan(state.addable)
    except mpk.PlanError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    labels = ", ".join(mpk.package_label(m) for m in plan.modules)
    if plan.adds:
        console.print(f"{escape(folder.name)} needs {escape(labels)}. localm would install "
                      "into its own environment:")
        for name, version in plan.adds:
            console.print(f"  {escape(name)} {escape(version)}  [dim]from "
                          f"{escape(plan.source(name))}[/dim]")
    else:
        console.print(f"{escape(labels)}: everything needed is already installed; checking it imports.")
    if plan.adds and not yes and not click.confirm("Install these packages?", default=False):
        console.print("Nothing was installed.")
        sys.exit(1)
    result = mpk.install(plan, on_progress=lambda line: console.print(f"[dim]{escape(line)}[/dim]"))
    if not result.ok:
        console.print(f"[red]{escape(result.error)}[/red]")
        sys.exit(1)
    console.print(f"[green]Installed.[/green] {escape(folder.name)} can now be loaded.")


@main.command()
@click.argument("existing", shell_complete=_complete_model_name)
@click.argument("new_name")
def alias(existing, new_name):
    """Register NEW_NAME as another name for EXISTING (same file, no copy).

    Works like 'ollama cp': both names point at the same model file.
    Removing one name keeps the file as long as another name references it.

    \b
    Example:
      localm alias gemma3-12b daily-driver
    """
    from ..model_manager import alias_model

    if not alias_model(existing, new_name):
        sys.exit(1)


@main.group("adapter")
def adapter_group():
    """Attach GGUF LoRA adapters to a base model.

    An adapter is a GGUF file with general.type 'adapter' (made by llama.cpp's
    convert_lora_to_gguf.py, or downloaded); 'localm add' and 'localm pull'
    register it as type 'lora'. Attached adapters are applied every time the
    base model loads.

    \b
    Example:
      localm add my-lora.gguf -n my-lora
      localm adapter attach my-lora qwen3-0.6b --scale 0.8
      localm run qwen3-0.6b
    """


@adapter_group.command("attach")
@click.argument("adapter", shell_complete=_complete_model_name)
@click.argument("base", shell_complete=_complete_model_name)
@click.option("--scale", default=1.0, show_default=True, type=float,
              help="Multiplier applied to the adapter's effect (negative subtracts it).")
def adapter_attach_cmd(adapter, base, scale):
    """Apply ADAPTER to BASE whenever BASE loads.

    Refuses an adapter whose architecture differs from BASE's, naming both.
    An adapter belongs to one base; attaching it again moves it.
    """
    from rich.markup import escape

    from ..model_manager import AdapterError, attach_adapter

    try:
        attach_adapter(adapter, base, scale)
    except AdapterError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    console.print(
        f"[green]✓[/green] [bold]{escape(adapter)}[/bold] is attached to "
        f"[bold]{escape(base)}[/bold] (scale {scale:g}).")
    console.print(
        f"[dim]It is applied the next time {escape(base)} loads; if it is loaded "
        f"in a running server, run 'localm unload {escape(base)}' first.[/dim]")


@adapter_group.command("detach")
@click.argument("adapter", shell_complete=_complete_model_name)
def adapter_detach_cmd(adapter):
    """Stop applying ADAPTER to its base model (the adapter stays registered)."""
    from rich.markup import escape

    from ..model_manager import detach_adapter

    if not detach_adapter(adapter):
        console.print(f"[red]'{escape(adapter)}' is not an attached adapter.[/red]")
        sys.exit(1)
    console.print(f"[green]✓[/green] [bold]{escape(adapter)}[/bold] is detached.")
    console.print(
        "[dim]It stops being applied the next time its base model loads; if that "
        "model is loaded in a running server, run 'localm unload <base model>' "
        "first.[/dim]")


@adapter_group.command("list")
def adapter_list_cmd():
    """List the registered GGUF LoRA adapters and what each is attached to."""
    from rich.markup import escape

    from localm.model_manager import list_adapters, load_registry

    adapters = list_adapters()
    if not adapters:
        console.print("[dim]No adapters registered. Add one with 'localm add <file.gguf>'.[/dim]")
        return
    registered = load_registry()
    for a in adapters:
        if a["base"] is None:
            where = "[dim]not attached[/dim]"
        else:
            note = "" if a["base"] in registered else " [yellow](base is not registered)[/yellow]"
            where = (f"attached to [bold]{escape(a['base'])}[/bold] "
                     f"(scale {a['scale'] if a['scale'] is not None else '?'}){note}")
        console.print(f"  [bold]{escape(a['name'])}[/bold]  {where}")


def _rename_on_running_server(old_name: str, new_name: str):
    """Ask the localm server serving this directory to perform the rename, so
    the registry move and the live engine's re-key happen in ONE process.

    Returns True on success, False when the server refused the rename ITSELF
    (already reported to the user), or None when the caller should go ahead and
    rename locally.

    A rename done in THIS process would move the registry entry while a running
    server kept its loaded engine keyed under the OLD name, so the server would
    serve a model the registry no longer lists.
    """

    import requests
    from rich.markup import escape

    from .. import instances, tls
    from ..auth import resolve_bearer_headers
    from ..localm_url import env_root, registry_token

    url = env_root()
    entry = None
    if not url:
        entry = instances.find_attachable(HOME_DIR, instances.resolve_root_dir())
        if entry is None:
            return None                      # nothing running: rename locally
        scheme = entry.get("scheme", "http")
        url = f"{scheme}://{url_host(self_connect_host(entry.get('host')))}:{entry.get('port')}"

    headers = resolve_bearer_headers(
        entry.get("token") if entry is not None else registry_token(url))
    from ..credential_redirects import CredentialRedirectRefused
    from ..http_ssl import send
    try:
        resp = send("POST", f"{url}/v1/models/rename", headers=headers,
                    params={"model": old_name, "new_name": new_name},
                    timeout=60, verify=tls.requests_verify(url))
    except CredentialRedirectRefused as e:
        console.print(f"[red]The server refused the rename:[/red] {escape(str(e))}")
        sys.exit(1)
    except requests.ConnectionError as e:
        # The connection was never established, so the server did not act:
        # report it and fall back to the local rename. ConnectTimeout
        # subclasses this and belongs here - no connection means no request.
        # show_url() already escapes its own argument; only `e` needs it here.
        console.print(f"[dim]No reachable server at {show_url(url)} ({escape(str(e))}) - "
                      f"renaming locally.[/dim]")
        return None
    except requests.RequestException as e:
        # The request WAS sent and the reply did not arrive, so whether the
        # rename was applied is unknown. The registry is the ground truth, so
        # it is re-read rather than guessed at.
        from localm.config import load_registry
        from ..model_manager import _sanitize_name
        safe = _sanitize_name(new_name)
        reg = load_registry()
        if safe in reg and old_name not in reg:
            console.print(f"[green]✓[/green] Renamed [bold]{escape(old_name)}[/bold] -> "
                          f"[bold]{escape(safe)}[/bold]")
            console.print(f"[dim](no reply from the server: {escape(str(e))} - but the rename "
                          f"itself completed)[/dim]")
            return True
        console.print(f"[yellow]No reply from {show_url(url)} ({escape(str(e))}); the rename does not "
                      f"appear to have been applied - doing it locally.[/yellow]")
        return None

    if resp.ok:
        from ..jsonreply import response_json
        try:
            data = response_json(resp)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            data = {}
        console.print(f"[green]✓[/green] Renamed [bold]{escape(old_name)}[/bold] -> "
                      f"[bold]{escape(str(data.get('new_name', new_name)))}[/bold]")
        for note in data.get("notes") or []:
            console.print(f"[dim]{escape(str(note))}[/dim]")
        return True

    detail = ""
    try:
        detail = resp.json().get("detail", "")
    except Exception:
        pass
    # Match the two verdicts the rename route itself raises, NOT the status
    # code alone: a server too old to have this route also answers 404, with
    # FastAPI's bare "Not Found". An unmatched 404 falls through to the local
    # rename.
    _verdict = detail.lower()
    if resp.status_code in (404, 409) and (
            "not registered" in _verdict or "already taken" in _verdict):
        # The server's own verdict on the rename itself: report it and stop.
        console.print(f"[red]{escape(detail)}[/red]")
        return False
    # Anything else (401 without a key, a server too old to have the route, a
    # 5xx) leaves the rename undone, so it is done locally and the message
    # states what the running server still believes.
    console.print(f"[yellow]The running server declined the rename "
                  f"({resp.status_code}{': ' + escape(detail) if detail else ''}).[/yellow]")
    console.print("[yellow]Renaming locally; that server will keep the model "
                  "loaded under its old name until it is restarted or the "
                  "model is unloaded ([bold]localm unload[/bold]).[/yellow]")
    return None


@main.command()
@click.argument("old_name", shell_complete=_complete_model_name)
@click.argument("new_name")
def rename(old_name, new_name):
    """Rename a registered model from OLD_NAME to NEW_NAME.

    Unlike 'localm alias', OLD_NAME stops working wherever a name is typed or
    sent. Only the name changes: the file stays, and settings, jobs, pinned chats,
    Knowledge collections, adapters and media workflows keep pointing at this
    model. A per-project .localcoder/config.toml 'model' setting is a stored name,
    so it follows the rename.

    If a localm server is serving this directory it performs the rename, so a
    model that is loaded right now keeps serving under its new name instead of
    being stranded under the old one. Set LOCALM_URL to target a different
    instance, and LOCALM_API_KEY if it requires one.

    \b
    Example:
      localm rename gemma3-12b daily-driver
    """
    from ..model_manager import register_rename_hook, rename_model

    done = _rename_on_running_server(old_name, new_name)
    if done is not None:
        sys.exit(0 if done else 1)
    from ..plugins.engine import PluginManager
    from ..plugins.lookup import PluginUnavailable, plugin_api
    PluginManager(None).discover()
    for hook_name, plugin in (("saved chats", "chat"), ("scheduled jobs", "jobs")):
        try:
            register_rename_hook(hook_name, plugin_api(plugin, "plug").rename_notes)
        except PluginUnavailable:
            continue
    if not rename_model(old_name, new_name):
        sys.exit(1)




@main.command()
def models():
    """Show popular GGUF model shortcuts."""
    show_shortcuts()




# ------------------------------------------------------------------ #
#  Config / info                                                       #
# ------------------------------------------------------------------ #

_CREDENTIAL_NAME_RE = re.compile(
    r"(?i)(?:(?:^|[_.-])(?:auth|authorization|credentials?|cookies?|pwd)"
    r"|token|secrets?|passwords?|passwd|passphrase|(?:api|access|private|secret)[_-]?keys?)$")


def _is_credential_setting(key: object) -> bool:
    """True when the setting or nested setting *key* holds a credential: the
    settings schema marks it secret, or its name ends in a credential word
    (``update_token``, ``api_key``)."""
    from localm.settings_schema import CORE_FIELDS, Widget
    name = str(key)
    return (any(f.key == name and (f.secret or f.widget == Widget.SECRET)
                for f in CORE_FIELDS)
            or _CREDENTIAL_NAME_RE.search(name) is not None)


def _without_credentials(key: object, value: Any) -> Any:
    """*value* of the setting *key* as it may be printed: a credential becomes
    ``(set)`` (or ``(not set)`` when empty), a credential inside a URL, query
    parameter or header line becomes ``<redacted>``, and lists and tables are
    handled item by item."""
    from localm.bugreport.scrub import (_scrub_query_and_header_secrets,
                                        _scrub_url_creds)
    if _is_credential_setting(key) and not isinstance(value, bool):
        return "(set)" if value else "(not set)"
    if isinstance(value, dict):
        return {k: _without_credentials(k, v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_credentials("", v) for v in value]
    if isinstance(value, str):
        return _scrub_query_and_header_secrets(_scrub_url_creds(value))
    return value


@main.command()
def info():
    """Show paths and current configuration."""
    from rich.markup import escape

    cfg = localm_config.load_config()
    binary_dir = find_binary_dir()

    # HOME_DIR is wherever LOCALM_HOME/config points and a config VALUE is
    # whatever the user or a hand-edited config.json set, so both are escaped.
    binaries_s = escape(str(binary_dir)) if binary_dir else "[dim]not found[/dim]"
    from ..config import _is_portable_home, temp_dir_in_use
    mode_s = ("portable (data folder inside the install)"
              if _is_portable_home(HOME_DIR) else "standard")
    temp_path = temp_dir_in_use(HOME_DIR)
    temp_s = escape(str(temp_path)) if temp_path else "system temp folder"
    rows = (("models dir", escape(str(MODELS_DIR))),
            ("registry", escape(str(HOME_DIR / "registry.json"))),
            ("config", escape(str(HOME_DIR / "config.json"))),
            ("binaries", binaries_s), ("install", mode_s), ("temp dir", temp_s))
    for label, value in rows:
        console.print(f"  [bold]{label:<11}[/bold]   {value}")
    from .. import comgr_temp
    replaced = comgr_temp.fallback_in_use()
    if replaced is not None:
        console.print(f"  [dim]{'':<11}   {escape(replaced[1])}[/dim]")
    console.print()
    from localm.settings_schema import shown_plugin_blocks
    if isinstance(cfg.get("plugins"), dict):
        # No plugin is loaded here, so only the fields localm lists itself are known.
        shown = shown_plugin_blocks(cfg["plugins"], {}, withheld="(set)")
        cfg["plugins"] = {name: shown.get(name, "(settings not shown)")
                          for name in cfg["plugins"]}
    for k, v in sorted(cfg.items()):
        # `cfg` is DEFAULT_CONFIG overlaid with the raw contents of
        # config.json, so BOTH the key and the value can be arbitrary text from
        # a hand-edited or newer-version file.
        if v is None:
            v_s = "[dim](auto)[/dim]"
        else:
            v_s = escape(str(_without_credentials(k, v)))
        console.print(f"  {escape(str(k)):<22} {v_s}")




@main.command("ps")
def ps_cmd():
    """List running localm servers (per-directory instances).

    Each `localm gui`/`localm serve` advertises itself so other launches attach
    instead of double-loading the model. This shows them: which directory each
    serves, its address and surface (api = bare OpenAI API, full = API + GUI),
    and whether it answers a liveness probe."""
    from rich.markup import escape
    from rich.table import Table

    from localm import instances
    from localm.config import home_dir
    rows = instances.snapshot(home_dir())
    if not rows:
        console.print("[dim]No running localm instances.[/dim]")
        return
    table = Table(title="localm instances")
    table.add_column("ID")
    table.add_column("Status")
    table.add_column("Surface")
    table.add_column("Address", overflow="fold")
    table.add_column("PID", justify="right")
    table.add_column("Directory", overflow="fold")
    for r in rows:
        alive = r.get("alive")
        status = "[green]live[/green]" if alive else "[yellow]no answer[/yellow]"
        scheme = r.get("scheme", "http")
        # The BIND address (0.0.0.0 for a wildcard bind), bracketed so an IPv6
        # literal is legible. NOT self_connect_host: this column answers what
        # the instance bound. show_url() escapes its own argument.
        addr = show_url(f"{scheme}://"
                        f"{url_host(r.get('host') or '127.0.0.1')}"
                        f":{r.get('port', '?')}")
        # Table cell strings go through the same markup parsing as
        # console.print(), and instance_id, mode and root_dir all come from the
        # on-disk instance registry, so all three are escaped.
        table.add_row(
            escape(str(r.get("instance_id", ""))[:8]), status,
            escape(str(r.get("mode", "?"))),
            addr, str(r.get("pid", "?")), escape(str(r.get("root_dir", ""))))
    console.print(table)
    console.print("[dim]Stop one with[/dim] localm stop <id>  [dim]or[/dim]  "
                  "localm stop --all")




def _fmt_age(seconds) -> str:
    """A coarse human age: seconds, minutes, or hours and minutes. Empty for
    None or a negative value."""
    if seconds is None or seconds < 0:
        return ""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _print_activity(scheme: str, port, instance_token=None,
                    bind_host=None) -> None:
    """Render what the server is doing, or why that could not be determined."""
    from rich.markup import escape

    state, payload = read_activity(scheme, port, instance_token, bind_host)
    console.print()
    if state == "unreachable":
        console.print("[yellow]![/yellow]  Could not ask this server what it is "
                      f"doing ({payload}). It may have just stopped.")
        return
    if state == "unauthorized":
        # Same "could not ask" framing as the unreachable branch above. A busy
        # and an idle server print this identical message, so it never implies
        # "nothing is running" - it means this client cannot tell.
        console.print("[yellow]![/yellow]  Could not ask this server what it "
                      "is doing: it requires an API key this client does not "
                      "have.")
        console.print("[dim]Set LOCALM_API_KEY to the server's key, or run "
                      "from the install whose auth.key it uses, to see what "
                      "it is doing.[/dim]")
        return
    if state == "unsupported":
        console.print("[dim]This server does not report activity (it predates "
                      "this feature).[/dim]")
        return
    if state == "http":
        console.print(f"[yellow]![/yellow]  Could not read activity (HTTP {payload}).")
        return

    ops = (payload or {}).get("operations") or []
    if not ops:
        console.print("[dim]No background operation running right now (downloads, "
                      "indexing, media, a scheduled job run; a chat reply is not "
                      "listed here).[/dim]")
        return
    now = (payload or {}).get("now")
    console.print("[bold]activity[/bold]")
    cancellable = False
    for op in ops:
        label = op.get("label") or op.get("kind") or "operation"
        pct = op.get("pct")
        # Absent, not zero: an operation that has not reported progress is at
        # an UNKNOWN percentage, so nothing is printed.
        pct_s = f"  {pct:.0f}%" if isinstance(pct, (int, float)) else ""
        # Age against the SERVER's clock, never this machine's: the two can
        # disagree.
        age = ""
        if isinstance(now, (int, float)) and isinstance(op.get("created_at"), (int, float)):
            age = _fmt_age(now - op["created_at"])
        age_s = f"  [dim]{age}[/dim]" if age else ""
        status = op.get("status") or "?"
        # `colour` comes from a fixed whitelist and forms the tag name, so it
        # is not escaped; `status` is shown as text below and is not guaranteed
        # to be one of the four known values, so it is escaped there.
        colour = {"running": "cyan", "done": "green",
                  "failed": "red", "cancelled": "yellow"}.get(status, "white")
        # Job ids are 12 hex chars, short enough to print whole and type.
        op_id = op.get("id")
        id_s = f"  [dim]{escape(str(op_id))}[/dim]" if op_id else ""
        if op.get("cancellable") and op_id:
            cancellable = True
        status_s = escape("queued" if status == "running" and op.get("phase") == "queued"
                          else str(status))
        console.print(f"  [{colour}]{status_s:<9}[/{colour}] {escape(str(label))}{pct_s}{age_s}{id_s}")
    if cancellable:
        console.print("[dim]Cancel one with[/dim] localm cancel <id>")


def _print_more_servers(instances, home, root, entry) -> None:
    """Name the other live servers for *root* besides *entry*, if any."""
    from rich.markup import escape

    others = [e for e in instances.live_entries(home, root)
              if e.get("instance_id") != entry.get("instance_id")]
    if not others:
        return
    ids = ", ".join(escape(str(e.get("instance_id", ""))[:8]) for e in others)
    console.print(f"[yellow]![/yellow]  {len(others) + 1} servers serve this directory; "
                  f"commands here use {escape(str(entry.get('instance_id', ''))[:8])}, "
                  f"the first one started. Also running: {ids}")
    console.print("[dim]See[/dim] localm ps  [dim]and stop one with[/dim]  localm stop <id>")


@main.command("status")
@click.option("--project", default=None, type=click.Path(file_okay=False),
              help="Check this directory instead of the current one.")
def status_cmd(project):
    """Show the localm server serving this directory, and what it is doing."""
    from rich.markup import escape

    from localm import instances
    from localm.config import home_dir
    root = instances.resolve_root_dir(override=project)
    entry = instances.find_attachable(home_dir(), root)
    if entry is None:
        console.print(f"[dim]No localm server is serving[/dim] {escape(root)}")
        console.print("[dim]Start one with[/dim] localm gui  [dim]or[/dim]"
                      "  localm serve <model>")
        return
    scheme = entry.get("scheme", "http")
    console.print(f"  [bold]directory[/bold]  {escape(root)}")
    # show_url() already escapes its own argument.
    console.print("  [bold]address  [/bold]  "
                  + show_url(f"{scheme}://"
                             f"{url_host(entry.get('host') or '127.0.0.1')}"
                             f":{entry.get('port')}"))
    console.print(f"  [bold]surface  [/bold]  {escape(str(entry.get('mode')))}")
    console.print(f"  [bold]pid      [/bold]  {entry.get('pid')}")
    console.print(f"  [bold]version  [/bold]  {escape(str(entry.get('version')))}")
    # The one place a terminal can learn what a running server is actually
    # doing; everything above is read from the on-disk instance registry and is
    # fixed at process start. Printed last so the identity block still renders
    # when the server cannot be reached.
    _print_more_servers(instances, home_dir(), root, entry)
    _print_activity(scheme, entry.get("port"), entry.get("token"),
                    entry.get("host"))
    console.print()
    console.print("[dim]Stop it with[/dim] localm stop")




def _match_operation(ops, wanted: str):
    """The one operation whose id is *wanted* or starts with it.

    Returns ``(op, error)``; exactly one is None. Prefix matching mirrors
    ``localm stop``, which takes an instance-id prefix. An AMBIGUOUS prefix is
    an error, never a silent pick of the first match.
    """
    exact = [o for o in ops if str(o.get("id") or "") == wanted]
    if exact:
        return exact[0], None
    hits = [o for o in ops if str(o.get("id") or "").startswith(wanted)]
    if not hits:
        return None, "none"
    if len(hits) > 1:
        return None, "ambiguous"
    return hits[0], None


@main.command("cancel")
@click.argument("operation_id")
def cancel_cmd(operation_id):
    """Cancel one operation a running localm server is doing.

    Pass an id from `localm status` (a unique prefix is enough). This is the
    same cancel the GUI's activity list offers: a model pull's subprocess is
    ended, and an in-process job (a RAG re-embed, a media generation) is asked
    to stop at its next checkpoint.

    A scheduled job's run is listed while the server executes it: cancelling it
    stops that run. The job and its schedule stay; manage them with
    `localm job`.
    """
    from rich.markup import escape

    server = running_server()
    if server is None:
        no_server_message("cancelling an operation")
        sys.exit(1)
    url, headers = server

    # Resolve the id against what the server says it is doing, BEFORE posting:
    # that is what lets a prefix work.
    state, payload = server_call(url, headers, "GET", "/api/activity", timeout=10)
    if state != "ok":
        report_server_failure(state, payload, "ask the server what it is doing")
        sys.exit(1)
    ops = (payload or {}).get("operations") or []
    op, err = _match_operation(ops, operation_id)
    if err == "ambiguous":
        console.print(f"[red]{escape(repr(operation_id))} matches more than one operation "
                      "- be more specific:[/red]")
        for o in ops:
            if str(o.get("id") or "").startswith(operation_id):
                console.print(f"  {escape(str(o.get('id')))}  "
                              f"{escape(str(o.get('label') or o.get('kind')))}")
        sys.exit(1)
    if err == "none":
        console.print(f"[red]No operation matches[/red] {escape(repr(operation_id))}")
        console.print("[dim]See[/dim] localm status [dim]for what this server is "
                      "doing. Finished operations are forgotten after a while.[/dim]")
        sys.exit(1)
    if not op.get("cancellable"):
        console.print(f"[dim]{escape(str(op.get('id')))} is not running (status: "
                      f"{escape(str(op.get('status') or '?'))}) - nothing to cancel.[/dim]")
        return

    # not_found="missing": a 404 HERE means the job is gone (finished and
    # evicted between the read above and this POST), not that the server has no
    # cancel route.
    state, payload = server_call(url, headers, "POST",
                                 f"/api/jobs/{op['id']}/cancel", timeout=30,
                                 not_found="missing")
    if state != "ok":
        report_server_failure(state, payload, "cancel that operation")
        sys.exit(1)
    label = op.get("label") or op.get("kind") or "operation"
    # "cancelling", not "cancelled": the server sets a cooperative flag and
    # terminates any subprocess, and an in-process job stops at its next
    # checkpoint.
    console.print(f"[green]Cancelling[/green] {escape(str(label))} "
                  f"[dim]({escape(str(op['id']))})[/dim]")
    console.print("[dim]Confirm with[/dim] localm status")


def _stdin_is_terminal() -> bool:
    """Whether a person can answer a prompt: input is a terminal, on Windows a
    console, which the NUL device is not."""
    from localm.bugreport import stdin_is_interactive
    return stdin_is_interactive()


@main.command("config", context_settings={"ignore_unknown_options": True})
@click.argument("key")
@click.argument("value", required=False)
def config_cmd(key, value):
    """Set a persistent configuration value.

    A saved token or API key can be given without a value: localm then asks for
    it without showing what you type, so it stays out of your shell history. An
    empty value ("") removes it.

    \b
    Examples:
      localm config n_gpu_layers 99
      localm config n_ctx 8192
      localm config temperature 0.7
      localm config main_gpu_index 1
      localm config hf_token hf_xxx
      localm config anthropic_api_key
    """
    from rich.markup import escape

    from localm.coder_started import stop_unasked_change
    from localm.config import ConfigUnreadable
    from localm.model_source_credentials import CREDENTIAL_KEYS, set_credentials
    from localm.sampler_values import SAVED_DEFAULTS
    from localm.settings_schema import validate_update

    from .samplers import saved_note
    if value is not None or key in CREDENTIAL_KEYS:
        stop_unasked_change()
    # Tokens and API keys are not config.json keys (see settings_schema.py's
    # comment above their SettingField entries): route them to their own
    # owner-only file instead of validate_update/update_config, and never echo
    # the value back.
    if key in CREDENTIAL_KEYS:
        if value is None:
            if not _stdin_is_terminal():
                raise click.UsageError(
                    f"Give a value for {key}, or run this in a terminal to be "
                    "asked for it.")
            value = click.prompt(key, hide_input=True)
        try:
            warnings = set_credentials({key: value})
        except (ValueError, ConfigUnreadable) as e:
            raise click.ClickException(str(e)) from e
        action = "cleared" if not value.strip() else "updated"
        console.print(f"[green]✓[/green] {escape(str(key))} {action}")
        for warning in warnings:
            console.print(f"[yellow]{escape(warning)}[/yellow]")
        return
    from localm.plugins.coder import model_settings
    if value is None and key in model_settings.KEYS:
        _pick_provider_model(key)
        return
    if value is None:
        raise click.UsageError("Missing argument 'VALUE'.")
    try:
        validated = validate_update({key: value})
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    if key in model_settings.KEYS:
        refusal, unchecked = model_settings.check_saved(validated)
        if refusal:
            raise click.ClickException(refusal)
        for line in unchecked:
            console.print(f"[yellow]{escape(line)}[/yellow]")
    if validated.get("require_auth") is True:
        from localm.auth import require_auth_refusal
        refusal = require_auth_refusal()
        if refusal:
            raise click.ClickException(refusal)
    if str(validated.get("embedding_model") or "").strip():
        from localm.inference.embedder import embedding_model_refusal
        refusal = embedding_model_refusal(str(validated["embedding_model"]))
        if refusal:
            raise click.ClickException(refusal)
    # update_config() is the atomic read-modify-write helper; a bare
    # load_config()/save_config() pair has an unlocked window where a
    # concurrent config write can be silently lost.
    from localm.config import NameLeftInBackup, load_config
    from localm.gpu_choice import given
    from localm.media import comfy_own
    before = load_config()
    refusal, link = comfy_own.try_choice(before, {**before, **validated})
    if refusal:
        raise click.ClickException(refusal)

    def change(cfg: dict) -> None:
        cfg.update(validated)
        if key in ("main_gpu_index", "gpu_split_indices"):
            given(cfg)
    try:
        update_config(change)
    except ConfigUnreadable as e:
        comfy_own.after_save({**before, **validated}, before)
        raise click.ClickException(str(e)) from e
    except NameLeftInBackup as e:
        console.print(f"[yellow]{escape(str(e))}[/yellow]")
    # `key` only reaches here after validate_update() proved it is one of
    # DEFAULT_CONFIG's own keys, and is escaped anyway; `value` (a free-text
    # setting like mdns_name) has no such guarantee.
    shown = _without_credentials(key, validated[key])
    console.print(f"[green]✓[/green] {escape(str(key))} = {escape(str(shown))}")
    for line in (link or comfy_own.after_save(before, load_config())).lines():
        console.print(f"[yellow]{escape(line)}[/yellow]")
    if key in SAVED_DEFAULTS:
        note = saved_note(key)
        if note:
            console.print(f"[yellow]{escape(note)}[/yellow]")


def _pick_provider_model(key: str) -> None:
    """``localm config <model setting>`` without a value: pick from the
    provider's list at a terminal."""
    from localm.netpolicy import NetworkPolicyError
    from localm.plugins.coder import model_settings
    from localm.remotegate import OffMachineModelRefused
    if not _stdin_is_terminal():
        raise click.UsageError(
            f"Give a value for {key}, or run this in a terminal to pick from "
            "the list.")
    try:
        picked = model_settings.pick(key)
    except (model_settings.NoKey, OffMachineModelRefused, NetworkPolicyError) as e:
        raise click.ClickException(str(e)) from e
    if not picked:
        console.print("Nothing changed.")
        return
    from rich.markup import escape

    from localm.config import load_config
    if load_config().get(key) != picked:
        raise click.ClickException(f"{key} was not saved.")
    console.print(f"[green]✓[/green] {escape(key)} = {escape(picked)}")


@main.command("gpus")
def gpus_cmd():
    """List detected GPUs, the configured main GPU index, and any GPU split.

    On a multi-GPU system a GGUF chat model spreads over every GPU.
    main_gpu_index makes one GPU the only one localm uses, for everything
    ("" goes back to all). Pick one from this list, then:

    \b
      localm config main_gpu_index <index>

    A model too large for one card can instead be split across 2+ GPUs:

    \b
      localm config gpu_split_indices 0,1
    """
    from rich.markup import escape

    from . import missing_cards
    from .. import discover, gpu_usage

    for line in missing_cards.lines():
        console.print(f"[yellow]![/yellow]  {escape(line)}")
    cfg = localm_config.load_config()
    # main_gpu_index/gpu_split_indices are schema-validated to an int / list of
    # ints, so `configured`/`split` below are numeric and printed unescaped: an
    # int or a list of ints cannot start a "[...]" span with the letter, #, @ or
    # backslash Rich's tag parser requires.
    configured = cfg.get("main_gpu_index")
    split = cfg.get("gpu_split_indices") or []
    # A one-shot CLI waits out a slow COLD GPU driver init (the first
    # torch.cuda / HIP call) rather than reporting it as "no GPU". The
    # cold-init-tolerant deadline is passed explicitly so it survives a change
    # to the default. The status tells a genuine empty result apart from a
    # timeout, so the message never blames "no torch" for a probe that had not
    # finished.
    # A Vulkan or SYCL runtime numbers the GPUs itself, so its own list is shown.
    status = discover.GPU_PROBE_OK
    gpus = (discover.native_gpu_devices()
            if discover._native_gpu_index_space_is_opaque() else None)
    if gpus is None:
        gpus, status = discover.list_gpus(
            deadline=discover._GPU_PROBE_CLI_DEADLINE, return_status=True)
    if not gpus:
        if status == discover.GPU_PROBE_OK:
            console.print("[dim]No GPUs detected (or VRAM detection is unavailable - "
                          "no torch, no nvidia-smi, no GPU driver files).[/dim]")
        else:
            console.print(
                "[yellow]GPU detection timed out[/yellow] before the driver "
                "responded (a cold GPU driver can take several seconds to "
                "initialize on first use). Run [cyan]localm gpus[/cyan] again - "
                "the driver is usually warm on a second try.")
        return
    # In nvidia-smi's own numbering the saved numbers cannot be paired with a card.
    unmatched = any(discover._own_numbering(g) for g in gpus)
    for g in gpus:
        markers = []
        if not unmatched and g["index"] == configured:
            markers.append("[green](configured)[/green]")
        if not unmatched and g["index"] in split:
            markers.append("[cyan](split)[/cyan]")
        marker = "  " + " ".join(markers) if markers else ""
        free = g.get("free")
        # Trustworthy only when THIS reading is both fresh and device-global,
        # the same two-part definition sysstats._vram_reading_trusted() applies:
        #   * fresh - status == GPU_PROBE_OK. list_gpus() can return a non-empty
        #     `gpus` that is really a served LAST-KNOWN-GOOD value from an
        #     EARLIER successful probe when THIS call timed out, was busy or was
        #     inconclusive.
        #   * device-global - not PROCESS-scoped, and not an untagged reading on
        #     a platform blind to other processes' VRAM (Windows + AMD
        #     ROCm/HIP), where a process-scoped free counts only this process's
        #     own allocations.
        untrusted = isinstance(free, int) and (
            status != discover.GPU_PROBE_OK
            or g.get("free_scope") == discover.FREE_SCOPE_PROCESS
            or (g.get("free_scope") != discover.FREE_SCOPE_DEVICE
                and gpu_usage.raw_reading_is_process_scoped()))
        # An untrusted free figure is not printed at all: the line shows the
        # total only, with a note in place of the figure.
        if isinstance(free, int) and not untrusted:
            free_s = f"{free / 1024**3:.1f} GB free / "
            note = ""
        else:
            free_s = ""
            note = ("  [yellow](free VRAM reading unavailable on this "
                    "platform)[/yellow]" if untrusted else "")
        # g['name'] is a driver/OS-reported device description, so it is
        # escaped.
        name_s = escape(str(g.get("name") or "?"))
        total_s = f"{g['total'] / 1024**3:.1f} GB total" if g.get("total") else ""
        console.print(
            f"  [cyan]{g['index']}[/cyan]  {name_s:<30} "
            f"{free_s}{total_s}{marker}{note}")
    if unmatched:
        console.print(
            f"[yellow]![/yellow]  {discover._own_numbering_text(gpus)}, "
            "so these may not be the numbers main_gpu_index and "
            "gpu_split_indices use. Run [cyan]localm gpus[/cyan] again before "
            "choosing a GPU.")
    elif configured is not None and not any(g["index"] == configured for g in gpus):
        console.print(
            f"[yellow]![/yellow]  configured main_gpu_index={configured} does not "
            "match any GPU detected right now; no model is loaded on another one.")
    if not unmatched and split and not all(any(g["index"] == idx for g in gpus)
                                           for idx in split):
        console.print(
            f"[yellow]![/yellow]  configured gpu_split_indices={split} references a "
            "GPU not detected right now; that device is dropped from the split.")
    for line in discover.left_out_sentences():
        console.print(f"[yellow]![/yellow]  {escape(line)}")
    console.print("\n[dim]Set the main GPU:  localm config main_gpu_index <index>[/dim]")
    console.print("[dim]Split across GPUs:  localm config gpu_split_indices 0,1[/dim]")


@main.command("unload")
@click.argument("model", required=False, shell_complete=_complete_model_name)
@click.option("--force", is_flag=True,
              help="Stop requests still running on a busy model (the reply "
                   "being written is cut off) and unload it.")
def unload_cmd(model, force):
    """Unload the currently loaded model(s) from a running localm server.

    With no MODEL, unloads everything - frees the GPU for another task, the
    same as the GUI's "Unload all". With MODEL, unloads only that one,
    leaving any other loaded models running.

    A model still busy with a request is left loaded and the command exits 1;
    --force stops its requests and unloads it.

    Talks to the server already serving this directory (see `localm status`);
    set LOCALM_URL to target a different instance, and LOCALM_API_KEY if it
    requires one.
    """

    import requests
    from rich.markup import escape

    from .. import instances, tls
    from ..auth import resolve_bearer_headers
    from ..localm_url import env_root, registry_token

    url = env_root()
    entry = None
    if not url:
        entry = instances.find_attachable(HOME_DIR, instances.resolve_root_dir())
        if entry is None:
            console.print("[red]No running localm server found for this directory.[/red]")
            console.print("[dim]Start one with[/dim] localm gui  [dim]or[/dim]  "
                          "localm serve <model>")
            console.print("[dim]Or set LOCALM_URL to target a different instance.[/dim]")
            sys.exit(1)
        scheme = entry.get("scheme", "http")
        url = f"{scheme}://{url_host(self_connect_host(entry.get('host')))}:{entry.get('port')}"

    # Owner key (env, else persisted auth.key) wins; else the instance's own
    # attach token (0600 per-instance registry file), which the open-mode
    # management gate accepts in place of a key: the discovered entry's, or for
    # a LOCALM_URL override the registry entry at exactly that address.
    headers = resolve_bearer_headers(
        entry.get("token") if entry is not None else registry_token(url))

    from ..credential_redirects import CredentialRedirectRefused
    from ..http_ssl import send
    try:
        params = {}
        if model:
            params["model"] = model
        if force:
            params["force"] = "true"
        resp = send("POST", f"{url}/v1/models/unload", headers=headers,
                    params=params or None,
                    timeout=180, verify=tls.requests_verify(url))
    except CredentialRedirectRefused as e:
        console.print(f"[red]The server refused the unload:[/red] {escape(str(e))}")
        sys.exit(1)
    except requests.RequestException as e:
        # show_url() already escapes its own argument; only `e` needs it here.
        console.print(f"[red]Could not reach {show_url(url)}:[/red] {escape(str(e))}")
        sys.exit(1)

    if resp.status_code == 401:
        console.print("[red]Unauthorized.[/red] Set LOCALM_API_KEY to the server's key.")
        sys.exit(1)
    if not resp.ok:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            pass
        console.print(f"[red]Unload failed ({resp.status_code}):[/red] "
                      f"{escape(str(detail or resp.text))}")
        sys.exit(1)

    from ..jsonreply import response_json
    try:
        data = response_json(resp)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        console.print("[red]The server answered, but its reply was not valid JSON, "
                      "so it is unknown whether the model was unloaded.[/red]")
        sys.exit(1)
    if data.get("status") == "already_unloaded":
        # A targeted unload on a registered-but-not-loaded model is an
        # idempotent no-op success, reported as such rather than as an unload.
        if not model:
            console.print("[dim]Nothing was loaded.[/dim]")
            return
        console.print(f"[dim]'{escape(str(data.get('model', model)))}' was not "
                      "loaded - nothing to do.[/dim]")
        return
    if data.get("status") == "confirm_required":
        # The model is still busy with a request and stays loaded.
        busy = escape(str(data.get("model") or model))
        detail = data.get("detail")
        console.print(f"[yellow]'{busy}' is busy with a running request and was "
                      "not unloaded.[/yellow]")
        if detail:
            console.print(f"  {escape(str(detail))}")
        console.print("Try again when it finishes, or re-run with "
                      "[bold]--force[/bold] to stop it and unload it.")
        sys.exit(1)
    skipped = [str(s) for s in (data.get("skipped_in_use") or [])]
    left = data.get("media_left_running")
    left = left if isinstance(left, dict) else {}

    def _print_left_loaded() -> None:
        for name in skipped:
            why = ("could not be stopped (see the server log)"
                   if left.get(name) == "failed" else "is still in use")
            console.print(f"[yellow]{escape(name)} {why} and was left loaded.[/yellow]")

    if data.get("status") == "in_use":
        if skipped:
            _print_left_loaded()
            console.print("Try again when it finishes"
                          + (", or re-run with [bold]--force[/bold]."
                             if data.get("confirm_required") and not force else "."))
        else:
            console.print(f"[yellow]'{escape(str(data.get('model', model)))}' is in use "
                          "by a running request and was not unloaded.[/yellow] Try "
                          "again when it finishes"
                          + (", or re-run with [bold]--force[/bold]." if not force
                             else "."))
        sys.exit(1)
    unloaded = data.get("unloaded_models")
    if unloaded is None:
        unloaded = [data["model"]] if data.get("model") not in (None, "none") else []
    else:
        # unload-all's unloaded_models lists only chat engines; the other models
        # and media runtimes are listed in unloaded_other (an older server
        # reports only embedder_unloaded).
        unloaded = list(unloaded)
        other = data.get("unloaded_other")
        if isinstance(other, list):
            unloaded.extend(other)
        elif data.get("embedder_unloaded"):
            unloaded.append("embedding model")
    if not unloaded:
        console.print("[dim]Nothing was loaded.[/dim]")
    else:
        # unloaded holds server-reported names and kinds, so they are escaped.
        console.print(f"[green]✓[/green] unloaded: "
                      f"{', '.join(escape(str(u)) for u in unloaded)}")
    _print_left_loaded()


def _restarted_as(instances, entry: dict, entries: list) -> Optional[str]:
    """The instance id *entry*'s process serves now, when it restarted in place:
    its port answers /whoami as another registered instance with the same pid.
    None otherwise, including when nothing answers."""
    port = entry.get("port")
    if not port:
        return None
    try:
        data = instances.fetch_any_whoami(entry.get("scheme", "http"), int(port),
                                          2.0, entry.get("host"))
    except Exception:
        return None
    answering = (data or {}).get("instance_id")
    if not answering or answering == entry.get("instance_id"):
        return None
    for other in entries:
        if (other.get("instance_id") == answering
                and other.get("pid") == entry.get("pid")):
            return str(answering)
    return None


def _end_waiting_start(who: dict, timeout: float) -> bool:
    """End the process *who* (``{"pid", "identity"}``) of a restart that is still starting,
    and every process below it: a start that repairs itself runs the repair as a child.
    Returns whether the process ended."""
    import psutil

    from .. import instances
    try:
        below = psutil.Process(int(who["pid"])).children(recursive=True)
    except psutil.Error:
        below = []
    stopped = instances.kill_pid(int(who["pid"]), timeout=timeout, start_identity=who["identity"])
    for child in below if stopped else []:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as e:
            logger.warning("stop: process %s below the stopped start could not be ended: %s",
                           child.pid, e)
    return stopped


@main.command("stop")
@click.argument("instance_id", required=False)
@click.option("--all", "stop_all", is_flag=True,
              help="Stop every running localm instance.")
@click.option("--timeout", default=None, type=float,
              help="Seconds to wait for a clean shutdown before forcing the "
                   "process to end. [default: 10, and up to 12 more while a private "
                   "image, music or video generation is ended]")
def stop_cmd(instance_id, stop_all, timeout):
    """Stop a running localm server.

    With no argument, stops the instance serving the current directory (see
    `localm status`); when several serve it, lists them and stops none. Pass
    an ID or ID prefix (as shown by `localm ps`) to stop a specific instance,
    or --all to stop every running one.

    An ID or ID prefix also finds a server started with `--isolated`, which
    `localm ps`, no argument and --all never list or stop; its ID is printed
    when it starts.

    Requests the same clean shutdown the GUI's Settings page uses (model
    unloaded, then the process exits), with the API key when one is set and
    otherwise the instance's own local token. If the server refuses the
    request or does not confirm within --timeout, `stop` ends the process
    directly instead.

    While the server's app window is still saving a file, a terminal is asked
    whether to wait for it or quit anyway; without a terminal the file is
    waited for up to --timeout and then cancelled. A save that fails while
    waiting leaves the server running.
    """
    import time

    import requests
    from rich.markup import escape

    from .. import instances, tls
    from ..auth import resolve_bearer_headers
    from ..config import home_dir
    from .saving import may_stop

    if instance_id and stop_all:
        console.print("[red]Pass either an instance id or --all, not both.[/red]")
        sys.exit(1)

    home = home_dir()
    from .. import bugreport, restart_record
    crash_dir = bugreport._crash_dir(home=home)
    # A server a restart is still starting has no registry entry of its own yet.
    here = None if instance_id or stop_all else instances._canon(instances.resolve_root_dir())
    starting = [data for data in restart_record.records(crash_dir)
                if stop_all
                or (instance_id and str(data.get("instance_id", "")).startswith(instance_id))
                or (here is not None and instances._canon(data.get("root_dir", "")) == here)]
    any_failed = False
    for found in starting:
        short = str(found.get("instance_id", ""))[:8]
        # The record first: nothing starts it again once it is gone, and a new process
        # that has not read it yet ends when it finds it gone. What it held when it was
        # deleted names the new process.
        taken = restart_record.cancel(crash_dir, [found.get("instance_id")])
        data = taken[0] if taken else found
        successor, who = data.get("successor"), restart_record.running(data)
        if who is None and successor and instances.pid_alive(int(successor.get("pid") or -1)):
            console.print(f"[red]{escape(short)}:[/red] its new process (pid {successor.get('pid')}) "
                          f"cannot be identified; close it from its own window or terminal.")
            any_failed = True
        elif who is None or _end_waiting_start(
                who, instances.STOP_TIMEOUT_S if timeout is None else timeout):
            console.print(f"[green]stopped[/green]  {escape(short)}  a restart that was still "
                          f"starting")
        else:
            console.print(f"[red]{escape(short)}:[/red] could not confirm it stopped "
                          f"(pid {who['pid'] if who else '?'})")
            any_failed = True
    # Removes only entries whose process is gone; the loop below reports
    # and removes stale ones.
    instances.reap_stale(
        home, is_alive=lambda e: instances.entry_process_state(e)[0] != "gone")
    entries = instances.list_entries(home)

    if starting and not stop_all:
        if instance_id:
            alone = not any(str(e.get("instance_id", "")).startswith(instance_id) for e in entries)
        else:
            alone = instances.find_attachable(home, instances.resolve_root_dir()) is None
        if alone:
            sys.exit(1 if any_failed else 0)

    if stop_all:
        targets = entries
        if not targets and starting:
            sys.exit(1 if any_failed else 0)
        if not targets:
            console.print("[dim]No running localm instances.[/dim]")
            return
    elif instance_id:
        targets = [e for e in entries
                   if str(e.get("instance_id", "")).startswith(instance_id)]
        targets += [
            {**m, "_path": str(instances.hold_marker_path(home, m["instance_id"])),
             "root_dir": m.get("root_dir") or "isolated server"}
            for m in instances.list_hold_markers(home)
            if str(m.get("instance_id", "")).startswith(instance_id)]
        if not targets:
            console.print(f"[red]No running instance matches[/red] {escape(repr(instance_id))}")
            console.print("[dim]See[/dim] localm ps [dim]for the running instances.[/dim]")
            sys.exit(1)
        if len(targets) > 1:
            console.print(f"[red]{escape(repr(instance_id))} matches {len(targets)} instances "
                          f"- be more specific:[/red]")
            for e in targets:
                console.print(f"  {escape(str(e.get('instance_id', ''))[:8])}  "
                              f"{escape(str(e.get('root_dir', '')))}")
            sys.exit(1)
    else:
        root = instances.resolve_root_dir()
        for e in entries:
            if instances._canon(e.get("root_dir", "")) != instances._canon(root):
                continue
            state, reason = instances.entry_process_state(e)
            if state == "stale":
                if e.get("_path"):
                    instances.unregister_instance(e["_path"])
                console.print(f"[yellow]{escape(str(e.get('instance_id', ''))[:8])}:"
                              f"[/yellow] this entry was stale: {escape(reason)} "
                              f"Removed the entry and stopped nothing.")
        entry = instances.find_attachable(home, root)
        if entry is None:
            console.print(f"[dim]No localm server is serving[/dim] {escape(root)}")
            console.print("[dim]Pass an id (see[/dim] localm ps[dim]) or --all.[/dim]")
            sys.exit(1)
        live = [entry] + [e for e in instances.live_entries(home, root)
                          if e.get("instance_id") != entry.get("instance_id")]
        if len(live) > 1:
            console.print(f"[red]{len(live)} servers serve {escape(root)} - pass the id "
                          f"of the one to stop, or --all:[/red]")
            for e in live:
                console.print(f"  {escape(str(e.get('instance_id', ''))[:8])}  "
                              f"{escape(str(e.get('mode', '?')))}  port {e.get('port', '?')}")
            sys.exit(1)
        targets = [entry]

    for entry in targets:
        iid = str(entry.get("instance_id", ""))[:8]
        root = entry.get("root_dir", "")
        pid = entry.get("pid")
        scheme = entry.get("scheme", "http")
        dial = self_connect_host(entry.get("host"))
        url = f"{scheme}://{url_host(dial)}:{entry.get('port')}"

        # --all / an id prefix can span several instances, each with its OWN
        # attach token, so the open-mode fallback is resolved inside the loop.
        # The owner key, if any, is process-wide and resolve_bearer_headers
        # re-reads it identically each time.
        headers = resolve_bearer_headers(entry.get("token"))

        stopped = False
        graceful_denied = False
        replaced_by = _restarted_as(instances, entry, entries) if is_own_address(dial) else None
        if replaced_by is not None:
            path = entry.get("_path")
            if path:
                instances.unregister_instance(path)
            console.print(f"[yellow]{escape(iid)}:[/yellow] this entry is left over "
                          f"from a restart; the process now serves instance "
                          f"{escape(replaced_by[:8])}. Removed the entry and "
                          f"stopped nothing.")
            continue
        state, reason = instances.entry_process_state(entry)
        if state == "stale":
            path = entry.get("_path")
            if path:
                instances.unregister_instance(path)
            console.print(f"[yellow]{escape(iid)}:[/yellow] this entry was stale: "
                          f"{escape(reason)} Removed the entry and stopped nothing.")
            continue
        # A stop by a person: a restart under way does not start it again.
        restart_record.cancel(crash_dir, [entry.get("instance_id")], [pid])
        # The shutdown request is sent only to a server whose /whoami names
        # this entry's instance id.
        verified = is_own_address(dial) and instances.default_probe(entry, timeout=2.0)
        if is_own_address(dial) and not verified:
            logger.debug("stop: %s does not answer /whoami as instance %s; not "
                         "sending a shutdown request", url, entry.get("instance_id"))
        if verified and not may_stop(url, headers, tls.requests_verify(url), timeout,
                                     instances.STOP_TIMEOUT_S, console,
                                     lambda pid=pid: not instances.pid_alive(int(pid or -1))):
            any_failed = True
            continue
        if verified:
            try:
                resp = requests.post(f"{url}/v1/server/shutdown", headers=headers,
                                     timeout=5, verify=tls.requests_verify(url),
                                     allow_redirects=False, **direct(url))
                if resp.status_code in (401, 403):
                    # The server refused the credential. Fall back to ending
                    # the process directly.
                    graceful_denied = True
                elif resp.status_code == 200:
                    deadline = time.monotonic() + (
                        instances.shutdown_wait(resp) if timeout is None else timeout)
                    while time.monotonic() < deadline and not stopped:
                        if not instances.pid_alive(int(pid or -1)):
                            stopped = True
                        else:
                            time.sleep(0.25)
            except requests.RequestException:
                pass  # server unreachable (hung / already gone) - fall through to a direct kill
        elif not is_own_address(dial):
            logger.warning(
                "stop: registry entry's host %r is not an address this "
                "machine holds; not dialing it", entry.get("host"))

        if not stopped:
            state, reason = instances.entry_process_state(entry)
            if state == "stale":
                path = entry.get("_path")
                if path:
                    instances.unregister_instance(path)
                console.print(f"[yellow]{escape(iid)}:[/yellow] this entry was "
                              f"stale: {escape(reason)} Removed the entry and "
                              f"stopped nothing.")
                continue
            if state == "unknown":
                console.print(f"[red]{escape(iid)}:[/red] did not end pid {pid}: "
                              f"{escape(reason)} If that server is still running, "
                              f"close it from its own window or terminal. If it is "
                              f"not, delete its entry file "
                              f"{escape(str(entry.get('_path') or ''))}.")
                any_failed = True
                continue
            if graceful_denied and state == "same":
                console.print(f"[dim]{escape(iid)}:[/dim] server refused the "
                              f"shutdown request (set LOCALM_API_KEY to its key for "
                              f"a clean model-unload shutdown) - ending the process "
                              f"directly.")
            if state == "gone":
                stopped = True
            else:
                stopped = instances.kill_pid(
                    int(pid or -1),
                    timeout=instances.STOP_TIMEOUT_S if timeout is None else timeout,
                    start_identity=entry.get("start_identity"))
            if stopped:
                # A direct kill bypasses the server's own clean-shutdown path
                # (_do_shutdown), which normally clears the crash marker, so it
                # is cleared here instead. Only after confirming the process is
                # actually gone: a still-running process must keep its marker.
                try:
                    from localm import bugreport
                    bugreport.disarm_crash_guard(
                        home, instance_id=entry.get("instance_id"))
                except Exception:
                    pass

        path = entry.get("_path")
        if path:
            instances.unregister_instance(path)

        if stopped:
            console.print(f"[green]stopped[/green]  {escape(iid)}  {escape(root)}")
        else:
            console.print(f"[red]{escape(iid)}:[/red] could not confirm it "
                          f"stopped (pid {pid})")
            any_failed = True

    if any_failed:
        sys.exit(1)
