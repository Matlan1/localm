# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prompt and lyric conditioning of ACE-Step v1."""

import contextlib
import re

from . import V1Error
from .constants import MAX_LYRIC_TOKENS, TRAINING_LANGUAGES

_identifier = None


@contextlib.contextmanager
def weak_queries(modules):
    """Scale the second batch row of each module's output by 0.01 while active."""
    def weaken(module, args, output):
        output[1:] *= 0.01
        return output

    handles = []
    try:
        for module in modules:
            handles.append(module.register_forward_hook(weaken))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _identify(words: str) -> str:
    """The training language py3langid picks for *words*."""
    global _identifier
    try:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier
    except ImportError as e:
        raise V1Error("ACE-Step v1 lyrics need the py3langid package to pick the lyrics' "
                      "language; install the Hugging Face extras of localm") from e
    if _identifier is None:
        _identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        _identifier.set_languages(list(TRAINING_LANGUAGES))
    return _identifier.classify(words)[0]


def language_of(lyrics: str) -> str:
    """``zxx`` when *lyrics* has no words outside [section] tags, else the identified language."""
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    return _identify(words) if words else "zxx"


def lyric_ids(tokenizer, lyrics: str) -> list:
    """Token ids of *lyrics* as the model was trained: a start id, each line tagged with
    its language and closed by id 2, spaces as ``[SPACE]``. Blank lyrics give ``[0]``;
    Chinese lines are converted to pinyin with tone numbers."""
    if not lyrics.strip():
        return [0]
    language = language_of(lyrics)
    ids = [261]
    for line in lyrics.split("\n"):
        line = line.strip().lower().replace('"', "")
        if line:
            lang = "en" if line.startswith("[") or language == "zxx" else language
            if re.search(r"[一-鿿]", line) and lang != "ja":
                try:
                    from pypinyin import Style, lazy_pinyin
                except ImportError as e:
                    raise V1Error("ACE-Step v1 needs the pypinyin package for Chinese lyrics; "
                                  "install the Hugging Face extras of localm") from e
                line = "".join(lazy_pinyin(line, style=Style.TONE3, neutral_tone_with_five=True))
                lang = "zh-cn"
            elif lang == "zh":
                lang = "en"
            ids.extend(tokenizer.encode(f"[{lang}]" + re.sub(r"\s+", "[SPACE]", line)).ids)
        ids.append(2)
    if len(ids) > MAX_LYRIC_TOKENS:
        raise V1Error(f"The lyrics are too long for ACE-Step v1 ({len(ids)} tokens, "
                      f"at most {MAX_LYRIC_TOKENS}); shorten them")
    return ids


def encode_tags(tags: str, components, device):
    """UMT5 hidden states and attention mask of *tags*, two identical rows (the second is
    weakened for the unconditional pass)."""
    import torch

    ids = components.tokenizer.encode(tags.strip()).ids
    tokens = torch.tensor([ids], device=device).repeat(2, 1)
    attention = torch.ones_like(tokens)
    encoder = components.umt5
    blocks = encoder.encoder.block
    with weak_queries([blocks[i].layer[0].SelfAttention.q for i in (8, 9)]):
        hidden = encoder(input_ids=tokens, attention_mask=attention).last_hidden_state
    return hidden, attention


def condition(components, tags: str, lyrics: str, device, lyrics_strength: float = 1.0):
    """Conditioning for the transformer: ``(hidden, mask)`` for *tags* and *lyrics*, with
    the lyric part of the hidden states scaled by *lyrics_strength*."""
    import torch

    hidden, attention = encode_tags(tags, components, device)
    ids = torch.tensor([lyric_ids(components.lyric_tokenizer, lyrics)], device=device).repeat(2, 1)
    mask = torch.full_like(ids, int(bool(lyrics.strip())))
    layers = components.dit.lyric_encoder.encoders
    with weak_queries([layers[i].self_attn.linear_q for i in (4, 5)]):
        out, out_mask = components.dit.encode(hidden, attention, hidden.new_zeros(2, 512), ids, mask)
    if lyrics_strength != 1.0:
        out[:, -ids.shape[1]:] *= lyrics_strength
    return out, out_mask
