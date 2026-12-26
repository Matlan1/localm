# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prompt and lyric conditioning of ACE-Step v1."""

import contextlib
import re

from . import INSTALL_STEP, V1Error
from .constants import MAX_LYRIC_TOKENS, TRAINING_LANGUAGES

# The lyrics sent for a song given none: the structure tag ACE-Step v1 takes to make an
# instrumental.
INSTRUMENTAL_LYRICS = "[inst]"

_identifier = None
# Maps between the identifier's Norwegian label ("no") and the training tag ("nb").
_IDENTIFIER_LABELS = {"nb": "no"}
_TRAINING_LABELS = {"no": "nb"}


@contextlib.contextmanager
def weak_queries(modules, rows=slice(1, None)):
    """Scale the *rows* (by default every row after the first) of each module's output
    by 0.01 while active."""
    def weaken(module, args, output):
        output[rows] *= 0.01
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
        raise V1Error("ACE-Step v1 music with lyrics needs the Python package py3langid; "
                      + INSTALL_STEP) from e
    if _identifier is None:
        _identifier = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
        _identifier.set_languages([_IDENTIFIER_LABELS.get(l, l) for l in TRAINING_LANGUAGES])
    label = str(_identifier.classify(words)[0])
    return _TRAINING_LABELS.get(label, label)


def _words(lyrics: str) -> str:
    """*lyrics* without their [section] tags."""
    tagged, end, rest = (lyrics or "").rpartition("]")
    return (re.sub(r"\[[^\]]*\]", " ", tagged + end) + rest).strip()


def language_of(lyrics: str) -> str:
    """``zxx`` when *lyrics* has no words outside [section] tags, else the identified language."""
    words = _words(lyrics)
    return _identify(words) if words else "zxx"


def optional_modules(lyrics: str, is_importable) -> list:
    """The Python modules beyond the engine's own that *lyrics* need and *is_importable*
    does not find: py3langid when the lyrics have words, and pypinyin when a line that
    :func:`lyric_ids` converts is Chinese (which needs py3langid's answer, so it is named
    only once py3langid is there)."""
    if not _words(lyrics):
        return []
    if not is_importable("py3langid"):
        return ["py3langid"]
    language = language_of(lyrics)
    for line in lyrics.split("\n"):
        line = line.strip().lower()
        lang = "en" if line.startswith("[") or language == "zxx" else language
        if line and re.search(r"[一-鿿]", line) and lang != "ja":
            return [] if is_importable("pypinyin") else ["pypinyin"]
    return []


_lyric_tokenizer = None
_COUNTED_CHARS = 20_000         # of longer lyrics that do not fit the tokens are not counted to the end


def check_lyrics(lyrics: str) -> None:
    """Raise :class:`V1Error` when *lyrics* are longer than ``MAX_LYRIC_TOKENS`` tokens,
    counted with the vendored lyric vocabulary (no model needed)."""
    global _lyric_tokenizer
    if not (lyrics or "").strip():
        return
    if _lyric_tokenizer is None:
        from tokenizers import Tokenizer

        from .weights import VENDOR
        _lyric_tokenizer = Tokenizer.from_file(str(VENDOR / "vocab.json"))
    lyric_ids(_lyric_tokenizer, lyrics)


def lyric_ids(tokenizer, lyrics: str) -> list:
    """Token ids of *lyrics* as the model was trained: a start id, each line tagged with
    its language and closed by id 2, spaces as ``[SPACE]``. Blank lyrics give ``[0]``;
    Chinese lines are converted to pinyin with tone numbers."""
    if not lyrics.strip():
        return [0]
    language = language_of(lyrics)
    ids, knows_men = [261], False
    for line in lyrics.split("\n"):
        line = line.strip().lower().replace('"', "")
        if line:
            lang = "en" if line.startswith("[") or language == "zxx" else language
            if re.search(r"[一-鿿]", line) and lang != "ja":
                try:
                    from pypinyin import Style, lazy_pinyin, load_single_dict
                except ImportError as e:
                    raise V1Error("ACE-Step v1 music with Chinese lyrics needs the Python package "
                                  "pypinyin; " + INSTALL_STEP) from e
                # 們 is read with the neutral tone first. See test_traditional_men_keeps_the_neutral_tone.
                if not knows_men:
                    load_single_dict({ord("們"): "men,mèn,mén"})
                    knows_men = True
                line = "".join(lazy_pinyin(line, style=Style.TONE3, neutral_tone_with_five=True))
                lang = "zh-cn"
            elif lang == "zh":
                lang = "en"
            ids.extend(tokenizer.encode(f"[{lang}]" + re.sub(r"\s+", "[SPACE]", line)).ids)
        ids.append(2)
        if len(ids) > MAX_LYRIC_TOKENS and len(lyrics) > _COUNTED_CHARS:
            raise V1Error(f"The lyrics are too long for ACE-Step v1 (more than {MAX_LYRIC_TOKENS} tokens); shorten them")
    if len(ids) > MAX_LYRIC_TOKENS:
        raise V1Error(f"The lyrics are too long for ACE-Step v1 ({len(ids)} tokens, "
                      f"at most {MAX_LYRIC_TOKENS}); shorten them")
    return ids


def encode_tags(tags: str, components, device, weak: bool = False):
    """UMT5 hidden states and attention mask of *tags* (batch one); with *weak* the
    attention queries of blocks 8 and 9 are scaled down."""
    import torch

    ids = components.tokenizer.encode(tags.strip()).ids
    tokens = torch.tensor([ids], device=device)
    attention = torch.ones_like(tokens)
    blocks = components.umt5.encoder.block
    modules = [blocks[i].layer[0].SelfAttention.q for i in (8, 9)] if weak else []
    with weak_queries(modules, slice(None)):
        hidden = components.umt5(input_ids=tokens, attention_mask=attention).last_hidden_state
    return hidden, attention


def condition(components, tags: str, lyrics: str, device, options):
    """Conditioning of every branch the guidance needs: ``{"cond", "null", "text_only"}``,
    each ``(hidden, mask)`` of batch one, for *tags* and *lyrics* under *options* (the
    ``erg_tag``, ``erg_lyric`` and ``lyrics_strength`` fields; ``"text_only"`` only for
    the double-condition guidance). Blank *lyrics* are sent as ``INSTRUMENTAL_LYRICS``,
    at strength 1."""
    import torch

    dit = components.dit
    text, text_mask = encode_tags(tags, components, device)
    strength = options.lyrics_strength if lyrics.strip() else 1.0
    words = lyrics if lyrics.strip() else INSTRUMENTAL_LYRICS
    ids = torch.tensor([lyric_ids(components.lyric_tokenizer, words)], device=device)
    lyric_mask = torch.full_like(ids, int(bool(words.strip())))
    speaker = text.new_zeros(1, 512)
    layers = dit.lyric_encoder.encoders
    lyric_queries = [layers[i].self_attn.linear_q for i in (4, 5)]

    def encode(hidden, lyric, weak_lyric):
        with weak_queries(lyric_queries if weak_lyric else [], slice(None)):
            out, out_mask = dit.encode(hidden, text_mask, speaker, lyric, lyric_mask)
        if strength != 1.0:
            out[:, -lyric.shape[1]:] *= strength
        return out, out_mask

    branches = {"cond": encode(text, ids, False)}
    if options.erg_lyric:
        null_text = encode_tags(tags, components, device, weak=True)[0] if options.erg_tag \
            else torch.zeros_like(text)
        branches["null"] = encode(null_text, ids, True)
    else:
        branches["null"] = encode(torch.zeros_like(text), torch.zeros_like(ids), False)
    if options.double_condition:
        branches["text_only"] = encode(text, ids, True) if options.erg_lyric \
            else encode(text, torch.zeros_like(ids), False)
    return branches
