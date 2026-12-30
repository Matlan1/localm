# SPDX-License-Identifier: AGPL-3.0-or-later
"""A ``tokenizer.json`` for a model folder that holds only a ``tokenizer.model``
(sentencepiece). :func:`built_folder` builds it once per model folder and content of the source files,
compares it with sentencepiece and returns the folder that holds it. No file of the model
folder is run; only :data:`SOURCES` and the chat template files are read."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from localm.inference.backends.base import ModelRefusedError
from localm.model_manager import exl_tokenizer

MODEL_FILE = "tokenizer.model"
SOURCES = (MODEL_FILE, "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json")
# The template files transformers reads beside a tokenizer; each wins over the entry in tokenizer_config.json.
TEMPLATE_FILE = "chat_template.jinja"
TEMPLATE_FOLDER = "additional_chat_templates"
# Part of the built folder's name: raised when what is built from the same files changes.
FORMAT = "1"
# Text of every kind a prompt brings: what the built file and sentencepiece must read alike.
PROBES = (
    "Hello, world! It's a test.", "Über den Fluss fährt öfter ein Boot; Straße, Maß und Grüße.",
    "今天天气很好，我们去公园散步。", "def f(x):\n    if x:\n        return  x\n\treturn None\n",
    "a   b    c  ", "  leading and trailing  ", "👍 🎉 café ‘quotes’ \u2013 … € 100°",
    "\n\nTwo blank lines.\n\n", "1234567890 3.14 -42 0x1F", "Ελληνικά, Русский, العربية, हिन्दी, 한국어",
    "▁ already escaped", "x",
)
NOT_THE_SAME = ("No tokenizer.json built from this folder's tokenizer.model reads text the way the file "
                "itself does, so the model was not loaded.")
OLD_PACKAGES = ("This folder has only a tokenizer.model, which needs newer packages of the ExLlama plugin than "
                "the ones installed. localm plugin install-deps exllama installs them.")


def _unreadable(name: str) -> ModelRefusedError:
    return ModelRefusedError(f"The file {name} of this model folder cannot be read, so the model was not loaded.")


def _read_json(path: Path) -> dict:
    """The object in *path*, or {} when there is no such file. Raises ModelRefusedError when
    the file is there and holds no JSON object."""
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError) as e:
        raise _unreadable(path.name) from e
    if not isinstance(value, dict):
        raise _unreadable(path.name)
    return value


def _text(value) -> str | None:
    """A special token as ``tokenizer_config.json`` writes it: a string or a dict."""
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) else None


def _encodable(text: str) -> bool:
    """Whether *text* can be written as UTF-8 (a lone surrogate cannot)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def template_files(folder: Path) -> list[str]:
    """The names, relative to *folder*, of its chat template files."""
    names = [TEMPLATE_FILE] if (folder / TEMPLATE_FILE).is_file() else []
    return names + sorted(f"{TEMPLATE_FOLDER}/{p.name}" for p in (folder / TEMPLATE_FOLDER).glob("*.jinja")
                          if p.is_file())


def digest(folder: Path) -> str:
    """The name of what is built from the source files of *folder*."""
    total = hashlib.sha256(FORMAT.encode())
    for name in (*SOURCES, *template_files(folder)):
        path = folder / name
        if path.is_file():
            try:
                data = path.read_bytes()
            except OSError as e:
                raise _unreadable(name) from e
            total.update(f"{name} {len(data)}\n".encode() + data)
    return total.hexdigest()[:32]


def added_tokens(folder: Path) -> dict[int, tuple[str, bool]]:
    """``{id: (text, special)}`` of the tokens ``tokenizer_config.json`` and
    ``added_tokens.json`` name. Raises ModelRefusedError for a number that is none."""
    found: dict[int, tuple[str, bool]] = {}
    for text, number in _read_json(folder / "added_tokens.json").items():
        if type(number) is not int or number < 0 or not _encodable(text):
            raise _unreadable("added_tokens.json")
        found[number] = (text, True)
    decoder = _read_json(folder / "tokenizer_config.json").get("added_tokens_decoder")
    for number, entry in (decoder.items() if isinstance(decoder, dict) else ()):
        text = _text(entry)
        if not number.isdecimal() or len(number) > 9 or (text is not None and not _encodable(text)):
            raise _unreadable("tokenizer_config.json")
        if text is not None:
            found[int(number)] = (text, bool(entry.get("special", True)) if isinstance(entry, dict) else True)
    return found


def _protect_user_defined(tokenizer, proto) -> None:
    """sentencepiece leaves a user-defined piece as it is, also where its character map would
    change it. Such a piece stands in as a private-use character while the map is applied."""
    from tokenizers import normalizers

    charsmap = proto.normalizer_spec.precompiled_charsmap
    if not charsmap:
        return
    normalize = normalizers.Precompiled(charsmap).normalize_str
    pieces = sorted((p.piece for p in proto.pieces if p.type == 4 and normalize(p.piece) != p.piece),
                    key=len, reverse=True)
    stand_ins = [chr(0x100000 + number) for number in range(len(pieces))]
    if not pieces:
        return
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Replace(piece, stand_in) for piece, stand_in in zip(pieces, stand_ins, strict=True)]
        + [tokenizer.normalizer]
        + [normalizers.Replace(stand_in, piece) for piece, stand_in in zip(pieces, stand_ins, strict=True)])


def build(folder: Path, target: Path) -> None:
    """Write ``tokenizer.json`` and ``tokenizer_config.json`` for *folder* into *target*,
    and copy its chat template files there.
    Raises ModelRefusedError when the result does not read text as sentencepiece does."""
    import sentencepiece
    from tokenizers import AddedToken, Regex, normalizers, processors
    from transformers.convert_slow_tokenizer import SpmConverter, import_protobuf

    model = (folder / MODEL_FILE).read_bytes()
    model_pb2: Any = import_protobuf()
    try:
        sp = sentencepiece.SentencePieceProcessor(model_proto=model)
        proto = model_pb2.ModelProto.FromString(model)
    except Exception as e:  # noqa: BLE001 - sentencepiece and protobuf raise their own kinds
        raise _unreadable(MODEL_FILE) from e

    settings = _read_json(folder / "tokenizer_config.json")
    extra = added_tokens(folder)
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    for number, (text, _) in extra.items():
        if number < len(pieces):
            pieces[number] = text
    if proto.trainer_spec.model_type == 2:
        vocab = {piece: number for number, piece in enumerate(pieces)}
    else:
        vocab = [(piece, proto.pieces[number].score) for number, piece in enumerate(pieces)]
    # "legacy": false puts the leading marker only before the first text, not after each special token.
    legacy = settings.get("legacy") is not False
    tokenizer = SpmConverter.build_tokenizer_from_spm_proto(proto, vocab, legacy=legacy)
    if tokenizer is None:
        raise ModelRefusedError(NOT_THE_SAME)
    if not legacy and proto.normalizer_spec.add_dummy_prefix:
        # A text that already starts with the marker gets one more, as sentencepiece gives it.
        tokenizer.normalizer = normalizers.Sequence(
            [tokenizer.normalizer, normalizers.Replace(Regex("\\A\u2581"), "\u2581\u2581")])

    control = [pieces[i] for i in range(len(pieces)) if sp.is_control(i) or sp.is_unknown(i)]
    # With "legacy": false the normalizer sees the whole text before these are cut out of it, so only
    # the start of the text counts as a start. A character map could turn other text into one of them.
    whole = (not legacy and proto.normalizer_spec.add_dummy_prefix
             and not proto.normalizer_spec.precompiled_charsmap)
    tokenizer.add_special_tokens([AddedToken(text, normalized=whole, special=True) for text in control])
    _protect_user_defined(tokenizer, proto)
    for number in sorted(extra):
        text, special = extra[number]
        token = AddedToken(text, normalized=whole, special=special)
        (tokenizer.add_special_tokens if special else tokenizer.add_tokens)([token])
    for number, (text, _) in extra.items():
        if tokenizer.token_to_id(text) != number:
            raise ModelRefusedError(NOT_THE_SAME)

    names = _read_json(folder / "special_tokens_map.json")
    chosen = {}
    for role, fallback in (("bos_token", sp.bos_id()), ("eos_token", sp.eos_id()), ("unk_token", sp.unk_id()),
                           ("pad_token", -1)):
        text = _text(settings.get(role)) or _text(names.get(role)) or (pieces[fallback] if fallback >= 0 else None)
        if text is not None:
            chosen[role] = text
    add_bos = settings.get("add_bos_token", True) is not False and "bos_token" in chosen
    add_eos = settings.get("add_eos_token", False) is True and "eos_token" in chosen
    before = [chosen["bos_token"]] if add_bos else []
    after = [chosen["eos_token"]] if add_eos else []
    if any(tokenizer.token_to_id(text) is None for text in before + after):
        raise ModelRefusedError(NOT_THE_SAME)
    if before or after:
        tokenizer.post_processor = processors.TemplateProcessing(
            single=" ".join([*before, "$A", *after]),
            special_tokens=[(text, tokenizer.token_to_id(text)) for text in before + after])

    same_text(tokenizer, sp)
    tokenizer.save(str(target / "tokenizer.json"))
    kept = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False,
            "add_bos_token": add_bos, "add_eos_token": add_eos, **chosen}
    if isinstance(settings.get("chat_template"), (str, list)):
        kept["chat_template"] = settings["chat_template"]
    (target / "tokenizer_config.json").write_text(json.dumps(kept), encoding="utf-8")
    for name in template_files(folder):
        (target / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(folder / name, target / name)


def same_text(tokenizer, sp, texts=PROBES) -> None:
    """Raise ModelRefusedError unless *tokenizer* gives the numbers and the text back that
    the sentencepiece processor *sp* gives, for every one of *texts*."""
    for text in texts:
        numbers = sp.encode(text)
        if (tokenizer.encode(text, add_special_tokens=False).ids != numbers
                or tokenizer.decode(numbers, skip_special_tokens=False) != sp.decode(numbers)):
            raise ModelRefusedError(NOT_THE_SAME)


def built_folder(model_folder: str) -> str:
    """The folder holding the ``tokenizer.json`` of *model_folder*, built now if it is not
    there. Two builds at once leave one folder. Raises ModelRefusedError when it cannot be
    built."""
    folder = Path(model_folder)
    root = exl_tokenizer.folder_of(folder)
    target = root / digest(folder)
    if not (target / "tokenizer.json").is_file():
        try:
            import google.protobuf  # noqa: F401 - both are needed before anything is written
            import sentencepiece  # noqa: F401
        except ImportError as e:
            raise ModelRefusedError(OLD_PACKAGES) from e
        root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=root, prefix=".building-"))
        try:
            build(folder, staging)
            try:
                os.replace(staging, target)
            except OSError:
                if not (target / "tokenizer.json").is_file():
                    raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return str(target)
