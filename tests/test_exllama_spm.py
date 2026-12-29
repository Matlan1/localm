# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tokenizer.json the ExLlama plugin builds from a tokenizer.model, against sentencepiece
itself, with a small model trained here; and where the built files lie and when they go."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
spm = pytest.importorskip("sentencepiece")

from localm.inference.backends.base import ModelRefusedError  # noqa: E402
from localm.model_manager import exl_tokenizer  # noqa: E402

PLUGIN = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin" / "exllama"

CORPUS = [
    "the quick brown fox jumps over the lazy dog", "Über den Fluss fährt ein Boot, die Straße ist lang.",
    "def f(x):\n    return x + 1", "今天天气很好，我们去公园散步。", "numbers 1234567890 and 3.14 and -42",
    "   several   blanks   in   a   row   ", "emoji 👍 and 🎉 too", "Hello, world! It's a test.",
] * 40

LONGER = ("A longer text, mixed: Grüße aus Zürich! 東京は大きい。\n\tindented = [1, 2, 3]  # comment\n"
          "…and ‘quotes’, “more”, € 5 \u2013 50 % · §12 👩‍🚀 𝔘𝔫𝔦𝔠𝔬𝔡𝔢\r\n" * 3)


def _train(folder: Path, **settings) -> None:
    lines = folder / "corpus.txt"
    lines.write_text("\n".join(CORPUS), encoding="utf-8")
    spm.SentencePieceTrainer.train(input=str(lines), model_prefix=str(folder / "tokenizer"), vocab_size=600,
                                   model_type="bpe", byte_fallback=True, character_coverage=1.0,
                                   hard_vocab_limit=False, minloglevel=2, **settings)


LLAMA_LIKE = {"normalization_rule_name": "identity", "remove_extra_whitespaces": False}


@pytest.fixture
def builder(monkeypatch, tmp_path):
    monkeypatch.setattr(exl_tokenizer, "cache_root", lambda: tmp_path / "built")
    spec = importlib.util.spec_from_file_location("_localm_test_spm_tokenizer", PLUGIN / "spm_tokenizer.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    _train(folder, **LLAMA_LIKE)
    return folder


def _load(built: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(built, trust_remote_code=False)


def _sp(folder: Path):
    return spm.SentencePieceProcessor(model_file=str(folder / "tokenizer.model"))


def test_the_built_tokenizer_reads_text_as_sentencepiece_does(builder, model):
    tokenizer, sp = _load(builder.built_folder(str(model))), _sp(model)
    for text in (*builder.PROBES, LONGER, *CORPUS[:8]):
        numbers = sp.encode(text)
        assert tokenizer.encode(text, add_special_tokens=False) == numbers, repr(text)
        assert tokenizer.decode(numbers, skip_special_tokens=False) == sp.decode(numbers), repr(text)


def test_the_start_token_and_the_special_tokens(builder, model):
    tokenizer, sp = _load(builder.built_folder(str(model))), _sp(model)
    assert tokenizer.encode("hello") == [sp.bos_id(), *sp.encode("hello")]
    assert tokenizer.encode("<s>a</s>", add_special_tokens=False) == [sp.bos_id(), *sp.encode("a"), sp.eos_id()]
    assert (tokenizer.bos_token_id, tokenizer.eos_token_id) == (sp.bos_id(), sp.eos_id())


def test_the_settings_of_the_folder_are_kept_without_its_code(builder, model):
    size = _sp(model).get_piece_size()
    (model / "tokenization_custom.py").write_text("raise SystemExit('run')", encoding="utf-8")
    (model / "tokenizer_config.json").write_text(json.dumps({
        "add_bos_token": False, "auto_map": {"AutoTokenizer": ["tokenization_custom.Custom", None]},
        "tokenizer_class": "Custom", "chat_template": "{% for m in messages %}<|im_start|>{{ m.content }}{% endfor %}",
        "added_tokens_decoder": {str(size): {"content": "<|im_start|>", "special": True}},
    }), encoding="utf-8")
    built = Path(builder.built_folder(str(model)))
    kept = json.loads((built / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "auto_map" not in kept and kept["tokenizer_class"] == "PreTrainedTokenizerFast"
    tokenizer = _load(str(built))
    assert tokenizer.encode("hello") == _sp(model).encode("hello")
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False)
    assert tokenizer.encode(rendered)[0] == size


def test_a_token_that_cannot_keep_its_number_refuses_the_folder(builder, model):
    size = _sp(model).get_piece_size()
    (model / "added_tokens.json").write_text(json.dumps({"<|gap|>": size + 5}), encoding="utf-8")
    with pytest.raises(ModelRefusedError, match="reads text the way"):
        builder.built_folder(str(model))
    assert not list(exl_tokenizer.cache_root().glob("*/tokenizer.json"))


def test_a_reading_that_differs_is_refused(builder, model):
    class Other:
        def encode(self, text, add_special_tokens=False):
            return type("Encoded", (), {"ids": [0]})()

        def decode(self, numbers, skip_special_tokens=False):
            return ""

    with pytest.raises(ModelRefusedError, match="reads text the way"):
        builder.same_text(Other(), _sp(model))


def test_a_changed_source_file_gives_a_new_folder_and_the_same_files_are_built_once(
        builder, model, monkeypatch):
    first = builder.built_folder(str(model))
    monkeypatch.setattr(builder, "build", lambda *a: pytest.fail("built again"))
    assert builder.built_folder(str(model)) == first
    monkeypatch.undo()
    (model / "tokenizer_config.json").write_text(json.dumps({"add_bos_token": False}), encoding="utf-8")
    assert builder.digest(model) != Path(first).name


def test_a_build_that_another_finished_first_is_dropped(builder, model):
    real_build = builder.build

    def build(folder, staging):
        real_build(folder, staging)
        other = exl_tokenizer.cache_root() / builder.digest(folder)
        other.mkdir()
        (other / "tokenizer.json").write_text("{}", encoding="utf-8")

    builder.build = build
    built = Path(builder.built_folder(str(model)))
    assert (built / "tokenizer.json").is_file()
    assert [p.name for p in exl_tokenizer.cache_root().iterdir() if p.is_dir()] == [built.name]


def test_a_built_folder_goes_with_the_last_model_that_uses_it(builder, model, tmp_path):
    second = tmp_path / "copy"
    second.mkdir()
    (second / "tokenizer.model").write_bytes((model / "tokenizer.model").read_bytes())
    built = Path(builder.built_folder(str(model)))
    assert builder.built_folder(str(second)) == str(built)
    exl_tokenizer.forget(model)
    assert built.is_dir()
    exl_tokenizer.forget(second)
    assert not built.exists()
    exl_tokenizer.forget(second)


def test_the_built_folders_lie_in_the_plugins_own_folder():
    from localm.plugins import own_env
    assert exl_tokenizer.cache_root() == own_env.env_root("exllama") / "tokenizers"


def test_removing_a_model_forgets_its_built_tokenizer(tmp_path, monkeypatch):
    from localm import model_manager
    forgotten = []
    monkeypatch.setattr(exl_tokenizer, "forget", forgotten.append)
    folder = tmp_path / "hf"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
    name = "spm-removal-test"
    model_manager.update_registry(lambda reg: reg.__setitem__(name, {"path": str(folder), "type": "llm"}))
    try:
        model_manager.remove_models([name], delete_file=False)
    finally:
        model_manager.update_registry(lambda reg: reg.pop(name, None))
    assert forgotten == [folder.resolve()] or forgotten == [folder]
