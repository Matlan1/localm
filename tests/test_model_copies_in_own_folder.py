# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files localm makes for a model that lies elsewhere (converted copy, sanitized
copy, fetched vision file) go into localm's models folder, never beside the model,
and the model's own folder stays as it was."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import localm.model_manager as mm
from localm.config import load_registry, update_registry
from localm.model_manager import convert, gguf_repack, placing
from tests.test_gguf_integrity_scan import _register, basic_tensors, write_gguf
from tests.test_gguf_repack import _model
from tests.test_pull_mmproj_autofetch import (_CLIP_BYTES, _LLM_BYTES, _wire_download,
                                              _wire_repo_listing)

VISION = "mmproj-gemma-test-f16.gguf"


@pytest.fixture
def own(tmp_path, monkeypatch):
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    monkeypatch.setattr(mm, "MODELS_DIR", models)
    return models


@pytest.fixture
def theirs(tmp_path):
    folder = tmp_path / "theirs"
    folder.mkdir()
    return folder


def _files(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir())


def _same(path, other: Path) -> bool:
    return Path(path).resolve() == other.resolve()


def test_a_copy_of_a_model_elsewhere_goes_into_the_models_folder(own, theirs):
    src, _tensors = _model(theirs / "m.gguf")
    copy = gguf_repack.convert_to_copy(src)
    assert _same(copy, own / "m-converted-Q2_0.gguf")
    assert _files(theirs) == ["m.gguf"]
    assert gguf_repack.convert_to_copy(src) == copy


def test_a_model_in_the_models_folder_gets_its_copy_beside_it(own):
    (own / "sub").mkdir()
    src, _tensors = _model(own / "sub" / "m.gguf")
    assert _same(gguf_repack.convert_to_copy(src), own / "sub" / "m-converted-Q2_0.gguf")


def test_an_identical_earlier_copy_beside_the_model_is_used(own, theirs):
    src, _tensors = _model(theirs / "m.gguf")
    earlier = gguf_repack.convert_to_copy(src, folder=theirs)
    assert gguf_repack.convert_to_copy(src) == earlier
    assert _files(own) == []


@pytest.mark.parametrize("damage", ["shorter", "one byte other"])
def test_an_earlier_copy_that_differs_in_content_is_not_used(own, theirs, damage):
    src, _tensors = _model(theirs / "m.gguf")
    earlier = gguf_repack.convert_to_copy(src, folder=theirs)
    data = bytearray(earlier.read_bytes())
    if damage == "shorter":
        data = data[:-1]
    else:
        data[-1] ^= 1
    earlier.write_bytes(bytes(data))
    copy = gguf_repack.convert_to_copy(src)
    assert _same(copy, own / "m-converted-Q2_0.gguf")
    assert earlier.read_bytes() == bytes(data)


def test_a_model_in_a_shared_models_folder_gets_its_copy_in_localms_own_part(tmp_path, monkeypatch):
    shared = tmp_path / "data" / "models"
    own = shared / "localm"
    own.mkdir(parents=True)
    monkeypatch.setattr(mm, "MODELS_DIR", own)
    src, _tensors = _model(shared / "m.gguf")
    assert _same(gguf_repack.convert_to_copy(src), own / "m-converted-Q2_0.gguf")
    assert _files(shared) == ["localm", "m.gguf"]


def test_removing_a_copy_never_takes_the_vision_file_beside_its_source(own, theirs):
    src, _tensors = _model(theirs / "gemma-test.gguf")
    vision = theirs / VISION
    vision.write_bytes(_CLIP_BYTES)
    _register("g", src)

    name = convert.convert_registered("g", "copy")
    entry = load_registry()[name]
    assert _same(entry["mmproj"], vision)
    assert _same(entry["copy_of"], src)
    assert _same(entry["path"], own / "gemma-test-converted-Q2_0.gguf")

    done = mm.remove_models([name])
    assert [item.deletes for item in done] == [True]
    assert _files(own) == []
    assert _files(theirs) == ["gemma-test.gguf", VISION]
    assert vision.read_bytes() == _CLIP_BYTES


def test_a_copy_of_a_file_that_is_not_listed_is_listed_with_its_vision_file(own, theirs):
    src, _tensors = _model(theirs / "gemma-test.gguf")
    (theirs / VISION).write_bytes(_CLIP_BYTES)
    name, copy = convert.convert_path_to_copy(src)
    entry = load_registry()[name]
    assert name == "gemma-test-Q2_0" and _same(entry["path"], copy)
    assert _same(entry["mmproj"], theirs / VISION)
    assert mm.get_model_mmproj(name) == entry["mmproj"]
    assert _files(theirs) == ["gemma-test.gguf", VISION]


def test_two_cleaned_copies_of_one_file_name_do_not_replace_each_other(own, tmp_path):
    sources = []
    for folder, extra in (("a", b"\x01"), ("b", b"\x02")):
        (tmp_path / folder).mkdir()
        sources.append(write_gguf(tmp_path / folder / "model.gguf", basic_tensors(),
                                  trailing=extra * 64))
    first = convert.write_sanitized_copy(sources[0], None, False)
    convert.register_copy(sources[0], first, "sanitized")
    kept = first.read_bytes()
    second = convert.write_sanitized_copy(sources[1], None, False)
    assert _files(own) == ["model.sanitized-2.gguf", "model.sanitized.gguf"]
    assert first != second and first.read_bytes() == kept
    assert _files(tmp_path / "a") == ["model.gguf"] == _files(tmp_path / "b")


def test_a_cleaned_copy_never_replaces_a_file_that_appears_while_it_is_written(
        own, theirs, monkeypatch):
    src = write_gguf(theirs / "t.gguf", basic_tensors())
    real, appeared = placing.move_new, []

    def _move(tmp, dest):
        if not appeared:
            appeared.append(dest)
            dest.write_bytes(b"somebody else's")
        real(tmp, dest)

    monkeypatch.setattr(placing, "move_new", _move)
    copy = convert.write_sanitized_copy(src, None, False)
    assert copy.name == "t.sanitized-2.gguf"
    assert appeared[0].read_bytes() == b"somebody else's"
    assert _files(own) == ["t.sanitized-2.gguf", "t.sanitized.gguf"]


def test_scan_sanitize_puts_the_cleaned_copy_in_the_models_folder_and_on_the_list(
        own, theirs, monkeypatch):
    from click.testing import CliRunner

    from localm import cli as _cli
    from tests.conftest import make_console_wide_and_plain

    make_console_wide_and_plain(monkeypatch)
    src = write_gguf(theirs / "t.gguf", basic_tensors(), trailing=b"MZ" + b"\x03" * 500)
    before = src.read_bytes()
    _register("t", src)
    res = CliRunner().invoke(_cli.main, ["scan", "t", "--sanitize"])
    assert res.exit_code == 0, res.output
    assert "on the list as: t-sanitized" in res.output
    entry = load_registry()["t-sanitized"]
    assert _same(entry["path"], own / "t.sanitized.gguf")
    assert entry["integrity"] and _same(entry["copy_of"], src)
    assert _files(theirs) == ["t.gguf"] and src.read_bytes() == before


def _moved_download(theirs: Path) -> Path:
    model = theirs / "main.gguf"
    model.write_bytes(_LLM_BYTES)
    update_registry(lambda reg: reg.update(
        {"main": {"path": str(model.resolve()), "source": "hf:o/r", "model_type": "llm"},
         "main-Q2_0": {"path": str((theirs / "copy.gguf").resolve()), "source": "local",
                       "model_type": "llm", "copy_of": str(model.resolve())}}))
    return model


def _wire_hub(monkeypatch) -> list:
    _wire_repo_listing(monkeypatch, ["main.gguf", "mmproj-main-f16.gguf"])
    monkeypatch.setattr(mm, "_hf_file_sha256", lambda repo, fn: None)
    monkeypatch.setattr("localm.model_manager.pull._policy_head",
                        lambda *a, **k: MagicMock(headers={"content-length": "16"}))
    return _wire_download(monkeypatch, {"mmproj-main-f16.gguf": _CLIP_BYTES})


def test_the_vision_file_of_a_model_elsewhere_is_fetched_into_the_models_folder(
        own, theirs, monkeypatch):
    _moved_download(theirs)
    fetched = _wire_hub(monkeypatch)

    result = mm.sync_models_dir()

    dest = own / "o__r" / "mmproj-main-f16.gguf"
    assert fetched == ["mmproj-main-f16.gguf"] and dest.is_file()
    assert result.mmproj_backfilled == 1
    assert _files(theirs) == ["main.gguf"]
    reg = load_registry()
    assert _same(reg["main"]["mmproj"], dest)
    assert _same(reg["main-Q2_0"]["mmproj"], dest)
    mm.sync_models_dir()
    assert fetched == ["mmproj-main-f16.gguf"]


def test_a_vision_file_already_beside_the_model_is_used_where_it_is(own, theirs, monkeypatch):
    _moved_download(theirs)
    (theirs / "mmproj-main-f16.gguf").write_bytes(_CLIP_BYTES)
    fetched = _wire_hub(monkeypatch)

    mm.sync_models_dir()

    assert fetched == []
    assert _same(load_registry()["main"]["mmproj"], theirs / "mmproj-main-f16.gguf")
    assert _files(theirs) == ["main.gguf", "mmproj-main-f16.gguf"]


def test_a_cleaned_copy_of_an_attached_adapter_is_not_attached(own, theirs):
    src = write_gguf(theirs / "adp.gguf", basic_tensors(), trailing=b"MZ" + b"\x03" * 64)
    update_registry(lambda reg: reg.update(
        {"adp": {"path": str(src.resolve()), "source": "local", "model_type": "lora",
                 "base": "b", "scale": 0.8}}))
    copy = convert.write_sanitized_copy(src, None, False)
    name = convert.register_copy(src, copy, "sanitized", "adp")
    entry = load_registry()[name]
    assert entry["model_type"] == "lora" and "base" not in entry and "scale" not in entry


@pytest.mark.parametrize("earlier", ["in the models folder", "beside the model"])
def test_cleaning_again_uses_the_identical_copy_that_is_there(own, theirs, earlier):
    src = write_gguf(theirs / "t.gguf", basic_tensors(), trailing=b"MZ" + b"\x03" * 64)
    if earlier == "beside the model":
        first = theirs / "t.sanitized.gguf"
        first.write_bytes(convert.write_sanitized_copy(src, None, False).read_bytes())
        (own / "t.sanitized.gguf").unlink()
    else:
        first = convert.write_sanitized_copy(src, None, False)
    before = sorted(_files(own))
    assert _same(convert.write_sanitized_copy(src, None, False), first)
    assert sorted(_files(own)) == before


def test_the_unfinished_file_of_a_dead_process_is_removed_when_cleaning_again(own, theirs):
    src = write_gguf(theirs / "t.gguf", basic_tensors())
    left = own / "t.sanitized.gguf.999999999.1.converting"
    left.write_bytes(b"half")
    convert.write_sanitized_copy(src, None, False)
    assert _files(own) == ["t.sanitized.gguf"]
