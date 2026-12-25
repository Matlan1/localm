# SPDX-License-Identifier: AGPL-3.0-or-later
"""Without a model that reads images, an image is skipped by name: a folder holding one
is added, and only naming the image itself fails."""

import io
import tarfile
import zipfile

import pytest
from click.testing import CliRunner

from localm.cli import rag as ragcli
from localm.rag import extract
from localm.rag.attachment import refusal_text
from localm.rag.store import Collection

PNG = b"\x89PNG\r\n\x1a\nimage_payload_here"


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("a text about foxes", encoding="utf-8")
    (d / "a.png").write_bytes(PNG)
    return d


def _run(*args):
    r = CliRunner().invoke(ragcli.rag_group, [str(a) for a in args])
    return r.exit_code, " ".join(r.output.split())


def test_a_folder_with_an_image_is_added_and_the_image_is_named(docs):
    code, out = _run("add", "kb", docs)
    assert code == 0, out
    assert "1 added" in out and extract.PICTURE_NOT_READ_REASON in out
    assert "The Knowledge page reads images" in out and "failed" not in out
    code, out = _run("resync", "kb")
    assert code == 0, out


def test_an_image_named_itself_is_not_added(docs):
    code, out = _run("add", "kb", docs / "a.png")
    assert code == 1 and "not added" in out


def test_a_later_reader_still_gets_the_skipped_image(docs):
    coll = Collection("kb")
    coll.create()
    coll.add_paths([str(docs)])
    result = coll.add_paths([str(docs)], describe_image_fn=lambda data, mime: "a red fox")
    assert result["added"] == 1 and not result["not_indexed"]


def _zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "a text")
        z.writestr("b.png", PNG)
    return buf.getvalue(), "x.zip"


def _tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in (("a.txt", b"a text"), ("b.png", PNG)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue(), "x.tar"


@pytest.mark.parametrize("make", [_zip, _tar])
def test_images_left_out_of_an_archive_are_counted(make):
    text = extract.extract_bytes(*make())
    assert "a text" in text and "[1 image(s) in this archive not read" in text
    assert text.pictures_left == 1


def test_an_archive_of_images_only_is_skipped_as_an_image():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("b.png", PNG)
    with pytest.raises(extract.PictureNotRead):
        extract.extract_bytes(buf.getvalue(), "x.zip")


def test_an_attached_image_keeps_the_pointer_to_chat():
    assert "attach them in Chat" in refusal_text(extract.PictureNotRead("p.png"), "p.png")
    assert refusal_text(extract.ExtractError("broken"), "p.png") == "broken"
