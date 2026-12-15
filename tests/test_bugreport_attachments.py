# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sanitising a bug report's attachments (localm/bugreport/attachments.py): picture
metadata, decode limits, JSON, YAML, log and text scrubbing, file names, batch limits.
"""

from __future__ import annotations

import io
import json
import re
import struct
import time
import zlib
from pathlib import Path

import pytest
from PIL import Image, ImageCms, PngImagePlugin

from localm.bugreport import attachments as att

HOME = str(Path.home())
EMAIL = "bob.builder@example.com"


def _png(size=(4, 4), mode="RGB", **save) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, 0).save(buf, "PNG", **save)
    return buf.getvalue()


def _jpeg_with_gps(orientation: int | None = None, size=(4, 2)) -> bytes:
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = "N", (52.0, 31.0, 12.0), "E", (13.0, 24.0, 5.0)
    exif[0x8825] = gps
    if orientation is not None:
        exif[0x0112] = orientation
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def _icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(kind + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def _header_only_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(b"\x00")) + _png_chunk(b"IEND", b""))


def _open(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


# ------------------------------- pictures -------------------------------

def test_jpeg_exif_gps_removed():
    out = att.sanitize("a.jpg", _jpeg_with_gps())
    im = _open(out.data)
    assert out.kind == "image" and out.mime == "image/jpeg"
    assert dict(im.getexif()) == {}
    assert b"Exif" not in out.data


def test_png_text_and_icc_removed():
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "secret-location")
    info.add_itxt("Description", "secret-title")
    out = att.sanitize("a.png", _png(pnginfo=info, icc_profile=_icc()))
    im = _open(out.data)
    assert im.text == {} and "icc_profile" not in im.info
    assert b"secret-location" not in out.data and b"secret-title" not in out.data


def test_webp_exif_xmp_icc_removed():
    exif = Image.Exif()
    exif[0x010F] = "SecretMaker"
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), 0).save(buf, "WEBP", exif=exif.tobytes(), xmp=b"<x>secret-xmp</x>",
                                      icc_profile=_icc())
    out = att.sanitize("a.webp", buf.getvalue())
    assert b"SecretMaker" not in out.data and b"secret-xmp" not in out.data
    im = _open(out.data)
    assert not {"exif", "xmp", "icc_profile"} & set(im.info)


def test_gif_comment_removed():
    buf = io.BytesIO()
    Image.new("P", (4, 4), 0).save(buf, "GIF", comment=b"secret-comment")
    out = att.sanitize("a.gif", buf.getvalue())
    assert b"secret-comment" not in out.data
    assert "comment" not in _open(out.data).info


def test_exif_rotation_applied_before_the_strip():
    out = att.sanitize("a.jpg", _jpeg_with_gps(orientation=6, size=(2, 1)))
    assert _open(out.data).size == (1, 2)


@pytest.mark.parametrize("mode", ["CMYK", "P", "I;16", "LA", "RGBA"])
def test_unusual_modes_convert_and_reopen(mode):
    buf = io.BytesIO()
    im = Image.new(mode, (3, 3), 0)
    if mode == "P":
        im.info["transparency"] = 0
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    im.save(buf, fmt, **({"transparency": 0} if mode == "P" else {}))
    out = att.sanitize("a.png" if fmt == "PNG" else "a.jpg", buf.getvalue())
    assert _open(out.data).size == (3, 3)


def test_type_is_decided_by_content_not_extension():
    out = att.sanitize("shot.txt", _png())
    assert out.kind == "image" and out.name.endswith(".png")
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("shot.png", b"just some text")
    assert "picture" in e.value.reason


def test_animated_gif_refused():
    buf = io.BytesIO()
    second = Image.new("RGB", (4, 4), (0, 0, 0))
    second.putpixel((1, 1), (255, 255, 255))
    frames = [Image.new("RGB", (4, 4), (0, 0, 0)).convert("P"), second.convert("P")]
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:])
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("a.gif", buf.getvalue())
    assert "animated" in e.value.reason


@pytest.mark.parametrize("edge", [9000, 60000])
def test_pixel_bomb_refused_from_the_header(edge):
    start = time.monotonic()
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("bomb.png", _header_only_png(edge, edge))
    assert time.monotonic() - start < 2
    assert "pixels" in e.value.reason


def test_wide_picture_downscaled_to_the_edge_limit():
    out = att.sanitize("wide.png", _png(size=(5000, 100)))
    assert _open(out.data).size[0] == att.MAX_EDGE_PX


def test_output_over_the_cap_refused(monkeypatch):
    monkeypatch.setattr(att, "MAX_IMAGE_OUT_BYTES", 50)
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("a.png", _png(size=(64, 64)))
    assert "too large" in e.value.reason


def test_input_over_the_cap_refused(monkeypatch):
    monkeypatch.setattr(att, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("a.png", _png())


# ------------------------------- JSON -------------------------------

def _strings(value):
    """Every string and key inside a parsed JSON value."""
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            for k, v in node.items():
                yield k
                stack.append(v)


GH_TOKEN = "ghp_" + "abcdefghijklmnopqrstuvwxyz0123456789"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"

SECRET_JSON = {
    "pass": "hunter2", "password": 12345, "credentials": {"user": "bob", "n": [1, 2]},
    "auth": "Basic abc", "token": GH_TOKEN,
    "api_key": "abcdef12345", "secret": ["a", "b"], "Authorization": "Bearer xyz",
    "nested": {"deeper": {"client_secret": "zzz-secret-zzz", "private_key": "pk-123"}},
    "has_token": False, "note": "plain", "seed": 42,
}
SECRET_VALUES = ["hunter2", "12345", "bob", "Basic abc", GH_TOKEN,
                 "abcdef12345", "Bearer xyz", "zzz-secret-zzz", "pk-123"]


def test_json_secret_keys_replaced_whatever_the_value_and_output_is_valid():
    out = att.sanitize("flow.json", json.dumps(SECRET_JSON).encode())
    text = out.data.decode()
    parsed = json.loads(text)
    for secret in SECRET_VALUES:
        assert secret not in text
    assert parsed["note"] == "plain" and parsed["seed"] == 42 and parsed["has_token"] is False
    assert parsed["pass"] == "<redacted>" and parsed["credentials"] == "<redacted>"
    assert out.redactions == 10


def test_json_strings_keys_and_paths_scrubbed():
    data = {HOME + "/key": f"mail {EMAIL} at {HOME}/models/x.gguf", "list": [f"{HOME}/a", EMAIL]}
    out = att.sanitize("flow.json", json.dumps(data).encode())
    strings = list(_strings(json.loads(out.data)))
    assert strings and not [s for s in strings if HOME in s or EMAIL in s]
    assert out.redactions >= 3


def test_json_deep_nesting_is_refused_without_a_recursion_error():
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("deep.json", b"[" * 200000 + b"]" * 200000)


def test_json_with_nan_is_scrubbed_as_text_and_secrets_still_go():
    out = att.sanitize("f.json", b'{"x": NaN, "password": "hunter2"}')
    assert b"hunter2" not in out.data


def test_json_lone_surrogate_does_not_crash():
    out = att.sanitize("f.json", b'{"s": "\\ud800", "password": "hunter2"}')
    assert b"hunter2" not in out.data
    json.loads(out.data)


def test_json_keys_that_collide_after_scrubbing_are_refused():
    data = json.dumps({EMAIL: 1, "bob.builder@example.org": 2})
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("f.json", data.encode())
    assert "same" in e.value.reason


def test_invalid_json_is_scrubbed_text():
    out = att.sanitize("f.json", b'{"password": "hunter2", broken')
    assert b"hunter2" not in out.data


# ------------------------- YAML, log, txt, md, csv -------------------------

@pytest.mark.parametrize("line", [
    "password: hunter2", "secret: abc123xyz", f"token: {GH_TOKEN}",
    f"aws_secret_access_key: {AWS_KEY}", "export API_TOKEN=abc123", "db_pass = hunter2",
    "  Authorization: Basic dXNlcjpwYXNz", '"password": "hunter2",', "clientSecret: hunter2",
])
def test_colon_and_equals_secrets_are_replaced_in_text_files(line):
    out = att.sanitize("config.yaml", ("name: demo\n" + line + "\nseed: 7\n").encode())
    text = out.data.decode()
    for secret in ("hunter2", "abc123xyz", "ghp_", "AKIA", "abc123", "dXNlcjpwYXNz"):
        assert secret not in text
    assert "name: demo" in text and "seed: 7" in text
    assert out.redactions >= 1


def test_block_under_a_secret_key_is_replaced_by_indent():
    src = "database:\n  credentials:\n    user: bob\n    word: swordfish\n  host: db\nnext: 1\n"
    text = att.sanitize("c.yml", src.encode()).data.decode()
    assert "bob" not in text and "swordfish" not in text
    assert "host: db" in text and "next: 1" in text


def test_flags_and_empty_values_are_left_alone():
    src = "has_token: false\nrequire_auth: true\npassword:\n"
    text = att.sanitize("c.yaml", src.encode()).data.decode()
    assert "has_token: false" in text and "require_auth: true" in text


def test_home_paths_and_emails_scrubbed_in_logs():
    log = f"loaded {HOME}/models/a.gguf\nfrom {EMAIL}\n".encode()
    text = att.sanitize("run.log", log).data.decode()
    assert HOME not in text and EMAIL not in text


def test_text_must_be_utf8_and_not_binary():
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("a.txt", b"\xff\xfe\x00bad")
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("a.json", b"PK\x03\x04binary")


@pytest.mark.parametrize("name,data", [
    ("a.svg", b"<svg xmlns='http://www.w3.org/2000/svg'/>"), ("a.zip", b"PK\x03\x04" + b"\x00" * 20),
    ("a.pdf", b"%PDF-1.7\n"), ("a.exe", b"MZ\x90\x00"), ("a.txt", b"\x1f\x8b\x08\x00zzz"),
    ("a.mp4", b"\x00\x00\x00\x18ftypmp42"), ("a.docx", b"hello"),
])
def test_unsupported_types_refused_with_a_reason(name, data):
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize(name, data)
    assert e.value.reason


def test_caller_scrub_runs_before_the_hash():
    out = att.sanitize("a.txt", b"hello world", scrub=lambda s: s.replace("world", "there"))
    assert out.data == b"hello there"
    import hashlib
    assert out.sha256 == hashlib.sha256(b"hello there").hexdigest()


def test_text_over_the_cap_refused(monkeypatch):
    monkeypatch.setattr(att, "MAX_TEXT_BYTES", 10)
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("a.txt", b"x" * 11)


# ------------------------------- names and batches -------------------------------

@pytest.mark.parametrize("raw", [
    "../x.json", "..\\..\\evil.png", "CON.png", "nul", "a" * 300 + ".json", "a.png.json", "",
    "résumé 中文.txt", "![x](http://e.example/p)<b>.md", "  .hidden", "name\x00.txt",
])
def test_safe_name(raw):
    name = att.safe_name(raw)
    import re
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", name)
    assert not name.startswith(".")
    assert name.split(".")[0].upper() not in {"CON", "NUL", "PRN", "AUX"}


def _item(name, size=10):
    return att.sanitize(name, b"x" * size)


def test_batch_limits():
    att.check_batch([_item(f"f{i}.txt") for i in range(att.MAX_FILES)])
    with pytest.raises(att.AttachmentRefused):
        att.check_batch([_item(f"f{i}.txt") for i in range(att.MAX_FILES + 1)])
    with pytest.raises(att.AttachmentRefused):
        att.check_batch([_item("same.txt"), _item("same.txt")])


def test_batch_total_cap(monkeypatch):
    monkeypatch.setattr(att, "MAX_TOTAL_BYTES", 15)
    with pytest.raises(att.AttachmentRefused):
        att.check_batch([_item("a.txt"), _item("b.txt")])


@pytest.fixture(autouse=True)
def _picture_server_cannot_store_pictures(monkeypatch):
    """No test asks a real bug-report server about pictures: by default it cannot store them."""
    from localm.bugreport import transport
    monkeypatch.setattr(transport, "attachments_supported",
                        lambda *a, **k: (False, "The bug-report server cannot store pictures yet."))


# ----------------------- nested secrets, private keys and CSV columns -----------------------

def _clean(name: str, text: str) -> str:
    return att.sanitize(name, text.encode()).data.decode()


@pytest.mark.parametrize("name,text,secrets,kept", [
    ("a.yaml", "user: bob\npassword: |\n  hunter2supersecret\n  second-secret-line\nnext: 1\n",
     ["hunter2supersecret", "second-secret-line"], ["next: 1", "user: bob"]),
    ("a.yaml", "token: >-\n  folded-secret-value\nok: 1\n", ["folded-secret-value"], ["ok: 1"]),
    ("a.yaml", 'secret: "first line\n  CONTINUED-SECRET\n  last line"\nafter: 2\n',
     ["CONTINUED-SECRET", "first line", "last line"], ["after: 2"]),
    ("a.yaml", "tokens:\n- list-secret-one\n- list-secret-two\nfine: 1\n",
     ["list-secret-one", "list-secret-two"], ["fine: 1"]),
    ("a.yaml", "creds: {password: flow-secret, user: x}\nmode: {name: fast}\n",
     ["flow-secret"], ["user: x", "mode: {name: fast}"]),
    ("a.yaml", 'x: {"api_key": "quoted-flow-secret", "n": 1}\n', ["quoted-flow-secret"], ['"n": 1']),
    ("a.yaml", "encryption_key: enc-secret\nssh_key=ssh-secret\nlicense_key: lic-secret\n"
               "signing_key: sign-secret\nprimary_key: id\nsort_key: name\n",
     ["enc-secret", "ssh-secret", "lic-secret", "sign-secret"], ["primary_key: id", "sort_key: name"]),
])
def test_nested_and_unusually_named_secrets_are_replaced(name, text, secrets, kept):
    out = _clean(name, text)
    for secret in secrets:
        assert secret not in out, (secret, out)
    for line in kept:
        assert line in out, (line, out)


_DASHES = "-" * 5
_PEM = (_DASHES + "BEGIN RSA PRIVATE" + " KEY" + _DASHES + "\nMIIEowIBAAKCAQEAbase64body\nSECOND-PEM-LINE\n"
        + _DASHES + "END RSA PRIVATE" + " KEY" + _DASHES)


@pytest.mark.parametrize("name,text", [
    ("a.txt", "before\n" + _PEM + "\nafter\n"),
    ("a.yaml", "private_key: |\n  " + _PEM.replace("\n", "\n  ") + "\nname: z\n"),
    ("a.yaml", "key: " + _PEM.replace("\n", "\n") + "\nname: z\n"),
    ("a.json", json.dumps({"data": _PEM, "n": 1})),
    ("a.txt", _DASHES + "BEGIN OPENSSH PRIVATE" + " KEY" + _DASHES + "\ncut-off-body-with-no-end\n"),
])
def test_private_key_blocks_are_replaced_wherever_they_stand(name, text):
    out = _clean(name, text)
    assert "base64body" not in out and "SECOND-PEM-LINE" not in out and "cut-off-body" not in out
    assert "<redacted>" in out


def test_a_private_key_block_leaves_the_text_around_it():
    out = _clean("a.txt", "before\n" + _PEM + "\nafter\n")
    assert out.startswith("before\n") and out.rstrip().endswith("after")


def test_csv_secret_columns_and_key_value_rows_are_replaced():
    out = _clean("a.csv", "name,password,token\nbob,pw-cell-secret,tk-cell-secret\n")
    assert "pw-cell-secret" not in out and "tk-cell-secret" not in out and "bob" in out
    kv = _clean("b.csv", "key,value\napi_key,kv-secret\nname,bob\n")
    assert "kv-secret" not in kv and "name,bob" in kv


def test_a_csv_without_secrets_is_left_as_it_is_and_says_nothing_was_replaced():
    item = att.sanitize("c.csv", b"name,city\nbob,Berlin\n")
    assert item.data == b"name,city\nbob,Berlin\n" and item.redactions == 0


def test_a_png_with_a_transparency_colour_keeps_its_transparency():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("L", (4, 4), 0).save(buf, "PNG", transparency=0)
    out = att.sanitize("t.png", buf.getvalue())
    assert Image.open(io.BytesIO(out.data)).mode == "RGBA"
    assert Image.open(io.BytesIO(out.data)).getpixel((0, 0))[3] == 0


def test_staged_files_of_different_cards_do_not_share_limits_or_names():
    st = att.Staging()
    for i in range(att.MAX_FILES):
        st.stage(att.sanitize(f"f{i}.txt", b"x"), "bug")
    with pytest.raises(att.AttachmentRefused):
        st.stage(att.sanitize("sixth.txt", b"x"), "bug")
    _, other = st.stage(att.sanitize("f0.txt", b"x"), "feedback")
    assert other.name == "f0.txt"
    assert [a.name for _, a in st.items("feedback")] == ["f0.txt"]
    assert len(st.items()) == att.MAX_FILES + 1


def test_a_long_name_stays_within_64_characters_when_a_second_file_gets_a_numeral():
    st = att.Staging()
    name = "x" * 60 + ".png"
    img = att.sanitize(name, _png_bytes())
    a = st.stage(img, "bug")[1]
    b = st.stage(img, "bug")[1]
    assert len(a.name) <= 64 and len(b.name) <= 64 and a.name != b.name
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,64}", b.name)


def _png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), 5).save(buf, "PNG")
    return buf.getvalue()


# ------------------------------ token shapes, hidden colour, file names ------------------------------

def _shapes():
    gh = "ghp" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    return {
        "jwt": "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + "dBjftJeZ4CVPmB92K27uhbUJU1p1rwW1gFWFOEjXk",
        "github": gh,
        "github_oauth": "gho" + "_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8",
        "github_pat": "github" + "_pat_" + "11ABCDEFG0abcdefghij_klmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUV",
        "aws": "AK" + "IA" + "IOSFODNN7EXAMPLE",
        "slack": "xox" + "b-123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx",
        "stripe": "sk" + "_live_" + "abcdefghijklmnop1234",
        "huggingface": "hf" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7",
    }


@pytest.mark.parametrize("shape", sorted(_shapes()))
def test_a_token_is_replaced_by_its_shape_wherever_it_stands(shape):
    token = _shapes()[shape]
    for name, text in [("a.log", f"pushed with {token} today\n"),
                       ("a.txt", f"note: {token}\n"),
                       ("a.json", json.dumps({"log": f"saw {token} here"})),
                       ("a.yaml", f"message: saw {token} here\n")]:
        out = _clean(name, text)
        assert token not in out, (name, out)
        assert "<redacted>" in out


@pytest.mark.parametrize("line,secret,kept", [
    ("run app --password hunter2supersecret --user bob", "hunter2supersecret", "--user bob"),
    ("run app --token abc123DEF456 --x", "abc123DEF456", "--x"),
    ('run app --api-key "quoted secret value" --y', "quoted secret value", "--y"),
    ("curl -u me --secret=eq-secret-value http://h", "eq-secret-value", "http://h"),
])
def test_a_secret_command_line_flag_loses_its_value(line, secret, kept):
    out = _clean("a.log", line + "\n")
    assert secret not in out and kept in out


def test_ordinary_text_and_already_redacted_values_are_left_alone():
    text = "model loaded in 3 seconds, batch 512\nrun app --user bob --password <redacted>\n"
    assert _clean("a.log", text) == text
    once = _clean("a.log", "run app --password hunter2\n")
    assert _clean("a.log", once) == once


def test_the_colour_hidden_behind_transparent_pixels_is_not_kept():
    from PIL import Image
    img = Image.new("RGBA", (4, 4), (250, 10, 20, 0))
    img.putpixel((1, 1), (1, 2, 3, 255))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    out = Image.open(io.BytesIO(att.sanitize("t.png", buf.getvalue()).data))
    assert out.getpixel((0, 0)) == (0, 0, 0, 0)
    assert out.getpixel((1, 1)) == (1, 2, 3, 255)


def test_the_file_name_is_scrubbed_of_an_email_address():
    item = att.sanitize("shot of bob@corp-secret.example.png", _png_bytes())
    assert "corp-secret" not in item.name and item.name.endswith(".png")
