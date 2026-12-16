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
        att.sanitize("a.txt", b"\xc3\x28bad")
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
        "gitlab": "glp" + "at-" + "abcdefghij0123456789xyz",
        "slack_webhook": "https://hooks." + "slack.com/services/T00000000/B00000000/" + "XXXXXXXXXXXXXXXXXXXXXXXX",
        "discord_webhook": "https://disc" + "ord.com/api/webhooks/" + "123456789012345678/abcdefghijklmnopqrstuvwxyz0123",
        "digitalocean": "dop" + "_v1_" + "0123456789abcdef" * 4,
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


# ------------------------- name and value siblings, flags, query names -------------------------

@pytest.mark.parametrize("name,text", [
    ("a.json", json.dumps({"env": [{"name": "DB_PASSWORD", "value": "hunter2"}]})),
    ("a.json", json.dumps({"env": [{"value": "hunter2", "name": "DB_PASSWORD"}]})),
    ("a.json", json.dumps({"vars": [{"key": "API_TOKEN", "default": "hunter2"}]})),
    ("a.yaml", "env:\n  - name: DB_PASSWORD\n    value: hunter2\n  - name: HOST\n    value: example\n"),
    ("a.yaml", "env:\n  - value: hunter2\n    name: DB_PASSWORD\n  - name: HOST\n    value: example\n"),
    ("a.yml", "- name: DB_PASSWORD\n  value: \"hunter2\"\n"),
    ("a.yaml", "env:\n  - name: SECRET_KEY\n    value: |\n      hunter2\n      more\n"),
])
def test_the_value_next_to_a_secret_name_is_replaced(name, text):
    out = _clean(name, text)
    assert "hunter2" not in out and "more" not in out
    assert "<redacted>" in out


def test_a_value_next_to_an_ordinary_name_is_kept():
    yaml_out = _clean("a.yaml", "env:\n  - name: DB_PASSWORD\n    value: hunter2\n  - name: HOST\n    value: example\n")
    assert "value: example" in yaml_out
    json_out = _clean("a.json", json.dumps({"env": [{"name": "HOST", "value": "example"},
                                                    {"name": "DB_PASSWORD", "value": "hunter2"}]}))
    assert '"example"' in json_out and "hunter2" not in json_out


@pytest.mark.parametrize("name,text,secrets,kept", [
    ("a.json", json.dumps({"args": ["--api-key", "abc123def456", "--token", "tok999", "--port", "80"]}),
     ["abc123def456", "tok999"], ['"--port"', '"80"']),
    ("a.yaml", "args:\n  - --api-key\n  - abc123def456\n  - -p\n  - 8080\n", ["abc123def456"], ["- -p", "- 8080"]),
    ("a.yaml", 'args: ["--hf_token", "hf-abc123", "--x", "y"]\n', ["hf-abc123"], ['"--x", "y"']),
    ("a.log", "run --api_key abc123 --hf_token=zzz999 --pass wordy7 --port 80 -p 8080\n",
     ["abc123", "zzz999", "wordy7"], ["--port 80", "-p 8080"]),
    ("a.log", "curl -u someone:pa55word https://h/x\n", ["pa55word"], ["someone", "https://h/x"]),
    ("a.json", json.dumps({"cmd": "tool --api-key abc123def456 --verbose"}), ["abc123def456"], ["--verbose"]),
])
def test_a_secret_command_line_flag_is_cleaned_in_every_shape_it_arrives_in(name, text, secrets, kept):
    out = _clean(name, text)
    for secret in secrets:
        assert secret not in out, (name, out)
    for keep in kept:
        assert keep in out, (name, out)


@pytest.mark.parametrize("name", ["a.log", "a.json"])
def test_a_flag_that_is_not_a_secret_keeps_its_value(name):
    text = '--port 8080 -p 22 --name bob --key-file ca.pem' if name == "a.log" else json.dumps(
        {"args": ["--port", "8080", "-p", "22", "--name", "bob"]})
    out = _clean(name, text)
    assert "8080" in out and "22" in out and "bob" in out


def test_query_names_that_carry_a_credential_are_cleaned():
    out = _clean("a.log", "GET /cb?code=oa7Hq91&state=keepme&sessionid=ss77&jwt=jj88&page=2&sid_key=zz\n")
    for secret in ("oa7Hq91", "ss77", "jj88", "zz"):
        assert secret not in out
    assert "state=keepme" in out and "page=2" in out


def test_one_list_of_secret_words_serves_keys_flags_and_query_names():
    for word in ("hf_token", "hf-token", "client_secret", "client-secret", "x_api_key", "x-api-key"):
        assert att._is_secret_key(word)
        out = _clean("a.log", f"run --{word} v4lue99 u?{word}=q5555\n")
        assert "v4lue99" not in out and "q5555" not in out, (word, out)


# --------------------------------- UTF-16, picture errors ---------------------------------

def test_a_utf16_text_file_with_a_byte_order_mark_is_read_and_cleaned():
    data = "password: hunter2\r\nhost: example\r\n".encode("utf-16")
    out = att.sanitize("ps.txt", data)
    text = out.data.decode("utf-8")
    assert "hunter2" not in text and "host: example" in text
    assert "UTF-16" in out.note


def test_a_utf16_file_that_is_cut_in_the_middle_of_a_character_is_refused_with_a_sentence():
    data = "password: x".encode("utf-16")[:-1]
    with pytest.raises(att.AttachmentRefused, match="UTF-16"):
        att.sanitize("ps.txt", data)


def test_an_error_while_a_picture_is_rebuilt_is_a_refusal_not_a_crash(monkeypatch):
    from PIL import ImageOps

    def boom(*_a, **_k):
        raise OSError("broken exif")
    monkeypatch.setattr(ImageOps, "exif_transpose", boom)
    with pytest.raises(att.AttachmentRefused, match="could not be cleaned"):
        att.sanitize("s.png", _png())


# ------------------------------ time on padded and hostile input ------------------------------

def test_no_cleaning_pattern_takes_long_on_a_megabyte_of_padding_or_repetition():
    import subprocess
    import sys
    code = r'''
import sys, time
from localm.bugreport import attachments as att
n = 1_000_000
def rep(unit): return (unit * (n // len(unit) + 1))[:n]
shapes = {
    "spaces": " " * n, "spaces then x": " " * (n - 1) + "x", "tabs": "\t" * n,
    "indented keys": rep("   a:\n"), "double quotes": '"' * n, "single quotes": "'" * n,
    "dashes": "-" * n, "dash space": rep("- "), "a colon": rep("a:"), "key equals": rep("key="),
    "backslashes": "\\" * n, "newlines": "\n" * n, "one long line": "word " * (n // 5),
    "braces": "{" * n, "json pairs": rep('"a": "b", '), "flags": rep("--a "), "short flags": rep("-p "),
    "bearer": rep("Bearer "), "authorization": rep("authorization:"), "urls": rep("http://"),
    "queries": rep("?a=b&"), "percent": rep("%3A%5C"), "emails": rep("a@b."), "paths": rep("C:\\Users\\x\\"),
    "names": rep("name: DB_PASSWORD\n"), "items": rep("- name: DB_PASSWORD\n  value: x\n"),
    "client": rep("mysql -u a "), "continued": rep("a = b\\\n"),
    "slash runs": rep("a/"), "backslash runs": rep("a\\"), "docker": rep("docker login x "),
    "redis": rep("redis-cli x "), "setx": rep("setx a "), "argv": rep("['mysql',"),
    "secure string": rep("ConvertTo-SecureString "), "fields": rep("n_tokens=1, "),
}
worst = 0.0
for name, text in shapes.items():
    for file in ("a.log", "a.json"):
        t = time.perf_counter()
        try:
            att.sanitize(file, text.encode())
        except att.AttachmentRefused:
            pass
        took = time.perf_counter() - t
        worst = max(worst, took)
        print(f"{took:.2f} {file} {name}", flush=True)
print(f"worst {worst:.2f}")
'''
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240,
                          creationflags=flags, cwd=str(Path(__file__).resolve().parents[1]))
    assert done.returncode == 0, done.stderr[-500:]
    slow = [line for line in done.stdout.splitlines()
            if not line.startswith("worst") and float(line.split()[0]) > 15.0]
    assert slow == []


# ------------------------- encoded and WSL home paths, replace staging -------------------------

@pytest.mark.parametrize("text", [
    "opened C%3A%5CUsers%5Cbobbuilder%5Cdocs%5Cx.txt now\n",
    "opened c%3a%2fUsers%2fbobbuilder%2fdocs%2fx.txt now\n",
    "at \\\\wsl.localhost\\Ubuntu\\home\\bobbuilder\\proj\\x.py\n",
    "at \\\\wsl$\\Debian\\home\\bobbuilder\\proj\n",
    "at //wsl.localhost/Ubuntu/home/bobbuilder/proj\n",
])
def test_an_encoded_home_path_and_a_wsl_home_path_lose_the_account_name(text):
    out = _clean("a.log", text)
    assert "bobbuilder" not in out
    assert "<redacted>" in out
    assert _clean("a.json", json.dumps({"p": text})).count("bobbuilder") == 0


def test_text_with_percent_signs_that_is_not_a_path_is_left_alone():
    out = _clean("a.log", "progress 100%25 done and %zz kept\n")
    assert out == "progress 100%25 done and %zz kept\n"


def test_staging_a_replacement_keeps_the_name_and_drops_the_old_file_in_one_step():
    st = att.Staging()
    first_id, first = st.stage(att.sanitize("a.png", _png_bytes()), "bug")
    new_id, new = st.stage(att.sanitize("a.png", _png_bytes()), "bug", replaces=first_id)
    assert new.name == first.name
    assert [k for k, _ in st.items("bug")] == [new_id]


def test_a_replacement_that_passes_a_limit_leaves_the_old_file(monkeypatch):
    st = att.Staging()
    first_id, _ = st.stage(att.sanitize("a.png", _png_bytes()), "bug")
    monkeypatch.setattr(att, "MAX_TOTAL_BYTES", 10)
    with pytest.raises(att.AttachmentRefused):
        st.stage(att.sanitize("b.png", _png_bytes()), "bug", replaces=first_id)
    assert [k for k, _ in st.items("bug")] == [first_id]


# --------------------- client passwords, token counts, continuation lines ---------------------

@pytest.mark.parametrize("line,secret,kept", [
    ("mysql -u root -pSECRET db1 -e 'select 1'", "SECRET", "db1"),
    ("mysqldump -uroot -pS3cr3t db > x.sql", "S3cr3t", "db >"),
    ("7z a -pHunter2 out.7z f.txt", "Hunter2", "out.7z"),
    ("sshpass -p hunter2 ssh host", "hunter2", "ssh host"),
])
def test_a_password_given_to_a_known_client_command_is_replaced_and_the_next_word_stays(line, secret, kept):
    out = _clean("a.log", line + "\n")
    assert secret not in out and kept in out
    assert "-p<redacted>" in out or "-p <redacted>" in out


@pytest.mark.parametrize("line", [
    "mysql -u root -p db1", "run --port 80 -p 8080", "psql -p 5432 -h host db", "tool -pABC db",
])
def test_a_port_or_an_unknown_command_or_a_bare_p_is_left_alone(line):
    assert _clean("a.log", line + "\n") == line + "\n"


@pytest.mark.parametrize("line", [
    "token count: 512", "max_tokens=4096", "prompt_tokens: 900", "tokens per second: 21.4",
    "--token-count 5", "key = 4096", "completion_tokens: 7", "token_limit = 8192", "n_tokens: 12",
])
def test_the_figures_a_report_is_about_are_kept(line):
    assert _clean("a.log", line + "\n") == line + "\n"


@pytest.mark.parametrize("line,secret", [
    ("password: 12345", "12345"), ("pin: 9999", "9999"), ("secret = 42", "42"), ("token: 123456", "123456"),
    ("token count: abc123xyz", "abc123xyz"), ("tokens: sk-abc-123456", "abc-123456"),
    ("api_key: 7", "7"), ("--password 4242", "4242"),
])
def test_a_number_under_a_secret_name_and_a_non_figure_under_a_count_name_still_go(line, secret):
    out = _clean("a.log", line + "\n")
    assert secret not in out and "<redacted>" in out


def test_json_counts_are_kept_and_credentials_are_not():
    out = json.loads(_clean("a.json", json.dumps(
        {"max_tokens": 4096, "token_count": 5, "usage": {"prompt_tokens": 9}, "token": 123, "password": 5})))
    assert out["max_tokens"] == 4096 and out["token_count"] == 5 and out["usage"] == {"prompt_tokens": 9}
    assert out["token"] == "<redacted>" and out["password"] == "<redacted>"


def test_a_value_continued_after_a_backslash_is_replaced_in_full():
    out = _clean("a.txt", "password = abc\\\n  continued\\\n  last\nafter: kept\n")
    assert "continued" not in out and "last" not in out and "abc" not in out
    assert "after: kept" in out
    flag = _clean("a.log", "docker run \\\n  --password \\\n  hunter2 \\\n  img\n")
    assert "hunter2" not in flag and "img" in flag and flag.count("\\") == 3


def test_a_secret_flag_with_no_value_does_not_take_the_backslash_for_one():
    assert _clean("a.log", "run --token \\\n  other\n").splitlines()[0].rstrip().endswith("\\")


# --------------------------- staged files belong to the caller ---------------------------

def test_a_staged_file_can_only_be_used_by_the_caller_that_staged_it():
    st = att.Staging()
    mine = lambda who: (lambda owner: owner is None or owner == who)  # noqa: E731
    a_id, _ = st.stage(att.sanitize("a.png", _png_bytes()), "bug", owner="alice")
    b_id, _ = st.stage(att.sanitize("b.png", _png_bytes()), "bug", owner="bob")
    assert [k for k, _ in st.items("bug", mine("alice"))] == [a_id]
    assert [k for k, _ in st.items("bug", lambda owner: True)] == [a_id, b_id]
    with pytest.raises(att.AttachmentRefused):
        st.get(a_id, mine("bob"))
    with pytest.raises(att.AttachmentRefused):
        st.take([a_id], mine("bob"))
    st.drop(a_id, mine("bob"))
    assert st.get(a_id, mine("alice"))


def test_the_limits_of_a_group_count_each_callers_own_files_and_a_replace_must_be_allowed():
    st = att.Staging()
    for i in range(att.MAX_FILES):
        st.stage(att.sanitize(f"a{i}.png", _png_bytes()), "bug", owner="alice")
    st.stage(att.sanitize("b.png", _png_bytes()), "bug", owner="bob")
    a_first = st.items("bug")[0][0]
    with pytest.raises(att.AttachmentRefused):
        st.stage(att.sanitize("x.png", _png_bytes()), "bug", replaces=a_first, owner="bob",
                 allowed=lambda owner: owner == "bob")
    assert a_first in [k for k, _ in st.items("bug")]


# -------------------------------- more time shapes -----------------------------------

def test_repeated_name_lines_are_cleaned_in_linear_time():
    import time
    text = "name: DB_PASSWORD\n" * 8000 + "- name: DB_PASSWORD\n  value: x\n" * 4000
    start = time.perf_counter()
    att.sanitize("a.yaml", text.encode())
    assert time.perf_counter() - start < 10.0


# ---------- secrets in every shape the cleaning recognises, and the figures it keeps ----------

_SHAPES = [
    # (file, text, values that must be gone, text that must stay)
    ("a.txt", "[openai]\nkey = Zq9SECRETvalue123456789\nmodel = gpt-4\n",
     ["Zq9SECRETvalue123456789"], ["model = gpt-4"]),
    ("a.json", '{"openai": {"key": "abcSECRETvalue99"}, "model": "gpt-4"}', ["abcSECRETvalue99"], ['"gpt-4"']),
    ("a.yaml", "openai:\n  key: abcSECRETvalue99\n  model: gpt-4\n", ["abcSECRETvalue99"], ["model: gpt-4"]),
    ("a.log", "key = 4096\nkey: 42\nkey: true\n", [], ["key = 4096", "key: 42", "key: true"]),
    ("a.log", "key: A1B2-C3D4-E5F6-G7H8\nkey = a1b2c3d4-9f8e\nkey = gpt-4\nkey: llama-3.1-8b\n",
     ["A1B2-C3D4-E5F6-G7H8", "a1b2c3d4-9f8e", "gpt-4", "llama-3.1-8b"], []),
    ("a.yaml", "license:\n  key: ABCD-1234-EFGH-5678\n  seats: 5\n", ["ABCD-1234-EFGH-5678"], ["seats: 5"]),
    ("a.json", '{"license": {"key": "A1B2-C3D4-E5F6-G7H8"}}', ["A1B2-C3D4-E5F6-G7H8"], []),
    ("a.log", "PGPASSWORD=hunter2 psql\nDBPASSWORD=dbpw1\nOPENAIAPIKEY=oaikey9\nSECRETKEY=seckey8\nGITHUB_PAT=ghpat7\n",
     ["hunter2", "dbpw1", "oaikey9", "seckey8", "ghpat7"], []),
    ("a.log", 'mysql -p"x y z" db\n7z a -p"quotedpw" o.7z f\nsshpass -p \'spacedpw one\' ssh h\n',
     ["x y z", "quotedpw", "spacedpw"], ["db", "o.7z", "ssh h"]),
    ("a.log", "MYSQL.EXE -u root -pUPPERPW db\nC:\\Program Files\\MySQL\\bin\\mysql.exe -u r -pWINPW db\n/usr/bin/mysql -u r -pNIXPW db\n",
     ["UPPERPW", "WINPW", "NIXPW"], ["-u root", "db"]),
    ("a.log", "['mysql','-u','root','-pARGVPW']\n[\"7z\", \"a\", \"-pARGVPW2\", \"f\"]\n",
     ["ARGVPW"], ["'-u'"]),
    ("a.log", "mysql -u root \\\n  -pPREVLINEPW db\n", ["PREVLINEPW"], ["mysql -u root", "db"]),
    ("a.log", "Connect -Password (ConvertTo-SecureString 'PSsecretpw' -AsPlainText -Force)\n",
     ["PSsecretpw"], ["-AsPlainText -Force"]),
    ("a.log", "setx OPENAI_API_KEY sk-abc123\nsetx PATH C:\\bin\n", ["sk-abc123"], ["setx PATH C:\\bin"]),
    ("a.log", "docker login -u me -p dockerpw reg.example\nredis-cli -a redispw ping\n",
     ["dockerpw", "redispw"], ["reg.example", "ping"]),
    ("a.log", "n_tokens=512, n_ctx=4096, n_batch=512\nprompt_tokens: 12, completion_tokens: 30\n"
              "token_type: bearer\ntoken_expires_in: 3600\ntokens per second: 21.4, load time: 3 ms\n",
     [], ["n_tokens=512, n_ctx=4096, n_batch=512", "prompt_tokens: 12, completion_tokens: 30",
          "token_type: bearer", "token_expires_in: 3600", "tokens per second: 21.4"]),
    ("a.log", "n_tokens=512, password=hunter9\n", ["hunter9"], ["n_tokens=512"]),
]


@pytest.mark.parametrize("name,text,gone,stays", _SHAPES)
def test_every_recognised_shape_loses_its_secret_and_keeps_its_figures(name, text, gone, stays):
    out = _clean(name, text)
    for secret in gone:
        assert secret not in out, (secret, out)
    for kept in stays:
        assert kept in out, (kept, out)
    if gone:
        assert "<redacted>" in out
