# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attachments in a saved bug report: the section in the report text, the digest, the
staging area and its limits, and what is and is not written while a file is staged.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from localm import bugreport
from localm.bugreport import assembly
from localm.bugreport import attachments as att
from localm.bugreport._common import MAINTAINER_EMAIL

GOLDEN = Path(__file__).parent / "fixtures" / "bugreport_attachments" / "golden_report.md"

_CONTEXT = {
    "what_i_did": "chatting", "what_i_expected": "a reply", "what_happened": "it froze",
    "client": {"userAgent": "UA", "page": "#settings", "viewport": "100x100", "console": []},
}


@pytest.fixture
def fixed_diagnostics(monkeypatch):
    monkeypatch.setattr(assembly, "collect_diagnostics", lambda context=None: {
        "loaded_model": {"model": "tiny", "loaded": True, "backend": "llamacpp",
                         "effective_ctx_max": 4096},
        "session_mode": "privacy", "debug_mode": False, "enabled_plugins": ["gui"],
        "localm_version": "0.0.0-golden", "python": "3.12", "platform": "TestOS",
        "machine": "x86_64"})
    monkeypatch.setattr(assembly, "_ring_activity", lambda: [])


def _report(**extra) -> str:
    return assembly.build_report("it froze", context={**_CONTEXT, **extra}).replace(
        MAINTAINER_EMAIL, "<maintainer>")


def _json_file(name="flow.json", **fields) -> att.Attachment:
    body = {"note": "hello", **fields}
    return att.sanitize(name, json.dumps(body).encode())


# ------------------------------ the report text ------------------------------

def test_a_report_without_attachments_is_unchanged(fixed_diagnostics):
    golden = GOLDEN.read_text(encoding="utf-8")
    assert _report() == golden
    assert _report(attachments=[]) == golden


def test_the_section_sits_between_what_happened_and_app_state(fixed_diagnostics):
    lines = _report(attachments=[_json_file()]).split("\n")
    assert lines.index("## What happened") < lines.index("## Attachments") < lines.index("## App state")
    assert "- Model: tiny (loaded), backend llamacpp, ctx<=4096" == lines[lines.index("## App state") + 1]


def _worker_accepts(text: str) -> bool:
    """The structure check of tools/bugreport-proxy/worker.js isLocalmBuiltReport for
    the in-app reporter's shape."""
    lines = [ln.strip() for ln in text.lstrip("﻿").split("\n")]
    first = next((i for i, ln in enumerate(lines) if ln), None)
    if first is None or not lines[first].startswith("# localm bug report:"):
        return False
    at = first + 1
    for heading, nxt in (("## What I was doing", None), ("## What happened", None),
                         ("## App state", "- Model: "), ("## Environment", "- localm: ")):
        while at < len(lines) and not (lines[at] == heading and (
                nxt is None or (at + 1 < len(lines) and lines[at + 1].startswith(nxt)))):
            at += 1
        if at >= len(lines):
            return False
        at += 2 if nxt else 1
    return True


def test_the_proxy_still_accepts_a_report_with_attachments(fixed_diagnostics):
    assert _worker_accepts(_report())
    assert _worker_accepts(_report(attachments=[_json_file(), _json_file("b.json")]))


def test_the_section_lists_each_file_with_its_digest_and_never_inlines_text(fixed_diagnostics):
    item = _json_file(secret_note="x")
    text = _report(attachments=[item])
    assert (f"- flow.json (text/plain, {len(item.data)} bytes, sha256 {item.sha256}, "
            "uploaded when the report is sent)") in text
    assert "### flow.json" not in text and "```" not in text and '"note": "hello"' not in text


def test_no_content_of_a_file_is_in_the_report_text(fixed_diagnostics):
    nasty = att.sanitize("n.md", b"```\n</details>\n@someone #123\n````\n## App state\nsecret-looking line\n")
    text = _report(attachments=[nasty])
    assert "</details>" not in text and "@someone #123" not in text and "secret-looking line" not in text
    assert text.count("## App state") == 1


def test_the_lines_that_list_files_are_taken_out_of_what_is_filed(fixed_diagnostics):
    item = _json_file()
    text = _report(attachments=[item])
    assert att.file_line(item) in text
    filed = att.strip_file_lines(text)
    assert att.file_line(item) not in filed and "sha256" not in filed
    assert "## Attachments" not in filed
    assert filed.count("## What happened") == 1 and "## App state" in filed
    assert att.strip_file_lines(_report()) == _report()


def test_a_heading_with_other_text_under_it_stays_when_the_file_lines_go():
    text = "## Attachments\nnote from the person\n" + att.file_line(_json_file()) + "\n\n## App state\n"
    out = att.strip_file_lines(text)
    assert "## Attachments" in out and "note from the person" in out and "sha256" not in out


def test_pictures_cannot_be_put_in_a_report_yet(fixed_diagnostics):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), 0).save(buf, "PNG")
    pic = att.sanitize("a.png", buf.getvalue())
    with pytest.raises(att.AttachmentRefused) as e:
        _report(attachments=[pic])
    assert "a.png" in e.value.reason
    sendable, reason = att.file_capability()
    assert sendable is False and reason


def test_a_text_file_the_server_cannot_take_is_refused_like_a_picture(fixed_diagnostics, monkeypatch):
    from localm.bugreport import transport
    monkeypatch.setattr(transport, "attachments_supported",
                        lambda *a, kind="image", **k: (False, "The bug-report server cannot take text files yet."))
    item = att.sanitize("a.txt", b"hello")
    with pytest.raises(att.AttachmentRefused) as e:
        _report(attachments=[item])
    assert "a.txt" in e.value.reason and "text files" in e.value.reason
    assert att.unsendable_reason(item) == "The bug-report server cannot take text files yet."
    assert att.unsendable_reason(item, ask_server=False) is None


def test_no_limit_on_the_text_of_a_report_remains():
    assert not hasattr(att, "INLINE_BUDGET_CHARS") and not hasattr(att, "text_chars")


def test_a_json_file_whose_indented_form_passes_the_limit_is_refused_when_it_is_cleaned(monkeypatch):
    monkeypatch.setattr(att, "MAX_TEXT_OUT_BYTES", 2000)
    body = json.dumps({"rows": list(range(1000))}).encode()
    assert len(body) < att.MAX_TEXT_BYTES
    with pytest.raises(att.AttachmentRefused) as e:
        att.sanitize("big.json", body)
    assert "big.json" in e.value.reason and "once it is cleaned" in e.value.reason


def test_a_deeply_nested_json_is_refused_before_its_indented_form_is_built(monkeypatch):
    monkeypatch.setattr(att, "MAX_TEXT_OUT_BYTES", 200_000)
    depth = 400
    body = ("[" * depth + ",".join(["1"] * 3000) + "]" * depth).encode()
    produced = []

    class Counting(json.JSONEncoder):
        def iterencode(self, o, _one_shot=False):
            for chunk in super().iterencode(o, _one_shot):
                produced.append(len(chunk))
                yield chunk

    monkeypatch.setattr(att.json, "JSONEncoder", Counting)
    with pytest.raises(att.AttachmentRefused):
        att.sanitize("deep.json", body)
    assert 0 < sum(produced) < 210_000


def test_a_file_accepted_when_it_was_staged_is_never_refused_for_its_size_later():
    big = att.sanitize("flow.json", json.dumps({"nodes": [{"id": i, "type": "KSampler", "w": [1, 2, 3]}
                                                          for i in range(8000)]}).encode())
    assert len(big.data) <= att.MAX_TEXT_OUT_BYTES
    att.check_batch([big])


# ------------------------------ saving and the digest ------------------------------

def test_the_digest_covers_the_attached_text(fixed_diagnostics):
    a = _report(attachments=[_json_file(note2="one")])
    b = _report(attachments=[_json_file(note2="two")])
    assert bugreport.report_digest(a) != bugreport.report_digest(b)


def test_saving_writes_the_text_into_the_report_file(fixed_diagnostics):
    path = bugreport.save_user_report("chatting", what_happened="it froze",
                                      attachments=[_json_file()])
    text = path.read_text(encoding="utf-8")
    assert "## Attachments" in text and '"note": "hello"' not in text
    saved = list(att.sidecar_dir(path).glob("01-*"))
    assert [p.name for p in saved] == ["01-flow.json"] and b'"note": "hello"' in saved[0].read_bytes()


def test_a_report_over_the_server_cut_is_refused_before_anything_is_written(
        fixed_diagnostics, monkeypatch):
    from localm.config import home_dir
    monkeypatch.setattr(att, "REPORT_MAX_CHARS", 600)
    monkeypatch.setattr("localm.bugreport.persistence.REPORT_MAX_CHARS", 600)
    before = sorted((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").is_dir() else []
    with pytest.raises(att.AttachmentRefused) as e:
        bugreport.save_user_report("chatting", what_happened="it froze " * 80,
                                   attachments=[att.sanitize("a.txt", b"y")])
    assert "600" in e.value.reason
    after = sorted((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").is_dir() else []
    assert before == after


# ------------------------------ staging ------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_staging_expires_and_caps_count_and_total():
    clock = Clock()
    st = att.Staging(clock=clock, ttl=60)
    key, item = st.stage(att.sanitize("a.txt", b"hello"))
    assert len(key) == 32 and st.get(key) == item
    clock.now += 61
    with pytest.raises(att.AttachmentRefused):
        st.get(key)
    for i in range(att.MAX_FILES):
        st.stage(att.sanitize(f"f{i}.txt", b"x"))
    with pytest.raises(att.AttachmentRefused):
        st.stage(att.sanitize("one-more.txt", b"x"))


def test_staging_total_cap(monkeypatch):
    monkeypatch.setattr(att, "MAX_TOTAL_BYTES", 15)
    st = att.Staging()
    st.stage(att.sanitize("a.txt", b"x" * 10))
    with pytest.raises(att.AttachmentRefused):
        st.stage(att.sanitize("b.txt", b"x" * 10))


def test_a_repeated_name_gets_a_numeral_and_ids_are_unguessable():
    st = att.Staging()
    k1, a = st.stage(att.sanitize("shot.txt", b"1"))
    k2, b = st.stage(att.sanitize("shot.txt", b"2"))
    assert (a.name, b.name) == ("shot.txt", "shot-2.txt")
    assert k1 != k2 and all(len(k) == 32 and int(k, 16) >= 0 for k in (k1, k2))
    with pytest.raises(att.AttachmentRefused):
        st.take(["0" * 32])
    with pytest.raises(att.AttachmentRefused):
        st.take([k1, k1])


def test_take_leaves_the_files_staged_until_released():
    st = att.Staging()
    k, item = st.stage(att.sanitize("a.txt", b"hello"))
    assert st.take([k]) == [item]
    assert st.take([k]) == [item]
    st.release([k])
    with pytest.raises(att.AttachmentRefused):
        st.take([k])


def test_nothing_is_written_while_a_file_is_staged(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    from localm.bugreport import diagnostics
    ring_before = list(diagnostics._ring_activity())
    caplog.set_level(logging.DEBUG)
    st = att.Staging()
    st.stage(att.sanitize("a.json", b'{"password": "hunter2"}'))
    assert not (tmp_path / "home").exists()
    assert [p for p in tmp_path.rglob("*")] == []
    assert list(diagnostics._ring_activity()) == ring_before
    assert [r for r in caplog.records if "hunter2" in r.getMessage()] == []
    assert os.listdir(tmp_path) == []


@pytest.fixture(autouse=True)
def _picture_server_takes_text_but_not_pictures(monkeypatch):
    """No test asks a real bug-report server: by default it takes text files, not pictures."""
    from localm.bugreport import transport
    monkeypatch.setattr(
        transport, "attachments_supported",
        lambda *a, kind="image", **k: (True, "") if kind == "text"
        else (False, "The bug-report server cannot store pictures yet."))
