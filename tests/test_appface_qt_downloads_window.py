# SPDX-License-Identifier: AGPL-3.0-or-later
"""A real Linux app window saves what its page downloads, byte for byte.

A child process runs a QtWebEngine window on Qt's offscreen platform with
localm's download handler installed and the save dialog replaced by one that
answers at once. Needs the ``desktop`` extra.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="the Qt window is the Linux app window")

REPO = Path(__file__).resolve().parents[1]
BIG_MIB = 90

DRIVER = r'''
import json, os, sys, threading, time
out = sys.argv[1]
import webview
from localm import appface
from qtpy.QtCore import QTimer
from webview.platforms import qt

install = os.environ.get("DRIVER_WITHOUT_FIX") != "1"
asked, boxes, errors, answers = [], [], [], {}
sys.excepthook = lambda t, v, tb: errors.append(t.__name__ + ": " + str(v))

def get_save_file_name(parent, title, path, *rest):
    asked.append(os.path.basename(path))
    if case in answers:
        return answers[case], ""
    os.makedirs(os.path.join(out, case), exist_ok=True)
    return os.path.join(out, case, os.path.basename(path)), ""

qt.QFileDialog.getSaveFileName = staticmethod(get_save_file_name)
def show(box):
    boxes.append([case, box.text()])
    labels = {b.text().replace("&", ""): b for b in box.buttons()}
    wanted = {"ask-wait": "Wait", "ask-quit": "Quit anyway"}.get(case)
    if wanted == "Wait":
        QTimer.singleShot(200, labels[wanted].click)
    elif wanted:
        # At once, while the file is certainly still being written.
        labels[wanted].click()

qt.QMessageBox.show = show
webview.settings["ALLOW_DOWNLOADS"] = True
went = []
noted = {}
if install:
    problem = appface._fix_qt_downloads()
    assert problem == "", problem
    save = qt.BrowserView.on_download_requested

    def save_then_ask(view, download):
        save(view, download)
        noted[case] = [os.path.basename(f) for _, files in appface._temp_files.values() for f in files]
        # Asked before the event loop runs again, so the file is being saved.
        if case.startswith("ask-"):
            appface._ask_before_closing(view.uid, lambda a=case: went.append(
                [a, sorted(n for _, _, ns in os.walk(os.path.join(out, a)) for n in ns)]))

    qt.BrowserView.on_download_requested = save_then_ask

case = ""
window = webview.create_window("t", html="<!doctype html><meta charset=utf-8><body></body>")

def link(body, name, mime="text/plain"):
    return ("const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([%s],{type:%s}));"
            "a.download=%s;a.click();URL.revokeObjectURL(a.href);"
            % (json.dumps(body), json.dumps(mime), json.dumps(name)))

def writing():
    return any(n.endswith(".download") for _, _, names in os.walk(out) for n in names)

def run(name, js, until=None):
    """Start one case and wait for it: at least two seconds, then until no file
    is still being written and *until*, when given, holds."""
    global case
    case = name
    window.evaluate_js("(function(){" + js + "})()")
    time.sleep(2)
    # Without the handler nothing is ever written, so there is nothing to wait for.
    deadline = time.monotonic() + (120 if install else 0)
    while time.monotonic() < deadline and (writing() or (until and not until())):
        time.sleep(0.2)

def go():
    try:
        window.events.loaded.wait(30)
        time.sleep(1)
        run("text", link("hello text", "My chat.md"))
        run("special", link("s", "\u00dc ber #1 100% [a]; (b)'s \u65e5.txt"))
        run("datauri", "const a=document.createElement('a');a.href='data:text/plain;base64,aGVsbG8=';"
                       "a.download='data.txt';document.body.appendChild(a);a.click();a.remove();")
        run("player", "const p=document.createElement('audio');p.dataset.downloadName='My song.flac';"
                      "p.src=URL.createObjectURL(new Blob(['pcm'],{type:'audio/flac'}));"
                      "document.body.appendChild(p);const a=document.createElement('a');"
                      "a.href=p.src;a.download='';a.click();")
        run("unnamed", "const a=document.createElement('a');a.href=URL.createObjectURL("
                       "new Blob(['x'],{type:'text/plain'}));a.download='';a.click();")
        run("long", link("l", "n" * 300 + ".txt"))
        existing = os.path.join(out, "existing.txt")
        with open(existing, "w") as f:
            f.write("an older and much longer content")
        answers["overwrite"] = existing
        run("overwrite", link("new", "existing.txt"))
        answers["cancel"] = ""
        run("cancel", link("c", "c.txt"))
        locked = os.path.join(out, "locked")
        os.makedirs(locked)
        os.chmod(locked, 0o500)
        answers["unwritable"] = os.path.join(locked, "u.txt")
        run("unwritable", link("u", "u.txt"))
        os.chmod(locked, 0o700)
        run("several", "for(const n of ['one.txt','two.txt','three.txt']){const a=document.createElement('a');"
                       "a.href=URL.createObjectURL(new Blob([n]));a.download=n;a.click();}",
            lambda: all(os.path.exists(os.path.join(out, "several", n + ".txt"))
                        for n in ("one", "two", "three")))
        run("big", "const c=new Uint8Array(1<<20);for(let i=0;i<c.length;i++)c[i]=(i*31)&255;"
                   "const a=document.createElement('a');a.href=URL.createObjectURL("
                   "new Blob(Array(%d).fill(c)));a.download='big.bin';a.click();" % BIG,
            lambda: os.path.exists(os.path.join(out, "big", "big.bin"))
            and os.path.getsize(os.path.join(out, "big", "big.bin")) == BIG << 20)
        for answer in ("ask-wait", "ask-quit") if install else ():
            run(answer, "const c=new Uint8Array(1<<20);const a=document.createElement('a');"
                        "a.href=URL.createObjectURL(new Blob(Array(%d).fill(c)));"
                        "a.download='q.bin';a.click();" % BIG,
                lambda wanted=answer: any(w[0] == wanted for w in went))
    except Exception as e:
        errors.append("driver " + type(e).__name__ + ": " + str(e))
    finally:
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"asked": asked, "boxes": boxes, "errors": errors, "went": went,
                       "noted": noted}, f)
        window.destroy()

webview.start(go, gui="qt")
'''


def _run(tmp_path, without_fix: bool):
    pytest.importorskip("webview")
    pytest.importorskip("qtpy")
    pytest.importorskip("PyQt6.QtWebEngineCore")
    out = tmp_path / "out"
    home = tmp_path / "home"
    out.mkdir()
    home.mkdir()
    script = tmp_path / "driver.py"
    script.write_text(f"BIG = {BIG_MIB}\n" + DRIVER, encoding="utf-8")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(REPO),
               HOME=str(home), LOCALM_HOME=str(home / "localm"),
               XDG_CACHE_HOME=str(home / "cache"), XDG_DATA_HOME=str(home / "data"),
               DRIVER_WITHOUT_FIX="1" if without_fix else "0")
    env.pop("WAYLAND_DISPLAY", None)
    env.pop("DISPLAY", None)
    proc = subprocess.run([sys.executable, str(script), str(out)], env=env, timeout=240,
                          capture_output=True, text=True, errors="replace")
    report = out / "report.json"
    assert report.is_file(), f"the window run ended without a report:\n{proc.stderr[-4000:]}"
    return out, json.loads(report.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _written(out: Path) -> dict:
    """Every file the run left under *out*, by its path below *out*."""
    return {p.relative_to(out).as_posix(): p for p in out.rglob("*")
            if p.is_file() and p.name != "report.json"}


def test_the_real_window_saves_every_download(tmp_path):
    out, report = _run(tmp_path, without_fix=False)
    assert report["errors"] == []
    written = _written(out)
    assert written["text/My chat.md"].read_bytes() == b"hello text"
    assert written["special/\u00dc ber #1 100% [a]; (b)'s \u65e5.txt"].read_bytes() == b"s"
    assert written["datauri/data.txt"].read_bytes() == b"hello"
    assert written["player/My song.flac"].read_bytes() == b"pcm"
    [unnamed] = [n for n in written if n.startswith("unnamed/")]
    assert unnamed.endswith(".txt")
    [long_name] = [n for n in written if n.startswith("long/")]
    assert long_name.endswith(".txt") and written[long_name].read_bytes() == b"l"
    assert written["existing.txt"].read_bytes() == b"new"
    assert not [n for n in written if n.startswith(("cancel/", "locked/"))]
    for name in ("one.txt", "two.txt", "three.txt"):
        assert written[f"several/{name}"].read_bytes() == name.encode()
    chunk = bytes((i * 31) & 255 for i in range(1 << 20))
    expected = hashlib.sha256(chunk * BIG_MIB).hexdigest()
    assert _sha(written["big/big.bin"]) == expected
    # The file Chromium collects the data in was found while the download ran.
    [collected] = report["noted"]["big"]
    assert collected.startswith(".org.chromium.Chromium.")
    assert [case for case, _ in report["boxes"]] == ["unwritable", "ask-wait", "ask-quit"]
    assert "u.txt" in report["boxes"][0][1]
    assert report["boxes"][1][1] == "q.bin is still being saved."
    # Wait went on once the file was there; Quit anyway left neither it nor a part.
    assert report["went"] == [["ask-wait", ["q.bin"]], ["ask-quit", []]]
    assert written["ask-wait/q.bin"].stat().st_size == BIG_MIB << 20


def test_without_the_handler_the_real_window_saves_nothing(tmp_path):
    out, report = _run(tmp_path, without_fix=True)
    assert any("setPath" in e for e in report["errors"]), report["errors"]
    # existing.txt is the file the driver itself puts there.
    assert sorted(_written(out)) == ["existing.txt"]
