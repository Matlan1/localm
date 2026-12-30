# SPDX-License-Identifier: AGPL-3.0-or-later
"""A save the system refuses part way leaves the file as it was. The refusal is real: the process's
file-size limit is set below what is written."""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import signal
from types import SimpleNamespace

import pytest

from localm import storekit

cut = pytest.mark.skipif(os.name == "nt", reason="needs the POSIX file-size limit")


@contextlib.contextmanager
def cut_after(size):
    import resource
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    was = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, old[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old)
        signal.signal(signal.SIGXFSZ, was)


def attempt(call):
    with contextlib.suppress(OSError), cut_after(20):
        call()


def left(folder):
    return sorted(p.name for p in folder.iterdir())


@cut
def test_saving_the_chat_over_an_earlier_one(tmp_path):
    from localm.cli.chat import _save_chat
    chat = tmp_path / "chat.json"
    chat.write_bytes(b'[{"role": "user", "content": "the earlier chat"}]')

    attempt(lambda: _save_chat([{"role": "user", "content": "new " * 40}], str(chat)))

    assert chat.read_bytes() == b'[{"role": "user", "content": "the earlier chat"}]'
    assert left(tmp_path) == ["chat.json"]


@cut
def test_saving_the_coder_history_over_an_earlier_one(tmp_path):
    from localm.plugins.coder.agent.session import _SessionMixin
    history = tmp_path / "conversation.json"
    history.write_bytes(b'[{"role": "user", "content": "the earlier history"}]')
    agent = SimpleNamespace(_messages=[{"role": "user", "content": "new " * 40}])

    attempt(lambda: _SessionMixin.save_history(agent, history))

    assert history.read_bytes() == b'[{"role": "user", "content": "the earlier history"}]'


@cut
def test_the_folders_to_wait_for(tmp_path, monkeypatch):
    from localm import datawait
    importlib.reload(datawait)
    root, data = tmp_path / "install", tmp_path / "data"
    root.mkdir()
    data.mkdir()
    (data / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("LOCALM_CONTAINER_IMAGE", raising=False)
    monkeypatch.setattr(datawait, "_mount_of", str)
    (root / datawait.SEEN).write_text(json.dumps({"/mnt/other": "/mnt"}), encoding="utf-8")

    attempt(lambda: datawait.record(data, root))

    assert datawait._seen(root) == {"/mnt/other": "/mnt"}


@cut
def test_the_chosen_backend(tmp_path):
    from localm.setup_llama import runtime_dir
    assert runtime_dir._record_backend_choice(tmp_path, "cuda", "driver too old")
    marker = tmp_path / runtime_dir._CHOICE_MARKER
    before = marker.read_bytes()

    attempt(lambda: runtime_dir._record_backend_choice(tmp_path, "vulkan", "declined"))

    assert marker.read_bytes() == before


@cut
def test_the_marker_of_an_installed_plugin_and_the_plugins_left_off(tmp_path, monkeypatch):
    from localm.plugins import engine, loadmark
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    src, dest = tmp_path / "src", tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    (src / "plugin.toml").write_text("", encoding="utf-8")
    engine._write_store_install(dest, src)
    marker = (dest / engine._PLUGIN_MARKER).read_bytes()
    loadmark._write_off({"image", "video"})
    off = loadmark._folder() / loadmark._OFF
    before = off.read_bytes()

    attempt(lambda: engine._write_store_install(dest, src))
    attempt(lambda: loadmark._write_off({"image", "video", "music", "voice"}))

    assert (dest / engine._PLUGIN_MARKER).read_bytes() == marker
    assert off.read_bytes() == before


def test_two_timed_names_in_one_second_differ(monkeypatch):
    monkeypatch.setattr(storekit.time, "strftime", lambda fmt: "20261230_101010")

    names = {storekit.timed_name("image_", ".png") for _ in range(20)}

    assert len(names) == 20
    assert all(n.startswith("image_20261230_101010_") and n.endswith(".png") for n in names)


def test_a_temporary_file_in_the_job_notes_is_no_job(tmp_path):
    from localm.media import held
    notes = tmp_path / held._COMFY_NOTES
    notes.mkdir()
    (notes / ".file-abc.0123456789abcdef.tmp").write_bytes(b"[")
    (notes / "job-1").write_text(json.dumps(["http://127.0.0.1:8188", "p1"]), encoding="utf-8")

    assert [p.name for p in held._live_notes(tmp_path)] == ["job-1"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_saving_into_a_pipe_writes_into_it(tmp_path):
    import threading
    pipe = tmp_path / "out"
    os.mkfifo(pipe)
    got = []
    reader = threading.Thread(target=lambda: got.append(pipe.read_bytes()), daemon=True)
    reader.start()

    storekit.save_text(pipe, "a\nb")

    reader.join(10)
    assert got == [b"a\nb"]
    assert not pipe.is_file()
