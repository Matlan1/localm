# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup for another graphics card from the page: the new parts are made ready beside the
installed ones while localm stays in use, and only the restart asked for there exchanges them
(``localm.card_setup``, ``/api/setup-card``)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm import _version, card_setup, hwdetect, jobmanager, updater, updater_components
from localm import updater_handoff
from localm import setup_llama as sl
from localm.bugreport import LocalmError
from localm.cli import main, setup_card, update_prepare
from localm.config import home_dir, load_config, update_config
from localm.inference import http_server as hs
from localm.model_manager import PROGRESS_SENTINEL
from localm.plugins.gui.routes import setup_card as routes
from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
from localm.update_mechanism import mover, packages, steps
from tests.test_live_route import Server, _own_server_registry, app, gpu  # noqa: F401

NEW, OLD = "amd-rocm b2", "cuda b1"


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """An install made for another card: ``.lib`` is its runtime, ``.run`` answers the localm
    commands the first half starts, ``.exchanged`` has what was moved in of PyTorch."""
    root, home = Path(os.path.realpath(tmp_path)) / "install", tmp_path / "home"
    lib = root / "runtime" / "lib"
    lib.mkdir(parents=True)
    (root / ".venv").mkdir()
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    out = SimpleNamespace(root=root, lib=lib, cards=["RX 9070 XT"], torch="2.0+cu126", version="1",
                          commands=[], codes={}, exchanged=[], holders=[], why=None, readable=True)

    def runtime(folder, marker):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".localm-backend").write_text(marker, encoding="utf-8")
        (folder / "llama.dll").write_text(marker, encoding="utf-8")
    runtime(lib, OLD)

    def run(*args):
        out.commands.append(args)
        code = out.codes.get(args[2] if len(args) > 2 else args[0], 0)
        if "--into" in args and code != 1:
            runtime(Path(args[args.index("--into") + 1]), f"{args[2]} b2")
        return code, "the last line"

    def stage(work, items, env, say):
        if out.why:
            raise mover.Refused(out.why)
        folder = packages.stage_folder(root, work.id)
        folder.mkdir(parents=True)
        (folder / "torch.pyd").write_text("new", encoding="utf-8")
        return [["pip", "install", "torch==2.0+rocm"]]

    def exchange(work, ready, items, env, say, *, network):
        assert network is False
        out.exchanged.append((packages.stage_folder(root, work.id) / "torch.pyd").read_text("utf-8"))
        return out.why
    monkeypatch.setattr(updater, "repo_root", lambda: root)
    monkeypatch.setattr(_version, "read_version", lambda: out.version)
    monkeypatch.setattr(sl, "_repo_runtime_lib", lambda: lib)
    monkeypatch.setattr(hwdetect, "detect", lambda *a, **k: SimpleNamespace(
        gpu_labels=out.cards if out.readable else [], probe_ok=out.readable))
    monkeypatch.setattr(updater_components, "site_packages", lambda venv: root)
    monkeypatch.setattr(updater_components, "dists", lambda site: {"torch": {"version": out.torch}})
    monkeypatch.setattr(updater_components, "plan_torch_for_card", lambda r, b: {"items": [b]})
    monkeypatch.setattr(updater_components, "stage_pytorch", stage)
    monkeypatch.setattr(updater_components, "exchange_pytorch", exchange)
    monkeypatch.setattr(updater_components, "torch_holders", lambda r: out.holders)
    monkeypatch.setattr("localm.setup_llama.card_family.note_cards", lambda *a, **k: None)
    monkeypatch.setattr(card_setup, "_FREE_S", 0.0)
    monkeypatch.setattr(card_setup, "_kept", None)
    out.run = run
    out.left = lambda: [p.name for p in (root / ".localm-update" / "card").glob("*") if p.is_dir()]
    out.marker = lambda: (lib / ".localm-backend").read_text(encoding="utf-8")
    yield out
    card_setup.release()


def _prepare(pc, backend="amd-rocm", torch=True, pictures=False, **keep):
    seen = []
    card_setup.prepare(backend, torch, pictures, run=pc.run, step=seen.append, say=seen.append, **keep)
    return seen


# ------------------------------------------------------------------ the two halves

def test_nothing_installed_changes_until_the_restart_exchanges_it(pc):
    update_config(lambda c: c.update(main_gpu_index=1))
    assert _prepare(pc, pictures=True, settings={"main_gpu_index": 1}) == ["runtime", "pytorch",
                                                                          "pictures"]
    assert pc.marker() == OLD and pc.exchanged == [] and load_config()["main_gpu_index"] == 1
    assert card_setup.ready() == ["runtime", "pytorch"]
    card_setup.finish()
    assert pc.marker() == NEW and pc.exchanged == ["new"] and load_config()["main_gpu_index"] is None
    assert card_setup.read()["last"] == {"status": "done", "backend": "amd-rocm"}
    assert card_setup.ready() == [] and pc.left() == []


def _free(monkeypatch, gb):
    """The disk has *gb* GB for the parts."""
    def ask(folder, need, what):
        if need > gb * 1024 ** 3:
            raise mover.Refused(f"{what} needs more")
    monkeypatch.setattr(steps, "require_space", ask)


@pytest.mark.parametrize("room, why, code", [(8, None, "space"), (50, "No connection.", "other")])
def test_a_first_pytorch_that_fails_leaves_the_runtime(pc, monkeypatch, room, why, code):
    """It is told, the runtime is used after the restart, and the next try brings the rest."""
    _free(monkeypatch, room)
    pc.torch, pc.why = None, why
    assert _prepare(pc, backend="cuda", pictures=True)[:2] == ["runtime", "pytorch"]
    left = card_setup.read()["last"]
    assert card_setup.ready() == ["runtime"] and pc.commands[-1][0] == "setup-sdcpp"
    assert (left["status"], left["part"], left["code"], left["backend"]) == ("left", "pytorch", code, "cuda")
    assert left["detail"] == (why or "the setup for your graphics card needs more")
    card_setup.finish()
    assert pc.marker() == "cuda b2" and pc.exchanged == [] and pc.left() == []
    assert card_setup.read()["last"] == {**left, "status": "failed"}


@pytest.mark.parametrize("room, why", [(8, None), (50, "No connection.")])
def test_a_pytorch_that_replaces_another_goes_with_the_runtime_or_not_at_all(pc, monkeypatch, room, why):
    _free(monkeypatch, room)
    pc.why = why
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc, backend="cuda")
    assert e.value.part == "pytorch" and card_setup.ready() == [] and pc.left() == []


def test_no_room_for_the_runtime_alone_fetches_nothing(pc, monkeypatch):
    _free(monkeypatch, 1)
    pc.torch = None
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc, backend="cuda")
    assert e.value.part == "runtime" and pc.commands == []


def test_a_build_that_does_not_work_is_not_swapped_for_the_vulkan_that_is_there(pc):
    (pc.lib / ".localm-backend").write_text("vulkan b1", encoding="utf-8")
    pc.codes["cuda"] = sl.BUILD_UNUSABLE_EXIT
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc, backend="cuda", torch=False)
    assert (e.value.part, e.value.code, str(e.value)) == ("runtime", "unusable", "the last line")
    assert len(pc.commands) == 1 and card_setup.ready() == [] and pc.left() == []


def test_a_gpu_setting_changed_meanwhile_stays(pc):
    update_config(lambda c: c.update(main_gpu_index=1))
    _prepare(pc, torch=False, settings={"main_gpu_index": 1})
    update_config(lambda c: c.update(main_gpu_index=0))
    card_setup.finish()
    assert pc.marker() == NEW and load_config()["main_gpu_index"] == 0


def _other_card(pc):
    pc.cards = ["RTX 5080"]


def _other_version(pc):
    pc.version = "2"


def _other_runtime(pc):
    (pc.lib / ".localm-backend").write_text("vulkan b1", encoding="utf-8")


@pytest.mark.parametrize("change", [_other_card, _other_version, _other_runtime])
def test_what_no_longer_fits_is_deleted_and_not_exchanged(pc, change):
    _prepare(pc)
    stage = card_setup._stage(card_setup.read()["torch"])
    change(pc)
    before = pc.marker()
    card_setup.finish()
    assert pc.marker() == before and pc.exchanged == []
    assert not stage.exists() and pc.left() == []
    assert card_setup.read()["last"] == {"status": "stale"}


def test_prepared_packages_that_are_gone_are_not_fetched_again(pc):
    _prepare(pc)
    steps.sweep(pc.root)
    assert card_setup.ready() == ["runtime"]
    card_setup.finish()
    assert pc.marker() == NEW and pc.exchanged == []
    last = card_setup.read()["last"]
    assert (last["when"], last["part"], last["code"]) == ("exchange", "pytorch", "gone")


def test_a_running_localm_keeps_the_prepared_packages_through_another_ones_sweep(pc):
    _prepare(pc)
    card_setup.hold()
    code = ("import sys; from localm.update_mechanism import steps; from pathlib import Path; "
            "steps.sweep(Path(sys.argv[1]))")
    subprocess.run([sys.executable, "-c", code, str(pc.root)], check=True, timeout=120,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert card_setup.ready() == ["runtime", "pytorch"]


def test_pytorch_used_by_another_program_stays_and_is_ready_for_the_next_try(pc):
    _prepare(pc)
    pc.holders = [{"pid": 7, "name": "python"}]
    card_setup.finish()
    assert pc.marker() == NEW and pc.exchanged == []
    last = card_setup.read()["last"]
    assert (last["code"], last["detail"]) == ("held", "python (pid 7)")
    assert card_setup.ready() == ["pytorch"]
    pc.holders = []
    card_setup.finish()
    assert pc.exchanged == ["new"] and card_setup.read()["last"]["status"] == "done"


def test_a_worker_that_is_still_ending_is_waited_for(pc, monkeypatch):
    _prepare(pc)
    monkeypatch.setattr(card_setup, "_FREE_S", 10.0)
    answers = [[{"pid": 7, "name": "python"}], []]
    monkeypatch.setattr(updater_components, "torch_holders", lambda r: answers.pop(0))
    card_setup.finish()
    assert pc.exchanged == ["new"]


def _holder(root, update_id):
    code = ("import sys; from localm.update_mechanism import job; "
            "job.hold(sys.argv[1], sys.argv[2]); print('has it', flush=True); sys.stdin.read()")
    other = subprocess.Popen([sys.executable, "-c", code, str(root), update_id], text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert other.stdout.readline().strip() == "has it"
    return other


def test_packages_another_localm_holds_are_neither_moved_nor_deleted(pc):
    _prepare(pc)
    torch = card_setup.read()["torch"]
    with _holder(pc.root, torch["id"]) as other:
        card_setup.finish()
        assert pc.exchanged == [] and card_setup.read()["last"]["code"] == "held"
        card_setup.discard()
        assert card_setup._stage(torch).is_dir() and card_setup.read() == {}
        other.stdin.close()


def test_a_setup_another_data_folder_begins_leaves_nothing_that_counts_as_ready(pc, monkeypatch,
                                                                                 tmp_path):
    _prepare(pc)
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "other"))

    def ended_in_the_middle(*args):
        folder = Path(args[args.index("--into") + 1])
        folder.mkdir(parents=True)
        (folder / "half").write_text("", encoding="utf-8")
        monkeypatch.setattr(card_setup, "discard", lambda **k: None)
        raise SystemExit
    with pytest.raises(SystemExit):
        card_setup.prepare("amd-rocm", False, False, run=ended_in_the_middle, step=str, say=str)
    assert pc.left() and card_setup.ready() == []
    card_setup.finish()
    assert pc.marker() == OLD


def test_cards_that_cannot_be_read_now_do_not_throw_the_prepared_parts_away(pc):
    _prepare(pc)
    pc.readable = False
    card_setup.drop_misfit()
    card_setup.finish()
    assert pc.marker() == NEW and pc.exchanged == ["new"]


def test_parts_for_another_card_go_when_the_page_looks(pc):
    _prepare(pc)
    card_setup.drop_misfit()
    assert card_setup.ready() == ["runtime", "pytorch"]
    pc.cards = ["RTX 5080"]
    card_setup.drop_misfit()
    assert card_setup.ready() == [] and pc.left() == []


def test_an_unexpected_error_is_told_too(pc, monkeypatch):
    def breaks(*a, **k):
        raise ValueError("odd")
    monkeypatch.setattr(updater_components, "plan_torch_for_card", breaks)
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc)
    assert (e.value.part, str(e.value)) == ("pytorch", "odd") and pc.left() == []
    _prepare(pc, torch=False)
    monkeypatch.setattr(sl, "put_in_place", breaks)
    card_setup.finish()
    last = card_setup.read()["last"]
    assert (last["status"], last["part"], last["detail"]) == ("failed", "runtime", "odd")
    assert pc.marker() == OLD


def test_a_runtime_used_by_another_program_stays(pc, monkeypatch):
    _prepare(pc, torch=False)

    def in_use(lib, staged):
        from localm.update_mechanism import steps
        raise steps.Failed("llama.dll cannot be used", held=[object()])
    monkeypatch.setattr(sl, "put_in_place", in_use)
    card_setup.finish()
    assert pc.marker() == OLD
    assert card_setup.read()["last"]["code"] == "held" and card_setup.ready() == ["runtime"]


@pytest.mark.parametrize("backend", ["amd-rocm", ""])
def test_a_failed_exchange_of_pytorch_says_why(pc, backend):
    _prepare(pc, backend)
    pc.why = "the new PyTorch does not load"
    card_setup.finish()
    last = card_setup.read()["last"]
    assert (last["backend"] or "") == backend
    assert (last["when"], last["part"], last["detail"]) == ("exchange", "pytorch", pc.why)
    assert pc.marker() == (NEW if backend else OLD) and card_setup.ready() == []


@pytest.mark.parametrize("exit_code, code", [(VC_RUNTIME_ABSENT_EXIT, "vc"), (1, "other")])
def test_a_runtime_that_cannot_be_made_ready_leaves_nothing(pc, exit_code, code):
    pc.codes["amd-rocm"] = exit_code
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc)
    assert (e.value.part, e.value.code) == ("runtime", code)
    assert pc.marker() == OLD and pc.left() == []
    assert card_setup.read() == {}


def test_a_later_part_that_fails_leaves_nothing_of_the_parts_before_it(pc):
    pc.codes["--yes"] = pc.codes["setup-sdcpp"] = 1
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc, pictures=True)
    assert e.value.part == "pictures" and pc.left() == []
    assert not list(pc.root.glob(".venv/*/*/*/torch.pyd")) and card_setup.read() == {}


@pytest.mark.parametrize("backend, torch, room", [("vulkan", False, 2), ("amd-rocm", True, 7),
                                                  ("cuda", True, 12)])
def test_a_full_disk_is_refused_before_anything_is_fetched(pc, monkeypatch, backend, torch, room):
    monkeypatch.setattr(steps.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=room * 1024 ** 3))
    with pytest.raises(card_setup.Failed) as e:
        _prepare(pc, backend, torch)
    assert e.value.code == "space" and "GB" in str(e.value) and pc.commands == []
    monkeypatch.setattr(steps.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=(room + 1) * 1024 ** 3))
    assert "runtime" in _prepare(pc, backend, torch)


def test_vulkan_is_made_ready_where_the_build_for_the_card_does_not_work(pc):
    pc.codes["amd-rocm"] = sl.BUILD_UNUSABLE_EXIT
    _prepare(pc, torch=False)
    card_setup.finish()
    assert [c[2] for c in pc.commands] == ["amd-rocm", "vulkan"] and pc.marker() == "vulkan b2"
    assert card_setup.read()["last"] == {"status": "done", "backend": "vulkan"}


# --------------------------------------------------------------------- the restart

@pytest.mark.real_runtime_update
@pytest.mark.parametrize("card, order", [(False, ["steps"]), (True, ["exchange", "steps"])])
def test_only_the_restart_asked_for_exchanges(monkeypatch, card, order):
    calls = []
    monkeypatch.setattr(card_setup, "finish", lambda: calls.append("exchange"))
    monkeypatch.setattr(hs, "_finish_pending_update_steps", lambda: calls.append("steps") or False)
    hs._finish_pending_runtime_update(card)
    assert calls == order


def test_no_second_restart_begins_during_the_exchange(monkeypatch):
    begun = []
    monkeypatch.setattr(hs, "_end_private_media_runs", lambda: begun.append(1))
    monkeypatch.setattr(hs, "card_restart", threading.Event())
    hs.card_restart.set()
    hs._do_restart()
    assert begun == []


def test_the_restart_is_marked_until_it_ends(monkeypatch):
    seen, done = [], threading.Event()
    monkeypatch.setattr(hs, "card_restart", threading.Event())
    monkeypatch.setattr(hs, "_do_restart", lambda **kw: (
        seen.append((kw.get("card"), hs.card_restart.is_set())), done.set()))
    hs._request_restart(0, card=True)
    assert hs.card_restart.is_set() or done.is_set()
    assert done.wait(10) and seen == [(True, True)]


# --------------------------------------------------------------------- the command

def _todo(comfy=False, torch=True, backend="amd-rocm"):
    fit = setup_card.Misfit("RX 9070 XT", backend=backend, made_for="cuda", effect="cpu",
                            torch="nvidia")
    return setup_card.Needed("RX 9070 XT", fit, torch, comfy, False, {})


def test_the_command_answers_as_data(pc, monkeypatch):
    monkeypatch.setattr(setup_card, "needed", lambda cfg, det: _todo())
    monkeypatch.setattr("localm.card_fit.is_later", lambda fit: True)
    monkeypatch.setattr(update_prepare, "other_runtime_note", lambda: "Your card needs another runtime.")
    _prepare(pc)
    pc.cards = ["RTX 5080"]
    out = CliRunner().invoke(main, ["setup-card", "--state"])
    assert card_setup.ready() == []
    got = json.loads(out.output.strip().splitlines()[-1])
    assert got["card"] == "RX 9070 XT" and got["later"] is True and got["comfy"] is None
    assert [p["part"] for p in got["needed"]["parts"]] == ["runtime", "pytorch"]
    assert got["needed"]["torch_for"] == "an NVIDIA card" and got["needed"]["update_brings"] is True


def test_the_commands_first_half_reports_its_parts_and_a_failure(pc, monkeypatch):
    monkeypatch.setattr(setup_card, "needed", lambda cfg, det: _todo())
    monkeypatch.setattr(update_prepare, "_run_localm", lambda args, say: pc.run(*args))
    monkeypatch.setenv("LOCALM_SETUP_OWNER", "somebody")
    out = CliRunner().invoke(main, ["setup-card", "--prepare"])
    told = [json.loads(line.removeprefix(PROGRESS_SENTINEL)) for line in out.output.splitlines()
            if line.startswith(PROGRESS_SENTINEL)]
    assert told == [{"part": "runtime", "number": 1, "of": 2}, {"part": "pytorch", "number": 2, "of": 2}]
    assert out.exit_code == 0 and card_setup.read()["owner"] == "somebody"
    pc.why = "no network"
    assert CliRunner().invoke(main, ["setup-card", "--prepare"]).exit_code == 1
    last = card_setup.read()["last"]
    assert (last["when"], last["part"], last["detail"]) == ("prepare", "pytorch", "no network")


def test_without_a_restart_comfyui_is_part_of_the_first_half(pc, monkeypatch):
    todo = setup_card.Needed("RX 9070 XT", None, False, True, True, {})
    monkeypatch.setattr(setup_card, "needed", lambda cfg, det: todo)
    monkeypatch.setattr(setup_card, "_comfyui_command", lambda: ["comfy", "update"])
    monkeypatch.setattr(update_prepare, "_run_localm", lambda args, say: pc.run(*args))
    out = CliRunner().invoke(main, ["setup-card", "--prepare"])
    assert out.exit_code == 0 and pc.commands == [("setup-sdcpp", "--yes"), ("comfy", "update")]
    assert card_setup.read() == {"last": {"status": "done"}} and card_setup.ready() == []
    pc.codes["comfy"] = 1
    assert CliRunner().invoke(main, ["setup-card", "--prepare"]).exit_code == 1
    last = card_setup.read()["last"]
    assert (last["when"], last["part"], last["detail"]) == ("prepare", "comfyui", "the last line")


# ---------------------------------------------------------------------- the routes

class _Job:
    def __init__(self, number):
        self.id, self.finished_at, self._last_progress = f"job{number}", None, None
        self.kind, self.status = "setup-card", "running"
        self._sub_lock = threading.Lock()
        self._history = [{"type": "line", "text": t} for t in ("one", "two", "three")]


@pytest.fixture
def page(app, pc, monkeypatch):  # noqa: F811
    """The routes behind a real server: ``.get()``, ``.post()``, ``.started`` with the jobs,
    ``.restarts``, ``.answer`` with what the command says."""
    out = SimpleNamespace(started=[], restarts=[], asked=[], owner=True, answer={
        "card": "RX 9070 XT", "later": False, "comfy": None, "driver": "",
        "needed": {"made_for": "cuda", "effect": "cpu", "back_to_automatic": [],
                   "parts": [{"part": "runtime", "gb": 0.6}]}})

    def command(*args):
        out.asked.append(args)
        return json.dumps(out.answer)

    def start(self, kind, args, **kw):
        out.started.append((kind, args, kw))
        out.job = _Job(len(out.started))
        return out.job
    monkeypatch.setattr(routes, "_command", command)
    monkeypatch.setattr(jobmanager.JobManager, "start_cli", start)
    monkeypatch.setattr(hs, "_request_restart", lambda **kw: out.restarts.append(kw))
    monkeypatch.setattr(hs, "card_restart", threading.Event())
    monkeypatch.setattr(hs, "caller_is_operator", lambda request: out.owner)
    monkeypatch.setattr(hs, "_enforce_request", lambda request, scope: None)
    server = Server(app)
    url = server.url + "/api/setup-card"
    out.post = lambda body=None: httpx.post(url, json=body or {}, timeout=60)
    out.get = lambda: httpx.get(url, timeout=60).json()

    def judged():
        for _ in range(200):
            state = out.get()
            if state["judged"]:
                return state
            threading.Event().wait(0.02)
        raise AssertionError("never judged")
    out.judged = judged
    yield out
    server.stop()


def test_two_clicks_at_once_start_one_setup(page):
    got = []
    clicks = [threading.Thread(target=lambda: got.append(page.post().json())) for _ in range(2)]
    [c.start() for c in clicks]
    [c.join() for c in clicks]
    assert sorted(g["status"] for g in got) == ["running", "started"]
    assert {g["job_id"] for g in got} == {"job1"} and len(page.started) == 1
    page.job._last_progress = {"part": "runtime", "number": 1, "of": 2, "other": 3}
    assert page.judged()["running"] == {"part": "runtime", "number": 1, "of": 2,
                                        "log": "two\nthree"}
    page.owner = False
    assert page.get()["running"]["log"] == ""


def test_only_the_owner_starts_a_setup_and_only_with_a_known_body(page):
    assert page.post({"restart_now": True}).status_code == 422
    page.owner = False
    assert page.post().status_code == 403 and page.started == []
    state = page.judged()
    assert state["owner"] is False and state["ends"] is None


def test_only_the_owner_reads_the_news_about_gpu_numbers(page, monkeypatch):
    from localm import discover, gpu_choice
    monkeypatch.setattr(gpu_choice, "_settled", None)
    monkeypatch.setattr(discover, "_cards_by_number", lambda: {0: "RTX 3060", 1: "RTX 4090"})
    monkeypatch.setattr(gpu_choice, "_VISIBILITY", ())
    update_config(lambda cfg: cfg.update(main_gpu_index=1, gpu_choice={"names": {"1": "RTX 3060"}}))
    for _ in range(200):
        if page.judged()["moved"]:
            break
        threading.Event().wait(0.02)
    assert page.get()["moved"] == [{"number": 0, "card": "RTX 3060", "before": 1}]
    page.owner = False
    assert page.get()["moved"] == [] and page.post({"moved": True}).status_code == 403
    page.owner = True
    assert page.post({"moved": True}).json() == {"status": "saved"} and page.started == []
    assert page.get()["moved"] == [] and load_config()["main_gpu_index"] == 0


def test_only_the_owner_reads_and_answers_that_the_main_card_is_alone(page, monkeypatch):
    from localm import discover, gpu_choice
    monkeypatch.setattr(gpu_choice, "_settled", None)
    monkeypatch.setattr(discover, "_cards_by_number", lambda: {0: "RTX 4090", 1: "RTX 3060"})
    monkeypatch.setattr(gpu_choice, "_VISIBILITY", ())
    page.answer.update(needed=None)
    update_config(lambda cfg: cfg.update(main_gpu_index=1))
    for _ in range(200):
        if page.judged()["alone"]:
            break
        threading.Event().wait(0.02)
    assert page.get()["alone"] == {"number": 1, "card": "RTX 3060"}
    page.owner = False
    assert page.get()["alone"] is None and page.post({"alone": True}).status_code == 403
    page.owner = True
    assert page.post({"alone": True}).json() == {"status": "saved"} and page.get()["alone"] is None
    assert load_config()["main_gpu_index"] == 1


@pytest.mark.parametrize("body, main", [({"card": 0}, 0), ({"all_cards": True}, None)])
def test_another_card_is_taken_with_one_click(page, monkeypatch, body, main):
    from localm import card_code, discover, gpu_choice
    monkeypatch.setattr(gpu_choice, "_settled", None)
    monkeypatch.setattr(card_code, "nvidia_ids", dict)
    monkeypatch.setattr(discover, "_cards_by_number", lambda: {0: "RTX 4090"})
    monkeypatch.setattr(discover, "cards_to_choose", lambda: [{"number": 0, "name": "RTX 4090"}])
    monkeypatch.setattr(gpu_choice, "_VISIBILITY", ())
    page.answer.update(needed=None)
    update_config(lambda cfg: cfg.update(main_gpu_index=1, gpu_choice={"names": {"1": "RTX 3060"}}))
    for _ in range(200):
        if page.judged()["moved"]:
            break
        threading.Event().wait(0.02)
    assert page.get()["moved"] == [{"number": 1, "card": "RTX 3060", "missing": 1}]
    assert page.get()["choose"] == [{"number": 0, "name": "RTX 4090"}]
    page.owner = False
    assert page.get()["choose"] is None and page.post(body).status_code == 403
    page.owner = True
    assert page.post({"card": 5}).status_code == 409 and load_config()["main_gpu_index"] == 1
    assert page.post(body).json() == {"status": "saved"} and load_config()["main_gpu_index"] == main
    assert (page.get()["moved"], page.get()["choose"], page.started) == ([], None, [])


def test_the_restart_needs_something_ready(page, pc):
    assert page.post({"restart": True}).json() == {"status": "nothing"} and page.restarts == []
    _prepare(pc, torch=False)
    assert page.post().json() == {"status": "ready"} and page.started == []
    assert page.judged()["ready"] == ["runtime"]
    said = page.post({"restart": True}).json()
    assert said["status"] == "restarting" and said["wait"]["work"] == "card"
    assert [r["card"] for r in page.restarts] == [True]
    hs.card_restart.set()
    assert page.post().json() == {"status": "restarting"} and page.started == []
    assert page.get()["exchanging"] is True


def test_a_click_makes_a_part_ready_again_that_is_gone(page, pc):
    page.answer["needed"]["parts"].append({"part": "pytorch", "gb": 2})
    _prepare(pc)
    assert page.post().json() == {"status": "ready"}
    card_setup.release()
    steps.sweep(pc.root)
    assert page.post().json()["status"] == "started"


def test_no_update_begins_during_the_exchange(page, monkeypatch):
    begun = []

    def prepare(*args, **kw):
        begun.append(args)
        raise LocalmError("not in a test")
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {"newer": True, "asset": {"id": 5}})
    monkeypatch.setattr(updater_handoff, "prepare", prepare)
    whole = hs.create_app(None)
    whole = TestClient(whole, headers={"Authorization": f"Bearer {whole.state.shell_token}"})
    hs.card_restart.set()
    assert whole.post("/api/update/apply").status_code == 409 and begun == []
    hs.card_restart.clear()
    assert whole.post("/api/update/apply").status_code == 200 and len(begun) == 1


def test_the_page_reads_the_sentence_about_a_driver(page):
    page.answer.update(needed=None, driver="There is an NVIDIA card in this PC.")
    now = page.judged()
    assert (now["driver"], now["needed"]) == ("There is an NVIDIA card in this PC.", None)


def test_comparing_the_numbers_holds_nothing_back_and_is_said(page, monkeypatch):
    from localm import discover
    go = threading.Event()
    monkeypatch.setattr(discover, "settle_gpu_choice", lambda: go.wait(20))
    page.answer.update(needed=None, driver="There is an NVIDIA card in this PC.")
    now = page.judged()
    assert (now["driver"], now["comparing"]) == ("There is an NVIDIA card in this PC.", True)
    go.set()
    for _ in range(200):
        if not page.get()["comparing"]:
            return
        threading.Event().wait(0.02)
    raise AssertionError("still comparing")


def test_an_answer_is_not_judged_while_the_look_ends_beside_it(page, app, monkeypatch):  # noqa: F811
    go, command, show = threading.Event(), routes._command, hs.path_formatter
    monkeypatch.setattr(routes, "_command", lambda *args: (go.wait(20), command(*args))[1])

    def formatter(request):
        go.set()
        for _ in range(500):
            if app.state.card_setup["look"] is not None:
                break
            threading.Event().wait(0.02)
        return show(request)
    monkeypatch.setattr(hs, "path_formatter", formatter)
    page.answer.update(needed=None, driver="There is an NVIDIA card in this PC.")
    assert page.get()["judged"] is False
    assert page.get()["driver"] == "There is an NVIDIA card in this PC."


def test_nothing_to_set_up_starts_nothing(page):
    page.answer["needed"] = None
    assert page.post().json() == {"status": "nothing"} and page.started == []


def test_not_now_ends_a_failed_try_for_good(page):
    failed = {"last": {"status": "failed", "when": "exchange", "part": "pytorch"}}
    card_setup._write(failed)
    page.post()
    page.post({"later": True})
    assert card_setup.read() == failed   # a setup is running, nothing of it is dropped
    page.job.finished_at = 1.0
    assert page.post({"later": True}).json() == {"status": "later"} and card_setup.read() == {}


def test_only_a_failed_try_with_nothing_ready_is_forgotten(pc):
    failed, done = ({"last": {"status": s, "when": "exchange", "part": "pytorch"}} for s in ("failed", "done"))
    card_setup._write(failed)
    card_setup.forget_failure()
    assert card_setup.read() == {}
    _prepare(pc, torch=False)
    for record in ({**card_setup.read(), **failed}, done):   # something is ready; nothing failed
        card_setup._write(record)
        card_setup.forget_failure()
        assert card_setup.read() == record


def test_not_now_goes_to_the_command(page):
    assert page.post({"later": True}).json() == {"status": "later"}
    assert page.asked == [("--later",)] and page.started == []
    assert page.judged()["later"] is True


def test_later_leaves_what_is_ready_and_holds_until_the_next_start(page, pc):
    _prepare(pc, torch=False)
    assert page.post({"later": True}).json() == {"status": "later"} and page.asked == []
    state = page.judged()
    assert state["later"] is True and state["ready"] == ["runtime"]
    assert page.post().json() == {"status": "ready"} and page.get()["later"] is False


def test_the_page_looks_again_once_a_setup_has_ended(page):
    page.post()
    asked = len(page.asked)
    page.job.finished_at, page.job.status = 1.0, "done"
    page.answer["needed"] = None
    for _ in range(200):
        if len(page.asked) > asked and page.get()["judged"]:
            break
        page.get()
    assert page.get()["needed"] is None and page.get()["running"] is None


def test_the_page_looks_again_once_the_runtime_was_changed_by_hand(page, pc, monkeypatch):
    updating = []
    monkeypatch.setattr(jobmanager.JobManager, "has_running", lambda self, kind: kind in updating)
    assert page.judged()["needed"] and page.judged()["needed"]
    assert len(page.asked) == 1
    updating.append("runtime-update")
    (pc.lib / ".localm-backend").write_text("amd-rocm b2", encoding="utf-8")
    page.answer["needed"] = None
    assert page.judged()["needed"] and len(page.asked) == 1
    updating.clear()
    assert page.judged()["needed"] is None and len(page.asked) == 2
    monkeypatch.setattr(sl, "pinned_tag", lambda: "b1")
    page.judged()
    assert len(page.asked) == 3


@pytest.mark.parametrize("kind, status, last", [
    ("setup-card", "failed", ("prepare", "pytorch")), ("comfy-update", "interrupted", ("exchange", "comfyui")),
    ("setup-card", "cancelled", None)])
def test_a_program_that_ends_without_a_word_is_a_failure_the_page_can_show(page, kind, status, last):
    page.post()
    page.job.kind, page.job._last_progress = kind, {"part": "pytorch", "number": 2, "of": 2}
    page.job.finished_at, page.job.status = 1.0, status
    page.get()
    got = page.judged()["last"]
    assert (got and (got["when"], got["part"])) == last
    assert got is None or got["detail"] == "two\nthree"


def test_a_look_that_fails_is_not_repeated_at_every_question(page, monkeypatch):
    calls = []

    def fails(*args):
        calls.append(args)
        raise subprocess.TimeoutExpired("setup-card", 1)
    monkeypatch.setattr(routes, "_command", fails)
    assert page.judged()["needed"] is None
    [page.get() for _ in range(5)]
    assert len(calls) == 1


def test_what_failed_is_told_without_the_folders_of_this_pc(page, pc, monkeypatch):
    home = os.path.expanduser("~")
    monkeypatch.setattr(hs, "path_formatter", lambda request: lambda v: v.replace(home, "~"))
    card_setup.discard(last={"status": "failed", "part": "runtime", "code": "other",
                             "when": "prepare", "detail": f"{home} is full"})
    assert page.judged()["last"]["detail"] == "~ is full"


def test_a_question_is_answered_while_a_slow_look_goes_on(page, monkeypatch):
    slow, looks = threading.Event(), []

    def command(*args):
        looks.append(args)
        slow.wait(30)
        return json.dumps(page.answer)
    monkeypatch.setattr(routes, "_command", command)
    click = threading.Thread(target=page.post)
    click.start()
    try:
        for _ in range(500):
            if looks:
                break
            threading.Event().wait(0.01)
        answered = threading.Event()
        threading.Thread(target=lambda: (page.get(), answered.set()), daemon=True).start()
        assert looks and answered.wait(10) and not slow.is_set()
    finally:
        slow.set()
        click.join()
    assert len(page.started) == 1


@pytest.mark.parametrize("ends", [subprocess.CalledProcessError(1, "setup-card"),
                                  subprocess.TimeoutExpired("setup-card", 1), "", "[" * 100000])
def test_a_look_that_cannot_be_made_is_a_sentence_and_starts_nothing(page, monkeypatch, ends):
    def fails(*args):
        if isinstance(ends, str):
            return ends
        raise ends
    monkeypatch.setattr(routes, "_command", fails)
    for body in ({},) if isinstance(ends, str) else ({}, {"later": True}):
        answer = page.post(body)
        assert answer.status_code == 503 and "graphics card" in answer.json()["detail"]
    assert page.started == []


def test_comfyuis_own_update_follows_the_restart_once(page, app):  # noqa: F811
    order = {"last": {"status": "done"}, "comfy": ["comfy", "update"], "owner": "somebody"}
    card_setup.discard(**order, home="another")
    routes.after_start(app)
    card_setup.discard(**order, home=str(home_dir()))
    page.judged()
    assert page.started == []
    routes.after_start(app)
    routes.after_start(app)
    assert page.get()["running"] is not None
    assert [(kind, args, kw["owner"]) for kind, args, kw in page.started] == [
        ("comfy-update", ["comfy", "update"], "somebody")]
    assert card_setup.read() == {"last": {"status": "done"}}
