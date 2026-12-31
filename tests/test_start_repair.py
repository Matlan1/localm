# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repair of a start that failed over a damaged file or package."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from localm import integrity, start_repair, start_repair_run, startnotes, update_package, updater_parts
from localm.bugreport import LocalmError
from tests._thread_sleep import own_thread_only

ROOT = Path(__file__).resolve().parents[1]

COMMAND_AGAIN = start_repair._command_again

FILES = {
    "VERSION": "1.0\n",
    "pyproject.toml": "[project]\nname = 'localm'\n",
    "uv.lock": "version = 1\n",
    "localm/__init__.py": "",
    "localm/netpolicy.py": "class NetworkPolicyError(Exception):\n    pass\n\n\ndef allowed():\n    return True\n",
    "localm/debuglog.py": "def first():\n    pass\n\n\ndef second():\n    pass\n",
    "localm/settings.py": "def read(cfg):\n    return cfg['gui'].get('port')\n",
    "localm/table.json": "{\"a\": 1}\n",
    "localm/plugins/gui/static/app.js": "export const a = 1;\n",
    "scripts/setup_failure.py": "print()\n",
}


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _statement(root: Path) -> None:
    manifest = {"format": update_package.FORMAT, "version": "1.0",
                "files": update_package.files(root), "components": {}}
    (root / update_package.NAME).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(start_repair, "_tried", None)
    monkeypatch.setattr(start_repair, "_listening", False)
    monkeypatch.setattr(start_repair, "_said", "")
    monkeypatch.setattr(start_repair, "_rolled_back", False)
    monkeypatch.setattr(start_repair, "_given", None)
    for name in (start_repair.TRIED_ENV, start_repair.SAID_ENV, "LOCALM_CONSOLE_HIDDEN",
                 "LOCALM_RESTART_IN_PROGRESS", "LOCALM_START_AFTER_ROLLBACK"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def install(tmp_path, monkeypatch):
    """A release install with a spare copy of itself and a data folder."""
    import localm.config as cfg
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    root = tmp_path / "install"
    for rel, text in FILES.items():
        _write(root, rel, text)
    _statement(root)
    assert start_repair.write_spare(root)
    return root


def _task(root: Path, tmp_path: Path, **more) -> dict:
    return {"root": str(root), "error": {"type": "ImportError", "module": None, "name": None, "file": None},
            "asking": False, "person": False, "server": True, "said": str(tmp_path / "said.json"), **more}


def _broken(root: Path, error: dict) -> list:
    found = integrity.check(root, write_record=False)
    return start_repair_run.broken_files(root, start_repair.spare_dir(root), found["differ"],
                                     found["missing"], error)


NOTHING = {"type": "ValueError", "module": None, "name": None, "file": None}


def _load(path: Path):
    """The module at *path*, run under its own file name."""
    spec = importlib.util.spec_from_file_location(f"loaded_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _import_a_missing_name():
    from localm.netpolicy import no_such_name  # noqa: F401


def test_the_spare_holds_the_code_and_scripts_and_no_pages(install):
    spare = start_repair.spare_dir(install)
    assert (spare / "localm" / "netpolicy.py").is_file()
    assert (spare / "scripts" / "setup_failure.py").is_file()
    assert (spare / "uv.lock").is_file() and (spare / update_package.NAME).is_file()
    assert not (spare / "localm" / "plugins" / "gui" / "static").exists()
    assert (spare / "packages" / "rich" / "console.py").is_file()
    assert json.loads((spare / "spare.json").read_text(encoding="utf-8"))["modules"]["rich"]


def test_the_spare_is_written_again_only_when_what_it_holds_would_differ(install):
    assert not start_repair.write_spare(install)
    _write(install, "localm/netpolicy.py", "x = 1\n")
    _statement(install)
    assert start_repair.write_spare(install)
    assert (start_repair.spare_dir(install) / "localm" / "netpolicy.py").read_text() == "x = 1\n"
    assert not list(start_repair.spare_dir(install).parent.glob("spare.*"))


def test_a_folder_without_a_release_list_gets_no_spare(tmp_path):
    (tmp_path / "localm").mkdir()
    assert not start_repair.write_spare(tmp_path)
    assert not (tmp_path / ".localm-update").exists()


def test_missing_empty_and_unreadable_files_are_broken(install):
    (install / "localm" / "netpolicy.py").unlink()
    _write(install, "localm/debuglog.py", "")
    _write(install, "localm/table.json", "{")
    _write(install, "localm/settings.py", "def read(:\n")
    assert sorted(_broken(install, NOTHING)) == [
        "localm/debuglog.py", "localm/netpolicy.py", "localm/settings.py", "localm/table.json"]


def test_a_cut_short_file_that_fails_at_a_call_is_broken(install):
    _write(install, "localm/debuglog.py", "def first():\n    pass\n")
    error = {"type": "ImportError", "module": "localm.debuglog", "name": "second", "file": None}
    assert _broken(install, error) == ["localm/debuglog.py"]


def test_an_edited_file_that_defines_what_is_asked_is_not_broken(install):
    edited = "def first():\n    return 1\n\n\ndef second():\n    pass\n"
    _write(install, "localm/debuglog.py", edited)
    error = {"type": "ImportError", "module": "localm.debuglog", "name": "second", "file": None}
    assert _broken(install, error) == []


def test_a_working_edit_in_the_traceback_of_a_bad_setting_stays(install):
    _write(install, "localm/settings.py", FILES["localm/settings.py"] + "\n# mine\n")
    module = _load(install / "localm" / "settings.py")
    with pytest.raises(AttributeError) as raised:
        module.read({"gui": "not a table"})
    assert _broken(install, start_repair.describe(raised.value)) == []


def test_a_name_error_in_a_cut_short_file_names_that_file(install):
    _write(install, "localm/debuglog.py", "def first():\n    second()\n")
    module = _load(install / "localm" / "debuglog.py")
    with pytest.raises(NameError) as raised:
        module.first()
    assert _broken(install, start_repair.describe(raised.value)) == ["localm/debuglog.py"]


def test_a_syntax_error_outside_the_release_touches_nothing(install, tmp_path):
    error = {"type": "SyntaxError", "module": None, "name": None,
             "file": str(tmp_path / "home" / "plugins" / "mine.py")}
    assert _broken(install, error) == []


@pytest.mark.parametrize("source, name, expected", [
    ("def a():\n    pass\n", "a", True),
    ("class a:\n    pass\n", "a", True),
    ("import os.path\n", "os", True),
    ("from x import b as a\n", "a", True),
    ("a = 1\n", "a", True),
    ("a: int = 1\n", "a", True),
    ("x, a = 1, 2\n", "a", True),
    ("try:\n    from x import a\nexcept ImportError:\n    a = None\n", "a", True),
    ("if True:\n    a = 1\n", "a", True),
    ("def f():\n    a = 1\n", "a", False),
    ("b.a = 1\n", "a", False),
    ("def broken(:\n", "a", None),
])
def test_what_a_module_binds_at_its_top_level(tmp_path, source, name, expected):
    (tmp_path / "m.py").write_text(source, encoding="utf-8")
    assert start_repair_run.defines(tmp_path / "m.py", name) is expected


@pytest.mark.parametrize("make, expected", [
    (lambda: __import__("localm_no_such_module_here"), ("ModuleNotFoundError", "localm_no_such_module_here", None)),
    (_import_a_missing_name, ("ImportError", "localm.netpolicy", "no_such_name")),
    (lambda: integrity.no_such_name, ("AttributeError", "localm.integrity", "no_such_name")),
    (lambda: {}.no_such_name, ("AttributeError", None, None)),
])
def test_what_an_error_names(make, expected):
    with pytest.raises(Exception) as raised:
        make()
    found = start_repair.describe(raised.value)
    assert (found["type"], found["module"], found["name"]) == expected


def test_a_broken_file_comes_back_from_the_spare_and_the_old_one_is_kept(install, tmp_path):
    _write(install, "localm/netpolicy.py", "def broken(:\n")
    repair = start_repair_run._Repair(_task(install, tmp_path))
    assert repair.fix()
    assert (install / "localm" / "netpolicy.py").read_text() == FILES["localm/netpolicy.py"]
    assert (repair.aside / "localm" / "netpolicy.py").read_text() == "def broken(:\n"
    repair.report()
    said = json.loads((tmp_path / "said.json").read_text(encoding="utf-8"))
    assert said == {"files": "localm/netpolicy.py", "folder": str(repair.aside)}


def test_a_changed_spare_file_is_not_put_back(install, tmp_path, monkeypatch):
    (install / "localm" / "netpolicy.py").unlink()
    _write(start_repair.spare_dir(install), "localm/netpolicy.py", "x = 'not the release'\n")
    asked = []
    monkeypatch.setattr(integrity, "repair",
                        lambda paths, **kw: asked.append(paths) or {"repaired": [], "failed": []})
    assert not start_repair_run._Repair(_task(install, tmp_path)).fix()
    assert asked == [["localm/netpolicy.py"]]
    assert not (install / "localm" / "netpolicy.py").exists()


def test_a_file_marked_as_your_own_stays(install, tmp_path):
    _write(install, "localm/netpolicy.py", "def broken(:\n")
    integrity.keep(["localm/netpolicy.py"], install)
    assert not start_repair_run._Repair(_task(install, tmp_path)).fix()
    assert (install / "localm" / "netpolicy.py").read_text() == "def broken(:\n"


def test_a_damaged_list_comes_back_from_the_spare(install, tmp_path):
    _write(install, update_package.NAME, "{")
    (install / "localm" / "netpolicy.py").unlink()
    assert start_repair_run._Repair(_task(install, tmp_path)).fix()
    assert (install / "localm" / "netpolicy.py").is_file()
    assert integrity.statement(install)[0] is not None


@pytest.mark.parametrize("answer, replaced", [("y\n", True), ("n\n", False), ("\n", False)])
def test_other_changed_files_are_replaced_only_on_a_yes(install, tmp_path, monkeypatch, answer, replaced):
    import io
    mine = FILES["localm/netpolicy.py"] + "# mine\n"
    _write(install, "localm/netpolicy.py", mine)
    repair = start_repair_run._Repair(_task(install, tmp_path, person=True))
    assert not repair.fix()
    monkeypatch.setattr(sys, "stdin", io.StringIO(answer))
    assert repair.ask() is replaced
    now = (install / "localm" / "netpolicy.py").read_text()
    assert now == (FILES["localm/netpolicy.py"] if replaced else mine)
    if replaced:
        assert (repair.aside / "localm" / "netpolicy.py").read_text() == mine


def test_where_nobody_sits_the_changed_files_are_listed_and_stay(install, tmp_path, capsys):
    _write(install, "localm/netpolicy.py", "x = 1\n")
    repair = start_repair_run._Repair(_task(install, tmp_path))
    assert not repair.ask()
    said = capsys.readouterr().err
    assert "localm/netpolicy.py" in said and "integrity --repair" in said
    assert (install / "localm" / "netpolicy.py").read_text() == "x = 1\n"


def test_a_download_is_tried_again_for_a_server_start(install, tmp_path, monkeypatch):
    tries, slept = [], []

    def repair(paths, **kw):
        tries.append(paths)
        if len(tries) < 3:
            raise LocalmError("no", reason="no network")
        return {"repaired": list(paths), "failed": []}
    monkeypatch.setattr(integrity, "repair", repair)
    monkeypatch.setattr(start_repair_run, "_offline", lambda urls: True)
    monkeypatch.setattr(start_repair_run.time, "sleep", own_thread_only(slept.append))
    run = start_repair_run._Repair(_task(install, tmp_path))
    run.download(["localm/netpolicy.py"])
    assert len(tries) == 3 and slept == [60.0, 60.0] and run.files == ["localm/netpolicy.py"]


@pytest.mark.parametrize("server, net", [(False, "ask"), (True, "off")])
def test_a_download_is_tried_once_where_waiting_cannot_help(install, tmp_path, monkeypatch, capsys,
                                                             server, net):
    from localm import netpolicy
    tries = []

    def repair(paths, **kw):
        tries.append(1)
        raise LocalmError("no", reason="refused")
    monkeypatch.setattr(integrity, "repair", repair)
    monkeypatch.setattr(netpolicy, "network_mode", lambda: net)
    start_repair_run._Repair(_task(install, tmp_path, server=server)).download(["localm/netpolicy.py"])
    assert tries == [1]
    assert "localm/netpolicy.py" in capsys.readouterr().err


def test_a_second_repair_waits_for_the_first(install, tmp_path, monkeypatch):
    from localm import updater
    waits = []
    holder = updater._apply_lock("repair")
    holder.__enter__()

    def sleep(seconds):
        waits.append(seconds)
        holder.__exit__(None, None, None)
    monkeypatch.setattr(start_repair_run.time, "sleep", own_thread_only(sleep))
    assert start_repair_run._Repair(_task(install, tmp_path)).locked(lambda: "done") == "done"
    assert waits == [2]


@pytest.mark.parametrize("comes_back_alone", [True, False])
def test_a_missing_package_is_installed_alone_and_the_set_only_if_that_is_not_enough(
        install, tmp_path, monkeypatch, comes_back_alone):
    calls = []
    monkeypatch.setattr(updater_parts, "_reinstall_deps",
                        lambda root, **kw: calls.append(kw.get("found")) or "done")
    states = iter([False, comes_back_alone])
    monkeypatch.setattr(start_repair_run, "_importable", lambda root, module: next(states))
    error = {"type": "ModuleNotFoundError", "module": "rich.table", "name": None, "file": None}
    start_repair_run._Repair(_task(install, tmp_path, error=error)).missing_package()
    assert calls[0]["names"] == ["rich"]
    assert calls[1:] == ([] if comes_back_alone else [None])


def test_a_package_the_install_never_had_is_left_alone(install, tmp_path, monkeypatch):
    monkeypatch.setattr(updater_parts, "_reinstall_deps",
                        lambda *a, **kw: pytest.fail("installed something"))
    error = {"type": "ModuleNotFoundError", "module": "never_installed_extra", "name": None, "file": None}
    start_repair_run._Repair(_task(install, tmp_path, error=error)).missing_package()


# ------------------------------------------------------- the failing process

@pytest.fixture
def failing(install, monkeypatch):
    """``handle`` in *install*, with the processes it starts recorded."""
    (install / ".venv").mkdir()
    monkeypatch.setattr(start_repair, "install_root", lambda: install)
    monkeypatch.setattr(sys, "prefix", str(install / ".venv"))
    monkeypatch.setattr(sys, "argv", ["localm", "gui", "--no-model"])
    seen = {"tasks": [], "again": [], "status": start_repair.RESTART, "ended": []}

    def call(argv, env):
        seen["tasks"].append((json.loads(env[start_repair._TASK_ENV]), env["PYTHONPATH"]))
        return seen["status"]

    class Ended(BaseException):
        pass

    def end(status):
        seen["ended"].append(status)
        raise Ended()
    monkeypatch.setattr(start_repair.subprocess, "call", call)
    monkeypatch.setattr(start_repair, "_command_again", lambda env: seen["again"].append(env) or 0)
    monkeypatch.setattr(start_repair, "_end", end)
    seen["Ended"] = Ended
    return seen


def test_a_failed_start_runs_the_spare_and_then_the_command_again(install, failing):
    with pytest.raises(failing["Ended"]):
        start_repair.handle(ImportError("x", name="localm.netpolicy"))
    task, path = failing["tasks"][0]
    assert task["root"] == str(install) and task["server"] and not task["asking"]
    assert path.split(os.pathsep)[0] == str(start_repair.spare_dir(install))
    assert failing["again"][0][start_repair.TRIED_ENV] == "fixed"


@pytest.mark.parametrize("armed", [False, True])
@pytest.mark.parametrize("again", ["repair", "rollback"])
def test_the_command_that_runs_again_gets_what_this_start_was_given(
        install, failing, monkeypatch, again, armed):
    from localm import restart_record
    from localm.plugins.gui import cli
    told = json.dumps({"model": "alpha", "loaded": True})
    monkeypatch.setenv("LOCALM_RESTART_MODEL", told)
    monkeypatch.setenv("LOCALM_RESTART_IN_PROGRESS", "browser")
    monkeypatch.setenv("LOCALM_HOME", "as it was given")
    monkeypatch.setattr(start_repair, "_command_again", COMMAND_AGAIN)
    ran = []
    run = start_repair.subprocess.call
    monkeypatch.setattr(start_repair.subprocess, "call",
                        lambda argv, env: ran.append(env) or run(argv, env) if start_repair._TASK_ENV in env
                        else ran.append(env) or 0)
    monkeypatch.setattr(start_repair.os, "execve", lambda path, argv, env: ran.append(env))
    monkeypatch.setenv(restart_record.ENV, "the record")
    monkeypatch.setattr(start_repair.signal, "pthread_sigmask", lambda *a: None, raising=False)
    start_repair.take_marker()
    if armed:
        restart_record.done()
    monkeypatch.setenv("LOCALM_HOME", "as it is now")
    assert cli._model_before_restart()["model"] == "alpha"
    assert cli._should_auto_open_browser(False) is False
    assert "LOCALM_RESTART_MODEL" not in os.environ
    with pytest.raises(failing["Ended"]):
        if again == "repair":
            start_repair.handle(ImportError("x", name="localm.netpolicy"))
        else:
            start_repair.run_again(start_repair.ROLLED_BACK_ENV)
    assert ran[-1]["LOCALM_RESTART_MODEL"] == told
    assert ran[-1]["LOCALM_RESTART_IN_PROGRESS"] == "browser"
    assert ran[-1]["LOCALM_HOME"] == "as it is now"
    assert ran[-1].get(restart_record.ENV) == (None if armed else "the record")
    assert ran[-1].get(start_repair.TRIED_ENV) == ("fixed" if again == "repair" else None)
    assert "LOCALM_RESTART_MODEL" not in os.environ


def test_the_second_failure_only_asks_and_the_third_does_nothing(failing, monkeypatch):
    monkeypatch.setenv(start_repair.TRIED_ENV, "fixed")
    with pytest.raises(failing["Ended"]):
        start_repair.handle(ImportError("x"))
    assert failing["tasks"][0][0]["asking"]
    assert failing["again"][0][start_repair.TRIED_ENV] == "asked"
    assert start_repair.TRIED_ENV not in os.environ
    monkeypatch.setattr(start_repair, "_tried", "asked")
    start_repair.handle(ImportError("x"))
    assert len(failing["tasks"]) == 1


@pytest.mark.parametrize("make", [
    lambda root: (root / ".git").mkdir(),
    lambda root: _write(root, ".localm-update/job.json", "{}"),
    lambda root: _write(root, ".localm-update/spare/VERSION", "0.9\n"),
    lambda root: shutil.rmtree(root / ".localm-update"),
    lambda root: setattr(sys, "prefix", str(root / "another-python")),
])
def test_where_it_cannot_repair_it_starts_nothing(install, failing, make):
    make(install)
    start_repair.handle(ImportError("x"))
    assert failing["tasks"] == [] and failing["ended"] == []


def test_a_server_that_came_up_is_not_repaired(failing):
    start_repair.listening()
    start_repair.handle(ImportError("x"))
    start_repair.handle(KeyboardInterrupt())
    assert failing["tasks"] == []


def test_nothing_changed_leaves_the_error_to_the_caller(failing):
    failing["status"] = 0
    start_repair.handle(ImportError("x"))
    assert failing["tasks"] and failing["again"] == [] and failing["ended"] == []


@pytest.mark.parametrize("name", ["LOCALM_CONSOLE_HIDDEN", "LOCALM_RESTART_IN_PROGRESS"])
def test_a_hidden_or_restarted_console_is_nobody(monkeypatch, name):
    monkeypatch.setattr(startnotes, "can_ask", lambda: True)
    monkeypatch.setattr(startnotes, "_replayed", False)
    assert start_repair._person()
    monkeypatch.setenv(name, "1")
    assert not start_repair._person()


def test_the_page_says_what_was_repaired(monkeypatch):
    monkeypatch.setattr(startnotes, "_notes", [])
    monkeypatch.setenv(start_repair.SAID_ENV, json.dumps(
        {"files": "localm/a.py", "folder": "old", "packages": "x - -> 1"}))
    start_repair.tell_page()
    assert startnotes.notes() == [
        {"kind": "files_repaired", "params": {"names": "localm/a.py", "folder": "old"}},
        {"kind": "packages_repaired", "params": {"names": "x - -> 1"}}]
    assert start_repair.SAID_ENV not in os.environ


@pytest.mark.parametrize("argv0, hooked", [
    ("localm", True), ("localm.exe", True), ("localcoder", True), ("-m", True),
    (os.path.join("site", "localm", "__main__.py"), True), ("pytest", False),
    (os.path.join("site", "other", "__main__.py"), False), ("", False)])
def test_only_a_command_of_localm_gets_the_hook(monkeypatch, argv0, hooked):
    seen, handed = [], []
    monkeypatch.setattr(sys, "argv", [argv0])
    monkeypatch.setattr(sys, "excepthook", lambda *a: seen.append(a[1]))
    monkeypatch.setattr(start_repair, "handle", handed.append)
    plain = sys.excepthook
    start_repair.hook()
    assert (sys.excepthook is not plain) is hooked
    error = ImportError("x")
    sys.excepthook(type(error), error, None)
    assert seen == [error] and handed == ([error] if hooked else [])


def test_the_command_package_installs_the_hook(tmp_path):
    code = ("import sys; sys.argv=['localm']; before=sys.excepthook\n"
            "import localm.cli; print(sys.excepthook is not before)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, "LOCALM_HOME": str(tmp_path)}, check=True)
    assert done.stdout.strip().endswith("True")


def test_a_server_start_that_fails_is_handed_to_the_repair(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from localm.cli import main
    from localm.plugins.gui import cli as gui_cli
    handed = []
    monkeypatch.setattr(start_repair, "handle", handed.append)

    def fail(*a, **kw):
        raise ImportError("a damaged file")
    monkeypatch.setattr(gui_cli, "_prepare_console", fail)
    result = CliRunner().invoke(main, ["gui", "--no-model", "--no-browser"])
    assert result.exit_code == 1
    assert [str(e) for e in handed] == ["a damaged file"]


def test_a_server_that_cannot_be_built_gives_its_port_back(monkeypatch):
    """A second run of the command must not find the port held by the failed first one."""
    from localm import portmux

    class Broken:
        @staticmethod
        def Config(**kwargs):
            raise AttributeError("module 'uvicorn' has no attribute 'Config'")
        Server = None
    made = []
    real = portmux.create_listen_socket
    monkeypatch.setattr(portmux, "create_listen_socket", lambda h, p: made.append(real(h, p)) or made[-1])
    with pytest.raises(AttributeError):
        portmux._run_uvicorn_on_socket(Broken, None, "127.0.0.1", 0, log_level="warning")
    assert made[0].fileno() == -1


def test_a_second_run_never_overwrites_a_kept_copy(install, tmp_path):
    repair = start_repair_run._Repair(_task(install, tmp_path))
    _write(install, "localm/netpolicy.py", "mine = 1\n")
    repair.save("localm/netpolicy.py")
    _write(install, "localm/netpolicy.py", "the release's = 1\n")
    repair.save("localm/netpolicy.py")
    assert (repair.aside / "localm" / "netpolicy.py").read_text() == "mine = 1\n"
    assert repair.aside.name.endswith(f"-{os.getpid()}")


def test_one_repair_at_a_time(tmp_path, monkeypatch):
    waits, order = [], []
    holder = start_repair_run._one_at_a_time(tmp_path / "x.lock", lambda: None)
    holder.__enter__()

    def sleep(seconds):
        order.append("waited")
        holder.__exit__(None, None, None)
    monkeypatch.setattr(start_repair_run.time, "sleep", own_thread_only(sleep))
    with start_repair_run._one_at_a_time(tmp_path / "x.lock", lambda: waits.append(1)):
        order.append("in")
    assert waits == [1] and order == ["waited", "in"]


def test_files_are_not_written_while_a_rollback_holds_the_lock(install, tmp_path, monkeypatch):
    from localm import updater
    (install / "localm" / "netpolicy.py").unlink()
    holder = updater._apply_lock("repair")
    holder.__enter__()
    seen = []

    def sleep(seconds):
        seen.append((install / "localm" / "netpolicy.py").exists())
        holder.__exit__(None, None, None)
    monkeypatch.setattr(start_repair_run.time, "sleep", own_thread_only(sleep))
    start_repair_run._Repair(_task(install, tmp_path)).replace(["localm/netpolicy.py"])
    assert seen == [False] and (install / "localm" / "netpolicy.py").is_file()


def test_a_missing_document_or_page_file_is_left(install, tmp_path, monkeypatch):
    _write(install, "README.md", "x\n")
    _statement(install)
    (install / "README.md").unlink()
    (install / "localm" / "plugins" / "gui" / "static" / "app.js").unlink()
    monkeypatch.setattr(integrity, "repair", lambda *a, **kw: pytest.fail("downloaded"))
    assert not start_repair_run._Repair(_task(install, tmp_path)).fix()


def test_a_download_the_server_refuses_is_not_tried_again(install, tmp_path, monkeypatch):
    tries = []

    def repair(paths, **kw):
        tries.append(1)
        raise LocalmError("no", reason="this release has no build")
    monkeypatch.setattr(integrity, "repair", repair)
    monkeypatch.setattr(start_repair_run, "_offline", lambda urls: False)
    start_repair_run._Repair(_task(install, tmp_path)).download(["localm/netpolicy.py"])
    assert tries == [1]


def test_the_spare_keeps_the_release_content_of_a_file_damaged_later(install):
    spare = start_repair.spare_dir(install) / "localm" / "netpolicy.py"
    _write(install, "localm/netpolicy.py", "def broken(:\n")
    start_repair.write_spare(install)
    assert spare.read_text() == FILES["localm/netpolicy.py"]


def test_the_spare_of_a_first_write_over_a_damaged_file_is_renewed(tmp_path):
    root = tmp_path / "r"
    for rel, text in FILES.items():
        _write(root, rel, text)
    _statement(root)
    _write(root, "localm/netpolicy.py", "def broken(:\n")
    assert start_repair.write_spare(root)
    _write(root, "localm/netpolicy.py", FILES["localm/netpolicy.py"])
    assert start_repair.write_spare(root)
    assert (start_repair.spare_dir(root) / "localm" / "netpolicy.py").read_text() == FILES["localm/netpolicy.py"]


def test_no_package_step_runs_with_the_network_setting_off(install, tmp_path, monkeypatch):
    from localm import updater

    def refuse(root):
        raise LocalmError("the network setting is off", reason="net_mode off")
    monkeypatch.setattr(updater, "_require_deps_source", refuse)
    monkeypatch.setattr(updater_parts, "_reinstall_deps", lambda *a, **kw: pytest.fail("installed"))
    monkeypatch.setattr(start_repair_run, "_importable", lambda root, module: False)
    error = {"type": "ModuleNotFoundError", "module": "rich", "name": None, "file": None}
    run = start_repair_run._Repair(_task(install, tmp_path, error=error))
    run.missing_package()
    assert run.packages == []


def test_a_byte_order_mark_is_no_damage(install):
    (install / "localm" / "table.json").write_bytes(b"\xef\xbb\xbf" + b'{"a": 2}')
    assert _broken(install, NOTHING) == []


def test_what_the_process_before_left_does_not_reach_children(monkeypatch):
    for name in (start_repair.TRIED_ENV, start_repair.SAID_ENV, start_repair.ROLLED_BACK_ENV):
        monkeypatch.setenv(name, "1")
    start_repair.take_marker()
    assert not [n for n in (start_repair.TRIED_ENV, start_repair.SAID_ENV,
                            start_repair.ROLLED_BACK_ENV) if n in os.environ]
    assert start_repair.after_rollback() and start_repair._tried == "1"


@pytest.mark.parametrize("server, offline, tries, waited", [
    (True, True, 3, 2), (True, False, 1, 0), (False, True, 1, 0)])
def test_a_package_waits_for_the_connection_as_a_file_does(install, tmp_path, monkeypatch, capsys,
                                                           server, offline, tries, waited):
    from localm import updater
    seen, slept = [], []

    def reinstall(root, **kw):
        seen.append(kw.get("found"))
        if len(seen) < 3:
            raise LocalmError("the dependencies could not be reinstalled", reason="connection refused")
        return "done"
    monkeypatch.setattr(updater, "_require_deps_source", lambda root: None)
    monkeypatch.setattr(updater_parts, "_reinstall_deps", reinstall)
    monkeypatch.setattr(start_repair_run, "_offline", lambda urls: offline)
    monkeypatch.setattr(start_repair_run.time, "sleep", own_thread_only(slept.append))
    run = start_repair_run._Repair(_task(install, tmp_path, server=server))
    assert run.reinstall("uvicorn", found={"names": ["uvicorn"]}) is (tries == 3)
    assert len(seen) == tries and slept == [60.0] * waited
    if tries == 1:
        assert "uvicorn" in capsys.readouterr().err


def test_a_server_that_answers_with_an_error_is_reachable(monkeypatch):
    import urllib.error

    from localm import http_ssl

    def answer(error):
        def opened(*a, **kw):
            raise error
        monkeypatch.setattr(http_ssl, "verified_urlopen", opened)
        return start_repair_run._offline(["https://pypi.org/simple/"])
    assert answer(urllib.error.HTTPError("u", 404, "no", {}, None)) is False
    assert answer(urllib.error.URLError("refused")) is True
    assert answer(TimeoutError()) is True


def test_the_messages_of_the_failing_process_follow_the_setting(install, failing, capsys):
    (install / "home").mkdir()
    (install / "home" / "config.json").write_text('{"language": "de"}', encoding="utf-8")
    shutil.rmtree(install / ".localm-update")
    os.environ.pop("LOCALM_HOME")
    start_repair.handle(ImportError("x"))
    assert "noch keine Ersatzkopie" in capsys.readouterr().err
