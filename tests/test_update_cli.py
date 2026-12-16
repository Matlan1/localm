# SPDX-License-Identifier: AGPL-3.0-or-later
"""The `localm update` and `localm issues` CLI commands (monkeypatched updater /
issue_tracker so no network). Apply is user-initiated; failures are surfaced, not
faked."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from localm import config, issue_tracker, updater
from localm.cli import main


# ------------------------------ update ----------------------------------

def test_update_not_configured(monkeypatch):
    monkeypatch.setattr(updater, "available", lambda: False)
    r = CliRunner().invoke(main, ["update"])
    assert r.exit_code == 1 and "not configured" in r.output


@pytest.mark.parametrize("args", [["update"], ["update", "--check"]])
def test_an_empty_update_url_fails_the_check(args):
    # The real config path: update_url and bugreport_upload_url set to "" switch
    # the updater off, and a script running the check can tell that from "up to
    # date".
    config.save_config({**config.load_config(), "update_url": "",
                        "bugreport_upload_url": ""})
    assert not updater.available()
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 1
    assert "The updater is not configured" in r.output
    assert "up to date" not in r.output


def test_update_check_up_to_date(monkeypatch):
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {
        "current": "0.2.0", "latest": "0.2.0", "newer": False, "notes": "", "asset": None})
    r = CliRunner().invoke(main, ["update", "--check"])
    assert "up to date" in r.output


def test_update_check_unrecognized_tag_reports_uncertainty_not_up_to_date(monkeypatch):
    """When the comparator could not order the tags (info's "comparable" is
    False), the CLI says so and never reports "up to date"."""
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {
        "current": "0.1.4", "latest": "nightly", "newer": False, "comparable": False,
        "notes": "", "asset": None})
    r = CliRunner().invoke(main, ["update", "--check"])
    out = " ".join(r.output.split())
    assert "Could not tell" in out
    assert "localm is up to date" not in out


@pytest.mark.parametrize("current,latest,says,never", [
    ("0.1.4", "nightly", "Could not tell", "localm is up to date"),
    ("0.2.0", "v0.2.0", "up to date", "Could not tell"),
])
def test_update_check_reads_what_the_real_check_returns(monkeypatch, current, latest, says, never):
    """`localm update --check` on the real updater.check(), with only the proxy
    reply faked: the CLI and check() agree on the fields they share."""
    import json

    from localm import _version
    from tests._net_config import set_config
    set_config(monkeypatch, lambda: {"bugreport_upload_url": "https://w"})
    monkeypatch.setattr(_version, "read_version", lambda: current)

    def opener(method, url, data, headers, timeout):
        return 200, json.dumps({"version": latest}).encode("utf-8")
    real_check = updater.check
    monkeypatch.setattr(updater, "check", lambda **kw: real_check(opener=opener, **kw))
    r = CliRunner().invoke(main, ["update", "--check"])
    out = " ".join(r.output.split())
    assert says in out, out
    assert never not in out, out


def test_update_check_blocked_by_net_policy(monkeypatch):
    """A net-policy refusal flows through the 'Could not check for updates'
    path: it shows the short reason and never claims the update is up to
    date."""
    from localm.bugreport import LocalmError
    monkeypatch.setattr(updater, "available", lambda: True)

    def boom():
        raise LocalmError(config.net_off_lead("no update check was made"),
                          reason=config.NET_OFF_UPDATE_REMEDY)

    monkeypatch.setattr(updater, "check", boom)
    r = CliRunner().invoke(main, ["update", "--check"])
    output = " ".join(r.output.split())   # rich wraps long lines; normalize whitespace first
    assert "Could not check for updates" in output
    assert config.net_off_lead("no update check was made") in output
    assert "up to date" not in output


def test_update_check_reports_available(monkeypatch):
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {
        "current": "0.1.0", "latest": "v0.2.0", "newer": True, "notes": "cool stuff",
        "asset": {"id": 3}})
    r = CliRunner().invoke(main, ["update", "--check"])
    assert "Update available: v0.2.0" in r.output
    assert "Run `localm update` to apply" in r.output


def _newer(monkeypatch):
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check", lambda: {
        "current": "0.1.0", "latest": "v0.2.0", "newer": True, "notes": "", "asset": {"id": 3}})


def test_update_hands_the_update_over_with_yes(monkeypatch):
    from localm import _update_parent, updater_handoff
    _newer(monkeypatch)
    monkeypatch.setenv(_update_parent.WORK, "1")
    captured = {}

    def prepare(aid, **kw):
        captured["aid"] = aid
        return updater_handoff.Prepared(Path("."), "0" * 32, "0.1.0", "0.2.0", None, True,
                                        None, False, None)

    monkeypatch.setattr(updater_handoff, "prepare", prepare)
    monkeypatch.setattr(updater_handoff, "hand_off",
                        lambda prepared, **kw: captured.update(mode=kw["mode"], new=prepared.new))
    r = CliRunner().invoke(main, ["update", "--yes"])
    assert r.exit_code == _update_parent.HANDED_OFF, r.output
    assert captured == {"aid": 3, "mode": "command", "new": "0.2.0"}


def test_update_apply_failure_is_surfaced(monkeypatch):
    from localm import _update_parent, updater_handoff
    from localm.bugreport import LocalmError
    _newer(monkeypatch)
    monkeypatch.setenv(_update_parent.WORK, "1")

    def boom(aid, **kw):
        raise LocalmError("the update was not started; nothing was changed",
                          reason="its check ended with 1")

    monkeypatch.setattr(updater_handoff, "prepare", boom)
    r = CliRunner().invoke(main, ["update", "--yes"])
    assert r.exit_code == 1
    output = " ".join(r.output.split())
    assert "Update failed" in output and "its check ended with 1" in output


def test_an_update_not_started_by_the_localm_command_changes_nothing(monkeypatch):
    from localm import _update_parent, updater_handoff
    _newer(monkeypatch)
    monkeypatch.delenv(_update_parent.WORK, raising=False)
    monkeypatch.setattr(updater_handoff, "prepare",
                        lambda *a, **k: pytest.fail("prepared without its waiting parent"))
    r = CliRunner().invoke(main, ["update", "--yes"])
    assert r.exit_code == 1
    assert "start it with the localm command" in " ".join(r.output.split())


def test_update_rollback(monkeypatch):
    monkeypatch.setattr(updater, "rollback_last", lambda **kw: {"rolled_back": True, "backup": "b"})
    from localm.cli import _core
    steps = []
    monkeypatch.setattr(_core, "_finish_pending_runtime_update",
                        lambda c: c == "gui" and steps.append("runtime"))
    monkeypatch.setattr(_core, "_finish_pending_component_update",
                        lambda c: c == "gui" and steps.append("components"))
    r = CliRunner().invoke(main, ["update", "--rollback"])
    assert "Rolled back" in r.output
    assert steps == ["runtime", "components"], "the parts follow the restored version"



def _rollback_help() -> str:
    cmd = main.commands["update"]
    opt = next(p for p in cmd.params if p.name == "do_rollback")
    return " ".join(str(opt.help).split())


def test_rollback_help_describes_what_rollback_does_after_an_update(monkeypatch):
    """After an update carried out by the program its build ships there is no backup;
    `localm update --rollback` installs the replaced version again, and its --help
    says so instead of promising a restore from a backup."""
    import json
    import time

    from localm import _version
    from localm.config import home_dir
    from localm.update_mechanism import applier
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.6")
    monkeypatch.setattr(updater, "available", lambda: False)
    updates = home_dir() / "updates"
    updates.mkdir(parents=True, exist_ok=True)
    (updates / applier.RESULT).write_text(json.dumps(
        {"state": "new", "from": "0.3.5", "to": "0.3.6", "at": time.time()}),
        encoding="utf-8")

    info = updater.rollback_info()
    assert info["reinstall"] and info["backup"] is None and info["version"] == "0.3.5"
    r = CliRunner().invoke(main, ["update", "--rollback"])
    assert r.exit_code == 1
    assert "install 0.3.5 again" in " ".join(r.output.split())

    help_text = _rollback_help()
    assert "from the last update backup" not in help_text
    assert "installed again" in help_text and "--to" in help_text
    full = CliRunner().invoke(main, ["update", "--help"])
    assert "installed again" in " ".join(full.output.split())


def test_rollback_help_names_the_backup_an_older_update_left(monkeypatch):
    """The backup of an update an older localm carried out is restored from disk;
    --help names that case too."""
    assert "restored from disk" in _rollback_help()


# ------------------------------ issues ----------------------------------

def test_issues_list(monkeypatch):
    monkeypatch.setattr(issue_tracker, "available", lambda: True)
    monkeypatch.setattr(issue_tracker, "filed_status", lambda **kw: [
        {"number": 5, "state": "open", "title": "bug a"},
        {"number": 6, "state": "closed", "title": "bug b"}])
    r = CliRunner().invoke(main, ["issues"])
    assert "#5" in r.output and "#6" in r.output and "2 issue" in r.output


def test_issues_one(monkeypatch):
    monkeypatch.setattr(issue_tracker, "available", lambda: True)
    monkeypatch.setattr(issue_tracker, "get_issue",
                        lambda n: {"number": 12, "state": "closed", "title": "fixed", "html_url": "u"})
    r = CliRunner().invoke(main, ["issues", "12"])
    assert "#12" in r.output and "closed" in r.output


def test_issues_not_configured(monkeypatch):
    monkeypatch.setattr(issue_tracker, "available", lambda: False)
    r = CliRunner().invoke(main, ["issues"])
    assert r.exit_code == 1 and "not configured" in r.output


def test_issues_with_network_off_prints_the_remedy(monkeypatch):
    from localm import config
    opened = []
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    monkeypatch.setattr(issue_tracker, "available", lambda: True)
    monkeypatch.setattr(issue_tracker, "endpoint", lambda: ("https://w", None))
    monkeypatch.setattr("localm._proxy._default_opener", lambda *a, **kw: opened.append(a))
    r = CliRunner().invoke(main, ["issues", "3"])
    output = " ".join(r.output.split())
    assert opened == []
    assert "Could not load issues" in output
    assert config.NET_OFF_REMEDY in output


_SERVER = {"key": "10-a", "pid": 10, "purpose": "server", "parent": None, "restarts": True}
_DOG = {"key": "11-b", "pid": 11, "purpose": "crash watchdog", "parent": "10-a"}


def _update_with(monkeypatch, processes, *args, **invoke):
    """``localm update`` against a prepared update that finds *processes* running; returns
    the result and the keys the hand-over was confirmed with (None: not handed over)."""
    from localm import _update_parent, updater_handoff
    _newer(monkeypatch)
    monkeypatch.setenv(_update_parent.WORK, "1")
    handed = {}

    def prepare(aid, **kw):
        prepared = updater_handoff.Prepared(
            Path("."), "0" * 32, "0.1.0", "0.2.0", None, True, None, False, None,
            processes=[dict(p) for p in processes],
            servers={"10-a": {"url": "http://127.0.0.1:1/v1", "token": None}})
        for p in prepared.processes:
            p["owned"] = prepared.owned(p)
        return prepared

    monkeypatch.setattr(updater_handoff, "prepare", prepare)
    monkeypatch.setattr(updater_handoff, "hand_off",
                        lambda prepared, **kw: handed.update(confirmed=kw["confirmed"]))
    r = CliRunner().invoke(main, ["update", *args], **invoke)
    return r, handed.get("confirmed")


@pytest.mark.parametrize("purpose", ["crash watchdog", "koboldcpp", "koboldcpp watcher",
                                     "comfyui"])
def test_yes_updates_a_running_server_with_its_helpers(monkeypatch, purpose):
    from localm import _update_parent
    helper = {**_DOG, "purpose": purpose}
    r, confirmed = _update_with(monkeypatch, [_SERVER, helper], "--yes")
    assert r.exit_code == _update_parent.HANDED_OFF, r.output
    assert confirmed == ["10-a", "11-b"]
    assert "ends with its server" in " ".join(r.output.split())


def test_yes_still_refuses_a_process_that_is_not_part_of_a_server(monkeypatch):
    chat = {"key": "12-c", "pid": 12, "purpose": "chat", "parent": None}
    r, confirmed = _update_with(monkeypatch, [_SERVER, _DOG, chat], "--yes")
    refusal = " ".join(r.output.split()).split("Not installed")[1]
    assert r.exit_code == 1 and confirmed is None
    assert "chat (pid 12)" in refusal and "crash watchdog" not in refusal


@pytest.mark.parametrize("purpose", ["crash watchdog", "comfyui"])
@pytest.mark.parametrize("parent", [None, "99-z"])
def test_yes_still_refuses_a_helper_that_belongs_to_no_restarting_server(
        monkeypatch, purpose, parent):
    r, confirmed = _update_with(
        monkeypatch, [_SERVER, {**_DOG, "purpose": purpose, "parent": parent}], "--yes")
    assert r.exit_code == 1 and confirmed is None
    assert f"{purpose} (pid 11)" in " ".join(r.output.split()).split("Not installed")[1]


def test_yes_still_refuses_a_coder_background_job_of_a_server(monkeypatch):
    r, confirmed = _update_with(
        monkeypatch, [_SERVER, {**_DOG, "purpose": "coder shell"}], "--yes")
    assert r.exit_code == 1 and confirmed is None
    assert "coder shell (pid 11)" in " ".join(r.output.split()).split("Not installed")[1]


def test_agreeing_updates_a_running_server_with_its_crash_watchdog(monkeypatch):
    """Without ``--yes`` at a terminal the user is asked once and agrees; the hand-over
    confirms the server and its watchdog, so the update ends the watchdog with the server."""
    import sys

    from localm import _update_parent, updater_handoff
    from localm.cli import maintenance
    monkeypatch.setenv(_update_parent.WORK, "1")
    asked, handed = [], {}
    monkeypatch.setattr(
        updater_handoff, "prepare",
        lambda aid, **kw: updater_handoff.Prepared(
            Path("."), "0" * 32, "0.1.0", "0.2.0", None, True, None, False, None,
            processes=[dict(_SERVER), dict(_DOG)],
            servers={"10-a": {"url": "http://127.0.0.1:1/v1", "token": None}}))
    monkeypatch.setattr(updater_handoff, "hand_off",
                        lambda prepared, **kw: handed.update(confirmed=kw["confirmed"]))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(maintenance.click, "confirm", lambda *a, **k: asked.append(a) or True)
    with pytest.raises(SystemExit) as stop:
        maintenance._install_with_applier(3, None, yes=False)
    assert stop.value.code == _update_parent.HANDED_OFF
    assert len(asked) == 1 and handed["confirmed"] == ["10-a", "11-b"]
