# SPDX-License-Identifier: AGPL-3.0-or-later
"""The resume checkpoint lives under HOME/checkpoints/, never in the project tree: a
<cwd>/.localcoder/checkpoint.json is not read, moved or removed. Project-local
config.toml, LOCALCODER.md, and full-mode transcripts are unaffected (not exercised here)."""

import json
from unittest.mock import patch

import pytest

from localm.plugins.coder.audit import SessionMode


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _agent(cwd, **kw):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        return Agent(_Stub(), cwd=cwd, auto_approve=True, self_verify=False, **kw)


def test_checkpoint_written_under_home_not_project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    proj = tmp_path / "proj"; proj.mkdir()

    a = _agent(proj, mode=SessionMode.LOG)
    a._messages = [{"role": "user", "content": "hi"}]
    assert a.save_checkpoint() is True

    cp = a._checkpoint_path
    assert home in cp.parents                 # under HOME/checkpoints/...
    assert cp.is_file()
    assert not (proj / ".localcoder").exists()  # NOTHING left in the project tree


@pytest.mark.parametrize("mode", [SessionMode.LOG, SessionMode.PRIVACY])
@pytest.mark.parametrize("text", [
    json.dumps({"version": 1, "state": "interrupted", "turns": 2, "read_outside": False,
                "messages": [{"role": "user", "content": "x"}]}),
    "{ damaged",
], ids=["readable", "damaged"])
def test_a_file_in_the_project_is_no_saved_session(tmp_path, monkeypatch, text, mode):
    home = tmp_path / "home"
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    from localm.plugins.coder.agent import checkpoint_info
    proj = tmp_path / "proj"; proj.mkdir()
    brought = proj / ".localcoder" / "checkpoint.json"
    brought.parent.mkdir(parents=True)
    brought.write_text(text, encoding="utf-8")

    assert checkpoint_info(proj) is None
    a = _agent(proj, mode=mode)
    own_id = a._checkpoint_id
    assert a.resume_session() is None
    assert a._messages == [] and a._checkpoint_id == own_id
    a.clear_checkpoint()
    assert brought.read_text(encoding="utf-8") == text
    assert not [p for p in home.rglob("*.json") if p.parent.parent.name == "checkpoints"]


def test_checkpoint_info_probe_without_an_agent(tmp_path, monkeypatch):
    home = tmp_path / "home"
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    from localm.plugins.coder.agent import checkpoint_info, _checkpoint_path_for
    proj = tmp_path / "proj"; proj.mkdir()

    assert checkpoint_info(proj) is None        # nothing saved yet

    cp = _checkpoint_path_for(proj, "abc123")
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({
        "version": 1, "turns": 1, "total_tokens": 7,
        "interrupted_at": "2026-06-22T10:00:00",
        "messages": [{"role": "user", "content": "a"},
                     {"role": "assistant", "content": "b"}],
    }), encoding="utf-8")

    info = checkpoint_info(proj)
    assert info["turns"] == 1 and info["messages"] == 2 and info["total_tokens"] == 7
    assert info["interrupted_at"] == "2026-06-22T10:00:00"
    assert info["id"] == "abc123"


def test_distinct_projects_get_distinct_checkpoint_dirs(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    from localm.plugins.coder.agent.checkpoint import _project_dir_for
    p1 = tmp_path / "one"; p1.mkdir()
    p2 = tmp_path / "two"; p2.mkdir()
    assert _project_dir_for(p1) != _project_dir_for(p2)
    assert _project_dir_for(p1) == _project_dir_for(p1)   # stable per project


def test_distinct_sessions_in_one_project_get_distinct_checkpoint_files(
        tmp_path, monkeypatch):
    """Two sessions in the SAME project must land in two different files. One
    shared file per project means each session silently overwrites the last."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    from localm.plugins.coder.agent import _checkpoint_path_for
    proj = tmp_path / "proj"; proj.mkdir()
    assert _checkpoint_path_for(proj, "session-a") != _checkpoint_path_for(proj, "session-b")
    assert _checkpoint_path_for(proj, "session-a") == _checkpoint_path_for(proj, "session-a")


def test_save_checkpoint_failure_is_logged_not_silent(tmp_path, monkeypatch, caplog):
    """NEW-CODER-CHECKPOINT-NONATOMIC: a save failure must not be swallowed
    outright - the user has no other way to learn their resume checkpoint did
    not persist. It also has to be OBSERVABLE by a caller other than the log:
    save_checkpoint() reports False on this exact failure, which is what
    CoderSession.persist_checkpoint() (sessions.py) checks to decide whether
    to surface a session-level warning."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    proj = tmp_path / "proj"; proj.mkdir()
    a = _agent(proj, mode=SessionMode.LOG)
    a._messages = [{"role": "user", "content": "hi"}]

    with patch("localm.plugins.coder.agent.persistence.atomic_write",
               side_effect=OSError("disk full")):
        with caplog.at_level("WARNING"):
            result = a.save_checkpoint()          # must not raise

    assert result is False
    assert any("save_checkpoint" in r.message for r in caplog.records)
    assert not a._checkpoint_path.exists()   # no torn/partial file either


def test_save_checkpoint_uses_the_atomic_write_helper(tmp_path, monkeypatch):
    """The write goes through storekit.atomic_write (tmp + os.replace), not a
    bare write_text, so a crash mid-write cannot leave a torn checkpoint."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    proj = tmp_path / "proj"; proj.mkdir()
    a = _agent(proj, mode=SessionMode.LOG)
    a._messages = [{"role": "user", "content": "hi"}]

    with patch("localm.plugins.coder.agent.persistence.atomic_write") as mock_write:
        a.save_checkpoint()
    assert mock_write.call_count == 1
    written_path, written_data = mock_write.call_args[0]
    assert written_path == a._checkpoint_path
    assert json.loads(written_data)["messages"] == a._messages


def test_checkpoint_info_reports_unreadable_for_a_corrupt_checkpoint(
        tmp_path, monkeypatch):
    """A user whose only checkpoint is corrupt must be told it exists but
    could not be read - not the same "nothing to resume" answer as never
    having saved one at all."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    from localm.plugins.coder.agent import checkpoint_info, _checkpoint_path_for
    proj = tmp_path / "proj"; proj.mkdir()

    assert checkpoint_info(proj) is None        # nothing saved yet - unchanged

    cp = _checkpoint_path_for(proj, "abc123")
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text("{not valid json", encoding="utf-8")

    assert checkpoint_info(proj) == {"unreadable": True}


def _agent_with_real_project_map(cwd, **kw):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        return Agent(_Stub(), cwd=cwd, auto_approve=True, self_verify=False, **kw)


def test_checkpoint_info_is_none_when_only_the_project_map_exists(
        tmp_path, monkeypatch):
    """A log-mode agent writes projectmap.json beside the checkpoints at
    startup; with no checkpoint saved, checkpoint_info reports nothing to
    resume rather than an unreadable session."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    from localm.plugins.coder.agent import checkpoint_info
    from localm.plugins.coder.agent.checkpoint import (
        _project_dir_for, _project_map_path_for, list_checkpoints,
    )
    proj = tmp_path / "proj"; proj.mkdir()
    (proj / "main.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    _agent_with_real_project_map(proj, mode=SessionMode.LOG)

    assert _project_map_path_for(proj).is_file()
    assert [p.name for p in _project_dir_for(proj).iterdir()] == ["projectmap.json"]
    assert checkpoint_info(proj) is None
    assert list_checkpoints(proj) == []


def test_checkpoint_info_reports_unreadable_checkpoint_beside_a_project_map(
        tmp_path, monkeypatch):
    """A corrupt checkpoint next to the project map is still reported as
    unreadable."""
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    from localm.plugins.coder.agent import checkpoint_info, _checkpoint_path_for
    from localm.plugins.coder.agent.checkpoint import _project_map_path_for
    proj = tmp_path / "proj"; proj.mkdir()
    (proj / "main.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    _agent_with_real_project_map(proj, mode=SessionMode.LOG)
    assert _project_map_path_for(proj).is_file()

    cp = _checkpoint_path_for(proj, "abc123")
    cp.write_text("{not valid json", encoding="utf-8")

    assert checkpoint_info(proj) == {"unreadable": True}


def test_a_checkpoint_stamped_newer_than_understood_is_refused_and_named(tmp_path, caplog):
    import json
    import logging
    from localm.plugins.coder.agent.checkpoint import _read_checkpoint
    p = tmp_path / "ck.json"
    p.write_text(json.dumps({"version": 2, "messages": []}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert _read_checkpoint(p) is None
    assert str(p) in caplog.text and "newer" in caplog.text
    p.write_text(json.dumps({"version": 1, "messages": []}), encoding="utf-8")
    assert _read_checkpoint(p) == {"version": 1, "messages": []}


def test_restricted_clear_leaves_legacy_checkpoints_alone(tmp_path, monkeypatch):
    """A restricted session deletes nothing under .localcoder and no other
    session's legacy checkpoint; it removes only its own per-id file."""
    home = tmp_path / "home"
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    from localm.plugins.coder.agent.checkpoint import _legacy_home_checkpoint_path_for
    proj = tmp_path / "proj"; proj.mkdir()
    legacy = proj / ".localcoder" / "checkpoint.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{}", encoding="utf-8")
    legacy_home = _legacy_home_checkpoint_path_for(proj)
    legacy_home.parent.mkdir(parents=True, exist_ok=True)
    legacy_home.write_text("{}", encoding="utf-8")

    a = _agent(proj, mode=SessionMode.LOG, restricted=True)
    own = a._checkpoint_path
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text("{}", encoding="utf-8")

    a.clear_checkpoint()
    assert legacy.exists()
    assert legacy_home.exists()
    assert not own.exists()


def test_unrestricted_clear_removes_the_legacy_file_but_none_of_the_project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    from localm.plugins.coder.agent.checkpoint import _legacy_home_checkpoint_path_for
    proj = tmp_path / "proj"; proj.mkdir()
    in_project = proj / ".localcoder" / "checkpoint.json"
    in_project.parent.mkdir(parents=True)
    in_project.write_text("{}", encoding="utf-8")
    legacy_home = _legacy_home_checkpoint_path_for(proj)
    legacy_home.parent.mkdir(parents=True, exist_ok=True)
    legacy_home.write_text("{}", encoding="utf-8")

    a = _agent(proj, mode=SessionMode.LOG)
    a.clear_checkpoint()
    assert not legacy_home.exists()
    assert in_project.read_text(encoding="utf-8") == "{}"
