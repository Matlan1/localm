# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm coder` exit codes and argument handling: a one-shot that did not
finish exits 1 and says how to continue, a misused --resume and a TASK-less
--estimate refuse before any backend is built or transcript saved, the episode
flags tell an unreadable archive (3) from a missing id (1), an untrusted project
`model` is reported, and the attach line names the api server."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from localm.plugins.coder.cli import _main
from tests.plugins.coder.test_last_run_ok_per_run import _BREAKER_RUN, _Scripted


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    return home


@pytest.fixture
def proj(home, tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


def _flat(output: str) -> str:
    return re.sub(r"[│╭╮╯╰─\s]+", " ", output)


def _invoke(proj, *args, with_model=True):
    argv = ["--cwd", str(proj), *args]
    if with_model:
        argv = ["-m", "stub-model", *argv]
    return CliRunner().invoke(_main.main, argv)


def _no_backend(monkeypatch):
    built = MagicMock(side_effect=AssertionError("a backend was built"))
    monkeypatch.setattr(_main, "_build_backend", built)
    return built


class TestOneShotThatDoesNotFinish:
    def test_a_run_ending_on_the_circuit_breaker_exits_1_and_says_how_to_continue(
            self, proj, monkeypatch):
        backend = _Scripted(_BREAKER_RUN)
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        r = _invoke(proj, "--yes", "read the missing file")
        assert r.exit_code == 1, r.output
        text = _flat(r.output)
        assert "Task not finished (exit 1)" in text
        assert "circuit breaker" in text
        assert "To continue, run localm coder again" in text

    def test_a_change_request_answered_without_writing_exits_1_naming_why(
            self, proj, monkeypatch):
        backend = _Scripted(["Done."])
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        r = _invoke(proj, "--yes", "now add tests")
        assert r.exit_code == 1, r.output
        assert ("Task not finished (exit 1): no file changed, although the task asks "
                "for a change" in _flat(r.output))

    def test_a_finished_run_exits_0_without_the_line(self, proj, monkeypatch):
        backend = _Scripted(["All done."])
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        r = _invoke(proj, "--yes", "say something")
        assert r.exit_code == 0, r.output
        assert "Task not finished" not in r.output

    def test_a_run_the_user_stopped_still_exits_0(self, proj, monkeypatch):
        agent = MagicMock()
        agent._patch_chunks = []
        agent.notes_news.return_value = None
        agent.has_patch.return_value = False
        agent._user_stopped = True
        backend = MagicMock()
        backend.model_id = "stub-model"
        result = MagicMock(success=False, response="[stopped]", denied=())
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        monkeypatch.setattr(_main, "build_agent", lambda *a, **k: agent)
        monkeypatch.setattr(_main, "run_single_task", lambda *a, **k: result)
        monkeypatch.setattr(_main, "finish_agent", lambda a: None)
        r = _invoke(proj, "--yes", "do x")
        assert r.exit_code == 0, r.output
        assert "Task not finished" not in r.output


class TestArgumentsRefusedBeforeAnythingStarts:
    def test_resume_given_a_task_exits_2_and_saves_no_transcript(
            self, proj, monkeypatch):
        built = _no_backend(monkeypatch)
        r = _invoke(proj, "--mode", "full", "--resume",
                    "python server.py fails with a SyntaxError. Fix it.")
        assert r.exit_code == 2, r.output
        assert "checkpoint id" in _flat(r.output)
        built.assert_not_called()
        assert not (proj / ".localcoder" / "sessions").exists()

    def test_estimate_without_a_task_refuses_before_a_backend_is_built(
            self, proj, monkeypatch):
        built = _no_backend(monkeypatch)
        r = _invoke(proj, "--estimate")
        assert r.exit_code == 1, r.output
        assert "--estimate requires a TASK" in r.output
        built.assert_not_called()
        r = _invoke(proj, "--estimate", "--ci")
        assert r.exit_code == 2, r.output
        built.assert_not_called()


class TestEpisodeArchiveExitCodes:
    def test_an_unreadable_archive_exits_3_and_a_missing_id_exits_1(
            self, proj, monkeypatch):
        from localm.plugins.coder.episodes import EpisodeStore
        store = EpisodeStore(proj)
        store.archive_path.parent.mkdir(parents=True, exist_ok=True)
        store.archive_path.write_text(
            json.dumps({"id": "other", "lesson": "x"}) + "\n", encoding="utf-8")

        r = _invoke(proj, "--restore-episode", "nope", with_model=False)
        assert r.exit_code == 1, r.output
        assert "No archived episode with id nope" in r.output

        real_read = Path.read_bytes

        def locked(self, *a, **k):
            if self.name == store.archive_path.name:
                raise PermissionError("locked by another process")
            return real_read(self, *a, **k)

        monkeypatch.setattr(Path, "read_bytes", locked)
        r = _invoke(proj, "--restore-episode", "nope", with_model=False)
        assert r.exit_code == 3, r.output
        assert "Could not read the episode archive" in _flat(r.output)
        r = _invoke(proj, "--episodes-archive", with_model=False)
        assert r.exit_code == 3, r.output


class TestUntrustedProjectModel:
    def _config(self, proj):
        d = proj / ".localcoder"
        d.mkdir()
        (d / "config.toml").write_text('model = "stub-model"\n', encoding="utf-8")

    def test_the_ignored_model_is_reported_with_the_way_to_trust(
            self, proj, monkeypatch):
        self._config(proj)
        backend = _Scripted(["All done."])
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        r = _invoke(proj, "--yes", "say something", with_model=False)
        text = _flat(r.output)
        assert "sets `model`" in text and "not trusted" in text
        assert "--trust-hooks" in text

    def test_an_explicit_model_needs_no_warning(self, proj, monkeypatch):
        self._config(proj)
        backend = _Scripted(["All done."])
        monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
        r = _invoke(proj, "--yes", "say something")
        assert "sets `model`" not in _flat(r.output)

    def test_a_trusted_project_leaves_nothing_out(self, proj):
        from localm.plugins.coder.project_config import ignored_untrusted_keys
        self._config(proj)
        assert ignored_untrusted_keys(proj, trusted=False) == ["model"]
        assert ignored_untrusted_keys(proj, trusted=True) == []


class TestWording:
    def test_the_attach_line_names_the_api_server_not_a_session_mode(
            self, proj, home, monkeypatch):
        from localm import instances
        from localm.plugins.coder import display
        monkeypatch.setattr(instances, "resolve_root_dir", lambda **k: str(proj))
        monkeypatch.setattr(instances, "attach_target", lambda *a, **k: {
            "base_url": "http://127.0.0.1:9", "token": "t", "port": 9,
            "mode": "api"})
        seen = []
        monkeypatch.setattr(display.console, "print",
                            lambda *a, **k: seen.append(" ".join(map(str, a))))
        import click
        with click.Context(_main.main):
            _main._build_backend(
                None, None, "stub-model", "localm", False, None, False, False,
                proj, False, probe_only=True)
        line = _flat(" ".join(seen))
        assert "api server" in line
        assert "mode api" not in line

    def test_help_and_docs_say_system_md_needs_a_trusted_project(self):
        r = CliRunner().invoke(_main.main, ["--help"])
        text = _flat(r.output)
        assert "project is trusted" in text
        docs = (Path(__file__).resolve().parents[3] / "docs" / "cli.md"
                ).read_text(encoding="utf-8")
        assert "once the project is trusted" in docs


import pytest as _pytest_for_listener  # noqa: E402

@_pytest_for_listener.fixture(autouse=True)
def _the_stubbed_instance_listener_is_ours(monkeypatch):
    """The instance these tests fake has no listening socket; the attach
    drops an instance whose listener this OS user does not run."""
    monkeypatch.setattr("localm.peer_routing.peer_listener_is_ours",
                        lambda host, port: True)
