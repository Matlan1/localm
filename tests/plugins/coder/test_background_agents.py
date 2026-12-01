# SPDX-License-Identifier: AGPL-3.0-or-later
"""Background sub-agents: non-blocking delegation that keeps every safety
property the synchronous path has.

``spawn_agent`` runs its child to completion INSIDE the parent's tool call, so a
10-turn child costs the parent all of that wall-clock time doing nothing.
``spawn_agent_background`` returns a job id immediately and the child runs on a
worker thread, in its OWN git worktree.

Several tests here assert that something did NOT happen (no confirmation, no
launch, no foreign hunk, no race). Every one of those is paired with a sibling
showing the SAME detector FIRING on a case where it DOES happen, so a detector
that is broken or observing nothing cannot pass green.
"""

from __future__ import annotations

import subprocess
import threading
import time
from unittest.mock import patch

import pytest

from localm.plugins.coder import child_limit
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.background import get_registry, reset_registry
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import TOOL_REGISTRY
from localm.plugins.coder.tools.agents import (
    tool_check_agent_job,
    tool_spawn_agent,
    tool_spawn_agent_background,
)
from localm.plugins.coder.tools.shell import tool_kill_shell_job


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


def _call(name: str, **args) -> ToolCall:
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          text=True, timeout=30)


@pytest.fixture
def repo(tmp_path):
    """A real git repo with one commit - background spawn requires one, because
    the child needs a worktree to be isolated in."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "T")
    (tmp_path / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


@pytest.fixture(autouse=True)
def _clean_registry():
    """Both the registry and the child budget are process-wide singletons."""
    reset_registry()
    child_limit._reset_for_tests()
    yield
    reset_registry()
    child_limit._reset_for_tests()


def _parent(cwd, **kw):
    kw.setdefault("auto_approve", True)
    return Agent(_StubBackend(), cwd=cwd, **kw)


def _wait_done(job, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if job.status()["state"] != "running":
            return job.status()
        time.sleep(0.02)
    raise AssertionError(f"job {job.id} never finished")


def _drain_all(timeout=20.0):
    """Wait for every agent job to finish, then return the registry statuses."""
    end = time.time() + timeout
    while time.time() < end:
        rows = get_registry().list_status(kind="agent")
        if rows and all(r["state"] != "running" for r in rows):
            return rows
        time.sleep(0.02)
    raise AssertionError("agent jobs never finished")


# --------------------------------------------------------------------------- #
#  1. Non-blocking                                                            #
# --------------------------------------------------------------------------- #

class TestNonBlocking:
    def test_background_dispatch_returns_before_the_child_finishes(self, repo):
        """ORDER, not a clock: the dispatch returns while the child is still
        held on ``release``, so the poll reads "still running". The same poll
        then reports the finished child once ``release`` is set, which proves
        the first read was a live signal and not a stale string."""
        started = threading.Event()
        release = threading.Event()

        def _slow_run_task(self, task):
            started.set()
            release.wait(timeout=10)
            return "child done"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _slow_run_task):
            res = tool_spawn_agent_background(repo, "work", name="bg",
                                              _parent_agent=parent)
            assert res.ok, res.output
            assert not release.is_set()
            assert started.wait(timeout=10), "child never started"
            job_id = res.output.split("as ")[1].split(",")[0]
            poll = tool_check_agent_job(repo, job_id)
            assert "still running" in poll.output, poll.output
            release.set()
            _drain_all()
        poll = tool_check_agent_job(repo, job_id)
        assert "still running" not in poll.output, poll.output
        assert "finished" in poll.output and "child done" in poll.output

    def test_start_result_says_the_child_stops_when_localm_exits(self, repo):
        parent = _parent(repo)
        with patch.object(Agent, "run_task", lambda self, task: "done"):
            res = tool_spawn_agent_background(repo, "work", name="bg",
                                              _parent_agent=parent)
            _drain_all()
        assert res.ok, res.output
        assert "stopped when localm exits" in res.output

    def test_a_parent_stop_reaches_a_foreground_child_but_not_a_background_one(self, repo):
        parent = _parent(repo)
        seen: dict = {}

        def _run_task(self, task):
            parent.request_stop()
            seen[self.name] = self.stop_pending
            return "child done"

        with patch.object(Agent, "run_task", _run_task):
            assert tool_spawn_agent(repo, "work", name="fg", _parent_agent=parent).ok
            parent._stop_requested = False
            res = tool_spawn_agent_background(repo, "work", name="bg", _parent_agent=parent)
            assert res.ok, res.output
            _drain_all()
        assert seen == {"fg": True, "bg": False}, seen

    def test_SIBLING_synchronous_spawn_does_NOT_return_early(self, repo):
        """The live detector for the ordering assertion above: the same child,
        on the synchronous path, MUST block the caller until it returns."""
        def _slow_run_task(self, task):
            time.sleep(0.6)
            return "child done"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _slow_run_task):
            t0 = time.time()
            res = tool_spawn_agent(repo, "work", name="sync",
                                   _parent_agent=parent)
            elapsed = time.time() - t0
        assert res.ok, res.output
        assert elapsed >= 0.6, (
            "synchronous spawn returned early - the timing detector cannot see "
            "blocking, so the non-blocking assertion above proves nothing")


# --------------------------------------------------------------------------- #
#  2. Parity with the synchronous path                                         #
# --------------------------------------------------------------------------- #

class TestParity:
    def test_polled_background_result_matches_the_synchronous_one(self, repo):
        def _run_task(self, task):
            return f"ANSWER for {task}"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _run_task):
            sync = tool_spawn_agent(repo, "the same task", name="s",
                                    _parent_agent=parent)
            bg = tool_spawn_agent_background(repo, "the same task", name="b",
                                             _parent_agent=parent)
            job_id = bg.output.split("as ")[1].split(",")[0]
            _drain_all()
            polled = tool_check_agent_job(repo, job_id)

        assert "ANSWER for the same task" in sync.output
        assert "ANSWER for the same task" in polled.output


# --------------------------------------------------------------------------- #
#  3. Concurrency cap                                                         #
# --------------------------------------------------------------------------- #

class TestCap:
    def test_third_concurrent_job_is_refused_and_names_the_holders(self, repo):
        release = threading.Event()

        def _blocking(self, task):
            release.wait(timeout=10)
            return "done"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _blocking):
            a = tool_spawn_agent_background(repo, "t", name="alpha",
                                            _parent_agent=parent)
            b = tool_spawn_agent_background(repo, "t", name="beta",
                                            _parent_agent=parent)
            assert a.ok and b.ok
            third = tool_spawn_agent_background(repo, "t", name="gamma",
                                                _parent_agent=parent)
            assert not third.ok
            assert "limit is full" in third.output
            assert "alpha" in third.output and "beta" in third.output
            release.set()
            _drain_all()

    def test_SIBLING_a_slot_frees_up_once_one_finishes(self, repo):
        """The live detector for the refusal: the same call must SUCCEED once a
        slot is genuinely free, or the cap test would pass on a tool that always
        refuses."""
        def _quick(self, task):
            return "done"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _quick):
            for name in ("one", "two"):
                assert tool_spawn_agent_background(
                    repo, "t", name=name, _parent_agent=parent).ok
            _drain_all()
            third = tool_spawn_agent_background(repo, "t", name="three",
                                                _parent_agent=parent)
            assert third.ok, third.output
            _drain_all()

    def test_a_refused_spawn_leaks_neither_a_slot_nor_a_worktree(self, repo):
        release = threading.Event()

        def _blocking(self, task):
            release.wait(timeout=10)
            return "done"

        parent = _parent(repo)
        wt_dir = repo / ".claude" / "worktrees"
        with patch.object(Agent, "run_task", _blocking):
            tool_spawn_agent_background(repo, "t", name="a", _parent_agent=parent)
            tool_spawn_agent_background(repo, "t", name="b", _parent_agent=parent)
            before = sorted(p.name for p in wt_dir.iterdir()) if wt_dir.is_dir() else []
            refused = tool_spawn_agent_background(repo, "t", name="c",
                                                  _parent_agent=parent)
            assert not refused.ok
            after = sorted(p.name for p in wt_dir.iterdir()) if wt_dir.is_dir() else []
            assert after == before, "a refused spawn created a worktree"
            assert child_limit.available() == 0
            release.set()
            _drain_all()
        # and the budget comes back
        assert child_limit.available() == 2


# --------------------------------------------------------------------------- #
#  4. Absorption never races the parent                                        #
# --------------------------------------------------------------------------- #

class TestAbsorptionOrdering:
    def test_worker_thread_never_touches_parent_state(self, repo):
        """The parent's _changed_files must be untouched while the job runs and
        until the parent itself drains at a turn boundary."""
        done = threading.Event()

        def _writing_child(self, task):
            # A real child write, into the child's OWN worktree.
            (self.cwd / "child_file.txt").write_text("from child\n", encoding="utf-8")
            self._changed_files["child_file.txt"] = {
                "original": None, "writes": 1, "last_tool": "write_file"}
            done.set()
            return "wrote it"

        parent = _parent(repo)
        parent._changed_files["parent_file.txt"] = {
            "original": None, "writes": 1, "last_tool": "write_file"}
        with patch.object(Agent, "run_task", _writing_child):
            res = tool_spawn_agent_background(repo, "t", name="w",
                                              _parent_agent=parent)
            assert res.ok
            assert done.wait(timeout=10)
            _drain_all()
            # The job has FINISHED but the parent has not had a turn yet.
            assert set(parent._changed_files) == {"parent_file.txt"}, (
                "the worker thread mutated the parent's change map")

            # Now the parent takes its turn boundary explicitly.
            notes = parent._drain_background_agents()
        assert notes, "the finished job produced no note for the model"
        # After absorbing, the child's file is not in the parent's map.
        assert set(parent._changed_files) == {"parent_file.txt"}

    def test_SIBLING_the_same_observer_DOES_see_a_worker_thread_mutation(self, repo):
        """Live detector. If the observer above cannot notice a worker thread
        writing to parent._changed_files, its 'no race' result is meaningless.
        Here a misbehaving child does exactly that, and the SAME assertion must
        fail."""
        done = threading.Event()

        def _misbehaving(self, task):
            # Absorb from the worker thread.
            self.parent._changed_files["snuck_in.txt"] = {
                "original": None, "writes": 1, "last_tool": "write_file"}
            done.set()
            return "done"

        parent = _parent(repo)
        parent._changed_files["parent_file.txt"] = {
            "original": None, "writes": 1, "last_tool": "write_file"}
        with patch.object(Agent, "run_task", _misbehaving):
            tool_spawn_agent_background(repo, "t", name="bad",
                                        _parent_agent=parent)
            assert done.wait(timeout=10)
            _drain_all()
        assert set(parent._changed_files) != {"parent_file.txt"}, (
            "the observer cannot detect a worker-thread mutation at all")


# --------------------------------------------------------------------------- #
#  5. Confirmation: refuse to launch                                          #
# --------------------------------------------------------------------------- #

class TestConfirmationGate:
    def test_terminal_only_session_refuses_to_launch(self, repo):
        """auto_approve=False with no confirm_handler is the default interactive
        REPL. A background child cannot prompt at that terminal while the user is
        still working, so the spawn is REFUSED - it never self-approves."""
        parent = _parent(repo, auto_approve=False)
        parent._interactive = True          # a terminal exists for the PARENT
        res = tool_spawn_agent_background(repo, "t", name="x",
                                          _parent_agent=parent)
        assert not res.ok
        assert "cannot prompt" in res.output
        assert get_registry().ids(kind="agent") == [], "it launched anyway"
        assert child_limit.available() == 2, "it took a slot before refusing"

    def test_SIBLING_a_permitted_posture_DOES_launch(self, repo):
        """Live detector for the refusal: the same probes must observe a real
        launch when a confirmation channel exists, or 'it did not launch' would
        pass even with the gate deleted."""
        def _quick(self, task):
            return "ok"

        parent = _parent(repo, auto_approve=False,
                         confirm_handler=lambda *a, **k: True)
        with patch.object(Agent, "run_task", _quick):
            res = tool_spawn_agent_background(repo, "t", name="ok",
                                              _parent_agent=parent)
            assert res.ok, res.output
            assert get_registry().ids(kind="agent") != []
            _drain_all()

    def test_the_background_child_never_inherits_the_terminal_prompt(self, repo):
        """A background child must not be handed _confirm_tool: that would prompt
        on a terminal the parent is concurrently using."""
        captured = {}

        def _capture(self, task):
            captured["handler"] = self.confirm_handler
            return "ok"

        parent = _parent(repo, auto_approve=True)
        parent._interactive = True
        parent._confirm_tool = lambda *a, **k: True
        with patch.object(Agent, "run_task", _capture):
            assert tool_spawn_agent_background(
                repo, "t", name="h", _parent_agent=parent).ok
            _drain_all()
        assert captured["handler"] is not parent._confirm_tool


# --------------------------------------------------------------------------- #
#  7. An isolated child never fabricates a diff in the parent                  #
# --------------------------------------------------------------------------- #

class TestNoFabricatedDiff:
    def test_child_work_never_enters_the_parents_session_diff(self, repo):
        """The child edits a file that ALSO exists in the parent's tree with
        DIFFERENT content. Merging the child's key would make session_diff()
        resolve it against the parent's cwd and fabricate a diff for a file the
        parent never touched."""
        (repo / "shared.txt").write_text("PARENT VERSION\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "shared")

        def _child_edits(self, task):
            (self.cwd / "shared.txt").write_text("CHILD VERSION\n", encoding="utf-8")
            self._changed_files["shared.txt"] = {
                "original": b"PARENT VERSION\n", "writes": 1,
                "last_tool": "write_file"}
            return "edited"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _child_edits):
            assert tool_spawn_agent_background(
                repo, "t", name="ed", _parent_agent=parent).ok
            _drain_all()
            parent._drain_background_agents()

        diff = parent.session_diff()
        assert "CHILD VERSION" not in diff, (
            "the parent's own diff contains the child's work - fabricated, since "
            "the parent's tree still holds PARENT VERSION")
        assert diff == "", f"parent changed nothing but reported a diff:\n{diff}"
        # and the parent's real file is untouched
        assert (repo / "shared.txt").read_text(encoding="utf-8") == "PARENT VERSION\n"

    def test_the_work_is_NOT_lost_it_is_pointed_at(self, repo):
        """The other face of the same defect: keeping the parent's diff clean must
        not mean the child's work silently vanishes. It is recorded as a pointer."""
        def _child_edits(self, task):
            (self.cwd / "newfile.txt").write_text("child work\n", encoding="utf-8")
            return "edited"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _child_edits):
            assert tool_spawn_agent_background(
                repo, "t", name="pt", _parent_agent=parent).ok
            _drain_all()
            parent._drain_background_agents()

        from localm.plugins.coder.delegated import footer_for
        sets = getattr(parent, "_delegated", [])
        assert sets, "the child's committed work left no pointer at all"
        assert sets[0].source == "background"
        assert sets[0].branch
        footer = footer_for(parent)
        assert "NOT in your working tree" in footer


# --------------------------------------------------------------------------- #
#  8. The reviewer / episode never receive foreign hunks                       #
# --------------------------------------------------------------------------- #

class TestReviewerBoundary:
    def test_session_diff_handed_to_the_reviewer_has_no_foreign_hunks(self, repo):
        def _child_edits(self, task):
            (self.cwd / "child_only.txt").write_text("child\n", encoding="utf-8")
            return "edited"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _child_edits):
            assert tool_spawn_agent_background(
                repo, "t", name="rv", _parent_agent=parent).ok
            _drain_all()
            parent._drain_background_agents()
        # This string is what loop.py hands to reviewer.review_feedback.
        assert "child_only.txt" not in parent.session_diff()

    def test_SIBLING_that_same_string_DOES_carry_the_parents_own_hunks(self, repo):
        """Live detector: a session_diff() that returns "" for everything would
        satisfy the assertion above for the wrong reason."""
        parent = _parent(repo)
        (repo / "seed.txt").write_text("changed by parent\n", encoding="utf-8")
        parent._record_changed_file("seed.txt", b"seed\n", "write_file")
        diff = parent.session_diff()
        assert "seed.txt" in diff and "changed by parent" in diff


# --------------------------------------------------------------------------- #
#  9. Scope inheritance on the BACKGROUND construction path                    #
# --------------------------------------------------------------------------- #

class TestScopeInheritance:
    def _capture_child(self, repo, **parent_kwargs):
        captured = {}

        def _capture(self, task):
            captured["child"] = self
            return "ok"

        parent = _parent(repo, **parent_kwargs)
        with patch.object(Agent, "run_task", _capture):
            res = tool_spawn_agent_background(repo, "t", name="sc",
                                              _parent_agent=parent)
            assert res.ok, res.output
            _drain_all()
        return captured["child"]

    def test_background_child_rejects_a_path_outside_the_parent_scope(self, repo):
        """BEHAVIOUR, not the kwarg. Asserting child.scope == parent.scope only
        proves a value was copied, not that enforcement runs on this path."""
        child = self._capture_child(repo, scope="src/**")
        res = child._execute_tool(
            _call("write_file", path="secrets.txt", content="x"), interactive=False)
        assert not res.ok
        assert "outside the active scope" in res.output
        assert not (child.cwd / "secrets.txt").exists()

    def test_SIBLING_a_path_inside_the_scope_still_works(self, repo):
        """The scope must CONFINE the child, not paralyse it - and this proves the
        write path used above can actually create a file."""
        child = self._capture_child(repo, scope="src/**")
        (child.cwd / "src").mkdir(parents=True, exist_ok=True)
        res = child._execute_tool(
            _call("write_file", path="src/new.py", content="x = 1\n"),
            interactive=False)
        assert res.ok, res.output
        assert (child.cwd / "src" / "new.py").exists()

    def test_background_child_runs_in_its_own_worktree_not_the_parents(self, repo):
        child = self._capture_child(repo)
        assert child.cwd != repo, "the background child shares the parent's cwd"
        assert "coder-child-" in str(child.cwd)

    def test_background_child_inherits_role_narrowing(self, repo):
        """The role narrowing must reach this construction path too: a
        background reviewer that came back full-capability is what roles exist
        to stop."""
        captured = {}

        def _capture(self, task):
            captured["child"] = self
            return "ok"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _capture):
            res = tool_spawn_agent_background(repo, "t", name="rl",
                                              role="reviewer",
                                              _parent_agent=parent)
            assert res.ok, res.output
            _drain_all()
        child = captured["child"]
        assert child.role == "reviewer"
        # the narrowing is applied, not merely recorded
        res = child._execute_tool(
            _call("write_file", path="x.txt", content="x"), interactive=False)
        assert not res.ok, "a reviewer role child could still write files"


# --------------------------------------------------------------------------- #
#  9b. The `files` pre-load is confined by the PARENT's scope                  #
# --------------------------------------------------------------------------- #

_AGENT_CLASS = "localm.plugins.coder.agent.Agent"
_SECRET = "the-out-of-scope-secret-4f9c"
_CONTEXT = "the-in-scope-context-7b2e"


def _commit_scope_fixture(repo):
    """One file outside ``src/**`` and one inside, both COMMITTED so a
    background child's worktree (created from HEAD) carries them too. The
    one-character file ``a`` is what a string iterated by character reads."""
    (repo / "src").mkdir(exist_ok=True)
    (repo / "secrets.txt").write_text(f"{_SECRET}\n", encoding="utf-8")
    (repo / "a").write_text(f"{_SECRET}\n", encoding="utf-8")
    (repo / "src" / "ctx.txt").write_text(f"{_CONTEXT}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "scope fixture")


class TestPreloadRespectsTheParentScope:
    """Both spawners read every ``files`` entry into the child's first message,
    BEFORE the child exists and outside the child's own scope enforcement. A
    scoped parent must therefore have those reads gated by ITS scope, through
    the dispatcher, exactly like a read_file call.

    Driven through ``_execute_tool`` (the dispatcher), never the bare tool
    function: the gate lives in the dispatcher, so a direct call would bypass
    the thing under test.
    """

    @pytest.mark.parametrize("tool", ["spawn_agent", "spawn_agent_background"])
    def test_a_scoped_parent_cannot_preload_a_file_outside_its_scope(
            self, repo, tool):
        _commit_scope_fixture(repo)
        parent = _parent(repo, scope="src/**")
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call(tool, task="summarise", files=["secrets.txt"]),
                interactive=False)
        # The world first: no child was built, so the out-of-scope content
        # reached nobody, and nothing was taken from the shared child budget.
        MockAgent.assert_not_called()
        assert _SECRET not in str(MockAgent.mock_calls)
        assert child_limit.holders() == []
        assert not res.ok
        assert "secrets.txt" in res.output
        assert "outside the active scope" in res.output
        assert _SECRET not in res.output

    @pytest.mark.parametrize("tool", ["spawn_agent", "spawn_agent_background"])
    def test_one_out_of_scope_entry_refuses_the_whole_preload(self, repo, tool):
        """A list mixing an in-scope and an out-of-scope path is refused as a
        whole, naming the offending entry; not even the in-scope file reaches
        a child."""
        _commit_scope_fixture(repo)
        parent = _parent(repo, scope="src/**")
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call(tool, task="summarise",
                      files=["src/ctx.txt", "secrets.txt"]),
                interactive=False)
        MockAgent.assert_not_called()
        assert _CONTEXT not in str(MockAgent.mock_calls)
        assert not res.ok
        assert "secrets.txt" in res.output
        assert "outside the active scope" in res.output

    @pytest.mark.parametrize("tool", ["spawn_agent", "spawn_agent_background"])
    @pytest.mark.parametrize("files", [{"secrets.txt": True}, "a"],
                             ids=["dict-by-key", "str-by-char"])
    def test_a_non_list_files_value_never_reaches_a_child(
            self, repo, tool, files):
        """The gate checks the ENTRIES of a list and sees nothing in any other
        container, so the reader must refuse every other container before a
        read: a dict would be read by its keys, a string by its characters."""
        _commit_scope_fixture(repo)
        parent = _parent(repo, scope="src/**")
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call(tool, task="summarise", files=files), interactive=False)
        MockAgent.assert_not_called()
        assert _SECRET not in str(MockAgent.mock_calls)
        assert child_limit.holders() == []
        assert not res.ok
        assert "must be a list" in res.output

    def test_a_non_list_files_value_is_refused_without_a_scope_too(self, repo):
        """The refusal is the reader's own argument check, not the scope gate,
        so it holds for an unscoped session as well."""
        _commit_scope_fixture(repo)
        parent = _parent(repo)
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call("spawn_agent", task="summarise",
                      files={"secrets.txt": True}),
                interactive=False)
        MockAgent.assert_not_called()
        assert not res.ok
        assert "must be a list" in res.output

    def test_SIBLING_an_in_scope_preload_reaches_the_synchronous_child(
            self, repo):
        """The gate must CONFINE the pre-load, not disable it: the same parent,
        the same dispatcher, an in-scope file, and the content lands in the
        child's task."""
        _commit_scope_fixture(repo)
        parent = _parent(repo, scope="src/**")
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call("spawn_agent", task="summarise", files=["src/ctx.txt"]),
                interactive=False)
        MockAgent.assert_called_once()
        task_sent = MockAgent.return_value.run_task.call_args[0][0]
        assert _CONTEXT in task_sent
        assert "Task:\nsummarise" in task_sent
        assert res.ok, res.output

    def test_SIBLING_an_in_scope_preload_reaches_the_background_child(
            self, repo):
        """Same property on the background path, with a REAL child so the
        worktree isolation the pre-load reads through is exercised too."""
        _commit_scope_fixture(repo)
        captured = {}

        def _capture(self, task):
            captured["task"] = task
            return "ok"

        parent = _parent(repo, scope="src/**")
        with patch.object(Agent, "run_task", _capture):
            res = parent._execute_tool(
                ToolCall(name="spawn_agent_background",
                         args={"task": "summarise", "name": "pl",
                               "files": ["src/ctx.txt"]},
                         raw="", start=0, end=0),
                interactive=False)
            assert res.ok, res.output
            _drain_all()
        assert _CONTEXT in captured["task"]
        assert "Task:\nsummarise" in captured["task"]

    def test_an_unscoped_parent_still_preloads_any_file_under_cwd(self, repo):
        """No scope, no gate: the pre-load keeps its cwd-only confinement."""
        _commit_scope_fixture(repo)
        parent = _parent(repo)
        with patch(_AGENT_CLASS) as MockAgent:
            MockAgent.return_value.run_task.return_value = "done"
            MockAgent.return_value.turns = 1
            res = parent._execute_tool(
                _call("spawn_agent", task="summarise", files=["secrets.txt"]),
                interactive=False)
        MockAgent.assert_called_once()
        assert _SECRET in MockAgent.return_value.run_task.call_args[0][0]
        assert res.ok, res.output


# --------------------------------------------------------------------------- #
#  verify_cmd on the isolated background construction path                    #
# --------------------------------------------------------------------------- #

class TestVerifyCmdOnBackgroundChild:
    """A background child's diff lands in a worktree the parent's own
    verify_cmd (if any) never sees - tools/agents.py:_isolated_verify_cmd."""

    def _capture_child(self, repo, **parent_kwargs):
        captured = {}

        def _capture(self, task):
            captured["child"] = self
            return "ok"

        parent = _parent(repo, **parent_kwargs)
        with patch.object(Agent, "run_task", _capture):
            res = tool_spawn_agent_background(repo, "t", name="vc",
                                              _parent_agent=parent)
            assert res.ok, res.output
            _drain_all()
        return captured["child"]

    def test_background_child_inherits_an_explicit_parent_verify_cmd(self, repo):
        """An explicit choice at the parent must not be silently replaced by a
        different auto-detected command for the child."""
        child = self._capture_child(repo, verify_cmd="pytest -x")
        assert child.verify_cmd == "pytest -x"

    def test_background_child_without_parent_verify_cmd_detects_its_own(self, repo):
        """The common case: a plain session never sets verify_cmd at all (see
        core.py's constructor comment), so the isolated child must still get a
        real oracle of its own, detected against ITS OWN worktree rather than
        left unverified like today."""
        (repo / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "add a pytest marker")

        child = self._capture_child(repo)   # verify_cmd defaults to None
        assert child.verify_cmd is not None
        assert "pytest" in " ".join(str(part) for part in child.verify_cmd)


# --------------------------------------------------------------------------- #
#  10. Disable-family: no bypass via the background variant                    #
# --------------------------------------------------------------------------- #

class TestDisableFamily:
    def test_disabling_spawn_agent_also_disables_the_background_variant(self, repo):
        """Otherwise a restricted session that disabled spawn_agent keeps the same
        capability minus the wait - an RCE escape by a tool added later."""
        parent = _parent(repo, disabled_tools=frozenset({"spawn_agent"}))
        assert "spawn_agent_background" in parent.disabled_tools
        assert "check_agent_job" in parent.disabled_tools
        res = parent._execute_tool(
            _call("spawn_agent_background", task="t"), interactive=False)
        assert not res.ok

    def test_it_is_also_not_ADVERTISED_to_the_model(self, repo):
        """The second boundary. A dispatch-only test passes while the prompt still
        tells the model the tool exists."""
        from localm.plugins.coder.prompts import build_system_prompt
        prompt = build_system_prompt(
            repo, "", disabled_tools=frozenset({"spawn_agent"}))
        assert "spawn_agent_background" not in prompt

    def test_SIBLING_with_nothing_disabled_both_probes_find_it(self, repo):
        """Live detector for both absences above."""
        from localm.plugins.coder.prompts import build_system_prompt
        parent = _parent(repo)
        assert "spawn_agent_background" not in parent.disabled_tools
        prompt = build_system_prompt(repo, "", disabled_tools=frozenset())
        assert "spawn_agent_background" in prompt, (
            "the prompt probe cannot see the tool even when enabled")

    def test_disabling_run_shell_does_NOT_disable_delegation(self, repo):
        """The two families are keyed independently - one merged family would
        weld unrelated capabilities together."""
        parent = _parent(repo, disabled_tools=frozenset({"run_shell"}))
        assert "run_shell_background" in parent.disabled_tools
        assert "spawn_agent" not in parent.disabled_tools
        assert "spawn_agent_background" not in parent.disabled_tools


# --------------------------------------------------------------------------- #
#  11. Drained completions are never silently dropped                          #
# --------------------------------------------------------------------------- #

class TestNoDroppedCompletions:
    def test_draining_every_turn_keeps_dropped_undrained_at_zero(self, repo):
        """More completions than keep_finished, drained at each turn boundary."""
        def _quick(self, task):
            return "ok"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _quick):
            for i in range(20):
                res = tool_spawn_agent_background(repo, "t", name=f"j{i}",
                                                  _parent_agent=parent)
                assert res.ok, res.output
                _drain_all()
                parent._drain_background_agents()      # the turn boundary
        assert get_registry().dropped_undrained == 0

    def test_SIBLING_never_draining_DOES_drop(self, repo):
        """Live detector: the counter must be shown to move, or 'it stayed 0'
        could just mean nothing ever increments it."""
        def _quick(self, task):
            return "ok"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _quick):
            for i in range(20):
                assert tool_spawn_agent_background(
                    repo, "t", name=f"k{i}", _parent_agent=parent).ok
                _drain_all()                            # finish, but never drain
        assert get_registry().dropped_undrained > 0


# --------------------------------------------------------------------------- #
#  12. destructive is the CONFIRMATION axis                                    #
# --------------------------------------------------------------------------- #

class TestDestructiveAsymmetry:
    def test_spawn_prompts_and_check_does_not(self, repo):
        """Driven through the real dispatch with a REJECTING recorder, so the gate
        is observed without anything actually starting. Asserting on
        ToolDef.destructive would only restate the declaration."""
        asked: list[str] = []

        def _recording_confirm(call, *a, **k):
            asked.append(call.name if hasattr(call, "name") else str(call))
            return False

        parent = _parent(repo, auto_approve=False,
                         confirm_handler=_recording_confirm)

        res = parent._execute_tool(
            _call("check_agent_job", job_id="job_nope"), interactive=False)
        assert asked == [], "a read-only poll asked for confirmation"
        assert "job_nope" in res.output

        res2 = parent._execute_tool(
            _call("spawn_agent_background", task="t"), interactive=False)
        assert asked == ["spawn_agent_background"]
        assert not res2.ok
        assert get_registry().ids(kind="agent") == [], "a rejected spawn started"


# --------------------------------------------------------------------------- #
#  Resume                                                                      #
# --------------------------------------------------------------------------- #

class TestResume:
    def test_delegated_pointers_survive_a_checkpoint_resume(self, repo):
        """The branches are durable; without this the POINTER to them is not, and
        a resumed session would show no footer at all - so the user would
        reasonably conclude real committed work had been lost."""
        def _child_edits(self, task):
            (self.cwd / "resumed.txt").write_text("work\n", encoding="utf-8")
            return "edited"

        parent = _parent(repo, mode=SessionMode.LOG)
        parent._messages = [{"role": "user", "content": "hi"}]
        with patch.object(Agent, "run_task", _child_edits):
            assert tool_spawn_agent_background(
                repo, "t", name="rs", _parent_agent=parent).ok
            _drain_all()
            parent._drain_background_agents()
        branch = parent._delegated[0].branch
        parent.save_checkpoint()

        fresh = _parent(repo, mode=SessionMode.LOG)
        data = fresh.load_checkpoint()
        assert data is not None
        fresh.resume_checkpoint(data)
        assert [c.branch for c in fresh._delegated] == [branch]

    def test_privacy_mode_persists_NO_delegated_pointers(self, repo):
        """Privacy mode promises nothing reaches disk, and the delegated pointers
        ride in the checkpoint - so they must inherit that promise rather than
        quietly writing a branch name out. This is also the live detector for the
        test above: it shows the same save/load path really can produce None."""
        def _child_edits(self, task):
            (self.cwd / "p.txt").write_text("x\n", encoding="utf-8")
            return "edited"

        parent = _parent(repo, mode=SessionMode.PRIVACY)
        parent._messages = [{"role": "user", "content": "hi"}]
        with patch.object(Agent, "run_task", _child_edits):
            assert tool_spawn_agent_background(
                repo, "t", name="pv", _parent_agent=parent).ok
            _drain_all()
            parent._drain_background_agents()
        assert parent._delegated, "nothing was delegated, so this proves nothing"
        parent.save_checkpoint()
        assert parent.load_checkpoint() is None

    def test_a_resumed_session_claims_no_running_jobs(self, repo):
        """An in-flight job cannot survive the process, and nothing pretends it
        does: there is no persisted job id that resolves to nothing."""
        parent = _parent(repo, mode=SessionMode.LOG)
        parent._messages = [{"role": "user", "content": "hi"}]
        parent.save_checkpoint()
        data = parent.load_checkpoint()
        assert data is not None
        assert "jobs" not in data
        reset_registry()
        assert get_registry().ids(kind="agent") == []


# --------------------------------------------------------------------------- #
#  Registry wiring                                                             #
# --------------------------------------------------------------------------- #

def test_agent_kind_has_its_own_cap_and_does_not_fall_back():
    """An unlisted kind silently gets _DEFAULT_CAP=4 - double the intended
    ceiling, with no error at all."""
    from localm.plugins.coder.background import _DEFAULT_CAP, JobRegistry
    assert JobRegistry().cap_for("agent") == 2
    assert _DEFAULT_CAP != 2, "this test would pass by accident if they matched"


def test_background_agent_tools_are_registered_with_a_scope_decision():
    """The agent tools are confined, never exempt: a child inherits the parent's
    scope, and the two spawners' ``files`` pre-load is gated by the parent's
    scope before the child exists. ``_INTENTIONALLY_UNSCOPED`` is for tools a
    path check cannot confine (the shell family), so none of the three belong
    there. check_agent_job takes no path and sits in neither set."""
    from localm.plugins.coder.agent.constants import (
        _INTENTIONALLY_UNSCOPED, _LIST_PATH_TOOLS, _SCOPED_TOOLS,
    )
    assert TOOL_REGISTRY["spawn_agent_background"].destructive is True
    assert TOOL_REGISTRY["check_agent_job"].destructive is False
    for name in ("spawn_agent", "spawn_agent_background", "check_agent_job"):
        assert name not in _INTENTIONALLY_UNSCOPED, name
    for name in ("spawn_agent", "spawn_agent_background"):
        assert name in _SCOPED_TOOLS, name
        assert _LIST_PATH_TOOLS[name] == "files"
        assert "files" in TOOL_REGISTRY[name].params
    assert "check_agent_job" not in _SCOPED_TOOLS


# --------------------------------------------------------------------------- #
#  A late write must not flip a TERMINAL job on the model's polling surface     #
# --------------------------------------------------------------------------- #

class TestLateWriteCannotFlipATerminalJob:
    """Killing a background sub-agent: the job stays running until the child
    has returned, then ends ``killed`` with the child's result kept, and the
    model's polling surface never reports a stopped child as finished."""

    def _hung_job(self, monkeypatch, release: threading.Event, *,
                  cooperative: bool = False):
        """A registered agent job whose child blocks until *release*; with
        *cooperative*, its ``cancel`` releases it."""
        from localm.plugins.coder import background as bg

        # Shorten the kill's grace period (3s by default).
        monkeypatch.setattr(bg, "_KILL_GRACE", 0.15)

        class _HungChild:
            turns = 3
            last_run_ok = True
            cancelled_with = None

            def run_task(self, task):
                assert release.wait(timeout=30), "driver never released the child"
                return "I finished long after you gave up on me"

        if cooperative:
            def cancel(self, reason="cancelled"):
                type(self).cancelled_with = reason
                release.set()
            _HungChild.cancel = cancel

        return get_registry().submit(
            lambda: bg.AgentJob(_HungChild(), "task", label="late"), kind="agent")

    def test_a_cooperative_child_is_stopped_and_its_result_kept(
            self, tmp_path, monkeypatch):
        release = threading.Event()
        job = self._hung_job(monkeypatch, release, cooperative=True)
        try:
            outcome = job.kill()
            assert outcome == "killed", outcome
            assert job.state == "killed"
            assert job._child.cancelled_with
            assert job.result is not None and "long after" in job.result["summary"]
            res = tool_kill_shell_job(tmp_path, job.id)
            assert res.ok, res.output
            res = tool_check_agent_job(tmp_path, job.id)
            assert "was stopped (kill_shell_job) after 3 turn(s)" in res.output, res.output
        finally:
            release.set()

    def test_a_child_finishing_after_the_kill_cannot_report_finished(
            self, tmp_path, monkeypatch):
        release = threading.Event()
        job = self._hung_job(monkeypatch, release)
        try:
            # The child does not return within the grace: the job says so and
            # stays running instead of claiming a failed kill.
            outcome = job.kill()
            assert outcome.startswith("stop requested"), outcome
            assert job.state == "running"
            assert job.error is None

            # NOW the child finishes and its worker publishes.
            release.set()
            _wait_done(job)
            assert job.state == "killed", job.state
            assert job.result is not None and "long after" in job.result["summary"]

            # The model's own polling surface must not read as a success.
            res = tool_check_agent_job(tmp_path, job.id)
            assert "finished in" not in res.output, (
                "check_agent_job reported a killed sub-agent as finished:\n"
                + res.output)
            assert "was stopped" in res.output, res.output
        finally:
            release.set()

    def test_a_child_that_finishes_normally_still_reports_finished(
            self, tmp_path, monkeypatch):
        """The control: the same machinery must still report a real success."""
        release = threading.Event()
        release.set()                       # never blocks
        job = self._hung_job(monkeypatch, release)
        _wait_done(job)

        res = tool_check_agent_job(tmp_path, job.id)
        assert "finished in 3 turn(s)" in res.output, res.output
        assert "FAILED" not in res.output


# --------------------------------------------------------------------------- #
#  Per-span untrusted ranges on a DELEGATED result (AUD-PROVDEFANG stage 2)     #
#                                                                              #
#  A sub-agent's freeform summary stays OUTSIDE the untrusted fence on purpose  #
#  (the parent must be able to act on a legitimate delegated result), so its    #
#  only structural protection is the character range that tells the backend to  #
#  tokenise it with special-token parsing off. These assert the range reaches   #
#  the value a backend actually receives, on all three delivery paths.          #
# --------------------------------------------------------------------------- #

_EXOTIC = "<<ASSISTANT>>"          # outside neutralise()'s families, on purpose


def test_the_exotic_marker_is_still_not_covered_by_neutralise():
    """If this fails the PoC below stopped being a bypass and must be replaced."""
    from localm.textguard import neutralise
    assert neutralise(_EXOTIC) == _EXOTIC


def _agent_job_payload(summary: str) -> dict:
    """The payload AgentJob hands the parent for a finished child."""
    from localm.plugins.coder.background import AgentJob
    job = AgentJob.__new__(AgentJob)
    return AgentJob._result_for(job, {"summary": summary, "turns": 2})


def test_a_child_summary_is_range_marked_where_it_enters_the_parent():
    from localm.textguard import untrusted_spans_of
    payload = _agent_job_payload("CHILD " + _EXOTIC)
    spans = untrusted_spans_of(payload["summary"])
    assert spans, "the child's summary reached the parent with no range"
    assert str(payload["summary"])[spans[0][0]:spans[0][1]] == "CHILD " + _EXOTIC


def test_polling_a_finished_child_keeps_the_range_on_the_tool_result():
    """tool_check_agent_job is the EXPLICIT delivery path."""
    from localm.textguard import untrusted_spans_of

    class _Job:
        kind = "agent"
        def status(self):
            return {"state": "done", "label": "worker",
                    "result": {**_agent_job_payload("CHILD " + _EXOTIC), "ok": True},
                    "warnings": []}
        def elapsed(self):
            return 1.0

    class _Reg:
        def get(self, job_id):
            return _Job()
        def ids(self, kind=None):
            return ["job_1"]

    with patch("localm.plugins.coder.background.get_registry", return_value=_Reg()):
        res = tool_check_agent_job(None, "job_1")

    spans = untrusted_spans_of(res.output)
    assert spans, "check_agent_job dropped the child's range"
    covered = "".join(str(res.output)[a:b] for a, b in spans)
    assert _EXOTIC in covered
    # The label is a model-chosen, unvalidated tool argument (registry.py has no
    # pattern on it and AgentJob stores it raw), so it is marked untrusted too.
    # Only localm's own framing around it stays trusted.
    assert "worker" in covered
    assert "sub-agent '" not in covered


def test_the_trusted_tool_frame_carries_a_polled_child_range_to_the_model():
    """build_result_block's TRUSTED branch is the hop into the model's context."""
    from localm.plugins.coder.provenance import build_result_block
    from localm.plugins.coder.tools.base import ToolResult
    from localm.textguard import compose, untrusted_span, untrusted_spans_of

    out = compose("sub-agent said:\n\n", untrusted_span("CHILD " + _EXOTIC))
    block = build_result_block("check_agent_job", ToolResult(True, out),
                               untrusted=False)
    covered = "".join(str(block)[a:b] for a, b in untrusted_spans_of(block))
    assert _EXOTIC in covered
    assert "<tool_result" not in covered


def test_the_automatic_fold_in_keeps_the_range_on_the_parent_message():
    """_drain_background_agents -> loop's _add_user is the AUTOMATIC path, which
    never goes through a tool at all. A plain f-string at either hop drops it."""
    from localm.textguard import untrusted_spans_of
    from localm.plugins.coder.agent.persistence import _PersistenceMixin

    payload = {**_agent_job_payload("CHILD " + _EXOTIC), "ok": True}

    class _Reg:
        def drain_finished(self, kind=None, owner=None, select=None):
            return [{"id": "job_1", "label": "worker" + _EXOTIC, "result": payload,
                     "state": "done"}]
        def take_dropped_undrained(self, kind, owner=None):
            return 0
        def get(self, job_id):
            return None

    agent = _PersistenceMixin.__new__(_PersistenceMixin)
    agent._error_trace = []
    with patch("localm.plugins.coder.background.get_registry", return_value=_Reg()):
        notes = _PersistenceMixin._drain_background_agents(agent)

    assert notes, "the drain produced no note"
    covered = "".join(str(notes[0])[a:b] for a, b in untrusted_spans_of(notes[0]))
    assert _EXOTIC in covered, "the drain note dropped the child's range"
    assert "Background sub-agent" not in covered     # localm's own framing
    # The model-chosen label is marked too, not left in the trusted framing.
    assert covered.count(_EXOTIC) == 2, (
        "the drain note left the model-chosen label outside every range")


def test_the_loop_fold_in_puts_the_range_on_the_message_it_actually_sends():
    """loop.py's own hop, driven through a REAL agent turn.

    The sibling test above asserts on what _drain_background_agents RETURNS.
    That leaves loop.py's own `self._add_user(compose(...))` covered by nothing:
    reverting it to an f-string leaves the whole file green, because no test in
    the tree reaches _loop(). This drives the real turn and reads _messages.
    """
    from pathlib import Path
    from unittest.mock import MagicMock, patch as _patch
    from localm.textguard import compose, untrusted_span, untrusted_spans_of
    import tempfile

    note = compose("Background sub-agent 'w' finished.\n\n",
                   untrusted_span("CHILD " + _EXOTIC))

    with tempfile.TemporaryDirectory() as td:
        from localm.plugins.coder.agent import Agent
        backend = MagicMock()
        backend.model_id = "test-model"
        backend.native_tools = False
        with _patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
             _patch("localm.plugins.coder.agent.make_audit_log"), \
             _patch("localm.plugins.coder.agent.load_memory", return_value=""):
            MockPM.build.return_value.file_count.return_value = 0
            agent = Agent(backend=backend, cwd=Path(td))

        drained = [[note], []]
        with _patch.object(agent, "_call_llm", return_value="Done."), \
             _patch.object(agent, "_drain_background_agents",
                           side_effect=lambda: drained.pop(0) if drained else []):
            agent.run_task("do the thing")

    folded = [m for m in agent._messages
              if m["role"] == "user"
              and str(m["content"]).startswith("[background sub-agent result]")]
    assert folded, "the loop never folded the background note into a message"
    spans = untrusted_spans_of(folded[0]["content"])
    assert spans, "the loop's fold-in hop dropped the range"
    covered = "".join(str(folded[0]["content"])[a:b] for a, b in spans)
    assert _EXOTIC in covered
    assert "[background sub-agent result]" not in covered


def test_the_synchronous_spawn_also_range_marks_the_child_reply(repo):
    """spawn_agent's own result, the third delivery path."""
    from localm.textguard import untrusted_spans_of

    def _run_task(self, task):
        return "CHILD " + _EXOTIC

    parent = _parent(repo)
    with patch.object(Agent, "run_task", _run_task):
        res = tool_spawn_agent(repo, "work", name="sync2", _parent_agent=parent)

    assert res.ok, res.output
    spans = untrusted_spans_of(res.output)
    assert spans, "the synchronous spawn dropped the child's range"
    assert str(res.output)[spans[0][0]:spans[0][1]] == "CHILD " + _EXOTIC


# --------------------------------------------------------------------------- #
#  A child's branch is deleted when it carries no work                         #
# --------------------------------------------------------------------------- #

def _coder_branches(repo):
    out = _git(repo, "branch", "--list", "coder/*").stdout
    return [ln.strip(" *+") for ln in out.splitlines() if ln.strip()]


def _job_id(res) -> str:
    return res.output.split("as ")[1].split(",")[0]


class TestChildBranchCleanup:
    def test_a_child_with_no_work_leaves_no_branch(self, repo):
        def _no_work(self, task):
            return "nothing to do"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _no_work):
            res = tool_spawn_agent_background(repo, "t", name="idle",
                                              _parent_agent=parent)
            assert res.ok
            _drain_all()
            polled = tool_check_agent_job(repo, _job_id(res))
            parent._drain_background_agents()
        assert _coder_branches(repo) == [], "an empty child branch was left behind"
        assert "had no commits and was deleted" in polled.output, polled.output
        assert not getattr(parent, "_delegated", []), "a pointer to a deleted branch"

    def test_a_stopped_child_with_no_work_leaves_no_branch(self, repo):
        """The reported case: a child stopped before it wrote anything."""
        def _cancelled(self, task):
            self.cancel("stopped")
            return "[stopped]"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _cancelled):
            assert tool_spawn_agent_background(
                repo, "t", name="stopped", _parent_agent=parent).ok
            _drain_all()
        assert _coder_branches(repo) == []

    def test_a_child_with_work_keeps_its_branch_and_says_so(self, repo):
        def _child_edits(self, task):
            (self.cwd / "kept.txt").write_text("work\n", encoding="utf-8")
            return "edited"

        parent = _parent(repo)
        with patch.object(Agent, "run_task", _child_edits):
            res = tool_spawn_agent_background(repo, "t", name="busy",
                                              _parent_agent=parent)
            _drain_all()
            polled = tool_check_agent_job(repo, _job_id(res))
        branches = _coder_branches(repo)
        assert len(branches) == 1 and branches[0].startswith("coder/busy-"), branches
        assert "which was kept" in polled.output, polled.output
        assert branches[0] in polled.output

    def test_a_branch_that_moved_is_not_deleted(self, repo):
        """The ref is removed only while it still points at the base."""
        from localm.plugins.coder.tools.agents import _drop_empty_child_branch
        base = _git(repo, "rev-parse", "HEAD").stdout.strip()
        _git(repo, "branch", "coder/x-1", base)
        _git(repo, "switch", "-q", "coder/x-1")
        (repo / "m.txt").write_text("m", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "moved")
        _git(repo, "switch", "-q", "-")
        out: dict = {"branch": "coder/x-1"}
        _drop_empty_child_branch(repo, "coder/x-1", base, out)
        assert out.get("branch_kept") is True
        assert out["branch"] == "coder/x-1"
        assert "coder/x-1" in _coder_branches(repo)


class TestUnregisteredModel:
    def test_a_background_child_whose_model_is_not_registered_runs_on_the_parents(
            self, repo):
        from localm.plugins.coder.backends.http import CoderServerError, HTTPBackend

        def _run_task(self, task):
            if self.backend.model_id == "no-such-model":
                raise CoderServerError(
                    "HTTP 404 error: Model 'no-such-model' is not registered.",
                    status=404)
            return f"ANSWER on {self.backend.model_id}"

        parent = Agent(HTTPBackend("http://127.0.0.1:9123/v1", "parent-model",
                                   api_key="k", localm_server=True),
                       cwd=repo, auto_approve=True)
        with patch.object(Agent, "run_task", _run_task):
            bg = tool_spawn_agent_background(repo, "work", name="b",
                                             model="no-such-model",
                                             _parent_agent=parent)
            assert bg.ok, bg.output
            job_id = bg.output.split("as ")[1].split(",")[0]
            _drain_all()
            polled = tool_check_agent_job(repo, job_id)
        parent.close()
        assert polled.ok, polled.output
        assert "requested model 'no-such-model' unavailable" in polled.output
        assert "ran on the parent's model instead" in polled.output
        assert "ANSWER on parent-model" in polled.output
