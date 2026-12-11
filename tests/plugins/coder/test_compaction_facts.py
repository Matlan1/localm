# SPDX-License-Identifier: AGPL-3.0-or-later
"""A compaction summary keeps facts over claims: tool results are read at least
as long as the model's own text, a done-claim is marked and checked against the
harness's records, the changed files come only from the harness, and the summary
is asked for at temperature 0."""

from __future__ import annotations

from localm.plugins.coder.agent.context import (
    _EXCERPT_TEXT_CHARS, _EXCERPT_TOOL_RESULT_CHARS, _excerpt)
from localm.plugins.coder.compaction_claims import CLAIM_NOTE, mark_claims
from tests.plugins.coder.test_compaction_working_state import (  # noqa: F401
    _Backend, _agent, _block, _history, _summary_body, _write, home, proj)


def test_a_tool_result_is_read_at_least_as_long_as_the_models_text():
    assert _EXCERPT_TOOL_RESULT_CHARS >= _EXCERPT_TEXT_CHARS
    result = "A" * 100 + "B" * 5000 + "FAILED: 5 failed, 7 passed"
    shown = _excerpt(result, _EXCERPT_TOOL_RESULT_CHARS, keep_end=True)
    assert len(shown) <= _EXCERPT_TOOL_RESULT_CHARS + 20
    assert shown.endswith("FAILED: 5 failed, 7 passed")
    assert shown.startswith("A" * 100)
    assert _excerpt("x" * 5000, 1200, keep_end=False) == "x" * 1200


def test_the_s1_false_claims_are_marked_or_contradicted():
    summary = (
        "- Added a safeguard file in .localcoder\n"
        "- The first commit works\n"
        "- Error handling implemented in `git.py`\n"
        "- Updated tests/plugins/coder/test_x.py to cover it\n"
        "- All tests pass\n"
        "- The parser reads the `path` field\n")
    marked = mark_claims(summary, ["localm/plugins/coder/tools/git.py"], "failed").split("\n")
    assert marked[0].endswith("[claim]")
    assert marked[1].endswith("[claim]")
    assert marked[2].endswith("[claim]")
    assert marked[3].endswith("[not confirmed: no change to tests/plugins/coder/test_x.py is recorded]")
    assert marked[4].endswith("[not confirmed: the last test run was failed]")
    assert marked[5] == "- The parser reads the `path` field"


def test_a_claim_that_tests_pass_stands_when_the_last_run_passed():
    assert mark_claims("- All tests pass", [], "passed").endswith("[claim]")
    assert "never read" in mark_claims("- All tests pass", [], None)


def test_the_summary_carries_the_claim_note_marks_and_no_changed_files_of_the_models(proj, home):  # noqa: F811
    (proj / "app.py").write_text("a = 1\n", encoding="utf-8")
    reply = ('{"summary": "- Updated other.py to fix it\\n- The tests pass", '
             '"changed_files": ["other.py", "ghost.py"], "open_tasks": []}')
    agent = _agent(proj, _Backend(summary=reply, grammar=True))
    _write(agent, "app.py", "a = 2\n")
    _history(agent)
    assert agent._compact_history() is True
    body = _summary_body(agent)
    assert CLAIM_NOTE in body
    assert "Updated other.py to fix it [not confirmed: no change to other.py is recorded]" in body
    assert "The tests pass [not confirmed: the last test run was never read]" in body
    assert "ghost.py" not in body
    assert "Changed files this session (1):" in _block(agent)
    assert "- app.py" in _block(agent)


def test_the_summary_and_the_flush_are_asked_for_at_temperature_zero(proj, home):  # noqa: F811
    backend = _Backend(summary="- fact")
    agent = _agent(proj, backend)
    _history(agent)
    assert agent._compact_history() is True
    assert backend.calls, "the model was never asked"
    assert all(kw.get("temperature") == 0.0 for _prompt, kw in backend.calls)


def test_the_structured_summary_asks_for_no_changed_files_list(proj, home):  # noqa: F811
    backend = _Backend(summary='{"summary": "- fact", "open_tasks": []}', grammar=True)
    agent = _agent(proj, backend)
    _history(agent)
    agent._compact_history()
    [(prompt, kw)] = backend.summary_calls()
    assert "changed_files" not in prompt
    assert "changed_files" not in kw["grammar"]
