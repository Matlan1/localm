# SPDX-License-Identifier: AGPL-3.0-or-later
"""The record of what was sent to and received from Anthropic or OpenAI."""
from __future__ import annotations

import copy
import json

import pytest

from localm.plugins.coder.backends import anthropic_api, openai_responses
from localm.plugins.coder.backends.record import ProviderRecord

READ = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
GREP = {"type": "function", "function": {
    "name": "grep", "description": "Search.",
    "parameters": {"type": "object", "properties": {}}}}

THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def sync(record, history, tools=(READ,), offered=("read_file",), system="SYS"):
    record.sync(system, history, list(tools), set(offered))


def claude_reply(record, *calls, text=""):
    blocks = [THINKING]
    if text:
        blocks.append({"type": "text", "text": text})
    for call_id, name, args in calls:
        blocks.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
    record.add_reply(blocks, text=text,
                     calls=[(i, n, a) for i, n, a in calls])
    return blocks


def test_a_first_task_is_one_user_message_and_the_tools_as_declared():
    record = ProviderRecord(anthropic_api.API)
    sync(record, [user("fix it")], tools=(READ, GREP))
    assert record.system == "SYS"
    assert record.items == [{"role": "user", "content": "fix it"}]
    assert [t["name"] for t in record.tools] == ["read_file", "grep"]
    assert record.tools[0].get("defer_loading") is not True
    assert record.tools[1]["defer_loading"] is True


def test_the_reply_is_kept_as_received_and_each_call_is_answered_by_its_id():
    record = ProviderRecord(anthropic_api.API)
    history = [user("fix it")]
    sync(record, history)
    blocks = claude_reply(record, ("t1", "read_file", {"path": "a"}),
                          ("t2", "read_file", {"path": "b"}))
    history += [assistant("<tool_call>...</tool_call>"), user("RESULTS")]
    record.answer("RESULTS", [("read_file", {"path": "b"}, "block b"),
                              ("read_file", {"path": "a"}, "block a")], extra="a note")
    sync(record, history)
    assert record.items[1] == {"role": "assistant", "content": blocks}
    assert record.items[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "block a"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "block b"},
        {"type": "text", "text": "a note"}]}
    assert len(record.items) == 3


def test_a_repeated_and_an_unrun_call_are_answered_too():
    record = ProviderRecord(anthropic_api.API)
    history = [user("fix it")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"path": "a"}),
                 ("t2", "read_file", {"path": "a"}),
                 ("t3", "grep", {}))
    history += [assistant("x"), user("RESULTS")]
    record.answer("RESULTS", [("read_file", {"path": "a"}, "block a")])
    sync(record, history)
    answers = {b["tool_use_id"]: b["content"] for b in record.items[2]["content"]}
    assert answers["t1"] == "block a"
    assert "t1" in answers["t2"]
    assert "not run" in answers["t3"]


def test_an_interrupted_tool_batch_keeps_what_finished():
    record = ProviderRecord(anthropic_api.API)
    history = [user("fix it")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"path": "a"}),
                 ("t2", "read_file", {"path": "b"}))
    record.begin()
    record.finished("read_file", {"path": "a"}, "block a")
    history += [assistant("x"), user("next task")]
    sync(record, history)
    results, said = record.items[2]["content"][:2], record.items[2]["content"][2]
    assert results[0]["content"] == "block a"
    assert "interrupted" in results[1]["content"]
    assert said == {"type": "text", "text": "next task"}


def test_appended_messages_are_appended_and_nothing_earlier_changes():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    history.append(assistant("done"))
    sync(record, history + [user("two")])
    before = copy.deepcopy(record.items)
    sync(record, history + [user("two"), user("steer")])
    assert record.items[:len(before)] == before
    assert record.items[-1] == {"role": "user", "content": "steer"}


def test_a_popped_message_cuts_the_record_from_the_end():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    history.append(assistant("done"))
    sync(record, history + [user("[run ending] summarise")])
    claude_reply(record, text="")
    sync(record, history)
    assert record.items == [{"role": "user", "content": "one"},
                            {"role": "assistant",
                             "content": [THINKING, {"type": "text", "text": "done"}]}]


def test_a_rewritten_history_starts_the_record_again_from_one_user_message():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    history.append(assistant("done"))
    sync(record, history)
    assert not record.restarted
    sync(record, [user("[Session summary]\nshort"), assistant("Understood."), user("two")])
    assert record.restarted
    assert len(record.items) == 1
    sent = record.items[0]["content"]
    assert record.items[0]["role"] == "user"
    assert "short" in sent and "two" in sent
    assert not any(b.get("type") == "thinking" for i in record.items
                   for b in i["content"] if isinstance(i["content"], list))


def test_an_emptied_history_empties_the_record():
    record = ProviderRecord(anthropic_api.API)
    sync(record, [user("one")])
    sync(record, [])
    assert record.items == []
    sync(record, [user("fresh")])
    assert record.items == [{"role": "user", "content": "fresh"}]


def test_invalidating_starts_again_with_the_new_system_text():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one"), assistant("done")]
    sync(record, history[:1])
    sync(record, history, system="OTHER")
    assert record.system == "SYS"
    record.invalidate()
    sync(record, history + [user("two")], system="OTHER")
    assert record.system == "OTHER"
    assert record.restarted and len(record.items) == 1


def test_a_stopped_reply_is_told_as_a_note_not_as_a_reply():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    record.request_started()
    history += [assistant("half an ans"), user("two")]
    sync(record, history)
    assert [i["role"] for i in record.items] == ["user", "user", "user"]
    assert "half an ans" in record.items[1]["content"]
    assert "stopped" in record.items[1]["content"]


def test_a_notice_put_before_the_reply_is_sent_as_user_text():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="all good")
    history += [assistant("[unverified] tests were not run\n\nall good"), user("two")]
    sync(record, history)
    assert record.items[1]["content"][-1] == {"type": "text", "text": "all good"}
    assert "tests were not run" in json.dumps(record.items[2:])


def test_a_tool_search_turns_up_is_added_after_the_results():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history, tools=(READ, GREP))
    declared = copy.deepcopy(record.tools)
    claude_reply(record, ("t1", "read_file", {}))
    history += [assistant("x"), user("R")]
    record.answer("R", [("read_file", {}, "block")])
    sync(record, history, tools=(READ, GREP), offered=("read_file", "grep"))
    assert record.tools == declared
    assert record.items[-1] == {"role": "system", "content": [
        {"type": "tool_addition",
         "tool": {"type": "tool_reference", "name": "grep"}}]}


def test_a_tool_that_starts_later_is_defined_and_a_disabled_one_removed():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    history += [assistant("done"), user("two")]
    sync(record, history, tools=(READ, GREP), offered=("grep",))
    blocks = record.items[-1]["content"]
    assert [b["type"] for b in blocks] == ["tool_addition", "tool_removal"]
    assert blocks[0]["tool"]["type"] == "tool_definition"
    assert blocks[0]["tool"]["definition"]["name"] == "grep"
    assert blocks[1]["tool"] == {"type": "tool_reference", "name": "read_file"}


def test_a_change_nothing_answered_moves_behind_the_newer_message():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    history += [assistant("done"), user("two")]
    sync(record, history, tools=(READ, GREP), offered=("read_file", "grep"))
    assert record.items[-1]["role"] == "system"
    sync(record, history + [user("three")], tools=(READ, GREP),
         offered=("read_file", "grep"))
    assert [i["role"] for i in record.items[-3:]] == ["user", "user", "system"]


def test_an_instruction_added_later_is_a_system_message():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, text="done")
    record.instruct("Use tabs.")
    sync(record, history + [assistant("done"), user("two")])
    assert record.items[-1] == {"role": "system", "content": [
        {"type": "text", "text": "Use tabs."}]}


def test_openai_replays_its_output_items_and_answers_by_call_id():
    record = ProviderRecord(openai_responses.API)
    history = [user("one")]
    sync(record, history, tools=(READ, GREP))
    assert [t["name"] for t in record.tools] == ["read_file", "grep"]
    output = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "e", "summary": []},
              {"type": "function_call", "id": "fc_1", "call_id": "c1",
               "name": "read_file", "arguments": "{}"}]
    record.add_reply(output, text="", calls=[("c1", "read_file", {})])
    history += [assistant("x"), user("R")]
    record.answer("R", [("read_file", {}, "block")], extra="note")
    sync(record, history, tools=(READ, GREP), offered=("read_file", "grep"))
    assert record.items[1:] == [
        *output,
        {"type": "function_call_output", "call_id": "c1", "output": "block"},
        {"role": "user", "content": "note"}]


def test_openai_late_and_disabled_tools_leave_the_declared_list_alone():
    record = ProviderRecord(openai_responses.API)
    history = [user("one")]
    sync(record, history)
    declared = copy.deepcopy(record.tools)
    record.add_reply([{"type": "message", "role": "assistant", "content": []}],
                     text="done", calls=[])
    history += [assistant("done"), user("two")]
    sync(record, history, tools=(GREP,), offered=("grep",))
    assert record.tools == declared
    assert record.items[-1]["type"] == "additional_tools"
    assert record.items[-1]["role"] == "developer"
    assert record.items[-1]["tools"][0]["name"] == "grep"
    assert record.offered == {"grep"}


def test_a_saved_record_is_sent_again_byte_for_byte():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"path": "a"}))
    record.finished("read_file", {"path": "a"}, "block a")
    saved = json.loads(json.dumps(record.to_dict()))
    loaded = ProviderRecord.from_dict(saved, anthropic_api.API)
    assert loaded.items == record.items
    assert loaded.tools == record.tools and loaded.system == record.system
    history += [assistant("x"), user("on we go")]
    sync(loaded, history, system="CHANGED")
    assert loaded.items[:2] == record.items[:2]
    assert loaded.system == "SYS" and not loaded.restarted
    assert loaded.items[2]["content"][0]["content"] == "block a"


@pytest.mark.parametrize("saved", [
    None, "x", {}, {"api": "openai"},
    {"api": "anthropic", "items": "no"},
    {"api": "anthropic", "system": 1, "tools": [], "items": [], "mirror": []},
    {"api": "anthropic", "system": "", "tools": [], "items": [], "mirror": [[1]]},
])
def test_a_record_that_cannot_be_read_is_not_used(saved):
    assert ProviderRecord.from_dict(saved, anthropic_api.API) is None


def test_the_saved_record_holds_no_copy_of_the_history_texts():
    record = ProviderRecord(anthropic_api.API)
    sync(record, [user("one")])
    sync(record, [user("one"), assistant("the-assistant-words")])
    mirrored = json.dumps(record.to_dict()["mirror"])
    assert "the-assistant-words" not in mirrored and "one" not in mirrored


def _answers(record) -> dict:
    return {b["tool_use_id"]: b["content"] for i in record.items
            if isinstance(i["content"], list) for b in i["content"]
            if b.get("type") == "tool_result"}


def test_calls_that_never_started_are_not_called_interrupted():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"path": "a"}))
    sync(record, history + [assistant("x"), user("next")])
    assert _answers(record)["t1"] == "[not run]"


def test_a_call_run_under_other_argument_names_keeps_its_result():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"file_path": "a"}))
    history += [assistant("x"), user("R")]
    record.answer("R", [("read_file", {"path": "a"}, "block a")])
    sync(record, history)
    assert _answers(record) == {"t1": "block a"}


def test_a_call_whose_arguments_were_cut_is_answered_so():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    record.add_reply([THINKING, {"type": "tool_use", "id": "t1", "name": "read_file",
                                 "input": {}}], text="", calls=[("t1", "read_file", {})],
                     cut={"t1"})
    sync(record, history + [assistant("x"), user("next")])
    assert "cut off" in _answers(record)["t1"]


def test_what_is_not_sent_yet_survives_a_save():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"path": "a"}))
    history += [assistant("x"), user("R")]
    record.answer("R", [("read_file", {"path": "a"}, "block a")], extra="a note")
    loaded = ProviderRecord.from_dict(json.loads(json.dumps(record.to_dict())),
                                      anthropic_api.API)
    sync(loaded, history)
    assert loaded.items[-1]["content"][1] == {"type": "text", "text": "a note"}
    loaded.invalidate()
    again = ProviderRecord.from_dict(json.loads(json.dumps(loaded.to_dict())),
                                     anthropic_api.API)
    sync(again, history, system="NEW")
    assert again.system == "NEW" and again.restarted


def test_a_discarded_reply_stays_out_after_a_save():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    record.discard_reply()
    loaded = ProviderRecord.from_dict(json.loads(json.dumps(record.to_dict())),
                                      anthropic_api.API)
    sync(loaded, history + [assistant("refused text"), user("two")])
    assert "refused text" not in json.dumps(loaded.items)


def test_a_new_record_with_several_user_messages_is_not_a_restart():
    record = ProviderRecord(anthropic_api.API)
    sync(record, [user("note"), user("task")])
    assert not record.restarted
    assert record.items == [{"role": "user", "content": "note"},
                            {"role": "user", "content": "task"}]


def test_results_that_finished_out_of_order_are_not_swapped():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"file_path": "a"}),
                 ("t2", "read_file", {"file_path": "b"}))
    record.begin()
    record.finished("read_file", {"path": "b"}, "block b")
    record.finished("read_file", {"path": "a"}, "block a")
    sync(record, history + [assistant("x"), user("next")])
    assert _answers(record)["t1"] != "block b" and _answers(record)["t2"] != "block a"


def test_the_one_renamed_call_that_finished_keeps_its_result():
    record = ProviderRecord(anthropic_api.API)
    history = [user("one")]
    sync(record, history)
    claude_reply(record, ("t1", "read_file", {"file_path": "a"}))
    record.begin()
    record.finished("read_file", {"path": "a"}, "block a")
    sync(record, history + [assistant("x"), user("next")])
    assert _answers(record) == {"t1": "block a"}
