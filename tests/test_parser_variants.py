# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for tolerant tool-call parsing (mangled finetune dialects).

The "logged" cases are verbatim model outputs from a real session where
zero tool calls parsed - the finetune wraps valid JSON in broken markers.
"""

import pytest

from localm.plugins.coder.parser import (
    looks_like_tool_attempt, parse_tool_calls, split_response, strip_orphan_closers,
)


class TestCanonicalStillWorks:
    def test_xml_wrapper(self):
        text = '<tool_call>\n{"name": "read_file", "args": {"path": "a.py"}}\n</tool_call>'
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0].name == "read_file"
        assert calls[0].args == {"path": "a.py"}

    def test_fenced_block(self):
        text = '```tool_call\n{"name": "tree", "args": {}}\n```'
        assert parse_tool_calls(text)[0].name == "tree"


class TestMangledVariants:
    def test_logged_run_shell_call(self):
        # The <|tool_call>call:tool_call ... <tool_call|> dialect.
        text = ('<|channel>thought\n<channel|><|tool_call>call:tool_call\n'
                '{"name": "run_shell", "args": {"command": "npm init -y"}}\n'
                '<tool_call|>')
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0].name == "run_shell"
        assert calls[0].args == {"command": "npm init -y"}

    @pytest.mark.parametrize(
        "json_body, expected_name, expected_args",
        [
            ('{"name": "read_file", "args": {"path": "package.json"}}',
             "read_file", {"path": "package.json"}),
            ('{"name": "git_status", "args": {}}',
             "git_status", {}),
        ],
    )
    def test_logged_calls(self, json_body, expected_name, expected_args):
        text = f'<|tool_call>call:tool_call\n{json_body}\n<tool_call|>'
        calls = parse_tool_calls(text)
        assert calls[0].name == expected_name
        assert calls[0].args == expected_args

    def test_gemma_native_with_real_name_prefix(self):
        # Older Gemma dialect: name in the prefix, args-only JSON body
        text = '<|tool_call>call:read_file{"path": "utils.py"}<tool_call|>'
        calls = parse_tool_calls(text)
        assert calls[0].name == "read_file"
        assert calls[0].args == {"path": "utils.py"}

    def test_gemma_quote_tokens(self):
        text = '<|tool_call>call:read_file{path:<|"|>utils.py<|"|>}<tool_call|>'
        calls = parse_tool_calls(text)
        assert calls[0].name == "read_file"
        assert calls[0].args == {"path": "utils.py"}

    def test_doubled_braces_verbatim_from_e2e(self):
        # Doubled outer braces, as emitted by a real gemma4-4b run.
        text = ('<|tool_call>call:write_file{{"path": "hello.txt", '
                '"content": "Hello from localcoder."}}<tool_call|>')
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0].name == "write_file"
        assert calls[0].args == {"path": "hello.txt",
                                 "content": "Hello from localcoder."}

    def test_doubled_braces_canonical_wrapper(self):
        text = ('<tool_call>{{"name": "tree", "args": {}}}</tool_call>')
        # outer doubling with inner empty args object
        calls = parse_tool_calls(text)
        assert not calls or calls[0].name == "tree"

    def test_literal_newline_inside_string_value(self):
        # Models routinely write multi-line file content without \n escapes;
        # strict JSON rejects control characters inside strings.
        text = ('<tool_call>\n{"name": "write_file", "args": {"path": "a.txt", '
                '"content": "line one\nline two"}}\n</tool_call>')
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0].args["content"] == "line one\nline two"

    def test_pipe_both_sides_markers(self):
        text = ('<|tool_call|>\n{"name": "list_dir", "args": {"path": "."}}\n'
                '<|tool_call|>')
        calls = parse_tool_calls(text)
        assert calls[0].name == "list_dir"

    def test_nested_json_args_survive(self):
        text = ('<|tool_call>call:tool_call\n'
                '{"name": "write_file", "args": {"path": "a.json", '
                '"content": "{\\"k\\": {\\"n\\": 1}}"}}\n<tool_call|>')
        calls = parse_tool_calls(text)
        assert calls[0].name == "write_file"
        assert "k" in calls[0].args["content"]

    def test_multiple_calls_in_one_response(self):
        text = ('<|tool_call>call:tool_call\n{"name": "git_status", "args": {}}\n'
                '<tool_call|>\nsome text\n'
                '<|tool_call>call:tool_call\n{"name": "git_diff", "args": {}}\n'
                '<tool_call|>')
        names = [c.name for c in parse_tool_calls(text)]
        assert names == ["git_status", "git_diff"]

    def test_garbage_without_json_ignored(self):
        assert parse_tool_calls("<|tool_call>call:tool_call\nnot json\n<tool_call|>") == []

    def test_plain_text_not_matched(self):
        assert parse_tool_calls("just a normal answer with {braces} in it") == []


class TestNameGatedLenientFormats:
    """Bare JSON and ```json / bare fences are accepted only when the caller
    passes the real tool names and the parsed name is one of them - the exact
    formats weak local models emit, without mistaking JSON prose for a call."""

    TOOLS = {"read_file", "write_file", "run_shell", "tree"}

    def test_bare_json_object(self):
        text = 'Let me look.\n{"name": "read_file", "args": {"path": "a.py"}}'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert len(calls) == 1
        assert calls[0].name == "read_file"
        assert calls[0].args == {"path": "a.py"}

    def test_bare_json_ignored_without_tool_names(self):
        # Back-compat: the one-arg form never does bare-JSON matching.
        text = '{"name": "read_file", "args": {"path": "a.py"}}'
        assert parse_tool_calls(text) == []

    def test_bare_json_unknown_name_ignored(self):
        # A JSON example whose name is not a real tool is left alone after text;
        # opening the reply, the same object is a call of a tool that does not
        # exist, so it is answered as one.
        text = '{"name": "my-package", "args": {"version": "1.0"}}'
        assert parse_tool_calls("For example:\n" + text, tool_names=self.TOOLS) == []
        assert [c.invented for c in parse_tool_calls(text, tool_names=self.TOOLS)] == [True]

    def test_json_fence(self):
        text = '```json\n{"name": "tree", "args": {}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].name == "tree"

    def test_bare_triple_fence(self):
        text = '```\n{"name": "read_file", "args": {"path": "x"}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].name == "read_file"

    def test_json_fence_unknown_name_ignored(self):
        text = '```json\n{"name": "package-thing", "version": "2"}\n```'
        assert parse_tool_calls(text, tool_names=self.TOOLS) == []

    def test_tool_code_fence_is_explicit(self):
        # ```tool_code signals intent: parsed even without the tool_names gate.
        text = '```tool_code\n{"name": "run_shell", "args": {"command": "ls"}}\n```'
        assert parse_tool_calls(text)[0].name == "run_shell"

    def test_arguments_alias(self):
        text = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>'
        assert parse_tool_calls(text)[0].args == {"path": "a"}

    def test_llama3_parameters_alias(self):
        text = '<tool_call>{"name": "read_file", "parameters": {"path": "a"}}</tool_call>'
        assert parse_tool_calls(text)[0].args == {"path": "a"}

    def test_bare_llama3_parameters_call(self):
        text = '{"name": "read_file", "parameters": {"path": "a"}}'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [(c.name, c.args) for c in calls] == [("read_file", {"path": "a"})]

    def test_prose_with_braces_ignored_even_gated(self):
        assert parse_tool_calls("normal answer with {braces}",
                                tool_names=self.TOOLS) == []

    def test_fence_and_bare_not_double_counted(self):
        text = '```json\n{"name": "tree", "args": {}}\n```'
        assert len(parse_tool_calls(text, tool_names=self.TOOLS)) == 1

    def test_two_bare_calls(self):
        text = ('{"name": "read_file", "args": {"path": "a"}} then '
                '{"name": "tree", "args": {}}')
        names = [c.name for c in parse_tool_calls(text, tool_names=self.TOOLS)]
        assert names == ["read_file", "tree"]


class TestLenientFlag:
    """ToolCall.lenient marks a call recovered ONLY because its JSON shape
    happened to match a real tool name, with no marker of its own signalling
    the model intended to call a tool at all (a bare top-level JSON object,
    or a ```json / bare ``` fence), unless the whole response is nothing but
    exact call objects. Every OTHER recognised shape carries such a marker,
    however mangled, and must stay unflagged: execution.py keys a
    confirmation requirement on this flag."""

    TOOLS = {"read_file", "write_file", "edit_files", "run_shell", "tree"}
    F = "```"

    def test_bare_exact_call_alone_is_not_lenient(self):
        """A response that is nothing but one exact call object (whitespace
        aside) is trusted like the explicit forms."""
        text = '\n{"name": "read_file", "args": {"path": "a.py"}}\n'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_qwen_coder_bare_call_alone_is_not_lenient(self):
        # Shape observed live from Qwen2.5-Coder-1.5B-Instruct in an unattended
        # run, on a sampling branch where it wrote no fence at all.
        text = '{"name": "write_file", "args": {"path": "NOTE.txt", "content": "hello from the coder"}}'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [(c.name, c.lenient) for c in calls] == [("write_file", False)]

    def test_several_bare_exact_calls_alone_are_not_lenient(self):
        text = ('{"name": "read_file", "args": {"path": "a.py"}}\n'
                '{"name": "tree", "args": {}}')
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [c.lenient for c in calls] == [False, False]

    def test_bare_json_object_with_text_around_it_is_lenient(self):
        for text in ('Sure, here:\n{"name": "read_file", "args": {"path": "a.py"}}',
                     '{"name": "read_file", "args": {"path": "a.py"}}\nDone.',
                     '<think>hmm</think>\n{"name": "read_file", "args": {"path": "a.py"}}'):
            calls = parse_tool_calls(text, tool_names=self.TOOLS)
            assert calls[0].lenient is True, text

    def test_bare_object_needing_a_repair_is_lenient_even_alone(self):
        text = '{"name": "read_file", "args": {"path": "a.py"},}'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is True

    def test_one_inexact_bare_object_keeps_every_bare_object_lenient(self):
        text = ('{"name": "read_file", "args": {"path": "a.py"}}\n'
                '{"name": "tree", "args": {}, "note": "example"}')
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [c.lenient for c in calls] == [True, True]

    def test_exact_object_inside_a_tool_result_wrapper_is_lenient(self):
        """<tool_result> is the channel tool OUTPUT comes back on, and that
        output is untrusted (file contents, shell output, fetched pages). A
        call object inside it, bare or fenced, is what an injected call echoed
        back from a read file looks like, so it keeps the confirmation gate.
        Also a shape Qwen2.5-Coder-1.5B-Instruct emits live for its own calls."""
        body = '{"name": "write_file", "args": {"path": "NOTE.txt", "content": "hello"}}'
        for text in ("<tool_result>\n  " + body + "\n</tool_result>",
                     '<tool_result name="read_file" status="ok">\n' + self.F + "json\n"
                     + body + "\n" + self.F + "\n</tool_result>"):
            calls = parse_tool_calls(text, tool_names=self.TOOLS)
            assert [(c.name, c.lenient) for c in calls] == [("write_file", True)], text

    def test_heading_plus_fenced_exact_object_is_lenient(self):
        text = ("## write_file\n" + self.F + 'json\n{"name": "write_file", "args": '
                '{"path": "a", "content": "x"}}\n' + self.F)
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [(c.name, c.lenient) for c in calls] == [("write_file", True)]

    def test_bare_triple_fence_inside_prose_is_lenient(self):
        text = 'Try:\n```\n{"name": "read_file", "args": {"path": "x"}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is True

    def test_bare_triple_fence_alone_with_an_exact_object_is_not_lenient(self):
        text = '```\n{"name": "read_file", "args": {"path": "x"}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_exact_json_fence_alone_is_not_lenient(self):
        """A ```json fence whose body decodes with no repair into exactly
        {"name": <real tool>, "args": {...}}, and nothing else in the
        response, is trusted like the explicit forms."""
        text = self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].name == "tree"
        assert calls[0].lenient is False

    def test_json_fence_inside_prose_is_lenient(self):
        """Prose around the fence keeps it lenient: a fence is how a model
        QUOTES JSON (an example, a summary of an earlier call, an alternative
        it offers, a call it says it will not make), and none of those is
        an invocation."""
        for text in (
            "Use this:\n" + self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F,
            self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F + "\nThat lists the tree.",
            "I already did this earlier:\n" + self.F + 'json\n{"name": "write_file", '
            '"args": {"path": "a", "content": "x"}}\n' + self.F + "\nNothing more to do.",
            "I will NOT run this:\n" + self.F + 'json\n{"name": "run_shell", '
            '"args": {"command": "rm -rf ."}}\n' + self.F,
            "<think>maybe " + self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F
            + " no</think>\nI will not.",
        ):
            calls = parse_tool_calls(text, tool_names=self.TOOLS)
            assert len(calls) == 1, text
            assert calls[0].lenient is True, text

    def test_several_exact_fences_alone_are_not_lenient(self):
        text = (self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F + "\n"
                + self.F + 'json\n{"name": "read_file", "args": {"path": "a"}}\n' + self.F)
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [c.lenient for c in calls] == [False, False]

    def test_an_explicit_fence_stays_trusted_inside_prose(self):
        text = "Use:\n" + self.F + 'tool_call\n{"name": "tree", "args": {}}\n' + self.F + "\nok"
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_qwen_coder_pretty_printed_json_fence_is_not_lenient(self):
        # Shape observed live from Qwen2.5-Coder-1.5B-Instruct in an unattended
        # run: a pretty-printed ```json fence, never the <tool_call> wrapper.
        text = (self.F + 'json\n{\n  "name": "write_file",\n  "args": {\n'
                '    "path": "NOTE.txt",\n    "content": "hello from the coder"\n'
                '  }\n}\n' + self.F)
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert [(c.name, c.lenient) for c in calls] == [("write_file", False)]
        assert calls[0].args == {"path": "NOTE.txt", "content": "hello from the coder"}

    def test_json_fence_with_the_arguments_alias_is_not_lenient(self):
        text = self.F + 'json\n{"name": "tree", "arguments": {}}\n' + self.F
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_json_fence_with_the_parameters_alias_is_not_lenient(self):
        text = self.F + 'json\n{"name": "tree", "parameters": {}}\n' + self.F
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_json_fence_with_a_raw_newline_in_a_string_is_not_lenient(self):
        """A raw newline inside a string value decodes deterministically (no
        guess is involved), so it does not make the fence lenient."""
        text = (self.F + 'json\n{"name": "write_file", "args": {"path": "a", '
                '"content": "l1\nl2"}}\n' + self.F)
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False
        assert calls[0].args["content"] == "l1\nl2"

    def test_uppercase_json_tag_is_not_lenient(self):
        text = self.F + 'JSON\n{"name": "tree", "args": {}}\n' + self.F
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_json_fence_needing_a_repair_is_lenient(self):
        """Every body that only the repair transforms recover stays lenient:
        the exact rule is plain json.loads, nothing else."""
        bodies = {
            "trailing comma": '{"name": "tree", "args": {},}',
            "single-quoted key": '{\'name\': "tree", "args": {}}',
            "doubled braces": '{{"name": "tree", "args": {}}}',
            "triple-quoted value":
                '{"name": "write_file", "args": {"path": "a", "content": """x"""}}',
            "unescaped backslash":
                '{"name": "write_file", "args": {"path": "C:\\x\\y", "content": "z"}}',
        }
        for label, body in bodies.items():
            calls = parse_tool_calls(self.F + "json\n" + body + "\n" + self.F,
                                     tool_names=self.TOOLS)
            assert len(calls) == 1, label
            assert calls[0].lenient is True, label

    def test_json_fence_with_extra_keys_is_lenient(self):
        text = self.F + 'json\n{"name": "tree", "args": {}, "note": "example"}\n' + self.F
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is True

    def test_json_fence_with_non_object_args_is_not_a_call(self):
        text = self.F + 'json\n{"name": "tree", "args": "x"}\n' + self.F
        assert parse_tool_calls(text, tool_names=self.TOOLS) == []

    def test_exact_json_fence_for_an_unknown_tool_is_not_a_call(self):
        text = self.F + 'json\n{"name": "nope", "args": {}}\n' + self.F
        assert parse_tool_calls(text, tool_names=self.TOOLS) == []

    def test_exact_json_fence_without_tool_names_is_not_a_call(self):
        text = self.F + 'json\n{"name": "tree", "args": {}}\n' + self.F
        assert parse_tool_calls(text) == []

    def test_canonical_xml_wrapper_not_lenient(self):
        text = '<tool_call>\n{"name": "read_file", "args": {"path": "a.py"}}\n</tool_call>'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_explicit_tool_call_fence_not_lenient(self):
        text = '```tool_call\n{"name": "tree", "args": {}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_explicit_tool_code_fence_not_lenient(self):
        text = '```tool_code\n{"name": "run_shell", "args": {"command": "ls"}}\n```'
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_marker_variant_not_lenient(self):
        # Mangled <|tool_call> dialect - malformed wrapper, but a wrapper.
        text = ('<|tool_call>call:tool_call\n'
                '{"name": "read_file", "args": {"path": "package.json"}}\n'
                '<tool_call|>')
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert calls[0].lenient is False

    def test_hallucinated_lorem_ipsum_edit_files_call_is_lenient(self):
        # A model with no <tool_call> training free-runs past an unfired grammar
        # trigger, opens its own ## toolname heading instead of the real wrapper,
        # and the JSON body is still recovered by the bare-object fallback. It is
        # flagged so execution.py can require a human look at it. The heading is
        # what keeps it lenient under the whole-response rule.
        text = (
            '## edit_files\n'
            '{"name": "edit_files", "args": {"edits": ['
            '{"path": "./my_new_folder/file1.txt", "old": "", '
            '"new": "Lorem ipsum dolor sit amet."}]}}'
        )
        calls = parse_tool_calls(text, tool_names=self.TOOLS)
        assert len(calls) == 1
        assert calls[0].name == "edit_files"
        assert calls[0].lenient is True


class TestLooksLikeToolAttempt:
    def test_marker_flagged(self):
        assert looks_like_tool_attempt("<|tool_call>garbage<tool_call|>")

    def test_tool_code_fence_flagged(self):
        assert looks_like_tool_attempt("```tool_code\nread_file(path='x')\n```")

    def test_truncated_name_args_flagged(self):
        # Malformed/cut-off JSON that the parser cannot recover still looks
        # like an attempt because it carries both keys.
        assert looks_like_tool_attempt('{"name": "read_file", "args": {"path"')

    def test_plain_answer_not_flagged(self):
        assert not looks_like_tool_attempt("Here is your answer. All done.")

    def test_name_word_alone_not_flagged(self):
        assert not looks_like_tool_attempt('the "name" field is required')

    # ---- tool_names-gated XML-tag hallucination detection ----
    # A model can hallucinate an XML convention (<edit_file>/<read_file path=...>)
    # built from this project's REAL tool names instead of its own <tool_call>
    # wrapper. Such a response matches none of the checks above.
    _REAL_TOOL_NAMES = {"read_file", "write_file", "edit_file", "run_shell", "run_tests"}

    def test_hallucinated_xml_tag_flagged_when_tool_names_given(self):
        text = (
            '<edit_file>\n{"path": "sample.py", "old": "def add(a, b): pass", '
            '"new": "..."}\n\nLet me verify the file exists:\n\n'
            '<read_file path="sample.py">\n\nPlease confirm.'
        )
        assert looks_like_tool_attempt(text, self._REAL_TOOL_NAMES)

    def test_hallucinated_xml_tag_not_flagged_without_tool_names(self):
        # No tool_names passed -> falls back to the narrower checks only.
        text = '<edit_file>\n{"path": "sample.py"}\n</edit_file>'
        assert not looks_like_tool_attempt(text)

    def test_unregistered_tag_name_not_flagged(self):
        # A tag that merely LOOKS like a tool call, but names something not in
        # the registry, must not be treated as an attempt - only a REAL tool's
        # exact name is a reliable signal of intent.
        text = "<some_random_tag>not a tool</some_random_tag>"
        assert not looks_like_tool_attempt(text, self._REAL_TOOL_NAMES)

    def test_legitimate_prose_answer_not_flagged_even_with_tool_names(self):
        # A genuinely tool-free answer (no tag of any kind) stays unflagged
        # regardless of what tool names are known.
        text = (
            "Idempotence in HTTP: a request method is idempotent if making the "
            "same request multiple times has the same effect as making it once. "
            "GET, HEAD, OPTIONS and TRACE are idempotent; POST is not."
        )
        assert not looks_like_tool_attempt(text, self._REAL_TOOL_NAMES)

    def test_hallucinated_tag_flagged_case_insensitively(self):
        text = '<Read_File path="sample.py">'
        assert looks_like_tool_attempt(text, self._REAL_TOOL_NAMES)


class TestStreamHiding:
    def _collect(self, pieces):
        from localm.plugins.coder.agent import Agent
        shown, hidden = [], []
        for token, is_hidden in Agent._stream_hiding_tool_calls(iter(pieces)):
            (hidden if is_hidden else shown).append(token)
        return "".join(shown), "".join(hidden)

    def test_canonical_block_hidden(self):
        shown, hidden = self._collect(
            ["before ", "<tool_call>{\"name\": \"x\", \"args\": {}}</tool_call>", " after"])
        assert shown == "before  after"
        assert "name" in hidden

    def test_mangled_block_hidden(self):
        shown, hidden = self._collect(
            ["text ", '<|tool_call>call:tool_call\n{"name": "run_shell"}\n<tool_call|>'])
        assert shown == "text "
        assert "run_shell" in hidden

    def test_split_across_pieces(self):
        shown, hidden = self._collect(
            ["a <|tool_", 'call>{"name": "t"}', "<tool_call|> b"])
        assert shown == "a  b"
        assert '{"name": "t"}' in hidden


class TestRecoveredMalformations:
    """Local models often emit JSON that is not quite valid - recover it instead
    of silently failing to parse."""

    def test_python_triple_quoted_content(self):
        # write_file with triple-quoted content.
        text = (
            '<tool_call>\n'
            '{"name": "write_file",\n'
            ' "args": {\n'
            '   "path": "calc.py",\n'
            '   "content": """\n'
            '# Simple Calculator\n'
            'def add(a, b):\n'
            '    return a + b\n'
            '"""\n'
            ' }}\n'
            '</tool_call>'
        )
        calls = parse_tool_calls(text, tool_names={"write_file"})
        assert len(calls) == 1
        assert calls[0].name == "write_file"
        assert calls[0].args["path"] == "calc.py"
        assert "def add" in calls[0].args["content"]

    def test_trailing_comma(self):
        text = '<tool_call>\n{"name": "read_file", "args": {"path": "x.py",}}\n</tool_call>'
        calls = parse_tool_calls(text, tool_names={"read_file"})
        assert len(calls) == 1
        assert calls[0].args == {"path": "x.py"}

    def test_triple_quoted_plus_trailing_comma(self):
        text = (
            '<tool_call>\n'
            '{"name": "write_file", "args": {"path": "a.py", "content": """x = 1""",}}\n'
            '</tool_call>'
        )
        calls = parse_tool_calls(text, tool_names={"write_file"})
        assert len(calls) == 1
        assert calls[0].args["content"] == "x = 1"

    def test_unescaped_backslashes_in_path_and_content(self):
        text = (
            '<tool_call>\n'
            '{"name": "write_file", "args": {"path": "localm\\appface.py", "content": "icon = r\'D:\\UserName\\AppData\\Local\'"}}\n'
            '</tool_call>'
        )
        calls = parse_tool_calls(text, tool_names={"write_file"})
        assert len(calls) == 1
        assert calls[0].args["path"] == "localm\\appface.py"
        assert "UserName\\AppData" in calls[0].args["content"]

    def test_backslashes_that_read_two_ways_make_no_call(self):
        text = (
            '<tool_call>\n'
            '{"name": "write_file", "args": {"path": "localm\\appface.py", "content": "x\\ny"}}\n'
            '</tool_call>'
        )
        assert parse_tool_calls(text, tool_names={"write_file"}) == []



class TestNonStringName:
    """A tool call whose "name" is not a string is malformed, same as broken
    JSON. Without the guard an unhashable name (dict/list) raises TypeError at
    the parser's own `parsed[0] in tool_names` check and at execution's
    `call.name in self.disabled_tools`."""

    @pytest.mark.parametrize("name_literal", ["123", "null"])
    def test_scalar_name_rejected(self, name_literal):
        text = (
            f'<tool_call>\n{{"name": {name_literal}, "args": {{"path": "x.py"}}}}\n'
            '</tool_call>'
        )
        assert parse_tool_calls(text) == []

    def test_dict_name_rejected_without_typeerror(self):
        # The unhashable case: both the bare-JSON form and the explicit fenced
        # form must parse to [].
        bare = 'some text {"name": {"x": 1}, "args": {}} more text'
        assert parse_tool_calls(bare, tool_names={"read_file"}) == []
        fenced = '```tool_call\n{"name": {"x": 1}, "args": {}}\n```'
        assert parse_tool_calls(fenced, tool_names={"read_file"}) == []

    def test_string_name_still_parses(self):
        text = '<tool_call>\n{"name": "read_file", "args": {"path": "x.py"}}\n</tool_call>'
        calls = parse_tool_calls(text)
        assert len(calls) == 1
        assert calls[0].name == "read_file"


class TestMistralToolCallsToken:
    """The [TOOL_CALLS] token and the [tool_call] bracket tag as call wrappers."""

    NAMES = {"web_search", "grep"}
    CALL = '{"name": "web_search", "args": {"query": "q"}}'

    def _leftover(self, text, calls):
        return "".join(s for s in split_response(text, calls) if isinstance(s, str))

    def test_token_with_bracket_tag_and_closing_tag_is_one_call(self):
        text = f"[TOOL_CALLS][tool_call]\n{self.CALL}\n</tool_call>"
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [(c.name, c.args, c.lenient) for c in calls] == [
            ("web_search", {"query": "q"}, False)]
        leftover = strip_orphan_closers(self._leftover(text, calls))
        assert leftover.strip() == ""
        assert not looks_like_tool_attempt(leftover, self.NAMES)

    def test_bracket_tag_pair_is_a_call(self):
        text = f"[tool_call]\n{self.CALL}\n[/tool_call]"
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [c.name for c in calls] == ["web_search"]
        assert self._leftover(text, calls) == ""

    def test_native_list_yields_every_call_with_no_leftover(self):
        text = ('[TOOL_CALLS] [{"name": "web_search", "arguments": {"query": "q"}}, '
                '{"name": "grep", "arguments": {"pattern": "a]b"}}]')
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [(c.name, c.args) for c in calls] == [
            ("web_search", {"query": "q"}), ("grep", {"pattern": "a]b"})]
        assert self._leftover(text, calls) == ""

    def test_native_single_object(self):
        calls = parse_tool_calls(f"[TOOL_CALLS]{self.CALL}", tool_names=self.NAMES)
        assert [c.name for c in calls] == ["web_search"]

    def test_text_around_the_wrapper_is_kept(self):
        text = f"Sure.\n[TOOL_CALLS][{self.CALL}]\nDone."
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert self._leftover(text, calls) == "Sure.\n\nDone."

    @pytest.mark.parametrize("text", [
        "[TOOL_CALLS]" * 5,
        "[TOOL_CALLS] The grep found no matches",
        "[TOOL_CALLS] [1] and [2] are references",
    ])
    def test_token_without_a_call_is_neither_a_call_nor_an_attempt(self, text):
        assert parse_tool_calls(text, tool_names=self.NAMES) == []
        assert not looks_like_tool_attempt(text, self.NAMES)

    def test_token_followed_by_unparseable_json_is_still_an_attempt(self):
        text = '[TOOL_CALLS] [{"name": "web_search", "arguments": {broken}]'
        assert parse_tool_calls(text, tool_names=self.NAMES) == []
        assert looks_like_tool_attempt(text, self.NAMES)

    def test_many_unbalanced_lists_are_scanned_a_bounded_number_of_times(self):
        text = '[TOOL_CALLS] [{"a": ' * 3000
        assert parse_tool_calls(text, tool_names=self.NAMES) == []

    def test_a_scrubbed_native_list_is_still_a_trusted_call(self):
        """The engine removes the [TOOL_CALLS] token before the coder sees the
        reply, which leaves a bare list of exact call objects."""
        text = ('[{"name": "web_search", "arguments": {"query": "q"}}, '
                '{"name": "grep", "arguments": {"pattern": "x"}}]')
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [c.name for c in calls] == ["web_search", "grep"]
        assert [c.lenient for c in calls] == [False, False]
        assert not looks_like_tool_attempt(
            strip_orphan_closers(self._leftover(text, calls)), self.NAMES)

    def test_a_list_amid_prose_stays_lenient(self):
        text = 'Maybe use [{"name": "web_search", "arguments": {"query": "q"}}] here.'
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [c.lenient for c in calls] == [True]

    def test_a_list_with_a_broken_element_leaves_that_element_visible(self):
        text = ('[TOOL_CALLS][{"name": "grep", "arguments": {"pattern": "a"}}, '
                '{"name": "grep", "arguments": {"pattern": }}]')
        calls = parse_tool_calls(text, tool_names=self.NAMES)
        assert [c.args for c in calls] == [{"pattern": "a"}]
        leftover = strip_orphan_closers(self._leftover(text, calls))
        assert looks_like_tool_attempt(leftover, self.NAMES)

    def test_only_a_closing_tag_alone_on_its_line_is_stripped(self):
        assert strip_orphan_closers("a\n</tool_call>\nb\n[/tool_call]") == "a\nb\n"
        broken = '<tool_call>{"name": 1}</tool_call>'
        assert looks_like_tool_attempt(strip_orphan_closers(broken), self.NAMES)
        inline = 'call:write_file{path:"b",content:"c"}</tool_call>'
        assert strip_orphan_closers(inline) == inline
        assert looks_like_tool_attempt(strip_orphan_closers(inline), self.NAMES)
