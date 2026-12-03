# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tool-call format of a model comes from its chat template, by the rule
llama.cpp uses: ``<tool_call>``, ``<function=`` and ``<parameter=`` together,
without the no-newline spelling, is the Qwen3-Coder XML format; any other
template that renders tool calls is json.

The template fixtures are short excerpts of the chat templates shipped in the
GGUF files named beside each one; each keeps the notice its template carries.
Set LOCALM_TEST_MODELS_DIR to a folder of GGUF files to also check the full
templates of the models in it (headers only are read). A template that
renders a call as a JSON object with "parameters" and a result under the
ipython role is the Llama 3 format."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from localm.model_manager import capabilities as caps
from tests.test_model_capabilities import _model_gguf, _reg

# Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf (Unsloth template, Apache 2.0).
QWEN3_CODER = (
    "{# Copyright 2025-present Unsloth. Apache 2.0 License. Unsloth Chat template fixes #}\n"
    "{%- if tools is iterable and tools | length > 0 %}\n"
    "    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format "
    "with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n"
    "<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n</function>\\n"
    "</tool_call>' }}\n"
    "{%- endif %}\n"
    "{%- for tool_call in message.tool_calls %}\n"
    "    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
    "    {{- '<parameter=' + args_name + '>\\n' }}\n"
    "    {{- '</function>\\n</tool_call>' }}\n"
    "{%- endfor %}\n")

# Qwen3.5-9B-Q6_K.gguf and Qwen3.5-0.8B-MTP-Q4_K_M.gguf (Qwen, Apache 2.0).
QWEN35 = (
    "{%- for tool_call in message.tool_calls %}\n"
    "    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
    "    {{- '<parameter=' + args_name + '>\\n' }}\n"
    "    {{- '</function>\\n</tool_call>' }}\n"
    "{%- endfor %}\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}\n"
    "    {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "{%- endif %}\n")

# Nanbeige4.2-3B-Q4_K_M.gguf: XML unless the caller sets tool_call_format to json.
NANBEIGE = (
    "{%- set tool_call_format = tool_call_format if tool_call_format is defined "
    "else 'xml' %}\n"
    "{%- if tool_call_format == 'json' %}\n"
    "    {{- '<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": "
    "<args-json-object>}\\n</tool_call><|im_end|>\\n' }}\n"
    "{%- else %}\n"
    "    {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n"
    "    {{- '<parameter=' + args_name + '>\\n' }}\n"
    "{%- endif %}\n"
    "{{- '<|im_start|>assistant\\n<think>\\n' }}\n")

# Qwen2.5-7B-Instruct-Q4_K_M.gguf and Qwen3-0.6B-Q8_0.gguf (Qwen, Apache 2.0): Hermes JSON.
HERMES = (
    "{%- if tools %}\n"
    "    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function "
    "name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n"
    "{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n"
    "</tool_call><|im_end|>\\n\" }}\n"
    "{%- endif %}\n"
    "{%- for tool_call in message.tool_calls %}{{- '<tool_call>\\n{\"name\": \"' }}"
    "{%- endfor %}\n")

# The spelling llama.cpp excludes: tags with no newline between them.
NO_NEWLINE = (
    "{%- for tool_call in message.tool_calls %}\n"
    "    {{- '<tool_call><function=' ~ tool_call.name ~ '>' }}\n"
    "    {{- '<parameter=' ~ name ~ '>' ~ value ~ '</parameter>' }}\n"
    "{%- endfor %}\n")

# gpt-oss-20b-MXFP4.gguf (harmony, Apache 2.0): a call is a message addressed to its recipient.
HARMONY = (
    "{%- if message.tool_calls %}\n"
    "    {{- '<|start|>assistant to=' + 'functions.' + tool_call.name + "
    "'<|channel|>commentary json<|message|>' }}\n"
    "{%- endif %}\n")

# Llama3.3-8B-Instruct-...-Q6_K.gguf (Llama 3.3 Community License): a call is the
# whole message, a JSON object with "parameters"; a result is an ipython message.
LLAMA3 = (
    "{%- for message in messages %}\n"
    "    {%- if 'tool_calls' in message %}\n"
    "        {{- '{\"name\": \"' + tool_call.name + '\", ' }}\n"
    "        {{- '\"parameters\": ' }}\n"
    "    {%- elif message.role == \"tool\" or message.role == \"ipython\" %}\n"
    "        {{- \"<|start_header_id|>ipython<|end_header_id|>\\n\\n\" }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n")

# SmolLM2-135M-Instruct-Q4_K_M.gguf: no tool section.
PLAIN = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + "
         "message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}")

TABLE = [
    (QWEN3_CODER, caps.TOOL_FORMAT_QWEN3_CODER_XML, False),
    (QWEN35, caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    (NANBEIGE, caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    (HERMES, caps.TOOL_FORMAT_JSON, False),
    (NO_NEWLINE, caps.TOOL_FORMAT_JSON, False),
    (HARMONY, caps.TOOL_FORMAT_HARMONY, False),
    (LLAMA3, caps.TOOL_FORMAT_LLAMA3_JSON, False),
    (PLAIN, None, False),
]


@pytest.mark.parametrize("template,expected,reasoning", TABLE)
def test_detection_table(template, expected, reasoning):
    assert caps.chat_template_tool_format(template) == expected
    assert caps.chat_template_reasoning_signal(template) is reasoning


def test_no_template_has_no_format():
    assert caps.chat_template_tool_format(None) is None


def test_the_markers_are_case_sensitive_as_in_llama_cpp():
    assert caps.chat_template_tool_format(QWEN35.replace("<function=", "<FUNCTION=")) \
        == caps.TOOL_FORMAT_JSON


def test_a_harmony_template_needs_both_markers():
    assert caps.chat_template_tool_format(HARMONY.replace(" to=", " for=")) \
        == caps.TOOL_FORMAT_JSON
    assert caps.chat_template_tool_format(
        HARMONY.replace("<|channel|>commentary", "<|channel|>final")) == caps.TOOL_FORMAT_JSON


def test_a_template_needs_all_three_markers():
    for marker in ("<function=", "<parameter="):
        assert caps.chat_template_tool_format(QWEN3_CODER.replace(marker, "<x=")) \
            == caps.TOOL_FORMAT_JSON


def test_the_registry_reports_the_format_from_the_gguf_header(tmp_path):
    coder = _model_gguf(tmp_path / "coder.gguf", template=QWEN3_CODER)
    hermes = _model_gguf(tmp_path / "hermes.gguf", template=HERMES)
    plain = _model_gguf(tmp_path / "plain.gguf", template=PLAIN)
    none = _model_gguf(tmp_path / "none.gguf")
    reg = _reg(coder={"path": str(coder)}, hermes={"path": str(hermes)},
               plain={"path": str(plain)}, none={"path": str(none)},
               gone={"path": str(tmp_path / "missing.gguf")})
    assert caps.model_tool_format("coder", reg=reg) == caps.TOOL_FORMAT_QWEN3_CODER_XML
    assert caps.model_tool_format("hermes", reg=reg) == caps.TOOL_FORMAT_JSON
    assert caps.model_tool_format("plain", reg=reg) is None
    assert caps.model_tool_format("none", reg=reg) is None
    assert caps.model_tool_format("gone", reg=reg) is None
    assert caps.model_capabilities("coder", reg=reg)[caps.TOOL_FORMAT] == \
        caps.TOOL_FORMAT_QWEN3_CODER_XML
    assert caps.path_template_signals(coder) == (True, False, caps.TOOL_FORMAT_QWEN3_CODER_XML)


def test_a_huggingface_directory_is_read_from_its_template_file(tmp_path):
    d = tmp_path / "hf"
    d.mkdir()
    (d / "chat_template.jinja").write_text(QWEN35, encoding="utf-8")
    assert caps.path_template_signals(d) == (True, True, caps.TOOL_FORMAT_QWEN3_CODER_XML)
    assert caps.model_tool_format("m", reg=_reg(m={"path": str(d)})) == \
        caps.TOOL_FORMAT_QWEN3_CODER_XML


# File name -> (tool format, reasoning) for the models whose full templates were
# read; a file not in the folder is skipped.
REAL_MODELS = {
    "Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf": (caps.TOOL_FORMAT_QWEN3_CODER_XML, False),
    "Qwen3.5-9B-Q6_K.gguf": (caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    "Qwen3.5-0.8B-MTP-Q4_K_M.gguf": (caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    "Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-MTP-Q6_K.gguf":
        (caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    "Nanbeige4.2-3B-Q4_K_M.gguf": (caps.TOOL_FORMAT_QWEN3_CODER_XML, True),
    "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf": (caps.TOOL_FORMAT_JSON, False),
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf": (caps.TOOL_FORMAT_JSON, False),
    "Qwen2.5-14B-Instruct-Q4_K_M.gguf": (caps.TOOL_FORMAT_JSON, False),
    "Qwen2.5-Coder-7B-Instruct-Q6_K.gguf": (caps.TOOL_FORMAT_JSON, False),
    "Qwen3-0.6B-Q8_0.gguf": (caps.TOOL_FORMAT_JSON, True),
    "Qwen3VL-8B-Instruct-Q4_K_M.gguf": (caps.TOOL_FORMAT_JSON, False),
    "gpt-oss-20b-MXFP4.gguf": (caps.TOOL_FORMAT_HARMONY, True),
    "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf": (caps.TOOL_FORMAT_JSON, True),
    "moonshotai_Kimi-Linear-48B-A3B-Instruct-Q2_K.gguf": (caps.TOOL_FORMAT_KIMI_K2, False),
    "Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning.i1-Q6_K.gguf":
        (caps.TOOL_FORMAT_LLAMA3_JSON, False),
    "Mistral-Nemo-Instruct-2407-12B-Thinking-M-Claude-Opus-High-Reasoning.i1-Q6_K.gguf":
        (None, False),
    "SmolLM2-135M-Instruct-Q4_K_M.gguf": (None, False),
    "LLaDA-8B-Instruct.i1-Q6_K.gguf": (None, False),
}

_MODELS_DIR = os.environ.get("LOCALM_TEST_MODELS_DIR")


@pytest.mark.skipif(not _MODELS_DIR, reason="set LOCALM_TEST_MODELS_DIR to a folder of GGUF files")
@pytest.mark.parametrize("filename", sorted(REAL_MODELS))
def test_real_gguf_templates(filename):
    path = Path(_MODELS_DIR or "") / filename
    if not path.is_file():
        pytest.skip(f"{filename} is not in LOCALM_TEST_MODELS_DIR")
    _tool_use, reasoning, tool_format = caps.path_template_signals(path)
    assert (tool_format, reasoning) == REAL_MODELS[filename]
