# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chat prompt formats localm renders itself for template families that
llama.cpp's built-in ``llama_chat_apply_template`` matcher does not recognise
(Gemma 4) or renders differently from the official template (harmony, gpt-oss;
Qwen 4, which the matcher renders as plain ChatML).

Each renderer is a plain string builder over ``(role, text)`` pairs: the
embedded Jinja template is only inspected for its family signature and variant
markers, never executed.
"""
from __future__ import annotations

import datetime
from typing import Optional, Sequence

# Characters trimmed from both ends of a message, the same set llama.cpp's
# built-in formatters trim (C isspace()).
_TRIM_CHARS = " \t\n\r\v\f"

_G4_TURN_OPEN = "<|turn>"
_G4_TURN_CLOSE = "<turn|>\n"
_G4_CHANNEL_OPEN = "<|channel>"
_G4_CHANNEL_CLOSE = "<channel|>"
_G4_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
_G4_THINK = "<|think|>"


def is_gemma4_template(template: Optional[str]) -> bool:
    """True when *template* (a chat template's Jinja source) is a Gemma 4
    template: it uses the ``<|turn>`` / ``<turn|>`` turn markers and the
    ``<|tool_call>call:`` tool-call opener."""
    if not template:
        return False
    return ("<|turn>" in template and "<turn|>" in template
            and "<|tool_call>call:" in template)


def _gemma4_strip_thinking(text: str) -> str:
    """*text* without its ``<|channel>...<channel|>`` blocks, trimmed. Text
    after an unclosed ``<|channel>`` is dropped."""
    kept = []
    for part in text.split(_G4_CHANNEL_CLOSE):
        if _G4_CHANNEL_OPEN in part:
            kept.append(part.split(_G4_CHANNEL_OPEN)[0])
        else:
            kept.append(part)
    return "".join(kept).strip(_TRIM_CHARS)


def format_gemma4(messages: Sequence[tuple[str, str]], template: str,
                  thinking: Optional[bool] = None) -> str:
    """Render *messages*, ``(role, text)`` pairs, as a Gemma 4 prompt with the
    generation prompt appended, as the official Gemma 4 chat template renders a
    conversation without tools. Thinking is off unless *thinking* is True.

    - The prompt starts with ``<bos>``.
    - A first message with role ``system`` or ``developer`` becomes the
      ``<|turn>system`` turn. With thinking on, that turn starts with ``<|think|>``
      and is there without such a message too.
    - Every other message is a ``<|turn>{role}`` turn closed by ``<turn|>``,
      ``assistant`` written as ``model``. Its text is trimmed; the text of a
      ``model`` turn also loses its ``<|channel>...<channel|>`` blocks.
    - Consecutive assistant messages follow *template*: when it defines
      ``continue_same_model_turn``, a ``model`` message directly after an
      assistant message opens no new turn; when it also defines
      ``continues_into_next``, a ``model`` turn directly followed by an
      assistant message is not closed. Otherwise each is a turn of its own.
    - A ``tool`` message is a ``<|turn>tool`` turn of its own.
    - The prompt ends ``<|turn>model\\n``, followed by an empty thought block
      ``<|channel>thought\\n<channel|>`` when *template* emits one for a reply
      with thinking off.

    Trimming removes ASCII whitespace only (``_TRIM_CHARS``).
    """
    continue_open = "continue_same_model_turn" in template
    leave_open = "continues_into_next" in template
    empty_thought = ("<|channel>thought\\n<channel|>" in template
                     or _G4_EMPTY_THOUGHT in template)

    out = ["<bos>"]
    loop = list(messages)
    system = loop.pop(0)[1] if loop and loop[0][0] in ("system", "developer") else None
    if system is not None or thinking:
        out.append(_G4_TURN_OPEN + "system\n")
        if thinking:
            out.append(_G4_THINK + ("\n" if _G4_THINK + "\\n" in template else ""))
        out.append((system or "").strip(_TRIM_CHARS))
        out.append(_G4_TURN_CLOSE)

    prev_role = None
    for i, (role, text) in enumerate(loop):
        turn_role = "model" if role == "assistant" else role
        next_role = loop[i + 1][0] if i + 1 < len(loop) else None
        is_model = turn_role == "model"
        if not (continue_open and is_model and prev_role == "assistant"):
            out.append(_G4_TURN_OPEN + turn_role + "\n")
        if is_model:
            out.append(_gemma4_strip_thinking(text))
        else:
            out.append(text.strip(_TRIM_CHARS))
        if not (leave_open and is_model and next_role == "assistant"):
            out.append(_G4_TURN_CLOSE)
        prev_role = role

    out.append(_G4_TURN_OPEN + "model\n")
    if empty_thought and not thinking:
        out.append(_G4_EMPTY_THOUGHT)
    return "".join(out)


_HARMONY_SYSTEM = (
    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\nCurrent date: {date}\n\nReasoning: medium\n\n"
    "# Valid channels: analysis, commentary, final. "
    "Channel must be included for every message.<|end|>")


def is_harmony_template(template: Optional[str]) -> bool:
    """True when *template* (a chat template's Jinja source) is a harmony
    (gpt-oss) template: it renders a ``developer`` message and an assistant
    reply in the ``final`` channel."""
    if not template:
        return False
    return ("<|start|>developer<|message|>" in template
            and "<|channel|>final<|message|>" in template)


def format_harmony(messages: Sequence[tuple[str, str]], today: Optional[str] = None) -> str:
    """Render *messages*, ``(role, text)`` pairs, as a harmony (gpt-oss) prompt
    with the generation prompt appended, as the official gpt-oss chat template
    renders a conversation without tools.

    - The prompt starts with the ``system`` message that names the valid
      channels and carries the date *today* (``YYYY-MM-DD``, default the local
      date) and ``Reasoning: medium``.
    - A first message with role ``system`` or ``developer`` becomes the
      ``developer`` message, headed ``# Instructions``, even when its text is
      empty (the official template then omits it; keeping it keeps the prompt
      locatable by the untrusted-span probe, which renders non-empty text).
    - A ``user`` message is ``<|start|>user<|message|>TEXT<|end|>``.
    - An ``assistant`` message is a ``final``-channel message,
      ``<|start|>assistant<|channel|>final<|message|>TEXT<|end|>``, the text
      verbatim: the caller sends the answer without its reasoning.
    - Any other role is ``<|start|>ROLE<|message|>TEXT<|end|>``.
    - The prompt ends ``<|start|>assistant``.
    """
    if today is None:
        today = datetime.date.today().isoformat()
    out = [_HARMONY_SYSTEM.format(date=today)]
    loop = list(messages)
    if loop and loop[0][0] in ("system", "developer"):
        out.append("<|start|>developer<|message|># Instructions\n\n"
                   + loop[0][1] + "\n\n<|end|>")
        loop = loop[1:]
    for role, text in loop:
        if role == "assistant":
            out.append("<|start|>assistant<|channel|>final<|message|>"
                       + text + "<|end|>")
        else:
            out.append("<|start|>" + role + "<|message|>" + text + "<|end|>")
    out.append("<|start|>assistant")
    return "".join(out)


_QWEN4_EFFORT_LINE = "Reasoning effort is set to "
_QWEN4_THINK_OPEN = "<think>"
_QWEN4_THINK_CLOSE = "</think>"


def is_qwen4_template(template: Optional[str]) -> bool:
    """True when *template* (a chat template's Jinja source) is a Qwen 4
    template: ChatML turns, a first system turn that states the reasoning
    effort, and ``<think>`` reasoning blocks."""
    if not template:
        return False
    return (_QWEN4_EFFORT_LINE in template and "<|im_start|>" in template
            and _QWEN4_THINK_OPEN in template and "reasoning_effort" in template)


def _qwen4_assistant_body(text: str) -> str:
    """The body of a Qwen 4 assistant turn for the message *text*:
    ``<think>REASONING</think>CONTENT``, each part trimmed. A reasoning block
    the text carries (up to its first ``</think>``, an opening ``<think>``
    removed) is the reasoning; text without one has empty reasoning."""
    reasoning, content = "", text
    if _QWEN4_THINK_CLOSE in text:
        reasoning, content = text.split(_QWEN4_THINK_CLOSE, 1)
        reasoning = reasoning.strip()
        if reasoning.startswith(_QWEN4_THINK_OPEN):
            reasoning = reasoning[len(_QWEN4_THINK_OPEN):]
    return (_QWEN4_THINK_OPEN + reasoning.strip() + _QWEN4_THINK_CLOSE
            + content.strip())


def format_qwen4(messages: Sequence[tuple[str, str]], thinking: Optional[bool] = None) -> str:
    """Render *messages*, ``(role, text)`` pairs, as a Qwen 4 prompt with the
    generation prompt appended, as the official Qwen 4 chat template renders a
    conversation without tools at its default ``preserve_thinking``.

    - The prompt starts with a system turn ``Reasoning effort is set to
      EFFORT.``: ``off`` when *thinking* is False, else ``high`` (the
      template's default).
    - A ``system`` or ``developer`` message is a ``system`` turn of its own; a
      ``user`` message a ``user`` turn; text verbatim.
    - An ``assistant`` message is ``<think>REASONING</think>CONTENT`` (see
      ``_qwen4_assistant_body``).
    - A ``tool`` message is ``<|im_start|>tool\\nTEXT\\n<|im_end|>``.
    - Any other role is a turn of that name with its text verbatim.
    - The prompt ends ``<|im_start|>assistant\\n<think>``, closed at once
      (``</think>``) when the effort is ``off``.
    """
    effort = "off" if thinking is False else "high"
    out = [f"<|im_start|>system\n{_QWEN4_EFFORT_LINE}{effort}.<|im_end|>\n"]
    for role, text in messages:
        if role == "developer":
            role = "system"
        if role == "assistant":
            out.append("<|im_start|>assistant\n" + _qwen4_assistant_body(text)
                       + "<|im_end|>\n")
        elif role == "tool":
            out.append("<|im_start|>tool\n" + text + "\n<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n" + text + "<|im_end|>\n")
    out.append("<|im_start|>assistant\n" + _QWEN4_THINK_OPEN)
    if effort == "off":
        out.append(_QWEN4_THINK_CLOSE)
    return "".join(out)


def render_known_family(template: Optional[str],
                        messages: Sequence[tuple[str, str]],
                        thinking: Optional[bool] = None) -> Optional[str]:
    """The prompt for *messages* when *template* belongs to a family rendered
    here, else ``None``. *thinking* asks for a reply without reasoning (False)
    or with it (True) where the family's template takes that as a setting (Qwen 4,
    Gemma 4); ``None`` keeps the template's default."""
    if is_qwen4_template(template):
        return format_qwen4(messages, thinking)
    if is_gemma4_template(template):
        return format_gemma4(messages, template or "", thinking)
    if is_harmony_template(template):
        return format_harmony(messages)
    return None
