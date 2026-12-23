# SPDX-License-Identifier: AGPL-3.0-or-later
"""Takes text a person typed, or a model produced, out of technical text.

A process registers the text it is handed (``hand`` / ``hand_fields``) and cleans
its log lines and error messages with ``clean``, which replaces that text with
``<typed text>`` and leaves the rest as it is. localm's own words and runs of
words already written to the log before they were handed stay.

Registered per handed line:

- one word: removed when it is 3 characters or more and not one of the program's;
- two to five words: removed unless that run stands in localm's own texts;
- six words or more: every run of six of them is removed;
- a word of 20 characters or more: every run of 20 characters of it.

What names something technical is never removed: the words of a name given to
``keep`` (a model, repository, file, LoRA, voice or workflow), also where the
same words were typed, and the model architecture a line names.

A handed line that reads as a machine's (a log line, a traceback line, an
exception line) registers only the quoted strings and paths in it.

The registry is per process and holds nothing on disk. Stdlib only.
"""

from __future__ import annotations

import functools
import re
import threading
from pathlib import Path

REMOVED = "<typed text>"

_WORD = re.compile(r"[^\W_]+")
_RUN = 6
_CHAR_RUN = 20
_MIN_WORD = 3
#: Entries one generation of a registry holds before the older one is dropped.
_GENERATION = 1_000_000
#: The same for the runs of written lines.
_WRITTEN_GENERATION = 150_000

_MACHINE_LINE = re.compile(
    r"\s*(?:\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)? +(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\b"
    r"|Traceback \(most recent call last\)|File \"[^\"]*\", line \d"
    r"|[\w.]*\w(?:Error|Exception|Warning): |\[(?:Errno|WinError) -?\d+\]"
    r"|(?:CUDA|HIP) (?:out of memory|error))")
_QUOTED = re.compile(
    r"'([^'\n]{3,})'|\"([^\"\n]{3,})\"|([A-Za-z]:[\\/][^\s'\"]+|(?<!\w)/[\w.-]+(?:/[\w.-]+)+)")

#: Request and command fields whose strings are text a person typed or a model produced.
HANDED_FIELDS = frozenset({
    "prompt", "negative_prompt", "content", "text", "input", "query", "q", "message",
    "lyrics", "instruction", "instructions", "system", "documents", "filename",
    "file_name", "title", "description", "search", "caption", "tags", "negative", "task",
    "system_prompt", "custom_instructions", "feedback",
})


#: Request and command fields that name something technical.
TECHNICAL_FIELDS = frozenset({
    "model", "model_id", "model_path", "repo", "repo_id", "file", "path", "lora", "loras",
    "voice", "workflow", "vae", "mmproj", "adapter", "draft_model", "architecture",
})
# The fields under which a list of technical entries holds their names.
_TECHNICAL_LISTS = frozenset({"lora", "loras", "adapter"})
# A name is at most this long, and at most this many words of it are kept as one run.
_NAME_CHARS = 300
_NAME_RUN = 16
# An exception's type, which stays wherever it stands.
_ERROR_TYPE = re.compile(r"\b\w+(?:Error|Exception|Warning)\b")
# The lines of a formatted traceback that introduce the next one.
_CHAIN_LINES = ("Traceback (most recent call last)", "The above exception was",
                "During handling of the above", "  + Exception Group Traceback")
# The model architecture a loader's line names.
_ARCHITECTURE = re.compile(r"(?:general\.architecture\b[^=\n]*=|model architecture:)\s*'?([\w.-]+)")
# A string literal of a Python source, or a comment to pass over.
_LITERAL = re.compile(
    r'''("""(?:\\.|[^\\])*?"""|'{3}(?:\\.|[^\\])*?'{3}|"(?:\\.|[^"\\\n])*"'''
    r"""|'(?:\\.|[^'\\\n])*'|#[^\n]*)""", re.S)
#: Worker commands whose whole payload is such text.
_TEXT_COMMANDS = frozenset({"count_tokens", "embed", "rerank"})


class _Recent:
    """A set bounded to two generations of *size* entries each."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._new: set = set()
        self._old: set = set()

    def add(self, item) -> None:
        if len(self._new) >= self._size:
            self._old, self._new = self._new, set()
        self._new.add(item)

    def __contains__(self, item) -> bool:
        return item in self._new or item in self._old


class _Program:
    """The words and word runs of localm's own message texts, looked up in its
    sources when one is first asked for. A source is searched as text, and only
    one that holds the word has its string literals read."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sources: list | None = None   # [text, casefolded text, joined literals or None]
        self._answers: dict = {}

    def _load(self) -> list:
        if self._sources is None:
            sources = []
            for path in Path(__file__).resolve().parent.rglob("*.py"):
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue   # its words then count as not the program's
                sources.append([text, text.casefold(), None])
            self._sources = sources
        return self._sources

    def _holds(self, words: tuple) -> bool:
        with self._lock:
            found = self._answers.get(words)
            if found is None:
                run = f" {' '.join(words)} "
                found = False
                for source in self._load():
                    if not all(word in source[1] for word in words):
                        continue
                    if source[2] is None:
                        source[2] = "\n".join(
                            " " + " ".join(w.casefold() for w in _WORD.findall(literal)) + " "
                            for literal in _LITERAL.findall(source[0]) if literal[0] != "#")
                    if run in source[2]:
                        found = True
                        break
                self._answers[words] = found
            return found

    def has_word(self, word: str) -> bool:
        return self._holds((word,))

    def has_run(self, words: tuple) -> bool:
        return self._holds(words)


_program = _Program()


class Registry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._seen = _Recent(_GENERATION)
        self._words = _Recent(_GENERATION)
        self._runs = _Recent(_GENERATION)
        self._chars = _Recent(_GENERATION)
        self._written = _Recent(_WRITTEN_GENERATION)
        self._kept = _Recent(_GENERATION)
        self._kept_seen = _Recent(_GENERATION)
        self._phrases = _Recent(_GENERATION)
        self._phrase_starts = _Recent(_GENERATION)
        self.empty = True

    def note_written(self, line: str) -> None:
        """Count every run of one to six words of *line* as the program's."""
        words = [w.casefold() for w in _WORD.findall(line)]
        with self._lock:
            for i in range(len(words)):
                for n in range(1, min(_RUN, len(words) - i) + 1):
                    self._written.add(hash(tuple(words[i:i + n])))

    def keep(self, name: object) -> None:
        """Count the string *name*, and every piece of it, as technical: it is never
        removed. Anything but a string is ignored."""
        if (not isinstance(name, str) or not name or len(name) > _NAME_CHARS
                or name.startswith("data:")):
            return
        key = hash(name)
        if key in self._kept_seen:
            return
        words = [w.casefold() for w in _WORD.findall(name)]
        with self._lock:
            self._kept_seen.add(key)
            for i in range(len(words)):
                for n in range(1, min(_NAME_RUN, len(words) - i) + 1):
                    if n > 1 or len(words[i]) >= _MIN_WORD:
                        self._kept.add(hash(tuple(words[i:i + n])))

    def keep_models(self, registry_entries: dict) -> None:
        """``keep`` the names, files, sources and architectures of the models in
        a model registry."""
        for name, entry in registry_entries.items():
            self.keep(name)
            if not isinstance(entry, dict):
                continue
            for field in ("source", "repo", "filename", "architecture", "base"):
                self.keep(entry.get(field))
            for field in ("path", "mmproj"):
                value = entry.get(field)
                if isinstance(value, str):
                    parts = value.replace("\\", "/").rstrip("/").split("/")
                    for part in parts[-2:]:
                        self.keep(part)

    def hand(self, text: str) -> None:
        """Register *text* as typed or generated."""
        if not isinstance(text, str) or not text or text.startswith("data:"):
            return
        key = hash(text)
        if key in self._seen:
            return
        with self._lock:
            self._seen.add(key)
            for line in text.split("\n"):
                if _MACHINE_LINE.match(line):
                    for found in _QUOTED.findall(line):
                        self._add(next(p for p in found if p))
                else:
                    self._add(line)

    def _add(self, line: str) -> None:
        words = tuple(w.casefold() for w in _WORD.findall(line))
        for word in words:
            if len(word) >= _CHAR_RUN:
                for i in range(len(word) - _CHAR_RUN + 1):
                    self._chars.add(hash(word[i:i + _CHAR_RUN]))
                self.empty = False
        if not words or hash(words) in self._written:
            return
        if len(words) == 1:
            if len(words[0]) >= _MIN_WORD:
                self._words.add(words[0])
                self.empty = False
        elif len(words) < _RUN:
            self._phrases.add(hash(words))
            self._phrase_starts.add(words[0])
            self.empty = False
        else:
            for i in range(len(words) - _RUN + 1):
                run = hash(words[i:i + _RUN])
                if run not in self._written:
                    self._runs.add(run)
            self.empty = False

    def hand_fields(self, value, fields: frozenset = HANDED_FIELDS,
                    handed: bool = False, *, technical: bool = False) -> None:
        """Register every string of *value* (parsed JSON, or a command payload)
        that stands under one of *fields*, at any depth, and keep every string
        under one of ``TECHNICAL_FIELDS``."""
        if isinstance(value, str):
            if technical:
                self.keep(value)
            elif handed:
                self.hand(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                named = key in TECHNICAL_FIELDS and (
                    isinstance(item, str) or key in _TECHNICAL_LISTS)
                self.hand_fields(item, fields, key in fields,
                                 technical=technical or named)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.hand_fields(item, fields, handed, technical=technical)

    def keep_all(self, value) -> None:
        """``keep`` every string of *value*, at any depth."""
        self.hand_fields(value, technical=True)

    def hand_command(self, cmd) -> None:
        """Register the text of a worker command ``(name, payload, ...)``."""
        if isinstance(cmd, tuple) and len(cmd) > 1:
            self.hand_fields(cmd[1], handed=cmd[0] in _TEXT_COMMANDS)

    def clean_trace(self, trace: str) -> str:
        """A formatted traceback with each exception's message cleaned and its
        frames, source lines and chain lines as they are."""
        if self.empty or not trace:
            return trace
        out: list = []
        message: list = []
        in_message = False
        for line in trace.split("\n"):
            if line.startswith(_CHAIN_LINES):
                in_message = False
            elif not in_message and line and not line.startswith(" "):
                in_message = True
            if in_message:
                message.append(line)
                continue
            if message:
                out.append(self.clean("\n".join(message)))
                message = []
            out.append(line)
        if message:
            out.append(self.clean("\n".join(message)))
        return "\n".join(out)

    def _without_technical(self, message: str, found: list, words: list, gone: list) -> list:
        """The spans of *gone* less what names something technical."""
        stay = [m.span(1) for m in _ARCHITECTURE.finditer(message)]
        stay += [m.span() for m in _ERROR_TYPE.finditer(message)]
        for i in range(len(words)):
            end = None
            for j in range(i + 1, len(words) + 1):
                if hash(tuple(words[i:j])) in self._kept:
                    end = found[j - 1].end()
                elif j > i + 1:   # a short first word is kept only as part of a run
                    break
            if end is not None:
                stay.append((found[i].start(), end))
        left: list = []
        for start, stop in gone:
            for low, high in sorted(stay):
                if high <= start or low >= stop:
                    continue
                if low > start and _WORD.search(message, start, low):
                    left.append((start, low))
                start = high
            if start < stop and _WORD.search(message, start, stop):
                left.append((start, stop))
        return left

    def clean(self, message: str) -> str:
        """*message* with every registered word and run replaced by ``REMOVED``."""
        if self.empty or not message:
            return message
        found = list(_WORD.finditer(message))
        words = [m.group().casefold() for m in found]
        gone: list = []
        for i, word in enumerate(words):
            if word in self._words and not _program.has_word(word):
                gone.append((found[i].start(), found[i].end()))
            if word in self._phrase_starts:
                for n in range(2, min(_RUN, len(words) - i + 1)):
                    phrase = tuple(words[i:i + n])
                    if hash(phrase) in self._phrases and not _program.has_run(phrase):
                        gone.append((found[i].start(), found[i + n - 1].end()))
            if i + _RUN <= len(words) and hash(tuple(words[i:i + _RUN])) in self._runs:
                gone.append((found[i].start(), found[i + _RUN - 1].end()))
            if len(word) >= _CHAR_RUN:
                for j in range(len(word) - _CHAR_RUN + 1):
                    if hash(word[j:j + _CHAR_RUN]) in self._chars:
                        start = found[i].start() + j
                        gone.append((start, start + _CHAR_RUN))
        if not gone:
            return message
        gone = self._without_technical(message, found, words, gone)
        if not gone:
            return message
        out: list = []
        end = 0
        for start, stop in sorted(gone):
            if stop <= end:
                continue
            if start > end or not out:
                out.append(message[end:start] + REMOVED)
            end = stop
        return "".join(out) + message[end:]


registry = Registry()
hand = registry.hand
hand_fields = registry.hand_fields
keep = registry.keep
keep_all = registry.keep_all
keep_models = registry.keep_models
hand_command = registry.hand_command
clean = registry.clean
clean_trace = registry.clean_trace
note_written = registry.note_written


def remembering_reply(stream, *, last_is_error_on_failure: bool = False):
    """*stream*'s text chunks as they are; the whole reply is registered when the
    stream ends, fails or is closed. With *last_is_error_on_failure*, the last
    chunk of a stream that fails is not registered."""
    parts: list = []
    try:
        for chunk in stream:
            if isinstance(chunk, str):
                parts.append(chunk)
            yield chunk
    except Exception:
        if last_is_error_on_failure:
            del parts[-1:]
        raise
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
        hand("".join(parts))


def remembering_chat(chat_stream):
    """Decorate a method that sends chat messages to a server and yields the reply:
    both are registered. A server sends a failed reply's error text as its last
    piece, which is not registered."""
    @functools.wraps(chat_stream)
    def registered(self, messages, *args, **kwargs):
        hand_fields(messages)
        return remembering_reply(chat_stream(self, messages, *args, **kwargs),
                                 last_is_error_on_failure=True)
    return registered
