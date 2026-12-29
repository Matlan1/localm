# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a text file a person may have written is read, and written back in the same encoding.

``load`` gives the characters and what is needed to write them the same way;
``encode`` of the unchanged text gives the file's own bytes again."""

from __future__ import annotations

import codecs
import locale
import re
from pathlib import Path
from typing import NamedTuple, Optional

_BOMS = ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"))
_UTF32_BOMS = (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
_NAMES = {"utf-8": "UTF-8", "utf-16-le": "UTF-16", "utf-16-be": "UTF-16", "cp1252": "Windows-1252",
          "iso8859-1": "Latin-1"}


class TextFile(NamedTuple):
    """*text* with its own line endings and without byte order mark, the codec
    that gave it, and the mark the file starts with (``b""`` for none)."""
    text: str
    codec: str
    bom: bytes

    @property
    def name(self) -> str:
        """The encoding in words."""
        return _NAMES.get(self.codec, self.codec)


def _system_codec() -> str:
    """The code page of the system, as Python names it."""
    return codecs.lookup(locale.getencoding()).name


def _exact(data: bytes, codec: str) -> Optional[str]:
    """*data* decoded with *codec* when encoding the result gives *data* again, else None."""
    try:
        text = data.decode(codec)
        return text if text.encode(codec) == data else None
    except UnicodeError:
        return None


def load(data: bytes) -> Optional[TextFile]:
    """*data* as text: by its byte order mark (UTF-8, UTF-16), else UTF-8, else the
    system's code page when that is not 1252, else Windows-1252, else Latin-1.
    None when it is no text: a NUL byte and no mark, UTF-32, or a broken UTF-16."""
    if data.startswith(_UTF32_BOMS):
        return None
    for bom, codec in _BOMS:
        if data.startswith(bom):
            text = _exact(data[len(bom):], codec)
            if text is not None:
                return TextFile(text, codec, bom)
            if codec != "utf-8":
                return None
    if b"\0" in data:
        return None
    for codec in ("utf-8", _system_codec(), "cp1252", "iso8859-1"):
        text = _exact(data, codec)
        if text is not None:
            return TextFile(text, codec, b"")
    return None


def decode(data: bytes) -> str:
    """The characters of *data* with their line endings, for showing and comparing.
    What is no text reads as UTF-8 with replacement signs."""
    loaded = load(data)
    return loaded.text if loaded is not None else data.decode("utf-8", "replace")


_LINE = re.compile(r"[^\r\n]*+(?:\r\n?|\n)|[^\r\n]+")


def lines(text: str, keepends: bool = False) -> list[str]:
    """The lines of *text* as read_file numbers them and an editor counts them: only a line feed, a carriage return or both
    end one, not a form feed or a separator of Unicode. A final line ending starts no further line."""
    found = _LINE.findall(text)
    return found if keepends else [line.rstrip("\r\n") for line in found]


def line_feeds(text: str) -> str:
    """*text* with every line ending written as a line feed."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_text(path: Path) -> str:
    """The characters of the file *path*, line endings as line feeds. Raises OSError."""
    return line_feeds(decode(Path(path).read_bytes()))


def is_utf8(path: Path) -> bool:
    """True when the file *path* is valid UTF-8, read in pieces. Raises OSError."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        with open(path, "rb") as fh:
            while chunk := fh.read(1 << 16):
                decoder.decode(chunk)
        decoder.decode(b"", True)
    except UnicodeDecodeError:
        return False
    return True


def encode(like: TextFile, text: str) -> bytes:
    """*text* as bytes in the encoding and with the mark of *like*. Raises
    UnicodeEncodeError for a character the encoding cannot hold."""
    return like.bom + text.encode(like.codec)


def unwritable(like: TextFile, text: str) -> Optional[str]:
    """Why *text* cannot be written in the encoding of *like*, None when it can."""
    try:
        text.encode(like.codec)
    except UnicodeEncodeError as e:
        line = line_feeds(text[:e.start]).count("\n") + 1
        char = text[e.start]
        return (f"a character its encoding ({like.name}) cannot hold: `{char}` (U+{ord(char):04X}) "
                f"on line {line}. Write it without that character")
    return None
