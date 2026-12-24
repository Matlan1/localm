"""MkDocs hooks: the API reference page, and the line about an unfinished version.

``docs/api-reference.md`` holds the introduction and the ``MARKER`` line. On
every build the hook assembles the app without a model (export_openapi),
replaces ``MARKER`` with the rendered schema, and publishes the raw schema as
``openapi.json`` next to the page. While ``VERSION`` is a pre-release, every
page starts with a line that says so and links the docs of the last final one.
"""

import json
import re
import sys
from pathlib import Path

from packaging.version import Version

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_openapi  # noqa: E402
import openapi_markdown  # noqa: E402

MARKER = "<!-- openapi-reference -->"
PAGE = "api-reference.md"
SCHEMA_FILE = "openapi.json"
ROOT = Path(__file__).resolve().parents[1]
CONTENT = '<article class="md-content__inner md-typeset">'

_schema: dict | None = None


def _get_schema() -> dict:
    global _schema
    if _schema is None:
        _schema = export_openapi.build_schema()
    return _schema


def on_files(files, config):
    """Add the raw schema to the site as ``openapi.json``."""
    from mkdocs.structure.files import File
    text = json.dumps(_get_schema(), indent=2, sort_keys=True) + "\n"
    files.append(File.generated(config, SCHEMA_FILE, content=text))
    return files


def on_page_markdown(markdown, page, config, files):
    """Replace the marker on the API reference page with the rendered schema."""
    if page.file.src_uri != PAGE:
        return markdown
    if MARKER not in markdown:
        raise RuntimeError(f"{PAGE} must contain the line {MARKER}")
    return markdown.replace(MARKER, openapi_markdown.render(_get_schema()))


def version_line(version: str, changelog: str) -> str:
    """The HTML line for the top of a page, "" for a final *version*. The link goes
    to the newest final version below it that *changelog* has a section for."""
    current = Version(version.strip())
    if not current.is_prerelease:
        return ""
    base = current.base_version
    text = f"These pages describe LocaLM {base}, which is not finished yet."
    older = [v for v in re.findall(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.M) if Version(v) < Version(base)]
    if older:
        last = max(older, key=Version)
        text += (" Pages for the version you can download now: "
                 f'<a href="https://github.com/Matlan1/localm/tree/v{last}/docs">{last}</a>')
    return f'<div class="admonition note"><p>{text}</p></div>'


def on_post_page(output, page, config):
    """Put the version line above the content of every page."""
    line = version_line((ROOT / "VERSION").read_text(encoding="utf-8"),
                        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    if line and CONTENT not in output:
        raise RuntimeError(f"{page.file.src_uri}: the theme has no {CONTENT} to put the version line in")
    return output.replace(CONTENT, CONTENT + line, 1)
