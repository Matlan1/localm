# SPDX-License-Identifier: AGPL-3.0-or-later
"""The docs site says on every page when it describes an unfinished version."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = "## [Unreleased]\n## [9.9.0] - pending\n## [9.9.0b1] - x\n## [9.8.9] - x\n## [9.8.10] - x\n"


@pytest.fixture
def hooks(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("mkdocs_hooks", ROOT / "scripts" / "mkdocs_hooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module


def _page(hooks, version, changelog=CHANGELOG):
    (hooks.ROOT / "VERSION").write_text(version + "\n", encoding="utf-8")
    (hooks.ROOT / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    page = SimpleNamespace(file=SimpleNamespace(src_uri="index.md"))
    return hooks.on_post_page(f"<main>{hooks.CONTENT}<h1>Title</h1></article></main>", page=page, config=None)


def test_a_prerelease_says_so_and_links_the_last_final_version(hooks):
    html = _page(hooks, "9.9.0b1")
    assert "describe LocaLM 9.9.0, which is not finished yet" in html.split("<h1>")[0]
    assert 'href="https://github.com/Matlan1/localm/tree/v9.8.10/docs">9.8.10</a>' in html


def test_without_an_older_final_version_the_line_has_no_link(hooks):
    html = _page(hooks, "9.9.0b1", "## [Unreleased]\n")
    assert "not finished yet" in html and "href" not in html


def test_a_final_version_has_no_line(hooks):
    assert "admonition" not in _page(hooks, "9.9.0")
