# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every explanation of a setting has a short form of one line, in every language."""

import json
import re
from pathlib import Path

import pytest

from localm import settings_schema as ss

STATIC = Path(ss.__file__).parent / "plugins" / "gui" / "static"
LIMIT = {"en": 60, "de": 80, "es": 80, "fr": 80}
# Wordings chosen although they are a little longer than the limit.
LONGER = {("en", "settings.field.privacyKeep.short")}


def _english():
    src = (STATIC / "app" / "i18n-en.js").read_text(encoding="utf-8")
    pairs = re.findall(r'^  "([^"]+)":\s*("(?:[^"\\]|\\.)*"),?$', src, re.M)
    return {key: json.loads(text) for key, text in pairs}


CATALOGS = {"en": _english(), **{
    lang: json.loads((STATIC / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in ("de", "es", "fr")}}


def _bases():
    """The catalog names of every field explanation: ``settings.field.<...>``."""
    return sorted(k[:-len(".help")] for k in CATALOGS["en"]
                  if k.startswith("settings.field.") and k.endswith(".help"))


def _camel(key):
    return re.sub(r"_([a-z0-9])", lambda m: m.group(1).upper(), key)


def test_the_catalog_was_read_whole():
    assert len(_bases()) > 150
    visible = {f"settings.field.{_camel(f.key)}" for f in ss.CORE_FIELDS
               if f.widget != ss.Widget.HIDDEN and f.help}
    assert visible <= set(_bases())


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_every_explanation_has_a_short_form(lang):
    missing = [b for b in _bases() if not CATALOGS[lang].get(b + ".short", "").strip()]
    assert missing == []


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_a_short_form_is_one_short_line(lang):
    texts = {k: v for k, v in CATALOGS[lang].items() if k.endswith(".short")
             and (k[:-len(".short")] + ".help" in CATALOGS[lang] or k[:-len(".short")] in CATALOGS[lang])}
    assert len(texts) > 150
    assert {k: v for k, v in texts.items() if "\n" in v or "<" in v} == {}
    assert {k: len(v) for k, v in texts.items()
            if len(v) > LIMIT[lang] and (lang, k) not in LONGER} == {}


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_a_short_form_does_not_only_repeat_the_label(lang):
    def bare(text):
        return re.sub(r"\W+", " ", text).strip().lower()
    same = [b for b in _bases()
            if bare(CATALOGS[lang].get(b + ".label", "")) == bare(CATALOGS[lang][b + ".short"])]
    assert same == []
