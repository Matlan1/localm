# SPDX-License-Identifier: AGPL-3.0-or-later
"""docs/settings.md lists every setting and environment variable, generated from the settings schema."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _gen():
    spec = importlib.util.spec_from_file_location("gen_settings_page", ROOT / "scripts" / "gen_settings_page.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _page():
    return (ROOT / "docs" / "settings.md").read_text(encoding="utf-8")


def _rows(page):
    """The keys in the first column of the tables, with the label where a row has one."""
    return re.findall(r"^\| (?:\*\*(.+?)\*\*<br>)?`([^`]+)`", page, re.M)


def test_the_texts_in_the_generator_fit_the_schema():
    assert _gen().problems() == []


def test_page_matches_the_schema():
    assert _page() == _gen().render(), "docs/settings.md is out of date: run python scripts/gen_settings_page.py"


def test_every_visible_setting_is_on_the_page():
    from localm import settings_schema as ss
    page = _page()
    rows = {(label.replace("\\_", "_"), key) for label, key in _rows(page)}
    shared = {f.global_key for f in ss.MEDIA_PLUGIN_FIELDS if f.global_key}
    want = {(f.label, f.key) for f in ss.CORE_FIELDS if f.widget != ss.Widget.HIDDEN and f.key not in shared}
    want |= {(f.label, f.key) for f in ss.MEDIA_PLUGIN_FIELDS}
    want |= {(f.label, f.key) for f in ss.TTS_FIELDS if f.gui}
    assert not sorted(want - rows)
    assert not sorted(k for k in [*shared, *ss.MEDIA_EXTRA_KEYS] if f"`{k}`" not in page)


def test_no_hidden_setting_or_address_is_on_the_page():
    from localm import settings_schema as ss
    from localm.config import DEFAULT_CONFIG
    page = _page()
    keys = {key for _, key in _rows(page)}
    assert not sorted(keys & {f.key for f in ss.CORE_FIELDS if f.widget == ss.Widget.HIDDEN})
    secret = [DEFAULT_CONFIG[k] for k in ("bugreport_upload_url", "bugreport_upload_token", "update_url", "update_token")]
    assert not [v for v in secret if v and v in page]
    assert "bugreport_upload" not in page and "update_url" not in page and "update_token" not in page


def test_the_default_on_the_page_can_be_set_again():
    from localm import settings_schema as ss
    from localm.config import DEFAULT_CONFIG
    shown = {}
    for line in _page().splitlines():
        cells = re.split(r"(?<!\\) \| ", line.strip("| "))
        row = re.match(r"\*\*.+?\*\*<br>`(\w+)`", cells[0])
        if row and len(cells) >= 3:
            value = re.fullmatch(r"`([^`]*)`(?: \([^)]*\))?", cells[2])
            shown[row[1]] = value[1] if value else ""
    fields = [f for f in ss.CORE_FIELDS if f.widget != ss.Widget.HIDDEN and not f.secret and f.key in shown]
    assert len(fields) > 100
    wrong = {f.key: shown[f.key] for f in fields
             if ss.validate_update({f.key: shown[f.key]})[f.key] != DEFAULT_CONFIG[f.key]}
    assert not wrong


def test_every_environment_variable_on_the_page_is_read_by_the_code():
    page = _page().split("## Environment variables", 1)[1]
    names = set(re.findall(r"^\| `([A-Z][A-Z0-9_]+)`", page, re.M))
    names |= set(re.findall(r"\bLOCALM_[A-Z0-9_]+", _page()))
    assert "LOCALM_HOME" in names and "HF_TOKEN" in names
    files = [*(ROOT / "localm").rglob("*.py"), ROOT / "launcher.pyw", ROOT / "localm.bat", *(ROOT / "docker").rglob("*.sh")]
    code = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files)
    gone = [n for n in sorted(names) if not re.search(rf"""["']{n}["']|\$\{{?{n}\b|%{n}%""", code)]
    assert not gone, f"not read by the code any more (correct ENVIRONMENT in scripts/gen_settings_page.py): {gone}"


#: Choices the page shows as they are: names of formats, methods, backends and models.
NAMES = {"f16", "q8_0", "q8", "fp16", "fp32", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2", "mean", "cls", "last", "none",
         "cpu", "vulkan", "cuda", "rocm", "metal", "webgpu", "turbo", "base", "tiny", "small", "medium", "kokoro"}


def test_every_choice_has_words_in_every_language():
    from localm import settings_schema as ss
    page_texts = importlib.import_module("tests.test_page_texts_name_no_command").CATALOGS
    # The search services and the voices bring their own texts.
    fields = [(f, ()) for f in ss.CORE_FIELDS if f.key != "web_search_services"]
    fields += [(f, (*(f.plugins or ("image", "music", "video")), "media")) for f in ss.MEDIA_PLUGIN_FIELDS]
    fields += [(f, ("tts",)) for f in ss.TTS_FIELDS if f.key not in ("model", "voice")]
    gen, bare = _gen(), {}
    for field, scopes in fields:
        for option in field.options or []:
            if not option.isdigit() and option not in NAMES and not gen._words(field, option, scopes):
                bare.setdefault(field.key, []).append(option)
    assert bare == {}, "write settings.field.<key>.option.<choice> in the four catalogs"
    words = {key for key in page_texts["en"] if re.match(r"settings\.(?:field\..+\.)?option\.", key)}
    assert len(words) > 50
    assert {lang: sorted(words - set(texts)) for lang, texts in page_texts.items() if words - set(texts)} == {}


def test_no_explanation_names_a_choice_the_page_words_differently():
    page_texts = importlib.import_module("tests.test_page_texts_name_no_command").CATALOGS
    raw = re.compile(r"(?<![\w.'/-])(?:auto|whitelist|blacklist|same_origin|same_host|ngram|wasm|net_mode)(?![\w/-])")
    bad = [(lang, key) for lang, texts in page_texts.items() for key, text in texts.items()
           if re.match(r"settings\.field\..+\.(?:help|short)$", key) and raw.search(text)]
    # Its value is typed, not chosen.
    assert [b for b in bad if b[1] != "settings.field.tempLocation.help"] == []
