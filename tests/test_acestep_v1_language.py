# SPDX-License-Identifier: AGPL-3.0-or-later
"""The lyrics' language identification against the real py3langid package."""

import pytest

from localm.media.acestep_v1 import text

pytest.importorskip("py3langid")


def test_the_real_identifier_picks_the_language_of_the_words():
    assert text.language_of("[verse]\nneon lights across the bay tonight") == "en"
    assert text.language_of("[chorus]\nbonjour mes amis, nous chantons ensemble ce soir") == "fr"
    assert text.language_of("[verse]\n[chorus]") == "zxx"


def test_the_identifier_only_answers_with_training_languages():
    samples = ["hello world, this is a song about the sea", "hallo welt, das ist ein lied vom meer",
               "ciao mondo, questa e una canzone del mare", "Привет мир, это песня о море",
               "你好世界，这是一首关于大海的歌"]
    assert {text.language_of(f"[verse]\n{line}") for line in samples} <= set(text.TRAINING_LANGUAGES)


def test_every_training_language_is_known_to_the_identifier_and_norwegian_maps_back():
    text.language_of("[verse]\nhello there")
    labels = set(text._identifier.nb_classes)
    assert {text._IDENTIFIER_LABELS.get(l, l) for l in text.TRAINING_LANGUAGES} <= labels
    assert text.language_of("[verse]\njeg elsker deg og du elsker meg, vi synger sammen i natt") in ("nb", "da", "sv")
