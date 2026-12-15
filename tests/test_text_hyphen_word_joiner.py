"""Protect a word joiner that keeps a hyphenated word on one line."""

import pytest

from remove_ai_watermarks.text import identify_text, remove_text_metadata


@pytest.mark.parametrize(
    "phrase",
    ["menopause-\u2060trained", "LC-\u2060MS/MS", "3-\u2060month", "DHEA-\u2060S", "state\u2010\u2060licensed"],
)
def test_preserves_hyphen_joiner_and_removes_unrelated_mark(phrase: str) -> None:
    clean = f"A {phrase} provider reads the label."
    marked = clean.replace("label", "la\u2060bel")
    assert not identify_text(clean).has_ai_metadata
    assert remove_text_metadata(clean).cleaned_text == clean
    result = remove_text_metadata(marked)
    assert result.cleaned_text == clean
    assert result.removed_codepoints == 1


def test_html_entity_after_hyphen_is_not_a_signal() -> None:
    report = identify_text("<p>Issued only by a state-&#8288;licensed provider.</p>")
    assert not report.has_ai_metadata
    assert report.signals == ()


@pytest.mark.parametrize(
    "source",
    ["dock\u2060side", "well-\u2060\u2060known", "well\u2060-known", "end-\u2060 of", "-\u2060start", "a_-\u2060b"],
)
def test_keeps_stripping_word_joiners_outside_the_supported_form(source: str) -> None:
    result = remove_text_metadata(source)
    assert "zero_width_steganography" in identify_text(source).signals
    assert result.cleaned_text.count("\u2060") < source.count("\u2060")
