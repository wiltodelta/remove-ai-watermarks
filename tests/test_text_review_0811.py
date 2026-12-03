"""Ordinary code, typography, and icon glyphs must survive text cleanup."""

from __future__ import annotations

import pytest

from remove_ai_watermarks.text import (
    encode_c2pa_ascii_armor,
    encode_innamark,
    encode_variation_selectors,
    identify_text,
    remove_text_invisible,
    remove_text_metadata,
    split_protected_text_spans,
)


def _locked(source: str, kind: str = "fenced_code") -> list[str]:
    return [span.text for span in split_protected_text_spans(source) if span.kind == kind]


def _assert_untouched(source: str) -> None:
    report = identify_text(source)
    assert report.is_ai_generated is None, report.signals
    assert remove_text_metadata(source).cleaned_text == source


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize(
    ("source", "fences"),
    [
        ("```\n```\nProse\n```\nx=1\n```\n", ["```\n```", "```\nx=1\n```"]),
        ("````md\n```\ninner\n```\n````\nProse", ["````md\n```\ninner\n```\n````"]),
        ("```\na\n~~~\nb\n```\nProse", ["```\na\n~~~\nb\n```"]),
        ("~~~\na\n```\nb\n~~~~\nProse", ["~~~\na\n```\nb\n~~~~"]),
        ("Prose\n```py\nx=1\n", ["```py\nx=1\n"]),
        ("Prose\n```", ["```"]),
        ("```not a fence``` is prose\nmore", []),
        ("\ufeff```\nx=1\n```\nProse", ["```\nx=1\n```"]),
    ],
)
def test_fences_follow_their_opener(source, fences, newline):
    source = source.replace("\n", newline)
    assert "".join(span.text for span in split_protected_text_spans(source)) == source
    assert _locked(source) == [fence.replace("\n", newline) for fence in fences]


def test_html_block_ends_at_its_own_tag():
    block = "<pre><code>a</code>\nb\n</pre>"
    assert _locked(f"{block}\nProse", "html_block") == [block]


def test_armor_after_a_closed_empty_fence_is_still_found():
    marked = "```\n```\n" + encode_c2pa_ascii_armor(b"synthetic", comment_style="html") + "\n```\nx=1\n```\n"
    assert "c2pa_ascii_armor" in identify_text(marked).signals


@pytest.mark.parametrize(
    "source",
    [
        '<head><script data-type="application/c2pa" type="module">run()</script></head>',
        "<head><script data-note=\" type='application/c2pa'\">run()</script></head>",
        '<head><link data-rel="c2pa-manifest" rel="icon" href="/i.png"></head>',
    ],
)
def test_lookalike_attributes_are_not_c2pa(source):
    _assert_untouched(source)


@pytest.mark.parametrize(
    "element",
    [
        '<script type="application/c2pa">AAAA</script>',
        "<script id='m' data-x=\"a>b\" type = 'application/c2pa'>AAAA</script>",
        '<script data-type="x"type="application/c2pa">AAAA</script>',
        '<link data-href="/wrong" rel="c2pa-manifest" href="/m.c2pa">',
        '<link\nhref="/m.c2pa"\nrel="c2pa-manifest">',
    ],
)
def test_real_c2pa_elements_are_still_removed(element):
    source = f"<head>{element}</head>"
    report = identify_text(source)
    assert "c2pa_html_head" in report.signals
    if "href" in element:
        assert "/m.c2pa" in report.metadata_markers["c2pa_html_manifest"]
    assert remove_text_metadata(source).cleaned_text == "<head></head>"


@pytest.mark.parametrize(
    "source",
    [
        "\ufeff# Title\n\nBody.\n",
        "\ufeff",
        "\u3000\u3000\u543e\u8f29\u306f\u732b\u3067\u3042\u308b\u3002\u3000\u540d\u524d\u306f\u307e\u3060\u7121\u3044\u3002"
        "\n\u3000GPT \u306e\u8a71\n\u3000\n# \u7b2c\u4e00\u7ae0\u3000\u5e8f",
        "Word\u2009\u2014\u2009word and \u201cquote\u200a\u2019.",
        "1.\u2002Title\n\u2003Indented paragraph",
        "End.\u2003Next",
        "a\u205f+\u205fb",
    ],
)
def test_ordinary_bom_and_spaces_survive(source):
    _assert_untouched(source)


def test_bom_survives_file_cleanup_and_never_reaches_rewriter(tmp_path):
    source = tmp_path / "note.md"
    output = tmp_path / "out.md"
    source.write_bytes("\ufeffHi\u200bdden text.".encode())
    remove_text_metadata(source, output)
    assert output.read_bytes() == "\ufeffHidden text.".encode()

    def rewrite(passage: str) -> str:
        assert "\ufeff" not in passage
        return passage.replace("Plain", "Simple")

    assert remove_text_invisible("\ufeffPlain text.", rewriter=rewrite).cleaned_text == "\ufeffSimple text."


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("a\u2004b c", "a b c"),
        ("one\u3000two", "one two"),
        # A word-separator substitution also exposes the spaces beside punctuation.
        ("one\u2009two,\u2009three", "one two, three"),
        ("a,\u2006b,\u2008c,\u200ad", "a, b, c, d"),
    ],
)
def test_space_substitution_is_still_removed(source, expected):
    assert "whitespace_steganography" in identify_text(source).signals
    assert remove_text_metadata(source).cleaned_text == expected
    assert identify_text(expected).is_ai_generated is None


def test_innamark_beside_punctuation_is_still_removed():
    cover = ", ".join(f"word{i}" for i in range(120))
    marked = encode_innamark(cover, "id", compressed=True, crc32=True)
    assert "innamark_whitespace" in identify_text(marked).signals
    assert remove_text_metadata(marked).cleaned_text == cover


def test_bom_codepoint_in_hidden_payload_is_still_removed():
    bits = "".join(f"{byte:08b}" for byte in b"Ok")
    payload = "".join("\u200b" if bit == "1" else "\ufeff" for bit in bits)
    marked = payload + "Text"
    assert payload.startswith("\ufeff")
    assert identify_text(marked).metadata_markers["zero_width_payload"] == "Ok"
    assert remove_text_metadata(marked).cleaned_text == "Text"


def test_repeated_leading_boms_collapse_to_one():
    marked = "\ufeff" * 3000 + "Text"
    assert "".join(span.text for span in split_protected_text_spans(marked)) == marked
    assert remove_text_metadata(marked).cleaned_text == "\ufeffText"


def test_mid_text_bom_and_selector_payload_after_bom_are_still_removed():
    assert remove_text_metadata("a\ufeffb").cleaned_text == "ab"
    assert remove_text_metadata("\ufeffa" + encode_variation_selectors(b"xyz")).cleaned_text == "\ufeffa"


@pytest.mark.parametrize(
    "source",
    [
        "Prompt \ue0b0 \uf015 \U000f0001 \U00100000",
        '<i class="icon">&#xf015;</i>',
        "`\ue200x\ue201`",
        "```css\n.i::before { content: '\ue202'; }\n```",
        "<style>.i::before{content:'\ue20f'}</style>",
    ],
)
def test_icon_glyphs_survive(source):
    report = identify_text(source)
    assert report.metadata_markers == {}
    _assert_untouched(source)


@pytest.mark.parametrize(
    ("source", "signal"),
    [
        ("Fact\ue200cite\ue202turn0search0\ue201.", "assistant_citation_artifact"),
        ("Fact\ue202.", "zero_width_steganography"),
        ("Fact\ue20f.", "zero_width_steganography"),
        ("Fact&#xe202;.", "zero_width_steganography"),
    ],
)
def test_citation_delimiters_are_still_removed_from_prose(source, signal):
    assert signal in identify_text(source).signals
    assert remove_text_metadata(source).cleaned_text == "Fact."
