"""Recognized adjacent name words must not be detached during rewriting."""

import pytest

from remove_ai_watermarks import text as lib


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("A library opened in Willow Creek.", "Willow Creek"),
        ("Жители посетили Нижний Новгород.", "Нижний Новгород"),
    ],
)
def test_recognized_name_phrase_uses_one_fact_marker(source, name):
    masked, replacements = lib._mask_local_rewrite_facts(source)
    assert list(replacements.values()) == [name]
    assert name not in masked
    for marker, literal in replacements.items():
        masked = masked.replace(marker, literal)
    assert masked == source


def test_fact_guard_rejects_detached_parts_of_a_place_name():
    assert not lib.verify_text_rewrite_facts("A village sits in Willow Creek.", "A village named Creek sits in Willow.")


def test_name_phrase_can_change_case_and_whitespace():
    assert lib.verify_text_rewrite_facts("A library serves New York.", "NEW\tYORK is served by a library.")


def test_different_people_separated_by_a_conjunction_keep_separate_markers():
    _masked, replacements = lib._mask_local_rewrite_facts("The volunteers invited John and Mary.")
    assert list(replacements.values()) == ["John", "Mary"]


def test_name_phrase_does_not_match_a_different_longer_word():
    assert not lib.verify_text_rewrite_facts("A library serves New York.", "A library serves New Yorkshire.")


def test_role_list_openers_are_not_treated_as_names():
    source = (
        "- **Guide:** Ensures the visitor has the handset.\n"
        "- **Visitor:** Ready to begin the tour.\n"
        "- **Desk Attendant:** No assigned role in this scenario."
    )
    candidate = (
        "- **Guide:** Makes sure the visitor has the handset.\n"
        "- **Visitor:** Prepared to start the tour.\n"
        "- **Desk Attendant:** Has no assigned role in this scenario."
    )
    assert lib.verify_text_rewrite_facts(source, candidate)


def test_a_role_list_body_still_protects_a_persons_name():
    assert not lib.verify_text_rewrite_facts(
        "- **Guide:** Alice ensures the visitor has the handset.",
        "- **Guide:** Emma makes sure the visitor has the handset.",
    )


def test_a_heading_does_not_make_a_transition_a_name():
    assert lib.verify_text_rewrite_facts(
        "### Introduction\nWhen the exhibit opens, the guide greets visitors.",
        "### Introduction\nOnce the exhibit opens, the guide welcomes visitors.",
    )


def test_a_heading_does_not_hide_an_actual_name():
    assert not lib.verify_text_rewrite_facts(
        "### Introduction\nAfter Alice checks the handset, the guide greets visitors.",
        "### Introduction\nOnce Emma checks the handset, the guide welcomes visitors.",
    )


@pytest.mark.parametrize("declaration", ["Relief Shift Technician (ABC)", "Relief Shift Supervisor (RST)"])
def test_referenced_role_abbreviation_keeps_its_definition(declaration):
    source = "- Relief Shift Technician (RST)\n\nRST checks the meter."
    assert not lib.verify_text_rewrite_facts(source, f"- {declaration}\n\nRST inspects the meter.")


def test_referenced_role_abbreviation_allows_formatting_changes():
    source = "- Relief Shift Technician (RST)\r\n\r\nRST checks the meter."
    candidate = "* Relief Shift  Technician (RST)\n\nRST inspects the meter."
    assert lib.verify_text_rewrite_facts(source, candidate)
