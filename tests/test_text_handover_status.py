"""Distinguish completed handovers from offers involving the same item."""

import pytest

from remove_ai_watermarks.text import _changes_step_handover_order, verify_text_rewrite_facts


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The officer handed her a cup of tea and a map.", "The officer offered her a cup of tea and a chart."),
        ("They offered him a key.", "They handed him a key."),
        ("She offered them a sealed envelope.", "She handed them a sealed envelope."),
    ],
)
def test_offer_and_physical_handover_are_not_interchangeable(source: str, candidate: str) -> None:
    assert not verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The officer handed her a cup of tea.", "The officer passed her a cup of tea."),
        ("They handed him a key.", "They handed him the key."),
        ("She offered them a chance.", "She gave them a chance."),
        ("She offered him a book and handed him a book.", "She handed him a book."),
    ],
)
def test_equivalent_or_unpaired_handover_wording_does_not_trigger_guard(source: str, candidate: str) -> None:
    assert verify_text_rewrite_facts(source, candidate)


def test_explicit_step_and_handover_order_is_preserved() -> None:
    source = (
        "This step is crucial before the poster is handed to the staff member who will flatten it, "
        "ensuring the poster arrives in perfect condition for re-display."
    )
    changed = (
        "It is crucial that the poster is handed to the staff member who will flatten it before this step, "
        "ensuring the poster arrives in perfect condition for re-display."
    )
    equivalent = (
        "Before the poster is handed to the staff member who will flatten it, this step is crucial to ensuring "
        "the poster arrives in perfect condition for re-display."
    )
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, equivalent)
    assert verify_text_rewrite_facts(equivalent, source)
    assert not _changes_step_handover_order(source, changed.replace("before this step", "after this step"))
    reversed_fronted = equivalent.replace("Before the poster", "After the poster", 1)
    assert _changes_step_handover_order(source, reversed_fronted)
    assert _changes_step_handover_order(reversed_fronted, source)
    assert not verify_text_rewrite_facts(source, reversed_fronted)
    assert not verify_text_rewrite_facts(reversed_fronted, source)
    assert not _changes_step_handover_order(source, reversed_fronted.replace("staff member", "curator"))

    two_events = "This step is crucial before the poster is handed to the staff member, after the log card is signed."
    swapped_events = (
        "After the poster is handed to the staff member, this step is crucial before the log card is signed."
    )
    assert not verify_text_rewrite_facts(two_events, swapped_events)
