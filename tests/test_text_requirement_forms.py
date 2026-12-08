"""Equivalent necessity wording must not become a spurious rewrite refusal."""

import pytest

from remove_ai_watermarks.text import verify_text_rewrite_facts


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("They recorded materials needed for later repairs.", "They noted materials required for future repairs."),
        ("They recorded materials required for later repairs.", "They noted materials needed for future repairs."),
        ("The organizers need equipment.", "The organizers require equipment."),
        ("The workshop needs tools.", "The workshop requires tools."),
        ("Repairing the item required cotton.", "Fixing the item needed cotton."),
        ("The equipment is necessary.", "The equipment is needed."),
        (
            "Those routines were predictable, necessary, and unyielding.",
            "The rounds were predictable, indispensable and unyielding.",
        ),
        ("Reliable backup power is indispensable.", "Reliable backup power is necessary."),
        ("The archivist must verify the index.", "The archivist is obligated to verify the index."),
        ("The attendant was obliged to check the seal.", "The attendant was required to check the seal."),
    ],
)
def test_equivalent_requirement_forms_are_accepted(source, candidate):
    assert verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The workshop needed tools.", "The workshop used tools."),
        ("The workshop used tools.", "The workshop needed tools."),
        ("The organizers require equipment.", "The organizers want equipment."),
        ("The equipment is necessary.", "The equipment is optional."),
        ("Reliable backup power is indispensable.", "Reliable backup power is optional."),
    ],
)
def test_necessity_changes_are_refused(source, candidate):
    assert not verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("required", "asserted", "equivalent"),
    [
        (
            "Jack had to update the checklist.",
            "Jack updated the checklist.",
            "Jack was required to update the checklist.",
        ),
        (
            "The supervisor has to check the ramp.",
            "The supervisor checks the ramp.",
            "The supervisor must check the ramp.",
        ),
        (
            "The operators have to secure the gate.",
            "The operators secure the gate.",
            "The operators must secure the gate.",
        ),
    ],
)
def test_have_to_preserves_obligation(required: str, asserted: str, equivalent: str) -> None:
    assert not verify_text_rewrite_facts(required, asserted)
    assert not verify_text_rewrite_facts(asserted, required)
    assert verify_text_rewrite_facts(required, equivalent)
    assert verify_text_rewrite_facts(equivalent, required)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The issue has to do with the ramp.", "The issue concerns the ramp."),
        ("They used the supplies they had to hand.", "They used the supplies on hand."),
        ("They shared the money they had to spare.", "They shared their extra money."),
    ],
)
def test_have_to_ignores_nonmodal_phrases(source: str, candidate: str) -> None:
    assert verify_text_rewrite_facts(source, candidate)


def test_have_to_obligation_cannot_be_replaced_by_an_unrelated_requirement() -> None:
    source = "Jack had to update the checklist. The supervisor must record the inspection."
    asserted = source.replace("had to update", "updated")
    equivalent = source.replace("had to update", "was required to update")

    assert not verify_text_rewrite_facts(source, asserted)
    assert not verify_text_rewrite_facts(asserted, source)
    assert verify_text_rewrite_facts(source, equivalent)


def test_departure_advice_cannot_become_an_instruction() -> None:
    source = (
        "Visitors are advised to leave the quarantined section of the nursery "
        "to avoid contact with potentially diseased plants."
    )
    changed = (
        "Visitors are instructed to exit the quarantined section of the nursery "
        "to prevent contact with potentially diseased plants."
    )
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("instructed", "advised"))
    assert verify_text_rewrite_facts(source, changed.replace("quarantined section", "greenhouse"))


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "It is essential to know the mechanism to understand the process.",
            "To understand the process, one must first grasp the mechanism.",
        ),
        (
            "The screen traps debris, which requires occasional cleaning with a brush.",
            "The screen accumulates debris, necessitating periodic cleaning with a brush.",
        ),
        (
            "They discussed the need for a guide to accompany the group.",
            "They discussed the necessity for a guide to accompany the group.",
        ),
    ],
)
def test_equivalent_requirements_with_distinct_syntax(source: str, candidate: str) -> None:
    assert verify_text_rewrite_facts(source, candidate)
    assert verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "It is essential to know the code before opening the gate.",
            "Knowing the code before opening the gate is optional.",
        ),
        (
            "The screen traps debris, necessitating periodic cleaning.",
            "The screen traps debris, and cleaning is optional.",
        ),
        (
            "They discussed the necessity for a guide to accompany the group.",
            "They discussed the possibility of a guide accompanying the group.",
        ),
        (
            "Of the operators, one must first grasp the handle.",
            "Of the operators, two must first grasp the handle.",
        ),
    ],
)
def test_removed_requirements_with_distinct_syntax(source: str, candidate: str) -> None:
    assert not verify_text_rewrite_facts(source, candidate)


def test_a_requirement_elsewhere_does_not_hide_a_change_in_commitment() -> None:
    source = (
        "The attendant will be expected to sign the agreed upon access form before entry. "
        "The supervisor must record the badge number."
    )
    candidate = (
        "The attendant will be required to sign the agreed-upon access form prior to entry. "
        "The supervisor must record the badge number."
    )
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


def test_matching_commitments_allow_reordering_and_timing_paraphrases() -> None:
    source = (
        "The attendant will be expected to sign the access form before entry. "
        "The attendant will be required to return the badge."
    )
    candidate = (
        "The attendant will be required to return the badge. "
        "The attendant will be expected to sign the access form prior to entry."
    )
    assert verify_text_rewrite_facts(source, candidate)
    assert verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize("prefix", ["", "Before the inspection, "])
def test_advice_cannot_be_promoted_to_an_obligation(prefix: str) -> None:
    action = "the technician should transfer two samples to the supply room."
    if not prefix:
        action = action.capitalize()
    source = prefix + action + " The supervisor must record the inspection."
    candidate = source.replace("should transfer", "must transfer")

    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


def test_equivalent_modal_commitments_can_be_reordered() -> None:
    source = "The technician should transfer two samples. The supervisor must record the inspection."
    candidate = (
        "The supervisor is required to record the inspection. The technician is expected to transfer two samples."
    )

    assert verify_text_rewrite_facts(source, candidate)
    assert verify_text_rewrite_facts(candidate, source)


def test_passive_obligation_does_not_promote_advice():
    source = "The technical assistant should check the seal. The manager must sign the form."
    required = source.replace("should check", "is obliged to check")
    assert not verify_text_rewrite_facts(source, required)
    assert not verify_text_rewrite_facts(required, source)


@pytest.mark.parametrize("prefix", ["", "Action: ", "Action: after verification, "])
def test_parenthetical_recommendation_is_not_an_obligation(prefix):
    source = f"The archivist must store the receipt ({prefix}the clerk should copy the serial number)."
    strengthened = source.replace("should copy", "must copy")
    expected = source.replace("should copy", "is expected to copy")

    assert not verify_text_rewrite_facts(source, strengthened)
    assert not verify_text_rewrite_facts(strengthened, source)
    assert verify_text_rewrite_facts(source, expected)


def test_test_settings_do_not_turn_into_extremes():
    source = "The technician must test the adapter at two power settings\u2014low and high."
    extremes = source.replace("low and high", "minimum and maximum")
    assert not verify_text_rewrite_facts(source, extremes)
    assert not verify_text_rewrite_facts(extremes, source)
    assert verify_text_rewrite_facts(source, source.replace("\u2014low and high", ", high and low"))
    assert verify_text_rewrite_facts(extremes, extremes.replace("minimum and maximum", "lowest and highest"))
