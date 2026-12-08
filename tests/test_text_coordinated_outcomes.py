"""Check modal strength of matching conditional, coordinated English outcomes."""

import pytest

from remove_ai_watermarks.text import _changes_coordinated_outcome_qualification, verify_text_rewrite_facts


@pytest.mark.parametrize("channels", ["a message or message", "a phone call or message", "a phone call and e-mail"])
def test_contact_options_preserve_distinct_channels(channels):
    source = "The clerk schedules a call or email to the receiving librarian."
    candidate = f"The clerk arranges {channels} to the receiving librarian."
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


def test_contact_options_allow_equivalent_names_and_order():
    source = "The clerk schedules a call or email to the receiving librarian."
    equivalent = "The clerk arranges an e-mail or a telephone call to the receiving librarian."
    assert verify_text_rewrite_facts(source, equivalent)
    assert verify_text_rewrite_facts(source, "The clerk arranges a message or text message to the station manager.")


def test_a_misplaced_part_does_not_become_an_unspecified_absence() -> None:
    source = "If a compatible adapter is misplaced, the technician must reconsider the setup."
    changed = "Should a compatible adapter be absent, the technician must reconsider the setup."

    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("absent", "misplaced"))
    assert verify_text_rewrite_facts(source, changed.replace("adapter", "bracket"))


def test_damage_from_an_oversize_component_does_not_become_destruction() -> None:
    source = "Incorrect placement can lead to equipment damage if the reels are larger than the specified size."
    faithful = "Placement errors may cause hardware damage if the reels surpass the specified dimensions."
    altered = faithful.replace("hardware damage", "hardware destruction")

    assert not verify_text_rewrite_facts(source, altered)
    assert not verify_text_rewrite_facts(altered, source)
    assert verify_text_rewrite_facts(source, faithful)
    assert verify_text_rewrite_facts(source, altered.replace("the reels", "the cartridges"))
    assert verify_text_rewrite_facts(source + " " + altered, altered)


def test_return_seal_discrepancy_stays_attached_to_the_same_item() -> None:
    source = "A return seal that identifies a different crate for a pending order warrants a check."
    equivalent = "Staff check a return seal that points to another crate for the pending order."
    moved = "Staff check a return seal on a crate that corresponds to a different order."
    separate = "Staff check a return seal on a crate. A different order is already pending."

    assert not verify_text_rewrite_facts(source, moved)
    assert not verify_text_rewrite_facts(moved, source)
    assert verify_text_rewrite_facts(source, equivalent)
    assert verify_text_rewrite_facts(source, separate)
    assert verify_text_rewrite_facts(source + " " + moved, moved)


@pytest.mark.parametrize("specific", ["that morning", "during the morning shift", "that afternoon"])
def test_earlier_in_the_day_does_not_specify_a_time_of_day(specific: str) -> None:
    source = "John inspected a guide fence that Sarah had installed earlier in the day."
    changed = source.replace("earlier in the day", specific)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, source.replace("earlier in the day", "earlier that day"))
    assert not verify_text_rewrite_facts("The technicians met. " + source, "The technicians met. " + changed)


def test_feeling_does_not_imply_that_it_was_expressed() -> None:
    source = "Trails are like living organisms; they adapt to new conditions, sometimes to the dismay of trail experts."
    expressed = "Because trails adapt to new conditions, trail experts sometimes express dismay."

    assert not verify_text_rewrite_facts(source, expressed)
    assert verify_text_rewrite_facts(source, source.replace("new conditions", "changing conditions"))
    assert verify_text_rewrite_facts(source + " Trail experts express dismay.", expressed)


@pytest.mark.parametrize("alternative", ["a repair or cafe", "a repair or a cafe"])
def test_recurring_compound_does_not_become_an_alternative(alternative: str) -> None:
    source = (
        "A repair cafe offers free tools. The repair cafe is run by volunteers. "
        "Collaboration matters for the operation of a repair cafe."
    )
    changed = source.replace("operation of a repair cafe", f"operation of {alternative}")

    assert not verify_text_rewrite_facts(source, changed)
    assert verify_text_rewrite_facts(source, source.replace("operation of", "running"))


def test_existing_alternative_is_not_confused_with_recurring_compound() -> None:
    source = (
        "A repair cafe offers free tools. The repair cafe is run by volunteers. "
        "People can choose a repair or a cafe visit."
    )
    rewritten = source.replace("People can choose", "Visitors can select")
    assert verify_text_rewrite_facts(source, rewritten)


def test_part_of_pre_shutdown_procedure_does_not_become_the_entire_procedure():
    source = "The count is part of a comprehensive pre-closure checklist that includes checking all systems."
    faithful = "The tally is included in the pre-shutdown checklist, which covers checking all systems."
    changed = "The tally constitutes a full-scale pre-shutdown inventory that includes checking all systems."
    different_step = (
        "The inspection constitutes a full-scale pre-shutdown inventory that includes checking all systems."
    )

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, different_step)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "The photographer works with expert botanical guides and specialists "
            "who provide detailed instructions on leaf characteristics.",
            "Expert botanical guides and specialists provide the photographer with "
            "detailed instructions on leaf characteristics.",
        ),
        (
            "The mechanic collaborates with the supervisor who provides instructions on equipment checks.",
            "The supervisor provides the mechanic with instructions on equipment checks.",
        ),
    ],
)
def test_instruction_provision_does_not_replace_explicit_collaboration(source: str, candidate: str) -> None:
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "This method not only elevates the visual appeal of botanical specimens "
        "but also ensures the scientific accuracy of botanical studies.",
        "Furthermore, this approach guarantees the scientific accuracy of botanical studies.",
    ],
)
def test_an_additive_contribution_does_not_become_a_guarantee(candidate: str) -> None:
    source = (
        "This process not only enhances the visual appeal of botanical specimens "
        "but also contributes to the scientific accuracy of botanical studies."
    )
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)
    equivalent = source.replace("not only enhances", "enhances").replace("but also", "and also")
    assert verify_text_rewrite_facts(source, equivalent)
    assert verify_text_rewrite_facts(source, candidate.replace("botanical studies", "clinical trials"))


@pytest.mark.parametrize(
    "candidate",
    [
        "Expert guides and specialists work with the photographer and provide detailed instructions on leaf color.",
        "Expert guides and specialists provide the photographer with detailed instructions on leaf color. "
        "The photographer cooperates with the expert guides and specialists.",
        "The master gardener provides the designer with detailed instructions on leaf color.",
    ],
)
def test_preserved_or_unmatched_collaboration_is_eligible(candidate: str) -> None:
    source = (
        "The photographer works with expert guides and specialists who provide detailed instructions on leaf color."
    )
    assert verify_text_rewrite_facts(source, candidate)
    assert verify_text_rewrite_facts(candidate, source)


def test_oversight_cannot_move_from_the_team_to_only_its_assistants() -> None:
    source = (
        "The rest of the team, including Sarah's assistants, oversees the unloading process "
        "while Peter takes care of the kiln's repairs."
    )
    candidate = "Meanwhile, Sarah\u2019s assistants oversee the unloading process while Peter repairs the kiln."
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "The team, including Sarah\u2019s assistants, supervises the unloading process.",
        "Sarah's assistants oversee the packing process.",
        "Sarah's volunteers oversee the unloading process.",
        "Sarah's assistants oversee the unloading process alongside the rest of the team.",
        "The team, including Sarah's assistants, oversees the unloading process. "
        "Sarah's assistants oversee the unloading process.",
    ],
)
def test_preserved_unmatched_or_mixed_oversight_is_eligible(candidate: str) -> None:
    source = "The team, including Sarah's assistants, oversees the unloading process."
    assert verify_text_rewrite_facts(source, candidate)
    assert verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize("continuation", ["proceeds", "will move forward"])
def test_conditional_continuation_cannot_become_an_assertion(continuation: str) -> None:
    source = "If the results agree, the technician can proceed with testing the amplifier."
    candidate = f"If the results agree, the technician {continuation} with testing the amplifier."
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "If the results agree, the technician may go ahead with testing the amplifier.",
        "If the readings settle, the technician proceeds with testing the amplifier.",
        "If the results agree, the assistant proceeds with testing the amplifier.",
        "If the results agree, the technician proceeds with testing the receiver.",
    ],
)
def test_equivalent_or_unmatched_conditional_continuation_is_eligible(candidate: str) -> None:
    source = "If the results agree, the technician can proceed with testing the amplifier."
    assert verify_text_rewrite_facts(source, candidate)


def test_preparing_an_action_cannot_become_performing_it() -> None:
    source = (
        "Once the keys are sorted and documented, the helper prepares to close the borrowing station "
        "by returning the keys to the storage area and ensuring they are properly organized."
    )
    candidate = (
        "Following the sorting and documentation of the keys, the helper proceeds to close the borrowing station, "
        "returning the keys to the storage area and ensuring their proper organization."
    )
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "After checking the keys, the helper gets ready to close the borrowing station.",
        "After checking the keys, the technician proceeds to close the borrowing station.",
        "After checking the keys, the helper proceeds to close the tool cabinet.",
        "The helper prepares to close the borrowing station. The helper proceeds to close the borrowing station.",
    ],
)
def test_equivalent_unmatched_or_mixed_action_stage_is_eligible(candidate: str) -> None:
    source = "After checking the keys, the helper prepares to close the borrowing station."
    assert verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("Jars must be inspected for leaks.", "Jars must be free of leaks."),
        (
            "Conditions are crucial; jars must be clean, sealed tightly, and inspected for any leaks or damages.",
            "Proper setup is essential; the jars need to be spotless, firmly closed, "
            "and free from any cracks or seepage.",
        ),
    ],
)
def test_required_inspection_cannot_become_a_defect_free_state(source: str, candidate: str) -> None:
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "The jars must be checked for any leaks.",
        "Jars must be inspected for leaks and must be kept clean.",
        "Bottles must be free of leaks.",
        "Jars must be free from scratches.",
        "Jars must be inspected for leaks. Jars must also be free of leaks.",
    ],
)
def test_inspection_guard_allows_equivalent_unmatched_or_mixed_claims(candidate: str) -> None:
    assert verify_text_rewrite_facts("Jars must be inspected for leaks.", candidate)


def test_damage_inspection_before_storage_cannot_become_a_wear_inspection() -> None:
    source = (
        "Finally, the strap is returned to its storage location after being thoroughly cleaned and checked for damage."
    )
    candidate = "Lastly, the strap is put back in its storage spot after being wiped down and inspected for wear."
    assert not verify_text_rewrite_facts(source, candidate)
    assert not verify_text_rewrite_facts(candidate, source)


@pytest.mark.parametrize(
    "candidate",
    [
        "After being thoroughly cleaned and inspected for damage, the strap is returned to its storage location.",
        "The cable is returned to its storage location after being cleaned and checked for wear.",
        "The strap is examined for wear when it is removed from storage.",
    ],
)
def test_preserved_or_unmatched_storage_inspection_is_eligible(candidate: str) -> None:
    source = "The strap is returned to its storage location after being cleaned and checked for damage."
    assert verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "equivalent", "changed"),
    [
        (
            "Diverse climate conditions change the properties of a wooden door. "
            "In humid weather, a wooden door may expand and become heavier.",
            "Climate changes the physical features of a wooden door. "
            "In wet environments like humid weather, the door might expand and become heavier.",
            "Climate changes the physical features of a wooden door. "
            "In wet environments like humid weather, the door expands and becomes heavier.",
        ),
        (
            "In cold weather, a coating could crack and lose adhesion.",
            "In cold weather, the coating might crack and lose adhesion.",
            "In cold weather, the coating cracks and loses adhesion.",
        ),
        (
            "In high winds, an antenna may shake and stop working.",
            "In high winds, the antenna could shake and stop working.",
            "In high winds, the antenna shakes and stops working.",
        ),
        (
            "In warm weather, a cloth may dry and retain its shape.",
            "In warm weather, the cloth might dry and retain its shape.",
            "In warm weather, the cloth dries and retains its shape.",
        ),
    ],
)
def test_matches_modal_strength_for_coordinated_outcomes(source: str, equivalent: str, changed: str) -> None:
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "In cold weather, the coating may crack and lose adhesion.",
            "In hot weather, the coating cracks and loses adhesion.",
        ),
        (
            "In cold weather, the coating may crack and lose adhesion.",
            "In cold weather, the coating cracks and loses color.",
        ),
        (
            "In humid weather, a wooden door may expand and become heavier.",
            "In humid weather, a metal door expands and becomes heavier.",
        ),
        (
            "A wooden door is beside a metal door. In humid weather, the wooden door may expand and become heavier.",
            "A wooden door is beside a metal door. In humid weather, the door expands and becomes heavier.",
        ),
        (
            "In humid weather, a wooden door may expand and become heavier.",
            "In humid weather, the door expands and becomes heavier.",
        ),
        (
            "In cold weather, the coating may crack and lose adhesion. "
            "In cold weather, the coating cracks and loses adhesion.",
            "In cold weather, the coating cracks and loses adhesion.",
        ),
        (
            "In cold weather, the coating can crack and lose adhesion.",
            "In cold weather, the coating cracks and loses adhesion.",
        ),
    ],
)
def test_abstains_without_an_unambiguous_modal_contrast(source: str, candidate: str) -> None:
    assert verify_text_rewrite_facts(source, candidate)


def test_negated_condition_example_is_not_matched() -> None:
    source = "In humid weather, the door may expand and become heavier."
    candidate = "In environments not like humid weather, the door expands and becomes heavier."
    assert not _changes_coordinated_outcome_qualification(source, candidate)
