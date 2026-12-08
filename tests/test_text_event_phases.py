"""Check preservation of selected attempts, intentions, and completed actions."""

import pytest

from remove_ai_watermarks.text import _changes_valve_operation, verify_text_rewrite_facts


@pytest.mark.parametrize(
    ("source", "faithful", "distorted"),
    [
        (
            "The studio plans to unload a kiln after firing at the specified temperature.",
            "The studio intends to unload the kiln after it has fired at the specified temperature.",
            "The studio intends to remove the kiln after it has fired at the specified temperature.",
        ),
        (
            "The studio plans to unload a kiln after firing at the specified temperature.",
            "The studio intends to unload the kiln after it has fired at the specified temperature.",
            "The studio intends to release the kiln after a firing reached the specified temperature.",
        ),
        (
            "The staff need help with the tiller's operation and maintenance "
            "to enhance its functionality and efficiency.",
            "The staff need support with the tiller's operation and upkeep to improve its performance and efficiency.",
            "The staff need support with the tiller's operation and upkeep to improve its performance and precision.",
        ),
    ],
)
def test_matched_equipment_clauses_preserve_action_and_metric(source, faithful, distorted):
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, distorted)
    assert not verify_text_rewrite_facts(distorted, source)


@pytest.mark.parametrize(
    ("source", "paraphrase", "changed"),
    [
        (
            "As the storm descended, the small grey harbour cat found shelter in the museum\u2019s basement, "
            "where the quiet museum door locksmith lit a candle.",
            "As the storm came down, the small grey harbour cat took refuge in the museum\u2019s basement, "
            "where the quiet museum door locksmith lit a candle.",
            "As the storm came down, the small grey harbour cat sought refuge in the museum\u2019s basement, "
            "where the quiet museum door locksmith lit a candle.",
        ),
        (
            "The hikers sought shelter.",
            "The hikers searched for refuge.",
            "The hikers found refuge.",
        ),
        (
            "The librarian tried to reopen the archive.",
            "The librarian attempted to reopen the archive.",
            "The archive was reopened by the librarian.",
        ),
        (
            "The relay was repaired by the technician.",
            "The technician managed to repair the relay.",
            "The technician tried to repair the relay.",
        ),
        (
            "The council planned to restore the bridge.",
            "The council intended to restore the bridge.",
            "The council attempted to restore the bridge.",
        ),
        (
            "The courier succeeded in delivering the documents.",
            "The courier delivered the documents.",
            "The courier intended to deliver the documents.",
        ),
        (
            "She tried to unlock the spare cabinet.",
            "She attempted to unlock the spare cabinet.",
            "She unlocked the spare cabinet.",
        ),
        (
            "The report was submitted by the coordinator.",
            "The coordinator submitted the report.",
            "The coordinator planned to submit the report.",
        ),
    ],
)
def test_comparable_events_preserve_phase(source: str, paraphrase: str, changed: str) -> None:
    assert verify_text_rewrite_facts(source, paraphrase)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


@pytest.mark.parametrize("timing", ["Before", "After"])
def test_fronted_obligation_preserves_timing_of_the_same_event(timing: str) -> None:
    source = "When borrowing a cable reel, the borrower must ensure the reel is in good condition."
    faithful = "While borrowing a cable reel, the borrower must verify that the reel is in good condition."
    shifted = f"{timing} borrowing a cable reel, the borrower must verify that the reel is in good condition."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, shifted)
    assert not verify_text_rewrite_facts(shifted, source)


def test_fronted_timing_leaves_distinct_and_mixed_events_unresolved() -> None:
    source = (
        "When cleaning the pump, the technician must check the filter. "
        "After cleaning the pump, the technician must check the housing."
    )
    reordered = (
        "After cleaning the pump, the technician must check the housing. "
        "When cleaning the pump, the technician must check the filter."
    )
    assert verify_text_rewrite_facts(source, reordered)
    assert verify_text_rewrite_facts(
        "When cleaning the pump, the technician must check the filter.",
        "Before cleaning the filter, the technician must check the pump.",
    )


@pytest.mark.parametrize("label_phrase", ["labels affixed to trays", "tray labels"])
def test_comparing_two_labels_remains_a_pairwise_action(label_phrase: str) -> None:
    source = "The technician prepares to compare two labels on trays, a careful task."
    complete = "The technician prepares to examine two labels on trays against each other, a careful task."
    changed = f"The technician prepares to examine two {label_phrase}, a careful task."
    assert verify_text_rewrite_facts(source, complete)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source, "The technician prepares to compare two labels on trays and inspect a box."
    )


def test_waiting_for_a_report_preserves_the_report_as_an_artifact() -> None:
    source = "The archivist patiently awaits the engineer's report, ready to record the data."
    equivalent = "The archivist patiently waits for the engineer\u2019s report, ready to record the data."
    changed = "The archivist anticipates the engineer\u2019s findings, ready to record the data."
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    both = "The archivist anticipates the engineer's findings, and the archivist waits for the engineer's report."
    assert verify_text_rewrite_facts(source, both)
    assert verify_text_rewrite_facts(
        source, "The archivist anticipates the engineer's findings and waits for the engineer's report."
    )


def test_comparing_repaired_seams_checks_the_relation_between_them():
    source = "The sailmaker compares two repaired seams on a sail before folding it."
    equivalent = "The sailmaker checks two repaired seams on a sail against each other before folding it."
    changed = "The sailmaker examines two repaired seams on a sail before folding it."

    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_signature_on_same_record_does_not_become_form_completion() -> None:
    source = "Finally, the conservator signs an archival log card documenting the preparatory actions."
    equivalent = "To document the preparatory actions, the conservator signs the archival log card."
    changed = "To document the preparatory actions, the conservator completes an archival log card."
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source, "The conservator completes the intake form and signs an archival log card."
    )
    assert verify_text_rewrite_facts(source, "Finally, the conservator completes an archival log card and signs it.")


def test_good_condition_is_a_prerequisite_for_signing():
    source = "Upon confirming the boxes are in good condition, the coordinator proceeds to sign the receipt."
    faithful = "After verifying that the boxes are in good condition, the coordinator signs the receipt."
    changed = "After confirming the boxes' condition, the coordinator then signs the receipt."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_repeat_check_and_accounting_are_retained_before_resuming_work():
    source = "They should also double-check that all labels are accounted for before continuing the packing process."
    faithful = "Before resuming the packing process, they should also double-check that all labels are accounted for."
    once = "They should also verify that all labels are accounted for before resuming the packing process."
    presence = "They should also double-check that all labels are present before resuming the packing process."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, once)
    assert not verify_text_rewrite_facts(source, presence)


def test_installation_readiness_preserves_safety_standards():
    source = (
        "They prepare the frame for use, ensuring that it meets all safety standards "
        "and is ready for immediate installation."
    )
    faithful = (
        "They ready the frame for use, checking adherence to all safety standards "
        "and readiness for immediate installation."
    )
    changed = (
        "They get the frame ready, confirming it adheres to all safety regulations "
        "and is prepared for instant installation."
    )

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_stock_scope_accepts_equivalent_availability_phrases():
    source = "The technician checks that the hinge matches the spare frames in stock."
    assert verify_text_rewrite_facts(source, "The technician verifies compatibility with spare frames on hand.")
    assert verify_text_rewrite_facts(
        source, "The technician verifies compatibility with frames available from inventory."
    )
    assert not verify_text_rewrite_facts(source, "The technician verifies compatibility with existing spare frames.")


def test_focus_is_distinct_from_explicit_data_priority():
    source = "The team prioritizes the most critical data and takes steps to prevent further drift."
    faithful = "The team gives priority to the most vital data and takes steps to prevent further drift."
    changed = "The team focuses on the most essential data and takes steps to prevent further drift."
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("The team", "The supervisor"))


def test_maintenance_review_preserves_the_kind_of_document():
    source = "The supervisor then reviews the request and schedules the replacement of the bracket."
    faithful = "The supervisor examines the request and arranges for bracket replacement."
    changed = "The supervisor assesses the report and plans the bracket replacement."
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert verify_text_rewrite_facts(source, changed.replace("bracket", "hinge"))


def test_search_for_a_matching_sheet_preserves_matching_requirement():
    source = "They then attempt to locate the torn page or the matching sheet, either by hand or with tools."
    faithful = "Subsequently, staff try to find the torn page or a matching sheet, by hand or with tools."
    changed = (
        "Subsequently, staff attempt to find the torn page or a suitable replacement sheet, by hand or with tools."
    )
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_restocking_start_is_distinct_from_resumption():
    source = "After checking the labels, the store begins restocking the inventory with the correct products."
    faithful = "The store starts restocking the inventory with the correct products after checking the labels."
    resumed = "With the labels checked, the store resumes restocking inventory with the correct products."
    unspecified = "After checking the labels, the store restocks the inventory with the correct products."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, resumed)
    assert not verify_text_rewrite_facts(source, unspecified)
    assert verify_text_rewrite_facts(source, resumed.replace("the store", "the warehouse"))


def test_coupon_remains_an_option_alongside_a_replacement_and_refund():
    source = "This may include issuing a replacement product, a refund, or a coupon for future purchases."
    faithful = (
        "Remedies may include providing a replacement product, issuing a refund, "
        "or offering a coupon for future purchases."
    )
    changed = faithful.replace("coupon", "discount")

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_repair_request_keeps_submission_and_the_explicit_actor():
    source = "After confirming looseness, they submit a detailed request to the maintenance supervisor."
    faithful = "They send a detailed request to the maintenance supervisor after confirming looseness."
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, faithful.replace("a detailed request", "a detailed report"))
    assert not verify_text_rewrite_facts(
        source, "After confirming looseness, a detailed request is submitted to the maintenance supervisor."
    )


def test_approval_duration_keeps_the_nature_and_severity_factors():
    source = "The approval process can involve several weeks depending on the nature and severity of the hinge issue."
    faithful = "Depending on the nature and severity of the hinge issue, the approval process can take several weeks."
    changed = "The approval timeline may span several weeks, contingent on the hinge issue's complexity and urgency."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert verify_text_rewrite_facts(source, changed.replace("hinge", "latch"))


def test_recurring_event_keeps_the_stated_possibility():
    source = "For instance, an annual audit might be conducted each July, examining records from the prior year."
    faithful = "For example, a yearly audit may take place every July, examining records from the prior year."
    asserted = "For example, a yearly check happens every July, examining records from the prior year."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, asserted)
    assert not verify_text_rewrite_facts(asserted, source)
    assert verify_text_rewrite_facts(source, asserted.replace("check", "inspection"))


def test_recurring_event_preserves_modal_scope():
    source = "The pressure test may be held every Monday."
    asserted = "The pressure test takes place each Monday."
    unrelated_modal = "The pressure test takes place each Monday. A technician may participate."

    assert verify_text_rewrite_facts(source, "The pressure test might happen each Monday.")
    assert not verify_text_rewrite_facts(source, asserted)
    assert not verify_text_rewrite_facts(source, unrelated_modal)
    assert verify_text_rewrite_facts("A pressure test happened last Monday.", asserted)


def test_transfer_keeps_the_named_recipient_type():
    source = "Next, the trimmed sheets are routed to the sculpting department."
    faithful = "Subsequently, the trimmed sheets are sent to the sculpting department."
    changed = "Following cutting, the sheets move to the sculpting stage."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("sheets", "tools"))
    assert verify_text_rewrite_facts(source, changed.replace("sculpting", "painting"))


def test_sensor_calibration_is_distinct_from_general_adjustment():
    source = "The team may decide to repeat the reading, calibrate the sensor, or replace the sensor if it fails."
    faithful = "The team might choose to repeat the reading, calibrate the sensor, or replace the sensor if it fails."
    altered = "The team might opt to repeat the reading, adjust the sensor, or swap out the sensor if it fails."
    different = "The team might opt to repeat the reading, adjust the gauge, or swap out the gauge if it fails."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, altered)
    assert not verify_text_rewrite_facts(altered, source)
    assert verify_text_rewrite_facts(source, different)


def test_addressing_a_detected_issue_does_not_guarantee_resolution():
    source = "This procedure ensures sensor drift is identified and addressed effectively."
    faithful = "This procedure ensures that sensor drift is detected and handled effectively."
    altered = "This procedure guarantees that sensor drift is recognized and resolved effectively."
    different = "This procedure guarantees that signal interference is recognized and resolved effectively."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, altered)
    assert not verify_text_rewrite_facts(altered, source)
    assert verify_text_rewrite_facts(source, different)


def test_data_validity_is_distinct_from_accuracy_and_legitimacy():
    source = "They evaluate whether the drift affects the reliability and validity of the sensor data."
    faithful = "They assess whether the drift affects the sensor data's validity and reliability."
    inaccurate = "The team appraises the trustworthiness and accuracy of the sensor data."
    legitimacy = "The team assesses the dependability and legitimacy of the sensor data."
    other_data = "The team assesses the reliability and accuracy of the survey data."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, inaccurate)
    assert not verify_text_rewrite_facts(legitimacy, source)
    assert verify_text_rewrite_facts(source, other_data)


def test_cable_inspection_keeps_fraying_and_an_explicit_instability_flag():
    source = "The engineer flags unstable microphone cables by inspecting the cables for damage or fraying."
    faithful = "By checking the microphone cables for damage or fraying, the engineer flags unstable microphone cables."
    wear = "The engineer flags unstable microphone cables by examining them for signs of damage or wear."
    identification = "The engineer identifies potentially unstable microphone cables by looking for damage or fraying."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, wear)
    assert not verify_text_rewrite_facts(source, identification)


def test_monitoring_system_effectiveness_is_distinct_from_efficiency():
    source = "Throughout the task, communication is crucial to maintain the effectiveness of the monitoring system."
    faithful = "Communication is crucial throughout the task to maintain the monitoring system's effectiveness."
    changed = "Communication is crucial throughout the task to maintain the monitoring system's efficiency."
    different_system = "Communication is crucial throughout the task to maintain the cooling system's efficiency."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, different_system)


def test_planning_factors_distinguish_weather_from_climate():
    source = "The trail crew must consider the gate's position, the weather, and the gravel supply."
    faithful = "The trail crew must evaluate the gate's location, local weather conditions, and the gravel supply."
    changed = "The trail crew must evaluate the gate's location, the climate, and the gravel supply."
    mixed = "The trail crew must consider the weather and the climate when buying gravel."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, mixed)
    assert verify_text_rewrite_facts(
        "The board must consider the climate of distrust.", "The board must consider distrust."
    )


def test_material_extent_and_condition_are_distinct_from_degree_of_damage():
    source = "They assess the extent and condition of the fabric."
    faithful = "They assess the fabric's extent and condition."
    changed = "The state and degree of damage to the material are evaluated."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    possessive_damage = "The fabric's state and degree of damage are part of their evaluation."
    assert not verify_text_rewrite_facts(source, possessive_damage)
    assert verify_text_rewrite_facts(source, "The state and degree of damage to the timber are evaluated.")


def test_report_availability_is_distinct_from_receiving_it():
    source = "Before the surveyor's report is available, the archivist must transcribe the inventory."
    equivalent = "Prior to the availability of the surveyor's report, the archivist must transcribe the inventory."
    changed = "Prior to obtaining the surveyor's report, the archivist must transcribe the inventory."

    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_retirement_is_distinct_from_replacement_in_a_repair_decision():
    source = (
        "A theater manager, before choosing whether to repair a faded scarf or retire it, considers several factors."
    )
    faithful = "Before deciding whether to fix a faded scarf or retire it, a theater manager considers several factors."
    changed = "A theater manager deciding whether to fix a discolored scarf or replace it considers several factors."
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source, "Before deciding whether to repair or retire a faded scarf, the manager weighs several factors."
    )
    assert not verify_text_rewrite_facts(
        source, "Before deciding whether to restore or remove a faded scarf, the manager weighs several factors."
    )


def test_verifying_a_condition_does_not_replace_signing_with_endorsement():
    source = "Upon confirming the boxes are in good condition, the coordinator proceeds to sign the receipt."
    equivalent = "Once the boxes are verified to be in satisfactory condition, the coordinator signs the receipt."
    changed = (
        "Once the boxes are verified to be in satisfactory condition, the coordinator advances to endorse the receipt."
    )

    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_archival_card_signature_is_not_replaced_by_ledger_entry() -> None:
    source = "Finally, the conservator signs an archival log card documenting the preparatory actions."
    changed = "Ultimately, the conservator inscribes a record card in the archival ledger to document those actions."
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source, "The conservator inscribes a record card in the archival ledger and signs an archival log card."
    )


@pytest.mark.parametrize("operation", ["actuates", "operates", "closes"])
def test_explicit_valve_opening_preserves_direction(operation: str) -> None:
    source = "After gathering the samples, the inspector opens the source valve and collects water again."
    equivalent = "The inspector opens the source valve after gathering the samples and collects water again."
    changed = f"Following collection, the inspector {operation} the source valve and collects water again."
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_unmatched_valves_do_not_share_a_direction() -> None:
    assert verify_text_rewrite_facts(
        "The inspector opens the source valve.",
        "The inspector operates the drain valve and opens the source valve.",
    )
    assert not _changes_valve_operation(
        "The inspector opens the source valve.",
        "The inspector operates the source valve actuator.",
    )


def test_process_effectiveness_does_not_become_efficiency() -> None:
    source = "The inspector assesses the effectiveness of the water treatment process."
    correct = "The inspector evaluates the efficacy of the water treatment procedure."
    changed = "The inspector evaluates the efficiency of the water treatment procedure."
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source,
        "The inspector evaluates the efficiency of the filtration procedure and "
        "assesses the effectiveness of the water treatment process.",
    )


def test_tear_along_a_seam_does_not_claim_the_entire_length() -> None:
    source = "The seam on the first sail has been weakened by a tear along its length but is otherwise sound."
    correct = "The seam on the first sail was weakened by a rupture running along its length but remains sound."
    changed = "The seam on the first sail has suffered damage due to a rupture running its full length."
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("first sail", "second sail"))


def test_typical_firing_range_does_not_become_a_threshold() -> None:
    source = "The kiln is programmed to reach 1200°C (which is the typical firing range for earthenware)."
    correct = "The kiln is set to attain 1200 °C (the usual firing range for earthenware)."
    changed = correct.replace("firing range", "firing threshold")
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_book_cover_alignment_is_not_replaced_with_proximity() -> None:
    source = "The bookbinder lays the cover on a flat surface, aligning it closely with the edges of the book."
    correct = "The bookbinder places the cover on a level surface, lining it up with the edges of the book."
    changed = "The bookbinder places the cover upon a level plane, positioning it near the margins of the book."
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("the book.", "the template."))


def test_guide_fence_smoothness_is_not_replaced_by_surface_quality() -> None:
    source = "The technician inspects the guide fence to ensure its alignment and smoothness before a test cut."
    equivalent = "Before a test cut, the technician verifies the guide fence's alignment and surface smoothness."
    changed = equivalent.replace("surface smoothness", "surface quality")
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, changed.replace("guide fence", "worktable"))


def test_slot_alignment_check_does_not_acquire_a_different_measurement() -> None:
    context = "An operator examines a fixture before cutting. "
    source = (
        "The technician checks the rail's alignment by the rail's alignment with the machine's rail slot "
        "to confirm it's not crooked or skewed."
    )
    faithful = (
        "Using the machine's rail slot as the reference, the technician checks that the rail is aligned "
        "and is neither crooked nor skewed."
    )
    changed = (
        "The technician evaluates the rail's alignment by measuring its position against the machine's rail slot "
        "to verify it lacks curvature or tilt."
    )
    assert verify_text_rewrite_facts(context + source, context + faithful)
    assert not verify_text_rewrite_facts(context + source, context + changed)
    assert not verify_text_rewrite_facts(context + changed, context + source)
    assert verify_text_rewrite_facts(context + source, context + changed.replace("rail slot", "positioning slot"))


def test_loading_route_does_not_make_the_lift_the_cargo() -> None:
    source = (
        "Before selecting a loading route for an old lift, a piano mover inspects it. "
        "The inspection makes the job of moving the piano safer."
    )
    faithful = (
        "A piano mover checks the old elevator before choosing a loading route for it. "
        "The inspection makes the job of moving the piano safer."
    )
    changed = (
        "Before choosing a route to transport an old elevator, a piano mover inspects it. "
        "The inspection makes the job of moving the piano safer."
    )
    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        "Before choosing a route to transport an old lift, a piano mover inspects it.",
        "Before choosing a route to move an antique elevator, a piano mover checks it.",
    )


@pytest.mark.parametrize(
    "changed",
    [
        "The technician uses the crate to move a hoist.",
        "The technician transports a hoist using the crate.",
        "Using the crate, the technician moves a hoist.",
    ],
)
def test_transport_keeps_the_instrument_and_cargo_in_their_roles(changed: str) -> None:
    source = "The technician uses a hoist to move the crate."
    faithful = "Using the hoist, the technician transports a crate."

    assert verify_text_rewrite_facts(source, faithful)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(source, "The operator moves the hoist using the crate.")


def test_measurement_is_not_replaced_by_recording_the_size() -> None:
    source = "The supplier measured the valve's dimensions and examined its appearance."
    correct = "The vendor measured the valve's size and looked at its appearance."
    changed = "The vendor recorded the valve's size and scrutinized its appearance."
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts(
        source, "The vendor recorded the valve's size after measuring it and examining its appearance."
    )


def test_apparent_physical_change_does_not_become_a_confirmed_change() -> None:
    source = "The group noticed that while the cotton fabric appeared to shrink slightly, it remained usable."
    equivalent = "The group noticed that the cotton fabric seemed to have shrunk slightly but remained usable."
    changed = "The group observed that the cotton fabric had shrunk slightly but remained usable."
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
    assert verify_text_rewrite_facts("The gasket seems to crack.", "The gasket appears to crack.")
    assert not verify_text_rewrite_facts("The gasket seems to crack.", "The gasket cracks.")


def test_timing_at_theatre_opening_does_not_assert_a_delay() -> None:
    source = "Timing occurs at specific points such as the theater opening, when staff first turn on captions."
    correct = "Timing occurs at particular moments like the theatre opening, when staff first turn on captions."
    changed = "Delays emerge at precise moments like the theater's commencement, when staff first turn on captions."
    assert verify_text_rewrite_facts(source, correct)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_corrective_alternatives_keep_the_discrepancy_condition() -> None:
    source = "If any discrepancy is noticed, the worker corrects the scale or adjusts the tray's position."
    equivalent = "The worker corrects the scale or adjusts the tray's position if a discrepancy is found."
    changed = "Then the worker corrects the scale or adjusts the tray's position."
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)


def test_fronted_means_and_timing_keep_their_respective_actions() -> None:
    source = (
        "Before uploading the report, the technician confirms the totals are accurate by comparing the ledger entries."
    )
    equivalent = (
        "By comparing the ledger entries, the technician confirms the totals are accurate before uploading the report."
    )
    swapped = (
        "By uploading the report, the technician confirms the totals are accurate before comparing the ledger entries."
    )
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, swapped)
    assert not verify_text_rewrite_facts(swapped, source)
    assert verify_text_rewrite_facts(source, swapped.replace("the technician", "the auditor"))


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("The technician tried to repair the relay.", "The technician tried to fix the relay."),
        ("The technician tried to repair the signal.", "The technician repaired the backup signal."),
        ("The technician tried to repair the relay.", "The assistant repaired the relay."),
        (
            "The technician tried to repair the relay. The technician repaired the relay.",
            "The technician repaired the relay.",
        ),
        (
            "When the ferry arrived, the technician tried to repair the radio.",
            "If the ferry arrived, the technician repaired the radio.",
        ),
        ("The technician tried to repair the relay.", "The technician would repair the relay."),
        ("The hikers sought shelter in the valley.", "The hikers found refuge on the ridge."),
        ("The technician tried to repair the relay.", "The technician repaired the relay?"),
    ],
)
def test_unmatched_or_ambiguous_events_do_not_trigger_phase_check(source: str, candidate: str) -> None:
    assert verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "equivalent", "changed"),
    [
        (
            "The temporary stair allowed visitors access to the water during low tide.",
            "The temporary stair allowed visitors access to the water at low tide.",
            "The temporary stair allowed visitors access to the water during receding tides.",
        ),
        (
            "The boat can approach the dock during a rising tide.",
            "The boat can approach the dock during an incoming tide.",
            "The boat can approach the dock at high tide.",
        ),
    ],
)
def test_explicit_tide_level_does_not_replace_tide_direction(source: str, equivalent: str, changed: str) -> None:
    assert verify_text_rewrite_facts(source, equivalent)
    assert not verify_text_rewrite_facts(source, changed)
    assert not verify_text_rewrite_facts(changed, source)
