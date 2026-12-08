"""Caller-supplied acceptance checks participate in the library rewrite transaction."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from remove_ai_watermarks import text as lib


@pytest.mark.parametrize(
    "assertion",
    [
        "However, this explanation was soon validated by a separate bench test.",
        "They noticed the vibration, yet this explanation was verified by a distinct bench test performed by Dana.",
        "A separate bench test verified the hypothesis.",
        "They suspected a loose clamp, but a separate bench test confirmed that explanation.",
    ],
)
def test_native_validator_preserves_what_an_experiment_confirmed(assertion, tmp_path):
    source = "However, their observations were soon confirmed by a separate bench test."
    equivalent = "A separate bench test independently verified the observations."
    output = tmp_path / "result.txt"
    verified = lib.remove_text_invisible(
        source, output, rewriter=lambda _: equivalent, rewrite_validator=lib.verify_text_rewrite_facts
    )
    assert verified.cleaned_text == equivalent
    with pytest.raises(RuntimeError, match="validator"):
        lib.remove_text_invisible(
            source, output, rewriter=lambda _: assertion, rewrite_validator=lib.verify_text_rewrite_facts
        )
    assert output.read_bytes() == equivalent.encode()
    assert not lib.verify_text_rewrite_facts(assertion, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "The oscillation was noticed throughout the trial. A follow-up experiment confirmed the observations.",
            "The oscillation was seen throughout the trial. A follow-up experiment corroborated those observations.",
        ),
        (
            "A separate experiment confirmed their hypothesis.",
            "Their proposed explanation was validated by a separate experiment.",
        ),
        (
            "Their observations were confirmed by a separate bench test.",
            "Was the hypothesis confirmed by a separate bench test?",
        ),
        (
            "A separate bench test confirmed the observations.",
            "If a separate bench test confirms the hypothesis, we will replace the pump.",
        ),
        (
            "A separate bench test confirmed the observations.",
            "An entirely different laboratory test confirmed the hypothesis.",
        ),
        (
            "A separate bench test confirmed the observations.",
            "A separate bench test confirmed the measurements and confirmed the hypothesis.",
        ),
        (
            "A separate bench test confirmed the observations and the explanation.",
            "A separate bench test verified the hypothesis.",
        ),
    ],
)
def test_evidence_target_guard_preserves_equivalent_or_unmatched_claims(source, candidate):
    assert lib.verify_text_rewrite_facts(source, candidate)


def test_native_validator_preserves_an_attributed_observation(tmp_path):
    source = "As Dana and her colleague, Inspector Ellis, checked the press, they noticed a vibration near the motor."
    equivalent = "During the check, Dana and Inspector Ellis spotted a vibration near the motor."
    dropped = "When Dana and her colleague, Inspector Ellis, a vibration occurred along the motor."
    output = tmp_path / "result.txt"

    result = lib.remove_text_invisible(
        source, output, rewriter=lambda _: equivalent, rewrite_validator=lib.verify_text_rewrite_facts
    )
    assert result.cleaned_text == equivalent
    with pytest.raises(RuntimeError, match="validator"):
        lib.remove_text_invisible(
            source, output, rewriter=lambda _: dropped, rewrite_validator=lib.verify_text_rewrite_facts
        )
    assert output.read_bytes() == equivalent.encode()
    assert not lib.verify_text_rewrite_facts(dropped, source)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "The inspectors noticed a vibration near the motor.",
            "A vibration occurred near the motor. The inspectors saw it.",
        ),
        (
            "The inspectors noticed a vibration near the motor.",
            "A vibration occurred near the motor and was observed by the inspectors.",
        ),
        (
            "The inspectors noticed that a vibration occurred near the motor.",
            "The inspectors detected a vibration near the motor.",
        ),
        (
            "If the inspectors noticed a vibration near the motor, they logged the signal.",
            "A vibration occurred near the motor.",
        ),
        (
            "Nobody noticed a vibration near the motor.",
            "A vibration occurred near the motor. Nobody saw it.",
        ),
        (
            'The note read "The inspectors noticed a vibration near the motor."',
            'A vibration occurred near the motor. The note read "The inspectors noticed a vibration near the motor."',
        ),
        (
            "The inspectors noticed a vibration near the motor.",
            "A vibration occurred near the pump.",
        ),
    ],
)
def test_observation_guard_allows_attributed_or_unmatched_events(source, candidate):
    assert not lib._changes_observation_attribution(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate", "changed"),
    [
        (
            "Rita went back to the workbench after sorting the brass fasteners.",
            "After gathering the brass fasteners, Rita returned to the workbench.",
            True,
        ),
        (
            "Before categorizing the brass fasteners, Rita left.",
            "Rita, before grouping the brass fasteners, left.",
            False,
        ),
        (
            "Rita went back after sorting the brass fasteners.",
            "After collecting the brass fasteners, Paolo returned.",
            False,
        ),
        (
            "Rita went back after sorting the brass fasteners.",
            "After collecting the steel fasteners, Rita returned.",
            False,
        ),
        (
            "After sorting the brass fasteners, Rita returned.",
            "Rita returned to the workbench not after collecting the brass fasteners.",
            False,
        ),
        (
            "After sorting the brass fasteners, Rita returned. After collecting the brass fasteners, Rita returned.",
            "After collecting the brass fasteners, Rita returned.",
            False,
        ),
        (
            'The log said, "After sorting the brass fasteners, Rita returned."',
            "After collecting the brass fasteners, Rita returned.",
            False,
        ),
    ],
)
def test_item_processing_guard_requires_a_matched_operation_frame(source, candidate, changed):
    assert lib._changes_item_processing_operation(source, candidate) is changed
    assert lib._changes_item_processing_operation(candidate, source) is changed


@pytest.mark.parametrize(
    "assertion",
    [
        "The inspector ensures that the seal is intact by looking at the returned pump.",
        "Looking at the returned pump, the inspector ensures that the seal is intact.",
    ],
)
def test_native_validator_preserves_the_purpose_of_an_inspection(assertion, tmp_path):
    source = "The inspector looks at the returned pump to ensure that the seal is intact."
    equivalent = "To ensure that the seal is intact, the inspector looks at the returned pump."
    output = tmp_path / "result.txt"
    verified = lib.remove_text_invisible(
        source, output, rewriter=lambda _: equivalent, rewrite_validator=lib.verify_text_rewrite_facts
    )
    assert verified.cleaned_text == equivalent
    with pytest.raises(RuntimeError, match="validator"):
        lib.remove_text_invisible(
            source, output, rewriter=lambda _: assertion, rewrite_validator=lib.verify_text_rewrite_facts
        )
    assert output.read_bytes() == equivalent.encode()


@pytest.mark.parametrize(
    "inspection",
    ["check the pump's functionality only", "focus solely on checking the pump's functionality"],
)
def test_native_validator_keeps_a_functionality_only_check_separate_from_appearance(inspection):
    source = (
        "Alternatively, the inspector may opt to check the pump's functionality only, "
        "focusing solely on its ability to circulate water."
    )
    equivalent = (
        "Alternatively, the inspector may choose to check only the pump's functionality, "
        "focusing solely on its ability to circulate water."
    )
    changed = (
        f"Alternatively, the inspector may opt to {inspection}, "
        "ensuring that it meets the expected standards of appearance "
        "by focusing solely on its ability to circulate water."
    )
    expressly_excluded = equivalent.replace(
        "focusing solely", "without verifying that it meets the expected standards of appearance and focusing solely"
    )
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib._changes_verification_scope(source, expressly_excluded)
    assert not lib.verify_text_rewrite_facts(source, changed)


def test_native_validator_preserves_the_direction_of_a_standards_claim():
    source = "This means that the repaired press should run smoothly, meeting the workshop's standards for daily use."
    equivalent = source.replace(", meeting", ", thereby meeting")
    reversed_claim = "Meeting the workshop's standards for daily use means that the repaired press should run smoothly."
    unmatched = "Meeting the museum's standards for daily use means that the repaired press should run smoothly."
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib._changes_verification_scope(source, unmatched)
    assert not lib.verify_text_rewrite_facts(source, reversed_claim)


def test_native_validator_keeps_the_inspection_with_the_stage_manager():
    source = "Before a rehearsal, a theatre stage manager conducts a thorough check of a repaired costume cart."
    equivalent = "The stage manager conducts a thorough inspection of the repaired costume cart before a rehearsal."
    changed = equivalent.replace("The stage manager", "The director's stage assistant")
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)


def test_native_validator_keeps_repair_confidence_attached_to_the_stage_manager():
    source = (
        "A successful check not only ensures that the trolley is ready for use, "
        "but also builds trust and confidence in the stage manager's ability to handle the necessary repairs."
    )
    equivalent = (
        "Not only does a successful check ensure that the trolley is ready for use, "
        "but it also builds trust and confidence in the stage manager's ability to carry out the necessary repairs."
    )
    changed = (
        "A successful inspection not only ensures that trolley is ready for use "
        "but also reinforces trust and confidence in the stage director's ability to perform necessary repairs."
    )
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)


def test_native_validator_retains_explicit_capability_in_a_contrast():
    source = "The hatch can still close, but the catch is loose and the hatch is no longer secure."
    equivalent = "Although the hatch can still close, the catch is loose and the hatch is no longer secure."
    changed = equivalent.replace("can still close", "still closes")
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)


@pytest.mark.parametrize(
    "changed",
    [
        "A gauge checks for pressure stability to ensure the valve is closed.",
        "A gauge is employed to check for pressure stability, ensuring the valve remains closed.",
    ],
)
def test_native_validator_keeps_a_tool_check_distinct_from_its_outcome(changed):
    source = "A gauge is used to check for pressure stability and ensures the valve is closed."
    equivalent = "Using a gauge to check for pressure stability ensures that the valve is closed."
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)


@pytest.mark.parametrize(
    ("source", "equivalent", "changed"),
    [
        (
            "This involves checking for corrosion on the coupling, which may affect its strength.",
            "Checking for corrosion on the coupling, which may affect its strength, is involved.",
            "Its strength may be affected by corrosion on the coupling, which involves checking.",
        ),
        (
            "This involves checking for corrosion on the coupling, which may affect its strength.",
            "Checking for corrosion on the coupling, which may affect its strength, is involved.",
            "Corrosion on the coupling, which may affect its strength, involves checking.",
        ),
        (
            "The procedure involves the technician and protective gloves, which are necessary for safe handling.",
            "Protective gloves, which are necessary for safe handling, are used by the technician in the procedure.",
            "It is necessary for safe handling that the procedure involves the technician and protective gloves.",
        ),
        (
            "This reserve pump is essential for the system, providing a water supply should the main pump fail.",
            "Providing a water supply should the main pump fail, this reserve pump is essential for the system.",
            "Should the main pump fail, this reserve pump provides a water supply and is essential for the system.",
        ),
        (
            "The site conditions are conducive to detailed observations, with all instruments present.",
            "With all instruments present, the site conditions are conducive to detailed observations.",
            "Detailed observations are made possible by the site conditions, given that all instruments are present.",
        ),
        (
            "The site conditions are conducive to detailed observations, with all instruments present.",
            "With all instruments present, the site conditions are conducive to detailed observations.",
            "Since all instruments are present, the site conditions are conducive to detailed observations.",
        ),
        (
            "This change ensures the passage remains safe and accessible for all visitors.",
            "The passage remains safe and accessible for all visitors because of this change.",
            "This change ensures that all visitors find the passage safe and accessible.",
        ),
        (
            "The librarian prepares the reading kits, which are then distributed to the workshop leaders.",
            "The librarian prepares the reading kits, and they are then distributed to the workshop leaders.",
            "The librarian prepares the reading kits for distribution to the workshop leaders.",
        ),
        (
            "The coordinator must also be aware of practical conditions, such as packages that may need tracing.",
            "Practical conditions that the coordinator must also be aware of include packages that may need tracing.",
            "The coordinator must also monitor practical conditions, such as packages that may need tracing.",
        ),
        (
            "The coordinator must also be aware of practical conditions, such as parcels that may have arrived late.",
            "Practical conditions that the coordinator must also be aware of include parcels that "
            "might have arrived late.",
            "The coordinator must also be aware of practical conditions, such as parcels that arrived late.",
        ),
        (
            "The clerk must also be aware of practical conditions, such as any changes in the schedule "
            "or any items that may have arrived late.",
            "Practical conditions that the clerk must also be aware of include any changes in the schedule "
            "or any items that may have arrived late.",
            "The clerk must also be aware of practical conditions, such as changes in schedule "
            "or items that arrived late.",
        ),
        (
            "The clerk must double-check the badges to ensure that every visitor is listed.",
            "To ensure that every visitor is listed, the clerk must check the badges again.",
            "The clerk must verify the badges to confirm that every visitor is listed.",
        ),
    ],
    ids=[
        "passive-inspection-target",
        "fronted-inspection-target",
        "relative-necessity",
        "conditional-benefit",
        "conducive-versus-enabling",
        "accompanying-context-versus-cause",
        "continued-state-versus-perception",
        "distribution-versus-purpose",
        "awareness-versus-monitoring",
        "uncertain-practical-condition",
        "uncertain-condition-with-determiner-change",
        "required-second-check",
    ],
)
def test_native_validator_preserves_clause_scope(source, equivalent, changed):
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, changed)


def test_custom_validator_rejection_preserves_existing_destination(tmp_path):
    output = tmp_path / "out.txt"
    output.write_text("Previous result.")
    with pytest.raises(RuntimeError, match="validator"):
        lib.remove_text_invisible(
            "Visitors used the room.",
            output,
            rewriter=lambda _: "Tourists used the room.",
            rewrite_validator=lambda _source, candidate: "Tourists" not in candidate,
        )
    assert output.read_text() == "Previous result."


def test_partial_processing_counts_validator_rejections():
    source = "Visitors used the room.\n\nReaders borrowed books."
    result = lib.remove_text_invisible(
        source,
        rewriter=lambda p: p.replace("Visitors", "Tourists").replace("borrowed", "rented"),
        rewrite_validator=lambda _source, candidate: "Tourists" not in candidate,
        allow_partial=True,
    )
    assert result.cleaned_text == "Visitors used the room.\n\nReaders rented books."
    assert result.retained_prose_spans == 1
    assert result.token_watermark_action == "partial_regeneration"


@pytest.mark.parametrize("verdict", ["false", {"equivalent": False}, 1, None])
def test_validator_requires_a_real_boolean(verdict, tmp_path):
    output = tmp_path / "out.txt"
    with pytest.raises(TypeError, match="bool"):
        lib.remove_text_invisible(
            "Visitors used the room.",
            output,
            rewriter=lambda _: "Tourists used the room.",
            rewrite_validator=lambda *_: verdict,
            allow_partial=True,
        )
    assert not output.exists()


def test_combined_pipeline_forwards_the_validator():
    with pytest.raises(RuntimeError, match="validator"):
        lib.remove_text_all(
            "Visitors used the room.",
            include_invisible=True,
            rewriter=lambda _: "Tourists used the room.",
            rewrite_validator=lambda *_: False,
        )


def test_validator_requires_regeneration_in_combined_pipeline(tmp_path):
    output = tmp_path / "out.txt"
    with pytest.raises(ValueError, match="include_invisible"):
        lib.remove_text_all("Some text.", output, rewrite_validator=lambda *_: True)
    assert not output.exists()


def test_local_factory_retries_after_validator_rejection(monkeypatch):
    import sys

    candidates = iter(["Tourists used the reading room.", "The reading room was used by visitors."])
    seen = []

    class Encoding(dict):
        def to(self, _):
            return self

    tokenizer = SimpleNamespace(
        eos_token_id=0,
        apply_chat_template=lambda *_a, **_k: "prompt",
        decode=lambda *_a, **_k: next(candidates),
    )

    class Tokenizer:
        eos_token_id = tokenizer.eos_token_id
        apply_chat_template = staticmethod(tokenizer.apply_chat_template)
        decode = staticmethod(tokenizer.decode)

        def __call__(self, *_a, **_k):
            return Encoding(input_ids=SimpleNamespace(shape=(1, 3)))

    model = SimpleNamespace(generate=lambda **_: [[1, 2, 3, 4]])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda _: None, no_grad=nullcontext))
    monkeypatch.setattr(lib, "_load_local_rewriter_runtime", lambda *_: (Tokenizer(), model, "cpu"))

    def validator(source, candidate):
        seen.append((source, candidate))
        return "Tourists" not in candidate

    rewrite = lib._build_local_lm_rewriter(validator=validator)
    assert rewrite("Visitors used the reading room.") == "The reading room was used by visitors."
    assert len(seen) == 2
    assert all(source == "Visitors used the reading room." for source, _ in seen)


def test_validator_observes_real_protected_text_without_internal_placeholders():
    source = "Explain `value = 12` precisely."
    seen = []

    def validator(before, after):
        seen.append((before, after))
        return True

    result = lib.remove_text_invisible(
        source,
        rewriter=lambda p: p.replace("Explain", "Describe"),
        rewrite_validator=validator,
    )
    assert result.cleaned_text == "Describe `value = 12` precisely."
    assert seen == [(source, result.cleaned_text)]


def test_locked_content_containing_reserved_token_strings_survives():
    source = "Explain `[[RAIW_SPAN_1]]` and `value` precisely."
    result = lib.remove_text_invisible(source, rewriter=lambda p: p.replace("Explain", "Describe"))
    assert result.cleaned_text == source.replace("Explain", "Describe")


def test_literal_placeholder_ids_remain_literal_in_validator_inputs():
    source = "Explain [[RAIW_SPAN_0]] and `value` precisely."
    seen = []

    def validator(before, after):
        seen.append((before, after))
        return True

    result = lib.remove_text_invisible(
        source,
        rewriter=lambda p: p.replace("Explain", "Describe"),
        rewrite_validator=validator,
    )
    assert result.cleaned_text == source.replace("Explain", "Describe")
    assert seen == [(source, result.cleaned_text)]


def test_custom_rewriter_retries_when_the_validator_rejects_first_candidate():
    candidates = iter(["Tourists used the room.", "The room was used by visitors."])
    result = lib.remove_text_invisible(
        "Visitors used the room.",
        rewriter=lambda _: next(candidates),
        rewrite_validator=lambda _source, candidate: "Tourists" not in candidate,
    )
    assert result.cleaned_text == "The room was used by visitors."


def test_fact_mask_does_not_parse_literal_placeholder_ids_as_integers():
    literal = "[[RAIW_SPAN_" + "9" * 5000 + "]]"
    source = "We shipped 12 crates. " + literal
    masked, replacements = lib._mask_local_rewrite_facts(source)
    restored = masked
    for token, value in replacements.items():
        restored = restored.replace(token, value)
    assert restored == source
    assert literal not in replacements


@pytest.mark.parametrize("source", ["Original prose.", "Use `safe()` carefully."])
def test_empty_custom_rewrites_never_delete_prose(source, tmp_path):
    output = tmp_path / "out.txt"
    output.write_text("Previous result.")

    def rewrite(passage):
        return "A changed paragraph." if "[[RAIW_SPAN_" in passage else ""

    with pytest.raises(RuntimeError, match="empty"):
        lib.remove_text_invisible(source, output, rewriter=rewrite)
    assert output.read_text() == "Previous result."


def test_custom_validator_retries_an_echo_without_approving_it():
    candidates = iter(["Visitors used the room.", "The room was used by visitors."])
    seen = []

    def validator(source, candidate):
        seen.append(candidate)
        return True

    result = lib.remove_text_invisible(
        "Visitors used the room.",
        rewriter=lambda _: next(candidates),
        rewrite_validator=validator,
    )
    assert result.cleaned_text == "The room was used by visitors."
    assert seen == [result.cleaned_text]


def test_document_rewriter_and_validator_use_protected_assembly(tmp_path):
    source = "Visitors used the room.\r\n\r\n`value = 12`\r\n\r\nVisitors used the room."
    draft = "Staff used the room.\r\n\r\n`value = 12`\r\n\r\nGuests used the room."
    output = tmp_path / "output.txt"
    seen = []

    def rewrite(passages):
        assert passages == ("Visitors used the room.", "Visitors used the room.")
        return ["Staff used the room.", "Guests used the room."]

    def validate(before, after):
        seen.append((before, after))
        return True

    result = lib.remove_text_invisible(source, output, document_rewriter=rewrite, document_validator=validate)
    assert result.cleaned_text == draft
    assert result.rewritten_spans == 2
    assert result.locked_spans == 1
    assert output.read_bytes() == draft.encode()
    assert seen == [(source, draft)]


@pytest.mark.parametrize("result", [[], ["A new paragraph.", "Extra."], [" "], ["Use `different`."], "New text."])
def test_document_rewriter_rejects_invalid_output_before_writing(tmp_path, result):
    output = tmp_path / "output.txt"
    output.write_text("Previous output.")
    with pytest.raises(RuntimeError):
        lib.remove_text_invisible("Old text.", output, document_rewriter=lambda _: result)
    assert output.read_text() == "Previous output."


def test_combined_document_validator_veto_is_transactional(tmp_path):
    output = tmp_path / "output.txt"
    output.write_text("Previous output.")
    with pytest.raises(RuntimeError, match="document_validator"):
        lib.remove_text_all(
            "Visitors used the room.",
            output,
            include_invisible=True,
            document_rewriter=lambda _: ("Guests used the room.",),
            document_validator=lambda *_: False,
        )
    assert output.read_text() == "Previous output."


def test_document_rewriter_reports_explicitly_retained_prose():
    result = lib.remove_text_invisible(
        "Visitors used the room.\n\nReaders borrowed books.",
        document_rewriter=lambda _: ("Guests used the room.", "Readers borrowed books."),
    )
    assert result.rewritten_spans == result.retained_prose_spans == 1
    assert result.token_watermark_action == "partial_regeneration"


def test_document_veto_applies_to_passage_rewrites_with_partial_enabled(tmp_path):
    output = tmp_path / "output.txt"
    source = "Visitors used the room.\n\nReaders borrowed books."
    seen = []

    def validate(before, after):
        seen.append((before, after))
        return False

    with pytest.raises(RuntimeError, match="document_validator"):
        lib.remove_text_invisible(
            source,
            output,
            rewriter=lambda text: f"Yesterday, {text.lower()}",
            allow_partial=True,
            document_validator=validate,
        )
    assert not output.exists()
    assert seen == [(source, "Yesterday, visitors used the room.\n\nYesterday, readers borrowed books.")]


def test_document_callbacks_skip_protected_only_input():
    def unexpected(*_):
        pytest.fail("Protected-only input must not invoke either document callback")

    result = lib.remove_text_invisible(
        "`value = 12`",
        document_rewriter=unexpected,
        document_validator=unexpected,
    )
    assert result.cleaned_text == "`value = 12`"
    assert result.token_watermark_action == "no_prose_spans"


@pytest.mark.parametrize("accept_draft", [True, False])
def test_document_repair_rechecks_complete_document_before_writing(tmp_path, accept_draft):
    source = "Visitors used the room.\r\n\r\n`value = 12`\r\n\r\nReaders borrowed books."
    draft = "Staff used the room.\r\n\r\n`value = 12`\r\n\r\nReaders borrowed books."
    repaired = "Guests used the room.\r\n\r\n`value = 12`\r\n\r\nReaders borrowed books."
    output = tmp_path / "output.txt"
    calls = []

    def validate(before, after):
        assert before == source
        assert not output.exists()
        calls.append(after)
        return accept_draft or after == repaired

    def repair(original, rejected):
        assert calls == [draft]
        assert original == ("Visitors used the room.", "Readers borrowed books.")
        assert rejected == ("Staff used the room.", original[1])
        return ("Guests used the room.", original[1])

    result = lib.remove_text_all(
        source,
        output,
        include_invisible=True,
        document_rewriter=lambda prose: ("Staff used the room.", prose[1]),
        document_validator=validate,
        document_repairer=repair,
    )
    expected = draft if accept_draft else repaired
    assert calls == ([draft] if accept_draft else [draft, repaired])
    assert result.cleaned_text == expected
    assert output.read_bytes() == expected.encode()


@pytest.mark.parametrize(
    ("repair_result", "reviews", "message"),
    [
        (None, 1, "document_validator"),
        (("Draft text.",), 1, "rejected draft"),
        (("Repaired text.",), 2, "document_validator"),
        (("New `code`.",), 1, "protected text structure"),
        ((), 1, "one replacement"),
    ],
)
def test_document_repair_refusal_preserves_destination(tmp_path, repair_result, reviews, message):
    output = tmp_path / "output.txt"
    output.write_bytes(b"Previous output.\r\n")
    reviewed = []
    repaired = []

    def validate(_, candidate):
        reviewed.append(candidate)
        return False

    def repair(*args):
        repaired.append(args)
        return repair_result

    with pytest.raises(RuntimeError, match=message):
        lib.remove_text_invisible(
            "Old text.",
            output,
            document_rewriter=lambda _: ("Draft text.",),
            document_validator=validate,
            document_repairer=repair,
            allow_partial=True,
        )
    assert len(repaired) == 1
    assert len(reviewed) == reviews
    assert output.read_bytes() == b"Previous output.\r\n"


@pytest.mark.parametrize("missing", ["document_rewriter", "document_validator"])
def test_document_repair_requires_rewriter_and_validator(missing):
    callbacks = {
        "document_rewriter": lambda _: ("Guests used the room.",),
        "document_validator": lambda *_: False,
    }
    del callbacks[missing]
    with pytest.raises(ValueError, match=missing):
        lib.remove_text_invisible("Visitors used the room.", document_repairer=lambda *_: None, **callbacks)


@pytest.mark.parametrize(
    ("source", "equivalent", "distorted"),
    [
        (
            "To the east of the public library, a group of gardeners gathered.",
            "East of the public library, the gardeners assembled.",
            "In the eastern section of the public library, the gardeners assembled.",
        ),
        (
            "West of the stone bridge, the marchers met.",
            "To the west of the stone bridge, the marchers gathered.",
            "East of the stone bridge, the marchers gathered.",
        ),
        (
            "The weather conditions would eliminate the glare.",
            "The weather factors would eradicate the glare.",
            "The weather factors would diminish the glare.",
        ),
        (
            "The cooling treatment could reduce the vibration.",
            "The cooling treatment could lessen the vibration.",
            "The cooling treatment could eliminate the vibration.",
        ),
    ],
)
def test_native_validator_keeps_bound_place_and_strength(source, equivalent, distorted):
    assert lib.verify_text_rewrite_facts(source, equivalent)
    assert not lib.verify_text_rewrite_facts(source, distorted)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "West of the stone bridge, the marchers gathered.",
            "East of the stone bridge, the cyclists assembled.",
        ),
        (
            "West of the stone bridge, the marchers gathered.",
            "East of the wooden bridge, the marchers assembled.",
        ),
        (
            "West of the stone bridge, the marchers gathered.",
            "West of the stone bridge, the marchers gathered. East of the stone bridge, the marchers assembled later.",
        ),
        (
            "The cooling treatment would eliminate the vibration.",
            "The cleaning treatment would reduce the vibration.",
        ),
        (
            "The chemical conditions would eliminate the odor.",
            "The chemical elements would reduce the odor.",
        ),
        (
            "The cooling treatment could eliminate its vibration.",
            "The cooling treatment could reduce their vibration.",
        ),
    ],
)
def test_place_and_strength_comparison_leaves_unmatched_claims_unresolved(source, candidate):
    assert lib.verify_text_rewrite_facts(source, candidate)


def test_explicit_effect_strength_leaves_qualified_reduction_unresolved():
    source = "The weather conditions would eliminate the glare."
    equivalent = "The weather factors would reduce the glare to zero."
    assert not lib._changes_explicit_effect_strength(source, equivalent)
