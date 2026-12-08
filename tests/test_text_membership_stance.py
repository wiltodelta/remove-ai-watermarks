"""Selected literal membership statements must not become critical stances."""

import pytest

from remove_ai_watermarks import text as lib


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("This blog is part of Transforming Manufacturing.", "The blog is critical of Transforming Manufacturing."),
        ("The publication is part of the collection.", "The publication is critical of the collection."),
        ("The blog is critical of the series.", "The blog is part of the series."),
        (
            "Visitors read it.\nThis blog is part of the series.",
            "Visitors read it.\nThe blog is critical of the series.",
        ),
        (
            "The newsletter is part of the network; staff edit it.",
            "The newsletter is critical of the network; staff edit it.",
        ),
        ("The publication was part of the collection.", "The publication was critical of the collection."),
        (
            "I linked it above\nThe blog is part of the series.",
            "I listed it above The blog is critical of the series.",
        ),
    ],
)
def test_matching_literal_membership_and_stance_changes_are_rejected(source: str, candidate: str) -> None:
    assert not lib.verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("This blog is part of the series.", "The blog is a member of the series."),
        ("The publication is part of the collection.", "The publication is an important part of the collection."),
        ("The blog is critical of the series.", "The blog is critical of this series."),
        ("The blog is critical of the collection.", "The blog is strongly critical of the collection."),
        ("The blog is part of the network.", "The column is critical of the network."),
        ("The blog is part of the network.", "The blog is critical of the committee."),
        ("The blog is part of the series. The blog is critical of the series.", "The blog is critical of the series."),
        ("The blog might be part of the series.", "The blog is critical of the series."),
        ("The blog is not part of the series.", "The blog is not critical of the series."),
    ],
)
def test_preserved_or_unresolved_frames_are_not_rejected(source: str, candidate: str) -> None:
    # Different descriptions, mixed claims and unsupported grammar are unresolved,
    # not a claim that these pairs all preserve meaning.
    assert lib.verify_text_rewrite_facts(source, candidate)


def test_shared_candidate_guard_rejects_membership_replaced_by_stance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lib, "_preserves_rewrite_language", lambda *_args: True)
    source = "This blog is part of Transforming Manufacturing."
    candidate = "The blog is critical of Transforming Manufacturing."
    assert lib._guard_local_rewrite_candidate(source, source, {}, candidate, None) is None


@pytest.mark.parametrize(
    "exhaustive",
    [
        "The group consisted of Sarah, John, and Emily.",
        "The group consisted of members from the sewing club: Sarah, John, and Emily.",
        "The sewing club\u2019s members, Sarah, John, and Emily, comprised the group.",
    ],
)
def test_selected_members_cannot_become_the_entire_roster(exhaustive: str) -> None:
    source = "The group included members from the sewing club: Sarah, John, and Emily."
    assert not lib.verify_text_rewrite_facts(source, exhaustive)
    assert not lib.verify_text_rewrite_facts(exhaustive, source)


def test_group_roster_keeps_equivalent_or_unmatched_scopes() -> None:
    source = "The group included members from the sewing club: Sarah, John, and Emily."
    assert lib.verify_text_rewrite_facts(
        source, "Sarah, John, and Emily, members of the sewing club, were among the members of the group."
    )
    assert lib.verify_text_rewrite_facts(source, "The team consisted of Sarah, John, and Emily.")
    mixed = source + " The group consisted of Sarah, John, and Emily."
    assert lib.verify_text_rewrite_facts(mixed, "The group consisted of Sarah, John, and Emily.")


def test_maritime_officers_and_deckhands_do_not_become_an_exhaustive_roster() -> None:
    source = "This crew includes Harbor Master, Chief Mate, and a team of deckhands."
    changed = "Comprising this crew are the Harbor Master, Chief Mate, and several deckhands."
    faithful = "Among the crew are the Harbor Master, Chief Mate, and a team of deckhands."
    assert lib.verify_text_rewrite_facts(source, faithful)
    assert not lib.verify_text_rewrite_facts(source, changed)
    assert not lib.verify_text_rewrite_facts(changed, source)


def test_maritime_roster_scope_follows_an_adjacent_reference_to_the_crew() -> None:
    introduction = "A harbor crew, guided by the Harbor Master, surveys a chain of buoys. "
    names = "the Harbor Master, Chief Mate, and a team of deckhands."
    source = introduction + "This crew includes " + names
    faithful = introduction + "This group includes " + names
    changed = introduction + "This group consists of " + names
    unrelated = "A delegation arrives. This group consists of " + names

    assert lib.verify_text_rewrite_facts(source, faithful)
    assert lib.verify_text_rewrite_facts(source, introduction + unrelated)
    assert not lib.verify_text_rewrite_facts(source, changed)
    assert not lib.verify_text_rewrite_facts(faithful, changed)
    assert not lib.verify_text_rewrite_facts(changed, source)
