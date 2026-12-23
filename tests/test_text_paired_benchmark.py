"""Paired accounting counts refusals and binds reviews and scores to exact text."""

import json

import pytest

from scripts import benchmark_text_apple as apple
from scripts import benchmark_text_kgw_receipts as kgw_receipts
from scripts import benchmark_text_kgw_sources as kgw_sources
from scripts import benchmark_text_local_repair as local_repair
from scripts import benchmark_text_pairs as bench
from scripts import benchmark_text_rank as rank
from scripts import benchmark_text_threefry_receipts as threefry_receipts


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_offline_rank_preserves_source_layout_and_rejects_quantity_changes():
    original = "The technician checks 12 valves."
    paraphrase = "The technician inspects 12 valves."
    changed = "The technician inspects 20 valves."
    protected = "\r\n\r\n```text\r\n0123\r\n```\r\n"
    source = original + protected

    selected = rank._select(source, [[original, changed, paraphrase]], lambda value: tuple(map(ord, value)))

    assert selected["output"] == paraphrase + protected
    assert selected["eligible"] == 2
    assert selected["retained"] == 0
    assert rank._select(source, [[changed]], lambda value: tuple(map(ord, value)))["output"] is None


@pytest.mark.parametrize("first_admitted", [False, True])
def test_offline_rank_can_favor_shorter_contiguous_source_runs(first_admitted):
    source = "The crew checks the valves."
    isolated = "The crew inspects the valves."
    distributed = "The crew examines the valves."
    tokens = {
        source: (1, 2, 3, 4, 5, 6, 7, 8),
        isolated: (1, 2, 3, 4, 5, 20, 21, 22),
        distributed: (1, 2, 3, 4, 23, 5, 6, 7, 8),
    }
    options = [[isolated, distributed]]

    default = rank._select(source, options, tokens.__getitem__, first_admitted=first_admitted)
    clustered = rank._select(source, options, tokens.__getitem__, first_admitted=first_admitted, retained_run_width=2)

    assert default["output"] == isolated
    assert clustered["output"] == distributed


@pytest.mark.parametrize("first_admitted", [False, True])
@pytest.mark.parametrize(
    "copied",
    ["The clerk closes the window.", "“THE CLERK CLOSES THE WINDOW.”", "Original: The clerk closes the window."],
)
def test_offline_rank_rejects_copied_source_sentences_in_other_slots(first_admitted, copied):
    original = ["The clerk arranges the chairs.", "The clerk closes the window."]
    source = " ".join(original)
    rewritten = "The clerk shuts the window."
    draft = [copied, rewritten]
    options = [[original[0], copied], [rewritten]]

    selected = rank._select(
        source, options, lambda value: tuple(map(ord, value)), first_admitted=first_admitted, drafts=[draft]
    )

    assert selected["output"] == f"{original[0]} {rewritten}"
    assert selected["retained"] == 1


def test_first_admitted_rank_checks_lower_candidates_after_document_veto(monkeypatch):
    sentence = "The technician checks the valves."
    candidate = "The technician inspects the valves."
    source = sentence + " The report is ready."
    options = [[sentence, candidate], ["The report is available."]]
    verify = rank.text.verify_text_rewrite_facts

    def reject_at_document_level(before, after):
        return not (before == source and candidate in after) and verify(before, after)

    monkeypatch.setattr(rank.text, "verify_text_rewrite_facts", reject_at_document_level)

    def encode(value):
        return tuple(map(ord, value))

    exhaustive = rank._select(source, options, encode)
    first = rank._select(source, options, encode, first_admitted=True)

    assert first["output"] == exhaustive["output"] == sentence + " The report is available."
    assert first["checked"] == 2
    assert exhaustive["eligible"] == 1


def test_rank_prefers_aligned_draft_without_adding_its_unadmitted_options():
    source = "The crew checks the valves. The crew files the report."
    preferred = "The crew inspects the valves. The crew archives the report."
    draft = ["The crew inspects the valves.", "The crew archives the report."]
    options = [[draft[0], "The crew examines the valves."], [draft[1], "The crew stores the report."]]

    def encode(value):
        return tuple(range(8)) if value in {source, preferred} else tuple(range(8, 16))

    assert rank._select(source, options, encode)["output"] != preferred
    selected = rank._select(
        source,
        options,
        encode,
        first_admitted=True,
        drafts=[draft, ["The crew destroys the valves.", "The crew destroys the report."]],
    )
    assert selected["output"] == preferred
    assert selected["draft_matches"] == 2


def test_first_admitted_rank_skips_scoring_unneeded_lower_ranked_vectors():
    original = ["The crew checks the valves.", "The crew files the report."]
    draft = ["The crew inspects the valves.", "The crew archives the report."]
    options = [[original[0], draft[0]], [original[1], draft[1], "The crew stores the report."]]
    source = " ".join(original)
    encoded = []

    def encode(value):
        encoded.append(value)
        return tuple(map(ord, value))

    selected = rank._select(source, options, encode, first_admitted=True, drafts=[draft])

    assert selected["output"] == " ".join(draft)
    assert encoded == [source, selected["output"]]


@pytest.mark.parametrize("support", ["complete", "missing_option", "copied_slot", "document_veto"])
@pytest.mark.parametrize("first_admitted", [False, True])
def test_complete_draft_priority_requires_full_native_admission(monkeypatch, support, first_admitted):
    original = ["The crew checks the valves.", "The crew files the report."]
    draft = ["The crew inspects the valves.", "The crew archives the report."]
    novel = ["The crew examines the valves.", "The crew stores the report."]
    source, supported, window_first = (" ".join(sentences) for sentences in (original, draft, novel))
    options = [[original[0], draft[0], novel[0]], [draft[1], novel[1]]]
    if support == "missing_option":
        options[1].remove(draft[1])
    if support == "copied_slot":
        draft[0] = original[0]
    if support == "document_veto":
        verify = rank.text.verify_text_rewrite_facts
        monkeypatch.setattr(
            rank.text,
            "verify_text_rewrite_facts",
            lambda before, after: (before, after) != (source, supported) and verify(before, after),
        )

    def encode(value):
        return tuple(range(8, 16)) if value == window_first else tuple(range(8))

    selected = rank._select(
        source, options, encode, first_admitted=first_admitted, drafts=[draft], complete_draft_only=True
    )

    assert selected["output"] == (supported if support == "complete" else window_first)


@pytest.fixture
def inputs(tmp_path):
    arms = ["strict", "repair", "copy"]
    pair = {
        "id": "pair-1",
        "detector": "kgw-config-1",
        "marked": {
            "source": "The marked source.\r\n",
            "outputs": dict(zip(arms, [None, "Faithful paraphrase.", "The marked source.\r\n"], strict=True)),
        },
        "clean": {
            "source": "Clean control.",
            "outputs": dict(zip(arms, ["False positive.", "Faithful paraphrase.", None], strict=True)),
        },
    }
    manifest = write(tmp_path / "input.json", {"arms": arms, "detectors": {"kgw-config-1": 120}, "pairs": [pair]})
    observations = [
        {"detector": "kgw-config-1", "sha256": bench.text_digest(value), "detected": positive, "positions": 140}
        for value, positive in (
            ("The marked source.\r\n", True),
            ("Clean control.", False),
            ("Faithful paraphrase.", False),
            ("False positive.", True),
        )
    ]
    detections = write(tmp_path / "detections.json", observations)
    run = tmp_path / "run"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    assert len(packet) == 1
    assert set(packet[0]) == {"id", "source", "candidate"}
    assert packet[0]["source"] == pair["marked"]["source"]
    reviews = write(tmp_path / "reviews.json", {packet[0]["id"]: {"faithful": True, "reason": "Same facts."}})
    bench.seal(run, reviews)
    return manifest, run, reviews, detections


def test_paired_comparison_counts_every_attempt(inputs):
    report = bench.score(*inputs, baseline="strict")
    groups = {(row["side"], row["arm"]): row for row in report["groups"]}
    assert groups["marked", "strict"]["refused"] == 1
    assert groups["marked", "copy"]["unchanged"] == 1
    assert groups["marked", "repair"]["joint"] == 1
    assert groups["clean", "strict"]["detector_positive"] == 1
    assert "joint" not in groups["clean", "repair"]
    assert all(row["n"] == 1 for row in groups.values())
    paired = next(row for row in report["paired"] if row["arm"] == "repair")
    assert (paired["wins"], paired["losses"], paired["n"], paired["p_value"]) == (1, 0, 1, 1.0)


def test_symmetric_comparison_reviews_changed_clean_and_derives_retention_for_every_arm(inputs):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["comparison_protocol"] = "symmetric-v1"
    marked = data["pairs"][0]["marked"]
    clean = data["pairs"][0]["clean"]
    shared = "The locked cabinet stays closed."
    marked["source"] = f"Original opening. {shared}\n\n```\nSame code.\n```"
    outputs = {
        "strict": f"First paraphrase. {shared}\n\n```\nSame code.\n```",
        "repair": f"Second paraphrase. {shared}\n\n```\nSame code.\n```",
        "copy": marked["source"],
    }
    marked["outputs"] = outputs
    marked["retained_prose"] = {"strict": [shared, "Same code."]}
    write(manifest, data)
    run = manifest.parent / "symmetric"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    assert len(packet) == 4
    assert all(row.keys() == {"id", "source", "candidate"} for row in packet)
    write(
        reviews,
        {
            row["id"]: {"faithful": row["candidate"] != "False positive.", "reason": "Fidelity review."}
            for row in packet
            if row["source"] != clean["source"]
        },
    )
    with pytest.raises(ValueError, match="label each blind pair"):
        bench.seal(run, reviews)
    write(
        reviews,
        {
            row["id"]: {"faithful": row["candidate"] != "False positive.", "reason": "Fidelity review."}
            for row in packet
        },
    )
    bench.seal(run, reviews)
    observations = json.loads(detections.read_bytes())
    observations[0]["sha256"] = bench.text_digest(marked["source"])
    observations += [{**observations[2], "sha256": bench.text_digest(outputs[arm])} for arm in ("strict", "repair")]
    write(detections, observations)
    with pytest.raises(ValueError, match="Missing 1 detector receipt"):
        bench.score(manifest, run, reviews, detections, baseline="strict")
    observations += [{**observations[2], "sha256": bench.text_digest(shared), "positions": 5}]
    write(detections, observations)
    result = bench.score(manifest, run, reviews, detections, baseline="strict")
    assert result["comparison_protocol"] == "symmetric-v1"
    groups = {(row["side"], row["arm"]): row for row in result["groups"]}
    for arm in ("strict", "repair"):
        marked_group = groups["marked", arm]
        assert marked_group["partial_unverified"] == marked_group["faithful"] == 1
        assert marked_group["joint"] == 0
    assert groups["clean", "strict"]["unfaithful"] == groups["clean", "strict"]["reviewed"] == 1
    assert groups["clean", "repair"]["faithful"] == groups["clean", "repair"]["reviewed"] == 1
    assert groups["clean", "copy"]["reviewed"] == 0
    assert all("joint" not in row for row in result["results"] if row["side"] == "clean")


def test_baseline_can_be_added_to_one_arm_without_relaxing_comparison(inputs):
    manifest, *_ = inputs
    data = json.loads(manifest.read_bytes())
    data["arms"] = ["strict"]
    for pair in data["pairs"]:
        for side in bench.SIDES:
            pair[side]["outputs"] = {"strict": pair[side]["outputs"]["strict"]}
    write(manifest, data)
    arms, _, trials, _ = bench._manifest(manifest, minimum_arms=1)
    assert arms == ["strict"]
    assert len(trials) == 2
    with pytest.raises(ValueError, match="requires at least 2"):
        bench.bind(manifest, manifest.parent / "single-arm")


@pytest.mark.parametrize(
    ("protocol", "candidate", "is_retained"),
    [
        ("symmetric-v1", "The “marked” source.\r\n", False),
        ("symmetric-v2", "The “marked” source.\r\n", True),
        ("symmetric-v2", "The “Marked”  source.\r\n", False),
        ("symmetric-v3", "The “marked” source.\r\n", True),
        ("symmetric-v3", "The “Marked”  source.\r\n", True),
        ("symmetric-v3", "Original: The marked source.", False),
        ("symmetric-v4", "Original: The marked source.", True),
        ("symmetric-v4", "VERSION 2 : “The  marked source.”\r\n", True),
        ("symmetric-v4", "Original: A different sentence.", False),
    ],
)
def test_symmetric_retention_protocols(inputs, protocol, candidate, is_retained):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["comparison_protocol"] = protocol
    data["pairs"][0]["marked"]["outputs"]["repair"] = candidate
    write(manifest, data)
    observations = [
        r for r in json.loads(detections.read_bytes()) if r["sha256"] != bench.text_digest("Faithful paraphrase.")
    ]
    additional = [(candidate, 140), ("Faithful paraphrase.", 140)]
    if is_retained:
        additional.append(("The marked source.", 4))
    for value, positions in additional:
        observations.append(
            {"detector": "kgw-config-1", "sha256": bench.text_digest(value), "detected": False, "positions": positions}
        )
    write(detections, observations)
    run = manifest.parent / "quote-aware"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    write(reviews, {r["id"]: {"faithful": True, "reason": "The factual statements match."} for r in packet})
    bench.seal(run, reviews)
    report = bench.score(manifest, run, reviews, detections, baseline="strict")
    assert report["comparison_protocol"] == protocol
    row = next(r for r in report["results"] if (r["side"], r["arm"]) == ("marked", "repair"))
    assert row["candidate"]["sha256"] == bench.text_digest(candidate)
    if is_retained:
        assert row["partial_unverified"] is True
        assert row["retained_prose"] == [observations[-1]]
        assert row["joint"] is False
    else:
        assert "retained_prose" not in row
        assert row["joint"] is True


def test_two_sealed_reviews_require_agreement_and_report_disputes(inputs):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["comparison_protocol"] = "symmetric-v1"
    write(manifest, data)
    run = manifest.parent / "dual-review"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    assert len(packet) == 3
    first = {
        row["id"]: {"faithful": row["candidate"] != "False positive.", "reason": "First explanation."} for row in packet
    }
    second = {row["id"]: {"faithful": False, "reason": "Second explanation."} for row in packet}
    write(reviews, first)
    second_path = write(run / "second.json", second)
    with pytest.raises(ValueError, match="distinct"):
        bench.seal(run, reviews, second_reviews=reviews)
    assert not (run / "review-lock.json").exists()
    bench.seal(run, reviews, second_reviews=second_path)
    with pytest.raises(ValueError, match="changed since sealing"):
        bench.score(manifest, run, reviews, detections, baseline="strict")
    report = bench.score(manifest, run, reviews, detections, baseline="strict", second_reviews=second_path)
    groups = {(row["side"], row["arm"]): row for row in report["groups"]}
    assert report["reviewers"] == 2
    assert groups["marked", "repair"]["joint"] == 0
    assert groups["marked", "repair"]["review_disagreements"] == 1
    assert groups["clean", "repair"]["review_disagreements"] == 1
    assert groups["clean", "repair"]["unfaithful"] == 0
    assert groups["clean", "strict"]["unfaithful"] == 1
    second_path.write_bytes(second_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed since sealing"):
        bench.score(manifest, run, reviews, detections, baseline="strict", second_reviews=second_path)


@pytest.mark.parametrize(
    ("disputed", "detected", "expected", "net_bounds"),
    [
        ("Baseline paraphrase.", False, (0, 0, 1), (0, 1)),
        ("Faithful paraphrase.", False, (0, 0, 1), (-1, 0)),
        ("both", False, (0, 0, 1), (-1, 1)),
        ("Baseline paraphrase.", True, (1, 0, 0), (1, 1)),
    ],
)
@pytest.mark.parametrize("second_verdict", [False, None])
def test_confirmed_pair_comparison_requires_a_resolved_verdict(
    inputs, disputed, detected, expected, net_bounds, second_verdict
):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["comparison_protocol"] = bench.SYMMETRIC_PROTOCOL
    data["pairs"][0]["marked"]["outputs"]["strict"] = "Baseline paraphrase."
    data["pairs"][0]["marked"]["outputs"]["copy"] = "Baseline paraphrase."
    write(manifest, data)
    observations = json.loads(detections.read_bytes())
    observations.append(
        {
            "detector": "kgw-config-1",
            "sha256": bench.text_digest("Baseline paraphrase."),
            "detected": detected,
            "positions": 140,
        }
    )
    write(detections, observations)
    run = manifest.parent / "confirmed"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    write(reviews, {row["id"]: {"faithful": True, "reason": "First review."} for row in packet})
    second = write(
        run / "second.json",
        {
            row["id"]: {
                "faithful": second_verdict if disputed == "both" or row["candidate"] == disputed else True,
                "reason": "Second review.",
            }
            for row in packet
        },
    )
    bench.seal(run, reviews, second_reviews=second)
    report = bench.score(manifest, run, reviews, detections, baseline="strict", second_reviews=second)
    result = next(row for row in report["paired"] if row["arm"] == "repair")
    assert (result["confirmed_wins"], result["confirmed_losses"], result["unresolved_pairs"]) == expected
    assert "net_wins_min" not in result
    assert "combined_net_bounds" not in report
    bounded = bench.score(manifest, run, reviews, detections, baseline="strict", second_reviews=second, net_bounds=True)
    for level in ("paired", "combined_net_bounds"):
        rows = {row["arm"]: row for row in bounded[level]}
        assert (rows["repair"]["net_wins_min"], rows["repair"]["net_wins_max"]) == net_bounds
        assert (rows["copy"]["net_wins_min"], rows["copy"]["net_wins_max"]) == (0, 0)


@pytest.mark.parametrize("dual", [False, True])
def test_sealed_review_abstentions_remain_unresolved(inputs, dual):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["comparison_protocol"] = bench.SYMMETRIC_PROTOCOL
    write(manifest, data)
    run = manifest.parent / "abstentions"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    abstentions = {
        row["id"]: {
            "faithful": False if row["candidate"] == "False positive." else None,
            "reason": "Evidence does not establish equivalence for the paraphrase.",
        }
        for row in packet
    }
    missing = next(row["id"] for row in packet if row["candidate"] == "Faithful paraphrase.")
    write(reviews, abstentions | {missing: {"reason": "Missing verdict."}})
    with pytest.raises(ValueError, match="faithful verdict"):
        bench.seal(run, reviews)
    assert not (run / "review-lock.json").exists()
    write(reviews, abstentions)
    second = None
    if dual:
        second = write(
            run / "second.json",
            {
                row["id"]: {
                    "faithful": row["candidate"] != "False positive.",
                    "reason": "Independent factual assessment.",
                }
                for row in packet
            },
        )
    bench.seal(run, reviews, second_reviews=second)
    report = bench.score(manifest, run, reviews, detections, baseline="strict", second_reviews=second)
    groups = {(row["side"], row["arm"]): row for row in report["groups"]}
    for side in ("marked", "clean"):
        group = groups[side, "repair"]
        assert group["review_abstentions"] == 1
        assert group.get("review_disagreements", 0) == 0
        assert group["faithful"] == 0
        result = next(r for r in report["results"] if (r["side"], r["arm"]) == (side, "repair"))
        assert result["faithful"] is None
    assert groups["marked", "repair"]["joint"] == 0
    assert groups["clean", "repair"]["unfaithful"] == 0
    assert groups["clean", "strict"]["unfaithful"] == 1
    paired = next(row for row in report["paired"] if row["arm"] == "repair")
    assert (paired["confirmed_wins"], paired["confirmed_losses"], paired["unresolved_pairs"]) == (0, 0, 1)


def test_apple_merge_keeps_exact_text_and_refusals(inputs):
    manifest, *_ = inputs
    data = json.loads(manifest.read_bytes())
    marked, clean = (data["pairs"][0][side] for side in bench.SIDES)
    marked["source"] = "Original opening. The valve remains open."
    candidate = "New opening. The valve remains open.\u2028A final line."
    cases = [{"id": bench.text_digest(t["source"]), "source": t["source"]} for t in (marked, clean)]
    rows = [{"id": cases[0]["id"], "candidate": candidate}, {"id": cases[1]["id"], "candidate": "  "}]
    receipt = manifest.parent / "responses.jsonl"
    receipt.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="generation order"):
        apple._merge(data, "apple", list(reversed(cases)), receipt)
    assert "apple" not in data["arms"]
    attempts = apple._merge(data, "apple", cases, receipt)
    assert marked["outputs"]["apple"] == candidate
    assert marked["retained_prose"]["apple"] == ["The valve remains open."]
    assert clean["outputs"]["apple"] is None
    assert attempts[1]["error"] == "Empty model response."


def test_underscored_output_does_not_count_as_clear(inputs):
    *_, detections = inputs
    observations = json.loads(detections.read_bytes())
    observations[2]["positions"] = 119
    write(detections, observations)
    report = bench.score(*inputs, baseline="strict")
    marked = next(row for row in report["groups"] if row["side"] == "marked" and row["arm"] == "repair")
    assert marked["n"] == marked["returned"] == marked["insufficient_positions"] == 1
    assert marked["joint"] == 0


@pytest.mark.parametrize(
    ("detected", "positions", "expected_joint"), [(True, 140, 0), (False, 119, 0), (False, 120, 1)]
)
def test_retained_prose_requires_its_own_negative_receipt(inputs, detected, positions, expected_joint):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    marked = data["pairs"][0]["marked"]
    marked["source"] += "Shared sentence."
    marked["outputs"]["copy"] = marked["source"]
    marked["outputs"]["repair"] += " Shared sentence."
    marked["retained_prose"] = {"repair": ["Shared sentence."]}
    write(manifest, data)
    run = manifest.parent / "with-retention"
    bench.bind(manifest, run)
    ident = json.loads((run / "blind-pairs.json").read_bytes())[0]["id"]
    write(reviews, {ident: {"faithful": True, "reason": "Same facts."}})
    bench.seal(run, reviews)
    observations = json.loads(detections.read_bytes())
    observations[0]["sha256"] = bench.text_digest(marked["source"])
    observations.append({**observations[2], "sha256": bench.text_digest(marked["outputs"]["repair"])})
    write(detections, observations)
    with pytest.raises(ValueError, match="Missing 1 detector receipt"):
        bench.score(manifest, run, reviews, detections, baseline="strict")
    observations.append(
        {
            "detector": "kgw-config-1",
            "sha256": bench.text_digest("Shared sentence."),
            "detected": detected,
            "positions": positions,
        }
    )
    write(detections, observations)
    report = bench.score(manifest, run, reviews, detections, baseline="strict")
    group = next(row for row in report["groups"] if row["side"] == "marked" and row["arm"] == "repair")
    assert group["clear"] == group["faithful"] == group["partial"] == 1
    assert group["partial_unverified"] == 1 - expected_joint
    assert group["joint"] == expected_joint


@pytest.mark.parametrize("breakage", ["review", "text", "receipt", "control"])
def test_score_fails_before_counting_invalid_evidence(inputs, breakage):
    manifest, _, reviews, detections = inputs
    if breakage == "review":
        reviews.write_bytes(reviews.read_bytes() + b"\n")
    elif breakage == "text":
        manifest.write_bytes(manifest.read_bytes().replace(b"Faithful paraphrase", b"Changed output"))
    else:
        observations = json.loads(detections.read_bytes())
        if breakage == "receipt":
            observations[2]["sha256"] = bench.text_digest("Different output.")
        else:
            observations[1]["detected"] = True
        write(detections, observations)
    with pytest.raises(ValueError, match=r"changed since|detector receipt|unqualified clean source"):
        bench.score(*inputs, baseline="strict")


@pytest.mark.parametrize("change_retained", [True, False])
def test_local_comparison_declares_retention_and_shares_one_residual_request(change_retained):
    first_sentence = "The cabinet will remain locked until Friday."
    original = first_sentence + " Staff will record the seal number in the log."
    restored = first_sentence + " Staff will enter the seal number in the log."
    changed = "Until Friday, the cabinet will stay locked."
    calls = []

    def initial(prose):
        calls.append(prose)
        return (restored,)

    def residual(prose):
        calls.append(prose)
        return (changed if change_retained else first_sentence,)

    result, trace = local_repair._rewrite(original, initial, residual)
    assert calls == [(original,), (first_sentence,)]
    assert trace["calls"] == 2
    assert result["retained_prose"] == {"restore": [first_sentence]}
    assert result["outputs"]["restore"] == restored
    expected = changed + " Staff will enter the seal number in the log." if change_retained else None
    assert result["outputs"]["document_residual"] == result["outputs"]["strict_residual"] == expected


def test_local_comparison_rejects_non_loopback_before_opening_inputs(tmp_path):
    with pytest.raises(ValueError, match="literal loopback"):
        local_repair.generate(tmp_path / "missing", tmp_path / "out", url="http://192.0.2.1/v1", model="test")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [("review", "Reviews have changed since sealing"), ("reference", "Pinned file digest differs")],
)
def test_kgw_receipts_fail_closed_before_loading_the_reference(inputs, tmp_path, change, message):
    manifest, run, reviews, _ = inputs
    reference = tmp_path / "reference"
    reference.mkdir()
    for name in kgw_receipts.REFERENCE_FILES:
        (reference / name).write_bytes(b"approved content")
    config = write(
        tmp_path / "kgw.json",
        {
            "detector": "kgw-config-1",
            "key": 42,
            "gamma": 0.25,
            "delta": 2,
            "z_threshold": 4.0,
            "reference_sha256": {name: bench.text_digest("approved content") for name in kgw_receipts.REFERENCE_FILES},
        },
    )
    if change == "review":
        reviews.write_bytes(reviews.read_bytes() + b"\n")
    else:
        (reference / "watermark_processor.py").write_bytes(b"modified content")
    output = tmp_path / "kgw-receipts"
    with pytest.raises(ValueError, match=message):
        kgw_receipts.generate(manifest, run, reviews, config, reference, tmp_path / "missing-tokenizer", output)
    assert not output.exists()


def test_threefry_receipts_reject_a_different_tournament_profile():
    with pytest.raises(ValueError, match="exactly two tournament leaves"):
        threefry_receipts._settings(
            {
                "detector": "threefry",
                "alpha": 0.01,
                "eos_token_ids": [1],
                "scheme": {"key": 42, "ngram_len": 5, "depth": 30, "context_history_size": 1024, "num_leaves": 3},
            }
        )


def test_threefry_receipts_reject_changed_tokenizer_before_scoring(inputs, tmp_path, monkeypatch):
    manifest, run, reviews, _ = inputs
    reference = tmp_path / "reference"
    (reference / "synthid_text").mkdir(parents=True)
    for name in threefry_receipts.REFERENCE_FILES:
        (reference / name).write_bytes(b"approved reference")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    for name in threefry_receipts.TOKENIZER_FILES:
        (tokenizer / name).write_bytes(b"approved tokenizer")
    (tokenizer / "tokenizer.json").write_bytes(b"changed tokenizer")
    config = write(
        tmp_path / "threefry.json",
        {
            "detector": "kgw-config-1",
            "alpha": 0.01,
            "eos_token_ids": [1],
            "scheme": {"key": 42, "ngram_len": 5, "depth": 30, "context_history_size": 1024, "num_leaves": 2},
            "reference_sha256": {
                name: bench.text_digest("approved reference") for name in threefry_receipts.REFERENCE_FILES
            },
            "tokenizer_sha256": {
                name: bench.text_digest("approved tokenizer") for name in threefry_receipts.TOKENIZER_FILES
            },
        },
    )
    output = tmp_path / "threefry-receipts"
    monkeypatch.setattr(
        threefry_receipts,
        "_reference_types",
        lambda *_: pytest.fail("A changed tokenizer must be rejected before scoring."),
    )
    with pytest.raises(ValueError, match=r"Pinned file digest differs for tokenizer\.json"):
        threefry_receipts.generate(manifest, run, reviews, config, reference, tokenizer, output)
    assert not output.exists()


def test_kgw_source_generation_requires_a_distinct_wrong_key():
    with pytest.raises(ValueError, match="wrong-key control must use a different"):
        kgw_sources._check_plan(
            {
                "minimum_positions": 120,
                "batch_size": 1,
                "seed": 1,
                "top_k": 48,
                "max_new_tokens": 480,
                "key": 42,
                "wrong_key": 42,
                "temperature": 0.8,
                "prompts": ["Synthetic source prompt."],
            }
        )


@pytest.mark.parametrize("first_admitted", [False, True])
def test_source_uncertainty_changes_the_selected_safe_rewrite(first_admitted):
    source = "The crew checks the valves."
    low = "The crew inspects the valves."
    high = "The crew examines the valves."
    tokens = {source: (1, 2, 1, 2, 3, 4, 5, 6), low: (1, 2, 1, 99, 1, 2), high: (4, 5, 6, 99, 98, 97)}
    bank = [[low, high]]
    selected = rank._select(
        source,
        bank,
        tokens.__getitem__,
        first_admitted=first_admitted,
        context_weights=(0, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9),
    )
    control = rank._select(source, bank, tokens.__getitem__, first_admitted=first_admitted, context_weights=(1,) * 8)
    assert selected["output"] == low
    assert control["output"] == high


def test_context_overlap_caps_duplicates_and_includes_four_token_contexts():
    score = rank._context_overlap((1, 2, 1, 2, 1, 2), (0, 0.1, 0, 0.8, 0, 0.4))
    assert score((1, 2)) == pytest.approx(0.8)
    assert score((1, 2, 1, 2)) == pytest.approx(2.0)
    assert score((1, 2) * 10) == pytest.approx(2.5)
    assert score((8,)) == 0


@pytest.mark.parametrize("first_admitted", [False, True])
def test_context_model_skips_documents_with_an_empty_required_slot(tmp_path, monkeypatch, first_admitted):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    monkeypatch.setattr(rank, "_context_tokenizer", lambda _: tokenizer)
    model_calls = []

    def measure(ids):
        model_calls.append(tuple(ids))
        return [1.0] * len(ids)

    monkeypatch.setattr(rank, "_uncertainty_model", lambda *_: (measure, {"policy": "source_gini"}))
    source = "The crew checks the valves. The meter reads 7."
    first = ["The crew inspects the valves."]
    cases = [
        {"id": "missing", "source": source, "options": [first, []]},
        {"id": "rejected", "source": source, "options": [first, ["The meter reads 9."]]},
        {"id": "complete", "source": source, "options": [first, ["The meter shows 7."]]},
    ]
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"cases": cases}))
    output = tmp_path / "result.json"
    rank.freeze(bank, tokenizer_file, output, context_weight_model=tmp_path, first_admitted=first_admitted)
    results = json.loads(output.read_bytes())["selections"]
    assert len(model_calls) == 1
    for key in ("missing", "rejected"):
        assert results[key]["output"] is None
        assert results[key]["checked" if first_admitted else "eligible"] == 0
    assert results["complete"]["output"] == "The crew inspects the valves. The meter shows 7."


def test_offline_context_model_weights_predict_the_following_token(tmp_path):
    import hashlib

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tokenizer_path = tmp_path / "tokenizer.json"
    Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3}, unk_token="[UNK]")).save(str(tokenizer_path))
    config = transformers.GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=40, vocab_size=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = transformers.GPT2LMHeadModel(config).train(False)
    model.save_pretrained(tmp_path)
    fingerprint = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    measure, receipt = rank._uncertainty_model(tmp_path, fingerprint)
    ids = [1, 2, 1, 3] * 7
    with torch.inference_mode():
        expected = [0.0]
        for end in range(1, len(ids)):
            logits = model(torch.tensor([ids[:end]])).logits[0, -1]
            expected.append(1.0 - logits.softmax(-1).square().sum().item())
    assert measure(ids) == pytest.approx(expected, abs=1e-6)
    assert measure([]) == []
    assert measure([1]) == [0.0]
    assert (
        receipt["files"]["model.safetensors"]
        == hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="limit"):
        measure([1] * 41)
    with pytest.raises(ValueError, match="same tokenizer"):
        rank._uncertainty_model(tmp_path, "0" * 64)


def test_context_control_uses_the_effective_checkpoint_tokenizer(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    raw = Tokenizer(BPE({"<unk>": 0, "a": 1, "Ġ": 2, "Ġa": 3}, [("Ġ", "a")], unk_token="<unk>"))
    raw.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer_file = tmp_path / "tokenizer.json"
    raw.save(str(tokenizer_file))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "GPT2Tokenizer", "add_prefix_space": True})
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    configured = rank._context_tokenizer(tokenizer_file)
    assert raw.encode("a", add_special_tokens=False).ids == [1]
    assert configured.encode("a", add_special_tokens=False).ids == [3]

    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"cases": [{"id": "case", "source": "A cat naps.", "options": [["A cat sleeps."]]}]}))
    output = tmp_path / "out.json"
    rank.freeze(bank, tokenizer_file, output, uniform_contexts=True)
    receipt = json.loads(output.read_bytes())
    assert receipt["context_weighting"]["effective_tokenizer_sha256"] == bench.text_digest(configured.to_str())
    assert receipt["selections"]["case"]["output"] == "A cat sleeps."

    standalone = tmp_path / "standalone"
    standalone.mkdir()
    raw.save(str(standalone / "tokenizer.json"))
    rank.freeze(bank, standalone / "tokenizer.json", standalone / "out.json", uniform_contexts=True)
    policy = json.loads((standalone / "out.json").read_bytes())["context_weighting"]
    assert policy["effective_tokenizer_sha256"] == bench.text_digest(raw.to_str())

    (standalone / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "GPT2Tokenizer", "add_prefix_space": False})
    )
    monkeypatch.setattr(
        rank, "_uncertainty_model", lambda *_: (lambda ids: [1.0] * len(ids), {"policy": "source_gini"})
    )
    mismatched = tmp_path / "mismatched.json"
    with pytest.raises(ValueError, match="different tokenizer configurations"):
        rank.freeze(bank, tokenizer_file, mismatched, context_weight_model=standalone)
    assert not mismatched.exists()


def test_paired_benchmark_accepts_posthoc_classifier_receipts_including_low_cgp_mixed(inputs):
    manifest, _, reviews, detections = inputs
    data = json.loads(manifest.read_bytes())
    data["detectors"] = {"gptzero-5b": 1}
    for pair in data["pairs"]:
        pair["detector"] = "gptzero-5b"
    write(manifest, data)

    old_obs = json.loads(detections.read_bytes())
    new_obs = []
    marked_src_sha = bench.text_digest(data["pairs"][0]["marked"]["source"])
    for row in old_obs:
        if row["sha256"] == marked_src_sha:
            # Mixed with cgp < 0.50 must still qualify as detected=True (non-human).
            new_obs.append(
                {
                    "detector": "gptzero-5b",
                    "sha256": row["sha256"],
                    "predicted_class": "mixed",
                    "completely_generated_prob": 0.4785,
                    "version": "2026-11-04-base",
                }
            )
        else:
            new_obs.append(
                {
                    "detector": "gptzero-5b",
                    "sha256": row["sha256"],
                    "predicted_class": "ai" if row["detected"] else "human",
                    "completely_generated_prob": 0.99 if row["detected"] else 0.02,
                    "version": "2026-11-04-base",
                }
            )
    write(detections, new_obs)

    run = manifest.parent / "classifier-run"
    bench.bind(manifest, run)
    packet = json.loads((run / "blind-pairs.json").read_bytes())
    write(reviews, {row["id"]: {"faithful": True, "reason": "Verified."} for row in packet})
    bench.seal(run, reviews)
    report = bench.score(manifest, run, reviews, detections, baseline="strict")
    groups = {(row["side"], row["arm"]): row for row in report["groups"]}
    assert groups["marked", "repair"]["joint"] == 1
    assert groups["marked", "strict"]["joint"] == 0
