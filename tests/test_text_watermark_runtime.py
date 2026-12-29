"""Runtime guards for local prose regeneration and reference watermark scoring."""

from __future__ import annotations

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from remove_ai_watermarks import text as text_module


class _Encoding(dict):
    def to(self, _device):
        return self


class _Tokenizer:
    eos_token_id = 0

    def __init__(self, candidate):
        self.candidate = candidate

    def apply_chat_template(self, *_args, **_kwargs):
        return "prompt"

    def __call__(self, *_args, **_kwargs):
        return _Encoding(input_ids=SimpleNamespace(shape=(1, 3)))

    def decode(self, *_args, **_kwargs):
        return self.candidate


@pytest.mark.parametrize(
    "candidate",
    [
        "The shipment contains 99 units.",
        "The shipment contains 12 units.",
        "",
        "This shipment holds 12 units. [[RAIW_SPAN_N]]",
        "The shipment contains at least [[RAIW_SPAN_0]] units.",
    ],
)
def test_local_rewriter_refuses_fact_drift_and_verbatim_echo(monkeypatch, candidate):
    """Exhausted retries must not publish an invalid or unchanged best effort."""
    import sys

    fake_torch = SimpleNamespace(manual_seed=lambda _seed: None, no_grad=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    model = SimpleNamespace(generate=lambda **_kwargs: [[1, 2, 3, 4]])
    tokenizer = _Tokenizer(candidate)
    monkeypatch.setattr(text_module, "_load_local_rewriter_runtime", lambda *_a, **_k: (tokenizer, model, "cpu"))
    rewriter = text_module._build_local_lm_rewriter()
    with pytest.raises(RuntimeError, match="rewrite"):
        rewriter("The shipment contains 12 units.")


def test_custom_identity_rewriter_does_not_claim_regeneration():
    with pytest.raises(RuntimeError, match="unchanged"):
        text_module.remove_text_invisible("Ordinary prose needs actual rewording.", rewriter=lambda text: text)


def test_local_rewriter_refuses_an_unrequested_script_change(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda _seed: None, no_grad=nullcontext))
    model = SimpleNamespace(generate=lambda **_kwargs: [[1, 2, 3, 4]])
    tokenizer = _Tokenizer("A mother reads a book to her child.")
    monkeypatch.setattr(text_module, "_load_local_rewriter_runtime", lambda *_a, **_k: (tokenizer, model, "cpu"))
    with pytest.raises(RuntimeError, match="rewrite"):
        text_module._build_local_lm_rewriter()("мама читает книгу своему ребёнку.")


def test_failed_regeneration_preserves_an_existing_output(tmp_path):
    output = tmp_path / "result.txt"
    output.write_text("Keep this previous result.")
    with pytest.raises(RuntimeError, match="unchanged"):
        text_module.remove_text_invisible("Unchanged source prose.", output, rewriter=lambda text: text)
    assert output.read_text() == "Keep this previous result."


def test_comparative_one_is_not_a_quantity_but_counted_one_is():
    assert text_module.verify_text_rewrite_facts(
        "Cycling is one of the most efficient options.", "Cycling is a highly efficient option."
    )
    assert not text_module.verify_text_rewrite_facts("We shipped one crate.", "We shipped crates.")


def test_list_markers_are_locked_without_locking_the_prose():
    source = "1. Libraries help readers.\n2) Libraries host workshops.\n- Libraries lend books."
    spans = text_module.split_protected_text_spans(source)
    markers = [span.text for span in spans if span.kind == "list_marker"]
    assert markers == ["1. ", "2) ", "- "]
    assert any(not span.locked and "Libraries" in span.text for span in spans)
    result = text_module.remove_text_invisible(
        source, rewriter=lambda passage: passage.replace("Libraries", "Archives")
    )
    assert result.cleaned_text == source.replace("Libraries", "Archives")


def test_list_items_stay_on_separate_lines_even_when_rewriter_collapses_newlines():
    source = "Hi team,\n\n- Confirm the venue by Friday.\n- Send the updated budget.\n- Book the projector."
    result = text_module.remove_text_invisible(
        source,
        rewriter=lambda passage: " ".join(
            passage.replace("Hi team,", "Hello team,")
            .replace("Confirm", "Verify")
            .replace("Send", "Share")
            .replace("Book", "Reserve")
            .split()
        ),
    )
    lines = result.cleaned_text.splitlines()
    assert "- Verify the venue by Friday." in lines
    assert "- Share the updated budget." in lines
    assert "- Reserve the projector." in lines


def test_local_rewrite_guard_rejects_invented_markdown_block_prefixes():
    source = "The service processed twelve requests before the scheduled maintenance window began."
    assert (
        text_module._guard_local_rewrite_candidate(
            source,
            source,
            {},
            "> The platform handled twelve requests ahead of the planned maintenance window.",
            None,
        )
        is None
    )
    assert (
        text_module._guard_local_rewrite_candidate(
            source,
            source,
            {},
            "## The platform handled twelve requests ahead of the planned maintenance window.",
            None,
        )
        is None
    )
    accepted = text_module._guard_local_rewrite_candidate(
        source,
        source,
        {},
        "The platform handled twelve requests ahead of the planned maintenance window.",
        None,
    )
    assert accepted == "The platform handled twelve requests ahead of the planned maintenance window."


def test_local_rewrite_guard_rejects_short_passage_hallucinated_expansion():
    source = "Hi team,"
    hallucinated = (
        "Hello,\n\nI hope everyone had a nice weekend! "
        "In this email, I wanted to share some details about the next steps for the community."
    )
    assert text_module._guard_local_rewrite_candidate(source, source, {}, hallucinated, None) is None
    assert text_module._guard_local_rewrite_candidate(source, source, {}, "Hello team,", None) == "Hello team,"


_REVENUE_PASSAGE = (
    "The third quarter of 2026 marked a period of steady growth for the company, driven by strong demand in the "
    "subscription segment and disciplined cost management across all departments. Revenue reached $4.8 million, an "
    "increase of 12% compared with the second quarter and 27% compared with the same period last year."
)


def _guard_masked(source: str, *edits: tuple[str, str]) -> str | None:
    """Apply ``edits`` to the masked source, as a model would, and run the shared guard."""
    masked, facts = text_module._mask_local_rewrite_facts(source)
    candidate = masked
    for old, new in edits:
        assert old in candidate
        candidate = candidate.replace(old, new, 1)
    return text_module._guard_local_rewrite_candidate(source, masked, facts, candidate, None)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("[[RAIW_SPAN_2]],", "[[RAIW_SPAN_2]]),", id="unpaired-parenthesis"),
        pytest.param("[[RAIW_SPAN_1]]", "$[[RAIW_SPAN_1]]", id="doubled-currency"),
        pytest.param("[[RAIW_SPAN_1]]", "€[[RAIW_SPAN_1]]", id="second-currency"),
        pytest.param("[[RAIW_SPAN_3]]", "[[RAIW_SPAN_3]]%", id="doubled-percent"),
        pytest.param("[[RAIW_SPAN_2]],", "[[RAIW_SPAN_2]] RAIW_SPAN_2,", id="placeholder-fragment"),
        pytest.param("[[RAIW_SPAN_2]],", "[[RAIW_SPAN_2]] ,", id="space-before-comma"),
        pytest.param("The company's", "the company's", id="lost-sentence-start"),
    ],
)
def test_rewrite_guard_rejects_masking_artifacts(old, new):
    rewrite = (
        "The third quarter of [[RAIW_SPAN_0]] marked a period of steady growth for the company",
        "The company's third quarter of [[RAIW_SPAN_0]] was a time of steady growth",
    )
    assert _guard_masked(_REVENUE_PASSAGE, rewrite) is not None
    assert _guard_masked(_REVENUE_PASSAGE, rewrite, (old, new)) is None


_ZH_REVENUE = "公司收入达到¥300\uff0c比去年增加了很多。"
_JA_REVENUE = "会社の売上は300 円で、昨年より大きく増えた\uff08速報\uff09。"
_KO_REVENUE = "회사의 매출은 300 달러로, 작년보다 크게 늘었다."


@pytest.mark.parametrize(
    ("source", "rewrite", "artifact"),
    [
        (_ZH_REVENUE, ("很多", "不少"), ("[[RAIW_SPAN_0]]", "¥[[RAIW_SPAN_0]]")),
        (_ZH_REVENUE, ("很多", "不少"), ("\uff0c", " \uff0c")),
        (_JA_REVENUE, ("大きく", "かなり"), ("速報\uff09", "速報")),
        (_JA_REVENUE, ("大きく", "かなり"), ("昨年", "「昨年")),
        ("The team ships good tools.", ("ships", "builds"), ("good", "[good]")),
        ("The report [draft] is here.", ("here", "right here"), ("draft]", "draft")),
        ("The range [0, 5) is used here.", ("here", "right here"), ("here", "here]")),
        ("The range (0, 5] is used here.", ("here", "right here"), ("here", "[here")),
    ],
)
def test_rewrite_guard_rejects_artifacts_across_scripts_and_bracket_forms(source, rewrite, artifact):
    assert _guard_masked(source, rewrite) is not None
    assert _guard_masked(source, rewrite, artifact) is None


@pytest.mark.parametrize(
    ("source", "edits"),
    [
        ("See [the guide](setup) before you install 12 units.", [("before you install", "prior to installing")]),
        ("The trial was large [1] and it was repeated [2].", [("was large", "was big")]),
        ("The trials were large [1, 2].", [("large", "big")]),
        ('They said "we was [sic] late" again.', [("again", "once more")]),
        ("He ordered [a total of 12 units] today.", [("a total of [[RAIW_SPAN_0]] units", "[[RAIW_SPAN_0]] units")]),
        ("The range [0, 5) is used here.", [("is used", "applies")]),
        ("The array [[1, 2], [3, 4]] is used here.", [("is used", "applies")]),
        ("Growth was strong (about 12%) this year.", [("strong (about", "strong, about"), (") this", ", this")]),
        ("The plan is a) cheap and b) quick.", [("quick", "fast")]),
        ("Le budget , lui, reste stable.", [("reste", "demeure")]),
        ("Our team ships 12 apps.", [("Our team ships", "iPhone users get")]),
        ("Our team ships tools.", [("Our team ships", "numpy.org hosts")]),
        ("公司发布了报告[1]\uff0c内容很多。", [("很多", "不少")]),
        ("会社は報告書[1]を公開した\uff08速報\uff09。", [("\uff08速報\uff09", "(速報\uff09")]),
        ("회사는 보고서[1]를 공개했다.", [("공개했다", "발표했다")]),
    ],
)
def test_rewrite_guard_keeps_legitimate_brackets_and_punctuation(source, edits):
    assert _guard_masked(source, *edits) is not None


@pytest.mark.parametrize("source", [_REVENUE_PASSAGE, _ZH_REVENUE, _JA_REVENUE, _KO_REVENUE])
@pytest.mark.parametrize("damaged", ["[[[{}]]", "[[[{}]]]", "[[{}]]]", "[[{}]", "[{}]", "{}"])
def test_rewrite_guard_repairs_brackets_of_a_placeholder(source, damaged):
    masked, facts = text_module._mask_local_rewrite_facts(source)
    candidate = masked.replace("[[RAIW_SPAN_0]]", damaged.format("RAIW_SPAN_0"))
    for old, new in (("steady growth", "stable growth"), ("很多", "不少"), ("大きく", "かなり"), ("크게", "많이")):
        candidate = candidate.replace(old, new)
        source = source.replace(old, new)
    original = {"stable": _REVENUE_PASSAGE, "不少": _ZH_REVENUE, "かなり": _JA_REVENUE, "많이": _KO_REVENUE}
    passage = next(text for marker, text in original.items() if marker in source)
    assert text_module._guard_local_rewrite_candidate(passage, masked, facts, candidate, None) == source


def test_rewrite_guard_does_not_repair_beside_source_brackets():
    masked = "Use [[[RAIW_SPAN_0]]] or [[RAIW_SPAN_1]] here."
    guard = text_module._guard_local_rewrite_candidate
    assert guard(masked, masked, {}, masked.replace("here", "now"), None) == masked.replace("here", "now")
    assert guard(masked, masked, {}, "Use [[[RAIW_SPAN_0]]] or [[[RAIW_SPAN_1]] now.", None) is None


def test_german_nouns_are_not_masked_as_names(monkeypatch):
    monkeypatch.setattr(text_module, "_classify_text_language", lambda _text: ("de", 0.99))
    source = "Die Kinder spielen heute im Garten, und Anna Schmidt aus Berlin schaut ihnen dabei zu."
    _masked, facts = text_module._mask_local_rewrite_facts(source)
    assert list(facts.values()) == ["Anna Schmidt"]
    monkeypatch.setattr(text_module, "_classify_text_language", lambda _text: ("en", 0.99))
    assert "Garten" in text_module._mask_local_rewrite_facts(source)[1].values()


def test_local_fact_mask_includes_citation_brackets_but_not_a_link():
    mask = text_module._mask_local_rewrite_facts
    assert mask("The trial was large [1] and cost $5.")[1] == {"[[RAIW_SPAN_0]]": "[1]", "[[RAIW_SPAN_1]]": "$5"}
    assert mask("See [12](url) and [0, 5).")[1] == {
        "[[RAIW_SPAN_0]]": "12",
        "[[RAIW_SPAN_1]]": "0",
        "[[RAIW_SPAN_2]]": "5",
    }


@pytest.mark.parametrize(
    ("source", "facts"),
    [
        ("월 이용료는 ₩15,000이며 2,300명이 30%가 넘습니다.", ["₩15,000", "2,300", "30%"]),
        ("入場料は¥1,200で、約3,000人が来場しました。", ["¥1,200", "3,000"]),
        ("会议在2019年3月14日举行。", ["2019", "3", "14"]),
        ("Use v2beta, 5GHz and 12abc.", []),
    ],
)
def test_local_fact_mask_reads_whole_numbers_beside_cjk_letters(source, facts):
    assert list(text_module._mask_local_rewrite_facts(source)[1].values()) == facts


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("昨年は約3,000人が来場し、賑やかでした。", "昨年は約9,000人が来場し、賑やかでした。"),
        ("회의는 2024년에 열렸습니다.", "회의는 2021년에 열렸습니다."),
        ("去年共有1500人注册。", "去年共有7500人注册。"),
    ],
)
def test_fact_check_rejects_a_changed_number_beside_cjk_letters(source, candidate):
    assert text_module.verify_text_rewrite_facts(source, source)
    assert not text_module.verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("It cost $4.8 million.", "It cost 4.8 million dollars.", True),
        ("Gifts ran from $5 to $50.", "Gifts were between 5 and 50 dollars.", True),
        ("It costs 30 euros.", "It costs €30.", True),
        ("可以支付¥2800。", "可以支付2800元。", True),
        ("可以支付¥2800。", "可以支付\uffe52800。", True),
        ("Расходы: $2,5 млн.", "Расходы: 2,5 миллиона долларов.", True),
        ("It cost $4.8 million.", "It cost 4.8 million.", False),
        ("It cost $4.8 million.", "It cost €4.8 million.", False),
        ("요금은 ₩300입니다.", "요금은 300입니다.", False),
        ("We had 2.100 guests.", "We had 2'100 € of guests.", False),
        ("One bike cost $500. It ran 500 km.", "One bike cost $500. It went 500 km.", True),
    ],
)
def test_amounts_keep_their_currency(source, candidate, expected):
    assert text_module._preserves_amount_currency(source, candidate) is expected


@pytest.mark.parametrize("native", [False, True])
def test_rewrite_guard_rejects_lost_currency_and_reversed_change(native):
    source = "Revenue reached $4.8 million this year, an increase of 12% on the last one."
    masked, facts = (source, {}) if native else text_module._mask_local_rewrite_facts(source)
    good = "This year revenue came to 4.8 million dollars, up 12% on the previous year."
    lost = "This year revenue came to 4.8 million, up 12% on the previous year."
    reversed_change = "This year revenue came to $4.8 million, down 12% on the previous year."
    for token, literal in facts.items():
        good, lost, reversed_change = (text.replace(literal, token) for text in (good, lost, reversed_change))
    guard = text_module._guard_local_rewrite_candidate
    accepted = guard(source, masked, facts, good, None, native_factual=native)
    assert accepted is not None or not native
    assert guard(source, masked, facts, reversed_change, None, native_factual=native) is None
    if native:
        assert guard(source, masked, facts, lost, None, native_factual=native) is None


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("Sales saw an increase of 12% this year.", "Sales were down 12% this year.", True),
        ("Продажи выросли на 12%.", "Продажи упали на 12%.", True),
        ("Sales grew 12% this year.", "Sales were up 12% this year.", False),
        ("Save up to 20% now.", "Prices are down 20% now.", False),
        ("Sales rose 12% while costs fell 12%.", "Costs fell 12%. Sales changed too.", False),
    ],
)
def test_percent_change_keeps_its_direction(source, candidate, expected):
    assert text_module._reverses_percent_change(source, candidate) is expected


@pytest.mark.parametrize(
    ("source", "facts"),
    [
        ("Revenue reached $4.8 million.", ["$4.8", "million"]),
        ("It costs 30 €, £ 9 or 5$ now.", ["30 €", "£ 9", "5$"]),
        ("Pay R$40 of 4.8 million €.", ["R$40", "4.8", "million €"]),
        ("Between 5 $6 notes.", ["5", "$6"]),
        ("月费为¥300。", ["¥300"]),
        ("Цена 500 ₽ и двадцать ₽.", ["500 ₽", "двадцать ₽"]),
        ("They need one $ sign.", ["one $"]),
    ],
)
def test_local_fact_mask_includes_the_currency_sign(source, facts):
    masked, replacements = text_module._mask_local_rewrite_facts(source)
    assert list(replacements.values()) == facts
    for token, literal in replacements.items():
        masked = masked.replace(token, literal)
    assert masked == source


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        (
            "The meeting had twelve people in attendance.",
            "[[RAIW_SPAN_0]] people were in attendance at the meeting.",
            "Twelve people were in attendance at the meeting.",
        ),
        (
            "Вчера собралось двенадцать человек из разных отделов.",
            "[[RAIW_SPAN_0]] человек из разных отделов собралось вчера.",
            "Двенадцать человек из разных отделов собралось вчера.",
        ),
        (
            "we had twelve people in attendance.",
            "[[RAIW_SPAN_0]] people were in attendance.",
            "twelve people were in attendance.",
        ),
    ],
)
def test_rewrite_guard_capitalizes_a_fact_moved_to_the_start(source, candidate, expected):
    masked, facts = text_module._mask_local_rewrite_facts(source)
    assert text_module._guard_local_rewrite_candidate(source, masked, facts, candidate, None) == expected


def test_rewrite_guard_rejects_a_fragment_that_lost_its_sentence_start():
    source = (
        "By following these five steps, you can build a backup system that runs on its own, survives hardware "
        "failures, and has been proven to work."
    )
    masked, facts = text_module._mask_local_rewrite_facts(source)
    tail = " steps to build a self-hosting, hardware-failure resistant, and proven backup system."
    check = text_module._guard_local_rewrite_candidate
    assert check(source, masked, facts, "[[RAIW_SPAN_0]]" + tail, None) is None
    assert check(source, masked, facts, "Follow these [[RAIW_SPAN_0]]" + tail, None) is not None


def test_synthid_requires_the_optional_reference_runtime(monkeypatch):
    from remove_ai_watermarks import optional_deps

    monkeypatch.setattr(optional_deps, "module_available", lambda *_names: False)
    with pytest.raises(RuntimeError, match="torch"):
        text_module.score_synthid_text(list(range(20)), [777, 778])


@pytest.mark.parametrize("sampling_table_seed", [0, 42])
def test_synthid_score_matches_reference_hashing_and_repetition_mask(sampling_table_seed):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    keys = [101, 102, 103, 104]
    token_ids = [*range(80), *range(80), 90, 91, 92, 93]
    processor = transformers.SynthIDTextWatermarkLogitsProcessor(
        ngram_len=5,
        keys=keys,
        sampling_table_size=65536,
        sampling_table_seed=sampling_table_seed,
        context_history_size=1024,
        device=torch.device("cpu"),
    )
    ids = torch.tensor([token_ids], dtype=torch.long)
    mask = processor.compute_context_repetition_mask(ids)
    values = processor.compute_g_values(ids)[mask].double()
    expected = (float(values.mean()) - 0.5) / math.sqrt(0.25 / values.numel())
    actual = text_module.score_synthid_text(token_ids, keys, sampling_table_seed=sampling_table_seed)
    assert actual.z_score == pytest.approx(expected)
    assert actual.num_tokens == int(mask.sum())


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("We shipped 12 crates.", "We shipped 12 crates in 2025."),
        ("Readers can borrow books.", "Readers can borrow 10 books."),
    ],
)
def test_fact_guard_rejects_invented_quantities(source, candidate):
    assert not text_module.verify_text_rewrite_facts(source, candidate)


def test_local_fact_mask_preserves_literal_values_and_existing_spans():
    passage = "NASA moved 12 crates for Postgres to [[RAIW_SPAN_0]]."
    masked, replacements = text_module._mask_local_rewrite_facts(passage)
    assert "12" not in masked
    assert "Postgres" not in masked
    assert "NASA" not in masked
    assert masked.count("[[RAIW_SPAN_0]]") == 1
    restored = masked
    for token, literal in replacements.items():
        restored = restored.replace(token, literal)
    assert restored == passage
    assert "[[RAIW_SPAN_0]]" not in replacements


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("Neighbors help each other.", "Neighbors support one another."),
        ("Neighbors support one another.", "Neighbors help each other."),
    ],
)
def test_reciprocal_one_another_is_not_a_quantity(source, candidate):
    assert text_module.verify_text_rewrite_facts(source, candidate)
    assert not text_module.verify_text_rewrite_facts("We shipped one other crate.", "We shipped another crate.")


@pytest.mark.parametrize(("last_token", "eos_ids", "accept"), [(4, 0, False), (0, 0, True), (2, [0, 2], True)])
def test_local_rewriter_rejects_token_budget_truncation(monkeypatch, last_token, eos_ids, accept):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda _seed: None, no_grad=nullcontext))

    def generate(**kwargs):
        return [[1, 2, 3] + [4] * (kwargs["max_new_tokens"] - 1) + [last_token]]

    model = SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=eos_ids))
    tokenizer = _Tokenizer("The archive lends books to readers.")
    monkeypatch.setattr(text_module, "_load_local_rewriter_runtime", lambda *_a, **_k: (tokenizer, model, "cpu"))
    rewrite = text_module._build_local_lm_rewriter()
    if accept:
        assert rewrite("Readers can borrow books from the archive.") == tokenizer.candidate
    else:
        with pytest.raises(RuntimeError, match="rewrite"):
            rewrite("Readers can borrow books from the archive.")


@pytest.mark.parametrize("collapse", [True, False])
def test_local_rewriter_refuses_obvious_long_passage_collapse(monkeypatch, collapse):
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda _seed: None, no_grad=nullcontext))
    model = SimpleNamespace(generate=lambda **_kwargs: [[1, 2, 3, 4]])
    passage = (
        "the archive lends books to readers and holds public workshops. "
        "its rooms provide a place to study and meet neighbors. "
    ) * 4
    candidate = "The archive lends books." if collapse else passage.replace("lends", "loans").replace("holds", "hosts")
    tokenizer = _Tokenizer(candidate)
    monkeypatch.setattr(text_module, "_load_local_rewriter_runtime", lambda *_a, **_k: (tokenizer, model, "cpu"))
    monkeypatch.setattr(text_module, "_classify_text_language", lambda _text: ("en", 0.99))
    rewrite = text_module._build_local_lm_rewriter()
    if collapse:
        with pytest.raises(RuntimeError, match="rewrite"):
            rewrite(passage)
    else:
        assert rewrite(passage) == candidate.strip()


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        ("NASA maintains the archive.", "Another organization maintains the archive."),
        ("the note says FINISHED.", "the note contains a message."),
    ],
)
def test_fact_guard_preserves_all_caps_terms_including_sentence_start(source, candidate):
    assert not text_module.verify_text_rewrite_facts(source, candidate)


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("Only registered users can borrow equipment.", "Registered users can borrow equipment.", False),
        ("Only registered users can borrow equipment.", "Equipment loans are restricted to registered users.", True),
        ("The quoted request must remain part of the document.", "The document mentions a request.", False),
        ("Participants must register.", "Registration is required for participants.", True),
        ("Регистрация обязательна для доступа.", "Регистрация необязательна для доступа.", False),
        ("Регистрация обязательна для доступа.", "Без регистрации доступ невозможен.", True),
        ("Регистрация необязательна для доступа.", "Доступ возможен без регистрации.", True),
        ("The old building has limited space.", "Space in the old building is restricted.", True),
        ("This not only improves air quality but also saves fuel.", "This improves air quality and saves fuel.", True),
        (
            "Библиотеки не только выдают книги, но и проводят занятия.",
            "Библиотеки выдают книги и проводят занятия.",
            True,
        ),
    ],
)
def test_fact_guard_preserves_restrictions_and_requirements(source, candidate, expected):
    assert text_module.verify_text_rewrite_facts(source, candidate) is expected


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("Readers can\u2019t borrow books.", "Readers can borrow books.", False),
        ("Users mustn\u2019t share keys.", "Users must not share keys.", True),
        ("Users mustn't share keys.", "Users must share keys.", False),
    ],
)
def test_fact_guard_handles_deontic_and_curly_apostrophe_negation(source, candidate, expected):
    assert text_module.verify_text_rewrite_facts(source, candidate) is expected


@pytest.mark.parametrize(
    ("source", "candidate"),
    [
        (
            "Библиотеки помогают развитию местного сообщества.",
            "Библиотеки помогают development местного сообщества.",
        ),
        (
            "Libraries support local community development.",
            "Libraries support local community развитие.",
        ),
    ],
)
def test_script_guard_rejects_new_cross_script_fragments(source, candidate):
    assert not text_module._preserves_dominant_script(source, candidate)


def test_split_protected_text_spans_locks_hashtag_lines_only():
    source = "Tracked #1 priority across 141 days.\n\n#ai #devtools #buildinpublic"
    spans = text_module.split_protected_text_spans(source)
    assert "".join(span.text for span in spans) == source
    locked = [span for span in spans if span.text == "#ai #devtools #buildinpublic"]
    assert len(locked) == 1
    assert locked[0].locked is True
    assert locked[0].kind == "markdown_structure"
    prose = [span for span in spans if "Tracked #1 priority" in span.text]
    assert len(prose) == 1
    assert prose[0].locked is False


@pytest.mark.parametrize(
    ("model_id", "expected_temp", "expected_top_p"),
    [
        ("wiltodelta/raiw-text-rewriter-12b-mlx-4bit", 1.0, 0.95),
        ("wiltodelta/raiw-text-rewriter-9b-mlx-4bit", 1.0, 0.95),
        ("Qwen/Qwen3-8B", 0.7, 0.9),
    ],
)
def test_raiw_rewriter_uses_v7_sampling_temperature(monkeypatch, model_id, expected_temp, expected_top_p):
    captured: dict[str, float] = {}

    class _FakeTokenizer:
        chat_template = "chat"

        def apply_chat_template(self, messages, **_kwargs):
            return messages[-1]["content"]

        def encode(self, text):
            return text.split()

    class _FakeMx:
        class random:
            @staticmethod
            def seed(_n):
                return None

    class _Resp:
        def __init__(self, text):
            self.text = text
            self.finish_reason = "stop"

    def _make_sampler(*, temp, top_p, top_k=0):
        captured["temp"] = temp
        captured["top_p"] = top_p
        captured["top_k"] = top_k
        return (temp, top_p, top_k)

    def _stream_generate(*_args, **_kwargs):
        yield _Resp("The archive loans books and hosts reading groups.")

    monkeypatch.setattr(
        text_module,
        "_load_mlx_rewriter_runtime",
        lambda *_a, **_k: (_FakeTokenizer(), object(), _FakeMx(), _stream_generate, _make_sampler),
    )
    monkeypatch.setattr(text_module, "_classify_text_language", lambda _text: ("en", 0.99))
    rewrite = text_module._build_mlx_lm_rewriter(model_id, "sys", device="cpu", seed=0, validator=None)
    rewrite("The archive lends books and holds reading groups.")
    expected_top_k = 64 if expected_temp == 1.0 else 0
    assert captured == {"temp": expected_temp, "top_p": expected_top_p, "top_k": expected_top_k}


def test_raiw_rewriter_retries_high_overlap_copy_and_falls_back_cleanly(monkeypatch):
    passage = (
        "The regional archive lends rare books, organizes evening reading groups, maintains climate-controlled "
        "storage vaults, preserves local newspapers on microfilm, trains volunteer catalogers each autumn, "
        "publishes annual acquisition summaries, and hosts open restoration workshops for students across the "
        "district every spring."
    )
    high_overlap = passage.replace("organizes evening", "runs evening")
    fresh_rewrite = (
        "Every spring, students from across the district attend public restoration workshops at the regional "
        "archive. Staff members maintain climate-controlled vaults for rare book loans, keep neighborhood "
        "newspapers archived on microfilm, run evening reading circles, issue yearly acquisition reports, and "
        "train new volunteer catalogers every autumn."
    )
    temps: list[float] = []

    class _FakeTokenizer:
        chat_template = "chat"

        def apply_chat_template(self, messages, **_kwargs):
            return messages[-1]["content"]

        def encode(self, text):
            return text.split()

    class _FakeMx:
        class random:
            @staticmethod
            def seed(_n):
                return None

    class _Resp:
        def __init__(self, text):
            self.text = text
            self.finish_reason = "stop"

    def _make_sampler(*, temp, top_p, top_k=0):
        temps.append(temp)
        return (temp, top_p, top_k)

    # Case 1: attempt 0 copies closely -> retries with bumped temp -> accepts attempt 1
    outputs = iter([high_overlap, fresh_rewrite])

    def _stream_generate(*_args, **_kwargs):
        yield _Resp(next(outputs))

    monkeypatch.setattr(
        text_module,
        "_load_mlx_rewriter_runtime",
        lambda *_a, **_k: (_FakeTokenizer(), object(), _FakeMx(), _stream_generate, _make_sampler),
    )
    monkeypatch.setattr(text_module, "_classify_text_language", lambda _text: ("en", 0.99))
    rewrite = text_module._build_mlx_lm_rewriter(
        "wiltodelta/raiw-text-rewriter-12b-mlx-4bit", "sys", device="cpu", seed=0, validator=None
    )
    assert rewrite(passage) == fresh_rewrite
    assert temps == [1.0, 1.04]

    # Case 2: all 3 attempts stay high-overlap -> gracefully returns lowest-overlap fallback
    slightly_less_overlap = high_overlap.replace("maintains climate-controlled", "operates temperature-controlled")
    outputs = iter([high_overlap, slightly_less_overlap, high_overlap])
    assert rewrite(passage) == slightly_less_overlap


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        (
            "typing faster inside one repo across five CLI harnesses.",
            "typing faster in a single repo across 5 CLI harnesses.",
            True,
        ),
        ("small ideas stop sitting in a notes folder.", "small ideas don't just sit in a notes folder.", True),
        ("running agents across more than one repo.", "running agents across multiple repos.", True),
        ("averaged 1.66x over 30 days on Nov 25.", "averaged 1.50x over 30 days on Nov 25.", False),
        ("zero hours on Nov 25 with RAIW.", "zero hours on 25 with RAIW.", False),
        (
            "shipped RAIW at https://wiltodelta.com/projects/.",
            "shipped the tool at https://wiltodelta.com/projects/.",
            False,
        ),
        ("shipped RAIW at https://wiltodelta.com/projects/.", "shipped RAIW at https://example.com/.", False),
        ("tracked 141 days of coding.", "tracked 141 days and 99 nights of coding.", False),
        ("grew from 14 to 19 people.", "now has 14, up to 19.", True),
        ("grew from 14 to 19 people.", "now has 14, up to 18.", False),
        ("3.400 Besucher und 1 200 Kinder", "3400 Besucher und 1200 Kinder", True),
        ("3.400 Besucher", "3.500 Besucher", False),
        ("прибыль 2,5 млн", "прибыль 2.5 млн", True),
        ("needs 4 GB of memory", "needs 4GB of memory", True),
        ("пришли двенадцать человек", "пришли 12 человек", True),
        ("расходы упали до 25 тысяч долларов", "расходы упали до 25 000 долларов", True),
        ("raised 40 000 dollars", "raised 40 thousand dollars", True),
        ("raised 40 000 dollars", "raised 40 dollars", False),
        ("Participaron veinte alumnos y tres de ellos", "Participaron 20 alumnos y 3 de ellos", True),
        ("Participaron veinte alumnos", "Participaron 20 alumnos y 3 profesores", False),
        ("Erano venti studenti e due docenti", "Erano 20 studenti e 2 docenti", True),
        ("copy 2 GB batches at 25 MB/s.", "copy 2GB batches at 25MB/s.", True),
        ("За последние пятнадцать лет в тридцати километрах.", "За последние 15 лет в 30 километрах.", True),  # noqa: RUF001
        ("За последние пятнадцать лет.", "За последние 99 лет.", False),  # noqa: RUF001
    ],
)
def test_native_raiw_fact_guard_allows_paraphrases_and_blocks_fact_drift(source, candidate, expected):
    assert text_module._verify_native_raiw_facts(source, candidate) is expected


def test_local_rewrite_attempt_temperature_steps_down_on_guard_retry_and_up_on_anticopy():
    assert text_module._local_rewrite_attempt_temperature(1.0, 0, has_fallback=False) == 1.0
    assert text_module._local_rewrite_attempt_temperature(1.0, 1, has_fallback=False) == 0.82
    assert text_module._local_rewrite_attempt_temperature(1.0, 2, has_fallback=False) == 0.64
    assert text_module._local_rewrite_attempt_temperature(1.0, 1, has_fallback=True) == 1.04
    assert text_module._local_rewrite_attempt_temperature(1.0, 2, has_fallback=True) == 1.08


def test_remove_text_invisible_merges_paragraphs_for_native_raiw(monkeypatch):
    seen_passages: list[str] = []

    def _fake_builder(*_args, **_kwargs):
        def _rw(passage: str) -> str:
            seen_passages.append(passage)
            return passage.replace("First paragraph.", "Opening paragraph.").replace(
                "Final question?", "Closing question?"
            )

        return _rw

    monkeypatch.setattr(text_module, "_build_local_lm_rewriter", _fake_builder)
    source = "First paragraph.\n\nFinal question?\n\n#ai #devtools"
    result = text_module.remove_text_invisible(
        source,
        rewriter_model="wiltodelta/raiw-text-rewriter-12b-mlx-4bit",
        rewriter_backend="mlx",
    )
    assert len(seen_passages) == 1
    assert seen_passages[0] == "First paragraph.\n\nFinal question?"
    assert result.cleaned_text == "Opening paragraph.\n\nClosing question?\n\n#ai #devtools"


def test_render_local_rewrite_prompt_folds_system_for_gemma4():
    seen: list[list[dict[str, str]]] = []

    class _Gemma4Tokenizer:
        chat_template = "<|turn>user\n...<turn|>"
        name_or_path = "wiltodelta/raiw-text-rewriter-12b"

        def apply_chat_template(self, messages, **_kwargs):
            seen.append(messages)
            return messages[-1]["content"]

    class _ChatMLTokenizer:
        chat_template = "<|im_start|>system\n..."
        name_or_path = "wiltodelta/raiw-text-rewriter-9b"

        def apply_chat_template(self, messages, **_kwargs):
            seen.append(messages)
            return messages[-1]["content"]

    prompt_g, used_g = text_module._render_local_rewrite_prompt(_Gemma4Tokenizer(), "SYS", "BODY")
    assert used_g is True
    assert prompt_g == "SYS\n\nBODY"
    assert seen[0] == [{"role": "user", "content": "SYS\n\nBODY"}]

    prompt_q, used_q = text_module._render_local_rewrite_prompt(_ChatMLTokenizer(), "SYS", "BODY")
    assert used_q is True
    assert prompt_q == "BODY"
    assert seen[1] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "BODY"}]


def test_load_local_rewriter_cached_falls_back_to_image_text_to_text(monkeypatch):
    import sys
    import types

    loaded: list[tuple[str, str]] = []

    class _FakeModel:
        def to(self, _device):
            return self

        def train(self, _mode):
            return self

    class _FakeTok:
        @staticmethod
        def from_pretrained(model_id):
            loaded.append(("tok", model_id))
            return object()

    class _FakeCausal:
        @staticmethod
        def from_pretrained(_model_id, **_kwargs):
            raise ValueError("Unrecognized configuration class Gemma4Config")

    class _FakeVLM:
        @staticmethod
        def from_pretrained(model_id, **_kwargs):
            loaded.append(("vlm", model_id))
            return _FakeModel()

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=_FakeTok,
        AutoModelForCausalLM=_FakeCausal,
        AutoModelForImageTextToText=_FakeVLM,
    )
    fake_torch = types.SimpleNamespace(float32="fp32", bfloat16="bf16", float16="fp16")
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    text_module._load_local_rewriter_cached.cache_clear()
    try:
        _tok, _model, dev = text_module._load_local_rewriter_cached("wiltodelta/raiw-text-rewriter-12b", "cpu")
        assert dev == "cpu"
        assert loaded == [
            ("tok", "wiltodelta/raiw-text-rewriter-12b"),
            ("vlm", "wiltodelta/raiw-text-rewriter-12b"),
        ]
    finally:
        text_module._load_local_rewriter_cached.cache_clear()


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("wiltodelta/raiw-text-rewriter-12b", True),
        ("wiltodelta/raiw-text-rewriter-4b", True),
        ("wiltodelta/ai-text-humanizer", True),
        ("hf.co/wiltodelta/ai-text-humanizer:Q4_K_M", True),
        ("Qwen/Qwen2.5-7B-Instruct", False),
    ],
)
def test_is_raiw_rewriter_model_recognizes_humanizer_alias(model_id, expected):
    assert text_module._is_raiw_rewriter_model(model_id) is expected


@pytest.mark.parametrize(
    ("source", "candidate", "expected"),
    [
        ("Managed FineReader Online and its API.", "Managed FineReader Online and its API at ABBYY.", False),
        ("Published notes on the blog.", "Published notes at https://example.com/.", False),
        ("Tracked one day of coding.", "Tracked 99 days of coding.", False),
        ("It took 3 months to ship.", "It took three months to ship.", True),
        ("A brief summary of the plan.", "This may be a brief summary of the plan.", True),
    ],
)
def test_native_raiw_fact_guard_bidirectional_and_symmetric_cardinals(source, candidate, expected):
    assert text_module._verify_native_raiw_facts(source, candidate) is expected


def test_render_local_rewrite_prompt_appends_placeholder_suffix_only_when_present():
    seen: list[list[dict[str, str]]] = []

    class _Gemma4Tok:
        chat_template = "<|turn>user\n...<turn|>"
        name_or_path = "wiltodelta/raiw-text-rewriter-4b"

        def apply_chat_template(self, messages, **_kwargs):
            seen.append(messages)
            return messages[-1]["content"]

    tok = _Gemma4Tok()
    text_module._render_local_rewrite_prompt(tok, text_module._TEXT_REWRITE_RAIW_SYSTEM_PROMPT, "Plain prose.")
    text_module._render_local_rewrite_prompt(
        tok, text_module._TEXT_REWRITE_RAIW_SYSTEM_PROMPT, "Check [[RAIW_SPAN_0]] now."
    )
    assert "[[RAIW_SPAN_k]]" not in seen[0][0]["content"]
    assert "[[RAIW_SPAN_k]]" in seen[1][0]["content"]


def test_uses_user_folded_system_prompt_covers_4b_without_folding_9b():
    class _Tok4B:
        chat_template = None
        name_or_path = "wiltodelta/raiw-text-rewriter-4b"

    class _Tok9B:
        chat_template = "<|im_start|>system\n"
        name_or_path = "wiltodelta/raiw-text-rewriter-9b"

    assert text_module._uses_user_folded_system_prompt(_Tok4B()) is True
    assert text_module._uses_user_folded_system_prompt(_Tok9B()) is False


def test_rewrite_paragraph_cluster_falls_back_on_placeholder_mismatch_but_propagates_oom():
    calls: list[str] = []

    def _dropping_rewriter(text: str) -> str:
        calls.append(text)
        if "[[RAIW_SPAN_0]]" in text:
            raise text_module._PlaceholderMismatchError("dropped placeholder")
        return text.replace("Read", "Review").replace("today", "now")

    result = text_module.remove_text_invisible(
        "Read `config.toml` today.",
        rewriter=_dropping_rewriter,
    )
    assert "`config.toml`" in result.cleaned_text
    assert result.cleaned_text == "Review `config.toml` now."
    assert any("[[RAIW_SPAN_0]]" in c for c in calls)

    def _oom_rewriter(_text: str) -> str:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        text_module.remove_text_invisible("Read `config.toml` today.", rewriter=_oom_rewriter)


def test_anticopy_catches_high_overlap_unspaced_cjk():
    ja_src = (
        "大規模言語モデルを活用した自動文章生成は近年急速に普及しており、"
        "企業の業務効率化や研究開発の現場で幅広く導入されているが、"
        "出力品質の検証と事実確認の仕組みが依然として重要な課題として残っている。"
    )
    ja_copy = ja_src.replace("残っている。", "残されている。")
    accepted, fallback = text_module._accept_or_record_anticopy(
        ja_src, ja_copy, native_factual=True, best_fallback=None
    )
    assert accepted is None
    assert fallback is not None
    assert fallback[1] == ja_copy
