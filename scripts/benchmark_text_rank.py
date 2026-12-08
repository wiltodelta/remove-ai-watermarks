"""Freeze detector-blind selections from a prepared bank of sentence alternatives."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from inspect import getfile
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from remove_ai_watermarks import text, text_api  # noqa: E402
from scripts import benchmark_text_pairs as paired  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Any

    from tokenizers import Tokenizer

log = logging.getLogger(__name__)
WIDTHS = (2, 3, 4, 5)
RunPriority = tuple[int, int, float]
Rank = tuple[int, int, float, RunPriority, float, float, int, str]
RankedDraft = tuple[Rank, str]


def _windows(tokens: Sequence[int], width: int) -> set[tuple[int, ...]]:
    return {tuple(tokens[i : i + width]) for i in range(len(tokens) - width + 1)}


def _context_overlap(source: tuple[int, ...], weights: Sequence[float]) -> Callable[[tuple[int, ...]], float]:
    """Sum the largest matched source weights for each repeated two- or four-token context."""
    if len(source) != len(weights) or any(not 0 <= weight <= 1 for weight in weights):
        raise ValueError("Provide one finite context weight between zero and one per source token.")
    occurrences: dict[tuple[int, ...], list[float]] = defaultdict(list)
    for width in (2, 4):
        for end in range(width, len(source) + 1):
            occurrences[source[end - width : end]].append(weights[end - 1])
    for values in occurrences.values():
        values.sort(reverse=True)

    def measure(candidate: tuple[int, ...]) -> float:
        counts = Counter(candidate[end - width : end] for width in (2, 4) for end in range(width, len(candidate) + 1))
        return sum(sum(occurrences[key][:count]) for key, count in counts.items() if key in occurrences)

    return measure


def _context_tokenizer(tokenizer_file: Path) -> Tokenizer:
    """Use the checkpoint's configured fast tokenizer, including pre-tokenization overrides."""
    from transformers import AutoTokenizer

    configured = cast("Any", AutoTokenizer).from_pretrained(
        tokenizer_file.parent,
        tokenizer_file=str(tokenizer_file.resolve()),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not configured.is_fast:
        raise ValueError("Context ranking requires a local fast tokenizer.")
    backend = configured.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()
    return cast("Tokenizer", backend)


def _uncertainty_model(
    directory: Path, tokenizer_digest: str
) -> tuple[Callable[[Sequence[int]], list[float]], dict[str, object]]:
    """Load one local causal LM and measure source-prefix Gini impurity on CPU."""
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ValueError("Pass a local Transformers causal model directory with config.json.")
    if paired._file_digest(directory / "tokenizer.json") != tokenizer_digest:  # pyright: ignore[reportPrivateUsage]
        raise ValueError("The context model and the ranking bank must use the same tokenizer.json.")
    weights = sorted(directory.glob("*.safetensors"))
    if not weights or (directory / "adapter_config.json").exists():
        raise ValueError("The context model requires a complete local safetensors checkpoint.")
    import torch
    from transformers import AutoModelForCausalLM

    assets = [directory / "config.json", directory / "tokenizer.json", *weights]
    for name in (
        "model.safetensors.index.json",
        "generation_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        if (directory / name).is_file():
            assets.append(directory / name)
    receipt: dict[str, object] = {
        "policy": "source_gini",
        "widths": [2, 4],
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "transformers": version("transformers"),
        "torch": version("torch"),
        "files": {file.name: paired._file_digest(file) for file in assets},  # pyright: ignore[reportPrivateUsage]
    }
    model = (
        cast("Any", AutoModelForCausalLM)
        .from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32
        )
        .to("cpu")
        .train(False)
    )

    @torch.inference_mode()
    def measure(ids: Sequence[int]) -> list[float]:
        if len(ids) < 2:
            return [0.0] * len(ids)
        limit = getattr(model.config, "max_position_embeddings", None)
        if isinstance(limit, int) and len(ids) > limit:
            raise ValueError(f"Source has {len(ids)} tokens, exceeding the context model limit of {limit}.")
        result = [0.0]
        cache = None
        # Each prefix predicts the next source token. Bound the vocabulary-sized
        # logits tensor while carrying the preceding context across chunks.
        for offset in range(0, len(ids) - 1, 24):
            end = min(offset + 24, len(ids) - 1)
            tokens = torch.tensor([list(ids[offset:end])], device="cpu")
            output = model(input_ids=tokens, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            if end < len(ids) - 1 and cache is None:
                raise ValueError("The context model must support a causal cache for multi-chunk sources.")
            probabilities = output.logits[0].float().softmax(dim=-1)
            result.extend((1 - probabilities.square().sum(dim=-1)).clamp(0, 1).tolist())
        return result

    return measure, receipt


def _retained_run_rank(source: tuple[int, ...], width: int) -> Callable[[tuple[int, ...]], RunPriority]:
    """Prefer shorter exact source runs, then less clustered overlap."""
    positions: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for offset in range(len(source) - width + 1):
        positions[source[offset : offset + width]].append(offset)
    source_counts = {context: len(starts) for context, starts in positions.items()}
    source_windows = sum(source_counts.values())

    def measure(candidate: tuple[int, ...]) -> RunPriority:
        longest = 0
        squared_lengths = 0
        candidate_counts: Counter[tuple[int, ...]] = Counter()
        for offset in range(len(candidate) - width + 1):
            context = candidate[offset : offset + width]
            candidate_counts[context] += 1
            longest_here = 0
            for start in positions.get(context, []):
                run = width
                limit = min(len(source) - start, len(candidate) - offset)
                while run < limit and source[start + run] == candidate[offset + run]:
                    run += 1
                longest_here = max(longest_here, run)
            longest = max(longest, longest_here)
            squared_lengths += longest_here**2
        overlap = sum(min(source_counts.get(context, 0), count) for context, count in candidate_counts.items())
        possible = max(source_windows, candidate_counts.total(), 1)
        return -longest, -squared_lengths, 1 - overlap / possible

    return measure


def _layout(spans: tuple[text.TextSpan, ...]) -> list[tuple[list[str], list[str]]]:
    return [
        text_api._exact_sentence_slots(span.text.strip())  # pyright: ignore[reportPrivateUsage]
        for span in spans
        if not span.locked
    ]


def _leading_vectors(
    original: tuple[str, ...], choices: list[list[str]], drafts: Sequence[Sequence[str]]
) -> Iterator[tuple[str, ...]]:
    """Enumerate vectors with the fewest retained slots and most draft matches."""
    changed = [
        [value for value in values if value != sentence] or values
        for sentence, values in zip(original, choices, strict=True)
    ]
    if not drafts:
        yield from product(*changed)
        return
    coverage = [tuple(item in values for item, values in zip(draft, changed, strict=True)) for draft in drafts]
    maximum = max(map(sum, coverage))
    for draft, matches in zip(drafts, coverage, strict=True):
        if sum(matches) != maximum:
            continue
        restricted = [
            [item] if matches_slot else values
            for item, matches_slot, values in zip(draft, matches, changed, strict=True)
        ]
        yield from product(*restricted)


def _select(
    source: str,
    options: list[list[str]],
    encode: Callable[[str], Sequence[int]],
    *,
    first_admitted: bool = False,
    drafts: Sequence[Sequence[str]] = (),
    complete_draft_only: bool = False,
    retained_run_width: int | None = None,
    context_weights: Sequence[float] | Callable[[Sequence[int]], Sequence[float]] | None = None,
) -> dict[str, str | int | None]:
    if retained_run_width is not None and retained_run_width < 2:
        raise ValueError("Retained-run width must be at least two tokens.")
    spans = text.split_protected_text_spans(source)
    prose = tuple(span.text.strip() for span in spans if not span.locked)
    layout = _layout(spans)
    original = tuple(sentence for sentences, _ in layout for sentence in sentences)
    original_keys = {text_api._source_sentence_key(sentence) for sentence in original}  # pyright: ignore[reportPrivateUsage]
    if len(options) != len(original):
        raise ValueError("Provide one option list per unprotected source sentence.")
    if any(len(draft) != len(original) for draft in drafts):
        raise ValueError("Each supporting draft must align with the unprotected source sentences.")

    def admitted(sentence: str, value: str) -> bool:
        candidate_keys = text_api._candidate_sentence_keys(value)  # pyright: ignore[reportPrivateUsage]
        return bool(
            value
            and value == value.strip()
            and (value == sentence or original_keys.isdisjoint(candidate_keys))
            and text_api._exact_sentence_slots(value)[0] == [value]  # pyright: ignore[reportPrivateUsage]
            and text.verify_text_rewrite_facts(sentence, value)
        )

    choices = [
        [value for value in dict.fromkeys(values) if admitted(sentence, value)]
        for sentence, values in zip(original, options, strict=True)
    ]

    def assemble(vector: tuple[str, ...]) -> str | None:
        if vector == original:
            return source
        slots = iter(vector)
        replacements = tuple(next(slots) + "".join(gap + next(slots) for gap in gaps) for _, gaps in layout)
        try:
            result, _ = text._rewrite_document_spans(  # pyright: ignore[reportPrivateUsage]
                spans, prose, replacements, None, None
            )
        except RuntimeError:
            return None
        output = result.cleaned_text
        assembled = _layout(text.split_protected_text_spans(output))
        return output if tuple(item for group, _ in assembled for item in group) == vector else None

    if complete_draft_only:
        complete: list[tuple[str, ...]] = []
        for draft in map(tuple, drafts):
            if not all(
                old != option and option in values for old, option, values in zip(original, draft, choices, strict=True)
            ):
                continue
            output = assemble(draft)
            if output is not None and output != source and text.verify_text_rewrite_facts(source, output):
                complete.append(draft)
        drafts = complete

    source_tokens = tuple(encode(source))
    if callable(context_weights):
        context_weights = context_weights(source_tokens) if all(choices) else None
    overlap = _context_overlap(source_tokens, context_weights) if context_weights is not None else None
    source_windows = [_windows(source_tokens, width) for width in WIDTHS]
    run_rank = _retained_run_rank(source_tokens, retained_run_width) if retained_run_width is not None else None

    def rank(output: str, retained: int, vector: tuple[str, ...]) -> Rank:
        tokens = tuple(encode(output))
        coverage = [
            len(windows - _windows(tokens, width)) / max(len(windows), 1)
            for width, windows in zip(WIDTHS, source_windows, strict=True)
        ]
        draft_matches = max(
            (sum(sentence == item for sentence, item in zip(draft, vector, strict=True)) for draft in drafts),
            default=0,
        )
        return (
            -retained,
            draft_matches,
            -overlap(tokens) if overlap is not None else 0.0,
            run_rank(tokens) if run_rank is not None else (0, 0, 0.0),
            sum(coverage) / len(coverage),
            min(coverage),
            -abs(len(tokens) - len(source_tokens)),
            paired.text_digest(output),
        )

    def ranked_drafts(vectors: Iterator[tuple[str, ...]]) -> Iterator[RankedDraft]:
        for vector in vectors:
            output = assemble(vector)
            if output is not None:
                retained = sum(before == after for before, after in zip(original, vector, strict=True))
                yield rank(output, retained, vector), output

    def ordered_drafts() -> Iterator[RankedDraft]:
        ranked = ranked_drafts(product(*choices))
        if not first_admitted:
            yield from ranked
            return
        leading = set(_leading_vectors(original, choices, drafts))
        yield from sorted(ranked_drafts(iter(leading)), key=lambda item: item[0], reverse=True)
        remaining = (vector for vector in product(*choices) if vector not in leading)
        yield from sorted(ranked_drafts(remaining), key=lambda item: item[0], reverse=True)

    best: tuple[Rank, str] | None = None
    eligible = 0
    checked = 0
    for score, output in ordered_drafts():
        checked += 1
        if output != source and not text.verify_text_rewrite_facts(source, output):
            continue
        eligible += 1
        if best is None or score > best[0]:
            best = score, output
        if first_admitted:
            break
    accounting = {"checked": checked} if first_admitted else {"eligible": eligible}
    if best is None:
        return {"output": None, **accounting}
    score, output = best
    if drafts:
        accounting["draft_matches"] = score[1]
    return {"output": output, **accounting, "retained": -score[0], "sha256": score[-1]}


def _string_matrix(value: object, name: str) -> list[list[str]]:
    if not isinstance(value, list) or any(
        not isinstance(group, list) or any(not isinstance(item, str) for item in cast("list[object]", group))
        for group in cast("list[object]", value)
    ):
        raise ValueError(f"{name} must be an array of string arrays.")
    return cast("list[list[str]]", value)


def freeze(
    bank: Path,
    tokenizer_file: Path,
    output: Path,
    *,
    first_admitted: bool = False,
    complete_draft_only: bool = False,
    retained_run_width: int | None = None,
    context_weight_model: Path | None = None,
    uniform_contexts: bool = False,
) -> None:
    from tokenizers import Tokenizer

    data, digest = paired._read(bank)  # pyright: ignore[reportPrivateUsage]
    cases = cast("dict[str, object]", data).get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("The bank must contain a nonempty cases array.")
    tokenizer_bytes = tokenizer_file.read_bytes()
    tokenizer_json = tokenizer_bytes.decode("utf-8")
    tokenizer_digest = paired.text_digest(tokenizer_json)
    if context_weight_model is not None and uniform_contexts:
        raise ValueError("Choose one context weighting policy per selection receipt.")
    weighting: dict[str, object] = {}
    source_weights = None
    if context_weight_model is not None:
        source_weights, weighting = _uncertainty_model(context_weight_model, tokenizer_digest)
    elif uniform_contexts:
        weighting = {"policy": "uniform", "widths": [2, 4]}
    try:
        configured = context_weight_model is not None or (
            uniform_contexts
            and any((tokenizer_file.parent / name).is_file() for name in ("config.json", "tokenizer_config.json"))
        )
        if configured:
            tokenizer = _context_tokenizer(tokenizer_file)
        else:
            tokenizer = cast("Tokenizer", Tokenizer.from_str(tokenizer_json))  # pyright: ignore[reportUnknownMemberType]
        if weighting:
            effective = paired.text_digest(cast("Any", tokenizer).to_str())
            if context_weight_model is not None and tokenizer_file.parent.resolve() != context_weight_model.resolve():
                expected = _context_tokenizer(context_weight_model / "tokenizer.json")
                if effective != paired.text_digest(cast("Any", expected).to_str()):
                    raise ValueError("The context model and bank have different tokenizer configurations.")
            weighting["effective_tokenizer_sha256"] = effective
            weighting["tokenizers"] = version("tokenizers")
            if configured:
                weighting["transformers"] = version("transformers")
    except Exception as error:
        raise ValueError(f"Invalid tokenizer file {tokenizer_file}: {error}") from error

    def encode(value: str) -> list[int]:
        return cast("list[int]", tokenizer.encode(value, add_special_tokens=False).ids)  # pyright: ignore[reportUnknownMemberType]

    def measure_contexts(tokens: Sequence[int]) -> Sequence[float]:
        return source_weights(tokens) if source_weights is not None else [1.0] * len(tokens)

    selected: dict[str, dict[str, str | int | None]] = {}
    for case in cast("list[object]", cases):
        if not isinstance(case, dict):
            raise ValueError("Each case must be an object.")
        item = cast("dict[str, object]", case)
        identifier, source, options = (item.get(key) for key in ("id", "source", "options"))
        if not isinstance(identifier, str) or not identifier.strip() or identifier in selected:
            raise ValueError("Every case must have a unique nonempty string ID.")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Every case must have nonempty source text.")
        selected[identifier] = {
            "source_sha256": paired.text_digest(source),
            **_select(
                source,
                _string_matrix(options, "Options"),
                encode,
                first_admitted=first_admitted,
                drafts=_string_matrix(item.get("drafts", []), "Drafts"),
                complete_draft_only=complete_draft_only,
                retained_run_width=retained_run_width,
                context_weights=measure_contexts if weighting else None,
            ),
        }
    paired._write(  # pyright: ignore[reportPrivateUsage]
        output,
        {
            "bank_sha256": digest,
            "tokenizer_sha256": tokenizer_digest,
            "worker_sha256": paired._file_digest(Path(__file__)),  # pyright: ignore[reportPrivateUsage]
            "validation_sha256": {
                path.name: paired._file_digest(path)  # pyright: ignore[reportPrivateUsage]
                for path in (Path(getfile(text)), Path(getfile(text_api)))
            },
            "verification": "first_admitted" if first_admitted else "exhaustive",
            **({"draft_priority": "complete_only"} if complete_draft_only else {}),
            **({"retained_run_width": retained_run_width} if retained_run_width is not None else {}),
            **({"context_weighting": weighting} if weighting else {}),
            "selections": selected,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Prepared sentence option bank")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json")
    parser.add_argument("--output", type=Path, required=True, help="New selection receipt")
    parser.add_argument("--first-admitted", action="store_true", help="Check whole documents in rank order")
    parser.add_argument(
        "--complete-draft-only",
        action="store_true",
        help="Give draft priority only to complete, admissible drafts with every slot rewritten",
    )
    parser.add_argument(
        "--retained-run-width",
        type=int,
        help="Minimum exact token run to measure before ranking by token window displacement",
    )
    context = parser.add_mutually_exclusive_group()
    context.add_argument(
        "--context-weight-model", type=Path, help="Weight retained 2- and 4-token contexts with a local causal LM"
    )
    context.add_argument("--uniform-contexts", action="store_true", help="Count the same contexts with equal weights")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        freeze(
            args.input,
            args.tokenizer,
            args.output,
            first_admitted=args.first_admitted,
            complete_draft_only=args.complete_draft_only,
            retained_run_width=args.retained_run_width,
            context_weight_model=args.context_weight_model,
            uniform_contexts=args.uniform_contexts,
        )
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        log.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
