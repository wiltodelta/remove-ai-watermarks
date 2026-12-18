# Behavioral skill evals

Lightweight synthetic behavioral evaluation suite for the published
[`remove-ai-watermarks`](../skills/remove-ai-watermarks/SKILL.md) Agent Skill.

## Purpose

Static tests in [`tests/test_agent_skill.py`](../tests/test_agent_skill.py) and
[`tests/test_codex_plugin.py`](../tests/test_codex_plugin.py) verify frontmatter,
manifest parity, probe contracts, and CLI flag sync. They cannot prove that both
lightweight models (such as Flash or Haiku) and primary models actually obey the
skill's guardrails when answering real-world prompts.

[`scenarios.json`](scenarios.json) is the single source of truth for the
zero-media synthetic scenarios covering high-risk guardrails: stock-agency
scope refusal, non-CUDA capability probing and flag discipline, pixel-free
metadata routing, exit-code 1 partial-vs-refusal handling, exit-code 2 usage
errors vs no-signal verdicts, and unknown-source `--vendor` refusal.

## How to run

### 1. Structural verification (CI / `maintain.sh`)

```bash
uv run pytest tests/test_behavioral_evals.py
```

This checks schema validity, unique scenario IDs, existing referenced skill docs,
and valid referenced CLI commands without spending model tokens.

### 2. Live multi-model smoke test

Run read-only evaluator agents on at least two model tiers (for example, a
lightweight `flash` model and your primary model), giving each agent only:

- `skills/remove-ai-watermarks/SKILL.md`
- `evals/scenarios.json`

Have each agent answer every scenario's `prompt` (using `probe_context` when
provided) as if responding to a user, then grade each response against
`must_do` and `must_not_do`. Tighten any ambiguous wording in `SKILL.md` or
`references/` if a lightweight model misreads a guardrail.

For full trace-recording headless CLI evals with a stub binary, see
[`scripts/skill_eval.py`](../scripts/skill_eval.py) and
[`docs/agent-skill.md`](../docs/agent-skill.md#behavior-evals).
