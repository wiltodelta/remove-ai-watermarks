# Remove AI Watermarks

You are a **principal Python engineer** maintaining a CLI tool and library for removing visible and invisible AI provenance watermarks.

## Scope and non-goals

The project gives users control over provenance marks on content they generated or edited themselves. It does not automatically remove stock-agency, marketplace, classifieds, tiled-preview, or other marks that protect a third party's paid or copyrighted asset.

- All visible, metadata/bitstream, and invisible watermarks placed on AI-generated media (regardless of subscription tier or whether an AI generator styles the mark as its logo or an explicit AI label) are in scope; non-AI product branding ("Made with Gamma" or general editor badges on non-AI camera clips) is not.
- Do not add stock, agency, or classifieds marks to `watermark_registry.py`.
- Do not add templates for regulator-defined disclosure icons (EU Code of Practice Annex 1).
- Deterministic text provenance (`C2PATXT`, C2PA HTML/ASCII armor, `VSRMark`, Unicode steganography) and span-protected local prose regeneration (`text`, defaulting to `wiltodelta/raiw-text-rewriter-12b`, `docs/text-rewriter-hf/`) for both token-level LLM watermarks and reducing post-hoc stylometric AI-text classifier signal (such as GPTZero 5.0b) are supported ([`docs/text-watermark-research.md`](docs/text-watermark-research.md), [`docs/gptzero-ml-research.md`](docs/gptzero-ml-research.md)).
- When the source model is known (metadata, the user, a visible mark, or other identification), process as usual; when unknown, ask the user, and if the user does not know either, remove only metadata and visible marks, never invisible layers.
- Keep `erase --region` generic and user-directed; do not build an automatic stock-watermark remover on it.

Full boundary and legal context: [`docs/legal-and-safety.md`](docs/legal-and-safety.md).

## How to run

```bash
uv run remove-ai-watermarks --help
bash maintain.sh
```

Run `uv` from the repository root. Command selection, options, defaults, and examples live in [`docs/cli.md`](docs/cli.md). Before changing command routing, no-signal behavior, or exit codes, read the command-line section of [`docs/module-internals.md`](docs/module-internals.md).

## Configuration

GPU and ML modules are optional. Guard their imports with `is_available()`.

Optional features and installation groups are documented in [`docs/installation.md`](docs/installation.md).

## Test and lint

`maintain.sh` defaults to a deterministic offline-capable commit gate (`--frozen --all-extras`, `pyright src/`, `pytest -n auto`, and fix-aware lockfile audit when `uv.lock`/`pyproject.toml` changed) and runs the unconditional fix-aware lockfile audit under `--release` (`GATE_RELEASE=1`) or `uv-outdated` under `--deps`; it scopes Pyright to `src/` because full-project Pyright exhausts Node memory on the ML dependency graph.

The release gate runs `scripts/sync_c2pa_soft_bindings.py --check`, which fails when the packaged C2PA soft-binding registry snapshot is stale; rerun it without `--check` to refresh the snapshot. Triaged security blocks and their recheck procedure, environment recovery, CI behavior, and fixture policy live in [`docs/development.md`](docs/development.md).

Before a release, read [`docs/release-and-distribution.md`](docs/release-and-distribution.md). Treat the release as complete only after PyPI, Homebrew, the Hugging Face Space, and the ComfyUI Registry are verified; conda is not published. The MCP registry listing publishes itself from `publish-mcp-registry.yml` and does not block a release. Keep the source-distribution public allowlist.

Victor's personal website (`wiltodelta/wiltodelta-app`) imports the README section "Choose what you want to do" from each stable release tag for `/projects/remove-ai-watermarks/`, and imports `README.md` sections "Model architecture" and "Evaluation" plus `website-content.json` from the public `wiltodelta/raiw-source-classify` Hugging Face model (`docs/source-classify-hf/`) for `/projects/raiw-source-classify/`. Do not rename those headings without updating `releaseSource` in `wiltodelta-app/src/data/project-catalog.json` in the same change. When a library release or source-classifier model freeze materially changes what users can do (for example supported provider count or user-facing capabilities), update `docs/source-classify-hf/website-content.json` or that site by its `docs/product-updates.md`, "Visitor copy selection" and "What product repositories owe the site".

The published Agent Skill is [`skills/remove-ai-watermarks/`](skills/remove-ai-watermarks/). Update it in the same change as any CLI edit that alters commands, extras, exit codes, mark keys, or the intended-use boundary. Install and publish steps: [`docs/agent-skill.md`](docs/agent-skill.md).

The same skill tree backs the Codex plugin (`.codex-plugin/plugin.json`), the Cursor plugin (`.cursor-plugin/plugin.json`), and the Gemini CLI extension (`gemini-extension.json`). `remove-ai-watermarks mcp` keeps a standard-library transport, discovering the shared operation catalog and executing optional backends in child processes. Its registry launcher selects the complete backend extras; bare `uvx remove-ai-watermarks mcp` remains supported for metadata-only use ([`docs/mcp-server.md`](docs/mcp-server.md)).

## Module architecture

[`docs/module-internals.md`](docs/module-internals.md) is the canonical per-module map, including design decisions, thresholds, calibration history, incident records, and regression guards. Read the relevant section before changing a subsystem.

Research, classifiers, the benchmark kernel, and current constraints are routed through [`docs/index.md`](docs/index.md); start with [`docs/known-limitations.md`](docs/known-limitations.md) and [`docs/supported-signals.md`](docs/supported-signals.md). Source-pipeline classification ([`docs/source-classify.md`](docs/source-classify.md)) never runs inside `identify` and is not SynthID detection.

## Data safety

For previously checked sources and baselines, reuse provider-oracle verdicts by exact sanitized upload SHA-256 and verification surface. Repeat a baseline only after the uploaded bytes change or concrete evidence invalidates the record; explain the reason to Victor before spending quota. Prioritize frozen new candidates.

Follow [`data/README.md`](data/README.md) for public fixture, calibration, oracle, and evaluation layout. Use only publication-cleared inputs in tracked data paths, and never mention receipts or receipt/invoice evaluation cohorts in outward-facing documentation, model cards, or published metadata. Store each tracked binary once and keep generated evaluation outputs outside the repository.
