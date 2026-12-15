#!/usr/bin/env bash

set -euo pipefail

uv sync --all-extras
# uv-outdated runs via uvx (isolated env), NOT `uv run`: resolving it inside the
# project env crashes and, with set -e, aborts the whole gate before
# ruff/pyright/tests.
uvx uv-outdated
# Findings and scanner failures both stop the gate, even if a success message
# preceded a failure.
uv audit --locked
uv run python scripts/sync_c2pa_soft_bindings.py --check
uv run ruff check --fix
uv run ruff format
# Scoped to src/: a full-project pyright run OOM-crashes node on this ML-heavy
# repo (see CLAUDE.md "Test and lint"); src/ is the authoritative strict gate.
uv run pyright src/
uv run pytest -n auto
