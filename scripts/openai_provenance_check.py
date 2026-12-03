#!/usr/bin/env python3
"""Retired uploader. Use ``scripts/provider_oracles.py check-openai`` instead.

It posted the raw file and its name, without metadata stripping, an
acknowledgement, or an upload hash, so it now refuses before reading anything.
"""

from __future__ import annotations

REPLACEMENT = (
    "scripts/openai_provenance_check.py is retired; use: uv run python scripts/provider_oracles.py check-openai"
)


def main() -> None:
    raise SystemExit(REPLACEMENT)


if __name__ == "__main__":
    main()
