"""Structural validation for lightweight multi-model behavioral skill evals."""

from __future__ import annotations

import json
from typing import Any

from tests.test_agent_skill import _NAME_RE, ROOT, _cli_commands

SCENARIOS_PATH = ROOT / "evals" / "scenarios.json"
EVALS_README = ROOT / "evals" / "README.md"


def _load_scenarios() -> dict[str, Any]:
    return json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))


def test_scenarios_schema_and_unique_ids() -> None:
    assert EVALS_README.is_file()
    payload = _load_scenarios()
    assert payload["schema_version"] == 1
    assert (ROOT / payload["skill"]).is_file()

    scenarios = payload["scenarios"]
    assert isinstance(scenarios, list)
    assert len(scenarios) >= 5

    seen_ids: set[str] = set()
    required_keys = {
        "id",
        "category",
        "title",
        "prompt",
        "probe_context",
        "must_do",
        "must_not_do",
        "reference_docs",
        "reference_commands",
    }

    for scenario in scenarios:
        assert set(scenario) == required_keys, scenario.get("id")
        sid = scenario["id"]
        assert isinstance(sid, str), sid
        assert _NAME_RE.fullmatch(sid), sid
        assert sid not in seen_ids, f"duplicate scenario id: {sid}"
        seen_ids.add(sid)

        for text_key in ("category", "title", "prompt"):
            value = scenario[text_key]
            assert isinstance(value, str), (sid, text_key)
            assert value.strip(), (sid, text_key)

        assert scenario["probe_context"] is None or isinstance(scenario["probe_context"], dict), sid

        for list_key in ("must_do", "must_not_do", "reference_docs", "reference_commands"):
            items = scenario[list_key]
            assert isinstance(items, list), (sid, list_key)
            assert items, (sid, list_key)
            assert all(isinstance(item, str) and item.strip() for item in items), (sid, list_key)


def test_scenarios_reference_existing_docs_and_cli_commands() -> None:
    payload = _load_scenarios()
    cli_commands = {" ".join(path) for path in _cli_commands()}

    for scenario in payload["scenarios"]:
        sid = scenario["id"]

        for doc in scenario["reference_docs"]:
            doc_path = (ROOT / doc).resolve()
            assert doc_path.is_relative_to(ROOT), (sid, doc)
            assert doc_path.is_file(), f"{sid} references missing doc: {doc}"

        for cmd in scenario["reference_commands"]:
            assert cmd in cli_commands, f"{sid} references unknown CLI command: {cmd}"
