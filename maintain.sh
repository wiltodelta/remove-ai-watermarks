#!/usr/bin/env bash
# Two-tier deterministic quality gate for remove-ai-watermarks.
# Modes:
#   ./maintain.sh            deterministic commit gate (--frozen --all-extras; audits lockfile only when changed)
#   ./maintain.sh --release  full release gate (or GATE_RELEASE=1): --all-extras, pyright src/, full suite, fix-aware audit
#   ./maintain.sh --deps     dependency freshness (uv-outdated) + fix-aware security audit

set -euo pipefail
cd "$(dirname "$0")"

MODE="commit"
for arg in "$@"; do
  case "$arg" in
    --release) MODE="release" ;;
    --deps) MODE="deps" ;;
    *) echo "usage: $0 [--release|--deps]" >&2; exit 2 ;;
  esac
done
if [ "${GATE_RELEASE:-0}" = "1" ]; then
  MODE="release"
fi

run_fix_aware_audit() {
  if [ -x "$HOME/.claude/bin/audit-lockfile.py" ]; then
    "$HOME/.claude/bin/audit-lockfile.py" uv --cwd .
    return
  fi
  python3 - <<'PY'
import json, subprocess, sys
proc = subprocess.run(["uv", "audit", "--locked", "--output-format", "json"], capture_output=True, text=True)
if proc.returncode not in (0, 1):
    sys.stderr.write(proc.stderr or proc.stdout)
    sys.exit(2)
data = json.loads(proc.stdout)
vulns = data.get("vulnerabilities", [])
adverse = data.get("adverse_statuses", [])
fixable = [v for v in vulns if v.get("fix_versions")]
for v in vulns:
    dep = v.get("dependency", {})
    fixes = v.get("fix_versions") or []
    tag = "BLOCK" if fixes else "REPORT"
    print(f"[{tag}] {dep.get('name')} {dep.get('version')} - {v.get('display_id') or v.get('id')} ({'fixed in ' + ', '.join(fixes) if fixes else 'no fix available'})")
for item in adverse:
    print(f"[BLOCK] adverse status: {item}")
if fixable or adverse:
    sys.exit(1)
PY
}

if [ "$MODE" = "deps" ]; then
  uvx uv-outdated
  run_fix_aware_audit
  exit 0
fi

if [ "$MODE" = "release" ]; then
  uv sync --all-extras
  uv run python scripts/sync_c2pa_soft_bindings.py --check
else
  uv sync --frozen --all-extras
fi

run_in_gate_slot() {
  if [ -x "$HOME/.claude/bin/gate-slot.py" ]; then
    "$HOME/.claude/bin/gate-slot.py" gate -- "$@"
  else
    "$@"
  fi
}

PYTEST_WORKERS="${PYTEST_WORKERS:-4}"

uv run ruff check --fix
uv run ruff format
# Scoped to src/: a full-project pyright run OOM-crashes node on this ML-heavy repo.
run_in_gate_slot bash -c 'set -euo pipefail; uv run pyright src/ && uv run pytest -n "$1" --durations=10' _ "$PYTEST_WORKERS"

lock_changed=0
if ! git diff --quiet HEAD -- uv.lock pyproject.toml 2>/dev/null; then
  lock_changed=1
fi
if [ "$MODE" = "release" ] || [ "$lock_changed" -eq 1 ]; then
  run_fix_aware_audit
fi
