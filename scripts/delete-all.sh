#!/usr/bin/env bash
# delete-all.sh — Remove the essay-scorer agent from watsonx Orchestrate.
#
# Usage:
#   chmod +x scripts/delete-all.sh
#   ./scripts/delete-all.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$REPO_ROOT/venv/bin/activate" ]]; then
    source "$REPO_ROOT/venv/bin/activate"
elif [[ -f "$REPO_ROOT/../venv/bin/activate" ]]; then
    source "$REPO_ROOT/../venv/bin/activate"
fi

echo "==> Removing essay_scorer_agent..."
orchestrate agents remove -n essay_scorer_agent --kind native || true

echo "==> Done."
