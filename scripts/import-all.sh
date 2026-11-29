#!/usr/bin/env bash
# import-all.sh — Deploy the essay-scorer agent to watsonx Orchestrate.
#
# Usage:
#   chmod +x scripts/import-all.sh
#   ./scripts/import-all.sh
#
# Prerequisites:
#   1. ibm-watsonx-orchestrate installed in venv  (pip install ibm-watsonx-orchestrate)
#   2. Target environment activated               (orchestrate env activate <name>)
#
# After import, capture the agent UUID for your .env:
#   orchestrate agents list -v   →  copy the `id` field for essay_scorer_agent
#   Then set WXO_AGENT_ID=<uuid> in your .env file.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Activate venv (look in repo root first, then one level up)
if [[ -f "$REPO_ROOT/venv/bin/activate" ]]; then
    source "$REPO_ROOT/venv/bin/activate"
elif [[ -f "$REPO_ROOT/../venv/bin/activate" ]]; then
    source "$REPO_ROOT/../venv/bin/activate"
else
    echo "ERROR: venv not found. Run: python -m venv venv && pip install ibm-watsonx-orchestrate"
    exit 1
fi

echo "==> Active environment:"
orchestrate env list

echo ""
echo "==> Importing essay_scorer_agent..."
orchestrate agents import -f "$REPO_ROOT/agents/essay_scorer_agent.yaml"

echo ""
echo "==> Done. Capture the agent UUID:"
orchestrate agents list -v | grep -A 5 "essay_scorer_agent" || true
echo ""
echo "Set WXO_AGENT_ID=<uuid> in your .env file, then set LLM_PROVIDER=watsonx_orchestrate."
