#!/usr/bin/env bash
# End-to-end walkthrough, fully offline (mock adapter):
# baseline -> candidate fails gate -> fix passes -> four-eyes approval -> promote
# -> drift alert -> rollback -> audit verification.
set -euo pipefail
cd "$(dirname "$0")/.."

export MGG_DB_URL="${MGG_DB_URL:-sqlite:///demo.db}"
rm -f demo.db eval-report.html

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
NAME=earnings-assistant

step "0. Baseline v1 (mock-fin-base) goes through the full path and reaches production"
mgg register --name $NAME --model-id mock-fin-base --prompts examples/prompts/v1-baseline.yaml \
  --submitter alice --owner research-ai --risk-tier high --dataset-version news-2025-03
mgg evaluate $NAME@v1 --actor ci-bot
mgg gate $NAME@v1 --actor ci-bot
mgg approve $NAME@v1 --approver bob --comment "baseline reviewed"
mgg approve $NAME@v1 --approver carol --comment "model risk sign-off"
mgg promote $NAME@v1 --actor release-mgr --reason "CHG-1001 initial release"

step "1. Register candidate v2: stronger model + 'cleaned up' prompt"
mgg register --name $NAME --model-id mock-fin-pro --prompts examples/prompts/v2-refactor.yaml \
  --submitter alice --owner research-ai --risk-tier high --dataset-version news-2025-03

step "2. Evaluate v2"
mgg evaluate $NAME@v2 --actor ci-bot

step "3. Gate v2 -> FAILS (schema validity + extraction regression); v2 is rejected"
mgg gate $NAME@v2 --actor ci-bot || echo "(gate exited with code $? as expected)"

step "4. Fix: v3 restores the JSON-only contract; evaluate and gate -> PASSES"
mgg register --name $NAME --model-id mock-fin-pro --prompts examples/prompts/v3-fixed.yaml \
  --submitter alice --owner research-ai --risk-tier high --dataset-version news-2025-03
mgg evaluate $NAME@v3 --actor ci-bot
mgg gate $NAME@v3 --actor ci-bot
mgg report 1 3 -o eval-report.html

step "5. Four-eyes: the submitter cannot approve her own change"
mgg approve $NAME@v3 --approver alice --comment "lgtm" || echo "(blocked as expected)"

step "6. Two independent approvals (high risk tier), then promote"
mgg approve $NAME@v3 --approver bob --comment "eval diff reviewed"
mgg approve $NAME@v3 --approver carol --comment "model risk sign-off"
mgg promote $NAME@v3 --actor release-mgr --reason "CHG-1002 upgrade to mock-fin-pro"
mgg list

step "7. Two weeks of production traffic; the market regime shifts on day 8"
mgg simulate-traffic $NAME --days 14 --per-day 120 --shift-from-day 8
mgg drift-check $NAME --actor monitor-bot

step "8. Roll back to the previous production version"
mgg rollback $NAME --actor oncall-dan --reason "INC-2042 drift alert on v3; restore v1 pending re-eval"
mgg list

step "9. Audit trail"
mgg audit-log --limit 12
mgg audit-verify
