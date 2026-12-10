#!/usr/bin/env bash
# End-to-end walkthrough, fully offline (mock model adapter, local MLflow store):
# baseline -> candidate fails gate (incl. A/B test) -> fix passes -> four-eyes approval
# -> promote (MLflow artifact verified) -> streaming drift monitor alerts -> rollback
# -> MLflow registry sync -> audit verification.
set -euo pipefail
cd "$(dirname "$0")/.."

export MGG_DB_URL="${MGG_DB_URL:-sqlite:///demo.db}"
export MGG_MLFLOW_TRACKING_URI="${MGG_MLFLOW_TRACKING_URI:-sqlite:///mlflow.db}"
export MGG_MLFLOW_ARTIFACT_ROOT="${MGG_MLFLOW_ARTIFACT_ROOT:-mlruns}"
# Start from a clean slate (only local SQLite files are removed).
for url in "$MGG_DB_URL" "$MGG_MLFLOW_TRACKING_URI"; do
  case "$url" in sqlite:///*) rm -f "${url#sqlite:///}" ;; esac
done
rm -rf "$MGG_MLFLOW_ARTIFACT_ROOT" eval-report.html events.jsonl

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

step "2. Evaluate v2 (logged as an MLflow run, registered as MLflow model version 2)"
mgg evaluate $NAME@v2 --actor ci-bot

step "3. Gate v2 -> FAILS (schema validity, regression, A/B significantly worse); v2 is rejected"
mgg gate $NAME@v2 --actor ci-bot || echo "(gate exited with code $? as expected)"

step "4. Fix: v3 restores the JSON-only contract; A/B against production, then gate -> PASSES"
mgg register --name $NAME --model-id mock-fin-pro --prompts examples/prompts/v3-fixed.yaml \
  --submitter alice --owner research-ai --risk-tier high --dataset-version news-2025-03
mgg evaluate $NAME@v3 --actor ci-bot
mgg ab-test $NAME@v1 $NAME@v3
mgg gate $NAME@v3 --actor ci-bot
mgg report 1 3 -o eval-report.html

step "5. Four-eyes: the submitter cannot approve her own change"
mgg approve $NAME@v3 --approver alice --comment "lgtm" || echo "(blocked as expected)"

step "6. Two independent approvals (high risk tier), then promote (MLflow artifact is verified)"
mgg approve $NAME@v3 --approver bob --comment "eval diff reviewed"
mgg approve $NAME@v3 --approver carol --comment "model risk sign-off"
mgg promote $NAME@v3 --actor release-mgr --reason "CHG-1002 upgrade to mock-fin-pro"
mgg list

step "7. Stream two weeks of production inference events; the market regime shifts on day 8"
mgg simulate-traffic $NAME --out events.jsonl --days 14 --per-day 120 --shift-from-day 8
mgg monitor $NAME --source events.jsonl --window 200 --actor monitor-bot

step "8. Roll back to the previous production version"
mgg rollback $NAME --actor oncall-dan --reason "INC-2042 drift alert on v3; restore v1 pending re-eval"
mgg list

step "9. MLflow registry mirrors governance state (aliases: production / candidate)"
mgg mlflow-sync $NAME

step "10. Audit trail"
mgg audit-log --limit 12
mgg audit-verify

cat <<EOF

Done. Open the MLflow UI to see the same story (runs, metrics, report artifacts, registry):
  mlflow ui --backend-store-uri $MGG_MLFLOW_TRACKING_URI --port 5000
  -> http://127.0.0.1:5000  (Experiments: $NAME, Models: $NAME)
EOF
