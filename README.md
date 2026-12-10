# model-governance-gate

[![CI](https://github.com/sonal0212/model-governance-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/sonal0212/model-governance-gate/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A release gate for model and prompt changes. Every candidate version is evaluated on a
versioned golden set, compared with the production model in a paired A/B test, gated by
a per-risk-tier policy, approved by two people other than its author, and then monitored
from a stream of inference events for drift and live performance. Every run and every
lifecycle change is mirrored to **MLflow** (experiment tracking and Model Registry), and
every governance action lands in a hash-chained audit log.

It runs offline: a deterministic mock model adapter is the default, and MLflow uses a
local SQLite store, so the walkthrough and the tests need no API keys or servers.

## What it does

| Area | Implementation |
|---|---|
| **Versioning** | Immutable versions in SQL: provider, model id, prompt bundle, params, fingerprint (SHA-256 of all four), dataset and eval-set version, owner, risk tier. Identical configurations are rejected. |
| **Experiment tracking** | Each eval run is an MLflow run: params (model/prompt version, eval-set version, suite hashes), per-suite metrics, the HTML eval report and the model config as artifacts, tags for risk tier and gate result. |
| **Model Registry** | The first evaluation registers an MLflow model version. Lifecycle state is synced to version tags and the `production` / `candidate` aliases. Promotion checks that the registered artifact matches the governed fingerprint. |
| **Evaluation gate** | YAML policy per risk tier: metric floors, JSON-schema validity, max regression vs production, p95 latency, cost. |
| **A/B comparison** | Champion vs challenger on the same eval set, per suite: exact McNemar test on case correctness and a paired bootstrap CI on the score change. A significantly worse challenger fails the gate. |
| **Streaming monitoring** | `mgg monitor` consumes inference events (JSON-lines file by default, Kafka optional) in tumbling windows and computes PSI/KS feature drift, label-mix PSI, out-of-vocabulary rate, live accuracy and p95 latency. Alerts flag the model, persist a drift report, and log one MLflow step per window. |
| **Controls** | Enforced lifecycle state machine, four-eyes approval, rollback with a reason, append-only hash-chained audit log with `audit-verify`. |
| **Interfaces** | `mgg` CLI, FastAPI service (`/docs`), Docker image. |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI["mgg CLI"]
        API["FastAPI"]
    end
    CLI --> SVC
    API --> SVC

    subgraph Core["GovernanceService (all rules enforced here)"]
        SVC["workflow"]
        EV["eval runner"]
        AB["A/B test"]
        GT["gate engine"]
        AU["audit chain"]
        SVC --> EV & AB & GT & AU
    end

    EV --> AD["model adapters\nmock | openai | anthropic"]
    EV -. reads .-> SU[("evals/*.yaml")]
    GT -. reads .-> PO[("policies/gates.yaml")]
    SVC --> DB[("governance DB (SQLite / SQLAlchemy)\nsource of truth")]
    SVC -- "runs, metrics, artifacts,\nregistry tags + aliases" --> MLF[("MLflow\ntracking + Model Registry")]

    EVT["inference events\nJSONL file or Kafka"] --> MON["mgg monitor\nwindowed drift + performance"]
    MON --> SVC
```

### Lifecycle and MLflow aliases

```mermaid
stateDiagram-v2
    [*] --> draft: register
    draft --> evaluating: evaluate (MLflow run + model version)
    evaluating --> pending_approval: gate passed (alias candidate)
    evaluating --> rejected: gate failed
    pending_approval --> approved: N independent approvals
    pending_approval --> rejected: approver rejects
    approved --> production: promote (artifact verified, alias production)
    production --> deprecated: superseded
    production --> rolled_back: rollback
    deprecated --> production: restored by rollback
    rejected --> [*]
    rolled_back --> [*]
```

Details: [docs/architecture.md](docs/architecture.md) (A/B statistics, stream monitor,
MLflow mapping, audit chain) and [docs/governance-policy.md](docs/governance-policy.md)
(the controls).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
pip install -e ".[dev]"

pytest                              # 104 tests, offline
bash scripts/quickstart.sh          # the walkthrough below (about a minute)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # then open http://127.0.0.1:5000
```

### Walkthrough

Real output from [`scripts/quickstart.sh`](scripts/quickstart.sh), trimmed. The use case
`earnings-assistant` (sentiment, earnings extraction to JSON, bond Q&A) is **high** risk tier.

**0. Baseline.** v1 (`mock-fin-base`) is evaluated, gated, approved by bob and carol, and
promoted. Its eval run is MLflow run 1 and registered model version 1.

**1-3. A candidate that fails.** v2 moves to the stronger `mock-fin-pro`, but its tidied-up
prompt dropped "respond with JSON only". The gate fails on the floor, the regression check
and the A/B test:

```text
$ mgg evaluate earnings-assistant@v2 --actor ci-bot
  mlflow: run a51ad91e6b97, registered model 'earnings-assistant' version 2
$ mgg gate earnings-assistant@v2 --actor ci-bot
  [FAIL] fin_extraction.field_f1 = 0.000 (min 0.950)
  [FAIL] schema validity = 0.0% (min 100%)
  [FAIL] fin_extraction.field_f1 regressed 97.9 pts vs production (0.979 -> 0.000, max 2.0)
  [FAIL] A/B fin_extraction: 0.979 -> 0.000 (diff -0.979, 95% CI [-1.000, -0.938], McNemar p=0.000977, n=12) -> challenger_worse
  [PASS] A/B fin_sentiment: 0.900 -> 1.000 (diff +0.100, 95% CI [+0.000, +0.250], McNemar p=0.5, n=20) -> no_significant_difference
gate FAILED for earnings-assistant@v2 -> rejected            # exit code 1
```

Note the sentiment line: v2 looks better (0.90 to 1.00), but on 20 cases that is two
discordant pairs, which is not evidence of a real improvement.

**4. The fix passes.** v3 restores the JSON contract:

```text
$ mgg ab-test earnings-assistant@v1 earnings-assistant@v3
  A/B fin_extraction: 0.979 -> 1.000 (diff +0.021, 95% CI [+0.000, +0.062], McNemar p=1, n=12) -> no_significant_difference
  ...
$ mgg gate earnings-assistant@v3 --actor ci-bot
gate PASSED for earnings-assistant@v3 -> pending_approval   # MLflow alias candidate -> version 3
```

**5-6. Four-eyes, then promote.** alice (the submitter) is blocked; bob and carol approve.
Promotion downloads the config artifact that MLflow version 3 points to, recomputes its
fingerprint, and only then moves the `production` alias.

```text
$ mgg approve earnings-assistant@v3 --approver alice
error: four-eyes rule: alice submitted earnings-assistant@v3 and cannot approve it
$ mgg promote earnings-assistant@v3 --actor release-mgr --reason "CHG-1002 upgrade to mock-fin-pro"
earnings-assistant@v3 is now in production
```

**7. Streaming monitor.** Two weeks of synthetic headlines go through the production model
into `events.jsonl`; a credit-stress regime starts on day 8. The monitor consumes the stream
in windows of 200 events:

```text
$ mgg simulate-traffic earnings-assistant --out events.jsonl
$ mgg monitor earnings-assistant --source events.jsonl --window 200 --actor monitor-bot
window  0  11-26 17:40..11-28 10:13  reference  acc=100.0% p95=596ms
window  1  11-28 10:15..11-30 01:33  psi_max=0.09 label_psi=0.01 oov=0% acc=100.0% p95=597ms  OK
window  3  12-01 17:10..12-03 07:53  psi_max=0.07 label_psi=0.01 oov=0% acc=100.0% p95=597ms  OK
window  4  12-03 08:30..12-05 02:47  psi_max=7.87 label_psi=0.28 oov=59% acc=88.0% p95=592ms  ALERT
    - input feature 'char_length' PSI 1.549 >= 0.25
    - input feature 'token_count' PSI 1.472 >= 0.25
    - input feature 'avg_token_length' PSI 0.596 >= 0.25
    - ... 5 more (stored in the drift report)
  earnings-assistant@v3 flagged for re-evaluation
window  5  12-05 03:15..12-06 16:53  psi_max=9.38 label_psi=0.41 oov=65% acc=80.0% p95=591ms  ALERT
```

The model keeps answering, but its inputs have shifted and its accuracy on labelled
events fell below the 90% floor. The flag shows in `mgg list` and as the MLflow version tag
`mgg.needs_reevaluation=true`.

**8-10. Roll back, sync, verify.**

```text
$ mgg rollback earnings-assistant --actor oncall-dan --reason "INC-2042 drift alert on v3; restore v1 pending re-eval"
rolled back; earnings-assistant@v1 is in production again      # alias production -> version 1
$ mgg mlflow-sync earnings-assistant
MLflow registry in sync for earnings-assistant (0 change(s))
$ mgg audit-verify
audit chain OK: 39 entries verified
```

### What the MLflow UI shows

- **Experiments → earnings-assistant**: one run per eval (`earnings-assistant@v3 eval-3`),
  filterable with ``tags.`mgg.gate` = "failed"`` or by risk tier. Compare runs to see v1,
  v2 and v3 metrics side by side. Artifacts: `eval_report.html`, `gate_decision.json`,
  `model_config/model_config.json`.
- **The monitor run** (`earnings-assistant@v3 monitor`): charts of `max_feature_psi`,
  `label_psi`, `oov_rate`, `accuracy` and `latency_p95_ms` per window.
- **Models → earnings-assistant**: versions 1-3 with `mgg.state` tags, and the `production`
  alias on version 1 after the rollback. If someone moves an alias by hand in the UI,
  `mgg mlflow-sync` puts it back and reports the change.

### Kafka instead of a file

```bash
pip install -e ".[kafka]"
kcat -P -b localhost:9092 -t inference-events events.jsonl      # or any producer of the same JSON
mgg monitor earnings-assistant --kafka-topic inference-events --bootstrap-servers localhost:9092 --actor monitor-bot
```

`mgg monitor --source events.jsonl --follow` tails a file that another process appends to.

## API

```bash
mgg serve        # http://127.0.0.1:8000/docs
docker build -t model-governance-gate . && docker run -p 8000:8000 -v mgg-data:/data model-governance-gate
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/models` | register a version |
| `GET` | `/models`, `/models/{id or name@vN}` | inspect the registry |
| `POST` | `/models/{ref}/evaluate`, `/models/{ref}/gate` | run the suites, apply the gate |
| `GET` | `/ab-test?champion=&challenger=` | paired A/B comparison |
| `POST` | `/models/{ref}/approvals`, `/models/{ref}/promote` | four-eyes approval, promotion |
| `POST` | `/models/{ref}/inference-logs` | ingest production events |
| `POST` | `/deployments/{name}/drift-check`, `/deployments/{name}/rollback` | batch drift check, rollback |
| `GET` | `/eval-runs/{id}`, `/reports/compare` | metrics, HTML comparison |
| `GET` | `/audit`, `/audit/verify` | audit log and chain verification |

Errors map to status codes: four-eyes violation `403`, illegal transition, missing gate or
artifact mismatch `409`, invalid configuration `422`, unknown version `404`.

Real providers are supported through `--provider openai` (any OpenAI-compatible endpoint,
`OPENAI_API_KEY`) or `--provider anthropic` (`pip install -e ".[anthropic]"`); the walkthrough
does not need them.

## Design trade-offs

- **Governance DB is the source of truth, MLflow is a mirror.** Gates, approvals and the audit chain need transactional rules that MLflow does not enforce (anyone with registry access can move an alias). So the sync is one way and idempotent, MLflow outages are logged as warnings instead of blocking a release, and `mgg mlflow-sync` repairs drift. The one place it fails closed is the artifact integrity check at promotion.
- **The registered "model" is a config, not weights.** For an LLM behind an API, what changes behaviour is provider, model id, prompt and params. That JSON is the artifact the registry version points to, and its fingerprint is what gets verified.
- **Two regression checks, on purpose.** The A/B test answers "is this difference real?" but needs large effects on a 12-20 case golden set. The point-based check (max 2 pts drop for the high tier) catches smaller drops regardless of significance. Both run on identical suite content only (matching file hashes).
- **McNemar over a two-proportion z-test** because the samples are paired: same cases, two models. Only the discordant cases carry information.
- **Count-based tumbling windows and a fixed reference window.** Simple to reason about and to test. Drift is effect-size first: KS alone only warns, because at high volume it flags trivial differences.
- **No heavy infrastructure by default.** A JSON-lines file stands in for the topic; the Kafka consumer is about 30 lines behind an optional extra and is unit-tested with a fake consumer.
- **Versions are immutable.** A prompt fix is a new version with its own run, gate and approvals, so the evidence for each production configuration stays intact.

## Limitations

- The mock adapter is a rule-based stand-in. It demonstrates the pipeline; its scores say nothing about real model quality.
- Golden sets are small and synthetic, so the A/B test has little power. A real deployment needs hundreds of cases per suite.
- The Kafka path is tested against a fake consumer only, not a live broker. Offsets are auto-committed (at-least-once).
- The monitor keeps no state across restarts: the first window after a restart becomes the new reference.
- Identity comes from request fields (`--actor`, `--approver`). Production use needs an identity provider and role mapping.
- No explainability features beyond the per-feature drift breakdown and per-case eval diffs.
- Database migrations are not managed (no Alembic); the schema is created on first start.

## Project layout

```text
src/mgg/
  service.py        GovernanceService: the workflow and every control
  tracking.py       MLflow runs, registry sync, artifact fetch
  abtest.py         McNemar + paired bootstrap
  streaming.py      event sources and the windowed stream monitor
  drift.py          PSI, KS, label shift, OOV
  gates.py          policy loading and gate evaluation
  lifecycle.py      state machine
  audit.py          hash-chained audit log
  evaluation/       suites, metrics, adapters, runner
  cli.py, api.py    thin interfaces
  report.py         HTML eval reports
  simulate.py       synthetic traffic with true labels
evals/              golden suites (synthetic financial text)
policies/gates.yaml risk-tier policy, drift and A/B thresholds
scripts/quickstart.sh
tests/              pytest (offline; MLflow tests use a temporary SQLite store)
```

## License

MIT © Sonal Singh
