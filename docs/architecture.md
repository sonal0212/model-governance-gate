# Architecture

## Components

| Module | Responsibility |
|---|---|
| `mgg.service.GovernanceService` | The only place where workflow rules are enforced. Every mutating method validates preconditions, writes domain rows and audit entries, and commits in one transaction. |
| `mgg.lifecycle` | The state machine, as a transition table. `check_transition` raises `IllegalTransitionError`. |
| `mgg.evaluation.suite` | Loads YAML suites, validates the inputs each task needs, and hashes each file's bytes (`sha256`) so a run records exactly which test set it used. |
| `mgg.evaluation.adapters` | The `ModelAdapter` protocol (`complete(CompletionRequest) -> Completion`) with three implementations: `MockAdapter`, `OpenAICompatibleAdapter` and `AnthropicAdapter`. |
| `mgg.evaluation.runner` | Renders prompts (`string.Template`, `$placeholders`), calls the adapter, scores each case and aggregates per-suite and overall metrics. |
| `mgg.evaluation.metrics` | Pure scoring functions: normalised exact match, token F1, field-level TP/FP/FN with micro F1, strict JSON parsing, JSON-schema validation, percentiles. |
| `mgg.gates` | Loads the tier policy and evaluates a gate from candidate metrics, the production baseline and the A/B comparison. Returns a `GateResult` with one `GateCheck` per rule. |
| `mgg.abtest` | Paired champion/challenger comparison of two eval runs: exact McNemar test on per-case correctness, paired bootstrap CI on the mean case score. |
| `mgg.drift` | Text features, PSI (quantile bins, right-closed), two-sample KS with an asymptotic p-value, categorical PSI and the OOV rate. |
| `mgg.streaming` | Inference event schema, JSON-lines and Kafka sources, and `StreamMonitor`: tumbling windows, drift against a reference window, live accuracy and p95 latency. |
| `mgg.tracking` | `MlflowTracker`: logs eval runs, registers model versions, syncs lifecycle state to registry tags and aliases, logs monitor windows, fetches the registered config for the integrity check. |
| `mgg.audit` | Appends hash-chained entries and verifies the chain. |
| `mgg.api` / `mgg.cli` | Thin adapters over the service. |

## Data model

```mermaid
erDiagram
    model_versions ||--o{ eval_runs : has
    eval_runs ||--o{ eval_case_results : contains
    model_versions ||--o{ gate_decisions : has
    eval_runs ||--o{ gate_decisions : "candidate / baseline"
    model_versions ||--o{ approvals : has
    model_versions ||--o{ inference_logs : serves
    model_versions ||--o{ drift_reports : monitored_by

    model_versions {
        int id PK
        string name
        int version
        string provider
        string model_id
        json prompt_bundle
        string prompt_hash
        string fingerprint
        string risk_tier
        string state
        bool needs_reevaluation
        string mlflow_version
    }
    eval_runs {
        int id PK
        json suites
        json metrics
        string mlflow_run_id
    }
    gate_decisions {
        int id PK
        int eval_run_id FK
        int baseline_run_id FK
        string policy_sha256
        bool passed
        json checks
    }
    audit_log {
        int seq PK
        string ts
        string actor
        string action
        string payload
        string prev_hash
        string hash
    }
```

`audit_log` deliberately has no foreign keys. It references entities by type and id
as text, so it can outlive and outrank the tables it describes.

Useful SQL, for example every gate failure reason by model:

```sql
SELECT mv.name || '@v' || mv.version AS model, g.decided_at, j.value ->> 'message' AS reason
FROM gate_decisions g
JOIN model_versions mv ON mv.id = g.model_version_id,
     json_each(g.checks) j
WHERE g.passed = 0 AND j.value ->> 'passed' = 0;
```

## Request flow: gate

```mermaid
sequenceDiagram
    participant C as CLI / API
    participant S as GovernanceService
    participant G as gates.evaluate_gate
    participant DB as Database
    participant ML as MLflow
    C->>S: gate(ref, actor)
    S->>DB: load version (must be evaluating), latest eval run
    S->>DB: production version for same name, its latest run (baseline)
    S->>S: abtest.compare_runs(baseline, candidate): McNemar + bootstrap per suite
    S->>G: tier policy, candidate metrics, baseline metrics, suite hashes, A/B results
    G-->>S: GateResult(passed, checks)
    S->>DB: insert gate_decisions (with policy sha256)
    S->>DB: audit gate.passed / gate.failed
    S->>DB: transition -> pending_approval | rejected (+ audit)
    S->>DB: commit
    S->>ML: tag run mgg.gate, log gate_decision.json, sync registry aliases
    S-->>C: decision (CLI exits 1 on failure)
```

## Audit chain

```
entry_n.hash = sha256(canonical_json(seq, ts, actor, action, entity_type,
                                     entity_id, payload, reason, prev_hash = entry_{n-1}.hash))
```

`verify()` walks the log in `seq` order and checks three things:

1. no gaps in the sequence (finds deletions)
2. `prev_hash` matches the hash of the previous entry (finds reordering, insertion, and an entry rewritten together with its own hash)
3. the recomputed hash matches the stored one (finds edited content)

On SQLite, `BEFORE UPDATE` and `BEFORE DELETE` triggers reject changes to `audit_log`.
On Postgres you would revoke UPDATE and DELETE from the application role and,
optionally, anchor the latest hash in an external timestamping or WORM store.

Timestamps are stored as ISO text so that the bytes hashed are exactly the bytes stored.

## Mock adapter

`MockAdapter` imitates an LLM without a network call.

- **Classification**: a positive/negative lexicon score.
- **Extraction**: regex for company, ticker, period (including "third quarter of 2025") and revenue normalised to USD millions. It returns bare JSON only when the prompt contains the word `JSON`, which is how a prompt regression shows up in the walkthrough.
- **QA**: keyword-routed regex over the context.
- **Quality**: `error_rate` per mock model. Whether a case gets a wrong answer is decided by `sha256(model_id, case fields)`, so results are reproducible.
- **Latency and cost**: simulated from a base latency with hash-seeded jitter and per-1k-token prices.

| Mock model | Error rate | Base latency | Purpose |
|---|---|---|---|
| `mock-fin-base` | 5% | 380 ms | baseline production model |
| `mock-fin-pro` | 0% | 520 ms | stronger candidate |
| `mock-fin-lite` | 30% | 90 ms | cheap model that fails floors |
| `mock-fin-slow` | 0% | 2600 ms | trips the p95 latency gate |

## A/B comparison

The champion is the production version's latest eval run; the challenger is the
candidate's. Both answered the same golden cases, so the test is paired, per suite:

- **McNemar exact test** on per-case correctness. `b` = cases only the champion got right,
  `c` = cases only the challenger got right; under H0 both are equally likely, so
  `p = 2 * P(X <= min(b, c))` for `X ~ Binomial(b + c, 0.5)`.
- **Paired bootstrap** (2,000 resamples, fixed seed) of the per-case score difference gives
  a 95% CI, reported as the effect size.
- Verdict: `challenger_worse` / `challenger_better` when `p < alpha` (policy `ab_test.alpha`,
  default 0.05), else `no_significant_difference`. Suites whose file hash changed are
  `not_comparable`.

The gate adds one `ab:<suite>` check per suite and fails on `challenger_worse`. With 12-20
cases per suite only large effects are significant (v2's extraction collapse is,
p = 0.001; v3's 0.90 -> 1.00 sentiment gain is not, p = 0.5). The point-based regression
check still catches smaller drops, so the two checks are complementary.

## Streaming drift monitor

```mermaid
flowchart LR
    SRC["inference events\nJSON lines file (default)\nor Kafka topic (extra)"] --> MON["StreamMonitor\ntumbling windows of N events"]
    MON -->|"window 0"| REF["reference window"]
    MON -->|"window k"| CMP["compute_drift(reference, window)\n+ live accuracy, p95 latency"]
    CMP --> SVC["GovernanceService.record_window"]
    SVC --> DB[("inference_logs\ndrift_reports\naudit_log")]
    SVC -->|alert| FLAG["needs_reevaluation = true\n+ drift.alert audit entry"]
    SVC --> MLF["MLflow monitor run\none step per window"]
```

- **Event**: `{ts, input_text, output_label, latency_ms, true_label?}`. `true_label` is the
  ground truth when it is known (in production it typically arrives late, from analyst
  corrections or outcomes); the synthetic generator attaches it so live accuracy can be shown.
- **Windows**: tumbling, by event count (default 200). The first window is the reference.
  A trailing partial window is not evaluated.
- **Per window**: the same `compute_drift` used by the batch `drift-check` (features below),
  plus accuracy on labelled events and p50/p95 latency. Extra alerts: live accuracy below
  `drift.min_live_accuracy`, p95 above the tier's `max_latency_p95_ms`.
- **Persistence**: every window's events go to `inference_logs`; every compared window
  gets a `drift_reports` row and an audit entry. The first alert flags the version and
  syncs the flag to the MLflow registry.
- **Sources**: `jsonl_source(path, follow=True)` tails a file. `kafka_source` uses
  confluent-kafka with auto-committed offsets (at-least-once: a restart can re-process a
  partial window).

## Drift features

The same features are used by the stream monitor and by the batch `drift-check`, which
compares two consecutive time windows (defaults 7 + 7 days) ending at the newest stored
inference log of the production version. Features per request:

- `char_length`, `token_count`, `avg_token_length`, `digit_ratio`, `uppercase_ratio`. Each is compared with PSI (10 baseline-quantile bins, right-closed so that tied values such as all-zero digit ratios still detect a shift) and a two-sample KS test.
- The output label distribution, compared with categorical PSI.
- The out-of-vocabulary rate: the share of current-window tokens that never appear in the baseline.

The thresholds are in `policies/gates.yaml → drift`. When the result is `alert`, the
service sets `needs_reevaluation` on the production version and writes a `drift.alert`
audit entry. A later `evaluate` on that production version clears the flag.

## MLflow integration

The governance database is the source of truth; MLflow is the tracking and registry
layer. `MlflowTracker` (lazy `mlflow` import) maps the two:

| Governance event | MLflow |
|---|---|
| `evaluate` | A run in experiment `<name>`: params (model id, provider, prompt hash, fingerprint, eval-set and dataset version, suite hashes), every metric as `<suite>.<metric>`, tags (`mgg.risk_tier`, `mgg.model_version`, `mgg.gate=pending`), artifacts `eval_report.html` (vs production if there is one) and `model_config/model_config.json`. The first evaluation of a version also creates a registered model version whose source is that config artifact. |
| `gate` | Run tags `mgg.gate=passed/failed`, `mgg.policy_sha256`; artifact `gate_decision.json`; metrics `ab_pvalue.<suite>`. |
| any state change | Registry sync: version tags `mgg.state`, `mgg.risk_tier`, `mgg.needs_reevaluation`; alias `production` = the production version, alias `candidate` = newest version pending approval or approved. |
| `promote` | Before the transition, the config artifact the registry points to is downloaded and its fingerprint recomputed. A mismatch blocks promotion (`ArtifactIntegrityError`, `artifact.mismatch` audit entry). |
| `monitor` | A `<label> monitor` run with one step per window: PSI, label PSI, OOV, accuracy, latency. |

Failure handling: MLflow errors during logging or sync are logged as warnings and never
roll back a governance action; `mgg mlflow-sync <name>` re-applies the state afterwards
and lists what it corrected. The integrity check is the exception: it fails closed.

Configuration: `MGG_MLFLOW_TRACKING_URI` (default `sqlite:///mlflow.db`, `off` to disable)
and `MGG_MLFLOW_ARTIFACT_ROOT` (default `mlruns`, local stores only). A remote tracking
server (`http://...`) works unchanged; it manages its own artifact store.

## Deployment

- Run `mgg serve`, or use the Docker image (uvicorn, non-root user, SQLite on the `/data` volume).
- Configuration comes from `MGG_DB_URL`, `MGG_POLICY_FILE`, `MGG_EVALS_DIR`, `MGG_MLFLOW_TRACKING_URI` and `MGG_MLFLOW_ARTIFACT_ROOT`. Any SQLAlchemy URL works, but the append-only triggers are only installed on SQLite.
- Identity: the demo takes `actor` and `approver` from the request. In production, take identity from the authenticated principal (OIDC) and do not accept it from the client.
