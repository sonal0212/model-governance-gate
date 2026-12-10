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
| `mgg.gates` | Loads the tier policy and evaluates a gate from candidate metrics plus the production baseline. Returns a `GateResult` with one `GateCheck` per rule. |
| `mgg.drift` | Text features, PSI (quantile bins, right-closed), two-sample KS with an asymptotic p-value, categorical PSI and the OOV rate. |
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
    C->>S: gate(ref, actor)
    S->>DB: load version (must be evaluating), latest eval run
    S->>DB: production version for same name, its latest run (baseline)
    S->>G: tier policy, candidate metrics, baseline metrics, suite hashes
    G-->>S: GateResult(passed, checks)
    S->>DB: insert gate_decisions (with policy sha256)
    S->>DB: audit gate.passed / gate.failed
    S->>DB: transition -> pending_approval | rejected (+ audit)
    S->>DB: commit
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

## Drift detection

The baseline and current windows are consecutive and end at the newest inference log
of the current production version (defaults: 7 days + 7 days). Features per request:

- `char_length`, `token_count`, `avg_token_length`, `digit_ratio`, `uppercase_ratio`. Each is compared with PSI (10 baseline-quantile bins, right-closed so that tied values such as all-zero digit ratios still detect a shift) and a two-sample KS test.
- The output label distribution, compared with categorical PSI.
- The out-of-vocabulary rate: the share of current-window tokens that never appear in the baseline.

The thresholds are in `policies/gates.yaml → drift`. When the result is `alert`, the
service sets `needs_reevaluation` on the production version and writes a `drift.alert`
audit entry. A later `evaluate` on that production version clears the flag.

## Deployment

- Run `mgg serve`, or use the Docker image (uvicorn, non-root user, SQLite on the `/data` volume).
- Configuration comes from `MGG_DB_URL`, `MGG_POLICY_FILE` and `MGG_EVALS_DIR`. Any SQLAlchemy URL works, but the append-only triggers are only installed on SQLite.
- Identity: the demo takes `actor` and `approver` from the request. In production, take identity from the authenticated principal (OIDC) and do not accept it from the client.
