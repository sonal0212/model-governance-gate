# model-governance-gate

[![CI](https://github.com/sonal0212/model-governance-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/sonal0212/model-governance-gate/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A model and prompt registry that puts **evaluation gates, four-eyes approval, drift
monitoring and a tamper-evident audit trail** between a change to an LLM (new model,
new prompt, new parameters) and production.

Everything runs offline: a deterministic mock model adapter is the default, so the
whole workflow and the test suite work without API keys.

## The problem

In a regulated financial-data business, switching `gpt-x` for `gpt-y` or "just tidying
up a prompt" is a change to a production model. It needs the controls any model change
needs:

- **What exactly is running?** The provider, model id, prompt text and parameters, pinned and hashed.
- **Is it at least as good as what it replaces?** Judged on a versioned golden set against fixed thresholds, with no silent regressions.
- **Who signed off?** Someone other than the person who made the change.
- **Is it still behaving?** Production inputs and outputs drift when markets do.
- **Can we prove all of the above later?** With an audit log that shows any later edit.

Spreadsheets and Slack threads don't do this. `model-governance-gate` turns it into a
pipeline step that a CI job or a reviewer can run.

## Features

| Area | What it does |
|---|---|
| **Registry** | Immutable model versions (SQLite via SQLAlchemy): provider, model id, prompt bundle and its SHA-256, params, dataset and eval-set version, owner, submitter, risk tier. Identical configurations are rejected, so every change is a new version. |
| **Lifecycle** | Enforced state machine `draft → evaluating → pending_approval → approved → production → deprecated / rolled_back` (plus `rejected`). Illegal transitions raise. |
| **Evaluation** | YAML suites over **synthetic** financial text: sentiment classification, earnings extraction to JSON, and short-answer bond/issuer Q&A. Metrics: accuracy, exact match, token F1, field-level micro F1, JSON-schema validity, p50/p95 latency and cost estimate. Results are stored per case in SQL. |
| **Adapters** | `mock` (deterministic, default), `openai` (any OpenAI-compatible `/chat/completions` endpoint) and `anthropic` (optional extra). |
| **Gates** | A YAML policy per risk tier sets metric floors, schema validity, maximum regression in points against the current production version, a p95 latency bound and a cost cap. The gate returns pass/fail with a reason for every check, and records the SHA-256 of the policy it applied. |
| **Four-eyes** | Approval requires a passing gate and independent approvers (the submitter can't approve their own change, and each approver counts once). The number of approvers depends on the tier. Blocked attempts are audited. Promotion checks every control again. |
| **Drift** | Compares production traffic across time windows: PSI and a KS test on text features (length, token count, digit and uppercase ratio), PSI on the output-label mix, and the out-of-vocabulary rate. An alert flags the model for re-evaluation. |
| **Audit** | A hash-chained, append-only log of every registration, eval run, gate decision, approval, state change, drift check and rollback. SQLite triggers block UPDATE and DELETE, and `audit-verify` finds any tampering down to the sequence number. |
| **Interfaces** | A `mgg` CLI, a FastAPI service (OpenAPI docs at `/docs`) and an HTML report comparing two eval runs. |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        CLI["mgg CLI"]
        API["FastAPI service"]
        CI["CI pipeline"]
    end
    CLI --> SVC
    API --> SVC
    CI --> CLI

    subgraph Core["GovernanceService (all rules enforced here)"]
        SVC["workflow"]
        LC["lifecycle\nstate machine"]
        EV["eval runner"]
        GT["gate engine"]
        DR["drift detector"]
        AU["audit chain"]
        SVC --> LC & EV & GT & DR & AU
    end

    EV --> AD["model adapters\nmock | openai | anthropic"]
    EV -. reads .-> SU[("evals/*.yaml\ngolden suites")]
    GT -. reads .-> PO[("policies/gates.yaml\nper risk tier")]
    SVC --> DB[("SQLite / any SQLAlchemy DB\nmodel_versions, eval_runs,\neval_case_results, gate_decisions,\napprovals, inference_logs,\ndrift_reports, audit_log")]
    PROD["production traffic"] --> DB
```

### Lifecycle

```mermaid
stateDiagram-v2
    [*] --> draft: register
    draft --> evaluating: evaluate
    evaluating --> pending_approval: gate passed
    evaluating --> rejected: gate failed
    pending_approval --> approved: N independent approvals
    pending_approval --> rejected: approver rejects
    approved --> production: promote
    production --> deprecated: superseded by a newer version
    production --> rolled_back: rollback
    deprecated --> production: restored by rollback
    rejected --> [*]
    rolled_back --> [*]
```

More detail is in [docs/architecture.md](docs/architecture.md), and the control
framework is in [docs/governance-policy.md](docs/governance-policy.md).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                              # 83 tests, fully offline
bash scripts/quickstart.sh          # the walkthrough below, end to end
```

### Walkthrough

The commands come from [`scripts/quickstart.sh`](scripts/quickstart.sh), and the output
below is real (trimmed). The use case is `earnings-assistant`, which is **high** risk tier.

**0. A baseline is already in production.** `mock-fin-base` with prompt `v1-baseline`
went through the full path: evaluate, gate, approval by bob and carol, then promote.

**1–3. Register a candidate and evaluate it. The gate fails.** v2 upgrades to the
stronger `mock-fin-pro`, but its "cleaned-up" prompt dropped the *respond with JSON only*
instruction:

```text
$ mgg register --name earnings-assistant --model-id mock-fin-pro \
    --prompts examples/prompts/v2-refactor.yaml --submitter alice --owner research-ai --risk-tier high
$ mgg evaluate earnings-assistant@v2 --actor ci-bot
$ mgg gate earnings-assistant@v2 --actor ci-bot
  [PASS] all required suites ran
  [FAIL] fin_extraction.field_f1 = 0.000 (min 0.950)
  [PASS] fin_qa.exact_match = 1.000 (min 0.850)
  [PASS] fin_sentiment.accuracy = 1.000 (min 0.900)
  [FAIL] schema validity = 0.0% (min 100%)
  [PASS] p95 latency = 592 ms (max 1500 ms)
  [PASS] eval run cost = $0.0143 (max $0.1000)
  [FAIL] fin_extraction.field_f1 regressed 97.9 pts vs production (0.979 -> 0.000, max 2.0)
  [PASS] fin_qa.exact_match: no regression vs production (1.000 -> 1.000)
  [PASS] fin_sentiment.accuracy: no regression vs production (0.900 -> 1.000)
gate FAILED for earnings-assistant@v2 -> rejected          # exit code 1
```

**4. Fix the prompt.** v3 restores the JSON contract and passes the gate:

```text
$ mgg gate earnings-assistant@v3 --actor ci-bot
  ...
  [PASS] fin_extraction.field_f1: no regression vs production (0.979 -> 1.000)
gate PASSED for earnings-assistant@v3 -> pending_approval
$ mgg report 1 3 -o eval-report.html                       # HTML diff of the two runs
```

**5–6. Four-eyes approval, then promote:**

```text
$ mgg approve earnings-assistant@v3 --approver alice
error: four-eyes rule: alice submitted earnings-assistant@v3 and cannot approve it
$ mgg approve earnings-assistant@v3 --approver bob   --comment "eval diff reviewed"
$ mgg approve earnings-assistant@v3 --approver carol --comment "model risk sign-off"
approve recorded for earnings-assistant@v3 by carol; state=approved
$ mgg promote earnings-assistant@v3 --actor release-mgr --reason "CHG-1002 upgrade to mock-fin-pro"
earnings-assistant@v3 is now in production
```

**7. A drift alert.** Two weeks of synthetic traffic pass through the production model,
and on day 8 the market moves into a credit-stress regime:

```text
$ mgg simulate-traffic earnings-assistant --days 14 --per-day 120 --shift-from-day 8
$ mgg drift-check earnings-assistant --actor monitor-bot
  char_length       PSI=1.321 KS=0.683 p=1.2e-172  alert
  ...
  labels  baseline={'negative': 0.2518, 'neutral': 0.3687, 'positive': 0.3795}
          current ={'negative': 0.5986, 'neutral': 0.2672, 'positive': 0.1342}  PSI=0.588
  out-of-vocabulary rate=66.4%
status: ALERT
  earnings-assistant@v3 flagged for re-evaluation
```

**8. Roll back to the previous production version:**

```text
$ mgg rollback earnings-assistant --actor oncall-dan --reason "INC-2042 drift alert on v3; restore v1 pending re-eval"
rolled back; earnings-assistant@v1 is in production again
$ mgg list
earnings-assistant@v1  id=1  state=production   tier=high  model=mock/mock-fin-base ...
earnings-assistant@v2  id=2  state=rejected     tier=high  model=mock/mock-fin-pro  ...
earnings-assistant@v3  id=3  state=rolled_back  tier=high  model=mock/mock-fin-pro  ...  [needs re-evaluation]
```

**9. Check the audit trail:**

```text
$ mgg audit-log --limit 5
$ mgg audit-verify
audit chain OK: 31 entries verified
```

### API

```bash
mgg serve                 # http://127.0.0.1:8000/docs
# or
docker build -t model-governance-gate . && docker run -p 8000:8000 -v mgg-data:/data model-governance-gate
```

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/models` | register a version |
| `GET` | `/models`, `/models/{id or name@vN}` | inspect the registry |
| `POST` | `/models/{ref}/evaluate` | run the eval suites |
| `POST` | `/models/{ref}/gate` | apply the gate policy |
| `POST` | `/models/{ref}/approvals` | approve or reject (four-eyes) |
| `POST` | `/models/{ref}/promote` | promote to production |
| `POST` | `/models/{ref}/inference-logs` | ingest production traffic |
| `POST` | `/deployments/{name}/drift-check` | run drift detection |
| `POST` | `/deployments/{name}/rollback` | restore the previous version |
| `GET` | `/eval-runs/{id}`, `/reports/compare?baseline=&candidate=` | metrics and the HTML comparison |
| `GET` | `/audit`, `/audit/verify` | audit log and chain verification |

Errors map to HTTP status codes: four-eyes violation → `403`, illegal transition or
missing gate → `409`, invalid configuration → `422`, unknown version → `404`.

### Real model providers

```bash
# OpenAI-compatible endpoint (OpenAI, Azure OpenAI, vLLM, Ollama, ...)
export OPENAI_API_KEY=...            # OPENAI_BASE_URL to point elsewhere
mgg register --provider openai --model-id <model> --params '{"usd_per_1k_input":0.0025,"usd_per_1k_output":0.01}' ...

# Anthropic
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=...
mgg register --provider anthropic --model-id claude-opus-5-5 --params '{"max_tokens":512}' ...
```

The Anthropic adapter deliberately leaves server-side model fallbacks switched off. An
evaluation has to measure the exact model that was registered, so a refusal counts as a
failed case and is never answered silently by a different model.

## Design decisions

- **Versions are immutable.** The fingerprint is a hash of provider, model, prompt and params. A prompt fix is a new version with its own eval run, gate decision and approvals, which keeps the evidence for each production configuration intact. A rejected version stays rejected.
- **Rules live in one service layer.** The CLI and the API are thin wrappers, so the four-eyes rule can't be skipped by calling a different entry point. Promotion re-checks the gate and the approvals rather than relying on the `approved` state alone.
- **Policy as data.** Thresholds sit in a reviewed YAML file. Each gate decision stores the SHA-256 of the policy it used, so you can always tell which rules approved a model.
- **Regression is measured against production, not just against a floor.** A model can clear every absolute threshold and still be worse than what it replaces, and the gate catches that (see `test_regression_against_production_is_detected`). If a suite file changed, its metrics are reported as not comparable instead of being compared across different test sets.
- **The mock adapter is deterministic.** It is a rule-based solver with a hash-seeded error rate per mock model. CI therefore exercises the real metric, gate and workflow code, and runs are reproducible without network access or keys. It reads the raw case fields directly, which real adapters never do. That shortcut is limited to the mock.
- **Drift uses effect size first.** At production volumes a KS test flags trivial differences, so KS on its own only raises a warning. An alert needs a material PSI, a shift in the label mix or a high out-of-vocabulary rate. Detection needs no embeddings, so it is cheap and explainable, and runs in SQL plus numpy.
- **Tamper evidence has two layers.** Database triggers stop casual edits. The hash chain catches the rest: rewriting an entry and recomputing its hash still breaks the link from the next entry.
- **Plain relational schema.** Per-case eval results, gate checks and approvals are ordinary tables, so model-risk teams can query them directly with SQL.

## Project layout

```text
src/mgg/
  cli.py            Typer CLI (`mgg`)
  api.py            FastAPI app factory
  service.py        GovernanceService: the workflow and every control
  lifecycle.py      state machine
  gates.py          policy loading and gate evaluation
  drift.py          PSI, KS, label shift, OOV
  audit.py          hash-chained audit log
  models.py         SQLAlchemy tables
  evaluation/       suites, metrics, adapters, runner
  report.py         HTML eval comparison
  simulate.py       synthetic production traffic
evals/              golden suites (synthetic financial text)
policies/gates.yaml risk-tier gate policy
examples/prompts/   prompt bundles used in the walkthrough
scripts/quickstart.sh
tests/              pytest suite (offline)
docs/               architecture and governance policy
```

## Roadmap

- Export eval runs and traces to **MLflow** (runs and metrics) and **Langfuse** (traces and scores).
- Import **Promptfoo** test cases as eval suites, and export gate results in Promptfoo's assertion format.
- LLM-as-judge and rubric metrics for free-text answers, with judge-model pinning and the judge's own gate.
- Signed approvals (OIDC identity, not request-body actors) and SoD roles: submitter, approver and releaser.
- Shadow and canary deployment stages, with online metrics fed back into the gate.
- Periodic re-certification: an automatic re-evaluation when a version's last passing gate is older than N days.
- A Postgres deployment profile, with the audit log anchored in WORM storage or an external timestamping service.
- Embedding-based drift as an optional, heavier detector next to the text statistics.

## License

MIT © Sonal Singh
