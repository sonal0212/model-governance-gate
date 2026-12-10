# Governance policy

This is the control framework the tool enforces. The thresholds live in
[`policies/gates.yaml`](../policies/gates.yaml). Changes to that file should go through
code review, and every gate decision records the SHA-256 of the policy it was made under.

## Scope

A **model change** is any change to the provider, model id, prompt template, generation
parameters or retrieval/training data snapshot of an AI component whose outputs reach
users or downstream systems. Every model change is registered as a new, immutable
version.

## Risk tiers

| Tier | Typical use | Metric floors | Schema validity | Max regression | p95 latency | Cost cap per eval run | Approvers |
|---|---|---|---|---|---|---|---|
| **high** | Client-facing or regulatory-impacting (research notes, ratings, filings) | sentiment acc ≥ 0.90, extraction F1 ≥ 0.95, QA EM ≥ 0.85 | 100% | 2.0 pts | ≤ 1500 ms | $0.10 | 2 |
| **medium** | Internal decision support, human in the loop | acc ≥ 0.85, F1 ≥ 0.90, EM ≥ 0.75 | ≥ 98% | 3.0 pts | ≤ 3000 ms | none | 1 |
| **low** | Internal tooling, experimentation | acc ≥ 0.75 | ≥ 95% | 5.0 pts | none | none | 1 |

The owner assigns the tier at registration. It cannot change for that version: a
different tier means a new registration.

## Controls

| ID | Control | How it is enforced | Evidence |
|---|---|---|---|
| C1 | Every production configuration is identified and immutable | Fingerprint = hash(provider, model, prompt, params), unique per name. Versions can't be edited. | `model_versions`, `model.registered` audit entry |
| C2 | No deployment without evaluation on the golden set | Lifecycle: `production` is reachable only through `evaluating → pending_approval → approved` | `eval_runs`, `eval_case_results` |
| C3 | Quality floors per risk tier | Gate checks `min_metrics` | `gate_decisions.checks` |
| C4 | No silent regression against production | Gate compares with the production version's latest run on identical suite content | `gate_decisions.baseline_run_id`, `regression:*` checks |
| C5 | Structured outputs honour their contract | JSON-schema validity floor | `schema_validity` check, per-case `schema_valid` |
| C6 | Performance and cost stay within bounds | p95 latency and cost-per-run checks | `latency_p95`, `cost` checks |
| C7 | Separation of duties (four-eyes) | The submitter can't approve. Each approver counts once. The tier sets how many approvers are needed. Blocked attempts are logged. | `approvals`, `approval.blocked` audit entry |
| C8 | Approvals relate to the evaluated artefact | Approval and promotion require the latest gate decision to pass **and** to refer to the latest eval run | promotion fails with `GateNotPassedError` otherwise |
| C9 | Production is monitored for drift and performance | `mgg monitor` on the inference event stream (windowed drift, live accuracy, p95 latency), or a scheduled batch `drift-check`. An alert flags the version for re-evaluation. | `drift_reports`, `drift.alert` audit entry, MLflow monitor run |
| C10 | Fast, recorded recovery | `rollback` restores the previous production version and needs a reason | `model.rolled_back` audit entry |
| C11 | Complete, tamper-evident record | Hash-chained append-only audit log, database triggers, `audit-verify` | `audit_log` |
| C12 | A challenger is not significantly worse than the champion | Paired A/B test on the golden set (McNemar, alpha from policy). A significantly worse suite fails the gate. | `ab:*` gate checks, `ab_pvalue.*` MLflow metrics |
| C13 | The deployed artefact is the approved artefact | Promotion recomputes the fingerprint of the config artefact the MLflow registry points to and blocks on mismatch | `artifact.verified` / `artifact.mismatch` audit entries |

## Roles

| Role | May | May not |
|---|---|---|
| Submitter (model developer) | register, evaluate, gate | approve their own version |
| Approver (model risk / domain lead) | approve or reject versions pending approval | approve a version they submitted, or approve twice |
| Release manager | promote approved versions, roll back | bypass the gate or the approvals |
| Monitoring job | ingest inference logs, run drift checks | change lifecycle state (it can only flag) |
| Auditor | read the registry and audit log, run `audit-verify` | write |

In this reference implementation, roles are a matter of process. Identities come from the
request. A production deployment should map these roles to identity-provider groups.

## Drift response

| Status | Meaning | Expected action |
|---|---|---|
| `ok` | No material change | none |
| `warn` | PSI between 0.10 and 0.25 on a feature, or KS significant | review at the next model-risk meeting |
| `alert` | Feature PSI ≥ 0.25, label-mix PSI ≥ 0.20, OOV ≥ 20%, or (stream monitor) live accuracy < 90% or p95 latency above the tier bound | the version is flagged `needs_reevaluation`; re-evaluate on an updated golden set within the agreed SLA, or roll back |
| `insufficient_data` | Fewer than 50 requests in a window | widen the windows (the stream monitor refuses windows smaller than `min_samples`) |

## Evaluation data

- The suites in `evals/` contain **synthetic** text only. Companies, tickers and figures are fictional.
- Each run records the name, version and SHA-256 of every suite it used. Changing a suite (new cases, corrected labels) changes its hash, and regression comparisons across different hashes are reported as *not comparable*.
- Golden sets need their own governance: version bumps go through review, and labels are double-annotated for the high tier.

## Policy changes

1. Propose the change to `policies/gates.yaml` in a pull request, with a rationale.
2. Get a model-risk review and an approval from someone other than the author.
3. Merge. Later gate decisions record the new `policy_sha256`.
4. Decide whether versions currently in production must be re-certified under the new policy (`mgg evaluate <prod version>`).
