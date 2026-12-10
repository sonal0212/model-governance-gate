"""Governance workflow. The single place where rules are enforced; API and CLI are thin."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, TypeVar

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from mgg.abtest import SuiteComparison, compare_runs
from mgg.audit import AuditLog, VerificationResult, canonical_json
from mgg.db import utcnow
from mgg.drift import compute_drift
from mgg.errors import (
    ArtifactIntegrityError,
    ConfigError,
    FourEyesViolationError,
    GateNotPassedError,
    IllegalTransitionError,
    NotFoundError,
)
from mgg.evaluation.adapters import CompletionRequest, build_adapter
from mgg.evaluation.runner import render_prompt, run_evaluation
from mgg.evaluation.suite import EvalCase, EvalSuite, Task
from mgg.gates import Policy, evaluate_gate
from mgg.lifecycle import State, check_transition
from mgg.models import (
    Approval,
    DriftReport,
    EvalCaseResult,
    EvalRun,
    GateDecision,
    InferenceLog,
    ModelVersion,
)
from mgg.report import compare_runs_html, run_html
from mgg.schemas import InferenceRecord, RegistrationRequest
from mgg.simulate import generate_traffic
from mgg.streaming import InferenceEvent, WindowResult

if TYPE_CHECKING:
    from mgg.tracking import MlflowTracker

log = logging.getLogger("mgg")
T = TypeVar("T")


def sha256_of(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def config_hashes(
    provider: str, model_id: str, prompt_bundle: dict[str, str], params: dict[str, Any]
) -> tuple[str, str]:
    """(prompt_hash, fingerprint). The fingerprint identifies a model configuration."""
    prompt_hash = sha256_of(prompt_bundle)
    fingerprint = sha256_of(
        {"provider": provider, "model_id": model_id, "prompt_hash": prompt_hash, "params": params}
    )
    return prompt_hash, fingerprint


class GovernanceService:
    def __init__(
        self,
        session: Session,
        policy: Policy,
        suites: Sequence[EvalSuite],
        tracker: MlflowTracker | None = None,
    ) -> None:
        self.session = session
        self.policy = policy
        self.suites = list(suites)
        self.audit = AuditLog(session)
        self.tracker = tracker

    # ------------------------------------------------------------------ lookups

    def get(self, ref: int | str) -> ModelVersion:
        """Resolve a numeric id or a `name@vN` label."""
        ref_str = str(ref)
        if ref_str.isdigit():
            mv = self.session.get(ModelVersion, int(ref_str))
        elif "@v" in ref_str:
            name, _, version = ref_str.rpartition("@v")
            mv = self.session.scalars(
                select(ModelVersion).where(
                    ModelVersion.name == name, ModelVersion.version == int(version)
                )
            ).first()
        else:
            raise NotFoundError(f"invalid model reference '{ref}' (use an id or name@vN)")
        if mv is None:
            raise NotFoundError(f"model version '{ref}' not found")
        return mv

    def list_versions(self, name: str | None = None) -> list[ModelVersion]:
        stmt = select(ModelVersion).order_by(ModelVersion.name, ModelVersion.version)
        if name:
            stmt = stmt.where(ModelVersion.name == name)
        return list(self.session.scalars(stmt))

    def production_version(self, name: str) -> ModelVersion | None:
        return self.session.scalars(
            select(ModelVersion).where(
                ModelVersion.name == name, ModelVersion.state == State.PRODUCTION
            )
        ).first()

    def latest_run(self, mv_id: int) -> EvalRun | None:
        return self.session.scalars(
            select(EvalRun).where(EvalRun.model_version_id == mv_id).order_by(EvalRun.id.desc())
        ).first()

    def get_run(self, run_id: int) -> EvalRun:
        run = self.session.get(EvalRun, run_id)
        if run is None:
            raise NotFoundError(f"eval run {run_id} not found")
        return run

    def latest_gate(self, mv_id: int) -> GateDecision | None:
        return self.session.scalars(
            select(GateDecision)
            .where(GateDecision.model_version_id == mv_id)
            .order_by(GateDecision.id.desc())
        ).first()

    def approvals(self, mv_id: int) -> list[Approval]:
        return list(
            self.session.scalars(
                select(Approval).where(Approval.model_version_id == mv_id).order_by(Approval.id)
            )
        )

    # ------------------------------------------------------------- registration

    def register(self, req: RegistrationRequest) -> ModelVersion:
        self.policy.tier(req.risk_tier)  # fail fast on tiers the policy does not define
        unknown = set(req.prompt_bundle) - {t.value for t in Task}
        if unknown:
            raise ConfigError(f"prompt bundle has unknown tasks: {sorted(unknown)}")
        prompt_hash, fingerprint = config_hashes(
            req.provider, req.model_id, req.prompt_bundle, req.params
        )
        existing = self.session.scalars(
            select(ModelVersion).where(
                ModelVersion.name == req.name, ModelVersion.fingerprint == fingerprint
            )
        ).first()
        if existing is not None:
            raise ConfigError(
                f"identical configuration already registered as {existing.label}; "
                "change the model, prompt or params to create a new version"
            )
        next_version = (
            self.session.scalar(
                select(func.max(ModelVersion.version)).where(ModelVersion.name == req.name)
            )
            or 0
        ) + 1
        mv = ModelVersion(
            name=req.name,
            version=next_version,
            provider=req.provider,
            model_id=req.model_id,
            prompt_bundle=req.prompt_bundle,
            prompt_hash=prompt_hash,
            params=req.params,
            fingerprint=fingerprint,
            dataset_version=req.dataset_version,
            eval_set_version=req.eval_set_version,
            owner=req.owner,
            submitted_by=req.submitted_by,
            risk_tier=req.risk_tier,
            state=State.DRAFT,
        )
        self.session.add(mv)
        try:
            self.session.flush()
        except IntegrityError as exc:
            self.session.rollback()
            raise ConfigError(f"could not register {req.name}: {exc.orig}") from exc
        self.audit.append(
            actor=req.submitted_by,
            action="model.registered",
            entity_type="model_version",
            entity_id=mv.id,
            payload={
                "label": mv.label,
                "provider": mv.provider,
                "model_id": mv.model_id,
                "prompt_hash": prompt_hash,
                "fingerprint": fingerprint,
                "risk_tier": mv.risk_tier,
                "owner": mv.owner,
                "dataset_version": mv.dataset_version,
                "eval_set_version": mv.eval_set_version,
            },
        )
        self.session.commit()
        return mv

    # --------------------------------------------------------------- evaluation

    def evaluate(self, ref: int | str, actor: str) -> EvalRun:
        mv = self.get(ref)
        if mv.state not in (State.DRAFT, State.EVALUATING, State.PRODUCTION):
            raise IllegalTransitionError(
                f"{mv.label} is {mv.state}; only draft, evaluating or production versions "
                "can be evaluated"
            )
        tier = self.policy.tier(mv.risk_tier)
        suites = [s for s in self.suites if s.name in tier.required_suites] or self.suites
        adapter = build_adapter(mv.provider, mv.model_id, mv.params)
        started = utcnow()
        outcome = run_evaluation(suites, adapter, mv.prompt_bundle)
        run = EvalRun(
            model_version_id=mv.id,
            triggered_by=actor,
            started_at=started,
            finished_at=utcnow(),
            suites=[s.ref for s in suites],
            metrics=outcome.metrics,
        )
        run.cases = [
            EvalCaseResult(
                suite=c.suite,
                case_id=c.case_id,
                task=c.task,
                expected=c.expected,
                output=c.output,
                score=c.score,
                correct=c.correct,
                schema_valid=c.schema_valid,
                latency_ms=c.latency_ms,
                cost_usd=c.cost_usd,
            )
            for c in outcome.cases
        ]
        self.session.add(run)
        self.session.flush()
        self.audit.append(
            actor=actor,
            action="eval.completed",
            entity_type="eval_run",
            entity_id=run.id,
            payload={"model_version": mv.label, "suites": run.suites, "metrics": run.metrics},
        )
        if mv.state == State.DRAFT:
            self._transition(mv, State.EVALUATING, actor, "evaluation started")
        elif mv.state == State.PRODUCTION and mv.needs_reevaluation:
            mv.needs_reevaluation = False
            self.audit.append(
                actor=actor,
                action="model.reevaluated",
                entity_type="model_version",
                entity_id=mv.id,
                payload={"eval_run": run.id},
                reason="re-evaluation after drift flag",
            )
        self.session.commit()
        self._log_evaluation_to_mlflow(mv, run)
        return run

    def _log_evaluation_to_mlflow(self, mv: ModelVersion, run: EvalRun) -> None:
        if self.tracker is None:
            return
        prod = self.production_version(mv.name)
        baseline = self.latest_run(prod.id) if prod is not None and prod.id != mv.id else None
        html = compare_runs_html(baseline, run) if baseline else run_html(run)
        logged = self._mlflow("log eval run", self.tracker.log_evaluation, mv, run, html)
        if logged is None:
            return
        run.mlflow_run_id, mv.mlflow_version = logged
        self.session.commit()
        self._sync_mlflow(mv.name)

    def gate(self, ref: int | str, actor: str) -> GateDecision:
        mv = self.get(ref)
        if mv.state != State.EVALUATING:
            raise IllegalTransitionError(
                f"{mv.label} is {mv.state}; gate runs on evaluating versions"
            )
        run = self.latest_run(mv.id)
        if run is None:
            raise GateNotPassedError(f"{mv.label} has no eval run; run `evaluate` first")

        prod = self.production_version(mv.name)
        baseline = self.latest_run(prod.id) if prod is not None else None
        tier = self.policy.tier(mv.risk_tier)
        ab = compare_runs(baseline, run, self.policy.ab_alpha) if baseline else None
        result = evaluate_gate(
            tier,
            run.metrics,
            run.suites,
            baseline.metrics if baseline else None,
            baseline.suites if baseline else None,
            ab,
        )
        decision = GateDecision(
            model_version_id=mv.id,
            eval_run_id=run.id,
            baseline_run_id=baseline.id if baseline else None,
            risk_tier=mv.risk_tier,
            policy_sha256=self.policy.sha256,
            passed=result.passed,
            checks=[c.to_dict() for c in result.checks],
            decided_by=actor,
        )
        self.session.add(decision)
        self.session.flush()
        self.audit.append(
            actor=actor,
            action="gate.passed" if result.passed else "gate.failed",
            entity_type="gate_decision",
            entity_id=decision.id,
            payload={
                "model_version": mv.label,
                "eval_run": run.id,
                "baseline_run": decision.baseline_run_id,
                "policy_version": self.policy.version,
                "policy_sha256": self.policy.sha256,
                "reasons": result.reasons,
            },
        )
        target = State.PENDING_APPROVAL if result.passed else State.REJECTED
        reason = "gate passed" if result.passed else "gate failed: " + "; ".join(result.reasons)
        self._transition(mv, target, actor, reason)
        self.session.commit()
        if self.tracker is not None and run.mlflow_run_id:
            self._mlflow("log gate decision", self.tracker.log_gate, run.mlflow_run_id, decision)
        self._sync_mlflow(mv.name)
        return decision

    def ab_test(self, champion_ref: int | str, challenger_ref: int | str) -> list[SuiteComparison]:
        """Paired comparison of the latest eval runs of two versions (read-only)."""
        champion, challenger = self.get(champion_ref), self.get(challenger_ref)
        runs = [self.latest_run(champion.id), self.latest_run(challenger.id)]
        if runs[0] is None or runs[1] is None:
            raise NotFoundError("both versions need an eval run; run `evaluate` first")
        return compare_runs(runs[0], runs[1], self.policy.ab_alpha)

    # ---------------------------------------------------------------- approvals

    def decide(self, ref: int | str, approver: str, decision: str, comment: str = "") -> Approval:
        mv = self.get(ref)
        if decision not in ("approve", "reject"):
            raise ConfigError("decision must be 'approve' or 'reject'")
        if mv.state != State.PENDING_APPROVAL:
            raise IllegalTransitionError(f"{mv.label} is {mv.state}, not pending_approval")
        if approver == mv.submitted_by:
            # Record the blocked attempt: control evidence is as important as the block.
            self.audit.append(
                actor=approver,
                action="approval.blocked",
                entity_type="model_version",
                entity_id=mv.id,
                payload={"model_version": mv.label, "rule": "four_eyes"},
                reason="submitter cannot approve their own change",
            )
            self.session.commit()
            raise FourEyesViolationError(
                f"four-eyes rule: {approver} submitted {mv.label} and cannot approve it"
            )
        if any(a.approver == approver for a in self.approvals(mv.id)):
            raise FourEyesViolationError(f"{approver} has already signed off on {mv.label}")
        self._require_passing_gate(mv)

        approval = Approval(
            model_version_id=mv.id, approver=approver, decision=decision, comment=comment
        )
        self.session.add(approval)
        self.session.flush()
        self.audit.append(
            actor=approver,
            action=f"approval.{decision}",
            entity_type="approval",
            entity_id=approval.id,
            payload={"model_version": mv.label},
            reason=comment,
        )
        if decision == "reject":
            self._transition(mv, State.REJECTED, approver, f"rejected by approver: {comment}")
        elif self._approval_count(mv) >= self.policy.tier(mv.risk_tier).required_approvals:
            self._transition(mv, State.APPROVED, approver, "required approvals reached")
        self.session.commit()
        self._sync_mlflow(mv.name)
        return approval

    def promote(self, ref: int | str, actor: str, reason: str = "") -> ModelVersion:
        mv = self.get(ref)
        if mv.state != State.APPROVED:
            raise IllegalTransitionError(
                f"{mv.label} is {mv.state}; only approved versions can be promoted"
            )
        # Defence in depth: re-check every control instead of trusting the state alone.
        self._require_passing_gate(mv)
        required = self.policy.tier(mv.risk_tier).required_approvals
        if self._approval_count(mv) < required:
            raise FourEyesViolationError(f"{mv.label} needs {required} independent approvals")
        self._verify_registry_artifact(mv, actor)

        previous = self.production_version(mv.name)
        if previous is not None:
            self._transition(previous, State.DEPRECATED, actor, f"superseded by {mv.label}")
        self._transition(mv, State.PRODUCTION, actor, reason or "promoted")
        mv.promoted_at = utcnow()
        self.audit.append(
            actor=actor,
            action="model.promoted",
            entity_type="model_version",
            entity_id=mv.id,
            payload={"model_version": mv.label, "replaced": previous.label if previous else None},
            reason=reason,
        )
        self.session.commit()
        self._sync_mlflow(mv.name)
        return mv

    def rollback(
        self, name: str, actor: str, reason: str, to_version: int | None = None
    ) -> ModelVersion:
        if not reason.strip():
            raise ConfigError("a rollback needs a reason")
        current = self.production_version(name)
        if current is None:
            raise NotFoundError(f"'{name}' has no production version to roll back")
        if to_version is not None:
            target = self.get(f"{name}@v{to_version}")
        else:
            target = self.session.scalars(
                select(ModelVersion)
                .where(ModelVersion.name == name, ModelVersion.state == State.DEPRECATED)
                .order_by(ModelVersion.promoted_at.desc())
            ).first()
            if target is None:
                raise NotFoundError(f"'{name}' has no previous production version to restore")
        if target.state != State.DEPRECATED:
            raise IllegalTransitionError(
                f"{target.label} is {target.state}; only previously deployed (deprecated) "
                "versions can be restored"
            )
        self._transition(current, State.ROLLED_BACK, actor, reason)
        self._transition(
            target, State.PRODUCTION, actor, f"restored by rollback of {current.label}"
        )
        target.promoted_at = utcnow()
        self.audit.append(
            actor=actor,
            action="model.rolled_back",
            entity_type="model_version",
            entity_id=current.id,
            payload={"model_version": current.label, "restored": target.label},
            reason=reason,
        )
        self.session.commit()
        self._sync_mlflow(name)
        return target

    # -------------------------------------------------------------- monitoring

    def log_inference(self, ref: int | str, records: Iterable[InferenceRecord]) -> int:
        mv = self.get(ref)
        rows = [
            InferenceLog(
                model_version_id=mv.id,
                ts=_to_naive_utc(r.ts),
                task=r.task,
                input_text=r.input_text,
                output_label=r.output_label,
                latency_ms=r.latency_ms,
                true_label=r.true_label,
            )
            for r in records
        ]
        self.session.add_all(rows)
        self.session.commit()
        return len(rows)

    def generate_events(
        self,
        name: str,
        *,
        days: int = 14,
        per_day: int = 120,
        shift_from_day: int | None = 8,
        seed: int = 7,
        end: datetime | None = None,
    ) -> list[InferenceEvent]:
        """Send synthetic headlines through the production model; return the events in
        time order, each with the model's output and the true label."""
        mv = self.production_version(name)
        if mv is None:
            raise NotFoundError(f"'{name}' has no production version")
        template = mv.prompt_bundle.get(Task.CLASSIFICATION)
        if template is None:
            raise ConfigError(f"{mv.label} has no classification prompt to simulate traffic with")
        suite = next((s for s in self.suites if s.task is Task.CLASSIFICATION), None)
        labels = suite.labels if suite else ("positive", "negative", "neutral")
        adapter = build_adapter(mv.provider, mv.model_id, mv.params)
        stub_suite = EvalSuite("traffic", "0", Task.CLASSIFICATION, "", (), "", labels)
        events = []
        end = end or utcnow().replace(minute=0, second=0, microsecond=0)
        for req in generate_traffic(
            end=end, days=days, per_day=per_day, shift_from_day=shift_from_day, seed=seed
        ):
            case = EvalCase("live", {"text": req.text}, None)
            prompt = render_prompt(template, stub_suite, case)
            completion = adapter.complete(
                CompletionRequest(prompt, Task.CLASSIFICATION, case.inputs, labels)
            )
            events.append(
                InferenceEvent(
                    ts=req.ts,
                    input_text=req.text,
                    output_label=completion.text.strip(),
                    latency_ms=completion.latency_ms,
                    true_label=req.true_label,
                )
            )
        return sorted(events, key=lambda e: e.ts)

    def simulate_traffic(self, name: str, **kwargs: Any) -> int:
        """Generate synthetic traffic and store it directly (batch path, no stream)."""
        events = self.generate_events(name, **kwargs)
        return self.log_inference(self.production_version(name).id, _records(events))

    def drift_check(
        self, name: str, actor: str, baseline_days: int = 7, current_days: int = 7
    ) -> DriftReport:
        mv = self.production_version(name)
        if mv is None:
            raise NotFoundError(f"'{name}' has no production version")
        latest = self.session.scalar(
            select(func.max(InferenceLog.ts)).where(InferenceLog.model_version_id == mv.id)
        )
        if latest is None:
            raise NotFoundError(f"no inference logs recorded for {mv.label}")
        current_end = latest + timedelta(microseconds=1)
        current_start = current_end - timedelta(days=current_days)
        baseline_start = current_start - timedelta(days=baseline_days)

        def window(start: datetime, end: datetime) -> list[InferenceLog]:
            return list(
                self.session.scalars(
                    select(InferenceLog).where(
                        InferenceLog.model_version_id == mv.id,
                        InferenceLog.ts >= start,
                        InferenceLog.ts < end,
                    )
                )
            )

        base = window(baseline_start, current_start)
        cur = window(current_start, current_end)
        result = compute_drift(
            [r.input_text for r in base],
            [r.output_label for r in base],
            [r.input_text for r in cur],
            [r.output_label for r in cur],
            self.policy.drift,
        )
        return self._record_drift(
            mv,
            actor,
            status=result.status,
            details=result.to_dict(),
            windows=(baseline_start, current_start, current_start, current_end),
        )

    def start_monitor_run(self, name: str, source: str) -> str | None:
        """Open an MLflow run that collects one step per monitored window."""
        mv = self.production_version(name)
        if mv is None:
            raise NotFoundError(f"'{name}' has no production version")
        if self.tracker is None:
            return None
        return self._mlflow("start monitor run", self.tracker.start_monitor_run, mv, source)

    def end_monitor_run(self, run_id: str | None) -> None:
        if self.tracker is not None and run_id:
            self._mlflow("end monitor run", self.tracker.end_run, run_id)

    def record_window(
        self, name: str, window: WindowResult, actor: str, mlflow_run_id: str | None = None
    ) -> DriftReport | None:
        """Persist one window from the stream monitor: its events and, after the
        reference window, a drift report. Alerts flag the production version."""
        mv = self.production_version(name)
        if mv is None:
            raise NotFoundError(f"'{name}' has no production version")
        self.log_inference(mv.id, _records(window.events))
        if self.tracker is not None and mlflow_run_id:
            self._mlflow(
                "log window", self.tracker.log_window, mlflow_run_id, window.index, window.metrics()
            )
        if window.drift is None:
            return None
        return self._record_drift(
            mv,
            actor,
            status=window.status,
            details=window.details(),
            windows=(
                _to_naive_utc(window.reference_start),
                _to_naive_utc(window.reference_end),
                _to_naive_utc(window.start),
                _to_naive_utc(window.end),
            ),
        )

    def _record_drift(
        self,
        mv: ModelVersion,
        actor: str,
        *,
        status: str,
        details: dict[str, Any],
        windows: tuple[datetime, datetime, datetime, datetime],
    ) -> DriftReport:
        report = DriftReport(
            model_version_id=mv.id,
            triggered_by=actor,
            baseline_start=windows[0],
            baseline_end=windows[1],
            current_start=windows[2],
            current_end=windows[3],
            status=status,
            details=details,
        )
        self.session.add(report)
        self.session.flush()
        if status == "alert":
            newly_flagged = not mv.needs_reevaluation
            mv.needs_reevaluation = True
            self.audit.append(
                actor=actor,
                action="drift.alert",
                entity_type="drift_report",
                entity_id=report.id,
                payload={"model_version": mv.label, "alerts": details["alerts"]},
                reason="drift alert; model flagged for re-evaluation",
            )
        else:
            newly_flagged = False
            self.audit.append(
                actor=actor,
                action="drift.checked",
                entity_type="drift_report",
                entity_id=report.id,
                payload={"model_version": mv.label, "status": status},
            )
        self.session.commit()
        if newly_flagged:
            self._sync_mlflow(mv.name)
        return report

    # -------------------------------------------------------------------- audit

    def verify_audit(self) -> VerificationResult:
        return self.audit.verify()

    # ------------------------------------------------------------------- mlflow

    def mlflow_sync(self, name: str) -> list[str]:
        """Re-push lifecycle state to the MLflow registry; returns what was corrected."""
        if self.tracker is None:
            raise ConfigError("MLflow tracking is disabled (MGG_MLFLOW_TRACKING_URI=off)")
        return self.tracker.sync_registry(name, self.list_versions(name))

    def _mlflow(self, what: str, fn: Callable[..., T], *args: Any) -> T | None:
        """MLflow mirrors the governance DB, so its failures never undo a governance
        action. They are logged; `mgg mlflow-sync` repairs the registry afterwards."""
        try:
            return fn(*args)
        except Exception as exc:
            log.warning("MLflow: could not %s: %s", what, exc)
            return None

    def _sync_mlflow(self, name: str) -> None:
        if self.tracker is not None:
            self._mlflow(
                "sync registry", self.tracker.sync_registry, name, self.list_versions(name)
            )

    def _verify_registry_artifact(self, mv: ModelVersion, actor: str) -> None:
        """Before promotion, check that the artifact the MLflow registry serves for this
        version is the configuration that was evaluated and approved. Fails closed."""
        if self.tracker is None or mv.mlflow_version is None:
            return
        try:
            config = self.tracker.fetch_config(mv)
            _, fingerprint = config_hashes(
                config["provider"], config["model_id"], config["prompt_bundle"], config["params"]
            )
        except Exception as exc:
            raise ArtifactIntegrityError(
                f"cannot verify the MLflow artifact of {mv.label}: {exc}"
            ) from exc
        ok = fingerprint == mv.fingerprint
        self.audit.append(
            actor=actor,
            action="artifact.verified" if ok else "artifact.mismatch",
            entity_type="model_version",
            entity_id=mv.id,
            payload={
                "model_version": mv.label,
                "mlflow_version": mv.mlflow_version,
                "expected": mv.fingerprint,
                "found": fingerprint,
            },
        )
        if not ok:
            self.session.commit()
            raise ArtifactIntegrityError(
                f"MLflow artifact of {mv.label} does not match its governed fingerprint; "
                "promotion blocked"
            )

    # ------------------------------------------------------------------ helpers

    def _transition(self, mv: ModelVersion, target: State, actor: str, reason: str) -> None:
        check_transition(mv.state, target)
        previous = mv.state
        mv.state = target
        self.audit.append(
            actor=actor,
            action="state.transition",
            entity_type="model_version",
            entity_id=mv.id,
            payload={"model_version": mv.label, "from": str(previous), "to": str(target)},
            reason=reason,
        )

    def _approval_count(self, mv: ModelVersion) -> int:
        return len(
            {
                a.approver
                for a in self.approvals(mv.id)
                if a.decision == "approve" and a.approver != mv.submitted_by
            }
        )

    def _require_passing_gate(self, mv: ModelVersion) -> None:
        gate = self.latest_gate(mv.id)
        run = self.latest_run(mv.id)
        if gate is None or not gate.passed:
            raise GateNotPassedError(f"{mv.label} has no passing gate decision")
        if run is None or gate.eval_run_id != run.id:
            raise GateNotPassedError(
                f"{mv.label} was re-evaluated after its gate decision; run the gate again"
            )


def _to_naive_utc(ts: datetime) -> datetime:
    return ts if ts.tzinfo is None else ts.astimezone(UTC).replace(tzinfo=None)


def _records(events: Iterable[InferenceEvent]) -> list[InferenceRecord]:
    return [
        InferenceRecord(
            ts=e.ts,
            input_text=e.input_text,
            output_label=e.output_label,
            latency_ms=e.latency_ms,
            true_label=e.true_label,
        )
        for e in events
    ]
