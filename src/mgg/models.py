"""ORM tables. Plain relational schema, so everything is queryable with SQL."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy import UniqueConstraint as Unique
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mgg.db import Base, utcnow


class ModelVersion(Base):
    """One immutable model + prompt configuration. Changing anything means a new version."""

    __tablename__ = "model_versions"
    __table_args__ = (Unique("name", "version"), Unique("name", "fingerprint"))

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int] = mapped_column(Integer)
    provider: Mapped[str] = mapped_column(String(40))
    model_id: Mapped[str] = mapped_column(String(120))
    prompt_bundle: Mapped[dict[str, str]] = mapped_column(JSON)
    prompt_hash: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    fingerprint: Mapped[str] = mapped_column(String(64))
    dataset_version: Mapped[str] = mapped_column(String(80))
    eval_set_version: Mapped[str] = mapped_column(String(80))
    owner: Mapped[str] = mapped_column(String(80))
    submitted_by: Mapped[str] = mapped_column(String(80))
    risk_tier: Mapped[str] = mapped_column(String(20))
    state: Mapped[str] = mapped_column(String(30), index=True)
    needs_reevaluation: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    promoted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # MLflow registered model version, set on the first evaluation when tracking is on.
    mlflow_version: Mapped[str | None] = mapped_column(String(20), nullable=True)

    eval_runs: Mapped[list[EvalRun]] = relationship(back_populates="model_version")
    approvals: Mapped[list[Approval]] = relationship(back_populates="model_version")

    @property
    def label(self) -> str:
        return f"{self.name}@v{self.version}"


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    triggered_by: Mapped[str] = mapped_column(String(80))
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    # [{"name": ..., "version": ..., "sha256": ...}] for each suite that was run
    suites: Mapped[list[dict[str, str]]] = mapped_column(JSON)
    # {"fin_sentiment": {"accuracy": 0.93, ...}, "overall": {...}}
    metrics: Mapped[dict[str, dict[str, float]]] = mapped_column(JSON)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    model_version: Mapped[ModelVersion] = relationship(back_populates="eval_runs")
    cases: Mapped[list[EvalCaseResult]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class EvalCaseResult(Base):
    __tablename__ = "eval_case_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id"), index=True)
    suite: Mapped[str] = mapped_column(String(80))
    case_id: Mapped[str] = mapped_column(String(80))
    task: Mapped[str] = mapped_column(String(30))
    expected: Mapped[Any] = mapped_column(JSON)
    output: Mapped[str] = mapped_column(Text)
    score: Mapped[float] = mapped_column(Float)
    correct: Mapped[bool] = mapped_column(Boolean)
    schema_valid: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float)
    cost_usd: Mapped[float] = mapped_column(Float)

    run: Mapped[EvalRun] = relationship(back_populates="cases")


class GateDecision(Base):
    __tablename__ = "gate_decisions"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    eval_run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id"))
    baseline_run_id: Mapped[int | None] = mapped_column(ForeignKey("eval_runs.id"), nullable=True)
    risk_tier: Mapped[str] = mapped_column(String(20))
    policy_sha256: Mapped[str] = mapped_column(String(64))
    passed: Mapped[bool] = mapped_column(Boolean)
    checks: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    decided_by: Mapped[str] = mapped_column(String(80))
    decided_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Approval(Base):
    __tablename__ = "approvals"
    __table_args__ = (Unique("model_version_id", "approver"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    approver: Mapped[str] = mapped_column(String(80))
    decision: Mapped[str] = mapped_column(String(10))  # "approve" | "reject"
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    model_version: Mapped[ModelVersion] = relationship(back_populates="approvals")


class InferenceLog(Base):
    """One production request/response, the raw material for drift monitoring."""

    __tablename__ = "inference_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    task: Mapped[str] = mapped_column(String(30))
    input_text: Mapped[str] = mapped_column(Text)
    output_label: Mapped[str] = mapped_column(String(80))
    latency_ms: Mapped[float] = mapped_column(Float)
    true_label: Mapped[str | None] = mapped_column(String(80), nullable=True)


class DriftReport(Base):
    __tablename__ = "drift_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    triggered_by: Mapped[str] = mapped_column(String(80))
    baseline_start: Mapped[datetime] = mapped_column(DateTime)
    baseline_end: Mapped[datetime] = mapped_column(DateTime)
    current_start: Mapped[datetime] = mapped_column(DateTime)
    current_end: Mapped[datetime] = mapped_column(DateTime)
    status: Mapped[str] = mapped_column(String(20))  # ok | warn | alert | insufficient_data
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


class AuditEntry(Base):
    """Hash-chained, append-only record of every governance event."""

    __tablename__ = "audit_log"

    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    ts: Mapped[str] = mapped_column(String(32))  # ISO-8601, stored as text so hashing is exact
    actor: Mapped[str] = mapped_column(String(80))
    action: Mapped[str] = mapped_column(String(60), index=True)
    entity_type: Mapped[str] = mapped_column(String(40))
    entity_id: Mapped[str] = mapped_column(String(80))
    payload: Mapped[str] = mapped_column(Text)  # canonical JSON
    reason: Mapped[str] = mapped_column(Text, default="")
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)
