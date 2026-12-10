"""Pydantic request/response models shared by the API and the CLI."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Provider = Literal["mock", "openai", "anthropic"]
RiskTier = Literal["low", "medium", "high"]
Actor = Annotated[
    str, StringConstraints(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.@-]+$")
]


class RegistrationRequest(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,99}$")
    provider: Provider = "mock"
    model_id: str = Field(min_length=1, max_length=120)
    prompt_bundle: dict[str, str]
    params: dict[str, Any] = Field(default_factory=dict)
    dataset_version: str = Field(min_length=1, max_length=80)
    eval_set_version: str = Field(min_length=1, max_length=80)
    owner: Actor
    submitted_by: Actor
    risk_tier: RiskTier

    @field_validator("prompt_bundle")
    @classmethod
    def _non_empty_bundle(cls, value: dict[str, str]) -> dict[str, str]:
        if not value or any(not v.strip() for v in value.values()):
            raise ValueError("prompt_bundle needs at least one non-empty template")
        return value


class ActorRequest(BaseModel):
    actor: Actor
    reason: str = ""


class ApprovalRequest(BaseModel):
    approver: Actor
    decision: Literal["approve", "reject"] = "approve"
    comment: str = ""


class RollbackRequest(BaseModel):
    actor: Actor
    reason: str = Field(min_length=3)
    to_version: int | None = None


class DriftCheckRequest(BaseModel):
    actor: Actor
    baseline_days: int = Field(default=7, ge=1, le=90)
    current_days: int = Field(default=7, ge=1, le=90)


class InferenceRecord(BaseModel):
    ts: datetime
    task: str = "classification"
    input_text: str
    output_label: str
    latency_ms: float = 0.0
    true_label: str | None = None


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    name: str
    version: int
    label: str
    provider: str
    model_id: str
    prompt_hash: str
    fingerprint: str
    dataset_version: str
    eval_set_version: str
    owner: str
    submitted_by: str
    risk_tier: str
    state: str
    needs_reevaluation: bool
    mlflow_version: str | None
    created_at: datetime
    promoted_at: datetime | None


class EvalRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_version_id: int
    triggered_by: str
    started_at: datetime
    suites: list[dict[str, str]]
    metrics: dict[str, dict[str, float]]
    mlflow_run_id: str | None


class GateDecisionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_version_id: int
    eval_run_id: int
    baseline_run_id: int | None
    risk_tier: str
    policy_sha256: str
    passed: bool
    checks: list[dict[str, Any]]
    decided_by: str
    decided_at: datetime


class ApprovalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_version_id: int
    approver: str
    decision: str
    comment: str
    created_at: datetime


class DriftReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    model_version_id: int
    status: str
    baseline_start: datetime
    baseline_end: datetime
    current_start: datetime
    current_end: datetime
    details: dict[str, Any]


class AuditEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    seq: int
    ts: str
    actor: str
    action: str
    entity_type: str
    entity_id: str
    payload: str
    reason: str
    prev_hash: str
    hash: str
