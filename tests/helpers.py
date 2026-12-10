"""Shared test helpers (kept out of conftest so tests can import them)."""

from __future__ import annotations

from pathlib import Path

import yaml

from mgg.models import ModelVersion
from mgg.schemas import RegistrationRequest
from mgg.service import GovernanceService

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "examples" / "prompts"


def prompt_bundle(name: str) -> dict[str, str]:
    return yaml.safe_load((PROMPTS / f"{name}.yaml").read_text(encoding="utf-8"))


def register(
    svc: GovernanceService,
    *,
    model_id: str = "mock-fin-base",
    prompts: str = "v1-baseline",
    submitter: str = "alice",
    risk_tier: str = "high",
    name: str = "earnings-assistant",
) -> ModelVersion:
    return svc.register(
        RegistrationRequest(
            name=name,
            model_id=model_id,
            prompt_bundle=prompt_bundle(prompts),
            dataset_version="news-2025-03",
            eval_set_version="fin-golden-1.0",
            owner="research-ai",
            submitted_by=submitter,
            risk_tier=risk_tier,
        )
    )


def to_production(svc: GovernanceService, mv: ModelVersion) -> ModelVersion:
    """Drive a registered version through evaluate -> gate -> 2 approvals -> promote."""
    svc.evaluate(mv.id, "ci-bot")
    decision = svc.gate(mv.id, "ci-bot")
    assert decision.passed, decision.checks
    svc.decide(mv.id, "bob", "approve", "ok")
    svc.decide(mv.id, "carol", "approve", "ok")
    return svc.promote(mv.id, "release-mgr", "CHG-1")
