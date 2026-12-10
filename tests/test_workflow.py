"""End-to-end governance rules through the service layer (offline, mock adapter)."""

from datetime import datetime

import pytest

from mgg.errors import (
    ConfigError,
    FourEyesViolationError,
    GateNotPassedError,
    IllegalTransitionError,
    NotFoundError,
)
from mgg.lifecycle import State
from mgg.service import GovernanceService
from tests.helpers import register, to_production


def actions(svc: GovernanceService) -> list[str]:
    return [e.action for e in svc.audit.entries()]


def test_register_assigns_versions_and_hashes(svc: GovernanceService) -> None:
    v1 = register(svc)
    v2 = register(svc, prompts="v3-fixed")
    assert (v1.version, v2.version) == (1, 2)
    assert v1.state == State.DRAFT
    assert v1.prompt_hash != v2.prompt_hash
    assert svc.get("earnings-assistant@v2").id == v2.id


def test_identical_configuration_cannot_be_registered_twice(svc: GovernanceService) -> None:
    register(svc)
    with pytest.raises(ConfigError, match="already registered"):
        register(svc, submitter="dave")


def test_full_promotion_path(svc: GovernanceService) -> None:
    mv = to_production(svc, register(svc))
    assert mv.state == State.PRODUCTION
    assert mv.promoted_at is not None
    assert svc.production_version("earnings-assistant").id == mv.id
    assert svc.verify_audit().ok
    assert actions(svc).count("state.transition") == 4


def test_gate_failure_rejects_version(svc: GovernanceService) -> None:
    mv = register(svc, model_id="mock-fin-pro", prompts="v2-refactor")
    svc.evaluate(mv.id, "ci-bot")
    decision = svc.gate(mv.id, "ci-bot")
    assert not decision.passed
    failed = {c["name"] for c in decision.checks if not c["passed"]}
    assert {"schema_validity", "min:fin_extraction.field_f1"} <= failed
    assert svc.get(mv.id).state == State.REJECTED
    with pytest.raises(IllegalTransitionError):
        svc.decide(mv.id, "bob", "approve")
    with pytest.raises(IllegalTransitionError):
        svc.evaluate(mv.id, "ci-bot")


def test_latency_bound_blocks_slow_model(svc: GovernanceService) -> None:
    mv = register(svc, model_id="mock-fin-slow", prompts="v3-fixed")
    svc.evaluate(mv.id, "ci-bot")
    decision = svc.gate(mv.id, "ci-bot")
    assert not decision.passed
    assert [c["name"] for c in decision.checks if not c["passed"]] == ["latency_p95"]


def test_regression_against_production_is_detected(svc: GovernanceService) -> None:
    to_production(svc, register(svc, model_id="mock-fin-pro", prompts="v3-fixed"))
    # mock-fin-base still clears every absolute floor, but is worse than production.
    candidate = register(svc, model_id="mock-fin-base", prompts="v1-baseline")
    svc.evaluate(candidate.id, "ci-bot")
    decision = svc.gate(candidate.id, "ci-bot")
    assert not decision.passed
    assert decision.baseline_run_id is not None
    failed = [c for c in decision.checks if not c["passed"]]
    assert failed and all(c["name"].startswith("regression:") for c in failed)
    assert any(c["name"] == "regression:fin_sentiment.accuracy" for c in failed)


def test_gate_requires_eval_run(svc: GovernanceService) -> None:
    mv = register(svc)
    with pytest.raises(IllegalTransitionError):
        svc.gate(mv.id, "ci-bot")  # still draft


def test_four_eyes_submitter_cannot_approve(svc: GovernanceService) -> None:
    mv = register(svc, submitter="alice")
    svc.evaluate(mv.id, "ci-bot")
    svc.gate(mv.id, "ci-bot")
    with pytest.raises(FourEyesViolationError, match="four-eyes"):
        svc.decide(mv.id, "alice", "approve")
    assert "approval.blocked" in actions(svc)
    assert svc.get(mv.id).state == State.PENDING_APPROVAL
    assert svc.approvals(mv.id) == []


def test_same_approver_cannot_count_twice(svc: GovernanceService) -> None:
    mv = register(svc)
    svc.evaluate(mv.id, "ci-bot")
    svc.gate(mv.id, "ci-bot")
    svc.decide(mv.id, "bob", "approve")
    with pytest.raises(FourEyesViolationError, match="already signed off"):
        svc.decide(mv.id, "bob", "approve")
    # high tier needs two distinct approvers
    assert svc.get(mv.id).state == State.PENDING_APPROVAL
    with pytest.raises(IllegalTransitionError):
        svc.promote(mv.id, "release-mgr")


def test_medium_tier_needs_one_approval(svc: GovernanceService) -> None:
    mv = register(svc, risk_tier="medium")
    svc.evaluate(mv.id, "ci-bot")
    svc.gate(mv.id, "ci-bot")
    svc.decide(mv.id, "bob", "approve")
    assert svc.get(mv.id).state == State.APPROVED


def test_reject_decision_is_terminal(svc: GovernanceService) -> None:
    mv = register(svc)
    svc.evaluate(mv.id, "ci-bot")
    svc.gate(mv.id, "ci-bot")
    svc.decide(mv.id, "bob", "reject", "prompt change not justified")
    assert svc.get(mv.id).state == State.REJECTED


def test_promote_rechecks_controls(svc: GovernanceService) -> None:
    mv = register(svc, risk_tier="medium")
    svc.evaluate(mv.id, "ci-bot")
    svc.gate(mv.id, "ci-bot")
    svc.decide(mv.id, "bob", "approve")
    # Simulate a state tampered with outside the workflow: drop the gate decision's pass.
    gate = svc.latest_gate(mv.id)
    gate.passed = False
    svc.session.commit()
    with pytest.raises(GateNotPassedError):
        svc.promote(mv.id, "release-mgr")


def test_promotion_deprecates_previous_and_rollback_restores(svc: GovernanceService) -> None:
    v1 = to_production(svc, register(svc))
    v2 = to_production(svc, register(svc, model_id="mock-fin-pro", prompts="v3-fixed"))
    assert svc.get(v1.id).state == State.DEPRECATED
    assert svc.get(v2.id).state == State.PRODUCTION

    restored = svc.rollback("earnings-assistant", "oncall", "INC-1 bad outputs")
    assert restored.id == v1.id
    assert svc.get(v1.id).state == State.PRODUCTION
    assert svc.get(v2.id).state == State.ROLLED_BACK
    assert "model.rolled_back" in actions(svc)
    assert svc.verify_audit().ok


def test_rollback_without_previous_version(svc: GovernanceService) -> None:
    to_production(svc, register(svc))
    with pytest.raises(NotFoundError, match="no previous"):
        svc.rollback("earnings-assistant", "oncall", "nothing to go back to")


def test_rollback_requires_reason(svc: GovernanceService) -> None:
    with pytest.raises(ConfigError, match="reason"):
        svc.rollback("earnings-assistant", "oncall", "  ")


def test_drift_alert_flags_model_and_reevaluation_clears_it(svc: GovernanceService) -> None:
    mv = to_production(svc, register(svc))
    count = svc.simulate_traffic(
        "earnings-assistant", days=14, per_day=60, shift_from_day=8, end=datetime(2025, 6, 1)
    )
    assert count == 14 * 60
    report = svc.drift_check("earnings-assistant", "monitor")
    assert report.status == "alert"
    assert svc.get(mv.id).needs_reevaluation
    assert "drift.alert" in actions(svc)

    svc.evaluate(mv.id, "ci-bot")  # production re-evaluation is allowed
    assert not svc.get(mv.id).needs_reevaluation
    assert svc.get(mv.id).state == State.PRODUCTION


def test_stable_traffic_does_not_alert(svc: GovernanceService) -> None:
    mv = to_production(svc, register(svc))
    svc.simulate_traffic(
        "earnings-assistant", days=14, per_day=60, shift_from_day=None, end=datetime(2025, 6, 1)
    )
    report = svc.drift_check("earnings-assistant", "monitor")
    assert report.status in {"ok", "warn"}
    assert not svc.get(mv.id).needs_reevaluation


def test_drift_check_requires_production(svc: GovernanceService) -> None:
    with pytest.raises(NotFoundError):
        svc.drift_check("earnings-assistant", "monitor")
