from pathlib import Path

import pytest

from mgg.errors import ConfigError
from mgg.gates import TierPolicy, evaluate_gate, load_policy

TIER = TierPolicy(
    min_metrics={"fin_sentiment.accuracy": 0.90, "fin_extraction.field_f1": 0.95},
    min_schema_validity=1.0,
    max_regression_pts=2.0,
    max_latency_p95_ms=1500,
    required_approvals=2,
)
SUITES = [
    {"name": "fin_sentiment", "version": "1.0", "sha256": "aaa"},
    {"name": "fin_extraction", "version": "1.0", "sha256": "bbb"},
]


def metrics(acc: float = 0.95, f1: float = 0.98, validity: float = 1.0, p95: float = 500.0):
    return {
        "fin_sentiment": {"accuracy": acc},
        "fin_extraction": {"field_f1": f1, "schema_validity": validity},
        "overall": {"schema_validity": validity, "latency_p95_ms": p95, "cost_usd": 0.01},
    }


def failing(result) -> set[str]:
    return {c.name for c in result.checks if not c.passed}


def test_passes_when_all_thresholds_met() -> None:
    result = evaluate_gate(TIER, metrics(), SUITES)
    assert result.passed
    assert result.reasons == []


def test_accuracy_below_threshold_fails_with_reason() -> None:
    result = evaluate_gate(TIER, metrics(acc=0.85), SUITES)
    assert not result.passed
    assert failing(result) == {"min:fin_sentiment.accuracy"}
    assert "fin_sentiment.accuracy = 0.850 (min 0.900)" in result.reasons


def test_threshold_is_inclusive() -> None:
    assert evaluate_gate(TIER, metrics(acc=0.90), SUITES).passed


def test_schema_validity_must_be_100_percent() -> None:
    result = evaluate_gate(TIER, metrics(validity=0.99), SUITES)
    assert failing(result) == {"schema_validity"}


def test_p95_latency_bound() -> None:
    result = evaluate_gate(TIER, metrics(p95=2400.0), SUITES)
    assert failing(result) == {"latency_p95"}


def test_missing_suite_fails() -> None:
    partial = {"fin_sentiment": {"accuracy": 0.99}, "overall": metrics()["overall"]}
    result = evaluate_gate(TIER, partial, SUITES[:1])
    assert {"required_suites", "min:fin_extraction.field_f1"} <= failing(result)


def test_regression_beyond_tolerance_fails_even_above_threshold() -> None:
    # 0.95 clears the 0.90 floor but is 3 pts below production's 0.98.
    result = evaluate_gate(TIER, metrics(acc=0.95), SUITES, metrics(acc=0.98), SUITES)
    assert not result.passed
    assert failing(result) == {"regression:fin_sentiment.accuracy"}
    assert any("regressed 3.0 pts" in r for r in result.reasons)


def test_regression_within_tolerance_passes() -> None:
    result = evaluate_gate(TIER, metrics(acc=0.96), SUITES, metrics(acc=0.98), SUITES)
    assert result.passed


def test_improvement_is_not_a_regression() -> None:
    result = evaluate_gate(TIER, metrics(acc=0.99), SUITES, metrics(acc=0.91), SUITES)
    assert result.passed


def test_no_baseline_skips_regression() -> None:
    result = evaluate_gate(TIER, metrics(), SUITES, None, None)
    check = next(c for c in result.checks if c.name == "regression")
    assert check.passed and "skipped" in check.message


def test_changed_suite_is_not_compared() -> None:
    changed = [dict(SUITES[0], sha256="different"), SUITES[1]]
    result = evaluate_gate(TIER, metrics(acc=0.91), changed, metrics(acc=0.99), SUITES)
    check = next(c for c in result.checks if c.name == "regression:fin_sentiment.accuracy")
    assert check.passed and "not comparable" in check.message


def test_repository_policy_loads() -> None:
    policy = load_policy(Path(__file__).resolve().parents[1] / "policies" / "gates.yaml")
    assert set(policy.tiers) == {"low", "medium", "high"}
    assert policy.tier("high").required_approvals == 2
    assert policy.tier("high").required_suites == {"fin_sentiment", "fin_extraction", "fin_qa"}
    assert len(policy.sha256) == 64


def test_policy_rejects_zero_approvals(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text("tiers:\n  low:\n    min_metrics: {a.b: 0.5}\n    required_approvals: 0\n")
    with pytest.raises(ConfigError, match="four-eyes"):
        load_policy(path)


def test_policy_rejects_unknown_tier(tmp_path: Path) -> None:
    path = tmp_path / "p.yaml"
    path.write_text("tiers:\n  critical:\n    min_metrics: {a.b: 0.5}\n")
    with pytest.raises(ConfigError, match="unknown risk tier"):
        load_policy(path)
