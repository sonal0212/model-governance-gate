"""Governance policy (per risk tier) and the evaluation gate."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mgg.abtest import SuiteComparison
from mgg.errors import ConfigError

RISK_TIERS = ("low", "medium", "high")


@dataclass(frozen=True)
class TierPolicy:
    min_metrics: dict[str, float]
    min_schema_validity: float = 1.0
    max_regression_pts: float = 2.0
    max_latency_p95_ms: float | None = None
    max_cost_usd_per_run: float | None = None
    required_approvals: int = 1
    description: str = ""

    @property
    def required_suites(self) -> set[str]:
        return {key.split(".", 1)[0] for key in self.min_metrics}


@dataclass(frozen=True)
class DriftPolicy:
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    label_psi_alert: float = 0.20
    ks_alpha: float = 0.01
    oov_alert: float = 0.20
    min_samples: int = 50
    # Streaming monitor: performance floor on events that carry a ground-truth label.
    min_live_accuracy: float = 0.90


@dataclass(frozen=True)
class Policy:
    version: str
    sha256: str
    tiers: dict[str, TierPolicy]
    drift: DriftPolicy = field(default_factory=DriftPolicy)
    ab_alpha: float = 0.05  # significance level of the champion/challenger test

    def tier(self, name: str) -> TierPolicy:
        if name not in self.tiers:
            raise ConfigError(f"policy has no risk tier '{name}'")
        return self.tiers[name]


def load_policy(path: Path) -> Policy:
    if not path.exists():
        raise ConfigError(f"policy file not found: {path}")
    raw = path.read_bytes()
    data = yaml.safe_load(raw) or {}
    tiers: dict[str, TierPolicy] = {}
    for name, spec in (data.get("tiers") or {}).items():
        if name not in RISK_TIERS:
            raise ConfigError(f"unknown risk tier '{name}' in {path}")
        metrics = {str(k): float(v) for k, v in (spec.get("min_metrics") or {}).items()}
        if any("." not in key for key in metrics):
            raise ConfigError(f"tier '{name}': metric keys must look like '<suite>.<metric>'")
        approvals = int(spec.get("required_approvals", 1))
        if approvals < 1:
            raise ConfigError(f"tier '{name}': required_approvals must be >= 1 (four-eyes rule)")
        tiers[name] = TierPolicy(
            min_metrics=metrics,
            min_schema_validity=float(spec.get("min_schema_validity", 1.0)),
            max_regression_pts=float(spec.get("max_regression_pts", 2.0)),
            max_latency_p95_ms=spec.get("max_latency_p95_ms"),
            max_cost_usd_per_run=spec.get("max_cost_usd_per_run"),
            required_approvals=approvals,
            description=str(spec.get("description", "")),
        )
    if not tiers:
        raise ConfigError(f"policy {path} defines no tiers")
    drift = DriftPolicy(**(data.get("drift") or {}))
    return Policy(
        version=str(data.get("version", "unversioned")),
        sha256=hashlib.sha256(raw).hexdigest(),
        tiers=tiers,
        drift=drift,
        ab_alpha=float((data.get("ab_test") or {}).get("alpha", 0.05)),
    )


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    observed: float | None
    threshold: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    checks: list[GateCheck]

    @property
    def reasons(self) -> list[str]:
        return [c.message for c in self.checks if not c.passed]


def _metric(metrics: dict[str, dict[str, float]], key: str) -> float | None:
    suite, name = key.split(".", 1)
    return metrics.get(suite, {}).get(name)


def evaluate_gate(
    tier: TierPolicy,
    candidate_metrics: dict[str, dict[str, float]],
    candidate_suites: list[dict[str, str]],
    baseline_metrics: dict[str, dict[str, float]] | None = None,
    baseline_suites: list[dict[str, str]] | None = None,
    ab: list[SuiteComparison] | None = None,
) -> GateResult:
    """Check candidate metrics against tier thresholds, the production baseline and,
    when given, the paired A/B comparison with production."""
    checks: list[GateCheck] = []

    ran = {s["name"] for s in candidate_suites}
    missing = sorted(tier.required_suites - ran)
    checks.append(
        GateCheck(
            "required_suites",
            not missing,
            None,
            None,
            f"missing required suites: {', '.join(missing)}"
            if missing
            else "all required suites ran",
        )
    )

    for key, minimum in sorted(tier.min_metrics.items()):
        value = _metric(candidate_metrics, key)
        ok = value is not None and value >= minimum
        shown = "n/a" if value is None else f"{value:.3f}"
        checks.append(
            GateCheck(f"min:{key}", ok, value, minimum, f"{key} = {shown} (min {minimum:.3f})")
        )

    validity = candidate_metrics.get("overall", {}).get("schema_validity")
    checks.append(
        GateCheck(
            "schema_validity",
            validity is not None and validity >= tier.min_schema_validity,
            validity,
            tier.min_schema_validity,
            f"schema validity = {validity if validity is None else f'{validity:.1%}'} "
            f"(min {tier.min_schema_validity:.0%})",
        )
    )

    if tier.max_latency_p95_ms is not None:
        p95 = candidate_metrics.get("overall", {}).get("latency_p95_ms")
        checks.append(
            GateCheck(
                "latency_p95",
                p95 is not None and p95 <= tier.max_latency_p95_ms,
                p95,
                float(tier.max_latency_p95_ms),
                f"p95 latency = {p95:.0f} ms (max {tier.max_latency_p95_ms:.0f} ms)"
                if p95 is not None
                else "p95 latency not measured",
            )
        )

    if tier.max_cost_usd_per_run is not None:
        cost = candidate_metrics.get("overall", {}).get("cost_usd")
        checks.append(
            GateCheck(
                "cost",
                cost is not None and cost <= tier.max_cost_usd_per_run,
                cost,
                float(tier.max_cost_usd_per_run),
                f"eval run cost = ${cost:.4f} (max ${tier.max_cost_usd_per_run:.4f})"
                if cost is not None
                else "cost not measured",
            )
        )

    checks.extend(
        _regression_checks(
            tier, candidate_metrics, baseline_metrics, candidate_suites, baseline_suites
        )
    )
    for comparison in ab or []:
        checks.append(
            GateCheck(
                f"ab:{comparison.suite}",
                comparison.verdict != "challenger_worse",
                comparison.p_value,
                None,
                comparison.summary,
            )
        )
    return GateResult(passed=all(c.passed for c in checks), checks=checks)


def _regression_checks(
    tier: TierPolicy,
    candidate: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]] | None,
    candidate_suites: list[dict[str, str]],
    baseline_suites: list[dict[str, str]] | None,
) -> list[GateCheck]:
    if baseline is None:
        return [
            GateCheck(
                "regression", True, None, None, "no production baseline; regression check skipped"
            )
        ]

    candidate_versions = {s["name"]: s["sha256"] for s in candidate_suites}
    baseline_versions = {s["name"]: s["sha256"] for s in baseline_suites or []}
    checks: list[GateCheck] = []
    for key in sorted(tier.min_metrics):
        suite = key.split(".", 1)[0]
        if candidate_versions.get(suite) != baseline_versions.get(suite):
            checks.append(
                GateCheck(
                    f"regression:{key}",
                    True,
                    None,
                    None,
                    f"{key}: suite content changed since baseline; not comparable",
                )
            )
            continue
        new, old = _metric(candidate, key), _metric(baseline, key)
        if new is None or old is None:
            continue
        drop_pts = round((old - new) * 100, 4)
        checks.append(
            GateCheck(
                f"regression:{key}",
                drop_pts <= tier.max_regression_pts,
                drop_pts,
                tier.max_regression_pts,
                f"{key} regressed {drop_pts:.1f} pts vs production "
                f"({old:.3f} -> {new:.3f}, max {tier.max_regression_pts:.1f})"
                if drop_pts > 0
                else f"{key}: no regression vs production ({old:.3f} -> {new:.3f})",
            )
        )
    return checks
