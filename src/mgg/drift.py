"""Embedding-free drift detection on production inputs and outputs.

* Numeric text features (length, digit ratio, ...) -> PSI + two-sample KS test.
* Output label distribution -> categorical PSI.
* Vocabulary -> out-of-vocabulary rate of the current window vs the baseline.

KS is very sensitive at large sample sizes, so on its own it only raises a
warning; alerts need a material PSI (effect size), label shift or OOV rate.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mgg.gates import DriftPolicy

_EPS = 1e-6
_TOKEN = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")


def psi(baseline: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """Population Stability Index with quantile bins taken from the baseline."""
    base = np.asarray(baseline, dtype=float)
    cur = np.asarray(current, dtype=float)
    if base.size == 0 or cur.size == 0:
        return 0.0
    # Right-closed bins on baseline quantiles; ties (e.g. many zeros) stay in one bin
    # instead of collapsing the histogram, so shifts away from a constant still show.
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)[1:-1]))
    n_bins = edges.size + 1
    base_pct = np.bincount(np.searchsorted(edges, base, side="left"), minlength=n_bins) / base.size
    cur_pct = np.bincount(np.searchsorted(edges, cur, side="left"), minlength=n_bins) / cur.size
    base_pct = np.clip(base_pct, _EPS, None)
    cur_pct = np.clip(cur_pct, _EPS, None)
    return float(np.sum((cur_pct - base_pct) * np.log(cur_pct / base_pct)))


def categorical_psi(baseline: Mapping[str, int], current: Mapping[str, int]) -> float:
    categories = set(baseline) | set(current)
    base_total = sum(baseline.values()) or 1
    cur_total = sum(current.values()) or 1
    total = 0.0
    for cat in categories:
        b = max(baseline.get(cat, 0) / base_total, _EPS)
        c = max(current.get(cat, 0) / cur_total, _EPS)
        total += (c - b) * math.log(c / b)
    return total


def _kolmogorov_q(lam: float) -> float:
    """Survival function of the Kolmogorov distribution."""
    if lam < 1e-3:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = 2 * (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-10:
            break
    return min(max(total, 0.0), 1.0)


def ks_2samp(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    x = np.sort(np.asarray(a, dtype=float))
    y = np.sort(np.asarray(b, dtype=float))
    n, m = x.size, y.size
    if n == 0 or m == 0:
        return 0.0, 1.0
    grid = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, grid, side="right") / n
    cdf_y = np.searchsorted(y, grid, side="right") / m
    d = float(np.max(np.abs(cdf_x - cdf_y)))
    en = math.sqrt(n * m / (n + m))
    p_value = _kolmogorov_q((en + 0.12 + 0.11 / en) * d)
    return d, p_value


def text_features(text: str) -> dict[str, float]:
    tokens = _TOKEN.findall(text)
    letters = [c for c in text if c.isalpha()]
    return {
        "char_length": float(len(text)),
        "token_count": float(len(tokens)),
        "avg_token_length": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
        "uppercase_ratio": sum(c.isupper() for c in letters) / max(len(letters), 1),
    }


def oov_rate(baseline_texts: Sequence[str], current_texts: Sequence[str]) -> float:
    vocab = {t.lower() for text in baseline_texts for t in _TOKEN.findall(text) if t.isalpha()}
    current = [t.lower() for text in current_texts for t in _TOKEN.findall(text) if t.isalpha()]
    if not current:
        return 0.0
    return sum(t not in vocab for t in current) / len(current)


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    status: str


@dataclass(frozen=True)
class DriftResult:
    status: str  # ok | warn | alert | insufficient_data
    n_baseline: int
    n_current: int
    features: list[FeatureDrift]
    label_psi: float
    label_distribution_baseline: dict[str, float]
    label_distribution_current: dict[str, float]
    oov_rate: float
    alerts: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _distribution(labels: Sequence[str]) -> dict[str, float]:
    counts = Counter(labels)
    total = sum(counts.values()) or 1
    return {k: round(v / total, 4) for k, v in sorted(counts.items())}


def compute_drift(
    baseline_texts: Sequence[str],
    baseline_labels: Sequence[str],
    current_texts: Sequence[str],
    current_labels: Sequence[str],
    policy: DriftPolicy,
) -> DriftResult:
    n_base, n_cur = len(baseline_texts), len(current_texts)
    if min(n_base, n_cur) < policy.min_samples:
        return DriftResult(
            "insufficient_data",
            n_base,
            n_cur,
            [],
            0.0,
            {},
            {},
            0.0,
            [],
            [f"need at least {policy.min_samples} samples per window (got {n_base}/{n_cur})"],
        )

    base_feats = [text_features(t) for t in baseline_texts]
    cur_feats = [text_features(t) for t in current_texts]
    alerts: list[str] = []
    warnings: list[str] = []
    features: list[FeatureDrift] = []
    for name in base_feats[0]:
        b = [f[name] for f in base_feats]
        c = [f[name] for f in cur_feats]
        value = psi(b, c)
        d, p = ks_2samp(b, c)
        if value >= policy.psi_alert:
            status = "alert"
            alerts.append(f"input feature '{name}' PSI {value:.3f} >= {policy.psi_alert}")
        elif value >= policy.psi_warn or p < policy.ks_alpha:
            status = "warn"
            warnings.append(f"input feature '{name}' PSI {value:.3f}, KS p={p:.2g}")
        else:
            status = "ok"
        features.append(FeatureDrift(name, round(value, 4), round(d, 4), p, status))

    label_value = categorical_psi(Counter(baseline_labels), Counter(current_labels))
    if label_value >= policy.label_psi_alert:
        alerts.append(
            f"output label distribution PSI {label_value:.3f} >= {policy.label_psi_alert}"
        )

    oov = oov_rate(baseline_texts, current_texts)
    if oov >= policy.oov_alert:
        alerts.append(f"out-of-vocabulary rate {oov:.1%} >= {policy.oov_alert:.0%}")

    status = "alert" if alerts else "warn" if warnings else "ok"
    return DriftResult(
        status=status,
        n_baseline=n_base,
        n_current=n_cur,
        features=features,
        label_psi=round(label_value, 4),
        label_distribution_baseline=_distribution(baseline_labels),
        label_distribution_current=_distribution(current_labels),
        oov_rate=round(oov, 4),
        alerts=alerts,
        warnings=warnings,
    )
