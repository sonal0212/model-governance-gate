"""Offline A/B comparison of a champion and a challenger on the same eval set.

Both versions answer the same golden cases, so the comparison is paired:

* McNemar's exact test on per-case correctness decides whether the difference is
  real. Only the discordant pairs matter: b = cases only the champion got right,
  c = cases only the challenger got right. Under H0 they are equally likely.
* A paired bootstrap gives a confidence interval for the change in mean case score
  (accuracy, field F1 or token F1, depending on the task), as an effect size.

The gate blocks a challenger that is significantly worse on any suite. With eval sets
of 12-20 cases only large effects reach significance; the point-based regression
check in `gates.py` still covers smaller drops.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mgg.models import EvalRun


@dataclass(frozen=True)
class SuiteComparison:
    suite: str
    n_cases: int
    champion_score: float
    challenger_score: float
    diff: float
    ci_low: float
    ci_high: float
    champion_only_correct: int  # b
    challenger_only_correct: int  # c
    p_value: float
    # challenger_better | challenger_worse | no_significant_difference | not_comparable
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def summary(self) -> str:
        if self.verdict == "not_comparable":
            return f"A/B {self.suite}: suite changed between runs; not comparable"
        return (
            f"A/B {self.suite}: {self.champion_score:.3f} -> {self.challenger_score:.3f} "
            f"(diff {self.diff:+.3f}, 95% CI [{self.ci_low:+.3f}, {self.ci_high:+.3f}], "
            f"McNemar p={self.p_value:.3g}, n={self.n_cases}) -> {self.verdict}"
        )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of b vs c with p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(
    diffs: Sequence[float], *, resamples: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of paired differences. Seeded: reproducible."""
    values = np.asarray(diffs, dtype=float)
    if values.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[idx].mean(axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def compare_runs(
    champion: EvalRun, challenger: EvalRun, alpha: float = 0.05
) -> list[SuiteComparison]:
    """Compare two eval runs suite by suite, pairing cases by (suite, case_id)."""
    champ_sha = {s["name"]: s["sha256"] for s in champion.suites}
    chall_sha = {s["name"]: s["sha256"] for s in challenger.suites}
    champ_cases = {(c.suite, c.case_id): c for c in champion.cases}

    results: list[SuiteComparison] = []
    for suite in sorted(set(champ_sha) & set(chall_sha)):
        if champ_sha[suite] != chall_sha[suite]:
            results.append(SuiteComparison(suite, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, "not_comparable"))
            continue
        pairs = [
            (champ_cases[(c.suite, c.case_id)], c)
            for c in challenger.cases
            if c.suite == suite and (c.suite, c.case_id) in champ_cases
        ]
        b = sum(old.correct and not new.correct for old, new in pairs)
        c = sum(new.correct and not old.correct for old, new in pairs)
        p = mcnemar_exact(b, c)
        diffs = [new.score - old.score for old, new in pairs]
        low, high = bootstrap_ci(diffs)
        n = len(pairs)
        old_mean = sum(old.score for old, _ in pairs) / n if n else 0.0
        new_mean = sum(new.score for _, new in pairs) / n if n else 0.0
        if p < alpha:
            verdict = "challenger_better" if c > b else "challenger_worse"
        else:
            verdict = "no_significant_difference"
        results.append(
            SuiteComparison(
                suite=suite,
                n_cases=n,
                champion_score=round(old_mean, 6),
                challenger_score=round(new_mean, 6),
                diff=round(new_mean - old_mean, 6),
                ci_low=round(low, 6),
                ci_high=round(high, 6),
                champion_only_correct=b,
                challenger_only_correct=c,
                p_value=p,
                verdict=verdict,
            )
        )
    return results
