from datetime import datetime

import numpy as np
import pytest

from mgg.drift import categorical_psi, compute_drift, ks_2samp, oov_rate, psi, text_features
from mgg.gates import DriftPolicy
from mgg.simulate import generate_traffic

RNG = np.random.default_rng(42)
POLICY = DriftPolicy()


def test_psi_near_zero_for_same_distribution() -> None:
    a = RNG.normal(0, 1, 5000)
    b = RNG.normal(0, 1, 5000)
    assert psi(a, b) < 0.02


def test_psi_large_for_shifted_distribution() -> None:
    a = RNG.normal(0, 1, 5000)
    b = RNG.normal(1.0, 1, 5000)
    assert psi(a, b) > 0.25


def test_psi_detects_shift_away_from_constant_baseline() -> None:
    # Degenerate baselines (e.g. digit ratio always 0) must not hide a shift.
    assert psi([0.0] * 500, [0.0] * 250 + [0.2] * 250) > 0.25


def test_psi_known_value() -> None:
    # Two bins; 50/50 -> 80/20 gives 0.3*ln(1.6) + (-0.3)*ln(0.4) = 0.4159
    base = [0.0] * 50 + [1.0] * 50
    cur = [0.0] * 80 + [1.0] * 20
    expected = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert psi(base, cur, bins=2) == pytest.approx(expected, rel=1e-6)


def test_categorical_psi() -> None:
    same = {"positive": 40, "negative": 30, "neutral": 30}
    assert categorical_psi(same, same) == pytest.approx(0.0)
    shifted = {"positive": 10, "negative": 70, "neutral": 20}
    assert categorical_psi(same, shifted) > 0.2


def test_ks_identical_samples() -> None:
    a = RNG.normal(0, 1, 400)
    d, p = ks_2samp(a, a)
    assert d == 0.0 and p == 1.0


def test_ks_disjoint_samples() -> None:
    d, p = ks_2samp([1, 2, 3, 4, 5] * 20, [6, 7, 8, 9, 10] * 20)
    assert d == 1.0
    assert p < 1e-10


def test_ks_detects_mean_shift_but_not_noise() -> None:
    a = RNG.normal(0, 1, 1000)
    _, p_same = ks_2samp(a, RNG.normal(0, 1, 1000))
    _, p_shift = ks_2samp(a, RNG.normal(0.5, 1, 1000))
    assert p_same > 0.01
    assert p_shift < 1e-6


def test_text_features() -> None:
    f = text_features("ABC beats Q2 by 12%")
    assert f["char_length"] == 19
    assert f["token_count"] == 6
    assert f["digit_ratio"] == pytest.approx(3 / 19)


def test_oov_rate() -> None:
    assert oov_rate(["alpha beta"], ["alpha beta"]) == 0.0
    assert oov_rate(["alpha beta"], ["alpha gamma"]) == 0.5


def _traffic(shift: bool) -> tuple[list[str], list[str]]:
    reqs = list(
        generate_traffic(
            end=datetime(2025, 6, 1), days=14, per_day=60, shift_from_day=8 if shift else None
        )
    )
    first, second = reqs[: len(reqs) // 2], reqs[len(reqs) // 2 :]
    return [r.text for r in first], [r.text for r in second]


def test_stable_traffic_is_not_an_alert() -> None:
    base, cur = _traffic(shift=False)
    labels = ["neutral"] * len(base)
    result = compute_drift(base, labels, cur, labels, POLICY)
    assert result.status in {"ok", "warn"}
    assert result.alerts == []


def test_regime_shift_raises_alert() -> None:
    base, cur = _traffic(shift=True)
    result = compute_drift(base, ["neutral"] * len(base), cur, ["negative"] * len(cur), POLICY)
    assert result.status == "alert"
    assert any("label distribution" in a for a in result.alerts)
    assert any("char_length" in a for a in result.alerts)
    assert result.oov_rate >= POLICY.oov_alert


def test_insufficient_data() -> None:
    result = compute_drift(["a"] * 10, ["x"] * 10, ["a"] * 10, ["x"] * 10, POLICY)
    assert result.status == "insufficient_data"
