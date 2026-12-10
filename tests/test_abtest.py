import pytest

from mgg.abtest import bootstrap_ci, mcnemar_exact
from mgg.lifecycle import State
from mgg.service import GovernanceService
from tests.helpers import register, to_production


def test_mcnemar_exact_known_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    # 11 discordant pairs all one way: 2 * 0.5**11
    assert mcnemar_exact(11, 0) == pytest.approx(2 / 2048)
    assert mcnemar_exact(0, 11) == mcnemar_exact(11, 0)
    # b=1, c=6: 2 * (C(7,0) + C(7,1)) / 2**7 = 0.125
    assert mcnemar_exact(1, 6) == pytest.approx(0.125)


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean() -> None:
    diffs = [0.0] * 15 + [1.0] * 5
    low, high = bootstrap_ci(diffs)
    assert (low, high) == bootstrap_ci(diffs)
    assert low < 0.25 < high
    assert bootstrap_ci([0.0] * 10) == (0.0, 0.0)


def test_significantly_worse_challenger_fails_the_gate(svc: GovernanceService) -> None:
    champion = to_production(svc, register(svc))
    challenger = register(svc, model_id="mock-fin-pro", prompts="v2-refactor")
    svc.evaluate(challenger.id, "ci-bot")

    results = {r.suite: r for r in svc.ab_test(champion.id, challenger.id)}
    extraction = results["fin_extraction"]
    assert extraction.verdict == "challenger_worse"
    assert extraction.champion_only_correct > 0 and extraction.challenger_only_correct == 0
    assert extraction.p_value < 0.01
    assert extraction.ci_high < 0

    decision = svc.gate(challenger.id, "ci-bot")
    failed = {c["name"] for c in decision.checks if not c["passed"]}
    assert "ab:fin_extraction" in failed
    assert "ab:fin_qa" not in failed


def test_small_improvement_is_reported_as_not_significant(svc: GovernanceService) -> None:
    to_production(svc, register(svc))
    challenger = register(svc, model_id="mock-fin-pro", prompts="v3-fixed")
    svc.evaluate(challenger.id, "ci-bot")
    decision = svc.gate(challenger.id, "ci-bot")
    assert decision.passed
    ab = {c["name"]: c for c in decision.checks if c["name"].startswith("ab:")}
    assert set(ab) == {"ab:fin_sentiment", "ab:fin_extraction", "ab:fin_qa"}
    # 0.90 -> 1.00 on 20 cases is two discordant pairs: not evidence of a real gain.
    assert "no_significant_difference" in ab["ab:fin_sentiment"]["message"]
    assert svc.get(challenger.id).state == State.PENDING_APPROVAL


def test_no_ab_checks_without_a_production_baseline(svc: GovernanceService) -> None:
    mv = register(svc)
    svc.evaluate(mv.id, "ci-bot")
    decision = svc.gate(mv.id, "ci-bot")
    assert not any(c["name"].startswith("ab:") for c in decision.checks)
