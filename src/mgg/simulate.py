"""Synthetic production traffic for demos and tests.

Generates financial-news headlines in two regimes: a calm "normal" market and,
from `shift_from_day` onward, a credit-stress regime with longer, number-heavy
text, unfamiliar vocabulary and more negative news. All data is synthetic.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta

COMPANIES = (
    "Northwind Capital",
    "Helios Energy",
    "Aurora Bank",
    "Kestrel Logistics",
    "Meridian Retail",
    "Orion Telecom",
    "Cobalt Mining",
    "Vantage Insurance",
    "Sterling Foods",
    "Pinnacle Pharma",
)

NORMAL_TEMPLATES = (
    "{c} beats quarterly estimates",
    "{c} raises full-year guidance",
    "Analysts upgrade {c} on strong demand",
    "{c} shares jump after record sales",
    "{c} misses revenue estimates",
    "{c} cuts its outlook for next year",
    "{c} warns on margins",
    "{c} announces board meeting date",
    "{c} to present at investor conference",
    "{c} files annual report",
    "{c} confirms dividend payment date",
)

STRESS_TEMPLATES = (
    "{c} faces liquidity squeeze as counterparties demand ${n} million in extra collateral "
    "after a covenant breach",
    "Contagion fears hit {c} as credit default swap spreads widen {n} bps amid funding stress",
    "{c} discloses {n}% exposure to distressed commercial real-estate loans as margin calls mount",
    "Bondholders of {c} weigh restructuring after a {n} million coupon deferral and selloff",
)


@dataclass(frozen=True)
class SyntheticRequest:
    ts: datetime
    text: str


def generate_traffic(
    *,
    end: datetime,
    days: int = 14,
    per_day: int = 120,
    shift_from_day: int | None = 8,
    seed: int = 7,
) -> Iterator[SyntheticRequest]:
    """Yield `days * per_day` requests ending at `end`; day numbers start at 1."""
    rng = random.Random(seed)
    start = end - timedelta(days=days)
    for day in range(1, days + 1):
        stressed = shift_from_day is not None and day >= shift_from_day
        day_start = start + timedelta(days=day - 1)
        for _ in range(per_day):
            ts = day_start + timedelta(seconds=rng.randint(0, 86_399))
            company = rng.choice(COMPANIES)
            if stressed and rng.random() < 0.7:
                text = rng.choice(STRESS_TEMPLATES).format(c=company, n=rng.randint(15, 950))
            else:
                text = rng.choice(NORMAL_TEMPLATES).format(c=company)
            yield SyntheticRequest(ts, text)
