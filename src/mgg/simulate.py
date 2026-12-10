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

# (template, true sentiment). The label lets the stream monitor track live accuracy,
# the way delayed ground truth (analyst corrections, outcomes) would in production.
NORMAL_TEMPLATES = (
    ("{c} beats quarterly estimates", "positive"),
    ("{c} raises full-year guidance", "positive"),
    ("Analysts upgrade {c} on strong demand", "positive"),
    ("{c} shares jump after record sales", "positive"),
    ("{c} misses revenue estimates", "negative"),
    ("{c} cuts its outlook for next year", "negative"),
    ("{c} warns on margins", "negative"),
    ("{c} announces board meeting date", "neutral"),
    ("{c} to present at investor conference", "neutral"),
    ("{c} files annual report", "neutral"),
    ("{c} confirms dividend payment date", "neutral"),
)

STRESS_TEMPLATES = (
    (
        "{c} faces liquidity squeeze as counterparties demand ${n} million in extra collateral "
        "after a covenant breach",
        "negative",
    ),
    (
        "Contagion fears hit {c} as credit default swap spreads widen {n} bps amid funding stress",
        "negative",
    ),
    (
        "{c} discloses {n}% exposure to distressed commercial real-estate loans as margin calls "
        "mount",
        "negative",
    ),
    (
        "Bondholders of {c} weigh restructuring after a {n} million coupon deferral and selloff",
        "negative",
    ),
)


@dataclass(frozen=True)
class SyntheticRequest:
    ts: datetime
    text: str
    true_label: str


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
                template, label = rng.choice(STRESS_TEMPLATES)
                text = template.format(c=company, n=rng.randint(15, 950))
            else:
                template, label = rng.choice(NORMAL_TEMPLATES)
                text = template.format(c=company)
            yield SyntheticRequest(ts, text, label)
