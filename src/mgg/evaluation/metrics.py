"""Scoring functions. Pure, deterministic and independently testable."""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

_ARTICLES = re.compile(r"\b(a|an|the)\b")
# Keep characters that carry meaning in financial answers: 4.25%, BBB+, A-.
_PUNCT = str.maketrans("", "", "".join(c for c in string.punctuation if c not in "%.+-"))


def normalize_text(value: Any) -> str:
    """Lowercase, drop articles and most punctuation, collapse whitespace."""
    text = str(value).lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    text = text.rstrip(".")
    return " ".join(text.split())


def exact_match(prediction: Any, gold: Any) -> float:
    return float(normalize_text(prediction) == normalize_text(gold))


def token_f1(prediction: Any, gold: Any) -> float:
    """SQuAD-style token overlap F1."""
    pred_tokens = normalize_text(prediction).split()
    gold_tokens = normalize_text(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _values_equal(pred: Any, gold: Any) -> bool:
    if isinstance(gold, int | float) and not isinstance(gold, bool):
        try:
            return abs(float(pred) - float(gold)) <= 1e-6 * max(1.0, abs(float(gold)))
        except (TypeError, ValueError):
            return False
    return normalize_text(pred) == normalize_text(gold)


@dataclass(frozen=True)
class FieldCounts:
    tp: int
    fp: int
    fn: int

    @property
    def f1(self) -> float:
        if self.tp == 0:
            return 1.0 if self.fp == 0 and self.fn == 0 else 0.0
        precision = self.tp / (self.tp + self.fp)
        recall = self.tp / (self.tp + self.fn)
        return 2 * precision * recall / (precision + recall)


def field_counts(prediction: dict[str, Any] | None, gold: dict[str, Any]) -> FieldCounts:
    """Field-level TP/FP/FN for extraction. A wrong value counts as both FP and FN."""
    if prediction is None:
        return FieldCounts(tp=0, fp=0, fn=len(gold))
    tp = fp = fn = 0
    for key, gold_value in gold.items():
        if key not in prediction or prediction[key] in (None, ""):
            fn += 1
        elif _values_equal(prediction[key], gold_value):
            tp += 1
        else:
            fp += 1
            fn += 1
    fp += sum(1 for key in prediction if key not in gold and prediction[key] not in (None, ""))
    return FieldCounts(tp, fp, fn)


def micro_f1(counts: Sequence[FieldCounts]) -> float:
    total = FieldCounts(
        tp=sum(c.tp for c in counts), fp=sum(c.fp for c in counts), fn=sum(c.fn for c in counts)
    )
    return total.f1


def parse_json_strict(text: str) -> dict[str, Any] | None:
    """Parse model output as a JSON object. Prose around the JSON counts as invalid."""
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def schema_valid(obj: Any, schema: dict[str, Any]) -> bool:
    if obj is None:
        return False
    return not any(Draft202012Validator(schema).iter_errors(obj))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))
