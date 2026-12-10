"""Run eval suites against a model adapter and aggregate metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from string import Template
from typing import Any

from mgg.errors import ConfigError
from mgg.evaluation import metrics as m
from mgg.evaluation.adapters import CompletionRequest, ModelAdapter
from mgg.evaluation.suite import EvalCase, EvalSuite, Task


@dataclass(frozen=True)
class CaseOutcome:
    suite: str
    case_id: str
    task: str
    expected: Any
    output: str
    score: float
    correct: bool
    schema_valid: bool | None
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True)
class EvalOutcome:
    metrics: dict[str, dict[str, float]]
    cases: list[CaseOutcome]


def render_prompt(template: str, suite: EvalSuite, case: EvalCase) -> str:
    values = {**case.inputs, "labels": ", ".join(suite.labels)}
    try:
        return Template(template).substitute(values)
    except KeyError as exc:
        raise ConfigError(f"prompt for task '{suite.task}' uses unknown placeholder {exc}") from exc


def _score_case(suite: EvalSuite, case: EvalCase, output: str) -> tuple[float, bool, bool | None]:
    """Return (score, correct, schema_valid) for one case."""
    if suite.task is Task.CLASSIFICATION:
        correct = m.exact_match(output, case.expected) == 1.0
        return float(correct), correct, None
    if suite.task is Task.EXTRACTION:
        parsed = m.parse_json_strict(output)
        valid = m.schema_valid(parsed, suite.output_schema or {})
        counts = m.field_counts(parsed, case.expected)
        return counts.f1, valid and counts.fp == 0 and counts.fn == 0, valid
    f1 = m.token_f1(output, case.expected)
    return f1, m.exact_match(output, case.expected) == 1.0, None


def run_suite(suite: EvalSuite, adapter: ModelAdapter, prompt_template: str) -> list[CaseOutcome]:
    outcomes: list[CaseOutcome] = []
    for case in suite.cases:
        prompt = render_prompt(prompt_template, suite, case)
        completion = adapter.complete(
            CompletionRequest(
                prompt=prompt, task=suite.task, fields=case.inputs, labels=suite.labels
            )
        )
        score, correct, valid = _score_case(suite, case, completion.text)
        outcomes.append(
            CaseOutcome(
                suite=suite.name,
                case_id=case.id,
                task=suite.task,
                expected=case.expected,
                output=completion.text,
                score=round(score, 6),
                correct=correct,
                schema_valid=valid,
                latency_ms=completion.latency_ms,
                cost_usd=completion.cost_usd,
            )
        )
    return outcomes


def suite_metrics(suite: EvalSuite, cases: Sequence[CaseOutcome]) -> dict[str, float]:
    n = len(cases)
    result: dict[str, float] = {"n_cases": float(n)}
    if suite.task is Task.CLASSIFICATION:
        result["accuracy"] = sum(c.correct for c in cases) / n
    elif suite.task is Task.EXTRACTION:
        counts = [
            m.field_counts(m.parse_json_strict(c.output), case.expected)
            for c, case in zip(cases, suite.cases, strict=True)
        ]
        result["field_f1"] = m.micro_f1(counts)
        result["exact_match"] = sum(c.correct for c in cases) / n
        result["schema_validity"] = sum(bool(c.schema_valid) for c in cases) / n
    else:
        result["exact_match"] = sum(c.correct for c in cases) / n
        result["token_f1"] = sum(c.score for c in cases) / n
    latencies = [c.latency_ms for c in cases]
    result["latency_p50_ms"] = m.percentile(latencies, 50)
    result["latency_p95_ms"] = m.percentile(latencies, 95)
    result["cost_usd"] = sum(c.cost_usd for c in cases)
    return {k: round(v, 6) for k, v in result.items()}


def run_evaluation(
    suites: Sequence[EvalSuite], adapter: ModelAdapter, prompt_bundle: Mapping[str, str]
) -> EvalOutcome:
    all_cases: list[CaseOutcome] = []
    metrics: dict[str, dict[str, float]] = {}
    for suite in suites:
        template = prompt_bundle.get(suite.task)
        if template is None:
            raise ConfigError(f"prompt bundle has no template for task '{suite.task}'")
        cases = run_suite(suite, adapter, template)
        metrics[suite.name] = suite_metrics(suite, cases)
        all_cases.extend(cases)

    latencies = [c.latency_ms for c in all_cases]
    schema_cases = [c for c in all_cases if c.schema_valid is not None]
    overall = {
        "n_cases": float(len(all_cases)),
        "latency_p50_ms": m.percentile(latencies, 50),
        "latency_p95_ms": m.percentile(latencies, 95),
        "cost_usd": sum(c.cost_usd for c in all_cases),
        "schema_validity": (
            sum(bool(c.schema_valid) for c in schema_cases) / len(schema_cases)
            if schema_cases
            else 1.0
        ),
    }
    metrics["overall"] = {k: round(v, 6) for k, v in overall.items()}
    return EvalOutcome(metrics=metrics, cases=all_cases)
