"""Load and validate YAML evaluation suites."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from mgg.errors import ConfigError


class Task(StrEnum):
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    QA = "qa"


REQUIRED_INPUTS: dict[Task, tuple[str, ...]] = {
    Task.CLASSIFICATION: ("text",),
    Task.EXTRACTION: ("text",),
    Task.QA: ("context", "question"),
}


@dataclass(frozen=True)
class EvalCase:
    id: str
    inputs: dict[str, str]
    expected: Any


@dataclass(frozen=True)
class EvalSuite:
    name: str
    version: str
    task: Task
    description: str
    cases: tuple[EvalCase, ...]
    sha256: str
    labels: tuple[str, ...] = ()
    output_schema: dict[str, Any] | None = None

    @property
    def ref(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version, "sha256": self.sha256}


def load_suite(path: Path) -> EvalSuite:
    raw_bytes = path.read_bytes()
    data = yaml.safe_load(raw_bytes)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: suite must be a mapping")
    try:
        task = Task(data["task"])
        name = str(data["name"])
        version = str(data["version"])
        raw_cases = data["cases"]
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"{path}: missing or invalid field {exc}") from exc

    cases: list[EvalCase] = []
    seen: set[str] = set()
    for item in raw_cases:
        case_id = str(item["id"])
        if case_id in seen:
            raise ConfigError(f"{path}: duplicate case id {case_id}")
        seen.add(case_id)
        inputs = {k: str(v).strip() for k, v in item["input"].items()}
        missing = [k for k in REQUIRED_INPUTS[task] if k not in inputs]
        if missing:
            raise ConfigError(f"{path}: case {case_id} missing inputs {missing}")
        cases.append(EvalCase(id=case_id, inputs=inputs, expected=item["expected"]))

    labels = tuple(data.get("labels", ()))
    if task is Task.CLASSIFICATION and not labels:
        raise ConfigError(f"{path}: classification suites must declare labels")
    schema = data.get("output_schema")
    if task is Task.EXTRACTION and not schema:
        raise ConfigError(f"{path}: extraction suites must declare output_schema")

    return EvalSuite(
        name=name,
        version=version,
        task=task,
        description=str(data.get("description", "")),
        cases=tuple(cases),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        labels=labels,
        output_schema=schema,
    )


def load_suites(directory: Path) -> list[EvalSuite]:
    paths = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
    if not paths:
        raise ConfigError(f"no eval suites found in {directory}")
    suites = [load_suite(p) for p in paths]
    names = [s.name for s in suites]
    if len(names) != len(set(names)):
        raise ConfigError(f"duplicate suite names in {directory}")
    return suites
