"""Near-real-time monitoring of a stream of inference events.

A source yields `InferenceEvent`s (one JSON object per line in a file, or per Kafka
message). `StreamMonitor` groups them into tumbling windows of `window_size` events
and, for every window, computes:

* drift against a reference window, reusing `mgg.drift.compute_drift` (PSI and KS on
  text features, label-mix PSI, out-of-vocabulary rate);
* performance: p50/p95 latency and, for events that carry a ground-truth label,
  live accuracy.

The first window is the reference: the traffic the model was serving when monitoring
started. The service persists every window (events, a drift report, audit entries)
and flags the model on an alert.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from mgg.drift import DriftResult, compute_drift
from mgg.evaluation.metrics import percentile
from mgg.gates import DriftPolicy


@dataclass(frozen=True)
class InferenceEvent:
    ts: datetime
    input_text: str
    output_label: str
    latency_ms: float = 0.0
    true_label: str | None = None  # ground truth, when it is known

    @classmethod
    def from_json(cls, raw: str | bytes) -> InferenceEvent:
        data = json.loads(raw)
        return cls(
            ts=datetime.fromisoformat(data["ts"]),
            input_text=data["input_text"],
            output_label=data["output_label"],
            latency_ms=float(data.get("latency_ms", 0.0)),
            true_label=data.get("true_label"),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "ts": self.ts.isoformat(),
                "input_text": self.input_text,
                "output_label": self.output_label,
                "latency_ms": self.latency_ms,
                "true_label": self.true_label,
            }
        )


# ------------------------------------------------------------------- sources


def jsonl_source(
    path: Path, *, follow: bool = False, poll_s: float = 0.5
) -> Iterator[InferenceEvent]:
    """Read events from a JSON-lines file. With `follow`, keep tailing it (Ctrl-C to stop)."""
    pending = ""
    with path.open(encoding="utf-8") as fh:
        while True:
            line = fh.readline()
            if not line:  # end of file for now
                if not follow:
                    return
                time.sleep(poll_s)
                continue
            pending += line
            if follow and not pending.endswith("\n"):
                continue  # a writer is mid-line; wait for the rest
            if pending.strip():
                yield InferenceEvent.from_json(pending)
            pending = ""


def kafka_source(
    topic: str,
    bootstrap_servers: str,
    *,
    group_id: str = "mgg-monitor",
    consumer: Any = None,
    idle_timeout_s: float | None = None,
) -> Iterator[InferenceEvent]:
    """Consume events from Kafka (`pip install -e ".[kafka]"`).

    `consumer` can be any object with confluent-kafka's `poll(timeout)` / `close()`
    interface; tests pass a fake. Offsets are auto-committed: at-least-once, so a
    restart can re-process a partial window.
    """
    if consumer is None:
        from confluent_kafka import Consumer  # optional extra

        consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": "earliest",
            }
        )
        consumer.subscribe([topic])
    idle_since = time.monotonic()
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                if idle_timeout_s is not None and time.monotonic() - idle_since > idle_timeout_s:
                    return
                continue
            if msg.error():
                raise RuntimeError(f"kafka error: {msg.error()}")
            idle_since = time.monotonic()
            yield InferenceEvent.from_json(msg.value())
    finally:
        consumer.close()


# ------------------------------------------------------------------- monitor


@dataclass
class WindowResult:
    index: int  # 0 is the reference window
    events: list[InferenceEvent]
    drift: DriftResult | None
    performance: dict[str, float | None]
    alerts: list[str] = field(default_factory=list)
    reference_start: datetime | None = None
    reference_end: datetime | None = None

    @property
    def status(self) -> str:
        if self.index == 0:
            return "reference"
        if self.alerts:
            return "alert"
        return self.drift.status if self.drift else "ok"

    @property
    def start(self) -> datetime:
        return self.events[0].ts

    @property
    def end(self) -> datetime:
        return self.events[-1].ts

    def details(self) -> dict[str, Any]:
        """JSON-serialisable summary, stored with the drift report."""
        drift = self.drift.to_dict() if self.drift else {}
        return {
            **drift,
            "window": self.index,
            "performance": self.performance,
            "alerts": self.alerts,
        }

    def metrics(self) -> dict[str, float]:
        """Flat numbers for a time-series view (one MLflow step per window)."""
        values = {k: v for k, v in self.performance.items() if v is not None}
        if self.drift is not None:
            values["max_feature_psi"] = max((f.psi for f in self.drift.features), default=0.0)
            values["label_psi"] = self.drift.label_psi
            values["oov_rate"] = self.drift.oov_rate
        values["alert"] = float(self.status == "alert")
        return values


def performance_metrics(events: list[InferenceEvent]) -> dict[str, float | None]:
    latencies = [e.latency_ms for e in events]
    labelled = [e for e in events if e.true_label is not None]
    accuracy = (
        sum(e.output_label == e.true_label for e in labelled) / len(labelled) if labelled else None
    )
    return {
        "n_events": float(len(events)),
        "n_labelled": float(len(labelled)),
        "accuracy": None if accuracy is None else round(accuracy, 4),
        "latency_p50_ms": round(percentile(latencies, 50), 2),
        "latency_p95_ms": round(percentile(latencies, 95), 2),
    }


class StreamMonitor:
    def __init__(
        self,
        policy: DriftPolicy,
        *,
        window_size: int = 200,
        max_latency_p95_ms: float | None = None,
    ) -> None:
        if window_size < policy.min_samples:
            raise ValueError(f"window_size must be at least min_samples ({policy.min_samples})")
        self.policy = policy
        self.window_size = window_size
        self.max_latency_p95_ms = max_latency_p95_ms
        self.reference: list[InferenceEvent] | None = None

    def run(self, events: Iterable[InferenceEvent]) -> Iterator[WindowResult]:
        """Yield one result per full window. A trailing partial window is not evaluated."""
        buffer: list[InferenceEvent] = []
        index = 0
        for event in events:
            buffer.append(event)
            if len(buffer) == self.window_size:
                yield self.evaluate_window(index, buffer)
                buffer, index = [], index + 1

    def evaluate_window(self, index: int, events: list[InferenceEvent]) -> WindowResult:
        perf = performance_metrics(events)
        if self.reference is None:
            self.reference = events
            return WindowResult(0, events, None, perf)
        drift = compute_drift(
            [e.input_text for e in self.reference],
            [e.output_label for e in self.reference],
            [e.input_text for e in events],
            [e.output_label for e in events],
            self.policy,
        )
        alerts = list(drift.alerts)
        accuracy = perf["accuracy"]
        if accuracy is not None and accuracy < self.policy.min_live_accuracy:
            alerts.append(f"live accuracy {accuracy:.1%} < {self.policy.min_live_accuracy:.0%}")
        p95 = perf["latency_p95_ms"]
        if self.max_latency_p95_ms is not None and p95 and p95 > self.max_latency_p95_ms:
            alerts.append(f"p95 latency {p95:.0f} ms > {self.max_latency_p95_ms:.0f} ms")
        return WindowResult(
            index, events, drift, perf, alerts, self.reference[0].ts, self.reference[-1].ts
        )
