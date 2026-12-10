import itertools
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mgg.cli import app
from mgg.config import Settings
from mgg.context import AppContext
from mgg.gates import DriftPolicy
from mgg.models import DriftReport, InferenceLog
from mgg.service import GovernanceService
from mgg.streaming import InferenceEvent, StreamMonitor, jsonl_source, kafka_source
from tests.helpers import register, to_production

END = datetime(2025, 6, 1)
NAME = "earnings-assistant"


def _events(svc: GovernanceService, shift: bool) -> list[InferenceEvent]:
    return svc.generate_events(
        NAME, days=14, per_day=120, shift_from_day=8 if shift else None, end=END
    )


def test_event_json_roundtrip() -> None:
    event = InferenceEvent(END, "Aurora Bank beats estimates", "positive", 412.5, "positive")
    assert InferenceEvent.from_json(event.to_json()) == event


def test_jsonl_source_reads_all_events(tmp_path: Path) -> None:
    events = [InferenceEvent(END + timedelta(minutes=i), f"text {i}", "neutral") for i in range(5)]
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(e.to_json() for e in events) + "\n\n", encoding="utf-8")
    assert list(jsonl_source(path)) == events


def test_jsonl_source_follow_waits_for_complete_lines(tmp_path: Path) -> None:
    path = tmp_path / "live.jsonl"
    path.write_text("", encoding="utf-8")
    events = [InferenceEvent(END + timedelta(minutes=i), f"text {i}", "neutral") for i in range(3)]

    def writer() -> None:  # appends each event in two halves, like a slow producer
        with path.open("a", encoding="utf-8") as fh:
            for e in events:
                line = e.to_json() + "\n"
                fh.write(line[:10])
                fh.flush()
                time.sleep(0.05)
                fh.write(line[10:])
                fh.flush()

    thread = threading.Thread(target=writer)
    thread.start()
    got = list(itertools.islice(jsonl_source(path, follow=True, poll_s=0.01), len(events)))
    thread.join()
    assert got == events


def test_kafka_source_with_fake_consumer() -> None:
    event = InferenceEvent(END, "Helios Energy warns on margins", "negative", 300.0)

    class Msg:
        def __init__(self, value: str) -> None:
            self._value = value.encode()

        def error(self) -> None:
            return None

        def value(self) -> bytes:
            return self._value

    class FakeConsumer:
        def __init__(self) -> None:
            self.queue = [Msg(event.to_json()), None]
            self.closed = False

        def poll(self, timeout: float) -> Msg | None:
            return self.queue.pop(0) if self.queue else None

        def close(self) -> None:
            self.closed = True

    consumer = FakeConsumer()
    got = list(kafka_source("t", "unused", consumer=consumer, idle_timeout_s=0))
    assert got == [event]
    assert consumer.closed


def test_window_size_must_cover_min_samples() -> None:
    with pytest.raises(ValueError, match="min_samples"):
        StreamMonitor(DriftPolicy(min_samples=50), window_size=20)


def test_stable_stream_does_not_alert(svc: GovernanceService) -> None:
    to_production(svc, register(svc))
    monitor = StreamMonitor(svc.policy.drift, window_size=200)
    windows = list(monitor.run(_events(svc, shift=False)))
    assert len(windows) == 14 * 120 // 200  # the trailing partial window is not evaluated
    assert windows[0].status == "reference"
    assert all(w.status != "alert" for w in windows)
    assert all(w.performance["accuracy"] >= svc.policy.drift.min_live_accuracy for w in windows)


def test_regime_shift_raises_drift_and_accuracy_alerts(svc: GovernanceService) -> None:
    to_production(svc, register(svc, model_id="mock-fin-pro", prompts="v3-fixed"))
    monitor = StreamMonitor(svc.policy.drift, window_size=200, max_latency_p95_ms=1500)
    windows = list(monitor.run(_events(svc, shift=True)))
    alerts = [w for w in windows if w.status == "alert"]
    assert alerts and alerts[0].index >= 3  # the first week is calm
    last = windows[-1]
    assert any("char_length" in a for a in last.alerts)
    assert any("live accuracy" in a for a in last.alerts)
    assert last.performance["accuracy"] < svc.policy.drift.min_live_accuracy
    assert last.metrics()["alert"] == 1.0


def test_record_window_persists_and_flags(svc: GovernanceService) -> None:
    mv = to_production(svc, register(svc))
    monitor = StreamMonitor(svc.policy.drift, window_size=200)
    reports = [svc.record_window(NAME, w, "monitor") for w in monitor.run(_events(svc, True))]
    assert reports[0] is None  # reference window: events stored, nothing to compare yet
    assert svc.session.query(InferenceLog).count() == 8 * 200
    assert svc.session.query(InferenceLog).filter(InferenceLog.true_label.is_not(None)).count()
    stored = svc.session.query(DriftReport).all()
    assert len(stored) == 7
    assert any(r.status == "alert" for r in stored)
    assert "performance" in stored[-1].details
    assert svc.get(mv.id).needs_reevaluation
    assert svc.verify_audit().ok


def test_cli_simulate_and_monitor(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MGG_DB_URL", settings.db_url)
    monkeypatch.setenv("MGG_POLICY_FILE", str(settings.policy_file))
    monkeypatch.setenv("MGG_EVALS_DIR", str(settings.evals_dir))
    monkeypatch.setenv("MGG_MLFLOW_TRACKING_URI", "off")
    with AppContext.from_settings(settings).service() as svc:
        to_production(svc, register(svc))

    runner = CliRunner()
    stream = tmp_path / "events.jsonl"
    result = runner.invoke(app, ["simulate-traffic", NAME, "--out", str(stream)])
    assert result.exit_code == 0, result.output
    assert len(stream.read_text(encoding="utf-8").splitlines()) == 14 * 120

    args = ["monitor", NAME, "--source", str(stream), "--actor", "monitor-bot"]
    result = runner.invoke(app, [*args, "--fail-on-alert"])
    assert result.exit_code == 1, result.output
    assert "reference" in result.output and "ALERT" in result.output
    assert "flagged for re-evaluation" in result.output

    result = runner.invoke(app, ["monitor", NAME, "--actor", "monitor-bot"])
    assert result.exit_code == 2  # needs a source
