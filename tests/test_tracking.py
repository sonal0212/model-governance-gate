"""MLflow integration against a real local MLflow store (SQLite + file artifacts).

Creating an MLflow SQLite store runs its migrations (a few seconds), so one store is
shared by the module and every test uses its own registered-model name.
"""

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import pytest

from mgg.config import Settings
from mgg.context import AppContext
from mgg.errors import ArtifactIntegrityError
from mgg.lifecycle import State
from mgg.service import GovernanceService
from mgg.streaming import StreamMonitor
from mgg.tracking import CONFIG_FILE, MlflowTracker
from tests.helpers import register, to_production


@pytest.fixture(scope="module")
def tracker(tmp_path_factory: pytest.TempPathFactory) -> MlflowTracker:
    root = tmp_path_factory.mktemp("mlflow")
    return MlflowTracker(f"sqlite:///{(root / 'mlflow.db').as_posix()}", root / "mlruns")


@pytest.fixture
def msvc(ctx: AppContext, tracker: MlflowTracker) -> Iterator[GovernanceService]:
    ctx.tracker = tracker
    with ctx.service() as service:
        yield service


def _local_path(uri: str) -> Path:
    return Path(url2pathname(urlparse(uri).path))


def test_eval_run_is_logged_with_params_metrics_tags_and_report(
    msvc: GovernanceService, tracker: MlflowTracker
) -> None:
    mv = register(msvc, name="track-eval")
    run = msvc.evaluate(mv.id, "ci-bot")
    msvc.gate(mv.id, "ci-bot")
    assert run.mlflow_run_id and msvc.get(mv.id).mlflow_version == "1"

    logged = tracker.client.get_run(run.mlflow_run_id)
    assert logged.data.params["model_id"] == "mock-fin-base"
    assert logged.data.params["eval_set_version"] == "fin-golden-1.0"
    assert logged.data.metrics["fin_sentiment.accuracy"] == run.metrics["fin_sentiment"]["accuracy"]
    assert logged.data.tags["mgg.risk_tier"] == "high"
    assert logged.data.tags["mgg.gate"] == "passed"
    artifacts = {a.path for a in tracker.client.list_artifacts(run.mlflow_run_id)}
    assert {"eval_report.html", "gate_decision.json", "model_config"} <= artifacts


def test_registry_aliases_follow_the_lifecycle(
    msvc: GovernanceService, tracker: MlflowTracker
) -> None:
    name = "track-registry"
    v1 = to_production(msvc, register(msvc, name=name))
    v2 = register(msvc, name=name, model_id="mock-fin-pro", prompts="v3-fixed")
    msvc.evaluate(v2.id, "ci-bot")
    msvc.gate(v2.id, "ci-bot")

    aliases = tracker.client.get_registered_model(name).aliases
    assert aliases == {"production": 1, "candidate": 2}
    assert tracker.client.get_model_version(name, "2").tags["mgg.state"] == "pending_approval"

    msvc.decide(v2.id, "bob", "approve")
    msvc.decide(v2.id, "carol", "approve")
    msvc.promote(v2.id, "release-mgr", "CHG-2")
    assert tracker.client.get_registered_model(name).aliases == {"production": 2}
    assert tracker.client.get_model_version(name, "1").tags["mgg.state"] == "deprecated"

    msvc.rollback(name, "oncall", "INC-1 bad outputs")
    assert tracker.client.get_registered_model(name).aliases == {"production": 1}
    assert msvc.get(v1.id).state == State.PRODUCTION
    assert "artifact.verified" in [e.action for e in msvc.audit.entries()]


def test_manual_alias_change_is_reported_and_reverted(
    msvc: GovernanceService, tracker: MlflowTracker
) -> None:
    name = "track-sync"
    to_production(msvc, register(msvc, name=name))
    tracker.client.set_registered_model_alias(name, "candidate", "1")  # outside governance
    changes = msvc.mlflow_sync(name)
    assert changes == ["alias candidate removed (was version 1)"]
    assert msvc.mlflow_sync(name) == []


def test_tampered_registry_artifact_blocks_promotion(
    msvc: GovernanceService, tracker: MlflowTracker
) -> None:
    name = "track-tamper"
    mv = register(msvc, name=name)
    msvc.evaluate(mv.id, "ci-bot")
    msvc.gate(mv.id, "ci-bot")
    msvc.decide(mv.id, "bob", "approve")
    msvc.decide(mv.id, "carol", "approve")

    source = tracker.client.get_model_version(name, "1").source
    config_path = _local_path(source) / CONFIG_FILE
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["params"] = {"temperature": 1.5}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="does not match"):
        msvc.promote(mv.id, "release-mgr")
    assert msvc.get(mv.id).state == State.APPROVED
    assert "artifact.mismatch" in [e.action for e in msvc.audit.entries()]


def test_monitor_windows_are_logged_as_steps(
    msvc: GovernanceService, tracker: MlflowTracker
) -> None:
    name = "track-monitor"
    to_production(msvc, register(msvc, name=name))
    run_id = msvc.start_monitor_run(name, "test")
    events = msvc.generate_events(name, days=4, per_day=100, end=datetime(2025, 6, 1))
    for window in StreamMonitor(msvc.policy.drift, window_size=100).run(events):
        msvc.record_window(name, window, "monitor", run_id)
    msvc.end_monitor_run(run_id)
    history = tracker.client.get_metric_history(run_id, "latency_p95_ms")
    assert [m.step for m in history] == [0, 1, 2, 3]


def test_mlflow_outage_does_not_block_governance(msvc: GovernanceService) -> None:
    class BrokenTracker:
        def __getattr__(self, _: str) -> object:
            def fail(*_args: object) -> None:
                raise ConnectionError("tracking server unreachable")

            return fail

    msvc.tracker = BrokenTracker()  # type: ignore[assignment]
    mv = register(msvc, name="track-outage")
    run = msvc.evaluate(mv.id, "ci-bot")
    assert run.mlflow_run_id is None
    assert msvc.gate(mv.id, "ci-bot").passed


def test_settings_turn_mlflow_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MGG_MLFLOW_TRACKING_URI", raising=False)
    assert Settings.from_env().mlflow_tracking_uri == "sqlite:///mlflow.db"
    monkeypatch.setenv("MGG_MLFLOW_TRACKING_URI", "off")
    assert Settings.from_env().mlflow_tracking_uri is None
    assert Settings().mlflow_tracking_uri is None
