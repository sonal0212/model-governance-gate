"""MLflow integration: experiment tracking and Model Registry sync.

The governance database stays the source of truth for state, gates, approvals and the
audit chain. MLflow is the tracking and registry layer on top of it:

* every eval run is an MLflow run (params, metrics, the HTML report, the exact model
  config as an artifact, tags for risk tier and gate result);
* every evaluated version is an MLflow registered model version, whose source is that
  config artifact;
* lifecycle state is pushed to the registry as tags and the `production` / `candidate`
  aliases. The sync is one way and idempotent: an alias moved by hand in the MLflow UI
  is put back on the next sync (`mgg mlflow-sync` reports what it corrected);
* the streaming monitor logs one step per window to a `monitor` run.

`mlflow` is imported lazily because the import alone takes a few seconds.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mgg.lifecycle import State
from mgg.models import EvalRun, GateDecision, ModelVersion

if TYPE_CHECKING:
    from mlflow import MlflowClient

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

CONFIG_DIR = "model_config"
CONFIG_FILE = "model_config.json"
_CANDIDATE_STATES = (State.PENDING_APPROVAL, State.APPROVED)


def model_config(mv: ModelVersion) -> dict[str, Any]:
    """What the registry entry points to: everything that defines the model's behaviour."""
    return {
        "name": mv.name,
        "version": mv.version,
        "provider": mv.provider,
        "model_id": mv.model_id,
        "params": mv.params,
        "prompt_bundle": mv.prompt_bundle,
        "prompt_hash": mv.prompt_hash,
        "fingerprint": mv.fingerprint,
    }


def _flatten(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        f"{suite}.{name}": float(v) for suite, vals in metrics.items() for name, v in vals.items()
    }


class MlflowTracker:
    def __init__(self, tracking_uri: str, artifact_root: Path = Path("mlruns")) -> None:
        self.tracking_uri = tracking_uri
        self.artifact_root = artifact_root

    @functools.cached_property
    def client(self) -> MlflowClient:
        """Created on first use, so commands that never touch MLflow stay fast."""
        from mlflow import MlflowClient

        return MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)

    # ---------------------------------------------------------------- tracking

    def _experiment_id(self, name: str) -> str:
        exp = self.client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        # Local stores: keep artifacts in a predictable folder. Remote servers manage their own.
        location = None
        if not self.tracking_uri.startswith(("http://", "https://", "databricks")):
            location = (self.artifact_root / name).resolve().as_uri()
        return self.client.create_experiment(name, artifact_location=location)

    def log_evaluation(
        self, mv: ModelVersion, run: EvalRun, report_html: str
    ) -> tuple[str, str | None]:
        """Log an eval run. Returns (mlflow run id, registered model version or None)."""
        from mlflow.entities import Metric, Param, RunTag

        tags = {
            "mgg.model_version": mv.label,
            "mgg.eval_run_id": str(run.id),
            "mgg.risk_tier": mv.risk_tier,
            "mgg.triggered_by": run.triggered_by,
            "mgg.gate": "pending",
            "mlflow.user": run.triggered_by,
        }
        mlrun = self.client.create_run(
            self._experiment_id(mv.name), run_name=f"{mv.label} eval-{run.id}", tags=tags
        )
        run_id = mlrun.info.run_id
        params = {
            "model_version": mv.label,
            "provider": mv.provider,
            "model_id": mv.model_id,
            "prompt_hash": mv.prompt_hash[:16],
            "fingerprint": mv.fingerprint[:16],
            "eval_set_version": mv.eval_set_version,
            "dataset_version": mv.dataset_version,
            **{f"suite.{s['name']}": f"{s['version']}@{s['sha256'][:12]}" for s in run.suites},
        }
        now = int(time.time() * 1000)
        self.client.log_batch(
            run_id,
            metrics=[Metric(k, v, now, 0) for k, v in _flatten(run.metrics).items()],
            params=[Param(k, str(v)) for k, v in params.items()],
            tags=[
                RunTag("mlflow.note.content", f"Governance record {mv.label}, eval run {run.id}")
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp) / CONFIG_DIR
            config_dir.mkdir()
            (config_dir / CONFIG_FILE).write_text(
                json.dumps(model_config(mv), indent=2, sort_keys=True), encoding="utf-8"
            )
            (Path(tmp) / "eval_report.html").write_text(report_html, encoding="utf-8")
            self.client.log_artifacts(run_id, tmp)
        self.client.set_terminated(run_id)

        registered = mv.mlflow_version
        if registered is None:
            registered = self._register_version(
                mv, run_id, f"{mlrun.info.artifact_uri}/{CONFIG_DIR}"
            )
        return run_id, registered

    def log_gate(self, run_id: str, decision: GateDecision) -> None:
        self.client.set_tag(run_id, "mgg.gate", "passed" if decision.passed else "failed")
        self.client.set_tag(run_id, "mgg.gate_decision_id", str(decision.id))
        self.client.set_tag(run_id, "mgg.policy_sha256", decision.policy_sha256[:16])
        for check in decision.checks:
            if check["name"].startswith("ab:") and check["observed"] is not None:
                self.client.log_metric(run_id, f"ab_pvalue.{check['name'][3:]}", check["observed"])
        self.client.log_dict(
            run_id,
            {"passed": decision.passed, "checks": decision.checks},
            "gate_decision.json",
        )

    def start_monitor_run(self, mv: ModelVersion, source: str) -> str:
        run = self.client.create_run(
            self._experiment_id(mv.name),
            run_name=f"{mv.label} monitor",
            tags={"mgg.model_version": mv.label, "mgg.run_type": "monitor", "source": source},
        )
        return run.info.run_id

    def log_window(self, run_id: str, step: int, values: dict[str, float]) -> None:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        self.client.log_batch(run_id, metrics=[Metric(k, v, now, step) for k, v in values.items()])

    def end_run(self, run_id: str) -> None:
        self.client.set_terminated(run_id)

    # ---------------------------------------------------------------- registry

    def _register_version(self, mv: ModelVersion, run_id: str, source: str) -> str:
        from mlflow.exceptions import MlflowException

        with contextlib.suppress(MlflowException):  # already registered
            self.client.create_registered_model(
                mv.name,
                description="Managed by model-governance-gate. State and aliases are synced "
                "from the governance database; edits made here are overwritten.",
            )
        version = self.client.create_model_version(
            mv.name,
            source,
            run_id=run_id,
            tags={"mgg.label": mv.label, "mgg.fingerprint": mv.fingerprint},
            description=f"{mv.provider}/{mv.model_id}, prompt {mv.prompt_hash[:12]}",
        )
        return str(version.version)

    def sync_registry(self, name: str, versions: Sequence[ModelVersion]) -> list[str]:
        """Push lifecycle state to registry tags and aliases. Returns the changes made."""
        tracked = [mv for mv in versions if mv.mlflow_version is not None]
        if not tracked:
            return []
        changes: list[str] = []
        for mv in tracked:
            current = self.client.get_model_version(name, mv.mlflow_version).tags
            wanted = {
                "mgg.state": str(mv.state),
                "mgg.risk_tier": mv.risk_tier,
                "mgg.needs_reevaluation": str(mv.needs_reevaluation).lower(),
            }
            for key, value in wanted.items():
                if current.get(key) != value:
                    self.client.set_model_version_tag(name, mv.mlflow_version, key, value)
                    changes.append(f"version {mv.mlflow_version} ({mv.label}): {key}={value}")

        production = next((mv for mv in tracked if mv.state == State.PRODUCTION), None)
        candidates = [mv for mv in tracked if mv.state in _CANDIDATE_STATES]
        targets = {
            "production": production,
            "candidate": max(candidates, key=lambda mv: mv.version) if candidates else None,
        }
        aliases = self.client.get_registered_model(name).aliases  # {alias: version}
        for alias, mv in targets.items():
            have = aliases.get(alias)
            if mv is None and have is not None:
                self.client.delete_registered_model_alias(name, alias)
                changes.append(f"alias {alias} removed (was version {have})")
            elif mv is not None and str(have) != mv.mlflow_version:
                self.client.set_registered_model_alias(name, alias, mv.mlflow_version)
                changes.append(f"alias {alias} -> version {mv.mlflow_version} ({mv.label})")
        return changes

    def fetch_config(self, mv: ModelVersion) -> dict[str, Any]:
        """Download the config artifact that the registry version points to."""
        from mlflow.artifacts import download_artifacts

        version = self.client.get_model_version(mv.name, mv.mlflow_version)
        with tempfile.TemporaryDirectory() as tmp:
            local = download_artifacts(
                artifact_uri=f"{version.source}/{CONFIG_FILE}",
                dst_path=tmp,
                tracking_uri=self.tracking_uri,
            )
            return json.loads(Path(local).read_text(encoding="utf-8"))
