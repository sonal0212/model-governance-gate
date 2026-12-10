"""Runtime settings, read from environment variables with local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_OFF = {"", "off", "none", "disabled"}


@dataclass(frozen=True)
class Settings:
    db_url: str = "sqlite:///mgg.db"
    policy_file: Path = Path("policies/gates.yaml")
    evals_dir: Path = Path("evals")
    # MLflow is optional at the library level (None = no tracking) so unit tests stay
    # fast; the CLI and the API turn it on by default through `from_env`.
    mlflow_tracking_uri: str | None = None
    mlflow_artifact_root: Path = Path("mlruns")

    @classmethod
    def from_env(cls) -> Settings:
        mlflow_uri = os.environ.get("MGG_MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        return cls(
            db_url=os.environ.get("MGG_DB_URL", cls.db_url),
            policy_file=Path(os.environ.get("MGG_POLICY_FILE", str(cls.policy_file))),
            evals_dir=Path(os.environ.get("MGG_EVALS_DIR", str(cls.evals_dir))),
            mlflow_tracking_uri=None if mlflow_uri.strip().lower() in _OFF else mlflow_uri,
            mlflow_artifact_root=Path(
                os.environ.get("MGG_MLFLOW_ARTIFACT_ROOT", str(cls.mlflow_artifact_root))
            ),
        )
