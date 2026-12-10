"""Runtime settings, read from environment variables with local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_url: str = "sqlite:///mgg.db"
    policy_file: Path = Path("policies/gates.yaml")
    evals_dir: Path = Path("evals")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            db_url=os.environ.get("MGG_DB_URL", cls.db_url),
            policy_file=Path(os.environ.get("MGG_POLICY_FILE", str(cls.policy_file))),
            evals_dir=Path(os.environ.get("MGG_EVALS_DIR", str(cls.evals_dir))),
        )
