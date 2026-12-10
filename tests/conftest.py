from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from mgg.config import Settings
from mgg.context import AppContext
from mgg.service import GovernanceService
from tests.helpers import ROOT


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        db_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        policy_file=ROOT / "policies" / "gates.yaml",
        evals_dir=ROOT / "evals",
    )


@pytest.fixture
def ctx(settings: Settings) -> AppContext:
    return AppContext.from_settings(settings)


@pytest.fixture
def svc(ctx: AppContext) -> Iterator[GovernanceService]:
    with ctx.service() as service:
        yield service
