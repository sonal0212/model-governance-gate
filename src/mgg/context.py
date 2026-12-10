"""Wiring: settings -> session factory, policy and suites -> service."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from sqlalchemy.orm import Session, sessionmaker

from mgg.config import Settings
from mgg.db import make_session_factory
from mgg.evaluation.suite import EvalSuite, load_suites
from mgg.gates import Policy, load_policy
from mgg.service import GovernanceService


@dataclass
class AppContext:
    settings: Settings
    session_factory: sessionmaker[Session]
    policy: Policy
    suites: list[EvalSuite]

    @classmethod
    def from_settings(cls, settings: Settings) -> AppContext:
        return cls(
            settings=settings,
            session_factory=make_session_factory(settings.db_url),
            policy=load_policy(settings.policy_file),
            suites=load_suites(settings.evals_dir),
        )

    @contextmanager
    def service(self) -> Iterator[GovernanceService]:
        session = self.session_factory()
        try:
            yield GovernanceService(session, self.policy, self.suites)
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
