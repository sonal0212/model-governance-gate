"""FastAPI service. Identity is passed in the request body here; in a real deployment
it would come from the authenticated principal (OIDC/SSO), never from the client."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from mgg import __version__
from mgg.config import Settings
from mgg.context import AppContext
from mgg.errors import (
    ArtifactIntegrityError,
    ConfigError,
    FourEyesViolationError,
    GateNotPassedError,
    GovernanceError,
    IllegalTransitionError,
    NotFoundError,
)
from mgg.report import compare_runs_html
from mgg.schemas import (
    ActorRequest,
    ApprovalOut,
    ApprovalRequest,
    AuditEntryOut,
    DriftCheckRequest,
    DriftReportOut,
    EvalRunOut,
    GateDecisionOut,
    InferenceRecord,
    ModelVersionOut,
    RegistrationRequest,
    RollbackRequest,
)
from mgg.service import GovernanceService

_STATUS = {
    NotFoundError: 404,
    ConfigError: 422,
    IllegalTransitionError: 409,
    GateNotPassedError: 409,
    FourEyesViolationError: 403,
    ArtifactIntegrityError: 409,
}


def _service(request: Request) -> Iterator[GovernanceService]:
    with request.app.state.ctx.service() as svc:
        yield svc


# Module level so FastAPI can resolve it from the (postponed) annotations below.
Svc = Annotated[GovernanceService, Depends(_service)]


def create_app(settings: Settings | None = None) -> FastAPI:
    ctx = AppContext.from_settings(settings or Settings.from_env())
    app = FastAPI(
        title="model-governance-gate",
        version=__version__,
        description="Model registry with evaluation gates, A/B comparison, four-eyes "
        "approval, drift monitoring, MLflow tracking and a hash-chained audit trail.",
    )
    app.state.ctx = ctx

    @app.exception_handler(GovernanceError)
    async def _governance_error(_: Request, exc: GovernanceError) -> JSONResponse:
        status = next((code for cls, code in _STATUS.items() if isinstance(exc, cls)), 400)
        return JSONResponse(
            status_code=status, content={"error": type(exc).__name__, "detail": str(exc)}
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "policy_version": ctx.policy.version}

    @app.post("/models", response_model=ModelVersionOut, status_code=201)
    def register(req: RegistrationRequest, svc: Svc) -> object:
        return svc.register(req)

    @app.get("/models", response_model=list[ModelVersionOut])
    def list_models(svc: Svc, name: str | None = None) -> object:
        return svc.list_versions(name)

    @app.get("/models/{ref}", response_model=ModelVersionOut)
    def get_model(ref: str, svc: Svc) -> object:
        return svc.get(ref)

    @app.post("/models/{ref}/evaluate", response_model=EvalRunOut)
    def evaluate(ref: str, body: ActorRequest, svc: Svc) -> object:
        return svc.evaluate(ref, body.actor)

    @app.post("/models/{ref}/gate", response_model=GateDecisionOut)
    def gate(ref: str, body: ActorRequest, svc: Svc) -> object:
        return svc.gate(ref, body.actor)

    @app.post("/models/{ref}/approvals", response_model=ApprovalOut, status_code=201)
    def approve(ref: str, body: ApprovalRequest, svc: Svc) -> object:
        return svc.decide(ref, body.approver, body.decision, body.comment)

    @app.post("/models/{ref}/promote", response_model=ModelVersionOut)
    def promote(ref: str, body: ActorRequest, svc: Svc) -> object:
        return svc.promote(ref, body.actor, body.reason)

    @app.post("/models/{ref}/inference-logs")
    def log_inference(ref: str, records: list[InferenceRecord], svc: Svc) -> dict[str, int]:
        return {"ingested": svc.log_inference(ref, records)}

    @app.post("/deployments/{name}/rollback", response_model=ModelVersionOut)
    def rollback(name: str, body: RollbackRequest, svc: Svc) -> object:
        return svc.rollback(name, body.actor, body.reason, body.to_version)

    @app.post("/deployments/{name}/drift-check", response_model=DriftReportOut)
    def drift_check(name: str, body: DriftCheckRequest, svc: Svc) -> object:
        return svc.drift_check(name, body.actor, body.baseline_days, body.current_days)

    @app.get("/ab-test")
    def ab_test(champion: str, challenger: str, svc: Svc) -> list[dict[str, object]]:
        return [c.to_dict() for c in svc.ab_test(champion, challenger)]

    @app.get("/eval-runs/{run_id}", response_model=EvalRunOut)
    def get_run(run_id: int, svc: Svc) -> object:
        return svc.get_run(run_id)

    @app.get("/reports/compare", response_class=HTMLResponse)
    def compare(baseline: int, candidate: int, svc: Svc) -> str:
        return compare_runs_html(svc.get_run(baseline), svc.get_run(candidate))

    @app.get("/audit", response_model=list[AuditEntryOut])
    def audit_log(svc: Svc, entity_type: str | None = None, entity_id: str | None = None) -> object:
        return svc.audit.entries(entity_type, entity_id)

    @app.get("/audit/verify")
    def audit_verify(svc: Svc) -> dict[str, object]:
        result = svc.verify_audit()
        return {
            "ok": result.ok,
            "entries_checked": result.entries_checked,
            "first_bad_seq": result.first_bad_seq,
            "message": result.message,
        }

    return app
