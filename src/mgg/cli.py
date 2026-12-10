"""`mgg` command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError

from mgg.config import Settings
from mgg.context import AppContext
from mgg.errors import GovernanceError
from mgg.models import ModelVersion
from mgg.report import compare_runs_html
from mgg.schemas import RegistrationRequest

app = typer.Typer(
    help="Model governance gate: registry, eval gates, four-eyes approval, drift and audit.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

Actor = Annotated[str, typer.Option("--actor", help="Who is performing the action.")]


def _ctx(ctx: typer.Context) -> AppContext:
    if ctx.obj is None:
        ctx.obj = AppContext.from_settings(Settings.from_env())
    return ctx.obj


@app.callback()
def main(
    ctx: typer.Context,
    db: Annotated[str | None, typer.Option(help="SQLAlchemy URL (env MGG_DB_URL).")] = None,
    policy: Annotated[
        Path | None, typer.Option(help="Gate policy YAML (env MGG_POLICY_FILE).")
    ] = None,
    evals: Annotated[
        Path | None, typer.Option(help="Eval suites directory (env MGG_EVALS_DIR).")
    ] = None,
) -> None:
    env = Settings.from_env()
    settings = Settings(
        db_url=db or env.db_url,
        policy_file=policy or env.policy_file,
        evals_dir=evals or env.evals_dir,
    )
    if ctx.invoked_subcommand != "serve":
        try:
            ctx.obj = AppContext.from_settings(settings)
        except GovernanceError as exc:
            _fail(str(exc))
    else:
        ctx.obj = settings


def _fail(message: str, code: int = 2) -> None:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def _ok(message: str) -> None:
    typer.secho(message, fg=typer.colors.GREEN)


def _describe(mv: ModelVersion) -> str:
    flag = "  [needs re-evaluation]" if mv.needs_reevaluation else ""
    return (
        f"{mv.label:<28} id={mv.id:<3} state={mv.state:<17} tier={mv.risk_tier:<6} "
        f"model={mv.provider}/{mv.model_id}  prompt={mv.prompt_hash[:10]}{flag}"
    )


@app.command()
def register(
    ctx: typer.Context,
    name: Annotated[str, typer.Option(help="Logical model / use-case name.")],
    model_id: Annotated[str, typer.Option(help="Provider model id, e.g. mock-fin-pro.")],
    prompts: Annotated[Path, typer.Option(help="YAML prompt bundle: task -> template.")],
    submitter: Annotated[str, typer.Option(help="Person submitting the change.")],
    owner: Annotated[str, typer.Option(help="Accountable model owner.")],
    risk_tier: Annotated[str, typer.Option(help="low | medium | high")] = "high",
    provider: Annotated[str, typer.Option(help="mock | openai | anthropic")] = "mock",
    params: Annotated[str, typer.Option(help="Model params as JSON.")] = "{}",
    dataset_version: Annotated[str, typer.Option(help="Training/RAG data snapshot.")] = "n/a",
    eval_set_version: Annotated[
        str, typer.Option(help="Golden eval set version.")
    ] = "fin-golden-1.0",
) -> None:
    """Register a new immutable model/prompt version (state: draft)."""
    try:
        bundle = yaml.safe_load(prompts.read_text(encoding="utf-8"))
        req = RegistrationRequest(
            name=name,
            provider=provider,
            model_id=model_id,
            prompt_bundle=bundle,
            params=json.loads(params),
            dataset_version=dataset_version,
            eval_set_version=eval_set_version,
            owner=owner,
            submitted_by=submitter,
            risk_tier=risk_tier,
        )
    except (OSError, ValidationError, json.JSONDecodeError, yaml.YAMLError) as exc:
        _fail(f"invalid registration: {exc}")
    with _ctx(ctx).service() as svc:
        try:
            mv = svc.register(req)
        except GovernanceError as exc:
            _fail(str(exc))
        _ok(f"registered {mv.label} (id={mv.id}, prompt sha256 {mv.prompt_hash[:12]}...)")


@app.command("list")
def list_models(
    ctx: typer.Context, name: Annotated[str | None, typer.Option(help="Filter by name.")] = None
) -> None:
    """List registered versions and their lifecycle state."""
    with _ctx(ctx).service() as svc:
        versions = svc.list_versions(name)
        if not versions:
            typer.echo("no model versions registered")
        for mv in versions:
            typer.echo(_describe(mv))


@app.command()
def show(ctx: typer.Context, ref: str) -> None:
    """Show a version with its latest eval metrics, gate decision and approvals."""
    with _ctx(ctx).service() as svc:
        try:
            mv = svc.get(ref)
        except GovernanceError as exc:
            _fail(str(exc))
        typer.echo(_describe(mv))
        typer.echo(
            f"  owner={mv.owner} submitted_by={mv.submitted_by} "
            f"dataset={mv.dataset_version} eval_set={mv.eval_set_version}"
        )
        run = svc.latest_run(mv.id)
        if run:
            typer.echo(f"  latest eval run {run.id}:")
            for suite, values in run.metrics.items():
                shown = ", ".join(f"{k}={v:.4g}" for k, v in values.items() if k != "n_cases")
                typer.echo(f"    {suite:<15} {shown}")
        gate = svc.latest_gate(mv.id)
        if gate:
            typer.echo(f"  latest gate {gate.id}: {'PASS' if gate.passed else 'FAIL'}")
        for a in svc.approvals(mv.id):
            typer.echo(
                f"  {a.decision} by {a.approver} at {a.created_at:%Y-%m-%d %H:%M}: {a.comment}"
            )


@app.command()
def evaluate(ctx: typer.Context, ref: str, actor: Actor) -> None:
    """Run the eval suites required by the version's risk tier."""
    with _ctx(ctx).service() as svc:
        try:
            run = svc.evaluate(ref, actor)
        except GovernanceError as exc:
            _fail(str(exc))
        _ok(f"eval run {run.id} for {svc.get(ref).label}")
        for suite, values in run.metrics.items():
            shown = ", ".join(f"{k}={v:.4g}" for k, v in values.items() if k != "n_cases")
            typer.echo(f"  {suite:<15} {shown}")


@app.command()
def gate(ctx: typer.Context, ref: str, actor: Actor) -> None:
    """Apply the tier's gate policy. Exit code 1 when the gate fails (CI-friendly)."""
    with _ctx(ctx).service() as svc:
        try:
            decision = svc.gate(ref, actor)
        except GovernanceError as exc:
            _fail(str(exc))
        mv = svc.get(ref)
        for check in decision.checks:
            mark = "PASS" if check["passed"] else "FAIL"
            color = typer.colors.GREEN if check["passed"] else typer.colors.RED
            typer.secho(f"  [{mark}] {check['message']}", fg=color)
        if decision.passed:
            _ok(f"gate PASSED for {mv.label} -> {mv.state}")
        else:
            typer.secho(f"gate FAILED for {mv.label} -> {mv.state}", fg=typer.colors.RED)
            raise typer.Exit(1)


def _decide(ctx: typer.Context, ref: str, approver: str, decision: str, comment: str) -> None:
    with _ctx(ctx).service() as svc:
        try:
            svc.decide(ref, approver, decision, comment)
        except GovernanceError as exc:
            _fail(str(exc))
        mv = svc.get(ref)
        _ok(f"{decision} recorded for {mv.label} by {approver}; state={mv.state}")


@app.command()
def approve(
    ctx: typer.Context,
    ref: str,
    approver: Annotated[str, typer.Option(help="Approver (must differ from the submitter).")],
    comment: Annotated[str, typer.Option(help="Justification.")] = "",
) -> None:
    """Sign off a version that passed its gate (four-eyes rule)."""
    _decide(ctx, ref, approver, "approve", comment)


@app.command()
def reject(
    ctx: typer.Context,
    ref: str,
    approver: Annotated[str, typer.Option(help="Reviewer rejecting the change.")],
    comment: Annotated[str, typer.Option(help="Reason.")] = "",
) -> None:
    """Reject a version awaiting approval."""
    _decide(ctx, ref, approver, "reject", comment)


@app.command()
def promote(
    ctx: typer.Context,
    ref: str,
    actor: Actor,
    reason: Annotated[str, typer.Option(help="Change ticket / note.")] = "",
) -> None:
    """Promote an approved version to production (previous production -> deprecated)."""
    with _ctx(ctx).service() as svc:
        try:
            mv = svc.promote(ref, actor, reason)
        except GovernanceError as exc:
            _fail(str(exc))
        _ok(f"{mv.label} is now in production")


@app.command()
def rollback(
    ctx: typer.Context,
    name: str,
    actor: Actor,
    reason: Annotated[str, typer.Option(help="Why (required).")],
    to_version: Annotated[int | None, typer.Option(help="Version number to restore.")] = None,
) -> None:
    """Roll production back to the previously deployed version."""
    with _ctx(ctx).service() as svc:
        try:
            restored = svc.rollback(name, actor, reason, to_version)
        except GovernanceError as exc:
            _fail(str(exc))
        _ok(f"rolled back; {restored.label} is in production again")


@app.command("simulate-traffic")
def simulate_traffic(
    ctx: typer.Context,
    name: str,
    days: Annotated[int, typer.Option(help="Days of traffic.")] = 14,
    per_day: Annotated[int, typer.Option(help="Requests per day.")] = 120,
    shift_from_day: Annotated[
        int, typer.Option(help="Day the market regime shifts; 0 = never.")
    ] = 8,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 7,
) -> None:
    """Generate synthetic production traffic through the production model."""
    with _ctx(ctx).service() as svc:
        try:
            count = svc.simulate_traffic(
                name, days=days, per_day=per_day, shift_from_day=shift_from_day or None, seed=seed
            )
        except GovernanceError as exc:
            _fail(str(exc))
        _ok(f"logged {count} synthetic inference records for {name}")


@app.command("drift-check")
def drift_check(
    ctx: typer.Context,
    name: str,
    actor: Actor,
    baseline_days: Annotated[int, typer.Option(help="Baseline window length.")] = 7,
    current_days: Annotated[int, typer.Option(help="Current window length.")] = 7,
    fail_on_alert: Annotated[bool, typer.Option(help="Exit 1 on alert (for schedulers).")] = False,
) -> None:
    """Compare the latest window of production traffic with the preceding one."""
    with _ctx(ctx).service() as svc:
        try:
            report = svc.drift_check(name, actor, baseline_days, current_days)
        except GovernanceError as exc:
            _fail(str(exc))
        d = report.details
        typer.echo(
            f"drift report {report.id}: n_baseline={d['n_baseline']} n_current={d['n_current']}"
        )
        for f in d["features"]:
            typer.echo(
                f"  {f['feature']:<17} PSI={f['psi']:.3f} KS={f['ks_statistic']:.3f} "
                f"p={f['ks_pvalue']:.2g}  {f['status']}"
            )
        typer.echo(f"  labels  baseline={d['label_distribution_baseline']}")
        typer.echo(
            f"          current ={d['label_distribution_current']}  PSI={d['label_psi']:.3f}"
        )
        typer.echo(f"  out-of-vocabulary rate={d['oov_rate']:.1%}")
        color = {"alert": typer.colors.RED, "warn": typer.colors.YELLOW}.get(
            report.status, typer.colors.GREEN
        )
        typer.secho(f"status: {report.status.upper()}", fg=color, bold=True)
        for alert in d["alerts"]:
            typer.secho(f"  ALERT {alert}", fg=typer.colors.RED)
        if report.status == "alert":
            typer.secho(
                f"  {svc.get(report.model_version_id).label} flagged for re-evaluation",
                fg=typer.colors.RED,
            )
            if fail_on_alert:
                raise typer.Exit(1)


@app.command("audit-verify")
def audit_verify(ctx: typer.Context) -> None:
    """Recompute the audit hash chain. Exit code 1 if tampering is detected."""
    with _ctx(ctx).service() as svc:
        result = svc.verify_audit()
        if result.ok:
            _ok(f"audit chain OK: {result.entries_checked} entries verified")
        else:
            typer.secho(
                f"AUDIT CHAIN BROKEN at seq {result.first_bad_seq}: {result.message}",
                fg=typer.colors.RED,
            )
            raise typer.Exit(1)


@app.command("audit-log")
def audit_log(
    ctx: typer.Context, limit: Annotated[int, typer.Option(help="Show the last N entries.")] = 30
) -> None:
    """Print the most recent audit entries."""
    with _ctx(ctx).service() as svc:
        for e in svc.audit.entries()[-limit:]:
            payload = json.loads(e.payload)
            subject = payload.get("model_version") or payload.get("label") or ""
            detail = f"{payload['from']} -> {payload['to']}" if "from" in payload else ""
            reason = f'  "{e.reason}"' if e.reason else ""
            typer.echo(
                f"{e.seq:>4} {e.ts[:19]} {e.actor:<12} {e.action:<17} {subject:<24} "
                f"{detail}{reason}  #{e.hash[:8]}"
            )


@app.command()
def report(
    ctx: typer.Context,
    baseline_run: int,
    candidate_run: int,
    output: Annotated[Path, typer.Option("-o", "--output", help="HTML file to write.")] = Path(
        "eval-report.html"
    ),
) -> None:
    """Write an HTML comparison of two eval runs."""
    with _ctx(ctx).service() as svc:
        try:
            html = compare_runs_html(svc.get_run(baseline_run), svc.get_run(candidate_run))
        except GovernanceError as exc:
            _fail(str(exc))
        output.write_text(html, encoding="utf-8")
        _ok(f"wrote {output}")


@app.command()
def serve(
    ctx: typer.Context,
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Run the FastAPI service."""
    import uvicorn

    from mgg.api import create_app

    uvicorn.run(create_app(ctx.obj), host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    app()
