import pytest
from typer.testing import CliRunner

from mgg.cli import app
from mgg.config import Settings
from tests.helpers import PROMPTS

runner = CliRunner()


@pytest.fixture
def cli_env(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MGG_DB_URL", settings.db_url)
    monkeypatch.setenv("MGG_POLICY_FILE", str(settings.policy_file))
    monkeypatch.setenv("MGG_EVALS_DIR", str(settings.evals_dir))
    monkeypatch.setenv("MGG_MLFLOW_TRACKING_URI", "off")  # MLflow has its own tests


def run(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def _register(model_id: str, prompts: str) -> None:
    code, out = run(
        "register",
        "--name",
        "ea",
        "--model-id",
        model_id,
        "--prompts",
        str(PROMPTS / f"{prompts}.yaml"),
        "--submitter",
        "alice",
        "--owner",
        "team",
        "--risk-tier",
        "medium",
    )
    assert code == 0, out


def test_cli_walkthrough(cli_env: None) -> None:
    _register("mock-fin-pro", "v2-refactor")
    assert run("evaluate", "ea@v1", "--actor", "ci")[0] == 0
    code, out = run("gate", "ea@v1", "--actor", "ci")
    assert code == 1 and "gate FAILED" in out and "schema validity" in out

    _register("mock-fin-pro", "v3-fixed")
    run("evaluate", "ea@v2", "--actor", "ci")
    code, out = run("gate", "ea@v2", "--actor", "ci")
    assert code == 0 and "gate PASSED" in out

    code, out = run("approve", "ea@v2", "--approver", "alice")
    assert code == 2 and "four-eyes" in out
    assert run("approve", "ea@v2", "--approver", "bob")[0] == 0
    code, out = run("promote", "ea@v2", "--actor", "release")
    assert code == 0 and "production" in out

    code, out = run("list")
    assert "ea@v1" in out and "rejected" in out and "production" in out
    code, out = run("audit-verify")
    assert code == 0 and "audit chain OK" in out


def test_cli_unknown_model(cli_env: None) -> None:
    code, out = run("show", "ea@v9")
    assert code == 2 and "not found" in out
