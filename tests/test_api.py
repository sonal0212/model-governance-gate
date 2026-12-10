from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from mgg.api import create_app
from mgg.config import Settings
from tests.helpers import prompt_bundle

NAME = "earnings-assistant"


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def _register(client: TestClient, model_id: str, prompts: str, tier: str = "high") -> dict:
    resp = client.post(
        "/models",
        json={
            "name": NAME,
            "model_id": model_id,
            "prompt_bundle": prompt_bundle(prompts),
            "dataset_version": "news-2025-03",
            "eval_set_version": "fin-golden-1.0",
            "owner": "research-ai",
            "submitted_by": "alice",
            "risk_tier": tier,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _ship(client: TestClient, ref: str) -> None:
    assert client.post(f"/models/{ref}/evaluate", json={"actor": "ci"}).status_code == 200
    gate = client.post(f"/models/{ref}/gate", json={"actor": "ci"}).json()
    assert gate["passed"], gate
    for approver in ("bob", "carol"):
        resp = client.post(f"/models/{ref}/approvals", json={"approver": approver})
        assert resp.status_code == 201
    resp = client.post(f"/models/{ref}/promote", json={"actor": "release", "reason": "CHG-1"})
    assert resp.status_code == 200
    assert resp.json()["state"] == "production"


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["policy_version"] == "2025.1"


def test_register_validation(client: TestClient) -> None:
    resp = client.post("/models", json={"name": "Bad Name!", "model_id": "x"})
    assert resp.status_code == 422


def test_full_api_flow(client: TestClient) -> None:
    v1 = _register(client, "mock-fin-base", "v1-baseline")
    assert v1["label"] == f"{NAME}@v1" and v1["state"] == "draft"
    _ship(client, f"{NAME}@v1")

    v2 = _register(client, "mock-fin-pro", "v3-fixed")
    ref = str(v2["id"])
    run = client.post(f"/models/{ref}/evaluate", json={"actor": "ci"}).json()
    assert run["metrics"]["fin_extraction"]["schema_validity"] == 1.0
    assert client.post(f"/models/{ref}/gate", json={"actor": "ci"}).json()["passed"]

    # four-eyes: submitter cannot approve -> 403
    resp = client.post(f"/models/{ref}/approvals", json={"approver": "alice"})
    assert resp.status_code == 403
    assert resp.json()["error"] == "FourEyesViolationError"

    # promote before approvals -> 409
    assert client.post(f"/models/{ref}/promote", json={"actor": "release"}).status_code == 409

    for approver in ("bob", "carol"):
        assert (
            client.post(f"/models/{ref}/approvals", json={"approver": approver}).status_code == 201
        )
    assert (
        client.post(f"/models/{ref}/promote", json={"actor": "release"}).json()["state"]
        == "production"
    )

    ab = client.get("/ab-test", params={"champion": f"{NAME}@v1", "challenger": ref}).json()
    assert {r["suite"] for r in ab} == {"fin_sentiment", "fin_extraction", "fin_qa"}
    assert all(r["verdict"] != "challenger_worse" for r in ab)

    html = client.get("/reports/compare", params={"baseline": 1, "candidate": run["id"]})
    assert html.status_code == 200 and "Eval comparison" in html.text

    resp = client.post(f"/deployments/{NAME}/rollback", json={"actor": "oncall", "reason": "INC-7"})
    assert resp.status_code == 200 and resp.json()["version"] == 1

    models = {m["version"]: m["state"] for m in client.get("/models", params={"name": NAME}).json()}
    assert models == {1: "production", 2: "rolled_back"}

    verify = client.get("/audit/verify").json()
    assert verify["ok"] and verify["entries_checked"] > 10
    assert any(e["action"] == "approval.blocked" for e in client.get("/audit").json())


def test_inference_logs_and_drift(client: TestClient) -> None:
    _register(client, "mock-fin-base", "v1-baseline")
    _ship(client, f"{NAME}@v1")
    calm = [
        {
            "ts": f"2025-05-{d:02d}T10:00:{i:02d}Z",
            "input_text": f"Firm {i} files annual report",
            "output_label": "neutral",
        }
        for d in range(1, 8)
        for i in range(20)
    ]
    stressed = [
        {
            "ts": f"2025-05-{d:02d}T10:00:{i:02d}Z",
            "input_text": f"Contagion fears: covenant breach triggers ${i}00 million margin call",
            "output_label": "negative",
        }
        for d in range(8, 15)
        for i in range(20)
    ]
    resp = client.post(f"/models/{NAME}@v1/inference-logs", json=calm + stressed)
    assert resp.json() == {"ingested": 280}
    report = client.post(f"/deployments/{NAME}/drift-check", json={"actor": "monitor"}).json()
    assert report["status"] == "alert"
    assert client.get(f"/models/{NAME}@v1").json()["needs_reevaluation"] is True


def test_error_mapping(client: TestClient) -> None:
    assert client.get("/models/999").status_code == 404
    assert client.get("/models/nope@v1").status_code == 404
    v = _register(client, "mock-fin-base", "v1-baseline")
    # gate before evaluate: illegal transition
    assert client.post(f"/models/{v['id']}/gate", json={"actor": "ci"}).status_code == 409
    # identical config twice
    resp = client.post(
        "/models",
        json={
            "name": NAME,
            "model_id": "mock-fin-base",
            "prompt_bundle": prompt_bundle("v1-baseline"),
            "dataset_version": "d",
            "eval_set_version": "e",
            "owner": "o",
            "submitted_by": "x",
            "risk_tier": "high",
        },
    )
    assert resp.status_code == 422
