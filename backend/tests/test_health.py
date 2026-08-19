"""Phase 0 gate: the app boots and the toolchain runs.

Deliberately minimal. Real behavioural coverage (unified event schema, cookie
identity, multi-user discipline) arrives in Phase 1.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_reports_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_the_currently_implemented_phase():
    # Spec Section 6/10: the app must never be ambiguous about which phase is live.
    body = client.get("/health").json()
    assert body["phase"] == 1


def test_openapi_schema_is_generated():
    assert client.get("/openapi.json").status_code == 200
