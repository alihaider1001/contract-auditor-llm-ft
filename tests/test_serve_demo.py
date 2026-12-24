import json

from fastapi.testclient import TestClient

from serve_demo import InferenceError, create_app


VALID_AUDIT = {
    "jurisdiction": None,
    "overall_risk": "low",
    "clauses": [],
    "missing_protections": [],
    "requires_legal_counsel": False,
}


def test_audit_endpoint_validates_response_and_reports_latency():
    app = create_app(lambda _text: json.dumps(VALID_AUDIT))
    client = TestClient(app)

    health = client.get("/health")
    response = client.post("/audit", json={"contract_text": "Sample contract text."})

    assert health.json() == {"status": "ok", "backend": "configured"}
    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert response.json()["audit"] == VALID_AUDIT
    assert response.json()["error"] is None
    assert response.json()["latency_ms"] >= 0


def test_audit_endpoint_reports_invalid_teacher_output():
    client = TestClient(create_app(lambda _text: "Here is an audit: {}"))

    response = client.post("/audit", json={"contract_text": "Sample contract text."})

    assert response.status_code == 200
    assert response.json()["valid"] is False
    assert response.json()["audit"] is None
    assert response.json()["error"]


def test_audit_endpoint_enforces_per_client_rate_limit():
    client = TestClient(create_app(lambda _text: json.dumps(VALID_AUDIT), rate_limit=1))
    payload = {"contract_text": "Sample contract text."}

    assert client.post("/audit", json=payload).status_code == 200
    limited = client.post("/audit", json=payload)

    assert limited.status_code == 429
    assert limited.json()["valid"] is False
    assert limited.json()["error"] == "Rate limit exceeded."


def test_audit_endpoint_returns_error_envelope_for_backend_failure():
    def failed_backend(_text):
        raise InferenceError("Teacher endpoint unavailable.")

    client = TestClient(create_app(failed_backend))

    response = client.post("/audit", json={"contract_text": "Sample contract text."})

    assert response.status_code == 502
    assert response.json()["valid"] is False
    assert response.json()["audit"] is None
    assert response.json()["error"] == "Teacher endpoint unavailable."
    assert response.json()["latency_ms"] >= 0
