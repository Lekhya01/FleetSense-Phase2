from fastapi.testclient import TestClient

from service.main import app


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["version"] == "2.0.0"
