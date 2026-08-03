from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VALID_PAYLOAD = {
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
    "product_type": "M",
}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict_valid_payload():
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert "failure_type" in body
    assert "confidence" in body
    assert "probabilities" in body
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_wrong_type():
    bad_payload = dict(VALID_PAYLOAD)
    bad_payload["torque_nm"] = "not-a-number"
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400


def test_predict_rejects_invalid_product_type():
    bad_payload = dict(VALID_PAYLOAD)
    bad_payload["product_type"] = "Z"  # only L/M/H allowed
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400


def test_predict_rejects_missing_field():
    bad_payload = dict(VALID_PAYLOAD)
    del bad_payload["torque_nm"]
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400


def test_predict_rejects_out_of_range():
    bad_payload = dict(VALID_PAYLOAD)
    bad_payload["air_temperature_k"] = 999  # outside gt=250, lt=350
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 400
