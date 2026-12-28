import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from production_app import api

client = TestClient(api.app)


EXAMPLE_PATH = Path(__file__).resolve().parent.parent / "examples" / "predict_request.json"
VALID_REQUEST = json.loads(EXAMPLE_PATH.read_text())


def test_health_returns_ok_when_model_is_available() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_class_and_label_for_valid_input() -> None:
    res = client.post("/predict", json=VALID_REQUEST)
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_class"] in (0, 1)
    assert body["label"] in ("malignant", "benign")


def test_predict_rejects_missing_feature() -> None:
    req = dict(VALID_REQUEST)
    del req["worst area"]
    res = client.post("/predict", json=req)
    assert res.status_code == 422


def test_predict_rejects_extra_feature() -> None:
    req = {**VALID_REQUEST, "mean radius": 17.99}
    res = client.post("/predict", json=req)
    assert res.status_code == 422


def test_predict_rejects_invalid_value() -> None:
    req = {**VALID_REQUEST, "worst area": "abc"}
    res = client.post("/predict", json=req)
    assert res.status_code == 422


def test_api_reports_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "get_pipeline_or_none", lambda: None)

    health = client.get("/health")
    predict = client.post("/predict", json=VALID_REQUEST)

    assert health.status_code == 503
    assert health.json()["model_loaded"] is False

    assert predict.status_code == 503
    assert predict.json() == {"detail": "Model is not available."}
