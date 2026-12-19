"""End-to-end tests. Run from project root:  pytest -q"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from pdm import config as C  # noqa: E402
from pdm import data as D  # noqa: E402
from pdm.metrics import nasa_score, rmse  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_work_orders(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "WORK_ORDERS_FILE", tmp_path / "wo.json")


def test_rul_labels():
    df = D.add_train_rul(D.load_split("train"))
    assert df["RUL"].max() == C.RUL_CAP and df["RUL"].min() == 0


def test_windows_shape():
    df = D.add_train_rul(D.load_split("train"))
    X, y = D.make_windows(df[df["unit"] <= 2])
    assert X.shape[1:] == (C.WINDOW, len(C.FEATURE_SENSORS)) and len(X) == len(y)


def test_transformer_shapes_and_attention():
    import torch
    from pdm.transformer_model import RULTransformer
    m = RULTransformer(len(C.FEATURE_SENSORS), window=C.WINDOW, **C.TRANSFORMER).eval()
    x = torch.randn(4, C.WINDOW, len(C.FEATURE_SENSORS))
    assert m(x).shape == (4,)
    w = m.cycle_attention(x)
    assert w.shape == (4, C.WINDOW) and torch.allclose(w.sum(1), torch.ones(4), atol=1e-5)


def test_saved_transformer_beats_baseline_and_improves_ensemble():
    import json
    m = json.loads((C.REPORTS_DIR / "metrics.json").read_text())
    assert m["transformer"]["rmse"] < m["xgboost"]["rmse"]
    assert m["ensemble"]["rmse"] <= m["ensemble_lstm_xgb"]["rmse"]
    assert m["ensemble_members"] == ["lstm", "transformer", "xgboost"]


def test_metrics():
    assert rmse([10, 20], [10, 20]) == 0
    assert nasa_score([10], [20]) > nasa_score([20], [10])  # late is penalised more


def test_api_and_agent():
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/metrics").json()["lstm"]["rmse"] < 20
    fleet = c.get("/fleet").json()
    assert len(fleet) == 100
    worst = fleet[0]["engine_id"]
    eng = c.get(f"/engines/{worst}").json()
    assert eng["status"] == "CRITICAL"
    assert abs(eng["rul"] - (eng["rul_lstm"] + eng["rul_transformer"] + eng["rul_xgb"]) / 3) < 0.2
    assert len(eng["transformer_focus"]) == 3
    assert c.get("/metrics").json()["transformer"]["rmse"] < 20
    assert c.get("/engines/999").status_code == 404
    readings = c.get(f"/engines/{worst}/history").json()["sensors"]
    rows = [{s: readings[s][i] for s in C.FEATURE_SENSORS} for i in range(len(readings["cycle"]))]
    assert c.post("/predict", json={"readings": rows}).json()["rul"] < 40
    wo = c.post("/work-orders", json={"engine_id": worst, "priority": "urgent",
                                      "action": "Inspect", "reason": "test"})
    assert wo.status_code == 201
    ans = c.post("/agent/ask", json={"question": f"check engine {worst}"}).json()
    assert ans["tool_calls"][0]["tool"] == "get_engine_health"
