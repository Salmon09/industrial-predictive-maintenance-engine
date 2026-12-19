"""FastAPI backend for the Predictive Maintenance Engine.

Run:  uvicorn api.main:app --reload      (from the project root)
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdm import config as C  # noqa: E402
from pdm.service import get_service  # noqa: E402

app = FastAPI(title="Industrial Equipment Predictive Maintenance Engine",
              version="1.0.0",
              description="RUL prediction (LSTM + Transformer + XGBoost ensemble), anomaly detection and an AI maintenance agent.")


class SensorReading(BaseModel):
    s2: float; s3: float; s4: float; s7: float; s8: float; s9: float; s11: float
    s12: float; s13: float; s14: float; s15: float; s17: float; s20: float; s21: float


class PredictRequest(BaseModel):
    readings: list[SensorReading] = Field(..., min_length=1,
                                          description="One entry per operating cycle, oldest first")


class WorkOrderRequest(BaseModel):
    engine_id: int
    priority: str = Field(pattern="^(?i)(low|medium|high|urgent)$")
    action: str
    reason: str


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def model_metrics():
    m = json.loads((C.REPORTS_DIR / "metrics.json").read_text())
    return {k: m[k] for k in ("dataset", "test_engines", "xgboost", "lstm", "transformer", "ensemble", "ensemble_members")}


@app.get("/fleet")
def fleet():
    return get_service().fleet_status()


@app.get("/fleet/summary")
def fleet_summary():
    return get_service().fleet_summary()


@app.get("/engines/{engine_id}")
def engine(engine_id: int):
    try:
        return get_service().engine(engine_id)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.get("/engines/{engine_id}/history")
def engine_history(engine_id: int):
    try:
        return get_service().engine_history(engine_id)
    except KeyError as e:
        raise HTTPException(404, str(e))


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        return get_service().predict_readings([r.model_dump() for r in req.readings])
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/work-orders")
def work_orders():
    return get_service().list_work_orders()


@app.post("/work-orders", status_code=201)
def create_work_order(req: WorkOrderRequest):
    return get_service().create_work_order(req.engine_id, req.priority, req.action, req.reason)


@app.post("/agent/ask")
def ask_agent(req: AskRequest):
    from agent.agent import MaintenanceAgent
    return MaintenanceAgent().ask(req.question)
