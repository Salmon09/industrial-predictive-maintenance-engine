"""Inference service shared by the API, dashboard and agent.

The 100 test engines of C-MAPSS FD001 act as the "live fleet": each one has been
running for some cycles and has not failed yet. The service scores each engine's
latest window and explains which sensors are drifting.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch

from . import config as C
from . import data as D
from .lstm_model import RULLSTM
from .transformer_model import RULTransformer


def status_for(rul: float, anomaly: float) -> str:
    if rul <= C.CRITICAL_RUL:
        return "CRITICAL"
    if rul <= C.WARNING_RUL or anomaly >= 0.8:
        return "WARNING"
    return "HEALTHY"


class PdMService:
    def __init__(self):
        self.scaler = joblib.load(C.MODELS_DIR / "scaler.joblib")
        x = joblib.load(C.MODELS_DIR / "xgb.joblib")
        self.xgb, self.xgb_cols = x["model"], x["columns"]
        a = joblib.load(C.MODELS_DIR / "anomaly.joblib")
        self.iso, self.iso_cal = a["model"], a["calibration"]
        self.lstm = RULLSTM(len(C.FEATURE_SENSORS))
        self.lstm.load_state_dict(torch.load(C.MODELS_DIR / "lstm.pt", map_location="cpu"))
        self.lstm.eval()
        self.tfm = RULTransformer(len(C.FEATURE_SENSORS), window=C.WINDOW, **C.TRANSFORMER)
        self.tfm.load_state_dict(torch.load(C.MODELS_DIR / "transformer.pt", map_location="cpu"))
        self.tfm.eval()

        train = D.scale(D.add_train_rul(D.load_split("train")), self.scaler)
        healthy = train[train["RUL"] >= C.RUL_CAP][C.FEATURE_SENSORS]
        self.base_mean, self.base_std = healthy.mean(), healthy.std() + 1e-6

        self.fleet_raw = D.load_split("test")
        self.fleet = D.scale(self.fleet_raw, self.scaler)
        self._fleet_cache: list[dict] | None = None

    # -------------------------------------------------------------- core scoring
    def _score(self, scaled: pd.DataFrame) -> dict:
        """Score one engine's (scaled) history. Returns RUL + anomaly + drivers."""
        win = D.pad_front(scaled[C.FEATURE_SENSORS].to_numpy(np.float32), C.WINDOW)[-C.WINDOW:]
        x = torch.from_numpy(win[None])
        with torch.no_grad():
            rul_lstm = float(self.lstm(x)[0])
            rul_tfm = float(self.tfm(x)[0])
        attn = self.tfm.cycle_attention(x)[0].numpy()
        feats = D.rolling_features(scaled.assign(unit=scaled["unit"].iloc[0]))
        rul_xgb = float(self.xgb.predict(feats[self.xgb_cols].tail(1))[0])
        rul_lstm, rul_tfm, rul_xgb = (float(np.clip(v, 0, C.RUL_CAP)) for v in (rul_lstm, rul_tfm, rul_xgb))
        rul = (rul_lstm + rul_tfm + rul_xgb) / 3
        # cycles the Transformer weighted most, as "n cycles ago" (0 = latest)
        n = min(len(scaled), C.WINDOW)
        recent_attn = attn[-n:]
        focus = [{"cycles_ago": int(n - 1 - i), "weight": round(float(recent_attn[i]), 3)}
                 for i in np.argsort(-recent_attn)[:3]]

        recent = scaled[C.FEATURE_SENSORS].tail(10)
        raw = float(np.mean(-self.iso.score_samples(recent)))
        lo, hi = self.iso_cal["lo"], self.iso_cal["hi"]
        anomaly = float(np.clip((raw - lo) / (hi - lo + 1e-9), 0, 1))

        z = ((recent.mean() - self.base_mean) / self.base_std)
        drivers = [{"sensor": s, "name": C.SENSOR_NAMES[s], "z_score": round(float(z[s]), 2)}
                   for s in z.abs().sort_values(ascending=False).index[:3]]
        return {
            "rul": round(rul, 1), "rul_lstm": round(rul_lstm, 1),
            "rul_transformer": round(rul_tfm, 1), "rul_xgb": round(rul_xgb, 1),
            "transformer_focus": focus,
            "anomaly_index": round(anomaly, 3),
            "status": status_for(rul, anomaly),
            "top_drifting_sensors": drivers,
        }

    # -------------------------------------------------------------- fleet views
    def fleet_status(self) -> list[dict]:
        if self._fleet_cache is None:
            rows = []
            for u, g in self.fleet.groupby("unit"):
                r = self._score(g)
                rows.append({"engine_id": int(u), "cycles_run": int(g["cycle"].max()), **r})
            self._fleet_cache = sorted(rows, key=lambda r: r["rul"])
        return self._fleet_cache

    def fleet_summary(self) -> dict:
        fs = self.fleet_status()
        counts = {s: sum(r["status"] == s for r in fs) for s in ("CRITICAL", "WARNING", "HEALTHY")}
        return {"engines": len(fs), **counts,
                "most_at_risk": [{"engine_id": r["engine_id"], "rul": r["rul"], "status": r["status"]}
                                 for r in fs[:5]]}

    def engine(self, engine_id: int) -> dict:
        g = self.fleet[self.fleet["unit"] == engine_id]
        if g.empty:
            raise KeyError(f"Engine {engine_id} not found (valid: 1-{self.fleet['unit'].max()})")
        return {"engine_id": engine_id, "cycles_run": int(g["cycle"].max()), **self._score(g)}

    def engine_history(self, engine_id: int, step: int = 5) -> dict:
        """RUL trajectory over the engine's life + raw sensor traces (for charts)."""
        g = self.fleet[self.fleet["unit"] == engine_id]
        raw = self.fleet_raw[self.fleet_raw["unit"] == engine_id]
        if g.empty:
            raise KeyError(f"Engine {engine_id} not found")
        cycles = list(range(min(10, len(g)), len(g) + 1, step))
        if cycles[-1] != len(g):
            cycles.append(len(g))
        a = g[C.FEATURE_SENSORS].to_numpy(np.float32)
        wins = np.stack([D.pad_front(a[:c], C.WINDOW)[-C.WINDOW:] for c in cycles])
        with torch.no_grad():
            traj = np.clip(self.lstm(torch.from_numpy(wins)).numpy(), 0, C.RUL_CAP)
        return {"engine_id": engine_id,
                "rul_trajectory": [{"cycle": int(c), "rul": round(float(r), 1)} for c, r in zip(cycles, traj)],
                "sensors": {"cycle": raw["cycle"].tolist(),
                            **{s: raw[s].round(3).tolist() for s in C.FEATURE_SENSORS}}}

    def predict_readings(self, readings: list[dict]) -> dict:
        """Score an arbitrary engine from raw sensor readings (one dict per cycle)."""
        df = pd.DataFrame(readings)
        missing = [s for s in C.FEATURE_SENSORS if s not in df]
        if missing:
            raise ValueError(f"Missing sensors: {missing}")
        df["unit"] = 0
        df["cycle"] = np.arange(1, len(df) + 1)
        return self._score(D.scale(df, self.scaler))

    # -------------------------------------------------------------- work orders
    def create_work_order(self, engine_id: int, priority: str, action: str, reason: str) -> dict:
        orders = self.list_work_orders()
        wo = {"id": f"WO-{len(orders) + 1:04d}", "engine_id": int(engine_id),
              "priority": priority.upper(), "action": action, "reason": reason,
              "status": "OPEN", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        orders.append(wo)
        C.WORK_ORDERS_FILE.write_text(json.dumps(orders, indent=2))
        return wo

    def list_work_orders(self) -> list[dict]:
        if C.WORK_ORDERS_FILE.exists():
            return json.loads(C.WORK_ORDERS_FILE.read_text())
        return []


@lru_cache(maxsize=1)
def get_service() -> PdMService:
    return PdMService()
