"""Train all models: XGBoost baseline, LSTM and Transformer RUL regressors, anomaly detector.

Usage (from the src/ folder, or with src on PYTHONPATH):
    python -m pdm.train                       # train everything
    python -m pdm.train --only transformer    # train only the Transformer; reuse saved LSTM/XGBoost
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from . import config as C
from . import data as D
from .lstm_model import RULLSTM
from .transformer_model import RULTransformer
from .metrics import report


def set_seed(seed: int = C.SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_units(train, val_frac=0.2):
    units = train["unit"].unique()
    rng = np.random.default_rng(C.SEED)
    val = rng.choice(units, int(len(units) * val_frac), replace=False)
    return train[~train["unit"].isin(val)], train[train["unit"].isin(val)]


# ------------------------------------------------------------------ XGBoost
def train_xgb(tr, va, te_feats, y_test):
    ftr, fva = D.rolling_features(tr), D.rolling_features(va)
    cols = D.feature_columns(ftr)
    model = XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.7,
                         early_stopping_rounds=50, random_state=C.SEED, n_jobs=2)
    model.fit(ftr[cols], ftr["RUL"], eval_set=[(fva[cols], fva["RUL"])], verbose=False)
    last = te_feats.groupby("unit").tail(1)
    pred = np.clip(model.predict(last[cols]), 0, C.RUL_CAP)
    imp = sorted(zip(cols, model.feature_importances_.tolist()), key=lambda t: -t[1])[:15]
    return model, cols, pred, report(y_test, pred), imp


# ------------------------------------------------------------------ sequence models
def train_seq(model, tr, va, te, y_test, opt, name, epochs=80, patience=10):
    """Shared loop for the LSTM and the Transformer: MSE loss, LR on plateau, early stopping."""
    Xtr, ytr = D.make_windows(tr)
    Xva, yva = D.make_windows(va)
    _, Xte = D.last_windows(te)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    loss_fn = torch.nn.MSELoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=256, shuffle=True)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, bad, history = 1e9, None, 0, []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            v = float(torch.sqrt(loss_fn(model(Xva_t), yva_t)))
        tr_rmse = (tot / len(Xtr)) ** 0.5
        history.append({"epoch": ep + 1, "train_rmse": round(tr_rmse, 3), "val_rmse": round(v, 3)})
        sched.step(v)
        print(f"  [{name}] epoch {ep+1:02d}  train_rmse={tr_rmse:6.2f}  val_rmse={v:6.2f}")
        if v < best - 0.01:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = np.clip(model(torch.from_numpy(Xte)).numpy(), 0, C.RUL_CAP)
    return model, pred, report(y_test, pred), history, round(best, 3)


def train_lstm(tr, va, te, y_test):
    model = RULLSTM(len(C.FEATURE_SENSORS))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    return train_seq(model, tr, va, te, y_test, opt, "lstm", epochs=60)


def train_transformer(tr, va, te, y_test):
    model = RULTransformer(len(C.FEATURE_SENSORS), window=C.WINDOW, **C.TRANSFORMER)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    return train_seq(model, tr, va, te, y_test, opt, "transformer", epochs=80)


# ------------------------------------------------------------------ anomaly
def train_anomaly(train_scaled):
    """Isolation Forest fitted only on 'healthy' cycles (RUL at cap)."""
    healthy = train_scaled[train_scaled["RUL"] >= C.RUL_CAP][C.FEATURE_SENSORS]
    iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=C.SEED)
    iso.fit(healthy)
    s = -iso.score_samples(train_scaled[C.FEATURE_SENSORS])
    # calibrate a 0..1 anomaly index using healthy vs near-failure score ranges
    lo = float(np.percentile(-iso.score_samples(healthy), 50))
    hi = float(np.percentile(s[train_scaled["RUL"] <= 10], 50))
    return iso, {"lo": lo, "hi": hi}


def main(only: str | None = None):
    set_seed()
    torch.set_num_threads(2)
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    train = D.add_train_rul(D.load_split("train"))
    test_raw = D.load_split("test")
    y_test = np.minimum(D.load_test_rul(), C.RUL_CAP)
    test = D.add_test_rul(test_raw, D.load_test_rul())

    old = json.loads((C.REPORTS_DIR / "metrics.json").read_text()) if only else {}
    scaler = joblib.load(C.MODELS_DIR / "scaler.joblib") if only else D.fit_scaler(train)
    train_s, test_s = D.scale(train, scaler), D.scale(test, scaler)
    tr, va = split_units(train_s)

    if only:   # reuse the saved LSTM / XGBoost predictions
        prev = np.loadtxt(C.REPORTS_DIR / "test_predictions.csv", delimiter=",", skiprows=1)
        xgb_pred, lstm_pred = prev[:, 2], prev[:, 3]
        xgb_m, lstm_m, imp, hist = old["xgboost"], old["lstm"], old["xgb_top_features"], old["lstm_history"]
    else:
        print("[1/4] XGBoost baseline")
        xgb, cols, xgb_pred, xgb_m, imp = train_xgb(tr, va, D.rolling_features(test_s), y_test)
        print("   ", xgb_m)
        print("[2/4] LSTM")
        lstm, lstm_pred, lstm_m, hist, _ = train_lstm(tr, va, test_s, y_test)
        print("   ", lstm_m)

    print("[3/4] Transformer")
    tfm, tfm_pred, tfm_m, tfm_hist, tfm_val = train_transformer(tr, va, test_s, y_test)
    print("   ", tfm_m)

    ens_pred = (xgb_pred + lstm_pred + tfm_pred) / 3
    ens_m = report(y_test, ens_pred)
    print("    ensemble (LSTM + Transformer + XGBoost)", ens_m)

    torch.save(tfm.state_dict(), C.MODELS_DIR / "transformer.pt")
    if not only:
        print("[4/4] Isolation Forest anomaly detector")
        iso, iso_cal = train_anomaly(train_s)
        joblib.dump(scaler, C.MODELS_DIR / "scaler.joblib")
        joblib.dump({"model": xgb, "columns": cols}, C.MODELS_DIR / "xgb.joblib")
        joblib.dump({"model": iso, "calibration": iso_cal}, C.MODELS_DIR / "anomaly.joblib")
        torch.save(lstm.state_dict(), C.MODELS_DIR / "lstm.pt")

    metrics = {
        "dataset": C.DATASET, "test_engines": int(len(y_test)), "rul_cap": C.RUL_CAP,
        "xgboost": xgb_m, "lstm": lstm_m, "transformer": tfm_m, "ensemble": ens_m,
        "ensemble_members": ["lstm", "transformer", "xgboost"],
        "ensemble_lstm_xgb": report(y_test, (xgb_pred + lstm_pred) / 2),
        "transformer_config": {**C.TRANSFORMER, "window": C.WINDOW, "val_rmse": tfm_val,
                               "parameters": sum(p.numel() for p in tfm.parameters())},
        "xgb_top_features": [[n, round(v, 4)] for n, v in imp],
        "lstm_history": hist, "transformer_history": tfm_hist,
        "train_seconds": round(time.time() - t0, 1),
    }
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savetxt(C.REPORTS_DIR / "test_predictions.csv",
               np.c_[np.arange(1, len(y_test) + 1), y_test, xgb_pred, lstm_pred, ens_pred, tfm_pred],
               delimiter=",", fmt="%.2f", header="unit,true_rul,xgb,lstm,ensemble,transformer", comments="")
    print(f"Done in {metrics['train_seconds']}s -> models/ and reports/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["transformer"], help="train only this model")
    main(ap.parse_args().only)
