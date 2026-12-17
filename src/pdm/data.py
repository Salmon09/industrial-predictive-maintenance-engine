"""Data loading, RUL labelling, scaling and feature construction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from . import config as C


def load_split(split: str, dataset: str = C.DATASET) -> pd.DataFrame:
    """Load train/test file for a C-MAPSS sub-dataset."""
    path = C.DATA_RAW / f"{split}_{dataset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(C.ALL_COLS)]
    df.columns = C.ALL_COLS
    return df


def load_test_rul(dataset: str = C.DATASET) -> np.ndarray:
    return pd.read_csv(C.DATA_RAW / f"RUL_{dataset}.txt", header=None)[0].to_numpy()


def add_train_rul(df: pd.DataFrame, cap: int = C.RUL_CAP) -> pd.DataFrame:
    """Train engines run to failure: RUL = max_cycle - cycle, capped."""
    df = df.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (max_cycle - df["cycle"]).clip(upper=cap)
    return df


def add_test_rul(df: pd.DataFrame, true_rul: np.ndarray, cap: int = C.RUL_CAP) -> pd.DataFrame:
    """Test engines stop early; true RUL at their last cycle is given separately."""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    end_rul = df["unit"].map(dict(zip(range(1, len(true_rul) + 1), true_rul)))
    df["RUL"] = (end_rul + last - df["cycle"]).clip(upper=cap)
    return df


def fit_scaler(train: pd.DataFrame) -> MinMaxScaler:
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train[C.FEATURE_SENSORS])
    return scaler


def scale(df: pd.DataFrame, scaler: MinMaxScaler) -> pd.DataFrame:
    df = df.copy()
    df[C.FEATURE_SENSORS] = scaler.transform(df[C.FEATURE_SENSORS])
    return df


# ---------- tabular features (for gradient boosting) ----------

def rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-engine rolling mean/std and slope features."""
    out = [df[["unit", "cycle"]], df[C.FEATURE_SENSORS]]
    g = df.groupby("unit")[C.FEATURE_SENSORS]
    for w in C.ROLL_WINDOWS:
        m = g.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        s = g.rolling(w, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
        out.append(m.add_suffix(f"_mean{w}"))
        out.append(s.add_suffix(f"_std{w}"))
    # trend: difference vs value 10 cycles ago
    d = g.diff(10).fillna(0)
    out.append(d.add_suffix("_diff10"))
    feats = pd.concat(out, axis=1)
    if "RUL" in df:
        feats["RUL"] = df["RUL"].values
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in ("unit", "RUL")]


# ---------- sequence windows (for LSTM) ----------

def make_windows(df: pd.DataFrame, window: int = C.WINDOW):
    """Sliding windows over every cycle of every engine (training)."""
    X, y = [], []
    for _, g in df.groupby("unit"):
        a = g[C.FEATURE_SENSORS].to_numpy(np.float32)
        r = g["RUL"].to_numpy(np.float32)
        a, r = pad_front(a, window), np.concatenate([np.full(max(0, window - len(r)), r[0]), r])
        for end in range(window, len(a) + 1):
            X.append(a[end - window:end])
            y.append(r[end - 1])
    return np.stack(X), np.array(y, np.float32)


def last_windows(df: pd.DataFrame, window: int = C.WINDOW):
    """One window per engine ending at its latest cycle (inference / test)."""
    units, X = [], []
    for u, g in df.groupby("unit"):
        a = g[C.FEATURE_SENSORS].to_numpy(np.float32)
        X.append(pad_front(a, window)[-window:])
        units.append(u)
    return np.array(units), np.stack(X)


def pad_front(a: np.ndarray, window: int) -> np.ndarray:
    """Engines with fewer than `window` cycles: repeat the first row."""
    if len(a) >= window:
        return a
    return np.concatenate([np.repeat(a[:1], window - len(a), axis=0), a])
