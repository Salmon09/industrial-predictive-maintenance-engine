"""Evaluation metrics for RUL prediction."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score: late predictions (over-estimating RUL) cost more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def report(y_true, y_pred) -> dict:
    return {"rmse": round(rmse(y_true, y_pred), 2),
            "mae": round(mae(y_true, y_pred), 2),
            "nasa_score": round(nasa_score(y_true, y_pred), 1)}
