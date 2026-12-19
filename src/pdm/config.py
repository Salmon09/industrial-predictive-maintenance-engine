"""Central configuration: paths, feature lists, hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
KNOWLEDGE_DIR = ROOT / "agent" / "knowledge"
WORK_ORDERS_FILE = ROOT / "data" / "work_orders.json"

DATASET = "FD001"

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Sensors that are constant (no information) in FD001 are dropped.
FEATURE_SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11",
                   "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

# Human-readable sensor names (C-MAPSS turbofan documentation).
SENSOR_NAMES = {
    "s2": "LPC outlet temperature (°R)",
    "s3": "HPC outlet temperature (°R)",
    "s4": "LPT outlet temperature (°R)",
    "s7": "HPC outlet pressure (psia)",
    "s8": "Physical fan speed (rpm)",
    "s9": "Physical core speed (rpm)",
    "s11": "HPC outlet static pressure (psia)",
    "s12": "Fuel flow / Ps30 ratio",
    "s13": "Corrected fan speed (rpm)",
    "s14": "Corrected core speed (rpm)",
    "s15": "Bypass ratio",
    "s17": "Bleed enthalpy",
    "s20": "HPT coolant bleed (lbm/s)",
    "s21": "LPT coolant bleed (lbm/s)",
}

RUL_CAP = 125          # piecewise-linear RUL target (standard for C-MAPSS)
WINDOW = 30            # sequence length for the LSTM and the Transformer

# Transformer encoder (chosen by validation RMSE among d_model 32/64, 2-3 layers, dropout 0.1/0.2)
TRANSFORMER = dict(d_model=32, heads=4, layers=3, ff=128, dropout=0.2)
ROLL_WINDOWS = (5, 10, 20)

# Health bands used by the dashboard, API and agent
CRITICAL_RUL = 30
WARNING_RUL = 70

SEED = 42
