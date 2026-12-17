# ⚙️ Industrial Equipment Predictive Maintenance Engine

An end-to-end AI system that predicts **when industrial equipment will fail**, explains **why**, and uses an **AI agent** to turn predictions into maintenance decisions and work orders.

Built on the **NASA C-MAPSS turbofan engine degradation dataset (FD001)**: 100 run-to-failure engines for training and 100 in-service engines used as a live fleet.

## Results (test set, 100 engines)

| Model | RMSE ↓ | MAE ↓ | NASA score ↓ |
|---|---|---|---|
| XGBoost (rolling-window features) | 16.69 | 11.94 | 510.5 |
| **LSTM (30-cycle windows, PyTorch)** | **13.02** | **9.83** | 294.7 |
| Ensemble (LSTM + XGBoost) | 13.40 | 9.94 | **274.0** |

RMSE is in cycles. The NASA (PHM08) score penalises late predictions more than early ones. The ensemble is used in production because it has the best NASA score, which means fewer dangerously optimistic predictions.

## Screenshots
| Fleet risk map | Engine drill-down | Model performance |
|---|---|---|
| ![](docs/fleet.png) | ![](docs/engine.png) | ![](docs/model.png) |

## Architecture

```
 Sensor data (14 channels)
        │
        ▼
 ┌──────────────────────────────┐
 │ ML layer  (src/pdm)          │
 │ • LSTM RUL regressor         │
 │ • XGBoost RUL regressor      │──► Ensemble RUL + health status
 │ • Isolation Forest anomaly   │──► Anomaly index (0–1)
 │ • z-score drift diagnostics  │──► Top drifting sensors
 └──────────────┬───────────────┘
                │  PdMService
   ┌────────────┼──────────────────────┐
   ▼            ▼                      ▼
 FastAPI     Streamlit             AI Maintenance Agent (agent/)
 /fleet      dashboard             • Gemini function calling
 /engines    • fleet risk map      • Tools: fleet overview, engine health,
 /predict    • engine drill-down     manual search (RAG), create work order
 /agent/ask  • agent chat          • RAG over maintenance manuals + policy
 /work-orders• model performance   • Offline planner fallback (no key needed)
```

## Features
- **Remaining useful life (RUL) prediction** with an LSTM and XGBoost ensemble, using piecewise-linear RUL targets capped at 125.
- **Anomaly detection** with an Isolation Forest trained only on healthy cycles and calibrated to a 0–1 index.
- **Explainability**: the top drifting sensors (z-score against the healthy baseline) for every engine.
- **Health bands**: CRITICAL (RUL ≤ 30), WARNING (RUL ≤ 70 or anomaly ≥ 0.8), HEALTHY.
- **Agentic AI**: a Gemini agent with four tools. It grounds its answers in live predictions and in retrieval over the maintenance manuals, applies the priority policy, and creates work orders.
- **REST API** with OpenAPI docs, plus an interactive **Streamlit dashboard**.
- **Tests**: an end-to-end pytest suite covering data, metrics, API and agent.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# 1. Train the models (~1–2 min on CPU) -> models/ and reports/
cd src && python -m pdm.train && cd ..

# 2. Dashboard
streamlit run dashboard/app.py

# 3. API  ->  http://127.0.0.1:8000/docs
uvicorn api.main:app --reload

# 4. Agent from the command line
python agent/agent.py "What is wrong with engine 34? Schedule a work order."

# 5. Tests
pytest -q
```

Trained models are included in `models/`, so the dashboard and API work without retraining.

### Enable the LLM agent (free)
Get a key at https://aistudio.google.com/apikey and then:
```bash
set GEMINI_API_KEY=your_key          # Windows  (Linux/Mac: export GEMINI_API_KEY=your_key)
```
Without a key, the agent uses a deterministic offline planner that calls the same tools, so the project always runs.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/fleet` | All engines sorted by risk |
| GET | `/fleet/summary` | Counts by status + most at risk |
| GET | `/engines/{id}` | RUL, anomaly index, status, drifting sensors |
| GET | `/engines/{id}/history` | RUL trajectory + raw sensor traces |
| POST | `/predict` | Score any engine from raw sensor readings |
| POST | `/agent/ask` | Ask the maintenance agent |
| GET/POST | `/work-orders` | List / create work orders |
| GET | `/metrics` | Model evaluation metrics |

## Project structure
```
data/raw/            NASA C-MAPSS FD001 files
src/pdm/             config, data pipeline, LSTM, training, metrics, inference service
models/              trained LSTM, XGBoost, Isolation Forest, scaler
reports/             metrics.json, test predictions
api/main.py          FastAPI backend
dashboard/app.py     Streamlit dashboard
agent/               Gemini agent, RAG retriever, knowledge base (manuals + policy)
tests/               pytest suite
```

## Tech stack
Python · PyTorch · XGBoost · scikit-learn · pandas · FastAPI · Streamlit · Plotly · Google Gemini (function calling) · RAG (TF-IDF retrieval, swappable for ChromaDB or Pinecone) · pytest

## Dataset
A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM 2008. NASA Prognostics Center of Excellence.

The maintenance manuals in `agent/knowledge/` are illustrative documents written for this project. They are not official OEM procedures.
