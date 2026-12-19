"""Streamlit dashboard: fleet health, engine drill-down, AI agent, model performance.

Run:  streamlit run dashboard/app.py      (from the project root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from pdm import config as C  # noqa: E402
from pdm.service import get_service  # noqa: E402

# Palette (validated default from the dataviz guide)
BLUE, ORANGE = "#257de0", "#f47230"
STATUS = {"CRITICAL": "#dc3c3d", "WARNING": "#fbb315", "HEALTHY": "#0aac23"}
ICON = {"CRITICAL": "🔴", "WARNING": "🟠", "HEALTHY": "🟢"}
GRID = "rgba(128,128,128,0.18)"

st.set_page_config(page_title="Predictive Maintenance Engine", page_icon="⚙️", layout="wide")


@st.cache_resource(show_spinner="Loading models…")
def svc():
    s = get_service()
    s.fleet_status()
    return s


def style(fig: go.Figure, h: int = 360, **kw) -> go.Figure:
    opts = dict(height=h, margin=dict(l=10, r=10, t=70, b=10), hovermode="closest",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    if "title" in kw:
        kw["title"] = dict(text=kw["title"], x=0, xanchor="left", y=0.97, yanchor="top")
    opts.update(kw)
    fig.update_layout(**opts)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


s = svc()
fleet = pd.DataFrame(s.fleet_status())

st.sidebar.title("⚙️ PdM Engine")
page = st.sidebar.radio("View", ["Fleet overview", "Engine drill-down", "AI maintenance agent",
                                 "Work orders", "Model performance"])
st.sidebar.caption("Data: NASA C-MAPSS FD001 turbofan engines. 100 engines in service.")

# ------------------------------------------------------------------ fleet
if page == "Fleet overview":
    st.title("Fleet health overview")
    summ = s.fleet_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines monitored", summ["engines"])
    c2.metric("🔴 Critical (RUL ≤ 30)", summ["CRITICAL"])
    c3.metric("🟠 Warning (RUL ≤ 70)", summ["WARNING"])
    c4.metric("🟢 Healthy", summ["HEALTHY"])

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        for stt, col in STATUS.items():
            d = fleet[fleet["status"] == stt]
            fig.add_trace(go.Scatter(
                x=d["rul"], y=d["anomaly_index"], mode="markers", name=stt.title(),
                marker=dict(size=10, color=col, line=dict(width=2, color="white")),
                customdata=d[["engine_id", "cycles_run"]],
                hovertemplate="Engine %{customdata[0]}<br>RUL %{x:.0f} cycles<br>"
                              "Anomaly %{y:.2f}<br>Cycles run %{customdata[1]}<extra></extra>"))
        fig.update_xaxes(title="Predicted remaining useful life (cycles)")
        fig.update_yaxes(title="Anomaly index", range=[-0.05, 1.05])
        st.plotly_chart(style(fig, 420, title="Risk map: lower-right is safe, upper-left needs action"),
                        use_container_width=True)
    with right:
        st.subheader("Most at risk")
        top = fleet.head(10).copy()
        top["status"] = top["status"].map(lambda x: f"{ICON[x]} {x}")
        top["drivers"] = top["top_drifting_sensors"].map(lambda d: ", ".join(x["sensor"] for x in d))
        st.dataframe(top[["engine_id", "status", "rul", "anomaly_index", "drivers"]],
                     hide_index=True, use_container_width=True)

    with st.expander("Full fleet table"):
        t = fleet.drop(columns=["top_drifting_sensors"])
        st.dataframe(t, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ engine
elif page == "Engine drill-down":
    st.title("Engine drill-down")
    eid = st.selectbox("Engine", fleet["engine_id"].tolist(),
                       format_func=lambda e: f"Engine {e} · {ICON[fleet.set_index('engine_id').loc[e,'status']]}")
    e = s.engine(int(eid))
    h = s.engine_history(int(eid))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", f"{ICON[e['status']]} {e['status']}")
    c2.metric("Predicted RUL", f"{e['rul']:.0f} cycles", help="Ensemble of LSTM + Transformer + XGBoost, about ±13 cycles RMSE")
    c3.metric("Anomaly index", f"{e['anomaly_index']:.2f}")
    c4.metric("Cycles run", e["cycles_run"])
    st.caption(f"Models: LSTM {e['rul_lstm']:.0f} · Transformer {e['rul_transformer']:.0f} · "
               f"XGBoost {e['rul_xgb']:.0f} cycles. Transformer attention focused on "
               + ", ".join("latest cycle" if f["cycles_ago"] == 0 else f"{f['cycles_ago']} cycles ago"
                           for f in e["transformer_focus"]) + ".")

    tr = pd.DataFrame(h["rul_trajectory"])
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=C.CRITICAL_RUL, fillcolor=STATUS["CRITICAL"], opacity=0.08, line_width=0)
    fig.add_hrect(y0=C.CRITICAL_RUL, y1=C.WARNING_RUL, fillcolor=STATUS["WARNING"], opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=tr["cycle"], y=tr["rul"], mode="lines", line=dict(width=2, color=BLUE),
                             name="Predicted RUL", hovertemplate="Cycle %{x}<br>RUL %{y:.0f}<extra></extra>"))
    fig.update_xaxes(title="Operating cycle")
    fig.update_yaxes(title="Predicted RUL (cycles)", range=[0, C.RUL_CAP + 5])
    st.plotly_chart(style(fig, 330, title="Remaining useful life over time (LSTM)", hovermode="x"),
                    use_container_width=True)

    st.subheader("Top drifting sensors")
    cols = st.columns(3)
    sens = h["sensors"]
    for col, d in zip(cols, e["top_drifting_sensors"]):
        f = go.Figure(go.Scatter(x=sens["cycle"], y=sens[d["sensor"]], mode="lines",
                                 line=dict(width=2, color=ORANGE),
                                 hovertemplate="Cycle %{x}<br>%{y}<extra></extra>"))
        col.markdown(f"**{d['name']}**  \nz = {d['z_score']:+.1f} vs healthy baseline")
        f.update_layout(margin=dict(t=10))
        col.plotly_chart(style(f, 220, showlegend=False, hovermode="x", margin=dict(l=10, r=10, t=10, b=10)),
                         use_container_width=True)

    if st.button("🤖 Ask the agent about this engine"):
        from agent.agent import MaintenanceAgent
        with st.spinner("Agent is checking models and manuals…"):
            out = MaintenanceAgent().ask(f"What is wrong with engine {eid} and what should we do?")
        st.markdown(out["answer"])
        st.caption(f"Mode: {out['mode']} · tools: {', '.join(c['tool'] for c in out['tool_calls'])}")

# ------------------------------------------------------------------ agent
elif page == "AI maintenance agent":
    from agent.agent import MaintenanceAgent
    st.title("🤖 AI maintenance agent")
    agent = MaintenanceAgent()
    st.caption(f"Mode: {'Gemini (' + agent.model + ')' if agent.api_key else 'offline planner — set GEMINI_API_KEY for the LLM agent'}"
               " · Tools: fleet overview, engine health, manual search (RAG), work orders")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    examples = ["Which engines are most at risk this week?",
                "What is wrong with engine 34? Schedule a work order.",
                "What spare parts do we need for turbine coating loss?"]
    ex = st.columns(3)
    clicked = None
    for c, q in zip(ex, examples):
        if c.button(q, use_container_width=True):
            clicked = q
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask about the fleet, an engine, or the manuals…") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                out = agent.ask(q)
            st.markdown(out["answer"])
            with st.expander(f"Tool calls ({len(out['tool_calls'])})"):
                st.json(out["tool_calls"])
        st.session_state.chat.append({"role": "assistant", "content": out["answer"]})

# ------------------------------------------------------------------ work orders
elif page == "Work orders":
    st.title("Work orders")
    wos = s.list_work_orders()
    if wos:
        st.dataframe(pd.DataFrame(wos), hide_index=True, use_container_width=True)
    else:
        st.info("No work orders yet. Ask the agent to schedule one.")
    with st.form("wo"):
        st.subheader("Create manually")
        c1, c2 = st.columns(2)
        eid = c1.number_input("Engine", 1, 100, int(fleet.iloc[0]["engine_id"]))
        pr = c2.selectbox("Priority", ["URGENT", "HIGH", "MEDIUM", "LOW"])
        action = st.text_input("Action", "Borescope inspection")
        reason = st.text_input("Reason", "")
        if st.form_submit_button("Create work order"):
            wo = s.create_work_order(int(eid), pr, action, reason or "Manual entry")
            st.success(f"Created {wo['id']}")
            st.rerun()

# ------------------------------------------------------------------ model
else:
    st.title("Model performance")
    m = json.loads((C.REPORTS_DIR / "metrics.json").read_text())
    st.caption(f"NASA C-MAPSS {m['dataset']} test set, {m['test_engines']} engines, RUL capped at {m['rul_cap']}.")
    perf = pd.DataFrame({k: m[k] for k in ("xgboost", "lstm", "transformer", "ensemble")}).T
    perf.index = ["XGBoost (rolling features)", "LSTM (30-cycle windows)",
                  "Transformer encoder (self-attention)", "Ensemble (LSTM + Transformer + XGBoost)"]
    st.dataframe(perf.rename(columns={"rmse": "RMSE ↓", "mae": "MAE ↓", "nasa_score": "NASA score ↓"}),
                 use_container_width=True)

    p = pd.read_csv(C.REPORTS_DIR / "test_predictions.csv")
    left, right = st.columns(2)
    with left:
        f = go.Figure()
        f.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines", name="Perfect",
                               line=dict(width=1, dash="dash", color="gray"), hoverinfo="skip"))
        f.add_trace(go.Scatter(x=p["true_rul"], y=p["ensemble"], mode="markers", name="Engines",
                               marker=dict(size=8, color=BLUE, line=dict(width=2, color="white")),
                               customdata=p["unit"],
                               hovertemplate="Engine %{customdata}<br>True %{x:.0f}<br>Pred %{y:.0f}<extra></extra>"))
        f.update_xaxes(title="True RUL")
        f.update_yaxes(title="Predicted RUL (ensemble)")
        st.plotly_chart(style(f, 380, title="Predicted vs true RUL"), use_container_width=True)
    with right:
        f = go.Figure()
        for key, label, color in (("lstm_history", "LSTM", BLUE), ("transformer_history", "Transformer", ORANGE)):
            if key in m:
                hst = pd.DataFrame(m[key])
                f.add_trace(go.Scatter(x=hst["epoch"], y=hst["val_rmse"], name=f"{label} (validation)",
                                       line=dict(width=2, color=color)))
        f.update_xaxes(title="Epoch")
        f.update_yaxes(title="Validation RMSE (cycles)")
        st.plotly_chart(style(f, 380, title="LSTM vs Transformer training", hovermode="x unified"),
                        use_container_width=True)
    imp = pd.DataFrame(m["xgb_top_features"], columns=["feature", "importance"]).iloc[::-1]
    f = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=BLUE,
                         hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    st.plotly_chart(style(f, 420, title="XGBoost top features", showlegend=False), use_container_width=True)
