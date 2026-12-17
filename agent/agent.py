"""AI Maintenance Agent: turns model predictions into maintenance decisions.

Tools: fleet overview, engine health (RUL + anomaly + drifting sensors),
manual search (RAG), and work-order creation.

- With GEMINI_API_KEY set: Gemini plans and calls the tools (automatic function calling).
- Without a key: a deterministic offline planner calls the same tools, so the
  project always runs (useful for demos and tests).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.rag import Retriever  # noqa: E402
from pdm.service import get_service  # noqa: E402

SYSTEM_PROMPT = """You are a reliability engineer's assistant for a fleet of turbofan engines.
Use the tools to ground every answer in live model predictions and the maintenance manuals.
Rules:
- Always check engine health with a tool before talking about a specific engine.
- Cite the manual section you used for any recommended action.
- Predictions have an RMSE of about 13 cycles: mention uncertainty and plan conservatively.
- Only create a work order when the user asks you to schedule, raise or create one.
- Use the priority rules from the maintenance policy (search the manual for them).
Be concise and use short bullet points."""

_retriever: Retriever | None = None


def _rag() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def priority_for(rul: float, anomaly: float) -> str:
    """Deterministic version of the policy in 04_maintenance_policy.md."""
    if rul <= 15 or (anomaly > 0.9 and rul < 30):
        return "URGENT"
    if rul <= 30:
        return "HIGH"
    if rul <= 70 or anomaly > 0.8:
        return "MEDIUM"
    return "LOW"


# ------------------------------------------------------------------ tools
class Tools:
    def __init__(self):
        self.calls: list[dict] = []

    def _log(self, name, args, result):
        self.calls.append({"tool": name, "args": args, "result": result})
        return result

    def get_fleet_overview(self) -> dict:
        """Get the fleet summary: number of engines in CRITICAL, WARNING and HEALTHY
        status, and the five engines with the lowest predicted remaining useful life."""
        return self._log("get_fleet_overview", {}, get_service().fleet_summary())

    def get_engine_health(self, engine_id: int) -> dict:
        """Get one engine's predicted remaining useful life (RUL, in cycles), anomaly
        index (0-1), health status and its top drifting sensors.

        Args:
            engine_id: Engine number, 1 to 100.
        """
        try:
            r = get_service().engine(int(engine_id))
        except KeyError as e:
            r = {"error": str(e)}
        return self._log("get_engine_health", {"engine_id": engine_id}, r)

    def search_maintenance_manual(self, query: str) -> list[dict]:
        """Search the maintenance manuals and policy for symptoms, causes, recommended
        actions, spare parts and work-order priority rules.

        Args:
            query: What to look for, e.g. 'HPC outlet static pressure rising actions'.
        """
        r = _rag().search(query, k=3)
        return self._log("search_maintenance_manual", {"query": query}, r)

    def create_work_order(self, engine_id: int, priority: str, action: str, reason: str) -> dict:
        """Create a maintenance work order for an engine.

        Args:
            engine_id: Engine number, 1 to 100.
            priority: One of LOW, MEDIUM, HIGH, URGENT (follow the maintenance policy).
            action: The maintenance action to perform.
            reason: Why, including predicted RUL and drifting sensors.
        """
        r = get_service().create_work_order(int(engine_id), priority, action, reason)
        return self._log("create_work_order",
                         {"engine_id": engine_id, "priority": priority}, r)

    def as_list(self):
        return [self.get_fleet_overview, self.get_engine_health,
                self.search_maintenance_manual, self.create_work_order]


# ------------------------------------------------------------------ agent
class MaintenanceAgent:
    def __init__(self, model: str | None = None):
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def ask(self, question: str) -> dict:
        tools = Tools()
        if self.api_key:
            try:
                return self._ask_gemini(question, tools)
            except Exception as e:  # network/quota problems -> still answer
                tools.calls.clear()
                out = self._ask_offline(question, tools)
                out["note"] = f"Gemini unavailable ({type(e).__name__}); used offline planner."
                return out
        return self._ask_offline(question, tools)

    # ---- LLM mode
    def _ask_gemini(self, question: str, tools: Tools) -> dict:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        resp = client.models.generate_content(
            model=self.model,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=tools.as_list(),
                temperature=0.2,
            ),
        )
        return {"mode": f"gemini:{self.model}", "answer": resp.text, "tool_calls": tools.calls}

    # ---- offline mode
    def _ask_offline(self, question: str, tools: Tools) -> dict:
        q = question.lower()
        ids = [int(x) for x in re.findall(r"(?:engine|unit|#)\s*(\d{1,3})", q)]
        wants_wo = any(w in q for w in ("work order", "schedule", "raise", "create"))
        lines: list[str] = []

        if ids:
            for eid in ids:
                h = tools.get_engine_health(eid)
                if "error" in h:
                    lines.append(f"- {h['error']}")
                    continue
                drift = ", ".join(f"{d['name']} (z={d['z_score']:+.1f})" for d in h["top_drifting_sensors"])
                lines.append(f"**Engine {eid}: {h['status']}**: predicted RUL **{h['rul']:.0f} cycles** "
                             f"(±13), anomaly index {h['anomaly_index']:.2f}.")
                lines.append(f"- Drifting sensors: {drift}")
                acts = []
                docs = [] if h["status"] == "HEALTHY" else tools.search_maintenance_manual(
                    " ".join(d["name"] for d in h["top_drifting_sensors"]))
                if h["status"] == "HEALTHY":
                    lines.append("- No maintenance needed now; keep trending the drifting sensors.")
                if docs:
                    sec = _rag().section(docs[0]["source"], "Recommended actions") or docs[0]
                    acts = re.findall(r"^\d\.\s+(.*)$", sec["text"], re.M)
                    lines.append(f"- Guidance ({sec['section']}):")
                    lines += [f"  {i+1}. {a}" for i, a in enumerate(acts[:3])]
                pr = priority_for(h["rul"], h["anomaly_index"])
                lines.append(f"- Policy priority: **{pr}** (Maintenance Policy > Priority rules)")
                if wants_wo:
                    wo = tools.create_work_order(
                        eid, pr, acts[0] if acts else "Inspect engine",
                        f"Predicted RUL {h['rul']:.0f} cycles, anomaly {h['anomaly_index']:.2f}; drifting: {drift}")
                    lines.append(f"- Created work order **{wo['id']}** ({wo['priority']}).")
        elif any(w in q for w in ("fleet", "risk", "which", "critical", "worst", "status", "week")):
            f = tools.get_fleet_overview()
            lines.append(f"Fleet of {f['engines']}: **{f['CRITICAL']} critical**, "
                         f"{f['WARNING']} warning, {f['HEALTHY']} healthy.")
            lines.append("Most at risk:")
            lines += [f"- Engine {e['engine_id']}: RUL {e['rul']:.0f} cycles ({e['status']})"
                      for e in f["most_at_risk"]]
            lines.append("Per policy, engines with RUL ≤ 15 are URGENT and should be removed within 24 h.")
        else:
            docs = tools.search_maintenance_manual(question)
            if not docs:
                lines.append("I couldn't find anything in the manuals for that.")
            for d in docs[:2]:
                lines.append(f"**{d['section']}**\n{d['text'].split(chr(10), 1)[-1].strip()}")
        return {"mode": "offline", "answer": "\n".join(lines), "tool_calls": tools.calls}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Which engines are most at risk?"
    out = MaintenanceAgent().ask(q)
    print(f"[{out['mode']}]\n{out['answer']}\n\nTools used: {[c['tool'] for c in out['tool_calls']]}")
