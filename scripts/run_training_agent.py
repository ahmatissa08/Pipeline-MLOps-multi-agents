"""Lance l'Agent Data puis l'Agent Training sur un dataset déposé dans MinIO.

Usage : python -m scripts.run_training_agent <nom> [version]
Exemple : python -m scripts.run_training_agent wine
Mode LLM (repli sur les règles tant que core/llm.py n'existe pas) : AGENT_MODE=llm
"""
from __future__ import annotations

import os
import sys

from agents import data_agent, training_agent
from core.contract import PRIMARY_METRIC

name = sys.argv[1] if len(sys.argv) > 1 else "wine"
version = int(sys.argv[2]) if len(sys.argv) > 2 else 1

state: dict = {
    "dataset_name": name,
    "dataset_version": version,
    "agent_mode": os.getenv("AGENT_MODE", "rules"),
    "decisions": [],
}
for agent in (data_agent, training_agent):
    out = agent.run(state)
    state["decisions"] = state["decisions"] + out.pop("decisions")
    state.update(out)

data, tr = state["data"], state["training"]
metric, higher = PRIMARY_METRIC[data["task_type"]]
print(f"\n=== {name} v{version} : {data['task_type']}, cible {data['target']!r} ===")
print(f"Mode utilisé : {tr['mode_used']}")
print(f"Métrique : {metric} en validation croisée ({'plus grand' if higher else 'plus petit'} = meilleur)\n")
print(f"{'algorithme':26s} {'moyenne':>9s} {'écart-type':>11s} {'secondes':>9s}")
for r in tr["results"]:
    mark = "  <- retenu" if r["name"] == tr["best"]["name"] and r["params"] == tr["best"]["params"] else ""
    print(f"{r['name']:26s} {r['cv_mean']:9.4f} {r['cv_std']:11.4f} {r['fit_seconds']:9.1f}{mark}")
print("\nModèle        :", tr["model_uri"])
print("Run MLflow    :", tr["mlflow_run_id"], "(http://localhost:5000)")
print("\nDécisions de l'Agent Training :")
for d in state["decisions"]:
    if d["agent"] == "training":
        print(f"- [{d['source']}] {d['step']} : {d['decision']} | {d['rationale']}")