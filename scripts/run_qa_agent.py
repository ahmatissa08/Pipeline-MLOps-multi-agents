"""Lance Data -> Training -> QA -> Quality gate sur un dataset déposé dans MinIO.

Usage : python -m scripts.run_qa_agent <nom> [version]
Exemple : python -m scripts.run_qa_agent adult
"""
from __future__ import annotations

import os
import sys

import yaml

from agents import data_agent, qa_agent, training_agent
from core import gate
from core.contract import BUCKET_RAW, PRIMARY_METRIC, raw_key
from core.storage import read_text

name = sys.argv[1] if len(sys.argv) > 1 else "wine"
version = int(sys.argv[2]) if len(sys.argv) > 2 else 1

state: dict = {
    "dataset_name": name,
    "dataset_version": version,
    "agent_mode": os.getenv("AGENT_MODE", "rules"),
    "decisions": [],
}


def step(agent) -> None:
    out = agent.run(state)
    state["decisions"] = state["decisions"] + out.pop("decisions")
    state.update(out)


step(data_agent)
try:  # colonnes sensibles déclarées dans dataset.yaml
    state["config"] = yaml.safe_load(read_text(BUCKET_RAW, raw_key(name, version, "dataset.yaml"))) or {}
except Exception:  # noqa: BLE001 - sans dataset.yaml : pas d'équité
    state["config"] = {}
step(training_agent)
step(qa_agent)
step(gate)

data, qa, g = state["data"], state["qa"], state["gate"]
metric, higher = PRIMARY_METRIC[data["task_type"]]
print(f"\n=== {name} v{version} : {data['task_type']} | modèle {state['training']['best']['name']} ===")
print(f"\nMétriques sur le jeu de TEST ({qa['primary_metric']}, {'plus grand' if higher else 'plus petit'} = meilleur) :")
print(f"{'métrique':20s} {'modèle':>10s} {'trivial':>10s} {'production':>11s}")
for k, v in qa["metrics"].items():
    prod = (qa["production_metrics"] or {}).get(k)
    print(f"{k:20s} {v:10.4f} {qa['dummy_metrics'].get(k, float('nan')):10.4f} "
          f"{('%11.4f' % prod) if prod is not None else '          -'}")
if qa["robustness"]:
    r = qa["robustness"]
    print(f"\nRobustesse : {metric} {r['metric_clean']:.4f} -> {r['metric_noisy']:.4f} avec bruit "
          f"({r['relative_drop']:.1%} de perte)")
d = qa["drift"]
print(f"Cohérence train/test : {d['n_drifted']}/{d['n_features_tested']} variables différentes {d['drifted_features']}")
if qa["fairness"]:
    print("\nÉquité :")
    for key, v in qa["fairness"].items():
        if "." not in key:
            print(f"  {key:40s} {v:.3f}")
print(f"\nRapport complet : {qa['report_uri']}")
print(f"\n>>> QUALITY GATE : {g['decision'].upper()}")
for line in g["reasons"]:
    print("  -", line)