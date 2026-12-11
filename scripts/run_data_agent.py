"""Lance l'Agent Data seul sur un dataset déposé dans MinIO.

Usage : python -m scripts.run_data_agent <nom> [version]
Exemple : python -m scripts.run_data_agent adult
"""
from __future__ import annotations

import sys

from agents.data_agent import run

name = sys.argv[1] if len(sys.argv) > 1 else "adult"
version = int(sys.argv[2]) if len(sys.argv) > 2 else 1

out = run({"dataset_name": name, "dataset_version": version})
data = out["data"]

print(f"\n=== Agent Data : {name} v{version} ===")
print("Tâche détectée   :", data["task_type"])
print("Cible            :", data["target"])
print("Lignes           :", data["n_rows_raw"], "->", data["n_rows_clean"])
print("Colonnes retirées:", data["dropped_columns"] or "aucune")
print("Empreinte        :", data["dataset_hash"])
print("Jeu nettoyé      :", data["clean_uri"])
print("Variables num.   :", data["profile"]["numeric_features"])
print("Variables cat.   :", data["profile"]["categorical_features"])
print("Valeurs manquantes (avant) :", data["cleaning_report"]["missing_by_column"] or "aucune")
print("Valeurs extrêmes :", {k: v["count"] for k, v in data["profile"]["outliers"].items()} or "aucune")
print("Avertissements   :", data["warnings"] or "aucun")
print("\nDécisions de l'agent :")
for d in out["decisions"]:
    print(f"- [{d['source']}] {d['step']} : {d['decision']} | {d['rationale']}")