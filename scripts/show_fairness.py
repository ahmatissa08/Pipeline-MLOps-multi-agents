"""Affiche l'équité du dernier modèle candidat d'un dataset, groupe par groupe.

Compare ce que le MODÈLE prédit à ce que contiennent les DONNÉES : si les groupes n'ont pas le même
taux réel de positifs, un modèle précis ne peut pas avoir une parité démographique parfaite.

Usage : python -m scripts.show_fairness <dataset> [run_id] [version]
Exemple : python -m scripts.show_fairness adult
"""
from __future__ import annotations

import sys

from core.canonical import parse_clean_csv
from core.contract import BUCKET_CLEAN, BUCKET_REGISTRY, clean_key
from core.qa import MIN_GROUP_SIZE, _group_labels
from core.split import split_data
from core.storage import list_keys, read_bytes, read_json

name = sys.argv[1] if len(sys.argv) > 1 else "adult"
wanted = sys.argv[2] if len(sys.argv) > 2 else None
version = int(sys.argv[3]) if len(sys.argv) > 3 else 1

keys = sorted(k for k in list_keys(BUCKET_REGISTRY, f"{name}/candidates/") if k.endswith("/qa_report.json"))
if wanted:
    keys = [k for k in keys if f"/{wanted}/" in k]
if not keys:
    sys.exit(f"Aucun rapport QA pour {name} : lancez d'abord le pipeline.")
key = keys[-1]
report = read_json(BUCKET_REGISTRY, key)
details = report.get("fairness_details")
if not details or not details["features"]:
    sys.exit("Ce rapport ne contient pas d'équité (aucune colonne sensible déclarée dans dataset.yaml).")

info = read_json(BUCKET_CLEAN, clean_key(name, version, "profile.json"))
target, task_type = info["target"], info["task_type"]
df = parse_clean_csv(read_bytes(BUCKET_CLEAN, clean_key(name, version)))
_, X, _, y = split_data(df, target, task_type)
y = y.reset_index(drop=True)
X = X.reset_index(drop=True)
positive = sorted(y.unique())[-1]  # classe positive = la dernière dans l'ordre trié (classes_[1])

print(f"\n{name} : rapport {key.split('/')[-2]} | classe positive = {positive!r}")
for feat, d in details["features"].items():
    groups = _group_labels(X[feat])
    print(f"\nColonne sensible : {feat}")
    print(f"{'groupe':22s} {'n':>6s} {'taux réel':>10s} {'prédit':>8s} {'TPR':>6s} {'FPR':>6s}")
    base = {}
    for g, row in d["groups"].items():
        mask = (groups == g).to_numpy()
        base[g] = float((y[mask] == positive).mean())
        tpr = f"{row['tpr']:.3f}" if row.get("tpr") is not None else "-"
        fpr = f"{row['fpr']:.3f}" if row.get("fpr") is not None else "-"
        print(f"{g:22s} {row['n']:6d} {base[g]:10.3f} {row['selection_rate']:8.3f} {tpr:>6s} {fpr:>6s}")
    gap = max(base.values()) - min(base.values())
    dp = d["demographic_parity_difference"]
    print(f"\n  écart des taux RÉELS entre groupes (dans les données) : {gap:.3f}")
    print(f"  écart des taux PRÉDITS (parité démographique du modèle) : {dp:.3f}")
    print(f"  excès du modèle par rapport aux données                : {dp - gap:+.3f}")
    print(f"  chances égalisées (max des écarts de TPR et de FPR)    : {d.get('equalized_odds_difference')}")
print(f"\n(groupes de moins de {MIN_GROUP_SIZE} lignes ignorés)")