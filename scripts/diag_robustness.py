"""Diagnostic : quelles variables font perdre de la précision quand on les bruite ?

Reprend le DERNIER modèle candidat d'un dataset (aucun réentraînement) et perturbe les
variables numériques UNE PAR UNE, avec deux échelles de bruit :
  - l'écart-type (celle de l'Agent QA)
  - une échelle robuste IQR / 1,349 (peu sensible aux valeurs extrêmes)

Usage : python -m scripts.diag_robustness <nom> [version]
Exemple : python -m scripts.diag_robustness california_housing
"""
from __future__ import annotations

import sys

import numpy as np

from core.canonical import parse_clean_csv
from core.contract import BUCKET_CLEAN, BUCKET_REGISTRY, PRIMARY_METRIC, SEED, clean_key
from core.qa import NOISE_REPEATS, NOISE_STD_FRACTION, primary_value, relative_gain
from core.registry import load_model
from core.split import split_data
from core.storage import list_keys, read_bytes, read_json

name = sys.argv[1] if len(sys.argv) > 1 else "california_housing"
version = int(sys.argv[2]) if len(sys.argv) > 2 else 1

keys = sorted(k for k in list_keys(BUCKET_REGISTRY, f"{name}/candidates/") if k.endswith("/model.joblib"))
if not keys:
    sys.exit(f"Aucun modèle candidat pour {name} : lancez d'abord run_qa_agent ou run_training_agent.")
model = load_model(f"s3://{BUCKET_REGISTRY}/{keys[-1]}")

info = read_json(BUCKET_CLEAN, clean_key(name, version, "profile.json"))
task_type, target, profile = info["task_type"], info["target"], info["profile"]
metric, higher = PRIMARY_METRIC[task_type]
df = parse_clean_csv(read_bytes(BUCKET_CLEAN, clean_key(name, version)))
_, X, _, y = split_data(df, target, task_type)

features = [c for c in profile["numeric_features"] if c in X.columns]
base = X[features].astype(float)
clean = primary_value(y, model.predict(X), task_type)


def drop_for(cols: list[str], scales: dict[str, float]) -> float:
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(NOISE_REPEATS):
        Xn = X.copy()
        for c in cols:
            Xn[c] = base[c] + rng.normal(0.0, 1.0, size=len(X)) * scales[c] * NOISE_STD_FRACTION
        values.append(primary_value(y, model.predict(Xn), task_type))
    return float(-relative_gain(float(np.mean(values)), clean, higher))


std = {c: float(base[c].std(ddof=0)) for c in features}
q1, q3 = base.quantile(0.25), base.quantile(0.75)
robust = {c: float((q3[c] - q1[c]) / 1.349) or std[c] for c in features}

print(f"\n{name} : modèle {keys[-1].split('/')[-2]} | {metric} sur le test sans bruit = {clean:.4f}")
print(f"Bruit = {NOISE_STD_FRACTION:.0%} de l'échelle, une variable à la fois (perte relative, + = dégradation)\n")
print(f"{'variable':16s} {'écart-type':>11s} {'échelle rob.':>13s} {'rapport':>8s} {'perte (σ)':>10s} {'perte (rob.)':>13s}")
rows = sorted(features, key=lambda c: -drop_for([c], std))
for c in rows:
    print(f"{c:16s} {std[c]:11.3f} {robust[c]:13.3f} {std[c] / robust[c]:8.1f} "
          f"{drop_for([c], std):10.1%} {drop_for([c], robust):13.1%}")
print(f"\n{'TOUTES ensemble':16s} {'':11s} {'':13s} {'':8s} {drop_for(features, std):10.1%} {drop_for(features, robust):13.1%}")
print("\nrapport = écart-type / échelle robuste : bien au-dessus de 1, la variable a des valeurs extrêmes.")