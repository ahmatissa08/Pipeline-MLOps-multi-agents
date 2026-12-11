"""Évaluation d'un modèle candidat : métriques, modèle trivial, robustesse, dérive, équité.

Fonctions pures (aucun accès réseau). L'Agent QA les applique au jeu de TEST,
que l'Agent Training n'a jamais vu.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from core.contract import PRIMARY_METRIC, SEED

NOISE_STD_FRACTION = 0.10  # bruit = 10 % de l'écart-type (ou de la valeur, voir robustness_check)
NOISE_REPEATS = 3
POINT_MASS_SHARE = 0.5  # au moins la moitié des valeurs identiques : bruit multiplicatif (révision B)
DRIFT_P_VALUE = 0.01
MIN_GROUP_SIZE = 100  # groupes plus petits ignorés pour l'équité (révision A : 30 -> 100)
_CLASSIFICATION = ("binary", "multiclass")


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def primary_value(y_true, y_pred, task_type: str) -> float:
    """Métrique principale (voir PRIMARY_METRIC) sur des prédictions déjà calculées."""
    if task_type == "regression":
        return float(root_mean_squared_error(y_true, y_pred))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def relative_gain(value: float, reference: float, higher_is_better: bool) -> float:
    """Amélioration relative de `value` par rapport à `reference` (positive = meilleur)."""
    denom = max(abs(reference), 1e-12)
    return (value - reference) / denom if higher_is_better else (reference - value) / denom


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, task_type: str) -> dict[str, float]:
    pred = model.predict(X)
    if task_type == "regression":
        return {
            "rmse": float(root_mean_squared_error(y, pred)),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)),
        }
    out = {
        "f1_macro": primary_value(y, pred, task_type),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
    }
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            if task_type == "binary":
                out["roc_auc"] = float(roc_auc_score(y, proba[:, 1]))
            else:
                out["roc_auc_ovr"] = float(
                    roc_auc_score(y, proba, multi_class="ovr", labels=model.classes_)
                )
        except Exception:  # noqa: BLE001 - l'AUC est un bonus, pas une exigence
            pass
    return out


def dummy_metrics(X_train, y_train, X_test, y_test, task_type: str) -> dict[str, float]:
    """Modèle trivial : classe majoritaire (classification) ou moyenne (régression)."""
    dummy = (
        DummyClassifier(strategy="most_frequent")
        if task_type in _CLASSIFICATION
        else DummyRegressor(strategy="mean")
    )
    dummy.fit(X_train, y_train)
    return evaluate_model(dummy, X_test, y_test, task_type)


# ---------------------------------------------------------------------------
# Robustesse au bruit
# ---------------------------------------------------------------------------
def _has_point_mass(values: pd.Series) -> bool:
    """Au moins la moitié des valeurs sont identiques (ex. un gain en capital nul pour 90 % des
    lignes). Ce cas inclut celui d'un écart interquartile nul."""
    v = values.dropna()
    return bool(len(v) and v.value_counts(normalize=True).iloc[0] >= POINT_MASS_SHARE)


def robustness_check(
    model, X: pd.DataFrame, y: pd.Series, task_type: str, numeric_features: list[str]
) -> dict[str, Any] | None:
    """Perturbe les variables numériques et mesure la perte relative sur la métrique principale.

    Protocole REVISÉ (utilisé par le gate) : bruit additif de 10 % de l'écart-type, SAUF pour les
    variables dont au moins la moitié des valeurs sont identiques, où le bruit est multiplicatif
    (valeur x (1 + 10 % de bruit)) : un bruit additif y transformerait des zéros en valeurs qui
    n'existent pas. Protocole INITIAL (additif partout) conservé dans `relative_drop_additive`."""
    cols = [c for c in numeric_features if c in X.columns]
    if not cols:
        return None
    _, higher = PRIMARY_METRIC[task_type]
    clean = primary_value(y, model.predict(X), task_type)
    base = X[cols].astype(float)
    std = base.std(ddof=0).fillna(0.0).to_numpy()
    point_mass = [c for c in cols if _has_point_mass(base[c])]
    is_mult = np.array([c in point_mass for c in cols])
    rng = np.random.default_rng(SEED)
    revised, additive = [], []
    for _ in range(NOISE_REPEATS):
        eps = rng.normal(0.0, 1.0, size=base.shape)
        add = base.to_numpy() + eps * std * NOISE_STD_FRACTION
        mult = base.to_numpy() * (1.0 + eps * NOISE_STD_FRACTION)
        for values, store in ((np.where(is_mult, mult, add), revised), (add, additive)):
            Xn = X.copy()
            Xn[cols] = pd.DataFrame(values, index=base.index, columns=cols)
            store.append(primary_value(y, model.predict(Xn), task_type))
    return {
        "noise_std_fraction": NOISE_STD_FRACTION,
        "n_numeric_features": float(len(cols)),
        "multiplicative_features": point_mass,
        "metric_clean": float(clean),
        "metric_noisy": float(np.mean(revised)),
        "relative_drop": float(-relative_gain(float(np.mean(revised)), clean, higher)),  # + = dégradation
        "relative_drop_additive": float(-relative_gain(float(np.mean(additive)), clean, higher)),
    }


# ---------------------------------------------------------------------------
# Cohérence train / test (dérive)
# ---------------------------------------------------------------------------
def drift_report(X_train: pd.DataFrame, X_test: pd.DataFrame, profile: dict) -> dict[str, Any]:
    """Test de Kolmogorov-Smirnov (numérique) et du khi-deux (catégoriel), variable par variable."""
    drifted: list[str] = []
    tested = 0
    for col in profile.get("numeric_features", []):
        a = X_train[col].dropna().astype(float)
        b = X_test[col].dropna().astype(float)
        if len(a) < 2 or len(b) < 2:
            continue
        tested += 1
        if stats.ks_2samp(a, b).pvalue < DRIFT_P_VALUE:
            drifted.append(col)
    for col in list(profile.get("categorical_features", [])) + list(profile.get("boolean_features", [])):
        a = X_train[col].astype(object).where(X_train[col].notna(), "__manquant__").astype(str)
        b = X_test[col].astype(object).where(X_test[col].notna(), "__manquant__").astype(str)
        table = pd.concat(
            [a.value_counts().rename("train"), b.value_counts().rename("test")], axis=1
        ).fillna(0)
        if len(table) < 2:
            continue
        tested += 1
        if stats.chi2_contingency(table.to_numpy().T)[1] < DRIFT_P_VALUE:
            drifted.append(col)
    return {
        "method": "KS (numérique), khi-deux (catégoriel) ; contrôle de cohérence train/test",
        "p_value_threshold": DRIFT_P_VALUE,
        "n_features_tested": tested,
        "n_drifted": len(drifted),
        "share_drifted": float(len(drifted) / tested) if tested else 0.0,
        "drifted_features": drifted,
    }


# ---------------------------------------------------------------------------
# Équité (mêmes définitions que Fairlearn : voir tests/test_qa.py)
# ---------------------------------------------------------------------------
def _group_labels(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 10:
        return pd.qcut(s, 4, duplicates="drop").astype(str)  # variable continue : 4 tranches
    return s.astype(object).where(s.notna(), "__manquant__").astype(str)


def fairness_report(
    model, X: pd.DataFrame, y: pd.Series, sensitive: list[str], task_type: str
) -> dict[str, Any] | None:
    """Écarts entre groupes pour chaque colonne sensible. None si aucune n'est déclarée.

    Binaire : parité démographique (écart de taux de prédictions positives), écart des taux
    RÉELS dans les données, excès du modèle (parité moins écart des données) et écart des
    chances égalisées (max des écarts de TPR et de FPR).
    Tous types : écart de la métrique principale entre groupes."""
    if not sensitive:
        return None
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    pred = pd.Series(model.predict(X))
    metric_name, _ = PRIMARY_METRIC[task_type]
    positive = model.classes_[1] if task_type == "binary" else None
    overall = primary_value(y, pred, task_type)

    features: dict[str, Any] = {}
    skipped: list[str] = []
    for feat in sensitive:
        if feat not in X.columns:
            skipped.append(f"{feat} : colonne absente")
            continue
        groups = _group_labels(X[feat])
        sizes = groups.value_counts()
        kept = list(sizes[sizes >= MIN_GROUP_SIZE].index)
        if len(kept) < 2:
            skipped.append(f"{feat} : moins de 2 groupes d'au moins {MIN_GROUP_SIZE} lignes")
            continue
        ignored = {str(g): int(sizes[g]) for g in sizes.index if g not in kept}
        if ignored:  # jamais en silence : les petits groupes écartés sont signalés
            skipped.append(f"{feat} : groupes de moins de {MIN_GROUP_SIZE} lignes ignorés {ignored}")
        rows: dict[str, dict] = {}
        for name in kept:
            m = (groups == name).to_numpy()
            yt, yp = y[m], pred[m]
            row: dict[str, Any] = {"n": int(m.sum()), metric_name: primary_value(yt, yp, task_type)}
            if positive is not None:
                is_pos = yt == positive
                row["base_rate"] = float(is_pos.mean())  # taux RÉEL de positifs dans les données
                row["selection_rate"] = float((yp == positive).mean())
                row["tpr"] = float((yp[is_pos] == positive).mean()) if is_pos.any() else None
                row["fpr"] = float((yp[~is_pos] == positive).mean()) if (~is_pos).any() else None
            rows[str(name)] = row
        detail: dict[str, Any] = {"groups": rows, "ignored_groups": ignored}
        values = [r[metric_name] for r in rows.values()]
        detail["metric_gap"] = float(max(values) - min(values))
        detail["relative_metric_gap"] = float(detail["metric_gap"] / max(abs(overall), 1e-12))
        if positive is not None:
            sel = [r["selection_rate"] for r in rows.values()]
            detail["demographic_parity_difference"] = float(max(sel) - min(sel))
            base_rates = [r["base_rate"] for r in rows.values()]
            detail["base_rate_gap"] = float(max(base_rates) - min(base_rates))
            # excès du modèle : parité mesurée MOINS l'écart déjà présent dans les données
            detail["demographic_parity_excess"] = float(
                detail["demographic_parity_difference"] - detail["base_rate_gap"]
            )
            gaps = []
            for k in ("tpr", "fpr"):
                v = [r[k] for r in rows.values() if r[k] is not None]
                if len(v) >= 2:
                    gaps.append(max(v) - min(v))
            detail["equalized_odds_difference"] = float(max(gaps)) if gaps else None
        features[feat] = detail

    summary: dict[str, float] = {}
    if features:
        summary["max_relative_metric_gap"] = max(d["relative_metric_gap"] for d in features.values())
        if positive is not None:
            summary["max_demographic_parity_difference"] = max(
                d["demographic_parity_difference"] for d in features.values()
            )
            summary["max_demographic_parity_excess"] = max(
                d["demographic_parity_excess"] for d in features.values()
            )
            summary["max_base_rate_gap"] = max(d["base_rate_gap"] for d in features.values())
            eo = [d["equalized_odds_difference"] for d in features.values()
                  if d.get("equalized_odds_difference") is not None]
            if eo:
                summary["max_equalized_odds_difference"] = max(eo)
    return {"features": features, "skipped": skipped, "summary": summary}


def flatten_fairness(report: dict | None) -> dict[str, float] | None:
    """Version « nombres seulement » pour l'état partagé."""
    if report is None:
        return None
    flat = dict(report["summary"])
    for feat, d in report["features"].items():
        for key in ("metric_gap", "relative_metric_gap", "demographic_parity_difference",
                    "demographic_parity_excess", "base_rate_gap", "equalized_odds_difference"):
            if d.get(key) is not None:
                flat[f"{feat}.{key}"] = float(d[key])
    return flat