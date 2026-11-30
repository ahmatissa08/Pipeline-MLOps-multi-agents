"""Modélisation : liste blanche d'algorithmes, candidats, Pipeline, validation croisée.

Le préprocesseur (imputation, encodage, mise à l'échelle) est DANS le Pipeline :
il est appris sur les données d'entraînement uniquement, donc sans fuite vers le test.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.contract import (
    CV_FOLDS,
    PRIMARY_METRIC,
    SEED,
    AgentError,
    Candidate,
    CandidateResult,
    TaskType,
)

# ---------------------------------------------------------------------------
# Liste blanche : seule porte d'entrée pour les propositions (règles OU LLM)
# ---------------------------------------------------------------------------
ALLOWED_ESTIMATORS: dict[str, list[str]] = {
    "binary": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
    "multiclass": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
    "regression": ["ridge", "random_forest", "hist_gradient_boosting"],
}

PARAM_WHITELIST: dict[str, set[str]] = {
    "logistic_regression": {"C", "class_weight"},
    "ridge": {"alpha"},
    "random_forest": {"n_estimators", "max_depth", "min_samples_leaf", "class_weight"},
    "hist_gradient_boosting": {"learning_rate", "max_depth", "max_iter", "max_leaf_nodes"},
}

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "C": (1e-4, 1e3),
    "alpha": (1e-4, 1e3),
    "n_estimators": (10, 500),
    "max_depth": (1, 30),
    "min_samples_leaf": (1, 100),
    "learning_rate": (1e-3, 1.0),
    "max_iter": (10, 500),
    "max_leaf_nodes": (2, 255),
}

MAX_CANDIDATES = 6
_CLASSIFICATION = ("binary", "multiclass")


def validate_candidates(candidates: list[Candidate], task_type: str) -> list[Candidate]:
    """Refuse tout ce qui sort de la liste blanche (noms, paramètres, bornes)."""
    if task_type not in ALLOWED_ESTIMATORS:
        raise AgentError(f"Type de tâche inconnu : {task_type!r}")
    if not candidates:
        raise AgentError("Aucun candidat proposé.")
    if len(candidates) > MAX_CANDIDATES:
        raise AgentError(f"Trop de candidats ({len(candidates)} > {MAX_CANDIDATES}).")
    clean: list[Candidate] = []
    for cand in candidates:
        name = cand.get("name")
        params = dict(cand.get("params") or {})
        if name not in ALLOWED_ESTIMATORS[task_type]:
            raise AgentError(f"Algorithme non autorisé pour {task_type} : {name!r}")
        unknown = set(params) - PARAM_WHITELIST[name]
        if unknown:
            raise AgentError(f"Paramètres non autorisés pour {name} : {sorted(unknown)}")
        for key, value in params.items():
            if key == "class_weight":
                if value not in (None, "balanced"):
                    raise AgentError("class_weight doit valoir None ou 'balanced'.")
                if task_type == "regression" and value is not None:
                    raise AgentError("class_weight n'a pas de sens en régression.")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AgentError(f"Paramètre {key} de {name} : nombre attendu, reçu {value!r}")
            low, high = PARAM_BOUNDS[key]
            if not low <= value <= high:
                raise AgentError(f"Paramètre {key}={value} hors bornes [{low}, {high}].")
        clean.append(
            {"name": name, "params": params, "reason": str(cand.get("reason", ""))}
        )
    return clean


# ---------------------------------------------------------------------------
# Proposition de candidats à base de règles (mode « rules »)
# ---------------------------------------------------------------------------
def propose_candidates(profile: dict, task_type: TaskType) -> list[Candidate]:
    clf = task_type in _CLASSIFICATION
    n_rows = int(profile.get("n_rows", 0))
    imbalance = float((profile.get("target_info") or {}).get("imbalance_ratio") or 1.0)
    balanced = clf and imbalance >= 3.0
    note = (
        f" ; classes déséquilibrées (rapport {imbalance:.1f}) : pondération équilibrée"
        if balanced
        else ""
    )

    linear_params: dict[str, Any] = {"class_weight": "balanced"} if balanced else {}
    forest_params: dict[str, Any] = {"n_estimators": 100}
    if n_rows < 1000:
        forest_params["min_samples_leaf"] = 2
    if balanced:
        forest_params["class_weight"] = "balanced"
    boosting_params: dict[str, Any] = {"max_depth": 3} if n_rows < 500 else {}

    candidates: list[Candidate] = [
        {
            "name": "logistic_regression" if clf else "ridge",
            "params": linear_params,
            "reason": "modèle linéaire de référence : rapide et interprétable" + note,
        },
        {
            "name": "random_forest",
            "params": forest_params,
            "reason": "forêt aléatoire : robuste, capte les interactions non linéaires" + note,
        },
        {
            "name": "hist_gradient_boosting",
            "params": boosting_params,
            "reason": "gradient boosting par histogrammes : souvent le plus précis sur "
            "données tabulaires"
            + (" ; peu de lignes, profondeur limitée contre le sur-apprentissage" if boosting_params else ""),
        },
    ]
    return validate_candidates(candidates, task_type)


# ---------------------------------------------------------------------------
# Pipeline sklearn
# ---------------------------------------------------------------------------
def make_estimator(name: str, params: dict, task_type: str):
    clf = task_type in _CLASSIFICATION
    p = dict(params)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=SEED, **p)
    if name == "ridge":
        return Ridge(**p)
    if name == "random_forest":
        cls = RandomForestClassifier if clf else RandomForestRegressor
        kw: dict[str, Any] = {"n_estimators": 100, "random_state": SEED, "n_jobs": -1}
        kw.update(p)
        return cls(**kw)
    if name == "hist_gradient_boosting":
        cls = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
        return cls(random_state=SEED, **p)
    raise AgentError(f"Algorithme inconnu : {name!r}")


def ignored_features(profile: dict) -> list[str]:
    """Colonnes que le préprocesseur n'utilise pas (texte libre, dates)."""
    return list(profile.get("text_features", [])) + list(profile.get("datetime_features", []))


def build_pipeline(profile: dict, name: str, params: dict, task_type: str) -> Pipeline:
    numeric = list(profile.get("numeric_features", []))
    categorical = list(profile.get("categorical_features", [])) + list(
        profile.get("boolean_features", [])
    )
    if not numeric and not categorical:
        raise AgentError("Aucune variable exploitable (numérique, catégorielle ou booléenne).")

    linear = name in ("logistic_regression", "ridge")
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if linear:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=0.01,
                max_categories=30,
                sparse_output=False,
            ),
        ),
    ]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(num_steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline(cat_steps), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("model", make_estimator(name, params, task_type))])


# ---------------------------------------------------------------------------
# Validation croisée et sélection
# ---------------------------------------------------------------------------
def cross_validate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    candidates: list[Candidate],
    profile: dict,
) -> tuple[list[CandidateResult], dict[str, str]]:
    """Renvoie (résultats, erreurs par candidat). Échoue si aucun candidat n'aboutit."""
    if task_type in _CLASSIFICATION:
        n_splits = min(CV_FOLDS, int(y.value_counts().min()))
        if n_splits < 2:
            raise AgentError("Validation croisée impossible : une classe a moins de 2 exemples.")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        scoring = "f1_macro"
    else:
        cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
        scoring = "neg_root_mean_squared_error"

    results: list[CandidateResult] = []
    errors: dict[str, str] = {}
    for cand in candidates:
        start = time.perf_counter()
        try:
            pipe = build_pipeline(profile, cand["name"], cand["params"], task_type)
            scores = cross_validate(
                pipe, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
            )["test_score"]
        except Exception as exc:  # noqa: BLE001 - un candidat en échec ne stoppe pas les autres
            errors[cand["name"]] = f"{type(exc).__name__}: {exc}"
            continue
        values = -scores if scoring.startswith("neg_") else scores
        results.append(
            {
                "name": cand["name"],
                "params": cand["params"],
                "cv_mean": float(np.mean(values)),
                "cv_std": float(np.std(values)),
                "fit_seconds": round(time.perf_counter() - start, 2),
            }
        )
    if not results:
        raise AgentError(f"Aucun candidat n'a pu être évalué : {errors}")
    return results, errors


def select_best(results: list[CandidateResult], task_type: str) -> CandidateResult:
    """Meilleure métrique principale ; à égalité, le premier candidat (le plus simple)."""
    _, higher_is_better = PRIMARY_METRIC[task_type]
    best = results[0]
    for r in results[1:]:
        better = r["cv_mean"] > best["cv_mean"] if higher_is_better else r["cv_mean"] < best["cv_mean"]
        if better:
            best = r
    return best


def train_final(
    X_train: pd.DataFrame, y_train: pd.Series, task_type: str, best: dict, profile: dict
) -> Pipeline:
    pipe = build_pipeline(profile, best["name"], best["params"], task_type)
    pipe.fit(X_train, y_train)
    return pipe