"""Profilage, détection du type de tâche, nettoyage et empreinte des datasets.

Fonctions pures (aucun accès réseau) : testables sans MinIO.
Le nettoyage ne fait QUE des opérations sans fuite d'information (doublons,
colonnes constantes ou identifiant, valeurs invalides). L'imputation et
l'encodage se font plus tard, dans le Pipeline scikit-learn (Agent Training).
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.contract import AgentError, TaskType

# --- Seuils (à citer dans le rapport) ---------------------------------------
MAX_MISSING_RATIO = 0.60  # au-delà, la colonne est supprimée
ID_UNIQUE_RATIO = 0.95  # colonnes texte quasi toutes distinctes = identifiant
MIN_ROWS_ID_CHECK = 20  # pas de détection d'identifiant sur de très petits jeux
HIGH_CARDINALITY = 50  # catégorielle à plus de 50 valeurs : signalée
INT_TARGET_MAX_CLASSES = 10  # cible entière jusqu'à 10 valeurs : classification
MAX_CLASSES_WARN = 20  # au-delà, une cible textuelle est suspecte
MISSING_TOKENS = {"", "?"}  # en plus de ceux que pandas reconnaît déjà
MAX_DUPLICATE_SHARE = 0.10  # au-delà, les lignes identiques sont des observations répétées : conservées


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _to_python(obj: Any) -> Any:
    """Convertit récursivement les types numpy/NaN en types JSON natifs."""
    if isinstance(obj, dict):
        return {str(k): _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    return obj


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _is_integer_valued(s: pd.Series) -> bool:
    values = s.dropna().astype(float)
    values = values[np.isfinite(values)]
    return bool(len(values) and np.all(np.mod(values, 1) == 0))


def column_kind(s: pd.Series) -> str:
    """numeric | categorical | boolean | datetime | text."""
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    non_null = s.dropna()
    if len(non_null) and non_null.astype(str).str.len().mean() > 50:
        if s.nunique() > 0.5 * len(non_null):
            return "text"
    return "categorical"


# ---------------------------------------------------------------------------
# Profilage
# ---------------------------------------------------------------------------
def profile_dataframe(df: pd.DataFrame, target: str) -> dict:
    """Types, manquants, cardinalité, doublons, valeurs extrêmes, cible."""
    if target not in df.columns:
        raise AgentError(f"Colonne cible absente du dataset : {target!r}")

    features = [c for c in df.columns if c != target]
    kinds: dict[str, list[str]] = {
        k: [] for k in ("numeric", "categorical", "boolean", "datetime", "text")
    }
    columns: dict[str, dict] = {}
    for col in features:
        s = df[col]
        kind = column_kind(s)
        kinds[kind].append(col)
        n_missing = int(s.isna().sum())
        columns[col] = {
            "kind": kind,
            "dtype": str(s.dtype),
            "n_missing": n_missing,
            "pct_missing": round(100 * n_missing / max(len(df), 1), 2),
            "n_unique": int(s.nunique(dropna=True)),
        }

    # Valeurs extrêmes (méthode de l'écart interquartile) : signalées, pas supprimées
    outliers: dict[str, dict] = {}
    for col in kinds["numeric"]:
        s = df[col].dropna().astype(float)
        s = s[np.isfinite(s)]
        if len(s) < 4:
            continue
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if count:
            outliers[col] = {"count": count, "pct": round(100 * count / len(s), 2)}

    y = df[target]
    target_info: dict[str, Any] = {
        "dtype": str(y.dtype),
        "n_unique": int(y.nunique(dropna=True)),
        "n_missing": int(y.isna().sum()),
        "distribution": None,
        "imbalance_ratio": None,
        "stats": None,
    }
    if target_info["n_unique"] <= MAX_CLASSES_WARN:
        counts = y.value_counts()
        target_info["distribution"] = {
            str(k): round(float(v) / max(len(y), 1), 4) for k, v in counts.items()
        }
        if len(counts) >= 2 and counts.min() > 0:
            target_info["imbalance_ratio"] = round(float(counts.max() / counts.min()), 2)
    elif _is_numeric(y):
        d = y.describe()
        target_info["stats"] = {
            k: float(d[k]) for k in ("mean", "std", "min", "50%", "max")
        }

    profile = {
        "n_rows": int(len(df)),
        "n_features": len(features),
        "target": target,
        "target_info": target_info,
        "numeric_features": kinds["numeric"],
        "categorical_features": kinds["categorical"],
        "boolean_features": kinds["boolean"],
        "datetime_features": kinds["datetime"],
        "text_features": kinds["text"],
        "high_cardinality_features": [
            c for c in kinds["categorical"] if columns[c]["n_unique"] > HIGH_CARDINALITY
        ],
        "columns": columns,
        "outliers": outliers,
        "duplicates": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
    }
    return _to_python(profile)


# ---------------------------------------------------------------------------
# Détection du type de tâche
# ---------------------------------------------------------------------------
def detect_task(y: pd.Series, declared: str = "auto") -> tuple[TaskType, list[str]]:
    """Renvoie (type de tâche, avertissements). Les cas ambigus sont signalés."""
    warnings: list[str] = []
    y = y.dropna()
    n = len(y)
    if n == 0:
        raise AgentError("La colonne cible est vide.")
    n_unique = int(y.nunique())
    if n_unique < 2:
        raise AgentError("La cible n'a qu'une seule valeur : impossible d'apprendre.")
    numeric = _is_numeric(y)

    # --- tâche déclarée dans dataset.yaml : on vérifie qu'elle est cohérente
    if declared in ("binary", "multiclass", "regression", "classification"):
        if declared == "classification":
            declared = "binary" if n_unique == 2 else "multiclass"
        if declared == "regression" and not numeric:
            raise AgentError("Tâche déclarée « regression » mais la cible n'est pas numérique.")
        if declared == "binary" and n_unique != 2:
            raise AgentError(f"Tâche déclarée « binary » mais la cible a {n_unique} valeurs.")
        if declared == "multiclass" and n_unique < 3:
            raise AgentError(f"Tâche déclarée « multiclass » mais la cible a {n_unique} valeurs.")
        return declared, warnings  # type: ignore[return-value]
    if declared != "auto":
        raise AgentError(
            f"Type de tâche inconnu : {declared!r} (auto, binary, multiclass, regression)."
        )

    # --- détection automatique
    if not numeric:  # texte, booléen, catégorie
        if n_unique == n:
            raise AgentError(
                "Chaque ligne a une valeur de cible distincte : c'est un identifiant, pas une cible."
            )
        if n_unique == 2:
            return "binary", warnings
        if n_unique > MAX_CLASSES_WARN:
            warnings.append(
                f"Cible textuelle à {n_unique} classes : à vérifier (est-ce bien la colonne à prédire ?)."
            )
        return "multiclass", warnings

    if n_unique == 2:
        return "binary", warnings
    if _is_integer_valued(y):
        if n_unique <= INT_TARGET_MAX_CLASSES:
            warnings.append(
                f"Cible entière à {n_unique} valeurs : interprétée comme une classification "
                "multiclasse. Si c'est une grandeur à prédire, déclarez task: regression "
                "dans dataset.yaml."
            )
            return "multiclass", warnings
        if n_unique <= MAX_CLASSES_WARN:
            warnings.append(
                f"Cible entière à {n_unique} valeurs : interprétée comme une régression. "
                "S'il s'agit de classes, déclarez task: multiclass dans dataset.yaml."
            )
        return "regression", warnings
    if n_unique <= INT_TARGET_MAX_CLASSES:
        warnings.append(
            f"Cible décimale à {n_unique} valeurs distinctes seulement : interprétée comme "
            "une régression. S'il s'agit de classes, déclarez le type dans dataset.yaml."
        )
    return "regression", warnings


# ---------------------------------------------------------------------------
# Nettoyage (sans fuite d'information)
# ---------------------------------------------------------------------------
def _looks_like_id(s: pd.Series) -> bool:
    non_null = int(s.notna().sum())
    if non_null == 0:
        return False
    n_unique = int(s.nunique(dropna=True))
    if _is_numeric(s):
        return _is_integer_valued(s) and n_unique == non_null  # entiers tous distincts
    if pd.api.types.is_bool_dtype(s):
        return False
    return n_unique / non_null >= ID_UNIQUE_RATIO  # texte quasi tout distinct


def clean_dataframe(
    df: pd.DataFrame, target: str, protected: Iterable[str] = (),
    max_duplicate_share: float = MAX_DUPLICATE_SHARE,
) -> tuple[pd.DataFrame, dict]:
    """Nettoie sans fuite. `protected` : colonnes jamais supprimées (ex. sensibles).

    Les doublons exacts ne sont supprimés que s'ils sont rares (au plus `max_duplicate_share` des
    lignes) : au-delà, ce sont des observations répétées (données surtout catégorielles, comptages)
    et les supprimer détruirait l'information de fréquence."""
    if target not in df.columns:
        raise AgentError(f"Colonne cible absente du dataset : {target!r}")
    protected = set(protected) & set(df.columns)
    out = df.copy()
    report: dict[str, Any] = {
        "rows_before": int(len(out)),
        "columns_before": int(out.shape[1]),
    }

    # 1. Normalisation des valeurs invalides
    n_blank = n_inf = 0
    converted: list[str] = []
    for col in list(out.columns):
        s = out[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            out[col] = s
            continue
        if _is_numeric(s):
            inf_mask = np.isinf(s.astype(float))
            n_inf += int(inf_mask.sum())
            out[col] = s.mask(inf_mask)
            continue
        text = s.astype("string").str.strip()
        blank = text.isin(list(MISSING_TOKENS)) & s.notna()
        n_blank += int(blank.sum())
        text = text.mask(blank)
        numeric = pd.to_numeric(text, errors="coerce")
        if text.notna().any() and int(numeric.notna().sum()) == int(text.notna().sum()):
            out[col] = numeric  # conversion stricte : toutes les valeurs sont des nombres
            converted.append(col)
        else:
            out[col] = text.astype(object).where(text.notna(), np.nan)
    report["blank_values_set_to_missing"] = n_blank
    report["infinite_values_set_to_missing"] = n_inf
    report["converted_to_numeric"] = converted
    report["missing_by_column"] = {
        c: int(v) for c, v in out.isna().sum().items() if v > 0
    }

    # 2. Lignes sans valeur de cible : inutilisables
    n0 = len(out)
    out = out[out[target].notna()]
    report["rows_dropped_missing_target"] = int(n0 - len(out))

    # 3. Doublons exacts : supprimés s'ils sont rares (pas de fuite entre train et test)
    warnings: list[str] = []
    dup = out.duplicated()
    report["duplicates_found"] = int(dup.sum())
    if len(out) and float(dup.mean()) <= max_duplicate_share:
        report["duplicates_dropped"] = int(dup.sum())
        out = out[~dup].reset_index(drop=True)
    else:
        report["duplicates_dropped"] = 0
        out = out.reset_index(drop=True)
        warnings.append(
            f"{int(dup.sum())} lignes identiques sur {len(out)} ({float(dup.mean()):.0%}) : trop "
            "nombreuses pour être des erreurs, elles sont conservées comme observations répétées ; "
            "l'évaluation peut être optimiste si les mêmes lignes se retrouvent en entraînement et en test."
        )
    if len(out) == 0:
        raise AgentError("Plus aucune ligne exploitable après nettoyage.")

    # 4. Colonnes inutilisables
    dropped: dict[str, str] = {}
    n = len(out)
    for col in out.columns:
        if col == target:
            continue
        s = out[col]
        if col in protected:
            if s.nunique(dropna=True) <= 1:
                warnings.append(f"Colonne sensible {col!r} constante : test d'équité sans effet.")
            continue
        if s.nunique(dropna=True) <= 1:
            dropped[col] = "constante"
        elif s.isna().mean() > MAX_MISSING_RATIO:
            dropped[col] = f"plus de {int(MAX_MISSING_RATIO * 100)} % de valeurs manquantes"
        elif n >= MIN_ROWS_ID_CHECK and _looks_like_id(s):
            dropped[col] = "identifiant ou texte libre (valeurs quasi toutes distinctes)"
    out = out.drop(columns=list(dropped))

    report["columns_dropped"] = dropped
    report["rows_after"] = int(len(out))
    report["columns_after"] = int(out.shape[1])
    report["warnings"] = warnings
    return out, _to_python(report)


# ---------------------------------------------------------------------------
# Versionnement
# ---------------------------------------------------------------------------
def compute_hash(df: pd.DataFrame) -> str:
    """Empreinte SHA-256 du CSV canonique : même données = même empreinte."""
    payload = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()