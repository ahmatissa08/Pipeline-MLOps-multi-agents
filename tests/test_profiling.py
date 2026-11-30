"""Tests de core/profiling.py (aucun accès réseau).

Lancer : python -m pytest tests/test_profiling.py -v
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_wine

from core.contract import AgentError
from core.profiling import (
    clean_dataframe,
    compute_hash,
    detect_task,
    profile_dataframe,
)


# --- détection de la tâche --------------------------------------------------
def test_wine_entier_trois_valeurs_est_multiclasse_avec_avertissement():
    y = load_wine(as_frame=True).frame["target"]
    task, warnings = detect_task(y)
    assert task == "multiclass"
    assert warnings  # cas ambigu signalé, jamais tranché en silence


def test_diabetes_est_une_regression():
    y = load_diabetes(as_frame=True).frame["target"]
    task, _ = detect_task(y)
    assert task == "regression"


def test_cible_texte_deux_valeurs_est_binaire():
    y = pd.Series(["<=50K", ">50K"] * 50)
    assert detect_task(y)[0] == "binary"


def test_cible_booleenne_est_binaire():
    assert detect_task(pd.Series([True, False] * 20))[0] == "binary"


def test_cible_decimale_est_une_regression():
    y = pd.Series(np.random.default_rng(0).normal(size=100))
    assert detect_task(y)[0] == "regression"


def test_cible_identifiant_est_refusee():
    with pytest.raises(AgentError):
        detect_task(pd.Series([f"id{i}" for i in range(50)]))


def test_cible_constante_est_refusee():
    with pytest.raises(AgentError):
        detect_task(pd.Series([1] * 30))


def test_tache_declaree_incoherente_est_refusee():
    with pytest.raises(AgentError):
        detect_task(pd.Series(["a", "b"] * 20), declared="regression")
    with pytest.raises(AgentError):
        detect_task(pd.Series([0, 1, 2] * 20), declared="binary")


def test_tache_declaree_forcee_pour_cible_entiere():
    y = load_wine(as_frame=True).frame["target"]
    task, warnings = detect_task(y, declared="regression")
    assert task == "regression" and not warnings


# --- nettoyage ---------------------------------------------------------------
def _jeu_sale() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame(
        {
            "id": range(n),  # identifiant
            "constante": ["x"] * n,
            "age": rng.integers(18, 70, n).astype(float),
            "ville": rng.choice(["Casa", "Rabat", "?", " Fès "], n),
            "quasi_vide": [np.nan] * 50 + [1.0] * 10,
            "montant": rng.normal(100, 10, n),
            "y": rng.choice(["oui", "non"], n),
        }
    )
    df.loc[3, "age"] = np.inf
    df.loc[5, "y"] = np.nan
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)  # 2 doublons
    return df


def test_nettoyage_supprime_le_superflu_et_documente():
    clean, rep = clean_dataframe(_jeu_sale(), "y")
    assert "id" not in clean and "constante" not in clean and "quasi_vide" not in clean
    assert set(rep["columns_dropped"]) == {"id", "constante", "quasi_vide"}
    assert rep["duplicates_dropped"] == 2
    assert rep["rows_dropped_missing_target"] == 1
    assert rep["infinite_values_set_to_missing"] == 1
    assert rep["blank_values_set_to_missing"] > 0  # les "?"
    assert "Fès" in set(clean["ville"].dropna())  # espaces retirés
    assert not np.isinf(clean["age"].astype(float)).any()


def test_nettoyage_garde_les_valeurs_manquantes_pour_le_pipeline():
    clean, _ = clean_dataframe(_jeu_sale(), "y")
    assert clean["ville"].isna().any()  # pas d'imputation ici : évite la fuite


def test_colonne_protegee_jamais_supprimee():
    df = _jeu_sale()
    df["sexe"] = "F"  # constante mais sensible
    clean, rep = clean_dataframe(df, "y", protected=["sexe"])
    assert "sexe" in clean and rep["warnings"]


def test_conversion_numerique_stricte():
    df = pd.DataFrame({"a": ["1", "2", "?", "4"] * 10, "b": ["1", "x"] * 20, "y": [0, 1] * 20})
    clean, rep = clean_dataframe(df, "y")
    assert "a" in rep["converted_to_numeric"] and "b" not in rep["converted_to_numeric"]
    assert pd.api.types.is_numeric_dtype(clean["a"])


def test_cible_absente_leve_une_erreur():
    with pytest.raises(AgentError):
        clean_dataframe(pd.DataFrame({"a": [1, 2]}), "y")


# --- profil et empreinte -----------------------------------------------------
def test_profil_wine():
    df = load_wine(as_frame=True).frame
    p = profile_dataframe(df, "target")
    assert p["n_rows"] == 178 and p["n_features"] == 13
    assert len(p["numeric_features"]) == 13
    assert set(p["target_info"]["distribution"]) == {"0", "1", "2"}


def test_profil_est_serialisable_en_json():
    import json

    json.dumps(profile_dataframe(load_diabetes(as_frame=True).frame, "target"))


def test_empreinte_deterministe_et_sensible_aux_donnees():
    df = load_wine(as_frame=True).frame
    assert compute_hash(df) == compute_hash(df.copy())
    modif = df.copy()
    modif.iloc[0, 0] += 1
    assert compute_hash(df) != compute_hash(modif)
    assert compute_hash(df).startswith("sha256:")