"""Tests de core/modeling.py et core/canonical.py (aucun accès réseau).

Lancer : python -m pytest tests/test_modeling.py -v
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_wine

from core.canonical import hash_bytes, parse_clean_csv, to_canonical_csv_bytes
from core.contract import AgentError
from core.modeling import (
    ALLOWED_ESTIMATORS,
    build_pipeline,
    cross_validate_candidates,
    propose_candidates,
    select_best,
    train_final,
    validate_candidates,
)
from core.profiling import clean_dataframe, compute_hash, profile_dataframe
from core.split import split_data


# --- candidats et liste blanche ----------------------------------------------
def _profile(n_rows=1000, imbalance=1.0):
    return {"n_rows": n_rows, "target_info": {"imbalance_ratio": imbalance}}


def test_classes_desequilibrees_ponderees():
    cands = propose_candidates(_profile(5000, 3.2), "binary")
    assert [c["name"] for c in cands] == ALLOWED_ESTIMATORS["binary"]
    assert cands[0]["params"]["class_weight"] == "balanced"
    assert cands[1]["params"]["class_weight"] == "balanced"
    assert "class_weight" not in cands[2]["params"]


def test_regression_sans_class_weight():
    cands = propose_candidates(_profile(), "regression")
    assert [c["name"] for c in cands] == ["ridge", "random_forest", "hist_gradient_boosting"]
    assert all("class_weight" not in c["params"] for c in cands)


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "xgboost", "params": {}},
        {"name": "random_forest", "params": {"n_jobs": 99}},
        {"name": "random_forest", "params": {"n_estimators": 100000}},
        {"name": "random_forest", "params": {"n_estimators": "beaucoup"}},
        {"name": "random_forest", "params": {"n_estimators": True}},
        {"name": "logistic_regression", "params": {"class_weight": "autre"}},
    ],
)
def test_liste_blanche_refuse(bad):
    with pytest.raises(AgentError):
        validate_candidates([bad], "binary")


def test_liste_blanche_refuse_class_weight_en_regression_et_trop_de_candidats():
    with pytest.raises(AgentError):
        validate_candidates(
            [{"name": "random_forest", "params": {"class_weight": "balanced"}}], "regression"
        )
    with pytest.raises(AgentError):
        validate_candidates([{"name": "ridge", "params": {}}] * 7, "regression")


# --- pipeline et validation croisée -------------------------------------------
def test_pipeline_wine_apprend():
    df = load_wine(as_frame=True).frame
    profile = profile_dataframe(df, "target")
    X_tr, X_te, y_tr, y_te = split_data(df, "target", "multiclass")
    best = {"name": "logistic_regression", "params": {}}
    model = train_final(X_tr, y_tr, "multiclass", best, profile)
    assert (model.predict(X_te) == y_te).mean() > 0.85


def _jeu_mixte() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "x": x,
            "ville": rng.choice(["Casa", "Rabat", "Fès", None], n),
            "actif": rng.choice([True, False], n),
            "y": np.where(x + rng.normal(scale=0.5, size=n) > 0, "oui", "non"),
        }
    )
    df.loc[rng.choice(n, 30, replace=False), "x"] = np.nan
    return df


def test_validation_croisee_gere_manquants_categories_et_booleens():
    clean, _ = clean_dataframe(_jeu_mixte(), "y")
    clean = parse_clean_csv(to_canonical_csv_bytes(clean))
    profile = profile_dataframe(clean, "y")
    X_tr, _, y_tr, _ = split_data(clean, "y", "binary")
    results, errors = cross_validate_candidates(
        X_tr, y_tr, "binary", propose_candidates(profile, "binary"), profile
    )
    assert len(results) == 3 and not errors
    assert all(0.5 < r["cv_mean"] <= 1 for r in results)
    assert select_best(results, "binary") in results


def test_regression_rmse_positif_et_plus_petit_est_meilleur():
    df = load_diabetes(as_frame=True).frame
    profile = profile_dataframe(df, "target")
    X_tr, _, y_tr, _ = split_data(df, "target", "regression")
    results, _ = cross_validate_candidates(
        X_tr, y_tr, "regression", propose_candidates(profile, "regression"), profile
    )
    assert all(r["cv_mean"] > 0 for r in results)
    best = select_best(results, "regression")
    assert best["cv_mean"] == min(r["cv_mean"] for r in results)


def test_validation_croisee_classe_trop_rare_refusee():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series(["a"] * 9 + ["b"])
    with pytest.raises(AgentError):
        cross_validate_candidates(X, y, "binary", propose_candidates(_profile(10), "binary"),
                                  {"numeric_features": ["a"]})


def test_pipeline_sans_variable_exploitable_refuse():
    with pytest.raises(AgentError):
        build_pipeline({}, "ridge", {}, "regression")


def test_reproductible_meme_graine_memes_scores():
    df = load_wine(as_frame=True).frame
    profile = profile_dataframe(df, "target")
    X_tr, _, y_tr, _ = split_data(df, "target", "multiclass")
    cands = propose_candidates(profile, "multiclass")[:2]
    a, _ = cross_validate_candidates(X_tr, y_tr, "multiclass", cands, profile)
    b, _ = cross_validate_candidates(X_tr, y_tr, "multiclass", cands, profile)
    assert [r["cv_mean"] for r in a] == [r["cv_mean"] for r in b]


# --- format canonique -----------------------------------------------------------
def test_hash_canonique_egal_a_compute_hash():
    df = load_wine(as_frame=True).frame
    assert hash_bytes(to_canonical_csv_bytes(df)) == compute_hash(df)


def test_relecture_distingue_manquant_et_texte_NA():
    df = pd.DataFrame({"a": ["NA", None, "None", "x"], "b": [1.0, np.nan, 3.0, 4.0]})
    back = parse_clean_csv(to_canonical_csv_bytes(df))
    assert back["a"].tolist()[0] == "NA" and back["a"].tolist()[2] == "None"
    assert pd.isna(back["a"][1]) and pd.isna(back["b"][1])