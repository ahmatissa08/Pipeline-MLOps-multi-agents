"""Tests de core/qa.py et core/gate.py (aucun accès réseau).

Lancer : python -m pytest tests/test_qa.py -v
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_wine

from core.contract import AgentError
from core.gate import evaluate_gate
from core.modeling import propose_candidates, train_final
from core.profiling import profile_dataframe
from core.qa import (
    MIN_GROUP_SIZE,
    drift_report,
    dummy_metrics,
    evaluate_model,
    fairness_report,
    flatten_fairness,
    relative_gain,
    robustness_check,
)
from core.split import split_data


def _wine():
    df = load_wine(as_frame=True).frame
    profile = profile_dataframe(df, "target")
    X_tr, X_te, y_tr, y_te = split_data(df, "target", "multiclass")
    model = train_final(X_tr, y_tr, "multiclass", {"name": "logistic_regression", "params": {}}, profile)
    return model, X_tr, X_te, y_tr, y_te, profile


def _diabetes():
    df = load_diabetes(as_frame=True).frame
    profile = profile_dataframe(df, "target")
    X_tr, X_te, y_tr, y_te = split_data(df, "target", "regression")
    model = train_final(X_tr, y_tr, "regression", {"name": "ridge", "params": {}}, profile)
    return model, X_tr, X_te, y_tr, y_te, profile


# --- métriques et modèle trivial ------------------------------------------------
def test_le_modele_bat_le_modele_trivial_en_classification_et_regression():
    model, X_tr, X_te, y_tr, y_te, _ = _wine()
    m, d = evaluate_model(model, X_te, y_te, "multiclass"), dummy_metrics(X_tr, y_tr, X_te, y_te, "multiclass")
    assert m["f1_macro"] > d["f1_macro"] and "roc_auc_ovr" in m
    model, X_tr, X_te, y_tr, y_te, _ = _diabetes()
    m, d = evaluate_model(model, X_te, y_te, "regression"), dummy_metrics(X_tr, y_tr, X_te, y_te, "regression")
    assert m["rmse"] < d["rmse"] and set(m) == {"rmse", "mae", "r2"}


def test_gain_relatif_respecte_le_sens_de_la_metrique():
    assert relative_gain(0.9, 0.6, higher_is_better=True) == pytest.approx(0.5)
    assert relative_gain(50, 100, higher_is_better=False) == pytest.approx(0.5)
    assert relative_gain(0.6, 0.9, higher_is_better=True) < 0
    assert relative_gain(150, 100, higher_is_better=False) < 0


# --- robustesse -------------------------------------------------------------------
def test_robustesse_deterministe_et_perte_coherente_avec_les_metriques():
    model, _, X_te, _, y_te, profile = _wine()
    a = robustness_check(model, X_te, y_te, "multiclass", profile["numeric_features"])
    b = robustness_check(model, X_te, y_te, "multiclass", profile["numeric_features"])
    assert a == b  # même graine, même résultat
    # sur un petit jeu, le bruit peut par hasard AMÉLIORER la métrique : la perte est alors négative
    assert a["relative_drop"] == pytest.approx((a["metric_clean"] - a["metric_noisy"]) / a["metric_clean"])


def test_robustesse_regression_une_degradation_augmente_le_rmse():
    model, _, X_te, _, y_te, profile = _diabetes()
    r = robustness_check(model, X_te, y_te, "regression", profile["numeric_features"])
    assert r["metric_noisy"] >= r["metric_clean"] and r["relative_drop"] >= 0


def test_robustesse_sans_variable_numerique_renvoie_none():
    model, _, X_te, _, y_te, _ = _wine()
    assert robustness_check(model, X_te, y_te, "multiclass", []) is None


def test_bruit_multiplicatif_epargne_les_variables_a_valeur_dominante():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(0)
    n = 4000
    gain = np.where(rng.random(n) < 0.9, 0.0, rng.uniform(1000, 20000, n))  # 90 % de zéros
    age = rng.integers(20, 70, n).astype(float)
    y = pd.Series(np.where((gain > 0) | (age > 60), "oui", "non"))
    X = pd.DataFrame({"gain": gain, "age": age})
    model = Pipeline([("m", LogisticRegression(max_iter=2000))]).fit(X, y)
    r = robustness_check(model, X, y, "binary", ["gain", "age"])
    assert r["multiplicative_features"] == ["gain"]
    assert r["relative_drop_additive"] > 0.05 > r["relative_drop"]  # l'artefact additif disparaît


def test_variable_sans_valeur_dominante_garde_le_bruit_additif():
    model, _, X_te, _, y_te, profile = _wine()
    r = robustness_check(model, X_te, y_te, "multiclass", profile["numeric_features"])
    assert r["multiplicative_features"] == [] and r["relative_drop"] == pytest.approx(r["relative_drop_additive"])


# --- dérive -------------------------------------------------------------------------
def test_derive_nulle_sur_decoupage_aleatoire_et_detectee_si_decalage():
    _, X_tr, X_te, _, _, profile = _wine()
    assert drift_report(X_tr, X_te, profile)["share_drifted"] <= 0.2
    shifted = X_te.copy()
    shifted["alcohol"] = shifted["alcohol"] + 5.0
    rep = drift_report(X_tr, shifted, profile)
    assert "alcohol" in rep["drifted_features"]


# --- équité -------------------------------------------------------------------------
class _Fixe:
    """Faux modèle binaire aux prédictions imposées, pour des chiffres connus à la main."""
    classes_ = np.array(["non", "oui"])

    def __init__(self, pred):
        self._pred = pred

    def predict(self, X):
        return np.array(self._pred)


def test_equite_chiffres_connus_a_la_main():
    n = 200
    X = pd.DataFrame({"sexe": ["H"] * n + ["F"] * n})
    y = pd.Series(["oui"] * 100 + ["non"] * 100 + ["oui"] * 100 + ["non"] * 100)
    # H : 80 oui prédits sur 100 vrais oui (TPR 0.8), 40 sur 100 vrais non (FPR 0.4) -> sélection 0.6
    # F : 20 sur 100 (TPR 0.2), 0 sur 100 (FPR 0.0) -> sélection 0.1
    pred = (["oui"] * 80 + ["non"] * 20 + ["oui"] * 40 + ["non"] * 60
            + ["oui"] * 20 + ["non"] * 80 + ["non"] * 100)
    rep = fairness_report(_Fixe(pred), X, y, ["sexe"], "binary")
    d = rep["features"]["sexe"]
    assert d["demographic_parity_difference"] == pytest.approx(0.5)
    assert d["equalized_odds_difference"] == pytest.approx(0.6)  # max(|0.8-0.2|, |0.4-0.0|)
    assert d["base_rate_gap"] == pytest.approx(0.0)  # 50 % de « oui » réels dans chaque groupe
    assert d["demographic_parity_excess"] == pytest.approx(0.5)  # tout l'écart vient du modèle
    flat = flatten_fairness(rep)
    assert flat["max_demographic_parity_difference"] == pytest.approx(0.5)
    assert all(isinstance(v, float) for v in flat.values())


def test_equite_identique_a_fairlearn_si_installe():
    fl = pytest.importorskip("fairlearn.metrics")
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c"], n)})
    y = pd.Series(rng.choice(["non", "oui"], n))
    pred = pd.Series(rng.choice(["non", "oui"], n, p=[0.4, 0.6]))
    d = fairness_report(_Fixe(pred.to_numpy()), X, y, ["g"], "binary")["features"]["g"]
    dp = fl.demographic_parity_difference(y == "oui", pred == "oui", sensitive_features=X["g"])
    eo = fl.equalized_odds_difference(y == "oui", pred == "oui", sensitive_features=X["g"])
    assert d["demographic_parity_difference"] == pytest.approx(dp)
    assert d["equalized_odds_difference"] == pytest.approx(eo)


def test_equite_sans_colonne_sensible_est_none_et_petits_groupes_ignores():
    model, _, X_te, _, y_te, _ = _wine()
    assert fairness_report(model, X_te, y_te, [], "multiclass") is None
    X = pd.DataFrame({"g": ["a"] * 200 + ["b"] * (MIN_GROUP_SIZE - 1)})
    y = pd.Series(["non"] * (200 + MIN_GROUP_SIZE - 1))
    rep = fairness_report(_Fixe(["non"] * (200 + MIN_GROUP_SIZE - 1)), X, y, ["g"], "binary")
    assert rep["features"] == {} and rep["skipped"] and rep["summary"] == {}


def test_equite_variable_continue_decoupee_en_tranches():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.integers(18, 80, 1200)})
    y = pd.Series(rng.choice(["non", "oui"], 1200))
    rep = fairness_report(_Fixe(rng.choice(["non", "oui"], 1200)), X, y, ["age"], "binary")
    assert 2 <= len(rep["features"]["age"]["groups"]) <= 4


def test_modele_qui_reproduit_l_ecart_des_donnees_a_un_exces_nul():
    n = 400
    X = pd.DataFrame({"g": ["a"] * n + ["b"] * n})
    y = pd.Series(["oui"] * 200 + ["non"] * 200 + ["oui"] * 80 + ["non"] * 320)  # taux réels 0.5 et 0.2
    rep = fairness_report(_Fixe(y.to_numpy()), X, y, ["g"], "binary")  # modèle parfait
    d = rep["features"]["g"]
    assert d["demographic_parity_difference"] == pytest.approx(0.3)
    assert d["base_rate_gap"] == pytest.approx(0.3) and d["demographic_parity_excess"] == pytest.approx(0.0)


# --- quality gate ---------------------------------------------------------------------
CFG = {
    "classification": {
        "min_gain_over_dummy": 0.10, "max_regression_vs_production": 0.02,
        "max_metric_drop_under_noise": 0.05, "max_drifted_share": 0.30,
        "fairness": {"max_demographic_parity_excess": 0.05,
                     "max_equalized_odds_difference": 0.30, "max_relative_metric_gap": 0.25},
    },
    "regression": {
        "min_gain_over_dummy": 0.10, "max_regression_vs_production": 0.05,
        "max_metric_drop_under_noise": 0.10, "max_drifted_share": 0.30,
        "fairness": {"max_relative_metric_gap": 0.25},
    },
}


def _qa(**over):
    qa = {
        "metrics": {"f1_macro": 0.80}, "dummy_metrics": {"f1_macro": 0.45},
        "production_metrics": None, "production_status": "none",
        "robustness": {"relative_drop": 0.01},
        "drift": {"n_drifted": 0, "n_features_tested": 10, "share_drifted": 0.0},
        "fairness": None,
    }
    qa.update(over)
    return qa


def test_gate_promeut_quand_tout_est_bon():
    g = evaluate_gate(_qa(), CFG, "binary")
    assert g["decision"] == "promote" and all(g["checks"].values())


@pytest.mark.parametrize(
    "over, check",
    [
        ({"metrics": {"f1_macro": 0.46}}, "beats_dummy"),
        ({"robustness": {"relative_drop": 0.20}}, "robust_to_noise"),
        ({"drift": {"n_drifted": 8, "n_features_tested": 10, "share_drifted": 0.8}}, "no_drift"),
        ({"production_status": "compared", "production_metrics": {"f1_macro": 0.90}},
         "no_regression_vs_production"),
        ({"production_status": "erreur : KeyError"}, "no_regression_vs_production"),
        ({"fairness": {"max_demographic_parity_excess": 0.12, "max_equalized_odds_difference": 0.10}}, "fairness"),
        ({"fairness": {"max_demographic_parity_excess": 0.01, "max_equalized_odds_difference": 0.55}}, "fairness"),
        ({"fairness": {"max_demographic_parity_difference": 0.10}}, "fairness"),  # ancien rapport : refusé
        ({"fairness": {}}, "fairness"),
    ],
)
def test_gate_rejette_sur_chaque_critere(over, check):
    g = evaluate_gate(_qa(**over), CFG, "binary")
    assert g["decision"] == "reject" and g["checks"][check] is False
    assert sum(not ok for ok in g["checks"].values()) == 1  # un seul critère en cause


def test_gate_production_equivalente_ou_meilleure_passe():
    ok = evaluate_gate(_qa(production_status="compared", production_metrics={"f1_macro": 0.805}), CFG, "binary")
    assert ok["checks"]["no_regression_vs_production"] is True
    better = evaluate_gate(_qa(production_status="compared", production_metrics={"f1_macro": 0.70}), CFG, "binary")
    assert better["checks"]["no_regression_vs_production"] is True


def test_gate_regression_plus_petit_est_meilleur():
    qa = _qa(metrics={"rmse": 50.0}, dummy_metrics={"rmse": 72.0})
    assert evaluate_gate(qa, CFG, "regression")["checks"]["beats_dummy"] is True  # -30 %
    qa = _qa(metrics={"rmse": 70.0}, dummy_metrics={"rmse": 72.0})
    assert evaluate_gate(qa, CFG, "regression")["checks"]["beats_dummy"] is False  # -3 %
    qa = _qa(metrics={"rmse": 60.0}, dummy_metrics={"rmse": 72.0},
             production_status="compared", production_metrics={"rmse": 50.0})
    assert evaluate_gate(qa, CFG, "regression")["checks"]["no_regression_vs_production"] is False  # +20 %


def test_gate_multiclasse_utilise_l_ecart_relatif_de_metrique():
    g = evaluate_gate(_qa(fairness={"max_relative_metric_gap": 0.40}), CFG, "multiclass")
    assert g["checks"]["fairness"] is False


def test_gate_configuration_incomplete_refusee():
    with pytest.raises(AgentError):
        evaluate_gate(_qa(), {"regression": CFG["regression"]}, "binary")


def test_gate_juge_l_exces_et_affiche_les_deux_chiffres():
    fair = {"max_demographic_parity_excess": 0.004, "max_equalized_odds_difference": 0.2,
            "race.demographic_parity_excess": 0.004, "race.demographic_parity_difference": 0.213,
            "race.base_rate_gap": 0.209}
    g = evaluate_gate(_qa(fairness=fair), CFG, "binary")
    assert g["checks"]["fairness"] is True
    line = [r for r in g["reasons"] if "équité" in r][0]
    assert "0.213" in line and "0.209" in line and "race" in line


def test_petits_groupes_ecartes_sont_signales_jamais_en_silence():
    X = pd.DataFrame({"g": ["a"] * 300 + ["b"] * 300 + ["rare"] * 40})
    y = pd.Series(["oui", "non"] * 320)
    rep = fairness_report(_Fixe(y.to_numpy()), X, y, ["g"], "binary")
    assert set(rep["features"]["g"]["groups"]) == {"a", "b"}
    assert rep["features"]["g"]["ignored_groups"] == {"rare": 40}
    assert any("rare" in note for note in rep["skipped"])