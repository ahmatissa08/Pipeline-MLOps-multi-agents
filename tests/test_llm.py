"""Tests du mode LLM, sans réseau."""
import json

import pytest

from core.contract import AgentError
from core.llm import build_prompt, build_summary, parse_response
from core.modeling import validate_candidates
from agents.training_agent import _propose
from core.llm import propose_with_llm

# Canari : faux nom de colonne qui ressemble à une instruction. On vérifie qu'il n'apparaît
# jamais dans ce qui est envoyé au LLM (protection contre l'injection de prompt par les
# noms de colonnes d'un dataset non fiable).
PIEGE = "NOM_DE_COLONNE_PIEGE"

# "LIBELLE_SECRET" joue le même rôle pour les libellés de la cible (ex. "<=50K").
PROFIL = {
    "n_rows": 5000,
    "numeric_features": ["age", PIEGE],
    "categorical_features": ["ville"],
    "target_info": {"imbalance_ratio": 3.2, "distribution": {"LIBELLE_SECRET": 0.8}},
    "columns": {
        PIEGE: {"kind": "numeric", "pct_missing": 1.0, "n_unique": 50},
        "ville": {"kind": "categorical", "pct_missing": 5.5, "n_unique": 12},
    },
}


def test_le_resume_ne_contient_aucun_texte_du_dataset():
    resume = build_summary(PROFIL, "binary")
    texte = json.dumps(resume)
    assert PIEGE not in texte and "LIBELLE_SECRET" not in texte and "ville" not in texte
    assert resume["n_rows"] == 5000
    assert resume["n_numeric"] == 2 and resume["n_categorical"] == 1
    assert resume["max_categorical_cardinality"] == 12
    assert resume["max_pct_missing"] == 5.5
    assert resume["imbalance_ratio"] == 3.2


VALIDE = json.dumps(
    {
        "candidates": [
            {"name": "logistic_regression", "params": {"C": 1.0}, "reason": "référence"},
            {"name": "random_forest", "params": {"n_estimators": 200, "max_depth": 10}, "reason": "arbres"},
            {"name": "hist_gradient_boosting", "params": {"learning_rate": 0.1}, "reason": "boosting"},
        ]
    }
)


def test_le_prompt_ne_contient_aucun_texte_du_dataset():
    prompt = build_prompt(build_summary(PROFIL, "binary"), "binary")
    assert PIEGE not in prompt and "LIBELLE_SECRET" not in prompt and "ville" not in prompt
    assert "random_forest" in prompt and "5000" in prompt


def test_le_prompt_en_regression_propose_ridge():
    prompt = build_prompt(build_summary(PROFIL, "regression"), "regression")
    assert "ridge" in prompt and "logistic_regression" not in prompt


def test_parse_reponse_valide():
    cands = parse_response(VALIDE)
    assert [c["name"] for c in cands] == [
        "logistic_regression", "random_forest", "hist_gradient_boosting"
    ]
    assert validate_candidates(cands, "binary")


def test_parse_json_entoure_de_texte_et_de_balises():
    texte = "Voici ma proposition :\n```json\n" + VALIDE + "\n```\nBonne chance !"
    assert len(parse_response(texte)) == 3


@pytest.mark.parametrize(
    "texte", ["pas du json", '{"autre": 1}', '{"candidates": []}', '{"candidates": ["x"]}']
)
def test_reponses_invalides_levent_une_exception(texte):
    with pytest.raises(Exception):
        parse_response(texte)


def test_algorithme_hors_liste_blanche_est_refuse_par_la_validation():
    faux = json.dumps({"candidates": [{"name": "svm", "params": {}, "reason": "x"}]})
    cands = parse_response(faux)  # l'analyse accepte la forme...
    with pytest.raises(AgentError):
        validate_candidates(cands, "binary")  # ...la liste blanche refuse le fond


def test_propose_with_llm_reponse_valide():
    cands = propose_with_llm(PROFIL, "binary", client=lambda prompt: VALIDE)
    assert len(cands) == 3


def test_le_client_recoit_un_prompt_sans_donnees_du_dataset():
    recus = []

    def espion(prompt):
        recus.append(prompt)
        return VALIDE

    propose_with_llm(PROFIL, "binary", client=espion)
    assert len(recus) == 1 and PIEGE not in recus[0] and "LIBELLE_SECRET" not in recus[0]


def test_une_panne_du_client_remonte():
    def en_panne(prompt):
        raise TimeoutError("délai dépassé")

    with pytest.raises(TimeoutError):
        propose_with_llm(PROFIL, "binary", client=en_panne)


def test_tache_inconnue_est_refusee():
    with pytest.raises(AgentError):
        propose_with_llm(PROFIL, "clustering", client=lambda prompt: VALIDE)


def test_agent_sans_llm_configure_se_replie_sur_les_regles(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    candidats, mode, note = _propose(PROFIL, "binary", "llm")
    assert mode == "rules" and note and "repli" in note and candidats


def test_agent_avec_llm_valide_utilise_le_mode_llm(monkeypatch):
    monkeypatch.setattr("core.llm.default_client", lambda: (lambda prompt: VALIDE))
    candidats, mode, note = _propose(PROFIL, "binary", "llm")
    assert mode == "llm" and note is None and len(candidats) == 3


def test_agent_avec_algorithme_interdit_se_replie(monkeypatch):
    faux = json.dumps({"candidates": [{"name": "svm", "params": {}, "reason": "x"}]})
    monkeypatch.setattr("core.llm.default_client", lambda: (lambda prompt: faux))
    _, mode, note = _propose(PROFIL, "binary", "llm")
    assert mode == "rules" and note
