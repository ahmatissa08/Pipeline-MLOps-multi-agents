"""Proposition de candidats par un LLM (mode « llm »).

Règles de sécurité (contrat, section 7) :
  - le LLM ne reçoit qu'un résumé numérique du profil : ni données brutes, ni noms de
    colonnes, ni libellés de cible ;
  - sa réponse est validée par core.modeling.validate_candidates (liste blanche) ;
  - tout échec lève une exception : l'agent Training se replie alors sur les règles.
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable

from core.contract import AgentError, Candidate
from core.modeling import ALLOWED_ESTIMATORS, PARAM_BOUNDS, PARAM_WHITELIST

LLMClient = Callable[[str], str]  # prend un prompt, renvoie le texte de la réponse
MAX_RESPONSE_CHARS = 20_000


def build_summary(profile: dict, task_type: str) -> dict:
    """Résumé purement numérique : rien qui vienne du texte du dataset."""
    columns = profile.get("columns") or {}
    pct_missing = [float(c.get("pct_missing", 0.0)) for c in columns.values()]
    cardinalities = [
        int(c.get("n_unique", 0)) for c in columns.values() if c.get("kind") == "categorical"
    ]
    target_info = profile.get("target_info") or {}
    return {
        "task_type": str(task_type),
        "n_rows": int(profile.get("n_rows", 0)),
        "n_numeric": len(profile.get("numeric_features", [])),
        "n_categorical": len(profile.get("categorical_features", [])),
        "max_categorical_cardinality": max(cardinalities, default=0),
        "max_pct_missing": round(max(pct_missing, default=0.0), 2),
        "imbalance_ratio": float(target_info.get("imbalance_ratio") or 1.0),
    }


def build_prompt(summary: dict, task_type: str) -> str:
    allowed = ALLOWED_ESTIMATORS[task_type]
    params = {name: sorted(PARAM_WHITELIST[name]) for name in allowed}
    bounds = {key: list(value) for key, value in PARAM_BOUNDS.items()}
    return (
        "Tu aides à choisir des algorithmes de machine learning pour un jeu de données "
        "tabulaire. Voici un résumé chiffré du jeu de données :\n"
        f"{json.dumps(summary)}\n\n"
        f"Algorithmes autorisés : {json.dumps(allowed)}\n"
        f"Paramètres autorisés par algorithme : {json.dumps(params)}\n"
        f"Bornes des paramètres numériques : {json.dumps(bounds)}\n"
        'class_weight vaut seulement null ou "balanced", et uniquement en classification.\n\n'
        "Propose entre 2 et 4 candidats. Réponds UNIQUEMENT avec un objet JSON de la forme :\n"
        '{"candidates": [{"name": "...", "params": {}, "reason": "une phrase"}]}'
    )


def parse_response(text: str) -> list[Candidate]:
    """Extrait la liste de candidats du texte (le modèle peut l'entourer de blabla)."""
    if len(text) > MAX_RESPONSE_CHARS:
        raise ValueError("Réponse du LLM trop longue")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Aucun objet JSON dans la réponse du LLM")
    data = json.loads(match.group(0))
    raw = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise ValueError("Clé 'candidates' absente ou vide")
    candidates: list[Candidate] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("params") or {}, dict):
            raise ValueError("Candidat mal formé")
        candidates.append(
            {
                "name": item.get("name"),
                "params": item.get("params") or {},
                "reason": str(item.get("reason", "")),
            }
        )
    return candidates


def default_client() -> LLMClient:
    """Client réel, configuré par variables d'environnement (jamais de clé dans le code)."""
    provider = os.getenv("LLM_PROVIDER", "").lower()
    model = os.getenv("LLM_MODEL", "")
    if not provider or not model:
        raise RuntimeError("LLM non configuré : définir LLM_PROVIDER et LLM_MODEL")
    raise RuntimeError(f"Fournisseur LLM non encore implémenté : {provider!r}")


def propose_with_llm(
    profile: dict, task_type: str, client: LLMClient | None = None
) -> list[Candidate]:
    """Point d'entrée appelé par agents.training_agent._propose."""
    if task_type not in ALLOWED_ESTIMATORS:
        raise AgentError(f"Type de tâche inconnu : {task_type!r}")
    client = client or default_client()
    prompt = build_prompt(build_summary(profile, task_type), task_type)
    return parse_response(client(prompt))
