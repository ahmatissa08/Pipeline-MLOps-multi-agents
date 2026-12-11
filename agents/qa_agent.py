"""Agent QA : juge le modèle candidat sur le jeu de test, que l'Agent Training n'a jamais vu.

Droits : lecture de clean-data et model-registry, écriture du rapport QA dans model-registry,
         métriques dans MLflow. Aucun accès au cluster.
Lit   : state["data"], state["training"], state["config"] (colonnes sensibles, optionnel)
Écrit : state["qa"] + decisions
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from core.canonical import hash_bytes, parse_clean_csv
from core.contract import (
    BUCKET_CLEAN,
    PRIMARY_METRIC,
    AgentError,
    PipelineState,
    QASection,
    clean_key,
    make_decision,
)
from core.qa import (
    drift_report,
    dummy_metrics,
    evaluate_model,
    flatten_fairness,
    fairness_report,
    relative_gain,
    robustness_check,
)
from core.registry import load_model, parse_uri, read_production
from core.split import split_data
from core.storage import read_bytes, read_json, write_json

AGENT = "qa"


def run(state: PipelineState) -> dict:
    """Point d'entrée de l'agent. Toute erreur devient une AgentError."""
    try:
        return _run(state)
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001 - le pipeline doit s'arrêter proprement
        raise AgentError(f"Agent QA : {type(exc).__name__} : {exc}") from exc


def _production_comparison(name, X_test, y_test, task_type, decisions, metric, higher):
    """Évalue le modèle en production sur le MÊME jeu de test. Renvoie (métriques, statut)."""
    info = read_production(name)
    if info is None:
        decisions.append(make_decision(AGENT, "production", "aucun modèle en production",
                                       "premier déploiement : pas de comparaison"))
        return None, "none"
    try:
        prod_model = load_model(info["model_uri"])
        prod = evaluate_model(prod_model, X_test, y_test, task_type)
    except Exception as exc:  # noqa: BLE001 - schéma modifié, fichier absent, version incompatible
        status = f"erreur : {type(exc).__name__}"
        decisions.append(make_decision(AGENT, "production", status,
                                       f"modèle {info.get('version', '?')} non évalué sur ce jeu de test"))
        return None, status
    decisions.append(make_decision(
        AGENT, "production", f"{metric} = {prod[metric]:.4f}",
        f"modèle en production (version {info.get('version', '?')}) évalué sur le même jeu de test"))
    return prod, "compared"


def _log_mlflow(run_id: str, qa: dict) -> str | None:
    """Ajoute les métriques QA au run MLflow de l'Agent Training. Au mieux : renvoie un avertissement."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        client = MlflowClient()
        for k, v in qa["metrics"].items():
            client.log_metric(run_id, f"test_{k}", v)
        for k, v in qa["dummy_metrics"].items():
            client.log_metric(run_id, f"dummy_{k}", v)
        for k, v in (qa["production_metrics"] or {}).items():
            client.log_metric(run_id, f"production_{k}", v)
        if qa["robustness"]:
            client.log_metric(run_id, "qa_robustness_relative_drop", qa["robustness"]["relative_drop"])
        client.log_metric(run_id, "qa_drift_share", qa["drift"]["share_drifted"])
        for k, v in (qa["fairness"] or {}).items():
            client.log_metric(run_id, "qa_fairness_" + k.replace(".", "_"), v)
        client.set_tag(run_id, "qa_report_uri", qa["report_uri"])
        return None
    except Exception as exc:  # noqa: BLE001
        return f"métriques QA non enregistrées dans MLflow ({type(exc).__name__})"


def _run(state: PipelineState) -> dict:
    data, training = state.get("data"), state.get("training")
    if not data or not training:
        raise AgentError("Sections « data » et « training » absentes : exécutez d'abord ces agents.")
    name = state["dataset_name"]
    version = int(state.get("dataset_version", 1))
    task_type, target, profile = data["task_type"], data["target"], data["profile"]
    metric, higher = PRIMARY_METRIC[task_type]
    decisions = []

    # 1. Même données, même découpage que l'Agent Training (empreinte vérifiée)
    payload = read_bytes(BUCKET_CLEAN, clean_key(name, version))
    if hash_bytes(payload) != data["dataset_hash"]:
        raise AgentError("L'empreinte du jeu nettoyé ne correspond pas à celle de l'Agent Data.")
    df = parse_clean_csv(payload)
    X_train, X_test, y_train, y_test = split_data(df, target, task_type)

    # 2. Le modèle doit avoir été entraîné sur ces données
    model_uri = training["model_uri"]
    bucket, key = parse_uri(model_uri)
    prefix = key.rsplit("/", 1)[0]
    meta = read_json(bucket, f"{prefix}/training.json")
    if meta.get("dataset_hash") != data["dataset_hash"]:
        raise AgentError("Le modèle n'a pas été entraîné sur ce jeu de données (empreintes différentes).")
    model = load_model(model_uri)
    decisions.append(make_decision(
        AGENT, "évaluation", f"{len(X_test)} lignes de test",
        f"modèle {training['best']['name']} évalué sur des données jamais vues ; empreintes concordantes"))

    # 3. Métriques, modèle trivial, production
    metrics = evaluate_model(model, X_test, y_test, task_type)
    dummy = dummy_metrics(X_train, y_train, X_test, y_test, task_type)
    gain = relative_gain(metrics[metric], dummy[metric], higher)
    decisions.append(make_decision(
        AGENT, "métriques", f"{metric} = {metrics[metric]:.4f}",
        f"modèle trivial : {dummy[metric]:.4f} (gain relatif {gain:.1%})"))
    prod, prod_status = _production_comparison(name, X_test, y_test, task_type, decisions, metric, higher)

    # 4. Robustesse, cohérence train/test, équité
    rob = robustness_check(model, X_test, y_test, task_type, profile.get("numeric_features", []))
    decisions.append(make_decision(
        AGENT, "robustesse",
        "sans objet" if rob is None else f"perte relative {rob['relative_drop']:.1%}",
        "aucune variable numérique" if rob is None else
        f"bruit gaussien de {rob['noise_std_fraction']:.0%} de l'écart-type sur {int(rob['n_numeric_features'])} variables"))
    drift = drift_report(X_train, X_test, profile)
    decisions.append(make_decision(
        AGENT, "cohérence train/test", f"{drift['n_drifted']}/{drift['n_features_tested']} variables",
        f"{drift['share_drifted']:.0%} de variables dont la distribution diffère"
        + (f" : {drift['drifted_features']}" if drift["drifted_features"] else "")))
    sensitive = list((state.get("config") or {}).get("sensitive_features", []))
    fair_report = fairness_report(model, X_test, y_test, sensitive, task_type)
    fairness = flatten_fairness(fair_report)
    if fair_report is None:
        decisions.append(make_decision(AGENT, "équité", "non évaluée", "aucune colonne sensible déclarée"))
    else:
        decisions.append(make_decision(
            AGENT, "équité", str({k: round(v, 3) for k, v in fair_report["summary"].items()}),
            f"colonnes sensibles : {list(fair_report['features'])}"
            + (f" ; ignorées : {fair_report['skipped']}" if fair_report["skipped"] else "")))

    # 5. Rapport complet enregistré à côté du modèle
    report_uri = f"s3://{bucket}/{prefix}/qa_report.json"
    section: QASection = {
        "primary_metric": metric,
        "metrics": metrics,
        "dummy_metrics": dummy,
        "production_metrics": prod,
        "production_status": prod_status,
        "robustness": rob,
        "drift": drift,
        "fairness": fairness,
        "report_uri": report_uri,
    }
    write_json(bucket, f"{prefix}/qa_report.json", {
        **section,
        "fairness_details": fair_report,
        "dataset_hash": data["dataset_hash"],
        "model_uri": model_uri,
        "n_test": int(len(X_test)),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })

    # 6. Métriques ajoutées au run MLflow de l'entraînement
    warning = _log_mlflow(training["mlflow_run_id"], section)
    decisions.append(make_decision(
        AGENT, "rapport", report_uri,
        "métriques ajoutées au run MLflow de l'entraînement" if warning is None else warning))
    return {"qa": section, "decisions": decisions}