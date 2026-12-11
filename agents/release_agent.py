"""Agent Release, étape 1 : promotion dans le registre de modèles (MinIO).

Copie le modèle approuvé dans model-registry/<dataset>/<version>/ (model.joblib, schema.json,
metadata.json) et met à jour le pointeur de production, en gardant l'ancien (rollback possible).
Les étapes suivantes (image Docker, déploiement Kubernetes progressif, test de fumée, rollback
automatique) s'ajouteront ici. Seul cet agent écrit dans l'état de production.

PRÉCONDITIONS vérifiées ICI, en plus de l'orchestrateur (défense en profondeur) :
le gate a promu le modèle ET un humain l'a approuvé.
Lit   : state["data"], ["training"], ["qa"], ["gate"], ["approval"]
Écrit : state["release"] + decisions
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone

from core.contract import (
    BUCKET_REGISTRY,
    AgentError,
    PipelineState,
    make_decision,
    registry_prefix,
)
from core.registry import parse_uri, read_production, write_production
from core.storage import list_keys, read_bytes, read_json, write_bytes, write_json

AGENT = "release"


def next_version(dataset: str, keys: list[str]) -> str:
    """v1, v2... : le plus grand numéro déjà présent dans le registre, plus un."""
    found = {int(m.group(1)) for k in keys if (m := re.match(rf"^{re.escape(dataset)}/v(\d+)/", k))}
    return f"v{max(found, default=0) + 1}"


def build_schema(profile: dict, target: str, task_type: str) -> dict:
    """Colonnes d'entrée attendues : lues par l'API de serving."""
    features = [
        {"name": name, "kind": info["kind"], "dtype": info["dtype"]}
        for name, info in profile["columns"].items()
    ]
    return {"target": target, "task_type": task_type, "features": features}


def run(state: PipelineState) -> dict:
    """Point d'entrée de l'agent. Toute erreur devient une AgentError."""
    try:
        return _run(state)
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AgentError(f"Agent Release : {type(exc).__name__} : {exc}") from exc


def _run(state: PipelineState) -> dict:
    data, training, qa = state.get("data"), state.get("training"), state.get("qa")
    gate, approval = state.get("gate"), state.get("approval")
    if not (data and training and qa and gate):
        raise AgentError("Sections data, training, qa et gate requises : release refusée.")
    if gate.get("decision") != "promote":
        raise AgentError("Le quality gate n'a pas promu ce modèle : release refusée.")
    if not approval or approval.get("status") != "approved":
        raise AgentError("Approbation humaine absente ou refusée : release refusée.")

    name = state["dataset_name"]
    bucket, key = parse_uri(training["model_uri"])
    prefix = key.rsplit("/", 1)[0]
    train_meta = read_json(bucket, f"{prefix}/training.json")
    if train_meta.get("dataset_hash") != data["dataset_hash"]:
        raise AgentError("Le modèle ne correspond plus aux données (empreintes différentes) : release refusée.")

    version = next_version(name, list_keys(BUCKET_REGISTRY, f"{name}/v"))
    dest = registry_prefix(name, version)
    write_bytes(BUCKET_REGISTRY, f"{dest}/model.joblib", read_bytes(bucket, key))
    write_json(BUCKET_REGISTRY, f"{dest}/schema.json",
               build_schema(data["profile"], data["target"], data["task_type"]))
    metadata = {
        "dataset_name": name,
        "dataset_version": state.get("dataset_version", 1),
        "dataset_hash": data["dataset_hash"],
        "task_type": data["task_type"],
        "target": data["target"],
        "algorithm": training["best"]["name"],
        "params": training["best"]["params"],
        "metrics": qa["metrics"],
        "dummy_metrics": qa["dummy_metrics"],
        "git_commit": state.get("git_commit") or train_meta.get("git_commit", "inconnu"),
        "author": os.getenv("PIPELINE_AUTHOR") or approval["by"],
        "approved_by": approval["by"],
        "approved_at": approval.get("at"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mlflow_run_id": training.get("mlflow_run_id"),
        "run_id": state.get("run_id"),
        "gate_decision": gate["decision"],
        "qa_report_uri": qa.get("report_uri"),
        "candidate_uri": training["model_uri"],
        "versions": train_meta.get("versions"),
    }
    write_json(BUCKET_REGISTRY, f"{dest}/metadata.json", metadata)

    model_uri = f"s3://{BUCKET_REGISTRY}/{dest}/model.joblib"
    previous = read_production(name)
    write_production(name, {
        "model_uri": model_uri, "version": version, "dataset_hash": data["dataset_hash"],
        "task_type": data["task_type"], "metrics": qa["metrics"],
        "approved_by": approval["by"], "approved_at": approval.get("at"),
        "run_id": state.get("run_id"), "previous": previous,
    })
    decision = make_decision(
        AGENT, "promotion", f"{name} {version} en production (registre)",
        f"approuvé par {approval['by']} ; ancien pointeur conservé"
        + (f" ({previous.get('version')})" if previous else " (premier modèle)")
        + " ; image Docker et déploiement Kubernetes : étapes suivantes",
    )
    return {
        "release": {"model_version": version,
                    "strategy": "registre seulement (image et Kubernetes : étapes suivantes)"},
        "decisions": [decision],
    }