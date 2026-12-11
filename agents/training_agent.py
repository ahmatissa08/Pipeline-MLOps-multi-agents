"""Agent Training : propose des algorithmes, les compare, entraîne le meilleur, trace dans MLflow.

Droits : lecture de clean-data, écriture de model-registry/<dataset>/candidates/ et MLflow.
Lit   : state["data"], state["dataset_name"], state["dataset_version"],
        state["agent_mode"] ("rules" par défaut, "llm" avec repli sur les règles)
Écrit : state["training"] + decisions
Le jeu de test n'est JAMAIS utilisé ici : c'est l'Agent QA qui l'évalue.
"""
from __future__ import annotations

import os
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from core.canonical import hash_bytes, parse_clean_csv
from core.contract import (
    BUCKET_CLEAN,
    BUCKET_REGISTRY,
    CV_FOLDS,
    PRIMARY_METRIC,
    SEED,
    TEST_SIZE,
    AgentError,
    PipelineState,
    TrainingSection,
    clean_key,
    make_decision,
)
from core.modeling import (
    cross_validate_candidates,
    ignored_features,
    propose_candidates,
    select_best,
    train_final,
    validate_candidates,
)
from core.registry import candidate_key, save_model
from core.split import split_data
from core.storage import ACCESS_KEY, ENDPOINT, SECRET_KEY, read_bytes, write_json

AGENT = "training"


def run(state: PipelineState) -> dict:
    """Point d'entrée de l'agent. Toute erreur devient une AgentError."""
    try:
        return _run(state)
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001 - le pipeline doit s'arrêter proprement
        raise AgentError(f"Agent Training : {type(exc).__name__} : {exc}") from exc


def _git_commit(state: PipelineState) -> str:
    if state.get("git_commit"):
        return str(state["git_commit"])
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or "inconnu"
    except Exception:  # noqa: BLE001 - git peut être absent ou bloqué
        return "inconnu"


def _propose(profile: dict, task_type: str, mode: str):
    """Renvoie (candidats, mode réellement utilisé, note de repli éventuelle)."""
    if mode == "llm":
        try:
            from core.llm import propose_with_llm  # écrit plus tard

            return validate_candidates(propose_with_llm(profile, task_type), task_type), "llm", None
        except Exception as exc:  # noqa: BLE001 - tout échec du LLM => règles
            note = f"LLM indisponible ou refusé ({type(exc).__name__}) : repli sur les règles"
            return propose_candidates(profile, task_type), "rules", note
    return propose_candidates(profile, task_type), "rules", None


def _log_mlflow(
    *, name, run_id, version, data, task_type, mode_used, git_commit, versions,
    results, errors, best, metric_name, model_uri,
) -> tuple[str, list[str]]:
    """Journal MLflow. Paramètres et métriques : obligatoires. Artefacts : au mieux."""
    try:
        import mlflow
    except ImportError as exc:
        raise AgentError("MLflow n'est pas installé : pip install mlflow") from exc

    # Les artefacts MLflow partent directement vers Silo
    if ENDPOINT:
        os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", ENDPOINT)
    os.environ.setdefault("AWS_ACCESS_KEY_ID", ACCESS_KEY)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
    os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")

    warnings: list[str] = []
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=f"training-{run_id}") as parent:
        mlflow.set_tags(
            {
                "agent": AGENT,
                "pipeline_run_id": run_id,
                "dataset": name,
                "agent_mode": mode_used,
                "git_commit": git_commit,
                "model_uri": model_uri,
            }
        )
        mlflow.log_params(
            {
                "dataset_version": version,
                "dataset_hash": data["dataset_hash"],
                "task_type": task_type,
                "target": data["target"],
                "seed": SEED,
                "test_size": TEST_SIZE,
                "cv_folds": CV_FOLDS,
                "best_algorithm": best["name"],
                "best_params": str(best["params"]),
                **{f"version_{k}": v for k, v in versions.items()},
            }
        )
        for r in results:
            with mlflow.start_run(run_name=r["name"], nested=True):
                mlflow.log_params({"algorithm": r["name"], "params": str(r["params"])})
                mlflow.log_metrics(
                    {
                        f"cv_{metric_name}": r["cv_mean"],
                        f"cv_{metric_name}_std": r["cv_std"],
                        "fit_seconds": r["fit_seconds"],
                    }
                )
        mlflow.log_metric(f"cv_{metric_name}", best["cv_mean"])
        try:  # artefacts : une panne de stockage ne doit pas faire échouer l'entraînement
            mlflow.log_dict(data["profile"], "profile.json")
            mlflow.log_dict(
                {"results": results, "errors": errors, "best": best}, "cross_validation.json"
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Artefacts MLflow non enregistrés ({type(exc).__name__}).")
        return parent.info.run_id, warnings


def _run(state: PipelineState) -> dict:
    data = state.get("data")
    if not data:
        raise AgentError("Section « data » absente : exécutez d'abord l'Agent Data.")
    name = state["dataset_name"]
    version = int(state.get("dataset_version", 1))
    run_id = state.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    mode = state.get("agent_mode", "rules")
    task_type, target, profile = data["task_type"], data["target"], data["profile"]
    metric_name, _ = PRIMARY_METRIC[task_type]
    decisions = []

    # 1. Lecture et vérification de l'empreinte
    payload = read_bytes(BUCKET_CLEAN, clean_key(name, version))
    if hash_bytes(payload) != data["dataset_hash"]:
        raise AgentError(
            "L'empreinte du jeu nettoyé ne correspond pas à celle de l'Agent Data : "
            "le fichier a été modifié ou remplacé depuis."
        )
    df = parse_clean_csv(payload)
    decisions.append(
        make_decision(
            AGENT, "intégrité", "empreinte vérifiée",
            f"{data['dataset_hash'][:19]}… identique au fichier lu ({len(df)} lignes)",
        )
    )

    # 2. Découpage : le jeu de test reste inutilisé
    X_train, X_test, y_train, _ = split_data(df, target, task_type)
    decisions.append(
        make_decision(
            AGENT, "découpage",
            f"{len(X_train)} lignes d'entraînement, {len(X_test)} réservées au test",
            f"graine {SEED}, test {int(TEST_SIZE * 100)} %"
            + (", stratifié" if task_type != "regression" else "")
            + " ; le jeu de test n'est pas utilisé par l'Agent Training",
        )
    )
    ignored = ignored_features(profile)
    if ignored:
        decisions.append(
            make_decision(
                AGENT, "variables ignorées", str(ignored),
                "texte libre ou dates : hors périmètre du préprocesseur",
            )
        )

    # 3. Proposition de candidats (règles, ou LLM avec repli) validée par la liste blanche
    candidates, mode_used, fallback = _propose(profile, task_type, mode)
    if fallback:
        decisions.append(make_decision(AGENT, "repli", "règles", fallback, source="system"))
    decisions.append(
        make_decision(
            AGENT, "candidats", ", ".join(c["name"] for c in candidates),
            " | ".join(f"{c['name']} : {c['reason']}" for c in candidates),
            source=mode_used,
        )
    )

    # 4. Validation croisée sur l'entraînement seul
    results, errors = cross_validate_candidates(X_train, y_train, task_type, candidates, profile)
    best_result = select_best(results, task_type)
    best = {
        "name": best_result["name"],
        "params": best_result["params"],
        "reason": next(c["reason"] for c in candidates if c["name"] == best_result["name"]
                       and c["params"] == best_result["params"]),
    }
    decisions.append(
        make_decision(
            AGENT, "sélection", best["name"],
            f"{metric_name} en validation croisée : "
            + ", ".join(f"{r['name']}={r['cv_mean']:.4f}±{r['cv_std']:.4f}" for r in results)
            + (f" ; échecs : {errors}" if errors else ""),
        )
    )

    # 5. Entraînement final et enregistrement du candidat
    model = train_final(X_train, y_train, task_type, best, profile)
    versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    git_commit = _git_commit(state)
    model_uri = save_model(model, BUCKET_REGISTRY, candidate_key(name, run_id))
    write_json(
        BUCKET_REGISTRY,
        candidate_key(name, run_id, "training.json"),
        {
            "run_id": run_id, "dataset_name": name, "dataset_version": version,
            "dataset_hash": data["dataset_hash"], "task_type": task_type, "target": target,
            "algorithm": best["name"], "params": best["params"],
            "metric": metric_name, "cv_mean": best_result["cv_mean"],
            "cv_std": best_result["cv_std"], "seed": SEED, "git_commit": git_commit,
            "versions": versions, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    decisions.append(
        make_decision(AGENT, "entraînement final", model_uri, f"{best['name']} entraîné sur {len(X_train)} lignes")
    )

    # 6. Journal MLflow
    mlflow_run_id, mlflow_warnings = _log_mlflow(
        name=name, run_id=run_id, version=version, data=data, task_type=task_type,
        mode_used=mode_used, git_commit=git_commit, versions=versions, results=results,
        errors=errors, best=best_result, metric_name=metric_name, model_uri=model_uri,
    )
    decisions.append(
        make_decision(
            AGENT, "suivi MLflow", mlflow_run_id,
            f"expérience {name!r}, un run enfant par candidat"
            + (f" ; {mlflow_warnings}" if mlflow_warnings else ""),
        )
    )

    section: TrainingSection = {
        "mode_used": mode_used,
        "candidates": candidates,
        "results": results,
        "best": best,
        "mlflow_run_id": mlflow_run_id,
        "model_uri": model_uri,
    }
    return {"training": section, "decisions": decisions}