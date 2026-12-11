"""Agent Data : contrôle qualité, nettoyage, détection de la tâche, versionnement.

Droits : lecture de raw-data, écriture de clean-data. Aucun autre accès.
Lit   : state["dataset_name"], state["dataset_version"], state["config"] (optionnel)
Écrit : state["data"] + decisions
"""
from __future__ import annotations

import yaml
from botocore.exceptions import ClientError

from core.canonical import hash_bytes, parse_clean_csv, to_canonical_csv_bytes
from core.contract import (
    BUCKET_CLEAN,
    BUCKET_RAW,
    AgentError,
    DataSection,
    PipelineState,
    clean_key,
    make_decision,
    raw_key,
)
from core.ingest import read_dataset_csv, resolve_column
from core.profiling import clean_dataframe, detect_task, profile_dataframe
from core.storage import read_bytes, read_text, write_bytes, write_json

AGENT = "data"
_CLASSIFICATION = ("binary", "multiclass")
MIN_ROWS = 30  # en dessous : impossible d'entraîner ET d'évaluer
WARN_ROWS = 200
MAX_COLUMNS_LISTED = 30


def load_dataset_config(
    dataset: str, version: int, columns: list[str], given: dict | None = None
) -> tuple[dict, list[str]]:
    """Configuration du dataset : état, sinon dataset.yaml, sinon valeurs par défaut."""
    warnings: list[str] = []
    cfg: dict = dict(given or {})
    if "target" not in cfg:
        try:
            cfg = yaml.safe_load(
                read_text(BUCKET_RAW, raw_key(dataset, version, "dataset.yaml"))
            ) or {}
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code not in ("NoSuchKey", "404", "NotFound"):
                raise
            cfg = {}
    if "target" not in cfg:
        cfg["target"] = columns[-1]
        warnings.append(
            f"dataset.yaml absent ou sans cible : dernière colonne proposée ({cfg['target']!r}). "
            "À confirmer par l'humain."
        )
    cfg.setdefault("name", dataset)
    cfg.setdefault("task", "auto")
    cfg.setdefault("sensitive_features", [])
    return cfg, warnings


def run(state: PipelineState) -> dict:
    """Point d'entrée de l'agent. Toute erreur devient une AgentError."""
    try:
        return _run(state)
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001 - le pipeline doit s'arrêter proprement
        raise AgentError(f"Agent Data : {type(exc).__name__} : {exc}") from exc


def _run(state: PipelineState) -> dict:
    name = state["dataset_name"]
    version = int(state.get("dataset_version", 1))
    decisions = []

    # 1. Lecture tolérante (encodage, séparateur, virgules décimales) puis configuration
    df_raw, ingest_info = read_dataset_csv(read_bytes(BUCKET_RAW, raw_key(name, version)))
    if df_raw.shape[1] < 2:
        raise AgentError(
            "Une seule colonne détectée : il faut au moins une variable explicative et une cible. "
            f"Séparateur détecté : {ingest_info['delimiter']!r}. Vérifiez le format du fichier."
        )
    columns = list(df_raw.columns)
    config, warnings = load_dataset_config(name, version, columns, state.get("config"))
    warnings = list(ingest_info["warnings"]) + warnings
    target, note = resolve_column(config["target"], columns)
    if target is None:
        listed = columns[:MAX_COLUMNS_LISTED] + (["..."] if len(columns) > MAX_COLUMNS_LISTED else [])
        raise AgentError(f"Colonne cible {config['target']!r} absente. Colonnes disponibles : {listed}."
                         + (f" {note}" if note else ""))
    if note:
        warnings.append(note[0].upper() + note[1:] + ".")
    sensitive = []
    for wanted in config.get("sensitive_features", []):
        found, hint = resolve_column(wanted, columns)
        if found is None:
            warnings.append(f"Colonne sensible {wanted!r} introuvable : ignorée." + (f" {hint}" if hint else ""))
        else:
            sensitive.append(found)
    config["sensitive_features"] = sensitive
    decisions.append(
        make_decision(
            AGENT, "lecture", f"dataset {name} v{version} chargé",
            f"{len(df_raw)} lignes, {df_raw.shape[1]} colonnes ; cible = {target!r} ; encodage "
            f"{ingest_info['encoding']}, séparateur {ingest_info['delimiter']!r}"
            + (f" ; corrections : {ingest_info['warnings']}" if ingest_info["warnings"] else ""),
        )
    )

    # 2. Nettoyage sans fuite d'information
    df, report = clean_dataframe(df_raw, target, protected=sensitive)
    warnings += report.get("warnings", [])
    report["ingestion"] = {k: v for k, v in ingest_info.items() if k != "warnings"}
    dropped = report["columns_dropped"]
    if report["rows_after"] < MIN_ROWS:
        raise AgentError(f"Seulement {report['rows_after']} ligne(s) exploitable(s) après nettoyage : "
                         f"trop peu pour entraîner et évaluer un modèle (minimum {MIN_ROWS}).")
    if report["rows_after"] < WARN_ROWS:
        warnings.append(f"Peu de lignes ({report['rows_after']}) : les métriques seront peu fiables.")
    decisions.append(
        make_decision(
            AGENT, "nettoyage", f"{report['rows_before']} -> {report['rows_after']} lignes",
            f"{report['duplicates_dropped']} doublons, "
            f"{report['rows_dropped_missing_target']} lignes sans cible supprimés ; "
            f"colonnes supprimées : {dropped or 'aucune'} ; "
            f"valeurs manquantes conservées pour l'imputation dans le Pipeline.",
        )
    )

    # 3. Détection du type de tâche
    task_type, task_warnings = detect_task(df[target], config.get("task", "auto"))
    warnings += task_warnings
    if task_type in _CLASSIFICATION:  # classes trop rares : découpage stratifié impossible
        counts = df[target].value_counts()
        rare = counts[counts < 2]
        if len(rare):
            df = df[~df[target].isin(rare.index)].reset_index(drop=True)
            warnings.append(f"Classes à un seul exemple retirées : {[str(k) for k in rare.index]}.")
            report["rows_after"] = int(len(df))
            task_type, more = detect_task(df[target], config.get("task", "auto"))
            warnings += more
    decisions.append(
        make_decision(
            AGENT, "détection de tâche", task_type,
            f"cible {target!r} (dtype {df[target].dtype}, {df[target].nunique()} valeurs distinctes)"
            + (f" ; avertissements : {task_warnings}" if task_warnings else ""),
        )
    )

    # 4. Versionnement : l'empreinte porte sur les octets exactement stockés
    payload = to_canonical_csv_bytes(df)
    dataset_hash = hash_bytes(payload)
    write_bytes(BUCKET_CLEAN, clean_key(name, version), payload)
    df = parse_clean_csv(payload)  # le profil décrit ce que les agents suivants liront
    profile = profile_dataframe(df, target)
    write_json(
        BUCKET_CLEAN,
        clean_key(name, version, "profile.json"),
        {
            "dataset_hash": dataset_hash,
            "task_type": task_type,
            "target": target,
            "profile": profile,
            "cleaning_report": report,
            "warnings": warnings,
        },
    )
    decisions.append(
        make_decision(
            AGENT, "versionnement", dataset_hash,
            f"jeu nettoyé écrit dans {BUCKET_CLEAN}/{clean_key(name, version)}",
        )
    )

    section: DataSection = {
        "raw_uri": f"s3://{BUCKET_RAW}/{raw_key(name, version)}",
        "clean_uri": f"s3://{BUCKET_CLEAN}/{clean_key(name, version)}",
        "dataset_hash": dataset_hash,
        "target": target,
        "task_type": task_type,
        "n_rows_raw": int(report["rows_before"]),
        "n_rows_clean": int(len(df)),
        "dropped_columns": list(dropped),
        "profile": profile,
        "cleaning_report": report,
        "warnings": warnings,
    }
    return {"data": section, "decisions": decisions}