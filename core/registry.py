"""Sauvegarde et chargement des modèles dans MinIO (bucket model-registry)."""
from __future__ import annotations

import io

import joblib
from botocore.exceptions import ClientError

from core.contract import BUCKET_REGISTRY
from core.storage import read_bytes, read_json, write_bytes, write_json


def candidate_key(dataset: str, run_id: str, filename: str = "model.joblib") -> str:
    """Modèles candidats : model-registry/<dataset>/candidates/<run_id>/<fichier>.
    L'Agent Release les promeut ensuite dans model-registry/<dataset>/<version>/."""
    return f"{dataset}/candidates/{run_id}/{filename}"


def production_key(dataset: str) -> str:
    return f"{dataset}/production.json"


def parse_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"URI invalide (attendu s3://bucket/clé) : {uri!r}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    if not bucket or not key:
        raise ValueError(f"URI invalide : {uri!r}")
    return bucket, key


def save_model(model, bucket: str, key: str) -> str:
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    write_bytes(bucket, key, buf.getvalue())
    return f"s3://{bucket}/{key}"


def load_model(uri: str):
    """Attention : joblib/pickle n'est sûr que pour des fichiers produits par nous."""
    bucket, key = parse_uri(uri)
    return joblib.load(io.BytesIO(read_bytes(bucket, key)))


def read_production(dataset: str) -> dict | None:
    """Pointeur vers le modèle en production (écrit par l'Agent Release), ou None."""
    try:
        return read_json(BUCKET_REGISTRY, production_key(dataset))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


def write_production(dataset: str, info: dict) -> None:
    """info : {"model_uri", "version", "dataset_hash", "metrics", "approved_by", ...}"""
    write_json(BUCKET_REGISTRY, production_key(dataset), info)