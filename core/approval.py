"""Décision humaine d'approbation avant la production.

Stockée à côté de l'état de l'exécution (pipeline-runs/<run_id>/approval.json) et NON dans
state.json : l'orchestrateur est le seul à écrire l'état, l'IHM ou la ligne de commande
n'écrivent que la décision. Aucun conflit d'écriture possible.
"""
from __future__ import annotations

from datetime import datetime, timezone

from botocore.exceptions import ClientError

from core.contract import BUCKET_RUNS, AgentError, ApprovalSection
from core.storage import read_json, write_json

VALID_STATUSES = ("approved", "rejected")


def approval_key(run_id: str) -> str:
    return f"{run_id}/approval.json"


def write_approval(run_id: str, status: str, by: str, comment: str = "") -> ApprovalSection:
    if status not in VALID_STATUSES:
        raise AgentError(f"Décision invalide : {status!r} (attendu : approved ou rejected).")
    if not by or not by.strip():
        raise AgentError("Le nom de la personne qui décide est obligatoire.")
    info: ApprovalSection = {
        "status": status,  # type: ignore[typeddict-item]
        "by": by.strip(),
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "comment": comment,
    }
    write_json(BUCKET_RUNS, approval_key(run_id), info)
    return info


def read_approval(run_id: str) -> ApprovalSection | None:
    try:
        return read_json(BUCKET_RUNS, approval_key(run_id))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
            return None
        raise