"""Enregistre la décision humaine sur une exécution en attente d'approbation.

Usage : python -m scripts.approve <run_id|latest> approved|rejected --by "Nom" [--comment "..."]
        « latest » = l'exécution en attente la plus récente
Puis  : python -m orchestrator.graph resume <run_id>
(L'IHM fera la même chose avec un bouton.)
"""
from __future__ import annotations

import argparse
import sys

from core.approval import write_approval
from core.contract import AgentError
from core.runstore import MinioStore
from orchestrator.graph import summarize


def resolve_run_id(store, run_id: str) -> str:
    """« latest » désigne l'exécution en attente d'approbation la plus récente."""
    if run_id != "latest":
        return run_id
    waiting = []
    for rid in store.list_runs():  # triées par identifiant, donc par date
        try:
            if store.load(rid).get("status") == "WAITING_APPROVAL":
                waiting.append(rid)
        except AgentError:
            continue
    if not waiting:
        raise AgentError("Aucune exécution en attente d'approbation.")
    return waiting[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", help="identifiant de l'exécution (ou « latest »)")
    parser.add_argument("decision", choices=["approved", "rejected"])
    parser.add_argument("--by", required=True, help="nom de la personne qui décide")
    parser.add_argument("--comment", default="")
    args = parser.parse_args()
    store = MinioStore()
    try:
        run_id = resolve_run_id(store, args.run_id)
        state = store.load(run_id)
        if state.get("status") != "WAITING_APPROVAL":
            raise AgentError(f"Exécution {run_id} : statut {state.get('status')}, "
                             "seule une exécution en attente d'approbation peut être décidée.")
        print(summarize(state).split("\nPour décider")[0])
        info = write_approval(run_id, args.decision, args.by, args.comment)
    except AgentError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        if "introuvable" in str(exc):
            print("L'identifiant est celui de la ligne « [pipeline <identifiant>] », de la forme "
                  "20261201-110517-ea0f (pas l'empreinte du dataset). Ou utilisez « latest ».",
                  file=sys.stderr)
        return 1
    print(f"\nDécision enregistrée : {info['status']} par {info['by']} (exécution {run_id}).")
    print(f"Reprendre l'exécution : python -m orchestrator.graph resume {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())