"""Notification des événements du pipeline : journal d'erreurs + webhook optionnel.

Webhook : variable NOTIFY_WEBHOOK_URL (JSON {"text": ..., "run_id": ..., "status": ..., "dataset": ...},
compatible avec les webhooks entrants de Slack ou Mattermost). Une notification qui échoue ne doit
jamais faire échouer le pipeline.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

ICONS = {"FAILED": "ÉCHEC", "REJECTED": "REJETÉ", "WAITING_APPROVAL": "APPROBATION REQUISE",
         "SUCCEEDED": "TERMINÉ"}


def message(event: str, state: dict) -> str:
    text = f"[pipeline {state.get('run_id', '?')}] {ICONS.get(event, event)} : dataset {state.get('dataset_name', '?')}"
    if state.get("error"):
        text += f" | {state['error']}"
    if event == "WAITING_APPROVAL":
        text += f" | approuver : python -m scripts.approve {state.get('run_id', '?')} approved --by <nom>"
    return text


def notify(event: str, state: dict) -> None:
    text = message(event, state)
    print(text, file=sys.stderr, flush=True)
    url = os.getenv("NOTIFY_WEBHOOK_URL")
    if not url:
        return
    payload = {"text": text, "run_id": state.get("run_id"), "status": event,
               "dataset": state.get("dataset_name")}
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        urllib.request.urlopen(req, timeout=5).close()
    except Exception as exc:  # noqa: BLE001 - jamais bloquant
        print(f"[notification] webhook en échec : {type(exc).__name__}", file=sys.stderr, flush=True)