"""Persistance de l'état des exécutions : MinIO en production, mémoire pour les tests."""
from __future__ import annotations

from core.approval import read_approval
from core.contract import BUCKET_RUNS, AgentError, run_state_key
from core.storage import list_keys, read_json, write_json


class MinioStore:
    """pipeline-runs/<run_id>/state.json, réécrit après CHAQUE étape (lu par l'IHM)."""

    def save(self, state: dict) -> None:
        write_json(BUCKET_RUNS, run_state_key(state["run_id"]), state)

    def load(self, run_id: str) -> dict:
        try:
            return read_json(BUCKET_RUNS, run_state_key(run_id))
        except Exception as exc:  # noqa: BLE001
            raise AgentError(f"Exécution introuvable : {run_id} ({type(exc).__name__})") from exc

    def read_approval(self, run_id: str):
        return read_approval(run_id)

    def list_runs(self) -> list[str]:
        keys = list_keys(BUCKET_RUNS)
        return sorted(k.split("/")[0] for k in keys if k.endswith("/state.json"))


class MemoryStore:
    """Même interface, sans réseau : pour les tests et les essais."""

    def __init__(self) -> None:
        self.states: dict[str, dict] = {}
        self.approvals: dict[str, dict] = {}
        self.history: list[dict] = []

    def save(self, state: dict) -> None:
        snapshot = {**state, "decisions": list(state.get("decisions", []))}
        self.states[state["run_id"]] = snapshot
        self.history.append(snapshot)

    def load(self, run_id: str) -> dict:
        if run_id not in self.states:
            raise AgentError(f"Exécution introuvable : {run_id}")
        return dict(self.states[run_id])

    def read_approval(self, run_id: str):
        return self.approvals.get(run_id)

    def set_approval(self, run_id: str, info: dict) -> None:
        self.approvals[run_id] = info

    def list_runs(self) -> list[str]:
        return sorted(self.states)