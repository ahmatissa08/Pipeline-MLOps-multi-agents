"""Orchestrateur LangGraph du pipeline MLOps multi-agents.

Deux phases, car une tâche de CI/CD ne peut pas attendre un humain pendant des heures :
  Phase A  run    : data -> training -> qa -> gate ; si le gate promeut : attente d'approbation (fin)
  Phase B  resume : lit la décision humaine ; si approuvée : release ; sinon : fin

L'état partagé est réécrit dans MinIO (pipeline-runs/<run_id>/state.json) après CHAQUE étape :
l'IHM le lit, et chaque décision d'agent y est tracée. Un agent qui échoue arrête le pipeline et
déclenche une notification.

Usage :
  python -m orchestrator.graph run <dataset> [--version 1] [--mode rules|llm]
  python -m orchestrator.graph resume <run_id>
  python -m orchestrator.graph status <run_id>
  python -m orchestrator.graph list
Code de sortie : 0 terminé ou en attente d'approbation, 2 rejeté, 1 échec.
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import yaml
from langgraph.graph import END, START, StateGraph

from core.contract import BUCKET_RAW, AgentError, PipelineState, make_decision, raw_key
from core.notify import notify
from core.runstore import MemoryStore, MinioStore

ORCHESTRATOR = "orchestrator"
STEPS = ("data", "training", "qa", "gate", "release")


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def default_agents() -> dict[str, Callable]:
    from agents import data_agent, qa_agent, release_agent, training_agent
    from core import gate

    return {"data": data_agent.run, "training": training_agent.run, "qa": qa_agent.run,
            "gate": gate.run, "release": release_agent.run}


def read_git_head(repo: Path = Path(".")) -> str | None:
    """Commit courant lu directement dans .git (sans exécuter git, absent du conteneur)."""
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head[:7]
        ref = head.split(" ", 1)[1]
        ref_file = repo / ".git" / ref
        if ref_file.exists():
            return ref_file.read_text().strip()[:7]
        packed = repo / ".git" / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0][:7]
    except OSError:
        pass
    return None


def current_commit() -> str:
    for var in ("GITHUB_SHA", "GIT_COMMIT"):
        if os.getenv(var):
            return os.environ[var][:7]
    return read_git_head() or "inconnu"


def _merge(state: dict, update: dict) -> dict:
    """État complet après une mise à jour (les décisions s'ajoutent, le reste est remplacé)."""
    merged = {**state, **{k: v for k, v in update.items() if k != "decisions"}}
    merged["decisions"] = list(state.get("decisions", [])) + list(update.get("decisions", []))
    return merged


# ---------------------------------------------------------------------------
# Construction du graphe
# ---------------------------------------------------------------------------
def build_graph(store, agents: dict[str, Callable] | None = None, notifier=notify):
    resolved = dict(agents or {})
    missing = [s for s in STEPS if s not in resolved]
    if missing:  # les agents non fournis sont les vrais (les tests fournissent des faux)
        defaults = default_agents()
        resolved.update({s: defaults[s] for s in missing})
    agents = resolved

    def fail(state: dict, step: str, message: str) -> dict:
        update = {
            "status": "FAILED", "error": f"{step} : {message}", "current_step": step,
            "decisions": [make_decision(step, "échec", "pipeline arrêté", message, source="system")],
        }
        merged = _merge(state, update)
        store.save(merged)
        notifier("FAILED", merged)
        return update

    def step_node(name: str):
        def node(state: dict) -> dict:
            try:
                update = dict(agents[name](state))
            except AgentError as exc:
                return fail(state, name, str(exc))
            except Exception as exc:  # noqa: BLE001 - erreur imprévue : même traitement
                return fail(state, name, f"{type(exc).__name__} : {exc}")
            update.update({"current_step": name, "status": "RUNNING", "error": None})
            store.save(_merge(state, update))
            return update
        return node

    def finish(status: str, step: str, text: str, reason_of: Callable[[dict], str]):
        def node(state: dict) -> dict:
            update = {
                "status": status, "current_step": step,
                "decisions": [make_decision(ORCHESTRATOR, step, text, reason_of(state), source="system")],
            }
            merged = _merge(state, update)
            store.save(merged)
            notifier(status, merged)
            return update
        return node

    def failed_checks(state: dict) -> str:
        human = (state.get("approval") or {}).get("status") == "rejected"
        if human:
            a = state["approval"]
            return f"refus humain de {a.get('by', '?')} : {a.get('comment') or 'sans commentaire'}"
        reasons = (state.get("gate") or {}).get("reasons", [])
        return " | ".join(r for r in reasons if r.startswith("ÉCHEC")) or "décision du quality gate"

    def approval_node(state: dict) -> dict:
        info = store.read_approval(state["run_id"])
        if info is None:
            update = {"current_step": "approval", "approval": {"status": "pending"},
                      "decisions": [make_decision(ORCHESTRATOR, "approbation", "toujours en attente",
                                                  "aucune décision humaine enregistrée", source="system")]}
        else:
            update = {"current_step": "approval", "approval": info,
                      "decisions": [make_decision(ORCHESTRATOR, "approbation",
                                                  f"{info['status']} par {info['by']}",
                                                  info.get("comment") or "sans commentaire", source="human")]}
        store.save(_merge(state, update))
        return update

    def keep_going(state: dict) -> str:
        return "stop" if state.get("status") == "FAILED" else "go"

    def after_gate(state: dict) -> str:
        if state.get("status") == "FAILED":
            return "stop"
        return "hold" if state["gate"]["decision"] == "promote" else "rejected"

    def after_approval(state: dict) -> str:
        return {"approved": "release", "rejected": "rejected"}.get(state["approval"]["status"], "stop")

    def entry(state: dict) -> str:
        return "approval" if state.get("status") == "WAITING_APPROVAL" and state.get("gate") else "data"

    g = StateGraph(PipelineState)
    for name in STEPS:
        g.add_node(name, step_node(name))
    g.add_node("approval", approval_node)
    g.add_node("hold", finish("WAITING_APPROVAL", "hold", "en attente d'approbation humaine",
                              lambda s: "le quality gate a promu le modèle ; seul un humain peut autoriser la production"))
    g.add_node("rejected", finish("REJECTED", "rejected", "modèle rejeté", failed_checks))
    g.add_node("finish", finish("SUCCEEDED", "finish", "pipeline terminé",
                                lambda s: f"modèle {s['release']['model_version']} en production"))

    g.add_conditional_edges(START, entry, {"data": "data", "approval": "approval"})
    g.add_conditional_edges("data", keep_going, {"go": "training", "stop": END})
    g.add_conditional_edges("training", keep_going, {"go": "qa", "stop": END})
    g.add_conditional_edges("qa", keep_going, {"go": "gate", "stop": END})
    g.add_conditional_edges("gate", after_gate, {"hold": "hold", "rejected": "rejected", "stop": END})
    g.add_conditional_edges("approval", after_approval,
                            {"release": "release", "rejected": "rejected", "stop": END})
    g.add_conditional_edges("release", keep_going, {"go": "finish", "stop": END})
    g.add_edge("hold", END)
    g.add_edge("rejected", END)
    g.add_edge("finish", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Points d'entrée
# ---------------------------------------------------------------------------
def _load_config(dataset: str, version: int) -> dict:
    from core.storage import read_text

    try:
        return yaml.safe_load(read_text(BUCKET_RAW, raw_key(dataset, version, "dataset.yaml"))) or {}
    except Exception:  # noqa: BLE001 - sans dataset.yaml, l'Agent Data propose une cible
        return {}


def start_run(dataset: str, version: int = 1, mode: str = "rules", store=None, agents=None,
              notifier=notify, config: dict | None = None) -> dict:
    store = store or MinioStore()
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    state: dict = {
        "run_id": run_id,
        "dataset_name": dataset,
        "dataset_version": version,
        "config": _load_config(dataset, version) if config is None else config,
        "agent_mode": mode,
        "git_commit": current_commit(),
        "status": "RUNNING",
        "current_step": "start",
        "error": None,
        "decisions": [make_decision(ORCHESTRATOR, "démarrage", f"{dataset} v{version}",
                                    f"mode {mode}, commit {current_commit()}", source="system")],
    }
    store.save(state)
    return build_graph(store, agents, notifier).invoke(state)


def resume_run(run_id: str, store=None, agents=None, notifier=notify) -> dict:
    store = store or MinioStore()
    state = store.load(run_id)
    if state.get("status") != "WAITING_APPROVAL":
        raise AgentError(f"Exécution {run_id} : statut {state.get('status')}, rien à reprendre.")
    return build_graph(store, agents, notifier).invoke(state)


def summarize(state: dict) -> str:
    lines = [f"exécution {state.get('run_id')} | dataset {state.get('dataset_name')} v{state.get('dataset_version')}",
             f"statut : {state.get('status')} (dernière étape : {state.get('current_step')})"]
    if state.get("error"):
        lines.append(f"erreur : {state['error']}")
    data = state.get("data") or {}
    if data:
        lines.append(f"tâche : {data.get('task_type')} | empreinte {str(data.get('dataset_hash'))[:19]}")
    best = (state.get("training") or {}).get("best")
    if best:
        lines.append(f"modèle retenu : {best['name']}")
    gate = state.get("gate")
    if gate:
        lines.append(f"quality gate : {gate['decision'].upper()}")
        lines += [f"  - {r}" for r in gate["reasons"]]
    if state.get("release"):
        lines.append(f"release : {state['release'].get('model_version')}")
    if state.get("status") == "WAITING_APPROVAL":
        lines.append(f"\nPour décider : python -m scripts.approve {state['run_id']} approved --by \"Votre nom\""
                     f"\nPuis reprendre : python -m orchestrator.graph resume {state['run_id']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orchestrator.graph")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("dataset")
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--mode", choices=["rules", "llm"], default=os.getenv("AGENT_MODE", "rules"))
    sub.add_parser("resume").add_argument("run_id")
    sub.add_parser("status").add_argument("run_id")
    sub.add_parser("list")
    args = parser.parse_args(argv)

    if args.cmd == "list":
        print("\n".join(MinioStore().list_runs()) or "aucune exécution")
        return 0
    try:
        if args.cmd == "run":
            state = start_run(args.dataset, args.version, args.mode)
        elif args.cmd == "resume":
            state = resume_run(args.run_id)
        else:
            state = MinioStore().load(args.run_id)
    except AgentError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    print("\n" + summarize(state))
    return {"FAILED": 1, "REJECTED": 2}.get(state.get("status"), 0)


if __name__ == "__main__":
    sys.exit(main())