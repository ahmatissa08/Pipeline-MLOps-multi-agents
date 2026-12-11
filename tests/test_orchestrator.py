"""Tests de l'orchestrateur, du Release (préconditions) et des utilitaires (aucun accès réseau).

Lancer : python -m pytest tests/test_orchestrator.py -v
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agents import release_agent
from core.approval import write_approval
from core.contract import AgentError, make_decision
from core.notify import message, notify
from core.runstore import MemoryStore
from orchestrator.graph import read_git_head, resume_run, start_run, summarize


def fakes(calls, gate_decision="promote", fail_in=None, boom_in=None):
    def make(name, update):
        def fn(state):
            calls.append(name)
            if name == fail_in:
                raise AgentError(f"{name} a échoué volontairement")
            if name == boom_in:
                raise ValueError("boum")
            return {**update, "decisions": [make_decision(name, "test", "ok", "faux agent")]}
        return fn

    return {
        "data": make("data", {"data": {"dataset_hash": "sha256:x", "task_type": "binary", "target": "y"}}),
        "training": make("training", {"training": {"model_uri": "s3://b/k", "best": {"name": "m"}}}),
        "qa": make("qa", {"qa": {}}),
        "gate": make("gate", {"gate": {"decision": gate_decision, "reasons": ["ÉCHEC : trop biaisé"]
                                       if gate_decision == "reject" else [], "checks": {}}}),
        "release": make("release", {"release": {"model_version": "v1"}}),
    }


class Notifier:
    def __init__(self):
        self.events = []

    def __call__(self, event, state):
        self.events.append(event)


def lancer(**kw):
    calls, store, notifier = [], MemoryStore(), Notifier()
    state = start_run("wine", 1, store=store, agents=fakes(calls, **kw), notifier=notifier, config={})
    return calls, store, notifier, state


# --- chemin nominal en deux phases -------------------------------------------------
def test_phase_a_s_arrete_en_attente_d_approbation():
    calls, store, notifier, state = lancer()
    assert calls == ["data", "training", "qa", "gate"]  # pas de release sans humain
    assert state["status"] == "WAITING_APPROVAL" and notifier.events == ["WAITING_APPROVAL"]
    assert store.load(state["run_id"])["status"] == "WAITING_APPROVAL"


def test_reprise_sans_decision_reste_en_attente_puis_approuvee_va_jusqu_au_bout():
    calls, store, notifier, state = lancer()
    run_id = state["run_id"]
    again = resume_run(run_id, store=store, agents=fakes(calls), notifier=notifier)
    assert again["status"] == "WAITING_APPROVAL" and "release" not in calls
    store.set_approval(run_id, {"status": "approved", "by": "Ahmat", "at": "t", "comment": "ok"})
    final = resume_run(run_id, store=store, agents=fakes(calls), notifier=notifier)
    assert final["status"] == "SUCCEEDED" and calls[-1] == "release"
    assert notifier.events[-1] == "SUCCEEDED"
    sources = [d["source"] for d in final["decisions"]]
    assert "human" in sources and final["decisions"][0]["agent"] == "orchestrator"
    agents_vus = [d["agent"] for d in final["decisions"]]
    assert agents_vus.index("data") < agents_vus.index("gate") < agents_vus.index("release")


def test_etat_persiste_apres_chaque_etape():
    _, store, _, state = lancer()
    steps = [h["current_step"] for h in store.history if h["run_id"] == state["run_id"]]
    assert steps[:6] == ["start", "data", "training", "qa", "gate", "hold"]


# --- arrêts -------------------------------------------------------------------------
def test_gate_reject_arrete_sans_release():
    calls, store, notifier, state = lancer(gate_decision="reject")
    assert state["status"] == "REJECTED" and "release" not in calls
    assert notifier.events == ["REJECTED"]
    assert "trop biaisé" in state["decisions"][-1]["rationale"]
    with pytest.raises(AgentError):
        resume_run(state["run_id"], store=store, agents=fakes(calls), notifier=notifier)


def test_echec_d_un_agent_arrete_le_pipeline_et_notifie():
    calls, store, notifier, state = lancer(fail_in="training")
    assert state["status"] == "FAILED" and "qa" not in calls and "gate" not in calls
    assert state["error"].startswith("training") and notifier.events == ["FAILED"]
    assert store.load(state["run_id"])["status"] == "FAILED"


def test_erreur_imprevue_est_traitee_comme_un_echec():
    calls, _, notifier, state = lancer(boom_in="qa")
    assert state["status"] == "FAILED" and "ValueError" in state["error"] and notifier.events == ["FAILED"]


def test_refus_humain_arrete_sans_release():
    calls, store, notifier, state = lancer()
    store.set_approval(state["run_id"], {"status": "rejected", "by": "Hereta", "at": "t", "comment": "biais"})
    final = resume_run(state["run_id"], store=store, agents=fakes(calls), notifier=notifier)
    assert final["status"] == "REJECTED" and "release" not in calls
    assert "Hereta" in final["decisions"][-1]["rationale"]


# --- Release : préconditions (défense en profondeur) ---------------------------------
BASE = {"dataset_name": "wine", "data": {}, "training": {}, "qa": {},
        "gate": {"decision": "promote"}, "approval": {"status": "approved", "by": "x"}}


@pytest.mark.parametrize("changes", [
    {"approval": None}, {"approval": {"status": "pending"}}, {"approval": {"status": "rejected", "by": "x"}},
    {"gate": {"decision": "reject"}}, {"gate": None}, {"data": None},
])
def test_release_refuse_sans_gate_ni_approbation(changes):
    with pytest.raises(AgentError):
        release_agent.run({**BASE, **changes})


def test_versions_du_registre():
    keys = ["wine/v1/model.joblib", "wine/v2/metadata.json", "wine/candidates/x/model.joblib",
            "wine/production.json", "wine2/v9/model.joblib"]
    assert release_agent.next_version("wine", keys) == "v3"
    assert release_agent.next_version("wine", []) == "v1"
    assert release_agent.next_version("a.b", ["a.b/v4/x", "aXb/v7/x"]) == "v5"


def test_schema_depuis_le_profil():
    profile = {"columns": {"age": {"kind": "numeric", "dtype": "int64", "n_missing": 0},
                           "ville": {"kind": "categorical", "dtype": "str", "n_missing": 3}}}
    schema = release_agent.build_schema(profile, "y", "binary")
    assert schema["features"] == [{"name": "age", "kind": "numeric", "dtype": "int64"},
                                  {"name": "ville", "kind": "categorical", "dtype": "str"}]


# --- approbation, commit, notification ---------------------------------------------
def test_approbation_invalide_refusee_avant_toute_ecriture():
    with pytest.raises(AgentError):
        write_approval("r", "peut-etre", "Ahmat")
    with pytest.raises(AgentError):
        write_approval("r", "approved", "  ")


def test_lecture_du_commit_sans_git(tmp_path):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text("abc1234def5678\n")
    assert read_git_head(tmp_path) == "abc1234"
    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text("# pack\nfff9999aaa111 refs/heads/main\n")
    assert read_git_head(tmp_path) == "fff9999"
    (git / "HEAD").write_text("0123456789abcdef\n")  # HEAD détachée
    assert read_git_head(tmp_path) == "0123456"
    assert read_git_head(tmp_path / "absent") is None


def test_webhook_recoit_le_message_et_une_panne_ne_bloque_pas(monkeypatch):
    recu = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            recu.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.handle_request, daemon=True).start()
    monkeypatch.setenv("NOTIFY_WEBHOOK_URL", f"http://127.0.0.1:{server.server_port}/hook")
    notify("FAILED", {"run_id": "r1", "dataset_name": "wine", "error": "qa : boum"})
    server.server_close()
    assert recu and recu[0]["status"] == "FAILED" and "boum" in recu[0]["text"]
    monkeypatch.setenv("NOTIFY_WEBHOOK_URL", "http://127.0.0.1:1/absent")
    notify("FAILED", {"run_id": "r2"})  # ne lève pas


def test_message_d_attente_donne_la_commande_d_approbation():
    assert "scripts.approve r9" in message("WAITING_APPROVAL", {"run_id": "r9"})


def test_resume_affiche_la_marche_a_suivre():
    _, _, _, state = lancer()
    assert "scripts.approve" in summarize(state) and "orchestrator.graph resume" in summarize(state)