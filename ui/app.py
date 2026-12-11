"""Local Streamlit UI for the real, Silo-backed agent graph."""
from __future__ import annotations

import hashlib
import os
import re
from uuid import uuid4

import streamlit as st
import yaml

from core.approval import write_approval
from core.contract import AgentError, BUCKET_RAW, raw_key
from core.ingest import read_dataset_csv
from core.runstore import MinioStore
from core.storage import write_bytes, write_text
from orchestrator.graph import resume_run, start_run

MAX_BYTES = 10 * 1024 * 1024
STEPS = {
    "start": "Démarrage", "data": "Données", "training": "Entraînement",
    "qa": "Évaluation", "gate": "Contrôle qualité", "hold": "En attente d'approbation",
    "approval": "Décision humaine", "release": "Registre", "finish": "Terminé",
    "rejected": "Rejeté",
}


class ProgressStore(MinioStore):
    def __init__(self, panel):
        self.panel = panel

    def save(self, state):
        super().save(state)
        st.session_state["run_id"] = state["run_id"]
        step = STEPS.get(state.get("current_step"), state.get("current_step"))
        self.panel.info(f"{state['run_id']} · {step} · {state['status']}")


def choose(label, options, key):
    # No default target: a person must select the column explicitly.
    return st.selectbox(label, options, index=None, key=key)


def start_uploaded(filename, payload, target, sensitive, store):
    if not 0 < len(payload) <= MAX_BYTES:
        raise AgentError("Le CSV doit peser entre 1 octet et 10 Mio.")
    label = re.sub(r"[^a-z0-9]+", "-", filename.rsplit(".", 1)[0].lower()).strip("-")[:28]
    dataset = f"web-{label or 'csv'}-{uuid4().hex[:12]}"
    config = {"target": target, "task": "auto", "sensitive_features": sensitive}
    write_bytes(BUCKET_RAW, raw_key(dataset, 1), payload)
    write_text(BUCKET_RAW, raw_key(dataset, 1, "dataset.yaml"), yaml.safe_dump(config, allow_unicode=True))
    return start_run(dataset, store=store, config=config)


def render_results(state):
    st.subheader("Suivi de l'exécution")
    st.write(f"`{state['run_id']}` · {state['dataset_name']} · **{state['status']}**")
    if state.get("error"):
        st.error(state["error"])
    data = state.get("data") or {}
    if data.get("target"):
        st.write(f"Cible : {data['target']} · Tâche : {data.get('task_type', '—')}")
    gate = state.get("gate") or {}
    if gate:
        st.write(f"Contrôle qualité : **{gate['decision'].upper()}**")
        for reason in gate.get("reasons", []):
            st.text(reason)
    if state.get("release"):
        st.success(f"Version {state['release']['model_version']} enregistrée. Aucun déploiement Kubernetes n'est lancé par cette interface.")
    with st.expander("Journal des agents", expanded=True):
        for entry in state.get("decisions", []):
            st.text(f"{entry['agent']} · {entry['step']} · {entry['decision']}\n{entry['rationale']}")


def main():
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://127.0.0.1:9000")
    st.set_page_config(page_title="MLOps Agents")
    st.title("Pipeline MLOps multi-agents")
    st.caption("Déposez un CSV, confirmez la colonne à prédire et suivez les agents jusqu'à la décision.")
    panel = st.empty()
    store = ProgressStore(panel)
    source = st.file_uploader("Fichier CSV (10 Mio maximum)", type=["csv"])
    if source is not None:
        payload = source.getvalue()
        try:
            if not 0 < len(payload) <= MAX_BYTES:
                raise AgentError("Le CSV doit peser entre 1 octet et 10 Mio.")
            frame, info = read_dataset_csv(payload)
            if frame.empty or len(frame.columns) < 2 or not frame.columns.is_unique:
                raise AgentError("Il faut des lignes et au moins deux colonnes aux noms distincts.")
            for msg in info["warnings"]:
                st.warning(msg)
            st.dataframe(frame.head(10))
            columns = list(frame.columns)
            fingerprint = hashlib.sha256(payload).hexdigest()[:12]
            target = choose("Colonne à prédire", columns, "target_" + fingerprint)
            if target is not None:
                st.caption(f"{len(frame):,} lignes · {frame[target].nunique(dropna=True):,} valeurs distinctes pour la cible")
            sensitive = st.multiselect("Colonnes sensibles pour le contrôle d'équité (facultatif)", [c for c in columns if c != target], key=f"sensitive_{fingerprint}_{columns.index(target) if target else 'none'}")
            if st.button("Lancer les agents", type="primary", disabled=target is None):
                with st.spinner("Exécution des agents…"):
                    start_uploaded(source.name, payload, target, sensitive, store)
        except Exception as exc:
            st.error(f"Dépôt ou exécution impossible : {exc}")

    with st.form("open_run"):
        run_id = st.text_input("Rouvrir une exécution par son identifiant")
        reopen = st.form_submit_button("Ouvrir")
    if reopen:
        if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", run_id.strip()):
            st.error("Identifiant d'exécution invalide.")
        else:
            try:
                store.load(run_id.strip())
                st.session_state["run_id"] = run_id.strip()
            except AgentError as exc:
                st.error(str(exc))
    if "run_id" not in st.session_state:
        return
    try:
        state = store.load(st.session_state["run_id"])
        render_results(state)
        if state["status"] != "WAITING_APPROVAL":
            return
        rid = state["run_id"]
        recorded = store.read_approval(rid)
        if recorded:
            st.info(f"Décision enregistrée : {recorded['status']} ({recorded['by']}).")
            if st.button("Reprendre après la décision", key=f"resume_{rid}"):
                resume_run(rid, store=store)
                st.rerun()
            return
        with st.form(f"approval_{rid}"):
            person = st.text_input("Nom de la personne qui décide")
            comment = st.text_input("Commentaire (facultatif)")
            approve = st.form_submit_button("Approuver")
            reject = st.form_submit_button("Refuser")
        if approve or reject:
            fresh = store.load(rid)
            if fresh["status"] != "WAITING_APPROVAL" or store.read_approval(rid):
                st.warning("Une décision existe déjà ou l'exécution a changé. Rechargez la page.")
            else:
                write_approval(rid, "approved" if approve else "rejected", person, comment)
                resume_run(rid, store=store)
                st.rerun()
    except Exception as exc:
        st.error(f"Suivi ou décision impossible : {exc}")


if __name__ == "__main__":
    main()

