"""Dashboard HTML local, connecté au vrai pipeline. Démarrer avec python -m ui.dashboard."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4


from ui import studio_deployment

MAX = 10 * 1024 * 1024
RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
JOB_ID = re.compile(r"[0-9a-f]{32}")
ROOT = Path(__file__).with_name("dashboard_assets")
LOCK = threading.RLock()
ACTIVE = threading.Lock()
JOBS = OrderedDict()
log = logging.getLogger(__name__)


def inspect_csv(body):
    """Read a bounded sample; the agents still validate and ingest the full CSV."""
    import io
    import pandas as pd
    from core.contract import AgentError
    from core.ingest import decode_bytes, sniff_delimiter

    if not body:
        raise ValueError("Le CSV est vide.")
    try:
        text, encoding = decode_bytes(body)
    except AgentError as exc:
        raise ValueError(str(exc)) from exc
    sep = sniff_delimiter(text)
    warnings = []
    limit = 25
    try:
        try:
            frame = pd.read_csv(io.StringIO(text), sep=sep, nrows=limit, dtype=str)
        except pd.errors.ParserError:
            frame = pd.read_csv(io.StringIO(text), sep=sep, nrows=limit, dtype=str,
                                engine="python", on_bad_lines="skip")
            warnings.append("Aperçu partiel : la vérification complète se fera dans l’agent Data.")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError("Aucune ligne CSV lisible. Vérifiez le séparateur et les guillemets.") from exc
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty or len(frame.columns) < 2 or not frame.columns.is_unique:
        raise ValueError("Il faut des lignes et au moins deux colonnes aux noms distincts.")
    if encoding not in ("utf-8", "utf-8-sig"):
        warnings.append(f"Encodage détecté : {encoding}.")
    if sep != ",":
        warnings.append("Séparateur détecté : " + ("tabulation" if sep == chr(9) else repr(sep)) + ".")
    preview = json.loads(frame.iloc[:5,:8].to_json(orient="values", force_ascii=False))
    return {"columns": list(frame.columns), "rows": len(frame) if len(frame) < limit and not
            any("Aperçu partiel" in msg for msg in warnings) else None,
            "preview": [[str(v)[:180] if v is not None else None for v in row] for row in preview],
            "warnings": warnings}


class TrackingStore:
    def __init__(self, job):
        from core.runstore import MinioStore
        self.job = job
        self.base = MinioStore()

    def load(self, key):
        return self.base.load(key)

    def read_approval(self, key):
        return self.base.read_approval(key)

    def save(self, state):
        self.base.save(state)
        with LOCK:
            self.job["state"] = state
            self.job["run_id"] = state["run_id"]


def phase(job, name, work):
    with LOCK:
        entry = job["phases"][name] = {"kind": "running", "since": time.monotonic()}
    try:
        result = work()
    except Exception:
        with LOCK:
            entry.update(kind="error", duration=time.monotonic() - entry["since"])
        raise
    with LOCK:
        entry.update(kind="done", duration=time.monotonic() - entry["since"])
    return result


def tracked_agents(job):
    from orchestrator.graph import default_agents

    def wrap(name, fn):
        return lambda state: phase(job, name, lambda: fn(state))
    return {name: wrap(name, fn) for name, fn in default_agents().items()}


def safe_state(state):
    result = {k: state[k] for k in ("run_id", "dataset_name", "dataset_version", "status",
              "current_step", "gate", "decisions", "approval", "release") if k in state}
    result["data"] = {k: (state.get("data") or {}).get(k) for k in ("target", "task_type")}
    training = state.get("training") or {}
    if training:
        result["training"] = {"best_model_name": (training.get("best") or {}).get("name")}
    qa = state.get("qa") or {}
    if qa:
        primary = qa.get("primary_metric")
        metrics = qa.get("metrics") or {}
        score = metrics.get(primary)
        result["qa"] = {"metric": primary, "score": score if isinstance(score, (int, float))
                        and math.isfinite(score) else None}
    # Les exceptions internes peuvent contenir de la configuration; voir le terminal.
    result["error"] = bool(state.get("error"))
    return result


def view(job):
    with LOCK:
        phases = {}
        for name, value in job["phases"].items():
            seconds = value.get("duration", time.monotonic() - value["since"])
            phases[name] = {"kind": value["kind"], "seconds": round(seconds, 2)}
        return {"job_id": job["job_id"], "filename": job["filename"],
                "run_id": job.get("run_id"), "busy": job["busy"], "problem": job.get("problem"),
                "seconds": round((job.get("end") or time.monotonic()) - job["start"], 2),
                "phases": phases, "state": safe_state(job.get("state") or {}),
                "decision": job.get("decision")}


def background(filename, work, state=None, old=None):
    if not ACTIVE.acquire(blocking=False):
        raise ValueError("Un pipeline tourne déjà. Attendez sa fin ou rouvrez son exécution.")
    with LOCK:
        if old is None:
            job = {"job_id": uuid4().hex, "filename": filename, "phases": {},
                   "start": time.monotonic(), "state": state or {}, "busy": True}
            if state:
                job["run_id"] = state["run_id"]
            JOBS[job["job_id"]] = job
            while len(JOBS) > 20:
                JOBS.popitem(last=False)
        else:
            job = old
            # Le délai de décision n'est pas du temps de calcul.
            if job.get("end"):
                job["start"] += time.monotonic() - job["end"]
            job.update(busy=True, end=None, problem=None)

    def run():
        try:
            work(job)
        except Exception:
            log.exception("Erreur d'exécution")
            with LOCK:
                job["problem"] = "L’exécution a été interrompue. Consultez le terminal pour le détail."
        finally:
            with LOCK:
                job.update(busy=False, end=time.monotonic())
            ACTIVE.release()

    threading.Thread(target=run, daemon=True, name="mlops-pipeline").start()
    return job


def no_notification(*args, **kwargs):
    # Cette console locale ne contacte aucun service de notification.
    pass


def run_csv(job, filename, body, target, sensitive):
    import yaml
    from core.contract import BUCKET_RAW, raw_key
    from core.storage import write_bytes, write_text
    from orchestrator.graph import start_run

    dataset = "web-" + (re.sub(r"[^a-z0-9]+", "-", filename.rsplit(".", 1)[0].lower()).strip("-")[:28]
                        or "csv") + "-" + uuid4().hex[:12]
    config = {"target": target, "task": "auto", "sensitive_features": sensitive}

    def upload():
        write_bytes(BUCKET_RAW, raw_key(dataset, 1), body)
        write_text(BUCKET_RAW, raw_key(dataset, 1, "dataset.yaml"), yaml.safe_dump(config, allow_unicode=True))

    phase(job, "upload", upload)
    start_run(dataset, store=TrackingStore(job), agents=tracked_agents(job),
              notifier=no_notification, config=config)


def find_job(key):
    with LOCK:
        return JOBS.get(key) or next((j for j in reversed(JOBS.values()) if j.get("run_id") == key), None)


def refresh_waiting(job, make_store=None):
    """Refresh an idle in-memory run that another client may continue."""
    with LOCK:
        previous = job.get("state") or {}
        if job.get("busy") or previous.get("status") not in ("WAITING_APPROVAL", "RUNNING"):
            return
        rid = job.get("run_id")
        if not rid:
            return
    if make_store is None:
        from core.runstore import MinioStore
        make_store = MinioStore
    store = make_store()
    current = store.load(rid)
    decision = (store.read_approval(rid) if current.get("status") == "WAITING_APPROVAL"
                else current.get("approval"))
    if current.get("run_id") != rid:
        raise ValueError("État d’exécution incohérent.")
    with LOCK:
        # A concurrent local worker always owns its newest state.
        if not job.get("busy") and job.get("state") is previous:
            job.update(state=current, decision=decision)
            if current.get("status") in ("SUCCEEDED", "REJECTED", "FAILED"):
                job.pop("problem", None)


def recent_runs():
    from core.runstore import MinioStore
    return sorted({rid for rid in MinioStore().list_runs() if RUN_ID.fullmatch(rid)}, reverse=True)[:20]


class Handler(BaseHTTPRequestHandler):
    server_version = "MLOpsDashboard/1"

    def setup(self):
        super().setup()
        self.connection.settimeout(25)

    def write_content(self, code, media, body):
        self.send_response(code)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, result, code=200):
        self.write_content(code, "application/json; charset=utf-8",
                           json.dumps(result, ensure_ascii=False, default=str, allow_nan=False).encode())

    def local(self):
        host = self.headers.get("Host", "")
        name = host.rsplit(":", 1)[0] if ":" in host else host
        origin = self.headers.get("Origin")
        return (name in ("localhost", "127.0.0.1") and
                (origin is None or origin == "http://" + host))

    def body(self, media, limit):
        if self.headers.get_content_type() != media:
            raise ValueError("Format de requête non pris en charge.")
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= limit:
            raise ValueError("Fichier vide ou trop volumineux (CSV : maximum 10 Mio).")
        return self.rfile.read(size)

    def do_GET(self):
        if not self.local():
            return self.answer({"message": "Accès local uniquement."}, 403)
        path = urlsplit(self.path).path
        files = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                 "/app.js": ("app.js", "text/javascript")}
        if path in files:
            name, media = files[path]
            return self.write_content(200, media + "; charset=utf-8", (ROOT / name).read_bytes())
        match = re.fullmatch(r"/api/runs/(\d{8}-\d{6}-[0-9a-f]{4})/deployment", path)
        if match:
            try:
                return self.answer(studio_deployment.status(match[1]))
            except Exception:
                log.exception("Lecture du suivi du déploiement")
                return self.answer({"message": "Suivi du déploiement indisponible."}, 503)
        if path == "/api/history":
            try:
                return self.answer({"runs": recent_runs()})
            except Exception:
                log.exception("Lecture de l’historique")
                return self.answer({"message": "Historique momentanément indisponible."}, 503)
        key = path.removeprefix("/api/runs/")
        if path.startswith("/api/runs/") and (RUN_ID.fullmatch(key) or JOB_ID.fullmatch(key)):
            job = find_job(key)
            if job:
                try:
                    refresh_waiting(job)
                except Exception:
                    log.exception("Resynchronisation du run")
                    return self.answer({"message": "État non actualisé. Réessayez."}, 503)
                return self.answer(view(job))
            if RUN_ID.fullmatch(key):
                try:
                    from core.runstore import MinioStore
                    store = MinioStore()
                    state = store.load(key)
                    decision = store.read_approval(key) if state["status"] == "WAITING_APPROVAL" else None
                    return self.answer({"job_id": None, "run_id": key, "filename": state["dataset_name"],
                                        "busy": False, "seconds": None, "phases": {},
                                        "state": safe_state(state), "decision": decision})
                except Exception:
                    log.exception("Lecture MinIO")
                    return self.answer({"message": "Exécution introuvable ou stockage indisponible."}, 404)
        return self.answer({"message": "Page ou exécution introuvable."}, 404)

    def do_POST(self):
        if not self.local() or self.headers.get("X-MLOps-Local") != "1":
            return self.answer({"message": "Accès local uniquement."}, 403)
        path = urlsplit(self.path).path
        try:
            deploy = re.fullmatch(r"/api/runs/(\d{8}-\d{6}-[0-9a-f]{4})/deployment", path)
            if deploy:
                if json.loads(self.body("application/json", 128)) != {"confirm": True}:
                    raise ValueError("Confirmez le déploiement de cette version.")
                studio_deployment.dispatch(deploy[1])
                return self.answer(studio_deployment.status(deploy[1]), 202)
            if path == "/api/preview":
                return self.answer(inspect_csv(self.body("application/octet-stream", MAX)))
            if path == "/api/runs":
                data = self.body("application/octet-stream", MAX)
                meta = json.loads(unquote(self.headers.get("X-Dataset", "")))
                filename, target, sensitive = meta["filename"], meta["target"], meta["sensitive"]
                columns = inspect_csv(data)["columns"]
                if (not isinstance(filename, str) or not filename.lower().endswith(".csv") or len(filename) > 250
                        or target not in columns or not isinstance(sensitive, list)
                        or any(c not in columns or c == target for c in sensitive)):
                    raise ValueError("Sélectionnez une colonne cible et vérifiez les paramètres du CSV.")
                job = background(filename, lambda j: run_csv(j, filename, data, target, sensitive))
                return self.answer(view(job), 202)
            match = re.fullmatch(r"/api/runs/(\d{8}-\d{6}-[0-9a-f]{4})/decision", path)
            if match:
                key = match[1]
                req = json.loads(self.body("application/json", 4096))
                action, by, comment = req["action"], req.get("by", ""), req.get("comment", "")
                if (action not in ("approved", "rejected", "resume") or not isinstance(by, str)
                        or not isinstance(comment, str) or (action != "resume" and not by.strip())
                        or len(by) > 100 or len(comment) > 500):
                    raise ValueError("Vérifiez le nom et le commentaire avant de confirmer.")
                from core.runstore import MinioStore
                store = MinioStore()
                try:
                    state = store.load(key)
                except Exception as exc:
                    raise ValueError("Exécution introuvable ou stockage indisponible.") from exc
                if state["status"] != "WAITING_APPROVAL":
                    raise ValueError("Cette exécution n’attend plus de décision.")

                def decide(job):
                    from core.approval import write_approval
                    from orchestrator.graph import resume_run

                    def record():
                        fresh = store.load(key)
                        if fresh["status"] != "WAITING_APPROVAL":
                            raise ValueError("L’exécution a changé.")
                        existing = store.read_approval(key)
                        if action == "resume":
                            if not existing:
                                raise ValueError("Aucune décision enregistrée.")
                            return existing
                        if existing:
                            raise ValueError("Une décision est déjà enregistrée.")
                        return write_approval(key, action, by, comment)

                    existing = phase(job, "approval", record)
                    with LOCK:
                        job["decision"] = existing
                    resume_run(key, store=TrackingStore(job), agents=tracked_agents(job),
                               notifier=no_notification)

                job = background(state["dataset_name"], decide, state, find_job(key))
                return self.answer(view(job), 202)
            return self.answer({"message": "Action inconnue."}, 404)
        except (ValueError, TypeError, KeyError, csv.Error) as exc:
            return self.answer({"message": str(exc)[:320]}, 400)
        except Exception:
            log.exception("Erreur API")
            return self.answer({"message": "Impossible de traiter la demande. Consultez le terminal."}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1",
                        help="Utiliser 0.0.0.0 uniquement dans Docker, avec un port publié sur 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8503)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://127.0.0.1:9000")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Console MLOps : http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

