"""Optional GitHub delivery bridge for the local Studio server."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, HTTPRedirectHandler, build_opener

PROOF_STEP = "Deploy and verify approved model"
SUCCESS = ("verified", "failed")
_lock = threading.RLock()
_cache = {}


class DeploymentError(ValueError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def config():
    repo = os.getenv("STUDIO_GITHUB_REPOSITORY", "").strip()
    ref = os.getenv("STUDIO_GITHUB_REF", "").strip()
    token = os.getenv("STUDIO_GITHUB_TOKEN", "").strip()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII) or not ref or not token:
        return None
    return repo, ref, token


def github(settings, route, data=None):
    repo, _, token = settings
    req = Request("https://api.github.com/repos/" + repo + route,
                  data=json.dumps(data).encode() if data is not None else None,
                  headers={"Accept": "application/vnd.github+json",
                           "X-GitHub-Api-Version": "2026-03-10",
                           "Authorization": "Bearer " + token,
                           "Content-Type": "application/json", "User-Agent": "MLOps-Studio"})
    with build_opener(NoRedirect).open(req, timeout=12) as response:
        return json.load(response)


def lookup(rid):
    from botocore.exceptions import ClientError
    from core.contract import BUCKET_RUNS
    from core.storage import read_json
    try:
        return read_json(BUCKET_RUNS, rid + "/studio-deployment.json")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
            return None
        raise


def save(rid, record):
    from core.contract import BUCKET_RUNS
    from core.storage import write_json
    write_json(BUCKET_RUNS, rid + "/studio-deployment.json", record)


def registered_approval(state):
    return (state.get("status") == "SUCCEEDED"
            and (state.get("approval") or {}).get("status") == "approved"
            and (state.get("gate") or {}).get("decision") == "promote"
            and bool((state.get("release") or {}).get("model_version")))


def authorize(rid):
    from core.runstore import MinioStore
    store = MinioStore()
    state = store.load(rid)
    recorded = store.read_approval(rid) or {}
    approval = state.get("approval") or {}
    return (state.get("run_id") == rid and registered_approval(state)
            and recorded.get("status") == "approved" and bool(recorded.get("by"))
            and recorded.get("at") == approval.get("at") and recorded.get("by") == approval.get("by"))


def dispatch(rid):
    settings = config()
    if not settings:
        raise DeploymentError("GitHub Actions n’est pas configuré pour Studio.")
    with _lock:
        if not authorize(rid):
            raise DeploymentError("Ce modèle doit être approuvé et enregistré avant le déploiement.")
        previous = lookup(rid)
        if previous:
            raise DeploymentError("Une demande existe déjà pour cette exécution. Consultez son suivi.")
        repo, ref, _ = settings
        record = {"status": "unknown", "repository": repo,
                  "message": "Envoi en cours ou non confirmé. Ne pas déclencher un deuxième déploiement."}
        # Persist intent before sending. An ambiguous network failure must never duplicate a rollout.
        save(rid, record)
        try:
            answer = github(settings, "/actions/workflows/studio-delivery.yml/dispatches",
                            {"ref": ref, "inputs": {"phase": "deploy", "run_id": rid}})
            gh_id = answer.get("workflow_run_id")
            if type(gh_id) is not int or gh_id <= 0:
                return record
        except HTTPError as exc:
            if exc.code in (401, 403, 404, 422):
                record.update(status="not_sent",
                              message=f"GitHub a refusé la demande (HTTP {exc.code}).")
                save(rid, record)
            return record
        except (URLError, TimeoutError, ValueError, OSError):
            return record
        record.update(status="queued", github_id=gh_id, message="Workflow demandé à GitHub Actions.")
        save(rid, record)
        return record


def status(rid):
    settings = config()
    record = lookup(rid)
    if record is None:
        return {"status": "ready" if settings else "disabled"}
    repo, gh_id = record.get("repository"), record.get("github_id")
    public = {k: record[k] for k in ("status", "message") if k in record}
    if not (type(gh_id) is int and gh_id > 0 and isinstance(repo, str)
            and re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)):
        return public
    public["url"] = f"https://github.com/{repo}/actions/runs/{gh_id}"
    if not settings or settings[0] != repo or record.get("status") in SUCCESS:
        return public
    with _lock:
        if time.monotonic() - _cache.get(rid, 0) < 9:
            return public
        _cache[rid] = time.monotonic()
        if len(_cache) > 256:
            _cache.pop(next(iter(_cache)))
        route = f"/actions/runs/{gh_id}"
        try:
            run = github(settings, route)
            if run.get("status") != "completed":
                return {**public, "status": "running" if run.get("status") == "in_progress" else "queued",
                        "message": "GitHub Actions traite la demande."}
            jobs = github(settings, route + "/jobs").get("jobs", [])
        except (URLError, TimeoutError, ValueError, OSError):
            return {**public, "message": "Suivi GitHub temporairement indisponible."}
        proof = any(job.get("conclusion") == "success"
                    and any(step.get("name") == PROOF_STEP and step.get("conclusion") == "success"
                            for step in job.get("steps", [])) for job in jobs)
        if run.get("conclusion") == "success" and proof:
            record.update(status="verified", message="Déployé et vérifié : /predict a répondu pour ce modèle.")
        else:
            record.update(status="failed", message="Déploiement non vérifié. Consultez les étapes dans GitHub Actions.")
        save(rid, record)
        return {**public, "status": record["status"], "message": record["message"]}
