"""Stage and release a public-CSV candidate across hosted Actions jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

PRIVATE = Path(".cd-local")
EVIDENCE = Path(".cd-evidence")

def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")

def stage():
    from core.storage import read_bytes
    from scripts.ci_csv_input import DATASET, read_config
    from core.runstore import MinioStore
    gate = json.loads(Path(".ci-evidence/gate.json").read_text())
    state = MinioStore().load(gate["run_id"])
    if state["dataset_name"] != DATASET or state["status"] != "WAITING_APPROVAL" or state["gate"]["decision"] != "promote":
        raise ValueError("Candidate is not eligible for human review.")
    uri = urlsplit(state["training"]["model_uri"])
    if uri.scheme != "s3" or uri.netloc != "model-registry":
        raise ValueError("Unexpected candidate location")
    digest = hashlib.sha256(read_bytes(uri.netloc, uri.path.lstrip("/"))).hexdigest()
    raw, cfg = read_config()
    EVIDENCE.mkdir(exist_ok=True)
    proof = {"actions_run_id": os.environ["GITHUB_RUN_ID"], "actions_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
             "git_sha": os.environ["GITHUB_SHA"], "pipeline_run_id": gate["run_id"], "model_sha256": digest,
             "dataset": DATASET, "input_csv": cfg["csv"], "target": cfg["target"],
             "csv_sha256": hashlib.sha256(raw).hexdigest(), "model": state["training"]["best"]["name"],
             "metric": state["qa"]["primary_metric"], "metrics": state["qa"]["metrics"],
             "status": "WAITING_APPROVAL"}
    write(EVIDENCE / "approval-request.json", proof)
    print("AWAITING_HUMAN " + json.dumps(proof))

def package():
    import io
    import pandas as pd
    from core.approval import write_approval
    from core.runstore import MinioStore
    from core.storage import read_bytes
    from orchestrator.graph import resume_run
    from scripts.deploy_release import approved_bundle, prepare
    from scripts.studio_sample import example
    from scripts.ci_csv_input import DATASET, read_config

    proof = json.loads((EVIDENCE/"approval-request.json").read_text())
    receipt = json.loads((PRIVATE/"approval.json").read_text())
    keys = ("actions_run_id", "actions_attempt", "git_sha", "pipeline_run_id", "model_sha256")
    if any(receipt.get(k) != proof.get(k) for k in keys) or receipt.get("decision") != "approved" or receipt.get("by") != "Ahmed":
        raise ValueError("No matching explicit approval")
    raw, cfg = read_config()
    if (proof["dataset"], proof["input_csv"], proof["target"], proof["csv_sha256"]) != (
        DATASET, cfg["csv"], cfg["target"], hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("Approved CSV does not match this checkout")
    rid = proof["pipeline_run_id"]
    store = MinioStore()
    state = store.load(rid)
    if (state.get("dataset_name") != DATASET or state.get("status") != "WAITING_APPROVAL"
        or state.get("gate", {}).get("decision") != "promote" or store.read_approval(rid)):
        raise ValueError("Run not waiting for a new human decision")
    candidate = urlsplit(state["training"]["model_uri"])
    actual = hashlib.sha256(read_bytes(candidate.netloc,candidate.path.lstrip("/"))).hexdigest()
    if actual != receipt["model_sha256"]:
        raise ValueError("Candidate changed after review")
    write_approval(rid, "approved", receipt["by"], "Explicit human approval for isolated GitHub Actions demo.")
    if resume_run(rid, store=store)["status"] != "SUCCEEDED":
        raise ValueError("Release registration failed")
    meta, schema, model = approved_bundle(rid)
    if meta["model_sha256"] != receipt["model_sha256"]:
        raise ValueError("Registered model differs from approved model")
    bundle = PRIVATE/"bundle"
    bundle.mkdir()
    image, service = prepare(bundle, meta, schema, model, "mlops-ci-csv", "mlops-ci")
    uri = urlsplit(state["data"]["clean_uri"])
    frame = pd.read_csv(io.BytesIO(read_bytes(uri.netloc,uri.path.lstrip("/"))))
    write(PRIVATE/"sample.json", example(frame, schema))
    write(PRIVATE/"plan.json", {"image":image, "service":service, "run_id":rid,
          "version":meta["model_version"], "model_sha256":meta["model_sha256"],
          "approved_by": receipt["by"], "input_csv": proof["input_csv"],
                                          "target": proof["target"], "csv_sha256": proof["csv_sha256"]})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["stage","package"])
    args=parser.parse_args()
    {"stage":stage,"package":package}[args.step]()

if __name__=="__main__":
    main()
