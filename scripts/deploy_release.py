"""Release an existing, approved model from Silo without retraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import yaml

from core.contract import BUCKET_REGISTRY, registry_prefix
from core.runstore import MinioStore
from core.storage import read_bytes, read_json

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{4}")
NAMESPACE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
REPOSITORY = re.compile(r"[a-z0-9][a-z0-9._-]*(?::[0-9]+)?(?:/[a-z0-9][a-z0-9._-]*)*")


def approved_bundle(run_id, store=None):
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid pipeline run ID")
    store = store or MinioStore()
    state = store.load(run_id)
    approval = store.read_approval(run_id) or {}
    if (state.get("run_id") != run_id or state.get("status") != "SUCCEEDED"
        or (state.get("gate") or {}).get("decision") != "promote"
        or (state.get("approval") or {}).get("status") != "approved"
        or approval.get("status") != "approved" or not approval.get("by")):
        raise ValueError("The exact run must have succeeded after human approval")
    name, version = state["dataset_name"], state["release"]["model_version"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not re.fullmatch(r"v[1-9]\d*", version):
        raise ValueError("Invalid registry path")
    prefix = registry_prefix(name, version)
    meta = read_json(BUCKET_REGISTRY, f"{prefix}/metadata.json")
    if (meta.get("run_id") != run_id or meta.get("dataset_name") != name
        or meta.get("dataset_hash") != state["data"]["dataset_hash"]
        or meta.get("gate_decision") != "promote" or meta.get("approved_by") != approval["by"]
        or meta.get("approved_at") != approval.get("at")):
        raise ValueError("Registry metadata does not match the approved run")
    schema = read_json(BUCKET_REGISTRY, f"{prefix}/schema.json")
    if schema["target"] != meta["target"] or schema["task_type"] != meta["task_type"]:
        raise ValueError("Registry schema does not match the release")
    model = read_bytes(BUCKET_REGISTRY, f"{prefix}/model.joblib")
    if not model:
        raise ValueError("Empty model artifact")
    digest = hashlib.sha256(model).hexdigest()
    if meta.get("model_sha256", digest) != digest:
        raise ValueError("Model checksum mismatch")
    return {**meta, "model_version": version, "model_sha256": digest}, schema, model


def prepare(directory, meta, schema, model, repository, namespace, push=False):
    if not REPOSITORY.fullmatch(repository) or not NAMESPACE.fullmatch(namespace):
        raise ValueError("Invalid image repository or namespace")
    if push and "/" not in repository:
        raise ValueError("With --push, provide an explicit registry/repository")
    if push:
        registry = repository.split("/", 1)[0]
        if registry == "localhost" or not ("." in registry or ":" in registry):
            raise ValueError("Specify a registry host accessible to the Kubernetes nodes")
    image = f"{repository}:{meta['model_version']}-{meta['run_id']}-{meta['model_sha256'][:8]}"
    versions = meta.get("versions") or {}
    if not re.fullmatch(r"3\.12\.\d+", str(versions.get("python", ""))):
        raise ValueError("The serving image expects a model trained with Python 3.12")
    pins = {"scikit-learn": versions.get("scikit_learn"), "pandas": versions.get("pandas"),
            "numpy": versions.get("numpy")}
    if not all(re.fullmatch(r"\d+\.\d+\.\d+(?:[a-z]+\d+)?", str(v)) for v in pins.values()):
        raise ValueError("Training dependency versions are missing or invalid")
    requirements = [f"{k}=={v}" for k, v in pins.items()]
    requirements += ["joblib>=1.4,<2", "fastapi>=0.110,<1", "uvicorn>=0.27,<1"]
    bundle = directory / "model"
    bundle.mkdir()
    (bundle / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (bundle / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (bundle / "model.joblib").write_bytes(model)
    (directory / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    for filename in ("app.py", "Dockerfile"):
        shutil.copyfile(ROOT / "serving" / filename, directory / filename)
    service = "mlops-" + hashlib.sha256(meta["dataset_name"].encode()).hexdigest()[:12]
    deploy, svc = list(yaml.safe_load_all((ROOT / "k8s/deployment.yaml").read_text(encoding="utf-8")))
    labels = {"app": service}
    for item in (deploy, svc):
        item["metadata"].update(name=service, namespace=namespace)
    deploy["spec"]["selector"]["matchLabels"] = labels
    deploy["spec"]["template"]["metadata"]["labels"] = labels
    container = deploy["spec"]["template"]["spec"]["containers"][0]
    container.update(image=image, imagePullPolicy="IfNotPresent" if push else "Never")
    svc["spec"]["selector"] = labels
    (directory / "deployment.yaml").write_text(
        yaml.safe_dump_all([deploy, svc], sort_keys=False), encoding="utf-8")
    return image, service


def execute(args):
    result = subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout


def smoke(kube, service, sample, meta):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(kube + ["port-forward", "service/" + service, f"{port}:80",
                                    "--address=127.0.0.1"], stdout=subprocess.DEVNULL)
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/predict",
                    json.dumps({"features": sample}).encode(),
                    {"Content-Type": "application/json"}, method="POST")
        for attempt in range(20):
            if proc.poll() is not None:
                raise RuntimeError("Kubernetes port-forward did not start")
            try:
                with urllib.request.urlopen(request, timeout=3) as response:
                    data = json.load(response)
                break
            except (TimeoutError, urllib.error.URLError):
                if attempt == 19:
                    raise
                time.sleep(0.5)
        if (data.get("run_id") != meta["run_id"] or data.get("model_sha256") != meta["model_sha256"]
            or "prediction" not in data):
            raise RuntimeError("Prediction was not returned by the approved artifact")
        return data
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def apply(directory, image, service, meta, sample, context, namespace, push):
    kube = ["kubectl", "--context", context, "-n", namespace]
    deploy = "deployment/" + service
    execute(kube + ["get", "namespace", namespace, "-o", "name"])
    old = execute(kube + ["get", deploy, "--ignore-not-found", "-o", "json"])
    revision = json.loads(old)["metadata"].get("annotations", {}).get("deployment.kubernetes.io/revision") if old else None
    if old and not (revision and revision.isdigit()):
        raise ValueError("Existing deployment has no rollback revision")
    label = "mlops.model.sha256"
    images = execute(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"])
    if image in images.splitlines():
        existing = execute(["docker", "image", "inspect", "--format",
                            "{{index .Config.Labels \"" + label + "\"}}", image]).strip()
        if existing != meta["model_sha256"]:
            raise ValueError("Existing image tag differs; it will not be overwritten")
    else:
        execute(["docker", "build", "--pull=false", "--label", label + "=" + meta["model_sha256"],
                 "-t", image, str(directory)])
    if push:
        execute(["docker", "push", image])
    manifest = str(directory / "deployment.yaml")
    try:
        execute(kube + ["apply", "-f", manifest])
        execute(kube + ["rollout", "status", deploy, "--timeout=180s"])
        return smoke(kube, service, sample, meta)
    except Exception:
        if revision:
            execute(kube + ["rollout", "undo", deploy, "--to-revision", revision])
            execute(kube + ["rollout", "status", deploy, "--timeout=180s"])
        else:
            execute(kube + ["delete", "-f", manifest, "--ignore-not-found=true", "--wait=false"])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--repository", default="mlops-approved-serving")
    parser.add_argument("--namespace", default="mlops")
    parser.add_argument("--context")
    parser.add_argument("--sample", type=Path, help="JSON object with feature names and values")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    if args.apply and (not args.context or not args.sample):
        parser.error("--apply requires --context and --sample")
    if args.push and not args.apply:
        parser.error("--push requires --apply")
    meta, schema, model = approved_bundle(args.run_id)
    sample = json.loads(args.sample.read_text(encoding="utf-8-sig")) if args.sample else None
    if args.sample and (not isinstance(sample, dict) or set(sample) != {f["name"] for f in schema["features"]}):
        parser.error("--sample must contain all and only the schema's feature names")
    with tempfile.TemporaryDirectory(prefix="mlops-release-") as temp:
        path = Path(temp)
        image, service = prepare(path, meta, schema, model, args.repository, args.namespace, args.push)
        if not args.apply:
            print(json.dumps({"mode": "plan", "run_id": args.run_id, "image": image, "service": service,
                              "model_sha256": meta["model_sha256"], "namespace": args.namespace}))
            return
        print(json.dumps(apply(path, image, service, meta, sample, args.context, args.namespace, args.push)))


if __name__ == "__main__":
    main()
