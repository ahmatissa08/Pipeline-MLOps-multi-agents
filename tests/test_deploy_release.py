import hashlib
from pathlib import Path

import pytest
import yaml

from scripts import deploy_release as deployment

ID = "20261210-163916-e992"
SCHEMA = {"target": "class", "task_type": "binary", "features": [{"name": "age"}]}
META = {"run_id": ID, "dataset_name": "adult", "dataset_hash": "sha256:test",
        "target": "class", "task_type": "binary", "gate_decision": "promote",
        "approved_by": "Ahmed", "approved_at": "today",
        "versions": {"python": "3.12.16", "pandas": "3.0.6",
                     "scikit_learn": "1.9.1", "numpy": "2.5.5"}}


class Store:
    decision = "approved"

    def load(self, id_):
        return {"run_id": id_, "status": "SUCCEEDED",
                "dataset_name": "adult", "data": {"dataset_hash": "sha256:test"},
                "gate": {"decision": "promote"}, "approval": {"status": "approved"},
                "release": {"model_version": "v1"}}

    def read_approval(self, id_):
        return {"status": self.decision, "by": "Ahmed", "at": "today"}


def test_reject_without_separate_approval(monkeypatch):
    store = Store()
    store.decision = "rejected"
    monkeypatch.setattr(deployment, "read_json", lambda *_: pytest.fail("read forbidden"))
    with pytest.raises(ValueError, match="human approval"):
        deployment.approved_bundle(ID, store)


def test_registry_plan_uses_exact_version_and_no_pull(monkeypatch, tmp_path):
    monkeypatch.setattr(deployment, "read_json",
                        lambda _bucket, key: META if key.endswith("metadata.json") else SCHEMA)
    monkeypatch.setattr(deployment, "read_bytes", lambda *_: b"the approved model")
    meta, schema, artifact = deployment.approved_bundle(ID, Store())
    digest = hashlib.sha256(artifact).hexdigest()
    assert meta["model_sha256"] == digest
    image, service = deployment.prepare(tmp_path, meta, schema, artifact, "example", "mlops")
    assert image == f"example:v1-{ID}-{digest[:8]}"
    k8s, svc = list(yaml.safe_load_all((tmp_path / "deployment.yaml").read_text()))
    assert k8s["spec"]["template"]["spec"]["containers"][0]["imagePullPolicy"] == "Never"
    assert svc["spec"]["selector"] == {"app": service}
    assert (tmp_path / "model" / "model.joblib").read_bytes() == artifact
    assert "scikit-learn==1.9.1" in (tmp_path / "requirements.txt").read_text()


def test_failed_prediction_rolls_back_existing_deployment(monkeypatch, tmp_path):
    calls = []
    def fake_execute(args):
        calls.append(args)
        if "--ignore-not-found" in args:
            return '{"metadata":{"annotations":{"deployment.kubernetes.io/revision":"4"}}}'
        return ""
    def failing_smoke(*args):
        raise RuntimeError("bad prediction")
    monkeypatch.setattr(deployment, "execute", fake_execute)
    monkeypatch.setattr(deployment, "smoke", failing_smoke)
    with pytest.raises(RuntimeError, match="bad prediction"):
        deployment.apply(tmp_path, "example:tag", "api", {"model_sha256": "digest"},
                         {"age": 40}, "docker-desktop", "mlops", False)
    assert any("undo" in call and call[-1] == "4" for call in calls)
    assert not any(call[:2] == ["docker", "push"] for call in calls)
