import json
from urllib.error import URLError
from urllib.request import urlopen, Request
import threading

from unittest import TestCase
from unittest.mock import patch

from ui import studio_deployment as deployment
from ui.dashboard import Handler, ThreadingHTTPServer

RID = "20261210-215809-d06f"


def test_button_http_approval_dispatch_and_verification():
    with patch_context() as monkeypatch:
        _verify(monkeypatch)


def _verify(monkeypatch):
    records = {}
    calls = []
    approved = False

    def fake_github(cfg, route, data=None):
        calls.append((route, data))
        if route.endswith("dispatches"):
            return {"workflow_run_id": 42}
        if route.endswith("/jobs"):
            return {"jobs": [{"conclusion": "success", "steps": [
                {"name": deployment.PROOF_STEP, "conclusion": "success"}]}]}
        return {"status": "completed", "conclusion": "success"}

    monkeypatch.setattr(deployment, "config", lambda: ("owner/repo", "main", "fake-secret"))
    monkeypatch.setattr(deployment, "authorize", lambda rid: approved and rid == RID)
    monkeypatch.setattr(deployment, "lookup", records.get)
    monkeypatch.setattr(deployment, "save", lambda rid, value: records.__setitem__(rid, value.copy()))
    monkeypatch.setattr(deployment, "github", fake_github)
    monkeypatch.setattr(deployment, "_cache", {})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            root = f"http://127.0.0.1:{server.server_port}"
            assert b"deployButton" in urlopen(root + "/", timeout=3).read()
            url = root + f"/api/runs/{RID}/deployment"
            post = Request(url, b'{"confirm":true}', {"Content-Type": "application/json",
                           "X-MLOps-Local": "1"})
            with TestCase().assertRaisesRegex(URLError, "400"):
                urlopen(post, timeout=3)
            assert not calls
            approved = True
            with urlopen(post, timeout=3) as response:
                assert response.status == 202
                out = json.load(response)
            assert out["status"] == "verified"
            assert out["url"] == "https://github.com/owner/repo/actions/runs/42"
            assert "fake-secret" not in str(out)
            assert calls[0][1] == {"ref": "main", "inputs": {"phase": "deploy", "run_id": RID}}
            with TestCase().assertRaisesRegex(URLError, "400"):
                urlopen(post, timeout=3)
            assert sum(path.endswith("dispatches") for path, _ in calls) == 1
        finally:
            server.shutdown()
            t.join()


def test_successful_workflow_without_prediction_is_not_verified():
    for job_steps in ([], [{"name": deployment.PROOF_STEP, "conclusion": "skipped"}]):
        with patch_context() as monkeypatch:
            _verify_no_prediction(monkeypatch, job_steps)


def _verify_no_prediction(monkeypatch, job_steps):
    record = {"status": "queued", "repository": "owner/repo", "github_id": 42}
    monkeypatch.setattr(deployment, "config", lambda: ("owner/repo", "main", "secret"))
    monkeypatch.setattr(deployment, "lookup", lambda rid: record.copy())
    monkeypatch.setattr(deployment, "save", lambda *args: None)
    monkeypatch.setattr(deployment, "_cache", {})
    monkeypatch.setattr(deployment, "github", lambda cfg, path: {
        "jobs": [{"conclusion": "success", "steps": job_steps}]
        } if path.endswith("/jobs") else {"status": "completed", "conclusion": "success"})
    assert deployment.status(RID)["status"] == "failed"

from contextlib import contextmanager, ExitStack

@contextmanager
def patch_context():
    with ExitStack() as stack:
        class Patcher:
            def setattr(self, obj, name, value):
                stack.enter_context(patch.object(obj, name, value))
        yield Patcher()


if __name__ == "__main__":
    test_button_http_approval_dispatch_and_verification()
    test_successful_workflow_without_prediction_is_not_verified()
    print("3 scenarios passed")
