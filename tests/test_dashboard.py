"""Smoke test HTTP and truthful live progress, without Docker or network services."""
import json
import threading
from urllib.parse import quote
from urllib.request import Request, urlopen

from ui import dashboard as app


def test_dashboard_tracks_worker_and_never_auto_approves(monkeypatch):
    active, advance, finished = threading.Event(), threading.Event(), threading.Event()
    rid = "20261210-123456-abcd"

    def fake_pipeline(job, filename, body, target, sensitive):
        def train():
            active.set()
            assert advance.wait(5)
        app.phase(job, "training", train)
        with app.LOCK:
            job["run_id"] = rid
            job["state"] = {"run_id": rid, "status": "WAITING_APPROVAL", "current_step": "hold",
                            "training": {"best": {"name": "test"}},
                            "qa": {"primary_metric": "f1_macro", "metrics": {"f1_macro": 0.9}}}
        finished.set()

    monkeypatch.setattr(app, "inspect_csv", lambda body: {"columns": ["x", "cible", "y"], "rows": 2})
    monkeypatch.setattr(app, "run_csv", fake_pipeline)

    # This HTTP test is isolated. Its durable record is the fake worker state,
    # not an actual MinIO instance; refresh_waiting has separate race tests.
    refresh_waiting = app.refresh_waiting

    class FakeStore:
        def load(self, key):
            assert key == rid
            return app.find_job(key)["state"]

        def read_approval(self, key):
            assert key == rid
            return None

    monkeypatch.setattr(app, "refresh_waiting", lambda job: refresh_waiting(job, FakeStore))

    with app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        raw = b"x,cible,y\n0,1,2\n"
        headers = {"Content-Type": "application/octet-stream", "X-MLOps-Local": "1"}
        try:
            assert "MLOps Studio" in urlopen(base + "/", timeout=3).read().decode()
            p = Request(base + "/api/preview", raw, headers)
            assert json.load(urlopen(p, timeout=3))["columns"][1] == "cible"
            headers["X-Dataset"] = quote(json.dumps({"filename": "test.csv", "target": "cible", "sensitive": []}))
            start = Request(base + "/api/runs", raw, headers)
            job = json.load(urlopen(start, timeout=3))
            assert active.wait(3)
            current = json.load(urlopen(base + "/api/runs/" + job["job_id"], timeout=3))
            assert current["busy"] is True and current["phases"]["training"]["kind"] == "running"
            advance.set()
            assert finished.wait(3)
            assert app.ACTIVE.acquire(timeout=3)
            app.ACTIVE.release()
            terminal = json.load(urlopen(base + "/api/runs/" + rid, timeout=3))
            assert terminal["busy"] is False and terminal["decision"] is None
            assert terminal["phases"]["training"]["kind"] == "done"
            assert terminal["state"]["status"] == "WAITING_APPROVAL" and "release" not in terminal["phases"]
            assert terminal["state"]["qa"]["score"] == 0.9
        finally:
            advance.set()
            server.shutdown()
            thread.join()

