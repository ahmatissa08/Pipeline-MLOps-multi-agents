from ui.dashboard import refresh_waiting
RID = '20261211-000130-1033'

class Store:
    def __init__(self, state, approval=None, on_load=lambda: None):
        self.state, self.approval, self.on_load = state, approval, on_load
    def load(self, rid):
        assert rid == RID
        self.on_load()
        return self.state
    def read_approval(self, rid):
        assert rid == RID
        return self.approval

def check():
    wait = {"run_id": RID, "status": "WAITING_APPROVAL"}
    finished = {"run_id": RID, "status": "SUCCEEDED", "approval": {"status": "approved"}}
    job = {"run_id": RID, "state": wait, "busy": False, "phases": {"training":{"seconds": 12}}}
    refresh_waiting(job, lambda: Store(wait, {"status": "approved"}))
    assert job["decision"]["status"] == "approved"
    refresh_waiting(job, lambda: Store(finished))
    assert job["state"]["status"] == "SUCCEEDED" and job["phases"]["training"]["seconds"] == 12
    job.update(state=wait, busy=False)
    active = {"run_id": RID, "status": "RUNNING"}
    refresh_waiting(job, lambda: Store(finished, on_load=lambda: job.update(busy=True, state=active)))
    assert job["state"] is active
    print("Test Silo simule: accord externe, etat termine et concurrence OK.")

def test_studio_external_approval_refresh():
    check()

if __name__ == "__main__":
    check()

