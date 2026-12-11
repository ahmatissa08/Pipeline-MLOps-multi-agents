"""Interface tests; no network, Docker or human decision is made."""
from pathlib import Path
from unittest.mock import Mock

import pytest

st = pytest.importorskip("streamlit")
pytest.importorskip("langgraph")
from streamlit.testing.v1 import AppTest


def test_upload_requires_target_and_shows_human_controls(monkeypatch):
    import core.approval
    import core.runstore
    import core.storage
    import orchestrator.graph

    payload = b"distance;retard;charge\n12,4;0;42\n18,1;1;87\n"
    file = Mock()
    file.name = "tournees.csv"
    file.getvalue.return_value = payload
    monkeypatch.setattr(st, "file_uploader", Mock(return_value=file))

    rid = "20261210-200000-abcd"
    saved = {}
    writes = []
    approvals = Mock()

    def train(dataset, *, store, config):
        assert config == {"target": "retard", "task": "auto", "sensitive_features": []}
        state = dict(run_id=rid, dataset_name=dataset, status="WAITING_APPROVAL",
                     current_step="hold", decisions=[], gate={"decision": "promote"},
                     data={"target": "retard", "task_type": "binary"})
        store.save(state)
        return state

    monkeypatch.setattr(core.storage, "write_bytes", lambda bucket, key, value: writes.append((bucket, key, value)))
    monkeypatch.setattr(core.storage, "write_text", lambda *_: None)
    monkeypatch.setattr(core.runstore.MinioStore, "save", lambda _self, state: saved.update(state))
    monkeypatch.setattr(core.runstore.MinioStore, "load", lambda _self, _rid: saved.copy())
    monkeypatch.setattr(core.runstore.MinioStore, "read_approval", lambda *_: None)
    monkeypatch.setattr(core.approval, "write_approval", approvals)
    monkeypatch.setattr(orchestrator.graph, "start_run", train)

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/app.py"), default_timeout=30).run()
    assert not at.exception and not at.error
    assert at.selectbox[0].value is None
    assert at.button[0].disabled
    assert not writes

    at.selectbox[0].select("retard").run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert saved["status"] == "WAITING_APPROVAL"
    assert writes == [("raw-data", f"{saved['dataset_name']}/v1/data.csv", payload)]
    assert {"Approuver", "Refuser"}.issubset({b.label for b in at.button})
    approvals.assert_not_called()

