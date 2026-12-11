"""CI acceptance check: training must stop before release."""
import argparse
import json
from pathlib import Path

from core.registry import read_production
from core.runstore import MinioStore
from orchestrator.graph import start_run, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    args = parser.parse_args()
    store = MinioStore()
    previous = read_production(args.dataset)
    state = start_run(args.dataset, store=store)
    fresh = store.load(state["run_id"])
    result = {
        "run_id": fresh["run_id"],
        "git_commit": fresh.get("git_commit"),
        "status": fresh.get("status"),
        "gate": (fresh.get("gate") or {}).get("decision"),
        "production_unchanged": read_production(args.dataset) == previous,
        "release_present": bool(fresh.get("release")),
        "approval_present": store.read_approval(fresh["run_id"]) is not None,
    }
    directory = Path(".ci-evidence")
    directory.mkdir(exist_ok=True)
    (directory / "gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(summarize(fresh))
    if (result["status"] != "WAITING_APPROVAL" or result["gate"] != "promote"
        or result["release_present"] or not result["production_unchanged"]
        or result["approval_present"]):
        raise SystemExit("CI gate acceptance failed; no automatic human approval is allowed")


if __name__ == "__main__":
    main()
