"""Wait for a narrowly scoped approval receipt on the test branch. Read-only GitHub token."""
import base64
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

proof = json.loads(Path(".cd-evidence/approval-request.json").read_text())
keys = ("actions_run_id", "actions_attempt", "git_sha", "pipeline_run_id", "model_sha256")
assert os.environ["GITHUB_REPOSITORY"] == "ahmatissa08/Pipeline-MLOps-multi-agents"
assert os.environ["GITHUB_REF_NAME"] == "test/ci-wine-20261211"
for key, env in (("actions_run_id","GITHUB_RUN_ID"),("actions_attempt","GITHUB_RUN_ATTEMPT"),("git_sha","GITHUB_SHA")):
    assert proof[key] == os.environ[env]
path = f'.ci-approvals/{proof["actions_run_id"]}-{proof["actions_attempt"]}.json'
url = "https://api.github.com/repos/"+os.environ["GITHUB_REPOSITORY"]+"/contents/"+path
url += "?ref="+quote(os.environ["GITHUB_REF_NAME"],safe="")
req = Request(url, headers={"Authorization": "Bearer "+os.environ["GH_TOKEN"],
                           "Accept": "application/vnd.github+json", "Cache-Control": "no-cache",
                           "User-Agent":"mlops-ephemeral-cd"})
print("Approval pending for "+proof["pipeline_run_id"]+"; deadline 20 minutes.",flush=True)
deadline = time.monotonic()+1200
while time.monotonic()<deadline:
    try:
        with urlopen(req,timeout=12) as response:
            info=json.load(response)
        if info.get("type") != "file" or info.get("path") != path or not 0 < info.get("size",0) < 2048:
            raise ValueError("Unexpected approval receipt")
        receipt=json.loads(base64.b64decode(info["content"]))
        if not all(receipt.get(k)==proof[k] for k in keys) or receipt.get("by")!="Ahmed" or receipt.get("decision")!="approved":
            raise ValueError("Approval receipt does not match the pending run and its model")
        Path(".cd-local").mkdir(exist_ok=True)
        Path(".cd-local/approval.json").write_text(json.dumps(receipt))
        print("Explicit approval receipt accepted; content SHA "+info["sha"],flush=True)
        break
    except HTTPError as exc:
        if exc.code not in (404, 502, 503, 504):
            raise
    except (URLError, TimeoutError):
        pass
    time.sleep(8)
else:
    raise SystemExit("No explicit approval received; Kubernetes was not started.")
