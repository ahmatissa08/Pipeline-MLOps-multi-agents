"""Apply and verify the approved local image on this run's throwaway kind cluster."""
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import URLError

private = Path(".cd-local")
plan = json.loads((private/"plan.json").read_text())
cluster = "mlops-adult"
assert re.fullmatch(r"mlops-ci-adult:v\d+-\d{8}-\d{6}-[0-9a-f]{4}-[0-9a-f]{8}",plan["image"])
assert re.fullmatch(r"mlops-[0-9a-f]{12}",plan["service"])
kube = ["kubectl","--context","kind-"+cluster,"-n","mlops-ci"]
def run(*cmd):
    subprocess.run(cmd,check=True)
run("kind","create","cluster","--name",cluster,"--wait","180s")
run("docker","build","-t",plan["image"],str(private/"bundle"))
run("kind","load","docker-image",plan["image"],"--name",cluster)
run(*kube,"create","namespace","mlops-ci")
run(*kube,"apply","-f",str(private/"bundle"/"deployment.yaml"))
run(*kube,"rollout","status","deployment/"+plan["service"],"--timeout=240s")
sample=json.loads((private/"sample.json").read_text())
request=Request("http://127.0.0.1:18080/predict",json.dumps({"features":sample}).encode(),
                {"Content-Type":"application/json"},method="POST")
with subprocess.Popen(kube+["port-forward","service/"+plan["service"],"18080:80","--address=127.0.0.1"]) as pf:
    try:
        for attempt in range(24):
            if pf.poll() is not None:
                raise RuntimeError("Port forward stopped")
            try:
                with urlopen(request,timeout=4) as response:
                    result=json.load(response)
                break
            except (URLError,TimeoutError):
                if attempt==23:
                    raise
                time.sleep(1)
    finally:
        pf.terminate()
        pf.wait(timeout=10)
if (plan["run_id"] != result.get("run_id") or plan["model_sha256"] != result.get("model_sha256")
    or "prediction" not in result):
    raise ValueError("Prediction not served by the approved artifact")
proof={**plan,"prediction":result["prediction"],"verified":True,
       "target_cluster":"ephemeral kind on GitHub-hosted runner"}
Path(".cd-evidence/predict-proof.json").write_text(json.dumps(proof,indent=2)+"\n")
print("PREDICT_VERIFIED "+json.dumps(proof))
