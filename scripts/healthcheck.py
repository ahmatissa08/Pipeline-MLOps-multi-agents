"""Vérifie que Silo et MLflow répondent, avant de lancer un agent ou une démonstration.

Usage : python -m scripts.healthcheck
Code de sortie : 0 si tout répond, 1 sinon.
"""
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request

SILO = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000").rstrip("/")
MLFLOW = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000").rstrip("/")

SERVICES = {"Silo (stockage)": f"{SILO}/minio/health/live"}
if MLFLOW.startswith("http"):
    SERVICES["MLflow (suivi)"] = f"{MLFLOW}/health"

PROCEDURE = """
Procédure de reprise (dans cet ordre) :
  1. docker compose up -d
  2. Si Silo ne répond toujours pas : quitter Docker Desktop (clic droit sur la baleine,
     Quit), lancer « wsl --shutdown » dans PowerShell, rouvrir Docker Desktop, attendre
     « Engine running », puis docker compose up -d
  3. Relancer : python -m scripts.healthcheck
"""


def check(url: str, timeout: float = 5.0) -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - diagnostic
        return False, type(exc).__name__


def main() -> int:
    ok_all = True
    for name, url in SERVICES.items():
        ok, detail = check(url)
        ok_all &= ok
        print(f"{'OK' if ok else 'KO'}  {name:18s} {url}  ({detail})")
    if not ok_all:
        print(PROCEDURE)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())