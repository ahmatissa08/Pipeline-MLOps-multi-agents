"""Write a temporary smoke-test input for the approved model, without logging data."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from core.runstore import MinioStore
from core.storage import get_s3
from scripts.deploy_release import approved_bundle


def example(frame, schema):
    columns = [feature["name"] for feature in schema["features"]]
    if not columns or frame.empty or any(name not in frame for name in columns):
        raise ValueError("Impossible de trouver les colonnes du modèle dans le dataset nettoyé.")
    subset = frame.loc[:, columns]
    row = subset.loc[subset.notna().sum(axis=1).idxmax()]
    return json.loads(row.to_json(date_format="iso"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    _, schema, _ = approved_bundle(args.run_id)
    state = MinioStore().load(args.run_id)
    uri = urlsplit(state["data"]["clean_uri"])
    key = uri.path.lstrip("/")
    if uri.scheme != "s3" or not uri.netloc or not key or uri.query or uri.fragment:
        raise ValueError("Adresse MinIO du dataset nettoyé invalide.")
    body = get_s3().get_object(Bucket=uri.netloc, Key=key)["Body"]
    try:
        payload = body.read()
    finally:
        body.close()
    args.destination.write_text(json.dumps(example(pd.read_csv(io.BytesIO(payload)), schema), allow_nan=False),
                                encoding="utf-8")


if __name__ == "__main__":
    main()
