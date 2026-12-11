"""Serve the fitted pipeline from an approved registry release."""
import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt, StrictStr


@asynccontextmanager
async def lifespan(app):
    root = Path(os.getenv("MODEL_DIR", "/app/model"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))
    path = root / "model.joblib"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != meta["model_sha256"] or not meta.get("approved_by"):
        raise RuntimeError("Approved artifact identity check failed")
    model = joblib.load(path)
    names = list(model.feature_names_in_)
    if len(names) != len(schema["features"]) or set(names) != {f["name"] for f in schema["features"]}:
        raise RuntimeError("Model and schema disagree")
    app.state.model, app.state.names, app.state.meta = model, names, meta
    yield


app = FastAPI(title="MLOps Model API", lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: dict[str, StrictInt | StrictFloat | StrictBool | StrictStr | None]


@app.get("/health")
def health():
    meta = app.state.meta
    return {"status": "ready", "run_id": meta["run_id"], "model_version": meta["model_version"],
            "model_sha256": meta["model_sha256"]}


@app.post("/predict")
def predict(request: PredictionRequest):
    names = app.state.names
    if set(request.features) != set(names):
        raise HTTPException(422, detail={"expected": names})
    frame = pd.DataFrame([[request.features[n] for n in names]], columns=names)
    try:
        value = app.state.model.predict(frame)[0]
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, detail="Input is incompatible with the approved model") from exc
    return {"prediction": value.item() if hasattr(value, "item") else value, **health()}
