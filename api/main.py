import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from thermopinn.training import load_model

app = FastAPI(title="ThermoPINN research API",
              description="Synthetic benchmark only; not a validated engineering tool.")
MODEL = CK = None

class Query(BaseModel):
    coordinates: list[list[float]]
    source_multiplier: float = 1.0

@app.on_event("startup")
def startup():
    global MODEL, CK
    checkpoint = os.getenv("THERMOPINN_CHECKPOINT", "results/demo/model.pt")
    try:
        MODEL, CK = load_model(checkpoint, device="cpu")
    except FileNotFoundError:
        pass

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None, "prototype": True}

@app.post("/predict")
def predict(q: Query):
    if MODEL is None:
        raise HTTPException(503, "Set THERMOPINN_CHECKPOINT to a trained checkpoint.")
    p = CK["config"]["physics"]
    c = torch.tensor(q.coordinates, dtype=torch.float32)
    if c.ndim != 2 or c.shape[1] != 3 or not torch.isfinite(c).all():
        raise HTTPException(422, "coordinates must be a finite N x 3 array of (x_m, y_m, t_s)")
    if not 0.5 <= q.source_multiplier <= 1.5:
        raise HTTPException(422, "source_multiplier must be within [0.5, 1.5]")
    lo = c.new_tensor([0., 0., 0.])
    hi = c.new_tensor([p["lx_m"], p["ly_m"], p["duration_s"]])
    x = 2 * (c - lo) / (hi - lo) - 1
    if int(CK["model"].get("input_dim", 3)) == 4:
        condition = x.new_full((len(x), 1), 2 * (q.source_multiplier - 1))
        x = torch.cat((x, condition), dim=1)
    elif q.source_multiplier != 1.0:
        raise HTTPException(422, "checkpoint was not trained with source conditioning")
    with torch.no_grad():
        y = CK["ambient_k"] + CK["output_scale"] * MODEL(x)
    return {"temperature_k": y.flatten().tolist(), "source_multiplier": q.source_multiplier, "prototype": True}
