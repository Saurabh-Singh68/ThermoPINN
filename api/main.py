from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import torch
from thermopinn.training import load_model
app=FastAPI(title="ThermoPINN research API",description="Synthetic only; not a validated engineering tool.")
MODEL=CK=None
class Query(BaseModel): coordinates:list[list[float]]
@app.on_event("startup")
def startup():
 global MODEL,CK
 try: MODEL,CK=load_model("results/demo/model.pt")
 except FileNotFoundError: pass
@app.get("/health")
def health(): return {"status":"ok","model_loaded":MODEL is not None,"prototype":True}
@app.post("/predict")
def predict(q:Query):
 if MODEL is None: raise HTTPException(503,"Train results/demo/model.pt first")
 p=CK["config"]["physics"]; c=torch.tensor(q.coordinates,dtype=torch.float32); lo=c.new_tensor([0.,0.,0.]); hi=c.new_tensor([p["lx_m"],p["ly_m"],p["duration_s"]]); x=2*(c-lo)/(hi-lo)-1
 with torch.no_grad(): y=CK["ambient_k"]+CK["output_scale"]*MODEL(x)
 return {"temperature_k":y.flatten().tolist(),"prototype":True}
