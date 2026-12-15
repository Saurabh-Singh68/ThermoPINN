import numpy as np

def regression_metrics(prediction,reference):
    p=np.asarray(prediction,dtype=float); r=np.asarray(reference,dtype=float)
    if p.shape!=r.shape: raise ValueError("prediction and reference shapes must match")
    e=p-r
    return {"relative_l2":float(np.linalg.norm(e.ravel())/max(np.linalg.norm(r.ravel()),1e-12)),
            "rmse_k":float(np.sqrt(np.mean(e**2))),"max_abs_k":float(np.max(np.abs(e))),
            "hotspot_abs_k":float(abs(np.max(p)-np.max(r)))}
