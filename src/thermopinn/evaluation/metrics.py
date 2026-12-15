import numpy as np

def regression_metrics(prediction, reference, offset=0.0):
    p=np.asarray(prediction,dtype=float); r=np.asarray(reference,dtype=float)
    if p.shape!=r.shape: raise ValueError("prediction and reference shapes must match")
    if not np.isfinite(p).all() or not np.isfinite(r).all() or not np.isfinite(offset):
        raise ValueError("predictions, references, and offset must be finite")
    e=p-r
    return {"relative_l2":float(np.linalg.norm(e.ravel())/max(np.linalg.norm(r.ravel()),1e-12)),
            "relative_l2_rise":float(np.linalg.norm(e.ravel())/max(np.linalg.norm((r-offset).ravel()),1e-12)),
            "rmse_k":float(np.sqrt(np.mean(e**2))),"max_abs_k":float(np.max(np.abs(e))),
            "hotspot_abs_k":float(abs(np.max(p)-np.max(r)))}
