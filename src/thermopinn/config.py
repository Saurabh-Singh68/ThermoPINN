from pathlib import Path
import yaml

def load_config(path):
    with Path(path).open(encoding="utf-8") as f: cfg=yaml.safe_load(f)
    if not isinstance(cfg,dict) or "physics" not in cfg: raise ValueError("config needs physics section")
    return cfg
