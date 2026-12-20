"""ThermoPINN command-line entry point."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from thermopinn.config import load_config
from thermopinn.data import generate_dataset
from thermopinn.evaluation import regression_metrics
from thermopinn.training import load_model, train


def main():
    ap = argparse.ArgumentParser(prog="thermopinn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--config", required=True)
    g.add_argument("--output", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--data", help="dataset required for coordinate or inverse training")
    t.add_argument("--output", required=True)
    t.add_argument("--data-only", action="store_true")
    t.add_argument("--architecture", choices=["coordinate", "robin_spectral"])
    e = sub.add_parser("evaluate")
    e.add_argument("--data", required=True)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--output")
    args = ap.parse_args()

    if args.cmd == "generate":
        print("Wrote synthetic data:", generate_dataset(load_config(args.config), args.output))
        return
    if args.cmd == "train":
        cfg = load_config(args.config)
        if args.architecture or args.data_only:
            cfg.setdefault("model", {})["architecture"] = args.architecture or "coordinate"
        train(cfg, args.data, args.output, physics_informed=not args.data_only)
        print("Saved run:", args.output)
        return

    model, ck = load_model(args.checkpoint, device="cpu")
    p = ck["config"]["physics"]
    with np.load(args.data, allow_pickle=False) as z:
        test_ids = np.where(z["condition_split"].astype(str) == "test")[0]
        if not len(test_ids):
            raise ValueError("dataset has no test trajectories")
        tt, yy, xx = np.meshgrid(z["time_s"], z["y_m"], z["x_m"], indexing="ij")
        coords = np.column_stack((xx.ravel(), yy.ravel(), tt.ravel()))
        lo = np.array([0., 0., 0.])
        hi = np.array([p["lx_m"], p["ly_m"], p["duration_s"]])
        conditioned = int(ck["model"].get("input_dim", 3)) == 4
        records = []
        for idx in test_ids:
            inputs = coords
            if conditioned:
                multiplier = float(z["source_multiplier"][idx]) if "source_multiplier" in z else 1.0
                inputs = np.column_stack((coords, np.full(len(coords), 2 * (multiplier - 1))))
            predictions = []
            with torch.no_grad():
                for start in range(0, len(inputs), 2048):
                    c = torch.tensor(inputs[start:start+2048], dtype=torch.float32)
                    norm = 2 * (c[:, :3] - torch.tensor(lo, dtype=torch.float32)) / (
                        torch.tensor(hi, dtype=torch.float32) - torch.tensor(lo, dtype=torch.float32)) - 1
                    if conditioned:
                        norm = torch.cat((norm, c[:, 3:4]), dim=1)
                    yhat = float(ck["ambient_k"]) + float(ck["output_scale"]) * model(norm)
                    predictions.extend(yhat.numpy().ravel())
            pred = np.asarray(predictions).reshape(len(z["time_s"]), len(z["y_m"]), len(z["x_m"]))
            row = {"trajectory": int(idx), **regression_metrics(pred, z["temperature_k"][idx], offset=ck["ambient_k"])}
            records.append(row)
    report = {"checkpoint": str(args.checkpoint), "split": "test", "n_trajectories": len(records),
              "metrics": records}
    out = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
