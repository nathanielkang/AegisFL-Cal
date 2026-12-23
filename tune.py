"""Select hyperparameters on the held-out training split. The test set is unused.

Every method receives the same number of candidate configurations. The search
uses seed 0 only and retrains from scratch for every candidate. The winning
setting is written to a JSON file that later main.py runs can load.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import subprocess
import sys

BUDGET = 8
GRID_FED = {
    "lr": (1e-3, 5e-3, 1e-2, 2e-2),
    "local_epochs": (3, 5),
}
GRID_CAL = {
    "synthetic_ratio": (0.5, 0.8, 1.2, 1.5),
    "calibration_epochs": (5, 8),
}


def candidates(strategy: str):
    if strategy in ("aegisflcal", "ccvr"):
        keys = list(GRID_CAL)
        combos = list(itertools.product(*(GRID_CAL[k] for k in keys)))
    else:
        keys = list(GRID_FED)
        combos = list(itertools.product(*(GRID_FED[k] for k in keys)))
    if len(combos) != BUDGET:
        raise RuntimeError(f"tuning budget is {BUDGET}, got {len(combos)}")
    return keys, combos


def latest_val(results_dir: str, dataset: str) -> float:
    folder = os.path.join(results_dir, dataset)
    paths = sorted(glob.glob(os.path.join(folder, "*.csv")), key=os.path.getmtime)
    if not paths:
        raise RuntimeError(f"no tuning log under {folder}")
    with open(paths[-1], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[-1].get("val_accuracy", "") == "":
        raise RuntimeError(f"tuning log has no validation accuracy: {paths[-1]}")
    return float(rows[-1]["val_accuracy"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--strategy", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--results_dir", default="./results/tune")
    args = p.parse_args()
    keys, combos = candidates(args.strategy)
    os.makedirs(args.results_dir, exist_ok=True)
    print(f"{args.strategy}: {BUDGET} configurations, seed {args.seed}, "
          "scored on validation accuracy")
    best_score, best = None, None
    for combo in combos:
        cmd = [sys.executable, "main.py", "--dataset", args.dataset,
               "--strategy", args.strategy, "--seed", str(args.seed),
               "--gpu_id", str(args.gpu_id), "--results_dir", args.results_dir]
        chosen = dict(zip(keys, combo))
        for key, value in chosen.items():
            cmd += [f"--{key}", str(value)]
        print(" ".join(cmd))
        subprocess.check_call(cmd)
        score = latest_val(args.results_dir, args.dataset)
        if best_score is None or score > best_score:
            best_score, best = score, chosen
    out = os.path.join(args.results_dir, f"{args.dataset}_{args.strategy}_best.json")
    payload = dict(best)
    payload["val_accuracy"] = best_score
    payload["seed"] = args.seed
    payload["retrained_from_scratch"] = True
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
