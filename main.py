"""Entry point: one dataset, one strategy, one seed per run."""
import argparse
import csv
import json
import os
import platform
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.client import Client, dataset_labels
from models import neural_networks as nets
from strategies.federated import (ACSFLStrategy, AegisFLCalStrategy, CCVRStrategy,
                                  CentralizedStrategy, DPFedAvgStrategy,
                                  FedAvgStrategy, FedMPSStrategy, LDPFLStrategy)
from strategies.federated.aegisfl_cal import RELATION_MODES, SECURITY_MODES
from utils.attacks import ATTACKS
from utils import data_loader as loaders
from utils.evaluation import evaluate_accuracy, evaluate_loss
from utils.fixed_point import count_cap
from utils.kdd_loader import load_kdd_cup_99

DATASETS = {
    "mnist": (loaders.load_mnist, lambda d: nets.MNISTNet(), "image"),
    "fashion_mnist": (loaders.load_fashion_mnist, lambda d: nets.MNISTNet(), "image"),
    "cifar10": (loaders.load_cifar10, lambda d: nets.CIFAR10Net(), "image"),
    "svhn": (loaders.load_svhn, lambda d: nets.SVHNNet(), "image"),
    "ag_news": (loaders.load_ag_news_direct,
                lambda d: nets.AGNewsNet(d.vocab_size, embed_dim=100, num_class=d.num_classes),
                "text"),
    "kdd_cup_99": (load_kdd_cup_99, lambda d: nets.KDDNet(), "tabular"),
}

CALIBRATION = {
    "mnist": (1.5, 8, 1e-4),
    "fashion_mnist": (0.8, 8, 1e-4),
    "cifar10": (0.5, 5, 5e-4),
    "svhn": (0.8, 8, 1e-4),
    "ag_news": (0.5, 8, 1e-4),
    "kdd_cup_99": (0.5, 5, 1e-4),
}

STRATEGIES = ["fedavg", "aegisflcal", "ccvr", "centralized",
              "dpfedavg", "ldpfl", "acsfl", "fedmps"]


def parse_args():
    p = argparse.ArgumentParser(description="AegisFL-Cal and baselines",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="mnist")
    p.add_argument("--strategy", default="aegisflcal", choices=STRATEGIES)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu_id", type=int, default=0, help="-1 selects the CPU")
    p.add_argument("--results_dir", default="./results")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--val_fraction", type=float, default=0.1,
                   help="held-out training fraction used only for tuning")
    p.add_argument("--tuned_json", default=None,
                   help="JSON written by tune.py; overrides the searched knobs")

    g = p.add_argument_group("federation")
    g.add_argument("--num_clients", type=int, default=300)
    g.add_argument("--rounds", type=int, default=100)
    g.add_argument("--participation_rate", type=float, default=0.1)
    g.add_argument("--partition", choices=["dirichlet", "iid"], default="dirichlet")
    g.add_argument("--alpha", type=float, default=0.05, help="Dirichlet concentration")
    g.add_argument("--local_epochs", type=int, default=5)
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-2)

    g = p.add_argument_group("AegisFL-Cal")
    g.add_argument("--security", choices=SECURITY_MODES, default="encrypted")
    g.add_argument("--relation", choices=RELATION_MODES, default="full")
    g.add_argument("--max_subspace_dim", type=int, default=15)
    g.add_argument("--variance_retained", type=float, default=0.99)
    g.add_argument("--kappa", type=float, default=3.0)
    g.add_argument("--v_min", type=int, default=3,
                   help="fewest verified clients for which a class is decrypted")
    g.add_argument("--offline_probability", type=float, default=0.0,
                   help="chance that a participant is offline at decryption time")
    g.add_argument("--synthetic_ratio", type=float, default=None, help="default: per dataset")
    g.add_argument("--calibration_epochs", type=int, default=None, help="default: per dataset")
    g.add_argument("--calibration_lr", type=float, default=None, help="default: per dataset")
    g.add_argument("--calibration_batch_size", type=int, default=64)
    g.add_argument("--calibration_patience", type=int, default=3)
    g.add_argument("--num_malicious", type=int, default=0)
    g.add_argument("--attack", choices=ATTACKS, default="none")

    g = p.add_argument_group("baselines")
    g.add_argument("--dpfedavg_epsilon", type=float, default=10.0)
    g.add_argument("--dpfedavg_delta", type=float, default=1e-5)
    g.add_argument("--dpfedavg_clip_norm", type=float, default=5.0)
    g.add_argument("--ldpfl_epsilon", type=float, default=10.0)
    g.add_argument("--acsfl_epsilon", type=float, default=10.0)
    g.add_argument("--acsfl_compression_ratio", type=float, default=0.5)
    g.add_argument("--fedmps_sigma", type=float, default=0.01)
    g.add_argument("--fedmps_epsilon", type=float, default=10.0, help="recorded only")
    g.add_argument("--fedmps_delta", type=float, default=1e-5, help="recorded only")

    args = p.parse_args()
    ratio, epochs, lr = CALIBRATION[args.dataset]
    if args.synthetic_ratio is None:
        args.synthetic_ratio = ratio
    if args.calibration_epochs is None:
        args.calibration_epochs = epochs
    if args.calibration_lr is None:
        args.calibration_lr = lr
    if args.tuned_json:
        with open(args.tuned_json, encoding="utf-8") as f:
            chosen = json.load(f)
        for key in ("lr", "local_epochs", "synthetic_ratio", "calibration_epochs"):
            if key in chosen:
                setattr(args, key, chosen[key])
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_train_val(n: int, fraction: float, seed: int):
    rng = np.random.RandomState(seed + 17)
    order = rng.permutation(n)
    n_val = int(round(fraction * n)) if fraction > 0 else 0
    return order[n_val:], order[:n_val]


def partition(labels: np.ndarray, args, seed: int) -> list:
    """Client index lists. The Dirichlet draw depends only on the seed."""
    rng = np.random.RandomState(seed)
    if args.partition == "iid":
        return np.array_split(rng.permutation(len(labels)), args.num_clients)
    parts = [[] for _ in range(args.num_clients)]
    for class_id in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == class_id))
        shares = rng.dirichlet(np.full(args.num_clients, args.alpha))
        cuts = np.floor(np.cumsum(shares)[:-1] * len(idx)).astype(np.int64)
        for client, piece in enumerate(np.split(idx, cuts)):
            parts[client].append(piece)
    return [np.concatenate(p) if p else np.array([], dtype=np.int64) for p in parts]


def build_strategy(args, model, clients, device, data_type, n_max, train_set, collate):
    common = (model, clients, device, args.num_clients)
    if args.strategy == "fedavg":
        strategy = FedAvgStrategy(*common)
    elif args.strategy == "dpfedavg":
        strategy = DPFedAvgStrategy(*common, epsilon=args.dpfedavg_epsilon,
                                    delta=args.dpfedavg_delta, clip_norm=args.dpfedavg_clip_norm)
    elif args.strategy == "ldpfl":
        strategy = LDPFLStrategy(*common, epsilon=args.ldpfl_epsilon)
    elif args.strategy == "acsfl":
        strategy = ACSFLStrategy(*common, epsilon=args.acsfl_epsilon,
                                 compression_ratio=args.acsfl_compression_ratio)
    elif args.strategy == "fedmps":
        strategy = FedMPSStrategy(*common, sigma=args.fedmps_sigma)
    elif args.strategy == "ccvr":
        strategy = CCVRStrategy(
            *common, synthetic_ratio=args.synthetic_ratio,
            calibration_epochs=args.calibration_epochs, calibration_lr=args.calibration_lr,
            calibration_batch_size=args.calibration_batch_size,
            calibration_patience=args.calibration_patience, seed=args.seed)
    elif args.strategy == "centralized":
        strategy = CentralizedStrategy(
            *common, dataset=train_set, batch_size=args.batch_size,
            epochs_per_round=args.local_epochs, collate=collate)
    else:
        strategy = AegisFLCalStrategy(
            *common, data_type=data_type, synthetic_ratio=args.synthetic_ratio,
            calibration_epochs=args.calibration_epochs, calibration_lr=args.calibration_lr,
            security=args.security, max_subspace_dim=args.max_subspace_dim,
            variance_retained=args.variance_retained, kappa=args.kappa,
            v_min=args.v_min, offline_probability=args.offline_probability,
            calibration_batch_size=args.calibration_batch_size,
            calibration_patience=args.calibration_patience, seed=args.seed,
            n_max=n_max, relation=args.relation)
    strategy.selection_rng = random.Random(args.seed + 91)
    return strategy


def run_name(args) -> str:
    split = "iid" if args.partition == "iid" else f"alpha{args.alpha}"
    method = args.strategy
    if method == "aegisflcal":
        method += f"-{args.security}-{args.relation}"
        if args.num_malicious:
            method += f"-m{args.num_malicious}-{args.attack}"
    return (f"{args.dataset}_{method}_N{args.num_clients}_R{args.rounds}"
            f"_{split}_seed{args.seed}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    use_gpu = args.gpu_id >= 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.gpu_id}" if use_gpu else "cpu")

    load, build_model, data_type = DATASETS[args.dataset]
    train_set, test_set = load()
    labels = dataset_labels(train_set)
    train_idx, val_idx = split_train_val(len(train_set), args.val_fraction, args.seed)
    fit_set = Subset(train_set, train_idx.tolist())
    val_set = Subset(train_set, val_idx.tolist()) if len(val_idx) else None
    fit_labels = labels[train_idx]
    n_max = count_cap(len(fit_set), args.num_clients)
    parts = partition(fit_labels, args, args.seed)
    clients = []
    malicious_ids = set(range(args.num_malicious))
    for k, idx in enumerate(parts):
        if len(idx) == 0:
            continue
        attack = args.attack if (k in malicious_ids and args.attack != "none") else "none"
        clients.append(Client(k, Subset(fit_set, idx.tolist()), fit_labels[idx],
                              device, args.batch_size, n_max=n_max, attack=attack,
                              subsample_seed=args.seed))
    collate = loaders.collate_batch if data_type == "text" else None
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, collate_fn=collate)
    val_loader = (DataLoader(val_set, batch_size=256, shuffle=False, collate_fn=collate)
                  if val_set is not None else None)
    model = build_model(train_set).to(device)
    strategy = build_strategy(args, model, clients, device, data_type, n_max,
                              fit_set, collate)

    out_dir = os.path.join(args.results_dir, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, run_name(args))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "device": str(device),
                   "clients_with_data": len(clients),
                   "train_samples": len(train_set), "fit_samples": len(fit_set),
                   "val_samples": len(val_idx),
                   "test_samples": len(test_set), "n_max": n_max,
                   "versions": {"python": platform.python_version(),
                                "torch": torch.__version__, "numpy": np.__version__}},
                  f, indent=2)
    print(f"{args.dataset} / {args.strategy}: {len(clients)} of {args.num_clients} "
          f"clients hold data, device {device}, n_max {n_max}")

    columns = ["round", "test_accuracy", "test_loss", "val_accuracy",
               "train_loss", "round_time_s"]
    if args.strategy == "aegisflcal":
        columns += ["online", "calibration_skipped", "classes_with_moments",
                    "classes_opened", "classes_outside_box", "accepted", "rejected",
                    "abstained", "restarts", "synthetic_per_class",
                    "calibration_epochs_run", "synthetic_val_loss",
                    "synthetic_val_accuracy", "keygen_s", "encrypt_s", "decrypt_s",
                    "ciphertext_bytes"]
    columns += [f"class_{c}_acc" for c in range(model.num_classes)]

    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        for r in range(args.rounds + 1):
            start = time.perf_counter()
            row = {} if r == 0 else strategy.run_round(
                r, args.participation_rate, args.local_epochs, args.lr)
            row["round_time_s"] = time.perf_counter() - start
            accuracy, per_class = evaluate_accuracy(model, test_loader, device)
            row.update(round=r, test_accuracy=accuracy,
                       test_loss=evaluate_loss(model, test_loader, device))
            if val_loader is not None:
                row["val_accuracy"] = evaluate_accuracy(model, val_loader, device)[0]
            row.update({f"class_{c}_acc": per_class.get(c, "")
                        for c in range(model.num_classes)})
            writer.writerow(row)
            f.flush()
            print(f"round {r}: test accuracy {accuracy:.2f}")

    if args.save_model:
        torch.save(model.state_dict(), base + ".pt")
    print(f"log written to {base}.csv")


if __name__ == "__main__":
    main()
