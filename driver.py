"""Print every command needed for the evaluation, cheapest first.

This file does not launch training. Copy the printed lines to run them.
Every main.py line after the search loads the tuned setting for that method.
Attacks default to CIFAR-10. Pass --extra-attacks to add MNIST and AG News.
"""
import argparse

DATASETS = ("mnist", "fashion_mnist", "ag_news", "svhn", "cifar10", "kdd_cup_99")
SEEDS = (0, 1, 2, 3, 4)
FED = ("fedavg", "dpfedavg", "ldpfl", "acsfl", "fedmps")
CAL = ("ccvr",)
OURS = ("aegisflcal",)
TUNE_METHODS = FED + CAL + OURS + ("centralized",)
ATTACKS = ("count", "variance", "offdiag", "band_edge")
RELATIONS = ("mean", "full")
TUNE_BUDGET = 8


def tuned(dataset: str, strategy: str) -> str:
    return f"./results/tune/{dataset}_{strategy}_best.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extra-attacks", action="store_true",
                   help="also list MNIST and AG News attack runs")
    args = p.parse_args()
    attack_datasets = ("cifar10", "mnist", "ag_news") if args.extra_attacks else ("cifar10",)

    counts = {dataset: {"tune": 0, "accuracy": 0, "attack": 0} for dataset in DATASETS}
    print("# 1. cryptographic timing of the implemented parts")
    print("python time_crypto.py --dim 15 --members 30 --repeats 5")
    print("# timing runs: 1")

    print("# 2. hyperparameter search on seed 0, eight candidates, retrain from scratch")
    for dataset in DATASETS:
        for strategy in TUNE_METHODS:
            print(f"python tune.py --dataset {dataset} --strategy {strategy} --seed 0")
            counts[dataset]["tune"] += TUNE_BUDGET

    print("# 3. five-seed accuracy grid, each line loads the tuned setting")
    for dataset in DATASETS:
        for seed in SEEDS:
            print(f"python main.py --dataset {dataset} --strategy centralized "
                  f"--seed {seed} --tuned_json {tuned(dataset, 'centralized')}")
            counts[dataset]["accuracy"] += 1
            for strategy in FED + CAL:
                print(f"python main.py --dataset {dataset} --strategy {strategy} "
                      f"--seed {seed} --tuned_json {tuned(dataset, strategy)}")
                counts[dataset]["accuracy"] += 1
            print(f"python main.py --dataset {dataset} --strategy aegisflcal "
                  f"--security off --seed {seed} --tuned_json {tuned(dataset, 'aegisflcal')}")
            print(f"python main.py --dataset {dataset} --strategy aegisflcal "
                  f"--security encrypted --relation full --seed {seed} "
                  f"--tuned_json {tuned(dataset, 'aegisflcal')}")
            counts[dataset]["accuracy"] += 2

    print("# 4. calibration attacks, mean-only relation and full relation, tuned setting")
    for dataset in attack_datasets:
        for seed in SEEDS:
            for relation in RELATIONS:
                for attack in ATTACKS:
                    print(f"python main.py --dataset {dataset} --strategy aegisflcal "
                          f"--security integer --relation {relation} --num_malicious 3 "
                          f"--attack {attack} --seed {seed} "
                          f"--tuned_json {tuned(dataset, 'aegisflcal')}")
                    counts[dataset]["attack"] += 1

    print("# run counts")
    total = 1
    for dataset in DATASETS:
        row = counts[dataset]
        sub = row["tune"] + row["accuracy"] + row["attack"]
        total += sub
        print(f"# {dataset}: tune {row['tune']}, accuracy {row['accuracy']}, "
              f"attack {row['attack']}, subtotal {sub}")
    print(f"# total training and timing runs: {total}")


if __name__ == "__main__":
    main()
