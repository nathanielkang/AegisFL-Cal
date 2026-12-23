"""KDD Cup 99, full training file: 4,898,431 records, 41 features, 23 classes."""
import os
import urllib.request

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

URL = "http://kdd.ics.uci.edu/databases/kddcup99/kddcup.data.gz"
NUM_RECORDS, NUM_FEATURES, NUM_CLASSES = 4_898_431, 41, 23
CATEGORICAL = (1, 2, 3)  # protocol_type, service, flag


class KDDDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.from_numpy(features)
        self.targets = torch.from_numpy(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def load_kdd_cup_99(root: str = "./data/kddcup99", split_seed: int = 42):
    """Stratified 80/20 split. Scaling statistics come from the training part."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "kddcup.data.gz")
    if not os.path.exists(path):
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, path + ".part")
        os.replace(path + ".part", path)

    frame = pd.read_csv(path, header=None, compression="gzip",
                        dtype={c: "category" for c in (*CATEGORICAL, NUM_FEATURES)})
    names = list(frame[NUM_FEATURES].cat.categories)
    if frame.shape != (NUM_RECORDS, NUM_FEATURES + 1) or len(names) != NUM_CLASSES:
        raise RuntimeError(
            f"unexpected KDD Cup 99 file: shape {frame.shape}, {len(names)} classes")

    targets = frame[NUM_FEATURES].cat.codes.to_numpy(dtype=np.int64)
    features = np.empty((NUM_RECORDS, NUM_FEATURES), dtype=np.float32)
    for c in range(NUM_FEATURES):
        column = frame[c].cat.codes if c in CATEGORICAL else frame[c]
        features[:, c] = column.to_numpy(dtype=np.float32)
    del frame

    train_idx, test_idx = train_test_split(
        np.arange(NUM_RECORDS), test_size=0.2, random_state=split_seed, stratify=targets)
    numeric = [c for c in range(NUM_FEATURES) if c not in CATEGORICAL]
    for c in numeric:
        reference = features[train_idx, c].astype(np.float64)
        std = reference.std()
        features[:, c] = (features[:, c] - reference.mean()) / (std if std > 0 else 1.0)

    train = KDDDataset(features[train_idx], targets[train_idx])
    test = KDDDataset(features[test_idx], targets[test_idx])
    train.classes = test.classes = names
    return train, test
