# AegisFL-Cal

**A class-conditional sum grows with how many samples a client holds, so a band on the federation mean rejects a large honest client.**

AegisFL-Cal calibrates a federated classifier from encrypted class-conditional feature statistics. Each participant checks that its *normalized mean* lies in the previous round's aggregate band, that its count stays under a public cap, and that its second-moment matrix stays inside variance and off-diagonal bounds. The check is bound to an additively homomorphic threshold RLWE ciphertext with coefficient packing. A threshold of the round's participants decrypts only the verified sum. The server then samples synthetic features from the decrypted moments and retrains.

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a>
  &nbsp;·&nbsp;
  <a href="#layout"><strong>Layout</strong></a>
</p>

## Mean-scale check

A band written on raw sums treats a large honest client as an outlier. The protocol checks the mean, which stays on the feature scale at any sample count, and hashes the ciphertext into the statement so a client cannot present one value and encrypt another.

<p align="center">
  <img src="docs/figures/fig_motivation.png" alt="A sum-scale band rejects a large honest client; the protocol checks the normalized mean against the last aggregate" width="92%">
</p>

## Encrypted statistics, one aggregate

Clients agree on a class-conditional subspace, encrypt projected counts, sums, and the upper triangle of the outer-product matrix, and attach the relation check. The server sums accepted ciphertexts. Committee members recompute that sum before releasing partial decryptions. Calibration is skipped if fewer than the threshold of the round committee stay online. A class with fewer than three verified clients keeps its previous moments.

## Quick start

Python 3.10+ recommended. A GPU is optional.

```bash
pip install -r requirements.txt
python main.py --dataset mnist --num_clients 20 --rounds 2 \
    --participation_rate 0.2 --security integer
```

## Security modes

| `--security` | Sum of client statistics | Relation check | Quorum |
|---|---|---|---|
| `encrypted` | threshold encryption, only the verified sum is decrypted | yes | t of n |
| `integer` | same fixed-point integers, added in the clear | yes | t of n |
| `off` | same fixed-point integers, added in the clear | no | no |

Threshold decryption returns exact integers, so `integer` gives the calibrator the same input as `encrypted` without its cost. It provides no confidentiality and is meant for accuracy experiments.

`--relation mean` selects the mean-only check. `--relation full` is the default and adds the count cap, the variance cap, and the off-diagonal bound. `--num_malicious` and `--attack` inject count inflation, variance inflation, off-diagonal corruption, or band-edge drift. Partial decryptions carry a fresh flood and a zero-sum mask.

The encryption layer is a research implementation. Two components are ideal functionalities rather than cryptographic protocols: the relation check inspects the witness directly instead of verifying a zero-knowledge proof, and subspace discovery adds client inputs in one process instead of running a multi-party computation. Key setup is simulated in one process as well. Do not use this code to protect real data. Installing `gmpy2` speeds up the ring arithmetic.

## Reproduce

The defaults are the federation settings of the experiments: 300 clients, 100 rounds, 10% participation, and a Dirichlet split with concentration 0.05. Five seeds are used. The same seed fixes the partition and the participant sets across methods. The synthetic ratio, calibration epochs, and calibration learning rate are set per dataset. Hyperparameters are selected on a held-out training split; the test set is not used for that choice.

```bash
python driver.py
```

The driver prints every command, cheapest first. Datasets: `mnist`, `fashion_mnist`, `cifar10`, `svhn`, `ag_news`, `kdd_cup_99`. Strategies: `fedavg`, `ccvr`, `centralized`, `aegisflcal`, `dpfedavg`, `ldpfl`, `acsfl`, `fedmps`. Each run writes one configuration file and one per-round log under `results/`. Datasets download on first use.

```bash
python time_crypto.py
python main.py --help
```

## Layout

```
main.py                 entry
driver.py               command list, cheapest first
tune.py                 validation-only hyperparameter search
time_crypto.py          encryption, sum, partial decryption, combination, relation
strategies/federated/   AegisFL-Cal, CCVR, centralized reference, and baselines
models/                 networks
utils/                  threshold encryption, fixed-point statistics, relation
                        check, attacks, subspaces, copula sampler, loaders
data/                   client
docs/figures/           motivation plate
```
