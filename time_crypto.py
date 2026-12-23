"""Time the cryptographic parts that the implementation actually runs.

Timed: encryption, homomorphic sum, partial decryption, combination, relation
check. Not timed, because they are ideal functionalities: the zero-knowledge
proof, multi-party subspace discovery, and distributed key setup.
"""
import argparse
import csv
import os
import time

from utils.fixed_point import encode_statistics, make_band, packed_length, variance_caps
from utils.relation import IdealRelation
from utils.threshold_rlwe import (add_ciphertexts, combine, encrypt, partial_decrypt,
                                  sample_encryption_randomness, setup_committee,
                                  threshold_for)

import numpy as np


def time_once(dim: int, members: int, repeats: int):
    rng = np.random.default_rng(0)
    z = rng.normal(size=(32, dim))
    witness = encode_statistics(z)
    band = make_band(np.zeros(dim), np.ones(dim), 3.0)
    tau = variance_caps(np.ones(dim))
    ids = list(range(members))
    pk, shares = setup_committee(ids)
    t = threshold_for(members)
    rows = []
    for attempt in range(1, repeats + 1):
        rnd = sample_encryption_randomness()
        start = time.perf_counter()
        cts = [encrypt(pk, witness, sample_encryption_randomness()) for _ in ids]
        encrypt_s = time.perf_counter() - start

        start = time.perf_counter()
        total = add_ciphertexts(cts)
        sum_s = time.perf_counter() - start

        chosen = list(range(1, t + 1))
        start = time.perf_counter()
        partials = [partial_decrypt(shares[i], total, chosen,
                                    round_idx=1, class_id=0, attempt=attempt)
                    for i in range(t)]
        partial_s = time.perf_counter() - start

        start = time.perf_counter()
        combine(total, partials, packed_length(dim))
        combine_s = time.perf_counter() - start

        relation = IdealRelation()
        start = time.perf_counter()
        relation.prove(pk, cts[0], band, 0, 1, 0, witness, rnd,
                       n_max=1 << 18, tau=tau, relation="full")
        relation.verify(pk, cts[0], band, 0, 1, 0, n_max=1 << 18, relation="full")
        relation_s = time.perf_counter() - start
        rows.append({
            "encrypt_s": encrypt_s / members,
            "homomorphic_sum_s": sum_s,
            "partial_decrypt_s": partial_s / t,
            "combine_s": combine_s,
            "relation_check_s": relation_s,
            "ciphertext_bytes": cts[0].num_bytes,
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=15)
    p.add_argument("--members", type=int, default=30)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="./results/timing.csv")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = time_once(args.dim, args.members, args.repeats)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
