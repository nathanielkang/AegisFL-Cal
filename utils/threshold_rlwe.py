"""Additive threshold RLWE encryption with coefficient packing.

Parameters: ring degree 2^13, modulus of three 50-bit primes, scale 2^92,
per-member flooding 2^83. Only ciphertext additions are supported, which is all
the protocol needs. The secret key is Shamir-shared with threshold t.

Decryption fixes the decrypting set T first. Each member multiplies its share
term by its Lagrange weight *before* adding its flood, so the floods add without
weights and the decoding error stays at (B_ct + t * B_fl) / Delta, about 2^-5.
Weighting already-flooded shares would multiply each flood by a Lagrange
coefficient modulo q and would not decode at these parameters. If a member of T
drops out, a new T is announced and every remaining member draws a fresh flood
and a fresh zero-sum mask. Pairwise PRF seeds are created in key setup.

Research code: key setup is simulated in one process, there is no network layer,
and nothing here is constant-time.
"""
import hashlib
import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:  # optional, only speeds up big-integer products
    from gmpy2 import mpz as _big
except ImportError:
    _big = int

Poly = List[int]

RING_DEGREE = 1 << 13
PRIME_BITS = 50
PRIME_COUNT = 3
LOG_SCALE = 92
LOG_FLOOD = 83
CBD_ETA = 21  # centered binomial, standard deviation sqrt(21/2) ~ 3.24
MAX_PARTIES = 30


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
def _is_prime(n: int) -> bool:
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if n < 2:
        return False
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in small:  # deterministic far beyond 50-bit inputs
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


@lru_cache(maxsize=1)
def modulus_primes() -> Tuple[int, ...]:
    """Largest 50-bit primes congruent to 1 modulo 2 * RING_DEGREE."""
    step = 2 * RING_DEGREE
    candidate = ((1 << PRIME_BITS) - 1) // step * step + 1
    primes: List[int] = []
    while len(primes) < PRIME_COUNT:
        if candidate.bit_length() == PRIME_BITS and _is_prime(candidate):
            primes.append(candidate)
        candidate -= step
    return tuple(primes)


@lru_cache(maxsize=1)
def modulus() -> int:
    q = 1
    for p in modulus_primes():
        q *= p
    return q


def _coefficient_bytes() -> int:
    return (modulus().bit_length() + 7) // 8


# --------------------------------------------------------------------------
# Sampling (operating-system randomness, independent of experiment seeds)
# --------------------------------------------------------------------------
def _sample_uniform() -> Poly:
    q = modulus()
    return [secrets.randbelow(q) for _ in range(RING_DEGREE)]


def _sample_ternary() -> Poly:
    out: List[int] = []
    while len(out) < RING_DEGREE:
        out.extend(b % 3 - 1 for b in os.urandom(RING_DEGREE) if b < 255)
    return out[:RING_DEGREE]


def _sample_noise() -> Poly:
    width = 2 * CBD_ETA
    raw = np.frombuffer(os.urandom((RING_DEGREE * width + 7) // 8), dtype=np.uint8)
    bits = np.unpackbits(raw)[:RING_DEGREE * width].reshape(RING_DEGREE, width)
    bits = bits.astype(np.int64)
    noise = bits[:, :CBD_ETA].sum(axis=1) - bits[:, CBD_ETA:].sum(axis=1)
    return [int(v) for v in noise]


def _sample_flood() -> Poly:
    bound = 1 << LOG_FLOOD
    return [secrets.randbelow(2 * bound + 1) - bound for _ in range(RING_DEGREE)]


# --------------------------------------------------------------------------
# Ring arithmetic in Z_q[X] / (X^N + 1)
# --------------------------------------------------------------------------
def _add(*polys: Sequence[int]) -> Poly:
    q = modulus()
    return [sum(c) % q for c in zip(*polys)]


def _mul(a: Sequence[int], b: Sequence[int]) -> Poly:
    """Negacyclic product by Kronecker substitution."""
    q, n = modulus(), RING_DEGREE
    slot = (2 * q.bit_length() + n.bit_length() + 7) // 8

    def pack(poly):
        return int.from_bytes(
            b"".join((c % q).to_bytes(slot, "little") for c in poly), "little")

    product = int(_big(pack(a)) * _big(pack(b)))
    raw = product.to_bytes(2 * n * slot, "little")
    coeff = [int.from_bytes(raw[i * slot:(i + 1) * slot], "little")
             for i in range(2 * n)]
    return [(coeff[i] - coeff[i + n]) % q for i in range(n)]


# --------------------------------------------------------------------------
# Scheme
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PublicKey:
    b: Tuple[int, ...]
    a: Tuple[int, ...]

    def digest(self) -> bytes:
        return _digest_polys(self.b, self.a)


@dataclass(frozen=True)
class KeyShare:
    """One member's Shamir share. Held by the client, never by the server."""
    index: int  # evaluation point, 1..n_t
    share: Tuple[int, ...]
    pairwise: Tuple[Tuple[int, bytes], ...]  # (other index, 32-byte seed)


@dataclass(frozen=True)
class Ciphertext:
    c0: Tuple[int, ...]
    c1: Tuple[int, ...]

    def digest(self) -> bytes:
        return _digest_polys(self.c0, self.c1)

    @property
    def num_bytes(self) -> int:
        return 2 * RING_DEGREE * _coefficient_bytes()


@dataclass(frozen=True)
class EncryptionRandomness:
    u: Tuple[int, ...]
    e0: Tuple[int, ...]
    e1: Tuple[int, ...]

    def in_range(self) -> bool:
        return (len(self.u) == len(self.e0) == len(self.e1) == RING_DEGREE
                and all(-1 <= v <= 1 for v in self.u)
                and all(abs(v) <= CBD_ETA for v in self.e0)
                and all(abs(v) <= CBD_ETA for v in self.e1))


def _digest_polys(*polys: Sequence[int]) -> bytes:
    width, h = _coefficient_bytes(), hashlib.sha256()
    for poly in polys:
        h.update(b"".join(c.to_bytes(width, "little") for c in poly))
    return h.digest()


def threshold_for(num_members: int) -> int:
    return num_members // 2 + 1


def _pair_key(i: int, j: int) -> Tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _prf_ring(seed: bytes, round_idx: int, class_id: int, attempt: int,
              indices: Sequence[int]) -> Poly:
    """Domain-separated SHAKE256 expanded to uniform coefficients modulo q.

    Rejection sampling keeps the coefficients unbiased. The domain is
    (round, class, attempt, T) with T written as sorted evaluation points.
    """
    q = modulus()
    width = (q.bit_length() + 7) // 8
    mask = (1 << q.bit_length()) - 1
    domain = repr((int(round_idx), int(class_id), int(attempt),
                   tuple(sorted(int(v) for v in indices)))).encode()
    out: List[int] = []
    counter = 0
    while len(out) < RING_DEGREE:
        shake = hashlib.shake_256()
        shake.update(b"aegisfl-cal/mask/v1")
        shake.update(seed)
        shake.update(domain)
        shake.update(counter.to_bytes(4, "little"))
        raw = shake.digest(width * RING_DEGREE)
        for offset in range(0, len(raw), width):
            value = int.from_bytes(raw[offset:offset + width], "little") & mask
            if value < q:
                out.append(value)
                if len(out) == RING_DEGREE:
                    break
        counter += 1
    return out


def setup_committee(member_ids: Sequence[int]) -> Tuple[PublicKey, Dict[int, KeyShare]]:
    """Joint key for one round: secret = sum of the members' ternary secrets.

    The sum of the members' sharing polynomials is sampled directly. It has the
    same distribution as adding one polynomial per member, but it means this
    function plays the part of a trusted setup.
    """
    n = len(member_ids)
    if not 1 <= n <= MAX_PARTIES:
        raise ValueError(f"committee size {n} is outside 1..{MAX_PARTIES}")
    q, t = modulus(), threshold_for(n)
    secret = [sum(c) for c in zip(*(_sample_ternary() for _ in range(n)))]
    noise = [sum(c) for c in zip(*(_sample_noise() for _ in range(n)))]
    a = _sample_uniform()
    b = _add([-c for c in _mul(a, secret)], noise)

    higher = [_sample_uniform() for _ in range(t - 1)]
    positions = {member: position for position, member in enumerate(member_ids, start=1)}
    seeds = {}
    ordered = sorted(positions.values())
    for left in ordered:
        for right in ordered:
            if left < right:
                seeds[(left, right)] = os.urandom(32)
    shares = {}
    for member, position in positions.items():
        value = [0] * RING_DEGREE
        for coeffs in reversed(higher):
            value = [(v + c) * position % q for v, c in zip(value, coeffs)]
        value = [(v + s) % q for v, s in zip(value, secret)]
        pairwise = tuple(
            (other, seeds[_pair_key(position, other)])
            for other in ordered if other != position)
        shares[member] = KeyShare(position, tuple(value), pairwise)
    return PublicKey(tuple(b), tuple(a)), shares


def sample_encryption_randomness() -> EncryptionRandomness:
    return EncryptionRandomness(tuple(_sample_ternary()), tuple(_sample_noise()),
                                tuple(_sample_noise()))


def encrypt(pk: PublicKey, message: Sequence[int], rnd: EncryptionRandomness) -> Ciphertext:
    """c0 = b u + e0 + Delta m, c1 = a u + e1, one message entry per coefficient."""
    if len(message) > RING_DEGREE:
        raise ValueError("message does not fit in one ciphertext")
    encoded = [int(m) << LOG_SCALE for m in message]
    encoded += [0] * (RING_DEGREE - len(encoded))
    c0 = _add(_mul(pk.b, rnd.u), rnd.e0, encoded)
    c1 = _add(_mul(pk.a, rnd.u), rnd.e1)
    return Ciphertext(tuple(c0), tuple(c1))


def add_ciphertexts(cts: Sequence[Ciphertext]) -> Ciphertext:
    if not 1 <= len(cts) <= MAX_PARTIES:
        raise ValueError(f"the noise budget covers 1..{MAX_PARTIES} ciphertexts")
    return Ciphertext(tuple(_add(*(ct.c0 for ct in cts))),
                      tuple(_add(*(ct.c1 for ct in cts))))


def _lagrange_at_zero(index: int, indices: Sequence[int]) -> int:
    q, num, den = modulus(), 1, 1
    for other in indices:
        if other != index:
            num = num * other % q
            den = den * (other - index) % q
    return num * pow(den, -1, q) % q


def zero_sum_mask(share: KeyShare, indices: Sequence[int], round_idx: int,
                  class_id: int, attempt: int) -> Poly:
    """z_i = sum_{j>i} PRF(k_ij; r,c,u,T) - sum_{j<i} PRF(k_ij; r,c,u,T)."""
    q = modulus()
    seeds = dict(share.pairwise)
    mask = [0] * RING_DEGREE
    for other in indices:
        if other == share.index:
            continue
        poly = _prf_ring(seeds[other], round_idx, class_id, attempt, indices)
        if other > share.index:
            mask = [(a + b) % q for a, b in zip(mask, poly)]
        else:
            mask = [(a - b) % q for a, b in zip(mask, poly)]
    return mask


def partial_decrypt(share: KeyShare, ct: Ciphertext, indices: Sequence[int], *,
                    round_idx: int, class_id: int, attempt: int) -> Poly:
    """lambda_i * c1 * s_i + flood_i + z_i for the fixed decrypting set `indices`."""
    if len(set(indices)) != len(indices) or share.index not in indices:
        raise ValueError("indices must be distinct and contain this member")
    if attempt < 1:
        raise ValueError("attempt numbers start at 1")
    weight = _lagrange_at_zero(share.index, indices)
    term = _mul(ct.c1, share.share)
    flooded = _add([weight * c for c in term], _sample_flood())
    return _add(flooded, zero_sum_mask(share, indices, round_idx, class_id, attempt))


def combine(ct: Ciphertext, partials: Sequence[Poly], length: int) -> List[int]:
    """Sum the partial decryptions and round to the integer lattice."""
    q, half = modulus(), 1 << (LOG_SCALE - 1)
    noisy = _add(ct.c0, *partials)[:length]
    out = []
    for c in noisy:
        centered = c - q if c > q // 2 else c
        out.append((centered + half) >> LOG_SCALE)
    return out
