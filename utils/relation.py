"""Ideal functionality for the ciphertext-bound statistics relation.

THIS IS NOT A ZERO-KNOWLEDGE PROOF. It stands in for the composite argument
(Pedersen commitment, Bulletproof band circuit, linear relation over the
encryption equations). The functionality receives the witness, checks it
directly, and tells the server only accept or reject. It therefore reproduces
which submissions are accepted, but not proof size, proving time, verification
time, or any cryptographic guarantee against a real prover.
"""
import hashlib
from typing import Optional, Sequence, Set

from utils.fixed_point import Band, satisfies_relation
from utils.threshold_rlwe import Ciphertext, EncryptionRandomness, PublicKey, encrypt


def statement_digest(pk: PublicKey, ct: Ciphertext, band: Band,
                     class_id: int, round_idx: int, client_id: int,
                     n_max: int, relation: str) -> bytes:
    """Hash of the public statement, including every ciphertext byte."""
    h = hashlib.sha256(b"aegisfl-cal/statement/v2")
    h.update(pk.digest())
    h.update(ct.digest())
    h.update(repr((list(band[0]), list(band[1]), int(class_id),
                   int(round_idx), int(client_id), int(n_max),
                   relation)).encode())
    return h.digest()


class IdealRelation:
    def __init__(self) -> None:
        self._accepted: Set[bytes] = set()

    def prove(self, pk: PublicKey, ct: Ciphertext, band: Band, class_id: int,
              round_idx: int, client_id: int, witness: Sequence[int],
              randomness: EncryptionRandomness, *, n_max: int,
              tau: Optional[Sequence[int]], relation: str) -> None:
        """Record the statement if the witness opens `ct` and satisfies the relation."""
        if (randomness.in_range()
                and satisfies_relation(witness, band, n_max=n_max, tau=tau,
                                       relation=relation)
                and encrypt(pk, witness, randomness) == ct):
            self._accepted.add(statement_digest(
                pk, ct, band, class_id, round_idx, client_id, n_max, relation))

    def verify(self, pk: PublicKey, ct: Ciphertext, band: Band, class_id: int,
               round_idx: int, client_id: int, *, n_max: int,
               relation: str) -> bool:
        return statement_digest(
            pk, ct, band, class_id, round_idx, client_id, n_max,
            relation) in self._accepted
