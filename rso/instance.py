"""The rule-selection problem instance.

Transactions with an identical hit signature (the same set of rules fires)
are interchangeable for selection, so they are merged into one weighted
group. This is lossless and shrinks the problem from hundreds of thousands of
transactions to the number of distinct signatures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass
class Constraints:
    budget_rate: float                 # max share of transactions sent to review
    fpr_max: float | None = None       # max false positives / legitimate transactions

    def label(self) -> str:
        s = f"B={self.budget_rate:.4g}"
        return s if self.fpr_max is None else f"{s},phi={self.fpr_max:.4g}"


@dataclass
class Instance:
    M: sparse.csc_matrix    # (groups x rules) 0/1, float64
    n_tx: np.ndarray        # transactions per group
    n_legit: np.ndarray     # legitimate transactions per group
    n_fraud: np.ndarray     # fraudulent transactions per group
    value: np.ndarray       # fraud value per group
    N: int                  # all transactions in the period (hit or not)
    N_legit: int
    N_fraud: int
    V: float                # total fraud value in the period

    def __post_init__(self):
        self.Mr = self.M.tocsr()
        self.MT = self.M.T.tocsr()

    @property
    def n_rules(self) -> int:
        return self.M.shape[1]

    @property
    def n_groups(self) -> int:
        return self.M.shape[0]

    def limits(self, cons: Constraints) -> tuple[float, float]:
        """Absolute (review volume, false positive) limits."""
        B = np.floor(cons.budget_rate * self.N + 1e-9)
        F = np.inf if cons.fpr_max is None else np.floor(cons.fpr_max * self.N_legit + 1e-9)
        return float(B), float(F)

    def covered(self, x: np.ndarray) -> np.ndarray:
        return (self.M @ np.asarray(x, dtype=np.float64)) > 0

    def totals(self, x: np.ndarray) -> tuple[float, float, float, float]:
        """(fraud value, flagged, false positives, true positives) of subset x."""
        c = self.covered(x)
        return (float(self.value[c].sum()), float(self.n_tx[c].sum()),
                float(self.n_legit[c].sum()), float(self.n_fraud[c].sum()))

    def feasible(self, x: np.ndarray, cons: Constraints) -> bool:
        B, F = self.limits(cons)
        _, vol, fp, _ = self.totals(x)
        return vol <= B and fp <= F

    def metrics(self, x: np.ndarray) -> dict:
        val, vol, fp, tp = self.totals(x)
        return dict(
            n_rules=int(np.sum(x)),
            fraud_value=val,
            capture_value=val / self.V if self.V else 0.0,
            capture_count=tp / self.N_fraud if self.N_fraud else 0.0,
            flagged=int(vol),
            review_rate=vol / self.N,
            approval_rate=1 - vol / self.N,
            fpr=fp / self.N_legit,
            precision=tp / vol if vol else 0.0,
        )

    def standalone(self) -> dict[str, np.ndarray]:
        """Per-rule standalone volume, false positives, true positives, value."""
        return dict(vol=self.MT @ self.n_tx, fp=self.MT @ self.n_legit,
                    tp=self.MT @ self.n_fraud, val=self.MT @ self.value)

    def subset(self, cols) -> "Instance":
        """Instance restricted to some rules (signatures are re-merged)."""
        return _merge(self.M[:, cols].tocsr(), self.n_tx, self.n_legit, self.n_fraud,
                      self.value, self.N, self.N_legit, self.N_fraud, self.V)


def _merge(Mr: sparse.csr_matrix, n_tx, n_legit, n_fraud, value, N, N_legit, N_fraud, V) -> Instance:
    """Merge rows of ``Mr`` with identical patterns; drop rows with no hit."""
    Mr = Mr.tocsr()
    Mr.sort_indices()
    nnz = np.diff(Mr.indptr)
    keys = {}
    gid = np.full(Mr.shape[0], -1, dtype=np.int64)
    reps = []
    indptr, indices = Mr.indptr, Mr.indices
    for r in np.flatnonzero(nnz > 0):
        k = indices[indptr[r]:indptr[r + 1]].tobytes()
        g = keys.get(k)
        if g is None:
            g = keys[k] = len(reps)
            reps.append(r)
        gid[r] = g
    G = len(reps)
    ok = gid >= 0

    def agg(w):
        return np.bincount(gid[ok], weights=np.asarray(w, dtype=np.float64)[ok], minlength=G)

    M = Mr[reps].astype(np.float64).tocsc() if G else sparse.csc_matrix((0, Mr.shape[1]))
    return Instance(M, agg(n_tx), agg(n_legit), agg(n_fraud), agg(value),
                    int(N), int(N_legit), int(N_fraud), float(V))


def build_instance(H: sparse.spmatrix, y: np.ndarray, amount: np.ndarray) -> Instance:
    """Build an instance from a (transactions x rules) hit matrix."""
    y = np.asarray(y, dtype=np.float64)
    v = np.asarray(amount, dtype=np.float64) * y
    ones = np.ones(len(y))
    return _merge(H.tocsr(), ones, 1 - y, y, v,
                  len(y), int((1 - y).sum()), int(y.sum()), float(v.sum()))
