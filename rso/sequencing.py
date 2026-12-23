"""Sequencing the selected rules.

Rules are evaluated in order and evaluation stops at the first rule that
fires (short-circuit), so the flag decision does not depend on the order but
the evaluation cost does. With per-rule evaluation costs c_i, the expected
cost per transaction of an order is

    sum over positions k of  c_(k) * P(no earlier rule fired).

This is the pipelined-filter / min-sum set-cover problem.
"""

from __future__ import annotations

import numpy as np

from .instance import Instance


def expected_cost(inst: Instance, order: list[int], cost: np.ndarray) -> float:
    """Expected evaluation cost per transaction of evaluating ``order``."""
    alive = np.ones(inst.n_groups, dtype=bool)
    n_alive = float(inst.N)                 # includes transactions no rule hits
    total = 0.0
    for i in order:
        total += cost[i] * n_alive
        hit = alive.copy()
        hit[:] = False
        g = inst.M.indices[inst.M.indptr[i]:inst.M.indptr[i + 1]]
        hit[g] = alive[g]
        n_alive -= inst.n_tx[hit].sum()
        alive &= ~hit
    return total / inst.N


def order_static(inst: Instance, rules: list[int], cost: np.ndarray) -> list[int]:
    """Descending standalone hit rate per unit cost. Optimal when rules fire
    independently; ignores overlap."""
    vol = inst.standalone()["vol"]
    return sorted(rules, key=lambda i: -vol[i] / cost[i])


def order_adaptive(inst: Instance, rules: list[int], cost: np.ndarray) -> list[int]:
    """Greedy: next evaluate the rule that removes the most still-unflagged
    transactions per unit cost (4-approximation for min-sum set cover; Feige,
    Lovasz & Tetali, 2004)."""
    alive = inst.n_tx.astype(np.float64).copy()
    left, order = list(rules), []
    while left:
        gain = inst.MT @ alive
        i = max(left, key=lambda j: gain[j] / cost[j])
        order.append(i)
        left.remove(i)
        alive[inst.M.indices[inst.M.indptr[i]:inst.M.indptr[i + 1]]] = 0.0
    return order


def order_exact(inst: Instance, rules: list[int], cost: np.ndarray,
                max_rules: int = 16) -> list[int] | None:
    """Optimal order by dynamic programming over subsets (small sets only)."""
    k = len(rules)
    if k > max_rules:
        return None
    sub = inst.M[:, rules].tocsr()
    masks = np.zeros(inst.n_groups, dtype=np.int64)
    for j in range(k):
        col = sub[:, [j]].toarray().ravel() > 0
        masks[col] |= 1 << j
    size = 1 << k
    w = np.bincount(masks, weights=inst.n_tx, minlength=size)
    w[0] += inst.N - inst.n_tx.sum()        # transactions no library rule hits
    for j in range(k):                      # subset-sum (zeta) transform
        bit = 1 << j
        idx = np.arange(size)
        has = (idx & bit) > 0
        w[has] += w[idx[has] ^ bit]
    # w[m] = transactions whose hit mask is a subset of m;
    # alive after evaluating set S = w[complement of S]
    full = size - 1
    f = np.full(size, np.inf)
    back = np.zeros(size, dtype=np.int64)
    f[0] = 0.0
    c = [float(cost[i]) for i in rules]
    for S in range(1, size):
        for j in range(k):
            bit = 1 << j
            if S & bit:
                prev = S ^ bit
                cand = f[prev] + c[j] * w[full ^ prev]
                if cand < f[S]:
                    f[S], back[S] = cand, j
    order, S = [], full
    while S:
        j = int(back[S])
        order.append(rules[j])
        S ^= 1 << j
    return order[::-1]


def rule_costs(rules, cost_map: dict[str, float], default: float = 1.0) -> np.ndarray:
    """Evaluation cost of each rule: the sum over its distinct features of the
    cost of the first matching prefix in ``cost_map`` (else ``default``).
    The costs are an illustrative scenario, not measured vendor prices."""
    out = []
    for r in rules:
        c = 0.0
        for f in r.features:
            c += next((v for p, v in cost_map.items() if f.startswith(p)), default)
        out.append(c)
    return np.array(out)
