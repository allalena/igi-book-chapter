"""Correctness tests on small random instances, checked against brute force."""

from itertools import combinations, permutations

import numpy as np
import pytest
from scipy import sparse

from rso.instance import Constraints, build_instance
from rso.sequencing import expected_cost, order_adaptive, order_exact
from rso.solvers import (solve_cpsat, solve_ga, solve_greedy, solve_highs,
                         solve_sa, solve_topk)


def random_instance(seed, n_tx=400, n_rules=10):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n_tx) < 0.15).astype(int)
    amount = np.round(rng.lognormal(3, 1, n_tx), 2)
    H = np.zeros((n_tx, n_rules), dtype=np.uint8)
    for j in range(n_rules):
        p = np.where(y == 1, rng.uniform(0.05, 0.5), rng.uniform(0.01, 0.15))
        H[:, j] = rng.uniform(size=n_tx) < p
    return build_instance(sparse.csc_matrix(H), y, amount), H, y, amount


def brute_force(inst, cons):
    best = 0.0
    n = inst.n_rules
    for k in range(n + 1):
        for S in combinations(range(n), k):
            x = np.zeros(n, dtype=bool)
            x[list(S)] = True
            if inst.feasible(x, cons):
                best = max(best, inst.totals(x)[0])
    return best


def test_instance_matches_raw_data():
    inst, H, y, amount = random_instance(0)
    x = np.zeros(inst.n_rules, dtype=bool)
    x[[1, 4, 7]] = True
    flag = H[:, x].any(axis=1)
    val, vol, fp, tp = inst.totals(x)
    assert vol == flag.sum()
    assert fp == (flag & (y == 0)).sum()
    assert tp == (flag & (y == 1)).sum()
    assert val == pytest.approx((amount * y)[flag].sum())


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("cons", [Constraints(0.15), Constraints(0.3, 0.2), Constraints(0.5, 0.25)])
def test_exact_solvers_match_brute_force(seed, cons):
    inst, *_ = random_instance(seed)
    opt = brute_force(inst, cons)
    for solve in (solve_cpsat, solve_highs):
        s = solve(inst, cons, time_limit=60)
        assert s.feasible
        assert s.status == "OPTIMAL"
        assert s.objective == pytest.approx(opt, abs=0.011)


@pytest.mark.parametrize("seed", range(4))
def test_heuristics_feasible_and_bounded(seed):
    inst, *_ = random_instance(seed)
    cons = Constraints(0.3, 0.2)
    opt = brute_force(inst, cons)
    for s in (solve_greedy(inst, cons), solve_greedy(inst, cons, "gain"),
              solve_ga(inst, cons, generations=40, seed=seed),
              solve_sa(inst, cons, n_iter=4000, seed=seed),
              solve_topk(inst, cons, "precision"), solve_topk(inst, cons, "value")):
        assert s.feasible, s.method
        assert s.objective <= opt + 1e-6, s.method
        assert s.objective == pytest.approx(inst.totals(s.x)[0])
    assert solve_sa(inst, cons, n_iter=4000, seed=seed).objective >= 0.9 * opt


def test_sequencing_exact_is_optimal():
    inst, *_ = random_instance(3, n_rules=6)
    rng = np.random.default_rng(0)
    cost = rng.uniform(1, 5, inst.n_rules)
    rules = list(range(6))
    best = min(expected_cost(inst, list(o), cost) for o in permutations(rules))
    assert expected_cost(inst, order_exact(inst, rules, cost), cost) == pytest.approx(best)
    assert expected_cost(inst, order_adaptive(inst, rules, cost), cost) <= 4 * best


def test_prune_keeps_value_and_feasibility():
    from rso.solvers import prune
    for seed in range(4):
        inst = random_instance(seed)[0]
        cons = Constraints(0.2)
        x = solve_greedy(inst, cons).x
        xp = prune(inst, x)
        assert abs(inst.totals(xp)[0] - inst.totals(x)[0]) < 1e-9
        assert inst.feasible(xp, cons) and xp.sum() <= x.sum() and not (xp & ~x).any()
