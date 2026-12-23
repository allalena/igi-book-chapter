"""Solvers for the rule-selection problem.

    maximize   fraud value in the union of the selected rules' hit sets
    subject to |union| <= B                       (review capacity)
               false positives <= phi * N_legit   (false-positive ceiling)

Exact: integer program via OR-Tools CP-SAT or CBC (PuLP).
Heuristic: greedy marginal-gain, genetic algorithm with repair, simulated
annealing. Baselines: full library, top-k by standalone precision or value.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .instance import Constraints, Instance

CENTS = 100  # CP-SAT needs integer coefficients: value is scaled to cents


@dataclass
class Solution:
    method: str
    x: np.ndarray                 # bool, selected rules
    objective: float              # fraud value captured on the solve period
    runtime: float
    feasible: bool = True
    status: str = ""
    bound: float | None = None    # proven upper bound (exact solvers)
    info: dict = field(default_factory=dict)


def _finish(method, inst, cons, x, t0, **kw) -> Solution:
    x = np.asarray(x, dtype=bool)
    return Solution(method, x, inst.totals(x)[0], time.perf_counter() - t0,
                    feasible=inst.feasible(x, cons), **kw)


# --------------------------------------------------------------------------
# exact
# --------------------------------------------------------------------------

def solve_cpsat(inst: Instance, cons: Constraints, time_limit: float = 300.0,
                workers: int = 8, seed: int = 0, hint: np.ndarray | None = None) -> Solution:
    """Integer program solved with OR-Tools CP-SAT.

    x_i = 1 if rule i is active, z_g = 1 if signature group g is flagged.
    z_g >= x_i for every rule i that hits g (a selected rule flags all it hits)
    z_g <= sum of x_i over rules that hit g (only needed where g holds fraud)
    """
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    B, F = inst.limits(cons)
    sa = inst.standalone()
    allowed = (sa["vol"] <= B) & (sa["fp"] <= F)      # a rule over budget alone can never be used

    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(inst.n_rules)]
    for i in np.flatnonzero(~allowed):
        m.Add(x[i] == 0)
    z = [m.NewBoolVar(f"z{g}") for g in range(inst.n_groups)]
    Mr = inst.Mr
    for g in range(inst.n_groups):
        rules = Mr.indices[Mr.indptr[g]:Mr.indptr[g + 1]]
        for i in rules:
            m.AddImplication(x[i], z[g])
        m.AddBoolOr([x[i] for i in rules] + [z[g].Not()])
    m.Add(sum(int(n) * z[g] for g, n in enumerate(inst.n_tx)) <= int(B))
    if np.isfinite(F):
        m.Add(sum(int(n) * z[g] for g, n in enumerate(inst.n_legit) if n > 0) <= int(F))
    val = np.rint(inst.value * CENTS).astype(np.int64)
    m.Maximize(sum(int(v) * z[g] for g, v in enumerate(val) if v > 0))
    if hint is not None:
        cov = inst.covered(hint)
        for i in range(inst.n_rules):
            m.AddHint(x[i], int(hint[i]))
        for g in range(inst.n_groups):
            m.AddHint(z[g], int(cov[g]))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = seed
    status = solver.Solve(m)
    name = solver.StatusName(status)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        xs = np.array([solver.Value(v) for v in x], dtype=bool)
        bound = solver.BestObjectiveBound() / CENTS
    else:
        xs, bound = np.zeros(inst.n_rules, dtype=bool), None
    return _finish("ilp", inst, cons, xs, t0, status=name, bound=bound)


def solve_cbc(inst: Instance, cons: Constraints, time_limit: float = 300.0,
              threads: int = 1) -> Solution:
    """The same integer program solved with CBC through PuLP. Optional and not
    part of the default experiments: the CBC binary bundled with PuLP crashed
    on some instances on Windows. Single-threaded by default."""
    import pulp

    t0 = time.perf_counter()
    B, F = inst.limits(cons)
    prob = pulp.LpProblem("rule_selection", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(inst.n_rules)]
    z = [pulp.LpVariable(f"z{g}", cat="Binary") for g in range(inst.n_groups)]
    prob += pulp.lpSum(float(v) * z[g] for g, v in enumerate(inst.value) if v > 0)
    Mr = inst.Mr
    for g in range(inst.n_groups):
        rules = Mr.indices[Mr.indptr[g]:Mr.indptr[g + 1]]
        for i in rules:
            prob += z[g] >= x[i]
        if inst.value[g] > 0:
            prob += z[g] <= pulp.lpSum(x[i] for i in rules)
    prob += pulp.lpSum(float(n) * z[g] for g, n in enumerate(inst.n_tx)) <= B
    if np.isfinite(F):
        prob += pulp.lpSum(float(n) * z[g] for g, n in enumerate(inst.n_legit) if n > 0) <= F
    try:
        prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, threads=threads))
    except pulp.PulpSolverError as e:      # the bundled CBC binary can crash
        return _finish("ilp_cbc", inst, cons, np.zeros(inst.n_rules, dtype=bool), t0,
                       status=f"ERROR: {str(e)[:60]}")
    xs = np.array([(v.value() or 0) > 0.5 for v in x], dtype=bool)
    # LpStatus says "Optimal" for any incumbent at the time limit; sol_status
    # distinguishes a proven optimum from a merely feasible solution.
    status = "OPTIMAL" if prob.sol_status == pulp.LpSolutionOptimal else "FEASIBLE"
    return _finish("ilp_cbc", inst, cons, xs, t0, status=status)


def solve_highs(inst: Instance, cons: Constraints, time_limit: float = 300.0) -> Solution:
    """The same integer program solved with HiGHS (through SciPy)."""
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp

    t0 = time.perf_counter()
    B, F = inst.limits(cons)
    n, G = inst.n_rules, inst.n_groups
    coo = inst.M.tocoo()
    k = coo.nnz
    # x_i - z_g <= 0 for every (group, rule) incidence
    A1 = sparse.coo_matrix(
        (np.r_[np.ones(k), -np.ones(k)], (np.r_[np.arange(k), np.arange(k)],
                                          np.r_[coo.col, n + coo.row])), shape=(k, n + G))
    # z_g - sum_i x_i <= 0 for groups that hold fraud value
    fg = np.flatnonzero(inst.value > 0)
    A2 = sparse.hstack([-inst.Mr[fg], sparse.coo_matrix(
        (np.ones(len(fg)), (np.arange(len(fg)), fg)), shape=(len(fg), G))])
    rows = [sparse.coo_matrix(np.r_[np.zeros(n), inst.n_tx][None, :])]
    ub = [B]
    if np.isfinite(F):
        rows.append(sparse.coo_matrix(np.r_[np.zeros(n), inst.n_legit][None, :]))
        ub.append(F)
    A = sparse.vstack([A1, A2] + rows).tocsr()
    hi = np.r_[np.zeros(k + len(fg)), ub]
    sa = inst.standalone()
    xub = ((sa["vol"] <= B) & (sa["fp"] <= F)).astype(float)
    res = milp(c=-np.r_[np.zeros(n), inst.value],
               constraints=LinearConstraint(A, -np.inf, hi),
               integrality=np.ones(n + G), bounds=Bounds(0, np.r_[xub, np.ones(G)]),
               options=dict(time_limit=time_limit, mip_rel_gap=0.0))
    if res.x is None:
        return _finish("ilp_highs", inst, cons, np.zeros(n, dtype=bool), t0, status=res.message)
    status = "OPTIMAL" if res.status == 0 else "FEASIBLE"
    bound = -res.mip_dual_bound if getattr(res, "mip_dual_bound", None) is not None else None
    return _finish("ilp_highs", inst, cons, res.x[:n] > 0.5, t0, status=status, bound=bound)


# --------------------------------------------------------------------------
# greedy
# --------------------------------------------------------------------------

def solve_greedy(inst: Instance, cons: Constraints, mode: str = "ratio") -> Solution:
    """Greedy marginal-gain selection.

    ``ratio``: at each step add the feasible rule with the highest marginal
    fraud value per marginal review volume (cost-benefit greedy of Khuller et
    al., 1999), then return the better of that set and the best single rule.
    ``gain``: add the feasible rule with the highest marginal fraud value.
    """
    t0 = time.perf_counter()
    B, F = inst.limits(cons)
    n = inst.n_rules
    x = np.zeros(n, dtype=bool)
    cnt = np.zeros(inst.n_groups)
    vol = fp = 0.0
    order = []
    while True:
        unc = cnt == 0
        dval = inst.MT @ (inst.value * unc)
        dvol = inst.MT @ (inst.n_tx * unc)
        dfp = inst.MT @ (inst.n_legit * unc)
        ok = (~x) & (dval > 0) & (vol + dvol <= B) & (fp + dfp <= F)
        if not ok.any():
            break
        score = dval / np.maximum(dvol, 1e-12) if mode == "ratio" else dval
        i = int(np.argmax(np.where(ok, score, -np.inf)))
        x[i] = True
        order.append(i)
        cnt += inst.M[:, [i]].toarray().ravel()
        vol += dvol[i]
        fp += dfp[i]
    if mode == "ratio":
        sa = inst.standalone()
        ok = (sa["vol"] <= B) & (sa["fp"] <= F)
        if ok.any():
            j = int(np.argmax(np.where(ok, sa["val"], -np.inf)))
            if sa["val"][j] > inst.totals(x)[0]:
                x = np.zeros(n, dtype=bool)
                x[j] = True
                order = [j]
    return _finish(f"greedy_{mode}" if mode != "ratio" else "greedy", inst, cons, x, t0,
                   info=dict(order=order))


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

def solve_full(inst: Instance, cons: Constraints) -> Solution:
    """Status quo: every rule in the library is active (usually over budget)."""
    t0 = time.perf_counter()
    return _finish("full_library", inst, cons, np.ones(inst.n_rules, dtype=bool), t0)


def solve_topk(inst: Instance, cons: Constraints, by: str = "precision") -> Solution:
    """Common practice: rank rules by a standalone statistic and activate them
    in that order, skipping any rule that would break a constraint."""
    t0 = time.perf_counter()
    B, F = inst.limits(cons)
    sa = inst.standalone()
    score = sa["tp"] / np.maximum(sa["vol"], 1) if by == "precision" else sa["val"]
    x = np.zeros(inst.n_rules, dtype=bool)
    cnt = np.zeros(inst.n_groups)
    for i in np.argsort(-score, kind="stable"):
        new = cnt + inst.M[:, [i]].toarray().ravel()
        c = new > 0
        if inst.n_tx[c].sum() > B or inst.n_legit[c].sum() > F:
            continue                                     # does not fit: try the next one
        x[i], cnt = True, new
    return _finish(f"topk_{by}", inst, cons, x, t0)


# --------------------------------------------------------------------------
# genetic algorithm
# --------------------------------------------------------------------------

def prune(inst: Instance, x: np.ndarray) -> np.ndarray:
    """Drop every rule whose removal loses no captured fraud value, trying
    the rules with the largest review volume first and repeating until no
    rule can be dropped. The result captures the same value with no more
    review volume and no more false positives, so it stays feasible."""
    x = np.asarray(x, dtype=bool).copy()
    vol = inst.standalone()["vol"]
    base = inst.totals(x)[0]
    changed = True
    while changed:
        changed = False
        for i in sorted(np.flatnonzero(x), key=lambda i: -vol[i]):
            x[i] = False
            if inst.totals(x)[0] >= base - 1e-9:
                changed = True
            else:
                x[i] = True
    return x


def _columns(inst: Instance) -> list[np.ndarray]:
    """Row indices hit by each rule (cached on the instance)."""
    col = getattr(inst, "_col_cache", None)
    if col is None:
        M = inst.M
        col = [M.indices[M.indptr[i]:M.indptr[i + 1]] for i in range(inst.n_rules)]
        inst._col_cache = col
    return col


def _repair(inst: Instance, x: np.ndarray, B: float, F: float,
            rng: np.random.Generator, with_value: bool = False):
    """Drop rules until the capacity and false-positive limits hold. The rule
    removed is the one that gives up the least fraud value per unit of review
    volume freed.

    Coverage counts are kept per group and updated as rules are dropped, so
    the work is proportional to the hits of the selected rules, not to the
    whole library. With ``with_value`` the fraud value of the repaired set is
    returned too."""
    x = x.copy()
    col = _columns(inst)
    n_tx, n_legit, value = inst.n_tx, inst.n_legit, inst.value
    cnt = np.zeros(inst.n_groups, dtype=np.int32)
    for i in np.flatnonzero(x):
        cnt[col[i]] += 1
    cov = cnt > 0
    vol, fp = n_tx[cov].sum(), n_legit[cov].sum()
    while vol > B or fp > F:
        best, best_ratio = -1, np.inf
        for i in np.flatnonzero(x):
            idx = col[i]
            own = idx[cnt[idx] == 1]                     # groups held by this rule alone
            uvol = n_tx[own].sum()
            if uvol > 0:
                ratio = value[own].sum() / uvol
                if ratio < best_ratio:
                    best, best_ratio = int(i), ratio
        if best < 0:                                     # nothing frees volume on its own
            best = int(rng.choice(np.flatnonzero(x)))
        idx = col[best]
        own = idx[cnt[idx] == 1]
        vol -= n_tx[own].sum()
        fp -= n_legit[own].sum()
        cnt[idx] -= 1
        x[best] = False
    if with_value:
        return x, float(value[cnt > 0].sum())
    return x


def solve_ga(inst: Instance, cons: Constraints, pop_size: int = 60, generations: int = 150,
             patience: int = 40, p_cross: float = 0.9, seed: int = 0,
             time_limit: float = 300.0) -> Solution:
    """Genetic algorithm: binary chromosome, tournament selection, uniform
    crossover, bit-flip mutation, elitism, and a repair operator that restores
    feasibility."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    B, F = inst.limits(cons)
    n = inst.n_rules
    p_mut = 1.0 / n

    def repair_all(P):
        out = [_repair(inst, p, B, F, rng, with_value=True) for p in P]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    dens = rng.uniform(1.0 / n, min(0.5, 20.0 / n), size=pop_size)
    P = rng.uniform(size=(pop_size, n)) < dens[:, None]
    P, fit = repair_all(P)
    best_x, best_f, stall, gen = P[fit.argmax()].copy(), fit.max(), 0, 0
    for gen in range(1, generations + 1):
        if time.perf_counter() - t0 > time_limit:
            break
        top = np.argsort(-fit)[:2]
        elite, elite_fit = P[top].copy(), fit[top].copy()
        a = rng.integers(pop_size, size=(pop_size, 3))
        parents = P[a[np.arange(pop_size), fit[a].argmax(axis=1)]]
        mates = parents[rng.permutation(pop_size)]
        mask = rng.uniform(size=(pop_size, n)) < 0.5
        do_x = rng.uniform(size=pop_size) < p_cross
        kids = np.where(do_x[:, None] & mask, mates, parents)
        kids ^= rng.uniform(size=(pop_size, n)) < p_mut
        kids, kfit = repair_all(kids)
        kids[:2], kfit[:2] = elite, elite_fit
        P, fit = kids, kfit
        if fit.max() > best_f + 1e-9:
            best_x, best_f, stall = P[fit.argmax()].copy(), fit.max(), 0
        else:
            stall += 1
            if stall >= patience:
                break
    return _finish("ga", inst, cons, best_x, t0, info=dict(generations=gen))


# --------------------------------------------------------------------------
# simulated annealing
# --------------------------------------------------------------------------

def solve_sa(inst: Instance, cons: Constraints, n_iter: int = 30_000, seed: int = 0,
             t_end_ratio: float = 1e-3) -> Solution:
    """Simulated annealing over rule subsets. Moves: add a rule, remove a
    rule, or swap one for another; moves that break a constraint are
    rejected; geometric cooling."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    B, F = inst.limits(cons)
    n = inst.n_rules
    M = inst.M
    col = [M.indices[M.indptr[i]:M.indptr[i + 1]] for i in range(n)]
    value, n_tx, n_legit = inst.value, inst.n_tx, inst.n_legit
    sa = inst.standalone()
    usable = np.flatnonzero((sa["vol"] <= B) & (sa["fp"] <= F) & (sa["val"] > 0))
    if usable.size == 0:
        return _finish("sa", inst, cons, np.zeros(n, dtype=bool), t0)

    x = np.zeros(n, dtype=bool)
    cnt = np.zeros(inst.n_groups, dtype=np.int32)
    val = vol = fp = 0.0

    def delta(i, add):
        g = col[i]
        g = g[cnt[g] == (0 if add else 1)]
        s = 1.0 if add else -1.0
        return s * value[g].sum(), s * n_tx[g].sum(), s * n_legit[g].sum()

    def apply(i, add):
        cnt[col[i]] += 1 if add else -1
        x[i] = add

    temp = max(float(np.median(sa["val"][usable])) * 0.5, 1e-9)
    alpha = t_end_ratio ** (1.0 / n_iter)
    best_x, best_val = x.copy(), 0.0
    for _ in range(n_iter):
        sel = np.flatnonzero(x)
        u = rng.uniform()
        if sel.size == 0 or u < 0.4:
            move = "add"
        elif u < 0.7:
            move = "remove"
        else:
            move = "swap"
        i_out = int(rng.choice(sel)) if move != "add" else -1
        i_in = int(rng.choice(usable)) if move != "remove" else -1
        if i_in >= 0 and x[i_in]:
            temp *= alpha
            continue
        dv = dw = df = 0.0
        if i_out >= 0:
            dv, dw, df = delta(i_out, False)
            apply(i_out, False)
        if i_in >= 0:
            a, b, c = delta(i_in, True)
            dv, dw, df = dv + a, dw + b, df + c
            apply(i_in, True)
        ok = vol + dw <= B and fp + df <= F
        if ok and (dv >= 0 or rng.uniform() < np.exp(dv / temp)):
            val, vol, fp = val + dv, vol + dw, fp + df
            if val > best_val + 1e-9:
                best_x, best_val = x.copy(), val
        else:                                            # undo
            if i_in >= 0:
                apply(i_in, False)
            if i_out >= 0:
                apply(i_out, True)
        temp *= alpha
    return _finish("sa", inst, cons, best_x, t0)


SOLVERS = {
    "ilp": solve_cpsat,
    "ilp_cbc": solve_cbc,
    "ilp_highs": solve_highs,
    "greedy": solve_greedy,
    "ga": solve_ga,
    "sa": solve_sa,
    "topk_precision": lambda inst, cons: solve_topk(inst, cons, "precision"),
    "topk_value": lambda inst, cons: solve_topk(inst, cons, "value"),
    "full_library": solve_full,
}
STOCHASTIC = ("ga", "sa")
