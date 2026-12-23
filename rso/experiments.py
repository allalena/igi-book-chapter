"""Experiments. Every function writes plain CSV/JSON files under
``results/<dataset>/`` so tables and figures can be rebuilt without rerunning
solvers. Rules are mined on the legacy/train periods, selected on the
``select`` period and evaluated on the ``oot`` period."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import rules as R
from .data import LOADERS, Prepared, make_synthetic
from .instance import Constraints, Instance, build_instance
from .sequencing import (expected_cost, order_adaptive, order_exact, order_static,
                         rule_costs)
from .solvers import SOLVERS, STOCHASTIC, Solution, solve_cpsat, solve_greedy


@dataclass
class Config:
    dataset: str
    loader: str = ""
    loader_args: dict = field(default_factory=dict)
    library_size: int = 400
    pool_scale: float = 3.0            # tree-count multiplier for the mined pool
    budgets: tuple = (0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10)
    ref_budget: float = 0.03
    ref_fpr: float | None = 0.02       # false-positive ceiling for the constrained run
    methods: tuple = ("ilp", "greedy", "ga", "sa", "topk_precision", "topk_value")
    seeds: tuple = (0, 1, 2, 3, 4)
    ilp_time: float = 120.0
    scale_sizes: tuple = (50, 100, 200, 400, 800, 1600)
    scale_reps: int = 3
    scale_ilp_time: float = 300.0
    long_ilp_time: float = 1800.0      # one long exact run at the reference budget
    exact_sizes: tuple = (25, 50, 100, 200, 400)
    try_cbc: bool = False
    cost_map: dict = field(default_factory=dict)   # feature prefix -> evaluation cost
    seed: int = 0


CONFIGS = {
    "ieee_cis": Config(
        "ieee_cis", loader="ieee_cis",
        # the selections at the 3% budget already sit at a 2.0% false-positive
        # rate, so the ceiling is set where it binds
        ref_fpr=0.015,
        # illustrative scenario: identity/device attributes are bought per query
        cost_map={"id_": 5.0, "Device": 5.0, "cnt_Device": 5.0, "cnt_id_": 5.0}),
    "baf": Config(
        "baf", loader="baf", budgets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10),
        ref_budget=0.03, ref_fpr=0.025,
        cost_map={"credit_risk_score": 5.0, "device_": 5.0, "phone_": 2.0, "email_": 2.0}),
    "synthetic": Config(
        "synthetic", library_size=120, pool_scale=1.0, budgets=(0.01, 0.03, 0.06),
        ref_budget=0.03, ref_fpr=0.02, seeds=(0, 1), ilp_time=30.0,
        scale_sizes=(50, 100), scale_reps=1, scale_ilp_time=30.0, long_ilp_time=30.0,
        exact_sizes=(25, 50),
        cost_map={"f00": 5.0, "f01": 5.0}),
}


class Paths:
    def __init__(self, root: Path, dataset: str):
        # raw data: data/<dataset>/ inside the repo, or next to it
        cands = [root / "data" / dataset, root.parent / "data" / dataset, root.parent / "data"]
        self.raw = next((c for c in cands if c.exists() and any(c.glob("*.csv"))), cands[0])
        self.work = root / "work" / dataset
        self.results = root / "results" / dataset
        self.work.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# stage 1: data
# --------------------------------------------------------------------------

def prepare(cfg: Config, p: Paths) -> Prepared:
    if cfg.dataset == "synthetic":
        prep = make_synthetic(seed=cfg.seed)
    else:
        prep = LOADERS[cfg.loader](p.raw, **cfg.loader_args)
    prep.save(p.work / "prepared.parquet")
    summ = prep.summary()
    summ.to_csv(p.results / "table_splits.csv", index=False)
    print(summ.to_string(index=False))
    print(f"features: {prep.X.shape[1]}")
    return prep


def load_prepared(p: Paths) -> Prepared:
    return Prepared.load(p.work / "prepared.parquet")


# --------------------------------------------------------------------------
# stage 2: rule library
# --------------------------------------------------------------------------

def build_library(cfg: Config, p: Paths, prep: Prepared | None = None) -> None:
    prep = prep or load_prepared(p)
    t0 = time.perf_counter()
    pool = R.mine_pool(prep, scale=cfg.pool_scale, seed=cfg.seed)
    print(f"pool: {len(pool)} rules mined in {time.perf_counter() - t0:.0f}s")
    R.save_rules(pool, p.work / "pool.json")
    for period in ("select", "oot"):
        m = prep.period == period
        H = R.hit_matrix(pool, prep.X[m])
        sparse.save_npz(p.work / f"hits_{period}.npz", H)
    lib = R.sample_library(pool, cfg.library_size, seed=cfg.seed)
    (p.work / "library.json").write_text(json.dumps(lib))
    describe_library(cfg, p, prep)


@dataclass
class Bundle:
    """Everything the experiments need, loaded once."""
    pool: list
    lib: list[int]                 # pool indices of the main library
    H: dict                        # period -> hit matrix over the pool
    y: dict
    amount: dict
    day: dict

    def instance(self, period: str, cols=None, rows=None) -> Instance:
        cols = self.lib if cols is None else cols
        H, y, a = self.H[period][:, cols], self.y[period], self.amount[period]
        if rows is not None:
            H, y, a = H.tocsr()[rows], y[rows], a[rows]
        return build_instance(H, y, a)


def load_bundle(p: Paths, prep: Prepared | None = None) -> Bundle:
    prep = prep or load_prepared(p)
    H, y, a, d = {}, {}, {}, {}
    for period in ("select", "oot"):
        m = prep.period == period
        H[period] = sparse.load_npz(p.work / f"hits_{period}.npz").tocsc()
        y[period], a[period], d[period] = prep.y[m], prep.amount[m], prep.day[m]
    return Bundle(R.load_rules(p.work / "pool.json"),
                  json.loads((p.work / "library.json").read_text()), H, y, a, d)


def describe_library(cfg: Config, p: Paths, prep: Prepared | None = None) -> None:
    """Appendix table, composition table and overlap statistics."""
    b = load_bundle(p, prep)
    rules = [b.pool[i] for i in b.lib]
    H = b.H["select"][:, b.lib]
    y, amt = b.y["select"], b.amount["select"]
    tab = R.library_table(rules, H, y, amt)
    tab.to_csv(p.results / "appendix_rule_library.csv", index=False)

    comp = (tab.groupby(["origin", "family"], sort=False)
            .agg(rules=("rule_id", "size"), median_conditions=("n_conditions", "median"),
                 median_hit_rate=("hit_rate", "median"),
                 median_precision=("precision", "median"),
                 median_recall=("recall", "median")).reset_index())
    comp.to_csv(p.results / "table_library_composition.csv", index=False)
    print(comp.to_string(index=False))

    Hf = H.astype(np.float64)
    inter = np.asarray((Hf.T @ Hf).todense())
    size = np.diag(inter).copy()
    union = size[:, None] + size[None, :] - inter
    J = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.save(p.work / "jaccard.npy", J.astype(np.float32))
    off = J.copy()
    np.fill_diagonal(off, 0)
    contain = np.divide(inter, size[:, None], out=np.zeros_like(inter), where=size[:, None] > 0)
    np.fill_diagonal(contain, 0)
    any_hit = np.asarray(H.sum(axis=1)).ravel() > 0
    stats = dict(
        n_rules=len(rules), pool_size=len(b.pool),
        n_transactions=int(H.shape[0]),
        union_hit_rate=float(any_hit.mean()),
        sum_of_hit_rates=float(size.sum() / H.shape[0]),
        mean_rules_per_flagged_tx=float(size.sum() / max(any_hit.sum(), 1)),
        union_fraud_recall=float(y[any_hit].sum() / max(y.sum(), 1)),
        union_fraud_value_capture=float((amt * y)[any_hit].sum() / max((amt * y).sum(), 1e-12)),
        median_max_jaccard=float(np.median(off.max(axis=1))),
        share_rules_with_jaccard_over_0_5=float((off.max(axis=1) > 0.5).mean()),
        share_rules_with_jaccard_over_0_9=float((off.max(axis=1) > 0.9).mean()),
        share_rules_95pct_contained_in_another=float((contain.max(axis=1) >= 0.95).mean()),
        n_signature_groups=int(build_instance(H, y, amt).n_groups),
    )
    (p.results / "library_overlap.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


# --------------------------------------------------------------------------
# solving helpers
# --------------------------------------------------------------------------

def run_method(method: str, inst: Instance, cons: Constraints, cfg: Config,
               seed: int = 0, ilp_time: float | None = None) -> Solution:
    if method == "ilp":
        hint = solve_greedy(inst, cons).x
        return solve_cpsat(inst, cons, time_limit=ilp_time or cfg.ilp_time, seed=seed, hint=hint)
    if method in STOCHASTIC:
        return SOLVERS[method](inst, cons, seed=seed)
    return SOLVERS[method](inst, cons)


def _row(sol: Solution, inst_sel: Instance, inst_oot: Instance | None, **extra) -> dict:
    row = dict(method=sol.method, runtime=sol.runtime, status=sol.status,
               feasible=sol.feasible, bound=sol.bound, **extra)
    row.update({f"sel_{k}": v for k, v in inst_sel.metrics(sol.x).items()})
    if inst_oot is not None:
        row.update({f"oot_{k}": v for k, v in inst_oot.metrics(sol.x).items()})
    row["rules"] = " ".join(str(i) for i in np.flatnonzero(sol.x))
    return row


def _solve_all(cfg: Config, inst_sel: Instance, inst_oot: Instance | None,
               cons: Constraints, methods, seeds, ilp_time=None, **extra) -> list[dict]:
    rows = []
    for method in methods:
        for seed in (seeds if method in STOCHASTIC else seeds[:1]):
            sol = run_method(method, inst_sel, cons, cfg, seed=seed, ilp_time=ilp_time)
            rows.append(_row(sol, inst_sel, inst_oot, seed=seed, budget=cons.budget_rate,
                             fpr_max=cons.fpr_max, **extra))
            r = rows[-1]
            print(f"  {cons.label():18s} {method:15s} seed={seed} rules={r['sel_n_rules']:4d} "
                  f"capture={r['sel_capture_value']:.4f} review={r['sel_review_rate']:.4f} "
                  f"t={sol.runtime:7.2f}s {sol.status}", flush=True)
    return rows


# --------------------------------------------------------------------------
# stage 3: experiments
# --------------------------------------------------------------------------

def exp_frontier(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Capacity-versus-capture frontier: sweep the review budget."""
    sel, oot = b.instance("select"), b.instance("oot")
    rows = []
    for B in cfg.budgets:
        cons = Constraints(B)
        rows += _solve_all(cfg, sel, oot, cons, cfg.methods, cfg.seeds)
        # hindsight optimum on the out-of-time period: what re-optimizing with
        # perfect foresight would have captured at the same review rate
        orc = run_method("ilp", oot, cons, cfg)
        m = oot.metrics(orc.x)
        rows.append(dict(method="oot_oracle", budget=B, seed=0, runtime=orc.runtime,
                         status=orc.status, feasible=orc.feasible, bound=orc.bound,
                         **{f"oot_{k}": v for k, v in m.items()}))
    full = SOLVERS["full_library"](sel, Constraints(1.0))
    rows.append(_row(full, sel, oot, seed=0, budget=np.nan, fpr_max=None))
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "frontier.csv", index=False)
    return df


def _frontier_rows(cfg: Config, p: Paths) -> pd.DataFrame | None:
    """Rows of the budget sweep at the reference budget, if that sweep has
    been run with the same methods and seeds; the unconstrained reference
    point is the same problem, so it is not solved a second time."""
    path = p.results / "frontier.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    d = d[np.isclose(d["budget"], cfg.ref_budget) & d["fpr_max"].isna()
          & d["method"].isin(cfg.methods)]
    want = {(m, s) for m in cfg.methods
            for s in (cfg.seeds if m in STOCHASTIC else cfg.seeds[:1])}
    if set(zip(d["method"], d["seed"])) != want or len(d) != len(want):
        return None
    return d


def exp_constrained(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Reference operating point with and without the false-positive ceiling."""
    sel, oot = b.instance("select"), b.instance("oot")
    parts = []
    reused = _frontier_rows(cfg, p)
    if reused is not None:
        print(f"  B={cfg.ref_budget:.4g}: reusing {len(reused)} rows from the budget sweep")
        parts.append(reused)
    else:
        parts.append(pd.DataFrame(_solve_all(cfg, sel, oot, Constraints(cfg.ref_budget),
                                             cfg.methods, cfg.seeds)))
    parts.append(pd.DataFrame(_solve_all(cfg, sel, oot, Constraints(cfg.ref_budget, cfg.ref_fpr),
                                         cfg.methods, cfg.seeds)))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(p.results / "constrained.csv", index=False)
    return df


def exp_exact(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Exact solvers on the same integer program, by library size: does each
    prove optimality within the time limit? (CBC only if cfg.try_cbc.)"""
    from .solvers import solve_cbc, solve_highs
    cons = Constraints(cfg.ref_budget)
    rows = []
    for n in cfg.exact_sizes:
        cols = R.sample_library(b.pool, min(n, len(b.pool)), seed=2000)
        inst = b.instance("select", cols)
        hint = solve_greedy(inst, cons).x
        runs = {"cpsat": lambda: solve_cpsat(inst, cons, cfg.ilp_time, hint=hint),
                "highs": lambda: solve_highs(inst, cons, cfg.ilp_time)}
        if cfg.try_cbc:
            runs["cbc"] = lambda: solve_cbc(inst, cons, cfg.ilp_time)
        for name, f in runs.items():
            s = f()
            rows.append(dict(n_library=inst.n_rules, n_groups=inst.n_groups,
                             incidences=int(inst.M.nnz), solver=name, status=s.status,
                             fraud_value=s.objective, bound=s.bound, runtime=s.runtime,
                             feasible=s.feasible))
            print("  " + " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in rows[-1].items()), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "exact_solvers.csv", index=False)
    return df


def exp_scaling(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Solution quality and run time against library size."""
    rows = []
    cons = Constraints(cfg.ref_budget)
    sizes = sorted({min(s, len(b.pool)) for s in cfg.scale_sizes} | {len(b.pool)})
    for n in sizes:
        for rep in range(1 if n == len(b.pool) else cfg.scale_reps):
            cols = R.sample_library(b.pool, n, seed=1000 + rep)
            sel, oot = b.instance("select", cols), b.instance("oot", cols)
            print(f" library size {n} rep {rep}: {sel.n_groups} signature groups")
            rows += _solve_all(cfg, sel, oot, cons, cfg.methods, cfg.seeds[:1],
                               ilp_time=cfg.scale_ilp_time, n_library=n, rep=rep,
                               n_groups=sel.n_groups)
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "scaling.csv", index=False)
    return df


def _jaccard(a: np.ndarray, c: np.ndarray) -> float:
    u = (a | c).sum()
    return float((a & c).sum() / u) if u else 1.0


def _flag_overlap(inst: Instance, x1: np.ndarray, x2: np.ndarray) -> float:
    """Jaccard overlap of the transactions two rule sets flag."""
    c1, c2 = inst.covered(x1), inst.covered(x2)
    u = inst.n_tx[c1 | c2].sum()
    return float(inst.n_tx[c1 & c2].sum() / u) if u else 1.0


def exp_stability(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Stability of the selected subset: optimize separately on the first and
    second half of the selection period and compare (a) which rules are
    chosen, (b) which out-of-time transactions the two sets flag, and (c)
    their out-of-time performance."""
    day = b.day["select"]
    cut = np.median(day)
    halves = {"h1": np.flatnonzero(day <= cut), "h2": np.flatnonzero(day > cut)}
    split = "time"
    if min(len(h) for h in halves.values()) < 0.25 * len(day):
        # the period cannot be cut in time (one time stamp for the whole
        # period, as with month-level data): use two random halves instead
        perm = np.random.default_rng(cfg.seed).permutation(len(day))
        halves = {"h1": np.sort(perm[: len(day) // 2]), "h2": np.sort(perm[len(day) // 2:])}
        split = "random"
    print(f"  halves by {split}: {len(halves['h1'])} and {len(halves['h2'])} transactions")
    insts = {k: b.instance("select", rows=r) for k, r in halves.items()}
    oot = b.instance("oot")
    rows = []
    for B in cfg.budgets:
        cons = Constraints(B)
        for method in ("ilp", "greedy", "topk_precision"):
            s = {k: run_method(method, inst, cons, cfg) for k, inst in insts.items()}
            m1, m2 = oot.metrics(s["h1"].x), oot.metrics(s["h2"].x)
            rows.append(dict(
                budget=B, method=method, split=split,
                n_rules_h1=int(s["h1"].x.sum()), n_rules_h2=int(s["h2"].x.sum()),
                rule_jaccard=_jaccard(s["h1"].x, s["h2"].x),
                oot_flag_overlap=_flag_overlap(oot, s["h1"].x, s["h2"].x),
                oot_capture_h1=m1["capture_value"], oot_capture_h2=m2["capture_value"],
                oot_review_h1=m1["review_rate"], oot_review_h2=m2["review_rate"]))
            print("  " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in rows[-1].items()), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "stability.csv", index=False)
    return df


def exp_sequencing(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """Evaluation cost of different orders of the reference optimal subset."""
    sel, oot = b.instance("select"), b.instance("oot")
    rules = [b.pool[i] for i in b.lib]
    cost = rule_costs(rules, cfg.cost_map)
    rng = np.random.default_rng(cfg.seed)
    rows = []
    front = p.results / "frontier.csv"
    front = pd.read_csv(front) if front.exists() else None
    for B in cfg.budgets:
        # the subset to order is the sweep's integer-program solution at this
        # budget; it is solved here only if the sweep has not been run
        prev = None if front is None else front[(front["method"] == "ilp")
                                                & np.isclose(front["budget"], B)
                                                & front["fpr_max"].isna()]
        if prev is not None and len(prev) == 1:
            r = prev.iloc[0]["rules"]
            chosen = [] if pd.isna(r) else [int(i) for i in str(r).split()]
        else:
            x = run_method("ilp", sel, Constraints(B), cfg).x
            chosen = [int(i) for i in np.flatnonzero(x)]
        if len(chosen) < 2:
            continue
        orders = {
            "library_order": chosen,
            "static_ratio": order_static(sel, chosen, cost),
            "adaptive_greedy": order_adaptive(sel, chosen, cost),
        }
        exact = order_exact(sel, chosen, cost)
        if exact is not None:
            orders["exact_dp"] = exact
        rand_sel = [expected_cost(sel, list(rng.permutation(chosen)), cost) for _ in range(200)]
        rand_oot = [expected_cost(oot, list(rng.permutation(chosen)), cost) for _ in range(200)]
        base = dict(budget=B, n_rules=len(chosen), cost_all_rules=float(cost[chosen].sum()))
        rows.append(dict(base, order="random_mean", sel_cost=float(np.mean(rand_sel)),
                         oot_cost=float(np.mean(rand_oot))))
        for name, o in orders.items():
            rows.append(dict(base, order=name, sel_cost=expected_cost(sel, o, cost),
                             oot_cost=expected_cost(oot, o, cost),
                             sequence=" ".join(map(str, o))))
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "sequencing.csv", index=False)
    if len(df):
        print(df.drop(columns=["sequence"], errors="ignore").to_string(index=False))
    return df


def exp_longrun(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """One long run of the exact solver at the reference budget, started from
    the best subset any method found in the budget sweep: does more time
    improve the solution or close the bound?"""
    sel, oot = b.instance("select"), b.instance("oot")
    cons = Constraints(cfg.ref_budget)
    hint, src = solve_greedy(sel, cons).x, "greedy"
    front = p.results / "frontier.csv"
    if front.exists():
        d = pd.read_csv(front)
        d = d[np.isclose(d["budget"], cfg.ref_budget) & d["fpr_max"].isna() & d["rules"].notna()]
        if len(d):
            r = d.loc[d["sel_fraud_value"].idxmax()]
            x = np.zeros(sel.n_rules, dtype=bool)
            x[[int(i) for i in str(r["rules"]).split()]] = True
            if sel.feasible(x, cons) and sel.totals(x)[0] >= sel.totals(hint)[0]:
                hint, src = x, str(r["method"])
    start = _row(Solution("start", hint, sel.totals(hint)[0], 0.0), sel, oot, seed=0,
                 budget=cons.budget_rate, fpr_max=None, start_from=src)
    sol = solve_cpsat(sel, cons, time_limit=cfg.long_ilp_time, hint=hint)
    end = _row(sol, sel, oot, seed=0, budget=cons.budget_rate, fpr_max=None, start_from=src)
    df = pd.DataFrame([start, end])
    df.to_csv(p.results / "longrun.csv", index=False)
    print(df[["method", "runtime", "status", "bound", "sel_fraud_value", "sel_capture_value",
              "oot_capture_value", "sel_n_rules", "start_from"]].to_string(index=False))
    return df


def exp_pruning(cfg: Config, p: Paths, b: Bundle) -> pd.DataFrame:
    """How many rules in each selected set are passengers? Every set from the
    budget sweep (first seed) is pruned of rules whose removal loses no
    captured value on the selection period, and both versions are evaluated."""
    from .solvers import prune
    sel, oot = b.instance("select"), b.instance("oot")
    d = pd.read_csv(p.results / "frontier.csv")
    d = d[d["budget"].notna() & d["rules"].notna() & (d["seed"] == cfg.seeds[0])]
    rows = []
    for _, r in d.iterrows():
        x = np.zeros(sel.n_rules, dtype=bool)
        x[[int(i) for i in str(r["rules"]).split()]] = True
        xp = prune(sel, x)
        ms, mo = sel.metrics(xp), oot.metrics(xp)
        rows.append(dict(
            budget=r["budget"], method=r["method"], n_rules=int(x.sum()), n_pruned=int(xp.sum()),
            sel_capture=r["sel_capture_value"], sel_capture_pruned=ms["capture_value"],
            sel_review=r["sel_review_rate"], sel_review_pruned=ms["review_rate"],
            oot_capture=r["oot_capture_value"], oot_capture_pruned=mo["capture_value"],
            oot_review=r["oot_review_rate"], oot_review_pruned=mo["review_rate"]))
    df = pd.DataFrame(rows)
    df.to_csv(p.results / "pruning.csv", index=False)
    print(df.round(4).to_string(index=False))
    return df


EXPERIMENTS = {
    "frontier": exp_frontier,
    "constrained": exp_constrained,
    "exact": exp_exact,
    "scaling": exp_scaling,
    "stability": exp_stability,
    "sequencing": exp_sequencing,
    "longrun": exp_longrun,
    "pruning": exp_pruning,
}
