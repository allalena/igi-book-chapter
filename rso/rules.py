"""Rule representation and candidate-library construction.

A rule is a conjunction of threshold conditions ``feature <= v`` or
``feature > v``. The candidate library is built the way production
libraries form:

  (a) machine-mined rules: shallow decision-tree paths, RuleFit-style rule
      generation from boosted trees (Friedman & Popescu, 2008) and a
      SkopeRules-style bagged-tree miner with out-of-bag filtering;
  (b) analyst-style univariate and bivariate threshold rules on
      high-information-value features;
  (c) "legacy" rules: the same miners run on an earlier time slice and
      carried forward unchanged.

Nothing is tuned for quality beyond a weak admission filter (minimum support
and minimum lift on the period the rule was mined on), because the point is a
realistic, redundant library, not a good one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from .data import MISSING, Prepared, information_value

Cond = tuple[str, str, float]  # (feature, "<=" | ">", threshold)


@dataclass(frozen=True)
class Rule:
    conds: tuple[Cond, ...]
    family: str = ""    # tree | rulefit | skope | uni | bi
    origin: str = ""    # train | legacy

    @staticmethod
    def make(conds, family: str = "", origin: str = "") -> "Rule":
        """Canonical form: one bound per (feature, operator), sorted."""
        best: dict[tuple[str, str], float] = {}
        for f, op, v in conds:
            v = float(v)
            k = (f, op)
            if k not in best:
                best[k] = v
            else:
                best[k] = min(best[k], v) if op == "<=" else max(best[k], v)
        return Rule(tuple(sorted((f, op, v) for (f, op), v in best.items())), family, origin)

    @property
    def key(self) -> tuple[Cond, ...]:
        return self.conds

    @property
    def features(self) -> tuple[str, ...]:
        return tuple(sorted({f for f, _, _ in self.conds}))

    def text(self) -> str:
        return " AND ".join(f"{f} {op} {v:.6g}" for f, op, v in self.conds)

    def apply(self, cols: dict[str, np.ndarray]) -> np.ndarray:
        out = None
        for f, op, v in self.conds:
            m = cols[f] <= v if op == "<=" else cols[f] > v
            out = m if out is None else out & m
        return out

    def to_dict(self) -> dict:
        return dict(conds=[list(c) for c in self.conds], family=self.family, origin=self.origin)

    @staticmethod
    def from_dict(d: dict) -> "Rule":
        return Rule(tuple((f, op, float(v)) for f, op, v in d["conds"]), d["family"], d["origin"])


def columns(X: pd.DataFrame) -> dict[str, np.ndarray]:
    return {c: X[c].to_numpy() for c in X.columns}


def hit_matrix(rules: list[Rule], X: pd.DataFrame) -> sparse.csc_matrix:
    """Boolean (transactions x rules) hit matrix."""
    cols = columns(X)
    indptr, indices = [0], []
    for r in rules:
        idx = np.flatnonzero(r.apply(cols))
        indices.append(idx)
        indptr.append(indptr[-1] + len(idx))
    indices = np.concatenate(indices) if indices else np.zeros(0, dtype=np.int64)
    data = np.ones(len(indices), dtype=np.uint8)
    return sparse.csc_matrix((data, indices, indptr), shape=(len(X), len(rules)))


# --------------------------------------------------------------------------
# tree-based miners
# --------------------------------------------------------------------------

def _tree_rules(tree, feature_names, leaves_only: bool) -> list[tuple[Cond, ...]]:
    """Condition lists for every node (or every leaf) of a fitted sklearn tree."""
    t = tree.tree_
    out: list[tuple[Cond, ...]] = []

    def walk(node: int, conds: tuple[Cond, ...]) -> None:
        is_leaf = t.children_left[node] == -1
        if conds and (is_leaf or not leaves_only):
            out.append(conds)
        if is_leaf:
            return
        f, v = feature_names[t.feature[node]], float(t.threshold[node])
        walk(t.children_left[node], conds + ((f, "<=", v),))
        walk(t.children_right[node], conds + ((f, ">", v),))

    walk(0, ())
    return out


def _subsample(y: np.ndarray, n_max: int, rng: np.random.Generator) -> np.ndarray:
    n = len(y)
    return np.arange(n) if n <= n_max else np.sort(rng.choice(n, n_max, replace=False))


def mine_tree_paths(X, y, n_trees=40, depths=(2, 3, 4), max_features=0.3,
                    max_rows=100_000, seed=0) -> list[tuple[Cond, ...]]:
    """Root-to-leaf paths of shallow trees grown on row and feature subsamples."""
    rng = np.random.default_rng(seed)
    names, Xv, out = list(X.columns), X.to_numpy(), []
    for k in range(n_trees):
        idx = _subsample(y, max_rows, rng)
        tree = DecisionTreeClassifier(
            max_depth=depths[k % len(depths)], max_features=max_features,
            min_samples_leaf=25, class_weight="balanced",
            random_state=int(rng.integers(1 << 31)))
        tree.fit(Xv[idx], y[idx])
        out += _tree_rules(tree, names, leaves_only=True)
    return out


def mine_rulefit(X, y, n_trees=60, max_rows=100_000, seed=0) -> list[tuple[Cond, ...]]:
    """RuleFit rule generation: every node of every tree in a boosted
    ensemble becomes a rule. (RuleFit's subsequent lasso stage is not used:
    here the selection is done by the optimizer.)"""
    rng = np.random.default_rng(seed)
    idx = _subsample(y, max_rows, rng)
    names, out = list(X.columns), []
    gb = GradientBoostingClassifier(
        n_estimators=n_trees, max_depth=3, learning_rate=0.1, subsample=0.5,
        max_features=0.3, min_samples_leaf=25, random_state=seed)
    gb.fit(X.to_numpy()[idx], y[idx])
    for est in gb.estimators_.ravel():
        out += _tree_rules(est, names, leaves_only=False)
    return out


def mine_skope(X, y, n_trees=40, max_depth=3, sample_frac=0.5, precision_min=0.0,
               recall_min=0.005, max_rows=100_000, seed=0) -> list[tuple[Cond, ...]]:
    """SkopeRules procedure: bagged shallow trees, every node is a candidate
    rule, and a rule is kept if its out-of-bag precision and recall clear the
    thresholds. ``precision_min`` <= 0 means "twice the base rate"."""
    rng = np.random.default_rng(seed)
    base = _subsample(y, max_rows, rng)
    names = list(X.columns)
    Xb, yb = X.iloc[base], y[base]
    cols, Xv = columns(Xb), Xb.to_numpy()
    p_min = precision_min if precision_min > 0 else 2 * yb.mean()
    out = []
    for _ in range(n_trees):
        inbag = rng.uniform(size=len(yb)) < sample_frac
        tree = DecisionTreeClassifier(
            max_depth=max_depth, max_features=0.5, min_samples_leaf=25,
            class_weight="balanced", random_state=int(rng.integers(1 << 31)))
        tree.fit(Xv[inbag], yb[inbag])
        oob = ~inbag
        n_pos = max(int(yb[oob].sum()), 1)
        for conds in _tree_rules(tree, names, leaves_only=False):
            hit = Rule.make(conds).apply(cols) & oob
            n_hit = int(hit.sum())
            if n_hit == 0:
                continue
            tp = int(yb[hit].sum())
            if tp / n_hit >= p_min and tp / n_pos >= recall_min:
                out.append(conds)
    return out


# --------------------------------------------------------------------------
# analyst-style threshold rules
# --------------------------------------------------------------------------

def mine_univariate(X, y, top_k=40,
                    hi_q=(0.5, 0.75, 0.9, 0.95, 0.99),
                    lo_q=(0.01, 0.05, 0.1, 0.25, 0.5)) -> list[tuple[Cond, ...]]:
    """Quantile threshold rules on the ``top_k`` features by information value."""
    iv = {c: information_value(X[c].to_numpy(), y) for c in X.columns}
    out: list[tuple[Cond, ...]] = []
    for c in sorted(iv, key=lambda c: -iv[c])[:top_k]:
        x = X[c].to_numpy()
        present = x != MISSING
        if (~present).any():
            out.append(((c, "<=", MISSING + 1),))            # "value is missing"
        vals = x[present]
        if vals.size == 0:
            continue
        if np.unique(vals[:10_000]).size <= 2 and np.unique(vals).size <= 2:
            out.append(((c, ">", float(vals.min())),))        # indicator is set
            continue
        for q in hi_q:
            out.append(((c, ">", float(np.quantile(vals, q))),))
        for q in lo_q:
            out.append(((c, "<=", float(np.quantile(vals, q))), (c, ">", MISSING + 1)))
    return out


def mine_bivariate(uni: list[tuple[Cond, ...]], X, y, top_m=30) -> list[tuple[Cond, ...]]:
    """Pairwise conjunctions of the ``top_m`` univariate rules (ranked by
    fraud hits x lift) that involve different features."""
    cols, base = columns(X), y.mean()
    scored = []
    for conds in uni:
        hit = Rule.make(conds).apply(cols)
        n = int(hit.sum())
        if n:
            tp = int(y[hit].sum())
            scored.append((tp * (tp / n) / base, conds))
    scored.sort(key=lambda s: -s[0])
    top = [c for _, c in scored[:top_m]]
    return [a + b for a, b in combinations(top, 2) if a[0][0] != b[0][0]]


# --------------------------------------------------------------------------
# library assembly
# --------------------------------------------------------------------------

def _admit(cands, family, origin, X, y, min_support, min_fraud, min_lift) -> list[Rule]:
    """Weak admission filter, evaluated on the period the rule was mined on."""
    cols, base = columns(X), y.mean()
    seen, out = set(), []
    for conds in cands:
        r = Rule.make(conds, family, origin)
        if r.key in seen:
            continue
        seen.add(r.key)
        hit = r.apply(cols)
        n = int(hit.sum())
        if n < min_support:
            continue
        tp = int(y[hit].sum())
        if tp >= min_fraud and tp / n >= min_lift * base:
            out.append(r)
    return out


def mine_pool(prep: Prepared, scale: float = 1.0, min_support: int = 50,
              min_fraud: int = 5, min_lift: float = 2.0, seed: int = 0,
              verbose: bool = True) -> list[Rule]:
    """Mine the full candidate pool: all families, on the training period and
    (as legacy rules) on the earlier legacy period. ``scale`` multiplies the
    number of trees, to grow the pool for the scaling experiments."""
    pool: list[Rule] = []
    seen: set = set()
    for origin, s in (("train", seed), ("legacy", seed + 1000)):
        m = prep.period == origin
        X, y = prep.X[m].reset_index(drop=True), prep.y[m]
        uni = mine_univariate(X, y)
        cands = {
            "tree": mine_tree_paths(X, y, n_trees=int(40 * scale), seed=s),
            "rulefit": mine_rulefit(X, y, n_trees=int(60 * scale), seed=s + 1),
            "skope": mine_skope(X, y, n_trees=int(40 * scale), seed=s + 2),
            "uni": uni,
            "bi": mine_bivariate(uni, X, y),
        }
        for family, c in cands.items():
            rules = [r for r in _admit(c, family, origin, X, y, min_support, min_fraud, min_lift)
                     if r.key not in seen]
            seen.update(r.key for r in rules)
            pool += rules
            if verbose:
                print(f"  {origin:6s} {family:8s} candidates={len(c):5d} admitted={len(rules):5d}")
    return pool


def sample_library(pool: list[Rule], n: int, seed: int = 0) -> list[int]:
    """Indices of a stratified random sample of ``n`` rules from the pool,
    proportional to (family, origin) cell sizes. Sampling is random, not by
    quality: a production library is not curated by standalone performance."""
    if n >= len(pool):
        return list(range(len(pool)))
    rng = np.random.default_rng(seed)
    cells: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(pool):
        cells.setdefault((r.family, r.origin), []).append(i)
    quota = {k: n * len(v) / len(pool) for k, v in cells.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: take[k] - quota[k])[: n - sum(take.values())]:
        take[k] += 1
    chosen: list[int] = []
    for k, v in cells.items():
        chosen += list(rng.choice(v, take[k], replace=False))
    return sorted(int(i) for i in chosen)


def save_rules(rules: list[Rule], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([r.to_dict() for r in rules], indent=1))


def load_rules(path: str | Path) -> list[Rule]:
    return [Rule.from_dict(d) for d in json.loads(Path(path).read_text())]


def library_table(rules: list[Rule], H: sparse.csc_matrix, y: np.ndarray,
                  amount: np.ndarray) -> pd.DataFrame:
    """Per-rule standalone statistics on one period (appendix table)."""
    n_hit = np.asarray(H.sum(axis=0)).ravel()
    tp = np.asarray(H.T @ y.astype(np.float64)).ravel()
    val = np.asarray(H.T @ (amount * y)).ravel()
    return pd.DataFrame(dict(
        rule_id=[f"R{i:04d}" for i in range(len(rules))],
        family=[r.family for r in rules],
        origin=[r.origin for r in rules],
        n_conditions=[len(r.conds) for r in rules],
        definition=[r.text() for r in rules],
        hits=n_hit.astype(int),
        hit_rate=n_hit / H.shape[0],
        fraud_hits=tp.astype(int),
        precision=np.divide(tp, n_hit, out=np.zeros_like(tp), where=n_hit > 0),
        recall=tp / max(y.sum(), 1),
        fraud_value=val,
    ))
