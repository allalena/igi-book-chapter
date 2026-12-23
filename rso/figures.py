"""Figures, rebuilt from the CSV files written by the experiments."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABEL = {
    "ilp": "Exact (ILP)", "greedy": "Greedy", "ga": "Genetic algorithm",
    "sa": "Simulated annealing", "topk_precision": "Top-k by precision",
    "topk_value": "Top-k by value", "oot_oracle": "Hindsight optimum",
    "full_library": "Full library",
}
STYLE = {  # color, marker, linestyle: distinguishable in grayscale print
    "ilp": ("#000000", "o", "-"), "greedy": ("#0072B2", "s", "--"),
    "ga": ("#D55E00", "^", "-."), "sa": ("#009E73", "v", ":"),
    "topk_precision": ("#7F7F7F", "D", "--"), "topk_value": ("#B0B0B0", "x", ":"),
    "oot_oracle": ("#CC79A7", "*", "-"),
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"})


def _save(fig, p, name):
    out = p.results / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  wrote {name}")


def _legend(fig, ax, ncol):
    """One legend below the panels, so that it never covers the data."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=ncol,
               fontsize=8, frameon=False)


def _mean(df, cols):
    """Average the stochastic solvers over seeds."""
    return df.groupby(["method", "budget"], as_index=False)[cols].mean(numeric_only=True)


def fig_overlap(p):
    J = np.load(p.work / "jaccard.npy")
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    D = 1 - J
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform((D + D.T) / 2, checks=False), "average"))
    off = J.copy()
    np.fill_diagonal(off, 0)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    im = ax[0].imshow(J[np.ix_(order, order)], cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    ax[0].set_xlabel("Rule (clustered order)")
    ax[0].set_ylabel("Rule (clustered order)")
    ax[0].set_title("(a) Pairwise Jaccard overlap of hit sets", fontsize=9)
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)
    ax[1].hist(off.max(axis=1), bins=20, range=(0, 1), color="#555555", edgecolor="white")
    ax[1].set_xlabel("Highest Jaccard overlap with any other rule")
    ax[1].set_ylabel("Number of rules")
    ax[1].set_title("(b) Nearest-neighbor overlap per rule", fontsize=9)
    fig.tight_layout()
    _save(fig, p, "fig_library_overlap")


def fig_frontier(p):
    df = pd.read_csv(p.results / "frontier.csv")
    full = df[df.method == "full_library"].iloc[0]
    d = _mean(df[df.method != "full_library"],
              ["sel_capture_value", "oot_capture_value", "oot_review_rate"])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for k, (col, title) in enumerate([("sel_capture_value", "(a) Selection period"),
                                      ("oot_capture_value", "(b) Out-of-time period")]):
        for m in STYLE:
            g = d[d.method == m].sort_values("budget")
            if m == "oot_oracle" and k == 0 or g.empty:
                continue
            c, mk, ls = STYLE[m]
            xs = g.budget if k == 0 or m == "oot_oracle" else g.oot_review_rate
            ax[k].plot(100 * xs, 100 * g[col], color=c, marker=mk, ls=ls, ms=4, lw=1.2,
                       label=LABEL[m])
        ax[k].set_title(title, fontsize=9)
        ax[k].set_xlabel("Review budget (% of transactions)" if k == 0
                         else "Realized review rate (% of transactions)")
    ax[0].set_ylabel("Fraud value captured (%)")
    note = (f"Full library: {100 * full.sel_review_rate:.1f}% reviewed, "
            f"{100 * full.sel_capture_value:.1f}% captured")
    ax[0].text(0.98, 0.03, note, transform=ax[0].transAxes, ha="right", fontsize=8)
    fig.tight_layout()
    _legend(fig, ax[1], 4)
    _save(fig, p, "fig_frontier")


def fig_oot(p):
    df = pd.read_csv(p.results / "frontier.csv")
    d = _mean(df[df.method.isin(["ilp", "greedy", "ga", "sa", "topk_precision"])],
              ["sel_capture_value", "oot_capture_value", "oot_review_rate", "sel_n_rules"])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for m in ("ilp", "greedy", "ga", "sa", "topk_precision"):
        g = d[d.method == m].sort_values("budget")
        c, mk, ls = STYLE[m]
        kw = dict(color=c, marker=mk, ls=ls, ms=4, lw=1.2, label=LABEL[m])
        ax[0].plot(100 * g.budget, 100 * g.oot_review_rate, **kw)
        ax[1].plot(100 * g.budget, 100 * (g.oot_capture_value - g.sel_capture_value), **kw)
        ax[2].plot(100 * g.budget, g.sel_n_rules, **kw)
    lim = 100 * d.budget.max()
    ax[0].plot([0, lim], [0, lim], color="#999999", lw=0.8)
    ax[0].set_title("(a) Out-of-time review rate (%)", fontsize=9)
    ax[1].axhline(0, color="#999999", lw=0.8)
    ax[1].set_title("(b) Capture change, OOT minus\nselection (pct. points)", fontsize=9)
    ax[2].set_title("(c) Rules selected", fontsize=9)
    for a in ax:
        a.set_xlabel("Review budget (%)")
    fig.tight_layout()
    _legend(fig, ax[0], 5)
    _save(fig, p, "fig_out_of_time")


def fig_scaling(p):
    df = pd.read_csv(p.results / "scaling.csv")
    # gap to the best solution any method found; where the exact solver proved
    # optimality (status OPTIMAL in the CSV) this is the true optimality gap
    best = df.groupby(["n_library", "rep"])["sel_fraud_value"].transform("max")
    df["gap"] = 1 - df.sel_fraud_value / best
    d = df.groupby(["method", "n_library"], as_index=False)[["gap", "runtime"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for m in ("ilp", "greedy", "ga", "sa", "topk_precision"):
        g = d[d.method == m].sort_values("n_library")
        c, mk, ls = STYLE[m]
        kw = dict(color=c, marker=mk, ls=ls, ms=4, lw=1.2, label=LABEL[m])
        ax[0].plot(g.n_library, 100 * g.gap, **kw)
        ax[1].plot(g.n_library, np.maximum(g.runtime, 1e-3), **kw)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("Rules in candidate library")
    ax[0].set_ylabel("Gap to best solution found (%)")
    ax[0].set_title("(a) Solution quality", fontsize=9)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Run time (seconds)")
    ax[1].set_title("(b) Run time", fontsize=9)
    fig.tight_layout()
    _legend(fig, ax[0], 5)
    _save(fig, p, "fig_scaling")


def fig_stability(p):
    df = pd.read_csv(p.results / "stability.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for m in ("ilp", "greedy", "topk_precision"):
        g = df[df.method == m].sort_values("budget")
        c, mk, ls = STYLE[m]
        kw = dict(color=c, marker=mk, ls=ls, ms=4, lw=1.2, label=LABEL[m])
        ax[0].plot(100 * g.budget, g.rule_jaccard, **kw)
        ax[1].plot(100 * g.budget, g.oot_flag_overlap, **kw)
    ax[0].set_title("(a) Same rules chosen?", fontsize=9)
    ax[1].set_title("(b) Same out-of-time transactions flagged?", fontsize=9)
    ax[0].set_ylabel("Jaccard similarity, half 1 vs half 2")
    for a in ax:
        a.set_xlabel("Review budget (%)")
        a.set_ylim(0, 1.02)
    fig.tight_layout()
    _legend(fig, ax[1], 3)
    _save(fig, p, "fig_stability")


def fig_sequencing(p):
    df = pd.read_csv(p.results / "sequencing.csv")
    if df.empty:
        return
    names = {"random_mean": "Random order (mean)", "library_order": "Library order",
             "static_ratio": "Hit rate / cost", "adaptive_greedy": "Adaptive greedy",
             "exact_dp": "Exact (DP)"}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    marks = ["o", "s", "^", "v", "*"]
    for k, (key, lab) in enumerate(names.items()):
        g = df[df.order == key].sort_values("budget")
        if g.empty:
            continue
        ax.plot(100 * g.budget, 100 * (1 - g.oot_cost / g.cost_all_rules), marker=marks[k],
                ms=4, lw=1.1, label=lab, color=str(0.15 * k))
    ax.set_xlabel("Review budget (%)")
    ax.set_ylabel("Evaluation cost saved vs.\nevaluating every rule (%)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, p, "fig_sequencing")


def make_all(p):
    for f in (fig_overlap, fig_frontier, fig_oot, fig_scaling, fig_stability, fig_sequencing):
        try:
            f(p)
        except FileNotFoundError as e:
            print(f"  skipped {f.__name__}: missing {e.filename}")
