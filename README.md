# Rule-set optimization for fraud and credit decisioning

Code for the chapter *Rule-Set Optimization for Fraud and Credit Decisioning:
Selecting and Sequencing Decision Rules Under Review-Capacity Constraints*.

Given a candidate library of decision rules and labeled transactions, select
the subset of rules that captures the most fraud value subject to a
manual-review capacity budget and a false-positive ceiling, then order the
selected rules to minimize expected evaluation cost.

## Setup

    python -m venv .venv
    .venv/Scripts/python -m pip install -r requirements.txt     # Windows
    .venv/bin/python -m pip install -r requirements.txt         # Linux/macOS

## Data

The datasets are public but are not redistributed here.

| Dataset | Files | Put them in |
|---|---|---|
| IEEE-CIS Fraud Detection (Kaggle) | `train_transaction.csv`, `train_identity.csv` | `data/ieee_cis/` |
| Bank Account Fraud, NeurIPS 2022 (Kaggle) | `Base.csv` | `data/baf/` |

## Run

    python run.py ieee_cis            # every stage
    python run.py baf
    python run.py synthetic           # small generated data, pipeline check only
    python run.py ieee_cis frontier figures     # selected stages
    python -m pytest tests            # solvers checked against brute force

Stages: `prepare` (time splits, encoding), `library` (mine the candidate rule
pool, sample the library, hit matrices, overlap statistics), `frontier`
(capacity-versus-capture sweep, selection and out-of-time), `constrained`
(reference point with the false-positive ceiling), `exact` (exact-solver
comparison), `scaling` (quality and run time by library size), `stability`
(subset stability across two halves of the selection period), `sequencing`,
`longrun` (one 30-minute exact run at the reference budget), `pruning` (selected
sets with rules that add no captured value removed), `figures`. `constrained`,
`sequencing`, `longrun` and `pruning` reuse the solutions in `frontier.csv`, so run
`frontier` first.

Results are written as CSV/JSON to `results/<dataset>/`, figures to
`results/<dataset>/figures/`.

## Layout

| File | Contents |
|---|---|
| `rso/data.py` | loaders, time splits, encoding |
| `rso/rules.py` | rule representation, rule miners, library assembly |
| `rso/instance.py` | problem instance (signature-group reduction), metrics |
| `rso/solvers.py` | integer program (CP-SAT, HiGHS, CBC), greedy, genetic algorithm, simulated annealing, baselines |
| `rso/sequencing.py` | rule ordering: static, adaptive greedy, exact dynamic program |
| `rso/experiments.py` | experiment definitions and configuration |
| `rso/figures.py` | figures |

## License

MIT.
