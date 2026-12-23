"""Dataset loaders.

Every loader returns a ``Prepared`` object: an all-numeric float32 feature
frame plus label, monetary value, day index and a time-period label
(``legacy`` < ``train`` < ``select`` < ``oot``). Anything that is fitted
(category levels, count encodings, feature screening) is fitted on the
``legacy`` and ``train`` periods only, so nothing leaks backwards from the
selection or out-of-time periods.

Missing values are encoded with the sentinel ``MISSING`` so that a rule can
target missingness explicitly, as production rules do.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MISSING = -999.0
PERIODS = ("legacy", "train", "select", "oot")
_RESERVED = ("__y", "__amount", "__day", "__period")


@dataclass
class Prepared:
    X: pd.DataFrame          # float32, no NaN (MISSING sentinel)
    y: np.ndarray            # int8, 1 = fraud
    amount: np.ndarray       # float64, monetary value at risk
    day: np.ndarray          # int32, days since start
    period: np.ndarray       # str, one of PERIODS
    name: str = ""

    def mask(self, *periods: str) -> np.ndarray:
        return np.isin(self.period, periods)

    def save(self, path: str | Path) -> None:
        df = self.X.copy()
        df["__y"] = self.y
        df["__amount"] = self.amount
        df["__day"] = self.day
        df["__period"] = self.period
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)

    @classmethod
    def load(cls, path: str | Path, name: str = "") -> "Prepared":
        df = pd.read_parquet(path)
        X = df.drop(columns=list(_RESERVED)).astype(np.float32)
        return cls(
            X=X,
            y=df["__y"].to_numpy(np.int8),
            amount=df["__amount"].to_numpy(np.float64),
            day=df["__day"].to_numpy(np.int32),
            period=df["__period"].to_numpy(str),
            name=name or Path(path).stem,
        )

    def summary(self) -> pd.DataFrame:
        rows = []
        for p in PERIODS:
            m = self.period == p
            if not m.any():
                continue
            rows.append(
                dict(
                    period=p,
                    first_day=int(self.day[m].min()),
                    last_day=int(self.day[m].max()),
                    transactions=int(m.sum()),
                    frauds=int(self.y[m].sum()),
                    fraud_rate=float(self.y[m].mean()),
                    fraud_value=float((self.amount[m] * self.y[m]).sum()),
                )
            )
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def assign_periods(day: np.ndarray, cuts: tuple[float, float, float]) -> np.ndarray:
    """Label rows by time. ``cuts`` are fractions of the day span at which
    legacy->train, train->select and select->oot boundaries fall."""
    lo, hi = day.min(), day.max()
    b = [lo + c * (hi - lo + 1) for c in cuts]
    out = np.full(len(day), "oot", dtype=object)
    out[day < b[2]] = "select"
    out[day < b[1]] = "train"
    out[day < b[0]] = "legacy"
    return out.astype(str)


def information_value(x: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Information value of one numeric feature (quantile bins + missing bin)."""
    miss = x == MISSING
    codes = np.full(len(x), -1, dtype=np.int64)
    if (~miss).any():
        qs = np.unique(np.quantile(x[~miss], np.linspace(0, 1, bins + 1)[1:-1]))
        codes[~miss] = np.searchsorted(qs, x[~miss], side="right")
    codes += 1
    n_bins = codes.max() + 1
    bad = np.bincount(codes, weights=y, minlength=n_bins)
    tot = np.bincount(codes, minlength=n_bins)
    good = tot - bad
    pb = (bad + 0.5) / (bad.sum() + 0.5 * n_bins)
    pg = (good + 0.5) / (good.sum() + 0.5 * n_bins)
    return float(((pb - pg) * np.log(pb / pg)).sum())


def _encode(
    raw: pd.DataFrame,
    fit: np.ndarray,
    count_cols: tuple[str, ...] = (),
    max_levels: int = 8,
    min_share: float = 0.01,
) -> pd.DataFrame:
    """Turn a raw frame into an all-numeric float32 frame.

    * numeric columns: kept, NaN -> MISSING
    * ``count_cols`` (high-cardinality identifiers): replaced by the number of
      times the value was seen in the fit rows
    * other non-numeric columns: one indicator per frequent level
    """
    out: dict[str, np.ndarray] = {}
    for col in raw.columns:
        s = raw[col]
        if col in count_cols:
            counts = s[fit].value_counts()
            out[f"cnt_{col}"] = s.map(counts).fillna(0).to_numpy(np.float32)
        elif pd.api.types.is_bool_dtype(s):
            out[col] = s.to_numpy(np.float32)
        elif pd.api.types.is_numeric_dtype(s):
            out[col] = s.fillna(MISSING).to_numpy(np.float32)
        else:
            s = s.astype("string")
            share = s[fit].value_counts(normalize=True)
            levels = [lv for lv in share.index[:max_levels] if share[lv] >= min_share]
            for lv in levels:
                safe = str(lv).replace(" ", "_").replace("=", "_")
                out[f"{col}={safe}"] = (s == lv).fillna(False).to_numpy(np.float32)
            out[f"{col}=NA"] = s.isna().to_numpy(np.float32)
    return pd.DataFrame(out)


def _screen(
    X: pd.DataFrame, y: np.ndarray, train: np.ndarray, max_features: int
) -> pd.DataFrame:
    """Drop constant columns, then keep the ``max_features`` columns with the
    highest information value on the training period."""
    Xt = X[train]
    keep = [c for c in X.columns if Xt[c].min() != Xt[c].max()]
    if max_features and len(keep) > max_features:
        iv = {c: information_value(Xt[c].to_numpy(), y[train]) for c in keep}
        keep = sorted(keep, key=lambda c: -iv[c])[:max_features]
    return X[keep]


# --------------------------------------------------------------------------
# IEEE-CIS Fraud Detection (Kaggle, Vesta Corporation)
# --------------------------------------------------------------------------

def load_ieee_cis(
    data_dir: str | Path,
    cuts: tuple[float, float, float] = (0.17, 0.55, 0.78),
    max_features: int = 150,
    nrows: int | None = None,
) -> Prepared:
    """Expects ``train_transaction.csv`` (and optionally
    ``train_identity.csv``) from the Kaggle competition in ``data_dir``.
    Only the labeled competition training file is used."""
    data_dir = Path(data_dir)
    tx = pd.read_csv(data_dir / "train_transaction.csv", nrows=nrows)
    ident = data_dir / "train_identity.csv"
    if ident.exists():
        tx = tx.merge(pd.read_csv(ident), on="TransactionID", how="left")
    tx = tx.sort_values("TransactionDT").reset_index(drop=True)

    y = tx["isFraud"].to_numpy(np.int8)
    amount = tx["TransactionAmt"].to_numpy(np.float64)
    day = (tx["TransactionDT"] // 86400).to_numpy(np.int64)
    day = (day - day.min()).astype(np.int32)
    period = assign_periods(day, cuts)
    fit = np.isin(period, ("legacy", "train"))

    raw = tx.drop(columns=["TransactionID", "isFraud"])
    raw["hour"] = (tx["TransactionDT"] // 3600) % 24
    raw["amt_cents"] = np.round((tx["TransactionAmt"] % 1) * 100)
    raw = raw.drop(columns=["TransactionDT"])
    X = _encode(
        raw, fit,
        count_cols=("card1", "card2", "card3", "card5", "addr1", "addr2",
                    "P_emaildomain", "R_emaildomain", "DeviceInfo",
                    "id_30", "id_31", "id_33"),
    )
    X = _screen(X, y, period == "train", max_features)
    return Prepared(X, y, amount, day, period, name="ieee_cis")


# --------------------------------------------------------------------------
# Bank Account Fraud suite (Jesus et al., NeurIPS 2022)
# --------------------------------------------------------------------------

_BAF_MISSING_NEG = (
    "prev_address_months_count", "current_address_months_count",
    "bank_months_count", "session_length_in_minutes",
    "device_distinct_emails_8w",
)


def load_baf(
    data_dir: str | Path,
    variant: str = "Base",
    month_periods: dict[str, tuple[int, ...]] | None = None,
    max_features: int = 0,
    nrows: int | None = None,
) -> Prepared:
    """Expects ``<variant>.csv`` (e.g. ``Base.csv``) in ``data_dir``.
    The value at risk is the proposed credit limit of the application."""
    month_periods = month_periods or {
        "legacy": (0, 1), "train": (2, 3, 4), "select": (5,), "oot": (6, 7)}
    df = pd.read_csv(Path(data_dir) / f"{variant}.csv", nrows=nrows)
    df = df.sort_values("month", kind="stable").reset_index(drop=True)
    y = df["fraud_bool"].to_numpy(np.int8)
    amount = df["proposed_credit_limit"].to_numpy(np.float64)
    month = df["month"].to_numpy(np.int32)
    period = np.full(len(df), "", dtype=object)
    for p, months in month_periods.items():
        period[np.isin(month, months)] = p
    period = period.astype(str)
    fit = np.isin(period, ("legacy", "train"))

    raw = df.drop(columns=["fraud_bool", "month"])
    for c in _BAF_MISSING_NEG:
        if c in raw:
            raw[c] = raw[c].where(raw[c] >= 0)
    X = _encode(raw, fit)
    X = _screen(X, y, period == "train", max_features)
    return Prepared(X, y, amount, month * 30, period, name=f"baf_{variant.lower()}")


# --------------------------------------------------------------------------
# Synthetic data (pipeline tests only; never used for reported results)
# --------------------------------------------------------------------------

def make_synthetic(
    n: int = 60_000,
    n_features: int = 24,
    fraud_rate: float = 0.03,
    cuts: tuple[float, float, float] = (0.17, 0.55, 0.78),
    seed: int = 0,
) -> Prepared:
    """A small drifting fraud dataset with correlated features, used to
    exercise the pipeline end to end without the real data."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 1, n))
    Z = rng.normal(size=(n, n_features))
    # correlated copies create redundant rules
    for j in range(6, 12):
        Z[:, j] = 0.85 * Z[:, j - 6] + 0.53 * rng.normal(size=n)
    w = np.zeros(n_features)
    w[:6] = [1.4, -1.1, 0.9, 0.8, -0.7, 0.6]
    drift = 1.0 - 0.6 * t                       # first pattern fades over time
    logit = (w[0] * drift * Z[:, 0] + Z[:, 1:] @ w[1:]
             + 1.2 * t * (Z[:, 12] > 1.0) * (Z[:, 13] > 0.5)   # emerging pattern
             + 1.5 * (Z[:, 2] > 1.0) * (Z[:, 3] > 1.0))
    logit += np.log(fraud_rate / (1 - fraud_rate)) - 1.6
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    amount = np.round(np.exp(rng.normal(3.8, 1.0, n) + 0.3 * y), 2)
    X = pd.DataFrame(Z.astype(np.float32), columns=[f"f{j:02d}" for j in range(n_features)])
    X["amount"] = amount.astype(np.float32)
    miss = rng.uniform(size=n) < 0.15
    X.loc[miss, "f05"] = MISSING
    day = np.floor(t * 180).astype(np.int32)
    return Prepared(X.astype(np.float32), y, amount, day, assign_periods(day, cuts),
                    name="synthetic")


LOADERS = {"ieee_cis": load_ieee_cis, "baf": load_baf}
