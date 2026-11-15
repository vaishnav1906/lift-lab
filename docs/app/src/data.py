"""Sample experiment and CSV handling.

Upload format (one row per visitor):
    variant, converted, revenue        (revenue optional; 0 for visitors who didn't buy)
Aliases like group/arm, conversion/purchased and value/amount are accepted.
A variant named like a control ('A', 'A: ...', 'control', 'baseline') is the default control; otherwise the first
variant in file order. The user can always pick another in the app.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from stats_engine import Variant, summarize

ALIASES = {
    "variant": ["variant", "group", "arm", "bucket", "version", "test_group"],
    "converted": ["converted", "conversion", "purchased", "converted_flag", "success", "clicked"],
    "revenue": ["revenue", "value", "amount", "order_value", "sales"],
}
TRUE_WORDS = {"1", "true", "yes", "y", "t"}
FALSE_WORDS = {"0", "false", "no", "n", "f", ""}

SAMPLE_STORY = ("Checkout button test: the control 'Buy now' button vs a bold 'Get yours →' button, "
                "and a third version with a free-shipping note. 14 days, about 45,000 visitors.")


def make_sample(seed: int = 42) -> pd.DataFrame:
    """Synthetic visitor-level data. B lifts conversion but lowers order value a little; C does nothing."""
    rng = np.random.default_rng(seed)
    plan = [("A: Buy now", 15_000, 0.041, 52.0), ("B: Get yours", 15_000, 0.048, 49.5),
            ("C: Free shipping", 15_000, 0.0418, 51.0)]
    frames = []
    for name, n, rate, aov in plan:
        n = n + int(rng.integers(-120, 120))
        conv = rng.random(n) < rate
        sigma = 0.55
        rev = np.where(conv, rng.lognormal(np.log(aov) - sigma ** 2 / 2, sigma, n), 0.0)
        frames.append(pd.DataFrame({"variant": name, "converted": conv.astype(int), "revenue": rev.round(2)}))
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def _find(cols: list[str], key: str) -> str | None:
    lower = {c.strip().lower(): c for c in cols}
    for alias in ALIASES[key]:
        if alias in lower:
            return lower[alias]
    return None


def _to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        vals = set(series.dropna().unique().tolist())
        if not vals <= {0, 1}:
            raise ValueError("The 'converted' column should only contain 0/1 (or yes/no, true/false).")
        if series.isna().any():
            raise ValueError(f"{int(series.isna().sum()):,} rows have a blank 'converted' value. Fill them with 0 or 1.")
        return series.astype(int)
    if series.isna().any():
        raise ValueError(f"{int(series.isna().sum()):,} rows have a blank 'converted' value. Fill them with 0 or 1.")
    s = series.astype(str).str.strip().str.lower()
    bad = sorted(set(s) - TRUE_WORDS - FALSE_WORDS)
    if bad:
        raise ValueError(f"Couldn't read these values in 'converted': {', '.join(bad[:5])}. Use 0/1 or yes/no.")
    return s.isin(TRUE_WORDS).astype(int)


def clean_upload(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and types. Raises ValueError with a friendly message."""
    if raw.empty:
        raise ValueError("The file is empty.")
    vcol, ccol, rcol = (_find(list(raw.columns), k) for k in ("variant", "converted", "revenue"))
    if not vcol or not ccol:
        raise ValueError("Need a 'variant' column and a 'converted' column (0/1). "
                         f"Found: {', '.join(map(str, raw.columns[:8]))}.")
    raw = raw[raw[vcol].notna()]          # blank variant cells are dropped (pandas 3 keeps them as real NaN)
    out = pd.DataFrame({"variant": raw[vcol].astype(str).str.strip(), "converted": _to_bool(raw[ccol])})
    out = out[out["variant"].ne("") & out["variant"].str.lower().ne("nan")]
    if out.empty:
        raise ValueError("No rows have a variant name.")
    if rcol:
        rev = pd.to_numeric(raw.loc[out.index, rcol], errors="coerce")
        if rev.isna().mean() > 0.5:
            raise ValueError("Most of the revenue column isn't numbers. Remove it or fix the values.")
        if (rev < 0).any():
            raise ValueError("Revenue can't be negative (refunds should be handled before the test analysis).")
        missing = int(rev.isna().sum())
        out["revenue"] = rev.fillna(0.0)
        if missing:
            out.attrs.setdefault("notes", []).append(
                f"{missing:,} revenue values were blank or not numbers and were counted as $0.")
    n_var = out["variant"].nunique()
    if n_var < 2:
        raise ValueError("The file only has one variant. Need a control and at least one challenger.")
    if n_var > 3:
        raise ValueError(f"The file has {n_var} variants; Lift Lab compares up to 3.")
    return out


CONTROL_PATTERN = re.compile(r"^(a|control|baseline|original|default)([\s:_\-).]|$)", re.IGNORECASE)


def looks_like_control(name: str) -> bool:
    """'A', 'A: Buy now', 'control_v1', 'Baseline' -> True; 'Aggressive_CTA', 'Alt' -> False."""
    return bool(CONTROL_PATTERN.match(name.strip()))


def to_variants(df: pd.DataFrame) -> list[Variant]:
    """Aggregate to one row per variant. A variant named like a control ('control', 'A', 'A: ...', 'A - ...',
    'baseline', 'original') goes first; otherwise file order is kept (the first variant is the default control)."""
    order = list(dict.fromkeys(df["variant"]))
    order = sorted(order, key=lambda v: (not looks_like_control(v), order.index(v)))
    g = df.groupby("variant")["converted"].agg(["size", "sum"])
    return [Variant(v, int(g.loc[v, "size"]), int(g.loc[v, "sum"])) for v in order]


def revenue_groups(df: pd.DataFrame, names: list[str], per: str = "visitor"):
    """Revenue per visitor (everyone, zeros included) or average order value (buyers only)."""
    groups = []
    for n in names:
        sub = df.loc[df["variant"] == n]
        vals = sub["revenue"] if per == "visitor" else sub.loc[sub["converted"] == 1, "revenue"]
        groups.append(summarize(n, vals))
    return groups
