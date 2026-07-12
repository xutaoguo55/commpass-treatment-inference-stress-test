#!/usr/bin/env python3
"""Evaluate positivity and covariate balance for the primary treatment contrast.

This is a design-stage diagnostic. It does not make a causal treatment claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
INFILE = ROOT / "analysis" / "derived" / "commpass_public_clinical_audit_cohort.csv"
OUT = ROOT / "analysis" / "derived"

df = pd.read_csv(INFILE)
strategies = ["PI_plus_IMiD", "PI_plus_alkylator"]
d = df[df["initial_regimen_class"].isin(strategies)].copy()
d["treatment"] = (d["initial_regimen_class"] == "PI_plus_IMiD").astype(int)
d["ecog_num"] = pd.to_numeric(d["baseline_ecog_proxy"], errors="coerce")

numeric = ["age", "ecog_num"]
categorical = ["sex", "race_group", "iss_stage"]
preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop=None)),
    ]), categorical),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=5000, C=1.0)),
])
model.fit(d[numeric + categorical], d["treatment"])
d["ps"] = model.predict_proba(d[numeric + categorical])[:, 1]

p_treated = d["treatment"].mean()
d["sw"] = np.where(d["treatment"] == 1, p_treated / d["ps"], (1-p_treated)/(1-d["ps"]))
lo, hi = d["sw"].quantile([0.01, 0.99])
d["sw_trim"] = d["sw"].clip(lo, hi)


def ess(weights):
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.square(weights).sum())


def weighted_mean(x, w):
    ok = np.isfinite(x) & np.isfinite(w)
    return np.average(x[ok], weights=w[ok]) if ok.any() else np.nan


def weighted_var(x, w):
    ok = np.isfinite(x) & np.isfinite(w)
    x, w = x[ok], w[ok]
    if len(x) == 0:
        return np.nan
    m = np.average(x, weights=w)
    return np.average((x-m)**2, weights=w)


def smd_numeric(field, weight=None):
    x = pd.to_numeric(d[field], errors="coerce").to_numpy(float)
    z = d["treatment"].to_numpy(int)
    w = np.ones(len(d)) if weight is None else d[weight].to_numpy(float)
    m1, m0 = weighted_mean(x[z == 1], w[z == 1]), weighted_mean(x[z == 0], w[z == 0])
    v1, v0 = weighted_var(x[z == 1], w[z == 1]), weighted_var(x[z == 0], w[z == 0])
    return float((m1-m0)/np.sqrt((v1+v0)/2))


def smd_binary(mask, weight=None):
    x = np.asarray(mask, dtype=float)
    z = d["treatment"].to_numpy(int)
    w = np.ones(len(d)) if weight is None else d[weight].to_numpy(float)
    p1, p0 = weighted_mean(x[z == 1], w[z == 1]), weighted_mean(x[z == 0], w[z == 0])
    denom = np.sqrt((p1*(1-p1)+p0*(1-p0))/2)
    return float((p1-p0)/denom) if denom > 0 else 0.0


balance = []
for field in ["age", "ecog_num"]:
    balance.append({"covariate": field, "level": "continuous",
                    "smd_unweighted": smd_numeric(field),
                    "smd_weighted": smd_numeric(field, "sw_trim")})
for field in categorical:
    for level in sorted(d[field].fillna("missing").astype(str).unique()):
        mask = d[field].fillna("missing").astype(str).eq(level)
        balance.append({"covariate": field, "level": level,
                        "smd_unweighted": smd_binary(mask),
                        "smd_weighted": smd_binary(mask, "sw_trim")})

balance_df = pd.DataFrame(balance)
balance_df.to_csv(OUT / "primary_contrast_balance.csv", index=False)
d.to_csv(OUT / "primary_contrast_design_cohort.csv", index=False)


def event_counts(horizon):
    death = pd.to_numeric(d["days_to_death"], errors="coerce")
    followup = pd.to_numeric(d["last_followup_day"], errors="coerce")
    second = pd.to_numeric(d["days_to_second_line"], errors="coerce")
    return {
        "deaths_by_horizon": int(((death.notna()) & (death <= horizon)).sum()),
        "known_alive_or_dead_at_horizon": int(((death.notna() & (death <= horizon)) | (followup >= horizon)).sum()),
        "second_line_by_horizon": int(((second.notna()) & (second <= horizon)).sum()),
        "known_second_line_free_or_event_at_horizon": int(((second.notna() & (second <= horizon)) | (followup >= horizon)).sum()),
    }


summary = {
    "contrast": "PI_plus_IMiD vs PI_plus_alkylator within initial 90-day classification",
    "n_total": int(len(d)),
    "n_PI_plus_IMiD": int(d["treatment"].sum()),
    "n_PI_plus_alkylator": int((1-d["treatment"]).sum()),
    "n_with_open_primary_expression": int(d["has_open_primary_gene_expression"].sum()),
    "propensity_min": float(d["ps"].min()),
    "propensity_p01": float(d["ps"].quantile(.01)),
    "propensity_p99": float(d["ps"].quantile(.99)),
    "propensity_max": float(d["ps"].max()),
    "n_ps_005_to_095": int(d["ps"].between(.05, .95).sum()),
    "n_ps_010_to_090": int(d["ps"].between(.10, .90).sum()),
    "weight_p01": float(lo),
    "weight_p99": float(hi),
    "weight_max_raw": float(d["sw"].max()),
    "ess_total_trimmed": ess(d["sw_trim"]),
    "ess_PI_plus_IMiD_trimmed": ess(d.loc[d.treatment == 1, "sw_trim"]),
    "ess_PI_plus_alkylator_trimmed": ess(d.loc[d.treatment == 0, "sw_trim"]),
    "max_abs_smd_unweighted": float(balance_df.smd_unweighted.abs().max()),
    "max_abs_smd_weighted": float(balance_df.smd_weighted.abs().max()),
    "n_abs_smd_weighted_over_0_1": int((balance_df.smd_weighted.abs() > .1).sum()),
    "24_month": event_counts(730),
    "36_month": event_counts(1095),
}

with (OUT / "primary_contrast_overlap_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)

print(json.dumps(summary, indent=2, sort_keys=True))

