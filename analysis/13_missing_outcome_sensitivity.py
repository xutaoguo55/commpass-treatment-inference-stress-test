#!/usr/bin/env python3
"""MNAR delta sensitivity for 24-month outcomes in the day-1 contrast."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
base = pd.read_csv(DERIVED / "commpass_public_clinical_audit_cohort.csv")
labels = pd.read_csv(DERIVED / "grace_period_regimen_labels.csv")[["case_id", "class_d1"]]
df = base.merge(labels, on="case_id", validate="one_to_one")
df = df.loc[df.class_d1.isin(["PI_plus_alkylator", "PI_plus_IMiD"])].copy()
df["treatment"] = df.class_d1.eq("PI_plus_IMiD").astype(int)
df["ecog_num"] = pd.to_numeric(df.baseline_ecog_proxy, errors="coerce")

NUM = ["age", "ecog_num"]
CAT = ["sex", "race_group", "iss_stage"]
FEATURES = NUM + CAT
DELTAS = [-2.0, -1.0, 0.0, 1.0, 2.0]


def model(extra=None):
    nums = NUM + (extra or [])
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), nums),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    return Pipeline([("prep", prep), ("fit", LogisticRegression(max_iter=5000, C=.1))])


def endpoint(kind):
    death = pd.to_numeric(df.days_to_death, errors="coerce")
    second = pd.to_numeric(df.days_to_second_line, errors="coerce")
    follow = pd.to_numeric(df.last_followup_day, errors="coerce")
    day = death if kind == "mortality" else pd.concat([death, second], axis=1).min(axis=1, skipna=True)
    y = (day.notna() & day.le(730)).astype(int).to_numpy()
    r = ((y == 1) | follow.ge(730)).astype(int).to_numpy()
    return y, r


def one_fit(kind, seed):
    y, r = endpoint(kind)
    a = df.treatment.to_numpy()
    n = len(df)
    e, m0, m1, g0, g1 = (np.zeros(n) for _ in range(5))
    split = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, test in split.split(df, a * 2 + r):
        pm = model(); pm.fit(df.iloc[train][FEATURES], a[train]); e[test] = pm.predict_proba(df.iloc[test][FEATURES])[:, 1]
        tr = df.iloc[train][FEATURES].copy(); tr["treatment_feature"] = a[train]
        gm = model(["treatment_feature"]); gm.fit(tr, r[train])
        for arm, target in [(0, g0), (1, g1)]:
            te = df.iloc[test][FEATURES].copy(); te["treatment_feature"] = arm
            target[test] = gm.predict_proba(te)[:, 1]
        for arm, target in [(0, m0), (1, m1)]:
            idx = train[(a[train] == arm) & (r[train] == 1)]
            om = model(); om.fit(df.iloc[idx][FEATURES], y[idx]); target[test] = om.predict_proba(df.iloc[test][FEATURES])[:, 1]
    e = np.clip(e, .02, .98)
    g_actual = np.where(a == 1, g1, g0).clip(.10, .99)
    phi1 = m1 + a * r / (e * g_actual) * (y - m1)
    phi0 = m0 + (1-a) * r / ((1-e) * g_actual) * (y - m0)
    grid = []
    for d0 in DELTAS:
        for d1 in DELTAS:
            q0 = expit(logit(np.clip(m0, 1e-5, 1-1e-5)) + d0)
            q1 = expit(logit(np.clip(m1, 1e-5, 1-1e-5)) + d1)
            risk0 = np.mean(g0 * m0 + (1-g0) * q0)
            risk1 = np.mean(g1 * m1 + (1-g1) * q1)
            grid.append({"delta_alkylator": d0, "delta_imid": d1, "risk_difference": float(risk1-risk0)})
    return {
        "observed": int(r.sum()), "events": int(y.sum()),
        "mar_aipw_rd": float(np.mean(phi1-phi0)), "grid": grid,
    }


summary = {}
for kind in ["mortality", "treatment_failure"]:
    fits = [one_fit(kind, seed) for seed in range(1000, 1020)]
    grid = []
    for i, cell in enumerate(fits[0]["grid"]):
        values = [fit["grid"][i]["risk_difference"] for fit in fits]
        grid.append({**{k: cell[k] for k in ["delta_alkylator", "delta_imid"]}, "mean_risk_difference": float(np.mean(values))})
    same_delta = [cell for cell in grid if cell["delta_alkylator"] == cell["delta_imid"]]
    summary[kind] = {
        "n": int(len(df)), "events": fits[0]["events"], "outcome_observed": fits[0]["observed"],
        "mar_aipw_rd_mean": float(np.mean([fit["mar_aipw_rd"] for fit in fits])),
        "mnar_grid": grid,
        "same_delta_rd_range": [float(min(x["mean_risk_difference"] for x in same_delta)), float(max(x["mean_risk_difference"] for x in same_delta))],
        "full_differential_delta_rd_range": [float(min(x["mean_risk_difference"] for x in grid)), float(max(x["mean_risk_difference"] for x in grid))],
    }
summary["delta_definition"] = "For patients unobserved at 24 months, delta shifts the log-odds of the event relative to the observed-case outcome model, separately by treatment arm."
summary["interpretation"] = "Same-arm deltas represent common MNAR severity; different deltas stress differential loss to follow-up. This is a bias-function analysis, not identification from observed data."
with (DERIVED / "missing_outcome_mnar_sensitivity_day1_24m.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
