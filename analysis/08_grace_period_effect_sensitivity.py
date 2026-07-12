#!/usr/bin/env python3
"""Estimate how grace-period regimen labeling changes 24-month effects."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
base = pd.read_csv(DERIVED / "commpass_public_clinical_audit_cohort.csv")
labels = pd.read_csv(DERIVED / "grace_period_regimen_labels.csv")
all_data = base.merge(labels, on="case_id", validate="one_to_one")
WINDOWS = [1, 7, 14, 30, 60, 90]
NUMERIC = ["age", "ecog_num"]
CATEGORICAL = ["sex", "race_group", "iss_stage"]
FEATURES = NUMERIC + CATEGORICAL


def model(extra_numeric=None):
    nums = NUMERIC + (extra_numeric or [])
    transform = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), nums),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    return Pipeline([("preprocess", transform), ("model", LogisticRegression(max_iter=5000, C=.1))])


def endpoint(df, kind, horizon=730):
    death = pd.to_numeric(df.days_to_death, errors="coerce")
    second = pd.to_numeric(df.days_to_second_line, errors="coerce")
    followup = pd.to_numeric(df.last_followup_day, errors="coerce")
    event_day = death if kind == "mortality" else pd.concat([death, second], axis=1).min(axis=1, skipna=True)
    y = (event_day.notna() & event_day.le(horizon)).astype(int).to_numpy()
    r = ((y == 1) | followup.ge(horizon)).astype(int).to_numpy()
    return y, r


def estimate(df, kind, seed):
    y, r = endpoint(df, kind)
    a = df.treatment.to_numpy(int)
    n = len(df)
    e, g, m0, m1 = (np.zeros(n) for _ in range(4))
    split = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, test in split.split(df, a * 2 + r):
        pm = model(); pm.fit(df.iloc[train][FEATURES], a[train])
        e[test] = pm.predict_proba(df.iloc[test][FEATURES])[:, 1]
        tr = df.iloc[train][FEATURES].copy(); te = df.iloc[test][FEATURES].copy()
        tr["treatment_feature"] = a[train]; te["treatment_feature"] = a[test]
        gm = model(["treatment_feature"]); gm.fit(tr, r[train])
        g[test] = gm.predict_proba(te)[:, 1]
        for arm, target in [(0, m0), (1, m1)]:
            index = train[(a[train] == arm) & (r[train] == 1)]
            om = model(); om.fit(df.iloc[index][FEATURES], y[index])
            target[test] = om.predict_proba(df.iloc[test][FEATURES])[:, 1]
    e, g = np.clip(e, .02, .98), np.clip(g, .10, .99)
    phi1 = m1 + a * r / (e * g) * (y - m1)
    phi0 = m0 + (1-a) * r / ((1-e) * g) * (y - m0)
    diff = phi1 - phi0
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n))


results = {}
for window in WINDOWS:
    class_col = f"class_d{window}"
    df = all_data[all_data[class_col].isin(["PI_plus_IMiD", "PI_plus_alkylator"])].copy()
    df["treatment"] = df[class_col].eq("PI_plus_IMiD").astype(int)
    df["ecog_num"] = pd.to_numeric(df.baseline_ecog_proxy, errors="coerce")
    window_result = {
        "n": int(len(df)),
        "n_PI_plus_IMiD": int(df.treatment.sum()),
        "n_PI_plus_alkylator": int((1-df.treatment).sum()),
    }
    for kind in ["mortality", "treatment_failure"]:
        y, r = endpoint(df, kind)
        estimates = [estimate(df, kind, seed) for seed in range(10)]
        rd = np.asarray([x[0] for x in estimates])
        se = np.asarray([x[1] for x in estimates])
        window_result[kind] = {
            "events": int(y.sum()),
            "observed_at_24m": int(r.sum()),
            "risk_difference_mean": float(rd.mean()),
            "risk_difference_split_SD": float(rd.std(ddof=1)),
            "standard_error_IF_mean": float(se.mean()),
            "ci95_low_approx": float(rd.mean() - 1.96 * se.mean()),
            "ci95_high_approx": float(rd.mean() + 1.96 * se.mean()),
        }
    results[str(window)] = window_result

with (DERIVED / "grace_period_effect_sensitivity_24m.json").open("w") as handle:
    json.dump(results, handle, indent=2)
print(json.dumps(results, indent=2))
