#!/usr/bin/env python3
"""Prespecified molecular HTE gate using repeated cross-fitted DR scores.

This is a gate, not the final longitudinal estimand. Molecular features and
states were created without outcomes by 05_qc_molecular_states.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
clinical = pd.read_csv(DERIVED / "primary_contrast_design_cohort.csv")
molecular = pd.read_csv(DERIVED / "commpass_outcome_blind_molecular_scores.csv")
df = clinical.merge(molecular, on="case_id", how="inner", validate="one_to_one")
if len(df) != 500:
    raise ValueError(f"Expected 500 molecular cases, found {len(df)}")

HORIZON = 730
PCS = [f"PC{i}" for i in range(1, 6)]
NUMERIC = ["age", "ecog_num"] + PCS
CATEGORICAL = ["sex", "race_group", "iss_stage"]
FEATURES = NUMERIC + CATEGORICAL
df["ecog_num"] = pd.to_numeric(df["ecog_num"], errors="coerce")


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
    return Pipeline([
        ("preprocess", transform),
        ("model", LogisticRegression(max_iter=5000, C=0.1)),
    ])


def endpoint(kind):
    death = pd.to_numeric(df.days_to_death, errors="coerce")
    second = pd.to_numeric(df.days_to_second_line, errors="coerce")
    followup = pd.to_numeric(df.last_followup_day, errors="coerce")
    event_day = death if kind == "mortality" else pd.concat([death, second], axis=1).min(axis=1, skipna=True)
    y = (event_day.notna() & event_day.le(HORIZON)).astype(int).to_numpy()
    r = ((y == 1) | followup.ge(HORIZON)).astype(int).to_numpy()
    return y, r


def dr_score(y, r, seed):
    a = df.treatment.astype(int).to_numpy()
    n = len(df)
    e, g, m0, m1 = (np.zeros(n) for _ in range(4))
    strata = a * 2 + r
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, test in folds.split(df, strata):
        pm = model()
        pm.fit(df.iloc[train][FEATURES], a[train])
        e[test] = pm.predict_proba(df.iloc[test][FEATURES])[:, 1]

        train_obs = df.iloc[train][FEATURES].copy()
        test_obs = df.iloc[test][FEATURES].copy()
        train_obs["treatment_feature"] = a[train]
        test_obs["treatment_feature"] = a[test]
        gm = model(["treatment_feature"])
        gm.fit(train_obs, r[train])
        g[test] = gm.predict_proba(test_obs)[:, 1]

        for arm, target in [(0, m0), (1, m1)]:
            index = train[(a[train] == arm) & (r[train] == 1)]
            om = model()
            om.fit(df.iloc[index][FEATURES], y[index])
            target[test] = om.predict_proba(df.iloc[test][FEATURES])[:, 1]

    e = np.clip(e, .02, .98)
    g = np.clip(g, .10, .99)
    phi1 = m1 + a * r / (e * g) * (y - m1)
    phi0 = m0 + (1 - a) * r / ((1 - e) * g) * (y - m0)
    return phi1 - phi0


def summarize(kind):
    y, r = endpoint(kind)
    scores = np.column_stack([dr_score(y, r, seed) for seed in range(20)])
    tau = scores.mean(axis=1)

    # Confirmatory global linear interaction across standardized PCs 1-5.
    z = StandardScaler().fit_transform(df[PCS])
    fit = sm.OLS(tau, sm.add_constant(z)).fit(cov_type="HC3")
    restriction = np.column_stack([np.zeros(5), np.eye(5)])
    global_test = fit.wald_test(restriction, scalar=True)

    states = []
    for state, group in df.assign(tau=tau).groupby("molecular_state"):
        values = group.tau.to_numpy()
        counts = group.treatment.value_counts()
        states.append({
            "state": int(state),
            "n": int(len(group)),
            "n_PI_plus_alkylator": int(counts.get(0, 0)),
            "n_PI_plus_IMiD": int(counts.get(1, 0)),
            "events": int(y[group.index].sum()),
            "risk_difference": float(values.mean()),
            "standard_error_IF": float(values.std(ddof=1) / np.sqrt(len(values))),
            "ci95_low": float(values.mean() - 1.96 * values.std(ddof=1) / np.sqrt(len(values))),
            "ci95_high": float(values.mean() + 1.96 * values.std(ddof=1) / np.sqrt(len(values))),
        })

    return {
        "horizon_days": HORIZON,
        "n": int(len(df)),
        "events": int(y.sum()),
        "observed_at_horizon": int(r.sum()),
        "average_risk_difference": float(tau.mean()),
        "repeat_split_SD_average_effect": float(scores.mean(axis=0).std(ddof=1)),
        "pc1_to_pc5_global_wald_statistic": float(global_test.statistic),
        "pc1_to_pc5_global_wald_p": float(global_test.pvalue),
        "pc_coefficients_per_SD": {pc: float(value) for pc, value in zip(PCS, fit.params[1:])},
        "molecular_states": states,
        "interpretation_rule": "State contrasts are descriptive unless the global interaction gate and stability checks pass.",
    }


result = {kind: summarize(kind) for kind in ["mortality", "treatment_failure"]}
with (DERIVED / "crossfit_molecular_hte_gate_24m.json").open("w") as handle:
    json.dump(result, handle, indent=2)
print(json.dumps(result, indent=2))
