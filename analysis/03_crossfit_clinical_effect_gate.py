#!/usr/bin/env python3
"""Cross-fitted fixed-horizon clinical effect gate for the primary contrast.

The analysis uses an augmented inverse-probability estimator with separate models
for treatment, outcome observation, and outcome risk. It is an initial clinical-only
design gate, not the final molecular HTE analysis.
"""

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
INFILE = ROOT / "analysis" / "derived" / "primary_contrast_design_cohort.csv"
OUT = ROOT / "analysis" / "derived"
HORIZON = 730

df = pd.read_csv(INFILE)
df["ecog_num"] = pd.to_numeric(df["ecog_num"], errors="coerce")
numeric = ["age", "ecog_num"]
categorical = ["sex", "race_group", "iss_stage"]
features = numeric + categorical


def make_model(extra_numeric=None):
    nums = numeric + (extra_numeric or [])
    transformer = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), nums),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", transformer),
        # Stronger regularization is deliberate: several folds contain few deaths,
        # and weak regularization produced quasi-separation and unstable AIPW terms.
        ("model", LogisticRegression(max_iter=5000, C=0.1)),
    ])


def make_endpoint(kind):
    death = pd.to_numeric(df["days_to_death"], errors="coerce")
    second = pd.to_numeric(df["days_to_second_line"], errors="coerce")
    followup = pd.to_numeric(df["last_followup_day"], errors="coerce")
    if kind == "mortality":
        event_day = death
    elif kind == "treatment_failure":
        event_day = pd.concat([death, second], axis=1).min(axis=1, skipna=True)
    else:
        raise ValueError(kind)
    event = event_day.notna() & (event_day <= HORIZON)
    observed = event | (followup >= HORIZON)
    return event.astype(int).to_numpy(), observed.astype(int).to_numpy()


def estimate_once(y, r, seed):
    a = df["treatment"].astype(int).to_numpy()
    n = len(df)
    ehat = np.zeros(n)
    rhat = np.zeros(n)
    m0 = np.zeros(n)
    m1 = np.zeros(n)
    strata = a * 2 + r
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for train, test in splitter.split(df, strata):
        treatment_model = make_model()
        treatment_model.fit(df.iloc[train][features], a[train])
        ehat[test] = treatment_model.predict_proba(df.iloc[test][features])[:, 1]

        obs_train = df.iloc[train][features].copy()
        obs_test = df.iloc[test][features].copy()
        obs_train["treatment_feature"] = a[train]
        obs_test["treatment_feature"] = a[test]
        observation_model = make_model(extra_numeric=["treatment_feature"])
        observation_model.fit(obs_train, r[train])
        rhat[test] = observation_model.predict_proba(obs_test)[:, 1]

        for arm, target in [(0, m0), (1, m1)]:
            idx = train[(a[train] == arm) & (r[train] == 1)]
            outcome_model = make_model()
            outcome_model.fit(df.iloc[idx][features], y[idx])
            target[test] = outcome_model.predict_proba(df.iloc[test][features])[:, 1]

    ehat = np.clip(ehat, .02, .98)
    rhat = np.clip(rhat, .10, .99)
    p_a = {0: 1-ehat, 1: ehat}
    estimates = {}
    influences = {}
    for arm, ma in [(0, m0), (1, m1)]:
        phi = ma + ((a == arm) * r / (p_a[arm] * rhat)) * (y-ma)
        estimates[arm] = float(phi.mean())
        influences[arm] = phi
    diff_if = influences[1] - influences[0]
    return {
        "risk_PI_plus_alkylator": estimates[0],
        "risk_PI_plus_IMiD": estimates[1],
        "risk_difference_IMiD_minus_alkylator": estimates[1]-estimates[0],
        "standard_error_IF": float(diff_if.std(ddof=1)/np.sqrt(n)),
        "max_inverse_observation_probability": float((1/rhat).max()),
    }


results = {}
for endpoint in ["mortality", "treatment_failure"]:
    y, r = make_endpoint(endpoint)
    repeats = [estimate_once(y, r, seed) for seed in range(20)]
    keys = repeats[0].keys()
    aggregate = {key: float(np.mean([x[key] for x in repeats])) for key in keys}
    aggregate["split_SD_risk_difference"] = float(np.std(
        [x["risk_difference_IMiD_minus_alkylator"] for x in repeats], ddof=1
    ))
    aggregate["split_median_risk_difference"] = float(np.median(
        [x["risk_difference_IMiD_minus_alkylator"] for x in repeats]
    ))
    aggregate["split_min_risk_difference"] = float(np.min(
        [x["risk_difference_IMiD_minus_alkylator"] for x in repeats]
    ))
    aggregate["split_max_risk_difference"] = float(np.max(
        [x["risk_difference_IMiD_minus_alkylator"] for x in repeats]
    ))
    aggregate["n_events"] = int(y.sum())
    aggregate["n_observed_at_horizon"] = int(r.sum())
    aggregate["horizon_days"] = HORIZON
    aggregate["repeats"] = 20
    results[endpoint] = aggregate

with (OUT / "crossfit_clinical_effect_gate_24m.json").open("w") as handle:
    json.dump(results, handle, indent=2, sort_keys=True)

print(json.dumps(results, indent=2, sort_keys=True))
