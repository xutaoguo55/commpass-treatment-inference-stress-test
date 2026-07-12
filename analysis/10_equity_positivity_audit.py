#!/usr/bin/env python3
"""Audit representation, positivity, and endpoint observability by subgroup."""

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
DERIVED = ROOT / "analysis" / "derived"
c = pd.read_csv(DERIVED / "commpass_public_clinical_audit_cohort.csv")
l = pd.read_csv(DERIVED / "grace_period_regimen_labels.csv", usecols=["case_id", "class_d1"])
d = c.merge(l, on="case_id", validate="one_to_one")
d = d[d.class_d1.isin(["PI_plus_IMiD", "PI_plus_alkylator"])].copy()
d["treatment"] = d.class_d1.eq("PI_plus_IMiD").astype(int)
d["ecog_num"] = pd.to_numeric(d.baseline_ecog_proxy, errors="coerce")

numeric = ["age", "ecog_num"]
categorical = ["sex", "race_group", "iss_stage"]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])
fit = Pipeline([("preprocess", pre), ("model", LogisticRegression(max_iter=5000, C=1.0))])
fit.fit(d[numeric + categorical], d.treatment)
d["ps"] = fit.predict_proba(d[numeric + categorical])[:, 1]
p = d.treatment.mean()
d["weight"] = np.where(d.treatment.eq(1), p/d.ps, (1-p)/(1-d.ps))
low, high = d.weight.quantile([.01, .99])
d["weight"] = d.weight.clip(low, high)

death = pd.to_numeric(d.days_to_death, errors="coerce")
second = pd.to_numeric(d.days_to_second_line, errors="coerce")
follow = pd.to_numeric(d.last_followup_day, errors="coerce")
d["mortality_observed_24m"] = ((death.notna() & death.le(730)) | follow.ge(730)).astype(int)
first_event = pd.concat([death, second], axis=1).min(axis=1, skipna=True)
d["failure_observed_24m"] = ((first_event.notna() & first_event.le(730)) | follow.ge(730)).astype(int)
d["age_group"] = np.where(pd.to_numeric(d.age, errors="coerce") < 65, "age_lt65", "age_ge65")


def ess(x):
    x = np.asarray(x, float)
    return float(x.sum()**2 / np.square(x).sum()) if len(x) else 0.0


def record(dimension, level, group):
    arms = group.treatment.value_counts()
    return {
        "dimension": dimension,
        "level": str(level),
        "n": int(len(group)),
        "n_PI_plus_alkylator": int(arms.get(0, 0)),
        "n_PI_plus_IMiD": int(arms.get(1, 0)),
        "n_common_support_0.1_to_0.9": int(group.ps.between(.1, .9).sum()),
        "ps_min": float(group.ps.min()),
        "ps_max": float(group.ps.max()),
        "weighted_ESS_total": ess(group.weight),
        "weighted_ESS_alkylator": ess(group.loc[group.treatment.eq(0), "weight"]),
        "weighted_ESS_IMiD": ess(group.loc[group.treatment.eq(1), "weight"]),
        "mortality_observed_24m_fraction": float(group.mortality_observed_24m.mean()),
        "failure_observed_24m_fraction": float(group.failure_observed_24m.mean()),
    }


rows = [record("overall", "all", d)]
for dimension in ["race_group", "sex", "age_group", "iss_stage"]:
    for level, group in d.groupby(dimension, dropna=False):
        rows.append(record(dimension, level, group))
audit = pd.DataFrame(rows)
audit.to_csv(DERIVED / "equity_positivity_audit.csv", index=False)

hard_fail = audit[
    (audit.dimension.ne("overall"))
    & ((audit.n_PI_plus_alkylator < 30) | (audit.n_PI_plus_IMiD < 30) | (audit.weighted_ESS_alkylator < 20) | (audit.weighted_ESS_IMiD < 20))
]
summary = {
    "primary_regimen_definition_day": 1,
    "n": int(len(d)),
    "propensity_range": [float(d.ps.min()), float(d.ps.max())],
    "n_common_support_0.1_to_0.9": int(d.ps.between(.1, .9).sum()),
    "subgroups_failing_causal_effect_support_rule": hard_fail[["dimension", "level"]].to_dict(orient="records"),
    "interpretation": "Failure prohibits subgroup causal-effect claims; it does not justify dropping the subgroup from fairness reporting.",
}
with (DERIVED / "equity_positivity_audit_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(summary, indent=2))
print(audit.to_string(index=False))
