#!/usr/bin/env python3
"""Contrast incorrect baseline ASCT coding with aligned survival analyses.

ASCT is post-baseline. These models illustrate estimand/time-alignment bias;
they are not interpreted as randomized causal effects of transplantation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
clinical = pd.read_csv(DERIVED / "commpass_public_clinical_audit_cohort.csv")
labels = pd.read_csv(DERIVED / "grace_period_regimen_labels.csv", usecols=["case_id", "class_d1"])
df = clinical.merge(labels, on="case_id", validate="one_to_one")
df = df[df.class_d1.isin(["PI_plus_IMiD", "PI_plus_alkylator"])].copy()
df["treatment"] = df.class_d1.eq("PI_plus_IMiD").astype(int)
df["ecog"] = pd.to_numeric(df.baseline_ecog_proxy, errors="coerce")
df["age"] = pd.to_numeric(df.age, errors="coerce")
df["death_day"] = pd.to_numeric(df.days_to_death, errors="coerce")
df["follow_day"] = pd.to_numeric(df.last_followup_day, errors="coerce")
df["end"] = np.where(df.death_day.notna(), df.death_day, df.follow_day)
df["event"] = df.death_day.notna().astype(int)
df["asct_day"] = pd.to_numeric(df.days_to_first_asct, errors="coerce")
df = df[df.end.notna() & df.end.gt(0)].copy()


def design(frame):
    out = frame[["case_id", "end", "event", "treatment", "age", "ecog"]].copy()
    out["age"] = out.age.fillna(out.age.median())
    out["ecog_missing"] = out.ecog.isna().astype(int)
    out["ecog"] = out.ecog.fillna(out.ecog.median())
    cats = pd.get_dummies(
        frame[["sex", "race_group", "iss_stage"]].fillna("missing").astype(str),
        drop_first=True, dtype=float,
    )
    result = pd.concat([out.reset_index(drop=True), cats.reset_index(drop=True)], axis=1)
    protected = {"case_id", "end", "event", "treatment"}
    constant = [column for column in result.columns if column not in protected and result[column].nunique() <= 1]
    return result.drop(columns=constant)


def extract(fit, names):
    result = {}
    for name in names:
        row = fit.summary.loc[name]
        result[name] = {
            "hazard_ratio": float(row["exp(coef)"]),
            "ci95_low": float(row["exp(coef) lower 95%"]),
            "ci95_high": float(row["exp(coef) upper 95%"]),
            "p": float(row["p"]),
        }
    return result


# Incorrect analysis: future one-year ASCT is coded at time zero.
baseline = design(df)
baseline["asct_within_365_as_if_baseline"] = df.asct_day.between(0, 365).astype(int).to_numpy()
cph_bad = CoxPHFitter(penalizer=.01)
cph_bad.fit(baseline.drop(columns="case_id"), duration_col="end", event_col="event")

# Correctly aligned 365-day landmark association among those alive/observed then.
landmark_source = df[df.end.gt(365)].copy()
landmark = design(landmark_source)
landmark["end"] = landmark_source.end.to_numpy() - 365
landmark["asct_before_landmark"] = landmark_source.asct_day.between(0, 365).astype(int).to_numpy()
cph_landmark = CoxPHFitter(penalizer=.01)
cph_landmark.fit(landmark.drop(columns="case_id"), duration_col="end", event_col="event")

# Time-varying association from baseline; ASCT switches on at its recorded day.
base_cov = design(df).drop(columns=["end", "event"]).set_index("case_id")
rows = []
for row in df.itertuples():
    stop, asct = float(row.end), row.asct_day
    cov = base_cov.loc[row.case_id].to_dict()
    if pd.notna(asct) and 0 < asct < stop:
        rows.append({"case_id": row.case_id, "start": 0.0, "stop": float(asct), "event": 0, "asct_tv": 0, **cov})
        rows.append({"case_id": row.case_id, "start": float(asct), "stop": stop, "event": int(row.event), "asct_tv": 1, **cov})
    else:
        rows.append({"case_id": row.case_id, "start": 0.0, "stop": stop, "event": int(row.event), "asct_tv": 0, **cov})
tv = pd.DataFrame(rows)
ctv = CoxTimeVaryingFitter(penalizer=.01)
ctv.fit(tv, id_col="case_id", start_col="start", stop_col="stop", event_col="event", show_progress=False)

result = {
    "interpretation": "Associational stress test only; ASCT is a post-baseline mediator/event, not a baseline confounder.",
    "n_baseline": int(len(df)),
    "deaths_baseline": int(df.event.sum()),
    "n_landmark_365": int(len(landmark_source)),
    "deaths_after_landmark": int(landmark_source.event.sum()),
    "incorrect_future_ASCT_as_baseline": extract(cph_bad, ["treatment", "asct_within_365_as_if_baseline"]),
    "landmark_365": extract(cph_landmark, ["treatment", "asct_before_landmark"]),
    "time_varying_ASCT": extract(ctv, ["treatment", "asct_tv"]),
}
with (DERIVED / "asct_time_alignment_stress_test.json").open("w") as handle:
    json.dump(result, handle, indent=2)
print(json.dumps(result, indent=2))
