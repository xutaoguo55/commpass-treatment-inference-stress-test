#!/usr/bin/env python3
"""Audit how upfront-regimen labels change across grace-period definitions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "gdc_mmrf_cases_expanded_all_valid_2026-07-12.json"
OUT = ROOT / "analysis" / "derived"
WINDOWS = [1, 7, 14, 30, 60, 90]
PI = {"Bortezomib", "Carfilzomib", "Ixazomib"}
IMID = {"Lenalidomide", "Thalidomide", "Pomalidomide"}
ALK = {"Cyclophosphamide", "Melphalan"}


def classify(agents):
    agents = set(agents)
    has_pi, has_imid, has_alk = bool(agents & PI), bool(agents & IMID), bool(agents & ALK)
    if has_pi and has_imid:
        return "PI_plus_IMiD"
    if has_pi and has_alk:
        return "PI_plus_alkylator"
    if has_pi:
        return "PI_without_IMiD_or_alkylator"
    if has_imid:
        return "IMiD_without_PI"
    return "other_or_unclassifiable"


cases = json.load(SOURCE.open())["data"]["hits"]
rows = []
for case in cases:
    records = []
    for diagnosis in case.get("diagnoses") or []:
        for treatment in diagnosis.get("treatments") or []:
            if (
                treatment.get("regimen_or_line_of_therapy") == "First line of therapy"
                and treatment.get("treatment_or_therapy") == "yes"
                and treatment.get("therapeutic_agents")
                and treatment.get("days_to_treatment_start") is not None
            ):
                records.append((treatment["days_to_treatment_start"], treatment["therapeutic_agents"]))
    row = {"case_id": case.get("case_id") or case.get("id")}
    for window in WINDOWS:
        agents = sorted({agent for day, agent in records if 0 <= day <= window})
        row[f"agents_d{window}"] = ";".join(agents)
        row[f"class_d{window}"] = classify(agents)
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / "grace_period_regimen_labels.csv", index=False)

counts = {
    str(window): df[f"class_d{window}"].value_counts().to_dict()
    for window in WINDOWS
}
transitions = {}
for window in WINDOWS[:-1]:
    tab = pd.crosstab(df[f"class_d{window}"], df["class_d90"])
    transitions[f"day{window}_to_day90"] = {
        left: {right: int(value) for right, value in values.items() if value}
        for left, values in tab.to_dict(orient="index").items()
    }

summary = {"windows_days": WINDOWS, "class_counts": counts, "transitions": transitions}
with (OUT / "grace_period_regimen_audit.json").open("w") as handle:
    json.dump(summary, handle, indent=2)
print(json.dumps(counts, indent=2))
