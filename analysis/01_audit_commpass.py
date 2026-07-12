#!/usr/bin/env python3
"""Audit GDC MMRF-COMMPASS clinical coverage and construct a coarse baseline cohort.

This script intentionally does not estimate treatment effects. It determines whether
the public GDC representation contains enough timing and covariate information to
support a prespecified target-trial emulation.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "gdc_mmrf_cases_expanded_all_valid_2026-07-12.json"
EXPRESSION_SOURCE = ROOT / "sources" / "gdc_mmrf_open_gene_expression_files_2026-07-12.json"
OUT = ROOT / "analysis" / "derived"
OUT.mkdir(parents=True, exist_ok=True)


def first_nonmissing(values):
    return next((x for x in values if x not in (None, "", "Not Reported", "Unknown")), None)


def normalize_race(value):
    if not value:
        return "missing"
    value = value.lower()
    if "black" in value:
        return "black"
    if "white" in value:
        return "white"
    if "asian" in value:
        return "asian"
    return "other_or_unknown"


with SOURCE.open() as handle:
    cases = json.load(handle)["data"]["hits"]

with EXPRESSION_SOURCE.open() as handle:
    expression_files = json.load(handle)["data"]["hits"]

primary_expression_cases = {
    case["case_id"]
    for file_record in expression_files
    for case in file_record.get("cases", [])
    if any(
        (sample.get("sample_type") or "").startswith("Primary Blood Derived Cancer")
        for sample in case.get("samples", [])
    )
}

rows = []
agent_counts = Counter()
regimen_counts = Counter()

for case in cases:
    diagnoses = case.get("diagnoses") or []
    diagnosis = diagnoses[0] if diagnoses else {}
    treatments = [t for d in diagnoses for t in (d.get("treatments") or [])]
    followups = case.get("follow_ups") or []
    demographic = case.get("demographic") or {}

    first_line = [
        t for t in treatments
        if t.get("regimen_or_line_of_therapy") == "First line of therapy"
        and t.get("treatment_or_therapy") == "yes"
    ]
    initial_agents = sorted({
        t["therapeutic_agents"] for t in first_line
        if t.get("therapeutic_agents")
        and t.get("days_to_treatment_start") is not None
        and t["days_to_treatment_start"] <= 90
    })
    initial_agent_days = [
        t["days_to_treatment_start"] for t in first_line
        if t.get("therapeutic_agents")
        and t.get("days_to_treatment_start") is not None
        and 0 <= t["days_to_treatment_start"] <= 90
    ]
    agent_counts.update(initial_agents)

    has_pi = any(x in initial_agents for x in ("Bortezomib", "Carfilzomib", "Ixazomib"))
    has_imid = any(x in initial_agents for x in ("Lenalidomide", "Thalidomide", "Pomalidomide"))
    has_alkylator = any(x in initial_agents for x in ("Cyclophosphamide", "Melphalan"))
    if has_pi and has_imid:
        initial_regimen = "PI_plus_IMiD"
    elif has_pi and has_alkylator:
        initial_regimen = "PI_plus_alkylator"
    elif has_pi:
        initial_regimen = "PI_without_IMiD_or_alkylator"
    elif has_imid:
        initial_regimen = "IMiD_without_PI"
    else:
        initial_regimen = "other_or_unclassifiable"
    regimen_counts[initial_regimen] += 1

    asct_days = [
        t.get("days_to_treatment_start") for t in first_line
        if "Autologous" in (t.get("treatment_type") or "")
        and t.get("days_to_treatment_start") is not None
    ]
    second_line_days = [
        t.get("days_to_treatment_start") for t in treatments
        if t.get("regimen_or_line_of_therapy") == "Second line of therapy"
        and t.get("days_to_treatment_start") is not None
    ]
    followup_days = [f.get("days_to_follow_up") for f in followups if f.get("days_to_follow_up") is not None]
    ecog_records = sorted(
        (
            (f.get("days_to_follow_up"), f.get("ecog_performance_status"))
            for f in followups
            if f.get("ecog_performance_status") is not None
        ),
        key=lambda x: (x[0] is None, x[0] if x[0] is not None else float("inf")),
    )

    age = demographic.get("age_at_index")
    if age is None and diagnosis.get("age_at_diagnosis") is not None:
        age = round(diagnosis["age_at_diagnosis"] / 365.25, 1)

    rows.append({
        "case_id": case.get("case_id") or case.get("id"),
        "submitter_id": case.get("submitter_id"),
        "age": age,
        "sex": demographic.get("sex_at_birth") or demographic.get("gender"),
        "race_group": normalize_race(demographic.get("race")),
        "iss_stage": diagnosis.get("iss_stage"),
        "baseline_ecog_proxy": first_nonmissing([x[1] for x in ecog_records]),
        "has_open_primary_gene_expression": int(
            (case.get("case_id") or case.get("id")) in primary_expression_cases
        ),
        "initial_regimen_class": initial_regimen,
        "initial_agents": ";".join(initial_agents),
        "days_to_first_initial_agent": min(initial_agent_days) if initial_agent_days else None,
        "days_to_last_initial_agent_within90": max(initial_agent_days) if initial_agent_days else None,
        "initial_regimen_accrual_span_days": (
            max(initial_agent_days) - min(initial_agent_days) if initial_agent_days else None
        ),
        "asct_within_365d": int(any(0 <= x <= 365 for x in asct_days)),
        "days_to_first_asct": min(asct_days) if asct_days else None,
        "days_to_second_line": min(second_line_days) if second_line_days else None,
        "days_to_death": demographic.get("days_to_death"),
        "last_followup_day": max(followup_days) if followup_days else diagnosis.get("days_to_last_follow_up"),
        "vital_status": demographic.get("vital_status"),
    })

fields = list(rows[0])
with (OUT / "commpass_public_clinical_audit_cohort.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


def present(field):
    return sum(r[field] not in (None, "", "missing", "Not Reported", "Unknown") for r in rows)


ages = [r["age"] for r in rows if isinstance(r["age"], (int, float))]
followup = [r["last_followup_day"] for r in rows if isinstance(r["last_followup_day"], (int, float))]
summary = {
    "n_cases": len(rows),
    "median_age": median(ages),
    "median_last_followup_days": median(followup),
    "deaths_with_day": present("days_to_death"),
    "second_line_with_day": present("days_to_second_line"),
    "asct_within_365d": sum(r["asct_within_365d"] for r in rows),
    "age_available": present("age"),
    "sex_available": present("sex"),
    "race_available": present("race_group"),
    "iss_available": present("iss_stage"),
    "ecog_available": present("baseline_ecog_proxy"),
    "open_primary_expression_available": sum(r["has_open_primary_gene_expression"] for r in rows),
    "molecular_core_complete": sum(
        r["has_open_primary_gene_expression"]
        and r["age"] is not None
        and r["iss_stage"] not in (None, "Unknown")
        and r["initial_regimen_class"] != "other_or_unclassifiable"
        for r in rows
    ),
    "initial_regimen_counts": dict(regimen_counts),
    "initial_agent_patient_counts": dict(agent_counts.most_common()),
    "race_known": sum(r["race_group"] in {"white", "black", "asian"} for r in rows),
    "race_counts": dict(Counter(r["race_group"] for r in rows)),
    "sex_counts": dict(Counter(r["sex"] or "missing" for r in rows)),
    "iss_counts": dict(Counter(r["iss_stage"] or "missing" for r in rows)),
}

with (OUT / "commpass_public_clinical_audit_summary.json").open("w") as handle:
    json.dump(summary, handle, indent=2, sort_keys=True)

print(json.dumps(summary, indent=2, sort_keys=True))
